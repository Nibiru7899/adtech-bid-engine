"""`make drift`: feature/prediction drift (PSI + optional Evidently HTML) and the delayed
calibration check: once labels mature, is Σp/Σy still near 1 on recent traffic?

Heavy-ish (reads two windows): run when the CPU is free.
"""

from __future__ import annotations

import json

import numpy as np
import polars as pl
import structlog
from numpy.typing import NDArray

from bidengine import metrics as m
from bidengine.config import load_split
from bidengine.features.library import FEATURE_NAMES
from bidengine.training import lgbm, tables

log = structlog.get_logger()
F = NDArray[np.float64]


def psi(ref: F, cur: F, bins: int = 10) -> float:
    """Population Stability Index: how much a distribution moved (<0.1 calm, >0.25 large)."""
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref)
    c = np.histogram(cur, edges)[0] / len(cur)
    r, c = np.clip(r, 1e-6, None), np.clip(c, 1e-6, None)
    return float(np.sum((c - r) * np.log(c / r)))


def drift_report(ref: pl.DataFrame, cur: pl.DataFrame, p_ref: F, p_cur: F) -> dict[str, float]:
    out = {n: psi(ref[n].to_numpy().astype(np.float64), cur[n].to_numpy().astype(np.float64))
           for n in FEATURE_NAMES}  # fmt: skip
    out["prediction"] = psi(p_ref, p_cur)
    return out


def calibration_check(y: F, p: F, tol: float = 0.05) -> dict[str, float | bool]:
    ratio = m.calibration_ratio(y, p)
    return {"sum_p_over_sum_y": ratio, "ok": abs(ratio - 1) < tol, "n": int(len(y))}


def main() -> None:
    from bidengine.training.evaluate import load_variant

    s = load_split().oracle
    cols = ["day", "y_attr_w", *FEATURE_NAMES]
    ref = tables.window(*s.cal, cols)
    cur = tables.window(*s.test, cols)
    boosters, cal, _ = load_variant("champion")
    p_ref = cal.predict(lgbm.predict(boosters[0], tables.xmat(ref)))
    p_cur = cal.predict(lgbm.predict(boosters[0], tables.xmat(cur)))
    rep = drift_report(ref, cur, p_ref, p_cur)
    daily = {
        int(d): calibration_check(
            cur.filter(pl.col("day") == d)["y_attr_w"].to_numpy().astype(np.float64),
            p_cur[(cur["day"] == d).to_numpy()],
        )
        for d in cur["day"].unique().sort().to_list()
    }
    lines = ["# Drift and delayed calibration", "",
             "PSI per feature, reference = cal days vs current = test days "
             "(<0.1 calm, 0.1–0.25 moderate, >0.25 large).", "", "| feature | PSI |", "|---|---|"]  # fmt: skip
    lines += [f"| {k} | {v:.4f} |" for k, v in sorted(rep.items(), key=lambda t: -t[1])]
    lines += ["", "## Delayed calibration (labels fully matured)", "", "| day | Σp/Σy | within ±5% | n |",
              "|---|---|---|---|"]  # fmt: skip
    lines += [
        f"| {d} | {c['sum_p_over_sum_y']:.3f} | {c['ok']} | {c['n']:,} |" for d, c in daily.items()
    ]
    tables.REPORTS.mkdir(exist_ok=True)
    (tables.REPORTS / "drift.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (tables.REPORTS / "drift.json").write_text(json.dumps({"psi": rep, "calibration": daily}))
    try:  # optional richer HTML report
        from evidently.metric_preset import DataDriftPreset
        from evidently.report import Report

        r = Report(metrics=[DataDriftPreset()])
        r.run(reference_data=ref.select(FEATURE_NAMES).to_pandas(),
              current_data=cur.select(FEATURE_NAMES).to_pandas())  # fmt: skip
        r.save_html(str(tables.REPORTS / "drift_evidently.html"))
    except Exception:  # evidently missing or API changed: PSI report above is enough
        log.info("evidently report skipped")


if __name__ == "__main__":
    main()
