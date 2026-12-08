"""Promotion gate: a challenger model replaces `models/champion` only if every gate passes.

Both models are scored on the SAME recent labelled window (configs/promotion.yaml; default the
oracle cal days, never the test days). Gates, all of which must pass:
  1. schema      - the challenger's feature list is identical to the champion's;
  2. no NaN      - the challenger produces no NaN predictions on the window;
  3. NE          - NE(challenger) - NE(champion), 95% paired bootstrap over whole days, has an upper
                   bound below `max_ne_regression` (it is not meaningfully worse);
  4. calibration - |Σp/Σy - 1| of the challenger is below `max_calibration_error`.

    python -m bidengine.training.promote --challenger models/prod           # dry run: table only
    python -m bidengine.training.promote --challenger models/prod --apply   # archive + swap + report

The gate logic is the pure function `decide`, so it is unit-tested without any data files.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import structlog
import yaml
from numpy.typing import NDArray
from pydantic import BaseModel

from bidengine import metrics as m
from bidengine.config import CONFIGS, ROOT, load_split

log = structlog.get_logger()
F = NDArray[np.float64]


class PromotionConfig(BaseModel):
    window: tuple[int, int] | None = None  # None = the oracle cal days
    label: str = "y_attr_w"
    max_ne_regression: float = 0.002
    max_calibration_error: float = 0.05
    n_boot: int = 200
    seed: int = 0
    champion_dir: str = "models/champion"
    archive_dir: str = "models/archive"


def load_promotion(path: Path = CONFIGS / "promotion.yaml") -> PromotionConfig:
    data: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return PromotionConfig.model_validate(data)


@dataclass(frozen=True)
class ModelMetrics:
    """What the gate needs to know about one model, measured on the promotion window."""

    name: str
    features: list[str]
    ne: float
    calibration_ratio: float  # Σp/Σy
    n_nan: int
    # NE(this) - NE(champion) with a paired by-day bootstrap range: (point, lo, hi). Set on the
    # challenger only; the champion's is None.
    ne_delta: tuple[float, float, float] | None = None


@dataclass(frozen=True)
class Gate:
    name: str
    passed: bool
    value: str
    threshold: str


@dataclass(frozen=True)
class Decision:
    promote: bool
    gates: list[Gate] = field(default_factory=list)

    def table(self) -> str:
        rows = ["| gate | result | measured | must be |", "|---|---|---|---|"]
        rows += [
            f"| {g.name} | {'PASS' if g.passed else 'FAIL'} | {g.value} | {g.threshold} |"
            for g in self.gates
        ]
        verdict = "PROMOTE" if self.promote else "REJECT (champion stays)"
        return "\n".join([*rows, "", f"**Decision: {verdict}**"])


def decide(champion: ModelMetrics, challenger: ModelMetrics, cfg: PromotionConfig) -> Decision:
    """Pure gate logic: promote only if schema, NaN, NE and calibration gates all pass."""
    gates: list[Gate] = []

    same = challenger.features == champion.features
    gates.append(
        Gate(
            "schema",
            same,
            f"{len(challenger.features)} features" + ("" if same else " (differs from champion)"),
            f"identical to champion ({len(champion.features)} features)",
        )
    )

    gates.append(Gate("no NaN predictions", challenger.n_nan == 0, f"{challenger.n_nan:,}", "0"))

    if challenger.ne_delta is None:
        gates.append(Gate("NE vs champion", False, "not computed", "paired delta required"))
    else:
        point, lo, hi = challenger.ne_delta
        ok = math.isfinite(hi) and hi < cfg.max_ne_regression
        gates.append(
            Gate(
                "NE vs champion",
                ok,
                f"Δ {point:+.5f} [{lo:+.5f}, {hi:+.5f}]",
                f"CI upper < {cfg.max_ne_regression:+.5f}",
            )
        )

    err = abs(challenger.calibration_ratio - 1.0)
    gates.append(
        Gate(
            "calibration Σp/Σy",
            math.isfinite(err) and err < cfg.max_calibration_error,
            f"{challenger.calibration_ratio:.4f} (|·-1| = {err:.4f})",
            f"|Σp/Σy - 1| < {cfg.max_calibration_error}",
        )
    )
    return Decision(all(g.passed for g in gates), gates)


# ---------------------------------------------------------------- scoring (reads data + models)


def resolve_window(cfg: PromotionConfig) -> tuple[int, int]:
    """The promotion window; refuses anything that touches a test window."""
    split = load_split()
    lo, hi = cfg.window if cfg.window is not None else split.oracle.cal
    for tlo, thi in (split.oracle.test, split.production_realistic.test):
        if lo <= thi and hi >= tlo:
            raise ValueError(f"promotion window [{lo}, {hi}] overlaps test days [{tlo}, {thi}]")
    return int(lo), int(hi)


def _load(model_dir: Path) -> tuple[Any, Any, dict[str, Any]]:
    import joblib
    import lightgbm as lgb

    meta: dict[str, Any] = json.loads((model_dir / "meta.json").read_text(encoding="utf-8"))
    booster = lgb.Booster(model_file=str(model_dir / f"lgbm_seed{meta['champion_seed']}.txt"))
    return booster, joblib.load(model_dir / "calibrator.joblib"), meta


def _predict(model_dir: Path, df: Any) -> tuple[F, dict[str, Any]]:
    """Calibrated p for each row, exactly as the server computes it (champion seed + calibrator).
    If a feature the model needs is missing from the table, every prediction is NaN."""
    booster, calibrator, meta = _load(model_dir)
    feats: list[str] = meta["features"]
    if not set(feats) <= set(df.columns):
        return np.full(df.height, np.nan), meta
    x = df.select(feats).to_numpy().astype(np.float64)
    raw = np.asarray(booster.predict(x, num_iteration=booster.best_iteration), dtype=np.float64)
    return np.asarray(calibrator.predict(raw), dtype=np.float64), meta


def score(
    champion_dir: Path, challenger_dir: Path, cfg: PromotionConfig
) -> tuple[ModelMetrics, ModelMetrics, dict[str, Any]]:
    from bidengine.training import tables

    lo, hi = resolve_window(cfg)
    metas = [
        json.loads((d / "meta.json").read_text(encoding="utf-8"))
        for d in (champion_dir, challenger_dir)
    ]
    cols = sorted({"day", cfg.label, *metas[0]["features"], *metas[1]["features"]})
    available = set(tables.window(lo, lo, None).columns) if False else None  # noqa: F841
    import polars as pl

    schema_cols = set(pl.scan_parquet(tables.FEATURES).collect_schema().names())
    df = tables.window(lo, hi, [c for c in cols if c in schema_cols])
    y = df[cfg.label].to_numpy().astype(np.float64)
    day = df["day"].to_numpy().astype(np.float64)

    p_champ, meta_c = _predict(champion_dir, df)
    p_chall, meta_n = _predict(challenger_dir, df)
    # same denominator for both NEs (the champion's train base rate), so the delta is pure LogLoss
    base = float(meta_c["train_base_rate"])

    def ne(yy: F, pp: F) -> float:
        return m.normalized_entropy(yy, pp, base)

    delta = m.paired_bootstrap_delta(
        ne, y, p_chall, p_champ, day, n_boot=cfg.n_boot, seed=cfg.seed
    )
    champ = ModelMetrics(
        champion_dir.name, list(meta_c["features"]), ne(y, p_champ),
        m.calibration_ratio(y, p_champ), int(np.isnan(p_champ).sum()),
    )  # fmt: skip
    chall = ModelMetrics(
        challenger_dir.name, list(meta_n["features"]), ne(y, p_chall),
        m.calibration_ratio(y, p_chall), int(np.isnan(p_chall).sum()), delta,
    )  # fmt: skip
    info: dict[str, Any] = {
        "window": [lo, hi],
        "rows": int(len(y)),
        "positives": int(y.sum()),
        "days": sorted({int(d) for d in np.unique(day)}),
        "base_rate": base,
        "ece": {
            champion_dir.name: m.ece_equal_mass(y, p_champ),
            challenger_dir.name: m.ece_equal_mass(y, p_chall)
            if not np.isnan(p_chall).any()
            else float("nan"),
        },
        "meta": {champion_dir.name: meta_c, challenger_dir.name: meta_n},
    }
    return champ, chall, info


# ---------------------------------------------------------------- apply (filesystem only)


def apply_promotion(champion_dir: Path, challenger_dir: Path, archive_root: Path, stamp: str) -> Path:
    """Archive the current champion to archive_root/stamp, then replace it with the challenger.
    The challenger is staged first so a failed copy never leaves an empty champion."""
    archive = archive_root / stamp
    if archive.exists():
        raise FileExistsError(archive)
    archive_root.mkdir(parents=True, exist_ok=True)
    shutil.copytree(champion_dir, archive)
    staging = champion_dir.with_name(champion_dir.name + ".staging")
    if staging.exists():
        shutil.rmtree(staging)
    shutil.copytree(challenger_dir, staging)
    meta_path = staging / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["promoted_from"] = challenger_dir.name
    meta["promoted_at"] = stamp
    meta["previous_champion_archive"] = str(archive.relative_to(archive_root.parent))
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    shutil.rmtree(champion_dir)
    staging.rename(champion_dir)
    return archive


def _lineage_rows(info: dict[str, Any]) -> list[str]:
    from bidengine.training import tables

    lin = tables.lineage()
    rows = [
        f"- Run: git `{lin['git_sha']}`, data `{lin['data_sha']}`, config `{lin['config_hash']}`",
    ]
    for name, meta in info["meta"].items():
        rows.append(
            f"- `{name}`: variant `{meta.get('variant')}`, train days {meta.get('train_days')}, "
            f"calibrator `{meta.get('calibrator')}`, git `{meta.get('git_sha')}`, "
            f"data `{meta.get('data_sha')}`, config `{meta.get('config_hash')}`"
        )
    return rows


def render(
    decision: Decision,
    champ: ModelMetrics,
    chall: ModelMetrics,
    info: dict[str, Any],
    cfg: PromotionConfig,
) -> str:
    lo, hi = info["window"]
    lines = [
        f"Window: days {lo}-{hi} (label `{cfg.label}`), {info['rows']:,} impressions, "
        f"{info['positives']:,} positives. NE uses the champion's train base rate "
        f"{info['base_rate']:.5f} for both models.",
        "",
        "| model | NE | Σp/Σy | ECE | NaN predictions |",
        "|---|---|---|---|---|",
    ]
    for mm in (champ, chall):
        lines.append(
            f"| {mm.name} | {mm.ne:.5f} | {mm.calibration_ratio:.4f} | "
            f"{info['ece'][mm.name]:.5f} | {mm.n_nan:,} |"
        )
    return "\n".join([*lines, "", decision.table()])


def write_report(
    path: Path,
    body: str,
    info: dict[str, Any],
    stamp: str,
    action: str,
) -> None:
    text = "\n".join(
        [
            "# Model promotion",
            "",
            f"Generated {stamp} by `python -m bidengine.training.promote --apply`.",
            "",
            "Plain English: a new model only replaces the live one if, on the same recent labelled "
            "days, it is not meaningfully less accurate (NE), its predicted conversion total is "
            "within 5% of what really happened (Σp/Σy), it expects exactly the same inputs, and "
            "it never outputs NaN. NE = LogLoss divided by the LogLoss of always guessing the "
            "base rate (lower is better); Σp/Σy = predicted conversions / real ones (1.0 = "
            "perfect).",
            "",
            body,
            "",
            f"Action: {action}",
            "",
            "## Lineage",
            *_lineage_rows(info),
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _resolve(p: str) -> Path:
    path = Path(p)
    return (path if path.is_absolute() else ROOT / path).resolve()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0] if __doc__ else None)
    ap.add_argument("--challenger", required=True, help="model dir, e.g. models/prod")
    ap.add_argument("--apply", action="store_true", help="archive champion and swap if gates pass")
    ap.add_argument("--config", default=str(CONFIGS / "promotion.yaml"))
    args = ap.parse_args(argv)

    cfg = load_promotion(Path(args.config))
    champion_dir, challenger_dir = _resolve(cfg.champion_dir), _resolve(args.challenger)
    if champion_dir == challenger_dir:
        raise SystemExit("challenger is the champion directory; nothing to promote")
    if not (challenger_dir / "meta.json").exists():
        raise SystemExit(f"no meta.json in {challenger_dir}")

    champ, chall, info = score(champion_dir, challenger_dir, cfg)
    decision = decide(champ, chall, cfg)
    body = render(decision, champ, chall, info, cfg)
    log.info("promotion_decision", promote=decision.promote, challenger=chall.name)
    sys.stdout.write(body + "\n")

    if not args.apply:
        sys.stdout.write("\nDry run: nothing changed. Re-run with --apply to act on it.\n")
        return 0

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    if decision.promote:
        archive = apply_promotion(champion_dir, challenger_dir, _resolve(cfg.archive_dir), stamp)
        action = (
            f"promoted `{chall.name}` to `{champion_dir.name}`; previous champion archived to "
            f"`{archive.relative_to(ROOT).as_posix()}`. Roll it out with a rolling restart "
            "(deploy/README.md)."
        )
    else:
        action = "rejected; `models/champion` was not changed."
    write_report(ROOT / "reports" / "promotion.md", body, info, stamp, action)
    sys.stdout.write(f"\n{action}\nWrote reports/promotion.md\n")
    return 0 if decision.promote else 2


if __name__ == "__main__":
    raise SystemExit(main())
