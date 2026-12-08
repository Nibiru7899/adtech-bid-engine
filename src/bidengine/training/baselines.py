"""Baselines: global rate, per-campaign rate, hashed-feature logistic regression."""

import json
import subprocess
from pathlib import Path

import duckdb
import numpy as np
from numpy.typing import NDArray
from sklearn.feature_extraction import FeatureHasher
from sklearn.linear_model import LogisticRegression

from bidengine import metrics as m
from bidengine.config import ROOT, config_hash, load_split

EVENTS = ROOT / "data" / "processed" / "events.parquet"
REPORT = ROOT / "reports" / "baselines.md"
CATS = [f"cat{i}" for i in range(1, 10)]
LR_TRAIN_ROWS = 2_000_000  # uniform sample of train, fixed seed, for speed
SEED = 0
F = NDArray[np.float64]


def _fetch(
    con: duckdb.DuckDBPyConnection, lo: int, hi: int, sample: int | None = None
) -> dict[str, F]:
    cols = ["campaign", "attribution", *CATS]
    q = f"SELECT {', '.join(cols)} FROM e WHERE day BETWEEN {lo} AND {hi}"
    if sample:
        q += f" USING SAMPLE {sample} ROWS (reservoir, {SEED})"
    t = con.execute(q).fetchnumpy()
    return {k: np.asarray(v) for k, v in t.items()}


def _hash(d: dict[str, F]) -> object:
    n = len(d["campaign"])
    rows = ([f"campaign={d['campaign'][i]}", *[f"{c}={d[c][i]}" for c in CATS]] for i in range(n))
    return FeatureHasher(n_features=2**20, input_type="string", alternate_sign=False).transform(
        rows
    )


def f(t: tuple[float, ...]) -> str:
    return f"{t[0]:.5f} [{t[1]:.5f}, {t[2]:.5f}]"


def run() -> None:
    cfg = load_split()
    w = cfg.oracle
    con = duckdb.connect()
    con.execute("SET memory_limit='8GB'")
    con.execute(f"CREATE VIEW e AS SELECT * FROM read_parquet('{EVENTS.as_posix()}')")

    row = con.execute(
        f"SELECT avg(attribution) FROM e WHERE day BETWEEN {w.train[0]} AND {w.train[1]}"
    ).fetchone()
    assert row is not None
    base = float(row[0])
    camp = {
        int(c): (k, n)
        for c, k, n in con.execute(
            f"SELECT campaign, sum(attribution), count(*) FROM e "
            f"WHERE day BETWEEN {w.train[0]} AND {w.train[1]} GROUP BY 1"
        ).fetchall()
    }
    alpha = 100.0  # smoothing strength (fixed, not tuned)

    tr = _fetch(con, *w.train, sample=LR_TRAIN_ROWS)
    lr = LogisticRegression(C=1.0, solver="saga", max_iter=30, tol=1e-3)
    lr.fit(_hash(tr), tr["attribution"])

    sizes = {}
    lines = [
        "# Baselines",
        "",
        f"Label `attribution`, W={cfg.window_days}d. Config hash `{config_hash()}`, git SHA `{_sha()}`, "
        f"data sha256 `{_data_sha()[:12]}`. Oracle split (train {w.train}, cal {w.cal}, test {w.test}).",
        f"Train base rate p̄ = {base:.5f}. LR trained on a {LR_TRAIN_ROWS:,}-row uniform sample of "
        "train (seed 0); the campaign rate is the train-period rate smoothed with α=100 (the "
        "as-of rolling version is built in Session 2). Nothing was tuned on test.",
        "",
    ]
    for name, (lo, hi) in {"cal": w.cal, "test": w.test}.items():
        d = _fetch(con, lo, hi)
        y = d["attribution"]
        sizes[name] = (len(y), int(y.sum()))
        preds = {
            "global rate": np.full(len(y), base),
            "campaign rate (smoothed)": np.array(
                [
                    (camp.get(int(c), (0, 0))[0] + alpha * base)
                    / (camp.get(int(c), (0, 0))[1] + alpha)
                    for c in d["campaign"]
                ]
            ),
            "hashed LR": lr.predict_proba(_hash(d))[:, 1],
        }
        lines += [
            f"## {name} days {lo}–{hi}: {sizes[name][0]:,} rows, {sizes[name][1]:,} positives",
            "",
            "| model | LogLoss | NE | PR-AUC | ROC-AUC | ECE | Σp/Σy |",
            "|---|---|---|---|---|---|---|",
        ]
        for mn, p in preds.items():
            ll = m.bootstrap_ci(m.logloss, y, p, n_boot=100)
            ne = m.bootstrap_ci(lambda a, b: m.normalized_entropy(a, b, base), y, p, n_boot=100)
            pr = m.bootstrap_ci(m.pr_auc, y, p, n_boot=100)
            ra = m.bootstrap_ci(m.roc_auc, y, p, n_boot=100) if mn != "global rate" else (0.5,) * 3
            ec = m.bootstrap_ci(m.ece_equal_mass, y, p, n_boot=100)
            cr = m.calibration_ratio(y, p)
            lines.append(f"| {mn} | {f(ll)} | {f(ne)} | {f(pr)} | {f(ra)} | {f(ec)} | {cr:.3f} |")
        lines.append("")
    lines += [
        "Definitions: LogLoss = average surprise at what happened; NE = LogLoss / LogLoss of always "
        "predicting p̄ (<1 beats it); PR-AUC = ranking quality for rare positives; ROC-AUC = chance a "
        "converter outranks a non-converter; ECE = average gap between predicted and real rate over "
        "20 equal-count bins; Σp/Σy = predicted conversions / real ones. Brackets are 95% bootstrap "
        "ranges over impressions (100 resamples, seed 0).",
    ]
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (REPORT.parent / "baselines.json").write_text(json.dumps(sizes))


def _sha() -> str:
    r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    return r.stdout.strip() or "uncommitted"


def _data_sha() -> str:
    return str(json.loads((Path(EVENTS).parent / "MANIFEST.json").read_text())["source_sha256"])


if __name__ == "__main__":
    run()
