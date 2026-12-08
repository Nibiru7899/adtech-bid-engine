"""`make features`: stream events in time order through the shared feature engine -> Parquet.

Output columns: key/meta (timestamp, day, y_attr_w, y_conv_w, conversion_timestamp, cost, cpo)
plus every `f_*` feature. Keep-sets for rare categories are fitted on the train window only.
Heavy (minutes on the full data): run in the background.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import duckdb
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

from bidengine.config import ROOT, load_features, load_split
from bidengine.features.batch import batch_features, stats_label_expr
from bidengine.features.library import (
    DAY,
    FEATURE_NAMES,
    FeatureEngine,
    build_vocab,
    stats_label,
)

EVENTS = ROOT / "data" / "processed" / "events.parquet"
FEATURES = ROOT / "data" / "processed" / "features.parquet"
KEEP_JSON = ROOT / "data" / "processed" / "feature_state.json"
META = ["timestamp", "day", "y_attr_w", "y_conv_w", "conversion_timestamp", "cost", "cpo"]


def fit_keep_and_prior(con: duckdb.DuckDBPyConnection) -> tuple[dict[str, dict[Any, int]], float]:
    """Rare-bucket keep-sets and the base rate, from the oracle TRAIN window only."""
    fc, w = load_features(), load_split().oracle
    lo, hi = w.train
    keep: dict[str, dict[Any, int]] = {}
    for c in fc.rare_cols:
        rows = con.execute(
            f"SELECT {c}, count(*) FROM e WHERE day BETWEEN {lo} AND {hi} GROUP BY 1"
        ).fetchall()
        keep[c] = build_vocab({r[0]: r[1] for r in rows}, fc.rare_min_freq)
    row = con.execute(
        f"SELECT avg(CASE WHEN attribution=1 AND conversion_timestamp>=0 AND conversion_timestamp-timestamp<={fc.maturity_days * DAY} THEN 1.0 ELSE 0.0 END) FROM e WHERE day BETWEEN {lo} AND {hi}"
    ).fetchall()[0]
    assert row is not None
    return keep, float(row[0])


COLS = ["timestamp", "day", "uid", "campaign", "attribution", "conversion",
        "conversion_timestamp", "cost", "cpo", "time_since_last_click",
        *[f"cat{i}" for i in range(1, 10)]]  # fmt: skip


def build(
    events: Path = EVENTS,
    out: Path = FEATURES,
    limit: int | None = None,
    engine: str = "batch",
) -> dict[str, Any]:
    """Build the feature table. `engine="batch"` (default) is the vectorized Polars path;
    `engine="stream"` replays rows through the reference engine (slow; kept for audits).
    tests/test_batch_parity.py proves both produce the same features."""
    fc = load_features()
    con = duckdb.connect()
    con.execute("SET memory_limit='8GB'")
    con.execute(f"CREATE VIEW e AS SELECT * FROM read_parquet('{events.as_posix()}')")
    keep, prior = fit_keep_and_prior(con)
    maturity = fc.maturity_days * DAY
    q = f"SELECT {', '.join(COLS)} FROM e ORDER BY timestamp"
    if limit:
        q += f" LIMIT {limit}"
    out.parent.mkdir(parents=True, exist_ok=True)
    if engine == "batch":
        n = _build_batch(con, q, out, keep, prior, maturity, fc.alpha)
    elif engine == "stream":
        n = _build_stream(con, q, out, keep, prior, maturity, fc.alpha, fc.chunk_rows)
    else:
        raise ValueError(f"unknown engine {engine!r}")
    state = {
        "rows": n,
        "prior": prior,
        "keep": {k: {str(a): b for a, b in v.items()} for k, v in keep.items()},
    }
    KEEP_JSON.write_text(json.dumps(state))
    return {"rows": n, "prior": prior, "engine": engine}


def _build_batch(
    con: duckdb.DuckDBPyConnection,
    q: str,
    out: Path,
    keep: dict[str, dict[Any, int]],
    prior: float,
    maturity: int,
    alpha: float,
) -> int:
    events = pl.from_arrow(con.sql(q).to_arrow_table())
    assert isinstance(events, pl.DataFrame)
    labels = events.select(stats_label_expr(maturity).alias("y"))["y"]
    feats = batch_features(events, labels, maturity, keep, alpha=alpha, prior=prior)
    meta = events.select(
        "timestamp",
        "day",
        pl.col("attribution").alias("y_attr_w"),
        pl.col("conversion").alias("y_conv_w"),
        "conversion_timestamp",
        "cost",
        "cpo",
    )
    pl.concat([meta, feats], how="horizontal").write_parquet(out, compression="zstd")
    return events.height


def _build_stream(
    con: duckdb.DuckDBPyConnection,
    q: str,
    out: Path,
    keep: dict[str, dict[Any, int]],
    prior: float,
    maturity: int,
    alpha: float,
    chunk_rows: int,
) -> int:
    eng = FeatureEngine(maturity, keep, prior)
    eng.campaigns.alpha = alpha
    reader = con.sql(q).to_arrow_reader(chunk_rows)
    writer: pq.ParquetWriter | None = None
    n = 0
    for batch in reader:
        d = batch.to_pydict()
        feats: dict[str, list[float]] = {name: [] for name in FEATURE_NAMES}
        for i in range(batch.num_rows):
            row = {c: d[c][i] for c in COLS}
            f = eng.features(row)
            for name in FEATURE_NAMES:
                feats[name].append(f[name])
            eng.update(
                row,
                stats_label(
                    int(row["attribution"]),
                    int(row["conversion_timestamp"]),
                    int(row["timestamp"]),
                    maturity,
                ),
            )
        table = pa.table(
            {
                "timestamp": d["timestamp"],
                "day": d["day"],
                "y_attr_w": d["attribution"],
                "y_conv_w": d["conversion"],
                "conversion_timestamp": d["conversion_timestamp"],
                "cost": d["cost"],
                "cpo": d["cpo"],
                **feats,
            }
        )
        writer = writer or pq.ParquetWriter(out, table.schema, compression="zstd")
        writer.write_table(table)
        n += batch.num_rows
    if writer:
        writer.close()
    return n


if __name__ == "__main__":
    engine = sys.argv[1] if len(sys.argv) > 1 else "batch"
    sys.stdout.write(f"{build(engine=engine)}{chr(10)}")
