"""Reading windows of the feature table (lazy Polars scan; never the whole file at once)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import polars as pl
from numpy.typing import NDArray

from bidengine.config import ROOT
from bidengine.features.library import DAY, FEATURE_NAMES

FEATURES = ROOT / "data" / "processed" / "features.parquet"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
F = NDArray[np.float64]


def window(
    lo: int,
    hi: int,
    cols: list[str] | None = None,
    sample: int | None = None,
    seed: int = 0,
    path: Path = FEATURES,
) -> pl.DataFrame:
    lf = pl.scan_parquet(path).filter(pl.col("day").is_between(lo, hi))
    if cols:
        lf = lf.select(cols)
    df = lf.collect()
    if sample is not None and sample < df.height:
        df = (
            df.sample(n=sample, seed=seed).sort("timestamp")
            if "timestamp" in df.columns
            else (df.sample(n=sample, seed=seed))
        )
    return df


def xmat(df: pl.DataFrame) -> F:
    return df.select(FEATURE_NAMES).to_numpy().astype(np.float64)


def observed_label(df: pl.DataFrame, cutoff_day: int) -> F:
    """Production-realistic label: a positive only counts if its conversion had happened by the
    cutoff (labels visible at deployment). conversion_timestamp is -1 when there is none."""
    y = ((pl.col("y_attr_w") == 1) & (pl.col("conversion_timestamp") < cutoff_day * DAY)).cast(
        pl.Float64
    )
    return df.select(y.alias("y"))["y"].to_numpy()


def lineage() -> dict[str, str]:
    from bidengine.config import config_hash

    sha = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=ROOT
    ).stdout.strip()
    manifest = ROOT / "data" / "processed" / "MANIFEST.json"
    data_sha = json.loads(manifest.read_text())["source_sha256"][:12] if manifest.exists() else "?"
    return {"git_sha": sha or "uncommitted", "data_sha": data_sha, "config_hash": config_hash()}
