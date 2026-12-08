"""Vectorized offline features: the same definitions as the streaming engine, in Polars.

The streaming `FeatureEngine` (library.py) is the reference: serving uses it row by row, and it is
easy to prove leak-free. Replaying 16.5M rows through it in Python takes minutes and does not
scale, so offline builds use this module instead. `tests/test_batch_parity.py` asserts that both
give identical features on real and synthetic events, so the speed-up cannot introduce skew.

Mapping to the streaming definitions (rows sorted by timestamp, ties kept in input order):
- user counters: how many earlier rows the same uid has, and the time since its previous row.
- campaign as-of rate: rows of the same campaign whose label has matured by this row's time
  (t_row + maturity_s <= t), via a backward as-of join on per-campaign cumulative counts.
- categoricals: dense codes from the train-window vocabulary; unknown -> -1.
No I/O here: callers pass a DataFrame in and get a DataFrame back.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import polars as pl

from bidengine.features.library import ALPHA, CAT_COLS, DAY, FEATURE_NAMES, PRIOR


def stats_label_expr(maturity_s: int) -> pl.Expr:
    """Vectorized `library.stats_label`: attributed and converted within the stats window."""
    conv = pl.col("conversion_timestamp")
    return (
        (pl.col("attribution") == 1) & (conv >= 0) & ((conv - pl.col("timestamp")) <= maturity_s)
    ).cast(pl.Int64)


def _code(col: str, vocab: Mapping[Any, int] | None) -> pl.Expr:
    if vocab is None:
        return pl.col(col).fill_null(0).cast(pl.Float64)
    keys = list(vocab.keys())
    vals = [float(v) for v in vocab.values()]
    return pl.col(col).replace_strict(keys, vals, default=-1.0, return_dtype=pl.Float64)


def batch_features(
    events: pl.DataFrame,
    labels: pl.Series,
    maturity_s: int,
    keep: Mapping[str, Mapping[Any, int]] | None = None,
    alpha: float = ALPHA,
    prior: float = PRIOR,
) -> pl.DataFrame:
    """Features for every row of `events` (must already be sorted by timestamp).

    `labels` is the per-row label fed to the campaign statistic (same length as `events`).
    Returns a frame with FEATURE_NAMES in order, one row per input row, input order kept.
    """
    if maturity_s <= 0:
        raise ValueError("maturity_s must be positive, or a row could count its own label")
    keep = keep or {}
    df = events.with_columns(
        pl.int_range(pl.len(), dtype=pl.Int64).alias("_i"),
        labels.cast(pl.Int64).alias("_y"),
    )
    two_pi = 2 * math.pi
    frac = (pl.col("timestamp") % DAY) / DAY
    df = df.with_columns(
        pl.col("time_since_last_click").fill_null(-1).cast(pl.Float64).alias("f_ctx_tslc"),
        (frac * two_pi).sin().alias("f_time_day_sin"),
        (frac * two_pi).cos().alias("f_time_day_cos"),
        ((pl.col("timestamp") // DAY) % 7).cast(pl.Float64).alias("f_time_dow"),
        pl.int_range(pl.len(), dtype=pl.Int64).over("uid").cast(pl.Float64).alias("f_user_n_imps"),
        (pl.col("timestamp") - pl.col("timestamp").shift(1).over("uid"))
        .fill_null(-1)
        .cast(pl.Float64)
        .alias("f_user_secs_since_last"),
    ).with_columns(
        (pl.col("f_user_n_imps") == 0).cast(pl.Float64).alias("f_user_first_seen"),
    )

    # Campaign as-of statistic. Right side: per campaign, cumulative (n, k) up to each mature time.
    matured = (
        df.select(
            pl.col("campaign"),
            (pl.col("timestamp") + maturity_s).alias("_mt"),
            pl.col("_y"),
        )
        .group_by("campaign", "_mt")
        .agg(pl.len().alias("_n"), pl.col("_y").sum().alias("_k"))
        .sort("campaign", "_mt")
        .with_columns(
            pl.col("_n").cum_sum().over("campaign").alias("_cn"),
            pl.col("_k").cum_sum().over("campaign").alias("_ck"),
        )
        .select("campaign", "_mt", "_cn", "_ck")
        .sort("_mt")
    )
    left = df.select("_i", "campaign", pl.col("timestamp").alias("_mt")).sort("_mt")
    joined = left.join_asof(
        matured, on="_mt", by="campaign", strategy="backward", check_sortedness=False
    ).select(
        "_i",
        pl.col("_cn").fill_null(0).cast(pl.Float64).alias("f_camp_n_matured"),
        pl.col("_ck").fill_null(0).cast(pl.Float64).alias("_k_m"),
    )
    df = df.join(joined, on="_i", how="left").sort("_i")
    df = df.with_columns(
        ((pl.col("_k_m") + alpha * prior) / (pl.col("f_camp_n_matured") + alpha)).alias(
            "f_camp_rate_asof"
        ),
        *[_code(c, keep.get(c)).alias(f"f_{c}") for c in CAT_COLS],
        _code("campaign", keep.get("campaign")).alias("f_campaign"),
    )
    return df.select(FEATURE_NAMES)
