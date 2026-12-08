"""The fast Polars feature builder must match the streaming reference engine exactly.

Counts must be identical; rates and trig features within 1e-9. Run on the synthetic fixture and
on the real 50k-row Criteo slice (which has real user repeats, ties and campaign skew).
"""

from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

from bidengine.features.batch import batch_features, stats_label_expr
from bidengine.features.library import DAY, FEATURE_NAMES, build_vocab, replay, stats_label

FIX = Path(__file__).parent / "fixtures"
COUNTS = {"f_user_n_imps", "f_user_first_seen", "f_camp_n_matured", "f_user_secs_since_last"}


def _load(name: str, n: int | None = None) -> pl.DataFrame:
    df = pl.read_csv(FIX / name)
    if n:
        df = df.head(n)
    return df.with_row_index("_order").sort("timestamp", "_order", maintain_order=True)


def _vocab(df: pl.DataFrame) -> dict[str, dict[Any, int]]:
    out: dict[str, dict[Any, int]] = {}
    for c in ["campaign", "cat3", "cat7"]:
        counts = dict(df.group_by(c).len().iter_rows())
        out[c] = build_vocab(counts, min_freq=3)
    return out


@pytest.mark.parametrize(
    ("fixture", "n"), [("synthetic_events.csv", None), ("real_slice.csv", 20_000)]
)
def test_batch_equals_streaming(fixture: str, n: int | None) -> None:
    if not (FIX / fixture).exists():
        pytest.skip(f"{fixture} not present")
    df = _load(fixture, n)
    maturity = 3600 if fixture == "real_slice.csv" else 7 * DAY  # real slice spans < 1 day
    keep = _vocab(df)
    labels = df.select(stats_label_expr(maturity).alias("y"))["y"]
    rows = df.to_dicts()
    ref_labels = [
        stats_label(r["attribution"], r["conversion_timestamp"], r["timestamp"], maturity)
        for r in rows
    ]
    assert labels.to_list() == ref_labels
    ref = replay(rows, ref_labels, maturity, keep, 0.03)
    fast = batch_features(df, labels, maturity, keep, prior=0.03)
    assert fast.columns == FEATURE_NAMES
    for name in FEATURE_NAMES:
        a = np.array([r[name] for r in ref])
        b = fast[name].to_numpy()
        if name in COUNTS:
            assert np.array_equal(a, b), name
        else:
            assert np.allclose(a, b, atol=1e-9, rtol=0), name
    # the campaign statistic must actually be exercised, or the test proves nothing
    assert fast["f_camp_n_matured"].max() > 0


def test_rejects_zero_maturity() -> None:
    df = _load("synthetic_events.csv", 10)
    with pytest.raises(ValueError):
        batch_features(df, pl.Series([0] * 10), 0)
