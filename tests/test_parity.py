"""Training/serving parity (CONTEXT §5 R10): replay fixture events through the online path and
compare with the offline batch features. Counts must be exact; rates within 1e-9."""

from pathlib import Path
from typing import Any

import polars as pl
import pytest

from bidengine.features.library import DAY, FEATURE_NAMES, replay
from bidengine.serving.stores import InMemoryStore

FIX = Path(__file__).parent / "fixtures" / "synthetic_events.csv"
MATURITY = 7 * DAY
KEEP = {"cat3": {v: i for i, v in enumerate(range(0, 60))}, "campaign": {c: c for c in range(20)}}
COUNT_FEATURES = {
    "f_user_n_imps",
    "f_user_first_seen",
    "f_camp_n_matured",
    "f_user_secs_since_last",
}


def _rows() -> tuple[list[dict[str, Any]], list[int]]:
    df = pl.read_csv(FIX).sort("timestamp")
    return df.to_dicts(), df["attribution"].to_list()


def _online(store: Any) -> list[dict[str, float]]:
    rows, labels = _rows()
    out = []
    for r, y in zip(rows, labels, strict=True):
        out.append(store.features(r))
        store.observe(r)
        store.label(r, y)
    return out


def _assert_equal(a: list[dict[str, float]], b: list[dict[str, float]]) -> None:
    assert len(a) == len(b)
    for ra, rb in zip(a, b, strict=True):
        for name in FEATURE_NAMES:
            if name in COUNT_FEATURES:
                assert ra[name] == rb[name], name
            else:
                assert ra[name] == pytest.approx(rb[name], abs=1e-9), name


def test_parity_in_memory() -> None:
    rows, labels = _rows()
    offline = replay(rows, labels, MATURITY, KEEP, 0.027)
    _assert_equal(offline, _online(InMemoryStore(MATURITY, KEEP, 0.027)))


def test_parity_redis_store() -> None:
    fakeredis = pytest.importorskip("fakeredis")
    from bidengine.serving.redis_store import RedisStore

    rows, labels = _rows()
    offline = replay(rows, labels, MATURITY, KEEP, 0.027)
    store = RedisStore(fakeredis.FakeRedis(), MATURITY, KEEP, prior=0.027)
    _assert_equal(offline, _online(store))
