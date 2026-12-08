"""Property test: changing the future never changes past features (CONTEXT §5 R5)."""

from typing import Any

from hypothesis import given, settings
from hypothesis import strategies as st

from bidengine.features.library import DAY, replay

row_st = st.fixed_dictionaries(
    {
        "uid": st.integers(0, 5),
        "campaign": st.integers(0, 3),
        "time_since_last_click": st.integers(-1, 1000),
        **{f"cat{i}": st.integers(0, 4) for i in range(1, 10)},
    }
)


@st.composite
def stream(draw: Any) -> tuple[list[dict[str, Any]], list[int]]:
    n = draw(st.integers(2, 40))
    rows = draw(st.lists(row_st, min_size=n, max_size=n))
    gaps = draw(st.lists(st.integers(0, 3 * DAY), min_size=n, max_size=n))
    ts = 0
    for r, g in zip(rows, gaps, strict=True):
        ts += g
        r["timestamp"] = ts
    labels = draw(st.lists(st.integers(0, 1), min_size=n, max_size=n))
    return rows, labels


@settings(max_examples=60, deadline=None)
@given(stream(), st.integers(0, 39), st.data())
def test_future_changes_do_not_change_past(
    s: tuple[list[dict[str, Any]], list[int]], k: int, data: st.DataObject
) -> None:
    rows, labels = s
    k = min(k, len(rows) - 1)
    base = replay(rows, labels, maturity_s=7 * DAY)
    # perturb everything strictly after row k: users, campaigns, labels
    rows2 = [dict(r) for r in rows]
    labels2 = list(labels)
    for i in range(k + 1, len(rows)):
        rows2[i]["uid"] = data.draw(st.integers(0, 5))
        rows2[i]["campaign"] = data.draw(st.integers(0, 3))
        labels2[i] = data.draw(st.integers(0, 1))
    pert = replay(rows2, labels2, maturity_s=7 * DAY)
    assert base[: k + 1] == pert[: k + 1]


def test_unmatured_label_is_not_used() -> None:
    rows = [
        {"timestamp": 0, "uid": 1, "campaign": 1, "time_since_last_click": -1}
        | {f"cat{i}": 0 for i in range(1, 10)},
        {"timestamp": 100, "uid": 2, "campaign": 1, "time_since_last_click": -1}
        | {f"cat{i}": 0 for i in range(1, 10)},
    ]
    a = replay(rows, [1, 0], maturity_s=7 * DAY)
    b = replay(rows, [0, 0], maturity_s=7 * DAY)
    assert a[1]["f_camp_rate_asof"] == b[1]["f_camp_rate_asof"]  # label of row 0 not yet matured


def test_stats_label_window() -> None:
    from bidengine.features.library import stats_label

    assert stats_label(1, 100 + 3 * DAY, 100, 7 * DAY) == 1
    assert stats_label(1, 100 + 9 * DAY, 100, 7 * DAY) == 0  # converted too late for the window
    assert stats_label(0, -1, 100, 7 * DAY) == 0
