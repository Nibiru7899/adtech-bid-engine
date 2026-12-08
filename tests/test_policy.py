import math

import pytest
from hypothesis import given
from hypothesis import strategies as st

from bidengine.serving.policy import compute_bid


@given(
    st.floats(allow_nan=True, allow_infinity=True),
    st.floats(allow_nan=True, allow_infinity=True),
)
def test_bid_always_within_bounds(p: float, cpo: float) -> None:
    b = compute_bid(p, cpo, 1.0, 0.001, 0.05)
    assert 0.001 <= b <= 0.05 and math.isfinite(b)


def test_policy_values() -> None:
    assert compute_bid(0.01, 1.0, 1.0, 0.001, 0.05) == pytest.approx(0.01)
    assert compute_bid(0.9, 1.0, 1.0, 0.001, 0.05) == 0.05
    assert compute_bid(float("nan"), 1.0, 1.0, 0.001, 0.05) == 0.001
