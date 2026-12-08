import numpy as np
import pytest

from bidengine.training import bidding, calibration


def test_hard_replay_toy_hand_computed() -> None:
    # 5 impressions. bid = cpo*p. Wins where bid >= cost.
    cpo = np.array([10.0] * 5)
    p = np.array([0.5, 0.1, 0.3, 0.05, 0.2])
    y = np.array([1.0, 0.0, 0.0, 0.0, 1.0])
    cost = np.array([4.0, 2.0, 2.0, 1.0, 3.0])
    b = bidding.bids(p, cpo, scale=1.0, floor=0.0, cap=100.0)  # [5, 1, 3, 0.5, 2]
    r = bidding.hard_replay(b, y, cost, cpo)
    # wins: rows 0 (5>=4) and 2 (3>=2). profit = (10*1-4) + (10*0-2) = 4; spend = 6
    assert (r.wins, r.spend, r.profit) == (2, 6.0, 4.0)
    assert r.roi == pytest.approx(4 / 6)
    capped = bidding.hard_replay(b, y, cost, cpo, budget=4.0)
    assert (capped.wins, capped.spend, capped.profit) == (1, 4.0, 6.0)


def test_bids_are_clipped() -> None:
    b = bidding.bids(np.array([0.0, 1.0]), np.array([10.0, 1e9]), 1.0, floor=0.01, cap=5.0)
    assert list(b) == [0.01, 5.0]


def test_eu_increases_with_bid_when_value_exceeds_cost() -> None:
    p, cpo, cost = np.array([0.5]), np.array([10.0]), np.array([1.0])
    lo = bidding.expected_utility(p, np.array([1.0]), cost, cpo, sigma=0.5)
    hi = bidding.expected_utility(p, np.array([5.0]), cost, cpo, sigma=0.5)
    assert hi > lo


def test_temperature_fixes_overconfidence() -> None:
    rng = np.random.default_rng(0)
    true_p = rng.beta(1, 30, 40_000)
    y = (rng.random(40_000) < true_p).astype(float)
    over = np.clip(true_p * 1.5, 1e-6, 0.99)  # 50% overconfident
    for name in ("platt", "temperature", "isotonic"):
        q = calibration.CALIBRATORS[name]().fit(over, y).predict(over)
        assert abs(q.sum() / y.sum() - 1) < 0.1, name
