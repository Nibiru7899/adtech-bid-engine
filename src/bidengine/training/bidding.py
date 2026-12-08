"""Bidding value in money units: hard replay and Expected Utility (CONTEXT §6.2).

All profit numbers are RELATIVE comparisons on logged traffic (the log contains only auctions the
logging bidder won), never absolute money or expected uplift (R3, R4).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.stats import norm

F = NDArray[np.float64]


@dataclass(frozen=True)
class ReplayResult:
    wins: int
    spend: float
    profit: float
    roi: float


def bids(p: F, cpo: F, scale: float, floor: float, cap: float) -> F:
    """b = CPO * p * s, always clipped to [floor, cap]."""
    out: F = np.clip(cpo * p * scale, floor, cap)
    return out


def hard_replay(bid: F, y: F, cost: F, cpo: F, budget: float | None = None) -> ReplayResult:
    """Win an impression when bid >= logged cost. Rows must be in time order.

    profit = sum over wins of (cpo * y - cost); roi = profit / spend. With `budget`, the replay
    stops winning once cumulative spend would exceed it.
    """
    win = bid >= cost
    if budget is not None:
        spend_so_far = np.cumsum(np.where(win, cost, 0.0))
        win = win & (spend_so_far <= budget)
    spend = float(cost[win].sum())
    profit = float((cpo[win] * y[win] - cost[win]).sum())
    return ReplayResult(int(win.sum()), spend, profit, profit / spend if spend > 0 else 0.0)


def expected_utility(p: F, bid: F, cost: F, cpo: F, sigma: float) -> float:
    """Expected profit in a second-price auction with a smoothed win probability.

    ASSUMPTION (verify against Chapelle 2015 before quoting): the competing market price m is
    log-normal with median equal to the logged cost and log-scale `sigma`. Then for one impression
        EU = (v*p) * P(m <= b) - E[m ; m <= b],  v = cpo,
        P(m <= b)  = Phi((ln b - mu) / sigma),            mu = ln(cost)
        E[m; m<=b] = exp(mu + sigma^2/2) * Phi((ln b - mu - sigma^2) / sigma).
    Report EU across a sweep of sigma; the conclusion should not hinge on one value.
    """
    mu = np.log(cost)
    lb = np.log(bid)
    p_win = norm.cdf((lb - mu) / sigma)
    paid = np.exp(mu + sigma**2 / 2) * norm.cdf((lb - mu - sigma**2) / sigma)
    return float(np.sum(cpo * p * p_win - paid))
