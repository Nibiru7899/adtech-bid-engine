"""Bid policy: pure function, always returns a bid inside [floor, cap] (AGENTS §4)."""

import math


def compute_bid(p: float, cpo: float, scale: float, floor: float, cap: float) -> float:
    """b = CPO * p * scale clipped to [floor, cap]; NaN/inf/negative input gives floor."""
    if floor > cap:
        raise ValueError("floor must be <= cap")
    raw = cpo * p * scale
    if not math.isfinite(raw) or raw < 0:
        return floor
    return min(max(raw, floor), cap)
