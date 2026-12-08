"""Evaluation metrics (CONTEXT §6.2). Each is defined in one plain sentence in its docstring."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import average_precision_score, roc_auc_score

FloatArr = NDArray[np.float64]
EPS = 1e-7


def _arr(x: object) -> FloatArr:
    return np.asarray(x, dtype=np.float64)


def logloss(y: FloatArr, p: FloatArr) -> float:
    """LogLoss: average surprise of the model at what really happened (lower is better)."""
    y, p = _arr(y), np.clip(_arr(p), EPS, 1 - EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def entropy(base_rate: float) -> float:
    """Entropy of a constant prediction equal to `base_rate`."""
    b = float(np.clip(base_rate, EPS, 1 - EPS))
    return float(-(b * np.log(b) + (1 - b) * np.log(1 - b)))


def normalized_entropy(y: FloatArr, p: FloatArr, base_rate: float) -> float:
    """NE: LogLoss over the LogLoss of always guessing the train base rate (<1 is better)."""
    return logloss(y, p) / entropy(base_rate)


def rig(y: FloatArr, p: FloatArr, base_rate: float) -> float:
    """RIG: relative information gain, 1 - NE (higher is better)."""
    return 1.0 - normalized_entropy(y, p, base_rate)


def pr_auc(y: FloatArr, p: FloatArr) -> float:
    """PR-AUC: average precision, how well real conversions are ranked first among rare ones."""
    return float(average_precision_score(_arr(y), _arr(p)))


def roc_auc(y: FloatArr, p: FloatArr) -> float:
    """ROC-AUC: chance a random converter is scored above a random non-converter."""
    return float(roc_auc_score(_arr(y), _arr(p)))


def ece_equal_mass(y: FloatArr, p: FloatArr, bins: int = 20) -> float:
    """ECE: how far predicted % is from real %, averaged over bins holding equal numbers of ads."""
    y, p = _arr(y), _arr(p)
    order = np.argsort(p, kind="stable")
    y, p = y[order], p[order]
    n = len(y)
    total = 0.0
    for idx in np.array_split(np.arange(n), bins):
        if len(idx) == 0:
            continue
        total += len(idx) / n * abs(float(y[idx].mean()) - float(p[idx].mean()))
    return total


def calibration_ratio(y: FloatArr, p: FloatArr) -> float:
    """Calibration ratio: total predicted conversions divided by total real ones (1.0 = perfect)."""
    return float(_arr(p).sum() / _arr(y).sum())


def bootstrap_ci(
    metric: Callable[[FloatArr, FloatArr], float],
    y: FloatArr,
    p: FloatArr,
    n_boot: int = 200,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Return (point estimate, lower, upper): a 95% bootstrap range over resampled impressions."""
    y, p = _arr(y), _arr(p)
    rng = np.random.default_rng(seed)
    n = len(y)
    stats = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        if y[i].sum() == 0:
            continue
        stats.append(metric(y[i], p[i]))
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return metric(y, p), float(lo), float(hi)


def paired_bootstrap_delta(
    metric: Callable[[FloatArr, FloatArr], float],
    y: FloatArr,
    p_a: FloatArr,
    p_b: FloatArr,
    groups: FloatArr,
    n_boot: int = 200,
    seed: int = 0,
) -> tuple[float, float, float]:
    """metric(a) - metric(b), 95% range from resampling whole groups (e.g. test days) with
    replacement. A range that excludes 0 is a real difference; one that includes 0 is noise."""
    y, p_a, p_b, groups = _arr(y), _arr(p_a), _arr(p_b), _arr(groups)
    ids = np.unique(groups)
    idx = {g: np.flatnonzero(groups == g) for g in ids}
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(n_boot):
        pick = np.concatenate([idx[g] for g in rng.choice(ids, len(ids))])
        if y[pick].sum() == 0:
            continue
        deltas.append(metric(y[pick], p_a[pick]) - metric(y[pick], p_b[pick]))
    lo, hi = np.quantile(deltas, [0.025, 0.975])
    return metric(y, p_a) - metric(y, p_b), float(lo), float(hi)


def per_group_calibration(
    y: FloatArr, p: FloatArr, groups: FloatArr, top: int = 50
) -> list[tuple[int, int, float]]:
    """(group, n, Σp/Σy) for the `top` groups by volume (e.g. campaigns)."""
    y, p, groups = _arr(y), _arr(p), _arr(groups)
    ids, counts = np.unique(groups, return_counts=True)
    out = []
    for g in ids[np.argsort(-counts)][:top]:
        m = groups == g
        out.append((int(g), int(m.sum()), float(p[m].sum() / max(y[m].sum(), 1e-12))))
    return out
