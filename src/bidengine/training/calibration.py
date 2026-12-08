"""Calibrators (CONTEXT §5 R7): none, Platt, temperature, isotonic. Fit on cal only."""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize_scalar
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

F = NDArray[np.float64]
EPS = 1e-7


def _logit(p: F) -> F:
    p = np.clip(p, EPS, 1 - EPS)
    out: F = np.log(p / (1 - p))
    return out


def _sigmoid(z: F) -> F:
    out: F = 1.0 / (1.0 + np.exp(-z))
    return out


class Identity:
    def fit(self, p: F, y: F) -> Identity:
        return self

    def predict(self, p: F) -> F:
        return np.asarray(p, dtype=np.float64)


class Platt:
    """Logistic regression on the raw logit: p' = sigmoid(a * logit(p) + b)."""

    def __init__(self) -> None:
        self._lr = LogisticRegression(C=1e6, solver="lbfgs")

    def fit(self, p: F, y: F) -> Platt:
        self._lr.fit(_logit(p).reshape(-1, 1), y)
        return self

    def predict(self, p: F) -> F:
        out: F = self._lr.predict_proba(_logit(p).reshape(-1, 1))[:, 1]
        return out


class Temperature:
    """One scalar T and bias-free: p' = sigmoid(logit(p) / T). Fewest parameters, most stable."""

    def __init__(self) -> None:
        self.t = 1.0

    def fit(self, p: F, y: F) -> Temperature:
        z = _logit(p)

        def nll(t: float) -> float:
            q = np.clip(_sigmoid(z / t), EPS, 1 - EPS)
            return float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q)))

        self.t = float(minimize_scalar(nll, bounds=(0.05, 20.0), method="bounded").x)
        return self

    def predict(self, p: F) -> F:
        return _sigmoid(_logit(p) / self.t)


class Isotonic:
    """Step-function calibration. Unstable with few positives; compare on a second window."""

    def __init__(self) -> None:
        self._iso = IsotonicRegression(out_of_bounds="clip", y_min=EPS, y_max=1 - EPS)

    def fit(self, p: F, y: F) -> Isotonic:
        self._iso.fit(p, y)
        return self

    def predict(self, p: F) -> F:
        out: F = np.asarray(self._iso.predict(p), dtype=np.float64)
        return out


class Calibrator(Protocol):
    def fit(self, p: F, y: F) -> Calibrator: ...

    def predict(self, p: F) -> F: ...


CALIBRATORS: dict[str, Callable[[], Calibrator]] = {
    "none": Identity,
    "platt": Platt,
    "temperature": Temperature,
    "isotonic": Isotonic,
}
