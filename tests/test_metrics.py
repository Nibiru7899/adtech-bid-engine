import numpy as np
import pytest

from bidengine import metrics as m


def test_logloss_hand_computed() -> None:
    y = np.array([1.0, 0.0])
    p = np.array([0.8, 0.1])
    expected = -(np.log(0.8) + np.log(0.9)) / 2  # = 0.164252...
    assert m.logloss(y, p) == pytest.approx(expected, abs=1e-12)
    assert m.logloss(y, p) == pytest.approx(0.16425203, abs=1e-6)


def test_ne_of_global_rate_is_one() -> None:
    rng = np.random.default_rng(1)
    y = (rng.random(50_000) < 0.003).astype(float)
    base = float(y.mean())
    p = np.full_like(y, base)
    assert m.normalized_entropy(y, p, base) == pytest.approx(1.0, abs=1e-6)
    assert m.rig(y, p, base) == pytest.approx(0.0, abs=1e-6)


def test_ne_hand_computed() -> None:
    y = np.array([1.0, 0.0, 0.0, 0.0])
    p = np.array([0.5, 0.1, 0.1, 0.1])
    base = 0.25
    h = -(0.25 * np.log(0.25) + 0.75 * np.log(0.75))
    ll = -(np.log(0.5) + 3 * np.log(0.9)) / 4
    assert m.normalized_entropy(y, p, base) == pytest.approx(ll / h, abs=1e-12)


def test_ece_perfectly_calibrated_synthetic() -> None:
    rng = np.random.default_rng(0)
    n = 2_000_000
    p = rng.beta(0.5, 150, n)  # mean ~0.0033, skewed like real CVR
    y = (rng.random(n) < p).astype(float)
    assert m.ece_equal_mass(y, p) < 0.002


def test_ece_hand_computed() -> None:
    y = np.array([0.0, 0.0, 1.0, 1.0])
    p = np.array([0.1, 0.3, 0.6, 0.9])
    # 2 bins: [0.1,0.3] -> |0-0.2|=0.2 ; [0.6,0.9] -> |1-0.75|=0.25 ; each weight 0.5
    assert m.ece_equal_mass(y, p, bins=2) == pytest.approx(0.225, abs=1e-12)


def test_calibration_ratio() -> None:
    y = np.array([1.0, 0.0, 0.0, 1.0])
    p = np.array([0.5, 0.5, 0.5, 0.5])
    assert m.calibration_ratio(y, p) == pytest.approx(1.0)
    assert m.calibration_ratio(y, p * 1.2) == pytest.approx(1.2)


def test_auc_toy() -> None:
    y = np.array([0.0, 0.0, 1.0, 1.0])
    p = np.array([0.1, 0.4, 0.35, 0.8])
    assert m.roc_auc(y, p) == pytest.approx(0.75)
    assert m.pr_auc(y, p) == pytest.approx(0.8333333, abs=1e-6)


def test_bootstrap_ci_brackets_estimate() -> None:
    rng = np.random.default_rng(3)
    p = rng.beta(1, 50, 5000)
    y = (rng.random(5000) < p).astype(float)
    est, lo, hi = m.bootstrap_ci(m.logloss, y, p, n_boot=100, seed=1)
    assert lo <= est <= hi


def test_paired_bootstrap_detects_better_model() -> None:
    rng = np.random.default_rng(5)
    n = 20_000
    p_true = rng.beta(1, 30, n)
    y = (rng.random(n) < p_true).astype(float)
    days = rng.integers(0, 4, n).astype(float)
    good, bad = p_true, np.full(n, p_true.mean())
    d, lo, hi = m.paired_bootstrap_delta(m.logloss, y, good, bad, days, n_boot=100)
    assert d < 0 and hi < 0  # good model has lower LogLoss, CI excludes 0


def test_per_group_calibration() -> None:
    y = np.array([1.0, 0.0, 1.0, 1.0])
    p = np.array([0.5, 0.5, 0.5, 0.5])
    g = np.array([1.0, 1.0, 2.0, 2.0])
    out = dict((a, c) for a, _, c in m.per_group_calibration(y, p, g, top=2))
    assert out[1] == pytest.approx(1.0) and out[2] == pytest.approx(0.5)
