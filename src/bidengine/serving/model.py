"""Loads the champion (LightGBM booster + calibrator + feature order) for in-process scoring."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from bidengine.features.library import FEATURE_NAMES


class LgbmScorer:
    """p = calibrator(booster(row)). One NumPy row per request, no DataFrame, no network hop."""

    def __init__(self, model_dir: Path) -> None:
        import lightgbm as lgb

        meta = json.loads((model_dir / "meta.json").read_text())
        if meta["features"] != FEATURE_NAMES:  # fail fast on schema skew
            raise RuntimeError("model feature schema differs from bidengine.features.library")
        seed = meta["champion_seed"]
        self.booster: Any = lgb.Booster(model_file=str(model_dir / f"lgbm_seed{seed}.txt"))
        self.calibrator = joblib.load(model_dir / "calibrator.joblib")
        self.version = f"{meta['variant']}-{meta['git_sha']}-{meta['calibrator']}"

    def predict(self, features: dict[str, float]) -> float:
        x = np.array([[features[n] for n in FEATURE_NAMES]], dtype=np.float64)
        raw = np.asarray(self.booster.predict(x, num_iteration=self.booster.best_iteration))
        return float(self.calibrator.predict(raw)[0])
