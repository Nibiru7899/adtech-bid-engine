"""LightGBM training helpers. Early stopping uses ONE cal day; the test window is never read."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from bidengine.config import ModelConfig
from bidengine.features.library import CATEGORICAL, FEATURE_NAMES

F = NDArray[np.float64]


def fit_booster(
    x_train: F,
    y_train: F,
    x_es: F,
    y_es: F,
    cfg: ModelConfig,
    seed: int,
) -> Any:
    import lightgbm as lgb

    params = {
        **{k: v for k, v in cfg.lgbm.items() if k != "num_boost_round"},
        "seed": seed,
        "num_threads": cfg.num_threads,
        "verbosity": -1,
        "metric": "binary_logloss",
        "deterministic": True,
    }
    dtrain = lgb.Dataset(
        x_train, y_train, feature_name=FEATURE_NAMES, categorical_feature=CATEGORICAL
    )
    des = lgb.Dataset(
        x_es, y_es, feature_name=FEATURE_NAMES, categorical_feature=CATEGORICAL, reference=dtrain
    )
    return lgb.train(
        params,
        dtrain,
        num_boost_round=int(cfg.lgbm["num_boost_round"]),
        valid_sets=[des],
        callbacks=[lgb.early_stopping(cfg.early_stopping_rounds, verbose=False)],
    )


def predict(booster: Any, x: F) -> F:
    out: F = np.asarray(booster.predict(x, num_iteration=booster.best_iteration), dtype=np.float64)
    return out
