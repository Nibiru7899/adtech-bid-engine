"""SHAP explanations: global importance plot and plain-English "top 3 reasons" per impression."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from bidengine.features.library import FEATURE_NAMES

F = NDArray[np.float64]

PHRASES: dict[str, tuple[str, str]] = {
    # feature: (text when it pushes the chance UP, text when it pushes it DOWN)
    "f_user_n_imps": (
        "this person has seen many of our ads",
        "this person has seen few of our ads",
    ),
    "f_user_first_seen": ("it is a returning person", "it is a brand-new person"),
    "f_user_secs_since_last": ("they saw an ad recently", "their last ad was long ago"),
    "f_camp_rate_asof": (
        "this campaign has converted well so far",
        "this campaign has converted poorly so far",
    ),
    "f_camp_n_matured": ("the campaign has a long track record", "the campaign is new"),
    "f_ctx_tslc": ("they clicked an ad recently", "they have not clicked an ad recently"),
    "f_time_day_sin": ("the time of day suits conversions", "the time of day is a weak one"),
    "f_time_day_cos": ("the time of day suits conversions", "the time of day is a weak one"),
    "f_time_dow": ("this day of the week converts well", "this day of the week converts poorly"),
    "f_campaign": ("this campaign tends to convert", "this campaign tends not to convert"),
}


def phrase(feature: str, contribution: float) -> str:
    up, down = PHRASES.get(
        feature,
        (
            f"the {feature[2:]} setting raises the chance",
            f"the {feature[2:]} setting lowers the chance",
        ),
    )
    return up if contribution >= 0 else down


def top_reasons(contrib: F, k: int = 3, names: list[str] | None = None) -> list[dict[str, Any]]:
    """The k features with the largest absolute SHAP contribution, in plain words.

    `contrib` is one row of per-feature log-odds contributions (without the bias term).
    """
    names = names or FEATURE_NAMES
    order = np.argsort(-np.abs(contrib))[:k]
    return [
        {
            "feature": names[i],
            "direction": "up" if contrib[i] >= 0 else "down",
            "strength": float(abs(contrib[i])),
            "text": phrase(names[i], float(contrib[i])),
        }
        for i in order
    ]


def contributions(booster: Any, x: F) -> F:
    """Per-feature log-odds contributions via LightGBM's built-in TreeSHAP (last col = bias)."""
    out: F = np.asarray(
        booster.predict(x, pred_contrib=True, num_iteration=booster.best_iteration),
        dtype=np.float64,
    )
    return out[:, :-1]


def global_importance(booster: Any, x: F) -> list[tuple[str, float]]:
    """Mean |SHAP| per feature, largest first."""
    imp = np.abs(contributions(booster, x)).mean(axis=0)
    return sorted(zip(FEATURE_NAMES, imp.tolist(), strict=True), key=lambda t: -t[1])


def plot_global(importance: list[tuple[str, float]], path: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names, vals = zip(*importance[::-1], strict=True)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(names, vals, color="#0072B2")
    ax.set_xlabel("Average push on the prediction (log-odds, absolute)")
    ax.set_title("What drives the model's predictions")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
