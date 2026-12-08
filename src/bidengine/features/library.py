"""The single feature library, shared by offline training and online serving.

Rule: process rows in time order; for each row call `features(...)` first, then `update(...)`.
Features for row i depend only on rows before i (label-based statistics: only on labels matured
by that time). Every formula lives in a pure function below (`user_features`, `campaign_features`,
`assemble`). The in-memory engine and the Redis store both call them, so parity holds by design.
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

DAY = 86400
CAT_COLS = [f"cat{i}" for i in range(1, 10)]
ALPHA = 100.0  # campaign-rate smoothing strength (fixed, not tuned)
PRIOR = 0.027  # overridden by the train base rate via FeatureConfig

FEATURE_NAMES = [
    "f_ctx_tslc",
    "f_time_day_sin",
    "f_time_day_cos",
    "f_time_dow",
    "f_user_n_imps",
    "f_user_first_seen",
    "f_user_secs_since_last",
    "f_camp_rate_asof",
    "f_camp_n_matured",
    *[f"f_{c}" for c in CAT_COLS],
    "f_campaign",
]
CATEGORICAL = [*[f"f_{c}" for c in CAT_COLS], "f_campaign"]


def time_features(ts: int) -> dict[str, float]:
    """Cyclical offsets. `timestamp` starts at 0, so these are offsets, not wall-clock hours."""
    frac = (ts % DAY) / DAY
    return {
        "f_time_day_sin": math.sin(2 * math.pi * frac),
        "f_time_day_cos": math.cos(2 * math.pi * frac),
        "f_time_dow": float((ts // DAY) % 7),
    }


def user_features(n_imps: int, last_ts: int | None, ts: int) -> dict[str, float]:
    """Backward-only user counters. The raw uid is a state key, never a model input."""
    return {
        "f_user_n_imps": float(n_imps),
        "f_user_first_seen": 1.0 if n_imps == 0 else 0.0,
        "f_user_secs_since_last": -1.0 if last_ts is None else float(ts - last_ts),
    }


def campaign_features(
    n: int, k: int, alpha: float = ALPHA, prior: float = PRIOR
) -> dict[str, float]:
    """Smoothed rate (k + alpha*p0) / (n + alpha) over matured impressions only."""
    return {"f_camp_rate_asof": (k + alpha * prior) / (n + alpha), "f_camp_n_matured": float(n)}


def stats_label(attributed: int, conv_ts: int, ts: int, maturity_s: int) -> int:
    """Label used by campaign stats: attributed AND the conversion happened within the stats
    window. With maturity_s shorter than the 30-day target window the statistic matures in time
    to be useful; a 30-day window would never mature inside a 31-day dataset."""
    return int(attributed == 1 and conv_ts >= 0 and conv_ts - ts <= maturity_s)


def bucket(value: Any, vocab: Mapping[Any, int] | None) -> float:
    """Dense code of a category (0..K-1) from a vocabulary fitted on the train window only.
    Unknown or rare values become -1 (LightGBM treats negatives as missing). Raw ids are hashed
    values up to 32M, which crashed LightGBM, so models only ever see these small codes."""
    if vocab is None:
        return float(value or 0)
    return float(vocab.get(value, -1))


def assemble(
    row: Mapping[str, Any],
    user: dict[str, float],
    camp: dict[str, float],
    keep: Mapping[str, Mapping[Any, int]],
) -> dict[str, float]:
    """The one place where a feature vector is put together."""
    ts = int(row["timestamp"])
    out: dict[str, float] = {"f_ctx_tslc": float(row.get("time_since_last_click", -1))}
    out.update(time_features(ts))
    out.update(user)
    out.update(camp)
    for c in CAT_COLS:
        out[f"f_{c}"] = bucket(row.get(c), keep.get(c))
    out["f_campaign"] = bucket(int(row["campaign"]), keep.get("campaign"))
    return out


def build_vocab(counts: Mapping[Any, int], min_freq: int) -> dict[Any, int]:
    """Consecutive codes (by sorted value) for categories seen at least `min_freq` times."""
    return {v: i for i, v in enumerate(sorted(v for v, c in counts.items() if c >= min_freq))}


@dataclass
class UserHistory:
    n_imps: dict[int, int] = field(default_factory=dict)
    last_ts: dict[int, int] = field(default_factory=dict)

    def features(self, uid: int, ts: int) -> dict[str, float]:
        return user_features(self.n_imps.get(uid, 0), self.last_ts.get(uid), ts)

    def update(self, uid: int, ts: int) -> None:
        self.n_imps[uid] = self.n_imps.get(uid, 0) + 1
        self.last_ts[uid] = ts


@dataclass
class CampaignAsOf:
    """An impression at t_row becomes usable at t_row + maturity_s (>= the label window W)."""

    maturity_s: int
    alpha: float = ALPHA
    prior: float = PRIOR
    _pending: list[tuple[int, int, int]] = field(default_factory=list)  # (mature_t, campaign, y)
    _n: dict[int, int] = field(default_factory=dict)
    _k: dict[int, int] = field(default_factory=dict)

    def _mature(self, ts: int) -> None:
        while self._pending and self._pending[0][0] <= ts:
            _, camp, y = heapq.heappop(self._pending)
            self._n[camp] = self._n.get(camp, 0) + 1
            self._k[camp] = self._k.get(camp, 0) + y

    def features(self, campaign: int, ts: int) -> dict[str, float]:
        self._mature(ts)
        return campaign_features(
            self._n.get(campaign, 0), self._k.get(campaign, 0), self.alpha, self.prior
        )

    def update(self, campaign: int, ts: int, label: int) -> None:
        heapq.heappush(self._pending, (ts + self.maturity_s, campaign, label))


@dataclass
class FeatureEngine:
    """Offline replay and in-memory serving both drive this class."""

    maturity_s: int
    keep: dict[str, dict[Any, int]] = field(default_factory=dict)
    prior: float = PRIOR
    users: UserHistory = field(default_factory=UserHistory)
    campaigns: CampaignAsOf = field(init=False)

    def __post_init__(self) -> None:
        self.campaigns = CampaignAsOf(self.maturity_s, prior=self.prior)

    def features(self, row: Mapping[str, Any]) -> dict[str, float]:
        ts, uid, camp = int(row["timestamp"]), int(row["uid"]), int(row["campaign"])
        return assemble(
            row, self.users.features(uid, ts), self.campaigns.features(camp, ts), self.keep
        )

    def observe(self, row: Mapping[str, Any]) -> None:
        """Record the impression in user history (known at serve time)."""
        self.users.update(int(row["uid"]), int(row["timestamp"]))

    def label(self, row: Mapping[str, Any], y: int) -> None:
        """Register the impression's label; it feeds campaign stats only after maturity."""
        self.campaigns.update(int(row["campaign"]), int(row["timestamp"]), y)

    def update(self, row: Mapping[str, Any], label: int) -> None:
        """Offline replay: both at once (the label is only used after it matures)."""
        self.observe(row)
        self.label(row, label)


def replay(
    rows: Iterable[Mapping[str, Any]],
    labels: Iterable[int],
    maturity_s: int,
    keep: dict[str, dict[Any, int]] | None = None,
    prior: float = PRIOR,
) -> list[dict[str, float]]:
    """Offline batch features: stream rows in time order through the engine."""
    eng = FeatureEngine(maturity_s, keep or {}, prior)
    out = []
    for row, y in zip(rows, labels, strict=True):
        out.append(eng.features(row))
        eng.update(row, y)
    return out
