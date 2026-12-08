"""Redis-backed online state. Uses the SAME formulas as the offline engine (features.library).

Keys: `u:{uid}` hash {n, last} (TTL 30d); `c:{campaign}` hash {n, k}; `pend` sorted set of
labels waiting to mature (score = maturity time). Reads are pipelined into one round trip.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from bidengine.features.library import PRIOR, assemble, campaign_features, user_features

TTL_S = 30 * 86400


class RedisStore:
    def __init__(
        self,
        client: Any,
        maturity_s: int,
        keep: Mapping[str, Mapping[Any, int]] | None = None,
        alpha: float = 100.0,
        prior: float = PRIOR,
    ) -> None:
        self.r, self.maturity_s, self.keep = client, maturity_s, keep or {}
        self.alpha, self.prior = alpha, prior

    def _mature(self, ts: int) -> None:
        for member in self.r.zrangebyscore("pend", "-inf", ts):
            camp, y, _ = member.decode().split(":")
            pipe = self.r.pipeline()
            pipe.hincrby(f"c:{camp}", "n", 1)
            pipe.hincrby(f"c:{camp}", "k", int(y))
            pipe.zrem("pend", member)
            pipe.execute()

    def features(self, row: Mapping[str, Any]) -> dict[str, float]:
        ts, uid, camp = int(row["timestamp"]), int(row["uid"]), int(row["campaign"])
        self._mature(ts)
        pipe = self.r.pipeline()
        pipe.hmget(f"u:{uid}", "n", "last")
        pipe.hmget(f"c:{camp}", "n", "k")
        (un, ul), (cn, ck) = pipe.execute()
        user = user_features(int(un or 0), None if ul is None else int(ul), ts)
        campaign = campaign_features(int(cn or 0), int(ck or 0), self.alpha, self.prior)
        return assemble(row, user, campaign, self.keep)

    def observe(self, row: Mapping[str, Any]) -> None:
        key = f"u:{int(row['uid'])}"
        pipe = self.r.pipeline()
        pipe.hincrby(key, "n", 1)
        pipe.hset(key, "last", int(row["timestamp"]))
        pipe.expire(key, TTL_S)
        pipe.execute()

    def label(self, row: Mapping[str, Any], y: int) -> None:
        seq = self.r.incr("pend_seq")
        member = f"{int(row['campaign'])}:{int(y)}:{seq}"
        self.r.zadd("pend", {member: int(row["timestamp"]) + self.maturity_s})

    def update(self, row: Mapping[str, Any], label: int) -> None:
        self.observe(row)
        self.label(row, label)
