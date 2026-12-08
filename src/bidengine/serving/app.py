"""FastAPI bidder: /bid /label /health /model /metrics. Features come from bidengine.features only.

Online state lives in a `StateStore` (Redis in production). If the store raises (Redis down), the
bid falls back to the campaign prior, the response is flagged, and the service keeps answering.
Every bid is clipped to [floor, cap]. Invalid requests return 422 and never a bid.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Protocol

import structlog
from fastapi import BackgroundTasks, FastAPI, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from bidengine.serving.policy import compute_bid
from bidengine.serving.stores import InMemoryStore, StateStore

__all__ = ["BidRequest", "BidResponse", "InMemoryStore", "StateStore", "create_app"]
log = structlog.get_logger()
BUCKETS_MS = [1, 2, 5, 10, 20, 50, 100, 250]


class BidRequest(BaseModel):
    timestamp: int = Field(ge=0)
    uid: int
    campaign: int
    time_since_last_click: int = -1
    cat1: int = 0
    cat2: int = 0
    cat3: int = 0
    cat4: int = 0
    cat5: int = 0
    cat6: int = 0
    cat7: int = 0
    cat8: int = 0
    cat9: int = 0
    cpo: float = Field(gt=0)


class BidResponse(BaseModel):
    bid: float
    p: float
    fallback: bool
    model_version: str
    latency_ms: float


class LabelEvent(BaseModel):
    timestamp: int = Field(ge=0)
    campaign: int
    attributed: int = Field(ge=0, le=1)


class Scorer(Protocol):
    version: str

    def predict(self, features: dict[str, float]) -> float: ...


class Metrics:
    """Prometheus text-format counters and a latency histogram (no extra dependency)."""

    def __init__(self) -> None:
        self.requests = 0
        self.fallbacks = 0
        self.errors = 0
        self.shadow_n = 0
        self.shadow_abs_diff = 0.0
        self.shadow_diff = 0.0
        self.bucket_counts = [0] * (len(BUCKETS_MS) + 1)
        self.sum_ms = 0.0

    def observe(self, ms: float) -> None:
        self.sum_ms += ms
        for i, b in enumerate(BUCKETS_MS):
            if ms <= b:
                self.bucket_counts[i] += 1
                return
        self.bucket_counts[-1] += 1

    def text(self) -> str:
        lines = [
            f"bid_requests_total {self.requests}",
            f"bid_fallbacks_total {self.fallbacks}",
            f"bid_errors_total {self.errors}",
            f"shadow_scored_total {self.shadow_n}",
            f"shadow_abs_diff_sum {self.shadow_abs_diff}",
            f"shadow_diff_sum {self.shadow_diff}",
        ]
        cum = 0
        for b, c in zip(BUCKETS_MS, self.bucket_counts, strict=False):
            cum += c
            lines.append(f'bid_latency_ms_bucket{{le="{b}"}} {cum}')
        cum += self.bucket_counts[-1]
        lines += [
            f'bid_latency_ms_bucket{{le="+Inf"}} {cum}',
            f"bid_latency_ms_sum {self.sum_ms}",
            f"bid_latency_ms_count {cum}",
        ]
        return "\n".join(lines) + "\n"


def create_app(
    scorer: Scorer,
    store: StateStore,
    *,
    scale: float = 1.0,
    floor: float = 1e-6,
    cap: float = 0.05,
    prior_p: float = 0.027,
    cooldown_s: float = 5.0,
    store_timeout_s: float = 0.1,
    shadow: Scorer | None = None,
    cors_origins: list[str] | None = None,
) -> FastAPI:
    app = FastAPI(title="bidengine")
    if cors_origins:  # lets the React Bid Explorer call /bid from the browser
        app.add_middleware(
            CORSMiddleware, allow_origins=cors_origins, allow_methods=["GET", "POST"],
            allow_headers=["Content-Type"],
        )  # fmt: skip
    pool = ThreadPoolExecutor(max_workers=16, thread_name_prefix="store")
    mt = Metrics()
    # Circuit breaker: after one store failure, answer from the prior for `cooldown_s` seconds
    # without calling the store, so a dead Redis costs one slow request, not every request.
    breaker = {"open_until": 0.0}

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/model")
    def model() -> dict[str, Any]:
        return {
            "version": scorer.version,
            "shadow": shadow.version if shadow else None,
            "floor": floor,
            "cap": cap,
            "scale": scale,
        }

    @app.get("/metrics")
    def metrics() -> Response:
        return Response(mt.text(), media_type="text/plain")

    @app.post("/bid", response_model=BidResponse)
    def bid(req: BidRequest, bg: BackgroundTasks) -> BidResponse:
        t0 = time.perf_counter()
        row = req.model_dump()
        mt.requests += 1
        fallback = False
        if time.monotonic() < breaker["open_until"]:  # circuit open: do not touch the store
            fallback = True
            mt.fallbacks += 1
            p = prior_p
        else:
            try:
                # hard deadline: DNS/connect stalls are not covered by socket timeouts
                feats = pool.submit(store.features, row).result(timeout=store_timeout_s)
                p = scorer.predict(feats)
                if shadow is not None:  # challenger scored off the hot path; never affects the bid
                    bg.add_task(_shadow, shadow, feats, p, mt)
            except Exception:  # Redis down or scoring failed: answer with the prior, flag it
                fallback = True
                mt.fallbacks += 1
                p = prior_p
                breaker["open_until"] = time.monotonic() + cooldown_s
        b = compute_bid(p, req.cpo, scale, floor, cap)
        if not fallback:
            bg.add_task(_observe, store, row)
        ms = (time.perf_counter() - t0) * 1000
        mt.observe(ms)
        return BidResponse(
            bid=b, p=p, fallback=fallback, model_version=scorer.version, latency_ms=ms
        )

    @app.post("/label")
    def label(ev: LabelEvent) -> dict[str, str]:
        try:
            store.label({"timestamp": ev.timestamp, "campaign": ev.campaign}, ev.attributed)
        except Exception:
            mt.errors += 1
            return {"status": "store_unavailable"}
        return {"status": "ok"}

    return app


def _shadow(shadow: Scorer, feats: dict[str, float], p_champion: float, mt: Metrics) -> None:
    try:
        d = shadow.predict(feats) - p_champion
    except Exception:
        log.warning("shadow scoring failed")
        return
    mt.shadow_n += 1
    mt.shadow_abs_diff += abs(d)
    mt.shadow_diff += d


def _observe(store: StateStore, row: dict[str, Any]) -> None:
    try:
        store.observe(row)
    except Exception:
        log.warning("state update failed")
