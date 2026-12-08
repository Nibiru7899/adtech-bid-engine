"""Service entrypoint: `uvicorn bidengine.serving.main:app`. Configured by environment variables."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI

from bidengine.config import ROOT, load_features
from bidengine.features.library import DAY
from bidengine.serving.app import create_app
from bidengine.serving.model import LgbmScorer
from bidengine.serving.stores import InMemoryStore, StateStore


def build_store() -> StateStore:
    fc = load_features()
    path = ROOT / "data" / "processed" / "feature_state.json"
    state: dict[str, Any] = (
        json.loads(path.read_text()) if path.exists() else {"keep": {}, "prior": 0.027}
    )
    keep = {k: {int(a): b for a, b in v.items()} for k, v in state["keep"].items()}
    url = os.environ.get("REDIS_URL")
    if not url:
        return InMemoryStore(fc.maturity_days * DAY, keep, state["prior"])
    import redis

    from bidengine.serving.redis_store import RedisStore

    # short timeouts: a bidder must never wait on state (budget is tens of ms)
    client = redis.Redis.from_url(url, socket_timeout=0.05, socket_connect_timeout=0.05)
    store: StateStore = RedisStore(client, fc.maturity_days * DAY, keep, fc.alpha, state["prior"])
    return store


def build_app() -> FastAPI:
    model_dir = Path(os.environ.get("MODEL_DIR", ROOT / "models" / "champion"))
    shadow_dir = os.environ.get("SHADOW_MODEL_DIR")  # optional challenger, e.g. /models/prod
    origins = [o for o in os.environ.get("CORS_ORIGINS", "").split(",") if o]
    return create_app(
        LgbmScorer(model_dir),  # refuses to start if the model is missing or the schema differs
        build_store(),
        shadow=LgbmScorer(Path(shadow_dir)) if shadow_dir else None,
        cors_origins=origins or None,
        scale=float(os.environ.get("BID_SCALE", "1.0")),
        floor=float(os.environ.get("BID_FLOOR", "1e-6")),
        cap=float(os.environ.get("BID_CAP", "0.05")),
    )


app = build_app()
