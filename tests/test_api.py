import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from typing import Any  # noqa: E402

from fastapi.testclient import TestClient  # noqa: E402

from bidengine.serving.app import InMemoryStore, create_app  # noqa: E402

REQ: dict[str, Any] = {"timestamp": 10, "uid": 1, "campaign": 2, "cpo": 1.0}


class FixedScorer:
    version = "test"

    def __init__(self, p: float) -> None:
        self.p = p

    def predict(self, features: dict[str, float]) -> float:
        return self.p


class BrokenStore:
    def features(self, row: dict[str, Any]) -> dict[str, float]:
        raise ConnectionError("redis down")

    def observe(self, row: dict[str, Any]) -> None:
        raise ConnectionError("redis down")

    def label(self, row: dict[str, Any], y: int) -> None:
        raise ConnectionError("redis down")


def client(scorer: FixedScorer, store: Any) -> TestClient:
    return TestClient(create_app(scorer, store, floor=0.001, cap=0.05))


def test_contract_and_clipping() -> None:
    c = client(FixedScorer(0.9), InMemoryStore(7 * 86400))
    r = c.post("/bid", json=REQ)
    assert r.status_code == 200 and r.json()["bid"] == 0.05 and not r.json()["fallback"]


def test_422_on_bad_request() -> None:
    c = client(FixedScorer(0.1), InMemoryStore(7 * 86400))
    assert c.post("/bid", json={"uid": 1}).status_code == 422


def test_redis_down_falls_back() -> None:
    c = client(FixedScorer(0.1), BrokenStore())
    r = c.post("/bid", json=REQ)
    assert r.status_code == 200 and r.json()["fallback"] is True
    assert 0.001 <= r.json()["bid"] <= 0.05


def test_metrics_endpoint_is_prometheus_text() -> None:
    c = client(FixedScorer(0.1), InMemoryStore(7 * 86400))
    c.post("/bid", json=REQ)
    text = c.get("/metrics").text
    assert "bid_requests_total 1" in text and "bid_latency_ms_bucket" in text


def test_circuit_breaker_skips_store_after_failure() -> None:
    calls = {"n": 0}

    class CountingBroken(BrokenStore):
        def features(self, row: dict[str, Any]) -> dict[str, float]:
            calls["n"] += 1
            raise ConnectionError("redis down")

    c = client(FixedScorer(0.1), CountingBroken())
    for _ in range(3):
        assert c.post("/bid", json=REQ).json()["fallback"] is True
    assert calls["n"] == 1  # the breaker opened after the first failure


def test_slow_store_hits_deadline_and_falls_back() -> None:
    import time

    class SlowStore(BrokenStore):
        def features(self, row: dict[str, Any]) -> dict[str, float]:
            time.sleep(1.0)  # e.g. a DNS or connect stall
            return {}

    c = TestClient(create_app(FixedScorer(0.1), SlowStore(), store_timeout_s=0.05))
    t0 = time.perf_counter()
    r = c.post("/bid", json=REQ)
    assert r.json()["fallback"] is True and time.perf_counter() - t0 < 0.5


def test_shadow_is_scored_but_never_changes_the_bid() -> None:
    app = create_app(FixedScorer(0.01), InMemoryStore(7 * 86400), shadow=FixedScorer(0.02),
                     floor=0.0, cap=1.0)  # fmt: skip
    c = TestClient(app)
    r = c.post("/bid", json=REQ).json()
    assert r["p"] == 0.01 and r["bid"] == 0.01
    m = c.get("/metrics").text
    assert "shadow_scored_total 1" in m
    assert c.get("/model").json()["shadow"] == "test"


def test_cors_allows_configured_origin() -> None:
    app = create_app(
        FixedScorer(0.1), InMemoryStore(7 * 86400), cors_origins=["http://localhost:5173"]
    )
    r = TestClient(app).options("/bid", headers={"Origin": "http://localhost:5173",
                                                 "Access-Control-Request-Method": "POST"})  # fmt: skip
    assert r.headers.get("access-control-allow-origin") == "http://localhost:5173"
