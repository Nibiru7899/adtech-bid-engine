"""State-store protocol and the in-memory implementation (no web-framework imports)."""

from __future__ import annotations

from typing import Any, Protocol

from bidengine.features.library import FeatureEngine


class StateStore(Protocol):
    def features(self, row: dict[str, Any]) -> dict[str, float]: ...

    def observe(self, row: dict[str, Any]) -> None: ...

    def label(self, row: dict[str, Any], y: int) -> None: ...


class InMemoryStore:
    """Wraps the shared FeatureEngine. RedisStore implements the same three methods."""

    def __init__(
        self, maturity_s: int, keep: dict[str, dict[Any, int]] | None = None, prior: float = 0.027
    ) -> None:
        self.engine = FeatureEngine(maturity_s, keep or {}, prior)

    def features(self, row: dict[str, Any]) -> dict[str, float]:
        return self.engine.features(row)

    def observe(self, row: dict[str, Any]) -> None:
        self.engine.observe(row)

    def label(self, row: dict[str, Any], y: int) -> None:
        self.engine.label(row, y)
