# ADR-0005: One feature library for offline and online

**Status:** accepted.

**Context.** Separate SQL and Python feature code always drifts (training/serving skew).

**Decision.** All formulas live in bidengine.features.library (user_features, campaign_features, assemble). The offline engine, the in-memory store and the Redis store call the same functions.

**Consequences.** tests/test_parity.py replays events through the online path and compares with the offline replay (exact counts, 1e-9 rates). Rejected: SQL offline + Python online.
