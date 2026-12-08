# ADR-0010: Redis for online state, in-process model inference

**Status:** accepted (measured in Session 3).

**Context.** User counters and campaign stats must be shared across uvicorn workers; a network hop to a model server would dominate
GBDT latency.

**Decision.** RedisStore keeps user hashes and campaign hashes plus a sorted set of labels waiting to mature. The model is loaded in
each of the 4 uvicorn workers (Dockerfile). If Redis fails, the API answers 200 with the prior and flags `fallback=true`.

**Redis-down behaviour.** The first version stalled about 4 s per request when Redis was unreachable (DNS/connect stalls are not
covered by socket timeouts). Fixed with a hard **100 ms deadline** on the store call plus a **5 s circuit breaker**: the first failing
request costs at most about 100 ms, then requests skip the store and answer instantly with the fallback until the breaker closes
(docs/PROGRESS.md "What broke").

**Evidence** (`reports/latency.md`, k6 inside the compose network, 5 min per step, 0.00% errors): p99 4.32 / 4.03 / 11.57 ms at
100 / 200 / 400 RPS.

**Consequences.** Rejected: in-process dict (wrong with more than one worker), a separate model server (extra hop). `/metrics`
counters are per worker (4 workers), not aggregated.
