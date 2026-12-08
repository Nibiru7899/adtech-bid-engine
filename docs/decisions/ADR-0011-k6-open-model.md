# ADR-0011: k6 constant-arrival-rate load testing

**Status:** accepted (measured in Session 3).

**Context.** Closed-loop generators understate tail latency (coordinated omission).

**Decision.** benchmarks/bid.js runs one fixed arrival rate per invocation with a warm-up; `make loadtest` runs 100/200/400 RPS for
5 minutes each (k6 `grafana/k6:0.55.0` inside the compose network) and builds reports/latency.md.

**Evidence** (`reports/latency.md`; Docker Compose, 4 API workers, Redis; client-side ms):

| step | achieved RPS | p50 | p95 | p99 | p99.9 | errors |
|---|---|---|---|---|---|---|
| rps100 | 100 | 2.80 | 3.68 | 4.32 | 5.14 | 0.00% |
| rps200 | 200 | 2.64 | 3.36 | 4.03 | 8.41 | 0.00% |
| rps400 | 400 | 2.55 | 4.57 | 11.57 | 99.62 | 0.00% |

The tail grows at 400 RPS (p99.9 99.62 ms). A first run showed 100% errors because `host.docker.internal:8000` reached a different
local process; those numbers were discarded and the test moved inside the compose network. The Redis-down path (100 ms deadline,
5 s circuit breaker, ADR-0010) was added before the reported run.

**Consequences.** Rejected: Locust default closed loop. k6 ran on the same laptop as the API, so the load generator and the service
share CPU; the numbers are not from a separate client machine. Latency numbers are reported with hardware and are measured, never
assumed.
