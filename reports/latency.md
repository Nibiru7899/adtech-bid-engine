# Latency (k6 constant-arrival-rate, client-side, milliseconds)

Hardware: Intel64 Family 6 Model 183 Stepping 1, GenuineIntel, Windows-11-10.0.26300-SP0. API in Docker Compose with Redis; see docker-compose.yml for worker count. Warm-up excluded; each step ran at a fixed arrival rate (open model, no coordinated omission).

| step | achieved RPS | p50 | p95 | p99 | p99.9 | errors |
|---|---|---|---|---|---|---|
| rps100 | 100 | 2.80 | 3.68 | 4.32 | 5.14 | 0.00% |
| rps200 | 200 | 2.64 | 3.36 | 4.03 | 8.41 | 0.00% |
| rps400 | 400 | 2.55 | 4.57 | 11.57 | 99.62 | 0.00% |
