# Optional experiments (E6, E7, E8)

Lineage: {"git_sha": "uncommitted", "data_sha": "94ac7a465564", "config_hash": "eb35b84d4c17"}

## E7: bid shading under a first-price assumption (pay your bid)

The data looks second-price-like (we only know the logged cost), so this is a what-if.

| shade s | wins | profit |
|---|---|---|
| 0.3 | 696,616 | 52.27 |
| 0.4 | 854,718 | 36.43 |
| 0.5 | 980,365 | 9.97 |
| 0.6 | 1,081,249 | -20.73 |
| 0.7 | 1,164,814 | -55.56 |
| 0.8 | 1,236,057 | -93.13 |
| 0.9 | 1,295,797 | -134.49 |
| 1.0 | 1,348,445 | -176.27 |

Best shade on this replay: s = 0.3 (profit 52.27).

## E8: feature ablation (scored on cal day 26, 581,336 rows; train sample 2,000,000 rows)

Full model NE = 0.74335. ΔNE = NE without the group − full (bigger = the group matters more).

| dropped group | NE | ΔNE |
|---|---|---|
| user history | 0.74539 | +0.00204 |
| campaign as-of rate | 0.74324 | -0.00011 |
| categoricals (cat1-9) | 0.79830 | +0.05496 |
| campaign id | 0.74305 | -0.00030 |
| time offsets | 0.74274 | -0.00061 |
| time since last click | 0.74244 | -0.00091 |

## E6: freshness (frozen champion vs retrained daily, ORACLE labels)

| test day | frozen NE | fresh NE | Δ (fresh − frozen) |
|---|---|---|---|
| 27 | 0.76627 | 0.76793 | +0.00166 |
| 28 | 0.78783 | 0.78982 | +0.00199 |
| 29 | 0.80733 | 0.80764 | +0.00031 |
| 30 | 0.80056 | 0.79791 | -0.00265 |

