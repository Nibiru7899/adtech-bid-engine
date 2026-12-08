# Drift and delayed calibration

PSI per feature, reference = cal days vs current = test days (<0.1 calm, 0.1–0.25 moderate, >0.25 large).

| feature | PSI |
|---|---|
| f_time_dow | 0.8586 |
| f_camp_n_matured | 0.0503 |
| f_time_day_sin | 0.0144 |
| f_time_day_cos | 0.0097 |
| f_user_n_imps | 0.0096 |
| f_camp_rate_asof | 0.0093 |
| f_user_secs_since_last | 0.0074 |
| f_cat5 | 0.0046 |
| prediction | 0.0043 |
| f_campaign | 0.0043 |
| f_cat3 | 0.0040 |
| f_cat6 | 0.0032 |
| f_cat2 | 0.0028 |
| f_ctx_tslc | 0.0026 |
| f_cat8 | 0.0016 |
| f_cat7 | 0.0013 |
| f_cat1 | 0.0008 |
| f_cat9 | 0.0003 |
| f_cat4 | 0.0001 |
| f_user_first_seen | 0.0000 |

## Delayed calibration (labels fully matured)

| day | Σp/Σy | within ±5% | n |
|---|---|---|---|
| 27 | 1.058 | False | 518,487 |
| 28 | 1.034 | True | 459,375 |
| 29 | 1.016 | True | 493,827 |
| 30 | 1.027 | True | 468,451 |
