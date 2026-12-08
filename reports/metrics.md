# Metrics (test window, touched only by `make eval`)

Lineage: git `uncommitted`, data `94ac7a465564`, config `eb35b84d4c17`. Test days (27, 30): 1,940,140 impressions, 53,024 attributed conversions. Train base rate 0.02685. Brackets: 95% bootstrap range over impressions.

| model | LogLoss | NE | PR-AUC | ROC-AUC | ECE | Σp/Σy |
|---|---|---|---|---|---|---|
| global rate | 0.12534 [0.12451, 0.12611] | 1.01408 [1.00741, 1.02032] | 0.02733 [0.02710, 0.02754] | 0.50000 [0.50000, 0.50000] | 0.00126 [0.00043, 0.00076] | 0.982 |
| campaign rate (as-of) | 0.11357 [0.11273, 0.11433] | 0.91889 [0.91207, 0.92499] | 0.09865 [0.09726, 0.10055] | 0.76733 [0.76548, 0.76940] | 0.00837 [0.00815, 0.00858] | 0.694 |
| LightGBM, uncalibrated | 0.09766 [0.09705, 0.09830] | 0.79011 [0.78524, 0.79531] | 0.21089 [0.20704, 0.21459] | 0.85598 [0.85435, 0.85726] | 0.00149 [0.00131, 0.00171] | 1.034 |
| LightGBM + none (champion) | 0.09766 [0.09705, 0.09830] | 0.79011 [0.78524, 0.79531] | 0.21089 [0.20704, 0.21459] | 0.85598 [0.85435, 0.85726] | 0.00149 [0.00131, 0.00171] | 1.034 |

Seed variation (uncalibrated LightGBM, 5 seeds): NE mean 0.78995 ± 0.00024 (sd).
Cold users (first impression, 482,995 rows): champion NE 0.51140; warm users NE 0.88249 (not comparable: each group has a different base rate).
Champion NE per test day: day 27: 0.7663, day 28: 0.7878, day 29: 0.8073, day 30: 0.8006.

## Calibration per campaign (top 50 by volume)
| campaign | impressions | Σp/Σy |
|---|---|---|
| 217 | 53,346 | 1.068 |
| 328 | 52,829 | 1.265 |
| 398 | 47,455 | 1.255 |
| 378 | 42,430 | 0.905 |
| 639 | 36,582 | 0.892 |
| 10 | 34,748 | 1.155 |
| 101 | 32,001 | 1.496 |
| 325 | 28,001 | 0.927 |
| 132 | 26,410 | 1.602 |
| 597 | 25,334 | 0.954 |

36 of the top 50 campaigns have |Σp/Σy − 1| < 0.25 (first 10 shown).

Definitions: LogLoss = average surprise at what happened; NE = LogLoss / LogLoss of always predicting the train base rate (<1 beats it); PR-AUC = ranking quality for rare positives; ROC-AUC = chance a converter outranks a non-converter; ECE = average gap between predicted and real rate over 20 equal-count bins; Σp/Σy = predicted conversions / real ones. ECE brackets from resampling are biased around the point estimate; read them as rough.
