# Baselines

Label `attribution`, W=30d. Config hash `ad537f2a04ba`, git SHA `uncommitted`, data sha256 `94ac7a465564`. Oracle split (train (0, 23), cal (24, 26), test (27, 30)).
Train base rate p̄ = 0.02697. LR trained on a 2,000,000-row uniform sample of train (seed 0); the campaign rate is the train-period rate smoothed with α=100 (the as-of rolling version is built in Session 2). Nothing was tuned on test.

## cal days 24–26: 1,524,872 rows, 38,748 positives

| model | LogLoss | NE | PR-AUC | ROC-AUC | ECE | Σp/Σy |
|---|---|---|---|---|---|---|
| global rate | 0.11845 [0.11760, 0.11934] | 0.95501 [0.94812, 0.96211] | 0.02541 [0.02517, 0.02566] | 0.50000 [0.50000, 0.50000] | 0.00202 [0.00131, 0.00179] | 1.061 |
| campaign rate (smoothed) | 0.10514 [0.10434, 0.10601] | 0.84770 [0.84125, 0.85465] | 0.09396 [0.09222, 0.09563] | 0.77137 [0.76857, 0.77421] | 0.00171 [0.00166, 0.00215] | 1.030 |
| hashed LR | 0.09360 [0.09292, 0.09435] | 0.75464 [0.74913, 0.76070] | 0.18692 [0.18318, 0.19020] | 0.85048 [0.84857, 0.85257] | 0.00082 [0.00066, 0.00112] | 0.983 |

## test days 27–30: 1,940,140 rows, 53,024 positives

| model | LogLoss | NE | PR-AUC | ROC-AUC | ECE | Σp/Σy |
|---|---|---|---|---|---|---|
| global rate | 0.12534 [0.12451, 0.12611] | 1.01049 [1.00385, 1.01670] | 0.02733 [0.02710, 0.02754] | 0.50000 [0.50000, 0.50000] | 0.00121 [0.00037, 0.00066] | 0.987 |
| campaign rate (smoothed) | 0.11129 [0.11054, 0.11196] | 0.89721 [0.89121, 0.90262] | 0.09851 [0.09710, 0.10028] | 0.77042 [0.76871, 0.77234] | 0.00170 [0.00149, 0.00198] | 0.974 |
| hashed LR | 0.09942 [0.09882, 0.10007] | 0.80151 [0.79671, 0.80678] | 0.19208 [0.18865, 0.19569] | 0.84767 [0.84603, 0.84898] | 0.00108 [0.00090, 0.00127] | 0.965 |

Definitions: LogLoss = average surprise at what happened; NE = LogLoss / LogLoss of always predicting p̄ (<1 beats it); PR-AUC = ranking quality for rare positives; ROC-AUC = chance a converter outranks a non-converter; ECE = average gap between predicted and real rate over 20 equal-count bins; Σp/Σy = predicted conversions / real ones. Brackets are 95% bootstrap ranges over impressions (100 resamples, seed 0).
