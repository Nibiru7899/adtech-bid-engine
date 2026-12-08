# Bidding (relative comparisons on logged traffic)

The log holds only auctions the logging bidder won, so replay can only DROP impressions (subset selection). Read profit as a ranking of policies, never as expected uplift. `cost` and `cpo` are transformed values, so amounts are in dataset units, not money.
Units: cpo is rescaled by κ = Σcost/Σ(cpo·y) on train = 0.1092, so bidding the logged cost breaks even on train. Bids are clipped to [0.000000, 0.003427] (cap = p99 of logged cost).

| policy | wins | spend | profit | ROI |
|---|---|---|---|---|
| champion s=0.25 | 599,336 | 35.50 | 102.09 | 2.875 |
| uncalibrated s=0.25 | 599,336 | 35.50 | 102.09 | 2.875 |
| champion s=0.5 | 980,365 | 82.50 | 153.76 | 1.864 |
| uncalibrated s=0.5 | 980,365 | 82.50 | 153.76 | 1.864 |
| champion s=1.0 | 1,348,445 | 159.82 | 192.31 | 1.203 |
| uncalibrated s=1.0 | 1,348,445 | 159.82 | 192.31 | 1.203 |
| champion s=2.0 | 1,632,982 | 257.76 | 192.29 | 0.746 |
| uncalibrated s=2.0 | 1,632,982 | 257.76 | 192.29 | 0.746 |
| bid the logged cost | 1,940,140 | 603.17 | -0.08 | -0.000 |
| flat bid (avg CPO × base rate) | 1,699,860 | 196.25 | 128.32 | 0.654 |

## Budget-capped replay (champion s=1.0 vs logged cost)

| budget | policy | wins | profit |
|---|---|---|---|
| 25% of logged spend | champion s=1.0 | 1,262,740 | 180.30 |
| 25% of logged spend | bid the logged cost | 490,304 | -2.82 |
| 50% of logged spend | champion s=1.0 | 1,348,445 | 192.31 |
| 50% of logged spend | bid the logged cost | 979,653 | -2.31 |
| 100% of logged spend | champion s=1.0 | 1,348,445 | 192.31 |
| 100% of logged spend | bid the logged cost | 1,940,140 | -0.08 |

## Expected Utility (log-normal market price; sensitivity to σ)

| policy | σ=0.25 | σ=0.5 | σ=1.0 | σ=1.5 |
|---|---|---|---|---|
| champion s=1.0 | 192.86 | 195.72 | 205.51 | 217.14 |
| uncalibrated s=1.0 | 192.86 | 195.72 | 205.51 | 217.14 |
| bid the logged cost | 51.81 | 90.66 | 143.77 | 177.42 |
| flat bid (avg CPO × base rate) | 129.25 | 131.95 | 141.54 | 154.11 |

EU uses realised outcomes (cpo·y) and a smoothed win probability around the logged cost. The log-normal shape is an ASSUMPTION; verify against Chapelle (2015).
