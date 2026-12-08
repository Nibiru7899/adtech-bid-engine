# ADR-0008: Expected Utility plus replay as business metrics

**Status:** accepted; EU formula still to verify against Chapelle (2015).

**Context.** The log contains only won auctions, so a replay can only drop impressions (subset selection). `cost` and `cpo` are
transformed values on different scales.

**Decision.** Report hard replay (with budget caps) as a ranking of policies and Expected Utility with a sensitivity sweep over
sigma. `cpo` is rescaled by κ = Σcost / Σ(cpo·y) on train = 0.1092, so bidding the logged cost breaks even on train. Bids are
clipped to [0, 0.003427] (cap = p99 of logged cost).

**Evidence** (test days 27–30; source `reports/bidding.md`, dataset units, not money):

| policy | wins | profit | ROI | EU σ=0.25 | EU σ=1.0 | EU σ=1.5 |
|---|---|---|---|---|---|---|
| champion s=1.0 | 1,348,445 | 192.31 | 1.203 | 192.86 | 205.51 | 217.14 |
| flat bid (avg CPO × base rate) | 1,699,860 | 128.32 | 0.654 | 129.25 | 141.54 | 154.11 |
| bid the logged cost | 1,940,140 | -0.08 | -0.000 | 51.81 | 143.77 | 177.42 |

- Budget cap at 25% of logged spend: champion profit 180.30 vs logged-cost bidding -2.82.
- "Uncalibrated" equals the champion because the chosen calibrator is "none" (ADR-0007).
- E1 (attribution vs conversion label): ΔEU +20.61 [19.49, 21.73] for the champion; E2 (oracle vs production-realistic):
  ΔEU +14.16 [13.19, 15.76] (σ=1.0, `reports/experiments.md`).

**Consequences.** EU here assumes a log-normal market price centred on the logged cost with realised outcomes (cpo·y). This is an
assumption: **verify against Chapelle (2015) before quoting absolute values.** The champion ranks first at every σ tried (0.25–1.5), but
the two baselines swap places (flat bid ahead at σ ≤ 0.5, logged cost ahead at σ ≥ 1.0) and the absolute EU moves with σ. Replay profit is never presented as expected uplift.
