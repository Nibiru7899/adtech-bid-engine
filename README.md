# Project 2 — Ad-Tech Conversion Prediction & Real-Time Bid Calibration Engine

**Dataset:** Criteo Attribution Modeling for Bidding (`criteo_attribution_dataset.tsv.gz`, from Criteo's Hugging Face repo
`criteo/criteo-attribution-dataset`): 16,468,027 impressions over 31 days, 675 campaigns, **2.69% attributed conversion rate**
(4.90% for any conversion). Facts are measured in [`docs/data_audit.md`](docs/data_audit.md).
**Stack:** DuckDB/Polars · LightGBM · scikit-learn calibration · MLflow · FastAPI · Redis · Evidently-style PSI drift · k6 · Streamlit · Docker Compose
**Cloud:** none, by design (ADR-0009). Everything runs on one laptop; cost ₹0.

## How it works, in plain English
When a website has an ad slot, an auction runs in milliseconds and advertisers' computers bid for it. We are one of those
bidders. We only get paid when the ad leads to a purchase we are credited for, which happens about 27 times per 1,000 ads
(2.69%).
1. **Predict:** a model (LightGBM) estimates the chance this ad view leads to a credited purchase. It uses only information
   known *before* the auction: the campaign, nine anonymous context fields, the time, and what this user and campaign did in the
   past. Anything known later (clicks, the price paid, the purchase itself) would be cheating ("leakage") and is never a model input.
2. **Wait for late purchases:** a purchase can come up to 30 days after the ad (the label window W = 30 days). Campaign success
   rates are counted only once they are settled: we use "credited within 7 days", counted after those 7 days have passed.
3. **Calibrate:** the prediction must mean what it says, so "1%" really happens 1 time in 100. This matters because
   **the bid = chance × payout**, so an over-confident model overpays on every auction. We tried Platt, isotonic and temperature
   correction on separate calibration days; the raw LightGBM was already well calibrated there, so the champion uses none.
4. **Prove it in money:** we replay past auctions to see which bidding rule would have earned the most, and we also compute an
   "expected utility" that smooths over the uncertain winning price. Both have honest limits (see Limitations).
5. **Serve and explain:** a small web service in Docker answers `/bid` in about 4 ms at the 99th percentile, keeps user history
   in Redis, always clips the bid to a safe range, and keeps answering if Redis dies. A Streamlit screen shows the bid, the top 3
   reasons behind it (SHAP), the calibration check, the money comparison and live latency.

*Glossary:* **Calibration**: predicted % matches real %. **SHAP**: how much each input pushed the prediction up or down.
**Leakage**: using information from the future. **Label window W**: how long we wait before deciding "no purchase".

## Metrics in one sentence
- **LogLoss:** the average surprise the model shows at what really happened (lower is better).
- **NE (normalized entropy):** LogLoss divided by the LogLoss of always guessing the training average; below 1 beats that guess.
- **RIG (relative information gain):** 1 − NE, the share of the "average guess" surprise the model removes (higher is better).
- **PR-AUC:** how well the model ranks the rare buyers above everyone else (higher is better; random ≈ the positive rate).
- **ROC-AUC:** the chance a random buyer gets a higher score than a random non-buyer (0.5 is random).
- **ECE (expected calibration error):** the average gap between predicted and real purchase rate across 20 equal-sized groups of ads.
- **Σp/Σy:** predicted purchases divided by real purchases; 1.00 means the total forecast is right.
- **Expected Utility (EU):** expected profit of a bidding rule when the winning price is uncertain (modelled as log-normal around the logged price).
- **Replay profit:** value of credited purchases minus price paid, over the logged auctions a rule would have won.
- **p99 latency:** the response time that 99% of `/bid` requests beat.

## Headline results
All numbers are on the held-out test days 27–30 (1,940,140 impressions, 53,024 attributed conversions), measured in this repo.
The full generated tables are at the end of this file.

| What | Result | Source |
|---|---|---|
| NE, global-rate baseline | 1.014 [1.007, 1.020] | `reports/metrics.md` |
| NE, as-of campaign-rate baseline | 0.919 [0.912, 0.925] | `reports/metrics.md` |
| NE, hashed logistic regression | 0.802 [0.797, 0.807] | `reports/baselines.md` |
| **NE, LightGBM champion** (calibrator "none") | **0.790 [0.785, 0.795]**, ECE 0.0015, Σp/Σy 1.034, 5-seed sd 0.0002 | `reports/metrics.md` |
| E1: train on `attribution` vs `conversion` | champion better by ΔNE 0.076 [0.075, 0.077], ΔEU +20.6 [19.5, 21.7] | `reports/experiments.md` |
| E2: oracle vs production-realistic (delayed) training | cost of delay ΔNE 0.015 [0.014, 0.016], ΔEU +14.2 [13.2, 15.8] | `reports/experiments.md` |
| Replay profit (dataset units) | champion 192.31 (ROI 1.20) vs flat bid 128.32 vs bid-the-logged-cost −0.08 | `reports/bidding.md` |
| Expected Utility, σ = 1.0 | champion 205.51 vs logged cost 143.77 vs flat bid 141.54 | `reports/bidding.md` |
| `/bid` p99 latency at 100 / 200 / 400 RPS | 4.32 / 4.03 / 11.57 ms, 0.00% errors | `reports/latency.md` |

Brackets are 95% bootstrap ranges. Lineage: data sha256 `94ac7a465564`, config `eb35b84d4c17`, git `uncommitted`.

## Leakage audit
| Column | Available at bid time? | Use |
|---|---|---|
| `timestamp`, `campaign`, `cat1..cat9`, `time_since_last_click` | Yes | Features |
| `uid` | Yes | Key for backward-only user history only (impression count, time since last, first-seen). Never a raw feature |
| `attribution` | — | **Primary label** (`y_attr_w`): the platform is paid CPO only for attributed conversions (Diemert et al. 2017) |
| `conversion` | — | Secondary label, experiment E1 |
| `click`, `click_pos`, `click_nb`, `conversion_timestamp`, `conversion_id` | No | Dropped as features. `conversion_timestamp` is used only for label maturity |
| `cost`, `cpo` | No (known after winning) | Never features. Used only in the bidding replay and EU (`cpo` is populated on every row) |

## Architecture (as built)
```
TSV.gz ──DuckDB──► events.parquet (sorted by timestamp, day column)          make data / make audit
   │  Time split, W = 30 d: train days 0–23 · cal 24–26 · test 27–30 (configs/split.yaml, ADR-0002)
   ▼
src/bidengine/features  (ONE library for offline and online, ADR-0005)
   user counters · as-of campaign rate (7-day matured, smoothed) · dense categorical codes · time offsets
   │  property test: changing the future never changes past features
   ▼
Baselines (global rate, campaign rate, hashed LR) → LightGBM (5 seeds) → calibrator bake-off on cal days
   ▼
make eval (only place the test split is read) → reports/*.md, reliability.png, shap_global.png
   ▼
FastAPI /bid /health /model /metrics ── Redis (user + campaign state) ── model loaded in each of 4 workers
   │  bid = cpo·p·scale, clipped to [floor, cap]; Redis down → prior + fallback=true (100 ms deadline, 5 s circuit breaker)
   ▼
k6 constant-arrival-rate (reports/latency.md) · PSI drift + delayed calibration (reports/drift.md) · Streamlit Bid Explorer
```

## How to run
| Command | What it does |
|---|---|
| `make setup` | install all extras with `uv sync` and the pre-commit hooks |
| `make data` | download from Hugging Face, check sha256, write `data/processed/events.parquet` |
| `make audit` | regenerate `docs/data_audit.md` |
| `make features` | build the as-of feature table (Parquet cache) |
| `make baselines` | global rate, campaign rate, hashed LR → `reports/baselines.md` |
| `make train` | LightGBM (5 seeds) + calibrators, logged to MLflow |
| `make eval` | test-window metrics, experiments, bidding, plots → `reports/`, then refresh this README's results block |
| `make drift` | PSI drift and delayed-calibration report → `reports/drift.md` |
| `make serve` | `docker compose up --build` (API on port 8000 + Redis) |
| `make loadtest` | k6 at 100/200/400 RPS, 5 min each, inside the compose network → `reports/latency.md` |
| `make ui` | Streamlit Bid Explorer |
| `make test` | ruff + mypy strict + pytest on fixtures |
| `make parity` | online path vs offline features on fixture events |

Data (about 0.65 GB download) and models stay under `data/` and `models/` and are never committed.

## Limitations
- **Replay is subset selection.** The log holds only auctions the logging bidder won, so a replay can only drop impressions. Its
  profit ranks policies; it is not a forecast of uplift. `cost` and `cpo` are transformed, so amounts are dataset units, not money.
- **EU depends on an unverified assumption.** Expected Utility assumes a log-normal market price around the logged cost; this has
  not yet been checked against Chapelle (2015). The champion ranks first at every σ tried, but the absolute values move with σ.
- **The model goes stale.** Champion NE worsens across test days (0.766, 0.788, 0.807, 0.801 on days 27–30). Freshness (E6) was not tried.
- **Calibrator chosen on cal, test favours Platt.** The cal-day rule picked "none"; on test, Platt (ECE 0.00105) and isotonic (0.00055)
  beat none (0.00149). The choice was not changed after seeing test (ADR-0007).
- **`/metrics` is per worker.** The 4 uvicorn workers each keep their own counters; they are not aggregated.
- **Latency was measured on one laptop.** k6 and the API shared the same CPU, and the p99.9 tail reaches 99.62 ms at 400 RPS.
- **Licence.** The data is CC BY-NC-SA 4.0: non-commercial use only. Models trained on it must not be shipped as a product.
- Optional experiments: only E7 (bid shading, a first-price what-if) has a report (`reports/experiments_optional.md`); E4–E6 and E8
  (DCN-V2, ESMM, freshness, ablation), an Evidently HTML report and Grafana were not done at the time of writing.

## Done when
- [x] `make data train eval serve loadtest` all ran on the full data (docs/PROGRESS.md "Run-through results")
- [x] Baselines vs champion table with CIs, latency percentiles and the leakage audit are in this README
- [x] Every metric above is defined in one plain sentence
- [ ] `make parity` and `pytest tests/test_api.py` pass (Session 3 lists parity as built in docs/PROGRESS.md, but no run output is recorded there; re-run to tick)
- [ ] Reliability plot and drift report committed (they exist in `reports/`, but nothing is committed yet; the drift report is Markdown, not Evidently HTML)
- [ ] Bid Explorer UI passes the ux-copy and accessibility reviews (still owed; not yet viewed in a real browser)
- [ ] Fresh clone → `make setup test` green (not verified)
- [ ] EU formula verified against Chapelle (2015)

## Results (generated by `make eval`)
<!-- RESULTS:START -->
### Metrics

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

### Experiments

## E1: trained on `conversion` (vs `attribution`)

ΔNE (variant − champion) = 0.076117 [0.075064, 0.076823] (paired bootstrap over test days; positive = champion better).
ΔEU (champion − variant, σ=1.0) = 20.61 [19.49, 21.73] (range excluding 0 = a real difference; positive = champion earns more).

## E2: production-realistic training (vs oracle)

ΔNE (variant − champion) = 0.015024 [0.013917, 0.016009] (paired bootstrap over test days; positive = champion better).
ΔEU (champion − variant, σ=1.0) = 14.16 [13.19, 15.76] (range excluding 0 = a real difference; positive = champion earns more).

## E3: calibrators on test (fit on the cal days)

| calibrator | NE | ECE | Σp/Σy |
|---|---|---|---|
| none | 0.79011 | 0.00149 | 1.034 |
| temperature | 0.79011 | 0.00148 | 1.016 |
| platt | 0.78978 | 0.00105 | 0.998 |
| isotonic | 0.79076 | 0.00055 | 0.998 |

The champion's calibrator was chosen on the cal days BEFORE this table existed; this table is reported, not used for selection.

### Optional experiments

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


### Bidding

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

### Latency

Hardware: Intel64 Family 6 Model 183 Stepping 1, GenuineIntel, Windows-11-10.0.26300-SP0. API in Docker Compose with Redis; see docker-compose.yml for worker count. Warm-up excluded; each step ran at a fixed arrival rate (open model, no coordinated omission).

| step | achieved RPS | p50 | p95 | p99 | p99.9 | errors |
|---|---|---|---|---|---|---|
| rps100 | 100 | 2.80 | 3.68 | 4.32 | 5.14 | 0.00% |
| rps200 | 200 | 2.64 | 3.36 | 4.03 | 8.41 | 0.00% |
| rps400 | 400 | 2.55 | 4.57 | 11.57 | 99.62 | 0.00% |

### Drift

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

![Reliability diagram](reports/reliability.png)
![SHAP](reports/shap_global.png)
<!-- RESULTS:END -->
