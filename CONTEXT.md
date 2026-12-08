# CONTEXT — Ad-Tech Conversion Prediction & Bid Calibration Engine

> Source of truth for *why* this system is built the way it is. `AGENTS.md` covers *how to work in the repo*.
> Anything marked **(verify)** is a belief that has not been measured yet. Measure it in Session 1 and replace the
> marker with the real number. Never quote an unverified number in the README or in an interview.

---

## 1. Problem, users, why it matters

**Problem.** A demand-side platform (DSP) receives a bid request for every ad impression and has roughly 10–100 ms to answer
with a price. Under CPA billing, the advertiser pays the platform a fixed `CPO` for each *attributed* conversion. The
platform pays the exchange `cost` for each impression it wins. The platform's expected profit per impression is
therefore

```
E[profit | x, win] = CPO · P(attributed conversion | x, displayed) − cost
```

In a second-price auction the dominant-strategy bid is the expected value `b* = CPO · p̂(x)`. That makes **the
predicted probability the price**: a model that is 20% overconfident overbids by 20% on every impression. Ranking
quality (AUC) is not enough. The probabilities must be *calibrated*.

**Users.**
- The bidder service (machine), which needs `p̂` within a p99 latency budget.
- Campaign/finance analysts, who need ROI and spend forecasts that match what actually happens.
- ML engineers, who need to retrain, compare and roll back models safely.

**Why it matters (portfolio angle).** This project demonstrates four things that separate production ML from Kaggle ML:
leakage discipline, delayed and censored labels, calibration, and evaluation in business units (profit) rather than
only statistical ones. It also shows training/serving parity in a low-latency service.

**Out of scope (deliberately).**
- Real RTB integration (OpenRTB parsing, exchange connections). We expose a simplified `/bid` contract.
- Budget pacing and multi-campaign budget allocation. These are named as future work. A simple fixed-budget cap is used in the replay only.
- Learning the market price / landscape forecasting beyond what the expected-utility metric needs.
- Cloud deployment. There is no AWS in this project. ADR-0009 explains why.

---

## 2. Data facts

**Dataset:** *Criteo Attribution Modeling for Bidding Dataset*, released with Diemert, Meynet, Galland & Lefortier (2017),
*"Attribution Modeling Increases Efficiency of Bidding in Display Advertising"* (AdKDD/TargetAd workshop at KDD 2017).
Source: Criteo's own Hugging Face repo `criteo/criteo-attribution-dataset` (the old go.criteo.net link was dead; sha256 verified by `make data`).
License: **CC BY-NC-SA 4.0**, confirmed on the Criteo dataset page. Fine for a portfolio, not for commercial use.

| Fact | Value | Status |
|---|---|---|
| Rows (impressions) | 16,468,027 | (measured, see docs/data_audit.md) |
| Conversions | `conversion`=1 on 806,196 rows (4.90%); `attribution`=1 on 442,424 rows → **positive rate 2.69%** (the earlier "~45K, 0.27%" belief was wrong) | (measured, see docs/data_audit.md) |
| Campaigns | 675 (users: 6,142,256) | (measured, see docs/data_audit.md) |
| Time span | **31 days** (days 0–30), `timestamp` in seconds from 0 to t_max 2,671,199 s; `max(conversion_timestamp)` 5,262,888 s ≈ t_max + 30 d | (measured, see docs/data_audit.md) |
| File | `criteo_attribution_dataset.tsv.gz`, 653,015,824 bytes compressed, sha256 `94ac7a46…1a98`; raw size not measured | (measured, see docs/data_audit.md) |
| Sort order | `events.parquet` is written sorted by `timestamp` with a `day` column by `make data` (raw TSV order not relied on) | (measured, see docs/data_audit.md) |
| Daily attributed rate | flat 2.50–2.89% through day 30: no right-censoring | (measured, see docs/data_audit.md) |
| Delay CDF (converted rows) | ≤1h 23.1%, ≤1d 34.4%, ≤7d 62.6%, ≤14d 79.3%, ≤30d 100%; q80 14.3 d, q90 21.0 d, q95 25.1 d | (measured, see docs/data_audit.md) |
| `attribution` per `conversion_id` | all-or-nothing: either every row of a conversion has `attribution`=1 or none does (not exactly one) | (measured, see docs/data_audit.md) |
| `cpo` | populated (>0) on **all** rows, no nulls or zeros; Σcost / Σ(cpo·attribution) = 0.109 | (measured, see docs/data_audit.md) |
| `cost` | no zeros or nulls; min 1e-5, median 7.6e-5, p99 3.5e-3, max 0.058 (transformed units, not money) | (measured, see docs/data_audit.md) |
| uid cold start | 51.7% of users seen once (19.3% of rows) | (measured, see docs/data_audit.md) |
| Sentinels | `time_since_last_click` = −1 on 8,770,820 rows (53%); `cat*` have no nulls or −1; cat7 57,196 distinct, cat3 1,829, the rest ≤ 70 | (measured, see docs/data_audit.md) |

**Schema and leakage classification.** The semantics come from the dataset README. Every row must be re-checked against it in Session 1.

| Column | Meaning (per dataset docs) | Known at bid time? | Role |
|---|---|---|---|
| `timestamp` | impression time (s) | yes | split key, time features |
| `uid` | user id (hashed) | yes | key for **backward-only** user history. Never a raw feature |
| `campaign` | campaign id | yes | feature (categorical) |
| `cat1`…`cat9` | contextual categorical features (hashed) | yes | features |
| `time_since_last_click` | time since the user's last click; −1 if none (−1 on 53% of rows, measured, see docs/data_audit.md; scope per campaign vs global not measured) | yes | feature |
| `click` | impression was clicked | **no** (post-impression) | auxiliary label (multi-task) |
| `conversion` | a conversion followed this impression within 30 days (every converted row has delay ≤ 30 d, measured, see docs/data_audit.md; the click requirement was not measured) | **no** | candidate label A |
| `conversion_timestamp` | time of conversion | **no** | label maturity / delay analysis only |
| `conversion_id` | conversion id (many impressions → one conversion) | **no** | dedup / analysis only |
| `attribution` | conversion **attributed to Criteo** (last-click-style) | **no** | **candidate label B (primary)** |
| `click_pos`, `click_nb` | position and count of clicks before the conversion | **no** | dropped (future info) |
| `cost` | price paid for the impression, transformed (never 0 or null; median 7.6e-5) (measured, see docs/data_audit.md) | **no** (known after winning) | replay "market price" only |
| `cpo` | cost-per-order paid on an attributed conversion, transformed; populated on all rows (measured, see docs/data_audit.md) | **depends**: see below | value `v` in the bid, **never** a model feature |

**Label decision (an important correction to the first README draft).** `attribution` is not just a leaky column. It is
the **economically correct label**, because the platform is only paid `CPO` for *attributed* conversions. Diemert et al.
make exactly this argument: bidding on `P(attributed conv)` is more efficient than bidding on `P(conv)`. Plan:
- **Primary model:** `y = attribution`.
- **Secondary model:** `y = conversion`, used as a comparison and to reproduce the paper's claim on our own split.

**`cpo` trap.** If `cpo` is populated only on attributed rows, then "cpo > 0" leaks the label. Session 1 must measure whether `cpo` is
populated for all rows. If it is not, derive a per-campaign CPO from *past* attributed rows (as-of), or treat it as a
campaign contract constant known in advance. Document the choice in ADR-0004.
*Measured:* `cpo` is > 0 on all 16,468,027 rows (attributed and not), so "cpo > 0" does not leak the label (measured, see docs/data_audit.md).
Whether it is constant per campaign was not checked.

**Quirks to measure before modeling (Session 1 checklist).**
1. Positive rate per day. A decay over the final days means right-censoring (§5, R1).
2. Distribution of conversion delay `conversion_timestamp − timestamp`: the CDF at 1h, 1d, 7d, 14d, 30d.
3. Whether `max(conversion_timestamp)` is greater than `max(timestamp)`. If it is, the maintainers tracked conversions past the impression window.
4. Cardinality and frequency tail of `uid`, `campaign` and `cat1..9`. Measure the % of `uid` values seen only once (cold start).
5. Conversions per `conversion_id` (multi-touch), and whether exactly one row per conversion has `attribution=1`.
6. Distribution of `cost`: zeros, heavy tail, and per-campaign scale.
7. Encoding of nulls and sentinels (−1) in the `cat*` columns.

---

## 3. SOTA / industry reference (what we borrow and why)

| Reference | Idea we use | How it shows up here |
|---|---|---|
| He et al. 2014, *Practical Lessons from Predicting Clicks on Ads at Facebook* | **Normalized Entropy (NE)** as the headline metric. Calibration matters. Data freshness matters. | NE/RIG reported for every model, plus a freshness experiment (E6) |
| Chapelle 2014, *Modeling Delayed Feedback in Display Advertising* (KDD) | Conversions arrive late. Naive labels are biased toward 0 for recent impressions. | Label-maturity window `W`, maturity gap in training (§4, E2) |
| Chapelle 2015, *Offline Evaluation of Response Prediction in Online Advertising Auctions* (WWW) | **Expected Utility (EU)**: offline bidding metric that integrates over an assumed distribution of competing bids around the observed cost | Primary business metric alongside hard replay (§6) |
| Diemert et al. 2017 (dataset paper) | Attribution-aware labels beat conversion labels for bidding. Utility-based evaluation. | Label choice (§2), experiment E1 |
| Ma et al. 2018, *ESMM* (SIGIR) | Multi-task `pCTR` and `pCTCVR` over the full impression space, to address sample-selection bias and the sparsity of conversion labels | Stretch challenger (E5). Click is a dense auxiliary signal |
| Wang et al. 2021, *DCN-V2* (WWW); Guo et al. 2017, *DeepFM* | Deep feature-interaction models; SOTA on large-scale CTR benchmarks | GPU challenger (E4) |
| Niculescu-Mizil & Caruana 2005; Platt 1999; Kull et al. 2017 (beta calibration); Guo et al. 2017 (temperature scaling) | Calibration methods and their failure modes | Calibration bake-off (E3) |
| Ke et al. 2017, *LightGBM* | GBDT with native categoricals and histogram splits | Main production model |
| Micci-Barreca 2001; CatBoost "ordered target statistics" (Prokhorenkova et al. 2018) | Target encoding without target leakage | Time-ordered target encoding (§4) |

**Honest expectation.** With only about 12 base features, mostly low-to-mid-cardinality categoricals, a well-tuned GBDT is
usually competitive with deep CTR models. Deep models tend to win at very large scale and with high-cardinality ID crosses.
We treat DCN-V2 as a *hypothesis to test*, not as a SOTA claim to make. Note that "0.1% relative LogLoss improvement is significant" is a
norm reported in the CTR literature for large-scale production (verify the attribution, e.g. the DCN papers). At our scale, check whether
the gain is larger than seed variance (§6.4).

---

## 4. End-to-end architecture

```
 ┌──────────────────────────────── OFFLINE (batch, reproducible) ─────────────────────────────────┐
 │ download.py ──sha256──► data/raw/pcb_dataset_final.tsv                                           │
 │      │ DuckDB: typed read, sorted by timestamp, day = ts // 86400                                │
 │      ▼                                                                                          │
 │ data/processed/events.parquet  ──► data audit report (Session 1: §2 quirks → docs/data_audit.md)   │
 │      │                                                                                          │
 │      ▼  split.py: time split + label-maturity gap (config: W, train/cal/test days)              │
 │ features/ (ONE library, pure functions over an event stream, used offline AND online)           │
 │   • user state: n_imps_user, n_imps_user_campaign, secs_since_prev_imp, prior_clicks_user       │
 │   • as-of target stats: campaign_attr_rate (only labels matured before t), Bayesian-smoothed    │
 │   • categorical: cat* with rare-bucketing (freq < k → OTHER), LightGBM native categorical        │
 │   • time: hour, dow (from relative ts; caveat §5 R8)                                           │
 │      ▼                                                                                          │
 │ models: global-rate → LR(hashed one-hot) → LightGBM → [stretch] DCN-V2 / ESMM (PyTorch, GPU)     │
 │      ▼  calibrate on cal window: none | Platt | isotonic | beta | temperature  (pick by NE+ECE)   │
 │ eval: NE, RIG, LogLoss, PR-AUC, ROC-AUC, ECE(eq-mass), calib ratio Σp/Σy (global + per campaign)│
 │       bidding: hard replay + Chapelle Expected Utility; budget-capped profit & ROI               │
 │      ▼                                                                                          │
 │ MLflow (sqlite backend): run = {git sha, data sha, config, metrics, plots}; registry alias      │
 │   "champion" = pyfunc(model + calibrator + feature schema version)                              │
 └──────────────────────────────────────────────────────────────────────────────────────────────────┘
 ┌──────────────────────────────── ONLINE (docker compose) ────────────────────────────────────────┐
 │ client / k6 ──► FastAPI /bid (uvicorn, N workers)                                                │
 │                   1. validate BidRequest (Pydantic)                                              │
 │                   2. read user state + campaign stats from Redis (1 pipelined round-trip)        │
 │                   3. features = SAME feature functions on (request, state)                       │
 │                   4. p = calibrator(model(features)) — in-process, no network hop                │
 │                   5. bid = clip(CPO · p · shade, floor, cap); log request+features+p (sampled)   │
 │                   6. async: update user state in Redis                                           │
 │                 /health, /metrics (Prometheus histograms), /model (version)                      │
 │ Evidently job (batch): drift on features + p̂; delayed-label calibration once labels mature      │
 └──────────────────────────────────────────────────────────────────────────────────────────────────┘
```

| Component | What | Why | How | Alternatives rejected (and why) |
|---|---|---|---|---|
| Storage | Parquet + DuckDB | 2.4 GB TSV → about 0.5 GB columnar (verify), fast scans, SQL for audits | `COPY (SELECT … ORDER BY timestamp) TO parquet` | Pandas `read_csv`: slow and memory-hungry. Postgres: unnecessary |
| Split | time-based with a maturity gap | random splits leak the future and inflate metrics; the gap mimics production label delay | config-driven days; test the gap = W | k-fold random CV: leaks; one-day test: too noisy |
| Features | single pure library | removes training/serving skew by construction | Polars/NumPy functions over (event, state) → feature vector; offline = fold over the event stream | separate SQL offline + Python online: two implementations always drift |
| Model | LightGBM | strong on tabular data with categoricals, CPU-fast, tiny inference cost | native `categorical_feature`, `min_data_per_group`, `cat_smooth`, early stop on the cal window | XGBoost: similar, no edge here. CatBoost: good TE built in but slower; it is an *optional* challenger |
| Calibration | post-hoc on a held-out time window | the bid is linear in p; GBDT trained on a 0.27% rate is often miscalibrated after regularization and early stopping | fit the calibrator on cal days only; evaluate on test | calibrating on train data: overfit; on test data: cheating |
| Bidding metric | Expected Utility + hard replay | AUC doesn't price; replay is biased (§5 R3); EU is the literature's answer | implement EU from Chapelle 2015 (verify the formula from the paper) | only "ROI on replay": biased toward conservative bids |
| Registry | MLflow (sqlite) | lineage + aliases; free; local | `mlflow.pyfunc` wrapper bundles the feature-schema version | W&B: SaaS account; DVC alone: no serving story |
| Serving | FastAPI in-process model | LightGBM single-row predict is sub-millisecond (verify); a network hop would dominate | model loaded at startup; `predict` on a NumPy row, not a DataFrame | separate model server (Triton/BentoML): an extra hop with no benefit for a GBDT |
| Online state | Redis | user counters must be shared across workers and survive restarts | hashes per uid; pipelined `HMGET`; TTL 30d | in-process dict: wrong with >1 worker. A DB: too slow |
| Load test | k6 constant-arrival-rate | an open-model load generator avoids coordinated omission in the latency numbers | docker `grafana/k6`, fixed RPS steps, report p50/p95/p99/p99.9 | Locust default (closed loop): understates the tail |
| Monitoring | Evidently + delayed calibration check | drift alone isn't enough; what matters is *calibration drift once labels arrive* | batch job over logged requests; join labels after W | real-time alerting stack: beyond scope |

---

## 5. Red-team review (assume it will break; say how)

Each row lists: risk / likelihood / impact / detection signal / mitigation / fallback.

**R1. Right-censored labels (delayed feedback).** *Likelihood: high. Impact: high.*
If conversions can occur up to 30 days after an impression and data collection stopped at day 30, impressions on days 25–30 are
labeled 0 even when they would have converted. The test set then has a biased-low base rate. Calibration looks
"overconfident" when it isn't, and every model comparison is contaminated.
*Detect:* daily positive rate falls over the last days. The delay CDF shows significant mass beyond the remaining window.
*Mitigate:* choose a **label window W** from the delay CDF (smallest W with CDF ≥ 0.95; expected to be days, measure first).
Redefine `y_W = 1[converted within W]`, and **exclude from evaluation any impression with `t > T_end − W`**. Report the base rate per
split after the fix. *Fallback:* if W must be large, shorten the test window and say so. Model delay explicitly
(Chapelle 2014) only as a stretch goal.

**R2. Label maturity in training (production realism).** *Likelihood: certain in production. Impact: medium.*
A model deployed at time T can only learn from impressions whose labels have matured, i.e. `t ≤ T − W`. Training on all data up to T is
an "oracle" setting that real systems never get.
*Mitigate:* two training regimes. **Oracle** (an upper bound) and **production-realistic** (a gap of W between train end and cal/test start).
Report both. The difference is the *cost of delayed feedback* (experiment E2). This is a strong interview point.

**R3. Selection bias in the offline replay.** *Likelihood: certain. Impact: high for business claims.*
The log contains only auctions that Criteo **won** under its production bidder. If our bid is above Criteo's, we cannot see
the auctions Criteo lost and we would have won. If our bid is below `cost`, we know we lose. So the replay can only *remove*
impressions, never add them, which biases it toward conservative strategies and gives no information about scaling up.
*Mitigate:* (a) present the replay as a "subset-selection" profit on logged traffic, never as an expected uplift;
(b) add Chapelle's **Expected Utility**, which smooths win probability around the observed cost under an explicit
distributional assumption, and run a sensitivity analysis over its shape parameter; (c) mention IPS/doubly-robust
counterfactual estimators and why they *don't apply cleanly*: the logging policy's propensities are not in the data.
*Fallback:* rank models by NE + calibration + EU, and treat replay ROI as supporting evidence only.

**R4. `cost` / `cpo` semantics or scaling.** *Likelihood: medium. Impact: high.*
If either is rescaled by an unknown factor, or `cpo` exists only on positive rows, then profit in absolute "money" is meaningless and
the bid formula may leak. *Detect:* check null/zero patterns of `cpo` against `attribution`, and the ratio
`Σ cost / Σ (cpo · attribution)` overall. *Mitigate:* report **relative** profit (vs. a baseline policy) and normalize
units. Treat CPO as a campaign constant derived as-of. Make it explicit in ADR-0004.

**R5. Target encoding leaks through time or through unmatured labels.** *Likelihood: high if implemented naively. Impact: high (silently inflated metrics).*
A campaign conversion rate computed over the full training set uses labels that weren't known at time t.
*Mitigate:* as-of statistics that use only rows with `t_row + W ≤ t` (matured) **or** `conversion_timestamp < t` (observed),
plus Bayesian smoothing `(k + α·p0)/(n + α)`. *Test:* a property test where permuting or perturbing rows after t never changes features at t
(`tests/test_no_lookahead.py`).

**R6. High-cardinality categoricals overfit in LightGBM.** *Likelihood: medium. Impact: medium.*
*Detect:* a large train/cal NE gap, and split importance concentrated in rare categories. *Mitigate:* rare-bucketing
(freq < k → OTHER, with k tuned), `min_data_per_group`, `cat_l2`, `cat_smooth`, or frequency encoding. *Fallback:* hashed one-hot
plus LR, which is robust.

**R7. Isotonic calibration overfits sparse positives.** *Likelihood: high (≈ a few thousand positives in the cal window) (verify the count).*
Isotonic is a step function. With few positives it creates plateaus and is unstable at the high-p tail, which is exactly where
the large bids come from. *Mitigate:* compare Platt, beta, temperature (on logit) and isotonic, using **equal-mass** bins.
Prefer the parametric method unless isotonic wins on a *second* held-out window. Use bootstrap CIs on ECE.

**R8. Time features are fake.** `timestamp` starts at 0, so "hour" and "dow" are offsets from an unknown origin, not wall-clock time.
*Mitigate:* use them as cyclical offsets (still valid for periodicity), state the caveat, and never claim "users convert more at 9pm".

**R9. `uid` cold start and leakage through ID memorization.** Most users may appear only a few times (verify).
*Mitigate:* never feed the raw `uid`. Use count/recency features with an explicit "first seen" flag. Evaluate separately on
cold users (`n_prev_imps = 0`).

**R10. Training/serving skew.** *Likelihood: high in real systems. Impact: high and silent.*
*Mitigate:* a single feature library, plus a **parity test**: replay test-day events through the online path
(Redis state updates in time order) and assert that the features equal the offline batch features exactly (counts) or within
1e-9 (rates). Run it in CI on the fixture. *Fallback:* if exact parity is impossible for some feature, drop that feature.

**R11. Latency numbers lie.** Python GC, cold JIT, first request after load, and Windows/WSL2 networking noise all distort them.
*Mitigate:* warm up, measure server-side with Prometheus histograms and client-side with k6 (open model), run
≥ 5 min per RPS step, and report the hardware and worker count. A target of p99 < 20 ms at a stated RPS is plausible but **must be measured**.

**R12. Seeds and variance masquerade as gains.** NE differences of 0.1–0.5% may be noise.
*Mitigate:* use 3–5 seeds and a paired bootstrap over test *days* or *users*. Only claim wins whose CI excludes 0.

**R13. Ethics/licence.** The data is non-commercial (verify). Don't publish model weights trained on it as a product.

**README weaknesses fixed by this doc:** (1) `attribution` is now the primary label instead of being dropped;
(2) the time split gets a maturity gap and a censoring fix; (3) Locust is replaced by k6 constant-arrival-rate; (4) NE/RIG and Expected Utility are added;
(5) the replay is framed honestly as biased.

---

## 6. Evaluation protocol

### 6.1 Splits (initial config, revised once W is measured)
- `W` = label window from the delay CDF (Session 1).
- **Anchor the splits backward from the last mature day,** not forward from day 0. With fixed forward boundaries (e.g. test `[24, 29 − W]`), test is **empty for W ≥ 6 days**.
  - Let `M = 29 − W_days` (the last day whose labels are fully observed).
  - **Oracle:** test `[M − 3, M]`, cal `[M − 6, M − 4]`, train `[0, M − 7]`.
  - **Production-realistic:** same cal/test, but train `[0, M − 7 − W_days]`, so the model only sees labels that had matured at deployment.
- **Trade-off on W:**
  - If the 95% delay quantile is long (e.g. ≥ 10 days), train shrinks fast.
  - In that case use W at a lower quantile (e.g. 80–90%). The label becomes "converted within W", which is a slightly different but still well-defined target. Report how much positive mass this drops.
  - Stop and ask if train < 10 days or test has < 2k positives (AGENTS §9).
- Labels everywhere are `y_W`. All numbers are reported on the **same** test rows for every model.

### 6.2 Metric definitions
- **LogLoss** `L = −(1/N) Σ [y log p + (1−y) log(1−p)]`, with p clipped to `[1e-7, 1 − 1e-7]`.
- **Normalized Entropy** `NE = L / H(p̄)`, where `H(p̄) = −[p̄ log p̄ + (1−p̄) log(1−p̄)]` and `p̄` is the **training** base rate
  (He et al. 2014). `NE < 1` means the model beats predicting the base rate. **RIG = 1 − NE.**
- **PR-AUC** (average precision). It is informative at a 0.27% base rate. **ROC-AUC** is reported but not used to make decisions.
- **ECE (equal-mass)**: sort by p and split into B=20 bins of equal count; `ECE = Σ_b (n_b/N) |ȳ_b − p̄_b|`. Also report
  **calibration ratio** `C = Σp / Σy`, globally and per campaign (the top-50 campaigns by volume). Target: |C−1| < 0.05 globally.
  Equal-width bins are useless here because nearly all mass sits in the first bin.
- **Reliability diagram** with bootstrap bands.
- **Hard replay profit:** `bid_i = CPO_i · p_i · s`; win if `bid_i ≥ cost_i`; `profit = Σ_win (CPO_i · y_i − cost_i)`;
  `ROI = profit / Σ_win cost_i`; also a budget-capped variant (spend capped at X% of logged spend).
- **Expected Utility (Chapelle 2015):** implement exactly per the paper (verify the formula and the distribution of the competing bid).
  Report EU for each model and its sensitivity to the distribution parameter.
- **Latency:** p50/p95/p99/p99.9 at fixed RPS, server-side and client-side, plus the error rate.

### 6.3 Baselines (every metric reported for all of them)
1. Global base rate (NE = 1 by definition, which sanity-checks the harness).
2. Per-campaign as-of rate.
3. LR on hashed one-hot (sklearn `SGDClassifier`/`LogisticRegression`, saga).
4. LightGBM uncalibrated.
5. LightGBM + best calibrator (the champion candidate).
6. Stretch: DCN-V2, ESMM.
7. Bidding policy baselines: "bid the logged cost" (≈ Criteo's actual behaviour) and "flat bid = average CPO × base rate".

### 6.4 Anti-self-deception rules
- The test split is touched **only** by `make eval` on a committed config. No tuning against it.
- All hyperparameter search happens on cal days, or on a split *inside* train.
- Report mean ± 95% CI from 5 seeds and from a paired bootstrap by test day/user.
- Any result that "beats the paper" triggers a leakage hunt before it is celebrated.
- Log the git SHA, data SHA and config hash with every metric. Numbers without lineage don't go in the README.

### 6.5 Targets
"Measure first." The only a-priori targets are structural: NE(LGBM) < NE(LR) < 1; |C−1| < 0.05 after calibration;
the parity test passes; p99 < 20 ms at a stated RPS on this laptop. Everything else gets a number after Session 2.

---

## 7. Experiment plan

| ID | Hypothesis | Method | Success criterion |
|---|---|---|---|
| E1 | Training on `attribution` gives higher EU/profit than training on `conversion` (reproduces Diemert et al.) | two LightGBM models, same features; bid with CPO·p; evaluate on attributed outcome | EU(attr) > EU(conv) with CI excluding 0 |
| E2 | The cost of delayed feedback is measurable | oracle vs production-realistic training regimes | report ΔNE and ΔEU; any sign is a valid finding |
| E3 | Parametric calibration (Platt/beta) is more stable than isotonic at our positive count | 5 calibrators × 5 seeds; ECE + NE on test; second held-out window | pick the method with best NE and ECE CI overlap; prefer the simpler one on ties |
| E4 | DCN-V2 beats LightGBM given only ~12 base features | PyTorch DCN-V2 on GPU (embeddings dim 16–32, batch 8k, fp16), same splits | ΔNE < 0 with CI excluding 0; otherwise report "GBDT wins" (an equally valid result) |
| E5 | Multi-task click auxiliary (ESMM-style) helps sparse campaigns | shared embeddings, pCTR and pCTCVR heads; compare on the tail campaigns (lowest-volume decile) | NE improvement on the tail slice without hurting global calibration |
| E6 | Freshness matters (He et al.) | retrain daily over a rolling window vs one frozen model; evaluate per test day | NE degradation slope of the frozen model > 0 |
| E7 | Bid shading improves profit under a first-price assumption | shade factor s ∈ [0.5, 1.0] grid; first-price replay (pay your bid) | report the optimal s and the profit curve; note that the data was second-price-ish (verify) |
| E8 | Feature ablation | drop each feature group (user history, TE, cat*, time) | an importance table in NE units; prune groups with ΔNE ≈ 0 for latency |

The order is E1 → E2 → E3 → E8 (core), then E4/E5/E6/E7 (stretch, each time-boxed to 2 days).

---

## 8. Operational concerns

- **Reproducibility:** `uv.lock`; seeds; the data SHA256 recorded in `data/processed/MANIFEST.json`; every config committed;
  MLflow run IDs referenced in the README tables; `make eval` regenerates all tables and plots.
- **Compute budget:** full LightGBM fit ≈ minutes on 20 threads (verify). Cap `num_threads=16` so the machine stays usable.
  DuckDB `memory_limit='8GB'`. Docker/WSL capped at 10 GB. Deep models on GPU with fp16; check that they fit in 8 GB at batch 8k (verify).
- **Observability:** structured JSON logs (request id, model version, latency, bid). Prometheus `/metrics`: request latency
  histogram, Redis latency, bid distribution, error counts. A sampled request log (1%) lets Evidently compute drift and delayed calibration.
- **Model lifecycle:** MLflow alias `champion` and `challenger`. The service loads the alias at startup, and `/model` reports the version.
  Rollback means moving the alias and restarting. Shadow scoring of the challenger is optional.
- **Failure modes and defaults:** if Redis is down, use cold-user features (`n_prev = 0`), flag the response, and keep serving.
  If the model fails to load, the service refuses to start (fail fast). If the request is invalid, return 422 and never a bid.
  Every bid is **clipped to [floor, cap]** so a calibration bug cannot become an unbounded spend.
- **Security:** no secrets are needed. Pin images. Redis is not exposed outside the compose network.
- **Cost:** ₹0. Everything is local. The only spend is disk (~5 GB).

---

## 9. Session plan (3 chats)

| Session | Goal | Core scope | Optional | Exit evidence |
|---|---|---|---|---|
| **1. Data truth & harness** | Know exactly what the data means and how we'll judge models, before training anything. | data → Parquet, audit (delay CDF, W, cpo pattern), backward-anchored splits, metrics with tests, 3 baselines | — | audit doc with no "(verify)" left, metric unit tests, baseline table |
| **2. Model & money** | A calibrated model that earns more expected utility, with reasons. | leak-proof features, LightGBM, calibration bake-off, E1/E2, replay + EU, SHAP | DCN-V2, ESMM, freshness, shading, ablation | reports with CIs, champion in MLflow |
| **3. Serve, explain, show** | The same model answers live bid requests fast, and anyone can see why. | FastAPI + Redis, parity, clipping, k6, Evidently, Bid Explorer UI, docs | shadow scoring, Grafana | parity green, latency table, accessible UI |

**Why split here.** Session 1 fixes the *rules of the game* (labels, W, splits, metrics). Changing them later invalidates everything, so they are frozen first. Session 2 is pure offline ML. Session 3 is pure engineering and presentation, and depends only on the frozen champion.

**What we simplified for explainability.** One production model (LightGBM) with SHAP reasons instead of a deep model. Deep models are optional challengers. There are three calibrators in core instead of five. Expected Utility is explained in the UI as "profit if the auction behaves like history, ± uncertainty".

## 10. Interview narrative

**30-second pitch:** "I built a CPA bidder on Criteo's 16.5M-impression attribution dataset. The model's probability
*is* the bid, so I optimized for calibration and expected utility, not AUC. I handled three production problems most
projects ignore: leakage from post-impression columns, delayed conversions censoring recent labels, and
training/serving skew, which a replay-based parity test catches. It serves calibrated bids at p99 X ms."

**Hard questions:**
- *"Why not just maximize AUC?"* AUC ignores scale. The bid is linear in p, so a model with perfect AUC that is
  2× overconfident doubles spend. NE captures both discrimination and calibration. ECE and Σp/Σy isolate calibration.
- *"Your replay says +X% profit. Would that be true live?"* No. The log has only won auctions, so the replay can only drop
  impressions. I report Expected Utility with a sensitivity analysis, and I treat replay profit as directional only. A real answer needs an A/B test.
- *"How do you know you didn't leak?"* There's a column-level audit table, an as-of feature engine with property tests that perturb the future,
  label-maturity-aware target encoding, and a rule that any result beating the paper triggers a leakage hunt.
- *"Isotonic or Platt?"* I measured both. With only a few thousand positives in the calibration window (state the real number), isotonic
  overfits the tail where the large bids are. I chose X because of Y (cite E3).
- *"Why LightGBM over deep models?"* I tested DCN-V2 on the GPU (E4). With about 12 base features, the result was Z. Deep models earn their
  cost with high-cardinality ID crosses at billion-row scale.
- *"What happens when conversions arrive 10 days late?"* I chose W from the delay CDF, excluded immature test impressions,
  and measured the cost of training with a maturity gap (E2). Chapelle 2014 models the delay directly, which is my next step.
- *"What if Redis dies?"* The service degrades to cold-user features, flags the response, clips bids and keeps serving. That case is load-tested.
- *"Why no cloud?"* A sub-20 ms bidder needs always-on compute plus a cache, which costs money for zero learning gain over
  Docker. My other projects show AWS where it's the right tool (ADR-0009).

---

## 11. ADR list (`docs/decisions/`)

| ADR | Decision |
|---|---|
| 0001 | DuckDB + Parquet for data prep (vs Pandas) |
| 0002 | Time-based split with a label-maturity gap (vs random CV) |
| 0003 | Primary label = `attribution` (vs `conversion`) |
| 0004 | Treatment of `cost` / `cpo` (replay-only; CPO as an as-of campaign constant) |
| 0005 | Single feature library for offline and online (vs SQL + Python) |
| 0006 | LightGBM champion; deep models as challengers |
| 0007 | Calibration method chosen by E3 |
| 0008 | Expected Utility + replay as business metrics; replay bias acknowledged |
| 0009 | No cloud deployment for this project |
| 0010 | Redis for online state; in-process model inference |
| 0011 | k6 open-model load testing (vs Locust closed-loop) |
