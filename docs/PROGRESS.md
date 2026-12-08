# PROGRESS — 02-adtech-bid-engine

The handoff file between chats. Read it first in every session, and update it at the end of every session.

| Session | Status | Date | Notes |
|---|---|---|---|
| 1 | done (data, audit, W, splits, metrics, baselines) | 2026-11-21 | see run-through results |
| 2 | done (features, LightGBM, calibration, E1-E3, bidding, SHAP) | 2026-11-21 | needs human review before commit |
| 3 | mostly done (API, Redis, parity, k6, drift, UI) | 2026-11-21 | UI a11y/ux-copy reviews pending |

## Session 1 checklist
- [x] Scaffold: uv project `src/bidengine`, Makefile, pre-commit config, CI, 2k-row synthetic fixture (`tests/fixtures/synthetic_events.csv`). `make test` green (ruff, mypy strict, 9 pytest tests).
- [x] `metrics.py` + `tests/test_metrics.py` (hand-computed toys; NE=1±1e-6 for global rate; ECE<0.002 on calibrated synthetic).
- [x] `bidengine.data.to_parquet` and `bidengine.data.audit` written and tested on the fixture only (not run on real data).
- [x] Data downloaded (sha256 verified), `events.parquet` built (16,468,027 rows), `docs/data_audit.md` generated.
- [ ] Replace every "(verify)" in CONTEXT §2 with the measured numbers above (CONTEXT is stale: rates, 31 days, attribution semantics).
- [ ] **Choose W — waiting on human** (the 95% delay quantile is 25 d, so a 25–30 d gap leaves no room for a production-realistic split; see AGENTS §9). Then `configs/split.yaml`; ADR-0002, ADR-0004.
- [ ] Baselines (global rate, as-of campaign rate, hashed LR) → `reports/baselines.md` with CIs.
- [ ] Swap fixture for a real 50k-row slice.
- [x] `bidengine.data.download` fetches from Hugging Face with a sha256 + size check.

## Run-through results (2026-11-21, everything below was actually run)
Sources: `reports/baselines.md`, `metrics.md`, `experiments.md`, `bidding.md`, `drift.md`, `latency.md`; models in `models/` (gitignored); data sha256 `94ac7a46...`. Git SHA is "uncommitted" because nothing is committed yet.
- **Splits (oracle, W=30d):** train days 0-23 (13.0M rows, 350,652 positives), cal 24-26 (1,524,872 rows, 38,748 positives), test 27-30 (1,940,140 rows, 53,024 positives).
- **Baselines on test (NE, lower is better):** global rate 1.010, as-of campaign rate 0.897 (train-period rate in S1), hashed LR 0.802.
- **Champion LightGBM on test:** NE 0.790 [0.785, 0.795], PR-AUC 0.211, ROC-AUC 0.856, ECE 0.0015, sum(p)/sum(y) 1.034; seed spread +/-0.0002 (5 seeds). Beats LR (0.802) and the campaign-rate feature baseline (0.919). NE >= 0.7 so no leakage alarm, but NE worsens day by day (0.766, 0.788, 0.807, 0.801 on days 27-30): staleness/drift, a reason to test freshness (E6).
- **E1 (attribution vs conversion label):** champion is better, delta NE 0.076 [0.075, 0.077]; delta EU +20.6 [19.5, 21.7] (reproduces the Diemert et al. claim on our split).
- **E2 (production-realistic vs oracle):** the cost of delayed feedback is delta NE 0.015 [0.014, 0.016] and delta EU +14.2 [13.2, 15.8].
- **E3 (calibrators on test):** none ECE 0.00149, Platt 0.00105, isotonic 0.00055; the cal-day rule chose none (ADR-0007); a later cal window may do better.
- **Bidding (units: cpo scaled by kappa=0.1092 so bidding the logged cost breaks even):** champion s=1.0 profit 192.3 at ROI 1.20 on 1.35M wins vs logged-cost bidding -0.08; flat bid 128.3. EU (sigma 0.25-1.5): champion 193-217, flat 129-154, logged cost 52-177. Uncalibrated == champion because the chosen calibrator is "none". Replay is subset selection, not uplift.
- **Serving (Docker, 4 workers, Redis; k6 on the same laptop, so CPU is shared):** 100 / 200 / 400 RPS for 5 min each, 0% errors: p99 4.32 / 4.03 / 11.57 ms, p99.9 5.14 / 8.41 / 99.62 ms. Tail grows at 400 RPS. Redis-down: answers 200 with fallback=true, worst case ~100 ms once, then instant (circuit breaker 5 s).
- **Drift:** prediction PSI 0.004, no feature above 0.06 except `f_time_dow` (0.86, a false alarm: cal and test cover different weekdays). Delayed calibration sum(p)/sum(y): 1.058, 1.034, 1.016, 1.027 on days 27-30.
- **UI:** renders headless with no exceptions against the real reports (4 tabs). NOT yet viewed in a real browser; ux-copy and accessibility-review passes are still owed.

## Optional experiments and extras (2026-11-21, run; see reports/experiments_optional.md)
- **E6 freshness (oracle labels):** retraining daily does NOT fix the day-by-day NE rise (delta fresh-frozen +0.0017, +0.0020, +0.0003, -0.0027 on days 27-30). So the rise looks like harder days / data drift, not model staleness.
- **E7 shading (first-price what-if):** profit falls as shade rises; best on the grid is s=0.3 (profit 52.3), the LOWEST grid point, so the optimum may be lower still. Extend the grid before quoting it.
- **E8 ablation (cal day 26, single seed):** categoricals carry the model (+0.055 NE when dropped); user history +0.002; campaign rate, campaign id, time offsets, time-since-click are within about +/-0.001 (noise level for one seed). Candidates to prune for latency.
- **E4/E5 deep challengers:** code written (`src/bidengine/training/deep.py`, DCN-V2 and ESMM, GPU fp16), `make deep`. NOT run: needs `uv sync --extra deep` (torch, >200 MB, ask first per AGENTS §9).
- **Shadow scoring:** `SHADOW_MODEL_DIR` env scores a challenger off the hot path; never changes the bid; counters on /metrics; tested. **CORS:** `CORS_ORIGINS` env for the browser UI; tested.
- **Streamlit UI:** ux-copy + accessibility passes applied (focus outlines, contrast, chart tables, honest single calibration line, real cap in what-if). Headless render clean. Not checked: real screen reader, dark mode, 200% zoom.
- **React Bid Explorer (`web/`):** IN PROGRESS. `npm run build` FAILED (rolldown/vite error) at 23:3x on 2026-11-21 while the design subagent was still editing. Next chat: `cd web && npm run build`, fix the error, then `npm run preview`.
- **Not done:** Prometheus + Grafana dashboard; tests still use the synthetic fixture (real 50k slice exists at tests/fixtures/real_slice.csv); /metrics per worker.
- **Tests:** `make test` -> ruff clean, mypy strict clean (35 files), 41 passed.

## What is left
- Commit (human decision), real 50k fixture is created (`tests/fixtures/real_slice.csv`) but the parity/tests still use the synthetic fixture; swap if wanted.
- ADR-0006 and ADR-0008 text: fill in remaining numbers (EU formula still unverified against Chapelle 2015). Update CONTEXT "(verify)" items to the measured facts below.
- Optional (not done): DCN-V2 (E4), ESMM (E5), freshness (E6), bid shading (E7), ablation (E8), Evidently HTML, Grafana.
- Re-run `make loadtest` with a pinned hardware note; `/metrics` counters are per worker (4 workers), not aggregated.

## Measured facts (replace CONTEXT "(verify)" items here first)
Source: `docs/data_audit.md` (run 2026-11-20 on `events.parquet`; file sha256 `94ac7a46…1a98`, from Hugging Face `criteo/criteo-attribution-dataset` because the go.criteo.net link was dead).
- Rows 16,468,027; campaigns 675; users 6,142,256; days 0–30 (**31 days**, t_max 2,671,199 s).
- Positives: `conversion`=1 on 806,196 rows (**4.90%**), `attribution`=1 on 442,424 rows (**2.69%**). CONTEXT's "0.27%" and "45K conversions" are wrong by ~10x / ~18x (the 45K is not the row count).
- Daily attributed rate is flat (2.5–2.9%) to the last day: **no right-censoring**. `max(conversion_timestamp)` = 5,262,888 s (~60.9 d) ≈ t_max + 30 d, so every impression has its full 30-day window observed.
- Delay CDF (converted rows): ≤1h 23.1%, ≤1d 34.4%, ≤7d 62.6%, ≤14d 79.3%, ≤30d 100% (the label is defined as "within 30 days"). q80 14.3 d, q90 21.0 d, q95 25.1 d.
- `attribution` is per conversion: for every conversion_id, either all its rows have `attribution`=1 or none do (CONTEXT assumed exactly one). Rows per conversion_id: 1 row for ~295K conversions, up to 8+ rows.
- `cpo` is populated (>0) on **all** rows, no nulls/zeros, so "cpo>0" does not leak the label. Still to check: is it constant per campaign? Σcost / Σ(cpo·attribution) = 0.109.
- `cost`: no zeros/nulls, min 1e-5, median 7.6e-5, p99 3.5e-3, max 0.058 (transformed, not real money).
- uid cold start: 51.7% of users are seen once (19.3% of rows). `time_since_last_click` = -1 on 8,770,820 rows (53%). `cat*` have no nulls or -1; cat7 has 57,196 distinct values, cat3 1,829, the rest ≤ 70.

## Explain it in 5 sentences (update each session)
1. We predict the chance that an ad view leads to a purchase credited to us, and bid that chance times the payout.
2. On held-out days the model beats simple guesses (NE 0.79 vs 1.01 for guessing the average) and its percentages are close to what really happened (predicted/actual purchases 1.03).
3. Training on the credited-purchase label earns more than training on any purchase, and learning only from purchases visible at deployment time costs a measurable amount.
4. A replay of past auctions says bidding this way would have earned a positive return where bidding the logged price breaks even, but that replay can only drop auctions and is not a forecast.
5. The same model runs in a small web service that answers in about 4 ms at 99% of requests up to 200 per second, falls back safely if Redis dies, and can be explored in a demo screen.

## What broke / decisions taken
- go.criteo.net download link was dead; used Criteo's own Hugging Face repo (sha256 verified).
- CONTEXT facts were wrong: positive rate is 2.69% (attribution) not 0.27%; 31 days; no censoring; attribution is per conversion. W=30d chosen by the human (ADR-0002).
- Campaign as-of stats never matured with a 30-day window (feature was a constant for 30 of 31 days). Fixed: stats use "attributed within 7 days", counted after 7 days.
- LightGBM segfaulted on raw hashed category ids (up to 32M). Fixed: dense vocabulary codes fitted on train only.
- Prod-variant early stopping used unlabelled cal days (degenerate). Fixed: early stop on the last train day.
- First bidding report was degenerate (all bids at the cap) because cost and cpo are on different scales. Fixed: cpo scaled by kappa so bidding the logged cost breaks even.
- A first load test showed 100% errors (host.docker.internal:8000 reached a different local process); invalid numbers discarded. Load test now runs inside the compose network.
- Redis-down fallback stalled ~4 s per request (DNS). Fixed with a 100 ms deadline plus a 5 s circuit breaker; load test re-run after the change.
- A script wrote evaluate.py without utf-8 and truncated it; rewritten from scratch. Always pass encoding="utf-8" when writing files from Python on this machine.
- Ruff E501 ignored for report/SQL-heavy files only.
- Calibrator rule chose "none" on cal days; test later favours Platt/isotonic (reported, not used for selection).

## Money spent
- AWS: $0.00 · Other: $0.00
