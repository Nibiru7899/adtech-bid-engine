# AGENTS.md — 02-adtech-bid-engine

## 0. Start here (read first in every new chat)

This folder is **self-contained**. A new chat needs nothing outside it.

**How to run a session.** Open a chat with this folder as the working directory and say:
> "Read `AGENTS.md` fully and `docs/PROGRESS.md`. Then read only the `CONTEXT.md` sections listed for Session N. Do **Session N only**, finish its exit checklist, and update `docs/PROGRESS.md`."

**Sessions:** **3 sessions.** Session 1: Data truth and evaluation harness. Session 2: Model, calibration and money. Session 3: Serve it, explain it, show it. One session = one chat, finished completely: every exit-checklist box ticked, with command output shown. If a session can't finish, write exactly where it stopped in `docs/PROGRESS.md` instead of leaving half-done work unexplained.

**Machine:** Windows 11 · i7-13650HX (14C/20T) · 24 GB RAM · RTX 4060 Laptop **8 GB VRAM** (Windows reports 4 GB; `nvidia-smi` shows 8 GB) · D: ~290 GB free (all data goes on D:) · Python 3.12 · Docker Desktop (WSL2) · Git · AWS CLI v2 · Ollama (`qwen2.5-coder:7b`)

One-time machine setup. Skip any line that's already done; each is safe to re-run:
- `winget install --id=astral-sh.uv -e` installs `uv` (Python and dependency manager).
- `winget install --id=ezwinports.make -e` installs `make`, so every repo uses the same `make` targets.
- `C:\Users\<you>\.wslconfig` caps Docker/WSL2 at `memory=10GB` and `processors=8`, so Docker can't starve the laptop.

**Cost:** **₹0.** Everything runs locally in Docker. No cloud and no paid APIs.

**Paid-service traps (never use without asking):** Dagster+/MLflow hosted (Databricks), Grafana Cloud k6, Evidently Cloud, Redis Cloud, any cloud VM. Use only the free, open-source, self-hosted versions listed in CONTEXT.md.

**Keep it simple.** Every task is marked **Core** or **Optional**. Do Optional items only after all Core exit checks pass. If a Core item turns out much harder than planned, choose the simpler option and record why (ADR + PROGRESS).

**Explainability.** Each session ends by updating:
- the README section **"How it works, in plain English"**, so a non-expert can follow it;
- the "Explain it in 5 sentences" box in `docs/PROGRESS.md`;
- the "what broke" log.

Every metric in the README is defined in one plain sentence.

**UI/UX rules for this project.** Whenever a session builds or changes a screen:
1. Invoke the **`impeccable`** skill *before* writing UI code. Use it for the design direction and again for a polish/audit pass when the screen works.
2. Invoke **`dataviz`** before making any chart.
3. Invoke **`design:ux-copy`** for labels, button text, empty states and error messages.
4. Invoke **`design:accessibility-review`** before the session's exit checklist.

House rules:
- One primary action per screen.
- Every data view has loading, empty and error states.
- Every metric has a plain-language tooltip ("Calibration error: how far predicted % is from what really happened").
- Numbers are formatted (thousands separators, units, ₹/$/IDR).
- Use a colour-blind-safe palette.
- Nothing on screen needs the README to be understood.

**End of every session:**
1. Run `make test`.
2. Update `docs/PROGRESS.md`.
3. Ask the human before committing, then commit with Conventional Commits.
4. Write the exact first step of the next session in PROGRESS.

---

## 1. Mission
Predict **calibrated** P(attributed conversion | impression) on the Criteo attribution dataset, turn it into a bid
(`CPO · p`), prove its value with leakage-free, delay-aware, utility-based evaluation, and serve it at low latency with
offline/online feature parity. **`CONTEXT.md` is the source of truth for design decisions.** If code and CONTEXT disagree, stop and ask.

## 2. Commands (all planned; they don't exist until Session 1 creates them)
| Command | What it does | Typical runtime |
|---|---|---|
| `make setup` | `uv sync`, pre-commit install | 1–2 min |
| `make data` | download TSV, verify sha256, convert to `data/processed/events.parquet` | ~5 min (verify) |
| `make audit` | run the data audit → `docs/data_audit.md` | ~1 min |
| `make features` | build the as-of feature table (Parquet cache) | minutes (verify) |
| `make train` | baselines + LightGBM + calibrators, logged to MLflow | minutes (verify) |
| `make eval` | metrics, plots, bidding replay + EU on the committed config → `reports/` | minutes |
| `make test` | ruff + mypy + pytest (fixture only, <60 s) | <1 min |
| `make serve` | `docker compose up` (api, redis, mlflow) | 1 min |
| `make parity` | replay fixture events through the online path vs offline features | <1 min |
| `make loadtest` | k6 constant-arrival-rate steps → `reports/latency.md` | 5–15 min |
| `make drift` | Evidently drift + delayed-calibration report | 1–2 min |

## 3. Repo map
| Path | Purpose | Allowed | Not allowed |
|---|---|---|---|
| `data/raw/` | downloaded TSV | the download script writes here | committing it; manual edits |
| `data/processed/` | Parquet, feature cache, `MANIFEST.json` | pipeline outputs | committing (only MANIFEST is tracked, optional) |
| `src/features/` | the **single** feature library (offline + online) | pure functions, state updaters | I/O, model code, reading labels at time t that weren't matured |
| `src/training/` | splits, baselines, LightGBM, calibrators, deep challengers | training + MLflow logging | reading the test split for tuning |
| `src/serving/` | FastAPI app, Redis client, bid policy | request/response, clipping | duplicating feature logic (import from `src/features`) |
| `src/monitoring/` | Evidently jobs, latency report builder | batch reports | online alerting infra |
| `configs/` | YAML: splits, W, model params, bid policy | versioned configs | secrets |
| `notebooks/` | EDA only, outputs stripped | exploration | logic other code depends on |
| `tests/` | unit, property (no-lookahead), parity, API contract tests; `tests/fixtures/` ≤ 50k rows | small committed fixtures | full data |
| `benchmarks/` | k6 scripts | load scripts | results (go to `reports/`) |
| `docs/` | data audit, ADRs (`docs/decisions/`), what-broke log | markdown, images | generated code |

## 4. Hard invariants (NEVER)
- **NEVER** use `click`, `click_pos`, `click_nb`, `conversion`, `conversion_timestamp`, `conversion_id`, `attribution`,
  `cost` or `cpo` as model **features**. They are all post-impression or label-coupled (CONTEXT §2).
- **NEVER** use a random split or shuffled CV. Splits are by time only, per `configs/split.yaml`.
- **NEVER** compute target statistics using labels not matured at time t (`t_row + W ≤ t` or `conversion_timestamp < t`).
- **NEVER** tune, select or calibrate on the test window. Test is touched only by `make eval`.
- **NEVER** feed the raw `uid` to a model. Use only derived history features (it causes memorization and cold-start failure).
- **NEVER** reimplement a feature in `src/serving`. Import it from `src/features` (training/serving skew).
- **NEVER** return an unclipped bid. `[floor, cap]` is mandatory (a calibration bug must not become unbounded spend).
- **NEVER** report a metric without seeds/CI and run lineage (git SHA, data SHA, config hash).
- **NEVER** load the full TSV into Pandas. Use DuckDB/Polars lazy scans (memory).
- **NEVER** commit data, model binaries, `mlruns/` or `.env`.

## 5. Conventions
- Python 3.12, **uv** (`uv add`, commit `uv.lock`). Layout: `src/` package `bidengine`.
- `ruff` (lint + format, line length 100), `mypy --strict` on `src/`, `pytest` with `-x -q`. Hypothesis for property tests.
- Pydantic v2 models for `BidRequest`, `BidResponse`, configs (`pydantic-settings` for env).
- Logging: `structlog` JSON; never `print` in `src/`.
- Naming: features `f_<group>_<name>` (e.g. `f_user_n_imps`), labels `y_attr_w`, `y_conv_w`; days are integers `day = ts // 86400`.
- Configs are YAML and loaded into Pydantic. Every run logs the config hash.
- Commits: Conventional Commits (`feat:`, `fix:`, `exp:` for experiments, `docs:`). One logical change per commit.
- Determinism: set seeds for numpy/lightgbm/torch. `num_threads` comes from the config (default 16).

## 6. Session plan (each session = one chat, finished fully)

### Session 1: Data truth and evaluation harness
**Read:** CONTEXT §1, §2, §5 (R1, R2, R4, R8, R9), §6.1–6.4.
**Core**
- [ ] Scaffold: uv project `src/bidengine`, Makefile, pre-commit, CI, `docs/PROGRESS.md`, a 2k-row synthetic fixture with the real schema.
- [ ] `make data`: download, sha256, `events.parquet` sorted by time with a `day` column.
- [ ] `make audit` → `docs/data_audit.md`. Answer every CONTEXT §2 quirk: rate per day, conversion-delay CDF, `cpo`/`cost` null patterns vs `attribution`, cardinalities, `conversion_id` fan-out.
- [ ] Choose label window **W** from the delay CDF. Splits are anchored backward from the last mature day (CONTEXT §6.1) → `configs/split.yaml` + ADR-0002.
- [ ] `metrics.py`: LogLoss, NE/RIG, PR-AUC, ROC-AUC, ECE (equal-mass), Σp/Σy, bootstrap CI. Each one is unit-tested on a hand-computed toy example.
- [ ] Baselines: global rate, as-of campaign rate, hashed-feature logistic regression → `reports/baselines.md`.
- [ ] Replace the 2k synthetic fixture with a real 50k-row contiguous slice.

**Exit checklist**
- [ ] `make audit` leaves no TODO; every "(verify)" in CONTEXT §2 is replaced with a measured number.
- [ ] `pytest tests/test_metrics.py` passes: the global-rate model gives NE = 1 ± 1e-6, and a perfectly calibrated synthetic model gives ECE < 0.002.
- [ ] The baseline table has CIs; train/cal/test sizes and positive counts are in PROGRESS.

### Session 2: Model, calibration and money
**Read:** CONTEXT §3, §4 (offline part), §5 (R3, R5–R7, R12), §6.2–6.5, §7 (E1–E3, E8).
**Core**
- [ ] Feature library `src/features`: user counters, as-of campaign rate (matured labels only, smoothed), rare-bucketed categoricals, time offsets. A property test checks that changing the future never changes past features.
- [ ] LightGBM (5 seeds, early stopping on cal), logged to MLflow.
- [ ] Calibration bake-off: none / Platt / isotonic (beta/temperature optional) → choose by NE + ECE (E3).
- [ ] E1: `attribution` label vs `conversion` label. E2: oracle vs production-realistic training.
- [ ] Bidding: hard replay (with budget cap) + Expected Utility with a sensitivity sweep, plus a toy 5-row test with hand-computed profit.
- [ ] **Explainability:** SHAP on LightGBM. Global importance plot, plus per-impression "top 3 reasons". Saved for Session 3's UI.
- [ ] Champion registered as the MLflow alias `champion`. Reports: `metrics.md`, `bidding.md`, `reliability.png`.

**Optional:** DCN-V2 on GPU (E4), ESMM (E5), freshness (E6), bid shading (E7), feature ablation (E8). Each is time-boxed.

**Exit checklist**
- [ ] `make eval` regenerates all reports from the committed config; the test split was touched only there.
- [ ] Champion vs baselines table with CIs; the calibration choice is justified in ADR-0007.
- [ ] PROGRESS has the plain-English result ("calibrated model earns X more expected utility than …").

### Session 3: Serve it, explain it, show it
**Read:** CONTEXT §4 (online part), §5 (R10, R11), §8, §10, §11.
**Core**
- [ ] FastAPI `/bid`, `/health`, `/model`, `/metrics`; Redis user state; bids clipped to [floor, cap]; a fallback when Redis is down. Docker Compose.
- [ ] Parity test (`make parity`): replaying fixture events through the online path gives features identical to offline.
- [ ] k6 constant-arrival-rate load test → `reports/latency.md` (p50/p95/p99, error rate, hardware).
- [ ] Evidently drift report plus a delayed-calibration check.
- [ ] **Bid Explorer UI (Streamlit).** Follow the §0 UI rules: `impeccable` first, `dataviz`, `ux-copy`, accessibility review.
  - (1) Pick or edit an impression → see p, bid and the top 3 SHAP reasons, in plain words.
  - (2) A calibration view ("when we say 1%, it happens 1%").
  - (3) A money view (EU/profit vs baselines).
  - (4) A live latency panel.
- [ ] README results generated from `reports/`, plain-English section, ADRs 0001–0011, "what broke".

**Optional:** shadow-scoring a challenger; Prometheus + Grafana dashboard.

**Exit checklist**
- [ ] `make parity` and `pytest tests/test_api.py` pass (contract, 422, clipping, Redis-down).
- [ ] Latency table exists with stated RPS; the UI passes the accessibility review.
- [ ] Fresh clone → `make setup test` is green; README "Done when" all ticked.

## 7. Token & compute economy (for AI agents)
- **Never** `cat`/Read the raw TSV, the Parquet or the feature tables. Inspect with DuckDB:
  `DESCRIBE`, `SUMMARIZE`, `SELECT … LIMIT 20`, `USING SAMPLE 0.1%`.
- Develop against `tests/fixtures/` first. Run on the full data only once code passes on the fixture.
- Read CONTEXT.md **by section** (grep for the heading) instead of the whole file each time.
- Run full-data jobs (`make features/train/eval/loadtest`) **in the background** and wait for completion; don't poll in a loop.
- Cap resources: LightGBM `num_threads ≤ 16`, DuckDB `memory_limit='8GB'`, torch batch sized to fit in 8 GB VRAM.
- Print summaries (shapes, metric tables), not arrays or DataFrames. Truncate logs with `tail`.
- Cache expensive steps (Parquet + `MANIFEST.json` hash checks) so reruns skip finished work.

## 8. Verification protocol
- A task is done only when its **Verify** command has run in this session and the evidence (exit code, file, table) has been seen.
- Report failures verbatim. Never say "should work".
- Metric claims must cite the MLflow run ID and the report file.
- If a number beats the paper or looks too good (e.g. NE < 0.7, which would be suspicious (verify the typical range)), run the leakage checklist first:
  feature list vs §4 NEVER, the no-lookahead test, split boundaries, and the TE maturity rule.

## 9. Stop and ask the human when
- Dataset semantics contradict CONTEXT §2 (e.g. the `attribution` or `cpo` meaning differs).
- The chosen W leaves fewer than ~3 test days, or fewer than ~2k positives in cal/test.
- A design change would touch an ADR'd decision, or the README architecture.
- A new dependency is heavy (>200 MB) or needs a GPU driver/CUDA change.
- Any action costs money, needs an account/token, or publishes something.

## 10. Subagents / harness guidance
- **Parallelizable (read-only or disjoint files):** the data audit queries; literature/formula checks (e.g. Chapelle EU
  formula); writing ADRs; k6 script authoring; Evidently report config.
- **Single writer (one agent at a time):** `src/features/` (the parity-critical core), `configs/split.yaml`,
  `src/training/` during an experiment, the README results tables.
- Experiments E4–E7 can run as independent branches, each writing only `src/training/<exp>/` and `reports/<exp>/`.
- Give subagents the CONTEXT section they need plus the relevant AGENTS invariants, not the whole repo.
- The supervisor re-runs each subagent's Verify command before accepting the work.
