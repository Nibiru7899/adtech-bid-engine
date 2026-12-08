# ADR-0006: LightGBM champion, deep models as optional challengers

**Status:** accepted (confirmed by the Session 2 results below).

**Context.** About 13 base features, mostly categorical, CPU inference must be sub-millisecond.

**Decision.** LightGBM with native categoricals (dense vocabulary codes fitted on train only), 5 seeds, early stopping on one
cal day (`es_day`; the production-realistic E2 variant early-stops on the last train day instead). Seed 0 is served; the other seeds measure variance. The calibrator chosen on the cal days is "none" (ADR-0007).

**Evidence** (test days 27–30, 1,940,140 impressions, 53,024 attributed conversions; source `reports/metrics.md`,
data sha256 `94ac7a465564`, config `eb35b84d4c17`, git `uncommitted`):

| model | NE [95% CI] | PR-AUC | ROC-AUC | ECE | Σp/Σy |
|---|---|---|---|---|---|
| global rate | 1.01408 [1.00741, 1.02032] | 0.02733 | 0.50000 | 0.00126 | 0.982 |
| campaign rate (as-of) | 0.91889 [0.91207, 0.92499] | 0.09865 | 0.76733 | 0.00837 | 0.694 |
| hashed LR (`reports/baselines.md`) | 0.80151 [0.79671, 0.80678] | 0.19208 | 0.84767 | 0.00108 | 0.965 |
| **LightGBM champion** | **0.79011 [0.78524, 0.79531]** | 0.21089 | 0.85598 | 0.00149 | 1.034 |

- Seed variation (5 seeds): NE 0.78995 ± 0.00024 (sd).
- NE ≥ 0.7, so no leakage alarm (AGENTS §8), but NE worsens across test days: 0.7663, 0.7878, 0.8073, 0.8006 (days 27–30).
- The hashed-LR NE uses the baselines report's base rate (0.02697), the other rows use 0.02685, so the LR row is close but not
  exactly comparable.
- Labels: E1 shows training on `attribution` beats training on `conversion` by ΔNE 0.076 [0.075, 0.077]; E2 shows the cost of
  production-realistic (delayed) training is ΔNE 0.015 [0.014, 0.016] (`reports/experiments.md`).

**Consequences.** Cheap, strong, easy to explain with TreeSHAP (pred_contrib). The margin over hashed LR is small (about 0.011 NE),
so the main win is calibration-ready probabilities plus explanations, not raw ranking. DCN-V2/ESMM (E4/E5) stay optional and were
not run. Rejected: XGBoost (no edge), CatBoost (slower, optional).
