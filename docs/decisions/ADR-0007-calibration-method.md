# ADR-0007: Calibration method chosen by the bake-off

**Status:** accepted for the champion (calibrator = none); revisit with a later cal window.

**Context.** The bid is linear in p, so calibration changes spend directly. Candidates: none, temperature, Platt, isotonic. The rule (train.choose_calibrator) fits each on one cal day and scores on the other, swaps, averages NE and ECE, and prefers the simpler method unless another wins by more than 1e-4 NE.

**Decision.** On cal days 25-26 the seed-0 LightGBM was already well calibrated: mean NE none 0.735118, temperature 0.735110, Platt 0.735186, isotonic 0.735571; mean ECE none 0.001375 (lowest), temperature 0.001447, Platt 0.001567, isotonic 0.001601. Chosen: **none** (no post-hoc calibrator), on both NE and ECE. Source: models/champion/meta.json.

**Consequences.** On the later test days (27-30) E3 (reports/experiments.md) shows the model drifts slightly over-confident: sum(p)/sum(y) = 1.034 with ECE 0.00149 for none, versus 0.998 and ECE 0.00105 for Platt, 0.998 and 0.00055 for isotonic. Test was NOT used to choose; it is reported as a finding. The |C-1| < 0.05 target holds either way. Next step: choose the calibrator on the latest cal days (or refit periodically), since the cal window sits 1-4 days before test and the base rate drifts. Isotonic is viable here (about 39k positives in cal) but is a step function; Platt is the simpler parametric alternative.
