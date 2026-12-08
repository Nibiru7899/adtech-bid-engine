# ADR-0002: Label window W=30d and backward-anchored splits

**Status:** accepted (human chose this option, 2026-11-20). **Evidence:** `docs/data_audit.md`.

**Context.** The dataset defines `conversion` as "within 30 days". The daily attributed rate is flat
(2.5–2.9%) through day 30, and `max(conversion_timestamp)` is ~60.9 days, about `t_max + 30d`. So every
impression has its full window observed: there is **no right-censoring** (CONTEXT §5 R1 does not bite).
The delay CDF is long: 62.6% of conversions within 7d, 79.3% within 14d, q95 = 25.1d. A 95%-quantile
maturity gap would leave no train days for a production-realistic split.

**Decision.** Label `y_attr_w = attribution`, W = 30d. Oracle splits (`configs/split.yaml`): train days
0–23, cal 24–26, test 27–30. Production-realistic regime (E2, finalised in Session 2): train days 0–16
with labels visible only as of day 24 (`conversion_timestamp < 24·86400`), same cal/test.

**Consequences.** Test has ~53k positives and cal ~39k (≫ the 2k minimum). The "cost of delayed
feedback" is measured by showing the model only the labels known at deployment time rather than a
30-day gap. Rejected: W=7d (drops 37% of positives, differs from the paper's target) and W=14d (train
too short for a gap).
