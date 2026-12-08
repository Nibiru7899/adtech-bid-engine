# ADR-0003: Primary label is attribution

**Status:** accepted.

**Context.** The platform is paid CPO only for attributed conversions; 806,196 rows have conversion=1 but 442,424 have attribution=1 (audit).

**Decision.** Train the production model on y_attr_w = attribution; train a conversion-label model only as experiment E1.

**Consequences.** The label matches the money. attribution is constant across all rows of one conversion_id (audit section 5), so it is a per-conversion credit, not a per-row flag.
