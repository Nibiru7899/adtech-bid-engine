# ADR-0004: `cpo` and `cost` handling

**Status:** accepted. **Evidence:** `docs/data_audit.md` §6a/6b.

**Context.** `cpo` is populated (>0) on **all** 16.47M rows, with no nulls or zeros, so `cpo > 0` does
not leak the label (CONTEXT §2 trap does not occur). But it takes many distinct values within a
campaign (671 of 675 campaigns have more than one), and the dataset page says `cost` and `cpo` are
transformed, not real prices. Σcost / Σ(cpo·attribution) = 0.109.

**Decision.** `cpo` and `cost` are never model features. The bid value uses a per-campaign CPO derived
as-of from past attributed rows only (to be implemented in Session 2). Profit is reported **relative**
to baseline policies, never as absolute money.

**Consequences.** Replay profit is a unit-less comparison. Whether `cpo` is known at bid time is
unresolved, so the as-of campaign constant is the conservative choice.
