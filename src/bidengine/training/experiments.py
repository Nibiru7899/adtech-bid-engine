"""Optional experiments E6 (freshness), E7 (bid shading), E8 (feature ablation) -> reports/.

Run by `make experiments` (part of the eval stage). E8 is scored on a CAL day (it informs design,
so it must not look at test). E6 and E7 report on test only; nothing here selects the champion.
Each model uses a uniform sample of train rows to keep the whole run to a few minutes.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import structlog
from numpy.typing import NDArray

from bidengine import metrics as m
from bidengine.config import load_bid, load_model, load_split
from bidengine.features.library import FEATURE_NAMES
from bidengine.training import bidding, lgbm, tables
from bidengine.training.evaluate import _campaign_cpo, load_variant

log = structlog.get_logger()
F = NDArray[np.float64]
SAMPLE = 2_000_000
COLS = ["day", "y_attr_w", "cost", "cpo", *FEATURE_NAMES]
GROUPS = {
    "user history": ["f_user_n_imps", "f_user_first_seen", "f_user_secs_since_last"],
    "campaign as-of rate": ["f_camp_rate_asof", "f_camp_n_matured"],
    "categoricals (cat1-9)": [f"f_cat{i}" for i in range(1, 10)],
    "campaign id": ["f_campaign"],
    "time offsets": ["f_time_day_sin", "f_time_day_cos", "f_time_dow"],
    "time since last click": ["f_ctx_tslc"],
}


def _xy(lo: int, hi: int, sample: int | None = None) -> tuple[F, F]:
    df = tables.window(lo, hi, COLS, sample=sample)
    return tables.xmat(df), df["y_attr_w"].to_numpy().astype(np.float64)


def _drop(x: F, names: list[str]) -> F:
    """Blank a feature group (NaN everywhere) so the schema stays fixed but the model can't use it."""
    out = x.copy()
    for n in names:
        out[:, FEATURE_NAMES.index(n)] = np.nan
    return out


def e8_ablation() -> list[str]:
    cfg, s = load_model(), load_split().oracle
    x_tr, y_tr = _xy(*s.train, sample=SAMPLE)
    x_es, y_es = _xy(cfg.es_day, cfg.es_day)
    x_ev, y_ev = _xy(cfg.calib_days[1], cfg.calib_days[1])
    base = float(y_tr.mean())
    full = m.normalized_entropy(
        y_ev, lgbm.predict(lgbm.fit_booster(x_tr, y_tr, x_es, y_es, cfg, 0), x_ev), base
    )
    lines = [
        "## E8: feature ablation (scored on cal day "
        f"{cfg.calib_days[1]}, {len(y_ev):,} rows; train sample {len(y_tr):,} rows)",
        "",
        f"Full model NE = {full:.5f}. ΔNE = NE without the group − full (bigger = the group matters more).",
        "",
        "| dropped group | NE | ΔNE |",
        "|---|---|---|",
    ]
    for g, names in GROUPS.items():
        b = lgbm.fit_booster(_drop(x_tr, names), y_tr, _drop(x_es, names), y_es, cfg, 0)
        ne = m.normalized_entropy(y_ev, lgbm.predict(b, _drop(x_ev, names)), base)
        lines.append(f"| {g} | {ne:.5f} | {ne - full:+.5f} |")
        log.info("e8", group=g, ne=ne)
    return lines


def e6_freshness() -> list[str]:
    """Frozen champion vs a model retrained each test day on the 24 days before it.

    ORACLE freshness: the retrained model sees labels up to the day before, which in production
    would not have matured yet. It bounds how much staleness costs, not what is achievable."""
    cfg, s = load_model(), load_split().oracle
    boosters, cal, meta = load_variant("champion")
    base = float(meta["train_base_rate"])
    lines = [
        "## E6: freshness (frozen champion vs retrained daily, ORACLE labels)",
        "",
        "| test day | frozen NE | fresh NE | Δ (fresh − frozen) |",
        "|---|---|---|---|",
    ]
    for d in range(s.test[0], s.test[1] + 1):
        x_te, y_te = _xy(d, d)
        frozen = m.normalized_entropy(y_te, cal.predict(lgbm.predict(boosters[0], x_te)), base)
        x_tr, y_tr = _xy(d - 25, d - 2, sample=SAMPLE)
        x_es, y_es = _xy(d - 1, d - 1)
        fresh_b = lgbm.fit_booster(x_tr, y_tr, x_es, y_es, cfg, 0)
        fresh = m.normalized_entropy(y_te, lgbm.predict(fresh_b, x_te), base)
        lines.append(f"| {d} | {frozen:.5f} | {fresh:.5f} | {fresh - frozen:+.5f} |")
        log.info("e6", day=d, frozen=frozen, fresh=fresh)
    return lines


def first_price_replay(bid: F, y: F, cost: F, value: F) -> tuple[int, float]:
    """First-price assumption: you win when bid >= logged cost and you PAY YOUR BID."""
    win = bid >= cost
    return int(win.sum()), float((value[win] * y[win] - bid[win]).sum())


def e7_shading() -> list[str]:
    s, bcfg = load_split().oracle, load_bid()
    boosters, cal, _ = load_variant("champion")
    test = tables.window(*s.test, COLS)
    tr = tables.window(*s.train, ["f_campaign", "cpo", "cost", "y_attr_w"], sample=SAMPLE).rename(
        {"f_campaign": "campaign"}
    )
    tc, tcpo, ty = (tr[c].to_numpy().astype(np.float64) for c in ("cost", "cpo", "y_attr_w"))
    kappa = float(tc.sum() / (tcpo * ty).sum())
    p = cal.predict(lgbm.predict(boosters[0], tables.xmat(test)))
    y = test["y_attr_w"].to_numpy().astype(np.float64)
    cost = test["cost"].to_numpy().astype(np.float64)
    cpo_bid = kappa * _campaign_cpo(tr, test["f_campaign"].to_numpy())
    value = kappa * test["cpo"].to_numpy().astype(np.float64)
    cap = bcfg.cap_mult * float(np.quantile(tc, 0.99))
    lines = [
        "## E7: bid shading under a first-price assumption (pay your bid)",
        "",
        "The data looks second-price-like (we only know the logged cost), so this is a what-if.",
        "",
        "| shade s | wins | profit |",
        "|---|---|---|",
    ]
    best: tuple[float, float] = (0.0, -np.inf)
    for shade in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
        b = bidding.bids(p, cpo_bid, shade, 0.0, cap)
        wins, profit = first_price_replay(b, y, cost, value)
        lines.append(f"| {shade:.1f} | {wins:,} | {profit:,.2f} |")
        if profit > best[1]:
            best = (shade, profit)
    lines += ["", f"Best shade on this replay: s = {best[0]:.1f} (profit {best[1]:,.2f})."]
    return lines


def main() -> None:
    out: list[str] = [
        "# Optional experiments (E6, E7, E8)",
        "",
        f"Lineage: {json.dumps(tables.lineage())}",
        "",
    ]
    for fn in (e7_shading, e8_ablation, e6_freshness):
        out += fn() + [""]
        (tables.REPORTS / "experiments_optional.md").write_text(
            "\n".join(out) + "\n", encoding="utf-8"
        )
    log.info("experiments done")


def _unused(_: Any) -> None:  # keeps mypy quiet about Any import on some versions
    return None


if __name__ == "__main__":
    main()
