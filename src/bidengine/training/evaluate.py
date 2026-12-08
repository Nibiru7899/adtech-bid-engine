"""`make eval`: the ONLY place the test window is read (CONTEXT §6.4).

Writes reports/metrics.md, bidding.md, experiments.md, reliability.png, shap_global.png,
summary.json (numbers for the UI) and ui_examples.csv. Heavy-ish: run in the background.
"""

from __future__ import annotations

import json
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import polars as pl
import structlog
from numpy.typing import NDArray

from bidengine import metrics as m
from bidengine.config import load_bid, load_model, load_split
from bidengine.features.library import FEATURE_NAMES
from bidengine.training import bidding, calibration, explain, lgbm, tables
from bidengine.training.train import CALIB_ORDER

log = structlog.get_logger()
F = NDArray[np.float64]
COLS = ["timestamp", "day", "y_attr_w", "y_conv_w", "conversion_timestamp", "cost", "cpo"]


def load_variant(name: str) -> tuple[list[Any], Any, dict[str, Any]]:
    d = tables.MODELS / name
    meta = json.loads((d / "meta.json").read_text())
    boosters = [lgb.Booster(model_file=str(d / f"lgbm_seed{s}.txt")) for s in load_model().seeds]
    return boosters, joblib.load(d / "calibrator.joblib"), meta


def _fmt(t: tuple[float, float, float], nd: int = 5) -> str:
    return f"{t[0]:.{nd}f} [{t[1]:.{nd}f}, {t[2]:.{nd}f}]"


def _day_bootstrap_sum(
    per_day_a: dict[int, float], per_day_b: dict[int, float], n_boot: int = 1000
) -> tuple[float, float, float]:
    """Paired bootstrap over test days for the difference of two additive utilities."""
    days = sorted(per_day_a)
    a = np.array([per_day_a[d] for d in days])
    b = np.array([per_day_b[d] for d in days])
    rng = np.random.default_rng(0)
    diffs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(days), len(days))
        diffs.append(float((a[i] - b[i]).sum()))
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    return float((a - b).sum()), float(lo), float(hi)


def _eu_by_day(y: F, bid: F, cost: F, cpo: F, day: F, sigma: float) -> dict[int, float]:
    out = {}
    for d in np.unique(day):
        k = day == d
        out[int(d)] = bidding.expected_utility(y[k], bid[k], cost[k], cpo[k], sigma)
    return out


def _campaign_cpo(train: pl.DataFrame, test_campaign: F) -> F:
    """Per-campaign CPO constant from the TRAIN window (ADR-0004; an as-of version is stricter)."""
    g = train.group_by("campaign").agg(pl.col("cpo").mean().alias("cpo"))
    mapping = dict(zip(g["campaign"].to_list(), g["cpo"].to_list(), strict=True))
    fallback = float(np.mean(train["cpo"].to_numpy()))
    return np.array([mapping.get(int(c), fallback) for c in test_campaign], dtype=np.float64)


def evaluate() -> None:
    split, mcfg, bcfg = load_split(), load_model(), load_bid()
    w = split.oracle
    lin = tables.lineage()
    cols = [*COLS, *FEATURE_NAMES]
    test = tables.window(*w.test, cols)
    cal = tables.window(*mcfg.calib_days, cols)
    train_meta = tables.window(
        *w.train, ["f_campaign", "cpo", "cost", "y_attr_w"], sample=2_000_000
    ).rename({"f_campaign": "campaign"})

    y = test["y_attr_w"].to_numpy().astype(np.float64)
    day = test["day"].to_numpy().astype(np.float64)
    cost = test["cost"].to_numpy().astype(np.float64)
    x = tables.xmat(test)
    camp = test["f_campaign"].to_numpy()

    champ_boosters, champ_cal, champ_meta = load_variant("champion")
    base = float(champ_meta["train_base_rate"])
    raw = lgbm.predict(champ_boosters[0], x)
    p_cal = champ_cal.predict(raw)

    models: dict[str, F] = {
        "global rate": np.full(len(y), base),
        "campaign rate (as-of)": test["f_camp_rate_asof"].to_numpy().astype(np.float64),
        "LightGBM, uncalibrated": raw,
        f"LightGBM + {champ_meta['calibrator']} (champion)": p_cal,
    }

    out: list[str] = [
        "# Metrics (test window, touched only by `make eval`)",
        "",
        f"Lineage: git `{lin['git_sha']}`, data `{lin['data_sha']}`, config `{lin['config_hash']}`. "
        f"Test days {w.test}: {len(y):,} impressions, {int(y.sum()):,} attributed conversions. "
        f"Train base rate {base:.5f}. Brackets: 95% bootstrap range over impressions.",
        "",
        "| model | LogLoss | NE | PR-AUC | ROC-AUC | ECE | Σp/Σy |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, p in models.items():
        ll = m.bootstrap_ci(m.logloss, y, p, n_boot=100)
        ne = m.bootstrap_ci(lambda a, b: m.normalized_entropy(a, b, base), y, p, n_boot=100)
        pr = m.bootstrap_ci(m.pr_auc, y, p, n_boot=100)
        ra = m.bootstrap_ci(m.roc_auc, y, p, n_boot=100) if len(set(p)) > 1 else (0.5, 0.5, 0.5)
        ec = m.bootstrap_ci(m.ece_equal_mass, y, p, n_boot=100)
        out.append(
            f"| {name} | {_fmt(ll)} | {_fmt(ne)} | {_fmt(pr)} | {_fmt(ra)} | {_fmt(ec)} "
            f"| {m.calibration_ratio(y, p):.3f} |"
        )

    seed_ne = [m.normalized_entropy(y, lgbm.predict(b, x), base) for b in champ_boosters]
    sd = float(np.std(seed_ne, ddof=1)) if len(seed_ne) > 1 else 0.0
    out += [
        "",
        f"Seed variation (uncalibrated LightGBM, {len(seed_ne)} seeds): NE mean "
        f"{np.mean(seed_ne):.5f} ± {sd:.5f} (sd).",
    ]
    cold = test["f_user_n_imps"].to_numpy() == 0
    per_day = ", ".join(
        f"day {int(d)}: {m.normalized_entropy(y[day == d], p_cal[day == d], base):.4f}"
        for d in np.unique(day)
    )
    out += [
        f"Cold users (first impression, {int(cold.sum()):,} rows): champion NE "
        f"{m.normalized_entropy(y[cold], p_cal[cold], base):.5f}; warm users NE "
        f"{m.normalized_entropy(y[~cold], p_cal[~cold], base):.5f} (not comparable: each group "
        "has a different base rate).",
        f"Champion NE per test day: {per_day}.",
        "",
        "## Calibration per campaign (top 50 by volume)",
        "| campaign | impressions | Σp/Σy |",
        "|---|---|---|",
    ]
    pc = m.per_group_calibration(y, p_cal, camp, top=50)
    out += [f"| {c} | {n:,} | {r:.3f} |" for c, n, r in pc[:10]]
    within = sum(abs(r - 1) < 0.25 for _, _, r in pc)
    out += [
        "",
        f"{within} of the top {len(pc)} campaigns have |Σp/Σy − 1| < 0.25 (first 10 shown).",
    ]
    out += [
        "",
        "Definitions: LogLoss = average surprise at what happened; NE = LogLoss / LogLoss of always "
        "predicting the train base rate (<1 beats it); PR-AUC = ranking quality for rare positives; "
        "ROC-AUC = chance a converter outranks a non-converter; ECE = average gap between predicted "
        "and real rate over 20 equal-count bins; Σp/Σy = predicted conversions / real ones. "
        "ECE brackets from resampling are biased around the point estimate; read them as rough.",
    ]
    tables.REPORTS.mkdir(exist_ok=True)
    (tables.REPORTS / "metrics.md").write_text("\n".join(out) + "\n", encoding="utf-8")

    # ---- reliability diagram (equal-mass bins, bootstrap bands) ----
    rel = _reliability(y, {"uncalibrated": raw, "calibrated (champion)": p_cal})

    # ---- bidding ----
    tc = train_meta["cost"].to_numpy().astype(np.float64)
    tcpo = train_meta["cpo"].to_numpy().astype(np.float64)
    ty = train_meta["y_attr_w"].to_numpy().astype(np.float64)
    # Units: cost and cpo are on different transformed scales. Rescale cpo by kappa so that a
    # policy bidding the logged cost breaks even on TRAIN (CONTEXT R4: report relative profit).
    kappa = float(tc.sum() / (tcpo * ty).sum())
    cpo_bid = kappa * _campaign_cpo(train_meta, camp)  # campaign constant, prices the bid
    cpo = kappa * test["cpo"].to_numpy().astype(np.float64)  # realised value of a conversion
    p99 = float(np.quantile(tc, 0.99))
    floor, cap = bcfg.floor_frac * p99, bcfg.cap_mult * p99
    flat = kappa * float(tcpo.mean()) * base
    bid_lines = [
        "# Bidding (relative comparisons on logged traffic)",
        "",
        "The log holds only auctions the logging bidder won, so replay can only DROP impressions "
        "(subset selection). Read profit as a ranking of policies, never as expected uplift. `cost` "
        "and `cpo` are transformed values, so amounts are in dataset units, not money.",
        f"Units: cpo is rescaled by κ = Σcost/Σ(cpo·y) on train = {kappa:.4f}, so bidding the "
        f"logged cost breaks even on train. Bids are clipped to [{floor:.6f}, {cap:.6f}] "
        "(cap = p99 of logged cost).",
        "",
        "| policy | wins | spend | profit | ROI |",
        "|---|---|---|---|---|",
    ]
    policies: dict[str, F] = {}
    for s in bcfg.scales:
        policies[f"champion s={s}"] = bidding.bids(p_cal, cpo_bid, s, floor, cap)
        policies[f"uncalibrated s={s}"] = bidding.bids(raw, cpo_bid, s, floor, cap)
    policies["bid the logged cost"] = cost.copy()
    policies["flat bid (avg CPO × base rate)"] = np.full(len(y), np.clip(flat, floor, cap))
    money: list[dict[str, Any]] = []
    for name, b in policies.items():
        r = bidding.hard_replay(b, y, cost, cpo)
        bid_lines.append(
            f"| {name} | {r.wins:,} | {r.spend:,.2f} | {r.profit:,.2f} | {r.roi:.3f} |"
        )
        money.append(
            {"policy": name, "wins": r.wins, "spend": r.spend, "profit": r.profit, "roi": r.roi}
        )
    total_spend = float(cost.sum())
    bid_lines += [
        "",
        "## Budget-capped replay (champion s=1.0 vs logged cost)",
        "",
        "| budget | policy | wins | profit |",
        "|---|---|---|---|",
    ]
    for frac in bcfg.budget_fracs:
        for name in ("champion s=1.0", "bid the logged cost"):
            r = bidding.hard_replay(policies[name], y, cost, cpo, budget=frac * total_spend)
            bid_lines.append(
                f"| {frac:.0%} of logged spend | {name} | {r.wins:,} | {r.profit:,.2f} |"
            )
    bid_lines += [
        "",
        "## Expected Utility (log-normal market price; sensitivity to σ)",
        "",
        "| policy | " + " | ".join(f"σ={s}" for s in bcfg.eu_sigmas) + " |",
        "|---|" + "---|" * len(bcfg.eu_sigmas),
    ]
    eu: dict[str, dict[str, float]] = {}
    for name in (
        "champion s=1.0",
        "uncalibrated s=1.0",
        "bid the logged cost",
        "flat bid (avg CPO × base rate)",
    ):
        vals = {
            str(s): bidding.expected_utility(y, policies[name], cost, cpo, s)
            for s in bcfg.eu_sigmas
        }
        eu[name] = vals
        bid_lines.append(f"| {name} | " + " | ".join(f"{v:,.2f}" for v in vals.values()) + " |")
    bid_lines += [
        "",
        "EU uses realised outcomes (cpo·y) and a smoothed win probability around the logged cost. "
        "The log-normal shape is an ASSUMPTION; verify against Chapelle (2015).",
    ]
    (tables.REPORTS / "bidding.md").write_text("\n".join(bid_lines) + "\n", encoding="utf-8")

    # ---- experiments E1 / E2 / E3 ----
    exp = ["# Experiments", ""]
    sigma_mid = bcfg.eu_sigmas[len(bcfg.eu_sigmas) // 2]
    for variant, label in (
        ("conv", "E1: trained on `conversion` (vs `attribution`)"),
        ("prod", "E2: production-realistic training (vs oracle)"),
    ):
        bs, cl, _ = load_variant(variant)
        p_v = cl.predict(lgbm.predict(bs[0], x))
        d_ne = m.paired_bootstrap_delta(
            lambda a, b: m.normalized_entropy(a, b, base), y, p_v, p_cal, day
        )
        b_v = bidding.bids(p_v, cpo_bid, 1.0, floor, cap)
        d_eu = _day_bootstrap_sum(
            _eu_by_day(y, policies["champion s=1.0"], cost, cpo, day, sigma_mid),
            _eu_by_day(y, b_v, cost, cpo, day, sigma_mid),
        )
        exp += [
            f"## {label}",
            "",
            f"ΔNE (variant − champion) = {_fmt(d_ne, 6)} (paired bootstrap over test days; "
            "positive = champion better).",
            f"ΔEU (champion − variant, σ={sigma_mid}) = {_fmt(d_eu, 2)} "
            "(range excluding 0 = a real difference; positive = champion earns more).",
            "",
        ]
    exp += [
        "## E3: calibrators on test (fit on the cal days)",
        "",
        "| calibrator | NE | ECE | Σp/Σy |",
        "|---|---|---|---|",
    ]
    p_cal_days = lgbm.predict(champ_boosters[0], tables.xmat(cal))
    y_cal = cal["y_attr_w"].to_numpy().astype(np.float64)
    for name in CALIB_ORDER:
        q = calibration.CALIBRATORS[name]().fit(p_cal_days, y_cal).predict(raw)
        exp.append(
            f"| {name} | {m.normalized_entropy(y, q, base):.5f} | {m.ece_equal_mass(y, q):.5f} "
            f"| {m.calibration_ratio(y, q):.3f} |"
        )
    exp += [
        "",
        "The champion's calibrator was chosen on the cal days BEFORE this table existed; this "
        "table is reported, not used for selection.",
    ]
    (tables.REPORTS / "experiments.md").write_text("\n".join(exp) + "\n", encoding="utf-8")

    # ---- SHAP + UI examples ----
    shap_idx = np.random.default_rng(0).choice(len(y), min(50_000, len(y)), replace=False)
    imp = explain.global_importance(champ_boosters[0], x[shap_idx])
    explain.plot_global(imp, str(tables.REPORTS / "shap_global.png"))
    ex_idx = np.sort(np.random.default_rng(1).choice(len(y), min(300, len(y)), replace=False))
    contrib = explain.contributions(champ_boosters[0], x[ex_idx])
    rows = []
    for j, i in enumerate(ex_idx):
        reasons = explain.top_reasons(contrib[j])
        rows.append(
            {
                "timestamp": int(test["timestamp"][int(i)]),
                "campaign": int(camp[i]),
                "cost": float(cost[i]),
                "cpo": float(cpo_bid[i]),
                "p_raw": float(raw[i]),
                "p": float(p_cal[i]),
                "bid": float(policies["champion s=1.0"][i]),
                "y": int(y[i]),
                **{f"x_{n}": float(x[i, k]) for k, n in enumerate(FEATURE_NAMES)},
                "reasons": " | ".join(r["text"] for r in reasons),
            }
        )
    pl.DataFrame(rows).write_csv(tables.REPORTS / "ui_examples.csv")
    summary = {
        "lineage": lin,
        "reliability": rel,
        "money": money,
        "eu": eu,
        "importance": imp,
        "n_test": len(y),
        "positives": int(y.sum()),
        "base_rate": base,
        "kappa": kappa,
        "cap": cap,
    }
    (tables.REPORTS / "summary.json").write_text(json.dumps(summary, indent=2))
    log.info("eval done", reports=str(tables.REPORTS))


def _reliability(y: F, preds: dict[str, F], bins: int = 20, n_boot: int = 100) -> dict[str, Any]:
    """Equal-mass reliability points with bootstrap bands, saved as reliability.png."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colours = {"uncalibrated": "#D55E00", "calibrated (champion)": "#0072B2"}
    fig, ax = plt.subplots(figsize=(6, 6))
    result: dict[str, Any] = {}
    rng = np.random.default_rng(0)
    for name, p in preds.items():
        order = np.argsort(p)
        parts = np.array_split(order, bins)
        xs = np.array([p[i].mean() for i in parts])
        ys = np.array([y[i].mean() for i in parts])
        boots = np.array([[y[rng.choice(i, len(i))].mean() for i in parts] for _ in range(n_boot)])
        lo, hi = np.quantile(boots, [0.025, 0.975], axis=0)
        ax.plot(xs, ys, "o-", color=colours.get(name, "#009E73"), label=name)
        ax.fill_between(xs, lo, hi, alpha=0.2, color=colours.get(name, "#009E73"))
        result[name] = {
            "pred": xs.tolist(),
            "obs": ys.tolist(),
            "lo": lo.tolist(),
            "hi": hi.tolist(),
        }
    top = max(float(np.max(preds[next(iter(preds))])), 0.05)
    ax.plot([0, top], [0, top], "--", color="grey", label="perfect")
    ax.set_xlabel("What the model said (average predicted chance)")
    ax.set_ylabel("What really happened (share that converted)")
    ax.set_title("When we say 1%, does it happen 1%?")
    ax.legend()
    fig.tight_layout()
    fig.savefig(tables.REPORTS / "reliability.png", dpi=150)
    plt.close(fig)
    return result


if __name__ == "__main__":
    evaluate()
