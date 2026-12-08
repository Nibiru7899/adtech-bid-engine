"""Loading and formatting for the Bid Explorer. No Streamlit imports, so it is unit-testable."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import polars as pl

from bidengine.config import ROOT
from bidengine.monitoring.latency import parse
from bidengine.serving.policy import compute_bid

REPORTS = ROOT / "reports"

# Colour-blind-safe (Okabe-Ito). Blue = our model, vermilion = warning/uncalibrated, grey = others.
# GREY is only used for marks (bars, the dashed reference line), never for text: 3.3:1 on white
# passes the 3:1 non-text rule but not the 4.5:1 text rule.
BLUE, VERMILION, GREEN, GREY = "#0072B2", "#D55E00", "#009E73", "#8A8F98"

CHAMPION, UNCALIBRATED = "calibrated (champion)", "uncalibrated"

TIPS = {
    "p": "Predicted chance that this ad view leads to a purchase credited to us.",
    "bid": "What we would offer for this ad slot: payout × chance × multiplier, kept between a "
    "floor and a cap so a bad prediction can never become an unlimited bid.",
    "cost": "The price that was actually paid for this ad slot in the logged data.",
    "cpo": "What the advertiser pays us if this view leads to a credited purchase.",
    "scale": "1.00 bids the full expected value. Below 1 bids more cautiously; above 1 more "
    "aggressively.",
    "ece": "Calibration error: how far predicted % is from what really happened, on average.",
    "gap": "Average distance between the model's % and the real % across the bins on the chart. "
    "Smaller is better; 0 would be perfect.",
    "ratio": "Predicted purchases divided by real ones. 1.00 means the model is neither over- "
    "nor under-confident.",
    "band": "95% range from resampling the test set: where the real % would likely fall again.",
    "wins": "How many past auctions this strategy would still have won.",
    "spend": "Total price paid on the auctions won (dataset units, not real money).",
    "roi": "Profit divided by what we spent, on past auctions we would have won.",
    "profit": "Payout earned minus price paid on past auctions we would have won "
    "(dataset units, not real money).",
    "eu": "Expected profit if market prices vary around the logged price. σ is how much they "
    "vary; a bigger σ means a less predictable market. Dataset units, not real money.",
    "rps": "Requests per second the load test actually sent.",
    "p50": "Half of all requests were answered at least this fast.",
    "p95": "95 of every 100 requests were answered at least this fast.",
    "p99": "99 of every 100 requests were answered at least this fast.",
    "errors": "Share of requests that failed or timed out.",
}

POLICY_LABELS = {
    "champion s=1.0": "Our model",
    "uncalibrated s=1.0": "Same model, no calibration",
    "bid the logged cost": "Bid exactly what was paid",
    "flat bid (avg CPO × base rate)": "One flat bid for everything",
}


def fmt_pct(x: float, nd: int = 2) -> str:
    return f"{x * 100:.{nd}f}%"


def fmt_int(x: float) -> str:
    return f"{int(round(x)):,}"


def fmt_units(x: float) -> str:
    return f"{x:,.1f} units"


def fmt_amount(x: float) -> str:
    """Per-impression amounts are tiny (around 0.0001), so they need six decimals to differ."""
    return f"{x:,.6f} units"


def load_summary(path: Path = REPORTS / "summary.json") -> dict[str, Any] | None:
    """None means 'not generated yet' (the UI shows an empty state). Bad JSON raises (error state)."""
    if not path.exists():
        return None
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def load_examples(path: Path = REPORTS / "ui_examples.csv") -> pl.DataFrame | None:
    return pl.read_csv(path) if path.exists() else None


def load_latency(k6_dir: Path = REPORTS / "k6") -> list[dict[str, float | str]]:
    rows: list[dict[str, float | str]] = []
    for f in sorted(k6_dir.glob("*.json")):
        rows.append({"step": f.stem, **parse(json.loads(f.read_text(encoding="utf-8")))})
    return rows


def step_label(step: str) -> str:
    """'rps200' -> '200 requests/s'. Anything else is shown as-is."""
    if step.startswith("rps") and step[3:].isdigit():
        return f"{int(step[3:]):,} requests/s"
    return step


def whatif_bid(p: float, cpo: float, scale: float, floor: float, cap: float) -> float:
    """The same clipping rule the service uses, so the 'what if' panel cannot disagree with it."""
    return compute_bid(p, cpo, scale, floor, cap)


def calibration_is_identity(summary: dict[str, Any]) -> bool:
    """True when the chosen calibrator was 'none': both curves have the same points.

    Only the bootstrap bands may differ (they are resampled separately), so they are ignored.
    """
    rel = summary.get("reliability", {})
    a, b = rel.get(UNCALIBRATED), rel.get(CHAMPION)
    if a is None or b is None:
        return False
    return bool(a["pred"] == b["pred"] and a["obs"] == b["obs"])


def calibration_stats(pts: dict[str, list[float]]) -> dict[str, float]:
    """Average |said - happened| and Σsaid/Σhappened over the equal-mass bins on the chart."""
    pred, obs = pts["pred"], pts["obs"]
    if not pred:
        return {"gap": float("nan"), "ratio": float("nan")}
    gap = sum(abs(p - o) for p, o in zip(pred, obs, strict=True)) / len(pred)
    total_obs = sum(obs)
    ratio = sum(pred) / total_obs if total_obs > 0 else float("nan")
    return {"gap": gap, "ratio": ratio}


def reliability_table(pts: dict[str, list[float]]) -> list[dict[str, Any]]:
    """The chart's points as rows, so the chart has a text alternative."""
    return [
        {"Bin": i + 1, "Model said": p, "Really converted": o, "Range low": lo, "Range high": hi}
        for i, (p, o, lo, hi) in enumerate(
            zip(pts["pred"], pts["obs"], pts["lo"], pts["hi"], strict=True)
        )
    ]


def _same_result(a: dict[str, Any], b: dict[str, Any]) -> bool:
    return all(a.get(k) == b.get(k) for k in ("wins", "spend", "profit"))


def money_rows(summary: dict[str, Any]) -> list[dict[str, Any]]:
    """Only the scale-1.0 / baseline policies, sorted by ROI, with a plain-language label.

    When the uncalibrated model gives exactly the champion's result (calibrator 'none'), its row
    is dropped, so the table never shows two identical rows as if they were different strategies.
    """
    keep = [r for r in summary["money"] if "s=" not in r["policy"] or r["policy"].endswith("s=1.0")]
    by_policy = {r["policy"]: r for r in keep}
    champ, uncal = by_policy.get("champion s=1.0"), by_policy.get("uncalibrated s=1.0")
    if champ is not None and uncal is not None and _same_result(champ, uncal):
        keep = [r for r in keep if r["policy"] != "uncalibrated s=1.0"]
    out = [{**r, "label": POLICY_LABELS.get(r["policy"], r["policy"])} for r in keep]
    return sorted(out, key=lambda r: -r["roi"])


def eu_rows(summary: dict[str, Any]) -> list[dict[str, Any]]:
    """Expected-utility sensitivity table (one row per policy, one column per σ), deduplicated."""
    eu: dict[str, dict[str, float]] = summary.get("eu", {})
    champ, uncal = eu.get("champion s=1.0"), eu.get("uncalibrated s=1.0")
    rows = []
    for policy, by_sigma in eu.items():
        if policy == "uncalibrated s=1.0" and champ is not None and uncal == champ:
            continue
        rows.append(
            {"Strategy": POLICY_LABELS.get(policy, policy)}
            | {f"σ = {k}": float(v) for k, v in by_sigma.items()}
        )
    return rows
