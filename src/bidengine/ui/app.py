"""Bid Explorer (Streamlit). Reads reports/ produced by `make eval`; scoring "live" is optional.

Design direction (Operate mode): a quiet analyst instrument. One accent (blue = our model), warning
vermilion only for "not calibrated", grey for everything else; tabular numerals; plain sentences
instead of KPI tiles. One primary action per tab. Every number has a tooltip; every view has
loading, empty and error states; every chart has a table alternative and labels, so identity never
depends on colour alone.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

import httpx
import plotly.graph_objects as go
import streamlit as st

from bidengine.ui import data as d

st.set_page_config(page_title="Bid Explorer", layout="wide")
st.markdown(
    "<style>"
    "html,body,[class*='st-'] {font-variant-numeric: tabular-nums;}"
    "::selection {background:#0072B233;}"
    # Visible keyboard focus on every focusable control, including tabs and expanders (WCAG 2.4.7).
    "a:focus-visible, button:focus-visible, input:focus-visible, summary:focus-visible,"
    " [role='tab']:focus-visible, [role='slider']:focus-visible, [tabindex]:focus-visible"
    " {outline:3px solid #0072B2 !important; outline-offset:2px;}"
    # Streamlit's default caption grey is ~3.7:1 on white; this is ~8:1 (WCAG 1.4.3).
    "[data-testid='stCaptionContainer'], [data-testid='stCaptionContainer'] p {color:#4A4F57;}"
    "</style>",
    unsafe_allow_html=True,
)
API = os.environ.get("BIDENGINE_API", "http://localhost:8000")
TEMPLATE = "plotly_white"
PLOTLY_CONFIG = {"displaylogo": False}
UNITS_NOTE = "Amounts are in dataset units (κ-scaled), not real money."


def empty(msg: str) -> None:
    st.info(msg)  # empty state: say what is missing and the exact command that fixes it


def load[T](fn: Callable[[], T], path: str) -> tuple[T | None, str | None]:
    """Run a loader; on failure return an error message (what happened + why + how to fix)."""
    try:
        return fn(), None
    except Exception as e:  # noqa: BLE001 - any read/parse failure becomes the error state
        return None, (
            f"Couldn't read `{path}` ({type(e).__name__}). The file may be incomplete or from an "
            "older run. Run `make eval` to rebuild it, then reload this page."
        )


def rgba(hex_colour: str, alpha: float) -> str:
    h = hex_colour.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def pct(x: float) -> str:
    return d.fmt_pct(x, 2 if x >= 0.01 else 3)


@st.cache_data(show_spinner="Loading results…")
def summary() -> dict[str, Any] | None:
    return d.load_summary()


@st.cache_data(show_spinner="Loading example impressions…")
def examples() -> Any:
    return d.load_examples()


st.title("Bid Explorer")
st.caption("How the model prices an ad slot, why, and whether it can be trusted.")
tab_bid, tab_cal, tab_money, tab_speed = st.tabs(
    ["Price an impression", "Can we trust the %?", "Does it make money?", "How fast is it?"]
)

# ---------------------------------------------------------------- 1. price an impression
with tab_bid:
    ex, err = load(examples, "reports/ui_examples.csv")
    s_bid, _ = load(summary, "reports/summary.json")
    if err:
        st.error(err)
    elif ex is None or ex.height == 0:
        empty("No example impressions yet. Run `make eval` to create `reports/ui_examples.csv`.")
    else:
        idx = st.number_input(
            f"Example impression (1–{ex.height:,})",
            min_value=1,
            max_value=ex.height,
            value=1,
            step=1,
            help=f"Pick one of {ex.height:,} saved impressions from the test period.",
        )
        row = ex.row(int(idx) - 1, named=True)
        p = float(row["p"])
        cap = float(s_bid["cap"]) if s_bid and "cap" in s_bid else None
        c1, c2 = st.columns(2)
        cpo = c1.number_input(
            "Payout if it converts (CPO, dataset units)",
            min_value=0.000001,
            value=float(row["cpo"]),
            step=0.001,
            format="%.6f",
            help=d.TIPS["cpo"] + " Change it to see how the bid moves; the chance stays the same.",
            disabled=cap is None,
        )
        scale = c2.slider(
            "Bid multiplier", 0.25, 2.0, 1.0, 0.05, help=d.TIPS["scale"], disabled=cap is None
        )
        bid = d.whatif_bid(p, cpo, scale, 0.0, cap) if cap is not None else float(row["bid"])

        st.subheader("Our price for this ad slot")
        st.markdown(f"**Chance of a credited purchase: {pct(p)}**", help=d.TIPS["p"])
        capped = " (held at the cap)" if cap is not None and bid >= cap else ""
        st.markdown(f"**Our bid: {d.fmt_amount(bid)}**{capped}", help=d.TIPS["bid"])
        st.caption(f"The slot actually sold for {d.fmt_amount(float(row['cost']))}. {UNITS_NOTE}")
        if cap is None:
            st.caption(
                "Editing is off because the bid cap is unknown. Run `make eval` to create "
                "`reports/summary.json`; until then this shows the saved bid."
            )

        st.markdown(
            "**Top reasons for this chance**",
            help="The features that pushed this prediction up or down the most (SHAP values).",
        )
        reasons = [r for r in str(row.get("reasons") or "").split(" | ") if r.strip()]
        if reasons:
            st.markdown("\n".join(f"- {r[0].upper()}{r[1:]}" for r in reasons))
        else:
            st.caption("No reasons were saved for this impression.")
        st.caption(
            "What really happened: "
            + ("it led to a credited purchase." if row["y"] == 1 else "no credited purchase.")
        )

        if st.button(
            "Score it live",
            type="primary",
            help="Sends this impression to the running bidding service and shows its answer.",
        ):
            try:
                with st.spinner("Asking the bidding service…"):
                    resp = httpx.post(f"{API}/bid", timeout=3, json={
                        "timestamp": int(row["timestamp"]), "uid": 0, "campaign": int(row["campaign"]),
                        "cpo": cpo})  # fmt: skip
                    resp.raise_for_status()
                    out = resp.json()
                st.success(
                    f"Live answer: bid {d.fmt_amount(float(out['bid']))}, chance "
                    f"{pct(float(out['p']))}, answered in {float(out['latency_ms']):,.1f} ms."
                )
                st.caption(
                    "The live service gets only the time, campaign and payout from this page, so "
                    "its chance can differ from the saved one above."
                )
            except (httpx.ConnectError, httpx.TimeoutException):
                st.error(
                    f"Couldn't reach the bidding service at {API}. It may not be running. "
                    "Start it with `make serve`, then try again."
                )
            except httpx.HTTPStatusError as e:
                st.error(
                    f"The bidding service turned this request down (HTTP {e.response.status_code})."
                    " Check its log with `docker compose logs api`, then try again."
                )
            except Exception as e:  # noqa: BLE001 - malformed answer
                st.error(
                    f"The bidding service answered, but the reply couldn't be read "
                    f"({type(e).__name__}). Check that it runs the same version as this page."
                )

# ---------------------------------------------------------------- 2. calibration
with tab_cal:
    s, err = load(summary, "reports/summary.json")
    if err:
        st.error(err)
    elif s is None or d.CHAMPION not in s.get("reliability", {}):
        empty("No calibration results yet. Run `make eval` to create `reports/summary.json`.")
    else:
        st.subheader("When we say 1%, does it happen 1% of the time?")
        identity = d.calibration_is_identity(s)
        champ = s["reliability"][d.CHAMPION]
        if identity:
            st.info(
                "Training compared calibration methods, and none improved on the raw model, so "
                'the chosen calibration step is **none**. "Calibrated" and "uncalibrated" are '
                "the same model here, which is why the chart shows one line, not two."
            )
        stats = d.calibration_stats(champ)
        st.markdown(
            f"**Average gap: {stats['gap'] * 100:.2f} percentage points**", help=d.TIPS["gap"]
        )
        st.markdown(f"**Predicted ÷ real purchases: {stats['ratio']:.2f}**", help=d.TIPS["ratio"])

        series = [(d.CHAMPION, "Our model", d.BLUE, "circle", "solid")]
        if not identity and d.UNCALIBRATED in s["reliability"]:
            series.append(
                (d.UNCALIBRATED, "Same model, no calibration", d.VERMILION, "square", "dot")
            )
        fig = go.Figure()
        top = 0.0
        for key, label, colour, symbol, dash in series:
            pts = s["reliability"][key]
            top = max(top, max(pts["pred"]), max(pts["hi"]))
            fig.add_scatter(x=pts["pred"] + pts["pred"][::-1], y=pts["hi"] + pts["lo"][::-1],
                            fill="toself", fillcolor=rgba(colour, 0.15), line=dict(width=0),
                            hoverinfo="skip", name=f"{label}: 95% range")  # fmt: skip
            fig.add_scatter(x=pts["pred"], y=pts["obs"], mode="lines+markers", name=label,
                            line=dict(color=colour, width=2, dash=dash),
                            marker=dict(size=8, symbol=symbol),
                            hovertemplate=f"{label}<br>Model said %{{x:.2%}}<br>"
                            "Really converted %{y:.2%}<extra></extra>")  # fmt: skip
        fig.add_scatter(x=[0, top], y=[0, top], mode="lines", name="Perfect calibration",
                        line=dict(color=d.GREY, dash="dash", width=1.5),
                        hoverinfo="skip")  # fmt: skip
        fig.update_layout(template=TEMPLATE, height=480, xaxis_title="What the model said",
                          yaxis_title="Share that really converted", xaxis_tickformat=".1%",
                          yaxis_tickformat=".1%", xaxis_rangemode="tozero",
                          yaxis_rangemode="tozero", legend=dict(orientation="h", y=1.12))  # fmt: skip
        st.plotly_chart(fig, width="stretch", config=PLOTLY_CONFIG)
        st.caption(
            'When the blue line follows the dashed one, "we say 1%" really means about 1 in 100. '
            "Each point is one of "
            f"{len(champ['pred'])} groups with the same number of test impressions; the shaded "
            "band is its 95% range from resampling. The numbers above come from these groups."
        )
        with st.expander("Show the chart as a table"):
            st.dataframe(
                d.reliability_table(champ),
                column_config={
                    "Bin": st.column_config.NumberColumn(format="%d"),
                    "Model said": st.column_config.NumberColumn(format="percent",
                                                                help=d.TIPS["p"]),
                    "Really converted": st.column_config.NumberColumn(
                        format="percent", help="Share of impressions in this group that converted."
                    ),
                    "Range low": st.column_config.NumberColumn(format="percent",
                                                               help=d.TIPS["band"]),
                    "Range high": st.column_config.NumberColumn(format="percent",
                                                                help=d.TIPS["band"]),
                },
                hide_index=True,
                width="stretch",
            )  # fmt: skip

# ---------------------------------------------------------------- 3. money
with tab_money:
    s, err = load(summary, "reports/summary.json")
    rows = d.money_rows(s) if s is not None and "money" in s else []
    if err:
        st.error(err)
    elif not rows or s is None:
        empty("No bidding results yet. Run `make eval` to create `reports/summary.json`.")
    else:
        st.subheader("Which bidding strategy earns the most per unit spent?")
        st.markdown("**Return on spend, by strategy**", help=d.TIPS["roi"])
        fig = go.Figure(go.Bar(
            x=[r["roi"] for r in rows][::-1], y=[r["label"] for r in rows][::-1], orientation="h",
            marker_color=[d.BLUE if r["policy"].startswith("champion") else d.GREY
                          for r in rows][::-1],
            text=[f"{r['roi']:.2f}" for r in rows][::-1], textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}<br>Return on spend %{x:.3f}<extra></extra>"))  # fmt: skip
        fig.update_layout(
            template=TEMPLATE,
            height=80 + 60 * len(rows),
            xaxis_title="Return on spend (profit ÷ spend)",
            margin=dict(r=60),
        )
        st.plotly_chart(fig, width="stretch", config=PLOTLY_CONFIG)
        st.dataframe(
            [{"Strategy": r["label"], "Auctions won": r["wins"], "Spend (units)": r["spend"],
              "Profit (units)": r["profit"], "Return on spend": r["roi"]} for r in rows],
            column_config={
                "Auctions won": st.column_config.NumberColumn(format="localized",
                                                              help=d.TIPS["wins"]),
                "Spend (units)": st.column_config.NumberColumn(format="%.2f",
                                                               help=d.TIPS["spend"]),
                "Profit (units)": st.column_config.NumberColumn(format="%.2f",
                                                                help=d.TIPS["profit"]),
                "Return on spend": st.column_config.NumberColumn(format="%.3f",
                                                                 help=d.TIPS["roi"]),
            }, hide_index=True, width="stretch")  # fmt: skip
        if d.calibration_is_identity(s):
            st.caption(
                '"Same model, no calibration" isn\'t listed: with no calibration step it bids '
                "exactly like our model."
            )
        st.warning(
            "This replays past auctions that were already won, so a strategy can only skip "
            "impressions, never win new ones. Read it as a ranking of strategies, not a profit "
            f"forecast. {UNITS_NOTE}"
        )
        eu = d.eu_rows(s)
        if eu:
            with st.expander("Expected profit if market prices vary"):
                st.markdown("**Expected profit, by how unpredictable prices are (σ)**",
                            help=d.TIPS["eu"])  # fmt: skip
                st.dataframe(
                    eu,
                    column_config={
                        k: st.column_config.NumberColumn(format="%.2f", help=d.TIPS["eu"])
                        for k in eu[0]
                        if k != "Strategy"
                    },
                    hide_index=True,
                    width="stretch",
                )
                st.caption(
                    "Assumes market prices follow a log-normal spread around the logged price; "
                    f"that shape is an assumption, not measured. {UNITS_NOTE}"
                )

# ---------------------------------------------------------------- 4. latency
with tab_speed:
    lat, err = load(d.load_latency, "reports/k6/*.json")
    if err:
        st.error(err)
    elif not lat:
        empty("No load test yet. Run `make serve`, then `make loadtest`.")
    else:
        st.subheader("How quickly does the service answer under load?")
        worst = max(lat, key=lambda r: float(r["rps"]))
        st.markdown(
            f"**At {float(worst['rps']):,.0f} requests/s, 99 of every 100 answers took "
            f"{float(worst['p99']):,.1f} ms or less, with {d.fmt_pct(float(worst['errors']))} "
            "errors.**",
            help=d.TIPS["p99"],
        )
        st.dataframe(
            [{"Target load": d.step_label(str(r["step"])), "Requests/s": r["rps"],
              "Median (ms)": r["p50"], "p95 (ms)": r["p95"], "p99 (ms)": r["p99"],
              "Errors": r["errors"]} for r in lat],
            column_config={
                "Requests/s": st.column_config.NumberColumn(format="%.0f", help=d.TIPS["rps"]),
                "Median (ms)": st.column_config.NumberColumn(format="%.2f", help=d.TIPS["p50"]),
                "p95 (ms)": st.column_config.NumberColumn(format="%.2f", help=d.TIPS["p95"]),
                "p99 (ms)": st.column_config.NumberColumn(format="%.2f", help=d.TIPS["p99"]),
                "Errors": st.column_config.NumberColumn(format="percent", help=d.TIPS["errors"]),
            }, hide_index=True, width="stretch")  # fmt: skip
        st.caption(
            "Measured with k6 at a fixed arrival rate against the API and Redis in Docker Compose "
            "on this laptop, timed from the client side. Warm-up is excluded."
        )
        if st.button(
            "Check the live service",
            type="primary",
            help="Reads the running service's own request counters.",
        ):
            try:
                with st.spinner("Reading live counters…"):
                    live = httpx.get(f"{API}/metrics", timeout=2)
                    live.raise_for_status()
                st.caption("Live counters from the running service:")
                st.code(live.text, language="text")
            except httpx.HTTPError:
                st.info(
                    f"The live service at {API} isn't answering, so only the saved load test is "
                    "shown. Start it with `make serve`, then check again."
                )

# ---------------------------------------------------------------- lineage
s_footer, _ = load(summary, "reports/summary.json")
if s_footer and "lineage" in s_footer:
    lin = s_footer["lineage"]
    st.caption(
        f"Results from data {lin.get('data_sha', '?')}, config {lin.get('config_hash', '?')}, "
        f"code {lin.get('git_sha', '?')}. Regenerate them with `make eval`."
    )
