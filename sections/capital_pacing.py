"""Capital Pacing — how much to commit to private markets each year.

Takahashi-Alexander cash-flow projection plus a commitment solver. Answers the
two questions a committee actually asks: how much do we commit this year to get
to target, and what does the cash flow look like while we get there.

Separate from "Pacing & Reup", which despite the name measures vintage-to-date
performance of public positions and does no commitment math.
"""
from __future__ import annotations

import io

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import pacing as PC
from theme import inject_css, page_header

inject_css()
page_header("Capital Pacing",
            "Commitment schedule and private-markets cash-flow projection")

st.caption(
    "Projects capital calls, distributions and NAV for private commitments, "
    "then solves for the annual commitment that reaches and holds your target "
    "allocation. Everything here is driven by the assumptions below — they are "
    "assumptions, not forecasts, and every one is yours to change."
)

# ─── Inputs ──────────────────────────────────────────────────────────────────
c = st.columns(4)
aum = c[0].number_input("Total fund assets ($m)", 50.0, 1_000_000.0, 1000.0, 50.0)
# Slider in whole percent: Streamlit's format string applies to the RAW value,
# so a 0-0.60 slider with "%.0f%%" renders 0.20 as "0%".
target = c[1].slider("Target private allocation (%)", 0, 60, 20, 1) / 100.0
growth_assets = c[2].number_input("Total fund growth (annual)", -0.10, 0.25,
                                  0.07, 0.005, format="%.3f")
horizon = c[3].slider("Projection horizon (years)", 10, 40, 25, 1)

c2 = st.columns(4)
strategy = c2[0].selectbox("Strategy profile", list(PC.STRATEGY_PRESETS))
preset = PC.STRATEGY_PRESETS[strategy]
life = c2[1].slider("Fund life (years)", 5, 20, int(preset["life"]), 1)
growth = c2[2].number_input("Expected gross return", 0.0, 0.40,
                            float(preset["growth"]), 0.005, format="%.3f")
bow = c2[3].slider("Bow (distribution curvature)", 1.0, 5.0,
                   float(preset["bow"]), 0.1,
                   help="Higher = distributions arrive later and the J-curve is "
                        "deeper. 2.5 is typical buyout; venture is nearer 3.5.")

c3 = st.columns(4)
yield_rate = c3[0].number_input("Income yield floor", 0.0, 0.20,
                                float(preset["yield_rate"]), 0.005, format="%.3f",
                                help="Minimum annual distribution rate. Credit and "
                                     "infrastructure pay income from early on; "
                                     "buyout and venture generally do not.")
basis = c3[1].selectbox("Target basis", ["NAV", "Exposure"],
                        help="NAV: target % should be marked private value — what "
                             "an allocation report shows. Exposure: NAV plus "
                             "unfunded commitments counts toward the target.")
unf_w = c3[2].slider("Unfunded weight", 0.0, 1.0, 0.7, 0.05,
                     help="How much a dollar of unfunded commitment counts as "
                          "exposure. Damps the solver — at 0 it oscillates.")
max_step = c3[3].slider("Max commitment per year (% of assets)", 1, 30, 10, 1) / 100.0

start_year = pd.Timestamp.today().year

# ─── Existing book (optional) ────────────────────────────────────────────────
with st.expander("Existing commitments (optional — otherwise starts from zero)"):
    st.caption(
        "Upload a CSV with **commitment** and **vintage** columns. Optional: "
        "**nav0** and **uncalled0** to start a fund part-way through its life "
        "rather than re-simulating it from inception, plus per-row **life**, "
        "**bow**, **growth** and **yield_rate** overrides. Values in $m."
    )
    up = st.file_uploader("Existing commitments CSV", type=["csv"],
                          key="pacing_existing")
    existing = None
    if up is not None:
        try:
            existing = pd.read_csv(up)
            existing.columns = [str(x).strip().lower() for x in existing.columns]
            missing = {"commitment", "vintage"} - set(existing.columns)
            if missing:
                st.error(f"Missing required column(s): {', '.join(sorted(missing))}")
                existing = None
            else:
                st.success(f"Loaded {len(existing)} existing commitments "
                           f"totalling ${existing['commitment'].sum():,.0f}m")
                st.dataframe(existing.head(10), hide_index=True, width="stretch")
        except Exception as e:
            st.error(f"Could not read that file: {e}")
            existing = None

params = dict(life=life, bow=bow, growth=growth, yield_rate=yield_rate)

# ─── Solve ───────────────────────────────────────────────────────────────────
with st.spinner("Solving commitment schedule…"):
    s = PC.solve_commitments(
        target_pct=target, total_assets0=aum * 1e6,
        asset_growth=growth_assets, start_year=start_year,
        horizon_end=start_year + horizon, existing=existing,
        params=params, unfunded_weight=unf_w, target_basis=basis,
        max_step=max_step)

m = s.copy()
for col in ("total_assets", "commitment", "call", "distribution", "nav",
            "uncalled", "net_cash", "target_nav"):
    m[col] = m[col] / 1e6

# ─── Headline ────────────────────────────────────────────────────────────────
hit = s.loc[s["allocation_pct"] >= target * 0.9, "year"]
steady = m["commitment"].tail(8).mean()
k = st.columns(4)
k[0].metric("Commit this year", f"${m['commitment'].iloc[0]:,.0f}m",
            f"{s['commitment'].iloc[0] / s['total_assets'].iloc[0]:.1%} of assets",
            delta_color="off")
k[1].metric("Steady-state commitment", f"${steady:,.0f}m/yr",
            f"{steady / m['total_assets'].tail(8).mean():.1%} of assets",
            delta_color="off")
k[2].metric("Years to 90% of target",
            f"{int(hit.min()) - start_year}" if len(hit) else "not reached",
            help="How long until the allocation is within 10% of target.")
k[3].metric("Deepest net outflow", f"${m['net_cash'].min():,.0f}m",
            f"year {int(m.loc[m['net_cash'].idxmin(), 'year'])}",
            delta_color="off")

# ─── Allocation path ─────────────────────────────────────────────────────────
st.markdown("##### Allocation vs target")
f1 = go.Figure()
f1.add_trace(go.Scatter(x=m["year"], y=s["allocation_pct"], name="Projected NAV %",
                        line=dict(color="#FF8200", width=3)))
f1.add_trace(go.Scatter(x=m["year"], y=(m["nav"] + m["uncalled"]) / m["total_assets"],
                        name="NAV + unfunded", line=dict(color="#38bdf8", width=1.5,
                                                         dash="dot")))
f1.add_hline(y=target, line=dict(color="#94a3b8", dash="dash"),
             annotation_text=f"target {target:.0%}")
f1.update_layout(height=330, yaxis_tickformat=".0%", yaxis_title="% of total fund",
                 margin=dict(l=10, r=10, t=30, b=10), hovermode="x unified")
st.plotly_chart(f1, width="stretch")
st.caption(
    "The gap between the two lines is capital you have promised but not yet "
    "funded. On a NAV basis the allocation report only ever shows the solid "
    "line, which is why pacing to exposure quietly lands several points light."
)

# ─── Cash flows ──────────────────────────────────────────────────────────────
st.markdown("##### Cash flows")
f2 = go.Figure()
f2.add_trace(go.Bar(x=m["year"], y=-m["call"], name="Capital calls",
                    marker_color="#b91c1c"))
f2.add_trace(go.Bar(x=m["year"], y=m["distribution"], name="Distributions",
                    marker_color="#166534"))
f2.add_trace(go.Scatter(x=m["year"], y=m["net_cash"], name="Net cash",
                        line=dict(color="#FF8200", width=3)))
f2.update_layout(height=330, barmode="relative", yaxis_title="$m",
                 margin=dict(l=10, r=10, t=30, b=10), hovermode="x unified")
st.plotly_chart(f2, width="stretch")
st.caption(
    "Net cash below zero is the J-curve at portfolio level: you are funding "
    "calls faster than earlier vintages return capital. It turns positive only "
    "once the book matures — plan liquidity for the trough, not the average."
)

# ─── Schedule ────────────────────────────────────────────────────────────────
st.markdown("##### Commitment schedule")
tbl = m[["year", "commitment", "call", "distribution", "net_cash", "nav",
         "uncalled", "total_assets"]].copy()
tbl["alloc %"] = s["allocation_pct"].values
tbl.columns = ["Year", "Commitment $m", "Calls $m", "Distributions $m",
               "Net cash $m", "NAV $m", "Unfunded $m", "Total assets $m", "Alloc %"]
st.dataframe(
    tbl.style.format({c: "{:,.1f}" for c in tbl.columns if c != "Year"}
                     | {"Alloc %": "{:.1%}", "Year": "{:.0f}"}),
    hide_index=True, width="stretch", height=380)

buf = io.StringIO()
tbl.to_csv(buf, index=False)
st.download_button("⬇ Download schedule (CSV)", buf.getvalue(),
                   file_name=f"capital_pacing_{strategy.split()[0].lower()}_"
                             f"{target:.0%}_target.csv", mime="text/csv")

# ─── Methodology ─────────────────────────────────────────────────────────────
with st.expander("Methodology — and what this model will not tell you"):
    st.markdown(
        """
**Takahashi-Alexander (Yale, 2001).** Each commitment is projected as:

- `Call = rate x remaining uncalled` — front-loaded over the investment period
- `RD = max(yield, (age / life) ^ bow)` — the rate of distribution
- `Distribution = RD x (prior NAV grown)` — paid from existing NAV, never from
  capital drawn the same year
- `NAV = prior NAV grown - distribution + call`

The **bow** is what creates the J-curve. Early on `(age/life)^bow` is near zero,
so almost nothing comes back while capital is still being called. At `age = life`
it reaches 1.0 and the fund winds to zero.

**The solver** paces to *exposure* — NAV plus weighted unfunded — rather than to
NAV alone. Sizing off NAV alone ignores capital already committed and waiting to
be called, so it over-commits, overshoots, stops committing, starves, then
over-commits again. Counting unfunded capital makes it self-correcting.

**What this will not tell you:**

- It is deterministic. One growth rate, one path, no dispersion. Two funds of the
  same vintage can differ enormously and this shows you neither.
- Returns are assumed smooth and constant. Real vintages cluster — a 2007 and a
  2009 fund are not the same bet, and a denominator collapse in public markets
  will push your private allocation above target without you committing a dollar.
- Call and distribution timing are modelled, not observed. A GM who calls slower
  than your schedule will leave you under-allocated for years.
- No fees, no secondaries, no recycling, no defaults.

Treat the output as a planning range, not a number. The shape of the cash-flow
profile is more reliable than any single year's figure.
        """
    )
