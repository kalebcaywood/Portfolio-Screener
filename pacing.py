"""Capital pacing — Takahashi-Alexander commitment and cash-flow model.

Projects capital calls, distributions and NAV for private-market commitments,
then solves for the annual commitment schedule that reaches and holds a target
allocation.

This is the Yale (Takahashi & Alexander, 2001) formulation:

    Call_t  = RC_t x Uncalled_{t-1}
    RD_t    = max(Yield, (t / Life) ^ Bow)
    Dist_t  = RD_t x (NAV_{t-1} x (1 + Growth) + Call_t)
    NAV_t   = NAV_{t-1} x (1 + Growth) + Call_t - Dist_t

The bow exponent is what produces the J-curve: early on (t/Life)^Bow is tiny so
almost nothing comes back while capital is still being called; it accelerates
late, and at t = Life it reaches 1.0 and the fund winds down to zero.

Distinct from sections/rsa_pacing_reup.py, which despite its name measures
vintage-to-date performance of PUBLIC positions and does no commitment math.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Defaults are mid-range for diversified private equity. Private credit calls
# faster and returns capital sooner (shorter life, lower bow); venture is the
# opposite. These are assumptions, not forecasts — every one is exposed in the UI.
DEFAULTS = {
    "life": 12,          # years to full wind-down
    "bow": 2.5,          # distribution curvature; higher = more back-loaded
    "growth": 0.12,      # expected annual gross return on NAV
    "yield_rate": 0.0,   # floor on distributions (income-like strategies > 0)
    # Fractions of REMAINING uncalled capital, per year. Rising rates leave only
    # ~8% uncalled after the six-year investment period, which is where real
    # buyout funds land. A flat or falling schedule strands a third of the
    # commitment and then has to dump it in a single year.
    "call_schedule": (0.30, 0.32, 0.34, 0.36, 0.38, 0.40),
    "tail_call_rate": 0.40,   # applied after the schedule, so the last few
}                             # percent tapers instead of arriving as a cliff

STRATEGY_PRESETS = {
    "Private Equity (buyout)": dict(life=12, bow=2.5, growth=0.12, yield_rate=0.0),
    "Venture Capital":         dict(life=14, bow=3.5, growth=0.15, yield_rate=0.0),
    "Private Credit":          dict(life=8,  bow=1.5, growth=0.09, yield_rate=0.06),
    "Real Estate":             dict(life=10, bow=2.0, growth=0.10, yield_rate=0.03),
    "Infrastructure":          dict(life=15, bow=1.8, growth=0.09, yield_rate=0.05),
}


def _call_rate(age: int, schedule, tail: float, life: int) -> float:
    """Fraction of REMAINING uncalled capital drawn in year ``age`` (1-based).

    Past the schedule it continues at ``tail`` rather than jumping to 1.0, which
    would call every remaining dollar in a single year and put an artificial
    spike in the middle of the cash-flow profile. By end of life whatever is
    left is negligible, and is then called so nothing strands.
    """
    if age < 1:
        return 0.0
    if age <= len(schedule):
        return float(schedule[age - 1])
    return 1.0 if age >= life else float(tail)


def project_commitment(commitment: float, vintage: int, horizon_end: int,
                       life: int = DEFAULTS["life"],
                       bow: float = DEFAULTS["bow"],
                       growth: float = DEFAULTS["growth"],
                       yield_rate: float = DEFAULTS["yield_rate"],
                       call_schedule=DEFAULTS["call_schedule"],
                       tail_call_rate: float = DEFAULTS["tail_call_rate"],
                       nav0: float = 0.0, uncalled0: float | None = None,
                       ) -> pd.DataFrame:
    """Year-by-year cash flows for a single commitment.

    ``nav0`` / ``uncalled0`` seed an EXISTING fund part-way through its life, so
    a real portfolio can be projected from where it actually stands rather than
    re-simulated from its vintage.
    """
    years = list(range(vintage, horizon_end + 1))
    uncalled = float(commitment if uncalled0 is None else uncalled0)
    nav = float(nav0)
    rows = []
    for y in years:
        age = y - vintage + 1
        rc = _call_rate(age, call_schedule, tail_call_rate, life)
        call = min(uncalled, uncalled * rc)
        uncalled -= call
        # Distribute off the PRIOR year's NAV after growth, then add this
        # year's call. Including the call in the distributable base would let
        # money go out the same year it was drawn, which no fund does.
        grown = nav * (1.0 + growth)
        rd = 1.0 if age >= life else max(yield_rate, (age / life) ** bow)
        dist = grown * min(1.0, rd)
        nav = max(0.0, grown - dist + call)
        rows.append({"year": y, "age": age, "call": call, "distribution": dist,
                     "nav": nav, "uncalled": uncalled, "net_cash": dist - call})
    return pd.DataFrame(rows)


def project_portfolio(commitments: pd.DataFrame, horizon_end: int,
                      params: dict | None = None) -> pd.DataFrame:
    """Aggregate many commitments into one yearly cash-flow and NAV path.

    ``commitments`` needs columns: commitment, vintage. Optional per-row
    overrides: life, bow, growth, yield_rate, nav0, uncalled0, strategy.
    """
    p = {**DEFAULTS, **(params or {})}
    if commitments.empty:
        return pd.DataFrame(columns=["year", "call", "distribution", "nav",
                                     "uncalled", "net_cash"])
    frames = []
    for _, r in commitments.iterrows():
        g = lambda k: float(r[k]) if k in r and pd.notna(r.get(k)) else p[k]
        frames.append(project_commitment(
            float(r["commitment"]), int(r["vintage"]), horizon_end,
            life=int(g("life")), bow=g("bow"), growth=g("growth"),
            yield_rate=g("yield_rate"), call_schedule=p["call_schedule"],
            nav0=float(r["nav0"]) if "nav0" in r and pd.notna(r.get("nav0")) else 0.0,
            uncalled0=(float(r["uncalled0"]) if "uncalled0" in r
                       and pd.notna(r.get("uncalled0")) else None),
        ))
    allf = pd.concat(frames)
    out = (allf.groupby("year")[["call", "distribution", "nav", "uncalled",
                                 "net_cash"]].sum().reset_index())
    return out


def solve_commitments(target_pct: float, total_assets0: float,
                      asset_growth: float, start_year: int, horizon_end: int,
                      existing: pd.DataFrame | None = None,
                      params: dict | None = None,
                      unfunded_weight: float = 0.7,
                      target_basis: str = "NAV",
                      max_step: float = 0.10) -> pd.DataFrame:
    """Annual commitment needed to reach and hold ``target_pct`` of the fund.

    Uses EXPOSURE-based pacing: a year's commitment closes the gap between the
    target and (NAV + unfunded x ``unfunded_weight``), rather than the gap to
    NAV alone.

    That distinction is the whole stability of the model. Sizing off NAV alone
    ignores capital already committed and waiting to be called, so the solver
    over-commits, overshoots the target, stops committing entirely, starves,
    and over-commits again — a textbook control-loop oscillation. Counting
    unfunded capital as exposure makes it self-damping: commit today and the
    unfunded balance immediately suppresses tomorrow's commitment.

    ``unfunded_weight`` below 1.0 reflects that a dollar committed is not a
    dollar invested — some never gets called, and what does arrives slowly.
    ``max_step`` caps any single year as a fraction of total assets.

    ``target_basis`` resolves a real ambiguity in what "20% private" means:

    - "NAV" (default) — 20% of assets should be MARKED private value. This is
      what an allocation report shows, so it is usually what a committee means.
      Pacing to exposure instead quietly lands several points light, because
      unfunded commitments count toward exposure but never appear in NAV.
    - "Exposure" — NAV plus weighted unfunded should reach 20%, i.e. the target
      includes capital promised but not yet called.
    """
    p = {**DEFAULTS, **(params or {})}
    rows = []
    book = (existing.copy() if existing is not None and not existing.empty
            else pd.DataFrame(columns=["commitment", "vintage"]))

    # Steady state for a unit of annual commitment: NAV and unfunded both settle
    # at a fixed multiple of it. To land NAV on target the exposure the solver
    # chases has to be grossed up by (NAV + w x unfunded) / NAV.
    probe = project_commitment(1.0, 0, int(p["life"]) + 3, life=int(p["life"]),
                               bow=p["bow"], growth=p["growth"],
                               yield_rate=p["yield_rate"],
                               call_schedule=p["call_schedule"],
                               tail_call_rate=p["tail_call_rate"])
    nav_sum = float(probe["nav"].sum())
    unf_sum = float(probe["uncalled"].sum())
    gross_up = (((nav_sum + unfunded_weight * unf_sum) / nav_sum)
                if (target_basis == "NAV" and nav_sum > 0) else 1.0)

    for y in range(start_year, horizon_end + 1):
        assets = total_assets0 * ((1.0 + asset_growth) ** (y - start_year))
        proj = project_portfolio(book, horizon_end, p)
        if proj.empty or (proj["year"] == y).sum() == 0:
            nav_y = unf_y = 0.0
        else:
            row = proj.loc[proj["year"] == y].iloc[0]
            nav_y, unf_y = float(row["nav"]), float(row["uncalled"])
        target_nav = target_pct * assets
        exposure = nav_y + unfunded_weight * unf_y
        new_commit = float(np.clip(target_nav * gross_up - exposure,
                                   0.0, max_step * assets))
        if new_commit > 0:
            book = pd.concat([book, pd.DataFrame(
                [{"commitment": new_commit, "vintage": y}])], ignore_index=True)
        rows.append({"year": y, "total_assets": assets, "target_nav": target_nav,
                     "projected_nav": nav_y, "exposure": exposure,
                     "commitment": new_commit})

    sched = pd.DataFrame(rows)
    final = project_portfolio(book, horizon_end, p)
    sched = sched.merge(final, on="year", how="left").fillna(0.0)
    sched["allocation_pct"] = sched["nav"] / sched["total_assets"]
    sched["target_pct"] = target_pct
    return sched
