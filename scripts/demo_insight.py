"""Phase-4 demo: insight-adjusted prediction for the 2022 WC final.

Usage:
    uv run python scripts/demo_insight.py

Pipeline shown end-to-end:
    1. Load baseline InferenceData (from Phase 2 cache).
    2. Print baseline P(Argentina wins) + 80% HDI.
    3. Extract a structured Insight from the free-text claim
       "France's midfield is exhausted after extra time in the semifinal"
       — via Claude tool-use if ANTHROPIC_API_KEY is set, else via a
       hardcoded fallback Insight (the pipeline is identical from there).
    4. Reweight the baseline posterior via importance sampling.
    5. Print updated P(Argentina wins), 80% HDI, ESS, and the per-insight
       contribution to ΔP(Argentina wins).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import arviz as az

from wcb.data import filter_for_modeling, load_matches, make_team_index
from wcb.insights import (
    Insight,
    extract_insights,
    predict_match_with_insights,
)
from wcb.model import predict_match


REPO_ROOT = Path(__file__).resolve().parent.parent
RAW = REPO_ROOT / "data" / "raw"
CACHE = REPO_ROOT / "data" / "processed" / "baseline_idata.nc"

INSIGHT_TEXT = "France's midfield is exhausted after extra time in the semifinal"
HOME_TEAM = "France"     # treat France as "home" for indexing
AWAY_TEAM = "Argentina"
NEUTRAL = True           # 2022 WC final played at Lusail Stadium (neutral)


def _build_team_index() -> dict[str, int]:
    raw = load_matches(RAW)
    comp = raw[raw["is_competitive"]].copy()
    df = filter_for_modeling(comp, "2010-01-01", "2022-11-19", min_matches=15)
    _, team_index = make_team_index(df)
    return team_index, df


def _extract_or_fallback(text: str, team_index: dict[str, int]) -> tuple[list[Insight], str]:
    """Try Claude; on any failure, return a hardcoded Insight matching the text."""
    if os.environ.get("ANTHROPIC_API_KEY"):
        try:
            import anthropic
            client = anthropic.Anthropic()
            insights = extract_insights(text, team_index, client)
            return insights, "claude"
        except Exception as e:
            print(f"  (Claude call failed: {type(e).__name__}: {e}; using fallback)")

    # Hardcoded fallback when no API key. "exhausted ... after extra time"
    # is a strong factual claim → large magnitude + high confidence.
    fallback = Insight(
        team="France",
        dimension="fatigue",
        direction="negative",
        magnitude="large",
        confidence=0.9,
        scope="single_match",
        rationale=text,
    )
    return [fallback], "fallback"


def main() -> int:
    if not CACHE.exists():
        print(f"ERROR: baseline cache {CACHE} not found.", file=sys.stderr)
        print("Run notebooks/02_baseline_fit.ipynb first to produce it.", file=sys.stderr)
        return 1

    team_index, df = _build_team_index()
    idata = az.from_netcdf(CACHE)

    if HOME_TEAM not in team_index or AWAY_TEAM not in team_index:
        print(f"ERROR: {HOME_TEAM!r} or {AWAY_TEAM!r} not in team index.", file=sys.stderr)
        return 1

    # ----- Baseline -----
    baseline = predict_match(
        idata, team_index, HOME_TEAM, AWAY_TEAM, neutral=NEUTRAL
    )
    p_arg_base = baseline["p_away_win"]
    hdi_base = baseline["credible_interval_p_home_win"]
    print("=" * 64)
    print(f"BASELINE — {AWAY_TEAM} vs {HOME_TEAM} (neutral venue)")
    print("=" * 64)
    print(f"  P({AWAY_TEAM} wins)               = {p_arg_base:.3f}")
    print(f"  P({HOME_TEAM} wins)                  = {baseline['p_home_win']:.3f}")
    print(f"  P(draw)                          = {baseline['p_draw']:.3f}")
    print(f"  80% HDI on P({HOME_TEAM} wins)       = "
          f"[{hdi_base[0]:.3f}, {hdi_base[1]:.3f}]")
    print()

    # ----- Insight extraction -----
    print("=" * 64)
    print("INSIGHT EXTRACTION")
    print("=" * 64)
    print(f'  Text: "{INSIGHT_TEXT}"')
    insights, source = _extract_or_fallback(INSIGHT_TEXT, team_index)
    print(f"  Source: {source}")
    print(f"  Insights extracted: {len(insights)}")
    for i, ins in enumerate(insights):
        print(f"    [{i}] team={ins.team} dim={ins.dimension} "
              f"dir={ins.direction} mag={ins.magnitude} conf={ins.confidence}")
        print(f"        rationale: {ins.rationale}")
    print()
    if not insights:
        print("ERROR: no insights extracted; aborting.", file=sys.stderr)
        return 2

    # ----- Insight-adjusted prediction -----
    result = predict_match_with_insights(
        df, team_index,
        home_team=HOME_TEAM, away_team=AWAY_TEAM,
        insights=insights, idata_baseline=idata,
        refit=False, neutral=NEUTRAL,
    )
    p_arg_new = result["p_away_win"]
    hdi_new = result["credible_interval_p_home_win"]
    delta_arg = p_arg_new - p_arg_base

    print("=" * 64)
    print("INSIGHT-ADJUSTED")
    print("=" * 64)
    print(f"  P({AWAY_TEAM} wins)               = {p_arg_new:.3f}  "
          f"(Δ vs baseline: {delta_arg:+.3f}, {delta_arg * 100:+.1f} pp)")
    print(f"  P({HOME_TEAM} wins)                  = {result['p_home_win']:.3f}  "
          f"(Δ {result['p_home_win'] - baseline['p_home_win']:+.3f})")
    print(f"  P(draw)                          = {result['p_draw']:.3f}")
    print(f"  80% HDI on P({HOME_TEAM} wins)       = "
          f"[{hdi_new[0]:.3f}, {hdi_new[1]:.3f}]  "
          f"(width Δ: {(hdi_new[1] - hdi_new[0]) - (hdi_base[1] - hdi_base[0]):+.3f})")
    if result["ess"] is not None:
        print(f"  Importance-sampling ESS          = {result['ess']:.0f}")
        if result["ess"] < 100:
            print(f"  ⚠ ESS below 100 — auto-refitted ({result['used_refit']=})")
    if result["used_refit"]:
        print("  (Result produced via refit, not IS)")
    print()

    print("=" * 64)
    print("PER-INSIGHT EFFECTS (ΔP(home_win) when applied alone via IS)")
    print("=" * 64)
    for eff in result["insight_effects"]:
        delta = eff["delta_p_home_win"]
        delta_str = "n/a (ESS too low)" if delta is None else f"{delta:+.3f}"
        print(f"  {eff['team']:>10s} | {eff['dimension']:<18s} | "
              f"{eff['direction']:<8s} {eff['magnitude']:<8s} "
              f"conf={eff['confidence']:.2f} | "
              f"Δ P({HOME_TEAM} wins) = {delta_str}  ESS={eff['ess']:.0f}")
        print(f"             rationale: {eff['rationale']}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
