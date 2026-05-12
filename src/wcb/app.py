"""Streamlit demo for the worldcup-bayes hierarchical model + insight layer.

Run:
    bash scripts/run_app.sh
    # or directly:
    uv run streamlit run src/wcb/app.py

Single-page UI:
    Sidebar  : home / away dropdowns + neutral-venue toggle
    Baseline : W/D/L probability cards, expected goals, 80% HDI on P(home),
               scoreline heatmap (max_goals=6 for readability)
    Insights : free-text box → Claude tool-use extraction → deletable rows
               → Apply button
    Updated  : same components as baseline with delta arrows; expander
               showing per-insight contribution to ΔP(home_win)
    Footer   : calibration callout
"""

from __future__ import annotations

import os
from pathlib import Path

import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from wcb.data import filter_for_modeling, load_matches, make_team_index
from wcb.insights import (
    Insight,
    extract_insights,
    predict_match_with_insights,
)
from wcb.model import predict_match


REPO_ROOT = Path(__file__).resolve().parent.parent.parent
RAW = REPO_ROOT / "data" / "raw"
CACHE = REPO_ROOT / "data" / "processed" / "baseline_idata.nc"
HEATMAP_MAX_GOALS = 6
DEFAULT_HOME = "France"
DEFAULT_AWAY = "Argentina"


# ---------------------------------------------------------------------------
# Loading (one-shot, cached for the lifetime of the server process)
# ---------------------------------------------------------------------------


@st.cache_resource(show_spinner="Loading model and team index…")
def load_artifacts():
    """Load baseline InferenceData + the matches frame + team index."""
    if not CACHE.exists():
        raise FileNotFoundError(
            f"Baseline cache {CACHE} not found. "
            "Run notebooks/02_baseline_fit.ipynb first to produce it."
        )
    raw = load_matches(RAW)
    comp = raw[raw["is_competitive"]].copy()
    df = filter_for_modeling(comp, "2010-01-01", "2022-11-19", min_matches=15)
    df, team_index = make_team_index(df)
    idata = az.from_netcdf(CACHE)
    return df, team_index, idata


# ---------------------------------------------------------------------------
# Anthropic client (cached if API key is present)
# ---------------------------------------------------------------------------


@st.cache_resource
def get_anthropic_client():
    if not os.environ.get("ANTHROPIC_API_KEY"):
        return None
    try:
        import anthropic
        return anthropic.Anthropic()
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------


def render_scoreline_heatmap(
    matrix: np.ndarray, home_team: str, away_team: str, title: str
) -> None:
    """Render a (G, G) scoreline matrix as a matplotlib heatmap, 0..G-1 goals."""
    G = HEATMAP_MAX_GOALS + 1
    m = matrix[:G, :G].copy()
    # Renormalise after truncation so the heatmap sums to 1 within the visible grid.
    m = m / m.sum()

    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    im = ax.imshow(m, cmap="Blues", origin="upper", aspect="equal")
    ax.set_xticks(range(G))
    ax.set_yticks(range(G))
    ax.set_xlabel(f"{away_team} goals")
    ax.set_ylabel(f"{home_team} goals")
    ax.set_title(title)
    vmax = float(m.max())
    for i in range(G):
        for j in range(G):
            color = "white" if m[i, j] > 0.5 * vmax else "black"
            ax.text(
                j, i, f"{m[i, j]:.2f}",
                ha="center", va="center", color=color, fontsize=8,
            )
    fig.colorbar(im, ax=ax, label="P(scoreline)")
    fig.tight_layout()
    st.pyplot(fig, clear_figure=True)


def render_probability_cards(
    p_home: float, p_draw: float, p_away: float,
    home_team: str, away_team: str,
    deltas: tuple[float, float, float] | None = None,
) -> None:
    cols = st.columns(3)
    if deltas is None:
        deltas = (None, None, None)
    labels = [f"{home_team} wins", "Draw", f"{away_team} wins"]
    values = [p_home, p_draw, p_away]
    for col, label, value, delta in zip(cols, labels, values, deltas):
        with col:
            kwargs = {"label": label, "value": f"{value:.3f}"}
            if delta is not None:
                kwargs["delta"] = f"{delta:+.3f}"
            st.metric(**kwargs)
            st.progress(min(max(value, 0.0), 1.0))


# ---------------------------------------------------------------------------
# Insight session-state helpers
# ---------------------------------------------------------------------------


_SS_INSIGHTS = "extracted_insights"
_SS_UPDATED = "updated_result"
_SS_LAST_KEY = "last_matchup_key"


def _reset_for_new_matchup(key: tuple) -> None:
    """If the matchup or neutral toggle changed, clear insights + updated state."""
    if st.session_state.get(_SS_LAST_KEY) != key:
        st.session_state[_SS_LAST_KEY] = key
        st.session_state[_SS_INSIGHTS] = []
        st.session_state[_SS_UPDATED] = None


def _clear_updated() -> None:
    st.session_state[_SS_UPDATED] = None


# ---------------------------------------------------------------------------
# Main app
# ---------------------------------------------------------------------------


def main() -> None:
    st.set_page_config(
        page_title="World Cup Bayes",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.title("⚽ World Cup Bayes")
    st.caption(
        "Bayesian hierarchical bivariate Poisson with Dixon-Coles + "
        "LLM-extracted insight priors."
    )

    df, team_index, idata = load_artifacts()
    teams = sorted(team_index.keys())

    # ------------------------------------------------------------------
    # Sidebar — matchup picker
    # ------------------------------------------------------------------
    with st.sidebar:
        st.header("Matchup")
        home_team = st.selectbox(
            "Home team", teams,
            index=teams.index(DEFAULT_HOME) if DEFAULT_HOME in teams else 0,
        )
        away_team = st.selectbox(
            "Away team", teams,
            index=teams.index(DEFAULT_AWAY) if DEFAULT_AWAY in teams else 1,
        )
        neutral = st.toggle(
            "Neutral venue", value=True,
            help=(
                "When on, the global home-advantage parameter γ is "
                "suppressed (per the model spec)."
            ),
        )
        if home_team == away_team:
            st.warning("Pick two different teams.")
            st.stop()
        st.divider()
        st.caption(f"**{len(team_index)}** teams in index, "
                   f"**{len(df):,}** competitive training matches "
                   f"(2010 → 2022-11-19).")
        client = get_anthropic_client()
        st.caption(
            "🟢 Anthropic key detected — insights extracted via Claude."
            if client is not None
            else "⚪ No `ANTHROPIC_API_KEY` set — submitted text becomes a "
                 "single fallback Insight."
        )

    _reset_for_new_matchup((home_team, away_team, neutral))

    # ------------------------------------------------------------------
    # Baseline
    # ------------------------------------------------------------------
    st.subheader("Baseline prediction")
    baseline = predict_match(
        idata, team_index, home_team, away_team,
        max_goals=8, neutral=neutral,
    )
    render_probability_cards(
        baseline["p_home_win"], baseline["p_draw"], baseline["p_away_win"],
        home_team, away_team,
    )

    cols = st.columns(2)
    with cols[0]:
        st.markdown(
            f"**Expected goals** &nbsp; "
            f"{home_team} `{baseline['expected_home_goals']:.2f}` "
            f"– `{baseline['expected_away_goals']:.2f}` {away_team}"
        )
    with cols[1]:
        lo, hi = baseline["credible_interval_p_home_win"]
        st.markdown(
            f"**80 % HDI on P({home_team} wins)** &nbsp; "
            f"`[{lo:.3f}, {hi:.3f}]` (width `{hi - lo:.3f}`)"
        )

    render_scoreline_heatmap(
        baseline["scoreline_matrix"], home_team, away_team,
        title=f"Baseline scoreline P (max {HEATMAP_MAX_GOALS} goals)",
    )

    # ------------------------------------------------------------------
    # Insight input
    # ------------------------------------------------------------------
    st.divider()
    st.subheader("Add insights")
    st.caption(
        "Type free-text observations; we'll extract structured insights via "
        "Claude tool-use (or a no-LLM fallback). Review and delete any rows "
        "you disagree with, then click **Apply insights**."
    )

    with st.form("insight_form", clear_on_submit=True):
        insight_text = st.text_area(
            "Free-text insight",
            placeholder="e.g. France's midfield is exhausted after extra time in the semifinal",
            height=80,
        )
        submitted = st.form_submit_button("Submit", type="secondary")

    if submitted and insight_text.strip():
        if client is not None:
            try:
                new_insights = extract_insights(insight_text, team_index, client)
            except Exception as e:
                st.error(f"Claude call failed ({type(e).__name__}: {e}); "
                         f"using fallback heuristic.")
                new_insights = [_fallback_insight(insight_text)]
        else:
            new_insights = [_fallback_insight(insight_text)]
        if not new_insights:
            st.warning("No actionable insight extracted from that text.")
        else:
            st.session_state[_SS_INSIGHTS].extend(new_insights)
            _clear_updated()

    # Render insight rows with per-row delete buttons.
    insights = st.session_state.get(_SS_INSIGHTS, [])
    if insights:
        st.markdown("**Extracted insights** (click 🗑 to drop a row):")
        header = st.columns([2, 2, 2, 2, 1, 4, 1])
        for col, name in zip(header, ["Team", "Dimension", "Direction",
                                       "Magnitude", "Conf", "Rationale", ""]):
            col.markdown(f"**{name}**")
        for i, ins in enumerate(insights):
            row = st.columns([2, 2, 2, 2, 1, 4, 1])
            row[0].write(ins.team)
            row[1].write(ins.dimension)
            row[2].write(ins.direction)
            row[3].write(ins.magnitude)
            row[4].write(f"{ins.confidence:.2f}")
            row[5].write(ins.rationale)
            if row[6].button("🗑", key=f"del_{i}"):
                del st.session_state[_SS_INSIGHTS][i]
                _clear_updated()
                st.rerun()

        apply_clicked = st.button("Apply insights", type="primary")
        if apply_clicked:
            with st.spinner("Reweighting posterior via importance sampling…"):
                st.session_state[_SS_UPDATED] = predict_match_with_insights(
                    df, team_index, home_team, away_team,
                    insights=list(insights),
                    idata_baseline=idata,
                    refit=False, neutral=neutral,
                )
    else:
        st.info("No insights yet. Submit some text above.")

    # ------------------------------------------------------------------
    # Updated prediction
    # ------------------------------------------------------------------
    updated = st.session_state.get(_SS_UPDATED)
    if updated is not None:
        st.divider()
        st.subheader("Updated prediction")
        deltas = (
            updated["p_home_win"] - baseline["p_home_win"],
            updated["p_draw"] - baseline["p_draw"],
            updated["p_away_win"] - baseline["p_away_win"],
        )
        render_probability_cards(
            updated["p_home_win"], updated["p_draw"], updated["p_away_win"],
            home_team, away_team, deltas=deltas,
        )

        cols = st.columns(2)
        with cols[0]:
            st.markdown(
                f"**Expected goals** &nbsp; "
                f"{home_team} `{updated['expected_home_goals']:.2f}` "
                f"(Δ `{updated['expected_home_goals'] - baseline['expected_home_goals']:+.2f}`) "
                f"– `{updated['expected_away_goals']:.2f}` "
                f"(Δ `{updated['expected_away_goals'] - baseline['expected_away_goals']:+.2f}`) "
                f"{away_team}"
            )
        with cols[1]:
            lo_b, hi_b = baseline["credible_interval_p_home_win"]
            lo_n, hi_n = updated["credible_interval_p_home_win"]
            st.markdown(
                f"**80 % HDI on P({home_team} wins)** &nbsp; "
                f"`[{lo_n:.3f}, {hi_n:.3f}]` "
                f"(width Δ `{(hi_n - lo_n) - (hi_b - lo_b):+.3f}`)"
            )
            ess = updated.get("ess")
            if ess is not None:
                badge = "🟢" if ess >= 100 else "🟡"
                st.caption(f"{badge} Importance-sampling ESS = `{ess:,.0f}`"
                           + ("  (auto-refit triggered)" if updated.get("used_refit") else ""))

        render_scoreline_heatmap(
            updated["scoreline_matrix"], home_team, away_team,
            title=f"Updated scoreline P (max {HEATMAP_MAX_GOALS} goals)",
        )

        with st.expander("Per-insight contribution to ΔP(home_win)"):
            rows = []
            for eff in updated["insight_effects"]:
                d = eff["delta_p_home_win"]
                rows.append(
                    {
                        "team": eff["team"],
                        "dimension": eff["dimension"],
                        "dir": eff["direction"],
                        "mag": eff["magnitude"],
                        "conf": eff["confidence"],
                        "ESS": int(eff["ess"]),
                        "ΔP(home_win)": "n/a" if d is None else f"{d:+.4f}",
                        "rationale": eff["rationale"],
                    }
                )
            st.dataframe(
                pd.DataFrame(rows),
                hide_index=True,
                use_container_width=True,
            )

    # ------------------------------------------------------------------
    # Footer
    # ------------------------------------------------------------------
    st.divider()
    st.caption(
        "**About the credible intervals.** The 80 % HDI is the *posterior* "
        "uncertainty over the probability of a home win — a measure of how "
        "much the model itself is unsure, given the data and priors. It is "
        "not a betting guarantee, a calibration claim, or a hedging band. "
        "On the 2022 World Cup the model's RPS is **0.243** (uniform 0.239), "
        "so calibration is already weak before any insights are added; treat "
        "displayed numbers as ordinal hints, not market prices."
    )


def _fallback_insight(text: str) -> Insight:
    """Heuristic-free fallback when the LLM is unavailable.

    We don't try to parse the text. We just wrap it as a single
    moderate-confidence "fatigue / negative" insight on the *home* team —
    the most common kind of insight a user types in this demo and the only
    direction that's safe to assume without an LLM. Users can delete it if
    inappropriate before clicking Apply.
    """
    return Insight(
        team=DEFAULT_HOME,  # the user can delete and re-submit if wrong
        dimension="fatigue",
        direction="negative",
        magnitude="moderate",
        confidence=0.6,
        scope="single_match",
        rationale=text.strip()[:200],
    )


if __name__ == "__main__":
    main()
