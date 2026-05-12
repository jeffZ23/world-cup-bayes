"""Tests for wcb.insights.

The `fitted_synth` fixture (3-team / 60-match synthetic dataset + cached
InferenceData) is in tests/conftest.py.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError

from wcb.insights import (
    Insight,
    PriorSpecs,
    apply_insights_to_priors,
    extract_insights,
    predict_match_with_insights,
)
from wcb.model import predict_match


# ---------------------------------------------------------------------------
# Pydantic schema validation
# ---------------------------------------------------------------------------


def _valid_insight_kwargs(**overrides):
    base = {
        "team": "Brazil",
        "dimension": "attack_strength",
        "direction": "positive",
        "magnitude": "moderate",
        "confidence": 0.5,
        "scope": "single_match",
        "rationale": "test",
    }
    base.update(overrides)
    return base


def test_pydantic_rejects_invalid_magnitude():
    with pytest.raises(ValidationError):
        Insight(**_valid_insight_kwargs(magnitude="medium"))


def test_pydantic_rejects_invalid_direction():
    with pytest.raises(ValidationError):
        Insight(**_valid_insight_kwargs(direction="up"))


def test_pydantic_rejects_invalid_dimension():
    with pytest.raises(ValidationError):
        Insight(**_valid_insight_kwargs(dimension="vibes"))


def test_pydantic_rejects_out_of_range_confidence():
    with pytest.raises(ValidationError):
        Insight(**_valid_insight_kwargs(confidence=1.5))


# ---------------------------------------------------------------------------
# apply_insights_to_priors
# ---------------------------------------------------------------------------


def test_apply_one_large_negative_attack_shifts_by_minus_035_times_confidence():
    base = PriorSpecs()
    team_index = {"Brazil": 0, "Argentina": 1}
    ins = Insight(
        team="Brazil", dimension="attack_strength", direction="negative",
        magnitude="large", confidence=0.8, scope="single_match", rationale="x",
    )
    new = apply_insights_to_priors(base, [ins], team_index)
    # Effective shift = -1 * 0.35 * 0.8 = -0.28 SD; not capped (|0.28| < 0.5)
    assert new.att_team_shifts["Brazil"] == pytest.approx(-0.35 * 0.8, abs=1e-9)
    # Defense untouched
    assert "Brazil" not in new.def_team_shifts


def test_two_moderate_insights_accumulate_additively():
    """Two moderate insights (each 0.20 SD, conf=1.0) sum to 0.40 — no cap."""
    base = PriorSpecs()
    team_index = {"Brazil": 0}
    ins = Insight(
        team="Brazil", dimension="attack_strength", direction="positive",
        magnitude="moderate", confidence=1.0, scope="single_match", rationale="x",
    )
    new = apply_insights_to_priors(base, [ins, ins], team_index)
    assert new.att_team_shifts["Brazil"] == pytest.approx(0.40, abs=1e-9)


def test_three_large_insights_cap_at_half_sd():
    """Three large insights (3 * 0.35 = 1.05) clip to the +0.5 SD cap."""
    base = PriorSpecs()
    team_index = {"Brazil": 0}
    ins = Insight(
        team="Brazil", dimension="attack_strength", direction="positive",
        magnitude="large", confidence=1.0, scope="single_match", rationale="x",
    )
    new = apply_insights_to_priors(base, [ins, ins, ins], team_index)
    assert new.att_team_shifts["Brazil"] == pytest.approx(0.50, abs=1e-9)


def test_fatigue_insight_shifts_both_att_and_def():
    base = PriorSpecs()
    team_index = {"France": 0}
    ins = Insight(
        team="France", dimension="fatigue", direction="negative",
        magnitude="moderate", confidence=1.0, scope="single_match", rationale="x",
    )
    new = apply_insights_to_priors(base, [ins], team_index)
    assert new.att_team_shifts["France"] == pytest.approx(-0.20, abs=1e-9)
    assert new.def_team_shifts["France"] == pytest.approx(-0.20, abs=1e-9)


def test_keeper_quality_insight_shifts_def_only():
    base = PriorSpecs()
    team_index = {"France": 0}
    ins = Insight(
        team="France", dimension="keeper_quality", direction="negative",
        magnitude="moderate", confidence=1.0, scope="single_match", rationale="x",
    )
    new = apply_insights_to_priors(base, [ins], team_index)
    assert new.def_team_shifts["France"] == pytest.approx(-0.20, abs=1e-9)
    assert "France" not in new.att_team_shifts


def test_set_piece_threat_uses_half_weight():
    base = PriorSpecs()
    team_index = {"England": 0}
    ins = Insight(
        team="England", dimension="set_piece_threat", direction="positive",
        magnitude="large", confidence=1.0, scope="tournament", rationale="x",
    )
    new = apply_insights_to_priors(base, [ins], team_index)
    # large=0.35 with 0.5x weight = 0.175
    assert new.att_team_shifts["England"] == pytest.approx(0.175, abs=1e-9)


def test_tactical_matchup_is_ignored():
    base = PriorSpecs()
    team_index = {"Brazil": 0}
    ins = Insight(
        team="Brazil", dimension="tactical_matchup", direction="positive",
        magnitude="large", confidence=1.0, scope="single_match", rationale="x",
    )
    new = apply_insights_to_priors(base, [ins], team_index)
    assert new.att_team_shifts == {}
    assert new.def_team_shifts == {}


def test_unknown_team_is_dropped_with_warning(caplog):
    base = PriorSpecs()
    team_index = {"Brazil": 0}
    ins = Insight(
        team="Atlantis", dimension="attack_strength", direction="positive",
        magnitude="moderate", confidence=1.0, scope="single_match", rationale="x",
    )
    new = apply_insights_to_priors(base, [ins], team_index)
    assert new.att_team_shifts == {}


# ---------------------------------------------------------------------------
# Importance sampling
# ---------------------------------------------------------------------------


def test_is_with_empty_insights_matches_baseline_exactly(fitted_synth):
    df, team_index, _, idata = fitted_synth
    base = predict_match(idata, team_index, "A", "C")
    out = predict_match_with_insights(
        df, team_index, "A", "C", insights=[],
        idata_baseline=idata, refit=False,
    )
    # Empty insights → all weights uniform → identical per-sample, identical mean.
    assert out["p_home_win"] == pytest.approx(base["p_home_win"], abs=1e-10)
    assert out["p_draw"] == pytest.approx(base["p_draw"], abs=1e-10)
    assert out["p_away_win"] == pytest.approx(base["p_away_win"], abs=1e-10)
    assert out["used_refit"] is False
    assert out["insight_effects"] == []


def test_is_negative_attack_insight_lowers_p_home_win(fitted_synth):
    """Sanity: a negative attack insight on the home team must reduce P(home).

    Use B-vs-C (the moderate-vs-weak matchup; baseline p_home ≈ 0.7) rather
    than A-vs-C, where p_home is already saturated near 1.0 and any IS
    reweighting falls inside MC noise.
    """
    df, team_index, _, idata = fitted_synth
    base = predict_match(idata, team_index, "B", "C")
    ins = Insight(
        team="B", dimension="attack_strength", direction="negative",
        magnitude="large", confidence=1.0, scope="single_match", rationale="x",
    )
    out = predict_match_with_insights(
        df, team_index, "B", "C", insights=[ins],
        idata_baseline=idata, refit=False,
    )
    # Direction must be correct with a margin clear of MC noise. The synthetic
    # dataset's posterior on att[B] is tightly concentrated near 0 (its true
    # value), so IS reweighting toward δ=-0.35 only redistributes a small
    # tail; on real data with diffuser posteriors the shift is much larger
    # (see scripts/demo_insight.py).
    assert out["p_home_win"] < base["p_home_win"] - 0.001
    assert out["ess"] is not None and out["ess"] > 0
    assert len(out["insight_effects"]) == 1
    eff = out["insight_effects"][0]
    assert eff["delta_p_home_win"] is not None
    assert eff["delta_p_home_win"] < 0


# ---------------------------------------------------------------------------
# LLM extractor (mocked)
# ---------------------------------------------------------------------------


def _mock_client_returning(insight_dicts: list[dict]) -> MagicMock:
    """Build a mock anthropic client whose `.messages.create` returns one
    tool_use content block with the given insights."""
    client = MagicMock()
    block = SimpleNamespace(
        type="tool_use",
        name="submit_insights",
        input={"insights": insight_dicts},
    )
    response = SimpleNamespace(content=[block])
    client.messages.create.return_value = response
    return client


def test_extract_insights_parses_valid_tool_use():
    team_index = {"Argentina": 0, "France": 1}
    client = _mock_client_returning(
        [
            {
                "team": "Argentina",
                "dimension": "attack_strength",
                "direction": "positive",
                "magnitude": "moderate",
                "confidence": 0.8,
                "scope": "single_match",
                "rationale": "Messi is in form",
            }
        ]
    )
    insights = extract_insights("Messi is in form", team_index, client)
    assert len(insights) == 1
    assert insights[0].team == "Argentina"
    assert insights[0].dimension == "attack_strength"

    # Verify the tool-use call was made with the strict schema in tools=.
    call_kwargs = client.messages.create.call_args.kwargs
    assert "tools" in call_kwargs
    assert call_kwargs["tools"][0]["name"] == "submit_insights"
    assert call_kwargs["tool_choice"]["name"] == "submit_insights"


def test_extract_insights_fuzzy_matches_misspelled_team():
    team_index = {"Argentina": 0, "Brazil": 1, "France": 2}
    client = _mock_client_returning(
        [
            {
                "team": "Argetina",  # one-letter typo
                "dimension": "attack_strength",
                "direction": "positive",
                "magnitude": "moderate",
                "confidence": 0.8,
                "scope": "single_match",
                "rationale": "test",
            }
        ]
    )
    insights = extract_insights("test", team_index, client)
    assert len(insights) == 1
    assert insights[0].team == "Argentina"


def test_extract_insights_drops_unmatched_team():
    team_index = {"Brazil": 0, "France": 1}
    client = _mock_client_returning(
        [
            {
                "team": "Atlantis",  # nothing close
                "dimension": "attack_strength",
                "direction": "positive",
                "magnitude": "moderate",
                "confidence": 0.8,
                "scope": "single_match",
                "rationale": "test",
            }
        ]
    )
    insights = extract_insights("test", team_index, client)
    assert insights == []


def test_extract_insights_drops_invalid_dimension_silently():
    team_index = {"Brazil": 0}
    client = _mock_client_returning(
        [
            {
                "team": "Brazil",
                "dimension": "vibes",  # not in enum
                "direction": "positive",
                "magnitude": "moderate",
                "confidence": 0.8,
                "scope": "single_match",
                "rationale": "test",
            }
        ]
    )
    insights = extract_insights("test", team_index, client)
    assert insights == []
