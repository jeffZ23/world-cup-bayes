"""Tests for wcb.model. The `fitted_synth` fixture is in tests/conftest.py."""

from __future__ import annotations

import pytest

from wcb.model import predict_match, summarize_team_strengths


def test_fit_recovers_team_strength_ordering(fitted_synth):
    _, team_index, true_order, idata = fitted_synth
    summary = summarize_team_strengths(idata, team_index)
    assert summary["team"].tolist() == true_order, (
        f"Recovered ordering {summary['team'].tolist()!r} != true {true_order!r}"
    )


def test_predict_match_probabilities_sum_to_one(fitted_synth):
    _, team_index, _, idata = fitted_synth
    out = predict_match(idata, team_index, "A", "C", max_goals=8)
    total = out["p_home_win"] + out["p_draw"] + out["p_away_win"]
    assert total == pytest.approx(1.0, abs=1e-6)


def test_predict_match_scoreline_matrix_sums_to_one(fitted_synth):
    _, team_index, _, idata = fitted_synth
    out = predict_match(idata, team_index, "A", "C", max_goals=8)
    assert out["scoreline_matrix"].shape == (9, 9)
    assert out["scoreline_matrix"].sum() == pytest.approx(1.0, abs=1e-6)


def test_predict_match_hdi_brackets_mean(fitted_synth):
    _, team_index, _, idata = fitted_synth
    out = predict_match(idata, team_index, "A", "C", max_goals=8)
    low, high = out["credible_interval_p_home_win"]
    assert low <= out["p_home_win"] <= high


def test_summarize_team_strengths_hdi_brackets_mean(fitted_synth):
    _, team_index, _, idata = fitted_synth
    summary = summarize_team_strengths(idata, team_index)
    assert (summary["att_hdi_low"] <= summary["att_mean"]).all()
    assert (summary["att_mean"] <= summary["att_hdi_high"]).all()
    assert (summary["def_hdi_low"] <= summary["def_mean"]).all()
    assert (summary["def_mean"] <= summary["def_hdi_high"]).all()


def test_predict_match_neutral_kwarg_changes_result(fitted_synth):
    """Neutral=True suppresses home_adv → p_home_win should drop."""
    _, team_index, _, idata = fitted_synth
    home_venue = predict_match(idata, team_index, "A", "B", neutral=False)
    neutral_venue = predict_match(idata, team_index, "A", "B", neutral=True)
    assert neutral_venue["p_home_win"] < home_venue["p_home_win"]
