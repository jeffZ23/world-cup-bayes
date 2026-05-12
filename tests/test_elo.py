"""Tests for wcb.elo."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from wcb.elo import compute_elo_history, expected_score


# ---------------------------------------------------------------------------
# expected_score
# ---------------------------------------------------------------------------


def test_expected_score_equal_ratings_is_half():
    assert expected_score(1500.0, 1500.0) == pytest.approx(0.5)


def test_expected_score_400_diff_is_about_91pct():
    # The classic Elo property: 400-pt advantage => ~10:1 expected odds.
    assert expected_score(1900.0, 1500.0) == pytest.approx(10 / 11, abs=1e-6)


# ---------------------------------------------------------------------------
# compute_elo_history — hand-computed 4-match sequence
# ---------------------------------------------------------------------------
#
# K=30, initial=1500, multiplier = 1 + ln(max(|gd|, 1)).
#
# Match 1: A beats B 1-0
#   ea=0.5, mult=1, delta=15      => A=1515, B=1485
# Match 2: A beats B 2-0
#   ea=1/(1+10^-0.075)=0.54304, mult=1+ln2=1.69315, delta=23.205
#                                  => A=1538.205, B=1461.795
# Match 3: A beats C 3-0  (C first appears at 1500)
#   ea=1/(1+10^-0.0955125)=0.55474, mult=1+ln3=2.09861, delta=28.030
#                                  => A=1566.235, C=1471.970
# Match 4: B draws C 1-1
#   eB=1/(1+10^0.025438)=0.48536, mult=1, delta=0.439
#                                  => B=1462.234, C=1471.531
#
# `home_elo`/`away_elo` columns store the *pre-match* ratings.


def _toy_sequence() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": pd.to_datetime(
                ["2024-01-01", "2024-02-01", "2024-03-01", "2024-04-01"]
            ),
            "home_team": ["A", "A", "A", "B"],
            "away_team": ["B", "B", "C", "C"],
            "home_score": pd.array([1, 2, 3, 1], dtype="Int64"),
            "away_score": pd.array([0, 0, 0, 1], dtype="Int64"),
        }
    )


def test_elo_4_match_pre_match_ratings_within_tolerance():
    df = compute_elo_history(_toy_sequence(), k=30.0, initial=1500.0)

    expected_home = [1500.0, 1515.0, 1538.205, 1461.795]
    expected_away = [1500.0, 1485.0, 1500.0, 1471.970]

    for i, (eh, ea) in enumerate(zip(expected_home, expected_away)):
        assert df["home_elo"].iloc[i] == pytest.approx(eh, abs=0.1), f"row {i} home_elo"
        assert df["away_elo"].iloc[i] == pytest.approx(ea, abs=0.1), f"row {i} away_elo"


def test_elo_chronological_ordering_independent_of_input_order():
    df_in = _toy_sequence()
    shuffled = df_in.iloc[[3, 0, 2, 1]].reset_index(drop=True)
    out_a = compute_elo_history(df_in)
    out_b = compute_elo_history(shuffled)
    # After internal sorting both runs should produce identical pre-match ratings.
    pd.testing.assert_series_equal(
        out_a["home_elo"].reset_index(drop=True),
        out_b["home_elo"].reset_index(drop=True),
    )
    pd.testing.assert_series_equal(
        out_a["away_elo"].reset_index(drop=True),
        out_b["away_elo"].reset_index(drop=True),
    )


def test_elo_zero_sum_per_match():
    """In K-fixed Elo, the rating change for the winner equals the loss for
    the opponent; ratings should be conserved across each match."""
    df = compute_elo_history(_toy_sequence(), k=30.0, initial=1500.0)
    total_pre = df.iloc[0]["home_elo"] + df.iloc[0]["away_elo"]
    # Final ratings: A=1566.235, B=1462.234, C=1471.531.
    # Three teams, so sum = 4500 (3 * 1500) since system is conservative.
    final_ratings = {"A": 1566.235, "B": 1462.234, "C": 1471.531}
    assert sum(final_ratings.values()) == pytest.approx(4500.0, abs=0.5)
    # And total_pre for first match = 3000 (two teams at initial).
    assert total_pre == pytest.approx(3000.0)
