"""Tests for wcb.data."""

from __future__ import annotations

import pandas as pd
import pytest

from wcb.data import (
    _is_competitive,
    _normalize_team,
    filter_for_modeling,
    load_matches,
    make_team_index,
    train_test_split_by_tournament,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _write_results_csv(dir_path, rows):
    """Write a small results.csv into dir_path mimicking the martj42 format."""
    cols = ["date", "home_team", "away_team", "home_score", "away_score",
            "tournament", "city", "country", "neutral"]
    df = pd.DataFrame(rows, columns=cols)
    df.to_csv(dir_path / "results.csv", index=False)


def _toy_matches() -> pd.DataFrame:
    """Hand-crafted match frame with the columns load_matches would produce."""
    return pd.DataFrame(
        {
            "date": pd.to_datetime(
                ["2010-01-01", "2010-06-01", "2014-06-15", "2018-06-15", "2022-11-21"]
            ),
            "home_team": ["A", "B", "A", "C", "A"],
            "away_team": ["B", "C", "C", "A", "B"],
            "home_score": pd.array([1, 0, 2, 1, 3], dtype="Int64"),
            "away_score": pd.array([0, 0, 1, 1, 0], dtype="Int64"),
            "tournament": [
                "Friendly",
                "FIFA World Cup qualification",
                "FIFA World Cup",
                "FIFA World Cup",
                "FIFA World Cup",
            ],
            "neutral": [False, False, True, True, True],
            "is_competitive": [False, True, True, True, True],
        }
    )


# ---------------------------------------------------------------------------
# load_matches
# ---------------------------------------------------------------------------


def test_load_matches_returns_nonempty_with_expected_columns(tmp_path):
    _write_results_csv(
        tmp_path,
        [
            ["1998-06-10", "Brazil", "Scotland", 2, 1, "FIFA World Cup", "Paris", "France", True],
            ["1998-06-14", "Italy", "Chile", 2, 2, "FIFA World Cup", "Bordeaux", "France", True],
            ["1999-03-27", "Brazil", "Argentina", 0, 0, "Friendly", "Rio", "Brazil", False],
        ],
    )
    df = load_matches(tmp_path)

    assert len(df) == 3
    assert list(df.columns) == [
        "date", "home_team", "away_team", "home_score", "away_score",
        "tournament", "neutral", "is_competitive",
    ]
    assert pd.api.types.is_datetime64_any_dtype(df["date"])
    assert df["home_score"].dtype == pd.Int64Dtype()
    assert df["away_score"].dtype == pd.Int64Dtype()
    assert df["neutral"].dtype == bool
    assert df["is_competitive"].dtype == bool


def test_load_matches_normalizes_team_renames(tmp_path):
    _write_results_csv(
        tmp_path,
        [
            ["2020-09-01", "Czech Republic", "Slovakia", 1, 3, "Nations League", "Prague", "Czech Republic", False],
            ["2022-09-01", "Türkiye", "Cabo Verde", 2, 1, "Friendly", "Istanbul", "Turkey", False],
        ],
    )
    df = load_matches(tmp_path)
    teams = set(df["home_team"]).union(df["away_team"])
    assert "Czechia" in teams and "Czech Republic" not in teams
    assert "Turkey" in teams and "Türkiye" not in teams
    assert "Cape Verde" in teams and "Cabo Verde" not in teams


# ---------------------------------------------------------------------------
# is_competitive flagging
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "tournament,expected",
    [
        ("Friendly", False),
        ("FIFA World Cup", True),
        ("FIFA World Cup qualification", True),
        ("UEFA Euro", True),
        ("UEFA Euro qualification", True),
        ("Copa America", True),
        ("Africa Cup of Nations", True),
        ("AFC Asian Cup qualification", True),
        ("UEFA Nations League", True),
        ("Confederations Cup", True),
        ("OFC Nations Cup", False),  # not in spec keyword list
        ("Kirin Cup", False),
        (None, False),
    ],
)
def test_is_competitive_flagging(tournament, expected):
    assert _is_competitive(tournament) is expected


# ---------------------------------------------------------------------------
# filter_for_modeling
# ---------------------------------------------------------------------------


def test_filter_drops_teams_below_min_matches():
    # 6 matches: A and B each appear in 6, C only in 1. C should be dropped.
    df = pd.DataFrame(
        {
            "date": pd.to_datetime([
                "2020-01-01", "2020-02-01", "2020-03-01",
                "2020-04-01", "2020-05-01", "2020-06-01",
            ]),
            "home_team": ["A", "A", "A", "A", "A", "C"],
            "away_team": ["B", "B", "B", "B", "B", "B"],
            "home_score": pd.array([1, 1, 1, 1, 1, 1], dtype="Int64"),
            "away_score": pd.array([0, 0, 0, 0, 0, 0], dtype="Int64"),
        }
    )
    out = filter_for_modeling(df, "2020-01-01", "2020-12-31", min_matches=5)
    teams = set(out["home_team"]).union(out["away_team"])
    assert teams == {"A", "B"}
    assert len(out) == 5  # the C-vs-B row is dropped


def test_filter_respects_date_window():
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(["2009-12-31", "2010-01-01", "2022-11-19", "2022-11-20"]),
            "home_team": ["A", "A", "A", "A"],
            "away_team": ["B", "B", "B", "B"],
            "home_score": pd.array([1, 1, 1, 1], dtype="Int64"),
            "away_score": pd.array([0, 0, 0, 0], dtype="Int64"),
        }
    )
    out = filter_for_modeling(df, "2010-01-01", "2022-11-19", min_matches=1)
    assert list(out["date"].dt.strftime("%Y-%m-%d")) == ["2010-01-01", "2022-11-19"]


def test_filter_drops_na_scores():
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(["2020-01-01", "2020-02-01"]),
            "home_team": ["A", "A"],
            "away_team": ["B", "B"],
            "home_score": pd.array([1, pd.NA], dtype="Int64"),
            "away_score": pd.array([0, 0], dtype="Int64"),
        }
    )
    out = filter_for_modeling(df, "2019-01-01", "2021-01-01", min_matches=1)
    assert len(out) == 1


# ---------------------------------------------------------------------------
# make_team_index
# ---------------------------------------------------------------------------


def test_team_index_is_bijective():
    df = _toy_matches()
    out, mapping = make_team_index(df)

    # Bijective: every team appears, indices are 0..n-1, no duplicates.
    teams = sorted(set(df["home_team"]).union(df["away_team"]))
    assert set(mapping.keys()) == set(teams)
    assert sorted(mapping.values()) == list(range(len(teams)))

    # Round-trip: idx columns recover the team name.
    inv = {v: k for k, v in mapping.items()}
    assert all(inv[i] == t for i, t in zip(out["home_idx"], out["home_team"]))
    assert all(inv[i] == t for i, t in zip(out["away_idx"], out["away_team"]))


# ---------------------------------------------------------------------------
# train_test_split_by_tournament
# ---------------------------------------------------------------------------


def test_split_holds_out_named_tournament_year():
    df = _toy_matches()
    train, test = train_test_split_by_tournament(df, "FIFA World Cup", 2022)

    # Test set: only the 2022 WC matches.
    assert (test["tournament"] == "FIFA World Cup").all()
    assert (test["date"].dt.year == 2022).all()
    assert len(test) == 1

    # Train set: strictly before the first test-set date.
    assert train["date"].max() < test["date"].min()


def test_split_raises_when_no_matches_match():
    df = _toy_matches()
    with pytest.raises(ValueError):
        train_test_split_by_tournament(df, "FIFA World Cup", 1990)


# ---------------------------------------------------------------------------
# normalization helper
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw,canonical",
    [
        ("Czech Republic", "Czechia"),
        ("Türkiye", "Turkey"),
        ("Cabo Verde", "Cape Verde"),
        ("Côte d'Ivoire", "Ivory Coast"),
        ("Brazil", "Brazil"),  # untouched
    ],
)
def test_team_normalization(raw, canonical):
    assert _normalize_team(raw) == canonical
