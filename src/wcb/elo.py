"""Elo rating computation for international teams.

Used to produce a pre-match prior shift on team strength in the PyMC model
(Suzuki et al. 2010 FIFA-rating-as-prior approach).

Modeling choices and tradeoffs:
- Standard Elo expected score with K=30 default. K is the only knob the
  caller is expected to tune; 30 is a moderate value commonly used for
  international football (FIFA's own World Football Ranking uses an
  importance-weighted K up to 60 for World Cup matches).
- Goal-difference multiplier `1 + ln(max(|gd|, 1))` per the phase-1 spec.
  This dampens but does not cap the influence of blowouts.
- No home-advantage adjustment in the Elo update. The hierarchical Bayesian
  model carries its own home-advantage term, and Elo here is only a *prior*
  shift, so a small home bias in ratings is acceptable. If we later observe
  rating drift correlated with home/away balance, revisit this.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


def expected_score(rating_a: float, rating_b: float) -> float:
    """Standard Elo expected score for A in an A-vs-B match."""
    return 1.0 / (1.0 + 10.0 ** ((rating_b - rating_a) / 400.0))


def _gd_multiplier(home_score: int, away_score: int) -> float:
    gd = abs(int(home_score) - int(away_score))
    return 1.0 + math.log(max(gd, 1))


def compute_elo_history(
    matches: pd.DataFrame,
    k: float = 30.0,
    initial: float = 1500.0,
) -> pd.DataFrame:
    """Compute pre-match Elo ratings for both sides, in chronological order.

    Returns the input frame (sorted by date) with two new columns:
        home_elo : home team's rating *before* the match
        away_elo : away team's rating *before* the match

    The internal rating dictionary starts every team at `initial` on first
    appearance. Matches with missing scores contribute their pre-match
    ratings to the output but do not update the rating table.
    """
    df = matches.sort_values("date", kind="mergesort").reset_index(drop=True).copy()
    n = len(df)

    home = df["home_team"].to_numpy()
    away = df["away_team"].to_numpy()
    hs = df["home_score"].to_numpy()
    as_ = df["away_score"].to_numpy()

    ratings: dict[str, float] = {}
    home_elo = np.empty(n, dtype=np.float64)
    away_elo = np.empty(n, dtype=np.float64)

    for i in range(n):
        ht, at = home[i], away[i]
        ra = ratings.get(ht, initial)
        rb = ratings.get(at, initial)
        home_elo[i] = ra
        away_elo[i] = rb

        h, a = hs[i], as_[i]
        if pd.isna(h) or pd.isna(a):
            continue

        if h > a:
            sa = 1.0
        elif h < a:
            sa = 0.0
        else:
            sa = 0.5
        sb = 1.0 - sa

        ea = 1.0 / (1.0 + 10.0 ** ((rb - ra) / 400.0))
        eb = 1.0 - ea
        mult = _gd_multiplier(h, a)

        ratings[ht] = ra + k * mult * (sa - ea)
        ratings[at] = rb + k * mult * (sb - eb)

    df["home_elo"] = home_elo
    df["away_elo"] = away_elo
    return df
