"""Shared pytest fixtures.

`fitted_synth` is session-scoped so the PyMC compile + sample cost is paid
once per test run rather than per file. Tests in test_model.py and
test_insights.py both use it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from wcb.data import make_team_index
from wcb.model import build_model, fit


def _synthetic_dataset(rng: np.random.Generator):
    """3 teams, 60 matches drawn from a Baio-Blangiardo generative model.

    True parameters (chosen for clear strength separation; small N requires
    big att-Δ between neighbours and ≥10 matches per ordered pair to make
    the recovery test reliable in a short MCMC run):

        μ = 0.0, γ = 0.3
        att_A = +1.0, att_B = 0.0, att_C = -1.0
        def_A = +0.5, def_B = 0.0, def_C = -0.5   (higher → better defense)
    Strength (att - def) order:  A > B > C.
    """
    teams = ["A", "B", "C"]
    mu, home_adv = 0.0, 0.3
    att = {"A": 1.0, "B": 0.0, "C": -1.0}
    defe = {"A": 0.5, "B": 0.0, "C": -0.5}

    pairs = [(h, a) for h in teams for a in teams if h != a]
    base_date = pd.Timestamp("2024-01-01")

    rows = []
    for i, (h, a) in enumerate(pairs * 10):  # 60 matches
        log_lh = mu + home_adv + att[h] - defe[a]
        log_la = mu + att[a] - defe[h]
        rows.append(
            {
                "date": base_date + pd.Timedelta(days=i),
                "home_team": h,
                "away_team": a,
                "home_score": int(rng.poisson(np.exp(log_lh))),
                "away_score": int(rng.poisson(np.exp(log_la))),
                "neutral": False,
            }
        )

    df = pd.DataFrame(rows)
    df["home_score"] = df["home_score"].astype("Int64")
    df["away_score"] = df["away_score"].astype("Int64")
    df, team_index = make_team_index(df)
    return df, team_index, teams


@pytest.fixture(scope="session")
def fitted_synth():
    """(df, team_index, true_strength_order, idata)."""
    rng = np.random.default_rng(42)
    df, team_index, true_order = _synthetic_dataset(rng)
    model = build_model(df, n_teams=len(team_index), xi=0.0)
    idata = fit(model, draws=500, tune=500, chains=2, target_accept=0.95, seed=42)
    return df, team_index, true_order, idata
