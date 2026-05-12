"""Baio-Blangiardo bivariate Poisson with Dixon-Coles tau and exponential time decay.

Model spec (locked in CLAUDE.md → "Match-rate equations"):

    log λ_home,m = μ + γ · (1 - neutral_m) + att[h_m] - def[a_m]
    log λ_away,m = μ +                       att[a_m] - def[h_m]
    home_goals_m ~ Poisson(λ_home,m)
    away_goals_m ~ Poisson(λ_away,m)

with Dixon-Coles τ correction on the joint pmf at low scorelines:

    τ(0,0) = 1 - λ_h · λ_a · ρ
    τ(0,1) = 1 + λ_h · ρ
    τ(1,0) = 1 + λ_a · ρ
    τ(1,1) = 1 - ρ
    τ(*,*) = 1   otherwise

and exponential time-decay weights w_m = exp(-ξ · days_before_reference) on
each match's log-likelihood contribution. Reference date is the most recent
match in `matches_df`. Default ξ = 0.0019 / day → half-life ≈ 365 days
(Dixon-Coles 1997 default).

Conventions:
- `build_model` is pure: returns the PyMC model with no sampling side effects.
- `fit` runs NUTS and returns ArviZ InferenceData. Seed is exposed.
- `predict_match` is deterministic given the InferenceData (no RNG kwarg
  per the spec; subsamples to K=4000 via uniform stride if more samples
  exist).
- Sum-to-zero on att/def is enforced via `pm.ZeroSumNormal` on a unit-scale
  raw vector, then multiplied by σ_att / σ_def via a Deterministic. This is
  the explicit non-centered + sum-to-zero pattern.
"""

from __future__ import annotations

from typing import Any

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
from scipy import stats


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------


def _dc_log_tau(home_y, away_y, lam_h, lam_a, rho, eps: float = 1e-9):
    """Vectorised Dixon-Coles log-tau over matches.

    The Normal(0, 0.1) prior on ρ keeps τ positive almost everywhere, but
    extreme tail draws combined with high λ products can drive τ ≤ 0
    (mostly at the (0,0) cell). We clip τ to ε before taking the log so the
    likelihood stays finite; this introduces a negligible bias because such
    samples are rejected by NUTS via low log-likelihood anyway.
    """
    is_00 = pt.eq(home_y, 0) & pt.eq(away_y, 0)
    is_01 = pt.eq(home_y, 0) & pt.eq(away_y, 1)
    is_10 = pt.eq(home_y, 1) & pt.eq(away_y, 0)
    is_11 = pt.eq(home_y, 1) & pt.eq(away_y, 1)

    tau = pt.ones_like(lam_h)
    tau = pt.where(is_00, 1.0 - lam_h * lam_a * rho, tau)
    tau = pt.where(is_01, 1.0 + lam_h * rho, tau)
    tau = pt.where(is_10, 1.0 + lam_a * rho, tau)
    tau = pt.where(is_11, 1.0 - rho, tau)
    return pt.log(pt.maximum(tau, eps))


def _hdi_1d(samples: np.ndarray, prob: float) -> tuple[float, float]:
    """Highest-density interval for a 1-D array of samples."""
    s = np.sort(np.asarray(samples).ravel())
    n = len(s)
    width = int(np.floor(prob * n))
    if width >= n:
        return float(s[0]), float(s[-1])
    diffs = s[width:] - s[: n - width]
    i = int(np.argmin(diffs))
    return float(s[i]), float(s[i + width])


def _stack_posterior(idata: az.InferenceData, var_name: str) -> np.ndarray:
    """Flatten (chain, draw) into a single sample axis.

    Returns shape (n_samples,) for scalar params or (n_team, n_samples) for
    per-team params.
    """
    arr = idata.posterior[var_name]
    return arr.stack(sample=("chain", "draw")).values


# ---------------------------------------------------------------------------
# build_model
# ---------------------------------------------------------------------------


def build_model(
    matches_df: pd.DataFrame,
    n_teams: int,
    xi: float = 0.0019,
    att_shift: np.ndarray | None = None,
    def_shift: np.ndarray | None = None,
) -> pm.Model:
    """Construct the PyMC model.

    `matches_df` must contain: home_idx, away_idx, home_score, away_score,
    neutral, date. `n_teams` is the cardinality of the team index.

    `xi` is the time-decay rate (per day). Default 0.0019 is Dixon-Coles
    1997's value (half-life ≈ 1 year). Pass `xi=0.0` to disable decay.

    `att_shift` and `def_shift` are optional length-`n_teams` arrays of
    constant offsets added to `att` / `def` in the lambda calculation.
    They are the refit-path entry point for Phase 4 insight-modified
    priors: shifting the lambda by a constant is mathematically equivalent
    to shifting the prior mean of the corresponding latent (the data
    likelihood is unchanged because it depends on `att + shift` directly).
    Default `None` ⇒ no shift, identical to baseline.
    """
    home_idx = matches_df["home_idx"].to_numpy(dtype=np.int64)
    away_idx = matches_df["away_idx"].to_numpy(dtype=np.int64)
    home_g = matches_df["home_score"].astype(int).to_numpy()
    away_g = matches_df["away_score"].astype(int).to_numpy()
    neutral = matches_df["neutral"].astype(float).to_numpy()

    att_shift_arr = (
        np.zeros(n_teams) if att_shift is None else np.asarray(att_shift, dtype=float)
    )
    def_shift_arr = (
        np.zeros(n_teams) if def_shift is None else np.asarray(def_shift, dtype=float)
    )
    if att_shift_arr.shape != (n_teams,) or def_shift_arr.shape != (n_teams,):
        raise ValueError(
            f"att_shift/def_shift must have shape ({n_teams},); got "
            f"{att_shift_arr.shape}/{def_shift_arr.shape}"
        )

    ref_date = matches_df["date"].max()
    days_before = (ref_date - matches_df["date"]).dt.days.to_numpy().astype(float)
    weights = np.exp(-xi * days_before)

    coords = {
        "team": np.arange(n_teams),
        "match": np.arange(len(matches_df)),
    }

    with pm.Model(coords=coords) as model:
        # Hyperpriors (all proper).
        mu = pm.Normal("mu", 0.0, 1.0)
        home_adv = pm.Normal("home_adv", 0.3, 0.2)
        sigma_att = pm.HalfNormal("sigma_att", 1.0)
        sigma_def = pm.HalfNormal("sigma_def", 1.0)
        rho = pm.Normal("rho", 0.0, 0.1)

        # Non-centered + sum-to-zero per-team latents.
        att_offset = pm.ZeroSumNormal("att_offset", sigma=1.0, dims="team")
        def_offset = pm.ZeroSumNormal("def_offset", sigma=1.0, dims="team")
        att = pm.Deterministic("att", sigma_att * att_offset, dims="team")
        defe = pm.Deterministic("def", sigma_def * def_offset, dims="team")

        # Match-level rates. Home advantage is suppressed at neutral venues.
        # `att_shift_arr` / `def_shift_arr` are zero by default; non-zero
        # values are the Phase-4 insight-prior modification (see docstring).
        att_eff = att + att_shift_arr
        defe_eff = defe + def_shift_arr
        log_lam_h = (
            mu + home_adv * (1.0 - neutral) + att_eff[home_idx] - defe_eff[away_idx]
        )
        log_lam_a = mu + att_eff[away_idx] - defe_eff[home_idx]
        lam_h = pm.math.exp(log_lam_h)
        lam_a = pm.math.exp(log_lam_a)

        # Time-weighted bivariate-Poisson + DC tau as a single Potential.
        per_match_loglik = (
            pm.logp(pm.Poisson.dist(mu=lam_h), home_g)
            + pm.logp(pm.Poisson.dist(mu=lam_a), away_g)
            + _dc_log_tau(home_g, away_g, lam_h, lam_a, rho)
        )
        pm.Potential("time_weighted_loglik", pt.sum(weights * per_match_loglik))

    return model


# ---------------------------------------------------------------------------
# fit
# ---------------------------------------------------------------------------


def fit(
    model: pm.Model,
    draws: int = 1500,
    tune: int = 1500,
    chains: int = 4,
    target_accept: float = 0.95,
    seed: int = 42,
    progressbar: bool = False,
) -> az.InferenceData:
    """Run NUTS on the model and return InferenceData."""
    with model:
        idata = pm.sample(
            draws=draws,
            tune=tune,
            chains=chains,
            target_accept=target_accept,
            random_seed=seed,
            progressbar=progressbar,
        )
    return idata


# ---------------------------------------------------------------------------
# predict_match
# ---------------------------------------------------------------------------


def predict_match(
    idata: az.InferenceData,
    team_index: dict[str, int],
    home_team: str,
    away_team: str,
    max_goals: int = 8,
    neutral: bool = False,
) -> dict[str, Any]:
    """Posterior-predictive scoreline distribution for a single fixture.

    `neutral` extends the spec to allow neutral-venue predictions: when True,
    the home-advantage parameter is suppressed (matches the model's
    `(1 - neutral_m)` factor). Default False preserves spec behaviour.

    Subsamples K=4000 posterior draws via uniform stride if more are
    available, so the result is deterministic given the InferenceData.
    """
    K = 4000

    if home_team not in team_index:
        raise KeyError(f"Unknown home_team {home_team!r}")
    if away_team not in team_index:
        raise KeyError(f"Unknown away_team {away_team!r}")
    h_idx = team_index[home_team]
    a_idx = team_index[away_team]

    mu = _stack_posterior(idata, "mu")           # (S,)
    ha = _stack_posterior(idata, "home_adv")     # (S,)
    rho = _stack_posterior(idata, "rho")         # (S,)
    att = _stack_posterior(idata, "att")         # (T, S)
    defe = _stack_posterior(idata, "def")        # (T, S)

    n_samples = mu.shape[0]
    if n_samples > K:
        idx = np.linspace(0, n_samples - 1, K).astype(int)
        mu = mu[idx]
        ha = ha[idx]
        rho = rho[idx]
        att = att[:, idx]
        defe = defe[:, idx]

    home_factor = 0.0 if neutral else 1.0
    log_lh = mu + ha * home_factor + att[h_idx] - defe[a_idx]
    log_la = mu + att[a_idx] - defe[h_idx]
    lam_h = np.exp(log_lh)
    lam_a = np.exp(log_la)

    G = max_goals + 1
    goals = np.arange(G)

    # Per-sample bivariate Poisson grid: (S, G) ⊗ (S, G) -> (S, G, G).
    pois_h = stats.poisson.pmf(goals[None, :], lam_h[:, None])
    pois_a = stats.poisson.pmf(goals[None, :], lam_a[:, None])
    joint = pois_h[:, :, None] * pois_a[:, None, :]

    # Apply Dixon-Coles τ at the four low scorelines.
    joint[:, 0, 0] *= 1.0 - lam_h * lam_a * rho
    joint[:, 0, 1] *= 1.0 + lam_h * rho
    joint[:, 1, 0] *= 1.0 + lam_a * rho
    joint[:, 1, 1] *= 1.0 - rho

    # Truncation at max_goals + DC may push per-sample sums slightly off 1.
    # Renormalise per sample so each sample is a valid distribution.
    sums = joint.sum(axis=(1, 2), keepdims=True)
    joint = joint / sums

    # W/D/L per sample.
    rows, cols = np.meshgrid(goals, goals, indexing="ij")
    home_mask = rows > cols
    draw_mask = rows == cols
    away_mask = rows < cols
    p_home_per_s = (joint * home_mask).sum(axis=(1, 2))
    p_draw_per_s = (joint * draw_mask).sum(axis=(1, 2))
    p_away_per_s = (joint * away_mask).sum(axis=(1, 2))

    scoreline_matrix = joint.mean(axis=0)

    home_marginal = scoreline_matrix.sum(axis=1)
    away_marginal = scoreline_matrix.sum(axis=0)
    e_home = float((goals * home_marginal).sum())
    e_away = float((goals * away_marginal).sum())

    hdi_low, hdi_high = _hdi_1d(p_home_per_s, prob=0.80)

    return {
        "p_home_win": float(p_home_per_s.mean()),
        "p_draw": float(p_draw_per_s.mean()),
        "p_away_win": float(p_away_per_s.mean()),
        "expected_home_goals": e_home,
        "expected_away_goals": e_away,
        "scoreline_matrix": scoreline_matrix,
        "credible_interval_p_home_win": (hdi_low, hdi_high),
    }


# ---------------------------------------------------------------------------
# summarize_team_strengths
# ---------------------------------------------------------------------------


def summarize_team_strengths(
    idata: az.InferenceData,
    team_index: dict[str, int],
) -> pd.DataFrame:
    """Per-team posterior summaries for att and def, sorted by att - def desc."""
    teams = sorted(team_index.keys(), key=lambda t: team_index[t])

    att = idata.posterior["att"]
    defe = idata.posterior["def"]

    att_mean = att.mean(dim=("chain", "draw")).values
    def_mean = defe.mean(dim=("chain", "draw")).values

    att_hdi = az.hdi(att, hdi_prob=0.80)["att"].values  # (team, [low, high])
    def_hdi = az.hdi(defe, hdi_prob=0.80)["def"].values

    df = pd.DataFrame(
        {
            "team": teams,
            "att_mean": att_mean,
            "att_hdi_low": att_hdi[:, 0],
            "att_hdi_high": att_hdi[:, 1],
            "def_mean": def_mean,
            "def_hdi_low": def_hdi[:, 0],
            "def_hdi_high": def_hdi[:, 1],
        }
    )
    df["_strength"] = df["att_mean"] - df["def_mean"]
    return (
        df.sort_values("_strength", ascending=False)
        .drop(columns="_strength")
        .reset_index(drop=True)
    )
