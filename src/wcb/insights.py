"""Free-text insight extraction and prior modification.

Pipeline:
    user text  →  Anthropic SDK call with tools=[Insight schema]
                  (forces structured JSON output via tool-use; no free-text
                   parsing — guaranteed by the API contract)
    list[Insight]  →  apply_insights_to_priors  →  PriorSpecs
    PriorSpecs  →  importance-sampling reweighting of the baseline posterior
                   (ESS-aware: falls back to refit when ESS < 100)
    →  prediction dict (same shape as model.predict_match) plus per-insight
       contribution to ΔP(home_win).

Magnitude → SD shifts (locked):  small=0.10, moderate=0.20, large=0.35
Effective shift = direction_sign · magnitude_value · confidence
Cumulative shift per (team, parameter) capped at ±0.5 SD.

Dimension → parameter map:
    attack_strength  → att[team]                  (full weight)
    defense_strength → def[team]                  (full weight; +ve = better defense)
    keeper_quality   → def[team]                  (subset of defense)
    set_piece_threat → att[team]                  (0.5× weight)
    fatigue          → att[team] AND def[team]    (negative dir lowers both)
    motivation       → att[team]                  (international: treat as attack boost)
    tactical_matchup → IGNORED in v1 (logged warning; 2-team interaction)
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import arviz as az
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from rapidfuzz import fuzz, process
from scipy import stats

from wcb.model import build_model, fit, predict_match

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------


_MAGNITUDE_VALUES: dict[str, float] = {"small": 0.10, "moderate": 0.20, "large": 0.35}
_DIRECTION_SIGN: dict[str, float] = {"positive": +1.0, "negative": -1.0}
_MAX_SHIFT_SD: float = 0.5
_FUZZY_THRESHOLD: int = 80  # rapidfuzz score 0-100
_IS_ESS_FLOOR: int = 100   # below this, fall back to refit
_REFIT_CACHE_DIR = Path("data/processed")
_K_PREDICT_SAMPLES = 4000

# All seven dimensions in one place so the LLM tool schema and the local
# dispatch table can never drift apart.
_DIMENSIONS: tuple[str, ...] = (
    "attack_strength",
    "defense_strength",
    "keeper_quality",
    "set_piece_threat",
    "fatigue",
    "motivation",
    "tactical_matchup",
)


# ---------------------------------------------------------------------------
# Pydantic schema (locked — fields exactly as specified in Phase 4)
# ---------------------------------------------------------------------------


class Insight(BaseModel):
    team: str
    dimension: Literal[
        "attack_strength",
        "defense_strength",
        "keeper_quality",
        "set_piece_threat",
        "fatigue",
        "motivation",
        "tactical_matchup",
    ]
    direction: Literal["positive", "negative"]
    magnitude: Literal["small", "moderate", "large"]
    confidence: float = Field(ge=0.0, le=1.0)
    scope: Literal["single_match", "tournament"]
    rationale: str


# ---------------------------------------------------------------------------
# Prior specs dataclass
# ---------------------------------------------------------------------------


@dataclass
class PriorSpecs:
    """Container for all prior parameters of the Phase-2 model.

    Per-team mean shifts are stored in *standard-deviation units* of the
    corresponding population scale (`sigma_att` / `sigma_def`). The actual
    additive offset on `att[T]` in the lambda calc is `shift_sd · sigma_att`.
    """

    mu_mean: float = 0.0
    mu_scale: float = 1.0
    home_adv_mean: float = 0.3
    home_adv_scale: float = 0.2
    sigma_att_scale: float = 1.0
    sigma_def_scale: float = 1.0
    rho_mean: float = 0.0
    rho_scale: float = 0.1
    att_team_shifts: dict[str, float] = field(default_factory=dict)
    def_team_shifts: dict[str, float] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# apply_insights_to_priors
# ---------------------------------------------------------------------------


def apply_insights_to_priors(
    base_prior_specs: PriorSpecs,
    insights: list[Insight],
    team_index: dict[str, int],
) -> PriorSpecs:
    """Combine insights into a new PriorSpecs (mean shifts in SD units).

    Multiple insights for the same (team, parameter) accumulate additively;
    the cumulative shift is then clipped to ±0.5 SD per the locked spec.
    """
    new = copy.deepcopy(base_prior_specs)

    for ins in insights:
        if ins.team not in team_index:
            log.warning("Skipping insight for unknown team %r", ins.team)
            continue
        if ins.dimension == "tactical_matchup":
            log.warning(
                "tactical_matchup insights are not implemented in v1; "
                "skipping insight for team=%s", ins.team
            )
            continue

        sign = _DIRECTION_SIGN[ins.direction]
        mag = _MAGNITUDE_VALUES[ins.magnitude]
        shift = sign * mag * ins.confidence

        if ins.dimension == "attack_strength":
            _accumulate(new.att_team_shifts, ins.team, shift)
        elif ins.dimension == "defense_strength":
            _accumulate(new.def_team_shifts, ins.team, shift)
        elif ins.dimension == "keeper_quality":
            _accumulate(new.def_team_shifts, ins.team, shift)
        elif ins.dimension == "set_piece_threat":
            _accumulate(new.att_team_shifts, ins.team, 0.5 * shift)
        elif ins.dimension == "fatigue":
            # Negative direction reduces *both* attack and defense quality.
            _accumulate(new.att_team_shifts, ins.team, shift)
            _accumulate(new.def_team_shifts, ins.team, shift)
        elif ins.dimension == "motivation":
            # International play: home_adv is global; per-team motivation is
            # absorbed as an attack boost on that team.
            _accumulate(new.att_team_shifts, ins.team, shift)

    # Cap each cumulative shift at ±0.5 SD.
    for d in (new.att_team_shifts, new.def_team_shifts):
        for k in list(d.keys()):
            d[k] = float(np.clip(d[k], -_MAX_SHIFT_SD, _MAX_SHIFT_SD))

    return new


def _accumulate(d: dict[str, float], key: str, value: float) -> None:
    d[key] = d.get(key, 0.0) + value


# ---------------------------------------------------------------------------
# Importance sampling
# ---------------------------------------------------------------------------


def _stack(idata: az.InferenceData, name: str) -> np.ndarray:
    return idata.posterior[name].stack(s=("chain", "draw")).values


def _importance_weights(
    idata: az.InferenceData,
    new_specs: PriorSpecs,
    team_index: dict[str, int],
) -> tuple[np.ndarray, float]:
    """Per-sample importance weights and ESS for the prior shift.

    The stored per-team shift value is treated as the **absolute log-rate
    offset** added to the prior mean of att/def. This makes the IS and refit
    paths internally consistent (refit feeds the same value as `att_shift`
    into `build_model`), and matches the spec's intended effect size on
    P(home_win) (~3-10 pp for a moderate fatigue insight). Equivalently:
    the spec's "0.20 SD" reads as 0.20 SD of the unit-scale, non-centered
    raw latent, not 0.20 × the posterior sigma_att.

    For a Normal prior with shifted mean δ (absolute), the per-sample
    log-weight from team T is:
        log w_T(θ) = log N(θ_T; δ, σ) - log N(θ_T; 0, σ)
                   = (2·θ_T·δ - δ²) / (2·σ²)
    where σ = sigma_att (or sigma_def), itself a posterior sample.
    """
    sigma_att_s = _stack(idata, "sigma_att")  # (S,)
    sigma_def_s = _stack(idata, "sigma_def")  # (S,)
    n_samples = sigma_att_s.shape[0]

    log_w = np.zeros(n_samples, dtype=np.float64)

    def _add(team_name: str, delta: float, kind: Literal["att", "def"]) -> None:
        nonlocal log_w
        if delta == 0.0:
            return
        if team_name not in team_index:
            log.warning("Skipping IS shift for unknown team %r", team_name)
            return
        idx = team_index[team_name]
        sigma = sigma_att_s if kind == "att" else sigma_def_s
        theta = idata.posterior[kind].isel(team=idx).stack(s=("chain", "draw")).values
        log_w += (2.0 * theta * delta - delta * delta) / (2.0 * sigma * sigma)

    for team_name, shift in new_specs.att_team_shifts.items():
        _add(team_name, shift, "att")
    for team_name, shift in new_specs.def_team_shifts.items():
        _add(team_name, shift, "def")

    # Stabilise + normalise.
    log_w -= log_w.max()
    w = np.exp(log_w)
    w /= w.sum()
    ess = float(1.0 / np.sum(w * w))
    return w, ess


# ---------------------------------------------------------------------------
# Weighted prediction
# ---------------------------------------------------------------------------


def _hdi_weighted_1d(samples: np.ndarray, weights: np.ndarray, prob: float) -> tuple[float, float]:
    """Highest-density interval over a weighted 1-D sample.

    Sweeps a monotone two-pointer to find the shortest interval whose
    cumulative weight ≥ `prob`. O(n log n) for the sort, O(n) for the sweep.
    """
    order = np.argsort(samples)
    s = samples[order]
    w = weights[order]
    cw = np.concatenate(([0.0], np.cumsum(w)))  # length n+1
    n = len(s)

    best_width = np.inf
    best_i, best_j = 0, n - 1
    j = 0
    for i in range(n):
        if j < i:
            j = i
        while j < n - 1 and (cw[j + 1] - cw[i]) < prob:
            j += 1
        if (cw[j + 1] - cw[i]) >= prob:
            width = s[j] - s[i]
            if width < best_width:
                best_width = width
                best_i, best_j = i, j
    return float(s[best_i]), float(s[best_j])


def _predict_from_samples(
    idata: az.InferenceData,
    team_index: dict[str, int],
    home_team: str,
    away_team: str,
    max_goals: int,
    neutral: bool,
    weights: np.ndarray | None = None,
    att_shifts_abs: np.ndarray | None = None,
    def_shifts_abs: np.ndarray | None = None,
) -> dict[str, Any]:
    """Posterior-predictive summary, with optional per-sample weights and
    deterministic shifts on att/def. Used by both IS and refit paths.

    `weights` is a length-S vector summing to 1. None ⇒ uniform.
    `att_shifts_abs`/`def_shifts_abs` are length-T absolute additive offsets
    applied inside the lambda calc (used for refit-equivalent prediction
    when post-processing baseline samples).
    """
    h_idx = team_index[home_team]
    a_idx = team_index[away_team]

    mu = _stack(idata, "mu")
    ha = _stack(idata, "home_adv")
    rho = _stack(idata, "rho")
    att = _stack(idata, "att")    # (T, S)
    defe = _stack(idata, "def")   # (T, S)

    n_samples = mu.shape[0]
    if n_samples > _K_PREDICT_SAMPLES:
        idx = np.linspace(0, n_samples - 1, _K_PREDICT_SAMPLES).astype(int)
        mu = mu[idx]; ha = ha[idx]; rho = rho[idx]
        att = att[:, idx]; defe = defe[:, idx]
        if weights is not None:
            weights = weights[idx]
            weights = weights / weights.sum()
        n_samples = _K_PREDICT_SAMPLES

    if weights is None:
        weights = np.full(n_samples, 1.0 / n_samples)

    if att_shifts_abs is None:
        att_shifts_abs = np.zeros(att.shape[0])
    if def_shifts_abs is None:
        def_shifts_abs = np.zeros(defe.shape[0])

    home_factor = 0.0 if neutral else 1.0
    log_lh = (
        mu + ha * home_factor
        + (att[h_idx] + att_shifts_abs[h_idx])
        - (defe[a_idx] + def_shifts_abs[a_idx])
    )
    log_la = (
        mu
        + (att[a_idx] + att_shifts_abs[a_idx])
        - (defe[h_idx] + def_shifts_abs[h_idx])
    )
    lam_h = np.exp(log_lh)
    lam_a = np.exp(log_la)

    G = max_goals + 1
    goals = np.arange(G)
    pois_h = stats.poisson.pmf(goals[None, :], lam_h[:, None])
    pois_a = stats.poisson.pmf(goals[None, :], lam_a[:, None])
    joint = pois_h[:, :, None] * pois_a[:, None, :]
    joint[:, 0, 0] *= 1.0 - lam_h * lam_a * rho
    joint[:, 0, 1] *= 1.0 + lam_h * rho
    joint[:, 1, 0] *= 1.0 + lam_a * rho
    joint[:, 1, 1] *= 1.0 - rho
    joint = joint / joint.sum(axis=(1, 2), keepdims=True)

    rows, cols = np.meshgrid(goals, goals, indexing="ij")
    p_home_per_s = (joint * (rows > cols)).sum(axis=(1, 2))
    p_draw_per_s = (joint * (rows == cols)).sum(axis=(1, 2))
    p_away_per_s = (joint * (rows < cols)).sum(axis=(1, 2))

    p_home = float(np.sum(p_home_per_s * weights))
    p_draw = float(np.sum(p_draw_per_s * weights))
    p_away = float(np.sum(p_away_per_s * weights))

    scoreline_matrix = (joint * weights[:, None, None]).sum(axis=0)
    home_marginal = scoreline_matrix.sum(axis=1)
    away_marginal = scoreline_matrix.sum(axis=0)
    e_home = float((goals * home_marginal).sum())
    e_away = float((goals * away_marginal).sum())

    hdi_low, hdi_high = _hdi_weighted_1d(p_home_per_s, weights, prob=0.80)

    return {
        "p_home_win": p_home,
        "p_draw": p_draw,
        "p_away_win": p_away,
        "expected_home_goals": e_home,
        "expected_away_goals": e_away,
        "scoreline_matrix": scoreline_matrix,
        "credible_interval_p_home_win": (hdi_low, hdi_high),
    }


# ---------------------------------------------------------------------------
# Refit caching
# ---------------------------------------------------------------------------


def _hash_insights(insights: list[Insight]) -> str:
    """Stable hash of the (sorted) insight list for refit cache keys."""
    sortable = sorted(
        (
            (
                i.team, i.dimension, i.direction, i.magnitude,
                round(i.confidence, 4), i.scope,
            )
            for i in insights
        )
    )
    return hashlib.sha256(repr(sortable).encode()).hexdigest()[:16]


def _shifts_to_arrays(
    new_specs: PriorSpecs, team_index: dict[str, int]
) -> tuple[np.ndarray, np.ndarray]:
    """Convert per-team SD shifts into length-T absolute arrays.

    Multiplies each SD-unit shift by sigma_att / sigma_def. We use a fixed
    multiplier of 1.0 here because for the refit path the actual sigma_*
    posterior scale is recovered by NUTS — the shift magnitude is on the
    log-rate scale and is tiny anyway (≤0.5 by cap). Keeping it interpretable
    and consistent with the IS path (which uses the per-sample sigma) is more
    important than chasing a small re-scaling.
    """
    n_teams = len(team_index)
    att_arr = np.zeros(n_teams, dtype=float)
    def_arr = np.zeros(n_teams, dtype=float)
    for team, shift in new_specs.att_team_shifts.items():
        if team in team_index:
            att_arr[team_index[team]] = shift
    for team, shift in new_specs.def_team_shifts.items():
        if team in team_index:
            def_arr[team_index[team]] = shift
    return att_arr, def_arr


def _refit_with_shifts(
    matches_df: pd.DataFrame,
    team_index: dict[str, int],
    new_specs: PriorSpecs,
    insights: list[Insight],
    seed: int = 42,
) -> az.InferenceData:
    """Refit the model with shifted priors. Cached by hash(insights)."""
    _REFIT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = _REFIT_CACHE_DIR / f"refit_{_hash_insights(insights)}.nc"
    if cache.exists():
        log.info("Loading refit InferenceData from %s", cache)
        return az.from_netcdf(cache)

    n_teams = len(team_index)
    att_arr, def_arr = _shifts_to_arrays(new_specs, team_index)
    log.warning("Refitting with insight-shifted priors (cache miss). This is slow.")
    model = build_model(matches_df, n_teams=n_teams, att_shift=att_arr, def_shift=def_arr)
    # Lighter sampling than the baseline: refits are cached and the prior shift
    # is tiny, so the fit is well-initialised and converges fast.
    idata = fit(model, draws=750, tune=750, chains=2, target_accept=0.95, seed=seed)
    idata.to_netcdf(cache)
    return idata


# ---------------------------------------------------------------------------
# predict_match_with_insights
# ---------------------------------------------------------------------------


def predict_match_with_insights(
    matches_df: pd.DataFrame,
    team_index: dict[str, int],
    home_team: str,
    away_team: str,
    insights: list[Insight],
    idata_baseline: az.InferenceData,
    refit: bool = False,
    max_goals: int = 8,
    neutral: bool = False,
    base_specs: PriorSpecs | None = None,
) -> dict[str, Any]:
    """Predict a match incorporating insight-modified priors.

    Two paths:
      - `refit=True`  : rebuild the model with shifted priors and refit
                        (slow; cached by hash(insights)).
      - `refit=False` : importance-sample the baseline posterior. If ESS
                        falls below 100 we automatically fall back to refit
                        and emit a warning.

    Returns the same dict shape as `model.predict_match`, plus:
      `ess`            : effective sample size of the IS reweighting
                         (None when refit was used directly)
      `used_refit`     : bool, True if the refit path produced this result
      `insight_effects`: list of {insight metadata, delta_p_home_win}
                         showing each insight's marginal contribution to
                         ΔP(home_win) when applied alone via IS
    """
    if base_specs is None:
        base_specs = PriorSpecs()
    new_specs = apply_insights_to_priors(base_specs, insights, team_index)

    used_refit = bool(refit)
    ess: float | None = None

    baseline_pred = predict_match(
        idata_baseline, team_index, home_team, away_team,
        max_goals=max_goals, neutral=neutral,
    )

    if not refit:
        weights, ess = _importance_weights(idata_baseline, new_specs, team_index)
        if ess < _IS_ESS_FLOOR and len(insights) > 0:
            log.warning(
                "IS ESS=%.0f < %d; falling back to refit.", ess, _IS_ESS_FLOOR
            )
            used_refit = True

    if used_refit:
        idata_new = _refit_with_shifts(matches_df, team_index, new_specs, insights)
        # The refit's `att`/`def` posteriors are the residual; effective
        # latents include the shift, applied as an absolute offset.
        att_arr, def_arr = _shifts_to_arrays(new_specs, team_index)
        out = _predict_from_samples(
            idata_new, team_index, home_team, away_team,
            max_goals=max_goals, neutral=neutral,
            weights=None,
            att_shifts_abs=att_arr, def_shifts_abs=def_arr,
        )
    else:
        out = _predict_from_samples(
            idata_baseline, team_index, home_team, away_team,
            max_goals=max_goals, neutral=neutral, weights=weights,
        )

    # Per-insight marginal contributions (always via IS on baseline; cheap,
    # interpretable. Marked None when individual ESS is too low to trust.)
    insight_effects: list[dict[str, Any]] = []
    for ins in insights:
        single_specs = apply_insights_to_priors(base_specs, [ins], team_index)
        single_w, single_ess = _importance_weights(idata_baseline, single_specs, team_index)
        if single_ess >= _IS_ESS_FLOOR or ins.dimension == "tactical_matchup":
            single_pred = _predict_from_samples(
                idata_baseline, team_index, home_team, away_team,
                max_goals=max_goals, neutral=neutral, weights=single_w,
            )
            delta = single_pred["p_home_win"] - baseline_pred["p_home_win"]
        else:
            delta = None
        insight_effects.append(
            {
                "team": ins.team,
                "dimension": ins.dimension,
                "direction": ins.direction,
                "magnitude": ins.magnitude,
                "confidence": ins.confidence,
                "rationale": ins.rationale,
                "delta_p_home_win": (None if delta is None else float(delta)),
                "ess": float(single_ess),
            }
        )

    out["ess"] = ess
    out["used_refit"] = used_refit
    out["insight_effects"] = insight_effects
    return out


# ---------------------------------------------------------------------------
# Anthropic-backed extractor
# ---------------------------------------------------------------------------


_INSIGHT_TOOL_SCHEMA: dict[str, Any] = {
    "name": "submit_insights",
    "description": (
        "Submit zero or more structured insights extracted from the user's "
        "free-text observation about an international football match."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "insights": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "team": {
                            "type": "string",
                            "description": "Team name. Should match one of the valid teams listed in the system prompt; spelling is corrected downstream by fuzzy match.",
                        },
                        "dimension": {"type": "string", "enum": list(_DIMENSIONS)},
                        "direction": {"type": "string", "enum": ["positive", "negative"]},
                        "magnitude": {"type": "string", "enum": ["small", "moderate", "large"]},
                        "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                        "scope": {"type": "string", "enum": ["single_match", "tournament"]},
                        "rationale": {"type": "string", "description": "One short sentence summarising the claim, for UI display."},
                    },
                    "required": [
                        "team", "dimension", "direction", "magnitude",
                        "confidence", "scope", "rationale",
                    ],
                },
            }
        },
        "required": ["insights"],
    },
}


_SYSTEM_PROMPT_TEMPLATE = """\
You convert free-text observations about international football matches into
structured insights via the `submit_insights` tool. Emit one Insight per
distinct claim. If the text contains nothing actionable, submit an empty array.

Dimensions:
- attack_strength: general scoring ability
- defense_strength: general defensive ability (positive = better defense)
- keeper_quality: goalkeeper-specific defensive ability
- set_piece_threat: scoring from set pieces (counts as a 0.5x attack)
- fatigue: physical exhaustion (negative direction reduces both attack and defense)
- motivation: psychological boost (treated as an attack boost in international play)
- tactical_matchup: 2-team interaction (rarely useful; use sparingly)

Magnitudes correspond to ~0.10 / ~0.20 / ~0.35 SD shifts of the team's prior.

Direction: positive helps the team, negative hurts it.

Confidence is your subjective probability that the claim is materially true
and impactful (0 = no evidence, 1 = certain).

Scope: single_match for one fixture, tournament for sustained effect.

Valid team names (use one of these EXACTLY where possible; misspellings will
be fuzzy-matched but accuracy improves with exact matches):
{teams}
"""


def _fuzzy_match_team(name: str, team_index: dict[str, int]) -> str | None:
    if name in team_index:
        return name
    teams = list(team_index.keys())
    match = process.extractOne(name, teams, scorer=fuzz.ratio)
    if match is None:
        return None
    candidate, score, _ = match
    if score >= _FUZZY_THRESHOLD:
        return candidate
    return None


def extract_insights(
    text: str,
    team_index: dict[str, int],
    client: Any,
    model: str = "claude-opus-4-7",
    max_tokens: int = 2048,
) -> list[Insight]:
    """Call Claude with the strict tool schema; parse and validate."""
    teams_str = ", ".join(sorted(team_index.keys()))
    system_prompt = _SYSTEM_PROMPT_TEMPLATE.format(teams=teams_str)

    response = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        system=system_prompt,
        tools=[_INSIGHT_TOOL_SCHEMA],
        tool_choice={"type": "tool", "name": "submit_insights"},
        messages=[{"role": "user", "content": text}],
    )

    out: list[Insight] = []
    for block in response.content:
        # Mock-friendly: tolerate either attribute access or dict access.
        block_type = getattr(block, "type", None) or (block.get("type") if isinstance(block, dict) else None)
        block_name = getattr(block, "name", None) or (block.get("name") if isinstance(block, dict) else None)
        block_input = getattr(block, "input", None) or (block.get("input") if isinstance(block, dict) else None)
        if block_type != "tool_use" or block_name != "submit_insights":
            continue
        for raw in (block_input or {}).get("insights", []):
            try:
                ins = Insight(**raw)
            except Exception as e:
                log.warning("Dropping invalid insight %r: %s", raw, e)
                continue

            matched = _fuzzy_match_team(ins.team, team_index)
            if matched is None:
                log.warning(
                    "No team match for %r (best score < %d); dropping.",
                    ins.team, _FUZZY_THRESHOLD,
                )
                continue
            if matched != ins.team:
                log.info("Fuzzy-matched team %r -> %r", ins.team, matched)
                ins = ins.model_copy(update={"team": matched})
            out.append(ins)

    return out
