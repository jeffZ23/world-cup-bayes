# CLAUDE.md

Project context for Claude Code sessions in this repo.

## What this is

A 2-month university group project: Bayesian hierarchical model that predicts
international soccer match outcomes (win/draw/loss + scoreline distributions),
with a differentiating layer that converts free-text user "insights" into
structured prior adjustments via an LLM.

## Architecture (locked — do not change without asking)

- Bayesian hierarchical bivariate Poisson, Baio & Blangiardo (2010) /
  Dixon & Coles (1997) family.
- Inference: PyMC 5 with NUTS.
- Per-team latent attack/defense with hierarchical priors (population mean,
  population scale).
- Match-level: global home advantage, Dixon-Coles rho correction for low
  scorelines (0-0, 1-0, 0-1, 1-1), exponential time-decay weights on older
  matches.
- Optional informative prior: pre-match Elo rating shifts the team strength
  prior mean.
- Insight layer: Pydantic schema + Anthropic SDK structured outputs (`tools=`)
  -> deterministic mapping to prior shifts.

### Match-rate equations

For each match `m` with home team `h_m` and away team `a_m`:

    log λ_home,m = μ + γ · (1 - neutral_m) + att[h_m] - def[a_m]
    log λ_away,m = μ +                        att[a_m] - def[h_m]

Where
- `μ`                : intercept (population mean log goal-rate)
- `γ`                : global home-advantage parameter (additive on log-rate)
- `neutral_m`        : 0/1 indicator from the matches frame. Home advantage
                       is suppressed at neutral venues — `(1 - neutral_m)`
                       zeros out `γ` for tournament/qualifier matches played
                       on neutral ground (~29% of the 2010-2022 window).
- `att[t]`, `def[t]` : per-team latents, hierarchical Normal with population
                       scale and a zero-mean (or sum-to-zero) constraint for
                       identifiability.

The joint pmf for `(home_score, away_score)` is bivariate Poisson with the
Dixon–Coles τ correction applied to the four low scorelines (0-0, 1-0, 0-1,
1-1) parameterised by `ρ`. Observation log-likelihoods are weighted by an
exponential time-decay factor `w_m = 0.5 ** ((t_ref - t_m) / H)` with
half-life `H`.

## Tech stack (locked)

- Python 3.11+, managed with `uv` (preferred) or `poetry`.
- `pymc>=5.10`, `arviz`, `numpy`, `pandas`, `scipy`, `scikit-learn`.
- LLM: `anthropic` SDK, `claude-sonnet-4-5` or `claude-opus-4-7`. Use the
  `tools` parameter for guaranteed JSON.
- UI: `streamlit`.
- Plotting: `matplotlib` only (no seaborn).
- Tests: `pytest`.

## File layout

```
worldcup_bayes/
  pyproject.toml
  CLAUDE.md
  README.md
  data/
    raw/         # downloaded source data, gitignored
    processed/   # cleaned parquet files
  src/wcb/
    __init__.py
    data.py      # loaders, cleaning, train/test splits
    elo.py       # Elo rating computation
    model.py     # PyMC model definition + fit + predict
    evaluate.py  # RPS, Brier, calibration
    insights.py  # Pydantic schemas + LLM extractor + prior modifier
    app.py       # Streamlit demo
  tests/
  notebooks/
```

## Working style

- Plan before coding. For any non-trivial task, write a short plan first.
- Small commits with clear messages.
- Add tests for any function with non-trivial logic.
- If uncertain about a modeling choice (prior scale, hyperparameter), state
  the choice and the tradeoff explicitly in a comment — do not silently pick.
- Do not invent data sources. Only use ones the user lists in each phase.
- Keep functions pure where possible. The PyMC model builder returns the
  model object; fitting and prediction are separate functions.
- All randomness uses a seeded `numpy.random.Generator` passed in as an
  argument. No global seeds, no hidden state.

## Phase notes

- **Phase 2 fit** uses `filter_for_modeling(..., min_matches=15)` for the
  training set. The loader default stays at 5 — only the modeling dataset is
  tightened. On the 2010-01-02 → 2022-11-19 window this drops the team count
  from 281 → 219 (−62 teams) and the match count from 12,032 → 11,573 (−459).
  Teams with fewer than ~15 international appearances in the window are too
  sparse for the hierarchical pooling to produce stable attack/defense
  estimates.

## Reference materials

- Baio & Blangiardo, "Bayesian hierarchical model for the prediction of
  football results," J. Applied Statistics 2010.
- Dixon & Coles, "Modelling Association Football Scores and Inefficiencies
  in the Football Betting Market," 1997.
- PyMC rugby example:
  https://www.pymc.io/projects/examples/en/latest/case_studies/rugby_analytics.html
- `mdekauwe/bayesian-football` GitHub repo (PyMC replication of Baio-Blangiardo).
- Suzuki et al. 2010, FIFA-rating-as-prior approach for World Cup forecasting.
