# worldcup_bayes (wcb)

A Bayesian hierarchical bivariate-Poisson model (Baio & Blangiardo 2010 /
Dixon & Coles 1997) for international soccer match outcomes, fit on
~12,000 matches with PyMC 5 and exponential time-decay weighting. The
differentiating feature is a layer that converts free-text observations
("Brazil's midfield is tired", "France's keeper is injured") into
structured prior shifts via Claude tool-use, then reweights the posterior
via importance sampling — so domain hints from a non-modeller still go
through the same Bayesian machinery as the data, with calibrated
credible intervals on the result.

## Setup

```bash
# 1. Install uv (one of the below)
curl -LsSf https://astral.sh/uv/install.sh | sh        # official installer
pip install --user uv                                  # alternative

# 2. Sync the environment
uv sync --extra dev

# 3. Kaggle credentials for the dataset download
#    Create an API token at https://www.kaggle.com/settings/account
#    and save it as ~/.kaggle/kaggle.json (chmod 600).

# 4. Optional: Anthropic API key for live insight extraction
#    Without it, the demo falls back to a single hardcoded Insight wrapper.
export ANTHROPIC_API_KEY=...

# 5. Download the raw match data
uv run python -c "from pathlib import Path; from wcb.data import download_kaggle_intl; download_kaggle_intl(Path('data/raw'))"
```

## Running each phase

| Phase | Notebook / command | What it does |
|---|---|---|
| 1 | `notebooks/01_data_exploration.ipynb` | Loader sanity checks, goal histograms, top-20 Elo on 2022 WC eve |
| 2 | `notebooks/02_baseline_fit.ipynb` | Fits the PyMC model on competitive matches; **caches** `data/processed/baseline_idata.nc` |
| 3 | `notebooks/03_2022_wc_backtest.ipynb` *(stub)*; metrics computed inline against the Phase-2 cache | RPS / Brier / accuracy on the held-out 2022 WC |
| 4 | `uv run python scripts/demo_insight.py` | End-to-end insight pipeline on Argentina vs France |
| 5 | `bash scripts/run_app.sh` | Launches the Streamlit demo at `http://localhost:8501` |

```bash
uv run pytest                                           # 62 tests, ~10 s
uv run jupyter nbconvert --to notebook --execute notebooks/02_baseline_fit.ipynb
uv run python scripts/demo_insight.py
bash scripts/run_app.sh
```

## Reported metrics (2022 World Cup, 64 matches)

Two predictors are scored on the held-out 2022 FIFA World Cup:

- **Bayes** (Phase-2 cached posterior) — bivariate Poisson + Dixon-Coles
  fit on competitive matches 2010 → 2022-11-19. Powers the insight layer
  (credible intervals + posterior reweighting).
- **Elo** (`wcb.elo_predict`) — chronological Elo on all 45,663 matches
  (including friendlies) up to the cutoff, converted to W/D/L via an
  ordered-logit fit on a validation window. **The production predictor.**

| | **Elo** | Bayes | Uniform 1/3 | Home prior |
|---|---|---|---|---|
| **RPS**  ↓ | **0.2143** | 0.2395 | 0.2387 | 0.2345 |
| **Brier** ↓ | **0.6056** | 0.6682 | 0.6667 | 0.6497 |
| **Accuracy** ↑ | **56.2 %** | 35.9 % | 43.8 %† | — |

> †"Uniform" with `argmax` ties to the first class (home), so its accuracy
> equals the home-win base rate (28/64).

Per phase (Elo): **group stage 54.2 %, knockouts 62.5 %.**

**Why Elo wins on this dataset.** The Bayesian model's training set is
filtered to competitive matches, which are mostly intra-confederation
qualifiers. It therefore has no signal to compare e.g. CONMEBOL strength
to UEFA strength: Argentina's competitive opponents are
Brazil/Uruguay/Colombia (all strong) while Germany's include
San Marino/Liechtenstein (weak), so the model underrates South American
sides (Argentina ranks 40th by raw attack). Elo, computed on *all* matches
including friendlies, picks up the cross-confederation anchor points via
the head-to-head update rule. The Bayes model is retained because the
insight layer needs a generative likelihood for importance-sampling
reweighting; Elo doesn't provide one.

## Limitations

- **International data is sparse.** Most teams play 8–15 competitive
  matches per year. Per-team attack/defense estimates have wide credible
  intervals (a typical 80% HDI on `att[T]` is ~±0.25 log-rate) and the
  hierarchical pool pulls aggressively toward the population mean for
  newcomers. CONMEBOL/UEFA powers like Argentina and Brazil get especially
  noisy attack estimates because their competitive matches are mostly
  against other strong sides.
- **Draws are systematically underpredicted.** The Dixon-Coles τ correction
  helps at low scorelines but the bivariate Poisson still underweights
  draws relative to empirical rates (~26 % on this dataset). This shows up
  in calibration and in the fact that a constant 0.27 prior on draws beats
  the model's variable estimate on the 2022 WC.
- **Insights from non-experts can hurt calibration.** The LLM enforces the
  schema (no garbage dimensions, no out-of-range confidence) but it does
  *not* sanity-check whether a claim is actually true. A user typing
  *"Brazil's keeper is fine"* with magnitude=large will move the
  posterior accordingly. Garbage-in, garbage-out applies — the calibrated
  intervals only mean "given these priors, this is the posterior", not
  "given the world, this is the truth."
- **Importance sampling has limits.** When ESS drops below 100 the demo
  auto-refits, but refit is slow (~1 minute) and uses lighter sampling.
  Stacking many strong insights can hit the cap and degrade ESS quickly.
- **This is a class project, not a betting tool.** No bookmaker would
  lose money to this model. The credible intervals reflect *posterior
  uncertainty under the chosen priors and likelihood*, not market-grade
  calibration. Don't put money on it.

## File layout

```
worldcup_bayes/
├─ pyproject.toml
├─ CLAUDE.md                 # locked architecture / working style
├─ data/
│  ├─ raw/                   # gitignored
│  └─ processed/             # gitignored; baseline_idata.nc lives here
├─ src/wcb/
│  ├─ data.py                # loaders, cleaning, splits
│  ├─ elo.py                 # Elo rating sweep
│  ├─ model.py               # PyMC build + fit + predict
│  ├─ evaluate.py            # RPS, Brier, calibration
│  ├─ insights.py            # Pydantic schema + LLM extractor + IS reweighting
│  └─ app.py                 # Streamlit demo
├─ notebooks/
│  ├─ 01_data_exploration.ipynb
│  ├─ 02_baseline_fit.ipynb
│  └─ 03_2022_wc_backtest.ipynb
├─ scripts/
│  ├─ demo_insight.py        # CLI insight demo
│  └─ run_app.sh             # one-line launcher for the Streamlit app
└─ tests/                    # pytest suite (62 tests)
```
