"""Loaders, cleaning, normalization, and splits for international match data.

Source: martj42 "International football results from 1872 to ..." (Kaggle).
The slug name is historical; the dataset is updated regularly through the
present day. We pull `results.csv` from it.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Kaggle slugs to try, in order. The "1872-to-2017" slug is the canonical one
# that gets updated continuously despite its name; the "2017-to-2025" slug
# is what was named in the phase-1 prompt and is tried first if it exists.
_KAGGLE_SLUGS: tuple[str, ...] = (
    "martj42/international-football-results-from-2017-to-2025",
    "martj42/international-football-results-from-1872-to-2017",
)

# Tournament-name substrings that mark a match as competitive (i.e. not a
# friendly). Match is case-sensitive to keep the rule auditable.
_COMPETITIVE_KEYWORDS: tuple[str, ...] = (
    "FIFA World Cup",
    "UEFA Euro",
    "Copa America",
    "Africa Cup",
    "AFC Asian Cup",
    "qualification",
    "Nations League",
    "Confederations",
)

# Team-name normalization. Maps historical / alternate spellings to a single
# canonical name so a team's latent strength stays continuous across renames.
# Choice of canonical: the more widely-attested form in the dataset, with a
# preference for the current FIFA spelling where it is already common.
# This list is conservative — add entries here as they show up in audits.
_TEAM_RENAMES: dict[str, str] = {
    "Czech Republic": "Czechia",
    "Türkiye": "Turkey",
    "Cabo Verde": "Cape Verde",
    "Côte d'Ivoire": "Ivory Coast",
    "Macedonia": "North Macedonia",
    "FYR Macedonia": "North Macedonia",
    "Swaziland": "Eswatini",
    "East Timor": "Timor-Leste",
    "Burma": "Myanmar",
    "Zaïre": "DR Congo",
    "Zaire": "DR Congo",
    "Congo DR": "DR Congo",
}


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------


def download_kaggle_intl(dest: Path) -> Path:
    """Download the martj42 international results dataset into `dest`.

    Returns the path to the unzipped `results.csv`. Uses the `kaggle` CLI;
    requires `~/.kaggle/kaggle.json` (chmod 600).
    """
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)

    creds = Path.home() / ".kaggle" / "kaggle.json"
    if not creds.exists():
        raise RuntimeError(
            "Kaggle credentials not found at ~/.kaggle/kaggle.json. "
            "Create an API token at https://www.kaggle.com/settings/account "
            "(Create New Token) and save the kaggle.json there with `chmod 600`."
        )

    last_err: str | None = None
    for slug in _KAGGLE_SLUGS:
        cmd = [
            "kaggle", "datasets", "download",
            "-d", slug,
            "-p", str(dest),
            "--unzip", "--force",
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode == 0 and (dest / "results.csv").exists():
            return dest / "results.csv"
        last_err = (
            f"slug={slug!r} rc={result.returncode}\n"
            f"stdout: {result.stdout.strip()}\n"
            f"stderr: {result.stderr.strip()}"
        )

    raise RuntimeError(
        f"Could not download dataset from any known Kaggle slug.\nLast attempt:\n{last_err}"
    )


# ---------------------------------------------------------------------------
# Load + normalize
# ---------------------------------------------------------------------------


def _normalize_team(name: str) -> str:
    if not isinstance(name, str):
        return name
    return _TEAM_RENAMES.get(name.strip(), name.strip())


def _is_competitive(tournament: object) -> bool:
    if not isinstance(tournament, str):
        return False
    return any(kw in tournament for kw in _COMPETITIVE_KEYWORDS)


def load_matches(raw_dir: Path) -> pd.DataFrame:
    """Load `results.csv` from `raw_dir`, normalize, and return tidy frame.

    Output columns:
        date (datetime64), home_team, away_team, home_score (Int64),
        away_score (Int64), tournament, neutral (bool), is_competitive (bool)
    """
    csv_path = Path(raw_dir) / "results.csv"
    if not csv_path.exists():
        raise FileNotFoundError(
            f"{csv_path} not found. Run `download_kaggle_intl({raw_dir!r})` first."
        )

    df = pd.read_csv(csv_path)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["home_team"] = df["home_team"].map(_normalize_team)
    df["away_team"] = df["away_team"].map(_normalize_team)
    # Use nullable Int64 so missing scores survive without dtype-coercion to float.
    df["home_score"] = pd.array(df["home_score"], dtype="Int64")
    df["away_score"] = pd.array(df["away_score"], dtype="Int64")
    df["neutral"] = df["neutral"].astype(bool)
    df["is_competitive"] = df["tournament"].map(_is_competitive)

    return df[
        [
            "date",
            "home_team",
            "away_team",
            "home_score",
            "away_score",
            "tournament",
            "neutral",
            "is_competitive",
        ]
    ].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Filter, index, split
# ---------------------------------------------------------------------------


def filter_for_modeling(
    df: pd.DataFrame,
    start_date: str | pd.Timestamp,
    end_date: str | pd.Timestamp,
    min_matches: int = 5,
) -> pd.DataFrame:
    """Filter to date window, drop NA scores, drop sparse teams.

    Sparse-team removal is iterated to a fixed point because dropping a team
    can push its former opponents below the threshold.
    """
    start = pd.to_datetime(start_date)
    end = pd.to_datetime(end_date)
    out = df[(df["date"] >= start) & (df["date"] <= end)].copy()
    out = out.dropna(subset=["home_score", "away_score"])

    while True:
        appearances = pd.concat([out["home_team"], out["away_team"]]).value_counts()
        keep = set(appearances[appearances >= min_matches].index)
        before = len(out)
        out = out[out["home_team"].isin(keep) & out["away_team"].isin(keep)]
        if len(out) == before:
            break

    return out.reset_index(drop=True)


def make_team_index(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Add `home_idx`/`away_idx` integer columns and return the team→idx map.

    Indices are assigned by sorted team name so the mapping is deterministic.
    """
    teams = sorted(set(df["home_team"]).union(df["away_team"]))
    team_to_idx = {t: i for i, t in enumerate(teams)}
    out = df.copy()
    out["home_idx"] = out["home_team"].map(team_to_idx).astype(np.int64)
    out["away_idx"] = out["away_team"].map(team_to_idx).astype(np.int64)
    return out, team_to_idx


def train_test_split_by_tournament(
    df: pd.DataFrame,
    holdout_tournament: str,
    holdout_year: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split off (tournament, year) as test; train is everything strictly before.

    "Strictly before" = matches whose date is earlier than the first match of
    the held-out tournament. Same-year qualifiers played before the tournament
    therefore stay in the training set.
    """
    test_mask = (df["tournament"] == holdout_tournament) & (
        df["date"].dt.year == holdout_year
    )
    test = df[test_mask].copy()
    if test.empty:
        raise ValueError(
            f"No matches found for tournament={holdout_tournament!r} year={holdout_year}"
        )
    cutoff = test["date"].min()
    train = df[df["date"] < cutoff].copy()
    return train.reset_index(drop=True), test.reset_index(drop=True)
