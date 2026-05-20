"""Comprehensive model evaluation on the held-out 2022 FIFA World Cup.

Covers:
  - RPS, Brier, Accuracy vs two naive baselines
  - Group stage vs knockouts breakdown
  - Match-by-match predictions
  - 10 biggest upsets the model got most wrong
  - Top-20 team strength rankings

Usage:
    uv run python scripts/evaluate_model.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import arviz as az
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from wcb.data import filter_for_modeling, load_matches, make_team_index
from wcb.elo_predict import fit_elo_state, predict_match_elo
from wcb.evaluate import (
    accuracy,
    brier_score,
    calibration_curve,
    ranked_probability_score,
)
from wcb.model import predict_match, summarize_team_strengths

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW = REPO_ROOT / "data" / "raw"
CACHE = REPO_ROOT / "data" / "processed" / "baseline_idata.nc"

# 2022 WC: group stage ended 2022-12-02; knockouts Dec 3 onward.
_GROUP_STAGE_END = pd.Timestamp("2022-12-02")


def _outcome_label(home_score: int, away_score: int) -> int:
    """Return 0 (home win), 1 (draw), 2 (away win)."""
    if home_score > away_score:
        return 0
    if home_score == away_score:
        return 1
    return 2


def _label(code: int) -> str:
    return ["home win", "draw", "away win"][code]


def main() -> None:
    print("=" * 72)
    print("  worldcup-bayes — 2022 FIFA World Cup backtest")
    print("=" * 72)

    # ------------------------------------------------------------------
    # Load artefacts
    # ------------------------------------------------------------------
    print("\n[1/4] Loading data and model cache …")
    raw = load_matches(RAW)
    raw_clean = raw.dropna(subset=["home_score", "away_score"]).copy()
    raw_clean["home_score"] = raw_clean["home_score"].astype(int)
    raw_clean["away_score"] = raw_clean["away_score"].astype(int)

    comp = raw_clean[raw_clean["is_competitive"]].copy()
    df_train = filter_for_modeling(comp, "2010-01-01", "2022-11-19", min_matches=15)
    df_train, team_index = make_team_index(df_train)
    idata = az.from_netcdf(CACHE)
    n_teams = len(team_index)
    print(f"      Bayes training set: {len(df_train):,} matches, {n_teams} teams")

    # Elo: trained on ALL matches (incl. friendlies) up to cutoff. Friendlies
    # carry the cross-confederation signal the Bayes model lacks.
    cutoff = pd.Timestamp("2022-11-19")
    elo_input = raw_clean[raw_clean["date"] <= cutoff].copy()
    val_window = elo_input[
        (elo_input["date"] >= pd.Timestamp("2021-06-01"))
        & elo_input["is_competitive"]
    ]
    # First annotate val_window with pre-match Elo, then fit
    from wcb.elo import compute_elo_history
    val_with_elo = compute_elo_history(elo_input).query(
        "date >= '2021-06-01' and is_competitive == True"
    )
    elo_state = fit_elo_state(elo_input, validation_window=val_with_elo)
    print(f"      Elo training set : {len(elo_input):,} matches "
          f"(incl. friendlies, 330 teams)")
    print(f"      Elo W/D/L params : home_adv={elo_state.home_adv:+.1f}, "
          f"draw_scale={elo_state.draw_scale:.3f}")

    # ------------------------------------------------------------------
    # Extract 2022 WC matches
    # ------------------------------------------------------------------
    wc = (
        raw_clean[
            (raw_clean["tournament"] == "FIFA World Cup")
            & (raw_clean["date"].dt.year == 2022)
            & raw_clean["home_team"].isin(team_index)
            & raw_clean["away_team"].isin(team_index)
        ]
        .sort_values("date")
        .reset_index(drop=True)
    )
    print(f"      2022 WC matches (both teams in model): {len(wc)}")

    # ------------------------------------------------------------------
    # Predict every match — both methods, side-by-side
    # ------------------------------------------------------------------
    print("\n[2/4] Predicting matches with Bayes + Elo …")
    rows = []
    for _, m in wc.iterrows():
        home = m["home_team"]
        away = m["away_team"]
        hs = int(m["home_score"])
        as_ = int(m["away_score"])
        outcome = _outcome_label(hs, as_)
        phase = "Group" if m["date"] <= _GROUP_STAGE_END else "Knockout"

        bayes = predict_match(
            idata, team_index, home, away, max_goals=8, neutral=True
        )
        elo = predict_match_elo(elo_state, home, away, neutral=True)

        rows.append(
            {
                "date": m["date"].strftime("%b %d"),
                "phase": phase,
                "home": home,
                "away": away,
                "score": f"{hs}–{as_}",
                "outcome": outcome,
                # Bayes
                "bayes_p_home": bayes["p_home_win"],
                "bayes_p_draw": bayes["p_draw"],
                "bayes_p_away": bayes["p_away_win"],
                "bayes_pred": int(np.argmax([bayes["p_home_win"],
                                              bayes["p_draw"],
                                              bayes["p_away_win"]])),
                # Elo
                "elo_p_home": elo["p_home_win"],
                "elo_p_draw": elo["p_draw"],
                "elo_p_away": elo["p_away_win"],
                "elo_pred": int(np.argmax([elo["p_home_win"],
                                            elo["p_draw"],
                                            elo["p_away_win"]])),
                "home_elo": elo["home_elo"],
                "away_elo": elo["away_elo"],
            }
        )

    mdf = pd.DataFrame(rows)
    probs_bayes = mdf[["bayes_p_home", "bayes_p_draw", "bayes_p_away"]].to_numpy()
    probs_elo = mdf[["elo_p_home", "elo_p_draw", "elo_p_away"]].to_numpy()
    outcomes = mdf["outcome"].to_numpy()

    # Primary predictor = Elo (the production choice).
    probs = probs_elo
    mdf["predicted"] = mdf["elo_pred"]
    correct_mask = mdf["outcome"] == mdf["predicted"]

    # ------------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------------
    print("\n[3/4] Computing metrics …")

    rps_bayes = ranked_probability_score(probs_bayes, outcomes)
    brier_bayes = brier_score(probs_bayes, outcomes)
    acc_bayes = accuracy(probs_bayes, outcomes)

    rps_model = ranked_probability_score(probs, outcomes)
    brier_model = brier_score(probs, outcomes)
    acc_model = accuracy(probs, outcomes)

    uniform = np.full_like(probs, 1 / 3)
    rps_uni = ranked_probability_score(uniform, outcomes)
    brier_uni = brier_score(uniform, outcomes)
    acc_uni = accuracy(uniform, outcomes)

    home_prior = np.tile([0.45, 0.27, 0.28], (len(probs), 1))
    rps_hp = ranked_probability_score(home_prior, outcomes)
    brier_hp = brier_score(home_prior, outcomes)

    # Per-phase
    for phase in ["Group", "Knockout"]:
        mask = mdf["phase"] == phase
        p_ph = probs[mask]
        o_ph = outcomes[mask]
        mdf.loc[mask, "phase_rps"] = ranked_probability_score(p_ph, o_ph)

    rps_group = ranked_probability_score(probs[mdf["phase"] == "Group"], outcomes[mdf["phase"] == "Group"])
    rps_ko    = ranked_probability_score(probs[mdf["phase"] == "Knockout"], outcomes[mdf["phase"] == "Knockout"])
    acc_group = accuracy(probs[mdf["phase"] == "Group"], outcomes[mdf["phase"] == "Group"])
    acc_ko    = accuracy(probs[mdf["phase"] == "Knockout"], outcomes[mdf["phase"] == "Knockout"])

    # ------------------------------------------------------------------
    # Print results
    # ------------------------------------------------------------------
    print("\n" + "=" * 72)
    print("  OVERALL METRICS  (all {:d} matches)".format(len(mdf)))
    print("=" * 72)
    print(f"\n  {'Metric':<14} {'Elo (prod)':>11} {'Bayes':>9} {'Uniform':>10} {'HomePrior':>11}")
    print("  " + "-" * 60)
    print(f"  {'RPS  ↓':<14} {rps_model:>11.4f} {rps_bayes:>9.4f} {rps_uni:>10.4f} {rps_hp:>11.4f}")
    print(f"  {'Brier  ↓':<14} {brier_model:>11.4f} {brier_bayes:>9.4f} {brier_uni:>10.4f} {brier_hp:>11.4f}")
    print(f"  {'Accuracy  ↑':<14} {acc_model:>11.1%} {acc_bayes:>9.1%} {acc_uni:>10.1%} {'—':>11}")
    print(f"\n  Elo lifts accuracy by {acc_model - acc_bayes:+.1%} vs the Bayes-only baseline.")

    print(f"\n  {'Phase':<14} {'N':>4} {'RPS':>8} {'Accuracy':>10}  note")
    print("  " + "-" * 55)
    print(f"  {'Group stage':<14} {(mdf['phase']=='Group').sum():>4} {rps_group:>8.4f} {acc_group:>10.1%}  draws allowed")
    print(f"  {'Knockouts':<14} {(mdf['phase']=='Knockout').sum():>4} {rps_ko:>8.4f} {acc_ko:>10.1%}  no draws in 90 min*")
    print()
    print("  * Knockout scores in dataset reflect 90-min result; model predicts")
    print("    regulation outcome (draw is valid) before penalties / extra time.")

    print("\n" + "=" * 72)
    print("  MATCH-BY-MATCH RESULTS  (Elo predictor)")
    print("=" * 72)
    print(f"\n  {'Date':<7} {'Ph':<3} {'Home team':>22}  {'Score':^7}  {'Away team':<22} {'P(H)':>6} {'P(D)':>6} {'P(A)':>6}  {'OK':>2}")
    print("  " + "-" * 90)
    for _, r in mdf.iterrows():
        ok = "✓" if r["outcome"] == r["predicted"] else "✗"
        print(
            f"  {r['date']:<7} {r['phase'][0]:<3} {r['home']:>22}  {r['score']:^7}  "
            f"{r['away']:<22} {r['elo_p_home']:>6.3f} {r['elo_p_draw']:>6.3f} {r['elo_p_away']:>6.3f}  {ok:>2}"
        )

    # Biggest upsets — relative to the Elo predictor
    wrong = mdf[mdf["outcome"] != mdf["predicted"]].copy()
    wrong["conf"] = wrong.apply(
        lambda r: max(r["elo_p_home"], r["elo_p_draw"], r["elo_p_away"]), axis=1
    )
    wrong = wrong.sort_values("conf", ascending=False)

    print("\n" + "=" * 72)
    print("  BIGGEST UPSETS  (model most confident but wrong)")
    print("=" * 72)
    print()
    for rank, (_, r) in enumerate(wrong.head(10).iterrows(), 1):
        actual = _label(int(r["outcome"]))
        predicted = _label(int(r["predicted"]))
        print(
            f"  {rank:>2}. {r['date']}  {r['home']} {r['score']} {r['away']}"
        )
        print(
            f"       Model said {predicted} ({r['conf']:.0%} confidence) → actual: {actual}"
        )

    # Calibration check — on the Elo predictor
    print("\n" + "=" * 72)
    print("  CALIBRATION (home-win probability bins, Elo)")
    print("=" * 72)
    centers, freq = calibration_curve(probs, outcomes, n_bins=6, class_idx=0)
    print(f"\n  {'Bin center':>12} {'Emp. freq':>12} {'N samples':>12}  {'Bias':>8}")
    print("  " + "-" * 50)
    p_home_col = probs[:, 0]
    bins = np.linspace(0, 1, 7)
    for i, (c, f) in enumerate(zip(centers, freq)):
        lo, hi = bins[i], bins[i + 1]
        n = int(((p_home_col >= lo) & (p_home_col < (hi if i < 5 else hi + 1e-9))).sum())
        if np.isnan(f):
            print(f"  {c:>12.2f} {'—':>12} {n:>12}")
        else:
            bias = f - c
            print(f"  {c:>12.2f} {f:>12.3f} {n:>12}  {bias:>+8.3f}")

    # Team strength rankings — filter to teams with >= MIN_MATCHES in training set
    MIN_MATCHES = 60
    appearances = pd.concat(
        [df_train["home_team"], df_train["away_team"]]
    ).value_counts()
    established = set(appearances[appearances >= MIN_MATCHES].index)

    strengths = summarize_team_strengths(idata, team_index)
    strengths["n_matches"] = strengths["team"].map(lambda t: int(appearances.get(t, 0)))
    strengths_filtered = strengths[strengths["team"].isin(established)].reset_index(drop=True)

    # --- Ranking 1: att − def (overall balance) ---
    print("\n" + "=" * 72)
    print(f"  RANKING A: att − def  (balance, ≥{MIN_MATCHES} training matches)")
    print(f"  {len(established)} teams qualify of {n_teams} total")
    print("=" * 72)
    print(f"\n  {'Rank':>4}  {'Team':<26} {'att':>8} {'def':>8}  {'net':>7}  n   HDI 80% (att)")
    print("  " + "-" * 78)
    by_net = strengths_filtered.copy()
    by_net["net"] = by_net["att_mean"] - by_net["def_mean"]
    by_net = by_net.sort_values("net", ascending=False).reset_index(drop=True)
    for i, row in by_net.head(25).iterrows():
        bar = "▏" * max(0, int(row["net"] * 15))
        print(
            f"  {i+1:>4}  {row['team']:<26} {row['att_mean']:>+8.3f} {row['def_mean']:>+8.3f}"
            f"  {row['net']:>+7.3f}  {row['n_matches']:>3}"
            f"  [{row['att_hdi_low']:+.2f}, {row['att_hdi_high']:+.2f}]  {bar}"
        )

    # --- Ranking 2: att only (schedule-agnostic attack strength) ---
    print("\n" + "=" * 72)
    print(f"  RANKING B: att only  (attack strength, ≥{MIN_MATCHES} training matches)")
    print(f"  Avoids schedule bias — strong sides score against anyone")
    print("=" * 72)
    print(f"\n  {'Rank':>4}  {'Team':<26} {'att':>8}  {'def':>8}  n   HDI 80% (att)")
    print("  " + "-" * 72)
    by_att = strengths_filtered.sort_values("att_mean", ascending=False).reset_index(drop=True)
    for i, row in by_att.head(25).iterrows():
        net = row["att_mean"] - row["def_mean"]
        bar = "▏" * max(0, int(row["att_mean"] * 15))
        print(
            f"  {i+1:>4}  {row['team']:<26} {row['att_mean']:>+8.3f}  {row['def_mean']:>+8.3f}"
            f"  {row['n_matches']:>3}"
            f"  [{row['att_hdi_low']:+.2f}, {row['att_hdi_high']:+.2f}]  {bar}"
        )

    # Spotlight: specific teams of interest
    SPOTLIGHT = ["Argentina", "France", "Brazil", "Spain", "Portugal", "England"]
    print("\n" + "=" * 72)
    print("  SPOTLIGHT TEAMS — rank in both lists")
    print("=" * 72)
    print(f"\n  {'Team':<26} {'Rank A (att−def)':>18} {'net':>7}  {'Rank B (att only)':>18} {'att':>7}  n")
    print("  " + "-" * 82)
    for team in SPOTLIGHT:
        row_a = by_net[by_net["team"] == team]
        row_b = by_att[by_att["team"] == team]
        if row_a.empty or row_b.empty:
            # team didn't meet the MIN_MATCHES threshold
            all_row = strengths[strengths["team"] == team]
            n_m = int(all_row["n_matches"].values[0]) if not all_row.empty else 0
            print(f"  {team:<26} {'below threshold':>18}  {'—':>7}  {'below threshold':>18}  {'—':>7}  {n_m}")
            continue
        rank_a = int(row_a.index[0]) + 1
        rank_b = int(row_b.index[0]) + 1
        net = float(row_a["net"].values[0])
        att = float(row_b["att_mean"].values[0])
        n_m = int(row_a["n_matches"].values[0])
        print(f"  {team:<26} {rank_a:>18}  {net:>+7.3f}  {rank_b:>18}  {att:>+7.3f}  {n_m}")

    print("\n" + "=" * 72)
    correct_n = int(correct_mask.sum())
    total_n = len(mdf)
    print(
        f"  Summary (Elo): {correct_n}/{total_n} matches correctly predicted  "
        f"({correct_n/total_n:.1%})"
    )
    print(
        f"                 Elo RPS {rps_model:.4f} vs uniform {rps_uni:.4f} "
        f"({'better' if rps_model < rps_uni else 'worse'} by {abs(rps_model - rps_uni):.4f})"
    )
    print(
        f"                 Elo accuracy: {acc_model:.1%}   "
        f"Bayes accuracy: {acc_bayes:.1%}   "
        f"Lift: {acc_model - acc_bayes:+.1%}"
    )
    print("=" * 72)


if __name__ == "__main__":
    main()
