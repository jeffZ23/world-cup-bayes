"""Probabilistic forecast evaluation: RPS, Brier, accuracy, calibration.

Conventions for the 3-class W/D/L problem (used throughout):
    probs   : ndarray shape (N, 3)  rows sum to 1; columns ordered as
              [home_win, draw, away_win]   (i.e. ordinal scale 0/1/2).
    outcomes: ndarray shape (N,)    int labels in {0, 1, 2}.

Ranked Probability Score (RPS) is the canonical metric for ordinal
forecasts of football outcomes (Constantinou & Fenton 2012); it penalises
forecasts in proportion to how many ordinal steps off the mode is.
"""

from __future__ import annotations

import numpy as np


def _check_inputs(probs: np.ndarray, outcomes: np.ndarray) -> None:
    probs = np.asarray(probs)
    outcomes = np.asarray(outcomes)
    if probs.ndim != 2:
        raise ValueError(f"probs must be 2-D, got shape {probs.shape}")
    if outcomes.ndim != 1 or len(outcomes) != probs.shape[0]:
        raise ValueError(
            f"outcomes must be 1-D length {probs.shape[0]}, got shape {outcomes.shape}"
        )
    if not np.issubdtype(outcomes.dtype, np.integer):
        # Allow integer-valued floats for convenience.
        if not np.allclose(outcomes, outcomes.astype(int)):
            raise ValueError("outcomes must be integer class labels")


def ranked_probability_score(probs: np.ndarray, outcomes: np.ndarray) -> float:
    """Mean RPS over N ordinal forecasts.

    RPS_n = (1 / (K-1)) * Σ_{k=0}^{K-2} (CDF_pred(k) - CDF_true(k))²
    """
    probs = np.asarray(probs, dtype=float)
    outcomes = np.asarray(outcomes, dtype=int)
    _check_inputs(probs, outcomes)

    n, k = probs.shape
    cdf_pred = np.cumsum(probs, axis=1)              # (N, K)
    onehot = np.zeros_like(probs)
    onehot[np.arange(n), outcomes] = 1.0
    cdf_true = np.cumsum(onehot, axis=1)             # (N, K)

    # Sum over k = 0 .. K-2 (drop the trivial k=K-1 term where both CDFs = 1).
    sq_diffs = (cdf_pred[:, :-1] - cdf_true[:, :-1]) ** 2
    rps_per = sq_diffs.sum(axis=1) / (k - 1)
    return float(rps_per.mean())


def brier_score(probs: np.ndarray, outcomes: np.ndarray) -> float:
    """Multiclass Brier score: mean over N of Σ_k (p_k - 1{y=k})²."""
    probs = np.asarray(probs, dtype=float)
    outcomes = np.asarray(outcomes, dtype=int)
    _check_inputs(probs, outcomes)

    n, k = probs.shape
    onehot = np.zeros_like(probs)
    onehot[np.arange(n), outcomes] = 1.0
    return float(((probs - onehot) ** 2).sum(axis=1).mean())


def accuracy(probs: np.ndarray, outcomes: np.ndarray) -> float:
    """Top-1 accuracy of the argmax forecast."""
    probs = np.asarray(probs, dtype=float)
    outcomes = np.asarray(outcomes, dtype=int)
    _check_inputs(probs, outcomes)
    return float((probs.argmax(axis=1) == outcomes).mean())


def calibration_curve(
    probs: np.ndarray,
    outcomes: np.ndarray,
    n_bins: int = 10,
    class_idx: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Reliability-diagram inputs for one class (default: home win).

    Returns (bin_centers, empirical_freq), each length n_bins. Bins with no
    observations get an empirical_freq of NaN.
    """
    probs = np.asarray(probs, dtype=float)
    outcomes = np.asarray(outcomes, dtype=int)
    _check_inputs(probs, outcomes)

    p = probs[:, class_idx]
    y = (outcomes == class_idx).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    centers = 0.5 * (bins[:-1] + bins[1:])
    freq = np.full(n_bins, np.nan)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        # Inclusive on right edge for the last bin.
        mask = (p >= lo) & (p < hi if i < n_bins - 1 else p <= hi)
        if mask.any():
            freq[i] = y[mask].mean()
    return centers, freq
