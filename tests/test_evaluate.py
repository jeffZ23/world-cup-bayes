"""Tests for wcb.evaluate."""

from __future__ import annotations

import numpy as np
import pytest

from wcb.evaluate import (
    accuracy,
    brier_score,
    calibration_curve,
    ranked_probability_score,
)


# ---------------------------------------------------------------------------
# Hand-computed RPS / Brier sanity checks
# ---------------------------------------------------------------------------


def test_rps_perfect_forecast_is_zero():
    probs = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    outcomes = np.array([0, 2])
    assert ranked_probability_score(probs, outcomes) == pytest.approx(0.0)


def test_rps_uniform_forecast():
    """RPS for uniform forecast on 3-class ordinal problem.

    Hand calc with outcome=0 (home win): cdf_pred = [1/3, 2/3, 1],
    cdf_true = [1, 1, 1]. Sq diffs at k=0,1: (2/3)², (1/3)². Sum = 5/9.
    Divide by (K-1)=2: 5/18.
    """
    probs = np.array([[1 / 3, 1 / 3, 1 / 3]])
    outcomes = np.array([0])
    assert ranked_probability_score(probs, outcomes) == pytest.approx(5 / 18)


def test_rps_penalises_ordinal_distance():
    """Predicting 'away win' when actual is 'home win' must score worse than
    predicting 'draw' (one ordinal step away)."""
    correct_close = np.array([[0.0, 1.0, 0.0]])  # predicts draw
    far = np.array([[0.0, 0.0, 1.0]])             # predicts away (2 steps off)
    outcomes = np.array([0])
    assert (
        ranked_probability_score(correct_close, outcomes)
        < ranked_probability_score(far, outcomes)
    )


def test_brier_perfect_forecast_is_zero():
    probs = np.array([[1.0, 0.0, 0.0]])
    outcomes = np.array([0])
    assert brier_score(probs, outcomes) == pytest.approx(0.0)


def test_brier_uniform_forecast():
    """Uniform on 3 classes with outcome 0: (1/3-1)² + (1/3)² + (1/3)² = 4/9 + 2/9 = 6/9 = 2/3."""
    probs = np.array([[1 / 3, 1 / 3, 1 / 3]])
    outcomes = np.array([0])
    assert brier_score(probs, outcomes) == pytest.approx(2 / 3)


def test_accuracy():
    probs = np.array([[0.7, 0.2, 0.1], [0.1, 0.6, 0.3], [0.1, 0.1, 0.8]])
    outcomes = np.array([0, 0, 2])  # second is wrong
    assert accuracy(probs, outcomes) == pytest.approx(2 / 3)


def test_calibration_curve_perfect_predictions():
    """If probability = empirical frequency by construction, the curve lies on y=x."""
    rng = np.random.default_rng(0)
    n = 20_000
    p = rng.uniform(0, 1, n)
    u = rng.uniform(0, 1, n)
    # Outcome 0 with probability p exactly; otherwise outcome 1.
    outcomes = np.where(u < p, 0, 1)
    probs = np.column_stack([p, 1 - p, np.zeros(n)])
    centers, freq = calibration_curve(probs, outcomes, n_bins=10, class_idx=0)
    valid = ~np.isnan(freq)
    assert np.abs(freq[valid] - centers[valid]).mean() < 0.02
