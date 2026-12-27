"""Unit tests for Metaculus CDF invariants and proper scoring rules."""

import math
from madoka_forecast.cdf import (
    QuestionScaling,
    binary_baseline_score,
    binary_brier_score,
    binary_log_score,
    cdf_from_quantiles,
    cdf_from_samples,
    continuous_log_score,
    validate_cdf,
)


def test_open_bounds_numeric_cdf_from_samples():
    scaling = QuestionScaling(
        range_min=30000,
        range_max=70000,
        open_lower_bound=True,
        open_upper_bound=True,
        inbound_outcome_count=200,
    )
    samples = [48000 + 250 * i for i in range(-10, 11)]
    cdf = cdf_from_samples(samples, scaling)
    assert len(cdf) == 201
    assert validate_cdf(cdf, scaling) == []
    # Median near 48000 -> grid index 90 (30000 + 90*200 = 48000)
    assert 0.42 < cdf[90] < 0.58


def test_closed_bounds_discrete_cdf_from_samples():
    scaling = QuestionScaling(
        range_min=0.5,
        range_max=5.5,
        open_lower_bound=False,
        open_upper_bound=False,
        inbound_outcome_count=5,
        continuous_range=(0.5, 1.5, 2.5, 3.5, 4.5, 5.5),
    )
    samples = [3.0] * 50  # degenerate ensemble -> must still be strictly valid!
    cdf = cdf_from_samples(samples, scaling)
    assert len(cdf) == 6
    assert validate_cdf(cdf, scaling) == []
    assert cdf[0] == 0.0
    assert cdf[-1] == 1.0


def test_cdf_from_quantiles_log_scale():
    scaling = QuestionScaling(
        range_min=10.0,
        range_max=1000.0,
        zero_point=0.0,
        open_lower_bound=True,
        open_upper_bound=True,
        inbound_outcome_count=200,
    )
    cdf = cdf_from_quantiles({0.1: 50.0, 0.5: 150.0, 0.9: 400.0}, scaling)
    assert validate_cdf(cdf, scaling) == []
    # Grid should be geometric: midpoint index 100 is sqrt(10 * 1000) = 100
    assert math.isclose(scaling.grid()[100], 100.0, rel_tol=1e-6)


def test_scoring_sanity():
    assert math.isclose(binary_brier_score(0.5, True), 0.25)
    assert math.isclose(binary_baseline_score(0.5, True), 0.0)
    assert binary_log_score(0.8, True) > binary_log_score(0.5, True)

    scaling = QuestionScaling(0.0, 100.0, True, True, 200)
    sharp = cdf_from_quantiles({0.1: 45.0, 0.5: 50.0, 0.9: 55.0}, scaling)
    wide = cdf_from_quantiles({0.1: 10.0, 0.5: 50.0, 0.9: 90.0}, scaling)
    assert continuous_log_score(sharp, scaling, 50.0) > continuous_log_score(wide, scaling, 50.0)
    # Tail safety: wide beats sharp on surprise outcome
    assert continuous_log_score(wide, scaling, 85.0) > continuous_log_score(sharp, scaling, 85.0)
