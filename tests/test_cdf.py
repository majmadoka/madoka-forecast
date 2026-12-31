"""Unit tests for Metaculus CDF invariants, t5-PCHIP spline kernel, and proper scoring rules."""

import math
import random
from madoka_forecast.cdf import (
    QuestionScaling,
    binary_baseline_score,
    binary_brier_score,
    binary_log_score,
    cdf_from_quantiles,
    cdf_from_samples,
    continuous_baseline_score,
    continuous_log_score,
    inv_student_t_cdf,
    multiclass_baseline_score,
    multiclass_log_score,
    student_t_cdf,
    validate_cdf,
)


def test_exact_closed_form_student_t_cdfs_and_inverse():
    eps = 1e-5
    for df in (3, 4, 5, 6):
        for x in (-2.1, -0.5, 0.0, 1.3, 3.7):
            num_pdf = (student_t_cdf(x + eps, df) - student_t_cdf(x - eps, df)) / (2.0 * eps)
            exact_pdf = (
                math.gamma((df + 1) / 2) / (math.sqrt(df * math.pi) * math.gamma(df / 2))
            ) * ((1.0 + (x * x) / df) ** (-(df + 1) / 2))
            assert math.isclose(num_pdf, exact_pdf, abs_tol=1e-7)
        for p in (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99):
            z = inv_student_t_cdf(p, df)
            assert math.isclose(student_t_cdf(z, df), p, abs_tol=1e-9)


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


def test_cdf_from_quantiles_log_scale_and_edge_cases():
    scaling = QuestionScaling(
        range_min=10.0,
        range_max=1000.0,
        zero_point=0.0,
        open_lower_bound=True,
        open_upper_bound=True,
        inbound_outcome_count=200,
    )
    cdf = cdf_from_quantiles({0.05: 35.0, 0.2: 65.0, 0.5: 150.0, 0.8: 310.0, 0.95: 550.0}, scaling)
    assert validate_cdf(cdf, scaling) == []
    # Grid should be geometric: midpoint index 100 is sqrt(10 * 1000) = 100
    assert math.isclose(scaling.grid()[100], 100.0, rel_tol=1e-6)
    # 2-point minimal quantiles & sub-zero_point value should never crash
    cdf_2pt = cdf_from_quantiles({0.1: -5.0, 0.9: 400.0}, scaling)
    assert validate_cdf(cdf_2pt, scaling) == []

    # Duplicate/tied quantile anchors on tight discrete grid must still validate
    disc = QuestionScaling(0.5, 5.5, False, False, 5, continuous_range=(0.5, 1.5, 2.5, 3.5, 4.5, 5.5))
    cdf_tied = cdf_from_quantiles({0.05: 2.0, 0.2: 3.0, 0.5: 3.0, 0.8: 4.0, 0.95: 5.0}, disc)
    assert validate_cdf(cdf_tied, disc) == []


def test_t5_pchip_exact_recovery_and_smooth_tails():
    sc = QuestionScaling(0.0, 100.0, True, True, 200)
    # Anchors from exact Student-t(df=5, loc=50, scale=8)
    q = {p: 50.0 + 8.0 * inv_student_t_cdf(p, df=5) for p in (0.05, 0.20, 0.50, 0.80, 0.95)}
    cdf = cdf_from_quantiles(q, sc, latent_df=5.0, uniform_mix=0.0)
    assert validate_cdf(cdf, sc) == []
    # Exact recovery at every interior grid point (within rounding/min_step tolerance)
    for idx in (40, 80, 100, 120, 160):
        x = sc.grid()[idx]
        expected = student_t_cdf((x - 50.0) / 8.0, df=5)
        assert abs(cdf[idx] - expected) < 5e-4

    # Heavy-tail check: t5-PCHIP produces much higher average log score on calibrated draws
    # than a flat uniform baseline (positive continuous_baseline_score).
    rng = random.Random(42)
    scores = [continuous_baseline_score(cdf, sc, rng.gauss(50.0, 10.0)) for _ in range(500)]
    assert sum(scores) / len(scores) > 70.0


def test_scoring_sanity():
    assert math.isclose(binary_brier_score(0.5, True), 0.25)
    assert math.isclose(binary_baseline_score(0.5, True), 0.0)
    assert binary_log_score(0.8, True) > binary_log_score(0.5, True)

    # Multiple choice: uniform 1/4 gives baseline 0.0, confident right gives > 0
    mc_uni = {"A": 0.25, "B": 0.25, "C": 0.25, "D": 0.25}
    assert math.isclose(multiclass_baseline_score(mc_uni, "A"), 0.0, abs_tol=1e-6)
    assert math.isclose(multiclass_log_score(mc_uni, "A"), math.log(0.25), abs_tol=1e-6)
    assert multiclass_baseline_score({"A": 0.7, "B": 0.1, "C": 0.1, "D": 0.1}, "A") > 50.0

    scaling = QuestionScaling(0.0, 100.0, True, True, 200)
    sharp = cdf_from_quantiles({0.1: 45.0, 0.5: 50.0, 0.9: 55.0}, scaling)
    wide = cdf_from_quantiles({0.1: 10.0, 0.5: 50.0, 0.9: 90.0}, scaling)
    assert continuous_log_score(sharp, scaling, 50.0) > continuous_log_score(wide, scaling, 50.0)
    assert continuous_baseline_score(sharp, scaling, 50.0) > continuous_baseline_score(wide, scaling, 50.0)
    # Tail safety: wide beats sharp on surprise outcome
    assert continuous_log_score(wide, scaling, 85.0) > continuous_log_score(sharp, scaling, 85.0)
    # Out-of-bounds continuous baseline sanity: sharp loses badly while wide (>5% tail mass) beats sharp
    assert continuous_baseline_score(sharp, scaling, "above_upper_bound") < 0.0
    assert continuous_baseline_score(wide, scaling, "above_upper_bound") > continuous_baseline_score(
        sharp, scaling, "above_upper_bound"
    )
