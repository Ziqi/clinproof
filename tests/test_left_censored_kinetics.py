"""Tests for clinproof.left_censored_kinetics (pure synthetic vectors)."""

from __future__ import annotations

from decimal import Decimal

import pytest

from clinproof import (
    KineticsPoint,
    UnitDimensionMismatchError,
    analyze_left_censored_kinetics,
    verify_left_censored_kinetics,
)


def test_all_left_censored_series_reports_undetectable_nadir() -> None:
    pts = [
        {"collected_at": "2026-01-10", "value": "<0.008", "unit": "ng/mL"},
        {"collected_at": "2026-04-10", "value": "<0.008", "unit": "ng/mL"},
        {"collected_at": "2026-07-10", "value": "<=0.010", "unit": "ng/mL"},
    ]
    res = analyze_left_censored_kinetics(pts, analyte="SYNTH-USM", nadir_threshold="0.02")
    assert res.status == "UNDETECTABLE_NADIR"
    assert res.total_points == 3
    assert res.censored_points == 3
    assert res.uncensored_points == 0
    assert res.log_slope_per_day is None
    assert res.doubling_time_days is None
    assert res.half_life_days is None


def test_single_uncensored_after_lloq_never_fabricates_doubling_time() -> None:
    pts = [
        {"collected_at": "2026-01-01", "value": "<0.008", "unit": "ng/mL"},
        {"collected_at": "2026-04-01", "value": "<0.008", "unit": "ng/mL"},
        {"collected_at": "2026-07-01", "value": "0.035", "unit": "ng/mL"},
    ]
    res, findings = verify_left_censored_kinetics(
        "SYNTH-USM doubling time is 42.5 days based on rising trajectory.",
        pts,
        analyte="SYNTH-USM",
    )
    assert res.status == "INSUFFICIENT_UNCENSORED_POINTS"
    assert res.uncensored_points == 1
    assert res.censored_points == 2
    assert res.doubling_time_days is None
    assert any(f.code == "CENSORED_DOUBLING_TIME_FABRICATED" and f.severity == "CRITICAL" for f in findings)


def test_exact_exponential_rise_computes_exact_doubling_time_and_slope() -> None:
    pts = [
        KineticsPoint(collected_at="2026-01-01", value="0.025", unit="ng/mL"),
        KineticsPoint(collected_at="2026-04-01", value="0.050", unit="ng/mL"),
        KineticsPoint(collected_at="2026-06-30", value="0.100", unit="ng/mL"),
    ]
    res = analyze_left_censored_kinetics(pts, analyte="SYNTH-USM")
    assert res.status == "BIOCHEMICAL_VELOCITY_VALID"
    assert res.active_segment_points == 3
    assert res.span_days == 180
    assert res.doubling_time_days == Decimal("90.00")
    assert res.log_slope_per_day == Decimal("0.007702")
    assert res.log_slope_ci95_low == res.log_slope_per_day
    assert res.log_slope_ci95_high == res.log_slope_per_day
    assert res.doubling_time_ci95_low == Decimal("90.00")
    assert res.doubling_time_ci95_high == Decimal("90.00")


def test_noisy_four_point_rise_computes_student_t_95_confidence_bounds() -> None:
    pts = [
        {"collected_at": "2026-01-01", "value": "0.040", "unit": "ng/mL"},
        {"collected_at": "2026-03-02", "value": "0.068", "unit": "ng/mL"},
        {"collected_at": "2026-05-01", "value": "0.092", "unit": "ng/mL"},
        {"collected_at": "2026-06-30", "value": "0.165", "unit": "ng/mL"},
    ]
    res = analyze_left_censored_kinetics(pts, analyte="SYNTH-USM")
    assert res.status == "BIOCHEMICAL_VELOCITY_VALID"
    assert res.log_slope_per_day is not None
    assert res.log_slope_ci95_low is not None
    assert res.log_slope_ci95_high is not None
    assert res.log_slope_ci95_low < res.log_slope_per_day < res.log_slope_ci95_high
    assert res.doubling_time_days is not None
    assert res.doubling_time_ci95_low is not None
    assert res.doubling_time_ci95_low < res.doubling_time_days
    if res.doubling_time_ci95_high is not None:
        assert res.doubling_time_days < res.doubling_time_ci95_high


def test_wide_variance_three_point_rise_handles_non_positive_lower_slope_bound() -> None:
    pts = [
        {"collected_at": "2026-01-01", "value": "0.050", "unit": "ng/mL"},
        {"collected_at": "2026-03-02", "value": "0.042", "unit": "ng/mL"},
        {"collected_at": "2026-05-01", "value": "0.110", "unit": "ng/mL"},
    ]
    res = analyze_left_censored_kinetics(pts, analyte="SYNTH-USM")
    assert res.status == "BIOCHEMICAL_VELOCITY_VALID"
    assert res.log_slope_ci95_low is not None and res.log_slope_ci95_low <= Decimal("0")
    assert res.doubling_time_ci95_low is not None
    assert res.doubling_time_ci95_high is None


def test_post_nadir_segment_isolation_ignores_pre_nadir_peak() -> None:
    pts = [
        {"collected_at": "2025-01-01", "value": "2.400", "unit": "ng/mL"},
        {"collected_at": "2025-04-01", "value": "0.150", "unit": "ng/mL"},
        {"collected_at": "2025-07-01", "value": "<0.010", "unit": "ng/mL"},
        {"collected_at": "2025-10-01", "value": "0.040", "unit": "ng/mL"},
        {"collected_at": "2025-12-30", "value": "0.080", "unit": "ng/mL"},
    ]
    res = analyze_left_censored_kinetics(pts, analyte="SYNTH-USM")
    assert res.status == "BIOCHEMICAL_VELOCITY_VALID"
    assert res.active_segment_points == 2
    assert res.span_days == 90
    assert res.doubling_time_days == Decimal("90.00")


def test_monotonic_decay_into_tail_lloq_computes_half_life() -> None:
    pts = [
        {"collected_at": "2026-01-01", "value": "0.800", "unit": "ng/mL"},
        {"collected_at": "2026-01-31", "value": "0.400", "unit": "ng/mL"},
        {"collected_at": "2026-03-02", "value": "0.200", "unit": "ng/mL"},
        {"collected_at": "2026-04-01", "value": "<0.020", "unit": "ng/mL"},
    ]
    res = analyze_left_censored_kinetics(pts, analyte="SYNTH-USM")
    assert res.status == "MONOTONIC_DECAY"
    assert res.active_segment_points == 3
    assert res.doubling_time_days is None
    assert res.half_life_days == Decimal("30.00")
    assert res.log_slope_per_day is not None and res.log_slope_per_day < Decimal("0")


def test_short_span_and_flat_uncensored_series_return_insufficient() -> None:
    short_pts = [
        {"collected_at": "2026-06-01", "value": "0.040", "unit": "ng/mL"},
        {"collected_at": "2026-06-08", "value": "0.080", "unit": "ng/mL"},
    ]
    res_short = analyze_left_censored_kinetics(short_pts, analyte="SYNTH-USM", min_span_days=14)
    assert res_short.status == "INSUFFICIENT_UNCENSORED_POINTS"
    assert res_short.doubling_time_days is None

    flat_pts = [
        {"collected_at": "2026-01-01", "value": "0.050", "unit": "ng/mL"},
        {"collected_at": "2026-04-01", "value": "0.050", "unit": "ng/mL"},
    ]
    res_flat = analyze_left_censored_kinetics(flat_pts, analyte="SYNTH-USM")
    assert res_flat.status == "INSUFFICIENT_UNCENSORED_POINTS"


def test_per_point_lloq_censoring_and_incompatible_units_error() -> None:
    pts = [
        {"collected_at": "2026-01-01", "value": "0.005", "unit": "ng/mL", "lloq": "0.010"},
        {"collected_at": "2026-04-01", "value": "0.009", "unit": "ng/mL", "lloq": "0.010"},
    ]
    res = analyze_left_censored_kinetics(pts, analyte="SYNTH-USM", nadir_threshold="0.010")
    assert res.status == "UNDETECTABLE_NADIR"
    assert res.censored_points == 2

    mixed_bad = [
        {"collected_at": "2026-01-01", "value": "0.040", "unit": "ng/mL"},
        {"collected_at": "2026-04-01", "value": "0.080", "unit": "U/L"},
    ]
    with pytest.raises(UnitDimensionMismatchError):
        analyze_left_censored_kinetics(mixed_bad, analyte="SYNTH-USM")

    # Malformed non-numeric LLOQ in dict input must fail closed with ValueError (never silently dropped).
    bad_lloq = [
        {"collected_at": "2026-01-01", "value": "0.005", "unit": "ng/mL", "lloq": "not-a-number"},
        {"collected_at": "2026-04-01", "value": "0.010", "unit": "ng/mL", "lloq": "not-a-number"},
    ]
    with pytest.raises(ValueError, match="lloq"):
        analyze_left_censored_kinetics(bad_lloq, analyte="SYNTH-USM")


def test_verify_doubling_time_mismatch_stage_ref_and_negation_guard() -> None:
    pts = [
        {"collected_at": "2026-01-01", "value": "0.050", "unit": "ng/mL"},
        {"collected_at": "2026-04-01", "value": "0.100", "unit": "ng/mL"},
        {"collected_at": "2026-06-30", "value": "0.200", "unit": "ng/mL"},
    ]
    _, findings_bad = verify_left_censored_kinetics(
        "SYNTH-USM doubling time is 10.0 months and the current result is within the normal range.",
        pts,
        analyte="SYNTH-USM",
        stage_action_threshold="0.20",
        suppress_healthy_ref=True,
    )
    codes = {f.code for f in findings_bad}
    assert "DOUBLING_TIME_MISMATCH" in codes
    assert "STAGE_REFERENCE_MISMATCH" in codes

    # Accurate doubling time + negated normal reference claim should yield 0 findings.
    _, findings_ok = verify_left_censored_kinetics(
        "SYNTH-USM doubling time is 3.0 months (~90 days); value 0.200 ng/mL is not within normal range.",
        pts,
        analyte="SYNTH-USM",
        stage_action_threshold="0.20",
        suppress_healthy_ref=True,
    )
    assert findings_ok == []

    # Negated doubling time statement on censored series must not trigger false positive.
    cens_pts = [
        {"collected_at": "2026-01-01", "value": "<0.008", "unit": "ng/mL"},
        {"collected_at": "2026-04-01", "value": "0.030", "unit": "ng/mL"},
    ]
    _, findings_neg = verify_left_censored_kinetics(
        "Cannot compute doubling time 40 days because earlier value is below LLOQ.",
        cens_pts,
        analyte="SYNTH-USM",
    )
    assert findings_neg == []


def test_loinc_compatible_units_auto_convert_including_lloq() -> None:
    # LOINC 1558-6 Glucose: 5.0 mmol/L = 90.08 mg/dL, 10.0 mmol/L = 180.16 mg/dL over 30 days -> Td = 30.00 d.
    pts = [
        {"collected_at": "2026-01-01", "value": "0.2", "unit": "mmol/L", "lloq": "0.5"},
        {"collected_at": "2026-02-01", "value": "5.0", "unit": "mmol/L"},
        {"collected_at": "2026-03-03", "value": "180.16", "unit": "mg/dL"},
    ]
    res = analyze_left_censored_kinetics(pts, analyte="1558-6")
    assert res.status == "BIOCHEMICAL_VELOCITY_VALID"
    assert res.censored_points == 1
    assert res.active_segment_points == 2
    assert res.doubling_time_days == Decimal("30.00")
