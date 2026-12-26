"""Tests for clinproof.censored_bounds."""

from __future__ import annotations

from decimal import Decimal

import pytest

from clinproof.censored_bounds import (
    compare_censored,
    compare_to_reference,
    parse_censored_value,
    parse_strict_decimal,
)


def test_parse_strict_decimal_rejects_nan_inf_bool_and_text() -> None:
    assert parse_strict_decimal("5.60") == Decimal("5.60")
    assert parse_strict_decimal("-2.5") == Decimal("-2.5")
    assert parse_strict_decimal("1,250.5") == Decimal("1250.5")
    assert parse_strict_decimal(float("nan")) is None
    assert parse_strict_decimal(float("inf")) is None
    assert parse_strict_decimal("NaN") is None
    assert parse_strict_decimal("Infinity") is None
    assert parse_strict_decimal(True) is None
    assert parse_strict_decimal("<0.5") is None
    assert parse_strict_decimal("阳性(2+)") is None


def test_parse_left_and_right_censored_intervals() -> None:
    lt = parse_censored_value("<0.5")
    assert lt.operator == "<"
    assert lt.value == Decimal("0.5")
    assert lt.lower == Decimal("0") and lt.lower_inclusive is True
    assert lt.upper == Decimal("0.5") and lt.upper_inclusive is False
    assert lt.is_censored and lt.is_quantitative

    lte = parse_censored_value("≤ 0.01")
    assert lte.operator == "<="
    assert lte.upper == Decimal("0.01") and lte.upper_inclusive is True

    gt = parse_censored_value(">1000↑")
    assert gt.operator == ">"
    assert gt.lower == Decimal("1000") and gt.lower_inclusive is False
    assert gt.upper is None


def test_parse_qualitative_bilingual_results() -> None:
    for neg in ("阴性(-)", "阴性", "Negative", "Non-reactive", "未检出", "Undetectable"):
        cv = parse_censored_value(neg)
        assert cv.operator == "QUALITATIVE"
        assert not cv.is_quantitative
        assert cv.qualitative_polarity == "NEGATIVE"

    for pos in ("阳性(2+)", "Positive", "3+", "检出"):
        cv = parse_censored_value(pos)
        assert cv.operator == "QUALITATIVE"
        assert cv.qualitative_polarity == "POSITIVE"

    for bord in ("弱阳性(±)", "Trace", "Borderline"):
        cv = parse_censored_value(bord)
        assert cv.operator == "QUALITATIVE"
        assert cv.qualitative_polarity == "BORDERLINE"


def test_negative_exact_number_is_not_qualitative() -> None:
    cv = parse_censored_value("-1.8")
    assert cv.is_exact
    assert cv.value == Decimal("-1.8")


def test_compare_to_reference_left_censored_normal_vs_indeterminate_vs_low() -> None:
    # Non-negative physical concentrations bound left-censored values at [0, v).
    assert compare_to_reference("<2.0", ref_low="0", ref_high="7.0") == "NORMAL"
    assert compare_to_reference("<0.01", ref_low="0.27", ref_high="4.20") == "LOW"
    assert compare_to_reference("<0.5", ref_low="0.27", ref_high="4.20") == "INDETERMINATE"


def test_compare_to_reference_right_censored_indeterminate_vs_high() -> None:
    # >60 straddles >=90 (could be 70 or 95), so it cannot be classified as LOW.
    assert compare_to_reference(">60", ref_text=">=90") == "INDETERMINATE"
    assert compare_to_reference(">95", ref_text=">=90") == "NORMAL"
    assert compare_to_reference(">1000", ref_text="<20") == "HIGH"


def test_compare_to_reference_open_vs_closed_boundary_exactness() -> None:
    assert compare_to_reference("<0.04", ref_text="<0.04") == "NORMAL"
    assert compare_to_reference("<=0.04", ref_text="<0.04") == "INDETERMINATE"
    assert compare_to_reference("0.04", ref_text="<0.04") == "HIGH"
    assert compare_to_reference("<3.5", ref_low="3.5", ref_high="5.3") == "LOW"
    assert compare_to_reference("<=3.5", ref_low="3.5", ref_high="5.3") == "INDETERMINATE"
    assert compare_to_reference("3.5", ref_low="3.5", ref_high="5.3") == "NORMAL"


def test_compare_to_reference_qualitative_polarity() -> None:
    assert compare_to_reference("阴性(-)", ref_text="阴性") == "NORMAL"
    assert compare_to_reference("阳性(2+)", ref_text="阴性") == "ABNORMAL"
    assert compare_to_reference("弱阳性(±)", ref_text="Negative") == "ABNORMAL"
    assert compare_to_reference("Positive", ref_text="Positive") == "NORMAL"


def test_blk_cp03_qualitative_polarity_not_inverted_by_inline_ref_or_normal() -> None:
    for abnormal_raw in (
        "Positive (ref: negative)",
        "Abnormal (above normal)",
        "阳性 (参考值: 阴性)",
        "Abnormal (below normal)",
    ):
        cv = parse_censored_value(abnormal_raw)
        assert cv.qualitative_polarity == "POSITIVE", f"Inverted polarity for {abnormal_raw!r}"
        assert compare_to_reference(abnormal_raw) == "ABNORMAL"

    for normal_raw in ("Non-reactive", "Not detected", "Undetectable", "未检出", "Normal"):
        cv = parse_censored_value(normal_raw)
        assert cv.qualitative_polarity == "NEGATIVE"
        assert compare_to_reference(normal_raw) == "NORMAL"


def test_compare_censored_strict_interval_ordering() -> None:
    assert compare_censored("<0.5", "0.5") == "UP"
    assert compare_censored("<=0.5", "0.5") == "INDETERMINATE"
    assert compare_censored("<0.5", "<1.0") == "INDETERMINATE"
    assert compare_censored(">1000", ">500") == "INDETERMINATE"
    assert compare_censored("5.0", ">10.0") == "UP"
    assert compare_censored(">100", "50") == "DOWN"
    assert compare_censored("6.3", "6.30") == "FLAT"
    assert compare_censored("阴性(-)", "阳性(+)") == "INDETERMINATE"


def test_censored_value_scale_preserves_operator() -> None:
    cv = parse_censored_value("<0.5")
    scaled = cv.scale(Decimal("88.4"))
    assert scaled.operator == "<"
    assert scaled.value == Decimal("44.20")
    assert scaled.upper == Decimal("44.20")
    assert scaled.upper_inclusive is False
    with pytest.raises(ValueError):
        cv.scale(Decimal("-1"))
