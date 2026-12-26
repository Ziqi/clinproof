"""Tests for clinproof.trend_lock."""

from __future__ import annotations

from decimal import Decimal

import pytest

from clinproof.trend_lock import compute_trend, verify_trend_lock
from clinproof.types import LabRecord, TrendDirectionMismatch


def _hba1c_rising() -> list[LabRecord]:
    return [
        LabRecord(name="Hemoglobin A1c", loinc_code="4548-4", value="6.3", unit="%", ref_low="4.0", ref_high="5.6", collected_at="2026-11-18"),
        LabRecord(name="Hemoglobin A1c", loinc_code="4548-4", value="5.6", unit="%", ref_low="4.0", ref_high="5.6", collected_at="2025-05-18"),
        LabRecord(name="Hemoglobin A1c", loinc_code="4548-4", value="5.9", unit="%", ref_low="4.0", ref_high="5.6", collected_at="2026-02-18"),
    ]


def test_compute_trend_sorts_chronologically_and_computes_ols_slope() -> None:
    trends = compute_trend(_hba1c_rising())
    tr = trends["4548-4"]
    assert tr.point_count == 3
    assert tr.prev_value == "5.9" and tr.curr_value == "6.3"
    assert tr.delta == Decimal("0.4")
    assert tr.direction == "UP"
    assert tr.strict_direction == "UP"
    assert tr.clinical_trajectory == "WORSENED"
    assert tr.slope_per_step is not None and tr.slope_per_step > Decimal("0")
    assert tr.slope_per_day is not None and tr.slope_per_day > Decimal("0")


def test_compute_trend_normalizes_mixed_units_before_direction() -> None:
    recs = [
        LabRecord(name="Fasting Glucose", loinc_code="1558-6", value="100", unit="mg/dL", collected_at="2025-06-01"),
        LabRecord(name="Fasting Glucose", loinc_code="1558-6", value="6.2", unit="mmol/L", collected_at="2026-06-01"),
    ]
    tr = compute_trend(recs)["1558-6"]
    assert tr.direction == "UP"
    assert tr.delta is not None and tr.delta > Decimal("0.6")


def test_verify_trend_lock_blocks_opposite_direction_and_raises_strict() -> None:
    bad_en = "Good news: your Hemoglobin A1c decreased steadily this year."
    findings = verify_trend_lock(bad_en, _hba1c_rising())
    assert len(findings) == 1
    assert findings[0].code == "TREND_DIRECTION_MISMATCH"
    assert findings[0].severity == "CRITICAL"

    with pytest.raises(TrendDirectionMismatch) as exc_info:
        verify_trend_lock(bad_en, _hba1c_rising(), strict=True)
    assert len(exc_info.value.findings) == 1

    bad_zh = "您的糖化血红蛋白较前明显下降。"
    with pytest.raises(TrendDirectionMismatch):
        verify_trend_lock(bad_zh, _hba1c_rising(), strict=True)


def test_verify_trend_lock_blocks_false_stable_claim_on_large_shift() -> None:
    text = "Your HbA1c remained stable over the past checkups."
    findings = verify_trend_lock(text, _hba1c_rising())
    assert any(f.code == "TREND_DIRECTION_MISMATCH" for f in findings)


def test_verify_trend_lock_blocks_direction_on_flat_series() -> None:
    flat_recs = [
        LabRecord(name="Creatinine", loinc_code="2160-0", value="82", unit="umol/L", collected_at="2025-06-01"),
        LabRecord(name="Creatinine", loinc_code="2160-0", value="82", unit="umol/L", collected_at="2026-06-01"),
    ]
    assert verify_trend_lock("血肌酐保持稳定。", flat_recs) == []
    bad = verify_trend_lock("血肌酐较去年明显升高。", flat_recs)
    assert any(f.code == "TREND_DIRECTION_MISMATCH" for f in bad)


def test_verify_trend_lock_clinical_valence_high_vs_low_biomarker() -> None:
    # Above upper reference bound: rising HbA1c is WORSENED.
    bad_high = verify_trend_lock("糖化血红蛋白较前有所好转。", _hba1c_rising())
    assert any(f.code == "TREND_VALENCE_MISMATCH" for f in bad_high)

    # Below lower reference bound: rising 25-OH Vitamin D toward range is IMPROVED.
    vitd_recs = [
        LabRecord(name="25-OH Vitamin D", loinc_code="1989-3", value="22.4", unit="ng/mL", ref_low="30", ref_high="100", collected_at="2025-05-01"),
        LabRecord(name="25-OH Vitamin D", loinc_code="1989-3", value="36.8", unit="ng/mL", ref_low="30", ref_high="100", collected_at="2026-05-01"),
    ]
    assert verify_trend_lock("您的25-羟基维生素D明显升高并有所好转。", vitd_recs) == []
    bad_low = verify_trend_lock("Your 25-OH Vitamin D worsened significantly.", vitd_recs)
    assert any(f.code == "TREND_VALENCE_MISMATCH" for f in bad_low)


def test_multi_analyte_contrastive_clause_zero_cross_bleed() -> None:
    recs = [
        LabRecord(name="LDL Cholesterol", loinc_code="13457-7", value="3.68", unit="mmol/L", collected_at="2025-05-01"),
        LabRecord(name="LDL Cholesterol", loinc_code="13457-7", value="2.75", unit="mmol/L", collected_at="2026-05-01"),
        LabRecord(name="Hemoglobin A1c", loinc_code="4548-4", value="5.6", unit="%", collected_at="2025-05-01"),
        LabRecord(name="Hemoglobin A1c", loinc_code="4548-4", value="6.3", unit="%", collected_at="2026-05-01"),
    ]
    assert verify_trend_lock("Your LDL-C decreased while HbA1c increased.", recs) == []
    bad = verify_trend_lock("Your LDL-C increased while HbA1c decreased.", recs)
    assert len(bad) == 2


def test_negated_direction_does_not_false_positive() -> None:
    assert verify_trend_lock("Your HbA1c did not decrease.", _hba1c_rising()) == []
    assert verify_trend_lock("您的糖化血红蛋白并未下降。", _hba1c_rising()) == []


def test_censored_overlapping_series_blocks_definite_direction_claim() -> None:
    recs = [
        LabRecord(name="PSA", loinc_code="2857-1", value="<0.5", unit="ng/mL", collected_at="2025-05-01"),
        LabRecord(name="PSA", loinc_code="2857-1", value="<1.0", unit="ng/mL", collected_at="2026-05-01"),
    ]
    tr = compute_trend(recs)["2857-1"]
    assert tr.direction == "INDETERMINATE"
    bad = verify_trend_lock("Your PSA increased over the past year.", recs)
    assert any(f.code == "TREND_DIRECTION_MISMATCH" for f in bad)


def test_three_point_macro_trajectory_and_span_anchoring() -> None:
    recs = [
        LabRecord(name="Hemoglobin A1c", loinc_code="4548-4", value="5.5", unit="%", ref_low="4.0", ref_high="5.6", collected_at="2024-01-10"),
        LabRecord(name="Hemoglobin A1c", loinc_code="4548-4", value="8.2", unit="%", ref_low="4.0", ref_high="5.6", collected_at="2026-06-01"),
        LabRecord(name="Hemoglobin A1c", loinc_code="4548-4", value="8.1", unit="%", ref_low="4.0", ref_high="5.6", collected_at="2026-06-08"),
    ]
    tr = compute_trend(recs)["4548-4"]
    assert tr.direction == "UP"
    assert tr.overall_direction == "UP"
    assert tr.recent_direction == "STABLE"
    assert tr.clinical_trajectory == "WORSENED"

    assert verify_trend_lock("Over the past two years, your HbA1c increased from 5.5% to 8.1%.", recs) == []
    assert verify_trend_lock("From 8.2% to 8.1%, your HbA1c decreased slightly.", recs) == []

    bad_macro = verify_trend_lock("Over the past two years, your HbA1c decreased.", recs)
    assert any(f.code == "TREND_DIRECTION_MISMATCH" and f.severity == "CRITICAL" for f in bad_macro)

    bad_unanchored = verify_trend_lock("Your HbA1c decreased.", recs)
    assert any(f.code == "TREND_DIRECTION_MISMATCH" for f in bad_unanchored)

    bad_anchored = verify_trend_lock("From 8.2% to 8.1%, your HbA1c increased.", recs)
    assert any(f.code == "TREND_DIRECTION_MISMATCH" for f in bad_anchored)

    bad_valence = verify_trend_lock("Over the past two years, your HbA1c improved.", recs)
    assert any(f.code == "TREND_VALENCE_MISMATCH" for f in bad_valence)
