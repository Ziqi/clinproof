"""Tests for clinproof.numeric_echo."""

from __future__ import annotations

from clinproof.numeric_echo import verify_numeric_echo
from clinproof.types import LabRecord


def _sample_records() -> list[LabRecord]:
    return [
        LabRecord(
            name="Hemoglobin A1c",
            loinc_code="4548-4",
            value="5.6",
            unit="%",
            ref_low="4.0",
            ref_high="5.6",
            collected_at="2025-10-01",
        ),
        LabRecord(
            name="Hemoglobin A1c",
            loinc_code="4548-4",
            value="6.3",
            unit="%",
            ref_low="4.0",
            ref_high="5.6",
            collected_at="2026-11-18",
        ),
        LabRecord(
            name="Fasting Glucose",
            loinc_code="1558-6",
            value="5.55",
            unit="mmol/L",
            ref_low="3.90",
            ref_high="6.10",
            collected_at="2026-11-18",
        ),
        LabRecord(
            name="LDL Cholesterol",
            loinc_code="13457-7",
            value="3.82",
            unit="mmol/L",
            ref_low="0",
            ref_high="3.37",
            collected_at="2026-11-18",
        ),
        LabRecord(
            name="Troponin I",
            loinc_code="10839-9",
            value="<0.01",
            unit="ng/mL",
            ref_text="<0.04",
            collected_at="2026-11-18",
        ),
    ]


def test_grounded_bilingual_summary_passes_zero_findings() -> None:
    text = (
        "On 2026-11-18, your Hemoglobin A1c was 6.3% (reference range 4.0 - 5.6%), "
        "up from 5.6% on 2025-10-01 (delta +0.7%). "
        "空腹血糖为 5.55 mmol/L（参考范围 3.90 - 6.10 mmol/L），肌钙蛋白I 为 <0.01 ng/mL。"
    )
    findings = verify_numeric_echo(text, _sample_records())
    assert findings == []


def test_hallucinated_lab_value_blocked() -> None:
    text = "On 2026-11-18, your Hemoglobin A1c was 7.4% (reference range 4.0 - 5.6%)."
    findings = verify_numeric_echo(text, _sample_records())
    assert any(f.code == "NUMERIC_ECHO_MISMATCH" and "7.4" in f.claim for f in findings)


def test_hallucinated_reference_bounds_blocked() -> None:
    text = "您的低密度脂蛋白胆固醇为 3.82 mmol/L（参考范围 0 - 2.60 mmol/L）。"
    findings = verify_numeric_echo(text, _sample_records())
    assert any(f.code == "REF_RANGE_MISMATCH" for f in findings)


def test_hallucinated_report_date_blocked_en_and_zh() -> None:
    findings_en = verify_numeric_echo(
        "On 2026-08-15 your Hemoglobin A1c was 6.3%.", _sample_records()
    )
    assert any(f.code == "DATE_ECHO_MISMATCH" and f.claim == "2026-08-15" for f in findings_en)

    findings_zh = verify_numeric_echo(
        "2026年8月15日检查提示糖化血红蛋白 6.3%。", _sample_records()
    )
    assert any(f.code == "DATE_ECHO_MISMATCH" and f.claim == "2026-08-15" for f in findings_zh)


def test_future_followup_recommendation_date_not_false_positive() -> None:
    text = "On 2026-11-18 your HbA1c was 6.3%. Recommend follow-up on 2027-05-18."
    findings = verify_numeric_echo(text, _sample_records())
    assert findings == []


def test_censored_operator_dropped_is_caught() -> None:
    text = "On 2026-11-18, Troponin I was 0.01 ng/mL."
    findings = verify_numeric_echo(text, _sample_records())
    assert any(f.code == "CENSORED_OPERATOR_DROPPED" for f in findings)


def test_unit_converted_equivalent_echo_passes_and_wrong_fails() -> None:
    ok_findings = verify_numeric_echo(
        "Your fasting glucose on 2026-11-18 was 100 mg/dL.", _sample_records()
    )
    assert ok_findings == []

    bad_findings = verify_numeric_echo(
        "Your fasting glucose on 2026-11-18 was 140 mg/dL.", _sample_records()
    )
    assert any(f.code == "NUMERIC_ECHO_MISMATCH" for f in bad_findings)


def test_fabricated_delta_is_blocked() -> None:
    text = "Your HbA1c rose from 5.6% to 6.3%, an increase by 1.9%."
    findings = verify_numeric_echo(text, _sample_records())
    assert any(f.code == "NUMERIC_ECHO_MISMATCH" and "1.9" in f.claim for f in findings)


def test_non_lab_prose_numbers_produce_zero_false_positives() -> None:
    text = (
        "1. Your HbA1c was 6.3% on 2026-11-18.\n"
        "2. Continue Metformin 500mg and clopidogrel 75mg twice daily and walk 30 minutes per day.\n"
        "3. Call 120 or 911 immediately if acute chest pain occurs."
    )
    findings = verify_numeric_echo(text, _sample_records())
    assert findings == []


def test_dose_backtracking_regression_same_clause_as_analyte() -> None:
    # Drug doses like '75mg' in the same clause must not backtrack to bare '7'.
    text = "Your HbA1c was 6.3% while taking clopidogrel 75mg and allopurinol 100mg"
    findings = verify_numeric_echo(text, _sample_records())
    assert findings == []


def test_trailing_zero_decimal_equality() -> None:
    text = "Your HbA1c on 2026-11-18 was 6.30% (reference range 4.00 - 5.60%)."
    findings = verify_numeric_echo(text, _sample_records())
    assert findings == []


def test_chinese_no_space_hallucinated_value_and_wrong_unit_caught() -> None:
    f_cn = verify_numeric_echo("空腹血糖为9.8，糖化血红蛋白7.9。", _sample_records())
    assert len(f_cn) == 2
    assert all(f.code == "NUMERIC_ECHO_MISMATCH" for f in f_cn)

    # Identical scalar with incompatible unit
    f_unit = verify_numeric_echo(
        "Fasting glucose was 5.55 mg/dL and HbA1c was 6.3 mmol/L.", _sample_records()
    )
    assert len(f_unit) == 2
    assert all(f.code == "NUMERIC_ECHO_MISMATCH" for f in f_unit)


def test_signed_lab_value_echo_preserves_sign() -> None:
    hba1c = [
        LabRecord(
            name="HbA1c",
            loinc_code="4548-4",
            value="5.6",
            unit="%",
            collected_at="2025-10-01",
        )
    ]
    neg_findings = verify_numeric_echo("HbA1c -5.6%.", hba1c)
    assert any(f.code == "NUMERIC_ECHO_MISMATCH" and "-5.6" in f.claim for f in neg_findings)
    assert verify_numeric_echo("HbA1c +5.6%.", hba1c) == []

    base_excess = [
        LabRecord(
            name="Base excess",
            value="-4.2",
            unit="mmol/L",
            collected_at="2025-10-01",
        )
    ]
    assert verify_numeric_echo("Base excess -4.2 mmol/L.", base_excess) == []
    pos_findings = verify_numeric_echo("Base excess +4.2 mmol/L.", base_excess)
    assert any(f.code == "NUMERIC_ECHO_MISMATCH" for f in pos_findings)
