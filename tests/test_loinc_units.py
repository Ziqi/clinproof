"""Tests for clinproof.loinc_units."""

from __future__ import annotations

from decimal import Decimal

import pytest

from clinproof.loinc_units import (
    convert_censored_value,
    convert_unit,
    list_supported_loincs,
    normalize_unit,
    resolve_loinc,
)
from clinproof.types import UnitDimensionMismatchError, UnknownAnalyteError


def test_glucose_bidirectional_decimal_conversion() -> None:
    mg_dl = convert_unit("1558-6", "5.55", "mmol/L", "mg/dL", quantize="0.1")
    assert mg_dl == Decimal("100.0")
    mmol_l = convert_unit("空腹血糖", "100", "mg/dL", "mmol/L", quantize="0.01")
    assert mmol_l == Decimal("5.55")
    # Rational Decimal arithmetic preserves exact round-trip symmetry.
    rt = convert_unit("1558-6", convert_unit("1558-6", "7.0", "mmol/L", "mg/dL"), "mg/dL", "mmol/L", quantize="0.0001")
    assert rt == Decimal("7.0000")


def test_creatinine_unicode_micro_and_mgdl_conversion() -> None:
    assert convert_unit("2160-0", "1.0", "mg/dL", "umol/L", quantize="0.1") == Decimal("88.4")
    assert convert_unit("血肌酐", "88.4", "μmol/L", "mg/dL", quantize="0.01") == Decimal("1.00")
    assert convert_unit("Creatinine", "88.4", "µmol/L", "umol/L") == Decimal("88.4")


def test_cholesterol_and_triglycerides_conversions() -> None:
    assert convert_unit("13457-7", "130", "mg/dL", "mmol/L", quantize="0.01") == Decimal("3.36")
    assert convert_unit("总胆固醇", "5.18", "mmol/L", "mg/dL", quantize="0.1") == Decimal("200.3")
    assert convert_unit("2571-8", "150", "mg/dL", "mmol/L", quantize="0.01") == Decimal("1.69")


def test_bilirubin_hemoglobin_uric_acid_conversions() -> None:
    assert convert_unit("1975-2", "1.0", "mg/dL", "umol/L", quantize="0.1") == Decimal("17.1")
    assert convert_unit("718-7", "15.0", "g/dL", "g/L", quantize="0.1") == Decimal("150.0")
    assert convert_unit("血红蛋白", "161.14", "g/L", "mmol/L", quantize="0.01") == Decimal("10.00")
    assert convert_unit("3084-1", "7.0", "mg/dL", "umol/L", quantize="0.1") == Decimal("416.4")


def test_bun_vs_urea_distinct_molecular_weights() -> None:
    assert convert_unit("3094-0", "20", "mg/dL", "mmol/L", quantize="0.01") == Decimal("7.14")
    assert convert_unit("22664-7", "20", "mg/dL", "mmol/L", quantize="0.01") == Decimal("3.33")


def test_hba1c_affine_ngsp_ifcc_conversion() -> None:
    ifcc = convert_unit("4548-4", "6.5", "%", "mmol/mol", quantize="0.1")
    assert ifcc == Decimal("47.5")
    ngsp = convert_unit("糖化血红蛋白", "53.0", "mmol/mol", "%", quantize="0.1")
    assert ngsp == Decimal("7.0")


def test_vitamin_d_calcium_and_enzyme_kat_conversions() -> None:
    assert convert_unit("1989-3", "30", "ng/mL", "nmol/L", quantize="0.1") == Decimal("74.9")
    assert convert_unit("17861-6", "10.0", "mg/dL", "mmol/L", quantize="0.01") == Decimal("2.50")
    assert convert_unit("17861-6", "5.0", "mEq/L", "mmol/L", quantize="0.01") == Decimal("2.50")
    assert convert_unit("1742-6", "1.0", "ukat/L", "U/L", quantize="0.1") == Decimal("60.0")


def test_censored_value_unit_conversion() -> None:
    cv = convert_censored_value("2160-0", "<0.5", "mg/dL", "umol/L", quantize="0.1")
    assert cv.operator == "<"
    assert cv.value == Decimal("44.2")
    assert cv.raw == "<44.2"


def test_dimension_mismatch_hard_block() -> None:
    with pytest.raises(UnitDimensionMismatchError):
        convert_unit("1558-6", "5.5", "mmol/L", "U/L")
    with pytest.raises(UnitDimensionMismatchError):
        convert_unit("2160-0", "85", "umol/L", "%")
    with pytest.raises(UnitDimensionMismatchError):
        convert_unit("2823-3", "4.2", "mmol/L", "mg/dL")
    with pytest.raises(UnitDimensionMismatchError):
        convert_unit("4548-4", "6.2", "%", "mmol/L")


def test_unknown_analyte_and_bilingual_resolution() -> None:
    assert resolve_loinc("低密度脂蛋白胆固醇 (LDL-C)") == "13457-7"
    assert resolve_loinc("Hemoglobin A1c") == "4548-4"
    assert resolve_loinc("1558-6") == "1558-6"
    assert resolve_loinc("NonExistentBiomarkerXYZ") is None
    assert normalize_unit("μmol / L") == "umol/l"
    assert len(list_supported_loincs()) >= 25
    with pytest.raises(UnknownAnalyteError):
        convert_unit("MadeUpTest", "10", "mg/dL", "mmol/L")


def test_decimal_round_half_even_bankers_rounding_default() -> None:
    assert convert_unit("718-7", "0.05", "g/dL", "g/L", quantize="1") == Decimal("0")
    assert convert_unit("718-7", "0.15", "g/dL", "g/L", quantize="1") == Decimal("2")
    assert convert_unit("718-7", "0.25", "g/dL", "g/L", quantize="1") == Decimal("2")


def test_blk_cp01_hba1c_censored_physical_floor_and_egfr_bsa_guard() -> None:
    # Affine HbA1c conversion must clamp left-censored physical lower bounds at 0.
    cv_ifcc = convert_censored_value("4548-4", "<4.0", "%", "mmol/mol", quantize="0.01")
    assert cv_ifcc.operator == "<"
    assert cv_ifcc.lower == Decimal("0")
    assert cv_ifcc.upper == Decimal("20.22")

    cv_ngsp = convert_censored_value("4548-4", "<15", "mmol/mol", "%", quantize="0.01")
    assert cv_ngsp.lower == Decimal("0")
    assert cv_ngsp.upper == Decimal("3.52")

    # Unindexed mL/min requires patient BSA and cannot convert 1:1 into mL/min/1.73m2.
    with pytest.raises(UnitDimensionMismatchError):
        convert_unit("98979-8", "55", "mL/min", "mL/min/1.73m2")
