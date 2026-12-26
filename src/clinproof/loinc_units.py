"""LOINC/UCUM Decimal unit converter for clinical labs.

Supports proportional molecular-weight conversions, affine NGSP <-> IFCC HbA1c
conversion, censored interval conversion, and strict dimension mismatch checks.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import ROUND_HALF_EVEN, Decimal
from typing import Any

from clinproof.censored_bounds import parse_censored_value, parse_strict_decimal
from clinproof.types import (
    CensoredValue,
    UnitDimensionMismatchError,
    UnknownAnalyteError,
)

_IFCC_SLOPE = Decimal("10.929")
_IFCC_INTERCEPT = Decimal("2.15")


@dataclass(frozen=True)
class AnalyteUnitSpec:
    loinc: str
    name_en: str
    name_zh: str
    canonical_unit: str
    dimension: str
    # unit_norm -> (numerator, denominator) such that value_canonical = value * num / den
    factors_to_canonical: dict[str, tuple[Decimal, Decimal]]
    default_ref_low: Decimal | None = None
    default_ref_high: Decimal | None = None
    affine_mode: str = ""  # "hba1c_ngsp_ifcc" for non-proportional conversions


def normalize_unit(unit: str) -> str:
    """Canonicalize unit text (Unicode micro/multiply symbols, whitespace, case)."""
    s = unit.strip()
    s = s.replace("μ", "u").replace("µ", "u").replace("Μ", "u")
    s = s.replace("×", "x").replace("*", "x")
    s = s.replace("％", "%").replace("（", "(").replace("）", ")")
    s = re.sub(r"\s+", "", s)
    s = s.lower()
    aliases = {
        "mg/100ml": "mg/dl",
        "mg%": "mg/dl",
        "g/100ml": "g/dl",
        "g%": "g/dl",
        "ug/100ml": "ug/dl",
        "ng/100ml": "ng/dl",
        "pg/100ml": "pg/dl",
        "x10^9/l": "10^9/l",
        "10e9/l": "10^9/l",
        "k/ul": "10^9/l",
        "10^3/ul": "10^9/l",
        "x10^3/ul": "10^9/l",
        "x10^12/l": "10^12/l",
        "10e12/l": "10^12/l",
        "m/ul": "10^12/l",
        "10^6/ul": "10^12/l",
        "x10^6/ul": "10^12/l",
        "ml/min/1.73m^2": "ml/min/1.73m2",
        "ml/min/1.73sqm": "ml/min/1.73m2",
        "iu/l": "u/l",
        "mu/l": "miu/l",
        "uiu/ml": "miu/l",
        "ui/ml": "miu/l",
    }
    return aliases.get(s, s)


_ONE = (Decimal("1"), Decimal("1"))

# Exact molecular-weight conversion ratios (SI / IUPAC / IFCC / KDIGO clinical chemistry)
LOINC_SPECS: dict[str, AnalyteUnitSpec] = {
    # Glucose (M = 180.156 g/mol -> 1 mmol/L = 18.016 mg/dL)
    "1558-6": AnalyteUnitSpec(
        loinc="1558-6",
        name_en="Fasting Glucose",
        name_zh="空腹血糖",
        canonical_unit="mmol/l",
        dimension="molar_mass_conc",
        factors_to_canonical={
            "mmol/l": _ONE,
            "mg/dl": (Decimal("1"), Decimal("18.016")),
            "g/l": (Decimal("100"), Decimal("18.016")),
        },
        default_ref_low=Decimal("3.90"),
        default_ref_high=Decimal("6.10"),
    ),
    "2345-7": AnalyteUnitSpec(
        loinc="2345-7",
        name_en="Glucose (Serum/Plasma)",
        name_zh="血糖",
        canonical_unit="mmol/l",
        dimension="molar_mass_conc",
        factors_to_canonical={
            "mmol/l": _ONE,
            "mg/dl": (Decimal("1"), Decimal("18.016")),
            "g/l": (Decimal("100"), Decimal("18.016")),
        },
        default_ref_low=Decimal("3.90"),
        default_ref_high=Decimal("6.10"),
    ),
    # HbA1c (NGSP % <-> IFCC mmol/mol affine conversion)
    "4548-4": AnalyteUnitSpec(
        loinc="4548-4",
        name_en="Hemoglobin A1c",
        name_zh="糖化血红蛋白",
        canonical_unit="%",
        dimension="hba1c_fraction",
        factors_to_canonical={"%": _ONE, "mmol/mol": _ONE},
        default_ref_low=Decimal("4.0"),
        default_ref_high=Decimal("6.0"),
        affine_mode="hba1c_ngsp_ifcc",
    ),
    # Creatinine (M = 113.12 g/mol -> 1 mg/dL = 88.4 umol/L)
    "2160-0": AnalyteUnitSpec(
        loinc="2160-0",
        name_en="Creatinine, Serum",
        name_zh="血肌酐",
        canonical_unit="umol/l",
        dimension="molar_mass_conc",
        factors_to_canonical={
            "umol/l": _ONE,
            "mmol/l": (Decimal("1000"), Decimal("1")),
            "mg/dl": (Decimal("88.4"), Decimal("1")),
            "mg/l": (Decimal("8.84"), Decimal("1")),
        },
        default_ref_low=Decimal("57"),
        default_ref_high=Decimal("97"),
    ),
    # Cholesterol family (M = 386.65 g/mol -> 1 mmol/L = 38.67 mg/dL)
    "2093-3": AnalyteUnitSpec(
        loinc="2093-3",
        name_en="Total Cholesterol",
        name_zh="总胆固醇",
        canonical_unit="mmol/l",
        dimension="molar_mass_conc",
        factors_to_canonical={
            "mmol/l": _ONE,
            "mg/dl": (Decimal("1"), Decimal("38.67")),
            "g/l": (Decimal("100"), Decimal("38.67")),
        },
        default_ref_low=Decimal("2.80"),
        default_ref_high=Decimal("5.18"),
    ),
    "13457-7": AnalyteUnitSpec(
        loinc="13457-7",
        name_en="LDL Cholesterol",
        name_zh="低密度脂蛋白胆固醇",
        canonical_unit="mmol/l",
        dimension="molar_mass_conc",
        factors_to_canonical={
            "mmol/l": _ONE,
            "mg/dl": (Decimal("1"), Decimal("38.67")),
            "g/l": (Decimal("100"), Decimal("38.67")),
        },
        default_ref_low=Decimal("0"),
        default_ref_high=Decimal("3.37"),
    ),
    "2085-9": AnalyteUnitSpec(
        loinc="2085-9",
        name_en="HDL Cholesterol",
        name_zh="高密度脂蛋白胆固醇",
        canonical_unit="mmol/l",
        dimension="molar_mass_conc",
        factors_to_canonical={
            "mmol/l": _ONE,
            "mg/dl": (Decimal("1"), Decimal("38.67")),
            "g/l": (Decimal("100"), Decimal("38.67")),
        },
        default_ref_low=Decimal("1.04"),
        default_ref_high=Decimal("2.20"),
    ),
    # Triglycerides (M = 885.7 g/mol -> 1 mmol/L = 88.57 mg/dL)
    "2571-8": AnalyteUnitSpec(
        loinc="2571-8",
        name_en="Triglycerides",
        name_zh="甘油三酯",
        canonical_unit="mmol/l",
        dimension="molar_mass_conc",
        factors_to_canonical={
            "mmol/l": _ONE,
            "mg/dl": (Decimal("1"), Decimal("88.57")),
            "g/l": (Decimal("100"), Decimal("88.57")),
        },
        default_ref_low=Decimal("0.40"),
        default_ref_high=Decimal("1.70"),
    ),
    # Bilirubin (M = 584.66 g/mol -> 1 mg/dL = 17.1 umol/L)
    "1975-2": AnalyteUnitSpec(
        loinc="1975-2",
        name_en="Total Bilirubin",
        name_zh="总胆红素",
        canonical_unit="umol/l",
        dimension="molar_mass_conc",
        factors_to_canonical={
            "umol/l": _ONE,
            "mg/dl": (Decimal("17.1"), Decimal("1")),
            "mg/l": (Decimal("1.71"), Decimal("1")),
        },
        default_ref_low=Decimal("0"),
        default_ref_high=Decimal("23.0"),
    ),
    "1968-7": AnalyteUnitSpec(
        loinc="1968-7",
        name_en="Direct Bilirubin",
        name_zh="直接胆红素",
        canonical_unit="umol/l",
        dimension="molar_mass_conc",
        factors_to_canonical={
            "umol/l": _ONE,
            "mg/dl": (Decimal("17.1"), Decimal("1")),
            "mg/l": (Decimal("1.71"), Decimal("1")),
        },
        default_ref_low=Decimal("0"),
        default_ref_high=Decimal("6.8"),
    ),
    # Hemoglobin (monomer Fe M = 16114.5 g/mol -> 1 mmol/L = 16.114 g/L, 1 g/dL = 10 g/L)
    "718-7": AnalyteUnitSpec(
        loinc="718-7",
        name_en="Hemoglobin",
        name_zh="血红蛋白",
        canonical_unit="g/l",
        dimension="mass_molar_conc",
        factors_to_canonical={
            "g/l": _ONE,
            "g/dl": (Decimal("10"), Decimal("1")),
            "mmol/l": (Decimal("16.114"), Decimal("1")),
        },
        default_ref_low=Decimal("120"),
        default_ref_high=Decimal("175"),
    ),
    # Uric Acid (M = 168.11 g/mol -> 1 mg/dL = 59.48 umol/L)
    "3084-1": AnalyteUnitSpec(
        loinc="3084-1",
        name_en="Uric Acid",
        name_zh="血尿酸",
        canonical_unit="umol/l",
        dimension="molar_mass_conc",
        factors_to_canonical={
            "umol/l": _ONE,
            "mg/dl": (Decimal("59.48"), Decimal("1")),
            "mmol/l": (Decimal("1000"), Decimal("1")),
        },
        default_ref_low=Decimal("208"),
        default_ref_high=Decimal("428"),
    ),
    # BUN (Blood Urea Nitrogen, 2N = 28.014 -> 1 mg/dL = 0.357 mmol/L)
    "3094-0": AnalyteUnitSpec(
        loinc="3094-0",
        name_en="Blood Urea Nitrogen (BUN)",
        name_zh="尿素氮",
        canonical_unit="mmol/l",
        dimension="molar_mass_conc",
        factors_to_canonical={
            "mmol/l": _ONE,
            "mg/dl": (Decimal("0.357"), Decimal("1")),
        },
        default_ref_low=Decimal("3.1"),
        default_ref_high=Decimal("8.0"),
    ),
    # Urea (whole molecule M = 60.06 -> 1 mmol/L = 6.006 mg/dL)
    "22664-7": AnalyteUnitSpec(
        loinc="22664-7",
        name_en="Urea",
        name_zh="尿素",
        canonical_unit="mmol/l",
        dimension="molar_mass_conc",
        factors_to_canonical={
            "mmol/l": _ONE,
            "mg/dl": (Decimal("1"), Decimal("6.006")),
        },
        default_ref_low=Decimal("3.1"),
        default_ref_high=Decimal("8.0"),
    ),
    "1751-7": AnalyteUnitSpec(
        loinc="1751-7",
        name_en="Albumin",
        name_zh="白蛋白",
        canonical_unit="g/l",
        dimension="mass_conc",
        factors_to_canonical={
            "g/l": _ONE,
            "g/dl": (Decimal("10"), Decimal("1")),
            "mg/dl": (Decimal("1"), Decimal("100")),
        },
        default_ref_low=Decimal("40"),
        default_ref_high=Decimal("55"),
    ),
    "2885-2": AnalyteUnitSpec(
        loinc="2885-2",
        name_en="Total Protein",
        name_zh="总蛋白",
        canonical_unit="g/l",
        dimension="mass_conc",
        factors_to_canonical={
            "g/l": _ONE,
            "g/dl": (Decimal("10"), Decimal("1")),
        },
        default_ref_low=Decimal("65"),
        default_ref_high=Decimal("85"),
    ),
    # Calcium (M = 40.078 -> 1 mmol/L = 4.008 mg/dL, divalent 1 mEq/L = 0.5 mmol/L)
    "17861-6": AnalyteUnitSpec(
        loinc="17861-6",
        name_en="Calcium",
        name_zh="血钙",
        canonical_unit="mmol/l",
        dimension="molar_mass_conc",
        factors_to_canonical={
            "mmol/l": _ONE,
            "mg/dl": (Decimal("1"), Decimal("4.008")),
            "meq/l": (Decimal("1"), Decimal("2")),
        },
        default_ref_low=Decimal("2.11"),
        default_ref_high=Decimal("2.52"),
    ),
    # Electrolytes (monovalent: 1 mmol/L = 1 mEq/L)
    "2823-3": AnalyteUnitSpec(
        loinc="2823-3",
        name_en="Potassium",
        name_zh="血钾",
        canonical_unit="mmol/l",
        dimension="electrolyte",
        factors_to_canonical={"mmol/l": _ONE, "meq/l": _ONE},
        default_ref_low=Decimal("3.50"),
        default_ref_high=Decimal("5.30"),
    ),
    "2951-2": AnalyteUnitSpec(
        loinc="2951-2",
        name_en="Sodium",
        name_zh="血钠",
        canonical_unit="mmol/l",
        dimension="electrolyte",
        factors_to_canonical={"mmol/l": _ONE, "meq/l": _ONE},
        default_ref_low=Decimal("137"),
        default_ref_high=Decimal("147"),
    ),
    # Liver enzymes (1 ukat/L = 60 U/L)
    "1742-6": AnalyteUnitSpec(
        loinc="1742-6",
        name_en="ALT",
        name_zh="丙氨酸氨基转移酶",
        canonical_unit="u/l",
        dimension="catalytic_activity",
        factors_to_canonical={
            "u/l": _ONE,
            "ukat/l": (Decimal("60"), Decimal("1")),
            "nkat/l": (Decimal("6"), Decimal("100")),
        },
        default_ref_low=Decimal("9"),
        default_ref_high=Decimal("50"),
    ),
    "1920-8": AnalyteUnitSpec(
        loinc="1920-8",
        name_en="AST",
        name_zh="天门冬氨酸氨基转移酶",
        canonical_unit="u/l",
        dimension="catalytic_activity",
        factors_to_canonical={
            "u/l": _ONE,
            "ukat/l": (Decimal("60"), Decimal("1")),
            "nkat/l": (Decimal("6"), Decimal("100")),
        },
        default_ref_low=Decimal("15"),
        default_ref_high=Decimal("40"),
    ),
    "2324-2": AnalyteUnitSpec(
        loinc="2324-2",
        name_en="GGT",
        name_zh="γ-谷氨酰转移酶",
        canonical_unit="u/l",
        dimension="catalytic_activity",
        factors_to_canonical={"u/l": _ONE, "ukat/l": (Decimal("60"), Decimal("1"))},
        default_ref_low=Decimal("10"),
        default_ref_high=Decimal("60"),
    ),
    "6768-6": AnalyteUnitSpec(
        loinc="6768-6",
        name_en="ALP",
        name_zh="碱性磷酸酶",
        canonical_unit="u/l",
        dimension="catalytic_activity",
        factors_to_canonical={"u/l": _ONE, "ukat/l": (Decimal("60"), Decimal("1"))},
        default_ref_low=Decimal("45"),
        default_ref_high=Decimal("125"),
    ),
    "3016-3": AnalyteUnitSpec(
        loinc="3016-3",
        name_en="TSH",
        name_zh="促甲状腺激素",
        canonical_unit="miu/l",
        dimension="hormone_activity",
        factors_to_canonical={"miu/l": _ONE},
        default_ref_low=Decimal("0.27"),
        default_ref_high=Decimal("4.20"),
    ),
    "3024-7": AnalyteUnitSpec(
        loinc="3024-7",
        name_en="Free T4",
        name_zh="游离甲状腺素",
        canonical_unit="pmol/l",
        dimension="molar_mass_conc",
        factors_to_canonical={
            "pmol/l": _ONE,
            "ng/dl": (Decimal("12.87"), Decimal("1")),
            "pg/ml": (Decimal("1.287"), Decimal("1")),
        },
        default_ref_low=Decimal("12.0"),
        default_ref_high=Decimal("22.0"),
    ),
    "3051-0": AnalyteUnitSpec(
        loinc="3051-0",
        name_en="Free T3",
        name_zh="游离三碘甲状腺原氨酸",
        canonical_unit="pmol/l",
        dimension="molar_mass_conc",
        factors_to_canonical={
            "pmol/l": _ONE,
            "pg/ml": (Decimal("1.536"), Decimal("1")),
            "ng/dl": (Decimal("15.36"), Decimal("1")),
        },
        default_ref_low=Decimal("3.1"),
        default_ref_high=Decimal("6.8"),
    ),
    # 25-OH Vitamin D (1 ng/mL = 2.496 nmol/L)
    "1989-3": AnalyteUnitSpec(
        loinc="1989-3",
        name_en="25-OH Vitamin D",
        name_zh="25-羟基维生素D",
        canonical_unit="ng/ml",
        dimension="molar_mass_conc",
        factors_to_canonical={
            "ng/ml": _ONE,
            "ug/l": _ONE,
            "nmol/l": (Decimal("1"), Decimal("2.496")),
        },
        default_ref_low=Decimal("30.0"),
        default_ref_high=Decimal("100.0"),
    ),
    "1988-5": AnalyteUnitSpec(
        loinc="1988-5",
        name_en="hs-CRP",
        name_zh="超敏C反应蛋白",
        canonical_unit="mg/l",
        dimension="mass_conc",
        factors_to_canonical={
            "mg/l": _ONE,
            "mg/dl": (Decimal("10"), Decimal("1")),
            "ug/ml": _ONE,
        },
        default_ref_low=Decimal("0"),
        default_ref_high=Decimal("3.0"),
    ),
    "10839-9": AnalyteUnitSpec(
        loinc="10839-9",
        name_en="Troponin I",
        name_zh="肌钙蛋白I",
        canonical_unit="ng/ml",
        dimension="mass_conc",
        factors_to_canonical={
            "ng/ml": _ONE,
            "ug/l": _ONE,
            "ng/l": (Decimal("1"), Decimal("1000")),
            "pg/ml": (Decimal("1"), Decimal("1000")),
        },
        default_ref_low=Decimal("0"),
        default_ref_high=Decimal("0.04"),
    ),
    "2857-1": AnalyteUnitSpec(
        loinc="2857-1",
        name_en="PSA",
        name_zh="前列腺特异性抗原",
        canonical_unit="ng/ml",
        dimension="mass_conc",
        factors_to_canonical={"ng/ml": _ONE, "ug/l": _ONE},
        default_ref_low=Decimal("0"),
        default_ref_high=Decimal("4.0"),
    ),
    "1834-1": AnalyteUnitSpec(
        loinc="1834-1",
        name_en="AFP",
        name_zh="甲胎蛋白",
        canonical_unit="ng/ml",
        dimension="mass_conc",
        factors_to_canonical={
            "ng/ml": _ONE,
            "ug/l": _ONE,
            "iu/ml": (Decimal("1.21"), Decimal("1")),
        },
        default_ref_low=Decimal("0"),
        default_ref_high=Decimal("7.0"),
    ),
    "6690-2": AnalyteUnitSpec(
        loinc="6690-2",
        name_en="WBC",
        name_zh="白细胞计数",
        canonical_unit="10^9/l",
        dimension="cell_count",
        factors_to_canonical={
            "10^9/l": _ONE,
            "/ul": (Decimal("1"), Decimal("1000")),
            "/mm3": (Decimal("1"), Decimal("1000")),
        },
        default_ref_low=Decimal("3.5"),
        default_ref_high=Decimal("9.5"),
    ),
    "777-3": AnalyteUnitSpec(
        loinc="777-3",
        name_en="Platelets",
        name_zh="血小板计数",
        canonical_unit="10^9/l",
        dimension="cell_count",
        factors_to_canonical={
            "10^9/l": _ONE,
            "/ul": (Decimal("1"), Decimal("1000")),
            "/mm3": (Decimal("1"), Decimal("1000")),
        },
        default_ref_low=Decimal("125"),
        default_ref_high=Decimal("350"),
    ),
    "789-8": AnalyteUnitSpec(
        loinc="789-8",
        name_en="RBC",
        name_zh="红细胞计数",
        canonical_unit="10^12/l",
        dimension="cell_count",
        factors_to_canonical={"10^12/l": _ONE},
        default_ref_low=Decimal("4.3"),
        default_ref_high=Decimal("5.8"),
    ),
    # eGFR: BSA-indexed mL/min/1.73m2 only; unindexed mL/min requires patient BSA and cannot convert 1:1
    "98979-8": AnalyteUnitSpec(
        loinc="98979-8",
        name_en="eGFR",
        name_zh="估算肾小球滤过率",
        canonical_unit="ml/min/1.73m2",
        dimension="filtration_rate",
        factors_to_canonical={"ml/min/1.73m2": _ONE},
        default_ref_low=Decimal("90"),
        default_ref_high=None,
    ),
}

ALIAS_TO_LOINC: dict[str, str] = {
    "空腹血糖": "1558-6",
    "fasting glucose": "1558-6",
    "glucose, fasting": "1558-6",
    "fpg": "1558-6",
    "fbg": "1558-6",
    "血糖": "2345-7",
    "葡萄糖": "2345-7",
    "glucose": "2345-7",
    "blood glucose": "2345-7",
    "glu": "2345-7",
    "糖化血红蛋白": "4548-4",
    "hemoglobin a1c": "4548-4",
    "glycated hemoglobin": "4548-4",
    "hba1c": "4548-4",
    "a1c": "4548-4",
    "血肌酐": "2160-0",
    "血清肌酐": "2160-0",
    "肌酐": "2160-0",
    "creatinine": "2160-0",
    "creatinine, serum": "2160-0",
    "serum creatinine": "2160-0",
    "scr": "2160-0",
    "crea": "2160-0",
    "cr": "2160-0",
    "总胆固醇": "2093-3",
    "total cholesterol": "2093-3",
    "cholesterol, total": "2093-3",
    "tc": "2093-3",
    "低密度脂蛋白胆固醇": "13457-7",
    "低密度脂蛋白": "13457-7",
    "ldl cholesterol": "13457-7",
    "ldl-cholesterol": "13457-7",
    "ldl-c": "13457-7",
    "ldl": "13457-7",
    "高密度脂蛋白胆固醇": "2085-9",
    "高密度脂蛋白": "2085-9",
    "hdl cholesterol": "2085-9",
    "hdl-cholesterol": "2085-9",
    "hdl-c": "2085-9",
    "hdl": "2085-9",
    "甘油三酯": "2571-8",
    "triglycerides": "2571-8",
    "tg": "2571-8",
    "总胆红素": "1975-2",
    "total bilirubin": "1975-2",
    "bilirubin, total": "1975-2",
    "tbil": "1975-2",
    "直接胆红素": "1968-7",
    "direct bilirubin": "1968-7",
    "dbil": "1968-7",
    "血红蛋白": "718-7",
    "hemoglobin": "718-7",
    "hgb": "718-7",
    "hb": "718-7",
    "血尿酸": "3084-1",
    "尿酸": "3084-1",
    "uric acid": "3084-1",
    "ua": "3084-1",
    "尿素氮": "3094-0",
    "blood urea nitrogen": "3094-0",
    "bun": "3094-0",
    "尿素": "22664-7",
    "血清尿素": "22664-7",
    "urea": "22664-7",
    "白蛋白": "1751-7",
    "血清白蛋白": "1751-7",
    "albumin": "1751-7",
    "alb": "1751-7",
    "总蛋白": "2885-2",
    "total protein": "2885-2",
    "tp": "2885-2",
    "血钙": "17861-6",
    "血清钙": "17861-6",
    "calcium": "17861-6",
    "血钾": "2823-3",
    "potassium": "2823-3",
    "k+": "2823-3",
    "血钠": "2951-2",
    "sodium": "2951-2",
    "na+": "2951-2",
    "丙氨酸氨基转移酶": "1742-6",
    "谷丙转氨酶": "1742-6",
    "alanine aminotransferase": "1742-6",
    "alt": "1742-6",
    "gpt": "1742-6",
    "天门冬氨酸氨基转移酶": "1920-8",
    "谷草转氨酶": "1920-8",
    "aspartate aminotransferase": "1920-8",
    "ast": "1920-8",
    "got": "1920-8",
    "γ-谷氨酰转移酶": "2324-2",
    "谷氨酰转移酶": "2324-2",
    "ggt": "2324-2",
    "碱性磷酸酶": "6768-6",
    "alkaline phosphatase": "6768-6",
    "alp": "6768-6",
    "促甲状腺激素": "3016-3",
    "thyroid stimulating hormone": "3016-3",
    "tsh": "3016-3",
    "游离甲状腺素": "3024-7",
    "free t4": "3024-7",
    "ft4": "3024-7",
    "游离三碘甲状腺原氨酸": "3051-0",
    "free t3": "3051-0",
    "ft3": "3051-0",
    "25-羟基维生素d": "1989-3",
    "25羟基维生素d": "1989-3",
    "维生素d": "1989-3",
    "25-oh vitamin d": "1989-3",
    "vitamin d": "1989-3",
    "超敏c反应蛋白": "1988-5",
    "c反应蛋白": "1988-5",
    "hs-crp": "1988-5",
    "crp": "1988-5",
    "高敏肌钙蛋白i": "10839-9",
    "肌钙蛋白i": "10839-9",
    "hs-ctni": "10839-9",
    "troponin i": "10839-9",
    "ctni": "10839-9",
    "总前列腺特异性抗原": "2857-1",
    "前列腺特异性抗原": "2857-1",
    "tpsa": "2857-1",
    "psa": "2857-1",
    "甲胎蛋白": "1834-1",
    "afp": "1834-1",
    "白细胞计数": "6690-2",
    "白细胞": "6690-2",
    "white blood cell count": "6690-2",
    "wbc": "6690-2",
    "血小板计数": "777-3",
    "血小板": "777-3",
    "platelet count": "777-3",
    "platelets": "777-3",
    "plt": "777-3",
    "红细胞计数": "789-8",
    "红细胞": "789-8",
    "rbc": "789-8",
    "估算肾小球滤过率": "98979-8",
    "estimated gfr": "98979-8",
    "egfr": "98979-8",
}


def resolve_loinc(analyte: str) -> str | None:
    """Resolve an analyte name (EN/ZH) or LOINC code to a supported LOINC code."""
    s = analyte.strip()
    if not s:
        return None
    if s in LOINC_SPECS:
        return s
    low = s.lower().replace("（", "(").replace("）", ")")
    if low in ALIAS_TO_LOINC:
        return ALIAS_TO_LOINC[low]
    bare = re.sub(r"\([^)]*\)", "", low).strip()
    if bare in ALIAS_TO_LOINC:
        return ALIAS_TO_LOINC[bare]
    # Check parenthetical abbreviation, e.g. "低密度脂蛋白胆固醇 (LDL-C)"
    for inner in re.findall(r"\(([^)]+)\)", low):
        inner_clean = inner.strip()
        if inner_clean in ALIAS_TO_LOINC:
            return ALIAS_TO_LOINC[inner_clean]
    return None


def get_analyte_spec(analyte: str) -> AnalyteUnitSpec:
    """Fetch AnalyteUnitSpec for a LOINC code or alias; raises UnknownAnalyteError if unsupported."""
    loinc = resolve_loinc(analyte)
    if not loinc or loinc not in LOINC_SPECS:
        raise UnknownAnalyteError(f"Unsupported or unknown clinical analyte: {analyte!r}")
    return LOINC_SPECS[loinc]


def list_supported_loincs() -> list[str]:
    return sorted(LOINC_SPECS.keys())


def convert_unit(
    analyte: str,
    value: str | int | float | Decimal,
    from_unit: str,
    to_unit: str,
    *,
    quantize: str | Decimal | None = None,
    rounding: str = ROUND_HALF_EVEN,
) -> Decimal:
    """Convert a lab measurement between compatible LOINC/UCUM units using Decimal arithmetic.

    Raises UnknownAnalyteError, UnitDimensionMismatchError, or ValueError on invalid inputs.
    """
    spec = get_analyte_spec(analyte)
    val_d = parse_strict_decimal(value)
    if val_d is None:
        raise ValueError(f"Non-finite or non-numeric value for unit conversion: {value!r}")

    u_from = normalize_unit(from_unit)
    u_to = normalize_unit(to_unit)

    if u_from not in spec.factors_to_canonical:
        raise UnitDimensionMismatchError(
            f"Unit {from_unit!r} is incompatible with {spec.name_en} ({spec.loinc}); "
            f"supported units: {sorted(spec.factors_to_canonical.keys())}"
        )
    if u_to not in spec.factors_to_canonical:
        raise UnitDimensionMismatchError(
            f"Target unit {to_unit!r} is incompatible with {spec.name_en} ({spec.loinc}); "
            f"supported units: {sorted(spec.factors_to_canonical.keys())}"
        )

    if u_from == u_to:
        out = val_d
    elif spec.affine_mode == "hba1c_ngsp_ifcc":
        if u_from == "%" and u_to == "mmol/mol":
            out = _IFCC_SLOPE * (val_d - _IFCC_INTERCEPT)
        elif u_from == "mmol/mol" and u_to == "%":
            out = (val_d / _IFCC_SLOPE) + _IFCC_INTERCEPT
        else:  # pragma: no cover - guarded by factors_to_canonical
            raise UnitDimensionMismatchError(f"Unsupported HbA1c conversion: {from_unit} -> {to_unit}")
    else:
        num_from, den_from = spec.factors_to_canonical[u_from]
        num_to, den_to = spec.factors_to_canonical[u_to]
        # Single final division avoids intermediate Decimal rounding
        out = (val_d * num_from * den_to) / (den_from * num_to)

    if quantize is not None:
        q = quantize if isinstance(quantize, Decimal) else Decimal(str(quantize))
        out = out.quantize(q, rounding=rounding)
    return out


def convert_censored_value(
    analyte: str,
    raw_value: Any,
    from_unit: str,
    to_unit: str,
    *,
    quantize: str | Decimal | None = None,
    rounding: str = ROUND_HALF_EVEN,
    non_negative: bool = True,
) -> CensoredValue:
    """Convert an exact or censored value ('<0.5', '>1000') while preserving physical inequality bounds.

    For left-censored values (`<` / `<=`) with `non_negative=True`, the physical concentration
    floor is clamped at `Decimal("0")` in the target unit rather than feeding a synthetic `0`
    into affine equations (e.g. HbA1c `% -> mmol/mol`), preventing physically impossible
    negative concentration bounds.
    """
    cv = parse_censored_value(raw_value, non_negative=non_negative)
    if not cv.is_quantitative or cv.value is None:
        raise ValueError(f"Cannot unit-convert qualitative value: {raw_value!r}")

    new_val = convert_unit(analyte, cv.value, from_unit, to_unit, quantize=quantize, rounding=rounding)
    if cv.operator in ("<", "<="):
        new_low = Decimal("0") if (non_negative and new_val > Decimal("0")) else None
        new_low_inc = new_low is not None
        new_up: Decimal | None = new_val
        new_up_inc = cv.operator == "<="
    elif cv.operator in (">", ">="):
        new_low = new_val
        new_low_inc = cv.operator == ">="
        new_up = None
        new_up_inc = False
    else:
        new_low = new_val
        new_low_inc = True
        new_up = new_val
        new_up_inc = True

    prefix = "" if cv.operator == "=" else cv.operator
    return CensoredValue(
        raw=f"{prefix}{new_val}",
        operator=cv.operator,
        value=new_val,
        lower=new_low,
        lower_inclusive=new_low_inc,
        upper=new_up,
        upper_inclusive=new_up_inc,
        qualitative_polarity="",
    )
