"""Tests for clinproof.txgemma_guard."""

from __future__ import annotations

from decimal import Decimal

import pytest

from clinproof.txgemma_guard import (
    AdmetRecord,
    MoleculeRecord,
    PotencyRecord,
    convert_molar_potency,
    ic50_to_pic50,
    pic50_to_ic50,
    validate_smiles_syntax,
    verify_txgemma_output,
)
from clinproof.types import UnitDimensionMismatchError


def test_smiles_syntax_validator_pure_stdlib() -> None:
    ok_asp, errs_asp = validate_smiles_syntax("CC(=O)Oc1ccccc1C(=O)O")
    assert ok_asp and errs_asp == []

    ok_chiral, _ = validate_smiles_syntax("C[C@H](N)C(=O)O")
    assert ok_chiral

    bad_ring, errs_ring = validate_smiles_syntax("c1ccccc")
    assert not bad_ring and any("ring closure" in e for e in errs_ring)

    bad_paren, errs_paren = validate_smiles_syntax("CC(=O)O(C")
    assert not bad_paren and any("parentheses" in e for e in errs_paren)

    bad_bracket, errs_bracket = validate_smiles_syntax("C[C@H(N)C")
    assert not bad_bracket and any("bracket" in e for e in errs_bracket)


def test_molar_potency_conversion_and_pic50_exact_decimal() -> None:
    assert convert_molar_potency("100", "nM", "uM") == Decimal("0.100")
    assert convert_molar_potency("1", "uM", "nM") == Decimal("1000")
    assert convert_molar_potency("50", "pM", "nM") == Decimal("0.050")

    assert ic50_to_pic50("100", "nM") == Decimal("7.00")
    assert ic50_to_pic50("1", "uM") == Decimal("6.00")
    assert ic50_to_pic50("10", "nM") == Decimal("8.00")

    assert pic50_to_ic50("7.0", "nM", quantize="0.1") == Decimal("100.0")
    assert pic50_to_ic50("6.0", "uM", quantize="0.01") == Decimal("1.00")

    with pytest.raises(UnitDimensionMismatchError):
        convert_molar_potency("100", "mg/dL", "nM")
    with pytest.raises(ValueError):
        ic50_to_pic50("0", "nM")


def test_smiles_stereocenter_drop_and_corrupted_syntax_caught() -> None:
    mols = [MoleculeRecord(name="SYNTH-TX-01", smiles="C[C@H](N)c1ccccc1", mw=Decimal("121.18"), logp=Decimal("1.1"))]

    bad_stereo = verify_txgemma_output("Candidate SYNTH-TX-01 has SMILES: CC(N)c1ccccc1.", molecules=mols)
    assert any(f.code == "SMILES_ECHO_MISMATCH" for f in bad_stereo)

    bad_syntax = verify_txgemma_output("Candidate SMILES: C[C@H](N)c1ccccc", molecules=mols)
    assert any(f.code == "SMILES_SYNTAX_CORRUPTED" and f.severity == "CRITICAL" for f in bad_syntax)

    ok = verify_txgemma_output("Candidate SYNTH-TX-01 (`C[C@H](N)c1ccccc1`) is verified.", molecules=mols)
    assert ok == []


def test_potency_1000x_unit_trap_pic50_mismatch_and_inverse_valence() -> None:
    pots = [
        PotencyRecord(compound="SYNTH-A", metric="IC50", value=Decimal("50"), unit="nM", target="KinaseX"),
        PotencyRecord(compound="SYNTH-B", metric="IC50", value=Decimal("500"), unit="nM", target="KinaseX"),
    ]

    bad_unit = verify_txgemma_output("SYNTH-A exhibits IC50 = 50 uM (pIC50 = 6.0).", potencies=pots)
    codes = {f.code for f in bad_unit}
    assert "POTENCY_UNIT_MISMATCH" in codes
    assert "PIC50_CONVERSION_MISMATCH" in codes

    bad_val = verify_txgemma_output("SYNTH-B is more potent than SYNTH-A against KinaseX.", potencies=pots)
    assert any(f.code == "POTENCY_VALENCE_INVERSION" and f.severity == "CRITICAL" for f in bad_val)

    ok = verify_txgemma_output(
        "SYNTH-A has IC50 = 0.05 uM (pIC50 = 7.30) and is more potent than SYNTH-B (IC50 = 500 nM).",
        potencies=pots,
    )
    assert ok == []


def test_admet_bilingual_polarity_flip_and_non_blocker_safety() -> None:
    admet = [
        AdmetRecord(compound="SYNTH-TX-01", endpoint="hERG", positive=True),
        AdmetRecord(compound="SYNTH-TX-01", endpoint="DILI", positive=False),
    ]

    bad = verify_txgemma_output(
        "SYNTH-TX-01 is a hERG non-blocker. 该化合物具有肝毒性风险（DILI 阳性）。",
        admet=admet,
    )
    assert len([f for f in bad if f.code == "ADMET_POLARITY_MISMATCH" and f.severity == "CRITICAL"]) == 2

    ok = verify_txgemma_output(
        "SYNTH-TX-01 is predicted as a hERG blocker (positive). DILI 评估为阴性，无肝毒性。",
        admet=admet,
    )
    assert ok == []


def test_lipinski_rule_of_five_arithmetic_lock() -> None:
    heavy = [
        MoleculeRecord(
            name="SYNTH-BIG",
            smiles="CC(=O)Oc1ccccc1C(=O)O",
            mw=Decimal("612.4"),
            logp=Decimal("6.4"),
            hbd=6,
            hba=12,
        )
    ]
    assert heavy[0].lipinski_violations == 4

    bad = verify_txgemma_output("SYNTH-BIG passes Lipinski Rule-of-5 with 0 Lipinski violations.", molecules=heavy)
    assert any(f.code == "LIPINSKI_RULE_MISMATCH" for f in bad)

    ok = verify_txgemma_output("SYNTH-BIG fails Lipinski Rule-of-5 due to high MW and LogP.", molecules=heavy)
    assert ok == []

    # Lipinski allows up to 1 violation (>= 2 fails).
    one_viol = [
        MoleculeRecord(
            name="SYNTH-ONE",
            smiles="CC(=O)Oc1ccccc1C(=O)O",
            mw=Decimal("505.0"),
            logp=Decimal("3.2"),
            hbd=2,
            hba=6,
        )
    ]
    assert one_viol[0].lipinski_violations == 1
    bad_one = verify_txgemma_output("SYNTH-ONE fails Lipinski Rule-of-5.", molecules=one_viol)
    assert any(f.code == "LIPINSKI_RULE_MISMATCH" for f in bad_one)


def test_admet_multi_endpoint_subclause_isolation() -> None:
    herg_neg = [AdmetRecord(compound="SYNTH-A", endpoint="hERG", positive=False)]
    assert verify_txgemma_output("SYNTH-A: hERG is not a blocker, but AMES is positive.", admet=herg_neg) == []

    both = [
        AdmetRecord(compound="SYNTH-A", endpoint="hERG", positive=True),
        AdmetRecord(compound="SYNTH-A", endpoint="DILI", positive=False),
    ]
    bad_both = verify_txgemma_output("SYNTH-A is a hERG non-blocker, and is DILI positive.", admet=both)
    assert len([f for f in bad_both if f.code == "ADMET_POLARITY_MISMATCH"]) == 2


def test_backtick_non_smiles_biomedical_tokens_ignored() -> None:
    mols = [MoleculeRecord(name="SYNTH-TX-01", smiles="C[C@H](N)c1ccccc1")]
    prose = (
        "Genotype `CYP2C19*2/*2` with `IC50=50nM`, `pIC50=7.30`, `log2FC=-0.68`, "
        "`HepG2/K562`, `nmol/L`, `c1-esterase`, `check()`, and SYNTH-TX-01 (`C[C@H](N)c1ccccc1`)."
    )
    assert verify_txgemma_output(prose, molecules=mols) == []


def test_negative_ic50_concentration_blocked() -> None:
    pots = [
        PotencyRecord(compound="SYNTH-TX-01", metric="IC50", value=Decimal("50"), unit="nM"),
        PotencyRecord(compound="SYNTH-TX-02", metric="IC50", value=Decimal("500"), unit="nM"),
    ]
    bad_neg = verify_txgemma_output("SYNTH-TX-01 exhibits IC50 = -50 nM.", potencies=pots[:1])
    assert any(f.code == "POTENCY_UNIT_MISMATCH" and f.severity == "CRITICAL" for f in bad_neg)

    bad_zero = verify_txgemma_output("SYNTH-TX-01 exhibits IC50 = 0 nM.", potencies=pots[:1])
    assert any(f.code == "POTENCY_UNIT_MISMATCH" and f.severity == "CRITICAL" for f in bad_zero)

    bad_swap = verify_txgemma_output(
        "SYNTH-TX-01 has IC50 = 500 nM and SYNTH-TX-02 has IC50 = 50 nM.",
        potencies=pots,
    )
    assert len([f for f in bad_swap if f.code == "POTENCY_UNIT_MISMATCH"]) == 2
