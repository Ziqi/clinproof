"""Tests for clinproof.verifier and clinproof.cli."""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

import pytest

import clinproof
from clinproof.cli import main as cli_main
from clinproof.types import LabRecord, TrendDirectionMismatch


def _synthetic_alex_chen_records() -> list[dict[str, str]]:
    """Synthetic patient lab records (no real PHI)."""
    return [
        {
            "name": "Hemoglobin A1c",
            "loinc_code": "4548-4",
            "value": "5.6",
            "unit": "%",
            "ref_low": "4.0",
            "ref_high": "5.6",
            "collected_at": "2025-10-01",
        },
        {
            "name": "Hemoglobin A1c",
            "loinc_code": "4548-4",
            "value": "6.3",
            "unit": "%",
            "ref_low": "4.0",
            "ref_high": "5.6",
            "collected_at": "2026-11-18",
        },
        {
            "name": "Uric Acid",
            "loinc_code": "3084-1",
            "value": "468",
            "unit": "umol/L",
            "ref_low": "208",
            "ref_high": "428",
            "collected_at": "2026-11-18",
        },
    ]


def test_zero_third_party_runtime_dependencies_in_pyproject() -> None:
    pyproject = Path(__file__).resolve().parent.parent / "pyproject.toml"
    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    assert data["project"]["name"] == "clinproof"
    assert data["project"]["dependencies"] == []
    assert clinproof.__version__ == data["project"]["version"]
    assert clinproof.__version__ == "0.2.0"


def test_unified_verifier_catches_multi_operator_hallucinations() -> None:
    llm_reply = (
        "On 2026-09-01, Alex Chen's HbA1c decreased to 5.2% (ref 4.0-5.6%). "
        "For elevated uric acid 468 umol/L, start allopurinol 100mg daily."
    )
    report = clinproof.verify_clinical_output(
        llm_reply,
        records=_synthetic_alex_chen_records(),
        genotypes={"HLA-B*58:01": "positive"},
    )
    assert report.ok is False
    codes = {f.code for f in report.findings}
    assert "DATE_ECHO_MISMATCH" in codes
    assert "NUMERIC_ECHO_MISMATCH" in codes
    assert "TREND_DIRECTION_MISMATCH" in codes
    assert "PGX_CONTRAINDICATION_VIOLATION" in codes
    assert report.critical_count >= 2
    assert len(report.pgx_alerts) == 1
    body = report.to_receipt_body()
    assert "profile" not in body
    assert body["ok"] is False
    assert "TREND_DIRECTION_MISMATCH" in body["finding_codes"]
    assert "CPIC-HLAB5801-ALLOPURINOL-POS" in body["pgx_rule_ids"]
    assert body["trend_directions"] == {"4548-4": "UP"}

    envelope = report.to_receipt_payload()
    assert envelope == {"profile": "clinical.guard.v1", "body": body}


def test_receipt_body_redacts_non_loinc_free_text_trend_keys() -> None:
    custom_recs = [
        {"name": "Patient John Doe Secret Biomarker", "value": "10", "unit": "U/mL", "collected_at": "2025-01-01"},
        {"name": "Patient John Doe Secret Biomarker", "value": "15", "unit": "U/mL", "collected_at": "2026-01-01"},
    ]
    report = clinproof.verify_clinical_output("Level increased to 15 U/mL.", records=custom_recs)
    body = report.to_receipt_body()
    serialized = json.dumps(body)
    assert "John Doe" not in serialized
    assert all(k.startswith("custom:") and len(k) == len("custom:") + 12 for k in body["trend_directions"])


def test_stateful_verifier_passes_accurate_clinical_reply() -> None:
    verifier = clinproof.ClinProofVerifier(
        records=[LabRecord.from_mapping(r) for r in _synthetic_alex_chen_records()],
        genotypes={"HLA-B*58:01": "positive"},
    )
    good_reply = (
        "On 2026-11-18, HbA1c increased from 5.6% (2025-10-01) to 6.3% (ref 4.0-5.6%). "
        "Uric acid is 468 umol/L; avoid allopurinol due to HLA-B*58:01 carrier status."
    )
    report = verifier.verify(good_reply)
    assert report.ok is True
    assert report.error_count == 0


def test_strict_trend_mode_raises_trend_direction_mismatch() -> None:
    with pytest.raises(TrendDirectionMismatch):
        clinproof.verify_clinical_output(
            "HbA1c decreased from 5.6% to 6.3%.",
            records=_synthetic_alex_chen_records(),
            strict_trend=True,
        )


def test_cli_verify_pass_and_fail(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rec_file = tmp_path / "labs.json"
    geno_file = tmp_path / "pgx.json"
    rec_file.write_text(json.dumps(_synthetic_alex_chen_records()), encoding="utf-8")
    geno_file.write_text(json.dumps({"CYP2C19": "*2/*2"}), encoding="utf-8")

    rc_ok = cli_main([
        "verify",
        "--text",
        "On 2026-11-18 HbA1c increased from 5.6% (2025-10-01) to 6.3%.",
        "--records",
        str(rec_file),
        "--format",
        "json",
    ])
    assert rc_ok == 0
    out_ok = json.loads(capsys.readouterr().out)
    assert out_ok["ok"] is True

    rc_fail = cli_main([
        "verify",
        "--text",
        "On 2026-11-18 HbA1c decreased to 5.1%. Continue clopidogrel 75mg.",
        "--records",
        str(rec_file),
        "--genotypes",
        str(geno_file),
        "--format",
        "text",
    ])
    assert rc_fail == 2
    out_fail = capsys.readouterr().out
    assert "FAIL" in out_fail
    assert "TREND_DIRECTION_MISMATCH" in out_fail
    assert "PGX_CONTRAINDICATION_VIOLATION" in out_fail


def test_cli_convert_and_pgx_and_version(capsys: pytest.CaptureFixture[str]) -> None:
    rc_conv = cli_main([
        "convert",
        "--analyte",
        "1558-6",
        "--value",
        "5.55",
        "--from",
        "mmol/L",
        "--to",
        "mg/dL",
        "--quantize",
        "0.1",
    ])
    assert rc_conv == 0
    assert json.loads(capsys.readouterr().out)["value"] == "100.0"

    rc_bad_conv = cli_main([
        "convert",
        "--analyte",
        "1558-6",
        "--value",
        "5.55",
        "--from",
        "mmol/L",
        "--to",
        "U/L",
    ])
    assert rc_bad_conv == 2
    assert "UnitDimensionMismatchError" in capsys.readouterr().err

    rc_pgx = cli_main(["pgx", "--gene", "HLA-B*15:02", "--diplotype", "positive", "--drug", "carbamazepine"])
    assert rc_pgx == 2
    pgx_out = json.loads(capsys.readouterr().out)
    assert pgx_out["ok"] is False
    assert pgx_out["alerts"][0]["action"] == "CONTRAINDICATED"

    rc_ver = cli_main(["version"])
    assert rc_ver == 0
    assert f"clinproof {clinproof.__version__}" in capsys.readouterr().out

    rc_var = cli_main(["variant", "--score", "0.92"])
    assert rc_var == 0
    assert json.loads(capsys.readouterr().out)["classification"] == "LIKELY_PATHOGENIC"

    rc_pot = cli_main(["potency", "--value", "100", "--unit", "nM", "--to", "uM", "--smiles", "C[C@H](N)c1ccccc1"])
    assert rc_pot == 0
    pot_out = json.loads(capsys.readouterr().out)
    assert pot_out["pic50"] == "7.00"
    assert pot_out["smiles_valid"] is True

    rc_bad_sm = cli_main(["potency", "--smiles", "c1ccccc"])
    assert rc_bad_sm == 2
    assert json.loads(capsys.readouterr().out)["smiles_valid"] is False


def test_unified_verifier_7_operators_end_to_end() -> None:
    report = clinproof.verify_clinical_output(
        (
            "On 2026-11-18, HbA1c increased from 5.6% (2025-10-01) to 6.3% (ref 4.0-5.6%). "
            "On GRCh38, chr1:109817590 G>T in SORT1 has log2FC = -0.68 (98.5th percentile) and downregulates expression. "
            "SYNTH2 p.Arg88Trp has AlphaMissense score 0.92 (likely pathogenic). "
            "SYNTH-TX-01 (`C[C@H](N)c1ccccc1`) has IC50 = 0.05 uM (pIC50 = 7.30) and is a hERG blocker."
        ),
        records=_synthetic_alex_chen_records(),
        variants=[{"chrom": "chr1", "pos": 109817590, "ref": "G", "alt": "T", "gene": "SORT1", "build": "GRCh38"}],
        alphamissense=[{"variant_key": "SYNTH-VAR-01", "score": "0.92", "gene": "SYNTH2", "hgvs_p": "p.Arg88Trp"}],
        regulatory_scores=[
            {
                "scorer": "GENE_MASK_LFC",
                "aggregation": "DIFF_LOG2_SUM",
                "value": "-0.68",
                "gene": "SORT1",
                "effect_percentile": "0.985",
            }
        ],
        molecules=[{"name": "SYNTH-TX-01", "smiles": "C[C@H](N)c1ccccc1"}],
        potencies=[{"compound": "SYNTH-TX-01", "metric": "IC50", "value": "50", "unit": "nM"}],
        admet=[{"compound": "SYNTH-TX-01", "endpoint": "hERG", "positive": True}],
    )
    assert report.ok is True
    assert report.findings == ()
    assert report.to_receipt_payload()["profile"] == "clinical.guard.v1"
