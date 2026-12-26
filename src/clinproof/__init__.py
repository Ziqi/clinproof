"""Clinical, genomic, and therapeutic consistency checks for LLM outputs."""

from __future__ import annotations

__version__ = "0.1.0"

from clinproof.censored_bounds import (
    compare_censored,
    compare_to_reference,
    parse_censored_value,
    parse_reference_interval,
    parse_strict_decimal,
)
from clinproof.cpic_pgx import (
    check_cpic_pgx,
    infer_phenotype,
    normalize_drug_name,
    verify_pgx_safety,
)
from clinproof.loinc_units import (
    LOINC_SPECS,
    AnalyteUnitSpec,
    convert_censored_value,
    convert_unit,
    get_analyte_spec,
    list_supported_loincs,
    normalize_unit,
    resolve_loinc,
)
from clinproof.numeric_echo import verify_numeric_echo
from clinproof.trend_lock import compute_trend, verify_trend_lock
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
from clinproof.types import (
    CensoredValue,
    ClinProofError,
    Finding,
    GenotypeEntry,
    LabRecord,
    PgxAlert,
    TrendAnalysis,
    TrendDirectionMismatch,
    UnitDimensionMismatchError,
    UnknownAnalyteError,
    VerificationReport,
)
from clinproof.variant_guard import (
    ALPHAMISSENSE_BENIGN_MAX,
    ALPHAMISSENSE_PATHOGENIC_MIN,
    AlphaMissenseRecord,
    RegulatoryScoreRecord,
    VariantRecord,
    classify_alphamissense,
    verify_variant_output,
)
from clinproof.verifier import ClinProofVerifier, verify_clinical_output

__all__ = [
    "__version__",
    "ClinProofError",
    "TrendDirectionMismatch",
    "UnitDimensionMismatchError",
    "UnknownAnalyteError",
    "AnalyteUnitSpec",
    "CensoredValue",
    "Finding",
    "GenotypeEntry",
    "LabRecord",
    "PgxAlert",
    "TrendAnalysis",
    "VerificationReport",
    "verify_numeric_echo",
    "LOINC_SPECS",
    "convert_unit",
    "convert_censored_value",
    "get_analyte_spec",
    "list_supported_loincs",
    "normalize_unit",
    "resolve_loinc",
    "parse_strict_decimal",
    "parse_censored_value",
    "parse_reference_interval",
    "compare_to_reference",
    "compare_censored",
    "compute_trend",
    "verify_trend_lock",
    "infer_phenotype",
    "normalize_drug_name",
    "check_cpic_pgx",
    "verify_pgx_safety",
    "ALPHAMISSENSE_BENIGN_MAX",
    "ALPHAMISSENSE_PATHOGENIC_MIN",
    "VariantRecord",
    "AlphaMissenseRecord",
    "RegulatoryScoreRecord",
    "classify_alphamissense",
    "verify_variant_output",
    "MoleculeRecord",
    "PotencyRecord",
    "AdmetRecord",
    "validate_smiles_syntax",
    "convert_molar_potency",
    "ic50_to_pic50",
    "pic50_to_ic50",
    "verify_txgemma_output",
    "ClinProofVerifier",
    "verify_clinical_output",
]
