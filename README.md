<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Ziqi/clinproof/main/assets/clinproof-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/Ziqi/clinproof/main/assets/clinproof-light.svg" />
    <img alt="clinproof" src="https://raw.githubusercontent.com/Ziqi/clinproof/main/assets/clinproof-light.svg" width="360" />
  </picture>
</p>

<p align="center">
  Python library for checking lab values, units, censored inequalities, longitudinal trends, CPIC pharmacogenomics, genomic variant scores, and small-molecule claims in LLM outputs against structured records.
</p>

<p align="center">
  <a href="https://github.com/Ziqi/clinproof/blob/main/LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-0F172A?style=flat-square" /></a>
  <a href="https://pypi.org/project/clinproof/"><img alt="PyPI" src="https://img.shields.io/badge/pypi-clinproof-0F172A?style=flat-square" /></a>
  <img alt="Dependencies: 0 stdlib only" src="https://img.shields.io/badge/dependencies-0%20stdlib%20only-0F766E?style=flat-square" />
</p>

<p align="center">
  <a href="https://github.com/Ziqi/clinproof/blob/main/README.zh-CN.md">简体中文</a> ·
  <a href="#modules">Modules</a> ·
  <a href="#cli">CLI</a> ·
  <a href="https://github.com/Ziqi/clinproof/blob/main/SECURITY.md">Security</a> ·
  <a href="#non-medical-device-non-samd-notice">Non-SaMD</a>
</p>

---

## Install

Requires Python 3.11 or newer. Runs offline with no third-party packages.

```bash
pip install clinproof
```

## Quickstart

```python
import clinproof

records = [
    clinproof.LabRecord(name="HbA1c", loinc_code="4548-4", value="5.6", unit="%", collected_at="2025-10-01"),
    clinproof.LabRecord(name="HbA1c", loinc_code="4548-4", value="6.3", unit="%", collected_at="2026-11-18"),
]
report = clinproof.verify_clinical_output(
    "On 2026-11-18 HbA1c decreased to 5.1%. Continue clopidogrel 75mg.",
    records=records,
    genotypes={"CYP2C19": "*2/*2"},
)
for f in report.findings:
    print(f"{f.severity} {f.code}: {f.message}")
```

Output:

```text
ERROR NUMERIC_ECHO_MISMATCH: Hallucinated/ungrounded lab value 5.1 % for 4548-4; source records contain: [5.6 %, 6.3 %].
CRITICAL TREND_DIRECTION_MISMATCH: TrendDirectionMismatch for 糖化血红蛋白 (Hemoglobin A1c): LLM claimed DOWN ('decreased'), but ground truth went 5.6 -> 6.3 % (direction=UP, strict=UP, delta=+0.7).
CRITICAL PGX_CONTRAINDICATION_VIOLATION: CPIC Level A CONTRAINDICATED: LLM mentions clopidogrel without contraindication/avoidance warning for CYP2C19 (POOR_METABOLIZER). Avoid clopidogrel; use alternative antiplatelet therapy (prasugrel or ticagrelor) if no contraindication.
```

## Modules

| Module | Scope & Boundaries | Key Entry Points |
| :--- | :--- | :--- |
| `clinproof.numeric_echo` | Verifies cited lab values, censored operators, reference ranges, and dates against `LabRecord` inputs (EN/ZH prose). | `verify_numeric_echo` |
| `clinproof.loinc_units` | `Decimal` conversions across 35 LOINC codes (140 EN/ZH aliases), affine NGSP/IFCC HbA1c with non-negative floor on `<`/`<=`, and strict dimension checks (e.g. eGFR BSA vs unindexed `mL/min`). | `convert_unit`, `convert_censored_value`, `resolve_loinc`, `normalize_unit` |
| `clinproof.censored_bounds` | Preserves `<`/`<=`/`>`/`>=` bounds as intervals (`[0, v)`, `(v, +inf)`), strips inline reference annotations before qualitative polarity matching, and marks overlapping intervals `INDETERMINATE`. | `parse_censored_value`, `parse_reference_interval`, `compare_to_reference`, `compare_censored` |
| `clinproof.trend_lock` | Chronologically sorts mixed-unit lab series, computes `Decimal` deltas and OLS slopes, checks direction and distance-to-reference valence, and supports explicit span anchors (`from V1 to V2`). | `compute_trend`, `verify_trend_lock` |
| `clinproof.left_censored_kinetics` | Evaluates longitudinal `<LLOQ` left-censored marker kinetics without substituting detection limits as exact values, fitting `Decimal.ln()` post-nadir doubling time with Student-`t` 95% CIs and stage action-threshold checks. | `analyze_left_censored_kinetics`, `verify_left_censored_kinetics`, `KineticsPoint` |
| `clinproof.order_gates` | Evaluates caller-supplied pre-procedure/medication lab prerequisites, missing-baseline gates, washout windows, and quantitative cutoffs with `Decimal` unit conversion. | `evaluate_order_gates`, `verify_order_gates`, `OrderGateRule`, `BaselineCheckSpec` |
| `clinproof.evidence_arbiter` | Combines multi-model proposals under deterministic safety vetoes, interval consensus checks, and digest-only `clinical.arbiter.v1` receipts. | `EvidenceArbiter`, `ModelCandidate`, `arbitrate_candidates` |
| `clinproof.cpic_pgx` | Evaluates 9 CPIC Level A gene-drug families (67 EN/ZH drug aliases) with `UNKNOWN` fallback on uncataloged alleles, negation lookbehind, and directional drug-switch checks. | `infer_phenotype`, `normalize_drug_name`, `check_cpic_pgx`, `verify_pgx_safety` |
| `clinproof.variant_guard` | Checks GRCh38 vs GRCh37 build, 1-based VCF vs 0-based BED coordinates, `REF>ALT` alleles, AlphaMissense `[0, 0.34)` / `[0.34, 0.564]` / `(0.564, 1.0]` cutoffs, and AlphaGenome v2 signed vs unsigned scorers when summarized by LLMs. | `classify_alphamissense`, `verify_variant_output`, `VariantRecord`, `AlphaMissenseRecord`, `RegulatoryScoreRecord` |
| `clinproof.txgemma_guard` | Checks OpenSMILES syntax and stereocenter echo without RDKit, molar potency conversions (`fM`..`M`), `pIC50 = -log10(M)`, inverse `IC50` potency ordering, per-clause ADMET polarity, and Lipinski Rule-of-5. | `validate_smiles_syntax`, `convert_molar_potency`, `ic50_to_pic50`, `pic50_to_ic50`, `verify_txgemma_output` |
| `clinproof.verifier` | Runs all applicable checks for supplied records and returns a frozen `VerificationReport`. | `verify_clinical_output`, `ClinProofVerifier` |

`report.to_receipt_payload(profile="clinical.guard.v1")` exports a plain summary `dict` that omits raw prose and replaces non-LOINC trend keys with `custom:<sha256[:12]>`. See [`benchmarks/lloq_censored_kinetics/`](https://github.com/Ziqi/clinproof/tree/main/benchmarks/lloq_censored_kinetics) for the 10-line reproducible `<LLOQ` censored-kinetics hallucination benchmark (`0/1,000 empirical false positives, 95% Clopper-Pearson upper bound <= 0.37%`). Run the offline test suite with `pytest`.

## CLI

```bash
clinproof convert --analyte 1558-6 --value 5.55 --from mmol/L --to mg/dL --quantize 0.1
clinproof pgx --gene "HLA-B*58:01" --diplotype positive --drug allopurinol
clinproof variant --score 0.92
clinproof potency --value 100 --unit nM --to uM --smiles "C[C@H](N)c1ccccc1"
clinproof verify --text "On 2026-11-18 HbA1c decreased to 5.1%." --records labs.json --genotypes pgx.json --format text
```

## Non-Medical Device (Non-SaMD) Notice

`clinproof` checks consistency between generated text and structured source records. It is **not Software as a Medical Device (SaMD)** and is not intended for diagnosis, triage, or treatment decisions; clinical judgment must be made by a qualified healthcare professional.

## License and Attribution

Licensed under [Apache-2.0](https://github.com/Ziqi/clinproof/blob/main/LICENSE).

LOINC is a registered trademark of Regenstrief Institute, Inc. `clinproof` references standard LOINC identifier strings for unit-conversion lookup and does not bundle or redistribute the LOINC table; LOINC content is available at no cost under the [LOINC License Terms](https://loinc.org/license/).

```bibtex
@software{xiao2026clinproof,
  author  = {Xiao, Ziqi},
  title   = {clinproof: Clinical, Genomic, and Therapeutic Consistency Verifier for LLM Outputs},
  year    = {2026},
  url     = {https://github.com/Ziqi/clinproof},
  license = {Apache-2.0}
}
```
