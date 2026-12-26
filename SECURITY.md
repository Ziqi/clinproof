# Security Policy (`SECURITY.md`)

## 1. Scope & Threat Model

`clinproof` is a zero-dependency pure-Python standard-library verification engine (`dependencies = []`, zero network calls, zero telemetry, zero bundled model weights).

Security-relevant defect classes in scope include:

1. **Verification Bypass / False-Negative Safety Failures**: Inputs that evade deterministic checks for hallucinated lab values, LOINC/UCUM unit conversions, censored bounds (`<` / `>`), longitudinal trend reversals, CPIC Level A pharmacogenomic contraindications, GRCh38/AlphaMissense/AlphaGenome variant guards, or SMILES/IC50/ADMET polarity guards.
2. **Algorithmic Complexity / ReDoS**: Crafted prose, SMILES strings, or JSON inputs causing catastrophic regex backtracking or unbounded memory/CPU consumption in `verify_clinical_output(...)` or CLI entry points.
3. **Receipt Privacy Leakage**: Unexpected Protected Health Information (PHI) or unredacted custom keys leaking into `to_receipt_body()` / `to_receipt_payload(profile="clinical.guard.v1")` audit envelopes.

`clinproof` is **not Software as a Medical Device (SaMD)** and is not intended for diagnosis, triage, or treatment decisions.

## 2. Supported Versions

| Version | Supported |
| :--- | :---: |
| `0.1.x` | Yes |

## 3. Reporting a Vulnerability

Please report suspected security issues or deterministic bypasses privately via [GitHub Security Advisories](https://github.com/Ziqi/clinproof/security/advisories/new) before public disclosure.

**Zero-PHI Rule**: Never include real Protected Health Information (PHI), patient identifiers, or authentic medical records in issues, pull requests, or security advisories. Always construct 100% fictional synthetic minimal reproducers.
