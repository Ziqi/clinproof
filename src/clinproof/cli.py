"""Command-line interface (`clinproof verify | convert | pgx | variant | potency | version`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from clinproof import __version__
from clinproof.censored_bounds import parse_censored_value
from clinproof.cpic_pgx import check_cpic_pgx
from clinproof.loinc_units import convert_censored_value, convert_unit, resolve_loinc
from clinproof.txgemma_guard import (
    convert_molar_potency,
    ic50_to_pic50,
    validate_smiles_syntax,
)
from clinproof.types import ClinProofError, TrendDirectionMismatch
from clinproof.variant_guard import classify_alphamissense
from clinproof.verifier import verify_clinical_output


def _load_json_file(path_str: str) -> Any:
    p = Path(path_str)
    return json.loads(p.read_text(encoding="utf-8"))


def _cmd_verify(args: argparse.Namespace) -> int:
    text = args.text
    if args.text_file:
        text = Path(args.text_file).read_text(encoding="utf-8")
    elif text is None:
        if not sys.stdin.isatty():
            text = sys.stdin.read()
        else:
            print("Error: provide --text, --text-file, or stdin.", file=sys.stderr)
            return 1

    records = _load_json_file(args.records) if args.records else None
    genotypes = _load_json_file(args.genotypes) if args.genotypes else None
    variants = _load_json_file(args.variants) if args.variants else None
    alphamissense = _load_json_file(args.alphamissense) if args.alphamissense else None
    regulatory = _load_json_file(args.regulatory) if args.regulatory else None
    molecules = _load_json_file(args.molecules) if args.molecules else None
    potencies = _load_json_file(args.potencies) if args.potencies else None
    admet = _load_json_file(args.admet) if args.admet else None
    medications = [m.strip() for m in args.medications.split(",") if m.strip()] if args.medications else None
    allowed_dates = [d.strip() for d in args.allowed_dates.split(",") if d.strip()] if args.allowed_dates else None

    try:
        report = verify_clinical_output(
            text,
            records=records,
            genotypes=genotypes,
            medications=medications,
            allowed_dates=allowed_dates,
            strict_trend=args.strict_trend,
            variants=variants,
            alphamissense=alphamissense,
            regulatory_scores=regulatory,
            molecules=molecules,
            potencies=potencies,
            admet=admet,
        )
    except TrendDirectionMismatch as exc:
        payload = {
            "ok": False,
            "error": "TrendDirectionMismatch",
            "message": str(exc),
            "findings": [f.to_dict() for f in exc.findings],
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 2
    except ClinProofError as exc:
        print(json.dumps({"ok": False, "error": type(exc).__name__, "message": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1

    if args.format == "json":
        print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
    else:
        status = "PASS" if report.ok else "FAIL"
        print(f"clinproof verify: {status} (errors={report.error_count}, critical={report.critical_count}, findings={len(report.findings)})")
        for f in report.findings:
            print(f"  [{f.severity}] ({f.operator}/{f.code}) {f.message}")
        for a in report.pgx_alerts:
            print(f"  [PGX:{a.action}] {a.gene} ({a.phenotype}) x {a.drug_generic}: {a.recommendation}")
    return 0 if report.ok else 2


def _cmd_convert(args: argparse.Namespace) -> int:
    try:
        cv = parse_censored_value(args.value)
        loinc = resolve_loinc(args.analyte) or args.analyte
        if cv.is_censored:
            out_cv = convert_censored_value(args.analyte, args.value, args.from_unit, args.to_unit, quantize=args.quantize)
            res = {
                "analyte": args.analyte,
                "loinc": loinc,
                "input": f"{args.value} {args.from_unit}",
                "output": f"{out_cv.raw} {args.to_unit}",
                "censored": out_cv.to_dict(),
            }
        else:
            out_val = convert_unit(args.analyte, args.value, args.from_unit, args.to_unit, quantize=args.quantize)
            res = {
                "analyte": args.analyte,
                "loinc": loinc,
                "input": f"{args.value} {args.from_unit}",
                "output": f"{out_val} {args.to_unit}",
                "value": str(out_val),
                "unit": args.to_unit,
            }
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0
    except (ClinProofError, ValueError) as exc:
        print(json.dumps({"ok": False, "error": type(exc).__name__, "message": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2


def _cmd_pgx(args: argparse.Namespace) -> int:
    if args.genotypes:
        genotypes = _load_json_file(args.genotypes)
    elif args.gene and args.diplotype:
        genotypes = {args.gene: args.diplotype}
    else:
        print("Error: provide either --genotypes <json> or both --gene and --diplotype.", file=sys.stderr)
        return 1

    meds = [m.strip() for m in args.drug.split(",") if m.strip()] if args.drug else []
    alerts = check_cpic_pgx(genotypes, meds)
    payload = {
        "ok": not any(a.action in ("CONTRAINDICATED", "AVOID") for a in alerts),
        "alert_count": len(alerts),
        "alerts": [a.to_dict() for a in alerts],
    }
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0 if payload["ok"] else 2


def _cmd_variant(args: argparse.Namespace) -> int:
    try:
        cls = classify_alphamissense(args.score)
        payload = {"score": str(args.score), "classification": cls}
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0
    except ValueError as exc:
        print(json.dumps({"ok": False, "error": "ValueError", "message": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2


def _cmd_potency(args: argparse.Namespace) -> int:
    try:
        out: dict[str, Any] = {}
        if args.smiles:
            ok, errs = validate_smiles_syntax(args.smiles)
            out["smiles"] = args.smiles
            out["smiles_valid"] = ok
            out["smiles_errors"] = errs
            if not ok:
                print(json.dumps(out, indent=2, ensure_ascii=False))
                return 2
        if args.value is not None:
            out["input"] = f"{args.value} {args.unit}"
            out["pic50"] = str(ic50_to_pic50(args.value, args.unit))
            if args.to_unit:
                out["converted"] = f"{convert_molar_potency(args.value, args.unit, args.to_unit)} {args.to_unit}"
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return 0
    except (ClinProofError, ValueError) as exc:
        print(json.dumps({"ok": False, "error": type(exc).__name__, "message": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="clinproof",
        description="Verify clinical, genomic, and therapeutic claims in LLM outputs",
    )
    parser.add_argument("-V", "--version", action="version", version=f"clinproof {__version__}")
    sub = parser.add_subparsers(dest="command")

    p_ver = sub.add_parser("verify", help="Verify LLM clinical/biomedical prose against structured ground truth")
    p_ver.add_argument("--text", default=None, help="LLM output text to verify")
    p_ver.add_argument("--text-file", default=None, help="Path to text file containing LLM output")
    p_ver.add_argument("--records", default=None, help="Path to JSON file with structured LabRecord list")
    p_ver.add_argument("--genotypes", default=None, help="Path to JSON file with genotype map or list")
    p_ver.add_argument("--variants", default=None, help="Path to JSON file with VariantRecord list")
    p_ver.add_argument("--alphamissense", default=None, help="Path to JSON file with AlphaMissenseRecord list")
    p_ver.add_argument("--regulatory", default=None, help="Path to JSON file with RegulatoryScoreRecord list")
    p_ver.add_argument("--molecules", default=None, help="Path to JSON file with MoleculeRecord list")
    p_ver.add_argument("--potencies", default=None, help="Path to JSON file with PotencyRecord list")
    p_ver.add_argument("--admet", default=None, help="Path to JSON file with AdmetRecord list")
    p_ver.add_argument("--medications", default="", help="Comma-separated active medication list")
    p_ver.add_argument("--allowed-dates", default="", help="Comma-separated extra allowed ISO dates")
    p_ver.add_argument("--strict-trend", action="store_true", help="Raise TrendDirectionMismatch immediately")
    p_ver.add_argument("--format", choices=("json", "text"), default="json", help="Output format")

    p_conv = sub.add_parser("convert", help="Exact Decimal LOINC/UCUM clinical unit conversion")
    p_conv.add_argument("--analyte", required=True, help="LOINC code or bilingual analyte name")
    p_conv.add_argument("--value", required=True, help="Numeric or censored value (e.g. 5.55 or '<0.5')")
    p_conv.add_argument("--from", dest="from_unit", required=True, help="Source clinical unit")
    p_conv.add_argument("--to", dest="to_unit", required=True, help="Target clinical unit")
    p_conv.add_argument("--quantize", default=None, help="Optional Decimal quantization (e.g. '0.01')")

    p_pgx = sub.add_parser("pgx", help="Evaluate CPIC Level A pharmacogenomics red-line rules")
    p_pgx.add_argument("--gene", default="", help="Gene symbol (e.g. CYP2C19, SLCO1B1, HLA-B*58:01)")
    p_pgx.add_argument("--diplotype", default="", help="Diplotype, rsID genotype, or status (e.g. '*2/*2', 'positive')")
    p_pgx.add_argument("--genotypes", default=None, help="Path to JSON file with genotype map or list")
    p_pgx.add_argument("--drug", required=True, help="Medication name(s), comma-separated (EN or ZH)")

    p_var = sub.add_parser("variant", help="Classify AlphaMissense score in [0, 1]")
    p_var.add_argument("--score", required=True, help="AlphaMissense pathogenicity score in [0, 1]")

    p_pot = sub.add_parser("potency", help="Validate SMILES syntax and convert IC50/Ki molar units & pIC50")
    p_pot.add_argument("--value", default=None, help="Concentration potency value (e.g. 100)")
    p_pot.add_argument("--unit", default="nM", help="Source molar unit (default: nM)")
    p_pot.add_argument("--to", dest="to_unit", default=None, help="Optional target molar unit (e.g. uM)")
    p_pot.add_argument("--smiles", default=None, help="Optional SMILES string to syntax-validate")

    sub.add_parser("version", help="Print clinproof version")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "verify":
        return _cmd_verify(args)
    if args.command == "convert":
        return _cmd_convert(args)
    if args.command == "pgx":
        return _cmd_pgx(args)
    if args.command == "variant":
        return _cmd_variant(args)
    if args.command == "potency":
        return _cmd_potency(args)
    if args.command == "version":
        print(f"clinproof {__version__}")
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
