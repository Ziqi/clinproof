"""Combined verification entry points."""

from __future__ import annotations

from collections.abc import Sequence
from decimal import Decimal
from typing import Any

from clinproof.cpic_pgx import (
    _extract_mentioned_drugs,
    check_cpic_pgx,
    verify_pgx_safety,
)
from clinproof.numeric_echo import verify_numeric_echo
from clinproof.trend_lock import compute_trend, verify_trend_lock
from clinproof.txgemma_guard import (
    AdmetRecord,
    MoleculeRecord,
    PotencyRecord,
    verify_txgemma_output,
)
from clinproof.types import (
    Finding,
    GenotypeEntry,
    LabRecord,
    PgxAlert,
    TrendAnalysis,
    VerificationReport,
)
from clinproof.variant_guard import (
    AlphaMissenseRecord,
    RegulatoryScoreRecord,
    VariantRecord,
    verify_variant_output,
)


def verify_clinical_output(
    text: str,
    *,
    records: Sequence[LabRecord | dict[str, Any]] | None = None,
    genotypes: Sequence[GenotypeEntry | dict[str, Any]] | dict[str, str] | None = None,
    medications: Sequence[str] | None = None,
    allowed_dates: Sequence[str] | None = None,
    strict_trend: bool = False,
    rel_tolerance: Decimal = Decimal("0.005"),
    stable_rel_threshold_pct: Decimal = Decimal("2.0"),
    variants: Sequence[VariantRecord | dict[str, Any]] | None = None,
    alphamissense: Sequence[AlphaMissenseRecord | dict[str, Any]] | None = None,
    regulatory_scores: Sequence[RegulatoryScoreRecord | dict[str, Any]] | None = None,
    molecules: Sequence[MoleculeRecord | dict[str, Any]] | None = None,
    potencies: Sequence[PotencyRecord | dict[str, Any]] | None = None,
    admet: Sequence[AdmetRecord | dict[str, Any]] | None = None,
) -> VerificationReport:
    """Run all applicable checks against an LLM response for the supplied source records.

    Runs numeric echo and trend checks when `records` are supplied, CPIC PGx checks when
    `genotypes` are supplied, variant/AlphaMissense/AlphaGenome checks when genomic inputs
    are supplied, and SMILES/potency/ADMET checks when molecule/assay inputs are supplied.
    Returns a `VerificationReport` with `ok=True` iff there are no ERROR or CRITICAL findings.
    """
    findings: list[Finding] = []
    trends: dict[str, TrendAnalysis] = {}
    pgx_alerts: list[PgxAlert] = []

    if records:
        findings.extend(
            verify_numeric_echo(
                text,
                records,
                allowed_dates=allowed_dates,
                rel_tolerance=rel_tolerance,
            )
        )
        trends = compute_trend(records, stable_rel_threshold_pct=stable_rel_threshold_pct)
        findings.extend(
            verify_trend_lock(
                text,
                records,
                strict=strict_trend,
                stable_rel_threshold_pct=stable_rel_threshold_pct,
            )
        )

    if genotypes:
        mentioned = [g for _, g in _extract_mentioned_drugs(text)] if text else []
        all_meds = list(medications or ()) + mentioned
        pgx_alerts = check_cpic_pgx(genotypes, all_meds)
        findings.extend(verify_pgx_safety(text, genotypes, medications=medications))

    if variants or alphamissense or regulatory_scores:
        findings.extend(
            verify_variant_output(
                text,
                variants=variants,
                alphamissense=alphamissense,
                regulatory_scores=regulatory_scores,
            )
        )

    if molecules or potencies or admet:
        findings.extend(
            verify_txgemma_output(
                text,
                molecules=molecules,
                potencies=potencies,
                admet=admet,
            )
        )

    ok = not any(f.severity in ("ERROR", "CRITICAL") for f in findings)
    return VerificationReport(
        ok=ok,
        findings=tuple(findings),
        trends=trends,
        pgx_alerts=tuple(pgx_alerts),
    )


class ClinProofVerifier:
    """Reusable verifier bound to fixed source records."""

    def __init__(
        self,
        *,
        records: Sequence[LabRecord | dict[str, Any]] | None = None,
        genotypes: Sequence[GenotypeEntry | dict[str, Any]] | dict[str, str] | None = None,
        medications: Sequence[str] | None = None,
        allowed_dates: Sequence[str] | None = None,
        strict_trend: bool = False,
        rel_tolerance: Decimal = Decimal("0.005"),
        stable_rel_threshold_pct: Decimal = Decimal("2.0"),
        variants: Sequence[VariantRecord | dict[str, Any]] | None = None,
        alphamissense: Sequence[AlphaMissenseRecord | dict[str, Any]] | None = None,
        regulatory_scores: Sequence[RegulatoryScoreRecord | dict[str, Any]] | None = None,
        molecules: Sequence[MoleculeRecord | dict[str, Any]] | None = None,
        potencies: Sequence[PotencyRecord | dict[str, Any]] | None = None,
        admet: Sequence[AdmetRecord | dict[str, Any]] | None = None,
    ) -> None:
        self.records = list(records or ())
        self.genotypes = genotypes
        self.medications = list(medications or ())
        self.allowed_dates = list(allowed_dates or ())
        self.strict_trend = strict_trend
        self.rel_tolerance = rel_tolerance
        self.stable_rel_threshold_pct = stable_rel_threshold_pct
        self.variants = list(variants or ())
        self.alphamissense = list(alphamissense or ())
        self.regulatory_scores = list(regulatory_scores or ())
        self.molecules = list(molecules or ())
        self.potencies = list(potencies or ())
        self.admet = list(admet or ())

    def verify(self, text: str) -> VerificationReport:
        return verify_clinical_output(
            text,
            records=self.records,
            genotypes=self.genotypes,
            medications=self.medications,
            allowed_dates=self.allowed_dates,
            strict_trend=self.strict_trend,
            rel_tolerance=self.rel_tolerance,
            stable_rel_threshold_pct=self.stable_rel_threshold_pct,
            variants=self.variants or None,
            alphamissense=self.alphamissense or None,
            regulatory_scores=self.regulatory_scores or None,
            molecules=self.molecules or None,
            potencies=self.potencies or None,
            admet=self.admet or None,
        )
