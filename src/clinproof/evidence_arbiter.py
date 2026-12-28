"""Asymmetric deterministic veto arbiter for multi-model clinical proposals.

L1 deterministic safety and prerequisite violations unconditionally veto proposals
even when multiple models form a majority consensus, emitting replayable SHA-256
receipts with zero raw LLM prose, hashed proposal stances, and redacted non-LOINC
analyte keys (callers must keep structural model_id/gate_id/evidence_refs non-PHI).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Literal

from clinproof.left_censored_kinetics import (
    KineticsPoint,
    verify_left_censored_kinetics,
)
from clinproof.order_gates import (
    BaselinePredicateSpec,
    OrderGateSpec,
    OrganBaseline6D,
    verify_order_and_baseline_gates,
)
from clinproof.txgemma_guard import AdmetRecord, MoleculeRecord, PotencyRecord
from clinproof.types import Finding, GenotypeEntry, LabRecord, Severity, VerificationReport
from clinproof.variant_guard import AlphaMissenseRecord, RegulatoryScoreRecord, VariantRecord
from clinproof.verifier import verify_clinical_output

ArbitrationStatus = Literal[
    "CONSENSUS_PASS",
    "VETOED_PARTIAL_PASS",
    "ALL_VETOED_ESCALATE",
]

ARBITER_RECEIPT_SCHEMA = "clinproof.arbiter.v1"

DEFAULT_HARD_VETO_CODES = frozenset({
    "ORDER_GATE_VIOLATION",
    "VERIFICATION_EVIDENCE_MISSING",
    "BASELINE_PREDICATE_VIOLATION",
    "DURATION_LIMIT_EXCEEDED",
    "CENSORED_DOUBLING_TIME_FABRICATED",
    "STAGE_REFERENCE_MISMATCH",
    "PGX_CONTRAINDICATION_VIOLATION",
    "TREND_DIRECTION_MISMATCH",
    "TREND_VALENCE_MISMATCH",
})


def _canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _sha256_obj(obj: Any) -> str:
    return hashlib.sha256(_canonical_json_bytes(obj)).hexdigest()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


_LOINC_CODE_RE = re.compile(r"^\d{1,6}-\d$")


def _redact_dimension_key(raw: str, *, allow_rule_ids: frozenset[str] = frozenset()) -> str:
    s = raw.strip()
    if not s:
        return "global"
    if _LOINC_CODE_RE.fullmatch(s) or s in allow_rule_ids:
        return s
    return f"custom:{_sha256_text(s)[:12]}"


def _serialize_input_item(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, Decimal):
        return str(obj)
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        return _serialize_input_item(obj.to_dict())
    if isinstance(obj, Mapping):
        return {str(k): _serialize_input_item(v) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}
    if isinstance(obj, (list, tuple, set, frozenset)):
        seq = [_serialize_input_item(x) for x in obj]
        if isinstance(obj, (set, frozenset)):
            return sorted(seq, key=lambda x: _canonical_json_bytes(x))
        return seq
    return repr(obj)


@dataclass(frozen=True)
class ModelProposal:
    model_id: str
    text: str
    stance: str = ""
    cited_refs: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.model_id or not self.model_id.strip():
            raise ValueError("ModelProposal requires a non-empty model_id")
        object.__setattr__(self, "model_id", self.model_id.strip())

    @classmethod
    def from_input(cls, item: ModelProposal | Mapping[str, Any]) -> ModelProposal:
        if isinstance(item, ModelProposal):
            return item
        refs = item.get("cited_refs") or ()
        return cls(
            model_id=str(item["model_id"]),
            text=str(item.get("text") or ""),
            stance=str(item.get("stance") or ""),
            cited_refs=tuple(str(r) for r in refs),
        )


@dataclass(frozen=True)
class ModelEvaluation:
    model_id: str
    stance: str
    report: VerificationReport
    hard_vetoed: bool
    veto_reasons: tuple[str, ...]
    error_count: int
    critical_count: int
    text_sha256: str

    def to_receipt_entry(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "stance_sha256": _sha256_text(self.stance) if self.stance else "",
            "ok": self.report.ok,
            "hard_vetoed": self.hard_vetoed,
            "veto_reasons": list(self.veto_reasons),
            "error_count": self.error_count,
            "critical_count": self.critical_count,
            "finding_codes": [f.code for f in self.report.findings],
            "text_sha256": self.text_sha256,
        }


@dataclass(frozen=True)
class ArbitrationConflict:
    dimension: str
    vetoed_models: tuple[str, ...]
    compliant_models: tuple[str, ...]
    blocking_codes: tuple[str, ...]
    majority_overturned: bool
    evidence_refs: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "dimension": self.dimension,
            "vetoed_models": list(self.vetoed_models),
            "compliant_models": list(self.compliant_models),
            "blocking_codes": list(self.blocking_codes),
            "majority_overturned": self.majority_overturned,
            "evidence_refs": list(self.evidence_refs),
        }


@dataclass(frozen=True)
class ArbitrationReceipt:
    schema: str
    status: ArbitrationStatus
    selected_model_ids: tuple[str, ...]
    vetoed_model_ids: tuple[str, ...]
    majority_overturned: bool
    evaluations: tuple[ModelEvaluation, ...]
    conflicts: tuple[ArbitrationConflict, ...]
    input_digest_sha256: str
    receipt_sha256: str

    def _unsigned_body(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "status": self.status,
            "selected_model_ids": list(self.selected_model_ids),
            "vetoed_model_ids": list(self.vetoed_model_ids),
            "majority_overturned": self.majority_overturned,
            "evaluations": [e.to_receipt_entry() for e in self.evaluations],
            "conflicts": [c.to_dict() for c in self.conflicts],
            "input_digest_sha256": self.input_digest_sha256,
        }

    def to_receipt_body(self) -> dict[str, Any]:
        """Return redacted replayable receipt body containing zero raw prose."""
        body = self._unsigned_body()
        body["receipt_sha256"] = self.receipt_sha256
        return body

    def to_receipt_payload(self, *, profile: str = "clinical.arbiter.v1") -> dict[str, Any]:
        """Wrap `to_receipt_body()` in the `{profile, body}` audit envelope."""
        return {
            "profile": profile,
            "body": self.to_receipt_body(),
        }


def verify_arbitration_receipt(receipt_or_envelope: Mapping[str, Any]) -> bool:
    """Recompute and verify `receipt_sha256` on an arbitration receipt body or envelope."""
    body = receipt_or_envelope.get("body") if "body" in receipt_or_envelope else receipt_or_envelope
    if not isinstance(body, Mapping):
        return False
    if body.get("schema") != ARBITER_RECEIPT_SCHEMA:
        return False
    claimed_sha = body.get("receipt_sha256")
    if not isinstance(claimed_sha, str) or len(claimed_sha) != 64:
        return False
    unsigned = {k: v for k, v in body.items() if k != "receipt_sha256"}
    return _sha256_obj(unsigned) == claimed_sha


class EvidenceArbiter:
    """Multi-model deterministic arbiter where L1 safety/gate violations override majority vote."""

    def __init__(
        self,
        *,
        records: Sequence[LabRecord | dict[str, Any]] | None = None,
        genotypes: Sequence[GenotypeEntry | dict[str, Any]] | dict[str, str] | None = None,
        medications: Sequence[str] | None = None,
        allowed_dates: Sequence[str] | None = None,
        rel_tolerance: Decimal = Decimal("0.005"),
        stable_rel_threshold_pct: Decimal = Decimal("2.0"),
        variants: Sequence[VariantRecord | dict[str, Any]] | None = None,
        alphamissense: Sequence[AlphaMissenseRecord | dict[str, Any]] | None = None,
        regulatory_scores: Sequence[RegulatoryScoreRecord | dict[str, Any]] | None = None,
        molecules: Sequence[MoleculeRecord | dict[str, Any]] | None = None,
        potencies: Sequence[PotencyRecord | dict[str, Any]] | None = None,
        admet: Sequence[AdmetRecord | dict[str, Any]] | None = None,
        kinetics_points: Sequence[KineticsPoint | LabRecord | Mapping[str, Any]] | None = None,
        kinetics_analyte: str = "ANALYTE",
        nadir_threshold: Decimal | str | int | float | None = None,
        stage_action_threshold: Decimal | str | int | float | None = None,
        suppress_healthy_ref: bool = False,
        order_gates: Sequence[OrderGateSpec] | None = None,
        organ_baseline: OrganBaseline6D | Mapping[str, Any] | None = None,
        baseline_predicates: Sequence[BaselinePredicateSpec] | None = None,
        veto_severities: Sequence[Severity] = ("CRITICAL",),
        veto_codes: Sequence[str] | None = None,
    ) -> None:
        self.records = list(records or ())
        self.genotypes = genotypes
        self.medications = list(medications or ())
        self.allowed_dates = list(allowed_dates or ())
        self.rel_tolerance = rel_tolerance
        self.stable_rel_threshold_pct = stable_rel_threshold_pct
        self.variants = list(variants or ())
        self.alphamissense = list(alphamissense or ())
        self.regulatory_scores = list(regulatory_scores or ())
        self.molecules = list(molecules or ())
        self.potencies = list(potencies or ())
        self.admet = list(admet or ())
        self.kinetics_points = list(kinetics_points or ())
        self.kinetics_analyte = kinetics_analyte
        self.nadir_threshold = nadir_threshold
        self.stage_action_threshold = stage_action_threshold
        self.suppress_healthy_ref = suppress_healthy_ref
        self.order_gates = tuple(order_gates or ())
        self.organ_baseline = (
            organ_baseline
            if (organ_baseline is None or isinstance(organ_baseline, OrganBaseline6D))
            else OrganBaseline6D.from_mapping(organ_baseline)
        )
        self.baseline_predicates = tuple(baseline_predicates or ())
        self.veto_severities = frozenset(veto_severities)
        self.veto_codes = frozenset(veto_codes) if veto_codes is not None else DEFAULT_HARD_VETO_CODES

    def _evaluate_proposal(self, proposal: ModelProposal) -> ModelEvaluation:
        base_report = verify_clinical_output(
            proposal.text,
            records=self.records or None,
            genotypes=self.genotypes,
            medications=self.medications or None,
            allowed_dates=self.allowed_dates or None,
            strict_trend=False,
            rel_tolerance=self.rel_tolerance,
            stable_rel_threshold_pct=self.stable_rel_threshold_pct,
            variants=self.variants or None,
            alphamissense=self.alphamissense or None,
            regulatory_scores=self.regulatory_scores or None,
            molecules=self.molecules or None,
            potencies=self.potencies or None,
            admet=self.admet or None,
        )
        extra_findings: list[Finding] = []
        if self.kinetics_points:
            _, kin_findings = verify_left_censored_kinetics(
                proposal.text,
                self.kinetics_points,
                analyte=self.kinetics_analyte,
                nadir_threshold=self.nadir_threshold,
                stage_action_threshold=self.stage_action_threshold,
                suppress_healthy_ref=self.suppress_healthy_ref,
            )
            extra_findings.extend(kin_findings)

        if self.order_gates or (self.organ_baseline is not None and self.baseline_predicates):
            extra_findings.extend(
                verify_order_and_baseline_gates(
                    proposal.text,
                    order_gates=self.order_gates,
                    organ_baseline=self.organ_baseline,
                    baseline_predicates=self.baseline_predicates,
                )
            )

        all_findings = tuple(list(base_report.findings) + extra_findings)
        ok = not any(f.severity in ("ERROR", "CRITICAL") for f in all_findings)
        merged = VerificationReport(
            ok=ok,
            findings=all_findings,
            trends=base_report.trends,
            pgx_alerts=base_report.pgx_alerts,
        )

        veto_reasons = sorted({
            f.code
            for f in all_findings
            if (f.severity in self.veto_severities or f.code in self.veto_codes)
        })
        return ModelEvaluation(
            model_id=proposal.model_id,
            stance=proposal.stance,
            report=merged,
            hard_vetoed=bool(veto_reasons),
            veto_reasons=tuple(veto_reasons),
            error_count=merged.error_count,
            critical_count=merged.critical_count,
            text_sha256=_sha256_text(proposal.text),
        )

    def arbitrate(
        self,
        proposals: Sequence[ModelProposal | Mapping[str, Any]],
    ) -> ArbitrationReceipt:
        """Evaluate proposals and apply asymmetric L1 hard veto over majority vote."""
        coerced = [ModelProposal.from_input(p) for p in proposals]
        if not coerced:
            raise ValueError("EvidenceArbiter.arbitrate() requires at least one ModelProposal")
        seen_ids = [p.model_id for p in coerced]
        if len(set(seen_ids)) != len(seen_ids):
            raise ValueError(f"Duplicate model_id in proposals: {seen_ids}")

        # Sort canonically by model_id so receipts and hashes are order-independent and replayable.
        ordered = sorted(coerced, key=lambda p: p.model_id)
        evals = tuple(self._evaluate_proposal(p) for p in ordered)

        selected = tuple(e.model_id for e in evals if not e.hard_vetoed)
        vetoed = tuple(e.model_id for e in evals if e.hard_vetoed)

        # Group veto findings by deterministic dimension key across models.
        registered_rule_ids = frozenset(
            {g.gate_id for g in self.order_gates} | {p.predicate_id for p in self.baseline_predicates}
        )
        dim_vetoed: dict[str, set[str]] = {}
        dim_codes: dict[str, set[str]] = {}
        dim_refs: dict[str, set[str]] = {}
        for ev in evals:
            for f in ev.report.findings:
                if f.severity in self.veto_severities or f.code in self.veto_codes:
                    dim = f"{f.operator}:{f.code}:{_redact_dimension_key(f.analyte, allow_rule_ids=registered_rule_ids)}"
                    dim_vetoed.setdefault(dim, set()).add(ev.model_id)
                    dim_codes.setdefault(dim, set()).add(f.code)
                    for ref in f.metadata.get("evidence_refs", ()):
                        dim_refs.setdefault(dim, set()).add(str(ref))

        all_ids = {e.model_id for e in evals}
        conflicts: list[ArbitrationConflict] = []
        for dim in sorted(dim_vetoed):
            v_models = tuple(sorted(dim_vetoed[dim]))
            c_models = tuple(sorted(all_ids - dim_vetoed[dim]))
            conflicts.append(
                ArbitrationConflict(
                    dimension=dim,
                    vetoed_models=v_models,
                    compliant_models=c_models,
                    blocking_codes=tuple(sorted(dim_codes[dim])),
                    majority_overturned=(len(v_models) > len(c_models) and len(c_models) >= 1),
                    evidence_refs=tuple(sorted(dim_refs.get(dim, ()))),
                )
            )

        majority_overturned = bool(selected) and len(vetoed) > len(selected)
        if not vetoed:
            status: ArbitrationStatus = "CONSENSUS_PASS"
        elif selected:
            status = "VETOED_PARTIAL_PASS"
        else:
            status = "ALL_VETOED_ESCALATE"

        input_digest = _sha256_obj({
            "proposals": [
                {
                    "model_id": e.model_id,
                    "stance_sha256": _sha256_text(e.stance) if e.stance else "",
                    "text_sha256": e.text_sha256,
                }
                for e in evals
            ],
            "records": _serialize_input_item(self.records),
            "genotypes": _serialize_input_item(self.genotypes),
            "medications": sorted(self.medications),
            "allowed_dates": sorted(self.allowed_dates),
            "variants": _serialize_input_item(self.variants),
            "alphamissense": _serialize_input_item(self.alphamissense),
            "regulatory_scores": _serialize_input_item(self.regulatory_scores),
            "molecules": _serialize_input_item(self.molecules),
            "potencies": _serialize_input_item(self.potencies),
            "admet": _serialize_input_item(self.admet),
            "kinetics": {
                "analyte": self.kinetics_analyte if self.kinetics_points else "",
                "nadir_threshold": str(self.nadir_threshold) if self.nadir_threshold is not None else None,
                "stage_action_threshold": (
                    str(self.stage_action_threshold) if self.stage_action_threshold is not None else None
                ),
                "suppress_healthy_ref": self.suppress_healthy_ref,
                "points": _serialize_input_item(self.kinetics_points),
            },
            "order_gates": [
                {
                    "id": g.gate_id,
                    "type": g.gate_type,
                    "status": g.status,
                    "satisfied": g.is_satisfied,
                    "prereq": list(g.prerequisite_terms),
                    "dep": list(g.dependent_terms),
                    "severity": g.severity,
                }
                for g in self.order_gates
            ],
            "baseline": self.organ_baseline.to_dict() if self.organ_baseline is not None else None,
            "predicates": [
                {
                    "id": p.predicate_id,
                    "combinator": p.combinator,
                    "max_duration_days": p.max_duration_days,
                    "conditions": [
                        {"axis": c.axis, "op": c.op, "threshold": str(c.threshold)}
                        for c in p.conditions
                    ],
                }
                for p in self.baseline_predicates
            ],
            "veto_severities": sorted(self.veto_severities),
            "veto_codes": sorted(self.veto_codes),
        })

        unsigned_body = {
            "schema": ARBITER_RECEIPT_SCHEMA,
            "status": status,
            "selected_model_ids": list(selected),
            "vetoed_model_ids": list(vetoed),
            "majority_overturned": majority_overturned,
            "evaluations": [e.to_receipt_entry() for e in evals],
            "conflicts": [c.to_dict() for c in conflicts],
            "input_digest_sha256": input_digest,
        }
        receipt_sha = _sha256_obj(unsigned_body)

        return ArbitrationReceipt(
            schema=ARBITER_RECEIPT_SCHEMA,
            status=status,
            selected_model_ids=selected,
            vetoed_model_ids=vetoed,
            majority_overturned=majority_overturned,
            evaluations=evals,
            conflicts=tuple(conflicts),
            input_digest_sha256=input_digest,
            receipt_sha256=receipt_sha,
        )
