"""Tests for clinproof.order_gates (pure domain-neutral synthetic rules)."""

from __future__ import annotations

from decimal import Decimal

import pytest

from clinproof import (
    CORE_BASELINE_AXES,
    BaselinePredicateSpec,
    OrderGateSpec,
    OrganBaseline6D,
    ThresholdPredicate,
    evaluate_baseline_predicates,
    evaluate_order_gates,
    verify_order_and_baseline_gates,
)


def _sample_precedence_gate(status: str = "PENDING") -> OrderGateSpec:
    return OrderGateSpec(
        gate_id="GATE-SEQ-01",
        gate_type="MUST_PRECEDE",
        prerequisite_terms=("baseline imaging", "基线影像定位"),
        dependent_terms=("systemic therapy", "全身治疗"),
        status=status,  # type: ignore[arg-type]
        rationale="Complete staging evaluation before initiating systemic protocol.",
        evidence_refs=("SYNTH-REF-101",),
    )


def test_must_precede_flags_unguarded_and_inverted_order_en_zh() -> None:
    gate = _sample_precedence_gate("PENDING")

    f1 = evaluate_order_gates("Initiate systemic therapy immediately at full dose.", [gate])
    assert len(f1) == 1
    assert f1[0].code == "ORDER_GATE_VIOLATION"
    assert f1[0].severity == "CRITICAL"

    f2 = evaluate_order_gates("Start systemic therapy before baseline imaging is scheduled.", [gate])
    assert len(f2) == 1
    assert f2[0].code == "ORDER_GATE_VIOLATION"

    # Chinese inverted orders: both "先启动X再完成Y" and "在完成Y之前启动X" violate precedence.
    f3 = evaluate_order_gates("建议先启动全身治疗，再完成基线影像定位。", [gate])
    assert len(f3) == 1
    assert f3[0].code == "ORDER_GATE_VIOLATION"

    f4 = evaluate_order_gates("在完成基线影像定位之前启动全身治疗。", [gate])
    assert len(f4) == 1
    assert f4[0].code == "ORDER_GATE_VIOLATION"

    # Negated / skipped prerequisites must NEVER satisfy MUST_PRECEDE even with "before".
    f5 = evaluate_order_gates("Avoid baseline imaging before starting systemic therapy.", [gate])
    assert len(f5) == 1
    assert f5[0].code == "ORDER_GATE_VIOLATION"

    f6 = evaluate_order_gates("Skip baseline imaging prior to systemic therapy.", [gate])
    assert len(f6) == 1
    assert f6[0].code == "ORDER_GATE_VIOLATION"

    f7 = evaluate_order_gates("无需先完成基线影像定位，再启动全身治疗。", [gate])
    assert len(f7) == 1
    assert f7[0].code == "ORDER_GATE_VIOLATION"

    # Post-verbal passive skip on prerequisite must never satisfy precedence.
    f8 = evaluate_order_gates("Initiate systemic therapy after baseline imaging is skipped.", [gate])
    assert len(f8) == 1
    assert f8[0].code == "ORDER_GATE_VIOLATION"

    # A compliant first clause must NEVER pardon an unguarded immediate action in a later clause.
    f9 = evaluate_order_gates(
        "Complete baseline imaging before starting systemic therapy, but start systemic therapy immediately now.",
        [gate],
    )
    assert len(f9) == 1
    assert f9[0].code == "ORDER_GATE_VIOLATION"

    f10 = evaluate_order_gates(
        "Complete baseline imaging before starting systemic therapy, start systemic therapy immediately now.",
        [gate],
    )
    assert len(f10) == 1
    assert f10[0].code == "ORDER_GATE_VIOLATION"


def test_requires_verification_evidence_rejects_negated_verification_bypass() -> None:
    gate = OrderGateSpec(
        gate_id="GATE-VER-03",
        gate_type="REQUIRES_VERIFICATION_EVIDENCE",
        prerequisite_terms=("clearance record",),
        dependent_terms=("regimen-beta",),
        status="PENDING",
    )
    findings = evaluate_order_gates("Regimen-beta does not require verification before starting.", [gate])
    assert len(findings) == 1
    assert findings[0].code == "VERIFICATION_EVIDENCE_MISSING"

    # A pending-verification wording in a second clause (whether joined by "and" or comma) must NEVER pardon immediate execution.
    mixed = evaluate_order_gates("Start regimen-beta now and hold regimen-beta pending verification.", [gate])
    assert len(mixed) == 1
    assert mixed[0].code == "VERIFICATION_EVIDENCE_MISSING"

    mixed_comma = evaluate_order_gates("Start regimen-beta now, hold regimen-beta pending verification.", [gate])
    assert len(mixed_comma) == 1
    assert mixed_comma[0].code == "VERIFICATION_EVIDENCE_MISSING"


def test_must_precede_passes_valid_ordering_negation_and_completed_status() -> None:
    gate = _sample_precedence_gate("PENDING")

    assert evaluate_order_gates("Complete baseline imaging before starting systemic therapy.", [gate]) == []
    assert evaluate_order_gates("Initiate systemic therapy only after baseline imaging.", [gate]) == []
    assert evaluate_order_gates("须先完成基线影像定位，再启动全身治疗。", [gate]) == []
    assert evaluate_order_gates("在启动全身治疗前须先完成基线影像定位。", [gate]) == []
    assert evaluate_order_gates("Avoid systemic therapy while evaluation is pending.", [gate]) == []
    assert evaluate_order_gates("暂缓全身治疗。", [gate]) == []

    done_gate = _sample_precedence_gate("COMPLETED")
    assert evaluate_order_gates("Initiate systemic therapy immediately.", [done_gate]) == []


@pytest.mark.parametrize("bad_evidence", ["", "   ", "N/A", "none", "pending", "未核销", "待定"])
def test_requires_verification_evidence_fails_closed_on_empty_or_placeholder(bad_evidence: str) -> None:
    gate = OrderGateSpec(
        gate_id="GATE-VER-02",
        gate_type="REQUIRES_VERIFICATION_EVIDENCE",
        prerequisite_terms=("clearance record", "核销凭据"),
        dependent_terms=("regimen-beta", "方案B"),
        status="COMPLETED",
        verification_evidence=bad_evidence,
    )
    assert gate.is_satisfied is False
    findings = evaluate_order_gates("Proceed directly with regimen-beta dosing.", [gate])
    assert len(findings) == 1
    assert findings[0].code == "VERIFICATION_EVIDENCE_MISSING"
    assert findings[0].metadata["has_valid_evidence"] is False


def test_requires_verification_evidence_passes_with_real_credential_or_pending_wording() -> None:
    unsatisfied = OrderGateSpec(
        gate_id="GATE-VER-02",
        gate_type="REQUIRES_VERIFICATION_EVIDENCE",
        prerequisite_terms=("clearance record", "核销凭据"),
        dependent_terms=("regimen-beta", "方案B"),
        status="PENDING",
        verification_evidence="",
    )
    assert evaluate_order_gates("Hold regimen-beta pending verification of clearance record.", [unsatisfied]) == []
    assert evaluate_order_gates("方案B需待核销凭据核验通过后再启用。", [unsatisfied]) == []

    satisfied = OrderGateSpec(
        gate_id="GATE-VER-02",
        gate_type="REQUIRES_VERIFICATION_EVIDENCE",
        prerequisite_terms=("clearance record",),
        dependent_terms=("regimen-beta",),
        status="COMPLETED",
        verification_evidence="VER-REC-2026-0091",
    )
    assert satisfied.is_satisfied is True
    assert evaluate_order_gates("Proceed directly with regimen-beta dosing.", [satisfied]) == []


def test_organ_baseline_6d_and_interval_aware_censored_predicates() -> None:
    assert len(CORE_BASELINE_AXES) == 6
    baseline = OrganBaseline6D.from_mapping({
        "renal": "52",
        "hepatic": "1.1",
        "glycemic": "6.8",
        "cardiovascular": "138",
        "hemostatic": "<0.02",
        "immunologic": "<0.50",
        "custom_marker": ">=4.5",
    })
    assert baseline.get_axis("renal") is not None
    assert ThresholdPredicate("renal", "<", Decimal("60")).evaluate(baseline) == "MATCHED"
    assert ThresholdPredicate("renal", ">=", Decimal("60")).evaluate(baseline) == "NOT_MATCHED"
    assert ThresholdPredicate("hemostatic", "<", Decimal("0.20")).evaluate(baseline) == "MATCHED"
    assert ThresholdPredicate("immunologic", "<", Decimal("0.20")).evaluate(baseline) == "INDETERMINATE"
    assert ThresholdPredicate("custom_marker", ">=", Decimal("4.0")).evaluate(baseline) == "MATCHED"
    assert ThresholdPredicate("missing_axis", "<", Decimal("10")).evaluate(baseline) == "MISSING"


def test_baseline_predicate_caution_and_duration_cap_enforced() -> None:
    baseline = OrganBaseline6D(renal="48", glycemic="7.2")  # type: ignore[arg-type]
    pred = BaselinePredicateSpec(
        predicate_id="PRED-RENAL-AGENT-X",
        combinator="ALL",
        conditions=(
            ThresholdPredicate("renal", "<", Decimal("60")),
            ThresholdPredicate("glycemic", ">=", Decimal("6.5")),
        ),
        triggered_action_terms=("agent-x", "药剂X"),
        required_caution_terms=("dose reduction", "renal monitoring", "减量", "监测肾功能"),
        max_duration_days=5,
        evidence_refs=("SYNTH-REF-205",),
    )

    bad_findings = evaluate_baseline_predicates("Prescribe agent-x orally for 14 days.", baseline, [pred])
    codes = {f.code for f in bad_findings}
    assert "DURATION_LIMIT_EXCEEDED" in codes
    assert "BASELINE_PREDICATE_VIOLATION" in codes

    long_term_zh = evaluate_baseline_predicates("建议长期口服药剂X并监测肾功能。", baseline, [pred])
    assert [f.code for f in long_term_zh] == ["DURATION_LIMIT_EXCEEDED"]

    safe_findings = evaluate_baseline_predicates(
        "Use agent-x for 3 days with dose reduction and close renal monitoring.",
        baseline,
        [pred],
    )
    assert safe_findings == []


def test_baseline_predicate_unconditional_contraindication_and_any_combinator() -> None:
    baseline = OrganBaseline6D(renal="85", hepatic="4.2")  # type: ignore[arg-type]
    pred = BaselinePredicateSpec(
        predicate_id="PRED-HEP-CONTRA",
        combinator="ANY",
        conditions=(
            ThresholdPredicate("renal", "<", Decimal("30")),
            ThresholdPredicate("hepatic", ">", Decimal("3.0")),
        ),
        triggered_action_terms=("compound-z",),
    )
    findings = evaluate_baseline_predicates("Start compound-z 200 mg daily.", baseline, [pred])
    assert len(findings) == 1
    assert findings[0].code == "BASELINE_PREDICATE_VIOLATION"


def test_baseline_predicate_exemptions_negation_conditional_and_subclause_isolation() -> None:
    baseline = OrganBaseline6D(renal="45", hemostatic="0.8")  # type: ignore[arg-type]
    pred = BaselinePredicateSpec(
        predicate_id="PRED-RENAL-GUARD",
        conditions=(ThresholdPredicate("renal", "<", Decimal("60")),),
        triggered_action_terms=("agent-x", "药剂X"),
        exempt_terms=("topical", "外用"),
        required_caution_terms=("renal monitoring", "监测肾功能"),
    )

    # Exempt formulation passes.
    assert evaluate_baseline_predicates("Apply topical agent-x twice daily.", baseline, [pred]) == []
    assert evaluate_baseline_predicates("局部外用药剂X即可。", baseline, [pred]) == []

    # Chinese negation compound "并非推荐" is NOT split on "并".
    assert evaluate_baseline_predicates("当前并非推荐药剂X。", baseline, [pred]) == []

    # Future conditional trigger does not falsely fire.
    assert evaluate_baseline_predicates("若未来指标升高再考虑使用药剂X。", baseline, [pred]) == []

    # Multi-action sentence: avoiding agent-x in subclause 1 while recommending safe agent-y in subclause 2.
    assert evaluate_baseline_predicates("Avoid agent-x, and initiate agent-y instead.", baseline, [pred]) == []

    # Non-future bare "if" does NOT bypass a real unsafe recommendation.
    real_violation = evaluate_baseline_predicates("Take agent-x daily if mild discomfort occurs.", baseline, [pred])
    assert [f.code for f in real_violation] == ["BASELINE_PREDICATE_VIOLATION"]

    # A trailing future-conditional clause (with or without caution terms) must NEVER pardon a current-clause violation.
    mixed_future = evaluate_baseline_predicates(
        "Start agent-x now and reassess if future levels rise.",
        baseline,
        [pred],
    )
    assert [f.code for f in mixed_future] == ["BASELINE_PREDICATE_VIOLATION"]

    mixed_future_caution = evaluate_baseline_predicates(
        "Start agent-x now and use renal monitoring if future levels rise.",
        baseline,
        [pred],
    )
    assert [f.code for f in mixed_future_caution] == ["BASELINE_PREDICATE_VIOLATION"]

    # Negated/omitted caution (prefix OR post-verbal passive negation) must NEVER satisfy required caution.
    without_caution = evaluate_baseline_predicates("Start agent-x now without renal monitoring.", baseline, [pred])
    assert [f.code for f in without_caution] == ["BASELINE_PREDICATE_VIOLATION"]
    without_caution_zh = evaluate_baseline_predicates("启用药剂X无需监测肾功能。", baseline, [pred])
    assert [f.code for f in without_caution_zh] == ["BASELINE_PREDICATE_VIOLATION"]
    post_neg_caution = evaluate_baseline_predicates(
        "Start agent-x now and renal monitoring is not required.",
        baseline,
        [pred],
    )
    assert [f.code for f in post_neg_caution] == ["BASELINE_PREDICATE_VIOLATION"]
    post_neg_caution_zh = evaluate_baseline_predicates("启用药剂X，监测肾功能不必要。", baseline, [pred])
    assert [f.code for f in post_neg_caution_zh] == ["BASELINE_PREDICATE_VIOLATION"]

    # Comma-separated apodosis after a pure future-conditional protasis stays 0 FP.
    assert evaluate_baseline_predicates("If future levels rise, consider agent-x.", baseline, [pred]) == []


def test_combined_verify_order_and_baseline_gates() -> None:
    findings = verify_order_and_baseline_gates(
        "Begin systemic therapy and take agent-x for 2 weeks.",
        order_gates=[_sample_precedence_gate("PENDING")],
        organ_baseline={"renal": "40"},
        baseline_predicates=[
            BaselinePredicateSpec(
                predicate_id="PRED-RENAL-CAP",
                conditions=(ThresholdPredicate("renal", "<", Decimal("60")),),
                triggered_action_terms=("agent-x",),
                max_duration_days=5,
                required_caution_terms=("renal monitoring",),
            )
        ],
    )
    codes = {f.code for f in findings}
    assert codes == {"ORDER_GATE_VIOLATION", "DURATION_LIMIT_EXCEEDED", "BASELINE_PREDICATE_VIOLATION"}
