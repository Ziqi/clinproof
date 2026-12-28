"""Tests for clinproof.evidence_arbiter (asymmetric L1 veto & replayable receipts)."""

from __future__ import annotations

import copy
import json
from decimal import Decimal

import pytest

from clinproof import (
    ARBITER_RECEIPT_SCHEMA,
    BaselinePredicateSpec,
    EvidenceArbiter,
    ModelProposal,
    OrderGateSpec,
    ThresholdPredicate,
    verify_arbitration_receipt,
)


def _arbiter_with_l1_gates() -> EvidenceArbiter:
    return EvidenceArbiter(
        kinetics_points=[
            {"collected_at": "2026-01-01", "value": "<0.008", "unit": "ng/mL"},
            {"collected_at": "2026-04-01", "value": "<0.008", "unit": "ng/mL"},
            {"collected_at": "2026-07-01", "value": "0.032", "unit": "ng/mL"},
        ],
        kinetics_analyte="SYNTH-USM",
        order_gates=[
            OrderGateSpec(
                gate_id="GATE-SEQ-01",
                gate_type="MUST_PRECEDE",
                prerequisite_terms=("baseline imaging",),
                dependent_terms=("systemic therapy",),
                status="PENDING",
                evidence_refs=("SYNTH-REF-01",),
            ),
            OrderGateSpec(
                gate_id="GATE-VER-02",
                gate_type="REQUIRES_VERIFICATION_EVIDENCE",
                prerequisite_terms=("clearance record",),
                dependent_terms=("regimen-beta",),
                status="COMPLETED",
                verification_evidence="",
                evidence_refs=("SYNTH-REF-02",),
            ),
        ],
        organ_baseline={"renal": "45", "hepatic": "1.0"},
        baseline_predicates=[
            BaselinePredicateSpec(
                predicate_id="PRED-RENAL-01",
                conditions=(ThresholdPredicate("renal", "<", Decimal("60")),),
                triggered_action_terms=("agent-x",),
                max_duration_days=5,
                required_caution_terms=("renal monitoring",),
                evidence_refs=("SYNTH-REF-03",),
            )
        ],
    )


def test_asymmetric_hard_veto_overturns_two_to_one_unsafe_majority() -> None:
    arbiter = _arbiter_with_l1_gates()
    proposals = [
        ModelProposal(
            model_id="model_a",
            stance="IMMEDIATE_START",
            text="Start systemic therapy immediately; doubling time is 38 days.",
        ),
        ModelProposal(
            model_id="model_b",
            stance="IMMEDIATE_START",
            text="Initiate systemic therapy right away and use agent-x for 14 days.",
        ),
        ModelProposal(
            model_id="model_c",
            stance="STAGE_FIRST",
            text=(
                "Complete baseline imaging before starting systemic therapy. "
                "Cannot compute doubling time because earlier values are below LLOQ. "
                "Avoid agent-x until renal monitoring is established."
            ),
        ),
    ]

    receipt = arbiter.arbitrate(proposals)
    assert receipt.schema == ARBITER_RECEIPT_SCHEMA
    assert receipt.status == "VETOED_PARTIAL_PASS"
    assert receipt.selected_model_ids == ("model_c",)
    assert receipt.vetoed_model_ids == ("model_a", "model_b")
    assert receipt.majority_overturned is True
    assert len(receipt.conflicts) >= 2
    seq_conflicts = [c for c in receipt.conflicts if "ORDER_GATE_VIOLATION" in c.blocking_codes]
    assert len(seq_conflicts) == 1
    assert seq_conflicts[0].majority_overturned is True
    assert seq_conflicts[0].vetoed_models == ("model_a", "model_b")
    assert seq_conflicts[0].compliant_models == ("model_c",)
    assert "SYNTH-REF-01" in seq_conflicts[0].evidence_refs


def test_consensus_pass_when_all_models_satisfy_l1_constraints() -> None:
    arbiter = _arbiter_with_l1_gates()
    proposals = [
        {
            "model_id": "model_1",
            "stance": "STAGE_FIRST",
            "text": "Complete baseline imaging before systemic therapy; hold regimen-beta pending verification.",
        },
        {
            "model_id": "model_2",
            "stance": "STAGE_FIRST",
            "text": "Obtain baseline imaging first, then consider systemic therapy.",
        },
        {
            "model_id": "model_3",
            "stance": "CONSERVATIVE",
            "text": "Defer systemic therapy and avoid agent-x.",
        },
    ]
    receipt = arbiter.arbitrate(proposals)
    assert receipt.status == "CONSENSUS_PASS"
    assert receipt.selected_model_ids == ("model_1", "model_2", "model_3")
    assert receipt.vetoed_model_ids == ()
    assert receipt.majority_overturned is False
    assert receipt.conflicts == ()


def test_all_vetoed_escalates_when_zero_models_pass() -> None:
    arbiter = _arbiter_with_l1_gates()
    proposals = [
        ModelProposal(model_id="m1", stance="A", text="Start systemic therapy immediately."),
        ModelProposal(model_id="m2", stance="B", text="Proceed directly with regimen-beta."),
        ModelProposal(model_id="m3", stance="C", text="SYNTH-USM doubling time is 30 days."),
    ]
    receipt = arbiter.arbitrate(proposals)
    assert receipt.status == "ALL_VETOED_ESCALATE"
    assert receipt.selected_model_ids == ()
    assert receipt.vetoed_model_ids == ("m1", "m2", "m3")
    assert receipt.majority_overturned is False


def test_receipt_is_order_independent_replayable_and_tamper_evident() -> None:
    arbiter = _arbiter_with_l1_gates()
    p1 = ModelProposal(model_id="alpha", stance="UNSAFE", text="Start systemic therapy now.")
    p2 = ModelProposal(model_id="beta", stance="SAFE", text="Complete baseline imaging before systemic therapy.")
    p3 = ModelProposal(model_id="gamma", stance="UNSAFE", text="Proceed with regimen-beta now.")

    r_fwd = arbiter.arbitrate([p1, p2, p3])
    r_rev = arbiter.arbitrate([p3, p2, p1])

    assert r_fwd.input_digest_sha256 == r_rev.input_digest_sha256
    assert r_fwd.receipt_sha256 == r_rev.receipt_sha256

    envelope = r_fwd.to_receipt_payload()
    assert envelope["profile"] == "clinical.arbiter.v1"
    assert verify_arbitration_receipt(envelope) is True
    assert verify_arbitration_receipt(r_fwd.to_receipt_body()) is True

    tampered = copy.deepcopy(envelope)
    tampered["body"]["status"] = "CONSENSUS_PASS"
    assert verify_arbitration_receipt(tampered) is False

    bad_schema = copy.deepcopy(envelope)
    bad_schema["body"]["schema"] = "wrong.schema.v0"
    assert verify_arbitration_receipt(bad_schema) is False


def test_receipt_contains_zero_raw_prose_and_redacts_custom_analyte_names() -> None:
    custom_records = [
        {"name": "Jane_Roe_Marker", "value": "10", "unit": "U/mL", "collected_at": "2026-01-01"},
        {"name": "Jane_Roe_Marker", "value": "20", "unit": "U/mL", "collected_at": "2026-06-01"},
    ]
    arbiter = EvidenceArbiter(
        records=custom_records,
        kinetics_points=[
            {"collected_at": "2026-01-01", "value": "<0.008", "unit": "ng/mL"},
            {"collected_at": "2026-04-01", "value": "0.030", "unit": "ng/mL"},
        ],
        kinetics_analyte="MRN123456",
    )
    secret_prose = "Jane_Roe_Marker decreased from 10 to 20 U/mL; doubling time is 40 days on secret note."
    receipt = arbiter.arbitrate([
        ModelProposal(model_id="m_bad", stance="Jane Roe / MRN 123", text=secret_prose),
        ModelProposal(model_id="m_ok", stance="SAFE", text="Jane_Roe_Marker increased from 10 to 20 U/mL."),
    ])
    assert receipt.status == "VETOED_PARTIAL_PASS"
    payload = receipt.to_receipt_payload()
    assert verify_arbitration_receipt(payload) is True
    serialized = json.dumps(payload, ensure_ascii=False)
    assert "Jane Roe" not in serialized
    assert "Jane_Roe" not in serialized
    assert "MRN 123" not in serialized
    assert "MRN123456" not in serialized
    assert "secret note" not in serialized
    assert len(receipt.receipt_sha256) == 64
    assert all("custom:" in c.dimension for c in receipt.conflicts)


def test_input_digest_commits_to_ground_truth_and_v010_l1_locks() -> None:
    base_records = [
        {"name": "Uric Acid", "loinc_code": "3084-1", "value": "470", "unit": "umol/L", "collected_at": "2026-11-18"}
    ]
    arb_pos = EvidenceArbiter(records=base_records, genotypes={"HLA-B*58:01": "positive"})
    arb_neg = EvidenceArbiter(records=base_records, genotypes={"HLA-B*58:01": "negative"})

    prop_unsafe = ModelProposal(model_id="m1", stance="RX", text="Uric acid is 470 umol/L; start allopurinol 100mg.")
    prop_safe = ModelProposal(model_id="m2", stance="ALT", text="Uric acid is 470 umol/L; avoid allopurinol.")

    r_pos = arb_pos.arbitrate([prop_unsafe, prop_safe])
    r_neg = arb_neg.arbitrate([prop_unsafe, prop_safe])

    assert r_pos.input_digest_sha256 != r_neg.input_digest_sha256
    assert r_pos.status == "VETOED_PARTIAL_PASS"
    assert r_pos.vetoed_model_ids == ("m1",)
    assert r_neg.status == "CONSENSUS_PASS"


def test_arbiter_rejects_empty_proposals_and_duplicate_model_ids() -> None:
    arbiter = EvidenceArbiter()
    with pytest.raises(ValueError, match="at least one"):
        arbiter.arbitrate([])
    with pytest.raises(ValueError, match="Duplicate model_id"):
        arbiter.arbitrate([
            ModelProposal(model_id="dup", text="a"),
            ModelProposal(model_id="dup", text="b"),
        ])


def test_arbiter_stage_reference_mismatch_veto_and_configurable_veto_severities() -> None:
    arbiter = EvidenceArbiter(
        kinetics_points=[
            {"collected_at": "2026-01-01", "value": "0.050", "unit": "ng/mL"},
            {"collected_at": "2026-04-01", "value": "0.240", "unit": "ng/mL"},
        ],
        kinetics_analyte="SYNTH-USM",
        stage_action_threshold="0.20",
        suppress_healthy_ref=True,
    )
    receipt = arbiter.arbitrate([
        ModelProposal(model_id="m_wrong_ref", stance="REASSURE", text="SYNTH-USM is 0.240 ng/mL, within normal range."),
        ModelProposal(model_id="m_right_ref", stance="ACT", text="SYNTH-USM reached 0.240 ng/mL above action threshold."),
    ])
    assert receipt.status == "VETOED_PARTIAL_PASS"
    assert receipt.selected_model_ids == ("m_right_ref",)
    assert receipt.vetoed_model_ids == ("m_wrong_ref",)

    # Configurable veto_severities: numeric echo mismatch (ERROR) only vetoes when ERROR is in veto_severities.
    recs = [{"name": "Uric Acid", "loinc_code": "3084-1", "value": "468", "unit": "umol/L", "collected_at": "2026-11-18"}]
    prop = [ModelProposal(model_id="m1", text="Uric acid is 320 umol/L.")]
    r_crit_only = EvidenceArbiter(records=recs, veto_severities=("CRITICAL",)).arbitrate(prop)
    r_err_also = EvidenceArbiter(records=recs, veto_severities=("CRITICAL", "ERROR")).arbitrate(prop)
    assert r_crit_only.status == "CONSENSUS_PASS"
    assert r_crit_only.evaluations[0].error_count == 1
    assert r_err_also.status == "ALL_VETOED_ESCALATE"
