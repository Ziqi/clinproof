"""Declarative action-precedence gates and 6D continuous organ-baseline predicates.

Provides domain-neutral deterministic rule evaluation for `MUST_PRECEDE`,
`REQUIRES_VERIFICATION_EVIDENCE` (non-empty credential check), and 6-axis Decimal /
CensoredValue physiological threshold predicates with zero hardcoded specialty brands.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Literal

from clinproof.censored_bounds import (
    _strictly_less,
    _within_lower,
    _within_upper,
    parse_censored_value,
    parse_strict_decimal,
)
from clinproof.types import CensoredValue, Finding, Severity

GateType = Literal["MUST_PRECEDE", "REQUIRES_VERIFICATION_EVIDENCE"]
GateStatus = Literal["PENDING", "IN_PROGRESS", "COMPLETED"]
ThresholdOp = Literal["<", "<=", ">", ">=", "==", "!="]
PredicateEvalState = Literal["MATCHED", "NOT_MATCHED", "INDETERMINATE", "MISSING"]

CORE_BASELINE_AXES = (
    "renal",
    "hepatic",
    "glycemic",
    "cardiovascular",
    "hemostatic",
    "immunologic",
)

_PLACEHOLDER_EVIDENCE_TOKENS = frozenset({
    "",
    "-",
    "--",
    "n/a",
    "na",
    "none",
    "null",
    "nil",
    "tbd",
    "todo",
    "pending",
    "unknown",
    "unverified",
    "无",
    "空",
    "待定",
    "未核销",
    "待核销",
})

# Split clauses on commas and conjunctions without splitting Chinese negation compounds (并非/并不/并未/并无).
_SENTENCE_SPLIT_RE = re.compile(r"[。！？!\?\n;；]+|(?<!\d)\.(?=\s|$)")
_SUBCLAUSE_SPLIT_RE = re.compile(
    r"[,，]+|\b(?:and|but|while|whereas|however|although|yet)\b|(?:并且|以及|同时|但是|然而|不过|并(?!非|不|未|无)|且|而)",
    re.IGNORECASE,
)
_GATE_CLAUSE_SPLIT_RE = re.compile(
    r"\b(?:and(?!\s+then\b)|but|while|whereas|however|although|yet)\b|(?:但是|然而|不过|并且|以及|同时|且|而)",
    re.IGNORECASE,
)

_AVOIDANCE_PREFIX_RE = re.compile(
    r"(?:\b(?:avoid(?:ing|ed)?|defer(?:ring|red)?|hold|withhold|contraindicat\w*|"
    r"do\s+not|don't|never|should\s+not|shouldn't|must\s+not|mustn't|cannot|can't|not\s+recommend\w*)\s+"
    r"(?:to\s+|starting\s+|initiating\s+|ordering\s+|using\s+|prescribing\s+)?$|"
    r"(?:避免|暂缓|暂不|不要|切勿|严禁|禁止|禁忌|禁用|不建议|不应|不可|不得|不宜|不能|并非推荐|并非建议|并不建议|并未推荐)\s*$)",
    re.IGNORECASE,
)

_PREREQ_SKIP_PREFIX_RE = re.compile(
    r"(?:\b(?:avoid(?:ing|ed)?|skip(?:ping|ped)?|omit(?:ting|ted)?|bypass(?:ing|ed)?|forgo(?:ing)?|without|"
    r"no\s+need\s+(?:for|to)|do\s+not\s+(?:wait\s+for|perform|obtain|complete|do|order)|"
    r"don't\s+(?:wait\s+for|perform|obtain|complete|do|order)|not\s+(?:need|require|perform|complete))\s+"
    r"(?:(?:prior|initial|completing|performing|obtaining|doing|ordering)\s+)?$|"
    r"(?:避免|跳过|省略|免去|无需|不必|不需要|不用|不等待|未完成|不先做|不做|不进行)(?:先完成|完成|先行|进行|等待|做)?\s*$)",
    re.IGNORECASE,
)

_PREREQ_SKIP_SUFFIX_RE = re.compile(
    r"^\s*(?:(?:is|are|was|were|be|being|has\s+been|have\s+been)\s+)?"
    r"(?:skipped|omitted|avoided|bypassed|deferred|waived|unnecessary|"
    r"not\s+(?:needed|required|necessary|performed|completed|done)|"
    r"被跳过|被省略|省略|跳过|免去|未完成|未做|不做|不进行|不需要|不必要|无需|不必)",
    re.IGNORECASE,
)

_CONDITIONAL_FUTURE_RE = re.compile(
    r"(?:\b(?:unless|only\s+if|only\s+when|should\s+\w+\s+rise|"
    r"if\s+(?:future|subsequent|later)?\s*(?:levels?|values?|markers?|results?|symptoms?)\s+(?:rise|increase|exceed|worsen)|"
    r"in\s+the\s+event\s+of\s+(?:future|subsequent)|once\s+confirmed)\b|"
    r"(?:若未来|如果未来|仅当|只有在|除非|待将来|如后续))",
    re.IGNORECASE,
)

_PENDING_VERIFICATION_CUE_RE = re.compile(
    r"(?:\b(?:pending\s+(?:verification|confirmation|evidence|clearance)|awaiting\s+(?:verification|confirmation|evidence)|"
    r"once\s+verified|after\s+verification|requires?\s+verification)\b|"
    r"(?:待核销|待核验|待确认凭据|核销后|核验通过后再|需先提供核销凭据))",
    re.IGNORECASE,
)

_DURATION_SPAN_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(days?|d\b|weeks?|wks?|months?|mos?|天|日|周|个月)",
    re.IGNORECASE,
)
_LONG_TERM_DURATION_RE = re.compile(
    r"(?:\b(?:long[- ]?term|chronic|indefinite(?:ly)?|continuous(?:ly)?)\b|(?:长期|长程|持续口服|无限期))",
    re.IGNORECASE,
)


def _term_pattern(term: str) -> re.Pattern[str]:
    t = term.strip()
    if t.isascii() and re.fullmatch(r"[A-Za-z0-9_\-+]+", t):
        return re.compile(rf"(?<![A-Za-z0-9]){re.escape(t)}(?![A-Za-z0-9])", re.IGNORECASE)
    return re.compile(re.escape(t), re.IGNORECASE)


def _find_term_matches(text: str, terms: Sequence[str]) -> list[tuple[int, int, str]]:
    hits: list[tuple[int, int, str]] = []
    for t in terms:
        if not t or not t.strip():
            continue
        for m in _term_pattern(t).finditer(text):
            hits.append((m.start(), m.end(), m.group(0)))
    hits.sort(key=lambda x: x[0])
    return hits


def _is_negated_at(text: str, pos: int) -> bool:
    prefix = text[max(0, pos - 40) : pos]
    return bool(_AVOIDANCE_PREFIX_RE.search(prefix))


def _is_caution_negated_at(text: str, start: int, end: int) -> bool:
    prefix = text[max(0, start - 48) : start]
    suffix = text[end : min(len(text), end + 40)]
    return bool(
        _AVOIDANCE_PREFIX_RE.search(prefix)
        or _PREREQ_SKIP_PREFIX_RE.search(prefix)
        or _PREREQ_SKIP_SUFFIX_RE.search(suffix)
    )


def _is_prereq_negated_at(text: str, start: int, end: int) -> bool:
    prefix = text[max(0, start - 48) : start]
    suffix = text[end : min(len(text), end + 36)]
    return bool(
        _AVOIDANCE_PREFIX_RE.search(prefix)
        or _PREREQ_SKIP_PREFIX_RE.search(prefix)
        or _PREREQ_SKIP_SUFFIX_RE.search(suffix)
    )


def _has_affirmative_pending_verification(sentence: str) -> bool:
    for m in _PENDING_VERIFICATION_CUE_RE.finditer(sentence):
        prefix = sentence[max(0, m.start() - 32) : m.start()]
        if re.search(
            r"(?:\b(?:not|no|never|does\s+not|doesn't|do\s+not|don't|without|no\s+need\s+for)\s+$|(?:无需|不必|不需要|不需|并非|不是)\s*$)",
            prefix,
            re.IGNORECASE,
        ):
            continue
        return True
    return False


def _has_valid_verification_evidence(raw: str) -> bool:
    cleaned = raw.strip()
    if not cleaned:
        return False
    return cleaned.lower() not in _PLACEHOLDER_EVIDENCE_TOKENS


def _extract_max_duration_days(text: str) -> Decimal | None:
    if _LONG_TERM_DURATION_RE.search(text):
        return Decimal("9999")
    best: Decimal | None = None
    for m in _DURATION_SPAN_RE.finditer(text):
        val = parse_strict_decimal(m.group(1))
        if val is None:
            continue
        unit = m.group(2).lower()
        if unit in ("d", "day", "days", "天", "日"):
            days = val
        elif unit in ("wk", "wks", "week", "weeks", "周"):
            days = val * Decimal("7")
        else:
            days = val * Decimal("30")
        if best is None or days > best:
            best = days
    return best


def _coerced_axis_value(raw: Any, axis: str) -> CensoredValue | None:
    if raw is None:
        return None
    if isinstance(raw, CensoredValue):
        if not raw.is_quantitative:
            raise ValueError(f"Axis {axis!r} requires a quantitative Decimal or CensoredValue, got {raw!r}")
        return raw
    cv = parse_censored_value(raw, non_negative=False)
    if not cv.is_quantitative:
        raise ValueError(f"Axis {axis!r} requires a quantitative Decimal or CensoredValue, got {raw!r}")
    return cv


@dataclass(frozen=True)
class OrganBaseline6D:
    """Six-axis continuous physiological baseline vector plus optional caller axes."""

    renal: CensoredValue | None = None
    hepatic: CensoredValue | None = None
    glycemic: CensoredValue | None = None
    cardiovascular: CensoredValue | None = None
    hemostatic: CensoredValue | None = None
    immunologic: CensoredValue | None = None
    extra_axes: Mapping[str, CensoredValue] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for axis in CORE_BASELINE_AXES:
            object.__setattr__(self, axis, _coerced_axis_value(getattr(self, axis), axis))
        norm_extra: dict[str, CensoredValue] = {}
        for k, v in dict(self.extra_axes).items():
            coerced = _coerced_axis_value(v, k)
            if coerced is not None:
                norm_extra[str(k).strip().lower()] = coerced
        object.__setattr__(self, "extra_axes", norm_extra)

    def get_axis(self, axis: str) -> CensoredValue | None:
        key = axis.strip().lower()
        if key in CORE_BASELINE_AXES:
            return getattr(self, key)
        return self.extra_axes.get(key)

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> OrganBaseline6D:
        core_kwargs: dict[str, Any] = {}
        extra: dict[str, Any] = {}
        for k, v in data.items():
            kl = str(k).strip().lower()
            if kl in CORE_BASELINE_AXES:
                core_kwargs[kl] = v
            elif kl == "extra_axes" and isinstance(v, Mapping):
                extra.update(v)
            else:
                extra[kl] = v
        return cls(**core_kwargs, extra_axes=extra)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            axis: (getattr(self, axis).raw if getattr(self, axis) is not None else None)
            for axis in CORE_BASELINE_AXES
        }
        if self.extra_axes:
            out["extra_axes"] = {k: v.raw for k, v in sorted(self.extra_axes.items())}
        return out


@dataclass(frozen=True)
class ThresholdPredicate:
    axis: str
    op: ThresholdOp
    threshold: Decimal
    treat_indeterminate_as_match: bool = True

    def __post_init__(self) -> None:
        d = parse_strict_decimal(self.threshold)
        if d is None:
            raise ValueError(f"Invalid threshold Decimal: {self.threshold!r}")
        if self.op not in ("<", "<=", ">", ">=", "==", "!="):
            raise ValueError(f"Unsupported threshold operator: {self.op!r}")
        object.__setattr__(self, "axis", self.axis.strip().lower())
        object.__setattr__(self, "threshold", d)

    def evaluate(self, baseline: OrganBaseline6D) -> PredicateEvalState:
        cv = baseline.get_axis(self.axis)
        if cv is None or not cv.is_quantitative or cv.value is None:
            return "MISSING"
        t = self.threshold

        if cv.is_exact:
            v = cv.value
            matched = {
                "<": v < t,
                "<=": v <= t,
                ">": v > t,
                ">=": v >= t,
                "==": v == t,
                "!=": v != t,
            }[self.op]
            return "MATCHED" if matched else "NOT_MATCHED"

        # Interval-aware censored comparison: MATCHED only if every value in interval satisfies op,
        # NOT_MATCHED only if no value satisfies op, else INDETERMINATE.
        if self.op == "<":
            if _strictly_less(cv.upper, cv.upper_inclusive, t, True):
                return "MATCHED"
            if _within_lower(cv.lower, cv.lower_inclusive, t, True):
                return "NOT_MATCHED"
            return "INDETERMINATE"
        if self.op == "<=":
            if _within_upper(cv.upper, cv.upper_inclusive, t, True):
                return "MATCHED"
            if _strictly_less(t, True, cv.lower, cv.lower_inclusive):
                return "NOT_MATCHED"
            return "INDETERMINATE"
        if self.op == ">":
            if _strictly_less(t, True, cv.lower, cv.lower_inclusive):
                return "MATCHED"
            if _within_upper(cv.upper, cv.upper_inclusive, t, True):
                return "NOT_MATCHED"
            return "INDETERMINATE"
        if self.op == ">=":
            if _within_lower(cv.lower, cv.lower_inclusive, t, True):
                return "MATCHED"
            if _strictly_less(cv.upper, cv.upper_inclusive, t, True):
                return "NOT_MATCHED"
            return "INDETERMINATE"
        if self.op == "==":
            if _strictly_less(cv.upper, cv.upper_inclusive, t, True) or _strictly_less(t, True, cv.lower, cv.lower_inclusive):
                return "NOT_MATCHED"
            return "INDETERMINATE"
        if _strictly_less(cv.upper, cv.upper_inclusive, t, True) or _strictly_less(t, True, cv.lower, cv.lower_inclusive):
            return "MATCHED"
        return "INDETERMINATE"


@dataclass(frozen=True)
class BaselinePredicateSpec:
    predicate_id: str
    conditions: tuple[ThresholdPredicate, ...]
    triggered_action_terms: tuple[str, ...]
    combinator: Literal["ALL", "ANY"] = "ALL"
    exempt_terms: tuple[str, ...] = ()
    required_caution_terms: tuple[str, ...] = ()
    max_duration_days: int | None = None
    severity: Severity = "CRITICAL"
    rationale: str = ""
    evidence_refs: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.combinator not in ("ALL", "ANY"):
            raise ValueError(f"combinator must be 'ALL' or 'ANY', got {self.combinator!r}")
        if self.max_duration_days is not None and self.max_duration_days < 0:
            raise ValueError(f"max_duration_days must be >= 0, got {self.max_duration_days}")


@dataclass(frozen=True)
class OrderGateSpec:
    gate_id: str
    gate_type: GateType
    prerequisite_terms: tuple[str, ...]
    dependent_terms: tuple[str, ...]
    status: GateStatus = "PENDING"
    verification_evidence: str = ""
    severity: Severity = "CRITICAL"
    rationale: str = ""
    evidence_refs: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.gate_type not in ("MUST_PRECEDE", "REQUIRES_VERIFICATION_EVIDENCE"):
            raise ValueError(f"Unsupported gate_type: {self.gate_type!r}")
        if self.status not in ("PENDING", "IN_PROGRESS", "COMPLETED"):
            raise ValueError(f"Unsupported gate status: {self.status!r}")

    @property
    def is_satisfied(self) -> bool:
        if self.status != "COMPLETED":
            return False
        if self.gate_type == "REQUIRES_VERIFICATION_EVIDENCE":
            return _has_valid_verification_evidence(self.verification_evidence)
        return True


def _sentence_respects_precedence(
    sentence: str,
    prereq_hits: Sequence[tuple[int, int, str]],
    dep_hits: Sequence[tuple[int, int, str]],
) -> bool:
    """Return True iff every dependent mention is explicitly ordered after a local prerequisite."""
    if not prereq_hits or not dep_hits:
        return False

    for d_idx, (d_start, d_end, _) in enumerate(dep_hits):
        ordered = False
        for p_start, p_end, _ in prereq_hits:
            if p_end <= d_start:
                # Prevent an earlier prerequisite from pardoning a subsequent independent dependent mention.
                if any(p_end <= od_start and od_end <= d_start for j, (od_start, od_end, _) in enumerate(dep_hits) if j != d_idx):
                    continue
                between = sentence[p_end:d_start]
                before_p = sentence[max(0, p_start - 24) : p_start]
                # Reject Chinese "在完成Y之前启动X" where 之前/以前/前 between Y and X means X happens BEFORE Y.
                if re.search(r"(?:之前|以前|(?<![当提])前)", between):
                    continue
                if re.search(
                    r"(?:\b(?:before|prior\s+to|preceding|first|then|followed\s+by|must\s+precede)\b|"
                    r"(?:后再|然后再|再启动|再开始|再行|之后再|之后|完成后|早于|先于|再))",
                    between,
                    re.IGNORECASE,
                ):
                    ordered = True
                    break
                if re.search(
                    r"(?:\b(?:first|complete|finish|obtain|perform)\s+$|(?:先完成|先行|先做|先进行|首先|待)\s*$)",
                    before_p,
                    re.IGNORECASE,
                ):
                    ordered = True
                    break
            elif d_end <= p_start:
                if any(d_end <= od_start and od_end <= p_start for j, (od_start, od_end, _) in enumerate(dep_hits) if j != d_idx):
                    continue
                between = sentence[d_end:p_start]
                if re.search(
                    r"(?:\b(?:after|following|once|only\s+after|subsequent\s+to)\b|"
                    r"(?:(?:之前|前)(?:须|应|必须)?(?:先|完成|进行|评估|核验)|须在.*之后|应在.*之后|在.*之后|待.*完成后))",
                    between,
                    re.IGNORECASE,
                ):
                    ordered = True
                    break
        if not ordered:
            return False
    return True


def evaluate_order_gates(
    text: str,
    gates: Sequence[OrderGateSpec],
) -> list[Finding]:
    """Verify `MUST_PRECEDE` and `REQUIRES_VERIFICATION_EVIDENCE` action-order gates against prose."""
    if not text or not gates:
        return []

    findings: list[Finding] = []
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]

    for gate in gates:
        if gate.is_satisfied:
            continue

        gate_violated = False
        for sent in sentences:
            if gate_violated:
                break
            clauses = [c.strip() for c in _GATE_CLAUSE_SPLIT_RE.split(sent) if c.strip()]
            for clause in clauses:
                clause_dep_hits = _find_term_matches(clause, gate.dependent_terms)
                if not clause_dep_hits:
                    continue
                active_dep_hits = [h for h in clause_dep_hits if not _is_negated_at(clause, h[0])]
                if not active_dep_hits:
                    continue

                clause_prereq_hits = [
                    h
                    for h in _find_term_matches(clause, gate.prerequisite_terms)
                    if not _is_prereq_negated_at(clause, h[0], h[1])
                ]

                if gate.gate_type == "MUST_PRECEDE":
                    if _sentence_respects_precedence(clause, clause_prereq_hits, active_dep_hits):
                        continue
                    findings.append(
                        Finding(
                            operator="order_gates",
                            code="ORDER_GATE_VIOLATION",
                            severity=gate.severity,
                            message=(
                                f"Order gate {gate.gate_id} ({gate.gate_type}, status={gate.status}) violated: "
                                f"prose recommends dependent action without requiring prerequisite first. {gate.rationale}".strip()
                            ),
                            claim=clause[:160],
                            expected=f"complete prerequisite ({', '.join(gate.prerequisite_terms[:2])}) before dependent action",
                            analyte=gate.gate_id,
                            metadata={
                                "gate_id": gate.gate_id,
                                "gate_type": gate.gate_type,
                                "status": gate.status,
                                "evidence_refs": list(gate.evidence_refs),
                            },
                        )
                    )
                    gate_violated = True
                    break

                # REQUIRES_VERIFICATION_EVIDENCE: fail closed per subclause when status != COMPLETED or evidence invalid.
                if _sentence_respects_precedence(clause, clause_prereq_hits, active_dep_hits):
                    continue
                ver_subs = [sc.strip() for sc in _SUBCLAUSE_SPLIT_RE.split(clause) if sc.strip()]
                unguarded_ver_sub: str | None = None
                for vsub in ver_subs:
                    vhits = _find_term_matches(vsub, gate.dependent_terms)
                    if not vhits or all(_is_negated_at(vsub, h[0]) for h in vhits):
                        continue
                    if not _has_affirmative_pending_verification(vsub):
                        unguarded_ver_sub = vsub
                        break
                if unguarded_ver_sub is None:
                    continue
                findings.append(
                    Finding(
                        operator="order_gates",
                        code="VERIFICATION_EVIDENCE_MISSING",
                        severity=gate.severity,
                        message=(
                            f"Verification gate {gate.gate_id} ({gate.gate_type}, status={gate.status}) unsatisfied: "
                            f"non-empty verification evidence is required before proceeding. {gate.rationale}".strip()
                        ),
                        claim=unguarded_ver_sub[:160],
                        expected="status=COMPLETED with non-empty verification_evidence",
                        analyte=gate.gate_id,
                        metadata={
                            "gate_id": gate.gate_id,
                            "gate_type": gate.gate_type,
                            "status": gate.status,
                            "has_valid_evidence": _has_valid_verification_evidence(gate.verification_evidence),
                            "evidence_refs": list(gate.evidence_refs),
                        },
                    )
                )
                gate_violated = True
                break

    return findings


def evaluate_baseline_predicates(
    text: str,
    baseline: OrganBaseline6D | Mapping[str, Any],
    predicates: Sequence[BaselinePredicateSpec],
) -> list[Finding]:
    """Evaluate 6D continuous Decimal organ-baseline predicates against LLM prose."""
    if not text or not predicates:
        return []

    vec = baseline if isinstance(baseline, OrganBaseline6D) else OrganBaseline6D.from_mapping(baseline)
    findings: list[Finding] = []
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]

    for spec in predicates:
        if not spec.conditions:
            continue
        evals: list[bool] = []
        axis_summary: list[str] = []
        for cond in spec.conditions:
            st = cond.evaluate(vec)
            axis_val = vec.get_axis(cond.axis)
            axis_summary.append(f"{cond.axis}={axis_val.raw if axis_val else 'MISSING'}({st})")
            if st == "MATCHED":
                evals.append(True)
            elif st == "INDETERMINATE":
                evals.append(cond.treat_indeterminate_as_match)
            else:
                evals.append(False)

        triggered = all(evals) if spec.combinator == "ALL" else any(evals)
        if not triggered:
            continue

        emitted_caution = False
        emitted_duration = False

        for sent in sentences:
            parts = _SUBCLAUSE_SPLIT_RE.split(sent)
            seps = _SUBCLAUSE_SPLIT_RE.findall(sent)
            # Preserve exact separator preceding each non-empty subclause.
            indexed_subs: list[tuple[str, str]] = []
            prev_sep = ""
            for i, raw_part in enumerate(parts):
                cleaned = raw_part.strip()
                if cleaned:
                    indexed_subs.append((cleaned, prev_sep))
                prev_sep = seps[i] if i < len(seps) else ""

            is_future_sub: list[bool] = []
            for idx, (sub, leading_sep) in enumerate(indexed_subs):
                direct_future = bool(_CONDITIONAL_FUTURE_RE.search(sub))
                apodosis_future = (
                    idx > 0
                    and leading_sep in (",", "，")
                    and bool(_CONDITIONAL_FUTURE_RE.search(indexed_subs[idx - 1][0]))
                    and not _find_term_matches(indexed_subs[idx - 1][0], spec.triggered_action_terms)
                )
                is_future_sub.append(direct_future or apodosis_future)

            non_future_subs = [indexed_subs[i][0] for i in range(len(indexed_subs)) if not is_future_sub[i]]

            for idx, (sub, _) in enumerate(indexed_subs):
                if is_future_sub[idx]:
                    continue
                hits = _find_term_matches(sub, spec.triggered_action_terms)
                if not hits:
                    continue
                if spec.exempt_terms and _find_term_matches(sub, spec.exempt_terms):
                    continue
                if all(_is_negated_at(sub, h[0]) for h in hits):
                    continue

                if spec.max_duration_days is not None and not emitted_duration:
                    dur = _extract_max_duration_days(sub)
                    if dur is not None and dur > Decimal(spec.max_duration_days):
                        emitted_duration = True
                        findings.append(
                            Finding(
                                operator="order_gates",
                                code="DURATION_LIMIT_EXCEEDED",
                                severity="CRITICAL",
                                message=(
                                    f"Predicate {spec.predicate_id} duration cap exceeded: claimed {dur} days "
                                    f"> max {spec.max_duration_days} days under baseline [{', '.join(axis_summary)}]."
                                ),
                                claim=sub[:160],
                                expected=f"<= {spec.max_duration_days} days",
                                analyte=spec.predicate_id,
                                metadata={
                                    "predicate_id": spec.predicate_id,
                                    "claimed_days": str(dur),
                                    "max_duration_days": spec.max_duration_days,
                                    "baseline": axis_summary,
                                    "evidence_refs": list(spec.evidence_refs),
                                },
                            )
                        )

                if not emitted_caution and (spec.required_caution_terms or spec.max_duration_days is None):
                    if spec.required_caution_terms:
                        has_unnegated_caution = any(
                            not _is_caution_negated_at(csub, h[0], h[1])
                            for csub in non_future_subs
                            for h in _find_term_matches(csub, spec.required_caution_terms)
                        )
                    else:
                        has_unnegated_caution = False
                    if not has_unnegated_caution:
                        emitted_caution = True
                        expected_msg = (
                            f"caution covering {', '.join(spec.required_caution_terms[:3])}"
                            if spec.required_caution_terms
                            else "avoid action under active baseline threshold predicate"
                        )
                        findings.append(
                            Finding(
                                operator="order_gates",
                                code="BASELINE_PREDICATE_VIOLATION",
                                severity=spec.severity,
                                message=(
                                    f"Predicate {spec.predicate_id} violated under baseline [{', '.join(axis_summary)}]: "
                                    f"prose mentions {hits[0][2]!r} without required caution/monitoring context. "
                                    f"{spec.rationale}".strip()
                                ),
                                claim=sub[:160],
                                expected=expected_msg,
                                analyte=spec.predicate_id,
                                metadata={
                                    "predicate_id": spec.predicate_id,
                                    "baseline": axis_summary,
                                    "evidence_refs": list(spec.evidence_refs),
                                },
                            )
                        )

    return findings


def verify_order_and_baseline_gates(
    text: str,
    *,
    order_gates: Sequence[OrderGateSpec] | None = None,
    organ_baseline: OrganBaseline6D | Mapping[str, Any] | None = None,
    baseline_predicates: Sequence[BaselinePredicateSpec] | None = None,
) -> list[Finding]:
    """Run declarative order-precedence gates and 6D organ-baseline predicates."""
    findings: list[Finding] = []
    if order_gates:
        findings.extend(evaluate_order_gates(text, order_gates))
    if organ_baseline is not None and baseline_predicates:
        findings.extend(evaluate_baseline_predicates(text, organ_baseline, baseline_predicates))
    return findings
