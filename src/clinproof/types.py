"""Immutable data structures and exceptions for clinproof."""

from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass, field
from decimal import Decimal
from typing import Any, Literal

_LOINC_CODE_RE = re.compile(r"^\d{3,5}-\d$")

Severity = Literal["ERROR", "CRITICAL", "WARNING", "INFO"]
CensoredOperator = Literal["=", "<", "<=", ">", ">=", "QUALITATIVE"]
ReferenceFlag = Literal["NORMAL", "LOW", "HIGH", "INDETERMINATE", "ABNORMAL", "UNKNOWN"]
TrendDirection = Literal["UP", "DOWN", "STABLE", "INDETERMINATE"]
ClinicalTrajectory = Literal["IMPROVED", "WORSENED", "STABLE", "UNCHANGED_NORMAL", "INDETERMINATE"]
PgxActionLevel = Literal["CONTRAINDICATED", "AVOID", "DOSE_ADJUST", "WARNING", "INFO"]


class ClinProofError(Exception):
    pass


class UnitDimensionMismatchError(ClinProofError, ValueError):
    pass


class UnknownAnalyteError(ClinProofError, KeyError):
    pass


class TrendDirectionMismatch(ClinProofError):
    def __init__(self, message: str, findings: list[Finding] | None = None) -> None:
        super().__init__(message)
        self.findings: list[Finding] = list(findings or [])


@dataclass(frozen=True)
class CensoredValue:
    """Exact interval representation of numeric, left/right-censored, or qualitative lab results.

    For quantitative values, the interval of mathematically consistent real values is:
        (lower, upper) with closed/open endpoints indicated by lower_inclusive / upper_inclusive.
    `lower=None` represents -infinity; `upper=None` represents +infinity.
    """

    raw: str
    operator: CensoredOperator
    value: Decimal | None = None
    lower: Decimal | None = None
    lower_inclusive: bool = False
    upper: Decimal | None = None
    upper_inclusive: bool = False
    qualitative_polarity: Literal["POSITIVE", "NEGATIVE", "BORDERLINE", "UNKNOWN", ""] = ""

    @property
    def is_quantitative(self) -> bool:
        return self.operator != "QUALITATIVE" and self.value is not None

    @property
    def is_exact(self) -> bool:
        return self.operator == "=" and self.value is not None

    @property
    def is_censored(self) -> bool:
        return self.operator in ("<", "<=", ">", ">=")

    def scale(self, factor: Decimal) -> CensoredValue:
        """Multiply a quantitative interval by a strictly positive Decimal factor."""
        if factor <= Decimal("0"):
            raise ValueError("Scale factor must be strictly positive")
        if not self.is_quantitative or self.value is None:
            raise ValueError("Cannot scale qualitative CensoredValue")
        new_val = self.value * factor
        new_low = (self.lower * factor) if self.lower is not None else None
        new_up = (self.upper * factor) if self.upper is not None else None
        prefix = "" if self.operator == "=" else self.operator
        return CensoredValue(
            raw=f"{prefix}{new_val.normalize()}",
            operator=self.operator,
            value=new_val,
            lower=new_low,
            lower_inclusive=self.lower_inclusive,
            upper=new_up,
            upper_inclusive=self.upper_inclusive,
            qualitative_polarity="",
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw": self.raw,
            "operator": self.operator,
            "value": str(self.value) if self.value is not None else None,
            "lower": str(self.lower) if self.lower is not None else None,
            "lower_inclusive": self.lower_inclusive,
            "upper": str(self.upper) if self.upper is not None else None,
            "upper_inclusive": self.upper_inclusive,
            "qualitative_polarity": self.qualitative_polarity,
        }


@dataclass(frozen=True)
class LabRecord:
    name: str
    value: str | int | float | Decimal
    unit: str = ""
    loinc_code: str = ""
    ref_low: str | int | float | Decimal | None = None
    ref_high: str | int | float | Decimal | None = None
    ref_text: str = ""
    collected_at: str = ""
    reported_at: str = ""
    record_id: str = ""

    @classmethod
    def from_mapping(cls, data: dict[str, Any]) -> LabRecord:
        return cls(
            name=str(data.get("name") or data.get("canonical_name") or data.get("raw_name") or ""),
            value=data.get("value", data.get("raw_value", "")),
            unit=str(data.get("unit") or data.get("raw_unit") or data.get("norm_unit") or ""),
            loinc_code=str(data.get("loinc_code") or data.get("loinc") or ""),
            ref_low=data.get("ref_low", data.get("raw_ref_low")),
            ref_high=data.get("ref_high", data.get("raw_ref_high")),
            ref_text=str(data.get("ref_text") or data.get("raw_ref_text") or ""),
            collected_at=str(data.get("collected_at") or data.get("date") or ""),
            reported_at=str(data.get("reported_at") or ""),
            record_id=str(data.get("record_id") or data.get("id") or ""),
        )


@dataclass(frozen=True)
class GenotypeEntry:
    gene: str
    diplotype: str = ""
    phenotype: str = ""
    status: str = ""

    @classmethod
    def from_mapping(cls, data: dict[str, Any]) -> GenotypeEntry:
        return cls(
            gene=str(data.get("gene") or ""),
            diplotype=str(data.get("diplotype") or data.get("genotype") or data.get("allele") or ""),
            phenotype=str(data.get("phenotype") or ""),
            status=str(data.get("status") or ""),
        )


@dataclass(frozen=True)
class TrendAnalysis:
    analyte_key: str
    loinc_code: str
    display_name: str
    unit: str
    point_count: int
    prev_value: str
    curr_value: str
    prev_date: str
    curr_date: str
    delta: Decimal | None
    relative_change_pct: Decimal | None
    slope_per_day: Decimal | None
    slope_per_step: Decimal | None
    strict_direction: TrendDirection
    direction: TrendDirection
    clinical_trajectory: ClinicalTrajectory
    first_value: str = ""
    first_date: str = ""
    overall_delta: Decimal | None = None
    overall_relative_change_pct: Decimal | None = None
    overall_direction: TrendDirection = "STABLE"
    recent_direction: TrendDirection = "STABLE"
    points: tuple[tuple[str, str], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "analyte_key": self.analyte_key,
            "loinc_code": self.loinc_code,
            "display_name": self.display_name,
            "unit": self.unit,
            "point_count": self.point_count,
            "first_value": self.first_value,
            "first_date": self.first_date,
            "prev_value": self.prev_value,
            "curr_value": self.curr_value,
            "prev_date": self.prev_date,
            "curr_date": self.curr_date,
            "delta": str(self.delta) if self.delta is not None else None,
            "relative_change_pct": str(self.relative_change_pct) if self.relative_change_pct is not None else None,
            "overall_delta": str(self.overall_delta) if self.overall_delta is not None else None,
            "overall_relative_change_pct": (
                str(self.overall_relative_change_pct) if self.overall_relative_change_pct is not None else None
            ),
            "slope_per_day": str(self.slope_per_day) if self.slope_per_day is not None else None,
            "slope_per_step": str(self.slope_per_step) if self.slope_per_step is not None else None,
            "strict_direction": self.strict_direction,
            "recent_direction": self.recent_direction,
            "overall_direction": self.overall_direction,
            "direction": self.direction,
            "clinical_trajectory": self.clinical_trajectory,
        }


@dataclass(frozen=True)
class PgxAlert:
    rule_id: str
    cpic_level: str
    gene: str
    phenotype: str
    drug_generic: str
    drug_input: str
    action: PgxActionLevel
    risk_summary: str
    recommendation: str
    guideline_ref: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Finding:
    operator: str
    code: str
    severity: Severity
    message: str
    claim: str = ""
    expected: str = ""
    analyte: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "operator": self.operator,
            "code": self.code,
            "severity": self.severity,
            "message": self.message,
            "claim": self.claim,
            "expected": self.expected,
            "analyte": self.analyte,
            "metadata": self.metadata,
        }


@dataclass(frozen=True)
class VerificationReport:
    ok: bool
    findings: tuple[Finding, ...] = ()
    trends: dict[str, TrendAnalysis] = field(default_factory=dict)
    pgx_alerts: tuple[PgxAlert, ...] = ()

    @property
    def error_count(self) -> int:
        return sum(1 for f in self.findings if f.severity in ("ERROR", "CRITICAL"))

    @property
    def critical_count(self) -> int:
        return sum(1 for f in self.findings if f.severity == "CRITICAL")

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "error_count": self.error_count,
            "critical_count": self.critical_count,
            "findings": [f.to_dict() for f in self.findings],
            "trends": {k: v.to_dict() for k, v in self.trends.items()},
            "pgx_alerts": [a.to_dict() for a in self.pgx_alerts],
        }

    def to_receipt_body(self) -> dict[str, Any]:
        """Return a redacted summary payload (`clinical.guard.v1` body schema).

        Omits raw prose and restricts trend keys to canonical LOINC codes; non-LOINC
        labels are replaced with `custom:<sha256[:12]>` to avoid echoing free text.
        """
        safe_trends: dict[str, str] = {}
        for k, v in sorted(self.trends.items()):
            if _LOINC_CODE_RE.match(v.loinc_code):
                safe_key = v.loinc_code
            elif _LOINC_CODE_RE.match(k):
                safe_key = k
            else:
                digest = hashlib.sha256(k.encode("utf-8")).hexdigest()[:12]
                safe_key = f"custom:{digest}"
            safe_trends[safe_key] = v.direction
        return {
            "ok": self.ok,
            "error_count": self.error_count,
            "critical_count": self.critical_count,
            "finding_codes": [f.code for f in self.findings],
            "pgx_rule_ids": [a.rule_id for a in self.pgx_alerts],
            "trend_directions": safe_trends,
        }

    def to_receipt_payload(self, *, profile: str = "clinical.guard.v1") -> dict[str, Any]:
        """Return the `{profile, body}` audit envelope."""
        return {
            "profile": profile,
            "body": self.to_receipt_body(),
        }
