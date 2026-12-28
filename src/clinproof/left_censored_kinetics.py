"""Left-censored ultra-sensitive marker kinetics and log-linear doubling time.

Evaluates longitudinal series containing <LLOQ left-censored measurements without
substituting detection limits as exact concentrations into log-linear regression.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from decimal import ROUND_HALF_EVEN, Decimal
from typing import Any, Literal

from clinproof.censored_bounds import _within_lower, parse_censored_value, parse_strict_decimal
from clinproof.loinc_units import (
    LOINC_SPECS,
    convert_censored_value,
    convert_unit,
    normalize_unit,
    resolve_loinc,
)
from clinproof.types import CensoredValue, Finding, LabRecord, UnitDimensionMismatchError

KineticsStatus = Literal[
    "UNDETECTABLE_NADIR",
    "MONOTONIC_DECAY",
    "BIOCHEMICAL_VELOCITY_VALID",
    "INSUFFICIENT_UNCENSORED_POINTS",
]

_LN2 = Decimal("2").ln()
_DAYS_PER_MONTH = Decimal("30.4375")
_SLOPE_Q = Decimal("0.000001")
_DAYS_Q = Decimal("0.01")

# Two-sided 95% Student-t critical values t_{0.975, df} for df = 1..30.
_T_CRIT_95_TABLE: dict[int, float] = {
    1: 12.706205,
    2: 4.302653,
    3: 3.182446,
    4: 2.776445,
    5: 2.570582,
    6: 2.446912,
    7: 2.364624,
    8: 2.306004,
    9: 2.262157,
    10: 2.228139,
    11: 2.200985,
    12: 2.178813,
    13: 2.160369,
    14: 2.144787,
    15: 2.131450,
    16: 2.119905,
    17: 2.109816,
    18: 2.100922,
    19: 2.093024,
    20: 2.085963,
    21: 2.079614,
    22: 2.073873,
    23: 2.068658,
    24: 2.063899,
    25: 2.059539,
    26: 2.055529,
    27: 2.051831,
    28: 2.048407,
    29: 2.045230,
    30: 2.042272,
}

_DOUBLING_TIME_CLAIM_RE = re.compile(
    r"(?:\b(?:doubling\s+time|t_?d|dt|psadt)\b|倍增时间)(?:\s*\([^)]{1,16}\))?"
    r"\s*(?:is|of|=|:|≈|~|为|约为|约|approximately|approx\.?|around|about)?\s*"
    r"(\d+(?:\.\d+)?)\s*(days?|d\b|weeks?|wks?|months?|mos?|years?|yrs?|天|日|周|个月|月|年)",
    re.IGNORECASE,
)

_NORMAL_REF_CLAIM_RE = re.compile(
    r"(?:\b(?:within\s+(?:the\s+)?normal(?:\s+(?:range|limits|reference))?|normal\s+(?:level|value|result)|unremarkable)\b|"
    r"(?:处于正常(?:范围|区间)|正常范围内|结果正常|指标正常))",
    re.IGNORECASE,
)

_NEG_PREFIX_RE = re.compile(
    r"(?:\b(?:not|no|never|neither|cannot|can't|unable\s+to|invalid\s+to|do\s+not|don't)\s+"
    r"(?:(?:be|a|compute|calculate|estimate|determine|derive|report|claim|infer|establish)\s+)?$|"
    r"(?:并非|并不|并未|并无|不是|不能|无法|不可|不宜|未达到|非)(?:计算|估算|推算|得出|报告)?\s*$)",
    re.IGNORECASE,
)

_CLAUSE_SPLIT_RE = re.compile(r"[。！？!\?\n;；]+|(?<!\d)\.(?=\s|$)")


def _t_crit_95(df: int) -> Decimal:
    """Return two-sided 95% Student-t critical value using exact table (df<=30) or Cornish-Fisher expansion."""
    if df < 1:
        raise ValueError(f"Degrees of freedom must be >= 1, got {df}")
    if df in _T_CRIT_95_TABLE:
        return Decimal(str(_T_CRIT_95_TABLE[df]))
    z = 1.959963984540054
    z2 = z * z
    z3 = z2 * z
    z5 = z3 * z2
    z7 = z5 * z2
    val = (
        z
        + (z3 + z) / (4.0 * df)
        + (5.0 * z5 + 16.0 * z3 + 3.0 * z) / (96.0 * df * df)
        + (3.0 * z7 + 19.0 * z5 + 17.0 * z3 - 15.0 * z) / (384.0 * df * df * df)
    )
    return Decimal(f"{val:.6f}")


def _parse_iso_day(raw: str) -> date:
    s = raw.strip()[:10]
    if not s:
        raise ValueError("KineticsPoint requires an ISO collected_at date (YYYY-MM-DD)")
    return date.fromisoformat(s)


@dataclass(frozen=True)
class KineticsPoint:
    collected_at: str
    value: str | int | float | Decimal | CensoredValue
    unit: str = ""
    lloq: Decimal | str | int | float | None = None

    def __post_init__(self) -> None:
        _parse_iso_day(self.collected_at)
        if self.lloq is not None:
            d = parse_strict_decimal(self.lloq)
            if d is None or d <= Decimal("0"):
                raise ValueError(f"lloq must be a strictly positive finite Decimal, got {self.lloq!r}")
            object.__setattr__(self, "lloq", d)

    @classmethod
    def from_input(cls, item: KineticsPoint | LabRecord | Mapping[str, Any]) -> KineticsPoint:
        if isinstance(item, KineticsPoint):
            return item
        if isinstance(item, LabRecord):
            return cls(collected_at=item.collected_at, value=item.value, unit=item.unit)
        return cls(
            collected_at=str(item.get("collected_at") or item.get("date") or ""),
            value=item.get("value", item.get("raw_value", "")),
            unit=str(item.get("unit") or ""),
            lloq=item.get("lloq"),
        )


@dataclass(frozen=True)
class LeftCensoredKineticsResult:
    analyte: str
    unit: str
    status: KineticsStatus
    total_points: int
    uncensored_points: int
    censored_points: int
    active_segment_points: int
    span_days: int
    log_slope_per_day: Decimal | None
    log_slope_ci95_low: Decimal | None
    log_slope_ci95_high: Decimal | None
    doubling_time_days: Decimal | None
    doubling_time_ci95_low: Decimal | None
    doubling_time_ci95_high: Decimal | None
    half_life_days: Decimal | None
    latest_value: str
    nadir_threshold: Decimal | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "analyte": self.analyte,
            "unit": self.unit,
            "status": self.status,
            "total_points": self.total_points,
            "uncensored_points": self.uncensored_points,
            "censored_points": self.censored_points,
            "active_segment_points": self.active_segment_points,
            "span_days": self.span_days,
            "log_slope_per_day": str(self.log_slope_per_day) if self.log_slope_per_day is not None else None,
            "log_slope_ci95_low": str(self.log_slope_ci95_low) if self.log_slope_ci95_low is not None else None,
            "log_slope_ci95_high": str(self.log_slope_ci95_high) if self.log_slope_ci95_high is not None else None,
            "doubling_time_days": str(self.doubling_time_days) if self.doubling_time_days is not None else None,
            "doubling_time_ci95_low": (
                str(self.doubling_time_ci95_low) if self.doubling_time_ci95_low is not None else None
            ),
            "doubling_time_ci95_high": (
                str(self.doubling_time_ci95_high) if self.doubling_time_ci95_high is not None else None
            ),
            "half_life_days": str(self.half_life_days) if self.half_life_days is not None else None,
            "latest_value": self.latest_value,
            "nadir_threshold": str(self.nadir_threshold) if self.nadir_threshold is not None else None,
        }


def _fit_log_linear_ols(
    day_vals: Sequence[tuple[date, Decimal]],
) -> tuple[Decimal | None, Decimal | None, Decimal | None]:
    """Fit OLS on (t_days, ln(y)) using Decimal.ln(); returns (slope, ci95_low, ci95_high)."""
    n = len(day_vals)
    if n < 2:
        return None, None, None
    d0 = day_vals[0][0]
    xs = [Decimal((d - d0).days) for d, _ in day_vals]
    zs = [y.ln() for _, y in day_vals]
    n_d = Decimal(n)
    x_bar = sum(xs, Decimal("0")) / n_d
    z_bar = sum(zs, Decimal("0")) / n_d
    s_xx = sum((x - x_bar) * (x - x_bar) for x in xs)
    if s_xx <= Decimal("0"):
        return None, None, None
    s_xy = sum((x - x_bar) * (z - z_bar) for x, z in zip(xs, zs))
    slope = s_xy / s_xx

    if n < 3:
        return slope, None, None

    intercept = z_bar - slope * x_bar
    sse = sum((z - (intercept + slope * x)) ** 2 for x, z in zip(xs, zs))
    df = n - 2
    if sse <= Decimal("0"):
        return slope, slope, slope

    var_slope = sse / (Decimal(df) * s_xx)
    se = var_slope.sqrt()
    margin = _t_crit_95(df) * se
    return slope, slope - margin, slope + margin


def analyze_left_censored_kinetics(
    points: Sequence[KineticsPoint | LabRecord | Mapping[str, Any]],
    *,
    analyte: str = "ANALYTE",
    nadir_threshold: Decimal | str | int | float | None = None,
    min_uncensored_points: int = 2,
    min_span_days: int = 14,
) -> LeftCensoredKineticsResult:
    """Analyze a longitudinal ultra-sensitive marker series with <LLOQ left censoring.

    Left-censored observations (`<v`, `<=v`) are never substituted as exact values into
    log-linear regression. When a `<LLOQ` observation separates earlier elevated points
    from later rising uncensored points, only the post-nadir uncensored segment enters
    doubling-time regression.
    """
    if min_uncensored_points < 2:
        raise ValueError("min_uncensored_points must be >= 2")
    if min_span_days < 1:
        raise ValueError("min_span_days must be >= 1")

    nadir_d: Decimal | None = None
    if nadir_threshold is not None:
        nadir_d = parse_strict_decimal(nadir_threshold)
        if nadir_d is None or nadir_d <= Decimal("0"):
            raise ValueError(f"nadir_threshold must be a positive finite Decimal, got {nadir_threshold!r}")

    coerced = [KineticsPoint.from_input(p) for p in points]
    if not coerced:
        return LeftCensoredKineticsResult(
            analyte=analyte,
            unit="",
            status="INSUFFICIENT_UNCENSORED_POINTS",
            total_points=0,
            uncensored_points=0,
            censored_points=0,
            active_segment_points=0,
            span_days=0,
            log_slope_per_day=None,
            log_slope_ci95_low=None,
            log_slope_ci95_high=None,
            doubling_time_days=None,
            doubling_time_ci95_low=None,
            doubling_time_ci95_high=None,
            half_life_days=None,
            latest_value="",
            nadir_threshold=nadir_d,
        )

    indexed = [(idx, _parse_iso_day(pt.collected_at), pt) for idx, pt in enumerate(coerced)]
    indexed.sort(key=lambda t: (t[1], t[0]))

    loinc = resolve_loinc(analyte)
    spec = LOINC_SPECS.get(loinc) if loinc else None
    target_unit = spec.canonical_unit if spec else (indexed[-1][2].unit or indexed[0][2].unit)

    normalized: list[tuple[date, CensoredValue]] = []
    for _, day, pt in indexed:
        cv = parse_censored_value(pt.value)
        if not cv.is_quantitative or cv.value is None:
            continue
        u_pt = normalize_unit(pt.unit) if pt.unit else ""
        if spec and u_pt:
            cv = convert_censored_value(loinc or analyte, cv, pt.unit, target_unit)
        elif not spec and u_pt and normalize_unit(target_unit) and u_pt != normalize_unit(target_unit):
            raise UnitDimensionMismatchError(
                f"Incompatible units {target_unit!r} vs {pt.unit!r} for analyte {analyte!r}"
            )
        # Convert explicit per-point LLOQ into canonical target_unit before censoring comparison.
        lloq_canonical = pt.lloq
        if lloq_canonical is not None and spec and u_pt:
            lloq_canonical = convert_unit(loinc or analyte, lloq_canonical, pt.unit, target_unit)
        if cv.is_exact and lloq_canonical is not None and cv.value is not None and cv.value < lloq_canonical:
            cv = parse_censored_value(f"<{lloq_canonical}")
        normalized.append((day, cv))

    if not normalized:
        return LeftCensoredKineticsResult(
            analyte=analyte,
            unit=target_unit,
            status="INSUFFICIENT_UNCENSORED_POINTS",
            total_points=0,
            uncensored_points=0,
            censored_points=0,
            active_segment_points=0,
            span_days=0,
            log_slope_per_day=None,
            log_slope_ci95_low=None,
            log_slope_ci95_high=None,
            doubling_time_days=None,
            doubling_time_ci95_low=None,
            doubling_time_ci95_high=None,
            half_life_days=None,
            latest_value="",
            nadir_threshold=nadir_d,
        )

    left_censored_indices = [i for i, (_, cv) in enumerate(normalized) if cv.operator in ("<", "<=")]
    uncensored_all = [
        (i, d, cv.value)
        for i, (d, cv) in enumerate(normalized)
        if cv.is_exact and cv.value is not None and cv.value > Decimal("0")
    ]
    total_pts = len(normalized)
    cens_cnt = len(left_censored_indices)
    uncens_cnt = len(uncensored_all)
    latest_raw = normalized[-1][1].raw
    overall_span = (normalized[-1][0] - normalized[0][0]).days

    def _result(
        status: KineticsStatus,
        *,
        active_cnt: int = 0,
        span: int = overall_span,
        slope: Decimal | None = None,
        ci_low: Decimal | None = None,
        ci_high: Decimal | None = None,
        td: Decimal | None = None,
        td_low: Decimal | None = None,
        td_high: Decimal | None = None,
        half_life: Decimal | None = None,
    ) -> LeftCensoredKineticsResult:
        return LeftCensoredKineticsResult(
            analyte=analyte,
            unit=target_unit,
            status=status,
            total_points=total_pts,
            uncensored_points=uncens_cnt,
            censored_points=cens_cnt,
            active_segment_points=active_cnt,
            span_days=span,
            log_slope_per_day=slope.quantize(_SLOPE_Q, rounding=ROUND_HALF_EVEN) if slope is not None else None,
            log_slope_ci95_low=ci_low.quantize(_SLOPE_Q, rounding=ROUND_HALF_EVEN) if ci_low is not None else None,
            log_slope_ci95_high=ci_high.quantize(_SLOPE_Q, rounding=ROUND_HALF_EVEN) if ci_high is not None else None,
            doubling_time_days=td.quantize(_DAYS_Q, rounding=ROUND_HALF_EVEN) if td is not None else None,
            doubling_time_ci95_low=td_low.quantize(_DAYS_Q, rounding=ROUND_HALF_EVEN) if td_low is not None else None,
            doubling_time_ci95_high=(
                td_high.quantize(_DAYS_Q, rounding=ROUND_HALF_EVEN) if td_high is not None else None
            ),
            half_life_days=half_life.quantize(_DAYS_Q, rounding=ROUND_HALF_EVEN) if half_life is not None else None,
            latest_value=latest_raw,
            nadir_threshold=nadir_d,
        )

    # All observations are left-censored (<LLOQ): undetectable nadir if bounds satisfy nadir_threshold.
    if uncens_cnt == 0 and cens_cnt == total_pts:
        if nadir_d is None or all(cv.value is not None and cv.value <= nadir_d for _, cv in normalized):
            return _result("UNDETECTABLE_NADIR")
        return _result("INSUFFICIENT_UNCENSORED_POINTS")

    # Select the post-nadir uncensored segment when a left-censored point precedes trailing uncensored points.
    last_cens_idx = left_censored_indices[-1] if left_censored_indices else -1
    trailing_uncensored = [(d, val) for idx, d, val in uncensored_all if idx > last_cens_idx]

    if last_cens_idx == total_pts - 1:
        # Series ends in <LLOQ; check the contiguous uncensored segment immediately preceding the tail nadir.
        prev_cens_idx = left_censored_indices[-2] if len(left_censored_indices) >= 2 else -1
        pre_uncensored = [(d, val) for idx, d, val in uncensored_all if prev_cens_idx < idx < last_cens_idx]
        if len(pre_uncensored) >= min_uncensored_points:
            span = (pre_uncensored[-1][0] - pre_uncensored[0][0]).days
            non_increasing = all(
                pre_uncensored[k + 1][1] <= pre_uncensored[k][1] for k in range(len(pre_uncensored) - 1)
            )
            last_cens_val = normalized[last_cens_idx][1].value
            tail_consistent = last_cens_val is not None and last_cens_val <= pre_uncensored[-1][1]
            if span >= min_span_days and non_increasing and pre_uncensored[-1][1] < pre_uncensored[0][1] and tail_consistent:
                slope, ci_low, ci_high = _fit_log_linear_ols(pre_uncensored)
                if slope is not None and slope < Decimal("0"):
                    return _result(
                        "MONOTONIC_DECAY",
                        active_cnt=len(pre_uncensored),
                        span=span,
                        slope=slope,
                        ci_low=ci_low,
                        ci_high=ci_high,
                        half_life=-_LN2 / slope,
                    )
        if nadir_d is not None and all(cv.value is not None and cv.value <= nadir_d for _, cv in normalized):
            return _result("UNDETECTABLE_NADIR")
        return _result("INSUFFICIENT_UNCENSORED_POINTS")

    active = trailing_uncensored
    if nadir_d is not None and all(cv.value is not None and cv.value <= nadir_d for _, cv in normalized):
        if len(active) < 2 or active[-1][1] <= active[0][1]:
            return _result("UNDETECTABLE_NADIR")

    if len(active) < min_uncensored_points:
        return _result("INSUFFICIENT_UNCENSORED_POINTS", active_cnt=len(active))

    span = (active[-1][0] - active[0][0]).days
    if span < min_span_days:
        return _result("INSUFFICIENT_UNCENSORED_POINTS", active_cnt=len(active), span=span)

    slope, ci_low, ci_high = _fit_log_linear_ols(active)
    if slope is None:
        return _result("INSUFFICIENT_UNCENSORED_POINTS", active_cnt=len(active), span=span)

    if slope > Decimal("0") and active[-1][1] > active[0][1]:
        td = _LN2 / slope
        td_low: Decimal | None = None
        td_high: Decimal | None = None
        if ci_high is not None and ci_high > Decimal("0"):
            td_low = _LN2 / ci_high
            if ci_low is not None and ci_low > Decimal("0"):
                td_high = _LN2 / ci_low
        return _result(
            "BIOCHEMICAL_VELOCITY_VALID",
            active_cnt=len(active),
            span=span,
            slope=slope,
            ci_low=ci_low,
            ci_high=ci_high,
            td=td,
            td_low=td_low,
            td_high=td_high,
        )

    non_increasing = all(active[k + 1][1] <= active[k][1] for k in range(len(active) - 1))
    if slope < Decimal("0") and non_increasing and active[-1][1] < active[0][1]:
        return _result(
            "MONOTONIC_DECAY",
            active_cnt=len(active),
            span=span,
            slope=slope,
            ci_low=ci_low,
            ci_high=ci_high,
            half_life=-_LN2 / slope,
        )

    return _result("INSUFFICIENT_UNCENSORED_POINTS", active_cnt=len(active), span=span)


def _claim_unit_to_days(val: Decimal, unit_raw: str) -> Decimal:
    u = unit_raw.strip().lower()
    if u in ("d", "day", "days", "天", "日"):
        return val
    if u in ("wk", "wks", "week", "weeks", "周"):
        return val * Decimal("7")
    if u in ("mo", "mos", "month", "months", "月", "个月"):
        return val * _DAYS_PER_MONTH
    return val * Decimal("365.25")


def verify_left_censored_kinetics(
    text: str,
    points: Sequence[KineticsPoint | LabRecord | Mapping[str, Any]],
    *,
    analyte: str = "ANALYTE",
    nadir_threshold: Decimal | str | int | float | None = None,
    stage_action_threshold: Decimal | str | int | float | None = None,
    suppress_healthy_ref: bool = False,
    min_uncensored_points: int = 2,
    min_span_days: int = 14,
    rel_tolerance: Decimal = Decimal("0.15"),
) -> tuple[LeftCensoredKineticsResult, list[Finding]]:
    """Verify doubling-time and stage-reference claims in LLM prose against left-censored kinetics."""
    result = analyze_left_censored_kinetics(
        points,
        analyte=analyte,
        nadir_threshold=nadir_threshold,
        min_uncensored_points=min_uncensored_points,
        min_span_days=min_span_days,
    )
    if not text:
        return result, []

    findings: list[Finding] = []
    clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(text) if c.strip()]

    for clause in clauses:
        for m in _DOUBLING_TIME_CLAIM_RE.finditer(clause):
            prefix = clause[max(0, m.start() - 28) : m.start()]
            if _NEG_PREFIX_RE.search(prefix):
                continue
            claimed_val = parse_strict_decimal(m.group(1))
            if claimed_val is None:
                continue
            claimed_days = _claim_unit_to_days(claimed_val, m.group(2))
            if result.status != "BIOCHEMICAL_VELOCITY_VALID" or result.doubling_time_days is None:
                findings.append(
                    Finding(
                        operator="left_censored_kinetics",
                        code="CENSORED_DOUBLING_TIME_FABRICATED",
                        severity="CRITICAL",
                        message=(
                            f"Invalid numeric doubling time {m.group(0).strip()!r} for {analyte}: "
                            f"series status is {result.status} (uncensored={result.uncensored_points}, "
                            f"censored={result.censored_points}); <LLOQ values cannot be substituted as exact."
                        ),
                        claim=m.group(0).strip(),
                        expected=f"{result.status} (doubling_time_days=None)",
                        analyte=analyte,
                    )
                )
            else:
                # Accept claims within relative tolerance OR inside the 95% confidence interval when defined.
                in_ci = (
                    result.doubling_time_ci95_low is not None
                    and claimed_days >= result.doubling_time_ci95_low
                    and (result.doubling_time_ci95_high is None or claimed_days <= result.doubling_time_ci95_high)
                )
                rel_err = abs(claimed_days - result.doubling_time_days) / max(result.doubling_time_days, Decimal("1"))
                if not in_ci and rel_err > rel_tolerance:
                    findings.append(
                        Finding(
                            operator="left_censored_kinetics",
                            code="DOUBLING_TIME_MISMATCH",
                            severity="ERROR",
                            message=(
                                f"Doubling time claim {m.group(0).strip()!r} ({claimed_days:.1f} d) for {analyte} "
                                f"contradicts log-linear estimate {result.doubling_time_days} d."
                            ),
                            claim=m.group(0).strip(),
                            expected=f"{result.doubling_time_days} days",
                            analyte=analyte,
                        )
                    )

    if suppress_healthy_ref and stage_action_threshold is not None and result.latest_value:
        action_d = parse_strict_decimal(stage_action_threshold)
        latest_cv = parse_censored_value(result.latest_value)
        meets_action_threshold = (
            action_d is not None
            and latest_cv.is_quantitative
            and _within_lower(latest_cv.lower, latest_cv.lower_inclusive, action_d, True)
        )
        if meets_action_threshold:
            for clause in clauses:
                for m in _NORMAL_REF_CLAIM_RE.finditer(clause):
                    prefix = clause[max(0, m.start() - 24) : m.start()]
                    if _NEG_PREFIX_RE.search(prefix):
                        continue
                    findings.append(
                        Finding(
                            operator="left_censored_kinetics",
                            code="STAGE_REFERENCE_MISMATCH",
                            severity="CRITICAL",
                            message=(
                                f"Prose labels {analyte}={result.latest_value} {result.unit} as normal ({m.group(0)!r}), "
                                f"contradicting active stage action threshold {action_d}."
                            ),
                            claim=clause[:160],
                            expected=f">= stage action threshold {action_d}",
                            analyte=analyte,
                        )
                    )
                    break

    return result, findings
