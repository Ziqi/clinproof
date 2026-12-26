"""Longitudinal lab trend computation and prose direction verification.

Computes Decimal deltas, relative change percentages, OLS slopes, and clinical
trajectories across timepoints (with LOINC unit normalization and censored
interval ordering), flagging directional contradictions in LLM prose.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from datetime import date
from decimal import ROUND_HALF_EVEN, Decimal
from typing import Any, Literal

from clinproof.censored_bounds import (
    compare_censored,
    parse_censored_value,
    parse_reference_interval,
)
from clinproof.loinc_units import (
    ALIAS_TO_LOINC,
    LOINC_SPECS,
    convert_censored_value,
    convert_unit,
    normalize_unit,
    resolve_loinc,
)
from clinproof.types import (
    CensoredValue,
    ClinicalTrajectory,
    Finding,
    LabRecord,
    TrendAnalysis,
    TrendDirection,
    TrendDirectionMismatch,
    UnitDimensionMismatchError,
    UnknownAnalyteError,
)

_UP_RE = re.compile(
    r"\b(?:increased|increasing|rose|risen|rising|higher|elevated\s+from|went\s+up|climbed|climbing|upward|uptrend|grew|surged|spiked)\b|"
    r"(?:升高|上升|上涨|增高|上扬|走高|偏高较前|较前升高|有所升高|明显升高|明显上升|持续升高|持续上升|抬升)",
    re.IGNORECASE,
)
_DOWN_RE = re.compile(
    r"\b(?:decreased|decreasing|dropped|dropping|fallen|fell|lower|declined|declining|went\s+down|reduced(?:\s+from)?|downward|downtrend|subsided)\b|"
    r"(?:下降|降低|回落|走低|减少|较前下降|较前降低|有所下降|有所回落|明显下降|持续下降|下滑)",
    re.IGNORECASE,
)
_STABLE_RE = re.compile(
    r"\b(?:stable|unchanged|remained\s+(?:the\s+same|steady|flat|constant)|held\s+steady|no\s+(?:significant\s+)?change|flat)\b|"
    r"(?:稳定|持平|基本不变|无明显变化|维持不变|保持稳定|保持不变|未见明显波动)",
    re.IGNORECASE,
)
_IMPROVED_RE = re.compile(
    r"\b(?:improved|improving|better|normalized|normalised|ameliorated|favorable\s+trend|moving\s+in\s+the\s+right\s+direction)\b|"
    r"(?:好转|改善|向好|恢复正常|趋于正常|明显好转|有所好转|有所改善|控制良好)",
    re.IGNORECASE,
)
_WORSENED_RE = re.compile(
    r"\b(?:worsened|worsening|deteriorated|deteriorating|worse|aggravated|unfavorable\s+trend|progressed)\b|"
    r"(?:恶化|加重|变差|变糟|进一步恶化|明显恶化|有所加重|控制欠佳)",
    re.IGNORECASE,
)

# Negation lookbehind so "did not decrease" / "并未下降" is not misread as claiming decrease
_NEG_PREFIX_RE = re.compile(
    r"(?:并未|并没有|没有|未见|未出现|并非|不是|不再|没有明显|并未明显)\s*$|"
    r"\b(?:not|never|no\s+longer|did\s+not|didn't|has\s+not|hasn't|have\s+not|haven't|failed\s+to)\s+(?:significantly\s+|really\s+|clearly\s+)?$",
    re.IGNORECASE,
)

# Sentence split (preserves decimals) + subclause split so "LDL decreased while HbA1c increased" has zero cross-bleed
_SENTENCE_SPLIT_RE = re.compile(r"[。！？!\?\n;；]+|(?<!\d)\.(?!\d)")
_SUBCLAUSE_SPLIT_RE = re.compile(
    r"[，,]+|\b(?:while|whereas|but|however|although|though)\b|(?:与此同时|同时|但是|然而|不过|而)",
    re.IGNORECASE,
)

# Macro timeframe cues indicating a multi-visit overall trend claim (first -> last / OLS)
_MACRO_TIMEFRAME_RE = re.compile(
    r"\b(?:overall|over\s+the\s+past|over\s+time|long[- ]?term|since\s+20\d{2}|"
    r"past\s+(?:two|three|four|five|several|\d+)\s+(?:years|months))\b|"
    r"(?:总体|整体|长期|多年来|近两年|近三年|近几年|自\s*20\d{2})",
    re.IGNORECASE,
)

# Explicit value-pair span anchors in prose: "from 5.5% to 8.1%", "由 5.5% 至 8.1%", "5.5 -> 8.1"
_SPAN_VALUE_PAIR_RE = re.compile(
    r"(?:from\s+(?P<v1>\d+(?:\.\d+)?)\s*%?[^。！？!\?\n]{0,32}?\bto\s+(?P<v2>\d+(?:\.\d+)?)|"
    r"(?:由|从)\s*(?P<cv1>\d+(?:\.\d+)?)\s*%?[^。！？!\?\n]{0,24}?(?:至|到)\s*(?P<cv2>\d+(?:\.\d+)?)|"
    r"(?P<av1>\d+(?:\.\d+)?)\s*(?:->|→)\s*(?P<av2>\d+(?:\.\d+)?))",
    re.IGNORECASE,
)


def _parse_iso_day(raw: str) -> date | None:
    s = raw.strip()[:10]
    if not s:
        return None
    try:
        return date.fromisoformat(s)
    except ValueError:
        return None


def _ols_slope(xs: list[Decimal], ys: list[Decimal]) -> Decimal | None:
    """Pure-Decimal Ordinary Least Squares slope for (xs, ys)."""
    n = len(xs)
    if n < 2:
        return None
    n_d = Decimal(n)
    x_mean = sum(xs, Decimal("0")) / n_d
    y_mean = sum(ys, Decimal("0")) / n_d
    num = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys))
    den = sum((x - x_mean) * (x - x_mean) for x in xs)
    if den == Decimal("0"):
        return None
    return (num / den).quantize(Decimal("0.0001"), rounding=ROUND_HALF_EVEN)


def _distance_outside_ref(v: Decimal, ref_low: Decimal | None, ref_high: Decimal | None) -> Decimal | None:
    if ref_low is None and ref_high is None:
        return None
    if ref_low is not None and v < ref_low:
        return ref_low - v
    if ref_high is not None and v > ref_high:
        return v - ref_high
    return Decimal("0")


def _compute_clinical_trajectory(
    prev_v: Decimal,
    curr_v: Decimal,
    ref_low: Decimal | None,
    ref_high: Decimal | None,
    direction: TrendDirection,
) -> ClinicalTrajectory:
    if direction == "STABLE":
        return "STABLE"
    d_prev = _distance_outside_ref(prev_v, ref_low, ref_high)
    d_curr = _distance_outside_ref(curr_v, ref_low, ref_high)
    if d_prev is None or d_curr is None:
        return "INDETERMINATE"
    if d_curr < d_prev:
        return "IMPROVED"
    if d_curr > d_prev:
        return "WORSENED"
    if d_prev == Decimal("0") and d_curr == Decimal("0"):
        return "UNCHANGED_NORMAL"
    return "STABLE"


def _coerce_records(records: Sequence[LabRecord | dict[str, Any]]) -> list[LabRecord]:
    return [r if isinstance(r, LabRecord) else LabRecord.from_mapping(r) for r in records]


def compute_trend(
    records: Sequence[LabRecord | dict[str, Any]],
    *,
    stable_rel_threshold_pct: Decimal = Decimal("2.0"),
) -> dict[str, TrendAnalysis]:
    """Compute longitudinal trends per analyte from LabRecord inputs.

    Sorts chronologically (`collected_at ASC`), normalizes mixed compatible units via
    `loinc_units`, applies censored interval ordering via `censored_bounds`, and
    computes Decimal delta, relative % change, OLS slope, and clinical valence.
    """
    recs = _coerce_records(records)
    grouped: dict[str, list[tuple[int, LabRecord]]] = {}
    for idx, rec in enumerate(recs):
        loinc = resolve_loinc(rec.loinc_code) or resolve_loinc(rec.name)
        akey = loinc or rec.name.strip().lower()
        if not akey:
            continue
        grouped.setdefault(akey, []).append((idx, rec))

    trends: dict[str, TrendAnalysis] = {}
    for akey, indexed_items in grouped.items():
        if len(indexed_items) < 2:
            continue

        # Sort chronologically by collected_at, breaking ties by input order
        indexed_items.sort(key=lambda pair: (pair[1].collected_at or "", pair[0]))
        ordered = [r for _, r in indexed_items]

        spec = LOINC_SPECS.get(akey)
        target_unit = spec.canonical_unit if spec else (ordered[-1].unit or ordered[0].unit)

        # Normalize all points into a unified unit (raising UnitDimensionMismatchError on mixed bad units)
        norm_points: list[tuple[LabRecord, CensoredValue, str]] = []
        for rec in ordered:
            cv = parse_censored_value(rec.value)
            if not cv.is_quantitative:
                continue
            u_rec = normalize_unit(rec.unit) if rec.unit else ""
            if spec and u_rec:
                cv_norm = convert_censored_value(akey, cv, rec.unit, target_unit)
                norm_points.append((rec, cv_norm, target_unit))
            elif spec and not u_rec:
                norm_points.append((rec, cv, target_unit))
            else:
                if norm_points and u_rec and normalize_unit(norm_points[0][2]) and u_rec != normalize_unit(norm_points[0][2]):
                    raise UnitDimensionMismatchError(
                        f"Incompatible units {norm_points[0][2]!r} vs {rec.unit!r} for unknown analyte {akey!r}"
                    )
                norm_points.append((rec, cv, rec.unit or target_unit))

        if len(norm_points) < 2:
            continue

        first_rec, first_cv, _ = norm_points[0]
        prev_rec, prev_cv, eff_unit = norm_points[-2]
        curr_rec, curr_cv, _ = norm_points[-1]
        display_name = (
            f"{spec.name_zh} ({spec.name_en})"
            if spec
            else (curr_rec.name or akey)
        )

        ref_low, _, ref_high, _ = parse_reference_interval(
            curr_rec.ref_low, curr_rec.ref_high, ref_text=curr_rec.ref_text, non_negative=False
        )
        if spec and curr_rec.unit and normalize_unit(curr_rec.unit) != normalize_unit(eff_unit):
            try:
                if ref_low is not None:
                    ref_low = convert_unit(akey, ref_low, curr_rec.unit, eff_unit)
                if ref_high is not None:
                    ref_high = convert_unit(akey, ref_high, curr_rec.unit, eff_unit)
            except (UnitDimensionMismatchError, UnknownAnalyteError, ValueError):
                pass
        if ref_low is None and ref_high is None and spec:
            ref_low, ref_high = spec.default_ref_low, spec.default_ref_high

        overall_delta: Decimal | None = None
        overall_rel_pct: Decimal | None = None
        overall_dir: TrendDirection = "STABLE"
        recent_dir: TrendDirection = "STABLE"

        if prev_cv.is_exact and curr_cv.is_exact and prev_cv.value is not None and curr_cv.value is not None:
            delta = curr_cv.value - prev_cv.value
            rel_pct = (
                ((delta / abs(prev_cv.value)) * Decimal("100")).quantize(Decimal("0.01"), rounding=ROUND_HALF_EVEN)
                if prev_cv.value != Decimal("0")
                else None
            )
            if delta > Decimal("0"):
                strict_dir: TrendDirection = "UP"
            elif delta < Decimal("0"):
                strict_dir = "DOWN"
            else:
                strict_dir = "STABLE"

            if strict_dir == "STABLE":
                recent_dir = "STABLE"
            elif rel_pct is not None and abs(rel_pct) <= stable_rel_threshold_pct:
                recent_dir = "STABLE"
            else:
                recent_dir = strict_dir

            exact_pts = [(r, cv.value) for r, cv, _ in norm_points if cv.is_exact and cv.value is not None]
            xs_step = [Decimal(i) for i in range(len(exact_pts))]
            ys_val = [v for _, v in exact_pts]
            slope_step = _ols_slope(xs_step, ys_val)

            parsed_days = [_parse_iso_day(r.collected_at) for r, _ in exact_pts]
            slope_day: Decimal | None = None
            if all(d is not None for d in parsed_days):
                d0 = parsed_days[0]
                assert d0 is not None
                xs_days = [Decimal((d - d0).days) for d in parsed_days if d is not None]
                slope_day = _ols_slope(xs_days, ys_val)

            if first_cv.is_exact and first_cv.value is not None:
                overall_delta = curr_cv.value - first_cv.value
                overall_rel_pct = (
                    ((overall_delta / abs(first_cv.value)) * Decimal("100")).quantize(
                        Decimal("0.01"), rounding=ROUND_HALF_EVEN
                    )
                    if first_cv.value != Decimal("0")
                    else None
                )
                if overall_delta == Decimal("0") or (
                    overall_rel_pct is not None and abs(overall_rel_pct) <= stable_rel_threshold_pct
                ):
                    overall_dir = "STABLE"
                elif overall_delta > Decimal("0"):
                    overall_dir = "UP"
                else:
                    overall_dir = "DOWN"
            else:
                overall_dir = recent_dir

            # For 3+ points, if the latest step is within noise threshold but first->last and OLS
            # agree on a real macro trend (e.g. 5.5 -> 8.2 -> 8.1), use overall_dir.
            ols_matches_overall = (
                slope_step is None
                or (overall_dir == "UP" and slope_step > Decimal("0"))
                or (overall_dir == "DOWN" and slope_step < Decimal("0"))
            )
            if len(norm_points) >= 3 and recent_dir == "STABLE" and overall_dir in ("UP", "DOWN") and ols_matches_overall:
                direction: TrendDirection = overall_dir
                clin_traj = (
                    _compute_clinical_trajectory(first_cv.value, curr_cv.value, ref_low, ref_high, overall_dir)
                    if first_cv.value is not None
                    else "INDETERMINATE"
                )
            else:
                direction = recent_dir
                clin_traj = _compute_clinical_trajectory(
                    prev_cv.value, curr_cv.value, ref_low, ref_high, direction
                )
        else:
            cmp_res = compare_censored(prev_cv, curr_cv)
            delta = None
            rel_pct = None
            slope_day = None
            slope_step = None
            strict_dir = "STABLE" if cmp_res == "FLAT" else cmp_res
            recent_dir = strict_dir
            overall_cmp = compare_censored(first_cv, curr_cv)
            overall_dir = "STABLE" if overall_cmp == "FLAT" else overall_cmp
            direction = strict_dir
            clin_traj = "INDETERMINATE"

        pts_tuple = tuple((r.collected_at[:10], cv.raw) for r, cv, _ in norm_points)

        trends[akey] = TrendAnalysis(
            analyte_key=akey,
            loinc_code=spec.loinc if spec else curr_rec.loinc_code,
            display_name=display_name,
            unit=eff_unit,
            point_count=len(norm_points),
            prev_value=prev_cv.raw,
            curr_value=curr_cv.raw,
            prev_date=prev_rec.collected_at[:10],
            curr_date=curr_rec.collected_at[:10],
            delta=delta,
            relative_change_pct=rel_pct,
            slope_per_day=slope_day,
            slope_per_step=slope_step,
            strict_direction=strict_dir,
            direction=direction,
            clinical_trajectory=clin_traj,
            first_value=first_cv.raw,
            first_date=first_rec.collected_at[:10],
            overall_delta=overall_delta,
            overall_relative_change_pct=overall_rel_pct,
            overall_direction=overall_dir,
            recent_direction=recent_dir,
            points=pts_tuple,
        )

    return trends


def _has_unnegated_match(pattern: re.Pattern[str], text: str) -> str | None:
    for m in pattern.finditer(text):
        prefix = text[max(0, m.start() - 32) : m.start()]
        if _NEG_PREFIX_RE.search(prefix):
            continue
        return m.group(0)
    return None


def _match_active_analyte(clause: str, active_aliases: list[tuple[str, str]]) -> str:
    low = clause.lower()
    for alias, akey in active_aliases:
        if alias.isascii() and re.fullmatch(r"[a-z0-9\-\+]+", alias):
            if re.search(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", low):
                return akey
        elif alias in low:
            return akey
    return ""


def _resolve_anchored_span(
    clause: str, tr: TrendAnalysis, stable_rel_threshold_pct: Decimal
) -> tuple[TrendDirection, TrendDirection, str, str, Decimal | None] | None:
    """If prose explicitly cites two series endpoints ('from 5.5% to 8.1%' or '8.2 -> 8.1'),
    resolve `(strict_dir, clin_dir, v1_str, v2_str, delta)` directly from that anchored span."""
    m = _SPAN_VALUE_PAIR_RE.search(clause)
    if not m:
        return None
    s1 = m.group("v1") or m.group("cv1") or m.group("av1")
    s2 = m.group("v2") or m.group("cv2") or m.group("av2")
    if not s1 or not s2:
        return None
    d1 = parse_censored_value(s1).value
    d2 = parse_censored_value(s2).value
    if d1 is None or d2 is None:
        return None

    series_vals = [parse_censored_value(pv).value for _, pv in tr.points]
    if d1 not in series_vals or d2 not in series_vals:
        return None

    delta = d2 - d1
    rel_pct = (
        ((delta / abs(d1)) * Decimal("100")).quantize(Decimal("0.01"), rounding=ROUND_HALF_EVEN)
        if d1 != Decimal("0")
        else None
    )
    if delta > Decimal("0"):
        s_dir: TrendDirection = "UP"
    elif delta < Decimal("0"):
        s_dir = "DOWN"
    else:
        s_dir = "STABLE"

    if s_dir == "STABLE" or (rel_pct is not None and abs(rel_pct) <= stable_rel_threshold_pct):
        c_dir: TrendDirection = "STABLE"
    else:
        c_dir = s_dir
    return s_dir, c_dir, s1, s2, delta


def verify_trend_lock(
    text: str,
    records: Sequence[LabRecord | dict[str, Any]],
    *,
    strict: bool = False,
    stable_rel_threshold_pct: Decimal = Decimal("2.0"),
) -> list[Finding]:
    """Verify directional and clinical-valence trend claims in LLM prose against ground truth.

    Checks:
      - Explicit span anchors ('from 5.5% to 8.1%', '8.2 -> 8.1') against exact series points
      - Multi-point macro/OLS trajectories vs. recent transitions (prevents 3+ point false blocks)
      - Numeric direction words ('increased/升高', 'decreased/下降', 'stable/稳定')
      - Clinical valence words ('improved/好转', 'worsened/恶化') against distance-to-reference
      - Censored interval ambiguity (forbids claiming definite increase/decrease on overlapping limits)

    If `strict=True` and any mismatch is detected, raises `TrendDirectionMismatch`.
    """
    if not text or not records:
        return []

    recs = _coerce_records(records)
    trends = compute_trend(recs, stable_rel_threshold_pct=stable_rel_threshold_pct)
    if not trends:
        return []

    # Active aliases only for analytes that have >=2 observations
    active_aliases: list[tuple[str, str]] = []
    for alias, lc in ALIAS_TO_LOINC.items():
        if lc in trends and len(alias) >= 2:
            active_aliases.append((alias.lower(), lc))
    for rec in recs:
        lc = resolve_loinc(rec.loinc_code) or resolve_loinc(rec.name)
        akey = lc or rec.name.strip().lower()
        if akey in trends and rec.name.strip():
            active_aliases.append((rec.name.strip().lower(), akey))
    active_aliases.sort(key=lambda pair: len(pair[0]), reverse=True)

    findings: list[Finding] = []
    last_analyte = ""

    for raw_sent in _SENTENCE_SPLIT_RE.split(text):
        sent = raw_sent.strip()
        if not sent:
            continue
        sent_has_macro = bool(_MACRO_TIMEFRAME_RE.search(sent))
        sent_analytes = {
            ak
            for sc in _SUBCLAUSE_SPLIT_RE.split(sent)
            if sc.strip() and (ak := _match_active_analyte(sc.strip(), active_aliases))
        }

        for raw_clause in _SUBCLAUSE_SPLIT_RE.split(sent):
            clause = raw_clause.strip()
            if not clause:
                continue
            akey = _match_active_analyte(clause, active_aliases)
            if akey:
                last_analyte = akey
            else:
                if len(trends) == 1:
                    akey = next(iter(trends.keys()))
                elif last_analyte and re.search(r"(?:^it\b|^its\b|^this\b|该指标|其|较前)", clause, re.IGNORECASE):
                    akey = last_analyte
                else:
                    continue

            tr = trends[akey]
            up_hit = _has_unnegated_match(_UP_RE, clause)
            down_hit = _has_unnegated_match(_DOWN_RE, clause)
            stable_hit = _has_unnegated_match(_STABLE_RE, clause)
            imp_hit = _has_unnegated_match(_IMPROVED_RE, clause)
            wors_hit = _has_unnegated_match(_WORSENED_RE, clause)

            anchored = _resolve_anchored_span(clause, tr, stable_rel_threshold_pct)
            if anchored is None and len(sent_analytes) <= 1:
                anchored = _resolve_anchored_span(sent, tr, stable_rel_threshold_pct)
            if anchored is not None:
                eff_strict, eff_dir, eff_v1, eff_v2, eff_delta = anchored
            elif tr.point_count >= 3 and (
                sent_has_macro or (tr.recent_direction == "STABLE" and tr.overall_direction in ("UP", "DOWN"))
            ):
                eff_dir = tr.overall_direction
                if tr.overall_delta is not None:
                    eff_strict = (
                        "UP"
                        if tr.overall_delta > Decimal("0")
                        else ("DOWN" if tr.overall_delta < Decimal("0") else "STABLE")
                    )
                else:
                    eff_strict = tr.overall_direction
                eff_v1, eff_v2, eff_delta = tr.first_value, tr.curr_value, tr.overall_delta
            else:
                eff_strict = tr.strict_direction
                eff_dir = tr.direction
                eff_v1, eff_v2, eff_delta = tr.prev_value, tr.curr_value, tr.delta

            dir_hits: list[tuple[Literal["UP", "DOWN", "STABLE"], str]] = []
            if up_hit:
                dir_hits.append(("UP", up_hit))
            if down_hit:
                dir_hits.append(("DOWN", down_hit))
            if stable_hit and not up_hit and not down_hit:
                dir_hits.append(("STABLE", stable_hit))

            if len(dir_hits) == 1:
                claimed_dir, word = dir_hits[0]
                mismatch = False
                if eff_strict == "INDETERMINATE" and claimed_dir in ("UP", "DOWN"):
                    mismatch = True
                elif claimed_dir == "UP" and eff_strict in ("DOWN", "STABLE"):
                    mismatch = True
                elif claimed_dir == "DOWN" and eff_strict in ("UP", "STABLE"):
                    mismatch = True
                elif claimed_dir == "STABLE" and eff_dir in ("UP", "DOWN"):
                    mismatch = True

                if mismatch:
                    delta_s = f"{eff_delta:+}" if eff_delta is not None else "indeterminate"
                    findings.append(
                        Finding(
                            operator="trend_lock",
                            code="TREND_DIRECTION_MISMATCH",
                            severity="CRITICAL",
                            message=(
                                f"TrendDirectionMismatch for {tr.display_name}: LLM claimed {claimed_dir} "
                                f"({word!r}), but ground truth went {eff_v1} -> {eff_v2} "
                                f"{tr.unit} (direction={eff_dir}, strict={eff_strict}, delta={delta_s})."
                            ),
                            claim=word,
                            expected=f"{eff_dir} ({eff_v1} -> {eff_v2} {tr.unit})",
                            analyte=akey,
                            metadata={
                                "claimed_direction": claimed_dir,
                                "true_direction": eff_dir,
                                "strict_direction": eff_strict,
                                "delta": str(eff_delta) if eff_delta is not None else None,
                            },
                        )
                    )

            if bool(imp_hit) != bool(wors_hit):
                claimed_val = "IMPROVED" if imp_hit else "WORSENED"
                word = imp_hit or wors_hit or ""
                if (claimed_val == "IMPROVED" and tr.clinical_trajectory == "WORSENED") or (
                    claimed_val == "WORSENED" and tr.clinical_trajectory in ("IMPROVED", "UNCHANGED_NORMAL")
                ):
                    findings.append(
                        Finding(
                            operator="trend_lock",
                            code="TREND_VALENCE_MISMATCH",
                            severity="CRITICAL",
                            message=(
                                f"TrendDirectionMismatch (clinical valence) for {tr.display_name}: LLM claimed "
                                f"{claimed_val} ({word!r}), but clinical trajectory is {tr.clinical_trajectory} "
                                f"({eff_v1} -> {eff_v2} {tr.unit})."
                            ),
                            claim=word,
                            expected=f"{tr.clinical_trajectory} ({eff_v1} -> {eff_v2} {tr.unit})",
                            analyte=akey,
                            metadata={
                                "claimed_valence": claimed_val,
                                "true_trajectory": tr.clinical_trajectory,
                            },
                        )
                    )

    if strict and findings:
        raise TrendDirectionMismatch(
            f"{len(findings)} trend direction mismatch(es) detected: {findings[0].message}",
            findings=findings,
        )

    return findings
