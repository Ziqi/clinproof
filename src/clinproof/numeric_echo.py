"""Verify cited lab values, censored operators, reference intervals, and dates against LabRecord inputs."""

from __future__ import annotations

import re
from collections.abc import Sequence
from datetime import date
from decimal import Decimal
from typing import Any, Literal

from clinproof.censored_bounds import (
    parse_censored_value,
    parse_reference_interval,
    parse_strict_decimal,
)
from clinproof.loinc_units import (
    ALIAS_TO_LOINC,
    LOINC_SPECS,
    convert_unit,
    normalize_unit,
    resolve_loinc,
)
from clinproof.types import (
    CensoredValue,
    Finding,
    LabRecord,
    UnitDimensionMismatchError,
    UnknownAnalyteError,
)

# Full calendar date patterns (YYYY-MM-DD, YYYY/MM/DD, YYYY.MM.DD, YYYY年M月D日)
_DATE_RE = re.compile(
    r"(?<!\d)(?P<y>(?:19|20)\d{2})(?:(?P<sep>[-/.])(?P<m>0?[1-9]|1[0-2])(?P=sep)(?P<d>0?[1-9]|[12]\d|3[01])|年(?P<m2>0?[1-9]|1[0-2])月(?P<d2>0?[1-9]|[12]\d|3[01])日)(?!\d)"
)
_FUTURE_PLAN_CUE_RE = re.compile(
    r"(?:建议|计划|下次|预约|复查|随访|到期|\b(?:recommend(?:ed)?|plan(?:ned)?|next|follow[- ]?up|recheck|repeat|due|schedule(?:d)?)\b)[^。！？!\?\n]{0,24}$",
    re.IGNORECASE,
)

# Standalone 'mg'/'g' are excluded to avoid false positives on medication dosages.
_CLINICAL_UNIT_PATTERN = (
    r"(?:mmol/mol|mmol/L|umol/L|μmol/L|µmol/L|nmol/L|pmol/L|"
    r"mg/dL|mg/100mL|mg%|mg/L|g/dL|g/L|ug/dL|μg/dL|ug/L|μg/L|ug/mL|μg/mL|"
    r"ng/dL|ng/mL|ng/L|pg/mL|mEq/L|mIU/L|uIU/mL|μIU/mL|mU/L|IU/mL|IU/L|U/L|ukat/L|nkat/L|"
    r"10\^9/L|×10\^9/L|10\*9/L|10\^12/L|×10\^12/L|10\*12/L|K/uL|M/uL|/uL|"
    r"mL/min/1\.73m\^?2|mL/min|mmHg|%)"
)

_REF_RANGE_CLAIM_RE = re.compile(
    r"(?:ref(?:erence)?(?:\s*(?:range|interval|limit|bounds?))?|normal(?:\s*(?:range|limit))?|"
    r"参考(?:范围|区间|值|上限|下限)?|正常(?:范围|区间|值)?)\s*(?:[:：]|is|of|为|是)?\s*"
    r"(?:(?P<low>\d+(?:\.\d+)?)\s*(?:--|—|–|[-~～至到])\s*(?P<high>\d+(?:\.\d+)?)|"
    r"(?P<ineq>(?:<=|>=|≤|≥|＜|＞|<|>)\s*\d+(?:\.\d+)?))"
    rf"(?:\s*(?P<unit>{_CLINICAL_UNIT_PATTERN}))?",
    re.IGNORECASE,
)

_VALUE_WITH_UNIT_RE = re.compile(
    rf"(?P<op><=|>=|≤|≥|＜|＞|<|>)?\s*(?P<sign>[+-])?(?P<num>\d+(?:\.\d+)?)\s*(?P<unit>{_CLINICAL_UNIT_PATTERN})(?![A-Za-z0-9/])",
    re.IGNORECASE,
)

# Excludes drug doses, durations, and ordinals; negative lookahead prevents backtracking '75mg' into '7'.
_BARE_VALUE_RE = re.compile(
    r"(?<![A-Za-z0-9\-\.])(?P<op><=|>=|≤|≥|＜|＞|<|>)?\s*(?P<sign>[+-])?(?P<num>\d+(?:\.\d+)?)(?!\d|\.\d)"
    r"(?!\s*(?:mg\b|mcg\b|ug\b|μg\b|mm\b|cm\b|kg\b|lbs?\b|years?\b|months?\b|weeks?\b|days?\b|hours?\b|hrs?\b|min(?:utes?)?\b|times?\b|年|个月|月|周|天|日|小时|分钟|次|片|粒|毫克|微克|毫米|厘米|岁))",
    re.IGNORECASE,
)

_DELTA_CUE_RE = re.compile(
    r"(?:delta|by|change(?:d)?(?:\s+of)?|difference(?:\s+of)?|diff|差值|变化|上升了?|升高了?|增加了?|下降了?|降低了?|减少了?|降幅|增幅)\s*$",
    re.IGNORECASE,
)

_CLAUSE_SPLIT_RE = re.compile(r"[。！？!\?\n;；]+|(?<!\d)\.(?!\d)")
_NON_LAB_EMERGENCY_NUMS = {Decimal("120"), Decimal("911"), Decimal("988"), Decimal("12356")}


def _normalize_iso_date(raw: str) -> str | None:
    s = raw.strip()
    if not s:
        return None
    m = _DATE_RE.search(s)
    if not m:
        return None
    y = int(m.group("y"))
    mo = int(m.group("m") or m.group("m2"))
    d = int(m.group("d") or m.group("d2"))
    try:
        return date(y, mo, d).isoformat()
    except ValueError:
        return None


def _coerce_records(records: Sequence[LabRecord | dict[str, Any]]) -> list[LabRecord]:
    out: list[LabRecord] = []
    for r in records:
        out.append(r if isinstance(r, LabRecord) else LabRecord.from_mapping(r))
    return out


def _analyte_key_for_record(rec: LabRecord) -> str:
    loinc = resolve_loinc(rec.loinc_code) or resolve_loinc(rec.name)
    if loinc:
        return loinc
    return rec.name.strip().lower()


def _find_analytes_in_clause(clause: str, custom_names: dict[str, str]) -> list[tuple[int, str]]:
    """Return ordered list of `(start_pos, analyte_key)` mentioned in `clause`."""
    low = clause.lower()
    alias_pairs: list[tuple[str, str]] = []
    for alias, lc in ALIAS_TO_LOINC.items():
        if len(alias) >= 2:
            alias_pairs.append((alias.lower(), lc))
    for cname, key in custom_names.items():
        if len(cname) >= 2:
            alias_pairs.append((cname.lower(), key))
    # Longest alias first prevents matching 'ldl' inside 'ldl cholesterol'
    alias_pairs.sort(key=lambda pair: len(pair[0]), reverse=True)

    hits: list[tuple[int, int, str]] = []
    occupied: list[tuple[int, int]] = []

    for alias, key in alias_pairs:
        if alias.isascii() and re.fullmatch(r"[a-z0-9\-\+]+", alias):
            pat = re.compile(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", re.IGNORECASE)
        else:
            pat = re.compile(re.escape(alias), re.IGNORECASE)
        for m in pat.finditer(low):
            s, e = m.span()
            if any(not (e <= os_ or s >= oe_) for os_, oe_ in occupied):
                continue
            occupied.append((s, e))
            hits.append((s, e, key))

    hits.sort(key=lambda t: t[0])
    return [(s, key) for s, _, key in hits]


def _values_close(a: Decimal, b: Decimal, rel_tolerance: Decimal) -> bool:
    if a == b:
        return True
    denom = max(abs(a), abs(b), Decimal("1"))
    return (abs(a - b) / denom) <= rel_tolerance


def _match_value_against_record(
    claim_cv: CensoredValue,
    claim_unit: str,
    rec: LabRecord,
    rec_cv: CensoredValue,
    analyte_key: str,
    rel_tolerance: Decimal,
) -> Literal["EXACT", "UNIT_CONVERTED", "CENSORED_OP_MISMATCH", "NO_MATCH"]:
    if not claim_cv.is_quantitative or not rec_cv.is_quantitative:
        return "NO_MATCH"
    assert claim_cv.value is not None and rec_cv.value is not None

    u_claim = normalize_unit(claim_unit) if claim_unit else ""
    u_rec = normalize_unit(rec.unit) if rec.unit else ""

    if not u_claim or not u_rec or u_claim == u_rec:
        if claim_cv.value == rec_cv.value:
            if rec_cv.is_censored and claim_cv.operator != rec_cv.operator:
                return "CENSORED_OP_MISMATCH"
            if claim_cv.is_censored and claim_cv.operator != rec_cv.operator:
                return "CENSORED_OP_MISMATCH"
            return "EXACT"

    if u_claim and u_rec and u_claim != u_rec and analyte_key in LOINC_SPECS:
        try:
            converted = convert_unit(analyte_key, claim_cv.value, claim_unit, rec.unit)
        except (UnitDimensionMismatchError, UnknownAnalyteError, ValueError):
            return "NO_MATCH"
        if _values_close(converted, rec_cv.value, rel_tolerance):
            if rec_cv.is_censored and claim_cv.operator != rec_cv.operator:
                return "CENSORED_OP_MISMATCH"
            if claim_cv.is_censored and claim_cv.operator != rec_cv.operator:
                return "CENSORED_OP_MISMATCH"
            return "UNIT_CONVERTED"

    return "NO_MATCH"


def _match_delta_against_records(
    claim_val: Decimal,
    claim_unit: str,
    candidates: list[tuple[LabRecord, CensoredValue]],
    analyte_key: str,
    rel_tolerance: Decimal,
) -> bool:
    """Return True if `claim_val` matches any pairwise absolute difference or % change."""
    exact_vals: list[tuple[Decimal, str]] = []
    for rec, cv in candidates:
        if cv.is_exact and cv.value is not None:
            exact_vals.append((cv.value, rec.unit))
    if len(exact_vals) < 2:
        return False

    u_claim = normalize_unit(claim_unit) if claim_unit else ""
    for i in range(len(exact_vals)):
        for j in range(i + 1, len(exact_vals)):
            v1, u1 = exact_vals[i]
            v2, u2 = exact_vals[j]
            if u1 and u2 and normalize_unit(u1) != normalize_unit(u2) and analyte_key in LOINC_SPECS:
                try:
                    v2 = convert_unit(analyte_key, v2, u2, u1)
                except (UnitDimensionMismatchError, UnknownAnalyteError, ValueError):
                    continue
            diff = abs(v2 - v1)
            if u_claim == "%" and normalize_unit(u1) != "%":
                if v1 != Decimal("0"):
                    pct = abs((v2 - v1) / v1 * Decimal("100"))
                    if _values_close(claim_val, pct, max(rel_tolerance, Decimal("0.02"))):
                        return True
            else:
                target_diff = diff
                if u_claim and u1 and u_claim != normalize_unit(u1) and analyte_key in LOINC_SPECS:
                    try:
                        c1 = convert_unit(analyte_key, v1, u1, claim_unit)
                        c2 = convert_unit(analyte_key, v2, u1, claim_unit)
                        target_diff = abs(c2 - c1)
                    except (UnitDimensionMismatchError, UnknownAnalyteError, ValueError):
                        continue
                if _values_close(claim_val, target_diff, max(rel_tolerance, Decimal("0.01"))):
                    return True
    return False


def _match_ref_bounds(
    low_d: Decimal | None,
    high_d: Decimal | None,
    ineq_raw: str,
    claim_unit: str,
    candidates: list[tuple[LabRecord, CensoredValue]],
    analyte_key: str,
    rel_tolerance: Decimal,
) -> tuple[bool, str]:
    """Verify claimed reference bounds against candidate source records."""
    c_low = low_d
    c_high = high_d
    if ineq_raw:
        c_low, _, c_high, _ = parse_reference_interval(ref_text=ineq_raw, non_negative=False)

    expected_strs: list[str] = []
    for rec, _ in candidates:
        r_low, _, r_high, _ = parse_reference_interval(
            rec.ref_low, rec.ref_high, ref_text=rec.ref_text, non_negative=False
        )
        if r_low is None and r_high is None:
            continue
        expected_strs.append(rec.ref_text or f"{r_low if r_low is not None else ''}-{r_high if r_high is not None else ''}")

        eff_low, eff_high = c_low, c_high
        if claim_unit and rec.unit and normalize_unit(claim_unit) != normalize_unit(rec.unit) and analyte_key in LOINC_SPECS:
            try:
                if eff_low is not None:
                    eff_low = convert_unit(analyte_key, eff_low, claim_unit, rec.unit)
                if eff_high is not None:
                    eff_high = convert_unit(analyte_key, eff_high, claim_unit, rec.unit)
            except (UnitDimensionMismatchError, UnknownAnalyteError, ValueError):
                continue

        low_ok = (eff_low is None and r_low is None) or (
            eff_low is not None and r_low is not None and _values_close(eff_low, r_low, rel_tolerance)
        )
        high_ok = (eff_high is None and r_high is None) or (
            eff_high is not None and r_high is not None and _values_close(eff_high, r_high, rel_tolerance)
        )
        # Allow open lower 0 equivalence for upper-only refs like '<3.37' vs '0-3.37'
        if not low_ok and ((eff_low is None and r_low == Decimal("0")) or (r_low is None and eff_low == Decimal("0"))):
            low_ok = True
        if low_ok and high_ok:
            return True, ""

    if not expected_strs:
        # Source records had no reference bounds recorded -> cannot contradict an absent bound
        return True, ""
    return False, "; ".join(dict.fromkeys(expected_strs))


def verify_numeric_echo(
    text: str,
    records: Sequence[LabRecord | dict[str, Any]],
    *,
    allowed_dates: Sequence[str] | None = None,
    rel_tolerance: Decimal = Decimal("0.005"),
) -> list[Finding]:
    """Verify cited lab values, censored operators, reference bounds, and dates against `records`."""
    if not text or not records:
        return []

    recs = _coerce_records(records)
    findings: list[Finding] = []

    valid_dates: set[str] = set()
    for d_in in allowed_dates or ():
        nd = _normalize_iso_date(str(d_in))
        if nd:
            valid_dates.add(nd)

    parsed_all: list[tuple[LabRecord, CensoredValue, str]] = []
    by_key: dict[str, list[tuple[LabRecord, CensoredValue]]] = {}
    custom_names: dict[str, str] = {}

    for rec in recs:
        for d_field in (rec.collected_at, rec.reported_at):
            nd = _normalize_iso_date(d_field)
            if nd:
                valid_dates.add(nd)
        cv = parse_censored_value(rec.value)
        akey = _analyte_key_for_record(rec)
        parsed_all.append((rec, cv, akey))
        by_key.setdefault(akey, []).append((rec, cv))
        if rec.name.strip():
            custom_names[rec.name.strip().lower()] = akey

    latest_valid_date = max(valid_dates) if valid_dates else ""

    for dm in _DATE_RE.finditer(text):
        y = int(dm.group("y"))
        mo = int(dm.group("m") or dm.group("m2"))
        day = int(dm.group("d") or dm.group("d2"))
        try:
            iso = date(y, mo, day).isoformat()
        except ValueError:
            findings.append(
                Finding(
                    operator="numeric_echo",
                    code="DATE_ECHO_MISMATCH",
                    severity="ERROR",
                    message=f"Invalid calendar date cited in LLM output: {dm.group(0)!r}.",
                    claim=dm.group(0),
                    expected=", ".join(sorted(valid_dates)),
                )
            )
            continue

        if iso not in valid_dates:
            prefix = text[max(0, dm.start() - 32) : dm.start()]
            # Allow explicitly framed future follow-up dates strictly after latest source record
            if latest_valid_date and iso > latest_valid_date and _FUTURE_PLAN_CUE_RE.search(prefix):
                continue
            findings.append(
                Finding(
                    operator="numeric_echo",
                    code="DATE_ECHO_MISMATCH",
                    severity="ERROR",
                    message=f"Cited date {iso} is not present in structured source records.",
                    claim=iso,
                    expected=", ".join(sorted(valid_dates)) or "(none)",
                )
            )

    for raw_clause in _CLAUSE_SPLIT_RE.split(text):
        clause = raw_clause.strip()
        if not clause:
            continue

        analytes_in_clause = _find_analytes_in_clause(clause, custom_names)
        masked = list(clause)

        def _mask_span(s: int, e: int) -> None:
            for idx in range(s, min(e, len(masked))):
                masked[idx] = " "

        def _nearest_analyte(pos: int) -> str:
            if not analytes_in_clause:
                return ""
            before = [a for a in analytes_in_clause if a[0] <= pos]
            if before:
                return before[-1][1]
            return analytes_in_clause[0][1]

        # Mask dates and LOINC codes (e.g. '4548-4') so their digits are not parsed as lab values
        for dm in _DATE_RE.finditer(clause):
            _mask_span(*dm.span())

        for lm in re.finditer(r"\b\d{3,5}-\d\b", clause):
            _mask_span(*lm.span())

        for rm in _REF_RANGE_CLAIM_RE.finditer(clause):
            akey = _nearest_analyte(rm.start())
            candidates = by_key.get(akey, []) if akey else [(r, cv) for r, cv, _ in parsed_all]
            low_d = parse_strict_decimal(rm.group("low")) if rm.group("low") else None
            high_d = parse_strict_decimal(rm.group("high")) if rm.group("high") else None
            ineq_raw = (rm.group("ineq") or "").strip()
            ref_unit = (rm.group("unit") or "").strip()
            ok_ref, exp_ref = _match_ref_bounds(
                low_d, high_d, ineq_raw, ref_unit, candidates, akey, rel_tolerance
            )
            if not ok_ref:
                findings.append(
                    Finding(
                        operator="numeric_echo",
                        code="REF_RANGE_MISMATCH",
                        severity="ERROR",
                        message=(
                            f"Cited reference range {rm.group(0).strip()!r} does not match "
                            f"ground-truth reference bounds ({exp_ref})."
                        ),
                        claim=rm.group(0).strip(),
                        expected=exp_ref,
                        analyte=akey,
                    )
                )
            _mask_span(*rm.span())

        clean_clause = "".join(masked)

        claimed_spans: list[tuple[int, int, str, str, str, str]] = []
        used_spans: list[tuple[int, int]] = []

        for vm in _VALUE_WITH_UNIT_RE.finditer(clean_clause):
            s, e = vm.span()
            used_spans.append((s, e))
            claimed_spans.append(
                (s, e, vm.group("op") or "", vm.group("sign") or "", vm.group("num"), vm.group("unit"))
            )

        if analytes_in_clause:
            for bm in _BARE_VALUE_RE.finditer(clean_clause):
                s, e = bm.span()
                if any(not (e <= us or s >= ue) for us, ue in used_spans):
                    continue
                # Skip list ordinals like '1. ' or '(2)' at start of clause
                prefix = clean_clause[:s]
                suffix = clean_clause[e : e + 2]
                if re.fullmatch(r"\s*[\(\[（]?", prefix) and re.match(r"[\.\)）、\]]", suffix):
                    continue
                # Skip digits inside ASCII analyte names ('B12', 'A1c', 'T4') without skipping CJK prefixes ('血糖7.9')
                if s > 0 and clean_clause[s - 1].isascii() and clean_clause[s - 1].isalpha():
                    continue
                if e < len(clean_clause) and clean_clause[e : e + 3].lower().startswith(("-oh", "羟基")):
                    continue
                # Require a named analyte within 48 characters to filter unrelated prose numbers
                nearest_dist = min(abs(s - apos) for apos, _ in analytes_in_clause)
                if nearest_dist > 48:
                    continue
                val_check = parse_strict_decimal(bm.group("num"))
                if val_check in _NON_LAB_EMERGENCY_NUMS and re.search(r"(?:拨打|急诊|急救|call|emergency)", clean_clause, re.IGNORECASE):
                    continue
                claimed_spans.append((s, e, bm.group("op") or "", bm.group("sign") or "", bm.group("num"), ""))

        claimed_spans.sort(key=lambda t: t[0])

        for s, e, op_raw, sign_raw, num_raw, unit_raw in claimed_spans:
            akey = _nearest_analyte(s)
            candidates = by_key.get(akey, []) if akey else [(r, cv) for r, cv, _ in parsed_all]
            if not candidates:
                if akey and akey in LOINC_SPECS:
                    findings.append(
                        Finding(
                            operator="numeric_echo",
                            code="NUMERIC_ECHO_MISMATCH",
                            severity="ERROR",
                            message=(
                                f"Claimed value {op_raw}{sign_raw}{num_raw} {unit_raw}".strip()
                                + f" for {akey} has no corresponding source record."
                            ),
                            claim=f"{op_raw}{sign_raw}{num_raw} {unit_raw}".strip(),
                            expected="(no source record for analyte)",
                            analyte=akey,
                        )
                    )
                continue

            # Check if preceded by a delta cue (e.g., '+0.7%', 'increased by 0.7', '差值 +0.7')
            prefix_local = clean_clause[max(0, s - 28) : s]
            is_delta_claim = bool(sign_raw in ("+", "-") or _DELTA_CUE_RE.search(prefix_local))
            num_dec = parse_strict_decimal(num_raw)
            if is_delta_claim and num_dec is not None:
                if _match_delta_against_records(num_dec, unit_raw, candidates, akey, rel_tolerance):
                    continue

            claim_token = f"{op_raw}{sign_raw}{num_raw}"
            claim_cv = parse_censored_value(claim_token)

            best_status = "NO_MATCH"
            matched_rec_str = ""
            for rec, rec_cv in candidates:
                st = _match_value_against_record(claim_cv, unit_raw, rec, rec_cv, akey, rel_tolerance)
                if st in ("EXACT", "UNIT_CONVERTED"):
                    best_status = st
                    break
                if st == "CENSORED_OP_MISMATCH":
                    best_status = st
                    matched_rec_str = f"{rec.value} {rec.unit}".strip()

            if best_status in ("EXACT", "UNIT_CONVERTED"):
                continue

            if best_status == "CENSORED_OP_MISMATCH":
                findings.append(
                    Finding(
                        operator="numeric_echo",
                        code="CENSORED_OPERATOR_DROPPED",
                        severity="ERROR",
                        message=(
                            f"Inequality operator altered/dropped: LLM claimed {claim_token} {unit_raw}".strip()
                            + f", but source record is {matched_rec_str!r}."
                        ),
                        claim=f"{claim_token} {unit_raw}".strip(),
                        expected=matched_rec_str,
                        analyte=akey,
                    )
                )
            else:
                expected_vals = ", ".join(f"{r.value} {r.unit}".strip() for r, _ in candidates)
                findings.append(
                    Finding(
                        operator="numeric_echo",
                        code="NUMERIC_ECHO_MISMATCH",
                        severity="ERROR",
                        message=(
                            f"Hallucinated/ungrounded lab value {claim_token} {unit_raw}".strip()
                            + f" for {akey or 'lab'}; source records contain: [{expected_vals}]."
                        ),
                        claim=f"{claim_token} {unit_raw}".strip(),
                        expected=expected_vals,
                        analyte=akey,
                    )
                )

    return findings
