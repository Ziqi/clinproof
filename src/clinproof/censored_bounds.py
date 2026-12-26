"""Censored inequality and qualitative interval arithmetic.

Represents left-censored (<0.5, <=0.01), right-censored (>1000, >=90), exact numeric,
and bilingual qualitative lab results as intervals rather than bare floats.
"""

from __future__ import annotations

import math
import re
from decimal import Decimal, InvalidOperation
from typing import Any, Literal

from clinproof.types import CensoredOperator, CensoredValue, ReferenceFlag

_STRICT_DECIMAL_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")
_INEQUALITY_RE = re.compile(
    r"^(<=|>=|≤|≥|＜|＞|<|>)\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)$"
)
_REF_RANGE_RE = re.compile(
    r"^(?P<low>[+-]?\d+(?:\.\d+)?)\s*(?:--|—|–|[-~～至到])\s*(?P<high>[+-]?\d+(?:\.\d+)?)$"
)

# Strip inline reference annotations such as "(ref: negative)" or "(参考值: 阴性)" before polarity matching
_PAREN_REF_ANNOTATION_RE = re.compile(
    r"[\(（]\s*(?:ref(?:erence)?(?:\s*(?:range|value|interval))?|expected|normal(?:\s*(?:range|value))?|"
    r"参考(?:值|范围|区间)?|正常(?:值|范围)?)\s*[:：=]?\s*[^\)）]*[\)）]",
    re.IGNORECASE,
)

_BORDERLINE_RE = re.compile(
    r"(?:弱阳性|可疑|临界|灰区|±|\+/?-|\b(?:trace|borderline|equivocal|indeterminate|weak(?:ly)?\s+positive)\b)",
    re.IGNORECASE,
)
_POSITIVE_RE = re.compile(
    r"(?:阳性|(?<!未)(?<!无)检出|异常|高于正常|低于正常|超出正常|\(\+{1,4}\)|\b\d\+\b|\+{1,4}$|"
    r"\b(?:positive|pos|abnormal|above\s+normal|below\s+normal|outside\s+normal|not\s+normal)\b|"
    r"(?<!non-)(?<!non\s)\breactive\b|(?<!not\s)(?<!un)\bdetected\b)",
    re.IGNORECASE,
)
_NEGATIVE_RE = re.compile(
    r"(?:阴性|未检出|未见|无检出|\(-\)|^-$|\b(?:negative|neg|non[- ]?reactive|undetectable|not\s+detected|normal|absent|nd)\b)",
    re.IGNORECASE,
)

_OP_NORMALIZE: dict[str, CensoredOperator] = {
    "<": "<",
    "＜": "<",
    "<=": "<=",
    "≤": "<=",
    ">": ">",
    "＞": ">",
    ">=": ">=",
    "≥": ">=",
}


def parse_strict_decimal(val: Any) -> Decimal | None:
    """Strictly parse a finite Decimal; rejects booleans, NaN, Infinity, and inequalities."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, Decimal):
        return val if val.is_finite() else None
    if isinstance(val, int):
        return Decimal(val)
    if isinstance(val, float):
        if not math.isfinite(val):
            return None
        try:
            d = Decimal(str(val))
            return d if d.is_finite() else None
        except InvalidOperation:
            return None
    s = str(val).strip().replace(",", "")
    if not s or re.search(r"(?:nan|inf|infinity)", s, re.IGNORECASE):
        return None
    if not _STRICT_DECIMAL_RE.match(s):
        return None
    try:
        d = Decimal(s)
        return d if d.is_finite() else None
    except InvalidOperation:
        return None


def parse_censored_value(raw: Any, *, non_negative: bool = True) -> CensoredValue:
    """Parse exact, left/right-censored, or qualitative clinical values into a CensoredValue.

    When `non_negative=True` (default for physical concentrations and counts), a left-censored
    bound `<v` with `v > 0` models the physical interval `[0, v)` rather than `(-inf, v)`.
    If `v <= 0`, the lower bound remains unbounded (`None`) to avoid creating an empty interval.
    """
    if isinstance(raw, CensoredValue):
        return raw
    if raw is None or isinstance(raw, bool):
        return CensoredValue(raw=str(raw), operator="QUALITATIVE", qualitative_polarity="UNKNOWN")

    if isinstance(raw, (int, float, Decimal)):
        d = parse_strict_decimal(raw)
        if d is None:
            return CensoredValue(raw=str(raw), operator="QUALITATIVE", qualitative_polarity="UNKNOWN")
        return CensoredValue(
            raw=str(d),
            operator="=",
            value=d,
            lower=d,
            lower_inclusive=True,
            upper=d,
            upper_inclusive=True,
        )

    raw_s = str(raw).strip()
    if not raw_s:
        return CensoredValue(raw="", operator="QUALITATIVE", qualitative_polarity="UNKNOWN")

    # Strip trailing arrow markers (↑ / ↓) only when attached to numeric/censored strings
    cleaned = re.sub(r"\s*[↑↓]\s*$", "", raw_s).replace(",", "").strip()

    exact = parse_strict_decimal(cleaned)
    if exact is not None:
        return CensoredValue(
            raw=raw_s,
            operator="=",
            value=exact,
            lower=exact,
            lower_inclusive=True,
            upper=exact,
            upper_inclusive=True,
        )

    m = _INEQUALITY_RE.match(cleaned)
    if m:
        op = _OP_NORMALIZE[m.group(1)]
        bound = parse_strict_decimal(m.group(2))
        if bound is not None:
            if op in ("<", "<="):
                lower = Decimal("0") if (non_negative and bound > Decimal("0")) else None
                lower_inc = lower is not None
                return CensoredValue(
                    raw=raw_s,
                    operator=op,
                    value=bound,
                    lower=lower,
                    lower_inclusive=lower_inc,
                    upper=bound,
                    upper_inclusive=(op == "<="),
                )
            return CensoredValue(
                raw=raw_s,
                operator=op,
                value=bound,
                lower=bound,
                lower_inclusive=(op == ">="),
                upper=None,
                upper_inclusive=False,
            )

    qual_clean = _PAREN_REF_ANNOTATION_RE.sub("", raw_s).strip()
    if _BORDERLINE_RE.search(qual_clean):
        polarity: Literal["POSITIVE", "NEGATIVE", "BORDERLINE", "UNKNOWN"] = "BORDERLINE"
    elif _POSITIVE_RE.search(qual_clean):
        polarity = "POSITIVE"
    elif _NEGATIVE_RE.search(qual_clean):
        polarity = "NEGATIVE"
    else:
        polarity = "UNKNOWN"
    return CensoredValue(raw=raw_s, operator="QUALITATIVE", qualitative_polarity=polarity)


def parse_reference_interval(
    ref_low: Any = None,
    ref_high: Any = None,
    *,
    ref_text: str = "",
    non_negative: bool = True,
) -> tuple[Decimal | None, bool, Decimal | None, bool]:
    """Parse structured or textual reference bounds into `(low, low_inc, high, high_inc)`.

    Examples:
      - ref_low="4.0", ref_high="6.0"  -> (4.0, True, 6.0, True)
      - ref_text="<0.04"               -> (0, True, 0.04, False) when non_negative=True
      - ref_text=">=90"                -> (90, True, None, False)
      - ref_high="<3.37"               -> (0, True, 3.37, False) when non_negative=True
    """
    low_d: Decimal | None = None
    low_inc = False
    high_d: Decimal | None = None
    high_inc = False

    if ref_low is not None and str(ref_low).strip() != "":
        cv_low = parse_censored_value(ref_low, non_negative=False)
        if cv_low.operator in ("=", ">="):
            low_d, low_inc = cv_low.value, True
        elif cv_low.operator == ">":
            low_d, low_inc = cv_low.value, False
        elif cv_low.operator in ("<", "<=") and ref_high is None:
            # Hospital passed single upper-bound string like "<0.04" into ref_low slot
            high_d, high_inc = cv_low.value, (cv_low.operator == "<=")

    if ref_high is not None and str(ref_high).strip() != "":
        cv_high = parse_censored_value(ref_high, non_negative=False)
        if cv_high.operator in ("=", "<="):
            high_d, high_inc = cv_high.value, True
        elif cv_high.operator == "<":
            high_d, high_inc = cv_high.value, False
        elif cv_high.operator in (">", ">=") and low_d is None:
            low_d, low_inc = cv_high.value, (cv_high.operator == ">=")

    if low_d is None and high_d is None and ref_text.strip():
        rt = ref_text.strip().replace(",", "")
        m_rng = _REF_RANGE_RE.match(rt)
        if m_rng:
            low_d = parse_strict_decimal(m_rng.group("low"))
            high_d = parse_strict_decimal(m_rng.group("high"))
            low_inc = low_d is not None
            high_inc = high_d is not None
        else:
            cv_t = parse_censored_value(rt, non_negative=non_negative)
            if cv_t.is_quantitative:
                low_d, low_inc = cv_t.lower, cv_t.lower_inclusive
                high_d, high_inc = cv_t.upper, cv_t.upper_inclusive

    if non_negative and low_d is None and high_d is not None and high_d > Decimal("0"):
        low_d, low_inc = Decimal("0"), True

    return low_d, low_inc, high_d, high_inc


def _strictly_less(
    a: Decimal | None, a_inc: bool, b: Decimal | None, b_inc: bool
) -> bool:
    """Return True iff every value in (-inf, a] (or <a) is strictly less than every value in [b, +inf) (or >b)."""
    if a is None or b is None:
        return False
    if a < b:
        return True
    if a == b:
        # Equal endpoints are strictly separated unless both are closed (e.g. <b vs >=b, or <=b vs >b).
        return not (a_inc and b_inc)
    return False


def _within_lower(val_low: Decimal | None, val_low_inc: bool, ref_low: Decimal | None, ref_low_inc: bool) -> bool:
    """Return True iff val_low >= ref_low (respecting open/closed endpoints)."""
    if ref_low is None:
        return True
    if val_low is None:
        return False
    if val_low > ref_low:
        return True
    if val_low == ref_low:
        return ref_low_inc or (not val_low_inc)
    return False


def _within_upper(val_high: Decimal | None, val_high_inc: bool, ref_high: Decimal | None, ref_high_inc: bool) -> bool:
    """Return True iff val_high <= ref_high (respecting open/closed endpoints)."""
    if ref_high is None:
        return True
    if val_high is None:
        return False
    if val_high < ref_high:
        return True
    if val_high == ref_high:
        return ref_high_inc or (not val_high_inc)
    return False


def compare_to_reference(
    value: Any,
    ref_low: Any = None,
    ref_high: Any = None,
    *,
    ref_text: str = "",
    non_negative: bool = True,
) -> ReferenceFlag:
    """Classify a value (exact, censored, or qualitative) against reference bounds.

    Returns:
      - 'NORMAL': entire value interval lies within the reference interval (respecting open/closed endpoints), or qualitative negative
      - 'LOW': entire value interval lies strictly below the reference lower bound
      - 'HIGH': entire value interval lies strictly above the reference upper bound
      - 'INDETERMINATE': censored value interval straddles a reference boundary
      - 'ABNORMAL': qualitative positive/borderline result when reference is negative/normal
      - 'UNKNOWN': insufficient bounds or unrecognized qualitative text
    """
    cv = parse_censored_value(value, non_negative=non_negative)

    if not cv.is_quantitative:
        ref_qual = parse_censored_value(ref_text, non_negative=non_negative) if ref_text.strip() else None
        if cv.qualitative_polarity == "NEGATIVE":
            if ref_qual and ref_qual.qualitative_polarity == "POSITIVE":
                return "ABNORMAL"
            return "NORMAL"
        if cv.qualitative_polarity in ("POSITIVE", "BORDERLINE"):
            if ref_qual and ref_qual.qualitative_polarity == "POSITIVE":
                return "NORMAL"
            return "ABNORMAL"
        return "UNKNOWN"

    r_low, r_low_inc, r_high, r_high_inc = parse_reference_interval(
        ref_low, ref_high, ref_text=ref_text, non_negative=non_negative
    )
    if r_low is None and r_high is None:
        return "UNKNOWN"

    if r_low is not None and _strictly_less(cv.upper, cv.upper_inclusive, r_low, r_low_inc):
        return "LOW"

    if r_high is not None and _strictly_less(r_high, r_high_inc, cv.lower, cv.lower_inclusive):
        return "HIGH"

    if _within_lower(cv.lower, cv.lower_inclusive, r_low, r_low_inc) and _within_upper(
        cv.upper, cv.upper_inclusive, r_high, r_high_inc
    ):
        return "NORMAL"

    return "INDETERMINATE"


def compare_censored(
    prev: Any, curr: Any, *, non_negative: bool = True
) -> Literal["UP", "DOWN", "FLAT", "INDETERMINATE"]:
    """Compare two CensoredValues using strict interval ordering.

    - 'UP': every possible value in `prev` is strictly less than every possible value in `curr`
    - 'DOWN': every possible value in `prev` is strictly greater than every possible value in `curr`
    - 'FLAT': both are exact and numerically equal
    - 'INDETERMINATE': intervals overlap (e.g., '<0.5' vs '<1.0', '<=0.5' vs '0.5', qualitative)
    """
    p = parse_censored_value(prev, non_negative=non_negative)
    c = parse_censored_value(curr, non_negative=non_negative)

    if not p.is_quantitative or not c.is_quantitative:
        return "INDETERMINATE"

    if p.is_exact and c.is_exact and p.value == c.value:
        return "FLAT"

    if _strictly_less(p.upper, p.upper_inclusive, c.lower, c.lower_inclusive):
        return "UP"

    if _strictly_less(c.upper, c.upper_inclusive, p.lower, p.lower_inclusive):
        return "DOWN"

    return "INDETERMINATE"
