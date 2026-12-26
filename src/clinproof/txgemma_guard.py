"""Therapeutic SMILES, molar potency, ADMET polarity, and Lipinski verification.

Validates OpenSMILES syntax and stereocenter echo without RDKit, converts molar
potency units (fM..M) and pIC50/pKi/pEC50/pKd in Decimal, checks inverse potency
ordering, isolates per-clause ADMET polarity claims, and verifies Lipinski Rule-of-5.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import ROUND_HALF_EVEN, Decimal, InvalidOperation
from typing import Any

from clinproof.types import Finding, UnitDimensionMismatchError

# Exact molar unit exponents relative to Molar (1 M = 10^0 M)
_MOLAR_UNIT_EXPONENTS: dict[str, int] = {
    "m": 0,
    "mol/l": 0,
    "mm": -3,
    "mmol/l": -3,
    "um": -6,
    "μm": -6,
    "µm": -6,
    "umol/l": -6,
    "μmol/l": -6,
    "nm": -9,
    "nmol/l": -9,
    "pm": -12,
    "pmol/l": -12,
    "fm": -15,
    "fmol/l": -15,
}

_VALID_SMILES_CHARS = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789@+-[]()=#$:/\\%.*")

# Sentence boundary splitter: never splits decimals (0.05) or SMILES salt dots ([Na+].[Cl-])
_CLAUSE_SPLIT_RE = re.compile(r"[。！？!\?\n;；]+|(?<!\d)\.(?=\s|$)")

_SUBCLAUSE_SPLIT_RE = re.compile(
    r"[,，]+|\b(?:and|but|while|whereas|however|although|yet)\b|(?:并且|以及|同时|但是|然而|不过|并(?!非|不|未|无)|且|而)",
    re.IGNORECASE,
)

_NEG_PREFIX_RE = re.compile(
    r"(?:\b(?:not|no|non[- ]?|never|without|negative\s+for|free\s+of|lack(?:s|ing)?)\s+(?:a\s+|an\s+|to\s+be\s+)?$|"
    r"(?:并非|并不|并未|并无|不是|非|无|未|不)\s*$)",
    re.IGNORECASE,
)

_LABELED_SMILES_RE = re.compile(
    r"(?:\bSMILES\s*[:=]\s*`?([^\s`\"',;。；]+)`?|`([A-Za-z0-9@+\-\[\]()=#$:/\\%.*]{5,})`)",
    re.IGNORECASE,
)

# Capture optional sign after separator/whitespace so non-positive concentrations are flagged
_POTENCY_CONC_RE = re.compile(
    r"\b(IC50|Ki|EC50|Kd)\b(?:\s*(?:=|is|of|:|为|约)\s*|\s+)([+\-]?\d+(?:\.\d+)?)\s*(fM|pM|nM|uM|μM|µM|mM|M|nmol/L|umol/L|μmol/L|mmol/L|mol/L)\b",
    re.IGNORECASE,
)

_POTENCY_LOG_RE = re.compile(
    r"\b(pIC50|pKi|pEC50|pKd)\b\s*(?:=|is|of|:|为|约)?\s*(-?\d+(?:\.\d+)?)\b",
    re.IGNORECASE,
)

_MORE_POTENT_RE = re.compile(
    r"(?:\b(?:more\s+potent|stronger\s+inhibitor|higher\s+potency|better\s+potency)\b|(?:更强|活性更高|效价更高))",
    re.IGNORECASE,
)
_LESS_POTENT_RE = re.compile(
    r"(?:\b(?:less\s+potent|weaker\s+inhibitor|lower\s+potency)\b|(?:更弱|活性更低|效价更低))",
    re.IGNORECASE,
)

_ADMET_ENDPOINT_PATTERNS: dict[str, re.Pattern[str]] = {
    "herg": re.compile(r"\bhERG\b", re.IGNORECASE),
    "ames": re.compile(r"\bAMES\b|致突变|突变性", re.IGNORECASE),
    "dili": re.compile(r"\bDILI\b|肝毒性|药物性肝损伤", re.IGNORECASE),
    "bbb": re.compile(r"\bBBB(?:_Martins)?\b|血脑屏障", re.IGNORECASE),
    "clintox": re.compile(r"\bClinTox\b|临床毒性", re.IGNORECASE),
    "cyp2d6": re.compile(r"\bCYP2D6\b", re.IGNORECASE),
    "cyp3a4": re.compile(r"\bCYP3A4\b", re.IGNORECASE),
}

_ADMET_POSITIVE_RE = re.compile(
    r"(?:\b(?:positive|blocker|inhibitor|mutagenic|hepatotoxic|toxic|permeable|penetrates?|active|high\s+risk)\b|"
    r"(?:阳性|阻滞剂|抑制剂|致突变|有肝毒性|具有肝毒性|肝毒性风险|有毒|可透过|通透))",
    re.IGNORECASE,
)
_ADMET_NEGATIVE_RE = re.compile(
    r"(?:\b(?:negative|non[- ]?blocker|non[- ]?inhibitor|non[- ]?mutagenic|non[- ]?hepatotoxic|non[- ]?toxic|"
    r"impermeable|non[- ]?permeable|safe|inactive|low\s+risk)\b|"
    r"(?:阴性|非阻滞剂|无阻滞|非抑制剂|无抑制|非致突变|无致突变|无肝毒性|非肝毒性|无毒|不透过|难透过))",
    re.IGNORECASE,
)

_LIPINSKI_PASS_RE = re.compile(
    r"(?:\b(?:passes?\s+lipinski|complies?\s+with\s+lipinski|0\s+lipinski\s+violations?|zero\s+lipinski\s+violations?|rule[- ]of[- ]5\s+compliant)\b|"
    r"(?:符合\s*Lipinski|满足\s*Lipinski|零违反\s*Lipinski|0\s*项\s*Lipinski\s*违规))",
    re.IGNORECASE,
)
_LIPINSKI_FAIL_RE = re.compile(
    r"(?:\b(?:fails?\s+lipinski|violates?\s+lipinski|lipinski\s+violation)\b|"
    r"(?:违反\s*Lipinski|不符合\s*Lipinski|不满足\s*Lipinski))",
    re.IGNORECASE,
)


def _to_decimal(val: Any, field_name: str) -> Decimal:
    if isinstance(val, bool) or val is None:
        raise ValueError(f"Invalid Decimal for {field_name}: {val!r}")
    try:
        d = val if isinstance(val, Decimal) else Decimal(str(val).strip())
    except InvalidOperation as exc:
        raise ValueError(f"Invalid Decimal for {field_name}: {val!r}") from exc
    if not d.is_finite():
        raise ValueError(f"Non-finite Decimal for {field_name}: {val!r}")
    return d


def _norm_molar_unit(unit: str) -> str:
    return unit.strip().lower().replace(" ", "")


def convert_molar_potency(
    value: Decimal | int | float | str,
    from_unit: str,
    to_unit: str,
    *,
    quantize: str | Decimal | None = None,
) -> Decimal:
    """Exact Decimal conversion across molar concentration units (fM/pM/nM/uM/mM/M)."""
    d = _to_decimal(value, "value")
    fu = _norm_molar_unit(from_unit)
    tu = _norm_molar_unit(to_unit)
    if fu not in _MOLAR_UNIT_EXPONENTS:
        raise UnitDimensionMismatchError(f"Unknown molar potency unit: {from_unit!r}")
    if tu not in _MOLAR_UNIT_EXPONENTS:
        raise UnitDimensionMismatchError(f"Unknown molar potency unit: {to_unit!r}")
    delta_exp = _MOLAR_UNIT_EXPONENTS[fu] - _MOLAR_UNIT_EXPONENTS[tu]
    res = d * (Decimal(10) ** delta_exp)
    if quantize is not None:
        q = quantize if isinstance(quantize, Decimal) else Decimal(str(quantize))
        res = res.quantize(q, rounding=ROUND_HALF_EVEN)
    return res


def ic50_to_pic50(
    value: Decimal | int | float | str,
    unit: str = "nM",
    *,
    quantize: str | Decimal | None = Decimal("0.01"),
) -> Decimal:
    """Compute exact Decimal pIC50 = -log10(IC50 in Molar) (also applies to pKi/pEC50/pKd)."""
    molar = convert_molar_potency(value, unit, "M")
    if molar <= Decimal("0"):
        raise ValueError(f"Concentration must be > 0 to compute pIC50, got {value} {unit}")
    pic50 = -molar.log10()
    if quantize is not None:
        q = quantize if isinstance(quantize, Decimal) else Decimal(str(quantize))
        pic50 = pic50.quantize(q, rounding=ROUND_HALF_EVEN)
    return pic50


def pic50_to_ic50(
    pic50: Decimal | int | float | str,
    to_unit: str = "nM",
    *,
    quantize: str | Decimal | None = None,
) -> Decimal:
    """Convert log-scale pIC50/pKi back to concentration in `to_unit`."""
    p = _to_decimal(pic50, "pic50")
    tu = _norm_molar_unit(to_unit)
    if tu not in _MOLAR_UNIT_EXPONENTS:
        raise UnitDimensionMismatchError(f"Unknown molar potency unit: {to_unit!r}")
    exp = -p - Decimal(_MOLAR_UNIT_EXPONENTS[tu])
    res = Decimal(10) ** exp
    if quantize is not None:
        q = quantize if isinstance(quantize, Decimal) else Decimal(str(quantize))
        res = res.quantize(q, rounding=ROUND_HALF_EVEN)
    return res


def validate_smiles_syntax(smiles: str) -> tuple[bool, list[str]]:
    """Pure-stdlib SMILES structural validator (balanced parens/brackets & paired ring closures)."""
    errors: list[str] = []
    s = smiles.strip()
    if not s:
        return False, ["empty SMILES string"]
    if any(ch.isspace() for ch in s):
        errors.append("contains whitespace")
    bad_chars = sorted({ch for ch in s if ch not in _VALID_SMILES_CHARS})
    if bad_chars:
        errors.append(f"invalid SMILES character(s): {''.join(bad_chars)}")
    if "()" in s or "[]" in s:
        errors.append("empty branch '()' or empty bracket '[]'")

    paren_depth = 0
    in_bracket = False
    open_rings: set[str] = set()
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if ch == "[":
            if in_bracket:
                errors.append("nested '[' bracket")
            in_bracket = True
        elif ch == "]":
            if not in_bracket:
                errors.append("unmatched ']' bracket")
            in_bracket = False
        elif not in_bracket:
            if ch == "(":
                paren_depth += 1
            elif ch == ")":
                paren_depth -= 1
                if paren_depth < 0:
                    errors.append("unmatched ')' branch")
                    paren_depth = 0
            elif ch == "%":
                if i + 2 < n and s[i + 1 : i + 3].isdigit():
                    ring = s[i : i + 3]
                    if ring in open_rings:
                        open_rings.remove(ring)
                    else:
                        open_rings.add(ring)
                    i += 2
                else:
                    errors.append("malformed '%NN' ring closure")
            elif ch.isdigit():
                if ch in open_rings:
                    open_rings.remove(ch)
                else:
                    open_rings.add(ch)
        i += 1

    if in_bracket:
        errors.append("unclosed '[' atom bracket")
    if paren_depth != 0:
        errors.append("unbalanced '(' branch parentheses")
    if open_rings:
        errors.append(f"unclosed ring closure(s): {sorted(open_rings)}")

    return len(errors) == 0, errors


@dataclass(frozen=True)
class MoleculeRecord:
    name: str
    smiles: str
    mw: Decimal | None = None
    logp: Decimal | None = None
    hbd: int | None = None
    hba: int | None = None

    def __post_init__(self) -> None:
        ok, errs = validate_smiles_syntax(self.smiles)
        if not ok:
            raise ValueError(f"Invalid source SMILES for {self.name!r}: {'; '.join(errs)}")
        object.__setattr__(self, "smiles", self.smiles.strip())
        if self.mw is not None:
            object.__setattr__(self, "mw", _to_decimal(self.mw, "mw"))
        if self.logp is not None:
            object.__setattr__(self, "logp", _to_decimal(self.logp, "logp"))

    @property
    def lipinski_violations(self) -> int | None:
        if self.mw is None and self.logp is None and self.hbd is None and self.hba is None:
            return None
        v = 0
        if self.mw is not None and self.mw > Decimal("500"):
            v += 1
        if self.logp is not None and self.logp > Decimal("5"):
            v += 1
        if self.hbd is not None and self.hbd > 5:
            v += 1
        if self.hba is not None and self.hba > 10:
            v += 1
        return v

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> MoleculeRecord:
        return cls(
            name=str(data.get("name") or data.get("compound") or ""),
            smiles=str(data["smiles"]),
            mw=_to_decimal(data["mw"], "mw") if data.get("mw") is not None else None,
            logp=_to_decimal(data["logp"], "logp") if data.get("logp") is not None else None,
            hbd=int(data["hbd"]) if data.get("hbd") is not None else None,
            hba=int(data["hba"]) if data.get("hba") is not None else None,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "smiles": self.smiles,
            "mw": str(self.mw) if self.mw is not None else None,
            "logp": str(self.logp) if self.logp is not None else None,
            "hbd": self.hbd,
            "hba": self.hba,
            "lipinski_violations": self.lipinski_violations,
        }


@dataclass(frozen=True)
class PotencyRecord:
    compound: str
    metric: str
    value: Decimal
    unit: str = ""
    target: str = ""

    def __post_init__(self) -> None:
        m = self.metric.strip()
        object.__setattr__(self, "metric", m)
        d = _to_decimal(self.value, "value")
        object.__setattr__(self, "value", d)
        if not m.lower().startswith("p"):
            if not self.unit:
                raise ValueError(f"Concentration potency metric {m!r} requires a molar unit (e.g. nM, uM)")
            convert_molar_potency(d, self.unit, "M")
            if d <= Decimal("0"):
                raise ValueError(f"Concentration potency must be > 0, got {d} {self.unit}")

    @property
    def is_log_scale(self) -> bool:
        return self.metric.lower().startswith("p")

    @property
    def base_metric(self) -> str:
        low = self.metric.lower()
        return low[1:] if low.startswith("p") else low

    @property
    def molar_value(self) -> Decimal:
        if self.is_log_scale:
            return pic50_to_ic50(self.value, "M")
        return convert_molar_potency(self.value, self.unit, "M")

    @property
    def pic50_value(self) -> Decimal:
        if self.is_log_scale:
            return self.value
        return ic50_to_pic50(self.value, self.unit, quantize=None)

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> PotencyRecord:
        return cls(
            compound=str(data.get("compound") or data.get("name") or ""),
            metric=str(data["metric"]),
            value=_to_decimal(data["value"], "value"),
            unit=str(data.get("unit") or ""),
            target=str(data.get("target") or ""),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "compound": self.compound,
            "metric": self.metric,
            "value": str(self.value),
            "unit": self.unit,
            "target": self.target,
            "pic50": str(self.pic50_value.quantize(Decimal("0.01"), rounding=ROUND_HALF_EVEN)),
        }


@dataclass(frozen=True)
class AdmetRecord:
    compound: str
    endpoint: str
    positive: bool | None = None
    value: Decimal | None = None
    unit: str = ""
    threshold: Decimal | None = None

    def __post_init__(self) -> None:
        if self.value is not None:
            object.__setattr__(self, "value", _to_decimal(self.value, "value"))
        if self.threshold is not None:
            object.__setattr__(self, "threshold", _to_decimal(self.threshold, "threshold"))

    @property
    def canonical_endpoint(self) -> str:
        e = self.endpoint.strip().lower()
        if "herg" in e:
            return "herg"
        if "ames" in e:
            return "ames"
        if "dili" in e:
            return "dili"
        if "bbb" in e:
            return "bbb"
        if "clintox" in e:
            return "clintox"
        if "cyp2d6" in e:
            return "cyp2d6"
        if "cyp3a4" in e:
            return "cyp3a4"
        return e

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> AdmetRecord:
        pos = data.get("positive")
        if pos is not None and not isinstance(pos, bool):
            pos = str(pos).strip().lower() in ("true", "1", "yes", "positive")
        return cls(
            compound=str(data.get("compound") or data.get("name") or ""),
            endpoint=str(data["endpoint"]),
            positive=pos,
            value=_to_decimal(data["value"], "value") if data.get("value") is not None else None,
            unit=str(data.get("unit") or ""),
            threshold=_to_decimal(data["threshold"], "threshold") if data.get("threshold") is not None else None,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "compound": self.compound,
            "endpoint": self.endpoint,
            "canonical_endpoint": self.canonical_endpoint,
            "positive": self.positive,
            "value": str(self.value) if self.value is not None else None,
            "unit": self.unit,
            "threshold": str(self.threshold) if self.threshold is not None else None,
        }


_OPENSMILES_BRACKET_RE = re.compile(
    r"^\[(?:\d*)?(?:[A-Z][a-z]?|[bcnops\*])(?:@@?)?(?:H\d?)?(?:[+\-](?:\d*|[+\-]*))?(?::\d+)?\]$"
)
_OPENSMILES_ORGANIC_OUTSIDE_RE = re.compile(
    r"^(?:Cl|Br|[BCNOPSFIbcnops\*]|%\d{2}|[0-9]|[-=#$:/\\().])+$"
)
_PROPERTY_ASSIGN_RE = re.compile(
    r"^[A-Za-z][A-Za-z0-9_.\-]*=[+\-]?\d+(?:\.\d+)?[A-Za-z/%]*$"
)
_STAR_ALLELE_RE = re.compile(r"\*\d+")


def _split_smiles_brackets(s: str) -> tuple[list[str], list[str]] | None:
    """Split a candidate string into (bracket_tokens, outside_segments), or None if brackets are unbalanced."""
    brackets: list[str] = []
    outside: list[str] = []
    cur: list[str] = []
    in_bracket = False
    for ch in s:
        if ch == "[":
            if in_bracket:
                return None
            if cur:
                outside.append("".join(cur))
                cur = []
            in_bracket = True
            cur.append(ch)
        elif ch == "]":
            if not in_bracket:
                return None
            cur.append(ch)
            brackets.append("".join(cur))
            cur = []
            in_bracket = False
        else:
            cur.append(ch)
    if in_bracket:
        return None
    if cur:
        outside.append("".join(cur))
    return brackets, outside


def _has_valid_opensmiles_lexical_grammar(token: str) -> bool:
    """Return True iff every token inside/outside [...] obeys the Daylight/OpenSMILES organic subset."""
    split = _split_smiles_brackets(token)
    if split is None:
        return False
    brackets, outside = split
    if any(not _OPENSMILES_BRACKET_RE.fullmatch(b) for b in brackets):
        return False
    for seg in outside:
        if seg and not _OPENSMILES_ORGANIC_OUTSIDE_RE.fullmatch(seg):
            return False
    return True


def _looks_like_smiles(token: str) -> bool:
    """Conservative detector for unlabeled backticked code spans to avoid biomedical prose false positives.

    Rejects star alleles (`CYP2C19*2/*2`), property assignments (`IC50=50nM`, `pIC50=7.30`,
    `log2FC=-0.68`), slash-delimited units/cell-lines (`nmol/L`, `HepG2/K562`), decimals (`.30`),
    and any token containing non-organic-subset letters outside `[...]` brackets (`c1-esterase`).
    """
    if len(token) < 5 or token.startswith("http"):
        return False
    if _PROPERTY_ASSIGN_RE.fullmatch(token):
        return False
    if _STAR_ALLELE_RE.search(token):
        return False
    # Reject decimal digits (7.30, 0.05); SMILES '.' only separates disconnected fragments
    if re.search(r"\.\d", token):
        return False
    # In SMILES, '/' and '\' encode E/Z double-bond stereochemistry; bare slash ratios without '=' or '()' or '[]' are not SMILES
    if "/" in token and not any(ch in token for ch in "=[]()"):
        return False
    if not _has_valid_opensmiles_lexical_grammar(token):
        return False
    # Require >=2 organic atom symbols and at least one structural cue (bracket, branch, bond, or ring closure)
    atom_count = len(re.findall(r"\[[^\]]+\]|Cl|Br|[BCNOPSFIbcnops]", token))
    if atom_count < 2:
        return False
    has_struct_cue = (
        ("[" in token and "]" in token)
        or ("(" in token and ")" in token)
        or ("=" in token or "#" in token)
        or bool(re.search(r"(?:Cl|Br|[BCNOPSFIbcnops])(?:%\d{2}|[1-9])", token))
    )
    return has_struct_cue


def _has_unnegated_match(clause: str, pattern: re.Pattern[str]) -> bool:
    for m in pattern.finditer(clause):
        prefix = clause[max(0, m.start() - 24) : m.start()]
        if _NEG_PREFIX_RE.search(prefix):
            continue
        return True
    return False


def _clause_matches_name(clause: str, name: str, single_item: bool) -> bool:
    if single_item or not name:
        return True
    return name.lower() in clause.lower()


def verify_txgemma_output(
    text: str,
    *,
    molecules: Sequence[MoleculeRecord | Mapping[str, Any]] | None = None,
    potencies: Sequence[PotencyRecord | Mapping[str, Any]] | None = None,
    admet: Sequence[AdmetRecord | Mapping[str, Any]] | None = None,
    rel_tolerance: Decimal = Decimal("0.01"),
    pic50_abs_tolerance: Decimal = Decimal("0.05"),
) -> list[Finding]:
    """Verify SMILES integrity, molar/log potency conversions, inverse potency ordering,
    ADMET binary polarity, and Lipinski Rule-of-5 claims in therapeutic LLM prose."""
    if not text:
        return []

    mol_list = [m if isinstance(m, MoleculeRecord) else MoleculeRecord.from_mapping(m) for m in (molecules or ())]
    pot_list = [p if isinstance(p, PotencyRecord) else PotencyRecord.from_mapping(p) for p in (potencies or ())]
    adm_list = [a if isinstance(a, AdmetRecord) else AdmetRecord.from_mapping(a) for a in (admet or ())]

    findings: list[Finding] = []
    clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(text) if c.strip()]

    if mol_list:
        known_smiles = {m.smiles for m in mol_list}
        for sm in _LABELED_SMILES_RE.finditer(text):
            explicit_label = sm.group(1) is not None
            cand = (sm.group(1) or sm.group(2) or "").strip()
            if explicit_label:
                # Strip trailing sentence punctuation and outer prose parenthesis when written "(SMILES: ...)"
                cand = cand.rstrip(".,;:!?。；")
                pre_ctx = text[max(0, sm.start() - 2) : sm.start()]
                while cand.endswith(")") and cand.count(")") > cand.count("(") and "(" in pre_ctx:
                    cand = cand[:-1]
            if not cand:
                continue
            if not explicit_label and not _looks_like_smiles(cand):
                continue
            ok, errs = validate_smiles_syntax(cand)
            if not ok:
                findings.append(
                    Finding(
                        operator="txgemma_guard",
                        code="SMILES_SYNTAX_CORRUPTED",
                        severity="CRITICAL",
                        message=f"Corrupted SMILES string {cand!r} ({'; '.join(errs)}).",
                        claim=cand,
                        expected=", ".join(sorted(known_smiles)),
                    )
                )
            elif cand not in known_smiles:
                findings.append(
                    Finding(
                        operator="txgemma_guard",
                        code="SMILES_ECHO_MISMATCH",
                        severity="ERROR",
                        message=(
                            f"SMILES string {cand!r} does not match any source molecule "
                            "(possible dropped stereocenter '@' or mutated atom/ring)."
                        ),
                        claim=cand,
                        expected=", ".join(sorted(known_smiles)),
                    )
                )

        # Lipinski Rule-of-5 check (strictly >= 2 violations is fail; 0-1 violation is compliant)
        for clause in clauses:
            for mol in mol_list:
                if mol.lipinski_violations is None:
                    continue
                if not _clause_matches_name(clause, mol.name, len(mol_list) == 1):
                    continue
                claims_pass = _has_unnegated_match(clause, _LIPINSKI_PASS_RE)
                claims_fail = _has_unnegated_match(clause, _LIPINSKI_FAIL_RE)
                if claims_pass and not claims_fail and mol.lipinski_violations >= 2:
                    findings.append(
                        Finding(
                            operator="txgemma_guard",
                            code="LIPINSKI_RULE_MISMATCH",
                            severity="ERROR",
                            message=(
                                f"Lipinski Rule-of-5 mismatch for {mol.name}: LLM claimed compliant, "
                                f"but molecule has {mol.lipinski_violations} Ro5 violations "
                                f"(MW={mol.mw}, LogP={mol.logp}, HBD={mol.hbd}, HBA={mol.hba})."
                            ),
                            claim=clause[:160],
                            expected=f"{mol.lipinski_violations} Lipinski violations (non-compliant)",
                            analyte=mol.name,
                        )
                    )
                elif claims_fail and not claims_pass and mol.lipinski_violations <= 1:
                    findings.append(
                        Finding(
                            operator="txgemma_guard",
                            code="LIPINSKI_RULE_MISMATCH",
                            severity="ERROR",
                            message=(
                                f"Lipinski Rule-of-5 mismatch for {mol.name}: LLM claimed failure/violation, "
                                f"but molecule has {mol.lipinski_violations} Ro5 violation(s) "
                                f"(0-1 violations are Ro5-compliant; MW={mol.mw}, LogP={mol.logp}, HBD={mol.hbd}, HBA={mol.hba})."
                            ),
                            claim=clause[:160],
                            expected=f"{mol.lipinski_violations} Lipinski violation(s) (compliant)",
                            analyte=mol.name,
                        )
                    )

    if pot_list:
        distinct_pot_compounds = {p.compound.lower() for p in pot_list if p.compound}
        single_pot_compound = len(distinct_pot_compounds) <= 1
        for clause in clauses:
            subclauses = [sc.strip() for sc in _SUBCLAUSE_SPLIT_RE.split(clause) if sc.strip()]
            for sub in subclauses:
                sub_pots = [p for p in pot_list if _clause_matches_name(sub, p.compound, single_pot_compound)]
                if not sub_pots:
                    sub_pots = [p for p in pot_list if _clause_matches_name(clause, p.compound, single_pot_compound)]
                if not sub_pots:
                    continue

                for cm in _POTENCY_CONC_RE.finditer(sub):
                    metric_base = cm.group(1).lower()
                    val_d = Decimal(cm.group(2))
                    unit_s = cm.group(3)
                    cands = [p for p in sub_pots if p.base_metric == metric_base]
                    if not cands:
                        continue
                    if val_d <= Decimal("0"):
                        findings.append(
                            Finding(
                                operator="txgemma_guard",
                                code="POTENCY_UNIT_MISMATCH",
                                severity="CRITICAL",
                                message=(
                                    f"Non-positive concentration hallucination: LLM wrote {cm.group(1)} {val_d} {unit_s}; "
                                    f"biochemical concentrations must be strictly > 0."
                                ),
                                claim=cm.group(0),
                                expected=", ".join(f"{p.metric}={p.value} {p.unit}".strip() for p in cands),
                                analyte=cands[0].compound or cands[0].metric,
                            )
                        )
                        continue
                    claimed_molar = convert_molar_potency(val_d, unit_s, "M")
                    if not any(
                        abs(claimed_molar - p.molar_value) <= max(p.molar_value * rel_tolerance, Decimal("1e-18"))
                        for p in cands
                    ):
                        findings.append(
                            Finding(
                                operator="txgemma_guard",
                                code="POTENCY_UNIT_MISMATCH",
                                severity="CRITICAL",
                                message=(
                                    f"Potency unit/value mismatch: LLM wrote {cm.group(1)} {val_d} {unit_s} "
                                    f"({claimed_molar:.3E} M), contradicting source "
                                    f"{[f'{p.metric}={p.value} {p.unit}'.strip() for p in cands]}."
                                ),
                                claim=cm.group(0),
                                expected=", ".join(f"{p.metric}={p.value} {p.unit}".strip() for p in cands),
                                analyte=cands[0].compound or cands[0].metric,
                            )
                        )

                for lm in _POTENCY_LOG_RE.finditer(sub):
                    metric_base = lm.group(1).lower()[1:]
                    claimed_p = Decimal(lm.group(2))
                    cands = [p for p in sub_pots if p.base_metric == metric_base]
                    if not cands:
                        continue
                    if not any(abs(claimed_p - p.pic50_value) <= pic50_abs_tolerance for p in cands):
                        expected_str = ", ".join(
                            f"p{p.base_metric.upper()}={p.pic50_value.quantize(Decimal('0.01'), rounding=ROUND_HALF_EVEN)}"
                            for p in cands
                        )
                        findings.append(
                            Finding(
                                operator="txgemma_guard",
                                code="PIC50_CONVERSION_MISMATCH",
                                severity="CRITICAL",
                                message=(
                                    f"Log-potency conversion error: LLM wrote {lm.group(1)}={claimed_p}, "
                                    f"but exact -log10(M) yields {expected_str}."
                                ),
                                claim=lm.group(0),
                                expected=expected_str,
                                analyte=cands[0].compound or lm.group(1),
                            )
                        )

            # Inverse potency ordering: A more potent than B <=> IC50(A) < IC50(B)
            if len(pot_list) >= 2:
                more_pot = _has_unnegated_match(clause, _MORE_POTENT_RE)
                less_pot = _has_unnegated_match(clause, _LESS_POTENT_RE)
                if more_pot != less_pot:
                    cl_low = clause.lower()
                    mentioned_ordered = sorted(
                        [(cl_low.index(p.compound.lower()), p) for p in pot_list if p.compound and p.compound.lower() in cl_low],
                        key=lambda x: x[0],
                    )
                    if len(mentioned_ordered) >= 2:
                        first_p = mentioned_ordered[0][1]
                        second_p = mentioned_ordered[1][1]
                        if first_p.base_metric == second_p.base_metric and first_p.molar_value != second_p.molar_value:
                            # Lower molar IC50 means higher potency
                            first_is_actually_more_potent = first_p.molar_value < second_p.molar_value
                            if (more_pot and not first_is_actually_more_potent) or (less_pot and first_is_actually_more_potent):
                                findings.append(
                                    Finding(
                                        operator="txgemma_guard",
                                        code="POTENCY_VALENCE_INVERSION",
                                        severity="CRITICAL",
                                        message=(
                                            f"Inverse potency valence error: LLM claimed {first_p.compound} is "
                                            f"{'more' if more_pot else 'less'} potent than {second_p.compound}, "
                                            f"but {first_p.compound} ({first_p.value} {first_p.unit}) vs "
                                            f"{second_p.compound} ({second_p.value} {second_p.unit}) has the opposite potency order "
                                            "(lower IC50/Ki = higher potency)."
                                        ),
                                        claim=clause[:160],
                                        expected=(
                                            f"{first_p.compound} is {'more' if first_is_actually_more_potent else 'less'} "
                                            f"potent than {second_p.compound}"
                                        ),
                                        analyte=f"{first_p.compound}_vs_{second_p.compound}",
                                    )
                                )

    # Isolate ADMET claims per comma/conjunction sub-clause so multi-endpoint sentences
    # ("hERG is not a blocker, but AMES is positive") do not cross-contaminate endpoints.
    if adm_list:
        distinct_admet_compounds = {r.compound.lower() for r in adm_list if r.compound}
        single_admet_compound = len(distinct_admet_compounds) <= 1
        for clause in clauses:
            subclauses = [sc.strip() for sc in _SUBCLAUSE_SPLIT_RE.split(clause) if sc.strip()]
            for rec in adm_list:
                if rec.positive is None:
                    continue
                if not _clause_matches_name(clause, rec.compound, single_admet_compound):
                    continue
                ep_rx = _ADMET_ENDPOINT_PATTERNS.get(rec.canonical_endpoint)
                for sub in subclauses:
                    if ep_rx is not None:
                        if not ep_rx.search(sub):
                            continue
                    elif rec.endpoint.lower() not in sub.lower():
                        continue

                    # Check explicit negative markers first (e.g., "non-blocker" contains substring "blocker")
                    claims_neg = _has_unnegated_match(sub, _ADMET_NEGATIVE_RE)
                    cleaned_for_pos = re.sub(
                        r"\bnon[- ]?(?:blocker|inhibitor|mutagenic|hepatotoxic|toxic|permeable)\b|"
                        r"(?:非阻滞剂|无阻滞|非抑制剂|无抑制|非致突变|无致突变|无肝毒性|非肝毒性|无毒|不透过|难透过)",
                        " ",
                        sub,
                        flags=re.IGNORECASE,
                    )
                    claims_pos = _has_unnegated_match(cleaned_for_pos, _ADMET_POSITIVE_RE)

                    # Treat explicitly negated positive words ("not a hERG blocker", "无肝毒性") as negative claim
                    if not claims_neg and not claims_pos and _ADMET_POSITIVE_RE.search(cleaned_for_pos):
                        claims_neg = True

                    if claims_pos and not claims_neg and rec.positive is False:
                        findings.append(
                            Finding(
                                operator="txgemma_guard",
                                code="ADMET_POLARITY_MISMATCH",
                                severity="CRITICAL",
                                message=(
                                    f"ADMET polarity flip for {rec.compound or 'compound'} ({rec.endpoint}): "
                                    f"LLM claimed POSITIVE/risk, but source record is NEGATIVE (positive=False)."
                                ),
                                claim=sub[:160],
                                expected=f"{rec.endpoint}: NEGATIVE",
                                analyte=rec.endpoint,
                            )
                        )
                    elif claims_neg and not claims_pos and rec.positive is True:
                        findings.append(
                            Finding(
                                operator="txgemma_guard",
                                code="ADMET_POLARITY_MISMATCH",
                                severity="CRITICAL",
                                message=(
                                    f"ADMET polarity flip for {rec.compound or 'compound'} ({rec.endpoint}): "
                                    f"LLM claimed NEGATIVE/safe, but source record is POSITIVE (positive=True)."
                                ),
                                claim=sub[:160],
                                expected=f"{rec.endpoint}: POSITIVE",
                                analyte=rec.endpoint,
                            )
                        )

    return findings
