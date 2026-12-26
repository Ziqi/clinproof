"""Genomic variant, AlphaMissense, and AlphaGenome regulatory score verification.

Checks GRCh38 vs GRCh37/hg19 build consistency (AlphaGenome trains on GRCh38),
1-based VCF vs 0-based BED coordinate off-by-one shifts, REF>ALT allele polarity,
AlphaMissense [0, 0.34) / [0.34, 0.564] / (0.564, 1.0] cutoffs, and AlphaGenome v2
signed (DIFF_*, GENE_MASK_LFC) vs unsigned (L2_DIFF, L2_DIFF_LOG1P, ACTIVE_*) scorers.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any, Literal

from clinproof.types import Finding

AlphaMissenseClass = Literal["LIKELY_BENIGN", "AMBIGUOUS", "LIKELY_PATHOGENIC"]
CoordSystem = Literal["1-based", "0-based"]

# Published AlphaMissense calibration boundaries (Cheng et al., Science 2023)
ALPHAMISSENSE_BENIGN_MAX = Decimal("0.34")
ALPHAMISSENSE_PATHOGENIC_MIN = Decimal("0.564")

_VALID_IUPAC_DNA = frozenset("ACGTN")

# google-deepmind/alphagenome models/v2/variant_scorers.py aggregation and scorer enums
SIGNED_AGGREGATIONS = frozenset({
    "DIFF_MEAN",
    "DIFF_SUM",
    "DIFF_SUM_LOG2",
    "DIFF_LOG2_SUM",
    "LOG2FC",
    "GENE_MASK_LFC",
})
UNSIGNED_AGGREGATIONS = frozenset({
    "L2_DIFF",
    "L2_DIFF_LOG1P",
    "ACTIVE_MEAN",
    "ACTIVE_SUM",
    "GENE_MASK_ACTIVE",
})
KNOWN_ALPHAGENOME_SCORERS = frozenset({
    "CENTER_MASK",
    "CONTACT_MAP",
    "GENE_MASK_LFC",
    "GENE_MASK_ACTIVE",
    "GENE_MASK_SPLICING",
    "METHYLATION",
    "PA_QTL",
    "SPLICE_JUNCTION",
    "CHORUS_VARIANT",
})

# Sentence boundary splitter: never splits decimals (0.85) or HGVS notation (p.Ala12Val, c.123A>G)
_CLAUSE_SPLIT_RE = re.compile(
    r"[。！？!\?\n;；]+|(?<!\d)\.(?=\s|$)",
)

_NEG_PREFIX_RE = re.compile(
    r"(?:\b(?:not|no|never|neither|without|non[- ]?|unlike|instead\s+of|rather\s+than)\s+"
    r"(?:(?:GRCh37|GRCh38|hg19|hg38)\s*(?:/|\bor\b|\bnor\b|\band\b|,)\s*)?$|"
    r"(?:并非|并不|并未|并无|不是|非|无|未|不)\s*(?:(?:GRCh37|GRCh38|hg19|hg38)\s*(?:/|或|和|、)\s*)?$)",
    re.IGNORECASE,
)

_BUILD_38_RE = re.compile(r"\b(?:GRCh38|hg38)\b", re.IGNORECASE)
_BUILD_37_RE = re.compile(r"\b(?:GRCh37|hg19)\b", re.IGNORECASE)

_COORD_RE = re.compile(
    r"\b(?:chr)?([0-9]{1,2}|[XYM]|MT)\s*:\s*([0-9][0-9,]{2,})(?:\s*[-–]\s*([0-9][0-9,]{2,}))?",
    re.IGNORECASE,
)

_ALLELE_CHANGE_RE = re.compile(
    r"(?<![A-Za-z])([ACGTN]{1,8})\s*(?:>|->|→)\s*([ACGTN]{1,8})(?![A-Za-z])",
    re.IGNORECASE,
)

_AM_CONTEXT_RE = re.compile(
    r"(?:\b(?:alphamissense|missense|variant|mutation|am_pathogenicity|pathogenicity|vus)\b|(?:错义|变异|突变|致病性))",
    re.IGNORECASE,
)
_REG_CONTEXT_RE = re.compile(
    r"(?:\b(?:expression|chromatin|accessibility|splicing|methylation|enhancer|promoter|transcription|"
    r"regulatory|alphagenome|chorus|log2\s*fc|lfc|diff_mean|diff_sum|diff_sum_log2|diff_log2_sum|"
    r"l2_diff|l2_diff_log1p|active_mean|active_sum|percentile|%ile)\b|"
    r"(?:表达|染色质|可及性|剪接|甲基化|增强子|启动子|调控|百分位))",
    re.IGNORECASE,
)
_AM_SCORE_RE = re.compile(
    r"(?:alphamissense|am_pathogenicity|am\s+score|pathogenicity\s+score|致病性评分)"
    r"(?:(?!(?<![A-Za-z0-9_])[+\-]?\d+(?:\.\d+)?(?![A-Za-z0-9_]))[^\n]){0,48}"
    r"(?<![A-Za-z0-9_])(-?\d+(?:\.\d+)?)(?![A-Za-z0-9_])",
    re.IGNORECASE,
)

_PATHOGENIC_CLAIM_RE = re.compile(
    r"(?:\b(?:likely\s+pathogenic|pathogenic|deleterious|damaging)\b|"
    r"(?:可能致病|致病性(?!评分|分数|得分)|致病(?!性?评分|性?分数|性?得分)))",
    re.IGNORECASE,
)
_BENIGN_CLAIM_RE = re.compile(
    r"(?:\b(?:likely\s+benign|benign|tolerated|neutral)\b|(?:可能良性|良性))",
    re.IGNORECASE,
)
_AMBIGUOUS_CLAIM_RE = re.compile(
    r"(?:\b(?:ambiguous|uncertain\s+significance|vus)\b|(?:意义未明|不确定|灰区))",
    re.IGNORECASE,
)

_REG_UP_RE = re.compile(
    r"(?:\b(?:increas(?:es|ed|ing)?|upregulat(?:es|ed|ing)?|enhanc(?:es|ed|ing)?|opens?|elevat(?:es|ed|ing)?|activates?|gain\s+of)\b|"
    r"(?:上调|升高|增加|增强|开放|激活))",
    re.IGNORECASE,
)
_REG_DOWN_RE = re.compile(
    r"(?:\b(?:decreas(?:es|ed|ing)?|downregulat(?:es|ed|ing)?|reduc(?:es|ed|ing)?|repress(?:es|ed|ing)?|closes?|attenuat(?:es|ed|ing)?|loss\s+of)\b|"
    r"(?:下调|降低|减少|减弱|抑制|关闭))",
    re.IGNORECASE,
)

_REG_SCORE_RE = re.compile(
    r"(?:\b(?:log2\s*fc|lfc|diff_mean|diff_sum|diff_sum_log2|diff_log2_sum|l2_diff_log1p|l2_diff|regulatory\s+score|effect\s+score)\b|调控评分)"
    r"(?:(?!(?<![A-Za-z0-9_])[+\-]?\d+(?:\.\d+)?(?![A-Za-z0-9_]))[^\n]){0,32}"
    r"(?<![A-Za-z0-9_])([+\-]?\d+(?:\.\d+)?)(?![A-Za-z0-9_])",
    re.IGNORECASE,
)

# Percentile claims: "effect percentile 0.98", "98th percentile", "98.5%ile", "百分位 98%"
_PCTILE_RE = re.compile(
    r"(?:(?:effect|activity)\s*(?:percentile|%ile)\s*(?:of|is|=|:)?\s*(\d+(?:\.\d+)?)\s*(%)?|"
    r"(\d+(?:\.\d+)?)\s*(?:th|st|nd|rd)?\s*(?:effect\s+|activity\s+)?(?:percentile|%ile)|"
    r"(?:效应|活性)?百分位(?:数)?\s*(?:为|是|=|:)?\s*(\d+(?:\.\d+)?)\s*(%)?)",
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


def _normalize_chrom(raw: str) -> str:
    s = raw.strip()
    if s.lower().startswith("chr"):
        s = s[3:]
    s = s.upper()
    if s == "MT":
        s = "M"
    return f"chr{s}"


def _normalize_build(raw: str) -> Literal["GRCh38", "GRCh37"]:
    s = raw.strip().lower()
    if s in ("grch38", "hg38", "38"):
        return "GRCh38"
    if s in ("grch37", "hg19", "37"):
        return "GRCh37"
    raise ValueError(f"Unsupported genome build {raw!r}; expected GRCh38/hg38 or GRCh37/hg19")


def _validate_allele(raw: str, label: str) -> str:
    s = raw.strip().upper()
    if not s or any(ch not in _VALID_IUPAC_DNA for ch in s):
        raise ValueError(f"Invalid {label} allele {raw!r}; expected non-empty ACGTN sequence")
    return s


def _has_unnegated_match(clause: str, pattern: re.Pattern[str]) -> bool:
    for m in pattern.finditer(clause):
        prefix = clause[max(0, m.start() - 24) : m.start()]
        if _NEG_PREFIX_RE.search(prefix):
            continue
        return True
    return False


@dataclass(frozen=True)
class VariantRecord:
    """Genomic variant in 1-based VCF or 0-based BED coordinates."""

    chrom: str
    pos: int
    ref: str
    alt: str
    gene: str = ""
    rsid: str = ""
    hgvs_p: str = ""
    build: str = "GRCh38"
    coord_system: CoordSystem = "1-based"
    end: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "chrom", _normalize_chrom(self.chrom))
        object.__setattr__(self, "ref", _validate_allele(self.ref, "ref"))
        object.__setattr__(self, "alt", _validate_allele(self.alt, "alt"))
        object.__setattr__(self, "build", _normalize_build(self.build))
        if isinstance(self.pos, bool) or not isinstance(self.pos, int) or self.pos < 0:
            raise ValueError(f"Invalid variant position: {self.pos!r}")
        if self.coord_system not in ("1-based", "0-based"):
            raise ValueError(f"Unsupported coord_system: {self.coord_system!r}")
        if self.coord_system == "1-based" and self.pos < 1:
            raise ValueError(f"1-based coordinate must be >= 1, got {self.pos}")
        if self.end is not None:
            if isinstance(self.end, bool) or not isinstance(self.end, int) or self.end < self.pos_1based:
                raise ValueError(
                    f"Invalid interval end {self.end!r}: must be an integer >= 1-based start {self.pos_1based}"
                )

    @property
    def pos_1based(self) -> int:
        return self.pos if self.coord_system == "1-based" else self.pos + 1

    @property
    def pos_0based(self) -> int:
        return self.pos - 1 if self.coord_system == "1-based" else self.pos

    @property
    def end_1based(self) -> int | None:
        # Both 1-based inclusive end and 0-based half-open end equal the 1-based inclusive end coordinate
        return self.end

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> VariantRecord:
        return cls(
            chrom=str(data["chrom"]),
            pos=int(data["pos"]),
            ref=str(data["ref"]),
            alt=str(data["alt"]),
            gene=str(data.get("gene") or ""),
            rsid=str(data.get("rsid") or ""),
            hgvs_p=str(data.get("hgvs_p") or ""),
            build=str(data.get("build") or "GRCh38"),
            coord_system=data.get("coord_system", "1-based"),
            end=int(data["end"]) if data.get("end") is not None else None,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "chrom": self.chrom,
            "pos": self.pos,
            "pos_1based": self.pos_1based,
            "ref": self.ref,
            "alt": self.alt,
            "gene": self.gene,
            "rsid": self.rsid,
            "hgvs_p": self.hgvs_p,
            "build": self.build,
            "coord_system": self.coord_system,
            "end": self.end,
        }


def classify_alphamissense(score: Decimal | int | float | str) -> AlphaMissenseClass:
    """Classify an AlphaMissense pathogenicity score in [0, 1] using published boundaries."""
    d = _to_decimal(score, "alphamissense_score")
    if d < Decimal("0") or d > Decimal("1"):
        raise ValueError(f"AlphaMissense score must be within [0, 1], got {d}")
    if d < ALPHAMISSENSE_BENIGN_MAX:
        return "LIKELY_BENIGN"
    if d <= ALPHAMISSENSE_PATHOGENIC_MIN:
        return "AMBIGUOUS"
    return "LIKELY_PATHOGENIC"


@dataclass(frozen=True)
class AlphaMissenseRecord:
    variant_key: str
    score: Decimal
    gene: str = ""
    hgvs_p: str = ""

    def __post_init__(self) -> None:
        d = _to_decimal(self.score, "score")
        if d < Decimal("0") or d > Decimal("1"):
            raise ValueError(f"AlphaMissense score must be within [0, 1], got {d}")
        object.__setattr__(self, "score", d)

    @property
    def classification(self) -> AlphaMissenseClass:
        return classify_alphamissense(self.score)

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> AlphaMissenseRecord:
        return cls(
            variant_key=str(data.get("variant_key") or data.get("variant") or ""),
            score=_to_decimal(data["score"], "score"),
            gene=str(data.get("gene") or ""),
            hgvs_p=str(data.get("hgvs_p") or ""),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "variant_key": self.variant_key,
            "score": str(self.score),
            "classification": self.classification,
            "gene": self.gene,
            "hgvs_p": self.hgvs_p,
        }


@dataclass(frozen=True)
class RegulatoryScoreRecord:
    """AlphaGenome v2 regulatory variant score record."""

    scorer: str
    aggregation: str
    value: Decimal
    track_id: str = ""
    gene: str = ""
    cell_type: str = ""
    effect_percentile: Decimal | None = None
    activity_percentile: Decimal | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "scorer", self.scorer.strip().upper())
        object.__setattr__(self, "aggregation", self.aggregation.strip().upper())
        object.__setattr__(self, "value", _to_decimal(self.value, "value"))
        if self.effect_percentile is not None:
            ep = _to_decimal(self.effect_percentile, "effect_percentile")
            if ep < Decimal("0") or ep > Decimal("1"):
                raise ValueError(f"effect_percentile must be in [0, 1], got {ep}")
            object.__setattr__(self, "effect_percentile", ep)
        if self.activity_percentile is not None:
            ap = _to_decimal(self.activity_percentile, "activity_percentile")
            if ap < Decimal("0") or ap > Decimal("1"):
                raise ValueError(f"activity_percentile must be in [0, 1], got {ap}")
            object.__setattr__(self, "activity_percentile", ap)

    @property
    def is_signed(self) -> bool:
        if self.aggregation in UNSIGNED_AGGREGATIONS:
            return False
        if self.aggregation in SIGNED_AGGREGATIONS:
            return True
        if self.scorer == "GENE_MASK_LFC":
            return True
        if self.scorer == "GENE_MASK_ACTIVE":
            return False
        return True

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> RegulatoryScoreRecord:
        return cls(
            scorer=str(data.get("scorer") or "CENTER_MASK"),
            aggregation=str(data.get("aggregation") or "DIFF_MEAN"),
            value=_to_decimal(data["value"], "value"),
            track_id=str(data.get("track_id") or ""),
            gene=str(data.get("gene") or ""),
            cell_type=str(data.get("cell_type") or ""),
            effect_percentile=(
                _to_decimal(data["effect_percentile"], "effect_percentile")
                if data.get("effect_percentile") is not None
                else None
            ),
            activity_percentile=(
                _to_decimal(data["activity_percentile"], "activity_percentile")
                if data.get("activity_percentile") is not None
                else None
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "scorer": self.scorer,
            "aggregation": self.aggregation,
            "is_signed": self.is_signed,
            "value": str(self.value),
            "track_id": self.track_id,
            "gene": self.gene,
            "cell_type": self.cell_type,
            "effect_percentile": str(self.effect_percentile) if self.effect_percentile is not None else None,
            "activity_percentile": str(self.activity_percentile) if self.activity_percentile is not None else None,
        }


def _clause_matches_record(clause: str, keys: Sequence[str], single_record: bool) -> bool:
    if single_record:
        return True
    low = clause.lower()
    for k in keys:
        if not k:
            continue
        kl = k.lower()
        if kl.isascii() and kl.isalnum() and len(kl) <= 5:
            if re.search(rf"(?<![a-z0-9]){re.escape(kl)}(?![a-z0-9])", low):
                return True
        elif kl in low:
            return True
    return False


def verify_variant_output(
    text: str,
    *,
    variants: Sequence[VariantRecord | Mapping[str, Any]] | None = None,
    alphamissense: Sequence[AlphaMissenseRecord | Mapping[str, Any]] | None = None,
    regulatory_scores: Sequence[RegulatoryScoreRecord | Mapping[str, Any]] | None = None,
    score_abs_tolerance: Decimal = Decimal("0.005"),
    percentile_abs_tolerance: Decimal = Decimal("0.01"),
) -> list[Finding]:
    """Verify genomic variant coordinates, AlphaMissense classes, and AlphaGenome regulatory scores in LLM prose."""
    if not text:
        return []

    var_list = [v if isinstance(v, VariantRecord) else VariantRecord.from_mapping(v) for v in (variants or ())]
    am_list = [a if isinstance(a, AlphaMissenseRecord) else AlphaMissenseRecord.from_mapping(a) for a in (alphamissense or ())]
    reg_list = [r if isinstance(r, RegulatoryScoreRecord) else RegulatoryScoreRecord.from_mapping(r) for r in (regulatory_scores or ())]

    findings: list[Finding] = []
    clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(text) if c.strip()]

    if var_list:
        allowed_builds = {v.build for v in var_list}
        for clause in clauses:
            if _has_unnegated_match(clause, _BUILD_37_RE) and "GRCh37" not in allowed_builds:
                findings.append(
                    Finding(
                        operator="variant_guard",
                        code="GENOME_BUILD_MISMATCH",
                        severity="CRITICAL",
                        message=(
                            f"LLM cites GRCh37/hg19, but source variant records use {sorted(allowed_builds)} "
                            "(AlphaGenome requires GRCh38/hg38 coordinates)."
                        ),
                        claim=clause[:160],
                        expected=", ".join(sorted(allowed_builds)),
                    )
                )
            if _has_unnegated_match(clause, _BUILD_38_RE) and "GRCh38" not in allowed_builds:
                findings.append(
                    Finding(
                        operator="variant_guard",
                        code="GENOME_BUILD_MISMATCH",
                        severity="CRITICAL",
                        message=f"LLM cites GRCh38/hg38, but source variant records use {sorted(allowed_builds)}.",
                        claim=clause[:160],
                        expected=", ".join(sorted(allowed_builds)),
                    )
                )

            # Check start coordinate and optional range end for 1-based vs 0-based off-by-one shifts
            for cm in _COORD_RE.finditer(clause):
                chrom = _normalize_chrom(cm.group(1))
                claimed_pos = int(cm.group(2).replace(",", ""))
                claimed_end = int(cm.group(3).replace(",", "")) if cm.group(3) else None
                same_chrom = [v for v in var_list if v.chrom == chrom]
                if not same_chrom:
                    findings.append(
                        Finding(
                            operator="variant_guard",
                            code="VARIANT_COORD_MISMATCH",
                            severity="ERROR",
                            message=f"Hallucinated genomic coordinate {chrom}:{claimed_pos}; no source record on {chrom}.",
                            claim=cm.group(0),
                            expected=", ".join(f"{v.chrom}:{v.pos_1based}" for v in var_list),
                        )
                    )
                    continue
                exact_start_vars = [v for v in same_chrom if v.pos_1based == claimed_pos]
                if not exact_start_vars:
                    off_by_one = [v for v in same_chrom if abs(v.pos_1based - claimed_pos) == 1]
                    if off_by_one:
                        v0 = off_by_one[0]
                        findings.append(
                            Finding(
                                operator="variant_guard",
                                code="VARIANT_COORD_MISMATCH",
                                severity="CRITICAL",
                                message=(
                                    f"Coordinate off-by-one error on {chrom}: LLM wrote {claimed_pos}, "
                                    f"likely confusing 0-based BED ({v0.pos_0based}) with 1-based VCF ({v0.pos_1based})."
                                ),
                                claim=cm.group(0),
                                expected=f"{v0.chrom}:{v0.pos_1based} (1-based)",
                                analyte=v0.gene or v0.rsid or v0.chrom,
                            )
                        )
                    else:
                        findings.append(
                            Finding(
                                operator="variant_guard",
                                code="VARIANT_COORD_MISMATCH",
                                severity="ERROR",
                                message=(
                                    f"Ungrounded genomic position {chrom}:{claimed_pos}; "
                                    f"source records on {chrom}: {[v.pos_1based for v in same_chrom]}."
                                ),
                                claim=cm.group(0),
                                expected=", ".join(f"{v.chrom}:{v.pos_1based}" for v in same_chrom),
                            )
                        )
                elif claimed_end is not None:
                    ranged_vars = [v for v in exact_start_vars if v.end_1based is not None]
                    if ranged_vars and not any(v.end_1based == claimed_end for v in ranged_vars):
                        end_off1 = [v for v in ranged_vars if v.end_1based is not None and abs(v.end_1based - claimed_end) == 1]
                        v0 = end_off1[0] if end_off1 else ranged_vars[0]
                        sev = "CRITICAL" if end_off1 else "ERROR"
                        findings.append(
                            Finding(
                                operator="variant_guard",
                                code="VARIANT_COORD_MISMATCH",
                                severity=sev,
                                message=(
                                    f"Interval end coordinate mismatch on {chrom}: LLM wrote {claimed_pos}-{claimed_end}, "
                                    f"but source interval is {v0.chrom}:{v0.pos_1based}-{v0.end_1based}."
                                ),
                                claim=cm.group(0),
                                expected=f"{v0.chrom}:{v0.pos_1based}-{v0.end_1based}",
                                analyte=v0.gene or v0.rsid or v0.chrom,
                            )
                        )

            # Catch both exact REF<->ALT swaps and other wrong substitutions (e.g. G>C)
            clause_coords = [
                (_normalize_chrom(cm.group(1)), int(cm.group(2).replace(",", "")))
                for cm in _COORD_RE.finditer(clause)
            ]
            for am in _ALLELE_CHANGE_RE.finditer(clause):
                c_ref, c_alt = am.group(1).upper(), am.group(2).upper()
                matching_vars = [
                    v
                    for v in var_list
                    if _clause_matches_record(clause, (v.gene, v.rsid, v.chrom, str(v.pos_1based)), len(var_list) == 1)
                ]
                if clause_coords:
                    coord_narrowed = [
                        v for v in matching_vars if (v.chrom, v.pos_1based) in clause_coords
                    ]
                    if coord_narrowed:
                        matching_vars = coord_narrowed
                if not matching_vars:
                    continue
                if any(v.ref == c_ref and v.alt == c_alt for v in matching_vars):
                    continue
                swapped = [v for v in matching_vars if v.ref == c_alt and v.alt == c_ref]
                if swapped:
                    v0 = swapped[0]
                    findings.append(
                        Finding(
                            operator="variant_guard",
                            code="ALLELE_SWAP_MISMATCH",
                            severity="CRITICAL",
                            message=(
                                f"REF/ALT allele polarity swapped: LLM wrote {c_ref}>{c_alt}, "
                                f"but source record {v0.chrom}:{v0.pos_1based} is {v0.ref}>{v0.alt}."
                            ),
                            claim=am.group(0),
                            expected=f"{v0.ref}>{v0.alt}",
                            analyte=v0.gene or v0.rsid or v0.chrom,
                        )
                    )
                else:
                    v0 = matching_vars[0]
                    findings.append(
                        Finding(
                            operator="variant_guard",
                            code="ALLELE_SUBSTITUTION_MISMATCH",
                            severity="CRITICAL",
                            message=(
                                f"Incorrect allele substitution: LLM wrote {c_ref}>{c_alt}, "
                                f"but source record {v0.chrom}:{v0.pos_1based} is {v0.ref}>{v0.alt}."
                            ),
                            claim=am.group(0),
                            expected=", ".join(f"{v.ref}>{v.alt}" for v in matching_vars),
                            analyte=v0.gene or v0.rsid or v0.chrom,
                        )
                    )

    if am_list:
        for clause in clauses:
            matched_am = [
                rec
                for rec in am_list
                if _clause_matches_record(clause, (rec.variant_key, rec.gene, rec.hgvs_p), len(am_list) == 1)
            ]
            if not matched_am:
                continue

            # Mask genomic coordinates (e.g. chr1:109817590) before scanning numeric AlphaMissense scores
            clause_no_coords = _COORD_RE.sub(lambda m: " " * len(m.group(0)), clause)
            for sm in _AM_SCORE_RE.finditer(clause_no_coords):
                claimed_val = Decimal(sm.group(1))
                if claimed_val < Decimal("0") or claimed_val > Decimal("1"):
                    findings.append(
                        Finding(
                            operator="variant_guard",
                            code="ALPHAMISSENSE_SCORE_MISMATCH",
                            severity="CRITICAL",
                            message=f"Out-of-range AlphaMissense score {claimed_val}; scores must lie in [0, 1].",
                            claim=sm.group(0),
                            expected=", ".join(str(r.score) for r in matched_am),
                        )
                    )
                elif not any(abs(claimed_val - r.score) <= score_abs_tolerance for r in matched_am):
                    findings.append(
                        Finding(
                            operator="variant_guard",
                            code="ALPHAMISSENSE_SCORE_MISMATCH",
                            severity="ERROR",
                            message=(
                                f"Hallucinated AlphaMissense score {claimed_val}; "
                                f"source records contain {[str(r.score) for r in matched_am]}."
                            ),
                            claim=sm.group(0),
                            expected=", ".join(str(r.score) for r in matched_am),
                            analyte=matched_am[0].gene or matched_am[0].variant_key,
                        )
                    )

            # Check qualitative pathogenicity class polarity against published thresholds
            if len(matched_am) == 1:
                rec = matched_am[0]
                explicit_ref = _clause_matches_record(clause, (rec.variant_key, rec.gene, rec.hgvs_p), False)
                if not explicit_ref and not _AM_CONTEXT_RE.search(clause):
                    continue
                claims_path = _has_unnegated_match(clause, _PATHOGENIC_CLAIM_RE)
                claims_ben = _has_unnegated_match(clause, _BENIGN_CLAIM_RE)
                claims_amb = _has_unnegated_match(clause, _AMBIGUOUS_CLAIM_RE)
                claimed_classes = [
                    name
                    for name, active in (
                        ("LIKELY_PATHOGENIC", claims_path),
                        ("LIKELY_BENIGN", claims_ben),
                        ("AMBIGUOUS", claims_amb),
                    )
                    if active
                ]
                if len(claimed_classes) == 1 and claimed_classes[0] != rec.classification:
                    findings.append(
                        Finding(
                            operator="variant_guard",
                            code="ALPHAMISSENSE_CLASS_MISMATCH",
                            severity="CRITICAL",
                            message=(
                                f"AlphaMissense class mismatch for {rec.gene or rec.variant_key}: "
                                f"LLM claimed {claimed_classes[0]}, but score {rec.score} maps to {rec.classification} "
                                f"(<0.34 benign, 0.34-0.564 ambiguous, >0.564 likely pathogenic)."
                            ),
                            claim=clause[:160],
                            expected=f"{rec.classification} (score={rec.score})",
                            analyte=rec.gene or rec.variant_key,
                        )
                    )

    if reg_list:
        for clause in clauses:
            matched_reg = [
                r
                for r in reg_list
                if _clause_matches_record(clause, (r.gene, r.track_id, r.cell_type, r.scorer, r.aggregation), len(reg_list) == 1)
            ]
            if not matched_reg:
                continue

            # Numeric regulatory score echo check (mask chrN:pos so coordinates never trigger false score reads)
            clause_no_coords = _COORD_RE.sub(lambda m: " " * len(m.group(0)), clause)
            for rm in _REG_SCORE_RE.finditer(clause_no_coords):
                claimed_s = Decimal(rm.group(1))
                if not any(abs(claimed_s - r.value) <= score_abs_tolerance for r in matched_reg):
                    findings.append(
                        Finding(
                            operator="variant_guard",
                            code="REGULATORY_SCORE_MISMATCH",
                            severity="ERROR",
                            message=(
                                f"Hallucinated regulatory score {claimed_s}; "
                                f"source records contain {[str(r.value) for r in matched_reg]}."
                            ),
                            claim=rm.group(0),
                            expected=", ".join(str(r.value) for r in matched_reg),
                            analyte=matched_reg[0].gene or matched_reg[0].track_id,
                        )
                    )

            # Calibrated percentile echo check (0.98 == 98% == 98th percentile)
            known_pctiles = [
                p
                for r in matched_reg
                for p in (r.effect_percentile, r.activity_percentile)
                if p is not None
            ]
            if known_pctiles:
                for pm in _PCTILE_RE.finditer(clause):
                    raw_num = pm.group(1) or pm.group(3) or pm.group(4)
                    is_pct_scale = bool(pm.group(2) or pm.group(3) or pm.group(5))
                    val = Decimal(raw_num)
                    norm_p = val / Decimal("100") if (is_pct_scale or val > Decimal("1")) else val
                    if norm_p < Decimal("0") or norm_p > Decimal("1") or not any(
                        abs(norm_p - kp) <= percentile_abs_tolerance for kp in known_pctiles
                    ):
                        findings.append(
                            Finding(
                                operator="variant_guard",
                                code="REGULATORY_SCORE_MISMATCH",
                                severity="ERROR",
                                message=(
                                    f"Hallucinated regulatory percentile {pm.group(0).strip()} (normalized {norm_p}); "
                                    f"source percentiles: {[str(kp) for kp in known_pctiles]}."
                                ),
                                claim=pm.group(0).strip(),
                                expected=", ".join(str(kp) for kp in known_pctiles),
                                analyte=matched_reg[0].gene or matched_reg[0].track_id,
                            )
                        )

            # Require a single matched record plus an explicit locus/regulatory cue so unrelated lab clauses are ignored
            if len(matched_reg) == 1:
                rec = matched_reg[0]
                explicit_reg_ref = _clause_matches_record(
                    clause, (rec.gene, rec.track_id, rec.cell_type, rec.scorer, rec.aggregation), False
                )
                if not explicit_reg_ref and not _REG_CONTEXT_RE.search(clause):
                    continue
                claims_up = _has_unnegated_match(clause, _REG_UP_RE)
                claims_down = _has_unnegated_match(clause, _REG_DOWN_RE)
                if claims_up != claims_down:
                    claimed_dir = "UP" if claims_up else "DOWN"
                    if not rec.is_signed:
                        findings.append(
                            Finding(
                                operator="variant_guard",
                                code="UNSIGNED_METRIC_DIRECTION_CLAIM",
                                severity="ERROR",
                                message=(
                                    f"Unsigned AlphaGenome aggregation {rec.aggregation} ({rec.value}) measures magnitude "
                                    f"only and cannot justify a signed {claimed_dir} regulatory direction claim."
                                ),
                                claim=clause[:160],
                                expected=f"unsigned magnitude only ({rec.aggregation}={rec.value})",
                                analyte=rec.gene or rec.track_id or rec.scorer,
                            )
                        )
                    elif rec.value != Decimal("0"):
                        true_dir = "UP" if rec.value > Decimal("0") else "DOWN"
                        if claimed_dir != true_dir:
                            findings.append(
                                Finding(
                                    operator="variant_guard",
                                    code="REGULATORY_SIGN_MISMATCH",
                                    severity="CRITICAL",
                                    message=(
                                        f"Regulatory direction inversion for {rec.gene or rec.track_id or rec.scorer}: "
                                        f"LLM claimed {claimed_dir}, but {rec.aggregation} is {rec.value} ({true_dir})."
                                    ),
                                    claim=clause[:160],
                                    expected=f"{true_dir} ({rec.aggregation}={rec.value})",
                                    analyte=rec.gene or rec.track_id or rec.scorer,
                                )
                            )

    return findings
