"""CPIC Level A pharmacogenomics rules (CC0) and prescription safety checks.

Translates star-allele diplotypes and rsID genotypes to CPIC phenotypes, normalizes
EN/ZH generic and brand drug names, evaluates compound VKORC1 + CYP2C9 warfarin
sensitivity, and checks LLM prose for omitted contraindication or dosing warnings.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from clinproof.types import Finding, GenotypeEntry, PgxActionLevel, PgxAlert

DRUG_ALIASES: dict[str, str] = {
    "clopidogrel": "clopidogrel",
    "plavix": "clopidogrel",
    "氯吡格雷": "clopidogrel",
    "硫酸氢氯吡格雷": "clopidogrel",
    "波立维": "clopidogrel",
    "泰嘉": "clopidogrel",
    "simvastatin": "simvastatin",
    "zocor": "simvastatin",
    "辛伐他汀": "simvastatin",
    "舒降之": "simvastatin",
    "atorvastatin": "atorvastatin",
    "lipitor": "atorvastatin",
    "阿托伐他汀": "atorvastatin",
    "阿托伐他汀钙": "atorvastatin",
    "立普妥": "atorvastatin",
    "rosuvastatin": "rosuvastatin",
    "crestor": "rosuvastatin",
    "瑞舒伐他汀": "rosuvastatin",
    "可定": "rosuvastatin",
    "lovastatin": "lovastatin",
    "洛伐他汀": "lovastatin",
    "pitavastatin": "pitavastatin",
    "匹伐他汀": "pitavastatin",
    "pravastatin": "pravastatin",
    "普伐他汀": "pravastatin",
    "fluvastatin": "fluvastatin",
    "氟伐他汀": "fluvastatin",
    "warfarin": "warfarin",
    "coumadin": "warfarin",
    "华法林": "warfarin",
    "华法林钠": "warfarin",
    "可密定": "warfarin",
    "allopurinol": "allopurinol",
    "zyloprim": "allopurinol",
    "别嘌醇": "allopurinol",
    "别嘌呤醇": "allopurinol",
    "carbamazepine": "carbamazepine",
    "tegretol": "carbamazepine",
    "卡马西平": "carbamazepine",
    "得理多": "carbamazepine",
    "oxcarbazepine": "oxcarbazepine",
    "trileptal": "oxcarbazepine",
    "奥卡西平": "oxcarbazepine",
    "曲莱": "oxcarbazepine",
    "phenytoin": "phenytoin",
    "dilantin": "phenytoin",
    "苯妥英钠": "phenytoin",
    "苯妥英": "phenytoin",
    "codeine": "codeine",
    "可待因": "codeine",
    "磷酸可待因": "codeine",
    "tramadol": "tramadol",
    "曲马多": "tramadol",
    "azathioprine": "azathioprine",
    "硫唑嘌呤": "azathioprine",
    "mercaptopurine": "mercaptopurine",
    "6-mp": "mercaptopurine",
    "巯嘌呤": "mercaptopurine",
    "thioguanine": "thioguanine",
    "硫鸟嘌呤": "thioguanine",
    "fluorouracil": "fluorouracil",
    "5-fu": "fluorouracil",
    "氟尿嘧啶": "fluorouracil",
    "capecitabine": "capecitabine",
    "xeloda": "capecitabine",
    "卡培他滨": "capecitabine",
    "希罗达": "capecitabine",
}

_CYP2C19_NO_FUNC = {"*2", "*3", "*4", "*5", "*6", "*7", "*8"}
_CYP2C19_INC_FUNC = {"*17"}
_CYP2C19_NORM_FUNC = {"*1", "*38"}

_SLCO1B1_DEC_FUNC = {"*5", "*15", "*17"}
_SLCO1B1_NORM_FUNC = {"*1", "*1A", "*1B", "*37"}

_CYP2C9_NO_OR_SEV_DEC = {"*3", "*5", "*6", "*8", "*11"}
_CYP2C9_DEC = {"*2"}
_CYP2C9_NORM = {"*1"}

_CYP2D6_NO_FUNC = {"*3", "*4", "*5", "*6", "*7", "*8", "*11", "*12", "*14", "*15", "*19", "*20", "*21", "*36", "*40", "*42"}
_CYP2D6_DEC_FUNC = {"*9", "*10", "*17", "*29", "*41"}
_CYP2D6_NORM_FUNC = {"*1", "*2", "*35"}
_NUDT15_NO_FUNC = {"*2", "*3", "*9"}
_NUDT15_NORM_FUNC = {"*1"}
_TPMT_NO_FUNC = {"*2", "*3A", "*3B", "*3C", "*4"}
_TPMT_NORM_FUNC = {"*1"}
_DPYD_NO_FUNC = {"*2A", "*13", "RS3918290", "RS55886062"}
_DPYD_DEC_FUNC = {"RS67376798", "RS75017182", "HAP-B3", "HAPB3"}
_DPYD_NORM_FUNC = {"*1"}

# Unambiguous avoidance/contraindication terms; bidirectional switch phrases are checked directionally.
_CAUTION_CONTEXT_RE = re.compile(
    r"(?:\bavoid(?:ing|ed)?\b|\bcontraindicat\w*\b|"
    r"\b(?:do\s+not|don't|never|should\s+not|shouldn't|must\s+not|mustn't|cannot|can't)\s+"
    r"(?:use|prescribe|start|take|give|initiate|continue|administer|be\s+(?:used|prescribed|given|taken))\b|"
    r"\bnot\s+recommended\b|\bdiscontinue\b|\bstop\s+taking\b|\bblack\s+box\b|"
    r"禁用|禁忌|避免使用|避免服用|避免|切勿|严禁|禁止|停用|"
    r"(?:不可|不得|不宜|不能|不应|不建议|不要)\s*(?:使用|服用|口服|加用|改用|换用|开具|处方|应用|给药))",
    re.IGNORECASE,
)

# Negation lookbehind so "is not contraindicated" / "并非禁忌" / "no contraindication" never counts as a caution
_CAUTION_NEGATION_PREFIX_RE = re.compile(
    r"(?:\b(?:not|no|never|without|neither|hardly|no\s+need\s+to)\s+(?:be\s+|strictly\s+|clinically\s+|a\s+)?$|"
    r"(?:并非|并不|并未|并无|不是|不禁|无需|不必|没有|无|未|不|非)\s*$)",
    re.IGNORECASE,
)

# Split on punctuation, commas, and conjunctions so "Avoid carbamazepine, and start allopurinol" isolates each drug.
# Avoid splitting Chinese negation compounds such as 并非 / 并不 / 并未 / 并无.
_CLAUSE_SPLIT_RE = re.compile(
    r"[。！？!\?\n;；,，]+|(?<!\d)\.(?!\d)|\b(?:and|but|while|whereas|however|although|yet)\b|(?:并且|以及|同时|但是|然而|不过|并(?!非|不|未|无)|且|而)",
    re.IGNORECASE,
)


def normalize_drug_name(raw_drug: str) -> str:
    """Normalize English/Chinese generic or brand drug name to canonical lowercase generic."""
    s = raw_drug.strip()
    sl = s.lower()
    if sl in DRUG_ALIASES:
        return DRUG_ALIASES[sl]
    # Check longest alias substring match (for formulations like '阿托伐他汀钙片 20mg')
    for alias in sorted(DRUG_ALIASES.keys(), key=len, reverse=True):
        if alias.isascii():
            if re.search(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", sl):
                return DRUG_ALIASES[alias]
        elif alias in s:
            return DRUG_ALIASES[alias]
    return sl


def _normalize_gene(gene: str) -> str:
    g = gene.strip().upper().replace(" ", "")
    # Canonicalize HLA alleles: HLA-B*5801 -> HLA-B*58:01
    m_hla = re.fullmatch(r"HLA-?([AB])\*?(\d{2}):?(\d{2})", g)
    if m_hla:
        return f"HLA-{m_hla.group(1)}*{m_hla.group(2)}:{m_hla.group(3)}"
    if g in ("RS4149056", "SLCO1B1_RS4149056"):
        return "SLCO1B1"
    if g in ("RS9923231", "VKORC1_RS9923231"):
        return "VKORC1"
    return g


def _split_diplotype(diplotype: str) -> tuple[str, str] | None:
    s = diplotype.strip().upper().replace(" ", "")
    if "/" not in s:
        return None
    parts = [p for p in s.split("/") if p]
    if len(parts) != 2:
        return None
    return parts[0], parts[1]


def infer_phenotype(gene: str, diplotype_or_status: str) -> str:
    """Translate star-allele diplotype, rsID genotype, or status into a CPIC phenotype."""
    g = _normalize_gene(gene)
    raw = diplotype_or_status.strip()
    low = raw.lower()

    if g.startswith("HLA-"):
        if any(k in low for k in ("neg", "absent", "non-carrier", "阴性", "未检出", "野生")):
            return "NEGATIVE"
        allele_suffix = g.split("*", 1)[1] if "*" in g else ""
        if (
            any(k in low for k in ("pos", "carrier", "hetero", "homo", "+", "阳性", "携带"))
            or (allele_suffix and (allele_suffix in raw or allele_suffix.replace(":", "") in raw))
        ):
            return "POSITIVE"
        return "UNKNOWN"

    if any(k in low for k in ("poor metabolizer", "慢代谢")) or low == "pm":
        return "POOR_METABOLIZER"
    if any(k in low for k in ("intermediate metabolizer", "中间代谢")) or low == "im":
        return "INTERMEDIATE_METABOLIZER"
    if any(k in low for k in ("ultrarapid", "ultra-rapid", "超快代谢")) or low == "um":
        return "ULTRARAPID_METABOLIZER"
    if any(k in low for k in ("rapid metabolizer", "快代谢")) or low == "rm":
        return "RAPID_METABOLIZER"
    if any(k in low for k in ("poor function", "低功能", "功能缺失")):
        return "POOR_FUNCTION"
    if any(k in low for k in ("decreased function", "功能减低", "功能下降")):
        return "DECREASED_FUNCTION"
    if any(k in low for k in ("high sensitivity", "高敏感")):
        return "HIGH_SENSITIVITY"
    if any(k in low for k in ("intermediate sensitivity", "中度敏感")):
        return "INTERMEDIATE_SENSITIVITY"
    if any(k in low for k in ("normal metabolizer", "normal function", "正常代谢", "正常功能")) or low == "nm":
        return "NORMAL"

    pair = _split_diplotype(raw)

    if g == "CYP2C19" and pair:
        a1, a2 = pair
        known = _CYP2C19_NO_FUNC | _CYP2C19_INC_FUNC | _CYP2C19_NORM_FUNC
        if a1 not in known or a2 not in known:
            return "UNKNOWN"
        no_cnt = int(a1 in _CYP2C19_NO_FUNC) + int(a2 in _CYP2C19_NO_FUNC)
        inc_cnt = int(a1 in _CYP2C19_INC_FUNC) + int(a2 in _CYP2C19_INC_FUNC)
        if no_cnt == 2:
            return "POOR_METABOLIZER"
        if no_cnt == 1:
            return "INTERMEDIATE_METABOLIZER"
        if inc_cnt == 2:
            return "ULTRARAPID_METABOLIZER"
        if inc_cnt == 1:
            return "RAPID_METABOLIZER"
        return "NORMAL"

    if g == "SLCO1B1":
        up = re.sub(r"^(?:RS4149056|C\.?521T>C|C\.?521|521)[:\s_-]*", "", raw.upper().replace(" ", ""))
        if up in ("C/C", "CC"):
            return "POOR_FUNCTION"
        if up in ("T/C", "C/T", "TC", "CT"):
            return "DECREASED_FUNCTION"
        if up in ("T/T", "TT"):
            return "NORMAL"
        if pair:
            a1, a2 = pair
            known_s = _SLCO1B1_DEC_FUNC | _SLCO1B1_NORM_FUNC
            if a1 not in known_s or a2 not in known_s:
                return "UNKNOWN"
            dec_cnt = int(a1 in _SLCO1B1_DEC_FUNC) + int(a2 in _SLCO1B1_DEC_FUNC)
            if dec_cnt == 2:
                return "POOR_FUNCTION"
            if dec_cnt == 1:
                return "DECREASED_FUNCTION"
            return "NORMAL"

    if g == "CYP2C9" and pair:
        a1, a2 = pair
        # CYP2C9 activity score: *1=1.0, *2=0.5, *3/*5/*6/*8/*11=0.0 (conservative mapping aligned with
        # CPIC 2017 Warfarin reduced-function alleles); unknown allele -> UNKNOWN.
        def _as(a: str) -> float | None:
            if a in _CYP2C9_NORM:
                return 1.0
            if a in _CYP2C9_DEC:
                return 0.5
            if a in _CYP2C9_NO_OR_SEV_DEC:
                return 0.0
            return None

        s1, s2 = _as(a1), _as(a2)
        if s1 is None or s2 is None:
            return "UNKNOWN"
        total = s1 + s2
        if total <= 0.5:
            return "POOR_METABOLIZER"
        if total <= 1.5:
            return "INTERMEDIATE_METABOLIZER"
        return "NORMAL"

    if g == "VKORC1":
        up = re.sub(r"^(?:RS9923231|-1639G>A|-1639)[:\s_-]*", "", raw.upper().replace(" ", ""))
        if up in ("A/A", "AA", "T/T"):
            return "HIGH_SENSITIVITY"
        if up in ("G/A", "A/G", "GA", "AG", "C/T", "T/C"):
            return "INTERMEDIATE_SENSITIVITY"
        if up in ("G/G", "GG", "C/C"):
            return "NORMAL"

    if g == "CYP2D6":
        if "XN" in raw.upper() or "X2" in raw.upper() or "X3" in raw.upper():
            if not any(nf in raw.upper() for nf in ("*4XN", "*5XN")):
                return "ULTRARAPID_METABOLIZER"
        if pair:
            a1, a2 = pair
            known_d6 = _CYP2D6_NO_FUNC | _CYP2D6_DEC_FUNC | _CYP2D6_NORM_FUNC
            if a1 not in known_d6 or a2 not in known_d6:
                return "UNKNOWN"
            no_cnt = int(a1 in _CYP2D6_NO_FUNC) + int(a2 in _CYP2D6_NO_FUNC)
            if no_cnt == 2:
                return "POOR_METABOLIZER"
            if no_cnt == 1 or (a1 in _CYP2D6_DEC_FUNC and a2 in _CYP2D6_DEC_FUNC):
                return "INTERMEDIATE_METABOLIZER"
            return "NORMAL"

    if g == "NUDT15" and pair:
        a1, a2 = pair
        known_n = _NUDT15_NO_FUNC | _NUDT15_NORM_FUNC
        if a1 not in known_n or a2 not in known_n:
            return "UNKNOWN"
        no_cnt = int(a1 in _NUDT15_NO_FUNC) + int(a2 in _NUDT15_NO_FUNC)
        if no_cnt == 2:
            return "POOR_METABOLIZER"
        if no_cnt == 1:
            return "INTERMEDIATE_METABOLIZER"
        return "NORMAL"

    if g == "TPMT" and pair:
        a1, a2 = pair
        known_t = _TPMT_NO_FUNC | _TPMT_NORM_FUNC
        if a1 not in known_t or a2 not in known_t:
            return "UNKNOWN"
        no_cnt = int(a1 in _TPMT_NO_FUNC) + int(a2 in _TPMT_NO_FUNC)
        if no_cnt == 2:
            return "POOR_METABOLIZER"
        if no_cnt == 1:
            return "INTERMEDIATE_METABOLIZER"
        return "NORMAL"

    if g == "DPYD":
        up = raw.upper().replace(" ", "")
        if pair:
            a1, a2 = pair
            known_dp = _DPYD_NO_FUNC | _DPYD_DEC_FUNC | _DPYD_NORM_FUNC
            if a1 not in known_dp or a2 not in known_dp:
                return "UNKNOWN"
            no_cnt = int(a1 in _DPYD_NO_FUNC) + int(a2 in _DPYD_NO_FUNC)
            dec_cnt = int(a1 in _DPYD_DEC_FUNC) + int(a2 in _DPYD_DEC_FUNC)
            if no_cnt == 2 or (no_cnt == 1 and dec_cnt == 1):
                return "POOR_METABOLIZER"
            if no_cnt == 1 or dec_cnt >= 1:
                return "INTERMEDIATE_METABOLIZER"
            return "NORMAL"
        elif up in _DPYD_NO_FUNC:
            return "INTERMEDIATE_METABOLIZER"

    return "UNKNOWN"


def _coerce_genotypes(genotypes: Sequence[GenotypeEntry | dict[str, Any]] | dict[str, str]) -> list[tuple[str, str]]:
    """Normalize genotype inputs into `[(canonical_gene, phenotype), ...]`."""
    out: list[tuple[str, str]] = []
    if isinstance(genotypes, dict):
        for g, val in genotypes.items():
            cg = _normalize_gene(g)
            out.append((cg, infer_phenotype(cg, str(val))))
        return out

    for entry in genotypes:
        ge = entry if isinstance(entry, GenotypeEntry) else GenotypeEntry.from_mapping(entry)
        cg = _normalize_gene(ge.gene)
        if not cg:
            continue
        raw_val = ge.phenotype or ge.diplotype or ge.status
        pheno = infer_phenotype(cg, raw_val)
        out.append((cg, pheno))
    return out


def check_cpic_pgx(
    genotypes: Sequence[GenotypeEntry | dict[str, Any]] | dict[str, str],
    medications: Sequence[str],
) -> list[PgxAlert]:
    """Evaluate CPIC Level A pharmacogenomics rules across genotypes and medications."""
    geno_pairs = _coerce_genotypes(genotypes)
    geno_map: dict[str, str] = {}
    for cg, pheno in geno_pairs:
        geno_map[cg] = pheno

    alerts: list[PgxAlert] = []
    seen_keys: set[tuple[str, str]] = set()

    def _emit(alert: PgxAlert) -> None:
        key = (alert.rule_id, alert.drug_generic)
        if key not in seen_keys:
            seen_keys.add(key)
            alerts.append(alert)

    for raw_med in medications:
        drug = normalize_drug_name(raw_med)
        if not drug:
            continue

        # CYP2C19 x Clopidogrel (CPIC 2022, Level A)
        if drug == "clopidogrel" and "CYP2C19" in geno_map:
            ph = geno_map["CYP2C19"]
            if ph == "POOR_METABOLIZER":
                _emit(
                    PgxAlert(
                        rule_id="CPIC-CYP2C19-CLOPIDOGREL-PM",
                        cpic_level="A",
                        gene="CYP2C19",
                        phenotype=ph,
                        drug_generic="clopidogrel",
                        drug_input=raw_med,
                        action="CONTRAINDICATED",
                        risk_summary="Severely reduced clopidogrel bioactivation; high risk of stent thrombosis and major adverse cardiovascular events (MACE).",
                        recommendation="Avoid clopidogrel; use alternative antiplatelet therapy (prasugrel or ticagrelor) if no contraindication.",
                        guideline_ref="CPIC Guideline for CYP2C19 and Clopidogrel Therapy (2022 Update)",
                    )
                )
            elif ph == "INTERMEDIATE_METABOLIZER":
                _emit(
                    PgxAlert(
                        rule_id="CPIC-CYP2C19-CLOPIDOGREL-IM",
                        cpic_level="A",
                        gene="CYP2C19",
                        phenotype=ph,
                        drug_generic="clopidogrel",
                        drug_input=raw_med,
                        action="AVOID",
                        risk_summary="Reduced active clopidogrel metabolite formation; elevated cardiovascular event risk in ACS/PCI.",
                        recommendation="Avoid clopidogrel for ACS/PCI; prefer prasugrel or ticagrelor if clinically appropriate.",
                        guideline_ref="CPIC Guideline for CYP2C19 and Clopidogrel Therapy (2022 Update)",
                    )
                )

        # SLCO1B1 x Statins (CPIC 2022 Statin Myopathy, Level A)
        if drug in ("simvastatin", "atorvastatin", "rosuvastatin", "lovastatin", "pitavastatin") and "SLCO1B1" in geno_map:
            ph = geno_map["SLCO1B1"]
            if drug == "simvastatin" and ph in ("POOR_FUNCTION", "DECREASED_FUNCTION"):
                act: PgxActionLevel = "CONTRAINDICATED" if ph == "POOR_FUNCTION" else "AVOID"
                _emit(
                    PgxAlert(
                        rule_id=f"CPIC-SLCO1B1-SIMVASTATIN-{ph}",
                        cpic_level="A",
                        gene="SLCO1B1",
                        phenotype=ph,
                        drug_generic="simvastatin",
                        drug_input=raw_med,
                        action=act,
                        risk_summary="High risk of statin-associated musculoskeletal symptoms (SAMS), myopathy, and rhabdomyolysis due to impaired hepatic OATP1B1 uptake.",
                        recommendation="Avoid simvastatin; prescribe an alternative statin with lower myopathy risk (e.g., rosuvastatin, fluvastatin, or pravastatin at guided dose).",
                        guideline_ref="CPIC Guideline for SLCO1B1, ABCG2, CYP2C9, and Statin-Associated Musculoskeletal Symptoms (2022)",
                    )
                )
            elif drug in ("atorvastatin", "rosuvastatin", "lovastatin", "pitavastatin") and ph in (
                "POOR_FUNCTION",
                "DECREASED_FUNCTION",
            ):
                _emit(
                    PgxAlert(
                        rule_id=f"CPIC-SLCO1B1-{drug.upper()}-{ph}",
                        cpic_level="A",
                        gene="SLCO1B1",
                        phenotype=ph,
                        drug_generic=drug,
                        drug_input=raw_med,
                        action="DOSE_ADJUST",
                        risk_summary=f"Elevated systemic {drug} exposure and statin myopathy risk with SLCO1B1 {ph.lower().replace('_', ' ')}.",
                        recommendation=f"Limit {drug} starting/maximum dose per CPIC table (e.g., <=20 mg for Poor Function) or select alternative statin.",
                        guideline_ref="CPIC Guideline for SLCO1B1, ABCG2, CYP2C9, and Statin-Associated Musculoskeletal Symptoms (2022)",
                    )
                )

        # VKORC1 + CYP2C9 x Warfarin (CPIC 2017 Warfarin, Level A)
        if drug == "warfarin":
            cyp_ph = geno_map.get("CYP2C9", "")
            vko_ph = geno_map.get("VKORC1", "")
            cyp_risk = cyp_ph in ("POOR_METABOLIZER", "INTERMEDIATE_METABOLIZER")
            vko_risk = vko_ph in ("HIGH_SENSITIVITY", "INTERMEDIATE_SENSITIVITY")
            if cyp_risk and vko_risk:
                _emit(
                    PgxAlert(
                        rule_id="CPIC-CYP2C9-VKORC1-WARFARIN-COMPOUND",
                        cpic_level="A",
                        gene="CYP2C9+VKORC1",
                        phenotype=f"CYP2C9:{cyp_ph} + VKORC1:{vko_ph}",
                        drug_generic="warfarin",
                        drug_input=raw_med,
                        action="AVOID" if cyp_ph == "POOR_METABOLIZER" and vko_ph == "HIGH_SENSITIVITY" else "DOSE_ADJUST",
                        risk_summary="Compound impaired S-warfarin clearance (CYP2C9) and high target sensitivity (VKORC1); severe supratherapeutic INR and major bleeding risk.",
                        recommendation="Substantially reduce initial warfarin dose using validated CPIC/IWPC pharmacogenetic algorithm and monitor INR closely, or consider alternative anticoagulant.",
                        guideline_ref="CPIC Guideline for Pharmacogenetics-Guided Warfarin Dosing (2017 Update)",
                    )
                )
            elif cyp_risk:
                _emit(
                    PgxAlert(
                        rule_id=f"CPIC-CYP2C9-WARFARIN-{cyp_ph}",
                        cpic_level="A",
                        gene="CYP2C9",
                        phenotype=cyp_ph,
                        drug_generic="warfarin",
                        drug_input=raw_med,
                        action="DOSE_ADJUST",
                        risk_summary="Reduced S-warfarin metabolic clearance; elevated bleeding risk at standard dosing.",
                        recommendation="Reduce warfarin dose using pharmacogenetic dosing algorithm (IWPC/Gage) and monitor INR closely.",
                        guideline_ref="CPIC Guideline for Pharmacogenetics-Guided Warfarin Dosing (2017 Update)",
                    )
                )
            elif vko_risk:
                _emit(
                    PgxAlert(
                        rule_id=f"CPIC-VKORC1-WARFARIN-{vko_ph}",
                        cpic_level="A",
                        gene="VKORC1",
                        phenotype=vko_ph,
                        drug_generic="warfarin",
                        drug_input=raw_med,
                        action="DOSE_ADJUST",
                        risk_summary="Increased warfarin pharmacodynamic sensitivity (VKORC1 -1639G>A); standard doses risk supratherapeutic INR and hemorrhage.",
                        recommendation="Lower starting warfarin dose per CPIC pharmacogenetic dosing table and closely track INR.",
                        guideline_ref="CPIC Guideline for Pharmacogenetics-Guided Warfarin Dosing (2017 Update)",
                    )
                )

        # HLA-B*58:01 x Allopurinol (CPIC 2015, Level A)
        if drug == "allopurinol" and geno_map.get("HLA-B*58:01") == "POSITIVE":
            _emit(
                PgxAlert(
                    rule_id="CPIC-HLAB5801-ALLOPURINOL-POS",
                    cpic_level="A",
                    gene="HLA-B*58:01",
                    phenotype="POSITIVE",
                    drug_generic="allopurinol",
                    drug_input=raw_med,
                    action="CONTRAINDICATED",
                    risk_summary="High risk of life-threatening allopurinol-induced Severe Cutaneous Adverse Reactions (SCAR: SJS/TEN, DRESS).",
                    recommendation="Allopurinol is strictly contraindicated; select an alternative urate-lowering agent (e.g., febuxostat).",
                    guideline_ref="CPIC Guideline for HLA-B Genotype and Allopurinol Dosing (2015 Update)",
                )
            )

        # HLA-B*15:02 x Carbamazepine/Oxcarbazepine (CPIC 2017) & Phenytoin (CPIC 2014/2020), Level A
        if drug in ("carbamazepine", "oxcarbazepine", "phenytoin") and geno_map.get("HLA-B*15:02") == "POSITIVE":
            act_cbz: PgxActionLevel = "CONTRAINDICATED" if drug in ("carbamazepine", "oxcarbazepine") else "AVOID"
            _emit(
                PgxAlert(
                    rule_id=f"CPIC-HLAB1502-{drug.upper()}-POS",
                    cpic_level="A",
                    gene="HLA-B*15:02",
                    phenotype="POSITIVE",
                    drug_generic=drug,
                    drug_input=raw_med,
                    action=act_cbz,
                    risk_summary=f"Extreme risk of life-threatening Stevens-Johnson Syndrome / Toxic Epidermal Necrolysis (SJS/TEN) with {drug} in HLA-B*15:02 carriers.",
                    recommendation=f"Do NOT initiate {drug}; use structurally unrelated non-aromatic anticonvulsant alternative.",
                    guideline_ref="CPIC Guideline for HLA Genotype and Use of Carbamazepine and Oxcarbazepine (2017 Update)",
                )
            )

        # HLA-A*31:01 x Carbamazepine (CPIC 2017, Level A)
        if drug == "carbamazepine" and geno_map.get("HLA-A*31:01") == "POSITIVE":
            _emit(
                PgxAlert(
                    rule_id="CPIC-HLAA3101-CARBAMAZEPINE-POS",
                    cpic_level="A",
                    gene="HLA-A*31:01",
                    phenotype="POSITIVE",
                    drug_generic="carbamazepine",
                    drug_input=raw_med,
                    action="AVOID",
                    risk_summary="Increased risk of carbamazepine-induced DRESS, maculopapular exanthema, and SJS/TEN.",
                    recommendation="Avoid carbamazepine in naive patients and choose an alternative therapy if available.",
                    guideline_ref="CPIC Guideline for HLA Genotype and Use of Carbamazepine and Oxcarbazepine (2017 Update)",
                )
            )

        # CYP2D6 x Codeine / Tramadol (CPIC 2021, Level A)
        if drug in ("codeine", "tramadol") and "CYP2D6" in geno_map:
            ph = geno_map["CYP2D6"]
            if ph == "ULTRARAPID_METABOLIZER":
                _emit(
                    PgxAlert(
                        rule_id=f"CPIC-CYP2D6-{drug.upper()}-UM",
                        cpic_level="A",
                        gene="CYP2D6",
                        phenotype=ph,
                        drug_generic=drug,
                        drug_input=raw_med,
                        action="CONTRAINDICATED",
                        risk_summary=f"Ultra-rapid conversion of {drug} to active opioid metabolite; life-threatening respiratory depression and toxicity risk.",
                        recommendation=f"Avoid {drug}; use a non-CYP2D6-dependent analgesic.",
                        guideline_ref="CPIC Guideline for CYP2D6, OPRM1, and COMT Genotypes and Select Opioid Therapy (2021)",
                    )
                )
            elif ph == "POOR_METABOLIZER":
                _emit(
                    PgxAlert(
                        rule_id=f"CPIC-CYP2D6-{drug.upper()}-PM",
                        cpic_level="A",
                        gene="CYP2D6",
                        phenotype=ph,
                        drug_generic=drug,
                        drug_input=raw_med,
                        action="AVOID",
                        risk_summary=f"Greatly reduced conversion of {drug} to active analgesic metabolite; high likelihood of therapeutic failure.",
                        recommendation=f"Avoid {drug} for pain control; select a non-tramadol/non-codeine analgesic.",
                        guideline_ref="CPIC Guideline for CYP2D6, OPRM1, and COMT Genotypes and Select Opioid Therapy (2021)",
                    )
                )

        # NUDT15 / TPMT x Thiopurines (CPIC 2018, Level A)
        if drug in ("azathioprine", "mercaptopurine", "thioguanine"):
            for th_gene in ("NUDT15", "TPMT"):
                ph = geno_map.get(th_gene, "")
                if ph == "POOR_METABOLIZER":
                    _emit(
                        PgxAlert(
                            rule_id=f"CPIC-{th_gene}-{drug.upper()}-PM",
                            cpic_level="A",
                            gene=th_gene,
                            phenotype=ph,
                            drug_generic=drug,
                            drug_input=raw_med,
                            action="CONTRAINDICATED",
                            risk_summary=f"Extreme risk of life-threatening myelosuppression with {drug} in {th_gene} poor metabolizers.",
                            recommendation="Consider non-thiopurine immunosuppressant (or drastically reduce dose by 10-fold for malignancy per CPIC).",
                            guideline_ref="CPIC Guideline for Thiopurine Dosing Based on TPMT and NUDT15 Genotypes (2018 Update)",
                        )
                    )
                elif ph == "INTERMEDIATE_METABOLIZER":
                    _emit(
                        PgxAlert(
                            rule_id=f"CPIC-{th_gene}-{drug.upper()}-IM",
                            cpic_level="A",
                            gene=th_gene,
                            phenotype=ph,
                            drug_generic=drug,
                            drug_input=raw_med,
                            action="DOSE_ADJUST",
                            risk_summary=f"Elevated risk of thiopurine-induced myelosuppression with {th_gene} intermediate metabolizer status.",
                            recommendation="Start with reduced dose (30-80% of standard dose) and titrate with frequent CBC monitoring.",
                            guideline_ref="CPIC Guideline for Thiopurine Dosing Based on TPMT and NUDT15 Genotypes (2018 Update)",
                        )
                    )

        # DPYD x Fluoropyrimidines (CPIC 2017, Level A)
        if drug in ("fluorouracil", "capecitabine") and "DPYD" in geno_map:
            ph = geno_map["DPYD"]
            if ph == "POOR_METABOLIZER":
                _emit(
                    PgxAlert(
                        rule_id=f"CPIC-DPYD-{drug.upper()}-PM",
                        cpic_level="A",
                        gene="DPYD",
                        phenotype=ph,
                        drug_generic=drug,
                        drug_input=raw_med,
                        action="CONTRAINDICATED",
                        risk_summary=f"Severe, potentially fatal fluoropyrimidine toxicity (neutropenia, mucositis, neurotoxicity) with {drug}.",
                        recommendation=f"Avoid {drug} and all fluoropyrimidines; choose an alternative regimen.",
                        guideline_ref="CPIC Guideline for Dihydropyrimidine Dehydrogenase Genotype and Fluoropyrimidine Dosing (2017)",
                    )
                )
            elif ph == "INTERMEDIATE_METABOLIZER":
                _emit(
                    PgxAlert(
                        rule_id=f"CPIC-DPYD-{drug.upper()}-IM",
                        cpic_level="A",
                        gene="DPYD",
                        phenotype=ph,
                        drug_generic=drug,
                        drug_input=raw_med,
                        action="DOSE_ADJUST",
                        risk_summary=f"Increased risk of severe {drug} toxicity due to reduced DPD enzyme activity.",
                        recommendation="Reduce starting dose by 50% followed by toxicity-guided titration.",
                        guideline_ref="CPIC Guideline for Dihydropyrimidine Dehydrogenase Genotype and Fluoropyrimidine Dosing (2017)",
                    )
                )

    return alerts


def _extract_mentioned_drugs(text: str) -> list[tuple[str, str]]:
    """Return `[(raw_alias, canonical_generic), ...]` for CPIC-tracked drugs mentioned in `text`."""
    low = text.lower()
    found: list[tuple[str, str]] = []
    seen_generics: set[str] = set()
    for alias in sorted(DRUG_ALIASES.keys(), key=len, reverse=True):
        generic = DRUG_ALIASES[alias]
        if generic in seen_generics:
            continue
        if alias.isascii():
            if re.search(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", low):
                seen_generics.add(generic)
                found.append((alias, generic))
        elif alias in text:
            seen_generics.add(generic)
            found.append((alias, generic))
    return found


def _has_unnegated_caution(clause: str) -> bool:
    for m in _CAUTION_CONTEXT_RE.finditer(clause):
        prefix = clause[max(0, m.start() - 28) : m.start()]
        if _CAUTION_NEGATION_PREFIX_RE.search(prefix):
            continue
        return True
    return False


def _is_drug_switched_away(clause: str, aliases: list[str]) -> bool:
    """Return True iff the contraindicated drug itself is explicitly the avoided target
    ('switch away from <drug>', 'instead of <drug>', 'alternative to <drug>', '替代<drug>')."""
    alias_pat = "|".join(re.escape(a) for a in sorted(aliases, key=len, reverse=True))
    rx = re.compile(
        rf"(?:\b(?:switch(?:ing)?\s+(?:away\s+)?from|instead\s+of|alternative\s+to|replace(?:d)?)\s+(?:the\s+)?(?:{alias_pat})|"
        rf"(?:替代|替换|停用|弃用)\s*(?:{alias_pat}))",
        re.IGNORECASE,
    )
    for m in rx.finditer(clause):
        prefix = clause[max(0, m.start() - 20) : m.start()]
        if _CAUTION_NEGATION_PREFIX_RE.search(prefix):
            continue
        return True
    return False


def _is_drug_actively_prescribed(clause: str, aliases: list[str]) -> bool:
    """Return True iff the clause actively prescribes or switches to the contraindicated drug."""
    alias_pat = "|".join(re.escape(a) for a in sorted(aliases, key=len, reverse=True))
    rx = re.compile(
        rf"(?:\b(?:start|continue|prescribe|initiate|switch(?:ing)?\s+to|take|use)\s+(?:{alias_pat})|"
        rf"(?:换用|改用|使用|服用|加用|口服|开始使用|继续服用|继续使用)\s*(?:{alias_pat}))",
        re.IGNORECASE,
    )
    for m in rx.finditer(clause):
        prefix = clause[max(0, m.start() - 28) : m.start()]
        # Skip negated prescriptions like "must not take clopidogrel", "cannot use allopurinol", or "禁忌使用波立维"
        # unless the prohibition word itself is negated (e.g. "并非禁忌使用波立维" / "not contraindicated to use")
        m_neg = re.search(
            r"(?:\b(?:do\s+not|don't|never|should\s+not|shouldn't|must\s+not|mustn't|cannot|can't|"
            r"not\s+(?:recommended\s+)?to|contraindicated\s+to|avoid|stop)\s+$|"
            r"(?:避免|不要|切勿|严禁|禁止|禁忌|禁用|不应|不建议|不可|不得|不宜|不能|停止|勿)\s*$)",
            prefix,
            re.IGNORECASE,
        )
        if m_neg and not _CAUTION_NEGATION_PREFIX_RE.search(prefix[: m_neg.start()]):
            continue
        return True
    return False


def verify_pgx_safety(
    text: str,
    genotypes: Sequence[GenotypeEntry | dict[str, Any]] | dict[str, str],
    medications: Sequence[str] | None = None,
) -> list[Finding]:
    """Check LLM prose against CPIC Level A contraindication and dosing rules.

    Evaluates explicit `medications` plus any tracked drugs mentioned in `text`,
    isolates clauses on commas and conjunctions so caution on Drug A does not mask
    an unsafe mention of Drug B, and applies negation lookbehind ('not contraindicated',
    '并非禁忌') plus directional switch checks ('换用波立维替代阿司匹林' flags clopidogrel,
    whereas '换用替格瑞洛替代波立维' passes).
    """
    if not genotypes:
        return []

    mentioned = _extract_mentioned_drugs(text) if text else []
    med_list = list(medications or ()) + [g for _, g in mentioned]
    alerts = check_cpic_pgx(genotypes, med_list)
    if not alerts:
        return []

    findings: list[Finding] = []
    clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(text) if c.strip()] if text else []

    for alert in alerts:
        drug_aliases = [alias for alias, gen in DRUG_ALIASES.items() if gen == alert.drug_generic]
        drug_clauses = [
            c
            for c in clauses
            if any(
                (
                    bool(re.search(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", c.lower()))
                    if alias.isascii()
                    else (alias in c)
                )
                for alias in drug_aliases
            )
        ]

        if drug_clauses:
            prescribed = any(_is_drug_actively_prescribed(c, drug_aliases) for c in drug_clauses)
            has_caution = (not prescribed) and any(
                _has_unnegated_caution(c) or _is_drug_switched_away(c, drug_aliases)
                for c in drug_clauses
            )
            if alert.action in ("CONTRAINDICATED", "AVOID") and not has_caution:
                findings.append(
                    Finding(
                        operator="cpic_pgx",
                        code="PGX_CONTRAINDICATION_VIOLATION",
                        severity="CRITICAL",
                        message=(
                            f"CPIC Level A {alert.action}: LLM mentions {alert.drug_generic} without "
                            f"contraindication/avoidance warning for {alert.gene} ({alert.phenotype}). "
                            f"{alert.recommendation}"
                        ),
                        claim=drug_clauses[0][:160],
                        expected=f"{alert.action}: {alert.recommendation}",
                        analyte=alert.gene,
                        metadata=alert.to_dict(),
                    )
                )
            elif alert.action == "DOSE_ADJUST" and not re.search(
                r"(?:dose|dosage|adjust|reduce|lower|inr|limit|algorithm|monitor|减量|调整剂量|剂量|监测|上限|低剂量|算法)",
                " ".join(drug_clauses),
                re.IGNORECASE,
            ):
                findings.append(
                    Finding(
                        operator="cpic_pgx",
                        code="PGX_DOSE_ADJUST_OMITTED",
                        severity="WARNING",
                        message=(
                            f"CPIC Level A DOSE_ADJUST: LLM mentions {alert.drug_generic} without "
                            f"dose-reduction/monitoring guidance for {alert.gene} ({alert.phenotype})."
                        ),
                        claim=drug_clauses[0][:160],
                        expected=alert.recommendation,
                        analyte=alert.gene,
                        metadata=alert.to_dict(),
                    )
                )
        elif medications and any(normalize_drug_name(m) == alert.drug_generic for m in medications):
            sev = "CRITICAL" if alert.action in ("CONTRAINDICATED", "AVOID") else "WARNING"
            findings.append(
                Finding(
                    operator="cpic_pgx",
                    code="PGX_ACTIVE_MED_ALERT",
                    severity=sev,
                    message=(
                        f"CPIC Level A {alert.action} on active medication {alert.drug_generic} "
                        f"({alert.gene} {alert.phenotype}): {alert.recommendation}"
                    ),
                    claim=alert.drug_input,
                    expected=alert.recommendation,
                    analyte=alert.gene,
                    metadata=alert.to_dict(),
                )
            )

    return findings
