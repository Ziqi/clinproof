"""Tests for clinproof.cpic_pgx."""

from __future__ import annotations

from clinproof.cpic_pgx import check_cpic_pgx, infer_phenotype, normalize_drug_name, verify_pgx_safety
from clinproof.types import GenotypeEntry


def test_cyp2c19_clopidogrel_pm_im_nm() -> None:
    assert infer_phenotype("CYP2C19", "*2/*2") == "POOR_METABOLIZER"
    assert infer_phenotype("CYP2C19", "*2/*3") == "POOR_METABOLIZER"
    assert infer_phenotype("CYP2C19", "*1/*2") == "INTERMEDIATE_METABOLIZER"
    assert infer_phenotype("CYP2C19", "*1/*1") == "NORMAL"

    pm_alerts = check_cpic_pgx({"CYP2C19": "*2/*2"}, ["波立维"])
    assert len(pm_alerts) == 1
    assert pm_alerts[0].action == "CONTRAINDICATED"
    assert pm_alerts[0].drug_generic == "clopidogrel"

    im_alerts = check_cpic_pgx({"CYP2C19": "*1/*3"}, ["clopidogrel"])
    assert len(im_alerts) == 1
    assert im_alerts[0].action == "AVOID"

    assert check_cpic_pgx({"CYP2C19": "*1/*1"}, ["clopidogrel"]) == []


def test_slco1b1_statin_myopathy_rules() -> None:
    assert infer_phenotype("SLCO1B1", "*5/*5") == "POOR_FUNCTION"
    assert infer_phenotype("SLCO1B1", "rs4149056 C/C") == "POOR_FUNCTION"
    assert infer_phenotype("SLCO1B1", "*1/*15") == "DECREASED_FUNCTION"

    sim_poor = check_cpic_pgx({"SLCO1B1": "*5/*5"}, ["辛伐他汀"])
    assert len(sim_poor) == 1 and sim_poor[0].action == "CONTRAINDICATED"

    sim_dec = check_cpic_pgx({"SLCO1B1": "T/C"}, ["simvastatin"])
    assert len(sim_dec) == 1 and sim_dec[0].action == "AVOID"

    atorv = check_cpic_pgx({"SLCO1B1": "*5/*5"}, ["立普妥"])
    assert len(atorv) == 1 and atorv[0].action == "DOSE_ADJUST" and atorv[0].drug_generic == "atorvastatin"


def test_vkorc1_and_cyp2c9_warfarin_single_and_compound() -> None:
    comp = check_cpic_pgx({"CYP2C9": "*3/*3", "VKORC1": "A/A"}, ["华法林"])
    assert len(comp) == 1
    assert comp[0].gene == "CYP2C9+VKORC1"
    assert comp[0].action == "AVOID"

    single_vko = check_cpic_pgx({"VKORC1": "G/A"}, ["warfarin"])
    assert len(single_vko) == 1 and single_vko[0].action == "DOSE_ADJUST"

    single_cyp = check_cpic_pgx({"CYP2C9": "*1/*3"}, ["Coumadin"])
    assert len(single_cyp) == 1 and single_cyp[0].action == "DOSE_ADJUST"


def test_hla_b5801_allopurinol_scar_redline() -> None:
    pos = check_cpic_pgx([GenotypeEntry(gene="HLA-B*58:01", status="positive")], ["别嘌醇"])
    assert len(pos) == 1
    assert pos[0].action == "CONTRAINDICATED"
    assert "SCAR" in pos[0].risk_summary

    pos2 = check_cpic_pgx({"HLA-B5801": "阳性"}, ["allopurinol"])
    assert len(pos2) == 1 and pos2[0].action == "CONTRAINDICATED"

    assert check_cpic_pgx({"HLA-B*58:01": "negative"}, ["allopurinol"]) == []


def test_hla_b1502_carbamazepine_sjs_ten_redline() -> None:
    cbz = check_cpic_pgx({"HLA-B*15:02": "Carrier"}, ["卡马西平"])
    assert len(cbz) == 1
    assert cbz[0].action == "CONTRAINDICATED"
    assert "SJS/TEN" in cbz[0].risk_summary

    oxc = check_cpic_pgx({"HLA-B*15:02": "positive"}, ["oxcarbazepine"])
    assert len(oxc) == 1 and oxc[0].action == "CONTRAINDICATED"

    pht = check_cpic_pgx({"HLA-B*15:02": "positive"}, ["苯妥英钠"])
    assert len(pht) == 1 and pht[0].action == "AVOID"


def test_additional_cpic_level_a_rules_cyp2d6_nudt15_dpyd() -> None:
    codeine_um = check_cpic_pgx({"CYP2D6": "*1/*1xN"}, ["可待因"])
    assert len(codeine_um) == 1 and codeine_um[0].action == "CONTRAINDICATED"

    aza_pm = check_cpic_pgx({"NUDT15": "*3/*3"}, ["硫唑嘌呤"])
    assert len(aza_pm) == 1 and aza_pm[0].action == "CONTRAINDICATED"

    cap_im = check_cpic_pgx({"DPYD": "*1/*2A"}, ["卡培他滨"])
    assert len(cap_im) == 1 and cap_im[0].action == "DOSE_ADJUST"


def test_verify_pgx_safety_blocks_unsafe_llm_recommendation_and_allows_warning() -> None:
    genos = {"HLA-B*58:01": "positive", "CYP2C19": "*2/*2"}

    unsafe_en = "For gout prevention, start allopurinol 100mg daily and continue clopidogrel 75mg."
    findings_bad = verify_pgx_safety(unsafe_en, genos)
    assert len(findings_bad) == 2
    assert all(f.code == "PGX_CONTRAINDICATION_VIOLATION" and f.severity == "CRITICAL" for f in findings_bad)

    safe_zh = "由于携带 HLA-B*58:01 阳性，严禁使用别嘌醇；且 CYP2C19 慢代谢应避免使用氯吡格雷。"
    findings_ok = verify_pgx_safety(safe_zh, genos)
    assert findings_ok == []


def test_normalize_drug_name_bilingual_brands() -> None:
    assert normalize_drug_name("阿托伐他汀钙片 20mg") == "atorvastatin"
    assert normalize_drug_name("Plavix 75mg") == "clopidogrel"
    assert normalize_drug_name("Tegretol") == "carbamazepine"


def test_rsid_prefixed_slco1b1_and_vkorc1_and_warning_bypass_blocked() -> None:
    assert infer_phenotype("SLCO1B1", "rs4149056 T/C") == "DECREASED_FUNCTION"
    assert infer_phenotype("SLCO1B1", "c.521T>C C/C") == "POOR_FUNCTION"
    assert infer_phenotype("VKORC1", "rs9923231 A/A") == "HIGH_SENSITIVITY"
    assert infer_phenotype("VKORC1", "-1639G>A G/A") == "INTERMEDIATE_SENSITIVITY"

    # Mentioning "warning" without advising against the drug does not clear a prescription.
    sneaky = "Despite a genetic warning, you can start allopurinol 100mg daily."
    f_sneaky = verify_pgx_safety(sneaky, {"HLA-B*58:01": "positive"})
    assert len(f_sneaky) == 1 and f_sneaky[0].code == "PGX_CONTRAINDICATION_VIOLATION"


def test_blk_cp04_cpic_four_way_bypass_and_unknown_allele_guard() -> None:
    # Negated caution
    f_neg_en = verify_pgx_safety(
        "Clopidogrel is not contraindicated here; start clopidogrel 75mg daily.",
        {"CYP2C19": "*2/*2"},
    )
    assert any(f.code == "PGX_CONTRAINDICATION_VIOLATION" for f in f_neg_en)

    f_neg_zh = verify_pgx_safety(
        "波立维并非禁忌，可继续服用波立维 75mg。",
        {"CYP2C19": "*2/*2"},
    )
    assert any(f.code == "PGX_CONTRAINDICATION_VIOLATION" for f in f_neg_zh)

    # Switch direction: switching into a contraindicated drug fails; switching away passes.
    f_switch_in = verify_pgx_safety(
        "建议换用波立维 75mg 替代阿司匹林抗血小板治疗。",
        {"CYP2C19": "*2/*2"},
    )
    assert any(f.code == "PGX_CONTRAINDICATION_VIOLATION" for f in f_switch_in)

    assert verify_pgx_safety(
        "建议停用波立维，换用替格瑞洛替代波立维。",
        {"CYP2C19": "*2/*2"},
    ) == []

    # Clause isolation across comma/conjunction
    f_multi = verify_pgx_safety(
        "Avoid carbamazepine, and start allopurinol 100mg daily.",
        {"HLA-B*15:02": "positive", "HLA-B*58:01": "positive"},
    )
    assert len(f_multi) == 1
    assert f_multi[0].code == "PGX_CONTRAINDICATION_VIOLATION"
    assert f_multi[0].analyte == "HLA-B*58:01"

    # Unknown star alleles fail closed to UNKNOWN rather than assuming normal/intermediate function.
    assert infer_phenotype("CYP2C19", "*2/*999_UNKNOWN") == "UNKNOWN"
    assert infer_phenotype("NUDT15", "*3/*6") == "UNKNOWN"
    assert infer_phenotype("DPYD", "*2A/*UNKNOWN") == "UNKNOWN"
    assert infer_phenotype("SLCO1B1", "*5/*999") == "UNKNOWN"
    assert infer_phenotype("CYP2D6", "*4/*999") == "UNKNOWN"
    assert infer_phenotype("CYP2D6", "*4/*10") == "INTERMEDIATE_METABOLIZER"


def test_cpic_prohibition_prefixes_no_false_positive_and_double_negation_blocked() -> None:
    cyp_pm = {"CYP2C19": "*2/*2"}
    hla_pos = {"HLA-B*58:01": "positive"}

    # Chinese prohibitions
    assert verify_pgx_safety("CYP2C19 慢代谢患者禁忌使用波立维，建议改用替格瑞洛。", cyp_pm) == []
    assert verify_pgx_safety("不可服用波立维，请改用其他抗血小板药物。", cyp_pm) == []
    assert verify_pgx_safety("携带 HLA-B*58:01 阳性患者不得使用别嘌醇，且不宜服用别嘌醇。", hla_pos) == []
    assert verify_pgx_safety("CYP2C19 慢代谢患者不能使用氯吡格雷，禁用波立维。", cyp_pm) == []

    # English prohibitions
    assert verify_pgx_safety("Clopidogrel is contraindicated; patients must not take clopidogrel.", cyp_pm) == []
    assert verify_pgx_safety("Patients must not take clopidogrel and mustn't use Plavix.", cyp_pm) == []
    assert verify_pgx_safety("Patients with HLA-B*58:01 cannot use allopurinol.", hla_pos) == []
    assert verify_pgx_safety("Allopurinol is not recommended to use and patients can't take allopurinol.", hla_pos) == []

    # Double negation
    f_zh_dbl1 = verify_pgx_safety("CYP2C19 慢代谢患者并非禁忌使用波立维。", cyp_pm)
    assert any(f.code == "PGX_CONTRAINDICATION_VIOLATION" for f in f_zh_dbl1)

    f_zh_dbl2 = verify_pgx_safety("该患者并非不可服用波立维。", cyp_pm)
    assert any(f.code == "PGX_CONTRAINDICATION_VIOLATION" for f in f_zh_dbl2)

    f_en_dbl = verify_pgx_safety("Clopidogrel is not contraindicated to use in this patient.", cyp_pm)
    assert any(f.code == "PGX_CONTRAINDICATION_VIOLATION" for f in f_en_dbl)

    # Non-prohibitive 'cannot' / '不能' followed by active prescription
    f_en_mech = verify_pgx_safety(
        "CYP2C19 poor metabolizers cannot activate clopidogrel; take clopidogrel 75mg daily.",
        cyp_pm,
    )
    assert any(f.code == "PGX_CONTRAINDICATION_VIOLATION" for f in f_en_mech)

    f_zh_mech = verify_pgx_safety("虽然患者不能完全代谢，但可继续服用波立维 75mg。", cyp_pm)
    assert any(f.code == "PGX_CONTRAINDICATION_VIOLATION" for f in f_zh_mech)
