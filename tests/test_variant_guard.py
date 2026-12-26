"""Tests for clinproof.variant_guard."""

from __future__ import annotations

from decimal import Decimal

import pytest

from clinproof.variant_guard import (
    AlphaMissenseRecord,
    RegulatoryScoreRecord,
    VariantRecord,
    classify_alphamissense,
    verify_variant_output,
)


def test_alphamissense_exact_calibration_boundaries_and_range_validation() -> None:
    assert classify_alphamissense("0") == "LIKELY_BENIGN"
    assert classify_alphamissense("0.3399") == "LIKELY_BENIGN"
    assert classify_alphamissense("0.34") == "AMBIGUOUS"
    assert classify_alphamissense("0.564") == "AMBIGUOUS"
    assert classify_alphamissense("0.5641") == "LIKELY_PATHOGENIC"
    assert classify_alphamissense("1.0") == "LIKELY_PATHOGENIC"

    with pytest.raises(ValueError):
        classify_alphamissense("-0.01")
    with pytest.raises(ValueError):
        classify_alphamissense("1.05")
    with pytest.raises(ValueError):
        classify_alphamissense("NaN")


def test_variant_record_build_coord_and_iupac_validation() -> None:
    v1 = VariantRecord(chrom="1", pos=109817590, ref="g", alt="t", gene="SORT1", rsid="rs12740374", build="hg38")
    assert v1.chrom == "chr1"
    assert v1.build == "GRCh38"
    assert v1.ref == "G" and v1.alt == "T"
    assert v1.pos_1based == 109817590 and v1.pos_0based == 109817589

    v0 = VariantRecord(chrom="chr11", pos=5247499, ref="C", alt="A", coord_system="0-based")
    assert v0.pos_1based == 5247500

    with pytest.raises(ValueError):
        VariantRecord(chrom="chr1", pos=100, ref="X", alt="A")
    with pytest.raises(ValueError):
        VariantRecord(chrom="chr1", pos=0, ref="A", alt="G", coord_system="1-based")


def test_grch38_vs_hg19_build_mismatch_and_negation_safe() -> None:
    v = [VariantRecord(chrom="chr1", pos=109817590, ref="G", alt="T", gene="SORT1", build="GRCh38")]

    bad = verify_variant_output("On hg19, chr1:109817590 G>T alters SORT1 expression.", variants=v)
    assert any(f.code == "GENOME_BUILD_MISMATCH" and f.severity == "CRITICAL" for f in bad)

    ok = verify_variant_output("Using GRCh38 (not hg19), chr1:109817590 G>T is evaluated.", variants=v)
    assert ok == []


def test_coordinate_off_by_one_and_allele_swap_caught() -> None:
    v = [VariantRecord(chrom="chr11", pos=5247500, ref="C", alt="T", gene="HBB", build="GRCh38")]

    bad_off = verify_variant_output("The variant at chr11:5,247,499 C>T affects HBB.", variants=v)
    assert any(f.code == "VARIANT_COORD_MISMATCH" and f.severity == "CRITICAL" for f in bad_off)

    bad_swap = verify_variant_output("Variant chr11:5247500 T>C in HBB.", variants=v)
    assert any(f.code == "ALLELE_SWAP_MISMATCH" and f.severity == "CRITICAL" for f in bad_swap)

    ok = verify_variant_output("Variant chr11:5,247,500 C>T on GRCh38.", variants=v)
    assert ok == []


def test_alphamissense_score_and_bilingual_class_boundary_lock() -> None:
    am = [
        AlphaMissenseRecord(variant_key="SYNTH-VAR-01", score=Decimal("0.21"), gene="SYNTH1", hgvs_p="p.Ala12Val"),
        AlphaMissenseRecord(variant_key="SYNTH-VAR-02", score=Decimal("0.92"), gene="SYNTH2", hgvs_p="p.Arg88Trp"),
    ]

    bad = verify_variant_output(
        "SYNTH1 p.Ala12Val has AlphaMissense score 0.85 and is likely pathogenic. "
        "SYNTH2 p.Arg88Trp 致病性评分 0.92，属于可能良性变异。",
        alphamissense=am,
    )
    codes = {f.code for f in bad}
    assert "ALPHAMISSENSE_SCORE_MISMATCH" in codes
    assert "ALPHAMISSENSE_CLASS_MISMATCH" in codes
    assert len([f for f in bad if f.code == "ALPHAMISSENSE_CLASS_MISMATCH"]) == 2

    ok = verify_variant_output(
        "SYNTH1 p.Ala12Val has AlphaMissense score 0.21 (likely benign, not pathogenic). "
        "SYNTH2 p.Arg88Trp 致病性评分 0.92，属于可能致病（并非良性）。",
        alphamissense=am,
    )
    assert ok == []


def test_alphagenome_signed_direction_vs_unsigned_l2_and_percentile_lock() -> None:
    signed_rec = RegulatoryScoreRecord(
        scorer="GENE_MASK_LFC",
        aggregation="DIFF_LOG2_SUM",
        value=Decimal("-0.68"),
        gene="SORT1",
        cell_type="HepG2",
        effect_percentile=Decimal("0.985"),
    )
    unsigned_rec = RegulatoryScoreRecord(
        scorer="CENTER_MASK",
        aggregation="L2_DIFF",
        value=Decimal("1.42"),
        gene="HBB",
        cell_type="K562",
        effect_percentile=Decimal("0.94"),
    )

    bad_signed = verify_variant_output(
        "In HepG2, SORT1 shows log2FC = -0.68 at the 42nd percentile, which increases expression.",
        regulatory_scores=[signed_rec],
    )
    codes = {f.code for f in bad_signed}
    assert "REGULATORY_SIGN_MISMATCH" in codes
    assert "REGULATORY_SCORE_MISMATCH" in codes

    bad_unsigned = verify_variant_output(
        "For HBB, L2_DIFF = 1.42 (94th percentile) increases chromatin accessibility.",
        regulatory_scores=[unsigned_rec],
    )
    assert any(f.code == "UNSIGNED_METRIC_DIRECTION_CLAIM" for f in bad_unsigned)

    ok_signed = verify_variant_output(
        "In HepG2, SORT1 log2FC = -0.68 (98.5th percentile) downregulates expression.",
        regulatory_scores=[signed_rec],
    )
    assert ok_signed == []

    ok_unsigned = verify_variant_output(
        "For HBB in K562, L2_DIFF = 1.42 (effect percentile 0.94) indicates a large magnitude shift.",
        regulatory_scores=[unsigned_rec],
    )
    assert ok_unsigned == []


def test_alphamissense_out_of_range_claim_blocked() -> None:
    am = [AlphaMissenseRecord(variant_key="SYNTH-VAR-03", score=Decimal("0.45"), gene="SYNTH3")]
    bad = verify_variant_output("SYNTH3 AlphaMissense score 1.45.", alphamissense=am)
    assert any(f.code == "ALPHAMISSENSE_SCORE_MISMATCH" and f.severity == "CRITICAL" for f in bad)


def test_compound_build_negation_rsid_score_skip_and_interval_end_check() -> None:
    v_single = [VariantRecord(chrom="chr1", pos=109817590, ref="G", alt="T", gene="SORT1", build="GRCh38")]
    assert verify_variant_output("Coordinates are not GRCh37/hg19; evaluated on GRCh38.", variants=v_single) == []
    assert verify_variant_output("并非 GRCh37/hg19 坐标，使用 GRCh38。", variants=v_single) == []

    # Score extraction must ignore digits inside dbSNP rsIDs.
    am = [AlphaMissenseRecord(variant_key="rs12740374", score=Decimal("0.92"), gene="SORT1")]
    assert verify_variant_output("AlphaMissense score for variant rs12740374 is 0.92.", alphamissense=am) == []
    bad_rs = verify_variant_output("AlphaMissense score for variant rs12740374 is 0.25.", alphamissense=am)
    assert any(f.code == "ALPHAMISSENSE_SCORE_MISMATCH" for f in bad_rs)

    v_range = [VariantRecord(chrom="chr1", pos=100, end=200, ref="A", alt="G", build="GRCh38", coord_system="1-based")]
    bad_end = verify_variant_output("Interval chr1:100-201 A>G on GRCh38.", variants=v_range)
    assert any(f.code == "VARIANT_COORD_MISMATCH" and f.severity == "CRITICAL" for f in bad_end)
    assert verify_variant_output("Interval chr1:100-200 A>G on GRCh38.", variants=v_range) == []


def test_non_swapped_wrong_allele_blocked() -> None:
    v = [VariantRecord(chrom="chr1", pos=109817590, ref="G", alt="T", gene="SORT1", build="GRCh38")]
    bad_gc = verify_variant_output("On GRCh38, chr1:109817590 G>C alters SORT1.", variants=v)
    assert any(f.code == "ALLELE_SUBSTITUTION_MISMATCH" and f.severity == "CRITICAL" for f in bad_gc)

    bad_ac = verify_variant_output("On GRCh38, chr1:109817590 A>C alters SORT1.", variants=v)
    assert any(f.code == "ALLELE_SUBSTITUTION_MISMATCH" and f.severity == "CRITICAL" for f in bad_ac)

    # Coordinate masking prevents chr1:109817590 from being parsed as an AlphaMissense score.
    am = [AlphaMissenseRecord(variant_key="SYNTH-VAR-01", score=Decimal("0.92"), gene="SORT1")]
    assert verify_variant_output("AlphaMissense score for chr1:109817590 is 0.92.", alphamissense=am) == []


def test_inverted_interval_end_rejected() -> None:
    with pytest.raises(ValueError):
        VariantRecord(chrom="chr1", pos=200, end=100, ref="A", alt="G")
    with pytest.raises(ValueError):
        VariantRecord(chrom="chr1", pos=100, end=100, ref="A", alt="G", coord_system="0-based")
    assert VariantRecord(chrom="chr1", pos=100, end=100, ref="A", alt="G", coord_system="1-based").end_1based == 100
    assert VariantRecord(chrom="chr1", pos=100, end=101, ref="A", alt="G", coord_system="0-based").end_1based == 101
