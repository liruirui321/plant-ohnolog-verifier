#!/usr/bin/env python3
"""Aim 4 v3 (Season 3 · v8/v9) Ring 2/5, ATAC, Dual-Clade Ring 5 & CRISPR Macro De-Bias Test Suite."""

from __future__ import annotations

import filecmp
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_generator.build_hypothesis_gazing_v1 import read_fasta
from verifier.grader_aim4_s3 import TASK_DIR, _canonical_gene_family, _score_aim4_s3

TRUTH_DIR = TASK_DIR / "tests" / "hidden_truth"

ORIG_RING5_COLS = [
    "species",
    "synteny_block_id",
    "copy_a_with_exapted_te",
    "copy_a_chr",
    "copy_a_tss",
    "copy_a_strand",
    "copy_a_n_exapted_te_cres",
    "copy_b_without_exapted_te",
    "copy_b_chr",
    "copy_b_tss",
    "copy_b_strand",
    "copy_b_n_exapted_te_cres",
    "lead_te_chrom",
    "lead_te_te_start_bp",
    "lead_te_te_end_bp",
    "lead_te_te_len_bp",
    "lead_te_superfamily",
    "lead_te_dist_to_tss_bp",
    "lead_te_has_starr",
    "lead_te_has_scatac",
    "lead_te_has_loop3d",
    "lead_te_n_wetlab_modalities",
]


def test_rice_ring2_rna_lock_coverage_restored() -> None:
    """Rice has real has_rna_lock_truth == 1 coverage > 0 in both dev and private."""
    for split in ("dev", "private"):
        gt = pd.read_parquet(TRUTH_DIR / f"{split}_gazing_5ring_truth.parquet")
        rice = gt[gt["species_hidden"] == "oryza_sativa"]
        n_loci = rice["locus_id"].nunique()
        assert n_loci == 50
        loc_rna = rice.groupby("locus_id")["has_rna_lock_truth"].max()
        assert int(loc_rna.sum()) > 0, f"Expected Rice Ring 2 coverage > 0 in {split}"
        # Every row with has_rna_lock_truth == 1 must carry LOCKED or RELAXED (never UNKNOWN)
        rice_cov = rice[rice["has_rna_lock_truth"] == 1]
        assert set(rice_cov["dosage_zone"].unique()).issubset({"LOCKED", "RELAXED"})
        assert (rice_cov["locus_rna_breadth"] >= 0.0).all()
        assert (rice_cov["locus_rna_breadth"] <= 1.0).all()
        assert (
            rice_cov.loc[rice_cov["dosage_zone"] == "LOCKED", "is_locked_zone"] == 1
        ).all()
        assert (
            rice_cov.loc[rice_cov["dosage_zone"] == "RELAXED", "is_locked_zone"] == 0
        ).all()


def test_soybean_and_sorghum_real_atac_and_dark_cre_consistency() -> None:
    """Soybean & Sorghum have real ATAC open hits > 0 and consistent is_dark_cre."""
    for split in ("dev", "private"):
        gt = pd.read_parquet(TRUTH_DIR / f"{split}_gazing_5ring_truth.parquet")
        for sp in ("glycine_max", "sorghum_bicolor"):
            sub = gt[gt["species_hidden"] == sp]
            assert sub["locus_id"].nunique() == 50
            assert int((sub["is_open_in_atac"] == 1).sum()) > 0, (
                f"Expected real ATAC open hits > 0 for {sp} in {split}"
            )
            assert (sub["is_open_in_multi_atac"] == sub["is_open_in_atac"]).all()
            expected_dark = ((sub["has_cns"] == 1) & (sub["is_open_in_atac"] == 0)).astype(int)
            assert (sub["is_dark_cre"].astype(int) == expected_dark).all(), (
                f"is_dark_cre mismatch for {sp} in {split}"
            )


def test_ring5_has_monocot_and_arabidopsis_dicot_no_dups() -> None:
    """ring5_wgd_te_pairs.parquet has monocot + dicot (Arabidopsis), 0 duplicates, 22 orig cols intact."""
    r5 = pd.read_parquet(TRUTH_DIR / "ring5_wgd_te_pairs.parquet")
    assert all(c in r5.columns for c in ORIG_RING5_COLS)
    assert "clade" in r5.columns
    assert int((r5["species"] == "zea_mays").sum()) == 141
    assert int((r5["species"] == "oryza_sativa").sum()) == 16
    assert int((r5["species"] == "arabidopsis_thaliana").sum()) > 0
    assert set(r5["clade"].unique()) == {"monocot", "dicot"}
    assert (r5.loc[r5["species"] == "arabidopsis_thaliana", "clade"] == "dicot").all()
    assert (r5.loc[r5["species"].isin(["zea_mays", "oryza_sativa"]), "clade"] == "monocot").all()
    dups = r5.duplicated(subset=["species", "copy_a_with_exapted_te", "copy_b_without_exapted_te"]).sum()
    assert int(dups) == 0


def test_canonical_gene_family_and_p4_macro_metrics() -> None:
    """_canonical_gene_family collapses all CLV3 loci; P4 emits species & family macro metrics."""
    clv3_loci = [
        "Sl_CLV3",
        "Sl_CLV3_R1",
        "Sl_CLV3_R4",
        "Sl_CLV3_3p",
        "At_CLV3",
        "At_CLV3_3p_sens",
        "At_CLV3_5p_sens",
    ]
    assert {_canonical_gene_family(loc) for loc in clv3_loci} == {"CLV3"}
    assert _canonical_gene_family("Os_IPA1") == "IPA1"
    assert _canonical_gene_family("Os_GS3") == "GS3"
    assert _canonical_gene_family("Os_PHO1_2") == "PHO1_2"
    assert _canonical_gene_family("Zm_CLE7") == "CLE7"
    assert _canonical_gene_family("Sl_KLUH") == "KLUH"
    assert _canonical_gene_family("Ta_Ppd-D1") == "Ppd-D1"

    for split in ("dev", "private"):
        gt = pd.read_parquet(TRUTH_DIR / f"{split}_gazing_5ring_truth.parquet")
        ct = pd.read_parquet(TRUTH_DIR / f"{split}_crispr_truth.parquet")
        ex = pd.read_parquet(TASK_DIR / f"tests/{split}_blind/gazing_exons.parquet")
        hyp = pd.DataFrame(
            [
                {
                    "locus_id": lid,
                    "rel_start_bp": 1000,
                    "rel_end_bp": 1500,
                    "hypothesis_score": 0.7,
                    "pred_relaxed_prob": 0.6,
                }
                for lid in gt["locus_id"].unique()[:30]
            ]
        )
        rng = np.random.default_rng(42)
        tri = pd.DataFrame(
            {
                "candidate_id": ct["candidate_id"],
                "priority_score": rng.random(len(ct)),
                "pred_zone": ct["dosage_zone"].values,
            }
        )
        res = _score_aim4_s3(hyp, tri, gt, ct, ex)
        m = res["metrics"]
        for key in (
            "crispr_global_auroc",
            "crispr_macro_species_auroc",
            "crispr_zone_acc",
            "crispr_macro_family_zone_acc",
            "n_crispr_gene_families",
        ):
            assert key in m, f"Missing P4 metric {key}"
        assert m["crispr_zone_acc"] == 1.0
        assert m["crispr_macro_family_zone_acc"] == 1.0
        expected_fams = len({_canonical_gene_family(x) for x in ct["locus_hidden"].unique()})
        assert m["n_crispr_gene_families"] == expected_fams

    # Verify family macro-averaging resists large-family dominance:
    # Make CLV3 (many alleles) 100% correct, all other families 0% correct!
    ct_dev = pd.read_parquet(TRUTH_DIR / "dev_crispr_truth.parquet")
    gt_dev = pd.read_parquet(TRUTH_DIR / "dev_gazing_5ring_truth.parquet")
    ex_dev = pd.read_parquet(TASK_DIR / "tests/dev_blind/gazing_exons.parquet")
    hyp_dev = pd.DataFrame(columns=["locus_id", "rel_start_bp", "rel_end_bp", "hypothesis_score", "pred_relaxed_prob"])
    fams = ct_dev["locus_hidden"].map(_canonical_gene_family)
    wrong_zone = ct_dev["dosage_zone"].map({"Buffered": "Tunable", "Tunable": "Forbidden", "Forbidden": "Buffered"})
    tri_bias = pd.DataFrame(
        {
            "candidate_id": ct_dev["candidate_id"],
            "priority_score": 0.5,
            "pred_zone": np.where(fams == "CLV3", ct_dev["dosage_zone"], wrong_zone),
        }
    )
    res_bias = _score_aim4_s3(hyp_dev, tri_bias, gt_dev, ct_dev, ex_dev)
    mb = res_bias["metrics"]
    assert mb["n_crispr_gene_families"] == 15
    assert abs(mb["crispr_macro_family_zone_acc"] - (1.0 / 15.0)) < 1e-3
    assert mb["crispr_zone_acc"] > 0.25  # inflated by 59 CLV3 alleles!
    assert mb["crispr_macro_family_zone_acc"] < mb["crispr_zone_acc"]


def test_provenance_manifest_v8_fields() -> None:
    manifest = json.loads((TASK_DIR / "provenance_manifest.json").read_text(encoding="utf-8"))
    assert "v8_debias" in manifest
    assert manifest["ring5_wgd_te"]["arabidopsis_asymmetric_pairs"] > 0
    assert manifest["ring5_wgd_te"]["total_asymmetric_pairs_cataloged"] > 157
    doc = (TASK_DIR / "instruction.md").read_text(encoding="utf-8")
    assert "Research Plan Aim 3" in doc
    assert "crispr_macro_family_zone_acc" in doc


def _seq_hash(s: str) -> str:
    return hashlib.sha256(s.upper().encode("ascii")).hexdigest()[:24]


def test_v9_dual_clade_350_loci_7_species_and_zero_overlap() -> None:
    """S3-v9 expands both dev & private to 350 loci / 7 species with held-out Arabidopsis Ring 5."""
    tr_seqs = read_fasta(TASK_DIR / "environment/data/train/gazing_sequences.fa")
    dv_seqs = read_fasta(TASK_DIR / "tests/dev_blind/gazing_sequences.fa")
    pr_seqs = read_fasta(TASK_DIR / "tests/private_blind/gazing_sequences.fa")
    assert len(tr_seqs) == 200
    assert len(dv_seqs) == 350
    assert len(pr_seqs) == 350
    assert all(len(s) == 30000 for s in dv_seqs.values())
    assert all(len(s) == 30000 for s in pr_seqs.values())

    h_tr = {_seq_hash(s) for s in tr_seqs.values()}
    h_dv = {_seq_hash(s) for s in dv_seqs.values()}
    h_pr = {_seq_hash(s) for s in pr_seqs.values()}
    assert len(h_tr & h_dv) == 0
    assert len(h_tr & h_pr) == 0
    assert len(h_dv & h_pr) == 0

    for split in ("dev", "private"):
        loci_df = pd.read_parquet(TASK_DIR / f"tests/{split}_blind/gazing_loci.parquet")
        gt = pd.read_parquet(TRUTH_DIR / f"{split}_gazing_5ring_truth.parquet")
        assert len(loci_df) == 350
        assert loci_df["locus_id"].is_unique
        assert gt["locus_id"].nunique() == 350
        assert gt["species_hidden"].nunique() == 7
        sp_counts = gt.groupby("species_hidden")["locus_id"].nunique().to_dict()
        assert all(v == 50 for v in sp_counts.values()), sp_counts
        ath = gt[gt["species_hidden"] == "arabidopsis_thaliana"]
        assert ath["locus_id"].nunique() == 50
        assert int((ath["is_exapted_te_cre"] == 1).sum()) > 0
        assert int((ath["is_asymmetric_wgd_te_pair"] == 1).sum()) > 0
        assert int(ath.groupby("locus_id")["has_rna_lock_truth"].max().sum()) == 50
        assert set(ath["dosage_zone"].unique()).issubset({"LOCKED", "RELAXED"})
        assert (ath.loc[ath["dosage_zone"] == "LOCKED", "is_locked_zone"] == 1).all()
        assert (ath.loc[ath["dosage_zone"] == "RELAXED", "is_locked_zone"] == 0).all()

    manifest = json.loads((TASK_DIR / "provenance_manifest.json").read_text(encoding="utf-8"))
    assert "v9_dicot_ring5" in manifest
    assert manifest["gazing_dev"]["n_loci"] == 350
    assert manifest["gazing_private"]["n_loci"] == 350
    oa = manifest["v9_dicot_ring5"]["overlap_audit"]
    assert oa["train_dev_gene_overlap"] == 0
    assert oa["train_private_gene_overlap"] == 0
    assert oa["dev_private_gene_overlap"] == 0
    assert oa["train_dev_window_overlap"] == 0
    assert oa["train_private_window_overlap"] == 0
    assert oa["dev_private_window_overlap"] == 0
    assert filecmp.cmp(
        PROJECT_ROOT / "03_aim3_functional_and_crispr/track_3b_crispr/task/instruction.md",
        TASK_DIR / "instruction.md",
        shallow=False,
    )


def test_v9_macro_clade_ring5_scoring_and_fallback() -> None:
    """Grader scores Ring 5 with 0.5*monocot + 0.5*dicot macro-clade average & falls back cleanly."""
    for split in ("dev", "private"):
        gt = pd.read_parquet(TRUTH_DIR / f"{split}_gazing_5ring_truth.parquet")
        ct = pd.read_parquet(TRUTH_DIR / f"{split}_crispr_truth.parquet")
        ex = pd.read_parquet(TASK_DIR / f"tests/{split}_blind/gazing_exons.parquet")
        tri = pd.DataFrame(
            {"candidate_id": ct["candidate_id"], "priority_score": 0.5, "pred_zone": "Buffered"}
        )

        # Pick only valid-width (50..1500 bp) dicot exapted TE-CRE truth intervals to test macro avg
        dicot_ex = gt[
            (gt["species_hidden"] == "arabidopsis_thaliana")
            & (gt["is_exapted_te_cre"] == 1)
            & ((gt["rel_end_bp"] - gt["rel_start_bp"]) >= 50)
            & ((gt["rel_end_bp"] - gt["rel_start_bp"]) <= 1500)
        ]
        assert len(dicot_ex) > 0
        hyp_dicot = pd.DataFrame(
            [
                {
                    "locus_id": str(r.locus_id),
                    "rel_start_bp": int(r.rel_start_bp),
                    "rel_end_bp": int(r.rel_end_bp),
                    "hypothesis_score": 0.9,
                    "pred_relaxed_prob": 0.5,
                }
                for r in dicot_ex.groupby("locus_id").head(6).itertuples(index=False)
            ]
        )
        res = _score_aim4_s3(hyp_dicot, tri, gt, ct, ex)
        m = res["metrics"]
        assert m["ring5_scoring_mode"] == "macro_clade"
        assert m["ring5_asym_scoring_mode"] == "macro_clade"
        r5c = m["ring5_by_clade"]
        assert set(r5c.keys()) == {"monocot", "dicot"}
        assert r5c["monocot"]["n_exapted_te_truth"] > 0
        assert r5c["dicot"]["n_exapted_te_truth"] > 0
        assert r5c["monocot"]["exapted_te_cre_recall"] == 0.0
        assert r5c["dicot"]["exapted_te_cre_recall"] > 0.0
        expected_macro = round(
            0.5 * (r5c["monocot"]["exapted_te_cre_recall"] + r5c["dicot"]["exapted_te_cre_recall"]),
            4,
        )
        assert abs(m["exapted_te_cre_recall"] - expected_macro) <= 1e-3
        expected_asym_macro = round(
            0.5 * (r5c["monocot"]["ring5_asym_wgd_te_recall"] + r5c["dicot"]["ring5_asym_wgd_te_recall"]),
            4,
        )
        assert abs(m["ring5_asym_wgd_te_recall"] - expected_asym_macro) <= 1e-3

        # Fallback check: monocot-only truth falls back cleanly to overall recall
        gt_mono = gt[gt["species_hidden"].isin(["oryza_sativa", "zea_mays", "sorghum_bicolor"])]
        res_mono = _score_aim4_s3(hyp_dicot.iloc[:0], tri, gt_mono, ct, ex)
        assert res_mono["metrics"]["ring5_scoring_mode"] == "overall"
        assert res_mono["metrics"]["ring5_asym_scoring_mode"] == "overall"
        assert res_mono["metrics"]["ring5_by_clade"]["dicot"]["n_exapted_te_truth"] == 0
        assert res_mono["metrics"]["ring5_by_clade"]["dicot"]["exapted_te_cre_recall"] is None
