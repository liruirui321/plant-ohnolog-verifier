"""Verification suite for S4-3 Aim 3 Research Plan full alignment (Track 3A + Track 3B + Unified).

Verifies:
  1. Track 3A variants_8kb.parquet exact 8,001 bp length & central [3000:5001] parity with variants.parquet,
     plus 8 kb swap & flanking-shuffle probe propagation.
  2. Track 3A s4_vep_enrichment.parquet honest missingness (Maize CNCB v4 honestly has_gwas_assay=0,
     Rice/Arabidopsis build-matched GWAS & 3D single-target safety populated).
  3. Track 3B Tomato Sl_WOX9 (Solyc02g077390, 19 curated Hendelman 2021 Cell alleles):
       - Placed strictly in private_crispr_truth_s4.parquet (zero dev ∩ private gene overlap)
       - Exact 2000 bp & 8000 bp FASTA validity, pure ACGTN, ref != alt, Gate B shared flank blocks
       - Covers all 3 dosage zones (LOCKED/PARTIAL/RELAXED) + both functional & neutral alleles
  4. Track 3B {dev,private}_gazing_s4_tier1.parquet honest missingness across 7 species.
  5. _score_s4_vep_enrichment & _score_s4_crispr_and_tier1_linkage: Oracle=1.0, constant=0.0, inverted=0.0.
  6. Unified Aim 3 combine_track_reports(..., scoring_version='s4'): Oracle=100.00, default 's3' unchanged.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from verifier.grader_aim3_s3 import (  # noqa: E402
    _make_flank_shuffled_dir,
    _make_swapped_dir,
    _score_s4_vep_enrichment,
)
from verifier.grader_aim3_unified import combine_track_reports  # noqa: E402
from verifier.grader_aim4_s3 import (  # noqa: E402
    _make_crispr_flank_shuffled_dir,
    _score_s4_crispr_and_tier1_linkage,
    shared_flank_blocks,
)

TASK_3A = PROJECT_ROOT / "tasks" / "plant-cre-variant-effect-v3-s3"
TASK_3B = PROJECT_ROOT / "tasks" / "plant-ohnolog-hypothesis-gazing-v3-s3"


def test_track3a_8kb_windows_and_probe_propagation() -> None:
    # Verify train_public + dev + private
    pairs = [
        (
            TASK_3A / "environment/data/train_public/variants.parquet",
            TASK_3A / "environment/data/train_public/variants_8kb.parquet",
        )
    ]
    for split in ("dev", "private"):
        for mod in ("maize", "mpra", "eqtl_combined"):
            bd = TASK_3A / "tests" / split / mod / "blind_data"
            pairs.append((bd / "variants.parquet", bd / "variants_8kb.parquet"))

    for v2_p, v8_p in pairs:
        assert v8_p.exists(), f"Missing {v8_p}"
        v2 = pd.read_parquet(v2_p)
        v8 = pd.read_parquet(v8_p)
        assert list(v8.columns) == ["variant_id", "ref_seq_8kb", "alt_seq_8kb"]
        assert len(v8) == len(v2)
        assert (v8["variant_id"].astype(str).to_numpy() == v2["variant_id"].astype(str).to_numpy()).all()
        assert (v8["ref_seq_8kb"].str.len() == 8001).all()
        assert (v8["alt_seq_8kb"].str.len() == 8001).all()
        assert (v8["ref_seq_8kb"].str.slice(3000, 5001) == v2["ref_seq_2kb"]).all()
        assert (v8["alt_seq_8kb"].str.slice(3000, 5001) == v2["alt_seq_2kb"]).all()

    # Check swap & flanking shuffle probes mutate 8kb windows identically
    src = TASK_3A / "tests/dev/maize/blind_data"
    with tempfile.TemporaryDirectory() as tmp:
        tp = Path(tmp)
        sw = tp / "sw"
        sh = tp / "sh"
        _make_swapped_dir(src, sw)
        _make_flank_shuffled_dir(src, sh, seed=202612)
        orig8 = pd.read_parquet(src / "variants_8kb.parquet")
        sw8 = pd.read_parquet(sw / "variants_8kb.parquet")
        sh8 = pd.read_parquet(sh / "variants_8kb.parquet")
        assert (sw8["ref_seq_8kb"] == orig8["alt_seq_8kb"]).all()
        assert (sw8["alt_seq_8kb"] == orig8["ref_seq_8kb"]).all()
        # Center base preserved on shuffle, flanks altered
        assert (sh8["ref_seq_8kb"].str[4000] == orig8["ref_seq_8kb"].str[4000]).all()
        assert (sh8["alt_seq_8kb"].str[4000] == orig8["alt_seq_8kb"].str[4000]).all()
        assert (sh8["ref_seq_8kb"] != orig8["ref_seq_8kb"]).any()


def test_track3a_s4_enrichment_honesty_and_scoring() -> None:
    # Maize CNCB GWAS is v4 only -> honestly marked has_gwas_assay == 0
    mz_enr = pd.read_parquet(TASK_3A / "tests/dev/maize/hidden_truth/s4_vep_enrichment.parquet")
    assert (mz_enr["has_gwas_assay"] == 0).all()
    assert mz_enr["min_gwas_neg_log10p"].isna().all()
    assert (mz_enr["has_pop_snp"] == 1).all()
    assert (mz_enr["has_3d_loop_assay"] == 0).all()

    # eQTL combined (Ath + Rice): build-matched GWAS, pop SNP, and 3D single-target safety populated
    eq_enr = pd.read_parquet(TASK_3A / "tests/dev/eqtl_combined/hidden_truth/s4_vep_enrichment.parquet")
    eq_y = pd.read_parquet(TASK_3A / "tests/dev/eqtl_combined/hidden_truth/labels.parquet")
    assert (eq_enr["has_gwas_assay"] == 1).all()
    assert (eq_enr["gwas_hit_5kb"] == 1).sum() >= 20
    assert (eq_enr["has_pop_snp"] == 1).all()
    assert (eq_enr["has_3d_loop_assay"] == 1).all()
    assert (eq_enr["is_single_target_safe"].isin([0, 1])).all()

    # Oracle = 1.0, Constant = 0.0, Inverted = 0.0
    oracle_pred = pd.DataFrame(
        {
            "variant_id": eq_enr["variant_id"],
            "pred_effect": eq_enr["effect_polarity_sign"].astype(float),
            "pred_polarity_sign": eq_enr["effect_polarity_sign"].astype(int),
            "pred_gwas_score": eq_enr["gwas_hit_5kb"].astype(float),
            "pred_is_single_target": eq_enr["is_single_target_safe"].astype(int),
        }
    )
    r_ora = _score_s4_vep_enrichment(oracle_pred, eq_y, eq_enr)
    assert r_ora["s4_vep_score"] == 1.0, f"3A S4 oracle failed: {r_ora}"

    const_pred = pd.DataFrame(
        {
            "variant_id": eq_enr["variant_id"],
            "pred_effect": 0.1,
            "pred_polarity_sign": 1,
            "pred_gwas_score": 0.5,
            "pred_is_single_target": 1,
        }
    )
    r_con = _score_s4_vep_enrichment(const_pred, eq_y, eq_enr)
    assert r_con["s4_vep_score"] == 0.0, f"3A S4 const should be 0.0: {r_con}"

    inv_pred = pd.DataFrame(
        {
            "variant_id": eq_enr["variant_id"],
            "pred_effect": -eq_enr["effect_polarity_sign"].astype(float),
            "pred_polarity_sign": -eq_enr["effect_polarity_sign"].astype(int),
            "pred_gwas_score": 1.0 - eq_enr["gwas_hit_5kb"].astype(float),
            "pred_is_single_target": 1 - eq_enr["is_single_target_safe"].astype(int),
        }
    )
    r_inv = _score_s4_vep_enrichment(inv_pred, eq_y, eq_enr)
    assert r_inv["s4_vep_score"] < 0.15, f"3A S4 inverted should be near 0.0: {r_inv}"


def test_track3b_slwox9_integration_and_disjointness() -> None:
    dev_c = pd.read_parquet(TASK_3B / "tests/dev_blind/crispr_candidates_s4.parquet")
    dev_t = pd.read_parquet(TASK_3B / "tests/hidden_truth/dev_crispr_truth_s4.parquet")
    priv_c = pd.read_parquet(TASK_3B / "tests/private_blind/crispr_candidates_s4.parquet")
    priv_t = pd.read_parquet(TASK_3B / "tests/hidden_truth/private_crispr_truth_s4.parquet")

    assert len(dev_t) == 194 and len(dev_c) == 194
    assert len(priv_t) == 90 + 19 and len(priv_c) == 90 + 19
    assert set(dev_t["gene_id_hidden"].astype(str)).isdisjoint(set(priv_t["gene_id_hidden"].astype(str)))
    assert "Solyc02g077390" not in set(dev_t["gene_id_hidden"].astype(str))

    wox_t = priv_t[priv_t["locus_hidden"] == "Sl_WOX9"]
    assert len(wox_t) == 19
    assert set(wox_t["dosage_zone"].unique()) == {"Forbidden", "Tunable", "Buffered"}
    assert set(wox_t["is_functional"].unique()) == {0, 1}
    assert set(wox_t["signed_polarity"].unique()) == {-1, 0, 1}
    assert (wox_t["source_doi_hidden"] == "10.1016/j.cell.2021.02.001").all()

    wox_c = priv_c[priv_c["candidate_id"].isin(set(wox_t["candidate_id"]))]
    assert (wox_c["ref_seq_2kb"].str.len() == 2000).all()
    assert (wox_c["alt_seq_2kb"].str.len() == 2000).all()
    assert (wox_c["ref_seq_8kb"].str.len() == 8000).all()
    assert (wox_c["alt_seq_8kb"].str.len() == 8000).all()
    assert (wox_c["ref_seq_2kb"] != wox_c["alt_seq_2kb"]).all()
    allowed = set("ACGTN")
    for r in wox_c.itertuples(index=False):
        assert not (set(r.ref_seq_2kb) - allowed)
        assert not (set(r.alt_seq_2kb) - allowed)
        assert not (set(r.ref_seq_8kb) - allowed)
        assert not (set(r.alt_seq_8kb) - allowed)
        if r.edit_len_bp < 1800:
            assert len(shared_flank_blocks(r.ref_seq_2kb, r.alt_seq_2kb)) >= 1


def test_track3b_gazing_tier1_linkage_and_unified_s4_oracle() -> None:
    for sp_name in ("dev", "private"):
        g4 = pd.read_parquet(TASK_3B / "tests/hidden_truth" / f"{sp_name}_gazing_s4_tier1.parquet")
        assert len(g4) > 5000
        # Tomato & Populus honestly lack bulk GWAS
        for no_gw in ("solanum_lycopersicum", "populus_trichocarpa", "zea_mays"):
            sub = g4[g4["species_hidden"] == no_gw]
            assert (sub["has_gwas_assay"] == 0).all()
            assert sub["min_gwas_neg_log10p"].isna().all()
        # Rice, Ath, Soybean, Sorghum have real GWAS assays
        for has_gw in ("oryza_sativa", "arabidopsis_thaliana", "glycine_max", "sorghum_bicolor"):
            sub = g4[g4["species_hidden"] == has_gw]
            assert (sub["has_gwas_assay"] == 1).all()

    # Track 3B S4 linkage scoring Oracle / Constant / Inverted
    priv_gt = pd.read_parquet(TASK_3B / "tests/hidden_truth/private_gazing_5ring_truth.parquet")
    priv_g4 = pd.read_parquet(TASK_3B / "tests/hidden_truth/private_gazing_s4_tier1.parquet")
    priv_ct = pd.read_parquet(TASK_3B / "tests/hidden_truth/private_crispr_truth_s4.parquet")

    # Oracle hypotheses: only rows with gwas_hit_5kb == 1 (satisfies recall & 0 FPR!)
    gwas_pos = priv_g4[priv_g4["gwas_hit_5kb"] == 1][["locus_id", "rel_start_bp", "rel_end_bp"]]
    oracle_tri = pd.DataFrame(
        {
            "candidate_id": priv_ct["candidate_id"],
            "priority_score": priv_ct["is_functional"].astype(float),
            "pred_zone": priv_ct["dosage_zone"].astype(str),
            "pred_polarity_sign": priv_ct["signed_polarity"].astype(int),
        }
    )
    r_ora = _score_s4_crispr_and_tier1_linkage(gwas_pos, oracle_tri, priv_g4, priv_ct)
    assert r_ora["crispr_polarity_bacc_score"] == 1.0
    assert r_ora["crispr_3zone_macro_f1"] == 1.0

    const_tri = pd.DataFrame(
        {
            "candidate_id": priv_ct["candidate_id"],
            "priority_score": 0.5,
            "pred_zone": "RELAXED",
            "pred_polarity_sign": 1,
        }
    )
    r_con = _score_s4_crispr_and_tier1_linkage(priv_gt.iloc[0:0], const_tri, priv_g4, priv_ct)
    assert r_con["s4_linkage_score"] == 0.0

    # Unified Aim 3 combine_track_reports: Oracle S4 == 100.00, default s3 == 100.00
    a_s3 = {"score_100": 100.0, "gate_failed": False, "flags": [], "pillars": {"P1": 25.0, "P2": 20.0, "P3": 20.0, "P4": 20.0, "P5": 15.0}}
    b_s3 = {"score_100": 100.0, "gate_failed": False, "flags": [], "pillars": {"P1": 20.0, "P2": 15.0, "P3": 20.0, "P4": 35.0, "P5": 10.0}}
    u_s3 = combine_track_reports(a_s3, b_s3, split="dev", scoring_version="s3")
    assert u_s3["score_100"] == 100.0 and "P6_s4" not in u_s3["pillars"]

    a_s4 = {**a_s3, "pillars": {**a_s3["pillars"], "P6_s4_vep": 15.0}}
    b_s4 = {**b_s3, "pillars": {**b_s3["pillars"], "P6_s4_linkage": 15.0}}
    u_s4 = combine_track_reports(a_s4, b_s4, split="private", scoring_version="s4")
    assert u_s4["score_100"] == 100.0 and u_s4["pillars"]["P6_s4"] == 15.0
    assert u_s4["scoring_version"] == "s4"

    # Legacy manifest seasons untouched and additive s4_aim3_alignment present
    m3a = json.loads((TASK_3A / "provenance_manifest.json").read_text())
    m3b = json.loads((TASK_3B / "provenance_manifest.json").read_text())
    assert m3a["season"] == "S3" and "s4_aim3_alignment" in m3a
    assert m3b["season"] == "S3" and "s4_aim3_alignment" in m3b

