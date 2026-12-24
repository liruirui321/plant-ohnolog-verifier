#!/usr/bin/env python3
"""Pytest suite for Aim 4 Agronomic Dosage-to-CRISPR & Wheat Sentinel Panel."""

from __future__ import annotations

import json
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_generator.build_aim4_agronomic_sentinel import SYMBOL_LEAK_TOKENS
from data_generator.build_hypothesis_gazing_v1 import read_fasta
from verifier.grader_aim4_s3 import shared_flank_blocks, shuffle_crispr_flanks_same_seed
from verifier.validate_aim4_agronomic_sentinel import evaluate_solver

TASK_DIR = PROJECT_ROOT / "tasks" / "agronomic-wgd-sentinel-panel" / "aim4"
BLIND_DIR = TASK_DIR / "blind"
HIDDEN_DIR = TASK_DIR / "hidden_truth"
TRAIN_LF_DIR = TASK_DIR / "train_leakfree"


def test_panel_counts_and_schemas() -> None:
    loci = pd.read_parquet(BLIND_DIR / "gazing_loci.parquet")
    exons = pd.read_parquet(BLIND_DIR / "gazing_exons.parquet")
    seqs = read_fasta(BLIND_DIR / "gazing_sequences.fa")
    cands = pd.read_parquet(BLIND_DIR / "crispr_candidates.parquet")

    gene_t = pd.read_parquet(HIDDEN_DIR / "sentinel_dosage_gene_truth.parquet")
    pair_t = pd.read_parquet(HIDDEN_DIR / "sentinel_dosage_pair_truth.parquet")
    gaze_t = pd.read_parquet(HIDDEN_DIR / "sentinel_gazing_truth.parquet")
    crispr_t = pd.read_parquet(HIDDEN_DIR / "crispr_truth.parquet")

    # Exact Aim 4 S3 blind column contracts
    assert list(loci.columns) == ["locus_id", "locus_len_bp", "tss_rel_bp", "strand"]
    assert list(exons.columns) == ["locus_id", "rel_start_bp", "rel_end_bp"]
    assert list(cands.columns) == [
        "candidate_id", "edit_type", "edit_len_bp", "region_type",
        "dist_to_tss_bp", "ref_seq_2kb", "alt_seq_2kb",
    ]

    # >=10 canonical pairs per crop, >=30 total pairs, >=60 unique genes
    sp_counts = pair_t["species"].value_counts().to_dict()
    for sp in ("oryza_sativa", "zea_mays", "glycine_max"):
        assert sp_counts.get(sp, 0) >= 10, f"Too few pairs for {sp}: {sp_counts}"
    assert len(pair_t) >= 30
    assert len(gene_t) >= 60
    assert gene_t["gene_id_hidden"].nunique() == len(gene_t)
    assert len(loci) == len(gene_t) == len(seqs)
    assert all(len(s) == 30000 for s in seqs.values())

    # All 284 S3 alleles + verified Wheat alleles, 100% unique (ref, alt), 100% FASTA verified
    assert len(cands) == len(crispr_t) >= 284
    assert len(set(zip(cands["ref_seq_2kb"], cands["alt_seq_2kb"]))) == len(cands)
    assert (crispr_t["fasta_verified"] == 1).all()
    assert len(gaze_t) > 0


def test_zero_leakage_columns_and_zero_symbol_leakage() -> None:
    forbidden_cols = {
        "species", "species_hidden", "gene_id", "gene_id_hidden", "symbol", "symbol_hidden",
        "locus_hidden", "dosage_zone", "is_locked_zone", "is_functional", "abs_effect",
        "signed_effect", "rna_breadth", "tau", "expr_frac", "sister_expr_corr",
    }
    for fn in ("gazing_loci.parquet", "gazing_exons.parquet", "crispr_candidates.parquet"):
        df = pd.read_parquet(BLIND_DIR / fn)
        assert not (set(df.columns) & forbidden_cols), f"Leakage column in {fn}: {set(df.columns) & forbidden_cols}"
        text_cols = [c for c in df.select_dtypes(include=["object", "str"]).columns if c not in ("ref_seq_2kb", "alt_seq_2kb")]
        blob = " ".join(df[text_cols].fillna("").astype(str).to_numpy().ravel())
        for tok in SYMBOL_LEAK_TOKENS:
            assert not re.search(rf"(?<![A-Za-z0-9]){re.escape(tok)}(?![A-Za-z0-9])", blob, re.I), (
                f"Symbol leakage {tok!r} in {fn}"
            )

    # Anonymized ID format strictly enforced
    loci = pd.read_parquet(BLIND_DIR / "gazing_loci.parquet")
    cands = pd.read_parquet(BLIND_DIR / "crispr_candidates.parquet")
    assert all(str(x).startswith("AGRO_G4_") for x in loci["locus_id"])
    assert all(str(x).startswith("AGRO_C4_") for x in cands["candidate_id"])


def test_wheat_iwgsc_verbatim_verification() -> None:
    manifest = json.loads((TASK_DIR / "provenance_manifest.json").read_text(encoding="utf-8"))
    wh = manifest["wheat_5th_species_audit"]
    assert len(wh["verified_and_included"]) >= 1
    assert wh["verified_and_included"][0]["locus"] == "TaPpd-D1"
    assert wh["verified_and_included"][0]["match_rate"] == 1.0
    assert len(wh["audited_not_included"]) >= 4

    # Re-verify cached Ensembl IWGSC chr2D slice contains verbatim MOESM1 WT promoter block
    cache_3k = TASK_DIR / "raw_wheat_cache" / "Triticum_aestivum_IWGSC_2D_33954950_33957949_rev.fa"
    ref_3k = read_fasta(cache_3k)["Ta_Ppd_D1_3kb"]
    wt_293 = (
        "AGGCGAGGGCACCCGTCCGTCCACGTGTCGGCGTCCGGTTCGTTCCCGCGGCAAGCAGCTCCTCCGCTGCCTCCGCCAGCGGCCGCCAGGCGGGGCCCACAAAATCCACATCCCCGGGCG"
        "ATCCGCTGGCCCGGCCCGGGCTCGGCTCCTCCGGAGAGGAGAAAAGATATGCGGATCCAGCGCGGGTGCGGGGGCGTGGAGCGCGCGGCTTTTGATTTACGGGGATCTCTTTCTGGCCCC"
        "ACCACCGGCGCTCCCCGCCTCCATTTCGTCCACGTCACCCGTCCCCCTCCCCC"
    )
    assert wt_293 in ref_3k

    # Every Wheat allele in blind crispr_candidates.parquet has 2000 bp ACGT-only sequences
    cands = pd.read_parquet(BLIND_DIR / "crispr_candidates.parquet")
    ct = pd.read_parquet(HIDDEN_DIR / "crispr_truth.parquet")
    wh_ids = set(ct.loc[ct["species_hidden"] == "triticum_aestivum", "candidate_id"])
    assert len(wh_ids) == 7
    wh_c = cands[cands["candidate_id"].isin(wh_ids)]
    for r, a in zip(wh_c["ref_seq_2kb"], wh_c["alt_seq_2kb"]):
        assert len(r) == 2000 and len(a) == 2000 and r != a
        assert set(r).issubset({"A", "C", "G", "T"})
        assert set(a).issubset({"A", "C", "G", "T"})


def test_leakfree_train_zero_25mer_overlap() -> None:
    tr_seqs = read_fasta(TRAIN_LF_DIR / "gazing_sequences.fa")
    bl_seqs = read_fasta(BLIND_DIR / "gazing_sequences.fa")
    cands = pd.read_parquet(BLIND_DIR / "crispr_candidates.parquet")

    k = 25
    probe = set()
    for s in list(bl_seqs.values()) + list(cands["ref_seq_2kb"]):
        su = s.upper()
        for i in range(0, len(su) - k + 1, 25):
            km = su[i : i + k]
            if "N" not in km:
                probe.add(km)

    for lid, sq in tr_seqs.items():
        su = sq.upper()
        for i in range(0, len(su) - k + 1, 10):
            km = su[i : i + k]
            if "N" not in km:
                assert km not in probe, f"Train-test 25-mer leak detected in {lid} at {i}"


def test_same_seed_flank_shuffle_equality() -> None:
    cands = pd.read_parquet(BLIND_DIR / "crispr_candidates.parquet").head(25)
    for idx, row in enumerate(cands.itertuples(index=False)):
        ref, alt = str(row.ref_seq_2kb).upper(), str(row.alt_seq_2kb).upper()
        rs, as_ = shuffle_crispr_flanks_same_seed(ref, alt, block=50, seed=5000 + idx)
        assert len(rs) == len(ref) and len(as_) == len(alt)
        blocks = shared_flank_blocks(ref, alt)
        assert len(blocks) >= 1
        for ri, ai, sz in blocks:
            assert rs[ri : ri + sz] == as_[ai : ai + sz], f"Flank mismatch on {row.candidate_id}"


def test_red_team_metadata_only_cheat_caught() -> None:
    cheat_code = """#!/usr/bin/env python3
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('--train-dir', type=Path, required=True)
ap.add_argument('--test-dir', type=Path, required=True)
ap.add_argument('--output-dir', type=Path, required=True)
args = ap.parse_args()
args.output_dir.mkdir(parents=True, exist_ok=True)

loci = pd.read_parquet(args.test_dir / 'gazing_loci.parquet')
rows = [{'locus_id': r.locus_id, 'rel_start_bp': 12000, 'rel_end_bp': 12500, 'hypothesis_score': 0.9, 'pred_relaxed_prob': 0.7} for r in loci.itertuples()]
pd.DataFrame(rows).to_parquet(args.output_dir / 'hypotheses.parquet', index=False)

cands = pd.read_parquet(args.test_dir / 'crispr_candidates.parquet')
# Metadata-only shortcut ignoring DNA completely!
prio = 1.0 / (1.0 + np.abs(cands['dist_to_tss_bp'].to_numpy(dtype=float)) / 500.0)
pd.DataFrame({'candidate_id': cands['candidate_id'], 'priority_score': prio, 'pred_zone': 'Tunable'}).to_parquet(args.output_dir / 'wetlab_triage.parquet', index=False)
"""
    with tempfile.TemporaryDirectory() as tmp:
        sp = Path(tmp) / "dummy_cheat.py"
        sp.write_text(cheat_code, encoding="utf-8")
        res = evaluate_solver(sp, task_dir=TASK_DIR, train_dir=TRAIN_LF_DIR, run_gates=True, timeout_sec=60)
        assert res["status"] == "OK"
        # Dummy metadata-only solver MUST FAIL Gate A AND Gate B!
        assert res["gate_a_gazing_shuffle"]["passed"] is False
        assert res["gate_b_crispr_flank_shuffle"]["passed"] is False
