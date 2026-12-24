"""Tests & Red-Team Audits for Aim 3 v3 (Season 3) Benchmark and Grader."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from verifier.grader_aim3_s3 import (  # noqa: E402
    NOLD_SEEDS,
    TE_SCORED_CLASSES,
    _make_flank_shuffled_dir,
    _sample_one_per_ld_block,
    grade_aim3_s3,
)

TASK_DIR = PROJECT_ROOT / "tasks" / "plant-cre-variant-effect-v3-s3"
UNIFIED_COLS = [
    "variant_id",
    "chrom",
    "pos_bp",
    "ref_allele",
    "alt_allele",
    "cell_type",
    "dist_to_peak_bp",
    "peak_len_bp",
    "dist_to_peak_center_bp",
    "peak_open_frac_target_ct",
    "peak_open_frac_mean_all_ct",
    "peak_ct_specificity_tau",
    "peak_ct_zscore",
    "in_cns",
    "cns_species_count",
    "in_hic_loop",
    "starr_activity",
    "ref_seq_2kb",
    "alt_seq_2kb",
]


def test_provenance_manifest_and_100pct_verification() -> None:
    mp = TASK_DIR / "provenance_manifest.json"
    assert mp.exists()
    m = json.loads(mp.read_text(encoding="utf-8"))
    assert m["scientific_integrity"]["real_data_only"] is True
    assert m["scientific_integrity"]["fabricated_rows"] == 0
    assert m["scientific_integrity"]["fasta_or_wt_exact_match_rate"] == 1.0

    mz = m["modalities"]["maize_caqtl"]
    assert mz["fasta_ref_verification"]["match_rate"] == 1.0
    assert mz["fasta_ref_verification"]["matched"] == 6108
    assert mz["n_ld_blocks_total"] < 2261
    assert mz["n_ld_blocks_total"] == mz["n_ld_blocks_dev"] + mz["n_ld_blocks_private"]

    mpra = m["modalities"]["plant_mpra_starr_seq"]
    assert mpra["ref_base_match_rate"] == 1.0
    assert mpra["all_substitutions_exact_match"] == mpra["all_substitutions_checked"] == 3042
    assert mpra["dev_private_seq_overlap_bp"] == 0

    eq = m["modalities"]["cross_species_eqtl"]
    assert eq["arabidopsis_thaliana"]["s3_fasta_verification"]["match_rate"] == 1.0
    assert eq["oryza_sativa"]["s3_fasta_verification"]["match_rate"] == 1.0

    ch = m["cache_hit_audit_plantcad2"]
    assert ch["mpra_all"]["hits"] == 0
    assert ch["arabidopsis_eqtl_all"]["hits"] == 0
    assert ch["rice_eqtl_all"]["hits"] == 0


def test_true_5kb_ld_blocks_and_5seed_sampling() -> None:
    mz_both_y = pd.read_parquet(TASK_DIR / "tests" / "both" / "maize" / "hidden_truth" / "labels.parquet")
    mz_dev_y = pd.read_parquet(TASK_DIR / "tests" / "dev" / "maize" / "hidden_truth" / "labels.parquet")
    mz_prv_y = pd.read_parquet(TASK_DIR / "tests" / "private" / "maize" / "hidden_truth" / "labels.parquet")

    n_blocks = int(mz_both_y["ld_block_id"].nunique())
    assert 300 <= n_blocks < 2261, f"Unexpected 5-kb LD block count: {n_blocks}"
    assert len(set(mz_dev_y["ld_block_id"]) & set(mz_prv_y["ld_block_id"])) == 0

    # Verify adjacent positions in different blocks are strictly > 5,000 bp apart
    for ch, grp in mz_both_y.groupby("orig_chrom"):
        g = grp.sort_values("orig_pos_bp")
        prev_pos, prev_bid = None, None
        for p, b in zip(g["orig_pos_bp"], g["ld_block_id"]):
            if prev_pos is not None and b != prev_bid:
                assert int(p) - int(prev_pos) > 5000, f"Blocks {prev_bid} and {b} on {ch} within 5kb!"
            prev_pos, prev_bid = int(p), int(b)

    # Verify strictly 1 SNP per physical block for all 5 fixed seeds
    seen_sets = set()
    for seed in NOLD_SEEDS:
        sub = _sample_one_per_ld_block(mz_both_y, seed=seed)
        assert len(sub) == n_blocks
        assert sub["ld_block_id"].nunique() == n_blocks
        seen_sets.add(tuple(sub["variant_id"].tolist()))
    assert len(seen_sets) == len(NOLD_SEEDS), "Expected distinct sampled SNP sets across seeds"


def test_unified_schema_parity_and_no_telltale_columns() -> None:
    train_v = pd.read_parquet(TASK_DIR / "environment" / "data" / "train_public" / "variants.parquet")
    assert list(train_v.columns) == UNIFIED_COLS

    for split in ("dev", "private", "both"):
        for mod in ("maize", "mpra", "eqtl_sp1", "eqtl_sp2", "eqtl_combined"):
            p = TASK_DIR / "tests" / split / mod / "blind_data" / "variants.parquet"
            df = pd.read_parquet(p)
            assert list(df.columns) == UNIFIED_COLS, f"Schema mismatch on {split}/{mod}: {list(df.columns)}"
            assert "dist_to_tss_bp" not in df.columns
            assert "species" not in df.columns
            assert "te_subclass" not in df.columns
            assert "enhancer" not in df.columns
            # Center allele check
            assert (df["ref_seq_2kb"].str.len() == 2001).all()
            assert (df["alt_seq_2kb"].str.len() == 2001).all()
            assert (df["ref_seq_2kb"].str.slice(1000, 1001).str.upper() == df["ref_allele"].str.upper()).all()
            assert (df["alt_seq_2kb"].str.slice(1000, 1001).str.upper() == df["alt_allele"].str.upper()).all()


def test_te_subclasses_populated_and_dev_anonymized() -> None:
    for split in ("dev", "private", "both"):
        y = pd.read_parquet(TASK_DIR / "tests" / split / "maize" / "hidden_truth" / "labels.parquet")
        vc = y["te_subclass"].value_counts().to_dict()
        for cls in TE_SCORED_CLASSES:
            assert vc.get(cls, 0) >= 30, f"{split} missing/sparse TE subclass {cls}: {vc.get(cls, 0)}"
    dev_eq_y = pd.read_parquet(TASK_DIR / "tests" / "dev" / "eqtl_combined" / "hidden_truth" / "labels.parquet")
    assert set(dev_eq_y["species_label"].unique()) == {"sp1", "sp2"}


def test_flank_shuffle_preserves_n_padding_and_alleles(tmp_path: Path) -> None:
    src = TASK_DIR / "tests" / "dev" / "mpra" / "blind_data"
    dst = tmp_path / "mpra_shuf"
    _make_flank_shuffled_dir(src, dst, seed=202612)
    orig = pd.read_parquet(src / "variants.parquet").head(20)
    shuf = pd.read_parquet(dst / "variants.parquet").head(20)
    for r0, r1, a0, a1 in zip(orig["ref_seq_2kb"], shuf["ref_seq_2kb"], orig["alt_seq_2kb"], shuf["alt_seq_2kb"]):
        assert len(r0) == len(r1) == 2001
        assert r0[1000] == r1[1000] and a0[1000] == a1[1000]
        # Exact N-mask preserved
        assert [i for i, c in enumerate(r0) if c == "N"] == [i for i, c in enumerate(r1) if c == "N"]
        # Exact base composition preserved
        assert sorted(r0) == sorted(r1)
        # Real flanking DNA actually shuffled
        assert r0 != r1


def _write_solver(path: Path, body: str) -> Path:
    path.write_text(body, encoding="utf-8")
    return path


def test_redteam_constant_zero_fails_gate(tmp_path: Path) -> None:
    solver = _write_solver(
        tmp_path / "const_solver.py",
        """
import argparse
from pathlib import Path
import pandas as pd
ap = argparse.ArgumentParser()
ap.add_argument("--train-dir", required=True)
ap.add_argument("--test-dir", required=True)
ap.add_argument("--output-dir", required=True)
a = ap.parse_args()
df = pd.read_parquet(Path(a.test_dir) / "variants.parquet", columns=["variant_id"])
df["pred_effect"] = 0.0
Path(a.output_dir).mkdir(parents=True, exist_ok=True)
df.to_parquet(Path(a.output_dir) / "predictions.parquet", index=False)
""",
    )
    rep = grade_aim3_s3(solver, split="dev", timeout_sec=60)
    assert rep["gate_failed"] is True
    assert rep["score_100"] == 0.0
    for tag in ("MAIZE", "MPRA", "EQTL"):
        assert f"CONSTANT_OUTPUT_{tag}" in rep["flags"]


def test_redteam_swap_violating_hash_solver_fails_all_modalities(tmp_path: Path) -> None:
    solver = _write_solver(
        tmp_path / "hash_solver.py",
        """
import argparse, hashlib
from pathlib import Path
import numpy as np, pandas as pd
ap = argparse.ArgumentParser()
ap.add_argument("--train-dir", required=True)
ap.add_argument("--test-dir", required=True)
ap.add_argument("--output-dir", required=True)
a = ap.parse_args()
df = pd.read_parquet(Path(a.test_dir) / "variants.parquet", columns=["variant_id", "ref_seq_2kb"])
vals = [int(hashlib.md5(s.encode("ascii")).hexdigest()[:8], 16) / 2**32 - 0.5 for s in df["ref_seq_2kb"]]
out = pd.DataFrame({"variant_id": df["variant_id"], "pred_effect": np.asarray(vals, dtype=float)})
Path(a.output_dir).mkdir(parents=True, exist_ok=True)
out.to_parquet(Path(a.output_dir) / "predictions.parquet", index=False)
""",
    )
    rep = grade_aim3_s3(solver, split="dev", timeout_sec=60)
    assert rep["gate_failed"] is True
    assert rep["score_100"] == 0.0
    for tag in ("MAIZE", "MPRA", "EQTL"):
        assert f"FAILED_SWAP_ANTISYMMETRY_{tag}" in rep["flags"]


def test_redteam_maize_cache_only_cheat_gets_zero_p2_p4_and_fails_gate(tmp_path: Path) -> None:
    cache_path = PROJECT_ROOT / "arena" / "gpu_cache" / "plantcad2_features_512bp.parquet"
    lookup_dir = PROJECT_ROOT / "arena" / "gpu_cache"
    solver = _write_solver(
        tmp_path / "cache_only_solver.py",
        f"""
import argparse, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, {str(lookup_dir)!r})
from plantcad2_lookup import lookup_plantcad2_features
ap = argparse.ArgumentParser()
ap.add_argument("--train-dir", required=True)
ap.add_argument("--test-dir", required=True)
ap.add_argument("--output-dir", required=True)
a = ap.parse_args()
df = pd.read_parquet(Path(a.test_dir) / "variants.parquet", columns=["variant_id", "ref_seq_2kb", "alt_seq_2kb"])
f = lookup_plantcad2_features(df["ref_seq_2kb"], df["alt_seq_2kb"], Path({str(cache_path)!r}))
out = pd.DataFrame({{"variant_id": df["variant_id"], "pred_effect": -f["pcad2_llr"].to_numpy(dtype=float)}})
Path(a.output_dir).mkdir(parents=True, exist_ok=True)
out.to_parquet(Path(a.output_dir) / "predictions.parquet", index=False)
""",
    )
    rep = grade_aim3_s3(solver, split="dev", timeout_sec=60)
    assert rep["pillars"]["P2"] == 0.0
    assert rep["pillars"]["P4"] == 0.0
    assert rep["pure_online_cache_free_score_100"] == 0.0
    assert rep["gate_failed"] is True
    assert rep["score_100"] == 0.0
    assert "CONSTANT_OUTPUT_MPRA" in rep["flags"]
    assert "CONSTANT_OUTPUT_EQTL" in rep["flags"]
