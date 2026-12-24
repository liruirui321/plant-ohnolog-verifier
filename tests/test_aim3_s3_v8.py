"""S3-v8 Aim 3 Debias Tests: Rice CNS Fix, Leak-Free Cross-Species Train, Clade Reporting."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "data_generator") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "data_generator"))

from build_aim3_cross_species_blind import load_rice_context_tracks  # noqa: E402
from verifier.grader_aim3_s3 import (  # noqa: E402
    _compute_flank_shuffle_collapse,
    grade_aim3_s3,
)

TASK_DIR = PROJECT_ROOT / "tasks" / "plant-cre-variant-effect-v3-s3"
TRAIN_PUBLIC_DIR = TASK_DIR / "environment" / "data" / "train_public"
TRAIN_CS_PATH = TRAIN_PUBLIC_DIR / "train_cross_species_eqtl.parquet"
TRAIN_CS_AUDIT_PATH = TRAIN_PUBLIC_DIR / "train_cross_species_eqtl_audit.json"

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

EXPECTED_TRAIN_CS_COLS = UNIFIED_COLS + [
    "effect_beta",
    "effect_sign",
    "abs_effect",
    "is_strong_effect",
    "species_clade",
]

EXPECTED_MPRA_DISCLOSURE = (
    "Nicotiana benthamiana leaf transient STARR-seq (dicot host); "
    "dev=AB80 (pea), private=rbcS-E9 (pea) + Cab-1 (wheat)"
)


def _norm_chrom(ch: str) -> str:
    return str(ch).replace("Chr", "").replace("chr", "").lstrip("0")


def _build_pos_map(df: pd.DataFrame) -> dict[str, np.ndarray]:
    m: dict[str, list[int]] = {}
    for ch, pos in zip(df["chrom"].astype(str), df["pos_bp"].astype(int)):
        m.setdefault(_norm_chrom(ch), []).append(pos)
    return {k: np.sort(np.asarray(v, dtype=np.int64)) for k, v in m.items()}


def _min_dist(ch: str, pos: int, pos_map: dict[str, np.ndarray]) -> int:
    arr = pos_map.get(_norm_chrom(ch))
    if arr is None or len(arr) == 0:
        return 10**9
    i = int(np.searchsorted(arr, pos))
    best = 10**9
    if i < len(arr):
        best = min(best, abs(int(arr[i]) - pos))
    if i > 0:
        best = min(best, abs(int(arr[i - 1]) - pos))
    return best


def test_rice_context_tracks_backward_compat() -> None:
    res3 = load_rice_context_tracks()
    assert isinstance(res3, tuple) and len(res3) == 3
    res4 = load_rice_context_tracks(include_cns=True)
    assert isinstance(res4, tuple) and len(res4) == 4
    cns_iv = res4[1]
    assert sum(len(v[0]) for v in cns_iv.values()) > 50_000


def test_rice_cns_fixed_and_consistent_across_splits() -> None:
    expected_sp2_hits = {"dev": 4, "private": 3, "both": 7}
    for split in ("dev", "private", "both"):
        sp2 = pd.read_parquet(TASK_DIR / "tests" / split / "eqtl_sp2" / "blind_data" / "variants.parquet")
        comb = pd.read_parquet(TASK_DIR / "tests" / split / "eqtl_combined" / "blind_data" / "variants.parquet")
        sp1 = pd.read_parquet(TASK_DIR / "tests" / split / "eqtl_sp1" / "blind_data" / "variants.parquet")

        assert list(sp2.columns) == UNIFIED_COLS
        assert list(comb.columns) == UNIFIED_COLS

        in_cns = sp2["in_cns"].to_numpy(dtype=np.float32)
        cns_sp = sp2["cns_species_count"].to_numpy(dtype=np.float32)
        n_hits = int((in_cns > 0).sum())
        assert n_hits > 0, f"{split}/eqtl_sp2 still has 0 in_cns hits!"
        assert n_hits == expected_sp2_hits[split]
        assert int((cns_sp > 0).sum()) == n_hits
        assert np.all(np.isin(in_cns, [0.0, 1.0]))
        assert np.all((in_cns > 0) == (cns_sp > 0))
        assert float(cns_sp.max()) >= 10.0

        # Exact consistency between eqtl_sp2 and matching rows in eqtl_combined
        comb_sub = comb.set_index("variant_id").loc[sp2["variant_id"].tolist()].reset_index()
        pd.testing.assert_series_equal(comb_sub["in_cns"], sp2["in_cns"])
        pd.testing.assert_series_equal(comb_sub["cns_species_count"], sp2["cns_species_count"])

        # Arabidopsis eqtl_sp1 rows remain intact
        sp1_in_comb = comb.set_index("variant_id").loc[sp1["variant_id"].tolist()].reset_index()
        pd.testing.assert_series_equal(sp1_in_comb["in_cns"], sp1["in_cns"])
        pd.testing.assert_series_equal(sp1_in_comb["cns_species_count"], sp1["cns_species_count"])


def test_train_cross_species_eqtl_schema_fasta_and_zero_leak() -> None:
    assert TRAIN_CS_PATH.exists(), f"Missing {TRAIN_CS_PATH}"
    assert TRAIN_CS_AUDIT_PATH.exists(), f"Missing {TRAIN_CS_AUDIT_PATH}"

    df = pd.read_parquet(TRAIN_CS_PATH)
    assert list(df.columns) == EXPECTED_TRAIN_CS_COLS
    assert len(df) == 2800
    assert df["species_clade"].value_counts().to_dict() == {
        "dicot_arabidopsis": 1400,
        "monocot_rice": 1400,
    }

    # Exact 12-way mutation sign balance per clade (and overall)
    for clade, grp in df.groupby("species_clade", sort=True):
        assert grp["effect_sign"].value_counts().to_dict() == {-1: 700, 1: 700}, f"Sign imbalance in {clade}"
        mut = grp["ref_allele"].astype(str) + ">" + grp["alt_allele"].astype(str)
        ct = pd.crosstab(mut, grp["effect_sign"])
        assert len(ct) == 12, f"Expected all 12 mutation types in {clade}, got {len(ct)}"
        assert -1 in ct.columns and 1 in ct.columns
        assert (ct[-1] == ct[1]).all(), f"Imbalanced 12-way mutation signs in {clade}:\n{ct}"
        assert int((grp["in_cns"].to_numpy(dtype=np.float32) > 0).sum()) >= 10

    # 100% 2,001 bp FASTA center base match
    assert (df["ref_seq_2kb"].str.len() == 2001).all()
    assert (df["alt_seq_2kb"].str.len() == 2001).all()
    assert (df["ref_seq_2kb"].str.slice(1000, 1001).str.upper() == df["ref_allele"].str.upper()).all()
    assert (df["alt_seq_2kb"].str.slice(1000, 1001).str.upper() == df["alt_allele"].str.upper()).all()

    # Exact in_cns <-> cns_species_count consistency
    assert np.all(np.isin(df["in_cns"].to_numpy(dtype=np.float32), [0.0, 1.0]))
    assert np.all((df["in_cns"].to_numpy(dtype=np.float32) > 0) == (df["cns_species_count"].to_numpy(dtype=np.float32) > 0))

    # Zero variant_id and >10 kb coordinate overlap against tests/both/eqtl_*
    sp1_v = pd.read_parquet(TASK_DIR / "tests/both/eqtl_sp1/blind_data/variants.parquet")
    sp2_v = pd.read_parquet(TASK_DIR / "tests/both/eqtl_sp2/blind_data/variants.parquet")
    comb_v = pd.read_parquet(TASK_DIR / "tests/both/eqtl_combined/blind_data/variants.parquet")

    blind_ids = set(sp1_v["variant_id"]) | set(sp2_v["variant_id"]) | set(comb_v["variant_id"])
    assert len(set(df["variant_id"]) & blind_ids) == 0

    sp1_map = _build_pos_map(sp1_v)
    sp2_map = _build_pos_map(sp2_v)
    for clade, ch, pos in zip(df["species_clade"], df["chrom"], df["pos_bp"]):
        if clade == "dicot_arabidopsis":
            assert _min_dist(ch, int(pos), sp1_map) > 10_000
        elif clade == "monocot_rice":
            assert _min_dist(ch, int(pos), sp2_map) > 10_000
        else:
            raise AssertionError(f"Unexpected species_clade: {clade}")

    audit = json.loads(TRAIN_CS_AUDIT_PATH.read_text(encoding="utf-8"))
    al = audit["anti_leak_verification"]
    assert al["variant_id_overlap_all_blind"] == 0
    assert al["target_gene_id_overlap_all_blind"] == 0
    assert al["arabidopsis_within_10kb_of_blind"] == 0
    assert al["rice_within_10kb_of_blind"] == 0
    assert al["min_dist_to_blind_bp_arabidopsis"] > 10_000
    assert al["min_dist_to_blind_bp_rice"] > 10_000
    assert al["ref_base_match_rate"] == 1.0
    assert al["alt_base_match_rate"] == 1.0


def test_maize_train_public_untouched() -> None:
    mz = pd.read_parquet(TRAIN_PUBLIC_DIR / "variants.parquet")
    assert len(mz) == 25_490
    assert list(mz.columns) == UNIFIED_COLS
    assert int((mz["in_cns"] > 0).sum()) == 283


def test_grader_emits_clade_disaggregated_summary(tmp_path: Path) -> None:
    solver = tmp_path / "dummy_antisym_solver.py"
    solver.write_text(
        """
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--train-dir", required=True)
ap.add_argument("--test-dir", required=True)
ap.add_argument("--output-dir", required=True)
a = ap.parse_args()

df = pd.read_parquet(Path(a.test_dir) / "variants.parquet", columns=["variant_id", "ref_allele", "alt_allele", "ref_seq_2kb"])
val = {"A": 0.1, "C": 0.2, "G": 0.3, "T": 0.4}
eff = np.array([val[r] - val[l] for r, l in zip(df["alt_allele"], df["ref_allele"])], dtype=float)
out = pd.DataFrame({"variant_id": df["variant_id"], "pred_effect": eff})
Path(a.output_dir).mkdir(parents=True, exist_ok=True)
out.to_parquet(Path(a.output_dir) / "predictions.parquet", index=False)
""",
        encoding="utf-8",
    )
    rep = grade_aim3_s3(solver, split="dev", timeout_sec=60, run_anti_shortcut_probes=False)
    assert "clade_disaggregated_summary" in rep
    cs = rep["clade_disaggregated_summary"]
    assert "monocot_mean_auroc" in cs
    assert "dicot_mean_auroc" in cs
    assert cs["mpra_host_disclosure"] == EXPECTED_MPRA_DISCLOSURE
    assert cs["rice_in_cns_nonzero_count"] == 4
    assert cs["arabidopsis_cre_enrichment_rate"] == 1.0
    assert cs["rice_cre_enrichment_rate"] == 1.0
    # Exact consistency with reported modality AUROCs
    m = rep["metrics"]
    mz_nold = m["maize_nold_5kb"]["mean_auroc"]
    mpra_a = m["plant_mpra_starr_seq"]["auroc"]
    sp1_a = m["cross_species_eqtl"]["per_species"]["sp1"]["auroc"]
    sp2_a = m["cross_species_eqtl"]["per_species"]["sp2"]["auroc"]
    assert abs(cs["monocot_mean_auroc"] - round(0.5 * (mz_nold + sp2_a), 4)) <= 1e-4
    assert abs(cs["dicot_mean_auroc"] - round(0.5 * (sp1_a + mpra_a), 4)) <= 1e-4


def _cre4_mask(df: pd.DataFrame) -> np.ndarray:
    return (
        (np.abs(df["dist_to_peak_bp"].to_numpy(dtype=np.float64)) <= 250.0)
        | (df["in_cns"].to_numpy(dtype=np.float64) > 0.0)
        | (df["in_hic_loop"].to_numpy(dtype=np.float64) > 0.0)
        | (df["starr_activity"].to_numpy(dtype=np.float64) > 0.0)
    )


def test_s3_v9_cre4_alignment_disjoint_and_fasta() -> None:
    # 1. Train cross-species eQTL: 100% cre4 for both Rice and Arabidopsis
    tr = pd.read_parquet(TRAIN_CS_PATH)
    assert bool(_cre4_mask(tr).all()), "train_cross_species_eqtl must be 100% cre4!"
    for clade, grp in tr.groupby("species_clade", sort=True):
        assert bool(_cre4_mask(grp).all()), f"train/{clade} not 100% cre4"
        assert (grp["ref_seq_2kb"].str.slice(1000, 1001).str.upper() == grp["ref_allele"].str.upper()).all()
        assert (grp["alt_seq_2kb"].str.slice(1000, 1001).str.upper() == grp["alt_allele"].str.upper()).all()

    # 2. dev, private, both: 100% cre4 for both Arabidopsis and Rice + strict alignment
    split_data: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {}
    for split in ("dev", "private", "both"):
        for mod in ("eqtl_sp1", "eqtl_sp2", "eqtl_combined"):
            v = pd.read_parquet(TASK_DIR / "tests" / split / mod / "blind_data" / "variants.parquet")
            y = pd.read_parquet(TASK_DIR / "tests" / split / mod / "hidden_truth" / "labels.parquet")
            assert len(v) == len(y)
            assert (v["variant_id"].to_numpy() == y["variant_id"].to_numpy()).all()
            assert bool(_cre4_mask(v).all()), f"{split}/{mod} not 100% cre4!"
            assert (v["ref_seq_2kb"].str.len() == 2001).all()
            assert (v["alt_seq_2kb"].str.len() == 2001).all()
            assert (v["ref_seq_2kb"].str.slice(1000, 1001).str.upper() == v["ref_allele"].str.upper()).all()
            assert (v["alt_seq_2kb"].str.slice(1000, 1001).str.upper() == v["alt_allele"].str.upper()).all()
            if mod == "eqtl_sp1":
                split_data[split] = (v, y)
                vc = y["effect_sign"].value_counts().to_dict()
                assert vc.get(1, 0) == vc.get(-1, 0), f"{split}/eqtl_sp1 sign imbalance: {vc}"
                mut = v["ref_allele"].astype(str) + ">" + v["alt_allele"].astype(str)
                ct = pd.crosstab(mut, y["effect_sign"])
                assert len(ct) == 12 and (ct[-1] == ct[1]).all(), f"{split}/eqtl_sp1 12-way imbalance"

    # 3. dev species_label anonymization intact
    dev_comb_y = pd.read_parquet(TASK_DIR / "tests/dev/eqtl_combined/hidden_truth/labels.parquet")
    assert set(dev_comb_y["species_label"].unique()) == {"sp1", "sp2"}

    # 4. Zero gene / coord / 10-kb overlap across dev vs private (Arabidopsis)
    dv_v, dv_y = split_data["dev"]
    pv_v, pv_y = split_data["private"]
    assert len(set(dv_y["target_gene_id"]) & set(pv_y["target_gene_id"])) == 0
    assert len(set(zip(dv_v["chrom"], dv_v["pos_bp"])) & set(zip(pv_v["chrom"], pv_v["pos_bp"]))) == 0
    pv_map = _build_pos_map(pv_v)
    for ch, pos in zip(dv_v["chrom"], dv_v["pos_bp"]):
        assert _min_dist(ch, int(pos), pv_map) > 10_000

    # 5. Audit JSON S3-v9 checks
    audit = json.loads(TRAIN_CS_AUDIT_PATH.read_text(encoding="utf-8"))
    assert audit["version"] == "S3-v9"
    al = audit["anti_leak_verification"]
    assert al["arabidopsis_gene_overlap_train_dev"] == 0
    assert al["arabidopsis_gene_overlap_train_private"] == 0
    assert al["arabidopsis_gene_overlap_dev_private"] == 0
    assert al["arabidopsis_coord_overlap_train_dev"] == 0
    assert al["arabidopsis_coord_overlap_train_private"] == 0
    assert al["arabidopsis_coord_overlap_dev_private"] == 0
    assert al["arabidopsis_within_10kb_of_blind"] == 0
    assert al["arabidopsis_within_10kb_dev_private"] == 0
    assert al["rice_within_10kb_of_blind"] == 0
    assert al["all_splits_fasta_100pct"] is True


def test_p5_flank_shuffle_collapse_smooth_ramp() -> None:
    # Pure noise <= 0.510 -> strictly 0.0
    assert _compute_flank_shuffle_collapse(0.505, 0.500) == 0.0
    assert _compute_flank_shuffle_collapse(0.510, 0.500) == 0.0
    # Mid-ramp 0.5175 -> ramp = 0.5
    c_mid = _compute_flank_shuffle_collapse(0.5175, 0.500)
    assert abs(c_mid - 0.5) < 1e-9, f"Expected 0.5 at au=0.5175, got {c_mid}"
    c_mid_half = _compute_flank_shuffle_collapse(0.5175, 0.50875)
    assert abs(c_mid_half - 0.25) < 1e-6, f"Expected 0.25 at au=0.5175/shuf=0.50875, got {c_mid_half}"
    # Above ramp 0.530 -> full ratio
    c_high = _compute_flank_shuffle_collapse(0.530, 0.500)
    assert abs(c_high - 1.0) < 1e-9, f"Expected 1.0 at au=0.530, got {c_high}"
    c_high_half = _compute_flank_shuffle_collapse(0.530, 0.515)
    assert abs(c_high_half - 0.5) < 1e-6, f"Expected 0.5 at au=0.530/shuf=0.515, got {c_high_half}"
    # No collapse when shuffle matches original
    assert _compute_flank_shuffle_collapse(0.530, 0.530) == 0.0
