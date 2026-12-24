"""Verification suite for S3-v8 Aim 1 B1 (PanPlant complex de-biasing + 6-species 3-class task)."""

from __future__ import annotations

import json
import re
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from verifier.grader_wgd_dating_v2 import (
    _score_cell_dosage_3class,
    grade_single_species_wgd_v2,
)
from verifier.grader_wgd_dating_v4 import LEAK_REGEX, grade_aim1_s3

ROOT = Path(__file__).resolve().parents[1]
TASK_DIR = ROOT / "tasks" / "plant-wgd-event-dating-v4"

TRAIN_SCRNA = ("arabidopsis_thaliana", "oryza_sativa")
DEV_SCRNA = ("zea_mays", "glycine_max", "solanum_lycopersicum", "populus_trichocarpa")
ALL_6_SCRNA = TRAIN_SCRNA + DEV_SCRNA
NON_SEED_BASAL = ("physcomitrium_patens", "amborella_trichopoda", "nymphaea_colorata")
DOSAGE_ZONES = ("LOCKED", "PARTIAL", "RELAXED")
MC_RE = re.compile(r"^MC\d{2}$")
RAW_GENE_RE = re.compile(r"(AT\dG\d+|Os\d{2}g\d+|LOC_Os|Zm00001|GLYMA_|Solyc\d{2}g|Potri\.|SELMODRAFT_)", re.IGNORECASE)


def test_6species_cell_dosage_schema_alignment_and_zero_leaks() -> None:
    expected_label_cols = [
        "gene_id",
        "metacell_id",
        "dosage_zone",
        "in_complex",
        "partner_active_frac",
        "sister_coexpr_active",
        "gene_expr_breadth",
    ]
    for sp in ALL_6_SCRNA:
        if sp in TRAIN_SCRNA:
            data_dir = TASK_DIR / "environment/data/train_public" / sp
            label_p = data_dir / "cell_dosage_train_labels.parquet"
        else:
            data_dir = TASK_DIR / "tests/dev_blind" / sp
            label_p = TASK_DIR / "tests/dev_hidden_truth" / sp / "cell_dosage_truth.parquet"
            # Verify truth file is NOT leaked inside dev_blind/
            assert not (data_dir / "cell_dosage_truth.parquet").exists()
            assert not (data_dir / "cell_dosage_train_labels.parquet").exists()

        genes_df = pd.read_parquet(data_dir / "genes.parquet", columns=["gene_id"])
        valid_gids = set(genes_df["gene_id"].astype(str))

        rna_p = data_dir / "scrna_metacells.parquet"
        cplx_p = data_dir / "complex_prior.parquet"
        assert rna_p.exists() and rna_p.stat().st_size > 1000
        assert cplx_p.exists() and cplx_p.stat().st_size > 500
        assert label_p.exists() and label_p.stat().st_size > 1000

        # 1. scrna_metacells.parquet checks
        rna_df = pd.read_parquet(rna_p)
        assert rna_df.columns[0] == "gene_id"
        mc_cols = list(rna_df.columns[1:])
        assert len(mc_cols) == 50, f"{sp}: expected 50 MC cols, got {len(mc_cols)}"
        assert all(MC_RE.match(c) for c in mc_cols), f"{sp}: non-anonymized MC cols: {mc_cols[:5]}"
        assert set(rna_df["gene_id"].astype(str)).issubset(valid_gids), f"{sp}: unaligned scrna gene_id"
        assert rna_df["gene_id"].astype(str).str.startswith("GENE_").all()
        assert len(rna_df) >= 15000, f"{sp}: unexpectedly few scrna genes: {len(rna_df)}"
        # Zero species/common-name leakage in column headers or sample IDs
        hdr_text = " ".join(rna_df.columns)
        assert not LEAK_REGEX.search(hdr_text), f"{sp}: leak in scrna cols: {hdr_text}"
        assert not RAW_GENE_RE.search(" ".join(rna_df["gene_id"].astype(str).head(20).tolist()))

        # 2. complex_prior.parquet checks (strictly expression-independent!)
        cplx_df = pd.read_parquet(cplx_p)
        assert list(cplx_df.columns) == ["gene_id", "partner_gene_id", "cluster_id"]
        assert len(cplx_df) >= 200, f"{sp}: too few complex prior edges: {len(cplx_df)}"
        assert set(cplx_df["gene_id"].astype(str)).issubset(valid_gids)
        assert set(cplx_df["partner_gene_id"].astype(str)).issubset(valid_gids)
        assert (cplx_df["gene_id"].astype(str) != cplx_df["partner_gene_id"].astype(str)).all()
        assert not any(k in " ".join(cplx_df.columns).lower() for k in ("expr", "corr", "cpm", "zone", "locked"))

        # 3. label / truth parquet checks
        lbl_df = pd.read_parquet(label_p)
        if sp in TRAIN_SCRNA:
            assert list(lbl_df.columns) == expected_label_cols
        else:
            assert list(lbl_df.columns) in (expected_label_cols, expected_label_cols + ["is_complex_masked"])
            if "is_complex_masked" in lbl_df.columns:
                assert str(lbl_df["is_complex_masked"].dtype) == "int8"
                assert set(lbl_df["is_complex_masked"].unique()).issubset({0, 1})
        assert set(lbl_df["gene_id"].astype(str)).issubset(valid_gids)
        assert set(lbl_df["gene_id"].astype(str)).issubset(set(rna_df["gene_id"].astype(str)))
        assert set(lbl_df["metacell_id"].astype(str)).issubset(set(mc_cols))
        counts = lbl_df["dosage_zone"].value_counts().to_dict()
        for zone in DOSAGE_ZONES:
            assert counts.get(zone, 0) >= 10, f"{sp}: missing/tiny class {zone}: {counts}"
        # Mechanistic invariant: RELAXED must have in_complex==0 and sister_coexpr_active==0
        rel_sub = lbl_df[lbl_df["dosage_zone"] == "RELAXED"]
        assert (rel_sub["in_complex"] == 0).all()
        assert (rel_sub["sister_coexpr_active"] == 0).all()
        # LOCKED must have in_complex==1 and partner_active_frac >= 0.50
        loc_sub = lbl_df[lbl_df["dosage_zone"] == "LOCKED"]
        assert (loc_sub["in_complex"] == 1).all()
        assert (loc_sub["partner_active_frac"] >= 0.50).all()


def test_panplant_selml_complex_debiasing_and_manifest() -> None:
    prov = json.loads((TASK_DIR / "provenance_manifest.json").read_text(encoding="utf-8"))
    assert "s3_v8_b1_panplant_complex_debiasing" in prov
    deb = prov["s3_v8_b1_panplant_complex_debiasing"]
    assert "selml" in deb["reference_species"]
    assert "soybn" in deb["reference_species"]
    assert deb["diamond_thresholds"]["pident_min"] == 35.0
    assert deb["diamond_thresholds"]["evalue_max"] == 1e-10

    for sp in NON_SEED_BASAL:
        meta = deb["species"][sp]
        assert meta["after_total_cplx"] >= meta["before_total_cplx"]
        assert meta["after_wgd_cplx"] >= meta["before_wgd_cplx"]
        assert meta["selml_best_hits"] > 0, f"{sp}: expected real selml rescues"
        gt_p = TASK_DIR / "tests/private_hidden_truth" / sp / "gene_truth.parquet"
        gt = pd.read_parquet(gt_p)
        assert list(gt.columns) == ["gene_id", "dup_mode", "in_protein_complex"]
        assert int(gt["in_protein_complex"].sum()) == meta["after_total_cplx"]
        wgd_cplx = int(((gt["dup_mode"] == "WGD_OHNOLOG") & (gt["in_protein_complex"] == 1)).sum())
        assert wgd_cplx == meta["after_wgd_cplx"]

    # Confirm Amborella basal angiosperm complex count improved substantially
    assert deb["species"]["amborella_trichopoda"]["after_wgd_cplx"] > deb["species"]["amborella_trichopoda"]["before_wgd_cplx"]


def test_cell_dosage_scoring_unit_and_anti_constant_gate() -> None:
    truth_df = pd.DataFrame(
        {
            "gene_id": [f"GENE_{i:04d}" for i in range(60)],
            "metacell_id": [f"MC{i % 10:02d}" for i in range(60)],
            "dosage_zone": (["LOCKED"] * 20) + (["PARTIAL"] * 20) + (["RELAXED"] * 20),
            "gene_expr_breadth": np.tile(np.linspace(0.2, 0.9, 10), 6),
        }
    )
    # Perfect predictions -> score 1.0
    perf_pred = pd.DataFrame(
        {
            "gene_id": truth_df["gene_id"],
            "metacell_id": truth_df["metacell_id"],
            "pred_zone": truth_df["dosage_zone"],
            "prob_locked": np.where(truth_df["dosage_zone"] == "LOCKED", 0.9, 0.05),
            "prob_partial": np.where(truth_df["dosage_zone"] == "PARTIAL", 0.9, 0.05),
            "prob_relaxed": np.where(truth_df["dosage_zone"] == "RELAXED", 0.9, 0.05),
        }
    )
    res_perf = _score_cell_dosage_3class(truth_df, perf_pred)
    assert res_perf["cell_dosage_macro_f1"] == 1.0
    assert res_perf["within_breadth_locked_vs_relaxed_auroc"] == 1.0
    assert res_perf["cell_3class_score"] == 1.0
    assert not res_perf["flags"]

    # Constant predictions -> score 0.0 + flag
    const_pred = perf_pred.copy()
    const_pred["pred_zone"] = "PARTIAL"
    const_pred["prob_locked"] = 0.2
    const_pred["prob_partial"] = 0.6
    const_pred["prob_relaxed"] = 0.2
    res_const = _score_cell_dosage_3class(truth_df, const_pred)
    assert res_const["cell_3class_score"] == 0.0
    assert "CONSTANT_CELL_DOSAGE_PREDICTION" in res_const["flags"]
    assert res_perf["unannotated_complex_macro_f1"] is None  # backward-compat when column absent

    # S3-v9 branch: is_complex_masked present -> 0.45 / 0.35 / 0.20 weighting
    truth_masked = truth_df.copy()
    truth_masked["in_complex"] = np.where(truth_masked["dosage_zone"] == "LOCKED", 1, 0).astype(np.int8)
    truth_masked["is_complex_masked"] = np.where(
        (truth_masked["dosage_zone"] == "LOCKED") | (np.arange(len(truth_masked)) % 4 == 0),
        1,
        0,
    ).astype(np.int8)
    res_m_perf = _score_cell_dosage_3class(truth_masked, perf_pred)
    assert res_m_perf["unannotated_complex_macro_f1"] == 1.0
    assert res_m_perf["cell_3class_score"] == 1.0

    # Miss all LOCKED on masked rows while getting PARTIAL/RELAXED right -> penalized via unannotated_complex_macro_f1
    miss_locked = perf_pred.copy()
    miss_locked.loc[truth_masked["dosage_zone"] == "LOCKED", "pred_zone"] = "PARTIAL"
    miss_locked.loc[truth_masked["dosage_zone"] == "LOCKED", "prob_locked"] = 0.1
    miss_locked.loc[truth_masked["dosage_zone"] == "LOCKED", "prob_partial"] = 0.8
    res_m_miss = _score_cell_dosage_3class(truth_masked, miss_locked)
    assert res_m_miss["unannotated_complex_macro_f1"] < 0.70
    assert res_m_miss["cell_3class_score"] < 0.70


def test_s3_v9_unannotated_complex_masking_idempotency_and_naive_cap() -> None:
    import subprocess
    import sys

    prov = json.loads((TASK_DIR / "provenance_manifest.json").read_text(encoding="utf-8"))
    assert "s3_v9_unannotated_complex_hardening" in prov
    s3v9 = prov["s3_v9_unannotated_complex_hardening"]
    assert s3v9["seed"] == 202612
    assert s3v9["train_public_unmasked"] is True

    # 1. Confirm train_public complex_prior files were NOT masked
    for sp in TRAIN_SCRNA:
        cp_tr = TASK_DIR / "environment/data/train_public" / sp / "complex_prior.parquet"
        lbl_tr = TASK_DIR / "environment/data/train_public" / sp / "cell_dosage_train_labels.parquet"
        assert "is_complex_masked" not in pd.read_parquet(lbl_tr).columns
        prev_meta = prov["s3_v8_b1_cell_dosage_3class"]["species"][sp]
        assert pd.read_parquet(cp_tr)["cluster_id"].nunique() == prev_meta["n_complex_prior_clusters"]
        assert len(pd.read_parquet(cp_tr)) == prev_meta["n_complex_prior_edges"]

    # 2. Confirm exact ~50% cluster masking on all 4 scRNA dev species & naive formula < 0.70
    for sp in DEV_SCRNA:
        cp_p = TASK_DIR / "tests/dev_blind" / sp / "complex_prior.parquet"
        tr_p = TASK_DIR / "tests/dev_hidden_truth" / sp / "cell_dosage_truth.parquet"
        cp_df = pd.read_parquet(cp_p)
        tr_df = pd.read_parquet(tr_p)
        meta = s3v9["species"][sp]

        assert "is_complex_masked" in tr_df.columns
        assert str(tr_df["is_complex_masked"].dtype) == "int8"
        assert cp_df["cluster_id"].nunique() == meta["kept_clusters"]
        assert len(cp_df) == meta["kept_edges"]
        assert 0.48 <= meta["masked_cluster_frac"] <= 0.52
        assert meta["truth_masked_class_counts"]["LOCKED"] >= 500
        assert meta["truth_masked_class_counts"]["PARTIAL"] >= 50
        for z in DOSAGE_ZONES:
            assert (tr_df["dosage_zone"] == z).sum() >= 10

        # Naive pure-complex_prior threshold formula must score < 0.70 on unannotated_complex_macro_f1
        vis_genes = set(cp_df["gene_id"].astype(str)) | set(cp_df["partner_gene_id"].astype(str))
        naive_pred = pd.DataFrame(
            {
                "gene_id": tr_df["gene_id"].astype(str),
                "metacell_id": tr_df["metacell_id"].astype(str),
                "pred_zone": np.where(tr_df["gene_id"].astype(str).isin(vis_genes), "LOCKED", "RELAXED"),
                "prob_locked": np.where(tr_df["gene_id"].astype(str).isin(vis_genes), 0.9, 0.05),
                "prob_partial": 0.05,
                "prob_relaxed": np.where(tr_df["gene_id"].astype(str).isin(vis_genes), 0.05, 0.9),
            }
        )
        res_pure = _score_cell_dosage_3class(tr_df, naive_pred)
        assert res_pure["unannotated_complex_macro_f1"] is not None
        assert res_pure["unannotated_complex_macro_f1"] < 0.70, (
            f"{sp}: naive pure complex_prior scored {res_pure['unannotated_complex_macro_f1']}"
        )

        # Even naive complex_prior + exact sister_coexpr oracle must score < 0.70
        naive_sis_pred = pd.DataFrame(
            {
                "gene_id": tr_df["gene_id"].astype(str),
                "metacell_id": tr_df["metacell_id"].astype(str),
                "pred_zone": np.where(
                    tr_df["gene_id"].astype(str).isin(vis_genes),
                    "LOCKED",
                    np.where(tr_df["sister_coexpr_active"] == 1, "PARTIAL", "RELAXED"),
                ),
                "prob_locked": np.where(tr_df["gene_id"].astype(str).isin(vis_genes), 0.9, 0.05),
                "prob_partial": np.where(
                    (~tr_df["gene_id"].astype(str).isin(vis_genes)) & (tr_df["sister_coexpr_active"] == 1),
                    0.9,
                    0.05,
                ),
                "prob_relaxed": np.where(
                    (~tr_df["gene_id"].astype(str).isin(vis_genes)) & (tr_df["sister_coexpr_active"] == 0),
                    0.9,
                    0.05,
                ),
            }
        )
        res_sis = _score_cell_dosage_3class(tr_df, naive_sis_pred)
        assert res_sis["unannotated_complex_macro_f1"] < 0.70, (
            f"{sp}: naive cplx+sister scored {res_sis['unannotated_complex_macro_f1']}"
        )

    # 3. Verify script idempotency (re-running never double-masks)
    before_lens = {sp: len(pd.read_parquet(TASK_DIR / "tests/dev_blind" / sp / "complex_prior.parquet")) for sp in DEV_SCRNA}
    before_cl = {sp: pd.read_parquet(TASK_DIR / "tests/dev_blind" / sp / "complex_prior.parquet")["cluster_id"].nunique() for sp in DEV_SCRNA}
    proc = subprocess.run(
        [sys.executable, str(ROOT / "data_generator/upgrade_aim1_s3_v9_hardening.py")],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "skip/idempotent" in proc.stdout
    for sp in DEV_SCRNA:
        cp_after = pd.read_parquet(TASK_DIR / "tests/dev_blind" / sp / "complex_prior.parquet")
        assert len(cp_after) == before_lens[sp], f"{sp}: double-masked edges!"
        assert cp_after["cluster_id"].nunique() == before_cl[sp], f"{sp}: double-masked clusters!"


def test_backward_compat_grader_and_mock_cell_solver_and_shuffle_gate() -> None:
    train_dir = TASK_DIR / "environment/data/train_public"
    # Test on Zea mays (has cell_dosage_truth.parquet) and Coffea canephora (non-scRNA)
    zm_blind = TASK_DIR / "tests/dev_blind/zea_mays"
    zm_truth = TASK_DIR / "tests/dev_hidden_truth/zea_mays"
    cf_blind = TASK_DIR / "tests/dev_blind/coffea_canephora"
    cf_truth = TASK_DIR / "tests/dev_hidden_truth/coffea_canephora"

    with tempfile.TemporaryDirectory() as tmp:
        # 1. Legacy solver (NO cell_dosage_predictions.parquet emitted)
        legacy_py = Path(tmp) / "legacy_solver.py"
        legacy_py.write_text(
            """
import argparse, json
from pathlib import Path
import pandas as pd
p = argparse.ArgumentParser()
p.add_argument("--train-dir", type=Path, required=True)
p.add_argument("--test-dir", type=Path, required=True)
p.add_argument("--output-dir", type=Path, required=True)
a = p.parse_args()
a.output_dir.mkdir(parents=True, exist_ok=True)
g = pd.read_parquet(a.test_dir / "genes.parquet")
pd.DataFrame({"gene_id": g["gene_id"].astype(str), "pred_dup_mode": "SINGLETON", "dosage_retention_score": 0.5}).to_parquet(a.output_dir / "gene_predictions.parquet", index=False)
pd.DataFrame(columns=["gene_a", "gene_b", "pred_ks", "block_id", "pred_event_id"]).to_parquet(a.output_dir / "wgd_pair_predictions.parquet", index=False)
(a.output_dir / "wgd_events_predictions.json").write_text(json.dumps({
    "focal_substitution_rate_per_mya": 0.005,
    "sister_ortholog_ks_mode": 0.5,
    "rate_adjusted_sister_ks": 0.5,
    "ssd_background_model": {"lambda_decay": 1.5, "delta_aic_vs_ssd_only": 100.0, "ssd_only_rejected": True},
    "events": [],
}), encoding="utf-8")
""",
            encoding="utf-8",
        )
        rep_zm_leg = grade_single_species_wgd_v2(legacy_py, train_dir, zm_blind, zm_truth, timeout_sec=30, run_anti_shortcut_probe=False)
        rep_cf_leg = grade_single_species_wgd_v2(legacy_py, train_dir, cf_blind, cf_truth, timeout_sec=30, run_anti_shortcut_probe=False)
        assert rep_zm_leg["has_cell_dosage_3class"] is True
        assert rep_zm_leg["cell_3class_score"] == 0.0
        assert rep_zm_leg["unannotated_complex_macro_f1"] == 0.0
        # ssd_aic_score = 0.75 (lambda>0.05 + daic>=10 & rej), dosage_auroc=0.5 -> p4 = 0.40 * 0.75 = 0.30 -> 4.50 pts
        assert abs(rep_zm_leg["pillars"]["P4_ssd_dosage_15"] - 4.50) < 0.05
        # Non-scRNA species unchanged: p4 = 0.50 * 0.75 = 0.375 -> 5.62 pts
        assert rep_cf_leg["has_cell_dosage_3class"] is False
        assert rep_cf_leg["unannotated_complex_macro_f1"] is None
        assert abs(rep_cf_leg["pillars"]["P4_ssd_dosage_15"] - 5.62) < 0.05

        # 2. Expression-aware mock solver emitting cell_dosage_predictions.parquet (sensitive to MC shuffle)
        expr_py = Path(tmp) / "expr_solver.py"
        expr_py.write_text(
            """
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
p = argparse.ArgumentParser()
p.add_argument("--train-dir", type=Path, required=True)
p.add_argument("--test-dir", type=Path, required=True)
p.add_argument("--output-dir", type=Path, required=True)
a = p.parse_args()
a.output_dir.mkdir(parents=True, exist_ok=True)
g = pd.read_parquet(a.test_dir / "genes.parquet")
pd.DataFrame({"gene_id": g["gene_id"].astype(str), "pred_dup_mode": "SINGLETON", "dosage_retention_score": 0.5}).to_parquet(a.output_dir / "gene_predictions.parquet", index=False)
pd.DataFrame(columns=["gene_a", "gene_b", "pred_ks", "block_id", "pred_event_id"]).to_parquet(a.output_dir / "wgd_pair_predictions.parquet", index=False)
(a.output_dir / "wgd_events_predictions.json").write_text(json.dumps({
    "focal_substitution_rate_per_mya": 0.005,
    "sister_ortholog_ks_mode": 0.5,
    "rate_adjusted_sister_ks": 0.5,
    "ssd_background_model": {"lambda_decay": 1.5, "delta_aic_vs_ssd_only": 100.0, "ssd_only_rejected": True},
    "events": [],
}), encoding="utf-8")
rna_p = a.test_dir / "scrna_metacells.parquet"
cplx_p = a.test_dir / "complex_prior.parquet"
if rna_p.exists() and cplx_p.exists():
    rna = pd.read_parquet(rna_p)
    cplx = pd.read_parquet(cplx_p)
    cplx_genes = set(cplx["gene_id"].astype(str))
    mc_cols = [c for c in rna.columns if c != "gene_id"]
    mat = rna[mc_cols].to_numpy(dtype=float)
    gids = rna["gene_id"].astype(str).tolist()
    rows = []
    # Predict on first 2000 expressed pairs per quick test (includes complex genes first)
    ordered = sorted(range(len(gids)), key=lambda i: (0 if gids[i] in cplx_genes else 1, gids[i]))
    for i in ordered[:600]:
        in_c = gids[i] in cplx_genes
        for j, mc in enumerate(mc_cols):
            val = mat[i, j]
            if val <= 0.5:
                continue
            if in_c and val > 2.5:
                rows.append((gids[i], mc, "LOCKED", 0.8, 0.15, 0.05))
            elif in_c or val > 3.0:
                rows.append((gids[i], mc, "PARTIAL", 0.15, 0.7, 0.15))
            else:
                rows.append((gids[i], mc, "RELAXED", 0.05, 0.15, 0.8))
    pd.DataFrame(rows, columns=["gene_id", "metacell_id", "pred_zone", "prob_locked", "prob_partial", "prob_relaxed"]).to_parquet(
        a.output_dir / "cell_dosage_predictions.parquet", index=False
    )
""",
            encoding="utf-8",
        )
        rep_zm_expr = grade_single_species_wgd_v2(expr_py, train_dir, zm_blind, zm_truth, timeout_sec=30, run_anti_shortcut_probe=True)
        assert rep_zm_expr["has_cell_dosage_3class"] is True
        assert rep_zm_expr["cell_mc_shuffle_delta"] is not None
        assert rep_zm_expr["cell_mc_shuffle_delta"] > 0.01
        assert "CELL_DOSAGE_IGNORES_METACELLS" not in rep_zm_expr["flags"]
        assert "CONSTANT_CELL_DOSAGE_PREDICTION" not in rep_zm_expr["flags"]

        # 3. Shortcut solver that ignores scrna_metacells.parquet (only uses complex_prior)
        shortcut_py = Path(tmp) / "shortcut_solver.py"
        shortcut_py.write_text(
            """
import argparse, json
from pathlib import Path
import pandas as pd
p = argparse.ArgumentParser()
p.add_argument("--train-dir", type=Path, required=True)
p.add_argument("--test-dir", type=Path, required=True)
p.add_argument("--output-dir", type=Path, required=True)
a = p.parse_args()
a.output_dir.mkdir(parents=True, exist_ok=True)
g = pd.read_parquet(a.test_dir / "genes.parquet")
pd.DataFrame({"gene_id": g["gene_id"].astype(str), "pred_dup_mode": "SINGLETON", "dosage_retention_score": 0.5}).to_parquet(a.output_dir / "gene_predictions.parquet", index=False)
pd.DataFrame(columns=["gene_a", "gene_b", "pred_ks", "block_id", "pred_event_id"]).to_parquet(a.output_dir / "wgd_pair_predictions.parquet", index=False)
(a.output_dir / "wgd_events_predictions.json").write_text(json.dumps({
    "focal_substitution_rate_per_mya": 0.005,
    "sister_ortholog_ks_mode": 0.5,
    "rate_adjusted_sister_ks": 0.5,
    "ssd_background_model": {"lambda_decay": 1.5, "delta_aic_vs_ssd_only": 100.0, "ssd_only_rejected": True},
    "events": [],
}), encoding="utf-8")
cplx_p = a.test_dir / "complex_prior.parquet"
if cplx_p.exists():
    cplx = pd.read_parquet(cplx_p)
    cplx_genes = set(cplx["gene_id"].astype(str))
    gids = g["gene_id"].astype(str).tolist()
    rows = []
    for gid in gids[:500]:
        if gid in cplx_genes:
            rows.append((gid, "MC00", "LOCKED", 0.9, 0.05, 0.05))
        else:
            rows.append((gid, "MC00", "RELAXED", 0.05, 0.05, 0.9))
    pd.DataFrame(rows, columns=["gene_id", "metacell_id", "pred_zone", "prob_locked", "prob_partial", "prob_relaxed"]).to_parquet(
        a.output_dir / "cell_dosage_predictions.parquet", index=False
    )
""",
            encoding="utf-8",
        )
        rep_zm_sc = grade_single_species_wgd_v2(shortcut_py, train_dir, zm_blind, zm_truth, timeout_sec=30, run_anti_shortcut_probe=True)
        assert rep_zm_sc["cell_mc_shuffle_delta"] == 0.0
        assert "CELL_DOSAGE_IGNORES_METACELLS" in rep_zm_sc["flags"]

        # 4. Zero-leak check through full grade_aim1_s3(split="dev")
        rep_dev = grade_aim1_s3(legacy_py, split="dev", timeout_per_species=30, run_anti_shortcut_probe=False, max_workers=4)
        assert rep_dev["anonymized"] is True
        leaks = [m.group(0) for m in LEAK_REGEX.finditer(json.dumps(rep_dev))]
        assert not leaks, f"Dev JSON leaked tokens: {leaks}"
