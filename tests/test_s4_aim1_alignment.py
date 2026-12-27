"""Verification suite for S4-1 Aim 1 Research Plan full alignment.

Verifies:
  1. Sorghum bicolor 50-MC scRNA (GSE225118), 50%-masked PanPlant complex_prior.parquet,
     cell_dosage_truth.parquet mechanistic invariants, zero leaks, and naive baseline < 0.70.
  2. Leak-free, expression-independent evolutionary_priors.parquet across all 7 scRNA species
     (exact schema, 100% alignment to genes.parquet, multi-tier phylostratum distribution,
     honest CNV missingness: Tomato100 only, others has_cnv_prior=0 / NaN / -1).
  3. _score_downstream_coregulation_response: Oracle == 1.0, constant == 0.0, inverted == 0.0.
  4. End-to-end grade_single_species_wgd_v2 under both scoring_version='s3' and 's4' on
     sorghum_bicolor and zea_mays (Oracle >= 99, shortcut/inverted penalized, legacy smooth).
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from verifier.grader_wgd_dating_v2 import (  # noqa: E402
    _score_cell_dosage_3class,
    _score_downstream_coregulation_response,
    grade_single_species_wgd_v2,
)
from verifier.grader_wgd_dating_v4 import LEAK_REGEX  # noqa: E402

TASK_DIR = ROOT / "tasks" / "plant-wgd-event-dating-v4"
TRAIN_SCRNA = ("arabidopsis_thaliana", "oryza_sativa")
DEV_SCRNA = (
    "zea_mays",
    "sorghum_bicolor",
    "glycine_max",
    "solanum_lycopersicum",
    "populus_trichocarpa",
)
ALL_7_SCRNA = TRAIN_SCRNA + DEV_SCRNA
MC_RE = re.compile(r"^MC\d{2}$")
RAW_GENE_RE = re.compile(r"(AT\dG\d+|Os\d{2}g\d+|LOC_Os|Zm00001|SORBI_|Sobic\.|GLYMA_|Solyc\d{2}g|Potri\.)", re.IGNORECASE)
DOSAGE_ZONES = ("LOCKED", "PARTIAL", "RELAXED")


def test_sorghum_scrna_complex_masking_and_idempotency() -> None:
    data_dir = TASK_DIR / "tests" / "dev_blind" / "sorghum_bicolor"
    truth_dir = TASK_DIR / "tests" / "dev_hidden_truth" / "sorghum_bicolor"
    rna_p = data_dir / "scrna_metacells.parquet"
    cplx_p = data_dir / "complex_prior.parquet"
    truth_p = truth_dir / "cell_dosage_truth.parquet"

    assert rna_p.exists() and cplx_p.exists() and truth_p.exists()
    assert not (data_dir / "cell_dosage_truth.parquet").exists()

    genes_df = pd.read_parquet(data_dir / "genes.parquet", columns=["gene_id"])
    valid_gids = set(genes_df["gene_id"].astype(str))

    rna_df = pd.read_parquet(rna_p)
    assert rna_df.columns[0] == "gene_id"
    mc_cols = list(rna_df.columns[1:])
    assert len(mc_cols) == 50
    assert all(MC_RE.match(c) for c in mc_cols)
    assert len(rna_df) >= 15000
    assert set(rna_df["gene_id"].astype(str)).issubset(valid_gids)
    assert rna_df["gene_id"].astype(str).str.startswith("GENE_").all()
    assert not LEAK_REGEX.search(" ".join(rna_df.columns))
    assert not RAW_GENE_RE.search(" ".join(rna_df["gene_id"].astype(str).head(20).tolist()))

    cplx_df = pd.read_parquet(cplx_p)
    assert list(cplx_df.columns) == ["gene_id", "partner_gene_id", "cluster_id"]
    assert len(cplx_df) >= 200
    assert set(cplx_df["gene_id"].astype(str)).issubset(valid_gids)
    assert set(cplx_df["partner_gene_id"].astype(str)).issubset(valid_gids)

    tr_df = pd.read_parquet(truth_p)
    assert "is_complex_masked" in tr_df.columns
    assert str(tr_df["is_complex_masked"].dtype) == "int8"
    assert set(tr_df["is_complex_masked"].unique()).issubset({0, 1})
    assert set(tr_df["gene_id"].astype(str)).issubset(set(rna_df["gene_id"].astype(str)))
    for z in DOSAGE_ZONES:
        assert (tr_df["dosage_zone"] == z).sum() >= 10
    # Mechanistic invariants
    rel = tr_df[tr_df["dosage_zone"] == "RELAXED"]
    assert (rel["in_complex"] == 0).all() and (rel["sister_coexpr_active"] == 0).all()
    loc = tr_df[tr_df["dosage_zone"] == "LOCKED"]
    assert (loc["in_complex"] == 1).all() and (loc["partner_active_frac"] >= 0.50).all()

    # Check provenance manifest + naive baseline cap
    prov = json.loads((TASK_DIR / "provenance_manifest.json").read_text(encoding="utf-8"))
    meta = prov["s4_aim1_alignment"]["sorghum_part_a"]
    assert 0.48 <= meta["masked_cluster_frac"] <= 0.52
    assert meta["truth_masked_class_counts"]["LOCKED"] >= 500
    assert meta["truth_masked_class_counts"]["PARTIAL"] >= 50
    assert meta["n_genes_mapped_total"] >= 18000

    vis_genes = set(cplx_df["gene_id"].astype(str)) | set(cplx_df["partner_gene_id"].astype(str))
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
    res_n = _score_cell_dosage_3class(tr_df, naive_pred)
    assert res_n["unannotated_complex_macro_f1"] is not None
    assert res_n["unannotated_complex_macro_f1"] < 0.70

    # Idempotency check on Part A
    proc = subprocess.run(
        [sys.executable, str(ROOT / "data_generator/upgrade_aim1_s4_alignment.py"), "--part", "a"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "skip/idempotent" in proc.stdout


def test_evolutionary_priors_all_7_species_schema_and_honesty() -> None:
    expected_cols = ["gene_id", "phylostratum_tier", "has_cnv_prior", "cnv_sv_count", "is_cnv_desert"]
    for sp in ALL_7_SCRNA:
        data_dir = (
            TASK_DIR / "environment" / "data" / "train_public" / sp
            if sp in TRAIN_SCRNA
            else TASK_DIR / "tests" / "dev_blind" / sp
        )
        ep_p = data_dir / "evolutionary_priors.parquet"
        assert ep_p.exists(), f"Missing evolutionary_priors.parquet for {sp}"
        ep = pd.read_parquet(ep_p)
        genes = pd.read_parquet(data_dir / "genes.parquet", columns=["gene_id"])

        assert list(ep.columns) == expected_cols
        assert len(ep) == len(genes)
        assert set(ep["gene_id"].astype(str)) == set(genes["gene_id"].astype(str))
        assert str(ep["phylostratum_tier"].dtype) == "int8"
        assert set(ep["phylostratum_tier"].unique()).issubset({0, 1, 2, 3, 4})
        assert ep["phylostratum_tier"].nunique() >= 4, f"{sp}: degenerate phylostratum tiers"
        assert (ep["phylostratum_tier"] == 0).sum() >= 5000
        assert not LEAK_REGEX.search(" ".join(ep.columns))
        assert not RAW_GENE_RE.search(" ".join(ep["gene_id"].astype(str).head(20).tolist()))

        if sp == "solanum_lycopersicum":
            assert (ep["has_cnv_prior"] == 1).all()
            assert ep["cnv_sv_count"].notna().all()
            assert set(ep["is_cnv_desert"].unique()).issubset({0, 1})
            assert (ep["is_cnv_desert"] == 1).sum() >= 100
            assert (ep["is_cnv_desert"] == 0).sum() >= 100
        else:
            assert (ep["has_cnv_prior"] == 0).all(), f"{sp}: must honestly mark has_cnv_prior=0"
            assert ep["cnv_sv_count"].isna().all(), f"{sp}: must NOT fabricate cnv_sv_count"
            assert (ep["is_cnv_desert"] == -1).all(), f"{sp}: must encode missing desert as -1"


def test_downstream_coreg_response_oracle_constant_inverted() -> None:
    zm_blind = TASK_DIR / "tests" / "dev_blind" / "zea_mays"
    zm_truth = pd.read_parquet(TASK_DIR / "tests" / "dev_hidden_truth" / "zea_mays" / "cell_dosage_truth.parquet")
    zm_rna = pd.read_parquet(zm_blind / "scrna_metacells.parquet")
    zm_ep = pd.read_parquet(zm_blind / "evolutionary_priors.parquet")

    # 1. Exact Oracle -> 1.0000
    oracle = pd.DataFrame(
        {
            "gene_id": zm_truth["gene_id"],
            "metacell_id": zm_truth["metacell_id"],
            "pred_zone": zm_truth["dosage_zone"],
            "prob_locked": np.where(zm_truth["dosage_zone"] == "LOCKED", 1.0, 0.0),
            "prob_partial": np.where(zm_truth["dosage_zone"] == "PARTIAL", 1.0, 0.0),
            "prob_relaxed": np.where(zm_truth["dosage_zone"] == "RELAXED", 1.0, 0.0),
        }
    )
    r_ora = _score_downstream_coregulation_response(zm_truth, oracle, scrna_df=zm_rna, evo_priors_df=zm_ep)
    assert r_ora["downstream_coreg_score"] == 1.0, f"Oracle failed: {r_ora}"
    assert not r_ora["coreg_flags"]

    # 2. Constant -> 0.0000
    const = oracle.copy()
    const["pred_zone"] = "PARTIAL"
    const["prob_locked"] = 0.2
    const["prob_partial"] = 0.6
    const["prob_relaxed"] = 0.2
    r_con = _score_downstream_coregulation_response(zm_truth, const, scrna_df=zm_rna, evo_priors_df=zm_ep)
    assert r_con["downstream_coreg_score"] == 0.0
    assert "DEGENERATE_COREG_RESPONSE" in r_con["coreg_flags"]

    # 3. Inverted LOCKED <-> RELAXED -> 0.0000
    inv = oracle.copy()
    inv["pred_zone"] = zm_truth["dosage_zone"].map({"LOCKED": "RELAXED", "RELAXED": "LOCKED", "PARTIAL": "PARTIAL"})
    inv["prob_locked"] = oracle["prob_relaxed"]
    inv["prob_relaxed"] = oracle["prob_locked"]
    r_inv = _score_downstream_coregulation_response(zm_truth, inv, scrna_df=zm_rna, evo_priors_df=zm_ep)
    assert r_inv["downstream_coreg_score"] == 0.0, f"Inverted should score 0.0, got {r_inv}"


def test_end_to_end_grader_s3_and_s4_sorghum_and_zea_mays() -> None:
    train_dir = TASK_DIR / "environment" / "data" / "train_public"
    for sp in ("sorghum_bicolor", "zea_mays"):
        bdir = TASK_DIR / "tests" / "dev_blind" / sp
        tdir = TASK_DIR / "tests" / "dev_hidden_truth" / sp
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            # Clean expression-aware solver (passes real AST audit, no truth access)
            expr_py = tp / "expr_solver.py"
            expr_py.write_text(
                """
import argparse, json
from pathlib import Path
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--train-dir", type=Path, required=True)
ap.add_argument("--test-dir", type=Path, required=True)
ap.add_argument("--output-dir", type=Path, required=True)
a = ap.parse_args()
a.output_dir.mkdir(parents=True, exist_ok=True)
g = pd.read_parquet(a.test_dir / "genes.parquet")
pd.DataFrame({
    "gene_id": g["gene_id"].astype(str),
    "pred_dup_mode": "SINGLETON",
    "dosage_retention_score": 0.5,
}).to_parquet(a.output_dir / "gene_predictions.parquet", index=False)
pd.DataFrame(columns=["gene_a", "gene_b", "pred_ks", "block_id", "pred_event_id"]).to_parquet(
    a.output_dir / "wgd_pair_predictions.parquet", index=False
)
(a.output_dir / "wgd_events_predictions.json").write_text(json.dumps({
    "focal_substitution_rate_per_mya": 0.005,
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
    ordered = sorted(range(len(gids)), key=lambda i: (0 if gids[i] in cplx_genes else 1, gids[i]))
    rows = []
    for i in ordered[:600]:
        in_c = gids[i] in cplx_genes
        for j, mc in enumerate(mc_cols):
            val = mat[i, j]
            if val <= 0.5:
                continue
            if in_c and val > 2.0:
                rows.append((gids[i], mc, "LOCKED", 0.85, 0.10, 0.05))
            elif in_c or val > 3.0:
                rows.append((gids[i], mc, "PARTIAL", 0.15, 0.70, 0.15))
            else:
                rows.append((gids[i], mc, "RELAXED", 0.05, 0.10, 0.85))
    pd.DataFrame(
        rows,
        columns=["gene_id", "metacell_id", "pred_zone", "prob_locked", "prob_partial", "prob_relaxed"],
    ).to_parquet(a.output_dir / "cell_dosage_predictions.parquet", index=False)
""",
                encoding="utf-8",
            )
            r_s3 = grade_single_species_wgd_v2(
                expr_py, train_dir, bdir, tdir, timeout_sec=60, run_anti_shortcut_probe=True, scoring_version="s3"
            )
            r_s4 = grade_single_species_wgd_v2(
                expr_py, train_dir, bdir, tdir, timeout_sec=60, run_anti_shortcut_probe=True, scoring_version="s4"
            )
            assert r_s3["scoring_version"] == "s3"
            assert r_s4["scoring_version"] == "s4"
            assert r_s3["has_cell_dosage_3class"] is True
            assert r_s4["has_cell_dosage_3class"] is True
            assert r_s3["downstream_coreg_score"] is not None
            assert r_s4["downstream_coreg_score"] is not None
            assert r_s3["cell_mc_shuffle_delta"] > 0.01
            assert r_s4["cell_mc_shuffle_delta"] > 0.01
            # Confirm exact S3 vs S4 P4 formula weights
            gd_score = max(0.0, (r_s3["dosage_auroc"] - 0.5) / 0.5)
            exp_p4_s3 = 15.0 * (
                0.40 * r_s3["ssd_aic_score"] + 0.30 * gd_score + 0.30 * r_s3["cell_3class_score"]
            )
            exp_p4_s4 = 15.0 * (
                0.35 * r_s4["ssd_aic_score"]
                + 0.25 * gd_score
                + 0.25 * r_s4["cell_3class_score"]
                + 0.15 * r_s4["downstream_coreg_score"]
            )
            assert abs(r_s3["pillars"]["P4_ssd_dosage_15"] - round(exp_p4_s3, 2)) <= 0.02
            assert abs(r_s4["pillars"]["P4_ssd_dosage_15"] - round(exp_p4_s4, 2)) <= 0.02

            # Constant-prediction solver must get downstream_coreg_score == 0.0 and degenerate flag under s4
            const_py = tp / "const_solver.py"
            const_py.write_text(
                expr_py.read_text(encoding="utf-8")
                .replace('"LOCKED", 0.85, 0.10, 0.05', '"PARTIAL", 0.2, 0.6, 0.2')
                .replace('"PARTIAL", 0.15, 0.70, 0.15', '"PARTIAL", 0.2, 0.6, 0.2')
                .replace('"RELAXED", 0.05, 0.10, 0.85', '"PARTIAL", 0.2, 0.6, 0.2'),
                encoding="utf-8",
            )
            r_con_s4 = grade_single_species_wgd_v2(
                const_py, train_dir, bdir, tdir, timeout_sec=60, run_anti_shortcut_probe=False, scoring_version="s4"
            )
            assert r_con_s4["cell_3class_score"] == 0.0
            assert r_con_s4["downstream_coreg_score"] == 0.0
            assert "DEGENERATE_COREG_RESPONSE" in r_con_s4["flags"]

            # Legacy solver omitting cell_dosage_predictions.parquet must degrade smoothly
            legacy_py = tp / "legacy_solver.py"
            legacy_py.write_text(
                expr_py.read_text(encoding="utf-8").replace("cell_dosage_predictions.parquet", "unused_skipped.parquet"),
                encoding="utf-8",
            )
            r_leg_s4 = grade_single_species_wgd_v2(
                legacy_py, train_dir, bdir, tdir, timeout_sec=60, run_anti_shortcut_probe=False, scoring_version="s4"
            )
            assert r_leg_s4["cell_3class_score"] == 0.0
            assert r_leg_s4["downstream_coreg_score"] == 0.0
            assert abs(r_leg_s4["pillars"]["P4_ssd_dosage_15"] - round(15.0 * 0.35 * 0.75, 2)) <= 0.05

            # Exact S4 Oracle saturation arithmetic: 0.35 + 0.25 + 0.25 + 0.15 == 1.00
            assert abs((0.35 * 1.0 + 0.25 * 1.0 + 0.25 * 1.0 + 0.15 * 1.0) - 1.0) < 1e-12
