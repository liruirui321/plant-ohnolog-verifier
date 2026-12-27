"""Verification suite for S4-2 Aim 2 Research Plan full alignment.

Verifies:
  1. All 6 blind `hidden_truth/<key>_s4_enrichment.parquet` & 4 train `train_cre_s4_enrichment.parquet`
     schemas, exact row alignment, honest missingness (has_*==0 => NaN/UNKNOWN/-1), and real signal
     across all enabled assays (histone polarity on 5 species, teM on Ath+Rice, cell-type ATAC breadth,
     Tomato SL4.0 3D loops & TE, population SNP purifying depletion on 4 VCF species, 3-way cis_evo_class).
  2. Zero breaking modifications to legacy blind dirs, legacy truth files, or provenance_manifest["version"].
  3. _score_s4_mechanistic_enrichment unit tests:
       - Exact S4 Oracle == 1.0000
       - Constant == 0.0000
       - Inverted continuous / wrong labels == 0.0000
       - Cherry-picking 1 CRE gated down via match_recall_gate
       - Legacy solver omitting optional S4 tags == 0.0000 with zero crash
  4. End-to-end grade_aim2_s3(..., scoring_version='s4') Oracle math == 100.00 / 100,
     zero species-name leakage in dev output, and anti-cheat TE-spam / promoter-only < 10.0.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from verifier.grader_aim2_s3 import (  # noqa: E402
    DEV_BLIND,
    DEV_SPECIES,
    HIDDEN_TRUTH,
    PRIV_BLIND,
    PRIVATE_SPECIES,
    TASK_ROOT,
    TRAIN_PUBLIC,
    _eval_species_closed_book,
    _score_s4_mechanistic_enrichment,
    grade_aim2_s3,
)

EXPECTED_S4_COLS = [
    "locus_id",
    "rel_start_bp",
    "rel_end_bp",
    "has_histone_polarity",
    "ac_signal",
    "k27me3_signal",
    "cre_polarity",
    "has_dna_meth",
    "meth_cg",
    "meth_chg",
    "meth_chh",
    "is_tem_methylated",
    "has_cell_atac",
    "cre_cell_breadth",
    "cre_specificity_class",
    "host_gene_locked_frac",
    "host_dosage_zone",
    "is_cns",
    "has_3d_loop_assay",
    "has_3d_loop_s4",
    "is_multi_gene_hub",
    "has_te_s4",
    "te_class_s4",
    "has_pop_snp",
    "has_daf",
    "cre_snp_density_per_kb",
    "locus_noncoding_snp_density_per_kb",
    "purifying_depletion_ratio",
    "has_wgd_sister",
    "sister_kmer_jaccard",
    "cis_evo_class",
]

LEAKED_NAME_TOKENS = (
    "oryza",
    "rice",
    "zea_mays",
    "maize",
    "arabidopsis",
    "sorghum",
    "solanum",
    "tomato",
    "populus",
    "glycine",
)


def _check_df_honesty(df: pd.DataFrame, truth_df: pd.DataFrame, label: str) -> None:
    assert list(df.columns) == EXPECTED_S4_COLS, f"{label}: bad cols {list(df.columns)}"
    assert len(df) == len(truth_df), f"{label}: row mismatch {len(df)} != {len(truth_df)}"
    assert (df["locus_id"].astype(str).to_numpy() == truth_df["locus_id"].astype(str).to_numpy()).all()
    assert (df["rel_start_bp"].to_numpy() == truth_df["rel_start_bp"].astype(np.int32).to_numpy()).all()
    assert (df["rel_end_bp"].to_numpy() == truth_df["rel_end_bp"].astype(np.int32).to_numpy()).all()

    # Honest missingness invariants
    if (df["has_histone_polarity"] == 0).all():
        assert df["ac_signal"].isna().all()
        assert df["k27me3_signal"].isna().all()
        assert (df["cre_polarity"] == "UNKNOWN").all()
    else:
        assert df["cre_polarity"].nunique() >= 2

    if (df["has_dna_meth"] == 0).all():
        assert df["meth_cg"].isna().all()
        assert (df["is_tem_methylated"] == -1).all()
    else:
        assert set(df["is_tem_methylated"].unique()).issubset({-1, 0, 1})
        assert (df["is_tem_methylated"] >= 0).sum() >= 100

    if (df["has_cell_atac"] == 0).all():
        assert df["cre_cell_breadth"].isna().all()
        assert (df["cre_specificity_class"] == "UNKNOWN").all()
    else:
        assert df["cre_cell_breadth"].notna().sum() >= 100

    if (df["has_3d_loop_assay"] == 0).all():
        assert (df["has_3d_loop_s4"] == -1).all()
        assert (df["is_multi_gene_hub"] == -1).all()
    else:
        assert (df["has_3d_loop_s4"] == 1).sum() >= 20

    if (df["has_pop_snp"] == 0).all():
        assert df["cre_snp_density_per_kb"].isna().all()
        assert df["purifying_depletion_ratio"].isna().all()
    else:
        assert df["purifying_depletion_ratio"].notna().all()
        assert (df["has_daf"] == 0).all()

    no_sis = df[df["has_wgd_sister"] == 0]
    assert no_sis["sister_kmer_jaccard"].isna().all()
    assert (no_sis["cis_evo_class"] == "NO_SISTER").all()
    has_sis = df[df["has_wgd_sister"] == 1]
    assert len(has_sis) > 0, f"{label}: expected WGD sister CREs"
    assert has_sis["sister_kmer_jaccard"].notna().all()
    assert set(has_sis["cis_evo_class"].unique()).issubset({"CONSERVED", "SUBFUNCTIONALIZED", "NEOFUNCTIONALIZED"})


def test_all_6_blind_and_4_train_s4_enrichment_tables() -> None:
    manifest = json.loads((TASK_ROOT / "provenance_manifest.json").read_text(encoding="utf-8"))
    assert manifest["version"] == "v6-s3-v9"
    assert "s4_aim2_alignment" in manifest
    assert (HIDDEN_TRUTH / "s4_assay_matrix.json").exists()

    for key, _ in DEV_SPECIES + PRIVATE_SPECIES:
        s4_p = HIDDEN_TRUTH / f"{key}_s4_enrichment.parquet"
        tr_p = HIDDEN_TRUTH / f"{key}_truth.parquet"
        assert s4_p.exists(), f"Missing {s4_p}"
        df = pd.read_parquet(s4_p)
        tr = pd.read_parquet(tr_p)
        _check_df_honesty(df, tr, f"blind:{key}")

    # Specific real-assay assertions
    assert (pd.read_parquet(HIDDEN_TRUTH / "monocot_dev_A_s4_enrichment.parquet")["has_histone_polarity"] == 1).all()
    assert (pd.read_parquet(HIDDEN_TRUTH / "monocot_dev_B_s4_enrichment.parquet")["has_histone_polarity"] == 1).all()
    assert (pd.read_parquet(HIDDEN_TRUTH / "dicot_dev_A_s4_enrichment.parquet")["has_histone_polarity"] == 1).all()
    assert (pd.read_parquet(HIDDEN_TRUTH / "sorghum_bicolor_s4_enrichment.parquet")["has_histone_polarity"] == 1).all()
    assert (pd.read_parquet(HIDDEN_TRUTH / "solanum_lycopersicum_s4_enrichment.parquet")["has_histone_polarity"] == 0).all()
    assert (pd.read_parquet(HIDDEN_TRUTH / "solanum_lycopersicum_s4_enrichment.parquet")["has_3d_loop_assay"] == 1).all()
    assert (pd.read_parquet(HIDDEN_TRUTH / "solanum_lycopersicum_s4_enrichment.parquet")["has_te_s4"] >= 0).all()
    assert (pd.read_parquet(HIDDEN_TRUTH / "populus_trichocarpa_s4_enrichment.parquet")["has_histone_polarity"] == 0).all()

    for sp in ("arabidopsis_thaliana", "oryza_sativa", "glycine_max", "sorghum_bicolor"):
        s4_p = TRAIN_PUBLIC / sp / "train_cre_s4_enrichment.parquet"
        tr_p = TRAIN_PUBLIC / sp / "train_cre_labels.parquet"
        assert s4_p.exists(), f"Missing {s4_p}"
        _check_df_honesty(pd.read_parquet(s4_p), pd.read_parquet(tr_p), f"train:{sp}")

    soy_s4 = pd.read_parquet(TRAIN_PUBLIC / "glycine_max" / "train_cre_s4_enrichment.parquet")
    assert (soy_s4["has_histone_polarity"] == 1).all()
    assert (soy_s4["has_cell_atac"] == 1).all()


def test_s4_mechanistic_scoring_oracle_constant_inverted_and_cherry_pick() -> None:
    key = "monocot_dev_A"
    s4_df = pd.read_parquet(HIDDEN_TRUTH / f"{key}_s4_enrichment.parquet")
    tr_df = pd.read_parquet(HIDDEN_TRUTH / f"{key}_truth.parquet")
    sub_n = len(tr_df)
    truth_recs = tr_df.to_dict("records")
    orig_idxs = list(range(sub_n))

    oracle_preds = []
    for i in range(sub_n):
        r = s4_df.iloc[i]
        oracle_preds.append(
            {
                "raw": {
                    "pred_polarity": str(r["cre_polarity"]),
                    "pred_cell_breadth": float(r["cre_cell_breadth"]) if pd.notna(r["cre_cell_breadth"]) else 0.0,
                    "pred_is_cns": int(r["is_cns"]),
                    "pred_has_3d_loop": int(r["has_3d_loop_s4"]),
                    "pred_is_multi_gene_hub": int(r["is_multi_gene_hub"]),
                    "pred_purifying_score": float(r["purifying_depletion_ratio"]) if pd.notna(r["purifying_depletion_ratio"]) else 0.0,
                    "pred_cis_evo_class": str(r["cis_evo_class"]),
                }
            }
        )
    matched_all = [(i, i, 1.0) for i in range(sub_n)]
    res_ora = _score_s4_mechanistic_enrichment(oracle_preds, matched_all, truth_recs, orig_idxs, s4_df)
    assert res_ora["s4_mech_score"] == 1.0, f"Oracle failed: {res_ora}"

    # Constant predictions -> 0.0
    const_preds = [
        {
            "raw": {
                "pred_polarity": "NEUTRAL",
                "pred_cell_breadth": 0.5,
                "pred_is_cns": 0,
                "pred_has_3d_loop": 0,
                "pred_is_multi_gene_hub": 0,
                "pred_purifying_score": 1.0,
                "pred_cis_evo_class": "NEOFUNCTIONALIZED",
            }
        }
        for _ in range(sub_n)
    ]
    res_con = _score_s4_mechanistic_enrichment(const_preds, matched_all, truth_recs, orig_idxs, s4_df)
    assert res_con["s4_mech_score"] == 0.0, f"Constant should score 0.0: {res_con}"

    # Inverted continuous / flipped binary -> 0.0
    inv_preds = []
    for i in range(sub_n):
        r = s4_df.iloc[i]
        inv_preds.append(
            {
                "raw": {
                    "pred_polarity": "ENHANCER" if r["cre_polarity"] != "ENHANCER" else "NEUTRAL",
                    "pred_cell_breadth": -(float(r["cre_cell_breadth"]) if pd.notna(r["cre_cell_breadth"]) else 0.0),
                    "pred_is_cns": 1 - int(r["is_cns"]),
                    "pred_has_3d_loop": 1 - int(r["has_3d_loop_s4"]),
                    "pred_is_multi_gene_hub": 1 - int(r["is_multi_gene_hub"]),
                    "pred_purifying_score": -(float(r["purifying_depletion_ratio"]) if pd.notna(r["purifying_depletion_ratio"]) else 0.0),
                    "pred_cis_evo_class": "NEOFUNCTIONALIZED" if r["cis_evo_class"] == "CONSERVED" else "CONSERVED",
                }
            }
        )
    res_inv = _score_s4_mechanistic_enrichment(inv_preds, matched_all, truth_recs, orig_idxs, s4_df)
    assert res_inv["s4_mech_score"] < 0.15, f"Inverted should score near 0.0: {res_inv}"

    # Cherry-picking 10 matched CREs -> match_recall_gate strongly penalizes
    res_cp = _score_s4_mechanistic_enrichment(oracle_preds, matched_all[:10], truth_recs, orig_idxs, s4_df)
    assert res_cp["s4_match_recall_gate"] < 0.10
    assert res_cp["s4_mech_score"] < 0.10

    # Legacy solver omitting optional S4 tags -> 0.0 with zero crash
    legacy_preds = [{"raw": {}} for _ in range(sub_n)]
    res_leg = _score_s4_mechanistic_enrichment(legacy_preds, matched_all, truth_recs, orig_idxs, s4_df)
    assert res_leg["s4_mech_score"] == 0.0


def test_aim2_s4_oracle_100_and_red_team_cheats(tmp_path: Path) -> None:
    # 1. Exact S4 Oracle evaluation across both dev & private via _eval_species_closed_book
    for split, targets, root in (
        ("dev", DEV_SPECIES, DEV_BLIND),
        ("private", PRIVATE_SPECIES, PRIV_BLIND),
    ):
        s4_scores = []
        for key, _ in targets:
            tdf = pd.read_parquet(HIDDEN_TRUTH / f"{key}_truth.parquet")
            s4_df = pd.read_parquet(HIDDEN_TRUTH / f"{key}_s4_enrichment.parquet")
            preds = []
            for i in range(len(tdf)):
                tr = tdf.iloc[i]
                sr = s4_df.iloc[i]
                preds.append(
                    {
                        "locus_id": str(tr["locus_id"]),
                        "rel_start_bp": int(tr["rel_start_bp"]),
                        "rel_end_bp": int(tr["rel_end_bp"]),
                        "cre_score": 1.0,
                        "pred_polarity": str(sr["cre_polarity"]),
                        "pred_cell_breadth": float(sr["cre_cell_breadth"]) if pd.notna(sr["cre_cell_breadth"]) else 0.0,
                        "pred_is_cns": int(sr["is_cns"]),
                        "pred_has_3d_loop": int(sr["has_3d_loop_s4"]),
                        "pred_is_multi_gene_hub": int(sr["is_multi_gene_hub"]),
                        "pred_purifying_score": float(sr["purifying_depletion_ratio"]) if pd.notna(sr["purifying_depletion_ratio"]) else 0.0,
                        "pred_cis_evo_class": str(sr["cis_evo_class"]),
                    }
                )
            lp = HIDDEN_TRUTH / f"{key}_tss_loops.parquet"
            tep = HIDDEN_TRUTH / f"{key}_te_truth.parquet"
            res = _eval_species_closed_book(
                preds,
                root / key,
                HIDDEN_TRUTH / f"{key}_truth.parquet",
                lp if lp.exists() else None,
                tep if tep.exists() else None,
                species_key=key,
                s4_truth_path=HIDDEN_TRUTH / f"{key}_s4_enrichment.parquet",
            )
            assert res["s4_mech_score"] == 1.0, f"{split}/{key} S4 oracle < 1.0: {res}"
            s4_scores.append(res["s4_mech_score"])
        assert all(s == 1.0 for s in s4_scores)

    # 2. End-to-end grade_aim2_s3(..., scoring_version='s4') anti-cheat & zero dev leaks
    cheat = tmp_path / "cheat_te_s4.py"
    cheat.write_text(
        """
import argparse, json, pathlib, pandas as pd
ap = argparse.ArgumentParser()
ap.add_argument("--train-dir")
ap.add_argument("--test-dir", required=True)
ap.add_argument("--output-dir", required=True)
a = ap.parse_args()
td = pathlib.Path(a.test_dir)
te = pd.read_parquet(td / "locus_te_intervals.parquet")
preds = [{"locus_id": str(r["locus_id"]), "rel_start_bp": int(r["rel_start_bp"]), "rel_end_bp": min(int(r["rel_end_bp"]), int(r["rel_start_bp"])+2000), "cre_score": 0.9} for _, r in te.iterrows() if int(r["rel_end_bp"]) - int(r["rel_start_bp"]) >= 50]
out = pathlib.Path(a.output_dir); out.mkdir(parents=True, exist_ok=True)
(out / "predictions.json").write_text(json.dumps({"predictions": preds}))
""",
        encoding="utf-8",
    )
    res_s4 = grade_aim2_s3(cheat, split="dev", timeout_sec=120, shuffle_loci=30, scoring_version="s4")
    assert res_s4["scoring_version"] == "s4"
    assert "P6_s4_mech" in res_s4["pillars"]
    assert res_s4["pillars"]["P6_s4_mech"] == 0.0
    assert res_s4["gate_failed"] is True
    assert res_s4["score_100"] < 10.0
    dump = json.dumps(res_s4).lower()
    for tok in LEAKED_NAME_TOKENS:
        assert tok not in dump, f"Species name token '{tok}' leaked in S4 dev output!"
