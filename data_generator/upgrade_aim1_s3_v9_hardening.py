#!/usr/bin/env python3
"""S3-v9 Aim 1 Unannotated-Complex 3-Class Hardening Script.

Deterministically masks out 50% of unique `cluster_id` protein complexes in
`dev_blind/{zea_mays,glycine_max,solanum_lycopersicum,populus_trichocarpa}/complex_prior.parquet`
(per-species seed=202612) so half of true complexes are unannotated at blind
test time. Never masks `train_public/`.

Adds `is_complex_masked` (`int8`, 0/1) to each species'
`dev_hidden_truth/{sp}/cell_dosage_truth.parquet`, where `1` means `gene_id`
belongs to at least one masked `cluster_id` (checking both `gene_id` and
`partner_gene_id` from the original unmasked `complex_prior.parquet`).

Strictly idempotent: checks `is_complex_masked in truth.columns` before masking
so re-running never double-masks any species.
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

TASK_DIR = PROJECT_ROOT / "tasks" / "plant-wgd-event-dating-v4"
PROV_PATH = TASK_DIR / "provenance_manifest.json"
BACKUP_DIR = Path("/Volumes/PortableSSD/plant-ohnolog-data/cache/s3_v9_unmasked_backup")

TRAIN_SCRNA = ("arabidopsis_thaliana", "oryza_sativa")
DEV_SCRNA = (
    "zea_mays",
    "glycine_max",
    "solanum_lycopersicum",
    "populus_trichocarpa",
)
MASK_SEED = 202612
MASK_FRAC = 0.50
DOSAGE_ZONES = ("LOCKED", "PARTIAL", "RELAXED")


def _file_sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _macro_f1(y_true: list[str], y_pred: list[str], classes: tuple[str, ...]) -> tuple[float, dict[str, float]]:
    per_cls: dict[str, float] = {}
    for c in classes:
        tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == c and yp == c)
        fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt != c and yp == c)
        fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == c and yp != c)
        per_cls[c] = round(float((2 * tp) / max(2 * tp + fp + fn, 1)), 4)
    return round(float(np.mean(list(per_cls.values()))), 4), per_cls


def _eval_unannotated_subset(truth_df: pd.DataFrame) -> pd.DataFrame:
    """Same deterministic subset selection used by grader_wgd_dating_v2._score_cell_dosage_3class."""
    work = truth_df.sort_values(["gene_id", "metacell_id"]).reset_index(drop=True)
    is_masked = work["is_complex_masked"].to_numpy(dtype=int) == 1
    masked_df = work[is_masked]
    non_cplx_df = work[(work["in_complex"].to_numpy(dtype=int) == 0) & (~is_masked)]
    target_nc = len(masked_df)
    if len(non_cplx_df) > target_nc and target_nc > 0:
        srng = np.random.default_rng(MASK_SEED)
        parts = []
        tot_nc = len(non_cplx_df)
        z_counts = non_cplx_df["dosage_zone"].astype(str).value_counts().to_dict()
        present_z = [z for z in DOSAGE_ZONES if z_counts.get(z, 0) > 0]
        allocated = 0
        for i, z in enumerate(present_z):
            zdf = non_cplx_df[non_cplx_df["dosage_zone"].astype(str) == z]
            if i == len(present_z) - 1:
                k = max(1, target_nc - allocated)
            else:
                k = max(1, int(round(target_nc * len(zdf) / tot_nc)))
            k = min(k, len(zdf))
            allocated += k
            idx = np.sort(srng.choice(len(zdf), size=k, replace=False))
            parts.append(zdf.iloc[idx])
        return pd.concat([masked_df] + parts, ignore_index=True)
    return pd.concat([masked_df, non_cplx_df], ignore_index=True)


def _naive_formula_scores(eval_df: pd.DataFrame, visible_genes: set[str]) -> dict[str, Any]:
    y_true = eval_df["dosage_zone"].astype(str).tolist()
    in_vis = eval_df["gene_id"].astype(str).isin(visible_genes).to_numpy()
    sis_act = eval_df["sister_coexpr_active"].to_numpy(dtype=int) == 1

    # Pure complex_prior threshold (cplx -> LOCKED, else RELAXED)
    pred_pure = np.where(in_vis, "LOCKED", "RELAXED").tolist()
    f1_pure, per_pure = _macro_f1(y_true, pred_pure, DOSAGE_ZONES)

    # Pure complex_prior + sister_coexpr (cplx -> LOCKED, else sister -> PARTIAL, else RELAXED)
    pred_cplx_sis = np.where(in_vis, "LOCKED", np.where(sis_act, "PARTIAL", "RELAXED")).tolist()
    f1_sis, per_sis = _macro_f1(y_true, pred_cplx_sis, DOSAGE_ZONES)

    return {
        "pure_cplx_macro_f1": f1_pure,
        "pure_cplx_per_class_f1": per_pure,
        "cplx_plus_sister_macro_f1": f1_sis,
        "cplx_plus_sister_per_class_f1": per_sis,
    }


def main() -> None:
    if not PROV_PATH.exists():
        raise FileNotFoundError(f"Missing provenance manifest: {PROV_PATH}")
    prov = json.loads(PROV_PATH.read_text(encoding="utf-8"))

    # Verify train_public SHA256 snapshot (never modify train_public)
    train_hashes_before: dict[str, str] = {}
    for sp in TRAIN_SCRNA:
        cp_p = TASK_DIR / "environment/data/train_public" / sp / "complex_prior.parquet"
        lbl_p = TASK_DIR / "environment/data/train_public" / sp / "cell_dosage_train_labels.parquet"
        train_hashes_before[f"{sp}/complex_prior.parquet"] = _file_sha256(cp_p)
        train_hashes_before[f"{sp}/cell_dosage_train_labels.parquet"] = _file_sha256(lbl_p)

    existing_s3v9 = prov.get("s3_v9_unannotated_complex_hardening")
    species_report: dict[str, Any] = dict(existing_s3v9.get("species", {})) if isinstance(existing_s3v9, dict) else {}
    backup_available = BACKUP_DIR.parent.exists()
    if backup_available:
        BACKUP_DIR.mkdir(parents=True, exist_ok=True)

    any_modified = False
    for sp in DEV_SCRNA:
        cplx_p = TASK_DIR / "tests/dev_blind" / sp / "complex_prior.parquet"
        truth_p = TASK_DIR / "tests/dev_hidden_truth" / sp / "cell_dosage_truth.parquet"
        truth_df = pd.read_parquet(truth_p)

        if "is_complex_masked" in truth_df.columns:
            cp_cur = pd.read_parquet(cplx_p)
            n_masked_rows = int((truth_df["is_complex_masked"].to_numpy(dtype=int) == 1).sum())
            print(
                f"[skip/idempotent] {sp:22s}: is_complex_masked already present "
                f"(kept_clusters={cp_cur['cluster_id'].nunique()}, kept_edges={len(cp_cur)}, masked_rows={n_masked_rows})",
                flush=True,
            )
            continue

        any_modified = True
        cp_orig = pd.read_parquet(cplx_p)
        orig_sha = _file_sha256(cplx_p)

        # Save backup outside tasks/ when PortableSSD cache is mounted
        backup_path_str = None
        if backup_available:
            bk_p = BACKUP_DIR / f"{sp}_complex_prior_unmasked.parquet"
            if not bk_p.exists():
                cp_orig.to_parquet(bk_p, index=False)
            backup_path_str = str(bk_p)

        orig_clusters = np.array(sorted(cp_orig["cluster_id"].unique()))
        n_cl = len(orig_clusters)
        n_mask = int(n_cl * MASK_FRAC)
        rng = np.random.default_rng(MASK_SEED)
        masked_cl_arr = np.sort(rng.choice(orig_clusters, size=n_mask, replace=False))
        masked_cl_set = {int(c) for c in masked_cl_arr.tolist()}

        cp_masked = cp_orig[cp_orig["cluster_id"].isin(masked_cl_set)].copy()
        cp_kept = cp_orig[~cp_orig["cluster_id"].isin(masked_cl_set)].reset_index(drop=True)

        # Check BOTH gene_id and partner_gene_id from the original unmasked complex_prior.parquet
        masked_genes = set(cp_masked["gene_id"].astype(str)) | set(cp_masked["partner_gene_id"].astype(str))
        kept_genes = set(cp_kept["gene_id"].astype(str)) | set(cp_kept["partner_gene_id"].astype(str))
        orig_genes = set(cp_orig["gene_id"].astype(str)) | set(cp_orig["partner_gene_id"].astype(str))
        overlap_genes = masked_genes & kept_genes

        truth_new = truth_df.copy()
        truth_new["is_complex_masked"] = truth_new["gene_id"].astype(str).isin(masked_genes).astype(np.int8)

        # Validate hard invariants before writing
        kept_clusters = set(int(c) for c in cp_kept["cluster_id"].unique())
        assert kept_clusters.isdisjoint(masked_cl_set), f"{sp}: masked cluster leaked into kept"
        assert len(cp_kept) >= 200, f"{sp}: kept complex_prior too small: {len(cp_kept)}"
        assert len(kept_clusters) == n_cl - n_mask, f"{sp}: unexpected kept cluster count"

        total_zone_counts = truth_new["dosage_zone"].astype(str).value_counts().to_dict()
        for z in DOSAGE_ZONES:
            assert total_zone_counts.get(z, 0) >= 10, f"{sp}: missing class {z} in truth: {total_zone_counts}"

        masked_sub = truth_new[truth_new["is_complex_masked"] == 1]
        masked_zone_counts = {z: int((masked_sub["dosage_zone"].astype(str) == z).sum()) for z in DOSAGE_ZONES}
        assert masked_zone_counts["LOCKED"] >= 500, f"{sp}: too few masked LOCKED rows: {masked_zone_counts}"
        assert masked_zone_counts["PARTIAL"] >= 50, f"{sp}: too few masked PARTIAL rows: {masked_zone_counts}"

        # Evaluate naive-formula scores before vs after masking on the exact unannotated_complex subset
        eval_sub = _eval_unannotated_subset(truth_new)
        naive_before = _naive_formula_scores(eval_sub, orig_genes)
        naive_after = _naive_formula_scores(eval_sub, kept_genes)

        # Persist masked dev_blind complex_prior.parquet and updated truth parquet
        cp_kept.to_parquet(cplx_p, index=False)
        truth_new.to_parquet(truth_p, index=False)
        masked_sha = _file_sha256(cplx_p)

        sp_meta = {
            "seed": MASK_SEED,
            "mask_fraction_target": MASK_FRAC,
            "orig_clusters": int(n_cl),
            "masked_clusters": int(len(masked_cl_set)),
            "kept_clusters": int(len(kept_clusters)),
            "masked_cluster_frac": round(len(masked_cl_set) / max(n_cl, 1), 4),
            "orig_edges": int(len(cp_orig)),
            "masked_edges": int(len(cp_masked)),
            "kept_edges": int(len(cp_kept)),
            "orig_genes": int(len(orig_genes)),
            "masked_genes": int(len(masked_genes)),
            "kept_genes": int(len(kept_genes)),
            "overlap_genes_masked_and_kept": int(len(overlap_genes)),
            "truth_total_rows": int(len(truth_new)),
            "truth_masked_rows": int(len(masked_sub)),
            "truth_masked_class_counts": masked_zone_counts,
            "truth_unmasked_class_counts": {
                z: int(((truth_new["is_complex_masked"] == 0) & (truth_new["dosage_zone"].astype(str) == z)).sum())
                for z in DOSAGE_ZONES
            },
            "eval_subset_rows": int(len(eval_sub)),
            "eval_subset_class_counts": {z: int((eval_sub["dosage_zone"].astype(str) == z).sum()) for z in DOSAGE_ZONES},
            "naive_before_mask": naive_before,
            "naive_after_mask": naive_after,
            "orig_complex_prior_sha256": orig_sha,
            "masked_complex_prior_sha256": masked_sha,
            "backup_path": backup_path_str,
        }
        species_report[sp] = sp_meta
        if sp in prov.get("species", {}):
            prov["species"][sp]["s3_v9_masked_clusters"] = int(len(masked_cl_set))
            prov["species"][sp]["s3_v9_kept_clusters"] = int(len(kept_clusters))
            prov["species"][sp]["s3_v9_masked_truth_rows"] = int(len(masked_sub))

        print(
            f"[masked] {sp:22s}: clusters {len(masked_cl_set)}/{n_cl} masked ({100*len(masked_cl_set)/n_cl:.1f}%), "
            f"edges {len(cp_orig)}->{len(cp_kept)}, masked_rows={len(masked_sub)} {masked_zone_counts}, "
            f"naive(cplx+sis) {naive_before['cplx_plus_sister_macro_f1']:.4f}->{naive_after['cplx_plus_sister_macro_f1']:.4f} | "
            f"naive(pure) {naive_before['pure_cplx_macro_f1']:.4f}->{naive_after['pure_cplx_macro_f1']:.4f}",
            flush=True,
        )

    # Confirm train_public completely untouched
    for sp in TRAIN_SCRNA:
        cp_p = TASK_DIR / "environment/data/train_public" / sp / "complex_prior.parquet"
        lbl_p = TASK_DIR / "environment/data/train_public" / sp / "cell_dosage_train_labels.parquet"
        assert _file_sha256(cp_p) == train_hashes_before[f"{sp}/complex_prior.parquet"], f"train_public modified: {sp}"
        assert _file_sha256(lbl_p) == train_hashes_before[f"{sp}/cell_dosage_train_labels.parquet"], f"train_public modified: {sp}"

    if any_modified or "s3_v9_unannotated_complex_hardening" not in prov:
        prov["s3_v9_unannotated_complex_hardening"] = {
            "description": (
                "Deterministically masks 50% of unique cluster_id protein complexes in "
                "dev_blind scRNA complex_prior.parquet files (per-species seed=202612) "
                "and adds int8 is_complex_masked column to dev_hidden_truth cell_dosage_truth.parquet. "
                "train_public is strictly unmasked."
            ),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "seed": MASK_SEED,
            "mask_fraction_target": MASK_FRAC,
            "train_public_unmasked": True,
            "train_public_sha256": train_hashes_before,
            "cell_3class_score_formula": (
                "clip(0.45 * max(0, (macro_f1 - 0.33) / 0.45) "
                "+ 0.35 * max(0, (unannotated_complex_macro_f1 - 0.33) / 0.45) "
                "+ 0.20 * max(0, (wb_auroc - 0.50) / 0.40), 0, 1)"
            ),
            "species": species_report,
        }
        PROV_PATH.write_text(json.dumps(prov, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n[manifest] Updated {PROV_PATH}", flush=True)
    else:
        print("\n[idempotent] All 4 dev scRNA species already hardened; no files modified.", flush=True)


if __name__ == "__main__":
    main()
