#!/usr/bin/env python3
"""Validator for Aim 4 End-to-End Agronomic Dosage-to-CRISPR & Wheat Sentinel Panel.

Evaluates any Aim 4 solver adhering to the CLI contract:
  python solve.py --train-dir <train> --test-dir <blind> --output-dir <out>

Scores:
  1. Gazing Dark-CRE / Deep-CNS / Cross-Omics / Exapted TE-CRE discovery on canonical agronomic WGD loci
  2. Real scRNA Sister Dosage Divergence (LOCKED vs RELAXED AUROC, top-25% safe precision,
     sister-asymmetry Spearman, zone-divergence AUROC, and per-crop breakdown)
  3. Canonical WGD CRISPR Wet-Lab Triage (All 291, Canonical WGD subset, S3 Dev, S3 Private unseen,
     and 5th-species Bread Wheat TaPpd-D1!)
  4. Independent Anti-Shortcut Hard Gates:
       - Gate A: Gazing 50-bp FASTA block shuffle
       - Gate B: CRISPR same-seed flank shuffle (100.00% identical outside central edit span!)
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from verifier.grader_aim4_s3 import (
    _make_crispr_flank_shuffled_dir,
    _make_gazing_shuffled_dir,
    _overlaps,
    _safe_auc,
    _safe_spearman,
)

DEFAULT_TASK_DIR = PROJECT_ROOT / "tasks" / "agronomic-wgd-sentinel-panel" / "aim4"


def _run_solver(script_path: Path, train_dir: Path, test_dir: Path, out_dir: Path, timeout_sec: int = 420) -> tuple[bool, str, float]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(script_path),
        "--train-dir",
        str(train_dir),
        "--test-dir",
        str(test_dir),
        "--output-dir",
        str(out_dir),
    ]
    t0 = time.time()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec)
        dt = time.time() - t0
        if proc.returncode != 0:
            return False, (proc.stderr or proc.stdout)[-1500:], dt
        return True, "", dt
    except subprocess.TimeoutExpired:
        return False, f"Timed out after {timeout_sec}s", time.time() - t0


def _score_gazing_and_dosage(
    hyp_df: pd.DataFrame,
    gaze_truth: pd.DataFrame,
    gene_truth: pd.DataFrame,
    pair_truth: pd.DataFrame,
    exons_df: pd.DataFrame,
) -> dict[str, Any]:
    exons_by: dict[str, list[tuple[int, int]]] = {}
    for loc, s, e in zip(exons_df["locus_id"], exons_df["rel_start_bp"], exons_df["rel_end_bp"]):
        exons_by.setdefault(str(loc), []).append((int(s), int(e)))

    truth_by: dict[str, list[dict[str, Any]]] = {}
    if len(gaze_truth) > 0:
        for tr in gaze_truth.to_dict("records"):
            truth_by.setdefault(str(tr["locus_id"]), []).append(tr)

    valid_rows = []
    if len(hyp_df) > 0 and {"locus_id", "rel_start_bp", "rel_end_bp", "hypothesis_score"}.issubset(hyp_df.columns):
        for loc, grp in hyp_df.groupby("locus_id"):
            ex_list = exons_by.get(str(loc), [])
            for r in grp.sort_values("hypothesis_score", ascending=False).head(6).to_dict("records"):
                s, e = int(r["rel_start_bp"]), int(r["rel_end_bp"])
                if (e - s) < 50 or (e - s) > 2500 or s < 0 or e > 30000:
                    continue
                if any(_overlaps(s, e, es, ee) for es, ee in ex_list):
                    continue
                valid_rows.append(r)

    # Restrict gazing precision/recall strictly to loci that have real assays
    assayed_loci = set(truth_by.keys())
    omics_mask = (
        (gaze_truth["has_starr_enhancer"] == 1)
        | (gaze_truth["has_3d_loop"] == 1)
        | (gaze_truth["is_open_in_multi_atac"] == 1)
    ) if len(gaze_truth) else pd.Series([], dtype=bool)
    omics_loci = set(gaze_truth.loc[omics_mask, "locus_id"].astype(str).unique()) if len(gaze_truth) else set()

    total_dark = int((gaze_truth["is_dark_cre"] == 1).sum()) if len(gaze_truth) else 0
    total_omics = int(omics_mask.sum()) if len(gaze_truth) else 0
    total_ex = int((gaze_truth["is_exapted_te_cre"] == 1).sum()) if len(gaze_truth) else 0

    n_pred_assayed = n_pred_omics = dark_hits = cns_hits = omics_hits = 0
    matched_dark: set[tuple[str, int, int]] = set()
    matched_omics: set[tuple[str, int, int]] = set()
    matched_ex: set[tuple[str, int, int]] = set()
    for r in valid_rows:
        loc = str(r["locus_id"])
        if loc not in assayed_loci:
            continue
        n_pred_assayed += 1
        s, e = int(r["rel_start_bp"]), int(r["rel_end_bp"])
        in_om = loc in omics_loci
        if in_om:
            n_pred_omics += 1
        hd = hc = ho = False
        for t in truth_by.get(loc, []):
            ts, te = int(t["rel_start_bp"]), int(t["rel_end_bp"])
            if _overlaps(s, e, ts, te):
                if int(t["is_dark_cre"]) == 1:
                    hd = True
                    matched_dark.add((loc, ts, te))
                if int(t["max_cns_species"]) >= 5:
                    hc = True
                if int(t["has_starr_enhancer"]) == 1 or int(t["has_3d_loop"]) == 1 or int(t["is_open_in_multi_atac"]) == 1:
                    ho = True
                    matched_omics.add((loc, ts, te))
                if int(t.get("is_exapted_te_cre", 0)) == 1:
                    matched_ex.add((loc, ts, te))
        dark_hits += int(hd)
        cns_hits += int(hc)
        omics_hits += int(ho and in_om)

    dark_prec = dark_hits / max(1, n_pred_assayed)
    dark_rec = len(matched_dark) / max(1, total_dark) if total_dark > 0 else 0.0
    dark_f1 = (2 * dark_prec * dark_rec) / max(1e-9, dark_prec + dark_rec)
    cns_prec = cns_hits / max(1, n_pred_assayed)
    om_prec = omics_hits / max(1, n_pred_omics)
    om_rec = len(matched_omics) / max(1, total_omics) if total_omics > 0 else 0.0
    om_f1 = (2 * om_prec * om_rec) / max(1e-9, om_prec + om_rec)
    ex_rec = len(matched_ex) / max(1, total_ex) if total_ex > 0 else 0.0

    # Real scRNA Dosage Divergence scoring (LOCKED vs RELAXED + sister asymmetry)
    if len(hyp_df) > 0 and "pred_relaxed_prob" in hyp_df.columns:
        lp = hyp_df.groupby("locus_id")["pred_relaxed_prob"].mean().reset_index()
    else:
        lp = pd.DataFrame(columns=["locus_id", "pred_relaxed_prob"])
    gm = gene_truth.merge(lp, on="locus_id", how="left")
    gm["pred_relaxed_prob"] = gm["pred_relaxed_prob"].fillna(0.5).astype(float)

    y_rel = (gm["is_locked_zone"].to_numpy(dtype=int) == 0).astype(int)
    s_rel = gm["pred_relaxed_prob"].to_numpy(dtype=float)
    rel_auc = _safe_auc(y_rel, s_rel)
    br_rho = _safe_spearman(1.0 - gm["rna_breadth"].to_numpy(dtype=float), s_rel)
    ef_rho = _safe_spearman(1.0 - gm["expr_frac"].to_numpy(dtype=float), s_rel)
    top_n = max(6, int(0.25 * len(gm)))
    top25_safe = float(y_rel[np.argsort(-s_rel)[:top_n]].mean())

    per_crop: dict[str, dict[str, Any]] = {}
    for sp, grp in gm.groupby("species_hidden"):
        ys = (grp["is_locked_zone"].to_numpy(dtype=int) == 0).astype(int)
        ss = grp["pred_relaxed_prob"].to_numpy(dtype=float)
        per_crop[str(sp)] = {
            "n_genes": int(len(grp)),
            "n_locked": int((ys == 0).sum()),
            "n_relaxed": int((ys == 1).sum()),
            "relaxed_auroc": round(_safe_auc(ys, ss), 4),
            "breadth_inv_spearman": round(_safe_spearman(1.0 - grp["rna_breadth"].to_numpy(dtype=float), ss), 4),
        }

    # Sister-pair asymmetry scoring
    pred_map = dict(zip(gm["locus_id"].astype(str), gm["pred_relaxed_prob"].astype(float)))
    pred_diffs = np.array([abs(pred_map.get(str(a), 0.5) - pred_map.get(str(b), 0.5)) for a, b in zip(pair_truth["locus_id_a"], pair_truth["locus_id_b"])])
    true_asym_br = pair_truth["asym_breadth"].to_numpy(dtype=float)
    true_asym_tau = pair_truth["asym_tau"].to_numpy(dtype=float)
    y_div = pair_truth["zone_divergence"].to_numpy(dtype=int)

    sister_asym_br_rho = _safe_spearman(pred_diffs, true_asym_br)
    sister_asym_tau_rho = _safe_spearman(pred_diffs, true_asym_tau)
    zone_div_auc = _safe_auc(y_div, pred_diffs)

    # Composite gazing score (for Gate A check)
    gazing_score = 0.5 * dark_f1 + 0.5 * om_f1
    hyp_score_median = float(hyp_df["hypothesis_score"].median()) if (len(hyp_df) > 0 and "hypothesis_score" in hyp_df.columns) else 0.0

    return {
        "gazing": {
            "n_valid_preds_total": len(valid_rows),
            "n_valid_preds_assayed": n_pred_assayed,
            "n_assayed_loci": len(assayed_loci),
            "total_dark_cre": total_dark,
            "dark_cre_prec": round(dark_prec, 4),
            "dark_cre_rec": round(dark_rec, 4),
            "dark_cre_f1": round(dark_f1, 4),
            "cns_precision": round(cns_prec, 4),
            "total_omics": total_omics,
            "omics_prec": round(om_prec, 4),
            "omics_rec": round(om_rec, 4),
            "omics_f1": round(om_f1, 4),
            "total_exapted_te": total_ex,
            "exapted_te_rec": round(ex_rec, 4),
            "gazing_combined_f1": round(gazing_score, 4),
            "hyp_score_median": round(hyp_score_median, 4),
        },
        "dosage_divergence": {
            "n_genes": int(len(gm)),
            "n_pairs": int(len(pair_truth)),
            "n_locked": int((y_rel == 0).sum()),
            "n_relaxed": int((y_rel == 1).sum()),
            "relaxed_auroc": round(rel_auc, 4),
            "top25_safe_precision": round(top25_safe, 4),
            "base_relaxed_rate": round(float(y_rel.mean()), 4),
            "inv_breadth_spearman": round(br_rho, 4),
            "inv_expr_frac_spearman": round(ef_rho, 4),
            "sister_asym_breadth_spearman": round(sister_asym_br_rho, 4),
            "sister_asym_tau_spearman": round(sister_asym_tau_rho, 4),
            "zone_divergence_auroc": round(zone_div_auc, 4),
            "per_crop": per_crop,
        },
    }


def _score_crispr_subset(cm: pd.DataFrame) -> dict[str, Any]:
    if len(cm) == 0:
        return {"n_alleles": 0}
    yf = cm["is_functional"].to_numpy(dtype=int)
    yp = cm["priority_score"].to_numpy(dtype=float)
    ya = cm["abs_effect"].to_numpy(dtype=float)
    global_auc = _safe_auc(yf, yp)
    global_rho = _safe_spearman(ya, yp)

    locus_aucs: list[float] = []
    locus_rhos: list[float] = []
    small_loci: set[str] = set()
    for loc, grp in cm.groupby("locus_hidden"):
        gy = grp["is_functional"].to_numpy(dtype=int)
        gp = grp["priority_score"].to_numpy(dtype=float)
        ga = grp["abs_effect"].to_numpy(dtype=float)
        if len(grp) >= 4 and len(np.unique(gy)) >= 2:
            locus_aucs.append(_safe_auc(gy, gp))
        else:
            small_loci.add(str(loc))
        if len(grp) >= 4 and float(np.std(ga)) > 1e-12:
            locus_rhos.append(_safe_spearman(ga, gp))

    ws_small_aucs: list[float] = []
    for sp, sp_grp in cm.groupby("species_hidden"):
        sm = sp_grp[sp_grp["locus_hidden"].astype(str).isin(small_loci)]
        if len(sm) >= 2 and len(np.unique(sm["is_functional"])) >= 2:
            ws_small_aucs.append(_safe_auc(sm["is_functional"].to_numpy(dtype=int), sm["priority_score"].to_numpy(dtype=float)))

    top_k = max(5, int(0.20 * len(cm)))
    top20_prec = float(yf[np.argsort(-yp)[:top_k]].mean())
    zone_acc = float((cm["pred_zone"].astype(str) == cm["dosage_zone"].astype(str)).mean())
    return {
        "n_alleles": int(len(cm)),
        "n_loci": int(cm["locus_hidden"].nunique()),
        "n_species": int(cm["species_hidden"].nunique()),
        "global_auroc": round(global_auc, 4),
        "global_spearman": round(global_rho, 4),
        "macro_locus_auroc": round(float(np.mean(locus_aucs)), 4) if locus_aucs else None,
        "macro_locus_spearman": round(float(np.mean(locus_rhos)), 4) if locus_rhos else None,
        "ws_small_sample_auroc": round(float(np.mean(ws_small_aucs)), 4) if ws_small_aucs else None,
        "top20_precision": round(top20_prec, 4),
        "zone_accuracy": round(zone_acc, 4),
        "mean_priority": round(float(yp.mean()), 4),
    }


def _score_crispr(tri_df: pd.DataFrame, crispr_truth: pd.DataFrame) -> tuple[dict[str, Any], pd.DataFrame]:
    cm = crispr_truth.merge(tri_df, on="candidate_id", how="left")
    cm["priority_score"] = cm["priority_score"].fillna(0.0).astype(float)
    cm["pred_zone"] = cm["pred_zone"].fillna("Buffered").astype(str)
    cm["pct_rank_all"] = cm["priority_score"].rank(pct=True)

    wh = cm[cm["species_hidden"] == "triticum_aestivum"]
    wheat_stats = {
        "n_alleles": int(len(wh)),
        "mean_priority": round(float(wh["priority_score"].mean()), 4) if len(wh) else None,
        "mean_pct_rank_in_291": round(float(wh["pct_rank_all"].mean()), 4) if len(wh) else None,
        "zone_tunable_frac": round(float((wh["pred_zone"] == "Tunable").mean()), 4) if len(wh) else None,
        "abs_effect_spearman": round(_safe_spearman(wh["abs_effect"].to_numpy(dtype=float), wh["priority_score"].to_numpy(dtype=float)), 4) if len(wh) >= 3 else None,
        "top_allele": wh.sort_values("priority_score", ascending=False).iloc[0]["allele_name_hidden"] if len(wh) else None,
    }
    res = {
        "all_291": _score_crispr_subset(cm),
        "canonical_wgd_families": _score_crispr_subset(cm[cm["is_canonical_wgd_family"] == 1]),
        "s3_dev": _score_crispr_subset(cm[cm["s3_split_hidden"] == "dev"]),
        "s3_private_unseen": _score_crispr_subset(cm[cm["s3_split_hidden"] == "private"]),
        "wheat_5th_species_TaPpd_D1": wheat_stats,
    }
    return res, cm


def evaluate_solver(
    solver_path: Path,
    task_dir: Path = DEFAULT_TASK_DIR,
    train_dir: Path | None = None,
    run_gates: bool = True,
    timeout_sec: int = 420,
) -> dict[str, Any]:
    blind_dir = task_dir / "blind"
    hidden_dir = task_dir / "hidden_truth"
    if train_dir is None:
        train_dir = task_dir / "train_leakfree"

    gene_truth = pd.read_parquet(hidden_dir / "sentinel_dosage_gene_truth.parquet")
    pair_truth = pd.read_parquet(hidden_dir / "sentinel_dosage_pair_truth.parquet")
    gaze_truth = pd.read_parquet(hidden_dir / "sentinel_gazing_truth.parquet")
    crispr_truth = pd.read_parquet(hidden_dir / "crispr_truth.parquet")
    exons_df = pd.read_parquet(blind_dir / "gazing_exons.parquet")

    with tempfile.TemporaryDirectory(prefix="aim4_agro_val_") as tmp:
        tmp_p = Path(tmp)
        out_clean = tmp_p / "out_clean"
        ok, err, dt_clean = _run_solver(solver_path, train_dir, blind_dir, out_clean, timeout_sec)
        if not ok:
            return {"status": "ERROR", "solver": str(solver_path), "error": err, "runtime_sec": round(dt_clean, 2)}

        hyp_clean = pd.read_parquet(out_clean / "hypotheses.parquet")
        tri_clean = pd.read_parquet(out_clean / "wetlab_triage.parquet")
        gd_clean = _score_gazing_and_dosage(hyp_clean, gaze_truth, gene_truth, pair_truth, exons_df)
        cr_clean, cm_clean = _score_crispr(tri_clean, crispr_truth)

        report: dict[str, Any] = {
            "status": "OK",
            "solver": str(solver_path),
            "train_dir": str(train_dir),
            "runtime_clean_sec": round(dt_clean, 2),
            "gazing": gd_clean["gazing"],
            "dosage_divergence": gd_clean["dosage_divergence"],
            "crispr": cr_clean,
        }

        if run_gates:
            # Gate A: Gazing 50-bp FASTA block shuffle
            gsh_dir = tmp_p / "gazing_shuf"
            _make_gazing_shuffled_dir(blind_dir, gsh_dir)
            out_ga = tmp_p / "out_ga"
            ok_a, err_a, dt_a = _run_solver(solver_path, train_dir, gsh_dir, out_ga, timeout_sec)
            if ok_a:
                hyp_a = pd.read_parquet(out_ga / "hypotheses.parquet")
                gd_a = _score_gazing_and_dosage(hyp_a, gaze_truth, gene_truth, pair_truth, exons_df)
                f1_drop = gd_clean["gazing"]["gazing_combined_f1"] - gd_a["gazing"]["gazing_combined_f1"]
                score_drop = gd_clean["gazing"]["hyp_score_median"] - gd_a["gazing"]["hyp_score_median"]
                gate_a_pass = (f1_drop >= 0.15) or (score_drop >= 0.20)
                report["gate_a_gazing_shuffle"] = {
                    "passed": bool(gate_a_pass),
                    "runtime_sec": round(dt_a, 2),
                    "clean_combined_f1": gd_clean["gazing"]["gazing_combined_f1"],
                    "shuf_combined_f1": gd_a["gazing"]["gazing_combined_f1"],
                    "f1_drop": round(f1_drop, 4),
                    "clean_hyp_score_median": gd_clean["gazing"]["hyp_score_median"],
                    "shuf_hyp_score_median": gd_a["gazing"]["hyp_score_median"],
                    "score_drop": round(score_drop, 4),
                }
            else:
                report["gate_a_gazing_shuffle"] = {"passed": False, "error": err_a}

            # Gate B: CRISPR same-seed flank shuffle
            csh_dir = tmp_p / "crispr_shuf"
            _make_crispr_flank_shuffled_dir(blind_dir, csh_dir)
            out_gb = tmp_p / "out_gb"
            ok_b, err_b, dt_b = _run_solver(solver_path, train_dir, csh_dir, out_gb, timeout_sec)
            if ok_b:
                tri_b = pd.read_parquet(out_gb / "wetlab_triage.parquet")
                cr_b, cm_b = _score_crispr(tri_b, crispr_truth)
                rank_corr = _safe_spearman(
                    cm_clean["priority_score"].to_numpy(dtype=float),
                    cm_b["priority_score"].to_numpy(dtype=float),
                )
                auc_drop = cr_clean["all_291"]["global_auroc"] - cr_b["all_291"]["global_auroc"]
                gate_b_pass = (auc_drop >= 0.15) or ((1.0 - rank_corr) >= 0.20)
                report["gate_b_crispr_flank_shuffle"] = {
                    "passed": bool(gate_b_pass),
                    "runtime_sec": round(dt_b, 2),
                    "clean_global_auroc": cr_clean["all_291"]["global_auroc"],
                    "shuf_global_auroc": cr_b["all_291"]["global_auroc"],
                    "auc_drop": round(auc_drop, 4),
                    "spearman_clean_vs_shuf": round(rank_corr, 4),
                    "rank_shift_1_minus_rho": round(1.0 - rank_corr, 4),
                }
            else:
                report["gate_b_crispr_flank_shuffle"] = {"passed": False, "error": err_b}

    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--solver", type=Path, required=True)
    parser.add_argument("--task-dir", type=Path, default=DEFAULT_TASK_DIR)
    parser.add_argument("--train-dir", type=Path, default=None)
    parser.add_argument("--no-gates", action="store_true")
    parser.add_argument("--timeout", type=int, default=420)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    res = evaluate_solver(
        solver_path=args.solver,
        task_dir=args.task_dir,
        train_dir=args.train_dir,
        run_gates=not args.no_gates,
        timeout_sec=args.timeout,
    )
    txt = json.dumps(res, indent=2)
    print(txt)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(txt, encoding="utf-8")


if __name__ == "__main__":
    main()
