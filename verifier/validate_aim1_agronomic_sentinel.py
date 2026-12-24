#!/usr/bin/env python3
"""Validator for the Aim 1 Agronomic WGD Sentinel Panel (4 crops).

Evaluates a solver script (`solve.py`) OR pre-saved prediction directories across:
  - Zea mays (Zm-B73-REFERENCE-NAM-5.0, R63)
  - Glycine max (Glycine_max_v2.1, R63)
  - Brassica rapa (Brapa_1.0, R63)
  - Triticum aestivum (IWGSC 6x AABBDD allopolyploid, R63)

Metrics per crop:
  1. Agronomic Ohnolog/Homeolog Pair Recall (hits / total), Precision, F1, Family Recall
  2. WGD/WGT Event & Age Accuracy (incl. Wheat A/B/D subgenome divergence signal!)
  3. Dosage-Balance Score (canonical agronomic WGD genes vs genome-wide background)
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SENTINEL_DIR = PROJECT_ROOT / "tasks" / "agronomic-wgd-sentinel-panel" / "aim1"
V4_TRAIN_DIR = PROJECT_ROOT / "tasks" / "plant-wgd-event-dating-v4" / "environment" / "data" / "train_public"

ALL_CROPS = ("zea_mays", "glycine_max", "brassica_rapa", "triticum_aestivum")


def _auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    # Fast rank-based AUROC (handles 105k wheat genes effortlessly)
    order = np.argsort(y_score, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    sorted_s = y_score[order]
    n = len(sorted_s)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_s[j] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    n_pos = float(len(pos))
    n_neg = float(len(neg))
    sum_pos = float(ranks[y_true == 1].sum())
    return float((sum_pos - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg))


def _event_match_score(pred_ev: dict[str, Any], truth_ev: dict[str, Any]) -> tuple[bool, float, bool]:
    """Return (matched, age_score_0_1, placement_correct)."""
    est = float(pred_ev.get("estimated_mya", -1.0))
    lo, ctr, hi = float(truth_ev["mya_min"]), float(truth_ev["mya_center"]), float(truth_ev["mya_max"])
    placement_ok = str(pred_ev.get("placement", "")).upper() == str(truth_ev["placement"]).upper()
    if est < 0:
        return False, 0.0, False
    if lo <= est <= hi:
        # Inside literature range -> high score (0.8..1.0 depending on proximity to center)
        half = max(ctr - lo, hi - ctr, 1.0)
        frac = max(0.0, 1.0 - abs(est - ctr) / half)
        return True, round(0.8 + 0.2 * frac, 4), placement_ok
    # Outside range: smooth exponential decay with 30% relative tolerance
    dist = min(abs(est - lo), abs(est - hi))
    scale = max(ctr * 0.40, 8.0)
    sc = float(np.exp(-dist / scale))
    matched = dist <= max(ctr * 0.60, 18.0)
    return matched, round(sc * (0.75 if matched else 0.4), 4), placement_ok


def score_predictions_dir(crop: str, pred_dir: Path, sentinel_dir: Path = SENTINEL_DIR) -> dict[str, Any]:
    truth_path = sentinel_dir / "hidden_truth" / crop / "sentinel_truth.json"
    truth = json.loads(truth_path.read_text(encoding="utf-8"))

    pg_p = pred_dir / "gene_predictions.parquet"
    pp_p = pred_dir / "wgd_pair_predictions.parquet"
    ev_p = pred_dir / "wgd_events_predictions.json"
    if not (pg_p.exists() and pp_p.exists() and ev_p.exists()):
        return {
            "crop": crop,
            "ok": False,
            "error": "missing required output files",
            "agronomic_pair_recall": 0.0,
            "agronomic_family_recall": 0.0,
            "event_accuracy": 0.0,
            "dosage_auroc_vs_bg": 0.5,
        }

    pred_genes = pd.read_parquet(pg_p)
    pred_pairs = pd.read_parquet(pp_p)
    pred_ev_doc = json.loads(ev_p.read_text(encoding="utf-8"))

    # Predicted undirected pair set -> pred_ks / event_id / block_id
    pred_pair_map: dict[tuple[str, str], dict[str, Any]] = {}
    if not pred_pairs.empty:
        ga_col = pred_pairs["gene_a"].astype(str).tolist()
        gb_col = pred_pairs["gene_b"].astype(str).tolist()
        ks_col = pred_pairs["pred_ks"].astype(float).tolist() if "pred_ks" in pred_pairs.columns else [None] * len(pred_pairs)
        blk_col = pred_pairs["block_id"].astype(str).tolist() if "block_id" in pred_pairs.columns else [""] * len(pred_pairs)
        ev_col = pred_pairs["pred_event_id"].astype(str).tolist() if "pred_event_id" in pred_pairs.columns else [""] * len(pred_pairs)
        for ga, gb, ks, blk, ev in zip(ga_col, gb_col, ks_col, blk_col, ev_col):
            if ga != gb:
                pred_pair_map[(min(ga, gb), max(ga, gb))] = {
                    "pred_ks": ks,
                    "block_id": blk,
                    "pred_event_id": ev,
                }

    # Gene-level maps
    mode_map = dict(zip(pred_genes["gene_id"].astype(str), pred_genes["pred_dup_mode"].astype(str)))
    dosage_map = dict(zip(pred_genes["gene_id"].astype(str), pred_genes["dosage_retention_score"].astype(float)))

    # 1. Per-family & overall agronomic pair recall
    total_pairs = 0
    hit_pairs = 0
    total_syn_pairs = 0
    hit_syn_pairs = 0
    hit_families = 0
    all_sentinel_anon_ids: set[str] = set()
    wgd_mode_hits = 0
    family_results: list[dict[str, Any]] = []

    inter_sg_total = 0
    inter_sg_hit = 0
    subgenome_lookup: dict[str, str] = {}

    for fam in truth["families"]:
        for g in fam["genes"]:
            all_sentinel_anon_ids.add(g["anon_gene_id"])
            subgenome_lookup[g["anon_gene_id"]] = g.get("subgenome", "")

        fam_total = len(fam["pairs"])
        fam_hits = 0
        pair_details = []
        for pr in fam["pairs"]:
            aa, ab = pr["gene_a_anon"], pr["gene_b_anon"]
            key = (min(aa, ab), max(aa, ab))
            hit = key in pred_pair_map
            total_pairs += 1
            if hit:
                hit_pairs += 1
                fam_hits += 1
            if pr.get("in_synteny_anchor_truth"):
                total_syn_pairs += 1
                if hit:
                    hit_syn_pairs += 1
            if crop == "triticum_aestivum":
                sga, sgb = subgenome_lookup.get(aa, ""), subgenome_lookup.get(ab, "")
                if sga != sgb and {sga, sgb}.issubset({"A", "B", "D"}):
                    inter_sg_total += 1
                    if hit:
                        inter_sg_hit += 1
            pair_details.append(
                {
                    "pair_real": f"{pr['gene_a_real']}|{pr['gene_b_real']}",
                    "hit": hit,
                    "truth_ks": pr.get("ks"),
                    "pred_ks": pred_pair_map[key]["pred_ks"] if hit else None,
                    "pred_block_id": pred_pair_map[key]["block_id"] if hit else None,
                    "in_synteny_anchor_truth": bool(pr.get("in_synteny_anchor_truth")),
                }
            )
        if fam_hits > 0:
            hit_families += 1
        family_results.append(
            {
                "family_id": fam["family_id"],
                "symbol": fam["symbol"],
                "event_tier": fam["event_tier"],
                "hits": fam_hits,
                "total": fam_total,
                "recall": round(fam_hits / max(fam_total, 1), 4),
                "pairs": pair_details,
            }
        )

    for gid in all_sentinel_anon_ids:
        if mode_map.get(gid) == "WGD_OHNOLOG":
            wgd_mode_hits += 1

    pair_recall = round(hit_pairs / max(total_pairs, 1), 4)
    syn_pair_recall = round(hit_syn_pairs / max(total_syn_pairs, 1), 4)
    fam_recall = round(hit_families / max(len(truth["families"]), 1), 4)
    gene_wgd_recall = round(wgd_mode_hits / max(len(all_sentinel_anon_ids), 1), 4)

    # Also compute exact precision/F1 relative to sentinel target subgraph
    # (predicted pairs where BOTH endpoints belong to the sentinel target genes)
    tp_sub = hit_pairs
    pred_sub = sum(1 for a, b in pred_pair_map if a in all_sentinel_anon_ids and b in all_sentinel_anon_ids)
    sub_prec = round(tp_sub / max(pred_sub, 1), 4) if pred_sub > 0 else 0.0
    sub_f1 = round((2 * sub_prec * pair_recall) / max(sub_prec + pair_recall, 1e-12), 4) if (sub_prec + pair_recall) > 0 else 0.0

    # 2. WGD/WGT Event & Age Accuracy
    sig_events = [e for e in pred_ev_doc.get("events", []) if bool(e.get("is_significant", True))]
    truth_events = truth["events"] if "events" in truth else truth["expected_events"]
    used_pred: set[int] = set()
    event_matches = []
    age_scores = []
    topo_hits = 0
    for tev in truth_events:
        best_i = -1
        best_sc = -1.0
        best_tup = (False, 0.0, False)
        for i, pev in enumerate(sig_events):
            if i in used_pred:
                continue
            m, sc, pok = _event_match_score(pev, tev)
            comb = sc + (0.2 if pok else 0.0)
            if comb > best_sc:
                best_sc = comb
                best_i = i
                best_tup = (m, sc, pok)
        m, sc, pok = best_tup
        if best_i >= 0 and m:
            used_pred.add(best_i)
            age_scores.append(sc)
            if pok:
                topo_hits += 1
            pev = sig_events[best_i]
            event_matches.append(
                {
                    "event_name": tev["event_name"],
                    "truth_range_mya": [tev["mya_min"], tev["mya_max"]],
                    "truth_center_mya": tev["mya_center"],
                    "truth_placement": tev["placement"],
                    "matched": True,
                    "pred_mya": pev.get("estimated_mya"),
                    "pred_ks_peak": pev.get("ks_peak"),
                    "pred_placement": pev.get("placement"),
                    "age_score": sc,
                    "placement_correct": pok,
                }
            )
        else:
            age_scores.append(0.0)
            event_matches.append(
                {
                    "event_name": tev["event_name"],
                    "truth_range_mya": [tev["mya_min"], tev["mya_max"]],
                    "truth_center_mya": tev["mya_center"],
                    "truth_placement": tev["placement"],
                    "matched": False,
                    "pred_mya": None,
                    "pred_ks_peak": None,
                    "pred_placement": None,
                    "age_score": 0.0,
                    "placement_correct": False,
                }
            )
    event_age_acc = round(float(np.mean(age_scores)) if age_scores else 0.0, 4)
    event_recall = round(sum(1 for e in event_matches if e["matched"]) / max(len(truth_events), 1), 4)
    topo_acc = round(topo_hits / max(len(truth_events), 1), 4)

    # 3. Dosage-Balance Score (sentinel agronomic WGD genes vs genome-wide background)
    gids_all = pred_genes["gene_id"].astype(str).to_numpy()
    scores_all = pred_genes["dosage_retention_score"].astype(float).to_numpy()
    is_sent = np.array([1 if g in all_sentinel_anon_ids else 0 for g in gids_all], dtype=np.int32)
    valid_m = np.isfinite(scores_all)
    if valid_m.sum() > 0 and is_sent[valid_m].sum() > 0 and (1 - is_sent[valid_m]).sum() > 0:
        sent_mean = float(np.mean(scores_all[valid_m & (is_sent == 1)]))
        bg_mean = float(np.mean(scores_all[valid_m & (is_sent == 0)]))
        sent_med = float(np.median(scores_all[valid_m & (is_sent == 1)]))
        bg_med = float(np.median(scores_all[valid_m & (is_sent == 0)]))
        dosage_auroc = _auroc(is_sent[valid_m], scores_all[valid_m])
        # Also compute vs non-WGD background (SINGLETON/SSD)
        modes_all = pred_genes["pred_dup_mode"].astype(str).to_numpy()
        non_wgd_bg = valid_m & (is_sent == 0) & (modes_all != "WGD_OHNOLOG")
        non_wgd_mean = float(np.mean(scores_all[non_wgd_bg])) if non_wgd_bg.sum() > 0 else bg_mean
    else:
        sent_mean = bg_mean = sent_med = bg_med = non_wgd_mean = 0.0
        dosage_auroc = 0.5

    result: dict[str, Any] = {
        "crop": crop,
        "ok": True,
        "n_families": len(truth["families"]),
        "n_sentinel_genes": len(all_sentinel_anon_ids),
        "n_curated_pairs": total_pairs,
        "n_synteny_truth_pairs": total_syn_pairs,
        "n_pred_genome_pairs": len(pred_pair_map),
        "n_sig_events": len(sig_events),
        "agronomic_pair_hits": hit_pairs,
        "agronomic_pair_hits_str": f"{hit_pairs}/{total_pairs}",
        "agronomic_pair_recall": pair_recall,
        "synteny_verified_pair_hits_str": f"{hit_syn_pairs}/{total_syn_pairs}",
        "synteny_verified_pair_recall": syn_pair_recall,
        "subgraph_precision": sub_prec,
        "subgraph_f1": sub_f1,
        "agronomic_family_hits_str": f"{hit_families}/{len(truth['families'])}",
        "agronomic_family_recall": fam_recall,
        "sentinel_gene_wgd_mode_recall": gene_wgd_recall,
        "event_recall": event_recall,
        "event_age_accuracy": event_age_acc,
        "event_topology_accuracy": topo_acc,
        "focal_substitution_rate_per_mya": pred_ev_doc.get("focal_substitution_rate_per_mya"),
        "sister_ortholog_ks_mode": pred_ev_doc.get("sister_ortholog_ks_mode"),
        "rate_adjusted_sister_ks": pred_ev_doc.get("rate_adjusted_sister_ks"),
        "event_matches": event_matches,
        "dosage_balance": {
            "sentinel_mean": round(sent_mean, 4),
            "sentinel_median": round(sent_med, 4),
            "genome_bg_mean": round(bg_mean, 4),
            "genome_bg_median": round(bg_med, 4),
            "non_wgd_bg_mean": round(non_wgd_mean, 4),
            "delta_vs_genome_bg": round(sent_mean - bg_mean, 4),
            "ratio_vs_genome_bg": round(sent_mean / max(bg_mean, 1e-6), 4),
            "auroc_vs_genome_bg": round(dosage_auroc, 4),
        },
        "families": family_results,
    }
    if crop == "triticum_aestivum":
        result["wheat_allopolyploid_signal"] = {
            "inter_subgenome_pair_hits_str": f"{inter_sg_hit}/{inter_sg_total}",
            "inter_subgenome_pair_recall": round(inter_sg_hit / max(inter_sg_total, 1), 4),
            "predicted_events_raw": sig_events,
            "truth_subgenome_ks_profile": truth.get("subgenome_ks_profile", {}),
        }
    return result


def run_solver_on_crop(
    script_path: Path,
    crop: str,
    save_pred_dir: Path | None = None,
    timeout_sec: int = 900,
    train_dir: Path = V4_TRAIN_DIR,
    sentinel_dir: Path = SENTINEL_DIR,
) -> dict[str, Any]:
    truth = json.loads((sentinel_dir / "hidden_truth" / crop / "sentinel_truth.json").read_text(encoding="utf-8"))
    blind_dir = PROJECT_ROOT / truth["blind_source"]

    t0 = time.perf_counter()
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "OMP_NUM_THREADS": "4",
    }

    with tempfile.TemporaryDirectory() as tmp:
        out_dir = save_pred_dir if save_pred_dir is not None else (Path(tmp) / "out")
        out_dir.mkdir(parents=True, exist_ok=True)
        try:
            proc = subprocess.run(
                [
                    sys.executable,
                    str(script_path),
                    "--train-dir",
                    str(train_dir),
                    "--test-dir",
                    str(blind_dir),
                    "--output-dir",
                    str(out_dir),
                ],
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                env=env,
                check=False,
            )
            dt = round(time.perf_counter() - t0, 2)
            if proc.returncode != 0:
                return {
                    "crop": crop,
                    "ok": False,
                    "duration_sec": dt,
                    "error": f"rc={proc.returncode}: {(proc.stderr or proc.stdout)[-600:]}",
                }
        except subprocess.TimeoutExpired:
            return {
                "crop": crop,
                "ok": False,
                "duration_sec": round(time.perf_counter() - t0, 2),
                "error": f"timeout>{timeout_sec}s",
            }
        res = score_predictions_dir(crop, out_dir, sentinel_dir=sentinel_dir)
        res["duration_sec"] = dt
        return res


def score_solver_on_sentinel(
    script_path: Path,
    crops: tuple[str, ...] = ALL_CROPS,
    save_preds_root: Path | None = None,
    timeout_sec: int = 900,
) -> dict[str, Any]:
    per_crop: dict[str, Any] = {}
    for crop in crops:
        print(f"[sentinel-eval] Running {script_path.parent.name}/{script_path.name} on {crop} (timeout={timeout_sec}s)...", flush=True)
        pdir = (save_preds_root / crop) if save_preds_root is not None else None
        res = run_solver_on_crop(script_path, crop, save_pred_dir=pdir, timeout_sec=timeout_sec)
        per_crop[crop] = res
        if res.get("ok"):
            print(
                f"  -> {crop}: pairs={res['agronomic_pair_hits_str']} (rec={res['agronomic_pair_recall']:.3f}, "
                f"syn={res['synteny_verified_pair_hits_str']}), fams={res['agronomic_family_hits_str']}, "
                f"events={res['event_recall']:.2f} (age={res['event_age_accuracy']:.3f}), "
                f"dosage_auroc={res['dosage_balance']['auroc_vs_genome_bg']:.3f}, t={res['duration_sec']}s",
                flush=True,
            )
        else:
            print(f"  -> {crop}: FAILED ({res.get('error')}) t={res.get('duration_sec')}s", flush=True)

    ok_res = [r for r in per_crop.values() if r.get("ok")]
    summary = {
        "script": str(script_path),
        "n_crops_ok": len(ok_res),
        "n_crops_total": len(crops),
        "mean_pair_recall": round(float(np.mean([r["agronomic_pair_recall"] for r in ok_res])), 4) if ok_res else 0.0,
        "mean_synteny_pair_recall": round(float(np.mean([r["synteny_verified_pair_recall"] for r in ok_res])), 4) if ok_res else 0.0,
        "mean_family_recall": round(float(np.mean([r["agronomic_family_recall"] for r in ok_res])), 4) if ok_res else 0.0,
        "mean_event_age_accuracy": round(float(np.mean([r["event_age_accuracy"] for r in ok_res])), 4) if ok_res else 0.0,
        "mean_dosage_auroc": round(float(np.mean([r["dosage_balance"]["auroc_vs_genome_bg"] for r in ok_res])), 4) if ok_res else 0.0,
        "total_pair_hits": sum(r["agronomic_pair_hits"] for r in ok_res),
        "total_curated_pairs": sum(r["n_curated_pairs"] for r in ok_res),
        "total_duration_sec": round(sum(r.get("duration_sec", 0.0) for r in per_crop.values()), 2),
    }
    return {"summary": summary, "per_crop": per_crop}


def main() -> None:
    ap = argparse.ArgumentParser(description="Validate solver on Aim 1 Agronomic WGD Sentinel Panel (4 crops)")
    ap.add_argument("--script", type=Path, help="Path to solve.py")
    ap.add_argument("--predictions-dir", type=Path, help="Root dir containing <crop>/ output dirs (skip solver run)")
    ap.add_argument("--save-preds-dir", type=Path, default=None, help="Save per-crop solver predictions here")
    ap.add_argument("--crops", type=str, default="all", help="Comma-separated crops or 'all'")
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--output-json", type=Path, default=None)
    args = ap.parse_args()

    crops = ALL_CROPS if args.crops == "all" else tuple(c.strip() for c in args.crops.split(",") if c.strip())
    if args.predictions_dir:
        per_crop = {c: score_predictions_dir(c, args.predictions_dir / c) for c in crops}
        ok_res = [r for r in per_crop.values() if r.get("ok")]
        report = {
            "summary": {
                "predictions_dir": str(args.predictions_dir),
                "n_crops_ok": len(ok_res),
                "n_crops_total": len(crops),
                "mean_pair_recall": round(float(np.mean([r["agronomic_pair_recall"] for r in ok_res])), 4) if ok_res else 0.0,
                "mean_family_recall": round(float(np.mean([r["agronomic_family_recall"] for r in ok_res])), 4) if ok_res else 0.0,
                "mean_event_age_accuracy": round(float(np.mean([r["event_age_accuracy"] for r in ok_res])), 4) if ok_res else 0.0,
                "mean_dosage_auroc": round(float(np.mean([r["dosage_balance"]["auroc_vs_genome_bg"] for r in ok_res])), 4) if ok_res else 0.0,
            },
            "per_crop": per_crop,
        }
    elif args.script:
        report = score_solver_on_sentinel(
            args.script,
            crops=crops,
            save_preds_root=args.save_preds_dir,
            timeout_sec=args.timeout,
        )
    else:
        ap.error("Specify either --script or --predictions-dir")

    out_txt = json.dumps(report, indent=2)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(out_txt + "\n", encoding="utf-8")
        print(f"Saved sentinel validation JSON -> {args.output_json}")
    else:
        print(out_txt)


if __name__ == "__main__":
    main()
