#!/usr/bin/env python3
"""Agronomic WGD Cis-Regulatory Sentinel Panel Verifier (Aim 2 + Aim 3).

Evaluates closed-book Aim 2 solvers and Aim 3 variant-effect solvers on
`tasks/agronomic-wgd-sentinel-panel/aim2_aim3/`:

Aim 2 (`validate_aim2_agronomic_sentinel`):
  - Standard closed-book metrics:
      * 1-bp overlap precision / recall / F1 (legacy v6-s3 compatible)
      * Dark-CRE recall (Rice + Maize; equals CNS recall on CNS-only Soybean)
      * CNS recall (Rice + Maize + Soybean)
      * 1-to-1 `TSS ± 2 kb` 3D loop `loop_fe` (Rice ChIA-PET; Maize Hi-C if >=5 loops)
      * Exapted TE-CRE vs Silent Dead TE lift (Rice RM TE + Maize NAM-5.0 EDTA TE)
  - Anti-wide-window strict localization metrics:
      * **bp-level precision / recall / F1** (base-pair union overlap over 30 kb)
      * **IoU ≥ 0.25 F1** (requires predicted interval to match truth interval with IoU >= 0.25)
  - **Signature Metric — Sister Cis-Divergence**:
      * Across verified WGD sister pairs (A, B), compares predicted sister cis-regulatory
        asymmetry `(n_pred_A - n_pred_B) / max(1, n_pred_A + n_pred_B)` and
        score-weighted bp asymmetry `(bp_pred_A - bp_pred_B) / max(1, bp_pred_A + bp_pred_B)`
        against real wet-lab/CNS sister asymmetry (and distal >2 kb asymmetry!):
          - Spearman ρ & Pearson r (signed direction correlation across pairs)
          - Direction agreement rate on asymmetric pairs (|true_asym| >= 0.20)
          - Shared vs copy-specific enrichment ratio (pred density at high-density vs low-density sister)
  - Full per-gene & per-pair breakdown tables included in output JSON.

Aim 3 (`validate_aim3_agronomic_sentinel`):
  - Maize `GSE273478` caQTLs + Rice `castanera2023` cis-eQTLs + combined
  - Direction AUROC, AUPRC, Top-10% precision, Spearman ρ, Pearson r
  - **Ref↔Alt swap antisymmetry probe (`swap_corr >= 0.80`)** + constant-output check

CLI:
  python -m verifier.validate_aim2_aim3_agronomic_sentinel --mode aim2 --script <solve.py> [--train-dir ...] [--output-json ...]
  python -m verifier.validate_aim2_aim3_agronomic_sentinel --mode aim3 --script <solve.py> [--train-dir ...] [--output-json ...]
  python -m verifier.validate_aim2_aim3_agronomic_sentinel --mode selftest
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

SENTINEL_ROOT = PROJECT_ROOT / "tasks" / "agronomic-wgd-sentinel-panel" / "aim2_aim3"
AIM2_BLIND = SENTINEL_ROOT / "aim2" / "blind"
AIM2_TRUTH = SENTINEL_ROOT / "aim2" / "hidden_truth"
AIM2_TRAIN_LEAKFREE = SENTINEL_ROOT / "train_public_filtered_aim2"
AIM3_ROOT = SENTINEL_ROOT / "aim3"
AIM3_TRAIN_LEAKFREE = SENTINEL_ROOT / "train_public_filtered_aim3"

LOCUS_LEN_BP = 30_000
SWAP_THRESHOLD = 0.80
STD_EPS = 1e-12
SPECIES_LIST = ("oryza_sativa", "zea_mays", "glycine_max")

FORBIDDEN_AIM2_BLIND_FILES = frozenset(
    {
        "locus_chromatin_loops.parquet",
        "locus_multi_tissue_atac.parquet",
        "locus_epigenome_tracks.parquet",
        "locus_atac_peaks.parquet",
        "locus_variants.parquet",
        "metacell_rna.parquet",
        "wgd_ohnolog_pairs.parquet",
        "complex_partners.parquet",
        "train_cre_labels.parquet",
    }
)


def _overlaps(a0: int, a1: int, b0: int, b1: int) -> bool:
    return a1 > b0 and b1 > a0


def _iou(a0: int, a1: int, b0: int, b1: int) -> float:
    inter = min(a1, b1) - max(a0, b0)
    if inter <= 0:
        return 0.0
    union = (a1 - a0) + (b1 - b0) - inter
    return float(inter / max(1, union))


def _merge_intervals(ivs: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not ivs:
        return []
    ivs = sorted((max(0, s), min(LOCUS_LEN_BP, e)) for s, e in ivs if e > s)
    if not ivs:
        return []
    out = [[ivs[0][0], ivs[0][1]]]
    for s, e in ivs[1:]:
        if s <= out[-1][1]:
            if e > out[-1][1]:
                out[-1][1] = e
        else:
            out.append([s, e])
    return [(a, b) for a, b in out]


def _interval_bp(ivs: list[tuple[int, int]]) -> int:
    return sum(e - s for s, e in ivs)


def _interval_overlap_bp(a: list[tuple[int, int]], b: list[tuple[int, int]]) -> int:
    i = j = tot = 0
    while i < len(a) and j < len(b):
        s = max(a[i][0], b[j][0])
        e = min(a[i][1], b[j][1])
        if e > s:
            tot += e - s
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return tot


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3 or np.std(x) < STD_EPS or np.std(y) < STD_EPS:
        return 0.0
    r = spearmanr(x, y).statistic
    return 0.0 if (r is None or not np.isfinite(r)) else float(r)


def _safe_pearson(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3 or np.std(x) < STD_EPS or np.std(y) < STD_EPS:
        return 0.0
    r = pearsonr(x, y).statistic
    return 0.0 if (r is None or not np.isfinite(r)) else float(r)


def _auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.int8)
    y_score = np.asarray(y_score, dtype=np.float64)
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diffs = pos[:, None] - neg[None, :]
    return float((np.sum(diffs > 0) + 0.5 * np.sum(diffs == 0)) / (len(pos) * len(neg)))


def _auprc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.int8)
    y_score = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(y_true == 1))
    if n_pos == 0 or n_pos == len(y_true):
        return 0.0
    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y_true[order]
    tp = np.cumsum(y_sorted == 1)
    rank = np.arange(1, len(y_sorted) + 1, dtype=np.float64)
    return float(np.sum((tp / rank)[y_sorted == 1]) / n_pos)


def _top_k_precision(y_true: np.ndarray, y_score: np.ndarray, frac: float = 0.10) -> float:
    if len(y_true) == 0:
        return 0.0
    k = max(1, int(round(len(y_true) * frac)))
    order = np.argsort(-y_score, kind="mergesort")[:k]
    return float(np.mean(y_true[order] == 1))


def _filter_valid_aim2_preds(
    preds: list[dict[str, Any]],
    loci_df: pd.DataFrame,
    ex_df: pd.DataFrame,
) -> list[dict[str, Any]]:
    valid_loci = set(loci_df["locus_id"].astype(str))
    ex_by: dict[str, list[tuple[int, int]]] = {}
    for r in ex_df.itertuples(index=False):
        ex_by.setdefault(str(r.locus_id), []).append((int(r.rel_start_bp), int(r.rel_end_bp)))
    valid: list[dict[str, Any]] = []
    for p in preds:
        lid = str(p.get("locus_id", ""))
        if lid not in valid_loci:
            continue
        try:
            s = int(p.get("rel_start_bp", -1))
            e = int(p.get("rel_end_bp", -1))
            sc = float(p.get("cre_score", 0.5))
        except (TypeError, ValueError):
            continue
        if not np.isfinite(sc) or s < 0 or e > LOCUS_LEN_BP or (e - s) < 50 or (e - s) > 2500:
            continue
        if any(_overlaps(s, e, es, ee) for es, ee in ex_by.get(lid, [])):
            continue
        valid.append({"locus_id": lid, "s": s, "e": e, "score": sc})
    return valid


def evaluate_aim2_species(
    preds: list[dict[str, Any]],
    sp_dir: Path,
    truth_path: Path,
    coords_path: Path,
    loop_truth_path: Path | None = None,
    te_truth_path: Path | None = None,
    iou_thresh: float = 0.25,
) -> dict[str, Any]:
    """Pure scoring function for one crop species (also callable directly by tests)."""
    loci_df = pd.read_parquet(sp_dir / "loci.parquet")
    ex_df = pd.read_parquet(sp_dir / "locus_exons.parquet")
    truth_df = pd.read_parquet(truth_path)
    coords_df = pd.read_parquet(coords_path)

    valid = _filter_valid_aim2_preds(preds, loci_df, ex_df)
    tss_by = {str(r.locus_id): int(r.tss_rel_bp) for r in loci_df.itertuples(index=False)}
    tr_by: dict[str, list[dict[str, Any]]] = {}
    for _, r in truth_df.iterrows():
        tr_by.setdefault(str(r["locus_id"]), []).append(r.to_dict())
    pred_by: dict[str, list[dict[str, Any]]] = {}
    for p in valid:
        pred_by.setdefault(p["locus_id"], []).append(p)

    # 1. Legacy 1-bp overlap + Strict IoU >= 0.25 + bp-level F1
    matched_truth_1bp: set[tuple[str, int, int]] = set()
    matched_dark_1bp: set[tuple[str, int, int]] = set()
    matched_cns_1bp: set[tuple[str, int, int]] = set()
    pred_hits_1bp = 0

    matched_truth_iou: set[tuple[str, int, int]] = set()
    pred_hits_iou = 0

    tot_pred_bp = 0
    tot_true_bp = 0
    tot_ov_bp = 0

    per_gene: list[dict[str, Any]] = []
    coord_by_lid = {str(r["locus_id"]): r.to_dict() for _, r in coords_df.iterrows()}

    for lid in loci_df["locus_id"].astype(str):
        ps = pred_by.get(lid, [])
        ts = tr_by.get(lid, [])

        p_merged = _merge_intervals([(p["s"], p["e"]) for p in ps])
        t_merged = _merge_intervals([(int(t["rel_start_bp"]), int(t["rel_end_bp"])) for t in ts])
        pbp = _interval_bp(p_merged)
        tbp = _interval_bp(t_merged)
        ovbp = _interval_overlap_bp(p_merged, t_merged)
        tot_pred_bp += pbp
        tot_true_bp += tbp
        tot_ov_bp += ovbp

        g_hits_1bp = 0
        g_hits_iou = 0
        g_matched_t = 0
        for p in ps:
            hit1 = False
            hiti = False
            for t in ts:
                ts_, te_ = int(t["rel_start_bp"]), int(t["rel_end_bp"])
                if _overlaps(p["s"], p["e"], ts_, te_):
                    hit1 = True
                    matched_truth_1bp.add((lid, ts_, te_))
                    if int(t.get("is_dark_cre", 0)) == 1:
                        matched_dark_1bp.add((lid, ts_, te_))
                    if int(t.get("has_cns", 0)) == 1:
                        matched_cns_1bp.add((lid, ts_, te_))
                if _iou(p["s"], p["e"], ts_, te_) >= iou_thresh:
                    hiti = True
                    matched_truth_iou.add((lid, ts_, te_))
            if hit1:
                pred_hits_1bp += 1
                g_hits_1bp += 1
            if hiti:
                pred_hits_iou += 1
                g_hits_iou += 1

        for t in ts:
            if (lid, int(t["rel_start_bp"]), int(t["rel_end_bp"])) in matched_truth_1bp:
                g_matched_t += 1

        tss = tss_by.get(lid, 15_000)
        distal_pred = [p for p in ps if abs(0.5 * (p["s"] + p["e"]) - tss) > 2000]
        distal_true = [t for t in ts if abs(0.5 * (int(t["rel_start_bp"]) + int(t["rel_end_bp"])) - tss) > 2000]
        cinfo = coord_by_lid.get(lid, {})
        g_bp_prec = ovbp / max(1, pbp) if pbp > 0 else 0.0
        g_bp_rec = ovbp / max(1, tbp) if tbp > 0 else 0.0
        g_bp_f1 = (2 * g_bp_prec * g_bp_rec) / max(1e-9, g_bp_prec + g_bp_rec)
        g_p1 = g_hits_1bp / max(1, len(ps)) if ps else 0.0
        g_r1 = g_matched_t / max(1, len(ts)) if ts else 0.0
        g_f1 = (2 * g_p1 * g_r1) / max(1e-9, g_p1 + g_r1)

        per_gene.append(
            {
                "locus_id": lid,
                "pair_id": str(cinfo.get("pair_id", "")),
                "copy_label": str(cinfo.get("copy_label", "")),
                "symbol": str(cinfo.get("symbol", "")),
                "gene_id_raw": str(cinfo.get("gene_id_raw", "")),
                "chrom": str(cinfo.get("chr", "")),
                "n_pred": int(len(ps)),
                "n_true": int(len(ts)),
                "n_true_cns": int(sum(int(t.get("has_cns", 0)) == 1 for t in ts)),
                "n_pred_distal": int(len(distal_pred)),
                "n_true_distal": int(len(distal_true)),
                "pred_bp": int(pbp),
                "true_bp": int(tbp),
                "ov_bp": int(ovbp),
                "score_sum": round(float(sum(p["score"] for p in ps)), 4),
                "f1_1bp": round(float(g_f1), 4),
                "bp_f1": round(float(g_bp_f1), 4),
                "pred_hits_iou25": int(g_hits_iou),
            }
        )

    prec = pred_hits_1bp / max(1, len(valid))
    rec = len(matched_truth_1bp) / max(1, len(truth_df))
    f1_1bp = (2.0 * prec * rec) / max(1e-9, prec + rec)

    iou_prec = pred_hits_iou / max(1, len(valid))
    iou_rec = len(matched_truth_iou) / max(1, len(truth_df))
    iou_f1 = (2.0 * iou_prec * iou_rec) / max(1e-9, iou_prec + iou_rec)

    bp_prec = tot_ov_bp / max(1, tot_pred_bp)
    bp_rec = tot_ov_bp / max(1, tot_true_bp)
    bp_f1 = (2.0 * bp_prec * bp_rec) / max(1e-9, bp_prec + bp_rec)

    n_open = int((truth_df["is_open_in_atac"] == 1).sum()) if "is_open_in_atac" in truth_df.columns else 0
    n_dark = int((truth_df["is_dark_cre"] == 1).sum()) if "is_dark_cre" in truth_df.columns else 0
    n_cns = int((truth_df["has_cns"] == 1).sum()) if "has_cns" in truth_df.columns else 0
    has_atac_truth = n_open > 0
    cns_rec = len(matched_cns_1bp) / max(1, n_cns) if n_cns > 0 else 0.0
    dark_rec = (len(matched_dark_1bp) / max(1, n_dark)) if (has_atac_truth and n_dark > 0) else cns_rec

    # 2. 1-to-1 TSS ± 2 kb 3D loop enrichment
    has_loop_truth = False
    n_tss_loops = 0
    distal_pred_count = 0
    direct_loop_hits = 0
    direct_loop_rate = 0.0
    loop_fe = 1.0
    if loop_truth_path is not None and loop_truth_path.exists():
        ldf = pd.read_parquet(loop_truth_path)
        if not ldf.empty and {"anchor1_start_bp", "anchor1_end_bp", "anchor2_start_bp", "anchor2_end_bp"}.issubset(ldf.columns):
            if "touches_tss" in ldf.columns:
                ldf = ldf[ldf["touches_tss"] == 1]
            distal_anchors_by: dict[str, list[tuple[int, int]]] = {}
            total_anchor_bp = 0
            for _, r in ldf.iterrows():
                lid = str(r["locus_id"])
                tss = tss_by.get(lid, 15_000)
                t0, t1 = tss - 2000, tss + 2000
                a1 = (int(r["anchor1_start_bp"]), int(r["anchor1_end_bp"]))
                a2 = (int(r["anchor2_start_bp"]), int(r["anchor2_end_bp"]))
                a1_tss = _overlaps(a1[0], a1[1], t0, t1)
                a2_tss = _overlaps(a2[0], a2[1], t0, t1)
                if a1_tss and not a2_tss:
                    distal = a2
                elif a2_tss and not a1_tss:
                    distal = a1
                else:
                    continue
                if distal[1] > distal[0]:
                    distal_anchors_by.setdefault(lid, []).append(distal)
                    total_anchor_bp += min(LOCUS_LEN_BP, distal[1]) - max(0, distal[0])
                    n_tss_loops += 1
            if n_tss_loops >= 3 and total_anchor_bp > 0:
                has_loop_truth = True
                for p in valid:
                    mid = 0.5 * (p["s"] + p["e"])
                    tss = tss_by.get(p["locus_id"], 15_000)
                    if abs(mid - tss) > 2000:
                        distal_pred_count += 1
                        if any(_overlaps(p["s"], p["e"], a, b) for a, b in distal_anchors_by.get(p["locus_id"], [])):
                            direct_loop_hits += 1
                if distal_pred_count > 0:
                    direct_loop_rate = direct_loop_hits / distal_pred_count
                    bg_rate = min(0.50, max(0.005, total_anchor_bp / max(1.0, len(loci_df) * 26_000.0)))
                    loop_fe = direct_loop_rate / max(1e-6, bg_rate)

    # 3. Exapted TE-CRE vs Silent Dead TE lift
    has_te_truth = False
    te_active_tot = te_active_hits = te_dead_tot = te_dead_hits = 0
    te_rec = te_fpr = 0.0
    te_lift = 1.0
    if te_truth_path is not None and te_truth_path.exists():
        ttdf = pd.read_parquet(te_truth_path)
        if not ttdf.empty:
            non_cns = ttdf[ttdf["is_cns"] == 0] if "is_cns" in ttdf.columns else ttdf
            pred_iv_by = {lid: [(p["s"], p["e"]) for p in ps] for lid, ps in pred_by.items()}
            for _, r in non_cns.iterrows():
                lid = str(r["locus_id"])
                ts_, te_ = int(r["rel_start_bp"]), int(r["rel_end_bp"])
                is_act = int(r.get("is_exapted_active", 0)) == 1
                hit_p = any(_overlaps(ts_, te_, ps, pe) for ps, pe in pred_iv_by.get(lid, []))
                if is_act:
                    te_active_tot += 1
                    if hit_p:
                        te_active_hits += 1
                else:
                    te_dead_tot += 1
                    if hit_p:
                        te_dead_hits += 1
            if te_active_tot > 0 and te_dead_tot > 0:
                has_te_truth = True
                te_rec = te_active_hits / te_active_tot
                te_fpr = te_dead_hits / te_dead_tot
                te_lift = te_rec / max(0.02, te_fpr)

    # 4. Signature Metric: Sister Cis-Divergence (per pair)
    by_pair: dict[str, dict[str, dict[str, Any]]] = {}
    for g in per_gene:
        pid = g["pair_id"]
        cl = g["copy_label"]
        if pid and cl in ("A", "B"):
            by_pair.setdefault(pid, {})[cl] = g

    pair_rows: list[dict[str, Any]] = []
    for pid, d in sorted(by_pair.items()):
        if "A" not in d or "B" not in d:
            continue
        ga, gb = d["A"], d["B"]
        t_asym = (ga["n_true"] - gb["n_true"]) / max(1, ga["n_true"] + gb["n_true"])
        p_asym = (ga["n_pred"] - gb["n_pred"]) / max(1, ga["n_pred"] + gb["n_pred"])
        t_bp_asym = (ga["true_bp"] - gb["true_bp"]) / max(1, ga["true_bp"] + gb["true_bp"])
        p_bp_asym = (ga["pred_bp"] - gb["pred_bp"]) / max(1, ga["pred_bp"] + gb["pred_bp"])
        t_dist_asym = (ga["n_true_distal"] - gb["n_true_distal"]) / max(1, ga["n_true_distal"] + gb["n_true_distal"])
        p_dist_asym = (ga["n_pred_distal"] - gb["n_pred_distal"]) / max(1, ga["n_pred_distal"] + gb["n_pred_distal"])
        p_score_asym = (ga["score_sum"] - gb["score_sum"]) / max(1e-6, ga["score_sum"] + gb["score_sum"])
        pair_rows.append(
            {
                "pair_id": pid,
                "symbol_A": ga["symbol"],
                "symbol_B": gb["symbol"],
                "gene_A": ga["gene_id_raw"],
                "gene_B": gb["gene_id_raw"],
                "n_true_A": ga["n_true"],
                "n_true_B": gb["n_true"],
                "n_pred_A": ga["n_pred"],
                "n_pred_B": gb["n_pred"],
                "true_bp_A": ga["true_bp"],
                "true_bp_B": gb["true_bp"],
                "pred_bp_A": ga["pred_bp"],
                "pred_bp_B": gb["pred_bp"],
                "true_asym_count": round(float(t_asym), 4),
                "pred_asym_count": round(float(p_asym), 4),
                "true_asym_bp": round(float(t_bp_asym), 4),
                "pred_asym_bp": round(float(p_bp_asym), 4),
                "true_asym_distal": round(float(t_dist_asym), 4),
                "pred_asym_distal": round(float(p_dist_asym), 4),
                "pred_asym_score": round(float(p_score_asym), 4),
                "abs_err_asym_count": round(float(abs(t_asym - p_asym)), 4),
                "direction_match_count": int(
                    (t_asym == 0 and p_asym == 0) or (t_asym * p_asym > 0)
                )
                if abs(t_asym) >= 0.15
                else -1,
            }
        )

    sis_metrics = _summarize_sister_divergence(pair_rows)

    return {
        "n_loci": int(len(loci_df)),
        "n_valid": int(len(valid)),
        "n_true_cres": int(len(truth_df)),
        "precision_1bp": round(prec, 4),
        "recall_1bp": round(rec, 4),
        "f1_1bp": round(f1_1bp, 4),
        "precision_iou25": round(iou_prec, 4),
        "recall_iou25": round(iou_rec, 4),
        "f1_iou25": round(iou_f1, 4),
        "bp_precision": round(bp_prec, 4),
        "bp_recall": round(bp_rec, 4),
        "bp_f1": round(bp_f1, 4),
        "mean_pred_len_bp": round(float(np.mean([p["e"] - p["s"] for p in valid])) if valid else 0.0, 1),
        "has_atac_truth": has_atac_truth,
        "cns_recall": round(cns_rec, 4),
        "dark_recall": round(dark_rec, 4),
        "has_loop_truth": has_loop_truth,
        "n_tss_2kb_loops": int(n_tss_loops),
        "distal_pred_count": int(distal_pred_count),
        "direct_target_loop_hits": int(direct_loop_hits),
        "direct_target_loop_rate": round(direct_loop_rate, 4),
        "loop_fe": round(loop_fe, 3),
        "has_te_truth": has_te_truth,
        "te_active_tot": int(te_active_tot),
        "te_active_hits": int(te_active_hits),
        "te_dead_tot": int(te_dead_tot),
        "te_dead_hits": int(te_dead_hits),
        "te_active_recall": round(te_rec, 4),
        "te_dead_fpr": round(te_fpr, 4),
        "te_lift": round(te_lift, 3),
        "sister_cis_divergence": sis_metrics,
        "per_pair": pair_rows,
        "per_gene": per_gene,
    }


def _summarize_sister_divergence(pair_rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not pair_rows:
        return {"n_pairs": 0}
    ta = np.array([r["true_asym_count"] for r in pair_rows], dtype=np.float64)
    pa = np.array([r["pred_asym_count"] for r in pair_rows], dtype=np.float64)
    tb = np.array([r["true_asym_bp"] for r in pair_rows], dtype=np.float64)
    pb = np.array([r["pred_asym_bp"] for r in pair_rows], dtype=np.float64)
    td = np.array([r["true_asym_distal"] for r in pair_rows], dtype=np.float64)
    pd_ = np.array([r["pred_asym_distal"] for r in pair_rows], dtype=np.float64)
    ps = np.array([r["pred_asym_score"] for r in pair_rows], dtype=np.float64)

    mask_asym = np.abs(ta) >= 0.20
    dir_acc = float(np.mean((ta[mask_asym] * pa[mask_asym]) > 0)) if np.any(mask_asym) else 0.0
    mask_bp = np.abs(tb) >= 0.20
    dir_acc_bp = float(np.mean((tb[mask_bp] * pb[mask_bp]) > 0)) if np.any(mask_bp) else 0.0
    return {
        "n_pairs": int(len(pair_rows)),
        "spearman_count_asym": round(_safe_spearman(ta, pa), 4),
        "pearson_count_asym": round(_safe_pearson(ta, pa), 4),
        "spearman_bp_asym": round(_safe_spearman(tb, pb), 4),
        "pearson_bp_asym": round(_safe_pearson(tb, pb), 4),
        "spearman_distal_asym": round(_safe_spearman(td, pd_), 4),
        "spearman_score_vs_bp_asym": round(_safe_spearman(tb, ps), 4),
        "n_asymmetric_pairs_ge020": int(np.sum(mask_asym)),
        "direction_agreement_count": round(dir_acc, 4),
        "direction_agreement_bp": round(dir_acc_bp, 4),
        "mae_count_asym": round(float(np.mean(np.abs(ta - pa))), 4),
        "mae_bp_asym": round(float(np.mean(np.abs(tb - pb))), 4),
    }


def _run_aim2_solver(
    script_path: Path,
    train_dir: Path,
    test_dir: Path,
    out_dir: Path,
    timeout_sec: int,
) -> tuple[bool, str, list[dict[str, Any]], float]:
    out_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.setdefault("OMP_NUM_THREADS", "2")
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            [
                sys.executable,
                str(script_path),
                "--train-dir",
                str(train_dir),
                "--test-dir",
                str(test_dir),
                "--output-dir",
                str(out_dir),
            ],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            env=env,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False, f"timeout>{timeout_sec}s", [], time.perf_counter() - t0
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        return False, (proc.stderr or proc.stdout)[-800:], [], dt
    pred_path = out_dir / "predictions.json"
    if not pred_path.exists():
        return False, "missing predictions.json", [], dt
    try:
        raw = json.loads(pred_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, f"invalid predictions.json: {exc}", [], dt
    preds = raw.get("predictions", raw) if isinstance(raw, dict) else raw
    return True, "", preds if isinstance(preds, list) else [], dt


def validate_aim2_agronomic_sentinel(
    script_path: Path,
    train_dir: Path = AIM2_TRAIN_LEAKFREE,
    blind_root: Path = AIM2_BLIND,
    truth_root: Path = AIM2_TRUTH,
    timeout_sec: int = 420,
    species: tuple[str, ...] = SPECIES_LIST,
) -> dict[str, Any]:
    results: dict[str, Any] = {}
    all_pairs: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="agro_aim2_") as tmp:
        tmp_p = Path(tmp)
        for sp in species:
            sp_dir = blind_root / sp
            present = {p.name for p in sp_dir.iterdir()}
            leak = present & FORBIDDEN_AIM2_BLIND_FILES
            if leak:
                raise RuntimeError(f"Forbidden assay files in blind dir {sp_dir}: {sorted(leak)}")
            ok, err, preds, dt = _run_aim2_solver(
                script_path, train_dir, sp_dir, tmp_p / f"out_{sp}", timeout_sec
            )
            if not ok:
                results[sp] = {"ok": False, "error": err, "elapsed_sec": round(dt, 2)}
                continue
            lp = truth_root / f"{sp}_tss_loops.parquet"
            tp = truth_root / f"{sp}_te_truth.parquet"
            m = evaluate_aim2_species(
                preds,
                sp_dir,
                truth_root / f"{sp}_truth.parquet",
                truth_root / f"{sp}_coords.parquet",
                loop_truth_path=lp if lp.exists() else None,
                te_truth_path=tp if tp.exists() else None,
            )
            m["ok"] = True
            m["elapsed_sec"] = round(dt, 2)
            results[sp] = m
            for pr in m["per_pair"]:
                pr_copy = dict(pr)
                pr_copy["species"] = sp
                all_pairs.append(pr_copy)

    return {
        "benchmark": "agronomic-wgd-sentinel-panel/aim2",
        "solver": str(script_path),
        "train_dir": str(train_dir),
        "species_results": results,
        "overall_sister_cis_divergence": _summarize_sister_divergence(all_pairs),
        "summary": {
            "macro_f1_1bp": round(float(np.mean([r["f1_1bp"] for r in results.values() if r.get("ok")])) if any(r.get("ok") for r in results.values()) else 0.0, 4),
            "macro_f1_iou25": round(float(np.mean([r["f1_iou25"] for r in results.values() if r.get("ok")])) if any(r.get("ok") for r in results.values()) else 0.0, 4),
            "macro_bp_f1": round(float(np.mean([r["bp_f1"] for r in results.values() if r.get("ok")])) if any(r.get("ok") for r in results.values()) else 0.0, 4),
            "macro_cns_recall": round(float(np.mean([r["cns_recall"] for r in results.values() if r.get("ok")])) if any(r.get("ok") for r in results.values()) else 0.0, 4),
        },
    }


def _run_aim3_solver(
    script_path: Path,
    train_dir: Path,
    test_dir: Path,
    out_dir: Path,
    timeout_sec: int,
) -> tuple[bool, str, float]:
    out_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.setdefault("OMP_NUM_THREADS", "2")
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            [
                sys.executable,
                str(script_path),
                "--train-dir",
                str(train_dir),
                "--test-dir",
                str(test_dir),
                "--output-dir",
                str(out_dir),
            ],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            env=env,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False, f"timeout>{timeout_sec}s", time.perf_counter() - t0
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        return False, (proc.stderr or proc.stdout)[-800:], dt
    return True, "", dt


def _load_aim3_preds(out_dir: Path, truth_df: pd.DataFrame) -> tuple[np.ndarray | None, str]:
    p = out_dir / "predictions.parquet"
    if not p.exists():
        return None, "missing_predictions.parquet"
    pred = pd.read_parquet(p)
    if "variant_id" not in pred.columns or "pred_effect" not in pred.columns:
        return None, "missing_required_columns"
    pred = pred.drop_duplicates(subset=["variant_id"], keep="first")
    m = truth_df[["variant_id"]].merge(pred[["variant_id", "pred_effect"]], on="variant_id", how="left")
    if m["pred_effect"].isna().any():
        return None, f"missing_preds:{int(m['pred_effect'].isna().sum())}"
    vals = m["pred_effect"].to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(vals)):
        return None, "non_finite_preds"
    return vals, ""


def score_aim3_predictions(
    truth_df: pd.DataFrame,
    pred_orig: np.ndarray,
    pred_swap: np.ndarray | None = None,
) -> dict[str, Any]:
    beta = truth_df["effect_beta"].to_numpy(dtype=np.float64)
    y_bin = (truth_df["effect_sign"].to_numpy(dtype=np.int8) > 0).astype(np.int8)
    auroc = _auroc(y_bin, pred_orig)
    auprc = _auprc(y_bin, pred_orig)
    rho = _safe_spearman(beta, pred_orig)
    pear = _safe_pearson(beta, pred_orig)
    top10 = _top_k_precision(y_bin, pred_orig, 0.10)
    out: dict[str, Any] = {
        "n_variants": int(len(truth_df)),
        "n_pos": int(np.sum(y_bin == 1)),
        "n_neg": int(np.sum(y_bin == 0)),
        "pred_std": round(float(np.std(pred_orig)), 6),
        "auroc": round(auroc, 4),
        "auprc": round(auprc, 4),
        "spearman_rho": round(rho, 4),
        "pearson_r": round(pear, 4),
        "top10_prec": round(top10, 4),
    }
    if pred_swap is not None:
        swap_corr = _safe_pearson(pred_orig, -pred_swap)
        nz = (np.abs(pred_orig) > STD_EPS) | (np.abs(pred_swap) > STD_EPS)
        swap_flip = float(np.mean((pred_orig[nz] * pred_swap[nz]) < 0.0)) if np.any(nz) else 0.0
        out["swap_corr"] = round(swap_corr, 6)
        out["swap_flip_rate"] = round(swap_flip, 4)
        out["swap_gate_passed"] = bool(swap_corr >= SWAP_THRESHOLD and float(np.std(pred_orig)) >= STD_EPS)
    return out


def _make_swapped_dir(src_dir: Path, dst_dir: Path) -> None:
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    shutil.copytree(src_dir, dst_dir)
    df = pd.read_parquet(dst_dir / "variants.parquet")
    sw = df.copy()
    sw["ref_allele"] = df["alt_allele"]
    sw["alt_allele"] = df["ref_allele"]
    sw["ref_seq_2kb"] = df["alt_seq_2kb"]
    sw["alt_seq_2kb"] = df["ref_seq_2kb"]
    sw.to_parquet(dst_dir / "variants.parquet", index=False)


def validate_aim3_agronomic_sentinel(
    script_path: Path,
    train_dir: Path = AIM3_TRAIN_LEAKFREE,
    aim3_root: Path = AIM3_ROOT,
    timeout_sec: int = 420,
    subsets: tuple[str, ...] = ("maize", "rice", "combined"),
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="agro_aim3_") as tmp:
        tmp_p = Path(tmp)
        for sub in subsets:
            bdir = aim3_root / sub / "blind_data"
            tpath = aim3_root / sub / "hidden_truth" / "labels.parquet"
            if not bdir.exists() or not tpath.exists():
                continue
            truth_df = pd.read_parquet(tpath)
            if len(truth_df) == 0:
                out[sub] = {"ok": False, "error": "empty_subset", "n_variants": 0}
                continue
            o1 = tmp_p / f"{sub}_orig"
            ok1, err1, dt1 = _run_aim3_solver(script_path, train_dir, bdir, o1, timeout_sec)
            if not ok1:
                out[sub] = {"ok": False, "error": err1, "elapsed_sec": round(dt1, 2)}
                continue
            p_orig, perr = _load_aim3_preds(o1, truth_df)
            if p_orig is None:
                out[sub] = {"ok": False, "error": perr, "elapsed_sec": round(dt1, 2)}
                continue

            sw_in = tmp_p / f"{sub}_swap_in"
            sw_out = tmp_p / f"{sub}_swap_out"
            _make_swapped_dir(bdir, sw_in)
            ok2, err2, dt2 = _run_aim3_solver(script_path, train_dir, sw_in, sw_out, timeout_sec)
            p_swap = None
            if ok2:
                p_swap, _ = _load_aim3_preds(sw_out, truth_df)
            m = score_aim3_predictions(truth_df, p_orig, p_swap)
            m["ok"] = True
            m["elapsed_sec"] = round(dt1 + dt2, 2)
            out[sub] = m
    return {
        "benchmark": "agronomic-wgd-sentinel-panel/aim3",
        "solver": str(script_path),
        "train_dir": str(train_dir),
        "subsets": out,
    }


def _selftest() -> None:
    # 1. Wide-window spammer vs sharp prediction sanity
    assert _iou(1000, 1200, 1000, 1200) == 1.0
    assert _iou(1000, 1200, 0, 2500) < 0.10
    # 2. Swap antisymmetry gate check
    rng = np.random.default_rng(7)
    t = pd.DataFrame(
        {
            "variant_id": [f"v{i}" for i in range(40)],
            "effect_beta": rng.normal(size=40),
        }
    )
    t["effect_sign"] = np.where(t["effect_beta"] >= 0, 1, -1)
    p = t["effect_beta"].to_numpy()
    ok_res = score_aim3_predictions(t, p, -p)
    bad_res = score_aim3_predictions(t, p, p)
    assert ok_res["swap_gate_passed"] is True and bad_res["swap_gate_passed"] is False
    print("selftest PASS:", {"ok_swap": ok_res["swap_corr"], "bad_swap": bad_res["swap_corr"]})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["aim2", "aim3", "selftest"], required=True)
    ap.add_argument("--script", type=Path, default=None)
    ap.add_argument("--train-dir", type=Path, default=None)
    ap.add_argument("--timeout", type=int, default=420)
    ap.add_argument("--output-json", type=Path, default=None)
    args = ap.parse_args()

    if args.mode == "selftest":
        _selftest()
        return

    if args.script is None:
        ap.error("--script is required for aim2/aim3")

    if args.mode == "aim2":
        tdir = args.train_dir or AIM2_TRAIN_LEAKFREE
        res = validate_aim2_agronomic_sentinel(args.script, train_dir=tdir, timeout_sec=args.timeout)
    else:
        tdir = args.train_dir or AIM3_TRAIN_LEAKFREE
        res = validate_aim3_agronomic_sentinel(args.script, train_dir=tdir, timeout_sec=args.timeout)

    txt = json.dumps(res, indent=2)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(txt + "\n", encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
