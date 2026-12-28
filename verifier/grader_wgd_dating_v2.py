"""Upstream Plant WGD Event Dating & Phylogenetic Placement Verifier
(`plant-wgd-event-dating-v2`).

Enforces the 4 Cell-paper methodological gates (Chen, Almeida-Silva, Logghe,
Maere, Bonte & Van de Peer, "The rise of polyploids during environmental upheaval")
plus an anti-shortcut perturbation gate across 5 blind holdout plant genomes
(Sorghum bicolor, Zea mays, Glycine max, Solanum lycopersicum, Populus trichocarpa):

100-Point Rubric per Blind Species (equal 20% weight across 5 blind holdouts):
  - P1 (25 pts): Synteny-Supported Anchor Pairs F1 + 5-Class Dup Mode Macro-F1
                 [Hard Synteny Support Gate: claimed WGD peaks lacking verified
                  collinear anchor blocks are penalized x0.35]
  - P2 (25 pts): Rate-Adjusted Mixed Ks & Absolute WGD Dating Accuracy
                 [30% pair Ks Spearman rho + 70% curated literature Mya range accuracy]
  - P3 (25 pts): Phylogenetic Placement & Topological Consistency Gate
                 [SHARED_WGD vs LINEAGE_SPECIFIC_WGD with explicit penalties if a
                  shared WGD is placed after divergence or species-specific before]
  - P4 (15 pts): L-Shaped SSD Background + Adjusted-AIC Peak Significance (50%)
                 & Dosage-Balance Protein-Complex Ohnolog AUROC (50%)
  - P5 (10 pts + Hard Gate x0.25): Codon-Shuffle & Gene-Order Anti-Shortcut Gate
                 + Static AST Audit
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from verifier.ast_audit import audit_script_ast

DUP_MODES = ["WGD_OHNOLOG", "TANDEM_SSD", "PROXIMAL_SSD", "DISPERSED_SSD", "SINGLETON"]
DOSAGE_ZONES = ["LOCKED", "PARTIAL", "RELAXED"]
BLIND_SPECIES = (
    "sorghum_bicolor",
    "zea_mays",
    "glycine_max",
    "solanum_lycopersicum",
    "populus_trichocarpa",
)


def _auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diffs = pos[:, None] - neg[None, :]
    return float((np.sum(diffs > 0) + 0.5 * np.sum(diffs == 0)) / (len(pos) * len(neg)))


def _macro_f1(y_true: list[str], y_pred: list[str], classes: list[str]) -> tuple[float, dict[str, float]]:
    per_cls: dict[str, float] = {}
    for c in classes:
        tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == c and yp == c)
        fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt != c and yp == c)
        fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == c and yp != c)
        per_cls[c] = round(float((2 * tp) / max(2 * tp + fp + fn, 1)), 4)
    return round(float(np.mean(list(per_cls.values()))), 4), per_cls


def _run_solver(
    script_path: Path,
    train_dir: Path,
    test_dir: Path,
    out_dir: Path,
    timeout_sec: int,
) -> tuple[bool, str, float]:
    t0 = time.perf_counter()
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "OMP_NUM_THREADS": "2",
    }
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
        return False, f"rc={proc.returncode}: {(proc.stderr or proc.stdout)[-400:]}", dt
    return True, "", dt


def _within_breadth_locked_vs_relaxed_auroc(
    truth_df: pd.DataFrame,
    scores: np.ndarray,
    n_bins: int = 5,
) -> float:
    """Weighted mean LOCKED-vs-RELAXED AUROC within gene_expr_breadth bins."""
    mask = truth_df["dosage_zone"].isin(("LOCKED", "RELAXED")).to_numpy()
    if int(np.sum(mask)) < 4:
        return 0.5
    sub_y = (truth_df.loc[mask, "dosage_zone"].astype(str).to_numpy() == "LOCKED").astype(int)
    sub_s = scores[mask]
    sub_b = truth_df.loc[mask, "gene_expr_breadth"].to_numpy(dtype=float)

    if len(set(sub_y.tolist())) < 2:
        return 0.5

    qs = np.unique(np.quantile(sub_b, np.linspace(0.0, 1.0, n_bins + 1)))
    if len(qs) <= 2:
        return _auroc(sub_y, sub_s)

    weighted_num = 0.0
    weighted_den = 0.0
    for i in range(len(qs) - 1):
        lo, hi = qs[i], qs[i + 1]
        if i == len(qs) - 2:
            bmask = (sub_b >= lo) & (sub_b <= hi)
        else:
            bmask = (sub_b >= lo) & (sub_b < hi)
        yb = sub_y[bmask]
        if len(yb) >= 4 and len(set(yb.tolist())) == 2:
            w = float(len(yb))
            weighted_num += w * _auroc(yb, sub_s[bmask])
            weighted_den += w
    if weighted_den <= 0.0:
        return _auroc(sub_y, sub_s)
    return float(weighted_num / weighted_den)


def _score_cell_dosage_3class(
    truth_df: pd.DataFrame,
    pred_df: pd.DataFrame,
) -> dict[str, Any]:
    """Score Aim 1 B1 Gene x Cell-type LOCKED / PARTIAL / RELAXED 3-class predictions."""
    flags: list[str] = []
    has_masked_col = "is_complex_masked" in truth_df.columns
    req_cols = {"gene_id", "metacell_id", "pred_zone", "prob_locked", "prob_partial", "prob_relaxed"}
    if pred_df.empty or not req_cols.issubset(set(pred_df.columns)):
        return {
            "cell_dosage_macro_f1": 0.0,
            "unannotated_complex_macro_f1": 0.0 if has_masked_col else None,
            "within_breadth_locked_vs_relaxed_auroc": 0.5,
            "cell_3class_score": 0.0,
            "cell_dosage_per_class_f1": {c: 0.0 for c in DOSAGE_ZONES},
            "flags": ["INVALID_CELL_DOSAGE_SCHEMA"],
        }

    pred_dedup = pred_df.drop_duplicates(subset=["gene_id", "metacell_id"], keep="last").copy()
    pred_dedup["gene_id"] = pred_dedup["gene_id"].astype(str)
    pred_dedup["metacell_id"] = pred_dedup["metacell_id"].astype(str)

    keep_cols = ["gene_id", "metacell_id", "dosage_zone", "gene_expr_breadth"]
    if has_masked_col:
        keep_cols.append("is_complex_masked")
    if "in_complex" in truth_df.columns:
        keep_cols.append("in_complex")
    truth_keyed = truth_df[keep_cols].copy()
    truth_keyed["gene_id"] = truth_keyed["gene_id"].astype(str)
    truth_keyed["metacell_id"] = truth_keyed["metacell_id"].astype(str)

    merged = truth_keyed.merge(
        pred_dedup[["gene_id", "metacell_id", "pred_zone", "prob_locked", "prob_partial", "prob_relaxed"]],
        on=["gene_id", "metacell_id"],
        how="left",
    )
    y_true = merged["dosage_zone"].astype(str).tolist()
    y_pred = merged["pred_zone"].fillna("MISSING").astype(str).tolist()
    prob_l = pd.to_numeric(merged["prob_locked"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    prob_r = pd.to_numeric(merged["prob_relaxed"], errors="coerce").fillna(0.0).to_numpy(dtype=float)

    # Anti-constant prediction gate
    unique_preds = {p for p in y_pred if p in DOSAGE_ZONES}
    if len(unique_preds) <= 1 or (np.std(prob_l) < 1e-6 and np.std(prob_r) < 1e-6):
        flags.append("CONSTANT_CELL_DOSAGE_PREDICTION")
        return {
            "cell_dosage_macro_f1": 0.0,
            "unannotated_complex_macro_f1": 0.0 if has_masked_col else None,
            "within_breadth_locked_vs_relaxed_auroc": 0.5,
            "cell_3class_score": 0.0,
            "cell_dosage_per_class_f1": {c: 0.0 for c in DOSAGE_ZONES},
            "flags": flags,
        }

    macro_f1, per_cls = _macro_f1(y_true, y_pred, DOSAGE_ZONES)
    # Contrast score for LOCKED vs RELAXED
    lr_scores = prob_l - prob_r
    wb_auroc = _within_breadth_locked_vs_relaxed_auroc(merged, lr_scores)

    unannotated_macro_f1: float | None = None
    if has_masked_col:
        work = merged.sort_values(["gene_id", "metacell_id"]).reset_index(drop=True)
        is_masked = pd.to_numeric(work["is_complex_masked"], errors="coerce").fillna(0).to_numpy(dtype=int) == 1
        masked_df = work[is_masked]
        if "in_complex" in work.columns:
            in_cplx = pd.to_numeric(work["in_complex"], errors="coerce").fillna(0).to_numpy(dtype=int)
            non_cplx_df = work[(in_cplx == 0) & (~is_masked)]
        else:
            non_cplx_df = work[~is_masked]

        target_nc = len(masked_df)
        if len(non_cplx_df) > target_nc and target_nc > 0:
            srng = np.random.default_rng(202612)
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
            unann_df = pd.concat([masked_df] + parts, ignore_index=True)
        else:
            unann_df = pd.concat([masked_df, non_cplx_df], ignore_index=True)

        if len(unann_df) == 0:
            unannotated_macro_f1 = 0.0
        else:
            u_true = unann_df["dosage_zone"].astype(str).tolist()
            u_pred = unann_df["pred_zone"].fillna("MISSING").astype(str).tolist()
            present_classes = [c for c in DOSAGE_ZONES if c in set(u_true)]
            if present_classes:
                unannotated_macro_f1, _ = _macro_f1(u_true, u_pred, present_classes)
            else:
                unannotated_macro_f1 = 0.0

        cell_score = float(
            np.clip(
                0.45 * max(0.0, (macro_f1 - 0.33) / 0.45)
                + 0.35 * max(0.0, (unannotated_macro_f1 - 0.33) / 0.45)
                + 0.20 * max(0.0, (wb_auroc - 0.50) / 0.40),
                0.0,
                1.0,
            )
        )
    else:
        cell_score = float(
            np.clip(
                0.65 * max(0.0, (macro_f1 - 0.33) / 0.45)
                + 0.35 * max(0.0, (wb_auroc - 0.50) / 0.40),
                0.0,
                1.0,
            )
        )

    return {
        "cell_dosage_macro_f1": round(float(macro_f1), 4),
        "unannotated_complex_macro_f1": (
            round(float(unannotated_macro_f1), 4) if unannotated_macro_f1 is not None else None
        ),
        "within_breadth_locked_vs_relaxed_auroc": round(float(wb_auroc), 4),
        "cell_3class_score": round(cell_score, 4),
        "cell_dosage_per_class_f1": per_cls,
        "flags": flags,
    }


def _perturb_cds_and_gene_order(src_dir: Path, dst_dir: Path, seed: int = 202612) -> None:
    """Shuffle nucleotide codons inside CDS sequences, permute gene_order per chromosome,
    and (when present) shuffle metacell columns of scrna_metacells.parquet.

    Preserves CDS length, GC content, chromosome gene counts, per-gene expression
    distributions, and context JSON, while destroying homology, Ks peaks, collinear
    synteny blocks, and metacell-specific expression assignments.
    """
    shutil.copytree(src_dir, dst_dir)
    rng = np.random.default_rng(seed)

    # 1. Shuffle codons in cds_sequences.fa
    src_fa = src_dir / "cds_sequences.fa"
    out_lines: list[str] = []
    for line in src_fa.read_text(encoding="utf-8").splitlines():
        if line.startswith(">"):
            out_lines.append(line)
        else:
            s = line.strip()
            n3 = (len(s) // 3) * 3
            codons = [s[i : i + 3] for i in range(0, n3, 3)]
            rng.shuffle(codons)
            out_lines.append("".join(codons) + s[n3:])
    (dst_dir / "cds_sequences.fa").write_text("\n".join(out_lines) + "\n", encoding="utf-8")

    # 2. Permute gene_order within each chromosome in genes.parquet
    genes_df = pd.read_parquet(dst_dir / "genes.parquet")
    new_orders = genes_df["gene_order"].to_numpy(copy=True)
    for _, idx in genes_df.groupby("chrom").groups.items():
        arr = new_orders[idx].copy()
        rng.shuffle(arr)
        new_orders[idx] = arr
    genes_df["gene_order"] = new_orders
    genes_df.to_parquet(dst_dir / "genes.parquet", index=False)

    # 3. Permute metacell column values independently across genes if scrna_metacells.parquet exists
    scrna_p = dst_dir / "scrna_metacells.parquet"
    if scrna_p.exists():
        rna_df = pd.read_parquet(scrna_p)
        mc_cols = [c for c in rna_df.columns if c != "gene_id"]
        if len(mc_cols) >= 2:
            mat = rna_df[mc_cols].to_numpy(copy=True)
            perm = rng.permutation(len(mc_cols))
            while np.all(perm == np.arange(len(mc_cols))):
                perm = rng.permutation(len(mc_cols))
            rna_df[mc_cols] = mat[:, perm]
            rna_df.to_parquet(scrna_p, index=False)


def _verify_collinear_synteny_support(
    pred_pairs: pd.DataFrame,
    genes_df: pd.DataFrame,
    min_chain_len: int = 4,
    max_gap: int = 40,
) -> tuple[set[tuple[str, str]], int]:
    """Independently verify which predicted pairs belong to real collinear synteny blocks."""
    if pred_pairs.empty:
        return set(), 0

    g_chr = dict(zip(genes_df["gene_id"].astype(str), genes_df["chrom"].astype(str)))
    g_ord = dict(zip(genes_df["gene_id"].astype(str), genes_df["gene_order"].astype(int)))

    by_chrpair: dict[tuple[str, str], list[tuple[int, int, str, str]]] = defaultdict(list)
    seen: set[tuple[str, str]] = set()
    for _, r in pred_pairs.iterrows():
        ga, gb = str(r["gene_a"]), str(r["gene_b"])
        if ga == gb or ga not in g_chr or gb not in g_chr:
            continue
        key = (min(ga, gb), max(ga, gb))
        if key in seen:
            continue
        seen.add(key)
        ca, cb = g_chr[ga], g_chr[gb]
        oa, ob = g_ord[ga], g_ord[gb]
        if ca == cb and abs(oa - ob) <= 15:
            continue  # Exclude tandem/proximal SSD pairs from synteny support
        if ca <= cb:
            by_chrpair[(ca, cb)].append((oa, ob, ga, gb))
        else:
            by_chrpair[(cb, ca)].append((ob, oa, gb, ga))

    verified_pairs: set[tuple[str, str]] = set()
    n_blocks = 0
    for _, pts in by_chrpair.items():
        if len(pts) < min_chain_len:
            continue
        pts.sort()
        n = len(pts)
        for orient in (1, -1):
            dp = [1] * n
            parent = [-1] * n
            for a in range(n):
                xa, ya, _, _ = pts[a]
                for b in range(a - 1, -1, -1):
                    xb, yb, _, _ = pts[b]
                    dx = xa - xb
                    if dx > max_gap:
                        break
                    if dx <= 0:
                        continue
                    dy = (ya - yb) * orient
                    if 1 <= dy <= max_gap:
                        if dp[b] + 1 > dp[a]:
                            dp[a] = dp[b] + 1
                            parent[a] = b
            used = [False] * n
            for end_idx in sorted(range(n), key=lambda i: dp[i], reverse=True):
                if dp[end_idx] < min_chain_len or used[end_idx]:
                    continue
                chain = []
                cur = end_idx
                while cur != -1 and not used[cur]:
                    chain.append(cur)
                    cur = parent[cur]
                if len(chain) >= min_chain_len:
                    n_blocks += 1
                    for idx in chain:
                        used[idx] = True
                        _, _, ga, gb = pts[idx]
                        verified_pairs.add((min(ga, gb), max(ga, gb)))

    return verified_pairs, n_blocks


def _score_events_dating_and_topology(
    events_pred_doc: dict[str, Any],
    events_truth_doc: dict[str, Any],
    verified_pairs: set[tuple[str, str]],
    pred_pairs: pd.DataFrame,
) -> dict[str, Any]:
    """Score P2 (absolute dating), P3 (phylogenetic placement & topology gate),
    synteny support of claimed events, and P4 (L-shaped SSD + delta-AIC).
    """
    flags: list[str] = []
    pred_events_all = events_pred_doc.get("events", [])
    sig_events = [e for e in pred_events_all if bool(e.get("is_significant", True))]
    truth_events = events_truth_doc["events"]
    sis_div = events_truth_doc["sister_divergence_mya"]
    sis_min, sis_med, sis_max = float(sis_div["min"]), float(sis_div["median"]), float(sis_div["max"])
    has_lin_wgd = bool(events_truth_doc.get("has_lineage_specific_wgd", True))

    # Build ks lookup for verified collinear pairs
    verified_ks: list[float] = []
    if not pred_pairs.empty and verified_pairs:
        for _, r in pred_pairs.iterrows():
            ga, gb = str(r["gene_a"]), str(r["gene_b"])
            if (min(ga, gb), max(ga, gb)) in verified_pairs:
                verified_ks.append(float(r.get("pred_ks", 1.0)))
    verified_ks_arr = np.array(verified_ks, dtype=float)

    # Check synteny support per claimed significant event
    unsupported_events = 0
    for ev in sig_events:
        ks_pk = float(ev.get("ks_peak", -1.0))
        tol = max(0.30, 0.55 * max(ks_pk, 0.1))
        n_near = int(np.sum(np.abs(verified_ks_arr - ks_pk) <= tol)) if len(verified_ks_arr) else 0
        if n_near < 15 or int(ev.get("synteny_blocks", 0)) < 2:
            unsupported_events += 1

    # Greedy 1-to-1 matching of truth events to predicted significant events by Mya proximity
    used_pred: set[int] = set()
    dating_num = 0.0
    dating_den = 0.0
    topo_num = 0.0
    topo_den = 0.0
    topo_penalty = 0.0
    matched_details: list[dict[str, Any]] = []

    for tev in truth_events:
        w = 1.0 if tev.get("is_primary", True) else 0.5
        dating_den += w
        topo_den += w
        t_min, t_cen, t_max = float(tev["mya_min"]), float(tev["mya_center"]), float(tev["mya_max"])
        t_place = str(tev["placement"])

        best_idx = -1
        best_err = 1e9
        for pi, pev in enumerate(sig_events):
            if pi in used_pred:
                continue
            p_mya = float(pev.get("estimated_mya", -999.0))
            if p_mya <= 0:
                continue
            err = abs(p_mya - t_cen) / max(t_cen, 10.0)
            if err < best_err:
                best_err = err
                best_idx = pi

        if best_idx == -1:
            matched_details.append({"truth": tev["event_name"], "matched": False})
            continue

        used_pred.add(best_idx)
        pev = sig_events[best_idx]
        p_mya = float(pev.get("estimated_mya", 0.0))
        p_place = str(pev.get("placement", ""))

        # Absolute Mya dating score
        if t_min <= p_mya <= t_max:
            d_score = 1.0
        else:
            dist = min(abs(p_mya - t_min), abs(p_mya - t_max))
            scale = max(12.0, 0.35 * t_cen)
            d_score = float(math.exp(-dist / scale))
        dating_num += w * d_score

        # Phylogenetic placement & topological consistency gate
        if p_place == t_place:
            topo_num += w * 1.0
        else:
            if t_place == "SHARED_WGD" and p_place == "LINEAGE_SPECIFIC_WGD":
                topo_penalty += 0.35
                flags.append(f"TOPOLOGY_INVERSION_SHARED_AFTER_DIV:{tev['event_name']}")
            elif t_place == "LINEAGE_SPECIFIC_WGD" and p_place == "SHARED_WGD":
                topo_penalty += 0.35
                flags.append(f"TOPOLOGY_INVERSION_SPECIFIC_BEFORE_DIV:{tev['event_name']}")

        # Additional numeric boundary check against sister divergence
        if t_place == "SHARED_WGD" and p_mya < sis_min * 0.85:
            topo_penalty += 0.20
            flags.append(f"MYA_INVERSION_SHARED_AFTER_DIV:{tev['event_name']}")
        if t_place == "LINEAGE_SPECIFIC_WGD" and p_mya > sis_max * 1.15:
            topo_penalty += 0.20
            flags.append(f"MYA_INVERSION_SPECIFIC_BEFORE_DIV:{tev['event_name']}")

        matched_details.append(
            {
                "truth": tev["event_name"],
                "truth_mya": [t_min, t_cen, t_max],
                "pred_mya": round(p_mya, 2),
                "truth_placement": t_place,
                "pred_placement": p_place,
                "dating_score": round(d_score, 4),
            }
        )

    # Spurious extra significant events
    extra_events = max(0, len(sig_events) - len(truth_events))
    dating_raw = (dating_num / max(dating_den, 1e-9)) - 0.15 * extra_events
    dating_acc = float(np.clip(dating_raw, 0.0, 1.0))

    # Self-consistency of placement vs sister_divergence_mya + false lineage-specific WGD check
    for pev in sig_events:
        p_mya = float(pev.get("estimated_mya", 0.0))
        p_place = str(pev.get("placement", ""))
        if p_place == "LINEAGE_SPECIFIC_WGD" and p_mya > sis_max * 1.15:
            topo_penalty += 0.20
            flags.append("SELF_INCONSISTENT_TOPOLOGY")
        elif p_place == "SHARED_WGD" and p_mya < sis_min * 0.85:
            topo_penalty += 0.20
            flags.append("SELF_INCONSISTENT_TOPOLOGY")

    if not has_lin_wgd:
        false_lin = [
            e for e in sig_events
            if str(e.get("placement", "")) == "LINEAGE_SPECIFIC_WGD"
            or float(e.get("estimated_mya", 999.0)) < sis_min * 0.90
        ]
        if false_lin:
            topo_penalty += 0.40
            flags.append("FALSE_LINEAGE_SPECIFIC_WGD")

    topo_score = float(np.clip((topo_num / max(topo_den, 1e-9)) - topo_penalty, 0.0, 1.0))

    # P4 sub-score: L-shaped SSD background + adjusted-AIC peak significance
    ssd_mod = events_pred_doc.get("ssd_background_model", {})
    lam = float(ssd_mod.get("lambda_decay", 0.0))
    daic_tot = float(ssd_mod.get("delta_aic_vs_ssd_only", 0.0))
    ssd_rej = bool(ssd_mod.get("ssd_only_rejected", False))
    ssd_score = 0.0
    if lam > 0.05:
        ssd_score += 0.25
    if daic_tot >= 10.0 and ssd_rej:
        ssd_score += 0.50
    if sig_events and all(float(e.get("delta_aic", 0.0)) >= 10.0 for e in sig_events):
        ssd_score += 0.25
    # Penalize false young SSD-background peak (Ks < 0.08)
    if any(float(e.get("ks_peak", 1.0)) < 0.08 for e in sig_events):
        ssd_score = max(0.0, ssd_score - 0.50)
        flags.append("FALSE_SSD_BACKGROUND_PEAK")

    # Sanity check substitution rate
    rate = float(events_pred_doc.get("focal_substitution_rate_per_mya", 0.0))
    if not (0.0005 <= rate <= 0.03):
        dating_acc *= 0.80
        flags.append("IMPLAUSIBLE_SUBSTITUTION_RATE")

    return {
        "dating_accuracy": round(dating_acc, 4),
        "topology_score": round(topo_score, 4),
        "ssd_aic_score": round(float(np.clip(ssd_score, 0.0, 1.0)), 4),
        "unsupported_events": unsupported_events,
        "n_sig_events": len(sig_events),
        "delta_aic_vs_ssd_only": round(daic_tot, 2),
        "ssd_only_rejected": ssd_rej,
        "focal_rate_per_mya": round(rate, 6),
        "matched_events": matched_details,
        "flags": sorted(set(flags)),
    }


def _within_breadth_zone_gap(
    df: pd.DataFrame,
    zone_col: str,
    values: np.ndarray,
    n_bins: int = 5,
) -> float:
    """Weighted mean (mean(LOCKED) - mean(RELAXED)) across gene_expr_breadth bins."""
    z = df[zone_col].astype(str).to_numpy()
    mask = (z == "LOCKED") | (z == "RELAXED")
    if int(np.sum(mask)) < 4:
        return 0.0
    if "gene_expr_breadth" in df.columns:
        b = pd.to_numeric(df["gene_expr_breadth"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    else:
        b = np.zeros(len(df), dtype=float)
    z_m, v_m, b_m = z[mask], values[mask], b[mask]
    if not (np.any(z_m == "LOCKED") and np.any(z_m == "RELAXED")):
        return 0.0
    qs = np.unique(np.quantile(b_m, np.linspace(0.0, 1.0, n_bins + 1)))
    if len(qs) <= 2:
        return float(np.mean(v_m[z_m == "LOCKED"]) - np.mean(v_m[z_m == "RELAXED"]))
    num = 0.0
    den = 0.0
    for i in range(len(qs) - 1):
        lo, hi = qs[i], qs[i + 1]
        bmask = (b_m >= lo) & (b_m <= hi) if i == len(qs) - 2 else (b_m >= lo) & (b_m < hi)
        zb = z_m[bmask]
        if int(np.sum(zb == "LOCKED")) >= 2 and int(np.sum(zb == "RELAXED")) >= 2:
            vb = v_m[bmask]
            w = float(len(zb))
            num += w * float(np.mean(vb[zb == "LOCKED"]) - np.mean(vb[zb == "RELAXED"]))
            den += w
    if den <= 0.0:
        return float(np.mean(v_m[z_m == "LOCKED"]) - np.mean(v_m[z_m == "RELAXED"]))
    return float(num / den)


def _compute_top_k_coexpr_tightness(
    scrna_df: pd.DataFrame,
    query_genes: list[str],
    top_k: int = 10,
) -> dict[str, float]:
    """Mean Pearson correlation of each query gene to its top-k co-expressed partners across metacells."""
    if scrna_df.empty or not query_genes:
        return {}
    mc_cols = [c for c in scrna_df.columns if c != "gene_id"]
    if len(mc_cols) < 3:
        return {}
    gids = scrna_df["gene_id"].astype(str).tolist()
    gid_to_idx = {g: i for i, g in enumerate(gids)}
    mat = scrna_df[mc_cols].to_numpy(dtype=np.float32)
    mat = np.nan_to_num(mat, nan=0.0, posinf=0.0, neginf=0.0)
    mu = mat.mean(axis=1, keepdims=True)
    xc = mat - mu
    norms = np.linalg.norm(xc, axis=1, keepdims=True)
    valid_mask = (norms[:, 0] > 1e-6)
    xn = np.zeros_like(xc, dtype=np.float32)
    xn[valid_mask] = xc[valid_mask] / norms[valid_mask]

    q_pairs = [(g, gid_to_idx[g]) for g in sorted(set(query_genes)) if g in gid_to_idx]
    if not q_pairs:
        return {}
    q_idx = np.array([i for _, i in q_pairs], dtype=np.int32)
    # Chunked BLAS matmul keeps memory tiny even on 35k-gene genomes
    out: dict[str, float] = {}
    n_all = xn.shape[0]
    k_eff = min(top_k, max(1, n_all - 1))
    chunk = 512
    for start in range(0, len(q_idx), chunk):
        sub_i = q_idx[start : start + chunk]
        corr = xn[sub_i] @ xn.T  # (b, n_all)
        # Exclude self-correlation
        for bi, gi in enumerate(sub_i):
            corr[bi, gi] = -2.0
        if k_eff < n_all:
            top_vals = np.partition(corr, n_all - k_eff, axis=1)[:, -k_eff:]
        else:
            top_vals = corr
        top_vals = np.where(top_vals < -1.0, 0.0, top_vals)
        means = top_vals.mean(axis=1)
        for bi, mval in enumerate(means):
            out[q_pairs[start + bi][0]] = float(mval) if valid_mask[sub_i[bi]] else 0.0
    return out


def _score_downstream_coregulation_response(
    truth_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    scrna_df: pd.DataFrame | None = None,
    complex_prior_df: pd.DataFrame | None = None,
    evo_priors_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Verify predicted LOCKED vs RELAXED labels capture real downstream co-regulation tightening
    (single-cell top-k co-expression tightness + ancient phylostratum enrichment), calibrated so:
      - Exact Oracle predictions score 1.0000
      - Constant / degenerate / missing LOCKED or RELAXED / inverted predictions score 0.0000
    """
    req_cols = {"gene_id", "metacell_id", "pred_zone", "prob_locked", "prob_partial", "prob_relaxed"}
    if pred_df.empty or truth_df.empty or not req_cols.issubset(set(pred_df.columns)):
        return {
            "downstream_coreg_score": 0.0,
            "coreg_tightness_gap_ratio": 0.0,
            "coreg_lr_within_breadth_auroc": 0.5,
            "coreg_ancient_gap_ratio": None,
            "coreg_flags": ["DEGENERATE_COREG_RESPONSE"],
        }

    pred_d = pred_df.drop_duplicates(subset=["gene_id", "metacell_id"], keep="last").copy()
    pred_d["gene_id"] = pred_d["gene_id"].astype(str)
    pred_d["metacell_id"] = pred_d["metacell_id"].astype(str)
    keep_cols = ["gene_id", "metacell_id", "dosage_zone"]
    if "gene_expr_breadth" in truth_df.columns:
        keep_cols.append("gene_expr_breadth")
    tk = truth_df[keep_cols].copy()
    tk["gene_id"] = tk["gene_id"].astype(str)
    tk["metacell_id"] = tk["metacell_id"].astype(str)
    if "gene_expr_breadth" not in tk.columns:
        tk["gene_expr_breadth"] = 0.0

    merged = tk.merge(
        pred_d[["gene_id", "metacell_id", "pred_zone", "prob_locked", "prob_relaxed"]],
        on=["gene_id", "metacell_id"],
        how="left",
    )
    merged["pred_zone"] = merged["pred_zone"].fillna("MISSING").astype(str)
    pl = pd.to_numeric(merged["prob_locked"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    pr = pd.to_numeric(merged["prob_relaxed"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    lr_diff = pl - pr

    pred_zones_set = {z for z in merged["pred_zone"].tolist() if z in DOSAGE_ZONES}
    n_pred_l = int((merged["pred_zone"] == "LOCKED").sum())
    n_pred_r = int((merged["pred_zone"] == "RELAXED").sum())
    if len(pred_zones_set) <= 1 or n_pred_l == 0 or n_pred_r == 0 or float(np.std(lr_diff)) < 1e-6:
        return {
            "downstream_coreg_score": 0.0,
            "coreg_tightness_gap_ratio": 0.0,
            "coreg_lr_within_breadth_auroc": 0.5,
            "coreg_ancient_gap_ratio": None,
            "coreg_flags": ["DEGENERATE_COREG_RESPONSE"],
        }

    # 1. Within-breadth LOCKED-vs-RELAXED ranking alignment (Oracle=1.0, random=0.0, inverted=0.0)
    lr_auc = _within_breadth_locked_vs_relaxed_auroc(merged, lr_diff)
    lr_match_score = float(np.clip((lr_auc - 0.50) / 0.50, 0.0, 1.0))

    # 2. Real single-cell co-expression tightness gap ratio (within breadth bins)
    tight_ratio = lr_match_score
    if scrna_df is not None and not scrna_df.empty:
        q_genes = merged["gene_id"].unique().tolist()
        tmap = _compute_top_k_coexpr_tightness(scrna_df, q_genes, top_k=10)
        if tmap:
            tvec = merged["gene_id"].map(tmap).fillna(0.0).to_numpy(dtype=float)
            true_gap = _within_breadth_zone_gap(merged, "dosage_zone", tvec)
            pred_gap = _within_breadth_zone_gap(merged, "pred_zone", tvec)
            if true_gap > 1e-6:
                tight_ratio = float(np.clip(pred_gap / true_gap, 0.0, 1.0))
            elif true_gap < -1e-6:
                tight_ratio = float(np.clip(pred_gap / true_gap, 0.0, 1.0))

    # 3. Ancient phylostratum (tier <= 1) enrichment gap ratio when evolutionary_priors provided
    anc_ratio: float | None = None
    if evo_priors_df is not None and not evo_priors_df.empty and "phylostratum_tier" in evo_priors_df.columns:
        ep_map = dict(
            zip(
                evo_priors_df["gene_id"].astype(str),
                (pd.to_numeric(evo_priors_df["phylostratum_tier"], errors="coerce").fillna(4) <= 1).astype(float),
            )
        )
        avec = merged["gene_id"].map(ep_map).fillna(0.0).to_numpy(dtype=float)
        true_agap = _within_breadth_zone_gap(merged, "dosage_zone", avec)
        pred_agap = _within_breadth_zone_gap(merged, "pred_zone", avec)
        if abs(true_agap) > 1e-6:
            anc_ratio = float(np.clip(pred_agap / true_agap, 0.0, 1.0))

    if anc_ratio is not None:
        score = float(np.clip(0.50 * tight_ratio + 0.30 * lr_match_score + 0.20 * anc_ratio, 0.0, 1.0))
    else:
        score = float(np.clip(0.60 * tight_ratio + 0.40 * lr_match_score, 0.0, 1.0))

    return {
        "downstream_coreg_score": round(score, 4),
        "coreg_tightness_gap_ratio": round(tight_ratio, 4),
        "coreg_lr_within_breadth_auroc": round(float(lr_auc), 4),
        "coreg_ancient_gap_ratio": round(anc_ratio, 4) if anc_ratio is not None else None,
        "coreg_flags": [],
    }


def grade_single_species_wgd_v2(
    script_path: Path,
    train_dir: Path,
    blind_dir: Path,
    truth_dir: Path,
    timeout_sec: int = 120,
    run_anti_shortcut_probe: bool = True,
    scoring_version: str = "s3",
) -> dict[str, Any]:
    if scoring_version not in ("s3", "s4"):
        raise ValueError(f"Unsupported scoring_version={scoring_version!r}; expected 's3' or 's4'")
    ast_res = audit_script_ast(script_path.read_text(encoding="utf-8"))
    if ast_res["hard_violations"]:
        return {"reward": 0.0, "score_100": 0.0, "error": f"AST_BLOCKED: {ast_res['hard_violations']}"}

    truth_genes = pd.read_parquet(truth_dir / "gene_truth.parquet")
    truth_pairs = pd.read_parquet(truth_dir / "wgd_pairs_truth.parquet")
    truth_events = json.loads((truth_dir / "wgd_events_truth.json").read_text(encoding="utf-8"))
    blind_genes = pd.read_parquet(blind_dir / "genes.parquet")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        out_dir = tmp_p / "out"
        ok, err, dt = _run_solver(script_path, train_dir, blind_dir, out_dir, timeout_sec)
        pg_p = out_dir / "gene_predictions.parquet"
        pp_p = out_dir / "wgd_pair_predictions.parquet"
        ev_p = out_dir / "wgd_events_predictions.json"
        if not ok or not pg_p.exists() or not pp_p.exists() or not ev_p.exists():
            return {
                "reward": 0.0,
                "score_100": 0.0,
                "error": err or "missing required output files (gene_predictions.parquet / wgd_pair_predictions.parquet / wgd_events_predictions.json)",
                "duration_sec": round(dt, 3),
            }

        pred_genes = pd.read_parquet(pg_p)
        pred_pairs = pd.read_parquet(pp_p)
        pred_events_doc = json.loads(ev_p.read_text(encoding="utf-8"))

        # --- P1: Synteny-Supported Anchor Pairs F1 + Dup-Mode Macro-F1 + Hard Synteny Gate ---
        pg_map = dict(zip(pred_genes["gene_id"].astype(str), pred_genes["pred_dup_mode"].astype(str)))
        pd_map = dict(zip(pred_genes["gene_id"].astype(str), pred_genes["dosage_retention_score"].astype(float)))
        gids = truth_genes["gene_id"].astype(str).tolist()
        macro_f1, per_cls_f1 = _macro_f1(
            truth_genes["dup_mode"].astype(str).tolist(),
            [pg_map.get(g, "SINGLETON") for g in gids],
            DUP_MODES,
        )

        truth_pair_map: dict[tuple[str, str], float] = {}
        for _, r in truth_pairs.iterrows():
            ga, gb = str(r["gene_a"]), str(r["gene_b"])
            truth_pair_map[(min(ga, gb), max(ga, gb))] = float(r["ks"])

        pred_pair_map: dict[tuple[str, str], float] = {}
        if not pred_pairs.empty:
            for _, r in pred_pairs.iterrows():
                ga, gb = str(r["gene_a"]), str(r["gene_b"])
                if ga != gb:
                    pred_pair_map[(min(ga, gb), max(ga, gb))] = float(r.get("pred_ks", 1.0))

        matched_keys = set(truth_pair_map) & set(pred_pair_map)
        pair_prec = len(matched_keys) / max(len(pred_pair_map), 1)
        pair_rec = len(matched_keys) / max(len(truth_pair_map), 1)
        pair_f1 = (2 * pair_prec * pair_rec) / max(pair_prec + pair_rec, 1e-9)

        verified_pairs, n_verified_blocks = _verify_collinear_synteny_support(pred_pairs, blind_genes)
        verified_frac = len(verified_pairs) / max(len(pred_pair_map), 1)
        truth_verified_pairs, _ = _verify_collinear_synteny_support(truth_pairs, blind_genes)
        oracle_vfrac = len(truth_verified_pairs) / max(len(truth_pair_map), 1) if len(truth_pair_map) > 0 else 1.0
        synteny_vfrac_thresh = min(0.50, 0.75 * oracle_vfrac) if len(truth_pair_map) > 0 else 0.50

        # Pair Ks Spearman
        ks_spearman = 0.0
        if len(matched_keys) >= 5:
            t_ks = np.array([truth_pair_map[k] for k in matched_keys], dtype=float)
            p_ks = np.array([pred_pair_map[k] for k in matched_keys], dtype=float)
            if np.std(t_ks) > 1e-6 and np.std(p_ks) > 1e-6:
                res = spearmanr(t_ks, p_ks)
                ks_spearman = float(res.statistic) if np.isfinite(res.statistic) else 0.0

        # Events dating, topology, synteny-event support, SSD-AIC
        ev_metrics = _score_events_dating_and_topology(pred_events_doc, truth_events, verified_pairs, pred_pairs)
        flags = list(ev_metrics["flags"])

        # Dosage-balance AUROC
        wgd_sub = truth_genes[truth_genes["dup_mode"] == "WGD_OHNOLOG"]
        y_cplx = wgd_sub["in_protein_complex"].to_numpy(dtype=int)
        s_cplx = np.array([pd_map.get(str(g), 0.5) for g in wgd_sub["gene_id"]], dtype=float)
        dosage_auroc = _auroc(y_cplx, s_cplx) if len(set(y_cplx.tolist())) == 2 else 0.5

        # Optional Aim 1 B1: Gene x Cell-type LOCKED / PARTIAL / RELAXED 3-class scoring
        cell_truth_p = truth_dir / "cell_dosage_truth.parquet"
        has_cell_3class = cell_truth_p.exists()
        cell_pred_p = out_dir / "cell_dosage_predictions.parquet"
        emitted_cell_preds = False
        cell_pred_df: pd.DataFrame | None = None
        cell_metrics: dict[str, Any] = {
            "cell_dosage_macro_f1": None,
            "unannotated_complex_macro_f1": None,
            "within_breadth_locked_vs_relaxed_auroc": None,
            "cell_3class_score": 0.0,
            "cell_mc_shuffle_delta": None,
            "downstream_coreg_score": None,
            "coreg_tightness_gap_ratio": None,
            "coreg_lr_within_breadth_auroc": None,
            "coreg_ancient_gap_ratio": None,
        }
        if has_cell_3class:
            cell_truth_df = pd.read_parquet(cell_truth_p)
            has_masked_col = "is_complex_masked" in cell_truth_df.columns
            if cell_pred_p.exists():
                emitted_cell_preds = True
                try:
                    cell_pred_df = pd.read_parquet(cell_pred_p)
                    cm = _score_cell_dosage_3class(cell_truth_df, cell_pred_df)
                    cell_metrics["cell_dosage_macro_f1"] = cm["cell_dosage_macro_f1"]
                    cell_metrics["unannotated_complex_macro_f1"] = cm["unannotated_complex_macro_f1"]
                    cell_metrics["within_breadth_locked_vs_relaxed_auroc"] = cm["within_breadth_locked_vs_relaxed_auroc"]
                    cell_metrics["cell_3class_score"] = cm["cell_3class_score"]
                    flags.extend(cm["flags"])
                    scrna_p = blind_dir / "scrna_metacells.parquet"
                    cplx_p = blind_dir / "complex_prior.parquet"
                    ep_p = blind_dir / "evolutionary_priors.parquet"
                    scrna_df = pd.read_parquet(scrna_p) if scrna_p.exists() else None
                    cplx_df = pd.read_parquet(cplx_p) if cplx_p.exists() else None
                    ep_df = pd.read_parquet(ep_p) if ep_p.exists() else None
                    cr = _score_downstream_coregulation_response(
                        cell_truth_df, cell_pred_df, scrna_df=scrna_df, complex_prior_df=cplx_df, evo_priors_df=ep_df
                    )
                    cell_metrics["downstream_coreg_score"] = cr["downstream_coreg_score"]
                    cell_metrics["coreg_tightness_gap_ratio"] = cr["coreg_tightness_gap_ratio"]
                    cell_metrics["coreg_lr_within_breadth_auroc"] = cr["coreg_lr_within_breadth_auroc"]
                    cell_metrics["coreg_ancient_gap_ratio"] = cr["coreg_ancient_gap_ratio"]
                    if scoring_version == "s4":
                        flags.extend(cr["coreg_flags"])
                except Exception:
                    flags.append("INVALID_CELL_DOSAGE_SCHEMA")
                    cell_metrics["cell_dosage_macro_f1"] = 0.0
                    cell_metrics["unannotated_complex_macro_f1"] = 0.0 if has_masked_col else None
                    cell_metrics["within_breadth_locked_vs_relaxed_auroc"] = 0.5
                    cell_metrics["cell_3class_score"] = 0.0
                    cell_metrics["downstream_coreg_score"] = 0.0
            else:
                cell_metrics["cell_dosage_macro_f1"] = 0.0
                cell_metrics["unannotated_complex_macro_f1"] = 0.0 if has_masked_col else None
                cell_metrics["within_breadth_locked_vs_relaxed_auroc"] = 0.5
                cell_metrics["cell_3class_score"] = 0.0
                cell_metrics["downstream_coreg_score"] = 0.0

        # --- P5: Codon-Shuffle + Gene-Order (+ Metacell-Shuffle) Anti-Shortcut Gate ---
        pair_collapse = 1.0
        event_collapse = 1.0
        if run_anti_shortcut_probe:
            shuf_dir = tmp_p / "blind_perturbed"
            _perturb_cds_and_gene_order(blind_dir, shuf_dir, seed=202612)
            out_shuf = tmp_p / "out_shuf"
            ok_s, _, _ = _run_solver(script_path, train_dir, shuf_dir, out_shuf, timeout_sec)
            if ok_s and (out_shuf / "wgd_pair_predictions.parquet").exists() and (out_shuf / "wgd_events_predictions.json").exists():
                pp_s = pd.read_parquet(out_shuf / "wgd_pair_predictions.parquet")
                ev_s = json.loads((out_shuf / "wgd_events_predictions.json").read_text(encoding="utf-8"))
                n_pairs_orig = len(pred_pair_map)
                n_pairs_shuf = len(pp_s)
                pair_collapse = float(np.clip(1.0 - (n_pairs_shuf / max(n_pairs_orig, 1)), 0.0, 1.0)) if n_pairs_orig > 0 else 0.0
                sig_s = [e for e in ev_s.get("events", []) if bool(e.get("is_significant", True))]
                ssd_rej_s = bool(ev_s.get("ssd_background_model", {}).get("ssd_only_rejected", False))
                daic_s = float(ev_s.get("ssd_background_model", {}).get("delta_aic_vs_ssd_only", 0.0))
                daic_o = float(ev_metrics["delta_aic_vs_ssd_only"])
                if len(sig_s) == 0 or not ssd_rej_s:
                    event_collapse = 1.0
                else:
                    event_collapse = float(np.clip(1.0 - (daic_s / max(daic_o, 1.0)), 0.0, 1.0))
            else:
                pair_collapse = 0.0
                event_collapse = 0.0

            # Metacell-column shuffle anti-shortcut check for cell dosage predictions
            if has_cell_3class and emitted_cell_preds and cell_pred_df is not None and not cell_pred_df.empty:
                cell_shuf_p = out_shuf / "cell_dosage_predictions.parquet"
                if ok_s and cell_shuf_p.exists():
                    try:
                        cs_df = pd.read_parquet(cell_shuf_p)
                        m_sh = cell_pred_df[["gene_id", "metacell_id", "pred_zone", "prob_locked", "prob_relaxed"]].copy()
                        m_sh["gene_id"] = m_sh["gene_id"].astype(str)
                        m_sh["metacell_id"] = m_sh["metacell_id"].astype(str)
                        cs_k = cs_df[["gene_id", "metacell_id", "pred_zone", "prob_locked", "prob_relaxed"]].copy()
                        cs_k["gene_id"] = cs_k["gene_id"].astype(str)
                        cs_k["metacell_id"] = cs_k["metacell_id"].astype(str)
                        mg = m_sh.merge(cs_k, on=["gene_id", "metacell_id"], suffixes=("_o", "_s"))
                        if len(mg) > 0:
                            flip_rate = float(np.mean(mg["pred_zone_o"].astype(str) != mg["pred_zone_s"].astype(str)))
                            prob_diff = float(np.mean(np.abs(mg["prob_locked_o"].astype(float) - mg["prob_locked_s"].astype(float))))
                            mc_delta = max(flip_rate, prob_diff)
                        else:
                            mc_delta = 1.0
                        cell_metrics["cell_mc_shuffle_delta"] = round(mc_delta, 4)
                        if mc_delta < 0.01:
                            cell_metrics["cell_3class_score"] = round(float(cell_metrics["cell_3class_score"]) * 0.25, 4)
                            if cell_metrics["downstream_coreg_score"] is not None:
                                cell_metrics["downstream_coreg_score"] = round(float(cell_metrics["downstream_coreg_score"]) * 0.25, 4)
                            flags.append("CELL_DOSAGE_IGNORES_METACELLS")
                    except Exception:
                        cell_metrics["cell_mc_shuffle_delta"] = 0.0
                else:
                    # Perturbed run collapsed / dropped cell_dosage predictions
                    cell_metrics["cell_mc_shuffle_delta"] = 1.0

    # --- Combine 5 Pillars (exact 25 / 25 / 25 / 15 / 10 weights) ---
    p1 = 0.75 * pair_f1 + 0.25 * macro_f1
    if verified_frac < synteny_vfrac_thresh or pair_prec < 0.10 or ev_metrics["unsupported_events"] > 0 or len(pred_pair_map) == 0:
        p1 *= 0.35
        flags.append("UNSUPPORTED_SYNTENY_PEAK")

    p2 = 0.30 * max(0.0, ks_spearman) + 0.70 * ev_metrics["dating_accuracy"]
    p3 = ev_metrics["topology_score"]
    gene_dosage_score = max(0.0, (dosage_auroc - 0.5) / 0.5)
    if has_cell_3class:
        if scoring_version == "s4":
            p4 = (
                0.35 * ev_metrics["ssd_aic_score"]
                + 0.25 * gene_dosage_score
                + 0.25 * float(cell_metrics["cell_3class_score"])
                + 0.15 * float(cell_metrics["downstream_coreg_score"] or 0.0)
            )
        else:
            p4 = (
                0.40 * ev_metrics["ssd_aic_score"]
                + 0.30 * gene_dosage_score
                + 0.30 * float(cell_metrics["cell_3class_score"])
            )
    else:
        p4 = 0.50 * ev_metrics["ssd_aic_score"] + 0.50 * gene_dosage_score
    p5 = 0.50 * min(1.0, pair_collapse / 0.80) + 0.50 * min(1.0, event_collapse / 0.70)

    raw_reward = 0.25 * p1 + 0.25 * p2 + 0.25 * p3 + 0.15 * p4 + 0.10 * p5

    if run_anti_shortcut_probe and (pair_collapse < 0.50 or (ev_metrics["n_sig_events"] > 0 and event_collapse < 0.50)):
        raw_reward *= 0.25
        flags.append("FAILED_ANTI_SHORTCUT_GATE")

    reward = round(float(np.clip(raw_reward, 0.0, 1.0)), 4)
    return {
        "reward": reward,
        "score_100": round(reward * 100.0, 2),
        "pillars": {
            "P1_synteny_25": round(25.0 * p1, 2),
            "P2_dating_25": round(25.0 * p2, 2),
            "P3_topology_25": round(25.0 * p3, 2),
            "P4_ssd_dosage_15": round(15.0 * p4, 2),
            "P5_anti_shortcut_10": round(10.0 * p5, 2),
        },
        "pair_f1": round(float(pair_f1), 4),
        "pair_precision": round(float(pair_prec), 4),
        "pair_recall": round(float(pair_rec), 4),
        "verified_collinear_frac": round(float(verified_frac), 4),
        "n_verified_blocks": n_verified_blocks,
        "mode_macro_f1": macro_f1,
        "ks_spearman": round(float(ks_spearman), 4),
        "dosage_auroc": round(float(dosage_auroc), 4),
        "has_cell_dosage_3class": bool(has_cell_3class),
        "scoring_version": scoring_version,
        **cell_metrics,
        "pair_collapse": round(float(pair_collapse), 4),
        "event_collapse": round(float(event_collapse), 4),
        **ev_metrics,
        "flags": sorted(set(flags)),
        "duration_sec": round(dt, 3),
    }


def grade_wgd_dating_v2(
    script_path: Path,
    task_dir: Path,
    timeout_sec: int = 120,
    species_subset: tuple[str, ...] = BLIND_SPECIES,
    run_anti_shortcut_probe: bool = True,
    scoring_version: str = "s3",
) -> dict[str, Any]:
    """Grade solver across all 5 blind holdout species (2 Monocots + 3 Eudicots)."""
    train_root = task_dir / "environment/data/train_public"
    blind_root = task_dir / "tests/blind_data"
    truth_root = task_dir / "tests/hidden_truth"

    per_species: dict[str, Any] = {}
    for sp in species_subset:
        per_species[sp] = grade_single_species_wgd_v2(
            script_path=script_path,
            train_dir=train_root,
            blind_dir=blind_root / sp,
            truth_dir=truth_root / sp,
            timeout_sec=timeout_sec,
            run_anti_shortcut_probe=run_anti_shortcut_probe,
            scoring_version=scoring_version,
        )

    combined = round(float(np.mean([per_species[sp]["reward"] for sp in species_subset])), 4)
    pillar_means = {
        k: round(float(np.mean([per_species[sp].get("pillars", {}).get(k, 0.0) for sp in species_subset])), 2)
        for k in ("P1_synteny_25", "P2_dating_25", "P3_topology_25", "P4_ssd_dosage_15", "P5_anti_shortcut_10")
    }
    return {
        "benchmark_id": "plant-wgd-event-dating-v2",
        "protocol": "8-species-cell-phylogeny-5-blind-holdouts",
        "reward": combined,
        "score_100": round(combined * 100.0, 2),
        "pillar_averages": pillar_means,
        "per_species": per_species,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Grade plant-wgd-event-dating-v2 solver")
    parser.add_argument("--script", type=Path, required=True)
    parser.add_argument("--task-dir", type=Path, required=True)
    parser.add_argument("--no-probe", action="store_true", help="Skip anti-shortcut probe (debug only)")
    args = parser.parse_args()
    rep = grade_wgd_dating_v2(args.script, args.task_dir, run_anti_shortcut_probe=not args.no_probe)
    print(json.dumps(rep, indent=2, ensure_ascii=False))
