"""Strict 1-to-1 optimal bipartite interval matching (P0-3 anti-gaming core).

Uses scipy.optimize.linear_sum_assignment per locus so:
- Every predicted CRE interval can match AT MOST ONE ground-truth interval.
- Every ground-truth interval can match AT MOST ONE predicted interval.
- Objective prioritizes: (1) max match count, (2) max IoU, (3) min center distance.
- Also reports bp-level Precision / Recall / F1 and mean matched IoU so wide
  1.6-2.0 kb window tiling cannot inflate overlap-based scores.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment


def _merge_intervals(ivs: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not ivs:
        return []
    s = sorted((min(a, b), max(a, b)) for a, b in ivs if max(a, b) > min(a, b))
    if not s:
        return []
    out = [s[0]]
    for a, b in s[1:]:
        pa, pb = out[-1]
        if a <= pb:
            out[-1] = (pa, max(pb, b))
        else:
            out.append((a, b))
    return out


def _merged_len(ivs: list[tuple[int, int]]) -> int:
    return sum(b - a for a, b in _merge_intervals(ivs))


def _intersection_len(a: list[tuple[int, int]], b: list[tuple[int, int]]) -> int:
    ma = _merge_intervals(a)
    mb = _merge_intervals(b)
    i = j = total = 0
    while i < len(ma) and j < len(mb):
        lo = max(ma[i][0], mb[j][0])
        hi = min(ma[i][1], mb[j][1])
        if hi > lo:
            total += hi - lo
        if ma[i][1] < mb[j][1]:
            i += 1
        else:
            j += 1
    return total


def match_intervals_1to1(
    preds: list[dict[str, Any]],
    truths: list[dict[str, Any]],
    min_iou: float = 0.05,
    max_width_bp: int = 1500,
    min_width_bp: int = 50,
    start_key: str = "rel_start_bp",
    end_key: str = "rel_end_bp",
    locus_key: str = "locus_id",
) -> dict[str, Any]:
    """Perform optimal 1-to-1 bipartite matching per locus and compute bp metrics."""
    valid_preds: list[dict[str, Any]] = []
    n_wide_rejected = 0
    for p in preds:
        s = int(p.get(start_key, p.get("s", -1)))
        e = int(p.get(end_key, p.get("e", -1)))
        w = e - s
        if s < 0 or w < min_width_bp:
            continue
        if w > max_width_bp:
            n_wide_rejected += 1
            continue
        item = dict(p)
        item["_s"] = s
        item["_e"] = e
        item["_lid"] = str(p.get(locus_key, ""))
        valid_preds.append(item)

    preds_by: dict[str, list[int]] = {}
    for idx, p in enumerate(valid_preds):
        preds_by.setdefault(p["_lid"], []).append(idx)

    truths_by: dict[str, list[int]] = {}
    for idx, t in enumerate(truths):
        truths_by.setdefault(str(t.get(locus_key, "")), []).append(idx)

    matched_pairs: list[tuple[int, int, float]] = []  # (valid_pred_idx, truth_idx, iou)
    matched_pred_set: set[int] = set()
    matched_truth_set: set[int] = set()

    bp_pred_tot = 0
    bp_truth_tot = 0
    bp_inter_tot = 0

    all_loci = set(preds_by.keys()) | set(truths_by.keys())
    for lid in all_loci:
        p_idxs = preds_by.get(lid, [])
        t_idxs = truths_by.get(lid, [])
        p_ivs = [(valid_preds[i]["_s"], valid_preds[i]["_e"]) for i in p_idxs]
        t_ivs = [(int(truths[j][start_key]), int(truths[j][end_key])) for j in t_idxs]
        bp_pred_tot += _merged_len(p_ivs)
        bp_truth_tot += _merged_len(t_ivs)
        if p_ivs and t_ivs:
            bp_inter_tot += _intersection_len(p_ivs, t_ivs)
        if not p_idxs or not t_idxs:
            continue

        np_len, nt_len = len(p_idxs), len(t_idxs)
        score_mat = np.zeros((np_len, nt_len), dtype=np.float64)
        iou_mat = np.zeros((np_len, nt_len), dtype=np.float64)
        valid_edge = np.zeros((np_len, nt_len), dtype=bool)

        for r_i, pi in enumerate(p_idxs):
            ps, pe = valid_preds[pi]["_s"], valid_preds[pi]["_e"]
            pm = 0.5 * (ps + pe)
            for c_j, tj in enumerate(t_idxs):
                ts = int(truths[tj][start_key])
                te = int(truths[tj][end_key])
                ov = min(pe, te) - max(ps, ts)
                if ov <= 0:
                    continue
                pw = pe - ps
                tw = te - ts
                union = pw + tw - ov
                iou = ov / max(1, union)
                short_cns_ok = tw < 100 and ov >= 0.50 * tw and pw <= 600
                if iou < min_iou and not short_cns_ok:
                    continue
                tm = 0.5 * (ts + te)
                valid_edge[r_i, c_j] = True
                iou_mat[r_i, c_j] = iou
                # Strictly prioritize match count (10.0), then IoU, then negative center distance
                score_mat[r_i, c_j] = 10.0 + iou - 1e-6 * abs(pm - tm)

        if not valid_edge.any():
            continue

        row_ind, col_ind = linear_sum_assignment(-score_mat)
        for r_i, c_j in zip(row_ind, col_ind):
            if valid_edge[r_i, c_j]:
                pi = p_idxs[r_i]
                tj = t_idxs[c_j]
                iou = float(iou_mat[r_i, c_j])
                matched_pairs.append((pi, tj, iou))
                matched_pred_set.add(pi)
                matched_truth_set.add(tj)

    n_match = len(matched_pairs)
    prec = n_match / max(1, len(valid_preds)) if valid_preds else 0.0
    rec = n_match / max(1, len(truths)) if truths else 0.0
    f1 = (2.0 * prec * rec) / max(1e-9, prec + rec) if (prec + rec) > 0 else 0.0

    bp_prec = bp_inter_tot / max(1, bp_pred_tot) if bp_pred_tot > 0 else 0.0
    bp_rec = bp_inter_tot / max(1, bp_truth_tot) if bp_truth_tot > 0 else 0.0
    bp_f1 = (2.0 * bp_prec * bp_rec) / max(1e-9, bp_prec + bp_rec) if (bp_prec + bp_rec) > 0 else 0.0

    mean_iou = float(np.mean([x[2] for x in matched_pairs])) if matched_pairs else 0.0

    return {
        "valid_preds": valid_preds,
        "n_valid_preds": len(valid_preds),
        "n_wide_rejected": n_wide_rejected,
        "n_truths": len(truths),
        "matched_pairs": matched_pairs,
        "matched_pred_set": matched_pred_set,
        "matched_truth_set": matched_truth_set,
        "precision_1to1": prec,
        "recall_1to1": rec,
        "f1_1to1": f1,
        "bp_precision": bp_prec,
        "bp_recall": bp_rec,
        "bp_f1": bp_f1,
        "mean_matched_iou": mean_iou,
    }
