#!/usr/bin/env python3
"""Train all 3 S3-v9 Paradigm-Shift PyTorch architectures on Colab GPU from train_public ONLY.

Outputs (float16 compact checkpoints + metrics JSON):
  - aim2_v9_longrange_xattn.pt
  - aim3_v9_siamese_multiclade.pt
  - aim4_v9_gazing_crispr.pt
  - training_metrics.json

STRICT COMPLIANCE:
  - Pure 4-channel DNA input (A, C, G, T; N=0) — zero species IDs, GC%, distance, or metadata.
  - 100% train_public data only — zero dev_blind / private_blind / test files!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from aim2_v9_model import Aim2LongRangeXAttn, save_checkpoint as save_aim2
from aim3_v9_model import Aim3SiameseMultiClade, save_checkpoint as save_aim3
from aim4_v9_model import Aim4GazingCRISPR, save_checkpoint as save_aim4


# =====================================================================
# Fast DNA Encoding & GC-Preserving Shuffle Utilities
# =====================================================================
_ENC_LUT = np.full(256, 4, dtype=np.uint8)
_ENC_LUT[ord("A")] = _ENC_LUT[ord("a")] = 0
_ENC_LUT[ord("C")] = _ENC_LUT[ord("c")] = 1
_ENC_LUT[ord("G")] = _ENC_LUT[ord("g")] = 2
_ENC_LUT[ord("T")] = _ENC_LUT[ord("t")] = 3
_RC_LUT = np.array([3, 2, 1, 0, 4], dtype=np.uint8)


def encode_seq_u8(seq: str) -> np.ndarray:
    b = np.frombuffer(seq.encode("ascii", errors="replace"), dtype=np.uint8)
    return _ENC_LUT[b].copy()


def u8_to_onehot_torch(arr: torch.Tensor) -> torch.Tensor:
    oh = F.one_hot(arr.long().clamp(0, 4), num_classes=5)[..., :4]
    return oh.permute(0, 2, 1).contiguous().float()


def rc_u8(arr: np.ndarray) -> np.ndarray:
    return _RC_LUT[arr[::-1]].copy()


def unpack_4base(packed: np.ndarray, n_idx: np.ndarray, total_len: int) -> np.ndarray:
    a = np.empty(len(packed) * 4, dtype=np.uint8)
    a[0::4] = (packed >> 6) & 3
    a[1::4] = (packed >> 4) & 3
    a[2::4] = (packed >> 2) & 3
    a[3::4] = packed & 3
    if len(n_idx):
        a[n_idx] = 4
    return a[:total_len].copy()


def shuffle_50bp(arr: np.ndarray, rng: np.random.Generator, mode: str = "mixed", block: int = 50) -> np.ndarray:
    """GC-preserving 50-bp shuffle: 'permute' (reorder blocks) or 'within' (shuffle inside each block)."""
    n = len(arr)
    out = arr.copy()
    if mode == "mixed":
        mode = "permute" if rng.random() < 0.5 else "within"
    nb = n // block
    if nb == 0:
        rng.shuffle(out)
        return out
    if mode == "permute":
        blocks = out[: nb * block].reshape(nb, block).copy()
        perm = rng.permutation(nb)
        out[: nb * block] = blocks[perm].reshape(-1)
        if nb * block < n:
            rng.shuffle(out[nb * block :])
    else:
        for i in range(nb):
            s = i * block
            rng.shuffle(out[s : s + block])
        if nb * block < n:
            rng.shuffle(out[nb * block :])
    return out


def flank_shuffle_pair_u8(
    ref: np.ndarray,
    alt: np.ndarray,
    center: int,
    protect_half: int,
    rng: np.random.Generator,
    mode: str = "mixed",
    block: int = 50,
) -> Tuple[np.ndarray, np.ndarray]:
    """Identical-seed flank shuffle preserving [center-protect_half : center+protect_half+1] intact."""
    n = len(ref)
    l_end = max(0, center - protect_half)
    r_start = min(n, center + protect_half + 1)
    if mode == "mixed":
        mode = "permute" if rng.random() < 0.5 else "within"

    sref = ref.copy()
    salt = alt.copy()
    for s, e in ((0, l_end), (r_start, n)):
        flen = e - s
        if flen <= 1:
            continue
        if mode == "permute" and flen >= block * 2:
            nb = flen // block
            idx_local = np.arange(nb * block).reshape(nb, block)
            perm = rng.permutation(nb)
            perm_flat = idx_local[perm].reshape(-1)
            sref[s : s + nb * block] = ref[s + perm_flat]
            salt[s : s + nb * block] = alt[s + perm_flat]
            if nb * block < flen:
                rem_p = rng.permutation(flen - nb * block) + nb * block
                sref[s + nb * block : e] = ref[s + rem_p]
                salt[s + nb * block : e] = alt[s + rem_p]
        else:
            for bs in range(s, e, block):
                be = min(e, bs + block)
                p = rng.permutation(be - bs)
                sref[bs:be] = ref[bs + p]
                salt[bs:be] = alt[bs + p]
    return sref, salt


def read_fasta(path: str) -> Dict[str, str]:
    seqs: Dict[str, str] = {}
    cur = None
    buf: List[str] = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if cur is not None:
                    seqs[cur] = "".join(buf)
                cur = line[1:].split()[0]
                buf = []
            else:
                buf.append(line)
    if cur is not None:
        seqs[cur] = "".join(buf)
    return seqs


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def safe_auroc(y: np.ndarray, p: np.ndarray) -> float:
    if len(y) == 0 or len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, p))


def safe_prauc(y: np.ndarray, p: np.ndarray) -> float:
    if len(y) == 0 or len(np.unique(y)) < 2:
        return float("nan")
    return float(average_precision_score(y, p))


def safe_spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0
    r = spearmanr(a, b).statistic
    return 0.0 if (r is None or np.isnan(r)) else float(r)


def safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def focal_bce_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    pos_weight: Optional[torch.Tensor] = None,
    gamma: float = 1.0,
    reduction: str = "mean",
) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, targets, pos_weight=pos_weight, reduction="none")
    if gamma > 0:
        pt = torch.exp(-F.binary_cross_entropy_with_logits(logits, targets, reduction="none"))
        loss = ((1.0 - pt).clamp(min=0.0) ** gamma) * bce
    else:
        loss = bce
    if reduction == "none":
        return loss
    return loss.mean() if reduction == "mean" else loss.sum()


def pick_chrom_val_split(chroms: List[str], target_frac: float = 0.20) -> set:
    """Deterministically hold out the smallest chromosome(s) reaching ~target_frac."""
    counts: Dict[str, int] = {}
    for c in chroms:
        counts[c] = counts.get(c, 0) + 1
    total = len(chroms)
    ordered = sorted(counts.items(), key=lambda kv: (kv[1], kv[0]))
    val = set()
    n_val = 0
    for c, cnt in ordered:
        if len(val) >= len(ordered) - 1:
            break
        if n_val / max(total, 1) >= target_frac:
            break
        val.add(c)
        n_val += cnt
    return val


def load_2bit_dict(spd: str, npz_name: str, fa_name: str) -> Dict[str, np.ndarray]:
    zp = os.path.join(spd, npz_name)
    if os.path.exists(zp):
        npz = np.load(zp, allow_pickle=False)
        lids = [str(x) for x in npz["lids"]]
        lens = npz["lens"]
        big = unpack_4base(npz["packed"], npz["n_idx"], int(lens.sum()))
        out = {}
        off = 0
        for lid, ln in zip(lids, lens):
            out[lid] = big[off : off + int(ln)]
            off += int(ln)
        return out
    fa = read_fasta(os.path.join(spd, fa_name))
    return {k: encode_seq_u8(v) for k, v in fa.items()}


# =====================================================================
# MODEL A: Aim2LongRangeXAttn (30,000 bp full loci, chrom-grouped split)
# =====================================================================
def load_aim2_data(data_root: str, bin_bp: int = 50) -> dict:
    aim2_dir = os.path.join(data_root, "aim2")
    species_list = sorted(d for d in os.listdir(aim2_dir) if os.path.isdir(os.path.join(aim2_dir, d)))
    records = []
    train_idx, val_idx = [], []
    split_summary = {}

    for sp in species_list:
        spd = os.path.join(aim2_dir, sp)
        loci = pd.read_parquet(os.path.join(spd, "loci.parquet"))
        cre = pd.read_parquet(os.path.join(spd, "train_cre_labels.parquet"))
        exons = pd.read_parquet(os.path.join(spd, "locus_exons.parquet"))
        lp_p = os.path.join(spd, "locus_chromatin_loops.parquet")
        loops = pd.read_parquet(lp_p) if os.path.exists(lp_p) else pd.DataFrame()
        te_p = os.path.join(spd, "locus_te_intervals.parquet")
        tes = pd.read_parquet(te_p) if os.path.exists(te_p) else pd.DataFrame()
        has_loops = len(loops) > 0
        has_tes = len(tes) > 0

        fa_u8 = load_2bit_dict(spd, "loci_2bit.npz", "locus_sequences.fa")
        cre_g = {k: g for k, g in cre.groupby("locus_id")}
        ex_g = {k: g[["rel_start_bp", "rel_end_bp"]].values for k, g in exons.groupby("locus_id")}
        lp_g = {k: g for k, g in loops.groupby("locus_id")} if has_loops else {}
        te_g = {k: g for k, g in tes.groupby("locus_id")} if has_tes else {}

        sp_chroms = [str(c) for c in loci["chrom"].tolist()]
        val_chroms = pick_chrom_val_split(sp_chroms, target_frac=0.18)
        sp_train, sp_val = 0, 0

        for row in loci.itertuples():
            lid = row.locus_id
            arr_full = fa_u8.get(lid)
            if arr_full is None or len(arr_full) < 2000:
                continue
            L = len(arr_full)
            n_bins = L // bin_bp
            arr = arr_full[: n_bins * bin_bp]

            exon_cov = np.zeros(n_bins, dtype=np.float32)
            ex_arr = ex_g.get(lid)
            if ex_arr is not None:
                for s, e in ex_arr:
                    bs = max(0, int(s) // bin_bp)
                    be = min(n_bins, (int(e) + bin_bp - 1) // bin_bp)
                    if be > bs:
                        exon_cov[bs:be] = 1.0

            y_cre = np.zeros(n_bins, dtype=np.float32)
            y_dark = np.zeros(n_bins, dtype=np.float32)
            y_loop = np.zeros(n_bins, dtype=np.float32)
            y_te_cre = np.zeros(n_bins, dtype=np.float32)
            m_te = np.zeros(n_bins, dtype=np.float32)

            cg = cre_g.get(lid)
            if cg is not None:
                for r in cg.itertuples():
                    s, e = int(r.rel_start_bp), int(r.rel_end_bp)
                    bs = max(0, s // bin_bp)
                    be = min(n_bins, max(bs + 1, (e + bin_bp - 1) // bin_bp))
                    valid = exon_cov[bs:be] < 0.5
                    if valid.any():
                        y_cre[bs:be][valid] = 1.0
                        if (
                            int(getattr(r, "is_dark_cre", 0)) == 1
                            or int(getattr(r, "has_starr_enhancer", 0)) == 1
                            or int(getattr(r, "is_open_in_multi_atac", 0)) == 1
                        ):
                            y_dark[bs:be][valid] = 1.0
                        if has_loops and int(getattr(r, "has_3d_loop", 0)) == 1:
                            y_loop[bs:be][valid] = 1.0

            if has_loops:
                lg = lp_g.get(lid)
                if lg is not None:
                    for r in lg.itertuples():
                        for a_s, a_e in ((r.anchor1_start_bp, r.anchor1_end_bp), (r.anchor2_start_bp, r.anchor2_end_bp)):
                            bs = max(0, int(a_s) // bin_bp)
                            be = min(n_bins, max(bs + 1, (int(a_e) + bin_bp - 1) // bin_bp))
                            y_loop[bs:be] = 1.0

            if has_tes:
                tg = te_g.get(lid)
                if tg is not None:
                    cre_arr = cg[["rel_start_bp", "rel_end_bp"]].values if cg is not None else None
                    for r in tg.itertuples():
                        s, e = int(r.rel_start_bp), int(r.rel_end_bp)
                        bs = max(0, s // bin_bp)
                        be = min(n_bins, max(bs + 1, (e + bin_bp - 1) // bin_bp))
                        if be <= bs:
                            continue
                        is_active = False
                        if cre_arr is not None and np.any((cre_arr[:, 0] < e) & (cre_arr[:, 1] > s)):
                            is_active = True
                        m_te[bs:be] = 1.0
                        if is_active:
                            y_te_cre[bs:be] = 1.0

            idx = len(records)
            chrom = str(row.chrom)
            records.append({
                "species": sp,
                "chrom": chrom,
                "locus_id": lid,
                "tss_rel_bp": int(row.tss_rel_bp),
                "seq_u8": arr,
                "y_cre": y_cre,
                "y_dark": y_dark,
                "y_loop": y_loop,
                "m_loop": 1.0 if has_loops else 0.0,
                "y_te_cre": y_te_cre,
                "m_te": m_te,
            })
            if chrom in val_chroms:
                val_idx.append(idx)
                sp_val += 1
            else:
                train_idx.append(idx)
                sp_train += 1

        split_summary[sp] = {"val_chroms": sorted(val_chroms), "n_train": sp_train, "n_val": sp_val}

    print(f"[Aim2 Data] Total={len(records)} | train={len(train_idx)} | val={len(val_idx)} (strict chrom-grouped!)")
    for sp, info in split_summary.items():
        print(f"  {sp}: train={info['n_train']}, val={info['n_val']}, val_chroms={info['val_chroms']}")
    return {"records": records, "train_idx": train_idx, "val_idx": val_idx, "split_summary": split_summary}


@torch.no_grad()
def eval_aim2(model: Aim2LongRangeXAttn, records: List[dict], val_idx: List[int], device: torch.device, bin_bp: int = 50, seed: int = 999) -> dict:
    model.eval()
    rng = np.random.default_rng(seed)
    cre_y, cre_p, dark_y, dark_p = [], [], [], []
    loop_y, loop_p, tss_loop_y, tss_loop_p = [], [], [], []
    te_y, te_p = [], []
    all_perm_cre, all_with_cre = [], []
    pos_clean_cre, pos_perm_cre, pos_with_cre = [], [], []
    pos_clean_loop, pos_perm_loop, pos_with_loop = [], [], []
    pos_clean_te, pos_perm_te, pos_with_te = [], [], []

    # Process in small batches for fast GPU eval
    bs = 8
    for i in range(0, len(val_idx), bs):
        batch_ids = val_idx[i : i + bs]
        batch_recs = [records[k] for k in batch_ids]
        n_bins = len(batch_recs[0]["y_cre"])

        def _pred_batch(arr_list: List[np.ndarray]):
            t = torch.from_numpy(np.stack(arr_list, axis=0)).to(device)
            x = u8_to_onehot_torch(t)
            out = model(x, rc_avg=True)
            return (
                torch.sigmoid(out["cre_logits"][:, :n_bins]).float().cpu().numpy(),
                torch.sigmoid(out["dark_logits"][:, :n_bins]).float().cpu().numpy(),
                torch.sigmoid(out["loop_logits"][:, :n_bins]).float().cpu().numpy(),
                torch.sigmoid(out["te_cre_logits"][:, :n_bins]).float().cpu().numpy(),
            )

        clean_seqs = [r["seq_u8"] for r in batch_recs]
        perm_seqs = [shuffle_50bp(s, rng, mode="permute", block=bin_bp) for s in clean_seqs]
        with_seqs = [shuffle_50bp(s, rng, mode="within", block=bin_bp) for s in clean_seqs]

        cp_b, dp_b, lp_b, tp_b = _pred_batch(clean_seqs)
        cp_p, _, lp_p, tp_p = _pred_batch(perm_seqs)
        cp_w, _, lp_w, tp_w = _pred_batch(with_seqs)

        for j, rec in enumerate(batch_recs):
            cp, dp, lp, tp = cp_b[j], dp_b[j], lp_b[j], tp_b[j]
            cre_y.append(rec["y_cre"])
            cre_p.append(cp)
            dark_y.append(rec["y_dark"])
            dark_p.append(dp)
            all_perm_cre.append(cp_p[j])
            all_with_cre.append(cp_w[j])

            if rec["m_loop"] > 0.5:
                loop_y.append(rec["y_loop"])
                loop_p.append(lp)
                tss_bin = rec["tss_rel_bp"] // bin_bp
                r_s, r_e = max(0, tss_bin - 40), min(n_bins, tss_bin + 40)
                tss_loop_y.append(rec["y_loop"][r_s:r_e])
                tss_loop_p.append(lp[r_s:r_e])
                lpos = rec["y_loop"] > 0.5
                if lpos.any():
                    pos_clean_loop.append(lp[lpos])
                    pos_perm_loop.append(lp_p[j][lpos])
                    pos_with_loop.append(lp_w[j][lpos])

            te_mask = rec["m_te"] > 0.5
            if te_mask.any():
                te_y.append(rec["y_te_cre"][te_mask])
                te_p.append(tp[te_mask])
                tpos = te_mask & (rec["y_te_cre"] > 0.5)
                if tpos.any():
                    pos_clean_te.append(tp[tpos])
                    pos_perm_te.append(tp_p[j][tpos])
                    pos_with_te.append(tp_w[j][tpos])

            cpos = rec["y_cre"] > 0.5
            if cpos.any():
                pos_clean_cre.append(cp[cpos])
                pos_perm_cre.append(cp_p[j][cpos])
                pos_with_cre.append(cp_w[j][cpos])

    cre_y = np.concatenate(cre_y)
    cre_p = np.concatenate(cre_p)
    dark_y = np.concatenate(dark_y)
    dark_p = np.concatenate(dark_p)
    loop_y = np.concatenate(loop_y) if loop_y else np.array([])
    loop_p = np.concatenate(loop_p) if loop_p else np.array([])
    te_y = np.concatenate(te_y) if te_y else np.array([])
    te_p = np.concatenate(te_p) if te_p else np.array([])
    all_p_perm = np.concatenate(all_perm_cre)
    all_p_with = np.concatenate(all_with_cre)

    best_f1, best_thr = 0.0, 0.5
    for thr in np.linspace(0.10, 0.85, 31):
        f = f1_score(cre_y, (cre_p >= thr).astype(int), zero_division=0)
        if f > best_f1:
            best_f1, best_thr = float(f), float(thr)
    f1_perm = float(f1_score(cre_y, (all_p_perm >= best_thr).astype(int), zero_division=0))
    f1_with = float(f1_score(cre_y, (all_p_with >= best_thr).astype(int), zero_division=0))

    def _drop(cl, sl):
        if not cl:
            return 0.0
        cm = float(np.concatenate(cl).mean())
        sm = float(np.concatenate(sl).mean())
        return (cm - sm) / max(cm, 1e-6)

    loop_tss_fe = 1.0
    if tss_loop_y:
        ty = np.concatenate(tss_loop_y)
        tps = np.concatenate(tss_loop_p)
        br = float(ty.mean())
        if br > 1e-6:
            q = np.quantile(tps, 0.80)
            tr = float(ty[tps >= q].mean()) if (tps >= q).any() else br
            loop_tss_fe = tr / br

    te_lift = 1.0
    if len(te_y) and te_y.sum() > 0 and (te_y == 0).sum() > 0:
        te_lift = float(te_p[te_y > 0.5].mean() / max(te_p[te_y <= 0.5].mean(), 1e-6))

    return {
        "cre_auroc": safe_auroc(cre_y, cre_p),
        "cre_prauc": safe_prauc(cre_y, cre_p),
        "cre_best_f1": best_f1,
        "cre_best_thr": best_thr,
        "dark_auroc": safe_auroc(dark_y, dark_p),
        "dark_prauc": safe_prauc(dark_y, dark_p),
        "loop_auroc": safe_auroc(loop_y, loop_p),
        "loop_prauc": safe_prauc(loop_y, loop_p),
        "loop_tss2kb_enrichment_top20": loop_tss_fe,
        "te_cre_auroc": safe_auroc(te_y, te_p),
        "te_cre_prauc": safe_prauc(te_y, te_p),
        "te_cre_lift": te_lift,
        "cre_pos_shuf_drop_block_permute": _drop(pos_clean_cre, pos_perm_cre),
        "cre_pos_shuf_drop_within_block": _drop(pos_clean_cre, pos_with_cre),
        "cre_f1_shuf_drop_block_permute": (best_f1 - f1_perm) / max(best_f1, 1e-6),
        "cre_f1_shuf_drop_within_block": (best_f1 - f1_with) / max(best_f1, 1e-6),
        "loop_pos_shuf_drop_permute": _drop(pos_clean_loop, pos_perm_loop),
        "loop_pos_shuf_drop_within": _drop(pos_clean_loop, pos_with_loop),
        "te_pos_shuf_drop_permute": _drop(pos_clean_te, pos_perm_te),
        "te_pos_shuf_drop_within": _drop(pos_clean_te, pos_with_te),
        "n_val_loci": len(val_idx),
        "n_val_bins": int(len(cre_y)),
    }


def _sample_aim2_crop_batch(
    records: List[dict],
    indices: List[int],
    cre_idx: List[int],
    loop_idx: List[int],
    act_te_idx: List[int],
    dead_te_idx: List[int],
    n_real: int,
    n_shuf: int,
    win_bp: int,
    bin_bp: int,
    rng: np.random.Generator,
):
    win_bins = win_bp // bin_bp
    seqs, ycs, yds, yls, mls, yts, mts, is_sh = [], [], [], [], [], [], [], []
    pos_twins = []
    for _ in range(n_real):
        u = rng.random()
        if u < 0.45 and cre_idx:
            rec = records[cre_idx[rng.integers(len(cre_idx))]]
            p_bins = np.nonzero(rec["y_cre"] > 0.5)[0]
            cb = int(p_bins[rng.integers(len(p_bins))]) + int(rng.integers(-10, 11))
        elif u < 0.65 and loop_idx:
            rec = records[loop_idx[rng.integers(len(loop_idx))]]
            p_bins = np.nonzero(rec["y_loop"] > 0.5)[0]
            cb = int(p_bins[rng.integers(len(p_bins))]) + int(rng.integers(-8, 9))
        elif u < 0.77 and act_te_idx:
            rec = records[act_te_idx[rng.integers(len(act_te_idx))]]
            p_bins = np.nonzero((rec["y_te_cre"] > 0.5) & (rec["m_te"] > 0.5))[0]
            cb = int(p_bins[rng.integers(len(p_bins))]) + int(rng.integers(-6, 7))
        elif u < 0.88 and dead_te_idx:
            rec = records[dead_te_idx[rng.integers(len(dead_te_idx))]]
            p_bins = np.nonzero((rec["y_te_cre"] < 0.5) & (rec["m_te"] > 0.5))[0]
            cb = int(p_bins[rng.integers(len(p_bins))]) + int(rng.integers(-6, 7))
        else:
            rec = records[indices[rng.integers(len(indices))]]
            cb = int(rng.integers(win_bins // 2, len(rec["y_cre"]) - win_bins // 2))

        total_bins = len(rec["y_cre"])
        bs = int(np.clip(cb - win_bins // 2, 0, total_bins - win_bins))
        be = bs + win_bins
        arr = rec["seq_u8"][bs * bin_bp : be * bin_bp]
        yc, yd, yl = rec["y_cre"][bs:be], rec["y_dark"][bs:be], rec["y_loop"][bs:be]
        ml = np.full(win_bins, rec["m_loop"], dtype=np.float32)
        yt, mt = rec["y_te_cre"][bs:be], rec["m_te"][bs:be]
        if rng.random() < 0.5:
            arr = rc_u8(arr)
            yc, yd, yl, ml, yt, mt = yc[::-1].copy(), yd[::-1].copy(), yl[::-1].copy(), ml[::-1].copy(), yt[::-1].copy(), mt[::-1].copy()
        seqs.append(arr); ycs.append(yc); yds.append(yd); yls.append(yl); mls.append(ml); yts.append(yt); mts.append(mt)
        is_sh.append(0.0)
        if yc.sum() > 0 or yl.sum() > 0 or yt.sum() > 0:
            pos_twins.append((arr, mt))

    z = np.zeros(win_bins, dtype=np.float32)
    o = np.ones(win_bins, dtype=np.float32)
    for j in range(n_shuf):
        src_arr, src_mt = pos_twins[rng.integers(len(pos_twins))] if pos_twins else (seqs[j % n_real], mts[j % n_real])
        seqs.append(shuffle_50bp(src_arr, rng, mode="mixed", block=bin_bp))
        ycs.append(z); yds.append(z); yls.append(z); mls.append(o)
        yts.append(z); mts.append(np.maximum(src_mt, 0.5))
        is_sh.append(1.0)
    return seqs, ycs, yds, yls, mls, yts, mts, is_sh


def train_aim2(data: dict, out_dir: str, device: torch.device, epochs_p1: int = 20, epochs_p2: int = 6) -> Tuple[Aim2LongRangeXAttn, dict]:
    print("\n================ STAGE 1: TRAIN MODEL A (Aim2LongRangeXAttn v9.2 Two-Phase) ================")
    t0 = time.time()
    records = data["records"]
    train_idx = data["train_idx"]
    val_idx = data["val_idx"]
    cre_idx = [i for i in train_idx if (records[i]["y_cre"] > 0.5).any()]
    loop_idx = [i for i in train_idx if records[i]["m_loop"] > 0.5 and (records[i]["y_loop"] > 0.5).any()]
    act_te_idx = [i for i in train_idx if ((records[i]["y_te_cre"] > 0.5) & (records[i]["m_te"] > 0.5)).any()]
    dead_te_idx = [i for i in train_idx if ((records[i]["y_te_cre"] < 0.5) & (records[i]["m_te"] > 0.5)).any()]
    loop_te_idx = [i for i in train_idx if records[i]["m_loop"] > 0.5]
    other_idx = [i for i in train_idx if records[i]["m_loop"] < 0.5]

    model = Aim2LongRangeXAttn(d_model=160, n_heads=4, n_layers=4, ffn_hidden=320, bin_bp=50, dropout=0.15).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[Aim2-v9.2] Params: {n_params:,} (~{n_params*2/1e6:.2f} MB fp16)")

    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=1.0e-2)
    s_p1, s_p2 = 130, 70
    total_steps = epochs_p1 * s_p1 + epochs_p2 * s_p2
    warmup_steps = min(150, total_steps // 10)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(warmup_steps, 1)
        prog = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    use_bf16 = (device.type == "cuda") and torch.cuda.is_bf16_supported() and (torch.cuda.get_device_capability(0)[0] >= 8)
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and not use_bf16))

    pos_w_cre = torch.tensor([3.0], device=device)
    pos_w_dark = torch.tensor([3.5], device=device)
    pos_w_loop = torch.tensor([2.5], device=device)
    pos_w_te = torch.tensor([3.5], device=device)

    rng = np.random.default_rng(42)
    best_score = -1.0
    best_state = None
    best_metrics = None
    total_ep = epochs_p1 + epochs_p2

    for ep in range(1, total_ep + 1):
        is_p2 = ep > epochs_p1
        n_steps = s_p2 if is_p2 else s_p1
        model.train()
        loss_sum = 0.0
        for _ in range(n_steps):
            if not is_p2:
                # Phase 1: fast sharp-motif learning on 2,000 bp enriched crops (24 real + 8 shuf)
                seqs, ycs, yds, yls, mls, yts, mts, is_shuf = _sample_aim2_crop_batch(
                    records, train_idx, cre_idx, loop_idx, act_te_idx, dead_te_idx,
                    n_real=20, n_shuf=12, win_bp=2000, bin_bp=50, rng=rng,
                )
            else:
                # Phase 2: full 30,000 bp RoPE + TSS+-2kb Cross-Attention (6 real + 2 shuf)
                n_real, n_shuf = 6, 2
                chosen = []
                for _j in range(n_real):
                    if rng.random() < 0.72 and loop_te_idx:
                        chosen.append(loop_te_idx[rng.integers(len(loop_te_idx))])
                    elif other_idx:
                        chosen.append(other_idx[rng.integers(len(other_idx))])
                    else:
                        chosen.append(train_idx[rng.integers(len(train_idx))])
                seqs, ycs, yds, yls, mls, yts, mts, is_shuf = [], [], [], [], [], [], [], []
                for idx in chosen:
                    rec = records[idx]
                    arr = rec["seq_u8"]
                    yc, yd, yl, yt, mt = rec["y_cre"], rec["y_dark"], rec["y_loop"], rec["y_te_cre"], rec["m_te"]
                    ml = np.full_like(yc, rec["m_loop"])
                    if rng.random() < 0.5:
                        arr = rc_u8(arr)
                        yc, yd, yl, ml, yt, mt = yc[::-1].copy(), yd[::-1].copy(), yl[::-1].copy(), ml[::-1].copy(), yt[::-1].copy(), mt[::-1].copy()
                    seqs.append(arr); ycs.append(yc); yds.append(yd); yls.append(yl); mls.append(ml); yts.append(yt); mts.append(mt)
                    is_shuf.append(0.0)
                nb = len(ycs[0])
                zb, ob = np.zeros(nb, dtype=np.float32), np.ones(nb, dtype=np.float32)
                for j in range(n_shuf):
                    seqs.append(shuffle_50bp(seqs[j % n_real], rng, mode="mixed", block=50))
                    ycs.append(zb); yds.append(zb); yls.append(zb); mls.append(ob)
                    yts.append(zb); mts.append(ob)
                    is_shuf.append(1.0)

            n_bins = len(ycs[0])
            x = u8_to_onehot_torch(torch.from_numpy(np.stack(seqs, axis=0)).to(device, non_blocking=True))
            yc_t = torch.from_numpy(np.stack(ycs, axis=0)).to(device, non_blocking=True)
            yd_t = torch.from_numpy(np.stack(yds, axis=0)).to(device, non_blocking=True)
            yl_t = torch.from_numpy(np.stack(yls, axis=0)).to(device, non_blocking=True)
            ml_t = torch.from_numpy(np.stack(mls, axis=0)).to(device, non_blocking=True)
            yt_t = torch.from_numpy(np.stack(yts, axis=0)).to(device, non_blocking=True)
            mt_t = torch.from_numpy(np.stack(mts, axis=0)).to(device, non_blocking=True)
            sh_mask = torch.tensor(is_shuf, device=device, dtype=torch.float32).unsqueeze(-1)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
                out = model(x, rc_avg=False, return_features=True)
                # Clean class-balanced BCE (preserves sharp recall + well-calibrated logits!)
                l_cre = F.binary_cross_entropy_with_logits(out["cre_logits"], yc_t, pos_weight=pos_w_cre)
                l_dark = F.binary_cross_entropy_with_logits(out["dark_logits"], yd_t, pos_weight=pos_w_dark)
                l_loop_r = F.binary_cross_entropy_with_logits(out["loop_logits"], yl_t, pos_weight=pos_w_loop, reduction="none")
                l_loop = (l_loop_r * ml_t).sum() / ml_t.sum().clamp(min=1.0)
                l_te_r = F.binary_cross_entropy_with_logits(out["te_cre_logits"], yt_t, pos_weight=pos_w_te, reduction="none")
                l_te = (l_te_r * mt_t).sum() / mt_t.sum().clamp(min=1.0)

                # Mild soft-margin null boost on shuffled twins (BCE already targets 0!)
                sh_pen = 0.0
                for k in ("cre_logits", "dark_logits", "loop_logits", "te_cre_logits"):
                    p_sh = torch.sigmoid(out[k].float()) * sh_mask
                    sh_pen = sh_pen + (F.relu(p_sh - 0.08) ** 2).sum() / (sh_mask.sum() * n_bins).clamp(min=1.0)

                # P4 active TE-CRE vs silent dead TE contrastive margin loss
                te_emb = out["te_emb"]
                act_m = (yt_t > 0.5) & (mt_t > 0.5) & (sh_mask < 0.5)
                dead_m = (yt_t < 0.5) & (mt_t > 0.5) & (sh_mask < 0.5)
                l_te_con = torch.tensor(0.0, device=device)
                if act_m.any() and dead_m.any():
                    a_mean = F.normalize(te_emb[act_m].mean(dim=0, keepdim=True), dim=-1)
                    d_mean = F.normalize(te_emb[dead_m].mean(dim=0, keepdim=True), dim=-1)
                    l_te_con = F.relu((a_mean * d_mean).sum() - 0.05) + 0.3 * (
                        F.relu((te_emb[act_m] * d_mean).sum(dim=-1) - 0.1).mean()
                        + F.relu((te_emb[dead_m] * a_mean).sum(dim=-1) - 0.1).mean()
                    )

                loss = 1.0 * l_cre + 0.45 * l_dark + 0.75 * l_loop + 0.70 * l_te + 0.25 * l_te_con + 0.45 * sh_pen

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            loss_sum += float(loss.item())

        if ep in (1, 5, 10, 15, epochs_p1, epochs_p1 + 2, epochs_p1 + 4, total_ep):
            m = eval_aim2(model, records, val_idx, device)
            phase = "P2-30kb" if is_p2 else "P1-2kb "
            min_drop = min(m["cre_pos_shuf_drop_block_permute"], m["cre_pos_shuf_drop_within_block"])
            drop_bonus = min(max(min_drop, 0.0), 0.90) * 0.20
            comp = (
                0.35 * (0.0 if math.isnan(m["cre_auroc"]) else m["cre_auroc"])
                + 0.20 * (0.0 if math.isnan(m["cre_prauc"]) else m["cre_prauc"])
                + 0.20 * (0.0 if math.isnan(m["loop_auroc"]) else m["loop_auroc"])
                + 0.25 * (0.0 if math.isnan(m["te_cre_auroc"]) else m["te_cre_auroc"])
                + drop_bonus
            )
            print(
                f"  [{phase} Ep {ep:02d}/{total_ep}] loss={loss_sum/n_steps:.4f} | "
                f"CRE AUC={m['cre_auroc']:.3f} PR={m['cre_prauc']:.3f} F1={m['cre_best_f1']:.3f} | "
                f"Dark AUC={m['dark_auroc']:.3f} | "
                f"Loop AUC={m['loop_auroc']:.3f} FE20={m['loop_tss2kb_enrichment_top20']:.2f}x | "
                f"TE AUC={m['te_cre_auroc']:.3f} lift={m['te_cre_lift']:.2f}x | "
                f"ShufDrop perm={m['cre_pos_shuf_drop_block_permute']:.3f} with={m['cre_pos_shuf_drop_within_block']:.3f}"
            )
            if comp > best_score:
                best_score = comp
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_metrics = m

    model.load_state_dict(best_state)
    best_metrics["train_seconds"] = round(time.time() - t0, 1)
    best_metrics["n_params"] = n_params
    best_metrics["n_train_loci"] = len(train_idx)
    best_metrics["split_summary"] = data["split_summary"]
    ckpt_path = os.path.join(out_dir, "aim2_v9_longrange_xattn.pt")
    save_aim2(model, ckpt_path, metadata={"metrics": best_metrics, "model": "Aim2LongRangeXAttn"})
    best_metrics["file_bytes"] = os.path.getsize(ckpt_path)
    best_metrics["sha256"] = sha256_file(ckpt_path)
    print(f"[Aim2-v9.1] Saved {ckpt_path} ({best_metrics['file_bytes']/1e6:.2f} MB) in {best_metrics['train_seconds']}s")
    return model, best_metrics


# =====================================================================
# MODEL B: Aim3SiameseMultiClade (Maize + 2,800 Rice/Ath eQTL, 2001 bp)
# =====================================================================
def load_aim3_data(data_root: str) -> dict:
    a3 = os.path.join(data_root, "aim3")
    mz_npz_p = os.path.join(a3, "maize_2bit.npz")
    eq_npz_p = os.path.join(a3, "eqtl_2bit.npz")

    if os.path.exists(mz_npz_p) and os.path.exists(eq_npz_p):
        mz = np.load(mz_npz_p, allow_pickle=True)
        n_uniq = int(mz["n_uniq"])
        big_mz = unpack_4base(mz["packed"], mz["n_idx"], n_uniq * 2001).reshape(n_uniq, 2001)
        uids = mz["uids"]
        mz_ref = big_mz[uids].copy()
        mz_alt = mz_ref.copy()
        mz_alt[:, 1000] = mz["alt_base"]
        mz_chrom = mz["chrom"].astype(str)
        mz_pos = mz["pos_bp"].astype(np.int64)
        mz_block = pd.Series([f"{c}:{p // 5000}" for c, p in zip(mz_chrom, mz_pos)])
        m_w = (1.0 / np.maximum(mz_block.map(mz_block.value_counts()).values.astype(np.float32), 1.0)).astype(np.float32)
        maize_all = {
            "clade": "maize",
            "chrom": mz_chrom,
            "pos_bp": mz_pos,
            "ref_u8": mz_ref,
            "alt_u8": mz_alt,
            "beta": mz["beta"].astype(np.float32),
            "sign": mz["sign"].astype(np.float32),
            "strong": mz["strong"].astype(np.float32),
            "abs_eff": np.abs(mz["beta"]).astype(np.float32),
            "weight": m_w,
        }

        eq = np.load(eq_npz_p, allow_pickle=True)
        n_eq = int(eq["n_rows"])
        eq_ref = unpack_4base(eq["packed"], eq["n_idx"], n_eq * 2001).reshape(n_eq, 2001)
        eq_alt = eq_ref.copy()
        eq_alt[:, 1000] = eq["alt_base"]
        eq_clade = eq["clade"].astype(str)
        eq_chrom = eq["chrom"].astype(str)
        eq_pos = eq["pos_bp"].astype(np.int64)
        eq_beta = eq["beta"].astype(np.float32)
        eq_sign = eq["sign"].astype(np.float32)
        eq_strong = eq["strong"].astype(np.float32)

        def _slice_eq(cname: str):
            m = eq_clade == cname
            return {
                "clade": cname,
                "chrom": eq_chrom[m],
                "pos_bp": eq_pos[m],
                "ref_u8": eq_ref[m].copy(),
                "alt_u8": eq_alt[m].copy(),
                "beta": eq_beta[m].copy(),
                "sign": eq_sign[m].copy(),
                "strong": eq_strong[m].copy(),
                "abs_eff": np.abs(eq_beta[m]).astype(np.float32),
                "weight": np.ones(int(m.sum()), dtype=np.float32),
            }

        rice_all = _slice_eq("monocot_rice")
        ath_all = _slice_eq("dicot_arabidopsis")
    else:
        v = pd.read_parquet(os.path.join(a3, "variants.parquet"))
        l = pd.read_parquet(os.path.join(a3, "labels.parquet"))
        assert (v["variant_id"].values == l["variant_id"].values).all(), "Maize variants/labels order mismatch!"

        m_chrom = v["chrom"].astype(str).values
        m_pos = v["pos_bp"].values.astype(np.int64)
        m_block = pd.Series([f"{c}:{p // 5000}" for c, p in zip(m_chrom, m_pos)])
        b_cnt = m_block.map(m_block.value_counts()).values.astype(np.float32)
        m_w = 1.0 / np.maximum(b_cnt, 1.0)

        def _pack_df(df: pd.DataFrame, betas: np.ndarray, signs: np.ndarray, strong: np.ndarray, weights: np.ndarray, clade_name: str):
            n = len(df)
            ref_arr = np.empty((n, 2001), dtype=np.uint8)
            alt_arr = np.empty((n, 2001), dtype=np.uint8)
            for i, (rs, as_) in enumerate(zip(df["ref_seq_2kb"].values, df["alt_seq_2kb"].values)):
                ref_arr[i] = encode_seq_u8(rs)[:2001]
                alt_arr[i] = encode_seq_u8(as_)[:2001]
            return {
                "clade": clade_name,
                "chrom": df["chrom"].astype(str).values,
                "pos_bp": df["pos_bp"].values.astype(np.int64),
                "ref_u8": ref_arr,
                "alt_u8": alt_arr,
                "beta": betas.astype(np.float32),
                "sign": signs.astype(np.float32),
                "strong": strong.astype(np.float32),
                "abs_eff": np.abs(betas).astype(np.float32),
                "weight": weights.astype(np.float32),
            }

        maize_all = _pack_df(v, l["effect_beta"].values, l["effect_sign"].values, l["is_strong_effect"].values, m_w, "maize")
        eqtl = pd.read_parquet(os.path.join(a3, "train_cross_species_eqtl.parquet"))
        rice_df = eqtl[eqtl["species_clade"] == "monocot_rice"].reset_index(drop=True)
        ath_df = eqtl[eqtl["species_clade"] == "dicot_arabidopsis"].reset_index(drop=True)
        rice_all = _pack_df(rice_df, rice_df["effect_beta"].values, rice_df["effect_sign"].values, rice_df["is_strong_effect"].values, np.ones(len(rice_df), dtype=np.float32), "monocot_rice")
        ath_all = _pack_df(ath_df, ath_df["effect_beta"].values, ath_df["effect_sign"].values, ath_df["is_strong_effect"].values, np.ones(len(ath_df), dtype=np.float32), "dicot_arabidopsis")

    maize_val_mask = maize_all["chrom"] == "chr7"
    maize_tr_idx = np.nonzero(~maize_val_mask)[0]
    maize_val_idx = np.nonzero(maize_val_mask)[0]
    maize_all["weight"][maize_tr_idx] /= max(maize_all["weight"][maize_tr_idx].mean(), 1e-8)

    seen = set()
    maize_val_uniq = []
    for idx in maize_val_idx:
        key = (maize_all["chrom"][idx], int(maize_all["pos_bp"][idx]), int(maize_all["ref_u8"][idx, 1000]), int(maize_all["alt_u8"][idx, 1000]))
        if key not in seen:
            seen.add(key)
            maize_val_uniq.append(int(idx))
    maize_val_uniq = np.array(maize_val_uniq, dtype=np.int64)

    rice_val_mask = np.isin(rice_all["chrom"], ["chr11", "chr12"])
    rice_tr_idx = np.nonzero(~rice_val_mask)[0]
    rice_val_idx = np.nonzero(rice_val_mask)[0]

    ath_val_mask = ath_all["chrom"] == "chr5"
    ath_tr_idx = np.nonzero(~ath_val_mask)[0]
    ath_val_idx = np.nonzero(ath_val_mask)[0]

    print(
        f"[Aim3 Data] Maize: train={len(maize_tr_idx)}, val(chr7)={len(maize_val_idx)} (uniq={len(maize_val_uniq)}) | "
        f"Rice eQTL: train={len(rice_tr_idx)}, val(chr11/12)={len(rice_val_idx)} | "
        f"Ath eQTL: train={len(ath_tr_idx)}, val(chr5)={len(ath_val_idx)}"
    )
    return {
        "maize": (maize_all, maize_tr_idx, maize_val_idx, maize_val_uniq),
        "rice": (rice_all, rice_tr_idx, rice_val_idx),
        "ath": (ath_all, ath_tr_idx, ath_val_idx),
    }


@torch.no_grad()
def eval_aim3_split(
    model: Aim3SiameseMultiClade,
    ds: dict,
    idx: np.ndarray,
    device: torch.device,
    seed: int = 999,
    batch_size: int = 128,
) -> dict:
    model.eval()
    rng = np.random.default_rng(seed)
    ref_s = ds["ref_u8"][idx]
    alt_s = ds["alt_u8"][idx]
    beta = ds["beta"][idx]
    sign_y = (ds["sign"][idx] > 0).astype(np.int32)
    strong_y = ds["strong"][idx].astype(np.int32)
    abs_y = ds["abs_eff"][idx]

    # Build GC-preserving 50-bp flank-shuffled null pairs (protect center +-2 bp)
    n = len(idx)
    sref_p = np.empty_like(ref_s)
    salt_p = np.empty_like(alt_s)
    sref_w = np.empty_like(ref_s)
    salt_w = np.empty_like(alt_s)
    for i in range(n):
        sref_p[i], salt_p[i] = flank_shuffle_pair_u8(ref_s[i], alt_s[i], center=1000, protect_half=2, rng=rng, mode="permute", block=50)
        sref_w[i], salt_w[i] = flank_shuffle_pair_u8(ref_s[i], alt_s[i], center=1000, protect_half=2, rng=rng, mode="within", block=50)

    def _run(r_arr, a_arr):
        eff_l, abs_l, str_l, gate_l = [], [], [], []
        for s in range(0, len(r_arr), batch_size):
            rx = u8_to_onehot_torch(torch.from_numpy(r_arr[s : s + batch_size]).to(device))
            ax = u8_to_onehot_torch(torch.from_numpy(a_arr[s : s + batch_size]).to(device))
            o = model(rx, ax, rc_avg=True, return_aux=True)
            eff_l.append(o["signed_score"].float().cpu().numpy())
            abs_l.append(o["abs_score"].float().cpu().numpy())
            str_l.append(torch.sigmoid(o["strong_logit"]).float().cpu().numpy())
            gate_l.append(o["flank_gate"].float().cpu().numpy())
        return np.concatenate(eff_l), np.concatenate(abs_l), np.concatenate(str_l), np.concatenate(gate_l)

    eff, absp, strp, gate_c = _run(ref_s, alt_s)
    eff_sw, _, _, _ = _run(alt_s, ref_s)
    eff_p, _, _, gate_p = _run(sref_p, salt_p)
    eff_w, _, _, gate_w = _run(sref_w, salt_w)

    mean_abs = float(np.mean(np.abs(eff)))
    collapse_p = 1.0 - float(np.mean(np.abs(eff_p))) / max(mean_abs, 1e-8)
    collapse_w = 1.0 - float(np.mean(np.abs(eff_w))) / max(mean_abs, 1e-8)
    decorr_p = 1.0 - abs(safe_spearman(eff, eff_p))
    decorr_w = 1.0 - abs(safe_spearman(eff, eff_w))

    return {
        "n": int(n),
        "signed_auroc": safe_auroc(sign_y, eff),
        "beta_spearman": safe_spearman(beta, eff),
        "strong_auroc": safe_auroc(strong_y, strp),
        "abs_spearman": safe_spearman(abs_y, absp),
        "swap_antisymmetry_corr": safe_corr(eff, -eff_sw),
        "swap_corr_raw": safe_corr(eff, eff_sw),
        "max_swap_residual": float(np.max(np.abs(eff + eff_sw))),
        "flank_shuffle_collapse_permute": collapse_p,
        "flank_shuffle_collapse_within": collapse_w,
        "flank_shuffle_decorr_permute": decorr_p,
        "flank_shuffle_decorr_within": decorr_w,
        "flank_gate_clean_mean": float(gate_c.mean()),
        "flank_gate_shuf_mean": float(0.5 * (gate_p.mean() + gate_w.mean())),
    }


def train_aim3(data: dict, out_dir: str, device: torch.device, epochs: int = 18, steps_per_epoch: int = 110) -> Tuple[Aim3SiameseMultiClade, dict]:
    print("\n================ STAGE 2: TRAIN MODEL B (Aim3SiameseMultiClade) ================")
    t0 = time.time()
    maize_all, mz_tr, mz_val, mz_val_uniq = data["maize"]
    rice_all, ri_tr, ri_val = data["rice"]
    ath_all, at_tr, at_val = data["ath"]

    # Inverse 5-kb block de-LD sampling probabilities for Maize train
    mz_prob = maize_all["weight"][mz_tr].astype(np.float64)
    mz_prob /= mz_prob.sum()

    model = Aim3SiameseMultiClade(
        d_model=128, n_heads=4, n_ctx_layers=2, ffn_hidden=256, window_bp=2001, local_half_bp=128, dropout=0.22
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[Aim3-v9] Params: {n_params:,} (~{n_params*2/1e6:.2f} MB fp16)")

    opt = torch.optim.AdamW(model.parameters(), lr=1.0e-3, weight_decay=2.0e-2)
    total_steps = epochs * steps_per_epoch
    warmup_steps = min(150, total_steps // 10)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(warmup_steps, 1)
        prog = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    use_bf16 = (device.type == "cuda") and torch.cuda.is_bf16_supported() and (torch.cuda.get_device_capability(0)[0] >= 8)
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and not use_bf16))

    pos_w_strong = torch.tensor([3.0], device=device)
    rng = np.random.default_rng(123)
    best_score = -1e9
    best_state = None
    best_metrics = None

    def _draw_clade(ds, tr_idx, k, probs=None):
        sel = rng.choice(tr_idx, size=k, replace=True, p=probs)
        r = ds["ref_u8"][sel].copy()
        a = ds["alt_u8"][sel].copy()
        b = ds["beta"][sel].copy()
        sg = ds["sign"][sel].copy()
        st = ds["strong"][sel].copy()
        ab = ds["abs_eff"][sel].copy()
        for i in range(k):
            if rng.random() < 0.5:
                r[i] = rc_u8(r[i])
                a[i] = rc_u8(a[i])
            if rng.random() < 0.5:
                r[i], a[i] = a[i], r[i]
                b[i] = -b[i]
                sg[i] = -sg[i]
        return r, a, b, sg, st, ab

    for ep in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        for _ in range(steps_per_epoch):
            # Clade-balanced batch: 48 Maize (de-LD weighted) + 24 Rice eQTL + 24 Ath eQTL = 96 real pairs
            rm, am, bm, sgm, stm, abm = _draw_clade(maize_all, mz_tr, 48, probs=mz_prob)
            rr, ar, br, sgr, str_, abr = _draw_clade(rice_all, ri_tr, 24)
            ra, aa, ba, sga, sta, aba = _draw_clade(ath_all, at_tr, 24)

            ref_c = np.concatenate([rm, rr, ra], axis=0)
            alt_c = np.concatenate([am, ar, aa], axis=0)
            beta_c = np.concatenate([bm, br, ba], axis=0)
            sign_c = (np.concatenate([sgm, sgr, sga], axis=0) > 0).astype(np.float32)
            strong_c = np.concatenate([stm, str_, sta], axis=0)
            abs_c = np.concatenate([abm, abr, aba], axis=0)

            # Build 48 matched 50-bp flank-shuffled null pairs (24 Maize, 12 Rice, 12 Ath)
            sh_sel = np.concatenate([
                rng.choice(np.arange(0, 48), size=24, replace=False),
                rng.choice(np.arange(48, 72), size=12, replace=False),
                rng.choice(np.arange(72, 96), size=12, replace=False),
            ])
            ref_sh = np.empty((48, 2001), dtype=np.uint8)
            alt_sh = np.empty((48, 2001), dtype=np.uint8)
            for j, si in enumerate(sh_sel):
                ref_sh[j], alt_sh[j] = flank_shuffle_pair_u8(
                    ref_c[si], alt_c[si], center=1000, protect_half=2, rng=rng, mode="mixed", block=50
                )

            rx_c = u8_to_onehot_torch(torch.from_numpy(ref_c).to(device, non_blocking=True))
            ax_c = u8_to_onehot_torch(torch.from_numpy(alt_c).to(device, non_blocking=True))
            rx_s = u8_to_onehot_torch(torch.from_numpy(ref_sh).to(device, non_blocking=True))
            ax_s = u8_to_onehot_torch(torch.from_numpy(alt_sh).to(device, non_blocking=True))

            by_t = torch.from_numpy(beta_c).to(device, non_blocking=True)
            sy_t = torch.from_numpy(sign_c).to(device, non_blocking=True)
            sty_t = torch.from_numpy(strong_c).to(device, non_blocking=True)
            aby_t = torch.from_numpy(abs_c).to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
                oc = model(rx_c, ax_c, rc_avg=False, return_aux=True)
                os_ = model(rx_s, ax_s, rc_avg=False, return_aux=True)

                eff_c = oc["signed_score"].float()
                eff_s = os_["signed_score"].float()
                temp = model.log_sign_temp.float().clamp(-2.0, 4.0).exp()

                l_beta = F.huber_loss(eff_c, by_t, delta=0.5)
                l_sign = F.binary_cross_entropy_with_logits(eff_c * temp, sy_t)
                l_strong = F.binary_cross_entropy_with_logits(oc["strong_logit"].float(), sty_t, pos_weight=pos_w_strong)
                l_abs = F.huber_loss(oc["abs_score"].float(), aby_t, delta=0.5)

                # Strong P5 flank-shuffled null-pair collapse loss across ALL 3 clades
                l_shuf_eff = 4.0 * (eff_s ** 2).mean() + 2.0 * eff_s.abs().mean()
                l_shuf_str = F.binary_cross_entropy_with_logits(os_["strong_logit"].float(), torch.zeros_like(eff_s))
                gate_c = oc["flank_gate"].float().clamp(1e-5, 1.0 - 1e-5)
                gate_s = os_["flank_gate"].float().clamp(1e-5, 1.0 - 1e-5)
                l_gate = 2.0 * (-torch.log(1.0 - gate_s)).mean() + 0.35 * (-torch.log(gate_c)).mean()

                loss = 1.0 * l_beta + 0.85 * l_sign + 0.45 * l_strong + 0.35 * l_abs + 1.5 * l_shuf_eff + 0.5 * l_shuf_str + 0.6 * l_gate

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            loss_sum += float(loss.item())

        if ep in (1, 4, 8, 12, 15, epochs):
            m_mz = eval_aim3_split(model, maize_all, mz_val, device, seed=901)
            m_mz_u = eval_aim3_split(model, maize_all, mz_val_uniq, device, seed=902)
            m_ri = eval_aim3_split(model, rice_all, ri_val, device, seed=903)
            m_at = eval_aim3_split(model, ath_all, at_val, device, seed=904)

            macro_auc = (m_mz["signed_auroc"] + m_ri["signed_auroc"] + m_at["signed_auroc"]) / 3.0
            macro_rho = (m_mz["beta_spearman"] + m_ri["beta_spearman"] + m_at["beta_spearman"]) / 3.0
            min_col = min(
                m_mz["flank_shuffle_collapse_permute"], m_mz["flank_shuffle_collapse_within"],
                m_ri["flank_shuffle_collapse_permute"], m_at["flank_shuffle_collapse_permute"],
            )
            col_bonus = min(max(min_col, 0.0), 0.90) * 0.12
            comp = 0.55 * macro_auc + 0.35 * macro_rho + col_bonus
            print(
                f"  [Ep {ep:02d}/{epochs}] loss={loss_sum/steps_per_epoch:.4f} | "
                f"MZ AUC={m_mz['signed_auroc']:.3f} rho={m_mz['beta_spearman']:.3f} str={m_mz['strong_auroc']:.3f} col={m_mz['flank_shuffle_collapse_permute']:.2f}/{m_mz['flank_shuffle_collapse_within']:.2f} | "
                f"RI AUC={m_ri['signed_auroc']:.3f} rho={m_ri['beta_spearman']:.3f} col={m_ri['flank_shuffle_collapse_permute']:.2f} | "
                f"AT AUC={m_at['signed_auroc']:.3f} rho={m_at['beta_spearman']:.3f} col={m_at['flank_shuffle_collapse_permute']:.2f} | "
                f"gate={m_mz['flank_gate_clean_mean']:.2f}/{m_mz['flank_gate_shuf_mean']:.2f}"
            )
            if comp > best_score:
                best_score = comp
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_metrics = {
                    "maize_chr7": m_mz,
                    "maize_chr7_unique": m_mz_u,
                    "rice_val_chr11_12": m_ri,
                    "arabidopsis_val_chr5": m_at,
                    "macro_signed_auroc": macro_auc,
                    "macro_beta_spearman": macro_rho,
                    "swap_antisymmetry_corr": m_mz["swap_antisymmetry_corr"],
                    "max_swap_residual": max(m_mz["max_swap_residual"], m_ri["max_swap_residual"], m_at["max_swap_residual"]),
                    "best_epoch": ep,
                }

    model.load_state_dict(best_state)
    best_metrics["train_seconds"] = round(time.time() - t0, 1)
    best_metrics["n_params"] = n_params
    ckpt_path = os.path.join(out_dir, "aim3_v9_siamese_multiclade.pt")
    save_aim3(model, ckpt_path, metadata={"metrics": best_metrics, "model": "Aim3SiameseMultiClade"})
    best_metrics["file_bytes"] = os.path.getsize(ckpt_path)
    best_metrics["sha256"] = sha256_file(ckpt_path)
    print(f"[Aim3-v9] Saved {ckpt_path} ({best_metrics['file_bytes']/1e6:.2f} MB) in {best_metrics['train_seconds']}s")
    return model, best_metrics


# =====================================================================
# MODEL C: Aim4GazingCRISPR (200 dual-clade 30 kb loci, stratified split)
# =====================================================================
def load_aim4_data(data_root: str, bin_bp: int = 50, seed: int = 42) -> dict:
    a4 = os.path.join(data_root, "aim4")
    loci = pd.read_parquet(os.path.join(a4, "gazing_loci.parquet"))
    lbl = pd.read_parquet(os.path.join(a4, "gazing_train_labels.parquet"))
    exons = pd.read_parquet(os.path.join(a4, "gazing_exons.parquet"))
    fa_u8 = load_2bit_dict(a4, "gazing_2bit.npz", "gazing_sequences.fa")

    lbl_g = {k: g for k, g in lbl.groupby("locus_id")}
    ex_g = {k: g[["rel_start_bp", "rel_end_bp"]].values for k, g in exons.groupby("locus_id")}
    dz_map = {"LOCKED": 0, "PARTIAL": 1, "RELAXED": 2}

    records = []
    strata = []
    for row in loci.itertuples():
        lid = row.locus_id
        arr_full = fa_u8.get(lid)
        if arr_full is None:
            continue
        n_bins = len(arr_full) // bin_bp
        arr = arr_full[: n_bins * bin_bp]

        exon_cov = np.zeros(n_bins, dtype=np.float32)
        ex_arr = ex_g.get(lid)
        if ex_arr is not None:
            for s, e in ex_arr:
                bs, be = max(0, int(s) // bin_bp), min(n_bins, (int(e) + bin_bp - 1) // bin_bp)
                if be > bs:
                    exon_cov[bs:be] = 1.0

        y_any = np.zeros(n_bins, dtype=np.float32)
        y_dark = np.zeros(n_bins, dtype=np.float32)
        y_nct = np.zeros(n_bins, dtype=np.float32)
        y_loop = np.zeros(n_bins, dtype=np.float32)
        y_starr = np.zeros(n_bins, dtype=np.float32)

        has_locus_lbl = 0.0
        rna_lock = 0.0
        dz_cls = 1  # PARTIAL default if unlabeled
        rna_breadth = 0.0

        g = lbl_g.get(lid)
        if g is not None and len(g) > 0:
            has_locus_lbl = 1.0
            rna_lock = float(g["is_locked_zone"].mean() >= 0.5)
            dz_mode = g["dosage_zone"].value_counts().index[0]
            dz_cls = dz_map.get(dz_mode, 1)
            rna_breadth = float(np.clip(g["locus_rna_breadth"].iloc[0], 0.0, 1.0))
            strata.append(dz_mode)
            for r in g.itertuples():
                bs = max(0, int(r.rel_start_bp) // bin_bp)
                be = min(n_bins, max(bs + 1, (int(r.rel_end_bp) + bin_bp - 1) // bin_bp))
                valid = exon_cov[bs:be] < 0.5
                if valid.any():
                    y_any[bs:be][valid] = 1.0
                    if int(r.is_dark_cre) == 1:
                        y_dark[bs:be][valid] = 1.0
                    if int(r.has_cns) == 0:
                        y_nct[bs:be][valid] = 1.0
                    if int(r.has_3d_loop) == 1:
                        y_loop[bs:be][valid] = 1.0
                    if int(r.has_starr_enhancer) == 1:
                        y_starr[bs:be][valid] = 1.0
        else:
            strata.append("NONE")

        records.append({
            "locus_id": lid,
            "seq_u8": arr,
            "y_any": y_any,
            "y_dark": y_dark,
            "y_nct": y_nct,
            "y_loop": y_loop,
            "y_starr": y_starr,
            "has_locus_lbl": has_locus_lbl,
            "rna_lock": rna_lock,
            "dz_cls": dz_cls,
            "rna_breadth": rna_breadth,
        })

    # Stratified deterministic 80/20 locus-group split
    rng = np.random.default_rng(seed)
    by_st: Dict[str, List[int]] = {}
    for i, s in enumerate(strata):
        by_st.setdefault(s, []).append(i)
    train_idx, val_idx = [], []
    for s in sorted(by_st.keys()):
        ids = by_st[s].copy()
        rng.shuffle(ids)
        if s == "NONE":
            train_idx.extend(ids)
            continue
        nv = max(1, int(round(0.20 * len(ids))))
        val_idx.extend(ids[:nv])
        train_idx.extend(ids[nv:])

    print(f"[Aim4 Data] Total={len(records)} | train={len(train_idx)} | val={len(val_idx)} (stratified locus-group split)")
    return {"records": records, "train_idx": train_idx, "val_idx": val_idx}


@torch.no_grad()
def eval_aim4(model: Aim4GazingCRISPR, records: List[dict], val_idx: List[int], device: torch.device, bin_bp: int = 50, seed: int = 777) -> dict:
    model.eval()
    rng = np.random.default_rng(seed)
    keys = ["any", "dark", "non_cns_te", "loop", "starr"]
    ys = {k: [] for k in keys}
    ps = {k: [] for k in keys}
    lock_y, lock_p, lock_sh_p = [], [], []
    dz_y, dz_pred = [], []
    rb_y, rb_p = [], []
    pos_c, pos_sp, pos_sw = [], [], []

    for idx in val_idx:
        rec = records[idx]
        arr = rec["seq_u8"]
        n_bins = len(arr) // bin_bp
        arr_p = shuffle_50bp(arr, rng, mode="permute", block=bin_bp)
        arr_w = shuffle_50bp(arr, rng, mode="within", block=bin_bp)

        x = u8_to_onehot_torch(torch.from_numpy(np.stack([arr, arr_p, arr_w], axis=0)).to(device))
        out = model(x, rc_avg=True)
        ap = torch.sigmoid(out["any_cre_logits"][:, :n_bins]).float().cpu().numpy()
        dp = torch.sigmoid(out["dark_cre_logits"][:, :n_bins]).float().cpu().numpy()
        np_ = torch.sigmoid(out["non_cns_te_logits"][:, :n_bins]).float().cpu().numpy()
        lp = torch.sigmoid(out["loop_3d_logits"][:, :n_bins]).float().cpu().numpy()
        sp = torch.sigmoid(out["starr_active_logits"][:, :n_bins]).float().cpu().numpy()
        r_lock = torch.sigmoid(out["rna_lock_logit"]).float().cpu().numpy()
        dz_p = torch.softmax(out["dosage_logits"][0], dim=-1).float().cpu().numpy()
        rb = float(out["rna_breadth_pred"][0].float().cpu().item())

        ys["any"].append(rec["y_any"]); ps["any"].append(ap[0])
        ys["dark"].append(rec["y_dark"]); ps["dark"].append(dp[0])
        ys["non_cns_te"].append(rec["y_nct"]); ps["non_cns_te"].append(np_[0])
        ys["loop"].append(rec["y_loop"]); ps["loop"].append(lp[0])
        ys["starr"].append(rec["y_starr"]); ps["starr"].append(sp[0])

        cpos = rec["y_any"] > 0.5
        if cpos.any():
            pos_c.append(ap[0][cpos])
            pos_sp.append(ap[1][cpos])
            pos_sw.append(ap[2][cpos])

        if rec["has_locus_lbl"] > 0.5:
            lock_y.append(rec["rna_lock"])
            lock_p.append(r_lock[0])
            lock_sh_p.append(0.5 * (r_lock[1] + r_lock[2]))
            dz_y.append(rec["dz_cls"])
            dz_pred.append(int(np.argmax(dz_p)))
            rb_y.append(rec["rna_breadth"])
            rb_p.append(rb)

    m = {}
    for k in keys:
        yy, pp = np.concatenate(ys[k]), np.concatenate(ps[k])
        m[f"{k}_auroc"] = safe_auroc(yy, pp)
        m[f"{k}_prauc"] = safe_prauc(yy, pp)

    lock_y_a, lock_p_a, lock_s_a = np.array(lock_y), np.array(lock_p), np.array(lock_sh_p)
    m["rna_lock_auroc"] = safe_auroc(lock_y_a, lock_p_a)
    m["rna_lock_prauc"] = safe_prauc(lock_y_a, lock_p_a)
    m["dosage_3class_macro_f1"] = float(f1_score(dz_y, dz_pred, average="macro", zero_division=0)) if dz_y else 0.0
    m["rna_breadth_spearman"] = safe_spearman(np.array(rb_y), np.array(rb_p))

    cm = float(np.concatenate(pos_c).mean()) if pos_c else 0.0
    spm = float(np.concatenate(pos_sp).mean()) if pos_sp else 0.0
    swm = float(np.concatenate(pos_sw).mean()) if pos_sw else 0.0
    m["any_pos_shuf_drop_permute"] = (cm - spm) / max(cm, 1e-6)
    m["any_pos_shuf_drop_within"] = (cm - swm) / max(cm, 1e-6)
    lm = float(lock_p_a[lock_y_a > 0.5].mean()) if (lock_y_a > 0.5).any() else float(lock_p_a.mean())
    ls = float(lock_s_a[lock_y_a > 0.5].mean()) if (lock_y_a > 0.5).any() else float(lock_s_a.mean())
    m["rna_lock_shuf_drop"] = (lm - ls) / max(lm, 1e-6)
    m["n_val_loci"] = len(val_idx)
    return m


def train_aim4(data: dict, out_dir: str, device: torch.device, epochs: int = 28, steps_per_epoch: int = 30) -> Tuple[Aim4GazingCRISPR, dict]:
    print("\n================ STAGE 3: TRAIN MODEL C (Aim4GazingCRISPR) ================")
    t0 = time.time()
    records = data["records"]
    train_idx = data["train_idx"]
    val_idx = data["val_idx"]

    model = Aim4GazingCRISPR(d_model=128, n_heads=4, n_layers=4, ffn_hidden=256, bin_bp=50, dropout=0.25).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[Aim4-v9] Params: {n_params:,} (~{n_params*2/1e6:.2f} MB fp16)")

    opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=3e-2)
    total_steps = epochs * steps_per_epoch
    warmup_steps = min(80, total_steps // 10)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(warmup_steps, 1)
        prog = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    use_bf16 = (device.type == "cuda") and torch.cuda.is_bf16_supported() and (torch.cuda.get_device_capability(0)[0] >= 8)
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and not use_bf16))

    pw_any = torch.tensor([3.5], device=device)
    pw_dark = torch.tensor([3.5], device=device)
    pw_nct = torch.tensor([4.5], device=device)
    pw_loop = torch.tensor([4.5], device=device)
    pw_starr = torch.tensor([4.0], device=device)
    pw_lock = torch.tensor([2.2], device=device)

    rng = np.random.default_rng(77)
    best_score = -1.0
    best_state = None
    best_metrics = None
    n_real = 6
    n_shuf = 2

    for ep in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        for _ in range(steps_per_epoch):
            sel = rng.choice(train_idx, size=n_real, replace=True)
            seqs, ya, yd, yn, yl, ys_ = [], [], [], [], [], []
            hl, rl, dz, rb, is_sh = [], [], [], [], []

            for idx in sel:
                rec = records[int(idx)]
                arr = rec["seq_u8"].copy()
                a_, d_, n_, l_, s_ = rec["y_any"].copy(), rec["y_dark"].copy(), rec["y_nct"].copy(), rec["y_loop"].copy(), rec["y_starr"].copy()
                # Small bin-aligned jitter (+-2 bins = +-100 bp)
                shift_b = int(rng.integers(-2, 3))
                if shift_b != 0:
                    sb = shift_b * 50
                    arr = np.roll(arr, sb)
                    a_, d_, n_, l_, s_ = np.roll(a_, shift_b), np.roll(d_, shift_b), np.roll(n_, shift_b), np.roll(l_, shift_b), np.roll(s_, shift_b)
                    if shift_b > 0:
                        arr[:sb] = 4; a_[:shift_b] = d_[:shift_b] = n_[:shift_b] = l_[:shift_b] = s_[:shift_b] = 0
                    else:
                        arr[sb:] = 4; a_[shift_b:] = d_[shift_b:] = n_[shift_b:] = l_[shift_b:] = s_[shift_b:] = 0
                if rng.random() < 0.5:
                    arr = rc_u8(arr)
                    a_, d_, n_, l_, s_ = a_[::-1].copy(), d_[::-1].copy(), n_[::-1].copy(), l_[::-1].copy(), s_[::-1].copy()
                # Random mild base dropout (p=0.02 -> N)
                mask_n = rng.random(len(arr)) < 0.02
                arr[mask_n] = 4

                seqs.append(arr); ya.append(a_); yd.append(d_); yn.append(n_); yl.append(l_); ys_.append(s_)
                hl.append(rec["has_locus_lbl"]); rl.append(rec["rna_lock"]); dz.append(rec["dz_cls"]); rb.append(rec["rna_breadth"])
                is_sh.append(0.0)

            nb = len(ya[0])
            z = np.zeros(nb, dtype=np.float32)
            for j in range(n_shuf):
                seqs.append(shuffle_50bp(seqs[j % n_real], rng, mode="mixed", block=50))
                ya.append(z); yd.append(z); yn.append(z); yl.append(z); ys_.append(z)
                hl.append(0.0); rl.append(0.0); dz.append(1); rb.append(0.0)
                is_sh.append(1.0)

            x = u8_to_onehot_torch(torch.from_numpy(np.stack(seqs, axis=0)).to(device, non_blocking=True))
            ya_t = torch.from_numpy(np.stack(ya, axis=0)).to(device, non_blocking=True)
            yd_t = torch.from_numpy(np.stack(yd, axis=0)).to(device, non_blocking=True)
            yn_t = torch.from_numpy(np.stack(yn, axis=0)).to(device, non_blocking=True)
            yl_t = torch.from_numpy(np.stack(yl, axis=0)).to(device, non_blocking=True)
            ys_t = torch.from_numpy(np.stack(ys_, axis=0)).to(device, non_blocking=True)
            hl_t = torch.tensor(hl, device=device, dtype=torch.float32)
            rl_t = torch.tensor(rl, device=device, dtype=torch.float32)
            dz_t = torch.tensor(dz, device=device, dtype=torch.long)
            rb_t = torch.tensor(rb, device=device, dtype=torch.float32)
            sh_m = torch.tensor(is_sh, device=device, dtype=torch.float32)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
                out = model(x, rc_avg=False)
                l_any = F.binary_cross_entropy_with_logits(out["any_cre_logits"], ya_t, pos_weight=pw_any)
                l_dark = F.binary_cross_entropy_with_logits(out["dark_cre_logits"], yd_t, pos_weight=pw_dark)
                l_nct = F.binary_cross_entropy_with_logits(out["non_cns_te_logits"], yn_t, pos_weight=pw_nct)
                l_loop = F.binary_cross_entropy_with_logits(out["loop_3d_logits"], yl_t, pos_weight=pw_loop)
                l_starr = F.binary_cross_entropy_with_logits(out["starr_active_logits"], ys_t, pos_weight=pw_starr)

                # Locus-level losses (real labeled loci only)
                real_l = hl_t > 0.5
                l_lock = F.binary_cross_entropy_with_logits(out["rna_lock_logit"][real_l], rl_t[real_l], pos_weight=pw_lock) if real_l.any() else 0.0
                l_dz = F.cross_entropy(out["dosage_logits"][real_l], dz_t[real_l], label_smoothing=0.05) if real_l.any() else 0.0
                l_rb = F.huber_loss(out["rna_breadth_pred"][real_l], rb_t[real_l], delta=0.25) if real_l.any() else 0.0

                # Balanced shuffled null penalty on all bin heads + rna_lock (BCE already targets 0!)
                sh_b = sh_m.unsqueeze(-1)
                sh_pen = 0.0
                for k in ("any_cre_logits", "dark_cre_logits", "non_cns_te_logits", "loop_3d_logits", "starr_active_logits"):
                    ps_ = torch.sigmoid(out[k].float()) * sh_b
                    sh_pen = sh_pen + (F.relu(ps_ - 0.08) ** 2).sum() / (sh_b.sum() * nb).clamp(min=1.0)
                sh_lock = F.binary_cross_entropy_with_logits(out["rna_lock_logit"][sh_m > 0.5].float(), torch.zeros_like(sh_m[sh_m > 0.5]))

                loss = (
                    1.0 * l_any + 0.6 * l_dark + 0.5 * l_nct + 0.6 * l_loop + 0.6 * l_starr
                    + 0.6 * l_lock + 0.4 * l_dz + 0.4 * l_rb
                    + 0.45 * sh_pen + 0.35 * sh_lock
                )

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            loss_sum += float(loss.item())

        if ep in (1, 7, 14, 21, epochs):
            m = eval_aim4(model, records, val_idx, device)
            min_d = min(m["any_pos_shuf_drop_permute"], m["any_pos_shuf_drop_within"])
            comp = (
                0.25 * (0.0 if math.isnan(m["any_auroc"]) else m["any_auroc"])
                + 0.15 * (0.0 if math.isnan(m["dark_auroc"]) else m["dark_auroc"])
                + 0.15 * (0.0 if math.isnan(m["non_cns_te_auroc"]) else m["non_cns_te_auroc"])
                + 0.15 * (0.0 if math.isnan(m["loop_auroc"]) else m["loop_auroc"])
                + 0.15 * (0.0 if math.isnan(m["rna_lock_auroc"]) else m["rna_lock_auroc"])
                + 0.15 * min(max(min_d, 0.0), 0.90)
            )
            print(
                f"  [Ep {ep:02d}/{epochs}] loss={loss_sum/steps_per_epoch:.4f} | "
                f"Any={m['any_auroc']:.3f} Dark={m['dark_auroc']:.3f} NCT={m['non_cns_te_auroc']:.3f} "
                f"Loop={m['loop_auroc']:.3f} STARR={m['starr_auroc']:.3f} | "
                f"Lock={m['rna_lock_auroc']:.3f} F1={m['dosage_3class_macro_f1']:.3f} RB={m['rna_breadth_spearman']:.3f} | "
                f"ShufDrop={m['any_pos_shuf_drop_permute']:.3f}/{m['any_pos_shuf_drop_within']:.3f}"
            )
            if comp > best_score:
                best_score = comp
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_metrics = m

    model.load_state_dict(best_state)
    best_metrics["train_seconds"] = round(time.time() - t0, 1)
    best_metrics["n_params"] = n_params
    best_metrics["n_train_loci"] = len(train_idx)
    ckpt_path = os.path.join(out_dir, "aim4_v9_gazing_crispr.pt")
    save_aim4(model, ckpt_path, metadata={"metrics": best_metrics, "model": "Aim4GazingCRISPR"})
    best_metrics["file_bytes"] = os.path.getsize(ckpt_path)
    best_metrics["sha256"] = sha256_file(ckpt_path)
    print(f"[Aim4-v9] Saved {ckpt_path} ({best_metrics['file_bytes']/1e6:.2f} MB) in {best_metrics['train_seconds']}s")
    return model, best_metrics


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--stages", default="aim2,aim3,aim4")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else str(device)
    print(f"=== S3-v9 Training Start | device={device} ({gpu_name}) | torch={torch.__version__} ===")

    stages = {s.strip() for s in args.stages.split(",") if s.strip()}
    t_all = time.time()
    metrics_path = os.path.join(args.out_dir, "training_metrics.json")
    all_metrics: dict = {}
    if os.path.exists(metrics_path):
        with open(metrics_path) as f:
            all_metrics = json.load(f)

    all_metrics["gpu_name"] = gpu_name
    all_metrics["torch_version"] = torch.__version__
    all_metrics["seed"] = args.seed

    if "aim2" in stages:
        d2 = load_aim2_data(args.data_root)
        _, m2 = train_aim2(d2, args.out_dir, device)
        all_metrics["aim2_v9"] = m2
        with open(metrics_path, "w") as f:
            json.dump(all_metrics, f, indent=2)

    if "aim3" in stages:
        d3 = load_aim3_data(args.data_root)
        _, m3 = train_aim3(d3, args.out_dir, device)
        all_metrics["aim3_v9"] = m3
        with open(metrics_path, "w") as f:
            json.dump(all_metrics, f, indent=2)

    if "aim4" in stages:
        d4 = load_aim4_data(args.data_root)
        _, m4 = train_aim4(d4, args.out_dir, device)
        all_metrics["aim4_v9"] = m4
        with open(metrics_path, "w") as f:
            json.dump(all_metrics, f, indent=2)

    all_metrics["total_seconds"] = round(time.time() - t_all, 1)
    with open(metrics_path, "w") as f:
        json.dump(all_metrics, f, indent=2)
    print(f"=== S3-v9 Training COMPLETE in {all_metrics['total_seconds']}s | metrics={metrics_path} ===")


if __name__ == "__main__":
    main()
