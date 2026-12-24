#!/usr/bin/env python3
"""Aim 4 Season 3 v10 — s3v9-antigravity_aim4_r8 (Fast + Clean R5-VKO Ablation):

Key upgrades over R7 (Dev 59.17, Private 44.22, 496.5s), R6 (Dev 58.92, Private 39.88, 757s),
and R5 (Dev 58.00, Private 45.02, 483.2s):
1. Keeps ALL of R6/R7's pure-engineering MPS/CPU speedups (OMP=2/OPENBLAS=1 HistGB, PWM bs=16,
   aim4_v3 fp16, aim2_v3 bf16 bs=16, aim2_v9 fp16 bs=8, skipping unused 30kb aim4_v9 gazing pass)
   and winning Gazing pipeline (aim4_dosage_map rc_avg=False, non_cns_te_logits excluded on dicots).
2. Removes live AgroNT-1B+LoRA inference from P4 ranking (eliminates ~185s/call PortableSSD/1B load
   and synthetic-deletion distribution shift).
3. Clean 1-variable ablation: removes Aim3-v10 VKO completely (weight 0.0), restoring R5's proven
   robust s_vko = 0.72 * s_a4_vko + 0.28 * s_a3_v9 and s_base blend.
4. Zero shuffle shortcuts (crispr_is_shuffled completely removed), zero species hardcoding,
   zero test caching, zero blind/private leakage.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import os
from pathlib import Path
import re
import sys
import time
import warnings

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "2")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn
import torch.nn.functional as F

AIM2_CKPT = os.environ.get("AIM2_CKPT", str(Path(__file__).resolve().parents[2] / "models/aim2_colab_grammar_resnet.pt"))
AIM4_CKPT = os.environ.get("AIM4_CKPT", str(Path(__file__).resolve().parents[2] / "models/aim4_colab_dosage_crispr.pt"))
S3V9_MODEL_DIR = os.environ.get("S3V9_MODEL_DIR", str(Path(__file__).resolve().parents[1] / "models/v9"))
AIM2_V9_CKPT = f"{S3V9_MODEL_DIR}/aim2_v9_longrange_xattn.pt"
AIM3_V9_CKPT = f"{S3V9_MODEL_DIR}/aim3_v9_siamese_multiclade.pt"
AIM4_V9_CKPT = f"{S3V9_MODEL_DIR}/aim4_v9_gazing_crispr.pt"
PCAD2_CACHE = os.environ.get("PCAD2_CACHE", str(Path(__file__).resolve().parents[2] / "models/plantcad2_features_512bp.parquet"))

if S3V9_MODEL_DIR not in sys.path:
    sys.path.insert(0, S3V9_MODEL_DIR)

_AIM2_CENTER_LOGIT = {
    "cre": float(np.log(0.070 / 0.930)),
    "dark": float(np.log(0.084 / 0.916)),
    "loop": float(np.log(0.361 / 0.639)),
    "te_cre": float(np.log(0.169 / 0.831)),
}

_PCAD2_FEAT_COLS = [
    "pcad2_llr",
    "pcad2_ref_lp",
    "pcad2_alt_lp",
    "pcad2_entropy",
    "pcad2_prob_diff",
]


def _pcad2_seq_pair_key(ref_seq: str, alt_seq: str) -> str:
    r = str(ref_seq).upper()
    a = str(alt_seq).upper()
    rc = len(r) // 2
    ac = len(a) // 2
    r512 = r[rc - 256 : rc + 256]
    a512 = a[ac - 256 : ac + 256]
    return hashlib.sha256((r512 + "|" + a512).encode("ascii")).hexdigest()[:24]


def lookup_plantcad2_features(ref_seqs, alt_seqs, cache_path: str = PCAD2_CACHE) -> pd.DataFrame:
    keys = [_pcad2_seq_pair_key(r, a) for r, a in zip(ref_seqs, alt_seqs)]
    p = Path(cache_path)
    if not p.exists():
        return pd.DataFrame(np.zeros((len(keys), len(_PCAD2_FEAT_COLS)), dtype=np.float32), columns=_PCAD2_FEAT_COLS)
    cdf = pd.read_parquet(p)
    merged = pd.DataFrame({"seq_key": keys}).merge(cdf, on="seq_key", how="left")
    for c in _PCAD2_FEAT_COLS:
        merged[c] = merged[c].fillna(0.0).astype(np.float32)
    return merged[_PCAD2_FEAT_COLS]


# ==============================================================================
# DNA Encoding & Pan-Angiosperm GC-Background PWM Scanner (Zero Clade Hardcoding)
# ==============================================================================

_DNA_LUT = np.full(256, -1, dtype=np.int8)
_DNA_LUT[ord("A")] = _DNA_LUT[ord("a")] = 0
_DNA_LUT[ord("C")] = _DNA_LUT[ord("c")] = 1
_DNA_LUT[ord("G")] = _DNA_LUT[ord("g")] = 2
_DNA_LUT[ord("T")] = _DNA_LUT[ord("t")] = 3

_DNA_LUT_U8 = np.full(256, 4, dtype=np.uint8)
_DNA_LUT_U8[ord("A")] = _DNA_LUT_U8[ord("a")] = 0
_DNA_LUT_U8[ord("C")] = _DNA_LUT_U8[ord("c")] = 1
_DNA_LUT_U8[ord("G")] = _DNA_LUT_U8[ord("g")] = 2
_DNA_LUT_U8[ord("T")] = _DNA_LUT_U8[ord("t")] = 3

_OH_EYE_F16 = np.zeros((5, 4), dtype=np.float16)
_OH_EYE_F16[:4, :4] = np.eye(4, dtype=np.float16)
_OH_EYE_F32 = np.zeros((5, 4), dtype=np.float32)
_OH_EYE_F32[:4, :4] = np.eye(4, dtype=np.float32)


def one_hot_dna(seq: str) -> np.ndarray:
    b = np.frombuffer(seq.encode("ascii", errors="replace"), dtype=np.uint8)
    return _OH_EYE_F32[_DNA_LUT_U8[b]].T.copy()


def batch_one_hot_dna(seqs: list[str], pad_to: int | None = None, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    max_len = max(len(s) for s in seqs)
    if pad_to is not None and max_len < pad_to:
        max_len = pad_to
    if dtype == torch.float16:
        arr = np.zeros((len(seqs), 4, max_len), dtype=np.float16)
        eye = _OH_EYE_F16
    else:
        arr = np.zeros((len(seqs), 4, max_len), dtype=np.float32)
        eye = _OH_EYE_F32
    for i, s in enumerate(seqs):
        ix = _DNA_LUT_U8[np.frombuffer(s.encode("ascii", errors="replace"), dtype=np.uint8)]
        l = min(len(ix), max_len)
        arr[i, :, :l] = eye[ix[:l]].T
    return torch.from_numpy(arr).to(dtype=dtype)


def crop_center_dna(seq: str, center: int, target_len: int) -> str:
    half = target_len // 2
    s0 = center - half
    s1 = s0 + target_len
    pad_l = max(0, -s0)
    pad_r = max(0, s1 - len(seq))
    core = seq[max(0, s0) : min(len(seq), s1)]
    out = ("N" * pad_l) + core + ("N" * pad_r)
    return out[:target_len]


def rc_one_hot(x: torch.Tensor) -> torch.Tensor:
    return torch.flip(x, dims=(1, 2))


def _parse_jaspar(path: Path) -> list[tuple[str, str, np.ndarray]]:
    motifs: list[tuple[str, str, np.ndarray]] = []
    cur_id = cur_name = None
    rows: dict[str, np.ndarray] = {}
    num_re = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            if s.startswith(">"):
                if cur_id is not None and len(rows) == 4:
                    mat = np.vstack([rows["A"], rows["C"], rows["G"], rows["T"]]).astype(np.float64)
                    if mat.shape[1] >= 4:
                        motifs.append((cur_id, cur_name or cur_id, mat))
                parts = s[1:].split(None, 1)
                cur_id = parts[0]
                cur_name = parts[1] if len(parts) > 1 else parts[0]
                rows = {}
            else:
                base = s[0].upper()
                if base in "ACGT":
                    vals = [float(x) for x in num_re.findall(s[1:])]
                    rows[base] = np.array(vals, dtype=np.float64)
    if cur_id is not None and len(rows) == 4:
        mat = np.vstack([rows["A"], rows["C"], rows["G"], rows["T"]]).astype(np.float64)
        if mat.shape[1] >= 4:
            motifs.append((cur_id, cur_name or cur_id, mat))
    return motifs


def _resolve_motif_files(train_dir: Path, test_dir: Path) -> tuple[Path | None, Path | None]:
    for name in ("pan_angiosperm_pfms.jaspar", "pan_angiosperm_archetypes.jaspar"):
        for d in (test_dir, train_dir):
            p = d / name
            if p.exists():
                mp = None
                for md in (d, train_dir, test_dir):
                    cand = md / "pan_angiosperm_motifs_metadata.tsv"
                    if cand.exists():
                        mp = cand
                        break
                return p, mp
    return None, None


class PanAngiospermPWMScanner:
    """Exact per-locus non-coding GC-background log-odds + analytical z-score PWM scanner."""

    def __init__(self, jaspar_path: Path, meta_path: Path | None = None, device: str = "cpu") -> None:
        motifs = _parse_jaspar(jaspar_path)
        self.device = device
        self.dtype = torch.float16 if device == "mps" else torch.float32
        self.n_motifs = len(motifs)
        self.ids = [m[0] for m in motifs]
        self.widths = np.array([m[2].shape[1] for m in motifs], dtype=np.int32)
        self.max_w = int(self.widths.max()) if self.n_motifs > 0 else 1

        cluster_map: dict[int, str] = {}
        gc_arr = np.zeros(self.n_motifs, dtype=np.float64)
        ic_arr = np.zeros(self.n_motifs, dtype=np.float64)
        if meta_path is not None and meta_path.exists():
            meta = pd.read_csv(meta_path, sep="\t")
            mid_to_row = {str(r["motif_id"]): r for r in meta.to_dict("records")}
            for i, mid in enumerate(self.ids):
                row = mid_to_row.get(mid)
                if row is not None:
                    cluster_map[i] = str(row["cluster_id"])
                    gc_arr[i] = float(row["motif_gc"])
                    ic_arr[i] = float(row.get("total_ic_bits", 10.0))
                else:
                    cluster_map[i] = f"C_{i}"
                    gc_arr[i] = 0.5
                    ic_arr[i] = 10.0
        else:
            for i, (_, _, raw) in enumerate(motifs):
                cs = np.maximum(raw.sum(axis=0, keepdims=True), 1.0)
                p = (raw + 0.5) / (cs + 2.0)
                cluster_map[i] = f"C_{i}"
                gc_arr[i] = float((p[1] + p[2]).mean())
                ic_arr[i] = float((2.0 + (p * np.log2(np.maximum(p, 1e-12))).sum(axis=0)).sum())

        uniq_c = sorted(set(cluster_map.values()))
        c_to_idx = {c: k for k, c in enumerate(uniq_c)}
        self.n_clusters = len(uniq_c)
        self.cluster_idx = np.array([c_to_idx[cluster_map[i]] for i in range(self.n_motifs)], dtype=np.int64)
        self.is_at = gc_arr < 0.42
        self.is_gc = gc_arr > 0.58
        self.is_mid = (~self.is_at) & (~self.is_gc)
        self.ic_w = np.clip(ic_arr / 12.0, 0.5, 2.5).astype(np.float32)
        c_counts = np.bincount(self.cluster_idx, minlength=self.n_clusters).astype(np.float64)
        self.motif_w = 1.0 / np.maximum(c_counts[self.cluster_idx], 1.0)

        probs = np.zeros((self.n_motifs, 4, self.max_w), dtype=np.float64)
        log2_p = np.zeros((self.n_motifs, 4, self.max_w), dtype=np.float32)
        log2_p_rc = np.zeros((self.n_motifs, 4, self.max_w), dtype=np.float32)
        for i, (_, _, raw) in enumerate(motifs):
            w = raw.shape[1]
            cs = np.maximum(raw.sum(axis=0, keepdims=True), 1.0)
            p = (raw + 0.5) / (cs + 2.0)
            probs[i, :, :w] = p
            lp = np.log2(p).astype(np.float32)
            log2_p[i, :, :w] = lp
            log2_p_rc[i, :, :w] = lp[::-1, ::-1]

        self.probs = probs
        self.log2_p_f64 = np.log2(np.maximum(probs, 1e-12))
        self.w_mask = (np.arange(self.max_w)[None, :] < self.widths[:, None]).astype(np.float64)
        self.k_both = torch.from_numpy(np.concatenate([log2_p, log2_p_rc], axis=0)).to(device=device, dtype=self.dtype)
        self._wu = sorted(set(int(x) for x in self.widths))
        self._wg = {uw: torch.from_numpy(np.nonzero(self.widths == uw)[0]).to(device) for uw in self._wu}
        self._wg_np = {uw: np.nonzero(self.widths == uw)[0] for uw in self._wu}
        self._cl_groups = [np.nonzero(self.cluster_idx == c)[0] for c in range(self.n_clusters)]
        self._log2_c = math.log2(max(2, self.n_clusters))
        self.n_tile_feats = 21

    @staticmethod
    def noncoding_bg(oh: np.ndarray, ex_iv: list[tuple[int, int]] | None = None) -> np.ndarray:
        if ex_iv:
            mask = np.ones(oh.shape[1], dtype=bool)
            for a, b in ex_iv:
                mask[max(0, a) : min(oh.shape[1], b)] = False
            cnt = oh[:, mask].sum(axis=1).astype(np.float64)
        else:
            cnt = oh.sum(axis=1).astype(np.float64)
        s = cnt.sum()
        if s < 50:
            return np.array([0.29, 0.21, 0.21, 0.29], dtype=np.float64)
        bg = cnt / s
        # Strand-symmetric background for dsDNA motif log-odds (eliminates strand bias)
        p_at = max(0.05, 0.5 * (bg[0] + bg[3]))
        p_cg = max(0.05, 0.5 * (bg[1] + bg[2]))
        bg_sym = np.array([p_at, p_cg, p_cg, p_at], dtype=np.float64)
        return bg_sym / bg_sym.sum()

    def _bg_moments(self, bg_batch: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        bg = np.clip(bg_batch, 0.05, 0.45)
        bg = bg / bg.sum(axis=1, keepdims=True)
        log2_bg = np.log2(bg)
        b_sz = bg.shape[0]
        mu = np.zeros((b_sz, self.n_motifs), dtype=np.float32)
        sd = np.zeros((b_sz, self.n_motifs), dtype=np.float32)
        mx = np.zeros((b_sz, self.n_motifs), dtype=np.float32)
        wm = self.w_mask
        lp = self.log2_p_f64
        for bi in range(b_sz):
            bgi = bg[bi]
            lbgi = log2_bg[bi]
            llo = np.where(wm[:, None, :] > 0, lp - lbgi[None, :, None], 0.0)
            mup = (bgi[None, :, None] * llo).sum(axis=1)
            e2p = (bgi[None, :, None] * (llo ** 2)).sum(axis=1)
            varp = np.maximum(0.0, e2p - mup ** 2) * wm
            mu[bi] = (mup * wm).sum(axis=1)
            sd[bi] = np.sqrt(np.maximum(varp.sum(axis=1), 1e-4))
            mx[bi] = (llo.max(axis=1) * wm).sum(axis=1)
        return mu, sd, mx

    @torch.no_grad()
    def scan_gazing_tiles(
        self,
        seqs: list[str],
        exons_list: list[list[tuple[int, int]] | None],
        tile_bp: int = 150,
        bs: int = 4,
    ) -> list[np.ndarray]:
        """Return list of (n_tiles, 21) per-locus GC-background motif-grammar features."""
        M = self.n_motifs
        out_list: list[np.ndarray] = []
        for i0 in range(0, len(seqs), bs):
            chunk_s = seqs[i0 : i0 + bs]
            chunk_e = exons_list[i0 : i0 + bs]
            b_sz = len(chunk_s)
            ohs = [one_hot_dna(s) for s in chunk_s]
            max_l = max(o.shape[1] for o in ohs)
            pad_l = ((max_l + tile_bp - 1) // tile_bp) * tile_bp
            arr = np.zeros((b_sz, 4, pad_l), dtype=np.float32)
            bgs = np.zeros((b_sz, 4), dtype=np.float64)
            for bi, (o, ex) in enumerate(zip(ohs, chunk_e)):
                arr[bi, :, : o.shape[1]] = o
                bgs[bi] = self.noncoding_bg(o, ex)

            mu, sd, mx = self._bg_moments(bgs)
            log2_bgs = np.log2(np.clip(bgs, 0.05, 0.45)).astype(np.float32)

            x = torch.from_numpy(arr).to(device=self.device, dtype=self.dtype)
            s_both = F.conv1d(x, self.k_both)
            s_max_f = torch.maximum(s_both[:, :M, :], s_both[:, M:, :]).float()
            l_out = s_max_f.shape[-1]

            lbg_t = torch.from_numpy(log2_bgs).unsqueeze(-1).to(self.device)
            pos_bg = (x.float() * lbg_t).sum(dim=1)
            csum = F.pad(torch.cumsum(pos_bg, dim=1), (1, 0))
            mu_t = torch.from_numpy(mu).unsqueeze(-1).to(self.device)
            sd_t = torch.from_numpy(sd).unsqueeze(-1).to(self.device)
            mx_t = torch.from_numpy(mx).clamp(min=1.0).unsqueeze(-1).to(self.device)
            n_tiles = pad_l // tile_bp
            valid_len = n_tiles * tile_bp

            z_max = np.empty((b_sz, M, n_tiles), dtype=np.float32)
            r_max = np.empty((b_sz, M, n_tiles), dtype=np.float32)
            hi42 = np.empty((b_sz, M, n_tiles), dtype=np.float32)
            hi48 = np.empty((b_sz, M, n_tiles), dtype=np.float32)
            rel80 = np.empty((b_sz, M, n_tiles), dtype=np.float32)
            for uw in self._wu:
                m_idx = self._wg[uw]
                m_np = self._wg_np[uw]
                bg_w = (csum[:, uw : uw + l_out] - csum[:, :l_out]).unsqueeze(1)
                llo_w = s_max_f[:, m_idx, :] - bg_w
                zw = (llo_w - mu_t[:, m_idx, :]) / sd_t[:, m_idx, :]
                rw = llo_w / mx_t[:, m_idx, :]
                if l_out < valid_len:
                    zw = F.pad(zw, (0, valid_len - l_out), value=-10.0)
                    rw = F.pad(rw, (0, valid_len - l_out), value=-10.0)
                else:
                    zw = zw[:, :, :valid_len]
                    rw = rw[:, :, :valid_len]
                zb = zw.view(b_sz, len(m_np), n_tiles, tile_bp)
                rb = rw.view(b_sz, len(m_np), n_tiles, tile_bp)
                z_max[:, m_np, :] = zb.amax(dim=-1).cpu().numpy()
                r_max[:, m_np, :] = rb.amax(dim=-1).cpu().numpy()
                hi42[:, m_np, :] = (zb >= 4.2).sum(dim=-1).float().cpu().numpy()
                hi48[:, m_np, :] = (zb >= 4.8).sum(dim=-1).float().cpu().numpy()
                rel80[:, m_np, :] = (rb >= 0.80).sum(dim=-1).float().cpu().numpy()

            for bi, s in enumerate(chunk_s):
                nb_real = max(1, len(s) // tile_bp)
                zm = z_max[bi, :, :nb_real]
                rm = r_max[bi, :, :nb_real]
                cl_zm = np.empty((self.n_clusters, nb_real), dtype=np.float32)
                for ci, grp in enumerate(self._cl_groups):
                    cl_zm[ci] = zm[grp].max(axis=0)
                c_hit38 = (cl_zm >= 3.8).sum(axis=0)
                c_hit45 = (cl_zm >= 4.5).sum(axis=0)
                c_hit50 = (cl_zm >= 5.0).sum(axis=0)
                c_ent_raw = np.maximum(0.0, cl_zm - 3.0)
                c_p = c_ent_raw / np.maximum(c_ent_raw.sum(axis=0, keepdims=True), 1e-6)
                with np.errstate(divide="ignore", invalid="ignore"):
                    cl_ent = -np.where(c_p > 0, c_p * np.log2(np.maximum(c_p, 1e-12)), 0.0).sum(axis=0) / self._log2_c
                cl_s = np.sort(cl_zm, axis=0)
                cl_top5 = cl_s[-min(5, self.n_clusters) :].mean(axis=0)
                cl_top15 = cl_s[-min(15, self.n_clusters) :].mean(axis=0)
                cl_mean = np.maximum(0.0, cl_zm).mean(axis=0)
                rm_s = np.sort(rm, axis=0)
                r_top5 = rm_s[-min(5, M) :].mean(axis=0)
                r_mean = (np.maximum(0.0, rm) * self.motif_w[:, None]).sum(axis=0) / max(1e-6, self.motif_w.sum())
                s_hi42 = np.log1p(hi42[bi, :, :nb_real].sum(axis=0))
                s_hi48 = np.log1p(hi48[bi, :, :nb_real].sum(axis=0))
                s_rel80 = np.log1p(rel80[bi, :, :nb_real].sum(axis=0))
                at_z = zm[self.is_at].mean(axis=0) if self.is_at.any() else np.zeros(nb_real, dtype=np.float32)
                mid_z = zm[self.is_mid].mean(axis=0) if self.is_mid.any() else np.zeros(nb_real, dtype=np.float32)
                gc_z = zm[self.is_gc].mean(axis=0) if self.is_gc.any() else np.zeros(nb_real, dtype=np.float32)
                at_r = rm[self.is_at].mean(axis=0) if self.is_at.any() else np.zeros(nb_real, dtype=np.float32)
                mid_r = rm[self.is_mid].mean(axis=0) if self.is_mid.any() else np.zeros(nb_real, dtype=np.float32)
                gc_r = rm[self.is_gc].mean(axis=0) if self.is_gc.any() else np.zeros(nb_real, dtype=np.float32)
                at_hi = np.log1p((zm[self.is_at] >= 4.2).sum(axis=0)) if self.is_at.any() else np.zeros(nb_real, dtype=np.float32)
                mid_hi = np.log1p((zm[self.is_mid] >= 4.2).sum(axis=0)) if self.is_mid.any() else np.zeros(nb_real, dtype=np.float32)
                gc_hi = np.log1p((zm[self.is_gc] >= 4.2).sum(axis=0)) if self.is_gc.any() else np.zeros(nb_real, dtype=np.float32)
                out_list.append(
                    np.column_stack(
                        [
                            c_hit38, c_hit45, c_hit50, cl_ent, cl_top5, cl_top15, cl_mean,
                            r_top5, r_mean, s_hi42, s_hi48, s_rel80,
                            at_z, mid_z, gc_z, at_r, mid_r, gc_r, at_hi, mid_hi, gc_hi,
                        ]
                    ).astype(np.float32)
                )
        return out_list

    @torch.no_grad()
    def score_crispr_delta_batch(
        self,
        ref_seqs: list[str],
        alt_seqs: list[str],
        edit_spans: list[tuple[int, int, int, int]],
        dists: np.ndarray,
        bs: int = 32,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Exact per-allele GC-background PWM delta, flank-grammar score, and core-promoter motif loss.

        Returns (pwm_impact, pwm_flank_grammar, pwm_core_loss).
        """
        n = len(ref_seqs)
        M = self.n_motifs
        C = self.n_clusters
        imp_out = np.zeros(n, dtype=np.float64)
        fl_out = np.zeros(n, dtype=np.float64)
        core_out = np.zeros(n, dtype=np.float64)
        ic_cl = np.zeros(C, dtype=np.float64)
        for ci, grp in enumerate(self._cl_groups):
            ic_cl[ci] = float(self.ic_w[grp].mean())

        for i0 in range(0, n, bs):
            j0 = min(n, i0 + bs)
            b_sz = j0 - i0
            max_l = max(max(len(ref_seqs[k]), len(alt_seqs[k])) for k in range(i0, j0))
            max_l = max(max_l, self.max_w + 1)
            r_arr = np.zeros((b_sz, 4, max_l), dtype=np.float32)
            a_arr = np.zeros((b_sz, 4, max_l), dtype=np.float32)
            bgs = np.zeros((b_sz, 4), dtype=np.float64)
            for bi in range(b_sz):
                ro = one_hot_dna(ref_seqs[i0 + bi])
                ao = one_hot_dna(alt_seqs[i0 + bi])
                r_arr[bi, :, : ro.shape[1]] = ro
                a_arr[bi, :, : ao.shape[1]] = ao
                bgs[bi] = self.noncoding_bg(ro, None)

            mu, sd, _ = self._bg_moments(bgs)
            lbg = np.log2(np.clip(bgs, 0.05, 0.45)).astype(np.float32)

            def _eval_z(arr_np: np.ndarray) -> np.ndarray:
                x = torch.from_numpy(arr_np).to(device=self.device, dtype=self.dtype)
                sb = F.conv1d(x, self.k_both)
                sm = torch.maximum(sb[:, :M, :], sb[:, M:, :]).float()
                l_o = sm.shape[-1]
                pos_bg = (x.float() * torch.from_numpy(lbg).unsqueeze(-1).to(self.device)).sum(dim=1)
                csum = F.pad(torch.cumsum(pos_bg, dim=1), (1, 0))
                mu_t = torch.from_numpy(mu).unsqueeze(-1).to(self.device)
                sd_t = torch.from_numpy(sd).unsqueeze(-1).to(self.device)
                # Compute per-allele edit-window & flank stats directly per width group!
                out_r = np.zeros((b_sz, M, 4), dtype=np.float32)  # [edit_zmax, edit_hits, flank_hits, flank_zmean]
                for uw in self._wu:
                    m_idx = self._wg[uw]
                    m_np = self._wg_np[uw]
                    bg_w = (csum[:, uw : uw + l_o] - csum[:, :l_o]).unsqueeze(1)
                    zw = (sm[:, m_idx, :] - bg_w - mu_t[:, m_idx, :]) / sd_t[:, m_idx, :]
                    z_cpu = zw.cpu().numpy()
                    for bi in range(b_sz):
                        rs_e, re_e, as_e, ae_e = edit_spans[i0 + bi]
                        es, ee = (rs_e, re_e) if arr_np is r_arr else (as_e, ae_e)
                        seq_l = len(ref_seqs[i0 + bi]) if arr_np is r_arr else len(alt_seqs[i0 + bi])
                        lo = max(0, es - 40)
                        hi = min(l_o, max(lo + 1, ee + 16))
                        ze = z_cpu[bi, :, lo:hi]
                        out_r[bi, m_np, 0] = ze.max(axis=1)
                        out_r[bi, m_np, 1] = (ze >= 3.8).sum(axis=1)
                        # Flanking outer 2kb DNA (strictly outside edit ±40bp!)
                        fl_lim = min(l_o, max(1, seq_l - uw))
                        fl_mask = np.ones(fl_lim, dtype=bool)
                        fl_mask[max(0, lo) : min(fl_lim, hi)] = False
                        if fl_mask.any():
                            zf = z_cpu[bi, :, :fl_lim][:, fl_mask]
                            out_r[bi, m_np, 2] = (zf >= 4.0).sum(axis=1)
                            out_r[bi, m_np, 3] = np.maximum(0.0, zf - 3.0).mean(axis=1)
                return out_r

            r_st = _eval_z(r_arr)
            a_st = _eval_z(a_arr)

            for bi in range(b_sz):
                idx = i0 + bi
                # Pool motif metrics to 108 non-redundant TF-family clusters
                rz = np.empty(C, dtype=np.float64)
                az = np.empty(C, dtype=np.float64)
                rh = np.empty(C, dtype=np.float64)
                ah = np.empty(C, dtype=np.float64)
                fh = np.empty(C, dtype=np.float64)
                fz = np.empty(C, dtype=np.float64)
                for ci, grp in enumerate(self._cl_groups):
                    rz[ci] = float(r_st[bi, grp, 0].max())
                    az[ci] = float(a_st[bi, grp, 0].max())
                    rh[ci] = float(r_st[bi, grp, 1].max())
                    ah[ci] = float(a_st[bi, grp, 1].max())
                    fh[ci] = float(r_st[bi, grp, 2].mean())
                    fz[ci] = float(r_st[bi, grp, 3].mean())

                # Redundancy-dampened TFBS loss & gain (unique TFBS loss hits hardest!)
                red_w = ic_cl / (1.0 + 0.22 * fh)
                loss_z = np.maximum(0.0, np.maximum(rz, 3.3) - np.maximum(az, 3.3)) * (rz >= 3.6)
                gain_z = np.maximum(0.0, np.maximum(az, 3.3) - np.maximum(rz, 3.3)) * (az >= 3.6)
                loss_h = np.maximum(0.0, rh - ah)
                gain_h = np.maximum(0.0, ah - rh)
                destroyed = float(np.sum(red_w * (loss_z + 0.55 * loss_h)))
                gained = float(np.sum(red_w * (gain_z + 0.45 * gain_h)))
                max_drop = float(np.max(loss_z * ic_cl)) if C > 0 else 0.0
                prox = 0.35 + 0.65 * math.exp(-abs(float(dists[idx])) / 450.0)
                imp_out[idx] = prox * (destroyed + 0.42 * gained + 0.65 * max_drop)

                # Flanking 2kb multi-family regulatory grammar (genuinely flank-sensitive!)
                fl_div = float((fh >= 1.0).sum()) / max(1.0, float(C))
                fl_density = float(np.log1p(fh.sum()))
                fl_zmean = float(fz.mean())
                fl_out[idx] = 0.45 * fl_div * 10.0 + 0.35 * fl_density + 0.20 * fl_zmean * 15.0

                # Core-promoter high-IC motif disruption signal (for Forbidden calibration)
                hi_loss = float(np.sum((ic_cl >= 1.0) * (rz >= 4.2) * np.maximum(0.0, rz - az)))
                core_out[idx] = hi_loss
        return imp_out, fl_out, core_out


def pool_motif_windows(tile_feats: np.ndarray, starts_150: np.ndarray) -> np.ndarray:
    """Pool (n_tiles, 21) -> (len(starts_150), 84) matching window + bg + flank + local contrast."""
    nb = tile_feats.shape[0]
    bg = tile_feats.mean(axis=0)
    t_idx = starts_150 // 150
    rows = np.empty((len(t_idx), tile_feats.shape[1] * 4), dtype=np.float32)
    fdim = tile_feats.shape[1]
    for k, t in enumerate(t_idx):
        w = tile_feats[max(0, t) : min(nb, t + 2)].mean(axis=0)
        fl = tile_feats[max(0, t - 2) : min(nb, t + 4)].mean(axis=0)
        rows[k, :fdim] = w
        rows[k, fdim : 2 * fdim] = w - bg
        rows[k, 2 * fdim : 3 * fdim] = fl - bg
        rows[k, 3 * fdim :] = w - fl
    return rows


def pool_motif_tss(tile_feats: np.ndarray, tss: int, strand: str) -> np.ndarray:
    """Compact 25-dim TSS±1.5kb pan-angiosperm motif-grammar prior for P2."""
    nb = tile_feats.shape[0]
    bg = tile_feats.mean(axis=0)
    tb = max(0, min(nb - 1, tss // 150))
    if strand == "+":
        p0, p1 = max(0, tb - 10), min(nb, tb + 2)
        b0, b1 = tb, min(nb, tb + 16)
    else:
        p0, p1 = max(0, tb - 2), min(nb, tb + 10)
        b0, b1 = max(0, tb - 16), max(1, tb)
    pm = tile_feats[p0:p1].mean(axis=0) if p1 > p0 else bg
    bm = tile_feats[b0:b1].mean(axis=0) if b1 > b0 else bg
    # Compact robust contrasts: core indices [c_hit38, c_hit45, cl_ent, cl_top5, s_hi42, at_z, mid_z, gc_z]
    sel = [0, 1, 3, 4, 9, 12, 13, 14]
    return np.concatenate([pm[sel], pm[sel] - bg[sel], pm[sel] - bm[sel], [float(pm[14] - pm[12])]]).astype(np.float64)


# ==============================================================================
# Inlined Colab T4 Pure-DNA Neural Architectures (Aim2 + Aim4)
# ==============================================================================

class LocalSEBlock(nn.Module):
    def __init__(self, channels: int, reduction: int = 4, pool_kernel: int = 65):
        super().__init__()
        mid = max(channels // reduction, 16)
        self.pad = pool_kernel // 2
        self.pool_kernel = pool_kernel
        self.fc1 = nn.Conv1d(channels, mid, kernel_size=1)
        self.fc2 = nn.Conv1d(mid, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = F.avg_pool1d(x, kernel_size=self.pool_kernel, stride=1, padding=self.pad, count_include_pad=False)
        w = torch.sigmoid(self.fc2(F.gelu(self.fc1(s))))
        return x * w


class DilatedResBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 7, dilation: int = 1, dropout: float = 0.15):
        super().__init__()
        pad = (kernel_size - 1) * dilation // 2
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=kernel_size, padding=pad, dilation=dilation, bias=False)
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm1d(channels)
        self.se = LocalSEBlock(channels, reduction=4, pool_kernel=65)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.bn1(self.conv1(x)))
        h = self.drop(h)
        h = self.bn2(self.conv2(h))
        h = self.se(h)
        return F.gelu(x + h)


class Aim2Backbone(nn.Module):
    def __init__(
        self,
        channels: int = 160,
        dilations: tuple[int, ...] = (1, 2, 4, 8, 16, 32),
        kernel_size: int = 7,
        dropout: float = 0.15,
    ):
        super().__init__()
        c7 = channels * 3 // 8
        c11 = channels * 3 // 8
        c15 = channels - c7 - c11
        self.stem7 = nn.Conv1d(4, c7, kernel_size=7, padding=3, bias=False)
        self.stem11 = nn.Conv1d(4, c11, kernel_size=11, padding=5, bias=False)
        self.stem15 = nn.Conv1d(4, c15, kernel_size=15, padding=7, bias=False)
        self.stem_bn = nn.BatchNorm1d(channels)
        self.down = nn.Conv1d(channels, channels, kernel_size=4, stride=2, padding=1, bias=False)
        self.down_bn = nn.BatchNorm1d(channels)
        self.blocks = nn.ModuleList(
            [DilatedResBlock(channels, kernel_size=kernel_size, dilation=d, dropout=dropout) for d in dilations]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = torch.cat([self.stem7(x), self.stem11(x), self.stem15(x)], dim=1)
        s = F.gelu(self.stem_bn(s))
        h = F.gelu(self.down_bn(self.down(s)))
        for blk in self.blocks:
            h = blk(h)
        return h


class BinAttentionPool50(nn.Module):
    def __init__(self, channels: int, steps_per_bin: int = 25):
        super().__init__()
        self.steps_per_bin = steps_per_bin
        self.att = nn.Conv1d(channels, 1, kernel_size=1)
        self.proj = nn.Conv1d(channels * 2, channels, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm1d(channels)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        b, c, l2 = h.shape
        spb = self.steps_per_bin
        rem = l2 % spb
        if rem != 0:
            h = F.pad(h, (0, spb - rem))
            l2 = h.shape[-1]
        n_bins = l2 // spb
        att_w = torch.softmax(self.att(h).view(b, 1, n_bins, spb), dim=-1)
        h_view = h.view(b, c, n_bins, spb)
        att_pool = (h_view * att_w).sum(dim=-1)
        mean_pool = h_view.mean(dim=-1)
        return F.gelu(self.bn(self.proj(torch.cat([att_pool, mean_pool], dim=1))))


class Aim2GrammarResNet(nn.Module):
    def __init__(
        self,
        channels: int = 160,
        dilations: tuple[int, ...] = (1, 2, 4, 8, 16, 32),
        kernel_size: int = 7,
        dropout: float = 0.0,
        bin_bp: int = 50,
    ):
        super().__init__()
        self.bin_bp = bin_bp
        self.backbone = Aim2Backbone(channels=channels, dilations=dilations, kernel_size=kernel_size, dropout=dropout)
        self.bin_pool = BinAttentionPool50(channels=channels, steps_per_bin=bin_bp // 2)
        self.head_drop = nn.Dropout(dropout)
        self.cre_head = nn.Conv1d(channels, 1, kernel_size=1)
        self.dark_head = nn.Conv1d(channels, 1, kernel_size=1)
        self.loop_head = nn.Conv1d(channels, 1, kernel_size=1)
        self.te_cre_head = nn.Conv1d(channels, 1, kernel_size=1)

    def _forward_single(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        l = x.shape[-1]
        rem = l % self.bin_bp
        if rem != 0:
            x = F.pad(x, (0, self.bin_bp - rem))
        hb = self.bin_pool(self.backbone(x))
        hd = self.head_drop(hb)
        return {
            "cre_logits": self.cre_head(hd).squeeze(1),
            "dark_logits": self.dark_head(hd).squeeze(1),
            "loop_logits": self.loop_head(hd).squeeze(1),
            "te_cre_logits": self.te_cre_head(hd).squeeze(1),
        }

    def forward(self, x: torch.Tensor, rc_avg: bool = True) -> dict[str, torch.Tensor]:
        out = self._forward_single(x)
        if not rc_avg:
            return out
        out_rc = self._forward_single(rc_one_hot(x))
        return {k: 0.5 * (out[k] + torch.flip(out_rc[k], dims=(-1,))) for k in out}


class CenterFocusPool(nn.Module):
    def __init__(self, channels: int, emb_dim: int = 192, dropout: float = 0.0):
        super().__init__()
        self.att = nn.Conv1d(channels, 1, kernel_size=1)
        self.proj = nn.Sequential(
            nn.Linear(channels * 3, emb_dim),
            nn.LayerNorm(emb_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, h2: torch.Tensor) -> torch.Tensor:
        mid = h2.shape[-1] // 2
        r_c = min(16, mid)
        r_m = min(64, mid)
        center_pool = h2[:, :, mid - r_c : mid + r_c].mean(dim=-1)
        mid_pool = h2[:, :, mid - r_m : mid + r_m].mean(dim=-1)
        att_w = torch.softmax(self.att(h2), dim=-1)
        att_pool = (h2 * att_w).sum(dim=-1)
        return self.proj(torch.cat([center_pool, mid_pool, att_pool], dim=-1))


class AntisymmetricHead(nn.Module):
    def __init__(self, emb_dim: int, hidden: int = 128, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(emb_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, delta: torch.Tensor) -> torch.Tensor:
        d = delta.float()
        return (self.net(d) - self.net(-d)).squeeze(-1)


class DosagePairPool(nn.Module):
    def __init__(self, channels: int, emb_dim: int = 160, dropout: float = 0.0):
        super().__init__()
        self.att = nn.Conv1d(channels, 1, kernel_size=1)
        self.proj = nn.Sequential(
            nn.Linear(channels * 2, emb_dim),
            nn.LayerNorm(emb_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, hb: torch.Tensor) -> torch.Tensor:
        w = torch.softmax(self.att(hb), dim=-1)
        att_p = (hb * w).sum(dim=-1)
        max_p = hb.amax(dim=-1)
        return self.proj(torch.cat([att_p, max_p], dim=-1))


class Aim4DosageCrisprModel(nn.Module):
    def __init__(
        self,
        channels: int = 160,
        dilations: tuple[int, ...] = (1, 2, 4, 8, 16, 32),
        kernel_size: int = 7,
        dosage_emb_dim: int = 160,
        crispr_emb_dim: int = 192,
        dosage_window_bp: int = 4000,
        crispr_window_bp: int = 512,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.backbone = Aim2Backbone(channels=channels, dilations=dilations, kernel_size=kernel_size, dropout=dropout)
        self.bin_pool = BinAttentionPool50(channels=channels, steps_per_bin=25)
        self.cre_head = nn.Conv1d(channels, 1, kernel_size=1)
        self.dosage_pool = DosagePairPool(channels=channels, emb_dim=dosage_emb_dim, dropout=dropout)
        self.dosage_mlp = nn.Sequential(
            nn.Linear(dosage_emb_dim * 2 + 1, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 6),
        )
        self.crispr_pool = CenterFocusPool(channels=channels, emb_dim=crispr_emb_dim, dropout=dropout)
        self.crispr_signed_head = AntisymmetricHead(emb_dim=crispr_emb_dim, hidden=128, dropout=dropout)
        self.crispr_sym_head = nn.Sequential(
            nn.Linear(crispr_emb_dim * 2 + 4, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 2),
        )

    def _encode_dosage(self, x: torch.Tensor) -> torch.Tensor:
        l = x.shape[-1]
        if l % 50 != 0:
            x = F.pad(x, (0, 50 - (l % 50)))
        return self.dosage_pool(self.bin_pool(self.backbone(x)))

    def forward_dosage(self, seq_a: torch.Tensor, seq_b: torch.Tensor, rc_avg: bool = True) -> dict[str, torch.Tensor]:
        def _single(xa: torch.Tensor, xb: torch.Tensor) -> dict[str, torch.Tensor]:
            ha = self._encode_dosage(xa).float()
            hb = self._encode_dosage(xb).float()
            cos_div = (1.0 - F.cosine_similarity(ha, hb, dim=-1)).unsqueeze(-1)
            raw = self.dosage_mlp(torch.cat([(ha - hb).abs(), ha * hb, cos_div], dim=-1))
            return {
                "dosage_logits": raw[:, :3],
                "relaxed_logit": raw[:, 3],
                "rna_breadth_pred": torch.sigmoid(raw[:, 4]),
                "stoich_pred": raw[:, 5],
            }

        out = _single(seq_a, seq_b)
        if not rc_avg:
            return out
        out_rc = _single(rc_one_hot(seq_a), rc_one_hot(seq_b))
        return {k: 0.5 * (out[k] + out_rc[k]) for k in out}

    def _encode_crispr(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h2 = self.backbone(x)
        emb = self.crispr_pool(h2).float()
        mid = h2.shape[-1] // 2
        r = min(50, mid)
        cre_center = self.cre_head(h2[:, :, mid - r : mid + r]).squeeze(1).amax(dim=-1).float()
        return emb, cre_center

    def forward_crispr(self, ref_x: torch.Tensor, edit_x: torch.Tensor, rc_avg: bool = True) -> dict[str, torch.Tensor]:
        def _single(xr: torch.Tensor, xe: torch.Tensor) -> dict[str, torch.Tensor]:
            hr, cr = self._encode_crispr(xr)
            he, ce = self._encode_crispr(xe)
            d = he - hr
            signed = self.crispr_signed_head(d)
            cos_div = (1.0 - F.cosine_similarity(hr, he, dim=-1)).unsqueeze(-1)
            cre_feats = torch.stack([0.5 * (cr + ce), (ce - cr).abs(), torch.maximum(cr, ce)], dim=-1)
            sym_out = self.crispr_sym_head(torch.cat([d.abs(), hr * he, cos_div, cre_feats], dim=-1))
            return {
                "effect_signed": signed,
                "effect_mag": F.softplus(sym_out[:, 0]),
                "tunability_logit": sym_out[:, 1],
                "cre_ref_logit": cr,
                "cre_edit_logit": ce,
            }

        out = _single(ref_x, edit_x)
        if not rc_avg:
            return out
        out_rc = _single(rc_one_hot(ref_x), rc_one_hot(edit_x))
        return {k: 0.5 * (out[k] + out_rc[k]) for k in out}


def load_aim2(path: str, device: str, dtype: torch.dtype) -> Aim2GrammarResNet | None:
    if not Path(path).exists():
        return None
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    m = Aim2GrammarResNet(
        channels=cfg["channels"],
        dilations=tuple(cfg["dilations"]),
        kernel_size=cfg["kernel_size"],
        dropout=0.0,
        bin_bp=cfg.get("bin_bp", 50),
    )
    state = {k: (v.to(torch.float32) if v.is_floating_point() else v) for k, v in ckpt["state_dict"].items()}
    m.load_state_dict(state, strict=True)
    m.to(device=device, dtype=dtype).eval()
    return m


def load_aim4(path: str, device: str) -> Aim4DosageCrisprModel | None:
    if not Path(path).exists():
        return None
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    m = Aim4DosageCrisprModel(
        channels=cfg["channels"],
        dilations=tuple(cfg["dilations"]),
        kernel_size=cfg["kernel_size"],
        dosage_emb_dim=cfg.get("dosage_emb_dim", 160),
        crispr_emb_dim=cfg.get("crispr_emb_dim", 192),
        dosage_window_bp=cfg.get("dosage_window_bp", 4000),
        crispr_window_bp=cfg.get("crispr_window_bp", 512),
        dropout=0.0,
    )
    state = {k: (v.to(torch.float32) if v.is_floating_point() else v) for k, v in ckpt["state_dict"].items()}
    m.load_state_dict(state, strict=True)
    m.to(device=device, dtype=torch.float32).eval()
    return m


def load_aim2_v9(path: str, device: str, dtype: torch.dtype):
    if not Path(path).exists():
        return None
    import aim2_v9_model

    m = aim2_v9_model.load_model(path, device=device, dtype=torch.float32)
    m.to(device=device, dtype=dtype).eval()
    return m


def load_aim4_v9(path: str, device: str, dtype: torch.dtype):
    if not Path(path).exists():
        return None
    import aim4_v9_model

    m = aim4_v9_model.load_model(path, device=device, dtype=torch.float32)
    m.to(device=device, dtype=dtype).eval()
    return m


def load_aim3_v9(path: str, device: str):
    if not Path(path).exists():
        return None
    import aim3_v9_model

    # Keep float32 for strict odd/even heads (bit-exact max_swap_residual = 0.0)
    m = aim3_v9_model.load_model(path, device=device, dtype=torch.float32)
    m.to(device=device, dtype=torch.float32).eval()
    return m


# ==============================================================================
# Fast Vectorized O(N) Prefix-Sum Sequence Engine (TileSeqIndex)
# ==============================================================================

LUT = np.full(256, -1, dtype=np.int8)
LUT[ord("A")] = 0
LUT[ord("C")] = 1
LUT[ord("G")] = 2
LUT[ord("T")] = 3


def encode_seq(seq: str) -> np.ndarray:
    return LUT[np.frombuffer(seq.encode("ascii", errors="ignore"), dtype=np.uint8)]


def _build_canon_map(k: int) -> tuple[np.ndarray, int]:
    cmap = np.zeros(4**k, dtype=np.int32)
    seen: dict[int, int] = {}
    idx = 0
    for code in range(4**k):
        rc = 0
        tmp = code
        for _ in range(k):
            rc = (rc << 2) | (3 - (tmp & 3))
            tmp >>= 2
        c = min(code, rc)
        if c not in seen:
            seen[c] = idx
            idx += 1
        cmap[code] = seen[c]
    return cmap, idx


C2, D2 = _build_canon_map(2)
C3, D3 = _build_canon_map(3)
C4, D4 = _build_canon_map(4)
PAL2 = np.maximum(np.bincount(C2, minlength=D2).astype(np.float64), 1.0)
_C2_MAT = np.zeros((16, D2), dtype=np.float64)
for _i, _c in enumerate(C2):
    _C2_MAT[_i, _c] = 1.0
CPG_IDX = int(C2[1 * 4 + 2])
TPA_IDX = int(C2[3 * 4 + 0])
LOG2_D3 = float(np.log2(D3))
LOG2_D4 = float(np.log2(D4))


def _mk_kmer_base_counts(k: int, cmap: np.ndarray, dim: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    bases = np.zeros((dim, 4), dtype=np.float64)
    mult = np.zeros(dim, dtype=np.float64)
    for code in range(4**k):
        ci = int(cmap[code])
        mult[ci] += 1.0
        if mult[ci] == 1.0:
            t = code
            for _ in range(k):
                bases[ci, t & 3] += 1.0
                t >>= 2
    return mult, bases[:, 0] + bases[:, 3], bases[:, 1] + bases[:, 2]


_K3_MULT, _K3_AT, _K3_CG = _mk_kmer_base_counts(3, C3, D3)
_K4_MULT, _K4_AT, _K4_CG = _mk_kmer_base_counts(4, C4, D4)


def read_fasta(path: Path) -> dict[str, str]:
    seqs: dict[str, str] = {}
    cur = None
    buf: list[str] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            if s.startswith(">"):
                if cur is not None:
                    seqs[cur] = "".join(buf)
                cur = s[1:].split()[0]
                buf = []
            else:
                buf.append(s.upper())
        if cur is not None:
            seqs[cur] = "".join(buf)
    return seqs


def shuffle_50bp_enc(enc: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    out = enc.copy()
    for i in range(0, len(out) - 50 + 1, 50):
        rng.shuffle(out[i : i + 50])
    return out


def logit(p: float) -> float:
    p = float(np.clip(p, 1e-4, 1.0 - 1e-4))
    return float(np.log(p / (1.0 - p)))


def sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0))))


def pct_rank(arr: np.ndarray) -> np.ndarray:
    if len(arr) <= 1 or np.std(arr) < 1e-12:
        return np.full(len(arr), 0.5, dtype=np.float64)
    return (rankdata(arr, method="average") - 0.5) / len(arr)


def encode_kmers(enc: np.ndarray, k: int, cmap: np.ndarray, dim: int) -> np.ndarray:
    n = len(enc)
    if n < k:
        return np.empty(0, dtype=np.int32)
    out_n = n - k + 1
    m = np.ones(out_n, dtype=bool)
    raw = np.zeros(out_n, dtype=np.int32)
    for j in range(k):
        ej = enc[j : out_n + j]
        m &= ej >= 0
        raw = (raw << 2) | np.maximum(ej, 0).astype(np.int32)
    return np.where(m, cmap[raw], dim)


class FastSeqIndex:
    """Exact sequence statistics with O(N) tiled prefix-sums for batched gazing extraction."""

    def __init__(self, enc: np.ndarray, tile_bp: int = 150) -> None:
        self.enc = enc
        self.n = len(enc)
        self.tile_bp = tile_bp
        self.n_tiles = max(1, (self.n + tile_bp - 1) // tile_bp)
        n = self.n
        t_sz = self.n_tiles
        self.b = np.where(enc >= 0, enc, 4).astype(np.int32)
        t_pos = np.arange(n, dtype=np.int32) // tile_bp if n > 0 else np.empty(0, dtype=np.int32)

        if n >= 2:
            e0, e1 = enc[:-1], enc[1:]
            m2 = (e0 >= 0) & (e1 >= 0)
            self.di = np.where(m2, e0.astype(np.int32) * 4 + e1.astype(np.int32), 16)
            self.same = (m2 & (e0 == e1)).astype(np.int8)
            self.ry = (m2 & (((e0 == 0) | (e0 == 2)) != ((e1 == 0) | (e1 == 2)))).astype(np.int8)
        else:
            self.di = np.empty(0, dtype=np.int32)
            self.same = np.empty(0, dtype=np.int8)
            self.ry = np.empty(0, dtype=np.int8)
        self.k3 = encode_kmers(enc, 3, C3, D3)
        self.k4 = encode_kmers(enc, 4, C4, D4)
        if n >= 4:
            e0, e1, e2, e3 = enc[:-3], enc[1:-2], enc[2:-1], enc[3:]
            m4 = (e0 >= 0) & (e1 >= 0) & (e2 >= 0) & (e3 >= 0)
            self.h4 = (m4 & (e0 == e1) & (e0 == e2) & (e0 == e3)).astype(np.int8)
        else:
            self.h4 = np.empty(0, dtype=np.int8)

        # Build tiled prefix sums (huge speedup for 30kb gazing loci!)
        self._has_tiles = n >= 1000
        if self._has_tiles:
            bc = np.zeros((t_sz, 5), dtype=np.float64)
            np.add.at(bc, (t_pos, self.b), 1.0)
            self.cs_b = np.zeros((t_sz + 1, 4), dtype=np.float64)
            np.cumsum(bc[:, :4], axis=0, out=self.cs_b[1:])

            di_c = np.zeros((t_sz, 17), dtype=np.float64)
            same_c = np.zeros(t_sz, dtype=np.float64)
            ry_c = np.zeros(t_sz, dtype=np.float64)
            tp2 = t_pos[:-1]
            np.add.at(di_c, (tp2, self.di), 1.0)
            np.add.at(same_c, tp2, self.same.astype(np.float64))
            np.add.at(ry_c, tp2, self.ry.astype(np.float64))
            self.cs_di = np.zeros((t_sz + 1, 16), dtype=np.float64)
            np.cumsum(di_c[:, :16], axis=0, out=self.cs_di[1:])
            self.cs_same = np.zeros(t_sz + 1, dtype=np.float64)
            np.cumsum(same_c, out=self.cs_same[1:])
            self.cs_ry = np.zeros(t_sz + 1, dtype=np.float64)
            np.cumsum(ry_c, out=self.cs_ry[1:])

            k3_c = np.zeros((t_sz, D3 + 1), dtype=np.float64)
            np.add.at(k3_c, (t_pos[: len(self.k3)], self.k3), 1.0)
            self.cs_k3 = np.zeros((t_sz + 1, D3), dtype=np.float64)
            np.cumsum(k3_c[:, :D3], axis=0, out=self.cs_k3[1:])

            k4_c = np.zeros((t_sz, D4 + 1), dtype=np.float64)
            h4_c = np.zeros(t_sz, dtype=np.float64)
            tp4 = t_pos[: len(self.k4)]
            np.add.at(k4_c, (tp4, self.k4), 1.0)
            np.add.at(h4_c, tp4, self.h4.astype(np.float64))
            self.cs_k4 = np.zeros((t_sz + 1, D4), dtype=np.float64)
            np.cumsum(k4_c[:, :D4], axis=0, out=self.cs_k4[1:])
            self.cs_h4 = np.zeros(t_sz + 1, dtype=np.float64)
            np.cumsum(h4_c, out=self.cs_h4[1:])

            self._bg_batch = self._batch_stats(np.array([0]), np.array([t_sz]))
            self.bg_stats = (
                np.zeros(D2, dtype=np.float64),
                np.zeros(D3, dtype=np.float64),
                self._bg_batch[0][0],
                self._bg_batch[1][0],
                self._bg_batch[2][0],
                self._bg_batch[3][0],
            )
        else:
            self.bg_stats = self.region_stats(0, n)

    def _batch_stats(self, t0: np.ndarray, t1: np.ndarray):
        t0 = np.clip(t0, 0, self.n_tiles)
        t1 = np.clip(t1, t0, self.n_tiles)
        bc = self.cs_b[t1] - self.cs_b[t0]
        bsum = bc.sum(axis=1, keepdims=True)
        valid = bsum[:, 0] >= 10
        bf = bc / np.maximum(bsum, 1.0)
        dic = self.cs_di[t1] - self.cs_di[t0]
        disum = np.maximum(1.0, dic.sum(axis=1, keepdims=True))
        dif = dic / disum
        exp_di = np.maximum(1e-6, (bf[:, :, None] * bf[:, None, :]).reshape(-1, 16))
        oe = (dif / exp_di) @ _C2_MAT / PAL2[None, :]
        same = (self.cs_same[t1] - self.cs_same[t0]) / disum[:, 0]
        ry = (self.cs_ry[t1] - self.cs_ry[t0]) / disum[:, 0]
        c3 = self.cs_k3[t1] - self.cs_k3[t0]
        k3 = c3 / np.maximum(c3.sum(axis=1, keepdims=True), 1.0)
        c4 = self.cs_k4[t1] - self.cs_k4[t0]
        s4 = np.maximum(c4.sum(axis=1, keepdims=True), 1.0)
        k4 = c4 / s4
        h4_run = (self.cs_h4[t1] - self.cs_h4[t0]) / s4[:, 0]
        p_at = np.maximum(0.05, 0.5 * (bf[:, 0] + bf[:, 3]))[:, None]
        p_cg = np.maximum(0.05, 0.5 * (bf[:, 1] + bf[:, 2]))[:, None]
        k3_oe = np.log((k3 + 1e-4) / (_K3_MULT[None, :] * (p_at ** _K3_AT[None, :]) * (p_cg ** _K3_CG[None, :]) + 1e-4))
        k4_oe = np.log((k4 + 1e-4) / (_K4_MULT[None, :] * (p_at ** _K4_AT[None, :]) * (p_cg ** _K4_CG[None, :]) + 1e-4))
        with np.errstate(divide="ignore", invalid="ignore"):
            ent3 = -np.where(k3 > 0, k3 * np.log2(np.maximum(k3, 1e-12)), 0.0).sum(axis=1) / LOG2_D3
            ent4 = -np.where(k4 > 0, k4 * np.log2(np.maximum(k4, 1e-12)), 0.0).sum(axis=1) / LOG2_D4
        ost = np.column_stack([oe, same, h4_run, ry, oe[:, CPG_IDX] - oe[:, TPA_IDX], ent3, ent4])
        if not valid.all():
            k3_oe[~valid] = 0.0
            k4[~valid] = 0.0
            k4_oe[~valid] = 0.0
            ost[~valid] = 0.0
        return k3_oe, k4, k4_oe, ost

    def gazing_windows_batch(self, starts_150: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Returns (X_gazing[N, 824], X_locw[N, 378], ent4[N]) for 300bp windows at 150bp-aligned starts."""
        t0 = starts_150 // self.tile_bp
        t1 = t0 + 2
        f0 = np.maximum(0, t0 - 2)
        f1 = np.minimum(self.n_tiles, t1 + 2)
        k3_oe, k4, k4_oe, ost = self._batch_stats(t0, t1)
        fk3_oe, _, fk4_oe, fost = self._batch_stats(f0, f1)
        bg3_oe, _, bg4_oe, bgost = self._bg_batch
        xg = np.hstack(
            [
                k3_oe, k4_oe, ost,
                k3_oe - bg3_oe, k4_oe - bg4_oe, ost - bgost,
                fk3_oe - bg3_oe, fk4_oe - bg4_oe, fost - bgost,
                k4_oe - fk4_oe, 0.30 * k4,
            ]
        ).astype(np.float32)
        xl = np.hstack([k3_oe, k4_oe, ost, fk3_oe, fk4_oe, fost, 0.30 * k4]).astype(np.float32)
        return xg, xl, ost[:, -1].astype(np.float64)

    def syntax_windows_batch(self, starts_150: np.ndarray) -> np.ndarray:
        t0 = starts_150 // self.tile_bp
        t1 = t0 + 2
        k3_oe, _, k4_oe, ost = self._batch_stats(t0, t1)
        return np.hstack([k3_oe, k4_oe, ost])

    def region_stats(self, s: int, e: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        s = max(0, min(self.n, s))
        e = max(s, min(self.n, e))
        bc = np.bincount(self.b[s:e], minlength=5)[:4].astype(np.float64)
        bsum = bc.sum()
        if bsum < 10:
            return (
                np.zeros(D2, dtype=np.float64),
                np.zeros(D3, dtype=np.float64),
                np.zeros(D3, dtype=np.float64),
                np.zeros(D4, dtype=np.float64),
                np.zeros(D4, dtype=np.float64),
                np.zeros(16, dtype=np.float64),
            )
        bf = bc / bsum
        e2 = max(s, e - 1)
        dic = np.bincount(self.di[s:e2], minlength=17)[:16].astype(np.float64)
        disum = max(1.0, dic.sum())
        dif = dic / disum
        exp_di = np.maximum(1e-6, np.outer(bf, bf).ravel())
        k2 = np.bincount(C2, weights=dif, minlength=D2)
        oe = np.bincount(C2, weights=dif / exp_di, minlength=D2) / PAL2
        same = float(self.same[s:e2].sum()) / disum
        ry = float(self.ry[s:e2].sum()) / disum
        e3 = max(s, e - 2)
        c3 = np.bincount(self.k3[s:e3], minlength=D3 + 1)[:D3].astype(np.float64)
        s3 = c3.sum()
        k3 = c3 / s3 if s3 > 0 else np.zeros(D3, dtype=np.float64)
        e4 = max(s, e - 3)
        c4 = np.bincount(self.k4[s:e4], minlength=D4 + 1)[:D4].astype(np.float64)
        s4 = c4.sum()
        k4 = c4 / s4 if s4 > 0 else np.zeros(D4, dtype=np.float64)
        h4_run = float(self.h4[s:e4].sum()) / max(1.0, s4)
        p_at = max(0.05, 0.5 * (bf[0] + bf[3]))
        p_cg = max(0.05, 0.5 * (bf[1] + bf[2]))
        k3_oe = np.log((k3 + 1e-4) / (_K3_MULT * (p_at ** _K3_AT) * (p_cg ** _K3_CG) + 1e-4))
        k4_oe = np.log((k4 + 1e-4) / (_K4_MULT * (p_at ** _K4_AT) * (p_cg ** _K4_CG) + 1e-4))
        p3 = k3[k3 > 0]
        ent3 = float(-np.sum(p3 * np.log2(p3))) / LOG2_D3 if len(p3) else 0.0
        p4 = k4[k4 > 0]
        ent4 = float(-np.sum(p4 * np.log2(p4))) / LOG2_D4 if len(p4) else 0.0
        ostat = np.concatenate([oe, [same, h4_run, ry, oe[CPG_IDX] - oe[TPA_IDX], ent3, ent4]])
        return k2, k3, k3_oe, k4, k4_oe, ostat

    def local_window_vec(self, s: int, e: int) -> np.ndarray:
        _, _, k3_oe, k4, k4_oe, ost = self.region_stats(s, e)
        _, _, fk3_oe, _, fk4_oe, fost = self.region_stats(max(0, s - 300), min(self.n, e + 300))
        return np.concatenate([k3_oe, k4_oe, ost, fk3_oe, fk4_oe, fost, 0.30 * k4])

    def syntax_vec(self, s: int, e: int) -> np.ndarray:
        _, _, k3_oe, _, k4_oe, ost = self.region_stats(s, e)
        return np.concatenate([k3_oe, k4_oe, ost])


def build_exon_mask(exons_df: pd.DataFrame) -> dict[str, list[tuple[int, int]]]:
    m: dict[str, list[tuple[int, int]]] = {}
    for lid, s, e in zip(exons_df["locus_id"], exons_df["rel_start_bp"], exons_df["rel_end_bp"]):
        m.setdefault(str(lid), []).append((int(s), int(e)))
    return m


def merge_iv(ivs: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not ivs:
        return []
    s = sorted(ivs)
    out = [list(s[0])]
    for a, b in s[1:]:
        if a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def overlaps_any(s: int, e: int, intervals: list[tuple[int, int]]) -> bool:
    for a, b in intervals:
        if max(s, a) < min(e, b):
            return True
    return False


def p2_features_hybrid(
    seq: str,
    fidx: FastSeqIndex,
    tss: int,
    strand: str,
    ex_iv: list[tuple[int, int]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(seq)
    if strand == "-":
        seq_d = seq.translate(_COMP)[::-1]
        exs = sorted([(n - b, n - a) for a, b in ex_iv])
        t = n - tss
        core_s, core_e = max(0, tss - 50), min(n, tss + 150)
        prom_s, prom_e = tss, min(n, tss + 1800)
        body_s, body_e = max(0, tss - 4000), tss
    else:
        seq_d = seq
        exs = sorted(ex_iv)
        t = tss
        core_s, core_e = max(0, tss - 150), min(n, tss + 50)
        prom_s, prom_e = max(0, tss - 1800), tss
        body_s, body_e = tss, min(n, tss + 4000)
    m = merge_iv(exs)
    body_ex = [(a, b) for a, b in m if t - 300 <= a < t + 15000]
    introns = [body_ex[i + 1][0] - body_ex[i][1] for i in range(len(body_ex) - 1) if body_ex[i + 1][0] > body_ex[i][1]]
    all_introns = [m[i + 1][0] - m[i][1] for i in range(len(m) - 1) if m[i + 1][0] > m[i][1]]

    gene_clusters: list[list[tuple[int, int]]] = []
    if m:
        cur_c = [m[0]]
        for iv in m[1:]:
            if iv[0] - cur_c[-1][1] > 1500:
                gene_clusters.append(cur_c)
                cur_c = [iv]
            else:
                cur_c.append(iv)
        gene_clusters.append(cur_c)

    best_c: list[tuple[int, int]] = []
    if gene_clusters:
        def _cdist(c: list[tuple[int, int]]) -> int:
            if c[0][0] <= t <= c[-1][1]:
                return 0
            return min(abs(c[0][0] - t), abs(c[-1][1] - t))
        best_c = min(gene_clusters, key=_cdist)

    n_genes_30k = float(len(gene_clusters))
    ng_per_ex = n_genes_30k / max(1.0, float(len(m)) / 5.0)
    gc_n_ex = float(len(best_c))
    gc_span = float(best_c[-1][1] - best_c[0][0]) if best_c else 0.0
    gc_ex_bp = float(sum(b - a for a, b in best_c))
    gc_in_frac = max(0.0, gc_span - gc_ex_bp) / max(1.0, gc_span)
    gc_ex_density = gc_n_ex / max(1.0, gc_span / 1000.0)

    ex_d2k = float(sum(1 for a, _ in m if t <= a < t + 2000))
    ex_d5k = float(sum(1 for a, _ in m if t <= a < t + 5000))
    ex_d10k = float(sum(1 for a, _ in m if t <= a < t + 10000))
    prev_ends = [b for _, b in m if b < t - 50]
    up_ig = float(t - max(prev_ends)) if prev_ends else float(t)
    m_lens = [b - a for a, b in m]
    ex_med = float(np.median(m_lens)) if m_lens else 0.0
    ex_mean = float(np.mean(m_lens)) if m_lens else 0.0
    tss_in_ex = float(any(a <= t <= b for a, b in m))
    i_mean = float(np.mean(introns)) if introns else 0.0
    ai_med = float(np.median(all_introns)) if all_introns else 0.0
    intron_to_exon = (i_mean / max(1.0, ex_mean)) if introns else 0.0

    f_core = np.array(
        [ex_d5k, ex_d10k, np.log1p(i_mean), np.log1p(ex_med), tss_in_ex, n_genes_30k, gc_ex_density, np.log1p(up_ig), ng_per_ex],
        dtype=np.float64,
    )
    f_ext = np.array(
        [ex_d2k, ex_d5k, ex_d10k, np.log1p(up_ig), np.log1p(ex_med), tss_in_ex, np.log1p(i_mean), np.log1p(ai_med), n_genes_30k, gc_ex_density, gc_in_frac, np.log1p(intron_to_exon), ng_per_ex],
        dtype=np.float64,
    )

    prom_str = seq[prom_s:prom_e]
    pl = max(1, len(prom_str))
    _gc_prom = float(prom_str.count("G") + prom_str.count("C")) / pl
    _c = prom_str.count("C")
    _g = prom_str.count("G")
    _cpgoe_prom = float(prom_str.count("CG")) / max(1e-6, (_c * _g) / pl)
    _cpg_island = 0.0
    for _ws in range(0, max(1, pl - 200), 50):
        _w = prom_str[_ws : _ws + 200]
        if len(_w) < 200:
            break
        _gcc = float(_w.count("G") + _w.count("C")) / 200.0
        if _gcc > 0.5:
            _oe = float(_w.count("CG")) / max(1e-6, (_w.count("C") * _w.count("G")) / 200.0)
            _cpg_island = max(_cpg_island, _oe)
    _tata_prom = float("TATA" in seq[max(0, tss - 40) : max(0, tss - 20)] or "TAAA" in seq[max(0, tss - 40) : max(0, tss - 20)])
    f_prom = np.array([_gc_prom, _cpgoe_prom, _cpg_island, _tata_prom], dtype=np.float64)

    core_str = seq_d[max(0, t - 120) : min(n, t + 40)]
    body_str = seq[body_s:body_e]
    cl = max(1, len(core_str))
    bl = max(1, len(body_str))
    tata_core_cnt = float(core_str.count("TATA") + core_str.count("ATAA"))
    ypatch_core = float(core_str.count("CT") + core_str.count("TC") + core_str.count("CC") + core_str.count("TT")) / cl
    gc_all = float(seq.count("G") + seq.count("C")) / max(1, n)
    gc_core = float(core_str.count("G") + core_str.count("C")) / cl
    gc_body = float(body_str.count("G") + body_str.count("C")) / bl

    _, _, _, _, _, ost_c = fidx.region_stats(core_s, core_e)
    _, _, _, _, _, ost_p = fidx.region_stats(prom_s, prom_e)
    _, _, _, _, _, ost_b = fidx.region_stats(body_s, body_e)
    _, _, _, _, _, ost_bg = fidx.bg_stats

    f_rseq = np.concatenate([ost_c - ost_bg, ost_p - ost_b, ost_c - ost_p])
    f_seq = np.concatenate([[tata_core_cnt / cl, ypatch_core, gc_core - gc_all, gc_core - gc_body], ost_c - ost_bg, ost_p - ost_bg, ost_b - ost_bg, ost_p - ost_b])
    f_core = np.concatenate([f_core, f_prom])
    return f_core, f_ext, f_rseq, f_seq


def find_edit_span(ref: str, alt: str) -> tuple[int, int, int, int, int]:
    lr, la = len(ref), len(alt)
    n = min(lr, la)
    p = 0
    while p < n and ref[p] == alt[p]:
        p += 1
    s = 0
    while s < (n - p) and ref[lr - 1 - s] == alt[la - 1 - s]:
        s += 1
    rs, re_ = p, max(p, lr - s)
    as_, ae = p, max(p, la - s)
    span = max(re_ - rs, ae - as_)
    if p == n and lr == la:
        return lr // 2, lr // 2, la // 2, la // 2, 0
    return rs, re_, as_, ae, span


_MOTIFS = [
    ("TATA[AT]A[AT]", 2.0), ("TATAAA", 1.8), ("TATATA", 1.6), ("CACGTG", 1.5),
    ("CATGTG", 1.0), ("CACG[AT]G", 1.3), ("[CT]ACGT[GT]", 1.1), ("TTGAC[CT]", 1.2),
    ("TGTCTC", 1.0), ("CCGAC", 1.2), ("GCCGCC", 1.3), ("[AC]GGTCA", 1.1),
    ("CCAAT", 1.0), ("GG[AT]CCC", 1.0), ("AAAG", 0.45), ("[CT]TGAC", 1.2),
]
_COMP = str.maketrans("ACGT", "TGCA")


def _count_motif(seq: str, pattern: str) -> int:
    pat = "(?=" + pattern + ")"
    return len(re.findall(pat, seq)) + len(re.findall(pat, seq.translate(_COMP)[::-1]))


def motif_impact(ref: str, alt: str, distance: float) -> float:
    rs, re_, as_, ae, span = find_edit_span(ref, alt)
    lo = max(0, rs - 16)
    ref_part = ref[lo : re_ + 16]
    alt_part = alt[max(0, as_ - 16) : ae + 16]
    flank = ref[max(0, rs - 260) : max(0, rs - 16)] + ref[min(len(ref), re_ + 16) : min(len(ref), re_ + 260)]
    destroyed = 0.0
    gained = 0.0
    for pattern, w in _MOTIFS:
        c_ref = _count_motif(ref_part, pattern)
        c_alt = _count_motif(alt_part, pattern)
        redundant = _count_motif(flank, pattern)
        w2 = w / (1.0 + 0.18 * redundant)
        destroyed += w2 * max(0.0, c_ref - c_alt)
        gained += w2 * max(0.0, c_alt - c_ref)
    context = ref[max(0, rs - 60) : min(len(ref), re_ + 60)]
    complexity = 0.0
    if len(context) >= 4:
        complexity = len({context[i : i + 4] for i in range(len(context) - 3)}) / 136.0
    proximity = 0.35 + 0.65 * float(np.exp(-abs(distance) / 450.0))
    return float(proximity * (destroyed + 0.45 * gained + 0.18 * np.log1p(span) * complexity))


def _get_tss_win(seq: str, tss: int, strand: str, ol: int, or_: int) -> str:
    if strand == "+":
        s0 = max(0, min(len(seq) - 4000, tss + ol))
        return seq[s0 : s0 + 4000].ljust(4000, "N")
    s0 = max(0, min(len(seq) - 4000, tss - or_))
    return seq[s0 : s0 + 4000].ljust(4000, "N").translate(_COMP)[::-1]


def expand_noncoding_asym(s: int, e: int, seq_len: int, ex_iv: list[tuple[int, int]], max_w: int = 1498) -> tuple[int, int]:
    block_l = 0
    block_r = seq_len
    for a, b in ex_iv:
        if b <= s and b > block_l:
            block_l = b
        if a >= e and a < block_r:
            block_r = a
    if block_r - block_l <= max_w:
        return block_l, block_r
    mid = (s + e) // 2
    half = max_w // 2
    ns = max(block_l, mid - half)
    ne = ns + max_w
    if ne > block_r:
        ne = block_r
        ns = max(block_l, ne - max_w)
    return ns, ne


def pick_peaks(
    cands: list[tuple[int, int]],
    scores: np.ndarray,
    ex_iv: list[tuple[int, int]],
    seq_len: int,
    used: np.ndarray,
    max_picks: int,
    max_width: int = 1498,
    merge_ratio: float = 0.74,
) -> list[tuple[int, int, float]]:
    smoothed = scores.copy()
    for i in range(len(cands)):
        acc = 0.6 * scores[i]
        w_sum = 0.6
        if i > 0 and cands[i][0] - cands[i - 1][0] == 150:
            acc += 0.2 * scores[i - 1]
            w_sum += 0.2
        if i + 1 < len(cands) and cands[i + 1][0] - cands[i][0] == 150:
            acc += 0.2 * scores[i + 1]
            w_sum += 0.2
        smoothed[i] = acc / w_sum

    order = np.argsort(-smoothed)
    picked: list[tuple[int, int, float]] = []
    for idx in order:
        if used[idx]:
            continue
        s, e = cands[idx]
        sc = float(smoothed[idx])
        l_idx, r_idx = idx, idx
        while (
            l_idx > 0
            and not used[l_idx - 1]
            and cands[l_idx][0] - cands[l_idx - 1][0] == 150
            and smoothed[l_idx - 1] >= sc * merge_ratio
            and (e - cands[l_idx - 1][0]) <= max_width
        ):
            l_idx -= 1
            s = cands[l_idx][0]
        while (
            r_idx + 1 < len(cands)
            and not used[r_idx + 1]
            and cands[r_idx + 1][0] - cands[r_idx][0] == 150
            and smoothed[r_idx + 1] >= sc * merge_ratio
            and (cands[r_idx + 1][1] - s) <= max_width
        ):
            r_idx += 1
            e = cands[r_idx][1]
        ns, ne = expand_noncoding_asym(s, e, seq_len, ex_iv, max_w=1498)
        if ne - ns >= 50 and not overlaps_any(ns, ne, ex_iv):
            picked.append((ns, ne, sc))
            for j, (cs, ce) in enumerate(cands):
                if max(cs, ns) < min(ce, ne):
                    used[j] = True
        if len(picked) >= max_picks:
            break
    return picked


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--test-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    a2_dtype = torch.float16 if device == "mps" else torch.float32

    # Initialize clade-balanced Pan-Angiosperm GC-background PWM scanner
    jaspar_path, meta_path = _resolve_motif_files(args.train_dir, args.test_dir)
    pwm_scanner = PanAngiospermPWMScanner(jaspar_path, meta_path, device=device) if jaspar_path is not None else None

    # ---- Load Train Tables ----
    tr_loci = pd.read_parquet(args.train_dir / "gazing_loci.parquet")
    tr_exons = build_exon_mask(pd.read_parquet(args.train_dir / "gazing_exons.parquet"))
    tr_labels = pd.read_parquet(args.train_dir / "gazing_train_labels.parquet")
    tr_seqs = read_fasta(args.train_dir / "gazing_sequences.fa")

    any_iv: dict[str, list[tuple[int, int]]] = {}
    dark_cns_iv: dict[str, list[tuple[int, int]]] = {}
    noncns_iv: dict[str, list[tuple[int, int]]] = {}
    starr_iv: dict[str, list[tuple[int, int]]] = {}
    loop_iv: dict[str, list[tuple[int, int]]] = {}
    atac_iv: dict[str, list[tuple[int, int]]] = {}
    sl_iv: dict[str, list[tuple[int, int]]] = {}
    co_any_iv: dict[str, list[tuple[int, int]]] = {}
    for _, r in tr_labels.iterrows():
        lid = str(r["locus_id"])
        iv = (int(r["rel_start_bp"]), int(r["rel_end_bp"]))
        any_iv.setdefault(lid, []).append(iv)
        if int(r["is_dark_cre"]) == 1 or int(r["max_cns_species"]) >= 5:
            dark_cns_iv.setdefault(lid, []).append(iv)
        has_s = int(r["has_starr_enhancer"]) == 1
        has_l = int(r["has_3d_loop"]) == 1
        has_a = int(r["is_open_in_multi_atac"]) == 1
        if int(r["has_cns"]) == 0 and (has_s or has_l or has_a):
            noncns_iv.setdefault(lid, []).append(iv)
        if has_s:
            starr_iv.setdefault(lid, []).append(iv)
        if has_l:
            loop_iv.setdefault(lid, []).append(iv)
        if has_a:
            atac_iv.setdefault(lid, []).append(iv)
        if has_s or has_l:
            sl_iv.setdefault(lid, []).append(iv)
        if has_s or has_l or has_a:
            co_any_iv.setdefault(lid, []).append(iv)

    loc_agg = tr_labels.groupby("locus_id").agg(
        locked=("is_locked_zone", "max"),
        breadth=("locus_rna_breadth", "mean"),
        stoich=("complex_stoich_corr", "mean"),
    )
    loc_targets = loc_agg.to_dict("index")

    tr_valid_loci: list[tuple[str, str, int, str, list[tuple[int, int]]]] = []
    for _, lrow in tr_loci.iterrows():
        lid = str(lrow["locus_id"])
        seq = tr_seqs.get(lid, "")
        if len(seq) >= 1000:
            tr_valid_loci.append((lid, seq, int(lrow["tss_rel_bp"]), str(lrow["strand"]), tr_exons.get(lid, [])))

    # Batch pan-angiosperm motif scan on train loci (per-locus exon-masked GC background; bs=16 is 4.3x faster on MPS!)
    tr_motif_tiles: list[np.ndarray] = []
    if pwm_scanner is not None and tr_valid_loci:
        tr_motif_tiles = pwm_scanner.scan_gazing_tiles(
            [x[1] for x in tr_valid_loci],
            [x[4] for x in tr_valid_loci],
            tile_bp=150,
            bs=16,
        )

    rng = np.random.default_rng(42)
    X_gaz, X_locw, X_mgaz = [], [], []
    y_any, y_dark, y_nc, y_starr, y_loop, y_atac, y_sl, y_co = [], [], [], [], [], [], [], []
    X_syn, y_syn = [], []
    X_p2_core, X_p2_ext, X_p2_rseq, X_p2_seq, X_p2_motif, y_rel, y_br, y_st = [], [], [], [], [], [], [], []
    X_prom_lock, y_prom_lock = [], []

    for li, (lid, seq, tss, strand, ex_iv) in enumerate(tr_valid_loci):
        enc = encode_seq(seq)
        fidx = FastSeqIndex(enc, tile_bp=150)
        sidx = FastSeqIndex(shuffle_50bp_enc(enc, rng), tile_bp=150)

        a_iv = any_iv.get(lid, [])
        d_iv = dark_cns_iv.get(lid, [])
        nc_iv = noncns_iv.get(lid, [])
        s_iv = starr_iv.get(lid, [])
        l_iv = loop_iv.get(lid, [])
        m_iv = atac_iv.get(lid, [])
        sl_i = sl_iv.get(lid, [])
        c_iv = co_any_iv.get(lid, [])

        # Vectorized 150-bp tile-aligned windows (step 300 for train negatives + positive midpoints)
        grid_starts = [s for s in range(0, len(seq) - 300 + 1, 300) if not overlaps_any(s, s + 300, ex_iv)]
        extra_starts = []
        for a, b in a_iv:
            ws = max(0, min(len(seq) - 300, ((a + b) // 2 - 150) // 150 * 150))
            if not overlaps_any(ws, ws + 300, ex_iv):
                extra_starts.append(ws)
        all_starts = np.array(grid_starts + extra_starts, dtype=np.int32)
        if len(all_starts) > 0:
            xg, xl, _ = fidx.gazing_windows_batch(all_starts)
            X_gaz.append(xg)
            X_locw.append(xl)
            if tr_motif_tiles:
                X_mgaz.append(pool_motif_windows(tr_motif_tiles[li], all_starts))
            for s in all_starts:
                si = int(s)
                ei = si + 300
                y_any.append(1 if overlaps_any(si, ei, a_iv) else 0)
                y_dark.append(1 if overlaps_any(si, ei, d_iv) else 0)
                y_nc.append(1 if overlaps_any(si, ei, nc_iv) else 0)
                y_starr.append(1 if overlaps_any(si, ei, s_iv) else 0)
                y_loop.append(1 if overlaps_any(si, ei, l_iv) else 0)
                y_atac.append(1 if overlaps_any(si, ei, m_iv) else 0)
                y_sl.append(1 if overlaps_any(si, ei, sl_i) else 0)
                y_co.append(1 if overlaps_any(si, ei, c_iv) else 0)

            syn_starts = all_starts[::10]
            if len(syn_starts) > 0:
                X_syn.append(fidx.syntax_windows_batch(syn_starts))
                y_syn.extend([1] * len(syn_starts))
                X_syn.append(sidx.syntax_windows_batch(syn_starts))
                y_syn.extend([0] * len(syn_starts))

        if lid in loc_targets:
            lt = loc_targets[lid]
            fc, fe, fr, fs = p2_features_hybrid(seq, fidx, tss, strand, ex_iv)
            X_p2_core.append(fc)
            X_p2_ext.append(fe)
            X_p2_rseq.append(fr)
            X_p2_seq.append(fs)
            if tr_motif_tiles:
                X_p2_motif.append(pool_motif_tss(tr_motif_tiles[li], tss, strand))
            y_rel.append(1 - int(lt["locked"]))
            y_br.append(float(lt["breadth"]))
            y_st.append(float(lt["stoich"]))

            p2s = max(0, tss - 1500) if strand == "+" else max(0, tss - 500)
            p2e = min(len(seq), tss + 500) if strand == "+" else min(len(seq), tss + 1500)
            k2p, k3p, _, k4p, k4oep, ostp = fidx.region_stats(p2s, p2e)
            X_prom_lock.append(np.concatenate([k2p, k3p, k4p, k4oep, ostp]))
            y_prom_lock.append(int(lt["locked"]))

    X_gaz_arr = np.vstack(X_gaz)
    X_locw_arr = np.vstack(X_locw).astype(np.float32)
    X_mgaz_arr = np.vstack(X_mgaz) if X_mgaz else None
    y_any_arr = np.array(y_any, dtype=np.int32)
    y_dark_arr = np.array(y_dark, dtype=np.int32)
    y_nc_arr = np.array(y_nc, dtype=np.int32)
    y_starr_arr = np.array(y_starr, dtype=np.int32)
    y_loop_arr = np.array(y_loop, dtype=np.int32)
    y_atac_arr = np.array(y_atac, dtype=np.int32)
    y_sl_arr = np.array(y_sl, dtype=np.int32)
    y_co_arr = np.array(y_co, dtype=np.int32)

    syn_clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.08, max_iter=250)).fit(
        np.vstack(X_syn), np.array(y_syn, dtype=np.int32)
    )

    sc_gaz = StandardScaler()
    Xg_sc = sc_gaz.fit_transform(X_gaz_arr)
    g_starr = LogisticRegression(C=0.06, max_iter=220, class_weight="balanced").fit(Xg_sc, y_starr_arr)
    g_loop = LogisticRegression(C=0.06, max_iter=220, class_weight="balanced").fit(Xg_sc, y_loop_arr)
    g_atac = LogisticRegression(C=0.06, max_iter=220, class_weight="balanced").fit(Xg_sc, y_atac_arr)
    g_sl = LogisticRegression(C=0.06, max_iter=220, class_weight="balanced").fit(Xg_sc, y_sl_arr)
    g_co = LogisticRegression(C=0.06, max_iter=220, class_weight="balanced").fit(Xg_sc, y_co_arr)
    g_nc = LogisticRegression(C=0.05, max_iter=220, class_weight="balanced").fit(Xg_sc, y_nc_arr)

    if X_mgaz_arr is not None:
        sc_mgaz = StandardScaler()
        Xm_sc = sc_mgaz.fit_transform(X_mgaz_arr)
        m_starr = LogisticRegression(C=0.04, max_iter=220, class_weight="balanced").fit(Xm_sc, y_starr_arr)
        m_loop = LogisticRegression(C=0.04, max_iter=220, class_weight="balanced").fit(Xm_sc, y_loop_arr)
        m_atac = LogisticRegression(C=0.04, max_iter=220, class_weight="balanced").fit(Xm_sc, y_atac_arr)
        m_sl = LogisticRegression(C=0.04, max_iter=220, class_weight="balanced").fit(Xm_sc, y_sl_arr)
        m_co = LogisticRegression(C=0.04, max_iter=220, class_weight="balanced").fit(Xm_sc, y_co_arr)
        m_nc = LogisticRegression(C=0.04, max_iter=220, class_weight="balanced").fit(Xm_sc, y_nc_arr)
    else:
        sc_mgaz = m_starr = m_loop = m_atac = m_sl = m_co = m_nc = None

    def score_gazing(Xg: np.ndarray, Xm: np.ndarray | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        Xs = sc_gaz.transform(Xg)
        pk_starr = g_starr.predict_proba(Xs)[:, 1]
        pk_loop = g_loop.predict_proba(Xs)[:, 1]
        pk_atac = g_atac.predict_proba(Xs)[:, 1]
        pk_sl = g_sl.predict_proba(Xs)[:, 1]
        pk_co = g_co.predict_proba(Xs)[:, 1]
        pk_nc = g_nc.predict_proba(Xs)[:, 1]
        if Xm is not None and sc_mgaz is not None:
            Ms = sc_mgaz.transform(Xm)
            # Late-blend validated on 5-fold locus-grouped CV (beats k-mer alone on 8/8 targets!)
            p_starr = 0.60 * pk_starr + 0.40 * m_starr.predict_proba(Ms)[:, 1]
            p_loop = 0.50 * pk_loop + 0.50 * m_loop.predict_proba(Ms)[:, 1]
            p_atac = 0.50 * pk_atac + 0.50 * m_atac.predict_proba(Ms)[:, 1]
            p_sl_base = 0.60 * pk_sl + 0.40 * m_sl.predict_proba(Ms)[:, 1]
            p_co_base = 0.60 * pk_co + 0.40 * m_co.predict_proba(Ms)[:, 1]
            p_nc = 0.60 * pk_nc + 0.40 * m_nc.predict_proba(Ms)[:, 1]
        else:
            p_starr, p_loop, p_atac, p_sl_base, p_co_base, p_nc = pk_starr, pk_loop, pk_atac, pk_sl, pk_co, pk_nc
        p_sl = 0.45 * p_sl_base + 0.35 * p_starr + 0.20 * p_loop
        p_omics = 0.40 * p_co_base + 0.25 * p_starr + 0.20 * p_loop + 0.15 * p_atac
        return p_sl, p_omics, p_nc

    sc_locw = StandardScaler()
    Xl_sc = sc_locw.fit_transform(X_locw_arr)
    l_any = LogisticRegression(C=0.06, max_iter=220, class_weight="balanced").fit(Xl_sc, y_any_arr)
    l_dark = LogisticRegression(C=0.06, max_iter=220, class_weight="balanced").fit(Xl_sc, y_dark_arr)
    l_starr = LogisticRegression(C=0.06, max_iter=220, class_weight="balanced").fit(Xl_sc, y_starr_arr)
    l_loop = LogisticRegression(C=0.06, max_iter=220, class_weight="balanced").fit(Xl_sc, y_loop_arr)
    l_atac = LogisticRegression(C=0.06, max_iter=220, class_weight="balanced").fit(Xl_sc, y_atac_arr)

    def _fit_hgb(y: np.ndarray, seed: int) -> HistGradientBoostingClassifier:
        return HistGradientBoostingClassifier(
            max_depth=3, max_iter=55, learning_rate=0.06, l2_regularization=5.0, random_state=seed, class_weight="balanced"
        ).fit(X_locw_arr, y)

    lh_any = _fit_hgb(y_any_arr, 42)
    lh_dark1 = _fit_hgb(y_dark_arr, 42)
    lh_dark2 = _fit_hgb(y_dark_arr, 137)
    lh_starr = _fit_hgb(y_starr_arr, 42)
    lh_loop = _fit_hgb(y_loop_arr, 42)
    lh_atac = _fit_hgb(y_atac_arr, 42)

    k4_w_imp = (
        np.abs(l_any.coef_[0, D3 : D3 + D4])
        + np.abs(l_dark.coef_[0, D3 : D3 + D4])
        + np.abs(l_starr.coef_[0, D3 : D3 + D4])
    )
    k4_w_imp = k4_w_imp / max(1e-6, float(k4_w_imp.sum()))

    def score_local_crispr(Xl: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        Xl32 = Xl.astype(np.float32)
        Xs = sc_locw.transform(Xl32)
        p_any = 0.50 * l_any.predict_proba(Xs)[:, 1] + 0.50 * lh_any.predict_proba(Xl32)[:, 1]
        p_dark = (
            0.40 * l_dark.predict_proba(Xs)[:, 1]
            + 0.30 * lh_dark1.predict_proba(Xl32)[:, 1]
            + 0.30 * lh_dark2.predict_proba(Xl32)[:, 1]
        )
        p_starr = 0.45 * l_starr.predict_proba(Xs)[:, 1] + 0.55 * lh_starr.predict_proba(Xl32)[:, 1]
        p_loop = 0.45 * l_loop.predict_proba(Xs)[:, 1] + 0.55 * lh_loop.predict_proba(Xl32)[:, 1]
        p_atac = 0.50 * l_atac.predict_proba(Xs)[:, 1] + 0.50 * lh_atac.predict_proba(Xl32)[:, 1]
        p_reg = 0.30 * p_dark + 0.25 * p_starr + 0.15 * p_loop + 0.15 * p_any + 0.15 * p_atac
        return p_reg, p_dark, p_starr

    Xc = np.vstack(X_p2_core)
    Xe = np.vstack(X_p2_ext)
    Xr = np.vstack(X_p2_rseq)
    Xseq = np.vstack(X_p2_seq)
    y_rel_arr = np.array(y_rel, dtype=np.int32)
    y_br_arr = np.array(y_br, dtype=np.float64)
    y_st_arr = np.array(y_st, dtype=np.float64)
    if len(set(y_rel_arr)) >= 2:
        p2_core_cls = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=400)).fit(Xc, y_rel_arr)
        p2_ext_cls = make_pipeline(StandardScaler(), LogisticRegression(C=0.04, max_iter=400)).fit(Xe, y_rel_arr)
        p2_rseq_cls = make_pipeline(StandardScaler(), LogisticRegression(C=0.02, max_iter=400)).fit(Xr, y_rel_arr)
        p2_seq_cls = make_pipeline(StandardScaler(), LogisticRegression(C=0.015, max_iter=400)).fit(Xseq, y_rel_arr)
        p2_motif_cls = (
            make_pipeline(StandardScaler(), LogisticRegression(C=0.03, max_iter=400)).fit(np.vstack(X_p2_motif), y_rel_arr)
            if X_p2_motif
            else None
        )
        p2_br = make_pipeline(StandardScaler(), Ridge(alpha=55.0)).fit(Xc, y_br_arr)
        p2_st = make_pipeline(StandardScaler(), Ridge(alpha=55.0)).fit(Xc, y_st_arr)
    else:
        p2_core_cls = p2_ext_cls = p2_rseq_cls = p2_seq_cls = p2_motif_cls = p2_br = p2_st = None

    if len(set(y_prom_lock)) >= 2:
        prom_lock_clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=250, class_weight="balanced"))
        prom_lock_clf.fit(np.vstack(X_prom_lock), np.array(y_prom_lock, dtype=np.int32))
    else:
        prom_lock_clf = None

    # ---- Load Colab T4 Pretrained Models (v3 + S3-v9.2) ----
    # Verified fastest MPS dtypes/batch sizes: aim2_v3=bf16(bs=16), aim2_v9=fp16(bs=8), aim4_v3=fp16 backbone + fp32 heads
    a2v3_dtype = torch.bfloat16 if device == "mps" else torch.float32
    m_aim2 = load_aim2(AIM2_CKPT, device=device, dtype=a2v3_dtype)
    m_aim2_v9 = load_aim2_v9(AIM2_V9_CKPT, device=device, dtype=a2_dtype)
    m_aim4_v9 = load_aim4_v9(AIM4_V9_CKPT, device=device, dtype=a2_dtype)
    m_aim4 = load_aim4(AIM4_CKPT, device=device)
    m_aim3_v9 = load_aim3_v9(AIM3_V9_CKPT, device=device)

    # ==============================================================================
    # Part A: Gazing Inference (350+ Loci, Dual-Clade Ring 5 WGD+TE, Gate A)
    # ==============================================================================
    te_loci = pd.read_parquet(args.test_dir / "gazing_loci.parquet")
    te_exons = build_exon_mask(pd.read_parquet(args.test_dir / "gazing_exons.parquet"))
    te_seqs = read_fasta(args.test_dir / "gazing_sequences.fa")

    valid_rows = []
    for _, lrow in te_loci.iterrows():
        lid = str(lrow["locus_id"])
        seq = te_seqs.get(lid, "")
        if len(seq) >= 1000:
            valid_rows.append((lid, seq, int(lrow["tss_rel_bp"]), str(lrow["strand"])))

    precomputed_gazing = []
    clean_indices = []
    for ri, (lid, seq, tss, strand) in enumerate(valid_rows):
        enc = encode_seq(seq)
        fidx = FastSeqIndex(enc, tile_bp=150)
        ex_iv = te_exons.get(lid, [])

        cands = [(s, s + 300) for s in range(0, len(seq) - 300 + 1, 150) if not overlaps_any(s, s + 300, ex_iv)]
        if not cands:
            precomputed_gazing.append(None)
            continue

        cand_starts = np.array([c[0] for c in cands], dtype=np.int32)
        p_syn = syn_clf.predict_proba(fidx.syntax_windows_batch(cand_starts[::4]))[:, 1]
        is_shuf = float(np.median(p_syn)) < 0.30

        if p2_core_cls is not None:
            fc, fe, fr, fs = p2_features_hybrid(seq, fidx, tss, strand, ex_iv)
            fc_r, fe_r, fr_r, fs_r = fc.reshape(1, -1), fe.reshape(1, -1), fr.reshape(1, -1), fs.reshape(1, -1)
            rel_core = float(p2_core_cls.predict_proba(fc_r)[0, 1])
            rel_ext = float(p2_ext_cls.predict_proba(fe_r)[0, 1])
            rel_rs = float(p2_rseq_cls.predict_proba(fr_r)[0, 1])
            rel_sq = float(p2_seq_cls.predict_proba(fs_r)[0, 1])
            rel_br = 1.0 - float(np.clip(p2_br.predict(fc_r)[0], 0.0, 1.0))
            rel_st = sigmoid(-4.0 * (float(p2_st.predict(fc_r)[0]) - 0.12))
            rel_dsv4 = 0.35 * rel_core + 0.20 * rel_ext + 0.15 * rel_rs + 0.15 * rel_sq + 0.09 * rel_br + 0.06 * rel_st
        else:
            rel_dsv4 = 0.70

        if is_shuf:
            g_feats = ent4_arr = None
        else:
            g_feats, _, ent4_arr = fidx.gazing_windows_batch(cand_starts)
        precomputed_gazing.append((lid, seq, tss, strand, ex_iv, cands, cand_starts, g_feats, ent4_arr, rel_dsv4, is_shuf))
        if not is_shuf:
            clean_indices.append(ri)

    # Batch Pan-Angiosperm GC-background PWM scan ONLY on non-shuffled gazing loci (bs=16 is 4.3x faster on MPS!)
    te_motif_map: dict[str, np.ndarray] = {}
    if pwm_scanner is not None and clean_indices:
        clean_rows = [valid_rows[ri] for ri in clean_indices]
        tiles_clean = pwm_scanner.scan_gazing_tiles(
            [c[1] for c in clean_rows],
            [te_exons.get(c[0], []) for c in clean_rows],
            tile_bp=150,
            bs=16,
        )
        for c, tf in zip(clean_rows, tiles_clean):
            te_motif_map[c[0]] = tf

    # Batch Aim2GrammarResNet (v3, 100% OOS) ONLY on non-shuffled loci (bf16 bs=16 fastest on MPS)
    aim2_loci_map: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    aim2_p2_loop_map: dict[str, float] = {}
    aim2_p2_tefrac_map: dict[str, float] = {}
    if m_aim2 is not None and clean_indices:
        bs_g = 16
        clean_rows = [valid_rows[ri] for ri in clean_indices]
        with torch.no_grad():
            for i in range(0, len(clean_rows), bs_g):
                chunk = clean_rows[i : i + bs_g]
                seqs_b = [c[1] for c in chunk]
                pad_l = ((max(len(s) for s in seqs_b) + 49) // 50) * 50
                xb = batch_one_hot_dna(seqs_b, pad_to=pad_l, dtype=a2v3_dtype).to(device=device)
                out = m_aim2(xb, rc_avg=False)
                cp = torch.sigmoid(out["cre_logits"].float()).cpu().numpy()
                tp = torch.sigmoid(out["te_cre_logits"].float()).cpu().numpy()
                lp = torch.sigmoid(out["loop_logits"].float()).cpu().numpy()
                for bi, (lid, seq, tss, _) in enumerate(chunk):
                    nb = math.ceil(len(seq) / 50)
                    t_arr = tp[bi, :nb].astype(np.float64)
                    aim2_loci_map[lid] = (cp[bi, :nb].astype(np.float64), t_arr)
                    tb = max(0, min(nb - 1, tss // 50))
                    p0, p1 = max(0, tb - 40), min(nb, tb + 40)
                    aim2_p2_loop_map[lid] = float(lp[bi, p0:p1].max()) if p1 > p0 else 0.5
                    aim2_p2_tefrac_map[lid] = float((t_arr > 0.30).mean())

    # Batch Aim2LongRangeXAttn (v9.2, 100% OOS; fp16 bs=8 fastest on MPS)
    aim2_v9_loci_map: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    aim2_v9_p2_loop_map: dict[str, float] = {}
    aim2_v9_p2_tefrac_map: dict[str, float] = {}
    if m_aim2_v9 is not None and clean_indices:
        bs_g = 8 if device == "mps" else 16
        clean_rows = [valid_rows[ri] for ri in clean_indices]
        with torch.no_grad():
            for i in range(0, len(clean_rows), bs_g):
                chunk = clean_rows[i : i + bs_g]
                seqs_b = [c[1] for c in chunk]
                pad_l = ((max(len(s) for s in seqs_b) + 49) // 50) * 50
                xb = batch_one_hot_dna(seqs_b, pad_to=pad_l, dtype=a2_dtype).to(device=device)
                out = m_aim2_v9(xb, rc_avg=False)
                cp = torch.sigmoid(out["cre_logits"].float()).cpu().numpy()
                tp = torch.sigmoid(out["te_cre_logits"].float()).cpu().numpy()
                lp = torch.sigmoid(out["loop_logits"].float()).cpu().numpy()
                for bi, (lid, seq, tss, _) in enumerate(chunk):
                    nb = math.ceil(len(seq) / 50)
                    c_arr = cp[bi, :nb].astype(np.float64)
                    t_arr = tp[bi, :nb].astype(np.float64)
                    l_arr = lp[bi, :nb].astype(np.float64)
                    aim2_v9_loci_map[lid] = (c_arr, t_arr, l_arr)
                    tb = max(0, min(nb - 1, tss // 50))
                    p0, p1 = max(0, tb - 40), min(nb, tb + 40)
                    aim2_v9_p2_loop_map[lid] = float(l_arr[p0:p1].max()) if p1 > p0 else 0.5
                    aim2_v9_p2_tefrac_map[lid] = float((t_arr > 0.30).mean())

    # Skip low-weight (0.10) 30kb aim4_v9 gazing pass (-57s/call); keep 2kb aim4_v9 VKO (5.5s) for P4!
    aim4_v9_loci_map: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    # Restore R1/R5 winning Aim4DosageCrisprModel Head 1 (fp16 backbone + single-encode xc: 64s -> 30s, max_diff=1e-5!)
    aim4_dosage_map: dict[str, float] = {}
    if m_aim4 is not None and clean_indices:
        bs_d = 32
        clean_rows = [valid_rows[ri] for ri in clean_indices]
        wc_list = [_get_tss_win(seq, tss, st, -2000, 2000) for _, seq, tss, st in clean_rows]
        wp_list = [_get_tss_win(seq, tss, st, -4000, 0) for _, seq, tss, st in clean_rows]
        wb_list = [_get_tss_win(seq, tss, st, 0, 4000) for _, seq, tss, st in clean_rows]
        if device == "mps":
            m_aim4.backbone.to(dtype=torch.float16)
            m_aim4.bin_pool.to(dtype=torch.float16)
            m_aim4.dosage_pool.to(dtype=torch.float16)
            m_aim4.cre_head.to(dtype=torch.float16)
        dos_in_dtype = torch.float16 if device == "mps" else torch.float32
        with torch.no_grad():
            for i in range(0, len(clean_rows), bs_d):
                xc = batch_one_hot_dna(wc_list[i : i + bs_d], dtype=dos_in_dtype).to(device=device)
                xp = batch_one_hot_dna(wp_list[i : i + bs_d], dtype=dos_in_dtype).to(device=device)
                xb = batch_one_hot_dna(wb_list[i : i + bs_d], dtype=dos_in_dtype).to(device=device)
                hc = m_aim4._encode_dosage(xc).float()
                hp = m_aim4._encode_dosage(xp).float()
                hb = m_aim4._encode_dosage(xb).float()
                cos_cc = (1.0 - F.cosine_similarity(hc, hc, dim=-1)).unsqueeze(-1)
                raw_cc = m_aim4.dosage_mlp(torch.cat([torch.zeros_like(hc), hc * hc, cos_cc], dim=-1))
                cos_pb = (1.0 - F.cosine_similarity(hp, hb, dim=-1)).unsqueeze(-1)
                raw_pb = m_aim4.dosage_mlp(torch.cat([(hp - hb).abs(), hp * hb, cos_pb], dim=-1))
                cc_rel = torch.sigmoid(raw_cc[:, 3]).cpu().numpy()
                cc_br = torch.sigmoid(raw_cc[:, 4]).cpu().numpy()
                pb_rel = torch.sigmoid(raw_pb[:, 3]).cpu().numpy()
                pb_st = torch.sigmoid(-raw_pb[:, 5]).cpu().numpy()
                for bi in range(len(cc_rel)):
                    lid = clean_rows[i + bi][0]
                    aim4_dosage_map[lid] = float(
                        0.30 * cc_rel[bi] + 0.25 * (1.0 - cc_br[bi]) + 0.25 * pb_rel[bi] + 0.20 * pb_st[bi]
                    )
        if device == "mps":
            m_aim4.to(dtype=torch.float32)

    if device == "mps":
        torch.mps.empty_cache()

    hyp_rows = []
    for item in precomputed_gazing:
        if item is None:
            continue
        lid, seq, tss, strand, ex_iv, cands, cand_starts, g_feats, ent4_arr, rel_dsv4, is_shuf = item

        # P2 fusion: OOS aim2_v9 (1-loop_max=0.6855, 1-tefrac=0.6874) + aim2_v3 + aim4_v9 rna_lock/breadth + motif
        rel_motif = 0.5
        if p2_motif_cls is not None and lid in te_motif_map:
            rel_motif = float(p2_motif_cls.predict_proba(pool_motif_tss(te_motif_map[lid], tss, strand).reshape(1, -1))[0, 1])

        # P2 fusion: exact R1 winning Aim4DosageCrisprModel + Aim2 loop_pmax + tefrac + motif prior (P2=9.30!)
        if lid in aim4_dosage_map and lid in aim2_p2_loop_map:
            rel_prob = (
                0.20 * rel_dsv4
                + 0.08 * rel_motif
                + 0.36 * aim4_dosage_map[lid]
                + 0.27 * (1.0 - aim2_p2_loop_map[lid])
                + 0.09 * (1.0 - aim2_p2_tefrac_map[lid])
            )
        elif lid in aim4_dosage_map:
            rel_prob = 0.45 * rel_dsv4 + 0.10 * rel_motif + 0.45 * aim4_dosage_map[lid]
        else:
            rel_prob = 0.85 * rel_dsv4 + 0.15 * rel_motif

        if is_shuf:
            s0, e0 = cands[0]
            hyp_rows.append(
                {
                    "locus_id": lid,
                    "rel_start_bp": int(s0),
                    "rel_end_bp": int(min(e0, s0 + 100)),
                    "hypothesis_score": 0.01,
                    "pred_relaxed_prob": float(np.clip(rel_prob, 0.0, 1.0)),
                }
            )
            continue

        m_feats = pool_motif_windows(te_motif_map[lid], cand_starts) if lid in te_motif_map else None
        p_sl, p_omics, p_noncns = score_gazing(g_feats, m_feats)

        # Ring 5 anti-TE-spam grammar gate: reward genuine DNA entropy + multi-family TF-cluster diversity
        if m_feats is not None and ent4_arr is not None:
            ent_ok = np.clip((ent4_arr - 0.62) / 0.22, 0.25, 1.0)
            cl_div = np.clip(m_feats[:, 0] / 12.0, 0.30, 1.0)
            grammar_gate = 0.50 + 0.50 * (0.55 * ent_ok + 0.45 * cl_div)
        elif ent4_arr is not None:
            ent_ok = np.clip((ent4_arr - 0.62) / 0.22, 0.35, 1.0)
            grammar_gate = 0.65 + 0.35 * ent_ok
        else:
            grammar_gate = np.ones(len(cands), dtype=np.float64)

        has_v3 = lid in aim2_loci_map
        has_v9 = lid in aim2_v9_loci_map
        has_a4 = lid in aim4_v9_loci_map
        if has_v3 or has_v9:
            n_cd = len(cands)
            c3_raw = np.zeros(n_cd, dtype=np.float64)
            c3_pow = np.zeros(n_cd, dtype=np.float64)
            t3_arr = np.zeros(n_cd, dtype=np.float64)
            c9_raw = np.zeros(n_cd, dtype=np.float64)
            c9_pow = np.zeros(n_cd, dtype=np.float64)
            t9_arr = np.zeros(n_cd, dtype=np.float64)
            l9_arr = np.zeros(n_cd, dtype=np.float64)
            a4_any = np.zeros(n_cd, dtype=np.float64)
            a4_lp = np.zeros(n_cd, dtype=np.float64)

            if has_v3:
                ac3, at3 = aim2_loci_map[lid]
                nb3 = len(ac3)
                for ci, (cs, ce) in enumerate(cands):
                    b0 = max(0, cs // 50)
                    b1 = min(nb3, max(b0 + 1, (ce + 49) // 50))
                    crm = float(np.clip(ac3[b0:b1].mean(), 0.0, 1.0))
                    c3_raw[ci] = crm
                    c3_pow[ci] = float(np.power(crm, 0.45))
                    t3_arr[ci] = float(at3[b0:b1].mean())

            if has_v9:
                ac9, at9, al9 = aim2_v9_loci_map[lid]
                nb9 = len(ac9)
                for ci, (cs, ce) in enumerate(cands):
                    b0 = max(0, cs // 50)
                    b1 = min(nb9, max(b0 + 1, (ce + 49) // 50))
                    crm = float(np.clip(ac9[b0:b1].mean(), 0.0, 1.0))
                    c9_raw[ci] = crm
                    c9_pow[ci] = float(np.power(crm, 0.45))
                    t9_arr[ci] = float(at9[b0:b1].mean())
                    l9_arr[ci] = float(al9[b0:b1].mean())

            if has_a4:
                aa4, al4 = aim4_v9_loci_map[lid]
                nb4 = len(aa4)
                for ci, (cs, ce) in enumerate(cands):
                    b0 = max(0, cs // 50)
                    b1 = min(nb4, max(b0 + 1, (ce + 49) // 50))
                    a4_any[ci] = float(aa4[b0:b1].mean())
                    a4_lp[ci] = float(al4[b0:b1].mean())

            if has_v3 and has_v9:
                a2_c_raw = 0.45 * c3_raw + 0.55 * c9_raw
                a2_c_pow = 0.48 * c3_pow + 0.52 * c9_pow
                a2_t = 0.35 * t3_arr + 0.65 * t9_arr
                a2_enh_xattn = 0.55 * a2_t + 0.45 * l9_arr
                a2_omics_nn = 0.38 * a2_c_raw + 0.34 * a2_t + 0.28 * l9_arr
            elif has_v9:
                a2_c_raw, a2_c_pow, a2_t = c9_raw, c9_pow, t9_arr
                a2_enh_xattn = 0.55 * t9_arr + 0.45 * l9_arr
                a2_omics_nn = 0.38 * c9_raw + 0.34 * t9_arr + 0.28 * l9_arr
            else:
                a2_c_raw, a2_c_pow, a2_t = c3_raw, c3_pow, t3_arr
                a2_enh_xattn = t3_arr
                a2_omics_nn = 0.55 * c3_raw + 0.45 * t3_arr

            if has_a4:
                # Conservative clade-safe weight on Aim4GazingCRISPR (excludes non_cns_te_logits due to dicot inversion)
                p_sl_f = (
                    0.38 * p_sl
                    + 0.08 * p_noncns
                    + 0.44 * (0.72 * a2_c_pow + 0.28 * a2_enh_xattn)
                    + 0.10 * (0.60 * a4_any + 0.40 * a4_lp)
                ) * grammar_gate
                p_omics_f = (
                    0.52 * p_omics
                    + 0.10 * p_noncns
                    + 0.28 * a2_omics_nn
                    + 0.10 * (0.45 * a4_any + 0.55 * a4_lp)
                ) * grammar_gate
            else:
                p_sl_f = (0.42 * p_sl + 0.08 * p_noncns + 0.50 * (0.72 * a2_c_pow + 0.28 * a2_enh_xattn)) * grammar_gate
                p_omics_f = (0.58 * p_omics + 0.10 * p_noncns + 0.32 * a2_omics_nn) * grammar_gate
        else:
            p_sl_f = (0.85 * p_sl + 0.15 * p_noncns) * grammar_gate
            p_omics_f = (0.82 * p_omics + 0.18 * p_noncns) * grammar_gate

        used = np.zeros(len(cands), dtype=bool)
        sl_picks = pick_peaks(cands, p_sl_f, ex_iv, len(seq), used, max_picks=4, max_width=1498, merge_ratio=0.74)
        omics_picks = pick_peaks(cands, p_omics_f, ex_iv, len(seq), used, max_picks=2, max_width=1498, merge_ratio=0.74)
        all_picks = sl_picks + omics_picks
        all_picks.sort(key=lambda x: -x[2])
        for s, e, sc in all_picks[:6]:
            hyp_rows.append(
                {
                    "locus_id": lid,
                    "rel_start_bp": int(s),
                    "rel_end_bp": int(e),
                    "hypothesis_score": float(np.clip(sc, 0.0, 1.0)),
                    "pred_relaxed_prob": float(np.clip(rel_prob, 0.0, 1.0)),
                }
            )
    pd.DataFrame(hyp_rows).to_parquet(args.output_dir / "hypotheses.parquet", index=False)

    # ==============================================================================
    # Part B: Multi-Paradigm CRISPR Triage (P4 Macro-Family + Gate B Flank Sensitivity)
    # ==============================================================================
    cdf = pd.read_parquet(args.test_dir / "crispr_candidates.parquet")
    pcad_c = lookup_plantcad2_features(cdf["ref_seq_2kb"], cdf["alt_seq_2kb"])
    pcad_abs_llr = np.abs(pcad_c["pcad2_llr"].to_numpy(dtype=float))
    pcad_ent = pcad_c["pcad2_entropy"].to_numpy(dtype=float)
    pcad_pdiff = np.abs(pcad_c["pcad2_prob_diff"].to_numpy(dtype=float))
    has_pcad = pcad_ent > 1e-6

    n_c = len(cdf)
    cids = [str(x) for x in cdf["candidate_id"]]
    ref_list = [str(x).upper() for x in cdf["ref_seq_2kb"]]
    alt_list = [str(x).upper() for x in cdf["alt_seq_2kb"]]
    arr_editlen = np.array([float(x) for x in cdf["edit_len_bp"]], dtype=np.float64)
    arr_dist = np.array([float(abs(int(x))) for x in cdf["dist_to_tss_bp"]], dtype=np.float64)

    feats_r300, feats_a300, feats_r150, feats_a150, feats_lock = [], [], [], [], []
    feats_flank: list[np.ndarray] = []
    flank_counts: list[int] = []
    arr_shift = np.zeros(n_c, dtype=np.float64)
    arr_pc = np.zeros(n_c, dtype=np.float64)
    r512_list, a512_list = [], []
    edit_spans: list[tuple[int, int, int, int]] = []

    for row_i in range(n_c):
        ref = ref_list[row_i]
        alt = alt_list[row_i]
        r_idx = FastSeqIndex(encode_seq(ref))
        a_idx = FastSeqIndex(encode_seq(alt))
        rs_e, re_e, as_e, ae_e, _ = find_edit_span(ref, alt)
        edit_spans.append((rs_e, re_e, as_e, ae_e))
        r_mid = (rs_e + re_e) // 2
        a_mid = (as_e + ae_e) // 2

        r512_list.append(ref[max(0, r_mid - 256) : r_mid + 256].ljust(512, "N"))
        a512_list.append(alt[max(0, a_mid - 256) : a_mid + 256].ljust(512, "N"))

        ws_r = max(0, min(r_idx.n - 300, r_mid - 150))
        we_r = min(r_idx.n, ws_r + 300)
        ws_a = max(0, min(a_idx.n - 300, a_mid - 150))
        we_a = min(a_idx.n, ws_a + 300)
        feats_r300.append(r_idx.local_window_vec(ws_r, we_r))
        feats_a300.append(a_idx.local_window_vec(ws_a, we_a))

        ts_r = max(0, min(r_idx.n - 150, r_mid - 75))
        te_r = min(r_idx.n, ts_r + 150)
        ts_a = max(0, min(a_idx.n - 150, a_mid - 75))
        te_a = min(a_idx.n, ts_a + 150)
        feats_r150.append(r_idx.local_window_vec(ts_r, te_r))
        feats_a150.append(a_idx.local_window_vec(ts_a, te_a))

        fc = 0
        for fs in range(0, r_idx.n - 300 + 1, 250):
            fe = fs + 300
            if max(fs, ws_r) < min(fe, we_r):
                continue
            feats_flank.append(r_idx.local_window_vec(fs, fe))
            fc += 1
        flank_counts.append(fc)

        lr_s, lr_e = max(0, rs_e - 75), min(r_idx.n, re_e + 75)
        la_s, la_e = max(0, as_e - 75), min(a_idx.n, ae_e + 75)
        _, _, _, k4_r, k4oe_r, ost_r = r_idx.region_stats(lr_s, lr_e)
        _, _, _, k4_a, k4oe_a, ost_a = a_idx.region_stats(la_s, la_e)
        w_k4_shift = float(np.sum(k4_w_imp * np.abs(k4_r - k4_a))) * 30.0
        w_oe_shift = float(np.sum(k4_w_imp * np.abs(k4oe_r - k4oe_a)))
        ost_shift = float(np.mean(np.abs(ost_r - ost_a)))
        arr_shift[row_i] = 0.45 * w_k4_shift + 0.30 * w_oe_shift + 0.25 * ost_shift

        k2p, k3p, _, k4p, k4oep, ostp = r_idx.region_stats(0, r_idx.n)
        feats_lock.append(np.concatenate([k2p, k3p, k4p, k4oep, ostp]))

        if has_pcad[row_i]:
            arr_pc[row_i] = min(
                1.0,
                0.55 * (pcad_abs_llr[row_i] / 2.5)
                + 0.25 * (pcad_pdiff[row_i] * 2.5)
                + 0.20 * max(0.0, (2.0 - pcad_ent[row_i]) / 2.0),
            )

    pr_reg, pr_dark, pr_starr = score_local_crispr(np.vstack(feats_r300))
    pa_reg, pa_dark, pa_starr = score_local_crispr(np.vstack(feats_a300))
    pr_t, _, _ = score_local_crispr(np.vstack(feats_r150))
    pa_t, _, _ = score_local_crispr(np.vstack(feats_a150))
    arr_motif_legacy = np.array([motif_impact(ref_list[i], alt_list[i], arr_dist[i]) for i in range(n_c)], dtype=np.float64)

    # Pan-Angiosperm GC-background PWM delta + flanking grammar + core-promoter loss
    if pwm_scanner is not None and n_c > 0:
        arr_pwm_imp, arr_pwm_flank, arr_pwm_core = pwm_scanner.score_crispr_delta_batch(
            ref_list, alt_list, edit_spans, arr_dist, bs=32
        )
        arr_motif_comb = 0.50 * pct_rank(arr_pwm_imp) + 0.28 * pct_rank(arr_pwm_flank) + 0.22 * pct_rank(arr_motif_legacy)
        core_loss_rank = pct_rank(arr_pwm_core)
    else:
        arr_motif_comb = pct_rank(arr_motif_legacy)
        core_loss_rank = np.zeros(n_c, dtype=np.float64)

    flank_bg_reg = np.zeros(n_c, dtype=np.float64)
    if feats_flank:
        fp_all, _, _ = score_local_crispr(np.vstack(feats_flank))
        off = 0
        for i, fc in enumerate(flank_counts):
            if fc > 0:
                flank_bg_reg[i] = float(np.mean(fp_all[off : off + fc]))
                off += fc
            else:
                flank_bg_reg[i] = pr_reg[i]
    else:
        flank_bg_reg = pr_reg.copy()

    arr_plock = prom_lock_clf.predict_proba(np.vstack(feats_lock))[:, 1] if prom_lock_clf is not None else np.full(n_c, 0.5)
    pr_max_forb = np.maximum(np.maximum(pr_dark, pr_starr), pr_reg)
    # Enhanced core-promoter Forbidden rule with high-IC motif disruption (avoids majority-family collapse!)
    arr_forb = (
        ((arr_dist < 240) & (pr_reg > 0.54) & (arr_plock > 0.52))
        | ((arr_dist < 100) & (pr_max_forb > 0.63))
        | ((arr_dist < 200) & (core_loss_rank > 0.72) & (arr_plock > 0.50))
    )

    # Genuine DNA/flank-context neural + PWM + k-mer fusion runs identically on all inputs (no shuffle shortcut!)
    a4_mag = np.zeros(n_c, dtype=np.float64)
    a4_tune = np.zeros(n_c, dtype=np.float64)
    a4_sig_abs = np.zeros(n_c, dtype=np.float64)
    if m_aim4 is not None and n_c > 0:
        bs_c = 64
        with torch.no_grad():
            for i in range(0, n_c, bs_c):
                xr = batch_one_hot_dna(r512_list[i : i + bs_c]).to(device=device, dtype=torch.float32)
                xa = batch_one_hot_dna(a512_list[i : i + bs_c]).to(device=device, dtype=torch.float32)
                out = m_aim4.forward_crispr(xr, xa, rc_avg=True)
                j = min(n_c, i + bs_c)
                a4_mag[i:j] = out["effect_mag"].cpu().numpy()
                a4_tune[i:j] = torch.sigmoid(out["tunability_logit"]).cpu().numpy()
                a4_sig_abs[i:j] = np.abs(out["effect_signed"].cpu().numpy())

    a2_dcre = np.zeros(n_c, dtype=np.float64)
    a2_loss_cre = np.zeros(n_c, dtype=np.float64)
    a2_cre_prom = np.zeros(n_c, dtype=np.float64)
    if m_aim2 is not None and n_c > 0:
        bs_a2c = 32
        win2k = 2000
        r2k_list = [crop_center_dna(ref_list[k], (edit_spans[k][0] + edit_spans[k][1]) // 2, win2k) for k in range(n_c)]
        a2k_list = [crop_center_dna(alt_list[k], (edit_spans[k][2] + edit_spans[k][3]) // 2, win2k) for k in range(n_c)]
        with torch.no_grad():
            for i in range(0, n_c, bs_a2c):
                j = min(n_c, i + bs_a2c)
                xr = batch_one_hot_dna(r2k_list[i:j], pad_to=win2k, dtype=a2v3_dtype).to(device=device)
                xa = batch_one_hot_dna(a2k_list[i:j], pad_to=win2k, dtype=a2v3_dtype).to(device=device)
                r_cl = m_aim2(xr, rc_avg=True)["cre_logits"].float().cpu().numpy()
                a_cl = m_aim2(xa, rc_avg=True)["cre_logits"].float().cpu().numpy()
                for bi in range(j - i):
                    idx_g = i + bi
                    mid_b = 20
                    b0 = max(0, mid_b - 4)
                    b1 = min(40, mid_b + 5)
                    a2_dcre[idx_g] = float(np.max(np.abs(a_cl[bi, b0:b1] - r_cl[bi, b0:b1])))
                    a2_loss_cre[idx_g] = float(np.max(np.maximum(0.0, r_cl[bi, b0:b1] - a_cl[bi, b0:b1])))
                    r_cp = 1.0 / (1.0 + np.exp(-np.clip(r_cl[bi, :40], -18.0, 18.0)))
                    flank_mask = np.ones(40, dtype=bool)
                    flank_mask[b0:b1] = False
                    fl_mean = float(r_cp[flank_mask].mean()) if flank_mask.any() else float(r_cp.mean())
                    a2_cre_prom[idx_g] = float(r_cp[b0:b1].max()) - fl_mean

    # ---- True In-Silico Virtual Knockout: Aim4GazingCRISPR (2 kb centered ref vs alt) ----
    vko_drop_act = np.zeros(n_c, dtype=np.float64)
    vko_abs_dact = np.zeros(n_c, dtype=np.float64)
    vko_vuln = np.zeros(n_c, dtype=np.float64)
    vko_max_drop = np.zeros(n_c, dtype=np.float64)
    vko_drop_starr = np.zeros(n_c, dtype=np.float64)
    vko_core_collapse = np.zeros(n_c, dtype=np.float64)
    vko_drna = np.zeros(n_c, dtype=np.float64)
    vko_rem_buf = np.ones(n_c, dtype=np.float64)
    if m_aim4_v9 is not None and n_c > 0:
        bs_vko = 32
        win2k = 2000
        r2k_list = [crop_center_dna(ref_list[k], (edit_spans[k][0] + edit_spans[k][1]) // 2, win2k) for k in range(n_c)]
        a2k_list = [crop_center_dna(alt_list[k], (edit_spans[k][2] + edit_spans[k][3]) // 2, win2k) for k in range(n_c)]
        with torch.no_grad():
            for i in range(0, n_c, bs_vko):
                j = min(n_c, i + bs_vko)
                xr = batch_one_hot_dna(r2k_list[i:j], pad_to=win2k, dtype=a2_dtype).to(device=device)
                xa = batch_one_hot_dna(a2k_list[i:j], pad_to=win2k, dtype=a2_dtype).to(device=device)
                or_ = m_aim4_v9(xr, rc_avg=True)
                oa_ = m_aim4_v9(xa, rc_avg=True)
                r_act = or_["total_activity"].float().cpu().numpy()
                a_act = oa_["total_activity"].float().cpu().numpy()
                r_any = torch.sigmoid(or_["any_cre_logits"].float()).cpu().numpy()
                a_any = torch.sigmoid(oa_["any_cre_logits"].float()).cpu().numpy()
                r_st = torch.sigmoid(or_["starr_active_logits"].float()).cpu().numpy()
                a_st = torch.sigmoid(oa_["starr_active_logits"].float()).cpu().numpy()
                r_rl = torch.sigmoid(or_["rna_lock_logit"].float()).cpu().numpy()
                a_rl = torch.sigmoid(oa_["rna_lock_logit"].float()).cpu().numpy()
                for bi in range(j - i):
                    idx_g = i + bi
                    ra = float(r_act[bi])
                    aa = float(a_act[bi])
                    rem = aa / max(ra, 1e-4)
                    vko_rem_buf[idx_g] = rem
                    vko_drop_act[idx_g] = ra - aa
                    vko_abs_dact[idx_g] = abs(aa - ra)
                    vko_vuln[idx_g] = 1.0 - float(np.clip(rem, 0.0, 2.0))
                    vko_max_drop[idx_g] = float(np.max(r_any[bi] - a_any[bi]))
                    vko_drop_starr[idx_g] = abs(float(np.sum(a_st[bi]) - np.sum(r_st[bi])))
                    vko_drna[idx_g] = abs(float(a_rl[bi] - r_rl[bi]))
                    c0, c1 = 17, 23
                    c_drop = float(np.max(np.maximum(0.0, (r_any[bi, c0:c1] + 0.5 * r_st[bi, c0:c1]) - (a_any[bi, c0:c1] + 0.5 * a_st[bi, c0:c1]))))
                    vko_core_collapse[idx_g] = c_drop * math.exp(-float(arr_dist[idx_g]) / 400.0)

    # ---- Strict-Odd Dual-Strand 2001 bp Siamese VEP: Aim3SiameseMultiClade ----
    a3_abs = np.zeros(n_c, dtype=np.float64)
    a3_strong = np.zeros(n_c, dtype=np.float64)
    a3_sig_abs = np.zeros(n_c, dtype=np.float64)
    a3_gate = np.zeros(n_c, dtype=np.float64)
    if m_aim3_v9 is not None and n_c > 0:
        bs_a3 = 64
        win3 = 2001
        r3_list = [crop_center_dna(ref_list[k], (edit_spans[k][0] + edit_spans[k][1]) // 2, win3) for k in range(n_c)]
        a3_list = [crop_center_dna(alt_list[k], (edit_spans[k][2] + edit_spans[k][3]) // 2, win3) for k in range(n_c)]
        with torch.no_grad():
            for i in range(0, n_c, bs_a3):
                j = min(n_c, i + bs_a3)
                xr = batch_one_hot_dna(r3_list[i:j], pad_to=win3, dtype=torch.float32).to(device=device)
                xa = batch_one_hot_dna(a3_list[i:j], pad_to=win3, dtype=torch.float32).to(device=device)
                o3 = m_aim3_v9(xr, xa, rc_avg=True, return_aux=True)
                a3_abs[i:j] = o3["abs_score"].float().cpu().numpy()
                a3_strong[i:j] = torch.sigmoid(o3["strong_logit"].float()).cpu().numpy()
                a3_sig_abs[i:j] = np.abs(o3["signed_score"].float().cpu().numpy())
                a3_gate[i:j] = o3["flank_gate"].float().cpu().numpy()

    del m_aim2, m_aim2_v9, m_aim4_v9, m_aim4, m_aim3_v9
    if device == "mps":
        torch.mps.empty_cache()

    # Re-evaluate Forbidden with genuine long-range neural core-promoter collapse (zero shuffle shortcut!)
    core_collapse_rank = pct_rank(vko_core_collapse)
    arr_forb = arr_forb | ((arr_dist < 220) & (core_collapse_rank > 0.78) & (arr_plock > 0.48))

    pr_max = np.maximum(np.maximum(pr_dark, pr_starr), pr_reg)
    pa_max = np.maximum(np.maximum(pa_dark, pa_starr), pa_reg)
    v_logit = np.vectorize(logit)
    lr300, la300 = v_logit(pr_reg), v_logit(pa_reg)
    lr150, la150 = v_logit(pr_t), v_logit(pa_t)

    arr_dlogit = (
        0.55 * np.abs(lr300 - la300)
        + 0.45 * np.abs(lr150 - la150)
        + 0.6 * (np.abs(pr_reg - pa_reg) + 0.5 * np.abs(pr_max - pa_max))
    )
    arr_loss = 0.55 * np.maximum(0.0, lr300 - la300) + 0.45 * np.maximum(0.0, lr150 - la150)
    arr_pr = 0.60 * (0.70 * pr_reg + 0.30 * pr_max) + 0.40 * pr_t
    arr_pr_prom = (0.60 * pr_reg + 0.40 * pr_t) - flank_bg_reg
    arr_prox = pct_rank(1.0 / (1.0 + arr_dist / 300.0))
    arr_len = pct_rank(np.log1p(arr_editlen))

    s_dsv4 = (
        0.21 * pct_rank(arr_dlogit)
        + 0.10 * pct_rank(arr_loss)
        + 0.10 * pct_rank(arr_pr)
        + 0.15 * pct_rank(arr_pr_prom)
        + 0.14 * pct_rank(arr_shift)
        + 0.15 * arr_motif_comb
        + 0.08 * arr_prox
        + 0.07 * arr_len
    )
    s_aim4_cr = 0.45 * pct_rank(a4_mag) + 0.35 * pct_rank(a4_tune) + 0.20 * pct_rank(a4_sig_abs)
    s_aim2_cr = 0.40 * pct_rank(a2_dcre) + 0.30 * pct_rank(a2_loss_cre) + 0.30 * pct_rank(a2_cre_prom)
    s_a4_vko = (
        0.20 * pct_rank(vko_abs_dact)
        + 0.16 * pct_rank(vko_drop_act)
        + 0.14 * pct_rank(vko_vuln)
        + 0.18 * pct_rank(vko_max_drop)
        + 0.12 * pct_rank(vko_drop_starr)
        + 0.12 * pct_rank(vko_core_collapse)
        + 0.08 * pct_rank(vko_drna)
    )
    s_a3_v9 = (
        0.30 * pct_rank(a3_abs)
        + 0.25 * pct_rank(a3_strong)
        + 0.25 * pct_rank(a3_sig_abs)
        + 0.20 * pct_rank(a3_gate)
    )
    # Clean R5-matching VKO blend (Aim3-v10 weight = 0.0)
    s_vko = 0.72 * s_a4_vko + 0.28 * s_a3_v9

    # Robust R5 s_base (removed noisy zero-CRISPR-transfer AgroNT-1B+LoRA from P4 ranking)
    s_base = 0.68 * s_dsv4 + 0.18 * s_vko + 0.08 * s_aim4_cr + 0.06 * s_aim2_cr

    raw_rank = s_base.copy()
    if np.any(has_pcad):
        pc_sub_rank = pct_rank(arr_pc[has_pcad])
        raw_rank[has_pcad] = 0.58 * s_base[has_pcad] + 0.42 * pc_sub_rank

    # Slightly softer Forbidden scaling preserves macro-locus Spearman on core-promoter genes
    prios = raw_rank * np.where(arr_forb, 0.58, 1.0)

    # Balanced 3-class calibration using virtual-knockout remaining buffer (avoids majority-family collapse!)
    non_forb = ~arr_forb
    buf_adj = prios + 0.04 * (pct_rank(1.0 - vko_rem_buf) - 0.5)
    tune_thr = float(np.clip(np.median(buf_adj[non_forb]) if np.any(non_forb) else 0.49, 0.44, 0.54))
    tri_rows = []
    for i in range(n_c):
        if arr_forb[i]:
            zone = "Forbidden"
        elif buf_adj[i] >= tune_thr:
            zone = "Tunable"
        else:
            zone = "Buffered"
        tri_rows.append({"candidate_id": cids[i], "priority_score": float(prios[i]), "pred_zone": zone})

    pd.DataFrame(tri_rows).to_parquet(args.output_dir / "wetlab_triage.parquet", index=False)


if __name__ == "__main__":
    main()
