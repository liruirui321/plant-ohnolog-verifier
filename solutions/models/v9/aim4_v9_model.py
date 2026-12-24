"""Aim 4 S3-v9 — Long-Range Hypothesis-Gazing & In-Silico Virtual CRISPR Redundancy Model.

Upgrades over v3 Aim4DosageCrisprModel:
  1. Full 30,000 bp (600 x 50-bp tokens) Multi-Scale Conv + 4-Layer Pre-Norm RoPE Transformer.
  2. Explicit per-bin multi-task heads:
     - any_cre_logits
     - dark_cre_logits
     - non_cns_te_logits (non-conserved / TE-exapted CREs)
     - loop_3d_logits (Promoter-Distal Cross-Attention Head)
     - starr_active_logits
  3. Pooled locus-level RNA-lock / dosage-buffering head combining:
     - TSS +- 1.5 kb attention+mean embedding
     - Distal enhancer redundancy pooling (sum/max/mean of predicted CRE & STARR activity)
  4. Native virtual knockout helper (`predict_virtual_knockout`) for Aim 4 P4 scoring
     of ref vs edited 30 kb (or 2 kb window) sequences -> delta_total_activity, remaining_buffer.
  5. GC-invariant GroupNorm/LayerNorm, pure 4-channel DNA input, RC-equivariant eval.

Pure PyTorch, zero custom C++ ops, native Apple Silicon MPS / CUDA / CPU compatible.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from aim2_v9_model import (
    LongRangeDNAEncoder,
    PromoterDistalCrossAttnHead,
    one_hot_dna,
    rc_one_hot,
)


class Aim4GazingCRISPR(nn.Module):
    """30 kb multi-task regulatory & dosage-redundancy Transformer supporting virtual knockouts."""

    def __init__(
        self,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 4,
        ffn_hidden: int = 256,
        bin_bp: int = 50,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.ffn_hidden = ffn_hidden
        self.bin_bp = bin_bp

        self.encoder = LongRangeDNAEncoder(
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            ffn_hidden=ffn_hidden,
            bin_bp=bin_bp,
            dropout=dropout,
        )
        self.head_drop = nn.Dropout(dropout)

        def _bin_head() -> nn.Sequential:
            return nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.GELU(),
                nn.Linear(d_model // 2, 1),
            )

        self.any_cre_head = _bin_head()
        self.dark_cre_head = _bin_head()
        self.non_cns_te_head = _bin_head()
        self.loop_3d_head = PromoterDistalCrossAttnHead(
            dim=d_model, n_heads=n_heads, prom_half_bins=40, dropout=dropout
        )
        self.starr_active_head = _bin_head()

        # Locus-level RNA-lock / dosage-buffer pooling (TSS +- 1.5 kb + distal redundancy)
        self.tss_att = nn.Linear(d_model, 1)
        self.dist_att = nn.Linear(d_model, 1)
        # Summary scalars: [any_sum, any_max, starr_sum, loop_sum, non_cns_sum, dark_sum, any_mean_dist]
        self.locus_mlp = nn.Sequential(
            nn.Linear(d_model * 3 + 7, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 5),  # [rna_lock_logit, locked, partial, relaxed, rna_breadth_raw]
        )

    def _forward_single(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        tok = self.encoder(x)  # (B, T, D)
        td = self.head_drop(tok)

        any_l = self.any_cre_head(td).squeeze(-1)
        dark_l = self.dark_cre_head(td).squeeze(-1)
        nct_l = self.non_cns_te_head(td).squeeze(-1)
        loop_l = self.loop_3d_head(tok)
        starr_l = self.starr_active_head(td).squeeze(-1)

        # Locus-level pooling: TSS +- 1.5 kb (30 bins each side for 50-bp bins)
        b, t, d = tok.shape
        mid = t // 2
        r = min(30, mid)
        ts_s, ts_e = max(0, mid - r), min(t, mid + r)
        if ts_e <= ts_s:
            ts_s, ts_e = 0, t
        tss_tok = tok[:, ts_s:ts_e, :]
        tss_w = torch.softmax(self.tss_att(tss_tok), dim=1)
        tss_att_p = (tss_tok * tss_w).sum(dim=1)
        tss_mean_p = tss_tok.mean(dim=1)

        dist_w = torch.softmax(self.dist_att(tok), dim=1)
        dist_att_p = (tok * dist_w).sum(dim=1)

        # Differentiable distal enhancer redundancy statistics
        any_p = torch.sigmoid(any_l.float())
        dark_p = torch.sigmoid(dark_l.float())
        nct_p = torch.sigmoid(nct_l.float())
        loop_p = torch.sigmoid(loop_l.float())
        starr_p = torch.sigmoid(starr_l.float())

        red_stats = torch.stack([
            any_p.sum(dim=-1) / 30.0,
            any_p.amax(dim=-1),
            starr_p.sum(dim=-1) / 15.0,
            loop_p.sum(dim=-1) / 15.0,
            nct_p.sum(dim=-1) / 15.0,
            dark_p.sum(dim=-1) / 25.0,
            any_p.mean(dim=-1),
        ], dim=-1).to(dtype=tok.dtype)

        loc_in = torch.cat([tss_att_p, tss_mean_p, dist_att_p, red_stats], dim=-1)
        loc_out = self.locus_mlp(loc_in)

        return {
            "any_cre_logits": any_l,
            "dark_cre_logits": dark_l,
            "non_cns_te_logits": nct_l,
            "loop_3d_logits": loop_l,
            "starr_active_logits": starr_l,
            "rna_lock_logit": loc_out[:, 0],
            "dosage_logits": loc_out[:, 1:4],
            "rna_breadth_pred": torch.sigmoid(loc_out[:, 4].float()),
            "total_activity": any_p.sum(dim=-1) + 0.5 * starr_p.sum(dim=-1),
        }

    def forward(self, x: torch.Tensor, rc_avg: bool = False) -> Dict[str, torch.Tensor]:
        out = self._forward_single(x)
        if not rc_avg:
            return out
        out_rc = self._forward_single(rc_one_hot(x))
        merged: Dict[str, torch.Tensor] = {}
        for k in ("any_cre_logits", "dark_cre_logits", "non_cns_te_logits", "loop_3d_logits", "starr_active_logits"):
            merged[k] = 0.5 * (out[k] + torch.flip(out_rc[k], dims=(-1,)))
        for k in ("rna_lock_logit", "dosage_logits", "rna_breadth_pred", "total_activity"):
            merged[k] = 0.5 * (out[k] + out_rc[k])
        return merged

    @torch.no_grad()
    def predict_locus(
        self,
        seq: str,
        device: Union[str, torch.device] = "cpu",
        rc_avg: bool = True,
    ) -> Dict[str, Union[np.ndarray, float]]:
        self.eval()
        x = torch.from_numpy(one_hot_dna(seq)).unsqueeze(0).to(device=device, dtype=torch.float32)
        out = self.forward(x, rc_avg=rc_avg)
        n_bins = math.ceil(len(seq) / self.bin_bp)
        return {
            "any_cre_prob": torch.sigmoid(out["any_cre_logits"][0, :n_bins]).float().cpu().numpy(),
            "dark_cre_prob": torch.sigmoid(out["dark_cre_logits"][0, :n_bins]).float().cpu().numpy(),
            "non_cns_te_prob": torch.sigmoid(out["non_cns_te_logits"][0, :n_bins]).float().cpu().numpy(),
            "loop_3d_prob": torch.sigmoid(out["loop_3d_logits"][0, :n_bins]).float().cpu().numpy(),
            "starr_active_prob": torch.sigmoid(out["starr_active_logits"][0, :n_bins]).float().cpu().numpy(),
            "rna_lock_prob": float(torch.sigmoid(out["rna_lock_logit"][0]).float().cpu().item()),
            "dosage_probs": torch.softmax(out["dosage_logits"][0], dim=-1).float().cpu().numpy(),
            "rna_breadth_pred": float(out["rna_breadth_pred"][0].float().cpu().item()),
            "total_activity": float(out["total_activity"][0].float().cpu().item()),
        }

    @torch.no_grad()
    def predict_virtual_knockout(
        self,
        ref_seq: str,
        alt_seq: str,
        device: Union[str, torch.device] = "cpu",
        rc_avg: bool = True,
    ) -> Dict[str, float]:
        """Score in-silico regulatory knockout/edit between ref and alt 30 kb (or 2 kb) sequences."""
        r = self.predict_locus(ref_seq, device=device, rc_avg=rc_avg)
        a = self.predict_locus(alt_seq, device=device, rc_avg=rc_avg)
        ref_act = float(r["total_activity"])
        alt_act = float(a["total_activity"])
        ref_starr = float(np.sum(r["starr_active_prob"]))
        alt_starr = float(np.sum(a["starr_active_prob"]))
        return {
            "ref_total_activity": ref_act,
            "alt_total_activity": alt_act,
            "delta_total_activity": alt_act - ref_act,
            "remaining_buffer": alt_act / max(ref_act, 1e-4),
            "ref_starr_sum": ref_starr,
            "alt_starr_sum": alt_starr,
            "delta_starr_sum": alt_starr - ref_starr,
            "delta_rna_lock_prob": float(a["rna_lock_prob"] - r["rna_lock_prob"]),
            "max_bin_activity_drop": float(np.max(r["any_cre_prob"] - a["any_cre_prob"])),
        }


def save_checkpoint(model: Aim4GazingCRISPR, path: str, metadata: Optional[dict] = None) -> None:
    fp16_state = {k: v.half().cpu() if v.is_floating_point() else v.cpu() for k, v in model.state_dict().items()}
    ckpt = {
        "model_class": "Aim4GazingCRISPR",
        "config": {
            "d_model": model.d_model,
            "n_heads": model.n_heads,
            "n_layers": model.n_layers,
            "ffn_hidden": model.ffn_hidden,
            "bin_bp": model.bin_bp,
        },
        "state_dict": fp16_state,
        "metadata": metadata or {},
    }
    torch.save(ckpt, path)


def load_model(path: str, device: Union[str, torch.device] = "cpu", dtype: torch.dtype = torch.float32) -> Aim4GazingCRISPR:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    model = Aim4GazingCRISPR(
        d_model=cfg["d_model"],
        n_heads=cfg["n_heads"],
        n_layers=cfg["n_layers"],
        ffn_hidden=cfg["ffn_hidden"],
        bin_bp=cfg.get("bin_bp", 50),
        dropout=0.0,
    )
    state = {k: (v.to(dtype) if v.is_floating_point() else v) for k, v in ckpt["state_dict"].items()}
    model.load_state_dict(state, strict=True)
    model.to(device=device)
    model.eval()
    return model
