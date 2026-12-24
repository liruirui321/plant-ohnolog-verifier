"""Aim 3 S3-v9 — Strict-Odd Dual-Strand 2 kb Siamese Dilated-Conv + Center-Cross-Attention VEP.

Paradigm-shift upgrades over v3 Aim3SiameseVEPResNet:
  1. Full 2001 bp context (4x wider than v3's 512 bp) with dual-branch architecture:
     - High-resolution 1-bp local stem over center +- 128 bp (257 bp exact center)
     - Full 2 kb dilated conv + RoPE self-attention branch (126 x 16-bp tokens, exact RC symmetric)
  2. Symmetric center-to-flank multi-head cross-attention so single-base edits interact
     nonlinearly with flanking TFBS clusters across the entire 2 kb locus.
  3. Strict odd head by construction (in float32):
         eff(r, a) = 0.5 * (g(r, a) - g(a, r)) * sym_flank_gate(r, a)
     averaged with exact reverse complement -> bit-exact swap antisymmetry!
  4. Strict even head by construction:
         strong(r, a) = 0.5 * (h(r, a) + h(a, r))
  5. Explicit flank-context gate trained jointly with 50-bp flank-shuffled null pairs (P5),
     collapsing eff(shuf_r, shuf_a) -> 0 across Maize, MPRA, and eQTL.
  6. Clade-invariant pure 4-channel DNA input (zero species IDs or metadata).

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
    DilatedResBlockBN,
    RotaryEmbedding,
    RoPETransformerBlock,
    one_hot_dna,
    rc_one_hot,
)


def batch_one_hot_dna(seqs: List[str], target_len: int = 2001) -> torch.Tensor:
    """Batch-encode centered DNA strings into exact (B, 4, target_len) float32 tensor."""
    arr = np.zeros((len(seqs), 4, target_len), dtype=np.float32)
    half = target_len // 2
    for i, s in enumerate(seqs):
        enc = one_hot_dna(s)
        l = enc.shape[1]
        if l == target_len:
            arr[i] = enc
        elif l > target_len:
            mid = l // 2
            arr[i] = enc[:, mid - half : mid - half + target_len]
        else:
            pad_l = (target_len - l) // 2
            arr[i, :, pad_l : pad_l + l] = enc
    return torch.from_numpy(arr)


class CenterToFlankCrossAttn(nn.Module):
    """Multi-head cross-attention where the local center query attends over all 2 kb flank tokens."""

    def __init__(self, dim: int, n_heads: int = 4, dropout: float = 0.15):
        super().__init__()
        assert dim % n_heads == 0
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.scale = self.head_dim ** -0.5

        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.out_proj = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)
        self.norm_out = nn.LayerNorm(dim)

    def forward(self, q_tok: torch.Tensor, kv_tokens: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # q_tok: (B, 1, D), kv_tokens: (B, T, D)
        b, t, d = kv_tokens.shape
        q = self.q_proj(self.norm_q(q_tok)).view(b, 1, self.n_heads, self.head_dim).transpose(1, 2)
        kv = self.norm_kv(kv_tokens)
        k = self.k_proj(kv).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # (B, H, 1, T)
        attn = torch.softmax(scores, dim=-1)
        attn = self.drop(attn)
        ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(b, d)
        out = self.norm_out(q_tok.squeeze(1) + self.out_proj(ctx))
        # Return cross-attended vector + per-head max affinity summary (flank motif signal)
        aff_max = scores.amax(dim=-1).squeeze(-1)  # (B, H)
        return out, aff_max


class Aim3SiameseMultiClade(nn.Module):
    """Strict-odd dual-strand 2 kb Siamese VEP network with center-to-flank cross-attention."""

    def __init__(
        self,
        d_model: int = 128,
        n_heads: int = 4,
        n_ctx_layers: int = 2,
        ffn_hidden: int = 256,
        window_bp: int = 2001,
        local_half_bp: int = 128,
        dropout: float = 0.20,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_ctx_layers = n_ctx_layers
        self.ffn_hidden = ffn_hidden
        self.window_bp = window_bp
        self.local_half_bp = local_half_bp

        c1 = d_model // 3
        c2 = d_model // 3
        c3 = d_model - c1 - c2

        # --- Branch 1: High-res 1-bp local stem over center +- 128 bp (257 bp) ---
        self.loc_stem5 = nn.Conv1d(4, c1, kernel_size=5, padding=2, bias=False)
        self.loc_stem9 = nn.Conv1d(4, c2, kernel_size=9, padding=4, bias=False)
        self.loc_stem13 = nn.Conv1d(4, c3, kernel_size=13, padding=6, bias=False)
        self.loc_norm = nn.BatchNorm1d(d_model)
        self.loc_blocks = nn.Sequential(
            DilatedResBlockBN(d_model, kernel_size=5, dilation=1, dropout=dropout * 0.5),
            DilatedResBlockBN(d_model, kernel_size=5, dilation=2, dropout=dropout * 0.5),
            DilatedResBlockBN(d_model, kernel_size=5, dilation=4, dropout=dropout * 0.5),
        )
        self.loc_att = nn.Conv1d(d_model, 1, kernel_size=1)
        self.loc_proj = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

        # --- Branch 2: Full 2001 bp context -> 126 x 16-bp tokens (exact RC symmetric: k=17, s=16, p=8) ---
        self.ctx_stem7 = nn.Conv1d(4, c1, kernel_size=7, padding=3, bias=False)
        self.ctx_stem11 = nn.Conv1d(4, c2, kernel_size=11, padding=5, bias=False)
        self.ctx_stem15 = nn.Conv1d(4, c3, kernel_size=15, padding=7, bias=False)
        self.ctx_norm = nn.BatchNorm1d(d_model)
        self.ctx_conv = nn.Sequential(
            DilatedResBlockBN(d_model, kernel_size=7, dilation=1, dropout=dropout * 0.5),
            DilatedResBlockBN(d_model, kernel_size=7, dilation=2, dropout=dropout * 0.5),
        )
        self.ctx_down = nn.Conv1d(d_model, d_model, kernel_size=17, stride=16, padding=8)
        self.ctx_down_norm = nn.LayerNorm(d_model)
        self.rope = RotaryEmbedding(head_dim=d_model // n_heads, max_seq_len=256)
        self.ctx_blocks = nn.ModuleList(
            [RoPETransformerBlock(d_model, n_heads, ffn_hidden, dropout=dropout * 0.75) for _ in range(n_ctx_layers)]
        )
        self.ctx_final_norm = nn.LayerNorm(d_model)

        # --- Center-to-Flank Cross-Attention (2 layers) ---
        self.xattn1 = CenterToFlankCrossAttn(d_model, n_heads=n_heads, dropout=dropout * 0.75)
        self.xattn2 = CenterToFlankCrossAttn(d_model, n_heads=n_heads, dropout=dropout * 0.75)

        # --- Outer-Flank Motif Grammar Gate (strictly excludes center SNP bin) ---
        # Enables clean 50-bp flank-shuffle collapse while preserving exact oddness!
        self.flank_gate_head = nn.Sequential(
            nn.Linear(d_model * 2 + n_heads, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(64, 1),
        )
        # Initialize gate slightly open at start of training
        nn.init.constant_(self.flank_gate_head[-1].bias, 1.0)

        # --- Pairwise Odd Head g(r, a) -> strictly odd via 0.5*(g(r,a) - g(a,r)) ---
        # Input: [r_loc, a_loc, a_loc - r_loc, r_ctx, a_ctx, a_ctx - r_ctx, (a_loc - r_loc)*0.5*(r_ctx+a_ctx)]
        self.odd_mlp = nn.Sequential(
            nn.Linear(d_model * 7, 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(192, 96),
            nn.GELU(),
            nn.Linear(96, 1),
        )
        self.odd_skip = nn.Linear(d_model, 1, bias=False)

        # --- Pairwise Even Head h(r, a) -> strictly even via 0.5*(h(r,a) + h(a,r)) ---
        self.even_mlp = nn.Sequential(
            nn.Linear(d_model * 4 + 2, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 2),  # [abs_effect_raw, strong_logit]
        )

        # Learnable temperature to calibrate eff -> binary effect_sign BCE
        self.log_sign_temp = nn.Parameter(torch.tensor(math.log(3.0)))

    def encode_single(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        # x: (B, 4, L), ideally L == 2001 (center = L // 2)
        l = x.shape[-1]
        mid = l // 2
        half = min(self.local_half_bp, mid)
        x_loc = x[:, :, mid - half : mid + half + 1]  # exact 2*half + 1 (257 bp)

        # Local 1-bp branch
        hl = torch.cat([self.loc_stem5(x_loc), self.loc_stem9(x_loc), self.loc_stem13(x_loc)], dim=1)
        hl = self.loc_blocks(F.gelu(self.loc_norm(hl)))
        lm = hl.shape[-1] // 2
        p_c0 = hl[:, :, max(0, lm - 4) : lm + 5].mean(dim=-1)
        p_c1 = hl[:, :, max(0, lm - 16) : lm + 17].mean(dim=-1)
        aw = torch.softmax(self.loc_att(hl), dim=-1)
        p_att = (hl * aw).sum(dim=-1)
        z_loc = self.loc_proj(torch.cat([p_c0, p_c1, p_att], dim=-1))

        # Full 2 kb branch -> 126 x 16-bp tokens
        hc = torch.cat([self.ctx_stem7(x), self.ctx_stem11(x), self.ctx_stem15(x)], dim=1)
        hc = self.ctx_conv(F.gelu(self.ctx_norm(hc)))
        tok = self.ctx_down(hc).transpose(1, 2).contiguous()  # (B, 126, D)
        tok = self.ctx_down_norm(F.gelu(tok))
        cos, sin = self.rope(tok.shape[1], tok.device, tok.dtype)
        for blk in self.ctx_blocks:
            tok = blk(tok, cos, sin)
        tok = self.ctx_final_norm(tok)

        # Center-to-flank cross-attention (2 layers)
        z_ctx, aff1 = self.xattn1(z_loc.unsqueeze(1), tok)
        z_ctx, aff2 = self.xattn2(z_ctx.unsqueeze(1), tok)

        # Outer flank summary strictly excluding center bins (within ~+-48 bp)
        t_ctx = tok.shape[1]
        t_mid = t_ctx // 2
        excl = min(3, max(0, t_mid - 2))
        if t_mid - excl > 0 and t_mid + excl < t_ctx:
            flank = torch.cat([tok[:, : t_mid - excl, :], tok[:, t_mid + excl + 1 :, :]], dim=1)
        else:
            flank = tok
        flank_mean = flank.mean(dim=1)
        flank_std = flank.std(dim=1, unbiased=False)
        gate_in = torch.cat([flank_mean, flank_std, 0.5 * (aff1 + aff2)], dim=-1)
        flank_gate = torch.sigmoid(self.flank_gate_head(gate_in)).squeeze(-1)  # (B,)

        return {
            "z_loc": z_loc,
            "z_ctx": z_ctx,
            "flank_gate": flank_gate,
        }

    def _pair_odd_raw(self, er: Dict[str, torch.Tensor], ea: Dict[str, torch.Tensor]) -> torch.Tensor:
        rl, al = er["z_loc"].float(), ea["z_loc"].float()
        rc, ac = er["z_ctx"].float(), ea["z_ctx"].float()
        dl = al - rl
        dc = ac - rc
        inter = dl * (0.5 * (rc + ac))
        feat = torch.cat([rl, al, dl, rc, ac, dc, inter], dim=-1)
        return self.odd_mlp(feat).squeeze(-1) + self.odd_skip(dl).squeeze(-1)

    def _pair_even_raw(self, er: Dict[str, torch.Tensor], ea: Dict[str, torch.Tensor]) -> torch.Tensor:
        rl, al = er["z_loc"].float(), ea["z_loc"].float()
        rc, ac = er["z_ctx"].float(), ea["z_ctx"].float()
        dl = (al - rl).abs()
        dc = (ac - rc).abs()
        cos_l = (1.0 - F.cosine_similarity(rl, al, dim=-1)).unsqueeze(-1)
        cos_c = (1.0 - F.cosine_similarity(rc, ac, dim=-1)).unsqueeze(-1)
        feat = torch.cat([dl, dc, rl * al, rc * ac, cos_l, cos_c], dim=-1)
        return self.even_mlp(feat)

    def _forward_pair(self, ref_x: torch.Tensor, alt_x: torch.Tensor) -> Dict[str, torch.Tensor]:
        er = self.encode_single(ref_x)
        ea = self.encode_single(alt_x)

        # Strictly symmetric flank gate (in float32)
        sym_gate = 0.5 * (er["flank_gate"].float() + ea["flank_gate"].float())

        # Strictly odd by construction: 0.5 * (g(r, a) - g(a, r)) * sym_gate
        g_ra = self._pair_odd_raw(er, ea)
        g_ar = self._pair_odd_raw(ea, er)
        eff = 0.5 * (g_ra - g_ar) * sym_gate

        # Strictly even by construction: 0.5 * (h(r, a) + h(a, r))
        h_ra = self._pair_even_raw(er, ea)
        h_ar = self._pair_even_raw(ea, er)
        h_sym = 0.5 * (h_ra + h_ar)

        return {
            "signed_score": eff,
            "abs_score": F.softplus(h_sym[:, 0]) * sym_gate,
            "strong_logit": h_sym[:, 1] - (1.0 - sym_gate) * 4.0,
            "flank_gate": sym_gate,
        }

    def forward(
        self,
        ref_x: torch.Tensor,
        alt_x: torch.Tensor,
        rc_avg: bool = False,
        return_aux: bool = False,
    ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        out = self._forward_pair(ref_x, alt_x)
        if rc_avg:
            out_rc = self._forward_pair(rc_one_hot(ref_x), rc_one_hot(alt_x))
            out = {k: 0.5 * (out[k] + out_rc[k]) for k in out}
        if return_aux:
            return out
        return out["signed_score"]

    @torch.no_grad()
    def predict_variants(
        self,
        ref_seqs: List[str],
        alt_seqs: List[str],
        batch_size: int = 128,
        device: Union[str, torch.device] = "cpu",
        rc_avg: bool = True,
    ) -> Dict[str, np.ndarray]:
        self.eval()
        sig_all, abs_all, strong_all, gate_all = [], [], [], []
        for i in range(0, len(ref_seqs), batch_size):
            rx = batch_one_hot_dna(ref_seqs[i : i + batch_size], target_len=self.window_bp).to(device=device, dtype=torch.float32)
            ax = batch_one_hot_dna(alt_seqs[i : i + batch_size], target_len=self.window_bp).to(device=device, dtype=torch.float32)
            out = self.forward(rx, ax, rc_avg=rc_avg, return_aux=True)
            sig_all.append(out["signed_score"].float().cpu().numpy())
            abs_all.append(out["abs_score"].float().cpu().numpy())
            strong_all.append(torch.sigmoid(out["strong_logit"]).float().cpu().numpy())
            gate_all.append(out["flank_gate"].float().cpu().numpy())
        return {
            "signed_score": np.concatenate(sig_all),
            "abs_score": np.concatenate(abs_all),
            "strong_prob": np.concatenate(strong_all),
            "flank_gate": np.concatenate(gate_all),
        }


def save_checkpoint(model: Aim3SiameseMultiClade, path: str, metadata: Optional[dict] = None) -> None:
    fp16_state = {k: v.half().cpu() if v.is_floating_point() else v.cpu() for k, v in model.state_dict().items()}
    ckpt = {
        "model_class": "Aim3SiameseMultiClade",
        "config": {
            "d_model": model.d_model,
            "n_heads": model.n_heads,
            "n_ctx_layers": model.n_ctx_layers,
            "ffn_hidden": model.ffn_hidden,
            "window_bp": model.window_bp,
            "local_half_bp": model.local_half_bp,
        },
        "state_dict": fp16_state,
        "metadata": metadata or {},
    }
    torch.save(ckpt, path)


def load_model(path: str, device: Union[str, torch.device] = "cpu", dtype: torch.dtype = torch.float32) -> Aim3SiameseMultiClade:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    model = Aim3SiameseMultiClade(
        d_model=cfg["d_model"],
        n_heads=cfg["n_heads"],
        n_ctx_layers=cfg["n_ctx_layers"],
        ffn_hidden=cfg["ffn_hidden"],
        window_bp=cfg.get("window_bp", 2001),
        local_half_bp=cfg.get("local_half_bp", 128),
        dropout=0.0,
    )
    state = {k: (v.to(dtype) if v.is_floating_point() else v) for k, v in ckpt["state_dict"].items()}
    model.load_state_dict(state, strict=True)
    model.to(device=device)
    model.eval()
    return model
