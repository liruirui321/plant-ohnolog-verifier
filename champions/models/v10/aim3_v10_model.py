"""Aim 3 S3-v10 — PlantCAD2 + AgroNT-1B Foundation-Distilled 1-bp Strict-Odd RoPE VEP Student.

Pure PyTorch (~10-12M params), zero custom C++ ops, native Apple Silicon MPS / CUDA / CPU.
Key upgrades over S3-v9 Aim3SiameseMultiClade:
  1. Distilled on 150k-200k multi-species single-bp substitutions from PlantCAD2 Masked-LM
     zero-shot evolutionary signals (llr, site_entropy, prob_diff) + dual-teacher LoRA VEP logits.
  2. Higher-capacity 1-bp local stem (center +- 160 bp = 321 bp, BN-stem, 6 dilated residual blocks)
     + full 2001 bp 4-layer RoPE Transformer (d_model=256, n_heads=8, SwiGLU ffn=640)
     + 2-layer Center-to-Flank Cross-Attention.
  3. Dedicated strict-odd evolutionary heads (evo_llr_pred, evo_prob_diff_pred) & strict-even
     evo_entropy_pred, PLUS 3 strict-odd VEP heads:
       - maize_caqtl_logit
       - promoter_vep_logit
       - causal_eqtl_logit
     AND unified signed_score = 0.5*(g(r,a)-g(a,r)) * sym_flank_gate + learnable evo skip * sym_flank_gate.
  4. Exact antisymmetry in float32 + RC-averaged: swap_corr == 1.000000, max_swap_res < 1e-5.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from aim2_v10_model import (
    DilatedResBlockBN,
    RotaryEmbedding,
    RoPETransformerBlock,
    one_hot_dna,
    rc_one_hot,
)


def batch_one_hot_dna(seqs: List[str], target_len: int = 2001) -> torch.Tensor:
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
    def __init__(self, dim: int, n_heads: int = 8, dropout: float = 0.15):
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
        b, t, d = kv_tokens.shape
        q = self.q_proj(self.norm_q(q_tok)).view(b, 1, self.n_heads, self.head_dim).transpose(1, 2)
        kv = self.norm_kv(kv_tokens)
        k = self.k_proj(kv).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = torch.softmax(scores, dim=-1)
        attn = self.drop(attn)
        ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(b, d)
        out = self.norm_out(q_tok.squeeze(1) + self.out_proj(ctx))
        aff_max = scores.amax(dim=-1).squeeze(-1)  # (B, H)
        return out, aff_max


class Aim3FoundationDistillRoPE(nn.Module):
    """Strict-odd 1-bp foundation-distilled RoPE VEP student (~10.5M params)."""

    def __init__(
        self,
        d_model: int = 256,
        n_heads: int = 8,
        n_ctx_layers: int = 4,
        ffn_hidden: int = 640,
        window_bp: int = 2001,
        local_half_bp: int = 160,
        dropout: float = 0.20,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_ctx_layers = n_ctx_layers
        self.ffn_hidden = ffn_hidden
        self.window_bp = window_bp
        self.local_half_bp = local_half_bp

        c1 = d_model // 4
        c2 = d_model // 4
        c3 = d_model // 4
        c4 = d_model - c1 - c2 - c3

        # --- Branch 1: High-res 1-bp local stem over center +- 160 bp (321 bp) ---
        self.loc_stem5 = nn.Conv1d(4, c1, kernel_size=5, padding=2, bias=False)
        self.loc_stem9 = nn.Conv1d(4, c2, kernel_size=9, padding=4, bias=False)
        self.loc_stem13 = nn.Conv1d(4, c3, kernel_size=13, padding=6, bias=False)
        self.loc_stem19 = nn.Conv1d(4, c4, kernel_size=19, padding=9, bias=False)
        self.loc_norm = nn.BatchNorm1d(d_model)
        self.loc_blocks = nn.Sequential(
            DilatedResBlockBN(d_model, kernel_size=5, dilation=1, dropout=dropout * 0.5),
            DilatedResBlockBN(d_model, kernel_size=5, dilation=2, dropout=dropout * 0.5),
            DilatedResBlockBN(d_model, kernel_size=5, dilation=4, dropout=dropout * 0.5),
            DilatedResBlockBN(d_model, kernel_size=5, dilation=8, dropout=dropout * 0.5),
            DilatedResBlockBN(d_model, kernel_size=5, dilation=16, dropout=dropout * 0.5),
        )
        self.loc_att = nn.Conv1d(d_model, 1, kernel_size=1)
        self.loc_proj = nn.Sequential(
            nn.Linear(d_model * 4, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

        # --- Branch 2: Full 2001 bp context -> 126 x 16-bp tokens (exact RC symmetric: k=17, s=16, p=8) ---
        self.ctx_stem7 = nn.Conv1d(4, c1, kernel_size=7, padding=3, bias=False)
        self.ctx_stem11 = nn.Conv1d(4, c2, kernel_size=11, padding=5, bias=False)
        self.ctx_stem15 = nn.Conv1d(4, c3 + c4, kernel_size=15, padding=7, bias=False)
        self.ctx_norm = nn.BatchNorm1d(d_model)
        self.ctx_conv = nn.Sequential(
            DilatedResBlockBN(d_model, kernel_size=7, dilation=1, dropout=dropout * 0.5),
            DilatedResBlockBN(d_model, kernel_size=7, dilation=2, dropout=dropout * 0.5),
            DilatedResBlockBN(d_model, kernel_size=7, dilation=4, dropout=dropout * 0.5),
        )
        self.ctx_down = nn.Conv1d(d_model, d_model, kernel_size=17, stride=16, padding=8)
        self.ctx_down_norm = nn.LayerNorm(d_model)
        self.rope = RotaryEmbedding(head_dim=d_model // n_heads, max_seq_len=256)
        self.ctx_blocks = nn.ModuleList(
            [RoPETransformerBlock(d_model, n_heads, ffn_hidden, dropout=dropout * 0.75) for _ in range(n_ctx_layers)]
        )
        self.ctx_final_norm = nn.LayerNorm(d_model)

        # --- 2-Layer Center-to-Flank Cross-Attention ---
        self.xattn1 = CenterToFlankCrossAttn(d_model, n_heads=n_heads, dropout=dropout * 0.75)
        self.xattn2 = CenterToFlankCrossAttn(d_model, n_heads=n_heads, dropout=dropout * 0.75)

        # --- Outer-Flank Motif Grammar Gate (strictly excludes center SNP bin) ---
        self.flank_gate_head = nn.Sequential(
            nn.Linear(d_model * 2 + n_heads, 96),
            nn.LayerNorm(96),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(96, 1),
        )
        nn.init.constant_(self.flank_gate_head[-1].bias, 1.0)

        # --- Evolutionary Distillation Heads (un-gated so raw LLR stays accurate everywhere!) ---
        # Strict odd: [evo_llr_pred, evo_prob_diff_pred, teacher_soft_vep_pred]
        pair_in = d_model * 7
        self.evo_odd_mlp = nn.Sequential(
            nn.Linear(pair_in, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(384, 192),
            nn.GELU(),
            nn.Linear(192, 3),
        )
        self.evo_odd_skip = nn.Linear(d_model, 3, bias=False)

        # Strict even: [evo_entropy_pred, abs_effect_raw, strong_logit]
        even_in = d_model * 4 + 2
        self.even_mlp = nn.Sequential(
            nn.Linear(even_in, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 3),
        )

        # --- 3 Strict-Odd Multi-Task VEP Heads: [maize_caqtl, promoter_vep, causal_eqtl] ---
        self.vep_odd_mlp = nn.Sequential(
            nn.Linear(pair_in + 3, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(384, 192),
            nn.GELU(),
            nn.Linear(192, 3),
        )
        self.vep_evo_gain = nn.Parameter(torch.tensor([0.35, 0.35, 0.35]))
        self.vep_mix_logits = nn.Parameter(torch.tensor([0.0, 0.0, 0.0]))
        self.log_sign_temp = nn.Parameter(torch.tensor(math.log(2.5)))

    def encode_single(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        l = x.shape[-1]
        mid = l // 2
        half = min(self.local_half_bp, mid)
        x_loc = x[:, :, mid - half : mid + half + 1]

        # Local 1-bp branch
        hl = torch.cat(
            [self.loc_stem5(x_loc), self.loc_stem9(x_loc), self.loc_stem13(x_loc), self.loc_stem19(x_loc)], dim=1
        )
        hl = self.loc_blocks(F.gelu(self.loc_norm(hl)))
        lm = hl.shape[-1] // 2
        p_c_exact = hl[:, :, lm]
        p_c0 = hl[:, :, max(0, lm - 4) : lm + 5].mean(dim=-1)
        p_c1 = hl[:, :, max(0, lm - 16) : lm + 17].mean(dim=-1)
        aw = torch.softmax(self.loc_att(hl), dim=-1)
        p_att = (hl * aw).sum(dim=-1)
        z_loc = self.loc_proj(torch.cat([p_c_exact, p_c0, p_c1, p_att], dim=-1))

        # Full 2001 bp context branch
        hc = torch.cat([self.ctx_stem7(x), self.ctx_stem11(x), self.ctx_stem15(x)], dim=1)
        hc = self.ctx_conv(F.gelu(self.ctx_norm(hc)))
        tok = self.ctx_down(hc).transpose(1, 2).contiguous()
        tok = self.ctx_down_norm(F.gelu(tok))
        cos, sin = self.rope(tok.shape[1], tok.device, tok.dtype)
        for blk in self.ctx_blocks:
            tok = blk(tok, cos, sin)
        tok = self.ctx_final_norm(tok)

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
        gate_in = torch.cat([flank.mean(dim=1), flank.std(dim=1, unbiased=False), 0.5 * (aff1 + aff2)], dim=-1)
        flank_gate = torch.sigmoid(self.flank_gate_head(gate_in)).squeeze(-1)

        return {"z_loc": z_loc, "z_ctx": z_ctx, "flank_gate": flank_gate}

    def _pair_feat(self, er: Dict[str, torch.Tensor], ea: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        rl, al = er["z_loc"].float(), ea["z_loc"].float()
        rc, ac = er["z_ctx"].float(), ea["z_ctx"].float()
        dl = al - rl
        dc = ac - rc
        inter = dl * (0.5 * (rc + ac))
        return torch.cat([rl, al, dl, rc, ac, dc, inter], dim=-1), dl

    def _evo_odd_raw(self, er: Dict[str, torch.Tensor], ea: Dict[str, torch.Tensor]) -> torch.Tensor:
        feat, dl = self._pair_feat(er, ea)
        return self.evo_odd_mlp(feat) + self.evo_odd_skip(dl)

    def _vep_odd_raw(
        self, er: Dict[str, torch.Tensor], ea: Dict[str, torch.Tensor], evo_ra: torch.Tensor
    ) -> torch.Tensor:
        feat, _ = self._pair_feat(er, ea)
        return self.vep_odd_mlp(torch.cat([feat, evo_ra], dim=-1))

    def _pair_even_raw(self, er: Dict[str, torch.Tensor], ea: Dict[str, torch.Tensor]) -> torch.Tensor:
        rl, al = er["z_loc"].float(), ea["z_loc"].float()
        rc, ac = er["z_ctx"].float(), ea["z_ctx"].float()
        dl = (al - rl).abs()
        dc = (ac - rc).abs()
        cos_l = (1.0 - F.cosine_similarity(rl, al, dim=-1)).unsqueeze(-1)
        cos_c = (1.0 - F.cosine_similarity(rc, ac, dim=-1)).unsqueeze(-1)
        return self.even_mlp(torch.cat([dl, dc, rl * al, rc * ac, cos_l, cos_c], dim=-1))

    def _forward_pair(self, ref_x: torch.Tensor, alt_x: torch.Tensor) -> Dict[str, torch.Tensor]:
        er = self.encode_single(ref_x)
        ea = self.encode_single(alt_x)

        sym_gate = 0.5 * (er["flank_gate"].float() + ea["flank_gate"].float())

        # Strictly odd evolutionary distillation signals (UN-gated for exact PlantCAD2 LLR correlation!)
        evo_ra = self._evo_odd_raw(er, ea)
        evo_ar = self._evo_odd_raw(ea, er)
        evo_odd = 0.5 * (evo_ra - evo_ar)  # (B, 3): [llr, prob_diff, teacher_vep]

        # Strictly odd multi-task VEP heads (gated by symmetric outer-flank gate!)
        v_ra = self._vep_odd_raw(er, ea, evo_odd)
        v_ar = self._vep_odd_raw(ea, er, -evo_odd)
        vep_raw = 0.5 * (v_ra - v_ar) + self.vep_evo_gain.float().unsqueeze(0) * evo_odd[:, 0:1]
        vep_heads = vep_raw * sym_gate.unsqueeze(-1)  # (B, 3): [maize, promoter, eqtl]

        w_mix = torch.softmax(self.vep_mix_logits.float(), dim=0)
        unified = (vep_heads * w_mix.unsqueeze(0)).sum(dim=-1)

        # Strictly even heads
        h_sym = 0.5 * (self._pair_even_raw(er, ea) + self._pair_even_raw(ea, er))

        return {
            "signed_score": unified,
            "maize_caqtl_logit": vep_heads[:, 0],
            "promoter_vep_logit": vep_heads[:, 1],
            "causal_eqtl_logit": vep_heads[:, 2],
            "evo_llr_pred": evo_odd[:, 0],
            "evo_prob_diff_pred": evo_odd[:, 1],
            "teacher_vep_pred": evo_odd[:, 2],
            "evo_entropy_pred": F.softplus(h_sym[:, 0]),
            "abs_score": F.softplus(h_sym[:, 1]) * sym_gate,
            "strong_logit": h_sym[:, 2] - (1.0 - sym_gate) * 4.0,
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
        keys = [
            "signed_score",
            "maize_caqtl_logit",
            "promoter_vep_logit",
            "causal_eqtl_logit",
            "evo_llr_pred",
            "evo_prob_diff_pred",
            "evo_entropy_pred",
            "abs_score",
            "strong_prob",
            "flank_gate",
        ]
        bufs = {k: [] for k in keys}
        for i in range(0, len(ref_seqs), batch_size):
            rx = batch_one_hot_dna(ref_seqs[i : i + batch_size], target_len=self.window_bp).to(device=device, dtype=torch.float32)
            ax = batch_one_hot_dna(alt_seqs[i : i + batch_size], target_len=self.window_bp).to(device=device, dtype=torch.float32)
            out = self.forward(rx, ax, rc_avg=rc_avg, return_aux=True)
            for k in keys:
                if k == "strong_prob":
                    bufs[k].append(torch.sigmoid(out["strong_logit"]).float().cpu().numpy())
                else:
                    bufs[k].append(out[k].float().cpu().numpy())
        return {k: np.concatenate(v) for k, v in bufs.items()}


def save_checkpoint(model: Aim3FoundationDistillRoPE, path: str, metadata: Optional[dict] = None) -> None:
    fp16_state = {k: v.half().cpu() if v.is_floating_point() else v.cpu() for k, v in model.state_dict().items()}
    ckpt = {
        "model_class": "Aim3FoundationDistillRoPE",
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


def load_model(
    path: str, device: Union[str, torch.device] = "cpu", dtype: torch.dtype = torch.float32
) -> Aim3FoundationDistillRoPE:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    model = Aim3FoundationDistillRoPE(
        d_model=cfg["d_model"],
        n_heads=cfg["n_heads"],
        n_ctx_layers=cfg["n_ctx_layers"],
        ffn_hidden=cfg["ffn_hidden"],
        window_bp=cfg.get("window_bp", 2001),
        local_half_bp=cfg.get("local_half_bp", 160),
        dropout=0.0,
    )
    state = {k: (v.to(dtype) if v.is_floating_point() else v) for k, v in ckpt["state_dict"].items()}
    model.load_state_dict(state, strict=True)
    model.to(device=device)
    model.eval()
    return model
