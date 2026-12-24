"""Aim 2 S3-v10 — Foundation-Distilled 30 kb BN-Stem + 6-Layer RoPE Transformer.

Architecture (~9M params, pure PyTorch, zero custom C++ ops, native MPS/CUDA/CPU):
  1. Proven BatchNorm1d multi-scale stem (k=7,11,15) + stride-2 + 6 Dilated Residual blocks
     (d=1,2,4,8,16,32) with length-invariant local SE gating (NEVER PosLayerNorm1d!).
  2. Attention + mean 50-bp bin pooling -> 600 tokens covering full 30,000 bp locus.
  3. 6-layer Pre-Norm RoPE Transformer (d_model=256, n_heads=8, SwiGLU ffn=640) + local/global fusion.
  4. Dedicated P3 Pairwise Promoter-Distal Loop Ranking Head: bilinear cross-attention between
     TSS +- 2 kb query tokens and distal bins (>2 kb from TSS), trained with BCE + InfoNCE/margin ranking.
  5. Dedicated P4 Hard-Negative TE-CRE Head: Focal-Tversky + hard-negative mining + teacher distillation
     + contrastive active TE-CRE vs silent dead TE embedding projection.
  6. Evolutionary constraint distillation head (teacher_evo_cons from PlantCAD2).
  7. Bit-exact reverse-complement equivariant averaging at eval time.
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_DNA_LUT = np.full(256, -1, dtype=np.int8)
_DNA_LUT[ord("A")] = _DNA_LUT[ord("a")] = 0
_DNA_LUT[ord("C")] = _DNA_LUT[ord("c")] = 1
_DNA_LUT[ord("G")] = _DNA_LUT[ord("g")] = 2
_DNA_LUT[ord("T")] = _DNA_LUT[ord("t")] = 3


def one_hot_dna(seq: str) -> np.ndarray:
    b = np.frombuffer(seq.encode("ascii", errors="replace"), dtype=np.uint8)
    idx = _DNA_LUT[b]
    out = np.zeros((4, len(idx)), dtype=np.float32)
    valid = idx >= 0
    if valid.any():
        out[idx[valid], np.nonzero(valid)[0]] = 1.0
    return out


def rc_one_hot(x: torch.Tensor) -> torch.Tensor:
    return torch.flip(x, dims=(1, 2))


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    cos = cos[:, :, : q.shape[2], :]
    sin = sin[:, :, : q.shape[2], :]
    return (q * cos) + (_rotate_half(q) * sin), (k * cos) + (_rotate_half(k) * sin)


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, base: float = 10000.0, max_seq_len: int = 1024):
        super().__init__()
        self.head_dim = head_dim
        self.base = base
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int) -> None:
        t = torch.arange(seq_len, device=self.inv_freq.device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin_cached", emb.sin()[None, None, :, :], persistent=False)

    def forward(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        if seq_len > self.cos_cached.shape[2] or self.cos_cached.device != device:
            self._build_cache(max(seq_len, self.cos_cached.shape[2]))
            self.cos_cached = self.cos_cached.to(device=device)
            self.sin_cached = self.sin_cached.to(device=device)
        return self.cos_cached.to(dtype=dtype), self.sin_cached.to(dtype=dtype)


class LocalSEBlock(nn.Module):
    """Length-invariant local Squeeze-and-Excitation (no global GC% leak)."""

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


class DilatedResBlockBN(nn.Module):
    """Winning sharp-motif dilated residual Conv1d block with BatchNorm1d + local SE gating."""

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


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.w12 = nn.Linear(dim, hidden_dim * 2)
        self.w3 = nn.Linear(hidden_dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(self.drop(F.silu(a) * b))


class RoPETransformerBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int, ffn_hidden: int, dropout: float = 0.1):
        super().__init__()
        assert dim % n_heads == 0
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.scale = self.head_dim ** -0.5

        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(dim)
        self.ffn = SwiGLU(dim, ffn_hidden, dropout=dropout)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(b, t, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q, k = apply_rope(q, k, cos, sin)

        if hasattr(F, "scaled_dot_product_attention"):
            out = F.scaled_dot_product_attention(
                q, k, v, dropout_p=self.attn_drop.p if self.training else 0.0
            )
        else:
            attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
            attn = torch.softmax(attn, dim=-1)
            attn = self.attn_drop(attn)
            out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(b, t, c)
        x = x + self.resid_drop(self.proj(out))
        x = x + self.ffn(self.norm2(x))
        return x


class PairwisePromoterDistalLoopHead(nn.Module):
    """P3 Bilinear Cross-Attention Promoter-Distal Loop Ranking Head.

    Pools TSS +- 2 kb query tokens and computes multi-head bilinear compatibility
    with every token across the 30 kb locus, emitting both calibrated loop logits
    and an explicit pairwise ranking score for InfoNCE / margin ranking loss.
    """

    def __init__(self, dim: int, n_heads: int = 8, prom_half_bins: int = 40, dropout: float = 0.15):
        super().__init__()
        assert dim % n_heads == 0
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.scale = self.head_dim ** -0.5
        self.prom_half_bins = prom_half_bins

        self.norm_b = nn.LayerNorm(dim)
        self.norm_p = nn.LayerNorm(dim)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)

        # Bilinear promoter-summary compatibility
        self.bilin_p = nn.Linear(dim, dim, bias=False)
        self.bilin_d = nn.Linear(dim, dim, bias=False)

        feat_dim = dim * 2 + n_heads * 2 + 2
        self.gate = nn.Linear(feat_dim, dim)
        self.out_mlp = nn.Sequential(
            nn.Linear(feat_dim, dim // 2),
            nn.LayerNorm(dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim // 2, 1),
        )
        self.rank_proj = nn.Linear(feat_dim, 1)

    def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        b, t, d = h.shape
        mid = t // 2
        r = min(self.prom_half_bins, mid)
        ps = max(0, mid - r)
        pe = min(t, mid + r)
        if pe <= ps:
            ps, pe = 0, t
        h_prom = h[:, ps:pe, :]

        hb = self.norm_b(h)
        hp = self.norm_p(h_prom)
        tp = hp.shape[1]

        q = self.q_proj(hb).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(hp).view(b, tp, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(hp).view(b, tp, self.n_heads, self.head_dim).transpose(1, 2)

        sim = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        sim_max = sim.amax(dim=-1).transpose(1, 2)   # (B, T, H)
        sim_mean = sim.mean(dim=-1).transpose(1, 2)  # (B, T, H)
        attn = torch.softmax(sim, dim=-1)
        ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(b, t, d)

        # Bilinear TSS-summary <-> distal bin interaction
        p_mean = self.bilin_p(hp.mean(dim=1, keepdim=True))  # (B, 1, D)
        d_feat = self.bilin_d(hb)                            # (B, T, D)
        bilin_dot = (p_mean * d_feat).sum(dim=-1, keepdim=True) * (d ** -0.5)
        bilin_cos = F.cosine_similarity(p_mean.expand_as(d_feat), d_feat, dim=-1).unsqueeze(-1)

        raw_feat = torch.cat([hb, ctx, sim_max, sim_mean, bilin_dot, bilin_cos], dim=-1)
        g = torch.sigmoid(self.gate(raw_feat))
        fused = torch.cat([hb, g * ctx, sim_max, sim_mean, bilin_dot, bilin_cos], dim=-1)
        loop_logits = self.out_mlp(fused).squeeze(-1)
        loop_rank_score = self.rank_proj(fused).squeeze(-1)
        return loop_logits, loop_rank_score


class Aim2DistillEncoder(nn.Module):
    """BN-stem 2-bp Dilated ResNet + BinAttentionPool50 + 6-Layer RoPE Transformer."""

    def __init__(
        self,
        d_model: int = 256,
        n_heads: int = 8,
        n_layers: int = 6,
        ffn_hidden: int = 640,
        bin_bp: int = 50,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.ffn_hidden = ffn_hidden
        self.bin_bp = bin_bp

        c7 = d_model * 3 // 8
        c11 = d_model * 3 // 8
        c15 = d_model - c7 - c11
        self.stem7 = nn.Conv1d(4, c7, kernel_size=7, padding=3, bias=False)
        self.stem11 = nn.Conv1d(4, c11, kernel_size=11, padding=5, bias=False)
        self.stem15 = nn.Conv1d(4, c15, kernel_size=15, padding=7, bias=False)
        self.stem_bn = nn.BatchNorm1d(d_model)
        self.down = nn.Conv1d(d_model, d_model, kernel_size=4, stride=2, padding=1, bias=False)
        self.down_bn = nn.BatchNorm1d(d_model)
        self.blocks = nn.ModuleList(
            [DilatedResBlockBN(d_model, kernel_size=7, dilation=d, dropout=dropout) for d in (1, 2, 4, 8, 16, 32)]
        )

        self.steps_per_bin = bin_bp // 2
        self.bin_att = nn.Conv1d(d_model, 1, kernel_size=1)
        self.bin_proj = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

        self.rope = RotaryEmbedding(head_dim=d_model // n_heads, max_seq_len=1024)
        self.tr_blocks = nn.ModuleList(
            [RoPETransformerBlock(d_model, n_heads, ffn_hidden, dropout=dropout) for _ in range(n_layers)]
        )
        self.tr_norm = nn.LayerNorm(d_model)

        self.fuse_proj = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        l = x.shape[-1]
        rem = l % self.bin_bp
        if rem != 0:
            x = F.pad(x, (0, self.bin_bp - rem))

        s = torch.cat([self.stem7(x), self.stem11(x), self.stem15(x)], dim=1)
        s = F.gelu(self.stem_bn(s))
        h = F.gelu(self.down_bn(self.down(s)))
        for blk in self.blocks:
            h = blk(h)

        b, c, _ = h.shape
        spb = self.steps_per_bin
        n_bins = h.shape[-1] // spb
        hv = h.view(b, c, n_bins, spb)
        att_w = torch.softmax(self.bin_att(h).view(b, 1, n_bins, spb), dim=-1)
        att_p = (hv * att_w).sum(dim=-1)
        mean_p = hv.mean(dim=-1)
        loc = self.bin_proj(torch.cat([att_p, mean_p], dim=1).transpose(1, 2).contiguous())

        g = loc
        cos, sin = self.rope(n_bins, g.device, g.dtype)
        for blk in self.tr_blocks:
            g = blk(g, cos, sin)
        g = self.tr_norm(g)
        return loc + self.fuse_proj(torch.cat([loc, g], dim=-1))


class Aim2FoundationDistill30kb(nn.Module):
    """Foundation-distilled 30 kb multi-task cis-regulatory model (S3-v10)."""

    def __init__(
        self,
        d_model: int = 256,
        n_heads: int = 8,
        n_layers: int = 6,
        ffn_hidden: int = 640,
        bin_bp: int = 50,
        te_emb_dim: int = 64,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.ffn_hidden = ffn_hidden
        self.bin_bp = bin_bp
        self.te_emb_dim = te_emb_dim

        self.encoder = Aim2DistillEncoder(
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            ffn_hidden=ffn_hidden,
            bin_bp=bin_bp,
            dropout=dropout,
        )
        self.head_drop = nn.Dropout(dropout)
        self.cre_head = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 1))
        self.dark_head = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 1))
        self.evo_cons_head = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 1))
        self.loop_head = PairwisePromoterDistalLoopHead(
            dim=d_model, n_heads=n_heads, prom_half_bins=40, dropout=dropout
        )
        self.te_cre_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1),
        )
        self.te_proj = nn.Linear(d_model, te_emb_dim)

    def _forward_single(self, x: torch.Tensor, return_features: bool = False) -> Dict[str, torch.Tensor]:
        tok = self.encoder(x)
        td = self.head_drop(tok)
        loop_l, loop_rank = self.loop_head(tok)
        out = {
            "cre_logits": self.cre_head(td).squeeze(-1),
            "dark_logits": self.dark_head(td).squeeze(-1),
            "loop_logits": loop_l,
            "loop_rank_score": loop_rank,
            "te_cre_logits": self.te_cre_head(td).squeeze(-1),
            "evo_cons_pred": self.evo_cons_head(td).squeeze(-1),
        }
        if return_features:
            out["te_emb"] = F.normalize(self.te_proj(tok).float(), dim=-1)
            out["tokens"] = tok
        return out

    def forward(
        self,
        x: torch.Tensor,
        rc_avg: bool = False,
        return_features: bool = False,
    ) -> Dict[str, torch.Tensor]:
        out = self._forward_single(x, return_features=return_features)
        if not rc_avg:
            return out
        out_rc = self._forward_single(rc_one_hot(x), return_features=return_features)
        merged: Dict[str, torch.Tensor] = {}
        for k in ("cre_logits", "dark_logits", "loop_logits", "loop_rank_score", "te_cre_logits", "evo_cons_pred"):
            merged[k] = 0.5 * (out[k] + torch.flip(out_rc[k], dims=(-1,)))
        if return_features:
            merged["te_emb"] = F.normalize(0.5 * (out["te_emb"] + torch.flip(out_rc["te_emb"], dims=(1,))), dim=-1)
            merged["tokens"] = 0.5 * (out["tokens"] + torch.flip(out_rc["tokens"], dims=(1,)))
        return merged

    @torch.no_grad()
    def predict_locus(
        self,
        seq: str,
        device: Union[str, torch.device] = "cpu",
        rc_avg: bool = True,
    ) -> Dict[str, np.ndarray]:
        self.eval()
        x = torch.from_numpy(one_hot_dna(seq)).unsqueeze(0).to(device=device, dtype=torch.float32)
        out = self.forward(x, rc_avg=rc_avg)
        n_bins = math.ceil(len(seq) / self.bin_bp)
        return {
            "cre_prob": torch.sigmoid(out["cre_logits"][0, :n_bins]).float().cpu().numpy(),
            "dark_prob": torch.sigmoid(out["dark_logits"][0, :n_bins]).float().cpu().numpy(),
            "loop_prob": torch.sigmoid(out["loop_logits"][0, :n_bins]).float().cpu().numpy(),
            "te_cre_prob": torch.sigmoid(out["te_cre_logits"][0, :n_bins]).float().cpu().numpy(),
            "evo_cons": out["evo_cons_pred"][0, :n_bins].float().cpu().numpy(),
        }


def save_checkpoint(model: Aim2FoundationDistill30kb, path: str, metadata: Optional[dict] = None) -> None:
    fp16_state = {k: v.half().cpu() if v.is_floating_point() else v.cpu() for k, v in model.state_dict().items()}
    ckpt = {
        "model_class": "Aim2FoundationDistill30kb",
        "config": {
            "d_model": model.d_model,
            "n_heads": model.n_heads,
            "n_layers": model.n_layers,
            "ffn_hidden": model.ffn_hidden,
            "bin_bp": model.bin_bp,
            "te_emb_dim": model.te_emb_dim,
        },
        "state_dict": fp16_state,
        "metadata": metadata or {},
    }
    torch.save(ckpt, path)


def load_model(
    path: str, device: Union[str, torch.device] = "cpu", dtype: torch.dtype = torch.float32
) -> Aim2FoundationDistill30kb:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    model = Aim2FoundationDistill30kb(
        d_model=cfg["d_model"],
        n_heads=cfg["n_heads"],
        n_layers=cfg["n_layers"],
        ffn_hidden=cfg["ffn_hidden"],
        bin_bp=cfg.get("bin_bp", 50),
        te_emb_dim=cfg.get("te_emb_dim", 64),
        dropout=0.0,
    )
    state = {k: (v.to(dtype) if v.is_floating_point() else v) for k, v in ckpt["state_dict"].items()}
    model.load_state_dict(state, strict=True)
    model.to(device=device)
    model.eval()
    return model
