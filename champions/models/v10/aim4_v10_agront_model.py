"""Aim 4 S3-v10 — Live AgroNT-1B + Pure-PyTorch LoRA Pairwise CRISPR & Dosage Engine.

ZERO `peft` dependency! Self-contained pure-PyTorch `LoRALinear(r=16, alpha=32, dropout=0.05)`
with exact `.merge()` (`W += (alpha / r) * (B @ A)`) for zero-overhead Apple Silicon MPS inference.

Interface:
  - Input per allele: 512 bp Ref + 512 bp Edited/Alt DNA (centered on edit/deletion site),
    tokenized into AgroNT-1B 6-mer vocabulary, dual-strand RC-averaged.
  - Outputs:
      * zone_3class_logits: (B, 3) -> [LOCKED, PARTIAL, RELAXED]
      * effect_magnitude_logit: (B,) -> scalar edit impact magnitude
      * edit_direction_logit: (B,) -> strictly odd signed regulatory direction
      * aux_vep_logit: (B,) -> strictly odd auxiliary Aim 3 VEP transfer head
      * flank_gate: (B,) -> symmetric outer-flank gate (Gate B shuffle collapse)
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

_RC_TRANS = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def revcomp(seq: str) -> str:
    return seq.translate(_RC_TRANS)[::-1]


class LoRALinear(nn.Module):
    """Pure-PyTorch LoRA wrapper around nn.Linear with exact weight merge."""

    def __init__(
        self,
        base: nn.Linear,
        r: int = 16,
        alpha: float = 32.0,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = self.alpha / max(self.r, 1)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        in_f = base.in_features
        out_f = base.out_features
        device = base.weight.device
        dtype = base.weight.dtype

        self.lora_A = nn.Parameter(torch.empty(self.r, in_f, device=device, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(out_f, self.r, device=device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self._compute_dtype = dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(self.drop(x.float()), self.lora_A), self.lora_B) * self.scaling
        return out + delta.to(out.dtype)

    @torch.no_grad()
    def merge_weight(self) -> nn.Linear:
        """Exact merge: W += (alpha / r) * (B @ A), returning the merged nn.Linear."""
        delta = (self.lora_B.float() @ self.lora_A.float()) * self.scaling
        self.base.weight.data = (self.base.weight.data.float() + delta.to(self.base.weight.device)).to(
            self.base.weight.dtype
        )
        return self.base


def _get_transformer_layers(model: nn.Module) -> List[nn.Module]:
    """Locate ESM/AgroNT transformer encoder layers dynamically."""
    for path in (
        ("esm", "encoder", "layer"),
        ("encoder", "layer"),
        ("backbone", "layers"),
        ("model", "layers"),
        ("layers",),
    ):
        cur = model
        ok = True
        for attr in path:
            if hasattr(cur, attr):
                cur = getattr(cur, attr)
            else:
                ok = False
                break
        if ok and isinstance(cur, (nn.ModuleList, list)) and len(cur) > 0:
            return list(cur)
    raise ValueError(f"Could not locate transformer layer list in {type(model).__name__}")


def _set_submodule(root: nn.Module, qual_name: str, new_mod: nn.Module) -> None:
    parts = qual_name.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_mod)


def attach_lora_to_layers(
    model: nn.Module,
    n_top_layers: int = 16,
    target_suffixes: Tuple[str, ...] = ("query", "key", "value", "dense"),
    r: int = 16,
    alpha: float = 32.0,
    dropout: float = 0.05,
) -> Dict[str, str]:
    """Freeze base model and attach LoRALinear to target projections in the top N layers."""
    for p in model.parameters():
        p.requires_grad = False

    layers = _get_transformer_layers(model)
    start_idx = max(0, len(layers) - n_top_layers)
    attached: Dict[str, str] = {}
    for li in range(start_idx, len(layers)):
        layer = layers[li]
        to_wrap = []
        for name, mod in layer.named_modules():
            if not name or not isinstance(mod, nn.Linear):
                continue
            leaf = name.split(".")[-1]
            if leaf in target_suffixes:
                to_wrap.append((name, mod))
        for name, mod in to_wrap:
            _set_submodule(layer, name, LoRALinear(mod, r=r, alpha=alpha, dropout=dropout))
            attached[f"layer_{li}.{name}"] = name
    return attached


def extract_lora_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    """Extract only fp16 LoRA A/B weights keyed by module path relative to top transformer layers."""
    layers = _get_transformer_layers(model)
    sd: Dict[str, torch.Tensor] = {}
    for li, layer in enumerate(layers):
        for name, mod in layer.named_modules():
            if isinstance(mod, LoRALinear):
                sd[f"layer_{li}.{name}.lora_A"] = mod.lora_A.detach().half().cpu()
                sd[f"layer_{li}.{name}.lora_B"] = mod.lora_B.detach().half().cpu()
    return sd


@torch.no_grad()
def merge_lora_state_into_model(
    base_model: nn.Module,
    lora_state_dict: Dict[str, torch.Tensor],
    r: int = 16,
    alpha: float = 32.0,
) -> nn.Module:
    """In-place exact merge: W += (alpha/r) * (B @ A) directly into base_model linear layers."""
    layers = _get_transformer_layers(base_model)
    scaling = float(alpha) / max(int(r), 1)

    keys = sorted(k for k in lora_state_dict.keys() if k.endswith(".lora_A"))
    n_merged = 0
    for k_a in keys:
        k_b = k_a[:-7] + ".lora_B"
        assert k_b in lora_state_dict, f"Missing matching {k_b}"
        prefix = k_a[:-7]  # e.g. layer_39.attention.self.query
        layer_tok, sub_path = prefix.split(".", 1)
        li = int(layer_tok.split("_", 1)[1])
        target: nn.Module = layers[li]
        for attr in sub_path.split("."):
            target = getattr(target, attr)
        if isinstance(target, LoRALinear):
            target = target.base
        assert isinstance(target, nn.Linear), f"Expected nn.Linear at {prefix}, got {type(target)}"
        A = lora_state_dict[k_a].to(device=target.weight.device, dtype=torch.float32)
        B = lora_state_dict[k_b].to(device=target.weight.device, dtype=torch.float32)
        delta = (B @ A) * scaling
        target.weight.data = (target.weight.data.float() + delta).to(target.weight.dtype)
        n_merged += 1
    assert n_merged > 0, "No LoRA matrices merged!"
    return base_model


class Aim4AgroNTPairHeads(nn.Module):
    """Pairwise Ref/Alt heads atop AgroNT-1B pooled sequence representations."""

    def __init__(self, hidden_size: int = 1500, proj_dim: int = 256, dropout: float = 0.20):
        super().__init__()
        self.hidden_size = hidden_size
        self.proj_dim = proj_dim

        # Compress (mean_pool + center_pool) -> proj_dim
        self.pool_proj = nn.Sequential(
            nn.LayerNorm(hidden_size * 2),
            nn.Linear(hidden_size * 2, proj_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        # Symmetric outer-flank gate (uses outer flank embeddings only)
        self.flank_gate_head = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, 128),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(128, 1),
        )
        nn.init.constant_(self.flank_gate_head[-1].bias, 1.0)

        # Pairwise even representation: [0.5*(r+a), |a-r|, r*a]
        self.zone_head = nn.Sequential(
            nn.Linear(proj_dim * 3, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 3),  # LOCKED, PARTIAL, RELAXED
        )
        self.mag_head = nn.Sequential(
            nn.Linear(proj_dim * 3, 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(192, 1),
        )
        # Strictly odd heads: 0.5 * (g(r,a) - g(a,r)) * sym_gate
        self.odd_head = nn.Sequential(
            nn.Linear(proj_dim * 4, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 2),  # [edit_direction_logit, aux_vep_logit]
        )

    def pool_hidden(
        self, last_hidden: torch.Tensor, attention_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (z_proj, flank_gate, center_emb) from AgroNT last hidden states (B, L, H)."""
        h = last_hidden.float()
        b, l, d = h.shape
        if attention_mask is not None:
            m = attention_mask.float().unsqueeze(-1)
            # Exclude CLS (pos 0) if present
            mean_h = (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        else:
            mean_h = h.mean(dim=1)

        mid = l // 2
        cs, ce = max(0, mid - 2), min(l, mid + 3)
        center_h = h[:, cs:ce, :].mean(dim=1)

        # Outer flank summary excluding central ~24-30 bp
        excl = min(3, max(0, mid - 2))
        if mid - excl > 1 and mid + excl + 1 < l:
            flank_h = torch.cat([h[:, 1 : mid - excl, :], h[:, mid + excl + 1 :, :]], dim=1).mean(dim=1)
        else:
            flank_h = mean_h

        z = self.pool_proj(torch.cat([mean_h, center_h], dim=-1))
        gate = torch.sigmoid(self.flank_gate_head(flank_h)).squeeze(-1)
        return z, gate, center_h

    def forward_from_embeddings(
        self,
        zr: torch.Tensor,
        za: torch.Tensor,
        gr: torch.Tensor,
        ga: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        zr, za = zr.float(), za.float()
        sym_gate = 0.5 * (gr.float() + ga.float())

        mean_z = 0.5 * (zr + za)
        abs_dz = (za - zr).abs()
        prod_z = zr * za
        even_in = torch.cat([mean_z, abs_dz, prod_z], dim=-1)

        zone_logits = self.zone_head(even_in)
        mag_logit = self.mag_head(even_in).squeeze(-1)

        dz_ra = za - zr
        dz_ar = zr - za
        g_ra = self.odd_head(torch.cat([zr, za, dz_ra, dz_ra * mean_z], dim=-1))
        g_ar = self.odd_head(torch.cat([za, zr, dz_ar, dz_ar * mean_z], dim=-1))
        odd = 0.5 * (g_ra - g_ar) * sym_gate.unsqueeze(-1)

        return {
            "zone_3class_logits": zone_logits,
            "effect_magnitude_logit": mag_logit,
            "edit_direction_logit": odd[:, 0],
            "aux_vep_logit": odd[:, 1],
            "flank_gate": sym_gate,
        }


def save_lora_checkpoint(
    base_model: nn.Module,
    heads: Aim4AgroNTPairHeads,
    path: str,
    lora_config: dict,
    metadata: Optional[dict] = None,
) -> None:
    lora_sd = extract_lora_state_dict(base_model)
    heads_sd = {k: (v.half().cpu() if v.is_floating_point() else v.cpu()) for k, v in heads.state_dict().items()}
    ckpt = {
        "model_class": "Aim4AgroNTLora",
        "lora_config": lora_config,
        "heads_config": {"hidden_size": heads.hidden_size, "proj_dim": heads.proj_dim},
        "lora_state_dict": lora_sd,
        "heads_state_dict": heads_sd,
        "metadata": metadata or {},
    }
    torch.save(ckpt, path)


def load_and_merge_into(
    base_model: nn.Module,
    ckpt_path: str,
    device: Union[str, torch.device] = "cpu",
    dtype: torch.dtype = torch.float16,
) -> Tuple[nn.Module, Aim4AgroNTPairHeads, dict]:
    """Load compact aim4_v10_agront_lora.pt and merge exact LoRA weights into base_model."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    lcfg = ckpt["lora_config"]
    hcfg = ckpt["heads_config"]

    base_model = merge_lora_state_into_model(
        base_model,
        ckpt["lora_state_dict"],
        r=int(lcfg["r"]),
        alpha=float(lcfg["alpha"]),
    )
    base_model.to(device=device, dtype=dtype)
    base_model.eval()

    heads = Aim4AgroNTPairHeads(
        hidden_size=int(hcfg["hidden_size"]),
        proj_dim=int(hcfg["proj_dim"]),
        dropout=0.0,
    )
    hsd = {k: (v.float() if v.is_floating_point() else v) for k, v in ckpt["heads_state_dict"].items()}
    heads.load_state_dict(hsd, strict=True)
    heads.to(device=device, dtype=torch.float32)
    heads.eval()
    return base_model, heads, ckpt.get("metadata", {})
