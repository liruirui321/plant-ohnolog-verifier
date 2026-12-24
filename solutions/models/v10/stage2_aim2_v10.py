"""Stage 2 (Aim 2 S3-v10): T4/L4/A100-Safe Tile Distillation & 30 kb BN-Stem 6-Layer RoPE Student."""
from __future__ import annotations

import gc
import math
import os
import time
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score

from aim2_v10_model import Aim2FoundationDistill30kb, save_checkpoint as save_aim2
from aim4_v10_agront_model import attach_lora_to_layers
from common_v10 import (
    attach_plantcad2_lora,
    detect_amp_config,
    enable_grad_ckpt_safe,
    get_backbone_hidden,
    load_plantcad2_pure_triton,
    rc_u8,
    safe_auroc,
    safe_prauc,
    sha256_file,
    shuffle_50bp,
    u8_to_onehot_torch,
    u8_to_str,
)


class TileTeacherHead(nn.Module):
    def __init__(self, hidden_size: int, dropout: float = 0.15):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.LayerNorm(hidden_size), nn.Linear(hidden_size, 256), nn.GELU(), nn.Dropout(dropout), nn.Linear(256, 3),
        )

    def forward(self, h: torch.Tensor, n_out_bins: int) -> torch.Tensor:
        hf = h.float()
        if hf.shape[1] > 2:
            hf = hf[:, 1:, :]
        ht = F.adaptive_avg_pool1d(hf.transpose(1, 2), output_size=n_out_bins).transpose(1, 2)
        return self.mlp(ht)


def _bin_pool_target(y_50bp: np.ndarray, target_bins: int) -> np.ndarray:
    stride = len(y_50bp) // target_bins
    return y_50bp[: target_bins * stride].reshape(target_bins, stride).max(axis=1).astype(np.float32)


def _train_tile_teacher(name, tok, backbone, head, records, train_idx, device, is_esm, amp_dtype, use_scaler, tile_bp, n_out_bins, epochs=2, steps_per_epoch=80, bs=12, lr_lora=2e-4):
    print(f"\n[{name}] Fine-tuning Tile Teacher ({tile_bp} bp -> {n_out_bins} bins, ep={epochs}, bs={bs})...", flush=True)
    t0 = time.time()
    mono = [i for i in train_idx if records[i]["is_monocot"] == 1]
    dicot = [i for i in train_idx if records[i]["is_monocot"] == 0]
    cre_m = [i for i in mono if (records[i]["y_cre"] > 0.5).any()]
    cre_d = [i for i in dicot if (records[i]["y_cre"] > 0.5).any()]
    te_idx = [i for i in train_idx if (records[i]["m_te"] > 0.5).any()]
    lora_p = [p for p in backbone.parameters() if p.requires_grad]
    head_p = list(head.parameters())
    opt = torch.optim.AdamW([{"params": lora_p, "lr": lr_lora, "weight_decay": 1e-2}, {"params": head_p, "lr": 1e-3, "weight_decay": 1e-2}])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_per_epoch, eta_min=lr_lora * 0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    rng = np.random.default_rng(101 if is_esm else 202)
    pw = torch.tensor([3.0, 3.5, 3.5], device=device)
    win_b = tile_bp // 50

    for ep in range(1, epochs + 1):
        backbone.train(); head.train(); lsum = 0.0
        for _ in range(steps_per_epoch):
            seqs, ya, mta = [], [], []
            n_real = bs - max(2, bs // 4)
            for j in range(n_real):
                pool = (cre_m if (rng.random() < 0.7 and cre_m) else mono) if j < n_real // 2 else (cre_d if (rng.random() < 0.7 and cre_d) else dicot)
                if te_idx and rng.random() < 0.25:
                    pool = te_idx
                rec = records[pool[int(rng.integers(len(pool)))]]; tb = len(rec["y_cre"])
                if rng.random() < 0.65 and (rec["y_cre"] > 0.5).any():
                    pb = np.nonzero(rec["y_cre"] > 0.5)[0]; cb = int(pb[rng.integers(len(pb))]) + int(rng.integers(-6, 7))
                else:
                    cb = int(rng.integers(win_b // 2, tb - win_b // 2))
                s0 = int(np.clip(cb - win_b // 2, 0, tb - win_b)); e0 = s0 + win_b
                arr = rec["seq_u8"][s0*50:e0*50]; yc, yd, yt, mt = rec["y_cre"][s0:e0], rec["y_dark"][s0:e0], rec["y_te_cre"][s0:e0], rec["m_te"][s0:e0]
                if rng.random() < 0.5: arr = rc_u8(arr); yc, yd, yt, mt = yc[::-1], yd[::-1], yt[::-1], mt[::-1]
                seqs.append(u8_to_str(arr))
                ya.append(np.stack([_bin_pool_target(yc, n_out_bins), _bin_pool_target(yd, n_out_bins), _bin_pool_target(yt, n_out_bins)], axis=-1))
                mta.append(_bin_pool_target(mt, n_out_bins))
            z = np.zeros((n_out_bins, 3), dtype=np.float32)
            for _j in range(bs - n_real):
                src = records[train_idx[int(rng.integers(len(train_idx)))]]["seq_u8"][:tile_bp]
                seqs.append(u8_to_str(shuffle_50bp(src, rng, "mixed", 50))); ya.append(z); mta.append(np.ones(n_out_bins, dtype=np.float32))

            enc = tok(seqs, return_tensors="pt", padding=True, truncation=True, max_length=514 if not is_esm else 1024)
            ids = enc["input_ids"].to(device, non_blocking=True)
            mask = enc.get("attention_mask")
            if mask is not None: mask = mask.to(device, non_blocking=True)
            yt = torch.from_numpy(np.stack(ya)).to(device); mt = torch.from_numpy(np.stack(mta)).to(device)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                h = get_backbone_hidden(backbone, ids, attention_mask=mask if is_esm else None)
                logits = head(h, n_out_bins)
                loss = (
                    F.binary_cross_entropy_with_logits(logits[..., 0], yt[..., 0], pos_weight=pw[0])
                    + 0.5 * F.binary_cross_entropy_with_logits(logits[..., 1], yt[..., 1], pos_weight=pw[1])
                    + 0.6 * (F.binary_cross_entropy_with_logits(logits[..., 2], yt[..., 2], pos_weight=pw[2], reduction="none") * mt).sum() / mt.sum().clamp(min=1.0)
                )
            scaler.scale(loss).backward()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(lora_p + head_p, 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            lsum += float(loss.item())
        print(f"  [{name} Ep {ep}/{epochs}] loss={lsum/steps_per_epoch:.4f}", flush=True)
    return {"train_seconds": round(time.time() - t0, 1)}


@torch.no_grad()
def _score_all_loci_tiles(name, tok, backbone, head, records, device, is_esm, amp_dtype, tile_bp, n_out_bins, bs=32, stride_bp=None):
    """Score loci with tiles; on T4 uses stride=2*tile_bp (interpolated smoothly) for ~2x speedup."""
    backbone.eval(); head.eval()
    t0 = time.time(); n_loci = len(records)
    step_bp = stride_bp if stride_bp is not None else tile_bp
    tile_strs, meta = [], []
    for li, rec in enumerate(records):
        seq = rec["seq_u8"]; L = len(seq)
        for s_bp in range(0, L, step_bp):
            e_bp = min(L, s_bp + tile_bp); seg = seq[s_bp:e_bp]
            if len(seg) < tile_bp: seg = np.pad(seg, (0, tile_bp - len(seg)), constant_values=4)
            tile_strs.append(u8_to_str(seg)); meta.append((li, s_bp // 50, min(L, s_bp + step_bp) // 50, (e_bp - s_bp) // 50))
    max_bins = max(len(r["y_cre"]) for r in records)
    probs_600 = np.zeros((n_loci, max_bins, 3), dtype=np.float32)
    evo_600 = np.zeros((n_loci, max_bins), dtype=np.float32)
    counts_600 = np.zeros((n_loci, max_bins), dtype=np.float32)
    total = len(tile_strs)
    print(f"[{name}] Scoring {total:,} tiles ({tile_bp} bp, stride={step_bp} bp, bs={bs}) across {n_loci} loci...", flush=True)
    for s in range(0, total, bs):
        e = min(total, s + bs)
        enc = tok(tile_strs[s:e], return_tensors="pt", padding=True, truncation=True, max_length=514 if not is_esm else 1024)
        ids = enc["input_ids"].to(device, non_blocking=True)
        mask = enc.get("attention_mask")
        if mask is not None: mask = mask.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            h = get_backbone_hidden(backbone, ids, attention_mask=mask if is_esm else None)
            probs = torch.sigmoid(head(h, n_out_bins)).float().cpu().numpy()
            hf = h[:, 1:, :].float() if h.shape[1] > 2 else h.float()
            en = F.adaptive_avg_pool1d(hf.transpose(1, 2), output_size=n_out_bins).transpose(1, 2).norm(dim=-1).cpu().numpy()
        probs = np.nan_to_num(probs, 0.0); en = np.nan_to_num(en, 0.0)
        for j in range(e - s):
            li, bs0, _, raw_w = meta[s + j]
            be_fill = min(max_bins, bs0 + raw_w)
            w = be_fill - bs0
            if w <= 0: continue
            probs_600[li, bs0:be_fill] += F.interpolate(torch.from_numpy(probs[j].T).unsqueeze(0), size=w, mode="linear", align_corners=False)[0].T.numpy()
            evo_600[li, bs0:be_fill] += F.interpolate(torch.from_numpy(en[j]).view(1, 1, -1), size=w, mode="linear", align_corners=False)[0, 0].numpy()
            counts_600[li, bs0:be_fill] += 1.0
        if ((s // bs) % 100 == 0) or e == total:
            print(f"  [{name} Score] {e:,}/{total:,} ({time.time()-t0:.1f}s)", flush=True)
    # Fill any gaps if stride > tile_bp via forward-linear interp per locus
    mask_hit = counts_600 > 0
    probs_600[mask_hit] /= counts_600[mask_hit, None]
    evo_600[mask_hit] /= counts_600[mask_hit]
    if not mask_hit.all():
        xs = np.arange(max_bins)
        for li in range(n_loci):
            hm = mask_hit[li]
            if hm.any() and not hm.all():
                for ch in range(3):
                    probs_600[li, :, ch] = np.interp(xs, xs[hm], probs_600[li, hm, ch])
                evo_600[li] = np.interp(xs, xs[hm], evo_600[li, hm])
    gm, gs = float(evo_600.mean()), max(float(evo_600.std()), 1e-6)
    return probs_600, np.clip((evo_600 - gm) / gs, -4.0, 4.0)


def focal_tversky_loss(logits, targets, mask, alpha=0.35, beta=0.65, gamma=1.33, eps=1e-5):
    probs = torch.sigmoid(logits.float()) * mask; tgt = targets.float() * mask
    tp = (probs * tgt).sum(); fp = (probs * (1.0 - tgt) * mask).sum(); fn = ((1.0 - probs) * tgt).sum()
    return (1.0 - (tp + eps) / (tp + alpha * fp + beta * fn + eps)).clamp(min=0.0) ** gamma


def pairwise_loop_ranking_loss(rank_scores, y_loop, m_loop, excl_bins=40, margin=1.0):
    b, t = rank_scores.shape
    dist_mask = (torch.arange(t, device=rank_scores.device) - (t // 2)).abs() > excl_bins
    losses = []
    for i in range(b):
        if m_loop[i, 0] < 0.5: continue
        pos = dist_mask & (y_loop[i] > 0.5); neg = dist_mask & (y_loop[i] < 0.5)
        if not pos.any() or not neg.any(): continue
        sp, sn = rank_scores[i][pos], rank_scores[i][neg]
        sn_h = torch.topk(sn, k=min(len(sn), 64)).values
        l_m = F.relu(margin - (sp.unsqueeze(1) - sn_h.unsqueeze(0))).mean()
        l_n = -F.log_softmax(torch.cat([sp.mean().unsqueeze(0), sn_h], dim=0), dim=0)[0]
        losses.append(0.5 * l_m + 0.5 * l_n)
    return torch.stack(losses).mean() if losses else torch.tensor(0.0, device=rank_scores.device)


@torch.no_grad()
def eval_aim2_v10(model, records, val_idx, device, bin_bp=50, seed=999):
    model.eval(); rng = np.random.default_rng(seed)
    cre_y, cre_p, dark_y, dark_p, loop_y, loop_p, tss_ly, tss_lp, te_y, te_p = [], [], [], [], [], [], [], [], [], []
    mc, msp, msw, dc, dsp, dsw = [], [], [], [], [], []
    for i in range(0, len(val_idx), 8):
        brecs = [records[k] for k in val_idx[i:i+8]]; nb = len(brecs[0]["y_cre"])
        def _pred(arrs):
            o = model(u8_to_onehot_torch(torch.from_numpy(np.stack(arrs)).to(device)), rc_avg=True)
            return tuple(torch.sigmoid(o[k][:, :nb]).float().cpu().numpy() for k in ("cre_logits", "dark_logits", "loop_logits", "te_cre_logits"))
        cs = [r["seq_u8"] for r in brecs]
        cp, dp, lp, tp = _pred(cs)
        cpp, _, _, _ = _pred([shuffle_50bp(s, rng, "permute", bin_bp) for s in cs])
        cpw, _, _, _ = _pred([shuffle_50bp(s, rng, "within", bin_bp) for s in cs])
        for j, rec in enumerate(brecs):
            cre_y.append(rec["y_cre"]); cre_p.append(cp[j]); dark_y.append(rec["y_dark"]); dark_p.append(dp[j])
            if rec["m_loop"] > 0.5:
                loop_y.append(rec["y_loop"]); loop_p.append(lp[j]); tb = rec["tss_rel_bp"] // bin_bp
                tss_ly.append(rec["y_loop"][max(0,tb-40):min(nb,tb+40)]); tss_lp.append(lp[j][max(0,tb-40):min(nb,tb+40)])
            tm = rec["m_te"] > 0.5
            if tm.any(): te_y.append(rec["y_te_cre"][tm]); te_p.append(tp[j][tm])
            cp_ = rec["y_cre"] > 0.5
            if cp_.any():
                if rec["is_monocot"] == 1: mc.append(cp[j][cp_]); msp.append(cpp[j][cp_]); msw.append(cpw[j][cp_])
                else: dc.append(cp[j][cp_]); dsp.append(cpp[j][cp_]); dsw.append(cpw[j][cp_])

    cre_y, cre_p = np.concatenate(cre_y), np.concatenate(cre_p)
    dark_y, dark_p = np.concatenate(dark_y), np.concatenate(dark_p)
    loop_y = np.concatenate(loop_y) if loop_y else np.array([]); loop_p = np.concatenate(loop_p) if loop_p else np.array([])
    te_y = np.concatenate(te_y) if te_y else np.array([]); te_p = np.concatenate(te_p) if te_p else np.array([])
    best_f1, best_thr = 0.0, 0.5
    for thr in np.linspace(0.10, 0.85, 31):
        f = f1_score(cre_y, (cre_p >= thr).astype(int), zero_division=0)
        if f > best_f1: best_f1, best_thr = float(f), float(thr)
    def _d(cl, sl):
        if not cl: return 0.0
        cm, sm = float(np.concatenate(cl).mean()), float(np.concatenate(sl).mean())
        return (cm - sm) / max(cm, 1e-6)
    fe20 = 1.0
    if tss_ly:
        ty, tp_ = np.concatenate(tss_ly), np.concatenate(tss_lp); br = float(ty.mean())
        if br > 1e-6:
            q = np.quantile(tp_, 0.80); fe20 = float(ty[tp_ >= q].mean()) / br if (tp_ >= q).any() else 1.0
    te_lift = float(te_p[te_y > 0.5].mean() / max(te_p[te_y <= 0.5].mean(), 1e-6)) if (len(te_y) and te_y.sum() > 0 and (te_y == 0).sum() > 0) else 1.0
    return {
        "cre_auroc": safe_auroc(cre_y, cre_p), "cre_prauc": safe_prauc(cre_y, cre_p),
        "cre_best_f1": best_f1, "cre_best_thr": best_thr, "dark_auroc": safe_auroc(dark_y, dark_p),
        "dark_prauc": safe_prauc(dark_y, dark_p), "loop_auroc": safe_auroc(loop_y, loop_p),
        "loop_prauc": safe_prauc(loop_y, loop_p), "loop_fe20": fe20,
        "te_cre_auroc": safe_auroc(te_y, te_p), "te_cre_prauc": safe_prauc(te_y, te_p), "te_cre_lift": te_lift,
        "cre_pos_shuf_drop_permute": _d(mc + dc, msp + dsp), "cre_pos_shuf_drop_within": _d(mc + dc, msw + dsw),
        "cre_pos_shuf_drop_mono_perm": _d(mc, msp), "cre_pos_shuf_drop_mono_with": _d(mc, msw),
        "cre_pos_shuf_drop_dicot_perm": _d(dc, dsp), "cre_pos_shuf_drop_dicot_with": _d(dc, dsw),
        "n_val_loci": len(val_idx),
    }


def run_stage2_aim2(aim2_data: dict, out_dir: str, device: torch.device, pcad_id: str = "NONE_AGRO_FALLBACK") -> dict:
    print("\n================ STAGE 2: AIM 2 FOUNDATION-DISTILLED 30 KB ARCHITECTURE ================", flush=True)
    t_stage = time.time()
    records, train_idx, val_idx = aim2_data["records"], aim2_data["train_idx"], aim2_data["val_idx"]
    amp_dtype, use_scaler = detect_amp_config(device)
    is_t4 = (amp_dtype == torch.float16)
    metrics: dict = {"amp_dtype": str(amp_dtype)}

    # 1. AgroNT-1B LoRA Tile Teacher (2 kb tiles -> 8 x 250-bp bins)
    from transformers import AutoModelForMaskedLM, AutoTokenizer
    agront_id = "InstaDeepAI/agro-nucleotide-transformer-1b"
    ag_tok = AutoTokenizer.from_pretrained(agront_id, trust_remote_code=True)
    ag_model = AutoModelForMaskedLM.from_pretrained(agront_id, trust_remote_code=True, torch_dtype=amp_dtype).to(device)
    attach_lora_to_layers(ag_model, n_top_layers=12, target_suffixes=("query", "key", "value", "dense"), r=16, alpha=32.0, dropout=0.05)
    if is_t4:
        enable_grad_ckpt_safe(ag_model)
    ag_head = TileTeacherHead(hidden_size=ag_model.config.hidden_size, dropout=0.15).to(device)
    metrics["teacher_agront_tiles"] = _train_tile_teacher(
        "AgroNT-1B-Tile", ag_tok, ag_model, ag_head, records, train_idx, device, True, amp_dtype, use_scaler,
        tile_bp=2000, n_out_bins=8, epochs=2 if is_t4 else 3, steps_per_epoch=50 if is_t4 else 90, bs=10 if is_t4 else 16,
    )
    ag_probs, ag_evo = _score_all_loci_tiles(
        "AgroNT-1B-Tile", ag_tok, ag_model, ag_head, records, device, True, amp_dtype,
        tile_bp=2000, n_out_bins=8, bs=24 if is_t4 else 48, stride_bp=10000 if is_t4 else 2000,
    )
    del ag_model, ag_head, ag_tok
    gc.collect(); torch.cuda.empty_cache()

    # 2. Skip slow unfused PlantCAD2 tile pass on T4; run full dual-teacher on A100/L4!
    if (not is_t4) and pcad_id and "PlantCAD2" in pcad_id:
        try:
            pc_tok, pc_model, _ = load_plantcad2_pure_triton(device, prefer_medium=("Medium" in pcad_id), test_backward=True)
            attach_plantcad2_lora(pc_model, n_top_layers=8, r=16, alpha=32.0, dropout=0.05)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
                _pid = pc_tok(["ACGT" * 16], return_tensors="pt")["input_ids"].to(device)
                pc_hdim = int(get_backbone_hidden(pc_model, _pid).shape[-1])
            print(f"[PlantCAD2-Tile] Probed actual hidden dim: {pc_hdim}", flush=True)
            pc_head = TileTeacherHead(hidden_size=pc_hdim, dropout=0.15).to(device)
            metrics["teacher_plantcad2_tiles"] = _train_tile_teacher(
                "PlantCAD2-Tile", pc_tok, pc_model, pc_head, records, train_idx, device, False, amp_dtype, use_scaler,
                tile_bp=1000, n_out_bins=4, epochs=2, steps_per_epoch=70 if is_t4 else 90, bs=10 if is_t4 else 16,
            )
            pc_probs, pc_evo = _score_all_loci_tiles("PlantCAD2-Tile", pc_tok, pc_model, pc_head, records, device, False, amp_dtype, tile_bp=1000, n_out_bins=4, bs=24 if is_t4 else 48)
            del pc_model, pc_head, pc_tok
            gc.collect(); torch.cuda.empty_cache()
            soft_probs = 0.55 * pc_probs + 0.45 * ag_probs
            soft_evo = 0.65 * pc_evo + 0.35 * ag_evo
            metrics["tile_teacher_mode"] = "dual_plantcad2_agront"
        except Exception as e:
            print(f"[Stage 2] PlantCAD2 tile teacher failed ({e}), using AgroNT-1B tile tracks!", flush=True)
            soft_probs, soft_evo = ag_probs, ag_evo
            metrics["tile_teacher_mode"] = "agront_only_fallback"
    else:
        soft_probs, soft_evo = ag_probs, ag_evo
        metrics["tile_teacher_mode"] = "agront_only_fallback"

    vy, vp, vty, vtp = [], [], [], []
    for li in val_idx:
        r = records[li]; nb = len(r["y_cre"])
        vy.append(r["y_cre"]); vp.append(soft_probs[li, :nb, 0])
        if (r["m_te"] > 0.5).any():
            m = r["m_te"] > 0.5; vty.append(r["y_te_cre"][m]); vtp.append(soft_probs[li, :nb, 2][m])
    metrics["teacher_blend_val_cre_auroc"] = safe_auroc(np.concatenate(vy), np.concatenate(vp))
    metrics["teacher_blend_val_te_auroc"] = safe_auroc(np.concatenate(vty), np.concatenate(vtp)) if vty else float("nan")
    print(f"[Stage 2] Teacher soft track val AUROC ({metrics['tile_teacher_mode']}): CRE={metrics['teacher_blend_val_cre_auroc']:.3f} | TE={metrics['teacher_blend_val_te_auroc']:.3f}", flush=True)

    # 3. Train Aim2FoundationDistill30kb Student (9.1M params, BN-stem + 6-layer RoPE)
    model = Aim2FoundationDistill30kb(d_model=256, n_heads=8, n_layers=6, ffn_hidden=640, bin_bp=50, dropout=0.15).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    mono_tr = [i for i in train_idx if records[i]["is_monocot"] == 1]
    dicot_tr = [i for i in train_idx if records[i]["is_monocot"] == 0]
    cre_m = [i for i in mono_tr if (records[i]["y_cre"] > 0.5).any()]
    cre_d = [i for i in dicot_tr if (records[i]["y_cre"] > 0.5).any()]
    loop_tr = [i for i in train_idx if records[i]["m_loop"] > 0.5 and (records[i]["y_loop"] > 0.5).any()]
    act_te_tr = [i for i in train_idx if ((records[i]["y_te_cre"] > 0.5) & (records[i]["m_te"] > 0.5)).any()]
    dead_te_tr = [i for i in train_idx if ((records[i]["y_te_cre"] < 0.5) & (records[i]["m_te"] > 0.5)).any()]
    loop_te_tr = [i for i in train_idx if records[i]["m_loop"] > 0.5]

    epochs_a, steps_a = (12, 90) if is_t4 else (20, 110)
    epochs_b, steps_b = (24, 40) if is_t4 else (45, 55)
    total_steps = epochs_a * steps_a + epochs_b * steps_b
    opt = torch.optim.AdamW(model.parameters(), lr=1.0e-3, weight_decay=1.5e-2)
    warmup = min(180, total_steps // 12)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda st: (st+1)/max(warmup,1) if st < warmup else 0.04 + 0.96*0.5*(1+math.cos(math.pi*(st-warmup)/max(total_steps-warmup,1))))
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    pw_c = torch.tensor([3.0], device=device); pw_d = torch.tensor([3.5], device=device)
    pw_l = torch.tensor([2.5], device=device); pw_t = torch.tensor([3.5], device=device)
    rng = np.random.default_rng(42)

    best_comp = -1.0; best_state = None; best_m = None
    total_ep = epochs_a + epochs_b
    for ep in range(1, total_ep + 1):
        is_p2 = ep > epochs_a; n_steps = steps_b if is_p2 else steps_a
        model.train(); lsum = 0.0
        for _ in range(n_steps):
            seqs, ycs, yds, yls, mls, yts, mts, tcs, tds, tts, tev, is_sh = [], [], [], [], [], [], [], [], [], [], [], []
            if not is_p2:
                n_real, n_shuf, win_b = 20 if is_t4 else 24, 8, 40
                for j in range(n_real):
                    u = rng.random()
                    if u < 0.25 and act_te_tr:
                        li = act_te_tr[int(rng.integers(len(act_te_tr)))]
                        pb = np.nonzero((records[li]["y_te_cre"] > 0.5) & (records[li]["m_te"] > 0.5))[0]; cb = int(pb[rng.integers(len(pb))]) + int(rng.integers(-6, 7))
                    elif u < 0.40 and dead_te_tr:
                        li = dead_te_tr[int(rng.integers(len(dead_te_tr)))]
                        pb = np.nonzero((records[li]["y_te_cre"] < 0.5) & (records[li]["m_te"] > 0.5))[0]; cb = int(pb[rng.integers(len(pb))]) + int(rng.integers(-6, 7))
                    elif u < 0.58 and loop_tr:
                        li = loop_tr[int(rng.integers(len(loop_tr)))]
                        pb = np.nonzero(records[li]["y_loop"] > 0.5)[0]; cb = int(pb[rng.integers(len(pb))]) + int(rng.integers(-8, 9))
                    else:
                        pool = cre_m if (j % 2 == 0) else cre_d
                        li = pool[int(rng.integers(len(pool)))]
                        pb = np.nonzero(records[li]["y_cre"] > 0.5)[0]; cb = int(pb[rng.integers(len(pb))]) + int(rng.integers(-10, 11))
                    rec = records[li]; tb = len(rec["y_cre"]); bs0 = int(np.clip(cb - win_b // 2, 0, tb - win_b)); be0 = bs0 + win_b
                    arr = rec["seq_u8"][bs0*50:be0*50]
                    yc, yd, yl, ml, yt, mt = rec["y_cre"][bs0:be0], rec["y_dark"][bs0:be0], rec["y_loop"][bs0:be0], np.full(win_b, rec["m_loop"], np.float32), rec["y_te_cre"][bs0:be0], rec["m_te"][bs0:be0]
                    tc, td, tt, ev = soft_probs[li, bs0:be0, 0], soft_probs[li, bs0:be0, 1], soft_probs[li, bs0:be0, 2], soft_evo[li, bs0:be0]
                    if rng.random() < 0.5:
                        arr = rc_u8(arr); yc, yd, yl, ml, yt, mt = yc[::-1].copy(), yd[::-1].copy(), yl[::-1].copy(), ml[::-1].copy(), yt[::-1].copy(), mt[::-1].copy()
                        tc, td, tt, ev = tc[::-1].copy(), td[::-1].copy(), tt[::-1].copy(), ev[::-1].copy()
                    seqs.append(arr); ycs.append(yc); yds.append(yd); yls.append(yl); mls.append(ml); yts.append(yt); mts.append(mt)
                    tcs.append(tc); tds.append(td); tts.append(tt); tev.append(ev); is_sh.append(0.0)
                z = np.zeros(win_b, np.float32); o = np.ones(win_b, np.float32)
                for j in range(n_shuf):
                    seqs.append(shuffle_50bp(seqs[j % n_real], rng, "mixed", 50))
                    ycs.append(z); yds.append(z); yls.append(z); mls.append(o); yts.append(z); mts.append(o); tcs.append(z); tds.append(z); tts.append(z); tev.append(z); is_sh.append(1.0)
            else:
                n_real, n_shuf = 4 if is_t4 else 6, 2
                chosen = [mono_tr[int(rng.integers(len(mono_tr)))] if j % 2 == 0 else dicot_tr[int(rng.integers(len(dicot_tr)))] for j in range(n_real)]
                if loop_te_tr and rng.random() < 0.45:
                    chosen[0] = loop_te_tr[int(rng.integers(len(loop_te_tr)))]
                for li in chosen:
                    rec = records[li]; nb = len(rec["y_cre"])
                    arr = rec["seq_u8"]
                    yc, yd, yl, yt, mt = rec["y_cre"], rec["y_dark"], rec["y_loop"], rec["y_te_cre"], rec["m_te"]
                    ml = np.full(nb, rec["m_loop"], np.float32)
                    tc, td, tt, ev = soft_probs[li, :nb, 0], soft_probs[li, :nb, 1], soft_probs[li, :nb, 2], soft_evo[li, :nb]
                    if rng.random() < 0.5:
                        arr = rc_u8(arr); yc, yd, yl, ml, yt, mt = yc[::-1].copy(), yd[::-1].copy(), yl[::-1].copy(), ml[::-1].copy(), yt[::-1].copy(), mt[::-1].copy()
                        tc, td, tt, ev = tc[::-1].copy(), td[::-1].copy(), tt[::-1].copy(), ev[::-1].copy()
                    seqs.append(arr); ycs.append(yc); yds.append(yd); yls.append(yl); mls.append(ml); yts.append(yt); mts.append(mt)
                    tcs.append(tc); tds.append(td); tts.append(tt); tev.append(ev); is_sh.append(0.0)
                nb = len(ycs[0]); z = np.zeros(nb, np.float32); o = np.ones(nb, np.float32)
                for j in range(n_shuf):
                    seqs.append(shuffle_50bp(seqs[j], rng, "mixed", 50))
                    ycs.append(z); yds.append(z); yls.append(z); mls.append(o); yts.append(z); mts.append(o); tcs.append(z); tds.append(z); tts.append(z); tev.append(z); is_sh.append(1.0)

            x = u8_to_onehot_torch(torch.from_numpy(np.stack(seqs)).to(device))
            yc_t = torch.from_numpy(np.stack(ycs)).to(device); yd_t = torch.from_numpy(np.stack(yds)).to(device)
            yl_t = torch.from_numpy(np.stack(yls)).to(device); ml_t = torch.from_numpy(np.stack(mls)).to(device)
            yt_t = torch.from_numpy(np.stack(yts)).to(device); mt_t = torch.from_numpy(np.stack(mts)).to(device)
            tc_t = torch.from_numpy(np.stack(tcs)).to(device); td_t = torch.from_numpy(np.stack(tds)).to(device)
            tt_t = torch.from_numpy(np.stack(tts)).to(device); ev_t = torch.from_numpy(np.stack(tev)).to(device)
            sh_m = torch.tensor(is_sh, device=device, dtype=torch.float32).unsqueeze(-1); real_m = 1.0 - sh_m

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                out = model(x, rc_avg=False, return_features=True)
                l_cre = F.binary_cross_entropy_with_logits(out["cre_logits"], yc_t, pos_weight=pw_c)
                l_dark = F.binary_cross_entropy_with_logits(out["dark_logits"], yd_t, pos_weight=pw_d)
                l_loop = (F.binary_cross_entropy_with_logits(out["loop_logits"], yl_t, pos_weight=pw_l, reduction="none") * ml_t).sum() / ml_t.sum().clamp(min=1.0)
                l_te = (F.binary_cross_entropy_with_logits(out["te_cre_logits"], yt_t, pos_weight=pw_t, reduction="none") * mt_t).sum() / mt_t.sum().clamp(min=1.0)
                denom = (real_m.sum() * yc_t.shape[1]).clamp(min=1.0)
                l_kd = (
                    (F.binary_cross_entropy_with_logits(out["cre_logits"], tc_t, reduction="none") * real_m).sum() / denom
                    + 0.6 * (F.binary_cross_entropy_with_logits(out["dark_logits"], td_t, reduction="none") * real_m).sum() / denom
                    + 0.8 * (F.binary_cross_entropy_with_logits(out["te_cre_logits"], tt_t, reduction="none") * real_m * mt_t).sum() / (real_m * mt_t).sum().clamp(min=1.0)
                    + 0.25 * (F.huber_loss(out["evo_cons_pred"].float(), ev_t, reduction="none") * real_m).sum() / denom
                )
                l_ft = focal_tversky_loss(out["te_cre_logits"], yt_t, mt_t * real_m)
                te_emb = out["te_emb"]; act_m = (yt_t > 0.5) & (mt_t > 0.5) & (real_m > 0.5); dead_m = (yt_t < 0.5) & (mt_t > 0.5) & (real_m > 0.5)
                l_tcon = torch.tensor(0.0, device=device)
                if act_m.any() and dead_m.any():
                    am = F.normalize(te_emb[act_m].mean(dim=0, keepdim=True), dim=-1); dm = F.normalize(te_emb[dead_m].mean(dim=0, keepdim=True), dim=-1)
                    l_tcon = F.relu((am * dm).sum() - 0.05) + 0.3 * (F.relu((te_emb[act_m] * dm).sum(dim=-1) - 0.1).mean() + F.relu((te_emb[dead_m] * am).sum(dim=-1) - 0.1).mean())
                l_lrk = pairwise_loop_ranking_loss(out["loop_rank_score"].float(), yl_t, ml_t * real_m) if is_p2 else torch.tensor(0.0, device=device)
                l_shm = sum((F.relu(out[k].float() * sh_m + 4.0) * sh_m).sum() / (sh_m.sum() * yc_t.shape[1]).clamp(min=1.0) for k in ("cre_logits", "dark_logits", "loop_logits", "te_cre_logits"))
                loss = l_cre + 0.45 * l_dark + 0.75 * l_loop + 0.75 * l_te + 0.45 * l_kd + 0.40 * l_ft + 0.25 * l_tcon + 0.45 * l_lrk + 0.20 * l_shm
            scaler.scale(loss).backward()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            lsum += float(loss.item())

        if ep in (1, 8, epochs_a, epochs_a + 10, epochs_a + 20, epochs_a + 30, total_ep):
            m = eval_aim2_v10(model, records, val_idx, device)
            ph = "P2-30kb" if is_p2 else "P1-2kb "
            min_d = min(m["cre_pos_shuf_drop_mono_perm"], m["cre_pos_shuf_drop_dicot_perm"], m["cre_pos_shuf_drop_within"])
            comp = 0.30*(0 if math.isnan(m["cre_auroc"]) else m["cre_auroc"]) + 0.15*(0 if math.isnan(m["cre_prauc"]) else m["cre_prauc"]) + 0.20*(0 if math.isnan(m["loop_auroc"]) else m["loop_auroc"]) + 0.25*(0 if math.isnan(m["te_cre_auroc"]) else m["te_cre_auroc"]) + 0.15*min(max(min_d,0),0.9)
            print(f"  [{ph} Ep {ep:02d}/{total_ep}] loss={lsum/n_steps:.4f} | CRE={m['cre_auroc']:.3f} PR={m['cre_prauc']:.3f} F1={m['cre_best_f1']:.3f} | Loop={m['loop_auroc']:.3f} FE20={m['loop_fe20']:.2f}x | TE={m['te_cre_auroc']:.3f} PR={m['te_cre_prauc']:.3f} | Shuf m={m['cre_pos_shuf_drop_mono_perm']:.2f} d={m['cre_pos_shuf_drop_dicot_perm']:.2f}", flush=True)
            if comp > best_comp:
                best_comp = comp; best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}; best_m = m

    model.load_state_dict(best_state)
    best_m["n_params"] = n_params; best_m["train_seconds"] = round(time.time() - t_stage, 1)
    best_m["tile_teacher_mode"] = metrics["tile_teacher_mode"]
    best_m["teacher_blend_val_cre_auroc"] = metrics["teacher_blend_val_cre_auroc"]
    best_m["teacher_blend_val_te_auroc"] = metrics["teacher_blend_val_te_auroc"]
    best_m["split_summary"] = aim2_data["split_summary"]
    ckpt_path = os.path.join(out_dir, "aim2_v10_distill_30kb.pt")
    save_aim2(model, ckpt_path, metadata={"metrics": best_m, "model": "Aim2FoundationDistill30kb"})
    best_m["file_bytes"] = os.path.getsize(ckpt_path); best_m["sha256"] = sha256_file(ckpt_path)
    metrics["student_aim2_v10"] = best_m
    print(f"[Stage 2] SAVED {ckpt_path} ({best_m['file_bytes']/1e6:.2f} MB) in {best_m['train_seconds']}s", flush=True)
    del model; gc.collect(); torch.cuda.empty_cache()
    return metrics
