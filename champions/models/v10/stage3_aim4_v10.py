"""Stage 3 (Aim 4 S3-v10): T4/L4/A100-Safe Live AgroNT-1B + Pure-PyTorch LoRA Engine."""
from __future__ import annotations

import gc
import os
import time
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import accuracy_score, f1_score

from aim4_v10_agront_model import (
    Aim4AgroNTPairHeads,
    attach_lora_to_layers,
    merge_lora_state_into_model,
    revcomp,
    save_lora_checkpoint,
)
from common_v10 import (
    detect_amp_config,
    enable_grad_ckpt_safe,
    flank_shuffle_pair_u8,
    get_backbone_hidden,
    load_2bit_dict,
    rc_u8,
    safe_auroc,
    safe_spearman,
    sha256_file,
    u8_to_str,
)


def _crop_512_u8(arr: np.ndarray, center: int) -> np.ndarray:
    s = max(0, center - 256); e = s + 512
    if e > len(arr): e = len(arr); s = max(0, e - 512)
    out = arr[s:e]
    return np.pad(out, (0, 512 - len(out)), constant_values=4).copy() if len(out) < 512 else out.copy()


def _kmer_vec(arr: np.ndarray) -> np.ndarray:
    mid = len(arr) // 2; sub = arr[max(0, mid - 3000) : min(len(arr), mid + 3000)]
    valid = (sub[:-4] < 4) & (sub[1:-3] < 4) & (sub[2:-2] < 4) & (sub[3:-1] < 4) & (sub[4:] < 4)
    codes = sub[:-4][valid].astype(np.int32)*256 + sub[1:-3][valid].astype(np.int32)*64 + sub[2:-2][valid].astype(np.int32)*16 + sub[3:-1][valid].astype(np.int32)*4 + sub[4:][valid].astype(np.int32)
    vec = np.bincount(codes, minlength=1024).astype(np.float32)
    return vec / max(np.linalg.norm(vec), 1e-6)


def load_aim4_pairs_and_folds(data_root: str, n_folds: int = 5, seed: int = 42) -> dict:
    a4 = os.path.join(data_root, "aim4")
    loci = pd.read_parquet(os.path.join(a4, "gazing_loci.parquet"))
    lbl = pd.read_parquet(os.path.join(a4, "gazing_train_labels.parquet"))
    exons = pd.read_parquet(os.path.join(a4, "gazing_exons.parquet"))
    fa_u8 = load_2bit_dict(a4, "gazing_2bit.npz")
    lbl_g = {k: g for k, g in lbl.groupby("locus_id")}
    ex_g = {k: g[["rel_start_bp", "rel_end_bp"]].values for k, g in exons.groupby("locus_id")}
    dz_map = {"LOCKED": 0, "PARTIAL": 1, "RELAXED": 2}
    rng = np.random.default_rng(seed)
    lids, kvecs, pairs = [], [], []
    for row in loci.itertuples():
        lid = row.locus_id; arr = fa_u8.get(lid); g = lbl_g.get(lid)
        if arr is None or len(arr) < 1000 or g is None or len(g) == 0: continue
        dz_cls = dz_map.get(g["dosage_zone"].value_counts().index[0], 1)
        lids.append(lid); kvecs.append(_kmer_vec(arr))
        ex_arr = ex_g.get(lid); cre_ivs = []
        for r in g.itertuples():
            sb, eb = int(r.rel_start_bp), int(r.rel_end_bp); cre_ivs.append((sb, eb))
            ref_512 = _crop_512_u8(arr, (sb + eb) // 2)
            dh = int(np.clip((eb - sb) // 6, 18, 45)); alt_512 = ref_512.copy()
            fl = 12 if rng.random() < 0.5 else (512 - 12 - 2 * dh)
            alt_512[256 - dh : 256 + dh] = ref_512[fl : fl + 2 * dh]
            pairs.append({"locus_id": lid, "ref_u8": ref_512, "alt_u8": alt_512, "zone": dz_cls, "effect_mag": 1.0, "direction": -1.0, "edit_half": dh})
        for _ in range(min(3, max(1, len(cre_ivs) // 2))):
            for _t in range(25):
                cb = int(rng.integers(500, len(arr) - 500))
                if any(cb > s - 400 and cb < e + 400 for s, e in cre_ivs): continue
                if ex_arr is not None and any(cb > s - 200 and cb < e + 200 for s, e in ex_arr): continue
                ref_512 = _crop_512_u8(arr, cb); dh = int(rng.integers(18, 46)); alt_512 = ref_512.copy()
                fl = 12 if rng.random() < 0.5 else (512 - 12 - 2 * dh)
                alt_512[256 - dh : 256 + dh] = ref_512[fl : fl + 2 * dh]
                pairs.append({"locus_id": lid, "ref_u8": ref_512, "alt_u8": alt_512, "zone": dz_cls, "effect_mag": 0.0, "direction": 0.0, "edit_half": dh})
                break

    X = np.stack(kvecs); n_fams = min(40, len(lids))
    clust = AgglomerativeClustering(n_clusters=n_fams, linkage="ward").fit_predict(X)
    f2l: Dict[int, List[str]] = {}
    for lid, fid in zip(lids, clust): f2l.setdefault(int(fid), []).append(lid)
    fsz = [0] * n_folds; l2f: Dict[str, int] = {}
    for _, flids in sorted(f2l.items(), key=lambda kv: -len(kv[1])):
        tgt = int(np.argmin(fsz))
        for lid in flids: l2f[lid] = tgt
        fsz[tgt] += len(flids)
    for p in pairs: p["fold"] = l2f[p["locus_id"]]
    print(f"[Aim4 Data] {len(lids)} loci -> {n_fams} k-mer families -> {n_folds} folds {fsz} | {len(pairs)} pairs", flush=True)
    return {"pairs": pairs, "n_loci": len(lids), "n_families": n_fams, "fold_sizes": fsz}


def _train_one_fold(tok, model_id, base_state_cpu, pairs, tr_idx, va_idx, aim3_data, device, amp_dtype, use_scaler, epochs=3, steps_per_epoch=40, grad_accum=2, lr_lora=2e-4, seed=42, save_final_path: Optional[str] = None):
    from transformers import AutoModelForMaskedLM
    rng = np.random.default_rng(seed)
    is_t4 = (amp_dtype == torch.float16)

    model = AutoModelForMaskedLM.from_pretrained(model_id, trust_remote_code=True, torch_dtype=amp_dtype)
    model.load_state_dict({k: v.to(amp_dtype) for k, v in base_state_cpu.items()}, strict=True)
    model.to(device)
    lora_cfg = {"r": 16, "alpha": 32.0, "dropout": 0.05, "n_top_layers": 16, "target_suffixes": ["query", "key", "value", "dense"]}
    attach_lora_to_layers(model, n_top_layers=16, target_suffixes=("query", "key", "value", "dense"), r=16, alpha=32.0, dropout=0.05)
    if is_t4:
        enable_grad_ckpt_safe(model)
    heads = Aim4AgroNTPairHeads(hidden_size=model.config.hidden_size, proj_dim=256, dropout=0.20).to(device)

    lora_p = [p for p in model.parameters() if p.requires_grad]
    head_p = list(heads.parameters())
    opt = torch.optim.AdamW([{"params": lora_p, "lr": lr_lora, "weight_decay": 1.5e-2}, {"params": head_p, "lr": 1e-3, "weight_decay": 2.5e-2}])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_per_epoch, eta_min=lr_lora * 0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    mz_all, mz_tr = aim3_data["maize"][0], aim3_data["maize"][1]
    ri_all, ri_tr = aim3_data["rice"][0], aim3_data["rice"][1]
    at_all, at_tr = aim3_data["ath"][0], aim3_data["ath"][1]

    def _run(r_s, a_s):
        er = tok(r_s, return_tensors="pt", padding=True, truncation=True, max_length=512)
        ea = tok(a_s, return_tensors="pt", padding=True, truncation=True, max_length=512)
        ir, mr = er["input_ids"].to(device, non_blocking=True), er["attention_mask"].to(device, non_blocking=True)
        ia, ma = ea["input_ids"].to(device, non_blocking=True), ea["attention_mask"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            hr = get_backbone_hidden(model, ir, mr); ha = get_backbone_hidden(model, ia, ma)
            zr, gr, _ = heads.pool_hidden(hr, mr); za, ga, _ = heads.pool_hidden(ha, ma)
            return heads.forward_from_embeddings(zr, za, gr, ga)

    zc = np.bincount([pairs[i]["zone"] for i in tr_idx], minlength=3).astype(np.float32)
    zw = torch.from_numpy(zc.sum() / np.maximum(zc * 3.0, 1.0)).to(device)
    bs_p = 8 if is_t4 else 16; bs_sh = 2 if is_t4 else 4; bs_ax = 4 if is_t4 else 8

    for _ep in range(1, epochs + 1):
        model.train(); heads.train()
        for _ in range(steps_per_epoch):
            opt.zero_grad(set_to_none=True)
            for _ac in range(grad_accum):
                sel = rng.choice(tr_idx, size=bs_p, replace=True)
                rs, as_, zs_, ms_, ds_, shr, sha = [], [], [], [], [], [], []
                for j, idx in enumerate(sel):
                    p = pairs[int(idx)]; ru, au, d = p["ref_u8"].copy(), p["alt_u8"].copy(), float(p["direction"])
                    if rng.random() < 0.5: ru, au = rc_u8(ru), rc_u8(au)
                    if rng.random() < 0.5: ru, au = au, ru; d = -d
                    rs.append(u8_to_str(ru)); as_.append(u8_to_str(au)); zs_.append(p["zone"]); ms_.append(p["effect_mag"]); ds_.append(d)
                    if j < bs_sh:
                        sr, sa = flank_shuffle_pair_u8(ru, au, 256, p["edit_half"] + 2, rng, "mixed", 50)
                        shr.append(u8_to_str(sr)); sha.append(u8_to_str(sa))
                axr, axa, axy = [], [], []
                for ds, tr, k in ((mz_all, mz_tr, bs_ax // 2), (ri_all, ri_tr, bs_ax // 4), (at_all, at_tr, bs_ax - bs_ax // 2 - bs_ax // 4)):
                    for ai in rng.choice(tr, size=max(1, k), replace=True):
                        ru, au = _crop_512_u8(ds["ref_u8"][ai], 1000), _crop_512_u8(ds["alt_u8"][ai], 1000)
                        sg = 1.0 if ds["sign"][ai] > 0 else 0.0
                        if rng.random() < 0.5: ru, au = rc_u8(ru), rc_u8(au)
                        if rng.random() < 0.5: ru, au = au, ru; sg = 1.0 - sg
                        axr.append(u8_to_str(ru)); axa.append(u8_to_str(au)); axy.append(sg)
                o = _run(rs + shr + axr, as_ + sha + axa)
                n1, n2 = bs_p, bs_p + bs_sh
                zy = torch.tensor(zs_, device=device, dtype=torch.long)
                my = torch.tensor(ms_, device=device, dtype=torch.float32)
                dy = torch.tensor(ds_, device=device, dtype=torch.float32)
                avy = torch.tensor(axy, device=device, dtype=torch.float32)
                l_sh_kl = F.kl_div(F.log_softmax(o["zone_3class_logits"][n1:n2].float(), dim=-1), torch.full((bs_sh, 3), 1/3, device=device), reduction="batchmean")
                loss = (
                    F.cross_entropy(o["zone_3class_logits"][:n1].float(), zy, weight=zw.float(), label_smoothing=0.05)
                    + F.binary_cross_entropy_with_logits(o["effect_magnitude_logit"][:n1].float(), my)
                    + 0.5 * F.huber_loss(o["edit_direction_logit"][:n1].float(), dy, delta=0.5)
                    + 0.65 * F.binary_cross_entropy_with_logits(o["aux_vep_logit"][n2:].float() * 2.0, avy)
                    + 0.60 * l_sh_kl
                    + 0.80 * F.binary_cross_entropy_with_logits(o["effect_magnitude_logit"][n1:n2].float(), torch.zeros(bs_sh, device=device))
                    + 0.60 * (o["edit_direction_logit"][n1:n2].float() ** 2).mean()
                ) / grad_accum
                scaler.scale(loss).backward()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(lora_p + head_p, 1.0)
            scaler.step(opt); scaler.update(); sched.step()

    out_m = {}
    if va_idx is not None:
        model.eval(); heads.eval(); rng_e = np.random.default_rng(777 + seed)
        zt, zp, mt, mp, ms_ = [], [], [], [], []
        with torch.no_grad():
            for s in range(0, len(va_idx), 24):
                sub = [pairs[k] for k in va_idx[s:s+24]]
                rs = [u8_to_str(p["ref_u8"]) for p in sub]; as_ = [u8_to_str(p["alt_u8"]) for p in sub]
                of = _run(rs, as_); or_ = _run([revcomp(x) for x in rs], [revcomp(x) for x in as_])
                srs, sas = [], []
                for p in sub:
                    sr, sa = flank_shuffle_pair_u8(p["ref_u8"], p["alt_u8"], 256, p["edit_half"] + 2, rng_e, "mixed", 50)
                    srs.append(u8_to_str(sr)); sas.append(u8_to_str(sa))
                osh = _run(srs, sas)
                zt.extend([p["zone"] for p in sub]); zp.extend((0.5*(of["zone_3class_logits"]+or_["zone_3class_logits"])).argmax(-1).cpu().numpy().tolist())
                mt.extend([p["effect_mag"] for p in sub]); mp.extend(torch.sigmoid(0.5*(of["effect_magnitude_logit"]+or_["effect_magnitude_logit"])).cpu().numpy().tolist())
                ms_.extend(torch.sigmoid(osh["effect_magnitude_logit"]).cpu().numpy().tolist())
        mta, mpa, msa = np.array(mt), np.array(mp), np.array(ms_); pm = mta > 0.5
        out_m = {
            "zone_acc": float(accuracy_score(zt, zp)), "macro_f1": float(f1_score(zt, zp, average="macro", zero_division=0)),
            "effect_auroc": safe_auroc(mta.astype(int), mpa), "shuf_rank_shift": float(1.0 - abs(safe_spearman(mpa, msa))),
            "effect_pos_shuf_drop": float((mpa[pm].mean() - msa[pm].mean()) / max(mpa[pm].mean(), 1e-6)) if pm.any() else 0.0,
            "n_val_pairs": len(va_idx),
        }

    if save_final_path is not None:
        model.eval(); heads.eval()
        tr_ = [u8_to_str(pairs[i]["ref_u8"]) for i in range(min(8, len(pairs)))]
        ta_ = [u8_to_str(pairs[i]["alt_u8"]) for i in range(min(8, len(pairs)))]
        with torch.no_grad():
            ref_l = _run(tr_, ta_)["effect_magnitude_logit"].float().cpu().numpy()
        save_lora_checkpoint(model, heads, save_final_path, lora_config=lora_cfg, metadata={"model": "Aim4AgroNTLora"})
        m_mer = AutoModelForMaskedLM.from_pretrained(model_id, trust_remote_code=True, torch_dtype=torch.float16)
        m_mer.load_state_dict({k: v.half() for k, v in base_state_cpu.items()}, strict=True)
        ckpt = torch.load(save_final_path, map_location="cpu", weights_only=False)
        merge_lora_state_into_model(m_mer, ckpt["lora_state_dict"], r=16, alpha=32.0)
        m_mer.to(device=device, dtype=torch.float16).eval()
        with torch.no_grad():
            er = tok(tr_, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
            ea = tok(ta_, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
            zr, gr, _ = heads.pool_hidden(get_backbone_hidden(m_mer, er["input_ids"], er["attention_mask"]), er["attention_mask"])
            za, ga, _ = heads.pool_hidden(get_backbone_hidden(m_mer, ea["input_ids"], ea["attention_mask"]), ea["attention_mask"])
            mer_l = heads.forward_from_embeddings(zr, za, gr, ga)["effect_magnitude_logit"].float().cpu().numpy()
        diff = float(np.max(np.abs(ref_l - mer_l)))
        out_m["merged_vs_unmerged_max_diff"] = diff
        print(f"  [Aim4 Merge Parity] max_abs_diff={diff:.5f}", flush=True)
        del m_mer

    del model, heads, opt; gc.collect(); torch.cuda.empty_cache()
    return out_m


def run_stage3_aim4(data_root: str, aim3_data: dict, out_dir: str, device: torch.device) -> dict:
    print("\n================ STAGE 3: AIM 4 LIVE AGRONT-1B + LORA (5-FOLD LOFO CV) ================", flush=True)
    t_stage = time.time()
    amp_dtype, use_scaler = detect_amp_config(device)
    is_t4 = (amp_dtype == torch.float16)
    d4 = load_aim4_pairs_and_folds(data_root, n_folds=5, seed=42)
    pairs = d4["pairs"]

    from transformers import AutoModelForMaskedLM, AutoTokenizer
    model_id = "InstaDeepAI/agro-nucleotide-transformer-1b"
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    base_tmp = AutoModelForMaskedLM.from_pretrained(model_id, trust_remote_code=True, torch_dtype=amp_dtype)
    base_state_cpu = {k: v.detach().cpu().clone() for k, v in base_tmp.state_dict().items()}
    del base_tmp; gc.collect()

    fold_m = []
    for f in range(5):
        tr_idx = [i for i, p in enumerate(pairs) if p["fold"] != f]
        va_idx = [i for i, p in enumerate(pairs) if p["fold"] == f]
        fm = _train_one_fold(
            tok, model_id, base_state_cpu, pairs, tr_idx, va_idx, aim3_data, device, amp_dtype, use_scaler,
            epochs=3 if is_t4 else 4, steps_per_epoch=22 if is_t4 else 50, grad_accum=2 if is_t4 else 1, lr_lora=2e-4, seed=100 + f,
        )
        fold_m.append(fm)
        print(f"  [LOFO Fold {f}] acc={fm['zone_acc']:.3f} f1={fm['macro_f1']:.3f} eff_auc={fm['effect_auroc']:.3f} shuf_shift={fm['shuf_rank_shift']:.3f} drop={fm['effect_pos_shuf_drop']:.3f}", flush=True)

    cv = {f"{k}_{fn}": float(getattr(np, fn)([m[k] for m in fold_m if not np.isnan(m[k])])) for k in ("zone_acc", "macro_f1", "effect_auroc", "shuf_rank_shift", "effect_pos_shuf_drop") for fn in ("mean", "std")}
    print(f"[Stage 3] 5-Fold LOFO CV: acc={cv['zone_acc_mean']:.3f}+-{cv['zone_acc_std']:.3f} f1={cv['macro_f1_mean']:.3f} eff_auc={cv['effect_auroc_mean']:.3f} shuf_shift={cv['shuf_rank_shift_mean']:.3f}", flush=True)

    ckpt_path = os.path.join(out_dir, "aim4_v10_agront_lora.pt")
    final_m = _train_one_fold(
        tok, model_id, base_state_cpu, pairs, list(range(len(pairs))), None, aim3_data, device, amp_dtype, use_scaler,
        epochs=4, steps_per_epoch=28 if is_t4 else 50, grad_accum=2 if is_t4 else 1, lr_lora=2e-4, seed=42, save_final_path=ckpt_path,
    )
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ckpt["metadata"] = {
        "model": "Aim4AgroNTLora", "base_model_id": model_id,
        "dataset_note": "Strictly train_public (200 gazing loci, 5-fold k-mer family LOFO CV) + Aim 3 train_public VEP auxiliary transfer. Zero wet-lab blind CRISPR alleles used.",
        "lofo_cv_summary": cv, "lofo_folds": fold_m, "final_parity": final_m,
    }
    torch.save(ckpt, ckpt_path)
    del base_state_cpu; gc.collect()
    fb = os.path.getsize(ckpt_path)
    print(f"[Stage 3] SAVED {ckpt_path} ({fb/1e6:.2f} MB) in {round(time.time()-t_stage,1)}s", flush=True)
    return {
        "lofo_cv_summary": cv, "lofo_folds": fold_m,
        "final_merge_parity_max_diff": final_m.get("merged_vs_unmerged_max_diff"),
        "n_loci": d4["n_loci"], "n_families": d4["n_families"], "n_pairs": len(pairs),
        "train_seconds": round(time.time() - t_stage, 1), "file_bytes": fb, "sha256": sha256_file(ckpt_path),
    }
