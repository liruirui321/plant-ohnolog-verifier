"""Stage 1 (Aim 3 S3-v10 Fast T4): Dual-Foundation Zero-Shot Distillation (AgroNT-1B + PlantCAD2-Small).

Streamlined for rock-solid <18 min execution on T4 (zero wasted 18-min LoRA teacher re-scoring):
  1. AgroNT-1B 6-mer Masked-LM ZS LLR: ~20,000 balanced 4-species + Aim 3 SNPs (~5.7 min @ 58 SNP/s).
  2. PlantCAD2-Small exact 1-bp Masked-LM ZS LLR: 4,800 prioritized sites @ 256bp (~4.5 min @ 17.6 SNP/s).
  3. Aim3FoundationDistillRoPE (10.6M, 2001bp, strict-odd swap_res==0):
     Phase 1 distillation (6 ep x 100 steps, bs=64) -> Phase 2 split-backward supervised FT (12 ep x 70 steps).
"""
from __future__ import annotations

import gc
import math
import os
import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from aim3_v10_model import Aim3FoundationDistillRoPE, save_checkpoint as save_aim3
from common_v10 import (
    detect_amp_config,
    flank_shuffle_pair_u8,
    load_plantcad2_pure_triton,
    rc_u8,
    safe_auroc,
    safe_corr,
    safe_pearson,
    safe_spearman,
    sha256_file,
    u8_to_onehot_torch,
    u8_to_str,
)


def _sample_snps(aim2_data: dict, aim3_data: dict, per_sp: int = 3000, max_maize: int = 5200, seed: int = 2026) -> dict:
    rng = np.random.default_rng(seed)
    records = aim2_data["records"]; val_set = set(aim2_data["val_idx"])
    by_sp: Dict[str, List[int]] = {}
    for i, r in enumerate(records): by_sp.setdefault(r["species"], []).append(i)
    refs, alts, sp_a, reg_a, val_a = [], [], [], [], []
    for sp in sorted(by_sp.keys()):
        sp_idxs = by_sp[sp]
        for reg_code, frac in ((2, 0.25), (3, 0.20), (4, 0.15), (1, 0.15), (0, 0.25)):
            cnt = int(per_sp * frac)
            cands = []
            for li in sp_idxs:
                r = records[li]
                if reg_code == 2 and (r["y_cre"] > 0.5).any(): cands.append(li)
                elif reg_code == 3 and (r["y_dark"] > 0.5).any(): cands.append(li)
                elif reg_code == 4 and ((r["y_te_cre"] > 0.5) & (r["m_te"] > 0.5)).any(): cands.append(li)
                elif reg_code in (0, 1): cands.append(li)
            if not cands: cands = sp_idxs
            for _ in range(cnt):
                li = cands[int(rng.integers(len(cands)))]; r = records[li]; seq = r["seq_u8"]; L = len(seq)
                if reg_code == 2 and (r["y_cre"] > 0.5).any():
                    bins = np.nonzero(r["y_cre"] > 0.5)[0]; bp = int(bins[rng.integers(len(bins))])*50 + int(rng.integers(50))
                elif reg_code == 3 and (r["y_dark"] > 0.5).any():
                    bins = np.nonzero(r["y_dark"] > 0.5)[0]; bp = int(bins[rng.integers(len(bins))])*50 + int(rng.integers(50))
                elif reg_code == 4 and ((r["y_te_cre"] > 0.5) & (r["m_te"] > 0.5)).any():
                    bins = np.nonzero((r["y_te_cre"] > 0.5) & (r["m_te"] > 0.5))[0]; bp = int(bins[rng.integers(len(bins))])*50 + int(rng.integers(50))
                elif reg_code == 1:
                    bp = int(np.clip(r["tss_rel_bp"] + int(rng.integers(-2000, 2001)), 1005, L - 1005))
                else:
                    bp = int(rng.integers(1005, max(1006, L - 1005)))
                bp = int(np.clip(bp, 1000, L - 1001)); rb = int(seq[bp])
                if rb >= 4: continue
                ab = int((rb + 1 + int(rng.integers(3))) % 4); win = seq[bp - 1000 : bp + 1001].copy()
                if len(win) != 2001: continue
                refs.append(win); alts.append(ab); sp_a.append(sp); reg_a.append(reg_code); val_a.append(1 if li in val_set else 0)

    for cname, tup in (("maize", aim3_data["maize"]), ("monocot_rice", aim3_data["rice"]), ("dicot_arabidopsis", aim3_data["ath"])):
        ds, tr_idx = tup[0], tup[1]; tr_set = set(int(x) for x in tr_idx); seen = set(); buf = []
        for i in range(len(ds["ref_u8"])):
            k = (str(ds["chrom"][i]), int(ds["pos_bp"][i]), int(ds["ref_u8"][i, 1000]), int(ds["alt_u8"][i, 1000]))
            if k in seen or ds["ref_u8"][i, 1000] >= 4 or ds["alt_u8"][i, 1000] >= 4: continue
            seen.add(k); buf.append(i)
        if cname == "maize" and len(buf) > max_maize:
            # Always keep all val chr7 unique + sample train to max_maize
            v_b = [i for i in buf if i not in tr_set]; t_b = [i for i in buf if i in tr_set]
            keep_t = rng.choice(t_b, size=max(0, max_maize - len(v_b)), replace=False).tolist()
            buf = v_b + keep_t
        for i in buf:
            refs.append(ds["ref_u8"][i].copy()); alts.append(int(ds["alt_u8"][i, 1000]))
            sp_a.append(f"aim3_{cname}"); reg_a.append(5); val_a.append(0 if i in tr_set else 1)
    return {"ref_u8": np.stack(refs), "alt_base": np.array(alts, np.uint8), "species": np.array(sp_a, object), "region": np.array(reg_a, np.int8), "is_val": np.array(val_a, np.int8)}


@torch.no_grad()
def _score_agront_zs(tok, model, ref_u8, alt_base, device, amp_dtype, bs=128):
    model.eval(); n = len(ref_u8); mask_id = tok.mask_token_id; _CH = np.array(["A","C","G","T","N"])
    llr = np.zeros(n, np.float32); ent = np.zeros(n, np.float32); pdiff = np.zeros(n, np.float32); t0 = time.time()
    print(f"[AgroNT-1B ZS] Scoring {n:,} SNPs...", flush=True)
    for s in range(0, n, bs):
        e = min(n, s + bs); br = ref_u8[s:e, 745:1255]; r_strs = [u8_to_str(x) for x in br]
        rt, at = [], []
        for j in range(e - s):
            rk = r_strs[j][252:258]; ak = rk[:3] + _CH[int(alt_base[s+j])] + rk[4:]
            rt.append(tok.convert_tokens_to_ids(rk)); at.append(tok.convert_tokens_to_ids(ak))
        enc = tok(r_strs, return_tensors="pt", padding=True, truncation=True, max_length=96)
        ids = enc["input_ids"].to(device); mask = enc["attention_mask"].to(device); ids[:, 43] = mask_id
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            lc = model(input_ids=ids, attention_mask=mask).logits[:, 43, :].float()
        lc = torch.nan_to_num(lc, 0.0, 30.0, -30.0)
        lp = torch.log_softmax(lc, -1); pr = torch.softmax(lc, -1)
        rtt = torch.tensor(rt, device=device).clamp(0, lc.shape[-1]-1); att = torch.tensor(at, device=device).clamp(0, lc.shape[-1]-1)
        llr[s:e] = (lp.gather(1, att.unsqueeze(1)) - lp.gather(1, rtt.unsqueeze(1))).squeeze(1).cpu().numpy()
        pdiff[s:e] = (pr.gather(1, att.unsqueeze(1)) - pr.gather(1, rtt.unsqueeze(1))).squeeze(1).cpu().numpy()
        ent[s:e] = (-(pr * torch.log2(pr.clamp(min=1e-9))).sum(-1)).cpu().numpy()
        if ((s // bs) % 40 == 0) or e == n:
            print(f"  [AgroNT-1B ZS] {e:,}/{n:,} ({time.time()-t0:.1f}s, {e/max(time.time()-t0,1e-3):.1f} SNP/s)", flush=True)
    return {"llr": llr, "entropy": ent, "prob_diff": pdiff}


@torch.no_grad()
def _score_pcad2_256(tok, model, ref_u8, alt_base, idx, device, amp_dtype, bs=64):
    model.eval(); m = len(idx); mask_id = tok.mask_token_id
    b_ids = {b: tok.encode(b, add_special_tokens=False)[0] for b in "ACGT"}
    acgt = torch.tensor([b_ids["A"], b_ids["C"], b_ids["G"], b_ids["T"]], device=device)
    s_seq = u8_to_str(ref_u8[idx[0], 872:1128]); s_ids = tok.encode(s_seq, add_special_tokens=True)
    off = 1 if len(s_ids) > 256 and s_ids[0] != b_ids.get(s_seq[0], -1) else 0; c_pos = 128 + off
    u8_tok = np.array([b_ids["A"], b_ids["C"], b_ids["G"], b_ids["T"], tok.unk_token_id or mask_id], np.int64)
    cls_id = tok.cls_token_id or 0; sep_id = tok.sep_token_id
    has_sep = len(s_ids) == 256 + off + 1 and sep_id is not None and s_ids[-1] == sep_id
    llr = np.zeros(m, np.float32); t0 = time.time()
    print(f"[PlantCAD2-Small 1-bp ZS] Scoring {m:,} sites (256bp)...", flush=True)
    for s in range(0, m, bs):
        e = min(m, s + bs); ii = idx[s:e]; u = ref_u8[ii, 872:1128]
        parts = ([np.full((len(u),1), cls_id, np.int64)] if off == 1 else []) + [u8_tok[u]] + ([np.full((len(u),1), sep_id, np.int64)] if has_sep else [])
        ids = torch.from_numpy(np.concatenate(parts, 1)).to(device); ids[:, c_pos] = mask_id
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            lc = model(input_ids=ids).logits[:, c_pos, :].float()
        lc = torch.nan_to_num(lc, 0.0, 30.0, -30.0); lp = torch.log_softmax(lc, -1)
        rt = acgt[torch.from_numpy(u[:, 128].astype(np.int64)).to(device).clamp(0,3)]
        at = acgt[torch.from_numpy(alt_base[ii].astype(np.int64)).to(device).clamp(0,3)]
        llr[s:e] = (lp.gather(1, at.unsqueeze(1)) - lp.gather(1, rt.unsqueeze(1))).squeeze(1).cpu().numpy()
        if ((s // bs) % 25 == 0) or e == m:
            print(f"  [PlantCAD2 ZS] {e:,}/{m:,} ({time.time()-t0:.1f}s, {e/max(time.time()-t0,1e-3):.1f} SNP/s)", flush=True)
    return llr


@torch.no_grad()
def eval_aim3_student_split(model, ds, idx, device, head_key="signed_score", seed=999, bs=64):
    model.eval(); rng = np.random.default_rng(seed)
    ref_s, alt_s = ds["ref_u8"][idx], ds["alt_u8"][idx]
    beta = ds["beta"][idx]; sign_y = (ds["sign"][idx] > 0).astype(int); strong_y = ds["strong"][idx].astype(int)
    n = len(idx); srp, sap, srw, saw = np.empty_like(ref_s), np.empty_like(alt_s), np.empty_like(ref_s), np.empty_like(alt_s)
    for i in range(n):
        srp[i], sap[i] = flank_shuffle_pair_u8(ref_s[i], alt_s[i], 1000, 2, rng, "permute", 50)
        srw[i], saw[i] = flank_shuffle_pair_u8(ref_s[i], alt_s[i], 1000, 2, rng, "within", 50)
    def _run(ra, aa):
        el, sl, gl = [], [], []
        for s in range(0, len(ra), bs):
            o = model(u8_to_onehot_torch(torch.from_numpy(ra[s:s+bs]).to(device)), u8_to_onehot_torch(torch.from_numpy(aa[s:s+bs]).to(device)), rc_avg=True, return_aux=True)
            el.append(o[head_key].float().cpu().numpy()); sl.append(torch.sigmoid(o["strong_logit"]).float().cpu().numpy()); gl.append(o["flank_gate"].float().cpu().numpy())
        return np.concatenate(el), np.concatenate(sl), np.concatenate(gl)
    eff, strp, gc_ = _run(ref_s, alt_s); eff_sw, _, _ = _run(alt_s, ref_s)
    eff_p, _, gp = _run(srp, sap); eff_w, _, gw = _run(srw, saw); ma = float(np.mean(np.abs(eff)))
    return {
        "n": int(n), "signed_auroc": safe_auroc(sign_y, eff), "beta_spearman": safe_spearman(beta, eff),
        "strong_auroc": safe_auroc(strong_y, strp), "swap_antisymmetry_corr": safe_corr(eff, -eff_sw),
        "max_swap_residual": float(np.max(np.abs(eff + eff_sw))),
        "flank_shuffle_collapse_permute": 1.0 - float(np.mean(np.abs(eff_p))) / max(ma, 1e-8),
        "flank_shuffle_collapse_within": 1.0 - float(np.mean(np.abs(eff_w))) / max(ma, 1e-8),
        "flank_gate_clean": float(gc_.mean()), "flank_gate_shuf": float(0.5 * (gp.mean() + gw.mean())),
    }


def run_stage1_aim3(aim2_data: dict, aim3_data: dict, out_dir: str, device: torch.device, work_dir: str = "/content/s3v10_cache") -> Tuple[dict, str]:
    print("\n================ STAGE 1: AIM 3 FAST DUAL-FOUNDATION DISTILLATION ================", flush=True)
    os.makedirs(work_dir, exist_ok=True); t_stage = time.time()
    amp_dtype, use_scaler = detect_amp_config(device); is_t4 = (amp_dtype == torch.float16)
    synth = _sample_snps(aim2_data, aim3_data, per_sp=3000 if is_t4 else 20000, max_maize=5200 if is_t4 else 10000, seed=2026)
    n_synth = len(synth["ref_u8"]); metrics: dict = {"amp_dtype": str(amp_dtype), "n_synth_snps": int(n_synth)}
    print(f"[Stage 1] Total SNPs: {n_synth:,}", flush=True)

    # 1. AgroNT-1B ZS
    from transformers import AutoModelForMaskedLM, AutoTokenizer
    ag_id = "InstaDeepAI/agro-nucleotide-transformer-1b"
    ag_tok = AutoTokenizer.from_pretrained(ag_id, trust_remote_code=True)
    ag_model = AutoModelForMaskedLM.from_pretrained(ag_id, trust_remote_code=True, torch_dtype=amp_dtype).to(device)
    ag_zs = _score_agront_zs(ag_tok, ag_model, synth["ref_u8"], synth["alt_base"], device, amp_dtype, bs=128)
    del ag_model, ag_tok; gc.collect(); torch.cuda.empty_cache()

    # 2. PlantCAD2-Small 1-bp ZS on 4,800 prioritized sites
    pc_llr_full = np.full(n_synth, np.nan, np.float32); pc_ok = False; pcad_id = "NONE_AGRO_FALLBACK"
    try:
        pc_tok, pc_model, pcad_id = load_plantcad2_pure_triton(device, prefer_medium=(not is_t4), test_backward=False)
        rng_t = np.random.default_rng(777)
        eq_i = np.nonzero(np.isin(synth["species"], ["aim3_monocot_rice", "aim3_dicot_arabidopsis"]))[0]
        mz_i = np.nonzero(synth["species"] == "aim3_maize")[0]
        a2_i = np.nonzero(synth["region"] != 5)[0]
        n_pc = min(n_synth, 4800 if is_t4 else 25000)
        pc_idx = np.sort(np.unique(np.concatenate([eq_i, rng_t.choice(mz_i, min(len(mz_i), 1200), False), rng_t.choice(a2_i, min(len(a2_i), max(0, n_pc - len(eq_i) - 1200)), False)])))
        pc_llr_full[pc_idx] = _score_pcad2_256(pc_tok, pc_model, synth["ref_u8"], synth["alt_base"], pc_idx, device, amp_dtype, bs=64)
        pc_ok = True
        del pc_model, pc_tok; gc.collect(); torch.cuda.empty_cache()
    except Exception as e:
        print(f"[Stage 1] PlantCAD2-Small skipped ({e})", flush=True)

    ag_z = (ag_zs["llr"] - float(ag_zs["llr"].mean())) / max(float(ag_zs["llr"].std()), 1e-4)
    pc_m = np.isfinite(pc_llr_full); pc_z = np.zeros(n_synth, np.float32)
    if pc_ok and pc_m.any():
        pc_z[pc_m] = (pc_llr_full[pc_m] - float(pc_llr_full[pc_m].mean())) / max(float(pc_llr_full[pc_m].std()), 1e-4)
        combo_llr = ag_z.copy(); combo_llr[pc_m] = 0.60 * pc_z[pc_m] + 0.40 * ag_z[pc_m]
    else:
        combo_llr = ag_z
    metrics["plantcad2_model_id"] = pcad_id; metrics["n_plantcad2_1bp_scored"] = int(pc_m.sum())
    pd.DataFrame({"species": synth["species"].astype(str), "region": synth["region"], "is_val": synth["is_val"], "alt_base": synth["alt_base"], "agront_llr": ag_zs["llr"], "pcad2_llr": pc_llr_full, "combo_z_llr": combo_llr}).to_parquet(os.path.join(work_dir, "synthetic_dual_evo_snps.parquet"), index=False)

    # 3. Student Phase 1 (6 ep x 100 steps, bs=64) + Phase 2 (12 ep x 70 steps, split backward)
    student = Aim3FoundationDistillRoPE(d_model=256, n_heads=8, n_ctx_layers=4, ffn_hidden=640, window_bp=2001, local_half_bp=160, dropout=0.20).to(device)
    n_params = sum(p.numel() for p in student.parameters())
    tr_s = np.nonzero(synth["is_val"] == 0)[0]; va_s = np.nonzero(synth["is_val"] == 1)[0]
    rng = np.random.default_rng(42); p1_ep, p1_st, bs_p1 = 6, 100, 64
    opt1 = torch.optim.AdamW(student.parameters(), lr=1.3e-3, weight_decay=1.5e-2)
    sched1 = torch.optim.lr_scheduler.OneCycleLR(opt1, max_lr=1.6e-3, total_steps=p1_ep * p1_st, pct_start=0.12)
    sc1 = torch.amp.GradScaler("cuda", enabled=use_scaler); best_r = -1.0; best_p1 = None
    for ep in range(1, p1_ep + 1):
        student.train(); lsum = 0.0
        for _ in range(p1_st):
            sel = rng.choice(tr_s, size=bs_p1, replace=True)
            ra = synth["ref_u8"][sel].copy(); aa = ra.copy(); aa[:, 1000] = synth["alt_base"][sel]
            yl = combo_llr[sel].copy(); yp = pc_z[sel].copy(); mp = pc_m[sel].astype(np.float32)
            for i in range(bs_p1):
                if rng.random() < 0.5: ra[i] = rc_u8(ra[i]); aa[i] = rc_u8(aa[i])
                if rng.random() < 0.5: ra[i], aa[i] = aa[i], ra[i]; yl[i] = -yl[i]; yp[i] = -yp[i]
            opt1.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                o = student(u8_to_onehot_torch(torch.from_numpy(ra).to(device)), u8_to_onehot_torch(torch.from_numpy(aa).to(device)), rc_avg=False, return_aux=True)
                tl = torch.from_numpy(yl).to(device); pl = o["evo_llr_pred"].float()
                pc_, tc_ = pl - pl.mean(), tl - tl.mean()
                l_corr = 1.0 - (pc_ * tc_).sum() / (pc_.norm() * tc_.norm()).clamp(min=1e-6)
                mp_t = torch.from_numpy(mp).to(device)
                l_pc = (F.huber_loss(o["teacher_vep_pred"].float(), torch.from_numpy(yp).to(device), reduction="none", delta=1.0) * mp_t).sum() / mp_t.sum().clamp(min=1.0)
                loss = F.huber_loss(pl, tl, delta=1.0) + 0.9 * l_corr + 0.45 * l_pc
            os_ = sc1.get_scale() if use_scaler else 1.0
            sc1.scale(loss).backward(); sc1.unscale_(opt1); torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            sc1.step(opt1); sc1.update()
            if (not use_scaler) or (sc1.get_scale() >= os_): sched1.step()
            lsum += float(loss.item())
        if ep in (1, 3, p1_ep):
            student.eval(); ev_i = va_s[: min(len(va_s), 2000)]; pll, pvl = [], []
            with torch.no_grad():
                for s in range(0, len(ev_i), 64):
                    ii = ev_i[s:s+64]; ra = synth["ref_u8"][ii]; aa = ra.copy(); aa[:, 1000] = synth["alt_base"][ii]
                    o = student(u8_to_onehot_torch(torch.from_numpy(ra).to(device)), u8_to_onehot_torch(torch.from_numpy(aa).to(device)), rc_avg=True, return_aux=True)
                    pll.append(o["evo_llr_pred"].float().cpu().numpy()); pvl.append(o["teacher_vep_pred"].float().cpu().numpy())
            plv, pvv = np.concatenate(pll), np.concatenate(pvl)
            rl = safe_pearson(plv, combo_llr[ev_i]); rhol = safe_spearman(plv, combo_llr[ev_i])
            mv = pc_m[ev_i]; rpc = safe_pearson(pvv[mv], pc_z[ev_i][mv]) if mv.sum() > 20 else 0.0
            print(f"  [P1 Ep {ep}/{p1_ep}] loss={lsum/p1_st:.4f} | Combo LLR r={rl:.3f} rho={rhol:.3f} | PCAD2-1bp r={rpc:.3f}", flush=True)
            if rl > best_r:
                best_r = rl; best_p1 = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
                metrics["phase1_distill"] = {"val_llr_pearson_r": rl, "val_llr_spearman_rho": rhol, "val_pcad2_1bp_r": rpc, "best_epoch": ep}

    student.load_state_dict(best_p1); del opt1, sched1; gc.collect(); torch.cuda.empty_cache()

    maize_all, mz_tr, mz_val, mz_val_uniq = aim3_data["maize"]
    rice_all, ri_tr, ri_val = aim3_data["rice"]; ath_all, at_tr, at_val = aim3_data["ath"]
    mz_prob = maize_all["weight"][mz_tr].astype(np.float64); mz_prob /= mz_prob.sum()
    p2_ep, p2_st = 12, 70; opt2 = torch.optim.AdamW(student.parameters(), lr=3.5e-4, weight_decay=3.5e-2)
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=p2_ep * p2_st, eta_min=2e-5)
    sc2 = torch.amp.GradScaler("cuda", enabled=use_scaler); pw_str = torch.tensor([3.0], device=device)

    def _dc(ds, ti, k, pr=None):
        sel = rng.choice(ti, size=k, replace=True, p=pr); r, a = ds["ref_u8"][sel].copy(), ds["alt_u8"][sel].copy()
        b, sg, st, ab = ds["beta"][sel].copy(), ds["sign"][sel].copy(), ds["strong"][sel].copy(), ds["abs_eff"][sel].copy()
        for i in range(k):
            if rng.random() < 0.5: r[i] = rc_u8(r[i]); a[i] = rc_u8(a[i])
            if rng.random() < 0.5: r[i], a[i] = a[i], r[i]; b[i] = -b[i]; sg[i] = -sg[i]
        return r, a, b, sg, st, ab

    best_comp = -1e9; best_p2 = None; best_m = None
    for ep in range(1, p2_ep + 1):
        student.train(); lsum = 0.0
        for _ in range(p2_st):
            opt2.zero_grad(set_to_none=True)
            rm, am, bm, sgm, stm, abm = _dc(maize_all, mz_tr, 24, mz_prob)
            rr, ar, br, sgr, str_, abr = _dc(rice_all, ri_tr, 12)
            ra, aa, ba, sga, sta, aba = _dc(ath_all, at_tr, 12)
            rc_ = np.concatenate([rm, rr, ra]); ac_ = np.concatenate([am, ar, aa])
            bc_ = np.concatenate([bm, br, ba]); sc_ = (np.concatenate([sgm, sgr, sga]) > 0).astype(np.float32)
            stc_ = np.concatenate([stm, str_, sta]); abc_ = np.concatenate([abm, abr, aba])
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                oc = student(u8_to_onehot_torch(torch.from_numpy(rc_).to(device)), u8_to_onehot_torch(torch.from_numpy(ac_).to(device)), rc_avg=False, return_aux=True)
                bt, st, styt, abyt = torch.from_numpy(bc_).to(device), torch.from_numpy(sc_).to(device), torch.from_numpy(stc_).to(device), torch.from_numpy(abc_).to(device)
                tmp = student.log_sign_temp.float().clamp(-2, 4).exp()
                pu, pmz, ppr, peq = oc["signed_score"].float(), oc["maize_caqtl_logit"].float(), oc["promoter_vep_logit"].float(), oc["causal_eqtl_logit"].float()
                l1 = (F.huber_loss(pu, bt, delta=0.5) + F.binary_cross_entropy_with_logits(pu*tmp, st)
                      + 0.6*(F.huber_loss(pmz[:24], bt[:24], delta=0.5) + F.binary_cross_entropy_with_logits(pmz[:24]*tmp, st[:24]))
                      + 0.6*(F.huber_loss(peq[24:], bt[24:], delta=0.5) + F.binary_cross_entropy_with_logits(peq[24:]*tmp, st[24:]))
                      + 0.35*(F.huber_loss(ppr, bt, delta=0.5) + F.binary_cross_entropy_with_logits(ppr*tmp, st))
                      + 0.45*F.binary_cross_entropy_with_logits(oc["strong_logit"].float(), styt, pos_weight=pw_str)
                      + 0.30*F.huber_loss(oc["abs_score"].float(), abyt, delta=0.5)
                      + 0.20*(-torch.log(oc["flank_gate"].float().clamp(1e-5, 1-1e-5))).mean())
            sc2.scale(l1).backward()

            sh_sel = np.concatenate([rng.choice(np.arange(0,24),12,False), rng.choice(np.arange(24,36),6,False), rng.choice(np.arange(36,48),6,False)])
            rsh = np.empty((24, 2001), np.uint8); ash = np.empty((24, 2001), np.uint8)
            for j, si in enumerate(sh_sel): rsh[j], ash[j] = flank_shuffle_pair_u8(rc_[si], ac_[si], 1000, 2, rng, "mixed", 50)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                os_ = student(u8_to_onehot_torch(torch.from_numpy(rsh).to(device)), u8_to_onehot_torch(torch.from_numpy(ash).to(device)), rc_avg=False, return_aux=True)
                l2 = 1.2*(4.0*(os_["signed_score"].float()**2).mean() + 2.0*(os_["maize_caqtl_logit"].float()**2).mean() + 2.0*(os_["promoter_vep_logit"].float()**2).mean() + 2.0*(os_["causal_eqtl_logit"].float()**2).mean() + 0.5*F.binary_cross_entropy_with_logits(os_["strong_logit"].float(), torch.zeros_like(os_["strong_logit"].float()))) + 1.1*(-torch.log(1 - os_["flank_gate"].float().clamp(1e-5, 1-1e-5))).mean()
            sc2.scale(l2).backward()

            au_sel = rng.choice(tr_s, size=24, replace=True)
            au_r = synth["ref_u8"][au_sel].copy(); au_a = au_r.copy(); au_a[:, 1000] = synth["alt_base"][au_sel]; au_l = combo_llr[au_sel].copy()
            for i in range(24):
                if rng.random() < 0.5: au_r[i] = rc_u8(au_r[i]); au_a[i] = rc_u8(au_a[i])
                if rng.random() < 0.5: au_r[i], au_a[i] = au_a[i], au_r[i]; au_l[i] = -au_l[i]
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                ou = student(u8_to_onehot_torch(torch.from_numpy(au_r).to(device)), u8_to_onehot_torch(torch.from_numpy(au_a).to(device)), rc_avg=False, return_aux=True)
                l3 = 0.25 * F.huber_loss(ou["evo_llr_pred"].float(), torch.from_numpy(au_l).to(device), delta=1.0)
            sc2.scale(l3).backward()

            os_v = sc2.get_scale() if use_scaler else 1.0
            sc2.unscale_(opt2); torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            sc2.step(opt2); sc2.update()
            if (not use_scaler) or (sc2.get_scale() >= os_v): sched2.step()
            lsum += float((l1 + l2 + l3).item())

        if ep in (1, 4, 8, p2_ep):
            mmz = eval_aim3_student_split(student, maize_all, mz_val, device, "signed_score", 901)
            mmzu = eval_aim3_student_split(student, maize_all, mz_val_uniq, device, "signed_score", 902)
            mri = eval_aim3_student_split(student, rice_all, ri_val, device, "signed_score", 903)
            mat = eval_aim3_student_split(student, ath_all, at_val, device, "signed_score", 904)
            mac = (mmz["signed_auroc"] + mri["signed_auroc"] + mat["signed_auroc"]) / 3.0
            mrho = (mmz["beta_spearman"] + mri["beta_spearman"] + mat["beta_spearman"]) / 3.0
            mc_ = min(mmz["flank_shuffle_collapse_permute"], mmz["flank_shuffle_collapse_within"], mri["flank_shuffle_collapse_permute"], mat["flank_shuffle_collapse_permute"])
            comp = 0.55*mac + 0.35*mrho + 0.12*min(max(mc_, 0.0), 0.90)
            print(f"  [P2 Ep {ep:02d}/{p2_ep}] loss={lsum/p2_st:.4f} | MZ={mmz['signed_auroc']:.3f} col={mmz['flank_shuffle_collapse_permute']:.2f}/{mmz['flank_shuffle_collapse_within']:.2f} | RI={mri['signed_auroc']:.3f} | AT={mat['signed_auroc']:.3f} | macro={mac:.3f}", flush=True)
            if comp > best_comp:
                best_comp = comp; best_p2 = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
                best_m = {"maize_chr7": mmz, "maize_chr7_unique": mmzu, "rice_val_chr11_12": mri, "arabidopsis_val_chr5": mat, "macro_signed_auroc": mac, "macro_beta_spearman": mrho, "swap_antisymmetry_corr": mmz["swap_antisymmetry_corr"], "max_swap_residual": max(mmz["max_swap_residual"], mri["max_swap_residual"], mat["max_swap_residual"]), "best_epoch": ep}

    student.load_state_dict(best_p2)
    ev_i = va_s[: min(len(va_s), 2000)]; pll = []; student.eval()
    with torch.no_grad():
        for s in range(0, len(ev_i), 64):
            ii = ev_i[s:s+64]; ra = synth["ref_u8"][ii]; aa = ra.copy(); aa[:, 1000] = synth["alt_base"][ii]
            pll.append(student(u8_to_onehot_torch(torch.from_numpy(ra).to(device)), u8_to_onehot_torch(torch.from_numpy(aa).to(device)), rc_avg=True, return_aux=True)["evo_llr_pred"].float().cpu().numpy())
    best_m["post_ft_llr_pearson_r"] = safe_pearson(np.concatenate(pll), combo_llr[ev_i])
    best_m["n_params"] = n_params; best_m["train_seconds"] = round(time.time() - t_stage, 1)
    ckpt_path = os.path.join(out_dir, "aim3_v10_plantcad2_distill.pt")
    save_aim3(student, ckpt_path, metadata={"metrics": best_m, "phase1_distill": metrics.get("phase1_distill", {}), "plantcad2_id": pcad_id})
    best_m["file_bytes"] = os.path.getsize(ckpt_path); best_m["sha256"] = sha256_file(ckpt_path)
    metrics["student_aim3_v10"] = best_m
    print(f"[Stage 1] SAVED {ckpt_path} ({best_m['file_bytes']/1e6:.2f} MB) | post-FT LLR r={best_m['post_ft_llr_pearson_r']:.3f} | {best_m['train_seconds']}s", flush=True)
    del student; gc.collect(); torch.cuda.empty_cache()
    return metrics, pcad_id
