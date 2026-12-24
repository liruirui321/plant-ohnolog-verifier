"""Shared utilities for S3-v10 Colab A100 training & foundation-model distillation."""
from __future__ import annotations

import hashlib
import math
import os
import random
import sys
import types
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

_ENC_LUT = np.full(256, 4, dtype=np.uint8)
_ENC_LUT[ord("A")] = _ENC_LUT[ord("a")] = 0
_ENC_LUT[ord("C")] = _ENC_LUT[ord("c")] = 1
_ENC_LUT[ord("G")] = _ENC_LUT[ord("g")] = 2
_ENC_LUT[ord("T")] = _ENC_LUT[ord("t")] = 3
_RC_LUT = np.array([3, 2, 1, 0, 4], dtype=np.uint8)
_IDX_TO_CHAR = np.array([ord("A"), ord("C"), ord("G"), ord("T"), ord("N")], dtype=np.uint8)


def u8_to_str(arr: np.ndarray) -> str:
    return _IDX_TO_CHAR[np.clip(arr, 0, 4)].tobytes().decode("ascii")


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


def safe_pearson(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0
    r, _ = pearsonr(a, b)
    return 0.0 if np.isnan(r) else float(r)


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


def pick_chrom_val_split(chroms: List[str], target_frac: float = 0.18) -> set:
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


def load_2bit_dict(spd: str, npz_name: str) -> Dict[str, np.ndarray]:
    npz = np.load(os.path.join(spd, npz_name), allow_pickle=True)
    lids = [str(x) for x in npz["lids"]]
    lens = npz["lens"]
    big = unpack_4base(npz["packed"], npz["n_idx"], int(lens.sum()))
    out = {}
    off = 0
    for lid, ln in zip(lids, lens):
        out[lid] = big[off : off + int(ln)]
        off += int(ln)
    return out


def load_aim2_records(data_root: str, bin_bp: int = 50) -> dict:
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
        loops = pd.read_parquet(os.path.join(spd, "locus_chromatin_loops.parquet"))
        tes = pd.read_parquet(os.path.join(spd, "locus_te_intervals.parquet"))
        has_loops = len(loops) > 0
        has_tes = len(tes) > 0

        fa_u8 = load_2bit_dict(spd, "loci_2bit.npz")
        cre_g = {k: g for k, g in cre.groupby("locus_id")}
        ex_g = {k: g[["rel_start_bp", "rel_end_bp"]].values for k, g in exons.groupby("locus_id")}
        lp_g = {k: g for k, g in loops.groupby("locus_id")} if has_loops else {}
        te_g = {k: g for k, g in tes.groupby("locus_id")} if has_tes else {}

        sp_chroms = [str(c) for c in loci["chrom"].tolist()]
        val_chroms = pick_chrom_val_split(sp_chroms, target_frac=0.18)
        sp_train, sp_val = 0, 0
        is_monocot = 1 if sp in ("oryza_sativa", "sorghum_bicolor", "zea_mays") else 0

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
                "is_monocot": is_monocot,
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

        split_summary[sp] = {"val_chroms": sorted(val_chroms), "n_train": sp_train, "n_val": sp_val, "is_monocot": is_monocot}

    print(f"[Aim2 Data] Total={len(records)} | train={len(train_idx)} | val={len(val_idx)}")
    for sp, info in split_summary.items():
        print(f"  {sp}: train={info['n_train']}, val={info['n_val']}, mono={info['is_monocot']}")
    return {"records": records, "train_idx": train_idx, "val_idx": val_idx, "split_summary": split_summary}


def load_aim3_records(data_root: str) -> dict:
    a3 = os.path.join(data_root, "aim3")
    mz = np.load(os.path.join(a3, "maize_2bit.npz"), allow_pickle=True)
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

    eq = np.load(os.path.join(a3, "eqtl_2bit.npz"), allow_pickle=True)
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

    def _slice(cname: str):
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

    rice_all = _slice("monocot_rice")
    ath_all = _slice("dicot_arabidopsis")

    maize_val_mask = maize_all["chrom"] == "chr7"
    maize_tr_idx = np.nonzero(~maize_val_mask)[0]
    maize_val_idx = np.nonzero(maize_val_mask)[0]
    maize_all["weight"][maize_tr_idx] /= max(maize_all["weight"][maize_tr_idx].mean(), 1e-8)

    seen = set()
    maize_val_uniq = []
    for idx in maize_val_idx:
        k = (maize_all["chrom"][idx], int(maize_all["pos_bp"][idx]), int(maize_all["ref_u8"][idx, 1000]), int(maize_all["alt_u8"][idx, 1000]))
        if k not in seen:
            seen.add(k)
            maize_val_uniq.append(int(idx))
    maize_val_uniq = np.array(maize_val_uniq, dtype=np.int64)

    rice_val_mask = np.isin(rice_all["chrom"], ["chr11", "chr12"])
    rice_tr_idx = np.nonzero(~rice_val_mask)[0]
    rice_val_idx = np.nonzero(rice_val_mask)[0]

    ath_val_mask = ath_all["chrom"] == "chr5"
    ath_tr_idx = np.nonzero(~ath_val_mask)[0]
    ath_val_idx = np.nonzero(ath_val_mask)[0]

    print(
        f"[Aim3 Data] Maize tr={len(maize_tr_idx)} val(chr7)={len(maize_val_idx)} (uniq={len(maize_val_uniq)}) | "
        f"Rice tr={len(rice_tr_idx)} val={len(rice_val_idx)} | Ath tr={len(ath_tr_idx)} val={len(ath_val_idx)}"
    )
    return {
        "maize": (maize_all, maize_tr_idx, maize_val_idx, maize_val_uniq),
        "rice": (rice_all, rice_tr_idx, rice_val_idx),
        "ath": (ath_all, ath_tr_idx, ath_val_idx),
    }


def detect_amp_config(device: torch.device) -> tuple[torch.dtype, bool]:
    """Return (amp_dtype, use_grad_scaler). Uses bf16 on sm>=80 (A100/L4), fp16+GradScaler on T4 (sm_75)."""
    if device.type != "cuda":
        return torch.float32, False
    cap_major = torch.cuda.get_device_capability(0)[0]
    if cap_major >= 8 and torch.cuda.is_bf16_supported():
        return torch.bfloat16, False
    return torch.float16, True


def enable_grad_ckpt_safe(model: nn.Module) -> None:
    """Enable gradient checkpointing safely even when bottom encoder layers are frozen."""
    if hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        try:
            model.enable_input_require_grads()
        except Exception:
            pass
    # Also ensure input embedding hook passes requires_grad=True for frozen base models
    emb = None
    if hasattr(model, "esm") and hasattr(model.esm, "embeddings"):
        emb = model.esm.embeddings
    elif hasattr(model, "get_input_embeddings"):
        emb = model.get_input_embeddings()
    if emb is not None:
        def _req_grad_hook(_mod, _inp, out):
            if isinstance(out, torch.Tensor) and not out.requires_grad:
                return out.requires_grad_(True)
            return out
        emb.register_forward_hook(_req_grad_hook)


def load_plantcad2_pure_triton(device: torch.device, prefer_medium: bool = True, test_backward: bool = False):
    """Load PlantCAD2 with pure-Triton Mamba-2 fallback (patch use_mem_eff_path=False) + fwd/bwd smoke test."""
    sys.modules["selective_scan_cuda"] = types.ModuleType("selective_scan_cuda")
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    amp_dtype, _ = detect_amp_config(device)
    candidates = (
        ["kuleshov-group/PlantCAD2-Medium-l24-d1024", "kuleshov-group/PlantCAD2-Small-l24-d0768"]
        if prefer_medium
        else ["kuleshov-group/PlantCAD2-Small-l24-d0768"]
    )
    last_err = None
    for model_id in candidates:
        try:
            print(f"[PlantCAD2] Loading {model_id} (dtype={amp_dtype})...", flush=True)
            tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
            model = AutoModelForMaskedLM.from_pretrained(
                model_id, trust_remote_code=True, torch_dtype=amp_dtype
            ).to(device)
            n_patched = 0
            for mod in model.modules():
                if hasattr(mod, "use_mem_eff_path"):
                    mod.use_mem_eff_path = False
                    n_patched += 1
            # 10s forward + optional backward smoke test for NaN / Triton sm_75 safety!
            model.train(test_backward)
            test_ids = tok(["ACGT" * 32], return_tensors="pt")["input_ids"].to(device)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                out = model(input_ids=test_ids)
                logits = out.logits
            assert torch.isfinite(logits).all(), "Non-finite logits in PlantCAD2 smoke test!"
            if test_backward:
                loss = logits.float().pow(2).mean()
                loss.backward()
                model.zero_grad(set_to_none=True)
            model.eval()
            print(f"[PlantCAD2] SMOKE TEST OK: {model_id} | patched {n_patched} Mamba2 layers | dtype={amp_dtype}", flush=True)
            return tok, model, model_id
        except Exception as e:
            print(f"[PlantCAD2] FAILED on {model_id}: {e}", flush=True)
            last_err = e
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    raise RuntimeError(f"All PlantCAD2 candidates failed! Last error: {last_err}")


def attach_plantcad2_lora(
    model: nn.Module, n_top_layers: int = 12, r: int = 16, alpha: float = 32.0, dropout: float = 0.05
) -> List[str]:
    """Attach pure-PyTorch LoRALinear to top N Mamba-2 projection layers in PlantCAD2."""
    from aim4_v10_agront_model import LoRALinear

    for p in model.parameters():
        p.requires_grad = False

    # Locate Mamba-2 layers list dynamically
    layers = None
    for path in (("caduceus", "backbone", "layers"), ("backbone", "layers"), ("model", "layers"), ("layers",)):
        cur = model
        ok = True
        for attr in path:
            if hasattr(cur, attr):
                cur = getattr(cur, attr)
            else:
                ok = False
                break
        if ok and isinstance(cur, (nn.ModuleList, list)) and len(cur) > 0:
            layers = list(cur)
            break
    if layers is None:
        raise ValueError(f"Could not find Mamba-2 layers in {type(model).__name__}")

    start_idx = max(0, len(layers) - n_top_layers)
    attached = []
    for li in range(start_idx, len(layers)):
        layer = layers[li]
        to_wrap = []
        for name, mod in layer.named_modules():
            if not name or not isinstance(mod, nn.Linear):
                continue
            leaf = name.split(".")[-1]
            if leaf in ("in_proj", "out_proj", "x_proj", "dt_proj", "fc1", "fc2"):
                to_wrap.append((name, mod))
        for name, mod in to_wrap:
            parts = name.split(".")
            parent = layer
            for p in parts[:-1]:
                parent = getattr(parent, p)
            setattr(parent, parts[-1], LoRALinear(mod, r=r, alpha=alpha, dropout=dropout))
            attached.append(f"layer_{li}.{name}")
    print(f"[PlantCAD2-LoRA] Attached {len(attached)} LoRA modules across top {n_top_layers} layers", flush=True)
    return attached


def get_backbone_hidden(model: nn.Module, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Extract last hidden states cleanly from either PlantCAD2 (Caduceus/Mamba2) or AgroNT-1B (ESM)."""
    if hasattr(model, "esm"):
        out = model.esm(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        return out.last_hidden_state
    if hasattr(model, "caduceus"):
        out = model.caduceus(input_ids=input_ids)
        return out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
    if hasattr(model, "backbone"):
        out = model.backbone(input_ids=input_ids)
        return out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
    out = model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True, return_dict=True)
    return out.hidden_states[-1]
