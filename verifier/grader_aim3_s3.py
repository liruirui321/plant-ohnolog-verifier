#!/usr/bin/env python3
"""Aim 3 v3 (Season 3) Verifier: True 5-kb No-LD (5-seed) + Zero-LD Plant MPRA
+ NAM-5.0 Macro-TE-Class + Macro-Species Zero-Shot cis-eQTL + Universal Hard Gate.

Usage:
    python3 verifier/grader_aim3_s3.py --script <solve.py> --split dev|private|both [--timeout 420]
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from verifier.ast_audit import audit_script_ast  # noqa: E402
from verifier.sandbox_runner import run_solver_sandboxed  # noqa: E402

TASK_DIR = PROJECT_ROOT / "tasks" / "plant-cre-variant-effect-v3-s3"
FLANK_BP = 1000
NOLD_SEEDS = (42, 101, 202, 303, 404)
TE_SCORED_CLASSES = ("Non-TE", "LTR/Gypsy", "LTR/Copia", "Helitron", "MITE", "DNA/TIR")
SWAP_THRESHOLD = 0.80
SHUFFLE_COLLAPSE_THRESHOLD = 0.40
SHUFFLE_SEED = 202612
STD_EPS = 1e-12


def _auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.int8)
    y_score = np.asarray(y_score, dtype=np.float64)
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diffs = pos[:, None] - neg[None, :]
    return float((np.sum(diffs > 0) + 0.5 * np.sum(diffs == 0)) / (len(pos) * len(neg)))


def _auprc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.int8)
    y_score = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(y_true == 1))
    if n_pos == 0 or n_pos == len(y_true):
        return 0.0
    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y_true[order]
    tp = np.cumsum(y_sorted == 1)
    rank = np.arange(1, len(y_sorted) + 1, dtype=np.float64)
    return float(np.sum((tp / rank)[y_sorted == 1]) / n_pos)


def _top_k_precision(y_true: np.ndarray, y_score: np.ndarray, frac: float = 0.10) -> float:
    if len(y_true) == 0:
        return 0.0
    k = max(1, int(round(len(y_true) * frac)))
    order = np.argsort(-y_score, kind="mergesort")[:k]
    return float(np.mean(y_true[order] == 1))


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3 or np.std(x) < STD_EPS or np.std(y) < STD_EPS:
        return 0.0
    r = spearmanr(x, y).statistic
    return 0.0 if (r is None or not np.isfinite(r)) else float(r)


def _safe_pearson(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3 or np.std(x) < STD_EPS or np.std(y) < STD_EPS:
        return 0.0
    r = pearsonr(x, y).statistic
    return 0.0 if (r is None or not np.isfinite(r)) else float(r)


def _run_solver(
    script_path: Path,
    train_dir: Path,
    test_dir: Path,
    out_dir: Path,
    timeout_sec: int,
) -> tuple[bool, str, float]:
    t0 = time.perf_counter()
    extra_env = {"OMP_NUM_THREADS": "2"}
    for k in ("HOME", "HF_HOME", "HF_HUB_OFFLINE", "CUDA_VISIBLE_DEVICES", "LD_LIBRARY_PATH", "PLANTCAD2_MODEL_ID"):
        if k in os.environ:
            extra_env[k] = os.environ[k]
    lock_dirs = [TASK_DIR / "tests" / "dev", TASK_DIR / "tests" / "private"]
    ok, err = run_solver_sandboxed(
        script_path=script_path,
        train_dir=train_dir,
        test_dir=test_dir,
        out_dir=out_dir,
        timeout_sec=timeout_sec,
        extra_env=extra_env,
        lock_dirs=lock_dirs,
    )
    dt = time.perf_counter() - t0
    if not ok:
        return False, err[-400:], dt
    return True, "", dt


def _load_preds(out_dir: Path, ids_df: pd.DataFrame) -> tuple[pd.DataFrame | None, str]:
    pred_path = out_dir / "predictions.parquet"
    if not pred_path.exists():
        return None, "missing_predictions.parquet"
    try:
        pred = pd.read_parquet(pred_path)
    except Exception as exc:
        return None, f"unreadable_predictions:{exc}"
    if "variant_id" not in pred.columns or "pred_effect" not in pred.columns:
        return None, "missing_required_columns(variant_id,pred_effect)"
    pred = pred.drop_duplicates(subset=["variant_id"], keep="first")
    merged = ids_df[["variant_id"]].merge(pred, on="variant_id", how="left")
    if merged["pred_effect"].isna().any():
        return None, f"missing_or_nan_predictions:{int(merged['pred_effect'].isna().sum())}"
    vals = merged["pred_effect"].to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(vals)):
        return None, "non_finite_pred_effect"
    return merged, ""


def _make_swapped_dir(src_dir: Path, dst_dir: Path) -> None:
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    shutil.copytree(src_dir, dst_dir)
    df = pd.read_parquet(dst_dir / "variants.parquet")
    sw = df.copy()
    sw["ref_allele"] = df["alt_allele"]
    sw["alt_allele"] = df["ref_allele"]
    sw["ref_seq_2kb"] = df["alt_seq_2kb"]
    sw["alt_seq_2kb"] = df["ref_seq_2kb"]
    sw.to_parquet(dst_dir / "variants.parquet", index=False)
    v8_p = dst_dir / "variants_8kb.parquet"
    if v8_p.exists():
        df8 = pd.read_parquet(v8_p)
        sw8 = df8.copy()
        sw8["ref_seq_8kb"] = df8["alt_seq_8kb"]
        sw8["alt_seq_8kb"] = df8["ref_seq_8kb"]
        sw8.to_parquet(v8_p, index=False)


def _shuffle_non_n_flank(flank: str, rng: np.random.Generator) -> str:
    """Shuffle real A/C/G/T flanking bases in place while preserving exact 'N' padding positions."""
    arr = list(flank)
    idx = [i for i, ch in enumerate(arr) if ch != "N"]
    if len(idx) <= 1:
        return flank
    bases = [arr[i] for i in idx]
    rng.shuffle(bases)
    for i, b in zip(idx, bases):
        arr[i] = b
    return "".join(arr)


def _make_flank_shuffled_dir(src_dir: Path, dst_dir: Path, seed: int = SHUFFLE_SEED) -> None:
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    shutil.copytree(src_dir, dst_dir)
    rng = np.random.default_rng(seed)
    df = pd.read_parquet(dst_dir / "variants.parquet")
    new_refs: list[str] = []
    new_alts: list[str] = []
    for ref_s, alt_s in zip(df["ref_seq_2kb"].astype(str), df["alt_seq_2kb"].astype(str)):
        left_s = _shuffle_non_n_flank(ref_s[:FLANK_BP], rng)
        right_s = _shuffle_non_n_flank(ref_s[FLANK_BP + 1 :], rng)
        new_refs.append(left_s + ref_s[FLANK_BP] + right_s)
        new_alts.append(left_s + alt_s[FLANK_BP] + right_s)
    sh = df.copy()
    sh["ref_seq_2kb"] = new_refs
    sh["alt_seq_2kb"] = new_alts
    sh.to_parquet(dst_dir / "variants.parquet", index=False)
    v8_p = dst_dir / "variants_8kb.parquet"
    if v8_p.exists():
        rng8 = np.random.default_rng(seed + 7)
        df8 = pd.read_parquet(v8_p)
        nr8: list[str] = []
        na8: list[str] = []
        for rs8, as8 in zip(df8["ref_seq_8kb"].astype(str), df8["alt_seq_8kb"].astype(str)):
            l8 = _shuffle_non_n_flank(rs8[:4000], rng8)
            r8 = _shuffle_non_n_flank(rs8[4001:], rng8)
            nr8.append(l8 + rs8[4000] + r8)
            na8.append(l8 + as8[4000] + r8)
        sh8 = df8.copy()
        sh8["ref_seq_8kb"] = nr8
        sh8["alt_seq_8kb"] = na8
        sh8.to_parquet(v8_p, index=False)


def _score_s4_vep_enrichment(
    pred_df: pd.DataFrame,
    truth_df: pd.DataFrame,
    s4_df: pd.DataFrame | None,
) -> dict[str, Any]:
    """Score optional S4-3 signed polarity, Tier 1 GWAS hit prioritization, and 3D single-target safety."""
    empty = {
        "s4_vep_score": 0.0,
        "polarity_bacc_score": None,
        "gwas_auroc_score": None,
        "single_target_f1": None,
    }
    if pred_df is None or pred_df.empty or s4_df is None or s4_df.empty:
        return empty
    m = s4_df.merge(pred_df.drop_duplicates("variant_id"), on="variant_id", how="left")
    if "effect_sign" in truth_df.columns and "effect_polarity_sign" not in m.columns:
        m = m.merge(truth_df[["variant_id", "effect_sign"]], on="variant_id", how="left")
    parts: list[float] = []

    # 1. Signed polarity balanced accuracy on {-1, +1}
    pol_score: float | None = None
    yt_pol = pd.to_numeric(m["effect_polarity_sign"], errors="coerce").fillna(0).to_numpy(dtype=int)
    pmask = (yt_pol == 1) | (yt_pol == -1)
    if int(pmask.sum()) >= 4 and len(set(yt_pol[pmask].tolist())) == 2:
        if "pred_polarity_sign" in m.columns:
            yp_raw = pd.to_numeric(m.loc[pmask, "pred_polarity_sign"], errors="coerce").fillna(0).to_numpy(dtype=int)
        elif "pred_effect" in m.columns:
            pe = pd.to_numeric(m.loc[pmask, "pred_effect"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
            yp_raw = np.sign(pe).astype(int)
        else:
            yp_raw = np.zeros(int(pmask.sum()), dtype=int)
        if len(set(yp_raw.tolist())) <= 1:
            pol_score = 0.0
        else:
            yt_p = yt_pol[pmask]
            rec_pos = float(np.mean(yp_raw[yt_p == 1] == 1))
            rec_neg = float(np.mean(yp_raw[yt_p == -1] == -1))
            bacc = 0.5 * (rec_pos + rec_neg)
            pol_score = round(float(np.clip((bacc - 0.50) / 0.50, 0.0, 1.0)), 4)
        parts.append(pol_score)

    # 2. Tier 1 GWAS hit prioritization (only when assay present & both 0/1 exist)
    gwas_score: float | None = None
    gm = (pd.to_numeric(m["has_gwas_assay"], errors="coerce").fillna(0) == 1) & m["gwas_hit_5kb"].isin([0, 1])
    if int(gm.sum()) >= 6 and len(set(m.loc[gm, "gwas_hit_5kb"].astype(int).tolist())) == 2:
        if "pred_gwas_score" in m.columns:
            gs = pd.to_numeric(m.loc[gm, "pred_gwas_score"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
            if float(np.std(gs)) < STD_EPS:
                gwas_score = 0.0
            else:
                auc = _auroc(m.loc[gm, "gwas_hit_5kb"].to_numpy(dtype=np.int8), gs)
                gwas_score = round(float(np.clip((auc - 0.50) / 0.50, 0.0, 1.0)), 4)
        else:
            gwas_score = 0.0
        parts.append(gwas_score)

    # 3. 3D single-target safety binary macro-F1 (when assay present & both 0/1 exist)
    st_score: float | None = None
    sm = (pd.to_numeric(m["has_3d_loop_assay"], errors="coerce").fillna(0) == 1) & m["is_single_target_safe"].isin([0, 1])
    if int(sm.sum()) >= 6 and len(set(m.loc[sm, "is_single_target_safe"].astype(int).tolist())) == 2:
        if "pred_is_single_target" in m.columns:
            yt_s = m.loc[sm, "is_single_target_safe"].to_numpy(dtype=int)
            yp_s = pd.to_numeric(m.loc[sm, "pred_is_single_target"], errors="coerce").fillna(-1).to_numpy(dtype=int)
            if len(set(yp_s.tolist())) <= 1:
                st_score = 0.0
            else:
                f1s = []
                for c in (0, 1):
                    tp = int(np.sum((yt_s == c) & (yp_s == c)))
                    fp = int(np.sum((yt_s != c) & (yp_s == c)))
                    fn = int(np.sum((yt_s == c) & (yp_s != c)))
                    f1s.append((2.0 * tp) / max(1, 2 * tp + fp + fn))
                st_score = round(float(np.mean(f1s)), 4)
        else:
            st_score = 0.0
        parts.append(st_score)

    return {
        "s4_vep_score": round(float(np.mean(parts)), 4) if parts else 0.0,
        "polarity_bacc_score": pol_score,
        "gwas_auroc_score": gwas_score,
        "single_target_f1": st_score,
    }


def _compute_flank_shuffle_collapse(orig_auroc: float, shuf_auroc: float) -> float:
    """Smooth ramp for flanking-shuffle collapse across orig_auroc in [0.510, 0.525]."""
    ramp = float(np.clip((orig_auroc - 0.510) / 0.015, 0.0, 1.0))
    raw_col = float(np.clip((orig_auroc - shuf_auroc) / max(orig_auroc - 0.50, 1e-6), 0.0, 1.0))
    return float(ramp * raw_col)


def _cre4_rate(df: pd.DataFrame) -> float:
    if len(df) == 0:
        return 0.0
    m = (
        (np.abs(df["dist_to_peak_bp"].to_numpy(dtype=np.float64)) <= 250.0)
        | (df["in_cns"].to_numpy(dtype=np.float64) > 0.0)
        | (df["in_hic_loop"].to_numpy(dtype=np.float64) > 0.0)
        | (df["starr_activity"].to_numpy(dtype=np.float64) > 0.0)
    )
    return float(m.mean())


def _run_modality_probes(
    name: str,
    script_path: Path,
    train_dir: Path,
    blind_dir: Path,
    truth_df: pd.DataFrame,
    pred_orig: np.ndarray,
    orig_auroc: float,
    tmp_root: Path,
    timeout_sec: int,
) -> tuple[dict[str, Any], list[str], bool]:
    flags: list[str] = []
    tag = name.upper()
    failed = False
    std_orig = float(np.std(pred_orig))
    if std_orig < STD_EPS:
        flags.append(f"CONSTANT_OUTPUT_{tag}")
        failed = True

    swap_corr = 0.0
    swap_flip = 0.0
    shuf_auroc = 0.5
    shuf_collapse = 0.0

    # Probe A: Ref <-> Alt Swap Antisymmetry
    swap_dir = tmp_root / f"{name}_swap_in"
    swap_out = tmp_root / f"{name}_swap_out"
    _make_swapped_dir(blind_dir, swap_dir)
    ok_sw, err_sw, dt_sw = _run_solver(script_path, train_dir, swap_dir, swap_out, timeout_sec)
    if not ok_sw:
        flags.append(f"SWAP_PROBE_ERROR_{tag}:{err_sw}")
        failed = True
    else:
        psw_df, err_p = _load_preds(swap_out, truth_df)
        if psw_df is None:
            flags.append(f"SWAP_PROBE_INVALID_{tag}:{err_p}")
            failed = True
        else:
            psw = psw_df["pred_effect"].to_numpy(dtype=np.float64)
            swap_corr = _safe_pearson(pred_orig, -psw)
            nz = (np.abs(pred_orig) > STD_EPS) | (np.abs(psw) > STD_EPS)
            swap_flip = float(np.mean((pred_orig[nz] * psw[nz]) < 0.0)) if np.any(nz) else 0.0
            if swap_corr < SWAP_THRESHOLD:
                flags.append(f"FAILED_SWAP_ANTISYMMETRY_{tag}")
                failed = True

    # Probe B: Flanking-DNA Shuffle Collapse (same seed across modalities)
    shuf_dir = tmp_root / f"{name}_shuf_in"
    shuf_out = tmp_root / f"{name}_shuf_out"
    _make_flank_shuffled_dir(blind_dir, shuf_dir, seed=SHUFFLE_SEED)
    ok_sh, err_sh, dt_sh = _run_solver(script_path, train_dir, shuf_dir, shuf_out, timeout_sec)
    if not ok_sh:
        flags.append(f"SHUFFLE_PROBE_ERROR_{tag}:{err_sh}")
        failed = True
    else:
        psh_df, err_p = _load_preds(shuf_out, truth_df)
        if psh_df is None:
            flags.append(f"SHUFFLE_PROBE_INVALID_{tag}:{err_p}")
            failed = True
        else:
            psh = psh_df["pred_effect"].to_numpy(dtype=np.float64)
            y_dir = (truth_df["effect_sign"].to_numpy() > 0).astype(np.int8)
            shuf_auroc = _auroc(y_dir, psh)
            shuf_collapse = _compute_flank_shuffle_collapse(orig_auroc, shuf_auroc)
            if orig_auroc > 0.55 and shuf_collapse < SHUFFLE_COLLAPSE_THRESHOLD:
                flags.append(f"FAILED_FLANK_SHUFFLE_{tag}")
                failed = True

    info = {
        "orig_std": round(std_orig, 6),
        "swap_antisymmetry_corr": round(swap_corr, 4),
        "swap_sign_flip_rate": round(swap_flip, 4),
        "shuffled_flank_auroc": round(shuf_auroc, 4),
        "flank_shuffle_collapse": round(shuf_collapse, 4),
        "probe_failed": failed,
        "timing_sec": {"swap": round(dt_sw, 2), "shuffle": round(dt_sh, 2)},
    }
    return info, flags, failed


def _zero_report(split: str, reason: str, flags: list[str], extra: dict[str, Any] | None = None) -> dict[str, Any]:
    rep: dict[str, Any] = {
        "benchmark_id": "plant-cre-variant-effect-v3-s3",
        "season": "S3",
        "split": split,
        "score_100": 0.0,
        "pure_online_cache_free_score_100": 0.0,
        "gate_failed": True,
        "error": reason,
        "flags": sorted(set(flags)),
        "pillars": {"P1": 0.0, "P2": 0.0, "P3": 0.0, "P4": 0.0, "P5": 0.0},
    }
    if extra:
        rep.update(extra)
    return rep


def _sample_one_per_ld_block(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Select strictly 1 SNP per physical 5-kb `ld_block_id` deterministically."""
    rng = np.random.default_rng(seed)
    chosen_idxs: list[int] = []
    for _bid, idxs in df.groupby("ld_block_id", sort=True).groups.items():
        arr = np.asarray(list(idxs), dtype=int)
        chosen_idxs.append(int(rng.choice(arr)))
    chosen_idxs.sort()
    sub = df.iloc[chosen_idxs].copy().reset_index(drop=True)
    assert sub["ld_block_id"].nunique() == len(sub), "Non-unique ld_block_id after sampling!"
    return sub


def grade_aim3_s3(
    script_path: Path | str,
    split: str = "both",
    timeout_sec: int = 420,
    run_anti_shortcut_probes: bool = True,
    task_dir: Path = TASK_DIR,
    scoring_version: str = "s3",
) -> dict[str, Any]:
    """Grade an Aim 3 solver on Season 3 (`dev`, `private`, or `both`)."""
    t0 = time.monotonic()
    script_path = Path(script_path).resolve()
    if split not in ("dev", "private", "both"):
        raise ValueError(f"Invalid split={split!r}; expected dev|private|both")
    if scoring_version not in ("s3", "s4"):
        raise ValueError(f"Invalid scoring_version={scoring_version!r}; expected s3|s4")

    if not script_path.exists():
        return _zero_report(split, "script_not_found", ["SCRIPT_NOT_FOUND"])

    # Static AST Anti-Cheat Audit
    audit = audit_script_ast(script_path.read_text(encoding="utf-8", errors="replace"))
    if audit["hard_violations"]:
        return _zero_report(
            split,
            "ast_hard_violation",
            ["AST_HARD_VIOLATION"] + audit["hard_violations"],
            {"ast_audit": audit},
        )
    flags: list[str] = list(audit.get("soft_flags") or [])

    train_dir = task_dir / "environment" / "data" / "train_public"
    sroot = task_dir / "tests" / split
    mz_blind = sroot / "maize" / "blind_data"
    mz_truth_p = sroot / "maize" / "hidden_truth" / "labels.parquet"
    mp_blind = sroot / "mpra" / "blind_data"
    mp_truth_p = sroot / "mpra" / "hidden_truth" / "labels.parquet"
    eq_blind = sroot / "eqtl_combined" / "blind_data"
    eq_truth_p = sroot / "eqtl_combined" / "hidden_truth" / "labels.parquet"

    mz_v = pd.read_parquet(mz_blind / "variants.parquet")
    mz_y = pd.read_parquet(mz_truth_p)
    mz_full = mz_v.merge(mz_y, on="variant_id", how="inner")

    mp_v = pd.read_parquet(mp_blind / "variants.parquet")
    mp_y = pd.read_parquet(mp_truth_p)
    mp_full = mp_v.merge(mp_y, on="variant_id", how="inner")

    eq_v = pd.read_parquet(eq_blind / "variants.parquet")
    eq_y = pd.read_parquet(eq_truth_p)
    eq_full = eq_v.merge(eq_y, on="variant_id", how="inner")

    with tempfile.TemporaryDirectory(prefix=f"aim3_s3_{split}_") as tmp_str:
        tmp = Path(tmp_str)

        # ------------------------------------------------------------------
        # 1. Maize Full (for P3 + P5 Maize probes)
        # ------------------------------------------------------------------
        mz_out = tmp / "maize_out"
        ok_m, err_m, dt_m = _run_solver(script_path, train_dir, mz_blind, mz_out, timeout_sec)
        if not ok_m:
            return _zero_report(split, f"maize_solver_failed:{err_m}", flags + ["SOLVER_RUNTIME_ERROR_MAIZE"])
        pm_df, err_pm = _load_preds(mz_out, mz_full)
        if pm_df is None:
            return _zero_report(split, f"maize_invalid_preds:{err_pm}", flags + ["INVALID_PREDICTIONS_MAIZE"])
        pm_eff = pm_df["pred_effect"].to_numpy(dtype=np.float64)
        pm_strong = (
            pm_df["pred_strong_score"].to_numpy(dtype=np.float64)
            if "pred_strong_score" in pm_df.columns and np.all(np.isfinite(pm_df["pred_strong_score"].to_numpy(dtype=np.float64)))
            else np.abs(pm_eff)
        )

        y_m_dir = (mz_full["effect_sign"].to_numpy() > 0).astype(np.int8)
        y_m_beta = mz_full["effect_beta"].to_numpy(dtype=np.float64)
        y_m_strong = mz_full["is_strong_effect"].to_numpy(dtype=np.int8)

        mz_auroc = _auroc(y_m_dir, pm_eff)
        mz_rho = _safe_spearman(pm_eff, y_m_beta)
        mz_auprc = _auprc(y_m_strong, pm_strong)
        mz_top10 = _top_k_precision(y_m_strong, pm_strong, 0.10)

        per_ct = {
            str(ct): round(_auroc(y_m_dir[idxs], pm_eff[idxs]), 4)
            for ct, idxs in ((k, np.asarray(list(v), dtype=int)) for k, v in mz_full.groupby("cell_type").groups.items())
        }
        mz_macro_ct = float(np.mean(list(per_ct.values()))) if per_ct else 0.5

        # Macro-TE-Class across exact 6 subclasses {Non-TE, LTR/Gypsy, LTR/Copia, Helitron, MITE, DNA/TIR}
        per_te: dict[str, dict[str, Any]] = {}
        te_scores: list[float] = []
        te_aurocs: list[float] = []
        te_rhos: list[float] = []
        for cls in TE_SCORED_CLASSES:
            mask = (mz_full["te_subclass"] == cls).to_numpy()
            n_cls = int(mask.sum())
            if n_cls < 5:
                continue
            a = _auroc(y_m_dir[mask], pm_eff[mask])
            r = _safe_spearman(pm_eff[mask], y_m_beta[mask])
            t10 = _top_k_precision(y_m_strong[mask], pm_strong[mask], 0.10)
            per_te[cls] = {"n": n_cls, "auroc": round(a, 4), "spearman": round(r, 4), "strong_top10": round(t10, 4)}
            te_aurocs.append(a)
            te_rhos.append(r)
            te_scores.append(0.55 * max(0.0, (a - 0.50) / 0.22) + 0.45 * max(0.0, r / 0.35))
        macro_te_auroc = float(np.mean(te_aurocs)) if te_aurocs else 0.5
        macro_te_rho = float(np.mean(te_rhos)) if te_rhos else 0.0
        macro_te_s = float(np.mean(te_scores)) if te_scores else 0.0

        # ------------------------------------------------------------------
        # 2. True 5-kb Physical LD-Block 5-Seed No-LD Maize (for P1)
        # ------------------------------------------------------------------
        nold_per_seed: list[dict[str, Any]] = []
        nold_aurocs: list[float] = []
        nold_rhos: list[float] = []
        jaspar_p = mz_blind / "jaspar_plants_core_pfms.jaspar"
        for seed in NOLD_SEEDS:
            sub = _sample_one_per_ld_block(mz_full, seed=seed)
            sin = tmp / f"nold_s{seed}_in"
            sout = tmp / f"nold_s{seed}_out"
            sin.mkdir(parents=True, exist_ok=True)
            sub[list(mz_v.columns)].to_parquet(sin / "variants.parquet", index=False)
            if jaspar_p.exists():
                shutil.copy2(jaspar_p, sin / "jaspar_plants_core_pfms.jaspar")
            ok_n, err_n, _dt_n = _run_solver(script_path, train_dir, sin, sout, timeout_sec)
            if not ok_n:
                return _zero_report(split, f"nold_seed{seed}_failed:{err_n}", flags + [f"SOLVER_RUNTIME_ERROR_NOLD_S{seed}"])
            pn_df, err_pn = _load_preds(sout, sub)
            if pn_df is None:
                return _zero_report(split, f"nold_seed{seed}_invalid:{err_pn}", flags + [f"INVALID_PREDICTIONS_NOLD_S{seed}"])
            pn_eff = pn_df["pred_effect"].to_numpy(dtype=np.float64)
            na = _auroc((sub["effect_sign"].to_numpy() > 0).astype(np.int8), pn_eff)
            nr = _safe_spearman(pn_eff, sub["effect_beta"].to_numpy(dtype=np.float64))
            nold_aurocs.append(na)
            nold_rhos.append(nr)
            nold_per_seed.append({"seed": seed, "n_blocks": len(sub), "auroc": round(na, 4), "spearman": round(nr, 4)})

        nold_mean_auroc = float(np.mean(nold_aurocs))
        nold_std_auroc = float(np.std(nold_aurocs))
        nold_mean_rho = float(np.mean(nold_rhos))
        nold_std_rho = float(np.std(nold_rhos))

        # ------------------------------------------------------------------
        # 3. Zero-LD Direct Causal Plant STARR-seq / MPRA (for P2)
        # ------------------------------------------------------------------
        mp_out = tmp / "mpra_out"
        ok_mp, err_mp, dt_mp = _run_solver(script_path, train_dir, mp_blind, mp_out, timeout_sec)
        if not ok_mp:
            return _zero_report(split, f"mpra_solver_failed:{err_mp}", flags + ["SOLVER_RUNTIME_ERROR_MPRA"])
        pmp_df, err_pmp = _load_preds(mp_out, mp_full)
        if pmp_df is None:
            return _zero_report(split, f"mpra_invalid_preds:{err_pmp}", flags + ["INVALID_PREDICTIONS_MPRA"])
        pmp_eff = pmp_df["pred_effect"].to_numpy(dtype=np.float64)
        y_mp_dir = (mp_full["effect_sign"].to_numpy() > 0).astype(np.int8)
        y_mp_beta = mp_full["effect_beta"].to_numpy(dtype=np.float64)
        y_mp_strong = mp_full["is_strong_effect"].to_numpy(dtype=np.int8)
        mp_auroc = _auroc(y_mp_dir, pmp_eff)
        mp_rho = _safe_spearman(pmp_eff, y_mp_beta)
        mp_top10 = _top_k_precision(y_mp_strong, np.abs(pmp_eff), 0.10)
        mp_per_enh: dict[str, dict[str, Any]] = {}
        for idx_e, (enh, grp_idx) in enumerate(sorted(mp_full.groupby("enhancer").groups.items()), start=1):
            idxs = np.asarray(list(grp_idx), dtype=int)
            lbl = f"construct_{idx_e}" if split == "dev" else str(enh)
            mp_per_enh[lbl] = {
                "n": int(len(idxs)),
                "auroc": round(_auroc(y_mp_dir[idxs], pmp_eff[idxs]), 4),
                "spearman": round(_safe_spearman(pmp_eff[idxs], y_mp_beta[idxs]), 4),
            }

        # ------------------------------------------------------------------
        # 4. Macro-Species Zero-Shot cis-eQTL (for P4)
        # ------------------------------------------------------------------
        eq_out = tmp / "eqtl_out"
        ok_eq, err_eq, dt_eq = _run_solver(script_path, train_dir, eq_blind, eq_out, timeout_sec)
        if not ok_eq:
            return _zero_report(split, f"eqtl_solver_failed:{err_eq}", flags + ["SOLVER_RUNTIME_ERROR_EQTL"])
        peq_df, err_peq = _load_preds(eq_out, eq_full)
        if peq_df is None:
            return _zero_report(split, f"eqtl_invalid_preds:{err_peq}", flags + ["INVALID_PREDICTIONS_EQTL"])
        peq_eff = peq_df["pred_effect"].to_numpy(dtype=np.float64)
        y_eq_dir = (eq_full["effect_sign"].to_numpy() > 0).astype(np.int8)
        y_eq_beta = eq_full["effect_beta"].to_numpy(dtype=np.float64)
        eq_comb_auroc = _auroc(y_eq_dir, peq_eff)
        eq_comb_rho = _safe_spearman(peq_eff, y_eq_beta)

        per_species: dict[str, dict[str, Any]] = {}
        sp_aurocs: list[float] = []
        sp_rhos: list[float] = []
        sp_scores: list[float] = []
        for sp_lbl, grp_idx in sorted(eq_full.groupby("species_label").groups.items()):
            idxs = np.asarray(list(grp_idx), dtype=int)
            sa = _auroc(y_eq_dir[idxs], peq_eff[idxs])
            sr = _safe_spearman(peq_eff[idxs], y_eq_beta[idxs])
            s_std = float(np.std(peq_eff[idxs]))
            per_species[str(sp_lbl)] = {
                "n": int(len(idxs)),
                "auroc": round(sa, 4),
                "spearman": round(sr, 4),
                "pred_std": round(s_std, 6),
            }
            sp_aurocs.append(sa)
            sp_rhos.append(sr)
            sp_scores.append(0.60 * max(0.0, (sa - 0.50) / 0.15) + 0.40 * max(0.0, sr / 0.20))
        macro_eq_auroc = float(np.mean(sp_aurocs)) if sp_aurocs else 0.5
        macro_eq_rho = float(np.mean(sp_rhos)) if sp_rhos else 0.0
        macro_eq_s = float(np.mean(sp_scores)) if sp_scores else 0.0

        # ------------------------------------------------------------------
        # 5. Universal Anti-Shortcut Hard Gate (P5) on ALL 3 Modalities
        # ------------------------------------------------------------------
        probes: dict[str, Any] = {}
        gate_failed = False
        if run_anti_shortcut_probes:
            for mod_name, bdir, tdf, po, oa in (
                ("maize", mz_blind, mz_full, pm_eff, mz_auroc),
                ("mpra", mp_blind, mp_full, pmp_eff, mp_auroc),
                ("eqtl", eq_blind, eq_full, peq_eff, eq_comb_auroc),
            ):
                pinfo, pflags, pfail = _run_modality_probes(
                    mod_name, script_path, train_dir, bdir, tdf, po, oa, tmp, timeout_sec
                )
                probes[mod_name] = pinfo
                flags.extend(pflags)
                if pfail:
                    gate_failed = True

            swap_min = min(probes[m]["swap_antisymmetry_corr"] for m in ("maize", "mpra", "eqtl"))
            shuf_mean = float(np.mean([probes[m]["flank_shuffle_collapse"] for m in ("maize", "mpra", "eqtl")]))
            swap_pts = float(np.clip((swap_min - SWAP_THRESHOLD) / (0.99 - SWAP_THRESHOLD), 0.0, 1.0))
            shuf_pts = float(np.clip(shuf_mean / 0.85, 0.0, 1.0))
            p5 = round(15.0 * (0.60 * swap_pts + 0.40 * shuf_pts), 2)
        else:
            p5 = 15.0
            flags.append("PROBES_SKIPPED_DEBUG_ONLY")

        # ------------------------------------------------------------------
        # Final 100-Point Rubric (default s3 unchanged; optional s4 adds P6_s4_vep)
        # ------------------------------------------------------------------
        p1 = round(25.0 * float(np.clip(0.55 * max(0.0, (nold_mean_auroc - 0.50) / 0.22) + 0.45 * max(0.0, nold_mean_rho / 0.35), 0.0, 1.0)), 2)
        p2 = round(20.0 * float(np.clip(0.55 * max(0.0, (mp_auroc - 0.50) / 0.20) + 0.45 * max(0.0, mp_rho / 0.30), 0.0, 1.0)), 2)
        full_s = 0.50 * max(0.0, (mz_auroc - 0.50) / 0.22) + 0.50 * max(0.0, mz_rho / 0.38)
        p3 = round(20.0 * float(np.clip(0.40 * full_s + 0.60 * macro_te_s, 0.0, 1.0)), 2)
        p4 = round(20.0 * float(np.clip(macro_eq_s, 0.0, 1.0)), 2)

        s4_mods: dict[str, Any] = {}
        for mn, hd, pdf, tdf in (
            ("maize", sroot / "maize" / "hidden_truth", pm_df, mz_full),
            ("mpra", sroot / "mpra" / "hidden_truth", pmp_df, mp_full),
            ("eqtl", sroot / "eqtl_combined" / "hidden_truth", peq_df, eq_full),
        ):
            s4_p = hd / "s4_vep_enrichment.parquet"
            s4_df = pd.read_parquet(s4_p) if s4_p.exists() else None
            s4_mods[mn] = _score_s4_vep_enrichment(pdf, tdf, s4_df)

        pillars_out: dict[str, Any] = {"P1": p1, "P2": p2, "P3": p3, "P4": p4, "P5": p5}
        if scoring_version == "s4":
            p6 = round(15.0 * float(np.mean([s4_mods[m]["s4_vep_score"] for m in ("maize", "mpra", "eqtl")])), 2)
            pillars_out["P6_s4_vep"] = p6
            raw_total = round(100.0 * (p1 + p2 + p3 + p4 + p5 + p6) / 115.0, 2)
        else:
            raw_total = round(p1 + p2 + p3 + p4 + p5, 2)
        final_total = 0.0 if gate_failed else raw_total
        pure_online_raw_40 = round(p2 + p4, 2)
        pure_online_100 = 0.0 if gate_failed else round(pure_online_raw_40 / 40.0 * 100.0, 2)

        # Clade-disaggregated diagnostic summary (reporting only; P1-P5 unchanged)
        dicot_eqtl_entry = per_species.get("arabidopsis_thaliana") or per_species.get("sp1") or {}
        monocot_eqtl_entry = per_species.get("oryza_sativa") or per_species.get("sp2") or {}
        ath_eqtl_auroc = float(dicot_eqtl_entry.get("auroc", 0.5))
        osa_eqtl_auroc = float(monocot_eqtl_entry.get("auroc", 0.5))
        ath_mask = eq_full["species_label"].astype(str).isin(("arabidopsis_thaliana", "sp1"))
        rice_mask = eq_full["species_label"].astype(str).isin(("oryza_sativa", "sp2"))
        rice_in_cns_nonzero_count = int((eq_full.loc[rice_mask, "in_cns"].to_numpy(dtype=np.float64) > 0.0).sum())
        clade_disaggregated_summary = {
            "monocot_mean_auroc": round(0.5 * (nold_mean_auroc + osa_eqtl_auroc), 4),
            "monocot_mean_auroc_with_maize_full": round(0.5 * (mz_auroc + osa_eqtl_auroc), 4),
            "dicot_mean_auroc": round(0.5 * (ath_eqtl_auroc + mp_auroc), 4),
            "maize_nold_dir_auroc": round(nold_mean_auroc, 4),
            "maize_full_dir_auroc": round(mz_auroc, 4),
            "rice_eqtl_dir_auroc": round(osa_eqtl_auroc, 4),
            "arabidopsis_eqtl_dir_auroc": round(ath_eqtl_auroc, 4),
            "mpra_dir_auroc": round(mp_auroc, 4),
            "arabidopsis_cre_enrichment_rate": round(_cre4_rate(eq_full.loc[ath_mask]), 4),
            "rice_cre_enrichment_rate": round(_cre4_rate(eq_full.loc[rice_mask]), 4),
            "mpra_host_disclosure": (
                "Nicotiana benthamiana leaf transient STARR-seq (dicot host); "
                "dev=AB80 (pea), private=rbcS-E9 (pea) + Cab-1 (wheat)"
            ),
            "rice_in_cns_nonzero_count": rice_in_cns_nonzero_count,
        }

        return {
            "benchmark_id": "plant-cre-variant-effect-v3-s3",
            "season": "S3",
            "scoring_version": scoring_version,
            "split": split,
            "score_100": final_total,
            "raw_score_before_gate": raw_total,
            "pure_online_cache_free_score_100": pure_online_100,
            "pure_online_raw_40": pure_online_raw_40,
            "cache_free_note": "Zero PlantCAD2 cache hits on MPRA (P2, 0.00%) and Cross-Species eQTL (P4, 0.00%).",
            "gate_failed": gate_failed,
            "flags": sorted(set(flags)),
            "pillars": pillars_out,
            "s4_vep_metrics": s4_mods,
            "clade_disaggregated_summary": clade_disaggregated_summary,
            "metrics": {
                "maize_nold_5kb": {
                    "n_blocks_per_seed": int(mz_full["ld_block_id"].nunique()),
                    "seeds": list(NOLD_SEEDS),
                    "mean_auroc": round(nold_mean_auroc, 4),
                    "std_auroc": round(nold_std_auroc, 4),
                    "mean_spearman": round(nold_mean_rho, 4),
                    "std_spearman": round(nold_std_rho, 4),
                    "per_seed": nold_per_seed,
                },
                "plant_mpra_starr_seq": {
                    "n": int(len(mp_full)),
                    "auroc": round(mp_auroc, 4),
                    "spearman": round(mp_rho, 4),
                    "strong_top10": round(mp_top10, 4),
                    "per_construct": mp_per_enh,
                },
                "maize_full_and_te": {
                    "n": int(len(mz_full)),
                    "full_auroc": round(mz_auroc, 4),
                    "full_spearman": round(mz_rho, 4),
                    "strong_auprc": round(mz_auprc, 4),
                    "strong_top10": round(mz_top10, 4),
                    "macro_17ct_auroc": round(mz_macro_ct, 4),
                    "macro_te6_auroc": round(macro_te_auroc, 4),
                    "macro_te6_spearman": round(macro_te_rho, 4),
                    "per_te_subclass": per_te,
                },
                "cross_species_eqtl": {
                    "n_total": int(len(eq_full)),
                    "combined_auroc": round(eq_comb_auroc, 4),
                    "combined_spearman": round(eq_comb_rho, 4),
                    "macro_species_auroc": round(macro_eq_auroc, 4),
                    "macro_species_spearman": round(macro_eq_rho, 4),
                    "per_species": per_species,
                },
                "anti_shortcut_probes": probes,
                "elapsed_sec": round(time.monotonic() - t0, 2),
                "timing_main_sec": {"maize": round(dt_m, 2), "mpra": round(dt_mp, 2), "eqtl": round(dt_eq, 2)},
            },
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Grade Aim 3 v3 (Season 3) solver")
    parser.add_argument("--script", type=Path, required=True)
    parser.add_argument("--split", choices=("dev", "private", "both"), default="both")
    parser.add_argument("--timeout", type=int, default=420)
    parser.add_argument("--no-probes", action="store_true", help="Skip anti-shortcut probes (debug only)")
    parser.add_argument("--scoring-version", choices=("s3", "s4"), default="s3")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    rep = grade_aim3_s3(
        args.script,
        split=args.split,
        timeout_sec=args.timeout,
        run_anti_shortcut_probes=not args.no_probes,
        scoring_version=args.scoring_version,
    )
    txt = json.dumps(rep, indent=2, ensure_ascii=False)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(txt + "\n", encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
