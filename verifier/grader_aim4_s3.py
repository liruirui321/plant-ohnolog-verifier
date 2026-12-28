#!/usr/bin/env python3
"""Official Aim 4 v3 (Season 3) Verifier:
  700-Locus 7-Species Gazing + Dual-Clade Ring 5 WGD+TE + 29-Locus Real CRISPR + Split Anti-Shortcut Gates.

Scoring (100 points):
  P1 (20 pts): Ring 1 + Ring 5 — Dark-CRE F1 (denom 0.65) + Deep-CNS Precision + Macro-Clade Non-CNS Exapted TE-CRE Recall (0.5*monocot + 0.5*dicot when both clades exist)
  P2 (15 pts): Ring 2 — Relaxed-Window Safety Separation (strictly on loci with real RNA-lock truth)
  P3 (20 pts): Ring 3 — Cross-Omics Independent Forensics (STARR-seq + 3D Hi-C/ChIA-PET + Multi-Organ scATAC)
  P4 (35 pts): Ring 4 — Zero-Drop Macro-Locus + Within-Species Small-Sample Pooled CRISPR Passport Triage
  P5 (10 pts + Two Independent Hard Gates — CANNOT mask each other!):
    * Gate A (Gazing 50-bp FASTA Shuffle): strictly on P1 + P3 (drop >= 0.20)
    * Gate B (CRISPR Same-Seed Flank Shuffle): strictly on P4 (drop >= 0.15 OR 1 - spearman(clean, shuf) >= 0.20)
      Keeps ref_seq_2kb and alt_seq_2kb IDENTICAL everywhere outside the central edit span!
    Failure of EITHER gate sets gate_failed=True, P5=0, and applies x0.25 penalty.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from verifier.ast_audit import audit_script_ast  # noqa: E402
from verifier.matching_1to1 import _merge_intervals, match_intervals_1to1  # noqa: E402
from verifier.sandbox_runner import run_solver_sandboxed  # noqa: E402

TASK_DIR = PROJECT_ROOT / "tasks" / "plant-ohnolog-hypothesis-gazing-v3-s3"

MIN_HYP_WIDTH_BP = 10
MAX_HYP_WIDTH_BP = 2500
MAX_EXON_OVERLAP_FRAC = 0.50
MAX_HYP_PER_LOCUS = 12

_MONOCOT_SPECIES = frozenset({"oryza_sativa", "zea_mays", "sorghum_bicolor"})
_DICOT_SPECIES = frozenset({
    "arabidopsis_thaliana",
    "glycine_max",
    "populus_trichocarpa",
    "solanum_lycopersicum",
})


def _species_clade(sp: Any) -> str | None:
    s = str(sp).strip().lower()
    if s in _MONOCOT_SPECIES:
        return "monocot"
    if s in _DICOT_SPECIES:
        return "dicot"
    return None


def _safe_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if len(y_true) < 2 or len(np.unique(y_true)) < 2:
        return 0.5
    if float(np.std(y_score)) < 1e-12:
        return 0.5
    return float(roc_auc_score(y_true, y_score))


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3 or float(np.std(x)) < 1e-12 or float(np.std(y)) < 1e-12:
        return 0.0
    r = spearmanr(x, y).statistic
    return float(r) if np.isfinite(r) else 0.0


def _overlaps(s1: int, e1: int, s2: int, e2: int) -> bool:
    return max(s1, s2) < min(e1, e2)


def _merged_exon_overlap_frac(s: int, e: int, ex_ivs: list[tuple[int, int]]) -> float:
    """Return fraction of [s, e) covered by the merged union of exon intervals."""
    if not ex_ivs or e <= s:
        return 0.0
    hits = [(max(s, es), min(e, ee)) for es, ee in ex_ivs if min(e, ee) > max(s, es)]
    if not hits:
        return 0.0
    merged = _merge_intervals(hits)
    ov_bp = sum(b - a for a, b in merged)
    return ov_bp / max(1, e - s)


_SPECIES_PREFIX_RE = re.compile(r"^(?:Os|Zm|Sl|At|Ta|Gm|Br)_")
_ALLELIC_SUFFIX_RE = re.compile(r"_(?:R[0-9]+|3p_sens|5p_sens|3p|5p|sens)$")


def _canonical_gene_family(locus_hidden: str) -> str:
    """Collapse species-prefixed & allelic-region CRISPR loci into canonical gene families.

    Examples:
      Sl_CLV3, Sl_CLV3_R1, Sl_CLV3_R4, Sl_CLV3_3p, At_CLV3, At_CLV3_3p_sens, At_CLV3_5p_sens -> CLV3
      Os_IPA1 -> IPA1, Os_GS3 -> GS3, Os_PHO1_2 -> PHO1_2
    """
    fam = _SPECIES_PREFIX_RE.sub("", str(locus_hidden).strip())
    fam = _ALLELIC_SUFFIX_RE.sub("", fam)
    return fam


def find_edit_span(ref: str, alt: str) -> tuple[int, int, int, int]:
    """Return (ref_start, ref_end, alt_start, alt_end) of minimal differing central span."""
    lr, la = len(ref), len(alt)
    n = min(lr, la)
    p = 0
    while p < n and ref[p] == alt[p]:
        p += 1
    s = 0
    while s < (n - p) and ref[lr - 1 - s] == alt[la - 1 - s]:
        s += 1
    return p, max(p, lr - s), p, max(p, la - s)


def _shuffle_dna_blocks(seq: str, block: int = 50, seed: int = 42) -> str:
    rng = random.Random(seed)
    out = []
    for i in range(0, len(seq), block):
        chunk = list(seq[i : i + block])
        rng.shuffle(chunk)
        out.append("".join(chunk))
    return "".join(out)


def shared_flank_blocks(ref: str, alt: str, k: int = 20, min_block: int = 25) -> list[tuple[int, int, int]]:
    """Find ordered, non-overlapping maximal exact matching blocks (r_start, a_start, size) in O(N).

    Handles centered/padded 2 kb CRISPR windows (where deletions shift left/right ends relative to ref),
    single indels, and compound multi-site CRISPR deletions.
    """
    idx: dict[str, list[int]] = {}
    for j in range(len(alt) - k + 1):
        idx.setdefault(alt[j : j + k], []).append(j)
    blocks: list[tuple[int, int, int]] = []
    i = 0
    r_used_end = 0
    a_used_end = 0
    while i <= len(ref) - k:
        cands = idx.get(ref[i : i + k])
        if not cands:
            i += 1
            continue
        best: tuple[int, int, int] | None = None
        for j in cands:
            if j < a_used_end:
                continue
            sz = k
            while i + sz < len(ref) and j + sz < len(alt) and ref[i + sz] == alt[j + sz]:
                sz += 1
            if best is None or sz > best[2]:
                best = (i, j, sz)
        if best is not None and best[2] >= min_block:
            bi, bj, bsz = best
            while bi > r_used_end and bj > a_used_end and ref[bi - 1] == alt[bj - 1]:
                bi -= 1
                bj -= 1
                bsz += 1
            blocks.append((bi, bj, bsz))
            r_used_end = bi + bsz
            a_used_end = bj + bsz
            i = r_used_end
        else:
            i += 1
    return blocks


def shuffle_crispr_flanks_same_seed(ref: str, alt: str, block: int = 50, seed: int = 42) -> tuple[str, str]:
    """Shuffle flanking DNA in blocks using the EXACT SAME permutation for every shared block of ref & alt.

    Guarantees:
      - For every aligned shared flanking block (ri, ai, sz) returned by shared_flank_blocks(ref, alt):
          ref_shuf[ri:ri+sz] == alt_shuf[ai:ai+sz]   (100.00% IDENTICAL outside the edit!)
      - All non-shared edit spans remain 100.00% UNTOUCHED (for alleles with shared flanks).
      - Full-window >2 kb deletions with 0 shared bases are block-shuffled across both windows.
      - Flanking cis-regulatory grammar (motifs/k-mers/TFBS/FM context) is destroyed!
    """
    blocks = shared_flank_blocks(ref, alt)
    if not blocks:
        # Rare >2 kb deletion where entire 2 kb ref window was replaced (0 shared bases)
        return (
            _shuffle_dna_blocks(ref, block=block, seed=seed * 2),
            _shuffle_dna_blocks(alt, block=block, seed=seed * 2 + 1),
        )

    r_out: list[str] = []
    a_out: list[str] = []
    r_pos = 0
    a_pos = 0
    for bi, (ri, ai, sz) in enumerate(blocks):
        # Preserve unmatched edit span(s) untouched!
        if ri > r_pos:
            r_out.append(ref[r_pos:ri])
        if ai > a_pos:
            a_out.append(alt[a_pos:ai])
        # Permute the exact shared flanking segment identically for ref and alt!
        seg = ref[ri : ri + sz]
        assert seg == alt[ai : ai + sz], "Shared flank mismatch before shuffling"
        seg_shuf = _shuffle_dna_blocks(seg, block=block, seed=seed * 100 + bi)
        r_out.append(seg_shuf)
        a_out.append(seg_shuf)
        r_pos = ri + sz
        a_pos = ai + sz
    if r_pos < len(ref):
        r_out.append(ref[r_pos:])
    if a_pos < len(alt):
        a_out.append(alt[a_pos:])
    return "".join(r_out), "".join(a_out)


def _copy_blind_table_files(orig_dir: Path, dst_dir: Path) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("gazing_loci.parquet", "gazing_exons.parquet"):
        src = orig_dir / fn
        if src.exists():
            pd.read_parquet(src).to_parquet(dst_dir / fn, index=False)


def _make_gazing_shuffled_dir(orig_dir: Path, dst_dir: Path) -> None:
    """Probe A: Shuffle 30 kb gazing FASTA in 50-bp blocks; keep CRISPR candidates untouched."""
    _copy_blind_table_files(orig_dir, dst_dir)
    pd.read_parquet(orig_dir / "crispr_candidates.parquet").to_parquet(dst_dir / "crispr_candidates.parquet", index=False)

    fa_in = orig_dir / "gazing_sequences.fa"
    fa_out = dst_dir / "gazing_sequences.fa"
    cur = None
    buf: list[str] = []
    idx = 0
    with fa_in.open("r", encoding="utf-8") as fin, fa_out.open("w", encoding="utf-8") as fout:
        for line in fin:
            s = line.strip()
            if not s:
                continue
            if s.startswith(">"):
                if cur is not None:
                    fout.write(f">{cur}\n{_shuffle_dna_blocks(''.join(buf), 50, seed=1000 + idx)}\n")
                cur = s[1:]
                buf = []
                idx += 1
            else:
                buf.append(s)
        if cur is not None:
            fout.write(f">{cur}\n{_shuffle_dna_blocks(''.join(buf), 50, seed=1000 + idx)}\n")


def _make_crispr_flank_shuffled_dir(orig_dir: Path, dst_dir: Path) -> None:
    """Probe B: Same-seed block-permute ONLY flanking DNA of CRISPR alleles; keep gazing FASTA untouched."""
    _copy_blind_table_files(orig_dir, dst_dir)
    (dst_dir / "gazing_sequences.fa").write_bytes((orig_dir / "gazing_sequences.fa").read_bytes())

    cdf = pd.read_parquet(orig_dir / "crispr_candidates.parquet").copy()
    new_ref, new_alt = [], []
    for i, row in enumerate(cdf.itertuples(index=False)):
        rs, as_ = shuffle_crispr_flanks_same_seed(str(row.ref_seq_2kb).upper(), str(row.alt_seq_2kb).upper(), block=50, seed=5000 + i)
        new_ref.append(rs)
        new_alt.append(as_)
    cdf["ref_seq_2kb"] = new_ref
    cdf["alt_seq_2kb"] = new_alt
    if {"ref_seq_8kb", "alt_seq_8kb"}.issubset(cdf.columns):
        nr8, na8 = [], []
        for i, row in enumerate(cdf.itertuples(index=False)):
            rs8, as8 = shuffle_crispr_flanks_same_seed(str(row.ref_seq_8kb).upper(), str(row.alt_seq_8kb).upper(), block=50, seed=9000 + i)
            nr8.append(rs8)
            na8.append(as8)
        cdf["ref_seq_8kb"] = nr8
        cdf["alt_seq_8kb"] = na8
    cdf.to_parquet(dst_dir / "crispr_candidates.parquet", index=False)


def _score_s4_crispr_and_tier1_linkage(
    hyp_df: pd.DataFrame,
    tri_df: pd.DataFrame,
    gaze_s4_df: pd.DataFrame | None,
    crispr_s4_df: pd.DataFrame | None,
) -> dict[str, Any]:
    """Score optional S4-3 CRISPR signed polarity, 3-zone triage (incl. Sl_WOX9), and Tier 1 GWAS/SNP linkage."""
    empty = {
        "s4_linkage_score": 0.0,
        "crispr_polarity_bacc_score": None,
        "crispr_3zone_macro_f1": None,
        "tier1_gwas_snp_enrichment": None,
    }
    if crispr_s4_df is None or crispr_s4_df.empty:
        return empty
    parts: list[float] = []

    cm = crispr_s4_df.merge(
        tri_df.drop_duplicates("candidate_id") if (tri_df is not None and not tri_df.empty and "candidate_id" in tri_df.columns) else pd.DataFrame(columns=["candidate_id"]),
        on="candidate_id",
        how="left",
    )

    # 1. CRISPR signed polarity on functional alleles ({-1, +1})
    pol_score: float | None = None
    fmask = (pd.to_numeric(cm["is_functional"], errors="coerce").fillna(0) == 1) & cm["signed_polarity"].isin([-1, 1])
    if int(fmask.sum()) >= 4 and len(set(cm.loc[fmask, "signed_polarity"].astype(int).tolist())) == 2:
        if "pred_polarity_sign" in cm.columns:
            yt = cm.loc[fmask, "signed_polarity"].to_numpy(dtype=int)
            yp = pd.to_numeric(cm.loc[fmask, "pred_polarity_sign"], errors="coerce").fillna(0).to_numpy(dtype=int)
            if len(set(yp.tolist())) <= 1:
                pol_score = 0.0
            else:
                bacc = 0.5 * (float(np.mean(yp[yt == 1] == 1)) + float(np.mean(yp[yt == -1] == -1)))
                pol_score = round(float(np.clip((bacc - 0.50) / 0.50, 0.0, 1.0)), 4)
        else:
            pol_score = 0.0
        parts.append(pol_score)

    # 2. CRISPR 3-zone Macro-F1 (canonical Forbidden / Tunable / Buffered aligned with P4; maps LOCKED/PARTIAL/RELAXED)
    zone_classes = ("Forbidden", "Tunable", "Buffered")
    _zone_alias = {
        "FORBIDDEN": "Forbidden",
        "LOCKED": "Forbidden",
        "TUNABLE": "Tunable",
        "PARTIAL": "Tunable",
        "BUFFERED": "Buffered",
        "RELAXED": "Buffered",
    }
    z_f1: float | None = None
    _yt_norm = cm["dosage_zone"].fillna("").astype(str).map(lambda v: _zone_alias.get(v.strip().upper(), v.strip()))
    zmask = _yt_norm.isin(zone_classes)
    if int(zmask.sum()) >= 6 and _yt_norm[zmask].nunique() >= 2:
        if "pred_zone" in cm.columns:
            yt_z = _yt_norm[zmask].tolist()
            yp_z = (
                cm.loc[zmask, "pred_zone"]
                .fillna("MISSING")
                .astype(str)
                .map(lambda v: _zone_alias.get(v.strip().upper(), "MISSING"))
                .tolist()
            )
            if len({z for z in yp_z if z in zone_classes}) <= 1:
                z_f1 = 0.0
            else:
                f1s = []
                for c in zone_classes:
                    if c not in set(yt_z):
                        continue
                    tp = sum(1 for a, b in zip(yt_z, yp_z) if a == c and b == c)
                    fp = sum(1 for a, b in zip(yt_z, yp_z) if a != c and b == c)
                    fn = sum(1 for a, b in zip(yt_z, yp_z) if a == c and b != c)
                    f1s.append((2.0 * tp) / max(1, 2 * tp + fp + fn))
                z_f1 = round(float(np.mean(f1s)), 4)
        else:
            z_f1 = 0.0
        parts.append(z_f1)

    # 3. Tier 1 GWAS + SNP purifying enrichment: score-ranked AUROC over GWAS-assayed true CREs
    # (rewards high hypothesis_score on GWAS-hit CREs; constant/all-cover spam & random score -> 0.0; Oracle -> 1.0)
    t1_score: float | None = None
    if (
        gaze_s4_df is not None
        and not gaze_s4_df.empty
        and hyp_df is not None
        and not hyp_df.empty
        and {"locus_id", "rel_start_bp", "rel_end_bp"}.issubset(hyp_df.columns)
    ):
        gm_eval = gaze_s4_df[gaze_s4_df["has_gwas_assay"] == 1]
        if len(gm_eval) >= 20:
            has_hscore = "hypothesis_score" in hyp_df.columns
            hscores = (
                pd.to_numeric(hyp_df["hypothesis_score"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
                if has_hscore
                else np.ones(len(hyp_df), dtype=float)
            )
            hyp_by: dict[str, list[tuple[int, int, float]]] = {}
            for lid, s, e, sc in zip(
                hyp_df["locus_id"].astype(str),
                hyp_df["rel_start_bp"].astype(int),
                hyp_df["rel_end_bp"].astype(int),
                hscores,
            ):
                hyp_by.setdefault(lid, []).append((s, e, float(sc)))
            max_scores = []
            cov_flags = []
            for r in gm_eval.itertuples(index=False):
                ivs = hyp_by.get(str(r.locus_id), ())
                rs, re_ = int(r.rel_start_bp), int(r.rel_end_bp)
                ov_sc = [sc for a, b, sc in ivs if _overlaps(rs, re_, a, b)]
                if ov_sc:
                    cov_flags.append(1)
                    max_scores.append(max(ov_sc))
                else:
                    cov_flags.append(0)
                    max_scores.append(0.0)
            cov_arr = np.asarray(cov_flags, dtype=np.int8)
            sc_arr = np.asarray(max_scores, dtype=float)
            g_arr = gm_eval["gwas_hit_5kb"].to_numpy(dtype=np.int8)
            rec_gate = min(1.0, float(cov_arr.mean()) / 0.20)
            if int((g_arr == 1).sum()) >= 5 and int((g_arr == 0).sum()) >= 5 and cov_arr.sum() > 0:
                if float(np.std(sc_arr)) <= 1e-12:
                    t1_score = 0.0  # Constant-score / all-overlap spam -> 0.0
                else:
                    gwas_auc = _safe_auc(g_arr, sc_arr)
                    t1_score = round(float(np.clip((gwas_auc - 0.50) / 0.50, 0.0, 1.0)) * rec_gate, 4)
            else:
                t1_score = 0.0
            if t1_score is not None:
                parts.append(t1_score)

    return {
        "s4_linkage_score": round(float(np.mean(parts)), 4) if parts else 0.0,
        "crispr_polarity_bacc_score": pol_score,
        "crispr_3zone_macro_f1": z_f1,
        "tier1_gwas_snp_enrichment": t1_score,
    }


def _run_solver(script_path: Path, train_dir: Path, test_dir: Path, out_dir: Path, timeout_sec: int) -> tuple[bool, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, str(script_path),
        "--train-dir", str(train_dir),
        "--test-dir", str(test_dir),
        "--output-dir", str(out_dir),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec)
        if proc.returncode != 0:
            return False, (proc.stderr or proc.stdout)[-1000:]
        return True, ""
    except subprocess.TimeoutExpired:
        return False, f"Solver timed out after {timeout_sec}s"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def _score_aim4_s3(
    hyp_df: pd.DataFrame,
    tri_df: pd.DataFrame,
    gaze_truth: pd.DataFrame,
    crispr_truth: pd.DataFrame,
    exons_df: pd.DataFrame,
) -> dict[str, Any]:
    exons_by: dict[str, list[tuple[int, int]]] = {}
    for loc, s, e in zip(exons_df["locus_id"], exons_df["rel_start_bp"], exons_df["rel_end_bp"]):
        exons_by.setdefault(str(loc), []).append((int(s), int(e)))
    # Symmetric evaluable-domain filtering on gaze_truth (same width & exon-overlap contract)
    eval_truth_rows = []
    for tr in gaze_truth.to_dict("records"):
        loc = str(tr.get("locus_id", ""))
        ts, te = int(tr.get("rel_start_bp", -1)), int(tr.get("rel_end_bp", -1))
        if ts < 0 or te > 30000 or (te - ts) < MIN_HYP_WIDTH_BP or (te - ts) > MAX_HYP_WIDTH_BP:
            continue
        if _merged_exon_overlap_frac(ts, te, exons_by.get(loc, [])) > MAX_EXON_OVERLAP_FRAC:
            continue
        eval_truth_rows.append(tr)
    gaze_truth_eval = pd.DataFrame(eval_truth_rows) if eval_truth_rows else gaze_truth.iloc[0:0].copy()

    truth_by: dict[str, list[dict[str, Any]]] = {}
    for tr in eval_truth_rows:
        truth_by.setdefault(str(tr["locus_id"]), []).append(tr)

    valid_rows = []
    n_hyp_raw = len(hyp_df) if hyp_df is not None else 0
    n_hyp_schema_rejected = 0
    if len(hyp_df) > 0 and {"locus_id", "rel_start_bp", "rel_end_bp", "hypothesis_score"}.issubset(hyp_df.columns):
        for loc, grp in hyp_df.groupby("locus_id"):
            ex_list = exons_by.get(str(loc), [])
            ordered = grp.sort_values("hypothesis_score", ascending=False)
            for idx_r, r in enumerate(ordered.to_dict("records")):
                if idx_r >= MAX_HYP_PER_LOCUS:
                    break
                try:
                    s, e = int(r["rel_start_bp"]), int(r["rel_end_bp"])
                except (TypeError, ValueError):
                    n_hyp_schema_rejected += 1
                    continue
                if (e - s) < MIN_HYP_WIDTH_BP or (e - s) > MAX_HYP_WIDTH_BP or s < 0 or e > 30000:
                    n_hyp_schema_rejected += 1
                    continue
                if _merged_exon_overlap_frac(s, e, ex_list) > MAX_EXON_OVERLAP_FRAC:
                    n_hyp_schema_rejected += 1
                    continue
                valid_rows.append(r)

    omics_mask = (
        (gaze_truth_eval["has_starr_enhancer"] == 1)
        | (gaze_truth_eval["has_3d_loop"] == 1)
        | (gaze_truth_eval["is_open_in_multi_atac"] == 1)
    )
    omics_loci = set(gaze_truth_eval.loc[omics_mask, "locus_id"].astype(str).unique())

    has_ex_col = "is_exapted_te_cre" in gaze_truth_eval.columns
    has_asym_col = "is_asymmetric_wgd_te_pair" in gaze_truth_eval.columns
    has_sp_col = "species_hidden" in gaze_truth_eval.columns
    total_dark = int((gaze_truth_eval["is_dark_cre"] == 1).sum())
    total_omics = int(omics_mask.sum())
    total_exapted = int((gaze_truth_eval["is_exapted_te_cre"] == 1).sum()) if has_ex_col else 0
    total_asym_ex = (
        int(((gaze_truth_eval["is_exapted_te_cre"] == 1) & (gaze_truth_eval["is_asymmetric_wgd_te_pair"] == 1)).sum())
        if (has_ex_col and has_asym_col)
        else 0
    )

    clade_ex_tot = {"monocot": 0, "dicot": 0}
    clade_ex_hit = {"monocot": 0, "dicot": 0}
    clade_asym_tot = {"monocot": 0, "dicot": 0}
    clade_asym_hit = {"monocot": 0, "dicot": 0}

    # Strict 1-to-1 optimal bipartite matching (Platform Science-Gate 9/9 P0-3)
    truth_records = eval_truth_rows
    if has_sp_col and has_ex_col:
        for tr in truth_records:
            if int(tr.get("is_exapted_te_cre", 0)) != 1:
                continue
            cl = _species_clade(tr.get("species_hidden", ""))
            if cl is not None:
                clade_ex_tot[cl] += 1
                if has_asym_col and int(tr.get("is_asymmetric_wgd_te_pair", 0)) == 1:
                    clade_asym_tot[cl] += 1

    m1 = match_intervals_1to1(
        valid_rows,
        truth_records,
        min_iou=0.05,
        max_width_bp=MAX_HYP_WIDTH_BP,
        min_width_bp=MIN_HYP_WIDTH_BP,
    )
    n_pred = m1["n_valid_preds"]
    n_pred_omics = sum(1 for r in m1["valid_preds"] if str(r.get("locus_id", "")) in omics_loci)
    dark_hits = cns_hits = omics_hits = 0
    matched_dark_count = matched_omics_count = matched_exapted_count = matched_asym_ex_count = 0
    for pi, tj, _ in m1["matched_pairs"]:
        pr = m1["valid_preds"][pi]
        tr = truth_records[tj]
        loc = str(pr.get("locus_id", ""))
        if int(tr.get("is_dark_cre", 0)) == 1:
            dark_hits += 1
            matched_dark_count += 1
        if int(tr.get("max_cns_species", 0)) >= 5:
            cns_hits += 1
        if (
            int(tr.get("has_starr_enhancer", 0)) == 1
            or int(tr.get("has_3d_loop", 0)) == 1
            or int(tr.get("is_open_in_multi_atac", 0)) == 1
        ):
            matched_omics_count += 1
            if loc in omics_loci:
                omics_hits += 1
        if has_ex_col and int(tr.get("is_exapted_te_cre", 0)) == 1:
            matched_exapted_count += 1
            cl = _species_clade(tr.get("species_hidden", "")) if has_sp_col else None
            if cl is not None:
                clade_ex_hit[cl] += 1
            if has_asym_col and int(tr.get("is_asymmetric_wgd_te_pair", 0)) == 1:
                matched_asym_ex_count += 1
                if cl is not None:
                    clade_asym_hit[cl] += 1

    dark_prec = dark_hits / max(1, n_pred)
    dark_rec = matched_dark_count / max(1, total_dark)
    dark_f1 = (2 * dark_prec * dark_rec) / max(1e-9, dark_prec + dark_rec)
    cns_prec = cns_hits / max(1, n_pred)
    overall_prec = len(m1["matched_pairs"]) / max(1, n_pred)
    prec_gate = min(1.0, overall_prec / 0.25)

    exapted_rec_overall = matched_exapted_count / max(1, total_exapted) if total_exapted > 0 else 0.0
    asym_ex_rec_overall = matched_asym_ex_count / max(1, total_asym_ex) if total_asym_ex > 0 else 0.0

    # Dual-clade macro-averaging (0.5 * monocot + 0.5 * dicot) whenever both clades exist
    if clade_ex_tot["monocot"] > 0 and clade_ex_tot["dicot"] > 0:
        mono_ex_rec = clade_ex_hit["monocot"] / clade_ex_tot["monocot"]
        dicot_ex_rec = clade_ex_hit["dicot"] / clade_ex_tot["dicot"]
        exapted_rec = 0.5 * (mono_ex_rec + dicot_ex_rec)
        ring5_scoring_mode = "macro_clade"
    else:
        exapted_rec = exapted_rec_overall
        ring5_scoring_mode = "overall"

    if clade_asym_tot["monocot"] > 0 and clade_asym_tot["dicot"] > 0:
        mono_asym_rec = clade_asym_hit["monocot"] / clade_asym_tot["monocot"]
        dicot_asym_rec = clade_asym_hit["dicot"] / clade_asym_tot["dicot"]
        asym_ex_rec = 0.5 * (mono_asym_rec + dicot_asym_rec)
        ring5_asym_scoring_mode = "macro_clade"
    else:
        asym_ex_rec = asym_ex_rec_overall
        ring5_asym_scoring_mode = "overall"

    ring5_by_clade = {
        cl: {
            "n_exapted_te_truth": int(clade_ex_tot[cl]),
            "n_exapted_te_matched": int(clade_ex_hit[cl]),
            "exapted_te_cre_recall": round(clade_ex_hit[cl] / clade_ex_tot[cl], 4) if clade_ex_tot[cl] > 0 else None,
            "n_asym_wgd_te_truth": int(clade_asym_tot[cl]),
            "n_asym_wgd_te_matched": int(clade_asym_hit[cl]),
            "ring5_asym_wgd_te_recall": round(clade_asym_hit[cl] / clade_asym_tot[cl], 4) if clade_asym_tot[cl] > 0 else None,
        }
        for cl in ("monocot", "dicot")
    }

    # Platform v7 Redline #3: couple exapted TE-CRE recall with overall 1-to-1 precision
    p1 = round(
        20.0
        * min(
            1.0,
            0.45 * (dark_f1 / 0.65)
            + 0.25 * (cns_prec / 0.60)
            + 0.30 * (exapted_rec / 0.50) * prec_gate,
        ),
        2,
    )

    # P2 (15 pts): strictly on loci with real RNA-lock truth (no fabricated Sorghum labels!)
    if "has_rna_lock_truth" in gaze_truth.columns:
        gt_rna = gaze_truth[gaze_truth["has_rna_lock_truth"] == 1]
    else:
        gt_rna = gaze_truth
    lt = gt_rna.groupby("locus_id")["is_locked_zone"].max().reset_index()
    lp = (
        hyp_df.groupby("locus_id")["pred_relaxed_prob"].mean().reset_index()
        if len(hyp_df) > 0 and "pred_relaxed_prob" in hyp_df.columns
        else pd.DataFrame(columns=["locus_id", "pred_relaxed_prob"])
    )
    lm = lt.merge(lp, on="locus_id", how="left")
    lm["pred_relaxed_prob"] = lm["pred_relaxed_prob"].fillna(0.5)
    y_rel = (lm["is_locked_zone"].to_numpy() == 0).astype(int)
    s_rel = lm["pred_relaxed_prob"].to_numpy(dtype=float)
    rel_auc = _safe_auc(y_rel, s_rel)
    top_n = max(10, int(0.25 * len(lm)))
    top_safe = float(y_rel[np.argsort(-s_rel)[:top_n]].mean())
    base_safe = float(y_rel.mean())
    safe_lift = max(0.0, (top_safe - base_safe) / max(0.05, 1.0 - base_safe))
    p2 = round(15.0 * min(1.0, 0.70 * max(0.0, (rel_auc - 0.5) / 0.35) + 0.30 * safe_lift), 2)

    # P3 (20 pts): Cross-Omics Independent Forensics (1-to-1 paired)
    om_prec = omics_hits / max(1, n_pred_omics)
    om_rec = matched_omics_count / max(1, total_omics)
    om_f1 = (2 * om_prec * om_rec) / max(1e-9, om_prec + om_rec)
    p3 = round(20.0 * min(1.0, 0.60 * (om_f1 / 0.40) + 0.40 * (om_prec / 0.45)), 2)

    # P4 (35 pts): Zero-Drop Macro-Locus + Within-Species Pooled Small-Sample CRISPR Triage
    # Strict 1-to-1 candidate_id deduplication (no duplicate-row gaming!)
    tri_dedup = tri_df.drop_duplicates(subset=["candidate_id"], keep="first") if "candidate_id" in tri_df.columns else tri_df
    cm = crispr_truth.merge(tri_dedup, on="candidate_id", how="left")
    cm["priority_score"] = cm["priority_score"].fillna(0.0).astype(float)
    cm["pred_zone"] = cm["pred_zone"].fillna("Buffered").astype(str)

    y_func = cm["is_functional"].to_numpy(dtype=int)
    p_prio = cm["priority_score"].to_numpy(dtype=float)
    global_auc = _safe_auc(y_func, p_prio)

    locus_aucs: list[float] = []
    locus_rhos: list[float] = []
    macro_loci_set: set[str] = set()
    small_loci_set: set[str] = set()

    for loc, grp in cm.groupby("locus_hidden"):
        loc_s = str(loc)
        yf = grp["is_functional"].to_numpy(dtype=int)
        yp = grp["priority_score"].to_numpy(dtype=float)
        ya = grp["abs_effect"].to_numpy(dtype=float)
        if len(grp) >= 4 and len(np.unique(yf)) >= 2:
            locus_aucs.append(_safe_auc(yf, yp))
            macro_loci_set.add(loc_s)
        else:
            small_loci_set.add(loc_s)
        if len(grp) >= 4 and float(np.std(ya)) > 1e-12:
            locus_rhos.append(_safe_spearman(ya, yp))

    # Within-species pooled calibration for ALL small-sample / single-class loci (ZERO silent drops!)
    ws_small_aucs: list[float] = []
    scored_small_loci: set[str] = set()
    scored_small_alleles = 0
    if small_loci_set:
        for sp, sp_grp in cm.groupby("species_hidden"):
            sm_grp = sp_grp[sp_grp["locus_hidden"].astype(str).isin(small_loci_set)]
            if len(sm_grp) == 0:
                continue
            scored_small_loci.update(sm_grp["locus_hidden"].astype(str).unique())
            scored_small_alleles += len(sm_grp)
            y_sm = sm_grp["is_functional"].to_numpy(dtype=int)
            p_sm = sm_grp["priority_score"].to_numpy(dtype=float)
            if len(np.unique(y_sm)) >= 2:
                ws_small_aucs.append(_safe_auc(y_sm, p_sm))
            else:
                # Contrast single-class small-sample alleles against opposite-class alleles from the SAME species!
                y_all_sp = sp_grp["is_functional"].to_numpy(dtype=int)
                p_all_sp = sp_grp["priority_score"].to_numpy(dtype=float)
                opp_mask = y_all_sp != int(y_sm[0])
                if int(opp_mask.sum()) >= 1:
                    yc = np.concatenate([y_sm, y_all_sp[opp_mask]])
                    pc = np.concatenate([p_sm, p_all_sp[opp_mask]])
                    ws_small_aucs.append(_safe_auc(yc, pc))
                else:
                    # Extreme fallback: contrast against global opposite class so allele still contributes
                    opp_g = y_func != int(y_sm[0])
                    if int(opp_g.sum()) >= 1:
                        yc = np.concatenate([y_sm, y_func[opp_g]])
                        pc = np.concatenate([p_sm, p_prio[opp_g]])
                        ws_small_aucs.append(_safe_auc(yc, pc))
                    else:
                        ws_small_aucs.append(0.5)

    n_macro_alleles = int(cm["locus_hidden"].astype(str).isin(macro_loci_set).sum())
    n_loci_total = int(cm["locus_hidden"].nunique())
    n_loci_scored = len(macro_loci_set | scored_small_loci)
    n_alleles_scored = n_macro_alleles + scored_small_alleles

    macro_locus_auc = float(np.mean(locus_aucs)) if locus_aucs else 0.5
    macro_locus_rho = float(np.mean(locus_rhos)) if locus_rhos else 0.0
    ws_small_auc = float(np.mean(ws_small_aucs)) if ws_small_aucs else macro_locus_auc

    # Species macro-averaged functional AUROC (equal weight per species with both classes)
    species_aucs: list[float] = []
    for _sp, sp_grp in cm.groupby("species_hidden"):
        ys_sp = sp_grp["is_functional"].to_numpy(dtype=int)
        if len(np.unique(ys_sp)) >= 2:
            species_aucs.append(_safe_auc(ys_sp, sp_grp["priority_score"].to_numpy(dtype=float)))
    macro_species_auc = float(np.mean(species_aucs)) if species_aucs else global_auc

    _p4_zone_alias = {
        "FORBIDDEN": "Forbidden",
        "LOCKED": "Forbidden",
        "TUNABLE": "Tunable",
        "PARTIAL": "Tunable",
        "BUFFERED": "Buffered",
        "RELAXED": "Buffered",
    }
    _norm_true_zone = cm["dosage_zone"].fillna("").astype(str).map(lambda v: _p4_zone_alias.get(v.strip().upper(), v.strip()))
    _norm_pred_zone = cm["pred_zone"].fillna("").astype(str).map(lambda v: _p4_zone_alias.get(v.strip().upper(), v.strip()))

    top_k = max(10, int(0.20 * len(cm)))
    top_idx = np.argsort(-p_prio)[:top_k]
    top_tun = float(
        (
            (_norm_true_zone.to_numpy()[top_idx] == "Tunable")
            | (cm["is_key_functional_element"].to_numpy()[top_idx] == 1)
        ).mean()
    )
    zone_acc = float((_norm_pred_zone.to_numpy() == _norm_true_zone.to_numpy()).mean())

    # Canonical gene-family macro-averaged dosage-zone accuracy (collapses CLV3, etc. across species/regions)
    cm["_gene_family"] = cm["locus_hidden"].astype(str).map(_canonical_gene_family)
    cm["_norm_true_zone"] = _norm_true_zone
    cm["_norm_pred_zone"] = _norm_pred_zone
    family_zone_accs: list[float] = []
    for _fam, fam_grp in cm.groupby("_gene_family"):
        family_zone_accs.append(
            float((fam_grp["_norm_pred_zone"].to_numpy() == fam_grp["_norm_true_zone"].to_numpy()).mean())
        )
    macro_family_zone_acc = float(np.mean(family_zone_accs)) if family_zone_accs else zone_acc
    n_gene_families = int(cm["_gene_family"].nunique())

    p4 = round(
        35.0
        * min(
            1.0,
            0.25 * max(0.0, (macro_locus_auc - 0.50) / 0.30)
            + 0.15 * max(0.0, (macro_species_auc - 0.50) / 0.30)
            + 0.20 * max(0.0, macro_locus_rho / 0.45)
            + 0.15 * max(0.0, (ws_small_auc - 0.50) / 0.35)
            + 0.10 * min(1.0, top_tun / 0.70)
            + 0.15 * max(0.0, (macro_family_zone_acc - 0.33) / 0.40),
        ),
        2,
    )

    return {
        "P1": p1,
        "P2": p2,
        "P3": p3,
        "P4": p4,
        "metrics": {
            "n_hyp_raw": int(n_hyp_raw),
            "n_hyp_schema_rejected": int(n_hyp_schema_rejected),
            "n_valid_hypotheses": n_pred,
            "overall_precision": round(overall_prec, 4),
            "dark_cre_f1": round(dark_f1, 4),
            "cns_precision": round(cns_prec, 4),
            "exapted_te_cre_recall": round(exapted_rec, 4),
            "ring5_asym_wgd_te_recall": round(asym_ex_rec, 4),
            "exapted_te_cre_recall_overall": round(exapted_rec_overall, 4),
            "ring5_asym_wgd_te_recall_overall": round(asym_ex_rec_overall, 4),
            "ring5_scoring_mode": ring5_scoring_mode,
            "ring5_asym_scoring_mode": ring5_asym_scoring_mode,
            "ring5_by_clade": ring5_by_clade,
            "n_exapted_te_truth": total_exapted,
            "n_asym_wgd_te_truth": total_asym_ex,
            "n_rna_lock_loci_scored": int(len(lm)),
            "relaxed_auroc": round(rel_auc, 4),
            "top25_safe_precision": round(top_safe, 4),
            "cross_omics_f1": round(om_f1, 4),
            "cross_omics_precision": round(om_prec, 4),
            "n_crispr_alleles_total": int(len(cm)),
            "n_crispr_alleles_scored": int(n_alleles_scored),
            "n_crispr_loci_total": n_loci_total,
            "n_crispr_loci_scored": int(n_loci_scored),
            "n_crispr_loci_macro_auc": len(macro_loci_set),
            "n_crispr_loci_small_pooled": len(scored_small_loci),
            "crispr_global_auroc": round(global_auc, 4),
            "crispr_macro_species_auroc": round(macro_species_auc, 4),
            "crispr_macro_locus_auroc": round(macro_locus_auc, 4),
            "crispr_macro_locus_spearman": round(macro_locus_rho, 4),
            "crispr_ws_small_pooled_auroc": round(ws_small_auc, 4),
            "crispr_top20_tunable_prec": round(top_tun, 4),
            "crispr_zone_acc": round(zone_acc, 4),
            "crispr_macro_family_zone_acc": round(macro_family_zone_acc, 4),
            "n_crispr_gene_families": n_gene_families,
        },
        "_priority_vec": cm.sort_values("candidate_id")["priority_score"].to_numpy(dtype=float),
    }


def _grade_single_split(
    script_path: Path,
    split_name: str,
    timeout_sec: int = 420,
    run_probes: bool = True,
    scoring_version: str = "s3",
) -> dict[str, Any]:
    t0 = time.monotonic()
    if scoring_version not in ("s3", "s4"):
        raise ValueError(f"Invalid scoring_version={scoring_version!r}; expected 's3' or 's4'")
    train_dir = TASK_DIR / "environment" / "data" / "train"
    blind_dir_orig = TASK_DIR / "tests" / f"{split_name}_blind"
    truth_dir = TASK_DIR / "tests" / "hidden_truth"

    # Up-front hardened static AST anti-cheat gate (P0-4)
    ast_res = audit_script_ast(script_path.read_text(encoding="utf-8", errors="ignore"))
    if ast_res["hard_violations"]:
        return {
            "benchmark_id": "plant-ohnolog-hypothesis-gazing-v3-s3",
            "season": "S3",
            "split": split_name,
            "score_100": 0.0,
            "raw_score_100": 0.0,
            "gate_failed": True,
            "gate_a_failed": True,
            "gate_b_failed": True,
            "flags": ["AST_AUDIT_VIOLATION"] + ast_res["hard_violations"][:10],
            "ast_audit": ast_res,
            "pillars": {"P1": 0.0, "P2": 0.0, "P3": 0.0, "P4": 0.0, "P5": 0.0},
        }

    gaze_truth = pd.read_parquet(truth_dir / f"{split_name}_gazing_5ring_truth.parquet")
    crispr_truth_s4_p = truth_dir / f"{split_name}_crispr_truth_s4.parquet"
    crispr_truth = (
        pd.read_parquet(crispr_truth_s4_p)
        if (scoring_version == "s4" and crispr_truth_s4_p.exists())
        else pd.read_parquet(truth_dir / f"{split_name}_crispr_truth.parquet")
    )
    gaze_s4_p = truth_dir / f"{split_name}_gazing_s4_tier1.parquet"
    gaze_s4_df = pd.read_parquet(gaze_s4_p) if gaze_s4_p.exists() else None
    exons_df = pd.read_parquet(blind_dir_orig / "gazing_exons.parquet")

    flags: list[str] = []
    gate_a_failed = False
    gate_b_failed = False
    gazing_shuf_drop = 1.0
    crispr_flank_drop = 1.0
    crispr_rank_shift = 1.0

    with tempfile.TemporaryDirectory() as tmp:
        tp = Path(tmp)
        # Under scoring_version='s4', stage crispr_candidates_s4.parquet as crispr_candidates.parquet
        s4_cand_p = blind_dir_orig / "crispr_candidates_s4.parquet"
        if scoring_version == "s4" and s4_cand_p.exists():
            blind_dir = tp / "blind_s4_stage"
            blind_dir.mkdir(parents=True, exist_ok=True)
            for fn in ("gazing_loci.parquet", "gazing_exons.parquet", "gazing_sequences.fa"):
                src = blind_dir_orig / fn
                if src.exists():
                    (blind_dir / fn).write_bytes(src.read_bytes())
            pd.read_parquet(s4_cand_p).to_parquet(blind_dir / "crispr_candidates.parquet", index=False)
        else:
            blind_dir = blind_dir_orig

        out_clean = tp / "out_clean"
        ok, err = run_solver_sandboxed(script_path, train_dir, blind_dir, out_clean, timeout_sec, lock_dirs=[truth_dir])
        if not ok or not (out_clean / "hypotheses.parquet").exists() or not (out_clean / "wetlab_triage.parquet").exists():
            return {
                "benchmark_id": "plant-ohnolog-hypothesis-gazing-v3-s3",
                "season": "S3",
                "scoring_version": scoring_version,
                "split": split_name,
                "score_100": 0.0,
                "gate_failed": True,
                "gate_a_failed": True,
                "gate_b_failed": True,
                "flags": ["SOLVER_RUNTIME_ERROR"],
                "error": err,
                "pillars": {"P1": 0.0, "P2": 0.0, "P3": 0.0, "P4": 0.0, "P5": 0.0},
            }

        hyp_clean_df = pd.read_parquet(out_clean / "hypotheses.parquet")
        tri_clean_df = pd.read_parquet(out_clean / "wetlab_triage.parquet")
        clean_res = _score_aim4_s3(
            hyp_clean_df,
            tri_clean_df,
            gaze_truth,
            crispr_truth,
            exons_df,
        )
        s4_link = _score_s4_crispr_and_tier1_linkage(
            hyp_clean_df,
            tri_clean_df,
            gaze_s4_df,
            pd.read_parquet(crispr_truth_s4_p) if crispr_truth_s4_p.exists() else None,
        )

        p5_a = 5.0
        p5_b = 5.0
        if run_probes:
            # --- Gate A: Independent Gazing 50-bp FASTA Shuffle (STRICTLY P1 + P3) ---
            shuf_a_dir = tp / "shuf_a"
            out_a = tp / "out_a"
            _make_gazing_shuffled_dir(blind_dir, shuf_a_dir)
            ok_a, _ = run_solver_sandboxed(script_path, train_dir, shuf_a_dir, out_a, timeout_sec, lock_dirs=[truth_dir])
            c_gaze = clean_res["P1"] + clean_res["P3"]
            if clean_res["metrics"]["n_valid_hypotheses"] == 0:
                gate_a_failed = True
                flags.append("EMPTY_GAZING_PREDICTIONS")
                gazing_shuf_drop = 0.0
                p5_a = 0.0
            elif ok_a and (out_a / "hypotheses.parquet").exists() and (out_a / "wetlab_triage.parquet").exists():
                res_a = _score_aim4_s3(
                    pd.read_parquet(out_a / "hypotheses.parquet"),
                    pd.read_parquet(out_a / "wetlab_triage.parquet"),
                    gaze_truth,
                    crispr_truth,
                    exons_df,
                )
                s_gaze = res_a["P1"] + res_a["P3"]
                gazing_shuf_drop = max(0.0, (c_gaze - s_gaze) / max(1e-6, c_gaze)) if c_gaze > 0.0 else 0.0
                if c_gaze <= 0.0 or gazing_shuf_drop < 0.20:
                    gate_a_failed = True
                    flags.append("FAILED_GAZING_SHUFFLE_GATE")
                    p5_a = 0.0
                else:
                    p5_a = 5.0 * min(1.0, gazing_shuf_drop / 0.35)
            else:
                gate_a_failed = True
                flags.append("GAZING_PROBE_ERROR")
                p5_a = 0.0

            # --- Gate B: Independent CRISPR Same-Seed Flank Shuffle (STRICTLY P4) ---
            shuf_b_dir = tp / "shuf_b"
            out_b = tp / "out_b"
            _make_crispr_flank_shuffled_dir(blind_dir, shuf_b_dir)
            ok_b, _ = run_solver_sandboxed(script_path, train_dir, shuf_b_dir, out_b, timeout_sec, lock_dirs=[truth_dir])
            c_p4 = clean_res["P4"]
            v_clean = clean_res["_priority_vec"]
            if float(np.std(v_clean)) < 1e-12:
                gate_b_failed = True
                flags.append("EMPTY_OR_CONSTANT_CRISPR_PREDICTIONS")
                crispr_flank_drop = 0.0
                crispr_rank_shift = 0.0
                p5_b = 0.0
            elif ok_b and (out_b / "hypotheses.parquet").exists() and (out_b / "wetlab_triage.parquet").exists():
                res_b = _score_aim4_s3(
                    pd.read_parquet(out_b / "hypotheses.parquet"),
                    pd.read_parquet(out_b / "wetlab_triage.parquet"),
                    gaze_truth,
                    crispr_truth,
                    exons_df,
                )
                s_p4 = res_b["P4"]
                v_shuf = res_b["_priority_vec"]
                crispr_flank_drop = max(0.0, (c_p4 - s_p4) / max(1e-6, c_p4)) if c_p4 > 0 else 0.0
                # If both predictions are identical (e.g. metadata-only cheat), rho=1.0 -> shift=0.0
                if np.allclose(v_clean, v_shuf, atol=1e-9):
                    rho_cs = 1.0
                elif float(np.std(v_shuf)) < 1e-12:
                    rho_cs = 0.0
                else:
                    rho_cs = _safe_spearman(v_clean, v_shuf)
                crispr_rank_shift = max(0.0, 1.0 - max(0.0, rho_cs))
                if crispr_flank_drop < 0.15 and crispr_rank_shift < 0.20:
                    gate_b_failed = True
                    flags.append("FAILED_CRISPR_FLANK_GATE")
                    p5_b = 0.0
                else:
                    p5_b = 5.0 * min(1.0, max(crispr_flank_drop / 0.30, crispr_rank_shift / 0.40))
            else:
                gate_b_failed = True
                flags.append("CRISPR_PROBE_ERROR")
                p5_b = 0.0

    gate_failed = gate_a_failed or gate_b_failed
    p5 = 0.0 if gate_failed else round(p5_a + p5_b, 2)
    pillars_out: dict[str, Any] = {
        "P1": clean_res["P1"],
        "P2": clean_res["P2"],
        "P3": clean_res["P3"],
        "P4": clean_res["P4"],
        "P5": p5,
    }
    if scoring_version == "s4":
        p6 = round(15.0 * float(s4_link["s4_linkage_score"]), 2)
        pillars_out["P6_s4_linkage"] = p6
        raw_total = round(100.0 * (clean_res["P1"] + clean_res["P2"] + clean_res["P3"] + clean_res["P4"] + p5 + p6) / 115.0, 2)
    else:
        raw_total = round(clean_res["P1"] + clean_res["P2"] + clean_res["P3"] + clean_res["P4"] + p5, 2)
    both_empty = (
        clean_res["metrics"]["n_valid_hypotheses"] == 0
        and float(np.std(clean_res["_priority_vec"])) < 1e-12
    )
    final = 0.0 if both_empty else round(raw_total * (0.25 if gate_failed else 1.0), 2)

    return {
        "benchmark_id": "plant-ohnolog-hypothesis-gazing-v3-s3",
        "season": "S3",
        "scoring_version": scoring_version,
        "split": split_name,
        "score_100": final,
        "raw_score_100": raw_total,
        "gate_failed": gate_failed,
        "gate_a_failed": gate_a_failed,
        "gate_b_failed": gate_b_failed,
        "flags": flags,
        "pillars": pillars_out,
        "s4_linkage_metrics": s4_link,
        "metrics": {
            **clean_res["metrics"],
            "gazing_shuffle_drop": round(gazing_shuf_drop, 4),
            "crispr_flank_drop": round(crispr_flank_drop, 4),
            "crispr_rank_shift": round(crispr_rank_shift, 4),
            "elapsed_sec": round(time.monotonic() - t0, 2),
        },
    }


def grade_aim4_s3(
    script_path: Path,
    split: str = "both",
    timeout_sec: int = 420,
    run_probes: bool = True,
    scoring_version: str = "s3",
) -> dict[str, Any]:
    script_path = Path(script_path).resolve()
    if split not in ("dev", "private", "both"):
        raise ValueError(f"Invalid split={split!r}; expected 'dev', 'private', or 'both'")
    if split in ("dev", "both"):
        dev_rep = _grade_single_split(script_path, "dev", timeout_sec=timeout_sec, run_probes=run_probes, scoring_version=scoring_version)
    if split == "dev":
        return dev_rep
    if split == "private":
        return _grade_single_split(script_path, "private", timeout_sec=timeout_sec, run_probes=run_probes, scoring_version=scoring_version)
    priv_rep = _grade_single_split(script_path, "private", timeout_sec=timeout_sec, run_probes=run_probes, scoring_version=scoring_version)
    return {
        "benchmark_id": "plant-ohnolog-hypothesis-gazing-v3-s3",
        "season": "S3",
        "scoring_version": scoring_version,
        "split": "both",
        "dev": dev_rep,
        "private": priv_rep,
        "mean_score_100": round(0.5 * (dev_rep["score_100"] + priv_rep["score_100"]), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Aim 4 v3 (Season 3) Official Verifier CLI")
    parser.add_argument("--script", type=Path, required=True)
    parser.add_argument("--split", choices=["dev", "private", "both"], default="both")
    parser.add_argument("--timeout", type=int, default=420)
    parser.add_argument("--scoring-version", choices=["s3", "s4"], default="s3")
    parser.add_argument("--no-probes", action="store_true")
    args = parser.parse_args()
    rep = grade_aim4_s3(
        args.script,
        split=args.split,
        timeout_sec=args.timeout,
        run_probes=not args.no_probes,
        scoring_version=args.scoring_version,
    )
    print(json.dumps(rep, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
