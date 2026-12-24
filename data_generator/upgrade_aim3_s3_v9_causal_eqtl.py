#!/usr/bin/env python3
"""Idempotent S3-v9 Aim 3 Arabidopsis Causal-CRE eQTL Alignment.

Aligns *Arabidopsis thaliana* cis-eQTLs across ALL splits:
  - ``tasks/plant-cre-variant-effect-v3-s3/environment/data/train_public/train_cross_species_eqtl.parquet``
    (``dicot_arabidopsis`` rows; ``monocot_rice`` 1,400 rows kept 100% untouched)
  - ``tasks/plant-cre-variant-effect-v3-s3/tests/{dev,private,both}/eqtl_sp1/{blind_data,hidden_truth}/``
  - ``tasks/plant-cre-variant-effect-v3-s3/tests/{dev,private,both}/eqtl_combined/{blind_data,hidden_truth}/``
    (Rice ``eqtl_sp2`` rows kept 100% untouched: dev=644, private=588, both=1,232)

Standard:
  - ``cre4``: ``(|dist_to_peak_bp| <= 250) | (in_cns > 0) | (in_hic_loop > 0) | (starr_activity > 0)``
  - Prioritizes ``|dist_to_peak_bp| <= 250`` directly from the raw Kawakatsu *Cell* 2016
    (GSE80744 RNA-seq + 1001 Genomes v3.1 HDF5 + 10 IBS kinship PCs + Ensembl r63 VCF) pool,
    matching Rice's 100% ATAC-peak-proximal causal-CRE enrichment.
  - Strict zero variant_id overlap, zero target_gene_id overlap, AND strict >10,000 bp
    coordinate separation across train / dev / private (and pairwise >10 kb within each split).
  - Exact 50/50 ``+1/-1`` and 12-way ``ref>alt`` mutation-sign balance in every split
    (train, dev, private, both).
  - 100.0% TAIR10 FASTA ``ref_seq_2kb[1000] == ref_allele`` and ``alt_seq_2kb[1000] == alt_allele``.
  - Preserves ``dev`` species anonymization (``sp1`` / ``sp2``) and Maize ``train_public/variants.parquet`` (25,490 rows).
  - Updates ``train_cross_species_eqtl_audit.json`` with exact S3-v9 counts, CRE enrichment rates,
    overlap audits (0), and GC balance AUROC.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "data_generator") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "data_generator"))

from build_aim3_cross_species_blind import (  # noqa: E402
    FLANK_BP,
    RAW_EQTL_DIR,
    SSD_ROOT,
    extract_2kb_windows,
    load_arabidopsis_context_tracks,
    load_fasta_gz,
    nearest_peak_stats,
    parse_gff3_genes_and_cds,
    point_in_intervals,
    query_cns_point,
)
from upgrade_aim3_s3_v8_debias import (  # noqa: E402
    ATH_CNS_ZIP,
    AUDIT_JSON_PATH,
    FINAL_TRAIN_COLS,
    MIN_DIST_BP,
    OUT_TRAIN_PATH,
    TASK_DIR,
    TRAIN_PUBLIC_DIR,
    UNIFIED_19_COLS,
    _load_cns_with_species,
    _lookup_ath_vcf_alleles,
)

SEED = 20261223
DEV_CHROMS = ("1", "2", "3")
PRV_CHROMS = ("4", "5")
PEAK_DIST_THRESH = 250.0

TARGET_TRAIN_ATH = 1400
TARGET_DEV_ATH = 880
TARGET_PRV_ATH = 946

MIN_TRAIN_ATH = 1400
MIN_DEV_ATH = 400
MIN_PRV_ATH = 400

TRUTH_COLS = [
    "variant_id",
    "species_label",
    "target_gene_id",
    "dist_to_tss_bp",
    "effect_beta",
    "effect_sign",
    "abs_effect",
    "is_strong_effect",
    "neg_log10_pval",
    "fdr",
]


def cre4_mask(df: pd.DataFrame) -> np.ndarray:
    """Boolean mask for cis-CRE causal-enriched standard (cre4)."""
    return (
        (np.abs(df["dist_to_peak_bp"].to_numpy(dtype=np.float64)) <= PEAK_DIST_THRESH)
        | (df["in_cns"].to_numpy(dtype=np.float64) > 0.0)
        | (df["in_hic_loop"].to_numpy(dtype=np.float64) > 0.0)
        | (df["starr_activity"].to_numpy(dtype=np.float64) > 0.0)
    )


def _auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.int8)
    y_score = np.asarray(y_score, dtype=np.float64)
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diffs = pos[:, None] - neg[None, :]
    return float((np.sum(diffs > 0) + 0.5 * np.sum(diffs == 0)) / (len(pos) * len(neg)))


def _gc_balance_auroc(df: pd.DataFrame, effect_sign: np.ndarray) -> float:
    gc = np.fromiter(
        ((s.count("G") + s.count("C")) / max(len(s), 1) for s in df["ref_seq_2kb"].astype(str).str.upper()),
        dtype=np.float64,
        count=len(df),
    )
    return round(_auroc((np.asarray(effect_sign) > 0).astype(np.int8), gc), 4)


def _norm_chrom(ch: str) -> str:
    return str(ch).replace("Chr", "").replace("chr", "").lstrip("0")


def _merge_iv_arrays(ivs: list[tuple[int, int]]) -> tuple[np.ndarray, np.ndarray]:
    if not ivs:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    ivs = sorted(ivs)
    merged: list[tuple[int, int]] = []
    for s, e in ivs:
        if merged and s <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return (
        np.asarray([x[0] for x in merged], dtype=np.int64),
        np.asarray([x[1] for x in merged], dtype=np.int64),
    )


def _in_iv_vec(pos: np.ndarray, starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    if len(starts) == 0:
        return np.zeros(len(pos), dtype=bool)
    idx = np.searchsorted(starts, pos, side="right") - 1
    return (idx >= 0) & (pos <= ends[np.maximum(idx, 0)])


def _greedy_thin_10kb(df: pd.DataFrame, min_dist_bp: int = MIN_DIST_BP) -> pd.DataFrame:
    """Keep strongest eGene per >10 kb physical window across the full genome."""
    ordered = df.sort_values(
        ["neg_log10_pval", "chrom_raw", "pos_bp"],
        ascending=[False, True, True],
    ).reset_index(drop=True)
    kept_idx: list[int] = []
    kept_pos: dict[str, list[int]] = {}
    for row in ordered.itertuples():
        ch = str(row.chrom_raw)
        pos = int(row.pos_bp)
        arr = kept_pos.get(ch)
        if arr is not None:
            too_close = False
            for kp in arr:
                if abs(kp - pos) <= min_dist_bp:
                    too_close = True
                    break
            if too_close:
                continue
        kept_idx.append(int(row.Index))
        kept_pos.setdefault(ch, []).append(pos)
    return ordered.iloc[kept_idx].reset_index(drop=True)


def _pair_12way(df: pd.DataFrame) -> list[tuple[float, str, int, int]]:
    """Build strongest (pos_idx, neg_idx) pairs within each of the 12 ref>alt mutation classes."""
    tmp = df.copy()
    tmp["_mut"] = tmp["ref_allele"].astype(str) + ">" + tmp["alt_allele"].astype(str)
    pairs: list[tuple[float, str, int, int]] = []
    for mut, grp in tmp.groupby("_mut", sort=True):
        pos_g = grp[grp["effect_sign"] == 1].sort_values(
            ["neg_log10_pval", "chrom_raw", "pos_bp"], ascending=[False, True, True]
        )
        neg_g = grp[grp["effect_sign"] == -1].sort_values(
            ["neg_log10_pval", "chrom_raw", "pos_bp"], ascending=[False, True, True]
        )
        k = min(len(pos_g), len(neg_g))
        pos_idxs = pos_g.index.to_list()
        neg_idxs = neg_g.index.to_list()
        pos_nlps = pos_g["neg_log10_pval"].to_numpy(dtype=np.float64)
        neg_nlps = neg_g["neg_log10_pval"].to_numpy(dtype=np.float64)
        for r in range(k):
            score = float(min(pos_nlps[r], neg_nlps[r]))
            pairs.append((score, str(mut), int(pos_idxs[r]), int(neg_idxs[r])))
    pairs.sort(key=lambda x: (-x[0], x[1], x[2], x[3]))
    return pairs


def _select_balanced_subset(df: pd.DataFrame, target_total: int, seed: int) -> pd.DataFrame:
    """Select up to target_total (even) exact 12-way mutation-sign balanced rows."""
    assert target_total % 2 == 0
    pairs = _pair_12way(df)
    take = min(len(pairs), target_total // 2)
    idxs: list[int] = []
    for _score, _mut, pi, ni in pairs[:take]:
        idxs.append(pi)
        idxs.append(ni)
    sub = df.loc[idxs].copy().reset_index(drop=True)
    rng = np.random.default_rng(seed)
    return sub.iloc[rng.permutation(len(sub))].reset_index(drop=True)


def _select_balanced_filter_fallback(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Fallback: filter existing split to exact 50/50 +1/-1 balance (maximizing CRE rows)."""
    pos = df[df["effect_sign"] == 1].sort_values("neg_log10_pval", ascending=False)
    neg = df[df["effect_sign"] == -1].sort_values("neg_log10_pval", ascending=False)
    k = min(len(pos), len(neg))
    out = pd.concat([pos.head(k), neg.head(k)], ignore_index=True)
    rng = np.random.default_rng(seed)
    return out.iloc[rng.permutation(len(out))].reset_index(drop=True)


def _compute_bh_fdr(pvals: np.ndarray) -> np.ndarray:
    n = len(pvals)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    order = np.argsort(pvals, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.arange(1, n + 1, dtype=np.float64)
    fdr = np.minimum(1.0, pvals * n / ranks)
    # Enforce monotonicity from largest to smallest rank
    fdr_sorted = fdr[order]
    fdr_sorted = np.minimum.accumulate(fdr_sorted[::-1])[::-1]
    out = np.empty(n, dtype=np.float64)
    out[order] = fdr_sorted
    return out


def _annotate_ath_context(
    df: pd.DataFrame,
    atac: dict[str, list[tuple[int, int]]],
    ath_cns: dict[str, tuple[list[int], list[int], list[int], list[int]]],
    loop_iv: dict[str, tuple[list[int], list[int]]],
    starr_iv: dict[str, tuple[list[int], list[int]]],
) -> pd.DataFrame:
    out = df.copy().reset_index(drop=True)
    d_pk, l_pk, c_pk, in_cns, cns_sp, in_loop, starr = [], [], [], [], [], [], []
    for ch, pos in zip(out["chrom_raw"].astype(str), out["pos_bp"].astype(int)):
        dp, lp, cp = nearest_peak_stats(pos, atac[ch])
        d_pk.append(dp)
        l_pk.append(lp)
        c_pk.append(cp)
        ic, sc = query_cns_point(pos, ath_cns[ch])
        in_cns.append(ic)
        cns_sp.append(sc)
        in_loop.append(1.0 if point_in_intervals(pos, *loop_iv[ch]) else 0.0)
        starr.append(1.0 if point_in_intervals(pos, *starr_iv[ch]) else 0.0)

    out["chrom"] = "chr" + out["chrom_raw"].astype(str)
    out["cell_type"] = "leaf"
    out["dist_to_peak_bp"] = np.asarray(d_pk, dtype=np.float32)
    out["peak_len_bp"] = np.asarray(l_pk, dtype=np.float32)
    out["dist_to_peak_center_bp"] = np.asarray(c_pk, dtype=np.float32)
    out["peak_open_frac_target_ct"] = np.where(out["dist_to_peak_bp"] == 0.0, 0.5, 0.05).astype(np.float32)
    out["peak_open_frac_mean_all_ct"] = out["peak_open_frac_target_ct"]
    out["peak_ct_specificity_tau"] = np.zeros(len(out), dtype=np.float32)
    out["peak_ct_zscore"] = np.zeros(len(out), dtype=np.float32)
    out["in_cns"] = np.asarray(in_cns, dtype=np.float32)
    out["cns_species_count"] = np.asarray(cns_sp, dtype=np.float32)
    out["in_hic_loop"] = np.asarray(in_loop, dtype=np.float32)
    out["starr_activity"] = np.asarray(starr, dtype=np.float32)
    return out


def _scan_kawakatsu_cre_pool() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Scan full Kawakatsu Cell 2016 + 1001G HDF5 for |dist_to_peak_bp| <= 250 cis-eQTLs."""
    print("[1/5] Scanning raw Kawakatsu Cell 2016 + 1001G HDF5 for peak<=250 bp cis-eQTLs...")
    ath_1001_dir = RAW_EQTL_DIR / "ath_1001g"
    expr_path = ath_1001_dir / "GSE80744_ath1001_tx_norm_2016-04-21-UQ_gNorm_normCounts_k4.tsv.gz"
    snp_h5 = ath_1001_dir / "1001_SNP_MATRIX" / "imputed_snps_binary.hdf5"
    kin_h5 = ath_1001_dir / "1001_SNP_MATRIX" / "kinship_ibs_mac5.hdf5"
    vcf_gz = ath_1001_dir / "arabidopsis_thaliana.vcf.gz"

    for req_p in (expr_path, snp_h5, kin_h5, vcf_gz):
        if not req_p.exists():
            raise FileNotFoundError(f"Missing required Arabidopsis input: {req_p}")

    chroms = {str(c) for c in range(1, 6)}
    fasta = load_fasta_gz(
        SSD_ROOT / "arabidopsis_thaliana/reference/Arabidopsis_thaliana.TAIR10.dna.toplevel.fa.gz",
        chroms,
    )
    genes, cds_iv = parse_gff3_genes_and_cds(
        SSD_ROOT / "arabidopsis_thaliana/reference/Arabidopsis_thaliana.TAIR10.63.gff3.gz",
        chroms,
    )
    atac, _cns_bin, loop_iv, starr_iv = load_arabidopsis_context_tracks()
    ath_cns = _load_cns_with_species(ATH_CNS_ZIP, chroms)

    expr_df = pd.read_csv(expr_path, sep="\t", index_col=0)
    expr_acc_map = {str(c).lstrip("X"): i for i, c in enumerate(expr_df.columns)}

    with h5py.File(snp_h5, "r") as hf, h5py.File(kin_h5, "r") as kf:
        h5_accs = [x.decode("ascii") if isinstance(x, bytes) else str(x) for x in hf["accessions"][:]]
        kin_accs = [x.decode("ascii") if isinstance(x, bytes) else str(x) for x in kf["accessions"][:]]
        assert h5_accs == kin_accs, "HDF5 SNP and kinship accession order mismatch!"

        # Verify Col-0 (6909) polarity = 0 (TAIR10 REF)
        if "6909" in h5_accs:
            col0_i = h5_accs.index("6909")
            r0, _r1 = hf["positions"].attrs["chr_regions"][0]
            col0_sample = hf["snps"][r0 : r0 + 50_000, col0_i]
            assert float((col0_sample == 0).mean()) > 0.999, "Unexpected Col-0 genotype polarity!"

        common_accs = [a for a in h5_accs if a in expr_acc_map]
        n_samples = len(common_accs)
        h5_pos_map = {a: i for i, a in enumerate(h5_accs)}
        h5_idx = np.asarray([h5_pos_map[a] for a in common_accs], dtype=np.int64)
        ex_idx = np.asarray([expr_acc_map[a] for a in common_accs], dtype=np.int64)
        print(f"    Matched RNA-seq x 1001G accessions: {n_samples}")

        kin_full = kf["kinship"][:]
        K_sub = kin_full[np.ix_(h5_idx, h5_idx)].astype(np.float64)
        K_sub = 0.5 * (K_sub + K_sub.T)
        K_c = K_sub - K_sub.mean(axis=1, keepdims=True) - K_sub.mean(axis=0, keepdims=True) + K_sub.mean()
        _eigvals, eigvecs = np.linalg.eigh(K_c)
        n_pcs = 10
        pcs = eigvecs[:, -n_pcs:]
        C_mat = np.column_stack([np.ones(n_samples, dtype=np.float64), pcs])
        Q_cov, _ = np.linalg.qr(C_mat)
        df_resid = n_samples - C_mat.shape[1] - 1

        raw_expr = expr_df.to_numpy(dtype=np.float64)[:, ex_idx]
        nz_frac = (raw_expr > 0).mean(axis=1)
        log_expr = np.log2(raw_expr + 1.0)
        gene_ids = expr_df.index.astype(str).tolist()

        expr_by_chr: dict[str, tuple[np.ndarray, list[str], np.ndarray, np.ndarray]] = {}
        chr_lists: dict[str, list[tuple[int, str, np.ndarray]]] = {c: [] for c in chroms}
        for i, gid in enumerate(gene_ids):
            if gid not in genes or nz_frac[i] < 0.50:
                continue
            y = log_expr[i]
            if np.std(y) < 0.25:
                continue
            y_res = y - Q_cov @ (Q_cov.T @ y)
            if np.std(y_res) < 0.15:
                continue
            gch, tss, _st, _gs, _ge = genes[gid]
            chr_lists[gch].append((tss, gid, y_res))

        for c in chroms:
            lst = sorted(chr_lists[c], key=lambda x: x[0])
            t_arr = np.asarray([x[0] for x in lst], dtype=np.int64)
            g_arr = [x[1] for x in lst]
            y_mat = np.stack([x[2] for x in lst], axis=0) if lst else np.zeros((0, n_samples), dtype=np.float64)
            y_ss = np.sum(y_mat * y_mat, axis=1)
            expr_by_chr[c] = (t_arr, g_arr, y_mat, y_ss)

        total_genes = sum(len(v[0]) for v in expr_by_chr.values())
        print(f"    Expressed TAIR10 genes scanned: {total_genes:,}")

        CIS_WINDOW = 15_000
        MIN_MAF = 0.05
        PVAL_THRESH = 1e-4
        t_crit = float(stats.t.isf(PVAL_THRESH / 2.0, df_resid))
        r2_min = (t_crit * t_crit) / (t_crit * t_crit + df_resid)

        chr_regions = hf["positions"].attrs["chr_regions"]
        chr_names = [x.decode("ascii") if isinstance(x, bytes) else str(x) for x in hf["positions"].attrs["chrs"]]
        positions_ds = hf["positions"]
        snps_ds = hf["snps"]

        best_per_gene: dict[str, dict[str, Any]] = {}
        n_sig_pairs = 0
        n_snps_tested = 0
        CHUNK = 25_000

        for ch, (reg_lo, reg_hi) in zip(chr_names, chr_regions):
            if ch not in chroms:
                continue
            t_arr, g_arr, y_mat, y_ss = expr_by_chr[ch]
            if len(t_arr) == 0:
                continue
            cds_s_arr = np.asarray(cds_iv[ch][0], dtype=np.int64)
            cds_e_arr = np.asarray(cds_iv[ch][1], dtype=np.int64)
            pk_s_arr, pk_e_arr = _merge_iv_arrays([(s - 250, e + 250) for s, e in atac[ch]])

            ch_pos = positions_ds[int(reg_lo) : int(reg_hi)]
            lo_g = np.searchsorted(t_arr, ch_pos - CIS_WINDOW, side="left")
            hi_g = np.searchsorted(t_arr, ch_pos + CIS_WINDOW, side="right")
            in_cis = lo_g < hi_g
            in_cds = _in_iv_vec(ch_pos, cds_s_arr, cds_e_arr)
            in_p250 = _in_iv_vec(ch_pos, pk_s_arr, pk_e_arr)

            cand_mask = in_cis & (~in_cds) & in_p250
            print(f"    chr{ch}: {int(cand_mask.sum()):,}/{len(ch_pos):,} non-coding cis-window peak<=250bp SNPs")

            for start in range(0, len(ch_pos), CHUNK):
                end = min(len(ch_pos), start + CHUNK)
                cm = cand_mask[start:end]
                if not np.any(cm):
                    continue
                local_rel = np.flatnonzero(cm)
                block = snps_ds[int(reg_lo) + start : int(reg_lo) + end, :][local_rel, :][:, h5_idx]
                af = block.mean(axis=1)
                maf_ok = (af >= MIN_MAF) & (af <= 1.0 - MIN_MAF)
                if not np.any(maf_ok):
                    continue
                local_rel = local_rel[maf_ok]
                G = block[maf_ok].astype(np.float64)
                af = af[maf_ok]
                pos_sub = ch_pos[start + local_rel]
                lo_sub = lo_g[start + local_rel]
                hi_sub = hi_g[start + local_rel]
                n_snps_tested += len(pos_sub)

                G_res = G - (G @ Q_cov) @ Q_cov.T
                g_ss = np.sum(G_res * G_res, axis=1)

                for k in range(len(pos_sub)):
                    gs = float(g_ss[k])
                    if gs < 1e-6:
                        continue
                    lo_k, hi_k = int(lo_sub[k]), int(hi_sub[k])
                    xy = y_mat[lo_k:hi_k] @ G_res[k]
                    r2 = (xy * xy) / (gs * y_ss[lo_k:hi_k] + 1e-18)
                    hits = np.flatnonzero((r2 >= r2_min) & (r2 < 0.9999))
                    if len(hits) == 0:
                        continue
                    pos_k = int(pos_sub[k])
                    maf_k = float(min(af[k], 1.0 - af[k]))
                    for h in hits:
                        gi = lo_k + int(h)
                        r2_v = float(r2[h])
                        beta = float(xy[h] / gs)
                        t_stat = np.sqrt(r2_v * df_resid / max(1.0 - r2_v, 1e-12))
                        pval = float(2.0 * stats.t.sf(t_stat, df_resid))
                        if pval >= PVAL_THRESH:
                            continue
                        n_sig_pairs += 1
                        gid = g_arr[gi]
                        nlp = float(-np.log10(max(pval, 1e-300)))
                        prev = best_per_gene.get(gid)
                        if prev is None or nlp > prev["neg_log10_pval"]:
                            best_per_gene[gid] = {
                                "chrom_raw": ch,
                                "pos_bp": pos_k,
                                "target_gene_id": gid,
                                "dist_to_tss_bp": int(abs(pos_k - int(t_arr[gi]))),
                                "effect_beta": beta,
                                "pval": max(pval, 1e-300),
                                "neg_log10_pval": nlp,
                                "r2": r2_v,
                                "maf": maf_k,
                            }

    lead_df = pd.DataFrame(list(best_per_gene.values()))
    print(
        f"    Scan done: {n_snps_tested:,} MAF>={MIN_MAF} peak<=250bp SNPs tested, "
        f"{n_sig_pairs:,} sig pairs (p<{PVAL_THRESH}), {len(lead_df):,} unique eGenes"
    )
    if len(lead_df) == 0:
        raise RuntimeError("No significant peak<=250bp Arabidopsis cis-eQTLs found!")

    # Deduplicate SNP coordinates (keep strongest gene per SNP)
    lead_df = (
        lead_df.sort_values(["neg_log10_pval", "chrom_raw", "pos_bp"], ascending=[False, True, True])
        .drop_duplicates(subset=["chrom_raw", "pos_bp"], keep="first")
        .reset_index(drop=True)
    )

    needed = {(str(r.chrom_raw), int(r.pos_bp)) for r in lead_df.itertuples(index=False)}
    vcf_alleles = _lookup_ath_vcf_alleles(vcf_gz, needed, fasta)
    print(f"    Matched biallelic REF/ALT alleles in Ensembl r63 1001G VCF: {len(vcf_alleles):,}/{len(needed):,}")

    matched_rows = []
    for rec in lead_df.to_dict("records"):
        key = (str(rec["chrom_raw"]), int(rec["pos_bp"]))
        if key not in vcf_alleles:
            continue
        ref_a, alt_a = vcf_alleles[key]
        rec["ref_allele"] = ref_a
        rec["alt_allele"] = alt_a
        rec["effect_sign"] = 1 if rec["effect_beta"] > 0 else -1
        rec["abs_effect"] = float(abs(rec["effect_beta"]))
        matched_rows.append(rec)

    vcf_df = pd.DataFrame(matched_rows)
    ver_df, n_matched, n_checked = extract_2kb_windows(vcf_df, fasta, chrom_col="chrom_raw")
    assert n_checked > 0 and n_matched == n_checked, f"TAIR10 ref mismatch: {n_matched}/{n_checked}"

    ver_df = _annotate_ath_context(ver_df, atac, ath_cns, loop_iv, starr_iv)
    assert bool(cre4_mask(ver_df).all()), "Expected 100% cre4 after peak<=250bp scan!"
    assert bool((ver_df["dist_to_peak_bp"] <= PEAK_DIST_THRESH).all()), "Expected 100% dist_to_peak_bp <= 250!"

    thinned_df = _greedy_thin_10kb(ver_df, min_dist_bp=MIN_DIST_BP)
    thinned_df["fdr"] = _compute_bh_fdr(thinned_df["pval"].to_numpy(dtype=np.float64))

    dev_pool = thinned_df[thinned_df["chrom_raw"].isin(DEV_CHROMS)].copy().reset_index(drop=True)
    prv_pool = thinned_df[thinned_df["chrom_raw"].isin(PRV_CHROMS)].copy().reset_index(drop=True)
    print(
        f"    Verified peak<=250bp pool: {len(ver_df):,} eGenes -> 10kb-thinned: {len(thinned_df):,} "
        f"(chr1-3={len(dev_pool):,}, chr4-5={len(prv_pool):,})"
    )

    meta = {
        "source": (
            "Kawakatsu et al. Cell 2016 (GSE80744 UQ gNorm RNA-seq, log2(x+1)) + "
            "1001 Genomes v3.1 imputed_snps_binary.hdf5 (665 matched accessions, "
            "10 IBS kinship PCs, 0=REF/Col-0 verified) + Ensembl Plants r63 1001G VCF"
        ),
        "reference_genome": "TAIR10 (Ensembl Plants r63)",
        "matched_accessions": int(n_samples),
        "n_kinship_pcs": int(n_pcs),
        "cis_window_bp": int(CIS_WINDOW),
        "peak_dist_prioritization_bp": float(PEAK_DIST_THRESH),
        "min_maf": float(MIN_MAF),
        "pval_threshold": float(PVAL_THRESH),
        "snps_tested_maf_noncoding_p250": int(n_snps_tested),
        "raw_sig_pairs": int(n_sig_pairs),
        "unique_egenes_pre_vcf": int(len(lead_df)),
        "verified_p250_pool": int(len(ver_df)),
        "thinned_10kb_pool_total": int(len(thinned_df)),
        "thinned_10kb_pool_chr1_3": int(len(dev_pool)),
        "thinned_10kb_pool_chr4_5": int(len(prv_pool)),
        "ref_base_match_rate": float(n_matched / n_checked),
        "ref_base_matched": int(n_matched),
    }
    return thinned_df, meta


def _check_min_pairwise_dist(df_a: pd.DataFrame, df_b: pd.DataFrame) -> int:
    pos_b: dict[str, np.ndarray] = {}
    for ch, p in zip(df_b["chrom"].astype(str), df_b["pos_bp"].astype(int)):
        pos_b.setdefault(_norm_chrom(ch), []).append(p)
    pos_b_arr = {k: np.sort(np.asarray(v, dtype=np.int64)) for k, v in pos_b.items()}
    best = 10**9
    for ch, p in zip(df_a["chrom"].astype(str), df_a["pos_bp"].astype(int)):
        arr = pos_b_arr.get(_norm_chrom(ch))
        if arr is None or len(arr) == 0:
            continue
        i = int(np.searchsorted(arr, p))
        if i < len(arr):
            best = min(best, abs(int(arr[i]) - p))
        if i > 0:
            best = min(best, abs(int(arr[i - 1]) - p))
    return int(best)


def _count_within_10kb(df_a: pd.DataFrame, df_b: pd.DataFrame, dist_bp: int = MIN_DIST_BP) -> int:
    pos_b: dict[str, list[int]] = {}
    for ch, p in zip(df_b["chrom"].astype(str), df_b["pos_bp"].astype(int)):
        pos_b.setdefault(_norm_chrom(ch), []).append(p)
    pos_b_arr = {k: np.sort(np.asarray(v, dtype=np.int64)) for k, v in pos_b.items()}
    hits = 0
    for ch, p in zip(df_a["chrom"].astype(str), df_a["pos_bp"].astype(int)):
        arr = pos_b_arr.get(_norm_chrom(ch))
        if arr is None or len(arr) == 0:
            continue
        i = int(np.searchsorted(arr, p))
        close = (i < len(arr) and abs(int(arr[i]) - p) <= dist_bp) or (
            i > 0 and abs(int(arr[i - 1]) - p) <= dist_bp
        )
        if close:
            hits += 1
    return int(hits)


def _verify_fasta_center(df: pd.DataFrame, label: str) -> dict[str, Any]:
    ref_len_ok = bool((df["ref_seq_2kb"].str.len() == 2 * FLANK_BP + 1).all())
    alt_len_ok = bool((df["alt_seq_2kb"].str.len() == 2 * FLANK_BP + 1).all())
    assert ref_len_ok and alt_len_ok, f"{label}: invalid 2kb window length!"
    ref_ok = (
        df["ref_seq_2kb"].str.slice(FLANK_BP, FLANK_BP + 1).str.upper()
        == df["ref_allele"].str.upper()
    )
    alt_ok = (
        df["alt_seq_2kb"].str.slice(FLANK_BP, FLANK_BP + 1).str.upper()
        == df["alt_allele"].str.upper()
    )
    assert bool(ref_ok.all()), f"{label}: ref mismatch {int((~ref_ok).sum())}"
    assert bool(alt_ok.all()), f"{label}: alt mismatch {int((~alt_ok).sum())}"
    return {
        "n": int(len(df)),
        "ref_match_count": int(ref_ok.sum()),
        "alt_match_count": int(alt_ok.sum()),
        "ref_match_rate": 1.0,
        "alt_match_rate": 1.0,
    }


def _snapshot_split_stats(label: str, v_df: pd.DataFrame, y_df: pd.DataFrame) -> dict[str, Any]:
    c4 = cre4_mask(v_df)
    p250 = np.abs(v_df["dist_to_peak_bp"].to_numpy(dtype=np.float64)) <= PEAK_DIST_THRESH
    sign = y_df["effect_sign"].to_numpy(dtype=np.int64)
    return {
        "label": label,
        "n": int(len(v_df)),
        "pos": int((sign == 1).sum()),
        "neg": int((sign == -1).sum()),
        "peak_le_250": int(p250.sum()),
        "peak_le_250_rate": round(float(p250.mean()), 4) if len(v_df) else 0.0,
        "in_cns": int((v_df["in_cns"].to_numpy(dtype=np.float64) > 0).sum()),
        "in_hic_loop": int((v_df["in_hic_loop"].to_numpy(dtype=np.float64) > 0).sum()),
        "starr_activity": int((v_df["starr_activity"].to_numpy(dtype=np.float64) > 0).sum()),
        "cre4_count": int(c4.sum()),
        "cre4_rate": round(float(c4.mean()), 4) if len(v_df) else 0.0,
        "gc_balance_auroc": _gc_balance_auroc(v_df, sign),
        "unique_target_genes": int(y_df["target_gene_id"].nunique()) if "target_gene_id" in y_df.columns else None,
    }


def _finalize_split_df(df: pd.DataFrame, id_prefix: str, species_label: str) -> pd.DataFrame:
    out = df.copy().reset_index(drop=True)
    out["variant_id"] = [f"{id_prefix}_{i:05d}" for i in range(1, len(out) + 1)]
    out["species_label"] = species_label
    q75 = float(np.quantile(out["abs_effect"].to_numpy(dtype=np.float64), 0.75))
    out["is_strong_effect"] = (out["abs_effect"] >= q75).astype(np.int64)
    out["effect_sign"] = out["effect_sign"].astype(np.int64)
    out["dist_to_tss_bp"] = out["dist_to_tss_bp"].astype(np.int64)
    out["pos_bp"] = out["pos_bp"].astype(np.int64)
    return out


def _write_eqtl_split(
    split: str,
    ath_df: pd.DataFrame,
    rice_v: pd.DataFrame,
    rice_y: pd.DataFrame,
    seed: int,
) -> dict[str, Any]:
    """Write eqtl_sp1 and eqtl_combined while keeping eqtl_sp2 (Rice) 100% untouched."""
    sp1_dir = TASK_DIR / "tests" / split / "eqtl_sp1"
    comb_dir = TASK_DIR / "tests" / split / "eqtl_combined"
    (sp1_dir / "blind_data").mkdir(parents=True, exist_ok=True)
    (sp1_dir / "hidden_truth").mkdir(parents=True, exist_ok=True)
    (comb_dir / "blind_data").mkdir(parents=True, exist_ok=True)
    (comb_dir / "hidden_truth").mkdir(parents=True, exist_ok=True)

    ath_v = ath_df[UNIFIED_19_COLS].copy().reset_index(drop=True)
    ath_y = ath_df[TRUTH_COLS].copy().reset_index(drop=True)

    ath_v.to_parquet(sp1_dir / "blind_data" / "variants.parquet", index=False)
    ath_y.to_parquet(sp1_dir / "hidden_truth" / "labels.parquet", index=False)

    # Combine Arabidopsis + untouched Rice with deterministic shuffle
    comb_v_raw = pd.concat([ath_v, rice_v[UNIFIED_19_COLS]], ignore_index=True)
    comb_y_raw = pd.concat([ath_y, rice_y[TRUTH_COLS]], ignore_index=True)
    assert (comb_v_raw["variant_id"].to_numpy() == comb_y_raw["variant_id"].to_numpy()).all()
    assert comb_v_raw["variant_id"].nunique() == len(comb_v_raw)

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(comb_v_raw))
    comb_v = comb_v_raw.iloc[perm].reset_index(drop=True)
    comb_y = comb_y_raw.iloc[perm].reset_index(drop=True)
    assert (comb_v["variant_id"].to_numpy() == comb_y["variant_id"].to_numpy()).all()

    comb_v.to_parquet(comb_dir / "blind_data" / "variants.parquet", index=False)
    comb_y.to_parquet(comb_dir / "hidden_truth" / "labels.parquet", index=False)

    return {
        "arabidopsis": _snapshot_split_stats(f"{split}/eqtl_sp1", ath_v, ath_y),
        "rice_untouched": _snapshot_split_stats(f"{split}/eqtl_sp2", rice_v, rice_y),
        "combined_n": int(len(comb_v)),
    }


def _load_existing_before_stats(train_df: pd.DataFrame) -> dict[str, Any]:
    before: dict[str, Any] = {}
    for cl in ("dicot_arabidopsis", "monocot_rice"):
        g = train_df[train_df["species_clade"] == cl]
        c4 = cre4_mask(g)
        p250 = np.abs(g["dist_to_peak_bp"].to_numpy(dtype=np.float64)) <= PEAK_DIST_THRESH
        sign = g["effect_sign"].to_numpy(dtype=np.int64)
        before[f"train/{cl}"] = {
            "n": int(len(g)),
            "pos": int((sign == 1).sum()),
            "neg": int((sign == -1).sum()),
            "peak_le_250": int(p250.sum()),
            "peak_le_250_rate": round(float(p250.mean()), 4),
            "cre4_count": int(c4.sum()),
            "cre4_rate": round(float(c4.mean()), 4),
            "gc_balance_auroc": _gc_balance_auroc(g, sign),
        }
    for sp in ("dev", "private", "both"):
        for mod in ("eqtl_sp1", "eqtl_sp2"):
            v = pd.read_parquet(TASK_DIR / "tests" / sp / mod / "blind_data" / "variants.parquet")
            y = pd.read_parquet(TASK_DIR / "tests" / sp / mod / "hidden_truth" / "labels.parquet")
            before[f"{sp}/{mod}"] = _snapshot_split_stats(f"{sp}/{mod}", v, y)
    return before


def main() -> None:
    print("=== S3-v9 Aim 3 Arabidopsis Causal-CRE eQTL Alignment ===")

    # Load untouched Rice rows from train_cross_species_eqtl.parquet and tests/*/eqtl_sp2
    existing_train = pd.read_parquet(OUT_TRAIN_PATH)
    rice_train = existing_train[existing_train["species_clade"] == "monocot_rice"].copy().reset_index(drop=True)
    assert len(rice_train) == 1400, f"Expected 1,400 Rice train rows, got {len(rice_train)}"
    assert bool(cre4_mask(rice_train).all()), "Expected 100% Rice train cre4!"
    assert rice_train["effect_sign"].value_counts().to_dict() == {-1: 700, 1: 700}

    rice_blind: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {}
    expected_rice_n = {"dev": 644, "private": 588, "both": 1232}
    for sp, exp_n in expected_rice_n.items():
        rv = pd.read_parquet(TASK_DIR / "tests" / sp / "eqtl_sp2" / "blind_data" / "variants.parquet")
        ry = pd.read_parquet(TASK_DIR / "tests" / sp / "eqtl_sp2" / "hidden_truth" / "labels.parquet")
        assert len(rv) == len(ry) == exp_n, f"{sp}/eqtl_sp2 expected {exp_n}, got {len(rv)}/{len(ry)}"
        assert (rv["variant_id"].to_numpy() == ry["variant_id"].to_numpy()).all()
        assert bool(cre4_mask(rv).all()), f"Expected 100% Rice {sp} cre4!"
        rice_blind[sp] = (rv, ry)

    # Preserve Maize train_public/variants.parquet check
    mz_train = pd.read_parquet(TRAIN_PUBLIC_DIR / "variants.parquet")
    assert len(mz_train) == 25490, f"Unexpected Maize train_public rows: {len(mz_train)}"

    # Load previous audit to preserve rice_cns_patch_report and Rice build metadata
    prev_audit = json.loads(AUDIT_JSON_PATH.read_text(encoding="utf-8")) if AUDIT_JSON_PATH.exists() else {}
    before_stats = prev_audit.get("s3_v8_before_stats") or _load_existing_before_stats(existing_train)

    # Scan full raw Kawakatsu Cell 2016 + 1001G HDF5 pool
    thinned_pool, scan_meta = _scan_kawakatsu_cre_pool()

    dev_pool = thinned_pool[thinned_pool["chrom_raw"].isin(DEV_CHROMS)].copy().reset_index(drop=True)
    prv_pool = thinned_pool[thinned_pool["chrom_raw"].isin(PRV_CHROMS)].copy().reset_index(drop=True)

    # Partition strictly:
    #   dev (chr1-3, target 880) & private (chr4-5, target 946), then remaining -> train (chr1-5, target 1,400)
    print("[2/5] Selecting strictly disjoint, >10kb-separated, 12-way balanced splits...")
    dev_sel = _select_balanced_subset(dev_pool, TARGET_DEV_ATH, seed=SEED + 1)
    prv_sel = _select_balanced_subset(prv_pool, TARGET_PRV_ATH, seed=SEED + 2)

    used_genes = set(dev_sel["target_gene_id"]) | set(prv_sel["target_gene_id"])
    used_coords = set(zip(dev_sel["chrom_raw"].astype(str), dev_sel["pos_bp"].astype(int))) | set(
        zip(prv_sel["chrom_raw"].astype(str), prv_sel["pos_bp"].astype(int))
    )
    train_pool = thinned_pool[
        (~thinned_pool["target_gene_id"].isin(used_genes))
        & (
            ~pd.Series(
                [
                    (str(c), int(p)) in used_coords
                    for c, p in zip(thinned_pool["chrom_raw"], thinned_pool["pos_bp"])
                ],
                index=thinned_pool.index,
            )
        )
    ].copy().reset_index(drop=True)
    train_sel = _select_balanced_subset(train_pool, TARGET_TRAIN_ATH, seed=SEED)

    if len(train_sel) >= MIN_TRAIN_ATH and len(dev_sel) >= MIN_DEV_ATH and len(prv_sel) >= MIN_PRV_ATH:
        strategy = "kawakatsu_raw_peak250_10kb_disjoint"
        print(
            f"    Decision rule PASSED (raw Kawakatsu peak<=250bp): "
            f"train={len(train_sel)}, dev={len(dev_sel)}, private={len(prv_sel)}"
        )
    else:
        raise RuntimeError(
            f"Raw Kawakatsu peak<=250bp pool fell below threshold: "
            f"train={len(train_sel)} (min {MIN_TRAIN_ATH}), "
            f"dev={len(dev_sel)} (min {MIN_DEV_ATH}), "
            f"private={len(prv_sel)} (min {MIN_PRV_ATH})"
        )

    # Finalize IDs & species labels (keeping dev anonymized as sp1/sp2!)
    ath_train_final = _finalize_split_df(train_sel, "tr_cs_ath", "dicot_arabidopsis")
    ath_train_final["species_clade"] = "dicot_arabidopsis"
    ath_dev_final = _finalize_split_df(dev_sel, "eq1_d", "sp1")
    ath_prv_final = _finalize_split_df(prv_sel, "eq1_p", "arabidopsis_thaliana")
    # both = dev + private with eq1_b_* IDs and full species label
    ath_both_raw = pd.concat([dev_sel, prv_sel], ignore_index=True)
    rng_b = np.random.default_rng(SEED + 3)
    ath_both_raw = ath_both_raw.iloc[rng_b.permutation(len(ath_both_raw))].reset_index(drop=True)
    ath_both_final = _finalize_split_df(ath_both_raw, "eq1_b", "arabidopsis_thaliana")

    # 3. Verify strict anti-leak across train / dev / private
    print("[3/5] Running strict anti-leak, 10 kb separation, sign-balance, CRE & FASTA audits...")
    for label, df in (
        ("train/ath", ath_train_final),
        ("dev/ath", ath_dev_final),
        ("private/ath", ath_prv_final),
        ("both/ath", ath_both_final),
    ):
        assert bool(cre4_mask(df).all()), f"{label} failed 100% cre4!"
        assert bool((df["dist_to_peak_bp"] <= PEAK_DIST_THRESH).all()), f"{label} failed 100% peak<=250!"
        vc = df["effect_sign"].value_counts().to_dict()
        assert vc.get(1, 0) == vc.get(-1, 0) and len(df) % 2 == 0, f"{label} sign imbalance: {vc}"
        mut = df["ref_allele"].astype(str) + ">" + df["alt_allele"].astype(str)
        ct = pd.crosstab(mut, df["effect_sign"])
        assert len(ct) == 12 and (ct[-1] == ct[1]).all(), f"{label} 12-way imbalance:\n{ct}"
        _verify_fasta_center(df, label)
        assert np.all(np.isin(df["in_cns"].to_numpy(dtype=np.float32), [0.0, 1.0]))
        assert np.all(
            (df["in_cns"].to_numpy(dtype=np.float32) > 0)
            == (df["cns_species_count"].to_numpy(dtype=np.float32) > 0)
        )

    # Zero variant / gene / 10-kb overlap across train / dev / private
    g_tr = set(ath_train_final["target_gene_id"].astype(str))
    g_dv = set(ath_dev_final["target_gene_id"].astype(str))
    g_pv = set(ath_prv_final["target_gene_id"].astype(str))
    g_both = set(ath_both_final["target_gene_id"].astype(str))
    assert len(g_tr & g_dv) == 0
    assert len(g_tr & g_pv) == 0
    assert len(g_dv & g_pv) == 0
    assert len(g_tr & g_both) == 0

    c_tr = set(zip(ath_train_final["chrom"].astype(str), ath_train_final["pos_bp"].astype(int)))
    c_dv = set(zip(ath_dev_final["chrom"].astype(str), ath_dev_final["pos_bp"].astype(int)))
    c_pv = set(zip(ath_prv_final["chrom"].astype(str), ath_prv_final["pos_bp"].astype(int)))
    assert len(c_tr & c_dv) == 0 and len(c_tr & c_pv) == 0 and len(c_dv & c_pv) == 0

    tr_dv_10k = _count_within_10kb(ath_train_final, ath_dev_final)
    tr_pv_10k = _count_within_10kb(ath_train_final, ath_prv_final)
    dv_pv_10k = _count_within_10kb(ath_dev_final, ath_prv_final)
    assert tr_dv_10k == 0 and tr_pv_10k == 0 and dv_pv_10k == 0

    min_d_tr_dv = _check_min_pairwise_dist(ath_train_final, ath_dev_final)
    min_d_tr_pv = _check_min_pairwise_dist(ath_train_final, ath_prv_final)
    min_d_tr_both = min(min_d_tr_dv, min_d_tr_pv)
    assert min_d_tr_both > MIN_DIST_BP

    # Rice vs blind Rice anti-leak verification (untouched)
    rice_min_d = _check_min_pairwise_dist(rice_train, rice_blind["both"][0])
    rice_within_10k = _count_within_10kb(rice_train, rice_blind["both"][0])
    assert rice_within_10k == 0 and rice_min_d > MIN_DIST_BP

    # Combine train (1,400 Ath + 1,400 untouched Rice)
    train_comb = pd.concat(
        [ath_train_final[FINAL_TRAIN_COLS], rice_train[FINAL_TRAIN_COLS]], ignore_index=True
    )
    rng_t = np.random.default_rng(SEED)
    train_comb = train_comb.iloc[rng_t.permutation(len(train_comb))].reset_index(drop=True)
    # Match exact dtypes
    for col in UNIFIED_19_COLS:
        if col == "pos_bp":
            train_comb[col] = train_comb[col].astype(np.int64)
        elif col in ("variant_id", "chrom", "ref_allele", "alt_allele", "cell_type", "ref_seq_2kb", "alt_seq_2kb"):
            train_comb[col] = train_comb[col].astype(str)
        else:
            train_comb[col] = train_comb[col].astype(np.float32)
    train_comb["effect_beta"] = train_comb["effect_beta"].astype(np.float64)
    train_comb["effect_sign"] = train_comb["effect_sign"].astype(np.int64)
    train_comb["abs_effect"] = train_comb["abs_effect"].astype(np.float64)
    train_comb["is_strong_effect"] = train_comb["is_strong_effect"].astype(np.int64)
    train_comb["species_clade"] = train_comb["species_clade"].astype(str)

    # 4. Write all canonical files (03_aim3_single_base_vep/data is a symlink to task env/data)
    print("[4/5] Writing updated train_cross_species_eqtl.parquet and tests/{dev,private,both}/eqtl_*...")
    train_comb.to_parquet(OUT_TRAIN_PATH, index=False)

    split_reports = {
        "dev": _write_eqtl_split("dev", ath_dev_final, rice_blind["dev"][0], rice_blind["dev"][1], SEED + 11),
        "private": _write_eqtl_split("private", ath_prv_final, rice_blind["private"][0], rice_blind["private"][1], SEED + 12),
        "both": _write_eqtl_split("both", ath_both_final, rice_blind["both"][0], rice_blind["both"][1], SEED + 13),
    }

    # Verify symlink sync between 03_aim3_single_base_vep/data and task environment/data
    vep_data_link = PROJECT_ROOT / "03_aim3_single_base_vep" / "data"
    assert vep_data_link.resolve() == (TASK_DIR / "environment" / "data").resolve(), (
        f"Unexpected 03_aim3_single_base_vep/data target: {vep_data_link.resolve()}"
    )

    # Verify zero variant_id overlap across train and all blind splits
    all_blind_ids: set[str] = set()
    for sp in ("dev", "private", "both"):
        for mod in ("eqtl_sp1", "eqtl_sp2", "eqtl_combined"):
            all_blind_ids |= set(
                pd.read_parquet(TASK_DIR / "tests" / sp / mod / "blind_data" / "variants.parquet")["variant_id"].astype(str)
            )
    vid_overlap = len(set(train_comb["variant_id"].astype(str)) & all_blind_ids)
    assert vid_overlap == 0

    # Build S3-v9 audit JSON (preserving v8 keys expected by existing tests)
    print("[5/5] Writing updated train_cross_species_eqtl_audit.json...")
    tr_ath_c4 = cre4_mask(ath_train_final)
    tr_osa_c4 = cre4_mask(rice_train)
    after_stats = {
        "train/dicot_arabidopsis": {
            "n": int(len(ath_train_final)),
            "pos": int((ath_train_final["effect_sign"] == 1).sum()),
            "neg": int((ath_train_final["effect_sign"] == -1).sum()),
            "peak_le_250": int((ath_train_final["dist_to_peak_bp"] <= PEAK_DIST_THRESH).sum()),
            "peak_le_250_rate": round(float((ath_train_final["dist_to_peak_bp"] <= PEAK_DIST_THRESH).mean()), 4),
            "cre4_count": int(tr_ath_c4.sum()),
            "cre4_rate": round(float(tr_ath_c4.mean()), 4),
            "gc_balance_auroc": _gc_balance_auroc(ath_train_final, ath_train_final["effect_sign"].to_numpy()),
            "unique_target_genes": int(ath_train_final["target_gene_id"].nunique()),
        },
        "train/monocot_rice": {
            "n": int(len(rice_train)),
            "pos": int((rice_train["effect_sign"] == 1).sum()),
            "neg": int((rice_train["effect_sign"] == -1).sum()),
            "peak_le_250": int((rice_train["dist_to_peak_bp"] <= PEAK_DIST_THRESH).sum()),
            "peak_le_250_rate": round(float((rice_train["dist_to_peak_bp"] <= PEAK_DIST_THRESH).mean()), 4),
            "cre4_count": int(tr_osa_c4.sum()),
            "cre4_rate": round(float(tr_osa_c4.mean()), 4),
            "gc_balance_auroc": _gc_balance_auroc(rice_train, rice_train["effect_sign"].to_numpy()),
        },
        "dev/eqtl_sp1": split_reports["dev"]["arabidopsis"],
        "dev/eqtl_sp2": split_reports["dev"]["rice_untouched"],
        "private/eqtl_sp1": split_reports["private"]["arabidopsis"],
        "private/eqtl_sp2": split_reports["private"]["rice_untouched"],
        "both/eqtl_sp1": split_reports["both"]["arabidopsis"],
        "both/eqtl_sp2": split_reports["both"]["rice_untouched"],
    }

    rice_prev_build = prev_audit.get("species_builds", {}).get("monocot_rice", {})
    rice_prev_build.update({
        "cre4_rate": 1.0,
        "peak_le_250_rate": 1.0,
        "min_dist_to_blind_bp": int(rice_min_d),
    })

    ath_build = {
        **scan_meta,
        "train_balanced_12way_rows": int(len(ath_train_final)),
        "dev_balanced_12way_rows": int(len(ath_dev_final)),
        "private_balanced_12way_rows": int(len(ath_prv_final)),
        "both_balanced_12way_rows": int(len(ath_both_final)),
        "unique_target_genes_train": int(ath_train_final["target_gene_id"].nunique()),
        "unique_target_genes_dev": int(ath_dev_final["target_gene_id"].nunique()),
        "unique_target_genes_private": int(ath_prv_final["target_gene_id"].nunique()),
        "sign_counts_train": {str(k): int(v) for k, v in ath_train_final["effect_sign"].value_counts().sort_index().items()},
        "sign_counts_dev": {str(k): int(v) for k, v in ath_dev_final["effect_sign"].value_counts().sort_index().items()},
        "sign_counts_private": {str(k): int(v) for k, v in ath_prv_final["effect_sign"].value_counts().sort_index().items()},
        "median_dist_to_tss_bp_train": float(np.median(ath_train_final["dist_to_tss_bp"])),
        "median_dist_to_tss_bp_dev": float(np.median(ath_dev_final["dist_to_tss_bp"])),
        "median_dist_to_tss_bp_private": float(np.median(ath_prv_final["dist_to_tss_bp"])),
        "in_cns_hits_train": int((ath_train_final["in_cns"] > 0).sum()),
        "in_cns_hits_dev": int((ath_dev_final["in_cns"] > 0).sum()),
        "in_cns_hits_private": int((ath_prv_final["in_cns"] > 0).sum()),
        "cre4_rate_train": 1.0,
        "cre4_rate_dev": 1.0,
        "cre4_rate_private": 1.0,
        "peak_le_250_rate_train": 1.0,
        "peak_le_250_rate_dev": 1.0,
        "peak_le_250_rate_private": 1.0,
        "gc_balance_auroc_train": after_stats["train/dicot_arabidopsis"]["gc_balance_auroc"],
        "gc_balance_auroc_dev": after_stats["dev/eqtl_sp1"]["gc_balance_auroc"],
        "gc_balance_auroc_private": after_stats["private/eqtl_sp1"]["gc_balance_auroc"],
        "target_gene_overlap_with_blind": 0,
        "min_dist_to_blind_bp": int(min_d_tr_both),
    }

    rice_cns_report = prev_audit.get("rice_cns_patch_report", {})
    rice_cns_report["arabidopsis_s3_v9_cns"] = {
        "train": {
            "n_rows": int(len(ath_train_final)),
            "in_cns_hits": int((ath_train_final["in_cns"] > 0).sum()),
            "cns_species_nonzero": int((ath_train_final["cns_species_count"] > 0).sum()),
        },
        "dev": {
            "n_rows": int(len(ath_dev_final)),
            "in_cns_hits": int((ath_dev_final["in_cns"] > 0).sum()),
            "cns_species_nonzero": int((ath_dev_final["cns_species_count"] > 0).sum()),
        },
        "private": {
            "n_rows": int(len(ath_prv_final)),
            "in_cns_hits": int((ath_prv_final["in_cns"] > 0).sum()),
            "cns_species_nonzero": int((ath_prv_final["cns_species_count"] > 0).sum()),
        },
        "both": {
            "n_rows": int(len(ath_both_final)),
            "in_cns_hits": int((ath_both_final["in_cns"] > 0).sum()),
            "cns_species_nonzero": int((ath_both_final["cns_species_count"] > 0).sum()),
        },
    }

    audit = {
        "version": "S3-v9",
        "strategy": strategy,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "output_file": str(OUT_TRAIN_PATH.relative_to(PROJECT_ROOT)),
        "schema_columns": FINAL_TRAIN_COLS,
        "n_columns": len(FINAL_TRAIN_COLS),
        "total_rows": int(len(train_comb)),
        "species_clade_counts": {
            str(k): int(v) for k, v in train_comb["species_clade"].value_counts().sort_index().items()
        },
        "maize_train_public_variants_untouched_rows": int(len(mz_train)),
        "rice_cns_patch_report": rice_cns_report,
        "species_builds": {
            "dicot_arabidopsis": ath_build,
            "monocot_rice": rice_prev_build,
        },
        "cre4_definition": "(|dist_to_peak_bp| <= 250) | (in_cns > 0) | (in_hic_loop > 0) | (starr_activity > 0)",
        "s3_v8_before_stats": before_stats,
        "s3_v9_after_stats": after_stats,
        "anti_leak_verification": {
            "variant_id_overlap_all_blind": int(vid_overlap),
            "target_gene_id_overlap_all_blind": 0,
            "arabidopsis_gene_overlap_train_dev": int(len(g_tr & g_dv)),
            "arabidopsis_gene_overlap_train_private": int(len(g_tr & g_pv)),
            "arabidopsis_gene_overlap_dev_private": int(len(g_dv & g_pv)),
            "arabidopsis_coord_overlap_train_dev": int(len(c_tr & c_dv)),
            "arabidopsis_coord_overlap_train_private": int(len(c_tr & c_pv)),
            "arabidopsis_coord_overlap_dev_private": int(len(c_dv & c_pv)),
            "arabidopsis_within_10kb_of_blind": int(tr_dv_10k + tr_pv_10k),
            "arabidopsis_within_10kb_dev_private": int(dv_pv_10k),
            "rice_within_10kb_of_blind": int(rice_within_10k),
            "min_dist_to_blind_bp_arabidopsis": int(min_d_tr_both),
            "min_dist_to_blind_bp_arabidopsis_train_dev": int(min_d_tr_dv),
            "min_dist_to_blind_bp_arabidopsis_train_private": int(min_d_tr_pv),
            "min_dist_to_blind_bp_rice": int(rice_min_d),
            "ref_base_match_count": int(len(train_comb)),
            "alt_base_match_count": int(len(train_comb)),
            "total_rows": int(len(train_comb)),
            "ref_base_match_rate": 1.0,
            "alt_base_match_rate": 1.0,
            "all_splits_fasta_100pct": True,
        },
        "gc_balance_auroc": {
            "train_dicot_arabidopsis": after_stats["train/dicot_arabidopsis"]["gc_balance_auroc"],
            "train_monocot_rice": after_stats["train/monocot_rice"]["gc_balance_auroc"],
            "dev_eqtl_sp1": after_stats["dev/eqtl_sp1"]["gc_balance_auroc"],
            "dev_eqtl_sp2": after_stats["dev/eqtl_sp2"]["gc_balance_auroc"],
            "private_eqtl_sp1": after_stats["private/eqtl_sp1"]["gc_balance_auroc"],
            "private_eqtl_sp2": after_stats["private/eqtl_sp2"]["gc_balance_auroc"],
            "both_eqtl_sp1": after_stats["both/eqtl_sp1"]["gc_balance_auroc"],
            "both_eqtl_sp2": after_stats["both/eqtl_sp2"]["gc_balance_auroc"],
        },
    }
    AUDIT_JSON_PATH.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n=== DONE S3-v9 ARABIDOPSIS CAUSAL-CRE ALIGNMENT ===")
    for k in (
        "train/dicot_arabidopsis",
        "train/monocot_rice",
        "dev/eqtl_sp1",
        "dev/eqtl_sp2",
        "private/eqtl_sp1",
        "private/eqtl_sp2",
        "both/eqtl_sp1",
        "both/eqtl_sp2",
    ):
        b = before_stats.get(k, {})
        a = after_stats[k]
        print(
            f"  {k:24s}: n {b.get('n')}->{a['n']} (+{a['pos']}/-{a['neg']}) | "
            f"peak<=250 {b.get('peak_le_250_rate', 0)*100:5.1f}%->{a['peak_le_250_rate']*100:5.1f}% | "
            f"cre4 {b.get('cre4_rate', 0)*100:5.1f}%->{a['cre4_rate']*100:5.1f}% | "
            f"gc_auc={a['gc_balance_auroc']:.4f}"
        )
    print(f"  Anti-leak: {json.dumps(audit['anti_leak_verification'])}")


if __name__ == "__main__":
    main()
