#!/usr/bin/env python3
"""Idempotent S3-v8 Aim 3 Debias Patch & Leak-Free Pan-Angiosperm Training Builder.

Performs two reproducible, 100%-real-data operations:
1. Patches real Conservatory V10 Rice CNS tracks (``in_cns``, ``cns_species_count``)
   in-place on all Rice eQTL rows in:
     - ``tasks/plant-cre-variant-effect-v3-s3/tests/{dev,private,both}/eqtl_sp2/blind_data/variants.parquet``
     - ``tasks/plant-cre-variant-effect-v3-s3/tests/{dev,private,both}/eqtl_combined/blind_data/variants.parquet``
       (STRICTLY rows matching ``eqtl_sp2`` ``variant_id``s; Arabidopsis rows untouched).
   Every other column, value, dtype, and row order is asserted 100% identical.

2. Builds ``tasks/plant-cre-variant-effect-v3-s3/environment/data/train_public/train_cross_species_eqtl.parquet``
   with EXACT 19 unified blind columns +
   ``['effect_beta', 'effect_sign', 'abs_effect', 'is_strong_effect', 'species_clade']``
   from strictly unused, real, FASTA-verified noncoding SNPs:
     - **Arabidopsis (Dicot)**: unused AtMAD/Kawakatsu cis-eQTL SNPs strictly
       target-gene-disjoint AND >10,000 bp coordinate-disjoint from all 1,826
       ``tests/both/eqtl_sp1`` variants, 12-way sign-balanced, TAIR10 verified.
     - **Rice Indica (Monocot)**: Castanera eLife 2023 / Groen Nature 2020
       *Indica* Wet leaf VST RNA-seq (126 accessions, 3 reps averaged — independent
       subspecies from blind *Japonica* 82 accessions) cis-eQTLs (+/-15 kb of TSS,
       outside CDS, 1 lead SNP per gene), strictly target-gene-disjoint AND
       >10,000 bp coordinate-disjoint from all 1,232 ``tests/both/eqtl_sp2``
       variants, 12-way sign-balanced, IRGSP-1.0 VCF+FASTA verified, with real
       ATAC/Conservatory V10 CNS/ChIA-PET 3D loop/STARR-seq tracks.

Leaves ``environment/data/train_public/variants.parquet`` (25,490 Maize rows)
and ALL ``hidden_truth/labels.parquet`` files 100% untouched.
"""

from __future__ import annotations

import bisect
import io
import json
import re
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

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
    balance_12way_mutation_signs,
    extract_2kb_windows,
    load_arabidopsis_context_tracks,
    load_fasta_gz,
    load_rice_cns_intervals,
    load_rice_context_tracks,
    lookup_rice_vcf_alleles,
    nearest_peak_stats,
    parse_gff3_genes_and_cds,
    point_in_intervals,
    query_cns_point,
)

TASK_DIR = PROJECT_ROOT / "tasks" / "plant-cre-variant-effect-v3-s3"
TRAIN_PUBLIC_DIR = TASK_DIR / "environment" / "data" / "train_public"
OUT_TRAIN_PATH = TRAIN_PUBLIC_DIR / "train_cross_species_eqtl.parquet"
AUDIT_JSON_PATH = TRAIN_PUBLIC_DIR / "train_cross_species_eqtl_audit.json"
RICE_CNS_ZIP = Path("/Volumes/PortableSSD/rice_wgd_pilot/raw/conservatoryV10.Osativa.gff.zip")
ATH_CNS_ZIP = SSD_ROOT / "arabidopsis_thaliana/cns/conservatoryV10.Athaliana.gff.zip"

SEED = 20261222
MIN_DIST_BP = 10_000

UNIFIED_19_COLS = [
    "variant_id",
    "chrom",
    "pos_bp",
    "ref_allele",
    "alt_allele",
    "cell_type",
    "dist_to_peak_bp",
    "peak_len_bp",
    "dist_to_peak_center_bp",
    "peak_open_frac_target_ct",
    "peak_open_frac_mean_all_ct",
    "peak_ct_specificity_tau",
    "peak_ct_zscore",
    "in_cns",
    "cns_species_count",
    "in_hic_loop",
    "starr_activity",
    "ref_seq_2kb",
    "alt_seq_2kb",
]

LABEL_EXTRA_COLS = [
    "effect_beta",
    "effect_sign",
    "abs_effect",
    "is_strong_effect",
    "species_clade",
]

FINAL_TRAIN_COLS = UNIFIED_19_COLS + LABEL_EXTRA_COLS


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _load_cns_with_species(
    cns_zip: Path, valid_chroms: set[str]
) -> dict[str, tuple[list[int], list[int], list[int], list[int]]]:
    """Load Conservatory V10 CNS GFF zip with exact ``species=(\\d+)`` counts."""
    raw: dict[str, list[tuple[int, int, int]]] = {c: [] for c in valid_chroms}
    with zipfile.ZipFile(cns_zip) as zf:
        gff_names = [
            n for n in zf.namelist() if n.endswith(".gff") and not n.startswith("__MACOSX")
        ]
        if not gff_names:
            raise FileNotFoundError(f"No .gff inside {cns_zip}")
        with zf.open(gff_names[0]) as fh:
            for raw_line in fh:
                line = raw_line.decode("utf-8", errors="ignore")
                if not line or line.startswith("#"):
                    continue
                p = line.split("\t")
                if len(p) < 9:
                    continue
                ch = p[0].replace("Chr", "").replace("chr", "").lstrip("0")
                if ch not in valid_chroms:
                    continue
                s, e = int(p[3]), int(p[4])
                m = re.search(r"species=(\d+)", p[8])
                sp_cnt = int(m.group(1)) if m else 0
                raw[ch].append((s, e, sp_cnt))
    out: dict[str, tuple[list[int], list[int], list[int], list[int]]] = {}
    for c in valid_chroms:
        recs = sorted(raw[c], key=lambda x: (x[0], x[1]))
        starts = [r[0] for r in recs]
        ends = [r[1] for r in recs]
        sp_cnts = [r[2] for r in recs]
        pmax: list[int] = []
        cur = -1
        for e in ends:
            if e > cur:
                cur = e
            pmax.append(cur)
        out[c] = (starts, ends, pmax, sp_cnts)
    return out


def _read_xls_compat(xls_path: Path, skiprows: int = 10) -> pd.DataFrame:
    """Read legacy .xls via pandas, falling back to /usr/bin/python3 if xlrd is absent."""
    try:
        return pd.read_excel(xls_path, skiprows=skiprows)
    except Exception:
        code = (
            "import pandas as pd, sys; "
            f"df = pd.read_excel({str(xls_path)!r}, skiprows={skiprows}); "
            "df.to_csv(sys.stdout, index=False)"
        )
        proc = subprocess.run(
            ["/usr/bin/python3", "-c", code],
            capture_output=True,
            text=True,
            check=True,
        )
        return pd.read_csv(io.StringIO(proc.stdout))


def _build_pos_index(df: pd.DataFrame) -> dict[str, np.ndarray]:
    pos_map: dict[str, list[int]] = {}
    for ch, pos in zip(df["chrom"].astype(str), df["pos_bp"].astype(int)):
        norm_ch = ch.replace("Chr", "").replace("chr", "").lstrip("0")
        pos_map.setdefault(norm_ch, []).append(pos)
    return {c: np.sort(np.asarray(v, dtype=np.int64)) for c, v in pos_map.items()}


def _is_far_from_blind(
    chrom_raw: str, pos: int, pos_index: dict[str, np.ndarray], min_dist: int = MIN_DIST_BP
) -> bool:
    arr = pos_index.get(str(chrom_raw).replace("Chr", "").replace("chr", "").lstrip("0"))
    if arr is None or len(arr) == 0:
        return True
    i = int(np.searchsorted(arr, pos))
    if i < len(arr) and abs(int(arr[i]) - pos) <= min_dist:
        return False
    if i > 0 and abs(int(arr[i - 1]) - pos) <= min_dist:
        return False
    return True


def _min_dist_to_blind(
    chrom_raw: str, pos: int, pos_index: dict[str, np.ndarray]
) -> int:
    arr = pos_index.get(str(chrom_raw).replace("Chr", "").replace("chr", "").lstrip("0"))
    if arr is None or len(arr) == 0:
        return 10**9
    i = int(np.searchsorted(arr, pos))
    best = 10**9
    if i < len(arr):
        best = min(best, abs(int(arr[i]) - pos))
    if i > 0:
        best = min(best, abs(int(arr[i - 1]) - pos))
    return best


# ---------------------------------------------------------------------------
# Task 1: Patch Rice in_cns / cns_species_count in-place
# ---------------------------------------------------------------------------


def patch_rice_cns_in_s3() -> dict[str, Any]:
    print("[Task 1] Loading real Rice Conservatory V10 CNS intervals...")
    rice_cns = load_rice_cns_intervals(RICE_CNS_ZIP)
    total_cns_records = sum(len(v[0]) for v in rice_cns.values())
    print(f"    Loaded {total_cns_records:,} Conservatory V10 Rice CNS records across 12 chromosomes.")

    report: dict[str, Any] = {
        "cns_source": str(RICE_CNS_ZIP),
        "total_cns_records": int(total_cns_records),
        "splits": {},
        "arabidopsis_untouched": {},
    }

    for split in ("dev", "private", "both"):
        sp1_p = TASK_DIR / "tests" / split / "eqtl_sp1" / "blind_data" / "variants.parquet"
        sp2_p = TASK_DIR / "tests" / split / "eqtl_sp2" / "blind_data" / "variants.parquet"
        comb_p = TASK_DIR / "tests" / split / "eqtl_combined" / "blind_data" / "variants.parquet"

        sp1_df = pd.read_parquet(sp1_p)
        report["arabidopsis_untouched"][split] = {
            "n_rows": int(len(sp1_df)),
            "in_cns_hits": int((sp1_df["in_cns"].to_numpy(dtype=np.float64) > 0).sum()),
            "cns_species_nonzero": int((sp1_df["cns_species_count"].to_numpy(dtype=np.float64) > 0).sum()),
        }

        sp2_df = pd.read_parquet(sp2_p)
        orig_sp2 = sp2_df.copy(deep=True)
        before_hits = int((sp2_df["in_cns"].to_numpy(dtype=np.float64) > 0).sum())
        before_sp_max = float(sp2_df["cns_species_count"].max())

        new_in_cns = np.empty(len(sp2_df), dtype=np.float32)
        new_cns_sp = np.empty(len(sp2_df), dtype=np.float32)
        id_to_cns: dict[str, tuple[float, float]] = {}
        for i, (vid, ch, pos) in enumerate(
            zip(sp2_df["variant_id"].astype(str), sp2_df["chrom"].astype(str), sp2_df["pos_bp"].astype(int))
        ):
            ch_norm = ch.replace("Chr", "").replace("chr", "").lstrip("0")
            ic, sc = query_cns_point(pos, rice_cns[ch_norm])
            new_in_cns[i] = np.float32(ic)
            new_cns_sp[i] = np.float32(sc)
            id_to_cns[vid] = (ic, sc)

        sp2_df["in_cns"] = new_in_cns
        sp2_df["cns_species_count"] = new_cns_sp

        # Strict invariance assertions on all other columns & row order
        non_cns_cols = [c for c in sp2_df.columns if c not in ("in_cns", "cns_species_count")]
        assert list(sp2_df.columns) == list(orig_sp2.columns)
        pd.testing.assert_frame_equal(sp2_df[non_cns_cols], orig_sp2[non_cns_cols])
        sp2_df.to_parquet(sp2_p, index=False)

        # Patch eqtl_combined strictly on matching eqtl_sp2 variant_ids
        comb_df = pd.read_parquet(comb_p)
        orig_comb = comb_df.copy(deep=True)
        comb_before_hits = int((comb_df["in_cns"].to_numpy(dtype=np.float64) > 0).sum())
        sp2_mask = comb_df["variant_id"].astype(str).isin(id_to_cns)
        assert int(sp2_mask.sum()) == len(sp2_df), (
            f"{split}: expected {len(sp2_df)} matching sp2 IDs in combined, got {int(sp2_mask.sum())}"
        )
        comb_before_rice = int((comb_df.loc[sp2_mask, "in_cns"].to_numpy(dtype=np.float64) > 0).sum())
        comb_before_ath = int((comb_df.loc[~sp2_mask, "in_cns"].to_numpy(dtype=np.float64) > 0).sum())

        c_in = comb_df["in_cns"].to_numpy(dtype=np.float32).copy()
        c_sp = comb_df["cns_species_count"].to_numpy(dtype=np.float32).copy()
        for idx in np.flatnonzero(sp2_mask.to_numpy()):
            vid = str(comb_df["variant_id"].iloc[idx])
            ic, sc = id_to_cns[vid]
            c_in[idx] = np.float32(ic)
            c_sp[idx] = np.float32(sc)
        comb_df["in_cns"] = c_in
        comb_df["cns_species_count"] = c_sp

        # Verify ALL non-CNS cols identical + ALL non-sp2 (Arabidopsis) rows bit-for-bit identical
        assert list(comb_df.columns) == list(orig_comb.columns)
        pd.testing.assert_frame_equal(comb_df[non_cns_cols], orig_comb[non_cns_cols])
        pd.testing.assert_frame_equal(
            comb_df.loc[~sp2_mask].reset_index(drop=True),
            orig_comb.loc[~sp2_mask].reset_index(drop=True),
        )
        comb_df.to_parquet(comb_p, index=False)

        after_hits = int((new_in_cns > 0).sum())
        nz_sp = new_cns_sp[new_in_cns > 0]
        comb_after_hits = int((comb_df["in_cns"].to_numpy(dtype=np.float64) > 0).sum())
        comb_after_ath = int((comb_df.loc[~sp2_mask, "in_cns"].to_numpy(dtype=np.float64) > 0).sum())
        assert comb_after_ath == comb_before_ath

        stats_rec = {
            "n_rice_rows": int(len(sp2_df)),
            "sp2_before_in_cns_hits": before_hits,
            "sp2_after_in_cns_hits": after_hits,
            "sp2_after_in_cns_pct": round(100.0 * after_hits / max(len(sp2_df), 1), 2),
            "sp2_before_cns_species_max": before_sp_max,
            "sp2_after_cns_species_min_nz": float(nz_sp.min()) if len(nz_sp) else 0.0,
            "sp2_after_cns_species_median_nz": float(np.median(nz_sp)) if len(nz_sp) else 0.0,
            "sp2_after_cns_species_max": float(nz_sp.max()) if len(nz_sp) else 0.0,
            "combined_before_total_hits": comb_before_hits,
            "combined_before_rice_hits": comb_before_rice,
            "combined_after_total_hits": comb_after_hits,
            "combined_ath_hits_unchanged": comb_after_ath,
        }
        report["splits"][split] = stats_rec
        print(
            f"    {split:7s}: Rice in_cns {before_hits} -> {after_hits}/{len(sp2_df)} "
            f"({stats_rec['sp2_after_in_cns_pct']:.2f}%), "
            f"species_count nz min/med/max = "
            f"{stats_rec['sp2_after_cns_species_min_nz']:.0f}/"
            f"{stats_rec['sp2_after_cns_species_median_nz']:.1f}/"
            f"{stats_rec['sp2_after_cns_species_max']:.0f}; "
            f"combined {comb_before_hits} -> {comb_after_hits} (Ath unchanged={comb_after_ath})"
        )
    return report


# ---------------------------------------------------------------------------
# Task 2: Build Leak-Free Pan-Angiosperm Cross-Species eQTL Training File
# ---------------------------------------------------------------------------


def _lookup_ath_vcf_alleles(
    vcf_gz: Path, needed: set[tuple[str, int]], fasta: dict[str, str]
) -> dict[tuple[str, int], tuple[str, str]]:
    """Stream Ensembl Plants r63 Arabidopsis VCF (1001 Genomes SNVs) for exact biallelic REF/ALT."""
    import gzip

    found: dict[tuple[str, int], tuple[str, str]] = {}
    if not needed:
        return found
    valid_bases = {"A", "C", "G", "T"}
    with gzip.open(vcf_gz, "rt", encoding="ascii", errors="ignore") as fh:
        for line in fh:
            if not line or line[0] == "#":
                continue
            p = line.split("\t", 8)
            if len(p) < 8:
                continue
            ch = p[0].replace("Chr", "").replace("chr", "").lstrip("0")
            pos_s = p[1]
            if not pos_s.isdigit():
                continue
            key = (ch, int(pos_s))
            if key not in needed or key in found:
                continue
            ref = p[3].upper()
            if ref not in valid_bases:
                continue
            alts = [a.upper() for a in p[4].split(",") if a.upper() in valid_bases and a.upper() != ref]
            if not alts:
                continue
            seq = fasta.get(ch)
            pos = key[1]
            if seq is None or pos < 1 or pos > len(seq) or seq[pos - 1] != ref:
                continue
            # Prefer 1001 Genomes annotated SNV record if multiple entries exist
            if len(alts) == 1:
                found[key] = (ref, alts[0])
                if len(found) == len(needed):
                    break
    return found


def _select_balanced_12way_target(
    ver_df: pd.DataFrame, target_total: int = 1400, seed: int = SEED
) -> pd.DataFrame:
    """Exact 12-way ref/alt mutation sign balance capped cleanly at target_total (even)."""
    bal_all = balance_12way_mutation_signs(ver_df, seed=seed)
    if target_total <= 0 or len(bal_all) <= target_total:
        return bal_all
    assert target_total % 2 == 0, "target_total must be even"
    target_pairs = target_total // 2

    bal_all = bal_all.copy()
    bal_all["_mut"] = bal_all["ref_allele"] + ">" + bal_all["alt_allele"]
    pairs_info: list[tuple[float, str, pd.DataFrame, pd.DataFrame]] = []
    for mut, grp in bal_all.groupby("_mut", sort=True):
        pos_g = grp[grp["effect_sign"] == 1].sort_values("neg_log10_pval", ascending=False).reset_index(drop=True)
        neg_g = grp[grp["effect_sign"] == -1].sort_values("neg_log10_pval", ascending=False).reset_index(drop=True)
        k = min(len(pos_g), len(neg_g))
        for r in range(k):
            score = min(float(pos_g.loc[r, "neg_log10_pval"]), float(neg_g.loc[r, "neg_log10_pval"]))
            pairs_info.append((score, mut, pos_g.iloc[[r]], neg_g.iloc[[r]]))

    # Sort paired (pos, neg) rows by strongest joint significance across all 12 mutation types
    pairs_info.sort(key=lambda x: x[0], reverse=True)
    chosen = pairs_info[:target_pairs]
    parts: list[pd.DataFrame] = []
    for _, _, p_row, n_row in chosen:
        parts.append(p_row)
        parts.append(n_row)
    out = pd.concat(parts, ignore_index=True).drop(columns=["_mut"])
    rng = np.random.default_rng(seed)
    return out.iloc[rng.permutation(len(out))].reset_index(drop=True)


def build_unused_arabidopsis_train(
    blind_genes: set[str],
    blind_pos_idx: dict[str, np.ndarray],
    target_rows: int = 1400,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build real, 12-way sign-balanced Arabidopsis (dicot) cis-eQTLs from Kawakatsu Cell 2016 + 1001G."""
    import h5py

    print("[Task 2a] Building leak-free Arabidopsis (dicot) cis-eQTLs (Kawakatsu 2016 + 1001G HDF5)...")
    ath_1001_dir = RAW_EQTL_DIR / "ath_1001g"
    expr_path = ath_1001_dir / "GSE80744_ath1001_tx_norm_2016-04-21-UQ_gNorm_normCounts_k4.tsv.gz"
    snp_h5 = ath_1001_dir / "1001_SNP_MATRIX" / "imputed_snps_binary.hdf5"
    kin_h5 = ath_1001_dir / "1001_SNP_MATRIX" / "kinship_ibs_mac5.hdf5"
    vcf_gz = ath_1001_dir / "arabidopsis_thaliana.vcf.gz"

    for req_p in (expr_path, snp_h5, kin_h5, vcf_gz):
        if not req_p.exists():
            raise FileNotFoundError(f"Missing required Arabidopsis eQTL input: {req_p}")

    chroms = {str(c) for c in range(1, 6)}
    fasta = load_fasta_gz(
        SSD_ROOT / "arabidopsis_thaliana/reference/Arabidopsis_thaliana.TAIR10.dna.toplevel.fa.gz",
        chroms,
    )
    genes, cds_iv = parse_gff3_genes_and_cds(
        SSD_ROOT / "arabidopsis_thaliana/reference/Arabidopsis_thaliana.TAIR10.63.gff3.gz",
        chroms,
    )
    atac, _cns_iv_bin, loop_iv, starr_iv = load_arabidopsis_context_tracks()
    ath_cns = _load_cns_with_species(ATH_CNS_ZIP, chroms)

    # Load RNA-seq normalized counts (24,175 genes x 727 accessions)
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
            assert float((col0_sample == 0).mean()) > 0.999, "Unexpected Col-0 genotype coding polarity!"

        common_accs = [a for a in h5_accs if a in expr_acc_map]
        n_samples = len(common_accs)
        h5_pos_map = {a: i for i, a in enumerate(h5_accs)}
        h5_idx = np.asarray([h5_pos_map[a] for a in common_accs], dtype=np.int64)
        ex_idx = np.asarray([expr_acc_map[a] for a in common_accs], dtype=np.int64)
        print(f"    Matched RNA-seq x 1001G accessions: {n_samples}")

        # Top 10 population-structure PCs from IBS kinship matrix
        kin_full = kf["kinship"][:]
        K_sub = kin_full[np.ix_(h5_idx, h5_idx)].astype(np.float64)
        K_sub = 0.5 * (K_sub + K_sub.T)
        # Double-center kinship matrix before eigendecomposition
        K_row = K_sub.mean(axis=1, keepdims=True)
        K_col = K_sub.mean(axis=0, keepdims=True)
        K_c = K_sub - K_row - K_col + K_sub.mean()
        eigvals, eigvecs = np.linalg.eigh(K_c)
        n_pcs = 10
        pcs = eigvecs[:, -n_pcs:]
        C_mat = np.column_stack([np.ones(n_samples, dtype=np.float64), pcs])
        Q_cov, _ = np.linalg.qr(C_mat)
        df_resid = n_samples - C_mat.shape[1] - 1

        # Prepare log2(counts + 1) expression residualized on intercept + 10 kinship PCs
        raw_expr = expr_df.to_numpy(dtype=np.float64)[:, ex_idx]
        nz_frac = (raw_expr > 0).mean(axis=1)
        log_expr = np.log2(raw_expr + 1.0)
        gene_ids = expr_df.index.astype(str).tolist()

        expr_by_chr: dict[str, tuple[np.ndarray, list[str], np.ndarray, np.ndarray]] = {}
        chr_lists: dict[str, list[tuple[int, str, np.ndarray]]] = {c: [] for c in chroms}
        for i, gid in enumerate(gene_ids):
            if gid in blind_genes or gid not in genes:
                continue
            if nz_frac[i] < 0.50:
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

        total_genes_scanned = sum(len(v[0]) for v in expr_by_chr.values())
        print(f"    Disjoint expressed Arabidopsis genes to scan: {total_genes_scanned:,}")

        CIS_WINDOW = 15_000
        MIN_MAF = 0.05
        PVAL_THRESH = 1e-4
        # t^2 = r2 * df / (1 - r2)
        t_crit = float(stats.t.isf(PVAL_THRESH / 2.0, df_resid))
        r2_min = (t_crit * t_crit) / (t_crit * t_crit + df_resid)

        chr_regions = hf["positions"].attrs["chr_regions"]
        chr_names = [x.decode("ascii") if isinstance(x, bytes) else str(x) for x in hf["positions"].attrs["chrs"]]
        positions_ds = hf["positions"]
        snps_ds = hf["snps"]

        # Keep best (neg_log10_pval) non-coding SNP per gene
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
            cds_s, cds_e = cds_iv[ch]
            cds_s_arr = np.asarray(cds_s, dtype=np.int64)
            cds_e_arr = np.asarray(cds_e, dtype=np.int64)
            blind_pos = blind_pos_idx.get(ch, np.zeros(0, dtype=np.int64))

            # Pre-read positions for this chromosome
            ch_pos = positions_ds[int(reg_lo) : int(reg_hi)]
            # Vectorized cis-window membership check
            lo_g = np.searchsorted(t_arr, ch_pos - CIS_WINDOW, side="left")
            hi_g = np.searchsorted(t_arr, ch_pos + CIS_WINDOW, side="right")
            in_cis = lo_g < hi_g

            # Vectorized >10 kb exclusion from blind eqtl_sp1 SNPs
            far = np.ones(len(ch_pos), dtype=bool)
            if len(blind_pos) > 0:
                b_idx = np.searchsorted(blind_pos, ch_pos)
                d_right = np.where(b_idx < len(blind_pos), np.abs(blind_pos[np.minimum(b_idx, len(blind_pos) - 1)] - ch_pos), 10**9)
                d_left = np.where(b_idx > 0, np.abs(ch_pos - blind_pos[np.maximum(b_idx - 1, 0)]), 10**9)
                far = (d_right > MIN_DIST_BP) & (d_left > MIN_DIST_BP)

            # Vectorized non-CDS mask
            c_idx = np.searchsorted(cds_s_arr, ch_pos, side="right") - 1
            in_cds = (c_idx >= 0) & (ch_pos <= cds_e_arr[np.maximum(c_idx, 0)])

            cand_mask = in_cis & far & (~in_cds)
            cand_rel = np.flatnonzero(cand_mask)
            print(f"    chr{ch}: {len(cand_rel):,}/{len(ch_pos):,} non-coding >10kb cis-window SNPs")

            # Read HDF5 in contiguous chunks covering candidate SNPs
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

                # Residualize genotype matrix on intercept + 10 kinship PCs
                G_res = G - (G @ Q_cov) @ Q_cov.T
                g_ss = np.sum(G_res * G_res, axis=1)

                # Vectorized per-SNP testing against genes in its +-15 kb window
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
        f"    Ath OLS scan done: {n_snps_tested:,} MAF>={MIN_MAF} SNPs tested, "
        f"{n_sig_pairs:,} sig pairs (p<{PVAL_THRESH}), {len(lead_df):,} disjoint eGenes"
    )
    if len(lead_df) == 0:
        raise RuntimeError("No significant disjoint Arabidopsis cis-eQTLs found!")

    # Deduplicate SNP coordinates before allele lookup (keep strongest gene per SNP)
    lead_df = lead_df.sort_values("neg_log10_pval", ascending=False).drop_duplicates(
        subset=["chrom_raw", "pos_bp"], keep="first"
    )
    needed = {(str(r.chrom_raw), int(r.pos_bp)) for r in lead_df.itertuples(index=False)}
    vcf_alleles = _lookup_ath_vcf_alleles(vcf_gz, needed, fasta)
    print(f"    Matched biallelic Ref/Alt alleles in Ensembl r63 1001G VCF: {len(vcf_alleles)}/{len(needed)}")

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

    bal_df = _select_balanced_12way_target(ver_df, target_total=target_rows, seed=SEED)
    q75 = float(np.quantile(bal_df["abs_effect"], 0.75))
    bal_df["is_strong_effect"] = (bal_df["abs_effect"] >= q75).astype(int)

    d_pk, l_pk, c_pk, in_cns, cns_sp, in_loop, starr = [], [], [], [], [], [], []
    for ch, pos in zip(bal_df["chrom_raw"], bal_df["pos_bp"]):
        dp, lp, cp = nearest_peak_stats(int(pos), atac[str(ch)])
        d_pk.append(dp)
        l_pk.append(lp)
        c_pk.append(cp)
        ic, sc = query_cns_point(int(pos), ath_cns[str(ch)])
        in_cns.append(ic)
        cns_sp.append(sc)
        in_loop.append(1.0 if point_in_intervals(int(pos), *loop_iv[str(ch)]) else 0.0)
        starr.append(1.0 if point_in_intervals(int(pos), *starr_iv[str(ch)]) else 0.0)

    bal_df = bal_df.reset_index(drop=True)
    bal_df["variant_id"] = [f"tr_cs_ath_{i:05d}" for i in range(1, len(bal_df) + 1)]
    bal_df["chrom"] = "chr" + bal_df["chrom_raw"].astype(str)
    bal_df["cell_type"] = "leaf"
    bal_df["dist_to_peak_bp"] = np.array(d_pk, dtype=np.float32)
    bal_df["peak_len_bp"] = np.array(l_pk, dtype=np.float32)
    bal_df["dist_to_peak_center_bp"] = np.array(c_pk, dtype=np.float32)
    bal_df["peak_open_frac_target_ct"] = np.where(bal_df["dist_to_peak_bp"] == 0.0, 0.5, 0.05).astype(np.float32)
    bal_df["peak_open_frac_mean_all_ct"] = bal_df["peak_open_frac_target_ct"]
    bal_df["peak_ct_specificity_tau"] = np.zeros(len(bal_df), dtype=np.float32)
    bal_df["peak_ct_zscore"] = np.zeros(len(bal_df), dtype=np.float32)
    bal_df["in_cns"] = np.array(in_cns, dtype=np.float32)
    bal_df["cns_species_count"] = np.array(cns_sp, dtype=np.float32)
    bal_df["in_hic_loop"] = np.array(in_loop, dtype=np.float32)
    bal_df["starr_activity"] = np.array(starr, dtype=np.float32)
    bal_df["species_clade"] = "dicot_arabidopsis"

    min_d = min(
        _min_dist_to_blind(str(c), int(p), blind_pos_idx)
        for c, p in zip(bal_df["chrom_raw"], bal_df["pos_bp"])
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
        "min_maf": float(MIN_MAF),
        "pval_threshold": float(PVAL_THRESH),
        "snps_tested_maf_noncoding_disjoint": int(n_snps_tested),
        "raw_sig_pairs": int(n_sig_pairs),
        "unique_disjoint_egenes_pre_vcf": int(len(lead_df)),
        "disjoint_noncoding_verified_pool": int(len(ver_df)),
        "disjoint_pool_sign_counts": {
            str(k): int(v) for k, v in ver_df["effect_sign"].value_counts().sort_index().items()
        },
        "balanced_12way_rows": int(len(bal_df)),
        "unique_target_genes": int(bal_df["target_gene_id"].nunique()),
        "sign_counts": {
            str(k): int(v) for k, v in bal_df["effect_sign"].value_counts().sort_index().items()
        },
        "median_dist_to_tss_bp": float(np.median(bal_df["dist_to_tss_bp"])),
        "in_cns_hits": int((bal_df["in_cns"] > 0).sum()),
        "cns_species_max": float(bal_df["cns_species_count"].max()) if len(bal_df) else 0.0,
        "ref_base_match_rate": float(n_matched / n_checked),
        "ref_base_matched": int(n_matched),
        "target_gene_overlap_with_blind": int(len(set(bal_df["target_gene_id"]) & blind_genes)),
        "min_dist_to_blind_bp": int(min_d),
    }
    print(
        f"    Arabidopsis train: {len(bal_df)} 12-way balanced SNPs across {meta['unique_target_genes']} "
        f"genes (pool={len(ver_df)}, ref={n_matched}/{n_checked}, min_dist={min_d:,} bp, "
        f"in_cns={meta['in_cns_hits']}, median_tss_dist={meta['median_dist_to_tss_bp']:.0f} bp)"
    )
    return bal_df, meta


def build_unused_rice_indica_train(
    blind_genes: set[str], blind_pos_idx: dict[str, np.ndarray]
) -> tuple[pd.DataFrame, dict[str, Any]]:
    print("[Task 2b] Building unused leak-free Rice Indica (monocot) cis-eQTL training subset...")
    chroms = {str(c) for c in range(1, 13)}
    fasta = load_fasta_gz(
        SSD_ROOT / "oryza_sativa/reference/Oryza_sativa.IRGSP-1.0.dna.toplevel.fa.gz",
        chroms,
    )
    genes, cds_iv = parse_gff3_genes_and_cds(
        SSD_ROOT / "oryza_sativa/reference/Oryza_sativa.IRGSP-1.0.63.gff3.gz",
        chroms,
    )
    atac, cns_iv, loop_iv, starr_iv = load_rice_context_tracks(include_cns=True)

    rice_dir = RAW_EQTL_DIR / "castanera2023_rice"
    expr_zip = rice_dir / "3.Expression_data.zip"
    snp_zip = rice_dir / "2.SNP_data.zip"

    # Castanera 2023 / Groen 2020 Indica Wet leaf VST RNA-seq (126 accessions, 3 reps averaged)
    # Completely independent subspecies from blind eqtl_sp2 (Japonica, 82 accessions)!
    with zipfile.ZipFile(expr_zip) as zf:
        cov_df = pd.read_csv(zf.open("3.Expression_data/indica/Indica_covariates_ordered.txt"), sep="\t")
        tx_df = pd.read_csv(
            zf.open("3.Expression_data/indica/transcript-file.txt"),
            sep=r"\s+",
            header=None,
            names=["tx_id", "chr_raw", "start", "end"],
        )
        expr_dfs = [
            pd.read_csv(zf.open(f"3.Expression_data/indica/Wet_R{r}_vst_ordered.txt"), sep="\t")
            for r in (1, 2, 3)
        ]

    samples = list(expr_dfs[0].columns)
    assert samples == list(cov_df["var"].astype(str)), "Indica covariate sample order mismatch!"
    n_samples = len(samples)
    expr_mat = (
        expr_dfs[0].to_numpy(dtype=np.float64)
        + expr_dfs[1].to_numpy(dtype=np.float64)
        + expr_dfs[2].to_numpy(dtype=np.float64)
    ) / 3.0
    tx_ids = list(expr_dfs[0].index)

    tx_meta: dict[str, tuple[str, int, str]] = {}
    for row in tx_df.itertuples(index=False):
        ch = str(row.chr_raw).replace("chr", "").lstrip("0")
        if ch not in chroms:
            continue
        m = re.match(r"^OS(\d{2})T(\d{7})", str(row.tx_id).upper())
        if not m:
            continue
        gid = f"Os{m.group(1)}g{m.group(2)}"
        if gid in blind_genes:
            continue
        if gid in genes:
            gch, tss, _st, _gs, _ge = genes[gid]
            if gch == ch:
                tx_meta[str(row.tx_id)] = (ch, tss, gid)

    k9 = cov_df["k9group"].to_numpy()
    cats = sorted(np.unique(k9))
    C_mat = np.column_stack([np.ones(n_samples)] + [(k9 == c).astype(np.float64) for c in cats[1:]])
    Q_cov, _ = np.linalg.qr(C_mat)
    df_resid = n_samples - C_mat.shape[1] - 1

    expr_by_chr: dict[str, list[tuple[int, str, np.ndarray]]] = {c: [] for c in chroms}
    for i, tid in enumerate(tx_ids):
        if tid not in tx_meta:
            continue
        y = expr_mat[i]
        if np.std(y) < 0.15:
            continue
        y_res = y - Q_cov @ (Q_cov.T @ y)
        if np.std(y_res) < 0.10:
            continue
        ch, tss, gid = tx_meta[tid]
        expr_by_chr[ch].append((tss, gid, y_res))

    for c in chroms:
        expr_by_chr[c].sort(key=lambda x: x[0])
    tss_arrays = {c: [x[0] for x in expr_by_chr[c]] for c in chroms}

    CIS_WINDOW = 15_000
    best_per_gene: dict[str, dict[str, Any]] = {}
    n_sig_pairs = 0

    with zipfile.ZipFile(snp_zip) as zf:
        with zf.open("2.SNP_data/SNP_matrix_final_IRGC_Indica_MAF003.lfmm") as fh:
            header = fh.readline().decode("ascii").strip().split("\t")
            assert len(header) == n_samples, f"Indica sample mismatch: {len(header)} vs {n_samples}"
            for raw_line in fh:
                line = raw_line.decode("ascii").strip()
                if not line:
                    continue
                tab_idx = line.find("\t")
                m = re.match(r"^chr(\d{2})_(\d+)$", line[:tab_idx])
                if not m:
                    continue
                ch = m.group(1).lstrip("0")
                if ch not in chroms:
                    continue
                pos = int(m.group(2))
                t_arr = tss_arrays[ch]
                lo = bisect.bisect_left(t_arr, pos - CIS_WINDOW)
                hi = bisect.bisect_right(t_arr, pos + CIS_WINDOW)
                if lo >= hi:
                    continue
                # Strictly >10,000 bp from ANY blind eqtl_sp2 variant
                if not _is_far_from_blind(ch, pos, blind_pos_idx, MIN_DIST_BP):
                    continue
                # Strictly non-coding (outside CDS)
                if point_in_intervals(pos, *cds_iv[ch]):
                    continue
                vals_str = line[tab_idx + 1 :].split("\t")
                g = np.empty(n_samples, dtype=np.float64)
                n_na = 0
                for j, vs in enumerate(vals_str):
                    if vs == "NA" or vs == "9":
                        g[j] = np.nan
                        n_na += 1
                    else:
                        g[j] = float(vs)
                if n_na > 12:
                    continue
                if n_na > 0:
                    g[np.isnan(g)] = np.nanmean(g)
                if np.std(g) < 0.15:
                    continue
                g_res = g - Q_cov @ (Q_cov.T @ g)
                g_ss = float(np.dot(g_res, g_res))
                if g_ss < 1e-6:
                    continue
                for idx_g in range(lo, hi):
                    tss, gid, y_res = expr_by_chr[ch][idx_g]
                    xy = float(np.dot(g_res, y_res))
                    beta = xy / g_ss
                    y_ss = float(np.dot(y_res, y_res))
                    r2 = (xy * xy) / (g_ss * y_ss + 1e-18)
                    if r2 < 0.085 or r2 >= 0.9999:
                        continue
                    t_stat = np.sign(beta) * np.sqrt(r2 * df_resid / max(1.0 - r2, 1e-12))
                    pval = float(2.0 * stats.t.sf(abs(t_stat), df_resid))
                    if pval < 1e-3:
                        n_sig_pairs += 1
                        rec = {
                            "chrom_raw": ch,
                            "pos_bp": pos,
                            "target_gene_id": gid,
                            "dist_to_tss_bp": int(abs(pos - tss)),
                            "effect_beta": float(beta),
                            "pval": max(pval, 1e-300),
                            "neg_log10_pval": float(-np.log10(max(pval, 1e-300))),
                            "r2": float(r2),
                        }
                        prev = best_per_gene.get(gid)
                        if prev is None or rec["neg_log10_pval"] > prev["neg_log10_pval"]:
                            best_per_gene[gid] = rec

    lead_df = pd.DataFrame(list(best_per_gene.values()))
    print(f"    Indica raw sig pairs (p<1e-3, r2>=0.085, +/-15kb): {n_sig_pairs}, disjoint eGenes: {len(lead_df)}")

    needed = {(str(r.chrom_raw), int(r.pos_bp)) for r in lead_df.itertuples(index=False)}
    vcf_alleles = lookup_rice_vcf_alleles(needed, fasta)
    print(f"    Matched biallelic Ref/Alt alleles in IRGSP-1.0 VCF: {len(vcf_alleles)}/{len(needed)}")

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
    vcf_df = vcf_df.sort_values("neg_log10_pval", ascending=False).drop_duplicates(
        subset=["chrom_raw", "pos_bp"], keep="first"
    )
    ver_df, n_matched, n_checked = extract_2kb_windows(vcf_df, fasta, chrom_col="chrom_raw")
    assert n_checked > 0 and n_matched == n_checked, f"IRGSP-1.0 ref mismatch: {n_matched}/{n_checked}"

    bal_df = balance_12way_mutation_signs(ver_df, seed=SEED)
    q75 = float(np.quantile(bal_df["abs_effect"], 0.75))
    bal_df["is_strong_effect"] = (bal_df["abs_effect"] >= q75).astype(int)

    d_pk, l_pk, c_pk, in_cns, cns_sp, in_loop, starr = [], [], [], [], [], [], []
    for ch, pos in zip(bal_df["chrom_raw"], bal_df["pos_bp"]):
        dp, lp, cp = nearest_peak_stats(int(pos), atac[str(ch)])
        d_pk.append(dp)
        l_pk.append(lp)
        c_pk.append(cp)
        ic, sc = query_cns_point(int(pos), cns_iv[str(ch)])
        in_cns.append(ic)
        cns_sp.append(sc)
        in_loop.append(1.0 if point_in_intervals(int(pos), *loop_iv[str(ch)]) else 0.0)
        starr.append(1.0 if point_in_intervals(int(pos), *starr_iv[str(ch)]) else 0.0)

    bal_df = bal_df.reset_index(drop=True)
    bal_df["variant_id"] = [f"tr_cs_osa_{i:05d}" for i in range(1, len(bal_df) + 1)]
    bal_df["chrom"] = "chr" + bal_df["chrom_raw"].astype(str)
    bal_df["cell_type"] = "leaf"
    bal_df["dist_to_peak_bp"] = np.array(d_pk, dtype=np.float32)
    bal_df["peak_len_bp"] = np.array(l_pk, dtype=np.float32)
    bal_df["dist_to_peak_center_bp"] = np.array(c_pk, dtype=np.float32)
    bal_df["peak_open_frac_target_ct"] = np.where(bal_df["dist_to_peak_bp"] == 0.0, 0.5, 0.05).astype(np.float32)
    bal_df["peak_open_frac_mean_all_ct"] = bal_df["peak_open_frac_target_ct"]
    bal_df["peak_ct_specificity_tau"] = np.zeros(len(bal_df), dtype=np.float32)
    bal_df["peak_ct_zscore"] = np.zeros(len(bal_df), dtype=np.float32)
    bal_df["in_cns"] = np.array(in_cns, dtype=np.float32)
    bal_df["cns_species_count"] = np.array(cns_sp, dtype=np.float32)
    bal_df["in_hic_loop"] = np.array(in_loop, dtype=np.float32)
    bal_df["starr_activity"] = np.array(starr, dtype=np.float32)
    bal_df["species_clade"] = "monocot_rice"

    min_d = min(
        _min_dist_to_blind(str(c), int(p), blind_pos_idx)
        for c, p in zip(bal_df["chrom_raw"], bal_df["pos_bp"])
    )
    meta = {
        "source": "Castanera et al. eLife 2023 / Groen et al. Nature 2020 Indica Wet leaf (126 accessions, 3 reps averaged; independent subspecies from blind Japonica 82 accessions) + Ensembl Plants 3K-RG VCF",
        "reference_genome": "IRGSP-1.0 (Ensembl Plants r63)",
        "indica_accessions": int(n_samples),
        "cis_window_bp": CIS_WINDOW,
        "raw_sig_pairs_p1e3": int(n_sig_pairs),
        "disjoint_noncoding_verified_pool": int(len(ver_df)),
        "disjoint_pool_sign_counts": {
            str(k): int(v) for k, v in ver_df["effect_sign"].value_counts().sort_index().items()
        },
        "balanced_12way_rows": int(len(bal_df)),
        "unique_target_genes": int(bal_df["target_gene_id"].nunique()),
        "sign_counts": {
            str(k): int(v) for k, v in bal_df["effect_sign"].value_counts().sort_index().items()
        },
        "in_cns_hits": int((bal_df["in_cns"] > 0).sum()),
        "cns_species_max": float(bal_df["cns_species_count"].max()) if len(bal_df) else 0.0,
        "ref_base_match_rate": float(n_matched / n_checked),
        "ref_base_matched": int(n_matched),
        "target_gene_overlap_with_blind": int(len(set(bal_df["target_gene_id"]) & blind_genes)),
        "min_dist_to_blind_bp": int(min_d),
    }
    print(
        f"    Rice Indica train: {len(bal_df)} 12-way balanced SNPs across {meta['unique_target_genes']} "
        f"genes (pool={len(ver_df)}, ref={n_matched}/{n_checked}, min_dist={min_d:,} bp, in_cns={meta['in_cns_hits']})"
    )
    return bal_df, meta


def verify_anti_leak(
    comb_full: pd.DataFrame,
    blind_sp1_v: pd.DataFrame,
    blind_sp1_y: pd.DataFrame,
    blind_sp2_v: pd.DataFrame,
    blind_sp2_y: pd.DataFrame,
    blind_comb_v: pd.DataFrame,
    blind_comb_y: pd.DataFrame,
) -> dict[str, Any]:
    """Hard anti-leak assertions across variant_id, target_gene_id, 10 kb coords, and FASTA bases."""
    train_ids = set(comb_full["variant_id"].astype(str))
    all_blind_ids = (
        set(blind_sp1_v["variant_id"].astype(str))
        | set(blind_sp2_v["variant_id"].astype(str))
        | set(blind_comb_v["variant_id"].astype(str))
    )
    vid_overlap = len(train_ids & all_blind_ids)
    assert vid_overlap == 0, f"variant_id overlap detected: {vid_overlap}"

    train_genes = set(comb_full["target_gene_id"].astype(str))
    all_blind_genes = (
        set(blind_sp1_y["target_gene_id"].astype(str))
        | set(blind_sp2_y["target_gene_id"].astype(str))
        | set(blind_comb_y["target_gene_id"].astype(str))
    )
    gene_overlap = len(train_genes & all_blind_genes)
    assert gene_overlap == 0, f"target_gene_id overlap detected: {gene_overlap}"

    sp1_idx = _build_pos_index(blind_sp1_v)
    sp2_idx = _build_pos_index(blind_sp2_v)
    near_ath = 0
    near_osa = 0
    min_d_ath = 10**9
    min_d_osa = 10**9
    for clade, ch, pos in zip(
        comb_full["species_clade"].astype(str),
        comb_full["chrom"].astype(str),
        comb_full["pos_bp"].astype(int),
    ):
        if clade == "dicot_arabidopsis":
            d = _min_dist_to_blind(ch, pos, sp1_idx)
            min_d_ath = min(min_d_ath, d)
            if d <= MIN_DIST_BP:
                near_ath += 1
        elif clade == "monocot_rice":
            d = _min_dist_to_blind(ch, pos, sp2_idx)
            min_d_osa = min(min_d_osa, d)
            if d <= MIN_DIST_BP:
                near_osa += 1
        else:
            raise ValueError(f"Unexpected species_clade: {clade}")
    assert near_ath == 0, f"Arabidopsis train SNPs within {MIN_DIST_BP} bp of blind: {near_ath}"
    assert near_osa == 0, f"Rice train SNPs within {MIN_DIST_BP} bp of blind: {near_osa}"

    # Verify exact 2,001 bp FASTA center Ref/Alt match
    ref_len_ok = (comb_full["ref_seq_2kb"].str.len() == 2 * FLANK_BP + 1).all()
    alt_len_ok = (comb_full["alt_seq_2kb"].str.len() == 2 * FLANK_BP + 1).all()
    assert ref_len_ok and alt_len_ok, "Invalid 2kb window length!"
    ref_match = (
        comb_full["ref_seq_2kb"].str.slice(FLANK_BP, FLANK_BP + 1).str.upper()
        == comb_full["ref_allele"].str.upper()
    )
    alt_match = (
        comb_full["alt_seq_2kb"].str.slice(FLANK_BP, FLANK_BP + 1).str.upper()
        == comb_full["alt_allele"].str.upper()
    )
    assert ref_match.all(), f"Ref mismatch count: {int((~ref_match).sum())}"
    assert alt_match.all(), f"Alt mismatch count: {int((~alt_match).sum())}"

    return {
        "variant_id_overlap_all_blind": vid_overlap,
        "target_gene_id_overlap_all_blind": gene_overlap,
        "arabidopsis_within_10kb_of_blind": near_ath,
        "rice_within_10kb_of_blind": near_osa,
        "min_dist_to_blind_bp_arabidopsis": int(min_d_ath) if min_d_ath < 10**9 else None,
        "min_dist_to_blind_bp_rice": int(min_d_osa) if min_d_osa < 10**9 else None,
        "ref_base_match_count": int(ref_match.sum()),
        "alt_base_match_count": int(alt_match.sum()),
        "total_rows": int(len(comb_full)),
        "ref_base_match_rate": 1.0,
        "alt_base_match_rate": 1.0,
    }


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--skip-cns-patch",
        action="store_true",
        help="Do not touch tests/{dev,private,both}/ blind files; reuse existing Rice CNS audit if present.",
    )
    ap.add_argument("--ath-target-rows", type=int, default=1400)
    args = ap.parse_args()

    # 1. Task 1: Patch Rice CNS in-place only when explicitly requested
    if args.skip_cns_patch and AUDIT_JSON_PATH.exists():
        prev_audit = json.loads(AUDIT_JSON_PATH.read_text(encoding="utf-8"))
        cns_report = prev_audit.get("rice_cns_patch_report", {"skipped": True})
        print("[Task 1] Skipping Rice CNS patch (--skip-cns-patch); keeping blind tests/ untouched.")
    else:
        cns_report = patch_rice_cns_in_s3()

    # 2. Load blind both-split tables for strict anti-leak construction & verification
    sp1_v = pd.read_parquet(TASK_DIR / "tests/both/eqtl_sp1/blind_data/variants.parquet")
    sp1_y = pd.read_parquet(TASK_DIR / "tests/both/eqtl_sp1/hidden_truth/labels.parquet")
    sp2_v = pd.read_parquet(TASK_DIR / "tests/both/eqtl_sp2/blind_data/variants.parquet")
    sp2_y = pd.read_parquet(TASK_DIR / "tests/both/eqtl_sp2/hidden_truth/labels.parquet")
    comb_v = pd.read_parquet(TASK_DIR / "tests/both/eqtl_combined/blind_data/variants.parquet")
    comb_y = pd.read_parquet(TASK_DIR / "tests/both/eqtl_combined/hidden_truth/labels.parquet")

    # Sanity: ensure Maize train_public/variants.parquet is intact & untouched
    mz_train = pd.read_parquet(TRAIN_PUBLIC_DIR / "variants.parquet")
    assert len(mz_train) == 25490, f"Unexpected Maize train_public row count: {len(mz_train)}"

    # 3. Task 2: Build leak-free pan-angiosperm cross-species eQTL training file
    ath_df, ath_meta = build_unused_arabidopsis_train(
        blind_genes=set(sp1_y["target_gene_id"].astype(str)),
        blind_pos_idx=_build_pos_index(sp1_v),
        target_rows=args.ath_target_rows,
    )
    osa_df, osa_meta = build_unused_rice_indica_train(
        blind_genes=set(sp2_y["target_gene_id"].astype(str)),
        blind_pos_idx=_build_pos_index(sp2_v),
    )

    parts = [p for p in (ath_df, osa_df) if len(p) > 0]
    assert parts, "No leak-free balanced cross-species training rows produced!"
    comb_full = pd.concat(parts, ignore_index=True)
    # Deterministic shuffle for clean mixed batching
    rng = np.random.default_rng(SEED)
    comb_full = comb_full.iloc[rng.permutation(len(comb_full))].reset_index(drop=True)

    anti_leak = verify_anti_leak(comb_full, sp1_v, sp1_y, sp2_v, sp2_y, comb_v, comb_y)
    # Exact 50/50 sign balance per species_clade
    for clade, grp in comb_full.groupby("species_clade"):
        vc = grp["effect_sign"].value_counts().to_dict()
        assert vc.get(1, 0) == vc.get(-1, 0) and vc.get(1, 0) > 0, f"Sign imbalance in {clade}: {vc}"
    out_df = comb_full[FINAL_TRAIN_COLS].copy()
    out_df.to_parquet(OUT_TRAIN_PATH, index=False)

    audit = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "output_file": str(OUT_TRAIN_PATH.relative_to(PROJECT_ROOT)),
        "schema_columns": FINAL_TRAIN_COLS,
        "n_columns": len(FINAL_TRAIN_COLS),
        "total_rows": int(len(out_df)),
        "species_clade_counts": {
            str(k): int(v) for k, v in out_df["species_clade"].value_counts().sort_index().items()
        },
        "maize_train_public_variants_untouched_rows": int(len(mz_train)),
        "rice_cns_patch_report": cns_report,
        "species_builds": {
            "dicot_arabidopsis": ath_meta,
            "monocot_rice": osa_meta,
        },
        "anti_leak_verification": anti_leak,
    }
    AUDIT_JSON_PATH.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n=== DONE S3-v8 DEBIAS & LEAK-FREE CROSS-SPECIES TRAIN BUILD ===")
    print(f"Wrote {OUT_TRAIN_PATH} ({len(out_df)} rows x {len(FINAL_TRAIN_COLS)} cols)")
    print(f"Species counts: {audit['species_clade_counts']}")
    print(f"Anti-leak: {json.dumps(anti_leak)}")


if __name__ == "__main__":
    main()
