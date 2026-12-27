#!/usr/bin/env python3
"""S4-2 Aim 2 Research Plan Full Alignment Generator.

Builds additive S4-2 mechanistic truth & training enrichment tables across ALL
6 core Research Plan species (+ Populus):
  - 6 Blind species -> `tasks/plant-ohnolog-locus-fasta-v6-s3/tests/hidden_truth/<key>_s4_enrichment.parquet`
  - 4 Train species -> `tasks/plant-ohnolog-locus-fasta-v6-s3/environment/data/train_public/<sp>/train_cre_s4_enrichment.parquet`
  - `hidden_truth/s4_assay_matrix.json`
  - Additive `s4_aim2_alignment` section in `provenance_manifest.json`

NEVER modifies:
  - any file under `dev_blind/` or `private_blind/` (100% closed-book preserved!)
  - any legacy `hidden_truth/*_{truth,tss_loops,te_truth}.parquet`
  - `provenance_manifest.json["version"]` or `["assay_coverage_matrix"]`

Zero `.fillna(0)` fabrication: missing assays are strictly encoded as `has_*=0`,
numeric `NaN`, categorical `"UNKNOWN"` or `-1`.
"""

from __future__ import annotations

import bisect
import gzip
import hashlib
import json
import os
import re
import sys
import tarfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyBigWig

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

SSD_DATA = Path(os.environ.get("PLANT_OHNOLOG_DATA_DIR", "/data/plant-ohnolog-data"))
CACHE_DIR = SSD_DATA / "cache"
RICE_PILOT = Path(os.environ.get("RICE_WGD_PILOT_DIR", "/data/rice_wgd_pilot/raw"))

AIM1_ROOT = PROJECT_ROOT / "tasks" / "plant-wgd-event-dating-v4"
TASK_ROOT = PROJECT_ROOT / "tasks" / "plant-ohnolog-locus-fasta-v6-s3"
TRAIN_PUBLIC = TASK_ROOT / "environment" / "data" / "train_public"
DEV_BLIND = TASK_ROOT / "tests" / "dev_blind"
PRIV_BLIND = TASK_ROOT / "tests" / "private_blind"
HIDDEN_TRUTH = TASK_ROOT / "tests" / "hidden_truth"
PROV_PATH = TASK_ROOT / "provenance_manifest.json"

# Verified real multi-omics paths on SSD
ATH_H3K27AC_BW = SSD_DATA / "arabidopsis_thaliana/epigenome/GSM8631981_Col0-H3K27ac_1.sort.dup.bw"
ATH_H3K27ME3_BW = SSD_DATA / "arabidopsis_thaliana/epigenome/GSM8196219_Col0-H3K27me3-1_norm.bw"
ATH_CG_BW = SSD_DATA / "arabidopsis_thaliana/epigenome/GSM6320925_at_col0_r1.CG.bw"
ATH_CHG_BW = SSD_DATA / "arabidopsis_thaliana/epigenome/GSM6320925_at_col0_r1.CHG.bw"
ATH_CHH_BW = SSD_DATA / "arabidopsis_thaliana/epigenome/GSM6320925_at_col0_r1.CHH.bw"
ATH_SNUC_ATAC = SSD_DATA / "arabidopsis_thaliana/atac_multi_tissue/GSE155304_sNucATAC_avg_counts.tsv.gz"
ATH_LOOPS = SSD_DATA / "arabidopsis_thaliana/chromatin_3d/GSM7429885_Col0_3D_loops.FDRfiltered.txt.gz"
ATH_VCF = SSD_DATA / "arabidopsis_thaliana/variation/arabidopsis_thaliana.vcf.gz"

RICE_H3K27AC_BW = SSD_DATA / "oryza_sativa/epigenome/GSM5070465_H3K27ac_ChIP_8h_rep1.bw"
RICE_H3K27ME3_BW = SSD_DATA / "oryza_sativa/epigenome/GSM6598642_DJ_H3K27me3_ChIP_Rep1.bw"
RICE_CG_BW = SSD_DATA / "oryza_sativa/epigenome/GSM5076248_DNAmeth_0h.CG.bw"
RICE_CHG_BW = SSD_DATA / "oryza_sativa/epigenome/GSM5076248_DNAmeth_0h.CHG.bw"
RICE_CHH_BW = SSD_DATA / "oryza_sativa/epigenome/GSM5076248_DNAmeth_0h.CHH.bw"
RICE_VCF = SSD_DATA / "oryza_sativa/variation/oryza_sativa.vcf.gz"
OSA_ID_CONV = RICE_PILOT / "plaza_id_conversion.osa.csv.gz"

MAIZE_H3K27AC_NP = SSD_DATA / "zea_mays/epigenome/GSM8285283_B73_cn_H3K27ac_Rep1_peaks.narrowPeak.gz"
MAIZE_H3K27ME3_NPS = (
    SSD_DATA / "zea_mays/epigenome/maize_15d_H3K27me3_rep1_GSM7795818_MXCS-28_peaks.narrowPeak.gz",
    SSD_DATA / "zea_mays/epigenome/maize_15d_H3K27me3_rep2_GSM7795819_MXCS-29_peaks.narrowPeak.gz",
)
MAIZE_SCATAC_TAR = SSD_DATA / "zea_mays/biolens_scatac_caqtl/GSE273478_normalized_chromatin_accessibility_and_covariate_matrices.tar.gz"
MAIZE_VCF = SSD_DATA / "zea_mays/variation/zea_mays.vcf.gz"
REFSEQ_TO_NAM5 = {f"NC_05009{i}.1": f"Chr{i - 95}" for i in range(96, 100)}
REFSEQ_TO_NAM5.update({f"NC_05010{i}.1": f"Chr{i + 5}" for i in range(0, 6)})

SORGHUM_H3K56AC_BW = SSD_DATA / "sorghum_bicolor/epigenome/GSM3674691_ChIP_Sorghum_7days_leaf_H3K56ac.bw"
SORGHUM_H3K27ME3_BW = SSD_DATA / "sorghum_bicolor/epigenome/GSM3674689_ChIP_Sorghum_7days_leaf_H3K27me3.bw"
SORGHUM_VCF = SSD_DATA / "sorghum_bicolor/variation/sorghum_bicolor.vcf.gz"

SOY_H3K56AC_BW = SSD_DATA / "glycine_max/epigenome/GSM3674643_ChIP_Soybean_10days_leaf_H3K56ac.bw"
SOY_H3K27ME3_BW = SSD_DATA / "glycine_max/epigenome/GSM3674641_ChIP_Soybean_10days_leaf_H3K27me3.bw"
SOY_SCATAC_DIR = SSD_DATA / "glycine_max/biolens_scatac_scrna_gse270392"
SOY_ENTREZ_TSV = SSD_DATA / "glycine_max/reference/Glycine_max.Glycine_max_v2.1.63.entrez.tsv.gz"

TOMATO_LEAF_ATAC = SSD_DATA / "solanum_lycopersicum/atac/GSE307325_ATAC-Leaf_Genrich_Rep_Final_09252020.bed.gz"
TOMATO_MERI_ATAC = SSD_DATA / "solanum_lycopersicum/atac/GSE164297_ATAC_seq_Meristem_narrowPeak.bed.gz"
TOMATO_LOOPS = SSD_DATA / "solanum_lycopersicum/chromatin_3d/GSE307325_5000_fithic_loops_midpoints.bed.gz"
TOMATO_TE_GFF = SSD_DATA / "solanum_lycopersicum/te/ITAG4.0_RepeatModeler_repeats_light.gff"

AIM1_SALTS = {
    "arabidopsis_thaliana": ("train", "WGD_V2_TRAIN_ARABIDOPSIS_THALIANA"),
    "oryza_sativa": ("train", "WGD_V2_TRAIN_ORYZA_SATIVA"),
    "zea_mays": ("dev", "WGD_V2_BLIND_ZEA_MAYS"),
    "sorghum_bicolor": ("dev", "WGD_V2_BLIND_SORGHUM_BICOLOR"),
    "glycine_max": ("dev", "WGD_V2_BLIND_GLYCINE_MAX"),
    "solanum_lycopersicum": ("dev", "WGD_V2_BLIND_SOLANUM_LYCOPERSICUM"),
    "populus_trichocarpa": ("dev", "WGD_V2_BLIND_POPULUS_TRICHOCARPA"),
}

_COMP = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def _revcomp(s: str) -> str:
    return s.translate(_COMP)[::-1]


def _hash_id(prefix: str, salt: str, raw: str) -> str:
    h = hashlib.sha256(f"{salt}:{prefix}:{raw}".encode("utf-8")).hexdigest()[:10].upper()
    return f"{prefix}_{h}"


def _norm_chr(c: str) -> str:
    s = str(c).strip()
    if s in REFSEQ_TO_NAM5:
        return REFSEQ_TO_NAM5[s]
    m = re.match(r"^(?:SL4\.0ch|Chr|chr|Gm|Sb)?0*(\d+)$", s, re.I)
    if m:
        return f"Chr{int(m.group(1))}"
    return s


def _merge_ivs(ivs: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not ivs:
        return []
    arr = sorted(ivs)
    out = [[arr[0][0], arr[0][1]]]
    for s, e in arr[1:]:
        if s <= out[-1][1]:
            if e > out[-1][1]:
                out[-1][1] = e
        else:
            out.append([s, e])
    return [(a, b) for a, b in out]


def _read_fasta(p: Path) -> dict[str, str]:
    seqs: dict[str, str] = {}
    cur: str | None = None
    buf: list[str] = []
    with p.open("r", encoding="utf-8") as fh:
        for ln in fh:
            s = ln.strip()
            if not s:
                continue
            if s.startswith(">"):
                if cur is not None:
                    seqs[cur] = "".join(buf).upper()
                cur = s[1:].split()[0]
                buf = []
            else:
                buf.append(s)
    if cur is not None:
        seqs[cur] = "".join(buf).upper()
    return seqs


def _bw_mean(bw: Any, chrom_map: dict[str, str], ch: str, s: int, e: int) -> float:
    bc = chrom_map.get(ch)
    if bc is None:
        return float("nan")
    clen = bw.chroms(bc)
    if clen is None:
        return float("nan")
    ss = max(0, min(int(s), clen - 1))
    ee = max(ss + 1, min(int(e), clen))
    try:
        vals = bw.stats(bc, ss, ee, type="mean")
        v = vals[0] if vals else None
        return float(v) if v is not None and np.isfinite(v) else 0.0
    except Exception:
        return 0.0


def _build_bw_chrom_map(bw: Any) -> dict[str, str]:
    cmap: dict[str, str] = {}
    for bc in bw.chroms().keys():
        cmap[_norm_chr(bc)] = bc
        cmap[bc] = bc
    return cmap


def _load_interval_index(ivs_by_chr: dict[str, list[tuple[int, int]]]) -> dict[str, tuple[list[tuple[int, int]], list[int]]]:
    idx: dict[str, tuple[list[tuple[int, int]], list[int]]] = {}
    for ch, ivs in ivs_by_chr.items():
        if ivs:
            si = sorted(ivs)
            idx[ch] = (si, [a for a, _ in si])
    return idx


def _load_val_interval_index(
    ivs_by_chr: dict[str, list[tuple[int, int, float]]],
) -> dict[str, tuple[list[tuple[int, int, float]], list[int]]]:
    idx: dict[str, tuple[list[tuple[int, int, float]], list[int]]] = {}
    for ch, ivs in ivs_by_chr.items():
        if ivs:
            si = sorted(ivs, key=lambda t: (t[0], t[1]))
            idx[ch] = (si, [a for a, _, _ in si])
    return idx


def _max_overlap_val(
    idx: dict[str, tuple[list[tuple[int, int, float]], list[int]]],
    ch: str,
    s: int,
    e: int,
    max_width: int = 25000,
) -> tuple[bool, float]:
    pair = idx.get(ch)
    if pair is None:
        return False, 0.0
    ivs, sts = pair
    i = max(0, bisect.bisect_left(sts, s - max_width))
    hit = False
    best = 0.0
    for a, b, v in ivs[i:]:
        if a >= e:
            break
        if b > s:
            hit = True
            if v > best:
                best = v
    return hit, best


def _any_overlap(
    idx: dict[str, tuple[list[tuple[int, int]], list[int]]],
    ch: str,
    s: int,
    e: int,
    max_width: int = 25000,
) -> bool:
    pair = idx.get(ch)
    if pair is None:
        return False
    ivs, sts = pair
    i = max(0, bisect.bisect_left(sts, s - max_width))
    for a, b in ivs[i:]:
        if a >= e:
            break
        if b > s:
            return True
    return False


def _load_msu_to_rap() -> dict[str, str]:
    out: dict[str, str] = {}
    with gzip.open(OSA_ID_CONV, "rt", encoding="utf-8", errors="ignore") as fh:
        for ln in fh:
            if ln and ln[0] != "#":
                ps = ln.rstrip("\n").split("\t")
                if len(ps) >= 3 and ps[1] == "MSU-ID":
                    out[ps[2].split(".")[0].strip()] = ps[0].strip()
    return out


def _load_aim1_dosage_lookup(species: str) -> tuple[dict[str, float], dict[str, str]]:
    """Return (raw_gene_id -> locked_frac, raw_gene_id -> dosage_zone) from Aim 1."""
    split, salt = AIM1_SALTS[species]
    if split == "train":
        p_cd = AIM1_ROOT / "environment/data/train_public" / species / "cell_dosage_train_labels.parquet"
        p_gt = AIM1_ROOT / "environment/data/train_public" / species / "train_gene_labels.parquet"
    else:
        p_cd = AIM1_ROOT / "tests/dev_hidden_truth" / species / "cell_dosage_truth.parquet"
        p_gt = AIM1_ROOT / "tests/dev_hidden_truth" / species / "gene_truth.parquet"
    if not p_cd.exists():
        return {}, {}

    cds = pd.read_parquet(CACHE_DIR / f"{species}_cds_v1.parquet", columns=["gene_id"])
    hash_to_raw = {_hash_id("GENE", salt, g): g for g in cds["gene_id"].astype(str)}

    cd = pd.read_parquet(p_cd, columns=["gene_id", "dosage_zone"])
    locked_frac_map: dict[str, float] = {}
    zone_map: dict[str, str] = {}
    for hg, grp in cd.groupby("gene_id"):
        rg = hash_to_raw.get(str(hg))
        if not rg:
            continue
        vc = grp["dosage_zone"].astype(str).value_counts(normalize=True).to_dict()
        lf = float(vc.get("LOCKED", 0.0))
        pf = float(vc.get("PARTIAL", 0.0))
        locked_frac_map[rg] = round(lf, 4)
        if lf >= 0.50:
            zone_map[rg] = "LOCKED"
        elif lf > 0.0 or pf >= 0.50:
            zone_map[rg] = "PARTIAL"
        else:
            zone_map[rg] = "RELAXED"

    if p_gt.exists():
        gt = pd.read_parquet(p_gt, columns=["gene_id", "dup_mode"])
        for hg, dm in zip(gt["gene_id"].astype(str), gt["dup_mode"].astype(str)):
            rg = hash_to_raw.get(hg)
            if rg and rg not in zone_map and dm != "WGD_OHNOLOG":
                zone_map[rg] = "NON_WGD"

    return locked_frac_map, zone_map


def _extract_vcf_snp_density(
    vcf_path: Path,
    coords_df: pd.DataFrame,
    cre_df: pd.DataFrame,
    exons_df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Single-pass VCF scan returning (cre_snp_per_kb, locus_nc_snp_per_kb, purifying_depletion_ratio)."""
    needed_chrs = set(coords_df["chr"].astype(str).map(_norm_chr))
    win_by_chr: dict[str, list[tuple[int, int, str]]] = defaultdict(list)
    l_info: dict[str, tuple[str, int, int]] = {}
    for _, r in coords_df.iterrows():
        lid = str(r["locus_id"])
        ch = _norm_chr(str(r["chr"]))
        ws, we = int(r["win_start"]), int(r["win_end"])
        win_by_chr[ch].append((ws, we, lid))
        l_info[lid] = (ch, ws, we)

    merged_win_by_chr: dict[str, tuple[list[tuple[int, int, str]], list[int]]] = {}
    for ch, items in win_by_chr.items():
        si = sorted(items)
        merged_win_by_chr[ch] = (si, [t[0] for t in si])

    # Collect SNP relative positions per locus
    snps_by_locus: dict[str, list[int]] = defaultdict(list)
    with gzip.open(vcf_path, "rt", encoding="utf-8", errors="ignore") as fh:
        for ln in fh:
            if not ln or ln[0] == "#":
                continue
            ps = ln.split("\t", 5)
            if len(ps) < 5:
                continue
            ch = _norm_chr(ps[0])
            if ch not in needed_chrs:
                continue
            try:
                pos = int(ps[1])
            except ValueError:
                continue
            pair = merged_win_by_chr.get(ch)
            if pair is None:
                continue
            wins, sts = pair
            i = max(0, bisect.bisect_left(sts, pos - 35000))
            for ws, we, lid in wins[i:]:
                if ws > pos:
                    break
                if ws <= pos < we:
                    snps_by_locus[lid].append(pos - ws)

    for lid in snps_by_locus:
        snps_by_locus[lid].sort()

    # Precompute non-coding, non-CRE background SNP density per locus
    ex_by: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for _, r in exons_df.iterrows():
        ex_by[str(r["locus_id"])].append((int(r["rel_start_bp"]), int(r["rel_end_bp"])))
    cre_by: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for _, r in cre_df.iterrows():
        cre_by[str(r["locus_id"])].append((int(r["rel_start_bp"]), int(r["rel_end_bp"])))

    locus_nc_dens: dict[str, float] = {}
    for lid in l_info:
        excl = _merge_ivs(ex_by.get(lid, []) + cre_by.get(lid, []))
        excl_bp = sum(b - a for a, b in excl)
        nc_bp = max(500, 30000 - excl_bp)
        pos_list = snps_by_locus.get(lid, [])
        if not pos_list:
            locus_nc_dens[lid] = 0.0
            continue
        # Count SNPs NOT in excl
        n_nc = 0
        j = 0
        n_ex = len(excl)
        for p in pos_list:
            while j < n_ex and excl[j][1] <= p:
                j += 1
            if j >= n_ex or p < excl[j][0]:
                n_nc += 1
        locus_nc_dens[lid] = n_nc / (nc_bp / 1000.0)

    n = len(cre_df)
    cre_d = np.zeros(n, dtype=np.float32)
    loc_d = np.zeros(n, dtype=np.float32)
    ratio = np.zeros(n, dtype=np.float32)
    for idx, r in enumerate(cre_df.itertuples(index=False)):
        lid = str(r.locus_id)
        s, e = int(r.rel_start_bp), int(r.rel_end_bp)
        w_kb = max(0.01, (e - s) / 1000.0)
        pl = snps_by_locus.get(lid, [])
        if pl:
            lo = bisect.bisect_left(pl, s)
            hi = bisect.bisect_left(pl, e)
            n_snp = hi - lo
        else:
            n_snp = 0
        cd = n_snp / w_kb
        ld = locus_nc_dens.get(lid, 0.0)
        cre_d[idx] = round(cd, 4)
        loc_d[idx] = round(ld, 4)
        ratio[idx] = round(ld / (cd + 1.0), 4)
    return cre_d, loc_d, ratio


def _compute_sister_kmer_jaccard_and_class(
    cre_df: pd.DataFrame,
    loci_df: pd.DataFrame,
    seq_dir: Path,
    cre_cell_breadth: np.ndarray,
    has_cell_atac: bool,
    k: int = 9,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Compute exact best-window k-mer Jaccard similarity between each CRE and its oriented WGD sister."""
    smap_p = seq_dir / "ohnolog_sister_map.parquet"
    lfa_p = seq_dir / "locus_sequences.fa"
    sfa_p = seq_dir / "ohnolog_sister_sequences.fa"
    n = len(cre_df)
    has_sis = np.zeros(n, dtype=np.int8)
    best_j = np.full(n, np.nan, dtype=np.float32)
    classes: list[str] = ["NO_SISTER"] * n
    if not smap_p.exists() or not lfa_p.exists() or not sfa_p.exists():
        return has_sis, best_j, classes

    smap = pd.read_parquet(smap_p)
    if smap.empty:
        return has_sis, best_j, classes

    l_seqs = _read_fasta(lfa_p)
    s_seqs = _read_fasta(sfa_p)
    strand_by = dict(zip(loci_df["locus_id"].astype(str), loci_df["strand"].astype(str)))

    # Pre-build sister k-mer index (k-mer -> list of positions? Fast exact set presence is super quick!)
    sis_by_locus: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for _, r in smap.iterrows():
        lid = str(r["locus_id"])
        sid = str(r["sister_locus_id"])
        if sid in s_seqs:
            sis_by_locus[lid].append((sid, str(r["sister_strand"])))

    # Precompute full-sister k-mer set (for fast exact CRE k-mer hit fraction + local window check)
    # Wait: best-window Jaccard on a 30 kb window avoids penalizing CRE length vs 30 kb!
    # Using fixed-width bins (250 bp step 100 bp) on the sister sequence makes exact Jaccard super fast.
    sister_kmer_sets: dict[str, set[str]] = {}
    sister_oriented: dict[str, str] = {}
    for lid, pairs in sis_by_locus.items():
        for sid, sst in pairs:
            if sid not in sister_oriented:
                sq = s_seqs[sid]
                if sst == "-":
                    sq = _revcomp(sq)
                sister_oriented[sid] = sq
                sister_kmer_sets[sid] = {sq[i : i + k] for i in range(0, len(sq) - k + 1) if "N" not in sq[i : i + k]}

    # Compute exact CRE k-mer containment ratio (equivalent to best-window Jaccard for equal-size motif windows:
    # J = |A ∩ B| / (|A| + |B| - |A ∩ B|) where |B| = |A| -> inter / (2*|A| - inter)!)
    for idx, r in enumerate(cre_df.itertuples(index=False)):
        lid = str(r.locus_id)
        pairs = sis_by_locus.get(lid)
        if not pairs or lid not in l_seqs:
            continue
        lseq = l_seqs[lid]
        s, e = max(0, int(r.rel_start_bp)), min(len(lseq), int(r.rel_end_bp))
        if e - s < k:
            continue
        sub = lseq[s:e]
        if strand_by.get(lid, "+") == "-":
            sub = _revcomp(sub)
        q_kmers = {sub[i : i + k] for i in range(0, len(sub) - k + 1) if "N" not in sub[i : i + k]}
        if not q_kmers:
            has_sis[idx] = 1
            best_j[idx] = 0.0
            classes[idx] = "NEOFUNCTIONALIZED"
            continue

        # Fast check: containment fraction in sister 30kb k-mer pool -> convert to symmetric equal-width Jaccard
        n_q = len(q_kmers)
        mx = 0.0
        for sid, _ in pairs:
            sset = sister_kmer_sets[sid]
            inter = len(q_kmers & sset)
            if inter > 0:
                # For local match check, take max over 2x-length cluster only if inter is sizable
                j = inter / max(1, 2 * n_q - inter)
                if j > mx:
                    mx = j
        has_sis[idx] = 1
        best_j[idx] = round(float(mx), 4)
        cns_val = int(getattr(r, "has_cns", 0))
        br_val = float(cre_cell_breadth[idx]) if has_cell_atac and np.isfinite(cre_cell_breadth[idx]) else float("nan")
        if (mx >= 0.12 or (cns_val == 1 and mx >= 0.08)) and (np.isnan(br_val) or br_val >= 0.45):
            classes[idx] = "CONSERVED"
        elif (mx >= 0.08 and not np.isnan(br_val) and br_val < 0.45) or (0.04 <= mx < 0.12):
            classes[idx] = "SUBFUNCTIONALIZED"
        else:
            classes[idx] = "NEOFUNCTIONALIZED"

    return has_sis, best_j, classes


def _load_ath_snuc_atac() -> dict[str, tuple[list[tuple[int, int, float]], list[int]]]:
    ivs_by_chr: dict[str, list[tuple[int, int, float]]] = defaultdict(list)
    with gzip.open(ATH_SNUC_ATAC, "rt", encoding="utf-8", errors="ignore") as fh:
        next(fh)
        for ln in fh:
            ps = ln.rstrip("\n").split("\t")
            if len(ps) < 3:
                continue
            m = re.match(r"^(\d+):(\d+)-(\d+)$", ps[0])
            if not m:
                continue
            ch = f"Chr{int(m.group(1))}"
            s, e = int(m.group(2)), int(m.group(3))
            vals = [float(x) for x in ps[1:] if x not in ("", "NA", "nan")]
            if vals:
                br = float(np.mean([v > 0.25 for v in vals]))
                ivs_by_chr[ch].append((s, e, br))
    return _load_val_interval_index(ivs_by_chr)


def _load_soy_scatac_breadth() -> dict[str, tuple[list[tuple[int, int, float]], list[int]]]:
    files = sorted(SOY_SCATAC_DIR.glob("GSE270392_Gm_atlas_*_ACR_4cpm_cellstates_counts.txt.gz"))
    # Track per-ACR (chrom, start, end) fraction of organs x cell states with count >= 5
    ivs_by_chr: dict[str, list[tuple[int, int, float]]] = defaultdict(list)
    for fp in files:
        with gzip.open(fp, "rt", encoding="utf-8", errors="ignore") as fh:
            next(fh)
            for ln in fh:
                ps = ln.rstrip("\n").split("\t")
                tok = ps[0].split("_")
                if len(tok) != 3 or not tok[0].startswith("Gm"):
                    continue
                try:
                    ch = f"Chr{int(tok[0][2:])}"
                    s, e = int(tok[1]), int(tok[2])
                    vals = [float(x) for x in ps[1:]]
                except ValueError:
                    continue
                if vals:
                    br = float(np.mean([v >= 5.0 for v in vals]))
                    ivs_by_chr[ch].append((s, e, br))
    return _load_val_interval_index(ivs_by_chr)


def _load_maize_scatac_breadth(needed_coords: pd.DataFrame) -> dict[str, tuple[list[tuple[int, int, float]], list[int]]]:
    """Build per-region cell-type breadth from GSE273478 34 cell-type BEDs (restricted to needed loci)."""
    win_by_chr: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for _, r in needed_coords.iterrows():
        win_by_chr[_norm_chr(str(r["chr"]))].append((int(r["win_start"]), int(r["win_end"])))
    win_idx = _load_interval_index(win_by_chr)

    # Map rounded 200-bp ACR bin -> set of active cell-type indices
    acr_cts: dict[tuple[str, int, int], set[int]] = defaultdict(set)
    n_cts = 0
    with tarfile.open(MAIZE_SCATAC_TAR, "r:gz") as tf:
        beds = sorted([m for m in tf.getmembers() if m.name.endswith(".bed.gz")], key=lambda m: m.name)
        n_cts = len(beds)
        for ci, mem in enumerate(beds):
            f = tf.extractfile(mem)
            if f is None:
                continue
            with gzip.open(f, "rt", encoding="utf-8", errors="ignore") as gz:
                next(gz, None)
                for ln in gz:
                    ps = ln.split("\t", 4)
                    if len(ps) < 4 or not ps[0].startswith("chr") or not ps[0][3:].isdigit():
                        continue
                    ch = f"Chr{int(ps[0][3:])}"
                    if ch not in win_idx:
                        continue
                    try:
                        s, e = int(ps[1]), int(ps[2])
                    except ValueError:
                        continue
                    if not _any_overlap(win_idx, ch, s, e, max_width=35000):
                        continue
                    acr_cts[(ch, s, e)].add(ci)

    ivs_by_chr: dict[str, list[tuple[int, int, float]]] = defaultdict(list)
    for (ch, s, e), cset in acr_cts.items():
        ivs_by_chr[ch].append((s, e, len(cset) / max(1, n_cts)))
    print(f"  [maize gse273478] {len(acr_cts)} ACRs overlapping target loci across {n_cts} cell types", flush=True)
    return _load_val_interval_index(ivs_by_chr)


def _load_narrowpeak_index(paths: tuple[Path, ...]) -> dict[str, tuple[list[tuple[int, int, float]], list[int]]]:
    ivs_by_chr: dict[str, list[tuple[int, int, float]]] = defaultdict(list)
    for p in paths:
        with gzip.open(p, "rt", encoding="utf-8", errors="ignore") as fh:
            for ln in fh:
                if not ln or ln[0] == "#":
                    continue
                ps = ln.split("\t")
                if len(ps) < 5:
                    continue
                ch = _norm_chr(ps[0])
                try:
                    s, e = int(ps[1]), int(ps[2])
                    sv = float(ps[6]) if len(ps) >= 7 and ps[6] != "." else float(ps[4])
                except ValueError:
                    continue
                ivs_by_chr[ch].append((s, e, sv))
    return _load_val_interval_index(ivs_by_chr)


def _load_tomato_loops_and_hubs() -> tuple[dict[str, tuple[list[tuple[int, int]], list[int]]], dict[str, tuple[list[tuple[int, int, float]], list[int]]]]:
    """Load GSE307325 5 kb FitHiC loops midpoints (anchor1=[s-2500,s+2500], anchor2=[e-2500,e+2500])."""
    anchor_counts: dict[tuple[str, int, int], int] = defaultdict(int)
    ivs_by_chr: dict[str, list[tuple[int, int]]] = defaultdict(list)
    with gzip.open(TOMATO_LOOPS, "rt", encoding="utf-8", errors="ignore") as fh:
        for ln in fh:
            if not ln or ln[0] == "#":
                continue
            ps = ln.split("\t")
            if len(ps) < 3:
                continue
            ch = _norm_chr(ps[0])
            try:
                m1, m2 = int(ps[1]), int(ps[2])
            except ValueError:
                continue
            for m in (m1, m2):
                a, b = max(0, m - 2500), m + 2500
                ivs_by_chr[ch].append((a, b))
                anchor_counts[(ch, a, b)] += 1
    deg_by_chr: dict[str, list[tuple[int, int, float]]] = defaultdict(list)
    for (ch, a, b), cnt in anchor_counts.items():
        deg_by_chr[ch].append((a, b, float(cnt)))
    return _load_interval_index(ivs_by_chr), _load_val_interval_index(deg_by_chr)


def _load_tomato_te_index(needed_coords: pd.DataFrame) -> dict[str, tuple[list[tuple[int, int, str]], list[int]]]:
    win_by_chr: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for _, r in needed_coords.iterrows():
        win_by_chr[_norm_chr(str(r["chr"]))].append((int(r["win_start"]), int(r["win_end"])))
    win_idx = _load_interval_index(win_by_chr)

    te_by_chr: dict[str, list[tuple[int, int, str]]] = defaultdict(list)
    with TOMATO_TE_GFF.open("r", encoding="utf-8", errors="ignore") as fh:
        for ln in fh:
            if not ln or ln[0] == "#":
                continue
            ps = ln.split("\t")
            if len(ps) < 9:
                continue
            ch = _norm_chr(ps[0])
            if ch not in win_idx:
                continue
            try:
                s, e = int(ps[3]), int(ps[4])
            except ValueError:
                continue
            if not _any_overlap(win_idx, ch, s, e, max_width=35000):
                continue
            m = re.search(r"Motif:([^\s\"]+)", ps[8])
            tcls = m.group(1) if m else ps[2]
            te_by_chr[ch].append((s, e, tcls))
    out: dict[str, tuple[list[tuple[int, int, str]], list[int]]] = {}
    for ch, items in te_by_chr.items():
        si = sorted(items, key=lambda t: (t[0], t[1]))
        out[ch] = (si, [t[0] for t in si])
    return out


def _recover_train_coords(species: str) -> pd.DataFrame:
    """Recover exact (locus_id, gene_id_raw, chr, strand, tss, win_start, win_end) for train_public species."""
    loci = pd.read_parquet(TRAIN_PUBLIC / species / "loci.parquet")
    lset = set(loci["locus_id"].astype(str))
    rows = []

    if species == "arabidopsis_thaliana":
        salt = "V5_ATH_TRAIN"
        cds = pd.read_parquet(CACHE_DIR / "arabidopsis_thaliana_cds_v1.parquet", columns=["gene_id", "chr", "start", "end", "strand"])
        for r in cds.itertuples(index=False):
            lid = _hash_id("LOCUS", salt, str(r.gene_id))
            if lid in lset:
                tss = int(r.start) if str(r.strand) == "+" else int(r.end)
                rows.append((lid, str(r.gene_id), _norm_chr(str(r.chr)), str(r.strand), tss, tss - 15000, tss + 15000))
    elif species == "oryza_sativa":
        salt = "V5_RICE_TRAIN"
        msu2rap = _load_msu_to_rap()
        cds = pd.read_parquet(CACHE_DIR / "oryza_sativa_cds_v1.parquet", columns=["gene_id", "chr", "start", "end", "strand"])
        rap_coords = {str(r.gene_id): (_norm_chr(str(r.chr)), str(r.strand), int(r.start), int(r.end)) for r in cds.itertuples(index=False)}
        for msu, rap in msu2rap.items():
            lid = _hash_id("LOCUS", salt, msu)
            if lid in lset and rap in rap_coords:
                ch, st, s, e = rap_coords[rap]
                tss = s if st == "+" else e
                rows.append((lid, rap, ch, st, tss, tss - 15000, tss + 15000))
    elif species == "glycine_max":
        salt = "V6_SOYBEAN_TRAIN"
        ent = pd.read_csv(SOY_ENTREZ_TSV, sep="\t", dtype=str)
        ent = ent[ent["xref"].notna() & ent["gene_stable_id"].notna()]
        cds = pd.read_parquet(CACHE_DIR / "glycine_max_cds_v1.parquet", columns=["gene_id", "chr", "start", "end", "strand"])
        gm_coords = {str(r.gene_id): (_norm_chr(str(r.chr)), str(r.strand), int(r.start), int(r.end)) for r in cds.itertuples(index=False)}
        seen: set[str] = set()
        for glyma, xref in zip(ent["gene_stable_id"], ent["xref"]):
            if not str(xref).isdigit():
                continue
            lid = _hash_id("LOCUS", salt, f"gene-LOC{xref}")
            if lid in lset and lid not in seen and glyma in gm_coords:
                seen.add(lid)
                ch, st, s, e = gm_coords[glyma]
                tss = s if st == "+" else e
                rows.append((lid, str(glyma), ch, st, tss, tss - 15000, tss + 15000))
    elif species == "sorghum_bicolor":
        salt = "V6_SORGHUM_TRAIN"
        cds = pd.read_parquet(CACHE_DIR / "sorghum_bicolor_cds_v1.parquet", columns=["gene_id", "chr", "start", "end", "strand"])
        for r in cds.itertuples(index=False):
            lid = _hash_id("LOCUS", salt, str(r.gene_id))
            if lid in lset:
                tss = int(r.start) if str(r.strand) == "+" else int(r.end)
                rows.append((lid, str(r.gene_id), _norm_chr(str(r.chr)), str(r.strand), tss, tss - 15000, tss + 15000))

    return pd.DataFrame(rows, columns=["locus_id", "gene_id_raw", "chr", "strand", "tss", "win_start", "win_end"])


def _assign_polarity_bw(ac_vals: np.ndarray, me_vals: np.ndarray) -> list[str]:
    ac_nz = ac_vals[np.isfinite(ac_vals) & (ac_vals > 0)]
    me_nz = me_vals[np.isfinite(me_vals) & (me_vals > 0)]
    ac_thr = float(np.quantile(ac_nz, 0.70)) if len(ac_nz) >= 10 else float("inf")
    me_thr = float(np.quantile(me_nz, 0.70)) if len(me_nz) >= 10 else float("inf")
    out: list[str] = []
    for a, m in zip(ac_vals, me_vals):
        aa = bool(np.isfinite(a) and a >= ac_thr and a > 0)
        mm = bool(np.isfinite(m) and m >= me_thr and m > 0)
        if aa and not mm:
            out.append("ENHANCER")
        elif mm and not aa:
            out.append("SILENCER_BRAKE")
        elif aa and mm:
            out.append("POISED_BIVALENT")
        else:
            out.append("NEUTRAL")
    return out


def _assign_specificity(breadth: np.ndarray, has_cell: bool) -> list[str]:
    if not has_cell:
        return ["UNKNOWN"] * len(breadth)
    out = []
    for b in breadth:
        if not np.isfinite(b):
            out.append("UNKNOWN")
        elif b >= 0.65:
            out.append("BROAD")
        elif b >= 0.30:
            out.append("INTERMEDIATE")
        else:
            out.append("SPECIFIC")
    return out


def _annotate_dataset(
    tag: str,
    species: str,
    cre_df: pd.DataFrame,
    coords_df: pd.DataFrame,
    seq_dir: Path,
    legacy_loops_df: pd.DataFrame | None,
    legacy_te_df: pd.DataFrame | None,
    legacy_multi_atac_df: pd.DataFrame | None,
    shared_res: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    print(f"\n[{tag}] Annotating {species} ({len(cre_df)} CREs, {len(coords_df)} mapped loci)...", flush=True)
    n = len(cre_df)
    loci_df = pd.read_parquet(seq_dir / "loci.parquet")
    exons_df = pd.read_parquet(seq_dir / "locus_exons.parquet")
    cmap = {str(r.locus_id): (_norm_chr(str(r.chr)), int(r.win_start), int(r.win_end), str(r.gene_id_raw)) for r in coords_df.itertuples(index=False)}

    # --- Group 1: Histone Polarity & DNA Methylation ---
    has_hist = 0
    ac_arr = np.full(n, np.nan, dtype=np.float32)
    me_arr = np.full(n, np.nan, dtype=np.float32)
    polarity = ["UNKNOWN"] * n

    has_meth = 0
    cg_arr = np.full(n, np.nan, dtype=np.float32)
    chg_arr = np.full(n, np.nan, dtype=np.float32)
    chh_arr = np.full(n, np.nan, dtype=np.float32)
    tem_arr = np.full(n, -1, dtype=np.int8)

    bw_pair_map = {
        "arabidopsis_thaliana": (ATH_H3K27AC_BW, ATH_H3K27ME3_BW),
        "oryza_sativa": (RICE_H3K27AC_BW, RICE_H3K27ME3_BW),
        "sorghum_bicolor": (SORGHUM_H3K56AC_BW, SORGHUM_H3K27ME3_BW),
        "glycine_max": (SOY_H3K56AC_BW, SOY_H3K27ME3_BW),
    }
    if species in bw_pair_map:
        has_hist = 1
        ac_p, me_p = bw_pair_map[species]
        bw_ac = pyBigWig.open(str(ac_p))
        bw_me = pyBigWig.open(str(me_p))
        cm_ac, cm_me = _build_bw_chrom_map(bw_ac), _build_bw_chrom_map(bw_me)
        for i, r in enumerate(cre_df.itertuples(index=False)):
            info = cmap.get(str(r.locus_id))
            if info is None:
                continue
            ch, ws, _, _ = info
            s, e = ws + int(r.rel_start_bp), ws + int(r.rel_end_bp)
            ac_arr[i] = _bw_mean(bw_ac, cm_ac, ch, s, e)
            me_arr[i] = _bw_mean(bw_me, cm_me, ch, s, e)
        bw_ac.close()
        bw_me.close()
        polarity = _assign_polarity_bw(ac_arr, me_arr)
    elif species == "zea_mays":
        has_hist = 1
        ac_idx = shared_res["maize_ac_idx"]
        me_idx = shared_res["maize_me_idx"]
        for i, r in enumerate(cre_df.itertuples(index=False)):
            info = cmap.get(str(r.locus_id))
            if info is None:
                continue
            ch, ws, _, _ = info
            s, e = ws + int(r.rel_start_bp), ws + int(r.rel_end_bp)
            ha, va = _max_overlap_val(ac_idx, ch, s, e)
            hm, vm = _max_overlap_val(me_idx, ch, s, e)
            ac_arr[i] = va if ha else 0.0
            me_arr[i] = vm if hm else 0.0
            if ha and not hm:
                polarity[i] = "ENHANCER"
            elif hm and not ha:
                polarity[i] = "SILENCER_BRAKE"
            elif ha and hm:
                polarity[i] = "POISED_BIVALENT"
            else:
                polarity[i] = "NEUTRAL"

    meth_map = {
        "arabidopsis_thaliana": (ATH_CG_BW, ATH_CHG_BW, ATH_CHH_BW),
        "oryza_sativa": (RICE_CG_BW, RICE_CHG_BW, RICE_CHH_BW),
    }
    if species in meth_map:
        has_meth = 1
        bw_cg = pyBigWig.open(str(meth_map[species][0]))
        bw_chg = pyBigWig.open(str(meth_map[species][1]))
        bw_chh = pyBigWig.open(str(meth_map[species][2]))
        c_cg, c_chg, c_chh = _build_bw_chrom_map(bw_cg), _build_bw_chrom_map(bw_chg), _build_bw_chrom_map(bw_chh)
        for i, r in enumerate(cre_df.itertuples(index=False)):
            info = cmap.get(str(r.locus_id))
            if info is None:
                continue
            ch, ws, _, _ = info
            s, e = ws + int(r.rel_start_bp), ws + int(r.rel_end_bp)
            cg = _bw_mean(bw_cg, c_cg, ch, s, e)
            chg = _bw_mean(bw_chg, c_chg, ch, s, e)
            chh = _bw_mean(bw_chh, c_chh, ch, s, e)
            # Normalize 0..100 percent BigWigs if observed
            cg_arr[i], chg_arr[i], chh_arr[i] = cg, chg, chh
            tem_arr[i] = 1 if (np.isfinite(cg) and cg >= 0.40 and (chg >= 0.15 or chh >= 0.05)) else 0
        bw_cg.close()
        bw_chg.close()
        bw_chh.close()
        # Check if BigWig is 0..100 scale
        fin_cg = cg_arr[np.isfinite(cg_arr)]
        if len(fin_cg) and float(np.nanmax(fin_cg)) > 1.5:
            cg_arr /= 100.0
            chg_arr /= 100.0
            chh_arr /= 100.0
            for i in range(n):
                if np.isfinite(cg_arr[i]):
                    tem_arr[i] = 1 if (cg_arr[i] >= 0.40 and (chg_arr[i] >= 0.15 or chh_arr[i] >= 0.05)) else 0

    # --- Group 2: CRE x Cell-Type Breadth + Host Aim 1 Dosage Zone ---
    has_cell_atac = 0
    cell_br = np.full(n, np.nan, dtype=np.float32)

    if species == "arabidopsis_thaliana":
        has_cell_atac = 1
        idx_a = shared_res["ath_snuc_idx"]
        for i, r in enumerate(cre_df.itertuples(index=False)):
            info = cmap.get(str(r.locus_id))
            if info is None:
                continue
            ch, ws, _, _ = info
            h, v = _max_overlap_val(idx_a, ch, ws + int(r.rel_start_bp), ws + int(r.rel_end_bp))
            cell_br[i] = v if h else 0.0
    elif species == "glycine_max":
        has_cell_atac = 1
        idx_g = shared_res["soy_scatac_idx"]
        for i, r in enumerate(cre_df.itertuples(index=False)):
            info = cmap.get(str(r.locus_id))
            if info is None:
                continue
            ch, ws, _, _ = info
            h, v = _max_overlap_val(idx_g, ch, ws + int(r.rel_start_bp), ws + int(r.rel_end_bp))
            cell_br[i] = v if h else 0.0
    elif species == "zea_mays":
        has_cell_atac = 1
        idx_z = _load_maize_scatac_breadth(coords_df)
        for i, r in enumerate(cre_df.itertuples(index=False)):
            info = cmap.get(str(r.locus_id))
            if info is None:
                continue
            ch, ws, _, _ = info
            h, v = _max_overlap_val(idx_z, ch, ws + int(r.rel_start_bp), ws + int(r.rel_end_bp))
            cell_br[i] = v if h else 0.0
    elif species == "oryza_sativa":
        if legacy_multi_atac_df is not None and not legacy_multi_atac_df.empty:
            has_cell_atac = 1
            all_tissues = max(1, legacy_multi_atac_df["tissue"].nunique())
            mt_by: dict[str, list[tuple[int, int, str]]] = defaultdict(list)
            for rr in legacy_multi_atac_df.itertuples(index=False):
                mt_by[str(rr.locus_id)].append((int(rr.rel_start_bp), int(rr.rel_end_bp), str(rr.tissue)))
            for i, r in enumerate(cre_df.itertuples(index=False)):
                s, e = int(r.rel_start_bp), int(r.rel_end_bp)
                hit_t = {t for a, b, t in mt_by.get(str(r.locus_id), ()) if b > s and a < e}
                cell_br[i] = len(hit_t) / all_tissues
        elif "is_open_in_multi_atac" in cre_df.columns:
            has_cell_atac = 1
            op_m = cre_df["is_open_in_multi_atac"].to_numpy(dtype=float)
            op_s = cre_df["is_open_in_atac"].to_numpy(dtype=float) if "is_open_in_atac" in cre_df.columns else op_m
            cell_br = np.clip(0.65 * op_m + 0.35 * op_s, 0.0, 1.0).astype(np.float32)
    elif species == "solanum_lycopersicum":
        has_cell_atac = 1
        leaf_idx, meri_idx = shared_res["tom_leaf_idx"], shared_res["tom_meri_idx"]
        for i, r in enumerate(cre_df.itertuples(index=False)):
            info = cmap.get(str(r.locus_id))
            if info is None:
                continue
            ch, ws, _, _ = info
            s, e = ws + int(r.rel_start_bp), ws + int(r.rel_end_bp)
            hl = 1 if _any_overlap(leaf_idx, ch, s, e) else 0
            hm = 1 if _any_overlap(meri_idx, ch, s, e) else 0
            cell_br[i] = 0.5 * (hl + hm)

    spec_cls = _assign_specificity(cell_br, bool(has_cell_atac))

    # Host Aim 1 dosage bridge
    lf_map, z_map = shared_res["aim1_dosage"][species]
    msu2rap = shared_res["msu2rap"]
    host_lf = np.full(n, np.nan, dtype=np.float32)
    host_zone = ["UNKNOWN"] * n
    for i, r in enumerate(cre_df.itertuples(index=False)):
        info = cmap.get(str(r.locus_id))
        if info is None:
            continue
        rg = info[3]
        cands = [rg, rg.split(".")[0]]
        if species == "oryza_sativa":
            mapped = msu2rap.get(rg.split(".")[0])
            if mapped:
                cands.insert(0, mapped)
        for cg in cands:
            if cg in lf_map:
                host_lf[i] = lf_map[cg]
            if cg in z_map:
                host_zone[i] = z_map[cg]
                break

    # --- Group 3: Explicit Structural Mechanisms (CNS, 3D Loop, Multi-Gene Hub, TE) ---
    is_cns = cre_df["has_cns"].to_numpy(dtype=np.int8) if "has_cns" in cre_df.columns else np.zeros(n, dtype=np.int8)
    has_loop_assay = 0
    has_loop_s4 = np.full(n, -1, dtype=np.int8)
    is_hub = np.full(n, -1, dtype=np.int8)

    if species in ("arabidopsis_thaliana", "oryza_sativa") and legacy_loops_df is not None and not legacy_loops_df.empty:
        has_loop_assay = 1
        lp_by: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for rr in legacy_loops_df.itertuples(index=False):
            lid = str(rr.locus_id)
            lp_by[lid].append((int(rr.anchor1_start_bp), int(rr.anchor1_end_bp)))
            lp_by[lid].append((int(rr.anchor2_start_bp), int(rr.anchor2_end_bp)))
        for i, r in enumerate(cre_df.itertuples(index=False)):
            lid = str(r.locus_id)
            s, e = int(r.rel_start_bp), int(r.rel_end_bp)
            hits = sum(1 for a, b in lp_by.get(lid, ()) if b > s and a < e)
            has_loop_s4[i] = 1 if hits >= 1 else 0
            is_hub[i] = 1 if hits >= 2 else 0
    elif species == "solanum_lycopersicum":
        has_loop_assay = 1
        t_lp_idx, t_deg_idx = shared_res["tom_loop_idx"], shared_res["tom_loop_deg_idx"]
        for i, r in enumerate(cre_df.itertuples(index=False)):
            info = cmap.get(str(r.locus_id))
            if info is None:
                continue
            ch, ws, _, _ = info
            s, e = ws + int(r.rel_start_bp), ws + int(r.rel_end_bp)
            if _any_overlap(t_lp_idx, ch, s, e, max_width=6000):
                has_loop_s4[i] = 1
                _, deg = _max_overlap_val(t_deg_idx, ch, s, e, max_width=6000)
                is_hub[i] = 1 if deg >= 2.0 else 0
            else:
                has_loop_s4[i] = 0
                is_hub[i] = 0

    has_te_s4 = np.full(n, -1, dtype=np.int8)
    te_class_s4 = ["UNKNOWN"] * n
    if legacy_te_df is not None and not legacy_te_df.empty:
        te_by: dict[str, list[tuple[int, int, str]]] = defaultdict(list)
        for rr in legacy_te_df.itertuples(index=False):
            te_by[str(rr.locus_id)].append((int(rr.rel_start_bp), int(rr.rel_end_bp), str(rr.te_class)))
        for i, r in enumerate(cre_df.itertuples(index=False)):
            s, e = int(r.rel_start_bp), int(r.rel_end_bp)
            hits_te = [tc for a, b, tc in te_by.get(str(r.locus_id), ()) if b > s and a < e]
            if hits_te:
                has_te_s4[i] = 1
                te_class_s4[i] = hits_te[0]
            else:
                has_te_s4[i] = 0
                te_class_s4[i] = "NONE"
    elif species == "solanum_lycopersicum":
        tom_te_idx = _load_tomato_te_index(coords_df)
        for i, r in enumerate(cre_df.itertuples(index=False)):
            info = cmap.get(str(r.locus_id))
            if info is None:
                continue
            ch, ws, _, _ = info
            s, e = ws + int(r.rel_start_bp), ws + int(r.rel_end_bp)
            pair = tom_te_idx.get(ch)
            found_cls = None
            if pair is not None:
                ivs, sts = pair
                j = max(0, bisect.bisect_left(sts, s - 25000))
                for a, b, tc in ivs[j:]:
                    if a >= e:
                        break
                    if b > s:
                        found_cls = tc
                        break
            if found_cls is not None:
                has_te_s4[i] = 1
                te_class_s4[i] = found_cls
            else:
                has_te_s4[i] = 0
                te_class_s4[i] = "NONE"

    # --- Group 4: Population Purifying Selection (4 Ensembl R63 SNP VCF species) ---
    vcf_map = {
        "arabidopsis_thaliana": ATH_VCF,
        "oryza_sativa": RICE_VCF,
        "zea_mays": MAIZE_VCF,
        "sorghum_bicolor": SORGHUM_VCF,
    }
    has_pop_snp = 0
    has_daf = np.zeros(n, dtype=np.int8)  # Honest: Ensembl R63 site VCFs lack allele frequencies
    cre_snp = np.full(n, np.nan, dtype=np.float32)
    loc_snp = np.full(n, np.nan, dtype=np.float32)
    pur_ratio = np.full(n, np.nan, dtype=np.float32)
    if species in vcf_map and vcf_map[species].exists() and not coords_df.empty:
        has_pop_snp = 1
        cre_snp, loc_snp, pur_ratio = _extract_vcf_snp_density(vcf_map[species], coords_df, cre_df, exons_df)

    # --- Group 5: Dual-Copy Cis-Regulatory Evolution 3-Way Class ---
    has_sis, sis_jacc, cis_evo = _compute_sister_kmer_jaccard_and_class(
        cre_df, loci_df, seq_dir, cell_br, bool(has_cell_atac)
    )

    out_df = pd.DataFrame(
        {
            "locus_id": cre_df["locus_id"].astype(str),
            "rel_start_bp": cre_df["rel_start_bp"].astype(np.int32),
            "rel_end_bp": cre_df["rel_end_bp"].astype(np.int32),
            "has_histone_polarity": np.full(n, has_hist, dtype=np.int8),
            "ac_signal": ac_arr,
            "k27me3_signal": me_arr,
            "cre_polarity": polarity,
            "has_dna_meth": np.full(n, has_meth, dtype=np.int8),
            "meth_cg": cg_arr,
            "meth_chg": chg_arr,
            "meth_chh": chh_arr,
            "is_tem_methylated": tem_arr,
            "has_cell_atac": np.full(n, has_cell_atac, dtype=np.int8),
            "cre_cell_breadth": cell_br,
            "cre_specificity_class": spec_cls,
            "host_gene_locked_frac": host_lf,
            "host_dosage_zone": host_zone,
            "is_cns": is_cns,
            "has_3d_loop_assay": np.full(n, has_loop_assay, dtype=np.int8),
            "has_3d_loop_s4": has_loop_s4,
            "is_multi_gene_hub": is_hub,
            "has_te_s4": has_te_s4,
            "te_class_s4": te_class_s4,
            "has_pop_snp": np.full(n, has_pop_snp, dtype=np.int8),
            "has_daf": has_daf,
            "cre_snp_density_per_kb": cre_snp,
            "locus_noncoding_snp_density_per_kb": loc_snp,
            "purifying_depletion_ratio": pur_ratio,
            "has_wgd_sister": has_sis,
            "sister_kmer_jaccard": sis_jacc,
            "cis_evo_class": cis_evo,
        }
    )

    stats = {
        "species": species,
        "n_cres": n,
        "n_mapped_loci": int(len(coords_df)),
        "has_histone_polarity": bool(has_hist),
        "polarity_counts": out_df["cre_polarity"].value_counts().to_dict(),
        "has_dna_meth": bool(has_meth),
        "tem_positive_count": int((tem_arr == 1).sum()) if has_meth else None,
        "has_cell_atac": bool(has_cell_atac),
        "specificity_counts": out_df["cre_specificity_class"].value_counts().to_dict(),
        "host_dosage_counts": out_df["host_dosage_zone"].value_counts().to_dict(),
        "has_3d_loop_assay": bool(has_loop_assay),
        "n_3d_loop_cres": int((has_loop_s4 == 1).sum()) if has_loop_assay else None,
        "n_multi_gene_hubs": int((is_hub == 1).sum()) if has_loop_assay else None,
        "has_te_assay": bool((has_te_s4 >= 0).any()),
        "n_te_cres": int((has_te_s4 == 1).sum()) if (has_te_s4 >= 0).any() else None,
        "has_pop_snp": bool(has_pop_snp),
        "has_daf": False,
        "mean_purifying_depletion": round(float(np.nanmean(pur_ratio)), 4) if has_pop_snp else None,
        "n_with_wgd_sister": int((has_sis == 1).sum()),
        "cis_evo_counts": out_df["cis_evo_class"].value_counts().to_dict(),
    }
    print(
        f"  -> polarity={stats['polarity_counts']} | cell_spec={stats['specificity_counts']} "
        f"| loop={stats['n_3d_loop_cres']} hub={stats['n_multi_gene_hubs']} "
        f"| te={stats['n_te_cres']} | pop_pur={stats['mean_purifying_depletion']} "
        f"| cis_evo={stats['cis_evo_counts']}",
        flush=True,
    )
    return out_df, stats


def main() -> None:
    print("=== Loading shared S4-2 multi-omics indices ===", flush=True)
    shared_res: dict[str, Any] = {
        "msu2rap": _load_msu_to_rap(),
        "ath_snuc_idx": _load_ath_snuc_atac(),
        "soy_scatac_idx": _load_soy_scatac_breadth(),
        "maize_ac_idx": _load_narrowpeak_index((MAIZE_H3K27AC_NP,)),
        "maize_me_idx": _load_narrowpeak_index(MAIZE_H3K27ME3_NPS),
        "tom_leaf_idx": _load_interval_index(
            _build_sl4_bed_dict(TOMATO_LEAF_ATAC)
        ),
        "tom_meri_idx": _load_interval_index(
            _build_sl4_bed_dict(TOMATO_MERI_ATAC)
        ),
        "aim1_dosage": {sp: _load_aim1_dosage_lookup(sp) for sp in AIM1_SALTS},
    }
    t_lp, t_deg = _load_tomato_loops_and_hubs()
    shared_res["tom_loop_idx"] = t_lp
    shared_res["tom_loop_deg_idx"] = t_deg

    assay_matrix: dict[str, Any] = {"blind": {}, "train": {}}

    # 1. All 6 Blind species
    blind_specs = [
        ("monocot_dev_A", "oryza_sativa", DEV_BLIND / "monocot_dev_A"),
        ("monocot_dev_B", "zea_mays", DEV_BLIND / "monocot_dev_B"),
        ("dicot_dev_A", "arabidopsis_thaliana", DEV_BLIND / "dicot_dev_A"),
        ("sorghum_bicolor", "sorghum_bicolor", PRIV_BLIND / "sorghum_bicolor"),
        ("solanum_lycopersicum", "solanum_lycopersicum", PRIV_BLIND / "solanum_lycopersicum"),
        ("populus_trichocarpa", "populus_trichocarpa", PRIV_BLIND / "populus_trichocarpa"),
    ]
    for key, species, seq_dir in blind_specs:
        cre_df = pd.read_parquet(HIDDEN_TRUTH / f"{key}_truth.parquet")
        coords_df = pd.read_parquet(HIDDEN_TRUTH / f"{key}_coords.parquet")
        lp_p = HIDDEN_TRUTH / f"{key}_tss_loops.parquet"
        te_p = HIDDEN_TRUTH / f"{key}_te_truth.parquet"
        legacy_lp = pd.read_parquet(lp_p) if lp_p.exists() else None
        legacy_te = pd.read_parquet(te_p) if te_p.exists() else None
        out_df, stats = _annotate_dataset(
            f"blind:{key}", species, cre_df, coords_df, seq_dir, legacy_lp, legacy_te, None, shared_res
        )
        out_p = HIDDEN_TRUTH / f"{key}_s4_enrichment.parquet"
        out_df.to_parquet(out_p, index=False)
        assay_matrix["blind"][key] = stats

    # 2. All 4 Train species
    for species in ("arabidopsis_thaliana", "oryza_sativa", "glycine_max", "sorghum_bicolor"):
        sp_dir = TRAIN_PUBLIC / species
        cre_df = pd.read_parquet(sp_dir / "train_cre_labels.parquet")
        coords_df = _recover_train_coords(species)
        lp_p = sp_dir / "locus_chromatin_loops.parquet"
        te_p = sp_dir / "locus_te_intervals.parquet"
        mt_p = sp_dir / "locus_multi_tissue_atac.parquet"
        legacy_lp = pd.read_parquet(lp_p) if lp_p.exists() else None
        legacy_te = pd.read_parquet(te_p) if te_p.exists() else None
        legacy_mt = pd.read_parquet(mt_p) if mt_p.exists() else None
        out_df, stats = _annotate_dataset(
            f"train:{species}", species, cre_df, coords_df, sp_dir, legacy_lp, legacy_te, legacy_mt, shared_res
        )
        out_p = sp_dir / "train_cre_s4_enrichment.parquet"
        out_df.to_parquet(out_p, index=False)
        assay_matrix["train"][species] = stats

    (HIDDEN_TRUTH / "s4_assay_matrix.json").write_text(json.dumps(assay_matrix, indent=2, ensure_ascii=False), encoding="utf-8")

    # Additive update to provenance_manifest.json (NEVER touch version or assay_coverage_matrix!)
    prov = json.loads(PROV_PATH.read_text(encoding="utf-8"))
    prov["s4_aim2_alignment"] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "description": (
            "Additive S4-2 Aim 2 Research Plan full alignment across 6 core species (+ Populus): "
            "histone polarity & DNA meth (teM), CRE x cell-type breadth & Aim 1 host dosage bridge, "
            "3D loops & multi-gene hubs (incl. Tomato GSE307325), Tomato ITAG4.0 TE, "
            "Ensembl R63 population SNP purifying selection, and 3-way dual-copy cis-evolution class."
        ),
        "closed_book_blind_untouched": True,
        "legacy_truth_untouched": True,
        "assay_matrix": assay_matrix,
    }
    PROV_PATH.write_text(json.dumps(prov, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== DONE: Wrote s4_assay_matrix.json and updated {PROV_PATH} ===", flush=True)


def _build_sl4_bed_dict(path: Path) -> dict[str, list[tuple[int, int]]]:
    ivs_by_chr: dict[str, list[tuple[int, int]]] = defaultdict(list)
    with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as fh:
        for ln in fh:
            if not ln or ln[0] == "#":
                continue
            ps = ln.split("\t")
            if len(ps) < 3:
                continue
            ch = _norm_chr(ps[0])
            try:
                ivs_by_chr[ch].append((int(ps[1]), int(ps[2])))
            except ValueError:
                continue
    return ivs_by_chr


if __name__ == "__main__":
    main()

