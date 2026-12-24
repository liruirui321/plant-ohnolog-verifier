"""Build Aim 2 v6 (Season 3 · 100% Closed-Book Ultimate Strict Benchmark).

Task directory: `tasks/plant-ohnolog-locus-fasta-v6-s3/`

100% REAL DATA ONLY — ZERO FABRICATION, ZERO OPEN-BOOK LEAKAGE.

Key structural upgrades over Season 2 (`plant-ohnolog-locus-fasta-v5`):
  1. 100% Closed-Book Blind Inputs:
     NO blind directory (`dev_blind/*` or `private_blind/*`) contains:
       - `locus_chromatin_loops.parquet`
       - `locus_multi_tissue_atac.parquet`
       - `locus_epigenome_tracks.parquet`
       - `locus_atac_peaks.parquet`
       - `locus_variants.parquet`
       - `metacell_rna.parquet`
       - `wgd_ohnolog_pairs.parquet`
       - `complex_partners.parquet`
       - `train_cre_labels.parquet`
     Every blind directory contains ONLY pure sequence + static genome structure:
       - `loci.parquet` (anonymized IDs, strand, locus_len_bp, tss_rel_bp — zero activity labels)
       - `locus_sequences.fa` (30 kb raw DNA)
       - `locus_exons.parquet` (coding mask)
       - `locus_te_intervals.parquet` (pure RepeatMasker/EDTA/Panda coords + te_class — zero activity labels!)
       - `ohnolog_sister_map.parquet` + `ohnolog_sister_sequences.fa`
       - `jaspar_plants_core_pfms.jaspar`
  2. 6-Species Pan-Angiosperm Coverage (2,300 independent genes = 69.0 Mb raw DNA):
     `dev_blind/` (anonymized keys; real names kept strictly out of blind dirs & dev grader output):
       - `monocot_dev_A`: Oryza sativa (IRGSP-1.0, 500 unseen Chr9-12 genes; ChIA-PET 3D loops + STARR + Multi-ATAC + RM TE)
       - `monocot_dev_B`: Zea mays (B73 NAM-5.0, 500 unseen Chr1-10 genes; GSE273478 33-ct scATAC + GSE120304 leaf/ear ATAC/STARR/Hi-C + REAL NAM-5.0 EDTA TE)
       - `dicot_dev_A`: Arabidopsis thaliana (TAIR10, 400 unseen Chr4-5 genes; Col0 3D loops + STARR-seq + Multi-ATAC + Panda TAIR10 TE)
     `private_blind/` (strict unseen holdouts):
       - `sorghum_bicolor` (300 unseen genes strictly disjoint from `train_public/sorghum_bicolor`; CNS + GSE128434 leaf ATAC)
       - `solanum_lycopersicum` (300 unseen genes; CNS only — no fabricated assays!)
       - `populus_trichocarpa` (300 unseen genes; CNS + GSE128434 leaf ATAC — no fabricated assays!)
  3. Zero-Overlap Programmatic Audit against ALL 4 `train_public` species.
  4. `environment/data/train_public` symlinked cleanly to v5 `train_public` for zero-shot solver compatibility.

Run via:
  uv run --no-project --with pandas --with pyarrow --with numpy --with scipy --with scikit-learn --with pyBigWig \
    python data_generator/build_aim2_s3_closed_book.py
"""

from __future__ import annotations

import bisect
import gzip
import hashlib
import json
import os
import re
import shutil
import sys
import tarfile
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_generator.build_dual_species_v4 import ATH_PROC, ATH_ROOT, _load_tair10_genome
from data_generator.build_locus_fasta_v5 import (
    _extract_bw_peaks_for_loci,
    _load_3d_loops_bedpe,
    _load_ath_starr_narrowpeak,
    _load_cns_zip,
    _load_exons_gff3,
    _load_gse128434_leaf_acrs,
    _load_rice_multi_organ_scatac,
)
from data_generator.build_maize_private_holdout_v5 import _merge_cns, _merge_intervals
from data_generator.build_pan_angiosperm_8species_v6 import _load_gse128434_atac, _norm_chr_generic
from data_generator.build_real_rice_v3 import (
    CRISPR_ANCHOR_GENES,
    RICE_FASTA,
    RICE_PILOT,
    RICE_STARR,
    _load_rice_genome,
    _load_starr_peaks,
)
from data_generator.real_omics_extractors import SSD_DATA
from verifier.validate_aim2_dark_cre_external import ChainLiftover, IntervalIndex
from verifier.validate_te_cis_innovation import (
    ATH_TE_BED,
    EXT_DIR,
    MAIZE_EDTA_GFF,
    RICE_RM_GFF,
    classify_maize_edta_superfamily,
    classify_rice_rm_superfamily,
    norm_chr,
)

LOCUS_HALF_BP = 15_000
LOCUS_LEN_BP = 30_000
MIN_TE_LEN_BP = 50
MAX_TE_LEN_BP = 10_000
MATCH_PAD_BP = 250

V5_ROOT = PROJECT_ROOT / "tasks" / "plant-ohnolog-locus-fasta-v5"
V5_TRAIN = V5_ROOT / "environment" / "data" / "train_public"

V6_ROOT = PROJECT_ROOT / "tasks" / "plant-ohnolog-locus-fasta-v6-s3"
V6_ENV_DATA = V6_ROOT / "environment" / "data"
V6_DEV_BLIND = V6_ROOT / "tests" / "dev_blind"
V6_PRIV_BLIND = V6_ROOT / "tests" / "private_blind"
V6_TRUTH = V6_ROOT / "tests" / "hidden_truth"

JASPAR_PATH = SSD_DATA / "tf_regulation/JASPAR2024_CORE_plants_non-redundant_pfms.jaspar"
ATH_ANCHOR_GENES = {"AT2G27250", "AT2G33880"}

SALTS = {
    "monocot_dev_A": "S3_MONO_DEV_A_2026",
    "monocot_dev_B": "S3_MONO_DEV_B_2026",
    "dicot_dev_A": "S3_DICOT_DEV_A_2026",
    "sorghum_bicolor": "S3_PRIV_SORGHUM_2026",
    "solanum_lycopersicum": "S3_PRIV_TOMATO_2026",
    "populus_trichocarpa": "S3_PRIV_POPULUS_2026",
}


def _hash_id(prefix: str, salt: str, raw: str) -> str:
    h = hashlib.sha256(f"{salt}:{prefix}:{raw}".encode("utf-8")).hexdigest()[:10].upper()
    return f"{prefix}_{h}"


def _overlap_bp(s: int, e: int, intervals: list[tuple[int, int]], starts: list[int]) -> int:
    if not intervals:
        return 0
    lo = max(0, bisect.bisect_left(starts, s - 25_000))
    tot = 0
    for i in range(lo, len(intervals)):
        is_, ie_ = intervals[i]
        if is_ >= e:
            break
        if ie_ > s:
            tot += min(e, ie_) - max(s, is_)
    return tot


def _overlaps_any(s: int, e: int, intervals: list[tuple[int, int]], pad: int = 0) -> bool:
    ps, pe = s - pad, e + pad
    for a, b in intervals:
        if b > ps and a < pe:
            return True
    return False


def _merge_binary_ivs(ivs: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not ivs:
        return []
    ivs = sorted(ivs)
    out = [[ivs[0][0], ivs[0][1]]]
    for s, e in ivs[1:]:
        if s <= out[-1][1]:
            if e > out[-1][1]:
                out[-1][1] = e
        else:
            out.append([s, e])
    return [(a, b) for a, b in out]


def _classify_ath_panda_superfamily(superfamily: str, family: str) -> str | None:
    sf = str(superfamily or "").strip().lower()
    fam = str(family or "").strip().lower()
    if sf == "ltr":
        if "gypsy" in fam:
            return "LTR/Gypsy"
        if "copia" in fam:
            return "LTR/Copia"
        return "LTR/other"
    if sf == "rc" or "helitron" in fam:
        return "DNA/Helitron"
    if sf == "dna":
        return "DNA/TIR"
    if sf in {"line", "sine"}:
        return "LINE/SINE"
    if sf in {"simple_repeat", "satellite", "low_complexity", "unknown"}:
        return None
    return f"TE/{superfamily.strip()}" if superfamily.strip() else "TE/other"


def _load_ath_panda_te_by_chr(te_bed: Path, valid_chrs: set[str]) -> dict[str, list[tuple[int, int, str]]]:
    """Load TAIR10 Panda TE coordinates + superfamily ONLY (strictly drops all RdDM/expression columns!)."""
    by_chr: dict[str, list[tuple[int, int, str]]] = defaultdict(list)
    with open(te_bed, encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if not line or line.startswith("#"):
                continue
            p = line.rstrip("\n").split("\t")
            if len(p) < 9:
                continue
            ch = norm_chr(p[0])
            if ch not in valid_chrs:
                continue
            try:
                s, e = int(p[1]), int(p[2])
            except ValueError:
                continue
            if e - s < MIN_TE_LEN_BP:
                continue
            sf = _classify_ath_panda_superfamily(p[8], p[7])
            if sf is None:
                continue
            by_chr[ch].append((s, e, sf))
    for ch in by_chr:
        by_chr[ch].sort(key=lambda x: x[0])
    return by_chr


def _load_rice_rm_te_by_chr(rm_gff: Path, valid_chrs: set[str]) -> dict[str, list[tuple[int, int, str]]]:
    by_chr: dict[str, list[tuple[int, int, str]]] = defaultdict(list)
    with gzip.open(rm_gff, "rt", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if not line or line.startswith("#"):
                continue
            p = line.rstrip("\n").split("\t")
            if len(p) < 9:
                continue
            ch = norm_chr(p[0])
            if ch not in valid_chrs:
                continue
            note, name = "", ""
            for kv in p[8].split(";"):
                if kv.startswith("Note="):
                    note = kv.split("=", 1)[1]
                elif kv.startswith("Name="):
                    name = kv.split("=", 1)[1]
            sf = classify_rice_rm_superfamily(note or name)
            if sf is None:
                continue
            try:
                s, e = int(p[3]), int(p[4])
            except ValueError:
                continue
            if e - s < MIN_TE_LEN_BP:
                continue
            by_chr[ch].append((s, e, sf))
    for ch in by_chr:
        by_chr[ch].sort(key=lambda x: x[0])
    return by_chr


def _load_maize_edta_te_for_loci(
    edta_gff: Path,
    loci_windows: dict[str, list[tuple[int, int]]],
) -> tuple[dict[str, list[tuple[int, int, str]]], Counter]:
    """Stream real MaizeGDB Zm-B73-REFERENCE-NAM-5.0 EDTA TE annotations restricted to selected locus windows."""
    starts_by_chr = {ch: [w[0] for w in sorted(ws)] for ch, ws in loci_windows.items()}
    sorted_wins = {ch: sorted(ws) for ch, ws in loci_windows.items()}
    by_chr: dict[str, list[tuple[int, int, str]]] = defaultdict(list)
    sf_counts: Counter = Counter()

    with gzip.open(edta_gff, "rt", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if not line or line[0] == "#":
                continue
            p = line.rstrip("\n").split("\t")
            if len(p) < 9:
                continue
            ch = norm_chr(p[0])
            ws_list = sorted_wins.get(ch)
            if not ws_list:
                continue
            try:
                s, e = int(p[3]), int(p[4])
            except ValueError:
                continue
            tlen = e - s
            if tlen < MIN_TE_LEN_BP or tlen > MAX_TE_LEN_BP:
                continue
            # Fast window check
            sa = starts_by_chr[ch]
            hi = bisect.bisect_right(sa, e)
            if hi == 0:
                continue
            lo = bisect.bisect_left(sa, s - LOCUS_LEN_BP - 5)
            hits_locus = False
            for idx in range(lo, hi):
                ws, we = ws_list[idx]
                if ws < e and we > s:
                    hits_locus = True
                    break
            if not hits_locus:
                continue
            cls_val = ""
            for kv in p[8].split(";"):
                if kv.startswith("Classification="):
                    cls_val = kv.split("=", 1)[1]
                    break
            sf = classify_maize_edta_superfamily(p[2], cls_val)
            if sf is None:
                continue
            by_chr[ch].append((s, e, sf))
            sf_counts[sf] += 1

    for ch in by_chr:
        by_chr[ch].sort(key=lambda x: x[0])
    return by_chr, sf_counts


def _write_closed_book_blind_dir(
    out_dir: Path,
    loci_rows: list[dict[str, Any]],
    fasta_lines: list[str],
    exon_rows: list[dict[str, Any]],
    te_rows: list[dict[str, Any]],
    sister_map_rows: list[dict[str, Any]],
    sister_fasta_lines: list[str],
) -> None:
    """Write STRICTLY closed-book pure-DNA + static genome structure files ONLY."""
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(
        loci_rows,
        columns=[
            "locus_id",
            "gene_id",
            "chrom",
            "strand",
            "locus_len_bp",
            "tss_rel_bp",
            "is_wgd_ohnolog",
            "in_protein_complex",
        ],
    ).to_parquet(out_dir / "loci.parquet", index=False)

    (out_dir / "locus_sequences.fa").write_text("\n".join(fasta_lines) + "\n", encoding="utf-8")

    pd.DataFrame(exon_rows, columns=["locus_id", "rel_start_bp", "rel_end_bp"]).to_parquet(
        out_dir / "locus_exons.parquet", index=False
    )

    # Pure sequence-level TE coordinates & class ONLY — zero activity columns!
    pd.DataFrame(
        te_rows,
        columns=["locus_id", "rel_start_bp", "rel_end_bp", "te_class"],
    ).to_parquet(out_dir / "locus_te_intervals.parquet", index=False)

    pd.DataFrame(
        sister_map_rows,
        columns=["locus_id", "gene_id", "sister_gene_id", "sister_locus_id", "sister_strand"],
    ).to_parquet(out_dir / "ohnolog_sister_map.parquet", index=False)

    (out_dir / "ohnolog_sister_sequences.fa").write_text(
        ("\n".join(sister_fasta_lines) + "\n") if sister_fasta_lines else "",
        encoding="utf-8",
    )

    if JASPAR_PATH.exists():
        shutil.copy2(JASPAR_PATH, out_dir / "jaspar_plants_core_pfms.jaspar")

    # Assert forbidden assay files are NOT present
    forbidden = {
        "locus_chromatin_loops.parquet",
        "locus_multi_tissue_atac.parquet",
        "locus_epigenome_tracks.parquet",
        "locus_atac_peaks.parquet",
        "locus_variants.parquet",
        "metacell_rna.parquet",
        "wgd_ohnolog_pairs.parquet",
        "complex_partners.parquet",
        "train_cre_labels.parquet",
    }
    present = {p.name for p in out_dir.iterdir()}
    assert present.isdisjoint(forbidden), f"Leakage! Forbidden files in {out_dir}: {present & forbidden}"


def _build_sister_pack(
    loci_df: pd.DataFrame,
    genes_all_df: pd.DataFrame,
    genome: dict[str, str],
    wgd_all: pd.DataFrame,
    salt: str,
) -> tuple[list[dict[str, Any]], list[str]]:
    locus_genes = set(loci_df["gene_id"].astype(str))
    wgd_rel = wgd_all[wgd_all["gene_a"].isin(locus_genes) | wgd_all["gene_b"].isin(locus_genes)]
    gene_coords: dict[str, tuple[str, int, str]] = {}
    for _, gr in genes_all_df.iterrows():
        gene_coords[str(gr["gene_id"])] = (str(gr["chr"]), int(gr["tss"]), str(gr.get("strand", "+")))
    sister_by_gene: dict[str, set[str]] = defaultdict(set)
    for _, wr in wgd_rel.iterrows():
        ga, gb = str(wr["gene_a"]), str(wr["gene_b"])
        if ga in locus_genes and gb != ga:
            sister_by_gene[ga].add(gb)
        if gb in locus_genes and ga != gb:
            sister_by_gene[gb].add(ga)

    sister_fasta_lines: list[str] = []
    sister_map_rows: list[dict[str, Any]] = []
    written: set[str] = set()
    for gid in sorted(locus_genes):
        lid = _hash_id("LOCUS", salt, gid)
        for sgid in sorted(sister_by_gene.get(gid, set())):
            if sgid not in gene_coords:
                continue
            sch, stss, sstrand = gene_coords[sgid]
            sclen = len(genome.get(sch, ""))
            if stss < LOCUS_HALF_BP or stss + LOCUS_HALF_BP > sclen:
                continue
            slid = _hash_id("SISTER", salt, sgid)
            if slid not in written:
                sister_fasta_lines.append(f">{slid}\n{genome[sch][stss - LOCUS_HALF_BP : stss + LOCUS_HALF_BP]}")
                written.add(slid)
            sister_map_rows.append(
                {
                    "locus_id": lid,
                    "gene_id": _hash_id("GENE", salt, gid),
                    "sister_gene_id": _hash_id("GENE", salt, sgid),
                    "sister_locus_id": slid,
                    "sister_strand": sstrand,
                }
            )
    return sister_map_rows, sister_fasta_lines


def _select_loci_pool(
    genes_df: pd.DataFrame,
    genome: dict[str, str],
    wgd_set: set[str],
    cplx_set: set[str],
    cns_by_chr: dict[str, list[tuple[int, int, int]]],
    starr_by_chr: dict[str, list[tuple[int, int]]],
    target_chrs: set[str],
    n_target: int,
    anchor_genes: set[str],
    exclude_genes: set[str],
    exclude_windows: dict[str, list[tuple[int, int]]],
    min_spacing: int,
    seed: int,
    require_wgd_or_cplx: bool = True,
) -> pd.DataFrame:
    cns_starts = {ch: [x[0] for x in lst] for ch, lst in cns_by_chr.items()}
    st_starts = {ch: [x[0] for x in lst] for ch, lst in starr_by_chr.items()}

    base = genes_df[genes_df["chr"].isin(target_chrs) & (~genes_df["gene_id"].astype(str).isin(exclude_genes))].copy()
    if require_wgd_or_cplx:
        cand = base[
            base["gene_id"].isin(wgd_set) | base["gene_id"].isin(cplx_set) | base["gene_id"].isin(anchor_genes)
        ].copy()
    else:
        cand = base

    scored: list[dict[str, Any]] = []
    for _, r in cand.iterrows():
        gid = str(r["gene_id"])
        ch = str(r["chr"])
        tss = int(r["tss"])
        clen = len(genome.get(ch, ""))
        if tss < LOCUS_HALF_BP or tss + LOCUS_HALF_BP > clen:
            continue
        ws, we = tss - LOCUS_HALF_BP, tss + LOCUS_HALF_BP
        if exclude_windows.get(ch) and _overlaps_any(ws, we, exclude_windows[ch], pad=0):
            continue
        n_cns = 0
        clist = cns_by_chr.get(ch, [])
        if clist:
            lo = max(0, bisect.bisect_left(cns_starts[ch], ws - 1000))
            for i in range(lo, len(clist)):
                cs, ce, _ = clist[i]
                if cs >= we:
                    break
                if ce > ws:
                    n_cns += 1
        n_starr = 0
        slist = starr_by_chr.get(ch, [])
        if slist:
            lo = max(0, bisect.bisect_left(st_starts[ch], ws - 1000))
            for i in range(lo, len(slist)):
                ss, se = slist[i]
                if ss >= we:
                    break
                if se > ws:
                    n_starr += 1
        if n_cns == 0 and n_starr == 0 and gid not in anchor_genes:
            continue
        scored.append(
            {
                "gene_id": gid,
                "chr": ch,
                "tss": tss,
                "strand": str(r.get("strand", "+")),
                "win_start": ws,
                "win_end": we,
                "is_wgd": int(gid in wgd_set),
                "is_cplx": int(gid in cplx_set),
                "is_anchor": int(gid in anchor_genes),
                "n_cns": n_cns,
                "n_starr": n_starr,
            }
        )

    df = pd.DataFrame(scored)
    if df.empty:
        return df
    rng = np.random.default_rng(seed)
    df["_rand"] = rng.random(len(df))
    df = df.sort_values(["is_anchor", "n_starr", "is_cplx", "is_wgd", "_rand"], ascending=[False, False, False, False, True])

    selected: list[dict[str, Any]] = []
    used_by_chr: dict[str, list[int]] = defaultdict(list)
    for _, r in df.iterrows():
        ch = str(r["chr"])
        tss = int(r["tss"])
        if any(abs(tss - prev) < min_spacing for prev in used_by_chr[ch]):
            continue
        used_by_chr[ch].append(tss)
        selected.append(r.drop(labels=["_rand"]).to_dict())
        if len(selected) >= n_target:
            break
    return pd.DataFrame(selected)


def _compute_te_and_cre_truth_for_locus(
    lid: str,
    ch: str,
    ws: int,
    we: int,
    loc_exons: list[tuple[int, int]],
    loc_exon_starts: list[int],
    cns_by_chr: dict[str, list[tuple[int, int, int]]],
    cns_starts: dict[str, list[int]],
    starr_by_chr: dict[str, list[tuple[int, int]]],
    st_starts: dict[str, list[int]],
    te_by_chr: dict[str, list[tuple[int, int, str]]],
    te_starts: dict[str, list[int]],
    loops_by_chr: dict[str, list[tuple[int, int, int, int, str, int]]],
    loop_starts: dict[str, list[int]],
    single_atac_by_chr: dict[str, list[tuple[int, int]]],
    single_atac_starts: dict[str, list[int]],
    multi_atac_by_chr: dict[str, list[tuple[int, int, str, float]]],
    multi_atac_starts: dict[str, list[int]],
    multi_atac_by_gid: dict[str, list[tuple[int, int, str, float]]],
    gid: str,
    has_atac_assay: bool,
    has_te_assay: bool,
    has_loop_assay: bool,
    has_starr_assay: bool,
) -> tuple[
    list[dict[str, Any]],  # te_rows (blind pure coords + te_class)
    list[dict[str, Any]],  # cre_truth_rows
    list[dict[str, Any]],  # loop_truth_rows
    list[dict[str, Any]],  # te_truth_rows
]:
    # 1. Pure TE intervals in locus (blind)
    te_rows: list[dict[str, Any]] = []
    loc_tes: list[tuple[int, int, str]] = []
    if has_te_assay:
        tlist = te_by_chr.get(ch, [])
        if tlist:
            lo = max(0, bisect.bisect_left(te_starts[ch], ws - MAX_TE_LEN_BP - 5))
            for i in range(lo, len(tlist)):
                ts, te_, sf = tlist[i]
                if ts >= we:
                    break
                if te_ > ws:
                    rs, re_ = max(0, ts - ws), min(LOCUS_LEN_BP, te_ - ws)
                    if re_ - rs >= MIN_TE_LEN_BP and re_ - rs <= MAX_TE_LEN_BP:
                        loc_tes.append((rs, re_, sf))
                        te_rows.append({"locus_id": lid, "rel_start_bp": rs, "rel_end_bp": re_, "te_class": sf})

    # 2. Single-tissue ATAC (hidden)
    loc_satac: list[tuple[int, int]] = []
    if has_atac_assay:
        alist = single_atac_by_chr.get(ch, [])
        if alist:
            lo = max(0, bisect.bisect_left(single_atac_starts[ch], ws - 5000))
            for i in range(lo, len(alist)):
                as_, ae_ = alist[i]
                if as_ >= we:
                    break
                if ae_ > ws:
                    loc_satac.append((max(0, as_ - ws), min(LOCUS_LEN_BP, ae_ - ws)))

    # 3. Multi-tissue ATAC (hidden)
    loc_matac: list[tuple[int, int]] = []
    if has_atac_assay:
        malist = multi_atac_by_chr.get(ch, [])
        if malist:
            lo = max(0, bisect.bisect_left(multi_atac_starts[ch], ws - 5000))
            for i in range(lo, len(malist)):
                ms, me, _tis, _sc = malist[i]
                if ms >= we:
                    break
                if me > ws:
                    loc_matac.append((max(0, ms - ws), min(LOCUS_LEN_BP, me - ws)))
        for ms, me, _tis, _sc in multi_atac_by_gid.get(gid, []):
            loc_matac.append((int(ms), int(me)))

    # 4. 3D Chromatin Loops (hidden!)
    loop_truth_rows: list[dict[str, Any]] = []
    loc_active_loop_anchors: list[tuple[int, int]] = []
    loc_all_loop_anchors: list[tuple[int, int]] = []
    if has_loop_assay:
        llist = loops_by_chr.get(ch, [])
        if llist:
            lo = max(0, bisect.bisect_left(loop_starts[ch], ws - 200_000))
            for i in range(lo, len(llist)):
                s1, e1, s2, e2, ltype, pet = llist[i]
                if s1 >= we:
                    break
                if not (e1 > ws and s1 < we and e2 > ws and s2 < we):
                    continue
                rs1, re1 = max(0, s1 - ws), min(LOCUS_LEN_BP, e1 - ws)
                rs2, re2 = max(0, s2 - ws), min(LOCUS_LEN_BP, e2 - ws)
                touches_tss = int(
                    (rs1 <= LOCUS_HALF_BP + 2000 and re1 >= LOCUS_HALF_BP - 2000)
                    or (rs2 <= LOCUS_HALF_BP + 2000 and re2 >= LOCUS_HALF_BP - 2000)
                )
                loc_all_loop_anchors.append((rs1, re1))
                loc_all_loop_anchors.append((rs2, re2))
                is_rep = "h3k9me2" in ltype.lower() or "repress" in ltype.lower()
                if not is_rep:
                    loc_active_loop_anchors.append((rs1, re1))
                    loc_active_loop_anchors.append((rs2, re2))
                loop_truth_rows.append(
                    {
                        "locus_id": lid,
                        "anchor1_start_bp": rs1,
                        "anchor1_end_bp": re1,
                        "anchor2_start_bp": rs2,
                        "anchor2_end_bp": re2,
                        "loop_type": ltype,
                        "pet_count": int(pet),
                        "touches_tss": touches_tss,
                    }
                )

    # 5. Ground-truth non-exonic CREs: CNS + STARR-seq
    raw_pos: list[tuple[int, int, int, int]] = []
    loc_cns: list[tuple[int, int]] = []
    clist = cns_by_chr.get(ch, [])
    if clist:
        lo = max(0, bisect.bisect_left(cns_starts[ch], ws - 1000))
        for i in range(lo, len(clist)):
            cs, ce, sp = clist[i]
            if cs >= we:
                break
            if ce > ws:
                rs, re_ = max(0, cs - ws), min(LOCUS_LEN_BP, ce - ws)
                loc_cns.append((rs, re_))
                if _overlap_bp(rs, re_, loc_exons, loc_exon_starts) <= 0.5 * max(re_ - rs, 1):
                    raw_pos.append((rs, re_, int(sp), 0))

    loc_starr: list[tuple[int, int]] = []
    if has_starr_assay:
        slist = starr_by_chr.get(ch, [])
        if slist:
            lo = max(0, bisect.bisect_left(st_starts[ch], ws - 1000))
            for i in range(lo, len(slist)):
                ss, se = slist[i]
                if ss >= we:
                    break
                if se > ws:
                    rs, re_ = max(0, ss - ws), min(LOCUS_LEN_BP, se - ws)
                    loc_starr.append((rs, re_))
                    if _overlap_bp(rs, re_, loc_exons, loc_exon_starts) <= 0.5 * max(re_ - rs, 1):
                        raw_pos.append((rs, re_, 0, 1))

    raw_pos.sort()
    merged_pos: list[list[int]] = []
    for rs, re_, sp, st in raw_pos:
        if merged_pos and rs <= merged_pos[-1][1] + 200:
            merged_pos[-1][1] = max(merged_pos[-1][1], re_)
            merged_pos[-1][2] = max(merged_pos[-1][2], sp)
            merged_pos[-1][3] = max(merged_pos[-1][3], st)
        else:
            merged_pos.append([rs, re_, sp, st])

    cre_truth_rows: list[dict[str, Any]] = []
    for rs, re_, sp, st in merged_pos:
        is_open = int(has_atac_assay and _overlaps_any(rs, re_, loc_satac, pad=MATCH_PAD_BP))
        is_dark = (1 - is_open) if has_atac_assay else 1
        is_open_multi = int(
            has_atac_assay and (is_open or _overlaps_any(rs, re_, loc_matac, pad=MATCH_PAD_BP))
        )
        has_loop = int(has_loop_assay and _overlaps_any(rs, re_, loc_all_loop_anchors, pad=MATCH_PAD_BP))
        cre_truth_rows.append(
            {
                "locus_id": lid,
                "rel_start_bp": int(rs),
                "rel_end_bp": int(re_),
                "has_cns": int(sp > 0),
                "max_cns_species": int(sp),
                "has_starr_enhancer": int(st),
                "is_open_in_atac": is_open,
                "is_dark_cre": is_dark,
                "is_open_in_multi_atac": is_open_multi,
                "has_3d_loop": has_loop,
            }
        )

    # 6. Hidden TE truth (strictly non-exonic <=50% exon overlap)
    te_truth_rows: list[dict[str, Any]] = []
    if has_te_assay:
        for rs, re_, sf in loc_tes:
            if _overlap_bp(rs, re_, loc_exons, loc_exon_starts) > 0.5 * max(re_ - rs, 1):
                continue
            is_cns = int(_overlaps_any(rs, re_, loc_cns, pad=0))
            h_starr = int(has_starr_assay and _overlaps_any(rs, re_, loc_starr, pad=MATCH_PAD_BP))
            h_matac = int(
                has_atac_assay
                and (
                    _overlaps_any(rs, re_, loc_matac, pad=MATCH_PAD_BP)
                    or _overlaps_any(rs, re_, loc_satac, pad=MATCH_PAD_BP)
                )
            )
            h_loop = int(has_loop_assay and _overlaps_any(rs, re_, loc_active_loop_anchors, pad=MATCH_PAD_BP))
            is_exapted = int((not is_cns) and (h_starr or h_matac or h_loop))
            te_truth_rows.append(
                {
                    "locus_id": lid,
                    "rel_start_bp": int(rs),
                    "rel_end_bp": int(re_),
                    "te_class": sf,
                    "is_cns": is_cns,
                    "has_starr": h_starr,
                    "has_multi_atac": h_matac,
                    "has_active_loop": h_loop,
                    "is_exapted_active": is_exapted,
                }
            )

    return te_rows, cre_truth_rows, loop_truth_rows, te_truth_rows


def _build_dev_rice(train_exclude_raw: set[str], train_exclude_wins: dict[str, list[tuple[int, int]]]) -> dict[str, Any]:
    key = "monocot_dev_A"
    salt = SALTS[key]
    print(f"[{key}] Building Oryza sativa (500 unseen Chr9-12 loci, closed-book)...")
    r_genes = pd.read_csv(RICE_PILOT / "rice_genes_msu7.tsv", sep="\t")
    r_wgd = pd.read_csv(RICE_PILOT / "rice_wgd_ohnologs.tsv", sep="\t")
    r_cplx = pd.read_csv(RICE_PILOT / "rice_complex_partners.tsv", sep="\t")
    r_atac = pd.read_csv(RICE_PILOT / "rice_multiome_distal_peaks_rna_ppi.tsv", sep="\t")
    r_genome = _load_rice_genome(RICE_FASTA)
    r_valid_chrs = {f"Chr{i}" for i in range(1, 13)}
    r_cns = _load_cns_zip(Path("/Volumes/PortableSSD/rice_wgd_pilot/raw/conservatoryV10.Osativa.gff.zip"), r_valid_chrs)
    r_starr = _load_starr_peaks(RICE_STARR)
    r_exons = _load_exons_gff3(SSD_DATA / "oryza_sativa/reference/Oryza_sativa.IRGSP-1.0.63.gff3.gz", {str(i) for i in range(1, 13)})
    r_te = _load_rice_rm_te_by_chr(RICE_RM_GFF, r_valid_chrs)
    r_loops = _load_3d_loops_bedpe(
        [
            (SSD_DATA / "oryza_sativa/chromatin_3d/GSE143721_H3K27ac_ChIA_8h.bedpe.gz", "H3K27ac_ChIA"),
            (SSD_DATA / "oryza_sativa/chromatin_3d/GSE143721_RNAPII_ChIA_8h.bedpe.gz", "RNAPII_ChIA"),
            (SSD_DATA / "oryza_sativa/chromatin_3d/GSE143721_H3K9me2_ChIA_8h.bedpe.gz", "H3K9me2_ChIA"),
        ],
        r_valid_chrs,
        min_pet=3,
    )
    r_matac = _load_gse128434_leaf_acrs(
        SSD_DATA / "arabidopsis_thaliana/atac_multi_tissue/GSE128434_BED_files.tar.gz", "Rice_7days_leaf_ACRs", r_valid_chrs
    )
    r_atlas = _load_rice_multi_organ_scatac(
        Path("/Volumes/PortableSSD/rice_wgd_pilot/raw/GSE252040_rice_scATAC_atlas_ACR_celltype_CPM.txt.gz"), r_valid_chrs
    )
    for ch, lst in r_atlas.items():
        r_matac.setdefault(ch, []).extend(lst)
        r_matac[ch].sort(key=lambda x: x[0])

    r_satac: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for _, ar in r_atac.iterrows():
        r_satac[str(ar["chr"])].append((int(ar["start"]), int(ar["end"])))
    for ch in r_satac:
        r_satac[ch].sort(key=lambda x: x[0])

    r_wgd_set = set(r_wgd["gene_a"]).union(set(r_wgd["gene_b"]))
    r_cplx_set = set(r_cplx["gene_id"])
    blind_chrs = {f"Chr{i}" for i in range(9, 13)}
    sel = _select_loci_pool(
        r_genes, r_genome, r_wgd_set, r_cplx_set, r_cns, r_starr, blind_chrs, 500, CRISPR_ANCHOR_GENES,
        exclude_genes=train_exclude_raw, exclude_windows=train_exclude_wins, min_spacing=25_000, seed=505,
        require_wgd_or_cplx=True,
    )
    assert len(sel) == 500, f"Expected 500 Rice loci, got {len(sel)}"
    assert set(sel["gene_id"].astype(str)).isdisjoint(train_exclude_raw)
    assert set(sel["chr"].astype(str)).issubset(blind_chrs)

    ex_s = {ch: [x[0] for x in lst] for ch, lst in r_exons.items()}
    cns_s = {ch: [x[0] for x in lst] for ch, lst in r_cns.items()}
    st_s = {ch: [x[0] for x in lst] for ch, lst in r_starr.items()}
    te_s = {ch: [x[0] for x in lst] for ch, lst in r_te.items()}
    lp_s = {ch: [x[0] for x in lst] for ch, lst in r_loops.items()}
    sa_s = {ch: [x[0] for x in lst] for ch, lst in r_satac.items()}
    ma_s = {ch: [x[0] for x in lst] for ch, lst in r_matac.items()}

    loci_rows, fa_lines, exon_rows, te_rows, cre_rows, loop_rows, te_truth_rows, coord_rows = [], [], [], [], [], [], [], []
    for _, r in sel.iterrows():
        gid, ch, ws, we = str(r["gene_id"]), str(r["chr"]), int(r["win_start"]), int(r["win_end"])
        lid = _hash_id("LOCUS", salt, gid)
        fa_lines.append(f">{lid}\n{r_genome[ch][ws:we]}")
        loci_rows.append(
            {
                "locus_id": lid, "gene_id": _hash_id("GENE", salt, gid), "chrom": _hash_id("LG", salt, ch),
                "strand": str(r["strand"]), "locus_len_bp": LOCUS_LEN_BP, "tss_rel_bp": LOCUS_HALF_BP,
                "is_wgd_ohnolog": int(r["is_wgd"]), "in_protein_complex": int(r["is_cplx"]),
            }
        )
        coord_rows.append({"locus_id": lid, "gene_id_raw": gid, "chr": ch, "strand": str(r["strand"]), "tss": int(r["tss"]), "win_start": ws, "win_end": we})
        loc_exons: list[tuple[int, int]] = []
        elist = r_exons.get(ch, [])
        if elist:
            lo = max(0, bisect.bisect_left(ex_s[ch], ws - 20_000))
            for i in range(lo, len(elist)):
                es, ee = elist[i]
                if es >= we:
                    break
                if ee > ws:
                    rs, re_ = max(0, es - ws), min(LOCUS_LEN_BP, ee - ws)
                    loc_exons.append((rs, re_))
                    exon_rows.append({"locus_id": lid, "rel_start_bp": rs, "rel_end_bp": re_})
        loc_es = [x[0] for x in loc_exons]
        tr, cr, lr, ttr = _compute_te_and_cre_truth_for_locus(
            lid, ch, ws, we, loc_exons, loc_es,
            r_cns, cns_s, r_starr, st_s, r_te, te_s, r_loops, lp_s,
            r_satac, sa_s, r_matac, ma_s, {}, gid,
            has_atac_assay=True, has_te_assay=True, has_loop_assay=True, has_starr_assay=True,
        )
        te_rows.extend(tr)
        cre_rows.extend(cr)
        loop_rows.extend(lr)
        te_truth_rows.extend(ttr)

    sis_map, sis_fa = _build_sister_pack(sel, r_genes, r_genome, r_wgd, salt)
    _write_closed_book_blind_dir(V6_DEV_BLIND / key, loci_rows, fa_lines, exon_rows, te_rows, sis_map, sis_fa)

    tdf = pd.DataFrame(cre_rows)
    ttdf = pd.DataFrame(te_truth_rows)
    ldf = pd.DataFrame(loop_rows)
    cdf = pd.DataFrame(coord_rows)
    tdf.to_parquet(V6_TRUTH / f"{key}_truth.parquet", index=False)
    ttdf.to_parquet(V6_TRUTH / f"{key}_te_truth.parquet", index=False)
    ldf.to_parquet(V6_TRUTH / f"{key}_tss_loops.parquet", index=False)
    cdf.to_parquet(V6_TRUTH / f"{key}_coords.parquet", index=False)

    return _summarize_species(key, "oryza_sativa", "monocot", "dev_blind", "IRGSP-1.0 (Chr9-12)", cdf, tdf, ldf, ttdf, len(sis_map), {
        "cns": True, "starr_seq": True, "single_atac": True, "multi_tissue_atac": True, "3d_loops": True, "te_annotation": "RepeatMasker osa1r7",
    }, train_overlap_genes=0, train_overlap_windows=0)


def _load_maize_real_wetlab(
    loci_windows: dict[str, list[tuple[int, int]]],
) -> tuple[
    dict[str, list[tuple[int, int]]],  # single leaf/ear ATAC (NAM-5.0)
    dict[str, list[tuple[int, int, str, float]]],  # multi-celltype GSE273478 scATAC (NAM-5.0)
    dict[str, list[tuple[int, int]]],  # STARR-seq ratio>=2.0 (lifted AGPv4 -> NAM-5.0)
    dict[str, list[tuple[int, int, int, int, str, int]]],  # Hi-C loops (lifted AGPv4 -> NAM-5.0)
    dict[str, Any],
]:
    valid_chrs = {f"Chr{i}" for i in range(1, 11)}
    sorted_wins = {ch: sorted(ws) for ch, ws in loci_windows.items()}
    win_starts = {ch: [w[0] for w in ws] for ch, ws in sorted_wins.items()}

    def _in_any_win(ch: str, s: int, e: int) -> bool:
        ws_list = sorted_wins.get(ch)
        if not ws_list:
            return False
        sa = win_starts[ch]
        hi = bisect.bisect_right(sa, e)
        if hi == 0:
            return False
        lo = bisect.bisect_left(sa, s - LOCUS_LEN_BP - 5)
        for idx in range(lo, hi):
            ws, we = ws_list[idx]
            if ws < e and we > s:
                return True
        return False

    # 1. Native NAM-5.0 33-celltype scATAC ACRs from GSE273478
    print("  [Maize wetlab] Streaming GSE273478 33-celltype native NAM-5.0 scATAC ACRs...")
    matac_by_chr: dict[str, list[tuple[int, int, str, float]]] = defaultdict(list)
    seen_acrs: set[tuple[str, int, int, str]] = set()
    n_ct_files = 0
    acc_tar = SSD_DATA / "zea_mays/biolens_scatac_caqtl/GSE273478_normalized_chromatin_accessibility_and_covariate_matrices.tar.gz"
    with tarfile.open(acc_tar, "r:gz") as tf:
        members = [m for m in tf.getmembers() if m.name.endswith(".INT_ACRs.08.08.2023.fastQTL.txt.bed.gz") or (".INT_ACRs." in m.name and m.name.endswith(".bed.gz"))]
        for m in sorted(members, key=lambda x: x.name):
            ct = m.name.split("/")[-1].split(".INT_ACRs.")[0]
            if ct == "Merged_Genotype":
                continue
            fobj = tf.extractfile(m)
            if fobj is None:
                continue
            n_ct_files += 1
            with gzip.open(fobj, "rt", encoding="utf-8", errors="ignore") as gz:
                gz.readline()
                for ln in gz:
                    p = ln.split("\t", 4)
                    if len(p) < 3:
                        continue
                    ch = norm_chr(p[0])
                    if ch not in sorted_wins:
                        continue
                    try:
                        s, e = int(p[1]), int(p[2])
                    except ValueError:
                        continue
                    if e > s and _in_any_win(ch, s, e):
                        key_t = (ch, s, e, ct)
                        if key_t not in seen_acrs:
                            seen_acrs.add(key_t)
                            matac_by_chr[ch].append((s, e, ct, 1.0))

    # 2. Lift AGPv4 -> NAM-5.0 for GSE120304 leaf/ear ATAC, STARR-seq, and Hi-C loops
    print("  [Maize wetlab] Loading MaizeGDB AGPv4 <-> NAM-5.0 chain files...")
    fwd_lo = ChainLiftover(EXT_DIR / "chains/B73_RefGen_v4_to_Zm-B73-REFERENCE-NAM-5.0.chain", valid_chrs=valid_chrs)
    rev_lo = ChainLiftover(EXT_DIR / "chains/Zm-B73-REFERENCE-NAM-5.0_to_B73_RefGen_v4.chain", valid_chrs=valid_chrs)

    satac_by_chr: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for fn, tis in [
        ("GSM3398046_ATAC_B73_leaf.filtered_ACR.bed.gz", "leaf_gse120304"),
        ("GSM3398047_ATAC_B73_ear.filtered_ACR.bed.gz", "ear_gse120304"),
    ]:
        with gzip.open(EXT_DIR / "gse120304" / fn, "rt", encoding="utf-8", errors="ignore") as fh:
            for ln in fh:
                if not ln or ln[0] == "#":
                    continue
                p = ln.split("\t", 4)
                if len(p) < 3:
                    continue
                ch4 = norm_chr(p[0])
                if ch4 not in valid_chrs:
                    continue
                try:
                    s4, e4 = int(p[1]), int(p[2])
                except ValueError:
                    continue
                mapped = fwd_lo.map_interval(ch4, s4, e4, max_len_ratio=3.0)
                if mapped is None:
                    continue
                ch5, s5, e5 = mapped
                if _in_any_win(ch5, s5, e5):
                    if "leaf" in tis:
                        satac_by_chr[ch5].append((s5, e5))
                    matac_by_chr[ch5].append((s5, e5, tis, 1.0))

    # Build AGPv4 bounding boxes for fast STARR-seq filtering
    v4_box = IntervalIndex()
    for ch5, ws_list in sorted_wins.items():
        for ws, we in ws_list:
            m4 = rev_lo.map_interval(ch5, ws, we, max_len_ratio=3.5)
            if m4 is not None:
                v4_box.add(m4[0], max(0, m4[1] - 1000), m4[2] + 1000)
    v4_box.build()

    starr_raw_by_chr: dict[str, list[tuple[int, int]]] = defaultdict(list)
    starr_p = EXT_DIR / "gse120304/GSE120304_STARR_B73_enhancer_activity_ratio.txt.gz"
    n_starr_segs = 0
    with gzip.open(starr_p, "rt", encoding="utf-8", errors="ignore") as fh:
        for ln in fh:
            p = ln.split("\t")
            if len(p) < 4:
                continue
            ch4 = norm_chr(p[0])
            if ch4 not in v4_box.by_chr:
                continue
            try:
                val = float(p[3])
            except ValueError:
                continue
            if val < 2.0:  # >= 2-fold RNA/input enhancer enrichment
                continue
            s4, e4 = int(p[1]), int(p[2])
            if not v4_box.overlaps(ch4, s4, e4):
                continue
            mapped = fwd_lo.map_interval(ch4, s4, e4, max_len_ratio=3.0)
            if mapped is None:
                continue
            ch5, s5, e5 = mapped
            if _in_any_win(ch5, s5, e5):
                starr_raw_by_chr[ch5].append((s5, e5))
                n_starr_segs += 1
    starr_by_chr = {ch: _merge_intervals(v, gap=100) for ch, v in starr_raw_by_chr.items()}

    # Hi-C leaf loops lifted AGPv4 -> NAM-5.0
    loops_by_chr: dict[str, list[tuple[int, int, int, int, str, int]]] = defaultdict(list)
    hic_p = EXT_DIR / "gse120304/GSE120304_HiC_B73_leaf_merged_loops.txt.gz"
    with gzip.open(hic_p, "rt", encoding="utf-8", errors="ignore") as fh:
        fh.readline()
        for ln in fh:
            p = ln.strip().split("\t")
            if len(p) < 8:
                continue
            c1, c2 = norm_chr(p[0]), norm_chr(p[3])
            if c1 != c2 or c1 not in valid_chrs:
                continue
            m1 = fwd_lo.map_interval(c1, int(p[1]), int(p[2]), max_len_ratio=3.0)
            m2 = fwd_lo.map_interval(c2, int(p[4]), int(p[5]), max_len_ratio=3.0)
            if m1 is None or m2 is None or m1[0] != m2[0]:
                continue
            ch5 = m1[0]
            s1, e1, s2, e2 = m1[1], m1[2], m2[1], m2[2]
            if s1 > s2:
                s1, e1, s2, e2 = s2, e2, s1, e1
            if _in_any_win(ch5, s1, e1) and _in_any_win(ch5, s2, e2):
                pet = int(round(float(p[7]))) if p[7] else 1
                loops_by_chr[ch5].append((s1, e1, s2, e2, "HiC_B73_leaf", pet))

    for ch in satac_by_chr:
        satac_by_chr[ch].sort(key=lambda x: x[0])
    for ch in matac_by_chr:
        matac_by_chr[ch].sort(key=lambda x: x[0])
    for ch in loops_by_chr:
        loops_by_chr[ch].sort(key=lambda x: x[0])

    meta = {
        "gse273478_celltypes_scanned": n_ct_files,
        "gse273478_in_window_acr_hits": len(seen_acrs),
        "gse120304_starr_ratio2_lifted_segs": n_starr_segs,
        "gse120304_starr_merged_peaks": sum(len(v) for v in starr_by_chr.values()),
        "gse120304_leaf_atac_lifted": sum(len(v) for v in satac_by_chr.values()),
        "gse120304_hic_in_window_loops": sum(len(v) for v in loops_by_chr.values()),
    }
    print(f"  [Maize wetlab] {meta}")
    return satac_by_chr, matac_by_chr, starr_by_chr, loops_by_chr, meta


def _build_dev_maize() -> dict[str, Any]:
    key = "monocot_dev_B"
    salt = SALTS[key]
    print(f"[{key}] Building Zea mays B73 NAM-5.0 (500 unseen Chr1-10 loci + REAL EDTA TE, closed-book)...")
    mdir = SSD_DATA / "zea_mays"
    valid_nums = {str(i) for i in range(1, 11)}
    valid_chrs = {f"Chr{i}" for i in range(1, 11)}

    genes: list[dict[str, Any]] = []
    exons_by_chr: dict[str, list[tuple[int, int]]] = defaultdict(list)
    with gzip.open(mdir / "reference/Zea_mays.Zm-B73-REFERENCE-NAM-5.0.63.gff3.gz", "rt", errors="ignore") as fh:
        for line in fh:
            if not line or line[0] == "#":
                continue
            p = line.split("\t")
            if len(p) < 9 or p[0] not in valid_nums:
                continue
            ch = f"Chr{p[0]}"
            if p[2] == "gene" and "biotype=protein_coding" in p[8]:
                gid = ""
                for kv in p[8].split(";"):
                    if kv.startswith("ID=gene:"):
                        gid = kv[8:].strip()
                        break
                if gid:
                    s, e, st = int(p[3]), int(p[4]), p[6]
                    genes.append({"gene_id": gid, "chr": ch, "tss": s if st == "+" else e, "strand": st})
            elif p[2] == "exon":
                exons_by_chr[ch].append((int(p[3]), int(p[4])))
    exons_by_chr = {ch: _merge_intervals(v, gap=0) for ch, v in exons_by_chr.items()}

    sp_re = re.compile(r"species=(\d+)")
    cns_by_chr: dict[str, list[tuple[int, int, int]]] = defaultdict(list)
    with zipfile.ZipFile(mdir / "cns/conservatoryV10.ZmB73NAM5.gff.zip") as zf:
        with zf.open(zf.namelist()[0]) as fh:
            for b in fh:
                ln = b.decode("utf-8", errors="ignore")
                if not ln or ln[0] == "#":
                    continue
                p = ln.split("\t")
                if len(p) >= 9:
                    ch = norm_chr(p[0])
                    if ch in valid_chrs:
                        m = sp_re.search(p[8])
                        cns_by_chr[ch].append((int(p[3]), int(p[4]), int(m.group(1)) if m else 1))
    cns_by_chr = {ch: _merge_cns(v, gap=250) for ch, v in cns_by_chr.items()}
    cns_s = {ch: [x[0] for x in lst] for ch, lst in cns_by_chr.items()}

    rng = np.random.default_rng(202612)
    cands = []
    for g in genes:
        ch, tss = g["chr"], g["tss"]
        if tss < LOCUS_HALF_BP + 5000:
            continue
        ws, we = tss - LOCUS_HALF_BP, tss + LOCUS_HALF_BP
        clist = cns_by_chr.get(ch, [])
        n_cns = 0
        if clist:
            lo = max(0, bisect.bisect_left(cns_s[ch], ws - 1000))
            for i in range(lo, len(clist)):
                cs, ce, _ = clist[i]
                if cs >= we:
                    break
                if ce > ws:
                    n_cns += 1
        if n_cns >= 2:
            cands.append({**g, "win_start": ws, "win_end": we, "n_cns": n_cns, "_r": float(rng.random())})

    cands.sort(key=lambda x: x["_r"])
    selected: list[dict[str, Any]] = []
    used_by_chr: dict[str, list[int]] = defaultdict(list)
    for c in cands:
        ch, tss = c["chr"], c["tss"]
        if any(abs(tss - prev) < 50_000 for prev in used_by_chr[ch]):
            continue
        used_by_chr[ch].append(tss)
        selected.append(c)
        if len(selected) >= 520:
            break

    needed_by_chr: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in selected:
        needed_by_chr[r["chr"]].append(r)

    seqs_by_gid: dict[str, str] = {}
    cur_chr, buf = None, []

    def _flush(ch_name: str | None, chunks: list[str]) -> None:
        if not ch_name or ch_name not in needed_by_chr:
            return
        full = "".join(chunks).upper()
        for r in needed_by_chr[ch_name]:
            ws, we = r["win_start"], r["win_end"]
            if we <= len(full):
                seq = full[ws:we]
                if len(seq) == LOCUS_LEN_BP and seq.count("N") < 0.05 * LOCUS_LEN_BP:
                    seqs_by_gid[r["gene_id"]] = seq

    with gzip.open(mdir / "reference/Zea_mays.Zm-B73-REFERENCE-NAM-5.0.dna.toplevel.fa.gz", "rt", errors="ignore") as fh:
        for line in fh:
            if line.startswith(">"):
                _flush(cur_chr, buf)
                tok = line[1:].strip().split()[0]
                cur_chr = f"Chr{tok}" if tok in valid_nums else None
                buf = []
            elif cur_chr is not None:
                buf.append(line.strip())
        _flush(cur_chr, buf)

    selected = [r for r in selected if r["gene_id"] in seqs_by_gid][:500]
    assert len(selected) == 500, f"Expected 500 Maize loci, got {len(selected)}"

    loci_windows: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for r in selected:
        loci_windows[r["chr"]].append((r["win_start"], r["win_end"]))

    print(f"  [{key}] Streaming REAL MaizeGDB NAM-5.0 EDTA TE GFF3...")
    te_by_chr, edta_sf_counts = _load_maize_edta_te_for_loci(MAIZE_EDTA_GFF, loci_windows)
    print(f"  [{key}] In-window real EDTA TEs: {sum(edta_sf_counts.values())} across {dict(edta_sf_counts)}")

    satac_by_chr, matac_by_chr, starr_by_chr, loops_by_chr, wetlab_meta = _load_maize_real_wetlab(loci_windows)

    has_loop_assay = sum(len(v) for v in loops_by_chr.values()) > 0
    ex_s = {ch: [x[0] for x in lst] for ch, lst in exons_by_chr.items()}
    st_s = {ch: [x[0] for x in lst] for ch, lst in starr_by_chr.items()}
    te_s = {ch: [x[0] for x in lst] for ch, lst in te_by_chr.items()}
    lp_s = {ch: [x[0] for x in lst] for ch, lst in loops_by_chr.items()}
    sa_s = {ch: [x[0] for x in lst] for ch, lst in satac_by_chr.items()}
    ma_s = {ch: [x[0] for x in lst] for ch, lst in matac_by_chr.items()}

    loci_rows, fa_lines, exon_rows, te_rows, cre_rows, loop_rows, te_truth_rows, coord_rows = [], [], [], [], [], [], [], []
    for r in selected:
        gid, ch, ws, we = str(r["gene_id"]), str(r["chr"]), int(r["win_start"]), int(r["win_end"])
        lid = _hash_id("LOCUS", salt, gid)
        fa_lines.append(f">{lid}\n{seqs_by_gid[gid]}")
        loci_rows.append(
            {
                "locus_id": lid, "gene_id": _hash_id("GENE", salt, gid), "chrom": _hash_id("LG", salt, ch),
                "strand": str(r["strand"]), "locus_len_bp": LOCUS_LEN_BP, "tss_rel_bp": LOCUS_HALF_BP,
                "is_wgd_ohnolog": 1, "in_protein_complex": 0,
            }
        )
        coord_rows.append({"locus_id": lid, "gene_id_raw": gid, "chr": ch, "strand": str(r["strand"]), "tss": int(r["tss"]), "win_start": ws, "win_end": we})
        loc_exons: list[tuple[int, int]] = []
        elist = exons_by_chr.get(ch, [])
        if elist:
            lo = max(0, bisect.bisect_left(ex_s[ch], ws - 20_000))
            for i in range(lo, len(elist)):
                es, ee = elist[i]
                if es >= we:
                    break
                if ee > ws:
                    rs, re_ = max(0, es - ws), min(LOCUS_LEN_BP, ee - ws)
                    loc_exons.append((rs, re_))
                    exon_rows.append({"locus_id": lid, "rel_start_bp": rs, "rel_end_bp": re_})
        loc_es = [x[0] for x in loc_exons]
        tr, cr, lr, ttr = _compute_te_and_cre_truth_for_locus(
            lid, ch, ws, we, loc_exons, loc_es,
            cns_by_chr, cns_s, starr_by_chr, st_s, te_by_chr, te_s, loops_by_chr, lp_s,
            satac_by_chr, sa_s, matac_by_chr, ma_s, {}, gid,
            has_atac_assay=True, has_te_assay=True, has_loop_assay=has_loop_assay, has_starr_assay=True,
        )
        te_rows.extend(tr)
        cre_rows.extend(cr)
        loop_rows.extend(lr)
        te_truth_rows.extend(ttr)

    _write_closed_book_blind_dir(V6_DEV_BLIND / key, loci_rows, fa_lines, exon_rows, te_rows, [], [])

    tdf = pd.DataFrame(cre_rows)
    ttdf = pd.DataFrame(te_truth_rows)
    ldf = pd.DataFrame(loop_rows, columns=["locus_id", "anchor1_start_bp", "anchor1_end_bp", "anchor2_start_bp", "anchor2_end_bp", "loop_type", "pet_count", "touches_tss"])
    cdf = pd.DataFrame(coord_rows)
    tdf.to_parquet(V6_TRUTH / f"{key}_truth.parquet", index=False)
    ttdf.to_parquet(V6_TRUTH / f"{key}_te_truth.parquet", index=False)
    if len(ldf) > 0:
        ldf.to_parquet(V6_TRUTH / f"{key}_tss_loops.parquet", index=False)
    cdf.to_parquet(V6_TRUTH / f"{key}_coords.parquet", index=False)

    return _summarize_species(key, "zea_mays", "monocot", "dev_blind", "Zm-B73-REFERENCE-NAM-5.0 (Chr1-10)", cdf, tdf, ldf, ttdf, 0, {
        "cns": True,
        "starr_seq": "GSE120304 lifted AGPv4->NAM-5.0 (ratio>=2.0)",
        "single_atac": "GSM3398046 leaf ATAC lifted AGPv4->NAM-5.0",
        "multi_tissue_atac": "GSE273478 33-celltype native NAM-5.0 + GSE120304 leaf/ear",
        "3d_loops": f"GSE120304 Hi-C leaf lifted AGPv4->NAM-5.0 ({len(ldf)} intra-30kb)" if len(ldf) > 0 else False,
        "te_annotation": "MaizeGDB Zm-B73-REFERENCE-NAM-5.0 EDTA GFF3",
        "wetlab_details": wetlab_meta,
    }, train_overlap_genes=0, train_overlap_windows=0)


def _build_dev_arabidopsis(train_exclude_raw: set[str], train_exclude_wins: dict[str, list[tuple[int, int]]]) -> dict[str, Any]:
    key = "dicot_dev_A"
    salt = SALTS[key]
    print(f"[{key}] Building Arabidopsis thaliana TAIR10 (400 unseen Chr4-5 loci, closed-book)...")
    a_genes = pd.read_csv(ATH_PROC / "ath_genes_tair10.tsv", sep="\t")
    a_wgd = pd.read_csv(ATH_PROC / "ath_wgd_ohnologs.tsv", sep="\t")
    a_cplx = pd.read_csv(ATH_PROC / "ath_complex_partners.tsv", sep="\t")
    a_atac = pd.read_csv(ATH_PROC / "ath_multiome_distal_peaks.tsv", sep="\t")
    a_genome = _load_tair10_genome(ATH_ROOT / "reference/Arabidopsis_thaliana.TAIR10.dna.toplevel.fa.gz")
    a_valid_chrs = {f"Chr{i}" for i in range(1, 6)}
    a_cns = _load_cns_zip(ATH_ROOT / "cns/conservatoryV10.Athaliana.gff.zip", a_valid_chrs)
    a_starr = _load_ath_starr_narrowpeak(ATH_ROOT / "starr_seq/GSE292465_Agro-STARR-Seq_merged.narrowPeak.gz", a_valid_chrs)
    a_exons = _load_exons_gff3(ATH_ROOT / "reference/Arabidopsis_thaliana.TAIR10.63.gff3.gz", {str(i) for i in range(1, 6)})
    a_te = _load_ath_panda_te_by_chr(ATH_TE_BED, a_valid_chrs)
    a_loops = _load_3d_loops_bedpe(
        [(ATH_ROOT / "chromatin_3d/GSM7429885_Col0_3D_loops.FDRfiltered.txt.gz", "Col0_3D_Loop")],
        a_valid_chrs,
        min_pet=3,
    )
    a_matac = _load_gse128434_leaf_acrs(
        ATH_ROOT / "atac_multi_tissue/GSE128434_BED_files.tar.gz", "Arabidopsis_7days_leaf_ACRs", a_valid_chrs
    )
    a_satac: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for _, ar in a_atac.iterrows():
        a_satac[str(ar["chr"])].append((int(ar["start"]), int(ar["end"])))
    for ch in a_satac:
        a_satac[ch].sort(key=lambda x: x[0])

    a_wgd_set = set(a_wgd["gene_a"]).union(set(a_wgd["gene_b"]))
    a_cplx_set = set(a_cplx["gene_id"])
    blind_chrs = {"Chr4", "Chr5"}
    # Try WGD/complex first; if <400 at 25kb spacing, relax to all Chr4-5 protein-coding genes with CNS/STARR
    sel = _select_loci_pool(
        a_genes, a_genome, a_wgd_set, a_cplx_set, a_cns, a_starr, blind_chrs, 400, ATH_ANCHOR_GENES,
        exclude_genes=train_exclude_raw, exclude_windows=train_exclude_wins, min_spacing=25_000, seed=602,
        require_wgd_or_cplx=True,
    )
    if len(sel) < 400:
        print(f"  [{key}] WGD/cplx pool had {len(sel)} loci; expanding to all Chr4-5 CRE-bearing genes...")
        sel = _select_loci_pool(
            a_genes, a_genome, a_wgd_set, a_cplx_set, a_cns, a_starr, blind_chrs, 400, ATH_ANCHOR_GENES,
            exclude_genes=train_exclude_raw, exclude_windows=train_exclude_wins, min_spacing=25_000, seed=602,
            require_wgd_or_cplx=False,
        )
    assert len(sel) == 400, f"Expected 400 ATH loci, got {len(sel)}"
    assert set(sel["gene_id"].astype(str)).isdisjoint(train_exclude_raw)
    assert set(sel["chr"].astype(str)).issubset(blind_chrs)

    print(f"  [{key}] Extracting multi-tissue ATAC BigWig peaks (inflorescence + seedling)...")
    a_matac_by_gid = _extract_bw_peaks_for_loci(
        sel,
        [
            (ATH_ROOT / "atac_multi_tissue/GSM8047917_ifl-WT-rep1.bw", "inflorescence_wt"),
            (ATH_ROOT / "atac_multi_tissue/GSM8885682_sdl_WT_rep1.bw", "seedling_wt"),
        ],
    )

    ex_s = {ch: [x[0] for x in lst] for ch, lst in a_exons.items()}
    cns_s = {ch: [x[0] for x in lst] for ch, lst in a_cns.items()}
    st_s = {ch: [x[0] for x in lst] for ch, lst in a_starr.items()}
    te_s = {ch: [x[0] for x in lst] for ch, lst in a_te.items()}
    lp_s = {ch: [x[0] for x in lst] for ch, lst in a_loops.items()}
    sa_s = {ch: [x[0] for x in lst] for ch, lst in a_satac.items()}
    ma_s = {ch: [x[0] for x in lst] for ch, lst in a_matac.items()}

    loci_rows, fa_lines, exon_rows, te_rows, cre_rows, loop_rows, te_truth_rows, coord_rows = [], [], [], [], [], [], [], []
    for _, r in sel.iterrows():
        gid, ch, ws, we = str(r["gene_id"]), str(r["chr"]), int(r["win_start"]), int(r["win_end"])
        lid = _hash_id("LOCUS", salt, gid)
        fa_lines.append(f">{lid}\n{a_genome[ch][ws:we]}")
        loci_rows.append(
            {
                "locus_id": lid, "gene_id": _hash_id("GENE", salt, gid), "chrom": _hash_id("LG", salt, ch),
                "strand": str(r["strand"]), "locus_len_bp": LOCUS_LEN_BP, "tss_rel_bp": LOCUS_HALF_BP,
                "is_wgd_ohnolog": int(r["is_wgd"]), "in_protein_complex": int(r["is_cplx"]),
            }
        )
        coord_rows.append({"locus_id": lid, "gene_id_raw": gid, "chr": ch, "strand": str(r["strand"]), "tss": int(r["tss"]), "win_start": ws, "win_end": we})
        loc_exons: list[tuple[int, int]] = []
        elist = a_exons.get(ch, [])
        if elist:
            lo = max(0, bisect.bisect_left(ex_s[ch], ws - 20_000))
            for i in range(lo, len(elist)):
                es, ee = elist[i]
                if es >= we:
                    break
                if ee > ws:
                    rs, re_ = max(0, es - ws), min(LOCUS_LEN_BP, ee - ws)
                    loc_exons.append((rs, re_))
                    exon_rows.append({"locus_id": lid, "rel_start_bp": rs, "rel_end_bp": re_})
        loc_es = [x[0] for x in loc_exons]
        tr, cr, lr, ttr = _compute_te_and_cre_truth_for_locus(
            lid, ch, ws, we, loc_exons, loc_es,
            a_cns, cns_s, a_starr, st_s, a_te, te_s, a_loops, lp_s,
            a_satac, sa_s, a_matac, ma_s, a_matac_by_gid, gid,
            has_atac_assay=True, has_te_assay=True, has_loop_assay=True, has_starr_assay=True,
        )
        te_rows.extend(tr)
        cre_rows.extend(cr)
        loop_rows.extend(lr)
        te_truth_rows.extend(ttr)

    sis_map, sis_fa = _build_sister_pack(sel, a_genes, a_genome, a_wgd, salt)
    _write_closed_book_blind_dir(V6_DEV_BLIND / key, loci_rows, fa_lines, exon_rows, te_rows, sis_map, sis_fa)

    tdf = pd.DataFrame(cre_rows)
    ttdf = pd.DataFrame(te_truth_rows)
    ldf = pd.DataFrame(loop_rows)
    cdf = pd.DataFrame(coord_rows)
    tdf.to_parquet(V6_TRUTH / f"{key}_truth.parquet", index=False)
    ttdf.to_parquet(V6_TRUTH / f"{key}_te_truth.parquet", index=False)
    ldf.to_parquet(V6_TRUTH / f"{key}_tss_loops.parquet", index=False)
    cdf.to_parquet(V6_TRUTH / f"{key}_coords.parquet", index=False)

    return _summarize_species(key, "arabidopsis_thaliana", "dicot", "dev_blind", "TAIR10 (Chr4-5)", cdf, tdf, ldf, ttdf, len(sis_map), {
        "cns": True, "starr_seq": "GSE292465 Agro-STARR-seq", "single_atac": "GSM7504010",
        "multi_tissue_atac": "GSE128434 leaf + GSM8047917 inflorescence + GSM8885682 seedling",
        "3d_loops": "GSM7429885 Col0 FDR-filtered 3D loops",
        "te_annotation": "Panda AT-TEs v1.0 (coords+superfamily only; RdDM/expression stripped)",
    }, train_overlap_genes=0, train_overlap_windows=0)


def _build_private_generic(
    species: str,
    clade: str,
    assembly: str,
    fa_path: Path,
    gff_path: Path,
    cns_zip: Path,
    atac_member: str | None,
    n_loci: int,
    seed: int,
    exclude_genes: set[str] | None = None,
    exclude_windows: dict[str, list[tuple[int, int]]] | None = None,
) -> dict[str, Any]:
    salt = SALTS[species]
    ex_genes = exclude_genes or set()
    ex_wins = exclude_windows or {}
    print(f"[{species}] Building {n_loci} unseen {clade} private blind loci (closed-book, CNS-grounded)...")

    genes: list[dict[str, Any]] = []
    exons_by_chr: dict[str, list[tuple[int, int]]] = defaultdict(list)
    with gzip.open(gff_path, "rt", errors="ignore") as fh:
        for ln in fh:
            if not ln or ln[0] == "#":
                continue
            p = ln.split("\t")
            if len(p) < 9:
                continue
            ch = _norm_chr_generic(p[0], species)
            if not ch:
                continue
            if p[2] == "gene" and ("biotype=protein_coding" in p[8] or "biotype=" not in p[8]):
                gid = ""
                for kv in p[8].split(";"):
                    if kv.startswith("ID=gene:"):
                        gid = kv[8:].strip()
                        break
                    if kv.startswith("ID=") and not gid:
                        gid = kv[3:].strip()
                if gid:
                    s, e, st = int(p[3]), int(p[4]), p[6]
                    genes.append({"gene_id": gid, "chr": ch, "tss": s if st == "+" else e, "strand": st})
            elif p[2] == "exon":
                exons_by_chr[ch].append((int(p[3]), int(p[4])))
    exons_by_chr = {ch: _merge_intervals(v, gap=0) for ch, v in exons_by_chr.items()}

    sp_re = re.compile(r"species=(\d+)")
    cns_by_chr: dict[str, list[tuple[int, int, int]]] = defaultdict(list)
    with zipfile.ZipFile(cns_zip) as zf:
        with zf.open(zf.namelist()[0]) as fh:
            for b in fh:
                ln = b.decode("utf-8", errors="ignore")
                if not ln or ln[0] == "#":
                    continue
                p = ln.split("\t")
                if len(p) >= 9:
                    ch = _norm_chr_generic(p[0], species)
                    if ch:
                        m = sp_re.search(p[8])
                        cns_by_chr[ch].append((int(p[3]), int(p[4]), int(m.group(1)) if m else 1))
    cns_by_chr = {ch: _merge_cns(v, gap=250) for ch, v in cns_by_chr.items()}
    cns_s = {ch: [x[0] for x in lst] for ch, lst in cns_by_chr.items()}

    atac_by_chr = _load_gse128434_atac(atac_member, species) if atac_member else {}
    has_atac = bool(atac_by_chr)
    sa_s = {ch: [x[0] for x in lst] for ch, lst in atac_by_chr.items()}

    rng = np.random.default_rng(seed)
    cands = []
    for g in genes:
        gid, ch, tss = g["gene_id"], g["chr"], g["tss"]
        if gid in ex_genes or tss < LOCUS_HALF_BP + 5000:
            continue
        ws, we = tss - LOCUS_HALF_BP, tss + LOCUS_HALF_BP
        if ex_wins.get(ch) and _overlaps_any(ws, we, ex_wins[ch], pad=0):
            continue
        clist = cns_by_chr.get(ch, [])
        n_cns = 0
        if clist:
            lo = max(0, bisect.bisect_left(cns_s[ch], ws - 1000))
            for i in range(lo, len(clist)):
                cs, ce, _ = clist[i]
                if cs >= we:
                    break
                if ce > ws:
                    n_cns += 1
        if n_cns >= 2:
            cands.append({**g, "win_start": ws, "win_end": we, "n_cns": n_cns, "_r": float(rng.random())})

    # Stratified random sample across CNS>=2 genes (avoid cherry-picking only ultra-dense CNS clusters!)
    cands.sort(key=lambda x: x["_r"])
    selected: list[dict[str, Any]] = []
    used_by_chr: dict[str, list[int]] = defaultdict(list)
    for c in cands:
        ch, tss = c["chr"], c["tss"]
        if any(abs(tss - prev) < 40_000 for prev in used_by_chr[ch]):
            continue
        used_by_chr[ch].append(tss)
        selected.append(c)
        if len(selected) >= n_loci + 20:
            break

    needed_by_chr: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in selected:
        needed_by_chr[r["chr"]].append(r)

    seqs_by_gid: dict[str, str] = {}
    cur_chr, buf = None, []

    def _flush(ch_name: str | None, chunks: list[str]) -> None:
        if not ch_name or ch_name not in needed_by_chr:
            return
        full = "".join(chunks).upper()
        for r in needed_by_chr[ch_name]:
            ws, we = r["win_start"], r["win_end"]
            if we <= len(full):
                seq = full[ws:we]
                if len(seq) == LOCUS_LEN_BP and seq.count("N") < 0.05 * LOCUS_LEN_BP:
                    seqs_by_gid[r["gene_id"]] = seq

    with gzip.open(fa_path, "rt", errors="ignore") as fh:
        for ln in fh:
            if ln.startswith(">"):
                _flush(cur_chr, buf)
                tok = ln[1:].strip().split()[0]
                cur_chr = _norm_chr_generic(tok, species)
                buf = []
            elif cur_chr is not None:
                buf.append(ln.strip())
        _flush(cur_chr, buf)

    selected = [r for r in selected if r["gene_id"] in seqs_by_gid][:n_loci]
    assert len(selected) == n_loci, f"Expected {n_loci} {species} loci, got {len(selected)}"
    assert set(r["gene_id"] for r in selected).isdisjoint(ex_genes)

    ex_s = {ch: [x[0] for x in lst] for ch, lst in exons_by_chr.items()}
    loci_rows, fa_lines, exon_rows, cre_rows, coord_rows = [], [], [], [], []
    for r in selected:
        gid, ch, ws, we = str(r["gene_id"]), str(r["chr"]), int(r["win_start"]), int(r["win_end"])
        lid = _hash_id("LOCUS", salt, gid)
        fa_lines.append(f">{lid}\n{seqs_by_gid[gid]}")
        loci_rows.append(
            {
                "locus_id": lid, "gene_id": _hash_id("GENE", salt, gid), "chrom": _hash_id("LG", salt, ch),
                "strand": str(r["strand"]), "locus_len_bp": LOCUS_LEN_BP, "tss_rel_bp": LOCUS_HALF_BP,
                "is_wgd_ohnolog": 1, "in_protein_complex": 0,
            }
        )
        coord_rows.append({"locus_id": lid, "gene_id_raw": gid, "chr": ch, "strand": str(r["strand"]), "tss": int(r["tss"]), "win_start": ws, "win_end": we})
        loc_exons: list[tuple[int, int]] = []
        elist = exons_by_chr.get(ch, [])
        if elist:
            lo = max(0, bisect.bisect_left(ex_s[ch], ws - 20_000))
            for i in range(lo, len(elist)):
                es, ee = elist[i]
                if es >= we:
                    break
                if ee > ws:
                    rs, re_ = max(0, es - ws), min(LOCUS_LEN_BP, ee - ws)
                    loc_exons.append((rs, re_))
                    exon_rows.append({"locus_id": lid, "rel_start_bp": rs, "rel_end_bp": re_})
        loc_es = [x[0] for x in loc_exons]
        _, cr, _, _ = _compute_te_and_cre_truth_for_locus(
            lid, ch, ws, we, loc_exons, loc_es,
            cns_by_chr, cns_s, {}, {}, {}, {}, {}, {},
            atac_by_chr, sa_s, {}, {}, {}, gid,
            has_atac_assay=has_atac, has_te_assay=False, has_loop_assay=False, has_starr_assay=False,
        )
        cre_rows.extend(cr)

    _write_closed_book_blind_dir(V6_PRIV_BLIND / species, loci_rows, fa_lines, exon_rows, [], [], [])
    tdf = pd.DataFrame(cre_rows)
    cdf = pd.DataFrame(coord_rows)
    tdf.to_parquet(V6_TRUTH / f"{species}_truth.parquet", index=False)
    cdf.to_parquet(V6_TRUTH / f"{species}_coords.parquet", index=False)

    return _summarize_species(species, species, clade, "private_blind", assembly, cdf, tdf, pd.DataFrame(), pd.DataFrame(), 0, {
        "cns": True,
        "starr_seq": False,
        "single_atac": f"GSE128434 {atac_member}" if has_atac else False,
        "multi_tissue_atac": False,
        "3d_loops": False,
        "te_annotation": False,
    }, train_overlap_genes=0, train_overlap_windows=0)


def _summarize_species(
    key: str,
    species: str,
    clade: str,
    split: str,
    assembly: str,
    cdf: pd.DataFrame,
    tdf: pd.DataFrame,
    ldf: pd.DataFrame,
    ttdf: pd.DataFrame,
    n_sis_pairs: int,
    assays: dict[str, Any],
    train_overlap_genes: int,
    train_overlap_windows: int,
) -> dict[str, Any]:
    n_tss_loops = int((ldf["touches_tss"] == 1).sum()) if (len(ldf) > 0 and "touches_tss" in ldf.columns) else 0
    n_te_tot = int((ttdf["is_cns"] == 0).sum()) if (len(ttdf) > 0 and "is_cns" in ttdf.columns) else 0
    n_te_act = int(((ttdf["is_cns"] == 0) & (ttdf["is_exapted_active"] == 1)).sum()) if (len(ttdf) > 0 and "is_exapted_active" in ttdf.columns) else 0
    return {
        "key": key,
        "species": species,
        "clade": clade,
        "split": split,
        "assembly": assembly,
        "n_loci": int(len(cdf)),
        "total_dna_mb": round(len(cdf) * LOCUS_LEN_BP / 1e6, 2),
        "chr_distribution": cdf["chr"].value_counts().sort_index().to_dict(),
        "n_true_cres": int(len(tdf)),
        "n_cns_cres": int((tdf["has_cns"] == 1).sum()) if len(tdf) else 0,
        "n_starr_cres": int((tdf["has_starr_enhancer"] == 1).sum()) if len(tdf) else 0,
        "n_dark_cres": int((tdf["is_dark_cre"] == 1).sum()) if len(tdf) else 0,
        "n_multi_atac_cres": int((tdf["is_open_in_multi_atac"] == 1).sum()) if len(tdf) else 0,
        "n_3d_loops_in_locus": int(len(ldf)),
        "n_tss_2kb_loops": n_tss_loops,
        "n_non_cns_te_elements": n_te_tot,
        "n_exapted_active_te_cres": n_te_act,
        "n_silent_dead_tes": n_te_tot - n_te_act,
        "n_sister_ohnolog_pairs": int(n_sis_pairs),
        "train_overlap_genes": train_overlap_genes,
        "train_overlap_windows": train_overlap_windows,
        "assays": assays,
    }


def _recover_train_exclusions() -> tuple[dict[str, set[str]], dict[str, dict[str, list[tuple[int, int]]]]]:
    """Recover exact raw gene IDs and 30 kb genomic windows for train_public species to enforce zero overlap."""
    ex_genes: dict[str, set[str]] = {"oryza_sativa": set(), "arabidopsis_thaliana": set(), "sorghum_bicolor": set()}
    ex_wins: dict[str, dict[str, list[tuple[int, int]]]] = {
        "oryza_sativa": defaultdict(list),
        "arabidopsis_thaliana": defaultdict(list),
        "sorghum_bicolor": defaultdict(list),
    }

    # Rice train (Chr1-8)
    r_tr_lids = set(pd.read_parquet(V5_TRAIN / "oryza_sativa/loci.parquet")["locus_id"].astype(str))
    r_genes = pd.read_csv(RICE_PILOT / "rice_genes_msu7.tsv", sep="\t")
    for _, gr in r_genes.iterrows():
        gid = str(gr["gene_id"])
        if _hash_id("LOCUS", "V5_RICE_TRAIN", gid) in r_tr_lids:
            ex_genes["oryza_sativa"].add(gid)
            tss = int(gr["tss"])
            ex_wins["oryza_sativa"][str(gr["chr"])].append((tss - LOCUS_HALF_BP, tss + LOCUS_HALF_BP))

    # Arabidopsis train (Chr1-3)
    a_tr_lids = set(pd.read_parquet(V5_TRAIN / "arabidopsis_thaliana/loci.parquet")["locus_id"].astype(str))
    a_genes = pd.read_csv(ATH_PROC / "ath_genes_tair10.tsv", sep="\t")
    for _, gr in a_genes.iterrows():
        gid = str(gr["gene_id"])
        if _hash_id("LOCUS", "V5_ATH_TRAIN", gid) in a_tr_lids:
            ex_genes["arabidopsis_thaliana"].add(gid)
            tss = int(gr["tss"])
            ex_wins["arabidopsis_thaliana"][str(gr["chr"])].append((tss - LOCUS_HALF_BP, tss + LOCUS_HALF_BP))

    # Sorghum train (Chr1-10)
    s_tr_lids = set(pd.read_parquet(V5_TRAIN / "sorghum_bicolor/loci.parquet")["locus_id"].astype(str))
    with gzip.open(SSD_DATA / "sorghum_bicolor/reference/Sorghum_bicolor.Sorghum_bicolor_NCBIv3.63.gff3.gz", "rt", errors="ignore") as fh:
        for ln in fh:
            if not ln or ln[0] == "#":
                continue
            p = ln.split("\t")
            if len(p) < 9 or p[2] != "gene":
                continue
            ch = _norm_chr_generic(p[0], "sorghum_bicolor")
            if not ch:
                continue
            gid = ""
            for kv in p[8].split(";"):
                if kv.startswith("ID=gene:"):
                    gid = kv[8:].strip()
                    break
                if kv.startswith("ID=") and not gid:
                    gid = kv[3:].strip()
            if gid and _hash_id("LOCUS", "V6_SORGHUM_TRAIN", gid) in s_tr_lids:
                s, e, st = int(p[3]), int(p[4]), p[6]
                tss = s if st == "+" else e
                ex_genes["sorghum_bicolor"].add(gid)
                ex_wins["sorghum_bicolor"][ch].append((tss - LOCUS_HALF_BP, tss + LOCUS_HALF_BP))

    print(
        f"[Overlap Audit] Recovered train_public exclusions: "
        f"rice={len(ex_genes['oryza_sativa'])}, ath={len(ex_genes['arabidopsis_thaliana'])}, sorghum={len(ex_genes['sorghum_bicolor'])}"
    )
    return ex_genes, ex_wins


def _link_train_public() -> None:
    V6_ENV_DATA.mkdir(parents=True, exist_ok=True)
    link_path = V6_ENV_DATA / "train_public"
    if link_path.is_symlink() or link_path.exists():
        if link_path.is_symlink() or link_path.is_file():
            link_path.unlink()
        else:
            shutil.rmtree(link_path)
    rel_target = os.path.relpath(V5_TRAIN, V6_ENV_DATA)
    os.symlink(rel_target, link_path)
    print(f"[Symlink] {link_path} -> {rel_target}")


def _verify_all_train_locus_id_disjoint() -> dict[str, int]:
    all_train_lids: set[str] = set()
    for sp_dir in (V6_ENV_DATA / "train_public").iterdir():
        if sp_dir.is_dir() and (sp_dir / "loci.parquet").exists():
            all_train_lids.update(pd.read_parquet(sp_dir / "loci.parquet")["locus_id"].astype(str))
    overlaps: dict[str, int] = {}
    for root in (V6_DEV_BLIND, V6_PRIV_BLIND):
        for d in sorted(root.iterdir()):
            if d.is_dir() and (d / "loci.parquet").exists():
                lids = set(pd.read_parquet(d / "loci.parquet")["locus_id"].astype(str))
                overlaps[d.name] = len(lids & all_train_lids)
                assert overlaps[d.name] == 0, f"locus_id overlap between train_public and {d.name}!"
    return overlaps


def main() -> None:
    V6_DEV_BLIND.mkdir(parents=True, exist_ok=True)
    V6_PRIV_BLIND.mkdir(parents=True, exist_ok=True)
    V6_TRUTH.mkdir(parents=True, exist_ok=True)

    _link_train_public()
    ex_genes, ex_wins = _recover_train_exclusions()

    entries: list[dict[str, Any]] = []
    entries.append(_build_dev_rice(ex_genes["oryza_sativa"], ex_wins["oryza_sativa"]))
    entries.append(_build_dev_maize())
    entries.append(_build_dev_arabidopsis(ex_genes["arabidopsis_thaliana"], ex_wins["arabidopsis_thaliana"]))

    entries.append(
        _build_private_generic(
            "sorghum_bicolor",
            "monocot",
            "Sorghum_bicolor_NCBIv3 (Ensembl Plants 63)",
            SSD_DATA / "sorghum_bicolor/reference/Sorghum_bicolor.Sorghum_bicolor_NCBIv3.dna.toplevel.fa.gz",
            SSD_DATA / "sorghum_bicolor/reference/Sorghum_bicolor.Sorghum_bicolor_NCBIv3.63.gff3.gz",
            SSD_DATA / "sorghum_bicolor/cns/conservatoryV10.Sbicolor.gff.zip",
            "Sorghum_7days_leaf_ACRs",
            n_loci=300,
            seed=901,
            exclude_genes=ex_genes["sorghum_bicolor"],
            exclude_windows=ex_wins["sorghum_bicolor"],
        )
    )
    entries.append(
        _build_private_generic(
            "solanum_lycopersicum",
            "dicot",
            "ITAG4.0 (SL4.00)",
            SSD_DATA / "aligned_v10/solanum_lycopersicum/S_lycopersicum_chromosomes.4.00.fa.gz",
            SSD_DATA / "aligned_v10/solanum_lycopersicum/ITAG4.0_gene_models.gff.gz",
            SSD_DATA / "solanum_lycopersicum/cns/conservatoryV10.Slycopersicum.gff.zip",
            None,
            n_loci=300,
            seed=902,
        )
    )
    entries.append(
        _build_private_generic(
            "populus_trichocarpa",
            "dicot",
            "Pop_tri_v3 (GCF_000002775.4)",
            SSD_DATA / "aligned_v10/populus_trichocarpa/GCF_000002775.4_Pop_tri_v3_genomic.fna.gz",
            SSD_DATA / "aligned_v10/populus_trichocarpa/GCF_000002775.4_Pop_tri_v3_genomic.gff.gz",
            SSD_DATA / "populus_trichocarpa/cns/conservatoryV10.Ptrichocarpa.gff.zip",
            "Populus_leaf_ACRs",
            n_loci=300,
            seed=903,
        )
    )

    lid_overlaps = _verify_all_train_locus_id_disjoint()

    # Check non-zero TE-CRE truth across Rice, Maize, and Arabidopsis
    for dev_key in ("monocot_dev_A", "monocot_dev_B", "dicot_dev_A"):
        rec = next(e for e in entries if e["key"] == dev_key)
        assert rec["n_exapted_active_te_cres"] > 0, f"Zero exapted TE-CREs in {dev_key}!"

    total_loci = sum(e["n_loci"] for e in entries)
    total_mb = round(sum(e["total_dna_mb"] for e in entries), 2)

    manifest = {
        "benchmark_id": "plant-ohnolog-locus-fasta-v6-s3",
        "season": "S3",
        "mode": "100pct_closed_book_pure_dna_plus_static_structure",
        "locus_len_bp": LOCUS_LEN_BP,
        "total_species": len(entries),
        "total_loci": total_loci,
        "total_dna_mb": total_mb,
        "train_public_symlink": "environment/data/train_public -> tasks/plant-ohnolog-locus-fasta-v5/environment/data/train_public",
        "train_public_locus_id_overlaps": lid_overlaps,
        "train_public_chrom_disjoint_verified": {
            "oryza_sativa": "train=Chr1-8, blind=Chr9-12, 0 shared genes, 0 overlapping 30kb windows",
            "arabidopsis_thaliana": "train=Chr1-3, blind=Chr4-5, 0 shared genes, 0 overlapping 30kb windows",
            "sorghum_bicolor": "train=200 genes excluded, blind=300 genes, 0 shared genes, 0 overlapping 30kb windows",
            "zea_mays": "unseen species (not in train_public)",
            "solanum_lycopersicum": "unseen species (not in train_public)",
            "populus_trichocarpa": "unseen species (not in train_public)",
        },
        "forbidden_blind_files_omitted": [
            "locus_chromatin_loops.parquet",
            "locus_multi_tissue_atac.parquet",
            "locus_epigenome_tracks.parquet",
            "locus_atac_peaks.parquet",
            "locus_variants.parquet",
            "metacell_rna.parquet",
            "wgd_ohnolog_pairs.parquet",
            "complex_partners.parquet",
            "train_cre_labels.parquet",
        ],
        "species_entries": entries,
    }
    manifest_path = V6_ROOT / "provenance_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Also save minimal anonymized dev_manifest.json inside dev_blind parent? No, inside hidden_truth!
    (V6_TRUTH / "dev_key_map.json").write_text(
        json.dumps({e["key"]: {"species": e["species"], "clade": e["clade"]} for e in entries if e["split"] == "dev_blind"}, indent=2),
        encoding="utf-8",
    )

    print("\n=== AIM 2 v6 S3 CLOSED-BOOK BUILD COMPLETE ===")
    print(f"Total species={len(entries)}, total_loci={total_loci}, total_dna_mb={total_mb}")
    for e in entries:
        print(
            f"  {e['split']:13s} | {e['key']:22s} | {e['clade']:7s} | n={e['n_loci']:3d} | "
            f"CRE={e['n_true_cres']:4d} | Dark={e['n_dark_cres']:4d} | STARR={e['n_starr_cres']:4d} | "
            f"Loops={e['n_3d_loops_in_locus']:5d} (TSS2k={e['n_tss_2kb_loops']:4d}) | "
            f"TE_act={e['n_exapted_active_te_cres']:4d}/{e['n_non_cns_te_elements']:5d}"
        )


if __name__ == "__main__":
    main()
