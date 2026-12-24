#!/usr/bin/env python3
"""Idempotent Aim 4 v3 (Season 3 · v8) Ring 2 / ATAC / Ring 5 De-Bias Enrichment Script.

Performs 3 strictly real, genome-verified, zero-fabrication upgrades to
`tasks/plant-ohnolog-hypothesis-gazing-v3-s3/tests/hidden_truth/`:

  1. Task 1 — Restore Rice Ring 2 RNA-Lock Truth (0 -> real coverage):
     - Loads `/Volumes/PortableSSD/rice_wgd_pilot/processed/multiome_metacell_rna_log2cpm.tsv`
       (105 metacells, MSU7 IDs) and maps MSU7 <-> RAP-DB (`Os01g...`) via
       `/Volumes/PortableSSD/rice_wgd_pilot/raw/plaza_id_conversion.osa.csv.gz`.
     - Uses the EXACT `_compute_rna_lock_map` breadth/lock rule from
       `data_generator/build_aim4_s3_benchmark.py` (`breadth = mean(mat > 1.0)`, `is_locked = breadth >= q75`).
     - Recovers the exact real gene ID for every Rice locus (50 dev + 50 private = 100) via
       100% verbatim 30,000 bp sequence match against IRGSP-1.0 FASTA + `rice_genes_msu7.tsv` / GFF3.
     - Populates `has_rna_lock_truth=1`, `locus_rna_breadth`, `is_locked_zone`, `dosage_zone`
       for every matched Rice locus present in the real RNA matrix.

  2. Task 2 — Wire Real Local Soybean & Sorghum ATAC into Ring 1/3 Truth:
     - Extracts `Soybean_10days_leaf_ACRs.bed.gz` and `Sorghum_7days_leaf_ACRs.bed.gz` from
       `GSE128434_BED_files.tar.gz`.
     - Recovers exact genomic coordinates `(chrom, win_start, win_end, is_rc)` for all 100 Soybean
       and 100 Sorghum loci via 100% verbatim 30,000 bp sequence match against local
       `Glycine_max_v2.1` and `Sorghum_bicolor_NCBIv3` FASTAs.
     - Intersects real leaf ACRs against each truth interval (accounting for matched orientation!),
       updating `is_open_in_atac`, `is_open_in_multi_atac`, and `is_dark_cre = int(has_cns == 1 and ha == 0)`.

  3. Task 3 — Break Ring 5 "100% Monocot" Bias with Real Dicot (Arabidopsis) Asymmetric WGD+TE Pairs:
     - Replicates `verifier/validate_te_cis_innovation.py`'s exact wet-lab asymmetric WGD+TE discovery
       logic (`_scan_gene_exapted_te_cres` + `_mine_wgd_asymmetric_pairs`) on local Arabidopsis assets:
         * `ath_wgd_ohnologs.tsv`
         * `Panda_AT-TEs_annotation_v1.0.bed`
         * `GSE292465_Agro-STARR-Seq_merged.narrowPeak.gz`
         * `GSM7504010_ATAC_Control1_atac_peaks.bed.gz`
         * `GSM7429885_Col0_3D_loops.FDRfiltered.txt.gz`
         * `Arabidopsis_thaliana.TAIR10.63.gff3.gz`
         * `conservatoryV10.Athaliana.gff.zip` (to exclude conserved CNS, matching Maize/Rice definition)
     - Idempotently updates `ring5_wgd_te_pairs.parquet` preserving all 22 original columns and
       adding `clade` (`'monocot'` / `'dicot'`).

Does NOT touch blind input parquets/FASTAs in `tests/{dev,private}_blind/`.
"""

from __future__ import annotations

import gzip
import json
import sys
import tarfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_generator.build_aim4_s3_benchmark import _load_fasta_dict, _norm_chr_any
from data_generator.build_cre_crispr_tier2_v1 import DATA_ROOT, _revcomp
from data_generator.build_hypothesis_gazing_v1 import read_fasta
from verifier.validate_aim2_dark_cre_external import IntervalIndex
from verifier.validate_te_cis_innovation import (
    RICE_PILOT_DIR,
    LabeledIntervalIndex,
    _mine_wgd_asymmetric_pairs,
    _scan_gene_exapted_te_cres,
    load_cns_zip_index,
    norm_chr,
)

TASK_DIR = PROJECT_ROOT / "tasks" / "plant-ohnolog-hypothesis-gazing-v3-s3"
TRUTH_DIR = TASK_DIR / "tests" / "hidden_truth"

RICE_RNA_TSV = RICE_PILOT_DIR / "processed" / "multiome_metacell_rna_log2cpm.tsv"
RICE_PLAZA_ID_MAP = RICE_PILOT_DIR / "raw" / "plaza_id_conversion.osa.csv.gz"
RICE_GENES_TSV = RICE_PILOT_DIR / "processed" / "rice_genes_msu7.tsv"
RICE_FASTA = DATA_ROOT / "oryza_sativa" / "reference" / "Oryza_sativa.IRGSP-1.0.dna.toplevel.fa.gz"
RICE_GFF = DATA_ROOT / "oryza_sativa" / "reference" / "Oryza_sativa.IRGSP-1.0.63.gff3.gz"
RICE_EXP_COORDS = (
    PROJECT_ROOT
    / "tasks"
    / "plant-ohnolog-locus-fasta-v5"
    / "tests"
    / "hidden_truth"
    / "oryza_sativa_expanded_500_coords.parquet"
)

GSE128434_TAR = (
    DATA_ROOT
    / "arabidopsis_thaliana"
    / "atac_multi_tissue"
    / "GSE128434_BED_files.tar.gz"
)
SOYBEAN_FASTA = DATA_ROOT / "glycine_max" / "reference" / "Glycine_max.Glycine_max_v2.1.dna.toplevel.fa.gz"
SORGHUM_FASTA = (
    DATA_ROOT
    / "sorghum_bicolor"
    / "reference"
    / "Sorghum_bicolor.Sorghum_bicolor_NCBIv3.dna.toplevel.fa.gz"
)

ATH_DIR = DATA_ROOT / "arabidopsis_thaliana"
ATH_WGD_TSV = ATH_DIR / "processed" / "ath_wgd_ohnologs.tsv"
ATH_TE_BED = ATH_DIR / "te" / "Panda_AT-TEs_annotation_v1.0.bed"
ATH_STARR_NP = ATH_DIR / "starr_seq" / "GSE292465_Agro-STARR-Seq_merged.narrowPeak.gz"
ATH_ATAC_BED = ATH_DIR / "multiome" / "GSM7504010_ATAC_Control1_atac_peaks.bed.gz"
ATH_LOOPS_TXT = ATH_DIR / "chromatin_3d" / "GSM7429885_Col0_3D_loops.FDRfiltered.txt.gz"
ATH_GFF = ATH_DIR / "reference" / "Arabidopsis_thaliana.TAIR10.63.gff3.gz"
ATH_CNS_ZIP = ATH_DIR / "cns" / "conservatoryV10.Athaliana.gff.zip"

ORIG_RING5_COLS = [
    "species",
    "synteny_block_id",
    "copy_a_with_exapted_te",
    "copy_a_chr",
    "copy_a_tss",
    "copy_a_strand",
    "copy_a_n_exapted_te_cres",
    "copy_b_without_exapted_te",
    "copy_b_chr",
    "copy_b_tss",
    "copy_b_strand",
    "copy_b_n_exapted_te_cres",
    "lead_te_chrom",
    "lead_te_te_start_bp",
    "lead_te_te_end_bp",
    "lead_te_te_len_bp",
    "lead_te_superfamily",
    "lead_te_dist_to_tss_bp",
    "lead_te_has_starr",
    "lead_te_has_scatac",
    "lead_te_has_loop3d",
    "lead_te_n_wetlab_modalities",
]


# ---------------------------------------------------------------------------
# Helpers: Exact Sequence-to-Genome Coordinate Recovery
# ---------------------------------------------------------------------------
def _is_high_complexity(s: str) -> bool:
    if "N" in s or len(s) < 60:
        return False
    # Reject simple/tandem repeats via dinucleotide diversity & base balance
    n = len(s)
    if any(s.count(b) > 0.55 * n for b in "ACGT"):
        return False
    dinucs = {s[i : i + 2] for i in range(n - 1)}
    return len(dinucs) >= 10


def _locate_exact_seq(
    seq: str,
    chr_seqs: dict[str, str],
    seed_len: int = 120,
) -> tuple[str, int, int, bool]:
    """Find exact genomic coordinates `(chrom, ws, we, is_revcomp)` for a 30 kb locus sequence.

    Checks exact full-length match on both forward and reverse-complement strands across all
    chromosomes using high-complexity non-N seeds. Raises ValueError if no exact match is found.
    """
    q = seq.upper()
    q_rc = _revcomp(q)
    qlen = len(q)

    # Prefer seeds near TSS (middle of 30 kb locus) where sequence complexity is highest
    offsets = [15000, 14000, 16000, 12000, 18000, 8000, 22000, 3000, 26000]
    for is_rc, target in ((False, q), (True, q_rc)):
        seeds: list[tuple[int, str]] = []
        for off in offsets:
            if off + seed_len <= qlen:
                sd = target[off : off + seed_len]
                if _is_high_complexity(sd):
                    seeds.append((off, sd))
        if not seeds:
            for off in range(0, qlen - seed_len, 250):
                sd = target[off : off + seed_len]
                if _is_high_complexity(sd):
                    seeds.append((off, sd))
                    if len(seeds) >= 5:
                        break
        # Check the first high-complexity seed across all chromosomes first (fast path!)
        for off, sd in seeds[:3]:
            for ch, cseq in chr_seqs.items():
                start_search = 0
                hits = 0
                while hits < 25:
                    pos = cseq.find(sd, start_search)
                    if pos == -1:
                        break
                    hits += 1
                    ws = pos - off
                    we = ws + qlen
                    if ws >= 0 and we <= len(cseq) and cseq[ws:we] == target:
                        return ch, ws, we, is_rc
                    start_search = pos + 1
    raise ValueError(f"Exact {qlen} bp sequence match not found in reference FASTA")


def _load_rice_plaza_id_maps() -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    """Build bidirectional MSU7 <-> RAP-DB maps from `plaza_id_conversion.osa.csv.gz`."""
    rap_to_msu: dict[str, set[str]] = defaultdict(set)
    msu_to_rap: dict[str, set[str]] = defaultdict(set)
    with gzip.open(RICE_PLAZA_ID_MAP, "rt", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if not line or line[0] == "#":
                continue
            p = line.strip().split("\t")
            if len(p) >= 3 and p[1] == "MSU-ID":
                rap = p[0].strip()
                msu_base = p[2].strip().split(".")[0]
                if rap and msu_base:
                    rap_to_msu[rap].add(msu_base)
                    msu_to_rap[msu_base].add(rap)
    return msu_to_rap, rap_to_msu


def _compute_rice_rna_lock_map() -> tuple[dict[str, tuple[float, int]], dict[str, Any]]:
    """Apply exact `_compute_rna_lock_map` breadth/lock logic to Rice 105-metacell RNA TSV."""
    df = pd.read_csv(RICE_RNA_TSV, sep="\t")
    gid_col = "gene_id" if "gene_id" in df.columns else df.columns[0]
    val_cols = [c for c in df.columns if c != gid_col]
    mat = df[val_cols].to_numpy(dtype=np.float64)
    breadth = np.mean(mat > 1.0, axis=1)
    q75 = float(np.quantile(breadth, 0.75))

    msu_to_rap, _ = _load_rice_plaza_id_maps()
    rna_map: dict[str, tuple[float, int]] = {}
    n_rap_aliases = 0
    for g_raw, b in zip(df[gid_col].astype(str), breadth):
        g = g_raw.strip().split(".")[0]
        rec = (float(b), int(b >= q75))
        rna_map[g] = rec
        for rap in msu_to_rap.get(g, ()):
            if rap not in rna_map:
                rna_map[rap] = rec
                n_rap_aliases += 1
    stats = {
        "n_genes_tsv": int(len(df)),
        "n_metacells": int(len(val_cols)),
        "q75_breadth_threshold": round(q75, 6),
        "n_rap_aliases_mapped": int(n_rap_aliases),
        "n_total_keys": int(len(rna_map)),
    }
    return rna_map, stats


def _load_rice_gene_index() -> tuple[
    dict[tuple[str, int], list[tuple[str, str]]],
    dict[tuple[str, int], list[tuple[str, str]]],
]:
    """Index Rice genes by `(chr, tss)` -> `[(gene_id, strand), ...]` for MSU7 & RAP-DB GFF3."""
    msu_by_pos: dict[tuple[str, int], list[tuple[str, str]]] = defaultdict(list)
    rg = pd.read_csv(RICE_GENES_TSV, sep="\t")
    for r in rg.itertuples(index=False):
        msu_by_pos[(norm_chr(r.chr), int(r.tss))].append((str(r.gene_id).strip(), str(r.strand).strip()))

    # Supplement from expanded_500_coords (exact tss used by builder for Chr9-12 loci)
    rexp = pd.read_parquet(RICE_EXP_COORDS)
    for r in rexp.itertuples(index=False):
        key = (norm_chr(r.chr), int(r.tss))
        entry = (str(r.gene_id_raw).strip(), str(r.strand).strip())
        if entry not in msu_by_pos[key]:
            msu_by_pos[key].append(entry)

    rap_by_pos: dict[tuple[str, int], list[tuple[str, str]]] = defaultdict(list)
    valid_chrs = {f"Chr{i}" for i in range(1, 13)}
    with gzip.open(RICE_GFF, "rt", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if not line or line[0] == "#":
                continue
            p = line.split("\t")
            if len(p) < 9 or p[2] != "gene":
                continue
            ch = norm_chr(p[0])
            if ch not in valid_chrs:
                continue
            gid = ""
            for kv in p[8].split(";"):
                if kv.startswith("ID=gene:"):
                    gid = kv[8:].strip()
                    break
            if gid:
                st = p[6].strip()
                tss = int(p[3]) if st == "+" else int(p[4])
                rap_by_pos[(ch, tss)].append((gid, st))
    return msu_by_pos, rap_by_pos


# ---------------------------------------------------------------------------
# Task 1: Restore Rice Ring 2 RNA-Lock Truth
# ---------------------------------------------------------------------------
def upgrade_rice_ring2(
    truth_dfs: dict[str, pd.DataFrame],
    seqs_by_split: dict[str, dict[str, str]],
    loci_by_split: dict[str, pd.DataFrame],
) -> dict[str, Any]:
    print("\n=== [Task 1] Restoring Rice Ring 2 RNA-Lock Truth ===")
    rna_map, rna_stats = _compute_rice_rna_lock_map()
    msu_to_rap, rap_to_msu = _load_rice_plaza_id_maps()
    msu_by_pos, rap_by_pos = _load_rice_gene_index()
    rice_chrs = {f"Chr{i}" for i in range(1, 13)}
    chr_seqs = _load_fasta_dict(RICE_FASTA, rice_chrs)

    before: dict[str, Any] = {}
    after: dict[str, Any] = {}
    seq_matched = 0
    gene_matched = 0
    rna_matched = 0

    for split in ("dev", "private"):
        df = truth_dfs[split]
        seqs = seqs_by_split[split]
        ldf = loci_by_split[split].set_index("locus_id")
        rice_mask = df["species_hidden"] == "oryza_sativa"
        rice_loci = sorted(df.loc[rice_mask, "locus_id"].astype(str).unique())

        b_loci = int(df.loc[rice_mask].groupby("locus_id")["has_rna_lock_truth"].max().sum())
        b_zones = {str(k): int(v) for k, v in df.loc[rice_mask, "dosage_zone"].value_counts().to_dict().items()}
        before[split] = {"n_loci_total": len(rice_loci), "n_loci_with_rna_lock": b_loci, "dosage_zone_rows": b_zones}

        for lid in rice_loci:
            ch, ws, we, is_rc = _locate_exact_seq(seqs[lid], chr_seqs)
            seq_matched += 1
            tss_rel = int(ldf.loc[lid, "tss_rel_bp"])
            strand = str(ldf.loc[lid, "strand"])
            tss = (we - tss_rel) if is_rc else (ws + tss_rel)

            # Match exact real gene ID (prefer strand match at exact TSS)
            candidates: list[str] = []
            for source_idx in (msu_by_pos, rap_by_pos):
                hits = source_idx.get((ch, tss), [])
                strand_hits = [g for g, st in hits if st == strand]
                candidates.extend(strand_hits if strand_hits else [g for g, _ in hits])
            # Slight +/- 1 bp guard if needed (never fabricate)
            if not candidates:
                for off in (-1, 1):
                    for source_idx in (msu_by_pos, rap_by_pos):
                        for g, st in source_idx.get((ch, tss + off), []):
                            if st == strand:
                                candidates.append(g)

            if candidates:
                gene_matched += 1
            # Resolve through MSU7 / RAP-DB aliases into real RNA lock map
            rna_hit: tuple[float, int] | None = None
            resolved_id: str | None = None
            for gid in candidates:
                if gid in rna_map:
                    rna_hit = rna_map[gid]
                    resolved_id = gid
                    break
                for alias in msu_to_rap.get(gid, set()) | rap_to_msu.get(gid, set()):
                    if alias in rna_map:
                        rna_hit = rna_map[alias]
                        resolved_id = alias
                        break
                if rna_hit is not None:
                    break

            m_lid = df["locus_id"] == lid
            if rna_hit is not None:
                breadth, locked = rna_hit
                rna_matched += 1
                df.loc[m_lid, "has_rna_lock_truth"] = 1
                df.loc[m_lid, "locus_rna_breadth"] = float(breadth)
                df.loc[m_lid, "is_locked_zone"] = int(locked)
                df.loc[m_lid, "dosage_zone"] = "LOCKED" if locked == 1 else "RELAXED"
            else:
                df.loc[m_lid, "has_rna_lock_truth"] = 0
                df.loc[m_lid, "locus_rna_breadth"] = 0.5
                df.loc[m_lid, "is_locked_zone"] = 0
                df.loc[m_lid, "dosage_zone"] = "UNKNOWN"

        a_loci = int(df.loc[rice_mask].groupby("locus_id")["has_rna_lock_truth"].max().sum())
        a_zones = {str(k): int(v) for k, v in df.loc[rice_mask, "dosage_zone"].value_counts().to_dict().items()}
        a_locus_zones = {
            str(k): int(v)
            for k, v in df.loc[rice_mask].groupby("locus_id")["dosage_zone"].first().value_counts().to_dict().items()
        }
        after[split] = {
            "n_loci_total": len(rice_loci),
            "n_loci_with_rna_lock": a_loci,
            "dosage_zone_rows": a_zones,
            "dosage_zone_loci": a_locus_zones,
        }
        print(
            f"  {split}: Rice RNA-lock loci {b_loci} -> {a_loci}/{len(rice_loci)} | "
            f"loci zones={a_locus_zones} | row zones={a_zones}"
        )

    assert seq_matched == 100, f"Expected 100/100 Rice exact seq matches, got {seq_matched}"
    assert gene_matched == 100, f"Expected 100/100 Rice gene TSS matches, got {gene_matched}"
    assert rna_matched > 0, "Expected >0 Rice loci with real RNA-lock coverage"
    return {
        "rna_stats": rna_stats,
        "seq_matched": seq_matched,
        "gene_matched": gene_matched,
        "rna_matched": rna_matched,
        "before": before,
        "after": after,
    }


# ---------------------------------------------------------------------------
# Task 2: Wire Real Local Soybean & Sorghum ATAC into Ring 1/3 Truth
# ---------------------------------------------------------------------------
def _load_tar_atac_index(tar_path: Path, member_name: str, valid_chrs: set[str]) -> tuple[IntervalIndex, int]:
    idx = IntervalIndex()
    n_raw = 0
    with tarfile.open(tar_path, "r:gz") as tf:
        f = tf.extractfile(member_name)
        if f is None:
            raise FileNotFoundError(f"{member_name} not found in {tar_path}")
        with gzip.open(f, "rt", errors="ignore") as gz:
            for line in gz:
                if not line.strip() or line.startswith("#"):
                    continue
                p = line.split("\t")
                if len(p) < 3 or not p[1].isdigit() or not p[2].isdigit():
                    continue
                ch = _norm_chr_any(p[0])
                if ch not in valid_chrs:
                    continue
                idx.add(ch, int(p[1]), int(p[2]))
                n_raw += 1
    idx.build(merge=True)
    return idx, n_raw


def upgrade_soybean_sorghum_atac(
    truth_dfs: dict[str, pd.DataFrame],
    seqs_by_split: dict[str, dict[str, str]],
) -> dict[str, Any]:
    print("\n=== [Task 2] Wiring Real Soybean & Sorghum ATAC (GSE128434) into Ring 1/3 Truth ===")
    specs = [
        (
            "glycine_max",
            "Soybean_10days_leaf_ACRs.bed.gz",
            SOYBEAN_FASTA,
            {f"Chr{i}" for i in range(1, 21)},
        ),
        (
            "sorghum_bicolor",
            "Sorghum_7days_leaf_ACRs.bed.gz",
            SORGHUM_FASTA,
            {f"Chr{i}" for i in range(1, 11)},
        ),
    ]
    summary: dict[str, Any] = {}
    for sp, member_name, fasta_gz, valid_chrs in specs:
        atac_idx, n_peaks = _load_tar_atac_index(GSE128434_TAR, member_name, valid_chrs)
        chr_seqs = _load_fasta_dict(fasta_gz, valid_chrs)
        n_seq_ok = 0
        sp_stats: dict[str, Any] = {"source_member": member_name, "n_peaks_chr_filtered": n_peaks}

        for split in ("dev", "private"):
            df = truth_dfs[split]
            seqs = seqs_by_split[split]
            mask = df["species_hidden"] == sp
            loci = sorted(df.loc[mask, "locus_id"].astype(str).unique())

            b_open = int((df.loc[mask, "is_open_in_atac"] == 1).sum())
            b_dark = int((df.loc[mask, "is_dark_cre"] == 1).sum())
            b_loci_open = int(df.loc[mask].groupby("locus_id")["is_open_in_atac"].max().sum())

            coord_map: dict[str, tuple[str, int, int, bool]] = {}
            for lid in loci:
                coord_map[lid] = _locate_exact_seq(seqs[lid], chr_seqs)
                n_seq_ok += 1

            idxs = df.index[mask].tolist()
            new_open = np.zeros(len(idxs), dtype=np.int64)
            new_dark = np.zeros(len(idxs), dtype=np.int64)
            for k, ridx in enumerate(idxs):
                lid = str(df.at[ridx, "locus_id"])
                rs = int(df.at[ridx, "rel_start_bp"])
                re_ = int(df.at[ridx, "rel_end_bp"])
                has_cns = int(df.at[ridx, "has_cns"])
                ch, ws, we, is_rc = coord_map[lid]
                if is_rc:
                    gs, ge = we - re_, we - rs
                else:
                    gs, ge = ws + rs, ws + re_
                ha = int(atac_idx.overlaps(ch, gs, ge))
                new_open[k] = ha
                new_dark[k] = int(has_cns == 1 and ha == 0)

            df.loc[idxs, "is_open_in_atac"] = new_open
            df.loc[idxs, "is_open_in_multi_atac"] = new_open
            df.loc[idxs, "is_dark_cre"] = new_dark

            a_open = int((df.loc[mask, "is_open_in_atac"] == 1).sum())
            a_dark = int((df.loc[mask, "is_dark_cre"] == 1).sum())
            a_loci_open = int(df.loc[mask].groupby("locus_id")["is_open_in_atac"].max().sum())
            sp_stats[split] = {
                "n_loci": len(loci),
                "n_intervals": int(mask.sum()),
                "open_intervals_before": b_open,
                "open_intervals_after": a_open,
                "open_loci_before": b_loci_open,
                "open_loci_after": a_loci_open,
                "dark_cre_before": b_dark,
                "dark_cre_after": a_dark,
            }
            print(
                f"  {sp} {split}: ATAC open intervals {b_open} -> {a_open}/{int(mask.sum())} "
                f"(loci {b_loci_open} -> {a_loci_open}/{len(loci)}) | dark_cre {b_dark} -> {a_dark}"
            )

        assert n_seq_ok == 100, f"Expected 100/100 exact seq matches for {sp}, got {n_seq_ok}"
        sp_stats["seq_matched"] = n_seq_ok
        summary[sp] = sp_stats
    return summary


# ---------------------------------------------------------------------------
# Task 3: Add Real Dicot (Arabidopsis) Asymmetric WGD+TE Pairs to Ring 5
# ---------------------------------------------------------------------------
def _classify_panda_te_superfamily(cls_order: str, super_fam: str) -> str:
    """Map Panda_AT-TEs Order/Superfamily columns to clean TE superfamily label."""
    o = cls_order.strip().lower()
    sf = super_fam.strip().lower()
    if o == "ltr":
        if "gypsy" in sf:
            return "LTR/Gypsy"
        if "copia" in sf:
            return "LTR/Copia"
        return "LTR/other"
    if o == "rc" or "helitron" in sf:
        return "DNA/Helitron"
    if o == "dna":
        return "DNA/TIR"
    if o in ("line", "sine") or "rathe" in o:
        return "LINE/SINE"
    return "TE/other"


def _load_arabidopsis_assets() -> tuple[
    list[tuple[str, str, str]],
    dict[str, tuple[str, int, str]],
    LabeledIntervalIndex,
    IntervalIndex,
    dict[str, IntervalIndex],
]:
    valid_chrs = {f"Chr{i}" for i in range(1, 6)}

    # 1. Protein-coding gene TSS from TAIR10 GFF3
    gene_coords: dict[str, tuple[str, int, str]] = {}
    with gzip.open(ATH_GFF, "rt", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if not line or line[0] == "#":
                continue
            p = line.split("\t")
            if len(p) < 9 or p[2] != "gene" or "biotype=protein_coding" not in p[8]:
                continue
            ch = norm_chr(p[0])
            if ch not in valid_chrs:
                continue
            gid = ""
            for kv in p[8].split(";"):
                if kv.startswith("ID=gene:"):
                    gid = kv[8:].strip()
                    break
            if gid:
                st = p[6].strip()
                tss = int(p[3]) if st == "+" else int(p[4])
                gene_coords[gid] = (ch, tss, st)

    # 2. WGD ohnolog pairs
    wgd_df = pd.read_csv(ATH_WGD_TSV, sep="\t")
    pairs = [
        (str(r.gene_a).strip(), str(r.gene_b).strip(), str(r.multiplicon_id).strip())
        for r in wgd_df.itertuples(index=False)
    ]

    # 3. Panda AT-TEs (>= 50 bp)
    te_idx = LabeledIntervalIndex()
    with open(ATH_TE_BED, "r", encoding="utf-8", errors="ignore") as fh:
        header = fh.readline()  # skip header if present
        if header and header.split("\t")[0].startswith("Chr") and header.split("\t")[1].isdigit():
            p = header.strip().split("\t")
            ch = norm_chr(p[0])
            s, e = int(p[1]), int(p[2])
            if ch in valid_chrs and e - s >= 50:
                te_idx.add(ch, s, e, _classify_panda_te_superfamily(p[8], p[7]))
        for line in fh:
            p = line.strip().split("\t")
            if len(p) < 9:
                continue
            ch = norm_chr(p[0])
            if ch not in valid_chrs:
                continue
            try:
                s, e = int(p[1]), int(p[2])
            except ValueError:
                continue
            if e - s < 50:
                continue
            te_idx.add(ch, s, e, _classify_panda_te_superfamily(p[8], p[7]))
    te_idx.build()

    # 4. Conservatory v10 CNS index (to keep exapted TE-CRE strictly non-CNS!)
    cns_idx = load_cns_zip_index(ATH_CNS_ZIP, valid_chrs=valid_chrs)

    # 5. Wet-lab tracks: Agro-STARR-seq + ATAC + Col-0 3D loops (PET >= 3, dist <= 200 kb)
    starr = IntervalIndex()
    with gzip.open(ATH_STARR_NP, "rt", errors="ignore") as fh:
        for line in fh:
            if not line.strip() or line.startswith("#"):
                continue
            p = line.split("\t")
            if len(p) < 3 or not p[1].isdigit():
                continue
            ch = norm_chr(p[0])
            if ch in valid_chrs:
                starr.add(ch, int(p[1]), int(p[2]))
    starr.build(merge=True)

    atac = IntervalIndex()
    with gzip.open(ATH_ATAC_BED, "rt", errors="ignore") as fh:
        for line in fh:
            if not line.strip() or line.startswith("#"):
                continue
            p = line.split("\t")
            if len(p) < 3 or not p[1].isdigit():
                continue
            ch = norm_chr(p[0])
            if ch in valid_chrs:
                atac.add(ch, int(p[1]), int(p[2]))
    atac.build(merge=True)

    loops = IntervalIndex()
    with gzip.open(ATH_LOOPS_TXT, "rt", errors="ignore") as fh:
        for line in fh:
            if not line.strip() or line.startswith("#"):
                continue
            p = line.split("\t")
            if len(p) < 7 or not p[1].isdigit():
                continue
            c1, c2 = norm_chr(p[0]), norm_chr(p[3])
            if c1 != c2 or c1 not in valid_chrs:
                continue
            try:
                s1, e1, s2, e2, pet = int(p[1]), int(p[2]), int(p[4]), int(p[5]), int(float(p[6]))
            except ValueError:
                continue
            if pet < 3 or abs(((s1 + e1) // 2) - ((s2 + e2) // 2)) > 200_000:
                continue
            loops.add(c1, s1, e1)
            loops.add(c2, s2, e2)
    loops.build(merge=True)

    return pairs, gene_coords, te_idx, cns_idx, {"starr": starr, "scatac": atac, "loop3d": loops}


def upgrade_ring5_arabidopsis() -> dict[str, Any]:
    print("\n=== [Task 3] Adding Real Dicot (Arabidopsis) Asymmetric WGD+TE Pairs to Ring 5 ===")
    ring5_path = TRUTH_DIR / "ring5_wgd_te_pairs.parquet"
    existing = pd.read_parquet(ring5_path)
    before_counts = {str(k): int(v) for k, v in existing["species"].value_counts().to_dict().items()}

    # Strictly idempotent: retain original non-Arabidopsis monocot rows only, preserve all 22 columns
    assert set(ORIG_RING5_COLS).issubset(existing.columns), "Missing original Ring 5 columns!"
    base_df = existing[existing["species"] != "arabidopsis_thaliana"][ORIG_RING5_COLS].copy()

    pairs, gene_coords, te_idx, cns_idx, wetlab = _load_arabidopsis_assets()
    pair_genes = {g for a, b, _ in pairs for g in (a, b) if g in gene_coords}
    sub_coords = {g: gene_coords[g] for g in pair_genes}
    ex_map = _scan_gene_exapted_te_cres(sub_coords, te_idx, cns_idx, wetlab)
    ath_res = _mine_wgd_asymmetric_pairs("arabidopsis_thaliana", pairs, sub_coords, ex_map, top_k=len(pairs) + 10)

    ath_rows: list[dict[str, Any]] = []
    for c in ath_res["top_asymmetric_cases"]:
        flat = {k: v for k, v in c.items() if k != "lead_exapted_te_cre"}
        for tk, tv in c["lead_exapted_te_cre"].items():
            flat[f"lead_te_{tk}"] = tv
        ath_rows.append(flat)
    ath_df = pd.DataFrame(ath_rows)[ORIG_RING5_COLS].copy()

    merged = pd.concat([base_df, ath_df], ignore_index=True)
    merged["clade"] = np.where(merged["species"] == "arabidopsis_thaliana", "dicot", "monocot")

    # Sanity checks: zero duplicates, all 22 original columns intact
    dup_keys = merged.duplicated(subset=["species", "copy_a_with_exapted_te", "copy_b_without_exapted_te"]).sum()
    assert int(dup_keys) == 0, f"Found {dup_keys} duplicate WGD+TE pairs in Ring 5!"
    assert list(merged.columns[: len(ORIG_RING5_COLS)]) == ORIG_RING5_COLS

    merged.to_parquet(ring5_path, index=False)

    after_counts = {str(k): int(v) for k, v in merged["species"].value_counts().to_dict().items()}
    clade_counts = {str(k): int(v) for k, v in merged["clade"].value_counts().to_dict().items()}
    total = len(merged)
    after_pcts = {k: round(100.0 * v / total, 2) for k, v in after_counts.items()}
    clade_pcts = {k: round(100.0 * v / total, 2) for k, v in clade_counts.items()}

    print(
        f"  Arabidopsis WGD pairs evaluated={ath_res['n_unique_wgd_ohnolog_pairs_evaluated']} | "
        f"symmetric_zero={ath_res['symmetric_zero_pairs']} | "
        f"both_active={ath_res['symmetric_both_active_pairs']} | "
        f"asymmetric={ath_res['asymmetric_te_innovation_pairs']} ({ath_res['asymmetric_pct']}%) | "
        f"strict(STARR or >=2 mod)={ath_res['asymmetric_strict_multimodal_or_starr_pairs']}"
    )
    print(f"  Ring 5 before: {before_counts} (total={len(existing)})")
    print(f"  Ring 5 after : {after_counts} {after_pcts} | clade={clade_counts} {clade_pcts} (total={total})")
    return {
        "before_counts": before_counts,
        "after_counts": after_counts,
        "after_pcts": after_pcts,
        "clade_counts": clade_counts,
        "clade_pcts": clade_pcts,
        "total_pairs": total,
        "arabidopsis_mining": {
            "n_unique_wgd_ohnolog_pairs_evaluated": ath_res["n_unique_wgd_ohnolog_pairs_evaluated"],
            "symmetric_zero_pairs": ath_res["symmetric_zero_pairs"],
            "symmetric_both_active_pairs": ath_res["symmetric_both_active_pairs"],
            "asymmetric_te_innovation_pairs": ath_res["asymmetric_te_innovation_pairs"],
            "asymmetric_pct": ath_res["asymmetric_pct"],
            "asymmetric_strict_multimodal_or_starr_pairs": ath_res["asymmetric_strict_multimodal_or_starr_pairs"],
        },
        "arabidopsis_tracks": {
            "n_gene_coords": len(gene_coords),
            "n_te_intervals_ge50bp": te_idx.n_intervals,
            "n_starr_merged": sum(len(v) for v in wetlab["starr"].by_chr.values()),
            "n_atac_merged": sum(len(v) for v in wetlab["scatac"].by_chr.values()),
            "n_loop3d_anchors_merged": sum(len(v) for v in wetlab["loop3d"].by_chr.values()),
            "n_cns_merged": sum(len(v) for v in cns_idx.by_chr.values()),
        },
    }


def _summarize_all_species_ring2(truth_dfs: dict[str, pd.DataFrame]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for split, df in truth_dfs.items():
        per_sp: dict[str, Any] = {}
        for sp, grp in df.groupby("species_hidden"):
            loc_df = grp.groupby("locus_id").agg(
                has_rna=("has_rna_lock_truth", "max"),
                dosage_zone=("dosage_zone", "first"),
                open_atac=("is_open_in_atac", "max"),
            )
            per_sp[str(sp)] = {
                "n_loci": int(len(loc_df)),
                "n_rna_lock_loci": int(loc_df["has_rna"].sum()),
                "n_open_atac_loci": int(loc_df["open_atac"].sum()),
                "locus_zones": {str(k): int(v) for k, v in loc_df["dosage_zone"].value_counts().to_dict().items()},
                "row_zones": {str(k): int(v) for k, v in grp["dosage_zone"].value_counts().to_dict().items()},
                "row_open_atac": int((grp["is_open_in_atac"] == 1).sum()),
                "row_dark_cre": int((grp["is_dark_cre"] == 1).sum()),
                "row_total": int(len(grp)),
            }
        out[split] = per_sp
    return out


def main() -> None:
    print("=== Aim 4 v3 (Season 3 · v8) Ring 2/5 & ATAC De-Bias Upgrade ===")
    truth_dfs = {
        "dev": pd.read_parquet(TRUTH_DIR / "dev_gazing_5ring_truth.parquet"),
        "private": pd.read_parquet(TRUTH_DIR / "private_gazing_5ring_truth.parquet"),
    }
    seqs_by_split = {
        "dev": read_fasta(TASK_DIR / "tests" / "dev_blind" / "gazing_sequences.fa"),
        "private": read_fasta(TASK_DIR / "tests" / "private_blind" / "gazing_sequences.fa"),
    }
    loci_by_split = {
        "dev": pd.read_parquet(TASK_DIR / "tests" / "dev_blind" / "gazing_loci.parquet"),
        "private": pd.read_parquet(TASK_DIR / "tests" / "private_blind" / "gazing_loci.parquet"),
    }

    t1 = upgrade_rice_ring2(truth_dfs, seqs_by_split, loci_by_split)
    t2 = upgrade_soybean_sorghum_atac(truth_dfs, seqs_by_split)
    t3 = upgrade_ring5_arabidopsis()

    # Persist updated gazing truth parquets
    for split in ("dev", "private"):
        truth_dfs[split].to_parquet(TRUTH_DIR / f"{split}_gazing_5ring_truth.parquet", index=False)

    per_species_summary = _summarize_all_species_ring2(truth_dfs)
    report = {
        "task1_rice_ring2": t1,
        "task2_soybean_sorghum_atac": t2,
        "task3_ring5_arabidopsis": t3,
        "post_upgrade_per_species": per_species_summary,
    }
    print("\n=== SUMMARY JSON ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
