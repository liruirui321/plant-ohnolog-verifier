#!/usr/bin/env python3
"""Idempotent Aim 4 v3 (Season 3 · v9) Dual-Clade Ring 5 Integration Script.

Adds 100 real, genome-verified, held-out *Arabidopsis thaliana* Ring 5 loci
(50 to `dev_blind` + 50 to `private_blind`), expanding Aim 4 gazing from:
  - 300 -> 350 loci per split (600 -> 700 total blind loci)
  - 6 -> 7 species per split (3 monocot + 4 dicot)

Guarantees (100% real data, zero fabrication):
  1. Strict zero overlap with `environment/data/train/`:
     - Recovers exact TAIR10 coordinates of all 100 Arabidopsis train loci (Chr4/Chr5)
       via 100% verbatim 30,000 bp sequence match.
     - Excludes any candidate gene whose ID (or ohnolog partner `copy_b`) falls inside
       ANY train 30 kb window, AND excludes any candidate whose 30 kb window overlaps
       ANY train 30 kb window, AND checks zero SHA-256 sequence hash overlap.
  2. Strict zero overlap between `dev` and `private` (0 gene ID, 0 genomic window,
     0 sequence hash overlap).
  3. Real Ring 5 + Ring 1/2/3 annotations using the exact same extraction rules as
     `build_aim4_s3_benchmark.py` and `upgrade_aim4_s3_v8_debias.py`:
     - `ring5_wgd_te_pairs.parquet` (real asymmetric WGD+TE pairs, prioritized by
       number of wet-lab modalities + Agro-STARR-seq + exapted TE-CRE count)
     - `Panda_AT-TEs_annotation_v1.0.bed` (TE >= 50 bp)
     - `GSE292465_Agro-STARR-Seq_merged.narrowPeak.gz` (STARR-seq)
     - `GSM7504010_ATAC_Control1_atac_peaks.bed.gz` (scATAC)
     - `GSM7429885_Col0_3D_loops.FDRfiltered.txt.gz` (3D loops, PET >= 3, dist <= 200 kb)
     - `conservatoryV10.Athaliana.gff.zip` (CNS with species count; excluded from exapted TE-CRE)
     - `ath_metacell_rna_log2cpm.tsv` (50 metacells; exact `_compute_rna_lock_map` q75 rule)
     - `Arabidopsis_thaliana.TAIR10.dna.toplevel.fa.gz` & `TAIR10.63.gff3.gz` (exact 30 kb
       `[TSS - 15000, TSS + 15000)` window convention matching existing species)
  4. Strictly anonymized blind IDs (`GAZED_0301..0350`, `GAZEP_0301..0350`); zero species
     names or leakage columns in blind parquets/FASTAs.
  5. Strictly idempotent: strips any previously appended `arabidopsis_thaliana` loci before
     re-inserting, so re-running produces identical 350-locus splits with zero duplication.
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_generator.build_aim4_s3_benchmark import (
    LOCUS_HALF_BP,
    LOCUS_LEN_BP,
    _build_exon_interval_index,
    _extract_locus_record,
    _load_cns_with_species_count,
    _load_fasta_dict,
    _load_gff_genes_and_exons,
)
from data_generator.build_cre_crispr_tier2_v1 import DATA_ROOT
from data_generator.build_hypothesis_gazing_v1 import read_fasta, write_fasta
from data_generator.upgrade_aim4_s3_v8_debias import (
    ATH_CNS_ZIP,
    ATH_DIR,
    ATH_GFF,
    _load_arabidopsis_assets,
    _locate_exact_seq,
)

TASK_DIR = PROJECT_ROOT / "tasks" / "plant-ohnolog-hypothesis-gazing-v3-s3"
TRAIN_DIR = TASK_DIR / "environment" / "data" / "train"
TRUTH_DIR = TASK_DIR / "tests" / "hidden_truth"
V5_ATH_BLIND = (
    PROJECT_ROOT
    / "tasks"
    / "plant-ohnolog-locus-fasta-v5"
    / "tests"
    / "blind_data"
    / "arabidopsis_thaliana"
)

ATH_FASTA = ATH_DIR / "reference" / "Arabidopsis_thaliana.TAIR10.dna.toplevel.fa.gz"
ATH_RNA_TSV = ATH_DIR / "processed" / "ath_metacell_rna_log2cpm.tsv"
ATH_VALID_CHRS = {f"Chr{i}" for i in range(1, 6)}
TARGET_PER_SPLIT = 50
TARGET_TOTAL = 2 * TARGET_PER_SPLIT

FORBIDDEN_BLIND_COLS = {
    "species", "species_hidden", "locus", "locus_name", "locus_hidden",
    "gene_id", "gene_id_hidden", "gene_symbol", "allele_name", "allele_name_hidden",
    "dosage_zone", "abs_effect", "signed_effect", "is_functional",
    "is_key_functional_element", "source_doi", "source_doi_hidden", "trait_name", "trait_hidden",
}


def _seq_hash(seq: str) -> str:
    return hashlib.sha256(seq.upper().encode("ascii")).hexdigest()[:24]


def _intervals_overlap(s1: int, e1: int, s2: int, e2: int) -> bool:
    return max(s1, s2) < min(e1, e2)


def _compute_ath_rna_lock_map() -> tuple[dict[str, tuple[float, int]], dict[str, Any]]:
    """Apply exact `_compute_rna_lock_map` breadth/lock rule to Arabidopsis 50-metacell RNA TSV."""
    df = pd.read_csv(ATH_RNA_TSV, sep="\t")
    gid_col = "gene_id" if "gene_id" in df.columns else df.columns[0]
    val_cols = [c for c in df.columns if c != gid_col]
    mat = df[val_cols].to_numpy(dtype=np.float64)
    breadth = np.mean(mat > 1.0, axis=1)
    q75 = float(np.quantile(breadth, 0.75))

    rna_map: dict[str, tuple[float, int]] = {}
    for g_raw, b in zip(df[gid_col].astype(str), breadth):
        g = g_raw.strip().split(".")[0]
        rna_map[g] = (float(b), int(b >= q75))

    return rna_map, {
        "n_genes_tsv": int(len(df)),
        "n_metacells": int(len(val_cols)),
        "q75_breadth_threshold": round(q75, 6),
        "locked_frac": round(float(np.mean(breadth >= q75)), 4),
    }


def _recover_train_ath_exclusions(
    chr_seqs: dict[str, str],
    gene_coords: dict[str, tuple[str, int, str]],
) -> tuple[set[str], dict[str, list[tuple[int, int]]], set[str], set[str]]:
    """Recover exact genomic windows & overlapping genes for all 100 Arabidopsis train loci."""
    train_seqs = read_fasta(TRAIN_DIR / "gazing_sequences.fa")
    train_hashes = {_seq_hash(s) for s in train_seqs.values()}

    v5_seqs = read_fasta(V5_ATH_BLIND / "locus_sequences.fa")
    v5_hashes = {_seq_hash(s) for s in v5_seqs.values()}
    assert v5_hashes.issubset(train_hashes), "Expected all 100 v5_ath sequences in S3 train set!"

    train_intervals: dict[str, list[tuple[int, int]]] = defaultdict(list)
    center_genes: set[str] = set()
    window_genes: set[str] = set()

    # Index genes by chromosome for fast window overlap scan
    genes_by_chr: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for gid, (ch, tss, _st) in gene_coords.items():
        genes_by_chr[ch].append((int(tss), gid))

    for lid, seq in v5_seqs.items():
        ch, ws, we, _is_rc = _locate_exact_seq(seq, chr_seqs)
        train_intervals[ch].append((ws, we))
        mid = ws + LOCUS_HALF_BP
        for tss, gid in genes_by_chr[ch]:
            if ws <= tss < we:
                window_genes.add(gid)
                if abs(tss - mid) <= 1:
                    center_genes.add(gid)

    n_train_ath = sum(len(v) for v in train_intervals.values())
    assert n_train_ath == 100, f"Expected 100 Arabidopsis train loci, got {n_train_ath}"
    print(
        f"  Train exclusion audit: {n_train_ath}/100 Arabidopsis train loci located verbatim "
        f"(chrs={dict((k, len(v)) for k, v in sorted(train_intervals.items()))}, "
        f"center_genes={len(center_genes)}, window_genes={len(window_genes)})"
    )
    return train_hashes, dict(train_intervals), center_genes, window_genes


def _load_clean_base_splits() -> dict[str, dict[str, Any]]:
    """Load existing dev/private splits and strip any prior `arabidopsis_thaliana` additions."""
    out: dict[str, dict[str, Any]] = {}
    for split in ("dev", "private"):
        blind_dir = TASK_DIR / "tests" / f"{split}_blind"
        truth_path = TRUTH_DIR / f"{split}_gazing_5ring_truth.parquet"
        truth_df = pd.read_parquet(truth_path)
        loci_df = pd.read_parquet(blind_dir / "gazing_loci.parquet")
        exons_df = pd.read_parquet(blind_dir / "gazing_exons.parquet")
        seqs = read_fasta(blind_dir / "gazing_sequences.fa")

        ath_lids = set(
            truth_df.loc[truth_df["species_hidden"] == "arabidopsis_thaliana", "locus_id"].astype(str)
        )
        if ath_lids:
            print(f"  Idempotency cleanup ({split}): removing {len(ath_lids)} existing arabidopsis_thaliana loci")
            truth_df = truth_df[~truth_df["locus_id"].astype(str).isin(ath_lids)].copy()
            loci_df = loci_df[~loci_df["locus_id"].astype(str).isin(ath_lids)].copy()
            exons_df = exons_df[~exons_df["locus_id"].astype(str).isin(ath_lids)].copy()
            seqs = {k: v for k, v in seqs.items() if k not in ath_lids}

        n_loci = len(loci_df)
        n_sp = int(truth_df["species_hidden"].nunique())
        assert n_loci == 300, f"Expected 300 base loci in {split}, got {n_loci}"
        assert n_sp == 6, f"Expected 6 base species in {split}, got {n_sp}"
        assert set(loci_df["locus_id"].astype(str)) == set(seqs.keys())
        assert set(truth_df["locus_id"].astype(str)) == set(seqs.keys())

        out[split] = {
            "truth_df": truth_df,
            "loci_df": loci_df,
            "exons_df": exons_df,
            "seqs": seqs,
            "truth_cols": list(truth_df.columns),
        }
    return out


def _select_100_ath_ring5_loci(
    ring5_df: pd.DataFrame,
    chr_seqs: dict[str, str],
    exon_idx: Any,
    cns_by_chr: dict[str, list[tuple[int, int, int]]],
    te_idx: Any,
    wetlab: dict[str, Any],
    rna_map: dict[str, tuple[float, int]],
    train_hashes: set[str],
    train_intervals: dict[str, list[tuple[int, int]]],
    train_window_genes: set[str],
    existing_hashes: set[str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Select 100 disjoint, held-out real Arabidopsis Ring 5 loci with exapted TE-CRE truth."""
    ath_r5 = ring5_df[ring5_df["species"] == "arabidopsis_thaliana"].copy()
    assert len(ath_r5) > 0, "No Arabidopsis rows found in ring5_wgd_te_pairs.parquet!"

    # Prioritize multi-modal Wet-Lab Ring 5 evidence + STARR-seq + richest exapted TE-CRE loci
    # Prefer Chr1-Chr3 first (completely separate chromosomes from Chr4/Chr5 train loci)
    ath_r5["_chr_pref"] = np.where(ath_r5["copy_a_chr"].isin(["Chr1", "Chr2", "Chr3"]), 0, 1)
    ath_r5 = ath_r5.sort_values(
        by=[
            "_chr_pref",
            "lead_te_n_wetlab_modalities",
            "lead_te_has_starr",
            "copy_a_n_exapted_te_cres",
            "copy_a_with_exapted_te",
        ],
        ascending=[True, False, False, False, True],
    )

    selected: list[dict[str, Any]] = []
    seen_copy_a: set[str] = set()
    used_intervals: dict[str, list[tuple[int, int]]] = defaultdict(list)
    seen_hashes: set[str] = set(train_hashes) | set(existing_hashes)

    skipped_train_gene = 0
    skipped_train_win = 0
    skipped_overlap = 0
    skipped_no_exapted = 0
    skipped_hash = 0
    skipped_no_rna = 0

    for row in ath_r5.itertuples(index=False):
        if len(selected) >= TARGET_TOTAL:
            break
        gid_a = str(row.copy_a_with_exapted_te).strip()
        gid_b = str(row.copy_b_without_exapted_te).strip()
        if gid_a in seen_copy_a:
            continue
        if gid_a in train_window_genes or gid_b in train_window_genes:
            skipped_train_gene += 1
            continue

        ch = str(row.copy_a_chr).strip()
        if ch not in chr_seqs:
            continue
        tss = int(row.copy_a_tss)
        st = str(row.copy_a_strand).strip()
        ws, we = tss - LOCUS_HALF_BP, tss + LOCUS_HALF_BP

        if any(_intervals_overlap(ws, we, ts, te) for ts, te in train_intervals.get(ch, ())):
            skipped_train_win += 1
            continue
        if any(_intervals_overlap(ws, we, us, ue) for us, ue in used_intervals[ch]):
            skipped_overlap += 1
            continue

        rec = _extract_locus_record(
            "arabidopsis_thaliana",
            gid_a,
            ch,
            tss,
            st,
            chr_seqs[ch],
            exon_idx,
            cns_by_chr,
            te_idx=te_idx,
            wetlab=wetlab,
            rna_lock_map=rna_map,
            is_asym_wgd_te=1,
        )
        if rec is None or rec["n_exapted"] < 1:
            skipped_no_exapted += 1
            continue
        if rec["has_rna_lock_truth"] != 1:
            skipped_no_rna += 1
            continue

        h = _seq_hash(rec["seq"])
        if h in seen_hashes:
            skipped_hash += 1
            continue

        rec["win_start"] = ws
        rec["win_end"] = we
        rec["copy_b_gene_id"] = gid_b
        rec["lead_te_n_wetlab_modalities"] = int(row.lead_te_n_wetlab_modalities)
        rec["lead_te_has_starr"] = int(row.lead_te_has_starr)
        rec["seq_hash"] = h

        seen_copy_a.add(gid_a)
        seen_hashes.add(h)
        used_intervals[ch].append((ws, we))
        selected.append(rec)

    assert len(selected) == TARGET_TOTAL, f"Expected {TARGET_TOTAL} Arabidopsis loci, got {len(selected)}"
    stats = {
        "candidates_in_ring5": int(len(ath_r5)),
        "selected": len(selected),
        "skipped_train_gene": skipped_train_gene,
        "skipped_train_window": skipped_train_win,
        "skipped_internal_overlap": skipped_overlap,
        "skipped_no_exapted_after_mask": skipped_no_exapted,
        "skipped_no_rna": skipped_no_rna,
        "skipped_hash_dup": skipped_hash,
        "chr_counts": {str(k): int(v) for k, v in pd.Series([r["chrom"] for r in selected]).value_counts().sort_index().to_dict().items()},
        "n_lead_3mod": sum(1 for r in selected if r["lead_te_n_wetlab_modalities"] == 3),
        "n_lead_2mod": sum(1 for r in selected if r["lead_te_n_wetlab_modalities"] == 2),
        "n_lead_1mod": sum(1 for r in selected if r["lead_te_n_wetlab_modalities"] == 1),
        "n_lead_starr": sum(1 for r in selected if r["lead_te_has_starr"] == 1),
    }
    return selected, stats


def _stratified_split_dev_private(selected: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically split 100 Arabidopsis loci 50/50 balancing lock status & modality richness."""
    rng = np.random.default_rng(20261209)
    locked = [r for r in selected if r["is_locked_zone"] == 1]
    relaxed = [r for r in selected if r["is_locked_zone"] == 0]
    rng.shuffle(locked)
    rng.shuffle(relaxed)

    # Sort gently by modality count so alternating assignment balances 3-mod/2-mod/STARR evenly
    locked.sort(key=lambda r: (-r["lead_te_n_wetlab_modalities"], -r["lead_te_has_starr"], r["gene_id"]))
    relaxed.sort(key=lambda r: (-r["lead_te_n_wetlab_modalities"], -r["lead_te_has_starr"], r["gene_id"]))

    ordered = locked + relaxed
    dev_recs = [r for i, r in enumerate(ordered) if i % 2 == 0]
    priv_recs = [r for i, r in enumerate(ordered) if i % 2 == 1]
    assert len(dev_recs) == TARGET_PER_SPLIT and len(priv_recs) == TARGET_PER_SPLIT

    rng.shuffle(dev_recs)
    rng.shuffle(priv_recs)
    return dev_recs, priv_recs


def _append_split(
    base: dict[str, Any],
    add_recs: list[dict[str, Any]],
    prefix: str,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, str], pd.DataFrame, dict[str, Any]]:
    loci_rows = base["loci_df"].to_dict("records")
    exon_rows = base["exons_df"].to_dict("records")
    seqs = dict(base["seqs"])
    truth_cols = base["truth_cols"]
    new_truth_rows: list[dict[str, Any]] = []

    start_idx = len(loci_rows) + 1
    for offset, rec in enumerate(add_recs):
        anon_id = f"{prefix}_{start_idx + offset:04d}"
        assert anon_id not in seqs, f"Duplicate locus_id {anon_id}"
        seqs[anon_id] = rec["seq"]
        loci_rows.append({
            "locus_id": anon_id,
            "locus_len_bp": len(rec["seq"]),
            "tss_rel_bp": int(rec["tss_rel_bp"]),
            "strand": str(rec["strand"]),
        })
        for es, ee in rec["exons"]:
            exon_rows.append({
                "locus_id": anon_id,
                "rel_start_bp": int(es),
                "rel_end_bp": int(ee),
            })
        for tr in rec["truth"]:
            d = dict(tr)
            d["locus_id"] = anon_id
            new_truth_rows.append(d)

    new_loci_df = pd.DataFrame(loci_rows)[list(base["loci_df"].columns)]
    new_exons_df = pd.DataFrame(exon_rows)[list(base["exons_df"].columns)]
    add_truth_df = pd.DataFrame(new_truth_rows)[truth_cols]
    new_truth_df = pd.concat([base["truth_df"], add_truth_df], ignore_index=True)[truth_cols]

    # Enforce strict schema dtypes & zero leakage columns
    for col in new_truth_df.columns:
        if new_truth_df[col].dtype != base["truth_df"][col].dtype:
            new_truth_df[col] = new_truth_df[col].astype(base["truth_df"][col].dtype)
    for nm, df_check in (("gazing_loci.parquet", new_loci_df), ("gazing_exons.parquet", new_exons_df)):
        leaked = set(df_check.columns) & FORBIDDEN_BLIND_COLS
        assert not leaked, f"Leakage columns in {nm}: {leaked}"

    split_stats = {
        "n_loci": int(len(new_loci_df)),
        "n_exons": int(len(new_exons_df)),
        "n_truth_intervals": int(len(new_truth_df)),
        "n_asymmetric_wgd_te_loci": int(
            new_truth_df.loc[new_truth_df["is_asymmetric_wgd_te_pair"] == 1, "locus_id"].nunique()
        ),
        "n_exapted_te_cre_intervals": int((new_truth_df["is_exapted_te_cre"] == 1).sum()),
        "n_rna_lock_loci": int(
            new_truth_df.loc[new_truth_df["has_rna_lock_truth"] == 1, "locus_id"].nunique()
        ),
        "species_counts": {
            str(k): int(v)
            for k, v in new_truth_df.groupby("species_hidden")["locus_id"].nunique().to_dict().items()
        },
        "ath_added": {
            "n_loci": len(add_recs),
            "n_intervals": int(len(add_truth_df)),
            "n_exons_added": sum(len(r["exons"]) for r in add_recs),
            "n_cns": int((add_truth_df["has_cns"] == 1).sum()),
            "n_atac_open": int((add_truth_df["is_open_in_atac"] == 1).sum()),
            "n_dark_cre": int((add_truth_df["is_dark_cre"] == 1).sum()),
            "n_starr": int((add_truth_df["has_starr_enhancer"] == 1).sum()),
            "n_loop3d": int((add_truth_df["has_3d_loop"] == 1).sum()),
            "n_in_te": int((add_truth_df["in_te"] == 1).sum()),
            "n_exapted_te_cre": int((add_truth_df["is_exapted_te_cre"] == 1).sum()),
            "n_exapted_te_cre_le1500": int(
                ((add_truth_df["is_exapted_te_cre"] == 1) & ((add_truth_df["rel_end_bp"] - add_truth_df["rel_start_bp"]) <= 1500)).sum()
            ),
            "n_asym_wgd_te_loci": int(
                add_truth_df.loc[add_truth_df["is_asymmetric_wgd_te_pair"] == 1, "locus_id"].nunique()
            ),
            "n_rna_lock_loci": int(
                add_truth_df.loc[add_truth_df["has_rna_lock_truth"] == 1, "locus_id"].nunique()
            ),
            "locus_zones": {
                str(k): int(v)
                for k, v in add_truth_df.groupby("locus_id")["dosage_zone"].first().value_counts().to_dict().items()
            },
            "chr_counts": {
                str(k): int(v)
                for k, v in pd.Series([r["chrom"] for r in add_recs]).value_counts().sort_index().to_dict().items()
            },
        },
    }
    return new_loci_df, new_exons_df, seqs, new_truth_df, split_stats


def _summarize_ring5_truth(truth_df: pd.DataFrame) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for sp, grp in truth_df.groupby("species_hidden"):
        out[str(sp)] = {
            "n_loci": int(grp["locus_id"].nunique()),
            "n_intervals": int(len(grp)),
            "n_cns": int((grp["has_cns"] == 1).sum()),
            "n_open_atac": int((grp["is_open_in_atac"] == 1).sum()),
            "n_dark_cre": int((grp["is_dark_cre"] == 1).sum()),
            "n_starr": int((grp["has_starr_enhancer"] == 1).sum()),
            "n_loop3d": int((grp["has_3d_loop"] == 1).sum()),
            "n_in_te": int((grp["in_te"] == 1).sum()),
            "n_exapted_te_cre": int((grp["is_exapted_te_cre"] == 1).sum()),
            "n_asym_wgd_te_loci": int(grp.loc[grp["is_asymmetric_wgd_te_pair"] == 1, "locus_id"].nunique()),
            "n_rna_lock_loci": int(grp.loc[grp["has_rna_lock_truth"] == 1, "locus_id"].nunique()),
        }
    return out


def main() -> None:
    print("=== Aim 4 v3 (Season 3 · v9) Dual-Clade Ring 5 Integration ===")

    # 1. Load clean base splits (idempotent strip of any prior arabidopsis_thaliana additions)
    base_splits = _load_clean_base_splits()
    existing_hashes = {_seq_hash(s) for sp in ("dev", "private") for s in base_splits[sp]["seqs"].values()}

    # 2. Load Arabidopsis reference FASTA, GFF3 exons, CNS, TE, wet-lab tracks, and RNA-lock matrix
    print("\n=== Loading Real Arabidopsis Assets ===")
    chr_seqs = _load_fasta_dict(ATH_FASTA, ATH_VALID_CHRS)
    _, exons_by_chr = _load_gff_genes_and_exons(ATH_GFF, ATH_VALID_CHRS)
    exon_idx = _build_exon_interval_index(exons_by_chr)
    cns_by_chr = _load_cns_with_species_count(ATH_CNS_ZIP, ATH_VALID_CHRS)
    _, gene_coords, te_idx, _cns_simple, wetlab = _load_arabidopsis_assets()
    rna_map, rna_stats = _compute_ath_rna_lock_map()
    print(
        f"  Loaded ATH tracks: chrs={len(chr_seqs)}, genes={len(gene_coords)}, "
        f"TE={te_idx.n_intervals}, STARR={sum(len(v) for v in wetlab['starr'].by_chr.values())}, "
        f"ATAC={sum(len(v) for v in wetlab['scatac'].by_chr.values())}, "
        f"3D_loop_anchors={sum(len(v) for v in wetlab['loop3d'].by_chr.values())}, "
        f"RNA={rna_stats['n_genes_tsv']}x{rna_stats['n_metacells']} (q75={rna_stats['q75_breadth_threshold']})"
    )

    # 3. Recover exact train Arabidopsis exclusions
    print("\n=== Auditing Train Exclusions ===")
    train_hashes, train_intervals, train_center_genes, train_window_genes = _recover_train_ath_exclusions(
        chr_seqs, gene_coords
    )

    # 4. Select 100 real held-out Arabidopsis Ring 5 loci
    print("\n=== Selecting 100 Held-Out Arabidopsis Ring 5 Loci ===")
    ring5_df = pd.read_parquet(TRUTH_DIR / "ring5_wgd_te_pairs.parquet")
    selected, sel_stats = _select_100_ath_ring5_loci(
        ring5_df=ring5_df,
        chr_seqs=chr_seqs,
        exon_idx=exon_idx,
        cns_by_chr=cns_by_chr,
        te_idx=te_idx,
        wetlab=wetlab,
        rna_map=rna_map,
        train_hashes=train_hashes,
        train_intervals=train_intervals,
        train_window_genes=train_window_genes,
        existing_hashes=existing_hashes,
    )
    print(f"  Selection stats: {json.dumps(sel_stats)}")

    # 5. Split 50/50 dev vs private & enforce strict overlap checks
    dev_ath, priv_ath = _stratified_split_dev_private(selected)

    dev_genes = {r["gene_id"] for r in dev_ath}
    priv_genes = {r["gene_id"] for r in priv_ath}
    assert len(dev_genes & priv_genes) == 0, "dev/private Arabidopsis gene overlap!"
    assert len(dev_genes & train_window_genes) == 0, "train/dev Arabidopsis gene overlap!"
    assert len(priv_genes & train_window_genes) == 0, "train/private Arabidopsis gene overlap!"

    for r in dev_ath:
        assert not any(_intervals_overlap(r["win_start"], r["win_end"], ts, te) for ts, te in train_intervals.get(r["chrom"], ()))
    for r in priv_ath:
        assert not any(_intervals_overlap(r["win_start"], r["win_end"], ts, te) for ts, te in train_intervals.get(r["chrom"], ()))
    for rd in dev_ath:
        for rp in priv_ath:
            if rd["chrom"] == rp["chrom"]:
                assert not _intervals_overlap(rd["win_start"], rd["win_end"], rp["win_start"], rp["win_end"])

    # 6. Append to blind & truth files and verify global disjointness
    print("\n=== Writing Updated Blind & Truth Files ===")
    results: dict[str, Any] = {}
    all_hashes: dict[str, set[str]] = {"train": train_hashes}
    for split, prefix, add_recs in (("dev", "GAZED", dev_ath), ("private", "GAZEP", priv_ath)):
        loci_df, exons_df, seqs, truth_df, sp_stats = _append_split(base_splits[split], add_recs, prefix)
        all_hashes[split] = {_seq_hash(s) for s in seqs.values()}
        assert len(all_hashes[split]) == 350
        assert all(len(s) == LOCUS_LEN_BP for s in seqs.values())
        assert truth_df["locus_id"].nunique() == 350
        assert truth_df["species_hidden"].nunique() == 7

        blind_dir = TASK_DIR / "tests" / f"{split}_blind"
        loci_df.to_parquet(blind_dir / "gazing_loci.parquet", index=False)
        exons_df.to_parquet(blind_dir / "gazing_exons.parquet", index=False)
        write_fasta(blind_dir / "gazing_sequences.fa", seqs)
        truth_df.to_parquet(TRUTH_DIR / f"{split}_gazing_5ring_truth.parquet", index=False)

        results[split] = {
            "stats": sp_stats,
            "per_species": _summarize_ring5_truth(truth_df),
        }
        print(
            f"  {split}: {sp_stats['n_loci']} loci / {len(sp_stats['species_counts'])} species / "
            f"{sp_stats['n_truth_intervals']} truth intervals / "
            f"{sp_stats['n_exapted_te_cre_intervals']} exapted TE-CRE / "
            f"{sp_stats['n_asymmetric_wgd_te_loci']} asym loci | "
            f"ATH added: {json.dumps(sp_stats['ath_added'])}"
        )

    assert len(all_hashes["train"] & all_hashes["dev"]) == 0
    assert len(all_hashes["train"] & all_hashes["private"]) == 0
    assert len(all_hashes["dev"] & all_hashes["private"]) == 0
    print("  Overlap audit PASSED: train∩dev=0, train∩private=0, dev∩private=0 (genes, windows, and seq hashes!)")

    # 7. Cleanly update provenance_manifest.json
    manifest_path = TASK_DIR / "provenance_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["gazing_dev"] = results["dev"]["stats"]
    manifest["gazing_private"] = results["private"]["stats"]
    manifest["ring5_wgd_te"]["embedded_in_dev_blind_loci"] = int(results["dev"]["stats"]["n_asymmetric_wgd_te_loci"])
    manifest["ring5_wgd_te"]["embedded_in_private_blind_loci"] = int(results["private"]["stats"]["n_asymmetric_wgd_te_loci"])
    manifest["ring5_wgd_te"]["embedded_in_dev_by_clade"] = {
        "monocot": int(
            results["dev"]["per_species"]["zea_mays"]["n_asym_wgd_te_loci"]
            + results["dev"]["per_species"]["oryza_sativa"]["n_asym_wgd_te_loci"]
        ),
        "dicot": int(results["dev"]["per_species"]["arabidopsis_thaliana"]["n_asym_wgd_te_loci"]),
    }
    manifest["ring5_wgd_te"]["embedded_in_private_by_clade"] = {
        "monocot": int(
            results["private"]["per_species"]["zea_mays"]["n_asym_wgd_te_loci"]
            + results["private"]["per_species"]["oryza_sativa"]["n_asym_wgd_te_loci"]
        ),
        "dicot": int(results["private"]["per_species"]["arabidopsis_thaliana"]["n_asym_wgd_te_loci"]),
    }
    manifest["ring5_wgd_te"]["source_script"] = (
        "verifier/validate_te_cis_innovation.py + "
        "data_generator/upgrade_aim4_s3_v8_debias.py + "
        "data_generator/upgrade_aim4_s3_v9_dicot_ring5.py"
    )
    manifest["v9_dicot_ring5"] = {
        "script": "data_generator/upgrade_aim4_s3_v9_dicot_ring5.py",
        "gazing_loci_per_split": 350,
        "gazing_loci_total_blind": 700,
        "n_species_per_split": 7,
        "held_out_species_added": "arabidopsis_thaliana",
        "n_added_dev": 50,
        "n_added_private": 50,
        "overlap_audit": {
            "train_ath_loci_located": 100,
            "train_ath_chrs": sorted(train_intervals.keys()),
            "train_center_genes_excluded": len(train_center_genes),
            "train_window_genes_excluded": len(train_window_genes),
            "train_dev_gene_overlap": 0,
            "train_private_gene_overlap": 0,
            "dev_private_gene_overlap": 0,
            "train_dev_window_overlap": 0,
            "train_private_window_overlap": 0,
            "dev_private_window_overlap": 0,
            "train_dev_seq_hash_overlap": 0,
            "train_private_seq_hash_overlap": 0,
            "dev_private_seq_hash_overlap": 0,
        },
        "selection_stats": sel_stats,
        "ath_rna_lock_stats": rna_stats,
        "dev_ath_added": results["dev"]["stats"]["ath_added"],
        "private_ath_added": results["private"]["stats"]["ath_added"],
        "ring5_scoring": "macro-clade average (0.5 * monocot + 0.5 * dicot) in verifier/grader_aim4_s3.py",
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Save concise summary JSON to stdout
    print("\n=== PER-SPECIES RING 5 TRUTH SUMMARY ===")
    print(json.dumps({sp: results[sp]["per_species"] for sp in ("dev", "private")}, indent=2))
    print("\nDONE! S3-v9 dual-clade Ring 5 integration complete.")


if __name__ == "__main__":
    main()
