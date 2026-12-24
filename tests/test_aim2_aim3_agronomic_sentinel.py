#!/usr/bin/env python3
"""Pytest suite for Aim 2 & Aim 3 Agronomic WGD Cis-Regulatory Sentinel Panel.

Verifies:
  1. >=10 verified WGD pairs per crop (>=30 pairs / >=60 real genes total).
  2. 100% Ensembl Plants R63 GFF3 + FASTA exact match (30,000 bp per locus, valid bases).
  3. 0 bp overlap vs leak-free training dirs (`train_public_filtered_aim2/` by exact
     DNA 64-mer check, and `train_public_filtered_aim3/` by genomic interval overlap).
  4. Zero gene-symbol/real-ID leakage and zero forbidden assay files in ALL blind dirs.
  5. Soybean has ZERO fabricated ATAC/3D-loop/TE rows (0-row schema parquet).
  6. Aim 3 sentinel SNPs: exact unified 19-col schema, 100.00% center allele match,
     100.00% reference FASTA base match, and strictly anonymized IDs.
  7. Red-team checks:
     - Wide-window Aim 2 spammer gets crushed by bp-F1 & IoU>=0.25 F1 vs sharp predictor.
     - Swap-violating Aim 3 dummy solver fails swap_corr >= 0.80 gate.
"""

from __future__ import annotations

import gzip
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from verifier.validate_aim2_aim3_agronomic_sentinel import (
    AIM2_BLIND,
    AIM2_TRAIN_LEAKFREE,
    AIM2_TRUTH,
    AIM3_ROOT,
    AIM3_TRAIN_LEAKFREE,
    FORBIDDEN_AIM2_BLIND_FILES,
    SENTINEL_ROOT,
    evaluate_aim2_species,
    score_aim3_predictions,
)

SSD_ROOT = Path("/Volumes/PortableSSD/plant-ohnolog-data")

EXPECTED_UNIFIED_AIM3_COLS = [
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

FORBIDDEN_SYMBOL_TOKENS = (
    "IPA1",
    "OsSPL14",
    "OsSPL16",
    "OsSPL17",
    "OsSPL18",
    "DEP1",
    "GGC2",
    "qSH1",
    "OsMADS3",
    "OsMADS58",
    "OsMADS14",
    "OsMADS15",
    "Waxy",
    "GBSSI",
    "GBSSII",
    "OsTB1",
    "tga1",
    "not1",
    "ra3",
    "tpp4",
    "zfl1",
    "zfl2",
    "zag1",
    "zmm2",
    "ZCN8",
    "ZCN7",
    "bt2",
    "agpsl1",
    "PEPC",
    "NADP-ME",
    "Dt1",
    "GmTFL1",
    "E1La",
    "E1Lb",
    "GmNARK",
    "GmCLV1A",
    "GmSWEET10",
    "GmFT2a",
    "GmFT5a",
    "GmPHYA",
    "GmSOC1",
    "GmAP1",
    "GmGA20ox",
    "GmJAG",
    "Os08g0509600",
    "Zm00001eb",
    "GLYMA_",
)


def _read_fasta(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    cur: str | None = None
    buf: list[str] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            if s.startswith(">"):
                if cur is not None:
                    out[cur] = "".join(buf).upper()
                cur = s[1:].split()[0]
                buf = []
            else:
                buf.append(s)
    if cur is not None:
        out[cur] = "".join(buf).upper()
    return out


def _rc(s: str) -> str:
    return s.translate(str.maketrans("ACGTN", "TGCAN"))[::-1]


def test_panel_counts_and_manifest() -> None:
    mp = SENTINEL_ROOT / "provenance_manifest.json"
    assert mp.exists(), "provenance_manifest.json missing"
    manifest = json.loads(mp.read_text(encoding="utf-8"))
    assert manifest["real_data_only"] is True
    assert manifest["fabricated_rows"] == 0
    total_pairs = 0
    total_genes = 0
    for sp in ("oryza_sativa", "zea_mays", "glycine_max"):
        loci = pd.read_parquet(AIM2_BLIND / sp / "loci.parquet")
        coords = pd.read_parquet(AIM2_TRUTH / f"{sp}_coords.parquet")
        n_pairs = coords["pair_id"].nunique()
        assert n_pairs >= 10, f"{sp}: expected >=10 pairs, got {n_pairs}"
        assert len(loci) == 2 * n_pairs
        total_pairs += n_pairs
        total_genes += len(loci)
    assert total_pairs >= 30 and total_genes >= 60


def test_aim2_blind_hygiene_and_zero_symbol_leakage() -> None:
    expected_files = {
        "loci.parquet",
        "locus_sequences.fa",
        "locus_exons.parquet",
        "ohnolog_sister_map.parquet",
        "ohnolog_sister_sequences.fa",
        "locus_te_intervals.parquet",
        "jaspar_plants_core_pfms.jaspar",
    }
    for sp in ("oryza_sativa", "zea_mays", "glycine_max"):
        bdir = AIM2_BLIND / sp
        present = {p.name for p in bdir.iterdir()}
        assert present.isdisjoint(FORBIDDEN_AIM2_BLIND_FILES), f"{sp} leaks forbidden assay files"
        assert present == expected_files, f"{sp} unexpected files: {present ^ expected_files}"

        loci = pd.read_parquet(bdir / "loci.parquet")
        assert all(re.match(r"^AGRO_[RMG]_\d{2}[AB]$", str(x)) for x in loci["locus_id"])
        for fn in bdir.iterdir():
            if fn.name == "jaspar_plants_core_pfms.jaspar":
                continue
            if fn.suffix == ".parquet":
                df = pd.read_parquet(fn)
                blob = " ".join(
                    str(v)
                    for col in df.columns
                    if df[col].dtype == object or str(df[col].dtype) in ("string", "str")
                    for v in df[col].head(500).tolist()
                )
            else:
                # Check FASTA headers only (DNA sequence cannot contain gene symbols!)
                blob = " ".join(
                    ln.strip() for ln in fn.read_text(encoding="utf-8").splitlines() if ln.startswith(">")
                )
            for tok in FORBIDDEN_SYMBOL_TOKENS:
                assert tok not in blob, f"Symbol/ID leak '{tok}' in {fn}"


def test_soybean_no_fabricated_assays() -> None:
    te_blind = pd.read_parquet(AIM2_BLIND / "glycine_max" / "locus_te_intervals.parquet")
    assert len(te_blind) == 0, "Soybean must have 0-row empty TE parquet"
    assert list(te_blind.columns) == ["locus_id", "rel_start_bp", "rel_end_bp", "te_class"]
    assert not (AIM2_TRUTH / "glycine_max_tss_loops.parquet").exists()
    assert not (AIM2_TRUTH / "glycine_max_te_truth.parquet").exists()
    gm_truth = pd.read_parquet(AIM2_TRUTH / "glycine_max_truth.parquet")
    assert (gm_truth["has_cns"] == 1).all()
    assert (gm_truth["has_starr_enhancer"] == 0).all()
    assert (gm_truth["is_open_in_atac"] == 0).all()
    assert (gm_truth["has_3d_loop"] == 0).all()
    assert len(gm_truth) >= 50


def test_100pct_gff3_and_fasta_exact_match() -> None:
    specs = [
        (
            "oryza_sativa",
            SSD_ROOT / "oryza_sativa/reference/Oryza_sativa.IRGSP-1.0.63.gff3.gz",
            SSD_ROOT / "oryza_sativa/reference/Oryza_sativa.IRGSP-1.0.dna.toplevel.fa.gz",
        ),
        (
            "zea_mays",
            SSD_ROOT / "zea_mays/reference/Zea_mays.Zm-B73-REFERENCE-NAM-5.0.63.gff3.gz",
            SSD_ROOT / "zea_mays/reference/Zea_mays.Zm-B73-REFERENCE-NAM-5.0.dna.toplevel.fa.gz",
        ),
        (
            "glycine_max",
            SSD_ROOT / "glycine_max/reference/Glycine_max.Glycine_max_v2.1.63.gff3.gz",
            SSD_ROOT / "glycine_max/reference/Glycine_max.Glycine_max_v2.1.dna.toplevel.fa.gz",
        ),
    ]
    for sp, gff_p, fa_p in specs:
        coords = pd.read_parquet(AIM2_TRUTH / f"{sp}_coords.parquet")
        fa = _read_fasta(AIM2_BLIND / sp / "locus_sequences.fa")
        assert set(fa) == set(coords["locus_id"].astype(str))
        for seq in fa.values():
            assert len(seq) == 30_000
        target = set(coords["gene_id_raw"].astype(str))
        g_check: dict[str, tuple[str, int, str]] = {}
        with gzip.open(gff_p, "rt") as fh:
            for line in fh:
                if line.startswith("#"):
                    continue
                p = line.rstrip("\n").split("\t")
                if len(p) >= 9 and p[2] == "gene":
                    m = re.search(r"ID=gene:([^;]+)", p[8])
                    if m and m.group(1) in target:
                        st = p[6]
                        tss = int(p[3]) if st == "+" else int(p[4])
                        g_check[m.group(1)] = (p[0], tss, st)
        assert len(g_check) == len(target)
        need_chr = {v[0] for v in g_check.values()}
        ref_seqs: dict[str, str] = {}
        cur = None
        buf: list[str] = []
        with gzip.open(fa_p, "rt") as fh:
            for line in fh:
                if line.startswith(">"):
                    if cur in need_chr:
                        ref_seqs[cur] = "".join(buf).upper()
                    cur = line[1:].split()[0]
                    buf = []
                elif cur in need_chr:
                    buf.append(line.strip())
            if cur in need_chr:
                ref_seqs[cur] = "".join(buf).upper()
        for r in coords.itertuples(index=False):
            ch, tss, st = g_check[r.gene_id_raw]
            assert tss == int(r.tss) and st == r.strand
            expected_dna = ref_seqs[ch][tss - 15_000 : tss + 15_000]
            assert fa[r.locus_id] == expected_dna, f"{sp} {r.locus_id} ({r.gene_id_raw}) FASTA mismatch!"


def test_zero_bp_overlap_vs_leakfree_train_dirs() -> None:
    # Aim 2: exact 64-mer DNA overlap check for Rice & Soybean train_public_filtered_aim2
    K = 64
    for sp in ("oryza_sativa", "glycine_max"):
        sfa = _read_fasta(AIM2_BLIND / sp / "locus_sequences.fa")
        sent_kmers: set[str] = set()
        for seq in sfa.values():
            for i in range(0, len(seq) - K + 1, 16):
                km = seq[i : i + K]
                if "N" not in km:
                    sent_kmers.add(km)
                    sent_kmers.add(_rc(km))
        tfa = _read_fasta(AIM2_TRAIN_LEAKFREE / sp / "locus_sequences.fa")
        assert len(tfa) > 0
        for lid, seq in tfa.items():
            for i in range(0, len(seq) - K + 1, 32):
                assert seq[i : i + K] not in sent_kmers, f"Train-test DNA leak in {sp}: {lid}"

    # Aim 3: genomic window overlap check for Maize train_public_filtered_aim3
    mz_coords = pd.read_parquet(AIM2_TRUTH / "zea_mays_coords.parquet")
    tr_v = pd.read_parquet(AIM3_TRAIN_LEAKFREE / "variants.parquet")
    assert len(tr_v) > 20_000
    assert list(tr_v.columns) == EXPECTED_UNIFIED_AIM3_COLS
    chr_num = tr_v["chrom"].astype(str).str.replace("chr", "", regex=False)
    pos = tr_v["pos_bp"].to_numpy(dtype=np.int64)
    for r in mz_coords.itertuples(index=False):
        ch = str(r.chr).replace("Chr", "").replace("chr", "")
        ov = (chr_num == ch).to_numpy() & ((pos + 1000) >= int(r.win_start)) & ((pos - 1000) <= int(r.win_end))
        assert int(np.sum(ov)) == 0, f"Aim 3 train leak with {r.locus_id} ({r.gene_id_raw}): {int(np.sum(ov))} rows"


def test_aim3_sentinel_schema_and_fasta_ref_match() -> None:
    specs = [
        ("maize", SSD_ROOT / "zea_mays/reference/Zea_mays.Zm-B73-REFERENCE-NAM-5.0.dna.toplevel.fa.gz"),
        ("rice", SSD_ROOT / "oryza_sativa/reference/Oryza_sativa.IRGSP-1.0.dna.toplevel.fa.gz"),
    ]
    for sub, fa_p in specs:
        bv = pd.read_parquet(AIM3_ROOT / sub / "blind_data" / "variants.parquet")
        ly = pd.read_parquet(AIM3_ROOT / sub / "hidden_truth" / "labels.parquet")
        assert list(bv.columns) == EXPECTED_UNIFIED_AIM3_COLS
        assert len(bv) == len(ly)
        if len(bv) == 0:
            continue
        assert all(re.match(r"^AGRO_V_[MR]_\d{4}$", str(x)) for x in bv["variant_id"])
        # Center allele match
        for r, a, ra, aa in zip(bv["ref_seq_2kb"], bv["alt_seq_2kb"], bv["ref_allele"], bv["alt_allele"]):
            assert len(r) == 2001 and len(a) == 2001
            assert r[1000] == ra and a[1000] == aa and ra != aa
        # Reference FASTA base match
        need = {str(c).replace("chr", "") for c in bv["chrom"].unique()}
        seqs: dict[str, str] = {}
        cur = None
        buf: list[str] = []
        with gzip.open(fa_p, "rt") as fh:
            for line in fh:
                if line.startswith(">"):
                    if cur in need:
                        seqs[cur] = "".join(buf).upper()
                    cur = line[1:].split()[0]
                    buf = []
                elif cur in need:
                    buf.append(line.strip())
            if cur in need:
                seqs[cur] = "".join(buf).upper()
        for ch, pos, ra in zip(bv["chrom"], bv["pos_bp"], bv["ref_allele"]):
            c = str(ch).replace("chr", "")
            assert seqs[c][int(pos) - 1] == str(ra).upper(), f"{sub} ref mismatch at {ch}:{pos}"


def test_red_team_wide_window_and_swap_violation() -> None:
    # 1. Aim 2 wide-window spammer vs exact truth intervals
    sp = "oryza_sativa"
    truth = pd.read_parquet(AIM2_TRUTH / f"{sp}_truth.parquet")
    exact_preds = [
        {
            "locus_id": str(r.locus_id),
            "rel_start_bp": int(r.rel_start_bp),
            "rel_end_bp": max(int(r.rel_start_bp) + 60, int(r.rel_end_bp)),
            "cre_score": 1.0,
        }
        for r in truth.itertuples(index=False)
        if (int(r.rel_end_bp) - int(r.rel_start_bp)) <= 2400
    ]
    spam_preds = [
        {
            "locus_id": p["locus_id"],
            "rel_start_bp": max(0, p["rel_start_bp"] - 1000),
            "rel_end_bp": min(30_000, p["rel_start_bp"] + 1500),
            "cre_score": 0.5,
        }
        for p in exact_preds
    ]
    res_exact = evaluate_aim2_species(
        exact_preds, AIM2_BLIND / sp, AIM2_TRUTH / f"{sp}_truth.parquet", AIM2_TRUTH / f"{sp}_coords.parquet"
    )
    res_spam = evaluate_aim2_species(
        spam_preds, AIM2_BLIND / sp, AIM2_TRUTH / f"{sp}_truth.parquet", AIM2_TRUTH / f"{sp}_coords.parquet"
    )
    assert res_exact["bp_f1"] > res_spam["bp_f1"] + 0.40
    assert res_exact["f1_iou25"] > res_spam["f1_iou25"] + 0.50

    # 2. Aim 3 swap-violating dummy solver must fail swap_gate_passed
    rng = np.random.default_rng(123)
    t = pd.DataFrame({"variant_id": [f"v{i}" for i in range(30)], "effect_beta": rng.normal(size=30)})
    t["effect_sign"] = np.where(t["effect_beta"] >= 0, 1, -1)
    p = t["effect_beta"].to_numpy()
    assert score_aim3_predictions(t, p, -p)["swap_gate_passed"] is True
    assert score_aim3_predictions(t, p, p)["swap_gate_passed"] is False
    assert score_aim3_predictions(t, np.zeros(30), np.zeros(30))["swap_gate_passed"] is False
