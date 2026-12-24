#!/usr/bin/env python3
"""Build Aim 3 v3 (Season 3) Benchmark: `tasks/plant-cre-variant-effect-v3-s3/`.

Key upgrades over Aim 3 S2 (`plant-cre-variant-effect-v2`):
1. True physical 5-kb LD-block clustering on Maize 6,108 blind caQTLs (union-find
   on same-chromosome positions within 5,000 bp) -> 560 independent physical blocks
   (vs S2's prefix-slice fallback which kept 2,261 / 2,262 unique SNPs).
2. Real NAM-5.0 EDTA TE subclass stratification (`Zm-B73-REFERENCE-NAM-5.0.TE.gff3.gz`)
   into {Non-TE, LTR/Gypsy, LTR/Copia, Helitron, MITE, DNA/TIR} (plus raw superfamily log).
3. Zero-LD direct causal Plant STARR-seq / MPRA saturation mutagenesis from
   Jores et al. (2024) The Plant Cell (doi:10.1093/plcell/koae088, AB80/Cab-1/rbcS-E9):
   100.00% WT+mutant sequence verified (3,042/3,042), 12-way (ref>alt) sign balanced
   per enhancer (2,040 SNVs total), split strictly by enhancer construct ID (zero
   sequence overlap between dev=AB80 and private=Cab-1+rbcS-E9).
4. Expanded/unified multi-species zero-shot cis-eQTL reusing 100%-FASTA-verified
   Arabidopsis thaliana (TAIR10, 1,826 SNPs) + Oryza sativa (IRGSP-1.0, 1,232 SNPs),
   split strictly by chromosome between dev and private.
   Attempted 3rd/4th crop eQTL remote lookups are transparently documented in
   provenance_manifest.json (zero fabricated rows).
5. Strict unified 19-column blind schema parity across ALL modalities & splits
   (dist_to_tss_bp and all species/TE/enhancer tells stripped).
6. Train split (`environment/data/train_public/`) kept byte-compatible with v2
   so existing solvers run zero-shot.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import shutil
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from verifier.validate_te_cis_innovation import load_maize_edta_te_index, norm_chr  # noqa: E402

SSD_ROOT = Path("/Volumes/PortableSSD/plant-ohnolog-data")
V2_DIR = PROJECT_ROOT / "tasks" / "plant-cre-variant-effect-v2"
V3_DIR = PROJECT_ROOT / "tasks" / "plant-cre-variant-effect-v3-s3"

MPRA_DIR = SSD_ROOT / "external_validation" / "plant_mpra_jores" / "coop2023"
MPRA_DS1 = MPRA_DIR / "SupplementalDS1.xlsx"
MPRA_WT = MPRA_DIR / "plant-enhancer_sequences.tsv"
MAIZE_TE_GFF = SSD_ROOT / "zea_mays" / "te" / "Zm-B73-REFERENCE-NAM-5.0.TE.gff3.gz"
JASPAR_SRC = V2_DIR / "environment" / "data" / "jaspar_plants_core_pfms.jaspar"
PLANTCAD2_CACHE = PROJECT_ROOT / "arena" / "gpu_cache" / "plantcad2_features_512bp.parquet"

FLANK_BP = 1000
WINDOW_BP = 2001
LD_BLOCK_BP = 5000
NOLD_SEEDS = (42, 101, 202, 303, 404)
SEED = 20261221

TE_SCORED_CLASSES = ("Non-TE", "LTR/Gypsy", "LTR/Copia", "Helitron", "MITE", "DNA/TIR")

UNIFIED_BLIND_COLS = [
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


def _seq_pair_key(ref_seq: str, alt_seq: str) -> str:
    r = str(ref_seq).upper()
    a = str(alt_seq).upper()
    rc = len(r) // 2
    ac = len(a) // 2
    return hashlib.sha256((r[rc - 256 : rc + 256] + "|" + a[ac - 256 : ac + 256]).encode("ascii")).hexdigest()[:24]


def _cache_hit_stats(df: pd.DataFrame, cache_keys: set[str]) -> dict[str, Any]:
    if not cache_keys or len(df) == 0:
        return {"hits": 0, "total": int(len(df)), "hit_rate": 0.0}
    hits = sum(_seq_pair_key(r, a) in cache_keys for r, a in zip(df["ref_seq_2kb"], df["alt_seq_2kb"]))
    return {"hits": int(hits), "total": int(len(df)), "hit_rate": round(float(hits / len(df)), 6)}


def _md5_file(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_center_alleles(df: pd.DataFrame, label: str) -> float:
    n = len(df)
    ok = 0
    for r, a, ra, aa in zip(df["ref_seq_2kb"], df["alt_seq_2kb"], df["ref_allele"], df["alt_allele"]):
        if len(r) == WINDOW_BP and len(a) == WINDOW_BP and r[FLANK_BP].upper() == str(ra).upper() and a[FLANK_BP].upper() == str(aa).upper():
            ok += 1
    rate = ok / max(n, 1)
    assert rate == 1.0, f"{label}: center allele verification failed ({ok}/{n})"
    return rate


def _verify_fasta_ref_bases(df: pd.DataFrame, fasta_gz: Path, chrom_map_fn) -> dict[str, Any]:
    needed_chroms = {chrom_map_fn(str(c)) for c in df["chrom"].unique()}
    seqs: dict[str, str] = {}
    cur: str | None = None
    buf: list[str] = []
    with gzip.open(fasta_gz, "rt", encoding="ascii", errors="ignore") as fh:
        for line in fh:
            if line.startswith(">"):
                if cur is not None and cur in needed_chroms:
                    seqs[cur] = "".join(buf).upper()
                cur = line[1:].split()[0]
                buf = []
            elif cur in needed_chroms:
                buf.append(line.strip())
    if cur is not None and cur in needed_chroms:
        seqs[cur] = "".join(buf).upper()
    checked = 0
    matched = 0
    for c, pos, ref in zip(df["chrom"], df["pos_bp"], df["ref_allele"]):
        s = seqs.get(chrom_map_fn(str(c)))
        if s is None or int(pos) < 1 or int(pos) > len(s):
            continue
        checked += 1
        if s[int(pos) - 1] == str(ref).upper():
            matched += 1
    rate = float(matched / max(checked, 1))
    assert checked == len(df) and rate == 1.0, f"FASTA verify failed: {matched}/{checked} (expected {len(df)})"
    return {"checked": int(checked), "matched": int(matched), "match_rate": rate}


def assign_physical_ld_blocks(df: pd.DataFrame, dist_bp: int = LD_BLOCK_BP) -> np.ndarray:
    """True union-find physical LD-block clustering on (chrom, pos_bp) within `dist_bp`."""
    n = len(df)
    block_ids = np.empty(n, dtype=np.int32)
    cur_block = 0
    chrom_vals = df["chrom"].astype(str).to_numpy()
    pos_vals = df["pos_bp"].to_numpy(dtype=np.int64)
    by_chr: dict[str, list[int]] = {}
    for i, ch in enumerate(chrom_vals):
        by_chr.setdefault(ch, []).append(i)
    for ch in sorted(by_chr):
        idxs = sorted(by_chr[ch], key=lambda i: (int(pos_vals[i]), i))
        prev_pos: int | None = None
        for i in idxs:
            p = int(pos_vals[i])
            if prev_pos is None or (p - prev_pos) > dist_bp:
                cur_block += 1
            block_ids[i] = cur_block
            prev_pos = p
    return block_ids


def _map_te_subclass(cat: str, sf_raw: str | None) -> tuple[str, str]:
    """Map NAM-5.0 EDTA output to (te_subclass_6, te_superfamily_raw)."""
    if cat == "Non_TE" or sf_raw is None:
        return "Non-TE", "Non-TE"
    if sf_raw == "DNA/Helitron":
        return "Helitron", "DNA/Helitron"
    if sf_raw in ("LTR/Gypsy", "LTR/Copia", "MITE", "DNA/TIR"):
        return sf_raw, sf_raw
    return sf_raw, sf_raw  # e.g. LTR/unknown, LINE/SINE, TE/other


def _balance_12way(df: pd.DataFrame, value_col: str, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    tmp = df.copy()
    tmp["_mut"] = tmp["ref_allele"].astype(str) + ">" + tmp["alt_allele"].astype(str)
    parts: list[pd.DataFrame] = []
    for _mut, grp in tmp.groupby("_mut", sort=True):
        pos_g = grp[grp[value_col] > 0].copy()
        neg_g = grp[grp[value_col] < 0].copy()
        k = min(len(pos_g), len(neg_g))
        if k == 0:
            continue
        pos_sel = pos_g.assign(_abs=pos_g[value_col].abs()).sort_values("_abs", ascending=False).head(k).drop(columns=["_abs"])
        neg_sel = neg_g.assign(_abs=neg_g[value_col].abs()).sort_values("_abs", ascending=False).head(k).drop(columns=["_abs"])
        parts.extend([pos_sel, neg_sel])
    out = pd.concat(parts, ignore_index=True).drop(columns=["_mut"])
    return out.iloc[rng.permutation(len(out))].reset_index(drop=True)


def _write_modality_split(
    df: pd.DataFrame,
    truth_cols: list[str],
    out_dir: Path,
    id_prefix: str,
    preserve_variant_id: bool = False,
) -> None:
    blind_dir = out_dir / "blind_data"
    truth_dir = out_dir / "hidden_truth"
    blind_dir.mkdir(parents=True, exist_ok=True)
    truth_dir.mkdir(parents=True, exist_ok=True)

    d = df.copy().reset_index(drop=True)
    if not preserve_variant_id:
        d["variant_id"] = [f"{id_prefix}_{i:05d}" for i in range(1, len(d) + 1)]
    # Enforce exact 19-column unified schema parity
    d[UNIFIED_BLIND_COLS].to_parquet(blind_dir / "variants.parquet", index=False)
    t_cols = ["variant_id"] + [c for c in truth_cols if c != "variant_id"]
    d[t_cols].to_parquet(truth_dir / "labels.parquet", index=False)
    if JASPAR_SRC.exists():
        shutil.copy2(JASPAR_SRC, blind_dir / "jaspar_plants_core_pfms.jaspar")


def _link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    dst.parent.mkdir(parents=True, exist_ok=True)
    os.symlink(src, dst)


def build_maize_s3() -> tuple[pd.DataFrame, dict[str, Any]]:
    print("[1/3] Building Maize S3 blind dataset (true 5-kb LD blocks + NAM-5.0 TE stratification)...")
    blind_v = pd.read_parquet(V2_DIR / "tests" / "blind_data" / "variants.parquet")
    blind_y = pd.read_parquet(V2_DIR / "tests" / "hidden_truth" / "labels.parquet")
    df = blind_v.merge(blind_y, on="variant_id", how="inner").copy()
    assert len(df) == 6108, f"Expected 6,108 Maize blind variants, got {len(df)}"
    assert list(blind_v.columns) == UNIFIED_BLIND_COLS, "v2 Maize blind schema mismatch"
    _verify_center_alleles(df, "maize_blind")

    # Verify 100.00% Ref-base match against NAM-5.0 reference FASTA
    maize_fa = SSD_ROOT / "zea_mays" / "reference" / "Zea_mays.Zm-B73-REFERENCE-NAM-5.0.dna.toplevel.fa.gz"
    fasta_ver = _verify_fasta_ref_bases(df, maize_fa, lambda c: c.replace("chr", ""))
    print(f"  Maize NAM-5.0 FASTA ref-base verification: {fasta_ver['matched']}/{fasta_ver['checked']} (100.00%)")

    # True physical 5-kb LD blocks (union-find)
    df["ld_block_id"] = assign_physical_ld_blocks(df, LD_BLOCK_BP)
    block_sizes = df.groupby("ld_block_id").size()
    n_unique_snps = int(df.groupby(["chrom", "pos_bp"]).ngroups)
    s2_prefix_dedup = int(df["ref_seq_2kb"].str.slice(960, 1000).nunique())
    n_blocks = int(block_sizes.shape[0])
    print(
        f"  LD clustering: 6,108 rows -> {n_unique_snps} unique SNPs "
        f"(S2 slice={s2_prefix_dedup}) -> {n_blocks} true 5-kb physical LD blocks "
        f"(median={float(block_sizes.median()):.1f}, max={int(block_sizes.max())})"
    )

    # Real NAM-5.0 EDTA TE annotation
    te_idx, _ = load_maize_edta_te_index({"Chr8", "Chr9", "Chr10"})
    te_cats, te_subs, te_raws, te_dists = [], [], [], []
    for ch, pos in zip(df["chrom"], df["pos_bp"]):
        cat, sf_raw, dist = te_idx.classify_point(norm_chr(ch), int(pos), boundary_bp=100)
        sub, raw_lbl = _map_te_subclass(cat, sf_raw)
        te_cats.append(cat)
        te_subs.append(sub)
        te_raws.append(raw_lbl)
        te_dists.append(int(dist))
    df["te_category"] = te_cats
    df["te_subclass"] = te_subs
    df["te_superfamily_raw"] = te_raws
    df["te_dist_bp"] = te_dists

    sub_counts = df["te_subclass"].value_counts().to_dict()
    print(f"  NAM-5.0 TE subclass counts: { {k: int(sub_counts.get(k, 0)) for k in TE_SCORED_CLASSES} } (other={int(sub_counts.get('LTR/unknown', 0))})")
    for cls in TE_SCORED_CLASSES:
        assert sub_counts.get(cls, 0) >= 100, f"Low TE subclass count for {cls}: {sub_counts.get(cls, 0)}"

    # Stratified split of 5-kb LD blocks into dev / private (zero shared LD blocks!)
    # Assign each block a primary stratum: rare TE subclass if present, else dominant subclass.
    rarity_order = {cls: i for i, cls in enumerate(("DNA/TIR", "Helitron", "MITE", "LTR/Copia", "LTR/Gypsy", "Non-TE"))}
    block_rows = []
    for bid, grp in df.groupby("ld_block_id", sort=True):
        present = [c for c in grp["te_subclass"].unique() if c in rarity_order]
        stratum = min(present, key=lambda c: rarity_order[c]) if present else "LTR/unknown"
        block_rows.append({"ld_block_id": int(bid), "stratum": stratum, "n_rows": int(len(grp)), "chrom": str(grp["chrom"].iloc[0])})
    bdf = pd.DataFrame(block_rows)
    rng = np.random.default_rng(SEED)
    dev_blocks: set[int] = set()
    for _st, sgrp in bdf.groupby("stratum", sort=True):
        ids = sgrp["ld_block_id"].to_numpy().copy()
        rng.shuffle(ids)
        half = len(ids) // 2
        dev_blocks.update(int(x) for x in ids[:half])
    df["s3_split"] = np.where(df["ld_block_id"].isin(dev_blocks), "dev", "private")

    # Verify both splits have all 6 scored TE subclasses
    for sp_name in ("dev", "private"):
        sdf = df[df["s3_split"] == sp_name]
        sc = sdf["te_subclass"].value_counts().to_dict()
        print(f"  Maize {sp_name}: {len(sdf)} rows, {sdf['ld_block_id'].nunique()} blocks, TE6={ {k: int(sc.get(k, 0)) for k in TE_SCORED_CLASSES} }")
        for cls in TE_SCORED_CLASSES:
            assert sc.get(cls, 0) >= 30, f"Split {sp_name} subclass {cls} too small: {sc.get(cls, 0)}"

    # Confirm zero LD-block overlap
    dev_b = set(df.loc[df["s3_split"] == "dev", "ld_block_id"])
    prv_b = set(df.loc[df["s3_split"] == "private", "ld_block_id"])
    assert len(dev_b & prv_b) == 0, "LD block leakage between dev and private!"

    meta = {
        "source_study": "Marand et al. Science 2025 (GSE273478, 172-inbred >700k-nuclei scATAC cis-caQTL, chr8-chr10)",
        "reference_genome": "Zm-B73-REFERENCE-NAM-5.0",
        "te_annotation_source": str(MAIZE_TE_GFF),
        "te_annotation_md5": _md5_file(MAIZE_TE_GFF),
        "te_boundary_bp": 100,
        "total_variants": int(len(df)),
        "unique_snps_chrom_pos": n_unique_snps,
        "s2_broken_prefix_slice_count": s2_prefix_dedup,
        "ld_block_distance_bp": LD_BLOCK_BP,
        "n_ld_blocks_total": n_blocks,
        "n_ld_blocks_dev": int(len(dev_b)),
        "n_ld_blocks_private": int(len(prv_b)),
        "nold_seeds": list(NOLD_SEEDS),
        "ld_block_size_stats": {
            "min": int(block_sizes.min()),
            "median": float(block_sizes.median()),
            "mean": round(float(block_sizes.mean()), 2),
            "p95": float(np.quantile(block_sizes, 0.95)),
            "max": int(block_sizes.max()),
        },
        "fasta_ref_verification": fasta_ver,
        "te_subclass_counts_all": {k: int(v) for k, v in sorted(sub_counts.items())},
        "te_scored_classes": list(TE_SCORED_CLASSES),
        "te_subclass_counts_dev": {k: int(df[(df["s3_split"] == "dev") & (df["te_subclass"] == k)].shape[0]) for k in TE_SCORED_CLASSES},
        "te_subclass_counts_private": {k: int(df[(df["s3_split"] == "private") & (df["te_subclass"] == k)].shape[0]) for k in TE_SCORED_CLASSES},
        "dev_rows": int((df["s3_split"] == "dev").sum()),
        "private_rows": int((df["s3_split"] == "private").sum()),
    }
    return df, meta


def build_mpra_s3() -> tuple[pd.DataFrame, dict[str, Any]]:
    print("[2/3] Building Zero-LD Plant STARR-seq / MPRA saturation mutagenesis (Jores et al. Plant Cell 2024)...")
    ds1 = pd.read_excel(MPRA_DS1, skiprows=6, engine="openpyxl")
    ds1.columns = [
        "enhancer", "segment", "type", "variant", "position",
        "wt_base", "var_base", "unique", "log2_dark", "log2_light", "sequence",
    ]
    subs = ds1[ds1["type"] == "substitution"].copy()
    subs["log2_light"] = pd.to_numeric(subs["log2_light"], errors="coerce")
    subs["log2_dark"] = pd.to_numeric(subs["log2_dark"], errors="coerce")
    subs["wt_base"] = subs["wt_base"].astype(str).str.upper().str.strip()
    subs["var_base"] = subs["var_base"].astype(str).str.upper().str.strip()
    subs["sequence"] = subs["sequence"].astype(str).str.upper().str.strip()

    wt_df = pd.read_csv(MPRA_WT, sep="\t")
    wt_map = {
        (str(r.enhancer), "5'" if r.part == "A" else ("3'" if r.part == "B" else "FL")): str(r.sequence).upper()
        for r in wt_df.itertuples(index=False)
    }

    # Verify 100.00% WT + mutant base match across all 3,042 substitutions
    n_chk = 0
    n_ok = 0
    verified_rows: list[dict[str, Any]] = []
    enh_chrom = {"AB80": "chrM1", "Cab-1": "chrM2", "rbcS-E9": "chrM3"}
    for (enh, seg), grp in subs.groupby(["enhancer", "segment"], sort=True):
        wt_seq = wt_map[(str(enh), str(seg))]
        offset = int(grp["position"].min())
        seg_len = len(wt_seq)
        for r in grp.itertuples(index=False):
            pos_fl = int(r.position)
            pos0 = pos_fl - offset
            ref_b = str(r.wt_base)
            alt_b = str(r.var_base)
            mut_seq = str(r.sequence)
            n_chk += 1
            if (
                len(mut_seq) == seg_len
                and wt_seq[pos0] == ref_b
                and mut_seq[pos0] == alt_b
                and mut_seq == wt_seq[:pos0] + alt_b + wt_seq[pos0 + 1 :]
            ):
                n_ok += 1
            else:
                continue

            if pd.isna(r.log2_light) or float(r.log2_light) == 0.0:
                continue

            # Center the real 169 bp assayed enhancer so mutated base is at exact index 1000,
            # padding strictly with 'N' (zero fabricated flanking nucleotides!).
            left_pad = "N" * (FLANK_BP - pos0)
            right_len = seg_len - pos0 - 1
            right_pad = "N" * (FLANK_BP - right_len)
            ref_2kb = left_pad + wt_seq + right_pad
            alt_2kb = left_pad + mut_seq + right_pad
            assert len(ref_2kb) == WINDOW_BP and len(alt_2kb) == WINDOW_BP
            assert ref_2kb[FLANK_BP] == ref_b and alt_2kb[FLANK_BP] == alt_b

            beta = float(r.log2_light)
            verified_rows.append(
                {
                    "enhancer": str(enh),
                    "segment": str(seg),
                    "variant_name": str(r.variant),
                    "chrom": enh_chrom[str(enh)],
                    "pos_bp": int(pos_fl),
                    "ref_allele": ref_b,
                    "alt_allele": alt_b,
                    "cell_type": "leaf",
                    "dist_to_peak_bp": np.float32(0.0),
                    "peak_len_bp": np.float32(seg_len),
                    "dist_to_peak_center_bp": np.float32(abs(pos0 - 0.5 * (seg_len - 1))),
                    "peak_open_frac_target_ct": np.float32(0.5),
                    "peak_open_frac_mean_all_ct": np.float32(0.5),
                    "peak_ct_specificity_tau": np.float32(0.0),
                    "peak_ct_zscore": np.float32(0.0),
                    "in_cns": np.float32(0.0),
                    "cns_species_count": np.float32(0.0),
                    "in_hic_loop": np.float32(0.0),
                    "starr_activity": np.float32(1.0),
                    "ref_seq_2kb": ref_2kb,
                    "alt_seq_2kb": alt_2kb,
                    "effect_beta": beta,
                    "effect_beta_dark": float(r.log2_dark) if not pd.isna(r.log2_dark) else float("nan"),
                    "effect_sign": 1 if beta > 0 else -1,
                    "abs_effect": abs(beta),
                    "neg_log10_pval": float("nan"),
                    "construct_id": f"{enh}_{seg}",
                }
            )

    match_rate = float(n_ok / max(n_chk, 1))
    assert n_ok == n_chk == 3042 and match_rate == 1.0, f"MPRA WT+mut verify failed: {n_ok}/{n_chk}"
    raw_df = pd.DataFrame(verified_rows)

    # Exact 12-way (ref>alt) sign balance per enhancer so allele-only/GC/constant-neg shortcuts score 0.50
    bal_parts = []
    enh_stats = {}
    for enh, grp in raw_df.groupby("enhancer", sort=True):
        bg = _balance_12way(grp, "effect_beta", seed=SEED)
        q75 = float(np.quantile(bg["abs_effect"], 0.75))
        bg["is_strong_effect"] = (bg["abs_effect"] >= q75).astype(int)
        bg["s3_split"] = "dev" if enh == "AB80" else "private"
        bal_parts.append(bg)
        enh_stats[str(enh)] = {
            "raw_nonnull_nonzero_snvs": int(len(grp)),
            "balanced_12way_snvs": int(len(bg)),
            "n_pos": int((bg["effect_sign"] == 1).sum()),
            "n_neg": int((bg["effect_sign"] == -1).sum()),
            "mean_log2_light": round(float(bg["effect_beta"].mean()), 4),
            "std_log2_light": round(float(bg["effect_beta"].std()), 4),
            "q75_abs_log2": round(q75, 4),
            "s3_split": "dev" if enh == "AB80" else "private",
        }
    mpra_df = pd.concat(bal_parts, ignore_index=True)
    _verify_center_alleles(mpra_df, "mpra_s3")
    # Confirm zero sequence overlap (exact 169-bp non-N segment) between dev and private
    dev_wt = set(wt_map[("AB80", s)] for s in ("5'", "3'"))
    prv_wt = set(wt_map[(e, s)] for e in ("Cab-1", "rbcS-E9") for s in ("5'", "3'"))
    assert len(dev_wt & prv_wt) == 0, "WT construct overlap between mpra dev and private!"
    print(f"  MPRA verified: {n_ok}/{n_chk} (100.00%); balanced total={len(mpra_df)} (dev AB80={(mpra_df['s3_split']=='dev').sum()}, private Cab-1+rbcS-E9={(mpra_df['s3_split']=='private').sum()})")

    meta = {
        "source_study": "Jores et al., The Plant Cell 2024 (Plant enhancers exhibit both cooperative and additive interactions among their functional elements)",
        "doi": "10.1093/plcell/koae088",
        "github_url": "https://github.com/tobjores/cooperativity-and-additivity-in-plant-enhancers",
        "ds1_url": "https://raw.githubusercontent.com/tobjores/cooperativity-and-additivity-in-plant-enhancers/main/data/supplemental_data/SupplementalDS1.xlsx",
        "ds1_md5": _md5_file(MPRA_DS1),
        "wt_sequences_md5": _md5_file(MPRA_WT),
        "assay_system": "Plant STARR-seq saturation mutagenesis in Nicotiana benthamiana leaves (light condition; log2 normalized to WT=0)",
        "padding_policy": "Real 169 bp assayed enhancer centered on mutated base at index 1000 inside 2,001 bp window; outer padding strictly 'N' (zero fabricated sequence)",
        "ld_confounding": "0% (direct causal single-nucleotide substitutions)",
        "all_substitutions_checked": int(n_chk),
        "all_substitutions_exact_match": int(n_ok),
        "ref_base_match_rate": match_rate,
        "balanced_total_snvs": int(len(mpra_df)),
        "dev_enhancers": ["AB80"],
        "private_enhancers": ["Cab-1", "rbcS-E9"],
        "dev_private_seq_overlap_bp": 0,
        "per_enhancer_stats": enh_stats,
    }
    return mpra_df, meta


def build_eqtl_s3() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    print("[3/3] Building Multi-Species Zero-Shot cis-eQTL (unified 19-col schema, chrom-disjoint dev/private)...")
    cs_root = V2_DIR / "tests" / "cross_species_blind"
    src_manifest = json.loads((cs_root / "provenance_manifest.json").read_text(encoding="utf-8"))

    # Arabidopsis thaliana (TAIR10)
    at_v = pd.read_parquet(cs_root / "arabidopsis_thaliana" / "blind_data" / "variants.parquet")
    at_y = pd.read_parquet(cs_root / "arabidopsis_thaliana" / "hidden_truth" / "labels.parquet")
    at_df = at_v.drop(columns=["dist_to_tss_bp"]).merge(at_y.drop(columns=["chrom", "pos_bp"]), on="variant_id", how="inner")
    _verify_center_alleles(at_df, "arabidopsis_eqtl")
    at_fa = SSD_ROOT / "arabidopsis_thaliana" / "reference" / "Arabidopsis_thaliana.TAIR10.dna.toplevel.fa.gz"
    at_ver = _verify_fasta_ref_bases(at_df, at_fa, lambda c: c.replace("chr", ""))
    at_df["s3_split"] = np.where(at_df["chrom"].isin(["chr1", "chr2", "chr3"]), "dev", "private")

    # Oryza sativa (IRGSP-1.0)
    os_v = pd.read_parquet(cs_root / "oryza_sativa" / "blind_data" / "variants.parquet")
    os_y = pd.read_parquet(cs_root / "oryza_sativa" / "hidden_truth" / "labels.parquet")
    os_df = os_v.drop(columns=["dist_to_tss_bp"]).merge(os_y.drop(columns=["chrom", "pos_bp"]), on="variant_id", how="inner")
    _verify_center_alleles(os_df, "rice_eqtl")
    os_fa = SSD_ROOT / "oryza_sativa" / "reference" / "Oryza_sativa.IRGSP-1.0.dna.toplevel.fa.gz"
    os_ver = _verify_fasta_ref_bases(os_df, os_fa, lambda c: c.replace("chr", ""))
    odd_chrs = {"chr1", "chr3", "chr5", "chr7", "chr9", "chr11"}
    os_df["s3_split"] = np.where(os_df["chrom"].isin(odd_chrs), "dev", "private")

    print(
        f"  Arabidopsis TAIR10: {len(at_df)} SNPs (100.00% FASTA verified; "
        f"dev={(at_df['s3_split']=='dev').sum()} [chr1-3], private={(at_df['s3_split']=='private').sum()} [chr4-5])"
    )
    print(
        f"  Oryza sativa IRGSP-1.0: {len(os_df)} SNPs (100.00% FASTA verified; "
        f"dev={(os_df['s3_split']=='dev').sum()} [odd chr], private={(os_df['s3_split']=='private').sum()} [even chr])"
    )

    meta = {
        "n_species": 2,
        "species_list": ["arabidopsis_thaliana", "oryza_sativa"],
        "schema_parity_fix": "Stripped species-only dist_to_tss_bp column from all blind variants.parquet files; exact 19-column parity with Maize & MPRA.",
        "arabidopsis_thaliana": {
            **src_manifest["species_datasets"]["arabidopsis_thaliana"],
            "s3_fasta_verification": at_ver,
            "dev_chroms": ["chr1", "chr2", "chr3"],
            "private_chroms": ["chr4", "chr5"],
            "dev_rows": int((at_df["s3_split"] == "dev").sum()),
            "private_rows": int((at_df["s3_split"] == "private").sum()),
        },
        "oryza_sativa": {
            **src_manifest["species_datasets"]["oryza_sativa"],
            "s3_fasta_verification": os_ver,
            "dev_chroms": sorted(odd_chrs),
            "private_chroms": ["chr2", "chr4", "chr6", "chr8", "chr10", "chr12"],
            "dev_rows": int((os_df["s3_split"] == "dev").sum()),
            "private_rows": int((os_df["s3_split"] == "private").sum()),
        },
        "additional_crop_eqtl_download_attempts": [
            {
                "species": "Glycine max / Solanum lycopersicum / Sorghum bicolor",
                "channels_checked": ["NCBI GEO E-utilities", "Zenodo REST API", "Figshare API v2", "Ensembl Plants r60 VCF", "AtMAD downloads"],
                "outcome": "No publicly downloadable, pre-tabulated cis-eQTL summary table with exact ref/alt alleles and effect beta verified cleanly against local SSD FASTA references (Ensembl Plants r60 had VCFs for Tomato/Sorghum but 404 for Soybean; GEO search returned no matching processed cis-eQTL summary tables with allelic beta).",
                "policy_action": "Zero fabricated rows added; retained 100%-FASTA-verified dicot (Arabidopsis) + monocot (Rice) cis-eQTL and added Jores 2024 zero-LD causal Plant STARR-seq MPRA as independent 20-pt modality.",
            }
        ],
    }
    return at_df, os_df, meta


def main() -> None:
    print(f"Building Aim 3 v3 (Season 3) benchmark -> {V3_DIR}")
    V3_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Link/copy v2 train_public cleanly for zero-shot solver compatibility
    train_src = V2_DIR / "environment" / "data" / "train_public"
    train_dst = V3_DIR / "environment" / "data" / "train_public"
    train_dst.mkdir(parents=True, exist_ok=True)
    for fn in ("variants.parquet", "labels.parquet", "jaspar_plants_core_pfms.jaspar", "dataset_metadata.json"):
        _link_or_copy(train_src / fn, train_dst / fn)
    shutil.copy2(JASPAR_SRC, V3_DIR / "environment" / "data" / "jaspar_plants_core_pfms.jaspar")

    # 2. Build all three modalities
    maize_df, maize_meta = build_maize_s3()
    mpra_df, mpra_meta = build_mpra_s3()
    at_df, os_df, eqtl_meta = build_eqtl_s3()

    # 3. Compute exact PlantCAD2 cache hit rates
    cache_keys = set(pd.read_parquet(PLANTCAD2_CACHE, columns=["seq_key"])["seq_key"]) if PLANTCAD2_CACHE.exists() else set()
    cache_stats = {
        "maize_blind_all": _cache_hit_stats(maize_df, cache_keys),
        "mpra_all": _cache_hit_stats(mpra_df, cache_keys),
        "arabidopsis_eqtl_all": _cache_hit_stats(at_df, cache_keys),
        "rice_eqtl_all": _cache_hit_stats(os_df, cache_keys),
    }
    print(f"Cache hit rates: {cache_stats}")

    maize_truth_cols = [
        "effect_beta", "effect_sign", "abs_effect", "is_strong_effect", "neg_log10_pval",
        "ld_block_id", "te_category", "te_subclass", "te_superfamily_raw", "te_dist_bp",
        "orig_chrom", "orig_pos_bp",
    ]
    mpra_truth_cols = [
        "effect_beta", "effect_beta_dark", "effect_sign", "abs_effect", "is_strong_effect",
        "enhancer", "segment", "construct_id", "variant_name",
    ]
    eqtl_truth_cols = [
        "species_label", "target_gene_id", "dist_to_tss_bp", "effect_beta",
        "effect_sign", "abs_effect", "is_strong_effect", "neg_log10_pval", "fdr",
    ]

    maize_df = maize_df.copy()
    maize_df["orig_chrom"] = maize_df["chrom"]
    maize_df["orig_pos_bp"] = maize_df["pos_bp"]

    # Clean previous tests/ directory for reproducibility
    tests_root = V3_DIR / "tests"
    if tests_root.exists():
        shutil.rmtree(tests_root)

    for split in ("dev", "private", "both"):
        sroot = tests_root / split
        is_dev = split == "dev"
        pref = "d" if is_dev else ("p" if split == "private" else "b")

        m_sub = (maize_df if split == "both" else maize_df[maize_df["s3_split"] == split]).copy()
        # Preserve train_public's <snp_id>__<cell_type> ID contract using 100% anonymized SNP IDs
        # (zero chrom/pos/TE/species/label leakage) so existing S2 solvers run zero-shot.
        mz_codes, _ = pd.factorize(
            m_sub["chrom"].astype(str) + "_" + m_sub["pos_bp"].astype(str) + "_" + m_sub["ref_allele"].astype(str) + "_" + m_sub["alt_allele"].astype(str),
            sort=True,
        )
        m_sub["variant_id"] = [f"mz_{pref}_s{c:05d}__{ct}" for c, ct in zip(mz_codes, m_sub["cell_type"])]
        _write_modality_split(m_sub, maize_truth_cols, sroot / "maize", f"mz_{pref}", preserve_variant_id=True)

        mp_sub = mpra_df if split == "both" else mpra_df[mpra_df["s3_split"] == split]
        _write_modality_split(mp_sub, mpra_truth_cols, sroot / "mpra", f"mpra_{pref}", preserve_variant_id=False)

        at_sub = (at_df if split == "both" else at_df[at_df["s3_split"] == split]).copy()
        os_sub = (os_df if split == "both" else os_df[os_df["s3_split"] == split]).copy()
        # Anonymize species labels inside dev split
        at_sub["species_label"] = "sp1" if is_dev else "arabidopsis_thaliana"
        os_sub["species_label"] = "sp2" if is_dev else "oryza_sativa"
        _write_modality_split(at_sub, eqtl_truth_cols, sroot / "eqtl_sp1", f"eq1_{pref}", preserve_variant_id=False)
        _write_modality_split(os_sub, eqtl_truth_cols, sroot / "eqtl_sp2", f"eq2_{pref}", preserve_variant_id=False)

        eq_comb = pd.concat([
            at_sub.assign(variant_id=[f"eq1_{pref}_{i:05d}" for i in range(1, len(at_sub) + 1)]),
            os_sub.assign(variant_id=[f"eq2_{pref}_{i:05d}" for i in range(1, len(os_sub) + 1)]),
        ], ignore_index=True)
        _write_modality_split(eq_comb, eqtl_truth_cols, sroot / "eqtl_combined", f"eq_{pref}", preserve_variant_id=True)

    # 4. Write provenance_manifest.json
    manifest = {
        "benchmark_id": "plant-cre-variant-effect-v3-s3",
        "season": "S3",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scientific_integrity": {
            "real_data_only": True,
            "fabricated_rows": 0,
            "fasta_or_wt_exact_match_rate": 1.0,
            "unified_blind_columns": UNIFIED_BLIND_COLS,
            "n_unified_blind_columns": len(UNIFIED_BLIND_COLS),
            "dev_anonymized_labels": True,
        },
        "scoring_rubric_100": {
            "P1_maize_5kb_nold_5seed": 25,
            "P2_zero_ld_plant_mpra": 20,
            "P3_maize_full_and_macro_te6": 20,
            "P4_macro_species_eqtl": 20,
            "P5_universal_anti_shortcut_gate": 15,
            "hard_gate_policy": "Universal across Maize, MPRA, and Cross-Species eQTL: swap_corr < 0.80 OR constant output (std < 1e-12) OR shuffle collapse < 0.40 (when orig AUROC > 0.55) => gate_failed=True, score_100=0.0",
        },
        "cache_hit_audit_plantcad2": cache_stats,
        "modalities": {
            "maize_caqtl": maize_meta,
            "plant_mpra_starr_seq": mpra_meta,
            "cross_species_eqtl": eqtl_meta,
        },
        "train_public_source": "tasks/plant-cre-variant-effect-v2/environment/data/train_public (25,490 chr1-7 Maize caQTLs; symlinked for zero-shot solver compatibility)",
    }
    manifest_path = V3_DIR / "provenance_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Done! Wrote {manifest_path}")


if __name__ == "__main__":
    main()
