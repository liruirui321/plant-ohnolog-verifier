#!/usr/bin/env python3
"""Upgrade Aim 2 v6 (Season 3 · S3-v9) train_public sister ohnolog packs & manifest.

Populates real 30,000 bp WGD sister ohnolog maps + FASTA sequences for the 2
train_public species that previously had 0 sister ohnologs:
  - train_public/glycine_max      (Wm82.a2.v1 / Glycine_max_v2.1, bridged via Entrez from v4.0 gene-LOC*)
  - train_public/sorghum_bicolor  (Sorghum_bicolor_NCBIv3, reusing the proven v8 Sorghum pipeline)

So all 4/4 train_public species (arabidopsis_thaliana, oryza_sativa, glycine_max,
sorghum_bicolor) have non-empty, real ohnolog_sister_map.parquet + 30,000 bp
ohnolog_sister_sequences.fa matching the exact schema and window convention.

Strict guarantees:
  - Idempotent: safe to re-run without changing before->after counts or hashes.
  - Zero fabrication, zero leakage, 100% real data from /Volumes/PortableSSD/plant-ohnolog-data/.
  - Preserves arabidopsis_thaliana and oryza_sativa train_public untouched.
  - Updates tasks/plant-ohnolog-locus-fasta-v6-s3/provenance_manifest.json with before/after counts.
  - If 02_aim2_cre_discovery/data/train_public is a separate directory instead of a symlink
    to the same realpath, mirrors the updated files there identically.
"""

from __future__ import annotations

import gzip
import json
import os
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_generator.upgrade_aim2_s3_v8_sisters import (  # noqa: E402
    LOCUS_LEN_BP,
    SSD_DATA,
    _build_adj,
    _extract_tss_window,
    _hash_id,
    _load_gff_genes,
    _load_needed_chroms,
    _load_parquet_pairs,
    _load_plaza_pairs,
)

TASK_ROOT = PROJECT_ROOT / "tasks" / "plant-ohnolog-locus-fasta-v6-s3"
TRAIN_PRIMARY = TASK_ROOT / "environment" / "data" / "train_public"
TRAIN_MIRROR = PROJECT_ROOT / "02_aim2_cre_discovery" / "data" / "train_public"

TRAIN_SALTS = {
    "glycine_max": "V6_SOYBEAN_TRAIN",
    "sorghum_bicolor": "V6_SORGHUM_TRAIN",
}

EXPECTED_COLS = ["locus_id", "gene_id", "sister_gene_id", "sister_locus_id", "sister_strand"]


def _recover_raw_gene_ids(loci_df: pd.DataFrame, gff_path: Path, salt: str) -> dict[str, str]:
    """Recover exact raw gene_id for every hashed locus_id in a train_public loci.parquet."""
    target_lids = set(loci_df["locus_id"].astype(str))
    lid_to_raw: dict[str, str] = {}
    with gzip.open(gff_path, "rt", errors="ignore") as fh:
        for ln in fh:
            if not ln or ln[0] == "#":
                continue
            parts = ln.split("\t")
            if len(parts) < 9 or parts[2] != "gene":
                continue
            gid = ""
            for kv in parts[8].split(";"):
                if kv.startswith("ID=gene:"):
                    gid = kv[8:].strip()
                    break
                if kv.startswith("ID=") and not gid:
                    gid = kv[3:].strip()
            if not gid:
                continue
            lid = _hash_id("LOCUS", salt, gid)
            if lid in target_lids:
                lid_to_raw[lid] = gid
                if len(lid_to_raw) == len(target_lids):
                    break
    if len(lid_to_raw) != len(target_lids):
        raise RuntimeError(
            f"Recovered {len(lid_to_raw)}/{len(target_lids)} raw gene IDs from {gff_path.name} (salt={salt})"
        )
    return lid_to_raw


def _verify_train_sister_pack(smap_df: pd.DataFrame, fasta_path: Path, loci_df: pd.DataFrame, label: str) -> None:
    assert list(smap_df.columns) == EXPECTED_COLS, f"{label}: unexpected columns {list(smap_df.columns)}"
    assert len(smap_df) > 0, f"{label}: empty ohnolog_sister_map.parquet"
    gene_by_locus = dict(zip(loci_df["locus_id"].astype(str), loci_df["gene_id"].astype(str)))
    for _, r in smap_df.iterrows():
        lid = str(r["locus_id"])
        gid = str(r["gene_id"])
        sgid = str(r["sister_gene_id"])
        slid = str(r["sister_locus_id"])
        st = str(r["sister_strand"])
        assert gene_by_locus.get(lid) == gid, f"{label}: gene_id mismatch for {lid}"
        assert re.fullmatch(r"GENE_[0-9A-F]{10}", sgid), f"{label}: bad sister_gene_id {sgid}"
        assert re.fullmatch(r"SISTER_[0-9A-F]{10}", slid), f"{label}: bad sister_locus_id {slid}"
        assert st in ("+", "-"), f"{label}: bad sister_strand {st}"
    assert smap_df.duplicated(subset=["locus_id", "sister_locus_id"]).sum() == 0, (
        f"{label}: duplicate (locus_id, sister_locus_id)"
    )

    fa_ids: set[str] = set()
    allowed = set("ACGTN")
    cur: str | None = None
    buf: list[str] = []

    def _check_seq() -> None:
        if cur is None:
            return
        sq = "".join(buf)
        assert len(sq) == LOCUS_LEN_BP, f"{label}/{cur}: expected {LOCUS_LEN_BP} bp, got {len(sq)}"
        extra = set(sq) - allowed
        assert not extra, f"{label}/{cur}: invalid DNA chars {sorted(extra)}"

    with fasta_path.open("r", encoding="utf-8") as fh:
        for ln in fh:
            s = ln.strip()
            if not s:
                continue
            if s.startswith(">"):
                _check_seq()
                cur = s[1:].split()[0]
                assert re.fullmatch(r"SISTER_[0-9A-F]{10}", cur), f"{label}: bad FASTA header {cur}"
                fa_ids.add(cur)
                buf = []
            else:
                buf.append(s)
    _check_seq()

    missing = set(smap_df["sister_locus_id"].astype(str)) - fa_ids
    assert not missing, f"{label}: {len(missing)} sister_locus_ids missing from FASTA"


def _write_train_sister_pack(
    species: str,
    sp_dir: Path,
    salt: str,
    lid_to_raw: dict[str, str],
    pairs_by_raw: dict[str, list[str]],
    gene_coords: dict[str, tuple[str, int, str]],
    fasta_gz: Path,
) -> dict[str, Any]:
    loci_df = pd.read_parquet(sp_dir / "loci.parquet")
    needed_chrs: set[str] = set()
    for lid in loci_df["locus_id"].astype(str):
        raw_gid = lid_to_raw[lid]
        for sgid in pairs_by_raw.get(raw_gid, []):
            if sgid in gene_coords:
                needed_chrs.add(gene_coords[sgid][0])

    print(f"[train_public/{species}] loading {len(needed_chrs)} chromosomes from {fasta_gz.name} ...")
    chrom_seqs = _load_needed_chroms(fasta_gz, needed_chrs)
    missing_chrs = sorted(needed_chrs - set(chrom_seqs.keys()))
    if missing_chrs:
        print(f"[train_public/{species}] note: {len(missing_chrs)} chromosomes missing: {missing_chrs[:5]}")

    rows: list[dict[str, Any]] = []
    fasta_lines: list[str] = []
    written_slids: set[str] = set()
    seen_pairs: set[tuple[str, str]] = set()
    n_padded = 0

    for _, row in loci_df.sort_values("locus_id").iterrows():
        lid = str(row["locus_id"])
        gid_hash = str(row["gene_id"])
        raw_gid = lid_to_raw[lid]
        for sgid in sorted(set(pairs_by_raw.get(raw_gid, []))):
            if sgid not in gene_coords:
                continue
            sch, stss, sstrand = gene_coords[sgid]
            if sch not in chrom_seqs:
                continue
            slid = _hash_id("SISTER", salt, sgid)
            if (lid, slid) in seen_pairs:
                continue
            seq, padded = _extract_tss_window(chrom_seqs[sch], stss)
            if slid not in written_slids:
                fasta_lines.append(f">{slid}\n{seq}")
                written_slids.add(slid)
                if padded:
                    n_padded += 1
            seen_pairs.add((lid, slid))
            rows.append(
                {
                    "locus_id": lid,
                    "gene_id": gid_hash,
                    "sister_gene_id": _hash_id("GENE", salt, sgid),
                    "sister_locus_id": slid,
                    "sister_strand": sstrand,
                }
            )

    smap_df = pd.DataFrame(rows, columns=EXPECTED_COLS)
    out_map = sp_dir / "ohnolog_sister_map.parquet"
    out_fa = sp_dir / "ohnolog_sister_sequences.fa"
    smap_df.to_parquet(out_map, index=False)
    out_fa.write_text(("\n".join(fasta_lines) + "\n") if fasta_lines else "", encoding="utf-8")

    _verify_train_sister_pack(smap_df, out_fa, loci_df, f"train_public/{species}")

    # If 02_aim2_cre_discovery/data/train_public is a separate directory (not a symlink), mirror it.
    if TRAIN_MIRROR.exists() and os.path.realpath(TRAIN_MIRROR) != os.path.realpath(TRAIN_PRIMARY):
        mirror_sp = TRAIN_MIRROR / species
        mirror_sp.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_map, mirror_sp / "ohnolog_sister_map.parquet")
        shutil.copy2(out_fa, mirror_sp / "ohnolog_sister_sequences.fa")

    stats = {
        "n_loci_total": int(len(loci_df)),
        "n_pairs": int(len(smap_df)),
        "n_unique_loci_with_sister": int(smap_df["locus_id"].nunique()),
        "n_unique_sister_fasta": int(len(written_slids)),
        "n_edge_n_padded_fasta": int(n_padded),
        "strand_counts": {k: int(v) for k, v in smap_df["sister_strand"].value_counts().to_dict().items()},
    }
    print(
        f"[train_public/{species}] wrote {stats['n_pairs']} pairs | "
        f"{stats['n_unique_loci_with_sister']}/{stats['n_loci_total']} loci | "
        f"{stats['n_unique_sister_fasta']} FASTA records | edge_padded={n_padded}"
    )
    return stats


def _build_train_glycine_max() -> dict[str, Any]:
    species = "glycine_max"
    sp_dir = TRAIN_PRIMARY / species
    salt = TRAIN_SALTS[species]
    loci_df = pd.read_parquet(sp_dir / "loci.parquet")

    v4_gff_p = SSD_DATA / "aligned_v10/glycine_max/GCF_000004515.6_Glycine_max_v4.0_genomic.gff.gz"
    anch_p = SSD_DATA / "cache/glycine_max_diamond_anchors_v2.parquet"
    ks_p = SSD_DATA / "cache/glycine_max_wgd_ks_v2.parquet"
    entrez_p = SSD_DATA / "glycine_max/reference/Glycine_max.Glycine_max_v2.1.63.entrez.tsv.gz"
    gff_p = SSD_DATA / "glycine_max/reference/Glycine_max.Glycine_max_v2.1.63.gff3.gz"
    fa_p = SSD_DATA / "glycine_max/reference/Glycine_max.Glycine_max_v2.1.dna.toplevel.fa.gz"

    lid_to_raw = _recover_raw_gene_ids(loci_df, v4_gff_p, salt)

    ent = pd.read_csv(entrez_p, sep="\t", dtype=str)
    ent = ent[ent["xref"].notna() & ent["gene_stable_id"].notna()]
    loc_to_glyma: dict[str, set[str]] = defaultdict(set)
    for glyma_id, xref in zip(ent["gene_stable_id"].astype(str), ent["xref"].astype(str)):
        if xref.isdigit():
            loc_to_glyma[f"gene-LOC{xref}"].add(glyma_id)

    adj = _build_adj(_load_parquet_pairs(anch_p) | _load_parquet_pairs(ks_p))
    gene_coords = _load_gff_genes(gff_p, strip_version=False)

    pairs_by_raw: dict[str, list[str]] = {}
    for raw_loc in lid_to_raw.values():
        self_glymas = loc_to_glyma.get(raw_loc, set())
        sisters: set[str] = set()
        for gid in self_glymas:
            for sgid in adj.get(gid, ()):
                if sgid not in self_glymas:
                    sisters.add(sgid)
        pairs_by_raw[raw_loc] = sorted(sisters)

    stats = _write_train_sister_pack(species, sp_dir, salt, lid_to_raw, pairs_by_raw, gene_coords, fa_p)
    stats.update(
        {
            "assembly": "Glycine_max_v2.1 (Ensembl Plants 63; query loci are v4.0 gene-LOC* bridged via Entrez)",
            "id_bridge": "Glycine_max_v4.0 gene-LOC<entrez> -> GLYMA_* via Glycine_max.Glycine_max_v2.1.63.entrez.tsv.gz",
            "sources": [
                "cache/glycine_max_diamond_anchors_v2.parquet",
                "cache/glycine_max_wgd_ks_v2.parquet",
                "glycine_max/reference/Glycine_max.Glycine_max_v2.1.63.entrez.tsv.gz",
                "glycine_max/reference/Glycine_max.Glycine_max_v2.1.63.gff3.gz",
                "glycine_max/reference/Glycine_max.Glycine_max_v2.1.dna.toplevel.fa.gz",
            ],
        }
    )
    return stats


def _build_train_sorghum_bicolor() -> dict[str, Any]:
    species = "sorghum_bicolor"
    sp_dir = TRAIN_PRIMARY / species
    salt = TRAIN_SALTS[species]
    loci_df = pd.read_parquet(sp_dir / "loci.parquet")

    plaza_p = SSD_DATA / "sorghum_bicolor/plaza/anchorpoints_intra_species.sbi.csv.gz"
    ks_p = SSD_DATA / "cache/sorghum_bicolor_wgd_ks_v2.parquet"
    gff_p = SSD_DATA / "sorghum_bicolor/reference/Sorghum_bicolor.Sorghum_bicolor_NCBIv3.63.gff3.gz"
    fa_p = SSD_DATA / "sorghum_bicolor/reference/Sorghum_bicolor.Sorghum_bicolor_NCBIv3.dna.toplevel.fa.gz"

    lid_to_raw = _recover_raw_gene_ids(loci_df, gff_p, salt)

    def _sobic_to_sorbi(g: str) -> str:
        m = re.match(r"^Sobic\.(\d+G\d+)$", g)
        return f"SORBI_3{m.group(1)}" if m else g

    adj = _build_adj(_load_plaza_pairs(plaza_p) | _load_parquet_pairs(ks_p), _sobic_to_sorbi)
    gene_coords = _load_gff_genes(gff_p, strip_version=False)
    pairs_by_raw = {raw_gid: sorted(adj.get(raw_gid, ())) for raw_gid in lid_to_raw.values()}

    stats = _write_train_sister_pack(species, sp_dir, salt, lid_to_raw, pairs_by_raw, gene_coords, fa_p)
    stats.update(
        {
            "assembly": "Sorghum_bicolor_NCBIv3 (Ensembl Plants 63)",
            "id_bridge": "Sobic.<chr>G<id> -> SORBI_3<chr>G<id>",
            "sources": [
                "sorghum_bicolor/plaza/anchorpoints_intra_species.sbi.csv.gz",
                "cache/sorghum_bicolor_wgd_ks_v2.parquet",
                "sorghum_bicolor/reference/Sorghum_bicolor.Sorghum_bicolor_NCBIv3.63.gff3.gz",
                "sorghum_bicolor/reference/Sorghum_bicolor.Sorghum_bicolor_NCBIv3.dna.toplevel.fa.gz",
            ],
        }
    )
    return stats


def _existing_train_stats(species: str) -> dict[str, Any]:
    d = TRAIN_PRIMARY / species
    loci_df = pd.read_parquet(d / "loci.parquet")
    smap_df = pd.read_parquet(d / "ohnolog_sister_map.parquet")
    n_fa = 0
    with (d / "ohnolog_sister_sequences.fa").open("r", encoding="utf-8") as fh:
        for ln in fh:
            if ln.startswith(">"):
                n_fa += 1
    return {
        "n_loci_total": int(len(loci_df)),
        "n_pairs": int(len(smap_df)),
        "n_unique_loci_with_sister": int(smap_df["locus_id"].nunique()) if len(smap_df) else 0,
        "n_unique_sister_fasta": int(n_fa),
        "n_edge_n_padded_fasta": 0,
        "strand_counts": {k: int(v) for k, v in smap_df["sister_strand"].value_counts().to_dict().items()},
        "source_note": "Retained unchanged from prior train_public build",
    }


def _update_manifest(new_train_stats: dict[str, dict[str, Any]]) -> None:
    manifest_p = TASK_ROOT / "provenance_manifest.json"
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))

    prev_cov = manifest.get("train_sister_ohnolog_coverage", {}).get("per_species", {})
    before_defaults = {
        "arabidopsis_thaliana": 440,
        "oryza_sativa": 490,
        "glycine_max": 0,
        "sorghum_bicolor": 0,
    }
    all_train = {
        "arabidopsis_thaliana": _existing_train_stats("arabidopsis_thaliana"),
        "oryza_sativa": _existing_train_stats("oryza_sativa"),
        **new_train_stats,
    }

    per_species: dict[str, Any] = {}
    for sp in ("arabidopsis_thaliana", "oryza_sativa", "glycine_max", "sorghum_bicolor"):
        before = int(prev_cov.get(sp, {}).get("before_pairs", before_defaults[sp]))
        st = all_train[sp]
        per_species[sp] = {
            "before_pairs": before,
            "after_pairs": st["n_pairs"],
            "n_loci_total": st["n_loci_total"],
            "n_unique_loci_with_sister": st["n_unique_loci_with_sister"],
            "coverage_pct": round(100.0 * st["n_unique_loci_with_sister"] / max(1, st["n_loci_total"]), 1),
            "n_unique_sister_fasta": st["n_unique_sister_fasta"],
            "n_edge_n_padded_fasta": st["n_edge_n_padded_fasta"],
            **({k: st[k] for k in ("assembly", "id_bridge", "sources", "source_note") if k in st}),
        }

    manifest["version"] = "v6-s3-v9"
    manifest["train_public_mirror_same_realpath"] = (
        TRAIN_MIRROR.exists() and os.path.realpath(TRAIN_MIRROR) == os.path.realpath(TRAIN_PRIMARY)
    )
    manifest["train_sister_ohnolog_coverage"] = {
        "schema": EXPECTED_COLS,
        "sequence_convention": (
            "30,000 bp forward-strand genomic window [TSS - 15000, TSS + 15000], uppercase ACGTN "
            "(matching locus_sequences.fa); N-padded only near chromosome edges; orient reverse-strand "
            "sisters using `sister_strand`."
        ),
        "n_populated_species": sum(1 for v in per_species.values() if v["after_pairs"] > 0),
        "n_total_species": len(per_species),
        "per_species": per_species,
    }

    manifest_p.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Updated {manifest_p}")


def main() -> None:
    same_path = TRAIN_MIRROR.exists() and os.path.realpath(TRAIN_MIRROR) == os.path.realpath(TRAIN_PRIMARY)
    print(
        f"train_public primary={TRAIN_PRIMARY} | mirror={TRAIN_MIRROR} | same_realpath={same_path}"
    )
    new_stats = {
        "glycine_max": _build_train_glycine_max(),
        "sorghum_bicolor": _build_train_sorghum_bicolor(),
    }
    _update_manifest(new_stats)
    print("\n=== S3-v9 TRAIN SISTER OHNOLOG UPGRADE COMPLETE (4/4 populated) ===")


if __name__ == "__main__":
    main()
