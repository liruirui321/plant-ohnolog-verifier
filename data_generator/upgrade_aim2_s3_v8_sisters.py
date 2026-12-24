#!/usr/bin/env python3
"""Upgrade Aim 2 v6 (Season 3) blind sister ohnolog packs & transparency metadata (v8).

Populates real WGD sister ohnolog maps + 30,000 bp FASTA sequences for the 4 blind
species that previously had 0 sister ohnologs:
  - tests/dev_blind/monocot_dev_B          (Zea mays B73 NAM-5.0)
  - tests/private_blind/sorghum_bicolor    (Sorghum bicolor NCBIv3)
  - tests/private_blind/solanum_lycopersicum (Solanum lycopersicum ITAG4.0 / SL4.00)
  - tests/private_blind/populus_trichocarpa  (Populus trichocarpa Pop_tri_v4, bridged via Entrez)

Strict guarantees:
  - Idempotent: safe to re-run without altering before->after counts or hashes.
  - Does NOT touch loci.parquet, locus_sequences.fa, locus_exons.parquet,
    locus_te_intervals.parquet, hidden_truth/, monocot_dev_A, or dicot_dev_A.
  - Exact sequence convention matching build_aim2_s3_closed_book.py:
    30,000 bp forward-strand genomic slice [tss - 15000, tss + 15000], uppercase,
    non-ACGTN IUPAC chars replaced by N, N-padded only when crossing a chromosome edge.
    The sister gene strand ('+' or '-') is recorded in `sister_strand`.
  - Zero raw gene ID or species name leakage in blind sister outputs.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TASK_ROOT = PROJECT_ROOT / "tasks" / "plant-ohnolog-locus-fasta-v6-s3"
TESTS_ROOT = TASK_ROOT / "tests"
HIDDEN_TRUTH = TESTS_ROOT / "hidden_truth"
SSD_DATA = Path("/Volumes/PortableSSD/plant-ohnolog-data")

LOCUS_HALF_BP = 15_000
LOCUS_LEN_BP = 30_000
VALID_DNA = frozenset("ACGTN")
_DNA_TRANS = str.maketrans(
    {
        **{chr(c): "N" for c in range(128) if chr(c) not in "ACGTNacgtn"},
        "a": "A",
        "c": "C",
        "g": "G",
        "t": "T",
        "n": "N",
    }
)

SALTS = {
    "monocot_dev_A": "S3_MONO_DEV_A_2026",
    "monocot_dev_B": "S3_MONO_DEV_B_2026",
    "dicot_dev_A": "S3_DICOT_DEV_A_2026",
    "sorghum_bicolor": "S3_PRIV_SORGHUM_2026",
    "solanum_lycopersicum": "S3_PRIV_TOMATO_2026",
    "populus_trichocarpa": "S3_PRIV_POPULUS_2026",
}

FORBIDDEN_LEAK_SUBSTRS = (
    "zm00001",
    "sobic",
    "sorbi",
    "solyc",
    "potri",
    "loc_os",
    "gene-loc",
    "at1g",
    "at2g",
    "at3g",
    "at4g",
    "at5g",
    "zea_mays",
    "maize",
    "sorghum",
    "solanum",
    "tomato",
    "populus",
    "oryza",
    "rice",
    "arabidopsis",
)


def _hash_id(prefix: str, salt: str, raw: str) -> str:
    h = hashlib.sha256(f"{salt}:{prefix}:{raw}".encode("utf-8")).hexdigest()[:10].upper()
    return f"{prefix}_{h}"


def _norm_chr(raw: str) -> str:
    s = raw.strip()
    m = re.match(r"^(?:SL\d+\.\d+ch|chr|chromosome)?0*(\d+)$", s, re.I)
    if m:
        return f"Chr{int(m.group(1))}"
    return s


def _sanitize_dna(seq: str) -> str:
    out = seq.translate(_DNA_TRANS)
    if len(out) != len(seq):
        out = "".join(c if c in VALID_DNA else "N" for c in out)
    return out


def _extract_tss_window(chrom_seq: str, tss_1based: int) -> tuple[str, bool]:
    """Extract exact 30,000 bp window [tss - 15000, tss + 15000] matching build_aim2_s3_closed_book.py."""
    clen = len(chrom_seq)
    start = tss_1based - LOCUS_HALF_BP
    end = tss_1based + LOCUS_HALF_BP
    padded = start < 0 or end > clen
    left_pad = "N" * max(0, -start)
    right_pad = "N" * max(0, end - clen)
    slice_s = max(0, start)
    slice_e = min(clen, end)
    seq = left_pad + chrom_seq[slice_s:slice_e] + right_pad
    seq = _sanitize_dna(seq)
    if len(seq) != LOCUS_LEN_BP:
        raise ValueError(f"Expected {LOCUS_LEN_BP} bp, got {len(seq)} (tss={tss_1based}, clen={clen})")
    return seq, padded


def _load_plaza_pairs(path: Path) -> set[tuple[str, str]]:
    pairs: set[tuple[str, str]] = set()
    with gzip.open(path, "rt", errors="ignore") as fh:
        for ln in fh:
            if not ln or ln[0] == "#":
                continue
            parts = ln.strip().split("\t")
            if len(parts) < 5:
                parts = ln.strip().split(",")
            if len(parts) >= 5:
                ga, gb = parts[2].strip(), parts[4].strip()
                if ga and gb and ga != gb:
                    pairs.add((ga, gb))
    return pairs


def _load_parquet_pairs(path: Path) -> set[tuple[str, str]]:
    df = pd.read_parquet(path, columns=["gene_a", "gene_b"])
    return {(str(a), str(b)) for a, b in zip(df["gene_a"], df["gene_b"]) if str(a) != str(b)}


def _build_adj(pairs: set[tuple[str, str]], norm_fn: Callable[[str], str] = lambda x: x) -> dict[str, set[str]]:
    adj: dict[str, set[str]] = defaultdict(set)
    for a, b in pairs:
        na, nb = norm_fn(a), norm_fn(b)
        if na and nb and na != nb:
            adj[na].add(nb)
            adj[nb].add(na)
    return adj


def _load_gff_genes(path: Path, strip_version: bool = False) -> dict[str, tuple[str, int, str]]:
    genes: dict[str, tuple[str, int, str]] = {}
    with gzip.open(path, "rt", errors="ignore") as fh:
        for ln in fh:
            if not ln or ln[0] == "#":
                continue
            parts = ln.split("\t")
            if len(parts) < 9 or parts[2] != "gene":
                continue
            ch = _norm_chr(parts[0])
            s, e, st, attr = int(parts[3]), int(parts[4]), parts[6], parts[8]
            if st not in ("+", "-"):
                st = "+"
            gid = ""
            for kv in attr.split(";"):
                if kv.startswith("ID=gene:"):
                    gid = kv[8:].strip()
                    break
                if kv.startswith("ID="):
                    gid = kv[3:].strip()
                    break
            if not gid:
                continue
            tss = s if st == "+" else e
            genes[gid] = (ch, tss, st)
            if strip_version:
                genes.setdefault(gid.split(".")[0], (ch, tss, st))
    return genes


def _load_needed_chroms(fasta_gz: Path, needed: set[str]) -> dict[str, str]:
    seqs: dict[str, str] = {}
    cur_chr: str | None = None
    buf: list[str] = []

    def _flush() -> None:
        if cur_chr is not None and cur_chr in needed and cur_chr not in seqs:
            seqs[cur_chr] = "".join(buf)

    with gzip.open(fasta_gz, "rt", errors="ignore") as fh:
        for ln in fh:
            if not ln:
                continue
            if ln[0] == ">":
                _flush()
                raw_name = ln[1:].strip().split()[0]
                norm_name = _norm_chr(raw_name)
                cur_chr = norm_name if norm_name in needed else None
                buf = []
                if len(seqs) == len(needed):
                    break
            elif cur_chr is not None:
                buf.append(ln.strip())
    _flush()
    return seqs


def _verify_no_leakage(smap_df: pd.DataFrame, fasta_path: Path, label: str) -> None:
    expected_cols = ["locus_id", "gene_id", "sister_gene_id", "sister_locus_id", "sister_strand"]
    assert list(smap_df.columns) == expected_cols, f"{label}: unexpected columns {list(smap_df.columns)}"
    for col in expected_cols:
        vals = smap_df[col].astype(str).str.lower()
        for tok in FORBIDDEN_LEAK_SUBSTRS:
            hit = vals.str.contains(tok, regex=False)
            assert not hit.any(), f"{label}: leaked token '{tok}' in column '{col}'"
    with fasta_path.open("r", encoding="utf-8") as fh:
        for ln in fh:
            if ln.startswith(">"):
                hdr = ln[1:].strip()
                hdr_l = hdr.lower()
                assert re.fullmatch(r"SISTER_[0-9A-F]{10}", hdr), f"{label}: invalid FASTA header {hdr}"
                for tok in FORBIDDEN_LEAK_SUBSTRS:
                    assert tok not in hdr_l, f"{label}: leaked token '{tok}' in FASTA header {hdr}"


def _write_sister_pack(
    key: str,
    blind_dir: Path,
    salt: str,
    pairs_by_locus_raw: dict[str, list[str]],
    gene_coords: dict[str, tuple[str, int, str]],
    fasta_gz: Path,
) -> dict[str, Any]:
    loci_df = pd.read_parquet(blind_dir / "loci.parquet")
    coords_df = pd.read_parquet(HIDDEN_TRUTH / f"{key}_coords.parquet")
    loci_join = loci_df[["locus_id", "gene_id"]].merge(
        coords_df[["locus_id", "gene_id_raw"]],
        on="locus_id",
        how="inner",
    )
    assert len(loci_join) == len(loci_df), f"{key}: coords merge mismatch {len(loci_join)} != {len(loci_df)}"

    # Determine which chromosomes are needed across all valid sister genes
    needed_chrs: set[str] = set()
    for _, row in loci_join.iterrows():
        raw_gid = str(row["gene_id_raw"])
        for sgid in pairs_by_locus_raw.get(raw_gid, []):
            if sgid in gene_coords:
                needed_chrs.add(gene_coords[sgid][0])

    print(f"[{key}] loading {len(needed_chrs)} chromosomes from {fasta_gz.name} ...")
    chrom_seqs = _load_needed_chroms(fasta_gz, needed_chrs)
    missing_chrs = sorted(needed_chrs - set(chrom_seqs.keys()))
    if missing_chrs:
        print(f"[{key}] note: {len(missing_chrs)} sister chromosomes not found in FASTA: {missing_chrs[:5]}")

    rows: list[dict[str, Any]] = []
    fasta_lines: list[str] = []
    written_slids: set[str] = set()
    seen_pairs: set[tuple[str, str]] = set()
    n_padded = 0

    for _, row in loci_join.sort_values("locus_id").iterrows():
        lid = str(row["locus_id"])
        gid_hash = str(row["gene_id"])
        raw_gid = str(row["gene_id_raw"])
        for sgid in sorted(set(pairs_by_locus_raw.get(raw_gid, []))):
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

    smap_df = pd.DataFrame(
        rows,
        columns=["locus_id", "gene_id", "sister_gene_id", "sister_locus_id", "sister_strand"],
    )
    out_map = blind_dir / "ohnolog_sister_map.parquet"
    out_fa = blind_dir / "ohnolog_sister_sequences.fa"
    smap_df.to_parquet(out_map, index=False)
    out_fa.write_text(("\n".join(fasta_lines) + "\n") if fasta_lines else "", encoding="utf-8")

    _verify_no_leakage(smap_df, out_fa, key)

    stats = {
        "n_loci_total": int(len(loci_df)),
        "n_pairs": int(len(smap_df)),
        "n_unique_loci_with_sister": int(smap_df["locus_id"].nunique()) if len(smap_df) else 0,
        "n_unique_sister_fasta": int(len(written_slids)),
        "n_edge_n_padded_fasta": int(n_padded),
        "strand_counts": {k: int(v) for k, v in smap_df["sister_strand"].value_counts().to_dict().items()},
    }
    print(
        f"[{key}] wrote {stats['n_pairs']} pairs | "
        f"{stats['n_unique_loci_with_sister']}/{stats['n_loci_total']} loci | "
        f"{stats['n_unique_sister_fasta']} FASTA records | edge_padded={n_padded}"
    )
    return stats


def _build_zea_mays() -> dict[str, Any]:
    key = "monocot_dev_B"
    blind_dir = TESTS_ROOT / "dev_blind" / key
    plaza_p = SSD_DATA / "zea_mays/plaza/anchorpoints_intra_species.zma.csv.gz"
    ks_p = SSD_DATA / "cache/zea_mays_wgd_ks_v2.parquet"
    gff_p = SSD_DATA / "zea_mays/reference/Zea_mays.Zm-B73-REFERENCE-NAM-5.0.63.gff3.gz"
    fa_p = SSD_DATA / "zea_mays/reference/Zea_mays.Zm-B73-REFERENCE-NAM-5.0.dna.toplevel.fa.gz"

    adj = _build_adj(_load_plaza_pairs(plaza_p) | _load_parquet_pairs(ks_p))
    gene_coords = _load_gff_genes(gff_p, strip_version=False)
    coords_df = pd.read_parquet(HIDDEN_TRUTH / f"{key}_coords.parquet")
    pairs_by_raw = {str(g): sorted(adj.get(str(g), ())) for g in coords_df["gene_id_raw"].astype(str)}

    stats = _write_sister_pack(key, blind_dir, SALTS[key], pairs_by_raw, gene_coords, fa_p)
    stats.update(
        {
            "assembly": "Zm-B73-REFERENCE-NAM-5.0",
            "sources": [
                "zea_mays/plaza/anchorpoints_intra_species.zma.csv.gz",
                "cache/zea_mays_wgd_ks_v2.parquet",
                "zea_mays/reference/Zea_mays.Zm-B73-REFERENCE-NAM-5.0.63.gff3.gz",
                "zea_mays/reference/Zea_mays.Zm-B73-REFERENCE-NAM-5.0.dna.toplevel.fa.gz",
            ],
        }
    )
    return stats


def _build_sorghum_bicolor() -> dict[str, Any]:
    key = "sorghum_bicolor"
    blind_dir = TESTS_ROOT / "private_blind" / key
    plaza_p = SSD_DATA / "sorghum_bicolor/plaza/anchorpoints_intra_species.sbi.csv.gz"
    ks_p = SSD_DATA / "cache/sorghum_bicolor_wgd_ks_v2.parquet"
    gff_p = SSD_DATA / "sorghum_bicolor/reference/Sorghum_bicolor.Sorghum_bicolor_NCBIv3.63.gff3.gz"
    fa_p = SSD_DATA / "sorghum_bicolor/reference/Sorghum_bicolor.Sorghum_bicolor_NCBIv3.dna.toplevel.fa.gz"

    def _sobic_to_sorbi(g: str) -> str:
        m = re.match(r"^Sobic\.(\d+G\d+)$", g)
        return f"SORBI_3{m.group(1)}" if m else g

    adj = _build_adj(_load_plaza_pairs(plaza_p) | _load_parquet_pairs(ks_p), _sobic_to_sorbi)
    gene_coords = _load_gff_genes(gff_p, strip_version=False)
    coords_df = pd.read_parquet(HIDDEN_TRUTH / f"{key}_coords.parquet")
    pairs_by_raw = {str(g): sorted(adj.get(str(g), ())) for g in coords_df["gene_id_raw"].astype(str)}

    stats = _write_sister_pack(key, blind_dir, SALTS[key], pairs_by_raw, gene_coords, fa_p)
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


def _build_solanum_lycopersicum() -> dict[str, Any]:
    key = "solanum_lycopersicum"
    blind_dir = TESTS_ROOT / "private_blind" / key
    plaza_p = SSD_DATA / "solanum_lycopersicum/plaza/anchorpoints_intra_species.sly.csv.gz"
    ks_p = SSD_DATA / "cache/solanum_lycopersicum_wgd_ks_v2.parquet"
    # Match ITAG4.0 / SL4.00 assembly used by locus_sequences.fa (also yields higher coverage than SL3.0).
    gff_p = SSD_DATA / "aligned_v10/solanum_lycopersicum/ITAG4.0_gene_models.gff.gz"
    fa_p = SSD_DATA / "aligned_v10/solanum_lycopersicum/S_lycopersicum_chromosomes.4.00.fa.gz"

    strip_ver = lambda g: g.split(".")[0]
    adj = _build_adj(_load_plaza_pairs(plaza_p) | _load_parquet_pairs(ks_p), strip_ver)
    gene_coords = _load_gff_genes(gff_p, strip_version=True)
    coords_df = pd.read_parquet(HIDDEN_TRUTH / f"{key}_coords.parquet")
    pairs_by_raw = {
        str(g): sorted(adj.get(strip_ver(str(g)), ()))
        for g in coords_df["gene_id_raw"].astype(str)
    }

    stats = _write_sister_pack(key, blind_dir, SALTS[key], pairs_by_raw, gene_coords, fa_p)
    stats.update(
        {
            "assembly": "ITAG4.0 (SL4.00, matches locus_sequences.fa)",
            "id_bridge": "strip gene version suffix (SolycXXgYYYYYY.v -> SolycXXgYYYYYY)",
            "sources": [
                "solanum_lycopersicum/plaza/anchorpoints_intra_species.sly.csv.gz",
                "cache/solanum_lycopersicum_wgd_ks_v2.parquet",
                "aligned_v10/solanum_lycopersicum/ITAG4.0_gene_models.gff.gz",
                "aligned_v10/solanum_lycopersicum/S_lycopersicum_chromosomes.4.00.fa.gz",
            ],
        }
    )
    return stats


def _build_populus_trichocarpa() -> dict[str, Any]:
    key = "populus_trichocarpa"
    blind_dir = TESTS_ROOT / "private_blind" / key
    anch_p = SSD_DATA / "cache/populus_trichocarpa_diamond_anchors_v2.parquet"
    ks_p = SSD_DATA / "cache/populus_trichocarpa_wgd_ks_v2.parquet"
    entrez_p = SSD_DATA / "populus_trichocarpa/reference/Populus_trichocarpa.Pop_tri_v4.63.entrez.tsv.gz"
    gff_p = SSD_DATA / "populus_trichocarpa/reference/Populus_trichocarpa.Pop_tri_v4.63.gff3.gz"
    fa_p = SSD_DATA / "populus_trichocarpa/reference/Populus_trichocarpa.Pop_tri_v4.dna.toplevel.fa.gz"

    ent = pd.read_csv(entrez_p, sep="\t", dtype=str)
    ent = ent[ent["xref"].notna() & ent["gene_stable_id"].notna()]
    loc_to_potri: dict[str, set[str]] = defaultdict(set)
    for potri_id, xref in zip(ent["gene_stable_id"].astype(str), ent["xref"].astype(str)):
        if xref.isdigit():
            loc_to_potri[f"gene-LOC{xref}"].add(potri_id)

    adj = _build_adj(_load_parquet_pairs(anch_p) | _load_parquet_pairs(ks_p))
    gene_coords = _load_gff_genes(gff_p, strip_version=False)
    coords_df = pd.read_parquet(HIDDEN_TRUTH / f"{key}_coords.parquet")

    pairs_by_raw: dict[str, list[str]] = {}
    for raw_loc in coords_df["gene_id_raw"].astype(str):
        self_potris = loc_to_potri.get(raw_loc, set())
        sisters: set[str] = set()
        for pid in self_potris:
            for spid in adj.get(pid, ()):
                if spid not in self_potris:
                    sisters.add(spid)
        pairs_by_raw[raw_loc] = sorted(sisters)

    stats = _write_sister_pack(key, blind_dir, SALTS[key], pairs_by_raw, gene_coords, fa_p)
    stats.update(
        {
            "assembly": "Pop_tri_v4 (Ensembl Plants 63; query loci are Pop_tri_v3 gene-LOC* bridged via Entrez)",
            "id_bridge": "Pop_tri_v3 gene-LOC<entrez> -> Potri.*.v4.1 via Populus_trichocarpa.Pop_tri_v4.63.entrez.tsv.gz",
            "sources": [
                "cache/populus_trichocarpa_diamond_anchors_v2.parquet",
                "cache/populus_trichocarpa_wgd_ks_v2.parquet",
                "populus_trichocarpa/reference/Populus_trichocarpa.Pop_tri_v4.63.entrez.tsv.gz",
                "populus_trichocarpa/reference/Populus_trichocarpa.Pop_tri_v4.63.gff3.gz",
                "populus_trichocarpa/reference/Populus_trichocarpa.Pop_tri_v4.dna.toplevel.fa.gz",
            ],
        }
    )
    return stats


def _existing_stats(key: str, split: str) -> dict[str, Any]:
    d = TESTS_ROOT / split / key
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
        "source_note": "Retained unchanged from build_aim2_s3_closed_book.py",
    }


def _update_manifest(new_stats: dict[str, dict[str, Any]]) -> None:
    manifest_p = TASK_ROOT / "provenance_manifest.json"
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))

    prev_cov = manifest.get("sister_ohnolog_coverage", {}).get("per_species", {})
    before_pairs_default = {
        "monocot_dev_A": 495,
        "monocot_dev_B": 0,
        "dicot_dev_A": 339,
        "sorghum_bicolor": 0,
        "solanum_lycopersicum": 0,
        "populus_trichocarpa": 0,
    }

    existing = {
        "monocot_dev_A": _existing_stats("monocot_dev_A", "dev_blind"),
        "dicot_dev_A": _existing_stats("dicot_dev_A", "dev_blind"),
    }
    all_stats = {**existing, **new_stats}

    for entry in manifest["species_entries"]:
        key = entry["key"]
        if key in all_stats:
            entry["n_sister_ohnolog_pairs"] = all_stats[key]["n_pairs"]
            entry["n_loci_with_sister_ohnolog"] = all_stats[key]["n_unique_loci_with_sister"]
            entry["n_sister_ohnolog_fasta_records"] = all_stats[key]["n_unique_sister_fasta"]

    per_species_cov: dict[str, Any] = {}
    for key in (
        "monocot_dev_A",
        "monocot_dev_B",
        "dicot_dev_A",
        "sorghum_bicolor",
        "solanum_lycopersicum",
        "populus_trichocarpa",
    ):
        before = int(prev_cov.get(key, {}).get("before_pairs", before_pairs_default[key]))
        st = all_stats[key]
        per_species_cov[key] = {
            "before_pairs": before,
            "after_pairs": st["n_pairs"],
            "n_loci_total": st["n_loci_total"],
            "n_unique_loci_with_sister": st["n_unique_loci_with_sister"],
            "coverage_pct": round(100.0 * st["n_unique_loci_with_sister"] / max(1, st["n_loci_total"]), 1),
            "n_unique_sister_fasta": st["n_unique_sister_fasta"],
            "n_edge_n_padded_fasta": st["n_edge_n_padded_fasta"],
            **({k: st[k] for k in ("assembly", "id_bridge", "sources", "source_note") if k in st}),
        }

    manifest["version"] = "v6-s3-v8"
    manifest["sister_ohnolog_coverage"] = {
        "schema": ["locus_id", "gene_id", "sister_gene_id", "sister_locus_id", "sister_strand"],
        "sequence_convention": (
            "30,000 bp forward-strand genomic window [TSS - 15000, TSS + 15000], uppercase ACGTN "
            "(matching locus_sequences.fa and build_aim2_s3_closed_book.py); N-padded only near "
            "chromosome edges; orient reverse-strand sisters using `sister_strand`."
        ),
        "anonymization": "SHA-256 salted GENE_/SISTER_ hashes; zero raw gene IDs or species names in blind files.",
        "note_on_is_wgd_ohnolog_flag": (
            "Unseen species built by _build_private_generic/_build_dev_maize set is_wgd_ohnolog=1 as a "
            "candidate pool flag; ohnolog_sister_map.parquet contains strictly verified WGD anchor pairs only."
        ),
        "per_species": per_species_cov,
    }

    manifest["assay_coverage_matrix"] = {
        "note": "Honest per-species assay availability; missing assays are NOT fabricated or imputed.",
        "motif_library_debiased": "pan_angiosperm_pfms.jaspar (320 direct-experimental PFMs) / pan_angiosperm_archetypes.jaspar (108 non-redundant archetypes)",
        "rows": [
            {
                "key": "monocot_dev_A",
                "split": "dev_blind",
                "assay_tier": "multi_assay",
                "cns": True,
                "starr_seq": True,
                "single_atac": True,
                "multi_tissue_atac": True,
                "3d_loops": True,
                "te_annotation": True,
            },
            {
                "key": "monocot_dev_B",
                "split": "dev_blind",
                "assay_tier": "multi_assay_no_loops",
                "cns": True,
                "starr_seq": True,
                "single_atac": True,
                "multi_tissue_atac": True,
                "3d_loops": False,
                "te_annotation": True,
            },
            {
                "key": "dicot_dev_A",
                "split": "dev_blind",
                "assay_tier": "multi_assay",
                "cns": True,
                "starr_seq": True,
                "single_atac": True,
                "multi_tissue_atac": True,
                "3d_loops": True,
                "te_annotation": True,
            },
            {
                "key": "sorghum_bicolor",
                "split": "private_blind",
                "assay_tier": "cns_plus_leaf_atac",
                "cns": True,
                "starr_seq": False,
                "single_atac": True,
                "multi_tissue_atac": False,
                "3d_loops": False,
                "te_annotation": False,
            },
            {
                "key": "solanum_lycopersicum",
                "split": "private_blind",
                "assay_tier": "cns_only",
                "cns": True,
                "starr_seq": False,
                "single_atac": False,
                "multi_tissue_atac": False,
                "3d_loops": False,
                "te_annotation": False,
            },
            {
                "key": "populus_trichocarpa",
                "split": "private_blind",
                "assay_tier": "cns_plus_leaf_atac",
                "cns": True,
                "starr_seq": False,
                "single_atac": True,
                "multi_tissue_atac": False,
                "3d_loops": False,
                "te_annotation": False,
            },
        ],
    }

    manifest["scope_alignment"] = {
        "b1_alignment": (
            "Aim 2 v6 (Season 3) corresponds to Research Plan Aim 2A: 100% closed-book pure-DNA "
            "cis-regulatory element (CRE), 3D loop-associated enhancer, and exapted TE-CRE discovery. "
            "Gene x Cell-type 3-class dosage classification (LOCKED / PARTIAL / RELAXED) lives in Aim 1 P4."
        ),
        "aim2a_task": "plant-ohnolog-locus-fasta-v6-s3",
        "dosage_3class_location": "Aim 1 P4",
    }

    manifest_p.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Updated {manifest_p}")


def main() -> None:
    new_stats = {
        "monocot_dev_B": _build_zea_mays(),
        "sorghum_bicolor": _build_sorghum_bicolor(),
        "solanum_lycopersicum": _build_solanum_lycopersicum(),
        "populus_trichocarpa": _build_populus_trichocarpa(),
    }
    _update_manifest(new_stats)
    print("\n=== S3-v8 SISTER OHNOLOG UPGRADE COMPLETE ===")


if __name__ == "__main__":
    main()
