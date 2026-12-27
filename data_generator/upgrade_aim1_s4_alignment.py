#!/usr/bin/env python3
"""S4-1 Aim 1 Research Plan Full Alignment Upgrade Script.

Part A: Adds real 50-metacell scRNA (`GSE225118`, Guillotin et al. 2023 Nature)
        + PanPlant complex_prior.parquet (50% S3-v9 unannotated-complex masked)
        + cell_dosage_truth.parquet (with int8 `is_complex_masked`) for `sorghum_bicolor`,
        completing 6/6 core Research Plan species (7 total with Populus).

Part B: Builds leak-free, expression-independent `evolutionary_priors.parquet`
        for ALL 7 Aim 1 scRNA species (2 train_public + 5 dev_blind):
          - `gene_id` (hashed GENE_* matching genes.parquet 100%)
          - `phylostratum_tier` (int8, 0..4 from DIAMOND homology against non-focal refs)
          - `has_cnv_prior` (int8, 1 ONLY where real genomic SV VCF is loaded: Tomato100)
          - `cnv_sv_count` (float32, NaN when has_cnv_prior == 0)
          - `is_cnv_desert` (int8, 1/0 when has_cnv_prior == 1, -1 when 0)
        NEVER reads gene_truth.parquet, wgd_pairs_truth.parquet, or any scRNA matrix.

Strictly idempotent. Never modifies existing pre-S4 train_public files.
Writes all intermediate caches only to `$PLANT_OHNOLOG_DATA_DIR/cache/`.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import rdata
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_generator.build_wgd_event_dating_v2 import _hash_id  # noqa: E402
from data_generator.upgrade_aim1_s3_v8_b1 import (  # noqa: E402
    EXPR_ACTIVE_THRESH,
    LOCKED_PARTNER_ACTIVE_FRAC,
    LOCKED_PARTNER_CORR_MIN,
    MAX_CELL_ROWS_PER_SPECIES,
    N_METACELLS,
    PARTIAL_SISTER_CORR_MIN,
    SEED,
    _build_complex_prior_edges,
    _load_panplant_species_tables,
    _rowwise_pearson_pairs,
)
from data_generator.upgrade_aim1_s3_v9_hardening import (  # noqa: E402
    BACKUP_DIR,
    DOSAGE_ZONES,
    MASK_FRAC,
    MASK_SEED,
    _eval_unannotated_subset,
    _naive_formula_scores,
)

SSD_DATA = Path(os.environ.get("PLANT_OHNOLOG_DATA_DIR", "/data/plant-ohnolog-data"))
CACHE_DIR = SSD_DATA / "cache"
TASK_DIR = PROJECT_ROOT / "tasks" / "plant-wgd-event-dating-v4"
PROV_PATH = TASK_DIR / "provenance_manifest.json"
DIAMOND_BIN = "/opt/homebrew/bin/diamond"

GSE225118_DIR = SSD_DATA / "sorghum_bicolor" / "biolens_scrna_gse225118"
GSE225118_RDATA = GSE225118_DIR / "GSE225118_Maize_Sorghum_Setaria_Cells_Nuclei_expression_matrix_Norm_counts.RData.gz"
GSE225118_META = GSE225118_DIR / "GSE225118_Meta_data_Maize_Sorghum_Setaria_Cells_Nuclei.csv.gz"
ZMA_ID_CONV = SSD_DATA / "zea_mays" / "plaza" / "id_conversion.zma.csv.gz"
TOMATO100_VCF = SSD_DATA / "solanum_lycopersicum" / "variation" / "merged.ont.v1.0.vcf.gz"

SORGHUM_SALT = "WGD_V2_BLIND_SORGHUM_BICOLOR"

TRAIN_SCRNA = ("arabidopsis_thaliana", "oryza_sativa")
DEV_SCRNA = (
    "zea_mays",
    "sorghum_bicolor",
    "glycine_max",
    "solanum_lycopersicum",
    "populus_trichocarpa",
)
ALL_7_SCRNA = TRAIN_SCRNA + DEV_SCRNA

SP_CLADE = {
    "arabidopsis_thaliana": "dicot",
    "glycine_max": "dicot",
    "solanum_lycopersicum": "dicot",
    "populus_trichocarpa": "dicot",
    "oryza_sativa": "monocot",
    "zea_mays": "monocot",
    "sorghum_bicolor": "monocot",
}

PHYLO_REFS = {
    "tier0_ancient": ("physcomitrium_patens", "selaginella_moellendorffii"),
    "tier1_basal": ("amborella_trichopoda", "nymphaea_colorata"),
    "dicot_cross": ("oryza_sativa",),
    "monocot_cross": ("arabidopsis_thaliana", "vitis_vinifera"),
    "dicot_within": ("vitis_vinifera", "solanum_lycopersicum", "glycine_max", "arabidopsis_thaliana"),
    "monocot_within": ("oryza_sativa", "sorghum_bicolor", "zea_mays", "brachypodium_distachyon"),
}

ITAG_GENE_RE = re.compile(r"(Solyc\d{2}g\d{6})")


def _file_sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_fasta(df: pd.DataFrame, out_fa: Path) -> None:
    with out_fa.open("w", encoding="utf-8") as fh:
        for gid, pr in zip(df["gene_id"].astype(str), df["prot_seq"].astype(str)):
            cpr = pr.replace("*", "").strip()
            if len(cpr) >= 20:
                fh.write(f">{gid}\n{cpr}\n")


def _run_diamond_best(
    query_fa: Path,
    db_path: Path,
    out_tsv: Path,
    pident_min: float = 0.0,
    evalue_max: float = 1e-10,
    max_target_seqs: int = 1,
    threads: int = 8,
    sensitive: bool = True,
) -> dict[str, tuple[str, float, float]]:
    """Return dict query_id -> (subject_id, bitscore, pident)."""
    cmd = [
        DIAMOND_BIN,
        "blastp",
        "--query",
        str(query_fa),
        "--db",
        str(db_path),
        "--out",
        str(out_tsv),
        "--outfmt",
        "6",
        "qseqid",
        "sseqid",
        "pident",
        "evalue",
        "bitscore",
        "--evalue",
        str(evalue_max),
        "--max-target-seqs",
        str(max_target_seqs),
        "--threads",
        str(threads),
        "--quiet",
    ]
    if sensitive:
        cmd.append("--sensitive")
    subprocess.run(cmd, check=True)
    best: dict[str, tuple[str, float, float]] = {}
    with out_tsv.open("r", encoding="utf-8") as fh:
        for line in fh:
            p = line.rstrip("\n").split("\t")
            if len(p) < 5:
                continue
            ev = float(p[3])
            pi = float(p[2])
            bs = float(p[4])
            if ev > evalue_max or pi < pident_min:
                continue
            q, s = p[0], p[1]
            if q not in best or bs > best[q][1]:
                best[q] = (s, bs, pi)
    return best


def _get_sorghum_zm_rbh() -> dict[str, str]:
    """Compute/cache 1:1 DIAMOND RBH (pident>=40%, evalue<=1e-10) mapping Zm00001eb -> SORBI_3*."""
    cache_p = CACHE_DIR / "sorghum_zm_rbh_s4.parquet"
    if cache_p.exists():
        df = pd.read_parquet(cache_p)
        return dict(zip(df["zm_gene_id"].astype(str), df["sb_gene_id"].astype(str)))

    print("[rbh] Computing 1:1 DIAMOND RBH between zea_mays and sorghum_bicolor...", flush=True)
    zm_df = pd.read_parquet(CACHE_DIR / "zea_mays_cds_v1.parquet", columns=["gene_id", "prot_seq"])
    sb_df = pd.read_parquet(CACHE_DIR / "sorghum_bicolor_cds_v1.parquet", columns=["gene_id", "prot_seq"])
    with tempfile.TemporaryDirectory() as tmp:
        tp = Path(tmp)
        zm_fa, sb_fa = tp / "zm.fa", tp / "sb.fa"
        zm_db, sb_db = tp / "zm.dmnd", tp / "sb.dmnd"
        _write_fasta(zm_df, zm_fa)
        _write_fasta(sb_df, sb_fa)
        subprocess.run([DIAMOND_BIN, "makedb", "--in", str(zm_fa), "--db", str(zm_db), "--quiet"], check=True)
        subprocess.run([DIAMOND_BIN, "makedb", "--in", str(sb_fa), "--db", str(sb_db), "--quiet"], check=True)
        zm2sb = _run_diamond_best(zm_fa, sb_db, tp / "zm2sb.tsv", pident_min=40.0, evalue_max=1e-10, max_target_seqs=1)
        sb2zm = _run_diamond_best(sb_fa, zm_db, tp / "sb2zm.tsv", pident_min=40.0, evalue_max=1e-10, max_target_seqs=1)

    rows = []
    for zm_g, (sb_g, bs_f, pi_f) in sorted(zm2sb.items()):
        rev = sb2zm.get(sb_g)
        if rev is not None and rev[0] == zm_g:
            rows.append(
                {
                    "zm_gene_id": zm_g,
                    "sb_gene_id": sb_g,
                    "bitscore_fwd": float(bs_f),
                    "pident_fwd": float(pi_f),
                }
            )
    out_df = pd.DataFrame(rows)
    out_df.to_parquet(cache_p, index=False)
    print(f"[rbh] Cached {len(out_df)} 1:1 Zm->Sb RBH pairs -> {cache_p}", flush=True)
    return dict(zip(out_df["zm_gene_id"].astype(str), out_df["sb_gene_id"].astype(str)))


def _load_zma_d_to_eb() -> dict[str, str]:
    d_to_eb: dict[str, str] = {}
    with gzip.open(ZMA_ID_CONV, "rt", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if not line or line[0] == "#":
                continue
            p = line.rstrip("\n").split("\t")
            if len(p) < 3:
                continue
            if p[0].startswith("Zm00001eb") and p[2].startswith("Zm00001d"):
                d_to_eb[p[2].split("_")[0].strip()] = p[0].strip()
            elif p[2].startswith("Zm00001eb") and p[0].startswith("Zm00001d"):
                d_to_eb[p[0].split("_")[0].strip()] = p[2].strip()
    return d_to_eb


def _allocate_metacells(cluster_counts: dict[int, int], total_mc: int = N_METACELLS) -> dict[int, int]:
    """Allocate exactly `total_mc` metacells proportionally across clusters (min 1 each)."""
    clusters = sorted(cluster_counts.keys())
    n_cl = len(clusters)
    assert n_cl <= total_mc, f"Too many clusters ({n_cl}) for {total_mc} metacells"
    alloc = {c: 1 for c in clusters}
    rem = total_mc - n_cl
    if rem <= 0:
        return alloc
    tot_cells = sum(cluster_counts[c] for c in clusters)
    # Largest-remainder allocation on excess cells proportional to cluster size
    raw_extra = {c: rem * (cluster_counts[c] / tot_cells) for c in clusters}
    floors = {c: int(np.floor(raw_extra[c])) for c in clusters}
    for c in clusters:
        alloc[c] += floors[c]
    left = rem - sum(floors.values())
    order = sorted(clusters, key=lambda c: (-(raw_extra[c] - floors[c]), -cluster_counts[c], c))
    for c in order[:left]:
        alloc[c] += 1
    assert sum(alloc.values()) == total_mc
    return alloc


def _get_sorghum_panplant_table(pp_tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Transfer PanPlant orthogroup/cluster membership to sorghum_bicolor via DIAMOND."""
    cache_p = CACHE_DIR / "sorghum_bicolor_panplant_og_s4.parquet"
    if cache_p.exists():
        return pd.read_parquet(cache_p)

    print("[panplant] Transferring PanPlant complexes to sorghum_bicolor...", flush=True)
    ref_keys = ("arath", "orysj", "sollc", "soybn", "maize")
    ref_proteomes = {
        "arath": pd.read_parquet(CACHE_DIR / "arabidopsis_thaliana_cds_v1.parquet", columns=["gene_id", "prot_seq"]),
        "orysj": pd.read_parquet(CACHE_DIR / "oryza_sativa_cds_v1.parquet", columns=["gene_id", "prot_seq"]),
        "sollc": pd.read_parquet(CACHE_DIR / "solanum_lycopersicum_cds_v1.parquet", columns=["gene_id", "prot_seq"]),
        "soybn": pd.read_parquet(CACHE_DIR / "glycine_max_cds_v1.parquet", columns=["gene_id", "prot_seq"]),
        "maize": pd.read_parquet(CACHE_DIR / "zea_mays_cds_v1.parquet", columns=["gene_id", "prot_seq"]),
    }
    ref_map: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for rk in ref_keys:
        sub = pp_tables[rk]
        for gid, oid, cid in zip(sub["gene_id"], sub["ID"], sub["cluster_id"]):
            ref_map[f"{rk}:{gid}"].append((str(oid), int(cid)))

    sb_df = pd.read_parquet(CACHE_DIR / "sorghum_bicolor_cds_v1.parquet", columns=["gene_id", "prot_seq"])
    with tempfile.TemporaryDirectory() as tmp:
        tp = Path(tmp)
        ref_fa, ref_db, q_fa, out_tsv = tp / "ref.fa", tp / "ref.dmnd", tp / "sb.fa", tp / "sb.tsv"
        with ref_fa.open("w", encoding="utf-8") as fh:
            for rk in ref_keys:
                df_r = ref_proteomes[rk]
                for gid, pr in zip(df_r["gene_id"], df_r["prot_seq"]):
                    rid = f"{rk}:{gid}"
                    if rid not in ref_map:
                        continue
                    cpr = str(pr).replace("*", "").strip()
                    if len(cpr) >= 20:
                        fh.write(f">{rid}\n{cpr}\n")
        _write_fasta(sb_df, q_fa)
        subprocess.run([DIAMOND_BIN, "makedb", "--in", str(ref_fa), "--db", str(ref_db), "--quiet"], check=True)
        best = _run_diamond_best(q_fa, ref_db, out_tsv, pident_min=40.0, evalue_max=1e-10, max_target_seqs=3)

    rows = []
    for q, (s, _, _) in sorted(best.items()):
        for oid, cid in ref_map.get(s, []):
            rows.append({"ID": oid, "gene_id": q, "cluster_id": cid})
    out_df = pd.DataFrame(rows).drop_duplicates(["gene_id", "cluster_id"]).reset_index(drop=True)
    out_df.to_parquet(cache_p, index=False)
    print(f"[panplant] Cached {len(out_df)} sorghum PanPlant gene-cluster rows -> {cache_p}", flush=True)
    return out_df


def _build_sorghum_part_a() -> dict[str, Any]:
    data_dir = TASK_DIR / "tests" / "dev_blind" / "sorghum_bicolor"
    truth_dir = TASK_DIR / "tests" / "dev_hidden_truth" / "sorghum_bicolor"
    rna_out = data_dir / "scrna_metacells.parquet"
    cplx_out = data_dir / "complex_prior.parquet"
    truth_out = truth_dir / "cell_dosage_truth.parquet"

    if rna_out.exists() and cplx_out.exists() and truth_out.exists():
        tdf = pd.read_parquet(truth_out)
        if "is_complex_masked" in tdf.columns:
            print("[skip/idempotent] sorghum_bicolor Part A already built and S3-v9 masked.", flush=True)
            prov = json.loads(PROV_PATH.read_text(encoding="utf-8")) if PROV_PATH.exists() else {}
            return prov.get("s4_aim1_alignment", {}).get("sorghum_part_a", {"status": "skipped_idempotent"})

    print("\n=== Part A: Building real 50-MC scRNA + PanPlant + 50%-masked truth for sorghum_bicolor ===", flush=True)
    # 1. Exact raw <-> hashed gene_id mapping verified against genes.parquet
    raw_cds = pd.read_parquet(CACHE_DIR / "sorghum_bicolor_cds_v1.parquet", columns=["gene_id"])
    raw_genes = sorted(raw_cds["gene_id"].astype(str).unique().tolist())
    valid_raw_set = set(raw_genes)
    raw_to_hash = {g: _hash_id("GENE", SORGHUM_SALT, g) for g in raw_genes}
    hash_to_raw = {v: k for k, v in raw_to_hash.items()}
    pub_genes_set = set(pd.read_parquet(data_dir / "genes.parquet", columns=["gene_id"])["gene_id"].astype(str))
    assert set(raw_to_hash.values()) == pub_genes_set, "sorghum_bicolor hash mismatch vs genes.parquet"

    # 2. Load GSE225118 metadata + dgCMatrix (Seurat LogNormalize scale=1e4)
    meta = pd.read_csv(GSE225118_META)
    sb_meta = meta[meta["Species"] == "Sorghum"].copy()
    sb_meta["barcode"] = sb_meta["X"].astype(str)
    sb_meta["cluster"] = sb_meta["seurat_clusters"].astype(int)
    bc_to_cluster = dict(zip(sb_meta["barcode"], sb_meta["cluster"]))
    print(f"[gse225118] Loaded {len(sb_meta)} Sorghum cells across {sb_meta['cluster'].nunique()} clusters.", flush=True)

    with gzip.open(GSE225118_RDATA, "rb") as fh:
        conv = rdata.conversion.convert(rdata.parser.parse_data(fh.read()))
    mat = conv[list(conv.keys())[0]]
    n_rows, n_cols = int(mat.Dim[0]), int(mat.Dim[1])
    rownames = [str(x) for x in mat.Dimnames[0]]
    colnames = [str(x) for x in mat.Dimnames[1]]
    csc_full = sparse.csc_matrix(
        (np.asarray(mat.x, dtype=np.float32), np.asarray(mat.i, dtype=np.int32), np.asarray(mat.p, dtype=np.int64)),
        shape=(n_rows, n_cols),
    )

    sb_col_indices = [j for j, c in enumerate(colnames) if c in bc_to_cluster]
    sb_clusters = np.array([bc_to_cluster[colnames[j]] for j in sb_col_indices], dtype=np.int32)
    assert len(sb_col_indices) == len(sb_meta), f"Expected {len(sb_meta)} matched cells, got {len(sb_col_indices)}"

    # Subset to Sorghum cells (genes x 13,299 cells)
    csc_sb = csc_full[:, sb_col_indices].tocsr()
    del csc_full, mat, conv
    row_nnz = np.diff(csc_sb.indptr)
    row_sum = np.asarray(csc_sb.sum(axis=1)).ravel()

    # 3. Map SORBI-* direct + Zm00001d* -> Zm00001eb* -> 1:1 DIAMOND RBH SORBI_3*
    d_to_eb = _load_zma_d_to_eb()
    zm_to_sb_rbh = _get_sorghum_zm_rbh()

    direct_hits: dict[str, tuple[int, float]] = {}  # sb_gene -> (row_idx, row_sum)
    ortho_candidates: dict[str, tuple[int, float]] = {}
    for ridx, rname in enumerate(rownames):
        if row_nnz[ridx] == 0:
            continue
        rsum = float(row_sum[ridx])
        if rname.startswith("SORBI-"):
            sg = rname.replace("SORBI-", "SORBI_")
            if sg in valid_raw_set:
                prev = direct_hits.get(sg)
                if prev is None or rsum > prev[1]:
                    direct_hits[sg] = (ridx, rsum)
        elif rname.startswith("Zm00001d"):
            eb = d_to_eb.get(rname.split("_")[0])
            if eb is None:
                continue
            sg = zm_to_sb_rbh.get(eb)
            if sg is None or sg not in valid_raw_set or sg in direct_hits:
                continue
            prev = ortho_candidates.get(sg)
            if prev is None or rsum > prev[1]:
                ortho_candidates[sg] = (ridx, rsum)

    selected_items: list[tuple[str, int, str]] = []
    for sg, (ridx, _) in sorted(direct_hits.items()):
        selected_items.append((sg, ridx, "direct"))
    for sg, (ridx, _) in sorted(ortho_candidates.items()):
        if sg not in direct_hits:
            selected_items.append((sg, ridx, "zm_rbh"))
    selected_items.sort(key=lambda t: t[0])

    n_direct = sum(1 for _, _, src in selected_items if src == "direct")
    n_rbh = sum(1 for _, _, src in selected_items if src == "zm_rbh")
    print(f"[map] Mapped {len(selected_items)} Sorghum genes (direct={n_direct}, zm_rbh={n_rbh})", flush=True)
    assert len(selected_items) >= 15000, f"Too few mapped Sorghum genes: {len(selected_items)}"

    mapped_gene_ids = [t[0] for t in selected_items]
    mapped_row_idx = np.array([t[1] for t in selected_items], dtype=np.int32)
    expr_log_norm = csc_sb[mapped_row_idx, :].tocsc()  # (n_mapped_genes, 13299) Seurat ln(1 + 1e4*c/N)
    del csc_sb

    # 4. Deterministic 50-metacell partitioning across 19 seurat_clusters
    cl_counts = {int(c): int(np.sum(sb_clusters == c)) for c in sorted(np.unique(sb_clusters))}
    alloc = _allocate_metacells(cl_counts, total_mc=N_METACELLS)
    print(f"[metacells] Allocation across {len(alloc)} clusters (sum={sum(alloc.values())}): {alloc}", flush=True)

    # Build linear CPM matrix (expm1(x) * 100.0) in sparse form to average accurately across cells
    expr_cpm = expr_log_norm.copy()
    expr_cpm.data = np.expm1(expr_cpm.data.astype(np.float64)).astype(np.float32) * 100.0

    # Prepare cell-by-gene matrix slice per cluster for deterministic SVD + KMeans splitting
    expr_log_csc = expr_log_norm
    del expr_log_norm

    mc_cols_data: list[np.ndarray] = []
    mc_cell_counts: list[int] = []
    for cl in sorted(alloc.keys()):
        k = alloc[cl]
        cidx = np.flatnonzero(sb_clusters == cl)
        if k == 1 or len(cidx) <= k:
            sub_groups = [cidx]
        else:
            X_cl = expr_log_csc[:, cidx].T  # (n_cl_cells, n_genes)
            n_comp = min(20, X_cl.shape[0] - 1, X_cl.shape[1] - 1)
            if n_comp >= 2:
                svd = TruncatedSVD(n_components=n_comp, random_state=SEED)
                Z = svd.fit_transform(X_cl)
                if np.std(Z[:, 0]) < 1e-8:
                    labels = np.floor(np.linspace(0, k - 1e-9, len(cidx))).astype(int)
                else:
                    km = KMeans(n_clusters=k, random_state=SEED, n_init=10)
                    labels = km.fit_predict(Z)
            else:
                labels = np.floor(np.linspace(0, k - 1e-9, len(cidx))).astype(int)
            # Re-order subcluster indices deterministically by mean PC1 / cell count
            sub_groups = []
            for lab in range(k):
                members = cidx[labels == lab]
                if len(members) > 0:
                    sub_groups.append(members)
            # Guarantee exact k groups if KMeans dropped an empty cluster
            if len(sub_groups) < k:
                chunks = np.array_split(cidx, k)
                sub_groups = [ch for ch in chunks if len(ch) > 0]

        for grp in sub_groups:
            mean_cpm = np.asarray(expr_cpm[:, grp].mean(axis=1)).ravel().astype(np.float64)
            mc_vec = np.log2(1.0 + np.maximum(0.0, mean_cpm)).astype(np.float32)
            mc_cols_data.append(mc_vec)
            mc_cell_counts.append(int(len(grp)))

    assert len(mc_cols_data) == N_METACELLS, f"Expected {N_METACELLS} metacells, got {len(mc_cols_data)}"
    anon_mc = [f"MC{i:02d}" for i in range(N_METACELLS)]
    expr_mat = np.column_stack(mc_cols_data).astype(np.float32)  # (n_genes, 50)
    active_frac_overall = float(np.mean(expr_mat > EXPR_ACTIVE_THRESH))
    print(
        f"[metacells] Built shape={expr_mat.shape}, min={expr_mat.min():.3f}, "
        f"p50={np.median(expr_mat):.3f}, p90={np.quantile(expr_mat, 0.9):.3f}, "
        f"max={expr_mat.max():.3f}, frac>{EXPR_ACTIVE_THRESH}={active_frac_overall:.3f}, "
        f"cells/MC=[{min(mc_cell_counts)}..{max(mc_cell_counts)}]",
        flush=True,
    )

    pub_rna = pd.DataFrame(expr_mat, columns=anon_mc)
    pub_rna.insert(0, "gene_id", [raw_to_hash[g] for g in mapped_gene_ids])
    pub_rna = pub_rna.sort_values("gene_id").reset_index(drop=True)
    pub_rna.to_parquet(rna_out, index=False)

    # 5. Build PanPlant complex_prior.parquet + cell_dosage_truth.parquet (exact S3-v8 B1 logic)
    pp_tables = _load_panplant_species_tables()
    sb_pp = _get_sorghum_panplant_table(pp_tables)

    gt_df = pd.read_parquet(truth_dir / "gene_truth.parquet")
    wgd_raw_genes = sorted(
        hash_to_raw[h] for h in gt_df.loc[gt_df["dup_mode"] == "WGD_OHNOLOG", "gene_id"].astype(str)
    )
    wp_df = pd.read_parquet(truth_dir / "wgd_pairs_truth.parquet")
    wgd_sister_adj: dict[str, set[str]] = defaultdict(set)
    wgd_sister_pairs: set[tuple[str, str]] = set()
    for ha, hb in zip(wp_df["gene_a"].astype(str), wp_df["gene_b"].astype(str)):
        ra, rb = hash_to_raw.get(ha), hash_to_raw.get(hb)
        if ra and rb and ra != rb:
            wgd_sister_adj[ra].add(rb)
            wgd_sister_adj[rb].add(ra)
            wgd_sister_pairs.add((min(ra, rb), max(ra, rb)))

    edges_raw = _build_complex_prior_edges(sb_pp, valid_raw_set, wgd_sister_pairs)
    cp_orig = (
        pd.DataFrame(
            {
                "gene_id": edges_raw["gene_id"].map(raw_to_hash),
                "partner_gene_id": edges_raw["partner_gene_id"].map(raw_to_hash),
                "cluster_id": edges_raw["cluster_id"].astype(np.int32),
            }
        )
        .sort_values(["gene_id", "partner_gene_id", "cluster_id"])
        .reset_index(drop=True)
    )

    rna_idx = {g: i for i, g in enumerate(mapped_gene_ids)}
    partner_adj: dict[str, list[int]] = defaultdict(list)
    for ga, gb in zip(edges_raw["gene_id"].astype(str), edges_raw["partner_gene_id"].astype(str)):
        if ga in rna_idx and gb in rna_idx:
            partner_adj[ga].append(rna_idx[gb])
    partner_adj_u: dict[str, np.ndarray] = {k: np.array(sorted(set(v)), dtype=np.int32) for k, v in partner_adj.items()}

    pair_a_list, pair_b_list = [], []
    for g in wgd_raw_genes:
        if g in rna_idx and g in partner_adj_u:
            ig = rna_idx[g]
            for ip in partner_adj_u[g]:
                pair_a_list.append(ig)
                pair_b_list.append(int(ip))
    partner_corr_map: dict[tuple[int, int], float] = {}
    if pair_a_list:
        corrs = _rowwise_pearson_pairs(
            expr_mat.astype(np.float64),
            np.array(pair_a_list, dtype=np.int32),
            np.array(pair_b_list, dtype=np.int32),
        )
        for ia, ib, cv in zip(pair_a_list, pair_b_list, corrs):
            partner_corr_map[(ia, ib)] = float(cv)

    sis_a_list, sis_b_list = [], []
    wgd_sis_idx: dict[str, list[int]] = {}
    for g in wgd_raw_genes:
        if g in rna_idx:
            s_idxs = sorted({rna_idx[s] for s in wgd_sister_adj.get(g, ()) if s in rna_idx})
            if s_idxs:
                wgd_sis_idx[g] = s_idxs
                ig = rna_idx[g]
                for is_ in s_idxs:
                    sis_a_list.append(ig)
                    sis_b_list.append(is_)
    sis_corr_map: dict[tuple[int, int], float] = {}
    if sis_a_list:
        scorr = _rowwise_pearson_pairs(
            expr_mat.astype(np.float64),
            np.array(sis_a_list, dtype=np.int32),
            np.array(sis_b_list, dtype=np.int32),
        )
        for ia, ib, cv in zip(sis_a_list, sis_b_list, scorr):
            sis_corr_map[(ia, ib)] = float(cv)

    active_mat = expr_mat > EXPR_ACTIVE_THRESH
    breadth_vec = active_mat.mean(axis=1).astype(np.float64)
    rows_g, rows_mc, rows_zone, rows_cplx, rows_paf, rows_sco, rows_br = [], [], [], [], [], [], []
    for g in wgd_raw_genes:
        ig = rna_idx.get(g)
        if ig is None:
            continue
        act_mcs = np.flatnonzero(active_mat[ig])
        if len(act_mcs) == 0:
            continue
        p_idxs = partner_adj_u.get(g)
        in_cplx = 1 if (p_idxs is not None and len(p_idxs) > 0) else 0
        br = float(breadth_vec[ig])
        gh = raw_to_hash[g]
        if in_cplx:
            p_act = active_mat[p_idxs]
            p_fracs = p_act.mean(axis=0)
            p_corrs = np.array([partner_corr_map.get((ig, int(ip)), 0.0) for ip in p_idxs], dtype=np.float64)
            gene_partner_corr_all = float(np.mean(p_corrs))
        else:
            p_fracs = p_act = p_corrs = None
            gene_partner_corr_all = 0.0
        s_idxs = wgd_sis_idx.get(g, [])
        if s_idxs:
            s_corrs_ok = np.array([sis_corr_map.get((ig, is_), 0.0) >= PARTIAL_SISTER_CORR_MIN for is_ in s_idxs], dtype=bool)
            s_act = active_mat[np.array(s_idxs, dtype=np.int32)]
            sis_co_vec = np.any(s_act[s_corrs_ok], axis=0) if np.any(s_corrs_ok) else np.zeros(N_METACELLS, dtype=bool)
        else:
            sis_co_vec = np.zeros(N_METACELLS, dtype=bool)

        for m in act_mcs:
            mi = int(m)
            paf = float(p_fracs[mi]) if in_cplx else 0.0
            sco = 1 if sis_co_vec[mi] else 0
            if in_cplx:
                am = p_act[:, mi]
                eff_corr = float(np.mean(p_corrs[am])) if np.any(am) else gene_partner_corr_all
                zone = "LOCKED" if (paf >= LOCKED_PARTNER_ACTIVE_FRAC and eff_corr >= LOCKED_PARTNER_CORR_MIN) else "PARTIAL"
            else:
                zone = "PARTIAL" if sco == 1 else "RELAXED"
            rows_g.append(gh)
            rows_mc.append(anon_mc[mi])
            rows_zone.append(zone)
            rows_cplx.append(in_cplx)
            rows_paf.append(round(paf, 4))
            rows_sco.append(sco)
            rows_br.append(round(br, 4))

    full_df = pd.DataFrame(
        {
            "gene_id": rows_g,
            "metacell_id": rows_mc,
            "dosage_zone": rows_zone,
            "in_complex": np.array(rows_cplx, dtype=np.int8),
            "partner_active_frac": np.array(rows_paf, dtype=np.float32),
            "sister_coexpr_active": np.array(rows_sco, dtype=np.int8),
            "gene_expr_breadth": np.array(rows_br, dtype=np.float32),
        }
    )
    raw_counts = full_df["dosage_zone"].value_counts().to_dict()
    raw_total = len(full_df)
    if raw_total > MAX_CELL_ROWS_PER_SPECIES:
        rng = np.random.default_rng(SEED + sum(ord(c) for c in "sorghum_bicolor"))
        locked_df = full_df[full_df["dosage_zone"] == "LOCKED"]
        other_df = full_df[full_df["dosage_zone"] != "LOCKED"]
        keep_parts = []
        max_locked = min(len(locked_df), int(0.40 * MAX_CELL_ROWS_PER_SPECIES))
        if len(locked_df) > max_locked:
            idx = np.sort(rng.choice(len(locked_df), size=max_locked, replace=False))
            keep_parts.append(locked_df.iloc[idx])
        else:
            keep_parts.append(locked_df)
        rem = MAX_CELL_ROWS_PER_SPECIES - len(keep_parts[0])
        other_counts = other_df["dosage_zone"].value_counts().to_dict()
        other_tot = len(other_df)
        for cls_name in ("PARTIAL", "RELAXED"):
            cdf = other_df[other_df["dosage_zone"] == cls_name]
            target = int(round(rem * (other_counts.get(cls_name, 0) / max(other_tot, 1))))
            target = min(len(cdf), max(1, target))
            if len(cdf) > target:
                idx = np.sort(rng.choice(len(cdf), size=target, replace=False))
                keep_parts.append(cdf.iloc[idx])
            else:
                keep_parts.append(cdf)
        truth_df = pd.concat(keep_parts, ignore_index=True).sort_values(["gene_id", "metacell_id"]).reset_index(drop=True)
    else:
        truth_df = full_df.sort_values(["gene_id", "metacell_id"]).reset_index(drop=True)

    # 6. Apply exact S3-v9 50% cluster_id masking
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    bk_p = BACKUP_DIR / "sorghum_bicolor_complex_prior_unmasked.parquet"
    if not bk_p.exists():
        cp_orig.to_parquet(bk_p, index=False)

    orig_clusters = np.array(sorted(cp_orig["cluster_id"].unique()))
    n_cl = len(orig_clusters)
    n_mask = int(n_cl * MASK_FRAC)
    rng_m = np.random.default_rng(MASK_SEED)
    masked_cl_set = {int(c) for c in np.sort(rng_m.choice(orig_clusters, size=n_mask, replace=False)).tolist()}
    cp_masked = cp_orig[cp_orig["cluster_id"].isin(masked_cl_set)].copy()
    cp_kept = cp_orig[~cp_orig["cluster_id"].isin(masked_cl_set)].reset_index(drop=True)
    masked_genes = set(cp_masked["gene_id"].astype(str)) | set(cp_masked["partner_gene_id"].astype(str))
    kept_genes = set(cp_kept["gene_id"].astype(str)) | set(cp_kept["partner_gene_id"].astype(str))
    orig_genes = set(cp_orig["gene_id"].astype(str)) | set(cp_orig["partner_gene_id"].astype(str))

    truth_new = truth_df.copy()
    truth_new["is_complex_masked"] = truth_new["gene_id"].astype(str).isin(masked_genes).astype(np.int8)

    masked_sub = truth_new[truth_new["is_complex_masked"] == 1]
    masked_zone_counts = {z: int((masked_sub["dosage_zone"].astype(str) == z).sum()) for z in DOSAGE_ZONES}
    eval_sub = _eval_unannotated_subset(truth_new)
    naive_before = _naive_formula_scores(eval_sub, orig_genes)
    naive_after = _naive_formula_scores(eval_sub, kept_genes)

    print(
        f"[sorghum] raw={raw_counts} -> eval={truth_new['dosage_zone'].value_counts().to_dict()} "
        f"| clusters {len(masked_cl_set)}/{n_cl} masked ({len(masked_cl_set)/n_cl:.3f}) "
        f"| masked_counts={masked_zone_counts} "
        f"| naive(pure)={naive_before['pure_cplx_macro_f1']}->{naive_after['pure_cplx_macro_f1']} "
        f"| naive(cplx+sis)={naive_before['cplx_plus_sister_macro_f1']}->{naive_after['cplx_plus_sister_macro_f1']}",
        flush=True,
    )

    assert len(cp_kept) >= 200
    assert 0.48 <= len(masked_cl_set) / max(n_cl, 1) <= 0.52
    assert masked_zone_counts["LOCKED"] >= 500, f"Too few masked LOCKED rows: {masked_zone_counts}"
    assert masked_zone_counts["PARTIAL"] >= 50, f"Too few masked PARTIAL rows: {masked_zone_counts}"
    assert naive_after["pure_cplx_macro_f1"] < 0.70
    assert naive_after["cplx_plus_sister_macro_f1"] < 0.70

    cp_kept.to_parquet(cplx_out, index=False)
    truth_new.to_parquet(truth_out, index=False)

    return {
        "scrna_source": "GSE225118 (Guillotin et al. 2023 Nature; 13,299 Sorghum cells, 19 clusters -> 50 MC log2(1+CPM))",
        "n_genes_mapped_total": len(selected_items),
        "n_genes_direct_sorbi": n_direct,
        "n_genes_zm_rbh": n_rbh,
        "scrna_gene_overlap_pct": round(100.0 * len(selected_items) / len(pub_genes_set), 2),
        "active_frac_gt_0p5": round(active_frac_overall, 4),
        "cells_per_metacell_range": [min(mc_cell_counts), max(mc_cell_counts)],
        "raw_total_rows": raw_total,
        "raw_class_counts": {z: int(raw_counts.get(z, 0)) for z in DOSAGE_ZONES},
        "eval_total_rows": int(len(truth_new)),
        "eval_class_counts": {z: int((truth_new["dosage_zone"] == z).sum()) for z in DOSAGE_ZONES},
        "orig_clusters": int(n_cl),
        "masked_clusters": int(len(masked_cl_set)),
        "kept_clusters": int(n_cl - len(masked_cl_set)),
        "masked_cluster_frac": round(len(masked_cl_set) / n_cl, 4),
        "orig_edges": int(len(cp_orig)),
        "kept_edges": int(len(cp_kept)),
        "truth_masked_rows": int(len(masked_sub)),
        "truth_masked_class_counts": masked_zone_counts,
        "naive_before_mask": naive_before,
        "naive_after_mask": naive_after,
        "backup_path": str(bk_p),
    }


def _compute_phylostratum_cached(sp: str, ref_dbs: dict[str, Path], tmp_dir: Path) -> pd.DataFrame:
    """Expression-independent, truth-free phylostratum_tier (0..4) per raw gene_id.

    Queries tiers sequentially on unassigned genes only (fast & exact at evalue<=1e-10).
    """
    cache_p = CACHE_DIR / f"{sp}_phylostratum_s4.parquet"
    if cache_p.exists():
        return pd.read_parquet(cache_p)

    cds_df = pd.read_parquet(CACHE_DIR / f"{sp}_cds_v1.parquet", columns=["gene_id", "prot_seq"])
    genes = sorted(cds_df["gene_id"].astype(str).unique().tolist())
    prot_map = dict(zip(cds_df["gene_id"].astype(str), cds_df["prot_seq"].astype(str)))
    tier_map: dict[str, int] = {}

    def _query_remaining(rem_genes: list[str], db_path: Path, tag: str, tier_val: int, sensitive: bool) -> list[str]:
        if not rem_genes:
            return []
        q_fa = tmp_dir / f"{sp}_{tag}.fa"
        with q_fa.open("w", encoding="utf-8") as fh:
            for g in rem_genes:
                cpr = prot_map.get(g, "").replace("*", "").strip()
                if len(cpr) >= 20:
                    fh.write(f">{g}\n{cpr}\n")
        hits = set(_run_diamond_best(q_fa, db_path, tmp_dir / f"{sp}_{tag}.tsv", evalue_max=1e-10, sensitive=sensitive).keys())
        for g in hits:
            tier_map[g] = tier_val
        return [g for g in rem_genes if g not in hits]

    clade = SP_CLADE[sp]
    rem = list(genes)
    # Tier 0: combined ancient land-plant DB (P. patens + S. moellendorffii)
    rem = _query_remaining(rem, ref_dbs["__tier0__"], "t0", 0, sensitive=False)
    # Tier 1: combined basal angiosperm DB (A. trichopoda + N. colorata)
    rem = _query_remaining(rem, ref_dbs["__tier1__"], "t1", 1, sensitive=False)
    # Tier 2: cross-clade angiosperm DB
    rem = _query_remaining(rem, ref_dbs["__dicot_cross__" if clade == "dicot" else "__monocot_cross__"], "t2", 2, sensitive=False)
    # Tier 3: non-focal within-clade species
    within_key = "dicot_within" if clade == "dicot" else "monocot_within"
    for r in PHYLO_REFS[within_key]:
        if r == sp or not rem:
            continue
        rem = _query_remaining(rem, ref_dbs[r], f"t3_{r}", 3, sensitive=False)

    tiers = np.array([tier_map.get(g, 4) for g in genes], dtype=np.int8)
    out_df = pd.DataFrame({"raw_gene_id": genes, "phylostratum_tier": tiers})
    out_df.to_parquet(cache_p, index=False)
    print(f"[phylo] {sp:22s}: tier counts={pd.Series(tiers).value_counts().sort_index().to_dict()}", flush=True)
    return out_df


def _parse_tomato100_sv_counts(valid_raw_genes: set[str]) -> dict[str, int]:
    """Count Alonge 2020 100-Tomato SVs overlapping gene body or ±2 kb flanks (genes, 5utr_1k..2k, 3utr_1k..2k)."""
    if not TOMATO100_VCF.exists():
        raise FileNotFoundError(f"Missing Tomato100 merged SV VCF: {TOMATO100_VCF}")
    target_keys = {"genes", "5utr_1k", "5utr_2k", "3utr_1k", "3utr_2k"}
    counts: dict[str, int] = defaultdict(int)
    n_sv = 0
    with gzip.open(TOMATO100_VCF, "rt", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if not line or line[0] == "#":
                continue
            parts = line.split("\t", 8)
            if len(parts) < 8:
                continue
            n_sv += 1
            info = parts[7]
            hit_genes_this_sv: set[str] = set()
            for tok in info.split(";"):
                if "=" not in tok:
                    continue
                k, v = tok.split("=", 1)
                if k in target_keys:
                    for gm in ITAG_GENE_RE.findall(v):
                        if gm in valid_raw_genes:
                            hit_genes_this_sv.add(gm)
            for gm in hit_genes_this_sv:
                counts[gm] += 1
    print(f"[tomato100] Parsed {n_sv:,} SVs; {len(counts):,} / {len(valid_raw_genes):,} ITAG genes have >=1 SV in body/±2kb", flush=True)
    return dict(counts)


def _build_part_b_evo_priors(skip_tomato_cnv: bool = False) -> dict[str, Any]:
    print("\n=== Part B: Building leak-free evolutionary_priors.parquet for all 7 Aim 1 scRNA species ===", flush=True)
    sp_to_salt = {
        "arabidopsis_thaliana": "WGD_V2_TRAIN_ARABIDOPSIS_THALIANA",
        "oryza_sativa": "WGD_V2_TRAIN_ORYZA_SATIVA",
        "zea_mays": "WGD_V2_BLIND_ZEA_MAYS",
        "sorghum_bicolor": "WGD_V2_BLIND_SORGHUM_BICOLOR",
        "glycine_max": "WGD_V2_BLIND_GLYCINE_MAX",
        "solanum_lycopersicum": "WGD_V2_BLIND_SOLANUM_LYCOPERSICUM",
        "populus_trichocarpa": "WGD_V2_BLIND_POPULUS_TRICHOCARPA",
    }

    # Pre-check which species need DIAMOND phylostratum computation
    missing_phylo = [sp for sp in ALL_7_SCRNA if not (CACHE_DIR / f"{sp}_phylostratum_s4.parquet").exists()]
    phylo_dfs: dict[str, pd.DataFrame] = {}
    if missing_phylo:
        all_refs = sorted({r for vals in PHYLO_REFS.values() for r in vals})
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            ref_dbs: dict[str, Path] = {}
            ref_fastas: dict[str, Path] = {}
            for r in all_refs:
                r_df = pd.read_parquet(CACHE_DIR / f"{r}_cds_v1.parquet", columns=["gene_id", "prot_seq"])
                r_fa = tp / f"ref_{r}.fa"
                _write_fasta(r_df, r_fa)
                ref_fastas[r] = r_fa
                if r in PHYLO_REFS["dicot_within"] or r in PHYLO_REFS["monocot_within"]:
                    r_db = tp / f"ref_{r}.dmnd"
                    subprocess.run([DIAMOND_BIN, "makedb", "--in", str(r_fa), "--db", str(r_db), "--quiet"], check=True)
                    ref_dbs[r] = r_db
            for tag, members in (
                ("__tier0__", PHYLO_REFS["tier0_ancient"]),
                ("__tier1__", PHYLO_REFS["tier1_basal"]),
                ("__dicot_cross__", PHYLO_REFS["dicot_cross"]),
                ("__monocot_cross__", PHYLO_REFS["monocot_cross"]),
            ):
                comb_fa = tp / f"comb_{tag}.fa"
                with comb_fa.open("w", encoding="utf-8") as out_fh:
                    for m in members:
                        with ref_fastas[m].open("r", encoding="utf-8") as in_fh:
                            for line in in_fh:
                                if line.startswith(">"):
                                    out_fh.write(f">{m}:{line[1:]}")
                                else:
                                    out_fh.write(line)
                c_db = tp / f"comb_{tag}.dmnd"
                subprocess.run([DIAMOND_BIN, "makedb", "--in", str(comb_fa), "--db", str(c_db), "--quiet"], check=True)
                ref_dbs[tag] = c_db
            for sp in ALL_7_SCRNA:
                phylo_dfs[sp] = _compute_phylostratum_cached(sp, ref_dbs, tp)
    else:
        for sp in ALL_7_SCRNA:
            phylo_dfs[sp] = pd.read_parquet(CACHE_DIR / f"{sp}_phylostratum_s4.parquet")

    # Parse Tomato100 SV counts if VCF exists (and not skipped)
    tomato_sv_counts: dict[str, int] | None = None
    if not skip_tomato_cnv and TOMATO100_VCF.exists():
        sly_raw = set(
            pd.read_parquet(CACHE_DIR / "solanum_lycopersicum_cds_v1.parquet", columns=["gene_id"])["gene_id"].astype(str)
        )
        tomato_sv_counts = _parse_tomato100_sv_counts(sly_raw)
        if len(tomato_sv_counts) == 0:
            print("[tomato100] WARNING: 0 matched genes; setting has_cnv_prior=0 honestly.", flush=True)
            tomato_sv_counts = None

    summary: dict[str, Any] = {}
    for sp in ALL_7_SCRNA:
        split = "train" if sp in TRAIN_SCRNA else "dev"
        data_dir = (
            TASK_DIR / "environment" / "data" / "train_public" / sp
            if split == "train"
            else TASK_DIR / "tests" / "dev_blind" / sp
        )
        out_p = data_dir / "evolutionary_priors.parquet"
        salt = sp_to_salt[sp]
        pub_genes = set(pd.read_parquet(data_dir / "genes.parquet", columns=["gene_id"])["gene_id"].astype(str))
        ph_df = phylo_dfs[sp].copy()
        ph_df["gene_id"] = [_hash_id("GENE", salt, g) for g in ph_df["raw_gene_id"].astype(str)]
        assert set(ph_df["gene_id"]) == pub_genes, f"{sp}: evolutionary_priors gene_id mismatch vs genes.parquet"

        if sp == "solanum_lycopersicum" and tomato_sv_counts is not None:
            has_cnv = np.ones(len(ph_df), dtype=np.int8)
            sv_cnt = np.array([float(tomato_sv_counts.get(g, 0)) for g in ph_df["raw_gene_id"].astype(str)], dtype=np.float32)
            is_desert = np.where(sv_cnt == 0.0, 1, 0).astype(np.int8)
        else:
            has_cnv = np.zeros(len(ph_df), dtype=np.int8)
            sv_cnt = np.full(len(ph_df), np.nan, dtype=np.float32)
            is_desert = np.full(len(ph_df), -1, dtype=np.int8)

        ep_df = (
            pd.DataFrame(
                {
                    "gene_id": ph_df["gene_id"].astype(str),
                    "phylostratum_tier": ph_df["phylostratum_tier"].astype(np.int8),
                    "has_cnv_prior": has_cnv,
                    "cnv_sv_count": sv_cnt,
                    "is_cnv_desert": is_desert,
                }
            )
            .sort_values("gene_id")
            .reset_index(drop=True)
        )
        ep_df.to_parquet(out_p, index=False)

        tier_counts = {int(k): int(v) for k, v in ep_df["phylostratum_tier"].value_counts().sort_index().items()}
        summary[sp] = {
            "split": split,
            "n_genes": int(len(ep_df)),
            "phylostratum_counts": tier_counts,
            "has_cnv_prior": int(ep_df["has_cnv_prior"].iloc[0]),
            "n_cnv_desert": int((ep_df["is_cnv_desert"] == 1).sum()) if ep_df["has_cnv_prior"].iloc[0] == 1 else None,
            "n_cnv_nonzero": int((ep_df["is_cnv_desert"] == 0).sum()) if ep_df["has_cnv_prior"].iloc[0] == 1 else None,
            "bytes": int(out_p.stat().st_size),
        }
        print(
            f"  [{split:5s}] {sp:22s}: n={len(ep_df):5d}, tiers={tier_counts}, "
            f"has_cnv_prior={summary[sp]['has_cnv_prior']}, desert={summary[sp]['n_cnv_desert']}",
            flush=True,
        )

    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=("all", "a", "b"), default="all")
    parser.add_argument("--skip-tomato-cnv", action="store_true")
    args = parser.parse_args()

    # Snapshot existing train_public files to prove zero modification
    locked_train_files = []
    for sp in TRAIN_SCRNA:
        d = TASK_DIR / "environment" / "data" / "train_public" / sp
        for name in ("genes.parquet", "complex_prior.parquet", "cell_dosage_train_labels.parquet", "scrna_metacells.parquet"):
            p = d / name
            if p.exists():
                locked_train_files.append(p)
    before_hashes = {str(p): _file_sha256(p) for p in locked_train_files}

    prov = json.loads(PROV_PATH.read_text(encoding="utf-8"))
    s4_meta = dict(prov.get("s4_aim1_alignment", {}))

    if args.part in ("all", "a"):
        s4_meta["sorghum_part_a"] = _build_sorghum_part_a()
    if args.part in ("all", "b"):
        s4_meta["evolutionary_priors"] = _build_part_b_evo_priors(skip_tomato_cnv=args.skip_tomato_cnv)

    # Assert existing train_public files untouched
    for p_str, h0 in before_hashes.items():
        assert _file_sha256(Path(p_str)) == h0, f"Pre-existing train_public file modified: {p_str}"

    s4_meta["timestamp_utc"] = datetime.now(timezone.utc).isoformat()
    s4_meta["train_public_existing_files_untouched"] = True
    s4_meta["core_6_species_scrna_complete"] = True
    s4_meta["rice_sv_vcf_honestly_excluded"] = (
        "oryza_sativa_structural_variations.vcf.gz holds only 1,276 Gramene genetic_marker rows, not CNVs"
    )
    prov["s4_aim1_alignment"] = s4_meta
    if "sorghum_bicolor" in prov.get("species", {}) and "sorghum_part_a" in s4_meta:
        sp_a = s4_meta["sorghum_part_a"]
        if "eval_total_rows" in sp_a:
            prov["species"]["sorghum_bicolor"]["has_cell_dosage_3class"] = True
            prov["species"]["sorghum_bicolor"]["cell_dosage_eval_rows"] = sp_a["eval_total_rows"]
            prov["species"]["sorghum_bicolor"]["cell_dosage_eval_counts"] = sp_a["eval_class_counts"]
            prov["species"]["sorghum_bicolor"]["s3_v9_masked_clusters"] = sp_a["masked_clusters"]
            prov["species"]["sorghum_bicolor"]["s3_v9_kept_clusters"] = sp_a["kept_clusters"]
            prov["species"]["sorghum_bicolor"]["s3_v9_masked_truth_rows"] = sp_a["truth_masked_rows"]
    PROV_PATH.write_text(json.dumps(prov, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[manifest] Updated {PROV_PATH}", flush=True)


if __name__ == "__main__":
    main()
