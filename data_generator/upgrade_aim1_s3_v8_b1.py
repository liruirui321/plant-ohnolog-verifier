#!/usr/bin/env python3
"""S3-v8 Aim 1 B1 Upgrade Script:
  Task 1: PanPlant multi-clade complex de-biasing (adds Selaginella moellendorffii
          `selml` + Glycine max `soybn` to {arath, orysj, sollc} with clade-adaptive
          DIAMOND threshold pident>=35%, evalue<=1e-10 for moss & basal angiosperms).
  Task 2: Real 6-species Gene x Cell-type LOCKED / PARTIAL / RELAXED 3-class task
          inside Aim 1 (`plant-wgd-event-dating-v4`), using anonymized 50-metacell
          scRNA matrices + expression-independent PanPlant complex partner graphs.

Idempotent: caches UniProt xref mappings and DIAMOND transfers in SSD CACHE_DIR.
Never modifies existing byte-locked train_public v3 files or non-target tasks.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import re
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_generator.build_wgd_event_dating_v2 import _hash_id, _translate  # noqa: E402

SSD_DATA = Path("/Volumes/PortableSSD/plant-ohnolog-data")
CACHE_DIR = SSD_DATA / "cache"
RAW_DIR = Path("/Volumes/PortableSSD/rice_wgd_pilot/raw")
RICE_PROC = Path("/Volumes/PortableSSD/rice_wgd_pilot/processed")
ATH_PROC = SSD_DATA / "arabidopsis_thaliana" / "processed"
TASK_DIR = PROJECT_ROOT / "tasks" / "plant-wgd-event-dating-v4"

PANPLANT_MAP_CSV = RAW_DIR / "panplant_orthogroup_protID_mapping.csv"
PANPLANT_CLUSTERS_CSV = RAW_DIR / "panplant_clusters.csv"

SELML_CDS_FA = SSD_DATA / "selaginella_moellendorffii/reference/Selaginella_moellendorffii.v1.0.cds.all.fa.gz"
SOYBN_ENTREZ_TSV = SSD_DATA / "glycine_max/reference/Glycine_max.Glycine_max_v2.1.63.entrez.tsv.gz"
SOYBN_GFF3 = SSD_DATA / "glycine_max/reference/Glycine_max.Glycine_max_v2.1.63.gff3.gz"
OSA_ID_CONV = RAW_DIR / "plaza_id_conversion.osa.csv.gz"
ZMA_ID_CONV = SSD_DATA / "zea_mays/plaza/id_conversion.zma.csv.gz"
MCWHITE_ACC_ZIP = RAW_DIR / "mcwhite_accessory_files.zip"

NON_SEED_BASAL_SPECIES = (
    "physcomitrium_patens",
    "amborella_trichopoda",
    "nymphaea_colorata",
)

TRAIN_SCRNA_SPECIES = (
    ("arabidopsis_thaliana", "WGD_V2_TRAIN_ARABIDOPSIS_THALIANA"),
    ("oryza_sativa", "WGD_V2_TRAIN_ORYZA_SATIVA"),
)
DEV_SCRNA_SPECIES = (
    ("zea_mays", "WGD_V2_BLIND_ZEA_MAYS"),
    ("glycine_max", "WGD_V2_BLIND_GLYCINE_MAX"),
    ("solanum_lycopersicum", "WGD_V2_BLIND_SOLANUM_LYCOPERSICUM"),
    ("populus_trichocarpa", "WGD_V2_BLIND_POPULUS_TRICHOCARPA"),
)

# Uniform mechanistic Ori et al. (2016) thresholds across all 6 species
EXPR_ACTIVE_THRESH = 0.50
LOCKED_PARTNER_ACTIVE_FRAC = 0.50
LOCKED_PARTNER_CORR_MIN = 0.20
PARTIAL_SISTER_CORR_MIN = 0.15
MAX_CELL_ROWS_PER_SPECIES = 30000
N_METACELLS = 50
SEED = 20261222


def _fetch_uniprot_xrefs_cached(spec: str, accessions: list[str], cache_name: str) -> dict[str, dict[str, str]]:
    """Batch-fetch UniProt KEGG / EnsemblPlants / EMBL xrefs and cache on SSD."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_p = CACHE_DIR / cache_name
    if cache_p.exists():
        data = json.loads(cache_p.read_text(encoding="utf-8"))
        missing = [a for a in accessions if a not in data]
        if not missing:
            return data
    else:
        data = {}
        missing = list(accessions)

    print(f"[uniprot] Fetching {len(missing)} xrefs for {spec} (cached={len(data)})...", flush=True)
    batch_size = 100
    for i in range(0, len(missing), batch_size):
        batch = missing[i : i + batch_size]
        query = " OR ".join(f"accession:{a}" for a in batch)
        url = (
            "https://rest.uniprot.org/uniprotkb/search?query=("
            + urllib.parse.quote(query)
            + ")&fields=accession,gene_oln,xref_kegg,xref_ensemblplants,xref_embl&format=tsv&size=500"
        )
        for attempt in range(3):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "annealing-plant-verifier/1.0"})
                with urllib.request.urlopen(req, timeout=30) as resp:
                    lines = resp.read().decode("utf-8", errors="ignore").splitlines()
                for line in lines[1:]:
                    parts = line.split("\t")
                    if len(parts) >= 5:
                        acc = parts[0].strip()
                        data[acc] = {
                            "gene_oln": parts[1].strip(),
                            "kegg": parts[2].strip(),
                            "ensemblplants": parts[3].strip(),
                            "embl": parts[4].strip(),
                        }
                break
            except Exception as exc:
                if attempt == 2:
                    print(f"[uniprot] WARNING batch {i} failed: {exc}", flush=True)
                time.sleep(1.5 * (attempt + 1))
        for a in batch:
            data.setdefault(a, {"gene_oln": "", "kegg": "", "ensemblplants": "", "embl": ""})
        if (i // batch_size + 1) % 10 == 0 or i + batch_size >= len(missing):
            print(f"[uniprot]   {spec}: {min(i + batch_size, len(missing))}/{len(missing)}", flush=True)
            cache_p.write_text(json.dumps(data), encoding="utf-8")

    cache_p.write_text(json.dumps(data), encoding="utf-8")
    return data


def _load_selml_proteome() -> pd.DataFrame:
    """Parse Selaginella_moellendorffii.v1.0.cds.all.fa.gz into longest protein per SELMODRAFT gene."""
    cache_p = CACHE_DIR / "selaginella_moellendorffii_cds_v1.parquet"
    if cache_p.exists():
        return pd.read_parquet(cache_p)

    best: dict[str, tuple[str, str, str]] = {}
    cur_gid = ""
    cur_pid = ""
    buf: list[str] = []

    def _flush() -> None:
        if not cur_gid or not buf:
            return
        cds = "".join(buf).upper()
        if len(cds) < 60:
            return
        prev = best.get(cur_gid)
        if prev is None or len(cds) > len(prev[1]):
            prot = _translate(cds).replace("*", "")
            if len(prot) >= 20:
                best[cur_gid] = (cur_pid, cds, prot)

    with gzip.open(SELML_CDS_FA, "rt", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if line.startswith(">"):
                _flush()
                header = line[1:].strip()
                cur_pid = header.split()[0]
                m = re.search(r"gene:(\S+)", header)
                cur_gid = m.group(1) if m else cur_pid
                buf = []
            else:
                buf.append(line.strip())
    _flush()

    df = pd.DataFrame(
        [{"gene_id": gid, "prot_id": v[0], "cds_len": len(v[1]), "prot_seq": v[2]} for gid, v in sorted(best.items())]
    )
    df.to_parquet(cache_p, index=False)
    return df


def _load_soybn_id_tables() -> tuple[dict[str, str], dict[str, str]]:
    """Build protein_stable_id->gene_id and entrez_xref->gene_id for Glycine max v2.1."""
    prot_to_gene: dict[str, str] = {}
    entrez_to_gene: dict[str, str] = {}
    with gzip.open(SOYBN_ENTREZ_TSV, "rt", encoding="utf-8", errors="ignore") as fh:
        for i, line in enumerate(fh):
            if i == 0:
                continue
            p = line.rstrip("\n").split("\t")
            if len(p) >= 4:
                gid, pid, xref = p[0].strip(), p[2].strip(), p[3].strip()
                if gid:
                    if pid:
                        prot_to_gene[pid] = gid
                    if xref:
                        entrez_to_gene[xref] = gid
    # Supplement protein_stable_id -> gene_id from GFF3 (covers entries missing from entrez.tsv)
    if SOYBN_GFF3.exists():
        with gzip.open(SOYBN_GFF3, "rt", encoding="utf-8", errors="ignore") as fh:
            tx_to_gene: dict[str, str] = {}
            for line in fh:
                if not line or line[0] == "#":
                    continue
                p = line.split("\t")
                if len(p) < 9:
                    continue
                if p[2] == "mRNA":
                    tid, gid = "", ""
                    for kv in p[8].split(";"):
                        if kv.startswith("ID=transcript:"):
                            tid = kv[14:].strip()
                        elif kv.startswith("Parent=gene:"):
                            gid = kv[12:].strip()
                    if tid and gid:
                        tx_to_gene[tid] = gid
                elif p[2] == "CDS":
                    pid, tid = "", ""
                    for kv in p[8].split(";"):
                        if kv.startswith("protein_id="):
                            pid = kv[11:].strip()
                        elif kv.startswith("Parent=transcript:"):
                            tid = kv[18:].strip()
                    if pid and tid in tx_to_gene:
                        prot_to_gene.setdefault(pid, tx_to_gene[tid])
    return prot_to_gene, entrez_to_gene


def _load_panplant_species_tables() -> dict[str, pd.DataFrame]:
    """Return gene_id -> (ID [orthogroup], cluster_id [cut_415.8]) tables for 5 PanPlant species."""
    mp = pd.read_csv(PANPLANT_MAP_CSV)
    cl = pd.read_csv(PANPLANT_CLUSTERS_CSV)[["ID", "cut_415.8"]].rename(columns={"cut_415.8": "cluster_id"})
    cl["cluster_id"] = cl["cluster_id"].astype(int)
    cl_ids = set(cl["ID"].astype(str))
    mp_cl = mp[mp["ID"].isin(cl_ids)].copy()

    tables: dict[str, pd.DataFrame] = {}

    # 1. Arabidopsis thaliana (atnum)
    ath_genes = set(pd.read_parquet(CACHE_DIR / "arabidopsis_thaliana_cds_v1.parquet", columns=["gene_id"])["gene_id"].astype(str))
    ar = mp_cl[(mp_cl["spec"] == "arath") & (mp_cl["idtype"] == "atnum")][["ID", "ProteinID"]].rename(columns={"ProteinID": "gene_id"})
    ar = ar[ar["gene_id"].isin(ath_genes)].merge(cl, on="ID", how="inner").drop_duplicates(["gene_id", "ID", "cluster_id"])
    # Supplement from ath_complex_partners.tsv for any gene missing from atnum
    ath_cp = pd.read_csv(ATH_PROC / "ath_complex_partners.tsv", sep="\t")
    ar_extra = []
    for _, r in ath_cp.iterrows():
        gid = str(r["gene_id"]).strip()
        if gid not in ath_genes:
            continue
        for ctok in str(r["cluster_ids"]).split(","):
            ctok = ctok.strip()
            if ctok.isdigit():
                ar_extra.append({"ID": f"ATH_CP_{ctok}", "gene_id": gid, "cluster_id": int(ctok)})
    if ar_extra:
        ar_ex_df = pd.DataFrame(ar_extra)
        have_pairs = set(zip(ar["gene_id"], ar["cluster_id"]))
        ar_ex_df = ar_ex_df[~ar_ex_df.apply(lambda row: (row["gene_id"], row["cluster_id"]) in have_pairs, axis=1)]
        ar = pd.concat([ar, ar_ex_df], ignore_index=True)
    tables["arath"] = ar.drop_duplicates(["gene_id", "cluster_id"]).reset_index(drop=True)

    # 2. Oryza sativa (normalized genename OS->Os + rice_complex_partners.tsv via MSU->RAP)
    osa_genes = set(pd.read_parquet(CACHE_DIR / "oryza_sativa_cds_v1.parquet", columns=["gene_id"])["gene_id"].astype(str))
    msu2rap: dict[str, str] = {}
    with gzip.open(OSA_ID_CONV, "rt", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if line and line[0] != "#":
                p = line.rstrip("\n").split("\t")
                if len(p) >= 3 and p[1] == "MSU-ID" and p[0].strip() in osa_genes:
                    msu2rap[p[2].split(".")[0].strip()] = p[0].strip()
    os_df = mp_cl[(mp_cl["spec"] == "orysj") & (mp_cl["idtype"] == "genename")][["ID", "ProteinID"]].copy()
    os_df["gene_id"] = os_df["ProteinID"].astype(str).str.replace(r"^OS(\d+)G", r"Os\1g", regex=True)
    os_df = os_df[os_df["gene_id"].isin(osa_genes)][["ID", "gene_id"]].merge(cl, on="ID", how="inner")
    rice_cp = pd.read_csv(RICE_PROC / "rice_complex_partners.tsv", sep="\t")
    os_extra = []
    have_os = set(zip(os_df["gene_id"], os_df["cluster_id"]))
    for _, r in rice_cp.iterrows():
        rap = msu2rap.get(str(r["gene_id"]).split(".")[0].strip())
        if not rap:
            continue
        for ctok in str(r["cluster_ids"]).split(","):
            ctok = ctok.strip()
            if ctok.isdigit() and (rap, int(ctok)) not in have_os:
                os_extra.append({"ID": f"OSA_CP_{ctok}", "gene_id": rap, "cluster_id": int(ctok)})
                have_os.add((rap, int(ctok)))
    if os_extra:
        os_df = pd.concat([os_df, pd.DataFrame(os_extra)], ignore_index=True)
    tables["orysj"] = os_df.drop_duplicates(["gene_id", "cluster_id"]).reset_index(drop=True)

    # 3. Solanum lycopersicum (uniprot_sollcgenes.tab)
    sly_genes = set(pd.read_parquet(CACHE_DIR / "solanum_lycopersicum_cds_v1.parquet", columns=["gene_id"])["gene_id"].astype(str))
    u2g_s: dict[str, str] = {}
    with zipfile.ZipFile(MCWHITE_ACC_ZIP) as zf:
        with zf.open("accessory_files/uniprot_sollcgenes.tab") as fh:
            for idx, raw_line in enumerate(fh):
                if idx == 0:
                    continue
                line = raw_line.decode("utf-8", "ignore").strip()
                p = line.split("\t")
                if len(p) >= 2:
                    m = re.search(r"(Solyc\d{2}g\d{6})", line)
                    if m and m.group(1) in sly_genes:
                        u2g_s[p[0].strip()] = m.group(1)
    sl_df = mp_cl[(mp_cl["spec"] == "sollc") & (mp_cl["idtype"] == "Entry")][["ID", "ProteinID"]].copy()
    sl_df["gene_id"] = sl_df["ProteinID"].map(u2g_s)
    sl_df = sl_df.dropna(subset=["gene_id"])[["ID", "gene_id"]].merge(cl, on="ID", how="inner")
    tables["sollc"] = sl_df.drop_duplicates(["gene_id", "cluster_id"]).reset_index(drop=True)

    # 4. Zea mays (id_conversion.zma.csv.gz uniprot)
    zma_genes = set(pd.read_parquet(CACHE_DIR / "zea_mays_cds_v1.parquet", columns=["gene_id"])["gene_id"].astype(str))
    u2g_z: dict[str, str] = {}
    with gzip.open(ZMA_ID_CONV, "rt", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if line and line[0] != "#":
                p = line.rstrip("\n").split("\t")
                if len(p) >= 3 and p[1] == "uniprot" and p[0].strip() in zma_genes:
                    u2g_z[p[2].strip()] = p[0].strip()
    zm_df = mp_cl[(mp_cl["spec"] == "maize") & (mp_cl["idtype"] == "Entry")][["ID", "ProteinID"]].copy()
    zm_df["gene_id"] = zm_df["ProteinID"].map(u2g_z)
    zm_df = zm_df.dropna(subset=["gene_id"])[["ID", "gene_id"]].merge(cl, on="ID", how="inner")
    tables["maize"] = zm_df.drop_duplicates(["gene_id", "cluster_id"]).reset_index(drop=True)

    # 5. Glycine max (`soybn` via UniProt EnsemblPlants/KEGG xrefs -> entrez/gff3)
    soy_genes = set(pd.read_parquet(CACHE_DIR / "glycine_max_cds_v1.parquet", columns=["gene_id"])["gene_id"].astype(str))
    soy_sub = mp_cl[(mp_cl["spec"] == "soybn") & (mp_cl["idtype"] == "Entry")][["ID", "ProteinID"]].drop_duplicates()
    soy_accs = sorted(soy_sub["ProteinID"].astype(str).unique().tolist())
    soy_xrefs = _fetch_uniprot_xrefs_cached("soybn", soy_accs, "panplant_soybn_uniprot_xrefs_v1.json")
    prot_to_gene, entrez_to_gene = _load_soybn_id_tables()
    u2g_soy: dict[str, str] = {}
    for acc, info in soy_xrefs.items():
        gid = ""
        for tok in info.get("ensemblplants", "").split(";"):
            tok = tok.strip()
            if tok and tok in prot_to_gene:
                gid = prot_to_gene[tok]
                break
        if not gid:
            for tok in info.get("kegg", "").split(";"):
                tok = tok.strip()
                if tok.startswith("gmx:"):
                    xid = tok.split(":", 1)[1].strip()
                    if xid in entrez_to_gene:
                        gid = entrez_to_gene[xid]
                        break
        if gid and gid in soy_genes:
            u2g_soy[acc] = gid
    sy_df = soy_sub.copy()
    sy_df["gene_id"] = sy_df["ProteinID"].map(u2g_soy)
    sy_df = sy_df.dropna(subset=["gene_id"])[["ID", "gene_id"]].merge(cl, on="ID", how="inner")
    tables["soybn"] = sy_df.drop_duplicates(["gene_id", "cluster_id"]).reset_index(drop=True)

    # 6. Selaginella moellendorffii (`selml` via UniProt KEGG xref -> SELMODRAFT_...)
    selml_prot = _load_selml_proteome()
    selml_genes = set(selml_prot["gene_id"].astype(str))
    sel_sub = mp_cl[(mp_cl["spec"] == "selml") & (mp_cl["idtype"] == "Entry")][["ID", "ProteinID"]].drop_duplicates()
    sel_accs = sorted(sel_sub["ProteinID"].astype(str).unique().tolist())
    sel_xrefs = _fetch_uniprot_xrefs_cached("selml", sel_accs, "panplant_selml_uniprot_xrefs_v1.json")
    u2g_sel: dict[str, str] = {}
    for acc, info in sel_xrefs.items():
        for tok in info.get("kegg", "").split(";"):
            tok = tok.strip()
            if tok.startswith("smo:"):
                cand = tok.split(":", 1)[1].strip()
                if cand in selml_genes:
                    u2g_sel[acc] = cand
                    break
    se_df = sel_sub.copy()
    se_df["gene_id"] = se_df["ProteinID"].map(u2g_sel)
    se_df = se_df.dropna(subset=["gene_id"])[["ID", "gene_id"]].merge(cl, on="ID", how="inner")
    tables["selml"] = se_df.drop_duplicates(["gene_id", "cluster_id"]).reset_index(drop=True)

    for k, df in tables.items():
        print(f"[panplant] {k:6s}: {df['gene_id'].nunique():5d} genes, {df['ID'].nunique():4d} OGs, {df['cluster_id'].nunique():3d} clusters", flush=True)
    return tables


def _build_complex_membership(pp_tables: dict[str, pd.DataFrame], keys: tuple[str, ...]) -> dict[str, set[str]]:
    """Return complex gene_id sets per reference species (clusters with >=2 distinct genes across the PanPlant ref set)."""
    og_cl_counts: dict[int, set[str]] = defaultdict(set)
    for k in keys:
        df = pp_tables[k]
        for cid, gid in zip(df["cluster_id"], df["gene_id"]):
            og_cl_counts[int(cid)].add(f"{k}:{gid}")
    valid_clusters = {cid for cid, s in og_cl_counts.items() if len(s) >= 2}
    out: dict[str, set[str]] = {}
    for k in keys:
        df = pp_tables[k]
        out[k] = set(df.loc[df["cluster_id"].isin(valid_clusters), "gene_id"].astype(str))
    return out


def _task1_panplant_debiasing(pp_tables: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """Re-evaluate in_protein_complex on moss & basal angiosperms with selml+arath+orysj+sollc+soybn."""
    print("\n=== Task 1: PanPlant Multi-Clade Complex De-Biasing ===", flush=True)
    ref_keys = ("selml", "arath", "orysj", "sollc", "soybn")
    ref_cplx = _build_complex_membership(pp_tables, ref_keys)

    ref_proteomes: dict[str, pd.DataFrame] = {
        "selml": _load_selml_proteome()[["gene_id", "prot_seq"]],
        "arath": pd.read_parquet(CACHE_DIR / "arabidopsis_thaliana_cds_v1.parquet", columns=["gene_id", "prot_seq"]),
        "orysj": pd.read_parquet(CACHE_DIR / "oryza_sativa_cds_v1.parquet", columns=["gene_id", "prot_seq"]),
        "sollc": pd.read_parquet(CACHE_DIR / "solanum_lycopersicum_cds_v1.parquet", columns=["gene_id", "prot_seq"]),
        "soybn": pd.read_parquet(CACHE_DIR / "glycine_max_cds_v1.parquet", columns=["gene_id", "prot_seq"]),
    }

    report: dict[str, Any] = {
        "reference_species": list(ref_keys),
        "reference_complex_gene_counts": {k: int(len(ref_cplx[k])) for k in ref_keys},
        "diamond_thresholds": {"evalue_max": 1e-10, "pident_min": 35.0, "mode": "sensitive"},
        "species": {},
    }

    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        ref_fa = tmp_p / "ref_panplant5.fa"
        db_p = tmp_p / "ref_panplant5.dmnd"
        ref_cplx_ids: set[str] = set()
        need_db = any(not (CACHE_DIR / f"{sp}_cplx_panplant_v8_b1.json").exists() for sp in NON_SEED_BASAL_SPECIES)
        if need_db:
            with ref_fa.open("w", encoding="utf-8") as fh:
                for rk in ref_keys:
                    cset = ref_cplx[rk]
                    for gid, pr in zip(ref_proteomes[rk]["gene_id"], ref_proteomes[rk]["prot_seq"]):
                        cpr = str(pr).replace("*", "")
                        if len(cpr) >= 20:
                            rid = f"{rk}:{gid}"
                            fh.write(f">{rid}\n{cpr}\n")
                            if gid in cset:
                                ref_cplx_ids.add(rid)
            subprocess.run(["diamond", "makedb", "--in", str(ref_fa), "--db", str(db_p), "--quiet"], check=True)

        for sp in NON_SEED_BASAL_SPECIES:
            salt = f"WGD_V4_BLIND_{sp.upper()}"
            g_df = pd.read_parquet(CACHE_DIR / f"{sp}_cds_v1.parquet", columns=["gene_id", "prot_seq"])
            old_cache = CACHE_DIR / f"{sp}_cplx_diamond_v1.json"
            old_cplx_set = set(json.loads(old_cache.read_text(encoding="utf-8"))) if old_cache.exists() else set()

            new_cache = CACHE_DIR / f"{sp}_cplx_panplant_v8_b1.json"
            if new_cache.exists():
                cached_obj = json.loads(new_cache.read_text(encoding="utf-8"))
                new_cplx_set = set(cached_obj["genes"])
                hit_source_counts = cached_obj["hit_source_counts"]
            else:
                q_fa = tmp_p / f"{sp}.fa"
                out_tsv = tmp_p / f"{sp}.tsv"
                with q_fa.open("w", encoding="utf-8") as fh:
                    for gid, pr in zip(g_df["gene_id"], g_df["prot_seq"]):
                        cpr = str(pr).replace("*", "")
                        if len(cpr) >= 20:
                            fh.write(f">{gid}\n{cpr}\n")
                subprocess.run(
                    [
                        "diamond", "blastp", "--query", str(q_fa), "--db", str(db_p), "--out", str(out_tsv),
                        "--outfmt", "6", "qseqid", "sseqid", "pident", "evalue", "bitscore",
                        "--evalue", "1e-10", "--max-target-seqs", "5", "--sensitive", "--threads", "8", "--quiet",
                    ],
                    check=True,
                )
                best_hit: dict[str, tuple[float, float, str]] = {}
                best_cplx_hit: dict[str, tuple[float, float, str]] = {}
                with out_tsv.open("r", encoding="utf-8") as fh:
                    for line in fh:
                        p = line.rstrip("\n").split("\t")
                        if len(p) >= 5 and float(p[3]) <= 1e-10 and float(p[2]) >= 35.0:
                            q, s, pid, bs = p[0], p[1], float(p[2]), float(p[4])
                            if q not in best_hit or bs > best_hit[q][0]:
                                best_hit[q] = (bs, pid, s)
                            if s in ref_cplx_ids and (q not in best_cplx_hit or bs > best_cplx_hit[q][0]):
                                best_cplx_hit[q] = (bs, pid, s)
                # Accept gene if best qualifying hit is complex OR it has a high-bitscore complex hit
                # (>=85% of best overall bitscore, preventing paralog tie-break misses in ancient clades)
                new_cplx_set = set()
                hit_source_counts: dict[str, int] = defaultdict(int)
                for q, (bs_best, _, s_best) in best_hit.items():
                    if s_best in ref_cplx_ids:
                        new_cplx_set.add(q)
                        hit_source_counts[s_best.split(":", 1)[0]] += 1
                    elif q in best_cplx_hit and best_cplx_hit[q][0] >= 0.85 * bs_best:
                        new_cplx_set.add(q)
                        hit_source_counts[best_cplx_hit[q][2].split(":", 1)[0]] += 1
                hit_source_counts = dict(sorted(hit_source_counts.items()))
                new_cache.write_text(
                    json.dumps({"genes": sorted(new_cplx_set), "hit_source_counts": hit_source_counts}),
                    encoding="utf-8",
                )

            # Union with previous high-confidence hits so de-biasing is strictly monotonic (no true positives dropped)
            # Track exact before counts from gene_truth.parquet (preserving schema & row order)
            truth_p = TASK_DIR / "tests/private_hidden_truth" / sp / "gene_truth.parquet"
            gt_df = pd.read_parquet(truth_p)
            assert list(gt_df.columns) == ["gene_id", "dup_mode", "in_protein_complex"], f"Unexpected schema in {truth_p}"

            before_total = int(gt_df["in_protein_complex"].sum())
            before_wgd = int(((gt_df["dup_mode"] == "WGD_OHNOLOG") & (gt_df["in_protein_complex"] == 1)).sum())
            n_wgd = int((gt_df["dup_mode"] == "WGD_OHNOLOG").sum())

            merged_raw = old_cplx_set | new_cplx_set
            hashed_cplx = {_hash_id("GENE", salt, g) for g in merged_raw}
            gt_new = gt_df.copy()
            gt_new["in_protein_complex"] = gt_new["gene_id"].astype(str).isin(hashed_cplx).astype(np.int64)
            gt_new.to_parquet(truth_p, index=False)

            after_total = int(gt_new["in_protein_complex"].sum())
            after_wgd = int(((gt_new["dup_mode"] == "WGD_OHNOLOG") & (gt_new["in_protein_complex"] == 1)).sum())

            report["species"][sp] = {
                "n_genes": int(len(gt_new)),
                "n_wgd_genes": n_wgd,
                "before_total_cplx": before_total,
                "after_total_cplx": after_total,
                "before_wgd_cplx": before_wgd,
                "after_wgd_cplx": after_wgd,
                "before_wgd_cplx_frac": round(before_wgd / max(n_wgd, 1), 4),
                "after_wgd_cplx_frac": round(after_wgd / max(n_wgd, 1), 4),
                "total_gain": after_total - before_total,
                "wgd_gain": after_wgd - before_wgd,
                "panplant5_best_hit_sources": hit_source_counts,
                "selml_best_hits": int(hit_source_counts.get("selml", 0)),
            }
            print(
                f"  {sp:24s}: total_cplx {before_total} -> {after_total} (+{after_total - before_total}) | "
                f"wgd_cplx {before_wgd} -> {after_wgd} (+{after_wgd - before_wgd}, {before_wgd/max(n_wgd,1):.3f}->{after_wgd/max(n_wgd,1):.3f}) | "
                f"sources={hit_source_counts}",
                flush=True,
            )

    return report


def _load_scrna_matrix_raw(sp: str, valid_raw_genes: set[str]) -> tuple[pd.DataFrame, str]:
    """Load real scRNA metacell matrix with raw species gene IDs and 50 anonymized MC columns."""
    if sp == "arabidopsis_thaliana":
        src = ATH_PROC / "ath_metacell_rna_log2cpm.tsv"
        df = pd.read_csv(src, sep="\t")
        df["gene_id"] = df["gene_id"].astype(str).str.strip()
        mc_cols = [c for c in df.columns if c != "gene_id"]
        df = df[df["gene_id"].isin(valid_raw_genes)].drop_duplicates("gene_id")
        src_desc = "ath_metacell_rna_log2cpm.tsv (50 MC)"
    elif sp == "oryza_sativa":
        src = RICE_PROC / "multiome_metacell_rna_log2cpm.tsv"
        df = pd.read_csv(src, sep="\t")
        msu2rap: dict[str, str] = {}
        with gzip.open(OSA_ID_CONV, "rt", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                if line and line[0] != "#":
                    p = line.rstrip("\n").split("\t")
                    if len(p) >= 3 and p[1] == "MSU-ID" and p[0].strip() in valid_raw_genes:
                        msu2rap[p[2].split(".")[0].strip()] = p[0].strip()
        df["gene_id"] = df["gene_id"].astype(str).str.split(".").str[0].str.strip().map(msu2rap)
        df = df.dropna(subset=["gene_id"])
        mc_cols_all = [c for c in df.columns if c != "gene_id"]
        # Aggregate rare duplicate MSU->RAP mappings by mean
        df = df.groupby("gene_id", as_index=False)[mc_cols_all].mean()
        # Deterministic selection of 50 highest-variance metacells (preserves cell-type diversity)
        mat = df[mc_cols_all].to_numpy(dtype=np.float64)
        col_vars = np.var(mat, axis=0)
        top_idx = sorted(np.argsort(-col_vars)[:N_METACELLS].tolist())
        mc_cols = [mc_cols_all[i] for i in top_idx]
        df = df[["gene_id"] + mc_cols]
        src_desc = "multiome_metacell_rna_log2cpm.tsv (top-50 variance of 105 MC, MSU7->RAP-DB via plaza_id_conversion.osa.csv.gz)"
    elif sp == "solanum_lycopersicum":
        # Verified: biolens_50metacell_rna_log2cpm.parquet is SL3.0/ITAG3.2 (26,099/26,678 = 97.8% match, higher nonzero frac)
        src = SSD_DATA / sp / "processed" / "biolens_50metacell_rna_log2cpm.parquet"
        df = pd.read_parquet(src)
        df["gene_id"] = df["gene_id"].astype(str).str.split(".").str[0].str.strip()
        mc_cols = [c for c in df.columns if c != "gene_id"]
        df = df[df["gene_id"].isin(valid_raw_genes)].drop_duplicates("gene_id")
        src_desc = "biolens_50metacell_rna_log2cpm.parquet (SL3.0 ITAG3.2, 50 MC, version suffix stripped)"
    else:
        src = SSD_DATA / sp / "processed" / "biolens_50metacell_rna_log2cpm.parquet"
        df = pd.read_parquet(src)
        df["gene_id"] = df["gene_id"].astype(str).str.strip()
        mc_cols = [c for c in df.columns if c != "gene_id"]
        df = df[df["gene_id"].isin(valid_raw_genes)].drop_duplicates("gene_id")
        src_desc = "biolens_50metacell_rna_log2cpm.parquet (50 MC)"

    assert len(mc_cols) == N_METACELLS, f"{sp}: expected {N_METACELLS} metacells, got {len(mc_cols)}"
    rename_map = {old: f"MC{i:02d}" for i, old in enumerate(mc_cols)}
    df = df.rename(columns=rename_map)
    anon_mc = [f"MC{i:02d}" for i in range(N_METACELLS)]
    for c in anon_mc:
        df[c] = df[c].astype(np.float32)
    return df[["gene_id"] + anon_mc].reset_index(drop=True), src_desc


def _get_populus_panplant_table(pp_tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Transfer PanPlant orthogroup/cluster membership to Populus trichocarpa via DIAMOND."""
    cache_p = CACHE_DIR / "populus_trichocarpa_panplant_og_v8_b1.parquet"
    if cache_p.exists():
        return pd.read_parquet(cache_p)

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

    pop_df = pd.read_parquet(CACHE_DIR / "populus_trichocarpa_cds_v1.parquet", columns=["gene_id", "prot_seq"])
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        ref_fa, db_p, q_fa, out_tsv = tmp_p / "ref.fa", tmp_p / "ref.dmnd", tmp_p / "pop.fa", tmp_p / "pop.tsv"
        with ref_fa.open("w", encoding="utf-8") as fh:
            for rid in sorted(ref_map.keys()):
                pass
        with ref_fa.open("w", encoding="utf-8") as fh:
            for rk in ref_keys:
                df_r = ref_proteomes[rk]
                for gid, pr in zip(df_r["gene_id"], df_r["prot_seq"]):
                    rid = f"{rk}:{gid}"
                    if rid not in ref_map:
                        continue
                    cpr = str(pr).replace("*", "")
                    if len(cpr) >= 20:
                        fh.write(f">{rid}\n{cpr}\n")
        with q_fa.open("w", encoding="utf-8") as fh:
            for gid, pr in zip(pop_df["gene_id"], pop_df["prot_seq"]):
                cpr = str(pr).replace("*", "")
                if len(cpr) >= 20:
                    fh.write(f">{gid}\n{cpr}\n")
        subprocess.run(["diamond", "makedb", "--in", str(ref_fa), "--db", str(db_p), "--quiet"], check=True)
        subprocess.run(
            [
                "diamond", "blastp", "--query", str(q_fa), "--db", str(db_p), "--out", str(out_tsv),
                "--outfmt", "6", "qseqid", "sseqid", "pident", "evalue", "bitscore",
                "--evalue", "1e-10", "--max-target-seqs", "3", "--sensitive", "--threads", "8", "--quiet",
            ],
            check=True,
        )
        best: dict[str, tuple[float, str]] = {}
        with out_tsv.open("r", encoding="utf-8") as fh:
            for line in fh:
                p = line.rstrip("\n").split("\t")
                if len(p) >= 5 and float(p[3]) <= 1e-10 and float(p[2]) >= 40.0:
                    q, s, bs = p[0], p[1], float(p[4])
                    if q not in best or bs > best[q][0]:
                        best[q] = (bs, s)

    rows = []
    for q, (_, s) in best.items():
        for oid, cid in ref_map.get(s, []):
            rows.append({"ID": oid, "gene_id": q, "cluster_id": cid})
    out_df = pd.DataFrame(rows).drop_duplicates(["gene_id", "cluster_id"]).reset_index(drop=True)
    out_df.to_parquet(cache_p, index=False)
    return out_df


def _build_complex_prior_edges(
    og_cl_df: pd.DataFrame,
    valid_raw_genes: set[str],
    wgd_sister_pairs: set[tuple[str, str]],
) -> pd.DataFrame:
    """Build expression-independent hetero-subunit partner edges (gene_id, partner_gene_id, cluster_id).

    Excludes self-edges, same-orthogroup paralog edges (ID_a == ID_b), and WGD sister pairs
    so protein-complex stoichiometry stays strictly distinct from sister ohnolog co-expression.
    """
    sub = og_cl_df[og_cl_df["gene_id"].isin(valid_raw_genes)].drop_duplicates(["gene_id", "ID", "cluster_id"])
    rows: list[tuple[str, str, int]] = []
    for cid, grp in sub.groupby("cluster_id"):
        if grp["ID"].nunique() < 2:
            continue
        recs = list(zip(grp["gene_id"].astype(str), grp["ID"].astype(str)))
        # Keep deterministic ordering; emit directed edges (u, v) and (v, u) for easy lookup
        n = len(recs)
        for i in range(n):
            ga, oga = recs[i]
            for j in range(i + 1, n):
                gb, ogb = recs[j]
                if ga == gb or oga == ogb:
                    continue
                pair_key = (min(ga, gb), max(ga, gb))
                if pair_key in wgd_sister_pairs:
                    continue
                rows.append((ga, gb, int(cid)))
                rows.append((gb, ga, int(cid)))
    if not rows:
        return pd.DataFrame(columns=["gene_id", "partner_gene_id", "cluster_id"])
    return pd.DataFrame(rows, columns=["gene_id", "partner_gene_id", "cluster_id"]).drop_duplicates().reset_index(drop=True)


def _rowwise_pearson_pairs(mat: np.ndarray, idx_a: np.ndarray, idx_b: np.ndarray) -> np.ndarray:
    """Vectorized Pearson correlation for index pairs across metacells."""
    xa = mat[idx_a]
    xb = mat[idx_b]
    xa = xa - xa.mean(axis=1, keepdims=True)
    xb = xb - xb.mean(axis=1, keepdims=True)
    num = np.sum(xa * xb, axis=1)
    den = np.sqrt(np.sum(xa * xa, axis=1) * np.sum(xb * xb, axis=1))
    out = np.zeros(len(idx_a), dtype=np.float64)
    ok = den > 1e-12
    out[ok] = num[ok] / den[ok]
    return out


def _task2_build_6species_cell_dosage(pp_tables: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """Build real 6-species Gene x Cell-type LOCKED/PARTIAL/RELAXED task inside Aim 1."""
    print("\n=== Task 2: Real 6-Species Gene x Cell-type 3-Class Task ===", flush=True)
    sp_to_pp_key = {
        "arabidopsis_thaliana": "arath",
        "oryza_sativa": "orysj",
        "zea_mays": "maize",
        "glycine_max": "soybn",
        "solanum_lycopersicum": "sollc",
    }
    pop_pp = _get_populus_panplant_table(pp_tables)
    anon_mc = [f"MC{i:02d}" for i in range(N_METACELLS)]
    report: dict[str, Any] = {
        "thresholds": {
            "expr_active_log2cpm": EXPR_ACTIVE_THRESH,
            "locked_partner_active_frac_min": LOCKED_PARTNER_ACTIVE_FRAC,
            "locked_partner_corr_min": LOCKED_PARTNER_CORR_MIN,
            "partial_sister_corr_min": PARTIAL_SISTER_CORR_MIN,
            "max_rows_per_species": MAX_CELL_ROWS_PER_SPECIES,
        },
        "species": {},
    }

    specs = [(sp, salt, "train") for sp, salt in TRAIN_SCRNA_SPECIES] + [
        (sp, salt, "dev") for sp, salt in DEV_SCRNA_SPECIES
    ]
    for sp, salt, split in specs:
        if split == "train":
            data_dir = TASK_DIR / "environment/data/train_public" / sp
            label_out = data_dir / "cell_dosage_train_labels.parquet"
            wgd_pairs_p = data_dir / "train_wgd_pairs.parquet"
            gene_labels_p = data_dir / "train_gene_labels.parquet"
        else:
            data_dir = TASK_DIR / "tests/dev_blind" / sp
            truth_dir = TASK_DIR / "tests/dev_hidden_truth" / sp
            label_out = truth_dir / "cell_dosage_truth.parquet"
            wgd_pairs_p = truth_dir / "wgd_pairs_truth.parquet"
            gene_labels_p = truth_dir / "gene_truth.parquet"

        # 1. Exact raw <-> hashed gene_id mapping verified against genes.parquet
        raw_cds = pd.read_parquet(CACHE_DIR / f"{sp}_cds_v1.parquet", columns=["gene_id"])
        raw_genes = sorted(raw_cds["gene_id"].astype(str).unique().tolist())
        raw_to_hash = {g: _hash_id("GENE", salt, g) for g in raw_genes}
        hash_to_raw = {v: k for k, v in raw_to_hash.items()}
        pub_genes_set = set(pd.read_parquet(data_dir / "genes.parquet", columns=["gene_id"])["gene_id"].astype(str))
        assert set(raw_to_hash.values()) == pub_genes_set, f"{sp}: hash mismatch vs genes.parquet"

        # 2. Load real scRNA metacell matrix
        raw_rna, src_desc = _load_scrna_matrix_raw(sp, set(raw_genes))
        rna_genes = raw_rna["gene_id"].astype(str).tolist()
        rna_idx = {g: i for i, g in enumerate(rna_genes)}
        expr_mat = raw_rna[anon_mc].to_numpy(dtype=np.float32)

        # Save anonymized hashed scrna_metacells.parquet (sorted by hashed gene_id)
        pub_rna = raw_rna.copy()
        pub_rna["gene_id"] = pub_rna["gene_id"].map(raw_to_hash)
        pub_rna = pub_rna.sort_values("gene_id").reset_index(drop=True)
        pub_rna.to_parquet(data_dir / "scrna_metacells.parquet", index=False)

        # 3. Load WGD ohnologs and WGD sister pairs (map back to raw IDs)
        gt_df = pd.read_parquet(gene_labels_p)
        wgd_raw_genes = sorted(
            hash_to_raw[h] for h in gt_df.loc[gt_df["dup_mode"] == "WGD_OHNOLOG", "gene_id"].astype(str)
        )
        wp_df = pd.read_parquet(wgd_pairs_p)
        wgd_sister_adj: dict[str, set[str]] = defaultdict(set)
        wgd_sister_pairs: set[tuple[str, str]] = set()
        for ha, hb in zip(wp_df["gene_a"].astype(str), wp_df["gene_b"].astype(str)):
            ra, rb = hash_to_raw.get(ha), hash_to_raw.get(hb)
            if ra and rb and ra != rb:
                wgd_sister_adj[ra].add(rb)
                wgd_sister_adj[rb].add(ra)
                wgd_sister_pairs.add((min(ra, rb), max(ra, rb)))

        # 4. Build expression-independent PanPlant complex_prior.parquet
        pp_df = pop_pp if sp == "populus_trichocarpa" else pp_tables[sp_to_pp_key[sp]]
        edges_raw = _build_complex_prior_edges(pp_df, set(raw_genes), wgd_sister_pairs)
        pub_edges = pd.DataFrame(
            {
                "gene_id": edges_raw["gene_id"].map(raw_to_hash),
                "partner_gene_id": edges_raw["partner_gene_id"].map(raw_to_hash),
                "cluster_id": edges_raw["cluster_id"].astype(np.int32),
            }
        ).sort_values(["gene_id", "partner_gene_id", "cluster_id"]).reset_index(drop=True)
        pub_edges.to_parquet(data_dir / "complex_prior.parquet", index=False)

        # Build partner adjacency restricted to genes present in scRNA matrix
        partner_adj: dict[str, list[int]] = defaultdict(list)
        for ga, gb in zip(edges_raw["gene_id"].astype(str), edges_raw["partner_gene_id"].astype(str)):
            if ga in rna_idx and gb in rna_idx:
                partner_adj[ga].append(rna_idx[gb])
        partner_adj_u: dict[str, np.ndarray] = {
            k: np.array(sorted(set(v)), dtype=np.int32) for k, v in partner_adj.items()
        }

        # Precompute pairwise gene-partner Pearson correlations across the 50 metacells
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

        # Precompute pairwise WGD sister correlations across the 50 metacells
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

        # 5. Evaluate mechanistic 3-class labels on expressed WGD ohnologs (expr > 0.5)
        active_mat = expr_mat > EXPR_ACTIVE_THRESH
        breadth_vec = active_mat.mean(axis=1).astype(np.float64)

        rows_g: list[str] = []
        rows_mc: list[str] = []
        rows_zone: list[str] = []
        rows_cplx: list[int] = []
        rows_paf: list[float] = []
        rows_sco: list[int] = []
        rows_br: list[float] = []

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
                # Active partner fraction per metacell
                p_act = active_mat[p_idxs]  # (n_partners, 50)
                p_fracs = p_act.mean(axis=0)  # (50,)
                p_corrs = np.array([partner_corr_map.get((ig, int(ip)), 0.0) for ip in p_idxs], dtype=np.float64)
                # Mean correlation with all partners in this complex (and active-partner correlation check)
                gene_partner_corr_all = float(np.mean(p_corrs))
            else:
                p_fracs = None
                p_act = None
                p_corrs = None
                gene_partner_corr_all = 0.0

            s_idxs = wgd_sis_idx.get(g, [])
            if s_idxs:
                s_corrs_ok = np.array([sis_corr_map.get((ig, is_), 0.0) >= PARTIAL_SISTER_CORR_MIN for is_ in s_idxs], dtype=bool)
                s_act = active_mat[np.array(s_idxs, dtype=np.int32)]  # (n_sis, 50)
                if np.any(s_corrs_ok):
                    sis_co_vec = np.any(s_act[s_corrs_ok], axis=0)
                else:
                    sis_co_vec = np.zeros(N_METACELLS, dtype=bool)
            else:
                sis_co_vec = np.zeros(N_METACELLS, dtype=bool)

            for m in act_mcs:
                m_int = int(m)
                paf = float(p_fracs[m_int]) if in_cplx else 0.0
                sco = 1 if sis_co_vec[m_int] else 0
                if in_cplx:
                    # Active partner mean correlation in metacell m (fall back to overall partner mean if no active)
                    act_mask = p_act[:, m_int]
                    eff_corr = float(np.mean(p_corrs[act_mask])) if np.any(act_mask) else gene_partner_corr_all
                    if paf >= LOCKED_PARTNER_ACTIVE_FRAC and eff_corr >= LOCKED_PARTNER_CORR_MIN:
                        zone = "LOCKED"
                    else:
                        zone = "PARTIAL"
                else:
                    zone = "PARTIAL" if sco == 1 else "RELAXED"

                rows_g.append(gh)
                rows_mc.append(anon_mc[m_int])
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

        # Deterministic stratified cap if > MAX_CELL_ROWS_PER_SPECIES (preserves all LOCKED if possible)
        if raw_total > MAX_CELL_ROWS_PER_SPECIES:
            rng = np.random.default_rng(SEED + sum(ord(c) for c in sp))
            locked_df = full_df[full_df["dosage_zone"] == "LOCKED"]
            other_df = full_df[full_df["dosage_zone"] != "LOCKED"]
            keep_parts = []
            # Keep proportional sample, guaranteeing at least all LOCKED up to 40% of cap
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
            eval_df = pd.concat(keep_parts, ignore_index=True).sort_values(["gene_id", "metacell_id"]).reset_index(drop=True)
        else:
            eval_df = full_df.sort_values(["gene_id", "metacell_id"]).reset_index(drop=True)

        eval_df.to_parquet(label_out, index=False)
        eval_counts = eval_df["dosage_zone"].value_counts().to_dict()

        # Verify all 3 classes populated
        for cls_name in ("LOCKED", "PARTIAL", "RELAXED"):
            assert eval_counts.get(cls_name, 0) >= 10, f"{sp}: class {cls_name} too small: {eval_counts}"

        report["species"][sp] = {
            "split": split,
            "scrna_source": src_desc,
            "n_genes_in_genes_parquet": len(pub_genes_set),
            "n_genes_in_scrna_metacells": len(pub_rna),
            "scrna_gene_overlap_pct": round(100.0 * len(pub_rna) / max(len(pub_genes_set), 1), 2),
            "n_metacells": N_METACELLS,
            "n_complex_prior_edges": int(len(pub_edges)),
            "n_complex_prior_genes": int(pub_edges["gene_id"].nunique()) if len(pub_edges) else 0,
            "n_complex_prior_clusters": int(pub_edges["cluster_id"].nunique()) if len(pub_edges) else 0,
            "n_wgd_genes_in_scrna": int(sum(1 for g in wgd_raw_genes if g in rna_idx)),
            "n_wgd_complex_genes_in_scrna": int(sum(1 for g in wgd_raw_genes if g in rna_idx and g in partner_adj_u)),
            "raw_total_rows": raw_total,
            "raw_class_counts": {k: int(raw_counts.get(k, 0)) for k in ("LOCKED", "PARTIAL", "RELAXED")},
            "eval_total_rows": int(len(eval_df)),
            "eval_class_counts": {k: int(eval_counts.get(k, 0)) for k in ("LOCKED", "PARTIAL", "RELAXED")},
            "scrna_bytes": int((data_dir / "scrna_metacells.parquet").stat().st_size),
            "complex_prior_bytes": int((data_dir / "complex_prior.parquet").stat().st_size),
            "labels_bytes": int(label_out.stat().st_size),
        }
        print(
            f"  [{split:5s}] {sp:22s}: scRNA={len(pub_rna):5d} ({100*len(pub_rna)/len(pub_genes_set):5.1f}%), "
            f"cplx_edges={len(pub_edges):5d} ({pub_edges['gene_id'].nunique():4d}g), "
            f"raw={raw_counts} -> eval={eval_counts} (n={len(eval_df)})",
            flush=True,
        )

    return report


def _update_provenance_manifest(task1_rep: dict[str, Any], task2_rep: dict[str, Any]) -> None:
    prov_p = TASK_DIR / "provenance_manifest.json"
    prov = json.loads(prov_p.read_text(encoding="utf-8"))
    prov["s3_v8_b1_panplant_complex_debiasing"] = task1_rep
    prov["s3_v8_b1_cell_dosage_3class"] = task2_rep
    # Also annotate per-species complex counts in prov["species"]
    for sp, meta in task1_rep["species"].items():
        if sp in prov["species"]:
            prov["species"][sp]["in_protein_complex_before_s3_v8_b1"] = meta["before_total_cplx"]
            prov["species"][sp]["in_protein_complex_after_s3_v8_b1"] = meta["after_total_cplx"]
            prov["species"][sp]["wgd_complex_before_s3_v8_b1"] = meta["before_wgd_cplx"]
            prov["species"][sp]["wgd_complex_after_s3_v8_b1"] = meta["after_wgd_cplx"]
    for sp, meta in task2_rep["species"].items():
        if sp in prov["species"]:
            prov["species"][sp]["has_cell_dosage_3class"] = True
            prov["species"][sp]["cell_dosage_eval_rows"] = meta["eval_total_rows"]
            prov["species"][sp]["cell_dosage_eval_counts"] = meta["eval_class_counts"]
    prov_p.write_text(json.dumps(prov, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[manifest] Updated {prov_p}", flush=True)


def main() -> None:
    pp_tables = _load_panplant_species_tables()
    task1_rep = _task1_panplant_debiasing(pp_tables)
    task2_rep = _task2_build_6species_cell_dosage(pp_tables)
    _update_provenance_manifest(task1_rep, task2_rep)
    print("\n=== DONE: S3-v8 Aim 1 B1 upgrade complete ===")


if __name__ == "__main__":
    main()
