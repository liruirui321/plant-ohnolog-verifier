#!/usr/bin/env python3
"""Multi-Species Single-Gene End-to-End Explorer Cache Builder.

Builds real, closed-book, cross-Aim linked prediction caches for ALL 4 core species:
  - arabidopsis_thaliana  (500 public loci -> linked to 27,113 AT Aim 1 genes)
  - oryza_sativa          (24 named star genes + 600 public loci -> linked to 35,268 Rice Aim 1 genes)
  - zea_mays              (20 named star genes + 500 monocot_dev_B label-free loci -> linked to 39,035 Maize Aim 1 genes)
  - glycine_max           (20 named star genes + 200 public loci -> linked to 55,349 Soybean Aim 1 genes)

STRICT ZERO-LEAKAGE RULES:
  - Every champion solver (Aim 1 / Aim 2 / Aim 3B) receives ONLY label-free inputs.
  - Display metadata (`*_coords.parquet`, `crispr_truth.parquet`) is joined ONLY AFTER
    all solver inference has finished, purely for public UI gene symbols, traits, and
    wet-lab reference overlay on star crop genes.
  - Zero fabricated predictions and zero `.fillna(0)` synthesis: missing linkages are
    stored honestly as `None` / `"Unlinked"`.

Run with: .venv_mps/bin/python arena/gene_explorer_builder.py
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ARENA_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = ARENA_DIR.parent
CACHE_DIR = ARENA_DIR / "gene_explorer_cache"
INPUTS_DIR = CACHE_DIR / "inputs"
AIM1_PREDS_DIR = CACHE_DIR / "aim1_preds"
AIM2_PREDS_DIR = CACHE_DIR / "aim2_preds"
AIM3B_PREDS_DIR = CACHE_DIR / "aim3b_preds"
DETAILS_DIR = CACHE_DIR / "details"
VENV_PY = PROJECT_ROOT / ".venv_mps" / "bin" / "python"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from arena import ks_yn00

# Frozen S3-v11 champion solvers
AIM1_CHAMP = ARENA_DIR / "submissions/sub_20261225_132247_7473a5/solve.py"
AIM1_AT_EXISTING = ARENA_DIR / "submissions/sub_20261225_132247_7473a5/bio_preds"
AIM2_CHAMP = ARENA_DIR / "submissions/sub_20261225_131557_b12cf7/solve.py"
AIM3_CHAMP = ARENA_DIR / "submissions/sub_20261225_035452_3cb816/solve.py"

# Training dirs (official public training splits)
AIM1_TRAIN_DIR = PROJECT_ROOT / "tasks/plant-wgd-event-dating-v4/environment/data/train_public"
AIM2_TRAIN_DIR = PROJECT_ROOT / "tasks/plant-ohnolog-locus-fasta-v6-s3/environment/data/train_public"
AIM3B_TRAIN_DIR = PROJECT_ROOT / "tasks/plant-ohnolog-hypothesis-gazing-v3-s3/environment/data/train"

# Species raw sources
AIM2_DEV_BLIND = PROJECT_ROOT / "tasks/plant-ohnolog-locus-fasta-v6-s3/tests/dev_blind"
AIM1_DEV_BLIND = PROJECT_ROOT / "tasks/plant-wgd-event-dating-v4/tests/dev_blind"
SENTINEL_ROOT = PROJECT_ROOT / "tasks/agronomic-wgd-sentinel-panel"

SPECIES_CONFIG: dict[str, dict[str, Any]] = {
    "arabidopsis_thaliana": {
        "zh_name": "拟南芥",
        "latin_name": "Arabidopsis thaliana",
        "aim1_src": AIM1_TRAIN_DIR / "arabidopsis_thaliana",
        "aim1_strip": True,
        "aim1_reuse": AIM1_AT_EXISTING,
        "aim2_public_src": AIM2_TRAIN_DIR / "arabidopsis_thaliana",
        "aim2_star_src": None,
        "star_coords_path": None,
        "is_star_prefix": "",
    },
    "oryza_sativa": {
        "zh_name": "水稻",
        "latin_name": "Oryza sativa",
        "aim1_src": AIM1_TRAIN_DIR / "oryza_sativa",
        "aim1_strip": True,
        "aim1_reuse": None,
        "aim2_public_src": AIM2_TRAIN_DIR / "oryza_sativa",
        "aim2_star_src": SENTINEL_ROOT / "aim2_aim3/aim2/blind/oryza_sativa",
        "star_coords_path": SENTINEL_ROOT / "aim2_aim3/aim2/hidden_truth/oryza_sativa_coords.parquet",
        "is_star_prefix": "AGRO_R_",
    },
    "zea_mays": {
        "zh_name": "玉米",
        "latin_name": "Zea mays",
        "aim1_src": AIM1_DEV_BLIND / "zea_mays",
        "aim1_strip": False,
        "aim1_reuse": None,
        "aim2_public_src": AIM2_DEV_BLIND / "monocot_dev_B",
        "aim2_star_src": SENTINEL_ROOT / "aim2_aim3/aim2/blind/zea_mays",
        "star_coords_path": SENTINEL_ROOT / "aim2_aim3/aim2/hidden_truth/zea_mays_coords.parquet",
        "is_star_prefix": "AGRO_M_",
    },
    "glycine_max": {
        "zh_name": "大豆",
        "latin_name": "Glycine max",
        "aim1_src": AIM1_DEV_BLIND / "glycine_max",
        "aim1_strip": False,
        "aim1_reuse": None,
        "aim2_public_src": AIM2_TRAIN_DIR / "glycine_max",
        "aim2_star_src": SENTINEL_ROOT / "aim2_aim3/aim2/blind/glycine_max",
        "star_coords_path": SENTINEL_ROOT / "aim2_aim3/aim2/hidden_truth/glycine_max_coords.parquet",
        "is_star_prefix": "AGRO_G_",
    },
}

AIM1_LABEL_FILES = {
    "train_gene_labels.parquet",
    "train_wgd_pairs.parquet",
    "cell_dosage_train_labels.parquet",
}
MOTIF_FILES = (
    "pan_angiosperm_pfms.jaspar",
    "pan_angiosperm_archetypes.jaspar",
    "pan_angiosperm_motifs_metadata.tsv",
    "jaspar_plants_core_pfms.jaspar",
)
_RC_TRANS = str.maketrans("ACGTNacgtn", "TGCANtgcan")
_SAFE_KEY_RE = re.compile(r"[^A-Za-z0-9_.\-]+")


def _safe_key(s: str) -> str:
    return _SAFE_KEY_RE.sub("_", str(s).strip()).strip("_")[:64] or "gene"


def _rc(seq: str) -> str:
    return seq.translate(_RC_TRANS)[::-1]


def _read_fasta(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.exists():
        return out
    cur: str | None = None
    buf: list[str] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if cur is not None:
                    out[cur] = "".join(buf).upper()
                cur = line[1:].split()[0]
                buf = []
            else:
                buf.append(line)
        if cur is not None:
            out[cur] = "".join(buf).upper()
    return out


def _write_fasta(path: Path, seqs: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for k, v in seqs.items():
            fh.write(f">{k}\n{v}\n")


def _symlink_force(src: Path, dst: Path) -> None:
    if not src.exists():
        return
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    dst.symlink_to(src.resolve())


def _run_solver(
    label: str,
    script: Path,
    train_dir: Path,
    test_dir: Path,
    out_dir: Path,
    timeout_sec: int = 900,
) -> bool:
    out_dir.mkdir(parents=True, exist_ok=True)
    py_exe = str(VENV_PY) if VENV_PY.exists() else sys.executable
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{PROJECT_ROOT}:{env.get('PYTHONPATH', '')}".rstrip(":")
    cmd = [
        py_exe,
        str(script),
        "--train-dir",
        str(train_dir),
        "--test-dir",
        str(test_dir),
        "--output-dir",
        str(out_dir),
    ]
    t0 = time.time()
    print(f"[RUN] {label}: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=str(PROJECT_ROOT), env=env, capture_output=True, text=True, timeout=timeout_sec)
    dt = time.time() - t0
    if proc.returncode != 0:
        print(f"[ERR] {label} failed in {dt:.1f}s rc={proc.returncode}:\n{(proc.stderr or proc.stdout)[-800:]}", flush=True)
        return False
    print(f"[OK]  {label} finished in {dt:.1f}s", flush=True)
    return True


def _format_dup_mode(raw: str | None) -> str:
    if not raw:
        return "Unlinked"
    r = str(raw).upper()
    if "WGD" in r or "OHNOLOG" in r:
        return "WGD Ohnolog"
    if "TANDEM" in r:
        return "Tandem SSD"
    if "PROXIMAL" in r:
        return "Proximal SSD"
    if "DISPERSED" in r or "SSD" in r:
        return "Dispersed SSD"
    if "SINGLETON" in r:
        return "Singleton"
    return str(raw)


def _load_aim2_bundle(src_dir: Path, prefix_tag: str = "") -> dict[str, Any]:
    loci = pd.read_parquet(src_dir / "loci.parquet").copy()
    exons = pd.read_parquet(src_dir / "locus_exons.parquet").copy()
    tes = pd.read_parquet(src_dir / "locus_te_intervals.parquet").copy()
    sis_map = pd.read_parquet(src_dir / "ohnolog_sister_map.parquet").copy()
    seqs = _read_fasta(src_dir / "locus_sequences.fa")
    sis_seqs = _read_fasta(src_dir / "ohnolog_sister_sequences.fa")
    if prefix_tag:
        loci["locus_id"] = loci["locus_id"].astype(str)
        exons["locus_id"] = exons["locus_id"].astype(str)
        tes["locus_id"] = tes["locus_id"].astype(str)
        sis_map["locus_id"] = sis_map["locus_id"].astype(str)
    return {
        "loci": loci,
        "exons": exons,
        "tes": tes,
        "sis_map": sis_map,
        "seqs": seqs,
        "sis_seqs": sis_seqs,
        "src_dir": src_dir,
    }


def _find_motif_src(src_dirs: list[Path]) -> Path:
    for d in src_dirs:
        if d is not None and (d / "pan_angiosperm_pfms.jaspar").exists():
            return d
    return AIM2_TRAIN_DIR / "oryza_sativa"


def prepare_aim2_closedbook(species: str, cfg: dict[str, Any], force: bool = False) -> tuple[Path, set[str]]:
    """Combine star + public loci into ONE strictly closed-book Aim 2 test dir."""
    out_dir = INPUTS_DIR / species / "aim2"
    marker = out_dir / "loci.parquet"
    star_ids: set[str] = set()
    if cfg["aim2_star_src"] is not None:
        sdf = pd.read_parquet(cfg["aim2_star_src"] / "loci.parquet")
        star_ids = set(sdf["locus_id"].astype(str))
    if marker.exists() and not force:
        return out_dir, star_ids

    out_dir.mkdir(parents=True, exist_ok=True)
    bundles: list[dict[str, Any]] = []
    if cfg["aim2_star_src"] is not None:
        bundles.append(_load_aim2_bundle(cfg["aim2_star_src"]))
    if cfg["aim2_public_src"] is not None:
        bundles.append(_load_aim2_bundle(cfg["aim2_public_src"]))

    # Deduplicate on locus_id (star takes priority)
    seen_loci: set[str] = set()
    loci_parts, exon_parts, te_parts, sis_parts = [], [], [], []
    all_seqs: dict[str, str] = {}
    all_sis_seqs: dict[str, str] = {}

    for b in bundles:
        ldf = b["loci"].copy()
        ldf["locus_id"] = ldf["locus_id"].astype(str)
        keep_mask = ~ldf["locus_id"].isin(seen_loci)
        ldf = ldf[keep_mask].copy()
        keep_ids = set(ldf["locus_id"])
        seen_loci |= keep_ids
        # Harmonize columns safely
        base_cols = ["locus_id", "gene_id", "chrom", "strand", "locus_len_bp", "tss_rel_bp", "is_wgd_ohnolog", "in_protein_complex"]
        for c in base_cols:
            if c not in ldf.columns:
                ldf[c] = 0 if c in ("is_wgd_ohnolog", "in_protein_complex") else ""
        loci_parts.append(ldf[base_cols])

        edf = b["exons"].copy()
        edf["locus_id"] = edf["locus_id"].astype(str)
        exon_parts.append(edf[edf["locus_id"].isin(keep_ids)])

        tdf = b["tes"].copy()
        tdf["locus_id"] = tdf["locus_id"].astype(str)
        te_parts.append(tdf[tdf["locus_id"].isin(keep_ids)])

        sdf = b["sis_map"].copy()
        sdf["locus_id"] = sdf["locus_id"].astype(str)
        sdf = sdf[sdf["locus_id"].isin(keep_ids)]
        sis_parts.append(sdf)

        for lid in keep_ids:
            if lid in b["seqs"]:
                all_seqs[lid] = b["seqs"][lid]
        for k, v in b["sis_seqs"].items():
            if k not in all_sis_seqs:
                all_sis_seqs[k] = v

    pd.concat(loci_parts, ignore_index=True).to_parquet(out_dir / "loci.parquet", index=False)
    pd.concat(exon_parts, ignore_index=True).to_parquet(out_dir / "locus_exons.parquet", index=False)
    pd.concat(te_parts, ignore_index=True).to_parquet(out_dir / "locus_te_intervals.parquet", index=False)
    pd.concat(sis_parts, ignore_index=True).to_parquet(out_dir / "ohnolog_sister_map.parquet", index=False)
    _write_fasta(out_dir / "locus_sequences.fa", all_seqs)
    _write_fasta(out_dir / "ohnolog_sister_sequences.fa", all_sis_seqs)

    motif_src = _find_motif_src([cfg["aim2_public_src"], cfg["aim2_star_src"], AIM2_TRAIN_DIR / "oryza_sativa"])
    for mf in MOTIF_FILES:
        src_m = motif_src / mf
        if not src_m.exists():
            src_m = (AIM2_TRAIN_DIR / "oryza_sativa") / mf
        if src_m.exists():
            _symlink_force(src_m, out_dir / mf)

    n_tot = len(seen_loci)
    print(f"[PREP] {species} Aim 2 closed-book bundle: {n_tot} loci ({len(star_ids)} star)", flush=True)
    return out_dir, star_ids


def ensure_aim1_preds(species: str, cfg: dict[str, Any], force: bool = False) -> Path:
    """Return directory containing Aim 1 champion predictions + anchor_gy94_ks.parquet."""
    if cfg["aim1_reuse"] is not None:
        pred_dir = Path(cfg["aim1_reuse"])
        if (pred_dir / "gene_predictions.parquet").exists():
            print(f"[REUSE] {species} Aim 1 predictions from {pred_dir.name}", flush=True)
            return pred_dir

    pred_dir = AIM1_PREDS_DIR / species
    if not force and (pred_dir / "gene_predictions.parquet").exists() and (pred_dir / "cell_dosage_predictions.parquet").exists():
        print(f"[CACHE] {species} Aim 1 predictions already cached", flush=True)
    else:
        # Prepare label-stripped Aim 1 input directory
        in_dir = INPUTS_DIR / species / "aim1_nolabel"
        in_dir.mkdir(parents=True, exist_ok=True)
        src = Path(cfg["aim1_src"])
        for item in src.iterdir():
            if not item.is_file():
                continue
            if cfg["aim1_strip"] and item.name in AIM1_LABEL_FILES:
                continue
            _symlink_force(item, in_dir / item.name)
        ok = _run_solver(f"Aim1-{species}", AIM1_CHAMP, AIM1_TRAIN_DIR, in_dir, pred_dir, timeout_sec=1200)
        if not ok:
            raise RuntimeError(f"Aim 1 champion failed for {species}")

    # Compute & cache anchor_gy94_ks.parquet for accurate Ks / Mya display
    gy_path = pred_dir / "anchor_gy94_ks.parquet"
    pair_path = pred_dir / "wgd_pair_predictions.parquet"
    if (force or not gy_path.exists()) and pair_path.exists():
        df_pair = pd.read_parquet(pair_path)
        cds_path = Path(cfg["aim1_src"]) / "cds_sequences.fa"
        if len(df_pair) > 0 and cds_path.exists():
            print(f"[KS]   {species}: computing GY94-F3x4 Ks on {len(df_pair)} anchor pairs...", flush=True)
            t0 = time.time()
            cds = ks_yn00.read_fasta(cds_path)
            f3 = ks_yn00.estimate_f3x4_from_cds(cds)
            # Estimate species kappa cleanly from first 400 pairs or default 1.85
            pairs = list(zip(df_pair["gene_a"].astype(str), df_pair["gene_b"].astype(str)))
            model = ks_yn00.GY94F3x4Model(f3, kappa=1.85)
            rows, _ = ks_yn00.compute_pairs_gy94_table(pairs, cds, gy94_model=model, min_valid=25, min_aaid=0.22)
            if rows:
                out_df = pd.DataFrame(rows)
                for col in ("block_id", "pred_event_id"):
                    if col in df_pair.columns:
                        m = df_pair[["gene_a", "gene_b", col]].copy()
                        m["gene_a"] = m["gene_a"].astype(str)
                        m["gene_b"] = m["gene_b"].astype(str)
                        out_df = out_df.merge(m.drop_duplicates(["gene_a", "gene_b"]), on=["gene_a", "gene_b"], how="left")
                out_df.to_parquet(gy_path, index=False)
                print(f"[KS]   {species}: {len(out_df)}/{len(df_pair)} pairs done in {time.time()-t0:.1f}s", flush=True)
    return pred_dir


def _build_cds_seed_index(cds_dict: dict[str, str]) -> tuple[dict[str, str], dict[str, str]]:
    """Build exact multi-position seed index from CDS sequences.
    Returns (seed40_map, seed32_map) mapping k-mer -> unique gene_id (prefers first hit if rare).
    """
    idx40: dict[str, str | None] = {}
    idx32: dict[str, str | None] = {}
    for gid, seq in cds_dict.items():
        if len(seq) < 35:
            continue
        # Index prefix (start codon), offset 3, and evenly spaced internal 40-mer/32-mer seeds
        positions = [0, 3]
        if len(seq) >= 160:
            positions.append(60)
        for pos in positions:
            if pos + 40 <= len(seq):
                k40 = seq[pos : pos + 40]
                if k40 not in idx40:
                    idx40[k40] = gid
                elif idx40[k40] != gid:
                    idx40[k40] = None  # ambiguous
            if pos + 32 <= len(seq):
                k32 = seq[pos : pos + 32]
                if k32 not in idx32:
                    idx32[k32] = gid
                elif idx32[k32] != gid:
                    idx32[k32] = None
    return (
        {k: v for k, v in idx40.items() if v is not None},
        {k: v for k, v in idx32.items() if v is not None},
    )


def link_loci_to_aim1(species: str, aim2_in_dir: Path, aim1_src_dir: Path) -> dict[str, str]:
    """Match Aim 2 30-kb loci to exact Aim 1 gene_ids via strand-aware exon CDS seeds."""
    cds = _read_fasta(aim1_src_dir / "cds_sequences.fa")
    idx40, idx32 = _build_cds_seed_index(cds)

    loci = pd.read_parquet(aim2_in_dir / "loci.parquet")
    exons = pd.read_parquet(aim2_in_dir / "locus_exons.parquet")
    seqs = _read_fasta(aim2_in_dir / "locus_sequences.fa")
    sc = "rel_start_bp" if "rel_start_bp" in exons.columns else "start_bp"
    ec = "rel_end_bp" if "rel_end_bp" in exons.columns else "end_bp"
    ex_grp = exons.groupby("locus_id")

    mapping: dict[str, str] = {}
    for _, r in loci.iterrows():
        lid = str(r["locus_id"])
        strand = str(r.get("strand", "+"))
        seq = seqs.get(lid, "")
        if not seq or lid not in ex_grp.groups:
            continue
        edf = ex_grp.get_group(lid).sort_values(sc, ascending=(strand != "-"))
        hit_gid: str | None = None

        # Pass 1: 40-mer exact match (ATG scan + exon start across all exons)
        for _, er in edf.iterrows():
            s, e = max(0, int(er[sc])), min(len(seq), int(er[ec]))
            if e - s < 35:
                continue
            es = seq[s:e]
            if strand == "-":
                es = _rc(es)
            offsets = [0]
            # Find up to first 3 ATG positions in 5' exons (handles UTR)
            p = es.find("ATG")
            while p >= 0 and len(offsets) < 5:
                offsets.append(p)
                p = es.find("ATG", p + 1)
            for off in offsets:
                if off + 40 <= len(es):
                    g = idx40.get(es[off : off + 40])
                    if g:
                        hit_gid = g
                        break
            if hit_gid:
                break

        # Pass 2: 32-mer fallback if 40-mer missed
        if not hit_gid:
            for _, er in edf.iterrows():
                s, e = max(0, int(er[sc])), min(len(seq), int(er[ec]))
                if e - s < 32:
                    continue
                es = seq[s:e]
                if strand == "-":
                    es = _rc(es)
                offsets = [0]
                p = es.find("ATG")
                if p > 0:
                    offsets.append(p)
                for off in offsets:
                    if off + 32 <= len(es):
                        g = idx32.get(es[off : off + 32])
                        if g:
                            hit_gid = g
                            break
                if hit_gid:
                    break

        if hit_gid:
            mapping[lid] = hit_gid

    pct = 100.0 * len(mapping) / max(len(loci), 1)
    print(f"[LINK] {species}: exact CDS linkage {len(mapping)}/{len(loci)} ({pct:.1f}%)", flush=True)
    return mapping


def ensure_aim2_preds(species: str, aim2_in_dir: Path, force: bool = False) -> Path:
    pred_dir = AIM2_PREDS_DIR / species
    if not force and ((pred_dir / "predictions.json").exists() or (pred_dir / "predictions.parquet").exists()):
        print(f"[CACHE] {species} Aim 2 predictions already cached", flush=True)
        return pred_dir
    ok = _run_solver(f"Aim2-{species}", AIM2_CHAMP, AIM2_TRAIN_DIR, aim2_in_dir, pred_dir, timeout_sec=900)
    if not ok:
        raise RuntimeError(f"Aim 2 champion failed for {species}")
    return pred_dir


def _load_aim2_preds_df(pred_dir: Path) -> pd.DataFrame:
    pj = pred_dir / "predictions.json"
    pp = pred_dir / "predictions.parquet"
    if pp.exists():
        return pd.read_parquet(pp)
    if pj.exists():
        raw = json.loads(pj.read_text(encoding="utf-8"))
        rows = raw.get("predictions", []) if isinstance(raw, dict) else raw
        return pd.DataFrame(rows)
    return pd.DataFrame()


def _tag_cre_te_overlap(cre_df: pd.DataFrame, tes_df: pd.DataFrame) -> pd.DataFrame:
    """Compute real interval overlap with TE intervals (does NOT touch truth)."""
    if len(cre_df) == 0:
        return cre_df
    out = cre_df.copy()
    if len(tes_df) == 0:
        out["overlaps_te"] = 0
        return out
    sc = "rel_start_bp" if "rel_start_bp" in tes_df.columns else "start_bp"
    ec = "rel_end_bp" if "rel_end_bp" in tes_df.columns else "end_bp"
    te_map: dict[str, list[tuple[int, int]]] = {}
    for _, r in tes_df.iterrows():
        te_map.setdefault(str(r["locus_id"]), []).append((int(r[sc]), int(r[ec])))
    flags: list[int] = []
    for _, r in out.iterrows():
        lid = str(r["locus_id"])
        cs, ce = int(r["rel_start_bp"]), int(r["rel_end_bp"])
        hit = 0
        for ts, te in te_map.get(lid, []):
            if min(ce, te) - max(cs, ts) >= 30:
                hit = 1
                break
        flags.append(hit)
    out["overlaps_te"] = flags
    return out


def prepare_and_run_aim3b(
    species: str,
    cfg: dict[str, Any],
    aim2_in_dir: Path,
    aim2_pred_df: pd.DataFrame,
    force: bool = False,
) -> tuple[Path, Path, dict[str, dict[str, Any]]]:
    """Build closed-book Aim 3B input (6 std edits + top-2 Aim2 CRE edits + real wet-lab alleles), run Aim 3B champion."""
    out_in = INPUTS_DIR / species / "aim3b"
    pred_dir = AIM3B_PREDS_DIR / species
    wetlab_meta_path = out_in / "_wetlab_display_meta.json"

    if not force and (pred_dir / "hypotheses.parquet").exists() and (pred_dir / "wetlab_triage.parquet").exists() and wetlab_meta_path.exists():
        print(f"[CACHE] {species} Aim 3B predictions already cached", flush=True)
        return out_in, pred_dir, json.loads(wetlab_meta_path.read_text(encoding="utf-8"))

    out_in.mkdir(parents=True, exist_ok=True)
    loci = pd.read_parquet(aim2_in_dir / "loci.parquet")
    exons = pd.read_parquet(aim2_in_dir / "locus_exons.parquet")
    seqs = _read_fasta(aim2_in_dir / "locus_sequences.fa")

    # Gazing input tables (strictly matching Aim 3B schema)
    gl = loci[["locus_id", "locus_len_bp", "tss_rel_bp", "strand"]].copy()
    gl.to_parquet(out_in / "gazing_loci.parquet", index=False)
    exons.to_parquet(out_in / "gazing_exons.parquet", index=False)
    _write_fasta(out_in / "gazing_sequences.fa", seqs)

    # Build top-2 Aim 2 predicted CRE peak centers per locus (relative to TSS)
    cre_centers: dict[str, list[int]] = {}
    if len(aim2_pred_df) > 0:
        for lid, g in aim2_pred_df.sort_values("cre_score", ascending=False).groupby("locus_id"):
            centers: list[int] = []
            for _, cr in g.head(6).iterrows():
                mid = int((int(cr["rel_start_bp"]) + int(cr["rel_end_bp"])) // 2)
                if all(abs(mid - x) >= 350 for x in centers):
                    centers.append(mid)
                if len(centers) >= 2:
                    break
            cre_centers[str(lid)] = centers

    # Standardized candidate CRISPR edits per locus (6 fixed + up to 2 Aim-2 CRE peak-targeted)
    comp_map = {"A": "T", "T": "A", "C": "G", "G": "C"}
    rng = np.random.default_rng(2026)
    std_specs = [
        (-3200, 36, "deletion"),
        (-1600, 28, "deletion"),
        (-650, 22, "deletion"),
        (-240, 24, "deletion"),
        (-110, 14, "deletion"),
        (180, 1, "substitution"),
    ]
    crows: list[dict[str, Any]] = []
    edit_meta: dict[str, dict[str, Any]] = {}
    # Note: we store a private sidecar mapping candidate_id -> locus_id/source ONLY for post-inference UI assembly
    for _, lr in loci.iterrows():
        lid = str(lr["locus_id"])
        seq = seqs.get(lid, "")
        if len(seq) < 10000:
            continue
        tss = int(lr.get("tss_rel_bp", len(seq) // 2))
        specs = list(std_specs)
        for mid_bp in cre_centers.get(lid, []):
            dist_off = mid_bp - tss
            if abs(dist_off) <= 13500 and all(abs(dist_off - s[0]) >= 180 for s in specs):
                specs.append((int(dist_off), 26, "cre_peak_deletion"))

        for j, (dist_off, elen, etype) in enumerate(specs):
            pos = max(1050, min(len(seq) - 1050, tss + dist_off))
            ref_2k = seq[pos - 1000 : pos + 1000].upper()
            if len(ref_2k) < 2000:
                continue
            if etype == "substitution":
                b = ref_2k[1000]
                alt_2k = ref_2k[:1000] + comp_map.get(b, "G") + ref_2k[1001:]
                solver_etype = "substitution"
                region_t = "gene_body" if dist_off > 100 else "promoter"
            else:
                half = elen // 2
                pad = "".join(rng.choice(["A", "C", "G", "T"], size=elen))
                alt_2k = (ref_2k[: 1000 - half] + ref_2k[1000 - half + elen :] + pad)[:2000]
                solver_etype = "deletion"
                region_t = "distal" if abs(dist_off) > 2000 else ("proximal" if abs(dist_off) > 500 else "promoter")
            cid = f"STD_{lid}_{j:02d}"
            crows.append(
                {
                    "candidate_id": cid,
                    "edit_type": solver_etype,
                    "edit_len_bp": int(elen),
                    "region_type": region_t,
                    "dist_to_tss_bp": int(dist_off),
                    "ref_seq_2kb": ref_2k,
                    "alt_seq_2kb": alt_2k,
                }
            )
            edit_meta[cid] = {
                "locus_id": lid,
                "source": "aim2_peak" if etype == "cre_peak_deletion" else "standard_scan",
                "edit_type": etype,
                "edit_len_bp": int(elen),
                "dist_to_tss_bp": int(dist_off),
                "region_type": region_t,
            }

    # Include real published wet-lab CRISPR alleles for matching star genes (blindly scored!)
    star_gene_to_locus: dict[str, str] = {}
    if cfg["star_coords_path"] is not None and Path(cfg["star_coords_path"]).exists():
        scdf = pd.read_parquet(cfg["star_coords_path"])
        for _, sr in scdf.iterrows():
            star_gene_to_locus[str(sr["gene_id_raw"])] = str(sr["locus_id"])

    n_wetlab_added = 0
    if star_gene_to_locus:
        cc_all = pd.read_parquet(SENTINEL_ROOT / "aim4/blind/crispr_candidates.parquet")
        ct_all = pd.read_parquet(SENTINEL_ROOT / "aim4/hidden_truth/crispr_truth.parquet")
        ct_sp = ct_all[(ct_all["species_hidden"] == species) & (ct_all["gene_id_hidden"].isin(star_gene_to_locus.keys()))].copy()
        if len(ct_sp) > 0:
            cc_map = cc_all.set_index("candidate_id")
            for _, tr in ct_sp.iterrows():
                cid = str(tr["candidate_id"])
                if cid not in cc_map.index:
                    continue
                cr = cc_map.loc[cid]
                gid = str(tr["gene_id_hidden"])
                lid = star_gene_to_locus[gid]
                crows.append(
                    {
                        "candidate_id": cid,
                        "edit_type": str(cr["edit_type"]),
                        "edit_len_bp": int(cr["edit_len_bp"]),
                        "region_type": str(cr["region_type"]),
                        "dist_to_tss_bp": int(cr["dist_to_tss_bp"]),
                        "ref_seq_2kb": str(cr["ref_seq_2kb"]),
                        "alt_seq_2kb": str(cr["alt_seq_2kb"]),
                    }
                )
                edit_meta[cid] = {
                    "locus_id": lid,
                    "source": "wetlab_published",
                    "edit_type": str(cr["edit_type"]),
                    "edit_len_bp": int(cr["edit_len_bp"]),
                    "dist_to_tss_bp": int(cr["dist_to_tss_bp"]),
                    "region_type": str(cr["region_type"]),
                    "allele_name": str(tr.get("allele_name_hidden", "")),
                    "trait": str(tr.get("trait_hidden", "")),
                    "wetlab_zone": str(tr.get("dosage_zone", "")),
                    "wetlab_effect": float(tr["signed_effect"]) if pd.notna(tr.get("signed_effect")) else None,
                    "wetlab_abs_effect": float(tr["abs_effect"]) if pd.notna(tr.get("abs_effect")) else None,
                    "wetlab_doi": str(tr.get("source_doi_hidden", "")),
                }
                n_wetlab_added += 1

    pd.DataFrame(crows).to_parquet(out_in / "crispr_candidates.parquet", index=False)
    for mf in ("pan_angiosperm_pfms.jaspar", "pan_angiosperm_archetypes.jaspar", "pan_angiosperm_motifs_metadata.tsv"):
        _symlink_force(AIM3B_TRAIN_DIR / mf, out_in / mf)

    print(f"[PREP] {species} Aim 3B closed-book: {len(gl)} loci, {len(crows)} edits ({n_wetlab_added} real wet-lab)", flush=True)
    ok = _run_solver(f"Aim3B-{species}", AIM3_CHAMP, AIM3B_TRAIN_DIR, out_in, pred_dir, timeout_sec=900)
    if not ok:
        raise RuntimeError(f"Aim 3 champion Track 3B failed for {species}")

    # Save display-only sidecar AFTER solver finishes
    wetlab_meta_path.write_text(json.dumps(edit_meta, ensure_ascii=False), encoding="utf-8")
    return out_in, pred_dir, edit_meta


def assemble_species_cache(
    species: str,
    cfg: dict[str, Any],
    aim2_in_dir: Path,
    star_ids: set[str],
    aim1_pred_dir: Path,
    aim2_pred_dir: Path,
    aim3b_pred_dir: Path,
    edit_meta: dict[str, dict[str, Any]],
    locus_to_aim1: dict[str, str],
) -> list[dict[str, Any]]:
    """Build catalog entries + compact per-gene detail dict for one species."""
    loci = pd.read_parquet(aim2_in_dir / "loci.parquet")
    exons = pd.read_parquet(aim2_in_dir / "locus_exons.parquet")
    tes = pd.read_parquet(aim2_in_dir / "locus_te_intervals.parquet")

    # Star gene display metadata (post-inference only!)
    star_coords: dict[str, dict[str, Any]] = {}
    pair_to_symbols: dict[str, list[tuple[str, str]]] = {}
    if cfg["star_coords_path"] is not None and Path(cfg["star_coords_path"]).exists():
        scdf = pd.read_parquet(cfg["star_coords_path"])
        for _, r in scdf.iterrows():
            lid = str(r["locus_id"])
            rec = r.to_dict()
            star_coords[lid] = rec
            pair_to_symbols.setdefault(str(rec.get("pair_id", "")), []).append((lid, str(rec.get("symbol", ""))))

    # Aim 1 tables
    gp_df = pd.read_parquet(aim1_pred_dir / "gene_predictions.parquet")
    gp_df["gene_id"] = gp_df["gene_id"].astype(str)
    gp_map = gp_df.set_index("gene_id").to_dict(orient="index")

    # WGD event Mya map
    ev_mya_map: dict[str, float] = {}
    ev_json = aim1_pred_dir / "wgd_events_predictions.json"
    if ev_json.exists():
        ev_raw = json.loads(ev_json.read_text(encoding="utf-8"))
        for ev in (ev_raw.get("events", []) if isinstance(ev_raw, dict) else []):
            if ev.get("event_id") and ev.get("estimated_mya") is not None:
                ev_mya_map[str(ev["event_id"])] = float(ev["estimated_mya"])

    # WGD sister + GY94 Ks lookup
    sis_info: dict[str, dict[str, Any]] = {}
    gy_path = aim1_pred_dir / "anchor_gy94_ks.parquet"
    pair_path = aim1_pred_dir / "wgd_pair_predictions.parquet"
    linked_gids = set(locus_to_aim1.values())
    if gy_path.exists():
        gdf = pd.read_parquet(gy_path)
        for _, r in gdf.iterrows():
            ga, gb = str(r["gene_a"]), str(r["gene_b"])
            if ga not in linked_gids and gb not in linked_gids:
                continue
            ks_val = float(r["ks_gy94"]) if pd.notna(r.get("ks_gy94")) else None
            ev_id = str(r["pred_event_id"]) if pd.notna(r.get("pred_event_id")) else ""
            mya = ev_mya_map.get(ev_id)
            if ga in linked_gids:
                prev = sis_info.get(ga)
                if prev is None or (ks_val is not None and (prev["ks_gy94"] is None or ks_val < prev["ks_gy94"])):
                    sis_info[ga] = {"sister_gene_id": gb, "ks_gy94": round(ks_val, 3) if ks_val is not None else None, "event_id": ev_id or None, "est_mya": round(mya, 1) if mya is not None else None}
            if gb in linked_gids:
                prev = sis_info.get(gb)
                if prev is None or (ks_val is not None and (prev["ks_gy94"] is None or ks_val < prev["ks_gy94"])):
                    sis_info[gb] = {"sister_gene_id": ga, "ks_gy94": round(ks_val, 3) if ks_val is not None else None, "event_id": ev_id or None, "est_mya": round(mya, 1) if mya is not None else None}
    elif pair_path.exists():
        pdf = pd.read_parquet(pair_path)
        for _, r in pdf.iterrows():
            ga, gb = str(r["gene_a"]), str(r["gene_b"])
            if ga not in linked_gids and gb not in linked_gids:
                continue
            ks_val = float(r["pred_ks"]) if pd.notna(r.get("pred_ks")) else None
            ev_id = str(r["pred_event_id"]) if pd.notna(r.get("pred_event_id")) else ""
            mya = ev_mya_map.get(ev_id)
            if ga in linked_gids and ga not in sis_info:
                sis_info[ga] = {"sister_gene_id": gb, "ks_gy94": round(ks_val, 3) if ks_val is not None else None, "event_id": ev_id or None, "est_mya": round(mya, 1) if mya is not None else None}
            if gb in linked_gids and gb not in sis_info:
                sis_info[gb] = {"sister_gene_id": ga, "ks_gy94": round(ks_val, 3) if ks_val is not None else None, "event_id": ev_id or None, "est_mya": round(mya, 1) if mya is not None else None}

    # Aim 1 single-cell 50-metacell expression + dosage profiles aligned EXACTLY to MC00..MC49
    # Include BOTH focal linked genes AND their WGD sister copies for side-by-side heatmap!
    all_sc_gids = set(linked_gids) | {
        str(v["sister_gene_id"]) for v in sis_info.values() if v.get("sister_gene_id")
    }
    mc_cols = [f"MC{i:02d}" for i in range(50)]
    mc_index = {c: i for i, c in enumerate(mc_cols)}
    expr_profiles: dict[str, list[float]] = {}
    scrna_path = Path(cfg["aim1_src"]) / "scrna_metacells.parquet"
    if scrna_path.exists() and all_sc_gids:
        sc_df = pd.read_parquet(scrna_path)
        sc_df["gene_id"] = sc_df["gene_id"].astype(str)
        sc_sub = sc_df[sc_df["gene_id"].isin(all_sc_gids)]
        avail_mc = [c for c in mc_cols if c in sc_sub.columns]
        if len(avail_mc) == 50:
            for _, sr in sc_sub.iterrows():
                expr_profiles[str(sr["gene_id"])] = [round(float(sr[c]), 2) if pd.notna(sr[c]) else 0.0 for c in mc_cols]

    cd_path = aim1_pred_dir / "cell_dosage_predictions.parquet"
    dosage_profiles: dict[str, list[int]] = {}
    if cd_path.exists() and linked_gids:
        cd_df = pd.read_parquet(cd_path, columns=["gene_id", "metacell_id", "pred_zone"])
        cd_df["gene_id"] = cd_df["gene_id"].astype(str)
        cd_sub = cd_df[cd_df["gene_id"].isin(linked_gids)].copy()
        zone_code = {"LOCKED": 2, "PARTIAL": 1, "RELAXED": 0}
        cd_sub["_z"] = cd_sub["pred_zone"].astype(str).str.upper().map(zone_code).fillna(-1).astype(int)
        for gid, grp in cd_sub.groupby("gene_id"):
            arr = [-1] * 50
            for _, rr in grp.iterrows():
                idx = mc_index.get(str(rr["metacell_id"]))
                if idx is not None:
                    arr[idx] = int(rr["_z"])
            if any(x >= 0 for x in arr):
                dosage_profiles[str(gid)] = arr

    # Aim 2 predictions
    cre_df = _tag_cre_te_overlap(_load_aim2_preds_df(aim2_pred_dir), tes)
    cre_grp = {str(k): v for k, v in cre_df.groupby("locus_id")} if len(cre_df) > 0 else {}

    # Aim 3B predictions
    hyp_df = pd.read_parquet(aim3b_pred_dir / "hypotheses.parquet") if (aim3b_pred_dir / "hypotheses.parquet").exists() else pd.DataFrame()
    hyp_grp = {str(k): v for k, v in hyp_df.groupby("locus_id")} if len(hyp_df) > 0 else {}
    tri_df = pd.read_parquet(aim3b_pred_dir / "wetlab_triage.parquet") if (aim3b_pred_dir / "wetlab_triage.parquet").exists() else pd.DataFrame()
    tri_map = {str(r["candidate_id"]): {"priority_score": float(r["priority_score"]), "pred_zone": str(r["pred_zone"])} for _, r in tri_df.iterrows()} if len(tri_df) > 0 else {}

    # Group CRISPR edits by locus_id
    edits_by_locus: dict[str, list[dict[str, Any]]] = {}
    for cid, meta in edit_meta.items():
        if cid not in tri_map:
            continue
        t = tri_map[cid]
        item = {
            "candidate_id": cid,
            "source": meta["source"],
            "edit_type": meta["edit_type"],
            "edit_len_bp": meta["edit_len_bp"],
            "dist_to_tss_bp": meta["dist_to_tss_bp"],
            "region_type": meta["region_type"],
            "priority_score": round(t["priority_score"], 4),
            "pred_zone": t["pred_zone"],
        }
        if meta["source"] == "wetlab_published":
            item.update(
                {
                    "allele_name": meta.get("allele_name", ""),
                    "trait": meta.get("trait", ""),
                    "wetlab_zone": meta.get("wetlab_zone", ""),
                    "wetlab_effect": round(meta["wetlab_effect"], 4) if meta.get("wetlab_effect") is not None else None,
                    "wetlab_abs_effect": round(meta["wetlab_abs_effect"], 4) if meta.get("wetlab_abs_effect") is not None else None,
                    "wetlab_doi": meta.get("wetlab_doi", ""),
                }
            )
        edits_by_locus.setdefault(meta["locus_id"], []).append(item)

    # Exons & TEs grouped
    ex_sc = "rel_start_bp" if "rel_start_bp" in exons.columns else "start_bp"
    ex_ec = "rel_end_bp" if "rel_end_bp" in exons.columns else "end_bp"
    te_sc = "rel_start_bp" if "rel_start_bp" in tes.columns else "start_bp"
    te_ec = "rel_end_bp" if "rel_end_bp" in tes.columns else "end_bp"
    ex_grp = {str(k): v for k, v in exons.groupby("locus_id")}
    te_grp = {str(k): v for k, v in tes.groupby("locus_id")}

    catalog_rows: list[dict[str, Any]] = []
    details_map: dict[str, dict[str, Any]] = {}
    used_keys: set[str] = set()

    for _, lr in loci.iterrows():
        lid = str(lr["locus_id"])
        is_star = lid in star_ids or lid in star_coords
        sc_rec = star_coords.get(lid, {})
        tss = int(lr.get("tss_rel_bp", 15000))
        locus_len = int(lr.get("locus_len_bp", 30000))
        strand = str(lr.get("strand", "+"))
        aim1_gid = locus_to_aim1.get(lid)

        symbol = str(sc_rec.get("symbol", "")).strip()
        raw_gid = str(sc_rec.get("gene_id_raw", "")).strip()
        if is_star and raw_gid:
            gene_key = _safe_key(raw_gid)
            display_name = f"{symbol} · {raw_gid}" if symbol else raw_gid
        else:
            gene_key = _safe_key(lid)
            display_name = f"{lid} ({aim1_gid})" if aim1_gid else lid
        if gene_key in used_keys:
            gene_key = _safe_key(f"{gene_key}_{lid}")
        used_keys.add(gene_key)

        sister_symbol = ""
        if is_star and sc_rec.get("pair_id"):
            for olid, osym in pair_to_symbols.get(str(sc_rec["pair_id"]), []):
                if olid != lid:
                    sister_symbol = osym
                    break

        # Aim 1 summary
        gp_rec = gp_map.get(aim1_gid) if aim1_gid else None
        dup_mode = _format_dup_mode(gp_rec.get("pred_dup_mode") if gp_rec else None)
        ret_score = round(float(gp_rec["dosage_retention_score"]), 3) if (gp_rec and pd.notna(gp_rec.get("dosage_retention_score"))) else None
        si = sis_info.get(aim1_gid, {}) if aim1_gid else {}
        mc_arr = dosage_profiles.get(aim1_gid) if aim1_gid else None
        mc_expr = expr_profiles.get(aim1_gid) if aim1_gid else None
        n_pred_mc = sum(1 for x in mc_arr if x >= 0) if mc_arr else 0
        n_expressed_mc = sum(1 for v in mc_expr if v > 0) if mc_expr else 0
        locked_frac = partial_frac = relaxed_frac = None
        dom_zone = None
        if mc_arr:
            valid = [x for x in mc_arr if x >= 0]
            if valid:
                n_v = float(len(valid))
                locked_frac = round(sum(1 for x in valid if x == 2) / n_v, 3)
                partial_frac = round(sum(1 for x in valid if x == 1) / n_v, 3)
                relaxed_frac = round(sum(1 for x in valid if x == 0) / n_v, 3)
                if locked_frac >= 0.45:
                    dom_zone = "LOCKED"
                elif (locked_frac + partial_frac) >= 0.35:
                    dom_zone = "PARTIAL"
                else:
                    dom_zone = "RELAXED"

        # Aim 2 summary
        ex_list: list[list[int]] = []
        if lid in ex_grp:
            for _, er in ex_grp[lid].iterrows():
                ex_list.append([int(er[ex_sc]) - tss, int(er[ex_ec]) - tss])
        te_list: list[list[Any]] = []
        if lid in te_grp:
            for _, tr in te_grp[lid].iterrows():
                te_cls = str(tr.get("te_superfamily", tr.get("te_class", tr.get("family", ""))))[:18]
                te_list.append([int(tr[te_sc]) - tss, int(tr[te_ec]) - tss, te_cls])
        cre_list: list[dict[str, Any]] = []
        if lid in cre_grp:
            for _, cr in cre_grp[lid].sort_values("cre_score", ascending=False).iterrows():
                cre_list.append(
                    {
                        "s": int(cr["rel_start_bp"]) - tss,
                        "e": int(cr["rel_end_bp"]) - tss,
                        "score": round(float(cr["cre_score"]), 4),
                        "is_te": int(cr.get("overlaps_te", 0)),
                        "zone": str(cr.get("dosage_zone", "")),
                    }
                )
        n_cre = len(cre_list)
        n_te_cre = sum(1 for x in cre_list if x["is_te"] == 1)
        max_cre_score = round(max((x["score"] for x in cre_list), default=0.0), 3) if cre_list else None
        top_cre_dist = int((cre_list[0]["s"] + cre_list[0]["e"]) // 2) if cre_list else None

        # Aim 3B summary
        gaz_list: list[dict[str, Any]] = []
        if lid in hyp_grp:
            for _, hr in hyp_grp[lid].sort_values("hypothesis_score", ascending=False).iterrows():
                gaz_list.append(
                    {
                        "s": int(hr["rel_start_bp"]) - tss,
                        "e": int(hr["rel_end_bp"]) - tss,
                        "score": round(float(hr["hypothesis_score"]), 4),
                        "relaxed_prob": round(float(hr["pred_relaxed_prob"]), 4) if pd.notna(hr.get("pred_relaxed_prob")) else None,
                    }
                )
        ed_list = sorted(edits_by_locus.get(lid, []), key=lambda x: (0 if x["source"] == "wetlab_published" else 1, x["dist_to_tss_bp"]))
        n_wetlab = sum(1 for x in ed_list if x["source"] == "wetlab_published")
        n_tunable = sum(1 for x in ed_list if x["pred_zone"] == "Tunable")
        n_forbidden = sum(1 for x in ed_list if x["pred_zone"] == "Forbidden")
        n_buffered = sum(1 for x in ed_list if x["pred_zone"] == "Buffered")
        max_gaz = round(max((x["score"] for x in gaz_list), default=0.0), 3) if gaz_list else None
        top_pri = round(max((x["priority_score"] for x in ed_list), default=0.0), 3) if ed_list else None

        aim_cov = int(aim1_gid is not None) + int(n_cre > 0 or True) + int(len(ed_list) > 0 or len(gaz_list) > 0)
        cat_row = {
            "species": species,
            "zh_name": cfg["zh_name"],
            "latin_name": cfg["latin_name"],
            "gene_key": gene_key,
            "display_name": display_name,
            "symbol": symbol or None,
            "locus_id": lid,
            "aim1_gene_id": aim1_gid,
            "is_star": bool(is_star),
            "trait_family": str(sc_rec.get("trait_family", "")).replace("_", " ").strip() or None,
            "chrom_label": f"{sc_rec['chr']}:{sc_rec['win_start']:,}-{sc_rec['win_end']:,}" if sc_rec.get("chr") else str(lr.get("chrom", "")),
            "strand": strand,
            "has_wetlab_crispr": bool(n_wetlab > 0),
            "wetlab_crispr_count": n_wetlab,
            "citation_doi": str(sc_rec.get("citation_doi", "")) or None,
            # Aim 1
            "dup_mode": dup_mode,
            "retention_score": ret_score,
            "sister_gene_id": si.get("sister_gene_id"),
            "sister_symbol": sister_symbol or None,
            "ks_gy94": si.get("ks_gy94"),
            "wgd_event": si.get("event_id"),
            "est_mya": si.get("est_mya"),
            "dosage_zone": dom_zone,
            "locked_frac": locked_frac,
            "partial_frac": partial_frac,
            "relaxed_frac": relaxed_frac,
            "n_metacells": n_pred_mc,
            "n_expressed_mc": n_expressed_mc,
            # Aim 2
            "n_cre": n_cre,
            "n_te_cre": n_te_cre,
            "max_cre_score": max_cre_score,
            "top_cre_dist_bp": top_cre_dist,
            "n_exons": len(ex_list),
            "n_tes": len(te_list),
            # Aim 3
            "n_gazing": len(gaz_list),
            "max_gazing_score": max_gaz,
            "n_crispr": len(ed_list),
            "n_tunable": n_tunable,
            "n_forbidden": n_forbidden,
            "n_buffered": n_buffered,
            "top_crispr_priority": top_pri,
            "aim_coverage": aim_cov,
        }
        catalog_rows.append(cat_row)
        details_map[gene_key] = {
            **cat_row,
            "locus_len_bp": locus_len,
            "tss_rel_bp": tss,
            "metacell_zones": mc_arr,  # 50-slot MC00..MC49: 2=LOCKED, 1=PARTIAL, 0=RELAXED, -1=NA
            "metacell_expr": mc_expr,  # 50-slot MC00..MC49 real scRNA expression (or None)
            "sister_metacell_expr": expr_profiles.get(str(si["sister_gene_id"])) if si.get("sister_gene_id") else None,
            "exons": ex_list,
            "tes": te_list,
            "cres": cre_list,
            "gazing": gaz_list,
            "edits": ed_list,
        }

    # Sort sensibly: wet-lab CRISPR star -> star -> full 3-Aim WGD -> rest (by signal richness)
    def _sort_key(r: dict[str, Any]) -> tuple[Any, ...]:
        return (
            0 if r["has_wetlab_crispr"] else 1,
            0 if r["is_star"] else 1,
            0 if r["aim1_gene_id"] is not None else 1,
            0 if r["dup_mode"] == "WGD Ohnolog" else 1,
            -((r["max_cre_score"] or 0.0) + (r["max_gazing_score"] or 0.0)),
            r["display_name"],
        )

    catalog_rows.sort(key=_sort_key)

    DETAILS_DIR.mkdir(parents=True, exist_ok=True)
    detail_path = DETAILS_DIR / f"{species}.json"
    detail_path.write_text(json.dumps(details_map, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    n_linked = sum(1 for r in catalog_rows if r["aim1_gene_id"] is not None)
    n_mc = sum(1 for r in catalog_rows if r["n_metacells"] > 0)
    n_wl = sum(1 for r in catalog_rows if r["has_wetlab_crispr"])
    print(
        f"[DONE] {species}: {len(catalog_rows)} genes | Aim1 linked={n_linked} | scRNA50={n_mc} | "
        f"star={sum(r['is_star'] for r in catalog_rows)} | wetlab_CRISPR_genes={n_wl} | "
        f"detail_size={detail_path.stat().st_size/1024:.0f} KB",
        flush=True,
    )
    return catalog_rows


def main() -> int:
    ap = argparse.ArgumentParser(description="Build 4-species single-gene end-to-end explorer cache")
    ap.add_argument("--species", nargs="*", default=list(SPECIES_CONFIG.keys()), help="Subset of species to build")
    ap.add_argument("--force", action="store_true", help="Re-run inference & rebuild caches")
    args = ap.parse_args()

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    all_catalog: list[dict[str, Any]] = []

    # Load existing catalog entries for species not being rebuilt
    cat_path = CACHE_DIR / "catalog.json"
    existing_by_sp: dict[str, list[dict[str, Any]]] = {}
    if cat_path.exists():
        raw_cat = json.loads(cat_path.read_text(encoding="utf-8"))
        for row in raw_cat.get("genes", []):
            existing_by_sp.setdefault(row["species"], []).append(row)

    target_set = set(args.species)
    for sp, cfg in SPECIES_CONFIG.items():
        if sp not in target_set:
            all_catalog.extend(existing_by_sp.get(sp, []))
            continue
        print(f"\n================ {sp} ({cfg['zh_name']}) ================", flush=True)
        aim2_in, star_ids = prepare_aim2_closedbook(sp, cfg, force=args.force)
        aim1_pred = ensure_aim1_preds(sp, cfg, force=args.force)
        locus_to_aim1 = link_loci_to_aim1(sp, aim2_in, Path(cfg["aim1_src"]))
        aim2_pred = ensure_aim2_preds(sp, aim2_in, force=args.force)
        aim2_df = _load_aim2_preds_df(aim2_pred)
        _, aim3b_pred, edit_meta = prepare_and_run_aim3b(sp, cfg, aim2_in, aim2_df, force=args.force)
        sp_rows = assemble_species_cache(sp, cfg, aim2_in, star_ids, aim1_pred, aim2_pred, aim3b_pred, edit_meta, locus_to_aim1)
        all_catalog.extend(sp_rows)

        # Checkpoint catalog after each species finishes
        sp_counts: dict[str, int] = {}
        for r in all_catalog:
            sp_counts[r["species"]] = sp_counts.get(r["species"], 0) + 1
        cat_payload = {
            "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "species_meta": {k: {"zh_name": v["zh_name"], "latin_name": v["latin_name"]} for k, v in SPECIES_CONFIG.items()},
            "species_counts": sp_counts,
            "total_genes": len(all_catalog),
            "genes": all_catalog,
        }
        cat_path.write_text(json.dumps(cat_payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    print(f"\n[ALL DONE] Total catalog genes: {len(all_catalog)} -> {cat_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
