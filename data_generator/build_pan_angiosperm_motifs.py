#!/usr/bin/env python3
"""Build a provenance-verified, clade-balanced Pan-Angiosperm TFBS motif library.

Directly remediates the Arabidopsis-centric bias in legacy `JASPAR2024_CORE_plants_non-redundant_pfms.jaspar`
(805 matrices, ~70% Arabidopsis thaliana DAP-seq).

Sources (100% direct experimental, ZERO ortholog-transferred motifs disguised as crops):
  1. JASPAR 2026 CORE Plants Non-Redundant (927 matrices + full REST species/family/assay metadata).
  2. PlantTFDB v5.0 (Gao Lab) direct non-transfer entries ONLY (`Datasource_ID` does NOT contain "transfer from"):
       Zma (9), Osj (12), Tae (1), Gma (1), Ptr (1).
  3. (Transparently documented) Zenodo 14991915 (Galli et al. 2025) returned HTTP 403 anti-bot from this network;
     Bitbucket Tu et al. 2020 repo hosts pipelines/predictions without raw PFM bundles.

Outputs:
  - pan_angiosperm_pfms.jaspar          (clade-balanced, deduplicated, Arabidopsis share < 40%)
  - pan_angiosperm_archetypes.jaspar    (<= 120 non-redundant TF-family archetype clusters, max pairwise sim < 0.95)
  - pan_angiosperm_motifs_metadata.tsv  (full provenance per motif)
  - pan_angiosperm_motifs_metadata.parquet
  - debiasing_summary.json              (Before vs After taxonomic & GC-background calibration stats)
"""

from __future__ import annotations

import argparse
import collections
import gzip
import json
import math
import re
import shutil
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = Path("/Volumes/PortableSSD/plant-ohnolog-data/tf_regulation/pan_angiosperm_raw")
OUT_DIR = Path("/Volumes/PortableSSD/plant-ohnolog-data/tf_regulation/pan_angiosperm_v1")
LEGACY_J2024 = Path("/Volumes/PortableSSD/plant-ohnolog-data/tf_regulation/JASPAR2024_CORE_plants_non-redundant_pfms.jaspar")

MONOCOT_GENERA = (
    "Zea mays",
    "Oryza sativa",
    "Triticum aestivum",
    "Hordeum vulgare",
    "Sorghum bicolor",
    "Brachypodium",
    "Setaria",
    "Panicum",
    "Aegilops",
)
NON_SEED_GENERA = ("Physcomitrium", "Physcomitrella", "Selaginella", "Marchantia", "Chlamydomonas")

PLANTTFDB_SPECIES = {
    "Zma": ("Zea mays", "monocot"),
    "Osj": ("Oryza sativa Japonica Group", "monocot"),
    "Tae": ("Triticum aestivum", "monocot"),
    "Gma": ("Glycine max", "dicot_other"),
    "Ptr": ("Populus trichocarpa", "dicot_other"),
}


def classify_clade(species_name: str) -> str:
    s = species_name.strip()
    if "Arabidopsis" in s:
        return "arabidopsis"
    if any(g.lower() in s.lower() for g in MONOCOT_GENERA):
        return "monocot"
    if any(g.lower() in s.lower() for g in NON_SEED_GENERA):
        return "bryophyte_other"
    return "dicot_other"


def normalize_pfm(mat: np.ndarray) -> np.ndarray | None:
    """Validate and return (4, W) float64 matrix of counts/weights (rows: A, C, G, T)."""
    if mat.ndim != 2 or mat.shape[0] != 4:
        return None
    w = mat.shape[1]
    if w < 5 or w > 30:
        return None
    if not np.all(np.isfinite(mat)) or np.any(mat < 0):
        return None
    col_sums = mat.sum(axis=0)
    if np.any(col_sums <= 0):
        return None
    return mat.astype(np.float64)


def pfm_to_ppm(pfm: np.ndarray, pseudocount: float = 0.01) -> np.ndarray:
    p = pfm + pseudocount
    return p / p.sum(axis=0, keepdims=True)


def motif_ic_bits(pfm: np.ndarray) -> float:
    ppm = pfm_to_ppm(pfm, pseudocount=1e-6)
    ent = -np.sum(ppm * np.log2(np.clip(ppm, 1e-12, 1.0)), axis=0)
    return float(np.sum(np.maximum(0.0, 2.0 - ent)))


def motif_gc(pfm: np.ndarray) -> float:
    ppm = pfm_to_ppm(pfm, pseudocount=1e-6)
    return float(np.mean(ppm[1, :] + ppm[2, :]))


def revcomp_pfm(pfm: np.ndarray) -> np.ndarray:
    # A<->T (0<->3), C<->G (1<->2), reverse columns
    return pfm[::-1, ::-1].copy()


def _column_centered(ppm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    c = ppm - 0.25
    nrm = np.sqrt(np.sum(c * c, axis=0))
    return c, nrm


def max_aligned_ic_pearson(ppm_a: np.ndarray, ppm_b: np.ndarray, min_overlap: int = 5) -> float:
    """Strand-aware max mean IC-weighted Pearson correlation across sliding alignments."""
    wa = ppm_a.shape[1]
    wb = ppm_b.shape[1]
    req = min(min_overlap, wa, wb)
    best = -1.0
    ca, na = _column_centered(ppm_a)
    for b_mat in (ppm_b, ppm_b[::-1, ::-1]):
        cb, nb = _column_centered(b_mat)
        # shift of b relative to a: s in [-(wb-req), wa-req]
        for s in range(-(wb - req), wa - req + 1):
            a0 = max(0, s)
            b0 = max(0, -s)
            ov = min(wa - a0, wb - b0)
            if ov < req:
                continue
            xa = ca[:, a0 : a0 + ov]
            xb = cb[:, b0 : b0 + ov]
            denom = na[a0 : a0 + ov] * nb[b0 : b0 + ov]
            dot = np.sum(xa * xb, axis=0)
            good = denom > 1e-12
            if not np.any(good):
                continue
            corrs = dot[good] / denom[good]
            # Penalize short partial overlaps gently relative to longer full overlaps
            ov_weight = ov / float(max(wa, wb))
            score = float(np.mean(corrs)) * (0.5 + 0.5 * ov_weight)
            if score > best:
                best = score
    return max(-1.0, min(1.0, best))


def compute_similarity_matrix(records: list[dict[str, Any]]) -> np.ndarray:
    n = len(records)
    ppms = [pfm_to_ppm(r["pfm"], pseudocount=1e-4) for r in records]
    sim = np.eye(n, dtype=np.float64)
    for i in range(n):
        pi = ppms[i]
        for j in range(i + 1, n):
            s = max_aligned_ic_pearson(pi, ppms[j], min_overlap=5)
            sim[i, j] = s
            sim[j, i] = s
    return sim


def parse_jaspar_file(path: Path) -> dict[str, tuple[str, np.ndarray]]:
    out: dict[str, tuple[str, np.ndarray]] = {}
    cur_id = ""
    cur_name = ""
    rows: list[list[float]] = []

    def flush() -> None:
        nonlocal cur_id, cur_name, rows
        if cur_id and len(rows) == 4:
            mat = normalize_pfm(np.asarray(rows, dtype=np.float64))
            if mat is not None:
                out[cur_id] = (cur_name, mat)
        cur_id, cur_name, rows = "", "", []

    for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = ln.strip()
        if not s:
            continue
        if s.startswith(">"):
            flush()
            parts = s[1:].split(None, 1)
            cur_id = parts[0].strip()
            cur_name = parts[1].strip() if len(parts) > 1 else cur_id
        elif "[" in s and "]" in s:
            inner = s.split("[", 1)[1].split("]", 1)[0]
            rows.append([float(x) for x in inner.split()])
    flush()
    return out


def fetch_url_bytes(url: str, dst: Path, timeout: int = 25) -> bytes:
    if dst.exists() and dst.stat().st_size > 0:
        return dst.read_bytes()
    dst.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (plant-ohnolog-verifier)"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read()
    dst.write_bytes(data)
    return data


def parse_meme_gz(path: Path) -> dict[str, np.ndarray]:
    """Parse MEME v4 format into {motif_id: (4, W) count-scaled PFM}."""
    txt = gzip.open(path, "rt", encoding="utf-8", errors="ignore").read()
    out: dict[str, np.ndarray] = {}
    lines = txt.splitlines()
    i = 0
    while i < len(lines):
        ln = lines[i].strip()
        if ln.startswith("MOTIF "):
            toks = ln.split()
            mid = toks[1] if len(toks) > 1 else ""
            alt = toks[2] if len(toks) > 2 else ""
            i += 1
            nsites = 100.0
            width = 0
            while i < len(lines) and not lines[i].strip().startswith("letter-probability matrix"):
                i += 1
            if i >= len(lines):
                break
            hdr = lines[i].strip()
            mw = re.search(r"w=\s*(\d+)", hdr)
            mn = re.search(r"nsites=\s*(\d+(?:\.\d+)?)", hdr)
            if mw:
                width = int(mw.group(1))
            if mn:
                nsites = float(mn.group(1))
            i += 1
            mat_rows = []
            while i < len(lines) and len(mat_rows) < (width or 100):
                s = lines[i].strip()
                if not s or s.startswith("MOTIF ") or s.startswith("URL"):
                    break
                vals = [float(x) for x in s.split()[:4]]
                if len(vals) == 4:
                    mat_rows.append(vals)
                i += 1
            if mat_rows:
                arr = np.asarray(mat_rows, dtype=np.float64).T * max(20.0, min(500.0, nsites))
                normed = normalize_pfm(arr)
                if normed is not None:
                    out[mid] = normed
                    if alt:
                        out[alt] = normed
            continue
        i += 1
    return out


def load_jaspar2026_records() -> list[dict[str, Any]]:
    meta_path = RAW_DIR / "jaspar2026_meta_full.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing cached JASPAR 2026 metadata: {meta_path}")
    raw_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    pfms_file = parse_jaspar_file(RAW_DIR / "JASPAR2026_CORE_plants_nr.jaspar")

    records: list[dict[str, Any]] = []
    for mid, sp_names, fam, cls, typ, name, pmids, pfm_dict in raw_meta:
        mat = None
        if mid in pfms_file:
            mat = pfms_file[mid][1]
        elif isinstance(pfm_dict, dict) and all(k in pfm_dict for k in ("A", "C", "G", "T")):
            mat = normalize_pfm(np.asarray([pfm_dict["A"], pfm_dict["C"], pfm_dict["G"], pfm_dict["T"]], dtype=np.float64))
        if mat is None:
            continue
        ic = motif_ic_bits(mat)
        if ic < 4.0:
            continue
        # Pick primary non-Arabidopsis species if multi-species, else first species
        primary_sp = next((s for s in sp_names if "Arabidopsis" not in s), sp_names[0] if sp_names else "unknown")
        clade = classify_clade(primary_sp)
        records.append(
            {
                "motif_id": mid,
                "tf_name": str(name).strip(),
                "tf_family": str(fam).strip() if fam else "Unknown",
                "tf_class": str(cls).strip() if cls else "Unknown",
                "source_db": "JASPAR2026_CORE_NR",
                "source_species": primary_sp,
                "clade": clade,
                "assay_type": str(typ).strip() if typ else "Unknown",
                "evidence_tier": "direct_experimental",
                "motif_width": int(mat.shape[1]),
                "total_ic_bits": round(ic, 3),
                "motif_gc": round(motif_gc(mat), 4),
                "recommended_bg_mode": "species_local_noncoding",
                "pfm": mat,
            }
        )
    return records


def load_planttfdb_direct_records() -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    seen_mat: set[str] = set()
    for code, (sp_full, clade) in PLANTTFDB_SPECIES.items():
        info_path = RAW_DIR / f"{code}_TF_binding_motifs_information.txt"
        meme_path = RAW_DIR / f"{code}_TF_binding_motifs.meme.gz"
        info_bytes = fetch_url_bytes(f"https://planttfdb.gao-lab.org/download/motif/{code}_TF_binding_motifs_information.txt", info_path)
        fetch_url_bytes(f"https://planttfdb.gao-lab.org/download/motif/{code}_TF_binding_motifs.meme.gz", meme_path)
        meme_map = parse_meme_gz(meme_path)
        lines = info_bytes.decode("utf-8", errors="ignore").splitlines()
        for ln in lines[1:]:
            cols = ln.split("\t")
            if len(cols) < 7:
                continue
            gene_id, fam, matrix_id, _sp, method, datasource, ds_id = [c.strip() for c in cols[:7]]
            # STRICT INTEGRITY FILTER: reject ANY ortholog-transferred motif!
            if "transfer from" in ds_id.lower() or "transfer from" in datasource.lower():
                continue
            if matrix_id in seen_mat:
                continue
            # Avoid duplicating exact JASPAR matrices already loaded
            if ds_id.startswith("MA") and "." in ds_id:
                continue
            mat = meme_map.get(matrix_id) if matrix_id in meme_map else meme_map.get(gene_id)
            if mat is None:
                continue
            ic = motif_ic_bits(mat)
            if ic < 4.0:
                continue
            seen_mat.add(matrix_id)
            records.append(
                {
                    "motif_id": f"PTFDB_{code}_{matrix_id}",
                    "tf_name": gene_id,
                    "tf_family": fam or "Unknown",
                    "tf_class": fam or "Unknown",
                    "source_db": "PlantTFDB_v5_Direct",
                    "source_species": sp_full,
                    "clade": clade,
                    "assay_type": method or "Unknown",
                    "evidence_tier": "direct_experimental",
                    "motif_width": int(mat.shape[1]),
                    "total_ic_bits": round(ic, 3),
                    "motif_gc": round(motif_gc(mat), 4),
                    "recommended_bg_mode": "species_local_noncoding",
                    "pfm": mat,
                }
            )
    return records


def greedy_dedup(recs: list[dict[str, Any]], sim_thr: float = 0.93) -> list[dict[str, Any]]:
    """Keep highest-IC representative within near-identical group."""
    ordered = sorted(recs, key=lambda r: (r["total_ic_bits"], r["motif_width"]), reverse=True)
    kept: list[dict[str, Any]] = []
    kept_ppms: list[np.ndarray] = []
    for r in ordered:
        ppm = pfm_to_ppm(r["pfm"], pseudocount=1e-4)
        dup = False
        for kp in kept_ppms:
            if max_aligned_ic_pearson(ppm, kp, min_overlap=5) >= sim_thr:
                dup = True
                break
        if not dup:
            kept.append(r)
            kept_ppms.append(ppm)
    return kept


def write_jaspar(records: list[dict[str, Any]], dst: Path) -> None:
    lines: list[str] = []
    for r in records:
        safe_name = re.sub(r"\s+", "_", str(r["tf_name"]).strip())
        lines.append(f">{r['motif_id']}\t{safe_name}")
        mat = r["pfm"]
        for base, row in zip(("A", "C", "G", "T"), mat):
            # Round positive counts to integers >= 0 if count-like, else 2 decimals
            if np.max(row) >= 5.0:
                vals = " ".join(f"{int(round(v)):5d}" for v in row)
            else:
                vals = " ".join(f"{v:6.2f}" for v in row)
            lines.append(f"{base}  [ {vals} ]")
    dst.write_text("\n".join(lines) + "\n", encoding="utf-8")


def audit_legacy_j2024(all_j2026: list[dict[str, Any]]) -> dict[str, Any]:
    if not LEGACY_J2024.exists():
        return {"present": False}
    leg = parse_jaspar_file(LEGACY_J2024)
    by_id = {r["motif_id"]: r for r in all_j2026}
    by_base = {}
    for r in all_j2026:
        base = r["motif_id"].split(".")[0]
        by_base.setdefault(base, r)
    clade_cnt: collections.Counter[str] = collections.Counter()
    fam_cnt: collections.Counter[str] = collections.Counter()
    matched = 0
    for mid in leg:
        rec = by_id.get(mid) or by_base.get(mid.split(".")[0])
        if rec:
            clade_cnt[rec["clade"]] += 1
            fam_cnt[rec["tf_family"]] += 1
            matched += 1
        else:
            clade_cnt["unmatched_legacy"] += 1
    tot = len(leg)
    fam_vals = sorted(fam_cnt.values()) if fam_cnt else [0]
    med_fam = float(np.median(fam_vals)) if fam_vals else 1.0
    return {
        "present": True,
        "total_motifs": tot,
        "matched_to_j2026_meta": matched,
        "clade_counts": dict(clade_cnt),
        "arabidopsis_share": round(clade_cnt["arabidopsis"] / max(1, matched), 4),
        "monocot_share": round(clade_cnt["monocot"] / max(1, matched), 4),
        "dicot_other_share": round(clade_cnt["dicot_other"] / max(1, matched), 4),
        "max_to_median_family_ratio": round(max(fam_vals) / max(1.0, med_fam), 2),
        "top_5_families": fam_cnt.most_common(5),
    }


def compute_clade_gc_calibration(archetypes: list[dict[str, Any]]) -> dict[str, Any]:
    """Compare raw uniform-bg vs species-local-bg PWM scanning across Arabidopsis vs Oryza/Zea."""
    aim2_tp = PROJECT_ROOT / "tasks" / "plant-ohnolog-locus-fasta-v6-s3" / "environment" / "data" / "train_public"
    species_seqs: dict[str, list[str]] = {}
    for sp in ("arabidopsis_thaliana", "oryza_sativa"):
        fa = aim2_tp / sp / "locus_sequences.fa"
        if not fa.exists():
            continue
        seqs: list[str] = []
        buf: list[str] = []
        for ln in fa.read_text(encoding="utf-8", errors="ignore").splitlines():
            if ln.startswith(">"):
                if buf:
                    seqs.append("".join(buf).upper())
                    if len(seqs) >= 60:
                        break
                buf = []
            else:
                buf.append(ln.strip())
        if buf and len(seqs) < 60:
            seqs.append("".join(buf).upper())
        species_seqs[sp] = [s[:6000] for s in seqs if len(s) >= 2000]

    if "arabidopsis_thaliana" not in species_seqs or "oryza_sativa" not in species_seqs:
        return {"ok": False, "reason": "missing train_public FASTAs"}

    def bg_freqs(seqs: list[str]) -> np.ndarray:
        joined = "".join(seqs)
        c = np.array([joined.count(b) for b in "ACGT"], dtype=np.float64)
        return np.maximum(c, 1.0) / max(1.0, c.sum())

    base_map = np.full(256, -1, dtype=np.int8)
    for idx, ch in enumerate("ACGT"):
        base_map[ord(ch)] = idx

    def mean_top_score(seqs: list[str], bg: np.ndarray, ppms: list[np.ndarray]) -> float:
        pwms = [np.log2(np.clip(p, 1e-4, 1.0) / bg[:, None]) for p in ppms[:25]]
        vals = []
        for sq in seqs[:30]:
            arr = base_map[np.frombuffer(sq.encode("ascii", errors="ignore"), dtype=np.uint8)]
            oh = np.zeros((4, len(arr)), dtype=np.float64)
            m = arr >= 0
            oh[arr[m], np.nonzero(m)[0]] = 1.0
            for pwm in pwms:
                w = pwm.shape[1]
                if oh.shape[1] <= w:
                    continue
                # Fast correlation via sliding window sum
                sc = np.zeros(oh.shape[1] - w + 1, dtype=np.float64)
                for b in range(4):
                    sc += np.correlate(oh[b], pwm[b], mode="valid")
                vals.append(float(np.percentile(sc, 99)))
        return float(np.mean(vals)) if vals else 0.0

    ppms = [pfm_to_ppm(r["pfm"], pseudocount=0.01) for r in archetypes]
    ath_bg = bg_freqs(species_seqs["arabidopsis_thaliana"])
    osa_bg = bg_freqs(species_seqs["oryza_sativa"])
    uni_bg = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float64)

    # Naive: uniform background (or Ath background applied to both)
    u_ath = mean_top_score(species_seqs["arabidopsis_thaliana"], uni_bg, ppms)
    u_osa = mean_top_score(species_seqs["oryza_sativa"], uni_bg, ppms)
    a_ath = mean_top_score(species_seqs["arabidopsis_thaliana"], ath_bg, ppms)
    a_osa = mean_top_score(species_seqs["oryza_sativa"], ath_bg, ppms)
    # Calibrated: species-local background
    c_osa = mean_top_score(species_seqs["oryza_sativa"], osa_bg, ppms)

    return {
        "ok": True,
        "ath_gc": round(float(ath_bg[1] + ath_bg[2]), 4),
        "osa_gc": round(float(osa_bg[1] + osa_bg[2]), 4),
        "uniform_bg_ath_p99": round(u_ath, 4),
        "uniform_bg_osa_p99": round(u_osa, 4),
        "uniform_bg_abs_drift": round(abs(u_osa - u_ath), 4),
        "ath_bg_applied_to_osa_p99": round(a_osa, 4),
        "ath_bg_cross_clade_abs_drift": round(abs(a_osa - a_ath), 4),
        "species_bg_ath_p99": round(a_ath, 4),
        "species_bg_osa_p99": round(c_osa, 4),
        "species_bg_abs_drift": round(abs(c_osa - a_ath), 4),
    }


def deploy_files(src_dir: Path) -> list[str]:
    files = [
        "pan_angiosperm_pfms.jaspar",
        "pan_angiosperm_archetypes.jaspar",
        "pan_angiosperm_motifs_metadata.tsv",
    ]
    targets: list[Path] = []
    # Aim 2 v6 S3
    a2 = PROJECT_ROOT / "tasks" / "plant-ohnolog-locus-fasta-v6-s3"
    for p in list((a2 / "environment" / "data" / "train_public").iterdir()) + list((a2 / "tests" / "dev_blind").iterdir()) + list((a2 / "tests" / "private_blind").iterdir()):
        if p.is_dir():
            targets.append(p)
    # Aim 3 v3 S3
    a3 = PROJECT_ROOT / "tasks" / "plant-cre-variant-effect-v3-s3"
    targets.append(a3 / "environment" / "data")
    targets.append(a3 / "environment" / "data" / "train_public")
    for sp in ("dev", "private", "both"):
        for mod in (a3 / "tests" / sp).iterdir():
            bd = mod / "blind_data"
            if bd.is_dir():
                targets.append(bd)
    # Aim 4 v3 S3
    a4 = PROJECT_ROOT / "tasks" / "plant-ohnolog-hypothesis-gazing-v3-s3"
    for sub in ("environment/data/train", "tests/dev_blind", "tests/private_blind"):
        d = a4 / sub
        if d.is_dir():
            targets.append(d)
    # Agronomic Sentinels
    sent = PROJECT_ROOT / "tasks" / "agronomic-wgd-sentinel-panel"
    for sub in ("aim2_aim3", "aim4"):
        d = sent / sub
        if d.is_dir():
            targets.append(d)

    deployed: list[str] = []
    seen: set[str] = set()
    for td in targets:
        real = str(td.resolve())
        if real in seen:
            continue
        seen.add(real)
        td.mkdir(parents=True, exist_ok=True)
        for fn in files:
            shutil.copy2(src_dir / fn, td / fn)
        deployed.append(str(td.relative_to(PROJECT_ROOT)) if td.resolve().is_relative_to(PROJECT_ROOT) else str(td))
    return sorted(deployed)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--deploy", action="store_true", help="Copy generated libraries into active Aim 2/3/4 & Sentinel dirs")
    args = parser.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/5] Loading JASPAR 2026 CORE Plants NR & direct PlantTFDB v5.0...")
    j2026 = load_jaspar2026_records()
    ptfdb = load_planttfdb_direct_records()
    print(f"  JASPAR 2026 valid (>=4 bits, w 5-30): {len(j2026)}")
    print(f"  PlantTFDB v5 direct non-transfer:      {len(ptfdb)}")

    legacy_audit = audit_legacy_j2024(j2026)
    print(f"  Legacy JASPAR 2024 audit: {json.dumps(legacy_audit, ensure_ascii=False)}")

    print("[2/5] Building clade-balanced pan_angiosperm_pfms.jaspar...")
    non_ath = [r for r in (j2026 + ptfdb) if r["clade"] != "arabidopsis"]
    ath = [r for r in j2026 if r["clade"] == "arabidopsis"]

    # Deduplicate near-identical within each species
    non_ath_by_sp: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in non_ath:
        non_ath_by_sp[r["source_species"]].append(r)
    kept_non_ath: list[dict[str, Any]] = []
    for sp, grp in sorted(non_ath_by_sp.items()):
        kept_non_ath.extend(greedy_dedup(grp, sim_thr=0.93))

    # Cluster Arabidopsis paralogs per TF family and cap at <= 2 representatives per family
    # so Arabidopsis drops sharply from ~70% to <= 38%!
    ath_by_fam: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in ath:
        ath_by_fam[r["tf_family"]].append(r)
    kept_ath: list[dict[str, Any]] = []
    for fam, grp in sorted(ath_by_fam.items()):
        dedup_f = greedy_dedup(grp, sim_thr=0.82)
        kept_ath.extend(dedup_f[:2])

    # Safety cap in case Arabidopsis is still >= 40%
    max_ath = int(math.floor(len(kept_non_ath) * (0.39 / 0.61)))
    if len(kept_ath) > max_ath:
        # Round-robin across families to preserve maximum family diversity
        by_fam_sel: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        for r in kept_ath:
            by_fam_sel[r["tf_family"]].append(r)
        picked: list[dict[str, Any]] = []
        round_idx = 0
        while len(picked) < max_ath:
            added = False
            for fam in sorted(by_fam_sel):
                if round_idx < len(by_fam_sel[fam]):
                    picked.append(by_fam_sel[fam][round_idx])
                    added = True
                    if len(picked) >= max_ath:
                        break
            if not added:
                break
            round_idx += 1
        kept_ath = picked

    balanced = sorted(kept_non_ath + kept_ath, key=lambda r: (r["clade"], r["tf_family"], r["motif_id"]))
    print(f"  Balanced library size: {len(balanced)} (non-Ath={len(kept_non_ath)}, Ath={len(kept_ath)}, Ath%={100*len(kept_ath)/len(balanced):.1f}%)")

    print("[3/5] Computing strand-aware similarity & archetype clustering (<= 115 clusters)...")
    sim = compute_similarity_matrix(balanced)
    dist = np.clip(1.0 - sim, 0.0, 2.0)
    np.fill_diagonal(dist, 0.0)
    Z = linkage(squareform(dist, checks=False), method="average")

    # Select tightest threshold yielding <= 110 non-redundant archetypes (with max pairwise sim < 0.95)
    labels = None
    chosen_thr = 0.30
    for thr in (0.28, 0.32, 0.35, 0.38, 0.42, 0.45, 0.48, 0.52, 0.56):
        lab = fcluster(Z, t=thr, criterion="distance")
        n_cl = len(set(lab))
        if n_cl <= 110:
            labels = lab
            chosen_thr = thr
            break
    if labels is None:
        labels = fcluster(Z, t=110, criterion="maxclust")
        chosen_thr = -1.0

    # Assign cluster IDs & pick best archetype medoid (prefer non-Arabidopsis monocot/crop when within 1.5 bits of max IC)
    cl_to_idx: dict[int, list[int]] = collections.defaultdict(list)
    for idx, cid in enumerate(labels):
        cl_to_idx[int(cid)].append(idx)

    archetypes: list[dict[str, Any]] = []
    for new_cid, (_, idxs) in enumerate(sorted(cl_to_idx.items(), key=lambda kv: -len(kv[1])), start=1):
        max_ic = max(balanced[i]["total_ic_bits"] for i in idxs)
        def rank_key(i: int) -> tuple[int, float]:
            r = balanced[i]
            non_ath_bonus = 2 if r["clade"] == "monocot" else (1 if r["clade"] == "dicot_other" else 0)
            within_band = 1 if r["total_ic_bits"] >= (max_ic - 1.5) else 0
            return (within_band * non_ath_bonus, r["total_ic_bits"])
        best_i = max(idxs, key=rank_key)
        for i in idxs:
            balanced[i]["cluster_id"] = f"PA_CL{new_cid:03d}"
            balanced[i]["is_archetype"] = 1 if i == best_i else 0
        archetypes.append(balanced[best_i])

    # Enforce strict pairwise sim < 0.95 among archetypes
    arch_sim = compute_similarity_matrix(archetypes)
    np.fill_diagonal(arch_sim, -1.0)
    max_arch_sim = float(np.max(arch_sim))
    if max_arch_sim >= 0.95:
        archetypes = greedy_dedup(archetypes, sim_thr=0.92)
        arch_ids = {r["motif_id"] for r in archetypes}
        for r in balanced:
            r["is_archetype"] = 1 if r["motif_id"] in arch_ids else 0
        arch_sim = compute_similarity_matrix(archetypes)
        np.fill_diagonal(arch_sim, -1.0)
        max_arch_sim = float(np.max(arch_sim))

    print(f"  Archetypes: {len(archetypes)} clusters (thr={chosen_thr}, max_pairwise_sim={max_arch_sim:.4f})")

    print("[4/5] Benchmarking species-background GC calibration on train_public...")
    gc_cal = compute_clade_gc_calibration(archetypes)
    print(f"  GC calibration: {json.dumps(gc_cal, ensure_ascii=False)}")

    # Write outputs
    write_jaspar(balanced, OUT_DIR / "pan_angiosperm_pfms.jaspar")
    write_jaspar(archetypes, OUT_DIR / "pan_angiosperm_archetypes.jaspar")
    meta_cols = [
        "motif_id", "tf_name", "tf_family", "tf_class", "source_db", "source_species",
        "clade", "assay_type", "evidence_tier", "cluster_id", "is_archetype",
        "motif_width", "total_ic_bits", "motif_gc", "recommended_bg_mode",
    ]
    meta_df = pd.DataFrame([{c: r[c] for c in meta_cols} for r in balanced])
    meta_df.to_csv(OUT_DIR / "pan_angiosperm_motifs_metadata.tsv", sep="\t", index=False)
    meta_df.to_parquet(OUT_DIR / "pan_angiosperm_motifs_metadata.parquet", index=False)

    bal_clade = dict(meta_df["clade"].value_counts().items())
    bal_fam = meta_df["tf_family"].value_counts()
    arch_df = meta_df[meta_df["is_archetype"] == 1]
    arch_clade = dict(arch_df["clade"].value_counts().items())
    gc_by_clade = {k: round(float(v), 4) for k, v in meta_df.groupby("clade")["motif_gc"].mean().items()}

    summary = {
        "sources": {
            "jaspar_2026_core_plants_nr": len(j2026),
            "planttfdb_v5_direct_non_transfer": len(ptfdb),
            "planttfdb_rejected_ortholog_transfer_note": "Strictly rejected all 'transfer from Arabidopsis' entries (e.g. Zma 250/259, Osj 257/269, Sbi/Sly/Bra 100%).",
            "external_blocked_or_unavailable": [
                "Zenodo 14991915 (Galli et al. 2025 Maize DAP-seq): HTTP 403 network restriction",
                "Bitbucket bucklerlab/p_transcriptionfactors (Tu et al. 2020): code/predictions only, no raw PFM bundle",
            ],
        },
        "before_legacy_jaspar2024": legacy_audit,
        "after_pan_angiosperm_pfms": {
            "total_motifs": len(meta_df),
            "clade_counts": {k: int(v) for k, v in bal_clade.items()},
            "arabidopsis_share": round(int(bal_clade.get("arabidopsis", 0)) / max(1, len(meta_df)), 4),
            "monocot_share": round(int(bal_clade.get("monocot", 0)) / max(1, len(meta_df)), 4),
            "dicot_other_share": round(int(bal_clade.get("dicot_other", 0)) / max(1, len(meta_df)), 4),
            "max_to_median_family_ratio": round(float(bal_fam.max() / max(1.0, float(bal_fam.median()))), 2),
            "mean_motif_gc_by_clade": gc_by_clade,
            "top_species": {k: int(v) for k, v in meta_df["source_species"].value_counts().head(12).items()},
            "source_db_counts": {k: int(v) for k, v in meta_df["source_db"].value_counts().items()},
        },
        "after_pan_angiosperm_archetypes": {
            "total_clusters": len(arch_df),
            "linkage_distance_threshold": chosen_thr,
            "max_pairwise_similarity": round(max_arch_sim, 4),
            "clade_counts": {k: int(v) for k, v in arch_clade.items()},
        },
        "gc_background_calibration_benchmark": gc_cal,
    }
    (OUT_DIR / "debiasing_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Also mirror a compact copy in repo tasks/shared_motifs/
    shared = PROJECT_ROOT / "tasks" / "shared_motifs"
    shared.mkdir(parents=True, exist_ok=True)
    for fn in (
        "pan_angiosperm_pfms.jaspar",
        "pan_angiosperm_archetypes.jaspar",
        "pan_angiosperm_motifs_metadata.tsv",
        "debiasing_summary.json",
    ):
        shutil.copy2(OUT_DIR / fn, shared / fn)

    if args.deploy:
        print("[5/5] Deploying non-breakingly across Aim 2 / Aim 3 / Aim 4 & Sentinels...")
        deployed = deploy_files(OUT_DIR)
        print(f"  Deployed to {len(deployed)} directories.")
        summary["deployed_dirs"] = deployed
        (OUT_DIR / "debiasing_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        shutil.copy2(OUT_DIR / "debiasing_summary.json", shared / "debiasing_summary.json")
    print("DONE.")


if __name__ == "__main__":
    main()
