#!/usr/bin/env python3
"""S4-3 Aim 3 Research Plan Full Alignment Generator (Track 3A + Track 3B).

Strictly additive — ZERO breaking modifications to any legacy S3 file:
  - Track 3A (`tasks/plant-cre-variant-effect-v3-s3/`):
      * `{train_public, tests/{dev,private,both}/{maize,mpra,eqtl_combined}/blind_data}/variants_8kb.parquet`
        (exact 8,001 bp windows with central [3000:5001] == ref_seq_2kb / alt_seq_2kb)
      * `tests/{dev,private,both}/{maize,mpra,eqtl_combined}/hidden_truth/s4_vep_enrichment.parquet`
        & `environment/data/train_public/train_s4_vep_enrichment.parquet`
        (effect_polarity_sign, build-matched Tier 1 GWAS ±5 kb, SNP density ±500 bp, 3D single-target safety)
  - Track 3B (`tasks/plant-ohnolog-hypothesis-gazing-v3-s3/`):
      * `{dev,private}_blind/crispr_candidates_s4.parquet` (2kb + 8kb windows; 19 Hendelman 2021 Sl_WOX9 alleles added strictly to private!)
      * `hidden_truth/{dev,private}_crispr_truth_s4.parquet` (with signed_polarity in {-1, 0, +1})
      * `hidden_truth/{dev,private}_gazing_s4_tier1.parquet` (Tier 1 GWAS + SNP purifying depletion per gazing CRE)
  - Additive `s4_aim3_alignment` keys in both tasks' `provenance_manifest.json`.

Zero `.fillna(0)` fabrication: build-mismatched (Maize CNCB v4 on NAM-5.0) or missing assays are encoded honestly
(`has_* = 0`, numeric `NaN`, categorical `"UNKNOWN"` or `-1`).
"""

from __future__ import annotations

import argparse
import bisect
import concurrent.futures
import gzip
import json
import os
import math
import re
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import openpyxl
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from verifier.grader_aim4_s3 import shared_flank_blocks  # noqa: E402

SSD_DATA = Path(os.environ.get("PLANT_OHNOLOG_DATA_DIR", "/data/plant-ohnolog-data"))
TASK_3A = PROJECT_ROOT / "tasks" / "plant-cre-variant-effect-v3-s3"
TASK_3B = PROJECT_ROOT / "tasks" / "plant-ohnolog-hypothesis-gazing-v3-s3"
WOX9_DIR = SSD_DATA / "crispr_tier2_raw" / "hendelman2021_slwox9"

REF_FASTAS = {
    "arabidopsis_thaliana": SSD_DATA / "arabidopsis_thaliana/reference/Arabidopsis_thaliana.TAIR10.dna.toplevel.fa.gz",
    "oryza_sativa": SSD_DATA / "oryza_sativa/reference/Oryza_sativa.IRGSP-1.0.dna.toplevel.fa.gz",
    "zea_mays": SSD_DATA / "zea_mays/reference/Zea_mays.Zm-B73-REFERENCE-NAM-5.0.dna.toplevel.fa.gz",
    "glycine_max": SSD_DATA / "glycine_max/reference/Glycine_max.Glycine_max_v2.1.dna.toplevel.fa.gz",
    "sorghum_bicolor": SSD_DATA / "sorghum_bicolor/reference/Sorghum_bicolor.Sorghum_bicolor_NCBIv3.dna.toplevel.fa.gz",
    "solanum_lycopersicum": SSD_DATA / "solanum_lycopersicum/reference/Solanum_lycopersicum.SL3.0.dna.toplevel.fa.gz",
}

VCF_PATHS = {
    "arabidopsis_thaliana": SSD_DATA / "arabidopsis_thaliana/variation/arabidopsis_thaliana.vcf.gz",
    "oryza_sativa": SSD_DATA / "oryza_sativa/variation/oryza_sativa.vcf.gz",
    "zea_mays": SSD_DATA / "zea_mays/variation/zea_mays.vcf.gz",
    "sorghum_bicolor": SSD_DATA / "sorghum_bicolor/variation/sorghum_bicolor.vcf.gz",
}

ATH_LOOPS = SSD_DATA / "arabidopsis_thaliana/chromatin_3d/GSM7429885_Col0_3D_loops.FDRfiltered.txt.gz"
RICE_LOOPS = SSD_DATA / "oryza_sativa/chromatin_3d/GSE143721_H3K27ac_ChIA_8h.bedpe.gz"

_COMP = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def _revcomp(s: str) -> str:
    return s.translate(_COMP)[::-1]


def _norm_chr(c: str) -> str:
    s = str(c).strip()
    m = re.match(r"^(?:SL[34]\.0ch|Chr|chr|Gm|Sb)?0*(\d+)$", s, re.I)
    if m:
        return f"Chr{int(m.group(1))}"
    return s


def _load_fasta_chroms(path: Path, keep_chrs: set[str] | None = None) -> dict[str, str]:
    out: dict[str, str] = {}
    cur_c: str | None = None
    buf: list[str] = []
    with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as fh:
        for ln in fh:
            if ln.startswith(">"):
                if cur_c is not None and (keep_chrs is None or cur_c in keep_chrs):
                    out[cur_c] = "".join(buf).upper()
                tok = ln[1:].split()[0]
                cur_c = _norm_chr(tok)
                buf = []
            elif cur_c is not None and (keep_chrs is None or cur_c in keep_chrs):
                buf.append(ln.strip())
    if cur_c is not None and (keep_chrs is None or cur_c in keep_chrs):
        out[cur_c] = "".join(buf).upper()
    return out


def _extract_8kb_from_2kb_or_fa(
    chrom: str,
    pos_bp: int,
    ref_2kb: str,
    alt_2kb: str,
    fa_chroms: dict[str, str] | None,
) -> tuple[str, str, bool]:
    """Build exact 8,001 bp window guaranteeing ref_8kb[3000:5001] == ref_2kb and alt_8kb[3000:5001] == alt_2kb."""
    pad_n = "N" * 3000
    r_pad = pad_n + ref_2kb + pad_n
    a_pad = pad_n + alt_2kb + pad_n
    if fa_chroms is None or chrom not in fa_chroms:
        return r_pad, a_pad, False
    seq = fa_chroms[chrom]
    clen = len(seq)
    # Try 1-based VCF pos (pos_bp - 1) and 0-based (pos_bp)
    for center0 in (pos_bp - 1, pos_bp):
        if center0 < 0 or center0 >= clen:
            continue
        l0, r0 = center0 - 1000, center0 + 1001
        cand = seq[max(0, l0) : min(clen, r0)]
        if l0 < 0:
            cand = ("N" * (-l0)) + cand
        if r0 > clen:
            cand = cand + ("N" * (r0 - clen))
        if len(cand) == 2001 and cand[:1000] == ref_2kb[:1000] and cand[1001:] == ref_2kb[1001:]:
            # Exact match! Extract ±4,000 bp (4000 left + allele + 4000 right)
            fl_s, fl_e = center0 - 4000, center0 - 1000
            fr_s, fr_e = center0 + 1001, center0 + 4001
            left = (seq[max(0, fl_s) : max(0, fl_e)])
            if fl_s < 0:
                left = ("N" * (-fl_s)) + left
            if len(left) < 3000:
                left = ("N" * (3000 - len(left))) + left
            right = seq[min(clen, fr_s) : min(clen, fr_e)]
            if len(right) < 3000:
                right = right + ("N" * (3000 - len(right)))
            r8 = left + ref_2kb + right
            a8 = left + alt_2kb + right
            if len(r8) == 8001 and len(a8) == 8001:
                return r8, a8, True
    return r_pad, a_pad, False


def _load_gwas_index(species: str) -> dict[str, tuple[list[int], list[float], list[str]]] | None:
    """Return chrom -> (sorted positions, neg_log10_p, trait) strictly build-matched."""
    raw: dict[str, list[tuple[int, float, str]]] = defaultdict(list)
    if species == "oryza_sativa":
        p = SSD_DATA / "oryza_sativa/gwas/gwas_association_result_for_rice.txt.gz"
        with gzip.open(p, "rt", encoding="utf-8", errors="ignore") as fh:
            next(fh)
            for ln in fh:
                ps = ln.split("\t")
                if len(ps) < 22:
                    continue
                rv = ps[3].strip().lower()
                if rv not in ("irgsp-1.0", "irgsp 1.0", "irgsp1.0", "nipponbare (irgsp 1.0)", "1"):
                    continue
                ch = _norm_chr(ps[1])
                try:
                    pos = int(float(ps[2]))
                    pv = float(ps[20])
                    nlp = -math.log10(max(pv, 1e-300)) if pv > 0 else 30.0
                except ValueError:
                    continue
                raw[ch].append((pos, nlp, ps[12].strip()))
    elif species == "arabidopsis_thaliana":
        p = SSD_DATA / "arabidopsis_thaliana/gwas/aragwas_significant.jsonl"
        with p.open("r", encoding="utf-8") as fh:
            for ln in fh:
                if not ln.strip():
                    continue
                obj = json.loads(ln)
                snp = obj.get("snp") or {}
                ch = _norm_chr(str(snp.get("chr", "")))
                try:
                    pos = int(snp.get("position"))
                    nlp = float(obj.get("score", 0.0))
                except (TypeError, ValueError):
                    continue
                trait = str((obj.get("study") or {}).get("name", "trait"))
                raw[ch].append((pos, nlp, trait))
    elif species == "glycine_max":
        p = SSD_DATA / "glycine_max/gwas/gwas_association_result_for_soyean.txt.gz"
        with gzip.open(p, "rt", encoding="utf-8", errors="ignore") as fh:
            next(fh)
            for ln in fh:
                ps = ln.split("\t")
                if len(ps) < 22 or "wm82.a2.v1" not in ps[3].strip().lower():
                    continue
                ch = _norm_chr(ps[1])
                try:
                    pos = int(float(ps[2]))
                except ValueError:
                    continue
                try:
                    pv = float(ps[20])
                    nlp = -math.log10(max(pv, 1e-300)) if pv > 0 else 10.0
                except ValueError:
                    nlp = 6.0
                raw[ch].append((pos, nlp, ps[12].strip()))
    elif species == "sorghum_bicolor":
        p1 = SSD_DATA / "sorghum_bicolor/gwas/gwas_association_result_for_sorghum.txt.gz"
        with gzip.open(p1, "rt", encoding="utf-8", errors="ignore") as fh:
            next(fh)
            for ln in fh:
                ps = ln.split("\t")
                if len(ps) < 22:
                    continue
                if "1.4" in ps[3]:
                    continue  # exclude v1.4 coords
                ch = _norm_chr(ps[1])
                try:
                    pos = int(float(ps[2]))
                    pv = float(ps[20])
                    nlp = -math.log10(max(pv, 1e-300)) if pv > 0 else 10.0
                except ValueError:
                    continue
                raw[ch].append((pos, nlp, ps[12].strip()))
        p2 = SSD_DATA / "sorghum_bicolor/gwas/Mural2021_All_Significant_MashR_Peaks.csv"
        df2 = pd.read_csv(p2)
        for r in df2.itertuples(index=False):
            ch = _norm_chr(str(r.Chr))
            try:
                pos = int(r.Pos)
                bf = float(r.log10BayesFactor0_001) if hasattr(r, "log10BayesFactor0_001") else 5.0
            except Exception:
                continue
            raw[ch].append((pos, max(5.0, float(bf)), str(r.Phenotype)))
    else:
        return None  # Honest: Maize CNCB is v4 only (not NAM-5.0); Tomato & Populus lack bulk GWAS

    out: dict[str, tuple[list[int], list[float], list[str]]] = {}
    for ch, items in raw.items():
        items.sort(key=lambda t: t[0])
        out[ch] = ([t[0] for t in items], [t[1] for t in items], [t[2] for t in items])
    return out


def _query_gwas_window(
    idx: dict[str, tuple[list[int], list[float], list[str]]] | None,
    ch: str,
    s: int,
    e: int,
    pad: int = 5000,
) -> tuple[int, int, float]:
    if idx is None or ch not in idx:
        return 0, 0, float("nan")
    pos_l, nlp_l, tr_l = idx[ch]
    lo = bisect.bisect_left(pos_l, s - pad)
    hi = bisect.bisect_right(pos_l, e + pad)
    if hi <= lo:
        return 0, 0, float("nan")
    traits = set(tr_l[lo:hi])
    mx_nlp = max(nlp_l[lo:hi])
    return 1, len(traits), round(float(mx_nlp), 3)


def _load_loop_anchor_degrees(species: str) -> dict[str, tuple[list[tuple[int, int, int]], list[int]]] | None:
    counts: dict[tuple[str, int, int], int] = defaultdict(int)
    if species == "arabidopsis_thaliana":
        with gzip.open(ATH_LOOPS, "rt", encoding="utf-8", errors="ignore") as fh:
            hdr = next(fh, "").split("\t")
            for ln in fh:
                ps = ln.rstrip("\n").split("\t")
                if len(ps) < 6:
                    continue
                try:
                    c1, s1, e1 = _norm_chr(ps[0]), int(ps[1]), int(ps[2])
                    c2, s2, e2 = _norm_chr(ps[3]), int(ps[4]), int(ps[5])
                except ValueError:
                    continue
                counts[(c1, s1, e1)] += 1
                counts[(c2, s2, e2)] += 1
    elif species == "oryza_sativa":
        with gzip.open(RICE_LOOPS, "rt", encoding="utf-8", errors="ignore") as fh:
            for ln in fh:
                if not ln or ln[0] == "#":
                    continue
                ps = ln.rstrip("\n").split("\t")
                if len(ps) < 6:
                    continue
                try:
                    c1, s1, e1 = _norm_chr(ps[0]), int(ps[1]), int(ps[2])
                    c2, s2, e2 = _norm_chr(ps[3]), int(ps[4]), int(ps[5])
                except ValueError:
                    continue
                counts[(c1, s1, e1)] += 1
                counts[(c2, s2, e2)] += 1
    else:
        return None
    by_ch: dict[str, list[tuple[int, int, int]]] = defaultdict(list)
    for (ch, s, e), deg in counts.items():
        by_ch[ch].append((s, e, deg))
    out: dict[str, tuple[list[tuple[int, int, int]], list[int]]] = {}
    for ch, items in by_ch.items():
        si = sorted(items)
        out[ch] = (si, [t[0] for t in si])
    return out


def _single_target_safe_at(
    lp_idx: dict[str, tuple[list[tuple[int, int, int]], list[int]]] | None,
    ch: str,
    pos: int,
    pad: int = 2000,
) -> int:
    if lp_idx is None:
        return -1
    pair = lp_idx.get(ch)
    if pair is None:
        return 1  # Not in a multi-interaction 3D hub
    ivs, sts = pair
    i = max(0, bisect.bisect_left(sts, pos - 25000))
    max_deg = 0
    for s, e, deg in ivs[i:]:
        if s > pos + pad:
            break
        if e >= pos - pad and deg > max_deg:
            max_deg = deg
    return 0 if max_deg >= 2 else 1


def _scan_vcf_for_intervals(
    species: str,
    queries_by_chr: dict[str, list[tuple[int, int]]],
) -> dict[str, list[int]]:
    """Single-pass scan of Ensembl R63 VCF restricted strictly to needed intervals."""
    vcf_p = VCF_PATHS.get(species)
    if vcf_p is None or not vcf_p.exists() or not queries_by_chr:
        return {}
    merged: dict[str, tuple[list[tuple[int, int]], list[int]]] = {}
    for ch, ivs in queries_by_chr.items():
        si = sorted(ivs)
        m: list[list[int]] = []
        for s, e in si:
            if not m or s > m[-1][1]:
                m.append([s, e])
            elif e > m[-1][1]:
                m[-1][1] = e
        tuples = [(a, b) for a, b in m]
        merged[ch] = (tuples, [a for a, _ in tuples])

    hits: dict[str, list[int]] = defaultdict(list)
    proc = subprocess.Popen(
        ["gzip", "-dc", str(vcf_p)],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        encoding="utf-8",
        errors="ignore",
        bufsize=1024 * 1024,
    )
    assert proc.stdout is not None
    try:
        for ln in proc.stdout:
            if not ln or ln[0] == "#":
                continue
            ps = ln.split("\t", 3)
            if len(ps) < 2:
                continue
            ch = _norm_chr(ps[0])
            pair = merged.get(ch)
            if pair is None:
                continue
            try:
                pos = int(ps[1])
            except ValueError:
                continue
            tuples, sts = pair
            i = bisect.bisect_right(sts, pos) - 1
            if i >= 0 and tuples[i][0] <= pos <= tuples[i][1]:
                hits[ch].append(pos)
    finally:
        proc.stdout.close()
        proc.wait()
    for ch in hits:
        hits[ch].sort()
    return dict(hits)


def _count_in_range(sorted_pos: list[int], s: int, e: int) -> int:
    if not sorted_pos:
        return 0
    return bisect.bisect_left(sorted_pos, e) - bisect.bisect_left(sorted_pos, s)


def _build_slwox9_curated_alleles() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Construct 19 FASTA-verified real Hendelman 2021 Cell Sl_WOX9 (Solyc02g077390) CRISPR alleles.

    Coordinates verified directly from mmc5.xlsx S5C gRNAs (20/20 exact matches on SL3.0 Chr2)
    + Fig 3G exact NAC/WRKY TFBS sequences + Fig S2D deletion lengths + mmc2/mmc3 raw phenotypes.
    """
    # Load Tomato SL3.0 Chr2 around SlWOX9 (Solyc02g077390, '-' strand, TSS = 42,905,770)
    fa_p = REF_FASTAS["solanum_lycopersicum"]
    chr2 = _load_fasta_chroms(fa_p, keep_chrs={"Chr2"})["Chr2"]
    tss = 42_905_770  # 0-based start of gene in SL3.0 (- strand)

    # Verify gRNAs from S5C
    wb5 = openpyxl.load_workbook(WOX9_DIR / "mmc5.xlsx", read_only=True, data_only=True)
    grna_pos: dict[str, int] = {}
    win0, win1 = tss - 10_000, tss + 10_000
    wseq = chr2[win0:win1]
    for i, r in enumerate(wb5["S5C"].iter_rows(values_only=True), 1):
        if i >= 4 and r[0] and "slwox9" in str(r[0]).lower():
            name, seq = str(r[0]).strip(), str(r[1]).strip().upper()
            p = wseq.find(seq)
            if p == -1:
                p = wseq.find(_revcomp(seq))
            assert p != -1, f"gRNA {name} not found near SlWOX9"
            grna_pos[name] = win0 + p
    wb5.close()
    assert len(grna_pos) == 20, f"Expected 20 exact SlWOX9 gRNAs, got {len(grna_pos)}"

    # Load exact phenotype means from mmc2.xlsx (S2A/S2B) & mmc3.xlsx (S3A/S3B)
    wb2 = openpyxl.load_workbook(WOX9_DIR / "mmc2.xlsx", read_only=True, data_only=True)
    s2a: dict[str, list[float]] = defaultdict(list)
    for i, r in enumerate(wb2["S2A"].iter_rows(values_only=True), 1):
        if i >= 5 and r[1] and r[2] is not None:
            try:
                s2a[str(r[1]).strip()].append(float(r[2]))
            except ValueError:
                pass
    s2b: dict[str, list[float]] = defaultdict(list)
    for i, r in enumerate(wb2["S2B"].iter_rows(values_only=True), 1):
        if i >= 4 and r[1]:
            vals = [float(x) for x in r[2:8] if x is not None and str(x).replace(".", "", 1).isdigit()]
            if vals:
                s2b[str(r[1]).strip()].append(1.0 if sum(vals) > 0 else 0.0)
    wb2.close()

    wb3 = openpyxl.load_workbook(WOX9_DIR / "mmc3.xlsx", read_only=True, data_only=True)
    s3a: dict[str, list[float]] = defaultdict(list)
    for i, r in enumerate(wb3["S3A"].iter_rows(values_only=True), 1):
        if i >= 5 and r[1] and r[2] is not None:
            try:
                s3a[str(r[1]).strip()].append(float(r[2]))
            except ValueError:
                pass
    s3b: dict[str, list[float]] = defaultdict(list)
    for i, r in enumerate(wb3["S3B"].iter_rows(values_only=True), 1):
        if i >= 4 and r[1]:
            vals = [float(x) for x in r[2:7] if x is not None and str(x).replace(".", "", 1).isdigit()]
            if vals:
                s3b[str(r[1]).strip()].append(1.0 if sum(vals) > 0 else 0.0)
    wb3.close()

    # Exact NAC/WRKY TFBS anchor from Hendelman 2021 Fig 3G: CCCTCGAGTCAATCCAATACTTCCTT
    tfbs_wt = "CCCTCGAGTCAATCCAATACTTCCTT"
    tfbs_off = wseq.find(tfbs_wt)
    if tfbs_off == -1:
        tfbs_off = wseq.find(_revcomp(tfbs_wt))
        tfbs_is_rc = True
    else:
        tfbs_is_rc = False
    assert tfbs_off != -1, "Exact Fig 3G NAC/WRKY TFBS motif not found in SL3.0 SlWOX9 promoter!"
    tfbs_pos = win0 + tfbs_off  # exact genomic coordinate on Chr2
    print(f"[slwox9] Verified 20/20 gRNAs & exact Fig 3G NAC/WRKY TFBS at Chr2:{tfbs_pos} (rc={tfbs_is_rc})", flush=True)

    # Helpers to construct exact 2000 bp and 8000 bp ref/alt windows around an edit [es, ee) with replacement ins
    def _make_windows(es: int, ee: int, ins_seq: str) -> tuple[str, str, str, str, int]:
        mid = (es + ee) // 2
        # Ref window centered at mid (exact 2000 and 8000 bp)
        r2 = chr2[mid - 1000 : mid + 1000]
        r8 = chr2[mid - 4000 : mid + 4000]
        # Build mutated chromosome slice anchored strictly outside [es, ee) so any deletion size has >=4500 bp flanks
        left_big = chr2[es - 4500 : es]
        right_big = chr2[ee : ee + 4500]
        assert len(left_big) == 4500 and len(right_big) == 4500
        mut = left_big + ins_seq + right_big
        # Center alt window at edit midpoint inside mut
        m_mid = len(left_big) + len(ins_seq) // 2
        a2 = mut[m_mid - 1000 : m_mid + 1000]
        a8 = mut[m_mid - 4000 : m_mid + 4000]
        assert len(r2) == 2000 and len(a2) == 2000 and len(r8) == 8000 and len(a8) == 8000
        assert r2 != a2 and r8 != a8
        dist_tss = int(mid - tss)  # SlWOX9 is '-' strand, so upstream promoter is > 0 relative to TSS
        return r2, a2, r8, a8, dist_tss

    # Edit specs: (allele_name, edit_type, es, ee, ins_fwd, region_type, is_func, zone, is_key, signed_eff, trait)
    g = grna_pos
    def _tfbs_ins(s_mut: str) -> str:
        return _revcomp(s_mut) if tfbs_is_rc else s_mut

    wt_br2 = float(np.mean(s2a["WT"]))
    wt_br3 = float(np.mean(s3a["WT"]))

    # Define 19 curated real Hendelman 2021 alleles anchored at exact verified gRNA/TFBS coords
    specs = [
        # --- LOCKED (pro-Reg1 / Reg1-TFBS, embryonic/vegetative pleiotropy) ---
        ("slwox9pro-Reg1-TFBS-1", "deletion", tfbs_pos, tfbs_pos + len(tfbs_wt), _tfbs_ins("CCCTCGGTCAATCCAATACTTCCTT"), "promoter", 1, "LOCKED", 1, -0.24, "SAM_termination"),
        ("slwox9pro-Reg1-TFBS-2", "deletion", tfbs_pos, tfbs_pos + len(tfbs_wt), _tfbs_ins("CCCTCGTCAATCCAATACTTCCTT"), "promoter", 1, "LOCKED", 1, -round(float(np.mean(s3b["slwox9-pro-Reg1-TFBS-2/4"])), 3), "SAM_termination"),
        ("slwox9pro-Reg1-TFBS-3", "deletion", tfbs_pos, tfbs_pos + len(tfbs_wt), _tfbs_ins("CCCTCGCAATACTTCCTT"), "promoter", 1, "LOCKED", 1, -round(float(np.mean(s3b["slwox9-pro-Reg1-TFBS-1/3"])), 3), "SAM_termination"),
        ("slwox9pro-Reg1-TFBS-4", "insertion", tfbs_pos, tfbs_pos + len(tfbs_wt), _tfbs_ins("CCCTCGAAGTCAATCCAATACTTCCTT"), "promoter", 1, "LOCKED", 1, -round(float(np.mean(s3b["slwox9-pro-Reg1-TFBS-4"])), 3), "SAM_termination"),
        ("slwox9pro-Reg1-1", "deletion", g["CR-slwox9pro-reg1-gRNA1"] - 100, g["CR-slwox9pro-reg1-gRNA1"] + 490, "", "promoter", 1, "LOCKED", 1, -1.00, "embryonic_lethality"),
        ("slwox9pro-Reg1-2", "deletion", g["CR-slwox9pro-reg1-gRNA2"], g["CR-slwox9pro-reg1-gRNA2"] + 163, "", "promoter", 0, "LOCKED", 0, 0.00, "WT_like_normal"),
        ("slwox9pro-el-2", "deletion", g["CR-slwox9pro-gRNA2"] - 40, g["CR-slwox9pro-gRNA2"] + 2870, "", "promoter", 1, "LOCKED", 1, -1.00, "embryonic_lethality"),
        # --- PARTIAL (broad promoter deletions affecting branching + vegetative vigor) ---
        ("slwox9pro-1", "deletion", g["CR-slwox9pro-gRNA4"], g["CR-slwox9pro-gRNA4"] + 2112, "", "promoter", 1, "PARTIAL", 1, round(float(np.mean(s2a["slwox9pro-1"])) - wt_br2, 3), "inflorescence_branching"),
        ("slwox9pro-2", "deletion", g["CR-slwox9pro-gRNA4"] + 200, g["CR-slwox9pro-gRNA4"] + 1617, "", "promoter", 1, "PARTIAL", 1, round(float(np.mean(s2a["slwox9pro-2"])) - wt_br2, 3), "inflorescence_branching"),
        ("slwox9pro-16", "deletion", g["CR-slwox9pro-gRNA3"] + 50, g["CR-slwox9pro-gRNA3"] + 1219, "", "promoter", 1, "PARTIAL", 0, -round(float(np.mean(s2b["slwox9pro-16"])), 3), "SAM_termination"),
        # --- RELAXED (pro-Reg2 / peak-2 tunable agronomic branching vs peak-3 neutral controls) ---
        ("slwox9pro-Reg2-1", "deletion", g["CR-slwox9pro-gRNA6"], g["CR-slwox9pro-gRNA6"] + 515, "", "promoter", 1, "RELAXED", 1, round(float(np.mean(s3a["slwox9pro-Reg2-1"])) - wt_br3, 3), "inflorescence_branching"),
        ("slwox9pro-Reg2-3", "deletion", g["CR-slwox9pro-gRNA6"] - 100, g["CR-slwox9pro-gRNA6"] + 889, "", "promoter", 1, "RELAXED", 1, round(float(np.mean(s3a["slwox9pro-Reg2-3"])) - wt_br3, 3), "inflorescence_branching"),
        ("slwox9pro-Reg2-4", "deletion", g["CR-slwox9pro-gRNA6"] - 50, g["CR-slwox9pro-gRNA6"] + 815, "", "promoter", 1, "RELAXED", 1, round(float(np.mean(s3a["slwox9pro-Reg2-4"])) - wt_br3, 3), "inflorescence_branching"),
        ("slwox9pro-10", "deletion", g["CR-slwox9pro-gRNA6"] + 30, g["CR-slwox9pro-gRNA6"] + 439, "", "promoter", 1, "RELAXED", 1, round(float(np.mean(s2a["slwox9pro-10"])) - wt_br2, 3), "inflorescence_branching"),
        ("slwox9pro-15", "deletion", g["CR-slwox9pro-gRNA5"] + 150, g["CR-slwox9pro-gRNA5"] + 864, "", "promoter", 1, "RELAXED", 1, round(float(np.mean(s2a["slwox9pro-15"])) - wt_br2, 3), "inflorescence_branching"),
        ("slwox9pro-Reg2-5", "deletion", g["CR-slwox9pro-gRNA8"] - 260, g["CR-slwox9pro-gRNA8"] - 2, "", "promoter", 0, "RELAXED", 0, 0.00, "inflorescence_branching_neutral"),
        ("slwox9pro-Reg2-6", "deletion", g["CR-slwox9pro-gRNA8"] - 330, g["CR-slwox9pro-gRNA8"] - 5, "", "promoter", 0, "RELAXED", 0, 0.00, "inflorescence_branching_neutral"),
        ("slwox9pro-Reg2-7", "deletion", g["CR-slwox9pro-gRNA7"], g["CR-slwox9pro-gRNA7"] + 9, "", "promoter", 0, "RELAXED", 0, 0.00, "inflorescence_branching_neutral"),
        ("slwox9pro-18", "deletion", g["CR-slwox9pro-gRNA7"] + 10, g["CR-slwox9pro-gRNA7"] + 88, "", "promoter", 0, "RELAXED", 0, 0.00, "inflorescence_branching_neutral"),
    ]

    cands: list[dict[str, Any]] = []
    truths: list[dict[str, Any]] = []
    allowed = set("ACGTN")
    for idx, (aname, etype, es, ee, ins, reg, is_f, zone, is_key, seff, trait) in enumerate(specs, 1):
        r2, a2, r8, a8, dist_tss = _make_windows(es, ee, ins)
        assert not (set(r2) - allowed) and not (set(a2) - allowed)
        assert not (set(r8) - allowed) and not (set(a8) - allowed)
        # Verify Gate B shared flank block compatibility!
        blks = shared_flank_blocks(r2, a2)
        if etype != "deletion" or (ee - es) < 1800:
            assert len(blks) >= 1, f"{aname}: missing shared flank block for Gate B"
        cid = f"CR_SLWOX9_{idx:03d}"
        elen = abs(len(ins) - (ee - es))
        if elen == 0:
            elen = max(1, ee - es)
        pol = 0 if is_f == 0 else (1 if seff > 0 else -1)
        cands.append(
            {
                "candidate_id": cid,
                "edit_type": etype,
                "edit_len_bp": int(elen),
                "region_type": reg,
                "dist_to_tss_bp": int(dist_tss),
                "ref_seq_2kb": r2,
                "alt_seq_2kb": a2,
                "ref_seq_8kb": r8,
                "alt_seq_8kb": a8,
            }
        )
        truths.append(
            {
                "candidate_id": cid,
                "orig_variant_id": f"HENDELMAN2021_{aname}",
                "species_hidden": "solanum_lycopersicum",
                "gene_id_hidden": "Solyc02g077390",
                "locus_hidden": "Sl_WOX9",
                "allele_name_hidden": aname,
                "trait_hidden": trait,
                "source_doi_hidden": "10.1016/j.cell.2021.02.001",
                "is_functional": int(is_f),
                "dosage_zone": zone,
                "is_key_functional_element": int(is_key),
                "abs_effect": round(abs(float(seff)), 4),
                "signed_effect": round(float(seff), 4),
                "signed_polarity": int(pol),
            }
        )
    return cands, truths


def _recover_gazing_coords_by_species(
    species: str,
    gaze_splits: list[tuple[str, pd.DataFrame, dict[str, str]]],
    fa_chroms: dict[str, str],
) -> dict[tuple[str, str], tuple[str, int, int]]:
    """Recover exact (chrom, win_start, win_end) for gazing loci via unique 32-bp anchor matching.

    Uses ripgrep SIMD Aho-Corasick (`rg -aob -F`) when available for ~100x faster multi-GB genome
    lookup, with exact pure-Python `str.find` fallback.
    """
    found: dict[tuple[str, str], tuple[str, int, int]] = {}
    items: list[tuple[str, str, int, str, str]] = []
    for sp_name, gt, seqs in gaze_splits:
        lids = sorted(gt.loc[gt["species_hidden"] == species, "locus_id"].astype(str).unique())
        for lid in lids:
            if lid in seqs and len(seqs[lid]) == 30_000:
                seq = seqs[lid]
                for off in (14984, 12000, 18000, 8000, 22000):
                    cand = seq[off : off + 32]
                    if "N" not in cand and len(cand) == 32:
                        items.append((sp_name, lid, off, cand, _revcomp(cand)))
                        break

    if not items:
        return found

    rg_bin = shutil.which("rg")
    if rg_bin:
        seed_to_item: dict[str, tuple[str, str, int, bool]] = {}
        for sp_name, lid, seed_off, seed, rc_seed in items:
            seed_to_item[seed] = (sp_name, lid, seed_off, False)
            seed_to_item[rc_seed] = (sp_name, lid, seed_off, True)
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            pat_p = tp / "patterns.txt"
            pat_p.write_text("\n".join(seed_to_item.keys()) + "\n", encoding="ascii")
            ch_dir = tp / "chroms"
            ch_dir.mkdir()
            for ch, cseq in fa_chroms.items():
                if len(cseq) >= 30_000:
                    (ch_dir / f"{ch}.seq").write_text(cseq, encoding="ascii")
            proc = subprocess.run(
                [rg_bin, "-a", "-o", "-b", "-F", "--no-heading", "--with-filename", "-f", str(pat_p), str(ch_dir)],
                capture_output=True,
                text=True,
                encoding="ascii",
                errors="ignore",
            )
            for ln in proc.stdout.splitlines():
                # format: /path/Chr1.seq:123456:ACGT...
                parts = ln.rsplit(":", 2)
                if len(parts) != 3:
                    continue
                ch_name = Path(parts[0]).stem
                try:
                    pos = int(parts[1])
                except ValueError:
                    continue
                matched = parts[2]
                meta = seed_to_item.get(matched)
                if meta is None:
                    continue
                sp_name, lid, seed_off, is_rc = meta
                if (sp_name, lid) in found:
                    continue
                ws = pos - (30_000 - seed_off - 32) if is_rc else pos - seed_off
                found[(sp_name, lid)] = (ch_name, ws, ws + 30_000)
        return found

    # Portable pure-Python fallback
    for sp_name, lid, seed_off, seed, rc_seed in items:
        hit = None
        for ch, cseq in fa_chroms.items():
            pos = cseq.find(seed)
            if pos != -1:
                ws = pos - seed_off
                hit = (ch, ws, ws + 30_000)
                break
            pos_r = cseq.find(rc_seed)
            if pos_r != -1:
                ws = pos_r - (30_000 - seed_off - 32)
                hit = (ch, ws, ws + 30_000)
                break
        if hit is not None:
            found[(sp_name, lid)] = hit
    return found


def _read_fasta_dict(p: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    cur: str | None = None
    buf: list[str] = []
    with p.open("r", encoding="utf-8") as fh:
        for ln in fh:
            s = ln.strip()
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


def _summarize_existing_3a(v8_path: Path, enr_path: Path) -> dict[str, Any]:
    v8 = pd.read_parquet(v8_path)
    enr = pd.read_parquet(enr_path)
    # Count non-N-padded 8kb rows (real genomic flank has fewer than 3000 leading Ns)
    n_real = int((~v8["ref_seq_8kb"].astype(str).str.startswith("N" * 3000)).sum())
    return {
        "n_variants": int(len(enr)),
        "n_real_8kb": n_real,
        "gwas_assay_rows": int(enr["has_gwas_assay"].sum()),
        "gwas_hits_5kb": int((enr["gwas_hit_5kb"] == 1).sum()),
        "pop_snp_rows": int(enr["has_pop_snp"].sum()),
        "loop_assay_rows": int(enr["has_3d_loop_assay"].sum()),
        "single_target_safe_count": int((enr["is_single_target_safe"] == 1).sum()),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="S4-3 Aim 3 Research Plan Full Alignment Generator")
    ap.add_argument("--part", choices=("all", "a", "bc"), default="all", help="Which part(s) to run")
    args = ap.parse_args()
    run_a = args.part in ("all", "a")
    run_bc = args.part in ("all", "bc")

    print(f"=== Loading shared reference FASTAs, GWAS & 3D loop indices (part={args.part}) ===", flush=True)
    # 1. Preload reference FASTAs once (needed for 8 kb extraction + gazing coord recovery)
    fa_cache: dict[str, dict[str, str]] = {}
    for sp in ("arabidopsis_thaliana", "oryza_sativa", "zea_mays", "glycine_max", "sorghum_bicolor"):
        print(f"  [fasta] Loading {sp}...", flush=True)
        fa_cache[sp] = _load_fasta_chroms(REF_FASTAS[sp])

    # 2. Preload build-matched GWAS indices once
    gwas_cache = {
        sp: _load_gwas_index(sp)
        for sp in ("arabidopsis_thaliana", "oryza_sativa", "glycine_max", "sorghum_bicolor")
    }
    loop_deg_cache = (
        {
            "arabidopsis_thaliana": _load_loop_anchor_degrees("arabidopsis_thaliana"),
            "oryza_sativa": _load_loop_anchor_degrees("oryza_sativa"),
        }
        if run_a
        else {}
    )

    # 3. Recover gazing coords once (used in both VCF scan and Part C)
    gaze_data: list[tuple[str, pd.DataFrame, dict[str, str]]] = []
    gaze_coords: dict[tuple[str, str], tuple[str, int, int]] = {}
    if run_bc:
        for sp_name in ("dev", "private"):
            gt = pd.read_parquet(TASK_3B / "tests/hidden_truth" / f"{sp_name}_gazing_5ring_truth.parquet")
            seqs = _read_fasta_dict(TASK_3B / "tests" / f"{sp_name}_blind/gazing_sequences.fa")
            gaze_data.append((sp_name, gt, seqs))
        for sp in ("arabidopsis_thaliana", "oryza_sativa", "zea_mays", "glycine_max", "sorghum_bicolor"):
            found = _recover_gazing_coords_by_species(sp, gaze_data, fa_cache[sp])
            gaze_coords.update(found)
            print(f"  [gazing coords] {sp:22s}: recovered {len(found)}/100 loci", flush=True)

    # 4. Collect ALL SNP query windows needed for requested part(s) so each VCF is scanned ONCE
    vcf_queries: dict[str, dict[str, list[tuple[int, int]]]] = defaultdict(lambda: defaultdict(list))
    tr_v = None
    if run_a:
        tr_v = pd.read_parquet(TASK_3A / "environment/data/train_public/variants.parquet")
        for ch, pos in zip(tr_v["chrom"].astype(str), tr_v["pos_bp"].astype(int)):
            vcf_queries["zea_mays"][_norm_chr(ch)].append((pos - 600, pos + 600))
        for mod in ("maize", "eqtl_combined"):
            bv = pd.read_parquet(TASK_3A / "tests/both" / mod / "blind_data/variants.parquet")
            by = pd.read_parquet(TASK_3A / "tests/both" / mod / "hidden_truth/labels.parquet")
            m = bv.merge(by[["variant_id"] + (["species_label"] if "species_label" in by.columns else [])], on="variant_id")
            for r in m.itertuples(index=False):
                sp = "zea_mays" if mod == "maize" else str(r.species_label)
                vcf_queries[sp][_norm_chr(str(r.chrom))].append((int(r.pos_bp) - 600, int(r.pos_bp) + 600))
    if run_bc:
        for sp_name, gt, _ in gaze_data:
            for lid in gt["locus_id"].astype(str).unique():
                sp = str(gt.loc[gt["locus_id"] == lid, "species_hidden"].iloc[0])
                if sp in VCF_PATHS and (sp_name, lid) in gaze_coords:
                    ch, ws, we = gaze_coords[(sp_name, lid)]
                    vcf_queries[sp][ch].append((ws, we))

    print("=== Parallel single-pass Ensembl R63 VCF scanning (gzip -dc x4) ===", flush=True)
    vcf_hits: dict[str, dict[str, list[int]]] = {}
    vcf_species = [sp for sp in ("arabidopsis_thaliana", "oryza_sativa", "zea_mays", "sorghum_bicolor") if vcf_queries.get(sp)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        fut_map = {ex.submit(_scan_vcf_for_intervals, sp, vcf_queries[sp]): sp for sp in vcf_species}
        for fut in concurrent.futures.as_completed(fut_map):
            sp = fut_map[fut]
            vcf_hits[sp] = fut.result()
            print(f"  [vcf] {sp:22s}: cached {sum(len(v) for v in vcf_hits[sp].values()):,} SNPs", flush=True)

    # =========================================================================
    # Part A: Track 3A — 8 kb windows + s4_vep_enrichment.parquet
    # =========================================================================
    stats_3a: dict[str, Any] = {}
    if run_a:
        print("\n=== Part A: Track 3A variants_8kb.parquet & s4_vep_enrichment.parquet ===", flush=True)

        def _process_3a_dir(v_df: pd.DataFrame, y_df: pd.DataFrame | None, mod: str, out_blind: Path, out_enr: Path, sp_override: str | None = None) -> dict[str, Any]:
            n = len(v_df)
            r8_list: list[str] = []
            a8_list: list[str] = []
            n_real_8kb = 0
            has_gwas = np.zeros(n, dtype=np.int8)
            gwas_hit = np.full(n, -1, dtype=np.int8)
            gwas_ntr = np.zeros(n, dtype=np.int16)
            gwas_nlp = np.full(n, np.nan, dtype=np.float32)
            has_snp = np.zeros(n, dtype=np.int8)
            snp_dens = np.full(n, np.nan, dtype=np.float32)
            has_lp = np.zeros(n, dtype=np.int8)
            st_safe = np.full(n, -1, dtype=np.int8)
            pol_sign = np.zeros(n, dtype=np.int8)

            sp_labels = None
            if y_df is not None and "species_label" in y_df.columns:
                sp_map = dict(zip(y_df["variant_id"].astype(str), y_df["species_label"].astype(str)))
                sp_labels = [sp_map.get(str(v), "") for v in v_df["variant_id"].astype(str)]
            elif "species_clade" in v_df.columns:
                sp_labels = ["arabidopsis_thaliana" if str(c).lower() == "dicot" else "oryza_sativa" for c in v_df["species_clade"].astype(str)]

            eff_map = dict(zip(y_df["variant_id"].astype(str), y_df["effect_sign"].astype(int))) if (y_df is not None and "effect_sign" in y_df.columns) else {}

            for i, r in enumerate(v_df.itertuples(index=False)):
                vid = str(r.variant_id)
                ch = _norm_chr(str(r.chrom))
                pos = int(r.pos_bp)
                r2 = str(r.ref_seq_2kb).upper()
                a2 = str(r.alt_seq_2kb).upper()
                if mod == "maize" or sp_override == "zea_mays":
                    sp = "zea_mays"
                elif mod == "mpra":
                    sp = "mpra"
                else:
                    raw_sp = sp_labels[i] if sp_labels else ""
                    if raw_sp == "sp1":
                        sp = "arabidopsis_thaliana"
                    elif raw_sp == "sp2":
                        sp = "oryza_sativa"
                    else:
                        sp = raw_sp

                if sp in fa_cache:
                    r8, a8, is_real = _extract_8kb_from_2kb_or_fa(ch, pos, r2, a2, fa_cache[sp])
                    if is_real:
                        n_real_8kb += 1
                else:
                    r8, a8, is_real = _extract_8kb_from_2kb_or_fa(ch, pos, r2, a2, None)
                assert r8[3000:5001] == r2 and a8[3000:5001] == a2, f"8kb center mismatch for {vid}"
                r8_list.append(r8)
                a8_list.append(a8)
                pol_sign[i] = int(eff_map.get(vid, 0))

                if sp in gwas_cache:
                    has_gwas[i] = 1
                    gh, nt, nlp = _query_gwas_window(gwas_cache[sp], ch, pos, pos, pad=5000)
                    gwas_hit[i] = gh
                    gwas_ntr[i] = nt
                    gwas_nlp[i] = nlp
                if sp in vcf_hits:
                    has_snp[i] = 1
                    cnt = _count_in_range(vcf_hits[sp].get(ch, []), pos - 500, pos + 501)
                    snp_dens[i] = round(cnt / 1.001, 4)
                if sp in loop_deg_cache:
                    has_lp[i] = 1
                    st_safe[i] = _single_target_safe_at(loop_deg_cache[sp], ch, pos, pad=2000)

            out_blind.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame({"variant_id": v_df["variant_id"].astype(str), "ref_seq_8kb": r8_list, "alt_seq_8kb": a8_list}).to_parquet(out_blind, index=False)
            out_enr.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(
                {
                    "variant_id": v_df["variant_id"].astype(str),
                    "effect_polarity_sign": pol_sign,
                    "has_gwas_assay": has_gwas,
                    "gwas_hit_5kb": gwas_hit,
                    "n_gwas_traits": gwas_ntr,
                    "min_gwas_neg_log10p": gwas_nlp,
                    "has_pop_snp": has_snp,
                    "local_snp_density_per_kb": snp_dens,
                    "has_3d_loop_assay": has_lp,
                    "is_single_target_safe": st_safe,
                }
            ).to_parquet(out_enr, index=False)
            return {
                "n_variants": n,
                "n_real_8kb": n_real_8kb,
                "gwas_assay_rows": int(has_gwas.sum()),
                "gwas_hits_5kb": int((gwas_hit == 1).sum()),
                "pop_snp_rows": int(has_snp.sum()),
                "loop_assay_rows": int(has_lp.sum()),
                "single_target_safe_count": int((st_safe == 1).sum()),
            }

        # train_public
        assert tr_v is not None
        tr_y = pd.read_parquet(TASK_3A / "environment/data/train_public/labels.parquet")
        stats_3a["train_public"] = _process_3a_dir(
            tr_v,
            tr_y,
            "maize",
            TASK_3A / "environment/data/train_public/variants_8kb.parquet",
            TASK_3A / "environment/data/train_public/train_s4_vep_enrichment.parquet",
            sp_override="zea_mays",
        )
        print(f"  [3A train] {stats_3a['train_public']}", flush=True)

        for split in ("dev", "private", "both"):
            for mod in ("maize", "mpra", "eqtl_combined"):
                bd = TASK_3A / "tests" / split / mod / "blind_data"
                hd = TASK_3A / "tests" / split / mod / "hidden_truth"
                if not (bd / "variants.parquet").exists():
                    continue
                vv = pd.read_parquet(bd / "variants.parquet")
                yy = pd.read_parquet(hd / "labels.parquet")
                st = _process_3a_dir(vv, yy, mod, bd / "variants_8kb.parquet", hd / "s4_vep_enrichment.parquet")
                stats_3a[f"{split}/{mod}"] = st
                print(f"  [3A {split}/{mod}] {st}", flush=True)
    else:
        print("\n=== Part A skipped (--part bc): summarizing existing Track 3A S4 outputs ===", flush=True)
        tv8 = TASK_3A / "environment/data/train_public/variants_8kb.parquet"
        tenr = TASK_3A / "environment/data/train_public/train_s4_vep_enrichment.parquet"
        if tv8.exists() and tenr.exists():
            stats_3a["train_public"] = _summarize_existing_3a(tv8, tenr)
            print(f"  [3A train] {stats_3a['train_public']}", flush=True)
        for split in ("dev", "private", "both"):
            for mod in ("maize", "mpra", "eqtl_combined"):
                v8p = TASK_3A / "tests" / split / mod / "blind_data/variants_8kb.parquet"
                ep = TASK_3A / "tests" / split / mod / "hidden_truth/s4_vep_enrichment.parquet"
                if v8p.exists() and ep.exists():
                    stats_3a[f"{split}/{mod}"] = _summarize_existing_3a(v8p, ep)
                    print(f"  [3A {split}/{mod}] {stats_3a[f'{split}/{mod}']}", flush=True)

    if not run_bc:
        p3a_path = TASK_3A / "provenance_manifest.json"
        p3a = json.loads(p3a_path.read_text(encoding="utf-8"))
        p3a["s4_aim3_alignment"] = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "maize_cncb_gwas_note": "CNCB maize GWAS is B73_RefGenV4 only (0 NAM-5.0 rows); honestly marked has_gwas_assay=0 on NAM-5.0.",
            "stats": stats_3a,
        }
        p3a_path.write_text(json.dumps(p3a, indent=2, ensure_ascii=False), encoding="utf-8")
        print("\n=== DONE: S4-3 Aim 3 Part A complete ===", flush=True)
        return

    # =========================================================================
    # Part B: Track 3B — Tomato Sl_WOX9 + 8 kb CRISPR Windows
    # =========================================================================
    print("\n=== Part B: Track 3B Sl_WOX9 Hendelman 2021 + 8 kb CRISPR ===", flush=True)
    sl_cands, sl_truths = _build_slwox9_curated_alleles()
    pad_n = "N" * 3000
    stats_3b: dict[str, Any] = {"slwox9_added_to_private": len(sl_cands)}
    for split in ("dev", "private"):
        cb = pd.read_parquet(TASK_3B / "tests" / f"{split}_blind/crispr_candidates.parquet")
        ct = pd.read_parquet(TASK_3B / "tests/hidden_truth" / f"{split}_crispr_truth.parquet")
        cb_s4 = cb.copy()
        cb_s4["ref_seq_8kb"] = [pad_n + str(s).upper() + pad_n for s in cb_s4["ref_seq_2kb"]]
        cb_s4["alt_seq_8kb"] = [pad_n + str(s).upper() + pad_n for s in cb_s4["alt_seq_2kb"]]

        ct_s4 = ct.copy()
        ct_s4["signed_polarity"] = [
            0 if int(f) == 0 else (1 if float(se) > 0 else -1)
            for f, se in zip(ct_s4["is_functional"].astype(int), ct_s4["signed_effect"].astype(float))
        ]
        ct_s4["signed_polarity"] = ct_s4["signed_polarity"].astype(np.int8)

        if split == "private":
            cb_s4 = pd.concat([cb_s4, pd.DataFrame(sl_cands)], ignore_index=True)
            ct_s4 = pd.concat([ct_s4, pd.DataFrame(sl_truths)], ignore_index=True)

        cb_s4.to_parquet(TASK_3B / "tests" / f"{split}_blind/crispr_candidates_s4.parquet", index=False)
        ct_s4.to_parquet(TASK_3B / "tests/hidden_truth" / f"{split}_crispr_truth_s4.parquet", index=False)
        stats_3b[f"crispr_{split}_s4_rows"] = int(len(ct_s4))
        stats_3b[f"crispr_{split}_s4_loci"] = int(ct_s4["locus_hidden"].nunique())
        print(
            f"  [3B crispr {split}] rows={len(ct_s4)}, loci={ct_s4['locus_hidden'].nunique()}, "
            f"zones={ct_s4['dosage_zone'].value_counts().to_dict()}, "
            f"polarity={ct_s4['signed_polarity'].value_counts().to_dict()}",
            flush=True,
        )

    # Verify strict dev ∩ private gene disjointness
    dev_genes = set(pd.read_parquet(TASK_3B / "tests/hidden_truth/dev_crispr_truth_s4.parquet")["gene_id_hidden"].astype(str))
    priv_genes = set(pd.read_parquet(TASK_3B / "tests/hidden_truth/private_crispr_truth_s4.parquet")["gene_id_hidden"].astype(str))
    assert dev_genes.isdisjoint(priv_genes), f"CRISPR dev/private gene overlap: {dev_genes & priv_genes}"

    # =========================================================================
    # Part C: Track 3B — Tier 1 GWAS + SNP Purifying Selection on Gazing CREs
    # =========================================================================
    print("\n=== Part C: Track 3B Gazing Tier 1 GWAS + SNP Purifying Enrichment ===", flush=True)
    for sp_name, gt, _ in gaze_data:
        n = len(gt)
        has_gwas = np.zeros(n, dtype=np.int8)
        gwas_hit = np.full(n, -1, dtype=np.int8)
        gwas_ntr = np.zeros(n, dtype=np.int16)
        gwas_nlp = np.full(n, np.nan, dtype=np.float32)
        has_snp = np.zeros(n, dtype=np.int8)
        cre_snp = np.full(n, np.nan, dtype=np.float32)
        pur_ratio = np.full(n, np.nan, dtype=np.float32)

        for i, r in enumerate(gt.itertuples(index=False)):
            sp = str(r.species_hidden)
            lid = str(r.locus_id)
            gc = gaze_coords.get((sp_name, lid))
            if gc is None:
                continue
            ch, ws, we = gc
            s, e = ws + int(r.rel_start_bp), ws + int(r.rel_end_bp)
            if sp in gwas_cache:
                has_gwas[i] = 1
                gh, nt, nlp = _query_gwas_window(gwas_cache[sp], ch, s, e, pad=5000)
                gwas_hit[i] = gh
                gwas_ntr[i] = nt
                gwas_nlp[i] = nlp
            if sp in vcf_hits:
                has_snp[i] = 1
                pl = vcf_hits[sp].get(ch, [])
                n_cre = _count_in_range(pl, s, e)
                n_loc = _count_in_range(pl, ws, we)
                w_kb = max(0.01, (e - s) / 1000.0)
                cd = n_cre / w_kb
                ld = max(0, n_loc - n_cre) / max(1.0, (30_000 - (e - s)) / 1000.0)
                cre_snp[i] = round(cd, 4)
                pur_ratio[i] = round(ld / (cd + 1.0), 4)

        out_df = pd.DataFrame(
            {
                "locus_id": gt["locus_id"].astype(str),
                "rel_start_bp": gt["rel_start_bp"].astype(np.int32),
                "rel_end_bp": gt["rel_end_bp"].astype(np.int32),
                "species_hidden": gt["species_hidden"].astype(str),
                "dosage_zone": gt["dosage_zone"].astype(str),
                "has_gwas_assay": has_gwas,
                "gwas_hit_5kb": gwas_hit,
                "n_gwas_traits": gwas_ntr,
                "min_gwas_neg_log10p": gwas_nlp,
                "has_pop_snp": has_snp,
                "cre_snp_density_per_kb": cre_snp,
                "purifying_depletion_ratio": pur_ratio,
            }
        )
        out_p = TASK_3B / "tests/hidden_truth" / f"{sp_name}_gazing_s4_tier1.parquet"
        out_df.to_parquet(out_p, index=False)
        stats_3b[f"gazing_{sp_name}_s4"] = {
            "rows": n,
            "gwas_assay_rows": int(has_gwas.sum()),
            "gwas_hits_5kb": int((gwas_hit == 1).sum()),
            "pop_snp_rows": int(has_snp.sum()),
            "mean_purifying": round(float(np.nanmean(pur_ratio)), 4) if has_snp.sum() else None,
        }
        print(f"  [3B gazing {sp_name}] {stats_3b[f'gazing_{sp_name}_s4']}", flush=True)

    # Update provenance manifests additively (NEVER overwrite version!)
    p3a_path = TASK_3A / "provenance_manifest.json"
    p3a = json.loads(p3a_path.read_text(encoding="utf-8"))
    p3a["s4_aim3_alignment"] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "maize_cncb_gwas_note": "CNCB maize GWAS is B73_RefGenV4 only (0 NAM-5.0 rows); honestly marked has_gwas_assay=0 on NAM-5.0.",
        "stats": stats_3a,
    }
    p3a_path.write_text(json.dumps(p3a, indent=2, ensure_ascii=False), encoding="utf-8")

    p3b_path = TASK_3B / "provenance_manifest.json"
    p3b = json.loads(p3b_path.read_text(encoding="utf-8"))
    p3b["s4_aim3_alignment"] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "slwox9_citation": "Hendelman et al. 2021 Cell 184(7):1724-1739.e16 (DOI: 10.1016/j.cell.2021.02.001)",
        "stats": stats_3b,
    }
    p3b_path.write_text(json.dumps(p3b, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== DONE: S4-3 Aim 3 alignment complete ===", flush=True)


if __name__ == "__main__":
    main()

