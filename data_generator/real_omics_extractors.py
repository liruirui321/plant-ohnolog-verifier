"""Fast, cached extractors for REAL multi-omics modalities on `/Volumes/PortableSSD/plant-ohnolog-data/`:
  1. Real 5 x 100 bp epigenome profiles from BigWig (H3K27me3, H3K27ac, DNA methylation CG/CHG/CHH)
  2. Real population variant sites (core CRE + 250 bp flanking) from Ensembl Plants 63 VCFs
  3. Real Transposable Element (TE) overlaps from MSU7 RepeatMasker GFF3 & Panda TAIR10 TE BED

Results are cached as compact Parquet files under `/Volumes/PortableSSD/plant-ohnolog-data/cache/`
so rebuilding `plant-ohnolog-dual-species-v4` stays fast (< 5 seconds after first extraction).
"""

from __future__ import annotations

import bisect
import gzip
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyBigWig

SSD_DATA = Path("/Volumes/PortableSSD/plant-ohnolog-data")
CACHE_DIR = SSD_DATA / "cache"


def _norm_bw_chr(chrom: str, bw_chroms: dict[str, int]) -> str | None:
    if chrom in bw_chroms:
        return chrom
    low = chrom.lower()
    if low in bw_chroms:
        return low
    num = chrom.replace("Chr", "").replace("chr", "")
    if num in bw_chroms:
        return num
    cap = f"Chr{num}"
    if cap in bw_chroms:
        return cap
    return None


def extract_epigenome_bins(
    species: str,
    peaks_df: pd.DataFrame,
    bw_tracks: dict[str, Path],
    n_bins: int = 5,
    half_win: int = 250,
) -> pd.DataFrame:
    """Extract real 5 x 100 bp BigWig chromatin/methylation bins around each CRE midpoint."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"{species}_epigenome_bins_v4.parquet"
    if cache_path.exists():
        cached = pd.read_parquet(cache_path)
        if len(cached) == len(peaks_df) * n_bins:
            return cached

    all_cols = ["h3k27me3_signal", "h3k27ac_signal", "meth_cg", "meth_chg", "meth_chh"]
    open_bws: dict[str, tuple[Any, dict[str, int]]] = {}
    for col, path in bw_tracks.items():
        if path.exists():
            bw = pyBigWig.open(str(path))
            open_bws[col] = (bw, bw.chroms())

    bin_w = (2 * half_win) // n_bins
    rows: list[dict[str, Any]] = []
    for _, row in peaks_df.iterrows():
        pid = str(row["peak_id"])
        chrom = str(row["chr"])
        mid = (int(row["start"]) + int(row["end"])) // 2
        w_start = max(0, mid - half_win)
        w_end = w_start + 2 * half_win

        track_vals: dict[str, list[float]] = {}
        for col in all_cols:
            if col not in open_bws:
                track_vals[col] = [float("nan")] * n_bins
                continue
            bw, chroms = open_bws[col]
            bchr = _norm_bw_chr(chrom, chroms)
            if bchr is None:
                track_vals[col] = [float("nan")] * n_bins
                continue
            clen = chroms[bchr]
            s_clamped = max(0, min(w_start, clen - 2))
            e_clamped = max(s_clamped + 1, min(w_end, clen))
            try:
                stats = bw.stats(bchr, s_clamped, e_clamped, nBins=n_bins, type="mean")
                track_vals[col] = [round(float(v), 5) if v is not None else 0.0 for v in stats]
            except Exception:
                track_vals[col] = [0.0] * n_bins

        for b_i in range(n_bins):
            rec: dict[str, Any] = {
                "peak_id": pid,
                "bin_idx": b_i,
                "bin_rel_start_bp": -half_win + b_i * bin_w,
            }
            for col in all_cols:
                rec[col] = track_vals[col][b_i]
            rows.append(rec)

    for bw, _ in open_bws.values():
        bw.close()

    df = pd.DataFrame(rows)
    df.to_parquet(cache_path, index=False)
    return df


def extract_population_variants(
    species: str,
    peaks_df: pd.DataFrame,
    vcf_gz_path: Path,
    flank_bp: int = 250,
) -> pd.DataFrame:
    """Stream a real Ensembl Plants gzipped VCF once and collect all variants overlapping
    [start - flank_bp, end + flank_bp] for every target CRE.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"{species}_pop_variants_v4.parquet"
    if cache_path.exists():
        return pd.read_parquet(cache_path)

    # Index target CRE intervals per Ensembl numeric chromosome ("1".."12" or "1".."5")
    by_chr: dict[str, list[tuple[int, int, int, int, int, str]]] = defaultdict(list)
    for _, row in peaks_df.iterrows():
        c_num = str(row["chr"]).replace("Chr", "").replace("chr", "")
        s = int(row["start"])
        e = int(row["end"])
        mid = (s + e) // 2
        by_chr[c_num].append((max(1, s - flank_bp), e + flank_bp, s, e, mid, str(row["peak_id"])))

    starts_by_chr: dict[str, list[int]] = {}
    max_span_by_chr: dict[str, int] = {}
    for ch, lst in by_chr.items():
        lst.sort(key=lambda x: x[0])
        starts_by_chr[ch] = [x[0] for x in lst]
        max_span_by_chr[ch] = max(x[1] - x[0] for x in lst)

    var_rows: list[dict[str, Any]] = []
    with gzip.open(vcf_gz_path, "rt", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if not line or line[0] == "#":
                continue
            p = line.split("\t", 8)
            if len(p) < 5:
                continue
            ch = p[0]
            if ch not in by_chr:
                continue
            pos = int(p[1])
            lst = by_chr[ch]
            s_arr = starts_by_chr[ch]
            # Find candidate intervals whose window start <= pos
            hi = bisect.bisect_right(s_arr, pos)
            if hi == 0:
                continue
            lo = bisect.bisect_left(s_arr, pos - max_span_by_chr[ch])
            ref_len = len(p[3])
            alt_len = len(p[4].split(",", 1)[0])
            vtype = "SNV" if (ref_len == 1 and alt_len == 1) else "INDEL"
            for idx in range(lo, hi):
                ws, we, cs, ce, mid, pid = lst[idx]
                if ws <= pos <= we:
                    var_rows.append(
                        {
                            "peak_id": pid,
                            "rel_pos_bp": pos - mid,
                            "variant_type": vtype,
                            "is_in_core": 1 if (cs <= pos <= ce) else 0,
                        }
                    )

    df = pd.DataFrame(var_rows, columns=["peak_id", "rel_pos_bp", "variant_type", "is_in_core"])
    df.to_parquet(cache_path, index=False)
    return df


def extract_te_overlaps(
    species: str,
    peaks_df: pd.DataFrame,
    te_path: Path,
    fmt: str,
    flank_bp: int = 250,
) -> pd.DataFrame:
    """Extract real TE intervals overlapping [start - flank_bp, end + flank_bp] for each CRE."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"{species}_te_overlaps_v4.parquet"
    if cache_path.exists():
        return pd.read_parquet(cache_path)

    te_by_chr: dict[str, list[tuple[int, int, str]]] = defaultdict(list)
    if fmt == "gff3_gz":
        with gzip.open(te_path, "rt", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                if not line or line[0] == "#":
                    continue
                p = line.split("\t")
                if len(p) >= 5:
                    ch = p[0]
                    s, e = int(p[3]), int(p[4])
                    cls = "REPEAT"
                    if len(p) >= 9 and "Note=" in p[8]:
                        cls = p[8].split("Note=", 1)[1].split(";", 1)[0].split("%20", 1)[0][:24]
                    te_by_chr[ch].append((s, e, cls))
    elif fmt == "bed":
        with open(te_path, encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                if not line or line[0] == "#":
                    continue
                p = line.split("\t")
                if len(p) >= 3:
                    ch = p[0]
                    s, e = int(p[1]), int(p[2])
                    cls = p[8].strip()[:24] if len(p) > 8 else "TE"
                    te_by_chr[ch].append((s, e, cls))

    te_starts: dict[str, list[int]] = {}
    for ch, lst in te_by_chr.items():
        lst.sort(key=lambda x: x[0])
        te_starts[ch] = [x[0] for x in lst]

    rows: list[dict[str, Any]] = []
    for _, row in peaks_df.iterrows():
        pid = str(row["peak_id"])
        ch = str(row["chr"])
        cs, ce = int(row["start"]), int(row["end"])
        mid = (cs + ce) // 2
        ws, we = cs - flank_bp, ce + flank_bp
        lst = te_by_chr.get(ch, [])
        if not lst:
            continue
        s_arr = te_starts[ch]
        lo = max(0, bisect.bisect_left(s_arr, ws - 20_000))
        for j in range(lo, len(lst)):
            ts, te, cls = lst[j]
            if ts > we:
                break
            if te < ws:
                continue
            ov_core = max(0, min(ce, te) - max(cs, ts))
            rows.append(
                {
                    "peak_id": pid,
                    "te_rel_start_bp": ts - mid,
                    "te_rel_end_bp": te - mid,
                    "te_overlap_core_bp": ov_core,
                    "te_class": cls,
                }
            )

    df = pd.DataFrame(rows, columns=["peak_id", "te_rel_start_bp", "te_rel_end_bp", "te_overlap_core_bp", "te_class"])
    df.to_parquet(cache_path, index=False)
    return df
