"""Zero-leakage, species-agnostic WGD event dating and phylogenetic placement solver
for `plant-wgd-event-dating-v2` (Chen et al. Cell 4-pillar methodology).

Key components:
  1. Vectorized scipy.sparse k=6 (step=1) protein homology graph + tandem cluster
     collapse + 2-pass collinear DP chaining with precomputed 61x61 Nei-Gojobori
     codon pathway Ks/Ka verification + local block gap-fill rescue + borderline
     SSD alignment verification.
  2. Fast k=5/k=4 RBH ortholog Ks mode with adaptive saturation-aware NG86 /
     multi-hit calibration + two-regime phylogenetic branch-rate dating.
  3. Boundary-reflected block-median linear-Ks KDE peak discovery with valley
     prominence, inter-chromosomal dispersion, and fitted TruncExp + LogNormal EM
     adjusted delta-AIC significance testing.
  4. Within-species standardized purifying-selection & biochemical-constraint
     HistGradientBoostingClassifier for dosage-balance protein complex ranking.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import bisect
import json
import math
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import permutations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CODON_TABLE = {
    "TTT": "F", "TTC": "F", "TTA": "L", "TTG": "L", "CTT": "L", "CTC": "L", "CTA": "L", "CTG": "L",
    "ATT": "I", "ATC": "I", "ATA": "I", "ATG": "M", "GTT": "V", "GTC": "V", "GTA": "V", "GTG": "V",
    "TCT": "S", "TCC": "S", "TCA": "S", "TCG": "S", "CCT": "P", "CCC": "P", "CCA": "P", "CCG": "P",
    "ACT": "T", "ACC": "T", "ACA": "T", "ACG": "T", "GCT": "A", "GCC": "A", "GCA": "A", "GCG": "A",
    "TAT": "Y", "TAC": "Y", "TAA": "*", "TAG": "*", "CAT": "H", "CAC": "H", "CAA": "Q", "CAG": "Q",
    "AAT": "N", "AAC": "N", "AAA": "K", "AAG": "K", "GAT": "D", "GAC": "D", "GAA": "E", "GAG": "E",
    "TGT": "C", "TGC": "C", "TGA": "*", "TGG": "W", "CGT": "R", "CGC": "R", "CGA": "R", "CGG": "R",
    "AGT": "S", "AGC": "S", "AGA": "R", "AGG": "R", "GGT": "G", "GGC": "G", "GGA": "G", "GGG": "G",
}

AA_ALPHABET = "ACDEFGHIKLMNPQRSTVWY"

_SYN_SITES: dict[str, float] = {}
for _c, _aa in CODON_TABLE.items():
    if _aa == "*":
        _SYN_SITES[_c] = 0.0
    else:
        _SYN_SITES[_c] = sum(
            sum(1 for _b in "ACGT" if _b != _c[_p] and CODON_TABLE.get(_c[:_p] + _b + _c[_p + 1 :]) == _aa) / 3.0
            for _p in range(3)
        )


def _ng_pathways(ca: str, cb: str) -> tuple[float, float]:
    diffs = [p for p in range(3) if ca[p] != cb[p]]
    if not diffs:
        return 0.0, 0.0
    if len(diffs) == 1:
        return (1.0, 0.0) if CODON_TABLE[ca] == CODON_TABLE[cb] else (0.0, 1.0)
    s_sum = 0.0
    n_sum = 0.0
    valid_paths = 0
    for perm in permutations(diffs):
        cur = ca
        s_p = 0.0
        n_p = 0.0
        ok = True
        for p in perm:
            nxt = cur[:p] + cb[p] + cur[p + 1 :]
            aa1, aa2 = CODON_TABLE[cur], CODON_TABLE[nxt]
            if aa1 == "*" or aa2 == "*":
                ok = False
                break
            if aa1 == aa2:
                s_p += 1.0
            else:
                n_p += 1.0
            cur = nxt
        if ok:
            valid_paths += 1
            s_sum += s_p
            n_sum += n_p
    if valid_paths == 0:
        return 0.0, float(len(diffs))
    return s_sum / valid_paths, n_sum / valid_paths


_SENSE_CODONS = [c for c, aa in CODON_TABLE.items() if aa != "*"]
# Precomputed 61x61 lookup: (syn_sites, nonsyn_sites, ng_sd, ng_nd, aa_eq, orth_sd, orth_nd)
_CODON_PAIR_TBL: dict[tuple[str, str], tuple[float, float, float, float, int, float, float]] = {}
for _c1 in _SENSE_CODONS:
    for _c2 in _SENSE_CODONS:
        _sd, _nd = _ng_pathways(_c1, _c2)
        _ss = 0.5 * (_SYN_SITES[_c1] + _SYN_SITES[_c2])
        _eq = 1 if CODON_TABLE[_c1] == CODON_TABLE[_c2] else 0
        if _c1 == _c2:
            _osd, _ond = 0.0, 0.0
        else:
            _ndiffs = sum(1 for _p in range(3) if _c1[_p] != _c2[_p])
            if _ndiffs == 1:
                _osd, _ond = (1.0, 0.0) if _eq else (0.0, 1.0)
            else:
                _osd, _ond = (float(_ndiffs), 0.0) if _eq else (0.5, float(_ndiffs) - 0.5)
        _CODON_PAIR_TBL[(_c1, _c2)] = (_ss, 3.0 - _ss, _sd, _nd, _eq, _osd, _ond)


# --------------------------------------------------------------------------- #
# Vectorized NG86 tables (codon index = b0*16 + b1*4 + b2, A=0 C=1 G=2 T=3)
# --------------------------------------------------------------------------- #
_BASES = "ACGT"
_IDX_CODON = [_BASES[i] + _BASES[j] + _BASES[k] for i in range(4) for j in range(4) for k in range(4)]
_CODON_IDX = {c: i for i, c in enumerate(_IDX_CODON)}
AA20_STR = "ACDEFGHIKLMNPQRSTVWY"
_AA_OF_IDX = [CODON_TABLE.get(c, "X") for c in _IDX_CODON]
_AA_CODE = np.array([AA20_STR.index(x) if x in AA20_STR else 20 for x in _AA_OF_IDX], dtype=np.int64)

_BASE_LUT = np.zeros(256, dtype=np.uint8)
for _bi, _bc in enumerate("ACGT"):
    _BASE_LUT[ord(_bc)] = _bi
    _BASE_LUT[ord(_bc.lower())] = _bi

_NG_S = np.zeros(64, dtype=np.float64)
for _c, _ss in _SYN_SITES.items():
    _NG_S[_CODON_IDX[_c]] = _ss
_NG_SD = np.zeros((64, 64), dtype=np.float64)
_NG_ND = np.zeros((64, 64), dtype=np.float64)
_NG_OSD = np.zeros((64, 64), dtype=np.float64)
_NG_VALID = np.zeros((64, 64), dtype=bool)
for (_c1, _c2), (_ss, _ns, _sd, _nd, _eq, _osd, _ond) in _CODON_PAIR_TBL.items():
    _i, _j = _CODON_IDX[_c1], _CODON_IDX[_c2]
    _NG_SD[_i, _j] = _sd
    _NG_ND[_i, _j] = _nd
    _NG_OSD[_i, _j] = _osd
    _NG_VALID[_i, _j] = True


@lru_cache(maxsize=65000)
def _cds_codon_codes(cds: str) -> np.ndarray:
    nc = len(cds) // 3
    if nc <= 0:
        return np.zeros(0, dtype=np.int64)
    raw = np.frombuffer(cds.encode("ascii"), dtype=np.uint8)
    b = _BASE_LUT[raw]
    return (b[0 : 3 * nc : 3] * 16 + b[1 : 3 * nc : 3] * 4 + b[2 : 3 * nc : 3]).astype(np.int64)


@lru_cache(maxsize=65000)
def _cds_codon_codes_aa(cds: str) -> tuple[np.ndarray, np.ndarray]:
    ca = _cds_codon_codes(cds)
    return ca, _AA_CODE[ca]


_AA_CODE_LUT = np.full(256, 20, dtype=np.int32)
for _ai, _ac in enumerate(AA20_STR):
    _AA_CODE_LUT[ord(_ac)] = _ai


@lru_cache(maxsize=65000)
def _prot_k4_index(prot: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (u_k4, pos_start, pos_len, pos_arr) capped at 4 positions per 4-mer, fully vectorized."""
    n = len(prot) - 3
    if n <= 0:
        z = np.zeros(0, dtype=np.int32)
        return z, z, z, z
    raw = np.frombuffer(prot.encode("ascii", "replace"), dtype=np.uint8)
    a = _AA_CODE_LUT[raw]
    v = (a[:-3] < 20) & (a[1:-2] < 20) & (a[2:-1] < 20) & (a[3:] < 20)
    if not v.any():
        z = np.zeros(0, dtype=np.int32)
        return z, z, z, z
    idx = np.flatnonzero(v).astype(np.int32)
    c = ((a[:-3][v] << 15) | (a[1:-2][v] << 10) | (a[2:-1][v] << 5) | a[3:][v]).astype(np.int32)
    # Single quicksort (position order within duplicates capped at 4 is not needed for diagonal vote)
    order = np.argsort(c, kind="quicksort")
    cs = c[order]
    idxs = idx[order]
    if len(cs) <= 1 or (cs[1:] != cs[:-1]).all():
        n_u = len(cs)
        return cs, np.arange(n_u, dtype=np.int32), np.ones(n_u, dtype=np.int32), idxs
    chg = np.flatnonzero(np.concatenate(([True], cs[1:] != cs[:-1], [True])))
    lens = np.diff(chg)
    if (lens > 4).any():
        rank = np.arange(len(cs), dtype=np.int32) - np.repeat(chg[:-1], lens)
        km = rank < 4
        cs = cs[km]
        idxs = idxs[km]
        lens = np.minimum(lens, 4)
        starts = np.concatenate(([0], np.cumsum(lens[:-1], dtype=np.int32)))
        u_c = cs[starts]
        return u_c, starts.astype(np.int32), lens.astype(np.int32), idxs
    u_c = cs[chg[:-1]]
    return u_c, chg[:-1].astype(np.int32), lens.astype(np.int32), idxs


def _prot_k4_u32(prot: str) -> np.ndarray:
    return _prot_k4_index(prot)[0]


def _best_diag(x: np.ndarray, y: np.ndarray, k: int = 4) -> tuple[int, int] | None:
    def _codes(a: np.ndarray):
        m = len(a) - k + 1
        if m <= 0:
            return np.zeros(0, np.int64), np.zeros(0, bool)
        c = np.zeros(m, np.int64)
        bad = np.zeros(m, bool)
        for t in range(k):
            c = c * 21 + a[t : m + t]
            bad |= a[t : m + t] == 20
        return c, bad

    ca, ba = _codes(x)
    cb, bb = _codes(y)
    ia = np.flatnonzero(~ba)
    ib = np.flatnonzero(~bb)
    if len(ia) == 0 or len(ib) == 0:
        return None
    oa = np.argsort(ca[ia], kind="stable")
    sa = ca[ia][oa]
    ob = np.argsort(cb[ib], kind="stable")
    sb = cb[ib][ob]
    lo = np.searchsorted(sb, sa, "left")
    hi = np.searchsorted(sb, sa, "right")
    cnt = np.minimum(hi - lo, 4)
    keep = cnt > 0
    if not keep.any():
        return None
    I = np.repeat(ia[oa][keep], cnt[keep])
    st = np.repeat(lo[keep], cnt[keep])
    offs = np.arange(len(st)) - np.repeat(np.cumsum(cnt[keep]) - cnt[keep], cnt[keep])
    J = ib[ob][st + offs]
    D = J - I + len(x)
    bc = np.bincount(D)
    return int(np.argmax(bc)) - len(x), int(bc.max())


def _load_fasta(path: Path, keep_ids: set[str] | None = None) -> dict[str, str]:
    seqs: dict[str, str] = {}
    cur: str | None = None
    keep = False
    buf: list[str] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith(">"):
                if cur is not None and keep:
                    seqs[cur] = "".join(buf).upper()
                cur = line[1:].strip().split()[0]
                keep = keep_ids is None or cur in keep_ids
                buf = []
            elif keep:
                s = line.strip()
                if s:
                    buf.append(s)
        if cur is not None and keep:
            seqs[cur] = "".join(buf).upper()
    return seqs


_CODON_GET = CODON_TABLE.get
_CODON_AA_LUT = np.full(64, 88, dtype=np.uint8)
for _tc, _taa in CODON_TABLE.items():
    _CODON_AA_LUT[_CODON_IDX[_tc]] = ord(_taa)
_BASE_LUT_TR = np.full(256, 255, dtype=np.uint8)
for _bi, _bc in enumerate("ACGT"):
    _BASE_LUT_TR[ord(_bc)] = _bi
    _BASE_LUT_TR[ord(_bc.lower())] = _bi


def _translate(cds: str) -> str:
    nc = len(cds) // 3
    if nc <= 0:
        return ""
    raw_b = np.frombuffer(cds.encode("ascii", "replace"), dtype=np.uint8)
    b = _BASE_LUT_TR[raw_b]
    b0 = b[0 : 3 * nc : 3]
    b1 = b[1 : 3 * nc : 3]
    b2 = b[2 : 3 * nc : 3]
    ok = (b0 < 4) & (b1 < 4) & (b2 < 4)
    idx = (b0.astype(np.uint16) << 4) | (b1.astype(np.uint16) << 2) | b2.astype(np.uint16)
    out = np.where(ok, _CODON_AA_LUT[idx & 63], np.uint8(88))
    return out.tobytes().decode("ascii")


@lru_cache(maxsize=40000)
def _build_k4_pos(prot: str) -> dict[str, list[int]]:
    pos: dict[str, list[int]] = {}
    for j in range(len(prot) - 3):
        km = prot[j : j + 4]
        lst = pos.get(km)
        if lst is None:
            pos[km] = [j]
        elif len(lst) < 4:
            lst.append(j)
    return pos


def _best_k4_diag_fast(
    prot_a: str,
    prot_b: str,
    idx_b_pre: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> int | None:
    """Vectorized 20-bit 4-mer diagonal vote (replaces slow Python dict _build_k4_pos)."""
    la, lb = len(prot_a), len(prot_b)
    ua, sa, la_len, pa = _prot_k4_index(prot_a)
    if len(ua) == 0:
        return None
    if idx_b_pre is not None:
        ub, sb, lb_len, pb = idx_b_pre
    else:
        ub, sb, lb_len, pb = _prot_k4_index(prot_b)
    if len(ub) == 0:
        return None
    if len(ua) <= len(ub):
        pos = np.searchsorted(ub, ua)
        ok = np.flatnonzero(pos < len(ub))
        if len(ok) == 0:
            return None
        hi_a = ok[ub[pos[ok]] == ua[ok]]
        if len(hi_a) == 0:
            return None
        hi_b = pos[hi_a]
    else:
        pos = np.searchsorted(ua, ub)
        ok = np.flatnonzero(pos < len(ua))
        if len(ok) == 0:
            return None
        hi_b = ok[ua[pos[ok]] == ub[ok]]
        if len(hi_b) == 0:
            return None
        hi_a = pos[hi_b]
    ra = la_len[hi_a]
    rb = lb_len[hi_b]
    # Fast path for the ~90% common case where both k-mers occur once
    if not ((ra > 1).any() or (rb > 1).any()):
        d_arr = pb[sb[hi_b]] - pa[sa[hi_a]] + la
    else:
        prod = ra * rb
        tot = int(prod.sum())
        if tot == 0:
            return None
        ia_s = np.repeat(sa[hi_a], prod)
        ib_s = np.repeat(sb[hi_b], prod)
        rb_rep = np.repeat(rb, prod)
        offs = np.arange(tot, dtype=np.int32) - np.repeat(np.cumsum(prod) - prod, prod)
        d_arr = pb[ib_s + (offs % rb_rep)] - pa[ia_s + (offs // rb_rep)] + la
    bc = np.bincount(d_arr)
    return int(np.argmax(bc)) - la


def _codon_ks_ka_both(
    cds_a: str,
    prot_a: str,
    cds_b: str,
    prot_b: str,
    min_valid: int = 25,
    pos_b_pre: Any = None,
) -> tuple[float, float, float, int, float, float]:
    """Compute NG86 Ks/Ka, AA identity, valid codons, coverage, AND compressed multi-diff Ks (vectorized NG86)."""
    la, lb = len(prot_a), len(prot_b)
    if la < 25 or lb < 25:
        return 3.0, 1.0, 0.0, 0, 0.0, 3.0
    d = _best_k4_diag_fast(prot_a, prot_b, pos_b_pre)
    if d is None:
        return 3.0, 1.0, 0.0, 0, 0.0, 3.0
    i0 = -d if d < 0 else 0
    j0 = d if d > 0 else 0
    n_cmp = min(la - i0, lb - j0, len(cds_a) // 3 - i0, len(cds_b) // 3 - j0)
    if n_cmp < min_valid:
        return 3.0, 1.0, 0.0, 0, 0.0, 3.0

    ca, aa_a = _cds_codon_codes_aa(cds_a)
    cb, aa_b = _cds_codon_codes_aa(cds_b)
    aas = aa_a[i0 : i0 + n_cmp]
    bbs = aa_b[j0 : j0 + n_cmp]
    cas = ca[i0 : i0 + n_cmp]
    cbs = cb[j0 : j0 + n_cmp]

    mt = aas == bbs
    acc = int(mt.sum())
    if acc < 8 and min_valid >= 20:
        return 3.0, 1.0, 0.0, 0, 0.0, 3.0
    pref = np.empty(n_cmp + 1, dtype=np.int32)
    pref[0] = 0
    np.cumsum(mt, out=pref[1:])
    hi = np.empty(n_cmp, dtype=np.int32)
    lo = np.empty(n_cmp, dtype=np.int32)
    hi[: n_cmp - 5] = pref[5:n_cmp]
    hi[n_cmp - 5 :] = pref[n_cmp]
    lo[:5] = 0
    lo[5:] = pref[1 : n_cmp - 4]
    valid_mask = ((hi - lo) >= 4) & _NG_VALID[cas, cbs]
    nv = int(valid_mask.sum())
    if nv < min_valid:
        return 3.0, 1.0, 0.0, nv, 0.0, 3.0
    ca2 = cas[valid_mask]
    cb2 = cbs[valid_mask]
    St = 0.5 * float(_NG_S[ca2].sum() + _NG_S[cb2].sum())
    Nt = 3.0 * nv - St
    sd = float(_NG_SD[ca2, cb2].sum())
    nd = float(_NG_ND[ca2, cb2].sum())
    osd = float(_NG_OSD[ca2, cb2].sum())
    ps = min(0.74, sd / max(St, 1.0))
    pn = min(0.74, nd / max(Nt, 1.0))
    ops = min(0.74, osd / max(St, 1.0))
    ks = min(4.0, -0.75 * math.log(max(1e-6, 1.0 - (4.0 / 3.0) * ps)))
    ka = min(2.0, -0.75 * math.log(max(1e-6, 1.0 - (4.0 / 3.0) * pn)))
    ks_orth = min(4.0, -0.75 * math.log(max(1e-6, 1.0 - (4.0 / 3.0) * ops)))
    aaid = float(mt[valid_mask].mean())
    cov = nv / max(min(la, lb), 1)
    return round(ks, 4), round(ka, 4), round(aaid, 4), nv, round(cov, 4), round(ks_orth, 4)


def _run_collinear_dp(
    pts: list[tuple[int, int, int, int]] | list[tuple[int, int, int, int, float]],
    min_chain: int,
    max_gap: int,
    gap_pen: float = 0.0,
    diag_pen: float = 0.0,
    min_score_frac: float = 0.65,
) -> list[list[tuple[Any, ...]]]:
    if len(pts) < min_chain:
        return []
    pts.sort()
    n = len(pts)
    has_w = len(pts[0]) == 5
    use_pen = (gap_pen > 0.0) or (diag_pen > 0.0)
    chains: list[list[tuple[Any, ...]]] = []
    for orient in (1, -1):
        dp = [pts[a][4] if has_w else 1.0 for a in range(n)]
        par = [-1] * n
        for a in range(n):
            xa, ya = pts[a][0], pts[a][1]
            wa = pts[a][4] if has_w else 1.0
            best_a = dp[a]
            best_p = -1
            for b in range(a - 1, -1, -1):
                xb, yb = pts[b][0], pts[b][1]
                dx = xa - xb
                if dx > max_gap:
                    break
                if dx <= 0:
                    continue
                dy = (ya - yb) * orient
                if 1 <= dy <= max_gap:
                    if use_pen:
                        cand = dp[b] + wa - gap_pen * (dx + dy - 2) - diag_pen * abs(dx - dy)
                    else:
                        cand = dp[b] + wa
                    if cand > best_a:
                        best_a = cand
                        best_p = b
            dp[a] = best_a
            par[a] = best_p
        used = [False] * n
        min_sc = float(min_chain) * (min_score_frac if use_pen else 1.0)
        for end_idx in sorted(range(n), key=lambda idx: dp[idx], reverse=True):
            if dp[end_idx] < min_sc or used[end_idx]:
                continue
            ch: list[int] = []
            cur = end_idx
            while cur != -1 and not used[cur]:
                ch.append(cur)
                cur = par[cur]
            if len(ch) >= min_chain:
                for idx in ch:
                    used[idx] = True
                chains.append([pts[idx] for idx in ch])
    return chains


_AA_LUT = np.zeros(256, dtype=np.uint32)
for _c_ord in range(65, 91):
    _AA_LUT[_c_ord] = _c_ord - 64
_AA_LUT[ord("*")] = 27


def _build_kmer6_csr(prots: list[str], max_freq: int = 210) -> sparse.csr_matrix:
    """Vectorized 32-bit bit-packed k=6 (step=1) protein k-mer CSR matrix builder."""
    n_genes = len(prots)
    if n_genes == 0:
        return sparse.csr_matrix((0, 0), dtype=np.int32)
    joined = "|".join(prots)
    raw = np.frombuffer(joined.encode("ascii", "replace"), dtype=np.uint8)
    if len(raw) < 6:
        return sparse.csr_matrix((n_genes, 0), dtype=np.int32)
    g_idx = np.cumsum(raw == 124, dtype=np.int32)[:-5]
    arr = _AA_LUT[raw]
    v = (arr[:-5] > 0) & (arr[1:-4] > 0) & (arr[2:-3] > 0) & (arr[3:-2] > 0) & (arr[4:-1] > 0) & (arr[5:] > 0)
    if not np.any(v):
        return sparse.csr_matrix((n_genes, 0), dtype=np.int32)
    km = (
        (arr[:-5][v] << 25)
        | (arr[1:-4][v] << 20)
        | (arr[2:-3][v] << 15)
        | (arr[3:-2][v] << 10)
        | (arr[4:-1][v] << 5)
        | arr[5:][v]
    )
    packed = (km.astype(np.uint64) << 32) | g_idx[v].astype(np.uint64)
    packed.sort()
    uniq = packed[np.concatenate(([True], packed[1:] != packed[:-1]))]
    u_km = uniq >> 32
    u_gi = (uniq & np.uint64(0xFFFFFFFF)).astype(np.int32)
    chg = np.flatnonzero(np.concatenate(([True], u_km[1:] != u_km[:-1], [True])))
    lens = np.diff(chg)
    keep_runs = np.flatnonzero((lens >= 2) & (lens <= max_freq))
    if len(keep_runs) == 0:
        return sparse.csr_matrix((n_genes, 0), dtype=np.int32)
    starts = chg[keep_runs]
    counts = lens[keep_runs]
    n_u_gi = len(u_gi) + 1
    idx_mask = (
        np.bincount(starts, minlength=n_u_gi)
        - np.bincount(starts + counts, minlength=n_u_gi)
    )
    keep_pos = np.cumsum(idx_mask[:-1]) > 0
    rows = u_gi[keep_pos]
    cols = np.repeat(np.arange(len(counts), dtype=np.int32), counts)
    return sparse.csr_matrix((np.ones(len(rows), dtype=np.int32), (rows, cols)), shape=(n_genes, len(counts)))


def _discover_homologs_and_synteny(
    genes_df: pd.DataFrame,
    gids: list[str],
    cds_map: dict[str, str],
    prots: list[str],
    f_km5_pair: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[
    dict[tuple[int, int], tuple[float, float, float, int, float, float]],
    list[tuple[int, int, int, float]],
    dict[int, tuple[int, int]],
    list[tuple[int, int, int]],
    dict[int, tuple[int, int, int]],
]:
    n_genes = len(gids)
    chrs = genes_df["chrom"].astype(str).tolist()
    ords = genes_df["gene_order"].astype(int).tolist()
    plens = np.array([max(len(p), 1) for p in prots], dtype=np.float32)

    chr_map: dict[str, int] = {}
    chr_id = np.array([chr_map.setdefault(c, len(chr_map)) for c in chrs], dtype=np.int32)
    ord_arr = np.array(ords, dtype=np.int32)

    # Assembly-level fragmentation profile (species-agnostic gene-count N50)
    if n_genes > 0:
        chr_counts = np.bincount(chr_id)
        sc_sorted = np.sort(chr_counts)[::-1]
        cs_sc = np.cumsum(sc_sorted)
        scaf_n50_genes = float(sc_sorted[int(np.searchsorted(cs_sc, 0.5 * cs_sc[-1]))])
        is_fragmented = scaf_n50_genes < 450.0
    else:
        chr_counts = np.zeros(0, dtype=np.int64)
        scaf_n50_genes = 0.0
        is_fragmented = False

    # 1. Vectorized sparse k=6 (step=1) homology matrix
    A = _build_kmer6_csr(prots, max_freq=190)
    if A.shape[1] == 0 or n_genes == 0:
        return {}, [], {}, [], {}
    S = A @ A.T
    del A
    S.data[S.data < 3] = 0
    S.eliminate_zeros()

    parent = list(range(n_genes))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    indptr, indices, data = S.indptr, S.indices, S.data
    best_hom_for_gene: dict[int, tuple[int, int]] = {}
    borderline_hom: dict[int, tuple[list[tuple[int, int]], int]] = {}
    hom_deg4 = np.zeros(n_genes, dtype=np.int32)
    hom_burden: dict[int, tuple[int, int, int]] = {}  # i -> (n_hom, n_tan10, n_all_vals4)
    hom_neighbors_4: dict[int, np.ndarray] = {}
    raw_nl_hits: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []
    ssd_candidates: list[tuple[int, int, int]] = []

    for i in range(n_genes):
        s_i, e_i = indptr[i], indptr[i + 1]
        if s_i == e_i:
            continue
        cols_i = indices[s_i:e_i]
        vals_i = data[s_i:e_i]
        m = (cols_i != i) & (vals_i >= 3)
        if not np.any(m):
            continue
        cols_i = cols_i[m]
        vals_i = vals_i[m]

        same_c = chr_id[cols_i] == chr_id[i]
        dists = np.abs(ord_arr[cols_i] - ord_arr[i])
        mx_v = int(vals_i.max())

        hm4 = vals_i >= 4
        if np.any(hm4):
            hc4 = cols_i[hm4]
            n_hom = int(len(hc4))
            n_tan = int(np.sum(same_c[hm4] & (dists[hm4] <= 10)))
            hom_deg4[i] = n_hom
            hom_burden[i] = (n_hom, n_tan, n_hom)
            hom_neighbors_4[i] = hc4

        if mx_v >= 6:
            sc_m = same_c & (vals_i >= 4)
            min_d = int(dists[sc_m].min()) if np.any(sc_m) else 999_999
            best_hom_for_gene[i] = (mx_v, min_d)
        elif mx_v >= 4:
            best_pos = int(np.argmax(vals_i))
            sc_m = same_c & (vals_i >= 4)
            min_d = int(dists[sc_m].min()) if np.any(sc_m) else 999_999
            borderline_hom[i] = ([(int(cols_i[best_pos]), int(vals_i[best_pos]))], min_d)

        for j in cols_i[same_c & (dists <= 3) & (vals_i >= 5)].tolist():
            if i < j:
                union(i, j)

        nl_mask = (~same_c) | (dists > 15)
        if not np.any(nl_mask):
            continue
        nl_cols = cols_i[nl_mask]
        nl_vals = vals_i[nl_mask]
        scores = nl_vals.astype(np.float32) / np.sqrt(plens[i] * plens[nl_cols])
        keep_m = (nl_vals >= 4) | (scores >= 0.015)
        if np.any(keep_m):
            raw_nl_hits.append((i, nl_cols[keep_m], nl_vals[keep_m], scores[keep_m]))

    del S
    for i, (top2, min_d_sc) in borderline_hom.items():
        ok_md = min_d_sc
        found_v = 0
        for j, cnt_v in top2:
            _, _, aa, val, cov, _ = _codon_ks_ka_both(
                cds_map.get(gids[i], ""), prots[i], cds_map.get(gids[j], ""), prots[j], min_valid=15
            )
            if (val >= 18 and aa >= 0.40 and cov >= 0.10) or (val >= 28 and aa >= 0.34):
                found_v = max(found_v, cnt_v)
                if chrs[j] == chrs[i]:
                    ok_md = min(ok_md, abs(ords[j] - ords[i]))
        if found_v > 0:
            best_hom_for_gene[i] = (found_v, ok_md)

    cand_edges: dict[tuple[int, int], int] = {}
    for i, nl_cols, nl_vals, scores in raw_nl_hits:
        order = np.argsort(-scores)
        seen_tclusters: set[int] = set()
        kept_clusters = 0
        for idx_o in order:
            j = int(nl_cols[idx_o])
            cnt = int(nl_vals[idx_o])
            cj = find(j)
            if cj in seen_tclusters:
                continue
            seen_tclusters.add(cj)
            key = (i, j) if i < j else (j, i)
            if key not in cand_edges or cnt > cand_edges[key]:
                cand_edges[key] = cnt
            if kept_clusters < 2 and cnt >= 6 and i < j and len(ssd_candidates) < 1500:
                ssd_candidates.append((i, j, cnt))
            kept_clusters += 1
            if kept_clusters >= 12:
                break

    cluster_cands: dict[tuple[int, int], list[tuple[int, int, int]]] = defaultdict(list)
    for (a, b), c in cand_edges.items():
        ca, cb = find(a), find(b)
        if ca == cb:
            continue
        ckey = (ca, cb) if ca < cb else (cb, ca)
        lst_c = cluster_cands[ckey]
        if len(lst_c) < 2:
            lst_c.append((c, a, b))
            if len(lst_c) == 2 and lst_c[1][0] > lst_c[0][0]:
                lst_c[0], lst_c[1] = lst_c[1], lst_c[0]
        elif c > lst_c[0][0]:
            lst_c[1] = lst_c[0]
            lst_c[0] = (c, a, b)
        elif c > lst_c[1][0]:
            lst_c[1] = (c, a, b)

    by_cp: dict[tuple[str, str], list[tuple[int, int, int, int]]] = defaultdict(list)
    for _, lst_c in cluster_cands.items():
        _, a, b = lst_c[0]
        # Skip tiny scaffolds (< 4 genes) that cannot support any collinear anchor block
        if chr_counts[chr_id[a]] < 4 or chr_counts[chr_id[b]] < 4:
            continue
        if chrs[a] <= chrs[b]:
            by_cp[(chrs[a], chrs[b])].append((ords[a], ords[b], a, b))
        else:
            by_cp[(chrs[b], chrs[a])].append((ords[b], ords[a], b, a))

    cand_collinear: set[tuple[int, int]] = set()
    p1_min_chain = 4
    p1_max_gap = 28 if is_fragmented else 32
    p1_gap_pen = 0.03
    p1_diag_pen = 0.02
    for cp, pts in by_cp.items():
        same_cp = cp[0] == cp[1]
        mc1 = 5 if same_cp else p1_min_chain
        if len(pts) < mc1:
            continue
        mg1 = 30 if same_cp else p1_max_gap
        for ch in _run_collinear_dp(pts, min_chain=mc1, max_gap=mg1, gap_pen=p1_gap_pen, diag_pen=p1_diag_pen):
            for _, _, ga, gb in ch:
                cand_collinear.add((min(ga, gb), max(ga, gb)))
                ca, cb = find(ga), find(gb)
                ckey = (ca, cb) if ca < cb else (cb, ca)
                lst_c = cluster_cands.get(ckey)
                if lst_c and len(lst_c) == 2 and lst_c[1][0] >= 0.60 * lst_c[0][0]:
                    _, a2, b2 = lst_c[1]
                    cand_collinear.add((min(a2, b2), max(a2, b2)))

    verified: dict[tuple[int, int], tuple[float, float, float, int, float, float]] = {}
    ckey_best: dict[tuple[int, int], tuple[float, int, int]] = {}
    for a, b in cand_collinear:
        ks, ka, aaid, valid, cov, ks_orth = _codon_ks_ka_both(
            cds_map.get(gids[a], ""), prots[a], cds_map.get(gids[b], ""), prots[b], min_valid=24
        )
        if (valid >= 26 and aaid >= 0.45 and cov >= 0.13) or (valid >= 40 and aaid >= 0.56 and cov >= 0.09):
            verified[(a, b)] = (ks, ka, aaid, valid, cov, ks_orth)
            ca, cb = find(a), find(b)
            ckey = (ca, cb) if ca < cb else (cb, ca)
            # Prefer lower Ks (with AA identity tie-break) over raw length*aaid inside tandem clusters
            q_score = -float(ks) + 0.20 * float(aaid)
            prev = ckey_best.get(ckey)
            if prev is None or q_score > prev[0]:
                ckey_best[ckey] = (q_score, a, b)

    by_cp2: dict[tuple[str, str], list[tuple[int, int, int, int, float]]] = defaultdict(list)
    for _, (_, a, b) in ckey_best.items():
        st = verified[(a, b)]
        w = 1.0 + 0.002 * min(st[3] * st[2], 250.0)
        if chrs[a] <= chrs[b]:
            by_cp2[(chrs[a], chrs[b])].append((ords[a], ords[b], a, b, w))
        else:
            by_cp2[(chrs[b], chrs[a])].append((ords[b], ords[a], b, a, w))

    final_anchors: list[tuple[int, int, int, float]] = []
    anchor_set: set[tuple[int, int]] = set()
    bid = 0
    p2_min_chain = 4
    for cp, pts in by_cp2.items():
        same_cp = cp[0] == cp[1]
        mc2 = 5 if same_cp else p2_min_chain
        chains = _run_collinear_dp(pts, min_chain=mc2, max_gap=p1_max_gap, gap_pen=p1_gap_pen, diag_pen=p1_diag_pen)
        for ch in sorted(chains, key=len, reverse=True):
            kept = [x for x in ch if (min(x[2], x[3]), max(x[2], x[3])) not in anchor_set]
            n_k = len(kept)
            if n_k < mc2:
                continue
            kept.sort()
            sx = kept[-1][0] - kept[0][0] + 1
            sy = max(x[1] for x in kept) - min(x[1] for x in kept) + 1
            dens = n_k / math.sqrt(sx * sy)
            v_stats = [verified[(min(x[2], x[3]), max(x[2], x[3]))] for x in kept]
            mean_aa = sum(st[2] for st in v_stats) / n_k
            mean_val = sum(st[3] for st in v_stats) / n_k
            ks_arr_b = np.array([st[0] for st in v_stats], dtype=float)
            std_log_ks = float(np.std(np.log1p(np.clip(ks_arr_b, 0.0, 4.0))))

            if same_cp:
                min_od = min(abs(x[0] - x[1]) for x in kept)
                if n_k < 9:
                    if not (n_k >= 5 and min_od >= 20 and dens >= 0.19 and mean_aa >= 0.58 and std_log_ks <= 0.58):
                        continue
            elif n_k == 4:
                max_step = max(
                    max(kept[t + 1][0] - kept[t][0], abs(kept[t + 1][1] - kept[t][1]))
                    for t in range(n_k - 1)
                )
                if is_fragmented:
                    if not (max_step <= 22 and dens >= 0.24 and mean_aa >= 0.56 and mean_val >= 38.0 and std_log_ks <= 0.54):
                        continue
                else:
                    if not (max_step <= 18 and dens >= 0.27 and mean_aa >= 0.60 and mean_val >= 48.0 and std_log_ks <= 0.46):
                        continue
            elif n_k == 5:
                if is_fragmented:
                    if not (dens >= 0.16 and mean_aa >= 0.54 and std_log_ks <= 0.62):
                        continue
                else:
                    if not (dens >= 0.17 and mean_aa >= 0.56 and mean_val >= 38.0 and std_log_ks <= 0.62):
                        continue
            elif n_k < 8 and (dens < 0.12 or mean_aa < 0.55):
                continue

            if dens < 0.10:
                continue
            deg_cap = 110.0 if n_k < 8 else 140.0
            if float(np.median([max(int(hom_deg4[x[2]]), int(hom_deg4[x[3]])) for x in kept])) > deg_cap:
                continue
            bid += 1
            for x in kept:
                ga, gb = x[2], x[3]
                key = (min(ga, gb), max(ga, gb))
                anchor_set.add(key)
                final_anchors.append((key[0], key[1], bid, verified[key][0]))

    # Local gap-fill rescue inside verified blocks (4-mer pre-screen catches divergent k6=0..2 pairs)
    if final_anchors:
        chr_ord_genes: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for i in range(n_genes):
            chr_ord_genes[chrs[i]].append((ords[i], i))
        for c_lst in chr_ord_genes.values():
            c_lst.sort()

        blk_pts_map: dict[int, list[tuple[int, int, int, int]]] = defaultdict(list)
        for ga, gb, b_id, _ in final_anchors:
            if chrs[ga] <= chrs[gb]:
                blk_pts_map[b_id].append((ords[ga], ords[gb], ga, gb))
            else:
                blk_pts_map[b_id].append((ords[gb], ords[ga], gb, ga))

        rescued: list[tuple[int, int, int, float]] = []
        km4_gap: dict[int, np.ndarray] = {}
        gap_pos_cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        chr_ord_only: dict[str, list[int]] = {c: [x[0] for x in lst] for c, lst in chr_ord_genes.items()}
        gap_pair_checked: set[tuple[int, int]] = set()

        def _rescue_window(
            b_id: int,
            blk_med_ks: float,
            lst_a: list[tuple[int, int]],
            lst_b: list[tuple[int, int]],
            ia_s: int,
            ia_e: int,
            ib_s: int,
            ib_e: int,
            used_tc_a: set[int],
            used_tc_b: set[int],
            min_k4: int = 5,
            check_ks_band: bool = False,
            ks_band: float = 0.80,
            min_aa: float = 0.48,
            min_val: int = 32,
            min_cov: float = 0.14,
            max_area: int = 120,
            diag_ref: tuple[int, int, int] | None = None,
            max_offdiag: int = 999_999,
            use_ks_score: bool = False,
        ) -> None:
            if (ia_e - ia_s) <= 0 or (ib_e - ib_s) <= 0 or (ia_e - ia_s) * (ib_e - ib_s) > max_area:
                return
            for oa_v, ga in lst_a[ia_s:ia_e]:
                if find(ga) in used_tc_a:
                    continue
                pa_s = prots[ga]
                if len(pa_s) < 30:
                    continue
                km_a4 = km4_gap.get(ga)
                if km_a4 is None:
                    pi_a = _prot_k4_index(pa_s)
                    gap_pos_cache[ga] = pi_a
                    km_a4 = pi_a[0]
                    km4_gap[ga] = km_a4
                if len(km_a4) < min_k4:
                    continue
                best_gb = -1
                best_stats = None
                for ob_v, gb in lst_b[ib_s:ib_e]:
                    if ga == gb or find(gb) in used_tc_b:
                        continue
                    if diag_ref is not None:
                        dx_r = oa_v - diag_ref[0]
                        dy_r = (ob_v - diag_ref[1]) * diag_ref[2]
                        if abs(dy_r - dx_r) > max_offdiag:
                            continue
                    key = (min(ga, gb), max(ga, gb))
                    if key in anchor_set:
                        continue
                    pb_s = prots[gb]
                    if len(pb_s) < 30:
                        continue
                    km_b4 = km4_gap.get(gb)
                    if km_b4 is None:
                        pi_b = _prot_k4_index(pb_s)
                        gap_pos_cache[gb] = pi_b
                        km_b4 = pi_b[0]
                        km4_gap[gb] = km_b4
                    if len(km_b4) < min_k4:
                        continue
                    if key in gap_pair_checked:
                        v_prev = verified.get(key)
                        if v_prev is None:
                            continue
                        ks, ka, aaid, valid, cov, ks_orth = v_prev
                    else:
                        pos_k = np.searchsorted(km_b4, km_a4)
                        ok_k = pos_k < len(km_b4)
                        if int(np.count_nonzero(km_b4[pos_k[ok_k]] == km_a4[ok_k])) < min_k4:
                            continue
                        gap_pair_checked.add(key)
                        v_prev = verified.get(key)
                        if v_prev is None:
                            ks, ka, aaid, valid, cov, ks_orth = _codon_ks_ka_both(
                                cds_map.get(gids[ga], ""), pa_s, cds_map.get(gids[gb], ""), pb_s,
                                min_valid=max(20, min_val - 2), pos_b_pre=gap_pos_cache.get(gb),
                            )
                            if valid >= 22 and aaid >= 0.42 and cov >= 0.11:
                                verified[key] = (ks, ka, aaid, valid, cov, ks_orth)
                        else:
                            ks, ka, aaid, valid, cov, ks_orth = v_prev
                    if valid >= min_val and aaid >= min_aa and cov >= min_cov:
                        if check_ks_band and blk_med_ks > 0.0:
                            if abs(math.log((ks + 0.15) / (blk_med_ks + 0.15))) > ks_band:
                                continue
                        sc = (-ks + 0.20 * aaid) if use_ks_score else (valid * aaid)
                        if best_stats is None or sc > best_stats[0]:
                            best_gb = gb
                            best_stats = (sc, ks, ka, aaid, valid, cov, ks_orth)
                if best_gb != -1 and best_stats is not None:
                    key = (min(ga, best_gb), max(ga, best_gb))
                    anchor_set.add(key)
                    used_tc_a.add(find(ga))
                    used_tc_b.add(find(best_gb))
                    verified[key] = best_stats[1:]
                    rescued.append((key[0], key[1], b_id, best_stats[1]))

        for b_id, pts_b in blk_pts_map.items():
            if len(pts_b) < 4:
                continue
            pts_b.sort()
            orient = 1 if pts_b[-1][1] >= pts_b[0][1] else -1
            ca_name = chrs[pts_b[0][2]]
            cb_name = chrs[pts_b[0][3]]
            lst_a = chr_ord_genes[ca_name]
            lst_b = chr_ord_genes[cb_name]
            ords_a_list = chr_ord_only[ca_name]
            ords_b_list = chr_ord_only[cb_name]
            used_tc_a = {find(x[2]) for x in pts_b}
            used_tc_b = {find(x[3]) for x in pts_b}
            blk_med_ks = float(np.median([verified[(min(x[2], x[3]), max(x[2], x[3]))][0] for x in pts_b]))

            # Internal gap-fill rescue (slightly wider for missed divergent anchors, Ks-checked on large gaps)
            for idx in range(len(pts_b) - 1):
                x1, y1, _, _ = pts_b[idx]
                x2, y2, _, _ = pts_b[idx + 1]
                dx = x2 - x1
                dy = (y2 - y1) * orient
                if not (2 <= dx <= 34 and 2 <= dy <= 34):
                    continue
                ylo, yhi = (y1, y2) if orient == 1 else (y2, y1)
                ia_s = bisect.bisect_right(ords_a_list, x1)
                ia_e = bisect.bisect_left(ords_a_list, x2)
                ib_s = bisect.bisect_right(ords_b_list, ylo)
                ib_e = bisect.bisect_left(ords_b_list, yhi)
                is_wide = dx > 28 or dy > 28
                _rescue_window(
                    b_id, blk_med_ks, lst_a, lst_b, ia_s, ia_e, ib_s, ib_e, used_tc_a, used_tc_b,
                    min_k4=4, check_ks_band=is_wide, ks_band=0.90, min_aa=0.50 if is_wide else 0.48,
                    min_val=34 if is_wide else 32, min_cov=0.14, max_area=180 if is_wide else 130,
                    use_ks_score=True,
                )
                # Tight diagonal-band divergent-anchor rescue (k4 >= 3, Ks-consistent) inside verified blocks
                if dx <= 24 and dy <= 24:
                    _rescue_window(
                        b_id, blk_med_ks, lst_a, lst_b, ia_s, ia_e, ib_s, ib_e, used_tc_a, used_tc_b,
                        min_k4=3, check_ks_band=True, ks_band=0.65, min_aa=0.44,
                        min_val=24, min_cov=0.12, max_area=160,
                        diag_ref=(x1, y1, orient), max_offdiag=10, use_ks_score=True,
                    )

            # High-precision flanking block extension (left & right +-12 genes, Ks-consistent)
            flank = 12
            x0, y0, _, _ = pts_b[0]
            xL, yL, _, _ = pts_b[-1]
            ia_s0 = bisect.bisect_left(ords_a_list, x0 - flank)
            ia_e0 = bisect.bisect_left(ords_a_list, x0)
            if orient == 1:
                ib_s0 = bisect.bisect_left(ords_b_list, y0 - flank)
                ib_e0 = bisect.bisect_left(ords_b_list, y0)
            else:
                ib_s0 = bisect.bisect_right(ords_b_list, y0)
                ib_e0 = bisect.bisect_right(ords_b_list, y0 + flank)
            _rescue_window(
                b_id, blk_med_ks, lst_a, lst_b, ia_s0, ia_e0, ib_s0, ib_e0, used_tc_a, used_tc_b,
                min_k4=6, check_ks_band=True, ks_band=0.75, min_aa=0.50, min_val=34, min_cov=0.14,
            )

            ia_s1 = bisect.bisect_right(ords_a_list, xL)
            ia_e1 = bisect.bisect_right(ords_a_list, xL + flank)
            if orient == 1:
                ib_s1 = bisect.bisect_right(ords_b_list, yL)
                ib_e1 = bisect.bisect_right(ords_b_list, yL + flank)
            else:
                ib_s1 = bisect.bisect_left(ords_b_list, yL - flank)
                ib_e1 = bisect.bisect_left(ords_b_list, yL)
            _rescue_window(
                b_id, blk_med_ks, lst_a, lst_b, ia_s1, ia_e1, ib_s1, ib_e1, used_tc_a, used_tc_b,
                min_k4=6, check_ks_band=True, ks_band=0.75, min_aa=0.50, min_val=34, min_cov=0.14,
            )
        final_anchors.extend(rescued)

    # Finalize SSD burden features using actual discovered anchor neighbors
    wgd_adj: dict[int, set[int]] = defaultdict(set)
    for ia, ib, _, _ in final_anchors:
        wgd_adj[ia].add(ib)
        wgd_adj[ib].add(ia)
    final_burden: dict[int, tuple[int, int, int]] = {}
    for i, (n_hom, n_tan, _) in hom_burden.items():
        hc = hom_neighbors_4.get(i)
        if hc is not None:
            wa = wgd_adj.get(i, set())
            n_ssd = sum(1 for j in hc.tolist() if j not in wa)
        else:
            n_ssd = n_hom
        final_burden[i] = (n_hom, n_tan, n_ssd)

    return verified, final_anchors, best_hom_for_gene, ssd_candidates, final_burden


def _encode_kmer_pairs(prots: list[str], k: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized 5-bit-per-AA k-mer encoder (k=4 or 5) returning deduplicated (km, gene_idx) sorted by km."""
    if not prots:
        return np.zeros(0, dtype=np.uint32), np.zeros(0, dtype=np.int32)
    joined = "|".join(prots)
    raw = np.frombuffer(joined.encode("ascii", "replace"), dtype=np.uint8)
    if len(raw) < k:
        return np.zeros(0, dtype=np.uint32), np.zeros(0, dtype=np.int32)
    g_idx = np.cumsum(raw == 124, dtype=np.int32)[: -(k - 1)]
    arr = _AA_LUT[raw]
    m = len(arr) - k + 1
    v = arr[:m] > 0
    for t in range(1, k):
        v &= arr[t : m + t] > 0
    if not np.any(v):
        return np.zeros(0, dtype=np.uint32), np.zeros(0, dtype=np.int32)
    km = arr[:m][v].astype(np.uint32)
    for t in range(1, k):
        km = (km << 5) | arr[t : m + t][v].astype(np.uint32)
    packed = (km.astype(np.uint64) << 32) | g_idx[v].astype(np.uint64)
    packed.sort()
    uniq = packed[np.concatenate(([True], packed[1:] != packed[:-1]))]
    return (uniq >> 32).astype(np.uint32), (uniq & np.uint64(0xFFFFFFFF)).astype(np.int32)


def _fast_rbh_pairs(
    cds_a: dict[str, str],
    cds_b: dict[str, str],
    k: int = 5,
    min_cnt: int = 4,
    max_freq: int = 45,
    prots_a: dict[str, str] | None = None,
    prots_b: dict[str, str] | None = None,
) -> list[tuple[str, str, str, str, int]]:
    ids_a = list(cds_a.keys())
    ids_b = list(cds_b.keys())
    if not ids_a or not ids_b:
        return []
    pa = [prots_a[g] if prots_a is not None else _translate(cds_a[g]) for g in ids_a]
    pb = [prots_b[g] if prots_b is not None else _translate(cds_b[g]) for g in ids_b]
    q_km, q_gi = _encode_kmer_pairs(pa, k=k)
    best_b_for_a, best_a_for_b = _panel_km5_match(
        q_km, q_gi, pb, min_cnt=min_cnt, max_freq=max_freq, k=k
    )
    rbh = [
        (ids_a[i], ids_b[j], pa[i], pb[j], cnt)
        for i, (j, cnt) in best_b_for_a.items()
        if best_a_for_b.get(j, (-1, 0))[0] == i
    ]
    rbh.sort(key=lambda x: x[4], reverse=True)
    return rbh


def _encode_km5_pairs(prots: list[str]) -> tuple[np.ndarray, np.ndarray]:
    return _encode_kmer_pairs(prots, k=5)


def _build_panel_kmer_index(
    p_prots: list[str],
    max_freq: int = 45,
    k: int = 5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None] | None:
    """Pre-encode a reference protein panel once for reuse across RBH, triplets, and dosage features."""
    p_km, p_pj = _encode_kmer_pairs(p_prots, k=k)
    if len(p_km) == 0:
        return None
    chg = np.flatnonzero(np.concatenate(([True], p_km[1:] != p_km[:-1], [True])))
    lens = np.diff(chg)
    ok_r = lens <= max_freq
    if not ok_r.any():
        return None
    u_pkm = p_km[chg[:-1]][ok_r]
    p_st = chg[:-1][ok_r]
    p_len = lens[ok_r]
    bits: np.ndarray | None = None
    if k == 5:
        bits = np.zeros(1 << 20, dtype=np.uint32)
        np.bitwise_or.at(bits, u_pkm >> 5, np.uint32(1) << (u_pkm & 31))
    elif k == 4:
        bits = np.zeros(1 << 15, dtype=np.uint32)
        np.bitwise_or.at(bits, u_pkm >> 5, np.uint32(1) << (u_pkm & 31))
    return u_pkm, p_st, p_len, p_pj, bits


def _panel_km5_match(
    q_km: np.ndarray,
    q_gi: np.ndarray,
    p_prots: list[str],
    min_cnt: int = 4,
    max_freq: int = 45,
    return_unambig_q: bool = False,
    k: int = 5,
    panel_idx_pre: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None] | None = None,
) -> tuple[Any, ...]:
    """Match pre-encoded query k-mers against a reference protein panel via bitset pre-filter + searchsorted."""
    if len(q_km) == 0:
        return ({}, {}, set()) if return_unambig_q else ({}, {})
    pidx = panel_idx_pre if panel_idx_pre is not None else _build_panel_kmer_index(p_prots, max_freq=max_freq, k=k)
    if pidx is None:
        return ({}, {}, set()) if return_unambig_q else ({}, {})
    u_pkm, p_st, p_len, p_pj, bits = pidx

    if bits is not None:
        in_p = (bits[q_km >> 5] & (np.uint32(1) << (q_km & 31))) != 0
        if not in_p.any():
            return ({}, {}, set()) if return_unambig_q else ({}, {})
        q_km_f = q_km[in_p]
        q_gi_f = q_gi[in_p]
    else:
        q_km_f = q_km
        q_gi_f = q_gi

    pos = np.searchsorted(u_pkm, q_km_f)
    valid = pos < len(u_pkm)
    hit_m = np.zeros(len(q_km_f), dtype=bool)
    hit_m[valid] = u_pkm[pos[valid]] == q_km_f[valid]
    if not np.any(hit_m):
        return ({}, {}, set()) if return_unambig_q else ({}, {})
    hq_gi = q_gi_f[hit_m]
    h_pos = pos[hit_m]
    rep_len = p_len[h_pos]
    tot = int(rep_len.sum())
    if tot == 0:
        return ({}, {}, set()) if return_unambig_q else ({}, {})
    exp_q = np.repeat(hq_gi, rep_len)
    starts_exp = np.repeat(p_st[h_pos], rep_len)
    offs = np.arange(tot, dtype=np.int32) - np.repeat(np.cumsum(rep_len) - rep_len, rep_len)
    exp_p = p_pj[starts_exp + offs]

    pair_pack = (exp_q.astype(np.uint64) << 32) | exp_p.astype(np.uint64)
    pair_pack.sort()
    pchg = np.flatnonzero(np.concatenate(([True], pair_pack[1:] != pair_pack[:-1], [True])))
    pcnt = np.diff(pchg)
    kmask = pcnt >= min_cnt
    if not np.any(kmask):
        return ({}, {}, set()) if return_unambig_q else ({}, {})
    u_pairs = pair_pack[pchg[:-1]][kmask]
    u_cnt = pcnt[kmask]
    uq = (u_pairs >> 32).astype(np.int32)
    up = (u_pairs & np.uint64(0xFFFFFFFF)).astype(np.int32)

    order_q = np.lexsort((up, -u_cnt, uq))
    uq_s, up_s, uc_s = uq[order_q], up[order_q], u_cnt[order_q]
    first_q = np.concatenate(([True], uq_s[1:] != uq_s[:-1]))
    bq, bp, bc = uq_s[first_q], up_s[first_q], uc_s[first_q]
    best_p_for_q = {int(q): (int(p), int(c)) for q, p, c in zip(bq, bp, bc)}

    order_p = np.lexsort((bq, -bc, bp))
    bq_p, bp_p, bc_p = bq[order_p], bp[order_p], bc[order_p]
    first_p = np.concatenate(([True], bp_p[1:] != bp_p[:-1]))
    best_q_for_p = {int(p): (int(q), int(c)) for q, p, c in zip(bq_p[first_p], bp_p[first_p], bc_p[first_p])}
    if not return_unambig_q:
        return best_p_for_q, best_q_for_p
    idx_fq = np.flatnonzero(first_q)
    nxt = np.minimum(idx_fq + 1, len(uq_s) - 1)
    has_2nd = (idx_fq + 1 < len(uq_s)) & (uq_s[nxt] == bq)
    c2_q = np.where(has_2nd, uc_s[nxt], 0)
    idx_fp = np.flatnonzero(first_p)
    nxt_p = np.minimum(idx_fp + 1, len(bp_p) - 1)
    has_2nd_p = (idx_fp + 1 < len(bp_p)) & (bp_p[nxt_p] == bp_p[first_p])
    c2_p_arr = np.where(has_2nd_p, bc_p[nxt_p], 0)
    un_p = set(bp_p[first_p][bc_p[first_p] >= 1.20 * np.maximum(c2_p_arr, 1)].tolist())
    un_q = {int(q) for q, p, c1, c2 in zip(bq, bp, bc, c2_q) if c1 >= 1.20 * max(int(c2), 1) and int(p) in un_p}
    return best_p_for_q, best_q_for_p, un_q


def _dual_focal_rbh(
    te_cds: dict[str, str],
    te_prots: dict[str, str],
    sis_cds: dict[str, str],
    sis_prots: dict[str, str],
    out_cds: dict[str, str],
    out_prots: dict[str, str],
    k: int = 5,
    min_cnt: int = 4,
    max_freq: int = 45,
    q_km_pre: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[
    list[tuple[str, str, str, str, int]],
    list[tuple[str, str, str, str, int]],
    set[str],
    tuple[Any, ...] | None,
    tuple[Any, ...] | None,
    list[str],
    list[str],
]:
    """Vectorized single-pass k=5 extraction on focal genome against both sister and outgroup panels."""
    ids_f = list(te_cds.keys())
    ids_s = list(sis_cds.keys())
    ids_o = list(out_cds.keys())
    f_list = [te_prots[g] for g in ids_f]
    s_list = [sis_prots[g] for g in ids_s]
    o_list = [out_prots[g] for g in ids_o]

    q_km, q_gi = q_km_pre if q_km_pre is not None else _encode_km5_pairs(f_list)
    fs_pidx = _build_panel_kmer_index(s_list, max_freq=max_freq, k=k)
    fo_pidx = _build_panel_kmer_index(o_list, max_freq=max_freq, k=k)
    best_s_for_f, best_f_for_s, un_fs_idx = _panel_km5_match(
        q_km, q_gi, s_list, min_cnt=min_cnt, max_freq=max_freq, return_unambig_q=True, k=k, panel_idx_pre=fs_pidx
    )
    best_o_for_f, best_f_for_o = _panel_km5_match(
        q_km, q_gi, o_list, min_cnt=min_cnt, max_freq=max_freq, k=k, panel_idx_pre=fo_pidx
    )

    rbh_fs = [
        (ids_f[i], ids_s[j], f_list[i], s_list[j], cnt)
        for i, (j, cnt) in best_s_for_f.items()
        if best_f_for_s.get(j, (-1, 0))[0] == i
    ]
    un_fs_gids = {ids_f[i] for i in un_fs_idx}
    rbh_fo = [
        (ids_f[i], ids_o[j], f_list[i], o_list[j], cnt)
        for i, (j, cnt) in best_o_for_f.items()
        if best_f_for_o.get(j, (-1, 0))[0] == i
    ]
    rbh_fs.sort(key=lambda x: x[4], reverse=True)
    rbh_fo.sort(key=lambda x: x[4], reverse=True)
    return rbh_fs, rbh_fo, un_fs_gids, fs_pidx, fo_pidx, ids_s, ids_o


def _kde_mode(vals: list[float]) -> float:
    if len(vals) < 10:
        return 1.2
    arr = np.array(vals, dtype=float)
    grid = np.linspace(0.05, min(3.0, float(np.quantile(arr, 0.95)) + 0.1), 250)
    bw = max(0.08, 0.25 * float(np.std(arr)) * (len(arr) ** -0.2))
    dens = np.mean(np.exp(-0.5 * ((grid[:, None] - arr[None, :]) / bw) ** 2), axis=1)
    return round(float(grid[int(np.argmax(dens))]), 4)


def _ortholog_ks_stats_from_rbh(
    rbh: list[tuple[str, str, str, str, int]],
    cds_a: dict[str, str],
    cds_b: dict[str, str],
    max_pairs: int = 400,
    pair_cache: dict[tuple[str, str], tuple[float, float, float, int, float, float]] | None = None,
) -> dict[str, Any]:
    """Return NG86 & compressed-ortholog KDE modes, saturation fraction, strict-quantile Ks, and median Ka."""
    ng_vals: list[float] = []
    ng_strict: list[float] = []
    strict_pairs: list[tuple[str, str]] = []
    orth_vals: list[float] = []
    ka_vals: list[float] = []
    n_sat_ng = 0
    n_tot_ng = 0
    for ga, gb, pa, pb, _ in rbh[:max_pairs]:
        ckey = (ga, gb)
        res = pair_cache.get(ckey) if pair_cache is not None else None
        if res is None:
            res = _codon_ks_ka_both(cds_a[ga], pa, cds_b[gb], pb, min_valid=25)
            if pair_cache is not None:
                pair_cache[ckey] = res
        ks_ng, ka_ng, aaid, valid, cov, ks_orth = res
        if valid >= 25 and aaid >= 0.40:
            ka_vals.append(ka_ng)
            if valid >= 30 and aaid >= 0.48 and cov >= 0.25 and ks_ng >= 0.03:
                ng_strict.append(ks_ng)
                strict_pairs.append((ga, gb))
            if ks_ng >= 0.03:
                n_tot_ng += 1
                if ks_ng >= 3.15:
                    n_sat_ng += 1
                else:
                    ng_vals.append(ks_ng)
            if 0.03 <= ks_orth <= 3.15:
                orth_vals.append(ks_orth)

    sat_frac = n_sat_ng / max(n_tot_ng, 1)
    return {
        "ng_mode": _kde_mode(ng_vals),
        "orth_mode": _kde_mode(orth_vals),
        "ng_strict": ng_strict,
        "strict_pairs": strict_pairs,
        "orth_vals": orth_vals,
        "ka_med": float(np.median(ka_vals)) if ka_vals else 0.15,
        "n_ng": len(ng_vals),
        "n_orth": len(orth_vals),
        "n_ka": len(ka_vals),
        "sat_frac": sat_frac,
    }


def _calibrate_focal_rate_symmetric(
    d_focal: float,
    ks_fs: float,
    t_sis: float,
    sat_fs: float,
    sat_fo: float,
    sat_so: float,
    counts_ok: bool,
    alpha_ka_deep: float | None,
    n_ka_triplets: int = 0,
    asym_sat: bool | None = None,
) -> tuple[float, float, bool]:
    """Apply symmetric bi-directional 3-way RBH Ka branch-share calibration and slow_bracket guard.

    Returns (d_focal_adj, r_focal_adj, slow_bracket).
    """
    if asym_sat is None:
        asym_sat = sat_so >= 0.50 and sat_so > sat_fo + 0.10

    if alpha_ka_deep is not None and n_ka_triplets >= 20 and ks_fs > 0.0:
        d_focal_ka = alpha_ka_deep * ks_fs
        # Symmetric saturation guard: trust Ka branch share when focal is fast (alpha_ka >= 0.60)
        # and Ks triangulation underestimates d_focal, or on severe collapse (TOPOLOGY_INVERSION).
        # Avoid downward pull-down from weak/noisy asym_sat on non-saturated lineages so true
        # LINEAGE_SPECIFIC_WGD events are not pushed across the sister-divergence boundary.
        if (alpha_ka_deep >= 0.60 and d_focal < 0.85 * d_focal_ka) or d_focal < 0.65 * d_focal_ka:
            d_focal = d_focal_ka
        elif (t_sis >= 100.0 or asym_sat) and (d_focal < 0.85 * d_focal_ka or d_focal > 1.25 * d_focal_ka):
            d_focal = 0.45 * d_focal + 0.55 * d_focal_ka
        elif asym_sat and n_ka_triplets >= 30:
            d_focal = 0.35 * d_focal + 0.65 * d_focal_ka

    r_focal = float(np.clip(d_focal / max(t_sis, 1.0), 0.0016, 0.018))

    # Only invoke unsaturated quantile/triplet slow-clock calibration when F-S & F-O are both unsaturated
    # while fast S-O shows substantial saturation or sparse pairs, and never when alpha_ka >= 0.55.
    slow_bracket = (
        sat_fs < 0.35
        and sat_fo < 0.42
        and (sat_so >= 0.35 or not counts_ok)
        and (alpha_ka_deep is None or alpha_ka_deep < 0.55)
    )
    return d_focal, r_focal, slow_bracket


def _estimate_rates(
    te_cds: dict[str, str],
    sis_cds: dict[str, str],
    out_cds: dict[str, str],
    ctx: dict[str, Any],
    te_prots: dict[str, str] | None = None,
    q_km_pre: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Triangulate terminal focal rate & pre-speciation rates with unsaturated lower-quantile & triplet calibration."""
    if te_prots is None:
        te_prots = {g: _translate(s) for g, s in te_cds.items()}
    sis_prots = {g: _translate(s) for g, s in sis_cds.items()}
    out_prots = {g: _translate(s) for g, s in out_cds.items()}

    rbh_fs, rbh_fo, un_fs_gids, fs_pidx, fo_pidx, sis_ids, out_ids = _dual_focal_rbh(
        te_cds, te_prots, sis_cds, sis_prots, out_cds, out_prots, 5, 4, 45, q_km_pre=q_km_pre
    )
    if len(rbh_fs) < 50:
        rbh_fs4 = _fast_rbh_pairs(te_cds, sis_cds, 4, 6, 35, te_prots, sis_prots)
        if len(rbh_fs4) > len(rbh_fs):
            rbh_fs = rbh_fs4
            un_fs_gids = set()
    if len(rbh_fo) < 50:
        rbh_fo4 = _fast_rbh_pairs(te_cds, out_cds, 4, 6, 35, te_prots, out_prots)
        if len(rbh_fo4) > len(rbh_fo):
            rbh_fo = rbh_fo4
    rbh_so = _fast_rbh_pairs(sis_cds, out_cds, 5, 4, 45, sis_prots, out_prots)
    if len(rbh_so) < 120:
        rbh_so4 = _fast_rbh_pairs(sis_cds, out_cds, 4, 5, 40, sis_prots, out_prots)
        if len(rbh_so4) > len(rbh_so):
            rbh_so = rbh_so4

    fs_cache: dict[tuple[str, str], tuple[float, float, float, int, float, float]] = {}
    fo_cache: dict[tuple[str, str], tuple[float, float, float, int, float, float]] = {}
    so_cache: dict[tuple[str, str], tuple[float, float, float, int, float, float]] = {}
    st_fs = _ortholog_ks_stats_from_rbh(rbh_fs, te_cds, sis_cds, pair_cache=fs_cache)
    st_fo = _ortholog_ks_stats_from_rbh(rbh_fo, te_cds, out_cds, pair_cache=fo_cache)
    st_so = _ortholog_ks_stats_from_rbh(rbh_so, sis_cds, out_cds, pair_cache=so_cache)

    t_sis = float(ctx["sister_divergence_mya"]["median"])
    t_out = float(ctx["outgroup_divergence_mya"]["median"])

    use_ng = (
        st_fs["sat_frac"] < 0.48
        and st_fo["sat_frac"] < 0.56
        and st_so["sat_frac"] < 0.66
        and st_fs["n_ng"] >= 20
        and st_fo["n_ng"] >= 20
        and st_so["n_ng"] >= 20
    )
    key = "ng_mode" if use_ng else "orth_mode"
    nkey = "n_ng" if use_ng else "n_orth"

    ks_fs, ks_fo, ks_so = st_fs[key], st_fo[key], st_so[key]
    n_fs, n_fo, n_so = st_fs[nkey], st_fo[nkey], st_so[nkey]

    d_focal = 0.5 * (ks_fs + ks_fo - ks_so)
    counts_ok = n_fs >= 15 and n_fo >= 15 and n_so >= 15
    tri_ok = counts_ok and 0.012 < d_focal <= ks_fs * 1.15
    if use_ng and t_sis < 25.0:
        df_floor = max(d_focal, 0.42 * ks_fs) if counts_ok else 0.5 * ks_fs
        d_focal = 0.62 * min(df_floor, ks_fs * 1.15) + 0.38 * (0.5 * ks_fs)
    elif not tri_ok:
        if counts_ok and d_focal <= 0.012:
            d_focal = 0.25 * ks_fs
        else:
            d_focal = 0.5 * ks_fs

    # For sisters >= 45 Mya OR symmetric asymmetric S-O / F-O saturation, Ks triangulation biases d_focal;
    # cross-check relative branch ratio using unsaturated Ka on strict 3-way RBH ortholog triplets.
    alpha_ka_deep: float | None = None
    n_ka_triplets = 0
    asym_sat = st_so["sat_frac"] >= 0.50 and st_so["sat_frac"] > st_fo["sat_frac"] + 0.10
    asym_sat_scan = (
        abs(st_fo["sat_frac"] - st_so["sat_frac"]) >= 0.08
        or max(st_fo["sat_frac"], st_so["sat_frac"]) >= 0.40
    )
    if (t_sis >= 45.0 or asym_sat_scan) and counts_ok:
        fs_m3 = {a: (b, pa, pb) for a, b, pa, pb, _ in rbh_fs}
        fo_m3 = {a: (c, pa, pc) for a, c, pa, pc, _ in rbh_fo}
        so_s3 = {(b, c) for b, c, _, _, _ in rbh_so}
        trips3 = [
            (a, fs_m3[a][0], fo_m3[a][0], fs_m3[a][1], fs_m3[a][2], fo_m3[a][2])
            for a in fs_m3
            if a in fo_m3 and (fs_m3[a][0], fo_m3[a][0]) in so_s3
        ]
        # Ultra-ancient fallback (e.g. basal angiosperms / mosses): add k=4 RBH triplets if sparse
        if len(trips3) < 25:
            rfs4 = _fast_rbh_pairs(te_cds, sis_cds, 4, 5, 40, te_prots, sis_prots)
            rfo4 = _fast_rbh_pairs(te_cds, out_cds, 4, 5, 40, te_prots, out_prots)
            rso4 = _fast_rbh_pairs(sis_cds, out_cds, 4, 5, 40, sis_prots, out_prots)
            f4 = {a: (b, pa, pb) for a, b, pa, pb, _ in rfs4}
            o4 = {a: (c, pa, pc) for a, c, pa, pc, _ in rfo4}
            s4 = {(b, c) for b, c, _, _, _ in rso4}
            seen_t = {x[0] for x in trips3}
            for a in f4:
                if a not in seen_t and a in o4 and (f4[a][0], o4[a][0]) in s4:
                    trips3.append((a, f4[a][0], o4[a][0], f4[a][1], f4[a][2], o4[a][2]))
        ka_df3: list[float] = []
        ka_ds3: list[float] = []
        for a, b, c, pa, pb, pc in trips3[:260]:
            r1 = fs_cache.get((a, b))
            if r1 is None:
                r1 = _codon_ks_ka_both(te_cds[a], pa, sis_cds[b], pb, 25)
                fs_cache[(a, b)] = r1
            r2 = fo_cache.get((a, c))
            if r2 is None:
                r2 = _codon_ks_ka_both(te_cds[a], pa, out_cds[c], pc, 25)
                fo_cache[(a, c)] = r2
            r3 = so_cache.get((b, c))
            if r3 is None:
                r3 = _codon_ks_ka_both(sis_cds[b], pb, out_cds[c], pc, 25)
                so_cache[(b, c)] = r3
            _, ka1, aa1, v1, _, _ = r1
            _, ka2, aa2, v2, _, _ = r2
            _, ka3, aa3, v3, _, _ = r3
            if min(v1, v2, v3) >= 35 and min(aa1, aa2, aa3) >= 0.40:
                ka_df3.append(0.5 * (ka1 + ka2 - ka3))
                ka_ds3.append(0.5 * (ka1 + ka3 - ka2))
        if len(ka_df3) >= 20:
            n_ka_triplets = len(ka_df3)
            df_m3 = max(0.0, float(np.median(ka_df3)))
            ds_m3 = max(0.0, float(np.median(ka_ds3)))
            if df_m3 + ds_m3 > 0.01:
                alpha_ka_deep = float(np.clip(df_m3 / (df_m3 + ds_m3), 0.25, 0.78))

    d_focal, r_focal, slow_bracket = _calibrate_focal_rate_symmetric(
        d_focal=d_focal,
        ks_fs=ks_fs,
        t_sis=t_sis,
        sat_fs=st_fs["sat_frac"],
        sat_fo=st_fo["sat_frac"],
        sat_so=st_so["sat_frac"],
        counts_ok=counts_ok,
        alpha_ka_deep=alpha_ka_deep,
        n_ka_triplets=n_ka_triplets,
        asym_sat=asym_sat,
    )

    # For deep sisters (>100 Mya), skip q20_1 deflation because all edges are distant and q20 biases r_focal far too low.
    if 50.0 <= t_sis < 100.0 and (slow_bracket or (not counts_ok and (alpha_ka_deep is None or alpha_ka_deep < 0.55))):
        cands_alpha: list[float] = []
        s_fs, s_fo, s_so = st_fs["ng_strict"], st_fo["ng_strict"], st_so["ng_strict"]
        alpha_q_val: float | None = None
        if min(len(s_fs), len(s_fo), len(s_so)) >= 40:
            a_fs, a_fo, a_so = np.array(s_fs), np.array(s_fo), np.array(s_so)
            q_alphas: list[float] = []
            for q in (0.12, 0.16, 0.20, 0.24):
                qfs = float(np.quantile(a_fs, q))
                qfo = float(np.quantile(a_fo, q))
                qso = float(np.quantile(a_so, q))
                if max(qfs, qfo, qso) <= 2.40 and qfs > 0.05:
                    q_alphas.append(0.5 * (qfs + qfo - qso) / qfs)
            if not q_alphas:
                for q in (0.15, 0.20, 0.25):
                    qfs = float(np.quantile(a_fs, q))
                    qfo = float(np.quantile(a_fo, q))
                    qso = float(np.quantile(a_so, q))
                    if max(qfs, qfo, qso) <= 2.75 and qfs > 0.05:
                        q_alphas.append(0.5 * (qfs + qfo - qso) / qfs)
            if q_alphas:
                alpha_q_val = float(np.clip(float(np.median(q_alphas)), 0.16, 0.86))

        # Strict-SO matched-panel quantile control on genes passing S-O ng_strict
        so_strict_p = st_so["strict_pairs"]
        s_in_so = {a for a, _ in so_strict_p}
        o_in_so = {b for _, b in so_strict_p}
        rfs_m = [x for x in rbh_fs if x[1] in s_in_so]
        rfo_m = [x for x in rbh_fo if x[1] in o_in_so]
        if len(rfs_m) >= 60 and len(rfo_m) >= 60 and len(s_so) >= 40:
            st_fsm = _ortholog_ks_stats_from_rbh(rfs_m, te_cds, sis_cds, pair_cache=fs_cache)
            st_fom = _ortholog_ks_stats_from_rbh(rfo_m, te_cds, out_cds, pair_cache=fo_cache)
            m_fs, m_fo = st_fsm["ng_strict"], st_fom["ng_strict"]
            if min(len(m_fs), len(m_fo)) >= 40:
                am_fs, am_fo, am_so = np.array(m_fs), np.array(m_fo), np.array(s_so)
                qm_alphas: list[float] = []
                for q in (0.10, 0.14, 0.18, 0.22):
                    qfs = float(np.quantile(am_fs, q))
                    qfo = float(np.quantile(am_fo, q))
                    qso = float(np.quantile(am_so, q))
                    if max(qfs, qfo, qso) <= 2.40 and qfs > 0.05:
                        qm_alphas.append(0.5 * (qfs + qfo - qso) / qfs)
                if not qm_alphas:
                    for q in (0.12, 0.16, 0.20):
                        qfs = float(np.quantile(am_fs, q))
                        qfo = float(np.quantile(am_fo, q))
                        qso = float(np.quantile(am_so, q))
                        if max(qfs, qfo, qso) <= 2.75 and qfs > 0.05:
                            qm_alphas.append(0.5 * (qfs + qfo - qso) / qfs)
                if qm_alphas:
                    am_val = float(np.clip(float(np.median(qm_alphas)), 0.16, 0.86))
                    if alpha_q_val is not None:
                        alpha_q_val = 0.35 * alpha_q_val + 0.65 * min(alpha_q_val, am_val)
                    else:
                        alpha_q_val = am_val
        if alpha_q_val is not None:
            cands_alpha.append(alpha_q_val)

        fs_map = {a: (b, pa, pb) for a, b, pa, pb, _ in rbh_fs}
        fo_map = {a: (c, pa, pc) for a, c, pa, pc, _ in rbh_fo}
        ka_df_vals: list[float] = []
        ka_ds_vals: list[float] = []
        unsat_tight_df: list[float] = []
        unsat_tight_fs: list[float] = []
        unsat_df_vals: list[float] = []
        unsat_fs_vals: list[float] = []
        common_a = [a for a in fs_map if a in fo_map][:220]
        for a in common_a:
            b, pa, pb = fs_map[a]
            c, _, pc = fo_map[a]
            r1 = fs_cache.get((a, b))
            if r1 is None:
                r1 = _codon_ks_ka_both(te_cds[a], pa, sis_cds[b], pb, 25)
                fs_cache[(a, b)] = r1
            r2 = fo_cache.get((a, c))
            if r2 is None:
                r2 = _codon_ks_ka_both(te_cds[a], pa, out_cds[c], pc, 25)
                fo_cache[(a, c)] = r2
            r3 = so_cache.get((b, c))
            if r3 is None:
                r3 = _codon_ks_ka_both(sis_cds[b], pb, out_cds[c], pc, 25)
                so_cache[(b, c)] = r3
            ks1, ka1, aa1, v1, _, _ = r1
            ks2, ka2, aa2, v2, _, _ = r2
            ks3, ka3, aa3, v3, _, _ = r3
            if min(v1, v2, v3) >= 35 and min(aa1, aa2, aa3) >= 0.42:
                ka_df_vals.append(0.5 * (ka1 + ka2 - ka3))
                ka_ds_vals.append(0.5 * (ka1 + ka3 - ka2))
                mx_ks = max(ks1, ks2, ks3)
                if ks1 > 0.05 and mx_ks < 2.75:
                    df_t = 0.5 * (ks1 + ks2 - ks3)
                    unsat_df_vals.append(df_t)
                    unsat_fs_vals.append(ks1)
                    if mx_ks < 2.35:
                        unsat_tight_df.append(df_t)
                        unsat_tight_fs.append(ks1)

        if not cands_alpha:
            if len(unsat_tight_df) >= 15:
                med_fs_u = float(np.median(unsat_tight_fs))
                if med_fs_u > 0.05:
                    cands_alpha.append(float(np.clip(float(np.median(unsat_tight_df)) / med_fs_u, 0.16, 0.86)))
            elif len(unsat_df_vals) >= 20:
                med_fs_u = float(np.median(unsat_fs_vals))
                if med_fs_u > 0.05:
                    cands_alpha.append(float(np.clip(float(np.median(unsat_df_vals)) / med_fs_u, 0.16, 0.86)))

        ks_fs_use = st_fs["orth_mode"]
        if len(un_fs_gids) >= 80:
            rbh_fs_1to1 = [x for x in rbh_fs if x[0] in un_fs_gids]
            if len(rbh_fs_1to1) >= 80:
                st_fs_1 = _ortholog_ks_stats_from_rbh(rbh_fs_1to1, te_cds, sis_cds, pair_cache=fs_cache)
                if st_fs_1["n_orth"] >= 40:
                    q50_1 = float(np.median(st_fs_1["orth_vals"]))
                    mode_1 = float(st_fs_1["orth_mode"])
                    # Use unsaturated mode/median blend (never q20_1) to prevent severe rate deflation
                    cand_1 = 0.5 * (mode_1 + q50_1) if st_fs_1["sat_frac"] < 0.35 else mode_1
                    ks_fs_use = min(ks_fs_use, cand_1)
        elif len(st_fs["orth_vals"]) >= 40:
            q50_fs = float(np.median(st_fs["orth_vals"]))
            ks_fs_use = min(ks_fs_use, 0.5 * (float(st_fs["orth_mode"]) + q50_fs))

        alpha_ka_trip: float | None = None
        if len(ka_df_vals) >= 20:
            df_m = max(0.0, float(np.median(ka_df_vals)))
            ds_m = max(0.0, float(np.median(ka_ds_vals)))
            if df_m + ds_m > 0.01:
                alpha_ka_trip = float(np.clip(df_m / (df_m + ds_m), 0.16, 0.86))
                if alpha_ka_deep is None:
                    alpha_ka_deep = alpha_ka_trip

        if cands_alpha:
            alpha_slow = float(np.clip(float(np.mean(cands_alpha)), 0.21, 0.86))
            r_slow = float(np.clip(alpha_slow * ks_fs_use / max(t_sis, 1.0), 0.0016, 0.018))
            if (not counts_ok) or (
                alpha_slow < 0.37
                and r_focal > 1.15 * r_slow
                and (alpha_ka_trip is None or alpha_ka_trip < 0.55)
            ):
                r_focal = r_slow
        elif not counts_ok:
            alpha_ka: float | None = alpha_ka_trip
            if alpha_ka is None and min(st_fs["n_ka"], st_fo["n_ka"], st_so["n_ka"]) >= 25:
                df_m = max(0.0, 0.5 * (st_fs["ka_med"] + st_fo["ka_med"] - st_so["ka_med"]))
                ds_m = max(0.0, 0.5 * (st_fs["ka_med"] + st_so["ka_med"] - st_fo["ka_med"]))
                if df_m + ds_m > 0.01:
                    alpha_ka = float(np.clip(df_m / (df_m + ds_m), 0.16, 0.86))
            if alpha_ka is not None:
                r_focal = float(np.clip(alpha_ka * ks_fs_use / max(t_sis, 1.0), 0.0018, 0.018))

        # Clock-sanity floor: never let slow-clock calibration collapse r_focal below Ka-triplet expectation
        if alpha_ka_trip is not None:
            r_ka_floor = float(np.clip(0.68 * alpha_ka_trip * ks_fs / max(t_sis, 1.0), 0.0016, 0.018))
            if r_focal < r_ka_floor:
                r_focal = r_ka_floor

    # General 3-way RBH Ka relative branch ratio for clock-free topology normalization (reuses caches)
    if alpha_ka_deep is None and rbh_fs and rbh_fo and rbh_so:
        fs_m_g = {a: (b, pa, pb) for a, b, pa, pb, _ in rbh_fs}
        fo_m_g = {a: (c, pa, pc) for a, c, pa, pc, _ in rbh_fo}
        so_s_g = {(b, c) for b, c, _, _, _ in rbh_so}
        trips_g = [
            (a, fs_m_g[a][0], fo_m_g[a][0], fs_m_g[a][1], fs_m_g[a][2], fo_m_g[a][2])
            for a in fs_m_g
            if a in fo_m_g and (fs_m_g[a][0], fo_m_g[a][0]) in so_s_g
        ]
        if len(trips_g) >= 20:
            ka_df_g: list[float] = []
            ka_ds_g: list[float] = []
            for a, b, c, pa, pb, pc in trips_g[:180]:
                r1 = fs_cache.get((a, b))
                if r1 is None:
                    r1 = _codon_ks_ka_both(te_cds[a], pa, sis_cds[b], pb, 25)
                    fs_cache[(a, b)] = r1
                r2 = fo_cache.get((a, c))
                if r2 is None:
                    r2 = _codon_ks_ka_both(te_cds[a], pa, out_cds[c], pc, 25)
                    fo_cache[(a, c)] = r2
                r3 = so_cache.get((b, c))
                if r3 is None:
                    r3 = _codon_ks_ka_both(sis_cds[b], pb, out_cds[c], pc, 25)
                    so_cache[(b, c)] = r3
                _, ka1, aa1, v1, _, _ = r1
                _, ka2, aa2, v2, _, _ = r2
                _, ka3, aa3, v3, _, _ = r3
                if min(v1, v2, v3) >= 35 and min(aa1, aa2, aa3) >= 0.40:
                    ka_df_g.append(0.5 * (ka1 + ka2 - ka3))
                    ka_ds_g.append(0.5 * (ka1 + ka3 - ka2))
            if len(ka_df_g) >= 20:
                df_mg = max(0.0, float(np.median(ka_df_g)))
                ds_mg = max(0.0, float(np.median(ka_ds_g)))
                if df_mg + ds_mg > 0.01:
                    alpha_ka_deep = float(np.clip(df_mg / (df_mg + ds_mg), 0.20, 0.82))

    rate_adj_sis_ks = round(2.0 * r_focal * t_sis, 4)

    # Stem rate for well-separated young splits decoupled from noisy short-branch d_focal gate
    if counts_ok and t_out >= t_sis + 20.0:
        d_stem_out = 0.5 * (ks_fo + ks_so - ks_fs)
        r_stem = float(np.clip(d_stem_out / max(2.0 * t_out - t_sis, 1.0), 0.0025, 0.014)) if d_stem_out > 0.05 else r_focal
    else:
        r_stem = r_focal

    # Pre-speciation clade rate on orth_mode scale: 85th percentile avoids slow/saturated branch drag
    o_fs, o_fo, o_so = st_fs["orth_mode"], st_fo["orth_mode"], st_so["orth_mode"]
    branch_rates = [o_fs / max(2.0 * t_sis, 1.0), o_fo / max(2.0 * t_out, 1.0), o_so / max(2.0 * t_out, 1.0)]
    r_pre_orth = float(np.clip(float(np.quantile(branch_rates, 0.85)), 0.0030, 0.014))

    rbh_fs_map = {a: b for a, b, _, _, _ in rbh_fs}
    return {
        "use_ng": use_ng,
        "r_focal": round(r_focal, 6),
        "r_stem": round(r_stem, 6),
        "r_pre_orth": round(r_pre_orth, 6),
        "ks_fs": round(ks_fs, 4),
        "rate_adj_sis_ks": rate_adj_sis_ks,
        "alpha_ka": round(alpha_ka_deep, 4) if alpha_ka_deep is not None else None,
        "sis_prots": sis_prots,
        "out_prots": out_prots,
        "sis_ids": sis_ids,
        "out_ids": out_ids,
        "fs_panel_idx": fs_pidx,
        "fo_panel_idx": fo_pidx,
        "rbh_fs_map": rbh_fs_map,
        "fs_cache": fs_cache,
        "fo_cache": fo_cache,
    }


def _fit_trunc_exp_lognorm_em(
    ks_clean: np.ndarray,
    lam: float,
    peak_centers: list[float],
    ks_lo: float = 0.08,
    ks_hi: float = 3.30,
) -> float:
    """Fit TruncExp(lam) + K LogNormals via EM constrained near discovered peaks; return delta-AIC vs SSD-only."""
    norm_exp = max(math.exp(-lam * ks_lo) - math.exp(-lam * ks_hi), 1e-12)
    p_exp = np.maximum((lam * np.exp(-lam * ks_clean)) / norm_exp, 1e-12)
    ll_ssd = float(np.sum(np.log(p_exp)))
    aic_ssd = 2.0 * 1 - 2.0 * ll_ssd

    k_m = len(peak_centers)
    if k_m == 0:
        return 0.0

    log_x = np.log(ks_clean)
    mu_init = np.array([math.log(p) for p in peak_centers], dtype=float)
    mus = mu_init.copy()
    sigs = np.full(k_m, 0.30, dtype=float)
    pis = np.full(k_m + 1, 1.0 / (k_m + 1), dtype=float)

    best_ll = ll_ssd
    for _ in range(35):
        probs = np.zeros((len(ks_clean), k_m + 1), dtype=float)
        probs[:, 0] = pis[0] * p_exp
        for ci in range(k_m):
            probs[:, ci + 1] = pis[ci + 1] * (
                (1.0 / (ks_clean * sigs[ci] * math.sqrt(2.0 * math.pi)))
                * np.exp(-0.5 * ((log_x - mus[ci]) / sigs[ci]) ** 2)
            )
        tot = np.maximum(probs.sum(axis=1), 1e-15)
        ll_cur = float(np.sum(np.log(tot)))
        if ll_cur > best_ll:
            best_ll = ll_cur
        resp = probs / tot[:, None]
        nk = resp.sum(axis=0)
        pis = np.maximum(nk / len(ks_clean), 1e-4)
        pis /= pis.sum()
        for ci in range(k_m):
            w = resp[:, ci + 1]
            sw = float(w.sum())
            if sw > 1e-3:
                mu_new = float(np.sum(w * log_x) / sw)
                mus[ci] = float(np.clip(mu_new, mu_init[ci] - 0.25, mu_init[ci] + 0.25))
                var = float(np.sum(w * (log_x - mus[ci]) ** 2) / sw)
                sigs[ci] = float(np.clip(math.sqrt(max(var, 1e-4)), 0.16, 0.65))

    aic_mix = 2.0 * (3 * k_m + 1) - 2.0 * best_ll
    return max(0.0, aic_ssd - aic_mix)


def _ohnolog_sister_triplet_test(
    k_pk: float,
    pair_rows: list[tuple[int, int, int, float]],
    verified: dict[tuple[int, int], tuple[float, float, float, int, float, float]],
    gids: list[str],
    te_cds: dict[str, str],
    prots: list[str],
    sis_cds: dict[str, str],
    rates: dict[str, Any],
    max_pairs: int = 160,
) -> dict[str, Any]:
    """Clock-free RBH ohnolog-sister triplet topology test on syntenic pairs in [0.65*k_pk, 1.50*k_pk]."""
    rbh_fs_map: dict[str, str] = rates.get("rbh_fs_map") or {}
    sis_prots: dict[str, str] = rates.get("sis_prots") or {}
    fs_cache: dict[tuple[str, str], tuple[float, float, float, int, float, float]] = rates.get("fs_cache") or {}
    alpha_ka: float | None = rates.get("alpha_ka")

    if not rbh_fs_map or not sis_cds or not gids:
        return {"n_triplets": 0}

    lo_k = 0.65 * k_pk
    hi_k = 1.50 * k_pk
    cands: list[tuple[int, float, int, int, tuple[float, float, float, int, float, float], str | None, str | None]] = []
    for ia, ib, _, ks in pair_rows:
        if not (lo_k <= ks <= hi_k):
            continue
        key = (min(ia, ib), max(ia, ib))
        v = verified.get(key)
        if v is None or v[3] < 35 or v[2] < 0.40:
            continue
        g1, g2 = gids[ia], gids[ib]
        s1 = rbh_fs_map.get(g1)
        s2 = rbh_fs_map.get(g2)
        if not s1 and not s2:
            continue
        same_rank = 0 if (s1 and s2 and s1 == s2) else 1
        cands.append((same_rank, -float(v[3]) * float(v[2]), ia, ib, v, s1, s2))

    if not cands:
        return {"n_triplets": 0}
    cands.sort(key=lambda x: (x[0], x[1], x[2], x[3]))
    cands = cands[:max_pairs]

    alpha_eff = (2.0 * float(alpha_ka)) if alpha_ka is not None else 1.0
    ing_ka = 0
    ing_ka_adj = 0
    ing_ks = 0
    ing_aa = 0
    ka_pair_vals: list[float] = []
    ka_sis_vals: list[float] = []
    ks_pair_vals: list[float] = []
    ks_sis_vals: list[float] = []

    for _, _, ia, ib, v, s1, s2 in cands:
        ks_p, ka_p, aa_p, val_p, _, _ = v
        g1, g2 = gids[ia], gids[ib]
        sis_targets: list[tuple[str, int, str]]
        if s1 and s2 and s1 == s2:
            sis_targets = [(g1, ia, s1), (g2, ib, s1)]
        else:
            sis_targets = []
            if s1:
                sis_targets.append((g1, ia, s1))
            if s2:
                sis_targets.append((g2, ib, s2))

        s_res_list: list[tuple[float, float, float]] = []
        for gx, ix, sx in sis_targets:
            c_s = sis_cds.get(sx)
            if not c_s:
                continue
            ckey = (gx, sx)
            rs = fs_cache.get(ckey)
            if rs is None:
                p_s = sis_prots.get(sx)
                if p_s is None:
                    p_s = _translate(c_s)
                    sis_prots[sx] = p_s
                rs = _codon_ks_ka_both(te_cds.get(gx, ""), prots[ix], c_s, p_s, min_valid=35)
                fs_cache[ckey] = rs
            ks_s, ka_s, aa_s, val_s, _, _ = rs
            if val_s >= 35 and aa_s >= 0.40:
                s_res_list.append((ks_s, ka_s, aa_s))
        if not s_res_list:
            continue

        min_ks_s = min(x[0] for x in s_res_list)
        min_ka_s = min(x[1] for x in s_res_list)
        max_aa_s = max(x[2] for x in s_res_list)

        ka_pair_vals.append(ka_p)
        ka_sis_vals.append(min_ka_s)
        ks_pair_vals.append(ks_p)
        ks_sis_vals.append(min_ks_s)
        if ka_p < min_ka_s:
            ing_ka += 1
        if ka_p < alpha_eff * min_ka_s:
            ing_ka_adj += 1
        if ks_p < min_ks_s:
            ing_ks += 1
        if aa_p > max_aa_s:
            ing_aa += 1

    n_t = len(ka_pair_vals)
    if n_t == 0:
        return {"n_triplets": 0}
    med_ka_p = float(np.median(ka_pair_vals))
    med_ka_s = float(np.median(ka_sis_vals))
    med_ks_p = float(np.median(ks_pair_vals))
    med_ks_s = float(np.median(ks_sis_vals))
    return {
        "n_triplets": n_t,
        "f_ingroup_ka": round(ing_ka / n_t, 4),
        "f_ingroup_ka_adj": round(ing_ka_adj / n_t, 4),
        "f_ingroup_ks": round(ing_ks / n_t, 4),
        "f_ingroup_aa": round(ing_aa / n_t, 4),
        "median_ka_pair": round(med_ka_p, 4),
        "median_ka_sis": round(med_ka_s, 4),
        "median_ks_pair": round(med_ks_p, 4),
        "median_ks_sis": round(med_ks_s, 4),
        "ka_ratio_adj": round(med_ka_p / max(alpha_eff * med_ka_s, 1e-6), 4),
        "alpha_ka_used": round(float(alpha_ka), 4) if alpha_ka is not None else None,
    }


def _apply_triplet_placement_override(
    placement: str,
    est_mya: float,
    ks_for_cmp: float,
    rate_adj_sis_ks: float,
    t_sis_med: float,
    t_out_med: float,
    trip_stats: dict[str, Any],
) -> tuple[str, float, bool]:
    """Apply conservative unanimous RBH ohnolog-sister triplet override and topological age cap.

    Preserves the rate-calibrated Ks clock placement unless both raw and alpha_ka-adjusted
    triplet gene-tree statistics unanimously and overwhelmingly contradict it inside a tight
    borderline window around sister divergence (0.85 <= ks_rel <= 1.15, n_triplets >= 30).
    Returns (placement, est_mya, override_applied).
    """
    override_applied = False
    n_triplets = int(trip_stats.get("n_triplets", 0))
    if n_triplets >= 30:
        f_ka = float(trip_stats["f_ingroup_ka"])
        f_ingroup_ka_adj = float(trip_stats["f_ingroup_ka_adj"])
        med_kap = float(trip_stats["median_ka_pair"])
        med_kas = float(trip_stats["median_ka_sis"])
        ka_ratio_adj = float(trip_stats["ka_ratio_adj"])
        has_ak = trip_stats.get("alpha_ka_used") is not None
        ks_rel = ks_for_cmp / max(rate_adj_sis_ks, 1e-6)
        in_tight_border = 0.85 <= ks_rel <= 1.15

        unanimous_ls = (
            has_ak
            and f_ka >= 0.78
            and med_kap < 0.80 * med_kas
            and f_ingroup_ka_adj >= 0.72
            and ka_ratio_adj < 0.80
        )
        unanimous_sh = (
            has_ak
            and f_ka <= 0.25
            and med_kap > 1.25 * med_kas
            and f_ingroup_ka_adj <= 0.28
            and ka_ratio_adj > 1.25
        )

        if in_tight_border and placement == "SHARED_WGD" and unanimous_ls:
            placement = "LINEAGE_SPECIFIC_WGD"
            override_applied = True
        elif in_tight_border and placement == "LINEAGE_SPECIFIC_WGD" and unanimous_sh:
            placement = "SHARED_WGD"
            override_applied = True

    # Enforce strict topological self-consistency between placement and estimated_mya
    if placement == "LINEAGE_SPECIFIC_WGD":
        est_mya = round(min(est_mya, 0.98 * t_sis_med), 2)
    else:
        est_mya = round(max(est_mya, 1.02 * t_sis_med), 2)
        if 1.05 * t_out_med >= 1.02 * t_sis_med:
            est_mya = round(min(est_mya, 1.05 * t_out_med), 2)
    return placement, est_mya, override_applied


def _fit_ssd_and_wgd_peaks(
    pair_rows: list[tuple[int, int, int, float]],
    verified: dict[tuple[int, int], tuple[float, float, float, int, float, float]],
    chrs: list[str],
    ssd_ks: np.ndarray,
    rates: dict[str, Any],
    ctx: dict[str, Any],
    gids: list[str] | None = None,
    te_cds: dict[str, str] | None = None,
    prots: list[str] | None = None,
    sis_cds: dict[str, str] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    ssd_valid = ssd_ks[(ssd_ks >= 0.01) & (ssd_ks <= 2.5)]
    lam = float(1.0 / max(float(np.mean(ssd_valid)), 0.15)) if len(ssd_valid) >= 10 else 1.5

    if len(pair_rows) < 30:
        return (
            {"lambda_decay": round(lam, 4), "delta_aic_vs_ssd_only": 0.0, "ssd_only_rejected": False},
            [],
        )

    blk_kss: dict[int, list[float]] = defaultdict(list)
    blk_kss_orth: dict[int, list[float]] = defaultdict(list)
    blk_cp: dict[int, tuple[str, str]] = {}
    for ia, ib, bid, ks in pair_rows:
        blk_kss[bid].append(ks)
        v_inf = verified.get((min(ia, ib), max(ia, ib)))
        blk_kss_orth[bid].append(v_inf[5] if v_inf is not None else ks)
        if bid not in blk_cp:
            ca, cb = chrs[ia], chrs[ib]
            blk_cp[bid] = (ca, cb) if ca <= cb else (cb, ca)

    if len(blk_kss) < 3:
        return (
            {"lambda_decay": round(lam, 4), "delta_aic_vs_ssd_only": 0.0, "ssd_only_rejected": False},
            [],
        )

    all_ks = np.array([r[3] for r in pair_rows], dtype=float)
    valid_mask = (all_ks >= 0.08) & (all_ks <= 3.30)
    ks_clean = all_ks[valid_mask]
    if len(ks_clean) < 30:
        return (
            {"lambda_decay": round(lam, 4), "delta_aic_vs_ssd_only": 0.0, "ssd_only_rejected": False},
            [],
        )

    b_meds: list[float] = []
    b_meds_orth: list[float] = []
    b_weights: list[float] = []
    b_cps: list[tuple[str, str]] = []
    b_npairs: list[int] = []
    b_same_chr: list[bool] = []
    # Exclude micro 4-gene blocks from peak-calling KDE on intact genomes so they cannot trigger false peaks
    is_frag_pk = False
    if chrs:
        _cc = Counter(chrs)
        _scs = sorted(_cc.values(), reverse=True)
        _half = 0.5 * sum(_scs)
        _acc = 0
        for _sv in _scs:
            _acc += _sv
            if _acc >= _half:
                is_frag_pk = _sv < 450
                break
    for bid, klist in blk_kss.items():
        n_b = len(klist)
        if n_b < 5 and not is_frag_pk:
            continue
        med = float(np.median(klist))
        if 0.0 <= med <= 3.28:
            same_c = blk_cp[bid][0] == blk_cp[bid][1]
            w_b = math.sqrt(n_b) * (0.55 if (same_c and n_b < 8) else 1.0)
            b_meds.append(med)
            b_meds_orth.append(float(np.median(blk_kss_orth[bid])))
            b_weights.append(w_b)
            b_cps.append(blk_cp[bid])
            b_npairs.append(n_b)
            b_same_chr.append(same_c)

    if len(b_meds) < 5:
        return (
            {"lambda_decay": round(lam, 4), "delta_aic_vs_ssd_only": 0.0, "ssd_only_rejected": False},
            [],
        )

    med_arr = np.array(b_meds, dtype=float)
    med_orth_arr = np.array(b_meds_orth, dtype=float)
    w_arr = np.array(b_weights, dtype=float)
    w_arr_norm = w_arr / max(float(w_arr.sum()), 1e-9)

    # Boundary-reflected linear Ks KDE (narrower floor preserves young polyploid peaks at Ks ~ 0.08-0.18)
    grid_ks = np.geomspace(0.015, 3.26, 360)
    bw_lin = np.maximum(0.022, 0.18 * med_arr)
    dens = np.sum(
        (w_arr_norm[None, :] / bw_lin[None, :])
        * (
            np.exp(-0.5 * ((grid_ks[:, None] - med_arr[None, :]) / bw_lin[None, :]) ** 2)
            + np.exp(-0.5 * ((grid_ks[:, None] + med_arr[None, :]) / bw_lin[None, :]) ** 2)
        ),
        axis=1,
    )
    pos_m = med_arr >= 0.02
    log_med = np.log(med_arr[pos_m])
    w_pos = w_arr_norm[pos_m]
    dens_log = np.sum(w_pos[None, :] * np.exp(-0.5 * ((np.log(grid_ks)[:, None] - log_med[None, :]) / 0.20) ** 2), axis=1)

    # For ancient peaks (k_pk >= 1.55), also scan log-scale candidate peaks missed by 1/Ks linear KDE tilt
    cand_indices = [
        idx
        for idx in range(1, len(dens) - 1)
        if dens[idx] >= dens[idx - 1] and dens[idx] > dens[idx + 1] and 0.075 <= grid_ks[idx] <= 3.05
    ]
    tail_mask = med_arr >= 1.65
    if float(w_arr_norm[tail_mask].sum()) >= 0.03 and int(np.sum(tail_mask)) >= 8:
        hi_idx = np.where((grid_ks >= 1.70) & (grid_ks <= 2.85))[0]
        if len(hi_idx):
            best_hi = int(hi_idx[int(np.argmax(dens_log[hi_idx]))])
            val_idx = np.where((grid_ks >= 1.0) & (grid_ks < grid_ks[best_hi]))[0]
            if len(val_idx) and dens_log[best_hi] >= 1.25 * float(np.min(dens_log[val_idx])):
                if best_hi not in cand_indices:
                    cand_indices.append(best_hi)
    # Remove any weak linear bump strictly overshadowed by a stronger log-scale ancient peak
    hi_log_cands = [i for i in cand_indices if grid_ks[i] >= 1.65]
    if len(hi_log_cands) >= 2:
        best_hl = max(hi_log_cands, key=lambda i: dens_log[i])
        cand_indices = [
            i
            for i in cand_indices
            if i == best_hl
            or grid_ks[i] < 1.65
            or max(grid_ks[i], grid_ks[best_hl]) / max(min(grid_ks[i], grid_ks[best_hl]), 1e-6) >= 1.65
        ]

    cand_indices.sort(key=lambda idx: dens_log[idx], reverse=True)
    kept_indices: list[int] = []
    for idx in cand_indices:
        k_c = float(grid_ks[idx])
        too_close = False
        for k_idx in kept_indices:
            k_k = float(grid_ks[k_idx])
            lo_i, hi_i = min(idx, k_idx), max(idx, k_idx)
            valley = float(np.min(dens[lo_i : hi_i + 1]))
            ratio = max(k_c, k_k) / max(min(k_c, k_k), 1e-6)
            if ratio < 1.65 and dens[idx] < 1.50 * valley:
                valley_l = float(np.min(dens_log[lo_i : hi_i + 1]))
                if not (k_c >= 1.65 and dens_log[idx] >= 1.32 * max(valley_l, 1e-9)):
                    too_close = True
                    break
        if not too_close:
            kept_indices.append(idx)
    kept_indices.sort()

    norm_exp = max(math.exp(-lam * 0.08) - math.exp(-lam * 3.30), 1e-12)
    raw_peaks: list[dict[str, Any]] = []
    tot_w = float(w_arr.sum())
    prev_idx = 0
    for idx in kept_indices:
        k_pk = float(grid_ks[idx])
        left_valley = float(np.min(dens[prev_idx : idx + 1]))
        if k_pk >= 1.55:
            # Linear Ks KDE applies a 1/Ks Jacobian penalty to ancient peaks; verify prominence on log(Ks) scale.
            left_valley_log = float(np.min(dens_log[prev_idx : idx + 1]))
            if dens[idx] < 1.25 * left_valley and dens_log[idx] < 1.24 * max(left_valley_log, 1e-9):
                continue
        else:
            if dens[idx] < 1.32 * left_valley:
                continue

        win_m = (med_arr >= 0.62 * k_pk) & (med_arr <= 1.60 * k_pk)
        win_idx = np.where(win_m)[0]
        n_blks_w = int(len(win_idx))
        ucp_w = len({b_cps[bi] for bi in win_idx})
        n_prs_w = int(sum(b_npairs[bi] for bi in win_idx))
        w_frac = float(w_arr[win_m].sum()) / max(tot_w, 1e-9)
        inter_frac_w = sum(1 for bi in win_idx if not b_same_chr[bi]) / max(n_blks_w, 1)

        if k_pk >= 1.55:
            w_req = 0.022 if (n_blks_w >= 4 and ucp_w >= 4 and n_prs_w >= 32 and inter_frac_w >= 0.70) else 0.04
        elif k_pk >= 1.45:
            w_req = 0.04
        else:
            w_req = 0.08
        min_blks_req = 4 if (k_pk >= 1.55 and inter_frac_w >= 0.70) else 5
        min_prs_req = 32 if (k_pk >= 1.55 and inter_frac_w >= 0.70) else 40
        if n_blks_w < min_blks_req or ucp_w < 4 or n_prs_w < min_prs_req or w_frac < w_req:
            continue
        if k_pk < 0.30 and inter_frac_w < 0.60:
            continue
        if k_pk < 0.45 and inter_frac_w < 0.55:
            continue

        # Protect young polyploid peaks (Ks ~ 0.08-0.18) from left-tail truncation at 0.08
        ks_lo_sub = 0.04 if k_pk < 0.28 else 0.08
        ks_young_pool = all_ks[(all_ks >= ks_lo_sub) & (all_ks <= 3.30)] if k_pk < 0.28 else ks_clean
        norm_exp_sub = max(math.exp(-lam * ks_lo_sub) - math.exp(-lam * 3.30), 1e-12)
        sub_m = (ks_young_pool >= 0.55 * k_pk) & (ks_young_pool <= 1.75 * k_pk)
        ks_sub = ks_young_pool[sub_m]
        if len(ks_sub) < 25:
            continue
        p_ssd = np.maximum((lam * np.exp(-lam * ks_sub)) / norm_exp_sub, 1e-12)
        ll_ssd = float(np.sum(np.log(p_ssd)))
        lx_sub = np.log(ks_sub)
        mu_l = float(np.mean(lx_sub))
        sd_l = max(float(np.std(lx_sub)), 0.12)
        ll_ln = float(
            np.sum(-0.5 * math.log(2.0 * math.pi * sd_l * sd_l) - 0.5 * ((lx_sub - mu_l) / sd_l) ** 2 - lx_sub)
        )
        daic_c = max(0.0, (2.0 * 1 - 2.0 * ll_ssd) - (2.0 * 2 - 2.0 * ll_ln))
        if daic_c < 15.0:
            continue

        tight_m = (med_arr >= 0.68 * k_pk) & (med_arr <= 1.48 * k_pk)
        ks_orth_pk = k_pk
        if int(np.sum(tight_m)) >= 4:
            sub_m_vals = med_arr[tight_m]
            sub_m_orth = med_orth_arr[tight_m]
            sub_m_w = w_arr[tight_m]
            order = np.argsort(sub_m_vals)
            cw = np.cumsum(sub_m_w[order]) / max(float(sub_m_w.sum()), 1e-9)
            refined_pk = float(sub_m_vals[order[int(np.searchsorted(cw, 0.5))]])
            k_pk = 0.5 * k_pk + 0.5 * refined_pk

            # For ancient peaks, use geometric mean on <=2.60 orth scale to match unsaturated ortholog rates
            if k_pk >= 1.4:
                unsat_m = (sub_m_orth >= 1.00) & (sub_m_orth <= 2.60)
                if int(np.sum(unsat_m)) >= 4:
                    sub_o = sub_m_orth[unsat_m]
                    sub_w = sub_m_w[unsat_m]
                    ks_orth_pk = float(math.exp(np.sum(sub_w * np.log(sub_o)) / max(float(sub_w.sum()), 1e-9)))
                else:
                    ord_o = np.argsort(sub_m_orth)
                    cw_o = np.cumsum(sub_m_w[ord_o]) / max(float(sub_m_w.sum()), 1e-9)
                    ks_orth_pk = float(sub_m_orth[ord_o[int(np.searchsorted(cw_o, 0.5))]])
            else:
                ord_o = np.argsort(sub_m_orth)
                cw_o = np.cumsum(sub_m_w[ord_o]) / max(float(sub_m_w.sum()), 1e-9)
                ks_orth_pk = float(sub_m_orth[ord_o[int(np.searchsorted(cw_o, 0.5))]])

        if k_pk >= 2.0:
            unsat = med_arr[(med_arr >= 1.55) & (med_arr <= 2.95)]
            if len(unsat) >= 5:
                k_pk = min(k_pk, float(np.median(unsat)) + 0.10)

        raw_peaks.append(
            {
                "ks_peak": round(k_pk, 4),
                "ks_orth_peak": round(ks_orth_pk, 4),
                "synteny_anchor_pairs": n_prs_w,
                "synteny_blocks": n_blks_w,
                "delta_aic": round(daic_c, 2),
            }
        )
        prev_idx = idx

    delta_aic_tot = _fit_trunc_exp_lognorm_em(ks_clean, lam, [pk["ks_peak"] for pk in raw_peaks])

    t_sis_med = float(ctx["sister_divergence_mya"]["median"])
    t_out_med = float(ctx["outgroup_divergence_mya"]["median"])
    r_focal = float(rates["r_focal"])
    r_stem = float(rates["r_stem"])
    r_pre_orth = float(rates["r_pre_orth"])
    rate_adj_sis_ks = float(rates["rate_adj_sis_ks"])
    use_ng = bool(rates["use_ng"])

    events: list[dict[str, Any]] = []
    for idx, pk in enumerate(raw_peaks, start=1):
        ks_pk = pk["ks_peak"]
        ks_orth_pk = pk["ks_orth_peak"]
        ks_for_cmp = ks_pk if use_ng else ks_orth_pk

        if ks_for_cmp < rate_adj_sis_ks:
            est_mya = round(ks_for_cmp / max(2.0 * r_focal, 1e-6), 2)
            placement = "LINEAGE_SPECIFIC_WGD"
        else:
            placement = "SHARED_WGD"
            if t_sis_med < 65.0 and t_out_med >= t_sis_med + 20.0:
                est_mya = round(t_sis_med + (ks_for_cmp - rate_adj_sis_ks) / max(2.0 * r_stem, 1e-6), 2)
                est_mya = round(min(est_mya, 1.05 * t_out_med), 2)
            else:
                # Ancient pre-speciation shared WGD: use saturation-matched orth scale against clade-average pre-speciation rate
                est_mya = round(max(t_sis_med + 2.0, ks_orth_pk / max(2.0 * r_pre_orth, 1e-6)), 2)
                # A focal-sister shared WGD post-dates the outgroup split; cap saturation-driven over-dating
                est_mya = round(min(est_mya, 1.05 * t_out_med), 2)

        # Clock-free RBH ohnolog-sister triplet gene-tree topology test (overrides borderline Ks placement)
        trip_stats: dict[str, Any] = {"n_triplets": 0}
        override_applied = False
        if gids is not None and te_cds is not None and prots is not None and sis_cds is not None:
            trip_stats = _ohnolog_sister_triplet_test(
                ks_pk, pair_rows, verified, gids, te_cds, prots, sis_cds, rates, max_pairs=160
            )
        placement, est_mya, override_applied = _apply_triplet_placement_override(
            placement=placement,
            est_mya=est_mya,
            ks_for_cmp=ks_for_cmp,
            rate_adj_sis_ks=rate_adj_sis_ks,
            t_sis_med=t_sis_med,
            t_out_med=t_out_med,
            trip_stats=trip_stats,
        )

        ev_entry: dict[str, Any] = {
            "event_id": f"WGD_{idx}",
            "ks_peak": ks_pk,
            "estimated_mya": est_mya,
            "placement": placement,
            "synteny_anchor_pairs": pk["synteny_anchor_pairs"],
            "synteny_blocks": pk["synteny_blocks"],
            "delta_aic": pk["delta_aic"],
            "is_significant": True,
        }
        if trip_stats.get("n_triplets", 0) > 0:
            ev_entry["triplet_topology"] = {**trip_stats, "override_applied": override_applied}
        events.append(ev_entry)

    ssd_summary = {
        "lambda_decay": round(lam, 4),
        "delta_aic_vs_ssd_only": round(delta_aic_tot, 2),
        "ssd_only_rejected": len(events) > 0 and delta_aic_tot >= 15.0,
    }
    return ssd_summary, events


def _ortholog_constraint_dual(
    gids: list[str],
    cds_map: dict[str, str],
    prots: list[str],
    target_indices: list[int],
    sis_cds: dict[str, str],
    out_cds: dict[str, str],
    sis_prots_map: dict[str, str] | None = None,
    out_prots_map: dict[str, str] | None = None,
    fs_panel_idx: tuple[Any, ...] | None = None,
    fo_panel_idx: tuple[Any, ...] | None = None,
    sis_ids_pre: list[str] | None = None,
    out_ids_pre: list[str] | None = None,
    fs_cache: dict[tuple[str, str], tuple[float, float, float, int, float, float]] | None = None,
    fo_cache: dict[tuple[str, str], tuple[float, float, float, int, float, float]] | None = None,
) -> tuple[dict[int, tuple[float, float, float]], dict[int, tuple[float, float, float]]]:
    """Match target genes against both sister & outgroup panels using vectorized 5-mer encoding (reuses caches)."""
    if not target_indices:
        return {}, {}

    t_prots = [prots[i] for i in target_indices]
    q_km, q_gi = _encode_km5_pairs(t_prots)

    s_ids = sis_ids_pre if (sis_ids_pre is not None and len(sis_ids_pre) == len(sis_cds)) else (list(sis_cds.keys()) if sis_cds else [])
    s_prots = [sis_prots_map[r] if sis_prots_map is not None else _translate(sis_cds[r]) for r in s_ids]
    s_best, _ = (
        _panel_km5_match(q_km, q_gi, s_prots, min_cnt=3, max_freq=40, panel_idx_pre=fs_panel_idx)
        if s_ids
        else ({}, {})
    )
    if s_ids and len(s_best) < len(target_indices):
        miss_s = [ti for ti in range(len(target_indices)) if ti not in s_best]
        qk4_s, qg4_s = _encode_kmer_pairs([t_prots[ti] for ti in miss_s], k=4)
        sb4, _ = _panel_km5_match(qk4_s, qg4_s, s_prots, min_cnt=6, max_freq=35, k=4)
        for mi, val in sb4.items():
            s_best[miss_s[mi]] = val

    o_ids = out_ids_pre if (out_ids_pre is not None and len(out_ids_pre) == len(out_cds)) else (list(out_cds.keys()) if out_cds else [])
    o_prots = [out_prots_map[r] if out_prots_map is not None else _translate(out_cds[r]) for r in o_ids]
    o_best, _ = (
        _panel_km5_match(q_km, q_gi, o_prots, min_cnt=3, max_freq=40, panel_idx_pre=fo_panel_idx)
        if o_ids
        else ({}, {})
    )
    if o_ids and len(o_best) < len(target_indices):
        miss_o = [ti for ti in range(len(target_indices)) if ti not in o_best]
        qk4_o, qg4_o = _encode_kmer_pairs([t_prots[ti] for ti in miss_o], k=4)
        ob4, _ = _panel_km5_match(qk4_o, qg4_o, o_prots, min_cnt=6, max_freq=35, k=4)
        for mi, val in ob4.items():
            o_best[miss_o[mi]] = val

    s_pos_cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    o_pos_cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    sis_res: dict[int, tuple[float, float, float]] = {}
    out_res: dict[int, tuple[float, float, float]] = {}

    for ti, (rj, _) in s_best.items():
        gi = target_indices[ti]
        ga_id = gids[gi]
        sb_id = s_ids[rj]
        cached = fs_cache.get((ga_id, sb_id)) if fs_cache is not None else None
        if cached is not None:
            ks, ka, aaid, valid, _, _ = cached
        else:
            pb_r = s_pos_cache.get(rj)
            if pb_r is None:
                pb_r = _prot_k4_index(s_prots[rj])
                s_pos_cache[rj] = pb_r
            ks, ka, aaid, valid, _, _ = _codon_ks_ka_both(
                cds_map.get(ga_id, ""), prots[gi], sis_cds[sb_id], s_prots[rj], min_valid=25, pos_b_pre=pb_r
            )
        if valid >= 25 and aaid >= 0.35:
            sis_res[gi] = (ka, ka / max(ks, 0.05), aaid)

    for ti, (rj, _) in o_best.items():
        gi = target_indices[ti]
        ga_id = gids[gi]
        ob_id = o_ids[rj]
        cached = fo_cache.get((ga_id, ob_id)) if fo_cache is not None else None
        if cached is not None:
            ks, ka, aaid, valid, _, _ = cached
        else:
            pb_o = o_pos_cache.get(rj)
            if pb_o is None:
                pb_o = _prot_k4_index(o_prots[rj])
                o_pos_cache[rj] = pb_o
            ks, ka, aaid, valid, _, _ = _codon_ks_ka_both(
                cds_map.get(ga_id, ""), prots[gi], out_cds[ob_id], o_prots[rj], min_valid=25, pos_b_pre=pb_o
            )
        if valid >= 25 and aaid >= 0.35:
            out_res[gi] = (ka, ka / max(ks, 0.05), aaid)

    return sis_res, out_res


def _build_dosage_features(
    genes_df: pd.DataFrame,
    gids: list[str],
    cds_map: dict[str, str],
    prots: list[str],
    wgd_indices: list[int],
    paralog_stats: dict[int, list[tuple[float, float, float]]],
    sis_cds: dict[str, str],
    out_cds: dict[str, str],
    hom_burden: dict[int, tuple[int, int, int]],
    sis_prots_map: dict[str, str] | None = None,
    out_prots_map: dict[str, str] | None = None,
    rates: dict[str, Any] | None = None,
) -> np.ndarray:
    if not wgd_indices:
        return np.zeros((0, 51), dtype=float)

    sis_map, out_map = _ortholog_constraint_dual(
        gids,
        cds_map,
        prots,
        wgd_indices,
        sis_cds,
        out_cds,
        sis_prots_map,
        out_prots_map,
        fs_panel_idx=rates.get("fs_panel_idx") if rates else None,
        fo_panel_idx=rates.get("fo_panel_idx") if rates else None,
        sis_ids_pre=rates.get("sis_ids") if rates else None,
        out_ids_pre=rates.get("out_ids") if rates else None,
        fs_cache=rates.get("fs_cache") if rates else None,
        fo_cache=rates.get("fo_cache") if rates else None,
    )
    starts = genes_df["start_bp"].to_numpy(dtype=float)
    ends = genes_df["end_bp"].to_numpy(dtype=float)

    rows: list[list[float]] = []
    for i in wgd_indices:
        cds = cds_map.get(gids[i], "")
        pr = prots[i]
        l_cds = max(len(cds), 1)
        l_prot = max(len(pr), 1)
        span = max(1.0, abs(ends[i] - starts[i]))
        span_ratio = span / l_cds

        p_lst = paralog_stats.get(i)
        if p_lst:
            kas = [x[0] for x in p_lst]
            kakss = [x[1] for x in p_lst]
            aas = [x[2] for x in p_lst]
            min_ka = min(kas)
            mean_ka = sum(kas) / len(kas)
            min_kaks = min(kakss)
            max_aa = max(aas)
            n_wgd_p = len(p_lst)
            wgd_deg = math.log1p(n_wgd_p)
        else:
            min_ka = mean_ka = min_kaks = max_aa = float("nan")
            n_wgd_p = 0
            wgd_deg = 0.0

        n_hom, n_tan, n_ssd = hom_burden.get(i, (0, 0, 0))
        wgd_ratio = n_wgd_p / max(n_hom, 1)
        tan_ratio = n_tan / max(n_hom, 1)
        ssd_ratio = n_ssd / max(n_hom, 1)

        s_info = sis_map.get(i)
        has_sis = 1.0 if s_info is not None else 0.0
        sis_ka, sis_kaks, sis_aa = s_info if s_info is not None else (float("nan"), float("nan"), float("nan"))

        o_info = out_map.get(i)
        has_out = 1.0 if o_info is not None else 0.0
        out_ka, out_kaks, out_aa = o_info if o_info is not None else (float("nan"), float("nan"), float("nan"))

        aa_f = [pr.count(a) / l_prot for a in AA_ALPHABET]
        hydro = aa_f[0] + aa_f[7] + aa_f[9] + aa_f[10] + aa_f[17]
        neg_c = aa_f[2] + aa_f[3]
        pos_c = aa_f[8] + aa_f[14]
        charged = neg_c + pos_c
        arom = aa_f[4] + aa_f[18] + aa_f[19]
        polar = aa_f[11] + aa_f[13] + aa_f[15] + aa_f[16]
        pro = aa_f[12]
        gly = aa_f[5]
        cys = aa_f[1]

        feat = [
            math.log1p(l_cds),
            math.log1p(span),
            math.log1p(span_ratio),
            min_ka,
            mean_ka,
            min_kaks,
            max_aa,
            wgd_deg,
            has_sis,
            sis_ka,
            sis_kaks,
            sis_aa,
            has_out,
            out_ka,
            out_kaks,
            out_aa,
            hydro,
            charged,
            pos_c,
            neg_c,
            arom,
            polar,
            pro,
            gly,
            cys,
            math.log1p(n_hom),
            math.log1p(n_tan),
            math.log1p(n_ssd),
            wgd_ratio,
            tan_ratio,
            ssd_ratio,
        ] + aa_f
        rows.append(feat)

    X = np.array(rows, dtype=float)
    for col in range(X.shape[1]):
        vals = X[:, col]
        valid = np.isfinite(vals)
        if np.sum(valid) >= 2:
            mu = float(np.mean(vals[valid]))
            sd = float(np.std(vals[valid]))
            X[valid, col] = (vals[valid] - mu) / sd if sd > 1e-6 else 0.0
    return X


def _compute_train_hom_burden(
    g_df: pd.DataFrame,
    prots: list[str],
    wgd_indices: list[int],
    wgd_adj: dict[int, set[int]],
) -> dict[int, tuple[int, int, int]]:
    """Vectorized asymmetric A[wgd_indices] @ A.T to extract exact step=1 SSD burden on training WGD genes."""
    A = _build_kmer6_csr(prots, max_freq=200)
    if A.shape[1] == 0 or not wgd_indices:
        return {}
    S_sub = (A[wgd_indices] @ A.T).tocsr()

    chrs = g_df["chrom"].astype(str).tolist()
    ords = g_df["gene_order"].to_numpy(dtype=np.int32)
    chr_map: dict[str, int] = {}
    chr_id = np.array([chr_map.setdefault(c, len(chr_map)) for c in chrs], dtype=np.int32)

    burden: dict[int, tuple[int, int, int]] = {}
    indptr, indices, data = S_sub.indptr, S_sub.indices, S_sub.data
    for r_idx, gi in enumerate(wgd_indices):
        s_i, e_i = indptr[r_idx], indptr[r_idx + 1]
        if s_i == e_i:
            continue
        cols_i = indices[s_i:e_i]
        vals_i = data[s_i:e_i]
        hm = (cols_i != gi) & (vals_i >= 4)
        if not np.any(hm):
            continue
        hc = cols_i[hm]
        n_hom = int(len(hc))
        n_tan = int(np.sum((chr_id[hc] == chr_id[gi]) & (np.abs(ords[hc] - ords[gi]) <= 10)))
        wa = wgd_adj.get(gi, set())
        n_ssd = sum(1 for j in hc.tolist() if j not in wa)
        burden[gi] = (n_hom, n_tan, n_ssd)
    return burden


def _train_dosage_classifier(train_root: Path) -> tuple[Any, ...] | None:
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    for sp_dir in sorted(train_root.iterdir()):
        if not sp_dir.is_dir() or not (sp_dir / "train_gene_labels.parquet").exists():
            continue
        g_df = pd.read_parquet(sp_dir / "genes.parquet").reset_index(drop=True)
        lbl = pd.read_parquet(sp_dir / "train_gene_labels.parquet")
        wp = pd.read_parquet(sp_dir / "train_wgd_pairs.parquet")
        m = g_df[["gene_id"]].merge(lbl, on="gene_id", how="left")
        wgd_mask = (m["dup_mode"] == "WGD_OHNOLOG").to_numpy()
        wgd_indices = np.where(wgd_mask)[0].tolist()
        if len(wgd_indices) < 20:
            continue

        gids = g_df["gene_id"].astype(str).tolist()
        gid2idx = {g: i for i, g in enumerate(gids)}
        cds = _load_fasta(sp_dir / "cds_sequences.fa")
        sis = _load_fasta(sp_dir / "sister_cds.fa")
        out = _load_fasta(sp_dir / "outgroup_cds.fa")
        prots = [_translate(cds.get(g, "")) for g in gids]

        paralog_stats: dict[int, list[tuple[float, float, float]]] = defaultdict(list)
        wgd_adj: dict[int, set[int]] = defaultdict(set)
        for ga, gb, ks, ka, aaid in zip(wp["gene_a"], wp["gene_b"], wp["ks"], wp["ka"], wp["aa_identity"]):
            ia, ib = gid2idx.get(str(ga), -1), gid2idx.get(str(gb), -1)
            kaks = float(ka) / max(float(ks), 0.05)
            item = (float(ka), kaks, float(aaid))
            if ia >= 0:
                paralog_stats[ia].append(item)
            if ib >= 0:
                paralog_stats[ib].append(item)
            if ia >= 0 and ib >= 0:
                wgd_adj[ia].add(ib)
                wgd_adj[ib].add(ia)

        hom_burden = _compute_train_hom_burden(g_df, prots, wgd_indices, wgd_adj)
        X_sp = _build_dosage_features(g_df, gids, cds, prots, wgd_indices, paralog_stats, sis, out, hom_burden)
        xs.append(X_sp)
        ys.append(m.loc[wgd_indices, "in_protein_complex"].to_numpy(dtype=int))

    if not xs:
        return None
    X_all = np.vstack(xs)
    y_all = np.concatenate(ys)
    if len(set(y_all.tolist())) < 2:
        return None

    pos_w = len(y_all) / (2.0 * max(float(np.sum(y_all == 1)), 1.0))
    neg_w = len(y_all) / (2.0 * max(float(np.sum(y_all == 0)), 1.0))
    sw = np.where(y_all == 1, pos_w, neg_w)

    hgb4 = HistGradientBoostingClassifier(
        max_depth=4,
        learning_rate=0.03,
        max_iter=220,
        min_samples_leaf=50,
        l2_regularization=12.0,
        random_state=42,
    )
    hgb4.fit(X_all, y_all, sample_weight=sw)

    hgb3 = HistGradientBoostingClassifier(
        max_depth=3,
        learning_rate=0.03,
        max_iter=300,
        min_samples_leaf=45,
        l2_regularization=10.0,
        random_state=17,
    )
    hgb3.fit(X_all, y_all, sample_weight=sw)

    et = make_pipeline(
        SimpleImputer(strategy="median"),
        ExtraTreesClassifier(
            n_estimators=320,
            max_depth=10,
            min_samples_leaf=15,
            class_weight="balanced",
            random_state=42,
        ),
    )
    et.fit(X_all, y_all)

    rf = make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestClassifier(
            n_estimators=260,
            max_depth=10,
            min_samples_leaf=15,
            class_weight="balanced",
            n_jobs=1,
            random_state=42,
        ),
    )
    rf.fit(X_all, y_all)

    lr = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=0.03, max_iter=500, class_weight="balanced"),
    )
    lr.fit(X_all, y_all)

    m1 = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(64, 32), alpha=3.0, max_iter=150, random_state=42),
    )
    m1.fit(X_all, y_all)
    m2 = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(96, 48), alpha=5.0, max_iter=150, random_state=7),
    )
    m2.fit(X_all, y_all)
    m3 = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(48, 24), alpha=2.0, max_iter=150, random_state=19),
    )
    m3.fit(X_all, y_all)
    return hgb4, hgb3, et, rf, lr, m1, m2, m3


def _cached_dosage(train_dir: Path):
    import hashlib
    import pickle
    import tempfile

    key = hashlib.md5(str(train_dir.resolve()).encode("utf-8")).hexdigest()[:12]
    cache_path = Path(tempfile.gettempdir()) / f"wgd_dosage_v5_s3_{key}.pkl"
    if cache_path.exists():
        try:
            with cache_path.open("rb") as fh:
                return pickle.load(fh)
        except Exception:
            pass
    models = _train_dosage_classifier(train_dir)
    if models is not None:
        try:
            with cache_path.open("wb") as fh:
                pickle.dump(models, fh, protocol=4)
        except Exception:
            pass
    return models


def _rescue_residual_singletons_k5(
    gids: list[str],
    chrs: list[str],
    ords: np.ndarray,
    cds_map: dict[str, str],
    prots: list[str],
    p_km: np.ndarray,
    p_pj: np.ndarray,
    wgd_gene_idx: set[int],
    best_hom: dict[int, tuple[int, int]],
    min_cnt: int = 4,
    max_freq: int = 55,
) -> None:
    """Codon-verified residual k=5 homology pass on predicted SINGLETONs via chunked sparse Gustavson P@PT."""
    n_g = len(gids)
    sing_idx = [i for i in range(n_g) if i not in wgd_gene_idx and i not in best_hom]
    if not sing_idx or len(p_km) == 0:
        return
    sing_arr = np.asarray(sing_idx, dtype=np.int32)
    is_sing = np.zeros(n_g, dtype=bool)
    is_sing[sing_arr] = True

    chg = np.flatnonzero(np.concatenate(([True], p_km[1:] != p_km[:-1], [True])))
    lens = np.diff(chg)
    ok_r = np.flatnonzero((lens >= 2) & (lens <= max_freq))
    if len(ok_r) == 0:
        return
    starts = chg[ok_r]
    counts = lens[ok_r]
    n_p = len(p_pj) + 1
    mask = np.bincount(starts, minlength=n_p) - np.bincount(starts + counts, minlength=n_p)
    kp = np.cumsum(mask[:-1]) > 0
    rows = p_pj[kp]
    cols = np.repeat(np.arange(len(counts), dtype=np.int32), counts)
    P = sparse.csr_matrix((np.ones(len(rows), dtype=np.int32), (rows, cols)), shape=(n_g, len(counts)))
    PT = P.T.tocsr()

    top_pairs: list[tuple[int, int, int]] = []
    bs = 1024
    for s in range(0, len(sing_arr), bs):
        q_blk = sing_arr[s : s + bs]
        C = P[q_blk] @ PT
        indptr, indices, data = C.indptr, C.indices, C.data
        for r_loc, gi_np in enumerate(q_blk):
            a, b = indptr[r_loc], indptr[r_loc + 1]
            if a == b:
                continue
            gi = int(gi_np)
            ci = indices[a:b]
            vi = data[a:b]
            m = (ci != gi) & (vi >= min_cnt)
            if not m.any():
                continue
            ci_m = ci[m]
            vi_m = vi[m]
            mx = int(vi_m.max())
            gj = int(ci_m[vi_m == mx].min())
            top_pairs.append((gi, gj, mx))
    del P, PT

    for gi, gj, cnt in top_pairs:
        _, _, aa, val, cov, _ = _codon_ks_ka_both(
            cds_map.get(gids[gi], ""), prots[gi], cds_map.get(gids[gj], ""), prots[gj], min_valid=15
        )
        if val >= 22 and aa >= 0.36 and cov >= 0.12:
            d_sc = abs(int(ords[gi]) - int(ords[gj])) if chrs[gi] == chrs[gj] else 999_999
            best_hom[gi] = (cnt, d_sc)


_MURPHY10_GROUPS = ("LVIM", "FYW", "KR", "DE", "H", "ST", "NQ", "AG", "P", "C")
_MURPHY10_LUT = np.zeros(256, dtype=np.uint32)
for _mgi, _mgrp in enumerate(_MURPHY10_GROUPS, start=1):
    for _mch in _mgrp:
        _MURPHY10_LUT[ord(_mch)] = _mgi


def _red_enc_prot(prot: str) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Encode a protein into Murphy-10 reduced 5-mer features (cached across red_k7/red_k6)."""
    la = len(prot)
    if la < 30:
        return None
    ba = np.frombuffer(prot.encode("ascii", "replace"), dtype=np.uint8)
    ra = _MURPHY10_LUT[ba]
    ma = la - 4
    va = ra[:ma] > 0
    va &= ra[1 : ma + 1] > 0
    va &= ra[2 : ma + 2] > 0
    va &= ra[3 : ma + 3] > 0
    va &= ra[4 : ma + 4] > 0
    if not va.any():
        return None
    ca = ra[:ma][va].astype(np.int32)
    ca = ca * 11 + ra[1 : ma + 1][va].astype(np.int32)
    ca = ca * 11 + ra[2 : ma + 2][va].astype(np.int32)
    ca = ca * 11 + ra[3 : ma + 3][va].astype(np.int32)
    ca = ca * 11 + ra[4 : ma + 4][va].astype(np.int32)
    ia = np.flatnonzero(va).astype(np.int32)
    return la, ba, ra, ca, ia


def _red_diag_verify(
    pa: str,
    pb: str,
    enc_a: tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
    enc_b: tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
    sorted_b: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[int, float, float, float]:
    """Verify remote homolog candidate via Murphy-10 reduced 5-mer diagonal vote + exact/reduced AA identity."""
    if enc_a is None:
        enc_a = _red_enc_prot(pa)
    if enc_a is None:
        return 0, 0.0, 0.0, 0.0
    if enc_b is None:
        enc_b = _red_enc_prot(pb)
    if enc_b is None:
        return 0, 0.0, 0.0, 0.0
    la, ba, ra, ca, ia = enc_a
    lb, bb, rb, cb, ib = enc_b
    if sorted_b is not None:
        cbs, ibs = sorted_b
    else:
        ob = np.argsort(cb)
        cbs, ibs = cb[ob], ib[ob]
    pos = np.searchsorted(cbs, ca)
    ok = pos < len(cbs)
    hm = np.zeros(len(ca), dtype=bool)
    hm[ok] = cbs[pos[ok]] == ca[ok]
    if not hm.any():
        return 0, 0.0, 0.0, 0.0
    d = int(np.argmax(np.bincount(ibs[pos[hm]] - ia[hm] + la))) - la
    i0 = -d if d < 0 else 0
    j0 = d if d > 0 else 0
    nc = min(la - i0, lb - j0)
    if nc < 25:
        return 0, 0.0, 0.0, 0.0
    aa_a = ba[i0 : i0 + nc]
    aa_b = bb[j0 : j0 + nc]
    mt_exact = (aa_a == aa_b) & (aa_a != 88)  # 88 == ord('X')
    ra_s = ra[i0 : i0 + nc]
    mt_red = (ra_s == rb[j0 : j0 + nc]) & (ra_s > 0)
    pref = np.concatenate(([0], np.cumsum(mt_red)))
    idx = np.arange(nc)
    w = pref[np.minimum(nc, idx + 8)] - pref[np.maximum(0, idx - 7)]
    keep = w >= 8
    nv = int(keep.sum())
    if nv < 20:
        return nv, 0.0, 0.0, 0.0
    return nv, float(mt_exact[keep].mean()), float(mt_red[keep].mean()), nv / max(min(la, lb), 1)


def _rescue_residual_singletons_red_k(
    gids: list[str],
    chrs: list[str],
    ords: np.ndarray,
    prots: list[str],
    wgd_gene_idx: set[int],
    best_hom: dict[int, tuple[int, int]],
    k: int = 7,
    min_cnt: int = 5,
    max_freq: int = 50,
    min_nv: int = 30,
    min_ex: float = 0.25,
    min_rd: float = 0.45,
    min_cov: float = 0.15,
    topn: int = 3,
    pre_murphy: tuple[np.ndarray, np.ndarray] | None = None,
    enc_cache: dict[int, tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None] | None = None,
    sort_cache: dict[int, tuple[np.ndarray, np.ndarray]] | None = None,
) -> None:
    """Rescue remote divergent SSD homologs miscalled as SINGLETON via Murphy-10 reduced k-mer + diag verification."""
    sing_idx = [i for i in range(len(gids)) if i not in wgd_gene_idx and i not in best_hom]
    if not sing_idx or not prots:
        return
    if pre_murphy is not None:
        arr, g_idx_full = pre_murphy
    else:
        joined = "|".join(prots)
        raw = np.frombuffer(joined.encode("ascii", "replace"), dtype=np.uint8)
        arr = _MURPHY10_LUT[raw]
        g_idx_full = np.cumsum(raw == 124, dtype=np.int32)
    if len(arr) < k:
        return
    g_idx = g_idx_full[: -(k - 1)]
    m = len(arr) - k + 1
    v = arr[:m] > 0
    for t in range(1, k):
        v &= arr[t : m + t] > 0
    if not v.any():
        return
    km = arr[:m][v].astype(np.uint32)
    for t in range(1, k):
        km = km * 11 + arr[t : m + t][v].astype(np.uint32)
    g_v = g_idx[v]

    is_sing = np.zeros(len(gids), dtype=bool)
    is_sing[sing_idx] = True
    # Exact bitset pre-filter on singleton k-mers (eliminates non-singleton-only k-mers before global sort!)
    qm_raw = is_sing[g_v]
    if not qm_raw.any():
        return
    if k in (6, 7):
        n_bits = 1 << 21 if k == 6 else 1 << 25
        mask_b = np.uint32(n_bits - 1)
        s_bits = np.zeros(n_bits >> 5, dtype=np.uint32)
        qk_h = km[qm_raw] & mask_b
        np.bitwise_or.at(s_bits, qk_h >> 5, np.uint32(1) << (qk_h & 31))
        km_h = km & mask_b
        keep_b = (s_bits[km_h >> 5] & (np.uint32(1) << (km_h & 31))) != 0
        km = km[keep_b]
        g_v = g_v[keep_b]

    packed = (km.astype(np.uint64) << 32) | g_v.astype(np.uint64)
    packed.sort()
    uniq = packed[np.concatenate(([True], packed[1:] != packed[:-1]))]
    r_km = (uniq >> 32).astype(np.uint32)
    r_pj = (uniq & np.uint64(0xFFFFFFFF)).astype(np.int32)

    n_g = len(gids)
    sing_arr = np.asarray(sing_idx, dtype=np.int32)
    chg = np.flatnonzero(np.concatenate(([True], r_km[1:] != r_km[:-1], [True])))
    lens = np.diff(chg)
    ok_r = np.flatnonzero((lens >= 2) & (lens <= max_freq))
    if len(ok_r) == 0:
        return
    starts = chg[ok_r]
    counts = lens[ok_r]
    n_p = len(r_pj) + 1
    mask = np.bincount(starts, minlength=n_p) - np.bincount(starts + counts, minlength=n_p)
    kp = np.cumsum(mask[:-1]) > 0
    rows = r_pj[kp]
    cols = np.repeat(np.arange(len(counts), dtype=np.int32), counts)
    P = sparse.csr_matrix((np.ones(len(rows), dtype=np.int32), (rows, cols)), shape=(n_g, len(counts)))
    PT = P.T.tocsr()

    if enc_cache is None:
        enc_cache = {}
    if sort_cache is None:
        sort_cache = {}
    cand_groups: list[tuple[int, list[tuple[int, int]]]] = []
    bs = 1024
    for s in range(0, len(sing_arr), bs):
        q_blk = sing_arr[s : s + bs]
        C = P[q_blk] @ PT
        indptr, indices, data = C.indptr, C.indices, C.data
        for r_loc, gi_np in enumerate(q_blk):
            a, b = indptr[r_loc], indptr[r_loc + 1]
            if a == b:
                continue
            gi = int(gi_np)
            ci = indices[a:b]
            vi = data[a:b]
            m = (ci != gi) & (vi >= min_cnt)
            if not m.any():
                continue
            ci_m = ci[m]
            vi_m = vi[m]
            if len(vi_m) > topn:
                oi = np.lexsort((ci_m, -vi_m))[:topn]
                cands_i = [(int(ci_m[t]), int(vi_m[t])) for t in oi]
            else:
                oi = np.lexsort((ci_m, -vi_m))
                cands_i = [(int(ci_m[t]), int(vi_m[t])) for t in oi]
            cand_groups.append((gi, cands_i))
    del P, PT

    for gi, cands_i in cand_groups:
        if gi in enc_cache:
            ea = enc_cache[gi]
        else:
            ea = _red_enc_prot(prots[gi])
            enc_cache[gi] = ea
        if ea is None:
            continue
        best_hit: tuple[int, int] | None = None
        for gj, cnt in cands_i:
            if gj in enc_cache:
                eb = enc_cache[gj]
            else:
                eb = _red_enc_prot(prots[gj])
                enc_cache[gj] = eb
            if eb is None:
                continue
            sb = sort_cache.get(gj)
            if sb is None:
                cb_arr = eb[3]
                ob = np.argsort(cb_arr)
                sb = (cb_arr[ob], eb[4][ob])
                sort_cache[gj] = sb
            nv, ex_id, rd_id, cov = _red_diag_verify(prots[gi], prots[gj], enc_a=ea, enc_b=eb, sorted_b=sb)
            if nv >= min_nv and ex_id >= min_ex and rd_id >= min_rd and cov >= min_cov:
                d_sc = abs(int(ords[gi]) - int(ords[gj])) if chrs[gi] == chrs[gj] else 999_999
                if best_hit is None or d_sc < best_hit[1]:
                    best_hit = (cnt, d_sc)
        if best_hit is not None:
            best_hom[gi] = best_hit


def _s3v9_mask_complex_prior(
    cplx_df: pd.DataFrame,
    seed: int = 202612,
    frac: float = 0.50,
    invert: bool = False,
) -> tuple[pd.DataFrame, set[str]]:
    """Deterministically mask frac of unique cluster_ids (or its exact complement)."""
    if cplx_df.empty or frac <= 0.0:
        return cplx_df.copy(), set()
    clusters = sorted(cplx_df["cluster_id"].astype(str).unique().tolist())
    if len(clusters) < 2:
        return cplx_df.copy(), set()
    rng = np.random.default_rng(seed)
    n_mask = max(1, min(len(clusters) - 1, int(round(len(clusters) * frac))))
    chosen = set(rng.choice(clusters, size=n_mask, replace=False).tolist())
    masked_cl = (set(clusters) - chosen) if invert else chosen
    is_cl_masked = cplx_df["cluster_id"].astype(str).isin(masked_cl)
    masked_genes = set(cplx_df.loc[is_cl_masked, "gene_id"].astype(str)).union(
        set(cplx_df.loc[is_cl_masked, "partner_gene_id"].astype(str))
    )
    kept_df = cplx_df.loc[~is_cl_masked].reset_index(drop=True)
    return kept_df, masked_genes


def _s3v9_rank_against_ref(vals: np.ndarray, ref_mask: np.ndarray) -> np.ndarray:
    """Percentile rank of every entry in vals relative to finite entries of vals[ref_mask]."""
    a = np.asarray(vals, dtype=np.float32)
    out = np.full(len(a), 0.5, dtype=np.float32)
    v_all = np.isfinite(a)
    v_ref = v_all & ref_mask
    if int(v_ref.sum()) < 2:
        v_ref = v_all
    if int(v_ref.sum()) < 2:
        return out
    ref_sorted = np.sort(a[v_ref])
    pos = np.searchsorted(ref_sorted, a[v_all], side="left").astype(np.float32)
    out[v_all] = np.clip(pos / float(len(ref_sorted)), 0.0, 1.0)
    return out


def _s3v9_build_gene_context(
    rna_df: pd.DataFrame,
    pairs_df: pd.DataFrame,
    genes_df: pd.DataFrame | None = None,
    cds_map: dict[str, str] | None = None,
    prots: list[str] | None = None,
    gids_genome: list[str] | None = None,
    paralog_stats: dict[int, list[tuple[float, float, float]]] | None = None,
    target_gids_filter: set[str] | None = None,
) -> dict[str, Any]:
    """Compute complex-independent expression, co-expression topology, sister, and evo arrays."""
    mc_cols = [c for c in rna_df.columns if c != "gene_id"]
    mc_to_ci = {c: j for j, c in enumerate(mc_cols)}
    gids = rna_df["gene_id"].astype(str).to_numpy()
    gid2ri = {g: i for i, g in enumerate(gids)}
    n_g = len(gids)
    n_mc = len(mc_cols)

    mat = np.nan_to_num(rna_df[mc_cols].to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    active = (mat > 0.5).astype(np.float32)
    mu = mat.mean(axis=1)
    sd = mat.std(axis=1)
    safe_sd = np.where(sd > 1e-8, sd, 1.0)
    zmat = (mat - mu[:, None]) / safe_sd[:, None]
    z_unit = zmat / math.sqrt(max(n_mc, 1))
    breadth = active.mean(axis=1)

    q10 = np.quantile(mat, 0.10, axis=1).astype(np.float32)
    q25 = np.quantile(mat, 0.25, axis=1).astype(np.float32)
    q50 = np.quantile(mat, 0.50, axis=1).astype(np.float32)
    q75 = np.quantile(mat, 0.75, axis=1).astype(np.float32)
    q90 = np.quantile(mat, 0.90, axis=1).astype(np.float32)
    mx = mat.max(axis=1)
    pos_mu = (mat * active).sum(axis=1) / np.maximum(active.sum(axis=1), 1.0)
    cv = sd / np.maximum(mu, 1e-6)
    skew = ((zmat ** 3).mean(axis=1)).astype(np.float32)
    iqr = (q75 - q25).astype(np.float32)

    # Identify WGD ohnolog pool (reference distribution for within-species percentile ranking)
    wgd_ri_set: set[int] = set()
    sis_adj: dict[int, list[int]] = defaultdict(list)
    seen_s: set[tuple[int, int]] = set()
    if pairs_df is not None and not pairs_df.empty and "gene_a" in pairs_df.columns and "gene_b" in pairs_df.columns:
        for ga, gb in zip(pairs_df["gene_a"].astype(str).tolist(), pairs_df["gene_b"].astype(str).tolist()):
            ia = gid2ri.get(ga)
            ib = gid2ri.get(gb)
            if ia is not None:
                wgd_ri_set.add(ia)
            if ib is not None:
                wgd_ri_set.add(ib)
            if ia is not None and ib is not None and ia != ib:
                ek = (ia, ib) if ia < ib else (ib, ia)
                if ek not in seen_s:
                    seen_s.add(ek)
                    sis_adj[ia].append(ib)
                    sis_adj[ib].append(ia)

    ref_mask = np.zeros(n_g, dtype=bool)
    if wgd_ri_set:
        ref_mask[np.fromiter(wgd_ri_set, dtype=np.int32)] = True
    else:
        ref_mask = (sd > 1e-6) & (active.sum(axis=1) >= 2)

    # Query genes for full-genome co-expression topology (WGD pool + any explicit targets)
    q_set = set(wgd_ri_set)
    if target_gids_filter:
        for g in target_gids_filter:
            ri = gid2ri.get(g)
            if ri is not None:
                q_set.add(ri)
    if not q_set:
        q_ris = np.flatnonzero((sd > 1e-6) & (active.sum(axis=1) >= 2)).astype(np.int32)
    else:
        q_ris = np.asarray(sorted(q_set), dtype=np.int32)
    # Keep inference bounded on ultra-large polyploids while covering all WGD genes
    if len(q_ris) > 32000:
        wgd_sorted = np.asarray(sorted(wgd_ri_set), dtype=np.int32)
        q_ris = wgd_sorted[:32000] if len(wgd_sorted) > 0 else q_ris[:32000]

    n_q = len(q_ris)
    ri_to_q = np.full(n_g, -1, dtype=np.int32)
    if n_q > 0:
        ri_to_q[q_ris] = np.arange(n_q, dtype=np.int32)

    # Full-genome chunked Pearson co-expression topology (peak chunk RAM ~80 MB)
    exp_idx = np.flatnonzero((sd > 1e-6) & (active.sum(axis=1) >= 2)).astype(np.int32)
    g_to_exp = {int(g): k for k, g in enumerate(exp_idx)}
    k_max = min(50, max(len(exp_idx) - 1, 1))
    top_vals = np.zeros((n_q, k_max), dtype=np.float32)
    top_nbrs = np.zeros((n_q, k_max), dtype=np.int32)
    deg_03 = np.zeros(n_q, dtype=np.float32)
    deg_045 = np.zeros(n_q, dtype=np.float32)
    deg_06 = np.zeros(n_q, dtype=np.float32)
    deg_075 = np.zeros(n_q, dtype=np.float32)
    deg_neg045 = np.zeros(n_q, dtype=np.float32)
    mean_abs_corr = np.zeros(n_q, dtype=np.float32)
    std_corr = np.zeros(n_q, dtype=np.float32)

    if n_q > 0 and len(exp_idx) > 2:
        Z_exp = z_unit[exp_idx]
        n_exp = len(exp_idx)
        _used_mps = False
        if n_q * n_exp >= 20_000_000:
            try:
                import torch

                if torch.backends.mps.is_available():
                    _dev = "mps"
                    Zt = torch.from_numpy(Z_exp).to(_dev)
                    Qt = torch.from_numpy(z_unit[q_ris]).to(_dev)
                    tv_t = torch.empty((n_q, k_max), dtype=torch.float32, device=_dev)
                    ti_t = torch.empty((n_q, k_max), dtype=torch.int64, device=_dev)
                    d30_t = torch.empty(n_q, dtype=torch.float32, device=_dev)
                    d45_t = torch.empty(n_q, dtype=torch.float32, device=_dev)
                    d60_t = torch.empty(n_q, dtype=torch.float32, device=_dev)
                    d75_t = torch.empty(n_q, dtype=torch.float32, device=_dev)
                    dn45_t = torch.empty(n_q, dtype=torch.float32, device=_dev)
                    ma_t = torch.empty(n_q, dtype=torch.float32, device=_dev)
                    sc_t = torch.empty(n_q, dtype=torch.float32, device=_dev)
                    bs = 512
                    for s in range(0, n_q, bs):
                        e = min(s + bs, n_q)
                        ris_b = q_ris[s:e]
                        Cb = Qt[s:e] @ Zt.T
                        sr_l: list[int] = []
                        sc_l: list[int] = []
                        for r_loc, gi in enumerate(ris_b):
                            ke = g_to_exp.get(int(gi))
                            if ke is not None:
                                sr_l.append(r_loc)
                                sc_l.append(ke)
                        if sr_l:
                            sr_i = torch.tensor(sr_l, dtype=torch.long, device=_dev)
                            sc_i = torch.tensor(sc_l, dtype=torch.long, device=_dev)
                            Cb[sr_i, sc_i] = 0.0
                        ma_t[s:e] = Cb.abs().mean(dim=1)
                        sc_t[s:e] = Cb.std(dim=1, unbiased=False)
                        d30_t[s:e] = (Cb > 0.30).to(torch.float32).mean(dim=1)
                        d45_t[s:e] = (Cb > 0.45).to(torch.float32).mean(dim=1)
                        d60_t[s:e] = (Cb > 0.60).to(torch.float32).mean(dim=1)
                        d75_t[s:e] = (Cb > 0.75).to(torch.float32).mean(dim=1)
                        dn45_t[s:e] = (Cb < -0.45).to(torch.float32).mean(dim=1)
                        if sr_l:
                            Cb[sr_i, sc_i] = -2.0
                        tv_b, ti_b = torch.topk(Cb, k_max, dim=1)
                        tv_t[s:e] = tv_b
                        ti_t[s:e] = ti_b
                    mean_abs_corr[:] = ma_t.cpu().numpy()
                    std_corr[:] = sc_t.cpu().numpy()
                    deg_03[:] = d30_t.cpu().numpy()
                    deg_045[:] = d45_t.cpu().numpy()
                    deg_06[:] = d60_t.cpu().numpy()
                    deg_075[:] = d75_t.cpu().numpy()
                    deg_neg045[:] = dn45_t.cpu().numpy()
                    top_vals[:] = tv_t.cpu().numpy()
                    top_nbrs[:] = exp_idx[ti_t.cpu().numpy()]
                    del Zt, Qt, tv_t, ti_t, d30_t, d45_t, d60_t, d75_t, dn45_t, ma_t, sc_t
                    _used_mps = True
            except Exception:
                _used_mps = False
        if not _used_mps:
            inv_ne = np.float32(1.0 / n_exp)
            bs = 256
            for s in range(0, n_q, bs):
                e = min(s + bs, n_q)
                ris_b = q_ris[s:e]
                Cb = z_unit[ris_b] @ Z_exp.T
                sr_l = []
                sc_l = []
                for r_loc, gi in enumerate(ris_b):
                    ke = g_to_exp.get(int(gi))
                    if ke is not None:
                        Cb[r_loc, ke] = 0.0
                        sr_l.append(r_loc)
                        sc_l.append(ke)
                sum_c = Cb.sum(axis=1, dtype=np.float64)
                sum_sq = np.einsum("ij,ij->i", Cb, Cb)
                mean_c = sum_c * inv_ne
                std_corr[s:e] = np.sqrt(np.maximum(sum_sq * inv_ne - mean_c * mean_c, 0.0)).astype(np.float32)
                mean_abs_corr[s:e] = np.abs(Cb).sum(axis=1) * inv_ne
                c30 = (Cb > 0.30).sum(axis=1)
                c45 = (Cb > 0.45).sum(axis=1)
                c60 = (Cb > 0.60).sum(axis=1)
                c75 = (Cb > 0.75).sum(axis=1)
                deg_03[s:e] = c30 * inv_ne
                deg_045[s:e] = c45 * inv_ne
                deg_06[s:e] = c60 * inv_ne
                deg_075[s:e] = c75 * inv_ne
                deg_neg045[s:e] = (Cb < -0.45).sum(axis=1) * inv_ne
                if sr_l:
                    Cb[sr_l, sc_l] = -2.0
                for r_loc in range(e - s):
                    row = Cb[r_loc]
                    if c75[r_loc] >= k_max:
                        c_idx = np.flatnonzero(row > 0.75)
                    elif c60[r_loc] >= k_max:
                        c_idx = np.flatnonzero(row > 0.60)
                    elif c45[r_loc] >= k_max:
                        c_idx = np.flatnonzero(row > 0.45)
                    elif c30[r_loc] >= k_max:
                        c_idx = np.flatnonzero(row > 0.30)
                    else:
                        c_idx = np.argpartition(row, -k_max)[-k_max:]
                    vals = row[c_idx]
                    if len(vals) > k_max:
                        p = np.argpartition(vals, -k_max)[-k_max:]
                        c_idx = c_idx[p]
                        vals = vals[p]
                    oi = np.argsort(-vals)
                    top_vals[s + r_loc] = vals[oi]
                    top_nbrs[s + r_loc] = exp_idx[c_idx[oi]]

    # Neighbor summary stats (gene-level) & metacell-level neighbor activity
    k10 = min(10, k_max)
    k20 = min(20, k_max)
    k5 = min(5, k_max)
    topo_raw_names = (
        "top1", "top5", "top10", "top20", "top50", "drop_1_10", "drop_5_50",
        "deg_03", "deg_045", "deg_06", "deg_075", "deg_neg045",
        "mean_abs_corr", "std_corr",
        "nbr10_mu", "nbr20_mu", "nbr10_br", "nbr20_br", "nbr10_cv",
        "cliq15_act_cos", "cliq5_corr", "cliq10_corr", "cliq10_min", "mut20_frac",
    )
    topo_full = {nm: np.full(n_g, np.nan, dtype=np.float32) for nm in topo_raw_names}
    nbr10_act_mat = np.zeros((n_q, n_mc), dtype=np.float32)
    nbr20_act_mat = np.zeros((n_q, n_mc), dtype=np.float32)
    nbr10_expr_mat = np.zeros((n_q, n_mc), dtype=np.float32)
    nbr_cor10 = np.zeros((n_q, min(10, k_max)), dtype=np.float32)
    if n_q > 0 and len(exp_idx) > 2:
        t_nbr10_mu = mu[top_nbrs[:, :k10]].mean(axis=1)
        t_nbr20_mu = mu[top_nbrs[:, :k20]].mean(axis=1)
        t_nbr10_br = breadth[top_nbrs[:, :k10]].mean(axis=1)
        t_nbr20_br = breadth[top_nbrs[:, :k20]].mean(axis=1)
        t_nbr10_cv = cv[top_nbrs[:, :k10]].mean(axis=1)
        # Binary-activation clique coherence + Pearson clique coherence (complex subunits form tight cliques!)
        k15_c = min(15, k_max)
        k10_c = min(10, k_max)
        k5_c = min(5, k_max)
        cliq15_act = np.full(n_q, np.nan, dtype=np.float32)
        cliq5_corr = np.full(n_q, np.nan, dtype=np.float32)
        cliq10_corr = np.full(n_q, np.nan, dtype=np.float32)
        cliq10_min = np.full(n_q, np.nan, dtype=np.float32)
        mut20_frac = np.full(n_q, np.nan, dtype=np.float32)
        if k15_c >= 2:
            a_norm = np.linalg.norm(active, axis=1)
            a_unit = active / np.where(a_norm > 1e-8, a_norm, 1.0)[:, None]
            tri15_m = ~np.eye(k15_c, dtype=bool)
            tri10_m = ~np.eye(k10_c, dtype=bool) if k10_c >= 2 else None
            tri5_m = ~np.eye(k5_c, dtype=bool) if k5_c >= 2 else None
            for s_c in range(0, n_q, 512):
                e_c = min(s_c + 512, n_q)
                A15 = a_unit[top_nbrs[s_c:e_c, :k15_c]]
                Ga15 = np.matmul(A15, A15.swapaxes(1, 2))
                cliq15_act[s_c:e_c] = Ga15[:, tri15_m].mean(axis=1)
                if k10_c >= 2 and tri10_m is not None:
                    Z10 = z_unit[top_nbrs[s_c:e_c, :k10_c]]
                    G10 = np.matmul(Z10, Z10.swapaxes(1, 2))
                    cliq10_corr[s_c:e_c] = G10[:, tri10_m].mean(axis=1)
                    cliq10_min[s_c:e_c] = G10[:, tri10_m].min(axis=1)
                    nbr_cor10[s_c:e_c] = np.einsum("ij,ikj->ik", z_unit[q_ris[s_c:e_c]], Z10)
                    if k5_c >= 2 and tri5_m is not None:
                        cliq5_corr[s_c:e_c] = G10[:, :k5_c, :k5_c][:, tri5_m].mean(axis=1)
            # Symmetric mutual kNN-20 reciprocity among WGD/query pool
            nbr20_q = ri_to_q[top_nbrs[:, :k20]]
            for qi_l in range(n_q):
                row_q = nbr20_q[qi_l]
                c_in = 0
                c_mut = 0
                for qj in row_q.tolist():
                    if qj >= 0:
                        c_in += 1
                        if qi_l in nbr20_q[qj]:
                            c_mut += 1
                mut20_frac[qi_l] = float(c_mut) / float(max(c_in, 1))
        vals_map = {
            "top1": top_vals[:, 0],
            "top5": top_vals[:, :k5].mean(axis=1),
            "top10": top_vals[:, :k10].mean(axis=1),
            "top20": top_vals[:, :k20].mean(axis=1),
            "top50": top_vals.mean(axis=1),
            "drop_1_10": top_vals[:, 0] - top_vals[:, k10 - 1],
            "drop_5_50": top_vals[:, :k5].mean(axis=1) - top_vals.mean(axis=1),
            "deg_03": deg_03,
            "deg_045": deg_045,
            "deg_06": deg_06,
            "deg_075": deg_075,
            "deg_neg045": deg_neg045,
            "mean_abs_corr": mean_abs_corr,
            "std_corr": std_corr,
            "nbr10_mu": t_nbr10_mu,
            "nbr20_mu": t_nbr20_mu,
            "nbr10_br": t_nbr10_br,
            "nbr20_br": t_nbr20_br,
            "nbr10_cv": t_nbr10_cv,
            "cliq15_act_cos": cliq15_act,
            "cliq5_corr": cliq5_corr,
            "cliq10_corr": cliq10_corr,
            "cliq10_min": cliq10_min,
            "mut20_frac": mut20_frac,
        }
        for nm, arr in vals_map.items():
            topo_full[nm][q_ris] = arr
        for s_n in range(0, n_q, 256):
            e_n = min(s_n + 256, n_q)
            nb20_b = top_nbrs[s_n:e_n, :k20]
            a_b = active[nb20_b]
            nbr10_act_mat[s_n:e_n] = a_b[:, :k10, :].mean(axis=1)
            nbr20_act_mat[s_n:e_n] = a_b.mean(axis=1)
            nbr10_expr_mat[s_n:e_n] = mat[nb20_b[:, :k10]].mean(axis=1)

    # WGD sister co-expression matrices (metacell-aligned!)
    sis_expr_mat = np.zeros((n_g, n_mc), dtype=np.float32)
    sis_act_mat = np.zeros((n_g, n_mc), dtype=np.float32)
    sis_act_frac_mat = np.zeros((n_g, n_mc), dtype=np.float32)
    sis_coexpr_g = np.full(n_g, -1.0, dtype=np.float32)
    sis_act_corr_max_mat = np.full((n_g, n_mc), -1.0, dtype=np.float32)
    sis_act_corr_mean_mat = np.full((n_g, n_mc), -1.0, dtype=np.float32)
    for gi, ss in sis_adj.items():
        s_arr = np.asarray(ss, dtype=np.int32)
        s_exp = mat[s_arr]
        s_act = active[s_arr]
        s_cor = z_unit[s_arr] @ z_unit[gi]
        sis_expr_mat[gi] = s_exp.max(axis=0)
        s_cnt = s_act.sum(axis=0)
        sis_act_mat[gi] = (s_cnt > 0.5).astype(np.float32)
        sis_act_frac_mat[gi] = s_cnt / float(len(s_arr))
        sis_coexpr_g[gi] = float(s_cor.max())
        masked_c = np.where(s_act > 0.5, s_cor[:, None], -2.0).max(axis=0)
        sis_act_corr_max_mat[gi] = np.where(s_cnt > 0.5, masked_c, -1.0)
        c_sum = (s_act * s_cor[:, None]).sum(axis=0)
        sis_act_corr_mean_mat[gi] = np.where(s_cnt > 0.5, c_sum / np.maximum(s_cnt, 1.0), -1.0)

    # Evolutionary & sequence features (aligned cleanly to rna gene order)
    n_wgd_p = np.zeros(n_g, dtype=np.float32)
    min_ka = np.full(n_g, np.nan, dtype=np.float32)
    min_ks = np.full(n_g, np.nan, dtype=np.float32)
    min_kaks = np.full(n_g, np.nan, dtype=np.float32)
    max_aa = np.full(n_g, np.nan, dtype=np.float32)
    par_acc: dict[int, list[tuple[float, float, float, float]]] = defaultdict(list)

    if pairs_df is not None and not pairs_df.empty:
        has_exact_cols = all(c in pairs_df.columns for c in ("ks", "ka", "aa_identity"))
        if has_exact_cols:
            for ga, gb, ks_v, ka_v, aa_v in zip(
                pairs_df["gene_a"].astype(str).tolist(),
                pairs_df["gene_b"].astype(str).tolist(),
                pairs_df["ks"].to_numpy(dtype=float),
                pairs_df["ka"].to_numpy(dtype=float),
                pairs_df["aa_identity"].to_numpy(dtype=float),
            ):
                kaks_v = float(ka_v) / max(float(ks_v), 0.05)
                item = (float(ka_v), float(ks_v), kaks_v, float(aa_v))
                for g in (ga, gb):
                    ri = gid2ri.get(g)
                    if ri is not None:
                        par_acc[ri].append(item)
        elif paralog_stats is not None and gids_genome is not None:
            ks_by_g: dict[str, list[float]] = defaultdict(list)
            if "pred_ks" in pairs_df.columns:
                for ga, gb, ks_v in zip(
                    pairs_df["gene_a"].astype(str).tolist(),
                    pairs_df["gene_b"].astype(str).tolist(),
                    pairs_df["pred_ks"].to_numpy(dtype=float),
                ):
                    ks_by_g[ga].append(float(ks_v))
                    ks_by_g[gb].append(float(ks_v))
            for gi_gen, items in paralog_stats.items():
                if 0 <= gi_gen < len(gids_genome) and items:
                    g_str = gids_genome[gi_gen]
                    ri = gid2ri.get(g_str)
                    if ri is None:
                        continue
                    ks_list = ks_by_g.get(g_str, [])
                    ks_min = min(ks_list) if ks_list else float("nan")
                    for ka_v, kaks_v, aa_v in items:
                        par_acc[ri].append((float(ka_v), ks_min, float(kaks_v), float(aa_v)))
        for ri, lst in par_acc.items():
            n_wgd_p[ri] = float(len(lst))
            min_ka[ri] = min(x[0] for x in lst)
            ks_vals = [x[1] for x in lst if math.isfinite(x[1])]
            if ks_vals:
                min_ks[ri] = min(ks_vals)
            min_kaks[ri] = min(x[2] for x in lst)
            max_aa[ri] = max(x[3] for x in lst)

    cds_len_arr = np.full(n_g, np.nan, dtype=np.float32)
    span_arr = np.full(n_g, np.nan, dtype=np.float32)
    gc_arr = np.full(n_g, np.nan, dtype=np.float32)
    hydro_arr = np.full(n_g, np.nan, dtype=np.float32)
    charged_arr = np.full(n_g, np.nan, dtype=np.float32)
    arom_arr = np.full(n_g, np.nan, dtype=np.float32)

    if genes_df is not None and not genes_df.empty:
        g_cds_col = genes_df["cds_len_bp"].to_numpy(dtype=np.float32) if "cds_len_bp" in genes_df.columns else None
        g_has_span = "start_bp" in genes_df.columns and "end_bp" in genes_df.columns
        if g_has_span:
            g_span_col = np.abs(
                genes_df["end_bp"].to_numpy(dtype=np.float32) - genes_df["start_bp"].to_numpy(dtype=np.float32)
            )
        for idx_g, g_str in enumerate(genes_df["gene_id"].astype(str).tolist()):
            ri = gid2ri.get(g_str)
            if ri is not None:
                if g_cds_col is not None:
                    cds_len_arr[ri] = g_cds_col[idx_g]
                if g_has_span:
                    span_arr[ri] = g_span_col[idx_g]

    if cds_map is not None:
        prot_by_gid: dict[str, str] | None = None
        if prots is not None and gids_genome is not None and len(prots) == len(gids_genome):
            prot_by_gid = dict(zip(gids_genome, prots))
        for ri in q_ris.tolist():
            g_str = gids[ri]
            seq = cds_map.get(g_str, "")
            if not seq:
                continue
            l_seq = len(seq)
            if not math.isfinite(float(cds_len_arr[ri])):
                cds_len_arr[ri] = float(l_seq)
            gc_arr[ri] = float(seq.count("G") + seq.count("C")) / max(float(l_seq), 1.0)
            pr = prot_by_gid.get(g_str) if prot_by_gid is not None else _translate(seq)
            if pr:
                lp = max(float(len(pr)), 1.0)
                hydro_arr[ri] = (pr.count("A") + pr.count("I") + pr.count("L") + pr.count("M") + pr.count("V")) / lp
                charged_arr[ri] = (pr.count("D") + pr.count("E") + pr.count("K") + pr.count("R")) / lp
                arom_arr[ri] = (pr.count("F") + pr.count("W") + pr.count("Y")) / lp

    # Precompute species-invariant WGD-pool percentile ranks for ALL gene-level features!
    expr_raw = {
        "mu": mu, "pos_mu": pos_mu, "sd": sd, "cv": cv, "skew": skew, "iqr": iqr,
        "q10": q10, "q25": q25, "q50": q50, "q75": q75, "q90": q90, "max": mx, "breadth": breadth,
    }
    evo_raw = {
        "min_ka": min_ka, "min_ks": min_ks, "min_kaks": min_kaks, "max_aa": max_aa,
        "wgd_deg": np.log1p(n_wgd_p).astype(np.float32),
        "cds_len": np.log1p(np.maximum(cds_len_arr, 0.0)).astype(np.float32),
        "span_ratio": np.log1p(np.maximum(span_arr, 1.0) / np.maximum(cds_len_arr, 1.0)).astype(np.float32),
        "gc": gc_arr, "hydro": hydro_arr, "charged": charged_arr, "arom": arom_arr,
    }
    ranked_expr = {k: _s3v9_rank_against_ref(v, ref_mask) for k, v in expr_raw.items()}
    ranked_topo = {k: _s3v9_rank_against_ref(v, ref_mask) for k, v in topo_full.items()}
    ranked_evo = {k: _s3v9_rank_against_ref(v, ref_mask) for k, v in evo_raw.items()}

    # Raw topo lookup for complex-zone sub-model (uses exact top10 corr)
    return {
        "gids": gids, "gid2ri": gid2ri, "mc_cols": mc_cols, "mc_to_ci": mc_to_ci,
        "mat": mat, "active": active, "zmat": zmat, "z_unit": z_unit,
        "mu": mu, "cv": cv, "breadth": breadth,
        "top10_raw": np.nan_to_num(topo_full["top10"], nan=0.0),
        "ref_mask": ref_mask, "q_ris": q_ris, "ri_to_q": ri_to_q, "top_nbrs": top_nbrs, "nbr_cor10": nbr_cor10,
        "nbr10_act_mat": nbr10_act_mat, "nbr20_act_mat": nbr20_act_mat, "nbr10_expr_mat": nbr10_expr_mat,
        "sis_expr_mat": sis_expr_mat, "sis_act_mat": sis_act_mat, "sis_act_frac_mat": sis_act_frac_mat,
        "sis_coexpr_g": sis_coexpr_g, "sis_act_corr_max_mat": sis_act_corr_max_mat,
        "sis_act_corr_mean_mat": sis_act_corr_mean_mat,
        "ranked_expr": ranked_expr, "ranked_topo": ranked_topo, "ranked_evo": ranked_evo,
    }


_S3V9_EXPR_KEYS = ("mu", "pos_mu", "sd", "cv", "skew", "iqr", "q10", "q25", "q50", "q75", "q90", "max", "breadth")
_S3V9_TOPO_KEYS = (
    "top1", "top5", "top10", "top20", "top50", "drop_1_10", "drop_5_50",
    "deg_03", "deg_045", "deg_06", "deg_075", "deg_neg045",
    "mean_abs_corr", "std_corr",
    "nbr10_mu", "nbr20_mu", "nbr10_br", "nbr20_br", "nbr10_cv",
    "cliq15_act_cos", "cliq5_corr", "cliq10_corr", "cliq10_min", "mut20_frac",
)
_S3V9_EVO_KEYS = ("min_ka", "min_ks", "min_kaks", "max_aa", "wgd_deg", "cds_len", "span_ratio", "gc", "hydro", "charged", "arom")
_S3V9_GBA_KEYS = ("nbr10_cplx", "nbr20_cplx", "nbr50_cplx", "c_top1", "c_top5", "c_top10", "c_mean", "c_frac04", "c_frac06")


def _s3v9_build_gba(ctx: dict[str, Any], cplx_obs: pd.DataFrame) -> dict[str, Any]:
    """Compute guilt-by-association features strictly against observed complex_prior genes."""
    gid2ri = ctx["gid2ri"]
    z_unit = ctx["z_unit"]
    active = ctx["active"]
    q_ris = ctx["q_ris"]
    top_nbrs = ctx["top_nbrs"]
    ref_mask = ctx["ref_mask"]
    n_g, n_mc = ctx["mat"].shape
    n_q = len(q_ris)

    obs_set: set[int] = set()
    if cplx_obs is not None and not cplx_obs.empty:
        for col in ("gene_id", "partner_gene_id"):
            if col in cplx_obs.columns:
                for g in cplx_obs[col].astype(str).unique():
                    ri = gid2ri.get(g)
                    if ri is not None:
                        obs_set.add(ri)
    obs_arr = np.asarray(sorted(obs_set), dtype=np.int32)
    is_obs = np.zeros(n_g, dtype=np.float32)
    if len(obs_arr) > 0:
        is_obs[obs_arr] = 1.0

    # Fraction of top-k co-expressed neighbors in obs_cplx (computed for q_ris; others 0.0 -> neutral/low)
    k_max = top_nbrs.shape[1] if top_nbrs.ndim == 2 else 0
    raw_gba = {nm: np.zeros(n_g, dtype=np.float32) for nm in _S3V9_GBA_KEYS}
    if n_q > 0 and k_max >= 1 and len(obs_arr) > 0:
        raw_gba["nbr10_cplx"][q_ris] = is_obs[top_nbrs[:, :min(10, k_max)]].mean(axis=1)
        raw_gba["nbr20_cplx"][q_ris] = is_obs[top_nbrs[:, :min(20, k_max)]].mean(axis=1)
        raw_gba["nbr50_cplx"][q_ris] = is_obs[top_nbrs[:, :min(50, k_max)]].mean(axis=1)

    c_top5_act_all = np.zeros((n_g, n_mc), dtype=np.float32)
    if len(obs_arr) >= 5:
        Zo = z_unit[obs_arr]
        k_c = min(10, len(obs_arr))
        k_c5 = min(5, k_c)
        obs_pos = {int(g): k for k, g in enumerate(obs_arr)}
        # Run fast GBA correlation against ALL expressed genes (tiny matrix: ~500-1500 cols!)
        bs = 1024
        for s in range(0, n_g, bs):
            e = min(s + bs, n_g)
            Cb = z_unit[s:e] @ Zo.T
            for r_loc, gi in enumerate(range(s, e)):
                kp = obs_pos.get(gi)
                if kp is not None:
                    Cb[r_loc, kp] = -2.0
            part = np.argpartition(Cb, -k_c, axis=1)[:, -k_c:]
            tv = np.take_along_axis(Cb, part, axis=1)
            ord_i = np.argsort(-tv, axis=1)
            tv = np.take_along_axis(tv, ord_i, axis=1)
            tn = obs_arr[np.take_along_axis(part, ord_i, axis=1)]
            raw_gba["c_top1"][s:e] = tv[:, 0]
            raw_gba["c_top5"][s:e] = tv[:, :k_c5].mean(axis=1)
            raw_gba["c_top10"][s:e] = tv.mean(axis=1)
            raw_gba["c_mean"][s:e] = np.where(Cb > -1.5, Cb, 0.0).mean(axis=1)
            raw_gba["c_frac04"][s:e] = (Cb > 0.40).mean(axis=1)
            raw_gba["c_frac06"][s:e] = (Cb > 0.60).mean(axis=1)
            # Vectorized active fraction across top-5 correlated observed complex subunits
            c_top5_act_all[s:e] = active[tn[:, :k_c5]].mean(axis=1)

    ranked_gba = {k: _s3v9_rank_against_ref(v, ref_mask) for k, v in raw_gba.items()}
    return {
        "has_gba": len(obs_arr) >= 5,
        "obs_set": obs_set,
        "ranked_gba": ranked_gba,
        "c_top5_raw": raw_gba["c_top5"],
        "c_top5_act_all": c_top5_act_all,
    }


def _s3v9_build_cplx_X(
    ctx: dict[str, Any],
    gi_arr: np.ndarray,
    ci_arr: np.ndarray,
    gba: dict[str, Any] | None = None,
    use_gba: bool = True,
) -> np.ndarray:
    """Build within-species ranked feature matrix for latent complex-membership classifier."""
    ri_to_q = ctx["ri_to_q"]
    qi = ri_to_q[gi_arr]
    valid_q = qi >= 0
    qi_safe = np.where(valid_q, qi, 0)

    cols: list[np.ndarray] = []
    for k in _S3V9_EXPR_KEYS:
        cols.append(ctx["ranked_expr"][k][gi_arr])
    for k in _S3V9_TOPO_KEYS:
        cols.append(ctx["ranked_topo"][k][gi_arr])
    for k in _S3V9_EVO_KEYS:
        cols.append(ctx["ranked_evo"][k][gi_arr])
    if use_gba and gba is not None:
        for k in _S3V9_GBA_KEYS:
            cols.append(gba["ranked_gba"][k][gi_arr])

    # Metacell-aligned neighbor activity (zeroed smoothly if gene outside q_ris)
    n10_a = np.where(valid_q, ctx["nbr10_act_mat"][qi_safe, ci_arr], 0.0)
    n20_a = np.where(valid_q, ctx["nbr20_act_mat"][qi_safe, ci_arr], 0.0)
    n10_e = np.where(valid_q, ctx["nbr10_expr_mat"][qi_safe, ci_arr], 0.0)
    cols.extend([n10_a, n20_a, n10_e])
    if use_gba and gba is not None:
        cols.append(gba["c_top5_act_all"][gi_arr, ci_arr])
    cols.append(ctx["sis_coexpr_g"][gi_arr])
    X = np.column_stack(cols).astype(np.float32)
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)


def _s3v9_build_sis_X(ctx: dict[str, Any], gi_arr: np.ndarray, ci_arr: np.ndarray) -> np.ndarray:
    """Metacell-aligned WGD sister co-expression features for P(PARTIAL | in_complex == 0)."""
    s_expr = ctx["sis_expr_mat"][gi_arr, ci_arr]
    s_act = ctx["sis_act_mat"][gi_arr, ci_arr]
    s_afrac = ctx["sis_act_frac_mat"][gi_arr, ci_arr]
    s_coexpr = ctx["sis_coexpr_g"][gi_arr]
    s_acmax = ctx["sis_act_corr_max_mat"][gi_arr, ci_arr]
    s_acmean = ctx["sis_act_corr_mean_mat"][gi_arr, ci_arr]
    ev = ctx["mat"][gi_arr, ci_arr]
    ratio = np.log2((ev + 0.1) / (s_expr + 0.1)).astype(np.float32)
    return np.nan_to_num(
        np.column_stack([s_act, s_afrac, s_coexpr, s_acmax, s_acmean, s_expr, ratio, s_act * (s_acmax + 1.0)]).astype(np.float32),
        nan=0.0, posinf=0.0, neginf=0.0,
    )


def _s3v9_build_cz_X(
    ctx: dict[str, Any],
    gi_arr: np.ndarray,
    ci_arr: np.ndarray,
    gba: dict[str, Any] | None = None,
) -> np.ndarray:
    """Features for P(LOCKED | in_complex == 1) on unannotated genes."""
    qi = ctx["ri_to_q"][gi_arr]
    valid_q = qi >= 0
    qi_safe = np.where(valid_q, qi, 0)
    cols = [
        np.where(valid_q, ctx["nbr10_act_mat"][qi_safe, ci_arr], 0.0),
        np.where(valid_q, ctx["nbr20_act_mat"][qi_safe, ci_arr], 0.0),
        np.where(valid_q, ctx["nbr10_expr_mat"][qi_safe, ci_arr], 0.0),
        ctx["mat"][gi_arr, ci_arr],
        ctx["zmat"][gi_arr, ci_arr],
        ctx["breadth"][gi_arr],
        ctx["top10_raw"][gi_arr],
        ctx["mu"][gi_arr],
        ctx["cv"][gi_arr],
        gba["c_top5_act_all"][gi_arr, ci_arr] if gba is not None else np.zeros(len(gi_arr), dtype=np.float32),
        gba["c_top5_raw"][gi_arr] if gba is not None else np.zeros(len(gi_arr), dtype=np.float32),
    ]
    return np.nan_to_num(np.column_stack(cols).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)


def _s3v9_fit_cplx_ensemble(X: np.ndarray, y: np.ndarray) -> tuple[Any, Any, Any, Any]:
    """Fit balanced HGB + RF + ET + LR ensemble for latent complex membership."""
    # Cap training rows deterministically if pooled folds are huge (preserves all clusters & speed)
    if len(y) > 40_000:
        rng = np.random.default_rng(42)
        pos_i = np.flatnonzero(y == 1)
        neg_i = np.flatnonzero(y == 0)
        k_pos = min(len(pos_i), 15_000)
        k_neg = min(len(neg_i), 25_000)
        keep_i = np.concatenate([
            rng.choice(pos_i, size=k_pos, replace=False) if len(pos_i) > k_pos else pos_i,
            rng.choice(neg_i, size=k_neg, replace=False) if len(neg_i) > k_neg else neg_i,
        ])
        X = X[keep_i]
        y = y[keep_i]

    pos_w = len(y) / (2.0 * max(float((y == 1).sum()), 1.0))
    neg_w = len(y) / (2.0 * max(float((y == 0).sum()), 1.0))
    sw = np.where(y == 1, pos_w, neg_w)

    hgb = HistGradientBoostingClassifier(
        max_depth=4, learning_rate=0.06, max_iter=100, min_samples_leaf=40,
        l2_regularization=5.0, random_state=42,
    )
    rf = RandomForestClassifier(
        n_estimators=80, max_depth=8, min_samples_leaf=20,
        class_weight="balanced", n_jobs=2, random_state=42,
    )
    et = ExtraTreesClassifier(
        n_estimators=80, max_depth=10, min_samples_leaf=15,
        class_weight="balanced", n_jobs=2, random_state=42,
    )
    lr = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=0.1, max_iter=300, class_weight="balanced"),
    )
    hgb.fit(X, y, sample_weight=sw)
    rf.fit(X, y)
    et.fit(X, y)
    lr.fit(X, y)
    return hgb, rf, et, lr


def _s3v9_pred_cplx_ensemble(ens: tuple[Any, Any, Any, Any], X: np.ndarray) -> np.ndarray:
    hgb, rf, et, lr = ens
    # Higher regularized-LR weight improves cross-species/unseen-cluster calibration & recall
    return (
        0.15 * hgb.predict_proba(X)[:, 1].astype(np.float32)
        + 0.125 * rf.predict_proba(X)[:, 1].astype(np.float32)
        + 0.125 * et.predict_proba(X)[:, 1].astype(np.float32)
        + 0.60 * lr.predict_proba(X)[:, 1].astype(np.float32)
    )


def _predict_cell_dosage_3class(
    train_dir: Path,
    test_dir: Path,
    pred_pairs_df: pd.DataFrame,
    output_dir: Path,
    genes_df: pd.DataFrame | None = None,
    cds_map: dict[str, str] | None = None,
    prots: list[str] | None = None,
    gids_genome: list[str] | None = None,
    paralog_stats: dict[int, list[tuple[float, float, float]]] | None = None,
) -> None:
    """Emit calibrated 3-class Gene x Cell-type LOCKED/PARTIAL/RELAXED predictions.

    Two-branch S3-v9 architecture:
      - Annotated branch (in_complex_obs == 1): exact partner active fraction & co-expression.
      - Unannotated / masked branch (in_complex_obs == 0): factorized Bayes combination of
        dual-view latent complex-membership probability (expr+topo+evo+GBA and expr+topo+evo),
        pure-ML sister co-expression sub-model P(PARTIAL | non-complex), and complex-zone
        sub-model P(LOCKED | complex), all using within-species WGD-pool percentile ranks.
    """
    scrna_p = test_dir / "scrna_metacells.parquet"
    cplx_p = test_dir / "complex_prior.parquet"
    if not (scrna_p.exists() and cplx_p.exists()):
        return

    models = _cached_cell_dosage_models(train_dir)
    if models is None:
        return

    rna_df = pd.read_parquet(scrna_p)
    cplx_df = pd.read_parquet(cplx_p)
    mc_cols = [c for c in rna_df.columns if c != "gene_id"]
    if rna_df.empty or not mc_cols:
        return

    mat = np.nan_to_num(rna_df[mc_cols].to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    gi_arr, ci_arr = np.nonzero(mat > 0.5)
    if len(gi_arr) == 0:
        pd.DataFrame(
            columns=["gene_id", "metacell_id", "pred_zone", "prob_locked", "prob_partial", "prob_relaxed"]
        ).to_parquet(output_dir / "cell_dosage_predictions.parquet", index=False)
        return

    gi_arr = gi_arr.astype(np.int32)
    ci_arr = ci_arr.astype(np.int32)
    n_rows = len(gi_arr)

    # Graceful optional loading if caller did not pass genome/sequence context
    if genes_df is None and (test_dir / "genes.parquet").exists():
        genes_df = pd.read_parquet(test_dir / "genes.parquet").reset_index(drop=True)
    if cds_map is None and (test_dir / "cds_sequences.fa").exists():
        cds_map = _load_fasta(test_dir / "cds_sequences.fa")

    ann_rf, ann_et, ens_gba, ens_nogba, sis_clf, cz_clf = models
    _n_rf_jobs = min(4, os.cpu_count() or 2)
    for m_obj in (ann_rf, ann_et, ens_gba[1], ens_gba[2], ens_nogba[1], ens_nogba[2]):
        if hasattr(m_obj, "n_jobs"):
            m_obj.n_jobs = _n_rf_jobs

    # Identify annotated vs unannotated genes (checking both gene_id and partner_gene_id)
    gids_rna = rna_df["gene_id"].astype(str).to_numpy()
    obs_cplx_genes: set[str] = set()
    if not cplx_df.empty:
        for col in ("gene_id", "partner_gene_id"):
            if col in cplx_df.columns:
                obs_cplx_genes.update(cplx_df[col].astype(str).unique().tolist())
    is_obs_gene = np.array([g in obs_cplx_genes for g in gids_rna], dtype=bool)
    is_obs_row = is_obs_gene[gi_arr]
    ann_pos = np.flatnonzero(is_obs_row)
    unann_pos = np.flatnonzero(~is_obs_row)

    probs = np.zeros((n_rows, 3), dtype=np.float32)

    # Branch 1: Annotated genes — exact partner stoichiometry & co-expression features
    if len(ann_pos) > 0:
        X_ann = _build_cell_dosage_features_vec(
            rna_df, cplx_df, pred_pairs_df, gi_arr[ann_pos], ci_arr[ann_pos]
        )
        chunk_size = 200_000
        for s in range(0, len(ann_pos), chunk_size):
            e = min(s + chunk_size, len(ann_pos))
            Xc = X_ann[s:e]
            pc = np.zeros((e - s, 3), dtype=np.float32)
            pa_rf = ann_rf.predict_proba(Xc).astype(np.float32)
            for col_i, cls_id in enumerate(ann_rf.classes_):
                pc[:, int(cls_id)] += 0.60 * pa_rf[:, col_i]
            pa_et = ann_et.predict_proba(Xc).astype(np.float32)
            for col_i, cls_id in enumerate(ann_et.classes_):
                pc[:, int(cls_id)] += 0.40 * pa_et[:, col_i]
            pc = np.clip(pc, 0.0, 1.0)
            pc /= np.maximum(pc.sum(axis=1, keepdims=True), 1e-12)
            probs[ann_pos[s:e]] = pc

    # Branch 2: Unannotated / masked genes — factorized Bayes + dual-view co-expression/evo/GBA
    if len(unann_pos) > 0:
        ctx = _s3v9_build_gene_context(
            rna_df, pred_pairs_df, genes_df=genes_df, cds_map=cds_map,
            prots=prots, gids_genome=gids_genome, paralog_stats=paralog_stats,
        )
        gba = _s3v9_build_gba(ctx, cplx_df)
        w_gba = 0.85 if gba["has_gba"] else 0.0
        w_nogba = 1.0 - w_gba

        # Two-pass unannotated inference: (1) gather row-level p_cplx across all unannotated rows,
        # (2) pool to gene-level and run 2-step correlation-squared-weighted label-propagation diffusion
        #     (seeded at observed complex_prior genes = 1.0) so whole masked protein-complex cliques co-propagate,
        # (3) blend gene-diffused p_cplx with metacell-aligned sis_clf and cz_clf via factorized Bayes rule.
        gi_u_all = gi_arr[unann_pos]
        in_q_mask = ctx["ri_to_q"][gi_u_all] >= 0
        n_g_rna = len(gids_rna)
        p_cplx_all = np.empty(len(unann_pos), dtype=np.float32)

        # Build fast position maps for out_q and in_q into unann_pos
        in_q_rel = np.flatnonzero(in_q_mask)
        out_q_rel = np.flatnonzero(~in_q_mask)
        out_q_pos = unann_pos[out_q_rel]
        in_q_pos = unann_pos[in_q_rel]

        if len(out_q_pos) > 0:
            gi_o = gi_arr[out_q_pos]
            ci_o = ci_arr[out_q_pos]
            u_go, inv_go = np.unique(gi_o, return_inverse=True)
            ci_dummy = np.zeros(len(u_go), dtype=np.int32)
            X_ng_u = _s3v9_build_cplx_X(ctx, u_go, ci_dummy, gba=None, use_gba=False)
            p_cplx_o = w_nogba * _s3v9_pred_cplx_ensemble(ens_nogba, X_ng_u)[inv_go]
            if w_gba > 0.0:
                c_act_o = np.ascontiguousarray(gba["c_top5_act_all"][gi_o, ci_o], dtype=np.float32)
                key_gc = (gi_o.astype(np.uint64) << 32) | c_act_o.view(np.uint32).astype(np.uint64)
                _, first_idx, inv_gc = np.unique(key_gc, return_index=True, return_inverse=True)
                X_gb_u = _s3v9_build_cplx_X(ctx, gi_o[first_idx], ci_o[first_idx], gba=gba, use_gba=True)
                p_cplx_o = p_cplx_o + w_gba * _s3v9_pred_cplx_ensemble(ens_gba, X_gb_u)[inv_gc]
            p_cplx_all[out_q_rel] = np.clip(p_cplx_o, 1e-5, 1.0 - 1e-5)

        chunk_size = 300_000
        for s in range(0, len(in_q_pos), chunk_size):
            e = min(s + chunk_size, len(in_q_pos))
            pos_c = in_q_pos[s:e]
            rel_c = in_q_rel[s:e]
            gi_c = gi_arr[pos_c]
            ci_c = ci_arr[pos_c]
            X_ng = _s3v9_build_cplx_X(ctx, gi_c, ci_c, gba=None, use_gba=False)
            p_c = w_nogba * _s3v9_pred_cplx_ensemble(ens_nogba, X_ng)
            if w_gba > 0.0:
                X_gb = _s3v9_build_cplx_X(ctx, gi_c, ci_c, gba=gba, use_gba=True)
                p_c = p_c + w_gba * _s3v9_pred_cplx_ensemble(ens_gba, X_gb)
            p_cplx_all[rel_c] = np.clip(p_c, 1e-5, 1.0 - 1e-5)

        # Gene-level pooling + 2-step correlation-squared-weighted co-expression diffusion
        # Restricted to WGD pool (ref_mask) + observed complex_prior genes so non-WGD background never pulls LOCKED down.
        p_sum_g = np.bincount(gi_u_all, weights=p_cplx_all, minlength=n_g_rna)
        p_cnt_g = np.bincount(gi_u_all, minlength=n_g_rna)
        p_gene = np.where(p_cnt_g > 0, p_sum_g / np.maximum(p_cnt_g, 1), 0.5).astype(np.float32)
        obs_mask = np.zeros(n_g_rna, dtype=bool)
        for og in gba["obs_set"]:
            obs_mask[og] = True
        has_p = (ctx["ref_mask"] & (p_cnt_g > 0)) | obs_mask
        p_cur = p_gene.copy()
        p_cur[obs_mask] = 1.0
        nbr_cor10 = ctx.get("nbr_cor10")
        tn_all = ctx["top_nbrs"]
        if nbr_cor10 is not None and nbr_cor10.shape[1] >= 1 and len(gba["obs_set"]) >= 5:
            k_d = nbr_cor10.shape[1]
            tn_d = tn_all[:, :k_d]
            ri_to_q_d = ctx["ri_to_q"]
            u_genes_d = np.unique(gi_u_all)
            u_q_genes = u_genes_d[(ri_to_q_d[u_genes_d] >= 0) & ctx["ref_mask"][u_genes_d]]
            alpha_d = 0.35
            for _step in range(2):
                p_next = p_cur.copy()
                if len(u_q_genes) > 0:
                    qis = ri_to_q_d[u_q_genes]
                    nbs = tn_d[qis]
                    w_d = np.where(has_p[nbs], np.maximum(nbr_cor10[qis], 0.0) ** 2, 0.0).astype(np.float32)
                    ws_d = w_d.sum(axis=1)
                    ok_d = ws_d > 0.25
                    if np.any(ok_d):
                        nbr_avg = (p_cur[nbs[ok_d]] * w_d[ok_d]).sum(axis=1) / ws_d[ok_d]
                        p_next[u_q_genes[ok_d]] = (1.0 - alpha_d) * p_gene[u_q_genes[ok_d]] + alpha_d * nbr_avg
                p_cur = p_next
        p_cplx_blended = np.where(
            ctx["ref_mask"][gi_u_all],
            np.clip(0.20 * p_cplx_all + 0.80 * p_cur[gi_u_all], 1e-5, 1.0 - 1e-5),
            p_cplx_all,
        )

        for s in range(0, len(unann_pos), chunk_size):
            e = min(s + chunk_size, len(unann_pos))
            pos_c = unann_pos[s:e]
            gi_c = gi_u_all[s:e]
            ci_c = ci_arr[pos_c]
            p_c = p_cplx_blended[s:e]

            X_sis = _s3v9_build_sis_X(ctx, gi_c, ci_c)
            p_part_c0 = sis_clf.predict_proba(X_sis)[:, 1].astype(np.float32)

            X_cz = _s3v9_build_cz_X(ctx, gi_c, ci_c, gba=gba if gba["has_gba"] else None)
            p_lock_c1 = cz_clf.predict_proba(X_cz)[:, 1].astype(np.float32)

            pc = np.empty((e - s, 3), dtype=np.float32)
            pc[:, 0] = p_c * p_lock_c1
            pc[:, 1] = p_c * (1.0 - p_lock_c1) + (1.0 - p_c) * p_part_c0
            pc[:, 2] = (1.0 - p_c) * (1.0 - p_part_c0)
            pc = np.clip(pc, 0.0, 1.0)
            pc /= np.maximum(pc.sum(axis=1, keepdims=True), 1e-12)
            probs[pos_c] = pc

    zone_arr = np.array(_CELL_DOSAGE_ZONES, dtype=object)
    pred_zone = zone_arr[np.argmax(probs, axis=1)]
    mc_arr = np.array(mc_cols, dtype=object)

    out_df = pd.DataFrame(
        {
            "gene_id": gids_rna[gi_arr],
            "metacell_id": mc_arr[ci_arr],
            "pred_zone": pred_zone,
            "prob_locked": probs[:, 0],
            "prob_partial": probs[:, 1],
            "prob_relaxed": probs[:, 2],
        }
    )
    out_df.to_parquet(output_dir / "cell_dosage_predictions.parquet", index=False)


_CELL_DOSAGE_ZONES = ("LOCKED", "PARTIAL", "RELAXED")


def _build_cell_dosage_features_vec(
    rna_df: pd.DataFrame,
    cplx_df: pd.DataFrame,
    pairs_df: pd.DataFrame,
    gi_arr: np.ndarray,
    ci_arr: np.ndarray,
) -> np.ndarray:
    """Fully vectorized Ori et al. (2016) stoichiometry + co-expression features."""
    mc_cols = [c for c in rna_df.columns if c != "gene_id"]
    n_g = len(rna_df)
    n_mc = len(mc_cols)
    n_rows = len(gi_arr)

    gids_rna = rna_df["gene_id"].astype(str).to_numpy()
    gid_to_ri = {g: i for i, g in enumerate(gids_rna)}

    mat = np.nan_to_num(rna_df[mc_cols].to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    active = (mat > 0.5).astype(np.float32)

    # Gene-level and metacell-level expression statistics
    gene_mu = mat.mean(axis=1)
    gene_sd = mat.std(axis=1)
    safe_sd = np.where(gene_sd > 1e-8, gene_sd, 1.0)
    zmat = (mat - gene_mu[:, None]) / safe_sd[:, None]
    gene_breadth = active.mean(axis=1)

    mc_tot = np.maximum(mat.sum(axis=0), 1e-8)
    mc_rank_pct = np.empty((n_g, n_mc), dtype=np.float32)
    lin_ranks = np.linspace(0.0, 1.0, max(n_g, 1), dtype=np.float32)
    for j in range(n_mc):
        order = np.argsort(mat[:, j], kind="mergesort")
        mc_rank_pct[order, j] = lin_ranks

    # Sparse complex-partner stoichiometry & active-partner co-expression matrices
    in_complex_g = np.zeros(n_g, dtype=np.float32)
    n_partners_g = np.zeros(n_g, dtype=np.float32)
    p_corr_mean_g = np.zeros(n_g, dtype=np.float32)
    p_corr_med_g = np.zeros(n_g, dtype=np.float32)
    p_corr_max_g = np.zeros(n_g, dtype=np.float32)
    p_act_frac_mat = np.zeros((n_g, n_mc), dtype=np.float32)
    p_expr_mean_mat = np.zeros((n_g, n_mc), dtype=np.float32)
    p_act_corr_mean_mat = np.zeros((n_g, n_mc), dtype=np.float32)

    if not cplx_df.empty:
        cg_series = cplx_df["gene_id"].astype(str)
        cp_series = cplx_df["partner_gene_id"].astype(str)
        for g_str in cg_series.unique():
            ri = gid_to_ri.get(g_str)
            if ri is not None:
                in_complex_g[ri] = 1.0

        src_list: list[int] = []
        dst_list: list[int] = []
        seen_e: set[tuple[int, int]] = set()
        for gs, ps in zip(cg_series.tolist(), cp_series.tolist()):
            ig = gid_to_ri.get(gs)
            ip = gid_to_ri.get(ps)
            if ig is not None and ip is not None and ig != ip:
                ek = (ig, ip)
                if ek not in seen_e:
                    seen_e.add(ek)
                    src_list.append(ig)
                    dst_list.append(ip)

        if src_list:
            src_idx = np.asarray(src_list, dtype=np.int32)
            dst_idx = np.asarray(dst_list, dtype=np.int32)
            # Vectorized edge Pearson correlation across metacells
            edge_corr = np.empty(len(src_idx), dtype=np.float32)
            inv_mc = 1.0 / max(float(n_mc), 1.0)
            b_sz = 16384
            for s in range(0, len(src_idx), b_sz):
                e = min(s + b_sz, len(src_idx))
                edge_corr[s:e] = (zmat[src_idx[s:e]] * zmat[dst_idx[s:e]]).sum(axis=1) * inv_mc

            P_bin = sparse.csr_matrix(
                (np.ones(len(src_idx), dtype=np.float32), (src_idx, dst_idx)),
                shape=(n_g, n_g),
            )
            P_cor = sparse.csr_matrix((edge_corr, (src_idx, dst_idx)), shape=(n_g, n_g))

            n_partners_g = np.asarray(P_bin.sum(axis=1), dtype=np.float32).ravel()
            denom_p = np.maximum(n_partners_g[:, None], 1.0)
            p_act_cnt = P_bin @ active
            p_act_frac_mat = (p_act_cnt / denom_p).astype(np.float32)
            p_expr_mean_mat = ((P_bin @ mat) / denom_p).astype(np.float32)
            p_act_corr_sum = P_cor @ active
            p_act_corr_mean_mat = np.where(
                p_act_cnt > 0.5, p_act_corr_sum / np.maximum(p_act_cnt, 1.0), 0.0
            ).astype(np.float32)

            # Gene-level summary over partner correlations (only genes with partners)
            indptr = P_cor.indptr
            cor_data = P_cor.data
            for gi in np.flatnonzero(n_partners_g > 0).tolist():
                sl = cor_data[indptr[gi] : indptr[gi + 1]]
                if len(sl) > 0:
                    p_corr_mean_g[gi] = float(sl.mean())
                    p_corr_med_g[gi] = float(np.median(sl))
                    p_corr_max_g[gi] = float(sl.max())

    # WGD sister co-expression matrices (derived strictly from provided/predicted pairs)
    sis_expr_mat = np.zeros((n_g, n_mc), dtype=np.float32)
    sis_act_mat = np.zeros((n_g, n_mc), dtype=np.float32)
    sis_act_frac_mat = np.zeros((n_g, n_mc), dtype=np.float32)
    sis_coexpr_g = np.zeros(n_g, dtype=np.float32)
    sis_act_corr_max_mat = np.full((n_g, n_mc), -1.0, dtype=np.float32)
    sis_act_corr_mean_mat = np.full((n_g, n_mc), -1.0, dtype=np.float32)

    if not pairs_df.empty and "gene_a" in pairs_df.columns and "gene_b" in pairs_df.columns:
        sis_adj: dict[int, list[int]] = defaultdict(list)
        seen_s: set[tuple[int, int]] = set()
        for ga, gb in zip(pairs_df["gene_a"].astype(str).tolist(), pairs_df["gene_b"].astype(str).tolist()):
            ia = gid_to_ri.get(ga)
            ib = gid_to_ri.get(gb)
            if ia is not None and ib is not None and ia != ib:
                ek = (ia, ib) if ia < ib else (ib, ia)
                if ek not in seen_s:
                    seen_s.add(ek)
                    sis_adj[ia].append(ib)
                    sis_adj[ib].append(ia)

        inv_mc = 1.0 / max(float(n_mc), 1.0)
        for gi, ss in sis_adj.items():
            s_arr = np.asarray(ss, dtype=np.int32)
            s_exp = mat[s_arr]
            s_act = active[s_arr]
            s_cor = (zmat[s_arr] @ zmat[gi]) * inv_mc
            sis_expr_mat[gi] = s_exp.max(axis=0)
            s_cnt = s_act.sum(axis=0)
            sis_act_mat[gi] = (s_cnt > 0.5).astype(np.float32)
            sis_act_frac_mat[gi] = s_cnt / float(len(s_arr))
            sis_coexpr_g[gi] = float(s_cor.max())
            masked_c = np.where(s_act > 0.5, s_cor[:, None], -2.0).max(axis=0)
            sis_act_corr_max_mat[gi] = np.where(s_cnt > 0.5, masked_c, -1.0)
            c_sum = (s_act * s_cor[:, None]).sum(axis=0)
            sis_act_corr_mean_mat[gi] = np.where(s_cnt > 0.5, c_sum / np.maximum(s_cnt, 1.0), -1.0)

    # Gather target (gene_id, metacell_id) rows via vectorized fancy indexing
    in_c = in_complex_g[gi_arr]
    n_p = n_partners_g[gi_arr]
    paf = p_act_frac_mat[gi_arr, ci_arr]
    p_expr = p_expr_mean_mat[gi_arr, ci_arr]
    p_cmean = p_corr_mean_g[gi_arr]
    p_cmed = p_corr_med_g[gi_arr]
    p_cmax = p_corr_max_g[gi_arr]
    p_act_cmean = p_act_corr_mean_mat[gi_arr, ci_arr]

    s_expr = sis_expr_mat[gi_arr, ci_arr]
    s_act = sis_act_mat[gi_arr, ci_arr]
    s_afrac = sis_act_frac_mat[gi_arr, ci_arr]
    s_coexpr = sis_coexpr_g[gi_arr]
    s_act_cmax = sis_act_corr_max_mat[gi_arr, ci_arr]
    s_act_cmean = sis_act_corr_mean_mat[gi_arr, ci_arr]

    g_br = gene_breadth[gi_arr]
    ev = mat[gi_arr, ci_arr]
    ez = zmat[gi_arr, ci_arr]
    erank = mc_rank_pct[gi_arr, ci_arr]
    mc_frac = ev / mc_tot[ci_arr]
    expr_ratio = np.log2((ev + 0.1) / (s_expr + 0.1)).astype(np.float32)

    cplx_paf = in_c * paf
    cplx_p_act_corr = in_c * p_act_cmean
    sis_act_x_corr = s_act * (s_act_cmax + 1.0)

    X = np.empty((n_rows, 23), dtype=np.float32)
    X[:, 0] = in_c
    X[:, 1] = n_p
    X[:, 2] = paf
    X[:, 3] = p_expr
    X[:, 4] = p_cmean
    X[:, 5] = p_cmed
    X[:, 6] = p_cmax
    X[:, 7] = p_act_cmean
    X[:, 8] = s_expr
    X[:, 9] = s_act
    X[:, 10] = s_afrac
    X[:, 11] = s_coexpr
    X[:, 12] = s_act_cmax
    X[:, 13] = s_act_cmean
    X[:, 14] = g_br
    X[:, 15] = ev
    X[:, 16] = ez
    X[:, 17] = erank
    X[:, 18] = mc_frac
    X[:, 19] = expr_ratio
    X[:, 20] = cplx_paf
    X[:, 21] = cplx_p_act_corr
    X[:, 22] = sis_act_x_corr
    return X


def _train_cell_dosage_models(train_root: Path) -> tuple[Any, ...] | None:
    """Train two-branch S3-v9 models via complementary 50% cluster masking on train_public."""
    zone_to_idx = {z: i for i, z in enumerate(_CELL_DOSAGE_ZONES)}

    ann_xs: list[np.ndarray] = []
    ann_ys: list[np.ndarray] = []
    ug_xs: list[np.ndarray] = []
    ung_xs: list[np.ndarray] = []
    u_ys: list[np.ndarray] = []
    sis_xs: list[np.ndarray] = []
    sis_ys: list[np.ndarray] = []
    cz_xs: list[np.ndarray] = []
    cz_ys: list[np.ndarray] = []

    for sp_dir in sorted(train_root.iterdir()):
        if not sp_dir.is_dir():
            continue
        rna_p = sp_dir / "scrna_metacells.parquet"
        cplx_p = sp_dir / "complex_prior.parquet"
        lbl_p = sp_dir / "cell_dosage_train_labels.parquet"
        wp_p = sp_dir / "train_wgd_pairs.parquet"
        if not (rna_p.exists() and cplx_p.exists() and lbl_p.exists() and wp_p.exists()):
            continue

        rna_df = pd.read_parquet(rna_p)
        cplx_df = pd.read_parquet(cplx_p)
        lbl_df = pd.read_parquet(lbl_p)
        wp_df = pd.read_parquet(wp_p)
        if rna_df.empty or lbl_df.empty:
            continue

        genes_df = pd.read_parquet(sp_dir / "genes.parquet") if (sp_dir / "genes.parquet").exists() else None
        cds_map = _load_fasta(sp_dir / "cds_sequences.fa") if (sp_dir / "cds_sequences.fa").exists() else None

        mc_cols = [c for c in rna_df.columns if c != "gene_id"]
        gid_to_ri = {g: i for i, g in enumerate(rna_df["gene_id"].astype(str).tolist())}
        mc_to_ci = {c: j for j, c in enumerate(mc_cols)}

        gi_raw = np.array([gid_to_ri.get(g, -1) for g in lbl_df["gene_id"].astype(str).tolist()], dtype=np.int32)
        ci_raw = np.array([mc_to_ci.get(m, -1) for m in lbl_df["metacell_id"].astype(str).tolist()], dtype=np.int32)
        y_raw = lbl_df["dosage_zone"].astype(str).tolist()
        keep = [
            i for i, (gi, ci, z) in enumerate(zip(gi_raw.tolist(), ci_raw.tolist(), y_raw))
            if gi >= 0 and ci >= 0 and z in zone_to_idx
        ]
        if len(keep) < 20:
            continue
        keep_idx = np.asarray(keep, dtype=np.int32)
        lbl_sub = lbl_df.iloc[keep_idx].reset_index(drop=True)
        gi_k = gi_raw[keep_idx]
        ci_k = ci_raw[keep_idx]
        y_z = np.array([zone_to_idx[y_raw[i]] for i in keep], dtype=np.int32)
        y_c = lbl_sub["in_complex"].to_numpy(dtype=np.int32) if "in_complex" in lbl_sub.columns else (y_z == 0).astype(np.int32)
        lbl_gids = lbl_sub["gene_id"].astype(str)

        # 1. Annotated branch features (full unmasked complex_prior)
        X_r3 = _build_cell_dosage_features_vec(rna_df, cplx_df, wp_df, gi_k, ci_k)
        c1_obs = X_r3[:, 0] > 0.5
        if int(c1_obs.sum()) >= 10:
            ann_xs.append(X_r3[c1_obs])
            ann_ys.append(y_z[c1_obs])

        # 2. Build complex-independent gene/expression/coexpr/evo context ONCE per species
        ctx = _s3v9_build_gene_context(
            rna_df, wp_df, genes_df=genes_df, cds_map=cds_map,
            target_gids_filter=set(lbl_gids.unique().tolist()),
        )

        # 3. Sister sub-model P(PARTIAL | in_complex == 0)
        c0_idx = np.flatnonzero(y_c == 0)
        if len(c0_idx) >= 10:
            sis_xs.append(_s3v9_build_sis_X(ctx, gi_k[c0_idx], ci_k[c0_idx]))
            sis_ys.append((y_z[c0_idx] == 1).astype(np.int32))

        # 4. Complementary 2-fold 50% cluster masking (100% cluster coverage, exact S3-v9 ratio)
        c1_idx = np.flatnonzero(y_c == 1)
        for invert in (False, True):
            cplx_m, _ = _s3v9_mask_complex_prior(cplx_df, seed=202612, frac=0.50, invert=invert)
            gba_m = _s3v9_build_gba(ctx, cplx_m)
            obs_genes = set()
            if not cplx_m.empty:
                obs_genes.update(cplx_m["gene_id"].astype(str).unique().tolist())
                obs_genes.update(cplx_m["partner_gene_id"].astype(str).unique().tolist())
            is_obs = lbl_gids.isin(obs_genes).to_numpy()
            u_idx = np.flatnonzero(~is_obs)
            if len(u_idx) >= 20 and len(set(y_c[u_idx].tolist())) == 2:
                ug_xs.append(_s3v9_build_cplx_X(ctx, gi_k[u_idx], ci_k[u_idx], gba=gba_m, use_gba=True))
                ung_xs.append(_s3v9_build_cplx_X(ctx, gi_k[u_idx], ci_k[u_idx], gba=None, use_gba=False))
                u_ys.append(y_c[u_idx])
            if len(c1_idx) >= 10:
                cz_xs.append(_s3v9_build_cz_X(ctx, gi_k[c1_idx], ci_k[c1_idx], gba=gba_m))
                cz_ys.append((y_z[c1_idx] == 0).astype(np.int32))

    if not (ann_xs and ug_xs and sis_xs and cz_xs):
        return None

    X_ann = np.vstack(ann_xs)
    y_ann = np.concatenate(ann_ys)
    ann_rf = RandomForestClassifier(
        n_estimators=90, max_depth=12, min_samples_leaf=8,
        class_weight="balanced", n_jobs=2, random_state=42,
    )
    ann_rf.fit(X_ann, y_ann)
    ann_et = ExtraTreesClassifier(
        n_estimators=80, max_depth=14, min_samples_leaf=8,
        class_weight="balanced", n_jobs=2, random_state=42,
    )
    ann_et.fit(X_ann, y_ann)

    X_ug = np.vstack(ug_xs)
    X_ung = np.vstack(ung_xs)
    y_u = np.concatenate(u_ys)
    if len(set(y_u.tolist())) < 2:
        return None
    ens_gba = _s3v9_fit_cplx_ensemble(X_ug, y_u)
    ens_nogba = _s3v9_fit_cplx_ensemble(X_ung, y_u)

    X_sis = np.vstack(sis_xs)
    y_sis = np.concatenate(sis_ys)
    sis_clf = HistGradientBoostingClassifier(
        max_depth=4, learning_rate=0.08, max_iter=80, min_samples_leaf=10, random_state=42,
    )
    sis_clf.fit(X_sis, y_sis)

    X_cz = np.vstack(cz_xs)
    y_cz = np.concatenate(cz_ys)
    cz_clf = HistGradientBoostingClassifier(
        max_depth=3, learning_rate=0.05, max_iter=60, min_samples_leaf=40,
        l2_regularization=10.0, random_state=42,
    )
    cz_clf.fit(X_cz, y_cz)

    return ann_rf, ann_et, ens_gba, ens_nogba, sis_clf, cz_clf


def _cached_cell_dosage_models(train_dir: Path) -> tuple[Any, ...] | None:
    import hashlib
    import pickle
    import tempfile

    key = hashlib.md5(str(train_dir.resolve()).encode("utf-8")).hexdigest()[:12]
    cache_path = Path(tempfile.gettempdir()) / f"wgd_cell_dosage_3class_s3v10_gr2_{key}.pkl"
    if cache_path.exists():
        try:
            with cache_path.open("rb") as fh:
                return pickle.load(fh)
        except Exception:
            pass
    models = _train_cell_dosage_models(train_dir)
    if models is not None:
        try:
            with cache_path.open("wb") as fh:
                pickle.dump(models, fh, protocol=4)
        except Exception:
            pass
    return models


# ── Self-Contained CODEML (GY94 + F3x4) Spectral Estimator (Pure NumPy eigh) ──
_GY_BASE_LUT = np.full(128, 4, dtype=np.int8)
for _gi, _gch in enumerate(("A", "C", "G", "T")):
    _GY_BASE_LUT[ord(_gch)] = _gi
    _GY_BASE_LUT[ord(_gch.lower())] = _gi
_GY_BASE_LUT[ord("U")] = 3
_GY_BASE_LUT[ord("u")] = 3

_GY_BASES = "ACGT"
_GY_AA_ID = np.full(65, -1, dtype=np.int16)
_GY_64_TO_61 = np.full(65, -1, dtype=np.int16)
_GY_SENSE: list[int] = []
_GY_4F_N = np.zeros((65, 65), dtype=np.float32)
_GY_4F_TS = np.zeros((65, 65), dtype=np.float32)
_GY_4F_TV = np.zeros((65, 65), dtype=np.float32)
_GY_AA_MAP = {a: i for i, a in enumerate("ACDEFGHIKLMNPQRSTVWY")}

for _c in range(64):
    _trip = _GY_BASES[(_c >> 4) & 3] + _GY_BASES[(_c >> 2) & 3] + _GY_BASES[_c & 3]
    _aa = CODON_TABLE.get(_trip, "*")
    if _aa != "*":
        _GY_AA_ID[_c] = _GY_AA_MAP[_aa]
        _GY_64_TO_61[_c] = len(_GY_SENSE)
        _GY_SENSE.append(_c)

def _gy_is_ts(b1: int, b2: int) -> bool:
    return (b1 ^ b2) == 2

_GY_MTYPE = np.zeros((61, 61), dtype=np.int8)
for _i, _c1 in enumerate(_GY_SENSE):
    _b1 = ((_c1 >> 4) & 3, (_c1 >> 2) & 3, _c1 & 3)
    for _j, _c2 in enumerate(_GY_SENSE):
        if _i == _j:
            continue
        _b2 = ((_c2 >> 4) & 3, (_c2 >> 2) & 3, _c2 & 3)
        _diffs = [_p for _p in range(3) if _b1[_p] != _b2[_p]]
        if len(_diffs) != 1:
            continue
        _p = _diffs[0]
        _ts = _gy_is_ts(_b1[_p], _b2[_p])
        _syn = _GY_AA_ID[_c1] == _GY_AA_ID[_c2]
        _GY_MTYPE[_i, _j] = (2 if _ts else 1) if _syn else (4 if _ts else 3)

_GY_SYN_MASK = (_GY_MTYPE == 1) | (_GY_MTYPE == 2)
for _c1 in _GY_SENSE:
    _pref = _c1 >> 2
    if len({int(_GY_AA_ID[(_pref << 2) | _b]) for _b in range(4)}) == 1:
        for _b2 in range(4):
            _c2 = (_pref << 2) | _b2
            _GY_4F_N[_c1, _c2] = 1.0
            if _c1 != _c2:
                if _gy_is_ts(_c1 & 3, _b2):
                    _GY_4F_TS[_c1, _c2] = 1.0
                else:
                    _GY_4F_TV[_c1, _c2] = 1.0

_GY_OMEGAS = np.array([0.015, 0.028, 0.042, 0.062, 0.088, 0.12, 0.16, 0.21, 0.28, 0.37, 0.49, 0.66, 0.90, 1.20], dtype=np.float64)
_GY_DS_GRID = np.concatenate([np.linspace(0.01, 1.50, 31), np.linspace(1.60, 3.20, 17), np.linspace(3.40, 6.00, 14)]).astype(np.float64)


def _gy_encode_cds(seq: str) -> tuple[np.ndarray, np.ndarray]:
    n = len(seq) // 3
    if n <= 0:
        return np.empty(0, dtype=np.int16), np.empty(0, dtype=np.int16)
    raw = np.clip(np.frombuffer(seq[: n * 3].encode("ascii", "replace"), dtype=np.uint8), 0, 127)
    b = _GY_BASE_LUT[raw].reshape(n, 3)
    bad = (b[:, 0] == 4) | (b[:, 1] == 4) | (b[:, 2] == 4)
    codes = (b[:, 0].astype(np.int16) << 4) | (b[:, 1].astype(np.int16) << 2) | b[:, 2].astype(np.int16)
    codes[bad] = 64
    aa_ids = _GY_AA_ID[codes]
    if n > 0 and aa_ids[-1] < 0 and codes[-1] < 64:
        codes = codes[:-1]
        aa_ids = aa_ids[:-1]
    return codes, aa_ids


class _GY94F3x4Fast:
    def __init__(self, cds_dict: dict[str, str], kappa: float = 1.8) -> None:
        cnt = np.full((3, 4), 1.0, dtype=np.float64)
        step = max(1, len(cds_dict) // 10000)
        for i, seq in enumerate(cds_dict.values()):
            if i % step != 0:
                continue
            n = len(seq) // 3
            if n < 30:
                continue
            raw = np.clip(np.frombuffer(seq[: n * 3].encode("ascii", "replace"), dtype=np.uint8), 0, 127)
            b = _GY_BASE_LUT[raw].reshape(n, 3)
            ok = (b[:, 0] < 4) & (b[:, 1] < 4) & (b[:, 2] < 4)
            b = b[ok]
            if len(b) == 0:
                continue
            for p in range(3):
                col = b[:, p]
                for k in range(4):
                    cnt[p, k] += float(np.sum(col == k))
        f3x4 = cnt / cnt.sum(axis=1, keepdims=True)
        kp = float(max(1.2, min(2.8, kappa)))
        pi_cod = np.array([f3x4[0, (c >> 4) & 3] * f3x4[1, (c >> 2) & 3] * f3x4[2, c & 3] for c in _GY_SENSE], dtype=np.float64)
        pi_cod = np.maximum(pi_cod, 1e-8)
        pi_cod /= pi_cod.sum()
        sp = np.sqrt(pi_cod)
        isp = 1.0 / sp

        qn = np.zeros((61, 61), dtype=np.float64)
        qn[_GY_MTYPE == 1] = 1.0
        qn[_GY_MTYPE == 2] = kp
        qn[_GY_MTYPE == 3] = 1.0
        qn[_GY_MTYPE == 4] = kp
        qn *= pi_cod[None, :]
        prop_s = float(np.sum(pi_cod[:, None] * qn * _GY_SYN_MASK)) / max(float(np.sum(pi_cod[:, None] * qn)), 1e-12)

        n_om, n_ds = len(_GY_OMEGAS), len(_GY_DS_GRID)
        log_p = np.empty((n_om, n_ds, 3721), dtype=np.float32)
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            for oi, om in enumerate(_GY_OMEGAS):
                q = np.zeros((61, 61), dtype=np.float64)
                q[_GY_MTYPE == 1] = 1.0
                q[_GY_MTYPE == 2] = kp
                q[_GY_MTYPE == 3] = float(om)
                q[_GY_MTYPE == 4] = float(om) * kp
                q *= pi_cod[None, :]
                np.fill_diagonal(q, -q.sum(axis=1))
                q /= max(-float(np.sum(pi_cod * np.diag(q))), 1e-12)
                t_scale = (3.0 * prop_s) / max(float(np.sum(pi_cod[:, None] * q * _GY_SYN_MASK)), 1e-12)
                sym = (sp[:, None] * q) * isp[None, :]
                sym = 0.5 * (sym + sym.T)
                evals, evecs = np.linalg.eigh(sym)
                ev_t = evecs * isp[:, None]
                ve_t = evecs.T * sp[None, :]
                for di, ds in enumerate(_GY_DS_GRID):
                    pmat = (ev_t * np.exp(evals * (float(ds) * t_scale))[None, :]) @ ve_t
                    np.maximum(pmat, 1e-15, out=pmat)
                    log_p[oi, di] = np.log(pmat).reshape(3721).astype(np.float32)
        self._log_p_flat = log_p.reshape(n_om * n_ds, 3721)
        self._n_om = n_om
        self._n_ds = n_ds

    def estimate_pair(self, c1_raw: np.ndarray, aa1: np.ndarray, p1: str, c2_raw: np.ndarray, aa2: np.ndarray, p2: str) -> float | None:
        if len(p1) < 20 or len(p2) < 20:
            return None
        d = _best_k4_diag_fast(p1, p2, None)
        if d is None:
            return None
        i0 = -d if d < 0 else 0
        j0 = d if d > 0 else 0
        nc = min(len(p1) - i0, len(p2) - j0, len(c1_raw) - i0, len(c2_raw) - j0)
        if nc < 20:
            return None
        a1, a2 = aa1[i0 : i0 + nc], aa2[j0 : j0 + nc]
        mt = (a1 == a2) & (a1 >= 0)
        if int(mt.sum()) < 8:
            return None
        pref = np.empty(nc + 1, dtype=np.int32)
        pref[0] = 0
        np.cumsum(mt, out=pref[1:])
        idx = np.arange(nc)
        c1, c2 = c1_raw[i0 : i0 + nc], c2_raw[j0 : j0 + nc]
        s1, s2 = _GY_64_TO_61[c1], _GY_64_TO_61[c2]
        ok = ((pref[np.minimum(nc, idx + 4)] - pref[np.maximum(0, idx - 3)]) >= 2) & (s1 >= 0) & (s2 >= 0)
        if int(ok.sum()) < 20:
            return None
        p_idx = s1[ok].astype(np.int32) * 61 + s2[ok].astype(np.int32)
        uniq, cnts = np.unique(p_idx, return_counts=True)
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            ll2 = (self._log_p_flat[:, uniq] @ cnts.astype(np.float32)).reshape(self._n_om, self._n_ds)
        oi, di = divmod(int(np.argmax(ll2)), self._n_ds)
        ds_best = float(_GY_DS_GRID[di])
        if 0 < di < self._n_ds - 1:
            x0, x1, x2 = float(_GY_DS_GRID[di - 1]), float(_GY_DS_GRID[di]), float(_GY_DS_GRID[di + 1])
            y0, y1, y2 = float(ll2[oi, di - 1]), float(ll2[oi, di]), float(ll2[oi, di + 1])
            den = (x0 - x1) * (x0 - x2) * (x1 - x2)
            if abs(den) > 1e-12:
                aq = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / den
                bq = (x2 * x2 * (y0 - y1) + x1 * x1 * (y2 - y0) + x0 * x0 * (y1 - y2)) / den
                if aq < -1e-12:
                    xv = -bq / (2.0 * aq)
                    if x0 <= xv <= x2:
                        ds_best = xv
        return round(float(ds_best), 4)


def _estimate_gy94_kappa(pair_rows: list[tuple[int, int, int, float]], gids: list[str], enc_map: dict[int, tuple[np.ndarray, np.ndarray]], prots: list[str]) -> float:
    n4_t = ts4_t = tv4_t = 0.0
    step = max(1, len(pair_rows) // 1000)
    for ia, ib, _, ks_ng in pair_rows[::step]:
        if ks_ng < 0.12 or ks_ng > 1.25:
            continue
        ea, eb = enc_map.get(ia), enc_map.get(ib)
        if ea is None or eb is None:
            continue
        d = _best_k4_diag_fast(prots[ia], prots[ib], None)
        if d is None:
            continue
        i0 = -d if d < 0 else 0
        j0 = d if d > 0 else 0
        nc = min(len(ea[0]) - i0, len(eb[0]) - j0)
        if nc < 25:
            continue
        c1, c2 = ea[0][i0 : i0 + nc], eb[0][j0 : j0 + nc]
        n4_t += float(_GY_4F_N[c1, c2].sum())
        ts4_t += float(_GY_4F_TS[c1, c2].sum())
        tv4_t += float(_GY_4F_TV[c1, c2].sum())
    if n4_t < 200.0 or tv4_t < 10.0:
        return 1.8
    p4, q4 = ts4_t / n4_t, tv4_t / n4_t
    t1, t2 = 1.0 - 2.0 * p4 - q4, 1.0 - 2.0 * q4
    if t1 <= 0.02 or t2 <= 0.02:
        return 1.8
    a = max(0.0, -0.5 * math.log(t1) + 0.25 * math.log(t2))
    b = max(0.0, -0.5 * math.log(t2))
    return float(max(1.2, min(2.8, 2.0 * a / b))) if b > 0.01 else 1.8


def solve(train_dir: Path, test_dir: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    dosage_models = _cached_dosage(train_dir)

    te_genes = pd.read_parquet(test_dir / "genes.parquet").reset_index(drop=True)
    te_cds = _load_fasta(test_dir / "cds_sequences.fa")
    sis_cds = _load_fasta(test_dir / "sister_cds.fa")
    out_cds = _load_fasta(test_dir / "outgroup_cds.fa")
    ctx = json.loads((test_dir / "species_context.json").read_text(encoding="utf-8"))

    gids = te_genes["gene_id"].astype(str).tolist()
    chrs = te_genes["chrom"].astype(str).tolist()
    prots = [_translate(te_cds.get(g, "")) for g in gids]

    # 1. Pre-encode focal k=5 once and reuse across S5 synteny augmentation, rate calibration, and SSD rescue
    f_km5_pair = _encode_km5_pairs(prots)
    verified, pair_rows, best_hom, ssd_candidates, hom_burden = _discover_homologs_and_synteny(
        te_genes, gids, te_cds, prots, f_km5_pair=f_km5_pair
    )

    anchor_set = {(min(ia, ib), max(ia, ib)) for ia, ib, _, _ in pair_rows}
    ssd_ks_list: list[float] = []
    for ia, ib, _ in ssd_candidates:
        if len(ssd_ks_list) >= 350:
            break
        if (ia, ib) in anchor_set:
            continue
        ks, _, aaid, valid, _, _ = _codon_ks_ka_both(
            te_cds.get(gids[ia], ""), prots[ia], te_cds.get(gids[ib], ""), prots[ib], min_valid=25
        )
        if valid >= 25 and aaid >= 0.30 and ks < 3.5:
            ssd_ks_list.append(ks)

    # 2. Rate calibration reusing pre-encoded focal k=5
    rates = _estimate_rates(
        te_cds,
        sis_cds,
        out_cds,
        ctx,
        te_prots=dict(zip(gids, prots)),
        q_km_pre=f_km5_pair if list(te_cds.keys()) == gids else None,
    )

    # 3. Block-median WGD peak discovery, clock-free RBH triplet topology & EM L-shaped SSD testing
    ssd_summary, events = _fit_ssd_and_wgd_peaks(
        pair_rows,
        verified,
        chrs,
        np.array(ssd_ks_list, dtype=float),
        rates,
        ctx,
        gids=gids,
        te_cds=te_cds,
        prots=prots,
        sis_cds=sis_cds,
    )

    wgd_gene_idx: set[int] = set()
    paralog_stats: dict[int, list[tuple[float, float, float]]] = defaultdict(list)
    pred_pairs_out: list[dict[str, Any]] = []
    for ia, ib, bid, ks in pair_rows:
        wgd_gene_idx.add(ia)
        wgd_gene_idx.add(ib)
        v_info = verified.get((ia, ib))
        if v_info is not None:
            v_ks, v_ka, v_aaid, _, _, _ = v_info
            item = (v_ka, v_ka / max(v_ks, 0.05), v_aaid)
            paralog_stats[ia].append(item)
            paralog_stats[ib].append(item)
        best_ev = min(events, key=lambda e: abs(ks - e["ks_peak"]))["event_id"] if events else "UNASSIGNED"
        pred_pairs_out.append(
            {
                "gene_a": gids[ia],
                "gene_b": gids[ib],
                "pred_ks": round(ks, 4),
                "block_id": f"BLK_{bid:05d}",
                "pred_event_id": best_ev,
            }
        )

    # 4. Dosage-balance complex ranking on WGD ohnologs
    wgd_idx_sorted = sorted(wgd_gene_idx)
    dosage_map: dict[int, float] = {}
    if dosage_models is not None and wgd_idx_sorted:
        hgb4, hgb3, et, rf, lr, m1, m2, m3 = dosage_models
        X_wgd = _build_dosage_features(
            te_genes,
            gids,
            te_cds,
            prots,
            wgd_idx_sorted,
            paralog_stats,
            sis_cds,
            out_cds,
            hom_burden,
            sis_prots_map=rates.get("sis_prots"),
            out_prots_map=rates.get("out_prots"),
            rates=rates,
        )
        p_mlp = (
            m1.predict_proba(X_wgd)[:, 1]
            + m2.predict_proba(X_wgd)[:, 1]
            + m3.predict_proba(X_wgd)[:, 1]
        ) / 3.0
        probs = (
            0.22 * hgb4.predict_proba(X_wgd)[:, 1]
            + 0.14 * hgb3.predict_proba(X_wgd)[:, 1]
            + 0.14 * et.predict_proba(X_wgd)[:, 1]
            + 0.14 * rf.predict_proba(X_wgd)[:, 1]
            + 0.10 * lr.predict_proba(X_wgd)[:, 1]
            + 0.26 * p_mlp
        )
        for gi, sc in zip(wgd_idx_sorted, probs.tolist()):
            dosage_map[gi] = round(float(sc), 4)

    # 5. Codon-verified residual k=5 + shared Murphy-10 reduced k=7/k=6 homology rescue for divergent SSDs
    ords_arr = te_genes["gene_order"].to_numpy(dtype=np.int32)
    _rescue_residual_singletons_k5(
        gids, chrs, ords_arr, te_cds, prots, f_km5_pair[0], f_km5_pair[1], wgd_gene_idx, best_hom
    )
    pre_murphy: tuple[np.ndarray, np.ndarray] | None = None
    if prots:
        _joined_m = "|".join(prots)
        _raw_m = np.frombuffer(_joined_m.encode("ascii", "replace"), dtype=np.uint8)
        pre_murphy = (_MURPHY10_LUT[_raw_m], np.cumsum(_raw_m == 124, dtype=np.int32))
    red_enc_cache: dict[int, tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None] = {}
    red_sort_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    _rescue_residual_singletons_red_k(
        gids, chrs, ords_arr, prots, wgd_gene_idx, best_hom,
        k=7, min_cnt=4, max_freq=55, min_nv=28, min_ex=0.24, min_rd=0.44, min_cov=0.14, topn=3,
        pre_murphy=pre_murphy, enc_cache=red_enc_cache, sort_cache=red_sort_cache,
    )
    _rescue_residual_singletons_red_k(
        gids, chrs, ords_arr, prots, wgd_gene_idx, best_hom,
        k=6, min_cnt=5, max_freq=50, min_nv=28, min_ex=0.25, min_rd=0.45, min_cov=0.14, topn=3,
        pre_murphy=pre_murphy, enc_cache=red_enc_cache, sort_cache=red_sort_cache,
    )

    # 6. 5-class duplication mode classification
    gene_out: list[dict[str, Any]] = []
    for i, gid in enumerate(gids):
        if i in wgd_gene_idx:
            mode = "WGD_OHNOLOG"
        else:
            hom_info = best_hom.get(i)
            if hom_info is None:
                mode = "SINGLETON"
            else:
                min_d = hom_info[1]
                mode = "TANDEM_SSD" if min_d <= 2 else ("PROXIMAL_SSD" if min_d <= 11 else "DISPERSED_SSD")
        gene_out.append(
            {
                "gene_id": gid,
                "pred_dup_mode": mode,
                "dosage_retention_score": dosage_map.get(i, 0.1),
            }
        )

    # 6b. S3-v11 CODEML (GY94+F3x4) unsaturated Ks recomputation for emitted anchor pairs
    if pred_pairs_out:
        enc_map: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for gi in wgd_gene_idx:
            s_seq = te_cds.get(gids[gi])
            if s_seq:
                enc_map[gi] = _gy_encode_cds(s_seq)
        kappa_gy = _estimate_gy94_kappa(pair_rows, gids, enc_map, prots)
        gy_model = _GY94F3x4Fast(te_cds, kappa=kappa_gy)
        ev_gy_ks: dict[str, list[float]] = defaultdict(list)
        for idx_p, (ia, ib, _bid, _ks_ng) in enumerate(pair_rows):
            ea, eb = enc_map.get(ia), enc_map.get(ib)
            if ea is None or eb is None:
                continue
            ds_gy = gy_model.estimate_pair(ea[0], ea[1], prots[ia], eb[0], eb[1], prots[ib])
            if ds_gy is not None:
                pred_pairs_out[idx_p]["pred_ks"] = ds_gy
                ev_id = pred_pairs_out[idx_p]["pred_event_id"]
                if ev_id and ev_id != "UNASSIGNED":
                    ev_gy_ks[ev_id].append(ds_gy)
        for ev in events:
            eid = ev.get("event_id", "")
            if eid in ev_gy_ks and len(ev_gy_ks[eid]) >= 5:
                ev["ks_peak_ng86"] = ev["ks_peak"]
                ev["ks_peak"] = round(float(np.median(ev_gy_ks[eid])), 4)

    pd.DataFrame(gene_out).to_parquet(output_dir / "gene_predictions.parquet", index=False)
    pred_pairs_df = pd.DataFrame(
        pred_pairs_out, columns=["gene_a", "gene_b", "pred_ks", "block_id", "pred_event_id"]
    )
    pred_pairs_df.to_parquet(output_dir / "wgd_pair_predictions.parquet", index=False)

    events_out = {
        "focal_substitution_rate_per_mya": rates["r_focal"],
        "sister_ortholog_ks_mode": rates["ks_fs"],
        "rate_adjusted_sister_ks": rates["rate_adj_sis_ks"],
        "ks_method": "GY94+F3x4",
        "ssd_background_model": ssd_summary,
        "events": events,
    }
    (output_dir / "wgd_events_predictions.json").write_text(json.dumps(events_out, indent=2), encoding="utf-8")

    # 7. Aim 1 B1 / S3-v9: Two-branch 3-class Gene x Cell-type LOCKED / PARTIAL / RELAXED prediction
    _predict_cell_dosage_3class(
        train_dir, test_dir, pred_pairs_df, output_dir,
        genes_df=te_genes, cds_map=te_cds, prots=prots,
        gids_genome=gids, paralog_stats=paralog_stats,
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--train-dir", type=Path, required=True)
    p.add_argument("--test-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args()
    solve(args.train_dir, args.test_dir, args.output_dir)


if __name__ == "__main__":
    main()
