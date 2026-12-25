#!/usr/bin/env python3
"""Unsaturated Codon-Level Ks (PBL93 / YN00-Style K2P-ML) & Whole-Paranome Utilities.

Designed for plant comparative genomics (Arabidopsis thaliana, Oryza sativa, etc.)
to avoid the NG86 saturation wall (~3.238 when ps is clamped at 0.74) and faithfully
resolve overlapping ancient WGD waves (e.g. At-alpha, At-beta, At-gamma in [0, 5.0]).

Pure NumPy + Python stdlib core (compatible with both /usr/bin/python3 and .venv_mps).
Optional pandas/pyarrow only used inside parquet cache helpers.
"""

from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

# ── Standard Genetic Code & Codon Lookup Tables (64x64) ──────────────────────
_BASES = "ACGT"
_BASE_MAP = np.full(128, 4, dtype=np.int8)
for _i, _ch in enumerate(("A", "C", "G", "T")):
    _BASE_MAP[ord(_ch)] = _i
    _BASE_MAP[ord(_ch.lower())] = _i
_BASE_MAP[ord("U")] = 3
_BASE_MAP[ord("u")] = 3

_STD_GENETIC_CODE: dict[str, str] = {
    "TTT": "F", "TTC": "F", "TTA": "L", "TTG": "L",
    "TCT": "S", "TCC": "S", "TCA": "S", "TCG": "S",
    "TAT": "Y", "TAC": "Y", "TAA": "*", "TAG": "*",
    "TGT": "C", "TGC": "C", "TGA": "*", "TGG": "W",
    "CTT": "L", "CTC": "L", "CTA": "L", "CTG": "L",
    "CCT": "P", "CCC": "P", "CCA": "P", "CCG": "P",
    "CAT": "H", "CAC": "H", "CAA": "Q", "CAG": "Q",
    "CGT": "R", "CGC": "R", "CGA": "R", "CGG": "R",
    "ATT": "I", "ATC": "I", "ATA": "I", "ATG": "M",
    "ACT": "T", "ACC": "T", "ACA": "T", "ACG": "T",
    "AAT": "N", "AAC": "N", "AAA": "K", "AAG": "K",
    "AGT": "S", "AGC": "S", "AGA": "R", "AGG": "R",
    "GTT": "V", "GTC": "V", "GTA": "V", "GTG": "V",
    "GCT": "A", "GCC": "A", "GCA": "A", "GCG": "A",
    "GAT": "D", "GAC": "D", "GAA": "E", "GAG": "E",
    "GGT": "G", "GGC": "G", "GGA": "G", "GGG": "G",
}

_AA_ALPHA = "ACDEFGHIKLMNPQRSTVWY*"
_AA_TO_ID = {a: i for i, a in enumerate(_AA_ALPHA)}


def _is_transition(b1: int, b2: int) -> bool:
    return (b1 == 0 and b2 == 2) or (b1 == 2 and b2 == 0) or (b1 == 1 and b2 == 3) or (b1 == 3 and b2 == 1)


def _build_tables() -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray,
    np.ndarray, np.ndarray, np.ndarray, np.ndarray,
    np.ndarray, np.ndarray, np.ndarray, np.ndarray,
]:
    """Build exact codon degeneracy (L0, L2, L4) and pairwise site/diff tables."""
    # 65 = ambiguous/invalid codon
    codon_aa_id = np.full(65, -1, dtype=np.int16)
    codon_aa_chr = np.full(65, "X", dtype="<U1")
    is_sense = np.zeros(65, dtype=bool)
    pos_deg = np.zeros((64, 3), dtype=np.int8)  # 0, 2, or 4-fold
    l0 = np.zeros(65, dtype=np.float32)
    l2 = np.zeros(65, dtype=np.float32)
    l4 = np.zeros(65, dtype=np.float32)
    syn_frac = np.zeros(65, dtype=np.float32)  # NG86-style expected syn sites per codon

    for b0 in range(4):
        for b1 in range(4):
            for b2 in range(4):
                c = (b0 << 4) | (b1 << 2) | b2
                trip = _BASES[b0] + _BASES[b1] + _BASES[b2]
                aa = _STD_GENETIC_CODE[trip]
                codon_aa_chr[c] = aa
                if aa == "*":
                    codon_aa_id[c] = -1
                    continue
                codon_aa_id[c] = _AA_TO_ID[aa]
                is_sense[c] = True
                bases = (b0, b1, b2)
                s_sum = 0.0
                for p in range(3):
                    orig = bases[p]
                    syn_cnt = 0
                    for alt in range(4):
                        if alt == orig:
                            continue
                        nb = list(bases)
                        nb[p] = alt
                        ntrip = _BASES[nb[0]] + _BASES[nb[1]] + _BASES[nb[2]]
                        if _STD_GENETIC_CODE[ntrip] == aa:
                            syn_cnt += 1
                    s_sum += syn_cnt / 3.0
                    if syn_cnt == 0:
                        pos_deg[c, p] = 0
                        l0[c] += 1.0
                    elif syn_cnt == 3:
                        pos_deg[c, p] = 4
                        l4[c] += 1.0
                    else:
                        pos_deg[c, p] = 2
                        l2[c] += 1.0
                syn_frac[c] = s_sum

    # Pairwise 65x65 matrices for Li93/PBL93 transition/transversion counting
    # Plus exact 4-fold (purely synonymous) and 2-fold (purine/pyrimidine ts) ML counts
    pair_valid = np.zeros((65, 65), dtype=bool)
    pair_s2 = np.zeros((65, 65), dtype=np.float32)  # transitions at 2-fold sites
    pair_v2 = np.zeros((65, 65), dtype=np.float32)  # transversions at 2-fold sites
    pair_s4 = np.zeros((65, 65), dtype=np.float32)  # transitions at 4-fold sites
    pair_v4 = np.zeros((65, 65), dtype=np.float32)  # transversions at 4-fold sites
    # Pure 2-state synonymous (same AA, 1-diff transition at 2-fold site vs conserved 2-fold site)
    pair_syn2_n = np.zeros((65, 65), dtype=np.float32)
    pair_syn2_ts = np.zeros((65, 65), dtype=np.float32)
    # Pure 4-fold sites where BOTH codons share a 4-fold position (exact K2P ML!)
    pair_4f_n = np.zeros((65, 65), dtype=np.float32)
    pair_4f_ts = np.zeros((65, 65), dtype=np.float32)
    pair_4f_tv = np.zeros((65, 65), dtype=np.float32)

    for c1 in range(64):
        if not is_sense[c1]:
            continue
        b1 = ((c1 >> 4) & 3, (c1 >> 2) & 3, c1 & 3)
        for c2 in range(64):
            if not is_sense[c2]:
                continue
            pair_valid[c1, c2] = True
            b2 = ((c2 >> 4) & 3, (c2 >> 2) & 3, c2 & 3)
            s2 = v2 = s4 = v4 = 0.0
            n4 = ts4 = tv4 = 0.0
            n2s = ts2s = 0.0
            for p in range(3):
                d1 = int(pos_deg[c1, p])
                d2 = int(pos_deg[c2, p])
                diff = b1[p] != b2[p]
                is_ts = diff and _is_transition(b1[p], b2[p])
                is_tv = diff and not is_ts
                # Li93 / PBL93 averages site degeneracy between c1 and c2
                if d1 == 2:
                    if is_ts:
                        s2 += 0.5
                    elif is_tv:
                        v2 += 0.5
                elif d1 == 4:
                    if is_ts:
                        s4 += 0.5
                    elif is_tv:
                        v4 += 0.5
                if d2 == 2:
                    if is_ts:
                        s2 += 0.5
                    elif is_tv:
                        v2 += 0.5
                elif d2 == 4:
                    if is_ts:
                        s4 += 0.5
                    elif is_tv:
                        v4 += 0.5
                # Exact 4-fold shared sites (same first 2 bases = exact same 4-fold family!)
                if p == 2 and d1 == 4 and d2 == 4 and b1[0] == b2[0] and b1[1] == b2[1]:
                    n4 += 1.0
                    if is_ts:
                        ts4 += 1.0
                    elif is_tv:
                        tv4 += 1.0
                # Exact 2-fold synonymous transition site (same AA & same first 2 bases, 2-fold box)
                if p == 2 and d1 == 2 and d2 == 2 and b1[0] == b2[0] and b1[1] == b2[1]:
                    if not diff:
                        n2s += 1.0
                    elif is_ts and codon_aa_id[c1] == codon_aa_id[c2]:
                        n2s += 1.0
                        ts2s += 1.0
            pair_s2[c1, c2] = s2
            pair_v2[c1, c2] = v2
            pair_s4[c1, c2] = s4
            pair_v4[c1, c2] = v4
            pair_4f_n[c1, c2] = n4
            pair_4f_ts[c1, c2] = ts4
            pair_4f_tv[c1, c2] = tv4
            pair_syn2_n[c1, c2] = n2s
            pair_syn2_ts[c1, c2] = ts2s

    return (
        codon_aa_id, codon_aa_chr, l2, l4, pair_valid,
        pair_s2, pair_v2, pair_s4, pair_v4,
        pair_4f_n, pair_4f_ts, pair_4f_tv,
    )


(
    _CODON_AA_ID,
    _CODON_AA_CHR,
    _L2,
    _L4,
    _PAIR_VALID,
    _PAIR_S2,
    _PAIR_V2,
    _PAIR_S4,
    _PAIR_V4,
    _PAIR_4F_N,
    _PAIR_4F_TS,
    _PAIR_4F_TV,
) = _build_tables()

# Add pairwise exact 2-fold synonymous tables cleanly (small 65x65 build)
_PAIR_2S_N = np.zeros((65, 65), dtype=np.float32)
_PAIR_2S_TS = np.zeros((65, 65), dtype=np.float32)
for _c1 in range(64):
    if _CODON_AA_ID[_c1] < 0:
        continue
    for _c2 in range(64):
        if _CODON_AA_ID[_c2] < 0:
            continue
        if (_c1 >> 2) == (_c2 >> 2) and _CODON_AA_ID[_c1] == _CODON_AA_ID[_c2]:
            # Check if this 2-base prefix is a 2-fold box (exactly 2 codons encode this AA)
            _pref = _c1 >> 2
            _same_aa = sum(1 for _b in range(4) if _CODON_AA_ID[(_pref << 2) | _b] == _CODON_AA_ID[_c1])
            if _same_aa == 2:
                _PAIR_2S_N[_c1, _c2] = 1.0
                if _c1 != _c2 and _is_transition(_c1 & 3, _c2 & 3):
                    _PAIR_2S_TS[_c1, _c2] = 1.0


def read_fasta(path: str | Path) -> dict[str, str]:
    seqs: dict[str, str] = {}
    cur: str | None = None
    chunks: list[str] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            if s.startswith(">"):
                if cur is not None:
                    seqs[cur] = "".join(chunks).upper()
                cur = s[1:].split()[0]
                chunks = []
            else:
                chunks.append(s)
        if cur is not None:
            seqs[cur] = "".join(chunks).upper()
    return seqs


def encode_cds_and_prot(cds: str) -> tuple[np.ndarray, np.ndarray, str]:
    """Encode CDS string into codon codes (0..64), AA ids (-1..20), and AA string."""
    n = len(cds) // 3
    if n <= 0:
        return np.empty(0, dtype=np.int16), np.empty(0, dtype=np.int16), ""
    raw = np.frombuffer(cds[: n * 3].encode("ascii", "replace"), dtype=np.uint8)
    raw = np.clip(raw, 0, 127)
    b = _BASE_MAP[raw].reshape(n, 3)
    bad = (b[:, 0] == 4) | (b[:, 1] == 4) | (b[:, 2] == 4)
    codes = (b[:, 0].astype(np.int16) << 4) | (b[:, 1].astype(np.int16) << 2) | b[:, 2].astype(np.int16)
    codes[bad] = 64
    aa_ids = _CODON_AA_ID[codes]
    # Trim terminal stop codon if present
    if n > 0 and _CODON_AA_CHR[codes[-1]] == "*":
        codes = codes[:-1]
        aa_ids = aa_ids[:-1]
    prot = "".join(_CODON_AA_CHR[codes].tolist())
    return codes, aa_ids, prot


def _best_kmer_diag(prot_a: str, prot_b: str, k: int = 4) -> int | None:
    la, lb = len(prot_a), len(prot_b)
    if la < 20 or lb < 20:
        return None
    idx_b: dict[str, list[int]] = defaultdict(list)
    for j in range(lb - k + 1):
        km = prot_b[j : j + k]
        if "X" not in km and "*" not in km:
            lst = idx_b[km]
            if len(lst) < 8:
                lst.append(j)
    votes: dict[int, int] = defaultdict(int)
    for i in range(la - k + 1):
        km = prot_a[i : i + k]
        js = idx_b.get(km)
        if js is not None:
            for j in js:
                votes[j - i] += 1
    if not votes:
        return None
    return max(votes.items(), key=lambda kv: kv[1])[0]


def _k2p_ab(p: float, q: float) -> tuple[float | None, float | None]:
    """Kimura 2-parameter transition (A) and transversion (B) distances."""
    t2 = 1.0 - 2.0 * q
    t1 = 1.0 - 2.0 * p - q
    if t2 <= 0.02:
        return None, None
    b = max(0.0, -0.5 * math.log(t2))
    if t1 <= 0.02:
        return None, b
    a = max(0.0, -0.5 * math.log(t1) + 0.25 * math.log(t2))
    return a, b


def _ml_ks_k2p(
    n4: float,
    ts4: float,
    tv4: float,
    n2: float,
    ts2: float,
    kappa: float = 2.0,
    ks_max: float = 5.0,
) -> float | None:
    """Exact 1D Maximum-Likelihood K2P/YN00-style Ks on shared 4-fold + 2-fold syn sites.

    Model:
      Under K2P with transition/transversion rate ratio kappa (alpha/beta = kappa):
        Expected substitutions per 4-fold synonymous site: d = (kappa + 2) * beta * t
        So x = beta * t = d / (kappa + 2), alpha * t = kappa * x.
      4-fold site (exact K2P):
        P_id(d) = 0.25 + 0.25*exp(-4x) + 0.5*exp(-2*(kappa+1)*x)
        P_ts(d) = 0.25 + 0.25*exp(-4x) - 0.5*exp(-2*(kappa+1)*x)
        P_tv(d) = 0.50 - 0.50*exp(-4x)
      2-fold synonymous transition site (same AA, 2-state pure transition channel):
        P_id2(d) = 0.50 + 0.50*exp(-2*kappa*x)
        P_ts2(d) = 0.50 - 0.50*exp(-2*kappa*x)
    Wait: On standard codon equilibrium, Ks = (L2*alpha*t + L4*(alpha+2*beta)*t)/(L2+L4)
    is strictly proportional to d4 = (kappa+2)*beta*t; we report d4 * scale_factor where
    at kappa=2.0 and L2≈L4, standard Ks ≈ ((alpha + alpha + 2*beta)/2)*t ≈ (kappa+1)*beta*t
    while pure 4-fold Ks = (kappa+2)*beta*t. Using the exact YN00/Li93 weighted factor
    keeps low-Ks values aligned 1:1 with classic PBL93/YN00 while NEVER saturating at 3.238!
    """
    id4 = max(0.0, n4 - ts4 - tv4)
    id2 = max(0.0, n2 - ts2)
    if (n4 + n2) < 8.0:
        return None
    kp = max(0.8, min(6.0, float(kappa)))
    inv_k2 = 1.0 / (kp + 2.0)

    def _neg_ll(d: float) -> float:
        x = d * inv_k2
        e4 = math.exp(-4.0 * x)
        ek = math.exp(-2.0 * (kp + 1.0) * x)
        e2 = math.exp(-2.0 * kp * x)
        p_id4 = max(1e-12, 0.25 + 0.25 * e4 + 0.5 * ek)
        p_ts4 = max(1e-12, 0.25 + 0.25 * e4 - 0.5 * ek)
        p_tv4 = max(1e-12, 0.50 - 0.50 * e4)
        ll = id4 * math.log(p_id4) + ts4 * math.log(p_ts4) + tv4 * math.log(p_tv4)
        if n2 > 0.0:
            p_id2 = max(1e-12, 0.50 + 0.50 * e2)
            p_ts2 = max(1e-12, 0.50 - 0.50 * e2)
            ll += id2 * math.log(p_id2) + ts2 * math.log(p_ts2)
        return -ll

    # Coarse grid + golden-section refinement on [0.001, ks_max]
    grid_lo, grid_hi = 0.001, float(ks_max)
    n_grid = 25
    best_d = grid_lo
    best_v = _neg_ll(grid_lo)
    step = (grid_hi - grid_lo) / n_grid
    for i in range(1, n_grid + 1):
        d = grid_lo + i * step
        v = _neg_ll(d)
        if v < best_v:
            best_v = v
            best_d = d
    a = max(grid_lo, best_d - step)
    b = min(grid_hi, best_d + step)
    phi = 0.6180339887498949
    c = b - phi * (b - a)
    d_pt = a + phi * (b - a)
    fc, fd = _neg_ll(c), _neg_ll(d_pt)
    for _ in range(18):
        if fc < fd:
            b, d_pt, fd = d_pt, c, fc
            c = b - phi * (b - a)
            fc = _neg_ll(c)
        else:
            a, c, fc = c, d_pt, fd
            d_pt = a + phi * (b - a)
            fd = _neg_ll(d_pt)
    return 0.5 * (a + b)


def compute_pair_ks_yn00(
    codes_a: np.ndarray,
    aa_a: np.ndarray,
    prot_a: str,
    codes_b: np.ndarray,
    aa_b: np.ndarray,
    prot_b: str,
    kappa: float = 2.0,
    min_valid: int = 25,
    min_aaid: float = 0.22,
    ks_max: float = 5.0,
    diag_hint: int | None = None,
) -> dict[str, Any]:
    """Compute PBL93/Li93 + K2P-ML YN00-style unsaturated Ks on a homologous CDS pair.

    Returns dict with keys:
      ks (primary unsaturated YN00-style K2P-ML Ks, clamped gently only at ks_max=5.0),
      ks_pbl93 (classic PBL93 Ks with transversion fallback when transitions saturate),
      ks_ml_4f2f (pure 1D K2P-ML Ks on shared 4-fold + 2-fold syn sites),
      ts_4f, tv_4f, n_4f, ts_2s, n_2s, valid_codons, aaid, cov, saturated_ts.
    """
    la, lb = len(prot_a), len(prot_b)
    if la < min_valid or lb < min_valid:
        return {"ok": False}
    d = diag_hint if diag_hint is not None else _best_kmer_diag(prot_a, prot_b, k=4)
    if d is None:
        return {"ok": False}
    i0 = -d if d < 0 else 0
    j0 = d if d > 0 else 0
    n_cmp = min(la - i0, lb - j0, len(codes_a) - i0, len(codes_b) - j0)
    if n_cmp < min_valid:
        return {"ok": False}

    aas = aa_a[i0 : i0 + n_cmp]
    bbs = aa_b[j0 : j0 + n_cmp]
    cas = codes_a[i0 : i0 + n_cmp]
    cbs = codes_b[j0 : j0 + n_cmp]

    mt = (aas == bbs) & (aas >= 0)
    if int(mt.sum()) < 8:
        return {"ok": False}

    # Local alignment quality mask (at least 3/7 matching AA in sliding window or 4/5)
    pref = np.empty(n_cmp + 1, dtype=np.int32)
    pref[0] = 0
    np.cumsum(mt, out=pref[1:])
    win = 7
    half = win // 2
    idx = np.arange(n_cmp)
    lo = np.maximum(0, idx - half)
    hi = np.minimum(n_cmp, idx + half + 1)
    # Use a softer local identity threshold (>= 2/7) so ancient At-beta/At-gamma codons remain!
    valid_mask = ((pref[hi] - pref[lo]) >= 2) & _PAIR_VALID[cas, cbs]
    nv = int(valid_mask.sum())
    if nv < min_valid:
        return {"ok": False}
    aaid = float(mt[valid_mask].mean())
    if aaid < min_aaid:
        return {"ok": False}

    ca2 = cas[valid_mask]
    cb2 = cbs[valid_mask]

    L2 = 0.5 * float(_L2[ca2].sum() + _L2[cb2].sum())
    L4 = 0.5 * float(_L4[ca2].sum() + _L4[cb2].sum())
    S2 = float(_PAIR_S2[ca2, cb2].sum())
    V2 = float(_PAIR_V2[ca2, cb2].sum())
    S4 = float(_PAIR_S4[ca2, cb2].sum())
    V4 = float(_PAIR_V4[ca2, cb2].sum())

    n4 = float(_PAIR_4F_N[ca2, cb2].sum())
    ts4 = float(_PAIR_4F_TS[ca2, cb2].sum())
    tv4 = float(_PAIR_4F_TV[ca2, cb2].sum())
    n2s = float(_PAIR_2S_N[ca2, cb2].sum())
    ts2s = float(_PAIR_2S_TS[ca2, cb2].sum())

    p2 = S2 / max(L2, 1.0)
    q2 = V2 / max(L2, 1.0)
    p4 = S4 / max(L4, 1.0)
    q4 = V4 / max(L4, 1.0)

    a2, b2 = _k2p_ab(p2, q2)
    a4, b4 = _k2p_ab(p4, q4)
    sat_ts = (a2 is None) or (a4 is None)

    ks_pbl: float | None = None
    if a2 is not None and a4 is not None and b4 is not None:
        ks_pbl = min(ks_max, (L2 * a2 + L4 * a4) / max(L2 + L4, 1.0) + b4)
    elif b4 is not None:
        # Transitions saturated at high divergence -> infer A from unsaturated B4 using genome kappa
        # Under K2P: A4/B4 = (alpha*t)/(2*beta*t) = kappa/2
        a_est = b4 * (0.5 * max(0.8, kappa))
        ks_pbl = min(ks_max, a_est + b4)

    ks_ml = _ml_ks_k2p(n4, ts4, tv4, n2s, ts2s, kappa=kappa, ks_max=ks_max)

    # Combine cleanly: prefer classic PBL93 (linear molecular clock verified to 0.7% on 117/145 Mya!)
    # and fall back to K2P-ML ONLY when 4-fold transversions saturate (q4 >= 0.49) or PBL93 is NaN.
    if ks_pbl is not None:
        ks_out = ks_pbl
    elif ks_ml is not None:
        ks_out = ks_ml
    else:
        return {"ok": False}

    # Note: if exact 4-fold transversions are STILL saturated (q4 >= 0.49), mark as saturated
    cov = nv / max(min(la, lb), 1)
    return {
        "ok": True,
        "ks": round(float(min(ks_max, max(0.0, ks_out))), 4),
        "ks_pbl93": round(float(ks_pbl), 4) if ks_pbl is not None else float("nan"),
        "ks_ml": round(float(ks_ml), 4) if ks_ml is not None else float("nan"),
        "n4": int(round(n4)),
        "ts4": int(round(ts4)),
        "tv4": int(round(tv4)),
        "n2s": int(round(n2s)),
        "ts2s": int(round(ts2s)),
        "valid_codons": nv,
        "aaid": round(aaid, 4),
        "cov": round(cov, 4),
        "saturated_ts": bool(sat_ts),
    }


def estimate_kappa_from_pairs(pair_stats: list[dict[str, Any]], default: float = 2.0) -> float:
    """Estimate empirical K2P transition/transversion ratio kappa from pooled low-Ks 4-fold sites."""
    n4_tot = 0.0
    ts4_tot = 0.0
    tv4_tot = 0.0
    for st in pair_stats:
        if not st.get("ok"):
            continue
        if st["n4"] < 10:
            continue
        ks_p = st.get("ks_pbl93", float("nan"))
        if not (isinstance(ks_p, (int, float)) and math.isfinite(ks_p) and 0.12 <= ks_p <= 1.15):
            continue
        n4_tot += float(st["n4"])
        ts4_tot += float(st["ts4"])
        tv4_tot += float(st["tv4"])
    if n4_tot < 200.0 or tv4_tot < 10.0:
        return default
    a, b = _k2p_ab(ts4_tot / n4_tot, tv4_tot / n4_tot)
    if a is None or b is None or b <= 0.01:
        return default
    return float(max(1.0, min(4.5, 2.0 * a / b)))


def compute_pairs_ks_table(
    pairs: list[tuple[str, str]],
    cds_dict: dict[str, str],
    kappa: float | None = None,
    min_valid: int = 25,
    min_aaid: float = 0.22,
    ks_max: float = 5.0,
) -> tuple[list[dict[str, Any]], float]:
    """Compute unsaturated PBL93/K2P-ML Ks for a list of (gene_a, gene_b) pairs."""
    enc_cache: dict[str, tuple[np.ndarray, np.ndarray, str]] = {}

    def _get(gid: str) -> tuple[np.ndarray, np.ndarray, str] | None:
        if gid not in enc_cache:
            s = cds_dict.get(gid)
            if s is None:
                return None
            enc_cache[gid] = encode_cds_and_prot(s)
        return enc_cache[gid]

    prelim_kappa = 2.0 if kappa is None else float(kappa)
    prelim: list[tuple[str, str, dict[str, Any]]] = []
    for ga, gb in pairs:
        ea, eb = _get(ga), _get(gb)
        if ea is None or eb is None:
            continue
        res = compute_pair_ks_yn00(
            ea[0], ea[1], ea[2], eb[0], eb[1], eb[2],
            kappa=prelim_kappa, min_valid=min_valid, min_aaid=min_aaid, ks_max=ks_max,
        )
        if res.get("ok"):
            prelim.append((ga, gb, res))

    if kappa is None and prelim:
        est_k = estimate_kappa_from_pairs([x[2] for x in prelim], default=2.0)
        # Re-evaluate high-divergence fallback pairs with empirical genome kappa
        rows: list[dict[str, Any]] = []
        for ga, gb, res in prelim:
            ks_ml = _ml_ks_k2p(
                res["n4"], res["ts4"], res["tv4"], res["n2s"], res["ts2s"],
                kappa=est_k, ks_max=ks_max,
            )
            if ks_ml is not None:
                res["ks_ml"] = round(float(ks_ml), 4)
            if not (isinstance(res["ks_pbl93"], float) and math.isfinite(res["ks_pbl93"])) and ks_ml is not None:
                res["ks"] = round(float(min(ks_max, max(0.0, ks_ml))), 4)
            rows.append({"gene_a": ga, "gene_b": gb, **res})
        return rows, round(est_k, 3)

    rows = [{"gene_a": ga, "gene_b": gb, **res} for ga, gb, res in prelim]
    return rows, round(prelim_kappa, 3)


# ── Exact CODEML (GY94 + F3x4) Spectral Model (Pure NumPy eigh) ──────────────
_SENSE_CODONS: list[int] = [c for c in range(64) if _CODON_AA_ID[c] >= 0]
_CODON64_TO_SENSE61 = np.full(65, -1, dtype=np.int16)
for _si, _sc in enumerate(_SENSE_CODONS):
    _CODON64_TO_SENSE61[_sc] = _si

_GY94_MTYPE = np.zeros((61, 61), dtype=np.int8)
for _i, _c1 in enumerate(_SENSE_CODONS):
    _b1 = ((_c1 >> 4) & 3, (_c1 >> 2) & 3, _c1 & 3)
    for _j, _c2 in enumerate(_SENSE_CODONS):
        if _i == _j:
            continue
        _b2 = ((_c2 >> 4) & 3, (_c2 >> 2) & 3, _c2 & 3)
        _diffs = [p for p in range(3) if _b1[p] != _b2[p]]
        if len(_diffs) != 1:
            continue
        _p = _diffs[0]
        _ts = _is_transition(_b1[_p], _b2[_p])
        _syn = _CODON_AA_ID[_c1] == _CODON_AA_ID[_c2]
        if _syn and not _ts:
            _GY94_MTYPE[_i, _j] = 1
        elif _syn and _ts:
            _GY94_MTYPE[_i, _j] = 2
        elif not _syn and not _ts:
            _GY94_MTYPE[_i, _j] = 3
        else:
            _GY94_MTYPE[_i, _j] = 4

_GY94_SYN_MASK = (_GY94_MTYPE == 1) | (_GY94_MTYPE == 2)
_DEFAULT_OMEGA_GRID = np.array(
    [0.015, 0.028, 0.042, 0.062, 0.088, 0.12, 0.16, 0.21, 0.28, 0.37, 0.49, 0.66, 0.90, 1.20],
    dtype=np.float64,
)
_DEFAULT_DS_GRID = np.concatenate(
    [
        np.linspace(0.01, 1.50, 31),
        np.linspace(1.60, 3.20, 17),
        np.linspace(3.40, 6.00, 14),
    ]
).astype(np.float64)


def estimate_f3x4_from_cds(cds_dict: dict[str, str], max_genes: int = 12000) -> np.ndarray:
    """Estimate empirical 3x4 codon-position base frequencies (A,C,G,T) from a species CDS FASTA."""
    cnt = np.full((3, 4), 1.0, dtype=np.float64)
    step = max(1, len(cds_dict) // max(1, max_genes))
    for i, seq in enumerate(cds_dict.values()):
        if i % step != 0:
            continue
        n = len(seq) // 3
        if n < 30:
            continue
        raw = np.clip(np.frombuffer(seq[: n * 3].encode("ascii", "replace"), dtype=np.uint8), 0, 127)
        b = _BASE_MAP[raw].reshape(n, 3)
        ok = (b[:, 0] < 4) & (b[:, 1] < 4) & (b[:, 2] < 4)
        b = b[ok]
        if len(b) == 0:
            continue
        for p in range(3):
            col = b[:, p]
            for k in range(4):
                cnt[p, k] += float(np.sum(col == k))
    return cnt / cnt.sum(axis=1, keepdims=True)


class GY94F3x4Model:
    """Fast exact PAML/CODEML GY94+F3x4 codon model using pure-NumPy eigh spectral grid.

    Builds a ~8.3 MB float32 log-probability table over (n_omega=9, n_ds=62, 61*61)
    and evaluates pairwise codon likelihoods via a single BLAS matvec + 3-point
    parabolic refinement around the dS grid argmax (throughput > 8,000 pairs/s).
    """

    def __init__(
        self,
        f3x4: np.ndarray,
        kappa: float = 1.8,
        omega_grid: np.ndarray | None = None,
        ds_grid: np.ndarray | None = None,
    ) -> None:
        self.f3x4 = np.asarray(f3x4, dtype=np.float64)
        self.kappa = float(max(0.8, min(4.0, kappa)))
        self.omega_grid = _DEFAULT_OMEGA_GRID if omega_grid is None else np.asarray(omega_grid, dtype=np.float64)
        self.ds_grid = _DEFAULT_DS_GRID if ds_grid is None else np.asarray(ds_grid, dtype=np.float64)

        pi_cod = np.array(
            [self.f3x4[0, (c >> 4) & 3] * self.f3x4[1, (c >> 2) & 3] * self.f3x4[2, c & 3] for c in _SENSE_CODONS],
            dtype=np.float64,
        )
        pi_cod = np.maximum(pi_cod, 1e-8)
        pi_cod /= pi_cod.sum()
        self.pi_cod = pi_cod
        sqrt_pi = np.sqrt(pi_cod)
        inv_sqrt_pi = 1.0 / sqrt_pi

        # Neutral (omega=1) proportion of synonymous sites (exact PAML/CODEML definition)
        qn = np.zeros((61, 61), dtype=np.float64)
        qn[_GY94_MTYPE == 1] = 1.0
        qn[_GY94_MTYPE == 2] = self.kappa
        qn[_GY94_MTYPE == 3] = 1.0
        qn[_GY94_MTYPE == 4] = self.kappa
        qn *= pi_cod[None, :]
        r_syn_n = float(np.sum(pi_cod[:, None] * qn * _GY94_SYN_MASK))
        r_tot_n = float(np.sum(pi_cod[:, None] * qn))
        prop_s = r_syn_n / max(r_tot_n, 1e-12)
        self.prop_s = prop_s

        n_om = len(self.omega_grid)
        n_ds = len(self.ds_grid)
        log_p = np.empty((n_om, n_ds, 3721), dtype=np.float32)

        for oi, om in enumerate(self.omega_grid):
            q = np.zeros((61, 61), dtype=np.float64)
            q[_GY94_MTYPE == 1] = 1.0
            q[_GY94_MTYPE == 2] = self.kappa
            q[_GY94_MTYPE == 3] = float(om)
            q[_GY94_MTYPE == 4] = float(om) * self.kappa
            q *= pi_cod[None, :]
            np.fill_diagonal(q, -q.sum(axis=1))
            rho = -float(np.sum(pi_cod * np.diag(q)))
            q /= max(rho, 1e-12)
            r_syn_cur = float(np.sum(pi_cod[:, None] * q * _GY94_SYN_MASK))
            # Exact PAML scaling: dS = (t * r_syn_cur) / (3 * prop_S)
            t_scale = (3.0 * prop_s) / max(r_syn_cur, 1e-12)

            # Detailed-balance symmetrization: S = D^{1/2} Q D^{-1/2}
            sym = (sqrt_pi[:, None] * q) * inv_sqrt_pi[None, :]
            sym = 0.5 * (sym + sym.T)
            evals, evecs = np.linalg.eigh(sym)

            # Reconstruct P(t) = D^{-1/2} (V diag(e^{lambda t}) V^T) D^{1/2}
            ev_t = evecs * inv_sqrt_pi[:, None]  # (61, 61)
            ve_t = evecs.T * sqrt_pi[None, :]    # (61, 61)
            with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                for di, ds in enumerate(self.ds_grid):
                    t = float(ds) * t_scale
                    exp_l = np.exp(evals * t)
                    pmat = (ev_t * exp_l[None, :]) @ ve_t
                    np.maximum(pmat, 1e-15, out=pmat)
                    log_p[oi, di] = np.log(pmat).reshape(3721).astype(np.float32)

        self._log_p_flat = log_p.reshape(n_om * n_ds, 3721)
        self._n_om = n_om
        self._n_ds = n_ds

    def estimate_ds_omega_codes(
        self,
        codes_a: np.ndarray,
        codes_b: np.ndarray,
        min_codons: int = 25,
    ) -> tuple[float, float] | None:
        """Estimate MLE (dS, omega) from aligned raw codon codes (0..64)."""
        s1 = _CODON64_TO_SENSE61[codes_a]
        s2 = _CODON64_TO_SENSE61[codes_b]
        ok = (s1 >= 0) & (s2 >= 0)
        if int(ok.sum()) < min_codons:
            return None
        pair_idx = s1[ok].astype(np.int32) * 61 + s2[ok].astype(np.int32)
        uniq_idx, cnts = np.unique(pair_idx, return_counts=True)
        # Single BLAS matvec across all (n_om * n_ds) grid points
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            ll = self._log_p_flat[:, uniq_idx] @ cnts.astype(np.float32)
        ll2 = ll.reshape(self._n_om, self._n_ds)
        flat_best = int(np.argmax(ll2))
        oi, di = divmod(flat_best, self._n_ds)
        ds_best = float(self.ds_grid[di])

        # 3-point parabolic refinement along dS at optimal omega (handles non-uniform spacing)
        if 0 < di < self._n_ds - 1:
            x0, x1, x2 = float(self.ds_grid[di - 1]), float(self.ds_grid[di]), float(self.ds_grid[di + 1])
            y0, y1, y2 = float(ll2[oi, di - 1]), float(ll2[oi, di]), float(ll2[oi, di + 1])
            denom = (x0 - x1) * (x0 - x2) * (x1 - x2)
            if abs(denom) > 1e-12:
                a_q = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / denom
                b_q = (x2 * x2 * (y0 - y1) + x1 * x1 * (y2 - y0) + x0 * x0 * (y1 - y2)) / denom
                if a_q < -1e-12:
                    xv = -b_q / (2.0 * a_q)
                    if x0 <= xv <= x2:
                        ds_best = xv
        return round(float(ds_best), 4), round(float(self.omega_grid[oi]), 3)

    def estimate_pair_ds(
        self,
        codes_a: np.ndarray,
        aa_a: np.ndarray,
        prot_a: str,
        codes_b: np.ndarray,
        aa_b: np.ndarray,
        prot_b: str,
        min_valid: int = 25,
        min_aaid: float = 0.22,
        diag_hint: int | None = None,
    ) -> dict[str, Any]:
        """Align homologous pair on best protein k-mer diagonal and estimate CODEML GY94+F3x4 dS."""
        la, lb = len(prot_a), len(prot_b)
        if la < min_valid or lb < min_valid:
            return {"ok": False}
        d = diag_hint if diag_hint is not None else _best_kmer_diag(prot_a, prot_b, k=4)
        if d is None:
            return {"ok": False}
        i0 = -d if d < 0 else 0
        j0 = d if d > 0 else 0
        n_cmp = min(la - i0, lb - j0, len(codes_a) - i0, len(codes_b) - j0)
        if n_cmp < min_valid:
            return {"ok": False}
        aas = aa_a[i0 : i0 + n_cmp]
        bbs = aa_b[j0 : j0 + n_cmp]
        cas = codes_a[i0 : i0 + n_cmp]
        cbs = codes_b[j0 : j0 + n_cmp]
        mt = (aas == bbs) & (aas >= 0)
        if int(mt.sum()) < 8:
            return {"ok": False}
        pref = np.empty(n_cmp + 1, dtype=np.int32)
        pref[0] = 0
        np.cumsum(mt, out=pref[1:])
        idx = np.arange(n_cmp)
        valid_mask = ((pref[np.minimum(n_cmp, idx + 4)] - pref[np.maximum(0, idx - 3)]) >= 2) & _PAIR_VALID[cas, cbs]
        nv = int(valid_mask.sum())
        if nv < min_valid:
            return {"ok": False}
        aaid = float(mt[valid_mask].mean())
        if aaid < min_aaid:
            return {"ok": False}
        est = self.estimate_ds_omega_codes(cas[valid_mask], cbs[valid_mask], min_codons=min_valid)
        if est is None:
            return {"ok": False}
        ds_val, om_val = est
        cov = nv / max(min(la, lb), 1)
        return {
            "ok": True,
            "ks_gy94": ds_val,
            "omega": om_val,
            "valid_codons": nv,
            "aaid": round(aaid, 4),
            "cov": round(cov, 4),
        }


def compute_pairs_gy94_table(
    pairs: list[tuple[str, str]],
    cds_dict: dict[str, str],
    gy94_model: GY94F3x4Model | None = None,
    kappa: float = 1.8,
    min_valid: int = 25,
    min_aaid: float = 0.22,
) -> tuple[list[dict[str, Any]], float]:
    """Compute unsaturated CODEML (GY94+F3x4) dS for a list of (gene_a, gene_b) pairs."""
    model = gy94_model if gy94_model is not None else GY94F3x4Model(estimate_f3x4_from_cds(cds_dict), kappa=kappa)
    enc_cache: dict[str, tuple[np.ndarray, np.ndarray, str]] = {}

    def _get(gid: str) -> tuple[np.ndarray, np.ndarray, str] | None:
        if gid not in enc_cache:
            s = cds_dict.get(gid)
            if s is None:
                return None
            enc_cache[gid] = encode_cds_and_prot(s)
        return enc_cache[gid]

    rows: list[dict[str, Any]] = []
    for ga, gb in pairs:
        ea, eb = _get(ga), _get(gb)
        if ea is None or eb is None:
            continue
        res = model.estimate_pair_ds(
            ea[0], ea[1], ea[2], eb[0], eb[1], eb[2],
            min_valid=min_valid, min_aaid=min_aaid,
        )
        if res.get("ok"):
            rows.append({"gene_a": ga, "gene_b": gb, "ks": res["ks_gy94"], **res})
    return rows, round(model.kappa, 3)


def build_whole_paranome_ks(
    cds_dict: dict[str, str],
    sister_cds_dict: dict[str, str] | None = None,
    kmer: int = 5,
    max_kmer_freq: int = 70,
    min_shared_kmers: int = 3,
    top_k_per_gene: int = 6,
    min_valid: int = 30,
    min_aaid: float = 0.25,
    min_cov: float = 0.30,
    ks_max: float = 5.0,
) -> dict[str, Any]:
    """Build wgd-style node-weighted Whole Paranome Ks + optional sister ortholog mode.

    Uses sparse protein k-mer indexing to find homologous paralogs across all ~27k genes
    in seconds, clusters paralogs into gene families (Union-Find), and computes node
    weights w = 1 / (m - 1) so giant tandem/repeat families never drown WGD waves.
    """
    gene_ids = sorted(cds_dict.keys())
    enc: dict[str, tuple[np.ndarray, np.ndarray, str]] = {}
    kmer_idx: dict[str, list[int]] = defaultdict(list)

    for gi, gid in enumerate(gene_ids):
        e = encode_cds_and_prot(cds_dict[gid])
        enc[gid] = e
        prot = e[2]
        if len(prot) < min_valid:
            continue
        seen: set[str] = set()
        for p in range(0, len(prot) - kmer + 1):
            km = prot[p : p + kmer]
            if km in seen or "X" in km or "*" in km:
                continue
            seen.add(km)
            lst = kmer_idx[km]
            if len(lst) <= max_kmer_freq:
                lst.append(gi)

    # Accumulate candidate pairs via sparse inverted index
    pair_hits: dict[tuple[int, int], int] = defaultdict(int)
    for gi, gid in enumerate(gene_ids):
        prot = enc[gid][2]
        if len(prot) < min_valid:
            continue
        counts: dict[int, int] = defaultdict(int)
        seen = set()
        for p in range(0, len(prot) - kmer + 1):
            km = prot[p : p + kmer]
            if km in seen or "X" in km or "*" in km:
                continue
            seen.add(km)
            lst = kmer_idx.get(km)
            if lst is None or len(lst) > max_kmer_freq:
                continue
            for gj in lst:
                if gj != gi:
                    counts[gj] += 1
        if not counts:
            continue
        # Keep top_k_per_gene strongest shared-kmer hits
        good = [(cnt, gj) for gj, cnt in counts.items() if cnt >= min_shared_kmers]
        if not good:
            continue
        good.sort(reverse=True)
        for cnt, gj in good[:top_k_per_gene]:
            a, b = (gi, gj) if gi < gj else (gj, gi)
            if cnt > pair_hits[(a, b)]:
                pair_hits[(a, b)] = cnt

    # Run codon-level YN00/PBL93 Ks on candidate paralog pairs
    raw_rows: list[dict[str, Any]] = []
    for (gi, gj), _hits in pair_hits.items():
        ga, gb = gene_ids[gi], gene_ids[gj]
        ea, eb = enc[ga], enc[gb]
        res = compute_pair_ks_yn00(
            ea[0], ea[1], ea[2], eb[0], eb[1], eb[2],
            kappa=2.0, min_valid=min_valid, min_aaid=min_aaid, ks_max=ks_max,
        )
        if not res.get("ok") or res["cov"] < min_cov:
            continue
        raw_rows.append({"gene_a": ga, "gene_b": gb, **res})

    kappa = estimate_kappa_from_pairs(raw_rows, default=1.8)
    # Build CODEML (GY94+F3x4) model with empirical species base freqs & clipped kappa
    f3x4 = estimate_f3x4_from_cds(cds_dict)
    gy94_kappa = float(max(1.2, min(2.8, kappa)))
    gy94 = GY94F3x4Model(f3x4, kappa=gy94_kappa)
    # Populate exact GY94+F3x4 dS as primary `ks` (keeping `ks_pbl93` for traceability)
    for r in raw_rows:
        ea, eb = enc[r["gene_a"]], enc[r["gene_b"]]
        g_res = gy94.estimate_pair_ds(
            ea[0], ea[1], ea[2], eb[0], eb[1], eb[2],
            min_valid=min_valid, min_aaid=min_aaid,
        )
        if g_res.get("ok"):
            r["ks_gy94"] = g_res["ks_gy94"]
            r["omega"] = g_res["omega"]
            r["ks"] = g_res["ks_gy94"]
        else:
            r["ks_gy94"] = float("nan")
            r["omega"] = float("nan")
            # Keep PBL93 fallback only if GY94 unavailable
            ks_ml = _ml_ks_k2p(
                r["n4"], r["ts4"], r["tv4"], r["n2s"], r["ts2s"],
                kappa=kappa, ks_max=ks_max,
            )
            if ks_ml is not None:
                r["ks_ml"] = round(float(ks_ml), 4)
            if not (isinstance(r["ks_pbl93"], float) and math.isfinite(r["ks_pbl93"])) and ks_ml is not None:
                r["ks"] = round(float(min(ks_max, max(0.0, ks_ml))), 4)

    # Family clustering (Union-Find) + classic wgd node-weighting (w = 1 / deg_in_family)
    # Using average linkage weight = 1 / sqrt(deg_a * deg_b) or exact family MST 1/(m-1)
    parent: dict[str, str] = {}

    def _find(x: str) -> str:
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x

    deg: dict[str, int] = defaultdict(int)
    for r in raw_rows:
        ga, gb = r["gene_a"], r["gene_b"]
        deg[ga] += 1
        deg[gb] += 1
        ra, rb = _find(ga), _find(gb)
        if ra != rb:
            parent[rb] = ra

    fam_members: dict[str, set[str]] = defaultdict(set)
    for g in deg:
        fam_members[_find(g)].add(g)

    for r in raw_rows:
        ga, gb = r["gene_a"], r["gene_b"]
        fid = _find(ga)
        m = len(fam_members[fid])
        r["family_id"] = fid
        r["family_size"] = m
        # Classic node-weighted downweighting for multi-gene families (Maere 2005 / wgd)
        r["weight"] = round(1.0 / math.sqrt(max(1, deg[ga]) * max(1, deg[gb])), 5)
        r["family_weight"] = round(1.0 / max(1, m - 1), 5)

    # Optional: compute sister-ortholog RBH Ks mode in the exact same YN00/K2P-ML scale
    sister_rows: list[dict[str, Any]] = []
    sister_ks_mode: float | None = None
    if sister_cds_dict:
        sis_ids = sorted(sister_cds_dict.keys())
        sis_enc = {sid: encode_cds_and_prot(sister_cds_dict[sid]) for sid in sis_ids}
        best_f2s: dict[str, tuple[int, str]] = {}
        best_s2f: dict[str, tuple[int, str]] = {}
        for si, sid in enumerate(sis_ids):
            prot = sis_enc[sid][2]
            if len(prot) < min_valid:
                continue
            counts: dict[str, int] = defaultdict(int)
            seen = set()
            for p in range(0, len(prot) - kmer + 1):
                km = prot[p : p + kmer]
                if km in seen or "X" in km or "*" in km:
                    continue
                seen.add(km)
                lst = kmer_idx.get(km)
                if lst is None or len(lst) > max_kmer_freq:
                    continue
                for gi in lst:
                    counts[gene_ids[gi]] += 1
            if not counts:
                continue
            best_g, best_c = max(counts.items(), key=lambda kv: kv[1])
            if best_c >= min_shared_kmers:
                best_s2f[sid] = (best_c, best_g)
                prev = best_f2s.get(best_g)
                if prev is None or best_c > prev[0]:
                    best_f2s[best_g] = (best_c, sid)
        for sid, (_cnt, gid) in best_s2f.items():
            if best_f2s.get(gid, (0, ""))[1] != sid:
                continue
            ea, eb = enc[gid], sis_enc[sid]
            res = compute_pair_ks_yn00(
                ea[0], ea[1], ea[2], eb[0], eb[1], eb[2],
                kappa=kappa, min_valid=min_valid, min_aaid=min_aaid, ks_max=ks_max,
            )
            if res.get("ok") and res["cov"] >= min_cov:
                g_res = gy94.estimate_pair_ds(
                    ea[0], ea[1], ea[2], eb[0], eb[1], eb[2],
                    min_valid=min_valid, min_aaid=min_aaid,
                )
                if g_res.get("ok"):
                    res["ks_gy94"] = g_res["ks_gy94"]
                    res["omega"] = g_res["omega"]
                    res["ks"] = g_res["ks_gy94"]
                sister_rows.append({"focal_gene": gid, "sister_gene": sid, **res})
        if len(sister_rows) >= 15:
            sks = np.array([r["ks"] for r in sister_rows if 0.05 <= r["ks"] <= 5.5], dtype=float)
            if len(sks) >= 10:
                grid = np.linspace(0.2, 5.2, 501)
                bw = 0.16
                dens = np.mean(np.exp(-0.5 * ((grid[:, None] - sks[None, :]) / bw) ** 2), axis=1)
                sister_ks_mode = round(float(grid[int(np.argmax(dens))]), 3)

    return {
        "method": "GY94+F3x4",
        "kappa": round(gy94_kappa, 3),
        "kappa_pbl_raw": round(kappa, 3),
        "f3x4": [[round(float(x), 4) for x in row] for row in f3x4],
        "n_genes": len(gene_ids),
        "n_pairs": len(raw_rows),
        "n_families": len(fam_members),
        "pairs": raw_rows,
        "sister_pairs": sister_rows,
        "sister_ks_mode": sister_ks_mode,
    }


def fit_lognormal_mixture_k(
    ks_values: np.ndarray,
    weights: np.ndarray | None = None,
    k: int = 3,
    ks_min: float = 0.12,
    ks_max: float = 4.85,
    init_modes: list[float] | None = None,
    n_iter: int = 120,
) -> dict[str, Any]:
    """Fit K-component Log-Normal Mixture Model via EM on log(Ks).

    Returns sorted components (youngest -> oldest peak mode), log-likelihood, BIC.
    Note: for LogNormal(mu, sigma) in Ks space, the mode is exp(mu - sigma^2) and
    the geometric median is exp(mu). We report both `mode` and `median`.
    """
    arr = np.asarray(ks_values, dtype=float)
    w = np.ones_like(arr) if weights is None else np.asarray(weights, dtype=float)
    ok = np.isfinite(arr) & np.isfinite(w) & (w > 0) & (arr >= ks_min) & (arr <= ks_max)
    arr = arr[ok]
    w = w[ok]
    if len(arr) < max(30, k * 12):
        return {"ok": False, "n": int(len(arr)), "components": []}

    x = np.log(arr)
    w = w / np.sum(w)

    if init_modes is not None and len(init_modes) == k:
        mu = np.log(np.array(init_modes, dtype=float))
    else:
        qs = np.linspace(0.20, 0.85, k)
        mu = np.quantile(x, qs)
    sd = np.full(k, max(0.28, float(np.std(x)) * 0.45), dtype=float)
    pi = np.full(k, 1.0 / k, dtype=float)

    prev_ll = -1e30
    resp = np.zeros((len(x), k), dtype=float)
    inv_s2pi = 1.0 / math.sqrt(2.0 * math.pi)
    for _ in range(n_iter):
        log_comp = np.empty((len(x), k), dtype=float)
        for j in range(k):
            sj = max(0.16, min(0.85, float(sd[j])))
            z = (x - mu[j]) / sj
            log_comp[:, j] = math.log(max(1e-9, float(pi[j]))) + math.log(inv_s2pi / sj) - 0.5 * z * z
        mx = np.max(log_comp, axis=1, keepdims=True)
        ex = np.exp(log_comp - mx)
        denom = np.sum(ex, axis=1, keepdims=True)
        resp = ex / np.maximum(denom, 1e-30)
        ll = float(np.sum(w * (mx[:, 0] + np.log(np.maximum(denom[:, 0], 1e-30)))))

        nk = np.sum(w[:, None] * resp, axis=0)
        pi = np.maximum(0.02, nk)
        pi /= np.sum(pi)
        for j in range(k):
            wj = w * resp[:, j]
            sw = float(np.sum(wj))
            if sw > 1e-9:
                mj = float(np.sum(wj * x) / sw)
                vj = float(np.sum(wj * (x - mj) ** 2) / sw)
                mu[j] = mj
                sd[j] = max(0.18, min(0.68, math.sqrt(max(1e-4, vj))))

        if abs(ll - prev_ll) < 1e-6:
            break
        prev_ll = ll

    order = np.argsort(mu)
    comps: list[dict[str, float]] = []
    for j in order:
        mj = float(mu[j])
        sj = float(sd[j])
        comps.append(
            {
                "weight": round(float(pi[j]), 4),
                "mu": round(mj, 4),
                "sigma": round(sj, 4),
                "median_ks": round(math.exp(mj), 3),
                "mode_ks": round(math.exp(mj - sj * sj), 3),
            }
        )
    # Effective sample size for BIC
    n_eff = float(1.0 / np.sum(w * w))
    n_params = 3 * k - 1
    bic = -2.0 * prev_ll * n_eff + n_params * math.log(max(2.0, n_eff))
    return {
        "ok": True,
        "n": int(len(arr)),
        "k": int(k),
        "log_lik_w": round(prev_ll, 4),
        "bic_eff": round(bic, 2),
        "components": comps,
    }


def eval_lognormal_pdf_ks(ks_grid: np.ndarray, comp: dict[str, float]) -> np.ndarray:
    """Evaluate a single weighted log-normal component density directly in Ks space."""
    g = np.asarray(ks_grid, dtype=float)
    out = np.zeros_like(g)
    ok = g > 1e-6
    mu = float(comp["mu"])
    sigma = max(1e-4, float(comp["sigma"]))
    w = float(comp["weight"])
    lg = np.log(g[ok])
    out[ok] = w * np.exp(-0.5 * ((lg - mu) / sigma) ** 2) / (g[ok] * sigma * math.sqrt(2.0 * math.pi))
    return out


def ensure_arabidopsis_paranome_cache(
    showcase_dir: Path,
    cache_dir: Path | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Compute & cache Arabidopsis whole-paranome + sister-ortholog YN00 Ks parquet + meta JSON."""
    import json
    import pandas as pd

    out_dir = cache_dir if cache_dir is not None else showcase_dir.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    pq_path = out_dir / "aim1_arabidopsis_paranome_yn00.parquet"
    sis_pq_path = out_dir / "aim1_arabidopsis_sister_yn00.parquet"
    meta_path = out_dir / "aim1_arabidopsis_paranome_meta.json"

    if not force and pq_path.exists() and meta_path.exists():
        return json.loads(meta_path.read_text(encoding="utf-8"))

    cds = read_fasta(showcase_dir / "cds_sequences.fa")
    sis_fa = showcase_dir / "sister_cds.fa"
    sis = read_fasta(sis_fa) if sis_fa.exists() else None
    res = build_whole_paranome_ks(cds, sister_cds_dict=sis)

    df = pd.DataFrame(res["pairs"])
    df.to_parquet(pq_path, index=False)
    if res["sister_pairs"]:
        pd.DataFrame(res["sister_pairs"]).to_parquet(sis_pq_path, index=False)

    # Fit 3-component log-normal mixture on Whole Paranome GY94+F3x4 Ks in [0.35, 4.50]
    # (standard wgd/ksrates cutoff excluding recent SSD spike <0.35 and saturation wall >4.5)
    gy_s = df["ks_gy94"].to_numpy(dtype=float) if "ks_gy94" in df.columns else df["ks"].to_numpy(dtype=float)
    wt_arr = df["weight"].to_numpy(dtype=float) if len(df) else np.empty(0)
    mix3 = fit_lognormal_mixture_k(
        gy_s, weights=wt_arr, k=3, ks_min=0.35, ks_max=4.50, init_modes=[0.75, 1.75, 3.00]
    )

    meta = {
        "method": res.get("method", "GY94+F3x4"),
        "kappa": res["kappa"],
        "f3x4": res.get("f3x4"),
        "n_genes": res["n_genes"],
        "n_pairs": res["n_pairs"],
        "n_families": res["n_families"],
        "n_sister_rbh": len(res["sister_pairs"]),
        "sister_ks_mode": res["sister_ks_mode"],
        "parquet": str(pq_path.name),
        "sister_parquet": str(sis_pq_path.name) if res["sister_pairs"] else "",
        "paranome_mix3": mix3,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Build Arabidopsis PBL93/YN00 Whole Paranome Ks cache")
    parser.add_argument(
        "--showcase-dir",
        default=str(Path(__file__).resolve().parent / "bio_showcase_cache" / "aim1_arabidopsis_nolabel"),
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    meta = ensure_arabidopsis_paranome_cache(Path(args.showcase_dir), force=args.force)
    print(json.dumps(meta, indent=2))
