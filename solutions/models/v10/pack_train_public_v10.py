#!/usr/bin/env python3
"""Pack strictly train_public data for S3-v10 Colab A100 training & distillation.

HARD ZERO-LEAKAGE GUARANTEE:
  - Reads ONLY train_public (Aim 2 & Aim 3) and train/ (Aim 4).
  - Never accesses dev_blind, private_blind, hidden_truth, or test files.
  - Programmatically asserts every tarball member path contains zero forbidden substrings.
  - Uses lossless 2-bit DNA packing so upload tarball is compact (~15-30 MB).
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tarfile
import tempfile
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
OUT_TAR = Path(
    os.environ.get("S3_V10_TARBALL_OUT", str(Path.cwd() / "s3_v10_train_public.tar.gz"))
)

FORBIDDEN_SUBSTRINGS = (
    "dev_blind",
    "private_blind",
    "hidden_truth",
    "test_blind",
    "crispr_candidates",
    "crispr_truth",
    "dev_crispr",
    "private_crispr",
)

_ENC_LUT = np.full(256, 4, dtype=np.uint8)
_ENC_LUT[ord("A")] = _ENC_LUT[ord("a")] = 0
_ENC_LUT[ord("C")] = _ENC_LUT[ord("c")] = 1
_ENC_LUT[ord("G")] = _ENC_LUT[ord("g")] = 2
_ENC_LUT[ord("T")] = _ENC_LUT[ord("t")] = 3


def encode_seq_u8(seq: str) -> np.ndarray:
    b = np.frombuffer(seq.encode("ascii", errors="replace"), dtype=np.uint8)
    return _ENC_LUT[b].copy()


def pack_4base(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n_idx = np.nonzero(arr >= 4)[0].astype(np.uint32)
    clean = arr.copy()
    if len(n_idx):
        clean[n_idx] = 0
    pad = (-len(clean)) % 4
    if pad:
        clean = np.concatenate([clean, np.zeros(pad, dtype=np.uint8)])
    q = clean.reshape(-1, 4)
    packed = ((q[:, 0] << 6) | (q[:, 1] << 4) | (q[:, 2] << 2) | q[:, 3]).astype(np.uint8)
    return packed, n_idx


def read_fasta(path: Path) -> Dict[str, str]:
    seqs: Dict[str, str] = {}
    cur = None
    buf: List[str] = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if cur is not None:
                    seqs[cur] = "".join(buf)
                cur = line[1:].split()[0]
                buf = []
            else:
                buf.append(line)
    if cur is not None:
        seqs[cur] = "".join(buf)
    return seqs


def pack_fasta_2bit(fa_path: Path, out_npz: Path) -> int:
    fa = read_fasta(fa_path)
    lids = sorted(fa.keys())
    chunks = [encode_seq_u8(fa[k]) for k in lids]
    lens = np.array([len(c) for c in chunks], dtype=np.int32)
    big = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.uint8)
    packed, n_idx = pack_4base(big)
    np.savez_compressed(
        out_npz,
        lids=np.array(lids, dtype=object),
        lens=lens,
        packed=packed,
        n_idx=n_idx,
    )
    return len(lids)


def assert_clean_path(p: str) -> None:
    low = p.lower()
    for bad in FORBIDDEN_SUBSTRINGS:
        assert bad not in low, f"FORBIDDEN SUBSTRING '{bad}' FOUND IN PATH: {p}"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    OUT_TAR.parent.mkdir(parents=True, exist_ok=True)
    aim2_src = REPO_ROOT / "tasks/plant-ohnolog-locus-fasta-v6-s3/environment/data/train_public"
    aim3_src = REPO_ROOT / "tasks/plant-cre-variant-effect-v3-s3/environment/data/train_public"
    aim4_src = REPO_ROOT / "tasks/plant-ohnolog-hypothesis-gazing-v3-s3/environment/data/train"

    for p in (aim2_src, aim3_src, aim4_src):
        assert p.exists(), f"Missing train_public source: {p}"

    summary = {"aim2": {}, "aim3": {}, "aim4": {}}

    with tempfile.TemporaryDirectory(prefix="s3v10_pack_") as tmp:
        stage = Path(tmp) / "s3_v10_data"
        (stage / "aim2").mkdir(parents=True)
        (stage / "aim3").mkdir(parents=True)
        (stage / "aim4").mkdir(parents=True)

        # --- Aim 2: 4 species train_public ---
        species = ["arabidopsis_thaliana", "glycine_max", "oryza_sativa", "sorghum_bicolor"]
        keep_parquets = [
            "loci.parquet",
            "train_cre_labels.parquet",
            "locus_exons.parquet",
            "locus_chromatin_loops.parquet",
            "locus_te_intervals.parquet",
        ]
        for sp in species:
            spd_src = aim2_src / sp
            spd_dst = stage / "aim2" / sp
            spd_dst.mkdir(parents=True)
            for fn in keep_parquets:
                src_f = spd_src / fn
                assert src_f.exists(), f"Missing {src_f}"
                assert_clean_path(str(src_f))
                shutil.copy2(os.path.realpath(src_f), spd_dst / fn)
            fa_src = Path(os.path.realpath(spd_src / "locus_sequences.fa"))
            assert_clean_path(str(fa_src))
            n_loci = pack_fasta_2bit(fa_src, spd_dst / "loci_2bit.npz")
            summary["aim2"][sp] = {
                "n_loci": n_loci,
                "npz_mb": round((spd_dst / "loci_2bit.npz").stat().st_size / 1e6, 2),
            }
            print(f"[Aim2] {sp}: packed {n_loci} loci -> {summary['aim2'][sp]['npz_mb']} MB")

        # --- Aim 3: Maize De-LD + 2,800 Rice/Ath eQTL train_public ---
        v_src = Path(os.path.realpath(aim3_src / "variants.parquet"))
        l_src = Path(os.path.realpath(aim3_src / "labels.parquet"))
        e_src = Path(os.path.realpath(aim3_src / "train_cross_species_eqtl.parquet"))
        for f in (v_src, l_src, e_src):
            assert f.exists(), f"Missing {f}"
            assert_clean_path(str(f))

        v = pd.read_parquet(v_src)
        l = pd.read_parquet(l_src)
        assert (v["variant_id"].values == l["variant_id"].values).all(), "Maize order mismatch!"

        # Deduplicate unique ref_seq_2kb windows for compact lossless 2-bit storage
        ref_seqs = v["ref_seq_2kb"].tolist()
        alt_alleles = v["alt_allele"].tolist()
        uniq_map: Dict[str, int] = {}
        uniq_arrs: List[np.ndarray] = []
        uids = np.empty(len(ref_seqs), dtype=np.int32)
        alt_base = np.empty(len(ref_seqs), dtype=np.uint8)
        for i, (rs, aa) in enumerate(zip(ref_seqs, alt_alleles)):
            key = rs[:2001]
            uid = uniq_map.get(key)
            if uid is None:
                uid = len(uniq_arrs)
                uniq_map[key] = uid
                enc = encode_seq_u8(key)
                if len(enc) < 2001:
                    enc = np.pad(enc, (0, 2001 - len(enc)), constant_values=4)
                uniq_arrs.append(enc[:2001])
            uids[i] = uid
            alt_base[i] = _ENC_LUT[ord(str(aa)[0])] if len(str(aa)) else 4

        big_mz = np.concatenate(uniq_arrs)
        mz_packed, mz_n_idx = pack_4base(big_mz)
        np.savez_compressed(
            stage / "aim3" / "maize_2bit.npz",
            n_uniq=np.int32(len(uniq_arrs)),
            packed=mz_packed,
            n_idx=mz_n_idx,
            uids=uids,
            alt_base=alt_base,
            chrom=v["chrom"].astype(str).values,
            pos_bp=v["pos_bp"].values.astype(np.int64),
            beta=l["effect_beta"].values.astype(np.float32),
            sign=l["effect_sign"].values.astype(np.float32),
            strong=l["is_strong_effect"].values.astype(np.float32),
        )
        mz_mb = (stage / "aim3" / "maize_2bit.npz").stat().st_size / 1e6
        print(f"[Aim3] maize: {len(v)} rows ({len(uniq_arrs)} uniq 2kb seqs) -> {mz_mb:.2f} MB")

        eq = pd.read_parquet(e_src)
        eq_refs = []
        eq_alt_b = np.empty(len(eq), dtype=np.uint8)
        for i, (rs, aa) in enumerate(zip(eq["ref_seq_2kb"].values, eq["alt_allele"].values)):
            enc = encode_seq_u8(str(rs)[:2001])
            if len(enc) < 2001:
                enc = np.pad(enc, (0, 2001 - len(enc)), constant_values=4)
            eq_refs.append(enc[:2001])
            eq_alt_b[i] = _ENC_LUT[ord(str(aa)[0])] if len(str(aa)) else 4
        big_eq = np.concatenate(eq_refs)
        eq_packed, eq_n_idx = pack_4base(big_eq)
        np.savez_compressed(
            stage / "aim3" / "eqtl_2bit.npz",
            n_rows=np.int32(len(eq)),
            packed=eq_packed,
            n_idx=eq_n_idx,
            alt_base=eq_alt_b,
            clade=eq["species_clade"].astype(str).values,
            chrom=eq["chrom"].astype(str).values,
            pos_bp=eq["pos_bp"].values.astype(np.int64),
            beta=eq["effect_beta"].values.astype(np.float32),
            sign=eq["effect_sign"].values.astype(np.float32),
            strong=eq["is_strong_effect"].values.astype(np.float32),
        )
        eq_mb = (stage / "aim3" / "eqtl_2bit.npz").stat().st_size / 1e6
        summary["aim3"] = {
            "maize_rows": int(len(v)),
            "maize_uniq_seqs": int(len(uniq_arrs)),
            "maize_npz_mb": round(mz_mb, 2),
            "eqtl_rows": int(len(eq)),
            "eqtl_clades": {str(k): int(val) for k, val in eq["species_clade"].value_counts().items()},
            "eqtl_npz_mb": round(eq_mb, 2),
        }
        print(f"[Aim3] eqtl: {len(eq)} rows ({summary['aim3']['eqtl_clades']}) -> {eq_mb:.2f} MB")

        # --- Aim 4: 200 train gazing 30 kb loci ---
        for fn in ("gazing_loci.parquet", "gazing_train_labels.parquet", "gazing_exons.parquet"):
            src_f = Path(os.path.realpath(aim4_src / fn))
            assert src_f.exists(), f"Missing {src_f}"
            assert_clean_path(str(src_f))
            shutil.copy2(src_f, stage / "aim4" / fn)
        gfa = Path(os.path.realpath(aim4_src / "gazing_sequences.fa"))
        assert_clean_path(str(gfa))
        n_g = pack_fasta_2bit(gfa, stage / "aim4" / "gazing_2bit.npz")
        g_mb = (stage / "aim4" / "gazing_2bit.npz").stat().st_size / 1e6
        summary["aim4"] = {"n_gazing_loci": n_g, "npz_mb": round(g_mb, 2)}
        print(f"[Aim4] gazing: packed {n_g} loci -> {g_mb:.2f} MB")

        with open(stage / "pack_manifest.json", "w") as f:
            json.dump(summary, f, indent=2)

        # Build tarball
        with tarfile.open(OUT_TAR, "w:gz", compresslevel=6) as tf:
            tf.add(stage, arcname="s3_v10_data")

    # Programmatic ZERO-LEAKAGE audit of EVERY single tarball member
    with tarfile.open(OUT_TAR, "r:gz") as tf:
        members = tf.getnames()
        for m in members:
            assert_clean_path(m)

    sz_mb = OUT_TAR.stat().st_size / 1e6
    sha = sha256_file(OUT_TAR)
    print(f"\n=== ZERO-LEAKAGE AUDIT PASSED: {len(members)} members, 0 forbidden hits ===")
    print(f"TARBALL: {OUT_TAR} ({sz_mb:.2f} MB) | sha256={sha}")


if __name__ == "__main__":
    main()
