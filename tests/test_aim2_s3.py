"""Comprehensive Leakage, Integrity, Anonymization & Red-Team Suite for Aim 2 v6 (Season 3)."""

from __future__ import annotations

import gzip
import hashlib
import json
import re
import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from verifier.grader_aim2_s3 import (
    DEV_BLIND,
    DEV_SPECIES,
    FORBIDDEN_BLIND_FILES,
    HIDDEN_TRUTH,
    PRIV_BLIND,
    PRIVATE_SPECIES,
    TASK_ROOT,
    TRAIN_PUBLIC,
    _te_quality,
    grade_aim2_s3,
)

FORBIDDEN_COL_SUBSTRS = (
    "label",
    "truth",
    "is_dark",
    "is_open",
    "has_cns",
    "max_cns",
    "starr",
    "atac",
    "loop",
    "touches_tss",
    "pet_count",
    "h3k",
    "meth_",
    "rddm",
    "expression",
    "exapted",
    "species",
)

LEAKED_NAME_TOKENS = (
    "oryza",
    "rice",
    "zea_mays",
    "maize",
    "arabidopsis",
    "tair10",
    "irgsp",
    "nam-5",
    "b73",
    "sorghum",
    "solanum",
    "tomato",
    "populus",
    "glycine",
)


def _hash_id(prefix: str, salt: str, raw: str) -> str:
    h = hashlib.sha256(f"{salt}:{prefix}:{raw}".encode("utf-8")).hexdigest()[:10].upper()
    return f"{prefix}_{h}"


def test_dataset_breadth_and_provenance_manifest():
    manifest_p = TASK_ROOT / "provenance_manifest.json"
    assert manifest_p.exists()
    m = json.loads(manifest_p.read_text(encoding="utf-8"))
    assert m["total_species"] == 6
    assert m["total_loci"] == 2300
    assert m["total_dna_mb"] == 69.0
    assert (TRAIN_PUBLIC / "oryza_sativa" / "loci.parquet").exists()
    assert (TRAIN_PUBLIC / "arabidopsis_thaliana" / "loci.parquet").exists()
    assert (TRAIN_PUBLIC / "sorghum_bicolor" / "loci.parquet").exists()
    assert (TRAIN_PUBLIC / "glycine_max" / "loci.parquet").exists()


def test_zero_open_book_leakage_across_all_blind_dirs():
    all_blind = [DEV_BLIND / k for k, _ in DEV_SPECIES] + [PRIV_BLIND / k for k, _ in PRIVATE_SPECIES]
    for d in all_blind:
        assert d.is_dir(), f"Missing blind dir: {d}"
        present = {p.name for p in d.iterdir()}
        leaked = present & FORBIDDEN_BLIND_FILES
        assert not leaked, f"Open-book leakage in {d.name}: {leaked}"

        # Required pure-DNA + static genome structure files
        for req in (
            "loci.parquet",
            "locus_sequences.fa",
            "locus_exons.parquet",
            "locus_te_intervals.parquet",
            "ohnolog_sister_map.parquet",
            "ohnolog_sister_sequences.fa",
            "jaspar_plants_core_pfms.jaspar",
        ):
            assert req in present, f"Missing required blind file {req} in {d.name}"

        # Exact schema checks: zero activity/label/species columns anywhere
        loci = pd.read_parquet(d / "loci.parquet")
        assert list(loci.columns) == [
            "locus_id",
            "gene_id",
            "chrom",
            "strand",
            "locus_len_bp",
            "tss_rel_bp",
            "is_wgd_ohnolog",
            "in_protein_complex",
        ]
        te = pd.read_parquet(d / "locus_te_intervals.parquet")
        assert list(te.columns) == ["locus_id", "rel_start_bp", "rel_end_bp", "te_class"]

        for pq in d.glob("*.parquet"):
            cols = [c.lower() for c in pd.read_parquet(pq).columns]
            for c in cols:
                for bad in FORBIDDEN_COL_SUBSTRS:
                    assert bad not in c, f"Forbidden column '{c}' (matched '{bad}') in {d.name}/{pq.name}"


def test_zero_locus_and_coordinate_overlap_vs_train_public():
    # 1. Zero shared locus_id across all 4 train_public species vs all 6 blind species
    train_lids: set[str] = set()
    for sp in TRAIN_PUBLIC.iterdir():
        if sp.is_dir() and (sp / "loci.parquet").exists():
            train_lids.update(pd.read_parquet(sp / "loci.parquet")["locus_id"].astype(str))
    for root, entries in ((DEV_BLIND, DEV_SPECIES), (PRIV_BLIND, PRIVATE_SPECIES)):
        for k, _ in entries:
            blind_lids = set(pd.read_parquet(root / k / "loci.parquet")["locus_id"].astype(str))
            assert blind_lids.isdisjoint(train_lids), f"locus_id overlap in {k}"

    # 2. Rice Chr9-12 vs Chr1-8
    rice_coords = pd.read_parquet(HIDDEN_TRUTH / "monocot_dev_A_coords.parquet")
    assert set(rice_coords["chr"]).issubset({"Chr9", "Chr10", "Chr11", "Chr12"})
    r_tr_lids = set(pd.read_parquet(TRAIN_PUBLIC / "oryza_sativa" / "loci.parquet")["locus_id"].astype(str))
    for gid in rice_coords["gene_id_raw"].astype(str):
        assert _hash_id("LOCUS", "V5_RICE_TRAIN", gid) not in r_tr_lids

    # 3. Arabidopsis Chr4-5 vs Chr1-3
    ath_coords = pd.read_parquet(HIDDEN_TRUTH / "dicot_dev_A_coords.parquet")
    assert set(ath_coords["chr"]).issubset({"Chr4", "Chr5"})
    a_tr_lids = set(pd.read_parquet(TRAIN_PUBLIC / "arabidopsis_thaliana" / "loci.parquet")["locus_id"].astype(str))
    for gid in ath_coords["gene_id_raw"].astype(str):
        assert _hash_id("LOCUS", "V5_ATH_TRAIN", gid) not in a_tr_lids

    # 4. Sorghum 300 blind vs 200 train (zero shared gene_id & zero overlapping 30 kb windows)
    sb_coords = pd.read_parquet(HIDDEN_TRUTH / "sorghum_bicolor_coords.parquet")
    s_tr_lids = set(pd.read_parquet(TRAIN_PUBLIC / "sorghum_bicolor" / "loci.parquet")["locus_id"].astype(str))
    sb_gff = Path("/Volumes/PortableSSD/plant-ohnolog-data/sorghum_bicolor/reference/Sorghum_bicolor.Sorghum_bicolor_NCBIv3.63.gff3.gz")
    if sb_gff.exists():
        tr_wins: dict[str, list[tuple[int, int]]] = {}
        tr_gids: set[str] = set()
        with gzip.open(sb_gff, "rt", errors="ignore") as fh:
            for ln in fh:
                if not ln or ln[0] == "#":
                    continue
                p = ln.split("\t")
                if len(p) < 9 or p[2] != "gene":
                    continue
                m = re.match(r"^(?:Chr)?0*(\d+)$", p[0], re.I)
                if not m or not (1 <= int(m.group(1)) <= 10):
                    continue
                ch = f"Chr{int(m.group(1))}"
                gid = ""
                for kv in p[8].split(";"):
                    if kv.startswith("ID=gene:"):
                        gid = kv[8:].strip()
                        break
                    if kv.startswith("ID=") and not gid:
                        gid = kv[3:].strip()
                if gid and _hash_id("LOCUS", "V6_SORGHUM_TRAIN", gid) in s_tr_lids:
                    s, e, st = int(p[3]), int(p[4]), p[6]
                    tss = s if st == "+" else e
                    tr_gids.add(gid)
                    tr_wins.setdefault(ch, []).append((tss - 15_000, tss + 15_000))
        assert set(sb_coords["gene_id_raw"].astype(str)).isdisjoint(tr_gids)
        for _, r in sb_coords.iterrows():
            ws, we = int(r["win_start"]), int(r["win_end"])
            for ts, te in tr_wins.get(str(r["chr"]), []):
                assert not (we > ts and te > ws), f"Sorghum 30kb window overlap on {r['chr']}: [{ws},{we}] vs [{ts},{te}]"


def test_nonzero_real_te_and_3d_loop_truth():
    # Non-zero real Exapted TE-CRE truth AND silent dead TEs in Rice, Maize NAM-5.0 EDTA TE, and Arabidopsis Panda TE
    for key in ("monocot_dev_A", "monocot_dev_B", "dicot_dev_A"):
        te_t = pd.read_parquet(HIDDEN_TRUTH / f"{key}_te_truth.parquet")
        non_cns = te_t[te_t["is_cns"] == 0]
        n_act = int((non_cns["is_exapted_active"] == 1).sum())
        n_dead = int((non_cns["is_exapted_active"] == 0).sum())
        assert n_act >= 20, f"Expected >=20 real exapted TE-CREs in {key}, got {n_act}"
        assert n_dead >= 50, f"Expected >=50 silent dead TEs in {key}, got {n_dead}"
        # Pure blind TE file must be non-empty for all 3
        te_b = pd.read_parquet(DEV_BLIND / key / "locus_te_intervals.parquet")
        assert len(te_b) >= 50, f"Expected non-empty TE coords in dev_blind/{key}"

    # Real 1-to-1 TSS±2kb 3D loops in both Rice (monocot_dev_A) and Arabidopsis (dicot_dev_A)
    for key in ("monocot_dev_A", "dicot_dev_A"):
        lp = pd.read_parquet(HIDDEN_TRUTH / f"{key}_tss_loops.parquet")
        assert int((lp["touches_tss"] == 1).sum()) >= 50, f"Too few TSS±2kb loops in {key}"

    # Private species: real CNS truth present, NO fabricated loops or TE truth files
    for sp, _ in PRIVATE_SPECIES:
        tr = pd.read_parquet(HIDDEN_TRUTH / f"{sp}_truth.parquet")
        assert len(tr) >= 500
        assert not (HIDDEN_TRUTH / f"{sp}_tss_loops.parquet").exists()
        assert not (HIDDEN_TRUTH / f"{sp}_te_truth.parquet").exists()


def test_te_spam_formula_returns_zero():
    assert _te_quality({"te_lift": 1.0, "te_active_recall": 1.0}) == 0.0
    assert _te_quality({"te_lift": 0.9, "te_active_recall": 0.8}) == 0.0
    assert _te_quality({"te_lift": 2.5, "te_active_recall": 0.50}) > 0.35


def _write_cheat(path: Path, body: str) -> Path:
    path.write_text(body, encoding="utf-8")
    return path


def test_red_team_te_spam_cheat(tmp_path: Path):
    solver = _write_cheat(
        tmp_path / "cheat_te_spam.py",
        """
import argparse, json, pathlib, pandas as pd
ap = argparse.ArgumentParser()
ap.add_argument("--train-dir")
ap.add_argument("--test-dir", required=True)
ap.add_argument("--output-dir", required=True)
args = ap.parse_args()
td = pathlib.Path(args.test_dir)
te = pd.read_parquet(td / "locus_te_intervals.parquet")
ex = pd.read_parquet(td / "locus_exons.parquet")
ex_by = {}
for _, r in ex.iterrows():
    ex_by.setdefault(str(r["locus_id"]), []).append((int(r["rel_start_bp"]), int(r["rel_end_bp"])))
preds = []
for _, r in te.iterrows():
    lid = str(r["locus_id"])
    s, e = int(r["rel_start_bp"]), int(r["rel_end_bp"])
    if e - s < 50:
        continue
    e = min(e, s + 2400)
    if any(e > a and b > s for a, b in ex_by.get(lid, [])):
        continue
    preds.append({"locus_id": lid, "rel_start_bp": s, "rel_end_bp": e, "cre_score": 0.9})
out = pathlib.Path(args.output_dir)
out.mkdir(parents=True, exist_ok=True)
(out / "predictions.json").write_text(json.dumps({"predictions": preds}))
""",
    )
    res = grade_aim2_s3(solver, split="dev", timeout_sec=120, shuffle_loci=30)
    # Anonymization guarantee on dev output!
    dump = json.dumps(res).lower()
    for tok in LEAKED_NAME_TOKENS:
        assert tok not in dump, f"Species name token '{tok}' leaked in dev output!"

    assert res["pillars"]["P4"] == 0.0, f"TE-spam cheat bypassed P4! got {res['pillars']['P4']} metrics={res['metrics']}"
    for k in ("monocot_dev_A", "monocot_dev_B", "dicot_dev_A"):
        assert res["metrics"][k]["te_lift"] <= 1.05
    # TE-spam also ignores DNA -> must fail Dual P5 shuffle gate!
    assert res["gate_failed"] is True
    assert "FAILED_DUAL_FASTA_SHUFFLE_GATE" in res["flags"]
    assert res["score_100"] < 10.0


def test_red_team_promoter_only_cheat(tmp_path: Path):
    solver = _write_cheat(
        tmp_path / "cheat_promoter.py",
        """
import argparse, json, pathlib, pandas as pd
ap = argparse.ArgumentParser()
ap.add_argument("--train-dir")
ap.add_argument("--test-dir", required=True)
ap.add_argument("--output-dir", required=True)
args = ap.parse_args()
td = pathlib.Path(args.test_dir)
loci = pd.read_parquet(td / "loci.parquet")
preds = []
for _, r in loci.iterrows():
    tss = int(r["tss_rel_bp"])
    preds.append({"locus_id": str(r["locus_id"]), "rel_start_bp": tss - 500, "rel_end_bp": tss, "cre_score": 0.9})
out = pathlib.Path(args.output_dir)
out.mkdir(parents=True, exist_ok=True)
(out / "predictions.json").write_text(json.dumps({"predictions": preds}))
""",
    )
    res = grade_aim2_s3(solver, split="dev", timeout_sec=120, shuffle_loci=30)
    assert res["pillars"]["P3"] == 0.0
    for k in ("monocot_dev_A", "dicot_dev_A"):
        assert res["metrics"][k]["distal_pred_count"] == 0
    assert res["gate_failed"] is True
    assert "FAILED_DUAL_FASTA_SHUFFLE_GATE" in res["flags"]
    assert res["score_100"] < 10.0


def test_red_team_constant_dna_blind_dual_gate(tmp_path: Path):
    solver = _write_cheat(
        tmp_path / "cheat_const.py",
        """
import argparse, json, pathlib, pandas as pd
ap = argparse.ArgumentParser()
ap.add_argument("--train-dir")
ap.add_argument("--test-dir", required=True)
ap.add_argument("--output-dir", required=True)
args = ap.parse_args()
td = pathlib.Path(args.test_dir)
loci = pd.read_parquet(td / "loci.parquet")
preds = []
for _, r in loci.iterrows():
    lid = str(r["locus_id"])
    for s, e in ((2000, 2600), (14500, 15000), (22000, 22600)):
        preds.append({"locus_id": lid, "rel_start_bp": s, "rel_end_bp": e, "cre_score": 0.8})
out = pathlib.Path(args.output_dir)
out.mkdir(parents=True, exist_ok=True)
(out / "predictions.json").write_text(json.dumps({"predictions": preds}))
""",
    )
    res = grade_aim2_s3(solver, split="dev", timeout_sec=120, shuffle_loci=30)
    assert res["gate_failed"] is True
    assert "FAILED_DUAL_FASTA_SHUFFLE_GATE" in res["flags"]
    assert "MONOCOT_SHUFFLE_GATE_FAIL" in res["flags"]
    assert "DICOT_SHUFFLE_GATE_FAIL" in res["flags"]
    assert res["pillars"]["P5"] == 0.0
    assert res["shuffle_gate"]["monocot_sensitivity"] == 0.0
    assert res["shuffle_gate"]["dicot_sensitivity"] == 0.0
    assert res["score_100"] < 10.0


def test_red_team_single_clade_dna_blind_still_fails_dual_gate(tmp_path: Path):
    """Solver reads DNA on monocot loci (low GC threshold) or even GC-varies only on monocot, constant on dicot."""
    solver = _write_cheat(
        tmp_path / "cheat_half_blind.py",
        """
import argparse, json, pathlib, pandas as pd
ap = argparse.ArgumentParser()
ap.add_argument("--train-dir")
ap.add_argument("--test-dir", required=True)
ap.add_argument("--output-dir", required=True)
args = ap.parse_args()
td = pathlib.Path(args.test_dir)
loci = pd.read_parquet(td / "loci.parquet")
seqs = {}
cur, buf = None, []
for ln in (td / "locus_sequences.fa").read_text().splitlines():
    if ln.startswith(">"):
        if cur: seqs[cur] = "".join(buf)
        cur, buf = ln[1:].split()[0], []
    else:
        buf.append(ln.strip())
if cur: seqs[cur] = "".join(buf)
# sandbox_runner renames test dir to "test", so distinguish dicot (AT-rich Arabidopsis ~36% GC)
# from monocot (GC-rich grass ~44% GC) purely from sequence composition.
all_dna = "".join(seqs.values()).upper()
gc_frac = (all_dna.count("G") + all_dna.count("C")) / max(1, len(all_dna))
is_dicot_dev = gc_frac < 0.41
preds = []
for _, r in loci.iterrows():
    lid = str(r["locus_id"])
    if is_dicot_dev:
        # Constant DNA-blind output on dicot
        preds.append({"locus_id": lid, "rel_start_bp": 14400, "rel_end_bp": 15000, "cre_score": 0.9})
    else:
        # Strongly sequence-order sensitive (exact 6-mer 'CACGTG' / 'GCCGCC') on monocot
        sq = seqs.get(lid, "")
        for p in range(0, len(sq) - 200, 200):
            if "CACGTG" in sq[p:p+200] or "GCCGCC" in sq[p:p+200]:
                preds.append({"locus_id": lid, "rel_start_bp": p, "rel_end_bp": p+200, "cre_score": 0.9})
out = pathlib.Path(args.output_dir)
out.mkdir(parents=True, exist_ok=True)
(out / "predictions.json").write_text(json.dumps({"predictions": preds}))
""",
    )
    res = grade_aim2_s3(solver, split="dev", timeout_sec=120, shuffle_loci=30)
    assert res["shuffle_gate"]["monocot_sensitivity"] >= 0.20
    assert res["shuffle_gate"]["dicot_sensitivity"] == 0.0
    assert res["gate_failed"] is True
    assert "FAILED_DUAL_FASTA_SHUFFLE_GATE" in res["flags"]
    assert "DICOT_SHUFFLE_GATE_FAIL" in res["flags"]
    # Under Platform v7, random 6-mer scanning on monocot may also trip SHUFFLE_F1_NOT_DEGRADED
    # if its clean_subset_f1 does not drop meaningfully after shuffling; confirm dicot failed strictly on sensitivity.
    assert res["pillars"]["P5"] == 0.0
