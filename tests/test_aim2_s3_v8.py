"""Verification suite for Aim 2 v6 S3-v8: WGD Sister Ohnologs & Transparency."""

from __future__ import annotations

import filecmp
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
    PRIV_BLIND,
    PRIVATE_SPECIES,
    SPECIES_ASSAY_MATRIX,
    TASK_ROOT,
    TRAIN_PUBLIC,
    _make_shuffled_subset,
    _specificity_gain,
    grade_aim2_s3,
)

ALL_TRAIN = [
    "arabidopsis_thaliana",
    "oryza_sativa",
    "glycine_max",
    "sorghum_bicolor",
]

ALL_BLIND = [
    ("dev_blind", DEV_BLIND / k, k) for k, _ in DEV_SPECIES
] + [
    ("private_blind", PRIV_BLIND / k, k) for k, _ in PRIVATE_SPECIES
]

NEW_BLIND = [
    (DEV_BLIND / "monocot_dev_B", "monocot_dev_B"),
    (PRIV_BLIND / "sorghum_bicolor", "sorghum_bicolor"),
    (PRIV_BLIND / "solanum_lycopersicum", "solanum_lycopersicum"),
    (PRIV_BLIND / "populus_trichocarpa", "populus_trichocarpa"),
]

EXPECTED_COLS = ["locus_id", "gene_id", "sister_gene_id", "sister_locus_id", "sister_strand"]

LEAK_TOKENS = (
    "zm00001",
    "sobic",
    "sorbi",
    "solyc",
    "potri",
    "loc_os",
    "gene-loc",
    "at1g",
    "at2g",
    "at3g",
    "at4g",
    "at5g",
    "zea_mays",
    "maize",
    "sorghum",
    "solanum",
    "tomato",
    "populus",
    "oryza",
    "rice",
    "arabidopsis",
)

RAW_ID_PATTERNS = (
    re.compile(r"\bAT[1-5CM]G\d{5}\b", re.I),
    re.compile(r"\bOs\d{2}g\d+\b", re.I),
)


def _read_fasta(path: Path) -> dict[str, str]:
    seqs: dict[str, str] = {}
    cur: str | None = None
    buf: list[str] = []
    with path.open("r", encoding="utf-8") as fh:
        for ln in fh:
            s = ln.strip()
            if not s:
                continue
            if s.startswith(">"):
                if cur is not None:
                    seqs[cur] = "".join(buf)
                cur = s[1:].split()[0]
                buf = []
            else:
                buf.append(s)
    if cur is not None:
        seqs[cur] = "".join(buf)
    return seqs


def test_all_six_blind_species_have_nonempty_sister_packs():
    for split, sp_dir, key in ALL_BLIND:
        smap_p = sp_dir / "ohnolog_sister_map.parquet"
        sfa_p = sp_dir / "ohnolog_sister_sequences.fa"
        assert smap_p.exists(), f"Missing {split}/{key}/ohnolog_sister_map.parquet"
        assert sfa_p.exists(), f"Missing {split}/{key}/ohnolog_sister_sequences.fa"
        smap = pd.read_parquet(smap_p)
        assert list(smap.columns) == EXPECTED_COLS, f"{key}: bad cols {list(smap.columns)}"
        assert len(smap) > 0, f"{key}: empty ohnolog_sister_map.parquet"
        sfa = _read_fasta(sfa_p)
        assert len(sfa) > 0, f"{key}: empty ohnolog_sister_sequences.fa"


def test_sister_fasta_integrity_and_dna_alphabet():
    for _split, sp_dir, key in ALL_BLIND:
        smap = pd.read_parquet(sp_dir / "ohnolog_sister_map.parquet")
        sfa = _read_fasta(sp_dir / "ohnolog_sister_sequences.fa")

        missing = set(smap["sister_locus_id"].astype(str)) - set(sfa.keys())
        assert not missing, f"{key}: {len(missing)} sister_locus_ids missing from FASTA"

        bad_lens = {sid: len(seq) for sid, seq in sfa.items() if len(seq) != 30_000}
        assert not bad_lens, f"{key}: non-30000bp sister FASTA records: {list(bad_lens.items())[:5]}"

        if key in {k for _, k in NEW_BLIND}:
            allowed = set("ACGTN")
            for sid, seq in sfa.items():
                extra = set(seq) - allowed
                assert not extra, f"{key}/{sid}: unexpected base chars {sorted(extra)}"


def test_sister_map_aligns_with_loci_parquet():
    for _split, sp_dir, key in ALL_BLIND:
        loci = pd.read_parquet(sp_dir / "loci.parquet")
        smap = pd.read_parquet(sp_dir / "ohnolog_sister_map.parquet")

        gene_by_locus = dict(zip(loci["locus_id"].astype(str), loci["gene_id"].astype(str)))
        assert set(smap["locus_id"].astype(str)).issubset(set(gene_by_locus.keys())), (
            f"{key}: unknown locus_id in ohnolog_sister_map.parquet"
        )
        mismatches = sum(
            1
            for lid, gid in zip(smap["locus_id"].astype(str), smap["gene_id"].astype(str))
            if gene_by_locus[lid] != gid
        )
        assert mismatches == 0, f"{key}: {mismatches} gene_id mismatches vs loci.parquet"
        assert set(smap["sister_strand"].astype(str)).issubset({"+", "-"}), (
            f"{key}: invalid sister_strand values"
        )
        assert smap.duplicated(subset=["locus_id", "sister_locus_id"]).sum() == 0, (
            f"{key}: duplicate (locus_id, sister_locus_id) rows"
        )


def test_zero_raw_species_or_gene_id_leakage_in_sister_files():
    for _split, sp_dir, key in ALL_BLIND:
        smap = pd.read_parquet(sp_dir / "ohnolog_sister_map.parquet")
        for col in EXPECTED_COLS:
            vals = smap[col].astype(str)
            vals_l = vals.str.lower()
            for tok in LEAK_TOKENS:
                assert not vals_l.str.contains(tok, regex=False).any(), (
                    f"{key}: leaked token '{tok}' in {col}"
                )
            for pat in RAW_ID_PATTERNS:
                assert not vals.apply(lambda v: bool(pat.search(v))).any(), (
                    f"{key}: leaked pattern '{pat.pattern}' in {col}"
                )

        with (sp_dir / "ohnolog_sister_sequences.fa").open("r", encoding="utf-8") as fh:
            for ln in fh:
                if ln.startswith(">"):
                    hdr = ln[1:].strip()
                    assert re.fullmatch(r"SISTER_[0-9A-F]{10}", hdr), (
                        f"{key}: non-anonymized sister header '{hdr}'"
                    )
                    hdr_l = hdr.lower()
                    for tok in LEAK_TOKENS:
                        assert tok not in hdr_l, f"{key}: leaked token '{tok}' in header '{hdr}'"


@pytest.mark.parametrize("sp_dir,key", NEW_BLIND)
def test_make_shuffled_subset_shuffles_locus_and_sister_fastas(tmp_path: Path, sp_dir: Path, key: str):
    dst = tmp_path / f"shuf_{key}"
    keep_loci = _make_shuffled_subset(sp_dir, dst, max_loci=30, seed=202612)
    assert len(keep_loci) == 30

    orig_loc = _read_fasta(sp_dir / "locus_sequences.fa")
    shuf_loc = _read_fasta(dst / "locus_sequences.fa")
    assert set(shuf_loc.keys()) == keep_loci
    n_loc_changed = sum(1 for lid in keep_loci if shuf_loc[lid] != orig_loc[lid])
    assert n_loc_changed == len(keep_loci), f"{key}: expected all locus seqs shuffled"
    for lid in keep_loci:
        assert len(shuf_loc[lid]) == 30_000
        # 50-bp chunk shuffle preserves exact base composition
        assert sorted(shuf_loc[lid]) == sorted(orig_loc[lid])

    orig_sis = _read_fasta(sp_dir / "ohnolog_sister_sequences.fa")
    shuf_sis = _read_fasta(dst / "ohnolog_sister_sequences.fa")
    assert set(shuf_sis.keys()) == set(orig_sis.keys())
    assert len(shuf_sis) > 0
    # Verify non-trivial sequences changed and exact base composition preserved
    n_sis_changed = sum(1 for sid, sseq in shuf_sis.items() if sseq != orig_sis[sid])
    assert n_sis_changed == len(shuf_sis), f"{key}: expected all sister seqs shuffled"
    for sid, sseq in shuf_sis.items():
        assert len(sseq) == 30_000
        assert sorted(sseq) == sorted(orig_sis[sid])

    shuf_smap = pd.read_parquet(dst / "ohnolog_sister_map.parquet")
    assert set(shuf_smap["locus_id"].astype(str)).issubset(keep_loci)


def test_provenance_manifest_and_instruction_transparency():
    manifest = json.loads((TASK_ROOT / "provenance_manifest.json").read_text(encoding="utf-8"))
    assert "sister_ohnolog_coverage" in manifest
    assert "assay_coverage_matrix" in manifest
    assert "scope_alignment" in manifest

    per_sp = manifest["sister_ohnolog_coverage"]["per_species"]
    for _split, _dir, key in ALL_BLIND:
        assert key in per_sp
        assert per_sp[key]["after_pairs"] > 0

    assert manifest["assay_coverage_matrix"]["rows"]
    sol_row = next(r for r in manifest["assay_coverage_matrix"]["rows"] if r["key"] == "solanum_lycopersicum")
    assert sol_row["assay_tier"] == "cns_only"
    assert sol_row["single_atac"] is False and sol_row["3d_loops"] is False and sol_row["te_annotation"] is False

    instr = (TASK_ROOT / "instruction.md").read_text(encoding="utf-8")
    assert "Aim 2A" in instr
    assert "Aim 1 P4" in instr
    assert "LOCKED" in instr and "PARTIAL" in instr and "RELAXED" in instr
    assert "CNS-only" in instr or "CNS only" in instr
    assert "pan_angiosperm_pfms.jaspar" in instr
    assert "pan_angiosperm_archetypes.jaspar" in instr
    assert "pan_angiosperm_motifs_metadata.tsv" in instr
    assert "SPECIES_ASSAY_MATRIX" in instr
    assert "monocot_spec_gain" in instr and "dicot_spec_gain" in instr
    assert filecmp.cmp(
        PROJECT_ROOT / "02_aim2_cre_discovery" / "instruction.md",
        TASK_ROOT / "instruction.md",
        shallow=False,
    )


def test_all_four_train_public_species_have_valid_30kb_sisters():
    for sp in ALL_TRAIN:
        sp_dir = TRAIN_PUBLIC / sp
        loci = pd.read_parquet(sp_dir / "loci.parquet")
        smap_p = sp_dir / "ohnolog_sister_map.parquet"
        sfa_p = sp_dir / "ohnolog_sister_sequences.fa"
        assert smap_p.exists(), f"Missing train_public/{sp}/ohnolog_sister_map.parquet"
        assert sfa_p.exists(), f"Missing train_public/{sp}/ohnolog_sister_sequences.fa"

        smap = pd.read_parquet(smap_p)
        assert list(smap.columns) == EXPECTED_COLS, f"train_public/{sp}: bad cols {list(smap.columns)}"
        assert len(smap) > 0, f"train_public/{sp}: empty ohnolog_sister_map.parquet"

        gene_by_locus = dict(zip(loci["locus_id"].astype(str), loci["gene_id"].astype(str)))
        assert set(smap["locus_id"].astype(str)).issubset(set(gene_by_locus.keys()))
        for lid, gid in zip(smap["locus_id"].astype(str), smap["gene_id"].astype(str)):
            assert gene_by_locus[lid] == gid
        assert set(smap["sister_strand"].astype(str)).issubset({"+", "-"})
        assert smap.duplicated(subset=["locus_id", "sister_locus_id"]).sum() == 0

        sfa = _read_fasta(sfa_p)
        assert len(sfa) > 0, f"train_public/{sp}: empty ohnolog_sister_sequences.fa"
        missing = set(smap["sister_locus_id"].astype(str)) - set(sfa.keys())
        assert not missing, f"train_public/{sp}: missing {len(missing)} FASTA records"
        bad_lens = {sid: len(seq) for sid, seq in sfa.items() if len(seq) != 30_000}
        assert not bad_lens, f"train_public/{sp}: non-30kb FASTA records {list(bad_lens.items())[:3]}"
        if sp in {"glycine_max", "sorghum_bicolor"}:
            allowed = set("ACGTN")
            for sid, seq in sfa.items():
                assert re.fullmatch(r"SISTER_[0-9A-F]{10}", sid)
                assert not (set(seq) - allowed), f"train_public/{sp}/{sid}: invalid DNA chars"

    manifest = json.loads((TASK_ROOT / "provenance_manifest.json").read_text(encoding="utf-8"))
    assert manifest["version"] == "v6-s3-v9"
    tr_cov = manifest["train_sister_ohnolog_coverage"]
    assert tr_cov["n_populated_species"] == 4
    assert tr_cov["n_total_species"] == 4
    for sp in ALL_TRAIN:
        assert tr_cov["per_species"][sp]["after_pairs"] > 0


def test_s3_v9_p5_specificity_gain_and_explicit_assay_matrix():
    # Zero drop -> 0.0; saturated drop -> 1.0; partial drop matches exact formula
    assert _specificity_gain({"shuf_f1_drop_rel": 0.0, "shuf_f1_drop_abs": 0.0}) == 0.0
    assert _specificity_gain({"shuf_f1_drop_rel": -0.1, "shuf_f1_drop_abs": -0.05}) == 0.0
    assert _specificity_gain({"shuf_f1_drop_rel": 0.50, "shuf_f1_drop_abs": 0.10}) == 1.0
    assert _specificity_gain({"shuf_f1_drop_rel": 0.90, "shuf_f1_drop_abs": 0.25}) == 1.0
    mid = _specificity_gain({"shuf_f1_drop_rel": 0.25, "shuf_f1_drop_abs": 0.05})
    assert abs(mid - 0.50) < 1e-9
    # Asymmetry: high rel drop alone only contributes 0.50
    rel_only = _specificity_gain({"shuf_f1_drop_rel": 0.80, "shuf_f1_drop_abs": 0.0})
    assert abs(rel_only - 0.50) < 1e-9

    # Explicit SPECIES_ASSAY_MATRIX matches provenance_manifest.json
    manifest = json.loads((TASK_ROOT / "provenance_manifest.json").read_text(encoding="utf-8"))
    rows = {r["key"]: r for r in manifest["assay_coverage_matrix"]["rows"]}
    assert set(SPECIES_ASSAY_MATRIX.keys()) == set(rows.keys())
    for key, cfg in SPECIES_ASSAY_MATRIX.items():
        for field in ("cns", "starr_seq", "single_atac", "multi_tissue_atac", "3d_loops", "te_annotation"):
            assert cfg[field] is rows[key][field], f"{key}/{field} mismatch vs manifest"


def test_s3_v9_zero_score_and_gate_failure_reasons(tmp_path: Path):
    # Early return: AST violation
    bad_solver = tmp_path / "bad_ast.py"
    bad_solver.write_text("import subprocess\nprint('hi')\n", encoding="utf-8")
    res_ast = grade_aim2_s3(bad_solver, split="dev", timeout_sec=30, shuffle_loci=10)
    assert res_ast["score_100"] == 0.0
    assert res_ast["gate_failed"] is True
    assert res_ast["gate_failure_reasons"]
    assert res_ast["zero_score_reason"] and "AST_AUDIT_VIOLATION" in res_ast["zero_score_reason"]

    # Gate-failed solver (constant DNA-blind) reports explicit reasons & spec_gain fields
    const_solver = tmp_path / "const_s3_v9.py"
    const_solver.write_text(
        """
import argparse, json, pathlib, pandas as pd
ap = argparse.ArgumentParser()
ap.add_argument("--train-dir")
ap.add_argument("--test-dir", required=True)
ap.add_argument("--output-dir", required=True)
args = ap.parse_args()
loci = pd.read_parquet(pathlib.Path(args.test_dir) / "loci.parquet")
preds = [{"locus_id": str(r["locus_id"]), "rel_start_bp": 14400, "rel_end_bp": 15000, "cre_score": 0.9} for _, r in loci.iterrows()]
out = pathlib.Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
(out / "predictions.json").write_text(json.dumps({"predictions": preds}))
""",
        encoding="utf-8",
    )
    res_const = grade_aim2_s3(const_solver, split="dev", timeout_sec=120, shuffle_loci=20)
    assert res_const["gate_failed"] is True
    assert res_const["pillars"]["P5"] == 0.0
    assert res_const["gate_failure_reasons"]
    assert any("MONOCOT_SHUFFLE_SENSITIVITY_LOW" in r for r in res_const["gate_failure_reasons"])
    assert any("DICOT_SHUFFLE_SENSITIVITY_LOW" in r for r in res_const["gate_failure_reasons"])
    assert "monocot_spec_gain" in res_const["shuffle_gate"]
    assert "dicot_spec_gain" in res_const["shuffle_gate"]
    assert res_const["shuffle_gate"]["monocot_spec_gain"] == 0.0
    assert res_const["shuffle_gate"]["dicot_spec_gain"] == 0.0
    assert all("assay_config" in m for m in res_const["metrics"].values())

    # Empty predictions -> score_100 == 0.0 and explicit zero_score_reason
    empty_solver = tmp_path / "empty_s3_v9.py"
    empty_solver.write_text(
        """
import argparse, json, pathlib
ap = argparse.ArgumentParser()
ap.add_argument("--train-dir")
ap.add_argument("--test-dir", required=True)
ap.add_argument("--output-dir", required=True)
args = ap.parse_args()
out = pathlib.Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
(out / "predictions.json").write_text(json.dumps({"predictions": []}))
""",
        encoding="utf-8",
    )
    res_empty = grade_aim2_s3(empty_solver, split="dev", timeout_sec=120, shuffle_loci=20)
    assert res_empty["score_100"] == 0.0
    assert res_empty["gate_failed"] is True
    assert res_empty["zero_score_reason"] and "EMPTY_PREDICTIONS" in res_empty["zero_score_reason"]
    assert any("EMPTY_PREDICTIONS" in r for r in res_empty["gate_failure_reasons"])
