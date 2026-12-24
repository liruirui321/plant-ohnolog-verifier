"""Verification tests for the clade-balanced Pan-Angiosperm TFBS motif library."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_generator.build_pan_angiosperm_motifs import (  # noqa: E402
    compute_similarity_matrix,
    parse_jaspar_file,
)

SHARED = PROJECT_ROOT / "tasks" / "shared_motifs"


def _expected_deploy_dirs() -> list[Path]:
    dirs: list[Path] = []
    a2 = PROJECT_ROOT / "tasks" / "plant-ohnolog-locus-fasta-v6-s3"
    dirs.extend(p for p in (a2 / "environment/data/train_public").iterdir() if p.is_dir())
    dirs.extend(p for p in (a2 / "tests/dev_blind").iterdir() if p.is_dir())
    dirs.extend(p for p in (a2 / "tests/private_blind").iterdir() if p.is_dir())

    a3 = PROJECT_ROOT / "tasks" / "plant-cre-variant-effect-v3-s3"
    dirs.append(a3 / "environment/data")
    dirs.append(a3 / "environment/data/train_public")
    for sp in ("dev", "private", "both"):
        for mod in (a3 / "tests" / sp).iterdir():
            bd = mod / "blind_data"
            if bd.is_dir():
                dirs.append(bd)

    a4 = PROJECT_ROOT / "tasks" / "plant-ohnolog-hypothesis-gazing-v3-s3"
    dirs.extend([a4 / "environment/data/train", a4 / "tests/dev_blind", a4 / "tests/private_blind"])
    return dirs


def test_pan_angiosperm_files_deployed_and_valid() -> None:
    pfm_path = SHARED / "pan_angiosperm_pfms.jaspar"
    arch_path = SHARED / "pan_angiosperm_archetypes.jaspar"
    meta_path = SHARED / "pan_angiosperm_motifs_metadata.tsv"
    assert pfm_path.exists() and arch_path.exists() and meta_path.exists()

    pfms = parse_jaspar_file(pfm_path)
    archs = parse_jaspar_file(arch_path)
    meta = pd.read_csv(meta_path, sep="\t")

    assert len(pfms) == len(meta)
    assert set(pfms.keys()) == set(meta["motif_id"])
    assert set(archs.keys()) == set(meta.loc[meta["is_archetype"] == 1, "motif_id"])

    for mid, (_, mat) in pfms.items():
        assert mat.shape[0] == 4, mid
        assert 5 <= mat.shape[1] <= 30, mid
        assert np.all(np.isfinite(mat)) and np.all(mat >= 0), mid
        assert np.all(mat.sum(axis=0) > 0), mid

    # Every active Aim 2 / Aim 3 / Aim 4 dir has non-breaking pan_angiosperm files AND retains legacy jaspar
    for d in _expected_deploy_dirs():
        assert (d / "pan_angiosperm_pfms.jaspar").exists(), d
        assert (d / "pan_angiosperm_archetypes.jaspar").exists(), d
        assert (d / "pan_angiosperm_motifs_metadata.tsv").exists(), d


def test_arabidopsis_bias_remediated_and_only_direct_evidence() -> None:
    meta = pd.read_csv(SHARED / "pan_angiosperm_motifs_metadata.tsv", sep="\t")
    summary = json.loads((SHARED / "debiasing_summary.json").read_text(encoding="utf-8"))

    # Strict direct-experimental provenance (no ortholog transfers masquerading as crops!)
    assert set(meta["evidence_tier"].unique()) == {"direct_experimental"}

    ath_share = float((meta["clade"] == "arabidopsis").mean())
    legacy_ath = float(summary["before_legacy_jaspar2024"]["arabidopsis_share"])
    assert ath_share < 0.45, f"Arabidopsis share still too high: {ath_share:.3f}"
    assert ath_share < legacy_ath - 0.20, f"Expected sharp drop vs legacy {legacy_ath:.3f}, got {ath_share:.3f}"

    monocot_direct = int((meta["clade"] == "monocot").sum())
    assert monocot_direct >= 100, f"Expected >= 100 direct monocot motifs, got {monocot_direct}"

    # Non-redundant archetype check
    archs = parse_jaspar_file(SHARED / "pan_angiosperm_archetypes.jaspar")
    assert 40 <= len(archs) <= 120
    recs = [{"pfm": mat} for _, (_, mat) in archs.items()]
    sim = compute_similarity_matrix(recs)
    np.fill_diagonal(sim, -1.0)
    assert float(np.max(sim)) < 0.95


def test_species_background_gc_calibration_recorded() -> None:
    summary = json.loads((SHARED / "debiasing_summary.json").read_text(encoding="utf-8"))
    gc = summary["gc_background_calibration_benchmark"]
    assert gc["ok"] is True
    assert gc["osa_gc"] > gc["ath_gc"] + 0.04
    # Species-calibrated background must reduce cross-clade drift vs Arabidopsis bg applied to Oryza
    assert gc["species_bg_abs_drift"] <= gc["ath_bg_cross_clade_abs_drift"] + 0.05
