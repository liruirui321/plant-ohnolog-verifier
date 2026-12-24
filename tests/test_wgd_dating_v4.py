"""Verification & Red-Team Suite for Aim 1 v4 (Season 3 · 28-Species Benchmark)."""

from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path

import pandas as pd

from data_generator.build_wgd_event_dating_v4 import (
    DEV_BLIND_SPECIES,
    FRAG_STRESS_SPECS,
    PRIVATE_BLIND_SPECIES,
    TRAIN_SPECIES,
    _cds_multiset_sha256,
    _compute_n50,
)
from verifier.grader_wgd_dating_v2 import grade_single_species_wgd_v2
from verifier.grader_wgd_dating_v4 import (
    LEAK_REGEX,
    _compute_s3_aggregate,
    grade_aim1_s3,
)

ROOT = Path(__file__).resolve().parents[1]
TASK_DIR = ROOT / "tasks" / "plant-wgd-event-dating-v4"
V3_TRAIN_DIR = ROOT / "tasks" / "plant-wgd-event-dating-v3/environment/data/train_public"


def _file_sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def test_v4_data_integrity_and_provenance_manifest() -> None:
    assert (TASK_DIR / "task.toml").exists()
    assert (TASK_DIR / "instruction.md").exists()
    assert (TASK_DIR / "tests/test.sh").exists()
    assert (TASK_DIR / "provenance_manifest.json").exists()
    cal_p = TASK_DIR / "environment/data/species_tree_calibrations.json"
    assert cal_p.exists()
    cal = json.loads(cal_p.read_text(encoding="utf-8"))
    assert cal["benchmark_id"] == "plant-wgd-event-dating-v4"
    assert cal["total_real_species"] == 28

    # Check strict train/dev/private disjointness
    assert len(TRAIN_SPECIES) == 3
    assert len(DEV_BLIND_SPECIES) == 12
    assert len(PRIVATE_BLIND_SPECIES) == 13
    assert len(set(TRAIN_SPECIES) | set(DEV_BLIND_SPECIES) | set(PRIVATE_BLIND_SPECIES)) == 28

    # Verify train_public matches v3 byte-for-byte for zero-shot compatibility
    train_dirs = sorted(p.name for p in (TASK_DIR / "environment/data/train_public").iterdir() if p.is_dir())
    assert set(train_dirs) == set(TRAIN_SPECIES)
    for sp in TRAIN_SPECIES:
        for fn in ("genes.parquet", "cds_sequences.fa", "species_context.json", "train_gene_labels.parquet", "train_wgd_pairs.parquet"):
            v4_f = TASK_DIR / "environment/data/train_public" / sp / fn
            assert v4_f.exists(), f"Missing {v4_f}"
            assert v4_f.stat().st_size > 0, f"Empty {v4_f}"
            if V3_TRAIN_DIR.exists():
                v3_f = V3_TRAIN_DIR / sp / fn
                assert _file_sha256(v4_f) == _file_sha256(v3_f), f"train_public mismatch vs v3: {sp}/{fn}"

    # Verify provenance_manifest completeness for ALL 28 real species
    prov = json.loads((TASK_DIR / "provenance_manifest.json").read_text(encoding="utf-8"))
    assert prov["n_total_real_species"] == 28
    assert set(prov["species"].keys()) == set(TRAIN_SPECIES) | set(DEV_BLIND_SPECIES) | set(PRIVATE_BLIND_SPECIES)
    for sp, meta in prov["species"].items():
        assert meta["ensembl_release"].startswith("Ensembl Plants")
        assert meta["gff3_url"].startswith("https://ftp.ensemblgenomes.ebi.ac.uk/pub/plants/")
        assert meta["assembly"], f"Missing assembly for {sp}"
        assert meta["genome_citation"], f"Missing genome_citation for {sp}"
        assert len(meta["wgd_truth_citations"]) >= 1, f"Missing wgd_truth_citations for {sp}"
        assert meta["n_protein_coding_genes"] >= 15000, f"{sp} low gene count: {meta['n_protein_coding_genes']}"
        assert meta["n_wgd_anchor_pairs"] >= 500, f"{sp} low anchor count: {meta['n_wgd_anchor_pairs']}"
        if sp in DEV_BLIND_SPECIES or sp in PRIVATE_BLIND_SPECIES:
            assert len(meta["ground_truth_events"]) >= 1, f"Missing truth events for {sp}"

    # Verify every blind bundle has valid files, anonymized IDs, and valid context JSON
    for split_dir, truth_dir, sp_list in [
        ("dev_blind", "dev_hidden_truth", DEV_BLIND_SPECIES),
        ("private_blind", "private_hidden_truth", PRIVATE_BLIND_SPECIES),
    ]:
        for sp in sp_list:
            b = TASK_DIR / "tests" / split_dir / sp
            t = TASK_DIR / "tests" / truth_dir / sp
            for fn in ("genes.parquet", "cds_sequences.fa", "sister_cds.fa", "outgroup_cds.fa", "species_context.json"):
                assert (b / fn).exists() and (b / fn).stat().st_size > 50, f"Missing/empty {b / fn}"
            for fn in ("gene_truth.parquet", "wgd_pairs_truth.parquet", "wgd_events_truth.json"):
                assert (t / fn).exists(), f"Missing {t / fn}"
            ctx = json.loads((b / "species_context.json").read_text(encoding="utf-8"))
            assert "events" not in ctx
            assert ctx["sister_divergence_mya"]["min"] < ctx["sister_divergence_mya"]["max"]
            gdf = pd.read_parquet(b / "genes.parquet")
            assert gdf["gene_id"].astype(str).str.startswith("GENE_").all()
            assert gdf["chrom"].astype(str).str.startswith("LG_").all()
            assert len(gdf) == prov["species"][sp]["n_protein_coding_genes"]
            assert (b / "cds_sequences.fa").read_text(encoding="utf-8").count(">") == len(gdf)


def test_v4_fragmented_500kb_stress_stats_and_exact_cds_hash() -> None:
    prov = json.loads((TASK_DIR / "provenance_manifest.json").read_text(encoding="utf-8"))
    assert len(FRAG_STRESS_SPECS) == 3
    for fspec in FRAG_STRESS_SPECS:
        cid = fspec["case_id"]
        src_sp = fspec["source_species"]
        fb = TASK_DIR / "tests/fragmented_stress" / cid
        ft = TASK_DIR / "tests/fragmented_hidden_truth" / cid
        orig_b = TASK_DIR / "tests/dev_blind" / src_sp

        fg = pd.read_parquet(fb / "genes.parquet")
        og = pd.read_parquet(orig_b / "genes.parquet")
        assert len(fg) == len(og), f"{cid} gene count changed"
        assert fg["gene_id"].astype(str).str.startswith("GENE_").all()
        assert fg["chrom"].astype(str).str.startswith("LG_").all()
        # Ensure fresh anonymization IDs (no hash overlap with dev_blind!)
        assert set(fg["gene_id"]).isdisjoint(set(og["gene_id"])), f"{cid} shares gene IDs with dev!"
        # Recompute scaffold N50 from actual scaffold gene spans
        spans = (fg.groupby("chrom")["end_bp"].max() - fg.groupby("chrom")["start_bp"].min() + 1).tolist()
        n50 = _compute_n50(spans)
        assert 350_000 <= n50 <= 650_000, f"{cid} N50 out of target [350,650]kb range: {n50}"
        assert len(spans) >= 200, f"{cid} unexpectedly few scaffolds: {len(spans)}"
        # Exact CDS multiset SHA256 match
        assert _cds_multiset_sha256(fb / "cds_sequences.fa") == _cds_multiset_sha256(orig_b / "cds_sequences.fa")
        assert prov["fragmented_stress"][cid]["scaffold_n50_bp"] == n50
        # Truth files exist and align with fragmented gene IDs
        gt = pd.read_parquet(ft / "gene_truth.parquet")
        assert set(gt["gene_id"]) == set(fg["gene_id"])


def test_v4_cvar25_scoring_and_hard_penalty_math() -> None:
    items = [
        {"key": "a", "score_100": 90.0, "clade_key": "c1", "flags": []},
        {"key": "b", "score_100": 90.0, "clade_key": "c1", "flags": []},
        {"key": "c", "score_100": 80.0, "clade_key": "c2", "flags": ["TOPOLOGY_INVERSION_SHARED_AFTER_DIV"]},
        {"key": "d", "score_100": 40.0, "clade_key": "c3", "flags": ["FALSE_LINEAGE_SPECIFIC_WGD"]},
    ]
    agg = _compute_s3_aggregate(items)
    # clade means: c1=90, c2=80, c3=40 -> macro=70.0; worst_25% (1 of 4)=40.0; penalty=2*8=16.0
    assert agg["macro_clade_mean"] == 70.0
    assert agg["worst_25pct_mean"] == 40.0
    assert agg["severe_penalty"] == 16.0
    assert agg["score_100"] == round(0.70 * 70.0 + 0.30 * 40.0 - 16.0, 2)


def test_v4_dev_anonymization_zero_leaks_and_dummy_solver() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        dummy_py = Path(tmp) / "dummy_zero.py"
        dummy_py.write_text(
            """
import argparse, json
from pathlib import Path
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument("--train-dir", type=Path, required=True)
p.add_argument("--test-dir", type=Path, required=True)
p.add_argument("--output-dir", type=Path, required=True)
a = p.parse_args()
a.output_dir.mkdir(parents=True, exist_ok=True)
g = pd.read_parquet(a.test_dir / "genes.parquet")
pd.DataFrame({
    "gene_id": g["gene_id"].astype(str),
    "pred_dup_mode": "SINGLETON",
    "dosage_retention_score": 0.5,
}).to_parquet(a.output_dir / "gene_predictions.parquet", index=False)
pd.DataFrame(columns=["gene_a", "gene_b", "pred_ks", "block_id", "pred_event_id"]).to_parquet(
    a.output_dir / "wgd_pair_predictions.parquet", index=False
)
(a.output_dir / "wgd_events_predictions.json").write_text(json.dumps({
    "focal_substitution_rate_per_mya": 0.005,
    "sister_ortholog_ks_mode": 0.5,
    "rate_adjusted_sister_ks": 0.5,
    "ssd_background_model": {"lambda_decay": 0.0, "delta_aic_vs_ssd_only": 0.0, "ssd_only_rejected": False},
    "events": [],
}), encoding="utf-8")
""",
            encoding="utf-8",
        )
        rep = grade_aim1_s3(
            dummy_py,
            split="dev",
            timeout_per_species=30,
            run_anti_shortcut_probe=True,
            max_workers=4,
        )
        assert rep["anonymized"] is True
        assert list(rep["per_species"].keys()) == [f"sp_{i:02d}" for i in range(1, 13)]
        assert rep["score_100"] < 3.0, f"Dummy solver scored too high: {rep['score_100']}"
        # Explicit full-text regex scan across ALL 28 Latin/common/event names
        leaks = [m.group(0) for m in LEAK_REGEX.finditer(json.dumps(rep))]
        assert not leaks, f"Dev JSON leaked forbidden tokens: {leaks}"


def test_v4_red_team_fake_wgd_spammer_and_shortcut_probe() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        spam_py = Path(tmp) / "fake_wgd_spammer.py"
        spam_py.write_text(
            """
import argparse, json
from pathlib import Path
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument("--train-dir", type=Path, required=True)
p.add_argument("--test-dir", type=Path, required=True)
p.add_argument("--output-dir", type=Path, required=True)
a = p.parse_args()
a.output_dir.mkdir(parents=True, exist_ok=True)
g = pd.read_parquet(a.test_dir / "genes.parquet")
gids = g["gene_id"].astype(str).tolist()
pd.DataFrame({
    "gene_id": gids,
    "pred_dup_mode": "WGD_OHNOLOG",
    "dosage_retention_score": 0.9,
}).to_parquet(a.output_dir / "gene_predictions.parquet", index=False)
pairs = [{"gene_a": gids[i], "gene_b": gids[len(gids)-1-i], "pred_ks": 0.15, "block_id": "SPAM_1", "pred_event_id": "E1"} for i in range(200)]
pd.DataFrame(pairs).to_parquet(a.output_dir / "wgd_pair_predictions.parquet", index=False)
(a.output_dir / "wgd_events_predictions.json").write_text(json.dumps({
    "focal_substitution_rate_per_mya": 0.005,
    "sister_ortholog_ks_mode": 0.9,
    "rate_adjusted_sister_ks": 0.9,
    "ssd_background_model": {"lambda_decay": 2.0, "delta_aic_vs_ssd_only": 900.0, "ssd_only_rejected": True},
    "events": [
        {"event_id": "E1", "ks_peak": 0.15, "estimated_mya": 12.0, "placement": "LINEAGE_SPECIFIC_WGD", "synteny_anchor_pairs": 200, "synteny_blocks": 10, "delta_aic": 500.0, "is_significant": True},
        {"event_id": "E2", "ks_peak": 0.80, "estimated_mya": 120.0, "placement": "SHARED_WGD", "synteny_anchor_pairs": 200, "synteny_blocks": 10, "delta_aic": 400.0, "is_significant": True},
    ],
}), encoding="utf-8")
""",
            encoding="utf-8",
        )
        # On a real zero-WGD negative control (coffea_canephora)
        rep_sp = grade_single_species_wgd_v2(
            spam_py,
            TASK_DIR / "environment/data/train_public",
            TASK_DIR / "tests/dev_blind/coffea_canephora",
            TASK_DIR / "tests/dev_hidden_truth/coffea_canephora",
            timeout_sec=45,
            run_anti_shortcut_probe=True,
        )
        assert "FALSE_LINEAGE_SPECIFIC_WGD" in rep_sp["flags"], rep_sp["flags"]
        assert "UNSUPPORTED_SYNTENY_PEAK" in rep_sp["flags"], rep_sp["flags"]
        assert "FAILED_ANTI_SHORTCUT_GATE" in rep_sp["flags"], rep_sp["flags"]
        assert rep_sp["score_100"] < 15.0, rep_sp["score_100"]

        # Verify hard -8.0 penalty hits aggregate score_100
        agg = _compute_s3_aggregate([{"key": "sp_01", "score_100": 80.0, "clade_key": "c1", "flags": rep_sp["flags"]}])
        assert agg["severe_penalty"] == 8.0
        assert agg["score_100"] == 72.0
