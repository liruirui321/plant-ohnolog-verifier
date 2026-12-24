"""Automated QA & red-team tests for the Aim 1 Agronomic WGD Sentinel Panel (4 crops)."""

from __future__ import annotations

import gzip
import json
import re
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from verifier.validate_aim1_agronomic_sentinel import ALL_CROPS, score_predictions_dir

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SENTINEL_DIR = PROJECT_ROOT / "tasks" / "agronomic-wgd-sentinel-panel" / "aim1"
WHEAT_DIR = PROJECT_ROOT / "tasks" / "plant-wgd-event-dating-v4" / "tests" / "wheat_allopolyploid"
SSD_DATA = Path("/Volumes/PortableSSD/plant-ohnolog-data")

# Real gene symbols / Ensembl prefixes / species tokens that MUST NEVER appear in blind dirs
FORBIDDEN_BLIND_PATTERNS = [
    r"\btga1\b", r"\bnot1\b", r"\bra3\b", r"\btpp4\b", r"\bzfl1\b", r"\bzfl2\b",
    r"\bzag1\b", r"\bzmm2\b", r"\bzcn8\b", r"\bzcn7\b", r"\bbt2b?\b", r"\bpepc\b",
    r"\bnadp-?me\b", r"\btb1\b", r"\brs1\b", r"\bdt1\b", r"\btfl1[ab]?\b", r"\bgmnark\b",
    r"\bclv1a?\b", r"\bsweet10[ab]?\b", r"\bft2a\b", r"\bft5[ab]\b", r"\bphya[23]?\b",
    r"\btof1[12]\b", r"\bprr3[ab]?\b", r"\bsoc1[ab]?\b", r"\bap1[ab]?\b", r"\bga20ox\d?\b",
    r"\bbrflc[123]\b", r"\bbrft[12]\b", r"\bbrsoc1\b", r"\bbrsvp\b", r"\bbrtcp4\b",
    r"\bbrbrc1\b", r"\bbrarf[34]\b", r"\bbrkan[12]\b", r"\bbrmyb28\b", r"\bbrmam[13]\b",
    r"\brht-[abd]1\b", r"\bvrn-[abd]1\b", r"\bppd-[abd]1\b", r"\btagw2\b", r"\btadep1\b",
    r"\btags5\b", r"\btaspl14\b", r"\btanac019\b", r"\btagasr7\b",
    r"Zm00001eb\d+", r"GLYMA_\d+G\d+", r"Bra\d{6}", r"TraesCS\d[ABD]02G\d+",
    r"\bzea_?mays\b", r"\bmaize\b", r"\bglycine_?max\b", r"\bsoybean\b",
    r"\bbrassica_?rapa\b", r"\btriticum_?aestivum\b", r"\bwheat\b", r"\bhordeum\b",
    r"\bbrachypodium\b",
]
FORBIDDEN_RE = re.compile("|".join(FORBIDDEN_BLIND_PATTERNS), re.IGNORECASE)


def test_provenance_manifest_counts_and_verification() -> None:
    manifest_p = SENTINEL_DIR / "provenance_manifest.json"
    assert manifest_p.exists(), f"Missing {manifest_p}"
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))

    assert manifest["total_crops"] == 4
    assert manifest["total_families"] >= 40
    assert manifest["total_unique_genes"] >= 95
    assert manifest["zero_fabrication_verified"] is True
    assert manifest["gff3_cds_100pct_verified"] is True

    for crop in ALL_CROPS:
        cmeta = manifest["crops"][crop]
        assert cmeta["n_sentinel_families"] >= 10, f"{crop} has <10 families"
        assert cmeta["n_sentinel_pairs"] >= 10, f"{crop} has <10 pairs"
        assert len(cmeta["dois"]) >= 1, f"{crop} missing peer-reviewed DOIs"


def test_all_sentinel_genes_in_gff3_cds_and_blind_parquet() -> None:
    for crop in ALL_CROPS:
        truth_p = SENTINEL_DIR / "hidden_truth" / crop / "sentinel_truth.json"
        assert truth_p.exists(), f"Missing truth for {crop}"
        truth = json.loads(truth_p.read_text(encoding="utf-8"))
        assert truth["n_families"] >= 10
        assert truth["n_pairs"] >= 10

        blind_src = PROJECT_ROOT / truth["blind_source"]
        genes_df = pd.read_parquet(blind_src / "genes.parquet")
        blind_ids = set(genes_df["gene_id"].astype(str))

        seen_real: set[str] = set()
        for fam in truth["families"]:
            assert len(fam["genes"]) >= 2
            assert len(fam["pairs"]) >= 1
            for g in fam["genes"]:
                gid = g["real_ensembl_id"]
                seen_real.add(gid)
                assert g["anon_gene_id"] in blind_ids, f"{gid} anon ID missing from {blind_src}"
                assert g["start_bp"] > 0 and g["end_bp"] > g["start_bp"]
                assert g["cds_len_bp"] >= 90 and g["cds_len_bp"] % 3 == 0
                assert len(g["cds_sha256_16"]) == 16
            for pr in fam["pairs"]:
                assert pr["aa_identity"] >= 0.50, f"Low aa_id in {crop} {fam['family_id']}"
                assert 0.0 <= pr["ks"] <= 4.0
                # Brapa_1.0 contains known extended/merged gene-model annotations (e.g. BrARF4 0.191, BrMAM1 0.247)
                assert pr["cds_len_ratio"] > 0.15

        # Confirm real Wheat genes exist on 21 A/B/D chromosomes in Ensembl R63 GFF3
        if crop == "triticum_aestivum":
            assert len(seen_real) >= 30, "Wheat should have >=30 verified homeolog genes"
            subgenomes = {g["subgenome"] for fam in truth["families"] for g in fam["genes"]}
            assert subgenomes == {"A", "B", "D"}
            gff_gz = SSD_DATA / "triticum_aestivum/reference/Triticum_aestivum.IWGSC.63.gff3.gz"
            assert gff_gz.exists()
            found = set()
            with gzip.open(gff_gz, "rt", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("#") or "\tgene\t" not in line:
                        continue
                    for gid in seen_real:
                        if f"gene_id={gid}" in line:
                            found.add(gid)
            assert found == seen_real, f"Missing wheat genes in GFF3: {seen_real - found}"


def test_wheat_allopolyploid_blind_bundle_schema() -> None:
    blind = WHEAT_DIR / "blind"
    truth = WHEAT_DIR / "hidden_truth"
    for fn in ("genes.parquet", "cds_sequences.fa", "sister_cds.fa", "outgroup_cds.fa", "species_context.json"):
        assert (blind / fn).exists(), f"Missing wheat blind file {fn}"
    for fn in ("gene_truth.parquet", "wgd_pairs_truth.parquet", "wgd_events_truth.json", "subgenome_chr_map.json"):
        assert (truth / fn).exists(), f"Missing wheat truth file {fn}"

    gdf = pd.read_parquet(blind / "genes.parquet")
    gt = pd.read_parquet(truth / "gene_truth.parquet")
    pt = pd.read_parquet(truth / "wgd_pairs_truth.parquet")
    assert len(gdf) > 95000 and len(gdf) == len(gt)
    assert gdf["chrom"].nunique() == 21
    assert len(pt) > 5000
    assert (gdf["gene_id"].astype(str).str.startswith("GENE_")).all()
    assert (gdf["chrom"].astype(str).str.startswith("LG_")).all()


def test_zero_symbol_leakage_in_blind_directories() -> None:
    dirs_to_scan = [SENTINEL_DIR / "blind", WHEAT_DIR / "blind"]
    for root in dirs_to_scan:
        assert root.exists()
        for fp in root.rglob("*"):
            if not fp.is_file():
                continue
            if fp.suffix == ".json":
                txt = fp.read_text(encoding="utf-8")
                m = FORBIDDEN_RE.findall(txt)
                assert not m, f"LEAK in {fp}: {sorted(set(m))[:10]}"
            elif fp.suffix == ".parquet":
                df = pd.read_parquet(fp)
                sample_txt = " ".join(df.columns.astype(str)) + " " + " ".join(df["gene_id"].astype(str).head(200))
                if "chrom" in df.columns:
                    sample_txt += " " + " ".join(df["chrom"].astype(str).unique())
                m = FORBIDDEN_RE.findall(sample_txt)
                assert not m, f"LEAK in {fp}: {sorted(set(m))[:10]}"
            elif fp.suffix == ".fa":
                headers = []
                with fp.open("r", encoding="utf-8") as fh:
                    for line in fh:
                        if line.startswith(">"):
                            headers.append(line.strip())
                m = FORBIDDEN_RE.findall("\n".join(headers))
                assert not m, f"LEAK in FASTA headers of {fp}: {sorted(set(m))[:10]}"


def test_red_team_dummy_random_predictions_score_zero_recall() -> None:
    rng = np.random.default_rng(20261221)
    for crop in ALL_CROPS:
        truth = json.loads((SENTINEL_DIR / "hidden_truth" / crop / "sentinel_truth.json").read_text(encoding="utf-8"))
        blind_genes = pd.read_parquet(PROJECT_ROOT / truth["blind_source"] / "genes.parquet")
        gids = blind_genes["gene_id"].astype(str).tolist()

        with tempfile.TemporaryDirectory() as tmp:
            pdir = Path(tmp)
            # Random gene predictions
            pd.DataFrame(
                {
                    "gene_id": gids,
                    "pred_dup_mode": ["SINGLETON"] * len(gids),
                    "dosage_retention_score": rng.uniform(0.0, 1.0, size=len(gids)),
                }
            ).to_parquet(pdir / "gene_predictions.parquet", index=False)

            # Random fake non-agronomic pair predictions (outside sentinel target set)
            sentinel_ids = {g["anon_gene_id"] for fam in truth["families"] for g in fam["genes"]}
            pool = [g for g in gids if g not in sentinel_ids]
            idx_a = rng.choice(len(pool), size=500, replace=False)
            idx_b = rng.choice(len(pool), size=500, replace=False)
            pd.DataFrame(
                {
                    "gene_a": [pool[i] for i in idx_a],
                    "gene_b": [pool[j] for j in idx_b],
                    "pred_ks": rng.uniform(0.1, 2.0, size=500),
                    "block_id": ["RAND_BLK"] * 500,
                    "pred_event_id": ["NONE"] * 500,
                }
            ).to_parquet(pdir / "wgd_pair_predictions.parquet", index=False)

            (pdir / "wgd_events_predictions.json").write_text(
                json.dumps({"events": [], "focal_substitution_rate_per_mya": 0.005}),
                encoding="utf-8",
            )

            res = score_predictions_dir(crop, pdir)
            assert res["ok"] is True
            assert res["agronomic_pair_recall"] == 0.0, f"Red-team dummy scored >0 on {crop}"
            assert res["agronomic_family_recall"] == 0.0
            assert res["event_recall"] == 0.0
            assert res["event_age_accuracy"] == 0.0
            # Random dosage score should be near 0.5 AUROC
            assert 0.25 <= res["dosage_balance"]["auroc_vs_genome_bg"] <= 0.75
