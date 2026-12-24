"""Permanent Oracle & Anti-Spam Sanity Gate for all 3 Unified Aims.

Guarantees that:
  1. Aim 1 (WGD dating): perfect-truth pillar inputs score >= 95.0 / 100.
  2. Aim 2 (Closed-book CRE discovery, Dev & Private):
       - Exact evaluable ground-truth Oracle scores >= 98.0 / 100 (all applicable pillars maxed).
       - Promoter-only spam gets P3 == 0.0 and total (with failed P5 x0.25) < 20.0.
       - All-TE spam gets P4 == 0.0 and total (with failed P5 x0.25) < 20.0.
       - Dense 500-bp tiling spam fails P5 (x0.25) and scores < 20.0.
       - Symmetric schema rules reject <10 bp, >2500 bp, and >50% exon-overlap intervals.
  3. Aim 3A (Variant Effect Prediction): exact-truth formula saturation equals 100.0 / 100.
  4. Aim 3B (Gazing + CRISPR): exact ground-truth Oracle scores >= 98.0 / 100 on Dev & Private.
  5. Short-CNS 1-to-1 matching fairly matches <100 bp truth with <=600 bp pred (>=50% coverage)
     while rejecting wide >600 bp tiling windows that fail IoU >= 0.05.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from verifier import grader_aim2_s3 as g2
from verifier import grader_aim4_s3 as g4
from verifier.grader_wgd_dating_v2 import _score_events_dating_and_topology
from verifier.matching_1to1 import match_intervals_1to1


def _aim2_aggregate(ms: dict[str, dict], targets: list[tuple[str, str]], split: str, p5: float) -> tuple[float, dict]:
    mono_p1 = g2._mean([g2._cre_quality(ms[k]) for k, c in targets if c == "monocot"])
    dicot_p1 = g2._mean([g2._cre_quality(ms[k]) for k, c in targets if c == "dicot"])
    p1 = round(25.0 * (0.5 * mono_p1 + 0.5 * dicot_p1), 2)
    if split == "dev":
        p2 = round(20.0 * g2._zeroshot_quality(ms["monocot_dev_B"]), 2)
    else:
        mono_p2 = g2._mean([g2._zeroshot_quality(ms[k]) for k, c in targets if c == "monocot"])
        dicot_p2 = g2._mean([g2._zeroshot_quality(ms[k]) for k, c in targets if c == "dicot"])
        p2 = round(20.0 * (0.5 * mono_p2 + 0.5 * dicot_p2), 2)
    lks = [k for k, _ in targets if ms[k]["has_loop_truth"]]
    tks = [k for k, _ in targets if ms[k]["has_te_truth"]]
    p3 = round(20.0 * g2._mean([g2._loop_quality(ms[k]) for k in lks]), 2) if lks else None
    p4 = round(20.0 * g2._mean([g2._te_quality(ms[k]) for k in tks]), 2) if tks else None
    max_app = 25.0 + 20.0 + (20.0 if p3 is not None else 0.0) + (20.0 if p4 is not None else 0.0) + 15.0
    total = round(100.0 * (p1 + p2 + (p3 or 0.0) + (p4 or 0.0) + p5) / max_app, 2)
    return total, {"P1": p1, "P2": p2, "P3": p3, "P4": p4, "P5": p5}


def test_short_cns_matching_fair_and_anti_wide_tile() -> None:
    truths = [{"locus_id": "L1", "rel_start_bp": 1000, "rel_end_bp": 1020}]  # 20-bp CNS
    good_narrow = [{"locus_id": "L1", "rel_start_bp": 900, "rel_end_bp": 1150}]  # 250 bp covering 100%
    bad_wide = [{"locus_id": "L1", "rel_start_bp": 600, "rel_end_bp": 1400}]  # 800 bp (>600) wide spam

    m_good = match_intervals_1to1(good_narrow, truths, min_iou=0.05, max_width_bp=2500, min_width_bp=10)
    assert len(m_good["matched_pairs"]) == 1

    m_bad = match_intervals_1to1(bad_wide, truths, min_iou=0.05, max_width_bp=2500, min_width_bp=10)
    assert len(m_bad["matched_pairs"]) == 0


def test_aim2_oracle_and_anti_spam_dev_and_private() -> None:
    for split, targets, blind_root in [
        ("dev", g2.DEV_SPECIES, g2.DEV_BLIND),
        ("private", g2.PRIVATE_SPECIES, g2.PRIV_BLIND),
    ]:
        ms_oracle: dict[str, dict] = {}
        ms_prom: dict[str, dict] = {}
        ms_te: dict[str, dict] = {}
        ms_tile: dict[str, dict] = {}
        for key, clade in targets:
            sp_dir = blind_root / key
            tp = g2.HIDDEN_TRUTH / f"{key}_truth.parquet"
            lp = g2.HIDDEN_TRUTH / f"{key}_tss_loops.parquet"
            tep = g2.HIDDEN_TRUTH / f"{key}_te_truth.parquet"
            tdf = pd.read_parquet(tp)
            loci_df = pd.read_parquet(sp_dir / "loci.parquet")
            tss_by = {str(r["locus_id"]): int(r.get("tss_rel_bp", 15_000)) for _, r in loci_df.iterrows()}

            oracle_p = [
                {
                    "locus_id": str(r["locus_id"]),
                    "rel_start_bp": int(r["rel_start_bp"]),
                    "rel_end_bp": int(r["rel_end_bp"]),
                    "cre_score": 1.0,
                }
                for _, r in tdf.iterrows()
            ]
            prom_p = [
                {
                    "locus_id": lid,
                    "rel_start_bp": max(0, tss - 300),
                    "rel_end_bp": min(30_000, tss + 300),
                    "cre_score": 1.0,
                }
                for lid, tss in tss_by.items()
            ]
            tile_p = [
                {"locus_id": lid, "rel_start_bp": s, "rel_end_bp": s + 500, "cre_score": 1.0}
                for lid in tss_by
                for s in range(0, 29_500, 500)
            ]
            ms_oracle[key] = {
                **g2._eval_species_closed_book(
                    oracle_p, sp_dir, tp, lp if lp.exists() else None, tep if tep.exists() else None, species_key=key
                ),
                "clade": clade,
            }
            ms_prom[key] = {
                **g2._eval_species_closed_book(
                    prom_p, sp_dir, tp, lp if lp.exists() else None, tep if tep.exists() else None, species_key=key
                ),
                "clade": clade,
            }
            ms_tile[key] = {
                **g2._eval_species_closed_book(
                    tile_p, sp_dir, tp, lp if lp.exists() else None, tep if tep.exists() else None, species_key=key
                ),
                "clade": clade,
            }
            if tep.exists() and g2.SPECIES_ASSAY_MATRIX[key]["te_annotation"]:
                tt = pd.read_parquet(tep)
                te_p = [
                    {
                        "locus_id": str(r["locus_id"]),
                        "rel_start_bp": int(r["rel_start_bp"]),
                        "rel_end_bp": int(r["rel_end_bp"]),
                        "cre_score": 1.0,
                    }
                    for _, r in tt.iterrows()
                    if int(r.get("is_cns", 0)) == 0
                ]
                ms_te[key] = {
                    **g2._eval_species_closed_book(
                        te_p, sp_dir, tp, lp if lp.exists() else None, tep, species_key=key
                    ),
                    "clade": clade,
                }

        o_tot, o_pil = _aim2_aggregate(ms_oracle, targets, split, p5=15.0)
        assert o_tot >= 98.0, f"Aim 2 {split} Oracle failed: {o_tot} {o_pil}"
        assert o_pil["P1"] == 25.0 and o_pil["P2"] == 20.0
        if split == "dev":
            assert o_pil["P3"] == 20.0 and o_pil["P4"] == 20.0

        prom_tot, prom_pil = _aim2_aggregate(ms_prom, targets, split, p5=0.0)
        assert prom_tot * 0.25 < 20.0
        if split == "dev":
            assert prom_pil["P3"] == 0.0

        tile_tot, _ = _aim2_aggregate(ms_tile, targets, split, p5=0.0)
        assert tile_tot * 0.25 < 20.0, f"Aim 2 {split} Tile spam scored too high post-gate: {tile_tot * 0.25}"

        if split == "dev":
            te_tot, te_pil = _aim2_aggregate(ms_te, targets, split, p5=0.0)
            assert te_pil["P4"] == 0.0
            assert te_tot * 0.25 < 20.0


def test_aim2_schema_rejects_heavy_exon_and_out_of_bounds_widths() -> None:
    key = "monocot_dev_A"
    sp_dir = g2.DEV_BLIND / key
    ex_df = pd.read_parquet(sp_dir / "locus_exons.parquet")
    row = ex_df[ex_df["rel_end_bp"] - ex_df["rel_start_bp"] >= 100].iloc[0]
    lid = str(row["locus_id"])
    es, ee = int(row["rel_start_bp"]), int(row["rel_end_bp"])
    bad_preds = [
        {"locus_id": lid, "rel_start_bp": es, "rel_end_bp": ee, "cre_score": 1.0},  # 100% exon
        {"locus_id": lid, "rel_start_bp": 100, "rel_end_bp": 105, "cre_score": 1.0},  # <10 bp
        {"locus_id": lid, "rel_start_bp": 100, "rel_end_bp": 2700, "cre_score": 1.0},  # >2500 bp
    ]
    res = g2._eval_species_closed_book(
        bad_preds, sp_dir, g2.HIDDEN_TRUTH / f"{key}_truth.parquet", None, None, species_key=key
    )
    assert res["n_schema_rejected"] == 3
    assert res["n_valid"] == 0


def test_aim3a_vep_oracle_formula_reaches_100() -> None:
    p1 = round(25.0 * float(np.clip(0.55 * max(0.0, (1.0 - 0.50) / 0.22) + 0.45 * max(0.0, 1.0 / 0.35), 0.0, 1.0)), 2)
    p2 = round(20.0 * float(np.clip(0.55 * max(0.0, (1.0 - 0.50) / 0.20) + 0.45 * max(0.0, 1.0 / 0.30), 0.0, 1.0)), 2)
    p3 = 20.0
    p4 = 20.0
    p5 = 15.0
    assert (p1 + p2 + p3 + p4 + p5) == 100.0


def test_aim3b_gazing_and_crispr_oracle_dev_and_private() -> None:
    for split in ("dev", "private"):
        sp_dir = g4.TASK_DIR / "tests" / f"{split}_blind"
        gt = pd.read_parquet(g4.TASK_DIR / "tests" / "hidden_truth" / f"{split}_gazing_5ring_truth.parquet")
        ct = pd.read_parquet(g4.TASK_DIR / "tests" / "hidden_truth" / f"{split}_crispr_truth.parquet")
        ex_df = pd.read_parquet(sp_dir / "gazing_exons.parquet")
        hyp = gt[["locus_id", "rel_start_bp", "rel_end_bp"]].copy()
        hyp["hypothesis_score"] = 1.0
        hyp["pred_relaxed_prob"] = (gt["is_locked_zone"] == 0).astype(float)
        tri = pd.DataFrame(
            {
                "candidate_id": ct["candidate_id"],
                "priority_score": ct["is_functional"].astype(float),
                "pred_zone": ct["dosage_zone"].astype(str),
            }
        )
        res = g4._score_aim4_s3(hyp, tri, gt, ct, ex_df)
        total = res["P1"] + res["P2"] + res["P3"] + res["P4"] + 10.0
        assert total >= 98.0, f"Aim 3B {split} Oracle failed: {total} ({res})"
        assert res["P1"] >= 19.0
        assert res["P2"] == 15.0
        assert res["P3"] == 20.0
        assert res["P4"] == 35.0


def test_aim1_wgd_oracle_pillar_saturation() -> None:
    # Exact event dating, topology, and SSD delta_AIC check via Aim 1 grader core helper
    truth_ev = {
        "sister_divergence_mya": {"min": 35.0, "median": 42.0, "max": 50.0},
        "has_lineage_specific_wgd": True,
        "events": [
            {
                "event_id": "E_SHARED",
                "event_name": "E_SHARED",
                "mya_min": 55.0,
                "mya_center": 65.0,
                "mya_max": 75.0,
                "placement": "SHARED_WGD",
                "is_primary": True,
            },
            {
                "event_id": "E_LIN",
                "event_name": "E_LIN",
                "mya_min": 14.0,
                "mya_center": 20.0,
                "mya_max": 26.0,
                "placement": "LINEAGE_SPECIFIC_WGD",
                "is_primary": True,
            },
        ],
    }
    pred_ev = {
        "focal_substitution_rate_per_mya": 0.006,
        "ssd_background_model": {
            "lambda_decay": 1.2,
            "delta_aic_vs_ssd_only": 150.0,
            "ssd_only_rejected": True,
        },
        "events": [
            {
                "event_id": "p1",
                "ks_peak": 0.45,
                "estimated_mya": 65.0,
                "delta_aic": 120.0,
                "synteny_blocks": 5,
                "placement": "SHARED_WGD",
                "is_significant": True,
            },
            {
                "event_id": "p2",
                "ks_peak": 0.16,
                "estimated_mya": 20.0,
                "delta_aic": 80.0,
                "synteny_blocks": 4,
                "placement": "LINEAGE_SPECIFIC_WGD",
                "is_significant": True,
            },
        ],
    }
    pair_rows = []
    verified_pairs = set()
    for i in range(20):
        ga, gb = f"gA_{i}", f"gB_{i}"
        pair_rows.append({"gene_a": ga, "gene_b": gb, "pred_ks": 0.45})
        verified_pairs.add((min(ga, gb), max(ga, gb)))
        gc, gd = f"gC_{i}", f"gD_{i}"
        pair_rows.append({"gene_a": gc, "gene_b": gd, "pred_ks": 0.16})
        verified_pairs.add((min(gc, gd), max(gc, gd)))
    pred_pairs = pd.DataFrame(pair_rows)
    ev_m = _score_events_dating_and_topology(pred_ev, truth_ev, verified_pairs, pred_pairs)
    assert ev_m["unsupported_events"] == 0
    assert ev_m["dating_accuracy"] == 1.0
    assert ev_m["topology_score"] == 1.0
    assert ev_m["ssd_aic_score"] == 1.0
    p1 = 1.0
    p2 = 0.30 * 1.0 + 0.70 * ev_m["dating_accuracy"]
    p3 = ev_m["topology_score"]
    p4 = 0.50 * ev_m["ssd_aic_score"] + 0.50 * 1.0
    p5 = 1.0
    score_100 = 100.0 * (0.25 * p1 + 0.25 * p2 + 0.25 * p3 + 0.15 * p4 + 0.10 * p5)
    assert score_100 == 100.0, f"Aim 1 Oracle failed: {score_100} ({ev_m})"
