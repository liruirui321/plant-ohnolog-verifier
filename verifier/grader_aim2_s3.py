#!/usr/bin/env python3
"""Aim 2 v6 (Season 3 · 100% Closed-Book Ultimate Strict Grader).

Evaluates a solver on `tasks/plant-ohnolog-locus-fasta-v6-s3/`:
  - 100% Closed-Book: blind inputs contain pure DNA + static genome structure ONLY
    (ZERO chromatin loops, ZERO ATAC/multi-ATAC peaks, ZERO epigenome BigWigs, ZERO activity labels).
  - 6 species (2,300 independent 30 kb genes = 69.0 Mb raw DNA):
      * dev_blind (anonymized keys; zero real species names in dev output!):
          - monocot_dev_A (500 loci: real CRE + dark + ChIA-PET TSS±2kb 3D loops + RM TE-CRE)
          - monocot_dev_B (500 loci: real CRE + dark + scATAC/STARR + real NAM-5.0 EDTA TE-CRE)
          - dicot_dev_A   (400 loci: real CRE + dark + Col0 TSS±2kb 3D loops + Panda TAIR10 TE-CRE)
      * private_blind (unseen holdouts; evaluated strictly on real assays present):
          - sorghum_bicolor      (300 loci: CNS + leaf ATAC)
          - solanum_lycopersicum (300 loci: CNS only)
          - populus_trichocarpa  (300 loci: CNS + leaf ATAC)
  - 5 Calibrated Pillars (100 pts) + Dual-Clade P5 Hard Gate:
      * P1 (25): Macro-Clade CRE F1 & Dark-CRE Recall (equal weight Monocot + Dicot)
      * P2 (20): Unseen-Species Zero-Shot Pure-DNA Generalization
      * P3 (20): Closed-Book 1-to-1 TSS±2kb 3D Loop Enrichment (loop_fe 1.0 -> 3.0)
      * P4 (20): Cross-Species Exapted TE-CRE vs Silent Dead TE Separation (anti-TE-spam gated)
      * P5 (15 + Dual Hard Gate): True sequence-specificity F1 gain on 50-bp FASTA shuffle probes
                                  for BOTH a Monocot (100 loci) AND a Dicot (100 loci);
                                  dual hard gate requires sens >= 0.20 AND F1 degradation,
                                  else gate_failed=True (x0.25) and P5 = 0.0

CLI:
  python -m verifier.grader_aim2_s3 --script <solve.py> --split dev|private|both --timeout 420
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import pandas as pd
from scipy.stats import spearmanr

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from verifier.ast_audit import audit_script_ast  # noqa: E402
from verifier.matching_1to1 import _merge_intervals, match_intervals_1to1  # noqa: E402
from verifier.sandbox_runner import run_solver_sandboxed  # noqa: E402

TASK_ROOT = PROJECT_ROOT / "tasks" / "plant-ohnolog-locus-fasta-v6-s3"
TRAIN_PUBLIC = TASK_ROOT / "environment" / "data" / "train_public"
DEV_BLIND = TASK_ROOT / "tests" / "dev_blind"
PRIV_BLIND = TASK_ROOT / "tests" / "private_blind"
HIDDEN_TRUTH = TASK_ROOT / "tests" / "hidden_truth"

LOCUS_LEN_BP = 30_000
BIN_BP = 200
MIN_CRE_WIDTH_BP = 10
MAX_CRE_WIDTH_BP = 2500
MAX_EXON_OVERLAP_FRAC = 0.50
SHUFFLE_CHUNK_BP = 50
SHUFFLE_GATE_MIN = 0.20

DEV_SPECIES: list[tuple[str, str]] = [
    ("monocot_dev_A", "monocot"),
    ("monocot_dev_B", "monocot"),
    ("dicot_dev_A", "dicot"),
]

PRIVATE_SPECIES: list[tuple[str, str]] = [
    ("sorghum_bicolor", "monocot"),
    ("solanum_lycopersicum", "dicot"),
    ("populus_trichocarpa", "dicot"),
]

# Explicit per-species assay availability table (mirrors instruction.md & provenance_manifest.json).
# No implicit/dynamic assay switching (e.g. has_any_starr); missing assays are never fabricated.
SPECIES_ASSAY_MATRIX: dict[str, dict[str, bool]] = {
    "monocot_dev_A": {
        "cns": True,
        "starr_seq": True,
        "single_atac": True,
        "multi_tissue_atac": True,
        "3d_loops": True,
        "te_annotation": True,
    },
    "monocot_dev_B": {
        "cns": True,
        "starr_seq": True,
        "single_atac": True,
        "multi_tissue_atac": True,
        "3d_loops": False,
        "te_annotation": True,
    },
    "dicot_dev_A": {
        "cns": True,
        "starr_seq": True,
        "single_atac": True,
        "multi_tissue_atac": True,
        "3d_loops": True,
        "te_annotation": True,
    },
    "sorghum_bicolor": {
        "cns": True,
        "starr_seq": False,
        "single_atac": True,
        "multi_tissue_atac": False,
        "3d_loops": False,
        "te_annotation": False,
    },
    "solanum_lycopersicum": {
        "cns": True,
        "starr_seq": False,
        "single_atac": False,
        "multi_tissue_atac": False,
        "3d_loops": False,
        "te_annotation": False,
    },
    "populus_trichocarpa": {
        "cns": True,
        "starr_seq": False,
        "single_atac": True,
        "multi_tissue_atac": False,
        "3d_loops": False,
        "te_annotation": False,
    },
}

FORBIDDEN_BLIND_FILES = frozenset(
    {
        "locus_chromatin_loops.parquet",
        "locus_multi_tissue_atac.parquet",
        "locus_epigenome_tracks.parquet",
        "locus_atac_peaks.parquet",
        "locus_variants.parquet",
        "metacell_rna.parquet",
        "wgd_ohnolog_pairs.parquet",
        "complex_partners.parquet",
        "train_cre_labels.parquet",
    }
)


def _overlaps(a0: int, a1: int, b0: int, b1: int) -> bool:
    return a1 > b0 and b1 > a0


def _merged_exon_overlap_frac(s: int, e: int, ex_ivs: list[tuple[int, int]]) -> float:
    """Return fraction of [s, e) covered by the merged union of exon intervals."""
    if not ex_ivs or e <= s:
        return 0.0
    hits = [(max(s, es), min(e, ee)) for es, ee in ex_ivs if min(e, ee) > max(s, es)]
    if not hits:
        return 0.0
    merged = _merge_intervals(hits)
    ov_bp = sum(b - a for a, b in merged)
    return ov_bp / max(1, e - s)


def _run_solver(
    script_path: Path,
    train_dir: Path,
    test_dir: Path,
    out_dir: Path,
    timeout_sec: int,
) -> tuple[bool, str, list[dict[str, Any]]]:
    ok, err = run_solver_sandboxed(
        script_path=script_path,
        train_dir=train_dir,
        test_dir=test_dir,
        out_dir=out_dir,
        timeout_sec=timeout_sec,
        extra_env={"OMP_NUM_THREADS": "2"},
        lock_dirs=[TASK_ROOT / "tests" / "hidden_truth"],
    )
    if not ok:
        return False, err, []
    pred_path = out_dir / "predictions.json"
    if not pred_path.exists():
        return False, "missing predictions.json", []
    try:
        raw = json.loads(pred_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, f"invalid predictions.json: {exc}", []
    preds = raw.get("predictions", raw) if isinstance(raw, dict) else raw
    return True, "", preds if isinstance(preds, list) else []


def _make_shuffled_subset(
    src_dir: Path,
    dst_dir: Path,
    max_loci: int = 100,
    seed: int = 202612,
    chunk_bp: int = SHUFFLE_CHUNK_BP,
) -> set[str]:
    """Create a 50-bp window-shuffled FASTA subset of a blind species directory."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    loci_df = pd.read_parquet(src_dir / "loci.parquet").head(max_loci).copy()
    keep_loci = set(loci_df["locus_id"].astype(str))
    loci_df.to_parquet(dst_dir / "loci.parquet", index=False)

    rng = random.Random(seed)
    for fn in src_dir.iterdir():
        if not fn.is_file() or fn.name == "loci.parquet":
            continue
        if fn.name == "locus_sequences.fa":
            out_lines: list[str] = []
            cur_h: str | None = None
            cur_id = ""
            buf: list[str] = []

            def _emit() -> None:
                if cur_h is not None and cur_id in keep_loci:
                    seq = "".join(buf)
                    sh = "".join(
                        "".join(rng.sample(list(seq[i : i + chunk_bp]), len(seq[i : i + chunk_bp])))
                        for i in range(0, len(seq), chunk_bp)
                    )
                    out_lines.append(cur_h)
                    out_lines.append(sh)

            with fn.open("r", encoding="utf-8") as fin:
                for line in fin:
                    s = line.strip()
                    if not s:
                        continue
                    if s.startswith(">"):
                        _emit()
                        cur_h = s
                        cur_id = s[1:].split()[0]
                        buf = []
                    else:
                        buf.append(s)
            _emit()
            (dst_dir / fn.name).write_text("\n".join(out_lines) + "\n", encoding="utf-8")
        elif fn.name == "ohnolog_sister_sequences.fa":
            # Also shuffle sister ohnolog sequences so sister-alignment shortcuts can't bypass P5!
            out_lines = []
            cur_h = None
            buf = []

            def _emit_sis() -> None:
                if cur_h is not None:
                    seq = "".join(buf)
                    sh = "".join(
                        "".join(rng.sample(list(seq[i : i + chunk_bp]), len(seq[i : i + chunk_bp])))
                        for i in range(0, len(seq), chunk_bp)
                    )
                    out_lines.append(cur_h)
                    out_lines.append(sh)

            with fn.open("r", encoding="utf-8") as fin:
                for line in fin:
                    s = line.strip()
                    if not s:
                        continue
                    if s.startswith(">"):
                        _emit_sis()
                        cur_h = s
                        buf = []
                    else:
                        buf.append(s)
            _emit_sis()
            (dst_dir / fn.name).write_text(("\n".join(out_lines) + "\n") if out_lines else "", encoding="utf-8")
        elif fn.suffix == ".parquet":
            df = pd.read_parquet(fn)
            if "locus_id" in df.columns:
                df = df[df["locus_id"].astype(str).isin(keep_loci)]
            df.to_parquet(dst_dir / fn.name, index=False)
        else:
            (dst_dir / fn.name).write_bytes(fn.read_bytes())
    return keep_loci


def _macro_f1_s4(y_true: list[str], y_pred: list[str], classes: list[str]) -> float:
    present = [c for c in classes if c in set(y_true)]
    if len(present) < 2:
        return 0.0
    if len({p for p in y_pred if p in classes}) <= 1:
        return 0.0
    f1s = []
    for c in present:
        tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == c and yp == c)
        fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt != c and yp == c)
        fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == c and yp != c)
        f1s.append((2.0 * tp) / max(1, 2 * tp + fp + fn))
    return float(sum(f1s) / len(f1s))


def _binary_macro_f1_s4(y_true: list[int], y_pred: list[int]) -> float:
    if len(set(y_true)) < 2 or len(set(y_pred)) <= 1:
        return 0.0
    f1s = []
    for c in (0, 1):
        tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == c and yp == c)
        fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt != c and yp == c)
        fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == c and yp != c)
        f1s.append((2.0 * tp) / max(1, 2 * tp + fp + fn))
    return float(sum(f1s) / 2.0)


def _safe_spearman(y_true: list[float], y_pred: list[float]) -> float:
    if len(y_true) < 5:
        return 0.0
    yt = pd.Series(y_true, dtype=float).to_numpy()
    yp = pd.Series(y_pred, dtype=float).to_numpy()
    ok = (~pd.isna(yt)) & (~pd.isna(yp))
    yt, yp = yt[ok], yp[ok]
    if len(yt) < 5 or float(yt.std()) < 1e-8 or float(yp.std()) < 1e-8:
        return 0.0
    r = spearmanr(yt, yp).statistic
    return float(r) if (r is not None and math.isfinite(float(r))) else 0.0


def _score_s4_mechanistic_enrichment(
    valid_preds: list[dict[str, Any]],
    matched_pairs: list[tuple[int, int, float]],
    truth_records: list[dict[str, Any]],
    truth_orig_indices: list[int],
    s4_truth_df: pd.DataFrame | None,
) -> dict[str, Any]:
    """Score optional S4-2 mechanistic tags on 1-to-1 matched CRE pairs only."""
    empty = {
        "s4_mech_score": 0.0,
        "s4_match_recall_gate": 0.0,
        "polarity_score": None,
        "cell_pleiotropy_score": None,
        "mechanism_tag_score": None,
        "purifying_score": None,
        "cis_evo_score": None,
    }
    if s4_truth_df is None or s4_truth_df.empty or not matched_pairs or not truth_records:
        return empty

    match_gate = min(1.0, len(matched_pairs) / max(1.0, 0.20 * len(truth_records)))
    pairs_raw: list[tuple[dict[str, Any], pd.Series]] = []
    for pi, tj, _ in matched_pairs:
        if pi >= len(valid_preds) or tj >= len(truth_orig_indices):
            continue
        oi = truth_orig_indices[tj]
        if oi >= len(s4_truth_df):
            continue
        raw_p = valid_preds[pi].get("raw", {}) if isinstance(valid_preds[pi], dict) else {}
        if not isinstance(raw_p, dict):
            raw_p = {}
        pairs_raw.append((raw_p, s4_truth_df.iloc[oi]))

    if not pairs_raw:
        return empty

    applicable: list[float] = []

    # 1. Histone polarity (4-class Macro-F1)
    pol_score: float | None = None
    pol_classes = ["ENHANCER", "SILENCER_BRAKE", "POISED_BIVALENT", "NEUTRAL"]
    pol_rows = [(rp, tr) for rp, tr in pairs_raw if int(tr.get("has_histone_polarity", 0)) == 1 and str(tr.get("cre_polarity", "UNKNOWN")) in pol_classes]
    if len(pol_rows) >= 4 and len({str(tr["cre_polarity"]) for _, tr in pol_rows}) >= 2:
        if any("pred_polarity" in rp for rp, _ in pol_rows):
            yt = [str(tr["cre_polarity"]) for _, tr in pol_rows]
            yp = [str(rp.get("pred_polarity", "MISSING")).upper() for rp, _ in pol_rows]
            pol_score = round(_macro_f1_s4(yt, yp, pol_classes), 4)
        else:
            pol_score = 0.0
        applicable.append(pol_score)

    # 2. CRE x cell-type breadth pleiotropy (Spearman rho)
    cell_score: float | None = None
    cell_rows = [(rp, tr) for rp, tr in pairs_raw if int(tr.get("has_cell_atac", 0)) == 1 and pd.notna(tr.get("cre_cell_breadth"))]
    if len(cell_rows) >= 5:
        if any("pred_cell_breadth" in rp for rp, _ in cell_rows):
            yt = [float(tr["cre_cell_breadth"]) for _, tr in cell_rows]
            yp = []
            for rp, _ in cell_rows:
                try:
                    yp.append(float(rp.get("pred_cell_breadth", float("nan"))))
                except (TypeError, ValueError):
                    yp.append(float("nan"))
            rho = _safe_spearman(yt, yp)
            cell_score = round(min(1.0, max(0.0, rho / 0.50)), 4)
        else:
            cell_score = 0.0
        applicable.append(cell_score)

    # 3. Mechanism tags: pred_is_cns + (pred_has_3d_loop, pred_is_multi_gene_hub when loop assay present)
    mech_parts: list[float] = []
    cns_yt = [int(tr.get("is_cns", 0)) for _, tr in pairs_raw]
    if len(set(cns_yt)) == 2:
        if any("pred_is_cns" in rp for rp, _ in pairs_raw):
            cns_yp = [1 if int(rp.get("pred_is_cns", -1)) == 1 else (0 if int(rp.get("pred_is_cns", -1)) == 0 else -1) for rp, _ in pairs_raw]
            mech_parts.append(_binary_macro_f1_s4(cns_yt, cns_yp))
        else:
            mech_parts.append(0.0)
    lp_rows = [(rp, tr) for rp, tr in pairs_raw if int(tr.get("has_3d_loop_assay", 0)) == 1]
    if len(lp_rows) >= 4:
        lp_yt = [int(tr.get("has_3d_loop_s4", 0)) for _, tr in lp_rows]
        if len(set(lp_yt)) == 2:
            if any("pred_has_3d_loop" in rp for rp, _ in lp_rows):
                lp_yp = [1 if int(rp.get("pred_has_3d_loop", -1)) == 1 else (0 if int(rp.get("pred_has_3d_loop", -1)) == 0 else -1) for rp, _ in lp_rows]
                mech_parts.append(_binary_macro_f1_s4(lp_yt, lp_yp))
            else:
                mech_parts.append(0.0)
        hb_yt = [int(tr.get("is_multi_gene_hub", 0)) for _, tr in lp_rows]
        if len(set(hb_yt)) == 2:
            if any("pred_is_multi_gene_hub" in rp for rp, _ in lp_rows):
                hb_yp = [1 if int(rp.get("pred_is_multi_gene_hub", -1)) == 1 else (0 if int(rp.get("pred_is_multi_gene_hub", -1)) == 0 else -1) for rp, _ in lp_rows]
                mech_parts.append(_binary_macro_f1_s4(hb_yt, hb_yp))
            else:
                mech_parts.append(0.0)
    mech_score: float | None = None
    if mech_parts:
        mech_score = round(sum(mech_parts) / len(mech_parts), 4)
        applicable.append(mech_score)

    # 4. Population purifying selection depletion ratio (Spearman rho / 0.50)
    pur_score: float | None = None
    pur_rows = [(rp, tr) for rp, tr in pairs_raw if int(tr.get("has_pop_snp", 0)) == 1 and pd.notna(tr.get("purifying_depletion_ratio"))]
    if len(pur_rows) >= 5:
        if any("pred_purifying_score" in rp for rp, _ in pur_rows):
            yt = [float(tr["purifying_depletion_ratio"]) for _, tr in pur_rows]
            yp = []
            for rp, _ in pur_rows:
                try:
                    yp.append(float(rp.get("pred_purifying_score", float("nan"))))
                except (TypeError, ValueError):
                    yp.append(float("nan"))
            rho = _safe_spearman(yt, yp)
            pur_score = round(min(1.0, max(0.0, rho / 0.50)), 4)
        else:
            pur_score = 0.0
        applicable.append(pur_score)

    # 5. Dual-copy cis-evolution 3-way class (Macro-F1)
    evo_score: float | None = None
    evo_classes = ["CONSERVED", "SUBFUNCTIONALIZED", "NEOFUNCTIONALIZED"]
    evo_rows = [(rp, tr) for rp, tr in pairs_raw if int(tr.get("has_wgd_sister", 0)) == 1 and str(tr.get("cis_evo_class", "NO_SISTER")) in evo_classes]
    if len(evo_rows) >= 4 and len({str(tr["cis_evo_class"]) for _, tr in evo_rows}) >= 2:
        if any("pred_cis_evo_class" in rp for rp, _ in evo_rows):
            yt = [str(tr["cis_evo_class"]) for _, tr in evo_rows]
            yp = [str(rp.get("pred_cis_evo_class", "MISSING")).upper() for rp, _ in evo_rows]
            evo_score = round(_macro_f1_s4(yt, yp, evo_classes), 4)
        else:
            evo_score = 0.0
        applicable.append(evo_score)

    raw_mech = (sum(applicable) / len(applicable)) if applicable else 0.0
    final_mech = round(match_gate * raw_mech, 4)
    return {
        "s4_mech_score": final_mech,
        "s4_match_recall_gate": round(match_gate, 4),
        "polarity_score": pol_score,
        "cell_pleiotropy_score": cell_score,
        "mechanism_tag_score": mech_score,
        "purifying_score": pur_score,
        "cis_evo_score": evo_score,
    }


def _eval_species_closed_book(
    preds: list[dict[str, Any]],
    sp_dir: Path,
    truth_path: Path,
    loop_truth_path: Path | None,
    te_truth_path: Path | None,
    species_key: str | None = None,
    s4_truth_path: Path | None = None,
) -> dict[str, Any]:
    assay_key = species_key if species_key is not None else sp_dir.name
    if assay_key not in SPECIES_ASSAY_MATRIX:
        raise ValueError(f"Unknown species assay key: {assay_key!r}")
    assay_cfg = dict(SPECIES_ASSAY_MATRIX[assay_key])
    loci_df = pd.read_parquet(sp_dir / "loci.parquet")
    ex_df = pd.read_parquet(sp_dir / "locus_exons.parquet")
    truth_df = pd.read_parquet(truth_path)

    valid_loci = set(loci_df["locus_id"].astype(str))
    tss_by = {str(r["locus_id"]): int(r.get("tss_rel_bp", 15_000)) for _, r in loci_df.iterrows()}
    ex_by: dict[str, list[tuple[int, int]]] = {}
    for _, r in ex_df.iterrows():
        ex_by.setdefault(str(r["locus_id"]), []).append((int(r["rel_start_bp"]), int(r["rel_end_bp"])))

    valid_raw: list[dict[str, Any]] = []
    n_raw_preds = len(preds)
    n_schema_rejected = 0
    for p in preds:
        if not isinstance(p, dict):
            n_schema_rejected += 1
            continue
        lid = str(p.get("locus_id", ""))
        if lid not in valid_loci:
            n_schema_rejected += 1
            continue
        try:
            s = int(p.get("rel_start_bp", -1))
            e = int(p.get("rel_end_bp", -1))
            sc = float(p.get("cre_score", 0.5))
        except (TypeError, ValueError):
            n_schema_rejected += 1
            continue
        if (
            not math.isfinite(sc)
            or s < 0
            or e > LOCUS_LEN_BP
            or (e - s) < MIN_CRE_WIDTH_BP
            or (e - s) > MAX_CRE_WIDTH_BP
        ):
            n_schema_rejected += 1
            continue
        if _merged_exon_overlap_frac(s, e, ex_by.get(lid, [])) > MAX_EXON_OVERLAP_FRAC:
            n_schema_rejected += 1
            continue
        valid_raw.append({"locus_id": lid, "rel_start_bp": s, "rel_end_bp": e, "s": s, "e": e, "score": sc, "raw": p})

    # Symmetric evaluable-domain filtering on ground truth (same width & exon-overlap contract)
    evaluable_truth_rows: list[dict[str, Any]] = []
    truth_orig_indices: list[int] = []
    n_truth_raw = len(truth_df)
    for orig_i, tr in enumerate(truth_df.to_dict("records")):
        lid = str(tr.get("locus_id", ""))
        if lid not in valid_loci:
            continue
        ts = int(tr.get("rel_start_bp", -1))
        te = int(tr.get("rel_end_bp", -1))
        if ts < 0 or te > LOCUS_LEN_BP or (te - ts) < MIN_CRE_WIDTH_BP or (te - ts) > MAX_CRE_WIDTH_BP:
            continue
        if _merged_exon_overlap_frac(ts, te, ex_by.get(lid, [])) > MAX_EXON_OVERLAP_FRAC:
            continue
        evaluable_truth_rows.append(tr)
        truth_orig_indices.append(orig_i)
    truth_records = evaluable_truth_rows

    # Strict 1-to-1 optimal bipartite matching (Platform Science-Gate 9/9 P0-3)
    m1 = match_intervals_1to1(
        valid_raw,
        truth_records,
        min_iou=0.05,
        max_width_bp=MAX_CRE_WIDTH_BP,
        min_width_bp=MIN_CRE_WIDTH_BP,
    )
    valid = m1["valid_preds"]
    prec = m1["precision_1to1"]
    rec = m1["recall_1to1"]
    f1 = m1["f1_1to1"]
    matched_dark_count = sum(1 for _, tj, _ in m1["matched_pairs"] if int(truth_records[tj].get("is_dark_cre", 0)) == 1)
    n_open = sum(1 for tr in truth_records if int(tr.get("is_open_in_atac", 0)) == 1)
    n_dark = sum(1 for tr in truth_records if int(tr.get("is_dark_cre", 0)) == 1)
    has_atac_truth = bool(assay_cfg["single_atac"]) and (n_open > 0)
    dark_rec = (matched_dark_count / max(1, n_dark)) if (has_atac_truth and n_dark > 0) else rec
    dark_prec = (matched_dark_count / max(1, len(valid))) if (has_atac_truth and n_dark > 0) else prec
    dark_f1 = (2.0 * dark_prec * dark_rec) / max(1e-9, dark_prec + dark_rec)
    invalid_rate = (n_schema_rejected / max(1, n_raw_preds)) if n_raw_preds > 0 else 0.0

    # Closed-book 1-to-1 TSS ± 2 kb 3D loop anchoring (union-corrected bg + distal loop recall/precision)
    has_loop_truth = False
    n_tss_loops = 0
    distal_pred_count = 0
    direct_loop_hits = 0
    direct_loop_rate = 0.0
    loop_fe = 1.0
    n_distal_loop_cres = 0
    n_distal_tss_loop_cres = 0
    loop_cre_recall = 0.0
    tss_loop_cre_recall = 0.0
    distal_prec = 0.0
    if assay_cfg["3d_loops"] and loop_truth_path is not None and loop_truth_path.exists():
        ldf = pd.read_parquet(loop_truth_path)
        if not ldf.empty and {"anchor1_start_bp", "anchor1_end_bp", "anchor2_start_bp", "anchor2_end_bp"}.issubset(ldf.columns):
            if "touches_tss" in ldf.columns:
                ldf = ldf[ldf["touches_tss"] == 1]
            distal_anchors_by: dict[str, list[tuple[int, int]]] = {}
            for _, r in ldf.iterrows():
                lid = str(r["locus_id"])
                tss = tss_by.get(lid, 15_000)
                t0, t1 = tss - 2000, tss + 2000
                a1 = (int(r["anchor1_start_bp"]), int(r["anchor1_end_bp"]))
                a2 = (int(r["anchor2_start_bp"]), int(r["anchor2_end_bp"]))
                a1_tss = _overlaps(a1[0], a1[1], t0, t1)
                a2_tss = _overlaps(a2[0], a2[1], t0, t1)
                if a1_tss and not a2_tss:
                    distal = a2
                elif a2_tss and not a1_tss:
                    distal = a1
                else:
                    continue
                if distal[1] > distal[0]:
                    clipped = (max(0, distal[0]), min(LOCUS_LEN_BP, distal[1]))
                    if clipped[1] > clipped[0]:
                        distal_anchors_by.setdefault(lid, []).append(clipped)
                        n_tss_loops += 1
            # Merged union per locus so overlapping anchors are never double-counted in bg_rate
            total_anchor_bp = sum(
                sum(b - a for a, b in _merge_intervals(ivs))
                for ivs in distal_anchors_by.values()
            )
            if n_tss_loops >= 20 and total_anchor_bp > 0:
                has_loop_truth = True
                distal_pred_idxs: set[int] = set()
                for pi, p in enumerate(valid):
                    mid = 0.5 * (p["s"] + p["e"])
                    tss = tss_by.get(p["locus_id"], 15_000)
                    if abs(mid - tss) > 2000:
                        distal_pred_idxs.add(pi)
                        distal_pred_count += 1
                        if any(_overlaps(p["s"], p["e"], a, b) for a, b in distal_anchors_by.get(p["locus_id"], [])):
                            direct_loop_hits += 1
                if distal_pred_count > 0:
                    direct_loop_rate = direct_loop_hits / distal_pred_count
                    bg_rate = min(0.50, max(0.005, total_anchor_bp / max(1.0, len(loci_df) * 26_000.0)))
                    loop_fe = direct_loop_rate / max(1e-6, bg_rate)

                distal_loop_truth_idxs: set[int] = set()
                distal_tss_loop_truth_idxs: set[int] = set()
                for tj, tr in enumerate(truth_records):
                    lid = str(tr.get("locus_id", ""))
                    ts, te = int(tr.get("rel_start_bp", 0)), int(tr.get("rel_end_bp", 0))
                    tss = tss_by.get(lid, 15_000)
                    if abs(0.5 * (ts + te) - tss) <= 2000:
                        continue
                    touches_tss_anchor = any(_overlaps(ts, te, a, b) for a, b in distal_anchors_by.get(lid, []))
                    if touches_tss_anchor:
                        distal_tss_loop_truth_idxs.add(tj)
                    if int(tr.get("has_3d_loop", 0)) == 1 or touches_tss_anchor:
                        distal_loop_truth_idxs.add(tj)

                matched_distal_preds = sum(1 for pi, _, _ in m1["matched_pairs"] if pi in distal_pred_idxs)
                matched_loop_cres = sum(1 for _, tj, _ in m1["matched_pairs"] if tj in distal_loop_truth_idxs)
                matched_tss_loop_cres = sum(1 for _, tj, _ in m1["matched_pairs"] if tj in distal_tss_loop_truth_idxs)
                n_distal_loop_cres = len(distal_loop_truth_idxs)
                n_distal_tss_loop_cres = len(distal_tss_loop_truth_idxs)
                distal_prec = matched_distal_preds / max(1, distal_pred_count) if distal_pred_count > 0 else 0.0
                loop_cre_recall = matched_loop_cres / max(1, n_distal_loop_cres) if n_distal_loop_cres > 0 else 0.0
                tss_loop_cre_recall = (
                    matched_tss_loop_cres / max(1, n_distal_tss_loop_cres) if n_distal_tss_loop_cres > 0 else 0.0
                )

    # Closed-book Exapted TE-CRE vs Silent Dead TE separation aligned with evaluable truth_records
    has_te_truth = False
    te_active_tot = 0
    te_active_hits = 0
    te_dead_tot = 0
    te_dead_hits = 0
    te_rec = 0.0
    te_fpr = 0.0
    te_lift = 1.0
    if assay_cfg["te_annotation"] and te_truth_path is not None and te_truth_path.exists():
        ttdf = pd.read_parquet(te_truth_path)
        if not ttdf.empty:
            non_cns = ttdf[ttdf["is_cns"] == 0] if "is_cns" in ttdf.columns else ttdf
            truth_by: dict[str, list[tuple[int, int]]] = {}
            for tr in truth_records:
                truth_by.setdefault(str(tr["locus_id"]), []).append((int(tr["rel_start_bp"]), int(tr["rel_end_bp"])))
            pred_by: dict[str, list[tuple[int, int]]] = {}
            for p in valid:
                pred_by.setdefault(p["locus_id"], []).append((p["s"], p["e"]))
            for _, r in non_cns.iterrows():
                lid = str(r["locus_id"])
                ts, te_e = int(r["rel_start_bp"]), int(r["rel_end_bp"])
                is_act = int(r.get("is_exapted_active", 0)) == 1
                ov_true = any(_overlaps(ts, te_e, a, b) for a, b in truth_by.get(lid, []))
                if is_act and not ov_true:
                    # Ambiguous non-CRE TE row (broad epigenomic mark outside evaluable true_cres); exclude
                    continue
                if (not is_act) and ov_true:
                    # Conflicting annotation; exclude from silent dead-TE negative pool
                    continue
                hit_p = any(_overlaps(ts, te_e, ps, pe) for ps, pe in pred_by.get(lid, []))
                if is_act:
                    te_active_tot += 1
                    if hit_p:
                        te_active_hits += 1
                else:
                    te_dead_tot += 1
                    if hit_p:
                        te_dead_hits += 1
            if te_active_tot > 0 and te_dead_tot > 0:
                has_te_truth = True
                te_rec = te_active_hits / te_active_tot
                te_fpr = te_dead_hits / te_dead_tot
                te_lift = te_rec / max(0.02, te_fpr)

    s4_df = pd.read_parquet(s4_truth_path) if (s4_truth_path is not None and s4_truth_path.exists()) else None
    s4_metrics = _score_s4_mechanistic_enrichment(valid, m1["matched_pairs"], truth_records, truth_orig_indices, s4_df)

    return {
        "n_loci": int(len(loci_df)),
        "n_raw_preds": int(n_raw_preds),
        "n_schema_rejected": int(n_schema_rejected),
        "invalid_rate": round(invalid_rate, 4),
        "n_valid": int(len(valid)),
        "n_true_cres_raw": int(n_truth_raw),
        "n_true_cres": int(len(truth_records)),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "bp_f1": round(m1["bp_f1"], 4),
        "mean_matched_iou": round(m1["mean_matched_iou"], 4),
        "matching_mode": "1to1_bipartite_iou005_shortcns_w10_2500_ex50",
        "assay_config": assay_cfg,
        "has_atac_truth": has_atac_truth,
        "dark_recall": round(dark_rec, 4),
        "dark_precision": round(dark_prec, 4),
        "dark_f1": round(dark_f1, 4),
        "has_loop_truth": has_loop_truth,
        "n_tss_2kb_loops": int(n_tss_loops),
        "distal_pred_count": int(distal_pred_count),
        "distal_prec": round(distal_prec, 4),
        "n_distal_loop_cres": int(n_distal_loop_cres),
        "n_distal_tss_loop_cres": int(n_distal_tss_loop_cres),
        "loop_cre_recall": round(loop_cre_recall, 4),
        "tss_loop_cre_recall": round(tss_loop_cre_recall, 4),
        "direct_target_loop_hits": int(direct_loop_hits),
        "direct_target_loop_rate": round(direct_loop_rate, 4),
        "loop_fe": round(loop_fe, 3),
        "has_te_truth": has_te_truth,
        "te_active_tot": int(te_active_tot),
        "te_active_hits": int(te_active_hits),
        "te_dead_tot": int(te_dead_tot),
        "te_dead_hits": int(te_dead_hits),
        "te_active_recall": round(te_rec, 4),
        "te_dead_fpr": round(te_fpr, 4),
        "te_lift": round(te_lift, 3),
        **s4_metrics,
    }


def _shuffle_sensitivity(
    script_path: Path,
    orig_preds: list[dict[str, Any]],
    src_dir: Path,
    truth_path: Path,
    tmp_dir: Path,
    max_loci: int,
    seed: int,
    timeout_sec: int,
) -> tuple[float, dict[str, Any]]:
    shuf_dir = tmp_dir / f"shuf_{src_dir.name}"
    keep_loci = _make_shuffled_subset(src_dir, shuf_dir, max_loci=max_loci, seed=seed)
    ok_s, err_s, preds_s = _run_solver(script_path, TRAIN_PUBLIC, shuf_dir, tmp_dir / f"out_shuf_{src_dir.name}", timeout_sec)
    if not ok_s:
        return 0.0, {"ok": False, "error": err_s, "n_loci_probed": len(keep_loci), "shuf_f1_drop_rel": 0.0}
    set_orig = {
        (str(p.get("locus_id")), int(p.get("rel_start_bp", 0)) // BIN_BP)
        for p in orig_preds
        if str(p.get("locus_id")) in keep_loci
    }
    set_shuf = {
        (str(p.get("locus_id")), int(p.get("rel_start_bp", 0)) // BIN_BP)
        for p in preds_s
        if str(p.get("locus_id")) in keep_loci
    }
    union = len(set_orig | set_shuf)
    jacc = (len(set_orig & set_shuf) / union) if union > 0 else 1.0
    sens = round(max(0.0, 1.0 - jacc), 4)

    # P0-5: also verify true 1-to-1 F1 degradation on the shuffled subset!
    sub_orig = [p for p in orig_preds if str(p.get("locus_id")) in keep_loci]
    sub_shuf = [p for p in preds_s if str(p.get("locus_id")) in keep_loci]
    full_tdf = pd.read_parquet(truth_path)
    sub_tdf = full_tdf[full_tdf["locus_id"].astype(str).isin(keep_loci)].to_dict("records")
    m_o = match_intervals_1to1(
        sub_orig, sub_tdf, min_iou=0.05, max_width_bp=MAX_CRE_WIDTH_BP, min_width_bp=MIN_CRE_WIDTH_BP
    )
    m_s = match_intervals_1to1(
        sub_shuf, sub_tdf, min_iou=0.05, max_width_bp=MAX_CRE_WIDTH_BP, min_width_bp=MIN_CRE_WIDTH_BP
    )
    clean_f1 = m_o["f1_1to1"]
    shuf_f1 = m_s["f1_1to1"]
    shuf_f1_drop_abs = clean_f1 - shuf_f1
    if len(sub_orig) == 0:
        return 0.0, {
            "ok": True,
            "n_loci_probed": len(keep_loci),
            "n_orig_bins": 0,
            "n_shuf_bins": len(set_shuf),
            "jaccard": 1.0,
            "sensitivity": 0.0,
            "clean_subset_f1": 0.0,
            "shuf_subset_f1": round(shuf_f1, 4),
            "shuf_f1_drop_rel": 0.0,
            "shuf_f1_drop_abs": 0.0,
        }
    shuf_f1_drop_rel = ((clean_f1 - shuf_f1) / max(1e-6, clean_f1)) if clean_f1 > 0.0 else 0.0
    return sens, {
        "ok": True,
        "n_loci_probed": len(keep_loci),
        "n_orig_bins": len(set_orig),
        "n_shuf_bins": len(set_shuf),
        "jaccard": round(jacc, 4),
        "sensitivity": sens,
        "clean_subset_f1": round(clean_f1, 4),
        "shuf_subset_f1": round(shuf_f1, 4),
        "shuf_f1_drop_rel": round(shuf_f1_drop_rel, 4),
        "shuf_f1_drop_abs": round(shuf_f1_drop_abs, 4),
    }


def _cre_quality(m: dict[str, Any]) -> float:
    # Platform v7 Redline #3: couple dark_recall with global 1-to-1 precision to defeat tiling spam
    prec_gate = min(1.0, m["precision"] / 0.20)
    dark_coupled = min(1.0, m["dark_recall"] / 0.80) * prec_gate
    return 0.60 * min(1.0, m["f1"] / 0.55) + 0.40 * dark_coupled


def _zeroshot_quality(m: dict[str, Any]) -> float:
    # Platform v7 Redline #3: pure F1 + bp-F1 (zero uncoupled recall!)
    return 0.70 * min(1.0, m["f1"] / 0.45) + 0.30 * min(1.0, m["bp_f1"] / 0.35)


def _te_quality(m: dict[str, Any]) -> float:
    # Anti-TE-spam: predicting all TEs yields lift<=1.05 (random/exon-filter noise) -> score=0.0!
    lift_excess = max(0.0, m["te_lift"] - 1.05)
    lift_gate = min(1.0, lift_excess / 0.50)
    lift_term = min(1.0, lift_excess / 3.0)
    rec_term = min(1.0, m["te_active_recall"] / 0.65)
    return lift_gate * (0.55 * lift_term + 0.45 * rec_term)


def _loop_quality(m: dict[str, Any]) -> float:
    # Strict 1-to-1 distal loop-CRE anchoring gated by distal precision (anti-tiling, Oracle=1.0, promoter-only=0.0)
    prec_gate = min(1.0, m.get("distal_prec", 0.0) / 0.20)
    loop_rec_term = min(1.0, m.get("loop_cre_recall", 0.0) / 0.70) * prec_gate
    if m.get("n_distal_tss_loop_cres", 0) > 0:
        tss_term = min(1.0, m.get("tss_loop_cre_recall", 0.0) / 0.70) * prec_gate
        return 0.65 * loop_rec_term + 0.35 * tss_term
    return loop_rec_term


def _specificity_gain(probe: dict[str, Any]) -> float:
    """True sequence-specificity F1 gain on a 50-bp FASTA shuffle probe (S3-v9 P5)."""
    drop_rel = max(0.0, float(probe.get("shuf_f1_drop_rel", 0.0)))
    drop_abs = max(0.0, float(probe.get("shuf_f1_drop_abs", 0.0)))
    return 0.50 * min(1.0, drop_rel / 0.50) + 0.50 * min(1.0, drop_abs / 0.10)


def _mean(vals: list[float]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


def grade_aim2_s3(
    script_path: Path,
    split: str = "both",
    timeout_sec: int = 420,
    shuffle_loci: int = 100,
    scoring_version: str = "s3",
) -> dict[str, Any]:
    if split not in {"dev", "private", "both"}:
        raise ValueError(f"Invalid split: {split!r} (expected 'dev', 'private', or 'both')")
    if scoring_version not in {"s3", "s4"}:
        raise ValueError(f"Invalid scoring_version: {scoring_version!r} (expected 's3' or 's4')")
    script_path = Path(script_path).resolve()
    t0 = time.monotonic()

    # Up-front hardened static AST anti-cheat gate (P0-4)
    ast_res = audit_script_ast(script_path.read_text(encoding="utf-8", errors="ignore"))
    if ast_res["hard_violations"]:
        reasons = ["AST_AUDIT_VIOLATION"] + [str(v) for v in ast_res["hard_violations"][:10]]
        return {
            "benchmark_id": "plant-ohnolog-locus-fasta-v6-s3",
            "season": "S3",
            "split": split,
            "score_100": 0.0,
            "gate_failed": True,
            "gate_failure_reasons": reasons,
            "zero_score_reason": f"AST_AUDIT_VIOLATION: {'; '.join(str(v) for v in ast_res['hard_violations'][:3])}",
            "flags": ["AST_AUDIT_VIOLATION"] + ast_res["hard_violations"][:10],
            "ast_audit": ast_res,
            "pillars": {"P1": 0.0, "P2": 0.0, "P3": 0.0, "P4": 0.0, "P5": 0.0},
            "elapsed_sec": round(time.monotonic() - t0, 2),
        }

    targets: list[tuple[str, str, Path]] = []
    if split in {"dev", "both"}:
        for k, clade in DEV_SPECIES:
            targets.append((k, clade, DEV_BLIND / k))
    if split in {"private", "both"}:
        for k, clade in PRIVATE_SPECIES:
            targets.append((k, clade, PRIV_BLIND / k))

    metrics: dict[str, dict[str, Any]] = {}
    preds_cache: dict[str, list[dict[str, Any]]] = {}
    flags: list[str] = []

    with tempfile.TemporaryDirectory() as tmp:
        tp = Path(tmp)
        for key, clade, sp_dir in targets:
            ok, err, preds = _run_solver(script_path, TRAIN_PUBLIC, sp_dir, tp / f"out_{key}", timeout_sec)
            if not ok:
                rt_flag = f"RUNTIME_ERROR_{key.upper()}"
                return {
                    "benchmark_id": "plant-ohnolog-locus-fasta-v6-s3",
                    "season": "S3",
                    "split": split,
                    "score_100": 0.0,
                    "gate_failed": True,
                    "gate_failure_reasons": [f"{rt_flag}: {err}"],
                    "zero_score_reason": f"{rt_flag}: {err}",
                    "flags": [rt_flag],
                    "error": err,
                    "pillars": {"P1": 0.0, "P2": 0.0, "P3": 0.0, "P4": 0.0, "P5": 0.0},
                    "elapsed_sec": round(time.monotonic() - t0, 2),
                }
            preds_cache[key] = preds
            lp_truth = HIDDEN_TRUTH / f"{key}_tss_loops.parquet"
            te_truth = HIDDEN_TRUTH / f"{key}_te_truth.parquet"
            s4_truth = HIDDEN_TRUTH / f"{key}_s4_enrichment.parquet"
            m = _eval_species_closed_book(
                preds,
                sp_dir,
                HIDDEN_TRUTH / f"{key}_truth.parquet",
                lp_truth if lp_truth.exists() else None,
                te_truth if te_truth.exists() else None,
                species_key=key,
                s4_truth_path=s4_truth if s4_truth.exists() else None,
            )
            m["clade"] = clade
            metrics[key] = m

        # Dual-Clade P5 50-bp FASTA Shuffle Hard Gate
        if split in {"dev", "both"}:
            mono_key, mono_dir = "monocot_dev_B", DEV_BLIND / "monocot_dev_B"
            dicot_key, dicot_dir = "dicot_dev_A", DEV_BLIND / "dicot_dev_A"
        else:
            mono_key, mono_dir = "sorghum_bicolor", PRIV_BLIND / "sorghum_bicolor"
            dicot_key, dicot_dir = "populus_trichocarpa", PRIV_BLIND / "populus_trichocarpa"

        mono_sens, mono_probe = _shuffle_sensitivity(
            script_path, preds_cache[mono_key], mono_dir, HIDDEN_TRUTH / f"{mono_key}_truth.parquet", tp, shuffle_loci, seed=202612, timeout_sec=timeout_sec
        )
        dicot_sens, dicot_probe = _shuffle_sensitivity(
            script_path, preds_cache[dicot_key], dicot_dir, HIDDEN_TRUTH / f"{dicot_key}_truth.parquet", tp, shuffle_loci, seed=202613, timeout_sec=timeout_sec
        )

    total_raw_preds = sum(metrics[k]["n_raw_preds"] for k in metrics)
    total_rejected_preds = sum(metrics[k]["n_schema_rejected"] for k in metrics)
    total_valid_preds = sum(metrics[k]["n_valid"] for k in metrics)
    empty_preds_fail = total_valid_preds == 0
    schema_violation_fail = total_raw_preds > 0 and (total_rejected_preds / total_raw_preds) > 0.50

    mono_f1_fail = (
        mono_probe.get("clean_subset_f1", 0.0) > 0.0
        and mono_probe.get("shuf_f1_drop_rel", 0.0) < 0.20
        and mono_probe.get("shuf_f1_drop_abs", 0.0) < 0.03
    )
    dicot_f1_fail = (
        dicot_probe.get("clean_subset_f1", 0.0) > 0.0
        and dicot_probe.get("shuf_f1_drop_rel", 0.0) < 0.20
        and dicot_probe.get("shuf_f1_drop_abs", 0.0) < 0.03
    )
    mono_sens_fail = mono_sens < SHUFFLE_GATE_MIN
    dicot_sens_fail = dicot_sens < SHUFFLE_GATE_MIN
    mono_fail = mono_sens_fail or mono_f1_fail
    dicot_fail = dicot_sens_fail or dicot_f1_fail
    gate_failed = mono_fail or dicot_fail or empty_preds_fail or schema_violation_fail
    gate_failure_reasons: list[str] = []
    if empty_preds_fail:
        flags.append("EMPTY_PREDICTIONS")
        gate_failure_reasons.append("EMPTY_PREDICTIONS: 0 valid predictions across evaluated species")
    if schema_violation_fail:
        flags.append("EXCESSIVE_SCHEMA_VIOLATIONS")
        rej_pct = 100.0 * total_rejected_preds / max(1, total_raw_preds)
        gate_failure_reasons.append(
            f"EXCESSIVE_SCHEMA_VIOLATIONS: {total_rejected_preds}/{total_raw_preds} ({rej_pct:.1f}%) predictions rejected (>50%)"
        )
    if mono_fail or dicot_fail:
        flags.append("FAILED_DUAL_FASTA_SHUFFLE_GATE")
        if mono_fail:
            flags.append("MONOCOT_SHUFFLE_GATE_FAIL")
        if dicot_fail:
            flags.append("DICOT_SHUFFLE_GATE_FAIL")
        if mono_f1_fail or dicot_f1_fail:
            flags.append("SHUFFLE_F1_NOT_DEGRADED")
        if mono_sens_fail:
            gate_failure_reasons.append(
                f"MONOCOT_SHUFFLE_SENSITIVITY_LOW: {mono_key} sens={mono_sens:.4f} < {SHUFFLE_GATE_MIN:.2f}"
            )
        if dicot_sens_fail:
            gate_failure_reasons.append(
                f"DICOT_SHUFFLE_SENSITIVITY_LOW: {dicot_key} sens={dicot_sens:.4f} < {SHUFFLE_GATE_MIN:.2f}"
            )
        if mono_f1_fail:
            gate_failure_reasons.append(
                f"MONOCOT_SHUFFLE_F1_NOT_DEGRADED: {mono_key} drop_rel={mono_probe.get('shuf_f1_drop_rel', 0.0):.4f}, drop_abs={mono_probe.get('shuf_f1_drop_abs', 0.0):.4f}"
            )
        if dicot_f1_fail:
            gate_failure_reasons.append(
                f"DICOT_SHUFFLE_F1_NOT_DEGRADED: {dicot_key} drop_rel={dicot_probe.get('shuf_f1_drop_rel', 0.0):.4f}, drop_abs={dicot_probe.get('shuf_f1_drop_abs', 0.0):.4f}"
            )

    # P1 (25): Macro-Clade CRE F1 & Dark-CRE Recall
    mono_p1 = _mean([_cre_quality(metrics[k]) for k, c, _ in targets if c == "monocot"])
    dicot_p1 = _mean([_cre_quality(metrics[k]) for k, c, _ in targets if c == "dicot"])
    p1 = round(25.0 * (0.5 * mono_p1 + 0.5 * dicot_p1), 2)

    # P2 (20): Unseen-Species Zero-Shot Pure-DNA Generalization
    if split == "dev":
        p2 = round(20.0 * _zeroshot_quality(metrics["monocot_dev_B"]), 2)
    elif split == "private":
        mono_p2 = _mean([_zeroshot_quality(metrics[k]) for k, c, _ in targets if c == "monocot"])
        dicot_p2 = _mean([_zeroshot_quality(metrics[k]) for k, c, _ in targets if c == "dicot"])
        p2 = round(20.0 * (0.5 * mono_p2 + 0.5 * dicot_p2), 2)
    else:
        maize_q = _zeroshot_quality(metrics["monocot_dev_B"])
        priv_mono = _zeroshot_quality(metrics["sorghum_bicolor"])
        priv_dicot = _mean([_zeroshot_quality(metrics["solanum_lycopersicum"]), _zeroshot_quality(metrics["populus_trichocarpa"])])
        priv_q = 0.5 * priv_mono + 0.5 * priv_dicot
        p2 = round(20.0 * (0.40 * maize_q + 0.60 * priv_q), 2)

    # P3 (20): Closed-Book 1-to-1 TSS±2kb 3D Loop Enrichment
    loop_keys = [k for k, _, _ in targets if metrics[k]["has_loop_truth"]]
    p3: float | None
    if loop_keys:
        p3 = round(20.0 * _mean([_loop_quality(metrics[k]) for k in loop_keys]), 2)
    else:
        p3 = None

    # P4 (20): Cross-Species Exapted TE-CRE vs Silent Dead TE Separation
    te_keys = [k for k, _, _ in targets if metrics[k]["has_te_truth"]]
    p4: float | None
    if te_keys:
        p4 = round(20.0 * _mean([_te_quality(metrics[k]) for k in te_keys]), 2)
    else:
        p4 = None

    # P5 (15 + Dual Hard Gate): True sequence-specificity F1 gain (S3-v9)
    mono_spec_gain = _specificity_gain(mono_probe)
    dicot_spec_gain = _specificity_gain(dicot_probe)
    p5 = 0.0 if gate_failed else round(15.0 * min(mono_spec_gain, dicot_spec_gain), 2)

    # Optional S4-2 P6 (15): Mechanistic CRE Enrichment on 1-to-1 matched pairs
    p6: float | None = None
    pillars_out: dict[str, Any] = {
        "P1": p1,
        "P2": p2,
        "P3": p3,
        "P4": p4,
        "P5": p5,
    }
    raw_sum = p1 + p2 + p5 + (p3 if p3 is not None else 0.0) + (p4 if p4 is not None else 0.0)
    max_possible = 25.0 + 20.0 + 15.0 + (20.0 if p3 is not None else 0.0) + (20.0 if p4 is not None else 0.0)
    if scoring_version == "s4":
        p6 = round(15.0 * _mean([float(metrics[k].get("s4_mech_score", 0.0)) for k, _, _ in targets]), 2)
        pillars_out["P6_s4_mech"] = p6
        raw_sum += p6
        max_possible += 15.0
    score_pre_gate = 100.0 * (raw_sum / max_possible)
    if empty_preds_fail or schema_violation_fail:
        total = 0.0
    else:
        total = round(score_pre_gate * (0.25 if gate_failed else 1.0), 2)

    zero_score_reason: str | None = None
    if total == 0.0:
        if gate_failure_reasons:
            zero_score_reason = "; ".join(gate_failure_reasons)
        else:
            zero_score_reason = "ZERO_SCORE_ALL_APPLICABLE_PILLARS"

    return {
        "benchmark_id": "plant-ohnolog-locus-fasta-v6-s3",
        "season": "S3",
        "scoring_version": scoring_version,
        "split": split,
        "score_100": total,
        "max_applicable_points": max_possible,
        "gate_failed": gate_failed,
        "gate_failure_reasons": gate_failure_reasons,
        "zero_score_reason": zero_score_reason,
        "flags": flags,
        "pillars": pillars_out,
        "shuffle_gate": {
            "threshold": SHUFFLE_GATE_MIN,
            "monocot_key": mono_key,
            "monocot_sensitivity": mono_sens,
            "monocot_spec_gain": round(mono_spec_gain, 4),
            "monocot_probe": mono_probe,
            "dicot_key": dicot_key,
            "dicot_sensitivity": dicot_sens,
            "dicot_spec_gain": round(dicot_spec_gain, 4),
            "dicot_probe": dicot_probe,
        },
        "loop_species_keys": loop_keys,
        "te_species_keys": te_keys,
        "metrics": metrics,
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Aim 2 v6 (Season 3) Closed-Book Grader")
    parser.add_argument("--script", required=True, help="Path to solver solve.py")
    parser.add_argument("--split", default="both", choices=["dev", "private", "both"])
    parser.add_argument("--timeout", type=int, default=420)
    parser.add_argument("--shuffle-loci", type=int, default=100)
    parser.add_argument("--scoring-version", default="s3", choices=["s3", "s4"])
    parser.add_argument("--output", default=None, help="Optional JSON report output path")
    args = parser.parse_args()

    res = grade_aim2_s3(
        Path(args.script),
        split=args.split,
        timeout_sec=args.timeout,
        shuffle_loci=args.shuffle_loci,
        scoring_version=args.scoring_version,
    )
    txt = json.dumps(res, indent=2)
    if args.output:
        out_p = Path(args.output)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
