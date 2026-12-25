#!/usr/bin/env python3
"""Real Biological Output Figure Generator & S4 L1-L3 QA for Local Arena Submissions.

Replaces redundant score / Pillar Breakdown charts with REAL biological predictions
produced by running each submission's own `solve.py` on clean, label-stripped public
plant showcase datasets (zero blind/truth leakage):
  - Aim 1 (Arabidopsis thaliana, 27k genes, labels stripped):
      a. Predicted WGD Ks density curve + event peak markers
      b. WGD chronology (Mya) + predicted gene duplication fate counts
      c. Single-cell Gene x Metacell 3-zone dosage heatmap (LOCKED / PARTIAL / RELAXED)
  - Aim 2 (Oryza sativa, 80 richest TE+exon loci, closed-book sequence/exon/TE/sister only):
      a. Richest 30 kb genomic locus track (exons + TEs + predicted CREs + 3D loop arches)
      b. Spatial distance-to-TSS KDE + rug profile
      c. Predicted CRE width vs confidence score landscape
  - Aim 3 (Unified Track 3A 400 public variants + Track 3B 40 loci & 60 promoter/enhancer CRISPR edits):
      a. Track 3A: Single-base variant effect landscape (Activation + vs Repression -)
      b. Track 3A: Ref/Alt swap antisymmetry against y = -x
      c. Track 3B: 30 kb gazing hypothesis spatial profile relative to TSS
      d. Track 3B: Ranked CRISPR 3-zone editing priority curve (Forbidden / Tunable / Buffered)

Invoke rendering with /usr/bin/python3 (has matplotlib + PIL + pyarrow + pandas).
Solver inference is automatically dispatched to .venv_mps/bin/python (has torch/MPS/sklearn).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sqlite3
import subprocess
import sys
import urllib.parse
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch, PathPatch
from matplotlib.path import Path as MplPath
import numpy as np
import pandas as pd

ARENA_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = ARENA_DIR.parent
DB_PATH = ARENA_DIR / "arena.db"
SUBMISSIONS_DIR = ARENA_DIR / "submissions"
SHOWCASE_DIR = ARENA_DIR / "bio_showcase_cache"
VENV_PY = PROJECT_ROOT / ".venv_mps" / "bin" / "python"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from arena import ks_yn00
from verifier.figure_qa_layers import (
    audit_l1_visual_engineering,
    audit_l3_bio_truth_and_layout,
    audit_matplotlib_layout,
    audit_plot_honesty_ast,
)

# Nature Plants / Morandi palette (low saturation)
BG_CANVAS = "#FAF9F6"
BG_PANEL = "#FFFFFF"
INK = "#2A322F"
INK_MUTED = "#5A6560"
GRID_COLOR = "#E7E4DE"
SPINE_COLOR = "#C8C3B9"

C_SLATE = "#2F4858"
C_SAGE = "#5E8C75"
C_BLUE = "#7FA6B8"
C_CORAL = "#C46A55"
C_OCHRE = "#C9A461"
C_PLUM = "#746B8E"
C_GRAY = "#9EA39F"
C_MIST = "#ECEAE4"

AIM1_TRAIN = PROJECT_ROOT / "tasks/plant-wgd-event-dating-v4/environment/data/train_public"
AIM2_TRAIN = PROJECT_ROOT / "tasks/plant-ohnolog-locus-fasta-v6-s3/environment/data/train_public"
AIM3A_TRAIN = PROJECT_ROOT / "tasks/plant-cre-variant-effect-v3-s3/environment/data/train_public"
AIM3B_TRAIN = PROJECT_ROOT / "tasks/plant-ohnolog-hypothesis-gazing-v3-s3/environment/data/train"


def _setup_rc() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.6,
            "axes.titlesize": 9.8,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.6,
            "axes.edgecolor": SPINE_COLOR,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": INK_MUTED,
            "ytick.color": INK,
            "xtick.labelsize": 7.9,
            "ytick.labelsize": 8.0,
            "figure.facecolor": BG_CANVAS,
            "axes.facecolor": BG_PANEL,
            "savefig.facecolor": BG_CANVAS,
            "legend.frameon": False,
            "text.color": INK,
        }
    )


def _kde(arr: np.ndarray, grid: np.ndarray, bw_scale: float = 0.85) -> np.ndarray:
    a = np.asarray(arr, dtype=float)
    a = a[np.isfinite(a)]
    if len(a) < 3:
        return np.zeros_like(grid)
    sd = float(np.std(a)) or 1.0
    bw = max(1.06 * sd * (len(a) ** (-0.2)) * bw_scale, float(grid[-1] - grid[0]) * 0.025)
    d = (grid[:, None] - a[None, :]) / bw
    return np.mean(np.exp(-0.5 * d * d), axis=1) / (bw * math.sqrt(2.0 * math.pi))


def _read_fasta_dict(fa_path: Path) -> dict[str, str]:
    seqs: dict[str, str] = {}
    cur_id: str | None = None
    chunks: list[str] = []
    if not fa_path.exists():
        return seqs
    with fa_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if cur_id is not None:
                    seqs[cur_id] = "".join(chunks)
                cur_id = line[1:].split()[0]
                chunks = []
            else:
                chunks.append(line)
        if cur_id is not None:
            seqs[cur_id] = "".join(chunks)
    return seqs


def _write_fasta_dict(fa_path: Path, seqs: dict[str, str]) -> None:
    with fa_path.open("w", encoding="utf-8") as fh:
        for k, v in seqs.items():
            fh.write(f">{k}\n{v}\n")


def _symlink_if_exists(src: Path, dst: Path) -> None:
    if src.exists() and not dst.exists():
        dst.symlink_to(src.resolve())


def ensure_showcase_inputs() -> dict[str, Path]:
    """Build clean, label-stripped public plant showcase inputs once."""
    SHOWCASE_DIR.mkdir(parents=True, exist_ok=True)
    paths = {
        "aim1_at": SHOWCASE_DIR / "aim1_arabidopsis_nolabel",
        "aim2_rice": SHOWCASE_DIR / "aim2_oryza_80loci_closedbook",
        "aim3_3a": SHOWCASE_DIR / "aim3_3a_400var_nolabel",
        "aim3_3b": SHOWCASE_DIR / "aim3_3b_40loci_60crispr",
    }

    # 1. Aim 1: Arabidopsis thaliana (labels strictly stripped)
    d1 = paths["aim1_at"]
    if not (d1 / "genes.parquet").exists():
        d1.mkdir(parents=True, exist_ok=True)
        src1 = AIM1_TRAIN / "arabidopsis_thaliana"
        strip_names = {"train_gene_labels.parquet", "train_wgd_pairs.parquet", "cell_dosage_train_labels.parquet"}
        for item in src1.iterdir():
            if item.name in strip_names or not item.is_file():
                continue
            _symlink_if_exists(item, d1 / item.name)

    # 2. Aim 2: Oryza sativa 80 richest TE+exon loci (closed-book sequence/exon/TE/sister only)
    d2 = paths["aim2_rice"]
    if not (d2 / "loci.parquet").exists():
        d2.mkdir(parents=True, exist_ok=True)
        src2 = AIM2_TRAIN / "oryza_sativa"
        loci = pd.read_parquet(src2 / "loci.parquet")
        exons = pd.read_parquet(src2 / "locus_exons.parquet")
        tes = pd.read_parquet(src2 / "locus_te_intervals.parquet")
        sis_map = pd.read_parquet(src2 / "ohnolog_sister_map.parquet")

        te_cnt = tes["locus_id"].astype(str).value_counts()
        ex_cnt = exons["locus_id"].astype(str).value_counts()
        sis_set = set(sis_map["locus_id"].astype(str))
        loci["_score"] = (
            loci["locus_id"].astype(str).map(lambda x: min(int(te_cnt.get(x, 0)), 12)) * 2
            + loci["locus_id"].astype(str).map(lambda x: min(int(ex_cnt.get(x, 0)), 10))
            + loci["locus_id"].astype(str).map(lambda x: 4 if x in sis_set else 0)
        )
        sel_loci = loci.sort_values("_score", ascending=False).head(80).drop(columns=["_score"]).copy()
        sel_ids = set(sel_loci["locus_id"].astype(str))
        sel_loci.to_parquet(d2 / "loci.parquet", index=False)
        exons[exons["locus_id"].astype(str).isin(sel_ids)].to_parquet(d2 / "locus_exons.parquet", index=False)
        tes[tes["locus_id"].astype(str).isin(sel_ids)].to_parquet(d2 / "locus_te_intervals.parquet", index=False)
        sub_sis = sis_map[sis_map["locus_id"].astype(str).isin(sel_ids)].copy()
        sub_sis.to_parquet(d2 / "ohnolog_sister_map.parquet", index=False)
        sel_sis_ids = set(sub_sis["sister_locus_id"].astype(str)) | set(sub_sis["sister_gene_id"].astype(str))

        seqs = _read_fasta_dict(src2 / "locus_sequences.fa")
        _write_fasta_dict(d2 / "locus_sequences.fa", {k: v for k, v in seqs.items() if k in sel_ids})
        sis_seqs = _read_fasta_dict(src2 / "ohnolog_sister_sequences.fa")
        _write_fasta_dict(d2 / "ohnolog_sister_sequences.fa", {k: v for k, v in sis_seqs.items() if k in sel_sis_ids})

        for mf in (
            "pan_angiosperm_pfms.jaspar",
            "pan_angiosperm_archetypes.jaspar",
            "pan_angiosperm_motifs_metadata.tsv",
            "jaspar_plants_core_pfms.jaspar",
        ):
            _symlink_if_exists(src2 / mf, d2 / mf)

    # 3. Aim 3A: 400 public variants (200 maize + 100 exact Ref/Alt swap + 100 eQTL, labels stripped)
    d3a = paths["aim3_3a"]
    if not (d3a / "variants.parquet").exists():
        d3a.mkdir(parents=True, exist_ok=True)
        vdf = pd.read_parquet(AIM3A_TRAIN / "variants.parquet")
        edf = pd.read_parquet(AIM3A_TRAIN / "train_cross_species_eqtl.parquet")
        feat_cols = list(vdf.columns)
        v_head = vdf.iloc[:200][feat_cols].copy()
        v_swap = vdf.iloc[:100][feat_cols].copy()
        orig_ids = [str(x) for x in v_swap["variant_id"]]
        swap_ids = [f"{x}_SWAP" for x in orig_ids]
        v_swap["variant_id"] = swap_ids
        r_tmp = v_swap["ref_allele"].copy()
        v_swap["ref_allele"] = v_swap["alt_allele"]
        v_swap["alt_allele"] = r_tmp
        rs_tmp = v_swap["ref_seq_2kb"].copy()
        v_swap["ref_seq_2kb"] = v_swap["alt_seq_2kb"]
        v_swap["alt_seq_2kb"] = rs_tmp
        e_sub = edf.iloc[:100][feat_cols].copy()
        combo = pd.concat([v_head, v_swap, e_sub], ignore_index=True)
        combo.to_parquet(d3a / "variants.parquet", index=False)
        (d3a / "swap_pairs.json").write_text(
            json.dumps([[o, s] for o, s in zip(orig_ids, swap_ids)]), encoding="utf-8"
        )
        for mf in (
            "pan_angiosperm_pfms.jaspar",
            "pan_angiosperm_archetypes.jaspar",
            "pan_angiosperm_motifs_metadata.tsv",
            "jaspar_plants_core_pfms.jaspar",
        ):
            _symlink_if_exists(AIM3A_TRAIN / mf, d3a / mf)

    # 4. Aim 3B: 40 public gazing loci + 60 promoter/enhancer CRISPR edits from those public FASTAs
    d3b = paths["aim3_3b"]
    if not (d3b / "gazing_loci.parquet").exists():
        d3b.mkdir(parents=True, exist_ok=True)
        gl = pd.read_parquet(AIM3B_TRAIN / "gazing_loci.parquet")
        ge = pd.read_parquet(AIM3B_TRAIN / "gazing_exons.parquet")
        gseqs = _read_fasta_dict(AIM3B_TRAIN / "gazing_sequences.fa")
        sel_gl = gl.head(40).copy()
        sel_ids = set(sel_gl["locus_id"].astype(str))
        sel_gl.to_parquet(d3b / "gazing_loci.parquet", index=False)
        ge[ge["locus_id"].astype(str).isin(sel_ids)].to_parquet(d3b / "gazing_exons.parquet", index=False)
        sel_seqs = {k: v for k, v in gseqs.items() if k in sel_ids}
        _write_fasta_dict(d3b / "gazing_sequences.fa", sel_seqs)

        rng = np.random.default_rng(42)
        crows: list[dict[str, Any]] = []
        edit_specs = [
            # (dist_offset_from_tss, edit_len, edit_type)
            (-120, 12, "deletion"),
            (-240, 28, "deletion"),
            (-650, 18, "deletion"),
            (-1800, 35, "deletion"),
            (180, 1, "substitution"),
            (-3600, 48, "deletion"),
        ]
        comp_map = {"A": "T", "T": "A", "C": "G", "G": "C"}
        idx_c = 0
        for _, lr in sel_gl.head(10).iterrows():
            lid = str(lr["locus_id"])
            seq = sel_seqs.get(lid, "")
            tss = int(lr.get("tss_rel_bp", len(seq) // 2))
            if len(seq) < 10000:
                continue
            for dist_off, elen, etype in edit_specs:
                idx_c += 1
                pos = max(1200, min(len(seq) - 1200, tss + dist_off))
                ref_2k = seq[pos - 1000 : pos + 1000].upper()
                if len(ref_2k) < 2000:
                    continue
                if etype == "substitution":
                    b = ref_2k[1000]
                    nb = comp_map.get(b, "G")
                    alt_2k = ref_2k[:1000] + nb + ref_2k[1001:]
                else:
                    half = elen // 2
                    pad = "".join(rng.choice(["A", "C", "G", "T"], size=elen))
                    alt_2k = (ref_2k[: 1000 - half] + ref_2k[1000 - half + elen :] + pad)[:2000]
                crows.append(
                    {
                        "candidate_id": f"PUB_CRISPR_{idx_c:03d}",
                        "locus_id": lid,
                        "species": "oryza_sativa" if idx_c % 2 == 0 else "arabidopsis_thaliana",
                        "gene_symbol": f"PUB_GENE_{idx_c // 6 + 1:02d}",
                        "ref_seq_2kb": ref_2k,
                        "alt_seq_2kb": alt_2k,
                        "edit_len_bp": int(elen),
                        "dist_to_tss_bp": int(dist_off),
                        "edit_type": etype,
                        "is_wgd_ohnolog": 1,
                    }
                )
        pd.DataFrame(crows).to_parquet(d3b / "crispr_candidates.parquet", index=False)
        for mf in ("pan_angiosperm_pfms.jaspar", "pan_angiosperm_archetypes.jaspar", "pan_angiosperm_motifs_metadata.tsv"):
            _symlink_if_exists(AIM3B_TRAIN / mf, d3b / mf)

    return paths


def _run_solver(script_path: Path, train_dir: Path, test_dir: Path, out_dir: Path, timeout_sec: int = 360) -> tuple[bool, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    py_exe = str(VENV_PY) if VENV_PY.exists() else sys.executable
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{PROJECT_ROOT}:{env.get('PYTHONPATH', '')}".rstrip(":")
    cmd = [
        py_exe,
        str(script_path),
        "--train-dir",
        str(train_dir),
        "--test-dir",
        str(test_dir),
        "--output-dir",
        str(out_dir),
    ]
    try:
        proc = subprocess.run(cmd, cwd=str(PROJECT_ROOT), env=env, capture_output=True, text=True, timeout=timeout_sec)
        if proc.returncode == 0:
            return True, ""
        return False, (proc.stderr or proc.stdout or f"rc={proc.returncode}")[-400:]
    except subprocess.TimeoutExpired:
        return False, f"Timeout after {timeout_sec}s"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def _has_existing_preds(task_id: str, pred_dir: Path) -> bool:
    if task_id == "aim1":
        return (pred_dir / "wgd_pair_predictions.parquet").exists() or (pred_dir / "gene_predictions.parquet").exists()
    if task_id == "aim2":
        return (pred_dir / "predictions.parquet").exists() or (pred_dir / "predictions.json").exists()
    if task_id == "aim3":
        return (pred_dir / "3a" / "predictions.parquet").exists() or (pred_dir / "3b" / "wetlab_triage.parquet").exists()
    return False


def _style_clean(ax: plt.Axes, grid_axis: str = "x") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SPINE_COLOR)
    ax.spines["bottom"].set_color(SPINE_COLOR)
    if grid_axis in ("x", "y", "both"):
        ax.grid(axis=grid_axis, color=GRID_COLOR, linewidth=0.65, zorder=0)
        ax.set_axisbelow(True)


def _get_or_compute_anchor_gy94(pred_dir: Path, showcase_dir: Path, kappa: float, f3x4: Any = None) -> pd.DataFrame:
    """Compute & cache unsaturated CODEML (GY94+F3x4) Ks for a solver's own Aim 1 anchor pairs."""
    cache_pq = pred_dir / "anchor_gy94_ks.parquet"
    pair_pq = pred_dir / "wgd_pair_predictions.parquet"
    if not pair_pq.exists():
        return pd.DataFrame()
    if cache_pq.exists() and cache_pq.stat().st_mtime >= pair_pq.stat().st_mtime:
        try:
            df_c = pd.read_parquet(cache_pq)
            if "ks_gy94" in df_c.columns and len(df_c) > 0:
                return df_c
        except Exception:
            pass
    fa_path = showcase_dir / "cds_sequences.fa"
    if not fa_path.exists():
        return pd.DataFrame()
    df_pair = pd.read_parquet(pair_pq)
    if not {"gene_a", "gene_b"}.issubset(df_pair.columns) or len(df_pair) == 0:
        return pd.DataFrame()
    cds = ks_yn00.read_fasta(fa_path)
    f3 = np.asarray(f3x4, dtype=np.float64) if f3x4 is not None else ks_yn00.estimate_f3x4_from_cds(cds)
    model = ks_yn00.GY94F3x4Model(f3, kappa=kappa)
    pairs = list(zip(df_pair["gene_a"].astype(str), df_pair["gene_b"].astype(str)))
    rows, _ = ks_yn00.compute_pairs_gy94_table(pairs, cds, gy94_model=model, min_valid=25, min_aaid=0.22)
    if not rows:
        return pd.DataFrame()
    out_df = pd.DataFrame(rows)
    if "block_id" in df_pair.columns:
        blk_map = df_pair[["gene_a", "gene_b", "block_id"]].copy()
        blk_map["gene_a"] = blk_map["gene_a"].astype(str)
        blk_map["gene_b"] = blk_map["gene_b"].astype(str)
        out_df = out_df.merge(blk_map.drop_duplicates(["gene_a", "gene_b"]), on=["gene_a", "gene_b"], how="left")
    if "pred_event_id" in df_pair.columns:
        ev_map = df_pair[["gene_a", "gene_b", "pred_event_id"]].copy()
        ev_map["gene_a"] = ev_map["gene_a"].astype(str)
        ev_map["gene_b"] = ev_map["gene_b"].astype(str)
        out_df = out_df.merge(ev_map.drop_duplicates(["gene_a", "gene_b"]), on=["gene_a", "gene_b"], how="left")
    out_df.to_parquet(cache_pq, index=False)
    return out_df


def _render_aim1_bio(fig: plt.Figure, pred_dir: Path, showcase_dir: Path) -> dict[str, Any]:
    gs = fig.add_gridspec(1, 3, width_ratios=[1.42, 0.94, 1.06], wspace=0.36, left=0.052, right=0.978, top=0.775, bottom=0.175)
    ax_a, ax_b, ax_c = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[2])
    stats: dict[str, Any] = {}

    pair_p = pred_dir / "wgd_pair_predictions.parquet"
    ev_p = pred_dir / "wgd_events_predictions.json"
    gene_p = pred_dir / "gene_predictions.parquet"
    cd_p = pred_dir / "cell_dosage_predictions.parquet"

    # Panel a: wgd-style Unsaturated CODEML (GY94+F3x4) Ks
    # Whole Paranome bg + Anchor Pairs fg + 3-Comp LogNormal Mixture fitted on Whole Paranome
    _style_clean(ax_a, "x")
    ev_list: list[dict[str, Any]] = []
    if ev_p.exists():
        raw_ev = json.loads(ev_p.read_text(encoding="utf-8"))
        if isinstance(raw_ev, dict):
            ev_list = raw_ev.get("events", []) or []
        elif isinstance(raw_ev, list):
            ev_list = raw_ev

    # Load (or build) Arabidopsis Whole Paranome background + sister RBH mode in GY94+F3x4 space
    paranome_meta = ks_yn00.ensure_arabidopsis_paranome_cache(showcase_dir, cache_dir=SHOWCASE_DIR)
    kappa = float(paranome_meta.get("kappa", 1.80))
    f3x4 = paranome_meta.get("f3x4")
    sis_ks_mode = paranome_meta.get("sister_ks_mode")
    wp_path = SHOWCASE_DIR / str(paranome_meta.get("parquet", "aim1_arabidopsis_paranome_yn00.parquet"))
    wp_df = pd.read_parquet(wp_path) if wp_path.exists() else pd.DataFrame()

    gy_df = _get_or_compute_anchor_gy94(pred_dir, showcase_dir, kappa=kappa, f3x4=f3x4)
    ks_vals = np.empty(0, dtype=float)
    if len(gy_df) >= 5 and "ks_gy94" in gy_df.columns:
        ks_vals = pd.to_numeric(gy_df["ks_gy94"], errors="coerce").dropna().to_numpy(dtype=float)
        ks_vals = ks_vals[(ks_vals >= 0.0) & (ks_vals <= 6.0)]
    elif pair_p.exists():
        df_pair = pd.read_parquet(pair_p)
        c_fb = next((c for c in ("ks_gy94", "ks", "pred_ks", "syn_ks") if c in df_pair.columns), None)
        if c_fb is not None:
            ks_vals = pd.to_numeric(df_pair[c_fb], errors="coerce").dropna().to_numpy(dtype=float)
            ks_vals = ks_vals[(ks_vals >= 0.0) & (ks_vals <= 6.0)]

    stats["method"] = "GY94+F3x4"
    stats["n_pairs"] = int(len(ks_vals))
    stats["kappa"] = round(kappa, 3)
    if len(ks_vals) >= 10:
        ks_xlim = 4.5
        bins = np.linspace(0.0, ks_xlim, 37)
        grid = np.linspace(0.02, ks_xlim, 320)
        ymax_all = 0.0
        legend_handles: list[Any] = []

        # Background: Whole Paranome (node-weighted, showing recent SSD tail + ancient alpha/beta/gamma waves)
        wp_ks_all = np.empty(0, dtype=float)
        wp_wt_all = np.empty(0, dtype=float)
        if len(wp_df) >= 50:
            wp_col = "ks_gy94" if "ks_gy94" in wp_df.columns else "ks"
            wp_ks = pd.to_numeric(wp_df[wp_col], errors="coerce").to_numpy(dtype=float)
            wp_wt = pd.to_numeric(wp_df["weight"], errors="coerce").to_numpy(dtype=float) if "weight" in wp_df.columns else np.ones_like(wp_ks)
            ok_wp_full = np.isfinite(wp_ks) & np.isfinite(wp_wt) & (wp_wt > 0) & (wp_ks >= 0.0) & (wp_ks <= 6.0)
            wp_ks_all, wp_wt_all = wp_ks[ok_wp_full], wp_wt[ok_wp_full]
            ok_wp = ok_wp_full & (wp_ks <= ks_xlim)
            wp_ks_plot, wp_wt_plot = wp_ks[ok_wp], wp_wt[ok_wp]
            stats["n_paranome"] = int(len(wp_ks_plot))
            h_wp, _ = np.histogram(wp_ks_plot, bins=bins, weights=wp_wt_plot, density=True)
            ymax_all = max(ymax_all, float(np.max(h_wp)) if len(h_wp) else 0.0)
            ax_a.hist(
                wp_ks_plot,
                bins=bins,
                weights=wp_wt_plot,
                density=True,
                color="#D3CFC7",
                alpha=0.55,
                edgecolor="#FFFFFF",
                linewidth=0.35,
                zorder=1,
            )
            legend_handles.append(Patch(facecolor="#D3CFC7", alpha=0.78, label=f"Whole paranome (n={len(wp_ks_plot):,})"))

        # Foreground: Solver's own Syntenic Anchor Pairs (unsaturated GY94+F3x4, NO 3.238 wall)
        ks_an_plot = ks_vals[ks_vals <= ks_xlim]
        h_an, _ = np.histogram(ks_an_plot, bins=bins, density=True)
        ymax_all = max(ymax_all, float(np.max(h_an)) if len(h_an) else 0.0)
        ax_a.hist(
            ks_an_plot,
            bins=bins,
            density=True,
            color=C_BLUE,
            alpha=0.34,
            edgecolor="#FFFFFF",
            linewidth=0.45,
            zorder=2,
        )
        dens = _kde(ks_an_plot, grid, bw_scale=0.80)
        ymax_all = max(ymax_all, float(np.max(dens)) if len(dens) else 0.0)
        ax_a.plot(grid, dens, color=C_SLATE, linewidth=1.85, zorder=4)
        legend_handles.append(Patch(facecolor=C_BLUE, alpha=0.55, edgecolor=C_SLATE, linewidth=0.8, label=f"Anchor pairs (n={len(ks_vals):,})"))

        # 3-Component Log-Normal Mixture fitted on WHOLE PARANOME (Maere 2005 / Zwaenepoel 2019 standard!)
        mix3 = paranome_meta.get("paranome_mix3")
        if (not isinstance(mix3, dict) or not mix3.get("ok")) and len(wp_ks_all) >= 100:
            mix3 = ks_yn00.fit_lognormal_mixture_k(
                wp_ks_all, weights=wp_wt_all, k=3, ks_min=0.35, ks_max=4.50, init_modes=[0.75, 1.75, 3.00]
            )
        if isinstance(mix3, dict) and mix3.get("ok") and len(mix3.get("components", [])) == 3:
            comp_meta = [
                ("At-α", C_CORAL),
                ("At-β", C_OCHRE),
                ("At-γ", C_PLUM),
            ]
            if len(wp_ks_all) > 0:
                in_rng = (wp_ks_all >= 0.35) & (wp_ks_all <= 4.50)
                frac_in = float(np.sum(wp_wt_all[in_rng]) / max(float(np.sum(wp_wt_all[wp_ks_all <= ks_xlim])), 1e-12))
            else:
                frac_in = 1.0
            peaks_summary = []
            for (cname, ccol), comp in zip(comp_meta, mix3["components"]):
                cpdf = ks_yn00.eval_lognormal_pdf_ks(grid, comp) * frac_in
                ax_a.plot(grid, cpdf, color=ccol, linestyle="--", linewidth=1.45, zorder=5)
                mode_v = float(comp["mode_ks"])
                med_v = float(comp["median_ks"])
                wt_pct = int(round(float(comp["weight"]) * 100))
                peaks_summary.append({"name": cname, "mode_ks": mode_v, "median_ks": med_v, "weight": float(comp["weight"])})
                legend_handles.append(
                    plt.Line2D([0], [0], color=ccol, linestyle="--", linewidth=1.45, label=f"{cname}: Ks {med_v:.2f} ({wt_pct}%)")
                )
            stats["mix3_peaks"] = peaks_summary
            stats["mix3_source"] = "whole_paranome"

        # Sister Ortholog RBH divergence dotted line (exact same GY94+F3x4 scale)
        if isinstance(sis_ks_mode, (int, float)) and 0.1 < float(sis_ks_mode) < ks_xlim:
            skf = float(sis_ks_mode)
            ax_a.axvline(skf, color="#4A5559", linestyle=":", linewidth=1.45, zorder=3)
            legend_handles.append(
                plt.Line2D([0], [0], color="#4A5559", linestyle=":", linewidth=1.45, label=f"Sister RBH: Ks {skf:.2f}")
            )
            stats["sister_ks_mode_gy94"] = round(skf, 3)

        ax_a.legend(
            handles=legend_handles,
            loc="upper right",
            fontsize=6.0,
            handlelength=1.25,
            labelspacing=0.33,
            frameon=True,
            facecolor=BG_PANEL,
            edgecolor="none",
            framealpha=0.92,
        )
        ax_a.set_xlim(0.0, ks_xlim)
        ax_a.set_xticks([0, 1, 2, 3, 4])
        ax_a.set_ylim(0.0, (ymax_all or 1.0) * 1.18)
        ax_a.set_xlabel("Synonymous Divergence, Ks (CODEML / GY94-F3x4)")
        ax_a.set_ylabel("Pair Density")
        ax_a.set_title("a  Whole-Paranome & Anchor Ks (α/β/γ)", loc="left", pad=10)
    else:
        ax_a.text(0.5, 0.5, "Insufficient WGD pairs", ha="center", va="center", color=INK_MUTED, transform=ax_a.transAxes)
        ax_a.set_title("a  Predicted WGD Ks Peaks", loc="left", pad=10)

    # Panel b: Predicted Gene Duplication Mode Composition (clean horizontal lollipops)
    _style_clean(ax_b, "x")
    mode_labels = {
        "WGD_OHNOLOG": ("WGD Ohnolog", C_SLATE),
        "DISPERSED_SSD": ("Dispersed SSD", C_BLUE),
        "TANDEM_SSD": ("Tandem SSD", C_OCHRE),
        "PROXIMAL_SSD": ("Proximal SSD", C_PLUM),
        "SINGLETON": ("Singleton", C_GRAY),
    }
    if gene_p.exists():
        gdf = pd.read_parquet(gene_p)
        mcol = next((c for c in ("pred_dup_mode", "pred_mode", "duplication_mode", "mode") if c in gdf.columns), None)
        if mcol is not None and len(gdf) > 0:
            vc = gdf[mcol].astype(str).str.upper().value_counts()
            stats["n_genes"] = int(len(gdf))
            rows = []
            for k, (nice, col) in mode_labels.items():
                if k in vc:
                    rows.append((nice, int(vc[k]), col))
            if rows:
                y = np.arange(len(rows))[::-1]
                mx = max(r[1] for r in rows)
                for yi, (nice, cnt, col) in zip(y, rows):
                    ax_b.plot([0, cnt], [yi, yi], color=col, linewidth=2.6, alpha=0.72, zorder=2)
                    ax_b.scatter([cnt], [yi], s=74, color=col, edgecolor="#FFFFFF", linewidth=1.0, zorder=3)
                    ax_b.text(cnt + mx * 0.03, yi, f"{cnt:,}", va="center", ha="left", fontsize=7.6, color=INK)
                ax_b.set_yticks(y)
                ax_b.set_yticklabels([r[0] for r in rows])
                ax_b.set_xlim(0, mx * 1.24)
                ax_b.set_ylim(-0.6, len(rows) - 0.4)
                ax_b.set_xlabel("Predicted Gene Count")
                ev_note = f" · {len(ev_list)} WGDs" if ev_list else ""
                ax_b.set_title(f"b  Duplication Fate (n={len(gdf):,}{ev_note})", loc="left", pad=10)
            else:
                ax_b.text(0.5, 0.5, "No mode counts", ha="center", va="center", color=INK_MUTED, transform=ax_b.transAxes)
                ax_b.set_title("b  Duplication Fate", loc="left", pad=10)
        else:
            ax_b.text(0.5, 0.5, "Mode column unavailable", ha="center", va="center", color=INK_MUTED, transform=ax_b.transAxes)
            ax_b.set_title("b  Duplication Fate", loc="left", pad=10)
    else:
        ax_b.text(0.5, 0.5, "No gene predictions", ha="center", va="center", color=INK_MUTED, transform=ax_b.transAxes)
        ax_b.set_title("b  Duplication Fate", loc="left", pad=10)

    # Panel c: Predicted Gene x Metacell 3-zone dosage heatmap (3 bands: Locked / Switching / Relaxed, no zero imputation!)
    if cd_p.exists():
        cd = pd.read_parquet(cd_p)
        if {"gene_id", "metacell_id", "pred_zone"}.issubset(cd.columns) and len(cd) >= 20:
            zmap = {"RELAXED": 0.0, "PARTIAL": 1.0, "LOCKED": 2.0}
            cd = cd.copy()
            cd["zone_u"] = cd["pred_zone"].astype(str).str.upper()
            cd["z_val"] = cd["zone_u"].map(zmap)
            valid_cd = cd.dropna(subset=["z_val"])
            n_tot_cd = len(valid_cd)
            stats["n_cell_dosage"] = int(n_tot_cd)
            if n_tot_cd >= 20:
                vc_z = valid_cd["zone_u"].value_counts()
                pct_l = float(vc_z.get("LOCKED", 0)) * 100.0 / n_tot_cd
                pct_p = float(vc_z.get("PARTIAL", 0)) * 100.0 / n_tot_cd
                pct_r = float(vc_z.get("RELAXED", 0)) * 100.0 / n_tot_cd
                stats["dosage_pct"] = {"LOCKED": round(pct_l, 1), "PARTIAL": round(pct_p, 1), "RELAXED": round(pct_r, 1)}

                # Fast full-genome per-gene summary to spotlight real cell-type switching genes
                n_mc_all = int(valid_cd["metacell_id"].nunique())
                min_obs = min(35, max(2, int(n_mc_all * 0.70)))
                g_stats = valid_cd.groupby(["gene_id", "zone_u"]).size().unstack(fill_value=0)
                for zc in ("LOCKED", "PARTIAL", "RELAXED"):
                    if zc not in g_stats.columns:
                        g_stats[zc] = 0
                g_stats = g_stats[["LOCKED", "PARTIAL", "RELAXED"]]
                g_stats["n_obs"] = g_stats.sum(axis=1)
                g_stats["n_uniq"] = (g_stats[["LOCKED", "PARTIAL", "RELAXED"]] > 0).sum(axis=1)
                stats["n_switching_genes"] = int((g_stats["n_uniq"] >= 2).sum())
                g_pool = g_stats[g_stats["n_obs"] >= min_obs]
                if len(g_pool) < 12:
                    g_pool = g_stats

                g_pool = g_pool.copy()
                p_arr = g_pool[["LOCKED", "PARTIAL", "RELAXED"]].to_numpy(dtype=float) / np.maximum(
                    g_pool["n_obs"].to_numpy(dtype=float)[:, None], 1.0
                )
                # Columns are [LOCKED, PARTIAL, RELAXED] -> LOCKED=2.0, PARTIAL=1.0, RELAXED=0.0
                g_pool["mean_z"] = p_arr[:, 0] * 2.0 + p_arr[:, 1] * 1.0
                # Shannon entropy prioritizes genes with genuine multi-metacell switches over 1-cell blips
                with np.errstate(divide="ignore", invalid="ignore"):
                    log_p = np.where(p_arr > 0, np.log(p_arr), 0.0)
                g_pool["entropy"] = -np.sum(p_arr * log_p, axis=1)

                # Band 1: Constitutive Locked (6 rows)
                locked_cands = g_pool[(g_pool["n_uniq"] == 1) & (g_pool["LOCKED"] > 0)]
                if len(locked_cands) < 6:
                    locked_cands = g_pool.sort_values(["mean_z", "n_obs"], ascending=[False, False])
                sel_lock = locked_cands.sort_values(["n_obs", "mean_z"], ascending=[False, False]).head(6).index.tolist()

                # Band 2: Dynamic Cell-Type Switching (18 rows, focal highlight!)
                rem_sw = g_pool.drop(index=sel_lock, errors="ignore")
                sw_cands = rem_sw[rem_sw["n_uniq"] >= 2].sort_values(
                    ["n_uniq", "entropy", "n_obs"], ascending=[False, False, False]
                )
                sel_sw = sw_cands.head(18).index.tolist()
                if sel_sw:
                    sel_sw = g_pool.loc[sel_sw].sort_values("mean_z", ascending=False).index.tolist()

                # Band 3: Constitutive Relaxed (6 rows)
                rem_rl = g_pool.drop(index=sel_lock + sel_sw, errors="ignore")
                rel_cands = rem_rl[(rem_rl["n_uniq"] == 1) & (rem_rl["RELAXED"] > 0)]
                if len(rel_cands) < 6:
                    rel_cands = rem_rl.sort_values(["mean_z", "n_obs"], ascending=[True, False])
                sel_rel = rel_cands.sort_values(["n_obs", "mean_z"], ascending=[False, True]).head(6).index.tolist()

                # Graceful fill if switching band had <18 genes (e.g. a rigid solver)
                if len(sel_lock) + len(sel_sw) + len(sel_rel) < min(30, len(g_pool)):
                    used = set(sel_lock + sel_sw + sel_rel)
                    extras = g_pool.drop(index=list(used), errors="ignore").sort_values("mean_z", ascending=False)
                    need = min(30, len(g_pool)) - len(used)
                    sel_sw = sel_sw + extras.head(need).index.tolist()

                sel_all = sel_lock + sel_sw + sel_rel
                sub_cd = valid_cd[valid_cd["gene_id"].isin(sel_all)]
                piv = sub_cd.pivot_table(index="gene_id", columns="metacell_id", values="z_val", aggfunc="first")
                if piv.shape[0] >= 6 and piv.shape[1] >= 2:
                    piv = piv.reindex(index=[g for g in sel_all if g in piv.index])
                    # Sort metacell columns by mean dosage of switching band so cell-type blocks cluster cleanly
                    sw_in = [g for g in sel_sw if g in piv.index]
                    col_key = piv.loc[sw_in].mean(axis=0) if sw_in else piv.mean(axis=0)
                    col_order = col_key.sort_values(ascending=False, na_position="last").index
                    piv = piv[col_order]

                    mat = np.ma.masked_invalid(piv.to_numpy(dtype=float))
                    cmap = ListedColormap([C_BLUE, C_OCHRE, C_CORAL])
                    cmap.set_bad(C_MIST)
                    ax_c.imshow(mat, aspect="auto", cmap=cmap, vmin=0.0, vmax=2.0, interpolation="nearest")

                    n_l = sum(1 for g in sel_lock if g in piv.index)
                    n_s = sum(1 for g in sel_sw if g in piv.index)
                    n_r = sum(1 for g in sel_rel if g in piv.index)
                    if n_l > 0 and (n_s + n_r) > 0:
                        ax_c.axhline(n_l - 0.5, color="#FFFFFF", linewidth=1.35, zorder=4)
                    if n_s > 0 and n_r > 0:
                        ax_c.axhline(n_l + n_s - 0.5, color="#FFFFFF", linewidth=1.35, zorder=4)

                    ticks_y, labels_y = [], []
                    if n_l > 0:
                        ticks_y.append((n_l - 1) / 2.0)
                        labels_y.append("Locked")
                    if n_s > 0:
                        ticks_y.append(n_l + (n_s - 1) / 2.0)
                        labels_y.append("Switching")
                    if n_r > 0:
                        ticks_y.append(n_l + n_s + (n_r - 1) / 2.0)
                        labels_y.append("Relaxed")
                    ax_c.set_yticks(ticks_y)
                    ax_c.set_yticklabels(labels_y, fontsize=7.4)
                    ax_c.set_xticks(np.linspace(0, piv.shape[1] - 1, min(5, piv.shape[1])).astype(int))
                    ax_c.set_xlabel(f"scRNA Metacells (n={piv.shape[1]}, sorted)")
                    ax_c.set_ylabel(f"Genes ({len(piv)} stratified)")
                    ax_c.legend(
                        handles=[
                            Patch(facecolor=C_CORAL, label=f"LOCKED ({pct_l:.0f}%)"),
                            Patch(facecolor=C_OCHRE, label=f"PARTIAL ({pct_p:.0f}%)"),
                            Patch(facecolor=C_BLUE, label=f"RELAXED ({pct_r:.0f}%)"),
                        ],
                        ncol=3,
                        fontsize=5.6,
                        loc="lower left",
                        bbox_to_anchor=(-0.02, 1.005),
                        handlelength=0.75,
                        columnspacing=0.55,
                    )
                    ax_c.set_title("c  Cell-Type Dosage Map", loc="left", pad=18)
                    return stats

    ax_c.text(0.5, 0.5, "Cell-dosage output\nnot emitted by solver", ha="center", va="center", color=INK_MUTED, transform=ax_c.transAxes)
    ax_c.set_xticks([]); ax_c.set_yticks([])
    ax_c.set_title("c  Cell-Type Dosage Map", loc="left", pad=10)
    return stats


def _load_aim2_preds(pred_dir: Path) -> list[dict[str, Any]]:
    pq = pred_dir / "predictions.parquet"
    if pq.exists():
        df = pd.read_parquet(pq)
        return df.to_dict(orient="records")
    pj = pred_dir / "predictions.json"
    if pj.exists():
        raw = json.loads(pj.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and isinstance(raw.get("predictions"), list):
            return [x for x in raw["predictions"] if isinstance(x, dict)]
        if isinstance(raw, list):
            return [x for x in raw if isinstance(x, dict)]
    return []


def _classify_te_superfamily(raw_cls: str) -> str:
    """URL-decode and map raw plant TE annotations into clean canonical superfamilies."""
    sl = urllib.parse.unquote(str(raw_cls)).lower().strip()
    if any(k in sl for k in ("gypsy", "copia", "ltr", "retro", "line", "sine")):
        return "LTR / Retro"
    if any(k in sl for k in ("adh", "tourist", "castaway")):
        return "MITE (Adh/Tourist)"
    if sl == "repeat":
        return "Simple Repeat"
    if "unclassified" in sl or "unknown" in sl or not sl:
        return "Unclassified"
    return "DNA / MITE Other"


def _render_aim2_bio(fig: plt.Figure, pred_dir: Path, showcase_dir: Path) -> dict[str, Any]:
    gs = fig.add_gridspec(1, 3, width_ratios=[1.46, 1.00, 1.04], wspace=0.35, left=0.052, right=0.975, top=0.77, bottom=0.175)
    ax_a, ax_b, ax_c = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[2])
    stats: dict[str, Any] = {}

    items = _load_aim2_preds(pred_dir)
    ex_df = pd.read_parquet(showcase_dir / "locus_exons.parquet") if (showcase_dir / "locus_exons.parquet").exists() else pd.DataFrame()
    te_df = pd.read_parquet(showcase_dir / "locus_te_intervals.parquet") if (showcase_dir / "locus_te_intervals.parquet").exists() else pd.DataFrame()

    if not items:
        for ax, t in ((ax_a, "a  30 kb Locus Browser"), (ax_b, "b  CRE Spatial Profile"), (ax_c, "c  TE Superfamily Hit Rate")):
            ax.text(0.5, 0.5, "No CRE predictions emitted", ha="center", va="center", color=INK_MUTED, transform=ax.transAxes)
            ax.set_title(t, loc="left", pad=10)
        return stats

    stats["n_preds"] = len(items)
    by_loc: dict[str, list[dict[str, Any]]] = {}
    for it in items:
        lid = str(it.get("locus_id", ""))
        by_loc.setdefault(lid, []).append(it)

    te_by_loc: dict[str, list[tuple[int, int]]] = {}
    if len(te_df):
        for _, r in te_df.iterrows():
            te_by_loc.setdefault(str(r["locus_id"]), []).append((int(r["rel_start_bp"]), int(r["rel_end_bp"])))

    # Pick richest locus with annotated TEs for the genome browser panel
    top_lid = max(by_loc, key=lambda k: len(by_loc[k]) + min(len(te_by_loc.get(k, [])), 6) * 0.6)
    loc_items = by_loc[top_lid]
    loc_tes = te_by_loc.get(top_lid, [])
    loc_exons: list[tuple[int, int]] = []
    if len(ex_df):
        sub_ex = ex_df[ex_df["locus_id"].astype(str) == top_lid]
        loc_exons = [(int(r["rel_start_bp"]), int(r["rel_end_bp"])) for _, r in sub_ex.iterrows()]

    def _overlaps_intervals(s: float, e: float, ivs: list[tuple[int, int]]) -> bool:
        for a, b in ivs:
            if min(e, b) - max(s, a) >= 10:
                return True
        return False

    # Panel a: Continuous pyGenomeTracks / IGV-style 30 kb signal track (no unsubstantiated arcs!)
    x_kb = np.linspace(-15.0, 15.0, 1200)
    sig_nonte = np.zeros_like(x_kb)
    sig_te = np.zeros_like(x_kb)
    for it in loc_items:
        s_bp = float(it.get("rel_start_bp", 15000))
        e_bp = float(it.get("rel_end_bp", s_bp + 200))
        sc = float(np.clip(float(it.get("cre_score", 0.5) or 0.5), 0.0, 1.0))
        s_kb = (s_bp - 15000.0) / 1000.0
        e_kb = (e_bp - 15000.0) / 1000.0
        mid_kb = 0.5 * (s_kb + e_kb)
        half_w = max(0.20, 0.5 * (e_kb - s_kb))
        # Smooth peak profile representing predicted regulatory element confidence
        sigma = max(0.14, half_w * 0.72)
        env = sc * np.exp(-0.5 * ((x_kb - mid_kb) / sigma) ** 2)
        if _overlaps_intervals(s_bp, e_bp, loc_tes):
            np.maximum(sig_te, env, out=sig_te)
        else:
            np.maximum(sig_nonte, env, out=sig_nonte)

    ax_a.axhline(0.0, color=SPINE_COLOR, linewidth=0.85, zorder=1)
    ax_a.axvline(0.0, color=C_GRAY, linestyle=":", linewidth=1.0, zorder=1)
    ax_a.fill_between(x_kb, 0.0, sig_nonte, color=C_BLUE, alpha=0.45, linewidth=0.0, zorder=2)
    ax_a.plot(x_kb, sig_nonte, color=C_SLATE, linewidth=1.15, zorder=3)
    if np.max(sig_te) > 0.0:
        ax_a.fill_between(x_kb, 0.0, sig_te, color=C_CORAL, alpha=0.52, linewidth=0.0, zorder=3)
        ax_a.plot(x_kb, sig_te, color="#9E4C3B", linewidth=1.05, zorder=4)

    # Below-baseline annotation tracks (TE intervals + coding Exon/intron track)
    ax_a.plot([-15.0, 15.0], [-0.11, -0.11], color=GRID_COLOR, linewidth=1.0, zorder=1)
    for ts, te in loc_tes:
        ax_a.plot([(ts - 15000.0) / 1000.0, (te - 15000.0) / 1000.0], [-0.11, -0.11], color=C_OCHRE, linewidth=4.0, alpha=0.85, solid_capstyle="butt", zorder=2)
    if loc_exons:
        ex_sorted = sorted(loc_exons)
        ax_a.plot([(ex_sorted[0][0] - 15000.0) / 1000.0, (ex_sorted[-1][1] - 15000.0) / 1000.0], [-0.22, -0.22], color="#9AA3A6", linewidth=0.85, zorder=1)
        for es, ee in ex_sorted:
            ax_a.plot([(es - 15000.0) / 1000.0, (ee - 15000.0) / 1000.0], [-0.22, -0.22], color="#6C7578", linewidth=5.2, solid_capstyle="butt", zorder=2)
    ax_a.text(-14.9, -0.11, "TE", va="center", ha="left", fontsize=5.8, color=INK_MUTED, bbox={"facecolor": BG_PANEL, "edgecolor": "none", "pad": 0.4, "alpha": 0.85})
    ax_a.text(-14.9, -0.22, "Exon", va="center", ha="left", fontsize=5.8, color=INK_MUTED, bbox={"facecolor": BG_PANEL, "edgecolor": "none", "pad": 0.4, "alpha": 0.85})

    ax_a.set_xlim(-15.2, 15.2)
    ax_a.set_ylim(-0.30, 1.08)
    ax_a.set_yticks([0.0, 0.5, 1.0])
    ax_a.set_ylabel("Predicted Score")
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.spines["left"].set_color(SPINE_COLOR)
    ax_a.spines["bottom"].set_color(SPINE_COLOR)
    ax_a.grid(axis="x", color=GRID_COLOR, linewidth=0.6, zorder=0)
    ax_a.set_xlabel("Distance from TSS (kb) · Oryza sativa")
    ax_a.legend(
        handles=[
            Patch(facecolor=C_BLUE, edgecolor=C_SLATE, linewidth=0.7, alpha=0.65, label="Non-TE CRE"),
            Patch(facecolor=C_CORAL, edgecolor="#9E4C3B", linewidth=0.7, alpha=0.70, label="TE-CRE"),
            Patch(facecolor=C_OCHRE, alpha=0.85, label="TE Interval"),
            Patch(facecolor="#6C7578", label="Exon"),
        ],
        ncol=4,
        fontsize=6.1,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.005),
        handlelength=0.85,
        columnspacing=0.65,
    )
    short_lid = top_lid if len(top_lid) <= 16 else f"Locus {top_lid[-6:]}"
    ax_a.set_title(f"a  30 kb Browser ({short_lid}, n={len(loc_items)})", loc="left", pad=18)

    # Panel b: Dual-curve Non-TE CRE vs TE-CRE Spatial Profile (Lu 2019 / Marand 2021 metaplot)
    mids_list: list[float] = []
    is_te_list: list[bool] = []
    preds_by_loc: dict[str, list[tuple[float, float]]] = {}
    for it in items:
        if "rel_start_bp" not in it or "rel_end_bp" not in it:
            continue
        lid = str(it.get("locus_id", ""))
        s, e = float(it["rel_start_bp"]), float(it["rel_end_bp"])
        preds_by_loc.setdefault(lid, []).append((s, e))
        mids_list.append((0.5 * (s + e) - 15000.0) / 1000.0)
        is_te_list.append(_overlaps_intervals(s, e, te_by_loc.get(lid, [])))
    mids_arr = np.array(mids_list, dtype=float)
    te_mask = np.array(is_te_list, dtype=bool)
    stats["n_te_hits"] = int(te_mask.sum())

    _style_clean(ax_b, "both")
    if len(mids_arr) >= 5:
        grid = np.linspace(-15.0, 15.0, 240)
        ax_b.axvline(0.0, color=C_GRAY, linestyle=":", linewidth=1.0, zorder=1)
        m_non = mids_arr[~te_mask]
        m_te = mids_arr[te_mask]
        ymax_b = 0.0
        leg_b: list[Any] = []
        if len(m_non) >= 5:
            d_non = _kde(m_non, grid, bw_scale=0.85)
            ymax_b = max(ymax_b, float(np.max(d_non)))
            ax_b.fill_between(grid, 0.0, d_non, color=C_BLUE, alpha=0.22, zorder=2)
            ax_b.plot(grid, d_non, color=C_SLATE, linewidth=1.85, zorder=3)
            leg_b.append(plt.Line2D([0], [0], color=C_SLATE, linewidth=1.85, label=f"Non-TE (n={len(m_non):,})"))
        if len(m_te) >= 5:
            d_te = _kde(m_te, grid, bw_scale=0.90)
            ymax_b = max(ymax_b, float(np.max(d_te)))
            ax_b.fill_between(grid, 0.0, d_te, color=C_CORAL, alpha=0.16, zorder=2)
            ax_b.plot(grid, d_te, color=C_CORAL, linewidth=1.75, linestyle="--", zorder=4)
            leg_b.append(plt.Line2D([0], [0], color=C_CORAL, linewidth=1.75, linestyle="--", label=f"TE-CRE (n={len(m_te):,})"))
        elif len(m_non) < 5:
            d_all = _kde(mids_arr, grid, bw_scale=0.85)
            ymax_b = max(ymax_b, float(np.max(d_all)))
            ax_b.fill_between(grid, 0.0, d_all, color=C_BLUE, alpha=0.24, zorder=2)
            ax_b.plot(grid, d_all, color=C_SLATE, linewidth=1.85, zorder=3)
            leg_b.append(plt.Line2D([0], [0], color=C_SLATE, linewidth=1.85, label=f"All CRE (n={len(mids_arr):,})"))
        ax_b.set_xlim(-15.2, 15.2)
        ax_b.set_ylim(0.0, (ymax_b or 0.1) * 1.28)
        if leg_b:
            ax_b.legend(handles=leg_b, loc="upper right", fontsize=6.4, frameon=True, facecolor=BG_PANEL, edgecolor="none", framealpha=0.92)
    ax_b.set_xlabel("Distance from TSS (kb)")
    ax_b.set_ylabel("Density")
    ax_b.set_title("b  CRE Spatial Profile", loc="left", pad=10)

    # Panel c: TE Superfamily Exaptation Hit Rate & Enrichment (Noshay 2021 / Marand 2021 style)
    _style_clean(ax_c, "x")
    if len(te_df) > 0 and "te_class" in te_df.columns:
        tot_by_fam: dict[str, int] = {}
        hit_by_fam: dict[str, int] = {}
        tot_te_all = 0
        hit_te_all = 0
        for _, r in te_df.iterrows():
            lid = str(r["locus_id"])
            ts, te = int(r["rel_start_bp"]), int(r["rel_end_bp"])
            fam = _classify_te_superfamily(str(r["te_class"]))
            tot_by_fam[fam] = tot_by_fam.get(fam, 0) + 1
            tot_te_all += 1
            p_ivs = preds_by_loc.get(lid, [])
            hit = any(min(te, pe) - max(ts, ps) >= 10 for ps, pe in p_ivs)
            if hit:
                hit_by_fam[fam] = hit_by_fam.get(fam, 0) + 1
                hit_te_all += 1
        base_pct = (hit_te_all * 100.0 / tot_te_all) if tot_te_all > 0 else 0.0
        fam_rows = []
        for fam, tot_n in tot_by_fam.items():
            if tot_n < 15:
                continue
            hn = hit_by_fam.get(fam, 0)
            pct = hn * 100.0 / tot_n
            fe = (pct / base_pct) if base_pct > 0.0 else 0.0
            fam_rows.append((fam, pct, fe, hn, tot_n))
        fam_rows.sort(key=lambda x: x[1], reverse=True)
        stats["te_superfamily_rates"] = {f: {"pct": round(p, 1), "fe": round(fe, 2), "hits": h, "total": t} for f, p, fe, h, t in fam_rows}
        stats["te_baseline_pct"] = round(base_pct, 1)

        if fam_rows:
            ys = np.arange(len(fam_rows))[::-1]
            max_p = max(max(r[1] for r in fam_rows), base_pct, 1.0)
            lbl_x = max_p * 1.06
            if base_pct > 0.0:
                ax_c.axvline(base_pct, color=C_GRAY, linestyle="--", linewidth=1.1, zorder=1)
                ax_c.legend(
                    handles=[plt.Line2D([0], [0], color=C_GRAY, linestyle="--", linewidth=1.2, label=f"Mean: {base_pct:.1f}%")],
                    loc="lower right",
                    fontsize=6.2,
                    frameon=True,
                    facecolor=BG_PANEL,
                    edgecolor="none",
                    framealpha=0.92,
                )
            for yi, (fam, pct, fe, hn, tot_n) in zip(ys, fam_rows):
                col = C_CORAL if (base_pct > 0 and fe >= 1.15) else C_BLUE
                ax_c.plot([0.0, pct], [yi, yi], color=col, linewidth=2.6, alpha=0.78, zorder=2)
                ax_c.scatter([pct], [yi], s=70, color=col, edgecolor="#FFFFFF", linewidth=1.0, zorder=3)
                lbl = f"{pct:.1f}% ({fe:.1f}×)" if base_pct > 0 else f"{pct:.1f}%"
                ax_c.text(lbl_x, yi, lbl, va="center", ha="left", fontsize=6.7, color=INK)
            ax_c.set_yticks(ys)
            ax_c.set_yticklabels([r[0] for r in fam_rows], fontsize=7.6)
            ax_c.set_xlim(0.0, max_p * 1.54)
            ax_c.set_ylim(-0.65, len(fam_rows) - 0.35)
            ax_c.set_xlabel("Annotated TEs Overlapped by CRE (%)")
            ax_c.set_title("c  TE Superfamily Hit Rate", loc="left", pad=10)
        else:
            ax_c.text(0.5, 0.5, "Insufficient TE classes", ha="center", va="center", color=INK_MUTED, transform=ax_c.transAxes)
            ax_c.set_title("c  TE Superfamily Hit Rate", loc="left", pad=10)
    else:
        ax_c.text(0.5, 0.5, "No TE annotation", ha="center", va="center", color=INK_MUTED, transform=ax_c.transAxes)
        ax_c.set_title("c  TE Superfamily Hit Rate", loc="left", pad=10)
    return stats


def _render_aim3_bio(fig: plt.Figure, pred_dir: Path, showcase_3a: Path, showcase_3b: Path | None = None) -> dict[str, Any]:
    gs = fig.add_gridspec(2, 2, wspace=0.28, hspace=0.42, left=0.075, right=0.975, top=0.885, bottom=0.095)
    ax_a, ax_b = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    ax_c, ax_d = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
    stats: dict[str, Any] = {}

    p3a = pred_dir / "3a" / "predictions.parquet"
    p3b_h = pred_dir / "3b" / "hypotheses.parquet"
    p3b_t = pred_dir / "3b" / "wetlab_triage.parquet"

    # Panel a: Track 3A single-base volcano-style effect landscape (+ CNS / 3D Loop highlight)
    _style_clean(ax_a, "both")
    df3a = pd.read_parquet(p3a) if p3a.exists() else pd.DataFrame()
    eff_col = next((c for c in ("pred_effect", "effect_beta", "score") if c in df3a.columns), None)
    st_col = next((c for c in ("pred_strong_score", "abs_effect", "pred_std") if c in df3a.columns), None)
    if len(df3a) >= 5 and eff_col is not None:
        df3a_w = df3a.copy()
        v_in_p = showcase_3a / "variants.parquet"
        has_struct = False
        if v_in_p.exists() and "variant_id" in df3a_w.columns:
            vin = pd.read_parquet(v_in_p)
            keep_c = [c for c in ("variant_id", "in_cns", "in_hic_loop") if c in vin.columns]
            if len(keep_c) >= 2:
                df3a_w["variant_id"] = df3a_w["variant_id"].astype(str)
                vin["variant_id"] = vin["variant_id"].astype(str)
                df3a_w = df3a_w.merge(vin[keep_c].drop_duplicates("variant_id"), on="variant_id", how="left")
                has_struct = True
        eff = pd.to_numeric(df3a_w[eff_col], errors="coerce").to_numpy(dtype=float)
        ys = pd.to_numeric(df3a_w[st_col], errors="coerce").to_numpy(dtype=float) if st_col else np.abs(eff)
        ok = np.isfinite(eff) & np.isfinite(ys)
        eff, ys = eff[ok], ys[ok]
        stats["n_variants"] = int(len(eff))
        pos = eff >= 0.0
        ax_a.axvline(0.0, color=C_GRAY, linestyle=":", linewidth=1.0, zorder=1)
        ax_a.scatter(eff[pos], ys[pos], s=14, alpha=0.52, color=C_BLUE, edgecolor="none", label=f"Activation+ ({int(pos.sum())})", zorder=2)
        ax_a.scatter(eff[~pos], ys[~pos], s=14, alpha=0.52, color=C_CORAL, edgecolor="none", label=f"Repression- ({int((~pos).sum())})", zorder=2)
        if has_struct:
            cns_v = pd.to_numeric(df3a_w["in_cns"], errors="coerce").to_numpy(dtype=float)[ok] if "in_cns" in df3a_w.columns else np.zeros(len(eff))
            hic_v = pd.to_numeric(df3a_w["in_hic_loop"], errors="coerce").to_numpy(dtype=float)[ok] if "in_hic_loop" in df3a_w.columns else np.zeros(len(eff))
            st_mask = ((cns_v > 0.5) & np.isfinite(cns_v)) | ((hic_v > 0.5) & np.isfinite(hic_v))
            if st_mask.any():
                stats["n_cns_or_loop"] = int(st_mask.sum())
                ax_a.scatter(
                    eff[st_mask], ys[st_mask], s=30, facecolors="none", edgecolors=C_SLATE,
                    linewidths=0.95, alpha=0.90, label=f"CNS/3D Loop ({int(st_mask.sum())})", zorder=4,
                )
        ax_a.set_ylim(bottom=max(0.0, float(np.min(ys)) - 0.04), top=float(np.max(ys)) * 1.22)
        ax_a.legend(loc="upper center", fontsize=6.4, ncol=3 if has_struct else 2, bbox_to_anchor=(0.5, 0.99), handletextpad=0.3, columnspacing=0.8, frameon=True, facecolor=BG_PANEL, edgecolor="none", framealpha=0.92)
        ax_a.set_xlabel("Predicted Expression Shift (← Repression | Activation →)")
        ax_a.set_ylabel("Effect Confidence" if st_col else "Magnitude")
        ax_a.set_title(f"a  Track 3A: Single-Base Variant Effects (n={len(eff)})", loc="left", pad=10)
    else:
        ax_a.text(0.5, 0.5, "No Track 3A predictions", ha="center", va="center", color=INK_MUTED, transform=ax_a.transAxes)
        ax_a.set_title("a  Track 3A: Single-Base Variant Effects", loc="left", pad=10)

    # Panel b: Track 3A Ref/Alt swap symmetry check
    _style_clean(ax_b, "both")
    swap_p = showcase_3a / "swap_pairs.json"
    if len(df3a) >= 5 and eff_col is not None and "variant_id" in df3a.columns and swap_p.exists():
        pairs = json.loads(swap_p.read_text(encoding="utf-8"))
        val_map = dict(zip(df3a["variant_id"].astype(str), pd.to_numeric(df3a[eff_col], errors="coerce")))
        xo, xs = [], []
        for oid, sid in pairs:
            vo, vs = val_map.get(oid), val_map.get(sid)
            if vo is not None and vs is not None and np.isfinite(vo) and np.isfinite(vs):
                xo.append(float(vo))
                xs.append(float(vs))
        if len(xo) >= 5:
            xoa, xsa = np.array(xo), np.array(xs)
            lim = max(float(np.max(np.abs(np.concatenate([xoa, xsa])))) * 1.15, 0.05)
            ax_b.axhline(0.0, color=GRID_COLOR, linewidth=0.8, zorder=0)
            ax_b.axvline(0.0, color=GRID_COLOR, linewidth=0.8, zorder=0)
            ax_b.plot([-lim, lim], [lim, -lim], color=C_SLATE, linestyle="--", linewidth=1.2, zorder=1, label="Ideal y = -x")
            ax_b.scatter(xoa, xsa, s=20, alpha=0.65, color=C_BLUE, edgecolor="#FFFFFF", linewidth=0.35, zorder=3)
            corr = float(np.corrcoef(xoa, xsa)[0, 1]) if np.std(xoa) > 1e-12 and np.std(xsa) > 1e-12 else 0.0
            stats["swap_corr"] = round(corr, 4)
            ax_b.set_xlim(-lim, lim)
            ax_b.set_ylim(-lim, lim)
            ax_b.text(
                0.96, 0.94,
                f"Pearson r = {corr:+.3f}\nn = {len(xoa)} pairs\nFlipping alleles should negate",
                transform=ax_b.transAxes, ha="right", va="top", fontsize=6.5, color=INK,
                bbox={"facecolor": BG_PANEL, "edgecolor": "none", "alpha": 0.90, "pad": 2.0},
            )
            ax_b.legend(loc="lower left", fontsize=6.7, frameon=True, facecolor=BG_PANEL, edgecolor="none", framealpha=0.92)
            ax_b.set_xlabel("Original Edit (Ref → Alt)")
            ax_b.set_ylabel("Reversed Edit (Alt → Ref)")
            ax_b.set_title("b  Track 3A: Ref/Alt Symmetry Check", loc="left", pad=10)
        else:
            ax_b.text(0.5, 0.5, "Swap pairs unavailable", ha="center", va="center", color=INK_MUTED, transform=ax_b.transAxes)
            ax_b.set_title("b  Track 3A: Ref/Alt Symmetry Check", loc="left", pad=10)
    else:
        ax_b.text(0.5, 0.5, "No Track 3A swap output", ha="center", va="center", color=INK_MUTED, transform=ax_b.transAxes)
        ax_b.set_title("b  Track 3A: Ref/Alt Symmetry Check", loc="left", pad=10)

    # Panel c: Track 3B Single-Locus 30 kb Gazing Browser (matches Aim 2 Panel a pyGenomeTracks language)
    if p3b_h.exists():
        hf = pd.read_parquet(p3b_h)
        if {"rel_start_bp", "rel_end_bp"}.issubset(hf.columns) and len(hf) >= 5:
            stats["n_hypotheses"] = int(len(hf))
            ex_df_3b = (
                pd.read_parquet(showcase_3b / "gazing_exons.parquet")
                if showcase_3b is not None and (showcase_3b / "gazing_exons.parquet").exists()
                else pd.DataFrame()
            )
            ex_cnt_3b = ex_df_3b["locus_id"].astype(str).value_counts().to_dict() if len(ex_df_3b) and "locus_id" in ex_df_3b.columns else {}
            if "locus_id" in hf.columns:
                loc_vc = hf["locus_id"].astype(str).value_counts().to_dict()
                top_lid = max(loc_vc, key=lambda k: loc_vc[k] + min(int(ex_cnt_3b.get(k, 0)), 8) * 0.5)
                loc_hf = hf[hf["locus_id"].astype(str) == top_lid].copy()
            else:
                top_lid = "All Loci"
                loc_hf = hf.head(16).copy()

            loc_exons: list[tuple[int, int]] = []
            if len(ex_df_3b) and "locus_id" in ex_df_3b.columns:
                sub_ex = ex_df_3b[ex_df_3b["locus_id"].astype(str) == top_lid]
                loc_exons = [(int(r["rel_start_bp"]), int(r["rel_end_bp"])) for _, r in sub_ex.iterrows()]

            hcol = next((c for c in ("hypothesis_score", "score", "confidence") if c in loc_hf.columns), None)
            raw_sc = pd.to_numeric(loc_hf[hcol], errors="coerce").to_numpy(dtype=float) if hcol else np.full(len(loc_hf), 0.7)
            raw_sc = np.where(np.isfinite(raw_sc), raw_sc, 0.5)
            max_sc = float(np.max(raw_sc)) if len(raw_sc) else 1.0
            norm_sc = np.clip(raw_sc / max_sc, 0.0, 1.0) if max_sc > 1.05 else np.clip(raw_sc, 0.0, 1.0)

            has_rp = False
            rp_loc = np.full(len(loc_hf), 0.5)
            if "pred_relaxed_prob" in hf.columns:
                rp_all = pd.to_numeric(hf["pred_relaxed_prob"], errors="coerce").to_numpy(dtype=float)
                ok_rp = np.isfinite(rp_all)
                if int(ok_rp.sum()) >= 10 and float(np.std(rp_all[ok_rp])) > 1e-4:
                    med_rp = float(np.median(rp_all[ok_rp]))
                    rp_loc = pd.to_numeric(loc_hf["pred_relaxed_prob"], errors="coerce").to_numpy(dtype=float)
                    has_rp = True
                else:
                    med_rp = 0.5
            else:
                med_rp = 0.5

            x_kb = np.linspace(-15.0, 15.0, 1200)
            sig_safe = np.zeros_like(x_kb)
            sig_cons = np.zeros_like(x_kb)
            for idx_h, (_, row_h) in enumerate(loc_hf.iterrows()):
                s_bp = float(row_h["rel_start_bp"])
                e_bp = float(row_h["rel_end_bp"])
                sc = float(norm_sc[idx_h])
                s_kb = (s_bp - 15000.0) / 1000.0
                e_kb = (e_bp - 15000.0) / 1000.0
                mid_kb = 0.5 * (s_kb + e_kb)
                sigma = max(0.18, 0.5 * max(0.24, e_kb - s_kb) * 0.72)
                env = sc * np.exp(-0.5 * ((x_kb - mid_kb) / sigma) ** 2)
                if has_rp and np.isfinite(rp_loc[idx_h]) and rp_loc[idx_h] < med_rp:
                    np.maximum(sig_cons, env, out=sig_cons)
                else:
                    np.maximum(sig_safe, env, out=sig_safe)

            ax_c.axhline(0.0, color=SPINE_COLOR, linewidth=0.85, zorder=1)
            ax_c.axvline(0.0, color=C_GRAY, linestyle=":", linewidth=1.0, zorder=1)
            leg_c: list[Any] = []
            if np.max(sig_safe) > 0.0:
                ax_c.fill_between(x_kb, 0.0, sig_safe, color=C_BLUE, alpha=0.45, linewidth=0.0, zorder=2)
                ax_c.plot(x_kb, sig_safe, color=C_SLATE, linewidth=1.15, zorder=3)
                leg_c.append(Patch(facecolor=C_BLUE, edgecolor=C_SLATE, linewidth=0.7, alpha=0.70, label="Relaxed / Safe" if has_rp else "Candidate Region"))
            if np.max(sig_cons) > 0.0:
                ax_c.fill_between(x_kb, 0.0, sig_cons, color=C_CORAL, alpha=0.48, linewidth=0.0, zorder=3)
                ax_c.plot(x_kb, sig_cons, color="#9E4C3B", linewidth=1.05, zorder=4)
                leg_c.append(Patch(facecolor=C_CORAL, edgecolor="#9E4C3B", linewidth=0.7, alpha=0.72, label="Constrained"))

            if loc_exons:
                ex_s = sorted(loc_exons)
                ax_c.plot([(ex_s[0][0] - 15000.0) / 1000.0, (ex_s[-1][1] - 15000.0) / 1000.0], [-0.14, -0.14], color="#9AA3A6", linewidth=0.85, zorder=1)
                for es, ee in ex_s:
                    ax_c.plot([(es - 15000.0) / 1000.0, (ee - 15000.0) / 1000.0], [-0.14, -0.14], color="#6C7578", linewidth=5.2, solid_capstyle="butt", zorder=2)
                leg_c.append(Patch(facecolor="#6C7578", label="Exon"))
                ax_c.text(-14.9, -0.14, "Exon", va="center", ha="left", fontsize=5.8, color=INK_MUTED, bbox={"facecolor": BG_PANEL, "edgecolor": "none", "pad": 0.4, "alpha": 0.85})

            ax_c.set_xlim(-15.2, 15.2)
            ax_c.set_ylim(-0.24 if loc_exons else -0.04, 1.12)
            ax_c.set_yticks([0.0, 0.5, 1.0])
            ax_c.set_ylabel("Hypothesis Score")
            ax_c.spines["top"].set_visible(False)
            ax_c.spines["right"].set_visible(False)
            ax_c.spines["left"].set_color(SPINE_COLOR)
            ax_c.spines["bottom"].set_color(SPINE_COLOR)
            ax_c.grid(axis="x", color=GRID_COLOR, linewidth=0.6, zorder=0)
            if leg_c:
                ax_c.legend(handles=leg_c, ncol=3, fontsize=6.2, loc="upper right", frameon=True, facecolor=BG_PANEL, edgecolor="none", framealpha=0.92)
            short_lid = top_lid if len(top_lid) <= 16 else f"Locus {top_lid[-6:]}"
            ax_c.set_xlabel("Distance from TSS (kb)")
            ax_c.set_title(f"c  Track 3B: 30 kb Gazing Locus ({short_lid}, n={len(loc_hf)})", loc="left", pad=10)
        else:
            ax_c.text(0.5, 0.5, "Insufficient hypotheses", ha="center", va="center", color=INK_MUTED, transform=ax_c.transAxes)
            ax_c.set_title("c  Track 3B: 30 kb Gazing Locus", loc="left", pad=10)
    else:
        ax_c.text(0.5, 0.5, "No Track 3B gazing output", ha="center", va="center", color=INK_MUTED, transform=ax_c.transAxes)
        ax_c.set_title("c  Track 3B: 30 kb Gazing Locus", loc="left", pad=10)

    # Panel d: Track 3B CRISPR Editing Priority by Genomic Region (4 clean categories + median bars)
    _style_clean(ax_d, "y")
    z_palette = {"FORBIDDEN": C_CORAL, "LOCKED": C_CORAL, "TUNABLE": C_BLUE, "PARTIAL": C_OCHRE, "BUFFERED": C_OCHRE, "RELAXED": C_SLATE}
    if p3b_t.exists():
        tf = pd.read_parquet(p3b_t)
        ecol = next((c for c in ("priority_score", "pred_effect", "abs_effect", "score") if c in tf.columns), None)
        if ecol is not None and len(tf) >= 5:
            cr_meta_p = (showcase_3b / "crispr_candidates.parquet") if showcase_3b is not None else None
            merged = tf.copy()
            has_pos = False
            if cr_meta_p is not None and cr_meta_p.exists() and "candidate_id" in merged.columns:
                cr_m = pd.read_parquet(cr_meta_p)
                if {"candidate_id", "dist_to_tss_bp"}.issubset(cr_m.columns):
                    keep_cr = [c for c in ("candidate_id", "dist_to_tss_bp", "edit_len_bp", "edit_type") if c in cr_m.columns]
                    merged["candidate_id"] = merged["candidate_id"].astype(str)
                    cr_m["candidate_id"] = cr_m["candidate_id"].astype(str)
                    merged = merged.merge(cr_m[keep_cr].drop_duplicates("candidate_id"), on="candidate_id", how="left")
                    has_pos = merged["dist_to_tss_bp"].notna().sum() >= 5

            vals = pd.to_numeric(merged[ecol], errors="coerce").to_numpy(dtype=float)
            ok = np.isfinite(vals)
            zones = (
                merged.loc[ok, "pred_zone"].astype(str).str.upper().tolist()
                if "pred_zone" in merged.columns
                else ["TUNABLE"] * int(ok.sum())
            )
            z_cnt: dict[str, int] = {}
            for z in zones:
                z_cnt[z] = z_cnt.get(z, 0) + 1
            stats["crispr_zones"] = z_cnt
            handles = [Patch(facecolor=z_palette.get(z, C_SLATE), label=f"{z.title()} ({c})") for z, c in sorted(z_cnt.items())]

            if has_pos:
                dist_bp = pd.to_numeric(merged.loc[ok, "dist_to_tss_bp"], errors="coerce").to_numpy(dtype=float)
                ok2 = np.isfinite(dist_bp)
                d_ok = dist_bp[ok2]
                y_ok = vals[ok][ok2]
                z_ok = [zones[i] for i, flag in enumerate(ok2) if flag]

                reg_specs = [
                    ("Distal\n(≤ -1.5 kb)", d_ok <= -1500.0),
                    ("Proximal\n(-1.5 to -0.4 kb)", (d_ok > -1500.0) & (d_ok <= -400.0)),
                    ("Core Prom\n(-0.4 to 0 kb)", (d_ok > -400.0) & (d_ok <= 0.0)),
                    ("Gene Body\n(> 0 kb)", d_ok > 0.0),
                ]
                active_regs = [(lbl, msk) for lbl, msk in reg_specs if int(msk.sum()) > 0]
                rng = np.random.default_rng(7)
                for xi, (_lbl, msk) in enumerate(active_regs):
                    ys_r = y_ok[msk]
                    idxs = np.where(msk)[0]
                    cs_r = [z_palette.get(z_ok[j], C_SLATE) for j in idxs]
                    xj = xi + rng.uniform(-0.19, 0.19, size=len(ys_r))
                    ax_d.scatter(xj, ys_r, s=34, c=cs_r, alpha=0.84, edgecolor="#FFFFFF", linewidth=0.55, zorder=3)
                    med_y = float(np.median(ys_r))
                    ax_d.plot([xi - 0.25, xi + 0.25], [med_y, med_y], color=C_SLATE, linewidth=2.1, solid_capstyle="round", zorder=4)

                ax_d.set_xticks(np.arange(len(active_regs)))
                ax_d.set_xticklabels([lbl for lbl, _ in active_regs], fontsize=7.0)
                ax_d.set_xlim(-0.55, len(active_regs) - 0.45)
                ypad = max(0.05, (float(np.max(y_ok)) - float(np.min(y_ok))) * 0.16)
                ax_d.set_ylim(float(np.min(y_ok)) - ypad, float(np.max(y_ok)) + ypad * 1.45)
                handles_all = handles + [plt.Line2D([0], [0], color=C_SLATE, linewidth=2.1, label="Region median")]
                ax_d.legend(handles=handles_all, loc="upper right", ncol=2, fontsize=6.1, frameon=True, facecolor=BG_PANEL, edgecolor="none", framealpha=0.92)
                ax_d.set_xlabel(f"Genomic Region Relative to TSS (n={int(ok2.sum())} edits)")
                ax_d.set_ylabel("Editing Priority Score")
                ax_d.set_title("d  Track 3B: CRISPR Editing Priority by Region", loc="left", pad=10)
            else:
                vals_ok = vals[ok]
                order = np.argsort(vals_ok)
                xs = np.arange(len(vals_ok))
                colors = [z_palette.get(zones[i], C_SLATE) for i in order]
                ax_d.scatter(xs, vals_ok[order], s=26, c=colors, alpha=0.86, edgecolor="#FFFFFF", linewidth=0.4, zorder=3)
                ax_d.legend(handles=handles, loc="upper left", fontsize=6.7, frameon=True, facecolor=BG_PANEL, edgecolor="none", framealpha=0.92)
                ax_d.set_xlabel(f"Ranked CRISPR Edit Candidates (n={len(vals_ok)})")
                ax_d.set_ylabel("Editing Priority Score")
                ax_d.set_title("d  Track 3B: CRISPR 3-Zone Editing Map", loc="left", pad=10)
        else:
            ax_d.text(0.5, 0.5, "Insufficient CRISPR output", ha="center", va="center", color=INK_MUTED, transform=ax_d.transAxes)
            ax_d.set_title("d  Track 3B: CRISPR Editing Priority by Region", loc="left", pad=10)
    else:
        ax_d.text(0.5, 0.5, "No Track 3B CRISPR output", ha="center", va="center", color=INK_MUTED, transform=ax_d.transAxes)
        ax_d.set_title("d  Track 3B: CRISPR Editing Priority by Region", loc="left", pad=10)
    return stats


def generate_bio_result(sub_id: str, force_infer: bool = False, render_only: bool = False) -> dict[str, Any]:
    conn = sqlite3.connect(str(DB_PATH), timeout=20.0)
    conn.row_factory = sqlite3.Row
    try:
        row = conn.execute("SELECT * FROM submissions WHERE id = ?", (sub_id,)).fetchone()
    finally:
        conn.close()
    if row is None:
        raise ValueError(f"Submission not found: {sub_id}")

    sub = dict(row)
    task_id = sub["task_id"]
    model_disp = (sub.get("model_name") or sub.get("agent_name") or "Model").strip()
    script_abs = PROJECT_ROOT / sub["script_path"]
    sub_dir = SUBMISSIONS_DIR / sub_id
    pred_dir = sub_dir / "bio_preds"
    png_path = sub_dir / "figure_bio.png"
    qa_path = sub_dir / "bio_qa.json"

    showcases = ensure_showcase_inputs()
    infer_err = ""
    if not render_only and (force_infer or not _has_existing_preds(task_id, pred_dir)):
        if not script_abs.exists():
            return {"passed": False, "error": f"Missing script: {script_abs}"}
        if task_id == "aim1":
            ok, infer_err = _run_solver(script_abs, AIM1_TRAIN, showcases["aim1_at"], pred_dir, timeout_sec=360)
        elif task_id == "aim2":
            ok, infer_err = _run_solver(script_abs, AIM2_TRAIN, showcases["aim2_rice"], pred_dir, timeout_sec=360)
        elif task_id == "aim3":
            ok_a, err_a = _run_solver(script_abs, AIM3A_TRAIN, showcases["aim3_3a"], pred_dir / "3a", timeout_sec=360)
            ok_b, err_b = _run_solver(script_abs, AIM3B_TRAIN, showcases["aim3_3b"], pred_dir / "3b", timeout_sec=360)
            ok = ok_a or ok_b
            infer_err = " | ".join(x for x in (err_a if not ok_a else "", err_b if not ok_b else "") if x)
        else:
            return {"passed": False, "error": f"Unsupported task_id: {task_id}"}
        if not ok and not _has_existing_preds(task_id, pred_dir):
            payload = {"sub_id": sub_id, "task_id": task_id, "model_name": model_disp, "passed": False, "error": infer_err}
            qa_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            return payload

    _setup_rc()
    if task_id == "aim1":
        fig = plt.figure(figsize=(12.2, 4.35), dpi=200)
        bio_stats = _render_aim1_bio(fig, pred_dir, showcases["aim1_at"])
        title = f"Aim 1 Biological Outputs  |  {model_disp}  |  Arabidopsis thaliana (Labels Stripped)"
    elif task_id == "aim2":
        fig = plt.figure(figsize=(12.2, 4.35), dpi=200)
        bio_stats = _render_aim2_bio(fig, pred_dir, showcases["aim2_rice"])
        title = f"Aim 2 Biological Outputs  |  {model_disp}  |  Oryza sativa 80-Locus Closed-Book"
    else:
        fig = plt.figure(figsize=(11.8, 7.25), dpi=200)
        bio_stats = _render_aim3_bio(fig, pred_dir, showcases["aim3_3a"], showcases["aim3_3b"])
        title = f"Aim 3 Biological Outputs  |  {model_disp}  |  Public Variant & CRISPR Showcase"

    fig.suptitle(title, fontsize=11.4, fontweight="bold", color=INK, x=0.50, y=0.975)

    layout_res = audit_matplotlib_layout(fig)
    fig.savefig(str(png_path), dpi=200, bbox_inches="tight", pad_inches=0.18, facecolor=BG_CANVAS)
    plt.close(fig)

    l1_res = audit_l1_visual_engineering(png_path)
    l2_res = audit_plot_honesty_ast(Path(__file__).read_text(encoding="utf-8"))
    l3_res = audit_l3_bio_truth_and_layout(manifest={"layout_audit": layout_res}, require_layout_audit=True)
    overall_passed = bool(l1_res.get("passed")) and bool(l2_res.get("passed")) and bool(l3_res.get("passed"))

    qa_payload = {
        "sub_id": sub_id,
        "task_id": task_id,
        "model_name": model_disp,
        "figure_file": "figure_bio.png",
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "passed": overall_passed,
        "bio_stats": bio_stats,
        "infer_note": infer_err,
        "layers": {
            "L1": {
                "passed": bool(l1_res.get("passed")),
                "mean_sat": l1_res.get("mean_sat"),
                "mean_val": l1_res.get("mean_val"),
                "blank_margins": l1_res.get("blank_margins"),
                "red_green_collision": l1_res.get("red_green_collision"),
                "reasons": l1_res.get("reasons", []),
            },
            "L2": {"passed": bool(l2_res.get("passed")), "reasons": l2_res.get("reasons", [])},
            "L3": {
                "passed": bool(l3_res.get("passed")),
                "text_overlap_count": layout_res.get("text_overlap_count", 0),
                "canvas_clip_count": layout_res.get("canvas_clip_count", 0),
                "refline_overlap_count": layout_res.get("refline_overlap_count", 0),
                "dirty_labels": layout_res.get("dirty_labels", []),
                "reasons": l3_res.get("reasons", []),
            },
        },
    }
    qa_path.write_text(json.dumps(qa_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return qa_payload


def _get_leaderboard_best_ids(season: str = "S3") -> list[tuple[str, str, str, float]]:
    ref_agents = ("official-baseline", "blind-solver-ref", "agront-1b-ref")
    conn = sqlite3.connect(str(DB_PATH), timeout=20.0)
    conn.row_factory = sqlite3.Row
    out: list[tuple[str, str, str, float]] = []
    for tid in ("aim1", "aim2", "aim3"):
        rows = conn.execute(
            "SELECT id, model_name, agent_name, score_100 FROM submissions "
            "WHERE task_id=? AND status='done' AND COALESCE(season,'S1')=? "
            "ORDER BY score_100 DESC",
            (tid, season.upper()),
        ).fetchall()
        seen: set[str] = set()
        for r in rows:
            if (r["agent_name"] or "") in ref_agents:
                continue
            m = (r["model_name"] or r["agent_name"] or "").strip()
            if m not in seen:
                seen.add(m)
                out.append((tid, m, r["id"], float(r["score_100"] or 0.0)))
    # Also include Aim 3 R3 champion (sub_20261225_035452_3cb816) if tied at 61.11
    if not any(x[2] == "sub_20261225_035452_3cb816" for x in out):
        r3 = conn.execute("SELECT id, model_name, score_100 FROM submissions WHERE id='sub_20261225_035452_3cb816'").fetchone()
        if r3:
            out.append(("aim3", f"{r3['model_name']} R3", r3["id"], float(r3["score_100"] or 0.0)))
    conn.close()
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Real biological-output figure renderer + S4 L1-L3 QA")
    parser.add_argument("--sub-id", default="", help="Render single submission ID")
    parser.add_argument("--leaderboard-best", action="store_true", help="Render best submission per model across all 3 Aims")
    parser.add_argument("--force-infer", action="store_true", help="Re-run solver inference even if bio_preds exists")
    parser.add_argument("--render-only", action="store_true", help="Re-render PNG from existing bio_preds without inference")
    parser.add_argument("--season", default="S3", help="Season filter (default: S3)")
    args = parser.parse_args()

    if args.sub_id:
        res = generate_bio_result(args.sub_id, force_infer=args.force_infer, render_only=args.render_only)
        print(json.dumps(res, ensure_ascii=False))
        return 0

    if args.leaderboard_best:
        targets = _get_leaderboard_best_ids(args.season)
        print(f"Rendering biological outputs for {len(targets)} leaderboard submissions...", flush=True)
        n_ok, n_warn = 0, 0
        for tid, m, sid, sc in targets:
            res = generate_bio_result(sid, force_infer=args.force_infer, render_only=args.render_only)
            ok = bool(res.get("passed"))
            if ok:
                n_ok += 1
            else:
                n_warn += 1
            if "layers" in res:
                l1 = res["layers"]["L1"]["reasons"]
                l2 = res["layers"]["L2"]["reasons"]
                l3 = res["layers"]["L3"]["reasons"]
                print(f"[{'PASS' if ok else 'WARN'}] {tid} | {m:24s} | {sid} | {sc:6.2f} | L1={l1} L2={l2} L3={l3} stats={res.get('bio_stats')}", flush=True)
            else:
                print(f"[ERR ] {tid} | {m:24s} | {sid} | {sc:6.2f} | err={res.get('error','')[:180]}", flush=True)
        print(f"Summary: total={len(targets)} pass={n_ok} warn_or_err={n_warn}", flush=True)
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
