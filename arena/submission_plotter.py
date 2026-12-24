#!/usr/bin/env python3
"""S4 publication-grade per-submission diagnostic figure generator & L1-L3 QA runner.

MUST be run with a Python environment that has matplotlib + Pillow (e.g. /usr/bin/python3).
Generates Nature Plants / Morandi palette diagnostic figures from real raw_report_json
stored in arena/arena.db and writes:
  - arena/submissions/<sub_id>/figure_s4.png
  - arena/submissions/<sub_id>/figure_qa.json

Strict S4 rules enforced:
  - Zero silent zero-imputation (.fillna(0) / np.nan_to_num forbidden)
  - Non-bar-soup diverse layouts (lollipops, dumbbells, paired dot-plots)
  - Clean publication labels (no raw snake_case or sp_XX identifiers)
  - Embedded L1 (audit_figure.py), L2 (AST honesty), and L3 (render-tree layout) checks
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import numpy as np

ARENA_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = ARENA_DIR.parent
DB_PATH = ARENA_DIR / "arena.db"
SUBMISSIONS_DIR = ARENA_DIR / "submissions"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from verifier.figure_qa_layers import (
    audit_l1_visual_engineering,
    audit_l3_bio_truth_and_layout,
    audit_matplotlib_layout,
    audit_plot_honesty_ast,
)

# Nature Plants / Morandi low-saturation mineral palette (saturation << 0.58)
BG_CANVAS = "#FAF9F6"
BG_PANEL = "#FFFFFF"
INK = "#2A322F"
INK_MUTED = "#5A6560"
GRID_COLOR = "#E5E2DC"
SPINE_COLOR = "#C8C3B9"

C_SLATE = "#2F4858"
C_SAGE = "#5E8C75"
C_BLUE = "#7FA6B8"
C_CORAL = "#C46A55"
C_OCHRE = "#C9A461"
C_PLUM = "#746B8E"
C_GRAY = "#9EA39F"

PILLAR_META: dict[str, list[tuple[str, str, float]]] = {
    "aim1": [
        ("P1", "Synteny Ohnolog", 25.0),
        ("P2", "WGD Absolute Dating", 25.0),
        ("P3", "Sister Topology", 25.0),
        ("P4", "SSD & Cell Dosage", 15.0),
        ("P5", "Shuffle Gate", 10.0),
    ],
    "aim2": [
        ("P1", "Cross-Clade CRE", 25.0),
        ("P2", "Unseen DNA Only", 20.0),
        ("P3", "3D Loop-CRE (1:1)", 20.0),
        ("P4", "Active TE-CRE", 20.0),
        ("P5", "50-bp Shuffle Gate", 15.0),
    ],
    "aim3": [
        ("P1", "3A caQTL & TE-6", 20.0),
        ("P2", "3A MPRA & eQTL", 20.0),
        ("P3", "3B Gazing & TE", 20.0),
        ("P4", "3B CRISPR 3-Zone", 25.0),
        ("P5", "Dual-Track Gates", 15.0),
    ],
}

SPECIES_LABEL_MAP = {
    "monocot_dev_A": "Monocot A",
    "monocot_dev_B": "Monocot B",
    "dicot_dev_A": "Dicot A",
    "monocot_priv_A": "Monocot P1",
    "monocot_priv_B": "Monocot P2",
    "dicot_priv_A": "Dicot P1",
}


def _clean_species_label(key: str) -> str:
    if key in SPECIES_LABEL_MAP:
        return SPECIES_LABEL_MAP[key]
    if key.startswith("sp_") and key[3:].isdigit():
        return f"Lineage {int(key[3:]):02d}"
    return key.replace("_", " ").title()


def _setup_rc() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.0,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.0,
            "axes.edgecolor": SPINE_COLOR,
            "axes.linewidth": 0.85,
            "xtick.color": INK_MUTED,
            "ytick.color": INK,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.5,
            "figure.facecolor": BG_CANVAS,
            "axes.facecolor": BG_PANEL,
            "savefig.facecolor": BG_CANVAS,
            "text.color": INK,
        }
    )


def _style_ax(ax: plt.Axes, grid_axis: str = "x") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SPINE_COLOR)
    ax.spines["bottom"].set_color(SPINE_COLOR)
    ax.grid(axis=grid_axis, color=GRID_COLOR, linewidth=0.7, linestyle="-", zorder=0)
    ax.set_axisbelow(True)


def _safe_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(f):
        return None
    return f


def _pillar_pct_color(pct: float) -> str:
    if pct >= 75.0:
        return C_SAGE
    if pct >= 45.0:
        return C_BLUE
    return C_CORAL


def _draw_pillar_lollipop(
    ax: plt.Axes,
    task_id: str,
    pillars: dict[str, Any],
    title: str = "Pillar Breakdown (% of Max)",
) -> None:
    _style_ax(ax, "x")
    meta = PILLAR_META.get(task_id, [])
    labels: list[str] = []
    pcts: list[float] = []
    texts: list[str] = []
    colors: list[str] = []

    for key, name, mx in meta:
        val = _safe_float(pillars.get(key))
        if val is None:
            continue
        pct = max(0.0, min(100.0, (val / mx) * 100.0)) if mx > 0 else 0.0
        labels.append(f"{key} {name}")
        pcts.append(pct)
        texts.append(f"{val:.2f} / {mx:.0f}")
        colors.append(_pillar_pct_color(pct))

    if not labels:
        ax.text(0.5, 0.5, "No pillar data recorded", ha="center", va="center", color=INK_MUTED, transform=ax.transAxes)
        ax.set_title(title, loc="left", pad=10)
        return

    y = np.arange(len(labels))[::-1]
    ax.hlines(y, 0.0, pcts, color=GRID_COLOR, linewidth=2.6, zorder=1)
    for yi, pi, ci in zip(y, pcts, colors):
        ax.plot([0.0, pi], [yi, yi], color=ci, linewidth=2.6, alpha=0.72, zorder=2)
        ax.scatter([pi], [yi], s=78, color=ci, edgecolor="#FFFFFF", linewidth=1.1, zorder=3)

    for yi, pi, txt in zip(y, pcts, texts):
        ax.text(min(100.0, pi) + 2.6, yi, txt, va="center", ha="left", fontsize=8.0, color=INK, fontweight="medium")

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlim(-2.0, 128.0)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Attained Share of Pillar Maximum (%)")
    ax.set_title(title, loc="left", pad=10)
    ax.set_ylim(-0.6, len(labels) - 0.4)


def _render_aim1(fig: plt.Figure, sub: dict[str, Any], rep: dict[str, Any], pillars: dict[str, Any]) -> None:
    ax1, ax2 = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.18, 1.0], "wspace": 0.44})

    # Panel A: Per-lineage score horizontal lollipop
    _style_ax(ax1, "x")
    ps = rep.get("per_species") if isinstance(rep.get("per_species"), dict) else {}
    entries: list[tuple[str, float]] = []
    for k, v in ps.items():
        if isinstance(v, dict):
            sc = _safe_float(v.get("score_100"))
            if sc is not None:
                entries.append((_clean_species_label(k), sc))
    entries.sort(key=lambda x: x[1])

    if entries:
        names = [e[0] for e in entries]
        scores = [e[1] for e in entries]
        y = np.arange(len(entries))
        arith = _safe_float(rep.get("arithmetic_mean"))
        w25 = _safe_float(rep.get("worst_25pct_mean"))

        # Vertical reference lines (avoid text touching them)
        if w25 is not None:
            ax1.axvline(w25, color=C_OCHRE, linestyle="--", linewidth=1.25, zorder=1, label=f"Worst 25% ({w25:.1f})")
        if arith is not None:
            ax1.axvline(arith, color=C_SLATE, linestyle=":", linewidth=1.35, zorder=1, label=f"Mean ({arith:.1f})")

        max_sc = max(scores)
        col_x = max(104.5, max_sc + 5.5)
        for yi, sc in zip(y, scores):
            col = C_SAGE if (arith is not None and sc >= arith) else (C_CORAL if (w25 is not None and sc <= w25) else C_BLUE)
            ax1.plot([0.0, sc], [yi, yi], color=col, linewidth=2.2, alpha=0.68, zorder=2)
            ax1.scatter([sc], [yi], s=58, color=col, edgecolor="#FFFFFF", linewidth=0.9, zorder=3)
            ax1.text(col_x, yi, f"{sc:.1f}", va="center", ha="left", fontsize=7.6, color=INK)

        ax1.set_yticks(y)
        ax1.set_yticklabels(names, fontsize=8.0)
        ax1.set_xlim(0.0, col_x + 11.5)
        ax1.set_xticks([0, 20, 40, 60, 80, 100])
        ax1.set_ylim(-0.7, len(entries) - 0.3)
        ax1.set_xlabel("Per-Lineage Score (0–100)")
        ax1.set_title("A. Per-Lineage WGD Dating & Dosage Scores", loc="left", pad=18)
        if arith is not None or w25 is not None:
            ax1.legend(
                loc="lower left",
                bbox_to_anchor=(0.0, 1.00),
                ncol=2,
                frameon=False,
                fontsize=7.6,
                handlelength=1.8,
                columnspacing=1.2,
            )
    else:
        ax1.text(0.5, 0.5, "Per-lineage metrics unavailable", ha="center", va="center", color=INK_MUTED, transform=ax1.transAxes)
        ax1.set_title("A. Per-Lineage WGD Scores", loc="left", pad=10)

    # Panel B: P1-P5 lollipop
    _draw_pillar_lollipop(ax2, "aim1", pillars, title="B. Pillar Breakdown (% of Max)")


def _render_aim2(fig: plt.Figure, sub: dict[str, Any], rep: dict[str, Any], pillars: dict[str, Any]) -> None:
    ax1, ax2 = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.15, 1.05], "wspace": 0.42})

    metrics = rep.get("metrics") if isinstance(rep.get("metrics"), dict) else {}
    sp_keys = [k for k in metrics.keys() if isinstance(metrics.get(k), dict)]

    # Panel A: Dumbbell connected dot plot for Precision / Recall / F1 / Base-pair F1
    _style_ax(ax1, "x")
    metric_defs = [
        ("precision", "Precision", C_BLUE, "o"),
        ("recall", "Recall", C_SAGE, "s"),
        ("f1", "F1 Score", C_SLATE, "D"),
        ("bp_f1", "Base-Pair F1", C_OCHRE, "^"),
    ]
    if sp_keys:
        y = np.arange(len(sp_keys))[::-1]
        for yi, sk in zip(y, sp_keys):
            m = metrics[sk]
            vals = [v for v in (_safe_float(m.get(mk)) for mk, _, _, _ in metric_defs) if v is not None]
            if len(vals) >= 2:
                ax1.plot([min(vals), max(vals)], [yi, yi], color="#C8C3B9", linewidth=2.6, zorder=1)
            for mk, _, col, marker in metric_defs:
                v = _safe_float(m.get(mk))
                if v is not None:
                    ax1.scatter([v], [yi], s=74, color=col, marker=marker, edgecolor="#FFFFFF", linewidth=0.9, zorder=3)

        ax1.set_yticks(y)
        ax1.set_yticklabels([_clean_species_label(k) for k in sp_keys], fontsize=8.8)
        all_v = [
            _safe_float(metrics[sk].get(mk))
            for sk in sp_keys
            for mk, _, _, _ in metric_defs
        ]
        all_v_f = [v for v in all_v if v is not None]
        x_hi = min(1.05, max(0.50, (max(all_v_f) if all_v_f else 0.4) + 0.14))
        ax1.set_xlim(-0.02, x_hi)
        ax1.set_ylim(-0.6, len(sp_keys) - 0.4)
        ax1.set_xlabel("Score (0–1)")
        ax1.set_title("A. Blind Species CRE Detection Metrics", loc="left", pad=24)

        handles = [
            mlines.Line2D([], [], color=col, marker=marker, linestyle="None", markersize=6.4, label=lbl)
            for _, lbl, col, marker in metric_defs
        ]
        ax1.legend(
            handles=handles,
            loc="lower left",
            bbox_to_anchor=(-0.02, 1.005),
            ncol=4,
            frameon=False,
            fontsize=7.2,
            columnspacing=0.85,
            handletextpad=0.35,
        )
    else:
        ax1.text(0.5, 0.5, "Per-species metrics unavailable", ha="center", va="center", color=INK_MUTED, transform=ax1.transAxes)
        ax1.set_title("A. Blind Species CRE Metrics", loc="left", pad=10)

    # Panel B: 3D Loop-CRE & TE-CRE separation + P5 shuffle drop
    _style_ax(ax2, "x")
    diag_rows: list[tuple[str, float, float | None, str]] = []
    # Aggregate across available species cleanly (no zero-imputation)
    def _mean_key(key: str) -> float | None:
        vs = [_safe_float(metrics[sk].get(key)) for sk in sp_keys]
        vs_f = [v for v in vs if v is not None]
        return float(np.mean(vs_f)) if vs_f else None

    for key, label, col in [
        ("loop_cre_recall", "3D Loop-CRE Recall", C_PLUM),
        ("distal_prec", "Distal Precision", C_BLUE),
        ("dark_recall", "Dark-CRE Recall", C_SLATE),
        ("te_active_recall", "Active TE Recall", C_SAGE),
        ("te_dead_fpr", "Dead TE FPR", C_CORAL),
    ]:
        mv = _mean_key(key)
        if mv is not None:
            diag_rows.append((label, mv, None, col))

    shuf = rep.get("shuffle_gate") if isinstance(rep.get("shuffle_gate"), dict) else {}
    for sk_probe, lbl in [("monocot_probe", "Monocot Shuffle Drop"), ("dicot_probe", "Dicot Shuffle Drop")]:
        pr = shuf.get(sk_probe) if isinstance(shuf.get(sk_probe), dict) else {}
        drop = _safe_float(pr.get("shuf_f1_drop_rel"))
        if drop is not None:
            diag_rows.append((lbl, max(0.0, min(1.0, drop)), 0.20, C_OCHRE if drop >= 0.20 else C_CORAL))

    if diag_rows:
        y2 = np.arange(len(diag_rows))[::-1]
        for yi, (lbl, val, _, col) in zip(y2, diag_rows):
            ax2.plot([0.0, val], [yi, yi], color=col, linewidth=2.4, alpha=0.68, zorder=2)
            ax2.scatter([val], [yi], s=70, color=col, edgecolor="#FFFFFF", linewidth=0.9, zorder=3)
            ax2.text(val + 0.025, yi, f"{val:.3f}", va="center", ha="left", fontsize=7.9, color=INK)
        ax2.set_yticks(y2)
        ax2.set_yticklabels([r[0] for r in diag_rows], fontsize=8.3)
        ax2.set_xlim(-0.02, 1.18)
        ax2.set_ylim(-0.6, len(diag_rows) - 0.4)
        ax2.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax2.set_xlabel("Mean Rate / Drop Fraction (Lower is better for Dead TE FPR)")
        ax2.set_title("B. Loop-CRE, TE Separation & Shuffle Gate", loc="left", pad=12)
    else:
        _draw_pillar_lollipop(ax2, "aim2", pillars, title="B. Pillar Breakdown (% of Max)")


def _render_aim3(fig: plt.Figure, sub: dict[str, Any], rep: dict[str, Any], pillars: dict[str, Any]) -> None:
    ax1, ax2 = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.05, 1.05], "wspace": 0.48})

    t3a = rep.get("track_3a") if isinstance(rep.get("track_3a"), dict) else {}
    t3b = rep.get("track_3b") if isinstance(rep.get("track_3b"), dict) else {}
    m3a = t3a.get("metrics") if isinstance(t3a.get("metrics"), dict) else {}
    m3b = t3b.get("metrics") if isinstance(t3b.get("metrics"), dict) else {}

    # Panel A: Track 3A (caQTL / MPRA / eQTL / TE-6) dot-lollipop
    _style_ax(ax1, "x")
    items_a: list[tuple[str, float, str]] = []
    nold = m3a.get("maize_nold_5kb") if isinstance(m3a.get("maize_nold_5kb"), dict) else {}
    mpra = m3a.get("plant_mpra_starr_seq") if isinstance(m3a.get("plant_mpra_starr_seq"), dict) else {}
    mfull = m3a.get("maize_full_and_te") if isinstance(m3a.get("maize_full_and_te"), dict) else {}
    eqtl = m3a.get("cross_species_eqtl") if isinstance(m3a.get("cross_species_eqtl"), dict) else {}
    cs = t3a.get("clade_disaggregated_summary") if isinstance(t3a.get("clade_disaggregated_summary"), dict) else {}

    for val, lbl, col in [
        (_safe_float(nold.get("mean_auroc")), "Maize No-LD caQTL", C_SAGE),
        (_safe_float(mfull.get("full_auroc")), "Maize Full caQTL", C_BLUE),
        (_safe_float(mfull.get("macro_te6_auroc")), "TE-6 Macro AUROC", C_OCHRE),
        (_safe_float(mpra.get("auroc")), "Plant MPRA AUROC", C_PLUM),
        (_safe_float(eqtl.get("macro_species_auroc")), "Cross-Species eQTL", C_SLATE),
        (_safe_float(cs.get("rice_eqtl_dir_auroc")), "Rice eQTL Dir.", C_BLUE),
        (_safe_float(cs.get("arabidopsis_eqtl_dir_auroc")), "Arabidopsis eQTL", C_SAGE),
    ]:
        if val is not None:
            items_a.append((lbl, val, col))

    s3a = _safe_float(rep.get("score_3a_100"))
    s3a_tag = f" (Score {s3a:.1f})" if s3a is not None else ""
    if items_a:
        y = np.arange(len(items_a))[::-1]
        ax1.axvline(0.50, color=C_GRAY, linestyle="--", linewidth=1.1, zorder=1)
        for yi, (lbl, val, col) in zip(y, items_a):
            ax1.plot([0.50, val], [yi, yi], color=col, linewidth=2.3, alpha=0.72, zorder=2)
            ax1.scatter([val], [yi], s=70, color=col, edgecolor="#FFFFFF", linewidth=0.9, zorder=3)
            dx = 0.018 if val >= 0.50 else -0.018
            ha = "left" if val >= 0.50 else "right"
            ax1.text(val + dx, yi, f"{val:.3f}", va="center", ha=ha, fontsize=7.9, color=INK)
        ax1.set_yticks(y)
        ax1.set_yticklabels([i[0] for i in items_a], fontsize=8.3)
        lo = min(0.35, min(i[1] for i in items_a) - 0.08)
        hi = max(0.85, max(i[1] for i in items_a) + 0.11)
        ax1.set_xlim(lo, hi)
        ax1.set_ylim(-0.6, len(items_a) - 0.4)
        ax1.set_xlabel("AUROC (Dashed Line = 0.50 Random Baseline)")
        ax1.set_title(f"A. Track 3A: Variant Effect Diagnostics{s3a_tag}", loc="left", pad=12)
    else:
        _draw_pillar_lollipop(ax1, "aim3", pillars, title=f"A. Unified Pillars{s3a_tag}")

    # Panel B: Track 3B (Gazing + 29-Locus CRISPR) dot-lollipop
    _style_ax(ax2, "x")
    items_b: list[tuple[str, float, str]] = []
    for val, lbl, col in [
        (_safe_float(m3b.get("relaxed_auroc")), "Relaxed AUROC", C_SAGE),
        (_safe_float(m3b.get("top25_safe_precision")), "Top-25 Safe Prec.", C_BLUE),
        (_safe_float(m3b.get("crispr_global_auroc")), "CRISPR Global AUROC", C_SLATE),
        (_safe_float(m3b.get("crispr_macro_species_auroc")), "CRISPR Macro Species", C_PLUM),
        (_safe_float(m3b.get("crispr_macro_locus_auroc")), "CRISPR Macro Locus", C_OCHRE),
        (_safe_float(m3b.get("crispr_zone_acc")), "CRISPR 3-Zone Acc.", C_CORAL),
        (_safe_float(m3b.get("exapted_te_cre_recall")), "Exapted TE Recall", C_SAGE),
    ]:
        if val is not None:
            items_b.append((lbl, val, col))

    s3b = _safe_float(rep.get("score_3b_100"))
    s3b_tag = f" (Score {s3b:.1f})" if s3b is not None else ""
    if items_b:
        y2 = np.arange(len(items_b))[::-1]
        for yi, (lbl, val, col) in zip(y2, items_b):
            ax2.plot([0.0, val], [yi, yi], color=col, linewidth=2.3, alpha=0.72, zorder=2)
            ax2.scatter([val], [yi], s=70, color=col, edgecolor="#FFFFFF", linewidth=0.9, zorder=3)
            ax2.text(val + 0.024, yi, f"{val:.3f}", va="center", ha="left", fontsize=7.9, color=INK)
        ax2.set_yticks(y2)
        ax2.set_yticklabels([i[0] for i in items_b], fontsize=8.3)
        ax2.set_xlim(-0.02, 1.08)
        ax2.set_ylim(-0.6, len(items_b) - 0.4)
        ax2.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
        ax2.set_xlabel("Metric Value (0–1)")
        ax2.set_title(f"B. Track 3B: Gazing & CRISPR Diagnostics{s3b_tag}", loc="left", pad=12)
    else:
        _draw_pillar_lollipop(ax2, "aim3", pillars, title=f"B. Track 3B Summary{s3b_tag}")


def render_submission_figure(sub_id: str, force: bool = False) -> dict[str, Any]:
    out_dir = SUBMISSIONS_DIR / sub_id
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / "figure_s4.png"
    qa_path = out_dir / "figure_qa.json"

    if png_path.exists() and qa_path.exists() and not force:
        try:
            return json.loads(qa_path.read_text(encoding="utf-8"))
        except Exception:
            pass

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
    rep = json.loads(sub.get("raw_report_json") or "{}")
    pillars = json.loads(sub.get("pillars_json") or "{}")
    model_disp = (sub.get("model_name") or sub.get("agent_name") or "Model").strip()
    score_val = _safe_float(sub.get("score_100"))
    score_str = f"{score_val:.2f}" if score_val is not None else "N/A"
    gate_str = "GATE FAIL" if sub.get("gate_failed") else "PASS"
    aim_title = {"aim1": "Aim 1", "aim2": "Aim 2", "aim3": "Aim 3"}.get(task_id, task_id.upper())
    split_lbl = str(rep.get("split") or "dev").upper()

    _setup_rc()
    fig = plt.figure(figsize=(11.6, 4.75), dpi=200)
    if task_id == "aim1":
        _render_aim1(fig, sub, rep, pillars)
    elif task_id == "aim2":
        _render_aim2(fig, sub, rep, pillars)
    else:
        _render_aim3(fig, sub, rep, pillars)

    fig.suptitle(
        f"{aim_title} Diagnostic  |  {model_disp}  |  Score {score_str} / 100  [{gate_str}, {split_lbl}]",
        fontsize=11.8,
        fontweight="bold",
        color=INK,
        x=0.50,
        y=0.985,
    )
    fig.subplots_adjust(left=0.145, right=0.975, top=0.815, bottom=0.145, wspace=0.45)

    # L3 render-tree layout audit BEFORE saving
    layout_res = audit_matplotlib_layout(fig)
    fig.savefig(str(png_path), dpi=200, bbox_inches="tight", pad_inches=0.18, facecolor=BG_CANVAS)
    plt.close(fig)

    # L1 visual engineering audit on rendered PNG
    l1_res = audit_l1_visual_engineering(png_path)
    # L2 AST honesty check on this plotter script
    l2_res = audit_plot_honesty_ast(Path(__file__).read_text(encoding="utf-8"))
    # L3 bio truth + layout audit
    l3_res = audit_l3_bio_truth_and_layout(
        manifest={"layout_audit": layout_res},
        require_layout_audit=True,
    )

    overall_passed = bool(l1_res.get("passed")) and bool(l2_res.get("passed")) and bool(l3_res.get("passed"))
    qa_payload: dict[str, Any] = {
        "sub_id": sub_id,
        "task_id": task_id,
        "model_name": model_disp,
        "score_100": score_val,
        "figure_file": "figure_s4.png",
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "passed": overall_passed,
        "layers": {
            "L1": {
                "passed": bool(l1_res.get("passed")),
                "mean_sat": l1_res.get("mean_sat"),
                "mean_val": l1_res.get("mean_val"),
                "blank_margins": l1_res.get("blank_margins"),
                "red_green_collision": l1_res.get("red_green_collision"),
                "reasons": l1_res.get("reasons", []),
            },
            "L2": {
                "passed": bool(l2_res.get("passed")),
                "reasons": l2_res.get("reasons", []),
            },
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


def main() -> int:
    parser = argparse.ArgumentParser(description="S4 per-submission diagnostic plotter + L1-L3 QA")
    parser.add_argument("--sub-id", default="", help="Single submission ID to render")
    parser.add_argument("--backfill", action="store_true", help="Render all done submissions in arena.db")
    parser.add_argument("--season", default="S3", help="Season filter for --backfill (default: S3)")
    parser.add_argument("--force", action="store_true", help="Overwrite existing figures")
    args = parser.parse_args()

    if args.sub_id:
        res = render_submission_figure(args.sub_id, force=True)
        print(json.dumps(res, ensure_ascii=False))
        return 0 if res.get("passed") else 0  # Non-fatal exit so grading record always saves

    if args.backfill:
        conn = sqlite3.connect(str(DB_PATH), timeout=20.0)
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT id, task_id, model_name, score_100 FROM submissions "
            "WHERE status='done' AND COALESCE(season,'S1')=? ORDER BY created_at ASC",
            (args.season.upper(),),
        ).fetchall()
        conn.close()
        n_ok = 0
        n_fail = 0
        for r in rows:
            res = render_submission_figure(r["id"], force=args.force)
            status = "PASS" if res.get("passed") else "WARN"
            if res.get("passed"):
                n_ok += 1
            else:
                n_fail += 1
            l1 = res["layers"]["L1"]
            l3 = res["layers"]["L3"]
            print(
                f"[{status}] {r['id']} | {r['task_id']} | {r['model_name']} | {r['score_100']} | "
                f"L1={l1['reasons']} L2={res['layers']['L2']['reasons']} L3={l3['reasons']}"
            )
        print(f"Summary: total={len(rows)} pass={n_ok} warn={n_fail}")
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
