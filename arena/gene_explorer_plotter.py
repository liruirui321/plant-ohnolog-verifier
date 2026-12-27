#!/usr/bin/env python3
"""On-Demand Single-Gene End-to-End Panorama Plotter (Aim 1 -> Aim 2 -> Aim 3).

Renders a single unified, publication-grade 3-step vertical figure for ANY gene
cached in `arena/gene_explorer_cache/`:
  - Row 1 (Aim 1): Evolutionary origin (WGD Ohnolog / SSD / Singleton), sister copy
                   & GY94-F3x4 Ks / Mya summary + exact 50-metacell scRNA dosage strip.
  - Row 2 (Aim 2): Closed-book 30 kb CRE Browser (`pyGenomeTracks`-style continuous
                   Non-TE CRE & TE-CRE peaks + TE intervals + Exon bars below y=0).
  - Row 3 (Aim 3): Vertically aligned 30 kb Gazing editing windows + CRISPR editing
                   priority lollipops (Forbidden / Tunable / Buffered) with published
                   wet-lab CRISPR alleles highlighted when available.

Runs on /usr/bin/python3 (matplotlib + PIL + numpy).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch, Patch, PathPatch, Rectangle
from matplotlib.path import Path as MplPath
import numpy as np


def _make_scissors_marker() -> MplPath:
    """Crisp pure-vector linear miniature scissors icon (zero emoji, DPI-independent)."""
    verts: list[tuple[float, float]] = []
    codes: list[int] = []
    # Two crossed blades intersecting cleanly near (0, 0.08)
    for (x0, y0), (x1, y1) in [
        ((-0.26, -0.36), (0.48, 0.88)),
        ((0.26, -0.36), (-0.48, 0.88)),
    ]:
        verts.extend([(x0, y0), (x1, y1)])
        codes.extend([MplPath.MOVETO, MplPath.LINETO])
    # Two crisp circular finger-ring handles
    angles = np.linspace(0.0, 2.0 * np.pi, 13)
    for cx, cy, rad in [(-0.42, -0.58, 0.25), (0.42, -0.58, 0.25)]:
        for i, a in enumerate(angles):
            verts.append((cx + rad * float(np.cos(a)), cy + rad * float(np.sin(a))))
            codes.append(MplPath.MOVETO if i == 0 else MplPath.LINETO)
    return MplPath(np.asarray(verts, dtype=float), codes)


SCISSORS_MARKER = _make_scissors_marker()

ARENA_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = ARENA_DIR.parent
CACHE_DIR = ARENA_DIR / "gene_explorer_cache"
DETAILS_DIR = CACHE_DIR / "details"
FIGS_DIR = CACHE_DIR / "figs"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from verifier.figure_qa_layers import (
    audit_l1_visual_engineering,
    audit_l3_bio_truth_and_layout,
    audit_matplotlib_layout,
    audit_plot_honesty_ast,
)

# Nature Plants / Morandi palette
BG_CANVAS = "#FAF9F6"
BG_PANEL = "#FFFFFF"
BG_CARD = "#F2EFE8"
INK = "#262E2B"
INK_MUTED = "#5A6560"
GRID_COLOR = "#E7E4DE"
SPINE_COLOR = "#C8C3B9"

C_SLATE = "#2F4858"
C_SAGE = "#5E8C75"
C_BLUE = "#7FA6B8"
C_CORAL = "#C46A55"
C_OCHRE = "#C9A461"
C_PLUM = "#746B8E"
C_MIST = "#E3DFD7"
C_GRAY = "#9EA39F"

_DETAIL_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_MC_ANN_CACHE: tuple[float, dict[str, Any]] | None = None


def _load_mc_annotations(species: str) -> dict[str, Any] | None:
    global _MC_ANN_CACHE
    ap = CACHE_DIR / "metacell_annotations.json"
    if not ap.exists():
        return None
    mtime = ap.stat().st_mtime
    if _MC_ANN_CACHE is None or _MC_ANN_CACHE[0] != mtime:
        _MC_ANN_CACHE = (mtime, json.loads(ap.read_text(encoding="utf-8")))
    return _MC_ANN_CACHE[1].get(species)


def _setup_rc() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.4,
            "axes.titlesize": 9.4,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.3,
            "axes.edgecolor": SPINE_COLOR,
            "axes.linewidth": 0.75,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": INK_MUTED,
            "ytick.color": INK,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
            "figure.facecolor": BG_CANVAS,
            "axes.facecolor": BG_PANEL,
            "savefig.facecolor": BG_CANVAS,
            "legend.frameon": True,
            "text.color": INK,
        }
    )


def _load_gene_detail(species: str, gene_key: str) -> dict[str, Any]:
    dp = DETAILS_DIR / f"{species}.json"
    if not dp.exists():
        raise FileNotFoundError(f"Species detail cache not found: {dp}")
    mtime = dp.stat().st_mtime
    cached = _DETAIL_CACHE.get(species)
    if cached is None or cached[0] != mtime:
        data = json.loads(dp.read_text(encoding="utf-8"))
        _DETAIL_CACHE[species] = (mtime, data)
    else:
        data = cached[1]
    if gene_key not in data:
        raise KeyError(f"Gene '{gene_key}' not found in species '{species}'")
    return data[gene_key]


def _build_continuous_track(x_kb: np.ndarray, intervals: list[dict[str, Any]], key: str = "score", sigma_kb: float = 0.28) -> np.ndarray:
    """Convert interval predictions into smooth pyGenomeTracks-style continuous peaks."""
    y = np.zeros_like(x_kb, dtype=float)
    if not intervals:
        return y
    for it in intervals:
        s_kb = float(it["s"]) / 1000.0
        e_kb = float(it["e"]) / 1000.0
        val = float(it.get(key, 0.0))
        if val <= 0.0:
            continue
        mid = 0.5 * (s_kb + e_kb)
        hw = max(0.18, 0.5 * (e_kb - s_kb))
        # Flat-top raised-cosine / Gaussian shoulder for crisp continuous signal
        dist = np.maximum(0.0, np.abs(x_kb - mid) - hw * 0.45)
        bump = val * np.exp(-0.5 * (dist / max(sigma_kb, hw * 0.35)) ** 2)
        y = np.maximum(y, bump)
    return np.clip(y, 0.0, 1.0)


def _style_browser_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SPINE_COLOR)
    ax.spines["bottom"].set_color(SPINE_COLOR)
    ax.grid(axis="x", color=GRID_COLOR, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)


def render_gene_figure(species: str, gene_key: str, force: bool = False, run_qa: bool = False) -> tuple[Path, dict[str, Any] | None]:
    out_dir = FIGS_DIR / species
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{gene_key}.png"
    qa_path = out_dir / f"{gene_key}.qa.json"
    if png_path.exists() and not force and not run_qa:
        return png_path, None

    rec = _load_gene_detail(species, gene_key)
    _setup_rc()

    fig = plt.figure(figsize=(12.2, 7.95), dpi=180)
    gs = fig.add_gridspec(
        3,
        2,
        height_ratios=[0.74, 1.22, 1.48],
        width_ratios=[1.08, 1.92],
        hspace=0.46,
        wspace=0.20,
        left=0.068,
        right=0.972,
        top=0.848,
        bottom=0.082,
    )

    ax_meta = fig.add_subplot(gs[0, 0])
    mc_slot = gs[0, 1]
    ax_cre = fig.add_subplot(gs[1, :])
    ax_zoom = fig.add_subplot(gs[2, :])

    # Header title (clean, no dirty slug noise)
    disp = str(rec.get("display_name") or gene_key)
    latin = str(rec.get("latin_name") or species.replace("_", " ").title())
    trait = str(rec.get("trait_family") or "").strip()
    title_main = f"{disp}   |   {latin}"
    fig.text(0.068, 0.948, title_main, fontsize=12.4, fontweight="bold", color=INK, va="center")
    sub_parts = ["End-to-End Champion Inference: Aim 1 -> Aim 2 -> Aim 3"]
    if rec.get("chrom_label"):
        sub_parts.append(str(rec["chrom_label"]))
    if rec.get("strand"):
        sub_parts.append(f"Strand ({rec['strand']})")
    if trait:
        sub_parts.append(f"Trait: {trait.title()}")
    fig.text(0.068, 0.910, "  ·  ".join(sub_parts), fontsize=8.4, color=INK_MUTED, va="center")

    # ================================================================
    # ROW 1 LEFT: Aim 1 Evolutionary Origin Card (borderless soft tint)
    # ================================================================
    ax_meta.set_facecolor(BG_CARD)
    ax_meta.set_xticks([])
    ax_meta.set_yticks([])
    for sp_name in ax_meta.spines.values():
        sp_name.set_visible(False)
    ax_meta.set_title("a  Aim 1 · WGD Origin & Dosage", loc="left", pad=8, color=INK)

    dup_mode = str(rec.get("dup_mode") or "Unlinked")
    sister_lbl = rec.get("sister_symbol") or rec.get("sister_gene_id") or "--"
    if isinstance(sister_lbl, str) and len(sister_lbl) > 20:
        sister_lbl = sister_lbl[:18] + ".."
    ks_val = rec.get("ks_gy94")
    mya_val = rec.get("est_mya")
    if ks_val is not None:
        ks_txt = f"{ks_val:.3f}" + (f" (~{mya_val:.0f} Mya)" if mya_val is not None else "")
    else:
        ks_txt = "No anchor pair"
    dom_z = rec.get("dosage_zone") or "Unlinked"
    ret_sc = rec.get("retention_score")
    ret_txt = f"  (ret {ret_sc:.2f})" if ret_sc is not None else ""

    rows_kv = [
        ("Duplication Mode", dup_mode),
        ("WGD Sister Copy", str(sister_lbl)),
        ("GY94-F3x4 Ks", ks_txt),
        ("Predicted Dosage", f"{dom_z}{ret_txt}"),
    ]
    y_positions = [0.78, 0.57, 0.36, 0.15]
    val_colors = {
        "WGD Ohnolog": C_SLATE,
        "LOCKED": C_SLATE,
        "PARTIAL": C_OCHRE,
        "RELAXED": C_BLUE,
    }
    for (k, v), yp in zip(rows_kv, y_positions):
        ax_meta.text(0.05, yp, k, transform=ax_meta.transAxes, fontsize=8.0, color=INK_MUTED, va="center")
        vcol = val_colors.get(v.split()[0], INK)
        if dup_mode == "WGD Ohnolog" and k == "Duplication Mode":
            vcol = C_SLATE
        ax_meta.text(0.45, yp, v, transform=ax_meta.transAxes, fontsize=8.3, fontweight="bold", color=vcol, va="center")

    # ================================================================
    # ROW 1 RIGHT: Aim 1 Multi-Row Single-Cell Expression & Dosage Heatmap
    #              Row 1: Focal Gene Expr.  (Row 2: WGD Sister Expr. if available)
    #              Bottom Row: Predicted Dosage Zone (LOCKED / PARTIAL / RELAXED)
    # ================================================================
    mc_arr = rec.get("metacell_zones")
    mc_expr = rec.get("metacell_expr")
    sis_expr = rec.get("sister_metacell_expr")
    mc_ann = _load_mc_annotations(species)
    if mc_arr and len(mc_arr) == 50:
        z_raw = np.asarray(mc_arr, dtype=int)
        has_expr = mc_expr is not None and len(mc_expr) == 50
        e_raw = np.asarray(mc_expr, dtype=float) if has_expr else np.where(z_raw >= 0, 1.0, 0.0)
        has_sis = sis_expr is not None and len(sis_expr) == 50
        s_raw = np.asarray(sis_expr, dtype=float) if has_sis else None
        n_active = int(np.sum(e_raw > 0)) if has_expr else int(np.sum(z_raw >= 0))

        groups: list[dict[str, Any]] = []
        organ_en = "scRNA"
        if mc_ann and len(mc_ann.get("order", [])) == 50:
            order = np.asarray(mc_ann["order"], dtype=int)
            e_arr = e_raw[order]
            z_arr = z_raw[order]
            s_arr = s_raw[order] if s_raw is not None else None
            groups = mc_ann.get("groups", [])
            organ_en = str(mc_ann.get("organ_en") or "scRNA")
        else:
            e_arr = e_raw
            z_arr = z_raw
            s_arr = s_raw

        # Sub-gridspec inside gs[0, 1]: top expression heatmap + bottom dosage row + slim colorbar
        sub_gs = mc_slot.subgridspec(
            2,
            2,
            height_ratios=[2.0 if s_arr is not None else 1.15, 0.78],
            width_ratios=[1.0, 0.022],
            hspace=0.14,
            wspace=0.022,
        )
        ax_hm = fig.add_subplot(sub_gs[0, 0])
        ax_cb = fig.add_subplot(sub_gs[0, 1])
        ax_dz = fig.add_subplot(sub_gs[1, 0], sharex=ax_hm)

        # Short human-readable row labels (max 10 chars so zero collision with Panel a)
        focal_lbl = str(rec.get("symbol") or "Focal").split("(")[0].strip()
        if len(focal_lbl) > 10:
            focal_lbl = "Focal"
        if s_arr is not None:
            sis_lbl = str(rec.get("sister_symbol") or "Sister").split("(")[0].strip()
            if len(sis_lbl) > 10:
                sis_lbl = "Sister"
            hm_mat = np.vstack([e_arr, s_arr])
            row_labels = [focal_lbl, sis_lbl]
        else:
            hm_mat = e_arr[None, :]
            row_labels = [focal_lbl]

        cmap_expr = LinearSegmentedColormap.from_list(
            "morandi_botanical",
            ["#F5F3ED", "#C9DBD0", "#76A18B", "#264E42"],
        )
        vmax = max(float(np.max(hm_mat)), 1.0)
        im = ax_hm.imshow(hm_mat, aspect="auto", cmap=cmap_expr, vmin=0.0, vmax=vmax, interpolation="nearest")

        # Subtle white horizontal row separator & vertical cell-type group dividers
        if hm_mat.shape[0] == 2:
            ax_hm.axhline(0.5, color="#FFFFFF", linewidth=1.6, zorder=3)
        for gi, g in enumerate(groups):
            if gi > 0:
                ax_hm.axvline(int(g["start"]) - 0.5, color="#FFFFFF", linewidth=1.6, zorder=4)

        ax_hm.set_yticks(np.arange(len(row_labels)))
        ax_hm.set_yticklabels(row_labels, fontsize=7.6, color=INK, fontweight="bold")
        ax_hm.tick_params(axis="x", which="both", bottom=False, top=False, labelbottom=False)
        ax_hm.tick_params(axis="y", length=0, pad=5)
        for sp_name in ax_hm.spines.values():
            sp_name.set_visible(False)

        ax_hm.set_title(f"b  Aim 1 · {organ_en} ({n_active}/50)", loc="left", pad=8, color=INK)

        # Slim colorbar for scRNA expression intensity
        cb = fig.colorbar(im, cax=ax_cb)
        mid_v = round(vmax / 2.0, 1)
        top_v = round(vmax, 1)
        cb.set_ticks([0.0, mid_v, top_v])
        cb.set_ticklabels(["0", f"{mid_v:g}", f"{top_v:g}"])
        cb.ax.tick_params(labelsize=6.5, length=2, color=SPINE_COLOR, labelcolor=INK_MUTED, pad=2)
        cb.outline.set_visible(False)

        # Bottom aligned row: discrete Dosage Zone strip (LOCKED / PARTIAL / RELAXED / NA)
        dz_mapped = np.clip(z_arr + 1, 0, 3)[None, :]
        cmap_dz = ListedColormap(["#EFECE5", "#A5B5BE", C_OCHRE, C_SLATE])
        ax_dz.imshow(dz_mapped, aspect="auto", cmap=cmap_dz, vmin=0, vmax=3, interpolation="nearest")
        for gi, g in enumerate(groups):
            if gi > 0:
                ax_dz.axvline(int(g["start"]) - 0.5, color="#FFFFFF", linewidth=1.6, zorder=4)

        ax_dz.set_yticks([0])
        ax_dz.set_yticklabels(["Dosage"], fontsize=7.4, color=INK_MUTED, fontweight="bold")
        ax_dz.tick_params(axis="y", length=0, pad=5)
        for sp_name in ax_dz.spines.values():
            sp_name.set_visible(False)

        if groups:
            tick_pos = []
            tick_lbl = []
            for g in groups:
                st, ed = int(g["start"]), int(g["end"])
                tick_pos.append(0.5 * (st + ed - 1))
                cnt = ed - st
                lbl = str(g.get("short") or g.get("name") or "")
                if cnt <= 3 and len(lbl) > 6:
                    lbl = lbl[:5] + "."
                tick_lbl.append(lbl)
            ax_dz.set_xticks(tick_pos)
            ax_dz.set_xticklabels(tick_lbl, fontsize=7.0, color=INK, fontweight="bold")
            ax_dz.tick_params(axis="x", length=0, pad=5)
        else:
            ax_dz.set_xticks([0, 10, 20, 30, 40, 49])
            ax_dz.set_xticklabels(["MC00", "MC10", "MC20", "MC30", "MC40", "MC49"], fontsize=7.4, color=INK_MUTED)

        lf = float(rec.get("locked_frac") or 0.0) * 100.0
        pf = float(rec.get("partial_frac") or 0.0) * 100.0
        rf = float(rec.get("relaxed_frac") or 0.0) * 100.0
        handles_mc = [
            Patch(facecolor=C_SLATE, label=f"LOCKED {lf:.0f}%"),
            Patch(facecolor=C_OCHRE, label=f"PARTIAL {pf:.0f}%"),
            Patch(facecolor="#A5B5BE", label=f"RELAXED {rf:.0f}%"),
        ]
        if has_expr and np.any((z_arr == -1) & (e_arr > 0)):
            handles_mc.append(Patch(facecolor="#EFECE5", edgecolor="#CFCAC0", linewidth=0.5, label="Low/NA"))
        ax_hm.legend(
            handles=handles_mc,
            loc="lower right",
            bbox_to_anchor=(1.0, 1.03),
            ncol=len(handles_mc),
            fontsize=6.9,
            frameon=False,
            handlelength=0.95,
            columnspacing=0.8,
            handletextpad=0.32,
        )
    else:
        ax_mc = fig.add_subplot(mc_slot)
        ax_mc.set_title("b  Aim 1 · scRNA Heatmap", loc="left", pad=8, color=INK)
        ax_mc.set_facecolor(BG_CARD)
        ax_mc.set_xticks([])
        ax_mc.set_yticks([])
        for sp_name in ax_mc.spines.values():
            sp_name.set_visible(False)
        msg = (
            "Exact CDS link found, no scRNA metacell coverage"
            if rec.get("aim1_gene_id")
            else "No exact Aim 1 CDS match for this locus"
        )
        ax_mc.text(0.5, 0.5, msg, ha="center", va="center", fontsize=8.4, color=INK_MUTED, transform=ax_mc.transAxes)

    # ================================================================
    # Biological 5'->3' Orientation: ALWAYS Upstream (< 0) | Gene Body (> 0)
    # Note: raw exons/tes/cres/gazing and source=='aim2_peak' edits are genomic
    # coordinates (rel_bp - tss), so negate them when strand == '-'.
    # source in ('standard_scan', 'wetlab_published') are already TSS-oriented.
    # ================================================================
    flip = str(rec.get("strand", "+")).strip() == "-"

    def _orient_iv(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not flip:
            return items
        return [{**it, "s": -int(it["e"]), "e": -int(it["s"])} for it in items]

    def _orient_pairs(items: list[Any]) -> list[Any]:
        if not flip:
            return items
        out = []
        for it in items:
            if len(it) > 2:
                out.append([-int(it[1]), -int(it[0])] + list(it[2:]))
            else:
                out.append([-int(it[1]), -int(it[0])])
        return out

    # ================================================================
    # ROW 2: Aim 2 Predicted Regulatory Switches (CREs), 5'->3' aligned
    # ================================================================
    _style_browser_ax(ax_cre)
    x_kb = np.linspace(-15.0, 15.0, 900)
    cres = _orient_iv(rec.get("cres") or [])
    non_te = [c for c in cres if int(c.get("is_te", 0)) == 0]
    te_cre = [c for c in cres if int(c.get("is_te", 0)) == 1]

    y_nonte = _build_continuous_track(x_kb, non_te, key="score", sigma_kb=0.25)
    y_te = _build_continuous_track(x_kb, te_cre, key="score", sigma_kb=0.25)

    ax_cre.fill_between(x_kb, 0, y_nonte, color=C_BLUE, alpha=0.42, linewidth=0, zorder=2)
    ax_cre.plot(x_kb, y_nonte, color=C_BLUE, linewidth=1.25, zorder=3)
    ax_cre.fill_between(x_kb, 0, y_te, color=C_CORAL, alpha=0.44, linewidth=0, zorder=3)
    ax_cre.plot(x_kb, y_te, color=C_CORAL, linewidth=1.25, zorder=4)

    ax_cre.axhline(0.0, color=SPINE_COLOR, linewidth=0.85, zorder=2)
    ax_cre.axhline(0.5, color=GRID_COLOR, linewidth=0.75, linestyle="--", zorder=1)
    ax_cre.axvline(0.0, color=C_SLATE, linewidth=0.95, linestyle=":", alpha=0.72, zorder=1)

    # Crisp bent transcription start arrow at TSS = 0 kb pointing 5' -> 3'
    ax_cre.plot([0.0, 0.0], [0.0, 0.99], color=C_SLATE, linewidth=1.0, zorder=5)
    ax_cre.annotate(
        "",
        xy=(1.15, 0.99),
        xytext=(-0.03, 0.99),
        arrowprops=dict(arrowstyle="-|>", color=C_SLATE, lw=1.1, mutation_scale=8.5),
        zorder=6,
    )
    ax_cre.text(-0.25, 1.00, "TSS", fontsize=6.9, color=C_SLATE, fontweight="bold", ha="right", va="center", zorder=6)

    # Below-zero genomic tracks: TE Intervals + Gene Exon-Intron Model
    tes = _orient_pairs(rec.get("tes") or [])
    for t in tes:
        s_kb, e_kb = float(t[0]) / 1000.0, float(t[1]) / 1000.0
        if e_kb < -15.0 or s_kb > 15.0:
            continue
        ax_cre.add_patch(
            Rectangle((max(-15.0, s_kb), -0.145), max(0.08, min(15.0, e_kb) - max(-15.0, s_kb)), 0.085, facecolor=C_OCHRE, alpha=0.85, edgecolor="none", zorder=2)
        )

    exons_raw = sorted(_orient_pairs(rec.get("exons") or []), key=lambda x: (float(x[0]), float(x[1])))
    focal_len_bp = rec.get("focal_gene_len_bp")
    focal_idx: set[int] = set()
    anchor = None
    if focal_len_bp:
        f_lim_kb = float(focal_len_bp) / 1000.0 + 0.15
        for i, ex in enumerate(exons_raw):
            s_kb, e_kb = float(ex[0]) / 1000.0, float(ex[1]) / 1000.0
            if s_kb >= -0.35 and e_kb <= f_lim_kb:
                focal_idx.add(i)
        if focal_idx:
            anchor = min(focal_idx)
    if not focal_idx:
        for i, ex in enumerate(exons_raw):
            s_kb, e_kb = float(ex[0]) / 1000.0, float(ex[1]) / 1000.0
            if s_kb <= 0.6 and e_kb >= -0.25:
                anchor = i
                break
        if anchor is not None:
            focal_idx.add(anchor)
            prev_e = float(exons_raw[anchor][1]) / 1000.0
            for i in range(anchor + 1, len(exons_raw)):
                cs, ce = float(exons_raw[i][0]) / 1000.0, float(exons_raw[i][1]) / 1000.0
                if cs - prev_e <= 2.5:
                    focal_idx.add(i)
                    prev_e = max(prev_e, ce)
                else:
                    break
    if focal_idx:
        f_start = max(-15.0, float(exons_raw[min(focal_idx)][0]) / 1000.0)
        f_end = min(15.0, float(exons_raw[max(focal_idx)][1]) / 1000.0)
        ax_cre.plot([f_start, f_end], [-0.230, -0.230], color=C_SLATE, linewidth=1.1, zorder=2)

    for i, ex in enumerate(exons_raw):
        s_kb, e_kb = float(ex[0]) / 1000.0, float(ex[1]) / 1000.0
        if e_kb < -15.0 or s_kb > 15.0:
            continue
        is_focal = i in focal_idx
        ax_cre.add_patch(
            Rectangle(
                (max(-15.0, s_kb), -0.275),
                max(0.08, min(15.0, e_kb) - max(-15.0, s_kb)),
                0.09,
                facecolor=C_SLATE if is_focal else "#9AA6AC",
                alpha=0.95 if is_focal else 0.68,
                edgecolor="none",
                zorder=3 if is_focal else 2,
            )
        )

    # Optional S4 Mechanistic Overlays on Panel c: WGD sister contour, 3D loops, polarity/breadth tags
    sis_cres_raw = rec.get("sister_cres") or []
    has_sis_curve = False
    if sis_cres_raw:
        y_sis = _build_continuous_track(x_kb, sis_cres_raw, key="score", sigma_kb=0.25)
        if float(np.max(y_sis)) >= 0.08:
            ax_cre.plot(x_kb, y_sis, color=C_SAGE, linewidth=1.05, linestyle="--", alpha=0.68, zorder=4.2)
            has_sis_curve = True

    loops_raw = rec.get("loops_3d") or []
    drawn_loops = 0
    for lp in loops_raw:
        if len(lp) < 2:
            continue
        a1_kb, a2_kb = float(lp[0]) / 1000.0, float(lp[1]) / 1000.0
        if a2_kb < -14.8 or a1_kb > 14.8 or abs(a2_kb - a1_kb) < 0.3:
            continue
        a1_c, a2_c = max(-14.9, a1_kb), min(14.9, a2_kb)
        mid_lp = 0.5 * (a1_c + a2_c)
        base_y = 0.08
        arch_h = min(1.10, 0.84 + 0.014 * min(16.0, abs(a2_c - a1_c)))
        bp = MplPath(
            [(a1_c, base_y), (mid_lp, arch_h), (a2_c, base_y)],
            [MplPath.MOVETO, MplPath.CURVE3, MplPath.CURVE3],
        )
        ax_cre.add_patch(PathPatch(bp, facecolor="none", edgecolor=C_PLUM, lw=1.05, alpha=0.52, zorder=3.8))
        drawn_loops += 1

    # Compact transparent badges for top <=2 predicted CREs with real polarity or cell-type breadth
    placed_cre_x: list[float] = []
    n_cre_lbl = 0
    for cr in sorted(cres, key=lambda c: -float(c.get("score", 0.0))):
        if n_cre_lbl >= 2:
            break
        pol_lbl = cr.get("polarity")
        br_val = cr.get("cell_breadth")
        if not pol_lbl and br_val is None:
            continue
        mid_kb = 0.5 * (float(cr["s"]) + float(cr["e"])) / 1000.0
        sc_v = float(cr.get("score", 0.0))
        if sc_v < 0.35 or mid_kb < -13.0 or mid_kb > 12.2 or abs(mid_kb) < 1.35:
            continue
        if any(abs(mid_kb - px) < 4.2 for px in placed_cre_x):
            continue
        parts_b: list[str] = []
        if pol_lbl:
            parts_b.append(str(pol_lbl))
        if br_val is not None:
            parts_b.append(f"{float(br_val) * 100:.0f}% ct")
        if parts_b:
            ty = min(1.02 if drawn_loops else 1.00, sc_v + 0.045)
            ax_cre.text(
                mid_kb,
                ty,
                " · ".join(parts_b),
                fontsize=6.3,
                color=INK_MUTED,
                ha="center",
                va="bottom",
                zorder=5.5,
            )
            placed_cre_x.append(mid_kb)
            n_cre_lbl += 1

    ax_cre.set_xlim(-15.0, 15.0)
    ax_cre.set_ylim(-0.33, 1.18 if drawn_loops else 1.12)
    ax_cre.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax_cre.set_ylabel("Switch Score (0–1)")
    ax_cre.tick_params(axis="x", labelsize=7.5, colors=INK_MUTED, pad=2)
    ax_cre.set_title("c  Aim 2 · 30 kb Regulatory Switches", loc="left", pad=8)

    # Track captions cleanly in left margin outside data bars
    ax_cre.text(-0.010, -0.102, "TE", fontsize=6.9, color="#8E6E33", va="center", ha="right", fontweight="bold", transform=ax_cre.get_yaxis_transform(), clip_on=False)
    ax_cre.text(-0.010, -0.230, "Gene", fontsize=6.9, color=C_SLATE, va="center", ha="right", fontweight="bold", transform=ax_cre.get_yaxis_transform(), clip_on=False)

    leg_cre = [
        Patch(facecolor=C_BLUE, alpha=0.72, label=f"Normal Switch ({len(non_te)})"),
        Patch(facecolor=C_CORAL, alpha=0.75, label=f"TE Switch ({len(te_cre)})"),
        Patch(facecolor=C_OCHRE, alpha=0.88, label=f"TE ({len(tes)})"),
        Patch(facecolor=C_SLATE, alpha=0.95, label="Focal Gene"),
    ]
    if has_sis_curve:
        s_sym = str(rec.get("sister_symbol") or "Sister").split("(")[0].strip()[:12]
        leg_cre.append(Line2D([0], [0], color=C_SAGE, lw=1.15, linestyle="--", alpha=0.8, label=f"Sister ({s_sym})"))
    if drawn_loops:
        leg_cre.append(Line2D([0], [0], color=C_PLUM, lw=1.2, alpha=0.75, label=f"3D Loop ({drawn_loops})"))
    ax_cre.legend(
        handles=leg_cre,
        loc="lower right",
        bbox_to_anchor=(1.0, 1.02),
        ncol=len(leg_cre),
        fontsize=6.6 if len(leg_cre) > 4 else 6.9,
        frameon=False,
        columnspacing=0.78,
        handletextpad=0.32,
    )

    # ================================================================
    # Helper: Oriented edits + Smart Auto-Zoom Window [zoom_lo, zoom_hi]
    # ================================================================
    zone_color = {
        "Forbidden": C_CORAL,
        "Tunable": C_SAGE,
        "Buffered": C_BLUE,
    }

    def _fmt_pos_bp(d_bp: int) -> str:
        if abs(d_bp) >= 1000:
            return f"{d_bp / 1000.0:+.1f} kb"
        return f"{d_bp:+d} bp"

    def _oriented_dist(ed: dict[str, Any]) -> int:
        raw_d = int(ed.get("dist_to_tss_bp", 0))
        if flip and ed.get("source") == "aim2_peak":
            return -raw_d
        return raw_d

    edits = rec.get("edits") or []
    wl_edits = [e for e in edits if e.get("source") == "wetlab_published" and e.get("wetlab_effect") is not None]
    has_wetlab = len(wl_edits) > 0

    if has_wetlab:
        lo_vals = [(_oriented_dist(e) - max(1, int(e.get("edit_len_bp", 1))) / 2.0) / 1000.0 for e in wl_edits]
        hi_vals = [(_oriented_dist(e) + max(1, int(e.get("edit_len_bp", 1))) / 2.0) / 1000.0 for e in wl_edits]
        span_wl = max(2.0, max(hi_vals) - min(lo_vals))
        pad_wl = max(0.42, 0.12 * span_wl)
        zoom_lo = max(-15.0, min(-0.9, min(lo_vals) - pad_wl))
        zoom_hi = min(15.0, max(0.8, max(hi_vals) + pad_wl))
    else:
        near_xs = [_oriented_dist(e) / 1000.0 for e in edits if -5500 <= _oriented_dist(e) <= 4500]
        zoom_lo = max(-15.0, min(-3.6, min(near_xs, default=-3.2) - 0.55))
        zoom_hi = min(15.0, max(1.1, max(near_xs, default=0.5) + 0.65))
    z_span = max(1.0, zoom_hi - zoom_lo)

    # Highlight zoomed region on Panel c + draw delicate trapezoid zoom cone into Panel d
    ax_cre.axvspan(zoom_lo, zoom_hi, color=C_SAGE, alpha=0.08, linewidth=0, zorder=0)
    ax_cre.axvline(zoom_lo, color=C_SAGE, linewidth=0.85, linestyle=":", alpha=0.65, zorder=1)
    ax_cre.axvline(zoom_hi, color=C_SAGE, linewidth=0.85, linestyle=":", alpha=0.65, zorder=1)

    for (x_c, x_d_axes) in ((zoom_lo, 0.0), (zoom_hi, 1.0)):
        con = ConnectionPatch(
            xyA=(x_c, -0.33),
            coordsA=ax_cre.transData,
            xyB=(x_d_axes, 1.0),
            coordsB=ax_zoom.transAxes,
            color="#B5AFA2",
            linewidth=0.9,
            linestyle="--",
            alpha=0.78,
            zorder=1,
        )
        fig.add_artist(con)

    # Build zoomed continuous curves for subtle context background
    x_zoom = np.linspace(zoom_lo, zoom_hi, 600)
    gazing = _orient_iv(rec.get("gazing") or [])
    y_gz_z = _build_continuous_track(x_zoom, gazing, key="score", sigma_kb=0.22)
    y_sw_nt_z = _build_continuous_track(x_zoom, non_te, key="score", sigma_kb=0.18)
    y_sw_te_z = _build_continuous_track(x_zoom, te_cre, key="score", sigma_kb=0.18)

    # ================================================================
    # ROW 3 (d): Zoom-In CRISPR Editing Blueprint
    #   Mode A (has_wetlab): Diverging ↑Gain / ↓Loss Phenotype Map
    #   Mode B (prediction): 3-Lane Surgical Safety Blueprint
    # ================================================================
    ax_zoom.set_facecolor(BG_PANEL)
    for sp_name in ("top", "right"):
        ax_zoom.spines[sp_name].set_visible(False)
    ax_zoom.spines["left"].set_color(SPINE_COLOR)
    ax_zoom.spines["bottom"].set_color(SPINE_COLOR)
    ax_zoom.grid(axis="x", color=GRID_COLOR, linewidth=0.6, zorder=0)
    ax_zoom.set_axisbelow(True)
    ax_zoom.set_xlim(zoom_lo, zoom_hi)

    if has_wetlab:
        # Mode A: Real Published CRISPR Diverging Effect Map (↑ Gain / ↓ Loss)
        effs = [float(e["wetlab_effect"]) for e in wl_edits]
        e_lo = min(0.0, min(effs))
        e_hi = max(0.0, max(effs))
        e_span = max(0.45, e_hi - e_lo)
        ymin_raw = e_lo - 0.24 * e_span
        ymax_raw = e_hi + 0.20 * e_span
        y_rng = ymax_raw - ymin_raw
        # Put a sleek zoomed gene-structure strip across the very top band above data
        band_y0 = ymax_raw + 0.06 * y_rng
        band_h = 0.065 * y_rng
        ax_zoom.set_ylim(ymin_raw, band_y0 + band_h * 1.65)

        # Subtle editability wash behind data (scaled gently)
        for gz in gazing:
            gs_kb, ge_kb = max(zoom_lo, float(gz["s"]) / 1000.0), min(zoom_hi, float(gz["e"]) / 1000.0)
            if ge_kb > gs_kb:
                ax_zoom.axvspan(gs_kb, ge_kb, color=C_SAGE, alpha=0.07, linewidth=0, zorder=0)

        # Zoomed Focal Gene exons in top strip
        if anchor is not None:
            f_s = max(zoom_lo, float(exons_raw[min(focal_idx)][0]) / 1000.0)
            f_e = min(zoom_hi, float(exons_raw[max(focal_idx)][1]) / 1000.0)
            if f_e > f_s:
                ax_zoom.plot([f_s, f_e], [band_y0 + band_h * 0.5, band_y0 + band_h * 0.5], color=C_SLATE, linewidth=1.2, zorder=2)
        for i, ex in enumerate(exons_raw):
            s_kb, e_kb = float(ex[0]) / 1000.0, float(ex[1]) / 1000.0
            if e_kb < zoom_lo or s_kb > zoom_hi or i not in focal_idx:
                continue
            ax_zoom.add_patch(
                Rectangle((max(zoom_lo, s_kb), band_y0), max(0.03, min(zoom_hi, e_kb) - max(zoom_lo, s_kb)), band_h, facecolor=C_SLATE, alpha=0.92, edgecolor="none", zorder=3)
            )
        ax_zoom.text(zoom_lo + 0.016 * z_span, band_y0 + band_h * 0.5, "Gene", fontsize=6.8, color=C_SLATE, fontweight="bold", va="center", ha="left")

        # Baselines
        ax_zoom.axhline(0.0, color="#6A736E", linewidth=0.95, zorder=2)
        if zoom_lo < 0.0 < zoom_hi:
            ax_zoom.axvline(0.0, color=C_SLATE, linewidth=0.95, linestyle=":", alpha=0.72, zorder=1)
            ax_zoom.text(-0.012 * z_span, band_y0 + band_h * 0.5, "TSS", fontsize=6.8, color=C_SLATE, fontweight="bold", va="center", ha="right")

        # Plot every published wet-lab allele as true-scale deletion interval |===| + petite anchor dot
        cap_h = 0.025 * y_rng
        for ed in wl_edits:
            xk = _oriented_dist(ed) / 1000.0
            ef = float(ed["wetlab_effect"])
            elen = max(1, int(ed.get("edit_len_bp", 1)))
            et_raw = str(ed.get("edit_type", "")).lower()
            is_snp = ("sub" in et_raw) or elen <= 1
            pz = str(ed.get("pred_zone", "Buffered"))
            col = zone_color.get(pz, C_GRAY)

            # Hairline vertical stem connecting 0 baseline -> effect height
            ax_zoom.plot([xk, xk], [0.0, ef], color=col, linewidth=0.95, alpha=0.52, zorder=2)

            if is_snp:
                ax_zoom.scatter([xk], [ef], s=16, marker="o", c=[BG_PANEL], edgecolor="none", zorder=3.8)
                ax_zoom.scatter([xk], [ef], s=30, marker=SCISSORS_MARKER, facecolors="none", edgecolors=col, linewidths=0.90, zorder=4.2)
            else:
                half_kb = elen / 2000.0
                vis_hw = max(half_kb, 0.006 * z_span)
                xl, xr = max(zoom_lo, xk - vis_hw), min(zoom_hi, xk + vis_hw)
                ax_zoom.plot([xl, xr], [ef, ef], color=col, linewidth=2.6, solid_capstyle="butt", alpha=0.88, zorder=3)
                ax_zoom.plot([xl, xl], [ef - cap_h, ef + cap_h], color=col, linewidth=1.15, alpha=0.92, zorder=3)
                ax_zoom.plot([xr, xr], [ef - cap_h, ef + cap_h], color=col, linewidth=1.15, alpha=0.92, zorder=3)
                # Subtle white halo so the deletion bar never clutters the scissor blades
                ax_zoom.scatter([xk], [ef], s=16, marker="o", c=[BG_PANEL], edgecolor="none", zorder=3.8)
                ax_zoom.scatter([xk], [ef], s=34, marker=SCISSORS_MARKER, facecolors="none", edgecolors=col, linewidths=0.90, zorder=4.2)

        # Greedy non-overlapping callouts on top landmark alleles (max 4: strongest gains + losses)
        placed_pos: list[tuple[float, int]] = []  # (x_kb, sign)
        ranked_wl = sorted(wl_edits, key=lambda e: -abs(float(e["wetlab_effect"])))
        n_lbl = 0
        for ed in ranked_wl:
            if n_lbl >= 4:
                break
            xk = _oriented_dist(ed) / 1000.0
            ef = float(ed["wetlab_effect"])
            elen = max(1, int(ed.get("edit_len_bp", 1)))
            sgn = 1 if ef >= 0 else -1
            if any(abs(xk - px) < 0.17 * z_span and sgn == ps for px, ps in placed_pos):
                continue
            aname = str(ed.get("allele_name") or "Allele")
            dy = 0.065 * y_rng * sgn
            va = "bottom" if sgn > 0 else "top"
            tx = xk
            ha = "center"
            if xk > zoom_hi - 0.14 * z_span:
                ha = "right"
            elif xk < zoom_lo + 0.14 * z_span:
                ha = "left"
            elif -0.15 * z_span < xk < 0.0:
                ha = "right"
                tx = min(xk, -0.015 * z_span)
            elif 0.0 <= xk < 0.15 * z_span:
                ha = "left"
                tx = max(xk, 0.015 * z_span)
            lbl_s = f"{aname} ({ef:+.2f})" if elen <= 1 else f"{aname} ({ef:+.2f}, {elen}bp)"
            ax_zoom.text(tx, ef + dy, lbl_s, fontsize=6.7, fontweight="bold", color=INK, ha=ha, va=va, zorder=6)
            placed_pos.append((xk, sgn))
            n_lbl += 1

        # Compute honest Aim 3A signed-direction concordance across functional alleles
        dir_ok = 0
        dir_tot = 0
        for ed in wl_edits:
            ef_v = float(ed["wetlab_effect"])
            pd_s = ed.get("pred_direction")
            if abs(ef_v) > 0.0 and pd_s in ("up", "down"):
                dir_tot += 1
                if (ef_v > 0 and pd_s == "up") or (ef_v < 0 and pd_s == "down"):
                    dir_ok += 1
        dir_note = f" · 3A dir {dir_ok}/{dir_tot}" if dir_tot >= 3 else ""

        ax_zoom.grid(axis="y", color=GRID_COLOR, linewidth=0.55, zorder=0)
        ax_zoom.set_ylabel("Wet-Lab Effect (↓ Loss | ↑ Gain)", fontsize=8.1)
        ax_zoom.set_xlabel(f"Zoomed Position Relative to TSS (kb)  [{zoom_lo:+.1f} to {zoom_hi:+.1f} kb]  —  ← Promoter | Gene Body →", fontsize=8.1)
        ax_zoom.set_title(f"d  Aim 3 · Zoom-In CRISPR Interval Map (n={len(wl_edits)} Alleles; |—| = span{dir_note})", loc="left", pad=8, fontsize=9.0)

        leg_d = [
            Line2D([0], [0], color=C_SAGE, linewidth=2.2, marker=SCISSORS_MARKER, markerfacecolor="none", markeredgecolor=C_SAGE, markeredgewidth=0.85, markersize=5.6, label="Pred: Tunable"),
            Line2D([0], [0], color=C_CORAL, linewidth=2.2, marker=SCISSORS_MARKER, markerfacecolor="none", markeredgecolor=C_CORAL, markeredgewidth=0.85, markersize=5.6, label="Pred: Forbidden"),
            Line2D([0], [0], color=C_BLUE, linewidth=2.2, marker=SCISSORS_MARKER, markerfacecolor="none", markeredgecolor=C_BLUE, markeredgewidth=0.85, markersize=5.6, label="Pred: Buffered"),
        ]
        ax_zoom.legend(handles=leg_d, loc="lower right", bbox_to_anchor=(1.0, 1.02), ncol=3, fontsize=6.9, frameon=False, columnspacing=0.9, handletextpad=0.35)

    else:
        # Mode B: Magnified 3-Lane Surgical CRISPR Blueprint (for pure-prediction genes)
        ax_zoom.set_ylim(0.0, 1.02)
        # Soft alternating lane washes (borderless Morandi)
        ax_zoom.axhspan(0.55, 0.80, color=C_SAGE, alpha=0.075, linewidth=0, zorder=0)
        ax_zoom.axhspan(0.29, 0.55, color=C_BLUE, alpha=0.065, linewidth=0, zorder=0)
        ax_zoom.axhspan(0.03, 0.29, color=C_CORAL, alpha=0.065, linewidth=0, zorder=0)

        # Gentle zoomed regulatory switch silhouette behind lanes (connects c peaks directly to cut sites!)
        if np.max(y_sw_nt_z) > 0:
            ax_zoom.fill_between(x_zoom, 0.03, 0.03 + 0.72 * np.clip(y_sw_nt_z, 0, 1), color=C_BLUE, alpha=0.11, linewidth=0, zorder=0)
        if np.max(y_sw_te_z) > 0:
            ax_zoom.fill_between(x_zoom, 0.03, 0.03 + 0.72 * np.clip(y_sw_te_z, 0, 1), color=C_CORAL, alpha=0.11, linewidth=0, zorder=0)

        # Zoomed Focal Gene exons along top header strip
        band_y0, band_h = 0.87, 0.075
        if anchor is not None:
            f_s = max(zoom_lo, float(exons_raw[min(focal_idx)][0]) / 1000.0)
            f_e = min(zoom_hi, float(exons_raw[max(focal_idx)][1]) / 1000.0)
            if f_e > f_s:
                ax_zoom.plot([f_s, f_e], [band_y0 + band_h * 0.5, band_y0 + band_h * 0.5], color=C_SLATE, linewidth=1.2, zorder=2)
        for i, ex in enumerate(exons_raw):
            s_kb, e_kb = float(ex[0]) / 1000.0, float(ex[1]) / 1000.0
            if e_kb < zoom_lo or s_kb > zoom_hi:
                continue
            is_foc = i in focal_idx
            ax_zoom.add_patch(
                Rectangle(
                    (max(zoom_lo, s_kb), band_y0),
                    max(0.035, min(zoom_hi, e_kb) - max(zoom_lo, s_kb)),
                    band_h,
                    facecolor=C_SLATE if is_foc else "#9AA6AC",
                    alpha=0.92 if is_foc else 0.55,
                    edgecolor="none",
                    zorder=3,
                )
            )
        if zoom_lo < 0.0 < zoom_hi:
            ax_zoom.axvline(0.0, color=C_SLATE, linewidth=0.95, linestyle=":", alpha=0.72, zorder=1)
            ax_zoom.text(-0.012 * z_span, band_y0 + band_h * 0.5, "TSS", fontsize=6.9, color=C_SLATE, fontweight="bold", va="center", ha="right")
        ax_zoom.text(-0.012, band_y0 + band_h * 0.5, "Gene", fontsize=6.8, color=C_SLATE, fontweight="bold", va="center", ha="right", transform=ax_zoom.get_yaxis_transform(), clip_on=False)

        lane_y = {"Tunable": 0.675, "Buffered": 0.420, "Forbidden": 0.160}
        in_zoom_edits = [e for e in edits if zoom_lo <= _oriented_dist(e) / 1000.0 <= zoom_hi]
        in_zoom_edits.sort(key=lambda e: -float(e.get("priority_score", 0.0)))

        # Draw crisp deletion cut-brackets (|===|) + priority-sized markers on each lane
        placed_lane: list[tuple[str, float]] = []
        for ed in in_zoom_edits:
            d_bp = _oriented_dist(ed)
            xk = d_bp / 1000.0
            pz = str(ed.get("pred_zone", "Buffered"))
            ly = lane_y.get(pz, 0.420)
            col = zone_color.get(pz, C_GRAY)
            pri = float(ed.get("priority_score", 0.0))
            elen = max(1, int(ed.get("edit_len_bp", 1)))
            et_raw = str(ed.get("edit_type", "")).lower()
            is_snp = ("sub" in et_raw) or elen <= 1
            et_short = "SNP" if is_snp else f"del {elen}bp"

            if is_snp:
                ax_zoom.scatter([xk], [ly], s=16, marker="o", c=[BG_PANEL], edgecolor="none", zorder=3.8)
                ax_zoom.scatter([xk], [ly], s=34 + 10 * pri, marker=SCISSORS_MARKER, facecolors="none", edgecolors=col, linewidths=0.90, zorder=4.2)
            else:
                half_kb = elen / 2000.0
                vis_hw = max(half_kb, 0.008 * z_span)
                xl, xr = max(zoom_lo, xk - vis_hw), min(zoom_hi, xk + vis_hw)
                ax_zoom.plot([xl, xr], [ly, ly], color=col, linewidth=2.4, solid_capstyle="butt", alpha=0.88, zorder=3)
                ax_zoom.plot([xl, xl], [ly - 0.026, ly + 0.026], color=col, linewidth=1.15, zorder=3)
                ax_zoom.plot([xr, xr], [ly - 0.026, ly + 0.026], color=col, linewidth=1.15, zorder=3)
                ax_zoom.scatter([xk], [ly], s=16, marker="o", c=[BG_PANEL], edgecolor="none", zorder=3.8)
                ax_zoom.scatter([xk], [ly], s=34 + 10 * pri, marker=SCISSORS_MARKER, facecolors="none", edgecolors=col, linewidths=0.90, zorder=4.2)

            # Greedy non-overlapping annotation above bracket (never crosses TSS x=0 dotted line!)
            if len(placed_lane) < 5 and all(not (pl == pz and abs(xk - px) < 0.21 * z_span) for pl, px in placed_lane):
                tx = xk
                ha = "center"
                if xk > zoom_hi - 0.12 * z_span:
                    ha = "right"
                elif xk < zoom_lo + 0.12 * z_span:
                    ha = "left"
                elif -0.14 * z_span < xk < 0.0:
                    ha = "right"
                    tx = min(xk, -0.014 * z_span)
                elif 0.0 <= xk < 0.14 * z_span:
                    ha = "left"
                    tx = max(xk, 0.014 * z_span)
                dir_arrow = " ↑" if ed.get("pred_direction") == "up" else (" ↓" if ed.get("pred_direction") == "down" else "")
                ax_zoom.text(
                    tx,
                    ly + 0.056,
                    f"{_fmt_pos_bp(d_bp)} · {et_short}{dir_arrow}",
                    fontsize=6.9,
                    fontweight="bold",
                    color=INK,
                    ha=ha,
                    va="bottom",
                    zorder=5,
                )
                placed_lane.append((pz, xk))

        ax_zoom.set_yticks([0.160, 0.420, 0.675])
        ax_zoom.set_yticklabels(["Forbidden\n(avoid)", "Buffered\n(weak)", "Tunable\n(edit)"], fontsize=7.6, color=INK, fontweight="bold")
        ax_zoom.tick_params(axis="y", length=0, pad=6)
        ax_zoom.set_xlabel(f"Zoomed Position Relative to TSS (kb)  [{zoom_lo:+.1f} to {zoom_hi:+.1f} kb]  —  ← Promoter | Gene Body →", fontsize=8.1)
        ax_zoom.set_title("d  Aim 3 · Zoom-In CRISPR Surgery Blueprint (magnified from c; |—| = cut window)", loc="left", pad=8, fontsize=9.2)

        leg_b = [
            Patch(facecolor=C_BLUE, alpha=0.28, label="Zoomed Normal Switch"),
            Patch(facecolor=C_CORAL, alpha=0.28, label="Zoomed TE Switch"),
            Line2D([0], [0], color=C_SAGE, linewidth=2.2, marker=SCISSORS_MARKER, markerfacecolor="none", markeredgecolor=C_SAGE, markeredgewidth=0.85, markersize=5.6, label="Cut Site (|—| = span)"),
        ]
        ax_zoom.legend(handles=leg_b, loc="lower right", bbox_to_anchor=(1.0, 1.02), ncol=3, fontsize=6.9, frameon=False, columnspacing=0.9, handletextpad=0.35)

    layout_res = audit_matplotlib_layout(fig) if run_qa else None

    # Atomic save so concurrent HTTP requests never read a partial PNG
    tmp_path = out_dir / f".{gene_key}.{os.getpid()}.tmp.png"
    fig.savefig(str(tmp_path), dpi=180, bbox_inches="tight", pad_inches=0.14, facecolor=BG_CANVAS)
    plt.close(fig)
    os.replace(str(tmp_path), str(png_path))

    qa_payload: dict[str, Any] | None = None
    if run_qa and layout_res is not None:
        l1 = audit_l1_visual_engineering(png_path)
        l2 = audit_plot_honesty_ast(Path(__file__).read_text(encoding="utf-8"))
        l3 = audit_l3_bio_truth_and_layout(manifest={"layout_audit": layout_res}, require_layout_audit=True)
        qa_payload = {
            "species": species,
            "gene_key": gene_key,
            "passed": bool(l1.get("passed")) and bool(l2.get("passed")) and bool(l3.get("passed")),
            "L1_passed": bool(l1.get("passed")),
            "L1_reasons": l1.get("reasons", []),
            "L2_passed": bool(l2.get("passed")),
            "L3_passed": bool(l3.get("passed")),
            "text_overlap_count": layout_res.get("text_overlap_count", 0),
            "canvas_clip_count": layout_res.get("canvas_clip_count", 0),
            "refline_overlap_count": layout_res.get("refline_overlap_count", 0),
            "dirty_labels": layout_res.get("dirty_labels", []),
            "L3_reasons": l3.get("reasons", []),
        }
        qa_path.write_text(json.dumps(qa_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return png_path, qa_payload


def prewarm_stars() -> int:
    cat_path = CACHE_DIR / "catalog.json"
    if not cat_path.exists():
        print("[ERR] catalog.json not found", file=sys.stderr)
        return 1
    cat = json.loads(cat_path.read_text(encoding="utf-8"))
    by_sp: dict[str, list[dict[str, Any]]] = {}
    for g in cat.get("genes", []):
        by_sp.setdefault(g["species"], []).append(g)

    all_ok = True
    for sp, items in by_sp.items():
        # Pick top 1 richest gene per species (preferring wet-lab CRISPR / star / WGD Ohnolog)
        if not items:
            continue
        pick = items[0]
        t0 = time.time()
        png, qa = render_gene_figure(sp, pick["gene_key"], force=True, run_qa=True)
        dt = time.time() - t0
        ok = bool(qa and qa.get("passed"))
        all_ok = all_ok and ok
        print(
            f"[QA] {sp}/{pick['gene_key']} ({pick['display_name']}) | {dt:.2f}s | "
            f"PASS={ok} | ov={qa.get('text_overlap_count')} clip={qa.get('canvas_clip_count')} "
            f"ref={qa.get('refline_overlap_count')} dirty={qa.get('dirty_labels')} | L1={qa.get('L1_reasons')}",
            flush=True,
        )
    return 0 if all_ok else 2


def main() -> int:
    ap = argparse.ArgumentParser(description="Render single-gene Aim1->Aim2->Aim3 panorama PNG")
    ap.add_argument("--species", default="", help="Species slug")
    ap.add_argument("--gene-id", default="", help="Gene key in catalog")
    ap.add_argument("--force", action="store_true", help="Re-render even if cached")
    ap.add_argument("--qa", action="store_true", help="Run S4 L1-L3 QA")
    ap.add_argument("--prewarm-stars", action="store_true", help="Render & QA top showcase gene per species")
    args = ap.parse_args()

    if args.prewarm_stars:
        return prewarm_stars()
    if not args.species or not args.gene_id:
        ap.error("--species and --gene-id are required unless --prewarm-stars is set")
    t0 = time.time()
    png, qa = render_gene_figure(args.species, args.gene_id, force=args.force, run_qa=args.qa)
    print(f"{png} ({time.time() - t0:.2f}s)" + (f" QA_PASS={qa['passed']}" if qa else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
