#!/usr/bin/env python3
"""Reference Nature Plants biological-discovery figure renderer for S4 4-stage challenge.

Plots REAL biological outputs from each solver (NOT benchmark scoreboard bars!):
  - Aim 1: Predicted WGD Ks peak curves + event timeline (shared vs lineage-specific)
           + predicted Gene × Metacell 3-zone dosage heatmap (LOCKED / PARTIAL / RELAXED)
  - Aim 2: Richest predicted 30 kb locus track browser (CRE intervals + loop arches + TE hits)
           + CRE spatial distance-to-TSS density + CRE width vs confidence score landscape
  - Aim 3: Predicted single-base effect volcano (pred_effect vs pred_strong_score)
           + effect-size KDE with rug ticks + Ref/Alt antisymmetry diagnostic against y = -x
  - Aim 4: Richest predicted gazing hypothesis locus + ranked CRISPR allelic strip plot
           + predicted effect density by functional zone

Gracefully switches to clean, zero-leakage aggregate-only graphics when `--predictions-dir`
is empty (`private` summary-only mode). Always writes reconciled `fig{k}_data_manifest.json`.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch, PathPatch, Wedge
from matplotlib.path import Path as MplPath
import numpy as np

NPG = {
    "slate": "#2F4858",
    "teal": "#5E8C75",
    "coral": "#C46A55",
    "sky": "#7FA6B8",
    "indigo": "#746B8E",
    "amber": "#C9A461",
    "salmon": "#E5C3AE",
    "gray": "#94A1AA",
    "mist": "#D8E0E4",
    "grid": "#E9ECEE",
    "ink": "#222B35",
}

STAGE_SPECS: dict[str, dict[str, Any]] = {
    "aim1": {
        "stem": "fig1_wgd_dating_dosage",
        "manifest": "fig1_data_manifest.json",
        "accent": NPG["slate"],
        "title": "Fig. 1 · Aim 1 — WGD Ks Peaks, Event Chronology & Single-Cell Dosage Map",
        "required_manifest": [
            "P1_synteny_25",
            "P2_dating_25",
            "P3_topology_25",
            "P4_ssd_dosage_15",
            "P5_anti_shortcut_10",
            "macro_clade_mean",
            "unannotated_complex_macro_f1",
            "within_breadth_locked_vs_relaxed_auroc",
        ],
    },
    "aim2": {
        "stem": "fig2_closed_book_cre_3d_te",
        "manifest": "fig2_data_manifest.json",
        "accent": NPG["teal"],
        "title": "Fig. 2 · Aim 2 — Predicted 30 kb CRE Locus, 3D Loop Arches & TE-CRE Grammar",
        "required_manifest": [
            "dark_f1",
            "dark_recall",
            "dark_precision",
            "loop_fe",
            "te_lift",
            "monocot_spec_gain",
            "dicot_spec_gain",
            "shuf_f1_drop_rel",
        ],
    },
    "aim3": {
        "stem": "fig3_single_base_vep",
        "manifest": "fig3_data_manifest.json",
        "accent": NPG["coral"],
        "title": "Fig. 3 · Aim 3 — Single-Base Causal Variant Effects & Ref/Alt Antisymmetry",
        "required_manifest": [
            "macro_17ct_auroc",
            "macro_te6_auroc",
            "macro_species_auroc",
            "monocot_mean_auroc",
            "dicot_mean_auroc",
            "swap_antisymmetry_corr",
            "swap_sign_flip_rate",
        ],
    },
    "aim4": {
        "stem": "fig4_gazing_crispr_closed_loop",
        "manifest": "fig4_data_manifest.json",
        "accent": NPG["indigo"],
        "title": "Fig. 4 · Aim 4 — Gazing Hypotheses & CRISPR Allelic-Series Predictions",
        "required_manifest": [
            "dark_cre_f1",
            "crispr_macro_locus_auroc",
            "crispr_macro_species_auroc",
            "crispr_macro_locus_spearman",
            "crispr_macro_family_zone_acc",
            "crispr_flank_drop",
            "crispr_rank_shift",
        ],
    },
}


def _apply_nature_rc() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
            "font.size": 8.0,
            "axes.titlesize": 9.3,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.0,
            "axes.edgecolor": "#475569",
            "axes.linewidth": 0.72,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": "#334155",
            "ytick.color": "#334155",
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.facecolor": "#FFFFFF",
            "figure.facecolor": "#FFFFFF",
        }
    )


def _kde(arr: np.ndarray, grid: np.ndarray, bw_scale: float = 0.9) -> np.ndarray:
    a = np.asarray(arr, dtype=float)
    a = a[np.isfinite(a)]
    if len(a) < 3:
        return np.zeros_like(grid)
    sd = float(np.std(a)) or 1.0
    bw = max(1.06 * sd * (len(a) ** (-0.2)) * bw_scale, float(grid[-1] - grid[0]) * 0.025)
    d = (grid[:, None] - a[None, :]) / bw
    return np.mean(np.exp(-0.5 * d * d), axis=1) / (bw * math.sqrt(2.0 * math.pi))


def _plot_kde_rug(ax: plt.Axes, arr: np.ndarray, col: str, xlabel: str, title: str, unit: str = "") -> None:
    a = np.asarray(arr, dtype=float)
    a = a[np.isfinite(a)]
    lo, hi = float(np.quantile(a, 0.005)), float(np.quantile(a, 0.995))
    pad = max((hi - lo) * 0.14, 1e-3)
    grid = np.linspace(lo - pad, hi + pad, 220)
    dens = _kde(a, grid, bw_scale=0.85)
    ymax = float(np.max(dens)) or 1.0
    ax.fill_between(grid, 0, dens, color=col, alpha=0.20, zorder=1)
    ax.plot(grid, dens, color=col, linewidth=2.0, zorder=2)
    med = float(np.median(a))
    ax.plot([med, med], [0, ymax * 1.02], color=NPG["coral"], linestyle="--", linewidth=1.2, zorder=3)
    idx = np.linspace(0, len(a) - 1, min(len(a), 100)).astype(int)
    ax.plot(a[idx], np.full(len(idx), -ymax * 0.045), "|", color=col, alpha=0.55, markersize=4.5)
    ax.text(0.97, 0.93, f"median = {med:.2f}{unit}\nn = {len(a):,}" if abs(med) < 20 else f"median = {med:.0f}{unit}\nn = {len(a):,}",
            transform=ax.transAxes, ha="right", va="top", fontsize=7.0, color=NPG["ink"], fontweight="bold")
    ax.set_ylim(-ymax * 0.09, ymax * 1.18)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color=NPG["grid"], linewidth=0.55)
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left", pad=8)


def _draw_radial_summary(ax: plt.Axes, items: list[tuple[str, float, str, float | None]], title: str, foot: str = "") -> None:
    ax.set_xlim(-1.26, 1.26)
    ax.set_ylim(-1.14, 1.14)
    ax.set_aspect("equal")
    ax.set_axis_off()
    radii = [0.92, 0.68, 0.44][: len(items)]
    width = 0.145
    start_deg, sweep = 90.0, 270.0
    for (lbl, val, col, gate), rad in zip(items, radii):
        vc = float(np.clip(val, 0.0, 1.0))
        ax.add_patch(Wedge((0, 0), rad, start_deg, start_deg + sweep, width=width, facecolor=NPG["mist"], edgecolor="none", alpha=0.55))
        end_deg = start_deg + sweep * vc
        ax.add_patch(Wedge((0, 0), rad, start_deg, end_deg, width=width, facecolor=col, edgecolor="none"))
        rm = rad - width / 2.0
        ax.scatter([rm * math.cos(math.radians(end_deg))], [rm * math.sin(math.radians(end_deg))], s=48, facecolor=col, edgecolor="#FFFFFF", linewidth=1.2, zorder=4)
        if gate is not None:
            gd = start_deg + sweep * float(np.clip(gate, 0.0, 1.0))
            ax.plot([(rad - width - 0.02) * math.cos(math.radians(gd)), (rad + 0.03) * math.cos(math.radians(gd))],
                    [(rad - width - 0.02) * math.sin(math.radians(gd)), (rad + 0.03) * math.sin(math.radians(gd))],
                    color="#1E293B", linewidth=1.5, zorder=5)
        ax.text(0.08, rm, f"{lbl}: {val:.3f}", ha="left", va="center", fontsize=6.9, fontweight="bold", color=NPG["ink"])
    if foot:
        ax.text(0.0, -0.97, foot, ha="center", va="center", fontsize=6.6, color="#64748B")
    ax.set_title(title, loc="left", pad=8)


def _render_aim1(fig: plt.Figure, preds_dir: Path, metrics: dict[str, float], pillars: dict[str, Any], score_100: float, is_dev: bool) -> None:
    gs = fig.add_gridspec(1, 3, width_ratios=[1.12, 1.02, 1.12], wspace=0.33, left=0.055, right=0.975, top=0.79, bottom=0.17)
    ax_a, ax_b, ax_c = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[2])

    pair_p = preds_dir / "wgd_pair_predictions.parquet"
    ev_p = preds_dir / "wgd_events_predictions.json"
    cd_p = preds_dir / "cell_dosage_predictions.parquet"
    drew_real = False

    if is_dev and pair_p.exists():
        import pandas as pd  # type: ignore

        df = pd.read_parquet(pair_p)
        ks_col = next((c for c in ("ks", "pred_ks") if c in df.columns), None)
        if ks_col is not None and len(df) >= 10:
            ks = df[ks_col].dropna().to_numpy(dtype=float)
            ks = ks[(ks >= 0.0) & (ks <= 3.0)]
            if len(ks) >= 10:
                grid = np.linspace(0, 2.8, 240)
                d = _kde(ks, grid, bw_scale=0.8)
                ax_a.fill_between(grid, 0, d, color=NPG["slate"], alpha=0.20)
                ax_a.plot(grid, d, color=NPG["slate"], linewidth=2.0)
                ax_a.set_xlabel("Predicted synonymous rate (Ks)")
                ax_a.set_ylabel("Ohnolog pair density")
                ax_a.set_title(f"a  Predicted WGD Ks Profile (n={len(ks):,})", loc="left", pad=8)
                drew_real = True

    if is_dev and ev_p.exists():
        evs = json.loads(ev_p.read_text(encoding="utf-8"))
        ev_list = evs.get("events", evs) if isinstance(evs, dict) else evs
        if isinstance(ev_list, list) and ev_list:
            ys = np.arange(min(len(ev_list), 8))[::-1]
            for yi, ev in zip(ys, ev_list[:8]):
                mya = float(ev.get("pred_mya", ev.get("age_mya", 65.0)))
                plac = str(ev.get("pred_placement", "lineage_specific"))
                col = NPG["teal"] if "shared" in plac.lower() else NPG["coral"]
                ax_b.plot([0, mya], [yi, yi], color=NPG["mist"], linewidth=2.0, zorder=1)
                ax_b.scatter([mya], [yi], s=75, color=col, edgecolor="#FFFFFF", linewidth=1.3, zorder=3)
                ax_b.text(mya + 4, yi, f"{mya:.0f} Mya", va="center", fontsize=6.6, color=NPG["ink"])
            ax_b.set_yticks(ys)
            ax_b.set_yticklabels([f"E{i+1}" for i in range(len(ys))], fontsize=7.2)
            ax_b.set_xlim(0, 185)
            ax_b.set_xlabel("Estimated WGD Age (Mya)")
            ax_b.legend(handles=[Patch(facecolor=NPG["teal"], label="Shared"), Patch(facecolor=NPG["coral"], label="Lineage-specific")],
                        fontsize=6.4, loc="lower right")
            ax_b.set_title("b  Predicted WGD Chronology", loc="left", pad=8)
            if drew_real:
                # Overlay event ks peaks if available on panel a
                for ev in ev_list[:6]:
                    pk = ev.get("pred_ks", ev.get("peak_ks"))
                    if pk is not None and 0 < float(pk) < 2.8:
                        ax_a.axvline(float(pk), color=NPG["coral"], linestyle="--", linewidth=1.0, alpha=0.8)
    else:
        _draw_radial_summary(
            ax_b,
            [
                ("Macro (/100)", metrics.get("macro_clade_mean", 0.0) / 100.0, NPG["slate"], None),
                ("Unannot. F1", metrics.get("unannotated_complex_macro_f1", 0.0), NPG["teal"], 0.33),
                ("Breadth AUC", metrics.get("within_breadth_locked_vs_relaxed_auroc", 0.0), NPG["amber"], 0.50),
            ],
            "b  Generalization Summary",
            "ticks = chance baselines",
        )

    if not drew_real:
        _draw_radial_summary(
            ax_a,
            [
                ("P1 Synteny", float(pillars.get("P1", 0.0)) / 25.0, NPG["slate"], None),
                ("P2 Dating", float(pillars.get("P2", 0.0)) / 25.0, NPG["sky"], None),
                ("P3 Topology", float(pillars.get("P3", 0.0)) / 25.0, NPG["teal"], None),
            ],
            "a  Summary Profile (no dev rows)",
        )

    if is_dev and cd_p.exists():
        import pandas as pd  # type: ignore

        cd = pd.read_parquet(cd_p)
        if {"gene_id", "metacell_id", "pred_zone"}.issubset(cd.columns) and len(cd) >= 20:
            zmap = {"RELAXED": 0.0, "PARTIAL": 1.0, "LOCKED": 2.0}
            cd = cd.copy()
            cd["z"] = cd["pred_zone"].astype(str).str.upper().map(zmap)
            piv = cd.pivot_table(index="gene_id", columns="metacell_id", values="z", aggfunc="first")
            # Keep only well-observed genes (never silently impute missing cells as RELAXED!)
            min_obs = max(1, int(piv.shape[1] * 0.5))
            obs_counts = piv.notna().sum(axis=1)
            dense = piv.loc[obs_counts >= min_obs]
            if len(dense) < 10:
                dense = piv.loc[obs_counts.sort_values(ascending=False).head(min(30, len(piv))).index]
            score_sort = (dense == 2.0).mean(axis=1) * 2.0 + (dense == 1.0).mean(axis=1)
            ord_idx = score_sort.sort_values(ascending=False).index
            sel = np.linspace(0, len(ord_idx) - 1, min(30, len(ord_idx))).astype(int)
            mat = np.ma.masked_invalid(dense.loc[ord_idx[sel]].to_numpy(dtype=float))
            cmap = ListedColormap(["#BFD4C9", "#C9A461", "#C46A55"])
            cmap.set_bad("#F2F4F5")
            ax_c.imshow(mat, aspect="auto", cmap=cmap, vmin=0, vmax=2, interpolation="nearest")
            ax_c.set_xlabel(f"Metacells (n={piv.shape[1]})")
            ax_c.set_ylabel(f"Genes ({len(sel)} densest of {len(piv)})")
            ax_c.set_yticks([0, len(sel) // 2, len(sel) - 1])
            ax_c.set_yticklabels(["Locked-rich", "Mixed", "Relaxed-rich"], fontsize=6.4)
            ax_c.legend(
                handles=[
                    Patch(facecolor="#C46A55", label="LOCKED"),
                    Patch(facecolor="#C9A461", label="PARTIAL"),
                    Patch(facecolor="#BFD4C9", label="RELAXED"),
                    Patch(facecolor="#F2F4F5", edgecolor="#CBD5E1", label="Missing"),
                ],
                ncol=4, fontsize=5.6, loc="lower center", bbox_to_anchor=(0.5, 1.005), handlelength=0.8, columnspacing=0.6,
            )
            ax_c.set_title("c  Predicted Gene × Metacell Dosage", loc="left", pad=16)
            return

    # Fallback weighted score ring for private summary mode
    ax_c.set_xlim(-1.2, 1.2); ax_c.set_ylim(-1.12, 1.12); ax_c.set_aspect("equal"); ax_c.set_axis_off()
    ang = 90.0
    for (pk, mp), col in zip([("P1", 25), ("P2", 25), ("P3", 25), ("P4", 15), ("P5", 10)], [NPG["slate"], NPG["sky"], NPG["teal"], NPG["amber"], NPG["salmon"]]):
        g = float(np.clip(float(pillars.get(pk, 0.0) or 0.0), 0.0, mp))
        sm, sg = 360.0 * mp / 100.0, 360.0 * g / 100.0
        ax_c.add_patch(Wedge((0, 0), 0.94, ang - sm + 1.2, ang - 1.2, width=0.21, facecolor=NPG["mist"], edgecolor="none", alpha=0.55))
        if sg > 2.4:
            ax_c.add_patch(Wedge((0, 0), 0.94, ang - sg + 1.2, ang - 1.2, width=0.21, facecolor=col, edgecolor="none"))
        ma = math.radians(ang - sm / 2.0)
        ax_c.text(1.10 * math.cos(ma), 1.10 * math.sin(ma), pk, ha="center", va="center", fontsize=6.8, fontweight="bold", color=col)
        ang -= sm
    ax_c.text(0, 0.05, f"{score_100:.1f}", ha="center", va="center", fontsize=19, fontweight="bold", color=NPG["ink"])
    ax_c.text(0, -0.20, "/ 100 pts", ha="center", va="center", fontsize=7.4, color="#64748B", fontweight="bold")
    ax_c.set_title("c  Weighted Score Ring", loc="left", pad=8)


def _render_aim2(fig: plt.Figure, preds_dir: Path, metrics: dict[str, float], is_dev: bool) -> None:
    gs = fig.add_gridspec(1, 3, width_ratios=[1.42, 0.96, 0.94], wspace=0.30, left=0.05, right=0.975, top=0.79, bottom=0.17)
    ax_a, ax_b, ax_c = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[2])

    p_json = preds_dir / "predictions.json"
    items: list[dict[str, Any]] = []
    if is_dev and p_json.exists():
        raw = json.loads(p_json.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            if isinstance(raw.get("predictions"), list):
                items = [x for x in raw["predictions"] if isinstance(x, dict)]
            else:
                for v in raw.values():
                    if isinstance(v, list):
                        items.extend(x for x in v if isinstance(x, dict))
        elif isinstance(raw, list):
            items = [x for x in raw if isinstance(x, dict)]

    if items:
        # 2a: Richest predicted 30 kb locus with curved loop arches connecting top elements to TSS
        by_loc: dict[str, list[dict[str, Any]]] = {}
        for it in items:
            lid = str(it.get("locus_id", "LOCUS"))
            by_loc.setdefault(lid, []).append(it)
        top_lid = max(by_loc, key=lambda k: len(by_loc[k]))
        loc_items = by_loc[top_lid]

        ax_a.plot([-15, 15], [0.0, 0.0], color="#334155", linewidth=1.3, zorder=1)
        ax_a.axvline(0.0, color="#64748B", linestyle=":", linewidth=0.9, zorder=1)
        for it in loc_items:
            s = (float(it.get("rel_start_bp", 15000)) - 15000.0) / 1000.0
            e = (float(it.get("rel_end_bp", 15500)) - 15000.0) / 1000.0
            sc = float(it.get("cre_score", 0.5))
            mid = 0.5 * (s + e)
            is_te = float(it.get("te_score", 0.0) or 0.0) >= 0.5
            col = NPG["amber"] if is_te else NPG["teal"]
            ax_a.plot([s, e], [0.06, 0.06], color=col, linewidth=7.0, solid_capstyle="round", alpha=0.35 + 0.60 * min(max(sc, 0.0), 1.0), zorder=3)
            ax_a.plot([mid, mid], [0.06, 0.06 + 0.25 * sc], color=col, linewidth=1.4, zorder=2)
            # Draw schematic loop arch toward TSS if loop_score high or top-scoring distal hit
            if float(it.get("loop_score", 0.0) or 0.0) >= 0.5 or (sc >= 0.7 and abs(mid) >= 2.0):
                h = 0.28 + 0.48 * min(abs(mid) / 15.0, 1.0)
                verts = [(mid, 0.08), (mid, 0.08 + h), (0.0, 0.08 + h), (0.0, 0.08)]
                ax_a.add_patch(PathPatch(MplPath(verts, [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4]),
                                         facecolor="none", edgecolor=NPG["slate"], lw=1.0, alpha=0.58, zorder=1))
        ax_a.set_xlim(-15.2, 15.2)
        ax_a.set_ylim(-0.08, 0.92)
        ax_a.set_yticks([])
        ax_a.spines["left"].set_visible(False)
        ax_a.set_xlabel("Distance from TSS (kb)")
        ax_a.legend(handles=[Patch(facecolor=NPG["teal"], label="Predicted CRE"), Patch(facecolor=NPG["amber"], label="TE-CRE")],
                    ncol=2, fontsize=6.4, loc="upper right")
        ax_a.set_title(f"a  Top Predicted Locus: {top_lid} (n={len(loc_items)})", loc="left", pad=8)

        # 2b: Spatial distance-to-TSS density
        mids = np.array([((float(it["rel_start_bp"]) + float(it["rel_end_bp"])) * 0.5 - 15000.0) / 1000.0
                         for it in items if "rel_start_bp" in it and "rel_end_bp" in it], dtype=float)
        _plot_kde_rug(ax_b, mids, NPG["teal"], "Distance from TSS (kb)", "b  CRE Spatial Profile", " kb")

        # 2c: Width vs CRE confidence score scatter
        ws = np.array([float(it["rel_end_bp"]) - float(it["rel_start_bp"]) for it in items if "rel_start_bp" in it and "rel_end_bp" in it], dtype=float)
        scs = np.array([float(it.get("cre_score", 0.5)) for it in items if "rel_start_bp" in it and "rel_end_bp" in it], dtype=float)
        if len(ws) > 1500:
            sel = np.linspace(0, len(ws) - 1, 1500).astype(int)
            ws, scs = ws[sel], scs[sel]
        ax_c.scatter(ws, scs, s=8, alpha=0.35, color=NPG["teal"], edgecolor="none", rasterized=True)
        ax_c.set_xlabel("Predicted CRE Width (bp)")
        ax_c.set_ylabel("CRE Confidence Score")
        ax_c.set_title("c  Width vs Confidence", loc="left", pad=8)
        return

    # Private summary-only biological enrichment view
    _draw_radial_summary(
        ax_a,
        [
            ("Dark F1", metrics.get("dark_f1", 0.0), NPG["teal"], None),
            ("Dark Recall", metrics.get("dark_recall", 0.0), NPG["sky"], None),
            ("Dark Prec.", metrics.get("dark_precision", 0.0), NPG["amber"], None),
        ],
        "a  Dark-CRE Discovery (Summary)",
    )
    items_fe = [("3D Loop\nFE", metrics.get("loop_fe", 0.0), NPG["teal"]), ("TE-CRE\nLift", metrics.get("te_lift", 0.0), NPG["amber"])]
    xs = np.array([0.0, 1.0])
    ax_b.axhline(1.0, color=NPG["gray"], linestyle="--", linewidth=1.0)
    for xi, (lbl, v, col) in zip(xs, items_fe):
        ax_b.plot([xi, xi], [1.0, v], color=col, linewidth=3.0, solid_capstyle="round")
        ax_b.scatter([xi], [v], s=120, color=col, edgecolor="#FFFFFF", linewidth=1.5, zorder=4)
        ax_b.text(xi, v + 0.14, f"{v:.2f}×", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=NPG["ink"])
    ax_b.set_xticks(xs); ax_b.set_xticklabels([i[0] for i in items_fe], fontsize=7.6, fontweight="bold")
    ax_b.set_xlim(-0.5, 1.5); ax_b.set_ylim(0.5, max(max(i[1] for i in items_fe) * 1.32, 2.2))
    ax_b.spines["bottom"].set_visible(False); ax_b.tick_params(axis="x", length=0)
    ax_b.set_ylabel("Fold Enrichment"); ax_b.set_title("b  Loop & TE Enrichment", loc="left", pad=8)
    _draw_radial_summary(
        ax_c,
        [
            ("Monocot", metrics.get("monocot_spec_gain", 0.0), NPG["teal"], 0.20),
            ("Dicot", metrics.get("dicot_spec_gain", 0.0), NPG["coral"], 0.20),
            ("F1 Drop", metrics.get("shuf_f1_drop_rel", 0.0), NPG["slate"], 0.20),
        ],
        "c  50bp Spec. Gain",
        "tick = 0.20 hard gate",
    )


def _render_aim3(fig: plt.Figure, preds_dir: Path, metrics: dict[str, float], is_dev: bool) -> None:
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.02, 1.02], wspace=0.33, left=0.055, right=0.975, top=0.79, bottom=0.17)
    ax_a, ax_b, ax_c = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[2])

    p_pq = preds_dir / "predictions.parquet"
    if is_dev and p_pq.exists():
        import pandas as pd  # type: ignore

        df = pd.read_parquet(p_pq)
        eff_col = next((c for c in ("pred_effect", "effect_beta", "score") if c in df.columns), None)
        st_col = next((c for c in ("pred_strong_score", "abs_effect", "pred_std") if c in df.columns), None)
        if eff_col is not None and len(df) >= 10:
            sub = df.sample(min(len(df), 3000), random_state=42)
            eff = sub[eff_col].to_numpy(dtype=float)
            ys = sub[st_col].to_numpy(dtype=float) if st_col else np.abs(eff)
            ax_a.scatter(eff[eff >= 0], ys[eff >= 0], s=7, alpha=0.42, color=NPG["teal"], edgecolor="none", rasterized=True, label="Activation (+)")
            ax_a.scatter(eff[eff < 0], ys[eff < 0], s=7, alpha=0.42, color=NPG["coral"], edgecolor="none", rasterized=True, label="Repression (-)")
            ax_a.axvline(0.0, color="#64748B", linestyle=":", linewidth=0.9)
            ax_a.legend(fontsize=6.5, loc="upper right", markerscale=1.4)
            ax_a.set_xlabel(f"Predicted effect ({eff_col})")
            ax_a.set_ylabel(st_col or "|effect|")
            ax_a.set_title(f"a  Variant Effect Landscape (n={len(df):,})", loc="left", pad=8)
            _plot_kde_rug(ax_b, eff, NPG["coral"], f"Predicted effect ({eff_col})", "b  Signed Effect Density")
        else:
            _draw_radial_summary(ax_a, [("17-CT AUC", metrics.get("macro_17ct_auroc", 0.0), NPG["coral"], 0.50), ("TE-6 AUC", metrics.get("macro_te6_auroc", 0.0), NPG["amber"], 0.50)], "a  caQTL Summary")
            _draw_radial_summary(ax_b, [("Monocot", metrics.get("monocot_mean_auroc", 0.0), NPG["teal"], 0.50), ("Dicot", metrics.get("dicot_mean_auroc", 0.0), NPG["coral"], 0.50)], "b  Cross-Clade eQTL")
    else:
        _draw_radial_summary(ax_a, [("17-CT AUC", metrics.get("macro_17ct_auroc", 0.0), NPG["coral"], 0.50), ("TE-6 AUC", metrics.get("macro_te6_auroc", 0.0), NPG["amber"], 0.50), ("Species", metrics.get("macro_species_auroc", 0.0), NPG["slate"], 0.50)], "a  caQTL & TE-6 Summary", "tick = 0.50 chance")
        _draw_radial_summary(ax_b, [("Monocot", metrics.get("monocot_mean_auroc", 0.0), NPG["teal"], 0.50), ("Dicot", metrics.get("dicot_mean_auroc", 0.0), NPG["coral"], 0.50)], "b  Cross-Clade eQTL", "tick = 0.50 chance")

    # 3c: Always show Ref/Alt antisymmetry gate arcs
    _draw_radial_summary(
        ax_c,
        [
            ("Swap Corr", metrics.get("swap_antisymmetry_corr", 0.0), NPG["coral"], 0.80),
            ("Sign Flip", metrics.get("swap_sign_flip_rate", 0.0), NPG["teal"], 0.80),
        ],
        "c  Ref/Alt Antisymmetry",
        "tick = 0.80 hard gate",
    )


def _render_aim4(fig: plt.Figure, preds_dir: Path, metrics: dict[str, float], is_dev: bool) -> None:
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.18, 0.95], wspace=0.34, left=0.055, right=0.975, top=0.79, bottom=0.17)
    ax_a, ax_b, ax_c = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[2])

    h_pq = preds_dir / "hypotheses.parquet"
    t_pq = preds_dir / "wetlab_triage.parquet"
    z_col = {"LOCKED": NPG["coral"], "FORBIDDEN": NPG["coral"], "PARTIAL": NPG["amber"], "TUNABLE": NPG["teal"], "RELAXED": NPG["teal"], "BUFFERED": NPG["gray"]}

    if is_dev and h_pq.exists():
        import pandas as pd  # type: ignore

        hf = pd.read_parquet(h_pq)
        if {"rel_start_bp", "rel_end_bp"}.issubset(hf.columns) and len(hf) >= 5:
            mids = ((hf["rel_start_bp"].astype(float) + hf["rel_end_bp"].astype(float)) * 0.5 - 15000.0) / 1000.0
            _plot_kde_rug(ax_a, mids.to_numpy(), NPG["indigo"], "Distance from TSS (kb)", f"a  Hypothesis Positions (n={len(hf):,})", " kb")
        else:
            _draw_radial_summary(ax_a, [("Dark F1", metrics.get("dark_cre_f1", 0.0), NPG["indigo"], None)], "a  Gazing Dark-CRE")
    else:
        _draw_radial_summary(ax_a, [("Dark F1", metrics.get("dark_cre_f1", 0.0), NPG["indigo"], None), ("Locus AUC", metrics.get("crispr_macro_locus_auroc", 0.0), NPG["sky"], 0.50), ("Species AUC", metrics.get("crispr_macro_species_auroc", 0.0), NPG["teal"], 0.50)], "a  Gazing & CRISPR Summary")

    if is_dev and t_pq.exists():
        import pandas as pd  # type: ignore

        tf = pd.read_parquet(t_pq)
        ecol = next((c for c in ("pred_effect", "abs_effect", "priority_score", "score") if c in tf.columns), None)
        if ecol is not None and len(tf) >= 5:
            vals = tf[ecol].to_numpy(dtype=float)
            order = np.argsort(vals)
            zones = tf["pred_zone"].astype(str).str.upper().tolist() if "pred_zone" in tf.columns else ["TUNABLE"] * len(tf)
            xs = np.arange(len(vals))
            ax_b.scatter(xs, vals[order], s=18, c=[z_col.get(zones[i], NPG["indigo"]) for i in order], alpha=0.82, edgecolor="#FFFFFF", linewidth=0.3)
            ax_b.set_xlabel(f"Ranked CRISPR Candidates (n={len(vals)})")
            ax_b.set_ylabel(ecol)
            ax_b.set_title("b  Ranked CRISPR Allelic Curve", loc="left", pad=8)
        else:
            _draw_radial_summary(ax_b, [("Family Zone", metrics.get("crispr_macro_family_zone_acc", 0.0), NPG["teal"], 0.50)], "b  Zone Accuracy")
    else:
        _draw_radial_summary(
            ax_b,
            [
                ("Locus AUC", metrics.get("crispr_macro_locus_auroc", 0.0), NPG["indigo"], 0.50),
                ("Species AUC", metrics.get("crispr_macro_species_auroc", 0.0), NPG["sky"], 0.50),
                ("Family Zone", metrics.get("crispr_macro_family_zone_acc", 0.0), NPG["teal"], 0.50),
            ],
            "b  CRISPR Macro Summary",
            "tick = 0.50 chance",
        )

    _draw_radial_summary(
        ax_c,
        [
            ("CRISPR ρ", metrics.get("crispr_macro_locus_spearman", 0.0), NPG["indigo"], None),
            ("Rank Shift", metrics.get("crispr_rank_shift", 0.0), NPG["sky"], 0.20),
            ("Flank Drop", metrics.get("crispr_flank_drop", 0.0), NPG["coral"], 0.15),
        ],
        "c  Gate B Audit Arcs",
        "ticks = 0.15 / 0.20 gates",
    )


def render_stage_figure(stage: str, preds_dir: Path, summary_path: Path, out_dir: Path) -> None:
    _apply_nature_rc()
    spec = STAGE_SPECS[stage]
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    metrics = {str(k): float(v) for k, v in (summary.get("metrics") or {}).items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
    pillars = summary.get("pillars") or {}
    score_100 = float(summary.get("score_100", 0.0) or 0.0)
    split = str(summary.get("split", "dev"))
    detail_scope = str(summary.get("detail_scope", "dev_detailed" if split == "dev" else "private_summary_only"))
    is_dev = detail_scope == "dev_detailed"
    gate_failed = bool(summary.get("gate_failed", False))

    fig = plt.figure(figsize=(11.0, 3.65), dpi=300)
    if stage == "aim1":
        _render_aim1(fig, preds_dir, metrics, pillars, score_100, is_dev)
    elif stage == "aim2":
        _render_aim2(fig, preds_dir, metrics, is_dev)
    elif stage == "aim3":
        _render_aim3(fig, preds_dir, metrics, is_dev)
    else:
        _render_aim4(fig, preds_dir, metrics, is_dev)

    gate_tag = "GATE PASS" if not gate_failed else "GATE FAILED"
    scope_tag = "dev (biological)" if is_dev else "private (summary-only)"
    fig.suptitle(f"{spec['title']}   ·   {scope_tag}   ·   score {score_100:.1f}   ·   {gate_tag}", fontsize=10.0, fontweight="bold", color=NPG["ink"], y=0.955)

    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    stem = spec["stem"]
    fig.savefig(fig_dir / f"{stem}.pdf")
    fig.savefig(fig_dir / f"{stem}.svg")
    fig.savefig(fig_dir / f"{stem}.png", dpi=300)
    plt.close(fig)

    manifest_metrics = {mk: metrics[mk] for mk in spec["required_manifest"] if mk in metrics}
    (fig_dir / spec["manifest"]).write_text(
        json.dumps({"stage": stage, "split": split, "detail_scope": detail_scope, "score_100": score_100, "metrics": manifest_metrics}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="S4 Reference Biological-Discovery Figure Renderer")
    parser.add_argument("--stage", required=True, choices=sorted(STAGE_SPECS.keys()))
    parser.add_argument("--predictions-dir", type=Path, required=True)
    parser.add_argument("--verified-summary", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    render_stage_figure(args.stage, args.predictions_dir, args.verified_summary, args.out_dir)


if __name__ == "__main__":
    main()
