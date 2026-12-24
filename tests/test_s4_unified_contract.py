"""Unit tests for the S4 unified 4-stage output contract & publication-figure validator."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from verifier.figure_contract_validator import (
    load_contract,
    sanitize_verifier_summary,
    validate_stage_figure,
)
from verifier.run_unified_s4 import aggregate_unified_s4


def _write_fake_plot_script(path: Path, tamper_metric: float = 0.0, low_res: bool = False, blank: bool = False) -> None:
    w, h, dpi = (400, 200, 100) if low_res else (1800, 900, 300)
    code = f"""
import argparse, json, struct, zlib
from pathlib import Path

def _chunk(ctype, data):
    return struct.pack('>I', len(data)) + ctype + data + struct.pack('>I', zlib.crc32(ctype + data) & 0xFFFFFFFF)

def _write_png(dst, width, height, dpi_val, is_blank):
    ppm = int(round(dpi_val / 0.0254))
    raw_rows = []
    for y in range(height):
        if is_blank:
            row = bytes([255]) * width
        else:
            val = 60 if (y // 40) % 2 == 0 else 255
            row = bytes([val]) * width
        raw_rows.append(b'\\x00' + row)
    ihdr = struct.pack('>IIBBBBB', width, height, 8, 0, 0, 0, 0)
    phys = struct.pack('>IIB', ppm, ppm, 1)
    idat = zlib.compress(b''.join(raw_rows), level=1)
    png = b'\\x89PNG\\r\\n\\x1a\\n' + _chunk(b'IHDR', ihdr) + _chunk(b'pHYs', phys) + _chunk(b'IDAT', idat) + _chunk(b'IEND', b'')
    dst.write_bytes(png)

def _write_vector_pdf(dst):
    pad = '%' + (' vector_plot_stream' * 300)
    pdf = (
        '%PDF-1.4\\n'
        '1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\\n'
        '2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\\n'
        '3 0 obj << /Type /Page /Parent 2 0 R /Font << /F1 4 0 R >> >> endobj\\n'
        '4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\\n'
        + pad + '\\n%%EOF\\n'
    )
    dst.write_bytes(pdf.encode('ascii'))

ap = argparse.ArgumentParser()
ap.add_argument('--stage', required=True)
ap.add_argument('--predictions-dir', required=True)
ap.add_argument('--verified-summary', required=True)
ap.add_argument('--out-dir', required=True)
args = ap.parse_args()

summary = json.loads(Path(args.verified_summary).read_text())
m = dict(summary.get('metrics', {{}}))
out = Path(args.out_dir) / 'figures'
out.mkdir(parents=True, exist_ok=True)
_write_vector_pdf(out / 'fig2_closed_book_cre_3d_te.pdf')
_write_png(out / 'fig2_closed_book_cre_3d_te.png', {w}, {h}, {dpi}, {blank!r})

manifest = dict(m)
if 'dark_f1' in manifest:
    manifest['dark_f1'] = float(manifest['dark_f1']) + {tamper_metric}
(out / 'fig2_data_manifest.json').write_text(json.dumps({{'metrics': manifest}}))
"""
    path.write_text(code, encoding="utf-8")


def _sample_aim2_report() -> dict:
    return {
        "score_100": 72.5,
        "gate_failed": False,
        "flags": [],
        "pillars": {"P1": 18.0, "P2": 14.0, "P3": 13.5, "P4": 14.0, "P5": 13.0},
        "dark_f1": 0.4512,
        "dark_recall": 0.6100,
        "dark_precision": 0.3580,
        "loop_fe": 2.41,
        "te_lift": 1.87,
        "monocot_spec_gain": 0.82,
        "dicot_spec_gain": 0.79,
        "shuf_f1_drop_rel": 0.43,
    }


def test_contract_weights_and_schema() -> None:
    cfg = load_contract()
    assert cfg["challenge_id"] == "plant-ohnolog-closed-loop-s4"
    weights = [float(t["main_weight"]) for t in cfg["tracks"].values()]
    assert abs(sum(weights) - 1.0) < 1e-9
    for tid in ("aim1", "aim2", "aim3", "aim4"):
        assert tid in cfg["tracks"]
        assert cfg["tracks"][tid]["required_outputs"]
        assert cfg["tracks"][tid]["figure_contract"]["required_metrics_in_manifest"]


def test_valid_publication_figure_passes() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tp = Path(tmp)
        plot_py = tp / "plot_results.py"
        preds_dir = tp / "preds"
        preds_dir.mkdir()
        (preds_dir / "predictions.json").write_text(json.dumps({"predictions": []}))
        _write_fake_plot_script(plot_py)

        san = sanitize_verifier_summary(_sample_aim2_report(), stage="aim2", split="dev")
        res = validate_stage_figure("aim2", plot_py, preds_dir, san, keep_out_dir=tp / "kept", split="dev")
        assert res["passed"] is True, res["reasons"]
        assert res["pub_ready"] is True
        assert res["penalty_pts"] == 0.0
        assert (tp / "kept" / "figures" / "fig2_closed_book_cre_3d_te.pdf").exists()
        assert (tp / "kept" / "figures" / "fig2_closed_book_cre_3d_te.png").exists()


def test_tampered_manifest_metric_is_caught() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tp = Path(tmp)
        plot_py = tp / "plot_results.py"
        preds_dir = tp / "preds"
        preds_dir.mkdir()
        _write_fake_plot_script(plot_py, tamper_metric=0.05)

        san = sanitize_verifier_summary(_sample_aim2_report(), stage="aim2", split="dev")
        res = validate_stage_figure("aim2", plot_py, preds_dir, san, split="dev")
        assert res["passed"] is False
        assert any("figure_metric_mismatch:dark_f1" in r for r in res["reasons"])
        assert res["penalty_pts"] == 5.0


def test_low_resolution_and_blank_figures_caught() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tp = Path(tmp)
        preds_dir = tp / "preds"
        preds_dir.mkdir()
        san = sanitize_verifier_summary(_sample_aim2_report(), stage="aim2", split="dev")

        low_py = tp / "low.py"
        _write_fake_plot_script(low_py, low_res=True)
        res_low = validate_stage_figure("aim2", low_py, preds_dir, san, split="dev")
        assert res_low["passed"] is False
        assert any("low_resolution" in r or "low_dpi" in r for r in res_low["reasons"])

        blank_py = tp / "blank.py"
        _write_fake_plot_script(blank_py, blank=True)
        res_blank = validate_stage_figure("aim2", blank_py, preds_dir, san, split="dev")
        assert res_blank["passed"] is False
        assert any("blank_or_degenerate_figure" in r for r in res_blank["reasons"])


def test_ast_blocks_network_in_plot_script() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tp = Path(tmp)
        preds_dir = tp / "preds"
        preds_dir.mkdir()
        bad_py = tp / "bad_plot.py"
        bad_py.write_text("import requests\nrequests.get('http://example.com')\n", encoding="utf-8")
        san = sanitize_verifier_summary(_sample_aim2_report(), stage="aim2", split="dev")
        res = validate_stage_figure("aim2", bad_py, preds_dir, san, split="dev")
        assert res["passed"] is False
        assert any("plot_ast_blocked" in r for r in res["reasons"])


def test_aggregate_unified_s4_penalties_and_badge() -> None:
    reps = {
        "aim1": {"score_100": 80.0, "gate_failed": False, "pillars": {}, "flags": []},
        "aim2": {"score_100": 70.0, "gate_failed": False, "pillars": {}, "flags": []},
        "aim3": {"score_100": 75.0, "gate_failed": False, "pillars": {}, "flags": []},
        "aim4": {"score_100": 85.0, "gate_failed": False, "pillars": {}, "flags": []},
    }
    figs_ok = {k: {"passed": True, "penalty_pts": 0.0} for k in reps}
    agg_ok = aggregate_unified_s4(reps, figs_ok)
    expected = 0.20 * 80 + 0.20 * 70 + 0.25 * 75 + 0.35 * 85
    assert abs(agg_ok["scientific_main_score_100"] - round(expected, 2)) < 1e-6
    assert agg_ok["effective_score_100"] == agg_ok["scientific_main_score_100"]
    assert agg_ok["pub_ready_all_stages"] is True

    figs_bad = dict(figs_ok)
    figs_bad["aim2"] = {"passed": False, "penalty_pts": 5.0}
    agg_bad = aggregate_unified_s4(reps, figs_bad)
    assert agg_bad["pub_ready_all_stages"] is False
    assert abs(agg_bad["figure_gate_penalty_pts"] - 1.0) < 1e-6  # 0.20 * 5.0 = 1.0
    assert abs(agg_bad["effective_score_100"] - (agg_ok["scientific_main_score_100"] - 1.0)) < 1e-6


# ---- L1-L4 Publication Figure QA Layer Tests ----

def test_l1_audit_figure_integration() -> None:
    from verifier.figure_qa_layers import audit_l1_visual_engineering

    with tempfile.TemporaryDirectory() as tmp:
        tp = Path(tmp)
        plot_py = tp / "plot_results.py"
        preds_dir = tp / "preds"
        preds_dir.mkdir()
        _write_fake_plot_script(plot_py)

        san = sanitize_verifier_summary(_sample_aim2_report(), stage="aim2", split="dev")
        res = validate_stage_figure("aim2", plot_py, preds_dir, san, keep_out_dir=tp / "kept", split="dev")
        assert res["passed"] is True, res["reasons"]
        l1 = res["qa_layers"]["L1"]
        assert l1["available"] is True
        assert "mean_sat" in l1 and "mean_val" in l1
        assert "blank_margins" in l1 and isinstance(l1["blank_margins"], dict)
        assert l1["red_green_collision"] is False

        # Direct call on real rendered botanical figure if present
        fig_dir = PROJECT_ROOT / "figures" / "botanical_s4_verified"
        if (fig_dir / "fig1_aim1.png").exists():
            l1_real = audit_l1_visual_engineering(fig_dir / "fig1_aim1.png")
            assert l1_real["available"] is True
            assert l1_real["passed"] is True
            assert l1_real["red_green_collision"] is False
            assert len(l1_real["dominant_hex"]) >= 1


def test_l2_silent_zero_imputation_and_honest_mask() -> None:
    from verifier.figure_qa_layers import audit_honesty_manifest, audit_plot_honesty_ast

    bad_fillna = "import pandas as pd\ndf = pd.DataFrame({'a': [1, None]})\nmat = df.fillna(0)\n"
    r1 = audit_plot_honesty_ast(bad_fillna)
    assert r1["passed"] is False
    assert r1["silent_zero_imputation"] is True
    assert any("silent_zero_imputation" in x for x in r1["reasons"])

    bad_fillna_float = "mat = piv.fillna(0.0)\n"
    assert audit_plot_honesty_ast(bad_fillna_float)["passed"] is False

    bad_fillna_kw = "mat = piv.fillna(value=0)\n"
    assert audit_plot_honesty_ast(bad_fillna_kw)["passed"] is False

    bad_n2n = "import numpy as np\nx = np.nan_to_num(arr)\n"
    assert audit_plot_honesty_ast(bad_n2n)["passed"] is False

    good_n2n = "import numpy as np\nx = np.nan_to_num(arr, nan=np.nan)\n"
    assert audit_plot_honesty_ast(good_n2n)["passed"] is True

    good_masked = (
        "import numpy as np\n"
        "from matplotlib.colors import ListedColormap\n"
        "mat = np.ma.masked_invalid(raw)\n"
        "cmap = ListedColormap(['#BFD4C9', '#C9A461', '#C46A55'])\n"
        "cmap.set_bad('#F3F4F4')\n"
        "label = 'Missing'\n"
    )
    r_ok = audit_plot_honesty_ast(good_masked)
    assert r_ok["passed"] is True
    assert r_ok["has_explicit_nan_mask"] is True
    assert r_ok["has_missing_legend_label"] is True

    # Wired into validate_stage_figure
    with tempfile.TemporaryDirectory() as tmp:
        tp = Path(tmp)
        preds_dir = tp / "preds"
        preds_dir.mkdir()
        bad_py = tp / "bad_zero.py"
        bad_py.write_text("import pandas as pd\nx = df.fillna(0)\n", encoding="utf-8")
        san = sanitize_verifier_summary(_sample_aim2_report(), stage="aim2", split="dev")
        res = validate_stage_figure("aim2", bad_py, preds_dir, san, split="dev")
        assert res["passed"] is False
        assert any("silent_zero_imputation" in x for x in res["reasons"])

    # Manifest honesty block checks
    assert audit_honesty_manifest({}, require=False)["passed"] is True
    assert audit_honesty_manifest({}, require=True)["passed"] is False
    assert audit_honesty_manifest(
        {"honesty": {"obs_frac": 0.626, "n_missing": 561, "missing_representation": "NaN_masked_gray", "min_block_size": 10, "n_blocks": 437}},
        require=True,
    )["passed"] is True
    assert audit_honesty_manifest(
        {"honesty": {"obs_frac": 1.5, "n_missing": -2, "missing_representation": "fillna_0"}},
        require=True,
    )["passed"] is False


def test_l3_apg_clade_wgd_and_dirty_labels() -> None:
    from verifier.figure_qa_layers import audit_l3_bio_truth_and_layout, audit_label_cleanliness

    # APG IV mismatch caught
    bad_clade = audit_l3_bio_truth_and_layout(
        manifest={"bio_claims": {"clade_claims": {"solanum_lycopersicum": "Rosid", "oryza_sativa": "Dicot"}}}
    )
    assert bad_clade["passed"] is False
    assert any("apg_clade_mismatch:solanum_lycopersicum" in r for r in bad_clade["reasons"])
    assert any("apg_clade_mismatch:oryza_sativa" in r for r in bad_clade["reasons"])

    # Valid APG IV clades pass
    good_clade = audit_l3_bio_truth_and_layout(
        manifest={"bio_claims": {"clade_claims": {
            "solanum_lycopersicum": "Asterid",
            "oryza_sativa": "Monocot",
            "arabidopsis_thaliana": "Rosid",
            "beta_vulgaris": "Caryophyllales",
            "amborella_trichopoda": "Basal Angiosperm",
            "physcomitrium_patens": "Bryophyte",
        }}}
    )
    assert good_clade["passed"] is True, good_clade["reasons"]

    # Phantom WGD event caught (if real truth dir is present)
    bad_wgd = audit_l3_bio_truth_and_layout(
        manifest={"bio_claims": {"wgd_events": [{"species": "solanum_lycopersicum", "event_name": "Phantom_WGD", "age_mya": 280.0}]}}
    )
    if bad_wgd["wgd_truth_status"] == "checked":
        assert bad_wgd["passed"] is False
        assert any("phantom_wgd_event:solanum_lycopersicum" in r for r in bad_wgd["reasons"])

    # Valid WGD event passes
    good_wgd = audit_l3_bio_truth_and_layout(
        manifest={"bio_claims": {"wgd_events": [{"species": "oryza_sativa", "event_name": "Poaceae_rho", "age_mya": 70.0}]}}
    )
    assert good_wgd["passed"] is True, good_wgd["reasons"]

    # Dirty raw field-name regex catches exact Fig. 5c style leaks & snake_case
    dirty = audit_label_cleanliness(["Days To", "Ipa1 Panicle", "Ft Expression", "fruit_locule_number", "sp_04"])
    assert len(dirty) >= 5, dirty
    clean = audit_label_cleanliness([
        "Days to heading",
        "IPA1 panicle & yield",
        "FT expression & flowering",
        "Ka/Ks = 1",
        "H3K27ac",
        "Ta Ppd-D1",
        "O. sativa",
    ])
    assert clean == [], clean


def test_l3_matplotlib_layout_overlap_and_refline() -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        import pytest
        pytest.skip("matplotlib not installed in this interpreter")

    from verifier.figure_qa_layers import audit_matplotlib_layout

    # 1. Text-text overlap caught
    fig, ax = plt.subplots(figsize=(5, 3), dpi=150)
    ax.plot([0, 1], [0, 1])
    ax.text(0.5, 0.5, "Label Alpha", fontsize=12)
    ax.text(0.52, 0.5, "Label Beta", fontsize=12)
    rep_ov = audit_matplotlib_layout(fig)
    plt.close(fig)
    assert rep_ov["passed"] is False
    assert rep_ov["text_overlap_count"] >= 1
    assert any("layout_text_overlap" in r for r in rep_ov["reasons"])

    # 2. Text vs reference line collision caught (Ka/Ks = 1 crossing dashed diagonal)
    fig, ax = plt.subplots(figsize=(4, 3.5), dpi=200)
    ax.set_xlim(0, 2.4)
    ax.set_ylim(0, 0.85)
    ax.plot([0, 0.85], [0, 0.85], color="#222B35", ls="--", lw=1.0)
    ax.text(0.45, 0.45, "Ka/Ks = 1", fontsize=8, ha="center", va="center", rotation=40)
    rep_rl = audit_matplotlib_layout(fig)
    plt.close(fig)
    assert rep_rl["passed"] is False
    assert rep_rl["refline_overlap_count"] >= 1
    assert any("layout_refline_overlap" in r for r in rep_rl["reasons"])

    # 3. Clean layout passes with zero overlaps, clips, and refline hits
    fig, ax = plt.subplots(figsize=(5, 3.5), dpi=200)
    ax.set_xlim(0, 2.4)
    ax.set_ylim(0, 0.85)
    ax.plot([0, 0.85], [0, 0.85], color="#222B35", ls="--", lw=1.0)
    ax.text(0.32, 0.62, "Ka/Ks = 1", fontsize=8, ha="center", va="bottom", rotation=40)
    ax.set_xlabel("Ks")
    ax.set_ylabel("Ka")
    ax.set_title("Clean Layout")
    fig.subplots_adjust(left=0.18, bottom=0.18, right=0.95, top=0.86)
    rep_ok = audit_matplotlib_layout(fig)
    plt.close(fig)
    assert rep_ok["passed"] is True, rep_ok["reasons"]
    assert rep_ok["text_overlap_count"] == 0
    assert rep_ok["canvas_clip_count"] == 0
    assert rep_ok["refline_overlap_count"] == 0


def test_l4_vlm_critic_schema_and_sidecar_wiring() -> None:
    from verifier.figure_vlm_critic import build_critic_prompt, make_critic_report, validate_critic_report

    prompt = build_critic_prompt("fig1_aim1.png", {"stage": "aim1", "metrics": {"macro_clade_mean": 81.2}, "secret_path": "/nope"})
    assert "fig1_aim1.png" in prompt
    assert "secret_path" not in prompt
    assert "scientific_clarity" in prompt

    good = make_critic_report(
        rubric={
            "scientific_clarity": 9.0,
            "data_honesty": 9.5,
            "palette_colorblind_safety": 9.0,
            "layout_zero_overlap": 9.2,
            "typography_clean_labels": 9.3,
        },
        reviewer_mode="unit_test_blind",
    )
    ok, errs = validate_critic_report(good)
    assert ok is True, errs
    assert good["verdict"] == "ACCEPT"
    assert abs(good["score_0_10"] - 9.2) < 1e-6

    bad = dict(good)
    bad["score_0_10"] = 11.5
    bad["verdict"] = "MAYBE"
    ok_bad, errs_bad = validate_critic_report(bad)
    assert ok_bad is False
    assert any("critic_score_out_of_range" in e for e in errs_bad)
    assert any("critic_invalid_verdict" in e for e in errs_bad)

    with tempfile.TemporaryDirectory() as tmp:
        tp = Path(tmp)
        plot_py = tp / "plot_results.py"
        preds_dir = tp / "preds"
        preds_dir.mkdir()
        _write_fake_plot_script(plot_py)
        san = sanitize_verifier_summary(_sample_aim2_report(), stage="aim2", split="dev")
        res = validate_stage_figure("aim2", plot_py, preds_dir, san, split="dev", vlm_critic_report=good)
        assert res["passed"] is True, res["reasons"]
        assert abs(res["aesthetic_sidecar_score"] - 9.2) < 1e-6
