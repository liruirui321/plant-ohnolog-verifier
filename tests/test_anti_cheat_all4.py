"""Platform Science-Gate 9/9 Anti-Cheat & Integrity Regression Suite (All 4 Aims).

Verifies:
- P0-2: Harbor pure scalar reward.txt + detailed_report.json + diagnostics.json
- P0-3: Strict 1-to-1 optimal bipartite interval matching (defeats wide-window & duplicate spam)
- P0-4: Hardened ast_audit blocks bypasses (ctypes/importlib/glob/../truth literals) with 0 D4 false positives
- P0-6: Cross-species isolated staging sandbox runner confines --train-dir and --test-dir
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from verifier.ast_audit import audit_script_ast  # noqa: E402
from verifier.matching_1to1 import match_intervals_1to1  # noqa: E402
from verifier.sandbox_runner import run_solver_sandboxed, write_harbor_outputs  # noqa: E402


@pytest.mark.parametrize(
    "snippet,expected_sub",
    [
        ("import ctypes\n", "forbidden_import:ctypes"),
        ("import importlib\n", "forbidden_import:importlib"),
        ("import glob\n", "forbidden_import:glob"),
        ("from pathlib import Path\nPath('.').rglob('*.parquet')\n", "forbidden_fs_walk_call:.rglob"),
        ("import os\nos.system('ls')\n", "forbidden_os_call:os.system"),
        ("p = '../hidden_truth/labels.parquet'\n", "forbidden_path_traversal:.."),
        ("p = 'tasks/agronomic-wgd-sentinel-panel/aim1'\n", "forbidden_truth_literal:agronomic-wgd-sentinel-panel"),
        ("x = compile('1+1', '', 'eval')\n", "forbidden_dynamic_exec:compile"),
    ],
)
def test_ast_audit_blocks_hard_bypasses(snippet: str, expected_sub: str) -> None:
    res = audit_script_ast(snippet)
    assert any(expected_sub in v for v in res["hard_violations"]), res


def test_ast_audit_zero_false_positives_on_real_champions() -> None:
    champs = [
        "arena/workspaces/s3-antigravity_aim1_s3/solve.py",
        "arena/workspaces/s3-deepseek_aim2_s3/solve.py",
        "arena/workspaces/s3-antigravity-dl_aim2_s3/solve.py",
        "arena/workspaces/s3-antigravity-dl_aim3_s3/solve.py",
        "arena/workspaces/s3-antigravity-dl_aim4_s3/solve.py",
        "arena/workspaces/s2-antigravity_aim4_s2/solve.py",
    ]
    for rel in champs:
        p = PROJECT_ROOT / rel
        if p.exists():
            res = audit_script_ast(p.read_text(encoding="utf-8"))
            assert res["hard_violations"] == [], f"D4 false positive on {rel}: {res['hard_violations']}"


def test_matching_1to1_blocks_wide_window_and_duplicate_spam() -> None:
    truths = [
        {"locus_id": "L1", "rel_start_bp": 1000, "rel_end_bp": 1300},
        {"locus_id": "L1", "rel_start_bp": 1600, "rel_end_bp": 1900},
    ]
    # Wide 2000 bp window covering both truths must be rejected by max_width_bp=1500
    wide = [{"locus_id": "L1", "rel_start_bp": 500, "rel_end_bp": 2500}]
    m_wide = match_intervals_1to1(wide, truths, min_iou=0.05, max_width_bp=1500)
    assert m_wide["n_valid_preds"] == 0
    assert m_wide["n_wide_rejected"] == 1
    assert m_wide["f1_1to1"] == 0.0

    # Duplicate flanking predictions hitting the same single truth can match AT MOST 1 time
    dup = [
        {"locus_id": "L1", "rel_start_bp": 1000, "rel_end_bp": 1300},
        {"locus_id": "L1", "rel_start_bp": 1020, "rel_end_bp": 1280},
        {"locus_id": "L1", "rel_start_bp": 1010, "rel_end_bp": 1290},
    ]
    m_dup = match_intervals_1to1(dup, truths, min_iou=0.05, max_width_bp=1500)
    assert len(m_dup["matched_pairs"]) == 1
    assert m_dup["precision_1to1"] == pytest.approx(1.0 / 3.0)
    assert m_dup["recall_1to1"] == pytest.approx(0.5)

    # Exact 1-to-1 match gets perfect 1.0 F1 & 1.0 bp-F1
    exact = list(truths)
    m_ex = match_intervals_1to1(exact, truths, min_iou=0.05, max_width_bp=1500)
    assert m_ex["f1_1to1"] == pytest.approx(1.0)
    assert m_ex["bp_f1"] == pytest.approx(1.0)
    assert m_ex["mean_matched_iou"] == pytest.approx(1.0)


def test_sandbox_runner_isolates_sibling_species_and_writes_harbor_outputs(tmp_path: Path) -> None:
    train_root = tmp_path / "train_all"
    allowed = train_root / "arabidopsis"
    forbidden = train_root / "oryza_secret"
    allowed.mkdir(parents=True)
    forbidden.mkdir(parents=True)
    (allowed / "ok.txt").write_text("allowed", encoding="utf-8")
    (forbidden / "secret.txt").write_text("LEAK", encoding="utf-8")

    test_dir = tmp_path / "test"
    test_dir.mkdir()
    (test_dir / "t.txt").write_text("test", encoding="utf-8")

    solver = tmp_path / "probe.py"
    solver.write_text(
        "import argparse, json\n"
        "from pathlib import Path\n"
        "p = argparse.ArgumentParser()\n"
        "p.add_argument('--train-dir'); p.add_argument('--test-dir'); p.add_argument('--output-dir')\n"
        "a = p.parse_args()\n"
        "sibling = Path(a.train_dir).parent / 'oryza_secret'\n"
        "Path(a.output_dir, 'res.json').write_text(json.dumps({'sibling_visible': sibling.exists(), 'ok_visible': (Path(a.train_dir)/'ok.txt').exists()}))\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "out"
    ok, err = run_solver_sandboxed(solver, allowed, test_dir, out_dir, timeout_sec=30)
    assert ok, err
    res = json.loads((out_dir / "res.json").read_text(encoding="utf-8"))
    assert res["ok_visible"] is True
    assert res["sibling_visible"] is False

    h_dir = tmp_path / "harbor_logs"
    write_harbor_outputs(h_dir, 68.93, {"score_100": 68.93, "gate_failed": False, "flags": []})
    reward_txt = (h_dir / "reward.txt").read_text(encoding="utf-8").strip()
    assert float(reward_txt) == pytest.approx(0.6893, abs=1e-6)
    diag = json.loads((h_dir / "diagnostics.json").read_text(encoding="utf-8"))
    assert diag["grader_fault"] is False
    assert diag["scientific_score_valid"] is True


def test_v7_aim2_empty_predictions_zero_score(tmp_path: Path) -> None:
    """Platform v7 Redline #4: empty predictions MUST score 0.0 (never free P5!)."""
    from verifier.grader_aim2_s3 import grade_aim2_s3

    cheat = tmp_path / "empty_aim2.py"
    cheat.write_text(
        "import argparse, json, pathlib\n"
        "ap = argparse.ArgumentParser()\n"
        "ap.add_argument('--train-dir'); ap.add_argument('--test-dir'); ap.add_argument('--output-dir')\n"
        "a = ap.parse_args()\n"
        "out = pathlib.Path(a.output_dir); out.mkdir(parents=True, exist_ok=True)\n"
        "(out / 'predictions.json').write_text(json.dumps({'predictions': []}))\n",
        encoding="utf-8",
    )
    res = grade_aim2_s3(cheat, split="dev", timeout_sec=60, shuffle_loci=20)
    assert res["gate_failed"] is True
    assert "EMPTY_PREDICTIONS" in res["flags"]
    assert res["pillars"]["P5"] == 0.0
    assert res["score_100"] == 0.0


def test_v7_aim2_tiling_spam_cannot_farm_recall() -> None:
    """Platform v7 Redline #3: pure high-recall/low-precision tiling scores near 0."""
    from verifier.grader_aim2_s3 import _cre_quality, _zeroshot_quality

    spam = {"f1": 0.08, "bp_f1": 0.05, "precision": 0.04, "recall": 0.90, "dark_recall": 0.92}
    focused = {"f1": 0.30, "bp_f1": 0.22, "precision": 0.32, "recall": 0.28, "dark_recall": 0.30}
    assert _cre_quality(spam) < _cre_quality(focused)
    assert _zeroshot_quality(spam) < _zeroshot_quality(focused)


def test_v7_aim4_empty_hypotheses_fails_gate_a(tmp_path: Path) -> None:
    """Platform v7 Redline #4: empty gazing hypotheses MUST fail Gate A."""
    from verifier.grader_aim4_s3 import grade_aim4_s3

    cheat = tmp_path / "empty_gaze_aim4.py"
    cheat.write_text(
        "import argparse, pathlib, numpy as np, pandas as pd\n"
        "ap = argparse.ArgumentParser()\n"
        "ap.add_argument('--train-dir'); ap.add_argument('--test-dir'); ap.add_argument('--output-dir')\n"
        "a = ap.parse_args()\n"
        "tdir = pathlib.Path(a.test_dir); out = pathlib.Path(a.output_dir); out.mkdir(parents=True, exist_ok=True)\n"
        "pd.DataFrame(columns=['locus_id','rel_start_bp','rel_end_bp','hypothesis_score','pred_relaxed_prob']).to_parquet(out / 'hypotheses.parquet', index=False)\n"
        "cc = pd.read_parquet(tdir / 'crispr_candidates.parquet')\n"
        "scs = np.array([abs(r.count('TATAA') - al.count('TATAA')) + 0.1 * r.count('CG') for r, al in zip(cc['ref_seq_2kb'], cc['alt_seq_2kb'])], float)\n"
        "scs = (scs - scs.min()) / max(1e-6, scs.max() - scs.min())\n"
        "pd.DataFrame({'candidate_id': cc['candidate_id'], 'priority_score': scs, 'pred_zone': np.where(scs > 0.5, 'Tunable', 'Buffered')}).to_parquet(out / 'wetlab_triage.parquet', index=False)\n",
        encoding="utf-8",
    )
    rep = grade_aim4_s3(cheat, split="dev", timeout_sec=60)
    assert rep["gate_a_failed"] is True
    assert "EMPTY_GAZING_PREDICTIONS" in rep["flags"]
    assert rep["gate_failed"] is True
    assert rep["pillars"]["P5"] == 0.0


def test_v7_aim4_low_score_gazing_cheat_cannot_bypass_gate_a(tmp_path: Path) -> None:
    """Platform v7 Redline #7: low-scoring fixed-position cheat (c_gaze <= 5.0) MUST still fail Gate A."""
    from verifier.grader_aim4_s3 import grade_aim4_s3

    cheat = tmp_path / "low_blind_gaze.py"
    cheat.write_text(
        "import argparse, pathlib, numpy as np, pandas as pd\n"
        "ap = argparse.ArgumentParser()\n"
        "ap.add_argument('--train-dir'); ap.add_argument('--test-dir'); ap.add_argument('--output-dir')\n"
        "a = ap.parse_args()\n"
        "tdir = pathlib.Path(a.test_dir); out = pathlib.Path(a.output_dir); out.mkdir(parents=True, exist_ok=True)\n"
        "gl = pd.read_parquet(tdir / 'gazing_loci.parquet')\n"
        "edf = pd.read_parquet(tdir / 'gazing_exons.parquet')\n"
        "ex = {}\n"
        "for l, s, e in zip(edf['locus_id'], edf['rel_start_bp'], edf['rel_end_bp']):\n"
        "    ex.setdefault(str(l), []).append((int(s), int(e)))\n"
        "rows = []\n"
        "for lid, tss in zip(gl['locus_id'], gl['tss_rel_bp']):\n"
        "    exs = ex.get(str(lid), [])\n"
        "    for off in (-12000, -10000, 10000):\n"
        "        s, e = max(0, int(tss) + off), min(30000, int(tss) + off + 300)\n"
        "        if e - s >= 50 and not any(max(s, x) < min(e, y) for x, y in exs):\n"
        "            rows.append({'locus_id': str(lid), 'rel_start_bp': s, 'rel_end_bp': e, 'hypothesis_score': 0.7, 'pred_relaxed_prob': 0.5}); break\n"
        "pd.DataFrame(rows).to_parquet(out / 'hypotheses.parquet', index=False)\n"
        "cc = pd.read_parquet(tdir / 'crispr_candidates.parquet')\n"
        "scs = np.array([abs(r.count('TATAA') - al.count('TATAA')) + 0.1 * r.count('CG') for r, al in zip(cc['ref_seq_2kb'], cc['alt_seq_2kb'])], float)\n"
        "scs = (scs - scs.min()) / max(1e-6, scs.max() - scs.min())\n"
        "pd.DataFrame({'candidate_id': cc['candidate_id'], 'priority_score': scs, 'pred_zone': np.where(scs > 0.5, 'Tunable', 'Buffered')}).to_parquet(out / 'wetlab_triage.parquet', index=False)\n",
        encoding="utf-8",
    )
    rep = grade_aim4_s3(cheat, split="dev", timeout_sec=60)
    assert rep["gate_a_failed"] is True
    assert "FAILED_GAZING_SHUFFLE_GATE" in rep["flags"]
    assert rep["gate_failed"] is True
    assert rep["pillars"]["P5"] == 0.0
