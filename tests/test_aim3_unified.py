"""Unit tests for the unified Aim 3 official verifier (Research Plan Goal 3 = Track 3A + Track 3B)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from verifier.grader_aim3_unified import combine_track_reports  # noqa: E402
from verifier.season3_graders import grade_aim3_unified_s3  # noqa: E402


def test_combine_track_reports_exact_weights() -> None:
    rep_3a = {
        "score_100": 62.80,
        "gate_failed": False,
        "flags": [],
        "elapsed_sec": 100.0,
        "pillars": {"P1": 12.78, "P2": 14.64, "P3": 16.29, "P4": 4.09, "P5": 15.00},
    }
    rep_3b = {
        "score_100": 59.13,
        "gate_failed": False,
        "flags": [],
        "elapsed_sec": 286.6,
        "pillars": {"P1": 7.20, "P2": 9.45, "P3": 11.96, "P4": 20.52, "P5": 10.00},
    }
    u = combine_track_reports(rep_3a, rep_3b, split="dev")
    assert u["task_id"] == "aim3"
    assert u["season"] == "S3"
    assert u["gate_failed"] is False
    assert u["flags"] == []
    assert abs(sum(u["pillars"].values()) - u["score_100"]) < 1e-6
    assert abs(u["pillars"]["P1"] - round(20.0 * (12.78 + 16.29) / 45.0, 2)) < 1e-6
    assert abs(u["pillars"]["P2"] - round(20.0 * (14.64 + 4.09) / 40.0, 2)) < 1e-6
    assert abs(u["pillars"]["P3"] - round(20.0 * (7.20 + 9.45 + 11.96) / 55.0, 2)) < 1e-6
    assert abs(u["pillars"]["P4"] - round(25.0 * 20.52 / 35.0, 2)) < 1e-6
    assert abs(u["pillars"]["P5"] - 15.0) < 1e-6
    assert u["score_3a_100"] == 62.80
    assert u["score_3b_100"] == 59.13
    assert u["elapsed_sec"] == 386.6


def test_combine_track_reports_propagates_gates_and_flags() -> None:
    ok_a = {"score_100": 60.0, "gate_failed": False, "flags": [], "pillars": {"P1": 15, "P2": 15, "P3": 15, "P4": 0, "P5": 15}}
    bad_b = {"score_100": 0.0, "gate_failed": True, "flags": ["FAILED_GAZING_SHUFFLE_GATE"], "pillars": {}}
    u = combine_track_reports(ok_a, bad_b, split="dev")
    assert u["gate_failed"] is True
    assert u["gate_failed_3a"] is False
    assert u["gate_failed_3b"] is True
    assert u["flags"] == ["[3B] FAILED_GAZING_SHUFFLE_GATE"]

    bad_a = {"score_100": 0.0, "gate_failed": True, "flags": ["SWAP_FAIL"], "pillars": {}}
    ok_b = {"score_100": 55.0, "gate_failed": False, "flags": [], "pillars": {"P1": 10, "P2": 10, "P3": 10, "P4": 15, "P5": 10}}
    u2 = combine_track_reports(bad_a, ok_b, split="private")
    assert u2["gate_failed"] is True
    assert u2["gate_failed_3a"] is True
    assert u2["flags"] == ["[3A] SWAP_FAIL"]


def test_combine_track_reports_enforces_gate_penalties_on_undiscounted_pillars() -> None:
    """When Track 3B fails its gate, its raw P1..P4/P6 must be multiplied by 0.25; when 3A fails, 3A must be zeroed."""
    ok_a = {
        "score_100": 60.0,
        "gate_failed": False,
        "flags": [],
        "pillars": {"P1": 15.0, "P2": 15.0, "P3": 15.0, "P4": 0.0, "P5": 15.0, "P6_s4_vep": 15.0},
    }
    bad_b_raw = {
        "score_100": 15.0,
        "gate_failed": True,
        "flags": ["FAILED_GAZING_SHUFFLE_GATE"],
        "pillars": {"P1": 11.0, "P2": 11.0, "P3": 11.0, "P4": 28.0, "P5": 0.0, "P6_s4_linkage": 12.0},
    }
    u_3b_fail = combine_track_reports(ok_a, bad_b_raw, split="dev", scoring_version="s4")
    assert u_3b_fail["gate_failed_3b"] is True
    assert abs(u_3b_fail["pillars"]["P3"] - round(0.25 * 20.0 * 33.0 / 55.0, 2)) < 1e-6
    assert abs(u_3b_fail["pillars"]["P4"] - round(0.25 * 25.0 * 28.0 / 35.0, 2)) < 1e-6
    assert abs(u_3b_fail["pillars"]["P6_s4"] - round(7.5 + 0.25 * 7.5 * (12.0 / 15.0), 2)) < 1e-6

    bad_a_raw = {
        "score_100": 0.0,
        "gate_failed": True,
        "flags": ["SWAP_FAIL"],
        "pillars": {"P1": 15.0, "P2": 15.0, "P3": 15.0, "P4": 15.0, "P5": 0.0, "P6_s4_vep": 15.0},
    }
    ok_b = {
        "score_100": 60.0,
        "gate_failed": False,
        "flags": [],
        "pillars": {"P1": 11.0, "P2": 11.0, "P3": 11.0, "P4": 28.0, "P5": 10.0, "P6_s4_linkage": 12.0},
    }
    u_3a_fail = combine_track_reports(bad_a_raw, ok_b, split="dev", scoring_version="s4")
    assert u_3a_fail["gate_failed_3a"] is True
    assert u_3a_fail["pillars"]["P1"] == 0.0
    assert u_3a_fail["pillars"]["P2"] == 0.0
    assert abs(u_3a_fail["pillars"]["P5"] - 7.5) < 1e-6
    assert abs(u_3a_fail["pillars"]["P6_s4"] - round(7.5 * (12.0 / 15.0), 2)) < 1e-6


def test_season3_cli_supports_unified_and_legacy_aliases() -> None:
    assert callable(grade_aim3_unified_s3)
    proc = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "verifier" / "season3_graders.py"), "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    for token in ("aim1", "aim2", "aim3", "aim3a", "aim3b", "aim4"):
        assert token in proc.stdout
