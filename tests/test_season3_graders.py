"""Integration & smoke tests for unified verifier/season3_graders.py CLI & API."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from verifier.season3_graders import (  # noqa: E402
    _normalize_pillars,
    _normalize_split_result,
    grade_aim1_s3,
    grade_aim2_s3,
    grade_aim3_s3,
    grade_aim4_s3,
)


def test_normalize_pillars_handles_long_and_short_keys() -> None:
    p_long = _normalize_pillars(
        {
            "P1_synteny_25": 17.423,
            "P2_dating_25": 22.61,
            "P3_topology_25": 23.97,
            "P4_ssd_dosage_15": 11.91,
            "P5_anti_shortcut_10": 10.0,
        }
    )
    assert p_long == {"P1": 17.42, "P2": 22.61, "P3": 23.97, "P4": 11.91, "P5": 10.0}
    p_short = _normalize_pillars({"P1": 10, "P2": None, "P3": 5.555, "P4": 2, "P5": 15})
    assert p_short == {"P1": 10.0, "P2": 0.0, "P3": 5.55, "P4": 2.0, "P5": 15.0}

    both = _normalize_split_result(
        "aim1",
        {
            "dev": {"score_100": 80.5, "gate_failed": False, "flags": [], "pillars": {"P1_synteny_25": 18.0}},
            "private": {"score_100": 50.0, "gate_failed": False, "flags": [], "pillars": {"P1_synteny_25": 12.0}},
        },
        "both",
    )
    assert both["season"] == "S3"
    assert both["score_100"] == 80.5
    assert both["generalization_gap"] == 30.5
    assert both["pillars"]["P1"] == 18.0


def test_season3_cli_help_and_exports() -> None:
    assert callable(grade_aim1_s3)
    assert callable(grade_aim2_s3)
    assert callable(grade_aim3_s3)
    assert callable(grade_aim4_s3)
    proc = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "verifier" / "season3_graders.py"), "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--task" in proc.stdout
    assert "--split" in proc.stdout


def test_season3_cli_rejects_broken_solver_all_4_tasks(tmp_path: Path) -> None:
    bad = tmp_path / "broken_solver.py"
    bad.write_text("import sys\nsys.exit(1)\n", encoding="utf-8")

    for task in ("aim1", "aim2", "aim3", "aim4"):
        proc = subprocess.run(
            [
                sys.executable,
                str(PROJECT_ROOT / "verifier" / "season3_graders.py"),
                "--task",
                task,
                "--script",
                str(bad),
                "--split",
                "dev",
                "--timeout",
                "30",
            ],
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        assert proc.returncode == 0, f"{task} crashed: {proc.stderr}"
        rep = json.loads(proc.stdout)
        assert rep["season"] == "S3"
        assert rep["split"] == "dev"
        assert rep["task_id"] == task
        assert float(rep["score_100"]) == 0.0
        assert set(rep["pillars"].keys()) == {"P1", "P2", "P3", "P4", "P5"}
