"""Cross-species isolated staging sandbox runner & Harbor output writer.

Implements Platform Science-Gate 9/9 P0-2, P0-4, and P0-6:
- Stages ONLY the single allowed --train-dir, single --test-dir, and solve.py into
  an isolated temporary directory (hard-copying, never symlinking parent folders).
- When running as root (e.g., Harbor Docker container), chmod 0700 locks sensitive
  directories (restored in finally) and executes solver under user='nobody'.
- Provides write_harbor_outputs() writing pure [0, 1] scalar reward.txt alongside
  detailed_report.json and diagnostics.json (grader_fault / scientific_score_valid).
"""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any


def _copy_tree_safe(src: Path, dst: Path) -> None:
    """Copy directory contents without symlinking outside the staging root."""
    if not src.exists():
        raise FileNotFoundError(f"Staging source does not exist: {src}")
    if src.is_file():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        return
    dst.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        target = dst / item.name
        if item.is_dir():
            _copy_tree_safe(item, target)
        elif item.is_file():
            try:
                os.link(item, target)
            except OSError:
                shutil.copy2(item, target)


def _chmod_world_readable(root: Path) -> None:
    for dirpath, dirnames, filenames in os.walk(root):
        dp = Path(dirpath)
        try:
            dp.chmod(dp.stat().st_mode | stat.S_IRUSR | stat.S_IXUSR | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH)
        except OSError:
            pass
        for fn in filenames:
            fp = dp / fn
            try:
                fp.chmod(fp.stat().st_mode | stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
            except OSError:
                pass


def run_solver_sandboxed(
    script_path: Path | str,
    train_dir: Path | str,
    test_dir: Path | str,
    out_dir: Path | str,
    timeout_sec: int = 420,
    extra_args: list[str] | None = None,
    extra_env: dict[str, str] | None = None,
    lock_dirs: list[Path | str] | None = None,
    preserve_train_name: bool = False,
) -> tuple[bool, str]:
    """Execute solver inside an isolated single-track staging directory."""
    script_p = Path(script_path).resolve()
    train_p = Path(train_dir).resolve()
    test_p = Path(test_dir).resolve()
    out_p = Path(out_dir).resolve()
    out_p.mkdir(parents=True, exist_ok=True)

    is_root = hasattr(os, "geteuid") and os.geteuid() == 0
    saved_modes: list[tuple[Path, int]] = []
    if is_root and lock_dirs:
        for ld in lock_dirs:
            lp = Path(ld)
            if lp.exists():
                try:
                    saved_modes.append((lp, lp.stat().st_mode & 0o777))
                    lp.chmod(0o700)
                except OSError:
                    pass

    try:
        with tempfile.TemporaryDirectory(prefix="plant_stage_") as stage_str:
            stage_root = Path(stage_str)
            stage_train = stage_root / (train_p.name if preserve_train_name else "train")
            stage_test = stage_root / "test"
            stage_out = stage_root / "out"
            stage_script = stage_root / "solve.py"

            _copy_tree_safe(train_p, stage_train)
            _copy_tree_safe(test_p, stage_test)
            stage_out.mkdir(parents=True, exist_ok=True)
            shutil.copy2(script_p, stage_script)

            if is_root:
                _chmod_world_readable(stage_root)
                stage_root.chmod(0o755)
                stage_out.chmod(0o777)

            env = {
                "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                "HOME": str(stage_root),
                "PYTHONDONTWRITEBYTECODE": "1",
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
            }
            if extra_env:
                env.update(extra_env)

            # Note: allow existing local offline caches / PlantCAD2 cache lookup if solver uses PYTHONPATH
            cmd = [
                sys.executable,
                str(stage_script),
                "--train-dir",
                str(stage_train),
                "--test-dir",
                str(stage_test),
                "--output-dir",
                str(stage_out),
            ]
            if extra_args:
                cmd.extend(extra_args)

            kwargs: dict[str, Any] = {
                "capture_output": True,
                "text": True,
                "timeout": timeout_sec,
                "cwd": str(stage_root),
                "env": env,
                "check": False,
            }
            if is_root:
                kwargs["user"] = "nobody"

            try:
                proc = subprocess.run(cmd, **kwargs)
            except subprocess.TimeoutExpired:
                return False, f"timeout>{timeout_sec}s"
            except Exception as exc:
                return False, f"{type(exc).__name__}: {exc}"

            if proc.returncode != 0:
                tail = (proc.stderr or proc.stdout or f"rc={proc.returncode}")[-1000:]
                return False, f"rc={proc.returncode}: {tail}"

            # Copy output files back to caller's out_dir
            for item in stage_out.iterdir():
                dst = out_p / item.name
                if item.is_dir():
                    if dst.exists():
                        shutil.rmtree(dst)
                    shutil.copytree(item, dst)
                else:
                    shutil.copy2(item, dst)
            return True, ""
    finally:
        for lp, mode in reversed(saved_modes):
            try:
                lp.chmod(mode)
            except OSError:
                pass


def write_harbor_outputs(
    log_dir: Path | str,
    score_100: float,
    detailed_report: dict[str, Any],
    grader_fault: bool = False,
    scientific_score_valid: bool = True,
) -> dict[str, str]:
    """Write Harbor-compatible pure scalar reward.txt + detailed JSON reports."""
    ld = Path(log_dir)
    ld.mkdir(parents=True, exist_ok=True)
    reward = max(0.0, min(1.0, float(score_100) / 100.0))

    reward_path = ld / "reward.txt"
    reward_path.write_text(f"{reward:.6f}\n", encoding="utf-8")

    detail_path = ld / "detailed_report.json"
    detail_path.write_text(json.dumps(detailed_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    diag_path = ld / "diagnostics.json"
    diag_payload = {
        "grader_fault": bool(grader_fault),
        "scientific_score_valid": bool(scientific_score_valid),
        "score_100": round(float(score_100), 2),
        "reward": round(reward, 6),
        "gate_failed": bool(detailed_report.get("gate_failed", False)),
        "flags": list(detailed_report.get("flags") or []),
    }
    diag_path.write_text(json.dumps(diag_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {
        "reward_txt": str(reward_path),
        "detailed_report_json": str(detail_path),
        "diagnostics_json": str(diag_path),
    }
