#!/usr/bin/env python3
"""Season 3 Official Unified Verifiers (终极闭卷严苛榜) for Local Competition Arena.

Every Season 3 grader enforces:
- Structural loophole elimination (zero open-book leakage, true 5-kb physical LD blocks,
  zero silent CRISPR locus drops, CVaR-25% worst-clade penalty, universal & dual P5 gates)
- Strict Dev-Blind (anonymized) vs Sealed-Private separation
- 100% real public genomics & peer-reviewed wet-lab data (zero fabrication)

Exports:
- grade_aim1_s3(script_path, split="dev"|"private"|"both", ...)
- grade_aim2_s3(script_path, split="dev"|"private"|"both", ...)
- grade_aim3_s3(script_path, split="dev"|"private"|"both", ...)
- grade_aim4_s3(script_path, split="dev"|"private"|"both", ...)

CLI:
  python3 verifier/season3_graders.py --task aim1|aim2|aim3|aim4 --script solve.py [--split dev|private|both]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from verifier.grader_aim2_s3 import grade_aim2_s3 as _raw_aim2_s3  # noqa: E402
from verifier.grader_aim3_s3 import grade_aim3_s3 as _raw_aim3_s3  # noqa: E402
from verifier.grader_aim3_unified import grade_aim3_unified_s3 as _raw_aim3_unified_s3  # noqa: E402
from verifier.grader_aim4_s3 import grade_aim4_s3 as _raw_aim4_s3  # noqa: E402
from verifier.grader_wgd_dating_v4 import grade_aim1_s3 as _raw_aim1_s3  # noqa: E402
from verifier.sandbox_runner import write_harbor_outputs  # noqa: E402


def _normalize_pillars(raw_pillars: dict[str, Any] | None) -> dict[str, float]:
    out = {"P1": 0.0, "P2": 0.0, "P3": 0.0, "P4": 0.0, "P5": 0.0}
    if not isinstance(raw_pillars, dict):
        return out
    for k, v in raw_pillars.items():
        ks = str(k)
        for p in ("P1", "P2", "P3", "P4", "P5", "P6"):
            if ks == p or ks.startswith(p + "_"):
                out[p] = round(float(v), 2) if v is not None else 0.0
                break
    return out


def _normalize_single_report(task_id: str, rep: dict[str, Any], split: str, scoring_version: str = "s3") -> dict[str, Any]:
    sv = str(rep.get("scoring_version") or scoring_version or "s3").lower()
    out = dict(rep)
    out["season"] = "S4" if sv == "s4" else "S3"
    out["scoring_version"] = sv
    out["split"] = split
    out["task_id"] = task_id
    out["score_100"] = round(float(rep.get("score_100", 0.0) or 0.0), 2)
    out["gate_failed"] = bool(rep.get("gate_failed", False))
    out["flags"] = list(rep.get("flags") or [])
    out["pillars"] = _normalize_pillars(rep.get("pillars") or rep.get("pillar_averages"))
    return out


def _normalize_split_result(task_id: str, rep: dict[str, Any], split: str, scoring_version: str = "s3") -> dict[str, Any]:
    sv = str(rep.get("scoring_version") or scoring_version or "s3").lower()
    if split == "both" and isinstance(rep.get("dev"), dict) and isinstance(rep.get("private"), dict):
        dev_n = _normalize_single_report(task_id, rep["dev"], "dev", scoring_version=sv)
        priv_n = _normalize_single_report(task_id, rep["private"], "private", scoring_version=sv)
        out = dict(rep)
        out["season"] = "S4" if sv == "s4" else "S3"
        out["scoring_version"] = sv
        out["split"] = "both"
        out["task_id"] = task_id
        out["dev"] = dev_n
        out["private"] = priv_n
        out["score_100"] = dev_n["score_100"]
        out["gate_failed"] = dev_n["gate_failed"]
        out["flags"] = dev_n["flags"]
        out["pillars"] = dev_n["pillars"]
        out["generalization_gap"] = round(dev_n["score_100"] - priv_n["score_100"], 2)
        return out
    return _normalize_single_report(task_id, rep, split, scoring_version=sv)


def grade_aim1_s3(
    script_path: Path | str,
    split: str = "dev",
    timeout_per_species: int = 300,
    run_anti_shortcut_probe: bool = True,
    max_workers: int = 1,
    scoring_version: str = "s3",
) -> dict[str, Any]:
    rep = _raw_aim1_s3(
        Path(script_path),
        split=split,
        timeout_per_species=timeout_per_species,
        run_anti_shortcut_probe=run_anti_shortcut_probe,
        max_workers=max_workers,
        scoring_version=scoring_version,
    )
    return _normalize_split_result("aim1", rep, split, scoring_version=scoring_version)


def grade_aim2_s3(
    script_path: Path | str,
    split: str = "dev",
    timeout_sec: int = 420,
    shuffle_loci: int = 100,
    scoring_version: str = "s3",
) -> dict[str, Any]:
    rep = _raw_aim2_s3(
        Path(script_path),
        split=split,
        timeout_sec=timeout_sec,
        shuffle_loci=shuffle_loci,
        scoring_version=scoring_version,
    )
    return _normalize_split_result("aim2", rep, split, scoring_version=scoring_version)


def grade_aim3_s3(
    script_path: Path | str,
    split: str = "dev",
    timeout_sec: int = 420,
    run_anti_shortcut_probes: bool = True,
    scoring_version: str = "s3",
) -> dict[str, Any]:
    rep = _raw_aim3_s3(
        Path(script_path),
        split=split,
        timeout_sec=timeout_sec,
        run_anti_shortcut_probes=run_anti_shortcut_probes,
        scoring_version=scoring_version,
    )
    return _normalize_split_result("aim3", rep, split, scoring_version=scoring_version)


def grade_aim4_s3(
    script_path: Path | str,
    split: str = "dev",
    timeout_sec: int = 420,
    run_probes: bool = True,
    scoring_version: str = "s3",
) -> dict[str, Any]:
    rep = _raw_aim4_s3(
        Path(script_path),
        split=split,
        timeout_sec=timeout_sec,
        run_probes=run_probes,
        scoring_version=scoring_version,
    )
    return _normalize_split_result("aim4", rep, split, scoring_version=scoring_version)


def grade_aim3_unified_s3(
    script_path: Path | str,
    split: str = "dev",
    timeout_sec: int = 420,
    run_anti_shortcut_probes: bool = True,
    script_3b: Path | str | None = None,
    scoring_version: str = "s3",
) -> dict[str, Any]:
    rep = _raw_aim3_unified_s3(
        Path(script_path),
        split=split,
        timeout_sec=timeout_sec,
        run_anti_shortcut_probes=run_anti_shortcut_probes,
        script_3b=script_3b,
        scoring_version=scoring_version,
    )
    return _normalize_split_result("aim3", rep, split, scoring_version=scoring_version)


def main() -> None:
    parser = argparse.ArgumentParser(description="Season 3/4 Official Unified Verifier CLI (3 Research-Plan Aims)")
    parser.add_argument(
        "--task",
        required=True,
        choices=["aim1", "aim2", "aim3", "aim3a", "aim3b", "aim3_vep", "aim4"],
        help="aim1 | aim2 | aim3 (unified 3A+3B) | aim3a/aim3_vep | aim3b/aim4 (standalone track aliases)",
    )
    parser.add_argument("--script", type=Path, required=True)
    parser.add_argument("--script-3b", type=Path, default=None, help="Optional separate Track 3B script for --task aim3")
    parser.add_argument("--split", choices=["dev", "private", "both"], default="dev")
    parser.add_argument("--timeout", type=int, default=0, help="Optional per-task/species timeout override (seconds)")
    parser.add_argument("--scoring-version", choices=["s3", "s4"], default="s3", help="Scoring rubric version (default: s3)")
    parser.add_argument("--harbor-out-dir", type=Path, default=None, help="Optional Harbor output dir for pure reward.txt + detailed_report.json + diagnostics.json")
    args = parser.parse_args()

    if args.task == "aim1":
        rep = grade_aim1_s3(args.script, split=args.split, timeout_per_species=args.timeout or 300, scoring_version=args.scoring_version)
    elif args.task == "aim2":
        rep = grade_aim2_s3(args.script, split=args.split, timeout_sec=args.timeout or 420, scoring_version=args.scoring_version)
    elif args.task == "aim3":
        rep = grade_aim3_unified_s3(args.script, split=args.split, timeout_sec=args.timeout or 420, script_3b=args.script_3b, scoring_version=args.scoring_version)
    elif args.task in ("aim3a", "aim3_vep"):
        rep = grade_aim3_s3(args.script, split=args.split, timeout_sec=args.timeout or 420, scoring_version=args.scoring_version)
    else:
        rep = grade_aim4_s3(args.script, split=args.split, timeout_sec=args.timeout or 420, scoring_version=args.scoring_version)

    if args.harbor_out_dir is not None:
        write_harbor_outputs(args.harbor_out_dir, rep["score_100"], rep, grader_fault=False, scientific_score_valid=True)

    print(json.dumps(rep, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
