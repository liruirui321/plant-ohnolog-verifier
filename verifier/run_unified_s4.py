#!/usr/bin/env python3
"""Unified S4 4-Stage Orchestrator (wrapper over existing S3-v9 official graders).

Runs Track 1–4 independently with per-track sandboxes & timeouts (never mutating S3 graders),
optionally executes each stage's `plot_results.py` publication-figure audit via
`verifier/figure_contract_validator.py`, and emits a single `s4_unified_report.json`.

Usage:
  python3 verifier/run_unified_s4.py \
    --aim1-script <s1.py> --aim2-script <s2.py> --aim3-script <s3.py> --aim4-script <s4.py> \
    [--plot-script <plot_results.py>] [--split dev|private|both] [--out-dir <dir>]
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

from verifier.figure_contract_validator import (  # noqa: E402
    DEFAULT_CONTRACT_PATH,
    load_contract,
    sanitize_verifier_summary,
    validate_stage_figure,
)
from verifier.season3_graders import (  # noqa: E402
    grade_aim1_s3,
    grade_aim2_s3,
    grade_aim3_s3,
    grade_aim4_s3,
)

GRADER_MAP = {
    "aim1": grade_aim1_s3,
    "aim2": grade_aim2_s3,
    "aim3": grade_aim3_s3,
    "aim4": grade_aim4_s3,
}


def aggregate_unified_s4(
    track_reports: dict[str, dict[str, Any]],
    figure_reports: dict[str, dict[str, Any]] | None = None,
    contract: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute weighted scientific main score, figure-gate penalties, and PubReady badge."""
    cfg = contract if contract is not None else load_contract()
    policy = cfg["global_figure_policy"]
    tracks_cfg = cfg["tracks"]
    fig_reps = figure_reports or {}

    weighted_sci = 0.0
    total_weight = 0.0
    total_penalty = 0.0
    per_track: dict[str, Any] = {}
    all_figs_passed = bool(fig_reps) and len(fig_reps) == len(tracks_cfg)

    for tid, tcfg in tracks_cfg.items():
        if tid not in track_reports:
            all_figs_passed = False
            continue
        rep = track_reports[tid]
        w = float(tcfg["main_weight"])
        sci_score = float(rep.get("score_100", 0.0) or 0.0)
        weighted_sci += w * sci_score
        total_weight += w

        frep = fig_reps.get(tid)
        pen = 0.0
        if frep is not None:
            pen = float(frep.get("penalty_pts", 0.0) or 0.0)
            if not frep.get("passed", False):
                all_figs_passed = False
        else:
            all_figs_passed = False
        total_penalty += w * pen

        per_track[tid] = {
            "display_name": tcfg["display_name"],
            "weight": w,
            "scientific_score_100": round(sci_score, 2),
            "gate_failed": bool(rep.get("gate_failed", False)),
            "pillars": rep.get("pillars", {}),
            "flags": rep.get("flags", []),
            "figure_audit": frep,
        }

    sci_main = (weighted_sci / total_weight) if total_weight > 0 else 0.0
    effective_score = max(0.0, sci_main - total_penalty)
    return {
        "contract_version": cfg["contract_version"],
        "challenge_id": cfg["challenge_id"],
        "scoring_mode": policy["scoring_mode"],
        "scientific_main_score_100": round(sci_main, 2),
        "figure_gate_penalty_pts": round(total_penalty, 2),
        "effective_score_100": round(effective_score, 2),
        "pub_ready_all_stages": all_figs_passed,
        "aesthetic_sidecar_max_pts": float(policy["aesthetic_sidecar_max_pts"]),
        "tracks": per_track,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified S4 4-Stage Challenge Runner")
    parser.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT_PATH)
    parser.add_argument("--split", choices=["dev", "private", "both"], default="dev")
    parser.add_argument("--aim1-script", type=Path, default=None)
    parser.add_argument("--aim2-script", type=Path, default=None)
    parser.add_argument("--aim3-script", type=Path, default=None)
    parser.add_argument("--aim4-script", type=Path, default=None)
    parser.add_argument("--predictions-root", type=Path, default=None, help="Optional dir with aim1..aim4 subdirs for figure audits")
    parser.add_argument("--plot-script", type=Path, default=None, help="Optional shared plot_results.py")
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    cfg = load_contract(args.contract)
    scripts = {
        "aim1": args.aim1_script,
        "aim2": args.aim2_script,
        "aim3": args.aim3_script,
        "aim4": args.aim4_script,
    }

    track_reports: dict[str, dict[str, Any]] = {}
    figure_reports: dict[str, dict[str, Any]] = {}

    for tid, sp in scripts.items():
        if sp is None:
            continue
        tcfg = cfg["tracks"][tid]
        if tid == "aim1":
            rep = GRADER_MAP[tid](sp, split=args.split, timeout_per_species=int(tcfg["timeout_per_species_sec"]))
        else:
            rep = GRADER_MAP[tid](sp, split=args.split, timeout_sec=int(tcfg["timeout_sec"]))
        track_reports[tid] = rep

        if args.plot_script is not None and args.predictions_root is not None:
            fig_split = "dev" if args.split == "both" else args.split
            sanitized = sanitize_verifier_summary(rep, stage=tid, split=fig_split)
            pred_sub = args.predictions_root / tid
            keep_dir = (args.out_dir / tid) if args.out_dir is not None else None
            figure_reports[tid] = validate_stage_figure(
                stage=tid,
                plot_script=args.plot_script,
                predictions_dir=pred_sub,
                verified_summary=sanitized,
                contract=cfg,
                keep_out_dir=keep_dir,
                split=fig_split,
            )

    summary = aggregate_unified_s4(track_reports, figure_reports, contract=cfg)
    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / "s4_unified_report.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
