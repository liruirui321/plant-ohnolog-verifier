#!/usr/bin/env python3
"""Unified Aim 3 Official Verifier (Season 3 / Research Plan Goal 3 = Track 3A + Track 3B).

Aligns 1-to-1 with Goal 3 of the PhD Research Plan ("功能表型验证与全基因组三分区作物编辑图谱"):
  - Track 3A (`verifier/grader_aim3_s3.py`): Tier 1 genome-wide functional variant validation
      (Maize 5-kb De-LD caQTL + zero-LD Plant MPRA STARR-seq + cross-species causal eQTL).
  - Track 3B (`verifier/grader_aim4_s3.py`): Tier 2 real-world loci & CRISPR editing map
      (350-locus / 7-species genome gazing + 29-locus / 284-allele real wet-lab CRISPR 3-zone triage).

Exact 5-Pillar Formula (sum = 100.00):
  - P1 (20 pts): 20.0 * (3A.P1 + 3A.P3) / 45.0   [Maize De-LD caQTL + Macro-TE-6]
  - P2 (20 pts): 20.0 * (3A.P2 + 3A.P4) / 40.0   [Zero-LD Plant MPRA + Cross-Species Causal eQTL]
  - P3 (20 pts): 20.0 * (3B.P1 + 3B.P2 + 3B.P3) / 55.0 [Gazing Dark/TE + Dosage Lock + Cross-Omics]
  - P4 (25 pts): 25.0 * (3B.P4) / 35.0           [Real Wet-Lab CRISPR 3-Zone & Priority]
  - P5 (15 pts): 7.5 * (3A.P5 / 15.0) + 7.5 * (3B.P5 / 10.0) [Dual Anti-Cheat Gates]

If either Track 3A or Track 3B fails its hard gate (`gate_failed=True`), the unified report marks
`gate_failed=True`. All existing tests calling `grader_aim3_s3` / `grader_aim4_s3` directly remain intact.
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

from verifier.grader_aim3_s3 import grade_aim3_s3 as _raw_track_3a  # noqa: E402
from verifier.grader_aim4_s3 import grade_aim4_s3 as _raw_track_3b  # noqa: E402


def _extract_p(raw: dict[str, Any] | None, key: str) -> float:
    if not isinstance(raw, dict):
        return 0.0
    for k, v in raw.items():
        ks = str(k)
        if ks == key or ks.startswith(key + "_"):
            return float(v) if v is not None else 0.0
    return 0.0


def combine_track_reports(
    rep_3a: dict[str, Any],
    rep_3b: dict[str, Any],
    split: str = "dev",
    scoring_version: str = "s3",
) -> dict[str, Any]:
    """Pure function combining Track 3A + Track 3B reports into the exact 100-pt Unified Aim 3 report."""
    p3a = rep_3a.get("pillars") or {}
    p3b = rep_3b.get("pillars") or {}

    gate_3a = bool(rep_3a.get("gate_failed", False))
    gate_3b = bool(rep_3b.get("gate_failed", False))
    gate_failed = gate_3a or gate_3b
    mult_3a = 0.0 if gate_3a else 1.0
    mult_3b = 0.25 if gate_3b else 1.0

    p1 = round(mult_3a * 20.0 * (_extract_p(p3a, "P1") + _extract_p(p3a, "P3")) / 45.0, 2)
    p2 = round(mult_3a * 20.0 * (_extract_p(p3a, "P2") + _extract_p(p3a, "P4")) / 40.0, 2)
    p3 = round(mult_3b * 20.0 * (_extract_p(p3b, "P1") + _extract_p(p3b, "P2") + _extract_p(p3b, "P3")) / 55.0, 2)
    p4 = round(mult_3b * 25.0 * _extract_p(p3b, "P4") / 35.0, 2)
    p5 = round(mult_3a * 7.5 * (_extract_p(p3a, "P5") / 15.0) + mult_3b * 7.5 * (_extract_p(p3b, "P5") / 10.0), 2)

    pillars_out: dict[str, float] = {
        "P1": p1,
        "P2": p2,
        "P3": p3,
        "P4": p4,
        "P5": p5,
    }
    if scoring_version == "s4":
        p6 = round(mult_3a * 7.5 * (_extract_p(p3a, "P6") / 15.0) + mult_3b * 7.5 * (_extract_p(p3b, "P6") / 15.0), 2)
        pillars_out["P6_s4"] = p6
        score_100 = round(100.0 * (p1 + p2 + p3 + p4 + p5 + p6) / 115.0, 2)
    else:
        score_100 = round(p1 + p2 + p3 + p4 + p5, 2)

    flags: list[str] = []
    for f in rep_3a.get("flags") or []:
        flags.append(f"[3A] {f}")
    for f in rep_3b.get("flags") or []:
        flags.append(f"[3B] {f}")

    elapsed = round(
        float(rep_3a.get("elapsed_sec", 0.0) or 0.0) + float(rep_3b.get("elapsed_sec", 0.0) or 0.0),
        2,
    )

    return {
        "benchmark_id": "plant-functional-vep-and-crispr-s3-unified",
        "season": "S3",
        "scoring_version": scoring_version,
        "split": split,
        "task_id": "aim3",
        "score_100": score_100,
        "score_3a_100": round(float(rep_3a.get("score_100", 0.0) or 0.0), 2),
        "score_3b_100": round(float(rep_3b.get("score_100", 0.0) or 0.0), 2),
        "gate_failed": gate_failed,
        "gate_failed_3a": gate_3a,
        "gate_failed_3b": gate_3b,
        "flags": flags,
        "pillars": pillars_out,
        "elapsed_sec": elapsed,
        "track_3a": rep_3a,
        "track_3b": rep_3b,
    }


def grade_aim3_unified_s3(
    script_path: Path | str,
    split: str = "dev",
    timeout_sec: int = 420,
    run_anti_shortcut_probes: bool = True,
    script_3b: Path | str | None = None,
    scoring_version: str = "s3",
) -> dict[str, Any]:
    """Run both Track 3A (VEP) and Track 3B (Gazing + CRISPR) and return the unified Aim 3 report."""
    sp_a = Path(script_path)
    sp_b = Path(script_3b) if script_3b is not None else sp_a

    rep_3a = _raw_track_3a(
        sp_a,
        split=split,
        timeout_sec=timeout_sec,
        run_anti_shortcut_probes=run_anti_shortcut_probes,
        scoring_version=scoring_version,
    )
    rep_3b = _raw_track_3b(
        sp_b,
        split=split,
        timeout_sec=timeout_sec,
        run_probes=run_anti_shortcut_probes,
        scoring_version=scoring_version,
    )

    if split == "both" and isinstance(rep_3a.get("dev"), dict) and isinstance(rep_3b.get("dev"), dict):
        dev_u = combine_track_reports(rep_3a["dev"], rep_3b["dev"], split="dev", scoring_version=scoring_version)
        priv_u = combine_track_reports(rep_3a["private"], rep_3b["private"], split="private", scoring_version=scoring_version)
        return {
            "benchmark_id": "plant-functional-vep-and-crispr-s3-unified",
            "season": "S3",
            "scoring_version": scoring_version,
            "split": "both",
            "task_id": "aim3",
            "dev": dev_u,
            "private": priv_u,
            "score_100": dev_u["score_100"],
            "score_3a_100": dev_u["score_3a_100"],
            "score_3b_100": dev_u["score_3b_100"],
            "gate_failed": dev_u["gate_failed"],
            "flags": dev_u["flags"],
            "pillars": dev_u["pillars"],
            "generalization_gap": round(dev_u["score_100"] - priv_u["score_100"], 2),
        }

    return combine_track_reports(rep_3a, rep_3b, split=split, scoring_version=scoring_version)


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified Aim 3 Official Verifier (Track 3A VEP + Track 3B Gazing & CRISPR)")
    parser.add_argument("--script", type=Path, required=True, help="Unified solve.py (or Track 3A script when --script-3b is set)")
    parser.add_argument("--script-3b", type=Path, default=None, help="Optional separate Track 3B solve.py")
    parser.add_argument("--split", choices=["dev", "private", "both"], default="dev")
    parser.add_argument("--timeout", type=int, default=420, help="Per-call timeout (seconds)")
    parser.add_argument("--no-probes", action="store_true", help="Skip anti-shortcut probes (debug only)")
    parser.add_argument("--scoring-version", choices=["s3", "s4"], default="s3")
    parser.add_argument("--out", type=Path, default=None, help="Optional path to write JSON report")
    args = parser.parse_args()

    rep = grade_aim3_unified_s3(
        args.script,
        split=args.split,
        timeout_sec=args.timeout,
        run_anti_shortcut_probes=not args.no_probes,
        script_3b=args.script_3b,
        scoring_version=args.scoring_version,
    )
    text = json.dumps(rep, indent=2, ensure_ascii=False)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    else:
        print(text)


if __name__ == "__main__":
    main()
