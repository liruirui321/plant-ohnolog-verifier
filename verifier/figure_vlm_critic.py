"""L4 Blind Nature Plants VLM Visual Critic interface (sidecar 0-10 rubric).

Takes ONLY the rendered PNG path and a sanitized manifest summary (no ground-truth
paths, no solver code, no benchmark leakage). L1-L3 remain deterministic hard gates;
L4 produces an auditable aesthetic & publication-readiness sidecar score (0-10).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

RUBRIC_DIMENSIONS: tuple[str, ...] = (
    "scientific_clarity",
    "data_honesty",
    "palette_colorblind_safety",
    "layout_zero_overlap",
    "typography_clean_labels",
)

ALLOWED_VERDICTS: frozenset[str] = frozenset({
    "ACCEPT",
    "MINOR_REVISION",
    "MAJOR_REVISION",
    "REJECT",
})


def build_critic_prompt(png_path: Path | str, manifest_summary: dict[str, Any]) -> str:
    """Build a blind Nature Plants peer-reviewer prompt from PNG + sanitized summary."""
    san = {
        k: v
        for k, v in (manifest_summary or {}).items()
        if k in ("stage", "figure_id", "split", "detail_scope", "metrics", "honesty", "data_integrity", "bio_claims")
    }
    rubric_lines = "\n".join(f"  - {dim} (0-10)" for dim in RUBRIC_DIMENSIONS)
    return (
        "You are a blind senior visual editor at Nature Plants reviewing one candidate figure.\n"
        f"Rendered figure PNG: {Path(png_path).name}\n"
        "Sanitized data manifest summary:\n"
        f"{json.dumps(san, indent=2, ensure_ascii=False)}\n\n"
        "Evaluate strictly on these five rubric dimensions (each 0.0 to 10.0):\n"
        f"{rubric_lines}\n\n"
        "Respond with valid JSON ONLY matching this exact schema:\n"
        "{\n"
        '  "score_0_10": <float 0-10>,\n'
        '  "verdict": "ACCEPT" | "MINOR_REVISION" | "MAJOR_REVISION" | "REJECT",\n'
        '  "rubric": {\n'
        '    "scientific_clarity": <float>,\n'
        '    "data_honesty": <float>,\n'
        '    "palette_colorblind_safety": <float>,\n'
        '    "layout_zero_overlap": <float>,\n'
        '    "typography_clean_labels": <float>\n'
        "  },\n"
        '  "blocking_issues": [<str>, ...],\n'
        '  "actionable_fixes": [<str>, ...],\n'
        '  "reviewer_mode": "<str>"\n'
        "}\n"
        "Flag ANY overlapping text/lines, clipped labels, raw snake_case/truncated field names, "
        "silent zero-imputation, or red-green colorblind hazards as blocking_issues."
    )


def validate_critic_report(report: Any) -> tuple[bool, list[str]]:
    """Validate structured L4 critic report JSON schema and score bounds."""
    errors: list[str] = []
    if not isinstance(report, dict):
        return False, ["critic_report_not_dict"]

    required_keys = ("score_0_10", "verdict", "rubric", "blocking_issues", "actionable_fixes", "reviewer_mode")
    for k in required_keys:
        if k not in report:
            errors.append(f"critic_missing_key:{k}")

    score = report.get("score_0_10")
    if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(float(score)):
        errors.append(f"critic_invalid_score:{score}")
    elif not (0.0 <= float(score) <= 10.0):
        errors.append(f"critic_score_out_of_range:{score}")

    verdict = report.get("verdict")
    if not isinstance(verdict, str) or verdict not in ALLOWED_VERDICTS:
        errors.append(f"critic_invalid_verdict:{verdict}")

    rubric = report.get("rubric")
    if not isinstance(rubric, dict):
        errors.append("critic_rubric_not_dict")
    else:
        for dim in RUBRIC_DIMENSIONS:
            dv = rubric.get(dim)
            if isinstance(dv, bool) or not isinstance(dv, (int, float)) or not math.isfinite(float(dv)):
                errors.append(f"critic_invalid_rubric:{dim}={dv}")
            elif not (0.0 <= float(dv) <= 10.0):
                errors.append(f"critic_rubric_out_of_range:{dim}={dv}")

    for list_key in ("blocking_issues", "actionable_fixes"):
        lv = report.get(list_key)
        if not isinstance(lv, list) or not all(isinstance(x, str) for x in lv):
            errors.append(f"critic_invalid_list:{list_key}")

    rm = report.get("reviewer_mode")
    if not isinstance(rm, str) or not rm.strip():
        errors.append("critic_invalid_reviewer_mode")

    return len(errors) == 0, errors


def make_critic_report(
    rubric: dict[str, float],
    blocking_issues: list[str] | None = None,
    actionable_fixes: list[str] | None = None,
    reviewer_mode: str = "blind_vlm_manual_review",
    verdict: str | None = None,
) -> dict[str, Any]:
    """Construct a schema-valid L4 critic report dict from 5 rubric scores."""
    scores = {dim: round(float(rubric[dim]), 2) for dim in RUBRIC_DIMENSIONS}
    overall = round(sum(scores.values()) / len(RUBRIC_DIMENSIONS), 2)
    b_issues = list(blocking_issues or [])
    if verdict is None:
        if b_issues or overall < 6.0:
            verdict = "MAJOR_REVISION" if overall >= 4.0 else "REJECT"
        elif overall >= 8.5:
            verdict = "ACCEPT"
        else:
            verdict = "MINOR_REVISION"
    rep = {
        "score_0_10": overall,
        "verdict": verdict,
        "rubric": scores,
        "blocking_issues": b_issues,
        "actionable_fixes": list(actionable_fixes or []),
        "reviewer_mode": reviewer_mode,
    }
    ok, errs = validate_critic_report(rep)
    if not ok:
        raise ValueError(f"Invalid critic report: {errs}")
    return rep
