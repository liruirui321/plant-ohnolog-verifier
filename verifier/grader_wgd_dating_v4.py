#!/usr/bin/env python3
"""Season 3 Official Verifier for Aim 1 (`plant-wgd-event-dating-v4`).

Enforces:
  1. 28 real Ensembl Plants Release 63 species across 12 botanical clades
     (3 train_public + 12 Dev-Blind + 13 Sealed-Private) + 3 fragmented
     draft-assembly stress tests (N50 ≈ 500 kb) inside Sealed-Private.
  2. Strict Dev-Blind anonymization (`sp_01 .. sp_12`): ZERO real species names,
     ZERO common aliases, ZERO identity-revealing clade names, and ZERO raw
     literature event names leaked in JSON/flags.
  3. Worst-Clade CVaR-25% scoring with hard topology penalties:
        score_100 = max(
            0.0,
            0.70 * macro_clade_mean
            + 0.30 * worst_25pct_mean
            - 8.0 * n_severe_flagged_species,
        )
     where severe flags are `TOPOLOGY_INVERSION*` or `FALSE_LINEAGE_SPECIFIC_WGD`.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_generator.build_wgd_event_dating_v4 import (  # noqa: E402
    DEV_ANON_MAP,
    DEV_ANON_ORDER,
    DEV_BLIND_SPECIES,
    FRAG_STRESS_SPECS,
    PRIVATE_BLIND_SPECIES,
    SPECIES_CLADE_GROUP,
    SPECIES_COMMON_ALIASES,
)
from verifier.ast_audit import audit_script_ast  # noqa: E402
from verifier.grader_wgd_dating_v2 import grade_single_species_wgd_v2  # noqa: E402

DEFAULT_TASK_DIR = PROJECT_ROOT / "tasks" / "plant-wgd-event-dating-v4"
SEVERE_PENALTY_PER_SPECIES = 8.0

# Known literature event name tokens to redact & block from dev JSON
LITERATURE_EVENT_TOKENS = (
    "Brassiceae_WGT",
    "Brassicaceae_alpha",
    "Core_eudicot_gamma",
    "Poaceae_rho",
    "Zea_WGD",
    "Glycine_WGD",
    "Papilionoideae_WGD",
    "Solanaceae_WGT",
    "Salicoid_WGD",
    "Maleae_WGD",
    "Musaceae_alpha_beta",
    "Musaceae_gamma",
    "Physcomitrium_WGD1",
    "Physcomitrium_WGD2",
    "Angiosperm_epsilon",
    "Nymphaeales_WGD",
    "Poales_sigma",
    "Monocot_tau",
    "Gossypium_decaploid",
    "Myrtales_WGD",
    "brassiceae",
    "brassicaceae",
    "poaceae",
    "papilionoideae",
    "solanaceae",
    "salicoid",
    "maleae",
    "musaceae",
    "nymphaeales",
    "poales",
    "myrtales",
    "fabaceae",
    "rosaceae",
    "cucurbit",
    "caryophyllales",
    "asterid",
    "malvaceae",
)

# Build anonymized clade labels for Dev-Blind (non-revealing deterministic mapping)
_DEV_CLADE_LIST = sorted({SPECIES_CLADE_GROUP[sp] for sp in DEV_BLIND_SPECIES})
_DEV_CLADE_ANON_MAP = {c: f"clade_{i + 1:02d}" for i, c in enumerate(_DEV_CLADE_LIST)}


def _build_leak_regex() -> re.Pattern[str]:
    terms: set[str] = set()
    for sp, aliases in SPECIES_COMMON_ALIASES.items():
        terms.add(sp)
        for tok in sp.split("_"):
            if len(tok) >= 4:
                terms.add(tok)
        for al in aliases:
            terms.add(al)
    for ev in LITERATURE_EVENT_TOKENS:
        terms.add(ev)
    # Match word-bounded terms case-insensitively (also underscore-separated tokens)
    escaped = sorted((re.escape(t) for t in terms if len(t) >= 4), key=len, reverse=True)
    return re.compile(r"(?<![A-Za-z])(" + "|".join(escaped) + r")(?![A-Za-z])", re.IGNORECASE)


LEAK_REGEX = _build_leak_regex()


def _redact_flag(flag: str) -> str:
    """Strip any ':event_name' or ':species' suffix from grader flags."""
    return str(flag).split(":", 1)[0].strip()


def _is_severe_flag(flag: str) -> bool:
    f = str(flag).upper()
    return ("TOPOLOGY_INVERSION" in f) or ("FALSE_LINEAGE_SPECIFIC_WGD" in f)


def _assert_zero_dev_leaks(payload: dict[str, Any]) -> None:
    text = json.dumps(payload, ensure_ascii=False)
    matches = sorted({m.group(0) for m in LEAK_REGEX.finditer(text)})
    if matches:
        raise RuntimeError(f"DEV_ANONYMIZATION_LEAK detected tokens: {matches}")


def _compute_s3_aggregate(
    items: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute Season 3 CVaR-25% macro-clade score with hard topology penalties."""
    if not items:
        return {
            "score_100": 0.0,
            "arithmetic_mean": 0.0,
            "macro_clade_mean": 0.0,
            "worst_25pct_mean": 0.0,
            "n_worst_25pct": 0,
            "n_severe_flagged_species": 0,
            "n_severe_flags_total": 0,
            "severe_penalty": 0.0,
            "clade_means": {},
        }

    clade_buckets: dict[str, list[float]] = defaultdict(list)
    all_scores: list[float] = []
    n_severe_species = 0
    n_severe_flags = 0

    for it in items:
        sc = float(it["score_100"])
        all_scores.append(sc)
        clade_buckets[it["clade_key"]].append(sc)
        sev = [f for f in it.get("flags", []) if _is_severe_flag(f)]
        if sev:
            n_severe_species += 1
            n_severe_flags += len(sev)

    clade_means = {k: round(float(np.mean(v)), 2) for k, v in sorted(clade_buckets.items())}
    macro_clade_mean = float(np.mean(list(clade_means.values())))
    arithmetic_mean = float(np.mean(all_scores))

    k_worst = max(1, int(math.ceil(0.25 * len(all_scores))))
    worst_scores = sorted(all_scores)[:k_worst]
    worst_25pct_mean = float(np.mean(worst_scores))

    penalty = SEVERE_PENALTY_PER_SPECIES * n_severe_species
    raw_score = 0.70 * macro_clade_mean + 0.30 * worst_25pct_mean - penalty
    final_score = round(max(0.0, raw_score), 2)

    return {
        "score_100": final_score,
        "arithmetic_mean": round(arithmetic_mean, 2),
        "macro_clade_mean": round(macro_clade_mean, 2),
        "worst_25pct_mean": round(worst_25pct_mean, 2),
        "n_worst_25pct": k_worst,
        "n_severe_flagged_species": n_severe_species,
        "n_severe_flags_total": n_severe_flags,
        "severe_penalty": round(penalty, 2),
        "clade_means": clade_means,
    }


def _evaluate_split(
    script_path: Path,
    train_dir: Path,
    cases: list[tuple[str, Path, Path, str, bool]],
    timeout_per_species: int,
    run_anti_shortcut_probe: bool,
    anonymize_dev: bool,
    max_workers: int,
    scoring_version: str = "s3",
) -> dict[str, Any]:
    """Run grader on list of (case_key, blind_dir, truth_dir, clade_key, is_frag)."""
    t0 = time.monotonic()

    def _run_one(item: tuple[str, Path, Path, str, bool]) -> tuple[str, str, bool, dict[str, Any]]:
        ck, bdir, tdir, clade_k, is_frag = item
        res = grade_single_species_wgd_v2(
            script_path=script_path,
            train_dir=train_dir,
            blind_dir=bdir,
            truth_dir=tdir,
            timeout_sec=timeout_per_species,
            run_anti_shortcut_probe=run_anti_shortcut_probe,
            scoring_version=scoring_version,
        )
        return ck, clade_k, is_frag, res

    if max_workers > 1 and len(cases) > 1:
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            results = list(ex.map(_run_one, cases))
    else:
        results = [_run_one(c) for c in cases]

    per_case: dict[str, Any] = {}
    agg_items: list[dict[str, Any]] = []
    p_sums = {"P1_synteny_25": 0.0, "P2_dating_25": 0.0, "P3_topology_25": 0.0, "P4_ssd_dosage_15": 0.0, "P5_anti_shortcut_10": 0.0}
    any_gate_fail = False
    frag_scores: list[float] = []
    primary_scores: list[float] = []

    for ck, clade_k, is_frag, res in results:
        sc = float(res.get("score_100", 0.0))
        raw_flags = list(res.get("flags") or [])
        flags = [_redact_flag(f) for f in raw_flags] if anonymize_dev else raw_flags
        flags = sorted(set(flags))
        if any("FAILED_ANTI_SHORTCUT" in str(f) for f in flags):
            any_gate_fail = True

        pillars = res.get("pillars") or {}
        for pk in p_sums:
            p_sums[pk] += float(pillars.get(pk, 0.0))

        if anonymize_dev:
            # Strictly redacted record: NO species name, NO event name, NO clade identity
            ev_summary = []
            for idx, m in enumerate(res.get("matched_events") or []):
                ev_summary.append(
                    {
                        "event_idx": idx + 1,
                        "matched": bool(m.get("matched", True)) if "matched" in m else True,
                        "pred_mya": m.get("pred_mya"),
                        "dating_score": m.get("dating_score"),
                        "placement_correct": (
                            m.get("pred_placement") == m.get("truth_placement")
                            if "pred_placement" in m and "truth_placement" in m
                            else False
                        ),
                    }
                )
            entry: dict[str, Any] = {
                "score_100": round(sc, 2),
                "group": clade_k,
                "pillars": pillars,
                "pair_f1": res.get("pair_f1", 0.0),
                "pair_precision": res.get("pair_precision", 0.0),
                "pair_recall": res.get("pair_recall", 0.0),
                "verified_collinear_frac": res.get("verified_collinear_frac", 0.0),
                "mode_macro_f1": res.get("mode_macro_f1", 0.0),
                "ks_spearman": res.get("ks_spearman", 0.0),
                "dosage_auroc": res.get("dosage_auroc", 0.5),
                "has_cell_dosage_3class": bool(res.get("has_cell_dosage_3class", False)),
                "cell_dosage_macro_f1": res.get("cell_dosage_macro_f1"),
                "unannotated_complex_macro_f1": res.get("unannotated_complex_macro_f1"),
                "within_breadth_locked_vs_relaxed_auroc": res.get("within_breadth_locked_vs_relaxed_auroc"),
                "cell_3class_score": res.get("cell_3class_score", 0.0),
                "cell_mc_shuffle_delta": res.get("cell_mc_shuffle_delta"),
                "downstream_coreg_score": res.get("downstream_coreg_score"),
                "coreg_tightness_gap_ratio": res.get("coreg_tightness_gap_ratio"),
                "coreg_lr_within_breadth_auroc": res.get("coreg_lr_within_breadth_auroc"),
                "coreg_ancient_gap_ratio": res.get("coreg_ancient_gap_ratio"),
                "dating_accuracy": res.get("dating_accuracy", 0.0),
                "topology_score": res.get("topology_score", 0.0),
                "ssd_aic_score": res.get("ssd_aic_score", 0.0),
                "pair_collapse": res.get("pair_collapse", 0.0),
                "event_collapse": res.get("event_collapse", 0.0),
                "n_sig_events": res.get("n_sig_events", 0),
                "events_summary": ev_summary,
                "flags": flags,
                "duration_sec": res.get("duration_sec", 0.0),
            }
            if res.get("error"):
                # Redact any path containing species name
                entry["error"] = LEAK_REGEX.sub("[REDACTED]", str(res["error"]))
        else:
            entry = {
                "score_100": round(sc, 2),
                "clade": clade_k,
                "is_fragmented_stress": is_frag,
                **{k: v for k, v in res.items() if k not in ("reward", "score_100", "flags")},
                "flags": flags,
            }

        per_case[ck] = entry
        agg_items.append({"key": ck, "score_100": sc, "clade_key": clade_k, "flags": flags})
        if is_frag:
            frag_scores.append(sc)
        else:
            primary_scores.append(sc)

    agg = _compute_s3_aggregate(agg_items)
    n = max(1, len(results))
    pillar_means = {k: round(v / n, 2) for k, v in p_sums.items()}

    out: dict[str, Any] = {
        "n_cases": len(results),
        "scoring_version": scoring_version,
        **agg,
        "pillar_averages": pillar_means,
        "gate_failed": any_gate_fail,
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "per_species": per_case,
    }
    if not anonymize_dev:
        out["primary_13_arithmetic_mean"] = round(float(np.mean(primary_scores)), 2) if primary_scores else 0.0
        out["fragmented_3_arithmetic_mean"] = round(float(np.mean(frag_scores)), 2) if frag_scores else 0.0
    if anonymize_dev:
        _assert_zero_dev_leaks(out)
    return out


def grade_aim1_s3(
    script_path: Path,
    split: str = "dev",
    timeout_per_species: int = 300,
    run_anti_shortcut_probe: bool = True,
    task_dir: Path | None = None,
    max_workers: int = 1,
    scoring_version: str = "s3",
) -> dict[str, Any]:
    """Grade solver on Aim 1 v4 (Season 3 · 28-Species Pan-Plant Extreme Suite)."""
    if scoring_version not in ("s3", "s4"):
        raise ValueError(f"Invalid scoring_version={scoring_version!r}; expected 's3' or 's4'")
    script_path = Path(script_path).resolve()
    tdir = Path(task_dir).resolve() if task_dir is not None else DEFAULT_TASK_DIR
    train_dir = tdir / "environment/data/train_public"

    if split not in ("dev", "private", "both"):
        raise ValueError(f"Invalid split={split!r}; expected 'dev', 'private', or 'both'")

    # Up-front hardened static AST anti-cheat gate (Platform Science-Gate 9/9 P0-4)
    ast_res = audit_script_ast(script_path.read_text(encoding="utf-8", errors="ignore"))
    if ast_res["hard_violations"]:
        return {
            "benchmark_id": "plant-wgd-event-dating-v4-s3",
            "season": "S3",
            "split": split,
            "score_100": 0.0,
            "gate_failed": True,
            "flags": ["AST_AUDIT_VIOLATION"] + ast_res["hard_violations"][:10],
            "ast_audit": ast_res,
            "pillar_averages": {
                "P1_synteny_25": 0.0,
                "P2_dating_25": 0.0,
                "P3_topology_25": 0.0,
                "P4_ssd_dosage_15": 0.0,
                "P5_anti_shortcut_10": 0.0,
            },
        }

    def _run_dev() -> dict[str, Any]:
        cases: list[tuple[str, Path, Path, str, bool]] = []
        for sp in DEV_ANON_ORDER:
            anon_key = DEV_ANON_MAP[sp]
            anon_clade = _DEV_CLADE_ANON_MAP[SPECIES_CLADE_GROUP[sp]]
            cases.append(
                (
                    anon_key,
                    tdir / "tests/dev_blind" / sp,
                    tdir / "tests/dev_hidden_truth" / sp,
                    anon_clade,
                    False,
                )
            )
        rep = _evaluate_split(
            script_path=script_path,
            train_dir=train_dir,
            cases=cases,
            timeout_per_species=timeout_per_species,
            run_anti_shortcut_probe=run_anti_shortcut_probe,
            anonymize_dev=True,
            max_workers=max_workers,
            scoring_version=scoring_version,
        )
        rep["benchmark_id"] = "plant-wgd-event-dating-v4-s3"
        rep["split"] = "dev"
        rep["anonymized"] = True
        _assert_zero_dev_leaks(rep)
        return rep

    def _run_private() -> dict[str, Any]:
        cases: list[tuple[str, Path, Path, str, bool]] = []
        for sp in PRIVATE_BLIND_SPECIES:
            cases.append(
                (
                    sp,
                    tdir / "tests/private_blind" / sp,
                    tdir / "tests/private_hidden_truth" / sp,
                    SPECIES_CLADE_GROUP[sp],
                    False,
                )
            )
        for fspec in FRAG_STRESS_SPECS:
            cid = fspec["case_id"]
            cases.append(
                (
                    cid,
                    tdir / "tests/fragmented_stress" / cid,
                    tdir / "tests/fragmented_hidden_truth" / cid,
                    fspec["clade_group"],
                    True,
                )
            )
        rep = _evaluate_split(
            script_path=script_path,
            train_dir=train_dir,
            cases=cases,
            timeout_per_species=timeout_per_species,
            run_anti_shortcut_probe=run_anti_shortcut_probe,
            anonymize_dev=False,
            max_workers=max_workers,
            scoring_version=scoring_version,
        )
        rep["benchmark_id"] = "plant-wgd-event-dating-v4-s3"
        rep["split"] = "private"
        rep["anonymized"] = False
        return rep

    if split == "dev":
        return _run_dev()
    if split == "private":
        return _run_private()

    dev_rep = _run_dev()
    priv_rep = _run_private()
    return {
        "benchmark_id": "plant-wgd-event-dating-v4-s3",
        "season": "S3",
        "split": "both",
        "dev": dev_rep,
        "private": priv_rep,
        "generalization_gap": round(float(dev_rep["score_100"]) - float(priv_rep["score_100"]), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Season 3 Aim 1 v4 grader (plant-wgd-event-dating-v4)")
    parser.add_argument("--script", type=Path, required=True, help="Path to solver solve.py")
    parser.add_argument("--split", choices=("dev", "private", "both"), default="dev")
    parser.add_argument("--timeout", type=int, default=300, help="Timeout per species in seconds")
    parser.add_argument("--workers", type=int, default=1, help="Parallel worker count")
    parser.add_argument("--no-probe", action="store_true", help="Skip anti-shortcut perturbation probe (debug only)")
    parser.add_argument("--scoring-version", choices=("s3", "s4"), default="s3", help="Aim 1 P4 scoring rubric (default: s3)")
    parser.add_argument("--out-json", type=Path, default=None, help="Optional file path to save JSON report")
    args = parser.parse_args()

    rep = grade_aim1_s3(
        script_path=args.script,
        split=args.split,
        timeout_per_species=args.timeout,
        run_anti_shortcut_probe=not args.no_probe,
        max_workers=args.workers,
        scoring_version=args.scoring_version,
    )
    txt = json.dumps(rep, indent=2, ensure_ascii=False)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
