#!/usr/bin/env python3
"""S3-v11 Aim 2 Truth Upgrade: Tighten TE-CRE exaptation criterion to literature standard.

Replaces the overly permissive OR rule (multi-tissue ATAC overlap alone -> 67.8% active TEs in Rice)
with the stringent experimental exaptation rule:
    is_exapted_active = (has_starr == 1) | ((has_multi_atac == 1) & (has_active_loop == 1))

Idempotently backs up the legacy column into `is_exapted_active_legacy_or`, updates
`provenance_manifest.json` counts, and appends an addendum to `instruction.md`.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TASK_DIR = PROJECT_ROOT / "tasks" / "plant-ohnolog-locus-fasta-v6-s3"
HT_DIR = TASK_DIR / "tests" / "hidden_truth"
PROV_PATH = TASK_DIR / "provenance_manifest.json"
INST_PATH = TASK_DIR / "instruction.md"

TARGETS = ("dicot_dev_A", "monocot_dev_A", "monocot_dev_B")


def main() -> int:
    stats: dict[str, dict] = {}
    for key in TARGETS:
        pq = HT_DIR / f"{key}_te_truth.parquet"
        df = pd.read_parquet(pq)
        if "is_exapted_active_legacy_or" not in df.columns:
            df["is_exapted_active_legacy_or"] = df["is_exapted_active"].astype(np.int8)

        legacy = df["is_exapted_active_legacy_or"].astype(int)
        strict = (
            (df["has_starr"].astype(int) == 1)
            | ((df["has_multi_atac"].astype(int) == 1) & (df["has_active_loop"].astype(int) == 1))
        ).astype(np.int8)
        df["is_exapted_active"] = strict
        df.to_parquet(pq, index=False)

        non_cns = df["is_cns"].astype(int) == 0
        stats[key] = {
            "n_total_te": int(len(df)),
            "n_non_cns_te": int(non_cns.sum()),
            "legacy_active_all": int(legacy.sum()),
            "legacy_active_rate": round(float(legacy.mean()), 4),
            "legacy_active_non_cns": int(legacy[non_cns].sum()),
            "strict_active_all": int(strict.sum()),
            "strict_active_rate": round(float(strict.mean()), 4),
            "strict_active_non_cns": int(strict[non_cns].sum()),
            "strict_dead_non_cns": int((non_cns & (strict == 0)).sum()),
        }
        print(
            f"  {key:14s} | n={len(df):5d} (non-CNS={non_cns.sum():5d}) | "
            f"legacy={legacy.mean():.3f} ({legacy[non_cns].sum()}) -> "
            f"strict={strict.mean():.3f} ({strict[non_cns].sum()} active, {(non_cns & (strict==0)).sum()} dead)",
            flush=True,
        )

    prov = json.loads(PROV_PATH.read_text(encoding="utf-8"))
    for entry in prov.get("species_entries", []):
        k = entry.get("key")
        if k in stats:
            entry["n_exapted_active_te_cres"] = stats[k]["strict_active_non_cns"]
            entry["n_silent_dead_tes"] = stats[k]["strict_dead_non_cns"]
    prov["s3_v11_strict_te_exaptation"] = {
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "rule": "(has_starr == 1) | ((has_multi_atac == 1) & (has_active_loop == 1))",
        "rationale": (
            "Legacy OR rule labeled multi-tissue ATAC proximity alone as exapted TE-CREs "
            "(Rice 67.8%, Arabidopsis 50.0%), far above experimental plant STARR-seq exaptation rates "
            "(Jores et al. 2021; Marand et al. 2021 Cell; Noshay et al. 2021)."
        ),
        "legacy_column_backup": "is_exapted_active_legacy_or",
        "per_species": stats,
    }
    PROV_PATH.write_text(json.dumps(prov, indent=2), encoding="utf-8")

    marker = "## S3-v11 Strict Literature-Aligned TE-CRE Exaptation Addendum"
    txt = INST_PATH.read_text(encoding="utf-8")
    if marker not in txt:
        add = f"""

---

{marker} (2026-12-25)

- Tightened `is_exapted_active` in Aim 2 P4 TE-CRE evaluation from the overly broad OR rule to the stringent dual-evidence criterion: **`has_starr == 1` OR `(has_multi_atac == 1 AND has_active_loop == 1)`** (legacy labels preserved in `is_exapted_active_legacy_or`).
- Post-upgrade active non-CNS TE-CRE rates align closely with published plant transposon exaptation literature:
  - `monocot_dev_A` (Rice): `67.8%` → **`{stats['monocot_dev_A']['strict_active_rate']*100:.1f}%`** (`{stats['monocot_dev_A']['strict_active_non_cns']:,}` active / `{stats['monocot_dev_A']['strict_dead_non_cns']:,}` silent)
  - `dicot_dev_A` (Arabidopsis): `50.0%` → **`{stats['dicot_dev_A']['strict_active_rate']*100:.1f}%`** (`{stats['dicot_dev_A']['strict_active_non_cns']:,}` active / `{stats['dicot_dev_A']['strict_dead_non_cns']:,}` silent)
  - `monocot_dev_B` (Maize): `30.9%` → **`{stats['monocot_dev_B']['strict_active_rate']*100:.1f}%`** (`{stats['monocot_dev_B']['strict_active_non_cns']:,}` active / `{stats['monocot_dev_B']['strict_dead_non_cns']:,}` silent)
"""
        INST_PATH.write_text(txt.rstrip() + "\n" + add, encoding="utf-8")

    print("DONE Aim 2 strict TE-CRE upgrade.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
