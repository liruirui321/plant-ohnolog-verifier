# Aim 3 Unified (Season 3 · v10) — Functional Variant Validation & Crop CRISPR Editing Map

1-to-1 aligned with **Research Plan Aim 3** (merges legacy Aim 3 single-base VEP and Aim 4 gazing + CRISPR into a single unified benchmark).

## Single-Script Auto-Dispatch Contract
Submit **one** `solve.py` supporting:
```bash
python solve.py --train-dir <train> --test-dir <blind> --output-dir <out>
```
The unified grader (`verifier/grader_aim3_unified.py`) invokes your script on both tracks and expects auto-routing by files present in `<blind>`:

1. **Track 3A — Genome-Wide Single-Base VEP (47.5 pts)**:
   - Detected when `<blind>/variants.parquet` exists.
   - Detailed specification: `tasks/plant-cre-variant-effect-v3-s3/instruction.md`.
2. **Track 3B — 700-Locus Gazing + 29-Locus Real Crop CRISPR (52.5 pts)**:
   - Detected when `<blind>/gazing_loci.parquet` or `<blind>/crispr_candidates.parquet` exists.
   - Detailed specification: `tasks/plant-ohnolog-hypothesis-gazing-v3-s3/instruction.md`.
   - Evaluable gazing domain: **`10 <= width <= 2500 bp`**, **`merged exon overlap <= 50%`**, **`top-12 hypotheses per locus`**, short-CNS fair 1-to-1 matching (`truth_width < 100 bp`, `overlap >= 50%`, `pred_width <= 600 bp`).

## Unified 100-Point 5-Pillar Aggregation (`grader_aim3_unified.py`)
- `P1 (20 pts)`: Causal caQTL + Ring 1/5 Gazing
- `P2 (20 pts)`: Direct MPRA / STARR-seq + Ring 2 Safety Separation
- `P3 (20 pts)`: TE-CRE Variant Effects + Ring 3 Cross-Omics Forensics
- `P4 (25 pts)`: Cross-Species eQTL + Ring 4 Real Crop CRISPR 3-Zone Triage
- `P5 (15 pts)`: Combined Anti-Shortcut Hard Gates (3A swap/shuffle + 3B Gate A & Gate B)
- Any hard-gate failure propagates `gate_failed=True` with `[3A]`/`[3B]` flags.
- Both Track 3A and Track 3B exact ground-truth Oracles score **`100.00 / 100`** (`tests/test_oracle_sanity_all3.py`).
