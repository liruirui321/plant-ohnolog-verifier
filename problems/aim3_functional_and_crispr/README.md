# Aim 3: Functional Variant Validation & CRISPR 3-Zone Editing Map (Track 3A + 3B)

Directly mirrors **Goal 3** of the PhD Research Plan ("功能表型验证与全基因组三分区作物编辑图谱"):

- **Track 3A (`track_3a_single_base_vep/`)** — Tier 1 genome-wide functional variant validation (`47.5` pts equiv):
  - Maize 5-kb De-LD caQTL, zero-LD Plant MPRA STARR-seq, and cross-species causal eQTL (Rice & Arabidopsis).
  - Verifier: `verifier/grader_aim3_s3.py`.
- **Track 3B (`track_3b_gazing_and_crispr/`)** — Tier 2 real-world loci & CRISPR editing map (`52.5` pts equiv):
  - 350-locus / 7-species genome gazing + 29-locus / 284-allele real wet-lab CRISPR 3-zone triage (`Forbidden` / `Buffered` / `Tunable`).
  - Verifier: `verifier/grader_aim4_s3.py`.

## Unified 100-Point Scoring (`verifier/grader_aim3_unified.py`)
| Pillar | Max | Formula |
|---|---:|---|
| P1 | 20 | `20.0 * (3A.P1 + 3A.P3) / 45.0` (Maize De-LD caQTL + Macro-TE-6) |
| P2 | 20 | `20.0 * (3A.P2 + 3A.P4) / 40.0` (Zero-LD MPRA + Cross-Species Causal eQTL) |
| P3 | 20 | `20.0 * (3B.P1 + 3B.P2 + 3B.P3) / 55.0` (Gazing Dark/TE + Dosage Lock + Cross-Omics) |
| P4 | 25 | `25.0 * (3B.P4) / 35.0` (29-Locus Wet-Lab CRISPR Priority & 3-Zone Triage) |
| P5 | 15 | `7.5 * (3A.P5 / 15.0) + 7.5 * (3B.P5 / 10.0)` (Dual Independent Anti-Cheat Gates) |
