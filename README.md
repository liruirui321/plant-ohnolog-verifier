# Plant Ohnolog & Cis-Regulatory Evolution Verifier (S3-v9 / S4)

Multi-species, anti-cheat-hardened benchmark suite, publication-grade 4-layer figure verifier, and reference champion solvers for plant whole-genome duplication (WGD) dating, ohnolog dosage partitioning, closed-book cis-regulatory element (CRE) / 3D chromatin loop / TE-CRE discovery, single-base variant effect prediction (VEP), and genome-gazing CRISPR validation.

> **Public Repository Scope**: This repository publishes **only** task specifications (`instruction.md`, `provenance_manifest.json`, `task.toml`), the pan-angiosperm de-biased motif bank (`tasks/shared_motifs/`), S3-v9/S4 verifiers and contracts, data construction scripts (`data_generator/`), unit & anti-cheat test suites (`tests/`), model definitions & champion solvers (`champions/`), and verified S4 summary figures (`figures/`). Raw genomes, `dev_blind`, `private_blind`, `hidden_truth`, binary checkpoints, and web UI HTML files are intentionally excluded to preserve blind evaluation integrity.

---

## 1. Benchmark Architecture (4 Hardened Tasks · S3-v9)

| Track | Task Directory | Scientific Objective | Key S3-v9 Hardening & Anti-Cheat Controls |
|---|---|---|---|
| **Aim 1** | `tasks/plant-wgd-event-dating-v4` | Pure-genome ohnolog synteny, Ks/Ka WGD event dating, species-tree topology, and cell-dosage partitioning across 28 real plant genomes + 3 fragmented drafts | Clock-free RBH triplet topology, Pan-Plant `selml` debiasing, **50% `cluster_id` masking** on `complex_prior` with `unannotated_complex_macro_f1` in `P4`, codon-shuffle anti-shortcut gate |
| **Aim 2** | `tasks/plant-ohnolog-locus-fasta-v6-s3` | Closed-book 30 kb CRE, dark-CRE, ChIA-PET 3D promoter–distal loop, and exapted TE-CRE discovery (4/4 train + 6/6 blind sister genomes) | 1-to-1 bipartite matching (`matching_1to1.py`), pan-angiosperm 320 de-biased motifs, **real sequence-specificity F1 gain** in `P5` (`0.50*drop_rel/0.50 + 0.50*drop_abs/0.10`), zero missing-modality fabrication |
| **Aim 3** | `tasks/plant-cre-variant-effect-v3-s3` | Single-base causal cis-regulatory VEP across Maize De-LD caQTL, Plant MPRA STARR-seq, and cross-species causal eQTL (Rice & Arabidopsis) | Raw Kawakatsu *Cell* 2016 + 1001G v3.1 causal rebuilding (`|dist_to_peak|<=250 bp`, 100% peak alignment, zero cross-split overlap), exact strict-odd antisymmetry (`swap_corr=1.000000`), smooth flank-shuffle collapse gate |
| **Aim 4** | `tasks/plant-ohnolog-hypothesis-gazing-v3-s3` | Unbiased 30 kb genome gazing across 350 loci / 7 species + real wet-lab CRISPR allele prioritization & 3-class dosage zone triage | Real dicot Ring 5 (*Arabidopsis* `Chr1–3` held out vs `Chr4–5` train), macro-clade Ring 5 averaging (`0.5*monocot + 0.5*dicot`), macro-family CRISPR zone accuracy, dual honest Gate A (gazing shuffle) & Gate B (CRISPR flank shuffle) |

---

## 2. Verified Champion Leaderboard (S3-v9 / S3-v10, All `gate_failed=False`, `flags=[]`)

| Task | Champion Script | Dev Score (100) | Sealed-Private Score (100) | Key Verified Highlights |
|---|---|---:|---:|---|
| **Aim 1** | `champions/aim1_r3/solve.py` | **85.83** | **56.67** | 12/12 zero-flag Dev (`arith=87.92`, `worst25=83.57`, `sp_09=93.59`); Private `+9.68` vs R1 (`frag_wgd_pos +16.67`, topology inversion cleared); chunked sparse Gustavson `P @ P.T` + MPS matrix speedup |
| **Aim 2** | `champions/aim2_r7/solve.py` | **46.29** (R4: 47.11) | **51.97** | `W_V9_LOOP=0.0` + GC-neutral `v9_te` debiasing (`slope=-13.0` around `bg_GC=0.360`) + dead-TE exclusion; `P5=15.00` Dev / `14.41` Priv, *Sorghum* `F1=0.2269`, *Populus* `F1=0.0917`, dicot `spec_gain=0.9605` |
| **Aim 3** | `champions/aim3_r3/solve.py` | **62.80** | **47.23** (R2: 47.52) | Integrates 10.6M `Aim3FoundationDistillRoPE` (distilled from `PlantCAD2-Small` 1-bp + `AgroNT-1B`); `P5=15.00`, `swap_corr=1.000000`, `eqtl shuf_collapse=0.9421`; Private `P2=8.45, P3=18.52 (TE6=0.7046), P5=12.82`, 2x faster |
| **Aim 4** | `champions/aim4_r8/solve.py` | **59.13** (R7: 59.17) | **44.53** (R1: 46.00) | Honest Gate A/B (`P5=10.00`, `crispr_is_shuffled` completely removed), Dev `286.6s` (`-42%`), Private `crispr_global_auroc=0.6031` (best overall), `top20_tunable_prec=0.7222` |

---

## 3. S4 Four-Layer Publication Figure Verifier (`L1–L4`)

Defined in `contracts/output_contract_s4.json`, `verifier/figure_qa_layers.py`, `verifier/figure_vlm_critic.py`, and `verifier/figure_contract_validator.py`:

- **L1 · Visual & Pixel Engineering**: Sandboxed headless render, vector PDF check, PNG `>= 1800x900 / 300 dpi`, non-blank check, saturation/luminance/margin/red-green colorblind safety check.
- **L2 · Data Honesty Gate**: AST detector blocking silent `.fillna(0)` / `nan_to_num` zero-imputation unless paired with explicit `NaN` masks & `Missing` legend; integrity manifest validation (`obs_frac`, `n_missing`, `min_block_size`, `n_blocks`).
- **L3 · Bio-Truth & Render-Tree Layout Hard Gate**: 28-species APG IV clade lookup & WGD truth reconciliation, dirty raw column-name regex blocker, and Matplotlib pixel-bbox detector for text–text overlap, legend overlap, canvas clipping, and rotated-text vs reference-line collision.
- **L4 · *Nature Plants* Blind Critic**: Structured 0–10 rubric (`scientific_clarity`, `data_honesty`, `palette_colorblind_safety`, `layout_zero_overlap`, `typography_clean_labels`) reading only rendered PNG + sanitized manifest.

All 5 verified Botanical Mineral figures pass **5/5 L1–L3** with **L4 mean 9.37 / 10 (`ACCEPT`)**:

![Fig 1 Aim 1](figures/fig1_aim1.png)
![Fig 2 Aim 2](figures/fig2_aim2.png)
![Fig 3 Aim 3](figures/fig3_aim3.png)
![Fig 4 Aim 4](figures/fig4_aim4.png)
![Fig 5 Agronomic Sentinels](figures/fig5_agronomic_sentinels.png)

---

## 4. Repository Layout

```text
.
├── contracts/
│   └── output_contract_s4.json          # Unified S4 4-stage + figure contract
├── verifier/
│   ├── grader_wgd_dating_v2.py / v4.py  # Aim 1 S3-v9 verifier
│   ├── grader_aim2_s3.py                # Aim 2 S3-v9 verifier
│   ├── grader_aim3_s3.py                # Aim 3 S3-v9 verifier
│   ├── grader_aim4_s3.py                # Aim 4 S3-v9 verifier
│   ├── season3_graders.py               # Unified S3 entrypoint
│   ├── ast_audit.py / sandbox_runner.py / matching_1to1.py / schemas.py
│   ├── figure_contract_validator.py     # S4 sandboxed figure validator
│   ├── figure_qa_layers.py              # L1-L3 deterministic QA gates
│   ├── figure_vlm_critic.py             # L4 Nature Plants rubric interface
│   ├── run_unified_s4.py                # Unified S4 runner
│   └── validate_*_agronomic_sentinel.py # 5-crop agronomic sentinel validators
├── tasks/
│   ├── plant-wgd-event-dating-v4/       # Task specs & provenance (no blind data)
│   ├── plant-ohnolog-locus-fasta-v6-s3/
│   ├── plant-cre-variant-effect-v3-s3/
│   ├── plant-ohnolog-hypothesis-gazing-v3-s3/
│   └── shared_motifs/                   # De-biased 320 pan-angiosperm motif bank
├── data_generator/                      # S3-v9 dataset construction & upgrade scripts
├── champions/
│   ├── aim1_r3/solve.py
│   ├── aim2_r7/solve.py
│   ├── aim3_r3/solve.py
│   ├── aim4_r8/solve.py
│   └── models/{v9,v10}/                 # PyTorch architectures & training scripts
├── templates/plot_results_s4.py         # NaN-honest plotting template
├── tests/                               # Unit, anti-cheat & S4 contract tests
├── figures/                             # Verified Fig. 1-5 PNGs + L1-L4 JSON reports
└── docs/                                # Data catalog & technical reports
```

---

## 5. Quickstart

```bash
pip install -r requirements.txt

# Run S4 figure verifier contract & L1-L4 unit tests
python3 -m pytest tests/test_s4_unified_contract.py -v

# Rebuild datasets from raw public Ensembl Plants R63 / Kawakatsu / 1001G / ATAC / STARR tracks
# (set PLANT_DATA_ROOT to your local raw data directory; see docs/MULTI_OMICS_DATA_CATALOG.md)
```

### Environment Variables for Champion Solvers
- `PLANT_OHNOLOG_ROOT`: root directory containing datasets and optional pretrained checkpoints
- `S3V9_MODEL_DIR`: path to trained S3-v9 PyTorch checkpoints (`aim2_v9_longrange_xattn.pt`, `aim3_v9_siamese_multiclade.pt`, `aim4_v9_gazing_crispr.pt`)
- `SCI_FIG_AUDIT_SCRIPT`: optional path to `audit_figure.py` for L1 visual statistics
