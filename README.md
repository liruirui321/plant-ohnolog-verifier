# Plant Ohnolog & Cis-Regulatory Evolution Verifier (3-Aim Unified S3-v9 / S4)

1-to-1 aligned with the **3 research goals (Aim 1–3)** of the PhD Research Plan: multi-species, anti-cheat-hardened benchmarks (`problems/`), official verifiers + S4 4-layer publication figure QA (`verifier/`), and reference champion solutions (`solutions/`).

> **Public Repository Scope**: Publishes problem specifications, the de-biased 320 pan-angiosperm motif bank, verifiers, contracts, data-generation scripts, unit/anti-cheat tests, reference solutions, and verified summary figures. Blind splits (`dev_blind`, `private_blind`), ground-truth labels (`hidden_truth`), binary checkpoints, raw genomes, and web UI HTML files are excluded.

---

## 1. Exact 1-to-1 Alignment: Research Plan ↔ 3-Aim Benchmark

| Benchmark Aim | Research Plan Goal | Problems (`problems/`) | Verifier (`verifier/`) | Reference Solution (`solutions/`) |
|---|---|---|---|---|
| **Aim 1** | **Goal 1**: Distinguish ohnologs vs SSD, date WGD events, and score cell-type-specific dosage constraints | `problems/aim1_wgd_and_dosage/` | `grader_wgd_dating_v4.py` (+ `v2.py`) | `solutions/aim1_wgd_and_dosage/solve.py` |
| **Aim 2** | **Goal 2**: Anchor distal 30 kb CREs via 3D chromatin loops, separate CNS conservation vs TE exaptation | `problems/aim2_cre_3d_and_te/` | `grader_aim2_s3.py` | `solutions/aim2_cre_3d_and_te/solve.py` |
| **Aim 3** *(3A + 3B)* | **Goal 3**: Functional phenotype validation & genome-wide 3-zone crop CRISPR editing map:<br>• **Tier 1 (Track 3A)**: caQTL, STARR-seq MPRA, eQTL<br>• **Tier 2 (Track 3B)**: Real crop loci (*IPA1/TAWAWA1/APO1/CLV3/WOX9/TaPpd-D1*) 3-zone CRISPR + unbiased genome gazing | `problems/aim3_functional_and_crispr/`<br>├─ `track_3a_single_base_vep/`<br>└─ `track_3b_gazing_and_crispr/` | `grader_aim3_unified.py`<br>(aggregates `grader_aim3_s3.py` + `grader_aim4_s3.py`) | `solutions/aim3_functional_and_crispr/solve.py`<br>(auto-dispatching 3A+3B; standalone `solve_track_3a_vep.py`, `solve_track_3b_crispr.py`) |

---

## 2. Core Benchmark Design Methodology & Anti-Bias Principles

Hardened through 8 rounds of external platform review (`v1 → v8`) and literature calibration (`S3-v11`), every benchmark release in this repository enforces four non-negotiable engineering rules:

### 2.1 Species Breadth & Cross-Clade Symmetry (Anti-Single-Species Bias)
- **Broad phylogenetic coverage + negative controls + unseen holdouts**: Built around the 6 core Research Plan angiosperms (`3 Monocots: Maize, Sorghum, Rice` + `3 Dicots: Soybean, Arabidopsis, Tomato`), expanded in Aim 1 to **28 real Ensembl Plants R63 genomes** (non-seed moss, basal angiosperms, monocots, dicots, slow woody clocks, plus **5 zero-lineage-specific-WGD negative controls**) and **3 fragmented draft stress tests** (`N50 ≈ 500 kb`).
- **Worst-clade & cross-clade macro scoring**: Aim 1 uses `0.70 × macro_clade_mean + 0.30 × worst_25pct_mean` CVaR scoring so strong scores cannot hide collapse on hard lineages. Ring 5 WGD+TE, CRISPR, and eQTL benchmarks apply explicit cross-clade macro-averaging (`0.5 Monocot + 0.5 Dicot`).
- **Eliminated single-species biases**:
  - **Motif bank de-biasing**: Replaced Arabidopsis-skewed legacy JASPAR (`74.54%` *A. thaliana*) and dropped all ortholog-transferred PlantTFDB entries, yielding a **100% direct-experimental Pan-Angiosperm library** (`320` PFMs / `108` archetypes: `23.44%` Arabidopsis, `36.56%` monocot, `37.81%` other dicot) with species-local non-coding GC calibration (`-23.3%` cross-clade drift).
  - **Protein complex de-biasing**: Extended PanPlant transfer across 5 diverse reference proteomes (*Selaginella*, *Arabidopsis*, *Oryza*, *Solanum*, *Glycine*) and masked **50% of blind `cluster_id` complexes** in Aim 1 `dev_blind` to defeat lookup shortcuts.
  - **Dual-clade Ring 5 symmetry**: Added `2,133` real *Arabidopsis* dicot asymmetric WGD+TE pairs alongside `157` monocot pairs (`141` Maize + `16` Rice).
  - **Explicit assay transparency**: Missing assays (e.g., tomato without ATAC, maize without 3D loops) are hard-coded in `SPECIES_ASSAY_MATRIX` — never fabricated, imputed, or switched dynamically via `has_any_*`.

### 2.2 Gene Breadth & Zero-Leakage Physical Isolation
- **Genome-wide / large-scale non-redundant coverage**: `416,362` WGD anchor pairs (Aim 1), `2,300` 30 kb loci (Aim 2), `30k+` SNVs (Aim 3A, with **5-kb physical LD-block 5-seed deduplication** on Maize caQTL and exact **12-way `ref>alt` mutation-sign balance** on eQTLs to block GC shortcuts), `700` gazing loci, and `29` real CRISPR loci across `24` independent gene families (Aim 3B).
- **Strict cross-split isolation**: Chromosome-level separation for same-species splits (e.g., *Arabidopsis* `Chr4–5` train vs `Chr1–3` blind), `≥ 10,000 bp` minimum physical distance across `train / dev / private` SNP splits, zero gene or WGD sister-copy overlap, and gene-level CRISPR splits paired with **gene-family macro-averaging** (`_canonical_gene_family`).

### 2.3 Independent Real Multi-Omics Data & Literature Calibration
- **100% traceable provenance & nucleotide verification**: Every dataset originates from public repositories (Ensembl Plants, NCBI GEO, PLAZA 5.0, Conservatory V10, and peer-reviewed wet-lab supplements) logged in `provenance_manifest.json`, with **100% reference FASTA nucleotide verification** for variants and CRISPR alleles.
- **Strict separation of independent truth vs derived features**: Wet-lab assay labels (`STARR-seq`, `ATAC`, `3D loops`, `caQTL`, `MPRA`, `eQTL`, `CRISPR`, `CNS`) are explicitly distinguished in documentation from derived composite constraint indices.
- **Physical calibration against published literature**: Replaced NG86 saturation pile-up (`Ks = 3.2381` reduced from `54,845` to `136` pairs) with an empirical **`GY94 + F3x4` codon maximum-likelihood model**, and tightened TE-CRE exaptation to dual-evidence criteria (`11.0%–25.8%` active non-CNS TE rates matching published plant literature).

### 2.4 Verifier & Anti-Cheat Engineering Standards
- **Symmetric 1-to-1 optimal bipartite matching**: Both predictions and ground truth share the exact same evaluable domain (`10–2500 bp`, `merged exon overlap ≤ 50%`, fair short-CNS rule for `truth_width < 100 bp`), matched 1-to-1 via `scipy.optimize.linear_sum_assignment` to eliminate wide-window tiling and duplicate spam.
- **Precision-coupled recall**: Every subset recall metric (Dark-CRE, 3D loop-CRE, exapted TE-CRE) is gated by global/distal precision — zero pure-recall farming.
- **Physical perturbation & specificity-gain hard gates (`P5`)**: Enforces 50-bp FASTA shuffle specificity F1 gain, universal `Ref↔Alt` swap antisymmetry (`swap_corr ≥ 0.80`), same-seed flanking-sequence shuffle collapse, and metacell column-shuffle detection; failed gates trigger `gate_failed=True` (`×0.25` penalty).
- **Isolated sandbox & mandatory double gate**: Solvers run under hardened static AST audit and `0700`-isolated single-track staging; every benchmark release must pass **Oracle = `100.00 / 100`** and **all anti-cheat shortcuts < `10 / 100`**, with explicit failure reasons surfaced in `diagnostics.json` (never silent fallbacks or empty-prediction rewards).

---

## 3. Verified Champion Leaderboard (Post-Fix Oracle-`100/100` Graders, All `gate_failed=False`, `flags=[]`)

> **Oracle & Anti-Cheat Sanity Audit (`tests/test_oracle_sanity_all3.py`)**: All 3 Aims' exact ground-truth Oracle ceilings score **`100.00 / 100`** (`Dev` & `Private`), while promoter-only (`1.75–3.08`), all-TE spam (`1.67`), and dense 500-bp tiling (`5.42–9.22`) fail P5 hard gates and score `< 10 / 100`.

| Aim | Solution | Dev (100) | Sealed-Private (100) | Key Verified Metrics |
|---|---|---:|---:|---|
| **Aim 1** | `solutions/aim1_wgd_and_dosage/solve_r2_dev8588.py` (Gemini R2) | **85.88** | **48.07** *(arith 76.25)* | `P1=17.31, P2=23.49, P3=24.58, P4=12.67, P5=10.00`; MCScanX gap/diag DP + low-Ks tandem rep + clique LP diffusion |
| **Aim 1** | `solutions/aim1_wgd_and_dosage/solve.py` (Gemini R1) | 85.83 | **56.67** | 12/12 zero-flag Dev (`arith=87.92`, `worst25=83.57`, `sp_09=93.59`); strongest Sealed-Private Aim 1 |
| **Aim 1** | DeepSeek-V4-Pro R2 *(Arena)* | **85.71** | — | `+77.99` from R1 `7.72` via 2.7× vectorized k=6/codon/Murphy speedup + `max_freq=80` |
| **Aim 1** | GPT-6-Astra (Codex) R1 *(Arena)* | **85.40** | — | 0.48 pt 3-vendor photo finish (`P1=17.24, P2=23.49, P3=24.58, P4=12.12, P5=10.00`) |
| **Aim 2** | `solutions/aim2_cre_3d_and_te/solve.py` (Gemini R4) | **67.69** | **55.57** | All-time Dev & Private high (`+1.17 / +1.19` vs R7/R9); anti-prior GC-debiased `v9_loop` + pure `v3_te/v9_te` + dead-TE border guard (`P1=14.06, P2=12.17, P3=10.46, P4=16.00, P5=15.00`) |
| **Aim 3** *(3A+3B)* | `solutions/aim3_functional_and_crispr/solve.py` (Gemini R3) | **61.11** | **47.37** | All-time Private high (`+2.33` vs R1 `45.04`); R1 3A (`62.80`) + R2 fair `ex≤0.45 / Top-12` 3B Gazing (`exapted_te_cre_recall=0.492` Priv!) + R1 3B CRISPR |

> **Per-Submission S4 Auto-Plotting (`arena/submission_plotter.py`)**: Every completed S3 submission automatically renders a Nature Plants / Morandi diagnostic figure (`figure_s4.png`) gated by S4 L1–L3 QA (`28/28 PASS, warn=0`).

---

## 4. Clean 3-Part Repository Layout

```text
.
├── problems/                          # Problem specs & provenance (NO blind/truth data)
│   ├── aim1_wgd_and_dosage/
│   ├── aim2_cre_3d_and_te/
│   ├── aim3_functional_and_crispr/
│   │   ├── README.md                  # Unified 3A+3B scoring formula
│   │   ├── track_3a_single_base_vep/
│   │   └── track_3b_gazing_and_crispr/
│   └── shared_motifs/                 # 320 de-biased pan-angiosperm motifs
├── verifier/                          # Official S3-v9 graders + S4 4-layer figure QA
│   ├── grader_wgd_dating_v4.py / v2.py
│   ├── grader_aim2_s3.py
│   ├── grader_aim3_unified.py         # Unified Aim 3 (3A + 3B) entrypoint
│   ├── grader_aim3_s3.py / grader_aim4_s3.py
│   ├── season3_graders.py             # CLI: --task aim1 | aim2 | aim3
│   ├── figure_contract_validator.py / figure_qa_layers.py / figure_vlm_critic.py
│   └── ast_audit.py / sandbox_runner.py / matching_1to1.py / validate_*_sentinel.py
├── solutions/                         # Champion solvers & model definitions (NO .pt binaries)
│   ├── aim1_wgd_and_dosage/solve.py
│   ├── aim2_cre_3d_and_te/solve.py
│   ├── aim3_functional_and_crispr/{solve.py, solve_track_3a_vep.py, solve_track_3b_crispr.py}
│   └── models/{v9,v10}/
├── contracts/output_contract_s4.json
├── templates/plot_results_s4.py
├── data_generator/                    # S3-v9 dataset construction & upgrade scripts
├── tests/                             # Unit, anti-cheat & S4 contract tests
├── figures/                           # Verified Fig. 1-5 PNGs (5/5 L1-L3 PASS, L4 9.37/10)
└── docs/                              # Multi-omics data catalog & technical reports
```

---

## 5. Verified S4 Summary Figures (`L1–L3 5/5 PASS · L4 9.37/10 ACCEPT`)

![Fig 1 Aim 1](figures/fig1_aim1.png)
![Fig 2 Aim 2](figures/fig2_aim2.png)
![Fig 3 Aim 3A](figures/fig3_aim3.png)
![Fig 4 Aim 3B](figures/fig4_aim4.png)
![Fig 5 Agronomic Sentinels](figures/fig5_agronomic_sentinels.png)

---

## 6. Quickstart

```bash
pip install -r requirements.txt

# Run unified Aim 3 & S4 figure verifier tests
python3 -m pytest tests/test_aim3_unified.py tests/test_s4_unified_contract.py -v

# Unified 3-Aim scoring CLI
python3 verifier/season3_graders.py --task aim1 --script solutions/aim1_wgd_and_dosage/solve.py --split dev
python3 verifier/season3_graders.py --task aim2 --script solutions/aim2_cre_3d_and_te/solve.py --split dev
python3 verifier/season3_graders.py --task aim3 --script solutions/aim3_functional_and_crispr/solve.py --split dev
```

## S4 Research Plan Alignment (6 Core Angiosperm Species)

Opt-in `scoring_version="s4"` alignment across all 6 core angiosperm species (`zea_mays`, `sorghum_bicolor`, `oryza_sativa`, `glycine_max`, `arabidopsis_thaliana`, `solanum_lycopersicum`; keeping `scoring_version="s3"` strictly unchanged as default):

- **S4-1 Aim 1 (`upgrade_aim1_s4_alignment.py`, `test_s4_aim1_alignment.py`)**: 6/6 core species + Populus scRNA metacells (added Sorghum `GSE225118`), 7-species leak-free `evolutionary_priors.parquet` (`has_cnv_prior=1` strictly on Tomato `merged.ont.v1.0.vcf.gz` 238,490 SVs), and downstream co-regulation response inside `P4`.
- **S4-2 Aim 2 (`upgrade_aim2_s4_alignment.py`, `test_s4_aim2_alignment.py`)**: additive `s4_enrichment.parquet` covering histone polarity (5 species), `teM` (Ath + Rice), cell-type/organ ATAC breadth (5 species), Tomato `GSE307325` 5 kb 3D loops & `ITAG4.0` TE, Ensembl R63 SNP purifying depletion, and `P6_s4_mech` scoring (plus TE-spam `_te_quality` deadzone hardening).
- **S4-3 Aim 3 (`upgrade_aim3_s4_alignment.py`, `test_s4_aim3_alignment.py`)**: Track 3A `variants_8kb.parquet` (exact 8,001 bp with central 2,001 bp parity) + build-matched Tier 1 GWAS/SNP/3D single-target safety (`P6_s4_vep`), Track 3B 19 FASTA-verified Hendelman 2021 *Cell* `Sl_WOX9` alleles placed strictly in `private` (`dev ∩ private == ∅`) + `gazing_s4_tier1.parquet` (`P6_s4_linkage`). Maize CNCB GWAS (`B73_RefGenV4` only) is honestly marked `has_gwas_assay=0` on NAM-5.0.
- **S4-4 Single-Gene Explorer & Arena Season S4 (`arena/gene_explorer_builder.py`, `arena/gene_explorer_plotter.py`, `arena/arena_core.py`, `arena/arena_server.py`)**: 6/6 core-species closed-book explorer (`2,069` loci across Arabidopsis `500`, Rice `626` incl. `TAWAWA1`/`APO1`, Maize `520`, Soybean `220`, Tomato `3` [`SlCLV3`/`SlWOX9`/`SlWUS`], and Sorghum `200`) with exact Ensembl GFF3 `focal_gene_len_bp`, Aim 3A signed `↑/↓` direction overlay, intra-30 kb 3D chromatin loop arches, WGD sister-gene switch contours, and S4 L1–L3 QA (`12/12` showcase figures passing with zero overlap/clipping). Arena now supports `--season S4` (`--scoring-version s4`) alongside default `--season S3`.

> Set `PLANT_OHNOLOG_DATA_DIR` to point to locally downloaded public multi-omics archives (`docs/S4_6SPECIES_DATA_ACQUISITION_REPORT.md`). Zero private paths, blind/truth datasets, model weights, or HTML UI files are committed to this repository.

