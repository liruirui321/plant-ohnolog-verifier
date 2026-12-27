# Upstream Plant WGD Event Dating & Phylogenetic Placement (`plant-wgd-event-dating-v4` · Season 3)

## 1. Benchmark Architecture (28 Real Ensembl Plants R63 Genomes + 3 Fragmented Draft Stress Tests)

- **`environment/data/train_public/` (3 species, identical to v2/v3)**:
  - *Oryza sativa*, *Arabidopsis thaliana*, *Vitis vinifera*
- **`tests/dev_blind/` (12 species — strictly anonymized as `sp_01 .. sp_12` by `verifier/grader_wgd_dating_v4.py`)**:
  - 6 clades spanning Poaceae, Fabaceae, Asterids, Brassicaceae, Rosaceae, Cucurbitaceae, and slow woody clocks (including 5 zero-lineage-specific-WGD negative controls).
- **`tests/private_blind/` (13 sealed species)**:
  - Non-seed land plant (*Physcomitrium patens*), basal angiosperms (*Amborella trichopoda*, *Nymphaea colorata*), non-grass monocots (*Musa acuminata*, *Ananas comosus*), paleodecaploid/nested woody (*Gossypium raimondii*, *Malus domestica*, *Eucalyptus grandis*), and gold-standard zero-WGD controls (*Theobroma cacao*, *Citrus clementina*, *Beta vulgaris*, *Hordeum vulgare*, *Setaria italica*).
- **`tests/fragmented_stress/` (3 draft-assembly stress tests, `N50 ≈ 500 kb`)**:
  - Deterministic ~500 kb scaffold splits of 1 young WGD positive (`frag_wgd_pos`), 1 slow-clock woody (`frag_slow_woody`), and 1 zero-WGD negative control (`frag_zero_wgd`).

## 2. Season 3 Scoring Formula (Worst-Clade CVaR-25% + Hard Topology Penalties)

```
score_100 = max(0.0, 0.70 * macro_clade_mean + 0.30 * worst_25pct_mean - 8.0 * n_severe_flagged_species)
```

where `severe_flagged_species` counts any test case emitting `TOPOLOGY_INVERSION*` or `FALSE_LINEAGE_SPECIFIC_WGD`.

## 3. CLI Evaluation

```bash
/usr/bin/python3 verifier/grader_wgd_dating_v4.py --script <solve.py> --split dev|private|both --timeout 120
```


---

## Platform 9/9 Hardening & Transparent Disclosure Addendum (2026-12-21)
- **Hardened Static AST & Isolated Sandbox**: Solver execution is gated up front by hardened `verifier/ast_audit.py` (blocks network/FFI/dynamic exec/path traversal/truth literals; allows legitimate `--train-dir` enumeration).
- **CVaR-25% + Severe Topology Penalty**: `0.70 × macro_clade_mean + 0.30 × worst_25pct_mean − 8.0 × n_severe_flagged_species`.
- **Agronomic WGD Sentinel Companion**: 49 canonical crop families / 120 Ensembl R63 genes / 84 pairs across Maize, Soybean, *Brassica rapa*, and Hexaploid Wheat (`Triticum aestivum` IWGSC R63, `104,886` genes) available in `tasks/agronomic-wgd-sentinel-panel/aim1/`.
- **Timeout Math & Harbor Output**: Default `timeout_per_species=300s`, Arena outer budget `3,600s` (`12 × 300s = 3,600s`). Supports pure `[0, 1]` scalar `reward.txt` + `detailed_report.json` + `diagnostics.json` via `--harbor-out-dir`.

---

## S3-v8 B1 Research Plan Alignment Addendum (2026-12-22)

- **PanPlant Multi-Clade Complex De-Biasing (Task 1)**:
  - Extends `in_protein_complex` transfer on non-seed and basal angiosperm lineages (*Physcomitrium patens*, *Amborella trichopoda*, *Nymphaea colorata*) to **5 real PanPlant reference proteomes**: `selml` (*Selaginella moellendorffii* v1.0) + `arath` + `orysj` + `sollc` + `soybn` (*Glycine max* v2.1), using clade-adaptive DIAMOND sensitivity (`pident >= 35.0%`, `evalue <= 1e-10`). Before/after counts are recorded in `provenance_manifest.json`.
- **6-Species `Gene × Cell-type` `LOCKED / PARTIAL / RELAXED` 3-Class Task inside Aim 1 `P4` (Task 2)**:
  - **Public Train (`environment/data/train_public/{arabidopsis_thaliana,oryza_sativa}/`)**:
    - `scrna_metacells.parquet` (`['gene_id', 'MC00'..'MC49']`, exact hashed IDs, anonymized metacell columns)
    - `complex_prior.parquet` (`['gene_id', 'partner_gene_id', 'cluster_id']`, expression-independent PanPlant hetero-subunit partner graph)
    - `cell_dosage_train_labels.parquet` (`['gene_id', 'metacell_id', 'dosage_zone', 'in_complex', 'partner_active_frac', 'sister_coexpr_active', 'gene_expr_breadth']`)
  - **Dev-Blind (`tests/dev_blind/{zea_mays,glycine_max,solanum_lycopersicum,populus_trichocarpa}/`)**:
    - Same anonymized `scrna_metacells.parquet` and expression-independent `complex_prior.parquet`. Ground-truth `cell_dosage_truth.parquet` resides solely in `tests/dev_hidden_truth/{sp}/`.
  - **Optional Solver Output**: `cell_dosage_predictions.parquet` (`['gene_id', 'metacell_id', 'pred_zone', 'prob_locked', 'prob_partial', 'prob_relaxed']`).
  - **Backward-Compatible `P4` Scoring (15 pts)**:
    - When `cell_dosage_truth.parquet` exists (4 scRNA dev species):
      - With `is_complex_masked` column present (S3-v9):
        - `cell_3class_score = clip(0.45 * max(0, (macro_f1 - 0.33) / 0.45) + 0.35 * max(0, (unannotated_complex_macro_f1 - 0.33) / 0.45) + 0.20 * max(0, (within_breadth_locked_vs_relaxed_auroc - 0.50) / 0.40), 0, 1)`
      - Legacy fallback when `is_complex_masked` is absent:
        - `cell_3class_score = clip(0.65 * max(0, (macro_f1 - 0.33) / 0.45) + 0.35 * max(0, (within_breadth_locked_vs_relaxed_auroc - 0.50) / 0.40), 0, 1)`
      - `P4 = 0.40 * ssd_aic_score + 0.30 * gene_dosage_score + 0.30 * cell_3class_score`
      - Legacy solvers omitting `cell_dosage_predictions.parquet` receive `cell_3class_score = 0.0` (smooth degradation of at most 4.5 pts on the 4 scRNA dev species; zero crashes).
    - Constant predictions and metacell-column-shuffle-invariant shortcuts are explicitly penalized.
    - All 22 non-scRNA species + 3 fragmented stress tests retain `P4 = 0.50 * ssd_aic_score + 0.50 * gene_dosage_score`.

---

## S3-v9 Unannotated-Complex 3-Class Hardening Addendum (2026-12-23)

- **50% Unannotated-Complex Masking on Dev-Blind (`data_generator/upgrade_aim1_s3_v9_hardening.py`)**:
  - Deterministically masks out **50% of unique `cluster_id` protein complexes** (per-species seed `202612`) in `tests/dev_blind/{zea_mays,glycine_max,solanum_lycopersicum,populus_trichocarpa}/complex_prior.parquet` so half of true complexes are unannotated at blind test time.
  - **`environment/data/train_public/` is strictly unmasked.**
  - Adds `is_complex_masked` (`int8`, `0`/`1`) to `tests/dev_hidden_truth/{sp}/cell_dosage_truth.parquet` (`1` = `gene_id` belongs to at least one masked `cluster_id`, checking both `gene_id` and `partner_gene_id` of the original unmasked `complex_prior.parquet`).
  - Per-species masking counts and before/after naive-baseline scores are recorded in `provenance_manifest.json` under `s3_v9_unannotated_complex_hardening`.
- **`unannotated_complex_macro_f1` & Updated `cell_3class_score` (`0.45 / 0.35 / 0.20`)**:
  - Evaluated on all `is_complex_masked == 1` rows combined with a deterministic stratified subset (`seed=202612`) of non-complex (`in_complex == 0 & is_complex_masked == 0`) rows matched to the masked count so all three classes (`LOCKED`, `PARTIAL`, `RELAXED`) remain well-represented.
  - Emitted as `unannotated_complex_macro_f1` in both `_score_cell_dosage_3class`, `grade_single_species_wgd_v2`, and the anonymized dev report from `grader_wgd_dating_v4.py`.
  - Pure `complex_prior.parquet` lookup thresholds can no longer achieve near-perfect scores on unannotated complexes; solvers must generalize using single-cell metacell expression / co-expression patterns.
  - Full backward compatibility is retained when `is_complex_masked` is absent from `cell_dosage_truth.parquet`.


---

## S3-v11 CODEML (GY94 + F3x4) Unsaturated Ks Truth Upgrade (2026-12-25)

- **Replaced NG86 saturation cap (`ps <= 0.74 -> Ks = 3.2381`)** across all 28 Ensembl Plants R63 species, 3 fragmented stress tests, and hexaploid wheat (`416,362` total anchor pairs; legacy `3.2381` pile-up reduced from **`54,845`** to **`136`**).
- **Method**: Empirical per-species `F3x4` codon-position base frequencies + pooled low-$K_S$ empirical `κ` + spectral `GY94 + F3x4` codon maximum-likelihood model (`arena/ks_yn00.py::GY94F3x4Model`, exact PAML `dS = (t · r_syn) / (3 · prop_S)`, validated against `scipy.linalg.expm` at `r = 0.995`, `med_err = 0.057`).
- **Traceability**: Original NG86 values remain preserved in `ks_ng86`; `ks` and `block_median_ks` now reflect `GY94+F3x4` (`ks_method = "GY94+F3x4"`).
- **Literature Reference Alignment**: Added `Brassicaceae_beta` (`60–90 Mya`, secondary event) to `species_tree_calibrations.json` public reference events for *Arabidopsis thaliana*.


---

## S4-1 Aim 1 Research Plan Full Alignment Addendum (2026-12-28)

- **6/6 Core Research Plan Species scRNA Coverage (+ *Populus* = 7 total)**:
  - Adds **Sorghum bicolor** (`sorghum_bicolor`, Dev-Blind, pre-WGD grass baseline) with real 50-metacell scRNA from Guillotin et al. (2023, *Nature*, `GSE225118`; 13,299 Sorghum cells, 19 clusters → 50 `MC00..MC49` `log2(1+CPM)` metacells), PanPlant `complex_prior.parquet` (50% S3-v9 unannotated-complex masked, `seed=202612`), and `cell_dosage_truth.parquet` (with `int8` `is_complex_masked`).
  - Public train stays 2 species (*A. thaliana*, *O. sativa*); Dev-Blind now spans 5 scRNA species (*Z. mays*, *S. bicolor*, *G. max*, *S. lycopersicum*, *P. trichocarpa*).
- **Leak-Free, Expression-Independent `evolutionary_priors.parquet` (All 7 scRNA Species)**:
  - Schema: `['gene_id', 'phylostratum_tier', 'has_cnv_prior', 'cnv_sv_count', 'is_cnv_desert']` (100% aligned to `genes.parquet`, zero truth/expression inputs).
  - `phylostratum_tier` (`int8`, `0..4`): `0` = ancient land plant (*P. patens*/*S. moellendorffii*), `1` = basal angiosperm (*A. trichopoda*/*N. colorata*), `2` = cross-clade angiosperm, `3` = within-clade conserved, `4` = lineage-specific.
  - Honest CNV missingness: `has_cnv_prior = 1` **only** for *S. lycopersicum* (Alonge et al. 2020 *Cell* 100-Tomato ONT merged SV VCF, `genes`/`5utr_1k..2k`/`3utr_1k..2k`); all other 6 species encode `has_cnv_prior = 0`, `cnv_sv_count = NaN`, `is_cnv_desert = -1` (never fabricated from Rice Gramene genetic markers).
- **Optional `--scoring-version s4` Downstream Co-Regulation Response (`verifier/grader_wgd_dating_v4.py`)**:
  - Default remains `scoring_version="s3"` (100% backward-compatible: `P4 = 0.40 * ssd_aic + 0.30 * gene_dosage + 0.30 * cell_3class`).
  - Under `--scoring-version s4`, `P4` adds a calibrated `downstream_coreg_score` (single-cell top-10 co-expression tightening gap ratio + within-breadth `LOCKED`-vs-`RELAXED` AUROC alignment + ancient phylostratum enrichment gap ratio): `P4 = 0.35 * ssd_aic + 0.25 * gene_dosage + 0.25 * cell_3class + 0.15 * downstream_coreg_score` (Oracle = `1.0000`, constant/inverted = `0.0000`).
