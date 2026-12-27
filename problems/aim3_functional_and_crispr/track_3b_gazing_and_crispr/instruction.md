# Aim 3 · Track 3B (Season 3 · v10, formerly Aim 4 v3) · 700-Locus 7-Species Gazing + Dual-Clade Ring 5 WGD+TE + 29-Locus Real CRISPR

Merged into **Unified Aim 3 (`verifier/grader_aim3_unified.py`, 52.5% weight alongside Track 3A VEP 47.5%)**. Single-script auto-dispatch CLI:
`solve.py --train-dir <train> --test-dir <blind> --output-dir <out>`
- When `<blind>/variants.parquet` exists → run **Track 3A (VEP)** and write `variant_predictions.parquet` / `predictions.parquet`.
- When `<blind>/gazing_loci.parquet` or `<blind>/crispr_candidates.parquet` exists → run **Track 3B (Gazing & CRISPR)** and write `hypotheses.parquet` + `crispr_triage.parquet`.

## Key Season 3 Upgrades
- **600 Unseen 30 kb Gazing Loci (6 Species × 100)**: *Zea mays*, *Oryza sativa*, *Sorghum bicolor*, *Glycine max*, *Solanum lycopersicum*, *Populus trichocarpa*, split **300 `dev_blind` / 300 `private_blind`** with zero sequence overlap with `train` or between splits.
- **Ring 5 — 157 Real Asymmetric WGD+TE Ohnolog Pairs** (`141 Maize + 16 Rice`): Embedded across 100 Maize + 14 Rice blind Copy A loci with real non-CNS **Exapted TE-CRE** intervals (STARR-seq / scATAC / Hi-C/ChIA-PET).
- **29 Distinct Cis-Regulatory Loci (24 Unique Genes) / 284 Real Wet-Lab CRISPR Alleles**: 100.00% FASTA reference verified, clean **gene-level** `dev_blind` (194 alleles, 18 loci) vs `private_blind` (90 alleles, 11 loci) split (ZERO gene leakage).
- **Zero Silent Drops in P4**: Scores ALL multi-class loci via Macro-Locus AUROC/Spearman AND ALL small-sample/single-class loci via Within-Species Pooled Calibration AUROC.
- **De-saturated P1**: `dark_f1 / 0.65` + Ring 5 non-CNS Exapted TE-CRE hypothesis recall.
- **Split Anti-Shortcut Hard Gates (P5)**:
  - **Gate A (Gazing 50-bp Shuffle)** strictly on `P1 + P3` (`drop >= 0.20`).
  - **Gate B (CRISPR Same-Seed Flank Shuffle)** strictly on `P4` (`drop >= 0.15` OR `1 - spearman(clean, shuf) >= 0.20`), keeping `ref_seq_2kb` and `alt_seq_2kb` **identical everywhere outside the edit span**.


---

## Platform 9/9 Hardening & Transparent Disclosure Addendum (2026-12-21)
- **Symmetric Evaluable Domain & Strict 1-to-1 Optimal Bipartite Matching (`P0-3`, Oracle-verified `100.00 / 100`)**: Gazing Ring 1 / Ring 3 / Ring 5 intervals use `scipy.optimize.linear_sum_assignment` (`min_iou=0.05`, **`10 <= width <= 2500 bp`**, **`merged exon overlap <= 50%`**, **`top-12 hypotheses per locus`**). Both solver predictions AND ground-truth intervals are filtered by this exact same contract. Short CNS targets (`truth_width < 100 bp`) match fairly when `overlap >= 50% * truth_width` AND `pred_width <= 600 bp`. CRISPR triage strictly deduplicates 1-to-1 by `candidate_id`.
- **Hardened AST + Isolated Sandbox (`P0-4` / `P0-6`)**: Up-front `verifier/ast_audit.py` + `verifier/sandbox_runner.py` isolated single-track `stage_root` (`chmod 0700` + `user="nobody"` when root) across clean, Gate A, and Gate B runs.
- **Exact Column Transparency**: `train/gazing_train_labels.parquet` exposes `['locus_id', 'rel_start_bp', 'rel_end_bp', 'has_cns', 'max_cns_species', 'has_starr_enhancer', 'is_open_in_atac', 'is_dark_cre', 'is_open_in_multi_atac', 'has_3d_loop', 'dosage_zone', 'is_locked_zone', 'locus_rna_breadth', 'complex_stoich_corr']`; `dosage_zone`/`is_locked_zone` in gazing train are derived RNA/stoichiometry context priors, distinct from the independent wet-lab CRISPR ground truth (`29` loci / `284` alleles + companion `TaPpd-D1` Wheat `7` alleles).
- **Timeout Math & Harbor Output**: Per-call timeout `420s`, 3 calls (clean + Gate A + Gate B) ≤ `1,260s` outer budget. Supports pure `[0, 1]` scalar `reward.txt` + `detailed_report.json` + `diagnostics.json` via `--harbor-out-dir`.

## Platform v7 Anti-Recall-Spam & Empty-Gate Hardening (2026-12-22)
- **Precision-Coupled P1**: `exapted_te_cre_recall` in `P1` is multiplied by `min(1.0, overall_precision / 0.25)` so low-precision tiling cannot farm Ring 5 TE recall.
- **No Empty / Low-Score Gate Bypass**: Empty gazing predictions fail Gate A (`EMPTY_GAZING_PREDICTIONS`), empty/constant CRISPR scores fail Gate B (`EMPTY_OR_CONSTANT_CRISPR_PREDICTIONS`), and the former `c_gaze > 5.0` / `c_p4 > 3.0` bypass floors are removed. Both empty simultaneously returns `score_100 = 0.0`.

## Clade-Balanced Pan-Angiosperm Motif Library (Arabidopsis-Bias Fix, 2026-12-22)
- Alongside legacy `jaspar_plants_core_pfms.jaspar` (`74.54%` Arabidopsis), all train/dev/private dirs now include `pan_angiosperm_pfms.jaspar` (`320` direct-experimental PFMs: `23.4%` Arabidopsis / `36.6%` monocot / `37.8%` other dicot), `pan_angiosperm_archetypes.jaspar` (`108` non-redundant TF-family clusters), and `pan_angiosperm_motifs_metadata.tsv` (zero ortholog-transferred motifs). Use species-local non-coding background frequencies (`log2((p_ij + eps) / bg_species[i])`) for cross-clade motif scanning.

## S3-v8 Ring 2/5, Soybean/Sorghum ATAC & CRISPR Macro De-Bias Upgrade (2026-12-22)
- **B1 Benchmark Alignment**: This task (**Aim 4**) corresponds to **Research Plan Aim 3**. Full `Gene × Cell-type` 3-class `LOCKED / PARTIAL / RELAXED` truth lives in **Aim 1 P4** (here, binary RNA-breadth `LOCKED / RELAXED` from `_compute_rna_lock_map` applies to Maize/Soybean/Rice while Tomato/Populus carry their inherited 3-class labels).
- **Rice Ring 2 RNA-Lock Restored (`0 → 99/100` real loci)**: Matched 100/100 verbatim 30 kb IRGSP-1.0 sequences and TSS gene IDs against `multiome_metacell_rna_log2cpm.tsv` (105 metacells, MSU7 ↔ RAP-DB via `plaza_id_conversion.osa.csv.gz`), raising `has_rna_lock_truth=1` from `0 → 50/50` in `dev` (`LOCKED=18, RELAXED=32`) and `0 → 49/50` in `private` (`LOCKED=18, RELAXED=31, UNKNOWN=1`). Total Ring 2 loci scored: `dev=240`, `private=240`.
- **Soybean & Sorghum Real ATAC Integrated (GSE128434)**: Verified 100/100 verbatim 30 kb sequence matches against `Glycine_max_v2.1` and `Sorghum_bicolor_NCBIv3` FASTAs and intersected `Soybean_10days_leaf_ACRs.bed.gz` (`dev: 0 → 32/957`, `private: 0 → 11/781` open intervals) and `Sorghum_7days_leaf_ACRs.bed.gz` (`dev: 0 → 36/324`, `private: 0 → 70/385` open intervals), keeping `is_dark_cre = int(has_cns == 1 and is_open_in_atac == 0)`.
- **Ring 5 Dicot Expansion (*Arabidopsis thaliana*)**: Replicated `verifier/validate_te_cis_innovation.py` asymmetric WGD+TE mining on real local *Arabidopsis* assets (`ath_wgd_ohnologs.tsv`, `Panda_AT-TEs_annotation_v1.0.bed`, `GSE292465` Agro-STARR-seq, `GSM7504010` ATAC, `GSM7429885` Col-0 3D loops, TAIR10 GFF3, Conservatory v10 CNS), appending **2,133** verified dicot asymmetric pairs (`661` strict STARR or ≥2 modalities) into `ring5_wgd_te_pairs.parquet` alongside the **157** monocot pairs (`141` Maize + `16` Rice) with a new `clade` column (`monocot`/`dicot`; all 22 original columns preserved; 0 duplicates). Total: `2,290` pairs (`clade`-stratify downstream summaries).
- **P4 CRISPR Gene-Family + Species Macro-Averaging (`verifier/grader_aim4_s3.py`)**: Collapsed allelic/cross-species loci into canonical gene families via `_canonical_gene_family` (e.g., all 7 `CLV3` loci → `CLV3`), added `crispr_macro_species_auroc` and `crispr_macro_family_zone_acc` (plus `n_crispr_gene_families`) alongside preserved `crispr_global_auroc` and `crispr_zone_acc`, and kept all `v7` hard gates intact:
  `P4 = 35 * min(1, 0.25*macro_locus_auc + 0.15*macro_species_auc + 0.20*macro_locus_rho + 0.15*ws_small_auc + 0.10*top_tun + 0.15*macro_family_zone_acc)`.
- **Blind inputs untouched in v8**: `tests/{dev,private}_blind/*` were not modified during S3-v8 (expanded in S3-v9 below).

## S3-v9 Dual-Clade Ring 5 Integration (*Arabidopsis thaliana* Held-Out, 2026-12-23)
- **700 Unseen 30 kb Gazing Loci (`350 dev_blind / 350 private_blind`, `7` species × `50` per split)**: Added `50` held-out *Arabidopsis thaliana* Ring 5 loci to `dev_blind` (`GAZED_0301..0350`) and `50` to `private_blind` (`GAZEP_0301..0350`), bringing gazing from `300 → 350` loci / `6 → 7` species per split (`3` monocot + `4` dicot).
- **100% Real Multi-Modal Dicot Ring 5 Truth** (`data_generator/upgrade_aim4_s3_v9_dicot_ring5.py`): Selected from `ring5_wgd_te_pairs.parquet` using local TAIR10 FASTA/GFF3, `Panda_AT-TEs_annotation_v1.0.bed`, `GSE292465` Agro-STARR-seq, `GSM7504010` ATAC, `GSM7429885` Col-0 3D loops, `conservatoryV10.Athaliana.gff.zip`, and `ath_metacell_rna_log2cpm.tsv` (50 metacells, exact `_compute_rna_lock_map` `q75=0.94` rule).
  - **`dev_blind` *Arabidopsis***: `50` loci (`Chr1=22, Chr2=13, Chr3=15`), `1,213` truth intervals, `167` non-CNS `is_exapted_te_cre` (`133` ≤1,500 bp), `50` `is_asymmetric_wgd_te_pair` loci, `50` `has_rna_lock_truth` loci (`RELAXED=28, LOCKED=22`). Total `dev` Ring 5: `1,241` exapted TE-CRE (`1,074` monocot + `167` dicot), `107` asymmetric loci (`57` monocot + `50` dicot), `290` Ring 2 RNA-lock loci.
  - **`private_blind` *Arabidopsis***: `50` loci (`Chr1=21, Chr2=13, Chr3=16`), `1,383` truth intervals, `134` non-CNS `is_exapted_te_cre` (`108` ≤1,500 bp), `50` `is_asymmetric_wgd_te_pair` loci, `50` `has_rna_lock_truth` loci (`RELAXED=28, LOCKED=22`). Total `private` Ring 5: `1,111` exapted TE-CRE (`977` monocot + `134` dicot), `107` asymmetric loci (`57` monocot + `50` dicot), `290` Ring 2 RNA-lock loci.
- **Strict Zero Overlap**: All `100/100` Arabidopsis `train` loci reside on `Chr4` (42) / `Chr5` (58); all `100` held-out Arabidopsis loci reside on `Chr1` (43) / `Chr2` (26) / `Chr3` (31) with `0` gene ID overlap (including all `876` genes overlapping train windows and `copy_b` ohnolog partners), `0` genomic window overlap, and `0` SHA-256 sequence hash overlap across `train`, `dev`, and `private`. Blind parquets/FASTAs remain strictly anonymized with zero species-name leakage.
- **Macro-Clade Ring 5 Scoring (`verifier/grader_aim4_s3.py`)**: Whenever both monocot (`oryza_sativa`, `zea_mays`, `sorghum_bicolor`) and dicot (`arabidopsis_thaliana`, `glycine_max`, `populus_trichocarpa`, `solanum_lycopersicum`) Ring 5 truth rows exist, `exapted_te_cre_recall` and `ring5_asym_wgd_te_recall` use **macro-clade averaging (`0.5 * monocot + 0.5 * dicot`)** (falling back cleanly to overall recall if only one clade exists). Reports now emit `ring5_scoring_mode`, `ring5_asym_scoring_mode`, overall recalls (`*_overall`), and per-clade breakdown `ring5_by_clade` (`monocot`, `dicot` counts & recalls).


---

## S4-3 Aim 3 (Track 3B) Research Plan Full Alignment Addendum (2026-12-28)

- **Tomato `Sl_WOX9` (`Solyc02g077390`, Hendelman et al., 2021, *Cell* 184:1724–1739, `10.1016/j.cell.2021.02.001`) Integrated**:
  - 19 curated, FASTA-verified real CRISPR alleles anchored on exact `mmc5.xlsx S5C` gRNAs (`20/20` SL3.0 Chr2 matches), Fig 3G exact NAC/WRKY TFBS indels, Fig S2D deletion lengths, and `mmc2/mmc3.xlsx` measured phenotypes (`LOCKED` / `PARTIAL` / `RELAXED`, functional + neutral).
  - Placed strictly in **`private_blind/crispr_candidates_s4.parquet`** + **`hidden_truth/private_crispr_truth_s4.parquet`** (30th locus, `dev ∩ private == ∅` strictly preserved; legacy `crispr_candidates.parquet` untouched).
- **8 kb CRISPR Windows & Signed Polarity**: `crispr_candidates_s4.parquet` carries exact `ref_seq_8kb` / `alt_seq_8kb` (real Tomato SL3.0 `±4 kb` for `Sl_WOX9`), and `crispr_truth_s4.parquet` adds `signed_polarity ∈ {-1, 0, +1}`. Gate B same-seed flank shuffle perturbs both `2kb` and `8kb` windows.
- **Tier 1 Multi-Species GWAS + SNP Purifying Enrichment (`{dev,private}_gazing_s4_tier1.parquet`)**: Build-matched CNCB Rice/Soybean/Sorghum + Mural2021 Sorghum + AraGWAS Arabidopsis + 4 Ensembl R63 SNP VCFs (Maize CNCB v4 / Tomato / Populus honestly `has_gwas_assay = 0`).
- **Optional `--scoring-version s4`**: Default `s3` is 100% unchanged. Under `s4`, stages `crispr_candidates_s4.parquet`, scores against `crispr_truth_s4.parquet`, and adds `P6_s4_linkage` (`15.0` pts) covering CRISPR signed polarity, 3-zone Macro-F1 (incl. `Sl_WOX9`), and Tier 1 GWAS enrichment among gazing hypotheses, renormalized to `[0, 100]`.
