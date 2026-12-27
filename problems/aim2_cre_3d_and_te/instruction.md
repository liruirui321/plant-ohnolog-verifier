# Aim 2 v6 (Season 3 · 100% Closed-Book Plant CRE, 3D Loop & TE-CRE Discovery)

## Scientific Context & Goal
Many key yield and architectural traits in modern crops are governed by genes retained from ancient whole-genome duplication (WGD) events. Because ancient WGD sister copies (e.g., 70 Mya grass ρ-WGD) diverge heavily in raw 20-mer sequence (~25% similarity, close to random), naive k-mer alignment fails cross-species transfer; true cis-regulatory discovery must leverage **micro-conserved TFBS/CNS grammar, coding-exon-edge geometry, exapted transposable element (TE-CRE) syntax, and long-range DNA sequence models**.

## 100% Closed-Book Input Schema (`--test-dir`)
Blind test directories contain **pure sequence + static genome structure ONLY** (zero loops, zero ATAC/multi-ATAC, zero epigenome BigWigs, zero activity labels):
- `loci.parquet`: `['locus_id', 'gene_id', 'chrom', 'strand', 'locus_len_bp', 'tss_rel_bp', 'is_wgd_ohnolog', 'in_protein_complex']`
- `locus_sequences.fa`: 30,000 bp continuous DNA (`TSS ± 15 kb`)
- `locus_exons.parquet`: `['locus_id', 'rel_start_bp', 'rel_end_bp']` (coding exclusion mask)
- `ohnolog_sister_map.parquet`: `['locus_id', 'gene_id', 'sister_gene_id', 'sister_locus_id', 'sister_strand']` + `ohnolog_sister_sequences.fa`
- `locus_te_intervals.parquet`: `['locus_id', 'rel_start_bp', 'rel_end_bp', 'te_class']` (sequence coordinates & TE class only; zero activity labels)
- `jaspar_plants_core_pfms.jaspar`: legacy plant TF core motif library (JASPAR 2024, 784 valid PFMs, `74.54%` *A. thaliana*; retained for backward compatibility)
- `pan_angiosperm_pfms.jaspar`: clade-balanced, 100% direct-experimental plant TF motif library (`320` PFMs: `23.4%` Arabidopsis, `36.6%` monocot, `37.8%` other dicot)
- `pan_angiosperm_archetypes.jaspar`: non-redundant TF-family archetype clusters (`108` clusters, `max_pairwise_sim=0.7998`)
- `pan_angiosperm_motifs_metadata.tsv`: per-motif metadata (species, clade, TF family, assay, `cluster_id`, `motif_gc`)

## Transparent Training Schema Disclosure (`--train-dir`)
`train_public/` (Arabidopsis, Rice, Sorghum, Soybean) includes wet-lab annotations **strictly for training**. Specifically, `train_cre_labels.parquet` (18 columns for Arabidopsis/Rice/Soybean; 10 columns for Sorghum) contains:
- **Independent wet-lab / comparative assay truth columns**: `has_cns`, `max_cns_species`, `has_starr_enhancer`, `is_open_in_atac`, `is_dark_cre`, `is_open_in_multi_atac`, `has_3d_loop`, `locus_rna_breadth`, `complex_stoich_corr`.
- **Derived composite evolutionary/constraint indices (NOT independent wet-lab labels)**: `cre_pleiotropy_score`, `cre_loop_hub_score`, `cre_purifying_score`, `cre_constraint_4d`, and quantile-binned `dosage_zone` / `is_locked_zone` (derived from `cre_constraint_4d` within species).
- **Train vs Blind Assay Coverage Difference**: Within `train_public/`, **Arabidopsis (`711/3,513` STARR-seq positives) and Rice (`767/1,972` STARR-seq positives)** include STARR-seq, multi-tissue ATAC, 3D loops, and TE annotations, whereas **Soybean (`0/2,886` STARR) and Sorghum (`0/2,121` STARR)** provide **CNS + leaf ATAC only**. Do NOT assume uniform assay availability across splits: blind evaluation uses an explicit per-species `SPECIES_ASSAY_MATRIX` (below) with zero dynamic `has_any_starr` switching.

### `train_public/` Sister Ohnolog Coverage (S3-v9 · 4/4 Populated)
All 4/4 training species now include non-empty `ohnolog_sister_map.parquet` + `30,000 bp` forward-strand `TSS ± 15 kb` `ohnolog_sister_sequences.fa` (`02_aim2_cre_discovery/data/train_public` symlinks to the same canonical directory):

| Species | Loci | CNS | STARR-seq | Single ATAC | Multi-Tissue ATAC | 3D Loops | TE Annotation | Sister Ohnologs (`before -> after`) |
| --- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | --- |
| `arabidopsis_thaliana` | 500 | Yes | Yes (`711`) | Yes | Yes | Yes | Yes | `440 -> 440` pairs (389/500 loci, 437 FASTA) |
| `oryza_sativa` | 600 | Yes | Yes (`767`) | Yes | Yes | Yes | Yes | `490 -> 490` pairs (432/600 loci, 483 FASTA) |
| `glycine_max` | 200 | Yes | No (`0`) | Yes (leaf) | No | No | No | `0 -> 503` pairs (164/200 loci, 502 FASTA) |
| `sorghum_bicolor` | 200 | Yes | No (`0`) | Yes (leaf) | No | No | No | `0 -> 67` pairs (53/200 loci, 67 FASTA) |

## Scope Alignment (B1)
- This benchmark (**Aim 2 v6 · Season 3**) corresponds strictly to **Research Plan Aim 2A**: 100% closed-book pure-DNA cis-regulatory element (CRE), 3D loop-associated enhancer, and exapted TE-CRE discovery.
- `Gene × Cell-type` 3-class dosage classification (`LOCKED` / `PARTIAL` / `RELAXED`) lives in **Aim 1 P4**, not in Aim 2A.

## Dataset Scale, Split Architecture & Transparent Assay Coverage Matrix
- `dev_blind` (strictly anonymized): `monocot_dev_A` (500 loci), `monocot_dev_B` (500 loci), `dicot_dev_A` (400 loci).
- `private_blind` (sealed holdouts): Sorghum (300), Tomato (300), Populus (300).

| Key | Split | Loci | CNS | STARR-seq | Single ATAC | Multi-Tissue ATAC | 3D Loops (`TSS±2kb`) | TE Annotation | Sister Ohnologs (`before -> after`) |
| --- | --- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | --- |
| `monocot_dev_A` | `dev_blind` | 500 | Yes | Yes | Yes | Yes | Yes | Yes (RM) | `495 -> 495` pairs (421/500 loci, 488 FASTA) |
| `monocot_dev_B` | `dev_blind` | 500 | Yes | Yes | Yes | Yes (scATAC) | No | Yes (EDTA) | `0 -> 261` pairs (211/500 loci, 260 FASTA) |
| `dicot_dev_A` | `dev_blind` | 400 | Yes | Yes | Yes | Yes | Yes | Yes (Panda) | `339 -> 339` pairs (298/400 loci, 339 FASTA) |
| `sorghum_bicolor` | `private_blind` | 300 | Yes | No | Yes (leaf) | No | No | No | `0 -> 57` pairs (49/300 loci, 57 FASTA) |
| `solanum_lycopersicum` | `private_blind` | 300 | Yes | No | No | No | No | No | `0 -> 59` pairs (51/300 loci, 59 FASTA) |
| `populus_trichocarpa` | `private_blind` | 300 | Yes | No | Yes (leaf) | No | No | No | `0 -> 397` pairs (220/300 loci, 392 FASTA) |

- **Honest Assay Disclosure**: Tomato (`solanum_lycopersicum`) private holdout is **CNS-only**; Sorghum and Populus private holdouts are **CNS + leaf ATAC only**; Maize (`monocot_dev_B`) lacks 3D loops. Missing assays are never fabricated or imputed.
- **Sister Ohnolog Sequence Convention (v8)**: All 6 blind species now ship real, anonymized (`GENE_`/`SISTER_` SHA-256 salted) WGD sister ohnolog pairs in `ohnolog_sister_map.parquet` and `ohnolog_sister_sequences.fa` (`30,000 bp` forward-strand genomic window `TSS ± 15 kb`, matching `locus_sequences.fa`; orient `-` strand sisters using `sister_strand`). Populus sister sequences are extracted from `Pop_tri_v4` via Entrez bridge from `Pop_tri_v3` `gene-LOC*` locus IDs. Note that `is_wgd_ohnolog=1` in unseen species denotes the candidate pool flag from `build_aim2_s3_closed_book.py`, whereas `ohnolog_sister_map.parquet` contains strictly verified WGD anchor pairs only.

## Evaluation & Platform 9/9 Anti-Cheat Standards
- **Symmetric Evaluable Domain & Strict 1-to-1 Optimal Bipartite Matching (`scipy.optimize.linear_sum_assignment`)** per locus (`min_iou=0.05`, **`10 <= width <= 2500 bp`**, **`merged exon overlap <= 50%`**). Both solver predictions AND ground-truth CREs are filtered by this exact same contract, eliminating asymmetric rejection of short CNSs and UTR-edge enhancers. For short CNS targets (`truth_width < 100 bp`), a 1-to-1 edge is also accepted when `overlap >= 50% * truth_width` AND `pred_width <= 600 bp`. Wide window tiling and duplicate predictions are strictly defeated.
- **Scoring (100 pts, Oracle-verified `100.00 / 100`)**: `P1 (25)` Macro-Clade 1-to-1 CRE F1 & precision-coupled Dark-CRE recall · `P2 (20)` Unseen-Species Zero-Shot (`F1` + `bp_f1`) · `P3 (20)` Closed-Book 1-to-1 Distal 3D Loop-CRE Recall gated by distal precision (`0.65 * loop_cre_recall / 0.70 * min(1, distal_prec / 0.20) + 0.35 * tss_loop_cre_recall / 0.70 * min(1, distal_prec / 0.20)`; reports union-corrected `loop_fe` as diagnostic) · `P4 (20)` Cross-Species Exapted TE-CRE vs Silent Dead TE (`te_lift` & recall strictly aligned with evaluable `true_cres`, excluding ambiguous non-CRE broad-ATAC rows and conflicting annotations) · `P5 (15 + Dual-Clade Hard Gate)`.
- **Dual-Clade P5 Gate & S3-v9 Specificity F1 Gain**: BOTH Monocot and Dicot 50-bp FASTA shuffle probes must satisfy `sensitivity >= 0.20` AND true 1-to-1 F1 drop (`shuf_f1_drop_rel >= 0.20` OR `shuf_f1_drop_abs >= 0.03` whenever `clean_subset_f1 > 0`), else `gate_failed=True` (`×0.25`) and `P5 = 0.0`. When the dual gate passes, `P5` measures **true sequence-specificity F1 gain** rather than raw bin-churn sensitivity:
  - `spec_gain(probe) = 0.50 * min(1.0, max(0.0, shuf_f1_drop_rel) / 0.50) + 0.50 * min(1.0, max(0.0, shuf_f1_drop_abs) / 0.10)`
  - `P5 = 0.0 if gate_failed else round(15.0 * min(monocot_spec_gain, dicot_spec_gain), 2)`
  - Reports emit `monocot_spec_gain` & `dicot_spec_gain` inside `shuffle_gate`, plus explicit `gate_failure_reasons` (`list[str]`) and `zero_score_reason` (`str | None`) whenever `gate_failed` or `score_100 == 0.0` (including AST/runtime early returns).
- **Explicit Per-Species Assay Matrix**: Blind grading uses the explicit `SPECIES_ASSAY_MATRIX` (matching the table above and `provenance_manifest.json`) rather than implicit `has_any_starr` or dynamic assay switching. Empty predictions or `>50%` schema-rejected intervals fail immediately with `score_100 = 0.0`.
- **Platform v7 Anti-Recall-Spam Hardening (2026-12-22)**: `_cre_quality` couples `dark_recall` with global 1-to-1 precision (`dark_recall / 0.80 * min(1.0, precision / 0.20)`), and `_zeroshot_quality` uses pure F1-type scoring (`0.70 * min(1.0, f1 / 0.45) + 0.30 * min(1.0, bp_f1 / 0.35)`). Sister ohnolog FASTA tracks reflect ancient/diverged WGD copies (sparse 12-mer exact matches across grasses/dicots) and should be treated as weak comparative context rather than high-identity basewise alignment.
- **Sandbox & Timeout Math**: Executed inside an isolated single-track `stage_root` (`verifier/sandbox_runner.py`, `chmod 0700` + `user="nobody"` when root) + hardened static `ast_audit.py`. Per-call timeout `420s`, verifier outer budget `>= 2,520s` (5 calls max: 3 species + 2 shuffle probes). Harbor outputs write pure `[0, 1]` scalar `reward.txt` + `detailed_report.json` + `diagnostics.json`.

## Clade-Balanced Pan-Angiosperm Motif Library (Arabidopsis-Bias Fix, 2026-12-22)
- Legacy `jaspar_plants_core_pfms.jaspar` (JASPAR 2024, 784 valid PFMs) is **retained for backward compatibility**, but is heavily Arabidopsis-biased (`74.54%` *A. thaliana*, only `14.1%` monocot).
- Prefer the newly deployed **100% direct-experimental, clade-balanced** libraries (ZERO ortholog-transferred motifs):
  - `pan_angiosperm_pfms.jaspar` (`320` PFMs: **`23.4%` Arabidopsis, `36.6%` monocot, `37.8%` other dicot**; Maize 72, Soybean 39, Tomato 34, Rice 30, Wheat 13)
  - `pan_angiosperm_archetypes.jaspar` (`108` non-redundant TF-family archetype clusters, `max_pairwise_sim=0.7998`)
  - `pan_angiosperm_motifs_metadata.tsv` (full species, clade, TF family, assay, `cluster_id`, and `motif_gc`)
- **Recommended GC-background calibration**: compute PWM log-odds against each target species' local non-coding base frequency (`log2((p_ij + eps) / bg_species[i])`), reducing *Arabidopsis*→*Oryza* cross-clade drift by `23.3%` (`1.63 → 1.25 bits`).


---

## S3-v11 Strict Literature-Aligned TE-CRE Exaptation Addendum (2026-12-25)

- Tightened `is_exapted_active` in Aim 2 P4 TE-CRE evaluation from the overly broad OR rule to the stringent dual-evidence criterion: **`has_starr == 1` OR `(has_multi_atac == 1 AND has_active_loop == 1)`** (legacy labels preserved in `is_exapted_active_legacy_or`).
- Post-upgrade active non-CNS TE-CRE rates align closely with published plant transposon exaptation literature:
  - `monocot_dev_A` (Rice): `67.8%` → **`11.0%`** (`1,477` active / `11,930` silent)
  - `dicot_dev_A` (Arabidopsis): `50.0%` → **`25.8%`** (`285` active / `894` silent)
  - `monocot_dev_B` (Maize): `30.9%` → **`25.4%`** (`2,711` active / `7,955` silent)


---

## S4-2 Aim 2 Research Plan Full Alignment Addendum (2026-12-28)

- **100% Closed-Book Blind Inputs Preserved**: zero modifications to `dev_blind/` or `private_blind/` files, and zero changes to legacy `*_truth.parquet`, `*_tss_loops.parquet`, or `*_te_truth.parquet`.
- **Additive Training & Evaluation Enrichment (`train_cre_s4_enrichment.parquet` & `hidden_truth/<key>_s4_enrichment.parquet`)**:
  1. **CRE Polarity & DNA Methylation (`teM`)**: `ENHANCER` / `SILENCER_BRAKE` / `POISED_BIVALENT` / `NEUTRAL` across **5 histone-covered species** (Arabidopsis, Rice, Maize narrowPeaks, Sorghum `GSM3674689/91`, Soybean `GSM3674641/43`); `is_tem_methylated` (`CG/CHG/CHH`) on Arabidopsis & Rice; honestly `UNKNOWN`/`-1`/`NaN` for Tomato (build-mismatched SL5.0 BigWig excluded) and Populus.
  2. **`CRE × Cell-Type` Pleiotropy & Host Aim 1 Dosage Bridge**: real cell-type/organ accessibility breadth (`GSE155304` Ath sNucATAC, Rice multi-ATAC, `GSE273478` Maize 34-ct scATAC, `GSE270392` Soybean 6-organ scATAC, Tomato leaf + meristem ATAC) + `host_gene_locked_frac` / `host_dosage_zone` bridged from Aim 1.
  3. **Explicit Structural Mechanisms**: `is_cns`, `has_3d_loop_s4`, `is_multi_gene_hub` (including **Tomato `GSE307325` 5 kb FitHiC loops**), and `has_te_s4` / `te_class_s4` (including **Tomato `ITAG4.0` RepeatModeler**).
  4. **Population Purifying Selection**: real Ensembl R63 SNP density & `purifying_depletion_ratio` across **4 VCF species** (Arabidopsis, Rice, Maize, Sorghum); `has_daf = 0` honestly where site VCFs lack allele frequencies.
  5. **Dual-Copy Cis-Evolution 3-Way Class**: `CONSERVED` / `SUBFUNCTIONALIZED` / `NEOFUNCTIONALIZED` (from exact 9-mer conservation against oriented WGD sister 30 kb windows + cell-type specificity).
- **Optional Per-Prediction S4 Output Fields & `--scoring-version s4`**:
  - Optional fields inside `predictions.json`: `pred_polarity`, `pred_cell_breadth`, `pred_is_cns`, `pred_has_3d_loop`, `pred_is_multi_gene_hub`, `pred_purifying_score`, `pred_cis_evo_class`.
  - Default `--scoring-version s3` is 100% unchanged. Under `--scoring-version s4`, adds `P6_s4_mech` (`15.0` pts) evaluated **solely on 1-to-1 matched CRE pairs** (scaled by `match_recall_gate = min(1, n_matched / (0.20 * n_truth))`) and renormalizes to `[0, 100]` before applying the dual P5 hard gate (`×0.25`). Exact S4 Oracle scores `100.00 / 100`.
