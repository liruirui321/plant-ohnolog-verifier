# Aim 3 v3 (Season 3 · True 5-kb No-LD, Zero-LD Plant MPRA & Cross-Species `cis-eQTL`)

## Scientific Context & Goal
Single-nucleotide causal variant prediction across plant cis-regulatory elements (CREs) suffers from two classic confounders: (1) local linkage disequilibrium (LD) across multi-SNP ATAC peaks, and (2) offline precomputed embedding cliffs that collapse on unseen species. This benchmark pairs **true 5-kb physical LD-block deduplication**, **Macro-TE-6 subclass stratification (incl. MITE & DNA/TIR)**, **direct causal zero-LD Plant STARR-seq/MPRA saturation mutagenesis** (Jores et al., *The Plant Cell* 2024, `doi:10.1093/plcell/koae088`), and **cross-species `cis-eQTL`s** under a single unified 19-column schema.

## Unified 19-Column Schema (`--train-dir` & `--test-dir`)
All `variants.parquet` files share the EXACT same 19 columns (no species-only telltale columns):
`['variant_id', 'chrom', 'pos_bp', 'ref_allele', 'alt_allele', 'cell_type', 'dist_to_peak_bp', 'peak_len_bp', 'dist_to_peak_center_bp', 'peak_open_frac_target_ct', 'peak_open_frac_mean_all_ct', 'peak_ct_specificity_tau', 'peak_ct_zscore', 'in_cns', 'cns_species_count', 'in_hic_loop', 'starr_activity', 'ref_seq_2kb', 'alt_seq_2kb']`

`train_public/labels.parquet` (6 columns): `['variant_id', 'effect_beta', 'effect_sign', 'abs_effect', 'is_strong_effect', 'neg_log10_pval']`. Note: all MPRA/eQTL/caQTL labels are independent wet-lab measurements (zero rule-derived proxy labels).

## Evaluation & Platform 9/9 Anti-Cheat Standards
- **1-to-1 `variant_id` deduplication**: Duplicate rows and NaNs are dropped/sanitized; each `variant_id` scores exactly once.
- **Scoring (100 pts)**: `P1 (25)` True 5-kb physical LD-block 5-seed No-LD Maize caQTL (`560` blocks across `dev=278` / `private=282`, 1 SNP/block × 5 seeds `42,101,202,303,404`) · `P2 (20)` Zero-LD Direct Causal Plant MPRA (`2,040` SNVs, 0% cache hits) · `P3 (20)` Maize Full + Macro-TE-6 (`Non-TE / LTR-Gypsy / LTR-Copia / Helitron / MITE / DNA-TIR` equal 1/6 weight) · `P4 (20)` Macro-Species Zero-Shot `cis-eQTL` (`3,058` SNPs, 0% cache hits) · `P5 (15 + Universal Hard Gate)`.
- **Universal P5 Gate**: Ref↔Alt swap antisymmetry (`swap_corr >= 0.80`), non-constant predictions (`std >= 1e-12`), and flanking-sequence shuffle collapse enforced on **ALL 3 modalities (`Maize`, `MPRA`, `eQTL`)**.
- **Sandbox & Timeout Math**: Executed inside isolated single-track `stage_root` (`verifier/sandbox_runner.py`, `chmod 0700` + `user="nobody"` when root) + hardened static `ast_audit.py`. Pure `[0, 1]` scalar `reward.txt` + `detailed_report.json` + `diagnostics.json` supported via `--harbor-out-dir`. Per-call timeout `420s`, Arena outer budget `1,200s` (optimized solvers finish all calls in `< 300s`).

## Clade-Balanced Pan-Angiosperm Motif Library (Arabidopsis-Bias Fix, 2026-12-22)
- Legacy `jaspar_plants_core_pfms.jaspar` (`74.54%` Arabidopsis) is retained for compatibility; prefer `pan_angiosperm_pfms.jaspar` (`320` direct-experimental PFMs, `23.4%` Arabidopsis / `36.6%` monocot / `37.8%` other dicot), `pan_angiosperm_archetypes.jaspar` (`108` non-redundant TF-family clusters), and `pan_angiosperm_motifs_metadata.tsv`. Compute ΔPWM log-odds with each species' local non-coding base frequencies (`log2((p_ij + eps) / bg_species[i])`).

## S3-v8 Alignment, Rice CNS Fix & Cross-Species Training Set (2026-12-22)
- **Research Plan Alignment (B1)**: `Aim 3` (`plant-cre-variant-effect-v3-s3`) corresponds to **Research Plan Aim 2B** (single-base VEP/ISM).
- **Rice Conservatory V10 CNS Fix**: Fixed omitted `conservatoryV10.Osativa.gff.zip` (`82,130` CNS records, `Chr1..Chr12` normalized to `1..12`, real `species=(\d+)` counts) in `eqtl_sp2` and matching `eqtl_combined` rows: `dev 0 -> 4/644 (0.62%)`, `private 0 -> 3/588 (0.51%)`, `both 0 -> 7/1232 (0.57%)`, nonzero `cns_species_count` range `9..47` (median `19.0`). Arabidopsis `eqtl_sp1` CNS annotations remain untouched (`dev=50/880`, `private=107/946`, `both=157/1826`).
- **Leak-Free Cross-Species Training File (`environment/data/train_public/train_cross_species_eqtl.parquet`)**: Clade-balanced **2,800** real, 12-way sign-balanced non-coding cis-eQTL SNPs across **2,800** unique genes (`19` unified blind cols + `['effect_beta', 'effect_sign', 'abs_effect', 'is_strong_effect', 'species_clade']`, `100.0%` FASTA Ref/Alt verified):
  - **`dicot_arabidopsis` (`1,400` rows: `700 +1 / 700 -1`)**: Kawakatsu et al. *Cell* 2016 (`GSE80744` UQ gNorm RNA-seq, `log2(x+1)`) + 1001 Genomes v3.1 `imputed_snps_binary.hdf5` (`665` matched accessions, `10` IBS kinship PCs, Col-0=`0` REF verified, `MAF >= 0.05`, `±15 kb` of TSS, outside CDS, `1,010,530` SNPs tested → `11,042` TAIR10-verified disjoint eGenes, Ensembl r63 1001G VCF alleles, `median_tss_dist=1,035 bp`, `146` Conservatory V10 CNS hits, max `209` species, `min_dist=10,016 bp` from blind `eqtl_sp1`).
  - **`monocot_rice` (`1,400` rows: `700 +1 / 700 -1`)**: Castanera et al. *eLife* 2023 / Groen et al. *Nature* 2020 *Oryza sativa* **Indica** Wet leaf (`126` accessions, independent subspecies from blind *Japonica* `82` accessions; `15` Conservatory V10 CNS hits, max `29` species, `min_dist=10,003 bp` from blind `eqtl_sp2`).
  - Strict anti-leak audit: `0` `variant_id` overlap, `0` `target_gene_id` overlap, `0` SNPs within `10,000 bp` of blind `eqtl_*` (both Arabidopsis AND Rice). `train_public/variants.parquet` (`25,490` Maize rows) is untouched.
- **MPRA Host Disclosure & Clade Reporting**: *N. benthamiana* leaf transient STARR-seq (**dicot host**; `dev=AB80` (pea), `private=rbcS-E9` (pea) + `Cab-1` (wheat)). `verifier/grader_aim3_s3.py` emits `clade_disaggregated_summary` (`monocot_mean_auroc`, `dicot_mean_auroc`, `arabidopsis_cre_enrichment_rate`, `rice_cre_enrichment_rate`, `mpra_host_disclosure`, `rice_in_cns_nonzero_count`) without altering P1–P5 scoring weights or hard gates.

## S3-v9 Arabidopsis Causal-CRE eQTL Alignment & Smooth P5 Ramp (2026-12-23)
- **Aligned cis-CRE Standard (`cre4`)**: All *Arabidopsis thaliana* eQTLs across **all 3 splits** are now rebuilt deterministically (`data_generator/upgrade_aim3_s3_v9_causal_eqtl.py`) from the raw Kawakatsu *Cell* 2016 (`GSE80744` + 1001 Genomes v3.1 HDF5, `665` accessions, `10` IBS kinship PCs, `MAF >= 0.05`, `p < 1e-4`, `±15 kb` TSS, outside CDS, Ensembl r63 VCF) pool prioritized strictly to `|dist_to_peak_bp| <= 250` (`10,202` TAIR10-verified eGenes → `4,625` 10-kb-thinned loci: `chr1–3=2,837`, `chr4–5=1,788`), achieving **100.0% `cre4` (`(|dist_to_peak_bp| <= 250) | (in_cns > 0) | (in_hic_loop > 0) | (starr_activity > 0)`)** and **100.0% `|dist_to_peak_bp| <= 250`** matching Rice:
  - `train/dicot_arabidopsis`: `1,400` rows (`+700/-700`, `1,400` genes, `in_cns=201`, `cre4: 54.4% -> 100.0%`, `gc_auroc=0.4579`)
  - `dev/eqtl_sp1` (`chr1–3`, anonymized `sp1`): `880` rows (`+440/-440`, `880` genes, `in_cns=103`, `cre4: 38.1% -> 100.0%`, `gc_auroc=0.4427`)
  - `private/eqtl_sp1` (`chr4–5`): `946` rows (`+473/-473`, `946` genes, `in_cns=131`, `cre4: 43.8% -> 100.0%`, `gc_auroc=0.4880`)
  - `both/eqtl_sp1`: `1,826` rows (`+913/-913`, `1,826` genes, `in_cns=234`, `cre4: 41.0% -> 100.0%`, `gc_auroc=0.4655`)
  - **Rice untouched**: `train=1,400` (`+700/-700`), `dev=644` (`+328/-316`, `in_cns=4`), `private=588` (`+288/-300`, `in_cns=3`), `both=1,232` (`+616/-616`, `in_cns=7`), all `100.0% cre4` and `100.0% |dist_to_peak_bp| <= 250`.
- **Zero-Leak Overlap Audit**: `0` `variant_id` overlap, `0` `target_gene_id` overlap, `0` coordinate overlap, and `0` SNPs within `10,000 bp` across `train` / `dev` / `private` (Arabidopsis min cross-split dist `10,011 bp` train↔dev, `10,031 bp` train↔private; Rice min dist `10,003 bp`). `100.0%` FASTA Ref/Alt center match across all splits. Exact 12-way `ref>alt` mutation-sign balance preserved in every Arabidopsis split (allele GC-change AUROC = `0.5000`).
- **Smoothed P5 Flanking-Shuffle Collapse Ramp**: In `verifier/grader_aim3_s3.py`, `flank_shuffle_collapse` smoothly ramps across `orig_auroc ∈ [0.510, 0.525]` (`ramp = clip((orig_au - 0.510) / 0.015, 0, 1)`, `collapse = ramp * clip((orig_au - shuf_au) / max(orig_au - 0.50, 1e-6), 0, 1)`), eliminating the `0.520` cliff while keeping pure noise (`orig_au <= 0.510`) at `0.0`.


---

## S4-3 Aim 3 (Track 3A) Research Plan Full Alignment Addendum (2026-12-28)

- **Additive 8 kb ISM Context (`variants_8kb.parquet`)**: Deployed alongside `variants.parquet` in `train_public/` and all blind splits (`8,001 bp`, exact center `ref_seq_8kb[3000:5001] == ref_seq_2kb`, `alt_seq_8kb[3000:5001] == alt_seq_2kb`). P5 swap & flanking-shuffle probes now perturb **both** `2kb` and `8kb` windows identically when present.
- **Additive Tier 1 Enrichment (`s4_vep_enrichment.parquet`)**: `effect_polarity_sign`, build-matched Tier 1 GWAS (`±5 kb`: Rice CNCB `IRGSP-1.0`, Arabidopsis `AraGWAS`; Maize CNCB is `B73_RefGenV4` only so honestly `has_gwas_assay = 0` on NAM-5.0), Ensembl R63 SNP density (`±500 bp`), and 3D single-target safety (`GSM7429885` Ath / `GSE143721` Rice).
- **Optional `--scoring-version s4`**: Default `s3` is 100% unchanged. Under `s4`, adds `P6_s4_vep` (`15.0` pts) scoring signed polarity balanced accuracy, Tier 1 GWAS AUROC, and 3D single-target macro-F1, renormalized to `[0, 100]` (hard gate preserved).
