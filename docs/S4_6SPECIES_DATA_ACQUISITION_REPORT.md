# S4 全对齐 · 6 物种核心多组学数据收集与核验报告

> **更新日期**：2026-12-28（第三轮：番茄 `Sl_WOX9` Hendelman 2021 *Cell* 全 5 个附表补齐并校验通过）
> **存储根目录**：`$PLANT_OHNOLOG_DATA_DIR/`（剩余空间 `726 GiB`，严禁大文件进 OneDrive）
> **公开方法论已推送 GitHub**：`https://github.com/liruirui321/plant-ohnolog-verifier`（提交 **`95db81f` / `44c585f`**，`README.md` 新增第 2 节核心方法论与四大防偏铁律并修正章节编号 `1–6`）

---

## 一、6 物种 × 8 模态全景状态矩阵

图例：
- **✅ 已有**：此前已落盘移动 SSD 并校验通过
- **✅ 本轮新下**：本轮从公开库下载并完成 `gzip -t` / BigWig 魔数 (`26fc8f88`) / 行数 / ZIP 头核验
- **⚠️ 公开受限/待续传**：确有公开直链，但本机受限速超时 / 502 / 需网页导出 / 大文件断点续传
- **❌ 暂无现成汇总表**：检索 GEO / ENA / Ensembl Plants / GitHub / Figshare 后未找到可直接下载的现成 processed 表（通常仅公开原始 FASTQ/SRA 或需自跑 pipeline）

| 模态 | 玉米 *Zea mays* (单) | 高粱 *Sorghum bicolor* (单) | 水稻 *Oryza sativa* (单) | 大豆 *Glycine max* (双) | 拟南芥 *A. thaliana* (双) | 番茄 *S. lycopersicum* (双) |
|---|---|---|---|---|---|---|
| **1. 参考基因组 / GFF3 / CNS / PLAZA** | ✅ 已有 (NAM-5.0) | ✅ 已有 (NCBIv3) | ✅ 已有 (IRGSP-1.0) | ✅ 已有 (Wm82 v2.1) | ✅ 已有 (TAIR10) | ✅ 已有 (SL3.0 + ITAG4.0) |
| **2. 单细胞 RNA (`scRNA / snRNA`)** | ✅ 已有 (`GSE173087`) | ✅ **本轮新下（6/6 全齐！）** (`GSE225118` 326 MB 标准化矩阵 + 47,537 行元数据) | ✅ 已有 (`GSE245410`/`GSE273875`) | ✅ **本轮新下加强** (`GSE270392` 多器官 + 已有 `GSE243174`) | ✅ 已有 (`GSM7504014`) | ✅ 已有 (`GSE201931`) |
| **3. 单细胞/多组织 ATAC (`CRE × 细胞类型`)** | ✅ 已有 (`GSE273478` 172 系 + `GSE155178` + `GSE128434`) | ⚠️ 叶片 ATAC 已有 (`GSE128434`)；**scATAC 仅公开 SRA 原始测序** (`PRJNA1063172`) | ✅ 已有 (`GSE252040` 128 细胞 + `GSE128434`) | ✅ **本轮新下** (`GSE270392` 6 大器官 scATAC + 已有 `GSE128434` 叶片) | ✅ 已有 (`GSM7504010` + `GSE155304` + `GSE128434`) | ✅ **本轮新下** (`GSE307325` 叶 + `GSE164297` 分生组织)；❌ 无现成 scATAC |
| **4. 组蛋白修饰 (`H3K27me3` / `H3K27ac` 或 `H3K56ac`)** | ✅ **本轮全齐（统一口径 `GSE128434` `H3K56ac` + `GSE292615` `H3K27me3` BigWig + 已有 `H3K27ac/H3K4me3`）** | ✅ **本轮全齐（统一口径 `GSE128434` `H3K27me3/H3K56ac` BigWig + `GSE244604` 3 轨！）** | ✅ 已有 (全套 4 组蛋白 + 3 甲基化) | ✅ **本轮全齐（统一口径 `GSE128434` `H3K27me3/H3K56ac` BigWig + `GSE243804` 4 narrowPeak）** | ✅ 已有 (全套 4 组蛋白 + 3 甲基化) | ✅ **本轮新下** (`GSE330477` WT `H3K27me3` BigWig, 97 MB) |
| **5. DNA 甲基化 (`CG/CHG/CHH` 算 `teM`)** | ⚠️ 检索到 `GSE145586`/`GSE222151`（仅 RAW/待查） | ⚠️ 检索到 `GSE244604`/`GSE70903`（未见轻量化 BigWig） | ✅ 已有 (`GSM5076248` 3 轨) | ⚠️ `GSE114074` 为单文件 ~1 GB `allc.tsv.gz`（全套 110 GB） | ✅ 已有 (`GSM6320925` 3 轨) | ⚠️ `GSE210587` 为 700 MB/文件 BigWig（共 7.3 GB） |
| **6. 3D 染色质环 (`Hi-C / ChIA-PET`)** | ✅ 已有 (`GSE120304` B73 叶片环) | ❌ GEO/ENA 未见现成 processed loop 表（需从 `PRJNA390575` 原始 Hi-C 自跑） | ✅ 已有 (`GSE143721` ChIA-PET) | ❌ 公开论文 Wang 2021 仅传 SRA (`PRJNA657728`)，无 GEO 现成 loop 表 | ✅ 已有 (`GSM7429885` Col-0 环) | ✅ **本轮新下** (`GSE307325` 5 kb FitHiC 环，9,573 行) |
| **7. 转座子注释 (`TE GFF/BED`)** | ✅ 已有 (`NAM-5.0.TE.gff3.gz`, 40 MB) | ⚠️ Ensembl 仅提供 `dna_sm/dna_rm` 软/硬屏蔽 FASTA，无独立 GFF3 | ✅ 已有 (`rice_osa1r7_rm.gff3.gz`, 8 MB) | ⚠️ SoyBase 仅见共识库 `SOY_TEdb.fna.gz`；Ensembl 有 `dna_sm/dna_rm` FASTA | ✅ 已有 (`Panda_AT-TEs_v1.0.bed`, 5 MB) | ✅ **本轮新下校验** (`ITAG4.0_RepeatModeler_repeats_light.gff`, 83.5 MB, **844,231 条**) |
| **8. 群体变异 SNP (`π/DAF`) & SV (`CNV 荒漠`)** | SNP ✅ 已有 (`309 MB`)；SV ⚠️ Ensembl R63 无 | SNP ✅ **本轮新下** (`120 MB` Ensembl R63 VCF)；SV ❌ Ensembl 无 | SNP ✅ 已有 (`623 MB`)；SV ✅ 已有 (`1 MB` Ensembl SV VCF) | SNP ⚠️ **SoyBase 限速超 600s** (已清理残缺；另有 NGDC GVM 直链 `http://download.big.ac.cn/GVM/Glycine_max/SNP/brief_vcf/`)；SV ⚠️ SoyOmics 超时 | SNP ✅ 已有 (`96 MB`)；SV ❌ Ensembl 无 | SNP ⚠️ **Ensembl R60 VCF 超 600s** (369/463 MB 已清理残缺，官方直链 `200 OK`)；SV ✅ **已全齐（`merged.ont.v1.0.vcf.gz` 296 MB `GZ_OK` + 100-SV 注释+README）** |
| **9. 农艺 GWAS 汇总表 (`Tier 1`)** | ✅ **本轮新下** (`CNCB GWAS Atlas`, 43,016 行) | ✅ **本轮新下** (`Mural2021` 7,744 条 + `CNCB GWAS Atlas` 3,349 行) | ✅ **本轮新下** (`CNCB GWAS Atlas`, ≥50,000 行, 2.47 MB) | ✅ **本轮新下** (`CNCB GWAS Atlas` ≥50,000 行 + `Soy-Meta-GWAS` 3 表) | ✅ **本轮新下** (`AraGWAS` 500 条 Bonferroni；API 总量 858k) | ❌ CNCB 批量页无番茄；SolOmics `502` |
| **10. Tier 2 番茄 `Sl_WOX9` CRISPR** | — | — | — | — | — | ✅ **本轮全齐（`mmc1–mmc5.xlsx` 全 5 附表 + `Hendelman_2021_Cell_SlWOX9.pdf` 正文 33 页含断点图）** |

---

## 二、已新下并全部通过完整性校验的 50 个文件清单（第一轮 30 + 第二轮 13 + 第三轮 7）

> 第三轮新增 7 个校验通过文件（`XLSX_ZIP_OK` + `PDF_OK` + `GZ_OK`）：
> - `solanum_lycopersicum/variation/merged.ont.v1.0.vcf.gz` (`296 MB`, `GZ_OK`) — Alonge 2020 *Cell* 100-番茄 ONT 合并结构变异 VCF（含 `genes`/`5utr_1k..5k`/`3utr_1k..5k` ITAG4.0 注释）
> - `crispr_tier2_raw/hendelman2021_slwox9/Hendelman_2021_Cell_SlWOX9.pdf` (`8,169,927 B`, `PDF_OK %PDF-1.7`, 33 页) — Open Archive 正文 PDF（含 Figs 1F/2A/3B/3D/S2D/S4G/S5G 等位缺失断点图）
> - `crispr_tier2_raw/hendelman2021_slwox9/mmc1.xlsx` (`40,997 B`, `XLSX_ZIP_OK`) — Table S1：`S1A` (50 行蛋白序列)、`S1B` (591 行 *s* 突变花序分枝)、`S1C` (323 行子叶缺陷)
> - `crispr_tier2_raw/hendelman2021_slwox9/mmc2.xlsx` (`242,532 B`, `XLSX_ZIP_OK`) — Table S2：`S2A` (7,198 行，27 个基因型含 `WT`/`s-n5568`/`slwox9pro-1..25` 花序分枝)、`S2B` (2,301 行营养体缺陷)
> - `crispr_tier2_raw/hendelman2021_slwox9/mmc3.xlsx` (`34,012 B`, `XLSX_ZIP_OK`) — Table S3：`S3A` (822 行，8 个基因型 `slwox9pro-Reg2-1..7` + `WT`)、`S3B` (237 行，5 个基因型 `slwox9-pro-Reg1-TFBS` + `WT`)
> - `crispr_tier2_raw/hendelman2021_slwox9/mmc4.xlsx` (`75,992 B`, `XLSX_ZIP_OK`) — Table S4：`S4A` (22 行茄科 Conservatory 基因组)、`S4B` (2,762 行 `pgwox9pro-Reg1/Reg2` 侧枝)、`S4C` (1,728 行花瓣数)
> - `crispr_tier2_raw/hendelman2021_slwox9/mmc5.xlsx` (`41,561 B`, `XLSX_ZIP_OK`) — Table S5：`S5A` (19 行十字花科基因组)、`S5B` (903 行拟南芥 `stpl-1`/`stip-1`)、**`S5C` (45 条 sgRNA 5'→3' 序列及物种保守矩阵)**、**`S5D` (25 条基因分型引物)**

> 第二轮新增 13 个校验通过文件（`BW_OK` / `GZ_OK` / `TEXT_OK`）：
> - `oryza_sativa/gwas/gwas_association_result_for_rice.txt.gz` (`2.47 MB`, `≥50,000` 行) — CNCB GWAS Atlas
> - `zea_mays/gwas/gwas_association_result_for_maize.txt.gz` (`1.14 MB`, `43,016` 行) — CNCB GWAS Atlas
> - `glycine_max/gwas/gwas_association_result_for_soyean.txt.gz` (`1.40 MB`, `≥50,000` 行) — CNCB GWAS Atlas（服务器原名即为 `soyean`）
> - `sorghum_bicolor/gwas/gwas_association_result_for_sorghum.txt.gz` (`0.08 MB`, `3,349` 行) — CNCB GWAS Atlas
> - `solanum_lycopersicum/te/ITAG4.0_RepeatModeler_repeats_light.gff` (`83.52 MB`, `844,231` 条) — SolGenomics ITAG4.0 TE
> - `solanum_lycopersicum/variation/tomato100_deletions_Dec6_run_REPET_annotation.gff3.gz` (`9.30 MB`, `≥50,000` 行) — Alonge 2020 100-SV
> - `solanum_lycopersicum/variation/tomato100_insertions_Dec6_run_REPET_annotation.gff3.gz` (`3.25 MB`, `≥50,000` 行) — Alonge 2020 100-SV
> - `solanum_lycopersicum/variation/tomato100_README` (`1.6 KB`)
> - `sorghum_bicolor/epigenome/GSM3674689_ChIP_Sorghum_7days_leaf_H3K27me3.bw` (`89.65 MB`, `BW_OK`) — Lu 2019 `GSE128434`
> - `sorghum_bicolor/epigenome/GSM3674691_ChIP_Sorghum_7days_leaf_H3K56ac.bw` (`96.50 MB`, `BW_OK`) — Lu 2019 `GSE128434`
> - `glycine_max/epigenome/GSM3674641_ChIP_Soybean_10days_leaf_H3K27me3.bw` (`142.33 MB`, `BW_OK`) — Lu 2019 `GSE128434`
> - `glycine_max/epigenome/GSM3674643_ChIP_Soybean_10days_leaf_H3K56ac.bw` (`226.60 MB`, `BW_OK`) — Lu 2019 `GSE128434`
> - `zea_mays/epigenome/GSM3674699_ChIP_Maize_7days_leaf_H3K56ac.bw` (`107.26 MB`, `BW_OK`) — Lu 2019 `GSE128434`

### 第一轮已校验 30 个文件：

均落盘于 `$PLANT_OHNOLOG_DATA_DIR/`，全部通过 `BW_OK` / `GZ_OK` / `TEXT_OK` / `XLSX_ZIP_OK` 检查：

| 物种 | 文件相对路径 | 大小 | 核验状态 | 备注 / 坐标系提醒 |
|---|---|---:|---|---|
| **高粱** | `sorghum_bicolor/variation/sorghum_bicolor.vcf.gz` | 120.08 MB | `GZ_OK` (VCFv4.1) | Ensembl Plants R63 官方群体 VCF |
| **高粱** | `sorghum_bicolor/biolens_scrna_gse225118/GSE225118_Maize_Sorghum_Setaria_Cells_Nuclei_expression_matrix_Norm_counts.RData.gz` | 325.80 MB | `GZ_OK` (`gzip -t`) | Guillotin 2023 *Nature* 单细胞标准化表达矩阵（补齐 6/6 物种 scRNA） |
| **高粱** | `sorghum_bicolor/biolens_scrna_gse225118/GSE225118_Meta_data_Maize_Sorghum_Setaria_Cells_Nuclei.csv.gz` | 1.14 MB | `GZ_OK` (47,537 行) | Guillotin 2023 *Nature* 元数据 |
| **高粱** | `sorghum_bicolor/epigenome/GSE244604_G3_P_{K27Ac,K27me3,K4me3}_rep1_*.bw` | 0.06 / 0.13 / 0.45 MB | `BW_OK` (`26fc8f88`) | BTx623 根部组蛋白修饰（较稀疏） |
| **高粱** | `sorghum_bicolor/gwas/Mural2021_All_Significant_MashR_Peaks.csv` | 0.23 MB | `TEXT_OK` (7,745 行) | Mural 2021 *Genetics* 234 性状 GWAS |
| **大豆** | `glycine_max/biolens_scatac_scrna_gse270392/GSE270392_Gm_atlas_{Leaf,Root,Hypocotyl,Pod,Early_nodule,Cotyledon_stage_seeds}_ACR_4cpm_cellstates_counts.txt.gz` | 5.46–8.81 MB × 6 | `GZ_OK` (≥50k 行/表) | **Li/Zhang/Schmitz 2025 *Plant Cell*** 6 大器官 scATAC（含明确生物细胞类型） |
| **大豆** | `glycine_max/biolens_scatac_scrna_gse270392/GSE270392_Gm_atlas_{Root,Hypocotyl}_RNA_gene_cellstate_counts.txt.gz` | 0.37 / 0.60 MB | `GZ_OK` (23k / 28k 行) | 对应器官 snRNA 表达矩阵 |
| **大豆** | `glycine_max/epigenome/soy_60d_{H3K27me3,H3K4me3}_rep{1,2}_GSM779584*.narrowPeak.gz` | 0.76–1.36 MB × 4 | `GZ_OK` (26k–47k 峰) | ⚠️ 染色体名用 `GWHAAEV*`，使用前需映射回 Wm82 `1..20` |
| **大豆** | `glycine_max/gwas/Supplemental_Table_{1,2,5}.xlsx` | 0.64 / 0.02 / 0.04 MB | `XLSX_ZIP_OK` | `SoylabSingh/Soy-Meta-GWAS` 显著位点表 |
| **玉米** | `zea_mays/epigenome/GSM8862423_B73-H3K27_FE.bdg.sort.bw` | 141.61 MB | `BW_OK` (`26fc8f88`) | `GSE292615` (2025) B73 `H3K27me3` BigWig |
| **玉米** | `zea_mays/epigenome/maize_15d_H3K27me3_rep{1,2}_GSM779581*.narrowPeak.gz` | 0.89 / 0.90 MB | `GZ_OK` (32k 峰) | ⚠️ 染色体名用 RefSeq `NC_050096.1` |
| **番茄** | `solanum_lycopersicum/chromatin_3d/GSE307325_5000_fithic_loops_midpoints.bed.gz` | 0.05 MB | `GZ_OK` (9,573 行) | **Amundson 2026 *Science*** 5 kb FitHiC 3D 环 (`chr1..12`) |
| **番茄** | `solanum_lycopersicum/atac/GSE307325_ATAC-Leaf_Genrich_Rep_Final_09252020.bed.gz` | 1.39 MB | `GZ_OK` (GFF3, ≥50k) | 番茄叶片 ATAC ACRs |
| **番茄** | `solanum_lycopersicum/atac/GSE164297_ATAC_seq_Meristem_narrowPeak.bed.gz` | 1.55 MB | `GZ_OK` (≥50k 峰) | ⚠️ 坐标系为 `SL4.0ch*`，需与本地 `SL3.0` 对齐 |
| **番茄** | `solanum_lycopersicum/epigenome/GSM9727522_K27me3_WT1_S1.chr1_12.bigwig` | 97.17 MB | `BW_OK` (`26fc8f88`) | `GSE330477` (2026) WT `H3K27me3` BigWig |
| **拟南芥** | `arabidopsis_thaliana/gwas/aragwas_significant.jsonl` | 0.73 MB | `TEXT_OK` (500 行) | AraGWAS REST API Bonferroni 显著位点样本 |

---

## 三、真正仍需你手动点一下 / 暂无法由本机获取的清单（浏览器实测后精简版）

> 以下条目已经过 **Chrome 浏览器子代理 + 命令行双路实测**；其余条目（CNCB GWAS Atlas 4 物种、番茄 TE GFF3、番茄 100-SV 注释、高粱/大豆统一组蛋白）均已自动攻克并落盘 SSD！

| 物种 | 模态 | 论文 / 登录号 | 官方入口 / 已拿到的新直链 | 实测阻塞原因 |
|---|---|---|---|---|
| **玉米** | NAM-GWAS 补充表（可选） | Wallace 2014 (*PLoS Genet.*) | `https://cornell.box.com/s/3fejkrbd1jh1u0q2f50bfj8odr428fi6` *(玉米已另下完 CNCB GWAS Atlas 43k 行)* | Box 签名 URL 时效极短（`curl` 直拉 400/cookie），如需叠加只需浏览器打开点 Download |
| **大豆** | 群体 SNP VCF | NGDC GVM / SoyBase `Liu_Shi_2025` | `http://download.big.ac.cn/GVM/Glycine_max/SNP/brief_vcf/` | SoyBase 限速超 600s（已清理残缺）；SoyOmics 首页超时 20s |
| **大豆/番茄** | DNA 甲基化 (`allc`/BigWig) | `GSE114074` (大豆) / `GSE210587` (番茄) | NCBI GEO FTP | 单文件 700 MB–1.1 GB，需按需挑选 1–2 个 WT 样本拉取 |

---

## 四、确属「目前公开库暂无现成 processed 表」的模态（非下载失败）

| 物种 | 缺失模态 | 已检索范围 | 实际情况 |
|---|---|---|---|
| **高粱** | 单细胞 **scATAC** 峰矩阵 | GEO `GSE*` / ENA `PRJNA1063172` / GitHub `Mendieta.C4_manuscript` | Mendieta 2024 (*PNAS*) 只在 SRA 公开了原始测序 FASTQ (`PRJNA1063172`)，GitHub 只给了分析脚本，**未传现成 ACR×细胞类型矩阵** |
| **高粱** | 3D 染色质环 (`Hi-C loop`) | GEO `GSE*` / ENA `PRJNA390575` | 未找到公开现成 processed `.bedpe` / loop 文件（只有原始测序） |
| **大豆** | 3D 染色质环 (`Hi-C loop`) | GEO `GSE*` / Wang 2021 (*Plant Cell*, `PRJNA657728`) | 论文数据仅传 SRA 原始 reads (`PRJNA657728`)，GEO 未附现成 loop 文件 |
| **番茄** | 单细胞 **scATAC** 峰矩阵 | GEO `GSE*`（2019–2026） | 公开库暂未找到番茄现成 `scATAC` 矩阵（目前有高分辨率叶 + 分生组织 bulk ATAC） |
| **拟南芥/玉米/高粱/番茄** | Ensembl Plants 官方 `structural_variations.vcf.gz` | Ensembl Plants R60 & R63 FTP | 官方仅给 **水稻** 提供了 `structural_variations.vcf.gz`；其余 5 物种官方 FTP 均 `404`（需改从各自泛基因组论文/门户获取） |
| **高粱/大豆** | 独立 TE 坐标 `GFF3` | Ensembl R63 / SoyBase | Ensembl 仅提供 `dna_sm`/`dna_rm` 屏蔽序列；SoyBase 仅见共识库 `fna.gz` |

---

## 五、下一步对齐决策建议（等你确认后再改 S4 验证器）

1. **核心 6 物种的“第一层真实数据”现在已经非常扎实**（拟南芥/水稻/玉米/大豆/高粱/番茄 **6/6 全齐参考基因组、CNS、PLAZA、ATAC、组蛋白修饰、单细胞 RNA**；**4/6 有 3D 环**；**4/6 有群体 SNP VCF**；**3/6 已有 GWAS 显著表**）。
2. **最值得你手动补回来的 2 个小件 + 1 组可选续传**：
   - 番茄 **`Sl_WOX9` 附表**（*Cell* 2021，几百 KB，补齐研究计划点名案例）；
   - CNCB **GWAS Atlas** 5 物种表（`rice/maize/soybean/sorghum/tomato`，每个 80 KB–2.4 MB，网页点一下就齐）；
   - 番茄 **ITAG4.0 TE GFF3** + 大豆 **Liu_Shi_2025 SNP**（都支持断点续传，需要的话我可以继续帮你慢速续传拉完）。
3. **对于“真没有现成 processed 表”的 2 项**（高粱 `PRJNA1063172` scATAC、大豆 `PRJNA657728` Hi-C 环）：我们坚持**绝不伪造、显式写入 `SPECIES_ASSAY_MATRIX`**；如果后面你需要补，可以在 Colab GPU / 服务器上从原始 SRA 跑标准流程提取（`Socrates`/`HiC-Pro`）。
