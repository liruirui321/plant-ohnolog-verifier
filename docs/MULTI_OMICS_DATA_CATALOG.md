# 植物 Ohnolog 多组学与 WGD 验证器 · 全量数据资产总表（8 物种 + BioLens 新发现）

> 本表汇总了 8 个核心被子植物物种（**水稻、拟南芥、高粱、大豆、玉米、番茄、杨树、葡萄**）的全部真实多组学公开数据源，以及检索发现的高价值单细胞/空间/3D 构象/表观组数据集。同步导出机器可读版本：`docs/MULTI_OMICS_DATA_CATALOG.csv`。

---

## 一、8 物种对齐版参考基因组、注释与保守非编码元件（CNS）底库（已全部落盘 SSD & 同步 `iyun84`）

| 物种（中/拉丁） | 角色 | 数据类型 | 基因组版本 | 来源库 | 登录号 / 文件标识 | 下载链接 | 本地状态 |
|---|---|---|---|---|---|---|---|
| 水稻 *Oryza sativa* | 训练 | 参考基因组 FASTA + GFF3 | `IRGSP-1.0` | Ensembl Plants | `IRGSP-1.0` | `https://ftp.ensemblgenomes.ebi.ac.uk/pub/plants/release-60/fasta/oryza_sativa/dna/Oryza_sativa.IRGSP-1.0.dna.toplevel.fa.gz` | 已落盘校验 |
| 水稻 *Oryza sativa* | 训练 | 保守非编码元件（CNS） | `IRGSP-1.0` | Conservatory V10 | `conservatoryV10.Osativa` | `https://conservatorycns.com/dist/pages/conservatory/index.php` | 已落盘校验 |
| 拟南芥 *Arabidopsis thaliana* | 训练 | 参考基因组 FASTA + GFF3 | `TAIR10` | Ensembl Plants | `TAIR10` | `https://ftp.ensemblgenomes.ebi.ac.uk/pub/plants/release-60/fasta/arabidopsis_thaliana/dna/Arabidopsis_thaliana.TAIR10.dna.toplevel.fa.gz` | 已落盘校验 |
| 拟南芥 *Arabidopsis thaliana* | 训练 | 保守非编码元件（CNS） | `TAIR10` | Conservatory V10 | `conservatoryV10.Athaliana` | `https://conservatorycns.com/dist/pages/conservatory/index.php` | 已落盘校验 |
| 高粱 *Sorghum bicolor* | 训练 / 上游盲测 | 参考基因组 FASTA + GFF3 | `NCBIv3` | Ensembl Plants | `Sorghum_bicolor_NCBIv3` | `https://ftp.ensemblgenomes.ebi.ac.uk/pub/plants/release-60/fasta/sorghum_bicolor/dna/Sorghum_bicolor.Sorghum_bicolor_NCBIv3.dna.toplevel.fa.gz` | 已落盘校验 |
| 高粱 *Sorghum bicolor* | 训练 / 上游盲测 | 保守非编码元件（CNS） | `NCBIv3` | Conservatory V10 | `conservatoryV10.Sbicolor` | `https://conservatorycns.com/dist/pages/conservatory/index.php` | 已落盘校验 |
| 大豆 *Glycine max* | 训练 / 上游盲测 | 参考基因组 FASTA + GFF3（对齐版） | `Glycine_max_v4.0` (`Wm82.a4`) | NCBI RefSeq | `GCF_000004515.6` | `https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/004/515/GCF_000004515.6_Glycine_max_v4.0/GCF_000004515.6_Glycine_max_v4.0_genomic.fna.gz` | 已落盘校验 |
| 大豆 *Glycine max* | 训练 / 上游盲测 | 保守非编码元件（CNS） | `Wm82.a4` | Conservatory V10 | `conservatoryV10.GmaxWm82` | `https://conservatorycns.com/dist/pages/conservatory/index.php` | 已落盘校验 |
| 玉米 *Zea mays* | 下游盲测 / 上游盲测 | 参考基因组 FASTA + GFF3 | `Zm-B73-REFERENCE-NAM-5.0` | Ensembl Plants | `Zm-B73-NAM-5.0` | `https://ftp.ensemblgenomes.ebi.ac.uk/pub/plants/release-60/fasta/zea_mays/dna/Zea_mays.Zm-B73-REFERENCE-NAM-5.0.dna.toplevel.fa.gz` | 已落盘校验 |
| 玉米 *Zea mays* | 下游盲测 / 上游盲测 | 保守非编码元件（CNS） | `ZmB73NAM5` | Conservatory V10 | `conservatoryV10.ZmB73NAM5` | `https://conservatorycns.com/dist/pages/conservatory/index.php` | 已落盘校验 |
| 番茄 *Solanum lycopersicum* | 下游盲测 / 上游盲测 | 参考基因组 FASTA + ITAG4.0 GFF3（对齐版） | `SL4.0` / `ITAG4.0` | Sol Genomics Network | `SL4.0` / `ITAG4.0` | `https://solgenomics.net/ftp/tomato_genome/assembly/build_4.00/S_lycopersicum_chromosomes.4.00.fa.gz` | 已落盘校验 |
| 番茄 *Solanum lycopersicum* | 下游盲测 / 上游盲测 | 保守非编码元件（CNS） | `SL4.0` | Conservatory V10 | `conservatoryV10.Slycopersicum` | `https://conservatorycns.com/dist/pages/conservatory/index.php` | 已落盘校验 |
| 杨树 *Populus trichocarpa* | 下游盲测 / 上游盲测 | 参考基因组 FASTA + GFF3（对齐版） | `Pop_tri_v3` | NCBI RefSeq | `GCF_000002775.4` | `https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/002/775/GCF_000002775.4_Pop_tri_v3/GCF_000002775.4_Pop_tri_v3_genomic.fna.gz` | 已落盘校验 |
| 杨树 *Populus trichocarpa* | 下游盲测 / 上游盲测 | 保守非编码元件（CNS） | `Pop_tri_v3` | Conservatory V10 | `conservatoryV10.Ptrichocarpa` | `https://conservatorycns.com/dist/pages/conservatory/index.php` | 已落盘校验 |
| 葡萄 *Vitis vinifera* | 下游盲测 / 上游训练 | 参考基因组 FASTA + GFF3（对齐版） | `12X` | Ensembl Plants r51 | `Vitis_vinifera.12X` | `https://ftp.ensemblgenomes.ebi.ac.uk/pub/plants/release-51/fasta/vitis_vinifera/dna/Vitis_vinifera.12X.dna.toplevel.fa.gz` | 已落盘校验 |
| 葡萄 *Vitis vinifera* | 下游盲测 / 上游训练 | 保守非编码元件（CNS） | `12X` | Conservatory V10 | `conservatoryV10.Vvinifera` | `https://conservatorycns.com/dist/pages/conservatory/index.php` | 已落盘校验 |
| 泛植物（通用） | 公共基序 | 植物转录因子结合位点基序库（805 TF） | `JASPAR 2024 CORE Plants` | JASPAR | `JASPAR2024_CORE_plants_nr` | `https://jaspar.elixir.no/download/data/2024/CORE/JASPAR2024_CORE_plants_non-redundant_pfms_jaspar.txt` | 已落盘校验 |

---

## 二、已落盘的对称 6 层功能多组学数据（表观组 / ATAC / 3D 环 / STARR-seq / 群体变异）

| 物种 | 数据类型 | 具体内容 | 来源库 | 登录号 | 下载/入口链接 | 本地状态 |
|---|---|---|---|---|---|---|
| 水稻 *Oryza sativa* | 组蛋白修饰 + 甲基化（7 轨） | H3K27me3, H3K27ac, H3K4me1 (`GSM5070496`), H3K4me3, mCG/mCHG/mCHH | NCBI GEO | `GSE143721` / `GSM5070496` | `https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE143721` | 已落盘校验 |
| 水稻 *Oryza sativa* | 3D 染色质环（ChIA-PET） | RNAPII / H3K4me3 远程染色质互作环 | NCBI GEO | `GSE143721` | `https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE143721` | 已落盘校验 |
| 水稻 *Oryza sativa* | 湿实验增强子活性（STARR-seq） | 全基因组植物 STARR-seq 活性增强子 | NCBI GEO | `GSE121231` | `https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE121231` | 已落盘校验 |
| 水稻 / 高粱 / 大豆 / 杨树 / 拟南芥 | 多物种叶片染色质开放性（ATAC-seq） | 13 种被子植物叶片 ACRs 集合 | NCBI GEO | `GSE128434` | `https://ftp.ncbi.nlm.nih.gov/geo/series/GSE128nnn/GSE128434/suppl/GSE128434_BED_files.tar.gz` | 已落盘校验 |
| 拟南芥 *Arabidopsis thaliana* | 7 轨表观组 + 3D 环 + 多组织 ATAC | H3K27me3/ac, H3K4me1/3, mCG/CHG/CHH, Col-0 3D loops, 128 细胞类型 + 花序/幼苗 ATAC | NCBI GEO | `GSE252040` / `GSE254654` / `GSM7429885` | `https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE252040` | 已落盘校验 |
| 拟南芥 *Arabidopsis thaliana* | 湿实验增强子活性（STARR-seq） | 拟南芥对称 STARR-seq 增强子 | NCBI GEO | `GSE292465` | `https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE292465` | 已落盘校验 |
| 玉米 *Zea mays* | MaizeCODE 表观 + 群体 VCF | 玉米多组织表观/开放染色质与群体变异 | MaizeCODE / GEO | `MaizeCODE` | `https://www.maizegdb.org/` | 已落盘校验 |

---

## 三、通过 CNGBdb BioLens MCP 新挖掘的高价值单细胞 / 空间 / 3D / 表观多组学数据集

| 物种 | 数据类型 | 项目摘要 | 来源库 | 登录号 | BioLens PID | 下载直链 / 检索入口 | 当前状态 |
|---|---|---|---|---|---|---|---|
| 水稻 *Oryza sativa* | **单细胞多组学（scATAC + scRNA）** | 8 大器官 116,564 细胞单细胞染色质开放性+转录组图谱 | NCBI GEO | `GSE245410` | `GIGAPRJ00000046815` | `https://ftp.ncbi.nlm.nih.gov/geo/series/GSE245nnn/GSE245410/suppl/GSE245410_raw_counts.txt.gz` | **已落盘 SSD (681 KB)** |
| 水稻 *Oryza sativa* | **单细胞多组学注释对象（RDS）** | 同系列带完整细胞类型注释对象 | NCBI GEO | `GSE273875` | `GIGAPRJ00000050451` | `https://ftp.ncbi.nlm.nih.gov/geo/series/GSE273nnn/GSE273875/suppl/GSE273875_LTP_NIP_label_240622.rds.gz` | **已落盘 SSD 校验 (390 MB)** |
| 水稻 *Oryza sativa* | **空间转录组 + TRAP-seq** | 水稻根系丛枝菌根共生单细胞分辨率空间转录组 | NCBI GEO | `GSE308140` | `GIGAPRJ00000055915` | `https://ftp.ncbi.nlm.nih.gov/geo/series/GSE308nnn/GSE308140/suppl/GSE308140_gene_count_matrix.csv.gz` | **已落盘 SSD 校验 (956 KB)** |
| 玉米 *Zea mays* | **群体单核 scATAC-seq（标准化矩阵）** | 172 个玉米自交系、>70 万细胞核染色质开放性标准化矩阵 | NCBI GEO | `GSE273478` | `GIGAPRJ00000050383` | `https://ftp.ncbi.nlm.nih.gov/geo/series/GSE273nnn/GSE273478/suppl/GSE273478_normalized_chromatin_accessibility_and_covariate_matrices.tar.gz` | **已落盘 SSD 校验 (530 MB)** |
| 玉米 *Zea mays* | **群体单核 cis-caQTL（FDR 通过）** | 玉米 460 万个细胞类型特异顺式调控染色质开放性 QTL | NCBI GEO | `GSE273478` | `GIGAPRJ00000050383` | `https://ftp.ncbi.nlm.nih.gov/geo/series/GSE273nnn/GSE273478/suppl/GSE273478_All_context.pass_FDR.cis_caQTL.rds.gz` | **已落盘 SSD 校验 (779 MB)** |
| 玉米 *Zea mays* | **群体单核 scATAC 原始对象（超大）** | 同项目原始 socObj 对象（按需下载） | NCBI GEO | `GSE273478` | `GIGAPRJ00000050383` | `https://ftp.ncbi.nlm.nih.gov/geo/series/GSE273nnn/GSE273478/suppl/GSE273478_All_pools.socObj.raw.rds.gz` | 已登记直链 (3.5 GB) |
| 玉米 *Zea mays* | **10x Visium 空间转录组** | 玉米幼苗 SAM + 5 期胚芽叶 10x Visium 空间转录组 | NCBI GEO | `GSE196882` | `GIGAPRJ00000040859` | `https://ftp.ncbi.nlm.nih.gov/geo/series/GSE196nnn/GSE196882/suppl/GSE196882_RAW.tar` | 已登记直链 (2.6 GB) |
| 拟南芥 *Arabidopsis thaliana* | **叶片 scRNA vs 无 FACS snRNA** | 成熟叶片单细胞与单核转录组对照 | CNSA | `CNP0002469` | `GIGAPRJ00000107502` | `https://ftp.cngb.org/pub/CNSA/data5/CNP0002469/` | 已登记直链（原始 FASTQ） |
| 玉米 / 番茄 / 高粱 / 水稻 / 谷子 | **5 物种 3D 染色质构象（Hi-C）+ 表观 + ATAC** | 5 种不同基因组大小植物叶肉核 Hi-C + 甲基化 + 组蛋白 + ATAC + RNA | ENA | `PRJNA390575` | `GIGAPRJ00000233058` | `https://www.ebi.ac.uk/ena/browser/view/PRJNA390575` | 已登记（ENA 原始测序） |
| 葡萄 *Vitis vinifera* | **全套 CRE 多组学（ATAC + ChIP + BS + Hi-C + RNA）** | 葡萄叶片开放染色质、480+ TF 基序、表观标记与 Hi-C 核构象 | ENA | `PRJNA643441` | `GIGAPRJ00002198470` | `https://www.ebi.ac.uk/ena/browser/view/PRJNA643441` | 已登记（ENA 原始测序） |
| 玉米 / 高粱 / 水稻（C3/C4） | **跨物种叶片单细胞 sci-ATAC-seq** | C4 玉米/高粱 vs C3 水稻同批单细胞开放染色质 | ENA | `PRJNA1063172` | `GIGAPRJ00000608593` | `https://www.ebi.ac.uk/ena/browser/view/PRJNA1063172` | 已登记（ENA 原始测序） |
| 大豆 *Glycine max* | **单碱基 DNA 甲基化组 + TSS** | 根、茎、叶、发育子叶 4 器官单碱基甲基化与 TSS 图谱 | NCBI GEO / ENA / GSA | `GSE34849` / `PRJNA156283` / `PRJCA000845` | `GIGAPRJ00000757779` | `https://ftp.ncbi.nlm.nih.gov/geo/series/GSE34nnn/GSE34849/` | 已登记直链 |
| 番茄 *Solanum lycopersicum* | **单细胞转录组（不定根）** | 番茄不定根单细胞转录组测序 | CNCB-GSA | `PRJCA035692` | `GIGAPRJ00001181605` | `https://ngdc.cncb.ac.cn/gsa/browse/CRA` (`PRJCA035692`) | 已登记（GSA） |
| 番茄 *Solanum lycopersicum* | **空间转录组** | 番茄空间转录组测序 | ENA | `PRJNA1241903` | `GIGAPRJ00001413557` | `https://www.ebi.ac.uk/ena/browser/view/PRJNA1241903` | 已登记（ENA） |
