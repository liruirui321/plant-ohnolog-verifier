# 泛被子植物均衡 TFBS 基序库（Pan-Angiosperm De-Biased Motif Library v1）报告

> 针对旧版 `jaspar_plants_core_pfms.jaspar`（JASPAR 2024 CORE Plants NR）存在严重拟南芥中心偏移的审稿意见，已构建并无损部署 **100% 直接实验证据、演化枝均衡、链无关去冗余** 的新一代泛被子植物基序库。

## 1. 数据来源与严格真值过滤（零伪造、零转印混入）

| 数据源 | 原始条目 | 严格过滤规则 | 纳入条数 |
|---|---:|---|---:|
| **JASPAR 2026 CORE Plants NR** | 927 | 宽度 `5–30 bp`、总信息含量 `>= 4.0 bits`、全量 REST API 物种/家族/实验元数据核验（0 错误） | 907（去偏后 **303**） |
| **PlantTFDB v5.0**（Gao Lab） | 5 物种共 1,552 | **严格剔除全部 `transfer from Arabidopsis` 转印条目**（如 `Zma` 250/259、`Osj` 257/269、`Sbi/Sly/Bra` 100% 为转印！） | 19（去偏后 **17**） |
| Zenodo `14991915`（Galli 2025 玉米 DAP-seq） | — | 当前网络返回 HTTP 403，未抓取；透明记录 | 0 |
| Bitbucket `bucklerlab/p_transcriptionfactors`（Tu 2020） | — | 仓库仅含脚本与预测，无原始 PFM 压缩包；透明记录 | 0 |

## 2. 去偏前后对比（Before vs After）

| 指标 | 旧版 `JASPAR 2024`（784 有效解析） | 新版 `pan_angiosperm_pfms.jaspar` | 新版 `pan_angiosperm_archetypes.jaspar` |
|---|---:|---:|---:|
| 总基序 / 簇数 | 784（766 匹配元数据） | **320** | **108 独立原型簇** |
| **拟南芥占比 (`Arabidopsis`)** | **`74.54%`**（571 条） | **`23.44%`**（75 条，**-51.1 pp**） | **`36.1%`**（39 簇） |
| **单子叶占比 (`Monocot`)** | `14.10%`（108 条） | **`36.56%`**（117 条） | **`31.5%`**（34 簇） |
| **其他双子叶占比 (`Dicot other`)** | `9.53%`（73 条） | **`37.81%`**（121 条） | **`32.4%`**（35 簇） |
| 苔藓外群 (`Physcomitrium`) | 14 条 | 7 条 | — |
| 原型簇间最大相似度 | 未聚类 | 物种内 `sim < 0.93` | **`0.7998`（平均连锁 `d=0.28`）** |
| 主要物种覆盖 | 拟南芥绝对主导 | 拟南芥 75 · **玉米 72** · **大豆 39** · **番茄 34** · 大麻 31 · **水稻 30** · **小麦 13** · 苔藓 7 | 单/双子叶三分均衡 |

> **演化枝基序 GC 分布验证**：拟南芥基序平均 GC = `0.4603`，其他双子叶 = `0.5120`，**单子叶禾本科 = `0.5537`**，苔藓外群 = `0.5774`——直接印证了为何单一拟南芥基序库在禾本科上会产生系统性 GC 偏移。

## 3. 物种背景 GC 校正实测（`train_public` 拟南芥 vs 水稻）

在 `train_public` 真实序列（拟南芥平均 GC `38.36%` vs 水稻 `45.08%`）上用 108 原型簇进行 log-odds PWM 扫描（`p99` 分值）：

| 背景策略 | 拟南芥 `p99` | 水稻 `p99` | 跨枝绝对漂移 (`|Δ|`) |
|---|---:|---:|---:|
| 误用拟南芥背景扫水稻（旧常见陷阱） | `-8.0583` | `-6.4319` | **`1.6264` bits** |
| 物种局部非编码背景校正 (`log2((p+ε)/bg_sp)`) | `-8.0583` | `-6.8115` | **`1.2468` bits（↓ 23.3%）** |
| 统一 0.25 背景 | `-7.9175` | `-6.8239` | `1.0936` bits |

## 4. 部署清单（100% 向后兼容）
旧版 `jaspar_plants_core_pfms.jaspar` 原位保留未动；新增 3 个文件已无损复制至全部 **32 个** 活跃目录（汇总于 `tasks/shared_motifs/` 与 SSD 主仓 `/Volumes/PortableSSD/plant-ohnolog-data/tf_regulation/pan_angiosperm_v1/`）：
- `pan_angiosperm_pfms.jaspar`（320 条均衡直接实验 PFM）
- `pan_angiosperm_archetypes.jaspar`（108 个非冗余 TF 家族原型簇）
- `pan_angiosperm_motifs_metadata.tsv`（含 `motif_id, tf_family, source_db, source_species, clade, assay_type, evidence_tier, cluster_id, is_archetype, total_ic_bits, motif_gc, recommended_bg_mode`）

构建脚本：`data_generator/build_pan_angiosperm_motifs.py` · 验证测试：`tests/test_pan_angiosperm_motifs.py` · 汇总统计：`tasks/shared_motifs/debiasing_summary.json`
