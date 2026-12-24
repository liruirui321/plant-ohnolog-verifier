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

## 2. Verified Champion Leaderboard (S3-v9 / S3-v10, All `gate_failed=False`, `flags=[]`)

| Aim | Solution | Dev (100) | Sealed-Private (100) | Key Verified Metrics |
|---|---|---:|---:|---|
| **Aim 1** | `solutions/aim1_wgd_and_dosage/solve.py` (R3) | **85.83** | **56.67** | 12/12 zero-flag Dev (`arith=87.92`, `worst25=83.57`, `sp_09=93.59`); Private `+9.68` vs R1 (`frag_wgd_pos +16.67`) |
| **Aim 2** | `solutions/aim2_cre_3d_and_te/solve.py` (R7) | **46.29** (R4: 47.11) | **51.97** | `W_V9_LOOP=0.0` + GC-neutral `v9_te` debiasing + dead-TE exclusion; `P5=15.00` Dev / `14.41` Priv, *Populus* `F1=0.0917`, dicot `spec_gain=0.9605` |
| **Aim 3** *(3A+3B)* | `solutions/aim3_functional_and_crispr/solve.py` | *3A:* **62.80** · *3B:* **59.13** *(unified formula ≈ **61.1**)* | *3A:* **47.23** · *3B:* **44.53** | 3A: `P5=15.00`, `swap_corr=1.000000`, `TE6=0.7046` Priv; 3B: `P5=10.00`, honest Gate A/B, Dev `286.6s` (`-42%`), Priv `crispr_global_auroc=0.6031` |

---

## 3. Clean 3-Part Repository Layout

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

## 4. Verified S4 Summary Figures (`L1–L3 5/5 PASS · L4 9.37/10 ACCEPT`)

![Fig 1 Aim 1](figures/fig1_aim1.png)
![Fig 2 Aim 2](figures/fig2_aim2.png)
![Fig 3 Aim 3A](figures/fig3_aim3.png)
![Fig 4 Aim 3B](figures/fig4_aim4.png)
![Fig 5 Agronomic Sentinels](figures/fig5_agronomic_sentinels.png)

---

## 5. Quickstart

```bash
pip install -r requirements.txt

# Run unified Aim 3 & S4 figure verifier tests
python3 -m pytest tests/test_aim3_unified.py tests/test_s4_unified_contract.py -v

# Unified 3-Aim scoring CLI
python3 verifier/season3_graders.py --task aim1 --script solutions/aim1_wgd_and_dosage/solve.py --split dev
python3 verifier/season3_graders.py --task aim2 --script solutions/aim2_cre_3d_and_te/solve.py --split dev
python3 verifier/season3_graders.py --task aim3 --script solutions/aim3_functional_and_crispr/solve.py --split dev
```
