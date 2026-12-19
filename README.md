# Imbalance-Aware Joint Optimization for Cardiovascular Disease Classification

Official reproducibility repository for the research manuscript:

> **Imbalance aware joint optimization for cardiovascular disease classification using patience guided multi group search and enhanced binary mayfly feature selection**
>
> Burhanudin Yusuf Abdullah Ar Ramadhan, Renaldy Junedy, Adnan Fauzan Ramdhani, Muhammad Saifullah Irfanuddin  
> Department of Informatics, Institut Teknologi Sepuluh Nopember (ITS), Surabaya 60111, Indonesia

---

## Overview

This repository provides the complete code, preprocessed benchmark cohorts, raw experimental logs (7,770 runs), nonparametric statistical tests (on standard **AP**, **BA**, and **F1-Score** metrics), SHAP/LIME explainability audits, clinical screening safety analysis (pooled **FNR** and **NPV**), and clean Figma-editable SVG publication figures.

### Key Architectural Components
- **BMAO (Enhanced Binary Mayfly Algorithm):** Sensitivity-preserving binary feature selector combining fold-isolated threefold univariate minority priors, V-shaped tanh XOR binarization, stagnation-triggered minority recovery (M2), Pareto parent archiving (M3), and anchored opposition regeneration (M4).
- **PMG-SGO (Patience-Guided Multi-Group Social Group Optimization):** Partitions heterogeneous search domains into isolated paradigm groups to eliminate cross-method coordinate semantic aliasing. Uses rank-gated patience monitoring to activate backup operators lazily with per-group anti-regression archives.
  - **Imbalance Control:** 4 isolated groups (`G0` Oversampling, `G1` Undersampling, `G2` Hybrid, `G3` Algorithm-Level; 8 operators total, native dimensions 2D–6D).
  - **Joint Classifier and Hyperparameter Selection Evaluation (`Joint Clf+HPO`):** Generalized to `K = 6` isolated classifier groups (`XGBoost`, `CatBoost`, `Random Forest`, `RBF-SVM`, `KNN`, `Stacking`).
- **Experimental Configurations (`C1`–`C7`):** Full factorial evaluation spanning single, pairwise, and Joint-3 optimization under a symmetric imbalance-aware objective (`0.495 (1 - AP_CV) + 0.495 (1 - BA_CV) + 0.01 (|m| / p)`) inside fold-isolated nested threefold stratified cross-validation.

---

## Repository Structure

```text
.
├── remix_src/                          # Core optimization & ML library
│   ├── datasets_and_models.py          # 6 classifiers, HPO bounds/defaults, metrics, GPU/CPU routing
│   ├── fs_optimizers.py                # BMAO, BBA, IBBSA, and Canonical MA
│   ├── imbalance_space.py              # 8 fold-isolated imbalance strategies across 4 groups
│   ├── remix_engine.py                 # Joint-3 engine (C1-C7 + fitness objective evaluation)
│   ├── extra_clf_hpo_pmgsgo.py         # Joint Classifier and Hyperparameter Selection (K=6)
│   └── reporting.py                    # Colab/Kaggle/Local auto-setup and report merging
├── data/                               # 10 preprocessed CVD cohorts (.npz) + info.json
├── results/
│   ├── worker_01..04_results.csv       # 7,560 factorial + fitness evaluation logs
│   ├── extra_joint3_pmgsgo_clfhpo_results.csv  # 30 Joint Clf+HPO runs
│   ├── master_report/                  # Merged summary tables & confusion matrices
│   ├── stats_and_xai/                  # Friedman/Nemenyi/Wilcoxon CSVs, SHAP/LIME & clinical FNR/NPV
│   ├── grafik_laporan_ppt/             # 22 exploratory/report PNG charts (300 DPI)
│   └── manuscript_reproducibility/     # Generated standard-metric manuscript CSV tables + 8 clean SVG/PNG figures
├── 00_Master_Merge_and_Report.ipynb    # Merges worker CSVs into master summaries
├── 01_Worker_Single_and_FSHPO.ipynb    # Worker 1: C1, C2, C3, C4 (2,160 runs)
├── 02_Worker_FSImb_A_and_HPOImb.ipynb  # Worker 2: C5-A, C6 (1,980 runs)
├── 03_Worker_FSImb_B_and_Joint3_A.ipynb # Worker 3: C5-B, C7-A (1,800 runs)
├── 04_Worker_Joint3_B_and_Fitness.ipynb # Worker 4: C7-B, Fitness eval (1,620 runs)
├── 05_Extra_Joint3_PMGSGO_ClfHPO.ipynb # Joint Classifier & HPO Evaluation (30 runs)
├── run_stats_and_xai.py                # Standard-metric stats, SHAP, LIME & clinical screening
├── generate_report_charts.py           # Generates 16 analytical PNG charts (01a-05d)
├── reproduce_manuscript.py             # Exports exact standard-metric tables & 8 SVG/PNG paper figures
├── reproduce_all.py                    # One-click end-to-end reproduction script
├── requirements.txt                    # Pinned Python dependencies
├── LICENSE                             # MIT License
└── README_CARA_JALANKAN.md             # Indonesian parallel Colab/Kaggle guide
```

---

## Installation

Tested on **Python 3.13.7** (compatible with Python `>= 3.10`).

```bash
git clone https://github.com/AdnanFauzanR/Final-Project-KK-02---Remixing-Metaheuristic.git
cd Final-Project-KK-02---Remixing-Metaheuristic

python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

---

## Quickstart 1: Reproduce All Manuscript Tables, Statistics, XAI & Figures (< 1 minute)

Using the included verified experimental logs in `results/`, you can reproduce all manuscript tables (pure standard metrics: `AP`, `BA`, `Rec+`, `Rec-`, `F1`, `FR`, `Time`), nonparametric tests (`F1`, `AP`, `BA`), SHAP/LIME interpretability outputs, clinical screening FNR/NPV metrics, and all 8 clean publication figures (editable `.svg` + 300 DPI `.png`):

```bash
# Run complete pipeline (report charts + formal stats/XAI + manuscript tables & 8 SVG/PNG figures)
python reproduce_all.py

# Or reproduce only manuscript tables & 8 publication figures directly
python reproduce_manuscript.py
```

Outputs are written to:
- `results/manuscript_reproducibility/table2_dataset_audit.csv` through `table9_nonparametric_tests_standard_metrics.csv`
- `results/manuscript_reproducibility/figures/figure 1-*.svg` through `figure 8-*.svg` (plus 300 DPI PNG previews in `_preview_png/`)
- `results/stats_and_xai/` (Friedman/Nemenyi/Wilcoxon CSVs, SHAP/LIME rankings, pooled clinical FNR/NPV)

---

## Quickstart 2: Full Experimental Reproduction (7,770 Runs)

All experiments use deterministic seeds **`(101, 202, 303)`**, **70% / 15% / 15%** stratified train/validation/test splits, evaluation limits of **`200`** (small cohorts) or **`420`** (large cohorts), and automatic checkpoint resuming.

- **Local / Google Colab (T4 GPU) / Kaggle (GPU T4 x2):** Execute worker notebooks `01` through `05` (in parallel across accounts or sequentially; `kaggle_remix_bundle.zip` contains an exact synced bundle of `remix_src/` and `data/` for Kaggle Dataset upload).
- **Merge Worker Logs:** Place `worker_01_results.csv` through `worker_04_results.csv` and `extra_joint3_pmgsgo_clfhpo_results.csv` inside `results/`, then run `00_Master_Merge_and_Report.ipynb`.
- See [README_CARA_JALANKAN.md](README_CARA_JALANKAN.md) for step-by-step Colab/Kaggle setup instructions (in Indonesian).

---

## Dataset Provenance & Fold-Isolated Preprocessing

All 10 public cardiovascular disease cohorts are included in preprocessed form under `data/*.npz` (metadata in `data/info.json`) to guarantee exact numerical reproducibility.

| Dataset | Source Archive | Balance Group | Raw Rows | Duplicates Removed | Rows Used | Clean Features | Pos. (%) | Train / Val / Test | Eval Limit |
|:---|:---|:---:|---:|---:|---:|---:|---:|:---:|:---:|
| `cleveland` | [UCI Heart Disease (Cleveland)](https://archive.ics.uci.edu/dataset/45/heart+disease) | Balanced | 303 | 0 | 303 | 13 | 45.87% | 212 / 45 / 46 | 200 |
| `statlog` | [UCI Statlog (Heart)](https://archive.ics.uci.edu/dataset/145/statlog+heart) | Balanced | 270 | 0 | 270 | 13 | 44.44% | 189 / 40 / 41 | 200 |
| `cardio` | [Kaggle Cardiovascular Disease*](https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset) | Balanced | 68,709 | 3,815 | 4,240* | 11 | 50.85% | 2,968 / 636 / 636 | 420 |
| `arrhythmia` | [UCI Arrhythmia](https://archive.ics.uci.edu/dataset/5/arrhythmia) | Balanced | 452 | 0 | 452 | 261 | 45.80% | 316 / 68 / 68 | 200 |
| `hungarian` | [UCI Heart Disease (Hungarian)](https://archive.ics.uci.edu/dataset/45/heart+disease) | Imbalanced | 294 | 1 | 293 | 13 | 36.18% | 205 / 44 / 44 | 200 |
| `framingham` | [Kaggle Framingham Heart Study](https://www.kaggle.com/datasets/dileep070/heart-disease-prediction-using-logistic-regression) | Imbalanced | 4,240 | 0 | 4,240 | 15 | 15.19% | 2,968 / 636 / 636 | 420 |
| `brfss` | [Kaggle/CDC BRFSS 2021*](https://www.kaggle.com/datasets/alphiree/cardiovascular-diseases-risk-prediction-dataset) | Imbalanced | 308,774 | 0 | 5,000* | 18 | 8.08% | 3,500 / 750 / 750 | 420 |
| `heart_2020` | [Kaggle/CDC Heart Disease 2020*](https://www.kaggle.com/datasets/kamilpytlak/personal-key-indicators-of-heart-disease) | Imbalanced | 319,795 | 18,078 | 5,000* | 17 | 9.04% | 3,500 / 750 / 750 | 420 |
| `spectf` | [UCI SPECTF Heart](https://archive.ics.uci.edu/dataset/96/spectf+heart) | Imbalanced | 267 | 0 | 267 | 44 | 20.60% | 186 / 40 / 41 | 200 |
| `myocardial` | [UCI Myocardial Infarction Complications](https://archive.ics.uci.edu/dataset/579/myocardial+infarction+complications) | Imbalanced | 1,700 | 0 | 1,700 | 107 | 15.94% | 1,190 / 255 / 255 | 420 |

*\*Deterministic stratified subsamples preserving native clinical class prevalence.*

### Fold-Isolated Preprocessing Protocol
1. Exact duplicate rows are removed prior to partitioning (`cardio`: 3,815; `hungarian`: 1; `heart_2020`: 18,078), and non-informative target/constant columns are dropped (`arrhythmia`: 279 → 261 features; `myocardial`: 111 → 107 features).
2. Each cohort is partitioned via stratified sampling into **70% train / 15% validation / 15% untouched holdout test** before any statistical fitting.
3. **1.5× IQR outlier clipping**, **median imputation**, and **min-max scaling** are fit **exclusively on the 70% training split** and applied to validation/test splits.
4. During optimization, inner **3-fold Stratified CV** fits both BMAO univariate feature relevance priors and imbalance resampling strictly inside each inner training fold, keeping validation folds and holdout tests at native prevalence.

---

## License

This project is released under the [MIT License](LICENSE).

## Citation

If you use this code or experimental benchmarks in your research, please cite:

```bibtex
@misc{arramadhan2026imbalance,
  title        = {Imbalance aware joint optimization for cardiovascular disease classification using patience guided multi group search and enhanced binary mayfly feature selection},
  author       = {Ar Ramadhan, Burhanudin Yusuf Abdullah and Junedy, Renaldy and Ramdhani, Adnan Fauzan and Irfanuddin, Muhammad Saifullah},
  year         = {2026},
  howpublished = {\url{https://github.com/AdnanFauzanR/Final-Project-KK-02---Remixing-Metaheuristic}},
  note         = {Software and reproducibility package}
}
```
