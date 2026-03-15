# ATRPred Enhancement

**Biological pathway integration, multi-method consensus feature selection, and co-expression pattern mining improve prediction of anti-TNF treatment response in rheumatoid arthritis**

Tahar Dilekh¹², Malika Boumechache¹, Issam Malki³, Samy Slimani⁴

¹ Computer Sciences, University of Batna 2, Algeria  
² LAMIE Laboratory, University of Batna 2, Algeria  
³ University of Westminster, London, UK  
⁴ Rheumatology Clinic, Batna, Algeria  

---

## Overview

This repository contains the complete reproducible analysis pipeline for our enhanced machine learning model for predicting anti-TNF treatment response in rheumatoid arthritis (RA). We build upon the publicly available [ATRPred dataset](https://github.com/ShuklaLab/ATRPred) and introduce four methodological innovations over the original ATRPred tool (AUC 0.860):

1. **Biological pathway-informed feature engineering** — 352 proteins → 374 candidate features including Th17-associated hub scores, PPI network features, polynomial transformations, and clinical interaction terms
2. **Multi-method consensus feature selection** — five independent methods (RFECV, F-score, mutual information, random forest importance, stability selection) → 46 features
3. **Systematic hyperparameter optimisation** — grid search across five model classes
4. **Leakage-free FP-Growth co-expression pattern mining** — discriminative patterns mined inside each CV fold, verified by a dedicated leakage experiment

**Best model: SVM + FP-Growth**  
AUC = 0.884 ± 0.073 (repeated 10×5-fold CV) | Sensitivity = 90.0% | Overfitting = 0.116

---

## Repository Structure

```
atrpred-enhancement/
├── README.md
├── requirements.txt
├── run_all.py                  # Master script — runs full pipeline end-to-end
│
├── src/
│   ├── 01_preprocess.py        # Data loading, cleaning, KNN imputation
│   ├── 02_feature_engineering.py  # Pathway scores, PPI, polynomials, interactions
│   ├── 03_feature_selection.py    # 5-method consensus feature selection
│   ├── 04_modeling.py             # Hyperparameter optimisation + model evaluation
│   ├── 05_fpgrowth.py             # FP-Growth pattern mining (leakage-free)
│   ├── 06_leakage_check.py        # Leakage verification experiment
│   └── 07_figures.py              # Reproduce all 5 manuscript figures
│
├── results/                    # Output directory (created on first run)
│   ├── data/                   # Intermediate data files
│   ├── models/                 # Saved model results
│   └── figures/                # All manuscript figures (PNG)
│
└── docs/
    └── pipeline_description.md # Detailed methods description
```

---

## Quick Start

### 1. Clone the repository and get the data

```bash
git clone https://github.com/dilekht/atrpred-enhancement.git
cd atrpred-enhancement

# Clone the ATRPred dataset (required)
git clone https://github.com/ShuklaLab/ATRPred.git
```

### 2. Create a virtual environment and install dependencies

```bash
python -m venv venv
# Linux/Mac:
source venv/bin/activate
# Windows:
venv\Scripts\activate

pip install -r requirements.txt
```

### 3. Run the full pipeline

```bash
python run_all.py
```

This runs all seven stages in sequence and saves all outputs to `results/`.  
Expected runtime: **15–25 minutes** on a standard laptop.

### 4. Run individual stages

```bash
python src/01_preprocess.py
python src/02_feature_engineering.py
python src/03_feature_selection.py
python src/04_modeling.py
python src/05_fpgrowth.py
python src/06_leakage_check.py
python src/07_figures.py
```

---

## Requirements

- Python ≥ 3.10
- See `requirements.txt` for full dependency list

Key packages: `scikit-learn`, `mlxtend`, `xgboost`, `imbalanced-learn`, `pandas`, `numpy`, `matplotlib`, `seaborn`, `optuna`

---

## Data

The ATRPred dataset (`ra_tot.txt`) must be placed at `ATRPred/raw_data/ra_tot.txt` (achieved by running `git clone https://github.com/ShuklaLab/ATRPred.git` in the project root).

- **Source**: Prasad et al. (2022), *Scientific Reports*
- **Cohort**: 89 RA patients (86 after exclusions), 352 Olink PEA proteins, 4 clinical variables
- **Ethics**: ORECNI reference 13/NI/0219

---

## Reproducing Manuscript Results

All figures and tables in the manuscript are reproduced exactly by running `python run_all.py`. Key outputs:

| File | Content |
|------|---------|
| `results/figures/Figure_1_Pipeline.png` | Study pipeline |
| `results/figures/Figure_2_Feature_Selection.png` | Consensus selection + FP-Growth patterns |
| `results/figures/Figure_3_ROC_Curves.png` | ROC curves vs ATRPred |
| `results/figures/Figure_4_Model_Comparison.png` | AUC + overfitting comparison |
| `results/figures/Figure_5_Top_Features.png` | Top 15 features by category |
| `results/models/model_results_final.csv` | All model performance metrics |
| `results/data/discriminative_patterns.csv` | All 172 FP-Growth patterns with lift |
| `results/data/feature_votes.csv` | Feature consensus votes |

---

## Citation

If you use this code, please cite:

```
Dilekh T, Boumechache M, Malki I, Slimani S.
Biological pathway integration, multi-method consensus feature selection,
and co-expression pattern mining improve prediction of anti-TNF treatment
response in rheumatoid arthritis.
PLOS Computational Biology, 2025.
```

And the original ATRPred dataset:

```
Prasad B, et al. ATRPred: a machine learning based tool for clinical
decision of anti-TNF treatment in rheumatoid arthritis patients.
Scientific Reports, 2022;12:1–13.
```

---

## License

MIT License. See `LICENSE` for details.

## Contact

Tahar Dilekh — tahar.dilekh@univ-batna2.dz
