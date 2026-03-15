# Pipeline Description

Detailed description of each stage in the ATRPred Enhancement analysis pipeline.

---

## Stage 1: Preprocessing (`01_preprocess.py`)

**Input**: `ATRPred/raw_data/ra_tot.txt` (R-format, space-separated)

**Steps**:
- Parse R-quoted column names and values
- Drop metadata: StudyID, delDAS, Plate.ID (×4), QC.Warning (×4)
- Exclude 3 patients with missing treatment response → n=86
- Binary label: `nice` column (1 = responder, 0 = non-responder)
- KNN imputation (k=5) for remaining missing protein values (<2%)

**Output**: `data_preprocessed.csv`, `labels.csv`

---

## Stage 2: Feature Engineering (`02_feature_engineering.py`)

**Input**: `data_preprocessed.csv`

**Engineered features** (22 total added to 352 base proteins + 4 clinical = 374):

| Feature type | Count | Description |
|---|---|---|
| Th17hub_score | 1 | Mean NPX of IL13, CXCL1, MMP-1, TNFSF13B |
| Inflam_score | 1 | Mean NPX of IL6, TNF, IL8, MCP-1 |
| OxStress_score | 1 | Mean NPX of SOD2, PRDX1, PRDX3, PRDX5, HO-1, GLO1 |
| CXCL1_PPI_hub | 1 | Mean NPX of STRING interactors: CXCL1, IL13, MMP-1, MCP-2 |
| Polynomial (²) | 5 | CXCL1², FCRL6², KRT19², CCL17², CXCL5² |
| Clinical interactions | 4 | sex×CXCL1, age×DAS28, DAS28×CXCL1, DAS28×Th17hub |
| Aggregates | 4 | Panel-wide mean, SD, max, min |

**Output**: `features_engineered.csv`

---

## Stage 3: Feature Selection (`03_feature_selection.py`)

**Input**: `features_engineered.csv`

**Five independent methods** applied to z-score scaled features:

| Method | Selection |
|---|---|
| RFECV | LinearSVC (C=0.01), step=5, AUC scoring → 43 features |
| F-score | Top 50 by ANOVA F-statistic |
| Mutual Information | Top 50 by MI estimate |
| RF Importance | Top 50 by mean decrease in impurity (500 trees) |
| Stability Selection | L1-logistic, C=0.5, 100 bootstraps, threshold >30% → 8 features |

**Consensus**: Features selected by ≥2/5 methods → **46 features**

Threshold justification: ≥2/5 yields 46 features; ≥3/5 yields only 20 with reduced model performance (AUC 0.839 vs 0.882).

**Output**: `feature_votes.csv`, `consensus_features.csv`, `X_consensus.csv`

---

## Stage 4: Modeling (`04_modeling.py`)

**Input**: `X_consensus.csv`

**Hyperparameter grid search** (5-fold stratified CV, AUC scoring):
- SVM: C ∈ {0.5,1,2,5,10}, γ ∈ {0.001,0.005,0.01,0.05,0.1,scale}, class_weight ∈ {None,balanced,{0:1,1:2},{0:1,1:3}}
- LR: C ∈ {0.01,0.05,0.1,0.5,1,2}, penalty ∈ {l1,l2}, class_weight ∈ {None,balanced}
- RF: n_estimators ∈ {200,500}, max_depth ∈ {3,5,7,None}, max_features ∈ {sqrt,0.3}

**Final SVM params**: C=5, γ=0.005, class_weight={0:1,1:2}

**Evaluation**:
- Single 5-fold (matches ATRPred protocol)
- Repeated 10×5-fold with `RepeatedStratifiedKFold` (stratification preserved)

**Output**: `model_results.csv`, `best_params.txt`

---

## Stage 5: FP-Growth Pattern Mining (`05_fpgrowth.py`)

**Input**: `features_engineered.csv`, `feature_votes.csv`

**Protocol** (leakage-free):
1. Binarise proteins at **training-fold median** (test fold never used)
2. FP-Growth on responder and non-responder training subsets
3. Discriminative lift: lift(P) = supp(P|class) / (supp(P|other) + ε), ε=10⁻⁶
4. Retain patterns with lift ≥ 1.5, |P| ≥ 2
5. Score each patient: fraction of top-30 class-specific patterns matched
6. Add fp_resp_score + fp_nonresp_score → 48 total features

**Parameters**:
- min_support = 0.40 (≥24 of 60 responders, or ≥10 of 24 non-responders per fold)
- max pattern length = 4
- Top-N per class = 30

**Output**: `X_fpgrowth.csv`, `discriminative_patterns.csv`, `model_results_final.csv`

---

## Stage 6: Leakage Verification (`06_leakage_check.py`)

**Purpose**: Quantify AUC inflation from pre-CV pattern mining vs intra-fold mining

| Protocol | Single 5-fold AUC | Repeated CV AUC |
|---|---|---|
| Leaky (patterns from full dataset) | 0.952 | ~0.948 |
| Clean (patterns inside folds) | 0.878 | 0.884 |
| **Inflation** | **+0.074** | **+0.064** |

The genuine FP-Growth contribution is +0.008 over base SVM.

**Output**: `leakage_comparison.csv`

---

## Stage 7: Figures (`07_figures.py`)

Reproduces all five manuscript figures:

| Figure | File | Content |
|---|---|---|
| Fig 1 | `Figure_1_Pipeline.png` | Study pipeline schematic |
| Fig 2 | `Figure_2_Feature_Selection.png` | Consensus votes + pie chart + FP patterns |
| Fig 3 | `Figure_3_ROC_Curves.png` | ROC curves (clean FP-Growth, inside folds) |
| Fig 4 | `Figure_4_Model_Comparison.png` | AUC + overfitting bar charts |
| Fig 5 | `Figure_5_Top_Features.png` | Top 15 features by biological category |
