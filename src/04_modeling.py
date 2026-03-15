"""
04_modeling.py
--------------
Stage 4: Hyperparameter optimisation and model evaluation.

Evaluates five model classes using:
  - Grid search over hyperparameters (5-fold CV, AUC scoring)
  - Class weight included in grid search for all models
  - Single 5-fold CV (matches ATRPred protocol for direct comparison)
  - Repeated 10×5-fold CV with RepeatedStratifiedKFold
    (stratification preserved across all repetitions)

Models
------
SVM (RBF), Logistic Regression, Random Forest, Calibrated SVM, Stacking

Inputs
------
results/data/X_consensus.csv
results/data/labels.csv

Outputs
-------
results/models/model_results.csv   — all performance metrics
results/models/best_params.txt     — best hyperparameters per model
"""

import pandas as pd
import numpy as np
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import (StratifiedKFold, GridSearchCV,
                                      RepeatedStratifiedKFold)
from sklearn.metrics import roc_auc_score, accuracy_score, recall_score
from sklearn.base import clone
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

OUT_DATA   = Path("results/data")
OUT_MODELS = Path("results/models")
OUT_MODELS.mkdir(parents=True, exist_ok=True)

# ── Load ──────────────────────────────────────────────────────────────────────
X = pd.read_csv(OUT_DATA / 'X_consensus.csv')
y = pd.read_csv(OUT_DATA / 'labels.csv').squeeze()
print(f"Dataset: {X.shape}  |  class dist: {y.value_counts().to_dict()}")

scaler = StandardScaler()
X_sc   = scaler.fit_transform(X)
cv5    = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
# RepeatedStratifiedKFold preserves class ratio in every fold of every repeat
rcv    = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)

# ── Clone-safe evaluator ──────────────────────────────────────────────────────
def evaluate(model, X_sc, y, cv, name, label=""):
    aucs, accs, sens, tr_aucs = [], [], [], []
    for tr, te in cv.split(X_sc, y):
        if len(np.unique(y.iloc[te])) < 2:
            continue
        m = clone(model)
        m.fit(X_sc[tr], y.iloc[tr])
        p_te = (m.predict_proba(X_sc[te])[:, 1] if hasattr(m, 'predict_proba')
                else m.decision_function(X_sc[te]))
        p_tr = (m.predict_proba(X_sc[tr])[:, 1] if hasattr(m, 'predict_proba')
                else m.decision_function(X_sc[tr]))
        aucs.append(roc_auc_score(y.iloc[te], p_te))
        tr_aucs.append(roc_auc_score(y.iloc[tr], p_tr))
        accs.append(accuracy_score(y.iloc[te], m.predict(X_sc[te])))
        sens.append(recall_score(y.iloc[te], m.predict(X_sc[te]),
                                  pos_label=1, zero_division=0))
    tag = f" [{label}]" if label else ""
    r = {'model': name + tag,
         'auc_mean': np.mean(aucs),    'auc_std': np.std(aucs),
         'acc_mean': np.mean(accs)*100, 'acc_std': np.std(accs)*100,
         'sensitivity': np.mean(sens)*100,
         'overfitting': np.mean(tr_aucs) - np.mean(aucs),
         'n_folds': len(aucs)}
    return r

def print_result(r):
    print(f"  {r['model']:28s}  AUC={r['auc_mean']:.3f}±{r['auc_std']:.3f}  "
          f"Acc={r['acc_mean']:.1f}%  Sens={r['sensitivity']:.1f}%  "
          f"Overfit={r['overfitting']:.3f}  (n={r['n_folds']})")

# ── Grid search ───────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("HYPERPARAMETER OPTIMISATION (5-fold CV, AUC scoring)")
print("="*60)

# SVM — class_weight is part of the grid search
svm_search = GridSearchCV(
    SVC(kernel='rbf', probability=True, random_state=42),
    {'C':            [0.5, 1.0, 2.0, 5.0, 10.0],
     'gamma':        [0.001, 0.005, 0.01, 0.05, 0.1, 'scale'],
     'class_weight': [None, 'balanced', {0:1,1:2}, {0:1,1:3}]},
    cv=cv5, scoring='roc_auc', n_jobs=-1, refit=True)
svm_search.fit(X_sc, y)
print(f"SVM best: {svm_search.best_params_}  AUC={svm_search.best_score_:.3f}")

lr_search = GridSearchCV(
    LogisticRegression(solver='liblinear', max_iter=1000, random_state=42),
    {'C':            [0.01, 0.05, 0.1, 0.5, 1.0, 2.0],
     'penalty':      ['l1', 'l2'],
     'class_weight': [None, 'balanced']},
    cv=cv5, scoring='roc_auc', n_jobs=-1)
lr_search.fit(X_sc, y)
print(f"LR  best: {lr_search.best_params_}  AUC={lr_search.best_score_:.3f}")

rf_search = GridSearchCV(
    RandomForestClassifier(random_state=42),
    {'n_estimators': [200, 500],
     'max_depth':    [3, 5, 7, None],
     'max_features': ['sqrt', 0.3],
     'class_weight': [None, 'balanced']},
    cv=cv5, scoring='roc_auc', n_jobs=-1)
rf_search.fit(X_sc, y)
print(f"RF  best: {rf_search.best_params_}  AUC={rf_search.best_score_:.3f}")

# Save best params
with open(OUT_MODELS / 'best_params.txt', 'w') as f:
    f.write(f"SVM: {svm_search.best_params_}  AUC={svm_search.best_score_:.4f}\n")
    f.write(f"LR:  {lr_search.best_params_}  AUC={lr_search.best_score_:.4f}\n")
    f.write(f"RF:  {rf_search.best_params_}  AUC={rf_search.best_score_:.4f}\n")

# ── Build final models ────────────────────────────────────────────────────────
best_svm  = SVC(kernel='rbf', probability=True, random_state=42,
                **svm_search.best_params_)
best_lr   = LogisticRegression(solver='liblinear', max_iter=1000,
                                random_state=42, **lr_search.best_params_)
best_rf   = RandomForestClassifier(random_state=42, **rf_search.best_params_)
calib_svm = CalibratedClassifierCV(clone(best_svm), cv=3, method='isotonic')
stacking  = StackingClassifier(
    estimators=[('svm', clone(best_svm)),
                ('lr',  clone(best_lr)),
                ('rf',  clone(best_rf))],
    final_estimator=LogisticRegression(max_iter=500, random_state=42),
    cv=3, n_jobs=-1)

# ── Evaluate: single 5-fold (matches ATRPred protocol) ───────────────────────
print("\n" + "="*60)
print("EVALUATION — Single 5-fold CV (ATRPred protocol)")
print("="*60)
results_single = []
for m, n in [(best_svm,'Optimized SVM'),(best_lr,'Logistic Regression'),
             (best_rf,'Random Forest'),(calib_svm,'Calibrated SVM'),
             (stacking,'Stacking Ensemble')]:
    r = evaluate(m, X_sc, y, cv5, n, 'single CV')
    results_single.append(r); print_result(r)

# ── Evaluate: repeated CV (honest estimate) ───────────────────────────────────
print("\n" + "="*60)
print("EVALUATION — Repeated 10×5-fold CV (honest estimate)")
print("="*60)
results_rep = []
for m, n in [(best_svm,'Optimized SVM'),(best_lr,'Logistic Regression'),
             (best_rf,'Random Forest'),(calib_svm,'Calibrated SVM'),
             (stacking,'Stacking Ensemble')]:
    r = evaluate(m, X_sc, y, rcv, n, 'repeated CV')
    results_rep.append(r); print_result(r)

# ── Summary ───────────────────────────────────────────────────────────────────
all_results = results_single + results_rep
res_df = pd.DataFrame(all_results)
best   = res_df[res_df['model'].str.contains('repeated')].sort_values(
    'auc_mean', ascending=False).iloc[0]

print(f"\nBest model (repeated CV): {best['model']}")
print(f"AUC:          {best['auc_mean']:.3f} ± {best['auc_std']:.3f}")
print(f"vs ATRPred:   {best['auc_mean'] - 0.860:+.3f}")

res_df.to_csv(OUT_MODELS / 'model_results.csv', index=False)
print(f"\nSaved: results/models/model_results.csv")
print("Stage 4 complete.\n")
