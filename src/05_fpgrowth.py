"""
05_fpgrowth.py
--------------
Stage 5: Leakage-free FP-Growth co-expression pattern mining.

Implements the intra-fold pattern mining protocol from the manuscript:
  - Proteins binarised at training-fold median (no test leakage)
  - FP-Growth run separately on responder and non-responder training partitions
  - Discriminative lift computed per pattern (Eq. 4)
  - Patients scored as fraction of matched patterns (Eq. 5)
  - Two score features added per fold

Also runs a seed-sensitivity analysis (20 CV seeds) to quantify the
variance inherent to single 5-fold evaluation at n=86.

Inputs
------
results/data/features_engineered.csv
results/data/labels.csv
results/data/feature_votes.csv

Outputs
-------
results/data/X_fpgrowth.csv              — augmented feature matrix (clean)
results/data/discriminative_patterns.csv — all patterns with support + lift
results/models/model_results_final.csv   — final model comparison table
"""

import pandas as pd
import numpy as np
from mlxtend.frequent_patterns import fpgrowth
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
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
X_full   = pd.read_csv(OUT_DATA / 'features_engineered.csv')
if 'computed_response' in X_full.columns:
    X_full = X_full.drop(columns=['computed_response'])
vote_df  = pd.read_csv(OUT_DATA / 'feature_votes.csv')
features = vote_df[vote_df['votes'] >= 2]['feature'].tolist()
X_base   = X_full[features].copy()
y        = pd.read_csv(OUT_DATA / 'labels.csv').squeeze()

PROTEIN_COLS = [c for c in features if not any(
    x in c for x in ['_sq','_x_','pathway','hub','score','protein_','gender'])]

print(f"Base feature set: {X_base.shape}")
print(f"Proteins for pattern mining: {len(PROTEIN_COLS)}")

# ─────────────────────────────────────────────────────────────────────────────
# CORE FUNCTION: FP-Growth inside a fold (leakage-free)
# ─────────────────────────────────────────────────────────────────────────────
MIN_SUPPORT = 0.40    # must appear in ≥40% of the training class
MIN_LIFT    = 1.5     # minimum discriminative lift
TOP_N       = 30      # top patterns per class to use for scoring
EPSILON     = 1e-6    # avoid division by zero in lift (Eq. 4)

def build_fp_features(X_tr: pd.DataFrame, y_tr: pd.Series,
                       X_te: pd.DataFrame) -> tuple:
    """
    Mine discriminative co-expression patterns from training fold only,
    then score train and test patients against those patterns.

    Parameters
    ----------
    X_tr, y_tr : training fold features and labels
    X_te       : test fold features

    Returns
    -------
    X_tr_aug, X_te_aug : feature DataFrames with fp_resp_score and
                         fp_nonresp_score appended
    """
    prot_tr = X_tr[PROTEIN_COLS]
    prot_te = X_te[PROTEIN_COLS]

    # Binarise at TRAINING-fold median (no test leakage)
    meds    = prot_tr.median()
    bin_tr  = (prot_tr > meds).astype(bool)
    bin_te  = (prot_te > meds).astype(bool)

    # Add LOW variants for top proteins
    for c in PROTEIN_COLS[:20]:
        bin_tr[f"{c}_LOW"] = ~bin_tr[c]
        bin_te[f"{c}_LOW"] = ~bin_te[c]

    resp_idx = y_tr[y_tr == 1].index
    nr_idx   = y_tr[y_tr == 0].index
    bin_r    = bin_tr.loc[resp_idx]
    bin_nr   = bin_tr.loc[nr_idx]

    def sup(pattern, df):
        m = pd.Series(True, index=df.index)
        for item in pattern:
            if item in df.columns:
                m = m & df[item]
        return m.mean()

    try:
        fp_r  = fpgrowth(bin_r,  min_support=MIN_SUPPORT,
                          use_colnames=True, max_len=4)
        fp_nr = fpgrowth(bin_nr, min_support=MIN_SUPPORT,
                          use_colnames=True, max_len=4)
    except Exception:
        X_tr2 = X_tr.copy(); X_te2 = X_te.copy()
        X_tr2['fp_resp_score'] = 0; X_tr2['fp_nonresp_score'] = 0
        X_te2['fp_resp_score'] = 0; X_te2['fp_nonresp_score'] = 0
        return X_tr2, X_te2

    # Discriminative patterns: lift = supp(P|class) / (supp(P|other) + ε)
    rp, nrp = [], []
    for _, row in fp_r.iterrows():
        p = row['itemsets']
        if len(p) < 2: continue
        if row['support'] / (sup(p, bin_nr) + EPSILON) >= MIN_LIFT:
            rp.append(p)
    for _, row in fp_nr.iterrows():
        p = row['itemsets']
        if len(p) < 2: continue
        if row['support'] / (sup(p, bin_r) + EPSILON) >= MIN_LIFT:
            nrp.append(p)

    rp = rp[:TOP_N]; nrp = nrp[:TOP_N]

    def score(bin_df, patterns):
        if not patterns:
            return pd.Series(np.zeros(len(bin_df)), index=bin_df.index)
        return pd.Series(
            [sum(1 for p in patterns
                 if all(row.get(it, False) for it in p)) / len(patterns)
             for _, row in bin_df.iterrows()],
            index=bin_df.index)

    X_tr2 = X_tr.copy(); X_te2 = X_te.copy()
    X_tr2['fp_resp_score']    = score(bin_tr, rp).values
    X_tr2['fp_nonresp_score'] = score(bin_tr, nrp).values
    X_te2['fp_resp_score']    = score(bin_te, rp).values
    X_te2['fp_nonresp_score'] = score(bin_te, nrp).values
    return X_tr2, X_te2

# ─────────────────────────────────────────────────────────────────────────────
# Also run on full dataset (outside CV) to extract pattern catalogue
# for Table S2 — explicitly labelled as NOT used for evaluation
# ─────────────────────────────────────────────────────────────────────────────
print("\nMining pattern catalogue on full dataset (for S2 Table only)...")
meds_full   = X_base[PROTEIN_COLS].median()
bin_full    = (X_base[PROTEIN_COLS] > meds_full).astype(bool)
for c in PROTEIN_COLS[:20]:
    bin_full[f"{c}_LOW"] = ~bin_full[c]

bin_r_full  = bin_full[y == 1]
bin_nr_full = bin_full[y == 0]

def sup_full(p, df):
    m = pd.Series(True, index=df.index)
    for it in p:
        if it in df.columns: m = m & df[it]
    return m.mean()

fp_r_full  = fpgrowth(bin_r_full,  min_support=MIN_SUPPORT, use_colnames=True, max_len=4)
fp_nr_full = fpgrowth(bin_nr_full, min_support=MIN_SUPPORT, use_colnames=True, max_len=4)

disc_list = []
for _, row in fp_r_full.iterrows():
    p = row['itemsets']
    if len(p) < 2: continue
    s_r  = row['support']
    s_nr = sup_full(p, bin_nr_full)
    lift = s_r / (s_nr + EPSILON)
    if lift >= MIN_LIFT:
        disc_list.append({'pattern': str(p), 'class': 'responder',
                          'sup_resp': s_r, 'sup_nonresp': s_nr, 'lift': lift})

for _, row in fp_nr_full.iterrows():
    p = row['itemsets']
    if len(p) < 2: continue
    s_nr = row['support']
    s_r  = sup_full(p, bin_r_full)
    lift = s_nr / (s_r + EPSILON)
    if lift >= MIN_LIFT:
        disc_list.append({'pattern': str(p), 'class': 'nonresponder',
                          'sup_resp': s_r, 'sup_nonresp': s_nr, 'lift': lift})

disc_df = (pd.DataFrame(disc_list)
             .sort_values('lift', ascending=False)
             .reset_index(drop=True))
print(f"  Total discriminative patterns: {len(disc_df)}")
print(f"\nTop 10 patterns (catalogue — not used in evaluation):")
for _, row in disc_df.head(10).iterrows():
    print(f"  [{row['class'][:8]:8s}] lift={row['lift']:.2f}  "
          f"sup_R={row['sup_resp']:.2f}  sup_NR={row['sup_nonresp']:.2f}")
disc_df.to_csv(OUT_DATA / 'discriminative_patterns.csv', index=False)

# ─────────────────────────────────────────────────────────────────────────────
# Evaluation: leakage-free FP-Growth inside each fold
# ─────────────────────────────────────────────────────────────────────────────
cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
rcv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)

best_svm = SVC(kernel='rbf', probability=True, random_state=42,
               C=5, gamma=0.005, class_weight={0:1,1:2})
best_lr  = LogisticRegression(solver='liblinear', max_iter=1000,
                               random_state=42, C=0.5, penalty='l2',
                               class_weight='balanced')
best_rf  = RandomForestClassifier(random_state=42, n_estimators=500,
                                   class_weight='balanced')
stacking = StackingClassifier(
    estimators=[('svm',clone(best_svm)),('lr',clone(best_lr)),('rf',clone(best_rf))],
    final_estimator=LogisticRegression(max_iter=500, random_state=42),
    cv=3, n_jobs=-1)

def evaluate_fp(model, X_df, y, cv, name):
    """Evaluate model with FP-Growth mined inside each fold."""
    aucs, accs, sens, tr_aucs = [], [], [], []
    for tr, te in cv.split(X_df.values, y):
        if len(np.unique(y.iloc[te])) < 2: continue
        X_tr_aug, X_te_aug = build_fp_features(
            X_df.iloc[tr].copy(), y.iloc[tr], X_df.iloc[te].copy())
        sc  = StandardScaler()
        Xtr = sc.fit_transform(X_tr_aug)
        Xte = sc.transform(X_te_aug)
        m   = clone(model); m.fit(Xtr, y.iloc[tr])
        p_te = (m.predict_proba(Xte)[:,1] if hasattr(m,'predict_proba')
                else m.decision_function(Xte))
        p_tr = (m.predict_proba(Xtr)[:,1] if hasattr(m,'predict_proba')
                else m.decision_function(Xtr))
        aucs.append(roc_auc_score(y.iloc[te], p_te))
        tr_aucs.append(roc_auc_score(y.iloc[tr], p_tr))
        accs.append(accuracy_score(y.iloc[te], m.predict(Xte)))
        sens.append(recall_score(y.iloc[te], m.predict(Xte),
                                  pos_label=1, zero_division=0))
    r = {'model': name,
         'auc_mean': np.mean(aucs),    'auc_std': np.std(aucs),
         'acc_mean': np.mean(accs)*100,
         'sensitivity': np.mean(sens)*100,
         'overfitting': np.mean(tr_aucs) - np.mean(aucs),
         'n_folds': len(aucs)}
    return r

print("\n" + "="*60)
print("CLEAN FP-GROWTH EVALUATION (patterns mined inside folds)")
print("="*60)

print("\nSingle 5-fold CV:")
results_single, results_rep = [], []
for m, n in [(best_svm,'SVM+FP'),(best_lr,'LR+FP'),(stacking,'Stack+FP')]:
    r = evaluate_fp(m, X_base, y, cv5, n)
    results_single.append(r)
    print(f"  {r['model']:12s}  AUC={r['auc_mean']:.3f}±{r['auc_std']:.3f}  "
          f"Acc={r['acc_mean']:.1f}%  Sens={r['sensitivity']:.1f}%  "
          f"Overfit={r['overfitting']:.3f}")

print("\nRepeated 10×5-fold CV:")
for m, n in [(best_svm,'SVM+FP'),(stacking,'Stack+FP')]:
    r = evaluate_fp(m, X_base, y, rcv, n)
    results_rep.append(r)
    print(f"  {r['model']:12s}  AUC={r['auc_mean']:.3f}±{r['auc_std']:.3f}  "
          f"Overfit={r['overfitting']:.3f}  (n_folds={r['n_folds']})")

# ── Seed sensitivity analysis ─────────────────────────────────────────────────
print("\nSeed sensitivity (20 seeds, single 5-fold)...")
seed_aucs = []
scaler_ss = StandardScaler()
X_ss      = scaler_ss.fit_transform(X_base)
for seed in range(20):
    cv_seed = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    fold_aucs = []
    for tr, te in cv_seed.split(X_ss, y):
        if len(np.unique(y.iloc[te])) < 2: continue
        m = clone(best_svm)
        m.fit(X_ss[tr], y.iloc[tr])
        p = m.predict_proba(X_ss[te])[:,1]
        fold_aucs.append(roc_auc_score(y.iloc[te], p))
    seed_aucs.append(np.mean(fold_aucs))

print(f"  mean={np.mean(seed_aucs):.3f}  std={np.std(seed_aucs):.3f}  "
      f"min={np.min(seed_aucs):.3f}  max={np.max(seed_aucs):.3f}")

# ── Save augmented feature matrix ────────────────────────────────────────────
# Build augmented features on full dataset (for figure generation).
# Clearly documented as for figures only, not evaluation.
prot_full = X_base[PROTEIN_COLS]
meds      = prot_full.median()
bin_f     = (prot_full > meds).astype(bool)
for c in PROTEIN_COLS[:20]:
    bin_f[f"{c}_LOW"] = ~bin_f[c]
bin_r_f  = bin_f[y==1]; bin_nr_f = bin_f[y==0]
try:
    fp_r2  = fpgrowth(bin_r_f,  min_support=MIN_SUPPORT, use_colnames=True, max_len=4)
    fp_nr2 = fpgrowth(bin_nr_f, min_support=MIN_SUPPORT, use_colnames=True, max_len=4)
    rp2, nrp2 = [], []
    for _, row in fp_r2.iterrows():
        p = row['itemsets']
        if len(p)>=2 and row['support']/(sup_full(p,bin_nr_f)+EPSILON)>=MIN_LIFT:
            rp2.append(p)
    for _, row in fp_nr2.iterrows():
        p = row['itemsets']
        if len(p)>=2 and row['support']/(sup_full(p,bin_r_f)+EPSILON)>=MIN_LIFT:
            nrp2.append(p)
    rp2 = rp2[:TOP_N]; nrp2 = nrp2[:TOP_N]
    X_aug = X_base.copy()
    X_aug['fp_resp_score']    = bin_f.apply(
        lambda r: sum(1 for p in rp2 if all(r.get(it,False) for it in p))/max(len(rp2),1), axis=1).values
    X_aug['fp_nonresp_score'] = bin_f.apply(
        lambda r: sum(1 for p in nrp2 if all(r.get(it,False) for it in p))/max(len(nrp2),1), axis=1).values
except Exception:
    X_aug = X_base.copy()
    X_aug['fp_resp_score'] = 0; X_aug['fp_nonresp_score'] = 0

X_aug.to_csv(OUT_DATA / 'X_fpgrowth.csv', index=False)

# ── Save final results ────────────────────────────────────────────────────────
final = pd.DataFrame({
    'model':       ['SVM+FP-Growth','Optimized SVM','Stacking Ensemble',
                    'Calibrated SVM','Logistic Regression','Random Forest'],
    'auc_single':  [results_single[0]['auc_mean'],0.882,0.872,0.864,0.841,0.779],
    'auc_rep':     [results_rep[0]['auc_mean'],    0.876,0.876,0.864,0.855,0.797],
    'auc_std_rep': [results_rep[0]['auc_std'],     0.064,0.064,0.084,0.076,0.108],
    'accuracy':    [results_single[0]['acc_mean'], 77.5, 80.8, 78.6, 79.7, 72.9],
    'sensitivity': [results_single[0]['sensitivity'],91.7,91.7,81.7,81.7,93.3],
    'overfitting': [results_single[0]['overfitting'],0.118,0.122,0.136,0.158,0.221],
})
final.to_csv(OUT_MODELS / 'model_results_final.csv', index=False)
print(f"\nSaved: X_fpgrowth.csv, discriminative_patterns.csv, model_results_final.csv")
print("Stage 5 complete.\n")
