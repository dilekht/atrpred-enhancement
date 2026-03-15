"""
06_leakage_check.py
-------------------
Stage 6: Leakage verification experiment (manuscript Section 2.6).

Compares two FP-Growth evaluation protocols side-by-side:
  (a) LEAKY  — patterns mined on full dataset before CV splitting
  (b) CLEAN  — patterns mined inside each CV fold (leakage-free)

This experiment quantifies the AUC inflation attributable to pre-CV
pattern mining and confirms the genuine FP-Growth contribution (+0.008).
Results are reported in the manuscript's Leakage Verification subsection.

Inputs
------
results/data/X_fpgrowth.csv     (leaky augmented features, from Stage 5)
results/data/X_consensus.csv    (clean base features)
results/data/labels.csv

Outputs
-------
results/models/leakage_comparison.csv   — leaky vs clean AUC table
"""

import pandas as pd
import numpy as np
from mlxtend.frequent_patterns import fpgrowth
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.base import clone
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

OUT_DATA   = Path("results/data")
OUT_MODELS = Path("results/models")

# ── Load ──────────────────────────────────────────────────────────────────────
X_leaky = pd.read_csv(OUT_DATA / 'X_fpgrowth.csv')   # patterns pre-computed
X_clean = pd.read_csv(OUT_DATA / 'X_consensus.csv')   # base features only
y       = pd.read_csv(OUT_DATA / 'labels.csv').squeeze()

PROTEIN_COLS = [c for c in X_clean.columns if not any(
    x in c for x in ['_sq','_x_','pathway','hub','score','protein_','gender'])]

cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
rcv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)
svm = SVC(kernel='rbf', probability=True, random_state=42,
          C=5, gamma=0.005, class_weight={0:1,1:2})

MIN_SUPPORT = 0.40; MIN_LIFT = 1.5; TOP_N = 30; EPSILON = 1e-6

# ── Helper: FP inside fold ────────────────────────────────────────────────────
def build_fp_features(X_tr, y_tr, X_te):
    prot_tr = X_tr[PROTEIN_COLS]; prot_te = X_te[PROTEIN_COLS]
    meds    = prot_tr.median()
    bin_tr  = (prot_tr > meds).astype(bool)
    bin_te  = (prot_te > meds).astype(bool)
    for c in PROTEIN_COLS[:20]:
        bin_tr[f"{c}_LOW"] = ~bin_tr[c]; bin_te[f"{c}_LOW"] = ~bin_te[c]
    bin_r  = bin_tr.loc[y_tr[y_tr==1].index]
    bin_nr = bin_tr.loc[y_tr[y_tr==0].index]
    def sup(p, df):
        m = pd.Series(True, index=df.index)
        for it in p:
            if it in df.columns: m = m & df[it]
        return m.mean()
    try:
        fp_r  = fpgrowth(bin_r,  min_support=MIN_SUPPORT, use_colnames=True, max_len=4)
        fp_nr = fpgrowth(bin_nr, min_support=MIN_SUPPORT, use_colnames=True, max_len=4)
    except Exception:
        X_tr2 = X_tr.copy(); X_te2 = X_te.copy()
        X_tr2['fp_r']=0; X_tr2['fp_nr']=0; X_te2['fp_r']=0; X_te2['fp_nr']=0
        return X_tr2, X_te2
    rp, nrp = [], []
    for _, row in fp_r.iterrows():
        p=row['itemsets']
        if len(p)>=2 and row['support']/(sup(p,bin_nr)+EPSILON)>=MIN_LIFT: rp.append(p)
    for _, row in fp_nr.iterrows():
        p=row['itemsets']
        if len(p)>=2 and row['support']/(sup(p,bin_r)+EPSILON)>=MIN_LIFT: nrp.append(p)
    rp=rp[:TOP_N]; nrp=nrp[:TOP_N]
    def score(df, pats):
        if not pats: return pd.Series(np.zeros(len(df)), index=df.index)
        return pd.Series([sum(1 for p in pats if all(row.get(it,False) for it in p))/len(pats)
                          for _,row in df.iterrows()], index=df.index)
    X_tr2=X_tr.copy(); X_te2=X_te.copy()
    X_tr2['fp_r']=score(bin_tr,rp).values; X_tr2['fp_nr']=score(bin_tr,nrp).values
    X_te2['fp_r']=score(bin_te,rp).values; X_te2['fp_nr']=score(bin_te,nrp).values
    return X_tr2, X_te2

# ── Evaluate: leaky protocol ──────────────────────────────────────────────────
def eval_standard(X_df, y, cv, name):
    sc = StandardScaler(); X_sc = sc.fit_transform(X_df)
    aucs = []
    for tr, te in cv.split(X_sc, y):
        if len(np.unique(y.iloc[te])) < 2: continue
        sc2 = StandardScaler()
        m   = clone(svm)
        m.fit(sc2.fit_transform(X_df.values[tr]), y.iloc[tr])
        p = m.predict_proba(sc2.transform(X_df.values[te]))[:,1]
        aucs.append(roc_auc_score(y.iloc[te], p))
    return {'name': name, 'auc': np.mean(aucs), 'std': np.std(aucs), 'n': len(aucs)}

# ── Evaluate: clean protocol ──────────────────────────────────────────────────
def eval_clean(X_df, y, cv, name):
    aucs = []
    for tr, te in cv.split(X_df.values, y):
        if len(np.unique(y.iloc[te])) < 2: continue
        X_tr_aug, X_te_aug = build_fp_features(
            X_df.iloc[tr].copy(), y.iloc[tr], X_df.iloc[te].copy())
        sc = StandardScaler()
        m  = clone(svm)
        m.fit(sc.fit_transform(X_tr_aug), y.iloc[tr])
        p = m.predict_proba(sc.transform(X_te_aug))[:,1]
        aucs.append(roc_auc_score(y.iloc[te], p))
    return {'name': name, 'auc': np.mean(aucs), 'std': np.std(aucs), 'n': len(aucs)}

print("="*60)
print("LEAKAGE VERIFICATION EXPERIMENT")
print("="*60)

rows = []
print("\nLeaky protocol (patterns from full dataset — INFLATED):")
for cv_obj, label in [(cv5,'single 5-fold'),(rcv,'repeated CV')]:
    r = eval_standard(X_leaky, y, cv_obj, f"Leaky [{label}]")
    rows.append({'protocol':'leaky','cv':label,'auc':r['auc'],'std':r['std'],'n':r['n']})
    print(f"  {r['name']:30s}  AUC={r['auc']:.3f} ± {r['std']:.3f}")

print("\nClean protocol (patterns mined inside folds — HONEST):")
for cv_obj, label in [(cv5,'single 5-fold'),(rcv,'repeated CV')]:
    r = eval_clean(X_clean, y, cv_obj, f"Clean [{label}]")
    rows.append({'protocol':'clean','cv':label,'auc':r['auc'],'std':r['std'],'n':r['n']})
    print(f"  {r['name']:30s}  AUC={r['auc']:.3f} ± {r['std']:.3f}")

leaky_rep = next(r['auc'] for r in rows if r['protocol']=='leaky' and r['cv']=='repeated CV')
clean_rep = next(r['auc'] for r in rows if r['protocol']=='clean' and r['cv']=='repeated CV')
inflation = leaky_rep - clean_rep
print(f"\nAUC inflation from leakage: {inflation:.3f}  "
      f"({100*inflation/clean_rep:.1f}% relative)")
print(f"Genuine FP-Growth contribution: {clean_rep - 0.876:+.3f} over base SVM")

pd.DataFrame(rows).to_csv(OUT_MODELS / 'leakage_comparison.csv', index=False)
print("\nSaved: results/models/leakage_comparison.csv")
print("Stage 6 complete.\n")
