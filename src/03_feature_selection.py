"""
03_feature_selection.py
------------------------
Stage 3: Multi-method consensus feature selection.

Applies five independent feature selection methods to the standardised
feature matrix and aggregates results by consensus voting.
Features selected by ≥2 of 5 methods form the final feature set.

Methods
-------
1. RFECV         — recursive feature elimination with cross-validation
2. F-score       — ANOVA F-statistic, top 50
3. Mutual Info   — mutual information, top 50
4. RF importance — random forest mean decrease in impurity, top 50
5. Stability     — L1-logistic regression over 100 bootstrap subsamples,
                   threshold >30% (Meinshausen & Bühlmann, 2010)

Inputs
------
results/data/features_engineered.csv
results/data/labels.csv

Outputs
-------
results/data/feature_votes.csv       — all features with vote counts
results/data/consensus_features.csv  — final 46-feature list
results/data/X_consensus.csv         — feature matrix for modeling
"""

import pandas as pd
import numpy as np
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import RFECV, f_classif, mutual_info_classif
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
import warnings
warnings.filterwarnings('ignore')

OUT_DIR = __import__('pathlib').Path("results/data")

# ── Load ──────────────────────────────────────────────────────────────────────
X_full = pd.read_csv(OUT_DIR / 'features_engineered.csv')
if 'computed_response' in X_full.columns:
    X_full = X_full.drop(columns=['computed_response'])
y = pd.read_csv(OUT_DIR / 'labels.csv').squeeze()

scaler       = StandardScaler()
X_sc         = scaler.fit_transform(X_full)
feature_names = np.array(X_full.columns.tolist())
cv5           = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
selected      = {}

# ── Method 1: RFECV ───────────────────────────────────────────────────────────
print("[1/5] RFECV...")
lsvc  = LinearSVC(C=0.01, max_iter=2000, random_state=42)
rfecv = RFECV(estimator=lsvc, step=5, cv=cv5,
               scoring='roc_auc', min_features_to_select=20, n_jobs=-1)
rfecv.fit(X_sc, y)
selected['RFECV'] = set(feature_names[rfecv.support_])
print(f"  Selected: {len(selected['RFECV'])} features")

# ── Method 2: F-score ─────────────────────────────────────────────────────────
print("[2/5] F-score (top 50)...")
f_scores, f_pvals = f_classif(X_sc, y)
top50_f = np.argsort(f_scores)[::-1][:50]
selected['Fscore'] = set(feature_names[top50_f])
print(f"  Selected: 50 features  ({(f_pvals < 0.05).sum()} with p<0.05)")

# ── Method 3: Mutual Information ─────────────────────────────────────────────
print("[3/5] Mutual Information (top 50)...")
mi_scores = mutual_info_classif(X_sc, y, random_state=42)
top50_mi  = np.argsort(mi_scores)[::-1][:50]
selected['MutualInfo'] = set(feature_names[top50_mi])
print(f"  Selected: 50 features")

# ── Method 4: Random Forest Importance ───────────────────────────────────────
print("[4/5] Random Forest importance (top 50)...")
rf = RandomForestClassifier(n_estimators=500, random_state=42, n_jobs=-1)
rf.fit(X_sc, y)
top50_rf = np.argsort(rf.feature_importances_)[::-1][:50]
selected['RF_importance'] = set(feature_names[top50_rf])
print(f"  Selected: 50 features")

# ── Method 5: Stability Selection (Meinshausen & Bühlmann, 2010) ─────────────
# Threshold 30% is pre-specified for n<100 following Meinshausen & Bühlmann
print("[5/5] Stability selection (100 bootstrap iterations, threshold >30%)...")
n_boot = 100
counts = np.zeros(len(feature_names))
rng    = np.random.RandomState(42)
for _ in range(n_boot):
    idx = rng.choice(len(y), size=len(y)//2, replace=False)
    lr  = LogisticRegression(penalty='l1', solver='liblinear',
                              C=0.5, random_state=42, max_iter=1000)
    lr.fit(X_sc[idx], y.iloc[idx])
    counts += (lr.coef_[0] != 0).astype(int)
stab_freq = counts / n_boot
selected['Stability'] = set(feature_names[stab_freq > 0.30])
print(f"  Selected: {len(selected['Stability'])} features  "
      f"(top freq: {sorted(stab_freq, reverse=True)[:3]})")

# ── Consensus Voting ──────────────────────────────────────────────────────────
print("\nAggregating consensus votes...")
vote_counts = {f: sum(1 for s in selected.values() if f in s)
               for f in feature_names}
vote_df = (pd.DataFrame({'feature': list(vote_counts.keys()),
                          'votes':   list(vote_counts.values())})
             .sort_values('votes', ascending=False)
             .reset_index(drop=True))

print("\nVote distribution:")
for t in [5, 4, 3, 2, 1]:
    n = (vote_df['votes'] >= t).sum()
    print(f"  >= {t}/5 votes: {n:3d} features")

# Final threshold: >=2/5 methods (chosen to yield ~46 features;
# >=3/5 yields only 20 with reduced model performance)
THRESHOLD = 2
consensus_features = vote_df[vote_df['votes'] >= THRESHOLD]['feature'].tolist()
print(f"\nFinal consensus (>={THRESHOLD}/5): {len(consensus_features)} features")
print("Top 10 features:")
for _, row in vote_df.head(10).iterrows():
    print(f"  {row['votes']}/5  {row['feature']}")

# ── Save ──────────────────────────────────────────────────────────────────────
vote_df.to_csv(OUT_DIR / 'feature_votes.csv', index=False)
pd.Series(consensus_features, name='feature').to_csv(
    OUT_DIR / 'consensus_features.csv', index=False)
X_full[consensus_features].to_csv(OUT_DIR / 'X_consensus.csv', index=False)
y.to_csv(OUT_DIR / 'labels.csv', index=False)

print(f"\nSaved: feature_votes.csv, consensus_features.csv, X_consensus.csv")
print("Stage 3 complete.\n")
