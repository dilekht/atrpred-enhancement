"""
01_preprocess.py
----------------
Stage 1: Data loading, cleaning, and imputation.

Reads the ATRPred dataset (R-format, space-separated, quoted strings),
strips metadata columns, defines the binary response label per EULAR
criteria (delta DAS28 < -1.2), and imputes missing values with KNN.

Outputs
-------
results/data/data_preprocessed.csv   — cleaned patient-level data
results/data/labels.csv              — binary response labels (1=responder)
"""

import pandas as pd
import numpy as np
from sklearn.impute import KNNImputer
from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────────
DATA_PATH = Path("ATRPred/raw_data/ra_tot.txt")
OUT_DIR   = Path("results/data")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Load ──────────────────────────────────────────────────────────────────────
print("Loading ATRPred dataset...")
df = pd.read_csv(DATA_PATH, sep=r'\s+', quotechar='"', engine='python')

# Strip quotes from column names and string values
df.columns = [c.strip('"') for c in df.columns]
for col in df.select_dtypes(include='object').columns:
    df[col] = df[col].str.strip('"')

print(f"  Raw shape: {df.shape}")

# ── Drop metadata columns ─────────────────────────────────────────────────────
META_COLS = ['StudyID', 'delDAS', 'Plate.ID', 'Plate.ID.1',
             'Plate.ID.2', 'Plate.ID.3',
             'QC.Warning', 'QC.Warning.1', 'QC.Warning.2', 'QC.Warning.3']
df_clean = df.drop(columns=[c for c in META_COLS if c in df.columns])

# ── Response label: nice == 1 means responder (delta DAS28 < -1.2) ────────────
df_clean = df_clean.dropna(subset=['nice'])
df_clean['nice'] = df_clean['nice'].astype(int)
print(f"  After dropping missing response: {df_clean.shape}")
print(f"  Class distribution: {df_clean['nice'].value_counts().to_dict()}")

# ── KNN imputation (k=5) ──────────────────────────────────────────────────────
print("  Running KNN imputation (k=5)...")
imputer = KNNImputer(n_neighbors=5)
df_imp  = pd.DataFrame(
    imputer.fit_transform(df_clean),
    columns=df_clean.columns
)
print(f"  Missing after imputation: {df_imp.isnull().sum().sum()}")

# ── Save ──────────────────────────────────────────────────────────────────────
y = df_imp['nice'].astype(int)
df_imp.to_csv(OUT_DIR / 'data_preprocessed.csv', index=False)
y.to_csv(OUT_DIR / 'labels.csv', index=False)

print(f"  Saved: results/data/data_preprocessed.csv  ({df_imp.shape})")
print(f"  Saved: results/data/labels.csv")
print("Stage 1 complete.\n")
