"""
02_feature_engineering.py
--------------------------
Stage 2: Biological pathway-informed feature engineering.

Expands the base 356 variables (352 proteins + 4 clinical) to 374
candidate features through five strategies:
  1. Th17-associated inflammatory hub score (Eq. 1 in manuscript)
  2. Inflammatory response score (Eq. 2)
  3. Oxidative stress score (Eq. 3)
  4. CXCL1 PPI network hub score
  5. Polynomial transformations (squared terms)
  6. Clinical interaction terms
  7. Panel-wide statistical aggregates

Inputs
------
results/data/data_preprocessed.csv

Outputs
-------
results/data/features_engineered.csv  — full engineered feature matrix
results/data/labels.csv               — binary response labels (unchanged)
"""

import pandas as pd
import numpy as np
from pathlib import Path

OUT_DIR = Path("results/data")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Load ──────────────────────────────────────────────────────────────────────
df = pd.read_csv(OUT_DIR / 'data_preprocessed.csv')
y  = pd.read_csv(OUT_DIR / 'labels.csv').squeeze()

# Remove leakage column if present (delDAS-derived)
if 'computed_response' in df.columns:
    df = df.drop(columns=['computed_response'])

CLINICAL_COLS = ['male', 'age', 'dd', 'BLDAS']
PROTEIN_COLS  = [c for c in df.columns
                 if c not in CLINICAL_COLS + ['nice']]

X = df[CLINICAL_COLS + PROTEIN_COLS].copy()
print(f"Base features: {X.shape[1]}  ({len(CLINICAL_COLS)} clinical + {len(PROTEIN_COLS)} proteins)")

# ── 1. Th17-associated inflammatory hub score (manuscript Eq. 1) ──────────────
# Proteins: CXCL1, MMP-1, IL13 (canonical IL-17A targets) + TNFSF13B (BAFF,
# co-upregulated with IL-17 pathway in RA synovium; see Methods).
il17_proteins = ['IL13', 'CXCL1', 'MMP.1', 'TNFSF13B']
avail = [p for p in il17_proteins if p in X.columns]
X['Th17hub_score'] = X[avail].mean(axis=1)
print(f"  Th17hub_score: proteins used = {avail}")

# ── 2. Inflammatory response score (Eq. 2) ───────────────────────────────────
inflam = ['IL6', 'TNF', 'IL8', 'MCP.1']
avail  = [p for p in inflam if p in X.columns]
if avail:
    X['Inflam_score'] = X[avail].mean(axis=1)
print(f"  Inflam_score: proteins used = {avail}")

# ── 3. Oxidative stress score (Eq. 3) ────────────────────────────────────────
ox = ['SOD2', 'PRDX1', 'PRDX3', 'PRDX5', 'HO.1', 'GLO1']
avail = [p for p in ox if p in X.columns]
if avail:
    X['OxStress_score'] = X[avail].mean(axis=1)
print(f"  OxStress_score: proteins used = {avail}")

# ── 4. CXCL1 PPI hub score ───────────────────────────────────────────────────
# Curated from STRING (confidence ≥0.7) for RA-relevant CXCL1 interactors
# that are measured on the Olink panels (see Methods).
ppi = ['CXCL1', 'IL13', 'MMP.1', 'MCP.2']
avail = [p for p in ppi if p in X.columns]
if avail:
    X['CXCL1_PPI_hub'] = X[avail].mean(axis=1)
print(f"  CXCL1_PPI_hub: proteins used = {avail}")

# ── 5. Polynomial transformations (squared) ──────────────────────────────────
POLY_TARGETS = ['CXCL1', 'FCRL6', 'KRT19', 'CCL17', 'CXCL5']
added_poly = []
for p in POLY_TARGETS:
    if p in X.columns:
        X[f'{p}_sq'] = X[p] ** 2
        added_poly.append(f'{p}_sq')
print(f"  Polynomial features added: {added_poly}")

# ── 6. Clinical interaction terms ────────────────────────────────────────────
if 'CXCL1' in X.columns:
    X['gender_x_CXCL1']  = X['male']  * X['CXCL1']
    X['age_x_BLDAS']      = X['age']   * X['BLDAS']
    X['BLDAS_x_CXCL1']   = X['BLDAS'] * X['CXCL1']
    X['BLDAS_x_IL17pwy']  = X['BLDAS'] * X['Th17hub_score']
print("  Clinical interaction terms added.")

# ── 7. Statistical aggregate features ────────────────────────────────────────
X['protein_mean'] = X[PROTEIN_COLS].mean(axis=1)
X['protein_std']  = X[PROTEIN_COLS].std(axis=1)
X['protein_max']  = X[PROTEIN_COLS].max(axis=1)
X['protein_min']  = X[PROTEIN_COLS].min(axis=1)
print("  Statistical aggregate features added.")

# ── Summary ───────────────────────────────────────────────────────────────────
engineered = X.shape[1] - len(PROTEIN_COLS) - len(CLINICAL_COLS)
print(f"\nFinal feature matrix: {X.shape}")
print(f"  Base proteins:       {len(PROTEIN_COLS)}")
print(f"  Clinical:            {len(CLINICAL_COLS)}")
print(f"  Engineered:          {engineered}")

# ── Save ──────────────────────────────────────────────────────────────────────
X.to_csv(OUT_DIR / 'features_engineered.csv', index=False)
y.to_csv(OUT_DIR / 'labels.csv', index=False)
print(f"  Saved: results/data/features_engineered.csv")
print("Stage 2 complete.\n")
