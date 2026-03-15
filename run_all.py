"""
run_all.py
----------
Master script for the ATRPred Enhancement pipeline.
Runs all seven stages in sequence and saves all outputs to results/.

Usage:
    python run_all.py

Expected runtime: 15–25 minutes on a standard laptop.
"""

import subprocess
import sys
import time
from pathlib import Path


STAGES = [
    ("01_preprocess.py",        "Data loading and preprocessing"),
    ("02_feature_engineering.py","Feature engineering (374 features)"),
    ("03_feature_selection.py", "Multi-method consensus feature selection"),
    ("04_modeling.py",          "Hyperparameter optimisation and model evaluation"),
    ("05_fpgrowth.py",          "FP-Growth co-expression pattern mining"),
    ("06_leakage_check.py",     "Leakage verification experiment"),
    ("07_figures.py",           "Generating all manuscript figures"),
]


def run_stage(script: str, description: str) -> bool:
    print(f"\n{'='*60}")
    print(f"  {description}")
    print(f"  Script: src/{script}")
    print(f"{'='*60}")
    t0 = time.time()
    result = subprocess.run(
        [sys.executable, f"src/{script}"],
        capture_output=False
    )
    elapsed = time.time() - t0
    if result.returncode != 0:
        print(f"\n[ERROR] Stage failed after {elapsed:.1f}s — aborting pipeline.")
        return False
    print(f"\n[OK] Completed in {elapsed:.1f}s")
    return True


def main():
    # Ensure output directories exist
    for d in ["results/data", "results/models", "results/figures"]:
        Path(d).mkdir(parents=True, exist_ok=True)

    # Check data is present
    data_path = Path("ATRPred/raw_data/ra_tot.txt")
    if not data_path.exists():
        print("ERROR: ATRPred dataset not found.")
        print("Please run:  git clone https://github.com/ShuklaLab/ATRPred.git")
        sys.exit(1)

    print("\nATRPred Enhancement — Full Pipeline")
    print(f"Running {len(STAGES)} stages\n")
    t_start = time.time()

    for script, description in STAGES:
        if not run_stage(script, description):
            sys.exit(1)

    total = time.time() - t_start
    print(f"\n{'='*60}")
    print(f"  Pipeline complete in {total/60:.1f} minutes")
    print(f"  Figures : results/figures/")
    print(f"  Data    : results/data/")
    print(f"  Models  : results/models/")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
