#!/usr/bin/env python3
"""
Verification script to test the updated ML benchmark implementation.
Run this BEFORE executing the full notebook to catch any issues.
"""

import sys
from pathlib import Path
import numpy as np

# Add project utils
scripts_path = Path("../../scripts")
sys.path.insert(0, str(scripts_path.resolve()))

from utils.interpret_model_utils import (
    kfold_cv,
    loocv,
    kfold_cv_with_pca,
    loocv_with_pca,
    evaluate_predictions
)

print("="*80)
print("VERIFICATION: ML Benchmark Implementation")
print("="*80)

# Test data
np.random.seed(42)
X_small = np.random.randn(20, 10)  # Small dimensionality
X_large = np.random.randn(20, 100)  # Large dimensionality
y = np.abs(np.random.randn(20)) + 0.5

print("\n1. Testing dummy models with kfold_cv (raw embeddings)...")
for dummy_type in ['dummy_mean', 'dummy_median']:
    try:
        result = kfold_cv(X_small, y, k=5, model_type=dummy_type)
        metrics = evaluate_predictions(result['y_true'], result['y_pred'])
        print(f"   {dummy_type}: R²={metrics['r2']:.3f} ✓")

        # Verify R² is close to 0 (within numerical precision)
        if abs(metrics['r2']) > 0.2:
            print(f"      ⚠️  WARNING: R² should be ≈0, got {metrics['r2']:.3f}")
    except Exception as e:
        print(f"   {dummy_type}: ✗ FAILED - {str(e)}")

print("\n2. Testing dummy models with loocv (raw embeddings)...")
for dummy_type in ['dummy_mean', 'dummy_median']:
    try:
        result = loocv(X_small, y, model_type=dummy_type)
        metrics = evaluate_predictions(result['y_true'], result['y_pred'])
        print(f"   {dummy_type}: R²={metrics['r2']:.3f} ✓")
    except Exception as e:
        print(f"   {dummy_type}: ✗ FAILED - {str(e)}")

print("\n3. Testing dummy models with kfold_cv_with_pca...")
for dummy_type in ['dummy_mean', 'dummy_median']:
    try:
        result = kfold_cv_with_pca(X_large, y, k=5, n_components=3, model_type=dummy_type)
        metrics = evaluate_predictions(result['y_true'], result['y_pred'])
        print(f"   {dummy_type}: R²={metrics['r2']:.3f} ✓")
    except Exception as e:
        print(f"   {dummy_type}: ✗ FAILED - {str(e)}")

print("\n4. Testing dummy models with loocv_with_pca...")
for dummy_type in ['dummy_mean', 'dummy_median']:
    try:
        result = loocv_with_pca(X_large, y, n_components=3, model_type=dummy_type)
        metrics = evaluate_predictions(result['y_true'], result['y_pred'])
        print(f"   {dummy_type}: R²={metrics['r2']:.3f} ✓")
    except Exception as e:
        print(f"   {dummy_type}: ✗ FAILED - {str(e)}")

print("\n5. Testing ML models on raw embeddings...")
for model_type in ['ridge', 'lasso', 'rf']:
    try:
        result = kfold_cv(X_large, y, k=5, model_type=model_type)
        metrics = evaluate_predictions(result['y_true'], result['y_pred'])
        print(f"   {model_type}: R²={metrics['r2']:.3f} ✓")
    except Exception as e:
        print(f"   {model_type}: ✗ FAILED - {str(e)}")

print("\n6. Testing ML models with PCA...")
for model_type in ['ridge', 'lasso']:
    try:
        result = kfold_cv_with_pca(X_large, y, k=5, n_components=3, model_type=model_type)
        metrics = evaluate_predictions(result['y_true'], result['y_pred'])
        print(f"   {model_type}: R²={metrics['r2']:.3f} ✓")
    except Exception as e:
        print(f"   {model_type}: ✗ FAILED - {str(e)}")

print("\n7. Checking notebook structure...")
try:
    import json
    notebook_path = Path("2_posthoc_ml_benchmark.ipynb")
    with open(notebook_path, 'r') as f:
        nb = json.load(f)

    n_cells = len(nb['cells'])
    print(f"   Total cells: {n_cells}")

    # Count code cells
    code_cells = sum(1 for cell in nb['cells'] if cell['cell_type'] == 'code')
    markdown_cells = sum(1 for cell in nb['cells'] if cell['cell_type'] == 'markdown')
    print(f"   Code cells: {code_cells}")
    print(f"   Markdown cells: {markdown_cells}")

    # Check for expected sections
    all_source = '\n'.join([''.join(cell.get('source', [])) for cell in nb['cells']])

    expected_sections = [
        "2A. Baseline Models",
        "2B. ML Models on PCA-Reduced Features",
        "2C. ML Models on Raw Embeddings",
        "2D. Combine All Results",
        "3A. Baseline Models",
        "3B. ML Models on PCA Features",
        "3C. ML Models on Raw Embeddings",
        "3D. Combine All Results",
        "PCA vs Raw Embedding Comparison",
        "Final Interpretation"
    ]

    for section in expected_sections:
        if section in all_source:
            print(f"   ✓ Found section: {section}")
        else:
            print(f"   ✗ Missing section: {section}")

except Exception as e:
    print(f"   ✗ FAILED - {str(e)}")

print("\n" + "="*80)
print("VERIFICATION COMPLETE")
print("="*80)
print("\nIf all tests passed ✓, the implementation is ready to run.")
print("Run the notebook with:")
print("  jupyter nbconvert --to notebook --execute 2_posthoc_ml_benchmark.ipynb")
print("\nOr open in Jupyter and run all cells.")
print("="*80)
