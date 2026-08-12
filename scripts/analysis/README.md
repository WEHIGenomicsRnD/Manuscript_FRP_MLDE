# GP calibration analysis

Open `notebooks/analysis/gp_calibration.ipynb` for the interactive analysis.
The notebook exposes its configuration and displays each diagnostic figure.

The command-line version remains available for automated runs.

```bash
MPLCONFIGDIR=/tmp/mpl-gp-calibration \
  /Users/tomhill/micromamba/envs/mlde/bin/python \
  scripts/analysis/gp_calibration.py
```

The script evaluates weighted activity for unique single mutants. It compares
shuffled variant folds with folds grouped by residue position. It fits the
scaler and three-component PCA transform on the full unlabelled candidate
catalogue. This matches the round two and three campaign notebooks. Each fold
fits its own RBF Gaussian process.

Outputs appear in `reports/gp_calibration/`.
