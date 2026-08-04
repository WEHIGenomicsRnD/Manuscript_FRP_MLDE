# Machine Learning-Directed Evolution of Fluorescent Red Proteins

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5-ee4c2c.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Repository for the research manuscript on **machine learning-directed evolution (MLDE)** of fluorescent red protein variants, specifically miRFP670nano3 optimization.

## Overview

This project implements an iterative directed evolution workflow that combines:

- **Bayesian Optimization** with Gaussian Processes (GPyTorch/BoTorch) to guide variant selection
- **Protein Language Models** for sequence embedding generation and fitness prediction
- **Active Learning** with experimental validation to iteratively improve protein fitness

The workflow enables efficient exploration of protein sequence space through active learning, reducing the number of experimental tests required to identify improved variants.

## Installation

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd Manuscript_FRP_MLDE
   ```

2. **Create the Python environment**:
   ```bash
   micromamba create -p .micromamba/envs/mlde_gpu -f environment_gpu.yml
   ```

3. **Activate the environment**:
   ```bash
   source scripts/activate_env.sh
   # or directly:
   micromamba activate .micromamba/envs/mlde_gpu
   ```

4. **Install the `frp_mlde` package** (required for notebooks and scripts):
   ```bash
   pip install -e .
   ```
   This installs the reusable `src/frp_mlde` package in editable mode so changes
   to source files are reflected immediately without reinstalling. You must be in
   the activated environment before running this command — `which pip` should show
   `.micromamba/envs/mlde_gpu/bin/pip`.

5. **Install as Jupyter kernel** (for notebook execution):
   ```bash
   python -m ipykernel install --user --name=mlde_gpu --display-name="mlde_gpu"
   ```

> **Note:** If Copilot gets stuck on "Retrieving Notebook summary" try:
> ```bash
> pip install --upgrade ipython jupyter ipykernel notebook jupyterlab
> ```
> Then reload the developer window.

## Reusable Package: `frp_mlde`

The `src/frp_mlde/` directory is a pip-installable package that consolidates
shared logic used across notebooks and scripts. Notebooks import from
`scripts/utils/` compatibility wrappers, which delegate to this package.

```
src/frp_mlde/
├── data/
│   └── paths.py          # get_data_root() — resolves the repo data/ directory
├── mutations/
│   └── parsing.py        # parse_mutation(), classify_mutant_type(),
│                         # validate_sequence(), parse_multimutant(),
│                         # parse_mutation_string()
├── statistics/
│   └── analysis.py       # apply_bonferroni_correction(), apply_benjamini_hochberg(),
│                         # test_normality(), detect_outliers_zscore(),
│                         # calculate_correlation_metrics(),
│                         # correlation_with_diagnostics(),
│                         # calculate_prediction_interval()
├── visualization/
│   └── style.py          # set_global_plot_style() — global seaborn/matplotlib theme
├── bayesian_opt/         # Gaussian process and acquisition function helpers (planned)
├── ml/                   # Model evaluation and ML helpers (planned)
├── protein_lm/           # Protein language model embedding helpers (planned)
└── sequences/            # Sequence biology and FASTA helpers (planned)
```

Submodules marked *planned* have their package structure in place but no
implementations yet — they are stubs reserved for future migration from
`scripts/`.

### Compatibility wrappers

`scripts/utils/` re-exports everything from `frp_mlde` so existing notebooks
require no import changes:

| Wrapper | Delegates to |
|---|---|
| `scripts/utils/statistical_utils.py` | `frp_mlde.statistics.analysis` |
| `scripts/utils/seaborn_plot_style.py` | `frp_mlde.visualization.style` |
| `scripts/utils/interpret_model_utils.py` | `frp_mlde.data.paths`, `frp_mlde.mutations.parsing` |
| `scripts/utils/pc_selection_utils.py` | `frp_mlde.mutations.parsing` |

## File Formats & Conventions

### Mutation Notation

- **Single mutations**: `<WildType><Position><Mutant>` (1-indexed)
  - Example: `A23F` = Alanine at position 23 → Phenylalanine
- **Multiple mutations**: Underscore-separated
  - Example: `A23F_G45D`

### Data Files

- **Sequences**: FASTA format (`.fasta`)
- **Embeddings**: Compressed CSV (`.csv.gz`)
- **Results**: CSV or Parquet format
- **Structures**: PDB format (`.pdb`)

## Reproducibility & Data Availability

Raw experimental data (plate-reader, FACS, FoldX, sequences/structures) and the analysis
notebooks that consume it are committed to this repo. Large derived data — ESM3 embeddings,
DMS benchmark outputs, and per-round processed MLDE tables (`data/mlde/mlde_rounds/rnd*_processed_data.csv`)
— is intentionally excluded via `.gitignore` to keep the repository lightweight.
These files regenerate deterministically from the committed raw data by re-running the
corresponding notebook (see `notebooks/<workflow_name>/` for the notebook that produces
each derived output). See `TODO.md` for the audit that maps each manuscript figure/table
back to its source notebook and data file.

## Target Protein

**miRFP670nano3** - Near-infrared fluorescent protein
- **PDB ID**: [7lsc](https://www.rcsb.org/structure/7lsc)
- **Length**: ~170 amino acids
- **Wild-type sequence**: `data/sequences/miRFP670nano3.fasta`
- **Application**: Fluorescent reporter for deep-tissue imaging
- **Optimization goals**: 
  - Improve expression yield
  - Enhance brightness (fluorescence intensity)

## Contributing

This is a research manuscript repository. For questions or collaboration inquiries, please contact the authors.

## License

See LICENSE file for details

**Repository Status**: Active development for manuscript preparation
