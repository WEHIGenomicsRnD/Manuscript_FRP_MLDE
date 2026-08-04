# Active Learning Enables Efficient Directed Evolution of a Far-Red Fluorescent Protein with Minimal Experimental Data

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5-ee4c2c.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Analysis and experimental-data code for the manuscript:

> Brown DV, Cross RS, Zhu D, Hill T, Sok L, Jenkins MR, Dramicanin M, Bowden R.
> **Active Learning Enables Efficient Directed Evolution of a Far-Red Fluorescent
> Protein with Minimal Experimental Data.**

## Target Protein

**miRFP670nano3** - Near-infrared fluorescent protein
- **PDB ID**: [7lsc](https://www.rcsb.org/structure/7lsc)
- **Length**: ~170 amino acids
- **Wild-type sequence**: `data/sequences/miRFP670nano3.fasta`
- **Application**: Fluorescent reporter for deep-tissue imaging
- **Optimization goals**: 
  - Improve expression yield
  - Enhance brightness (fluorescence intensity specific the a given assay system)

## What this repository contains

This repo holds the full analysis stack behind the manuscript's three results
sections: the ALDE campaign itself, biological validation of the engineered
variants, and retrospective simulation of ALDE design choices. It combines:

- **Wet-lab data**: plate-reader (CFPS brightness/expression, spectral,
  thermal shift), flow cytometry (FACS), DeNovix spectrophotometry, and
  sequence/structure files, all under `data/`.
- **Bayesian optimization** (GPyTorch/BoTorch) driving each ALDE round, in
  `notebooks/mlde_rounds/`.
- **Protein language model embeddings** (ESM2/ESM3) used as the GP's input
  features and for zero-shot fitness priors, in `notebooks/embedding_generation/`.
- **Structure-based analysis** (FoldX stability scanning) in
  `notebooks/foldX_mut_scan/`.
- **Retrospective simulation / benchmarking** of batch size and zero-shot
  priors against public DMS landscapes, in `notebooks/batch_size/`,
  `notebooks/benchmark/`, and `notebooks/priors_mean/`.
- **Model interpretation** (conservation, epistasis, positional importance,
  pMMS-vs-activity correlation) in `notebooks/interpret_model/`.
- A pip-installable shared package, `src/frp_mlde/`, consolidating logic
  reused across notebooks (mutation parsing, statistics, plotting).

## Manuscript → repository map

| Manuscript section | Notebooks | Data |
|---|---|---|
| §Results 1 — ALDE campaign (Fig. 1) | `notebooks/mlde_rounds/round{2..5}/`, `notebooks/embedding_generation/`, `notebooks/experiments/cfps/`, `notebooks/interpret_model/` | `data/mlde/`, `data/plm/`, `data/sequences/` |
| §Results 2 — Biological validation (Fig. 2) | `notebooks/experiments/facs/`, `notebooks/experiments/platereader/`, `notebooks/experiments/denovix/`, `notebooks/experiments/tyco/` | `data/facs/`, `data/platereader/`, `data/denovix/`, `data/tyco/` |
| §Results 3 — Simulation of design choices (Fig. 3) | `notebooks/batch_size/`, `notebooks/benchmark/`, `notebooks/priors_mean/` | `data/batch_size/`, `data/benchmark/`, `data/priors_mean/` |

## Overview of the ALDE workflow

Each round of directed evolution follows the same active-learning loop,
implemented per-round under `notebooks/mlde_rounds/round*/`:

1. **Embed** candidate sequences with a protein language model.
2. **Fit** a Gaussian process (GPyTorch/BoTorch) on embeddings of previously
   tested variants, using weighted activity (75% brightness, 25% expression)
   as the fitness label.
3. **Select** the next batch of variants by Bayesian optimization acquisition.
4. **Test** the selected variants by cell-free protein expression (CFPS).
5. **Retrain** on the accumulated data and repeat.

Rounds 1–3 selected single mutants; mutants that improve over the parental sequence
were then combined in all 3-way combinations for rounds 4–5.

Retrospective simulations about workflow design:
 — optimal acquisition batch size
 - zero-shot pLM/inverse-folding priors a
 
 Were answered separately by simulating the same GP/BO loop against public deep mutational scanning datasets (`notebooks/benchmark/`, `notebooks/batch_size/`, `notebooks/priors_mean/`), not against the
miRFP670nano3 campaign itself.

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
   ```

4. **Install the `frp_mlde` package** (required for notebooks and scripts):
   ```bash
   pip install -e .
   ```

5. **Install as Jupyter kernel** (for notebook execution):
   ```bash
   python -m ipykernel install --user --name=mlde_gpu --display-name="mlde_gpu"
   ```

## File Formats & Conventions

### Mutation Notation

- **Single mutations**: `<WildType><Position><Mutant>` (1-indexed)
  - Example: `A23F` = Alanine at position 23 → Phenylalanine
- **Multiple mutations**: Underscore-separated
  - Example: `A23F_G45D`

### Data Files

Raw data generated for the manuscript is available in `data/` folder

- **Sequences**: FASTA format (`.fasta`)
- **Results**: CSV
- **Structures**: PDB format (`.pdb`)

## Reproducibility & Data Availability

Raw experimental data (plate-reader, FACS, FoldX, sequences/structures) and the analysis
notebooks that consume it are committed to this repo. Large derived data — ESM3 embeddings,
DMS benchmark outputs, and per-round processed MLDE tables (`data/mlde/mlde_rounds/rnd*_processed_data.csv`)
— is intentionally excluded via `.gitignore` to keep the repository lightweight.

These files regenerate deterministically from the committed raw data by re-running the
corresponding notebook (see `notebooks/<workflow_name>/` for the notebook that produces
each derived output).

## Contributing

This is a research manuscript repository. For questions or collaboration inquiries, please contact the authors.

## License

See LICENSE file for details

**Repository Status**: Active development for manuscript preparation
