# Machine Learning-Directed Evolution of Fluorescent Red Proteins

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5-ee4c2c.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Repository for the research manuscript on **machine learning-directed evolution (MLDE)** of fluorescent red protein variants, specifically miRFPnano3 optimization.

## Overview

This project implements an iterative directed evolution workflow that combines:

- **Bayesian Optimization** with Gaussian Processes (GPyTorch/BoTorch) to guide variant selection
- **Protein Language Models** (ESM3) for sequence embedding generation and fitness prediction
- **Structure-Based Analysis** (FoldX) for protein stability prediction
- **Multi-Round Selection** with experimental validation to iteratively improve protein fitness

The workflow enables efficient exploration of protein sequence space through active learning, reducing the number of experimental tests required to identify improved variants.

## Installation

### Prerequisites

- **Micromamba** or Conda package manager
- **CUDA-compatible GPU** (recommended for pLM embedding generation)
- **SLURM** job scheduler (for HPC cluster execution)
- Access to HPC environment with `/vast/` filesystem (for full reproduction)

### Environment Setup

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
   micromamba activate .micromamba/envs/mlde_gpu
   ```

4. **Install as Jupyter kernel** (optional, for notebook execution):
   ```bash
   python -m ipykernel install --user --name=mlde_gpu --display-name="MLDE GPU"
   ```

## Project Structure

```
.
├── notebooks/                      # Analysis workflows organized by stage
│   ├── embedding_generation/       # ESM3 embeddings & fitness predictions
│   ├── foldX_mut_scan/            # FoldX stability analysis
│   ├── initalisation/             # Round 0: Initial candidate selection
│   ├── mlde_rounds/               # Iterative MLDE rounds (1, 2, 3, 4...)
│   └── interpret_model/           # Model interpretation & visualization
├── data/                          # Processed datasets
│   └── foldX/                     # FoldX analysis results
├── scripts/                       # Standalone utility scripts
├── environment_gpu.yml            # Python environment specification
└── .github/
    └── instructions/              # Coding conventions & guidelines
```

Each notebook folder follows a consistent structure:
- `*.ipynb` - Main analysis notebooks
- `input/` - Input data (sequences, structures, configuration files)
- `output/` - Generated results (CSVs, FASTA files, candidates)
- `src/` - Supporting Python and shell scripts
- `artifacts/` - Figures, plots, trained models (when applicable)


See [`environment_gpu.yml`](environment_gpu.yml) for the complete dependency list.

## Usage

### Workflow Overview

The MLDE workflow consists of several stages:

1. **Initial Candidate Selection** (`notebooks/initalisation/`)
   - Select starting mutations based on structural hotspots
   - Generate initial training data

2. **Embedding Generation** (`notebooks/embedding_generation/`)
   - Extract ESM3 embeddings for protein sequences
   - Predict fitness scores using language model

3. **MLDE Rounds** (`notebooks/mlde_rounds/round*/`)
   - Train Gaussian Process on experimental data
   - Use Upper Confidence Bound (UCB) acquisition function
   - Select candidates for next experimental round
   - Iterate: test → retrain → select

4. **Model Interpretation** (`notebooks/interpret_model/`)
   - Visualize optimization trajectory
   - Analyze epistatic interactions
   - Interpret learned fitness landscape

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

## Target Protein

**miRFPnano3** - Near-infrared fluorescent protein
- **PDB ID**: [7lsc](https://www.rcsb.org/structure/7lsc) (Chain A)
- **Length**: ~170 amino acids
- **Application**: Fluorescent reporter for deep-tissue imaging
- **Optimization goal**: Improve brightness and photostability

## Contributing

This is a research manuscript repository. For questions or collaboration inquiries, please contact the authors.

## License

[Specify license - e.g., MIT, Apache 2.0, or proprietary]

**Repository Status**: Active development for manuscript preparation
