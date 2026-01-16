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
   micromamba activate .micromamba/envs/mlde_gpu
   ```

4. **Install as Jupyter kernel** (for notebook execution):
   ```bash
   python -m ipykernel install --user --name=mlde_gpu --display-name="mlde_gpu"
   ``

Note if Copilot gets stuck on "Retrieving Notebook summary" try:
```bash
pip install --upgrade ipython jupyter ipykernel notebook jupyterlab
```
The reload the developer window.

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

**miRFP670nano3** - Near-infrared fluorescent protein
- **PDB ID**: [7lsc](https://www.rcsb.org/structure/7lsc)
- **Length**: ~170 amino acids
- **Wild-type sequence**: `data/sequences/miRFP670nano3.fasta`
- **Application**: Fluorescent reporter for deep-tissue imaging
- **Optimization goals**: 
  - Improve expression yield
  - Enhance brightness (fluorescence intensity)

### To Do list for manuscript

- Should look at the top hits from MLDE and see if they exist across evolution for the parental protein

## Contributing

This is a research manuscript repository. For questions or collaboration inquiries, please contact the authors.

## License

[Specify license - e.g., MIT, Apache 2.0, or proprietary]

**Repository Status**: Active development for manuscript preparation
