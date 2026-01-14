# Copilot Instructions for Manuscript FRP MLDE

**Purpose**: Guide AI coding agents to efficiently work in this protein engineering machine learning directed evolution (MLDE) repository.

---

## What This Project Is

This is a research manuscript repository for **machine learning-directed evolution (MLDE)**

- **Bayesian optimization** with Gaussian Processes (GPyTorch/BoTorch) for protein fitness optimization
- **Protein language models** (ESM2 or ESM3) for generating embeddings and fitness predictions
- **Structure-based analysis** (FoldX) for stability predictions
- **Multi-round directed evolution** campaigns tracked in separate round folders
- **Jupyter notebooks** for analysis and visualization
- **Python and shell scripts** for computational workflows on HPC (SLURM)

The goal is to optimize protein fitness through iterative rounds of mutation selection, testing, and model refinement.

---

## Project Structure

### Key Paths

```
├── notebooks/                          # All analysis notebooks organized by workflow
│   ├── embedding_generation/           # ESM3 embedding extraction & fitness prediction
│   ├── foldX_mut_scan/                 # FoldX stability analysis workflows
│   ├── initalisation/                  # Initial candidate selection (Round 0)
│   ├── mlde_rounds/                    # Iterative MLDE rounds
│   │   ├── round1/, round2/, ...       # Each round's analysis & selection
│   ├── interpret_model/                # Model interpretation & visualization
│   └── */src/                          # Python scripts and shell scripts for each workflow
│       └── *.sh                        # SLURM batch scripts for HPC execution
├── data/                               # Processed datasets
│   └── foldX/                          # FoldX output data
├── scripts/                            # Standalone utility scripts (currently empty)
├── environment_gpu.yml                 # Conda/micromamba environment (PyTorch, ESM, BoTorch)
└── .github/
    └── instructions/                   # Coding conventions
        └── python_conventions.instructions.md
```

### Notebook Organization Pattern

Each workflow folder follows this structure:
- `*.ipynb` - Main analysis notebooks
- `input/` - Input data (sequences, structures, configs)
- `output/` - Generated results (CSVs, FASTA files)
- `artifacts/` - Figures, plots, model files
- `src/` - Supporting Python scripts and SLURM shell scripts

---

## Defaults & Environment

### Python Environment
- **Environment file**: `environment_gpu.yml`
- **Location**: `/vast/projects/G000448_Protein_Design/Repos/Manuscript_FRP_MLDE/.micromamba/envs/mlde_gpu`
- **Create with**: `micromamba create -p <path> -f environment_gpu.yml`
- **Activate**: `micromamba activate <path>`
- The environment is used as Jupyter kernel and for SLURM jobs.

### Key Dependencies
- **PyTorch**: Deep learning framework (GPU-enabled with CUDA 12.1)
- **BoTorch/GPyTorch**: Bayesian optimization and Gaussian Processes
- **fair-esm**: ESM2 or ESM3 protein language model (installed via pip)
- **Biopython**: Sequence manipulation and FASTA I/O
- **pandas/numpy**: Data processing
- **scikit-learn**: ML utilities and PCA
- **matplotlib/seaborn/plotly**: Visualization

### HPC Environment
- **Scheduler**: SLURM
- **GPU partition**: `gpuq` with P100 and A30 GPUs
- **Scratch space**: `/vast/scratch/users/brown.d/`
- **Project space**: `/vast/projects/G000448_Protein_Design/`
- **Module system**: Uses `module load micromamba`

---

## Do's and Don'ts

### DO:
✅ **Follow PEP 8** for Python code (see [python_conventions.instructions.md](./.github/instructions/python_conventions.instructions.md))
✅ **Include type hints** for all function parameters and return values
✅ **Write comprehensive docstrings** following PEP 257 (Google/NumPy style preferred)
✅ **Use absolute paths** in shell scripts and Python for HPC environments
✅ **Set `set -euo pipefail`** at the start of all bash scripts for safety
✅ **Organize notebook outputs** in `input/` and `output/` subdirectories
✅ **Figure generation** Use the layout at scripts/utils/seaborn_plot_style.py
✅ **Use CSV or Parquet** for tabular data (compressed with gzip when large)
✅ **Handle GPU/CPU device** selection explicitly with `torch.device()`
✅ **Batch process sequences** when using ESM3 to avoid memory issues
✅ **Document SLURM parameters** in script headers (#SBATCH directives)
✅ **Use descriptive variable names** for sequences, mutations, positions (e.g., `wild_type_amino_acid`, `position_index`)
✅ **Test on small datasets** before running full HPC jobs

### DON'T:
❌ **Don't hardcode user-specific paths** - use environment variables or relative paths
❌ **Don't mix input and output** in the same directory
❌ **Don't commit large files** - use `.gitignore` for data/models
❌ **Don't run ESM models without GPU** on large datasets (too slow)
❌ **Don't use `!pip install`** in notebooks - maintain environment.yml
❌ **Don't ignore edge cases** (empty sequences, missing files, invalid mutations)
❌ **Don't create notebooks without clear markdown documentation**
❌ **Don't use relative imports** in standalone scripts (causes issues when running from different directories)
❌ **Don't commit notebook outputs** if they contain large embeddings or plots

---

## Common Patterns & Code Conventions

### Mutation Notation
Use the standard format: `<WildType><Position><Mutant>` (1-indexed)
- Example: `A23F` = Alanine at position 23 mutated to Phenylalanine
- Multi-mutations: `A23F_G45D` (underscore-separated)

### Sequence Handling
```python
# Always validate sequences
STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")

def validate_sequence(seq: str) -> bool:
    """Check if sequence contains only standard amino acids."""
    return set(seq.upper()).issubset(STANDARD_AA)
```

### FASTA File I/O
Use Biopython's `SeqIO` for consistent parsing:
```python
from Bio import SeqIO

# Reading
records = list(SeqIO.parse("input.fasta", "fasta"))

# Writing
SeqIO.write(records, "output.fasta", "fasta")
```

### ESM3 Embedding Extraction
- Always specify device explicitly: `device = torch.device("cuda" if torch.cuda.is_available() else "cpu")`
- Use batching for multiple sequences
- Extract mean embeddings across sequence length for fixed-size representations
- Model: `ESM3_OPEN_SMALL` from `esm.utils.constants.models`

### SLURM Script Pattern
```bash
#!/bin/bash
#SBATCH --partition=gpuq              # or 'regular' for CPU
#SBATCH --gres=gpu:P100:1             # Request GPU (omit for CPU jobs)
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH -e logs/job-%j.err
#SBATCH -o logs/job-%j.out
#SBATCH --job-name=descriptive_name

set -euo pipefail

# Load environment
module load micromamba
eval "$(micromamba shell hook --shell=bash)"
micromamba activate /path/to/env

# Run analysis
python script.py --arg value
```

### Jupyter Notebook Structure
1. **Title cell** (markdown): Describe notebook aim, methods and conclusion
2. **Imports cell**: All imports at the top
3. **Configuration cell**: Paths, hyperparameters, constants
4. **Data loading**: Read input files
5. **Analysis sections**: Each with markdown explanation
6. **Results/Visualization**: Plots and tables
7. **Output saving**: Write results to `output/` directory

Use the layout at scripts/utils/seaborn_plot_style.py when generating figures
---

## Where to Look First

### For new analyses:
1. **Check similar notebooks** in `notebooks/mlde_rounds/` for patterns
2. **Review environment setup** in `environment_gpu.yml`
3. **Read Python conventions** in `.github/instructions/python_conventions.instructions.md`

### For embedding generation:
- Start in `notebooks/embedding_generation/src/extract_esm3_embedding.py`

### For Bayesian optimization:
- Check `notebooks/mlde_rounds/round*/` for GP training and UCB selection

### For mutation generation:
- See `notebooks/embedding_generation/src/gen_all_muts.py` for single mutations
- See `notebooks/mlde_rounds/round3/` or `round4/` for multi-mutant selection

### For FoldX workflows:
- See `notebooks/foldX_mut_scan/` for complete examples

---

## Notes

- **Round naming**: Rounds are 1-indexed (round1, round2, etc.)
- **Protein target**: Primary focus is miRFPnano3 (PDB: 7lsc, chain A)
- **HPC-specific**: Many scripts assume SLURM job scheduler and `/vast/` filesystem
- **Data not in repo**: Large embeddings and experimental data may be stored separately
- **Notebook execution**: Some notebooks require prior round outputs as input
- **GPU requirements**: ESM2 or ESM3 embedding extraction requires GPU for reasonable runtime
