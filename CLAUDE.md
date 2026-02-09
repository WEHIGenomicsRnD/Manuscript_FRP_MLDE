# Claude Instructions for Manuscript FRP MLDE

This is a **machine learning-directed evolution (MLDE)** research repository for protein engineering using Bayesian optimization, protein language models (ESM2/ESM3), and structure-based analysis (FoldX).

---

## Critical: Environment Setup

**Python Environment**: `.micromamba/envs/mlde_gpu` (from `environment_gpu.yml`)

**For Claude Code execution**:
- **Jupyter notebooks**: Kernel auto-activates environment (no action needed)
- **Python MCP tools**: Automatically use workspace environment (preferred)
- **Terminal commands**: Activate first with `source scripts/activate_env.sh`
- **SLURM scripts**: Include activation in script header (see templates below)

**Verify environment**: `which python` should show `.micromamba/envs/mlde_gpu/bin/python`

---

## Project Structure Pattern

All workflow folders follow this organization:
```
notebooks/workflow_name/
├── *.ipynb          # Analysis notebooks
├── input/           # Input data (sequences, configs)
├── output/          # Generated results (CSV, FASTA)
├── artifacts/       # Figures, plots, model files
└── src/             # Python scripts and SLURM jobs
```

**Key paths**:
- `notebooks/mlde_rounds/round*/` - Bayesian optimization for each round
- `notebooks/embedding_generation/` - ESM3 embedding extraction
- `notebooks/foldX_mut_scan/` - FoldX stability analysis
- `notebooks/experiments/cfps/` - Experimental results by round
- `data/mlde/` - Processed datasets and round summaries
- `scripts/utils/` - Shared utilities (plotting, formatting)
- `.claude/plans/` - Implementation plans (when using plan mode)

---

## Plan Mode

When using plan mode to design implementation approaches:
- **Save plans to**: `.claude/plans/<descriptive-name>.md` within the **project directory** (NOT home directory)
  - Full path: `/vast/projects/G000448_Protein_Design/Repos/Manuscript_FRP_MLDE/.claude/plans/`
- Plans should include: context, approach, file locations, verification steps
- Use `EnterPlanMode` for non-trivial implementation tasks
- Use `ExitPlanMode` when plan is ready for user approval
- The `.claude/` directory is gitignored and project-specific

---

## Essential Do's ✅

1. **Always activate environment** before terminal commands (notebooks auto-activate)
2. Create a new branch in git before implementing significant changes. Ask the user if they would like a new branch created.
3. **Always apply plot styling** in notebooks:
   ```python
   from utils.seaborn_plot_style import set_global_plot_style
   set_global_plot_style()  # Call once at start
   ```
4. **Use absolute paths** in scripts for HPC compatibility
5. **Follow type hints + docstrings** - see `.github/instructions/python_conventions.instructions.md`
6. **Start bash scripts with** `set -euo pipefail` for safety
7. **Organize outputs** into `input/`, `output/`, `artifacts/` subdirectories
8. **Save figures at 300 DPI** without hardcoded font sizes (style handles it)
9. **Test on small datasets** before launching HPC jobs

---

## Essential Don'ts ❌

1. **Don't hardcode font sizes** in plots (e.g., `fontsize=14`) - let global style handle it
2. **Don't run ESM models without GPU** on large datasets (too slow)
3. **Don't commit large files** (embeddings, model weights) - update `.gitignore`
4. **Don't forget environment activation** for terminal/SLURM execution
5. **Don't use relative imports** in standalone scripts (breaks when run from different dirs)
6. **Don't mix input and output** in the same directory

---

## Quick Reference: Common Patterns

### Mutation Notation
- Format: `<WildType><Position><Mutant>` (1-indexed)
- Example: `A23F` = Alanine at position 23 → Phenylalanine
- Multi-mutations: `A23F_G45D` (underscore-separated)

### FASTA I/O (use Biopython)
```python
from Bio import SeqIO
records = list(SeqIO.parse("input.fasta", "fasta"))
SeqIO.write(records, "output.fasta", "fasta")
```

### Jupyter Notebook Structure
1. **Title cell** (markdown): Aim, methods, conclusion
2. **Imports**: All at top
3. **Configuration**: Paths, hyperparameters, **plot styling setup**
4. **Data loading**: Read inputs
5. **Analysis sections**: With markdown explanations
6. **Visualization**: Save to `artifacts/` at 300 DPI
7. **Output saving**: Write to `output/`

### SLURM Script Template (Minimal)
```bash
#!/bin/bash
#SBATCH --partition=gpuq              # or 'regular' for CPU
#SBATCH --gres=gpu:P100:1             # omit for CPU jobs
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH -e logs/job-%j.err
#SBATCH -o logs/job-%j.out
#SBATCH --job-name=descriptive_name

set -euo pipefail

# Activate environment
module load micromamba
eval "$(micromamba shell hook --shell=bash)"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
micromamba activate "${SCRIPT_DIR}/.micromamba/envs/mlde_gpu"

# Run analysis
python script.py --arg value
```

---

## Detailed Instructions

For comprehensive guidelines, see:
- **Python**: `.github/instructions/python_conventions.instructions.md` - Style, type hints, docstrings, testing
- **Shell/SLURM**: `.github/instructions/shell.instructions.md` - Bash best practices, error handling, complete SLURM examples
- **Markdown**: `.github/instructions/markdown.instructions.md` - Formatting, front matter, validation
- **Code review**: `.github/instructions/code-review-generic.instructions.md` - Security, testing, performance

---

## Where to Start

**Environment setup**: `source scripts/activate_env.sh`
**New analysis**: Check similar notebooks in `notebooks/mlde_rounds/` for patterns
**Embedding generation**: `notebooks/embedding_generation/src/extract_esm3_embedding.py`
**Bayesian optimization**: Notebooks in `notebooks/mlde_rounds/round*/`
**Mutation generation**: `notebooks/embedding_generation/src/gen_all_muts.py`
