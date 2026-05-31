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
│   │   ├── *.ipynb                     # Analysis notebooks
│   │   ├── input/                      # Input FASTA sequences
│   │   ├── output/                     # Generated embeddings and scores
│   │   └── src/                        # Python scripts and SLURM jobs
│   ├── foldX_mut_scan/                 # FoldX stability analysis workflows
│   │   ├── *.ipynb                     # FoldX analysis notebooks
│   │   ├── input/                      # Structure files and position lists
│   │   ├── output/                     # FoldX mutation scores
│   │   └── src/                        # SLURM scripts for FoldX runs
│   ├── initalisation/                  # Initial candidate selection (Round 0)
│   │   ├── select_initialisation.ipynb # Candidate selection workflow
│   │   ├── input/                      # Hotspot data
│   │   ├── output/                     # Selected initial mutants
│   │   └── src/                        # Supporting scripts
│   ├── mlde_rounds/                    # Iterative MLDE rounds (2-5)
│   │   ├── round2/, round3/, ...       # Each round's BO analysis
│   │   │   ├── rnd*_BO.ipynb           # Bayesian optimization notebook
│   │   │   ├── output/                 # Selected candidates for next round
│   │   │   └── src/                    # Supporting scripts
│   ├── interpret_model/                # Model interpretation & visualization
│   │   ├── *.ipynb                     # Analysis and interpretation notebooks
│   │   └── data/                       # Input data for interpretation
│   └── experiments/                    # Experimental results organized by campaign
│       ├── cfps/                       # Cell-free protein synthesis experiments
│       │   ├── 250626_Rnd1_miRFPnano3/ # Round 1 experiments
│       │   ├── 250730_Rnd2_miRFPnano3/ # Round 2 experiments
│       │   ├── 250829_Rnd3_miRFPnano3/ # Round 3 experiments
│       │   ├── 251002_Rnd4_miRFPnano3/ # Round 4 experiments
│       │   └── 251107_Rnd5_miRFPnano3/ # Round 5 experiments
│       └── optimisation/               # Optimization experiments (cofactor titration, etc.)
├── data/                               # Processed datasets and results
│   ├── mlde/                           # MLDE round data and summaries
│   │   ├── summary_weighted_activity.csv
│   │   └── mlde_rounds/                # Processed data for each round
│   ├── foldX/                          # FoldX mutation analysis results
│   ├── sequences/                      # Reference sequences (FASTA)
│   └── structure/                      # Reference structures (PDB)
├── scripts/                            # Standalone utility scripts
│   └── utils/                          # Shared utilities (plotting, formatting)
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
- **Path**: `/vast/projects/G000448_Protein_Design/Repos/Manuscript_FRP_MLDE/.micromamba/envs/mlde_gpu`
- **Create with**: `micromamba create -p <path> -f environment_gpu.yml`
- **Activate**: `micromamba activate <path>`
- Activate this environment before running any scripts or notebooks.

### Key Dependencies
- **PyTorch**: Deep learning framework (GPU-enabled with CUDA 12.1)
- **BoTorch/GPyTorch**: Bayesian optimization and Gaussian Processes
- **esm**: ESM3 or ESM2 protein language model
- **Biopython**: Sequence manipulation and FASTA I/O
- **pandas/numpy**: Data processing
- **scikit-learn**: ML utilities and PCA
- **matplotlib/seaborn**: Visualization

### HPC Environment
- **Scheduler**: SLURM
- **GPU partition**: `gpuq` with P100 and A30 GPUs
- **Scratch space**: `/vast/scratch/users/brown.d/`
- **Project space**: `/vast/projects/G000448_Protein_Design/Repos/Manuscript_FRP_MLDE/`
- **Module system**: Uses `module load micromamba`

## Environment Activation

### For Jupyter Notebooks
- **No manual activation needed**: Once the kernel is installed and selected, the environment is automatically active
- Kernel installation: `python -m ipykernel install --user --name=mlde_gpu --display-name="mlde_gpu"`
- Select kernel from notebook UI or use: `%kernel_info` to verify

### For Terminal/CLI Execution
**Activation method**:
```bash
# Option 1: Use the helper script (recommended)
source scripts/activate_env.sh

# Option 2: Manual activation
module load micromamba
eval "$(micromamba shell hook --shell=bash)"
micromamba activate .micromamba/envs/mlde_gpu
```

**Mandatory rule for AI agents**:
- Before any terminal-based Python execution in this repository, always run `source scripts/activate_env.sh` in the same shell command sequence.
- This applies to `pytest`, `python`, `python -m ...`, and standalone Python scripts.
- Immediately verify the interpreter with `which python` before running the Python command.
- Only proceed if the resolved interpreter is inside `.micromamba/envs/mlde_gpu`.
- Do not assume terminal environment state persists correctly across commands; restate activation for every test run.
- Prefer one-off command chains such as:

```bash
source scripts/activate_env.sh && which python && pytest tests/test_statistical_utils.py
```

```bash
source scripts/activate_env.sh && which python && python script.py
```

**For AI agents executing code**:
- **Prefer Python MCP tools** (`mcp_pylance_mcp_s_pylanceRunCodeSnippet`) - automatically use workspace Python
- **For terminal commands**: Activate environment first, or use `micromamba run -n mlde_gpu python script.py` for one-off commands
- **Verify activation**: Check `which python` or `python --version` outputs from correct environment

### For SLURM Batch Scripts
- Include activation commands in script headers (see [SLURM Script Pattern](#slurm-script-pattern) below)
- Already documented in existing scripts in `notebooks/*/src/*.sh`

---

## Do's and Don'ts

### DO:
✅ **Activate environment** in terminal before running Python scripts
✅ **Check environment activation** with `which python` to verify correct Python interpreter
✅ **Follow PEP 8** for Python code — see [.github/instructions/python_conventions.instructions.md](./.github/instructions/python_conventions.instructions.md) for complete guidelines, type hints, and docstring conventions 
✅ **Include type hints** for all function parameters and return values
✅ **Write comprehensive docstrings** following PEP 257 (Google/NumPy style preferred)
✅ **Use absolute paths** in shell scripts and Python for HPC environments
✅ **Set `set -euo pipefail`** at the start of all bash scripts for safety — see [.github/instructions/shell.instructions.md](./.github/instructions/shell.instructions.md) for SLURM-specific patterns and error handling
✅ **Organize notebook outputs** in `input/`, `output/`, and `artifacts/` subdirectories
✅ **Figure generation - CRITICAL**: **ALWAYS import and apply the project's plotting style** using:
  - Import: `from utils.seaborn_plot_style import set_global_plot_style`
  - Call at start of notebook setup: `set_global_plot_style()`
  - This ensures consistent styling across all notebooks (whitegrid theme, bold labels, 300 DPI)
  - See `scripts/utils/seaborn_plot_style.py` for implementation
  - **Remove hardcoded font sizes** (e.g., `fontsize=14`) — let the global style handle sizing
  - Save figures in `artifacts/` with descriptive names using `dpi=300`
✅ **Use CSV** for tabular data (compressed with gzip when large)
✅ **Handle GPU/CPU device** selection explicitly with `torch.device()`
✅ **Batch process sequences** when using ESM3 to avoid memory issues
✅ **Document SLURM parameters** in script headers (#SBATCH directives)
✅ **Use descriptive variable names** for sequences, mutations, positions (e.g., `wild_type_amino_acid`, `position_index`)
✅ **Test on small datasets** before running full HPC jobs
✅ **Use Python MCP tools** for Python code execution (automatically handles environment)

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
❌ **Don't forget to activate environment** before running terminal commands
❌ **Don't hardcode environment paths** - use `.micromamba/envs/mlde_gpu` or environment variables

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

### Python Code Execution (AI Agents)
- **Prefer MCP Python tools**: Use `mcp_pylance_mcp_s_pylanceRunCodeSnippet` which automatically uses workspace environment
- For small scripts: `micromamba run -n mlde_gpu python -c "code here"`
- For larger scripts: Activate environment first, then execute normally
- Always verify environment: `import sys; print(sys.executable)` shows which Python is active

### ESM3 Embedding Extraction
- Always specify device explicitly: `device = torch.device("cuda" if torch.cuda.is_available() else "cpu")`
- Use batching for multiple sequences
- Extract mean embeddings across sequence length for fixed-size representations
- Model: `ESM3_OPEN_SMALL` from `esm.utils.constants.models`
- **Requires activated environment** with GPU access (run in SLURM job or on GPU-enabled machine)

### SLURM Script Pattern

For complete SLURM guidelines including environment activation, error handling, logging, job monitoring, and a full working example, see [.github/instructions/shell.instructions.md](./.github/instructions/shell.instructions.md#slurm-script-structure).

Minimal template:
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

# Activate environment
module load micromamba
eval "$(micromamba shell hook --shell=bash)"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
micromamba activate "${SCRIPT_DIR}/.micromamba/envs/mlde_gpu"

# Run analysis
python script.py --arg value
```

### Jupyter Notebook Structure
1. **Title cell** (markdown): Describe notebook aim, methods and conclusion
2. **Imports cell**: All imports at the top
3. **Configuration cell**: Paths, hyperparameters, constants, **and plot styling**
4. **Data loading**: Read input files
5. **Analysis sections**: Each with markdown explanation
6. **Results/Visualization**: Plots and tables to be saved to `artifacts/`
7. **Output saving**: Write results to `output/` directory

**Markdown guidelines**: Follow [.github/instructions/markdown.instructions.md](./.github/instructions/markdown.instructions.md) for heading levels, links, code blocks, line length, and front matter structure.

**Figure styling** (Required for all plots):
```python
# In setup/configuration cell, ALWAYS include:
import sys
from pathlib import Path
from utils.seaborn_plot_style import set_global_plot_style

scripts_path = Path("/vast/projects/G000448_Protein_Design/Repos/Manuscript_FRP_MLDE/scripts")
if str(scripts_path) not in sys.path:
    sys.path.insert(0, str(scripts_path))

set_global_plot_style()  # Applies consistent styling to all subsequent plots

# Then create plots WITHOUT hardcoded font sizes:
# ❌ DON'T: plt.xlabel("Label", fontsize=14)
# ✅ DO:    plt.xlabel("Label")  # Style handled by set_global_plot_style()
```

All plots automatically get:
- Whitegrid background theme
- Bold axis labels (16pt)
- Larger tick labels (14pt)
- 300 DPI resolution
- Consistent font scaling
---

## Reference Materials

### Instruction Files
- [.github/instructions/python_conventions.instructions.md](./.github/instructions/python_conventions.instructions.md) — Python style, type hints, docstrings, edge cases, testing
- [.github/instructions/shell.instructions.md](./.github/instructions/shell.instructions.md) — Bash best practices, error handling, SLURM scripts with examples
- [.github/instructions/markdown.instructions.md](./.github/instructions/markdown.instructions.md) — Markdown formatting, front matter, validation for documentation
- [.github/instructions/code-review-generic.instructions.md](./.github/instructions/code-review-generic.instructions.md) — Code review principles (security, testing, performance, architecture)

### Prompt Files
- [.github/prompts/doc-comments.prompt.md](./.github/prompts/doc-comments.prompt.md) — Use this prompt to update API documentation comments (cleanup mode available)

---

## Where to Look First

### For environment setup:
1. **Quick activation**: `source scripts/activate_env.sh`
2. **Create environment**: `micromamba create -p .micromamba/envs/mlde_gpu -f environment_gpu.yml`
3. **Dependencies**: See `environment_gpu.yml` for all packages
4. **Jupyter kernel**: Install with `python -m ipykernel install --user --name=mlde_gpu`

### For new analyses:
1. **Check similar notebooks** in `notebooks/mlde_rounds/` for patterns
2. **Review environment setup** in `environment_gpu.yml`
3. **Read Python conventions** in `.github/instructions/python_conventions.instructions.md`

### For embedding generation:
- Start in `notebooks/embedding_generation/src/extract_esm3_embedding.py`
- **Important**: Requires activated environment with GPU access

### For Bayesian optimization:
- Check `notebooks/mlde_rounds/round*/` for GP training and UCB selection
- **Environment**: Use notebook kernel (auto-activated)

### For mutation generation:
- See `notebooks/embedding_generation/src/gen_all_muts.py` for single mutations
- See `notebooks/mlde_rounds/round3/` or `round4/` for multi-mutant selection
- **Terminal execution**: Activate environment first with `source scripts/activate_env.sh`

### For FoldX workflows:
- See `notebooks/foldX_mut_scan/` for complete examples
