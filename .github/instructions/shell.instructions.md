---
description: 'Shell scripting best practices and conventions for bash, sh, zsh, and other shells'
applyTo: '**/*.sh'
---

# Shell Scripting Guidelines

Instructions for writing clean, safe, and maintainable shell scripts for bash, sh, zsh, and other shells.

## General Principles

- Generate code that is clean, simple, and concise
- Ensure scripts are easily readable and understandable
- Add comments where helpful for understanding how the script works
- Generate concise and simple echo outputs to provide execution status
- Avoid unnecessary echo output and excessive logging
- Use shellcheck for static analysis when available
- Assume scripts are for automation and testing rather than production systems unless specified otherwise
- Prefer safe expansions: double-quote variable references (`"$var"`), use `${var}` for clarity, and avoid `eval`
- Use modern Bash features (`[[ ]]`, `local`, arrays) when portability requirements allow; fall back to POSIX constructs only when needed
- Choose reliable parsers for structured data instead of ad-hoc text processing

## Error Handling & Safety

- Always enable `set -euo pipefail` to fail fast on errors, catch unset variables, and surface pipeline failures
- Validate all required parameters before execution
- Provide clear error messages with context
- Use `trap` to clean up temporary resources or handle unexpected exits when the script terminates
- Declare immutable values with `readonly` (or `declare -r`) to prevent accidental reassignment
- Use `mktemp` to create temporary files or directories safely and ensure they are removed in your cleanup handler

## Script Structure

- Start with a clear shebang: `#!/bin/bash` unless specified otherwise
- Include a header comment explaining the script's purpose
- Define default values for all variables at the top
- Use functions for reusable code blocks
- Create reusable functions instead of repeating similar blocks of code
- Keep the main execution flow clean and readable

## SLURM Script Structure

SLURM scripts follow the same general principles as bash scripts, with additional structure for HPC job scheduling.

### SLURM Header and Directives

- Place all `#SBATCH` directives **before any executable code** (after shebang and header comments)
- Use `#SBATCH` to specify job resources, partition, time limits, and output/error paths
- Common directives:
  - `#SBATCH --partition=gpuq` — gpu queue (adjust for your cluster: `regular`, `gpu`, `long`, etc.)
  - `#SBATCH --gres=gpu:A30:1` — Request 1 GPU of type A30 (omit for CPU jobs)
  - `#SBATCH --ntasks=1` — Number of tasks
  - `#SBATCH --cpus-per-task=4` — CPUs per task
  - `#SBATCH --mem=64G` — Memory per node
  - `#SBATCH --time=12:00:00` — Walltime limit (HH:MM:SS)
  - `#SBATCH --job-name=descriptive_name` — Job name (appears in `squeue`)
  - `#SBATCH -e logs/job-%j.err` — Error file (use `%j` for job ID)
  - `#SBATCH -o logs/job-%j.out` — Output file
  - `#SBATCH --dependency=afterok:12345` — Chain jobs (run after job 12345 succeeds)
- Create `logs/` directory before submission or ensure the script creates it

### Environment Activation in SLURM

- Always activate required environments **after SLURM directives** and before main logic
- Load module system first: `module load micromamba` (or `module load conda`, `module load python`, etc.)
- Initialize shell hook: `eval "$(micromamba shell hook --shell=bash)"`
- Activate environment using absolute path to avoid dependency on working directory:
  ```bash
  SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
  micromamba activate "${SCRIPT_DIR}/.micromamba/envs/mlde_gpu"
  ```
- Verify activation before proceeding: optionally echo `which python` for debugging

### SLURM Output and Logging

- Direct stderr and stdout to separate or combined log files using `#SBATCH -e` and `-o`
- Use descriptive log directory structure: `logs/YYYY-MM-DD/` or `logs/job-%j/`
- Capture job metadata in logs (job ID, host, start/end time, exit code):
  ```bash
  echo "Job ID: $SLURM_JOB_ID"
  echo "Host: $HOSTNAME"
  echo "Start: $(date)"
  # ... main script ...
  echo "End: $(date)"
  echo "Exit Code: $?"
  ```
- Use `echo` with timestamps for long-running jobs to help diagnose hangs:
  ```bash
  echo "[$(date +'%Y-%m-%d %H:%M:%S')] Processing..."
  ```
- Clean up partial outputs on failure using `trap` handlers

### SLURM Environment Variables

Key variables available during job execution:
- `$SLURM_JOB_ID` — unique job ID
- `$SLURM_JOB_NAME` — job name from `--job-name`
- `$SLURM_NTASKS` — number of tasks
- `$SLURM_CPUS_PER_TASK` — CPUs allocated per task
- `$SLURM_GPUS_PER_NODE` — GPUs per node (if requested)
- `$SLURM_ARRAY_TASK_ID` — array job index (for job arrays)
- `$HOSTNAME` — compute node hostname
- Use these for dynamic configuration and logging, not for parameter passing

### SLURM-Specific Error Handling

- Test resource availability before heavy computation (check GPU visibility with `nvidia-smi` if GPUs requested)
- Catch SLURM timeout with `set -euo pipefail` + `trap` to ensure cleanup on timeout:
  ```bash
  trap 'echo "Job interrupted or timed out at $(date)"; exit 1' TERM
  ```
- Exit with meaningful codes: `0` for success, `1` for general error, `124` for timeout
- Log `SLURM_SUBMIT_DIR` and working directory at start to aid debugging

### Job Submission and Monitoring

- Submit with: `sbatch script.sh` — returns job ID
- Monitor with: `squeue -u $USER` or `squeue -j $JOBID`
- Check output in real-time: `tail -f logs/job-12345.out`
- Cancel with: `scancel $JOBID`
- Inspect job history: `sacct -j $JOBID --format=JobID,State,ExitCode,Elapsed`

## Working with JSON and YAML

- Prefer dedicated parsers (`jq` for JSON, `yq` for YAML—or `jq` on JSON converted via `yq`) over ad-hoc text processing with `grep`, `awk`, or shell string splitting
- When `jq`/`yq` are unavailable or not appropriate, choose the next most reliable parser available in your environment, and be explicit about how it should be used safely
- Validate that required fields exist and handle missing/invalid data paths explicitly (e.g., by checking `jq` exit status or using `// empty`)
- Quote jq/yq filters to prevent shell expansion and prefer `--raw-output` when you need plain strings
- Treat parser errors as fatal: combine with `set -euo pipefail` or test command success before using results
- Document parser dependencies at the top of the script and fail fast with a helpful message if `jq`/`yq` (or alternative tools) are required but not installed

```bash
#!/bin/bash

# ============================================================================
# Script Description Here
# ============================================================================

set -euo pipefail

cleanup() {
    # Remove temporary resources or perform other teardown steps as needed
    if [[ -n "${TEMP_DIR:-}" && -d "$TEMP_DIR" ]]; then
        rm -rf "$TEMP_DIR"
    fi
}

trap cleanup EXIT

# Default values
RESOURCE_GROUP=""
REQUIRED_PARAM=""
OPTIONAL_PARAM="default-value"
readonly SCRIPT_NAME="$(basename "$0")"

TEMP_DIR=""

# Functions
usage() {
    echo "Usage: $SCRIPT_NAME [OPTIONS]"
    echo "Options:"
    echo "  -g, --resource-group   Resource group (required)"
    echo "  -h, --help            Show this help"
    exit 0
}

validate_requirements() {
    if [[ -z "$RESOURCE_GROUP" ]]; then
        echo "Error: Resource group is required"
        exit 1
    fi
}

main() {
    validate_requirements

    TEMP_DIR="$(mktemp -d)"
    if [[ ! -d "$TEMP_DIR" ]]; then
        echo "Error: failed to create temporary directory" >&2
        exit 1
    fi
    
    echo "============================================================================"
    echo "Script Execution Started"
    echo "============================================================================"
    
    # Main logic here
    
    echo "============================================================================"
    echo "Script Execution Completed"
    echo "============================================================================"
}

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        -g|--resource-group)
            RESOURCE_GROUP="$2"
            shift 2
            ;;
        -h|--help)
            usage
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

# Execute main function
main "$@"

```

## Example: Complete SLURM Script

Below is a complete SLURM script demonstrating best practices, including environment activation,
error handling, logging, and cleanup. Adapt resource requests and paths for your use case.

```bash
#!/bin/bash
# ============================================================================
# SLURM Job: Run protein embedding extraction with GPU
# Purpose: Extract ESM3 embeddings for a FASTA file using GPU acceleration
# ============================================================================

#SBATCH --partition=gpuq              # GPU queue
#SBATCH --gres=gpu:P100:1             # Request 1 GPU (P100)
#SBATCH --ntasks=1                    # Single task
#SBATCH --cpus-per-task=4             # 4 CPUs per task
#SBATCH --mem=64G                     # 64 GB RAM
#SBATCH --time=12:00:00               # 12 hour walltime
#SBATCH --job-name=esm3_embedding     # Job name
#SBATCH -e logs/job-%j.err            # Error output
#SBATCH -o logs/job-%j.out            # Standard output

set -euo pipefail

# ============================================================================
# Setup and Cleanup
# ============================================================================

cleanup() {
    local exit_code=$?
    echo "[$(date +'%Y-%m-%d %H:%M:%S')] Job cleanup triggered (exit code: $exit_code)"
    
    # Remove temporary files if created
    if [[ -n "${TEMP_DIR:-}" && -d "$TEMP_DIR" ]]; then
        rm -rf "$TEMP_DIR"
        echo "[$(date +'%Y-%m-%d %H:%M:%S')] Cleaned up temporary directory: $TEMP_DIR"
    fi
    
    exit $exit_code
}

trap cleanup EXIT

# ============================================================================
# Configuration
# ============================================================================

readonly SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
readonly ENV_PATH="${SCRIPT_DIR}/.micromamba/envs/mlde_gpu"
readonly INPUT_FASTA="${SCRIPT_DIR}/notebooks/embedding_generation/input/miRFP670nano3.fasta"
readonly OUTPUT_DIR="${SCRIPT_DIR}/notebooks/embedding_generation/output"
readonly LOG_DIR="${SCRIPT_DIR}/logs"

# Optional: create log directory if it doesn't exist
mkdir -p "$LOG_DIR" "$OUTPUT_DIR"

TEMP_DIR=""

# ============================================================================
# Functions
# ============================================================================

validate_inputs() {
    if [[ ! -f "$INPUT_FASTA" ]]; then
        echo "Error: Input FASTA not found at $INPUT_FASTA" >&2
        exit 1
    fi
    
    if [[ ! -d "$ENV_PATH" ]]; then
        echo "Error: Environment not found at $ENV_PATH" >&2
        echo "Create it with: micromamba create -p $ENV_PATH -f environment_gpu.yml" >&2
        exit 1
    fi
}

activate_environment() {
    echo "[$(date +'%Y-%m-%d %H:%M:%S')] Activating environment: $ENV_PATH"
    
    module load micromamba
    eval "$(micromamba shell hook --shell=bash)"
    micromamba activate "$ENV_PATH"
    
    # Verify activation
    echo "[$(date +'%Y-%m-%d %H:%M:%S')] Python: $(which python)"
    echo "[$(date +'%Y-%m-%d %H:%M:%S')] Python version: $(python --version)"
}

check_gpu() {
    echo "[$(date +'%Y-%m-%d %H:%M:%S')] Checking GPU availability..."
    
    if ! command -v nvidia-smi &> /dev/null; then
        echo "Warning: nvidia-smi not found; GPU status unavailable" >&2
    else
        nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader
    fi
}

main() {
    echo "============================================================================"
    echo "Job Started at $(date)"
    echo "Job ID: $SLURM_JOB_ID"
    echo "Host: $HOSTNAME"
    echo "============================================================================"
    
    validate_inputs
    activate_environment
    check_gpu
    
    TEMP_DIR="$(mktemp -d)"
    echo "[$(date +'%Y-%m-%d %H:%M:%S')] Using temporary directory: $TEMP_DIR"
    
    # Main work: run embedding extraction script
    echo "[$(date +'%Y-%m-%d %H:%M:%S')] Starting embedding extraction..."
    
    python "${SCRIPT_DIR}/notebooks/embedding_generation/src/extract_esm3_embedding.py" \
        --input "$INPUT_FASTA" \
        --output "$OUTPUT_DIR" \
        --device cuda
    
    echo "[$(date +'%Y-%m-%d %H:%M:%S')] Embedding extraction completed successfully"
    
    echo "============================================================================"
    echo "Job Completed at $(date)"
    echo "============================================================================"
}

# ============================================================================
# Execution
# ============================================================================

main "$@"
```

### How to Use This Script

1. **Save** the script to `notebooks/embedding_generation/src/run_extract_esm3_embedding.sh`
2. **Make executable**: `chmod +x notebooks/embedding_generation/src/run_extract_esm3_embedding.sh`
3. **Submit job**: `sbatch notebooks/embedding_generation/src/run_extract_esm3_embedding.sh`
4. **Monitor**: `squeue -u $USER` or `tail -f logs/job-JOBID.out`
5. **Cancel** (if needed): `scancel JOBID`

### Customization for Your Workflow

- Adjust `#SBATCH` directives (partition, GPU type, memory, time) based on job requirements
- Modify `INPUT_FASTA`, `OUTPUT_DIR`, and script paths to match your analysis
- Add additional validation or preprocessing steps in `main()`
- Use `#SBATCH --array=1-10` for parameter sweeps (access index via `$SLURM_ARRAY_TASK_ID`)
- Chain jobs with `#SBATCH --dependency=afterok:12345` to create workflows
