#!/bin/bash
#SBATCH --partition=regular
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH -e logs/conservation_analysis-%j.err
#SBATCH -o logs/conservation_analysis-%j.out
#SBATCH --job-name=conservation_analysis

set -euo pipefail

# ═══════════════════════════════════════════════════════════════════════════
# Conservation Analysis: Production Run with Large Homolog Set
# ═══════════════════════════════════════════════════════════════════════════
# 
# This SLURM script runs the conservation analysis pipeline for production,
# retrieving N_HOMOLOGS=500 sequences and performing MSA + statistical testing.
#
# Usage:
#   sbatch run_conservation_analysis.sh
#
# Configuration:
#   Edit parameters below to adjust homolog count, filtering, and testing
#
# ═══════════════════════════════════════════════════════════════════════════

# Setup environment
module load micromamba
eval "$(micromamba shell hook --shell=bash)"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ENV_PATH="${SCRIPT_DIR}/.micromamba/envs/mlde_gpu"

if [[ ! -d "$ENV_PATH" ]]; then
    echo "ERROR: Environment not found at $ENV_PATH"
    echo "Create with: micromamba create -p $ENV_PATH -f environment_gpu.yml"
    exit 1
fi

micromamba activate "$ENV_PATH"

# Verify required tools
echo "Checking for required tools..."
if ! command -v mafft &> /dev/null; then
    echo "ERROR: MAFFT not found. Install with: micromamba install mafft"
    exit 1
fi
echo "✓ mafft available: $(which mafft)"

if ! python -c "import logomaker" 2>/dev/null; then
    echo "ERROR: logomaker not installed. Install with: micromamba install logomaker"
    exit 1
fi
echo "✓ logomaker available"

# Configuration for production run
N_HOMOLOGS=500
MIN_SEQ_LENGTH=100
BONFERRONI_ALPHA=0.05

echo "═══════════════════════════════════════════════════════════════════════════"
echo "Conservation Analysis: Production Run"
echo "═══════════════════════════════════════════════════════════════════════════"
echo "Configuration:"
echo "  N_HOMOLOGS: $N_HOMOLOGS"
echo "  MIN_SEQ_LENGTH: $MIN_SEQ_LENGTH"
echo "  BONFERRONI_ALPHA: $BONFERRONI_ALPHA"
echo "  Partition: regular (CPU)"
echo "  CPUs: 8"
echo "  Memory: 64G"
echo "  Time limit: 6 hours"
echo ""

# Run Python pipeline
echo "Starting conservation analysis pipeline..."
cd "$SCRIPT_DIR/scripts/msa"

python conservation_pipeline.py \
    --n_homologs "$N_HOMOLOGS" \
    --min_seq_length "$MIN_SEQ_LENGTH" \
    --bonferroni_alpha "$BONFERRONI_ALPHA" \
    --output_dir "../../notebooks/interpret_model/output/conservation_analysis_production"

if [[ $? -eq 0 ]]; then
    echo ""
    echo "✓ Conservation analysis complete!"
    echo "  Results: notebooks/interpret_model/output/conservation_analysis_production/"
    echo "  Figures: notebooks/interpret_model/artifacts/conservation_analysis_production/"
else
    echo ""
    echo "ERROR: Pipeline failed!"
    exit 1
fi

echo "═══════════════════════════════════════════════════════════════════════════"
