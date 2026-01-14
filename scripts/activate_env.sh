#!/bin/bash
# Activate the MLDE GPU environment
# Usage: source scripts/activate_env.sh

set -euo pipefail

# Load micromamba module
module load micromamba

# Initialize micromamba shell hook
eval "$(micromamba shell hook --shell=bash)"

# Activate the environment
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_PATH="${SCRIPT_DIR}/.micromamba/envs/mlde_gpu"

if [[ ! -d "$ENV_PATH" ]]; then
    echo "Error: Environment not found at $ENV_PATH"
    echo "Please create it first with: micromamba create -p $ENV_PATH -f environment_gpu.yml"
    return 1
fi

micromamba activate "$ENV_PATH"
echo "✓ MLDE GPU environment activated: $ENV_PATH"
