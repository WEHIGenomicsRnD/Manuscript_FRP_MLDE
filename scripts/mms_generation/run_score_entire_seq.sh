#!/bin/bash
#SBATCH --partition=gpuq
#SBATCH --gres=gpu:A30:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=4:00:00
#SBATCH -e logs/mms-%j.err
#SBATCH -o logs/mms-%j.out
#SBATCH --job-name=mms
#SBATCH --mail-type=END
#SBATCH --mail-user=brown.d@wehi.edu.au

set -euo pipefail

# Masked marginal fitness scoring for protein mutations using ESM3.
#
# This script computes masked marginal fitness scores using the masked marginal method:
#   Fitness = Σ_{i∈M} [log p(x_i^mut | x_{-i}) - log p(x_i^WT | x_{-i})]
#
# REQUIREMENTS:
#   - Input FASTA with mutant sequences
#   - Wild-type reference FASTA (single sequence)
#   - Sequence IDs must contain mutation notation (e.g., "A23F" or "A23F_G45D")
#
# USAGE:
#   sbatch scripts/nll_generation/run_score_entire_seq.sh

BASE_DIR=/vast/projects/G000448_Protein_Design/Repos/Manuscript_FRP_MLDE/

#---- Activate environment
module load micromamba;
eval "$(micromamba shell hook --shell=bash)";
micromamba activate ${BASE_DIR}.micromamba/envs/mlde_gpu;

#---- Configure input/output paths
MUTANT_FASTA="${BASE_DIR}data/sequences/miRFP670nano3_tested_seqs.fasta"
WILD_TYPE_FASTA="${BASE_DIR}data/sequences/miRFP670nano3.fasta"
OUTPUT_CSV="${BASE_DIR}data/plm/miRFP670nano3_tested_seqs_mms.csv.gz"

#---- Run masked marginal scoring
python ${BASE_DIR}scripts/mms_generation/score_entire_seq.py \
    --input-fasta "${MUTANT_FASTA}" \
    --wild-type-fasta "${WILD_TYPE_FASTA}" \
    --output-csv "${OUTPUT_CSV}" \
    --model-type esm3_open \
    --device cpu
