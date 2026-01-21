#!/bin/bash
#SBATCH --partition=gpuq
#SBATCH --gres=gpu:A30:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH -e logs/score_nll-%j.err
#SBATCH -o logs/score_nll-%j.out
#SBATCH --job-name=score_nll
#SBATCH --mail-type=END
#SBATCH --mail-user=brown.d@wehi.edu.au

set -euo pipefail

BASE_DIR=/vast/projects/G000448_Protein_Design/Repos/Manuscript_FRP_MLDE/

#---- Imports
module load micromamba;
eval "$(micromamba shell hook --shell=bash)";
micromamba activate ${BASE_DIR}.micromamba/envs/mlde_gpu;

python ${BASE_DIR}scripts/nll_generation/score_entire_seq.py \
    --input-fasta ${BASE_DIR}data/sequences/miRFP670nano3_tested_seqs.fasta \
    --output-csv ${BASE_DIR}data/plm/miRFP670nano3_tested_seqs_nll_scores.csv.gz \
    --model-type esm3_open \
    --device cuda
