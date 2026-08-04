#!/bin/bash
#SBATCH --partition=gpuq
#SBATCH --gres=gpu:A30:1
#SBATCH --ntasks=1
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH -e logs/esm3-%j.err
#SBATCH -o logs/esm3-%j.out
#SBATCH --job-name=esm3_emb
#SBATCH --mail-type=END
#SBATCH --mail-user=brown.d@wehi.edu.au

set -euo pipefail

#---- Imports
module load micromamba;
eval "$(micromamba shell hook --shell=bash)";
micromamba activate /vast/scratch/users/brown.d/envs/esm3_embedding;
# Reinstall in case the env is old
#micromamba create -p /vast/scratch/users/brown.d/envs/esm3_embedding pip pytorch::pytorch-cuda
#micromamba activate /vast/scratch/users/brown.d/envs/esm3_embedding
#pip install esm httpx

BASE_DIR=/home/users/allstaff/brown.d/Projects/M000597_Protein_MLDE/
INPUT_FILE=${BASE_DIR}notebooks/Daniel/4_select_round4/output/miRFPnano3_round4_multimutants.fasta
OUTPUT_FILE=${BASE_DIR}notebooks/Daniel/4_select_round4/output/miRFPnano3_round4_multimutants_embeddings.csv.gz

python ${BASE_DIR}notebooks/Daniel/4_select_round4/src/extract_esm3_embedding.py \
    --fasta_file ${INPUT_FILE} \
    --output_file ${OUTPUT_FILE} \
    --device_name cuda \
    --batch_size 16
