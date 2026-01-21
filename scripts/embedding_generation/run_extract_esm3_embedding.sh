#!/bin/bash
#SBATCH --partition=gpuq
#SBATCH --gres=gpu:P100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH -e logs/esm3-%j.err
#SBATCH -o logs/esm3-%j.out
#SBATCH --job-name=esm3_emb
#SBATCH --mail-type=END
#SBATCH --mail-user=brown.d@wehi.edu.au

set -euo pipefail

BASE_DIR=/vast/projects/G000448_Protein_Design/Repos/Manuscript_FRP_MLDE/

#---- Imports
module load micromamba;
eval "$(micromamba shell hook --shell=bash)";
micromamba activate ${BASE_DIR}.micromamba/envs/mlde_gpu;

python ${BASE_DIR}scripts/embedding_generation/extract_esm3_embedding.py \
    --fasta_file ${BASE_DIR}data/sequences/miRFPnano3_mutants.fasta \
    --output_file ${BASE_DIR}data/plm/miRFPnano3_mutants_embeddings.csv.gz \
    --device_name cpu \
    --batch_size 16
