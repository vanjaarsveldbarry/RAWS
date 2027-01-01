#!/usr/bin/env bash
#SBATCH --job-name=process_domains
#SBATCH --partition=defq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=180G
#SBATCH --time=04:00:00
#SBATCH --output=%x_%j.log

# Write the model domains to catalogue/preprocess_output/domains.
# Submit from this folder: sbatch process_domains.slurm
set -euo pipefail

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
pixi run python -u process_domains.py
