#!/bin/bash
#SBATCH -J ercot_batt
#SBATCH -c 8
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH -o logs/%x_%j.out
set -e
# Gradient boosting uses OpenMP; match its threads to the cores SLURM gave us.
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

cd /orcd/home/002/lshudson/ercot-battery-arbitrage
module load miniforge
source .venv/bin/activate

python -W ignore run_advanced.py \
  --data data --fund fund --hub HB_HOUSTON \
  --test-start 2025-01-01 --warmup-start 2024-01-01 --out results
