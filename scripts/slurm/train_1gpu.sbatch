#!/bin/bash
# 1-GPU training (plain python, no DDP wrapper). From the repo root:
#   RUN_NAME=fp16_1gpu sbatch scripts/slurm/train_1gpu.sbatch --set run.max_steps=20
# Long runs: sbatch -p gpu --time=08:00:00 scripts/slurm/train_1gpu.sbatch ...
#SBATCH --job-name=grpo1
#SBATCH --partition=courses-gpu
#SBATCH --gres=gpu:v100-sxm2:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x.%j.out

NPROC=1
source "${SLURM_SUBMIT_DIR:-.}/scripts/slurm/common.sh"
run_train 1 configs/single_gpu.yaml "$@"
