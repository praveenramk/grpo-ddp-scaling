#!/bin/bash
# 4-GPU DDP training on the multigpu partition (needs approval). From the repo root:
#   RUN_NAME=ddp4 sbatch scripts/slurm/train_4gpu.sbatch --set run.max_steps=30
# d1013 and d1022 have only 3 GPUs; Slurm will not place a 4-GPU job there.
#SBATCH --job-name=grpo4
#SBATCH --partition=multigpu
#SBATCH --gres=gpu:v100-sxm2:4
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x.%j.out

NPROC=4
source "${SLURM_SUBMIT_DIR:-.}/scripts/slurm/common.sh"
run_train 4 configs/ddp_4gpu.yaml "$@"
