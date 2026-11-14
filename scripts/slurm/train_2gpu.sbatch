#!/bin/bash
# 2-GPU DDP training. From the repo root:
#   NVLink: RUN_NAME=ddp2_sxm2 sbatch scripts/slurm/train_2gpu.sbatch --set run.max_steps=10
#   PCIe:   RUN_NAME=ddp2_pcie sbatch --gres=gpu:v100-pcie:2 scripts/slurm/train_2gpu.sbatch ...
# gpu-short allows 2 GPUs per user in total: run NVLink and PCIe jobs one after the other.
#SBATCH --job-name=grpo2
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:v100-sxm2:2
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x.%j.out

NPROC=2
source "${SLURM_SUBMIT_DIR:-.}/scripts/slurm/common.sh"
run_train 2 configs/ddp_2gpu.yaml "$@"
