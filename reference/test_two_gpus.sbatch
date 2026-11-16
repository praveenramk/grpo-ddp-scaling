#!/bin/bash
# Real (not --test-only) check that gpu-short gives one job 2 GPUs.  ~2 minutes.
#   sbatch test_two_gpus.sbatch
#SBATCH --job-name=two_gpu_check
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:v100-sxm2:2
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --output=two_gpu_check.%j.out

ENV=/courses/CSYE7105.202710/students/ramkumar.pr/envs/grpo
echo "job $SLURM_JOB_ID on $(hostname) | partition $SLURM_JOB_PARTITION"
echo "Slurm says allocated: $(scontrol show job $SLURM_JOB_ID | grep -o 'AllocTRES=[^ ]*')"
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
nvidia-smi -L
$ENV/bin/torchrun --standalone --nproc_per_node=2 two_gpu_check.py
