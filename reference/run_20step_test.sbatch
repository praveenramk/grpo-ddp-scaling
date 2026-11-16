#!/bin/bash
# 20-step GRPO smoke test on 1 V100: fp16 run, then the same 20 steps in fp32 for comparison.
# Submit from the directory that contains grpo_train_v100.py:   sbatch run_20step_test.sbatch
#SBATCH --job-name=grpo20
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:v100-sxm2:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:45:00
#SBATCH --output=grpo20.%j.out

ENV=/courses/CSYE7105.202710/students/ramkumar.pr/envs/grpo
export HF_HOME=${HF_HOME:-/scratch/$USER/hf_cache}
export TOKENIZERS_PARALLELISM=false

echo "job $SLURM_JOB_ID on $(hostname) | partition $SLURM_JOB_PARTITION"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
$ENV/bin/python -c "import torch; print('torch', torch.__version__, '| cuda', torch.version.cuda, '| archs', torch.cuda.get_arch_list())"

# Same settings for both runs so they are directly comparable.
COMMON="--max_steps 20 --batch_size 4 --K 4 --max_new_tokens 256 --seed 42"

$ENV/bin/python grpo_train_v100.py $COMMON --precision fp16 --run_name test20_fp16
$ENV/bin/python grpo_train_v100.py $COMMON --precision fp32 --run_name test20_fp32
