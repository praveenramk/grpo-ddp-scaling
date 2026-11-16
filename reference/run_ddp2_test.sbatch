#!/bin/bash
# 2-GPU check on gpu-short: interconnect, all-reduce cost, and a 10-step DDP smoke test.
# NVLink node (default):   sbatch run_ddp2_test.sbatch
# PCIe node:               sbatch --gres=gpu:v100-pcie:2 --export=ALL,TAG=pcie run_ddp2_test.sbatch
# gpu-short allows 2 GPUs per user in total, so run the two variants one after the other.
#SBATCH --job-name=ddp2
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:v100-sxm2:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=ddp2.%j.out

TAG=${TAG:-sxm2}
ENV=/courses/CSYE7105.202710/students/ramkumar.pr/envs/grpo
export HF_HOME=${HF_HOME:-/scratch/$USER/hf_cache}
export TOKENIZERS_PARALLELISM=false

echo "job $SLURM_JOB_ID on $(hostname) | tag $TAG"
nvidia-smi --query-gpu=index,name,memory.total --format=csv
echo "=== topology (NV# = NVLink, PIX/PHB/NODE/SYS = PCIe) ==="
nvidia-smi topo -m

echo "=== all-reduce benchmark ==="
$ENV/bin/torchrun --standalone --nproc_per_node=2 allreduce_bench.py

echo "=== 10-step DDP smoke test ==="
$ENV/bin/torchrun --standalone --nproc_per_node=2 grpo_train_v100.py \
    --max_steps 10 --batch_size 1 --precision fp16 --run_name ddp2_${TAG}_test
