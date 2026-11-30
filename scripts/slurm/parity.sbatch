#!/bin/bash
# Parity check (milestone 2): reference/grpo_train_v100.py vs the new code on the same V100,
# 5 steps, same seed, 1 prompt x 4 rollouts, fp16, the same 2,000 streamed problems, and the
# reference's GradScaler init_scale (65536). From the repo root:
#   sbatch scripts/slurm/parity.sbatch
#SBATCH --job-name=parity
#SBATCH --partition=courses-gpu
#SBATCH --gres=gpu:v100-sxm2:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x.%j.out

NPROC=1
source "${SLURM_SUBMIT_DIR:-.}/scripts/slurm/common.sh"
STEPS=${STEPS:-5}
TAG=${TAG:-${SLURM_JOB_ID:-local}}
REF=parity_ref_$TAG
NEW=parity_new_$TAG

job_header "$OUT_DIR/$REF"
echo "=== reference ==="
# reference streams OMI-2 because ./omi2_grpo_prompts.parquet does not exist at the repo root
$PY reference/grpo_train_v100.py --max_steps "$STEPS" --batch_size 1 --K 4 --max_new_tokens 256 \
    --precision fp16 --seed 42 --out_dir "$OUT_DIR" --run_name "$REF" \
    --data_path "__stream__"

echo "=== new code ==="
$PY -m train.train --config configs/single_gpu.yaml \
    --set run.max_steps="$STEPS" --set grpo.batch_size=1 --set grpo.K=4 --set grpo.max_new_tokens=256 \
    --set precision.mode=fp16 --set precision.init_scale=65536 --set run.seed=42 \
    --set data.path="__stream__" --set run.summary_skip=2 \
    --set run.out_dir="$OUT_DIR" --set run.run_name="$NEW"

echo "=== parity ==="
$PY -m analysis.parity "$OUT_DIR/$REF" "$OUT_DIR/$NEW"
