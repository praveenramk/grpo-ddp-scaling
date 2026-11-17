#!/bin/bash
# Greedy GSM8K evaluation on 1 GPU. From the repo root:
#   sbatch scripts/slurm/eval_1gpu.sbatch --checkpoint runs/<run>/ckpt_final
#   sbatch scripts/slurm/eval_1gpu.sbatch --checkpoint Qwen/Qwen2.5-0.5B-Instruct    # untrained baseline
#   quick check: ... --limit 64
# Results: <checkpoint>/eval/ for a checkpoint directory, or runs/eval_<job id>/ for a model name
# (override with --out_dir). Arguments are passed to eval.evaluate.
#SBATCH --job-name=eval
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:v100-sxm2:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x.%j.out

NPROC=1
source "${SLURM_SUBMIT_DIR:-.}/scripts/slurm/common.sh"

# work out the output directory so the GPU log lands next to eval.json
OUT=""
prev=""
for a in "$@"; do
    [[ "$prev" == "--out_dir" ]] && OUT=$a
    [[ "$prev" == "--checkpoint" ]] && CKPT=$a
    prev=$a
done
if [[ -z "$OUT" ]]; then
    if [[ -d "${CKPT:-}" ]]; then OUT="$CKPT/eval"; else OUT="$OUT_DIR/eval_${SLURM_JOB_ID:-$(date +%Y%m%d_%H%M%S)}"; fi
fi

job_header "$OUT"
start_gpu_logger "$OUT"
$PY -m eval.evaluate --out_dir "$OUT" "$@"
stop_gpu_logger
