#!/bin/bash
# Instrumentation-overhead check (plan §7): the same 30 steps at profiling.level=minimal and
# standard, back to back on the same GPU(s), then analysis.overhead. From the repo root:
#   1 GPU:  sbatch scripts/slurm/overhead.sbatch
#   2 GPUs: sbatch --gres=gpu:v100-sxm2:2 --cpus-per-task=8 --export=ALL,NPROC=2 scripts/slurm/overhead.sbatch
#SBATCH --job-name=overhead
#SBATCH --partition=courses-gpu
#SBATCH --gres=gpu:v100-sxm2:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x.%j.out

NPROC=${NPROC:-1}
source "${SLURM_SUBMIT_DIR:-.}/scripts/slurm/common.sh"
STEPS=${STEPS:-30}
TAG=${TAG:-${SLURM_JOB_ID:-local}}
CFG=configs/single_gpu.yaml
[[ "$NPROC" -gt 1 ]] && CFG=configs/ddp_2gpu.yaml

for LEVEL in minimal standard; do
    NAME=overhead_${NPROC}gpu_${LEVEL}_$TAG
    job_header "$OUT_DIR/$NAME"
    start_gpu_logger "$OUT_DIR/$NAME"
    launch "$NPROC" --config "$CFG" --set run.max_steps="$STEPS" --set profiling.level="$LEVEL" \
        --set run.out_dir="$OUT_DIR" --set run.run_name="$NAME" "$@"
    stop_gpu_logger
done

$PY -m analysis.overhead "$OUT_DIR/overhead_${NPROC}gpu_minimal_$TAG" "$OUT_DIR/overhead_${NPROC}gpu_standard_$TAG"
