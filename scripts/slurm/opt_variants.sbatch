#!/bin/bash
# B2.4 optimization attempts in ONE job (one queue wait), from the repo root:
#   sbatch scripts/slurm/opt_variants.sbatch
#   VARIANTS="ctrl o2" STEPS=50 sbatch scripts/slurm/opt_variants.sbatch     # a subset
#   1-GPU partitions (e.g. courses-gpu allows 1 GPU per job; 2 GPUs -> QOSMaxGRESPerJob, never starts):
#     sbatch -p <partition> --gres=gpu:v100-sxm2:1 scripts/slurm/opt_variants.sbatch   # skips the all-reduce bench
#
# 1) 50-step 1-GPU timing runs of baseline_g12 + O1, back to back on the SAME GPU (the first of the
#    two), so node-to-node noise cancels in the comparison:
#      ctrl  O1 only (control, same node)
#      o2    + parallel.fp16_kv_cache=true      (exact)
#      o3    + parallel.generate_sdpa=math      (equal up to rounding)
#      o2o3  both
#    Same settings as runs/unopt_1gpu_t50 and runs/o1_1gpu_t50: eval off, profiler off, no checkpoint,
#    4 CPU threads.
# 2) the all-reduce microbenchmark on both GPUs (M7.2) -> runs/allreduce_2gpu_<tag>.json
# 3) analysis.compare_runs over the variants -> logs and runs/opt_variants_<tag>.txt
#SBATCH --job-name=optvar
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:v100-sxm2:2
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x.%j.out

NPROC=1                                    # the timing runs use one GPU (OMP threads = 4, as before)
source "${SLURM_SUBMIT_DIR:-.}/scripts/slurm/common.sh"
STEPS=${STEPS:-50}
TAG=${TAG:-${SLURM_JOB_ID:-local}}
VARIANTS=${VARIANTS:-ctrl o2 o3 o2o3}
CFG=configs/experiments/baseline_g12.yaml
COMMON=(--config "$CFG" --set parallel.reuse_epoch0_logprobs=true --set run.stop_after="$STEPS"
        --set eval.every=0 --set run.save_final=false --set profiling.level=standard)

variant_args() {
    case "$1" in
        ctrl) ;;
        o2)   echo "--set parallel.fp16_kv_cache=true" ;;
        o3)   echo "--set parallel.generate_sdpa=math" ;;
        o2o3) echo "--set parallel.fp16_kv_cache=true --set parallel.generate_sdpa=math" ;;
        *)    echo "unknown variant $1" >&2; exit 1 ;;
    esac
}

ALL_GPUS=${CUDA_VISIBLE_DEVICES:-0,1}
RUNS=()
for V in $VARIANTS; do
    NAME=opt_${V}_t${STEPS}_$TAG
    # shellcheck disable=SC2046
    EXTRA=($(variant_args "$V"))
    export CUDA_VISIBLE_DEVICES=${ALL_GPUS%%,*}
    job_header "$OUT_DIR/$NAME"
    start_gpu_logger "$OUT_DIR/$NAME"
    launch 1 "${COMMON[@]}" ${EXTRA[@]+"${EXTRA[@]}"} \
        --set run.out_dir="$OUT_DIR" --set run.run_name="$NAME" || echo "variant $V FAILED" >&2
    stop_gpu_logger
    RUNS+=("$OUT_DIR/$NAME")
done

export CUDA_VISIBLE_DEVICES=$ALL_GPUS
N_GPUS=$(echo "$ALL_GPUS" | tr ',' '\n' | grep -c .)
if [[ "$N_GPUS" -ge 2 ]]; then
    echo "=== all-reduce benchmark, 2 GPUs ==="
    $TORCHRUN --standalone --nproc_per_node=2 -m bench.allreduce_bench --out "$OUT_DIR/allreduce_2gpu_$TAG.json" \
        || echo "all-reduce benchmark FAILED" >&2
else
    echo "=== all-reduce benchmark skipped: this job has $N_GPUS GPU (submit a 2-GPU job for it) ==="
fi

echo "=== comparison (first column = control) ==="
$PY -m analysis.compare_runs "${RUNS[@]}" | tee "$OUT_DIR/opt_variants_$TAG.txt"
