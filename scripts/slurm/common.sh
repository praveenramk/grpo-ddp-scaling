#!/bin/bash
# Sourced by every sbatch script. Expects NPROC (GPUs used by this job) to be set.
# Submit from the repo root: sbatch scripts/slurm/<script>.sbatch [train args...]
set -euo pipefail

ENV=${ENV:-/courses/CSYE7105.202710/students/ramkumar.pr/envs/grpo}
PY=$ENV/bin/python
TORCHRUN=$ENV/bin/torchrun
export HF_HOME=${HF_HOME:-/scratch/$USER/hf_cache}
export TOKENIZERS_PARALLELISM=false
NPROC=${NPROC:-1}
export OMP_NUM_THREADS=$(( ${SLURM_CPUS_PER_TASK:-$NPROC} / NPROC > 0 ? ${SLURM_CPUS_PER_TASK:-$NPROC} / NPROC : 1 ))

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
if [[ ! -f train/train.py ]]; then
    echo "ERROR: submit from the repo root (no train/train.py in $(pwd))" >&2
    exit 1
fi

OUT_DIR=${OUT_DIR:-runs}

# job_header <run_dir>: environment, GPUs and topology into the log and the run directory
job_header() {
    local dir=$1
    mkdir -p "$dir"
    {
        echo "job ${SLURM_JOB_ID:-local} on $(hostname) | partition ${SLURM_JOB_PARTITION:-none} | nproc $NPROC"
        echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset} | OMP_NUM_THREADS=$OMP_NUM_THREADS"
        nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv
        echo "=== topology (NV# = NVLink, PIX/PHB/NODE/SYS = PCIe) ==="
        nvidia-smi topo -m
        $PY -c "import torch; print('torch', torch.__version__, '| cuda', torch.version.cuda, '| archs', torch.cuda.get_arch_list())"
    } 2>&1 | tee "$dir/job_env.txt"
}

# GPU utilization sampled every second into <run_dir>/gpu_util.csv; stopped on exit
GPU_LOGGER_PID=""
start_gpu_logger() {
    nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 1 > "$1/gpu_util.csv" &
    GPU_LOGGER_PID=$!
}
stop_gpu_logger() {
    if [[ -n "$GPU_LOGGER_PID" ]]; then kill "$GPU_LOGGER_PID" 2>/dev/null || true; GPU_LOGGER_PID=""; fi
}
trap stop_gpu_logger EXIT

# launch <nproc> <train args...>: plain python on 1 GPU (no DDP), torchrun otherwise
launch() {
    local n=$1; shift
    if [[ "$n" -eq 1 ]]; then
        $PY -m train.train "$@"
    else
        $TORCHRUN --standalone --nproc_per_node="$n" -m train.train "$@"
    fi
}

# run_train <nproc> <default config> <train args...>: one training run with logs in runs/$RUN_NAME
run_train() {
    local n=$1 default_cfg=$2; shift 2
    RUN_NAME=${RUN_NAME:-train_${n}gpu_${SLURM_JOB_ID:-$(date +%Y%m%d_%H%M%S)}}
    local dir="$OUT_DIR/$RUN_NAME"
    local cfg_args=()
    [[ " $* " == *" --config "* ]] || cfg_args=(--config "$default_cfg")
    job_header "$dir"
    start_gpu_logger "$dir"
    launch "$n" ${cfg_args[@]+"${cfg_args[@]}"} "$@" --set run.out_dir="$OUT_DIR" --set run.run_name="$RUN_NAME"
    stop_gpu_logger
}
