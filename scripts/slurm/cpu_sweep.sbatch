#!/bin/bash
# B2.7 CPU scaling: the data pipeline (data.prepare) with 1..32 verification workers, from the repo root:
#   sbatch scripts/slurm/cpu_sweep.sbatch
#   WORKERS="1 4 16" LIMIT=1000000 sbatch scripts/slurm/cpu_sweep.sbatch     # a smaller sweep
#
# Each run loads + dedupes serially, then verifies answers in a multiprocessing Pool of N workers
# (the parallel part), then writes parquet. Stage times and rows/s go to
# runs/cpu_sweep_<tag>/w<N>_stats.json; analysis.plots --cpu-sweep runs/cpu_sweep_<tag> plots
# speedup and efficiency of the verify stage and the whole pipeline (Amdahl: load is serial).
# Outputs stay in the sweep folder; data/processed/ is not touched.
#SBATCH --job-name=cpusweep
#SBATCH --partition=short
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x.%j.out

set -euo pipefail
ENV=${ENV:-/courses/CSYE7105.202710/students/ramkumar.pr/envs/grpo}
export HF_HOME=${HF_HOME:-/scratch/$USER/hf_cache}
cd "${SLURM_SUBMIT_DIR:-.}"
TAG=${TAG:-${SLURM_JOB_ID:-local}}
WORKERS=${WORKERS:-1 2 4 8 16 32}
LIMIT=${LIMIT:-0}
OUT=${OUT_DIR:-runs}/cpu_sweep_$TAG
mkdir -p "$OUT"
{
    echo "job ${SLURM_JOB_ID:-local} on $(hostname) | cpus $(nproc) | workers $WORKERS | limit $LIMIT"
    lscpu | grep -E "Model name|Socket|Core|Thread" || true
} | tee "$OUT/job_env.txt"

# one untimed run first so every timed run reads the dataset from the local HF cache
$ENV/bin/python -m data.prepare --limit 1000 --out_dir "$OUT/warmup" --out_name warmup > /dev/null

for N in $WORKERS; do
    echo "=== $N workers ==="
    $ENV/bin/python -m data.prepare --workers "$N" --limit "$LIMIT" --out_dir "$OUT" --out_name "w$N" \
        | grep -E '"(workers|rows_after_filters|verify_rows_per_s|wall_time_s)"' || echo "workers=$N FAILED" >&2
    rm -f "$OUT/w$N.parquet"
done
rm -rf "$OUT/warmup"
echo "plot: \$ENV/bin/python -m analysis.plots --cpu-sweep $OUT --out docs/figures/report"
