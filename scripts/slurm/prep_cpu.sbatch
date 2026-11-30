#!/bin/bash
# CPU data preparation (dedupe + verify OpenMathInstruct-2). From the repo root:
#   sbatch scripts/slurm/prep_cpu.sbatch --split train_5M --sources gsm8k_level
#SBATCH --job-name=prep
#SBATCH --partition=courses
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x.%j.out

set -euo pipefail
ENV=${ENV:-/courses/CSYE7105.202710/students/ramkumar.pr/envs/grpo}
export HF_HOME=${HF_HOME:-/scratch/$USER/hf_cache}
cd "${SLURM_SUBMIT_DIR:-.}"
echo "job ${SLURM_JOB_ID:-local} on $(hostname) | cpus $(nproc)"
$ENV/bin/python -m data.prepare "$@"
