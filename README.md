# GRPO DDP scaling on V100s

GRPO post-training of Qwen2.5-0.5B-Instruct scaled from 1 to 4 V100 GPUs with plain PyTorch DDP
(CSYE7105 course project). See `docs/PROJECT_PLAN.md` for the design and `CLAUDE.md` for repo rules.

## Setup (Northeastern Explorer)

```bash
ENV=/courses/CSYE7105.202710/students/ramkumar.pr/envs/grpo   # Python 3.12, PyTorch 2.14 + CUDA 12.6
export HF_HOME=/scratch/$USER/hf_cache
export TOKENIZERS_PARALLELISM=false
```

## Tests (CPU, login node)

```bash
$ENV/bin/python -m pytest tests -q
$ENV/bin/python -m eval.grader          # grader self-test
```

## Data (CPU node)

```bash
srun -p short -c 32 --mem=64G --time=02:00:00 \
  $ENV/bin/python -m data.prepare --split train_5M --sources gsm8k_level
```

## Configs

`configs/base.yaml` holds every default; other files override only what they change.
Overrides: `--config configs/ddp_2gpu.yaml --set grpo.K=4 --set run.max_steps=30`.

Training, evaluation, profiling and Slurm scripts are added in later milestones.
