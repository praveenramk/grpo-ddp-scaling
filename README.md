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

## Training

```bash
$ENV/bin/python -m train.train --config configs/single_gpu.yaml --set run.max_steps=20       # 1 GPU, no DDP
$ENV/bin/torchrun --standalone --nproc_per_node=2 -m train.train --config configs/ddp_2gpu.yaml
```

Each run writes `runs/<run_name>/` with `config.json` (resolved config + environment),
`metrics.jsonl`, `samples.jsonl`, `summary.json` and `startup_rank<r>.json`.

## Profiling levels (`--set profiling.level=...`)

| Level | Measures | Use for |
|---|---|---|
| `minimal` | step time, data wait, quality only | the instrumentation-overhead check |
| `standard` (default) | + CUDA-synced phase timers, per-phase peak memory, prep/reward breakdown, CPU and host memory (psutil), time accounting per iteration | all timing runs |
| `full` | + torch.profiler traces, top-30 kernel table and NCCL time per rank (`profiler_*_rank<r>.*`); add `profiling.memory_snapshot=true` for a CUDA memory snapshot | a few deep-dive runs, never timing runs |

## Slurm (submit from the repo root; job logs go to `logs/`)

```bash
RUN_NAME=fp16_1gpu sbatch scripts/slurm/train_1gpu.sbatch --set run.max_steps=20
RUN_NAME=ddp2_sxm2 sbatch scripts/slurm/train_2gpu.sbatch --set run.max_steps=10
# L1 (last preference): same 2-GPU config on a PCIe node, for the NVLink vs PCIe comparison
RUN_NAME=ddp2_pcie sbatch --gres=gpu:v100-pcie:2 scripts/slurm/train_2gpu.sbatch --set run.max_steps=10
RUN_NAME=ddp4      sbatch scripts/slurm/train_4gpu.sbatch                # multigpu partition
sbatch scripts/slurm/parity.sbatch                                       # reference vs new code, 5 steps
sbatch scripts/slurm/overhead.sbatch                                     # minimal vs standard, 30 steps, 1 GPU
sbatch scripts/slurm/prep_cpu.sbatch --split train_5M --sources gsm8k_level
```

Arguments after the script name go to `train.train`. The scripts also save `job_env.txt`
(GPUs, `nvidia-smi topo -m`, torch build) and `gpu_util.csv` (1 s samples) in the run directory.

## Evaluation (GSM8K test, greedy)

```bash
sbatch scripts/slurm/eval_1gpu.sbatch --checkpoint Qwen/Qwen2.5-0.5B-Instruct       # untrained baseline
sbatch scripts/slurm/eval_1gpu.sbatch --checkpoint runs/<run>/ckpt_final            # after training (run.save_final=true)
$ENV/bin/python -m eval.check_accuracy runs/<run>                                   # grading vs difficulty, CPU only
```

`eval.json` holds accuracy (shared training grader), exact-match accuracy (strict string match, for
comparison with other GRPO write-ups), format rate, truncation rate, settings and timing (model load, generation
tok/s, time per batch); `eval_items.jsonl` holds every response. Add `--limit 64` for a quick check.

## Single-GPU baseline and training metrics

```bash
# 1-GPU baseline (gpu-short, ~1.3 h; the study's baseline is runs/fmt0.25_ep1)
RUN_NAME=base_1gpu sbatch scripts/slurm/train_1gpu.sbatch --config configs/experiments/baseline_g12.yaml
# strong scaling: same config and command, the global batch of 12 prompts is split over the GPUs
RUN_NAME=base_2gpu sbatch scripts/slurm/train_2gpu.sbatch --config configs/experiments/baseline_g12.yaml
# per-phase GPU busy time, kernels, launches, syncs and NCCL time from a profiling.level=full run
$ENV/bin/python -m analysis.profile_report runs/prof_1gpu [--rank 1]
# the same trace as 4 PNG figures (busy vs idle, kernel types, kernel durations, step timeline + memory)
$ENV/bin/python -m analysis.profile_plots runs/prof_1gpu [--rank 1] [--out docs/figures]
# GPU memory breakdown: exact persistent state, per-phase in-use/peak/reserved, estimated KV cache / logits
$ENV/bin/python -m analysis.memory_report runs/<run>
# curves (PNG + CSV) and the accuracy-parity check across runs (the first run is the reference)
$ENV/bin/python -m analysis.curves runs/fmt0.25_ep1 runs/base_2gpu
```

Live dashboard (runs with `run.tensorboard: true`; the baseline config turns it off, so `tail -f` its Slurm log instead): on the login node run `$ENV/bin/tensorboard --logdir runs --port 6006`, then on your PC
`ssh -L 6006:localhost:6006 <user>@<that login node>` and open http://localhost:6006.

## Analysis

```bash
$ENV/bin/python -m analysis.compare_runs runs/<a> runs/<b>
$ENV/bin/python -m analysis.parity runs/parity_ref_<job> runs/parity_new_<job>
$ENV/bin/python -m analysis.overhead runs/<minimal_run> runs/<standard_run>
```

## Task tracker

`docs/TASKS.csv` lists every task and milestone from `docs/PROJECT_PLAN.md` §8–§10, one row each.
`status` is one of `done`, `code_ready` (built and CPU-tested, waiting for its GPU run), `todo`, or
`optional`. When a task finishes, set `status=done`, fill `completed_on` (YYYY-MM-DD), and put the
proof in `evidence` (a commit, a run directory, or a test).
