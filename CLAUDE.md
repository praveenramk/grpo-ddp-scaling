# CLAUDE.md

GRPO post-training of Qwen2.5-0.5B-Instruct, scaled from 1 to 4 V100 GPUs with plain PyTorch DDP. This is a parallel-computing course project (CSYE7105): what matters is speedup, efficiency, communication overhead and bottleneck analysis, not accuracy.

**Read `docs/PROJECT_PLAN.md` before writing code.** It holds the module specs, the behaviors to preserve, the parallelism ideas, the experiments and the two-week milestone order.

## Source of truth

- `reference/grpo_train_v100.py` is the working single-file implementation. Port its behavior into the modules described in the plan; do not change the GRPO algorithm or its defaults.
- Approved exceptions for the strong-scaling study (`configs/experiments/baseline_g12.yaml`), used identically on every GPU count: `kl_coef: 0` with no reference model (Nov 19); `ppo_epochs: 1`, `format_reward: 0.25`, `lr: 2e-6` / `min_lr: 2e-7`, 300 steps (Nov 20, after the pilots in `docs/TASKS.csv` B1.13/B1.16). The 1-GPU baseline is `runs/fmt0.25_ep1`. `configs/base.yaml` keeps the reference algorithm (`kl_coef: 0.005`, 4 epochs, format 1.0, lr 1e-5), which the parity check uses.
- Other files in `reference/` (benchmarks, dataset checks, Slurm scripts) are working tools to port or reuse.

## Hard rules

- Plain `torch.distributed` + DDP + NCCL + `torchrun`, and Hugging Face `transformers`. No TRL, Accelerate, DeepSpeed, Lightning, FSDP, vLLM, SGLang or flash-attn.
- V100 = compute capability 7.0: **never use bf16**. fp16 autocast + fp32 master weights + `torch.amp.GradScaler("cuda", init_scale=1024)`; fp32 mode for comparison.
- Design is **collocated, synchronous, on-policy** (plan §1, System design): the same model instance generates and trains on each GPU; no separate inference engine, weight broadcast, rollout queue or async rollouts.
- Every entry point runs with `python -m ...` (1 GPU, no DDP wrapper) and with `torchrun --standalone --nproc_per_node=N -m ...`.
- All settings come from `configs/*.yaml` with `--set a.b=value` overrides. Each run writes its resolved config and environment to `runs/<run_name>/config.json`.
- Keep pure logic CPU-testable; add a unit test with every piece of logic.
- No new dependencies without asking. No hardcoded paths outside `configs/` and `scripts/slurm/`.
- Measurement discipline: CUDA-synchronized phase timers; no `.item()`/logging inside timed regions beyond what the reference does; one cross-rank metric reduction per step; the torch profiler is opt-in and never on during timing runs.

## Environment (Northeastern Explorer)

```bash
ENV=/courses/CSYE7105.202710/students/ramkumar.pr/envs/grpo      # Python 3.12, PyTorch 2.14 + CUDA 12.6
export HF_HOME=/scratch/$USER/hf_cache
export TOKENIZERS_PARALLELISM=false
```

Partitions: `gpu` (1 GPU/job, 8 h), `gpu-short` (2 GPUs/job verified, 2 h, 2 GPUs per user), `multigpu` (up to 8 GPUs, 24 h, approval pending), `short` (CPU). Use `--gres=gpu:v100-sxm2:N` for NVLink nodes and `--gres=gpu:v100-pcie:2` for PCIe nodes. With torchrun, sbatch uses `--ntasks=1`.

## Common commands

```bash
$ENV/bin/python -m pytest tests -q                                   # CPU unit tests (login node)
$ENV/bin/python -m data.prepare --split train_5M --sources gsm8k_level   # CPU node
$ENV/bin/python -m train.train --config configs/single_gpu.yaml --set run.max_steps=20
$ENV/bin/torchrun --standalone --nproc_per_node=2 -m train.train --config configs/ddp_2gpu.yaml
$ENV/bin/python -m eval.evaluate --checkpoint runs/<run>/ckpt_final --limit 1319
$ENV/bin/python -m analysis.compare_runs runs/<a> runs/<b>
sbatch scripts/slurm/train_2gpu.sbatch                               # NVLink; PCIe: --gres=gpu:v100-pcie:2
```

## Working style

Follow the milestone order in `docs/PROJECT_PLAN.md` §10. Finish and test one milestone before the next. After each milestone, report what changed, how it was tested, and the exact Explorer command to run it.

Track progress in `docs/TASKS.csv`. After each milestone, and whenever a GPU result comes back, update the matching rows: `status` (`done`, `code_ready`, `todo` or `optional`), `completed_on` (YYYY-MM-DD) and `evidence` (a commit, run directory or test). Add a row for any new task.
