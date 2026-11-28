# GRPO DDP scaling on V100s: implementation plan

Written November 11, 2026. Build window: November 11–24 (two weeks). November 25 – December 7 is reserved for code review, cleanup, the report and slides. Presentations are on December 8 or 11.

This document is the brief for Claude Code. Read it fully before writing code, and treat `reference/grpo_train_v100.py` as the source of truth for the algorithm and its behavior.

---

## 1. Purpose and constraints

**Goal.** Measure how well GRPO post-training of Qwen2.5-0.5B-Instruct scales from 1 to 4 GPUs with PyTorch DDP, find what limits that scaling, and evaluate targeted optimizations. This is the CSYE7105 (High Performance Parallel ML) course project.

**What is graded.** How parallelism concepts are applied and analyzed: speedup, parallel efficiency, communication and synchronization overhead, resource utilization, bottleneck analysis and optimization attempts. Accuracy is not graded beyond showing that training quality stays comparable across configurations. Limited speedup still earns credit when the analysis is sound.

**Hard constraints.**

- Plain PyTorch distributed (`torch.distributed`, DDP, NCCL, `torchrun`) plus Hugging Face `transformers`. **No** TRL, Accelerate, DeepSpeed, Lightning, vLLM, SGLang, flash-attn, or FSDP.
- Hardware: NVIDIA V100 (compute capability 7.0). **No bf16** anywhere. Use fp16 autocast with fp32 master weights and a GradScaler, plus an fp32 mode for comparison.
- Every training entry point must run both ways: `python -m train.train ...` (one GPU, no DDP wrapper) and `torchrun --standalone --nproc_per_node=N -m train.train ...` (N GPUs, DDP).
- The GRPO algorithm and its default hyperparameters stay fixed. Optimizations change *how* the step runs, not *what* it computes, unless a section below says otherwise.

**Environment (Northeastern Explorer, Slurm).**

| Item | Value |
|---|---|
| Python env | `/courses/CSYE7105.202710/students/ramkumar.pr/envs/grpo` (Python 3.12). Job scripts call `$ENV/bin/python` and `$ENV/bin/torchrun` by full path. |
| PyTorch | 2.14 with CUDA 12.6 (`torch==2.14.*` from the cu126 index). 2.15 dropped Volta; cu128/cu129 builds lack sm_70 kernels. |
| Other packages | `transformers`, `datasets`, `math-verify`, `pandas`, `pyarrow`, `pyyaml`, `tensorboard`, `matplotlib`, `pytest`, `psutil`; optional `py-spy` for Python-side sampling profiles |
| HF cache | `HF_HOME=/scratch/$USER/hf_cache` |
| Model | `Qwen/Qwen2.5-0.5B-Instruct`: 494M params, ~152k vocab, separate pad and EOS tokens; checkpoint stored in bf16 (load policy as fp32, reference as fp16) |
| Dataset | `nvidia/OpenMathInstruct-2`, split `train_5M` (6.55 GB, 5M rows, ~2.2B tokens) |
| Eval set | `openai/gsm8k`, config `main`, split `test` (1,319 problems) |
| Compute | Explorer only (the professor recommends the cluster): 1–2 GPUs on `gpu-short` now, 3–4 GPUs on `multigpu` once approved |

**Slurm partitions (verified).**

| Partition | GPUs per job | Max time | Use |
|---|---|---|---|
| `gpu` | 1 | 8 h | Single-GPU work |
| `gpu-short` | **2** (verified with real jobs, despite docs saying 1) | 2 h | 2-GPU runs; NVLink nodes (`v100-sxm2`) and PCIe nodes (`v100-pcie`) |
| `multigpu` | up to 8 | 24 h | 3–4 GPU runs; **approval pending** |
| `short` | CPU only | — | Data preparation |

Per-user limits: 2 GPUs at a time on `gpu-short`, 4 on `gpu`, 8 on `multigpu`. V100-SXM2 nodes (`d10xx`) have 4 GPUs with NVLink (NV2 between pairs, verified on d1002); `d1013` and `d1022` have only 3. V100-PCIe nodes (`c2204`–`c2207`) have 2 GPUs.

### System design: collocated, synchronous, on-policy

This project uses **collocated, synchronous, on-policy GRPO, scaled with data parallelism**. Keep this design; the study measures it, it does not replace it.

| RL systems strategy | Used | In this repo |
|---|---|---|
| Collocation | **Yes** | Every GPU runs generation and training with the **same PyTorch model instance** (`policy.generate`, then forward/backward). There is no separate inference engine, so no weights are ever transferred; the price is slower generation than an optimized engine. |
| Disaggregated serving | No | No GPUs are dedicated to generation; every rank runs the full step on its own prompts. |
| Asynchronous RL | No | The six phases run in order every step, and rollouts always come from the current weights. |

Rules for the code:

- One process per GPU. Each rank owns its prompts end to end: generate, score, train. The only cross-GPU traffic is the DDP gradient all-reduce and the once-per-step metric reduction.
- No separate generation process, no weight broadcast, no rollout queue or buffer, no stale-policy (importance) correction.
- The one allowed overlap is O8 (§8): the CPU reward computation may run while the GPU computes logprobs, because it does not change what is computed.

Why this design fits: a 0.5B policy plus its reference copy fit easily on every GPU; with only 1–4 GPUs, reserving some for generation would starve training; and it is the simplest design that is clearly correct, which keeps the scaling study clean.

For the report, the measured phase times give upper bounds on what the other strategies could gain (future work, not to be built):

- **Asynchronous ceiling** = `t_step / max(t_rollout, t_step − t_rollout)`: the speedup if generation and training overlapped perfectly. Measured so far: 1 GPU, 11.6 s → ~6.4 s (≈1.8×); 2 GPUs, 6.8 s → ~5.4 s (≈1.26×). It shrinks as rollouts dominate, and async would also make rollouts come from slightly outdated weights, which changes the algorithm.
- **Disaggregated:** dedicated generation GPUs could run much larger decode batches (generation here is overhead-bound), at the cost of idle GPUs on one side while the other works.

---

## 2. Repository structure

```
grpo-ddp/
├── CLAUDE.md                     # rules for Claude Code (read every session)
├── README.md                     # how to set up, run, reproduce
├── requirements.txt              # pinned versions (pip freeze of the env)
├── configs/
│   ├── base.yaml                 # all defaults (matches the reference script)
│   ├── single_gpu.yaml           # 1 GPU baseline
│   ├── ddp_2gpu.yaml             # 2 GPUs
│   ├── ddp_4gpu.yaml             # 4 GPUs
│   └── experiments/              # one small override file per experiment
├── data/
│   ├── prepare.py                # CPU pipeline: dedupe + verify -> parquet
│   ├── dataset.py                # Dataset, prompt template, collate
│   ├── samplers.py               # DistributedSampler wrapper; length-aware sampler (stretch)
│   └── processed/                # parquet outputs (gitignored)
├── train/
│   ├── train.py                  # entry point: config -> setup -> loop -> summary
│   ├── step.py                   # one GRPO step, phase by phase
│   ├── rollout.py                # generation + EOS-aware masks + labels
│   ├── logprobs.py               # token logprobs: full and chunked
│   ├── rewards.py                # format + correctness rewards
│   ├── advantages.py             # group-relative advantages
│   ├── loss.py                   # PPO-clip + KL loss
│   ├── schedule.py               # LR schedule
│   ├── precision.py              # autocast factory, GradScaler, dtypes
│   └── distributed.py            # init/teardown, DDP wrap, comm hooks, metric reduction
├── eval/
│   ├── grader.py                 # math-verify grading + normalization
│   ├── evaluate.py               # GSM8K greedy evaluation of a checkpoint
│   └── check_accuracy.py         # grading-vs-difficulty diagnosis of a run
├── profiling/
│   ├── timers.py                 # CUDA-synced phase timers + per-phase peak memory
│   ├── resources.py              # CPU utilization and host memory sampling (psutil)
│   ├── profiler.py               # torch.profiler wrapper + NCCL time extraction
│   ├── memory.py                 # memory snapshot helpers
│   └── logger.py                 # metrics.jsonl, samples.jsonl, config.json, summary.json
├── bench/
│   ├── allreduce_bench.py        # NCCL all-reduce, 1 MB – 1 GB
│   └── two_gpu_check.py          # proves 2 GPUs allocated + NCCL works
├── analysis/
│   ├── compare_runs.py           # side-by-side summaries
│   └── plots.py                  # scaling, phase breakdown, memory, comm overhead
├── scripts/slurm/                # sbatch templates (see §9)
├── tests/                        # CPU-only unit tests (pytest)
└── reference/                    # the working single-file scripts (read-only)
```

**Module responsibilities in one line each:** `data/` produces and serves prompts; `train/` runs GRPO; `eval/` grades and evaluates; `profiling/` measures and logs; `bench/` isolates communication; `analysis/` turns logs into tables and plots; `configs/` holds every setting; `scripts/slurm/` launches jobs on Explorer.

---

## 3. Configuration

- One YAML file per configuration, loaded into nested dataclasses. `configs/base.yaml` holds every default; other files override only what they change.
- CLI: `--config configs/ddp_2gpu.yaml --set grpo.K=4 --set run.max_steps=30` (dot-path overrides).
- Every run writes the **fully resolved** config into `runs/<run_name>/config.json`, together with environment info: GPU name and memory, world size, hostname, Slurm job ID and partition, PyTorch/CUDA/NCCL/transformers versions, attention implementation, data source and problem count.

**Fields and defaults** (defaults match the reference script):

```yaml
model:
  name: Qwen/Qwen2.5-0.5B-Instruct
data:
  path: data/processed/omi2_gsm8k_level.parquet   # falls back to streaming if missing
  stream_fallback_n: 2000
  num_workers: 2         # DataLoader worker processes
  pin_memory: true       # pinned host memory for faster host-to-GPU copies
  max_problem_chars: 1500
grpo:
  batch_size: 1          # prompts per GPU per step
  K: 4                   # rollouts per prompt
  max_new_tokens: 256
  ppo_epochs: 4
  clip_range: 0.2
  kl_coef: 0.005
  temperature: 1.0
  top_p: 0.9
optim:
  lr: 1.0e-5
  min_lr: 1.0e-6
  warmup_frac: 0.1
  weight_decay: 0.1
  max_grad_norm: 0.1
precision:
  mode: fp16             # fp16 | fp32
  init_scale: 1024       # GradScaler start (reference used 65536; 1024 avoids early skips)
memory:
  chunked_logprobs: false
  chunk_tokens: 128      # sequence positions per chunk
parallel:
  force_ddp: false       # wrap in DDP even on 1 GPU (to measure DDP overhead)
  bucket_cap_mb: 25      # DDP default
  comm_hook: none        # none | fp16
  micro_batch_seqs: 0    # 0 = no micro-batching (stretch)
  length_aware: false    # stretch
  reuse_epoch0_logprobs: false   # optional quick win
run:
  max_steps: 30
  seed: 42
  out_dir: runs
  run_name: null         # auto: <precision>_<N>gpu_<timestamp>
  save_every: 0
  save_final: false
  summary_skip: 2        # warm-up steps excluded from averages
profiling:
  level: standard        # minimal | standard | full (see §7)
  wait: 2                # torch.profiler schedule, used at level full
  warmup: 1
  active: 2
  memory_snapshot: false
```

---

## 4. `data/`

**`prepare.py`** (CPU, runs on the `short` partition):

- Load `nvidia/OpenMathInstruct-2` split `train_5M`; keep `problem`, `expected_answer`, `problem_source`.
- Drop empty answers; deduplicate by exact `problem` text; drop problems over `max_problem_chars`.
- `--sources all|gsm8k_level` (`gsm8k_level` = `gsm8k` + `augmented_gsm8k`).
- Verify every answer with `eval.grader` (answer must parse and match itself), using a `multiprocessing.Pool` sized by `len(os.sched_getaffinity(0))`.
- Write `data/processed/<name>.parquet` and a stats JSON: rows in, rows out, per-source counts and verifiable rates, wall time.
- Measured on a 5,000-row sample: 100% of non-empty answers parse; source mix is 82% `augmented_math`, 15% `augmented_gsm8k`, 1.8% `math`, 1.4% `gsm8k`. MATH-level problems gave ~5% training accuracy, so the default pool is **GSM8K-level**.

**`dataset.py`:**

- `ProblemDataset(path)` reading the parquet; if the file is missing, stream the first `stream_fallback_n` unique problems from `train_1M`.
- `build_prompt(question)` returns the chat messages exactly as in the reference: system prompt (reasoning in `<reasoning>` tags, final answer in `<answer>` tags, as a number or simplified LaTeX, no units) + the "What is 2+2?" worked example + the question.
- `collate(batch)` applies the chat template with `tokenize=False, add_generation_prompt=True`; returns prompt strings and gold answers.

**`samplers.py`:** a thin wrapper around `DistributedSampler` (shuffle, `set_epoch`), plus `LengthAwareSampler` for the stretch goal in §8.

---

## 5. `train/`

**Step structure** (`step.py`), each phase wrapped in a phase timer and a `torch.profiler.record_function("grpo/<phase>")`:

1. **prep**: tokenize prompts, left padding, move to GPU.
2. **rollout**: `policy.generate`, K samples per prompt, under `no_grad` + fp16 autocast, eval mode.
3. **old_logprobs**: no-grad forward of the policy (skippable via `reuse_epoch0_logprobs`).
4. **ref_logprobs**: no-grad forward of the fp16 reference model.
5. **reward**: decode, score, group advantages (CPU).
6. **update**: `ppo_epochs` × (forward, loss, scaled backward, unscale, clip, scaler step, update, zero grad).

**Behaviors that must be preserved from the reference** (each has a unit test or the parity check):

- Precision: policy loaded `dtype=torch.float32`; reference loaded `float16` in fp16 mode (`float32` in fp32 mode); forward passes under `torch.autocast("cuda", dtype=torch.float16)`; logits cast to fp32 before log-softmax; `torch.amp.GradScaler("cuda", init_scale=cfg.precision.init_scale, enabled=fp16)`.
- Generation flags: `do_sample=True, temperature, top_p, top_k=0, repetition_penalty=1.0, eos_token_id=<list from generation_config ∪ tokenizer.eos_token_id>, pad_token_id=tokenizer.pad_token_id`. Qwen's generation_config otherwise silently adds top-k and a repetition penalty.
- Ordering: `generate(..., num_return_sequences=K)` returns rows grouped by prompt (rows `i*K … i*K+K-1`); prompt masks use `repeat_interleave(K, dim=0)`.
- Masks: the response mask keeps tokens up to **and including** the first EOS (any id in the EOS set) and zeros everything after. `attn_mask = cat(prompt_mask, resp_mask)`; `action_mask = cat(zeros, resp_mask)`; `labels = gens` with `-100` where `action_mask == 0`.
- Logprobs: shift by one (`logits[:, :-1]` predicts `labels[:, 1:]`); `-cross_entropy(..., reduction="none", ignore_index=-100)`; reshape to `B × K × (T-1)`.
- `valid_mask = action_mask[:, 1:]` (aligned with shifted labels); per-response token count clamped ≥ 1.
- Rewards: format = 1.0 if the text matches `^\s*<reasoning>.*?</reasoning>\s*<answer>.*?</answer>\s*$` with `re.DOTALL`; correctness = 2.0 if `eval.grader.is_correct(pred, gold)`; **no correctness credit if `<answer>` is missing**.
- Advantages: per group of K, `(r - mean) / std.clamp_min(1e-6)` (unbiased std); log the zero-advantage fraction (`std < 1e-6`).
- Loss per token: `min(ratio*A, clip(ratio, 1-ε, 1+ε)*A) - β*KL`, `KL = exp(lp_ref - lp_new) - (lp_ref - lp_new) - 1`, masked by `valid_mask`, averaged per response, then over responses; loss = negative.
- LR: linear warm-up over `max(1, int(warmup_frac*max_steps))` steps, cosine decay to `min_lr` by `max_steps`; set once per GRPO step. AdamW with weight decay on params with `dim >= 2` only.
- Non-finite gradient norm: in fp16 the scaler skips; in fp32 skip `optimizer.step()`; count skipped updates.
- Single GPU (no `RANK` env var): no process group, no DDP wrapper. Multi-GPU: `init_process_group("nccl")`, `DDP(policy, device_ids=[local_rank], bucket_cap_mb=cfg.parallel.bucket_cap_mb)`, generate through `policy.module`.
- Seeds: `seed + rank` for Python, torch and CUDA.

**`distributed.py`:** `setup()` / `teardown()`; `wrap_ddp(model, cfg)`; `register_comm_hook(ddp_model, cfg)` (`none` or `torch.distributed.algorithms.ddp_comm_hooks.default_hooks.fp16_compress_hook`); `reduce_metrics(dict)` with three rules — **sum** for token counts, **max** for times (`t_*`), memory (`mem_*`) and `*_max`, **mean** for everything else — plus `rollout_imbalance = max(t_rollout) / mean(t_rollout)`. Compute `t_other = t_step - sum(phases)` per rank *before* reduction. One reduction per step, outside timed regions.

**`logprobs.py`** — the key memory optimization:

- `token_logprobs_full(model, ids, attn, labels)`: as in the reference.
- `token_logprobs_chunked(model, ids, attn, labels, chunk_tokens)`: run the transformer body once to get hidden states, then apply `lm_head` + log-softmax + gather **one chunk of sequence positions at a time**, so the full `(B·K) × T × 152k` logits tensor never exists. For the no-grad passes this is enough. For the training pass, wrap each chunk's `lm_head → log_softmax → gather` in `torch.utils.checkpoint` (or a custom autograd function) so backward does not keep every chunk's logits alive.
- Must match the full version to within `1e-4` absolute in fp32 (unit test on random tensors), and its memory saving must be visible in `mem_update`.

---

## 6. `eval/`

- **`grader.py`**: `normalize(ans)` strips `\$`, `$`, commas in numbers, trailing units words and surrounding whitespace; `is_correct(pred, gold)` = math-verify `verify(parse(f"${gold}$"), parse(f"${pred}$"))` with exceptions → `False`. Include a `self_test()` with pairs that must pass: `("18","18")`, `("0.5","\\frac{1}{2}")`, `("\\frac{11}{3}","11/3")`, `("18","\\$18")`, `("18","18 dollars")`, `("[0,\\infty)","[0, \\infty)")`. Training rewards and evaluation must call the **same** function.
- **`evaluate.py`**: load a saved checkpoint directory (Hugging Face format), load GSM8K `main/test`, gold = text after `####`, build prompts with `data.dataset.build_prompt`, **greedy** decoding (`do_sample=False`), same `max_new_tokens`, batched generation, grade with `grader.is_correct`. Output `eval.json` (accuracy, n, settings) and `eval_items.jsonl`. Options: `--limit`, `--batch_size`. Optional: shard problems across GPUs with `torchrun` (simple data-parallel inference) and gather results.
- **`check_accuracy.py`**: port of `reference/check_accuracy.py` (grader self-test, gold-appears-but-graded-wrong flags, skipped-update timeline, two full wrong responses).

---

## 7. Profiling and metrics

**Profiling levels** (`profiling.level`):

| Level | What is tracked | Overhead | Use for |
|---|---|---|---|
| `minimal` | Total step time, data wait, quality metrics; no per-phase CUDA syncs | ~0 | The overhead check only |
| `standard` (default) | Everything below under "Always on" and "End-to-end coverage": phase timers with CUDA syncs, per-phase memory, `psutil` samples, logs | Expected well under 1% of a 7–12 s step | **All timing runs** |
| `full` | `standard` plus the torch profiler (and the memory snapshot if `memory_snapshot: true`) | Can be tens of percent; large trace files | Deep-dive runs only, never timing runs |

**Instrumentation overhead check** (once, early): run 30 steps at `minimal` and at `standard` with identical settings, on 1 GPU and on 2 GPUs, and report `overhead = (T_standard − T_minimal) / T_minimal`. This single number justifies using `standard` for every timing run.

**Always on at `standard`** (cheap): `profiling/timers.py` — a context manager per phase that calls `torch.cuda.synchronize()` before and after, accumulates seconds, resets peak memory at entry and records `max_memory_allocated()` at exit. Logged per step to `metrics.jsonl`:

- reward, format, correctness, zero-advantage fraction, loss, mean grad norm, skipped updates, loss scale, learning rate
- response length mean/max, truncated fraction (no EOS), padding efficiency (useful decode slots / all slots)
- rollout tokens, train tokens (attention-mask tokens × PPO epochs), rollout tok/s, train tok/s
- `t_data`, `t_step`, `t_<phase>`, `t_other`, `mem_<phase>`, `mem_peak`, `rollout_imbalance`

Plus `samples.jsonl` (one response per step with gold, prediction, format, correct) and `summary.json` at the end (averages excluding `summary_skip` warm-up steps, phase fractions, peak memory by phase, first-5 vs last-5 quality, and the PASS/CHECK smoke-test verdict from the reference). Print one compact line per step on rank 0.

**End-to-end coverage: every second of the run is accounted for.** The phase timers cover the GRPO step; these additions cover everything around it, including data loading:

| Stage | What to measure | How | Logged to |
|---|---|---|---|
| Offline data prep (CPU) | Wall time per stage (load, dedupe, verify, write), rows/s, worker count; optional sweep of `--workers` 1, 2, 4, 8, 16, 32 | Timestamps in `data/prepare.py` | `data/processed/<name>_stats.json` |
| Startup | Process-group init, tokenizer, policy load, reference load, optimizer, dataset; first-step warm-up reported separately | Timestamps on every rank | `startup.json` in the run directory |
| Data loading, per step | `t_data`: time the main process waits for the next batch (GPU starvation); `t_collate`: time spent in the worker's collate (chat template), measured inside the worker and returned with the batch | `perf_counter` in the loop and in `collate` | `metrics.jsonl` |
| Host to GPU | Split the prep phase into `t_tokenize` and `t_h2d` (copies use `pin_memory` + `non_blocking`) | Phase timers | `metrics.jsonl` |
| Reward on CPU | Split `t_reward` into `t_decode` (batch_decode) and `t_grade` (math-verify), plus advantages | Phase timers | `metrics.jsonl` |
| Bookkeeping | `t_log` (metric reduction + file writes) and `t_ckpt` (checkpoint saves), both outside the step | `perf_counter` | `metrics.jsonl` |
| Host resources | CPU utilization of the training process and its DataLoader workers; host memory (RSS) | `psutil`, sampled once per step on every rank | `metrics.jsonl` |
| GPU utilization | Utilization and memory every second | `nvidia-smi` log from the sbatch script | `gpu_util.csv` |
| Evaluation | Model load time, generation tokens/s, time per batch, total eval time, batch-size effect | Timers in `eval/evaluate.py` | `eval.json` |

Accounting rule: per iteration, `t_data + t_step + t_log + t_ckpt` must equal the measured wall time; `summary.json` reports each share and an **unaccounted residual**, which should stay under 2%. Expected result: data loading is negligible at a few prompts per GPU (text only), so the analysis can state with evidence that the GPUs are never data-starved; CPU utilization matters more, because generation is CPU-overhead-bound.

The torch profiler does not see DataLoader worker processes; their cost is covered by `t_collate` and `psutil`. For a Python-side view of where CPU time goes (Hugging Face `generate` bookkeeping, collate), an optional `py-spy record -o flame.svg --pid <rank0 pid> --duration 60` on a running job gives a flame graph.

**torch.profiler at level `full`** (`--set profiling.level=full`; never used for timing runs because of overhead):

```python
from torch.profiler import profile, schedule, ProfilerActivity, tensorboard_trace_handler
prof = profile(
    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
    schedule=schedule(wait=cfg.wait, warmup=cfg.warmup, active=cfg.active, repeat=1),
    on_trace_ready=tensorboard_trace_handler(f"{run_dir}/profiler/rank{rank}"),
    profile_memory=True, record_shapes=False, with_stack=False)
# prof.start() before the loop, prof.step() at the end of every GRPO step, prof.stop() after
```

- Label each phase with `record_function("grpo/<phase>")` so traces show the phase structure.
- After the run, write `profiler_summary_rank{r}.txt` from `key_averages()` sorted by `self_cuda_time_total` (top 30), and extract **communication time**: the sum of CUDA time for kernels whose name contains `nccl` (e.g. `ncclKernel_AllReduce...`) per profiled step.
- Profile every rank on multi-GPU runs: a long NCCL kernel on the faster rank is time spent waiting for the slower one (the straggler signature).

**Opt-in memory snapshot** (`--set profiling.memory_snapshot=true`): `torch.cuda.memory._record_memory_history(max_entries=100000)` for 3 steps, then `torch.cuda.memory._dump_snapshot(f"{run_dir}/mem_rank{rank}.pickle")` (view at pytorch.org/memory_viz).

**GPU utilization:** every sbatch script starts `nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 1 > $RUN_DIR/gpu_util.csv &` and stops it at the end. The cluster's `gpu-logs` tool is a second source.

**Derived metrics** (computed in `analysis/`): with `T_N` = mean step time on N GPUs (excluding warm-up) and `T_1` from the **best** single-GPU configuration, speedup `S_N = T_1 / T_N`, efficiency `E_N = S_N / N`; data-wait fraction = `t_data / (t_data + t_step)`; communication fraction = NCCL time / step time; straggler idle per rank = `max_rank(t_rollout) - t_rollout(rank)`; async ceiling = `t_step / max(t_rollout, t_step - t_rollout)` (see §1, System design), reported per configuration.

**Analysis tiers** (keeps the analysis manageable):

| Tier | Metrics | Where it comes from | Used for |
|---|---|---|---|
| 1. Headline, every run | Step time, tokens/s, speedup, efficiency, phase shares, peak memory | `summary.json`, `analysis/compare_runs.py` | The main results |
| 2. Explanations, when needed | Rollout imbalance, communication time and fraction, data-wait fraction, CPU utilization, async ceiling | `metrics.jsonl`, profiler NCCL summary | Explaining why a headline number looks the way it does |
| 3. Deep dives, 2–3 runs only | Profiler traces, memory snapshots, optional py-spy flame graph | `profiling.level=full` runs | One representative run each at 1, 2 and 4 GPUs (2 if `multigpu` is pending) |

Sanity-check metrics (`t_collate`, `t_h2d`, `t_log`, `t_ckpt`, host RSS) are confirmed negligible in one sentence each, not analyzed further unless they turn out large.

**Report figures, fixed in advance** (`analysis/plots.py` generates all of them from the run directories, with no manual log reading):

1. Speedup and parallel efficiency vs GPU count, strong and weak scaling, baseline and optimized.
2. End-to-end time per iteration by component (data wait, each step phase, bookkeeping) for each configuration, as stacked bars.
3. Peak GPU memory by phase, baseline vs chunked logprobs.
4. Communication fraction vs GPU count, with and without bucket-size tuning and fp16 gradient compression.
5. Rollout imbalance and per-GPU idle time vs GPU count (the straggler effect).
6. Batch-size sweep: rollout tokens/s, step time and peak memory vs prompts per GPU.
7. Reward and accuracy curves per step across GPU counts, plus held-out GSM8K accuracy.

Plus one summary table (one row per configuration: step time, tokens/s, speedup, efficiency, communication fraction, peak memory, async ceiling, GSM8K accuracy) and the instrumentation-overhead number. The NVLink vs PCIe comparison is added as an extra panel only if L1 runs.

---

## 8. Parallelism ideas

Implement in this order. Each item lists what to build, how to measure it, and what result to expect.

### Core (required)

| # | Idea | Build | Measure | Expect |
|---|---|---|---|---|
| P1 | Data-parallel GRPO with DDP | Prompts sharded by `DistributedSampler`; each rank runs the full step; K rollouts of a prompt stay on one rank so advantages need no communication; gradients all-reduced in buckets during backward (4 syncs per step, one per PPO epoch) | Step time, tok/s, speedup, efficiency at 1/2/3/4 GPUs; rollout imbalance | Update phase scales well; rollout stragglers limit efficiency |
| P2 | Per-GPU batch size | `grpo.batch_size` sweep (1, 2, 3, …) | Rollout tok/s vs batch; step time; memory | Decoding is overhead-bound (~25 ms/token step vs ~1–2 ms bandwidth floor), so larger batches give near-free rollout throughput |
| P3 | Chunked logprobs | §5 `token_logprobs_chunked` | `mem_update`, largest batch that fits, step time | Removes the logits memory wall (~1.75 GB per sequence today); enables P2 at larger batches |
| P4 | DDP bucket size | `parallel.bucket_cap_mb` ∈ {5, 25 (default), 100} | Profiler NCCL time, step time at 2 and 4 GPUs | Small effect on NVLink; larger on PCIe |
| P5 | fp16 gradient compression | `parallel.comm_hook: fp16` (PyTorch built-in `fp16_compress_hook`) | NCCL time, step time, loss parity | Halves all-reduce bytes (~2 GB fp32 grads → ~1 GB per sync) |

### Optional quick wins (if core is done early)

| # | Idea | Build | Measure |
|---|---|---|---|
| O1 | Reuse PPO epoch 0 as old logprobs | `parallel.reuse_epoch0_logprobs` — skip phase 3 and take `logprobs_old = logprobs_new.detach()` from epoch 0 (mathematically identical) | Step time saved (measured: 11.8 → 11.0 s, `o1_1gpu_t50`) |
| O8 | Overlap CPU reward with GPU work | Decode + grade in a small process pool started right after rollout, while phases 3–4 run on the GPU | `t_reward` hidden behind GPU work |
| O9 | DDP overhead on 1 GPU | `parallel.force_ddp=true` at N=1 | Cost of the DDP wrapper itself |

**Numbering (Nov 27).** O2–O7 are the optimizations found by the bottleneck study and are defined in `docs/BOTTLENECK_ANALYSIS.md` §6 (O2 fp16 KV cache, O3 generation attention backend, O4 `expandable_segments`, O5 static cache + CUDA graphs, O6 length-aware assignment, O7 communication knobs). The two older quick wins above were renumbered from O2/O3 to O8/O9 so every document uses one list.

### Stretch goals (only after everything above is measured)

| # | Idea | Build | Measure |
|---|---|---|---|
| S1 | Micro-batching with `no_sync` | Split each PPO epoch into micro-batches of `micro_batch_seqs` sequences; wrap all but the last backward in `ddp.no_sync()`; scale loss by micro-batch share | Memory, step time, syncs per step; also lets the 1-GPU strong-scaling baseline reach large global batches |
| S2 | Length-aware prompt assignment | `LengthAwareSampler`: bucket prompts by token length and deal them round-robin so ranks get similar expected rollout lengths | Rollout imbalance, NCCL wait time |

### Last preference (only if everything above is done)

| # | Idea | Build | Measure |
|---|---|---|---|
| L1 | Interconnect comparison: NVLink vs PCIe | Same 2-GPU config on `v100-sxm2` (NVLink) and `v100-pcie` nodes; no code changes | NCCL time from the profiler and `bench/allreduce_bench.py` bandwidth. Compare **communication time**, not just step time: the PCIe nodes may have different CPUs, and rollouts are CPU-overhead-sensitive. Either outcome is informative: little difference means communication is not the scaling limit; a clear gap gives P5 (fp16 compression) something measurable to recover |

### Out of scope

FSDP/ZeRO, multi-node, vLLM/SGLang, CUDA graphs or static KV caches, bf16, flash-attn, and algorithm changes (skipping zero-advantage groups, other loss changes). Mention these as future work in the report. One algorithm change was approved on November 19: the strong-scaling study drops the KL term (see the §10 revision note).

---

## 9. Experiments and run protocol

**Protocol.** Same model, data, seed and hyperparameters everywhere; only the setting under test changes. Timing runs: 30 steps, first 2 excluded. One configuration at a time on a node (no concurrent jobs on the GPUs being measured). All scaling runs, including the 1-GPU baseline, on the same GPU type (`v100-sxm2`). Profiler runs are separate from timing runs.

| Experiment | Configurations | Partition |
|---|---|---|
| Parity check | New repo vs `reference/` on 1 GPU, 5 steps, same seed | `gpu-short` |
| Instrumentation overhead | 30 steps at `minimal` vs `standard`, 1 and 2 GPUs | `gpu-short` |
| Prompt difficulty | GSM8K-level pool vs MATH-heavy pool, 20 steps | `gpu-short` |
| Batch-size sweep (P2) | 1 GPU, `batch_size` 1, 2, 3, … with and without P3 | `gpu-short` |
| Chunked logprobs (P3) | 1 GPU and 2 GPUs, on/off | `gpu-short` |
| Strong scaling (P1) | 1, 2, 3, 4 GPUs, fixed global prompts per step (8–16) | `gpu-short`, `multigpu` |
| Weak scaling (P1) | 1, 2, 3, 4 GPUs, fixed prompts per GPU | `gpu-short`, `multigpu` |
| Bucket size (P4), fp16 hook (P5) | 2 and 4 GPUs | `gpu-short`, `multigpu` |
| All-reduce microbenchmark | `bench/allreduce_bench.py`, 1 MB to 1 GB, 2 and 4 GPUs on NVLink | `gpu-short`, `multigpu` |
| Interconnect (L1, last preference) | 2 GPUs, NVLink vs PCIe | `gpu-short` |
| Profiler traces (tier 3) | One `full` run each at 1, 2 and 4 GPUs | `gpu-short`, `multigpu` |
| Quality | ~200 steps on 1 and 4 GPUs, + `eval/evaluate.py` on GSM8K test | `gpu`, `multigpu` |

**`scripts/slurm/`** (all `#SBATCH --ntasks=1`, torchrun spawns the workers; export `HF_HOME`, `TOKENIZERS_PARALLELISM=false`, `OMP_NUM_THREADS=$((SLURM_CPUS_PER_TASK / NPROC))`; log `nvidia-smi topo -m` and GPU utilization):

- `train_1gpu.sbatch`, `train_2gpu.sbatch` (default `v100-sxm2:2`; PCIe via `sbatch --gres=gpu:v100-pcie:2`), `train_4gpu.sbatch` (`multigpu`), `prep_cpu.sbatch`, `eval_1gpu.sbatch`, `parity.sbatch`, `overhead.sbatch`, `opt_variants.sbatch` (optimization timing runs + the all-reduce benchmark, which replaced the planned `bench_2gpu.sbatch`), `cpu_sweep.sbatch` (data-prep worker sweep).
- `run_matrix.sh` *(not written yet; only needed if `multigpu` is approved)*: inside one 4-GPU allocation, run a list of configs back to back with `CUDA_VISIBLE_DEVICES` subsets (`0`, `0,1`, `0,1,2`, `0,1,2,3`) and matching `--nproc_per_node`, one at a time. Keep each job ≤ 4 hours.

**If `multigpu` access is late:** finish the study at 1–2 GPUs on `gpu-short` (the course asks for 1–4 GPUs "when available") and add the 3–4 GPU runs once access arrives. All runs stay on Explorer V100-SXM2 nodes; any outside rental would be decided together with the professor.

---

## 10. Two-week timeline

> **Revision, November 19.** The study now runs in this order:
>
> 1. **Single-GPU baseline first.** Train end to end on one GPU (planned as one 8-h `gpu` job; it became a 300-step, ~1-h run, see below) with a global batch of **12 prompts × 4 rollouts** (raised from 8 on Nov 19 so that 1, 2, 3 and 4 GPUs all split it evenly), with held-out GSM8K accuracy measured during training, and analyze its bottlenecks.
> 2. **Then 2, 3 and 4 GPUs** as **strong scaling**: the same global batch, number of steps and LR schedule, with `grpo.global_batch_size: 12` (each GPU gets 12 / N prompts; the run stops if N does not divide 12).
>
> The goal is **time savings at the same accuracy**. A multi-GPU run must never report better accuracy; if it does, the setup is wrong (`analysis/curves.py` checks this against the 1-GPU 95% interval).
>
> Changes to the plan:
>
> - **S1 (micro-batching with `no_sync`) is now core.** One V100 cannot hold 48 sequences in a single pass.
> - **No KL penalty in the study (approved).** `baseline_g12.yaml` sets `kl_coef: 0`, so no reference model is loaded and the `ref_logprobs` phase disappears.
>   - Why: the unbounded k3 KL term caused the early loss blow-ups, and recent recipes (e.g. DAPO, Open-Reasoner-Zero) train without it.
>   - Scope: the same setting is used on every GPU count. `base.yaml` keeps `kl_coef: 0.005` for the reference parity check.
>   - Monitoring: drift is watched through the per-update KL to the rollout policy (`approx_kl_old`), entropy, clip fraction and held-out accuracy.
> - **Study settings fixed Nov 20 (approved), after the pilots** (`docs/TASKS.csv` B1.13, B1.16):
>   - `ppo_epochs: 1`, `format_reward: 0.25`, `lr: 2e-6` (`min_lr: 2e-7`), `max_steps: 300`, eval every 25 steps.
>   - Why: at the reference lr (1e-5) and at 3e-6, with 4 epochs, entropy blew up once the lr passed about 2–2.5e-6, then the policy collapsed to short, wrong answers (held-out accuracy 1–5%). With one update per batch at 2e-6, accuracy rose from 14.5% to 48–50% on the full test set. Format weight 0 reached the same accuracy, but its entropy rose late in the run; 0.25 stayed stable.
>   - The 1-GPU baseline is `runs/fmt0.25_ep1`: 48.4% [45.8–51.1] on all 1,319 test problems, 57.8 min of training. The planned 8-h baseline is no longer needed; every GPU count fits `gpu-short`, so checkpoint resume is dropped.
> - **P2 and P3 become follow-ups.**
> - **Config and progress:** `configs/experiments/baseline_g12.yaml` holds the baseline settings, and the progress rows live in `docs/TASKS.csv` (block B1).

> **Revision, November 23.** Two more weeks before the presentations, used for an observe → optimize study (block B2 in `docs/TASKS.csv`):
>
> 1. **Nov 23–25, observe (1 GPU):** profiler traces read with `analysis/profile_report.py` (GPU busy share, kernels, launches and syncs per phase), plus the new generation metrics `decode_steps_max`, `ms_per_decode_step` and `pad_efficiency`.
> 2. **Nov 26–29, optimize (1 GPU):** 3–4 time-boxed attempts, each with a CPU equivalence test and a 50-step timing run against the baseline's steps 3–50. Failed attempts are reported too.
> 3. **Nov 30 – Dec 1, final runs** with the kept optimizations: 1 GPU, 2 GPUs strong and weak, and 3–4 GPUs if `multigpu` is approved.
> 4. **Code freeze moves from Nov 24 to Dec 1.** Then plots and report (Dec 2–4), slides (Dec 5–7).
>
> The "before" results are final and are not re-collected: `fmt0.25_ep1`, `base_1gpu_s43`, `base_2gpu`, `weak_2gpu`, `prof_1gpu`, `prof_2gpu`.
>
> **What the project showcases:** (1) the unoptimized pipeline on 1 GPU and its measured bottlenecks; (2) the optimized pipeline on 1 GPU, before vs after per optimization; (3) the impact on 2–4 GPUs: speedup and efficiency curves for both pipelines.
>
> Two rules keep the comparison clean:
> - **Optimizations are config flags that default to off,** so one code version runs both pipelines. `configs/experiments/baseline_g12.yaml` is the unoptimized pipeline. `configs/experiments/optimized_g12.yaml` (added with the first kept optimization) is the baseline plus the flags.
> - **Optimizations change how the step runs, never what it computes.** Each one comes with a CPU equivalence test, and both pipelines must land inside the same accuracy band.

| Date | Milestone | Done when |
|---|---|---|
| Wed Nov 11 | Repo scaffold, `configs/`, `data/` modules, pure functions (`rewards`, `advantages`, `loss`, `schedule`, masks) | `pytest tests -q` passes on the login node |
| Thu Nov 12 | `train/` step loop, `profiling/timers.py` + `resources.py` + `logger.py` with end-to-end time accounting (data loading included) and the three profiling levels, Slurm templates | 1-GPU 5-step run matches the reference (parity check) |
| Fri Nov 13 | `eval/` (grader, evaluate, check_accuracy); full `data/prepare.py` run on CPU | GSM8K-level parquet exists; grader self-test passes |
| Sat Nov 14 | Prompt-difficulty runs; 1-GPU control for the 2-GPU format collapse; `profiling/profiler.py`; instrumentation-overhead check | Accuracy on GSM8K-level pool clearly above 5%; first 1-GPU trace; overhead number recorded |
| Sun Nov 15 | Chunked logprobs (P3) + equivalence test | Chunked == full within 1e-4; `mem_update` drops |
| Mon Nov 16 | Batch-size sweep (P2) on 1 GPU | Table of tok/s and memory vs batch; per-GPU batch chosen |
| Tue Nov 17 | 2-GPU DDP on NVLink: strong/weak at N=2, all-reduce bench, bucket size (P4), fp16 hook (P5). **Access check:** if `multigpu` is not approved yet, plan the analysis at 1–2 GPUs and add 3–4 GPUs when access arrives | 2-GPU results logged |
| Wed–Fri Nov 18–20 | 3–4 GPU scaling matrix (P1), ablations at 4 GPUs, profiler traces at 2 and 4 GPUs on `multigpu` V100s; if access is still pending, deepen the 1–2 GPU analysis instead | 1–4 GPU matrix complete (1–2 GPUs if `multigpu` is pending) |
| Sat Nov 21 | Quality runs (~200 steps, 1 and 4 GPUs) + GSM8K eval | Accuracy comparable across GPU counts |
| Sun Nov 22 | Optional/stretch items (O1, O8, S1, S2) if time, then L1 (NVLink vs PCIe) last; reruns of failed configs | — |
| Mon Nov 23 | `analysis/plots.py`: the seven fixed figures and the summary table (§7) | All report figures generated from logs |
| Tue Nov 24 | Code freeze, tag `v1.0`, copy `runs/` off `/courses` storage | Results archived; GPU work finished |
| Nov 25 – Dec 1 | Code review, cleanup, README, report draft | — |
| Dec 2 – Dec 7 | Slides, rehearsal, buffer | — |

---

## 11. Definition of done and tests

**CPU unit tests** (`tests/`, run with `python -m pytest tests -q` on the login node, no GPU):

- `test_masks.py`: EOS inside, at the end, and missing; pads after EOS are masked; the EOS token itself is kept.
- `test_advantages.py`: hand-computed groups, including an all-equal group → zero advantages and zero-advantage fraction 1.0.
- `test_loss.py`: ratio = 1 and KL = 0 when new = old = ref; clipping engages beyond 1 ± ε; masked tokens do not change the loss.
- `test_rewards.py`: multi-line reasoning passes the format regex; missing `<answer>` gets no correctness credit.
- `test_grader.py`: `self_test()` pairs.
- `test_schedule.py`: warm-up, peak, monotone decay, ends near `min_lr`.
- `test_logprobs.py`: chunked == full on random logits/hidden states (CPU, small vocab).
- `test_metrics.py`: `reduce_metrics` rules on fake per-rank dicts (single-process path).
- `test_config.py`: YAML load, dot-path overrides, resolved-config round trip.

**GPU checks** (Slurm):

- Parity: the new code and `reference/grpo_train_v100.py` give matching per-step rewards and losses on 1 GPU for 5 steps with the same seed and data (generation sampling may diverge slightly; losses must agree in sign and magnitude, phase times within ~10%).
- DDP smoke: 10 steps on 2 GPUs, no NaN, skipped updates only in the first steps, peak memory < 90% of 32 GB.
- Every experiment in §9 produces `config.json`, `metrics.jsonl`, `samples.jsonl` and `summary.json`.

---

## 12. Known facts and pitfalls from setup

- **Measured 1-GPU fp16 baseline** (20 steps, 1 prompt × 4 rollouts): 11.6 s/step; rollout 55%, update 36%, old+ref logprobs 5%; rollout 326 tok/s, train 5,982 tok/s; peak 16.0 GB. fp32: 17.9 s/step. fp16 sped up the update ~2.5× but not rollouts.
- **Measured 2-GPU DDP smoke test** (10 steps, 1 prompt × 4 rollouts per GPU, d1002, NVLink): 6.8 s/step; rollout 79%, update 25%; rollout 243 tok/s, train 8,845 tok/s; peak 18.0 GB per GPU. Per-phase peak memory: 8.9 GB before work (fp32 weights ~2 + Adam ~4 + fp16 ref ~1 + DDP buckets ~2), 10.1 rollout, 12.4 logprobs, 18.0 update. Phase shares can sum past 100% because each phase reports its slowest rank.
- **Open issue:** in that 2-GPU run, format reward fell 0.55 → 0.05 as truncation rose to 0.75 — investigate with a matched 1-GPU control before trusting scaling numbers.
- **Script versions:** the copy that ran the 2-GPU test printed `micro-batch 4 sequences`, a line the reference does not print. Reconcile before porting; the reference in `reference/` is the intended behavior.
- **4 prompts × 4 rollouts failed at step 1** on one GPU, likely out of memory: fixed ~9 GB + ~1.75 GB per sequence.
- **GradScaler:** default `init_scale=65536` caused 6 skips in the first 2 steps; start at 1024.
- **transformers:** use `dtype=` (not `torch_dtype=`); `apply_chat_template(..., return_tensors="pt")` returns a dict in current versions — pass `return_dict=True` and take `input_ids`.
- **Slurm:** `sbatch --test-only` does not prove a job will run; use real jobs. With `torchrun`, request `--ntasks=1`. Submit from the directory that contains the scripts (a missing `allreduce_bench.py` broke one run). `courses-gpu` allows only 1 GPU per job; skip P100 nodes; don't mix H200/A100 results with V100 results.
- **Storage:** `/courses` is tied to the term — push code to GitHub and copy `runs/` to `/projects` or home.
- **KV cache** is small for this model (~12 KB/token); the logits over ~152k vocab dominate memory.

---

## 13. How Claude Code should work on this repo

1. Read `CLAUDE.md` and this plan first. Follow the milestone order in §10; finish and test one milestone before starting the next.
2. Port behavior from `reference/grpo_train_v100.py`; do not invent algorithm changes. When the reference and this plan disagree, this plan wins only where it says so explicitly (`init_scale`, defaults in §3, module split).
3. Keep pure logic (masks, rewards, advantages, loss, schedule, metric reduction, chunked logprobs) in small functions that are testable on CPU.
4. No new dependencies beyond §1 without asking. No hardcoded paths outside `configs/` and `scripts/slurm/`.
5. Measurement discipline: synchronize around timers, keep `.item()` and logging out of timed regions (as in the reference), one metric reduction per step, profiler off for timing runs.
6. After each milestone, summarize what changed, how it was tested, and the exact command to run it on Explorer.
