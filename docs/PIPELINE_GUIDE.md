# Pipeline guide: GRPO post-training on 1 to 4 V100s

A teaching walkthrough for the course staff and for code reviewers. It explains what the code does, why, and where to look, using measured numbers from the 1-GPU baseline. For deeper detail it links to:

- `docs/ARCHITECTURE.md`: design, launch modes, masks, outputs, code map;
- `docs/BOTTLENECK_ANALYSIS.md`: every measured bottleneck, the profiler figures and the optimization results;
- `docs/PROJECT_PLAN.md`: module specs, parallelism ideas, timeline;
- `docs/TASKS.csv`: progress and evidence for every task (row IDs such as B1.16 are cited below).

**About the numbers.** Every number below names the run directory it comes from (`runs/<name>`). `runs/` lives on the Explorer cluster only, not in the repository; the same numbers are written up in `docs/BOTTLENECK_ANALYSIS.md` and `docs/TASKS.csv`. Results that do not exist yet are marked *pending* with their tracker row.

Contents:
1. Pipeline overview
2. One training step, traced with real numbers
3. Components
4. How GRPO post-training works here
5. Deviations from the reference script, and the evidence
6. Parallelism
7. Measurement method
8. Optimizations as config flags
9. How to run
10. Reviewer Q&A

---

## 1. Pipeline overview

The project post-trains Qwen2.5-0.5B-Instruct (494M parameters, 24 layers, ~152k-token vocabulary) on grade-school math with GRPO, a reinforcement-learning method. Each step, the model writes 4 answers to each of 12 problems. A rule-based grader scores them, and the model is pushed towards the answers that scored above their group's average. The design is **collocated, synchronous and on-policy**: each GPU runs one process that holds the full model, generates with it, scores, and then trains the same model instance. Scaling to N GPUs is plain data parallelism with DDP: the 12 prompts of a step are split over the GPUs, and the only per-step traffic between GPUs is one gradient all-reduce plus one small metric reduction.

```mermaid
flowchart TB
    subgraph CPU_prep["Offline, CPU (short partition)"]
        A["nvidia/OpenMathInstruct-2"] -->|"data.prepare: dedupe, filter, verify answers"| B[("data/processed/omi2_gsm8k_level.parquet")]
    end
    B -->|"ProblemDataset + DistributedSampler shard (12 / N prompts per rank)"| C
    subgraph Rank["Each GPU = one process (rank r of N); same code on every rank"]
        direction TB
        C["DataLoader worker: chat template (make_collate)"] --> P1["prep: tokenize (left pad), copy to GPU"]
        P1 --> P2["rollout: policy.generate, K = 4 samples per prompt"]
        P2 --> P3["old_logprobs: no-grad forward (skipped by O1)"]
        P3 --> P5["reward (CPU): decode, grade, group-relative advantages"]
        P5 --> P6["update: forward + backward per micro-batch, AdamW step"]
    end
    P6 <-->|"DDP gradient all-reduce, NCCL, 1x per step (~1.98 GB fp32)"| O["other ranks"]
    P6 -->|"reduce_metrics: 1x per step, outside the step timer"| L["rank 0: async writer to runs/&lt;run&gt;/"]
    L --> E["eval: held-out GSM8K every 25 steps (eval/periodic.py), final checkpoint (eval.evaluate)"]
    L --> AN["analysis/: compare_runs, curves, memory_report, profile_report, profile_plots"]
```

The `ref_logprobs` phase (a frozen reference model for a KL penalty) exists in the code and in `configs/base.yaml`, but the study config turns it off (`grpo.kl_coef: 0`, section 5), so it is not drawn.

---

## 2. One training step, traced with real numbers

Configuration: `configs/experiments/baseline_g12.yaml` on 1 GPU (V100-SXM2-32GB, fp16 autocast). Timing source: **`runs/unopt_1gpu_t50`**, steps 3–50, no profiler (`docs/BOTTLENECK_ANALYSIS.md` §3). The 300-step baselines `runs/fmt0.25_ep1` and `runs/base_1gpu_s43` give 11.5–12.0 s per step, so the 50-step reference is representative.

Notation: B = prompts on this GPU (12), K = rollouts per prompt (4), P = padded prompt length, R = generated width (≤ `grpo.max_new_tokens` = 256), T = P + R, V = vocabulary size (~152k).

### 2.1 The step on a timeline

```
t = 0                                                                                11.8 s
|p|==================== rollout 8.27 s (70%) ====================|old 0.94|r|=== update 2.48 s (21%) ===|
   prefill + 253 token steps x 32.7 ms, all 48 sequences together  8%       1%  12 micro-batches of 4
```

| Phase | Time | Share | What happens | Source |
|---|---|---|---|---|
| data wait | ~0 | 0.00% | A DataLoader worker applies the chat template ahead of time | `runs/unopt_1gpu_t50` |
| prep | ~0 | – | Tokenize 12 prompts with left padding, pinned copy to the GPU | `runs/unopt_1gpu_t50` |
| rollout | 8.27 s | 70% | 253 token steps × 32.7 ms; 782 rollout tok/s | `runs/unopt_1gpu_t50` |
| old_logprobs | 0.94 s | 8% | No-grad forward over 48 × ~537 positions | `runs/unopt_1gpu_t50` |
| ref_logprobs | – | – | Skipped: `kl_coef: 0`, no reference model loaded | config |
| reward | ~0.1 s | 1% | Decode 48 responses, grade on CPU, compute advantages | `runs/unopt_1gpu_t50` |
| update | 2.48 s | 21% | 12 micro-batches of 4: forward, backward, one AdamW step; 7,196 train tok/s | `runs/unopt_1gpu_t50` |
| **step** | **11.8 s** | | Log 0.0%, residual (unaccounted) 0.1% of the iteration | `runs/unopt_1gpu_t50` |

### 2.2 Phase by phase, with tensor shapes

**1. Data (outside the step timer).** `data/dataset.py::make_collate` runs in a DataLoader worker. For each of the 12 problems it builds the chat messages (`build_prompt`: system prompt with the `<reasoning>`/`<answer>` format, one worked "What is 2+2?" example, then the question) and applies the tokenizer's chat template. Output: 12 prompt strings and 12 gold answers.

**2. prep.** `ctx.tokenizer(prompts, padding=True)` with `padding_side = "left"` (set in `train/train.py::load_tokenizer`). Left padding puts every prompt's last token in the same column, which `generate()` needs for batched decoding.
- `input_ids [12, P]`, `prompt_mask [12, P]`. P ≈ 284 here (the mean of `seq_len_max`, ~537, minus the 253 generated columns).

**3. rollout.** `train/rollout.py::generate` calls `policy_core.generate(do_sample=True, num_return_sequences=4, top_p=0.9, temperature=1.0, top_k=0, repetition_penalty=1.0)` under `torch.no_grad()` and fp16 autocast. `top_k=0` and `repetition_penalty=1.0` override Qwen's generation config so the samples come from the policy being trained.
- Output `gens [48, T]` with T ≈ 537. Rows `4i … 4i+3` belong to prompt i.
- One prefill forward over the prompts, then one forward per new token for **all 48 rows** until the longest response ends: 253 token steps (`decode_steps_max`, `runs/unopt_1gpu_t50`) even though the mean response is 135 tokens. Only 53% of the decode slots do useful work (`pad_efficiency`).
- Each token step takes 32.7 ms (`ms_per_decode_step`). The profile (`runs/prof_1gpu`) shows ~30 ms of GPU kernel time per token step spread over ~1,470 kernels averaging 20 µs. The work per token is the problem, not idle time: see `docs/BOTTLENECK_ANALYSIS.md` G1 and H1.
- KV cache: ~0.32 GB for 48 sequences (`runs/unopt_1gpu_t50/memory_report.json`).
- `build_masks` then derives, all `[48, T]`: `attn_mask` (prompt mask + response tokens up to and including the first EOS), `action_mask` (response tokens only) and `labels` (`gens` with −100 outside `action_mask`). See `docs/ARCHITECTURE.md` §2.1 for the picture.

**4. old_logprobs.** The log-probability of each sampled token under the weights that generated it. The 48 rows are processed in 12 micro-batches of 4 (`train/step.py::micro_slices`, `parallel.micro_batch_seqs: 4`):
- `logits [4, T, V]` in fp16 per micro-batch (~1.27 GB of short-lived logits memory, `memory_report` estimate);
- `train/logprobs.py::token_logprobs_and_entropy` → log-probs and entropy `[4, T−1]`, one log-softmax per 128-position chunk;
- concatenated to `logprobs_old [12, 4, T−1]`.
- 0.94 s at 95% GPU busy (`runs/prof_1gpu`). With one update per batch this pass is redundant (O1, section 8).

**5. reward (CPU).** `train/rewards.py::score_texts` and `combine_rewards`, then `train/advantages.py::group_advantages`:
- 48 decoded responses → `rewards [12, 4]` → `adv [12, 4]`, flattened to one advantage per sequence `[48]`;
- `valid_mask [12, 4, T−1]` = `action_mask[:, 1:]`, aligned with the shifted labels.
- ~0.1 s (`runs/unopt_1gpu_t50`).

**6. update.** For each of the 12 micro-batches: forward with gradients (`logits [4, T, V]`), `token_logprobs` → `logprobs_new [4, T−1]`, `train/loss.py::grpo_per_response` → `[4]`, micro-batch loss `−sum / 48`, `scaler.scale(loss).backward()`. Gradients accumulate over the 12 micro-batches. Then once: `scaler.unscale_`, `clip_grad_norm_(max_norm=0.1)`, `scaler.step(optimizer)`, `scaler.update()`, `zero_grad`.
- 2.48 s at 94% GPU busy (`runs/prof_1gpu`). Peak memory of the whole step is reached here.

**7. After the step (outside the step timer).** `train/distributed.py::reduce_metrics` (identity on 1 GPU), `train/loss.py::finalize_stats`, then rank 0 hands the metrics line to the background writer. Every 25 steps, `eval/periodic.py::PeriodicEval` measures held-out accuracy on 200 GSM8K test problems; its time is accounted separately as `t_eval`.

### 2.3 Memory for this step

Source: `python -m analysis.memory_report runs/unopt_1gpu_t50` (`docs/BOTTLENECK_ANALYSIS.md` §4).

| Item | Size | Lifetime |
|---|---|---|
| Policy weights, fp32 master copy | 1.98 GB | whole run |
| AdamW state (exp_avg + exp_avg_sq) | 3.95 GB | whole run |
| Gradients, fp32 | 1.98 GB | update |
| Autocast's fp16 weight copy | 0.99 GB | each forward |
| KV cache (48 sequences) | 0.32 GB | rollout |
| Logits, one micro-batch, update (fp16 + fp32 + log-softmax for backward) | 3.26 GB | update |
| Saved activations for backward | ~5.5 GB | update |
| **Peak allocated** | **17.72 GB** of 34.1 GB (the "32 GB" V100 = 32 GiB) | update |
| Allocator reserved at peak | 33.12 GB | update (fragmentation, B3) |

Memory is not the limiting resource: 52% of the GPU is in use at the peak. The allocator holding 97% is a fragmentation problem (B3 in the bottleneck doc).

---

## 3. Components

Detail lives in `docs/ARCHITECTURE.md` (§2 for the step, §8 for the code map). This table is the reviewer's index.

### 3.1 Training path

| Component | File | What it does | Key config keys | Main tensors / outputs |
|---|---|---|---|---|
| Config | `train/config.py` | YAML → nested dataclasses. `configs/base.yaml` is always loaded first, then each `--config` file in order, then `--set section.key=value` overrides. `per_gpu_batch` derives prompts per GPU from the global batch. | all; `grpo.global_batch_size` | `Config` dataclass; resolved copy in `runs/<run>/config.json` |
| Entry point | `train/train.py` | Setup → seed → tokenizer → policy → (reference) → DDP wrap → optimizer → data → loop → summary. Time accounting per iteration. | `run.max_steps`, `run.stop_after`, `run.seed`, `run.save_final` | — |
| Data | `data/dataset.py`, `data/samplers.py` | `ProblemDataset` (parquet, or streamed fallback), `build_prompt`, `make_collate`; `make_sampler` (a `DistributedSampler` under torchrun, `None` on 1 GPU), `infinite_batches` | `data.path`, `data.num_workers`, `data.pin_memory`, `data.max_problem_chars`, `data.stream_fallback_n` | 12/N prompt strings + gold answers per rank |
| Data preparation | `data/prepare.py` | CPU pipeline: dedupe, keep GSM8K-level sources, keep answers the grader can parse | CLI: `--split`, `--sources`, `--workers` | `data/processed/omi2_gsm8k_level.parquet` |
| Step | `train/step.py::grpo_step` | The six phases, each in a synchronized timer and a `grpo/<phase>` profiler label; micro-batching; DDP `no_sync` | `parallel.micro_batch_seqs`, `parallel.reuse_epoch0_logprobs` | returns per-rank metrics + one sample |
| Optimizer | `train/step.py::build_optimizer` | AdamW; weight decay only on parameters with dim ≥ 2 | `optim.lr`, `optim.weight_decay` | — |
| Rollout | `train/rollout.py` | `generate`, `build_eos_ids`, `build_masks`, `valid_mask_from`; O2/O3 options (`GenOptions`, `make_half_kv_cache`) | `grpo.K`, `grpo.max_new_tokens`, `grpo.temperature`, `grpo.top_p`, `parallel.fp16_kv_cache`, `parallel.generate_sdpa` | `gens [B·K, T]`; masks `[B·K, T]`; `valid_mask [B, K, T−1]` |
| Log-probs | `train/logprobs.py` | `token_logprobs` (fp32 cross-entropy on shifted logits), `token_logprobs_and_entropy` (one log-softmax per chunk) | `memory.chunked_logprobs` (P3, not implemented: raises at startup) | `logits [m, T, V]` → `[m, T−1]` |
| Rewards | `train/rewards.py` | `score_texts`: format regex, `<answer>` extraction, correctness via the shared grader; `combine_rewards` | `grpo.format_reward` | `rewards [B, K]` |
| Grader | `eval/grader.py::is_correct` | Normalize (`$`, thousands commas, unit words), then math-verify. Shared by rewards and evaluation | — | bool |
| Advantages | `train/advantages.py::group_advantages` | `(r − mean) / std.clamp_min(1e-6)` per group of K | `grpo.K` | `adv [B, K]`, `zero_adv_frac` |
| Loss | `train/loss.py` | `grpo_per_response` (PPO clip, optional k3 KL), `grpo_loss_stats` (sums, no `.item()`), `stats_to_local`, `finalize_stats` | `grpo.clip_range`, `grpo.kl_coef`, `grpo.ppo_epochs` | per-response objective `[m]` |
| Precision | `train/precision.py` | `autocast_ctx` (fp16 autocast or no-op), `make_scaler`, `policy_dtype` (fp32), `ref_dtype`; rejects anything but fp16/fp32 | `precision.mode`, `precision.init_scale` | — |
| LR schedule | `train/schedule.py::get_lr` | Linear warm-up for `max(1, int(warmup_frac · max_steps))` steps, cosine to `min_lr`; set once per step | `optim.lr`, `optim.min_lr`, `optim.warmup_frac`, `run.max_steps` | lr (float) |
| Distributed | `train/distributed.py` | `setup` (detects `RANK`/`WORLD_SIZE`), `wrap_ddp`, `register_comm_hook`, `seed_everything`, `broadcast_object`, `reduce_metrics`, `teardown` | `parallel.force_ddp`, `parallel.bucket_cap_mb`, `parallel.comm_hook` | `DistState` |

### 3.2 Measurement, evaluation and analysis

| Component | File | What it does | Key config keys |
|---|---|---|---|
| Phase timers | `profiling/timers.py` | `PhaseTimer`, `StepTimer`: `torch.cuda.synchronize()` on entry and exit, `time.perf_counter()`, per-phase peak / base / reserved memory | `profiling.level` |
| Logger | `profiling/logger.py` | `RunLogger`, `collect_env`, `summarize` (warm-up excluded), `time_accounting`, `async_ceiling`, `ESSENTIAL_KEYS` | `run.log`, `run.tensorboard`, `run.samples_every`, `run.summary_skip` |
| Background writer | `profiling/async_writer.py` | `AsyncWriter`: one thread owns all log files, kept open, flushed every 10 s | — |
| TensorBoard writer | `profiling/tb_writer.py` | `ScalarEventWriter`: one open file, one record per step | `run.tensorboard` |
| Host resources | `profiling/resources.py` | `ResourceSampler`: CPU % of the main process and DataLoader workers, host RSS | — |
| Torch profiler | `profiling/profiler.py` | `make_profiler`, `write_profiler_outputs` (trace, top-30 kernels, NCCL time); level `full` only | `profiling.level`, `profiling.wait`, `profiling.warmup`, `profiling.active` |
| Memory | `profiling/memory.py` | `MemorySnapshot`, `model_memory_gb` (exact persistent state), `transient_estimates_gb` | `profiling.memory_snapshot` |
| Held-out eval | `eval/periodic.py::PeriodicEval` | Greedy GSM8K subset every N steps, sharded over ranks, one count all-reduce, Wilson 95% interval | `eval.every`, `eval.n_problems`, `eval.batch_size`, `eval.at_start`, `eval.final_full` |
| Checkpoint eval | `eval/evaluate.py` | Greedy GSM8K on a checkpoint or the base model | CLI: `--checkpoint`, `--limit`, `--out_dir` |
| Analysis | `analysis/compare_runs.py`, `analysis/curves.py`, `analysis/plots.py` (report figures + summary table, being added for M11.1), `analysis/memory_report.py`, `analysis/profile_report.py`, `analysis/profile_plots.py`, `analysis/overhead.py`, `analysis/parity.py` | Speedup/efficiency tables, accuracy curves and the parity rule, memory breakdown, per-phase GPU busy and NCCL time from traces, figures, instrumentation overhead, reference parity | — |
| All-reduce benchmark | `bench/allreduce_bench.py` | Pure NCCL all-reduce time and bandwidth at 25 MB (one bucket) and ~1.98 GB (all gradients) | CLI: `--sizes-mb`, `--dtypes`, `--out` |
| Slurm | `scripts/slurm/*.sbatch`, `scripts/slurm/common.sh` | Environment, `nvidia-smi topo -m`, 1-s GPU utilization log, `launch` (python on 1 GPU, torchrun otherwise) | — |

---

## 4. How GRPO post-training works here

### 4.1 The idea in one paragraph

GRPO (Group Relative Policy Optimization) is policy-gradient RL for language models without a learned value function. For each prompt, sample a **group** of K answers, score each one with a rule-based reward, and use the reward relative to the group's average as the advantage. Answers better than their siblings get their tokens' probabilities raised, worse ones lowered. The group mean replaces the critic network PPO would need, so there is no second model to train and no value head.

### 4.2 Rewards

`train/rewards.py`:
- **Format:** 1 if the whole response matches `^\s*<reasoning>.*?</reasoning>\s*<answer>.*?</answer>\s*$` (DOTALL), else 0. It is multiplied by `grpo.format_reward` (0.25 in the study; 1.0 in the reference).
- **Correctness:** 2.0 if `eval.grader.is_correct(pred, gold)`, where `pred` is the text inside the last `<answer>…</answer>`. No `<answer>` tag means no correctness credit, so a model cannot be rewarded for a bare number.
- **Reward per response** = `format_reward × [format ok] + correctness`. In the study a response gets 0, 0.25, 2.0 or 2.25.

### 4.3 Group-relative advantages (no critic)

`train/advantages.py::group_advantages`, per group of K = 4: `A = (r − mean) / std.clamp_min(1e-6)` with the unbiased standard deviation. Example (illustrative, not from a run):

| | answer 1 | answer 2 | answer 3 | answer 4 |
|---|---|---|---|---|
| reward | 2.25 (right, formatted) | 0.25 (wrong, formatted) | 0.25 | 0 (wrong, unformatted) |
| advantage | +1.49 | −0.42 | −0.42 | −0.66 |

Two properties matter later:
- **Each group's advantages sum to 0** (the mean is subtracted).
- **If all K rewards are equal, every advantage is 0.** The group then contributes no gradient. The share of such groups is logged as `zero_adv_frac`.

The K answers of a prompt always stay on the same GPU, so advantages never need communication.

### 4.4 The PPO-style clipped objective

`train/loss.py::grpo_per_response`, per token t of response i, with `ratio = exp(logprob_new − logprob_old)` and ε = `grpo.clip_range` = 0.2:

```
obj_t   = min(ratio_t · A_i,  clip(ratio_t, 1 − ε, 1 + ε) · A_i)
J_i     = sum_t(obj_t · valid_t) / max(1, sum_t valid_t)            (token mean within the response)
loss    = − mean_i J_i                                              (over all 48 responses of the step)
```

With several PPO epochs over the same rollouts (the reference does 4), the ratio drifts from 1 and the clip limits how far one batch can move the policy. With `kl_coef > 0` a k3 KL penalty to a frozen reference model is subtracted (`docs/ARCHITECTURE.md` §2.4).

### 4.5 Why the printed loss is 0 with `ppo_epochs: 1`, while the gradient is not

With one update per batch, the update runs right after the rollout with the same weights, so `logprob_new = logprob_old` and `ratio = 1` on every token (bit-exact with O1, where the old log-probs are this very forward; equal up to floating-point rounding with the separate `old_logprobs` pass). The clip is then inactive (1 lies inside [0.8, 1.2]) and:

- **Value.** `J_i = A_i` (the token mean of a constant), so `loss = −mean_i A_i`. Every group's advantages sum to 0, so the loss is 0. The logged `loss` and `pg_loss` stay at ~0 for the whole run **by construction**; they carry no information about learning.
- **Gradient.** `∇ ratio_t = ratio_t · ∇ log π(token_t) = ∇ log π(token_t)`, so
  `∇ loss = −(1/48) Σ_i A_i · (1/|o_i|) Σ_t ∇ log π(token_{i,t})`.
  Each response pushes on its **own** tokens with its own sign, and these terms do not cancel. This is the REINFORCE gradient with the group mean as baseline.
- **What to watch instead:** `grad_norm`, `reward`, `format`, `correct`, `entropy`, `approx_kl_old` and held-out accuracy (`eval_curve.jsonl`). In `runs/fmt0.25_ep1`, held-out accuracy rose from 14.5% to 48.4% [45.8–51.1] on all 1,319 test problems.

### 4.6 No KL and no reference model in the study config

`configs/experiments/baseline_g12.yaml` sets `grpo.kl_coef: 0`. Then `train/loss.py::uses_kl` is false and:
- the KL term is **skipped**, not multiplied by 0 (once the policy drifts, `exp(lp_ref − lp_new)` can overflow and `0 × inf` would be NaN; `tests/test_loss.py::test_no_kl_is_finite_where_kl_would_overflow`);
- `train/train.py` loads no reference model (saves ~1 GB and one forward per step), and `config.json` records `use_reference: false`;
- drift is monitored through `approx_kl_old`, entropy, clip fraction and held-out accuracy.

`configs/base.yaml` keeps `kl_coef: 0.005` with the reference model, which the parity check against the reference script uses.

### 4.7 Precision

V100 is compute capability 7.0 and has no bf16 support, so `train/precision.py` allows only `fp16` and `fp32`:
- weights and AdamW state in **fp32** (master copy);
- forward passes under `torch.autocast("cuda", dtype=torch.float16)`;
- log-probs computed in fp32 from the fp16 logits (`token_logprobs` calls `.float()`);
- `torch.amp.GradScaler("cuda", init_scale=1024)`: scales the loss before backward, unscales before clipping, skips the step if the gradients are not finite. 0 of 300 updates were skipped in `runs/fmt0.25_ep1` (`docs/TASKS.csv` B1.8).
- `--set precision.mode=fp32` turns autocast and the scaler off for comparison.

---

## 5. Deviations from `reference/grpo_train_v100.py`, and the evidence

The reference script is the source of truth for the algorithm. `configs/base.yaml` reproduces it except for the first two rows; `configs/experiments/baseline_g12.yaml` adds the approved study exceptions (CLAUDE.md, "Approved exceptions"; `docs/PROJECT_PLAN.md` §10 revisions of Nov 19 and Nov 20). Every exception is used identically on every GPU count.

| Setting | Reference | Study (`configs/experiments/baseline_g12.yaml`) | Why | Evidence |
|---|---|---|---|---|
| Prompts per step | 4 per GPU (`--batch_size`) | `grpo.global_batch_size: 12` (12 / N per GPU); `configs/base.yaml` uses `batch_size: 1` | Strong scaling needs a fixed global batch that 1, 2, 3 and 4 GPUs split evenly | `docs/TASKS.csv` B1.11; `train/config.py::per_gpu_batch` |
| GradScaler `init_scale` | 65536 (PyTorch default) | 1024 (`configs/base.yaml`) | Avoids skipped steps at the start; the parity job uses 65536 | `scripts/slurm/parity.sbatch` |
| `grpo.kl_coef` | 0.005 | 0, no reference model | The k3 KL term caused the early loss blow-ups; saves ~1 GB and a forward pass | B1.0 (`runs/fmt0.25_ep1`, `runs/base_2gpu`); approved Nov 19 |
| `grpo.ppo_epochs` | 4 | 1 | The 4-epoch pilots drifted (clip fraction 0.2–0.3) and collapsed; 1 epoch cut the step from 18.6 s to 11.5 s | B1.16 (`runs/fmt0.0_ep1`, `runs/fmt0.25_ep1`); `docs/BOTTLENECK_ANALYSIS.md` B2; approved Nov 20 |
| `grpo.format_reward` | 1.0 | 0.25 | 0.25 kept entropy and format stable; 0 reached similar accuracy (50.1%) but entropy rose to 1–2.5 after ~step 250 | B1.16 (`runs/fmt0.0_ep1` vs `runs/fmt0.25_ep1`); approved Nov 20 |
| `optim.lr` / `optim.min_lr` | 1e-5 / 1e-6 | 2e-6 / 2e-7 | At 1e-5 and 3e-6 entropy blew up to 2–3.5 once lr passed ~2–2.5e-6, then held-out accuracy collapsed (3e-6: 39.5% at step 50 → 5.0% at step 250) | B1.13 (`runs/pilot_lr1e-5`, `runs/pilot_lr3e-6`); approved Nov 20 |
| `run.max_steps` | 20 | 300 (30 warm-up steps) | Longer runs only added collapse in the pilots; ~58 min of training on 1 GPU | B1.7, B1.8 (`runs/fmt0.25_ep1`) |
| `parallel.micro_batch_seqs` | none | 4 | 48 sequences do not fit in one pass on one V100. Same math: the accumulated gradient equals the full-batch gradient | B1.1 (`tests/test_microbatch.py`); B1.5 calibration (`runs/cal_g12_m4`, `runs/cal_g12_m8`) |
| Logging | synchronous files | `run.log: essential`, background writer, no TensorBoard, no samples | Explorer storage is NFS; logging was 82% of an iteration | B1.12, B1.14 (`runs/cal_g12_m4`, `runs/pilot_lr3e-6`) |
| Held-out eval | none | every 25 steps (200 problems) + all 1,319 at the end | The parity rule needs accuracy vs step | B1.3 |

The parity check of the ported code against the reference (5 steps, `configs/base.yaml` settings, `init_scale` 65536) is `scripts/slurm/parity.sbatch` + `analysis/parity.py` (`docs/TASKS.csv` M2.1, job 11916644).

---

## 6. Parallelism

### 6.1 Data parallelism with DDP

- One process per GPU, launched by `torchrun`. `train/distributed.py::setup` sees `RANK`/`WORLD_SIZE`, starts an NCCL process group and pins the process to GPU `LOCAL_RANK`. Under plain `python -m`, there is no process group and no DDP wrapper: the true 1-GPU baseline.
- `wrap_ddp` wraps the policy in `DistributedDataParallel(bucket_cap_mb=25)`. Generation goes through the plain model (`policy_core`, i.e. `policy.module`), so it triggers no DDP hooks and no communication.
- `make_sampler` gives each rank a disjoint shard of the shuffled prompt pool (same sampler seed on every rank). The sampling RNG is `run.seed + rank`, so ranks draw different rollouts.

### 6.2 Strong scaling (the main study)

`grpo.global_batch_size: 12` is fixed; `per_gpu_batch` sets the per-GPU batch to 12 / N and stops with an error if N does not divide 12.

| | 1 GPU | 2 GPUs | 3 GPUs | 4 GPUs |
|---|---|---|---|---|
| Prompts per GPU | 12 | 6 | 4 | 3 |
| Sequences per GPU | 48 | 24 | 16 | 12 |
| Micro-batches of 4 per GPU | 12 | 6 | 4 | 3 |
| Gradient all-reduces per step | 0 (no DDP) | 1 | 1 | 1 |
| Status | `runs/fmt0.25_ep1`, `runs/base_1gpu_s43` | `runs/base_2gpu` | pending (B2.5, `multigpu` access) | pending (B2.5, `multigpu` access) |

### 6.3 Weak scaling

The per-GPU batch stays at 12 prompts, so the global batch grows with N (`--set grpo.global_batch_size=24` on 2 GPUs). This changes the algorithm (a larger batch), so it is used for throughput only: 50 steps, eval off (`runs/weak_2gpu`, B1.19).

### 6.4 Gradient averaging: why N GPUs compute the 1-GPU gradient

- On each rank the micro-batch loss is −Σ J_i / n_r, with n_r = sequences on that rank (48 / N). Summed over micro-batches, the rank's gradient is the mean over its own sequences.
- DDP all-reduces and **divides by N** (a mean). With equal n_r on every rank (guaranteed by the divisibility check and `drop_last=True`), the mean of N rank-means is the mean over all 48 sequences: the same gradient as on one GPU for the same rollouts.
- After the all-reduce every rank holds the same gradient, so `clip_grad_norm_`, the GradScaler's inf check and the AdamW step give the same result everywhere and the replicas stay identical (`tests/test_step_cpu.py::test_one_step_ddp_two_gloo_ranks`, `tests/test_microbatch.py::test_ddp_no_sync_micro_batches_keep_replicas_identical`).
- Under DDP all but the last micro-batch run inside `no_sync()`, so there is **one** all-reduce per step: ~1.98 GB of fp32 gradients in 25 MB buckets, started during the last micro-batch's backward.
- Rollouts are random, so a 2-GPU run is not bit-identical to a 1-GPU run; it is the same algorithm. The check is accuracy: `runs/base_2gpu` reached 46.9% [44.2–49.6], between the two 1-GPU seeds (48.4% and 45.9%; B1.10, B1.18).

### 6.5 One cross-rank metric reduction per step

`reduce_metrics` packs every metric into one float64 vector and runs two collectives on it (SUM and MAX; min rides on MAX as −max(−x)), after the step timer has stopped:
- **sum:** token counts and the `pol_*` policy-stat sums; `finalize_stats` then divides by the global token counts, so ratios are token-weighted exactly as on one GPU;
- **max:** times `t_*` and memory `mem_*` (the slowest rank sets the pace);
- **mean:** everything else;
- `rollout_imbalance = max(t_rollout) / mean(t_rollout)`.

Because times are maxima over ranks, phase shares at N > 1 can add up to more than 100%.

### 6.6 Where the straggler wait lands

Ranks generate independently; the step takes as long as the rank with the longest answer. The first gradient bucket's all-reduce is where the faster rank waits. Measured in `runs/prof_2gpu` (one profiled step, tracker M4.7):

| | rank 0 | rank 1 |
|---|---|---|
| rollout (wall, under the profiler) | 13.30 s | **15.83 s** |
| update | **4.00 s**, ~2.7 s of it inside the NCCL all-reduce kernel | 1.42 s |

Rank 1 generated ~2.5 s longer; rank 0 spent that time waiting in the all-reduce. The NCCL kernel spins while waiting, so the profiler counts the wait as GPU-busy. The transfer itself is short: rank 1's whole update, all-reduce included, took 1.42 s. In the timing run `runs/base_2gpu`, `rollout_imbalance` was 1.11. The pure transfer time comes from `bench/allreduce_bench.py`: pending (B2.4d).

### 6.7 Measured scaling and the Amdahl model

| Run | GPUs | Prompts per step | Step | Speedup / efficiency |
|---|---|---|---|---|
| `runs/fmt0.25_ep1` | 1 | 12 | 11.5 s | 1.00 |
| `runs/base_1gpu_s43` | 1 | 12 | 12.0 s | (seed spread, ~4%) |
| `runs/base_2gpu` (strong) | 2 | 12 | 9.2 s | 1.26–1.31×, 63–65% |
| `runs/weak_2gpu` (weak) | 2 | 24 | 12.4 s | 1.94 vs 1.00–1.04 prompts/s: 93–97% |

Model (`docs/BOTTLENECK_ANALYSIS.md` §5–6), with G = generation (does not shrink with fewer sequences per GPU) and U = everything else (splits over GPUs):
- `T(1) = G + U` and `T(2) ≈ 0.93·G + U/2`. Generation went from ~8.0 s to ~7.5 s on 2 GPUs, not to 4 s, because its cost is set by the number of token steps and the per-token overhead, not the batch size.
- Plain Amdahl with a 70% serial share bounds 2 GPUs at `1 / (0.70 + 0.30/2) ≈ 1.18×`; the measured 1.26× is slightly better because generation shrank a little.
- Unoptimized: 11.8 s → 9.5 s predicted (1.24×). Prediction for 4 GPUs: ~8.7 s per step, ~1.3× and ~33% efficiency (pending, B2.5).
- Weak scaling works because each GPU keeps a full 48-sequence batch, so generation's per-token cost is spread over twice the prompts.

---

## 7. Measurement method

| Rule | How it is implemented | Evidence |
|---|---|---|
| Synchronized phase timers | `profiling/timers.py::PhaseTimer` and `StepTimer` call `torch.cuda.synchronize()` on entry and exit and read `time.perf_counter()`, so asynchronous GPU work is charged to the phase that launched it | — |
| Warm-up excluded | `run.summary_skip: 2`: `profiling/logger.py::summarize` averages steps 3 onward | `summary.json` field `summary_excludes_first_steps` |
| No hidden syncs | No `.item()` or logging inside timed regions beyond what the reference does (the per-update finite check, loss and grad-norm reads, and `zero_adv_frac`). Policy stats are kept as tensors (`grpo_loss_stats`) and read after the step; generation metrics are computed after `t_step` | `train/step.py` |
| Full time accounting | Each iteration = data + step + log + checkpoint + eval + residual; the residual must stay under 2% | `runs/unopt_1gpu_t50`: residual 0.1% |
| Instrumentation overhead measured | Same 30 steps at `profiling.level=minimal` (step timer only) and `standard`, paired step by step: −1.5%, below the ~2% run-to-run noise | `runs/overhead_1gpu_{minimal,standard}_11917371` (M4.5) |
| Profiler opt-in, never during timing | Only `profiling.level=full` creates a torch profiler. It slows CPU-heavy phases a lot: rollout 8.3 s without it, 13.4 s with it. Times come from unprofiled runs; traces are used only to see what the GPU does | `runs/prof_1gpu`, `runs/prof_2gpu` |
| One metric reduction per step | `reduce_metrics`, after the step timer stops | §6.5 |
| Logging off the training thread | Explorer's writable storage is NFS, where each file open/close/flush costs up to seconds. `profiling/async_writer.py` keeps files open on a background thread; `run.log: essential` writes only `ESSENTIAL_KEYS` to `metrics.jsonl` (`summary.json` stays complete) | `runs/cal_g12_m4`: log was 81.9% of a 109 s iteration; `runs/pilot_lr3e-6`: log 0.0% |
| Same hardware | All scaling runs on `v100-sxm2` (NVLink) nodes; 50-step optimization runs back to back on the same GPU (`scripts/slurm/opt_variants.sbatch`) | `job_env.txt` in each run |

The `docs/BOTTLENECK_ANALYSIS.md` §1 list is the authoritative version of these rules.

---

## 8. Optimizations as config flags

Rules (`docs/BOTTLENECK_ANALYSIS.md` §6): each optimization changes how a step runs, never what it computes; it is a config flag that defaults to off, so one code version runs both pipelines; it comes with a CPU equivalence test and a 50-step timing run against `runs/unopt_1gpu_t50`. Kept flags will go into `configs/experiments/optimized_g12.yaml` (not created yet).

| ID | Flag | What it changes | Exact? | Test | Result |
|---|---|---|---|---|---|
| O1 | `parallel.reuse_epoch0_logprobs: true` | Skips the `old_logprobs` pass; the old log-probs are the update's first forward, detached | yes | `tests/test_reuse_old_logprobs.py` | **11.8 → 11.0 s/step (−6.8%)**, `runs/o1_1gpu_t50` vs `runs/unopt_1gpu_t50` |
| O2 | `parallel.fp16_kv_cache: true` | Generation stores keys in fp16 (`train/rollout.py::make_half_kv_cache`), instead of re-casting the whole fp32 key cache every token | yes, bit-exact | `tests/test_gen_options.py::test_fp16_kv_cache_is_bit_exact` | pending (B2.4b/B2.4d, `scripts/slurm/opt_variants.sbatch`) |
| O3 | `parallel.generate_sdpa: math` | PyTorch's math attention kernel during generation only | up to rounding | `tests/test_gen_options.py::test_sdpa_backend_math_generates` | pending (B2.4c/B2.4d, `scripts/slurm/opt_variants.sbatch`) |
| — | final optimized runs at 1 and 2 GPUs (3–4 if approved) | | | | pending (B2.5) |

Trade-off: O1 shrinks a part that already scales, so it makes every GPU count faster but lowers the multi-GPU speedup. O2 and O3 shrink generation, the part that does not scale, so they should improve both. The diagnosis behind O2 (the fp32 key cache, H1), the remaining candidates (O4–O7) and their status are in `docs/BOTTLENECK_ANALYSIS.md` §3 and §6.

Note on naming: O1–O7 are defined in `docs/BOTTLENECK_ANALYSIS.md` §6 and used the same way in every document. The plan's two older quick wins are O8 (overlap the CPU reward) and O9 (DDP overhead via `parallel.force_ddp`), `docs/PROJECT_PLAN.md` §8.

---

## 9. How to run

All commands run from the repo root on Explorer.

```bash
ENV=/courses/CSYE7105.202710/students/ramkumar.pr/envs/grpo      # Python 3.12, PyTorch 2.14 + CUDA 12.6
export HF_HOME=/scratch/$USER/hf_cache
export TOKENIZERS_PARALLELISM=false
```

### 9.1 Tests and data

```bash
$ENV/bin/python -m pytest tests -q                                       # CPU unit tests (login node)
sbatch scripts/slurm/prep_cpu.sbatch --split train_5M --sources gsm8k_level   # parquet, CPU node
```

### 9.2 Training directly (inside an allocation)

```bash
# 1 GPU: plain python, no DDP wrapper
$ENV/bin/python -m train.train --config configs/single_gpu.yaml --set run.max_steps=20
# N GPUs: same entry point under torchrun
$ENV/bin/torchrun --standalone --nproc_per_node=2 -m train.train --config configs/ddp_2gpu.yaml
# the strong-scaling study: the same command on every GPU count
$ENV/bin/python -m train.train --config configs/experiments/baseline_g12.yaml
$ENV/bin/torchrun --standalone --nproc_per_node=2 -m train.train --config configs/experiments/baseline_g12.yaml
```

Any setting can be overridden with `--set section.key=value`; the resolved config goes to `runs/<run_name>/config.json`.

### 9.3 Through Slurm

```bash
# 1-GPU baseline (runs/fmt0.25_ep1: 57.8 min of training + 14.3 min of held-out eval)
RUN_NAME=base_1gpu sbatch scripts/slurm/train_1gpu.sbatch --config configs/experiments/baseline_g12.yaml
# 2 GPUs, strong scaling, NVLink node
RUN_NAME=base_2gpu sbatch scripts/slurm/train_2gpu.sbatch --config configs/experiments/baseline_g12.yaml
# 2 GPUs, weak scaling (12 prompts per GPU), throughput only
RUN_NAME=weak_2gpu sbatch scripts/slurm/train_2gpu.sbatch --config configs/experiments/baseline_g12.yaml \
    --set grpo.global_batch_size=24 --set run.stop_after=50 --set eval.every=0
# 4 GPUs (multigpu partition, approval pending)
RUN_NAME=base_4gpu sbatch scripts/slurm/train_4gpu.sbatch --config configs/experiments/baseline_g12.yaml
# PCIe node instead of NVLink (interconnect comparison L1, last preference)
sbatch --gres=gpu:v100-pcie:2 scripts/slurm/train_2gpu.sbatch --config configs/experiments/baseline_g12.yaml
```

When `--config` is passed, `run_train` in `scripts/slurm/common.sh` does not add the script's default config.

### 9.4 Optimization runs, profiling and checks

```bash
# O1 control + O2 / O3 / O2+O3, 50 steps each on the same GPU, then the all-reduce benchmark and compare_runs
sbatch scripts/slurm/opt_variants.sbatch
VARIANTS="ctrl o2" STEPS=50 sbatch scripts/slurm/opt_variants.sbatch        # a subset

# a profiler trace like runs/prof_1gpu (8 steps at level full; never a timing run)
RUN_NAME=prof_1gpu_new sbatch scripts/slurm/train_1gpu.sbatch --config configs/experiments/baseline_g12.yaml \
    --set profiling.level=full --set run.stop_after=8 --set eval.every=0

sbatch scripts/slurm/overhead.sbatch        # instrumentation overhead, minimal vs standard
sbatch scripts/slurm/parity.sbatch          # new code vs reference/grpo_train_v100.py, 5 steps
sbatch scripts/slurm/eval_1gpu.sbatch --checkpoint runs/<run>/ckpt_final
```

### 9.5 Analysis (CPU)

```bash
$ENV/bin/python -m analysis.compare_runs runs/unopt_1gpu_t50 runs/o1_1gpu_t50   # first run = reference
$ENV/bin/python -m analysis.curves runs/fmt0.25_ep1 runs/base_2gpu              # accuracy curves + parity verdict
$ENV/bin/python -m analysis.memory_report runs/unopt_1gpu_t50
# report figures + summary table once the B2.5 runs exist (tracker M11.1)
$ENV/bin/python -m analysis.plots --unopt runs/fmt0.25_ep1 runs/base_2gpu --unopt-weak runs/weak_2gpu --out docs/figures/report
$ENV/bin/python -m eval.evaluate --checkpoint runs/<run>/ckpt_final --limit 1319
# large traces: on a compute node
srun -p short --cpus-per-task=2 --mem=32G --time=00:45:00 \
    $ENV/bin/python -m analysis.profile_plots runs/prof_2gpu --rank 1 --out docs/figures
```

---

## 10. Reviewer Q&A

**Q1. Why not vLLM or SGLang for generation? Generation is 70% of the step.**
The course project is about plain PyTorch DDP; the project rules exclude vLLM, SGLang, TRL, DeepSpeed, FSDP and flash-attn. The collocated design also means the model that trains is the model that generates, so no weights ever move between an inference engine and the trainer. The price is slow generation, and the project measures that price instead of hiding it: 253 token steps × 32.7 ms (`runs/unopt_1gpu_t50`). A dedicated engine is the obvious future work.

**Q2. Why fp16 and not bf16?**
The V100 (compute capability 7.0) has no bf16 support. The code uses fp16 autocast with fp32 master weights and a GradScaler (`init_scale` 1024), and `train/precision.py` rejects any other mode. 0 of 300 updates were skipped in `runs/fmt0.25_ep1`.

**Q3. Why does generation not get faster with more GPUs?**
Decoding runs one forward per token for all sequences until the longest one ends. Halving the sequences per GPU barely changes the number of token steps or the per-token overhead (~1,470 small kernels per token step, `runs/prof_1gpu`). Rollout went from ~8.0 s on 1 GPU to ~7.5 s on 2 (`runs/base_2gpu`, B1.10). See `docs/BOTTLENECK_ANALYSIS.md` G1 and S1.

**Q4. The loss is 0 at every step. Is training broken?**
No. With `ppo_epochs: 1` the ratio is 1, so the loss equals minus the mean advantage, which is 0 because each group's advantages sum to 0. The gradient is the advantage-weighted sum of each response's own log-prob gradients, which is not 0 (section 4.5). Learning shows in `grad_norm`, reward, entropy and held-out accuracy (14.5% → 48.4%, `runs/fmt0.25_ep1`).

**Q5. Why is the 2-GPU speedup only ~1.3×?**
Three reasons, all measured: generation is ~70% of the step and does not shrink with fewer sequences per GPU (Amdahl bound ~1.18× if it did not shrink at all); the faster GPU waits at the gradient all-reduce for the slower GPU's longer rollout (imbalance 1.11, `runs/base_2gpu`; ~2.7 s wait in `runs/prof_2gpu`); and the part that does split (update, old_logprobs) is only ~30% of the step. Result: 1.26–1.31×, 63–65% efficiency.

**Q6. So is communication the bottleneck?**
No. On NVLink, the gradient all-reduce happens once per step (~1.98 GB fp32). The slower rank's whole update, all-reduce included, took 1.42 s (`runs/prof_2gpu`); most of the NCCL time on the faster rank is waiting. The pure transfer time from `bench/allreduce_bench.py` is pending (B2.4d).

**Q7. Does the 2-GPU run learn the same thing as the 1-GPU run?**
It optimizes the same objective: the same global batch, steps and LR schedule, and DDP's gradient mean over equal-sized shards equals the 1-GPU mean (section 6.4). Rollouts are random, so the check is statistical: 46.9% [44.2–49.6] at 2 GPUs vs 48.4% and 45.9% for two 1-GPU seeds (`runs/base_2gpu`, `runs/fmt0.25_ep1`, `runs/base_1gpu_s43`). `analysis/curves.py` flags any run outside the 1-GPU 95% interval in either direction; higher accuracy would mean a setup error.

**Q8. Why does weak scaling look so much better (93–97%)?**
Each GPU keeps a full 48-sequence batch, so the fixed per-token cost of generation is spread over twice the prompts. Step time rose only from 11.5–12.0 s to 12.4 s while prompts per step doubled (`runs/weak_2gpu`). Weak scaling changes the global batch, so it is a throughput result, not a same-accuracy result.

**Q9. With one epoch and no clipping, is this still GRPO?**
It is on-policy GRPO: group-relative advantages without a critic, with a single update per batch, which makes the clip inactive. That is the REINFORCE-with-group-baseline special case of the same objective; the clip code stays for `configs/base.yaml` and the parity check. The change was approved after the 4-epoch pilots drifted and collapsed (B1.13, B1.16), and it is used identically on every GPU count.

**Q10. Why drop the KL penalty and the reference model?**
The k3 KL term caused the early loss blow-ups, and recent recipes (DAPO, Open-Reasoner-Zero) train without it. Dropping it saves ~1 GB per GPU and one forward pass per step. Drift is watched with `approx_kl_old`, entropy and held-out accuracy (B1.0, approved Nov 19).

**Q11. Why do O1's gains lower the multi-GPU speedup?**
O1 removes `old_logprobs`, which already splits over GPUs. The serial-like part (generation) stays the same, so its share grows. The model predicts 1.21× at 2 GPUs with O1 vs 1.24× without (`docs/BOTTLENECK_ANALYSIS.md` §6). Fixes that shrink generation (O2, O3) should improve both; their results are pending (B2.4d).

**Q12. Would more CPU cores help?**
Not expected to. The main Python thread is 99% busy launching kernels, DataLoader workers are ~0% busy and data wait is 0.00% (`runs/unopt_1gpu_t50`). One thread does the launching, so more cores do not speed it up. A 2- vs 8-core test is optional (`docs/BOTTLENECK_ANALYSIS.md` C1).

**Q13. How do you know the timings are trustworthy?**
Synchronized timers, warm-up steps excluded, the profiler never on during timing runs, an instrumentation overhead below noise (−1.5% paired, `runs/overhead_1gpu_{minimal,standard}_11917371`) and a time-accounting residual of 0.1% (`runs/unopt_1gpu_t50`). Run-to-run variation between two 1-GPU seeds is ~4% (11.5 vs 12.0 s), which is why the 2-GPU speedup is given as a range.
