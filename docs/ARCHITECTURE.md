# Architecture: GRPO training on 1, 2 and 3–4 V100 GPUs

How this repo trains Qwen2.5-0.5B-Instruct with GRPO, and how the same code runs on 1 GPU, on 2 GPUs and on 3–4 GPUs. Design decisions come from `docs/PROJECT_PLAN.md`; behavior is ported from `reference/grpo_train_v100.py`.

> **Status (Nov 27).** Built: the 1, 2 and 3–4 GPU paths (`train_{1,2,4}gpu.sbatch`), the three profiling levels (§7) including the torch profiler, the all-reduce benchmark (`bench/allreduce_bench.py`), the optimization flags O1–O3 (§2, `docs/BOTTLENECK_ANALYSIS.md` §6) and the report figures (`analysis/plots.py`). Planned: chunked logprobs (P3) and `run_matrix.sh`. Items marked *(planned)* are not in the code yet.
>
> **Two configurations appear below.** The *reference algorithm* (`configs/base.yaml`, used by the parity check) has a frozen reference model, KL 0.005 and 4 PPO epochs. The *study configuration* (`configs/experiments/baseline_g12.yaml`, every scaling run) has no reference model (`kl_coef: 0`), 1 PPO epoch and 12 prompts × 4 rollouts per step. Measured numbers are from the study configuration unless a section says otherwise.

---

## 1. Design in one paragraph

**Collocated, synchronous, on-policy GRPO, scaled with data parallelism.** Each GPU runs one process. That process holds a full copy of the policy and its own optimizer (plus a frozen reference model only when `kl_coef > 0`, i.e. not in the study configuration). Each step it does everything for its own prompts, in order: generate, score, train. Generation and training use the **same model instance**, so there is no inference engine, no weight transfer and no rollout queue. The only traffic between GPUs is the **DDP gradient all-reduce** during the backward passes, plus **one small metric reduction per step**. Adding GPUs adds prompts processed per step (data parallelism). It never splits the model.

```mermaid
flowchart LR
    subgraph Rank["Each GPU = one process (rank)"]
        direction TB
        P["Policy (fp32 weights)<br/>generates AND trains"]
        R["Reference model (fp16, frozen)<br/>only if kl_coef > 0"]
        O["AdamW + GradScaler"]
    end
    D[(Prompt pool<br/>parquet / streamed)] -->|DistributedSampler shard| Rank
    Rank <-->|"gradient all-reduce (NCCL)<br/>1× per PPO epoch: 1× per step (study), 4× (reference)"| Other["other ranks"]
    Rank -->|"metric reduction<br/>1× per step"| L["rank 0 logs<br/>metrics.jsonl, summary.json"]
```

---

## 2. The GRPO step (identical on every GPU count)

Code: `train/step.py::grpo_step`. Every phase is wrapped in a CUDA-synchronized timer (`profiling/timers.py`) and a `torch.profiler.record_function("grpo/<phase>")` label.

Notation: `B` = prompts per GPU (`grpo.batch_size`; `base.yaml` default 1, study 12/N), `K` = rollouts per prompt (4), `P` = padded prompt length, `R` = generated length (≤ `max_new_tokens` = 256), `T = P + R`.

| # | Phase | What happens | Where | Main tensors |
|---|---|---|---|---|
| 1 | **prep** | Chat template (system prompt + "What is 2+2?" example + question) is applied by the collate; tokenize with **left padding**; move to GPU | CPU → GPU | `input_ids [B, P]`, `prompt_mask [B, P]` |
| 2 | **rollout** | `policy_core.generate(do_sample, temperature=1.0, top_p=0.9, top_k=0, repetition_penalty=1.0, num_return_sequences=K)` under `no_grad` + fp16 autocast, eval mode. Then the masks are built (below). Options, generation only: `parallel.fp16_kv_cache` (O2, the KV cache stores fp16 keys instead of fp32, exact) and `parallel.generate_sdpa` (O3, attention kernel) | GPU | `gens [B·K, T]`; rows `i·K … i·K+K−1` belong to prompt `i` |
| 3 | **old_logprobs** | No-grad forward of the policy → per-token log-probs of the sampled tokens. Skipped with `parallel.reuse_epoch0_logprobs: true` (O1): the update's first forward supplies them, which is exact because no optimizer step has happened yet | GPU | `logprobs_old [B, K, T−1]` |
| 4 | **ref_logprobs** | No-grad forward of the fp16 reference model; only when `kl_coef > 0` (skipped in the study configuration) | GPU | `logprobs_ref [B, K, T−1]` |
| 5 | **reward** | Decode → format reward + correctness reward → group-relative advantages | CPU | `rewards [B, K]`, `adv [B, K]` |
| 6 | **update** | `ppo_epochs` (reference 4, study 1) × (forward → loss → scaled backward → unscale → clip → scaler step → zero grad) | GPU | gradients, **all-reduced under DDP** |

### 2.1 Masks and labels (`train/rollout.py::build_masks`)

```
gens         = [ prompt (left padded) | response tokens ............ EOS  pad pad ]
prompt_mask  = [ 0 0 1 1 1 1 1 1 1 1 ]                                      (repeat_interleave K)
resp_mask    =                       [ 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1  1    0   0  ]  kept up to AND incl. first EOS
attn_mask    = cat(prompt_mask, resp_mask)
action_mask  = cat(zeros,       resp_mask)           only response tokens are trained
labels       = gens, with -100 where action_mask == 0
valid_mask   = action_mask[:, 1:]                    aligned with the one-position shift below
```

The EOS set is `generation_config.eos_token_id ∪ tokenizer.eos_token_id`. Any id in the set ends the response. The EOS token itself is trained, so the model learns to stop.

### 2.2 Log-probs (`train/logprobs.py`)

`logits[:, :-1]` predicts `labels[:, 1:]`. Log-probs are `-cross_entropy(logits.float(), labels, reduction="none", ignore_index=-100)`, computed in **fp32** even when the forward pass runs in fp16. This materializes a `(B·K) × T × 152k` logits tensor. That tensor is the main memory cost (§5), and P3 *(planned)* removes it by computing `lm_head` + log-softmax one chunk of positions at a time.

### 2.3 Rewards and advantages (`train/rewards.py`, `train/advantages.py`, `eval/grader.py`)

- **Format** = 1.0 if the whole response matches `^\s*<reasoning>.*?</reasoning>\s*<answer>.*?</answer>\s*$` (DOTALL).
- **Correctness** = 2.0 if `eval.grader.is_correct(pred, gold)`. That function normalizes (`$`, thousands commas, trailing unit words), then calls math-verify `verify(parse(gold), parse(pred))`. There is no credit when `<answer>` is missing. Evaluation uses the same function.
- **Advantage** per group of K: `A = (r − mean) / std.clamp_min(1e-6)` (unbiased std). If all K rewards in a group are equal, the advantage is 0 and the group is counted in `zero_adv_frac`. Only the KL term produces gradient for such groups.

The K rollouts of a prompt always stay on the same GPU. That is why advantages **never need communication**.

### 2.4 Loss (`train/loss.py`)

Per token, with `ratio = exp(lp_new − lp_old)`, ε = 0.2 and β = 0.005:

```
obj   = min(ratio · A, clip(ratio, 1−ε, 1+ε) · A)
KL    = exp(lp_ref − lp_new) − (lp_ref − lp_new) − 1          (k3 estimator, ≥ 0)
loss  = − mean_responses( sum_t[(obj − β·KL) · valid] / max(1, sum_t valid) )
```

In PPO epoch 0, `lp_new == lp_old` and `ratio == 1`, so the first update is a plain policy-gradient step. Epochs 1–3 are clipped against the rollout policy.

**Without KL (β = 0, the strong-scaling study in `baseline_g12.yaml`):**
- The KL term is skipped entirely, not multiplied by zero. Once the policy drifts, `exp(lp_ref − lp_new)` can overflow, and `0 × inf` would be NaN.
- No reference model is loaded, the `ref_logprobs` phase is skipped, and `config.json` records `use_reference: false`.
- Drift is monitored with `approx_kl_old` (per-update KL to the rollout policy), entropy and clip fraction. Entropy comes from the same per-chunk log-softmax as the old-policy log-probs (no second vocabulary-wide softmax) and is skipped at `profiling.level=minimal`, so the overhead check also measures its cost.

**Study settings (Nov 20, `baseline_g12.yaml`; the table below and §2.5 show the reference values in `base.yaml`):**
- `ppo_epochs: 1`. The update follows generation directly, so `ratio == 1` and the clip never activates: the update is a plain policy-gradient step with the group-mean baseline. The printed loss is 0 by construction (each group's advantages sum to 0, and with ratio 1 the loss is −mean(A)); the gradient is not, because each response pushes on its own tokens. Watch `grad_norm`, entropy and held-out accuracy instead.
- `format_reward: 0.25` (reference 1.0; a correct answer is still 2.0).
- `lr: 2e-6`, cosine to `min_lr: 2e-7`, 300 steps (30 warm-up steps).
- One update per step means **one gradient all-reduce per step** under DDP (the reference does 4).

### 2.5 Optimizer, precision, schedule

| Item | Setting | Code |
|---|---|---|
| Policy weights | fp32 (master copy) | `train/precision.py::policy_dtype` |
| Reference weights | fp16 (fp32 in fp32 mode) | `ref_dtype` |
| Forward passes | `torch.autocast("cuda", float16)`; **never bf16** (V100 = sm_70) | `autocast_ctx` |
| Loss scaling | `GradScaler(init_scale=1024)`; skips the step if gradients are inf/NaN | `make_scaler` |
| Optimizer | AdamW, lr 1e-5 (study: 2e-6), weight decay 0.1 only on params with `dim ≥ 2` | `train/step.py::build_optimizer` |
| Grad clipping | `clip_grad_norm_(max_norm=0.1)` after unscale | `grpo_step` |
| LR schedule | linear warm-up for `max(1, int(0.1·max_steps))` steps, then cosine to `min_lr` (1e-6; study 2e-7); set once per step; always over `max_steps`, even with `run.stop_after` | `train/schedule.py` |
| fp32 mode | `--set precision.mode=fp32`: no autocast, scaler disabled, non-finite grad → `optimizer.step()` skipped | |

### 2.6 One step on a timeline (single GPU, measured baseline)

```
t=0                                                                                       11.8 s
|prep|=================== rollout 70% ===================|old 8%|rew|====== update 21% ======|
      48 sequences × ≤256 tokens, one token step at a time        1%   12 micro-batches of 4:
      (253 token steps × 32.7 ms; overhead-bound)                       fwd + bwd, one AdamW step
```
Measured (`runs/unopt_1gpu_t50`, study configuration, fp16, `v100-sxm2`, steps 3–50): 782 rollout tok/s, 7,196 train tok/s, peak 17.7 GB, data wait 0.00%, residual 0.1%. With O1 the `old` phase disappears: 11.0 s (`runs/o1_1gpu_t50`). Where the rollout time goes (kernel launches, the fp32 key cache re-cast every token) is in `docs/BOTTLENECK_ANALYSIS.md` §3.

The reference configuration (1 prompt × 4 rollouts, 4 epochs, with the reference model) measured 11.6 s: rollout 55%, update 36%, peak 16.0 GB (`PROJECT_PLAN.md` §12).

---

## 3. Launch modes

The entry point is the same everywhere: `train/train.py`. What changes is how it's launched, which `train/distributed.py::setup()` detects from the `RANK` / `WORLD_SIZE` environment variables.

| | 1 GPU | 2 GPUs | 3–4 GPUs |
|---|---|---|---|
| Launch | `python -m train.train` | `torchrun --standalone --nproc_per_node=2 -m train.train` | `torchrun --standalone --nproc_per_node=3/4 -m train.train` |
| Process group | none | NCCL, world size 2 | NCCL, world size 3–4 |
| Model wrapper | **none** (true baseline) | `DDP(bucket_cap_mb=25)` | `DDP(bucket_cap_mb=25)` |
| Generation | `policy.generate` | `policy.module.generate` | `policy.module.generate` |
| Data | `DataLoader(shuffle=True)` | `DistributedSampler`, 2 shards | `DistributedSampler`, 3–4 shards |
| Slurm script | `train_1gpu.sbatch` | `train_2gpu.sbatch` | `train_4gpu.sbatch`; `run_matrix.sh` *(planned)* |
| Partition | `gpu-short` (≤ 2 h) or `gpu` (≤ 8 h) | `gpu-short` | `multigpu` (approval pending) |
| Node | any `v100-sxm2` | `v100-sxm2` node, 2 of its GPUs | one `v100-sxm2` node (`d10xx`, 4 GPUs) |
| Interconnect | — | NVLink (PCIe only for L1, last preference) | NVLink (NV2 between pairs, verified on d1002) |
| Metric reduction | identity (`rollout_imbalance = 1`) | 2 small all-reduces (sum, max) | same |

All runs stay on **one node**. Multi-node is out of scope.

### 3.1 One GPU

```mermaid
flowchart TB
    subgraph GPU0["GPU 0 (python -m train.train, no RANK env var)"]
        S[prep] --> G[rollout: policy.generate] --> OL["old_logprobs<br/>(skipped with O1)"] --> RL["ref_logprobs<br/>(only if kl_coef > 0)"] --> RW[reward, CPU] --> U["update × ppo_epochs (study: 1)<br/>local backward, no communication"]
    end
```

- There is no process group and no DDP wrapper, so this is the **true single-GPU baseline** that speedup is measured against (`T_1`).
- `--set parallel.force_ddp=true` under `torchrun --nproc_per_node=1` wraps the model in DDP anyway. This is how O9 (plan §8) measures the cost of the wrapper itself.
- Seeds: `seed + 0` for Python, torch and CUDA.

### 3.2 Two GPUs (DDP)

```mermaid
sequenceDiagram
    participant R0 as Rank 0 (GPU 0)
    participant R1 as Rank 1 (GPU 1)
    Note over R0,R1: each rank: its own prompt(s), own K rollouts, own rewards
    R0->>R0: prep, rollout (length L0)
    R1->>R1: prep, rollout (length L1)
    R0->>R0: old/ref logprobs, reward
    R1->>R1: old/ref logprobs, reward
    loop ppo_epochs (study: 1, reference: 4)
        R0->>R0: forward + loss + backward
        R1->>R1: forward + loss + backward
        R0-->>R1: bucketed gradient all-reduce (NCCL, during backward)
        R1-->>R0: 
        Note over R0,R1: identical averaged grads → identical clip, scaler and AdamW step
    end
    R0-->>R1: metric reduction (once)
    Note over R0: rank 0 writes logs
```

What each rank does:

1. **Data.** `DistributedSampler(num_replicas=2, rank=r, shuffle=True, seed=0)` gives each rank a disjoint half of the shuffled pool. `set_epoch()` reshuffles each pass. The sampler seed is the **same** on all ranks; only the sampling RNG differs (`seed + rank`), so the two ranks draw different rollouts.
2. **Rollout.** Each rank generates with `policy.module`, the plain model inside DDP, so generation causes no DDP hooks or communication. The ranks run **independently and finish at different times** because their responses have different lengths.
3. **Logprobs and reward.** Also local. The old-logprob forward goes through the DDP wrapper under `no_grad`, which sends no gradient traffic (with O1 this pass is skipped).
4. **Update.** In each PPO epoch's backward, DDP groups gradients into ~25 MB buckets. It starts an NCCL all-reduce for each bucket as soon as that bucket's gradients are ready, overlapping communication with the rest of the backward. That makes **one gradient synchronization per PPO epoch: 1 per step in the study configuration** (4 with the reference's 4 epochs), each about 494M fp32 values ≈ **1.98 GB** (≈ 1 GB with `--set parallel.comm_hook=fp16`, P5). Micro-batches before the last run under `no_sync()`, so micro-batching adds no syncs.
5. **After the all-reduce** every rank holds the same averaged gradient. So `clip_grad_norm_`, the GradScaler's inf check and the AdamW step give the **same result on every rank** without further communication, and the replicas stay identical (checked by `tests/test_step_cpu.py::test_one_step_ddp_two_gloo_ranks`).

**Where the time goes: stragglers.** The first gradient all-reduce of the step is a barrier. The rank whose rollouts finished first waits there for the slowest rank. Its waiting time shows up as a long NCCL kernel in the profiler (`profiling.level=full`) and in the logs as:

```
rollout_imbalance = max_rank(t_rollout) / mean_rank(t_rollout)      (1.0 = perfectly balanced)
```

**Measured** (study configuration, 6 prompts × 4 rollouts per GPU, NVLink, `runs/base_2gpu`): 9.2 s/step against 11.5–12.0 s on 1 GPU, a 1.26–1.31× speedup (63–65% efficiency), rollout imbalance 1.11, peak 19.4 GB per GPU, same held-out accuracy (46.9% vs 48.4%). Phase shares can add up to more than 100% because each phase reports its slowest rank. In the profile (`runs/prof_2gpu`) the faster rank spends ~2.7 s of its update inside the NCCL all-reduce **waiting** for the slower rank's rollout; the transfer itself is short. Details and the weak-scaling result (93–97%) are in `docs/BOTTLENECK_ANALYSIS.md` §5.

### 3.3 Three and four GPUs (multigpu partition)

The code path is identical to 2 GPUs; only `nproc_per_node` changes.

```
            one v100-sxm2 node (d10xx), single Slurm job, --ntasks=1
 ┌──────────────────────────────────────────────────────────────────────┐
 │  torchrun --standalone --nproc_per_node=4 -m train.train             │
 │                                                                      │
 │   rank 0 / GPU 0      rank 1 / GPU 1     rank 2 / GPU 2     rank 3 / GPU 3
 │   policy+Adam         policy+Adam        policy+Adam        policy+Adam       (+ref if kl_coef > 0)
 │   3 prompts           3 prompts          3 prompts          3 prompts         (12 / N, study)
 │        │                  │                  │                  │
 │        └──────── NCCL ring/tree all-reduce over NVLink ─────────┘
 │                 (1× per step in the study, ~1.98 GB fp32 gradients)
 └──────────────────────────────────────────────────────────────────────┘
```

- **Submitting:** `RUN_NAME=ddp4 sbatch scripts/slurm/train_4gpu.sbatch`. This requests `multigpu` with `--gres=gpu:v100-sxm2:4`, 16 CPUs (4 OpenMP threads per rank) and 128 GB of RAM.
- **3 GPUs:** run inside a 4-GPU allocation with `CUDA_VISIBLE_DEVICES=0,1,2` and `--nproc_per_node=3`. `run_matrix.sh` *(planned)* will run 1 → 2 → 3 → 4 GPUs back to back in **one** allocation (subsets `0`, `0,1`, `0,1,2`, `0,1,2,3`), so every point on the scaling curve uses the same node. Nodes `d1013` and `d1022` have only 3 GPUs; Slurm won't place a 4-GPU job there.
- **What changes with N:**
  - **Straggler cost grows.** Each step waits for the slowest of N independent rollouts, so `max(t_rollout)` rises with N even when the mean doesn't.
  - **All-reduce volume per GPU** stays ≈ `2·(N−1)/N × 2 GB` in a ring: 1× at N=2, 1.5× at N=4. Gradient compression (P5) and bucket size (P4) are the knobs.
  - **Rollouts dominate:** the update phase scales well and generation doesn't, so its share of the step grows with N. The *async ceiling* `t_step / max(t_rollout, t_step − t_rollout)` shrinks accordingly (1.43× on 1 GPU in the study configuration, `runs/unopt_1gpu_t50`).
- If `multigpu` access is late, the study stops at 1–2 GPUs on `gpu-short`, and 3–4 GPUs are added once access arrives (§9).

---

## 4. Batch sizes, scaling modes and what is compared

| Quantity | Formula | `base.yaml` | Study (`baseline_g12.yaml`) |
|---|---|---|---|
| Prompts per GPU per step | `B = grpo.batch_size` | 1 | 12 / N |
| Sequences per GPU per step | `B · K` | 4 | 48 / N |
| Global prompts per step | `B · N` | N | 12 |
| Gradient syncs per step (N > 1) | `ppo_epochs` | 4 | 1 |

- **Weak scaling** keeps `B` fixed per GPU, so global work grows with N (`runs/weak_2gpu`: 12 prompts per GPU).
- **Strong scaling** fixes the **global** prompts per step (12 in the study) and sets `B = global / N` (§4.1).
- **Speedup and efficiency** (computed in `analysis/`): `S_N = T_1 / T_N` with `T_1` from the best single-GPU configuration, and `E_N = S_N / N`.

Because every rank averages its own per-response losses and DDP averages gradients across ranks, the global loss is the mean over all `B·N·K` responses. The same global batch gives the same objective on any N.

### 4.1 Main protocol (Nov 19): strong scaling at 12 prompts × 4 rollouts

| | 1 GPU | 2 GPUs | 3 GPUs | 4 GPUs |
|---|---|---|---|---|
| `grpo.batch_size` (prompts per GPU, derived) | 12 | 6 | 4 | 3 |
| Sequences per GPU per step | 48 | 24 | 16 | 12 |
| Global batch | 48 responses | 48 responses | 48 responses | 48 responses |
| Optimizer steps, LR schedule | same | same | same | same |
| Micro-batches of 4 per GPU | 12 | 6 | 4 | 3 |
| Gradient all-reduces per step (`ppo_epochs: 1`) | 0 (no DDP) | 1 | 1 | 1 |

Config: `configs/experiments/baseline_g12.yaml`, the same command on every GPU count. It sets
`grpo.global_batch_size: 12`; `train.py` derives `grpo.batch_size = 12 / N` (`train.config.per_gpu_batch`)
and stops with an error if N does not divide 12, so a launch can never silently change the global batch.
`config.json` records the derived per-GPU value. (12 replaced 8 on Nov 19: 8 does not split over 3 GPUs.)

**Micro-batching (`parallel.micro_batch_seqs`, S1)** makes the 1-GPU case fit. It processes the 48 sequences in slices of m (4 by default) in the logprob passes and in every PPO epoch:
- Each micro-batch's loss is `−Σ per_response / N_rank`, so the slices add up to the full-batch loss.
- Gradients accumulate, and the optimizer still steps **once per PPO epoch**.
- Under DDP, all but the last micro-batch run inside `no_sync()`, so there is still one gradient all-reduce per epoch.
- `tests/test_microbatch.py` checks that the accumulated update equals the full-batch update.

**The parity rule.** More GPUs process the same global batch faster; they do not change what is learned.
- Held-out accuracy versus *step* must overlap across GPU counts within noise.
- Only accuracy versus *wall-clock time* moves left.
- `python -m analysis.curves <runs>` flags any run whose final accuracy is outside the 1-GPU 95% interval, **in either direction**. A higher multi-GPU accuracy means the setup is wrong, not that parallelism helped.
- Only matched, finished runs get a verdict: a different global batch, step count, LR schedule, K or KL coefficient, a missing `summary.json`, or a last eval before `max_steps` is reported as "not comparable".

---

## 5. Per-GPU memory (fp16 mode, study configuration)

Source: `python -m analysis.memory_report runs/unopt_1gpu_t50` (exact sizes from the model and optimizer; transient sizes estimated).

| Item | Size | Lifetime |
|---|---|---|
| Policy weights, fp32 | 1.98 GB | whole run |
| AdamW moments (2 × fp32) | 3.95 GB | whole run |
| Gradients, fp32 | 1.98 GB | update (DDP keeps gradient buckets of about the same size) |
| Reference weights, fp16 | ~1.0 GB | not loaded (`kl_coef: 0`) |
| KV cache during generation (48 sequences) | 0.32 GB | rollout |
| Autocast's fp16 copy of the weights | 0.99 GB | each forward |
| Logits of one micro-batch of 4 in the update (fp16 + fp32 + log-softmax) | 3.26 GB | update |
| Saved activations | ~5.5 GB | update |
| **Peak allocated** | **17.7 GB** (1 GPU), 19.4 GB (2 GPUs, `runs/base_2gpu`) of 32 GiB (34.1 GB) | update phase |
| Allocator reserved | 33.1 GB (97%) | fragmentation, see `docs/BOTTLENECK_ANALYSIS.md` B3 |

Logits are the largest transient (152k-token vocabulary). Micro-batching (`parallel.micro_batch_seqs`, §4.1) bounds how many sequences' logits exist at once; without it, 16 sequences already ran out of memory on one GPU in the reference configuration. Memory is not the limit in the study (52% of the GPU at the peak), so P3 *(planned)*, chunked log-probs, was deferred.

---

## 6. Communication summary

| Traffic | When | Size | Code |
|---|---|---|---|
| Initial parameter broadcast | once, at `DDP(...)` | ~2 GB | `wrap_ddp` |
| Gradient all-reduce | each PPO epoch's backward (1× per step in the study, 4× in the reference), bucketed and overlapped | ~1.98 GB fp32 / ~1 GB with fp16 hook | DDP + `register_comm_hook` |
| Metric reduction | once per step, after the step timer stops | ~50 float64 values × 2 all-reduces | `reduce_metrics` |
| Barrier + destroy | end of run | — | `teardown` |

Nothing else crosses GPUs: no weights during generation, no rollouts, no advantages.

**Measured cost.** In `runs/prof_2gpu` most of the faster rank's NCCL time is waiting for the slower rank, not transfer (§3.2). The pure transfer time per message size comes from `bench/allreduce_bench.py` (2 GPUs, run inside `scripts/slurm/opt_variants.sbatch`; `analysis/plots.py` turns it into `fig4_allreduce.png`).

**Metric reduction rules** (`train/distributed.py::reduce_metrics`):
- **sum:** token counts (`rollout_tokens`, `train_tokens`) and the raw policy-stat sums `pol_*` (clipped tokens, ratio, approx KL, KL to reference, entropy, per-response pg/KL, token and response counts; `train.loss.stats_to_local`). After the reduction, `train.loss.finalize_stats` divides them by the **global** token/response counts, so `clip_frac`, `ratio_mean`, `approx_kl_old`, `kl_ref`, `entropy`, `pg_loss` and `kl_loss` are token-weighted exactly as on one GPU (a mean of per-rank ratios would not be when response lengths differ).
- **max:** times (`t_*`), memory (`mem_*`) and `*_max`, because the slowest rank sets the pace.
- **mean:** everything else (reward, loss, format, …).
- `rollout_imbalance` = `max/mean` of `t_rollout`.
- `t_other = t_step − Σ phases` is computed **per rank before** reduction.

---

## 7. Outputs of every run

`runs/<run_name>/` (written by rank 0; `profiling/logger.py`):

All per-step writes go through one background thread (`profiling/async_writer.py`): files stay open and are flushed every 10 s, so the training thread never waits on Explorer's NFS storage (each open/close/flush there costs up to seconds). With `run.log: essential` (the strong-scaling config), `metrics.jsonl` keeps only `ESSENTIAL_KEYS`: training signals, loss, `t_*` phase times, tok/s, peak memory and elapsed time. `summary.json` is always complete. `run.samples_every: 0` turns off `samples.jsonl`, and `run.tensorboard: false` turns off `tb/`.

| File | Content |
|---|---|
| `config.json` | Fully resolved config, plus environment (GPU, world size, host, Slurm job and partition, torch/CUDA/NCCL/transformers versions, attention implementation, data source, problem count) |
| `metrics.jsonl` | One reduced line per step: reward (mean, spread within groups, min/max), format, correctness, zero-advantage fraction, advantage std / mean absolute / positive fraction, entropy, KL to reference, approx KL to the rollout policy, clip fraction, ratio mean/max, loss (and its policy/KL split), grad norm, skips, scale, LR, prompt and response lengths, truncation, padding efficiency, tokens, tok/s, prompts seen, train/wall elapsed time, `t_*`, `mem_*`, `rollout_imbalance` |
| `eval_curve.jsonl` | Held-out GSM8K accuracy during training (`eval.every > 0`): step, prompts seen, training time, accuracy with 95% interval, exact match, format, truncation, eval time; last line = full test set if `eval.final_full` |
| `tb/` | TensorBoard scalars of all of the above, grouped (reward, advantage, policy, lengths, throughput, time, memory, system, eval) |
| `samples.jsonl` | One response per step with gold, prediction, format and correctness |
| `summary.json` | Averages excluding warm-up steps, phase fractions, prep/reward breakdown, peak memory by phase, **async ceiling**, **time accounting** (data, step, log, checkpoint shares and the unaccounted residual), data-wait fraction, CPU utilization and host memory, first-5 vs last-5 quality, smoke-test inputs |
| memory breakdown | `summary.json` gains `memory_static_gb` (exact weights, AdamW state, gradients, reference, DDP-bucket estimate), and per phase `mem_base_by_phase_gb` (in use at the start), `peak_mem_by_phase_gb` and `mem_reserved_by_phase_gb` (allocator). `python -m analysis.memory_report runs/<run>` adds estimates (KV cache, logits per micro-batch, autocast's fp16 weight copy) and writes `memory_report.json` |
| `startup_rank{r}.json` | Per rank: process group, tokenizer, policy and reference load, DDP wrap, optimizer and dataset times, and the first step |
| `job_env.txt`, `gpu_util.csv` | From the Slurm scripts: GPUs, `nvidia-smi topo -m`, torch build, 1 s GPU utilization |
| `profiler/rank{r}/`, `profiler_summary_rank{r}.txt`, `profiler_nccl_rank{r}.json`, `mem_rank{r}.pickle` | `profiling.level=full` only: torch.profiler traces, top-30 kernel table, NCCL time per profiled step, optional memory snapshot; never during timing runs |

---

## 8. Code map

```
train/train.py        entry point: config → setup → models → DDP → optimizer → data → loop → summary
train/step.py         grpo_step (6 phases, O1), build_optimizer, StepContext
train/rollout.py      generate, GenOptions (O2 fp16 KV cache, O3 attention backend), build_eos_ids, build_masks
train/logprobs.py     token_logprobs, token_logprobs_and_entropy; chunked version planned (P3)
train/rewards.py      format / correctness rewards
train/advantages.py   group-relative advantages
train/loss.py         PPO-clip + KL loss
train/schedule.py     warm-up + cosine LR
train/precision.py    autocast, GradScaler, dtypes (no bf16)
train/distributed.py  setup/teardown, seeds, wrap_ddp, comm hooks, reduce_metrics
train/config.py       YAML → dataclasses, --set overrides
data/                 dataset + prompt template, samplers, prepare (CPU pipeline)
eval/grader.py        shared grading function (rewards and evaluation)
eval/evaluate.py      greedy GSM8K evaluation of a checkpoint or the base model
eval/check_accuracy.py  grading-vs-difficulty diagnosis of a run
eval/periodic.py      held-out accuracy during training, sharded across ranks
profiling/            timers, resources (psutil), profiler, memory (snapshot + breakdown), logger,
                      async_writer (background log I/O), tb_writer (single-file TensorBoard events)
bench/                allreduce_bench (pure NCCL all-reduce cost, 1 MB to all fp32 gradients)
analysis/             compare_runs, parity, overhead, curves (training curves + accuracy parity),
                      memory_report, profile_report + profile_plots (profiler traces),
                      plots (report figures + summary table)
scripts/slurm/        common.sh, train_{1,2,4}gpu, parity, overhead, eval_1gpu, prep_cpu,
                      opt_variants (O1-O3 timing + all-reduce bench), cpu_sweep (data-prep workers)
```
