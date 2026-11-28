# Scaling GRPO Post-Training of a 0.5B Language Model with PyTorch DDP on V100 GPUs

CSYE7105 High Performance Parallel Machine Learning, final project report (draft)

> **Draft note.** This draft was generated from the project documents (`docs/PROJECT_PLAN.md`, `docs/BOTTLENECK_ANALYSIS.md`, `docs/ARCHITECTURE.md`, `docs/TASKS.csv`, `configs/experiments/baseline_g12.yaml`). The author still has to rewrite it in their own words and check every number against the run directories cited. Results that do not exist yet are marked **[TBD: ...]**. Paths are relative to the repository root, and figure paths are relative to `docs/`. Optimization IDs (O1-O7) follow `docs/BOTTLENECK_ANALYSIS.md` §6, not the older numbering in `docs/PROJECT_PLAN.md` §8.

---

## Abstract

We post-train Qwen2.5-0.5B-Instruct with Group Relative Policy Optimization (GRPO) on grade-school math problems. We scale the same synchronous, on-policy training step from 1 to 2 NVIDIA V100-SXM2 GPUs (3 to 4 if cluster access allows) using plain PyTorch DistributedDataParallel (DDP), NCCL and `torchrun`.

On one GPU, a 12-prompt by 4-rollout step takes 11.8 s. Autoregressive generation takes 70% of that, the policy update 21% and a redundant log-prob pass 8% (`runs/unopt_1gpu_t50`).

Strong scaling to 2 GPUs (same global batch, same 300 steps) gives a 1.26-1.31x speedup, or 63-65% efficiency, at unchanged held-out GSM8K accuracy: 46.9% versus 48.4% [45.8-51.1] on 1 GPU (`runs/base_2gpu`, `runs/fmt0.25_ep1`). Weak scaling reaches 93-97% efficiency (`runs/weak_2gpu`).

Profiling shows that strong scaling is limited by two effects, not by communication:
- **Generation cost.** Generation time is set by the number of decode steps and a fixed per-token overhead, not by batch size, so it barely shrinks when each GPU gets fewer sequences.
- **Stragglers.** The faster GPU waits about 2.7 s inside the gradient all-reduce for the slower GPU to finish generating (`runs/prof_2gpu`).

We trace 43% of generation's GPU time to an fp32 key cache that is re-cast to fp16 on every token, and evaluate three exact or near-exact optimizations. Removing the redundant pass (O1) cuts the 1-GPU step by 6.8%. Results for the fp16 key cache (O2), the generation attention backend (O3) and the optimized multi-GPU runs are **[TBD: opt_variants and final runs]**.

---

## 1. Introduction and goal

Reinforcement learning from verifiable rewards has become a standard post-training step for reasoning in language models. GRPO [1] removes PPO's value network [2]: it samples several answers per prompt and uses their reward spread as the baseline. Each training step has two very different parts:
- **Generation,** which decodes one token at a time and is latency-bound.
- **The update,** which runs batched forward and backward passes and is compute-bound.

This makes GRPO an interesting data-parallel workload. Only one of the two parts behaves like ordinary supervised training.

**Goal.** Measure how well GRPO scales from 1 to N GPUs with data parallelism, find what limits the scaling, and test targeted optimizations. The course grades speedup, parallel efficiency, communication and synchronization overhead, resource use and bottleneck analysis. Accuracy only has to stay comparable across GPU counts.

**Contributions.**
1. A modular port of a working single-file GRPO trainer. It runs unchanged with `python -m train.train` (1 GPU, no DDP wrapper) and with `torchrun --nproc_per_node=N` (DDP), and it accounts for every second of each iteration.
2. A 1-GPU bottleneck analysis using CUDA-synchronized phase timers and the torch profiler, including a root cause for the largest kernel category (dtype casts).
3. Strong and weak scaling at 2 GPUs, with a straggler analysis from per-rank traces.
4. Before/after measurements of optimizations that change how the step runs but not what it computes.

---

## 2. Background

### 2.1 GRPO in one page

For each prompt q, the policy samples K = 4 responses. Each response gets a scalar reward (here: 2.0 for a correct final answer, plus 0.25 for following the `<reasoning>...</reasoning><answer>...</answer>` format). The advantage of response i is its reward standardized within its group:

    A_i = (r_i - mean(r)) / std(r)

Groups where all K rewards are equal get zero advantage and give no learning signal. The per-token loss is PPO's clipped surrogate,

    L = - mean_responses( mean_tokens( min(rho * A, clip(rho, 1-eps, 1+eps) * A) ) ),   rho = exp(logp_new - logp_old)

with an optional KL penalty to a frozen reference model. In this study the KL penalty is turned off (Section 4.4).

One GRPO step = prep (tokenize prompts) → **rollout** (generate K responses per prompt) → **old_logprobs** (no-grad forward) → **reward** (decode and grade on the CPU) → **update** (forward, backward, optimizer step).

Two properties matter for parallelism:
- **Advantages are local to a group.** If all K rollouts of a prompt stay on the same GPU, advantages need no communication.
- **The update is ordinary data-parallel training,** with one gradient all-reduce per optimizer step.

### 2.2 Data parallelism with DDP

DDP [3] keeps a full model replica on every GPU. Each replica processes a disjoint shard of the batch. During backward, DDP groups gradients into buckets (25 MB by default) and starts an NCCL all-reduce for each bucket as soon as it is ready, overlapping communication with the rest of the backward pass. After the all-reduce, every replica holds the same averaged gradient, so the optimizer steps keep the replicas identical without further communication.

Here the gradient is 494M fp32 values, about 1.98 GB per optimizer step. With micro-batching, all but the last micro-batch run under `no_sync()`, so there is still exactly one all-reduce per step.

### 2.3 Strong scaling, weak scaling, Amdahl

- **Strong scaling:** fixed total work (global batch), more GPUs. Speedup S_N = T_1 / T_N, efficiency E_N = S_N / N.
- **Weak scaling:** fixed work per GPU. Efficiency = throughput_N / (N × throughput_1).
- **Amdahl's law** [9]: if a fraction s of the 1-GPU time does not parallelize, then S_N ≤ 1 / (s + (1 - s)/N).
- **Karp-Flatt metric** [11]: e = (1/S_N - 1/N) / (1 - 1/N). This is the serial fraction implied by a measured speedup, and we use it to read the measurements.

Gustafson's law [10] gives the weak-scaling view: if the parallel work grows with N, the serial part matters less.

---

## 3. System design

### 3.1 Collocated, synchronous, on-policy

Each GPU runs one process holding the policy (fp32 master weights), its AdamW state and a GradScaler. Every step, each rank runs the whole pipeline (generate, score, train) for its own prompts, using **the same model instance** for generation and training. As a result:
- There is no separate inference engine, so weights never move between processes.
- There is no rollout queue, and no rollout comes from a stale policy.
- The only traffic between GPUs is the DDP gradient all-reduce and one small metric reduction per step (`docs/ARCHITECTURE.md` §1, §6).

| RL systems strategy | Used | Why |
|---|---|---|
| Collocation (same model generates and trains) | Yes | A 0.5B policy fits easily on every GPU; no weight transfer |
| Disaggregated generation GPUs | No | With 1-4 GPUs, dedicating some to generation would starve training |
| Asynchronous rollouts | No | It would make rollouts slightly off-policy and change the algorithm |

The measured phase times give an upper bound for asynchrony. The **async ceiling** is `t_step / max(t_rollout, t_step - t_rollout)`, the speedup if generation and training overlapped perfectly: 1.43x on 1 GPU (`runs/unopt_1gpu_t50`).

### 3.2 Why not vLLM, FSDP, DeepSpeed or TRL

The course project restricts the stack to `torch.distributed`, DDP, NCCL, `torchrun` and Hugging Face `transformers`, so that the parallelism is implemented and measured directly rather than hidden inside a framework.

FSDP/ZeRO would be pointless at this size. Weights plus AdamW state are 5.9 GB of a 32 GB GPU (Section 6.6), so nothing needs sharding, and sharding would add communication.

An optimized inference engine such as vLLM would make generation much faster. It would also need a weight broadcast every step, and it would hide the generation bottleneck this study sets out to analyze.

### 3.3 Precision on V100

The V100 (compute capability 7.0) has no bf16 support. We use:
- fp16 autocast for forward passes, with fp32 master weights;
- `torch.amp.GradScaler("cuda", init_scale=1024)` (the default 65536 caused 6 skipped updates in the first 2 steps, `docs/PROJECT_PLAN.md` §12);
- log-probs computed in fp32.

An fp32 mode exists for comparison. In an early configuration, fp16 sped up the update about 2.5x but not generation (11.6 vs 17.9 s/step, `docs/PROJECT_PLAN.md` §12).

### 3.4 Code structure

The modules are `train/` (step, rollout, loss, advantages, distributed), `profiling/` (timers, async logger, profiler), `eval/`, `data/`, `analysis/` and `bench/`. Pure logic (masks, rewards, advantages, loss, schedule, metric reduction) is unit-tested on the CPU. The DDP path is tested with two gloo ranks (`tests/test_step_cpu.py`). Every optimization is a config flag that is off by default, so one code version runs both the unoptimized and the optimized pipeline. A walkthrough of the pipeline is in `docs/PIPELINE_GUIDE.md`.

---

## 4. Experimental environment

### 4.1 Hardware

| Item | Value |
|---|---|
| Cluster | Northeastern Explorer (Slurm) |
| GPU | NVIDIA Tesla V100-SXM2-32GB (sm_70, no bf16); PyTorch reports 34.1 GB (decimal) |
| GPU interconnect | NVLink (NV2 between GPU pairs, verified with `nvidia-smi topo -m` on d1002); nodes `d10xx` have 4 GPUs (d1013, d1022 have 3) |
| Host CPU | **[TBD: CPU model and cores of the d10xx nodes, from `runs/<run>/job_env.txt`]** |
| CPUs per job | 4 (1 GPU), 8 (2 GPUs), 16 (4 GPUs, planned); OpenMP threads = CPUs / ranks |
| Storage | All writable paths (`/courses`, `/home`, `/scratch`, `/projects`) are NFS on VAST |

| Partition | GPUs per job | Max time | Used for |
|---|---|---|---|
| `gpu` | 1 | 8 h | 1-GPU runs |
| `gpu-short` | 2 (verified) | 2 h | 1- and 2-GPU runs (all results so far) |
| `multigpu` | up to 8 | 24 h | 3-4 GPU runs; access pending **[TBD: approved or not]** |
| `short` | CPU only | – | Data preparation, CPU sweep, trace analysis |

All scaling runs use V100-SXM2 nodes, and each multi-GPU run stays on a single node.

### 4.2 Software

| Component | Version |
|---|---|
| Python | 3.12 |
| PyTorch | 2.14.1, CUDA 12.6 build (2.15 dropped Volta) |
| NCCL | **[TBD: from `config.json` env block]** |
| transformers | **[TBD: Explorer version from `config.json`]** (the CPU diagnosis in §6.2 used 5.24.1) |
| Other | datasets, math-verify, pandas, pyarrow, pyyaml, matplotlib, psutil, pytest |

### 4.3 Model and data

- **Model:** Qwen2.5-0.5B-Instruct [4]. 494M parameters, 24 layers, 2 KV heads (14 query heads), a 152k-token vocabulary.
- **Training prompts:** `nvidia/OpenMathInstruct-2` [6], split `train_5M`, filtered to GSM8K-level sources. 5,000,000 rows become 81,045 unique problems (73,619 augmented_gsm8k + 7,426 gsm8k), all with a verifiable answer (`data/processed/omi2_gsm8k_level_stats.json`, job 11919685).
- **Held-out evaluation:** GSM8K test [5], 1,319 problems, greedy decoding, same grader as the reward. During training: the first 200 problems every 25 steps; after the last step, all 1,319. The base model scores 15.2% on all 1,319 (`runs/eval_11923333`) and 14.5% on the 200-problem subset at step 0.

### 4.4 Training settings (`configs/experiments/baseline_g12.yaml`)

| Setting | Value | Note |
|---|---|---|
| Global batch | 12 prompts × K = 4 rollouts = 48 responses per step | 12/N prompts per GPU (12, 6, 4, 3 for N = 1-4) |
| Max new tokens | 256 | temperature 1.0, top-p 0.9, top-k off |
| PPO epochs | 1 | on-policy: ratio = 1, the clip never activates |
| KL coefficient | 0, no reference model | approved deviation (Nov 19), as in DAPO [12] and Open-Reasoner-Zero [13] |
| Format reward weight | 0.25 (correct answer = 2.0) | approved deviation (Nov 20) |
| Optimizer | AdamW, lr 2e-6, cosine to 2e-7, 30 warm-up steps, weight decay 0.1, grad clip 0.1 | lr approved Nov 20 after the pilots |
| Micro-batch | 4 sequences (gradient accumulation, `no_sync`) | 12 micro-batches on 1 GPU, 6 on 2 |
| Steps | 300 (3,600 prompts) | 50-step runs for optimization timing |
| Precision | fp16 autocast, fp32 master weights, GradScaler init 1024 | |
| Seed | 42 (second 1-GPU seed: 43) | |

The deviations from the reference algorithm (no KL, 1 epoch, format weight 0.25, lower lr) were chosen on one GPU after pilot runs collapsed (Section 6.8). They are used identically on every GPU count, so they do not affect the scaling comparison.

---

## 5. Methodology

### 5.1 Measurement discipline

- Each phase timer calls `torch.cuda.synchronize()` on entry and exit and reads `time.perf_counter()` (`profiling/timers.py`).
- The first 2 steps (warm-up) are excluded from averages.
- No `.item()` or logging inside timed regions beyond what the reference does, and one cross-rank metric reduction per step (one vector, a SUM and a MAX all-reduce), after the step timer stops.
- **End-to-end accounting:** data wait + step + log + checkpoint + eval + residual = wall time, with the residual required to stay under 2%. This rule caught the logging bottleneck B1 (Section 6.1).
- **The torch profiler never runs during timing runs.** It inflates CPU-heavy phases: rollout takes 8.3 s without it and 13.4 s with it (`runs/prof_1gpu`). Profiles are used only to see what the GPU does.
- **Instrumentation overhead** (standard vs minimal timers): −1.5% paired over 6 of 28 steps, below the ~2% run-to-run noise (`runs/overhead_1gpu_{minimal,standard}_11917371`).
- Optimization timing: 50-step runs, steps 3-50, eval off, profiler off, compared against `runs/unopt_1gpu_t50`. The O2/O3 variants run back to back on the same GPU with an O1 control, so node-to-node noise cancels (`scripts/slurm/opt_variants.sbatch`).

### 5.2 Metrics

| Metric | Definition |
|---|---|
| Step time T_N | Mean `t_step` over steps 3+ (max over ranks) |
| Speedup, efficiency | S_N = T_1 / T_N, E_N = S_N / N; T_1 from the 1-GPU runs (two seeds give a range) |
| Weak-scaling efficiency | (prompts/s at N) / (N × prompts/s at 1) |
| Phase time | Per-phase synchronized time; under DDP each phase reports the slowest rank, so shares can add up to more than 100% |
| Rollout imbalance | max_rank(t_rollout) / mean_rank(t_rollout); 1.0 = balanced |
| Decode metrics | decode steps per rollout (longest response), ms per decode step, slot efficiency = useful decode slots / all slots |
| GPU busy | Kernel time / phase wall time, from the profiler |
| Communication fraction | NCCL kernel time / step time (profiler); pure transfer cost from `bench/allreduce_bench.py` |
| Async ceiling | t_step / max(t_rollout, t_step − t_rollout) |
| Memory | Peak allocated and allocator-reserved per phase (`analysis/memory_report.py`) |

### 5.3 Accuracy parity rule

More GPUs process the same global batch with the same steps and schedule. They should change wall-clock time, not what is learned. A multi-GPU run passes if its final full-test accuracy lies inside the 1-GPU 95% interval. A run that does *better* than that interval is also flagged, because it would mean the setup differs (`analysis/curves.py`). Run-to-run noise is measured with a second 1-GPU seed.

---

## 6. Results and analysis

### 6.1 Baseline profile on 1 GPU

**Bottlenecks found while building the baseline.**
- **B1, logging I/O on NFS.** In the first calibration run, the step took 19.7 s but the iteration took 109 s, with 81.9% spent in logging (`runs/cal_g12_m4`). TensorBoard's file layer opened and closed the event file for every scalar, about 90 times per step at roughly 1 s each on NFS. A single-file writer, then a background writer thread, brought logging to 0.0% and the residual to 0.1% of a 19.2 s iteration (`runs/pilot_lr3e-6`). The lesson: a bottleneck outside the timed step can dominate wall time, and only end-to-end accounting finds it.
- **B2, four PPO epochs.** The update was 51-53% of an 18.6-19.7 s step (`runs/cal_g12_m4`). Moving to 1 epoch (an approved algorithm change, part of the baseline) brought the step to 11.5 s (`runs/fmt0.25_ep1`).

**Where the time goes** (`runs/unopt_1gpu_t50`, steps 3-50, no profiler; GPU busy from `runs/prof_1gpu`):

| Phase | Time | Share | GPU busy | Notes |
|---|---|---|---|---|
| Rollout (generation) | 8.27 s | 70% | ~90% | 253 decode steps × 32.7 ms |
| Update (fwd + bwd + AdamW) | 2.48 s | 21% | 94% | 12 micro-batches of 4 sequences |
| old_logprobs (no-grad forward) | 0.94 s | 8% | 95% | redundant with 1 epoch (O1) |
| Reward (CPU decode + grade) | ~0.1 s | 1% | – | |
| Data, logging, checkpoint | ~0 | 0.0% | – | data wait 0.00%, residual 0.1% |
| **Step** | **11.8 s** | | | rollout 782 tok/s, train 7,196 tok/s |

The 300-step baselines agree: 11.5 s (`runs/fmt0.25_ep1`) and 12.0 s (`runs/base_1gpu_s43`).

![Fig. A: GPU busy vs idle per phase, 1 GPU](figures/prof_1gpu_rank0_gpu_busy_by_phase.png)
*Fig. A (`runs/prof_1gpu`, one profiled step). Rollout spends 7.6 s of GPU kernel time in 13.44 s of profiled wall time. Without the profiler, the rollout takes 8.27 s, so the GPU is about 90% busy. old_logprobs and update are 94-95% busy.*

**Generation is decode-step-bound, not batch-bound.**
- **The longest answer sets the length.** All 48 sequences decode until the longest one finishes: 253 decode steps against a mean response length of 135 tokens, so only 53% of decode slots do useful work.
- **Each token step is about 15-30 times slower than the hardware floor.** It should need about 1-2 ms of real GPU work (reading about 1 GB of fp16 weights, about 47 GFLOP for 48 sequences). It takes about 30 ms of kernel time, spread over about 1,470 kernels with a median duration of 4 µs (mean 20 µs), plus about 2 CPU-GPU synchronizations per token. The CPU main thread is 99% busy launching kernels (`runs/prof_1gpu`, `runs/unopt_1gpu_t50`).
- **An early hypothesis was wrong.** We first assumed the GPU mostly sat idle waiting for Python. The profile shows it is mostly busy, but doing a lot of inefficient work per token.

![Fig. B: GPU time by kernel type](figures/prof_1gpu_rank0_kernel_time_by_type.png)
*Fig. B (`runs/prof_1gpu`). Of rollout's 7.53 s of GPU work per step, fp32→fp16 casts take about 3.25 s (43%). That is more than the matrix multiplications (about 1.05 s) and attention (about 1.35 s) together. Top-p sampling over the 152k vocabulary (sort, scan, elementwise ops) takes about 1.35 s.*

![Fig. C: kernel durations per phase](figures/prof_1gpu_rank0_kernel_durations.png)
*Fig. C. Rollout runs about 372k kernels per step with a median of 4 µs, comparable to the cost of launching a kernel. old_logprobs and update kernels have a median of 16 µs.*

![Fig. D: one training step on the GPU](figures/prof_1gpu_rank0_step_timeline.png)
*Fig. D. During decoding, GPU busy rises from about 45% to about 65% as the context grows. Attention work grows with the context, while the per-token launch cost stays constant, so the early tokens are the most overhead-bound. Memory: about 7.5 GB during rollout, a 12-step sawtooth in old_logprobs and 12 activation peaks of about 16.3 GB in the update.*

**CPU side.** DataLoader workers are about 0% busy, data wait is 0.00% and host memory is 4.3 GB. The GPU is never data-starved. Generation is limited by one Python thread launching kernels, so adding CPU cores is not expected to help training (`runs/unopt_1gpu_t50`).

### 6.2 1-GPU optimizations: unoptimized vs optimized

Rules: each optimization changes how a step runs, never what it computes. It is a config flag, off by default, with a CPU equivalence test, and it is timed with a 50-step run.

**Diagnosis of the cast time (H1).** A CPU experiment on a tiny Qwen2 model under fp16 autocast counted every fp32→fp16 conversion (`tests/test_gen_options.py::test_default_cache_keys_are_fp32_under_autocast`).
- **Weights are not the cause.** Autocast's weight cache works inside `generate()`, so each weight is cast once per rollout, not once per token.
- **The cause is the key cache.** Qwen2's rotary embedding [14] multiplies fp16 keys by fp32 cos/sin, so the keys come out in fp32 and the KV cache stores them in fp32 (values stay fp16). On every token, in every layer, attention re-casts the **whole** key cache to fp16. With left-padded batches, transformers first repeats the 2 KV heads to 14, so the cast runs on a tensor 7x larger.
- **This matches the timeline.** The cast cost grows with sequence length, which fits the rising busy percentage in Fig. D.

| ID | Bottleneck | Change | Exact? | 1-GPU step (50 steps) | Change vs unoptimized | Source |
|---|---|---|---|---|---|---|
| – | (unoptimized) | – | – | 11.8 s | – | `runs/unopt_1gpu_t50` |
| O1 | redundant old_logprobs (8%) | old log-probs come from the update's first forward (`parallel.reuse_epoch0_logprobs`) | yes (identical loss, grad norm, parameters) | 11.0 s | −6.8% | `runs/o1_1gpu_t50` |
| O1 (same-node control) | | | | **[TBD: opt_ctrl step]** | | `runs/opt_ctrl_t50_<tag>` |
| O1+O2 | fp32 key cache re-cast every token | cache stores fp16 keys (`parallel.fp16_kv_cache`) | yes, bit-exact on CPU | **[TBD: opt_o2 step]** | **[TBD]** | `runs/opt_o2_t50_<tag>` |
| O1+O3 | attention kernel for 1-token queries | math SDPA backend during generation only (`parallel.generate_sdpa=math`) | up to rounding | **[TBD: opt_o3 step]** | **[TBD]** | `runs/opt_o3_t50_<tag>` |
| O1+O2+O3 | both | both | | **[TBD: opt_o2o3 step]** | **[TBD]** | `runs/opt_o2o3_t50_<tag>` |
| O4 | allocator fragmentation | `expandable_segments:True` | yes | not attempted | – | – |

O1 details (`runs/o1_1gpu_t50`): old_logprobs goes from 8% to 0%. The update grows from 2.5 to 2.7 s (+9%), because the entropy diagnostic is now an extra log-softmax inside the update. Rollout is unchanged (8.3 vs 8.1 s), peak memory goes from 17.7 to 17.6 GB, and reward, format and accuracy are within noise.

Kept optimizations (`configs/experiments/optimized_g12.yaml`): **[TBD: final flag set]**.

| Metric | Unoptimized | Optimized | Source |
|---|---|---|---|
| Step time (1 GPU) | 11.8 s | **[TBD: opt_1gpu step time]** | `runs/unopt_1gpu_t50`, **[TBD: run dir]** |
| Rollout time / ms per decode step | 8.27 s / 32.7 ms | **[TBD]** | |
| Rollout share of step | 70% | **[TBD]** | |
| Async ceiling | 1.43x | **[TBD]** | |
| 300-step training time | 57.8 min | **[TBD: opt_1gpu training time]** | `runs/fmt0.25_ep1` |

![Fig. 2: seconds per step by phase](figures/report/fig2_phase_breakdown.png)
*Fig. 2 **[TBD: generated by analysis/plots.py]**. Stacked seconds per step by phase for each configuration (1 and 2 GPUs, strong and weak, unoptimized and optimized).*

### 6.3 Multi-GPU strong and weak scaling

**Unoptimized pipeline** (`docs/BOTTLENECK_ANALYSIS.md` §5):

| Run | GPUs | Prompts/step (per GPU) | Step | Training time | Speedup / efficiency | Full-test accuracy |
|---|---|---|---|---|---|---|
| `runs/fmt0.25_ep1` | 1 | 12 (12) | 11.5 s | 57.8 min | 1.00 | 48.4% [45.8-51.1] |
| `runs/base_1gpu_s43` | 1 | 12 (12) | 12.0 s | 60.1 min | (seed 43) | 45.9% [43.3-48.6] |
| `runs/base_2gpu` (strong) | 2 | 12 (6) | 9.2 s | 45.9 min | 1.26-1.31x / 63-65% | 46.9% [44.2-49.6] |
| `runs/weak_2gpu` (weak, 50 steps) | 2 | 24 (12) | 12.4 s | – | 1.94 vs 1.00-1.04 prompts/s → 93-97% | n/a (different batch) |

Speedup ranges use both 1-GPU seeds as T_1, which differ by about 4% in step time.

**Why strong scaling stops at about 1.3x.**
- **Generation barely shrinks with fewer sequences.** The slowest rank's rollout is about 7.5 s with 24 sequences per GPU, against about 8.0 s with 48 on one GPU. Rollout throughput summed over GPUs moves only from 811 to 851 tok/s (`runs/base_2gpu`, `runs/fmt0.25_ep1`). Generation time is roughly decode steps × per-token overhead, and neither depends much on batch size. The per-GPU rollout GPU work does drop from 7.53 s (48 sequences) to 4.84 s (24 sequences), but wall time does not follow, because it is set by launch overhead (`runs/prof_1gpu`, `runs/prof_2gpu`).
- **Amdahl.** With about 70% of the 1-GPU step in a phase that does not scale, the bound at 2 GPUs is 1/(0.70 + 0.30/2) ≈ 1.18x. We measured slightly more (1.26x) because generation did shrink a little. The Karp-Flatt serial fraction from the measured speedup is e = (1/S − 1/2)/(1/2) ≈ 0.53-0.59 (for S = 1.31 and 1.26). It is lower than 0.70 because generation partly scales, and it includes the straggler wait (Section 6.5).
- **Model.** Let G be generation and U the rest. T(1) = G + U and T(2) ≈ 0.93·G + U/2. This predicts 9.5 s at 2 GPUs (measured 9.2 s) and about 8.7 s at 4 GPUs: about 1.3x, or about 33% efficiency.

**Why weak scaling works.** Each GPU keeps a full 48-sequence batch, so generation's fixed per-token cost is spread over twice as many prompts per step. Rollout throughput rises 1.68x (1,366 vs 811 tok/s) and train throughput from 7,369 to 11,168 tok/s. The step grows from 11.5-12.0 s to 12.4 s. Most of that comes from rollout (8.8 vs about 8.0 s, slowest of 2 ranks) and from the update (3.4 vs 2.4 s, one 2 GB all-reduce plus the rank wait) (`runs/weak_2gpu`).

**Before vs after optimization:**

| Configuration | Unoptimized | Optimized |
|---|---|---|
| 1 GPU step (300 steps) | 11.5-12.0 s | **[TBD: opt_1gpu step]** |
| 2 GPU strong step | 9.2 s | **[TBD: opt_2gpu step time]** |
| 2 GPU strong speedup / efficiency | 1.26-1.31x / 63-65% | **[TBD: opt_2gpu speedup / efficiency]** |
| 2 GPU weak efficiency | 93-97% | **[TBD: opt_weak_2gpu efficiency]** |
| 3 GPU strong speedup / efficiency | **[TBD: multigpu]** | **[TBD: multigpu]** |
| 4 GPU strong speedup / efficiency | **[TBD: multigpu]** (model predicts ~1.3x, ~33%) | **[TBD: multigpu]** |
| 3-4 GPU weak efficiency | **[TBD: multigpu]** | **[TBD: multigpu]** |

![Fig. 1: speedup and efficiency vs GPUs](figures/report/fig1_scaling.png)
*Fig. 1 **[TBD: generated by analysis/plots.py]**. Speedup and parallel efficiency against GPU count, for strong and weak scaling, unoptimized and optimized.*

### 6.4 Communication

Per optimizer step, each GPU all-reduces about 1.98 GB of fp32 gradients over NVLink (one sync per step with 1 PPO epoch and `no_sync` micro-batching). In a ring all-reduce, each GPU sends and receives 2(N−1)/N times that volume: 1x at N = 2, 1.5x at N = 4. The metric reduction is about 50 float64 values per step, which is negligible.

**What the trace shows** (`runs/prof_2gpu`). Rank 0 spends about 2.7 s of its 4.00 s update inside the NCCL all-reduce kernel. Rank 1, which arrives last, finishes its whole update, including the all-reduce, in 1.42 s. So most of rank 0's NCCL time is **waiting**, not transferring data. NCCL kernels spin while they wait, so the profiler counts this as "GPU busy". The pure transfer cost is bounded above by rank 1's update time.

**Pure transfer cost** (`bench/allreduce_bench.py`, 2 GPUs, NVLink, 1 MB to 1.98 GB, fp32 and fp16; reported as bus bandwidth, NCCL's convention [7]):

| Message | dtype | Time | Bus bandwidth |
|---|---|---|---|
| 25 MB (one DDP bucket) | fp32 | **[TBD: allreduce_2gpu]** | **[TBD]** |
| 1.98 GB (all gradients) | fp32 | **[TBD: allreduce_2gpu]** | **[TBD]** |
| 0.99 GB (fp16-compressed gradients) | fp16 | **[TBD: allreduce_2gpu]** | **[TBD]** |

Source: `runs/allreduce_2gpu_<tag>.json` **[TBD: tag]**.

Communication fraction of the step: **[TBD: NCCL time per rank from `runs/prof_2gpu/profiler_nccl_rank*.json` and bench time / 9.2 s]**.

Bucket-size tuning (P4: 5/25/100 MB) and fp16 gradient compression (P5) are implemented as config switches. They were not run, because communication is not the bottleneck on NVLink (`docs/TASKS.csv` M7.4, M7.5). **[TBD: run them or leave as future work.]**

![Fig. 4: all-reduce bus bandwidth vs message size](figures/report/fig4_allreduce.png)
*Fig. 4 **[TBD: generated by analysis/plots.py]**. All-reduce bus bandwidth against message size on 2 NVLink-connected V100s, with the 25 MB bucket and the 1.98 GB full gradient marked.*

### 6.5 Stragglers and load imbalance

Each rank generates for its own prompts, and generation length is set by the longest sampled answer. The ranks therefore finish rollout at different times. The first gradient all-reduce acts as a barrier, so the faster rank waits there.

| | rank 0 | rank 1 | Source |
|---|---|---|---|
| Rollout (profiled wall) | 13.30 s, 37% busy | **15.83 s**, 32% busy | `runs/prof_2gpu` |
| old_logprobs | 0.47 s | 0.52 s | |
| Update | **4.00 s**, ~2.7 s of it in the NCCL all-reduce | 1.42 s | |

- **The wait lands in the update's all-reduce,** not in old_logprobs as first suspected. This is the straggler signature: a long NCCL kernel on the faster rank (`docs/TASKS.csv` M4.7).
- **In the timing run,** the rollout imbalance is 1.11: the slower GPU generates 11% longer than the mean (`runs/base_2gpu`). With 2 ranks and a slowest-rank rollout of about 7.5 s, this implies a mean of about 6.8 s, so the faster rank idles about 1.5 s per step. That is about 16% of the 9.2 s step, which matches the phase shares adding up to 116%. (This is derived arithmetic. **[TBD: verify with per-rank straggler idle from metrics.jsonl]**)
- **The imbalance should grow with N,** because each step waits for the slowest of N independent rollouts: **[TBD: imbalance at 3-4 GPUs]**.

Length-aware prompt assignment (S2/O6) could reduce the imbalance, but it is not implemented. Note that the imbalance comes mostly from sampled response length, which is not known before generation, so balancing by prompt length can only remove part of it.

![Fig. 5: rollout imbalance and per-GPU idle vs GPUs](figures/report/fig5_imbalance.png)
*Fig. 5 **[TBD: generated by analysis/plots.py]**. Rollout imbalance (max/mean) and per-GPU idle time against GPU count.*

![Fig. E: 2 GPUs, rank 0 step timeline](figures/prof_2gpu_rank0_step_timeline.png)
![Fig. F: 2 GPUs, rank 1 step timeline](figures/prof_2gpu_rank1_step_timeline.png)
*Figs. E-F (`runs/prof_2gpu`). Rank 1's rollout runs about 2.5 s longer, and rank 0 waits in the update.*

![Fig. G: 2 GPUs, rank 0, GPU time by kernel type](figures/prof_2gpu_rank0_kernel_time_by_type.png)
*Fig. G. Rank 0's update is dominated by the NCCL kernel, which is waiting time.*

(Also available: `figures/prof_2gpu_rank{0,1}_gpu_busy_by_phase.png` and `figures/prof_2gpu_rank{0,1}_kernel_durations.png`.)

### 6.6 Memory

Source: `analysis/memory_report.py runs/unopt_1gpu_t50`.

| Component | Size | Lifetime |
|---|---|---|
| Policy weights (fp32) | 1.98 GB | whole run |
| AdamW state | 3.95 GB | whole run |
| Gradients | 1.98 GB | update |
| KV cache in generation (48 seq × ~537 positions) | 0.32 GB | rollout |
| Autocast fp16 weight copy | 0.99 GB | each forward |
| Logits, one micro-batch of 4, update (fp16 + fp32 + log-softmax) | 3.26 GB | update |
| Saved activations | ~5.5 GB | update |

| Phase | Peak allocated | Allocator reserved |
|---|---|---|
| Rollout | 8.12 GB | 30.10 GB |
| old_logprobs | 7.73 GB | 30.10 GB |
| Update | **17.72 GB** | **33.12 GB** |

- **Memory is not the limiting resource.** The peak uses 52% of the GPU (17.7 of 34.1 GB). Generation needs only a 0.32 GB KV cache, so larger generation batches would fit easily.
- **The allocator, not the model, fills the GPU.** Reserved memory is 97% of the GPU, so 15.4 GB is held but unused at the peak. Tensor shapes change every step (sequence length, 152k-wide logits, a growing KV cache), so freed blocks often don't fit the next request. This leads to occasional "OOM ... retrying" warnings, each costing a synchronization. They occurred at step 26 of `runs/fmt0.25_ep1`, at steps 58 (rank 0) and 270 (rank 1) of `runs/base_2gpu`, and at step 20 of `runs/base_1gpu_s43`. Freeing the cache after each eval removed the retry that followed the eval. `expandable_segments:True` (O4) is the proposed fix, but it has not been attempted.
- **Logits dominate the update's short-lived memory** because of the 152k vocabulary. Chunked log-probs (P3) would free memory but not save time, so they were deferred.
- **Peak per GPU by run:** 18.3 GB (`runs/fmt0.25_ep1`), 19.4 GB (`runs/base_2gpu`), optimized **[TBD]**.

### 6.7 CPU scaling: data preparation

The rubric asks for performance across numbers of CPUs. The only CPU-parallel stage is offline data preparation (`data/prepare.py`). It loads 5M rows, deduplicates and filters them, and then checks in a process pool (`--workers`) that every answer can be parsed and verified with math-verify.

The single run so far used 32 CPUs (job 11919685) and took 7 min 38 s:

| Stage | Time | Parallel? |
|---|---|---|
| Load (download + generate splits) | 423 s | no (I/O) |
| Filter + dedupe | 3 s | no |
| Verify (81k rows) | 5 s (16.7k rows/s) | yes, `--workers` processes |
| Write parquet | 0.3 s | no |

At 32 workers, the parallel stage is about 1% of the wall time. By Amdahl's law, adding workers can change the total by at most a few seconds. The worker sweep measures how verify throughput itself scales.

Worker sweep (`sbatch scripts/slurm/cpu_sweep.sbatch`, workers 1/2/4/8/16/32, `short` partition, 32 CPUs): **[TBD: verify rows/s and stage times vs workers, `runs/cpu_sweep_<job>`, `docs/TASKS.csv` B2.7]**.

![Fig. 8: data-prep throughput vs CPU workers](figures/report/fig_cpu_scaling.png)
*Fig. 8 **[TBD: generated by analysis/plots.py]**. Verify-stage and whole-job speedup against the number of CPU worker processes, and time per stage.*

For training, the CPU is a single thread that launches GPU kernels (99% busy). DataLoader workers are idle and data wait is 0.00% (`runs/unopt_1gpu_t50`). An optional 2- vs 8-core training test was not run **[TBD: run or drop]**.

### 6.8 Accuracy parity

**Baseline stability.** At the reference settings (4 epochs, lr 1e-5 or 3e-6), the pilot runs went unstable. Entropy blew up once the lr passed about 2-2.5e-6, and the policy then collapsed to short, wrong answers: held-out accuracy fell from 39.5% at step 50 to 5.0% at step 250 for lr 3e-6, and to 1-3% for lr 1e-5 (`runs/pilot_lr3e-6`, `runs/pilot_lr1e-5`). With 1 epoch at lr 2e-6, held-out accuracy rose from 14.5% to 48.4% (format 0.25) or 50.1% (format 0) on the full test set. Format 0.25 kept entropy at 0.3-0.9 throughout, while format 0 let entropy rise late in the run (`runs/fmt0.25_ep1`, `runs/fmt0.0_ep1`).

**Parity across GPU counts:**

| Run | GPUs | Full-test accuracy [95% CI] | Verdict |
|---|---|---|---|
| `runs/fmt0.25_ep1` (seed 42) | 1 | 48.4% [45.8-51.1] | reference |
| `runs/base_1gpu_s43` (seed 43) | 1 | 45.9% [43.3-48.6] | seed spread about 2.5 points |
| `runs/base_2gpu` | 2 | 46.9% [44.2-49.6] | inside the 1-GPU interval: parity |
| optimized, 1 GPU | 1 | **[TBD: opt_1gpu accuracy]** | **[TBD]** |
| optimized, 2 GPUs strong | 2 | **[TBD: opt_2gpu accuracy]** | **[TBD]** |
| 3-4 GPUs | 3-4 | **[TBD: multigpu]** | **[TBD]** |

The 200-problem subset curve of `runs/base_2gpu` matches the 1-GPU curve step by step. Against wall-clock time it shifts left: training takes 45.9 vs 57.8 min, and sharded evaluation takes 8.4 vs 14.3 min.

![Fig. 7a: held-out accuracy vs step](figures/report/accuracy_vs_step.png)
![Fig. 7b: held-out accuracy vs training time](figures/report/accuracy_vs_time.png)
![Fig. 7c: training curves](figures/report/training_curves.png)
*Fig. 7 **[TBD: generated by analysis/plots.py]**. Held-out GSM8K accuracy against step (curves should overlap) and against training time (curves should shift left), plus reward, entropy and response-length curves.*

### 6.9 Summary table

**[TBD: replace with `figures/report/summary_table.md` from analysis/plots.py.]** Known values:

| Config | GPUs | Step (s) | Rollout tok/s | Speedup | Efficiency | Peak mem (GB) | Async ceiling | Accuracy |
|---|---|---|---|---|---|---|---|---|
| unopt 1 GPU (`fmt0.25_ep1`) | 1 | 11.5 | 811 | 1.00 | 100% | 18.3 | **[TBD]** | 48.4% |
| unopt 1 GPU (`unopt_1gpu_t50`, 50 steps) | 1 | 11.8 | 782 | – | – | 17.7 | 1.43x | n/a |
| unopt 2 GPU strong (`base_2gpu`) | 2 | 9.2 | 851 | 1.26-1.31 | 63-65% | 19.4 | **[TBD]** | 46.9% |
| unopt 2 GPU weak (`weak_2gpu`) | 2 | 12.4 | 1,366 | – | 93-97% (weak) | **[TBD]** | **[TBD]** | n/a |
| O1 1 GPU (`o1_1gpu_t50`) | 1 | 11.0 | 772 | – | – | 17.6 | 1.34x | n/a |
| optimized 1 / 2 strong / 2 weak | | **[TBD]** | **[TBD]** | **[TBD]** | **[TBD]** | **[TBD]** | **[TBD]** | **[TBD]** |

---

## 7. Discussion

**Why generation does not scale with data parallelism.** Data parallelism divides the batch, but generation time is not proportional to batch size. It is roughly (decode steps) × (per-token cost):
- The number of decode steps is set by the longest sampled answer (about 253 of 256), whatever the batch size.
- The per-token cost on this stack is dominated by kernel launches and per-token work that does not depend on batch size: about 1,470 kernels with a 4 µs median, plus the fp32 key-cache cast.

Going from 48 to 24 sequences per GPU halves the useful arithmetic, but only shortens the rollout from about 8.0 to 7.5 s. Strong scaling therefore removes the scalable 30% of the step and leaves the 70% that does not scale. Weak scaling, by contrast, uses the spare per-token capacity and stays above 90% efficient. For GRPO on small models, the useful way to add GPUs is to grow the global batch (more prompts per step) rather than to split a fixed one. That is a choice about the algorithm's batch size, not a free speedup.

**The optimization trade-off.** An optimization can shorten the step and still lower the multi-GPU speedup:
- **O1 removes work that already scaled.** It shortens the 1-GPU step by 6.8%, but the simple model predicts the 2-GPU speedup drops from 1.24x to 1.21x.
- **O2, O3 and O5 shrink generation,** the part that does not scale, so they improve both the step time and the speedup. The model predicts 1.36x at 2 GPUs if generation becomes 2x cheaper.

The report should therefore compare absolute time to solution, not only speedup. The optimized pipeline may show a lower speedup while being faster at every GPU count **[TBD: confirm with final runs]**.

**What CUDA graphs (O5) could give.** The per-token cost is mostly launch overhead: about 1,470 short kernels per token, with the CPU main thread 99% busy. A static KV cache plus CUDA graphs (or `torch.compile` with graph capture) would replay each token step as one graph launch. That could cut rollout time several-fold and turn generation into a bandwidth-bound operation (about 1-2 ms per token is the hardware floor estimated above). This would also improve strong scaling, because the remaining rollout time would depend more on batch size. O5 is listed as out of scope in the project plan, needs approval, and may not work on V100 with PyTorch 2.14. It is future work.

**Other future work.**
- Asynchronous or disaggregated rollouts: the async ceiling is 1.43x on 1 GPU, but rollouts would become off-policy.
- Length-aware rank assignment to reduce stragglers.
- Bucket-size and fp16 gradient-compression ablations on PCIe nodes, where communication may matter.
- An optimized inference engine.

**Limitations.**
- **Small scale.** Results cover 1-2 GPUs on a single node with NVLink. 3-4 GPU results depend on `multigpu` access **[TBD]**, and the 4-GPU numbers in this draft are model predictions.
- **Noise.** Timing varies about 4% between 1-GPU runs, which is why speedups are given as ranges.
- **Profiler effects.** The profiler distorts CPU-heavy phases (rollout takes 13.4 vs 8.3 s), so profiled busy percentages for rollout are lower bounds.
- **Approved algorithm deviations.** The study settings (no KL, 1 epoch, format weight 0.25, lr 2e-6) differ from the reference algorithm. They are identical across GPU counts, so they do not bias the scaling comparison, but they change the absolute split between phases. In particular, 1 epoch shrinks the scalable update part.
- **Single-seed parity.** Accuracy parity rests on one seed per multi-GPU configuration and two seeds on 1 GPU.

---

## 8. Conclusion

Data-parallel GRPO with plain DDP works correctly: 2 GPUs reach the same held-out accuracy as 1 GPU (46.9% vs 48.4% [45.8-51.1]). Strong scaling at a fixed 48-response batch is limited to 1.26-1.31x on 2 GPUs. Communication is not the cause. Generation takes 70% of the step, its time is set by decode steps and per-token launch overhead rather than by batch size, and the faster GPU spends seconds per step waiting for the slower one at the gradient all-reduce. Weak scaling is efficient (93-97%).

On one GPU, we removed a redundant pass (−6.8%) and traced the largest GPU cost in generation, 43% of its kernel time, to an fp32 key cache re-cast on every token. **[TBD: one or two sentences on the measured effect of O2/O3 and on the final optimized speedup and efficiency at 2 (and 3-4) GPUs.]**

The broader lesson: for RL post-training of small models, the scaling bottleneck is generation, which is latency-bound. Improving it, not the data-parallel training part, is what improves both absolute speed and parallel efficiency.

---

## References

Please verify all entries (the arXiv IDs were written from memory).

1. Z. Shao et al., "DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models," arXiv:2402.03300, 2024 (introduces GRPO).
2. J. Schulman, F. Wolski, P. Dhariwal, A. Radford, O. Klimov, "Proximal Policy Optimization Algorithms," arXiv:1707.06347, 2017.
3. S. Li et al., "PyTorch Distributed: Experiences on Accelerating Data Parallel Training," Proc. VLDB Endowment 13(12), 2020 (arXiv:2006.15704).
4. Qwen Team, "Qwen2.5 Technical Report," arXiv:2412.15115, 2024.
5. K. Cobbe et al., "Training Verifiers to Solve Math Word Problems," arXiv:2110.14168, 2021 (GSM8K).
6. S. Toshniwal et al., "OpenMathInstruct-2: Accelerating AI for Math with Massive Open-Source Instruction Data," arXiv:2410.01560, 2024.
7. NVIDIA, "NCCL: NVIDIA Collective Communications Library," documentation, and "nccl-tests: Performance" (algorithm vs bus bandwidth), github.com/NVIDIA/nccl-tests.
8. P. Micikevicius et al., "Mixed Precision Training," ICLR 2018 (arXiv:1710.03740).
9. G. M. Amdahl, "Validity of the single processor approach to achieving large scale computing capabilities," AFIPS Spring Joint Computer Conference, 1967.
10. J. L. Gustafson, "Reevaluating Amdahl's Law," Communications of the ACM 31(5), 1988.
11. A. H. Karp, H. P. Flatt, "Measuring Parallel Processor Performance," Communications of the ACM 33(5), 1990.
12. Q. Yu et al., "DAPO: An Open-Source LLM Reinforcement Learning System at Scale," arXiv:2503.14476, 2025.
13. J. Hu et al., "Open-Reasoner-Zero: An Open Source Approach to Scaling Up Reinforcement Learning on the Base Model," arXiv:2503.24290, 2025.
14. J. Su et al., "RoFormer: Enhanced Transformer with Rotary Position Embedding," arXiv:2104.09864, 2021.

---

## Appendix A: Run index

| Run | What it is |
|---|---|
| `runs/cal_g12_m4`, `runs/cal_g12_m8` | Calibration, 20 steps, 4 epochs, micro-batch 4 vs 8 (found B1) |
| `runs/pilot_lr1e-5`, `runs/pilot_lr3e-6` | lr pilots, 4 epochs, 250 steps (instability) |
| `runs/fmt0.0_ep1`, `runs/fmt0.25_ep1` | Reward/epoch ablation; `fmt0.25_ep1` = 1-GPU baseline |
| `runs/base_1gpu_s43` | Baseline, seed 43 |
| `runs/base_2gpu`, `runs/weak_2gpu` | 2-GPU strong and weak scaling |
| `runs/prof_1gpu`, `runs/prof_2gpu` | 8-step profiler traces |
| `runs/unopt_1gpu_t50`, `runs/o1_1gpu_t50` | 50-step timing: unoptimized, O1 |
| `runs/opt_{ctrl,o2,o3,o2o3}_t50_<tag>`, `runs/allreduce_2gpu_<tag>.json` | **[TBD: opt_variants job]** |
| `runs/cpu_sweep_<job>` | **[TBD: CPU worker sweep]** |
| **[TBD]** | Final optimized runs: 1 GPU 300 steps, 2 GPU strong, 2 GPU weak, 3-4 GPU |

## Appendix B: Reproducing

```bash
ENV=/courses/CSYE7105.202710/students/ramkumar.pr/envs/grpo
$ENV/bin/python -m pytest tests -q
$ENV/bin/python -m train.train --config configs/experiments/baseline_g12.yaml                 # 1 GPU
$ENV/bin/torchrun --standalone --nproc_per_node=2 -m train.train --config configs/experiments/baseline_g12.yaml
sbatch scripts/slurm/opt_variants.sbatch                                                        # O1/O2/O3 + all-reduce bench
sbatch scripts/slurm/cpu_sweep.sbatch                                                           # CPU worker sweep
$ENV/bin/python -m analysis.plots --unopt runs/fmt0.25_ep1 runs/base_2gpu --unopt-weak runs/weak_2gpu \
    --opt <optimized runs> --opt-weak <optimized weak run> --allreduce runs/allreduce_2gpu_<job>.json \
    --cpu-sweep runs/cpu_sweep_<job> --out docs/figures/report
$ENV/bin/python -m analysis.compare_runs runs/<a> runs/<b>
```
