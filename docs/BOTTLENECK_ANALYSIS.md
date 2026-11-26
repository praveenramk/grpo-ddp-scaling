# Bottleneck analysis: GRPO on V100

A living log of every performance bottleneck found in the training pipeline: what was measured, why it happens, how it is being fixed, and the result. It complements:
- `docs/Bottleneck_Plan.md`: the process (timeline, tools, protocol);
- `docs/TASKS.csv`: status tracking (block B2);
- `docs/ARCHITECTURE.md`: how the pipeline works.

**Status legend:** ✅ fixed · 🔍 verifying the cause · 🛠️ fix in progress · 💡 proposed · ⛔ dropped

Last updated: Nov 26, 2026.

---

## 1. Setup and how we measure

**Environment.**

| Item | Value |
|---|---|
| Cluster | Northeastern Explorer (Slurm), `gpu` / `gpu-short` partitions |
| GPU | NVIDIA Tesla V100-SXM2-32GB (sm_70, no bf16); NVLink (NV2) between GPU pairs on `d10xx` nodes |
| Software | PyTorch 2.14.1 + CUDA 12.6, Hugging Face `transformers`, plain DDP + NCCL |
| Model | Qwen2.5-0.5B-Instruct (494M parameters, 24 layers, 152k-token vocabulary) |
| Storage | Every writable path (`/courses`, `/home`, `/scratch`, `/projects`) is NFS on VAST |

**Pipeline under study.** `configs/experiments/baseline_g12.yaml`:
- **Batch:** 12 prompts × 4 rollouts = 48 sequences per step, up to 256 new tokens each.
- **Update:** 1 update per batch, micro-batches of 4 sequences.
- **Precision:** fp16 autocast with fp32 master weights.
- **Algorithm:** no KL, lr 2e-6, 300 steps.

**Measurement rules** (also in `profiling/timers.py`):
- Every phase timer calls `torch.cuda.synchronize()` on entry and exit, and reads `time.perf_counter()`.
- The first 2 steps (warm-up) are excluded from averages.
- No `.item()` or logging inside timed regions, apart from the one per update the reference also does.
- Every iteration is accounted for: data + step + log + checkpoint + eval + residual. The residual must stay under 2%.
- **The torch profiler never runs in a timing run.** It slows CPU-heavy phases a lot: rollout takes 8.3 s without it and 13.4 s with it. Times come from unprofiled runs; profiles are used only to see what the GPU does.

**Tools:**
- `analysis/compare_runs.py`: side-by-side summaries, speedup and efficiency.
- `analysis/profile_report.py`: per-phase GPU busy time, kernels, launches, syncs and NCCL time from a trace.
- `analysis/profile_plots.py`: the profiler figures in §3 and §5 (four PNGs per trace).
- `analysis/memory_report.py`: memory breakdown.
- `analysis/curves.py`: accuracy curves and the parity check.

---

## 2. Bottlenecks already fixed (found while building the baseline)

### B1 ✅ Logging I/O on network storage: 82% of every iteration
- **Symptom.** In the first calibration run (`cal_g12_m4`) the training step took 19.7 s but each iteration took 109 s, with "log 81.9%". The time accounting caught it; the step timer alone would not have.
- **Cause.** Without TensorFlow installed, TensorBoard's file layer opens and closes the event file for *every scalar*. That is ~90 open/close pairs per step, and each one costs about 1 s on NFS.
- **Fix 1.** `profiling/tb_writer.py`: one open file, one record per step. Log time fell from 89 s to 9.5 s per step (`cal_g12_m8`: still 29.7%; the remaining per-step file opens and flushes are also slow on NFS).
- **Fix 2.** `profiling/async_writer.py`: all log I/O moves to a background thread with files kept open, plus lean logging (`run.log: essential`). Result: log 0.0% and residual 0.1% of a 19.16 s iteration (`pilot_lr3e-6`).
- **Lesson for the report.** End-to-end time accounting matters. A bottleneck outside the timed step can dominate wall time.

### B2 ✅ Update phase with 4 PPO epochs: 51–53% of the step *(an approved algorithm change, not a pure optimization)*
- **Symptom.** With the reference's 4 PPO epochs, the update was about half of an 18.6–19.7 s step. The pilots also showed entropy blow-ups and collapse once lr passed ~2–2.5e-6 (`pilot_lr*`).
- **Change (approved Nov 20).** 1 update per batch (`ppo_epochs: 1`), format reward 0.25, lr 2e-6. Step time fell from 18.6 s to 11.5 s, and held-out accuracy rose from 14.5% to 48.4% instead of collapsing.
- **Note.** This is part of the baseline, not of the "optimized" pipeline. It changes what is computed.

### B3 🛠️ Allocator fragmentation and out-of-memory retries
- **Symptom.** "memory allocation failed with OOM … retrying" warnings in most long runs:
  - `fmt0.25_ep1` at step 26;
  - `base_2gpu` at step 58 (rank 0) and step 270 (rank 1);
  - `base_1gpu_s43` at step 20.
- **Measured** (`unopt_1gpu_t50`, `memory_report`): peak allocated 17.7 GB of 34.1 (52%), but the allocator reserved 33.1 GB (97%). So 15.4 GB is held but unused at the peak, and only 1.0 GB of the GPU is never touched.
- **Cause.** Tensor sizes change every step (sequence length, 152k-wide logits, a growing KV cache), so freed blocks often don't fit the next request. The allocator keeps asking the GPU for more until it runs out, then frees its cache and retries. Each retry costs a sync and slows that step.
- **Partial fix (done).** `torch.cuda.empty_cache()` after each held-out eval (`eval/periodic.py`), counted as eval time. That removed the retry right after the eval, but not the others.
- **Proposed fix.** `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` in the Slurm script. Memory regions grow instead of new fixed-size ones being allocated, and the math is unchanged. Expect reserved memory close to 17.7 GB, no retries and steadier step times. It also makes micro-batch 8 feasible (see O4).

---

## 3. The unoptimized pipeline on 1 GPU: where the time goes

**Source:** `unopt_1gpu_t50`, steps 3–50, no profiler. Unless noted, numbers match the 300-step baselines `fmt0.25_ep1` and `base_1gpu_s43` (11.5–12.0 s per step).

| Part of a step | Time | Share | GPU busy* | Notes |
|---|---|---|---|---|
| Generation (rollout) | 8.27 s | 70% | ~90% | 253 token steps × 32.7 ms |
| Update (forward + backward + AdamW) | 2.48 s | 21% | 94% | 12 micro-batches of 4 sequences, ~537 positions each |
| `old_logprobs` (no-grad forward) | 0.94 s | 8% | 95% | Redundant with 1 update per batch (see O1) |
| Reward (decode + grade on CPU) | ~0.1 s | 1% | – | |
| Data, logging, checkpoint | ~0 | 0.0% | – | data wait 0.00%, log 0.0%, residual 0.1% |
| **Step** | **11.8 s** | | | rollout 782 tok/s, train 7,196 tok/s, async ceiling 1.43× |

\*GPU busy comes from `prof_1gpu` (kernel time ÷ phase time). For rollout, 7.6 s of kernel time against the unprofiled 8.27 s gives ~90%. Under the profiler it shows 56%, because the profiler itself slows the CPU side.

### G1 Generation is 70% of the step and is the bottleneck that does not scale
**Measured:**

| Metric | Value | Source |
|---|---|---|
| Token steps per rollout | 253 (limit 256) | `unopt_1gpu_t50` |
| Time per token step | 32.7 ms | `unopt_1gpu_t50` |
| Mean response length | 135 tokens → 53% of decode slots do useful work | `unopt_1gpu_t50` |
| GPU kernel time per token step | ~30 ms (7.6 s ÷ 253) | `prof_1gpu` |
| Kernels per token step | ~1,470, average 20 µs | `prof_1gpu` |
| CPU-side syncs per rollout | ~520 (≈ 2 per token step) | `prof_1gpu` |
| CPU main thread | 99% busy | `unopt_1gpu_t50` |

**What this means:**
- **The longest answer sets the length.** Generation runs all 48 sequences until the longest finishes, so a rollout takes ~253 steps even though the average answer is 135 tokens.
- **The GPU is busy, but with inefficient work.** One token step for 48 sequences should need ~1–2 ms of real hardware work (reading ~1 GB of fp16 weights, ~47 GFLOP). The GPU spends ~30 ms, spread over ~1,470 small kernels. The CPU launches kernels about as fast as the GPU finishes them, which is why the main thread is at 99%.
- **Correction to an earlier hypothesis.** Before the profile, we assumed the GPU mostly waits for Python. The profile shows it is mostly busy (~90%). The problem is how much work it does per token, not idle time.

**Where the GPU time goes** (`prof_1gpu`, all phases, share of all kernel time):

| Kernel | Share | Calls (2 steps) | Avg | Likely source |
|---|---|---|---|---|
| `float16_copy_kernel` (fp32 → fp16) | 17.1% | 122,456 | 30 µs | weight or activation casts under autocast (H1) |
| `fmha_cutlassF` (memory-efficient attention, forward) | 14.1% | 13,440 | 228 µs | attention: ~6,700 calls per step = 24 layers × (253 token steps + 24 micro-batches) (H2) |
| elementwise `gpu_kernel_impl_nocast` | 13.8% | 38,208 | 78 µs | large elementwise ops, likely top-p sampling over 48 × 152k scores (H3) |
| `DeviceRadixSort` | 2.8% | 2,048 | 300 µs | top-p sort, ~4 per token step (H3) |
| GEMM kernels (cutlass / volta) | ~20% together | | | the model's actual matrix math |
| `fmha_cutlassB` (attention backward) | 2.1% | 576 | 800 µs | update |

**Open hypotheses** (to verify before fixing):
- **H1 🔍 Weights re-converted to fp16 on every token step.** About 225 fp32→fp16 copies per token step, at ~30 µs each, which is the time to convert one of the large weight matrices. Autocast's weight cache (on by default) should make this happen once per rollout, not once per token. If confirmed, this costs ~4–7 ms per token step, roughly 20% of generation.
  - **How to verify:** an 8-step profile with `record_shapes` (are the copy inputs weight-shaped?), or a CPU experiment with a tiny Qwen-style model counting casts per generated token.
- **H2 🔍 The attention kernel is a poor fit for one-token-at-a-time decoding.** It takes 228 µs per call (averaged with the update's larger calls). A different scaled-dot-product-attention backend during generation only might be cheaper. Results are the same up to floating-point rounding.
- **H3 Top-p sampling over the full 152k vocabulary,** with a sort plus several full-vocabulary elementwise ops every token step. This is part of the algorithm (top_p 0.9, top_k 0), so it stays. It is reported as a fixed cost.

**Profiler figures** (`prof_1gpu`, rank 0, one profiled step; regenerate with the commands in §7):

![GPU busy vs idle per phase](figures/prof_1gpu_rank0_gpu_busy_by_phase.png)
*Per step: the GPU-busy part of each phase vs time the GPU waits. Under the profiler, rollout shows 56% busy because the profiler slows the CPU side; in timing runs it is ~90%. old_logprobs and update are 94–95% busy.*

![GPU time by kernel type](figures/prof_1gpu_rank0_kernel_time_by_type.png)
*Per step: GPU kernel time per phase, split by kernel type. In rollout, the actual matrix math (GEMM) is a minority; casts (H1), attention (H2) and sampling work (H3) take most of it.*

![Kernel durations per phase](figures/prof_1gpu_rank0_kernel_durations.png)
*Kernel duration distribution: rollout runs ~372k mostly tiny kernels per step (~20 µs); the update runs fewer, larger ones (~47 µs).*

![One training step on the GPU](figures/prof_1gpu_rank0_step_timeline.png)
*One step over time. Top: GPU busy % with the phases marked. Bottom: allocated vs reserved memory, showing the fragmentation gap (B3) and the update's activation peak.*

### U1 `old_logprobs` is redundant
- **What it is.** 0.94 s per step: a no-grad forward over 48 × ~537 positions, 95% GPU busy.
- **Why it's redundant.** With 1 update per batch, the update's own forward computes the same log-probs; the ratio is exactly 1. The pass exists because the reference does 4 epochs.
- **It also computes entropy,** a diagnostic only. That would move into the update's forward, computed on detached logits.

### U2 The update is efficient
- **94% GPU busy, average kernel 47 µs.**
- **Where its memory goes** (see §4): 12 forward/backward passes over micro-batches of 4. Larger micro-batches would mean fewer, bigger passes. The earlier test at 4 epochs gave only 3.5% faster, with OOM retries.

### C1 The CPU: one busy Python thread
- **Main thread 99%** during the step; DataLoader workers ~0%; data wait 0.00%; host memory 4.3 GB.
- **More CPU cores are not expected to help,** because one thread does the launching. A 2- vs 8-core test (`--cpus-per-task`) would show it; this is optional.

---

## 4. Memory: is the GPU used effectively?

**Source:** `analysis/memory_report.py runs/unopt_1gpu_t50`. Persistent sizes are exact; the short-lived parts are estimates.

| Component | Size | When |
|---|---|---|
| Policy weights (fp32 master) | 1.98 GB | whole run |
| AdamW state (exp_avg + exp_avg_sq) | 3.95 GB | whole run |
| **Persistent total** | **5.93 GB** | |
| Gradients | 1.98 GB | update only |
| KV cache in generation (48 sequences × ~537 positions) | 0.32 GB | rollout |
| Autocast's fp16 weight copy | 0.99 GB | rollout / each forward |
| Logits, one micro-batch, no-grad pass | 1.27 GB | old_logprobs |
| Logits, one micro-batch, update (fp16 + fp32 + log-softmax for backward) | 3.26 GB | update |
| Saved activations for backward ("other") | ~5.5 GB | update |

| Phase | In use at start | Peak | Transient | Allocator reserved |
|---|---|---|---|---|
| rollout | 5.96 | 8.12 | 2.16 | 30.10 |
| old_logprobs | 5.96 | 7.73 | 1.77 | 30.10 |
| update | 5.96 | **17.72** | 11.76 | **33.12** |

**Conclusions:**
- **Memory is not the limiting resource.** The peak uses 52% of the GPU, leaving ~16 GB of headroom.
- **The allocator, not the model, fills the GPU** (B3): 97% reserved, 15.4 GB held but unused.
- **Logits dominate the update's short-lived memory** because of the 152k vocabulary (3.26 GB per micro-batch of 4). Chunked log-probs (plan P3) would shrink this. They mostly free memory rather than save time, so they are low priority.
- **Generation needs little memory:** a 0.32 GB KV cache. A larger generation batch would fit easily (relevant to weak scaling).

---

## 5. Multi-GPU (unoptimized pipeline)

| Run | GPUs | Prompts per step | Step | Training time | Speedup / efficiency | Held-out accuracy (1,319) |
|---|---|---|---|---|---|---|
| `fmt0.25_ep1` | 1 | 12 | 11.5 s | 57.8 min | 1.00 | 48.4% [45.8–51.1] |
| `base_1gpu_s43` | 1 | 12 | 12.0 s | 60.1 min | (seed spread) | 45.9% [43.3–48.6] |
| `base_2gpu` (strong) | 2 | 12 (6 per GPU) | 9.2 s | 45.9 min | **1.26–1.31×, 63–65%** | 46.9% [44.2–49.6] (same accuracy) |
| `weak_2gpu` (weak) | 2 | 24 (12 per GPU) | 12.4 s | – | **1.94 prompts/s vs 1.00–1.04: 93–97%** | n/a (different batch) |

**Why strong scaling is limited:**
- **S1. Generation barely shrinks with fewer sequences per GPU:** ~8.0 s on 1 GPU vs ~7.5 s on 2 GPUs. Its cost is set by the number of token steps (the longest answer) and the per-token overhead, not by batch size. Rollout throughput across GPUs barely changes (811 → 851 tok/s).
- **S2. Waiting for the slower GPU.** Rollout imbalance is 1.11: the slower GPU generates 11% longer than average. The faster GPU waits at the gradient all-reduce, so the phase shares add up to 116% and the wait appears inside `update` and `old_logprobs` (tracker M4.7, to confirm with `profile_report` on `prof_2gpu`).
- **S3. Amdahl's law.** Generation (~70% of a 1-GPU step) doesn't scale, so the best possible at 2 GPUs is about 1/(0.70 + 0.30/2) ≈ 1.18×. We measured slightly better (1.26×) because generation did shrink a little.
- **Prediction for 4 GPUs (strong):** ~7.4 s + 3.5/4 + ~0.4 s ≈ 8.7 s per step, so ~1.3× and ~33% efficiency.
- **Weak scaling works** because each GPU keeps a full 48-sequence batch. Generation's fixed per-token cost is shared over twice the prompts.
- **Profiler figures at 2 GPUs** (`prof_2gpu`, ranks 0 and 1): compare the two step timelines to see where the faster rank waits.

  ![2 GPUs, rank 0](figures/prof_2gpu_rank0_step_timeline.png)
  ![2 GPUs, rank 1](figures/prof_2gpu_rank1_step_timeline.png)
- **Communication is small:** one ~2 GB fp32 gradient all-reduce per step over NVLink. It will be measured with `profile_report` on `prof_2gpu` (NCCL time) and the all-reduce benchmark.

---

## 6. Fix plan: candidate optimizations

Rules for every fix:
- **It changes how a step runs, never what it computes.** Each comes with a CPU equivalence test (same loss, gradients and metrics).
- **It's a config switch, off by default.** Kept fixes go into `configs/experiments/optimized_g12.yaml`.
- **It's measured with a 50-step run** (`run.stop_after=50`, eval off, profiler off) against `unopt_1gpu_t50`'s steps 3–50.

| ID | Bottleneck | Fix | Expected 1-GPU gain | Effect on multi-GPU scaling | Exact? | Status | Result |
|---|---|---|---|---|---|---|---|
| O1 | U1 redundant `old_logprobs` | reuse the update forward's log-probs; entropy from the same logits | −0.94 s (−8%) | slightly lower speedup: it shrinks a part that already scales | yes | 💡 | – |
| O2 | H1 weight re-cast per token | find out why autocast's cache misses inside `generate()`, then avoid the repeated casts | up to ~20% of rollout | **better speedup**: it shrinks the part that doesn't scale | yes | 🔍 | – |
| O3 | H2 attention kernel in decoding | choose a different attention backend only during generation; benchmark | part of 14% | better speedup | up to rounding | 🔍 | – |
| O4 | B3 fragmentation + U2 small micro-batches | `expandable_segments:True`, then micro-batch 8 | a few %, steadier steps | neutral | yes | 💡 | – |
| O5 | G1 per-token overhead (~1,470 kernels per token) | static KV cache + CUDA graphs / `torch.compile` | largest (rollout several-fold) | better speedup | yes | 💡 needs approval: plan §8 lists it as out of scope, and it may not work on V100 + PyTorch 2.14 | – |
| O6 | S2 rank imbalance at 2+ GPUs | length-aware prompt assignment (plan S2) | 0 on 1 GPU; up to ~10% at 2 GPUs | better | yes | 💡 optional | – |
| O7 | Communication | DDP bucket size 5/25/100 MB, fp16 gradient compression | ~0 on 1 GPU | small (expected) | compression only up to rounding | 💡 | – |
| – | G1 tail: 253 token steps for 135-token answers | lower `max_new_tokens` | proportional | better | **no**: changes the algorithm | ⛔ not a pure optimization | – |

**The trade-off for the multi-GPU part of the report:**
- **Fixes that shrink the part that already scales** (O1, O4) make every GPU count faster but lower the multi-GPU speedup.
- **Fixes that shrink generation** (O2, O3, O5) improve both.

Model, with G = generation (doesn't scale) and U = the rest (scales):
- T(1) = G + U and T(2) ≈ 0.93·G + U/2.
- Unoptimized: 11.8 s → 9.5 s (1.24×).
- O1 alone: 10.9 s → 9.0 s (1.21×).
- Generation 2× cheaper: 7.7 s → 5.6 s (1.36×).

---

## 7. Known tool issues

- ✅ **`analysis/profile_report.py` counted each profiled step twice** (the CPU-side and GPU-side step labels), which halved its per-step *absolute* values; ratios were correct. Fixed Nov 26 with a test. The numbers in this document were already corrected (×2), and re-running the report now gives them directly.
- **Large traces are slow to read:** an 8-step trace holds millions of events, and `json.load` needs minutes and ~5–10× the file size in RAM. Run it on a compute node (`srun -p short --mem=32G ...`). The report is saved to `profile_report_rank<r>.json`, so it only runs once.
- **Regenerating the figures** (one trace load per command; writes the PNGs straight into `docs/figures/`):
  ```bash
  srun -p short --cpus-per-task=2 --mem=32G --time=00:45:00 bash -c '
    $ENV/bin/python -m analysis.profile_plots runs/prof_1gpu --out docs/figures &&
    $ENV/bin/python -m analysis.profile_plots runs/prof_2gpu --out docs/figures &&
    $ENV/bin/python -m analysis.profile_plots runs/prof_2gpu --rank 1 --out docs/figures'
  ```

---

## 8. Run index

| Run | What it is |
|---|---|
| `cal_g12_m4`, `cal_g12_m8` | calibration, 20 steps, 4 epochs, micro-batch 4 vs 8 (found B1) |
| `pilot_lr1e-5`, `pilot_lr3e-6` | lr pilots, 4 epochs, 250 steps (entropy blow-up; B1 confirmed fixed) |
| `fmt0.0_ep1`, `fmt0.25_ep1` | reward/epoch ablation; `fmt0.25_ep1` is the 1-GPU baseline |
| `base_1gpu_s43` | baseline, second seed |
| `base_2gpu`, `weak_2gpu` | 2-GPU strong and weak scaling |
| `prof_1gpu`, `prof_2gpu` | 8-step profiler traces (level full) |
| `unopt_1gpu_t50` | 50-step unoptimized timing reference, with generation and memory metrics |
