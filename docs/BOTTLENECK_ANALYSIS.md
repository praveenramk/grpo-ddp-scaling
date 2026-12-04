# Bottleneck analysis: GRPO on V100

A living log of every performance bottleneck found in the training pipeline: what was measured, why it happens, how it is being fixed, and the result. It complements:
- `docs/Bottleneck_Plan.md`: the process (timeline, tools, protocol);
- `docs/TASKS.csv`: status tracking (block B2);
- `docs/ARCHITECTURE.md`: how the pipeline works.

**Status legend:** ✅ fixed · 🔍 verifying the cause · 🛠️ fix in progress · 💡 proposed · ⛔ dropped

Last updated: Nov 27, 2026.

## Summary

**Bottlenecks, fixes and results** (1 GPU unless noted; step times exclude warm-up; details in the linked sections):

| # | Bottleneck | Evidence | Fix | Exact? | Result |
|---|---|---|---|---|---|
| B1 | Logging I/O on NFS: 82% of each iteration (§2) | time accounting, `cal_g12_m4` | single-file event writer + background I/O thread + `run.log: essential` | yes | ✅ iteration 109 s → 19.2 s; log 81.9% → 0.0% |
| B2 | 4 PPO epochs: update 51–53% of the step (§2) | `pilot_lr*`, `fmt*_ep1` | `ppo_epochs: 1` (approved algorithm change, part of the baseline) | no (approved) | ✅ step 18.6 s → 11.5 s; accuracy 14.5% → 48.4% |
| B3 | Allocator fragmentation, OOM retries (§2, §4) | reserved 33.1 GB vs peak 17.7 GB | `empty_cache()` after eval (done); `expandable_segments` (O4) | yes | partial; O4 not attempted |
| G1/H1 | Generation 70% of the step; 43% of its GPU time in fp32→fp16 casts (§3) | `prof_1gpu`; CPU diagnosis Nov 27: fp32 **key cache** re-cast every token | **O2** `parallel.fp16_kv_cache` | yes, bit-exact | ✅ **kept**: 11.3 → 10.7 s/step (1.06×); 33.8 → 31.2 ms per decode step (`opt_variants` job 12203448) |
| H2 | Attention kernel in one-token decoding (§3) | `fmha_cutlassF` 14% of GPU time | **O3** `parallel.generate_sdpa: math` | up to rounding | ⛔ **dropped**: 11.3 → 14.4 s/step (0.79×); with O2 12.7 s (`opt_variants` job 12203448) |
| U1 | Redundant `old_logprobs` pass: 8% (§3) | with 1 epoch it equals the update's first forward | **O1** `parallel.reuse_epoch0_logprobs` | yes | ✅ 11.8 → 11.0 s/step (−6.8%), `o1_1gpu_t50` |
| S2 | Straggler at 2 GPUs: faster rank waits ~2.7 s in the all-reduce (§5) | `prof_2gpu`, imbalance 1.11 | none (O6 length-aware assignment, optional) | – | reported, not fixed |
| C | Communication (§5) | one ~1.98 GB fp32 all-reduce per step on NVLink | none needed (O7 not attempted) | – | ✅ measured: all fp32 gradients 48.1 ms at 41 GB/s bus bandwidth = **0.5% of the 9.2 s 2-GPU step**, vs ~2.7 s of straggler wait (job 12203448) |
| G1 | Per-token launch overhead: ~1,470 kernels per token, median 4 µs (§3) | `prof_1gpu`; after O2 `prof_o2_1gpu`: ~21 ms of GPU work vs 30.5 ms wall per decode step | O5 static cache + CUDA graphs | up to rounding | not attempted (out of scope, plan §8). **Ceiling measured:** ~30% of generation is GPU idle, so at most ~1.4× on generation, ~1.3× per step (10.5 → ~8.2 s) |

**Headline numbers, unoptimized vs optimized** (optimized = baseline + kept fixes; filled from `analysis/plots.py` → `docs/figures/report/summary_table.md`):

| Pipeline | 1 GPU step | 2 GPUs strong: step, speedup, efficiency | 2 GPUs weak efficiency | Held-out accuracy (1 GPU / 2 GPUs) |
|---|---|---|---|---|
| Unoptimized (`fmt0.25_ep1`, `base_2gpu`, `weak_2gpu`) | 11.5 s | 9.2 s, 1.26–1.31×, 63–65% | **96.1%**\* | 48.4% / 46.9% (parity) |
| + O1 only (`o1_1gpu_t50`, 50 steps) | 11.0 s | – | – | – |
| + O1 + O2, 50 steps (job 12203448; same-node O1 control 11.3 s) | 10.7 s | – | – | – |
| Optimized (`opt_1gpu`, `opt_2gpu`, `opt_weak_2gpu`) | **10.5 s** (1.10–1.14×) | **8.2 s** (1.12× vs unoptimized), **1.28×, 64%** | step 10.5 s (vs 12.4 s: 1.18×), **96.7%**\* | **48.2%** / **45.8%** (parity) |

\*Same steps (3–50) on both sides (`analysis/plots.py`): 1 GPU 11.94 s vs 12.43 s unoptimized, 10.13 s vs 10.47 s optimized. Against the whole 300-step 1-GPU runs they would read 92.8% and 99.9%: answer length, and so step time, changes during training.

**What the final runs show:** the optimizations make every GPU count ~10–14% faster, but the strong-scaling speedup is unchanged (1.28× vs 1.26–1.31×). That is what the Amdahl model in §6 predicts: O1 removes work that already scaled (speedup down), O2 shortens generation (speedup up), and the two roughly cancel. Per decode step, 2 GPUs with half the sequences each are only 1.08× faster (30.5 → 28.3 ms): generation barely shrinks with batch size. Part of the 2-GPU run's gain also comes from shorter answers in that run (mean 126 vs 145 tokens; 239 vs 248 decode steps).

**The trade-off the multi-GPU results show:** a fix that shrinks the part that already scales (O1) makes every GPU count faster but lowers the 2-GPU speedup. A fix that shrinks generation (O2, O3) improves both (Amdahl, §6).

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
- No `.item()` or logging inside timed regions beyond what the reference does: the finite check, `loss.item()` and `norm.item()` once per update (at its end), and one CPU-side `.item()` in the reward phase.
- Every iteration is accounted for: data + step + log + checkpoint + eval + residual. The residual must stay under 2%.
- **The torch profiler never runs in a timing run.** It slows CPU-heavy phases a lot: rollout takes 8.3 s without it and 13.4 s with it. Times come from unprofiled runs; profiles are used only to see what the GPU does.

**Tools:**
- `analysis/compare_runs.py`: side-by-side summaries, speedup and efficiency.
- `analysis/profile_report.py`: per-phase GPU busy time, kernels, launches, syncs and NCCL time from a trace.
- `analysis/profile_plots.py`: the profiler figures in §3 and §5 (four PNGs per trace).
- `analysis/memory_report.py`: memory breakdown.
- `analysis/curves.py`: accuracy curves and the parity check.
- `analysis/plots.py`: the report figures and summary table (scaling, phase breakdown, all-reduce, imbalance, CPU sweep).
- `bench/allreduce_bench.py`: pure all-reduce cost (no waiting), 1 MB to all fp32 gradients.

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
| `float16_copy_kernel` (fp32 → fp16) | 17.1% | 122,456 | 30 µs | casts under autocast; the large ones are the fp32 key cache, re-cast every token (H1, diagnosed Nov 27) |
| `fmha_cutlassF` (memory-efficient attention, forward) | 14.1% | 13,440 | 228 µs | attention: ~6,700 calls per step = 24 layers × (253 token steps + 24 micro-batches) (H2) |
| elementwise `gpu_kernel_impl_nocast` | 13.8% | 38,208 | 78 µs | large elementwise ops, likely top-p sampling over 48 × 152k scores (H3) |
| `DeviceRadixSort` | 2.8% | 2,048 | 300 µs | top-p sort, ~4 per token step (H3) |
| GEMM kernels (cutlass / volta) | ~20% together | | | the model's actual matrix math |
| `fmha_cutlassB` (attention backward) | 2.1% | 576 | 800 µs | update |

**Open hypotheses** (to verify before fixing):
- **H1 ✅ diagnosed (Nov 27, CPU experiment): the cast time is the KV cache, not the weights.** Casts are 43% of rollout's GPU time (~12.8 ms per token step).
  - **Weights: ruled out.** A tiny Qwen2 model under fp16 autocast, with every fp32→fp16 conversion counted (torch 2.14.1, transformers 5.24.1): autocast's weight cache works inside `generate()`. Each weight is cast once per rollout, not once per token. (It would break under `torch.inference_mode`, which we don't use.)
  - **The cause: keys are cached in fp32.** Qwen2's rotary embedding multiplies the fp16 keys by fp32 cos/sin (the residual stream is fp32 under autocast), so the keys come out fp32, and the cache stores them in fp32 (values stay fp16). Every token, every layer, attention casts the **whole key cache** to fp16 again. With left-padded prompts, transformers also repeats the 2 KV heads to 14 before attention, so the cast runs on a tensor 7× larger. The work grows with sequence length, which matches GPU busy % rising from 45% to 65% over decoding.
  - Per token step there are ~169 casts (24 layers × 7 + `lm_head`); 24 of them are the large key-cache casts. The rest are small activation casts.
  - **Fix: O2.**
- **H2 🔍 The attention kernel is a poor fit for one-token-at-a-time decoding.** It takes 228 µs per call (averaged with the update's larger calls). A different scaled-dot-product-attention backend during generation only might be cheaper. Results are the same up to floating-point rounding.
- **H3 Top-p sampling over the full 152k vocabulary,** with a sort plus several full-vocabulary elementwise ops every token step. This is part of the algorithm (top_p 0.9, top_k 0), so it stays. It is reported as a fixed cost.

### After O2: what the GPU does per token (`prof_o2_1gpu`, Nov 29)
Same config as `opt_1gpu` (O1 + O2), profiler on, 2 profiled steps (job 12241132). Kernel times are real; wall times are inflated by the profiler.

| Per step, rollout | Before O2 (`prof_1gpu`) | After O2 (`prof_o2_1gpu`) |
|---|---|---|
| GPU work (kernel time) | 7.53 s for 253 decode steps | **5.46 s** for 256 decode steps |
| GPU work per decode step | ~29.8 ms | **~21.3 ms** (−29%) |
| dtype casts / copies | ~3.25 s (43%) | **~1.1 s (20%)**; `float16_copy` kernels 17.1% → 2.7% of all GPU time |
| Kernels per decode step | ~1,470 | ~1,405 (launch count barely changed) |
| GPU busy during decoding (timeline) | rises 45% → 65% | rises 40% → 52% |

**What it shows:**
- **O2 removed ~2.1 s of GPU work per step,** two-thirds of the casts. The remaining copies are the KV head repeat (2 → 14 heads, `repeat_kv`) and the cache concatenation (`CatArrayBatchedCopy`).
- **But the wall time fell only 0.66 s, and the GPU got idler.** The ~1,400 launches per token were not touched, so the CPU stayed the limit. That is the direct evidence that generation is launch-bound.
- **The ceiling for O5 (CUDA graphs).** Unprofiled, a decode step takes 30.5 ms (`opt_1gpu`). The GPU work is ~21 ms, so about 30% of generation is the GPU waiting for launches. Removing all launch overhead would give at most ~1.4× on generation: rollout ~7.6 s → ~5.3 s, step 10.5 → ~8.2 s (~1.3×). That is a moderate gain, not a several-fold one.
- **Where the remaining ~21 ms goes** (rollout, per step): attention ~1.4 s (26%), casts/copies ~1.1 s (20%), GEMM ~1.05 s (19%), top-p sampling over the 152k vocabulary (elementwise + sort) ~1.3 s (~24%), other ~0.5 s. The hardware minimum for one token of 48 sequences is ~1–2 ms. So after O5, the next levers would be GQA attention without `repeat_kv`, and cheaper sampling, not launches.

**Profiler figures** (`prof_1gpu`, rank 0, one profiled step; regenerate with the commands in §7):

![GPU busy vs idle per phase](figures/prof_1gpu_rank0_gpu_busy_by_phase.png)
*Per step: rollout 13.44 s wall with 7.6 s of GPU work (56% busy under the profiler; ~90% in a timing run, where rollout takes 8.3 s). old_logprobs 0.93 s at 95%, update 2.59 s at 94%. Reward is CPU-only (0.22 s).*

![GPU time by kernel type](figures/prof_1gpu_rank0_kernel_time_by_type.png)
*Per step: of rollout's 7.53 s of GPU work, **dtype casts / copies take ~3.25 s (43%)**, more than the actual matrix math (GEMM ~1.05 s) and attention (~1.35 s) together. Then elementwise ~0.8 s, sort/scan for top-p sampling ~0.55 s, other ~0.5 s. In the update, casts are a small part (~0.3 s of 2.42 s). The Nov 27 diagnosis traced these casts to the fp32 key cache (H1).*

![Kernel durations per phase](figures/prof_1gpu_rank0_kernel_durations.png)
*Kernel durations over the 2 profiled steps: rollout runs ~372k kernels per step with a **median of 4 µs** (mean 20 µs, pulled up by the casts and attention). Kernels that short are on the order of a kernel launch itself. old_logprobs (~18k per step) and update (~52k per step) have a median of 16 µs.*

![One training step on the GPU](figures/prof_1gpu_rank0_step_timeline.png)
*One profiled step (ProfilerStep#3). **Top:**
- Prefill (the first ~0.25 s) runs at 100%.
- During decoding, busy % rises steadily from ~45% to ~65%: the attention work per token grows with the context length while the per-token CPU/launch cost stays the same. So the early tokens are the most overhead-bound.
- old_logprobs and update run at 90–100%, with 12 dips at the micro-batch boundaries.

**Bottom:**
- Allocated memory is ~7.5 GB during rollout (the KV cache grows slowly).
- old_logprobs shows a sawtooth of 12 micro-batches (6–7.7 GB).
- The update shows 12 activation peaks of ~16.3 GB.
- Reserved memory is flat at 21.4 GB this early in the run; `unopt_1gpu_t50` shows it grows to 33.1 GB by step 50 (B3).*

### U1 `old_logprobs` is redundant
- **What it is.** 0.94 s per step: a no-grad forward over 48 × ~537 positions, 95% GPU busy.
- **Why it's redundant.** With 1 update per batch, the update's own forward computes the same log-probs, so the ratio is 1 (up to fp16 rounding between the two passes; exactly 1 with O1, where both come from the same forward). The pass exists because the reference does 4 epochs.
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
- **Where the faster GPU waits** (`prof_2gpu`, one profiled step; tracker M4.7, answered):

  | | rank 0 | rank 1 |
  |---|---|---|
  | rollout (wall, profiled) | 13.30 s, 37% busy | **15.83 s**, 32% busy |
  | old_logprobs | 0.47 s | 0.52 s |
  | update | **4.00 s**, of which **~2.7 s in the NCCL all-reduce** | 1.42 s |

  - **Rank 1 generated ~2.5 s longer** (its longest answer ran longer).
  - **Rank 0 finished first, entered the update, and spent ~2.7 s inside the gradient all-reduce kernel waiting for rank 1.** The NCCL kernel spins while it waits, so the profiler counts that wait as "GPU busy" (98%).
  - **The wait lands in the update's all-reduce,** not in old_logprobs as first suspected. This is the straggler signature from plan §7.
  - **The all-reduce itself is short:** rank 1 arrives last and its whole update takes only 1.42 s. On NVLink, communication is not the bottleneck; waiting for the slower GPU's generation is.

  ![2 GPUs, rank 0](figures/prof_2gpu_rank0_step_timeline.png)
  ![2 GPUs, rank 1](figures/prof_2gpu_rank1_step_timeline.png)
  ![2 GPUs, rank 0, GPU time by kernel type](figures/prof_2gpu_rank0_kernel_time_by_type.png)
  *Rank 0's update is dominated by the NCCL kernel (green), which is waiting time. Per-GPU rollout GPU work drops from 7.53 s (48 sequences) to 4.84 s (24 sequences), yet the rollout's wall time barely changes: per-token overhead, not batch size, sets generation time.*
- **Communication is small:** one ~2 GB fp32 gradient all-reduce per step over NVLink. The profile above shows the NCCL time is mostly waiting. The pure transfer cost (`bench/allreduce_bench.py`, 2 × V100-SXM2, job 12203448, 20 iterations after 5 warm-up):

  | Message | fp32 | fp16 |
  |---|---|---|
  | 1 MB | 0.06 ms (17 GB/s) | 0.05 ms (20 GB/s) |
  | 25 MB (one DDP bucket) | 0.77 ms (34 GB/s) | 0.74 ms (35 GB/s) |
  | 1,885 MB (all fp32 gradients) | **48.1 ms (41 GB/s)** | 48.2 ms (41 GB/s) |

  - **One full gradient all-reduce costs 48 ms, 0.5% of the 9.2 s step.** The faster rank's ~2.7 s inside the all-reduce is therefore ~98% waiting.
  - Bus bandwidth saturates at ~41 GB/s from ~1 GB up; small messages are latency-bound (1 MB: 17 GB/s). DDP's 25 MB buckets already run at ~34 GB/s.
  - **fp16 compression (P5) would save ~22 ms per step** (half the bytes at the same bandwidth), about 0.2%. Bucket-size tuning (P4) has a similar ceiling. Both stay unattempted: there is nothing to win.

---

## 6. Fix plan: candidate optimizations

Rules for every fix:
- **It changes how a step runs, never what it computes.** Each comes with a CPU equivalence test (same loss, gradients and metrics).
- **It's a config switch, off by default.** Kept fixes go into `configs/experiments/optimized_g12.yaml`.
- **It's measured with a 50-step run** (`run.stop_after=50`, eval off, profiler off) against `unopt_1gpu_t50`'s steps 3–50.

| ID | Bottleneck | Fix | Expected 1-GPU gain | Effect on multi-GPU scaling | Exact? | Status | Result |
|---|---|---|---|---|---|---|---|
| O1 | U1 redundant `old_logprobs` | `parallel.reuse_epoch0_logprobs: true`: the old log-probs are the update's first forward (detached); entropy from the same logits | −0.94 s (−8%) | slightly lower speedup: it shrinks a part that already scales | yes (CPU test: identical loss, gradient norm, parameters, ratio, clip, approx KL, entropy at 1 and 2 epochs) | ✅ kept (`o1_1gpu_t50`; same-node control in job 12203448: 11.3 s) | **11.8 → 11.0 s/step (−0.8 s, −6.8%)**. `old_logprobs` 8% → 0%; update 2.5 → 2.7 s (+9%, the entropy diagnostic is now an extra log_softmax inside the update); rollout unchanged (8.3 vs 8.1 s); peak memory 17.7 → 17.6 GB; reward, format and accuracy within noise |
| O2 | H1 fp32 key cache re-cast every token | `parallel.fp16_kv_cache: true`: the generation cache stores keys in fp16, so each key is cast once when written instead of the whole cache every token (`train/rollout.py::make_half_kv_cache`) | most of the key-cache cast time (part of rollout's 43% in casts); the KV head repeat copies remain | **better speedup**: it shrinks the part that doesn't scale | **yes, bit-exact** (CPU test: identical tokens and logits under fp16 autocast) | ✅ **kept** | Same-node 50-step runs (job 12203448): **11.3 → 10.7 s/step (1.06×)**; **33.8 → 31.2 ms per decode step (−7.7%)** at the same number of decode steps (251 vs 252), so the 0.66 s saved per rollout is exactly 252 × 2.6 ms. Rollout tok/s rose more (761 → 885, +16%) partly because the O2 run happened to write longer answers (mean 145 vs 134 tokens): ms per decode step is the fair metric. Smaller than the 43% cast share suggested: generation is also bound by the CPU launching ~1,470 kernels per token, so removing GPU work only helps where the GPU was the critical path |
| O3 | H2 attention kernel in decoding | `parallel.generate_sdpa: math`: PyTorch's math attention during generation only (V100 has no flash kernel; the default is memory-efficient) | part of 14% | better speedup | up to rounding | ⛔ **dropped** | **11.3 → 14.4 s/step (0.79×)**, rollout 761 → 565 tok/s; with O2: 12.7 s. 33.8 → **45.4 ms per decode step**; with O2 40.0 ms. The math kernel is slower than memory-efficient attention for one-token decoding with a growing cache (job 12203448) |
| O4 | B3 fragmentation + U2 small micro-batches | `expandable_segments:True`, then micro-batch 8 | a few %, steadier steps | neutral | yes | 💡 | – |
| O5 | G1 per-token overhead (~1,470 kernels per token) | static KV cache + CUDA graphs / `torch.compile` | **measured ceiling ~1.3× per step** (generation ≤ ~1.4×: ~21 ms GPU work vs 30.5 ms wall per decode step, `prof_o2_1gpu`) | better speedup | yes | 💡 needs approval: plan §8 lists it as out of scope, and it may not work on V100 + PyTorch 2.14 | – |
| O6 | S2 rank imbalance at 2+ GPUs | length-aware prompt assignment (plan S2) | 0 on 1 GPU; up to ~10% at 2 GPUs | better | yes | 💡 optional | – |
| O7 | Communication | DDP bucket size 5/25/100 MB, fp16 gradient compression | ~0 on 1 GPU | small (expected) | compression only up to rounding | 💡 | – |
| – | G1 tail: 253 token steps for 135-token answers | lower `max_new_tokens` | proportional | better | **no**: changes the algorithm | ⛔ not a pure optimization | – |

**The trade-off for the multi-GPU part of the report:**
- **Fixes that shrink the part that already scales** (O1, O4) make every GPU count faster but lower the multi-GPU speedup.
- **Fixes that shrink generation** (O2, O3, O5) improve both.

Model, with G = generation (doesn't scale) and U = the rest (scales):
- T(1) = G + U and T(2) ≈ 0.93·G + U/2.
- Unoptimized: 11.8 s → 9.5 s (1.24×).
- O1 alone: 10.9 s → 9.0 s (1.21×). Measured at 1 GPU: 11.0 s.
- Generation 2× cheaper: 7.7 s → 5.6 s (1.36×).

---

## 7. Known tool issues

- ✅ **`analysis/profile_report.py` counted each profiled step twice** (the CPU-side and GPU-side step labels), which halved its per-step *absolute* values; ratios were correct. Fixed Nov 26 with a test. The numbers in this document were already corrected (×2), and re-running the report now gives them directly.
- **Large traces are slow to read:** an 8-step trace holds millions of events, and `json.load` needs minutes and ~5–10× the file size in RAM. Run it on a compute node (`srun -p short --mem=32G ...`). The report is saved to `profile_report_rank<r>.json`, so it only runs once.
- **Regenerating the figures** (one trace load per command; writes the PNGs straight into `docs/figures/`):
  ```bash
  # double quotes: $ENV must be expanded by the login shell (it is not exported to the compute node)
  srun -p short --cpus-per-task=2 --mem=32G --time=00:45:00 bash -c "
    $ENV/bin/python -m analysis.profile_plots runs/prof_1gpu --out docs/figures &&
    $ENV/bin/python -m analysis.profile_plots runs/prof_2gpu --out docs/figures &&
    $ENV/bin/python -m analysis.profile_plots runs/prof_2gpu --rank 1 --out docs/figures"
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
