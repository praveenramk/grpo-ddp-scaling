Two-week plan: observe → optimize on 1 GPU → re-run multi-GPU → report

 Context

 On Nov 23 the user asked whether there is time, in the remaining ~2 weeks (presentations Dec 8 or 11), to:
 1. observe bottlenecks manually with the torch profiler and synchronized timers;
 2. improve 1-GPU performance;
 3. re-run the multi-GPU experiments with the improved code.

 The report's "Results and Analysis" section needs an environment description, visualizations, and performance analysis across numbers of CPUs and/or GPUs.

 Answer: yes, if the work is time-boxed.
 - The "before" numbers already exist and are final:
   - 1 GPU: fmt0.25_ep1 and base_1gpu_s43;
   - 2 GPUs strong: base_2gpu;
   - 2 GPUs weak: weak_2gpu;
   - profiles: prof_1gpu and prof_2gpu.

   So any improvement becomes a clean before/after, and nothing has to be re-collected.
 - Cheap tests: each optimization can be tested with a 50-step run.stop_after timing run (~10 min) plus a unit or equivalence test. Only the 
   final configuration needs full 300-step runs (~1.3 h at 1 GPU, under 1 h at 2 GPUs).
 - Main risks:
   - GPU queue waits;
   - an optimization that changes what is computed, which breaks the accuracy parity. Every optimization must be exact, or approved as a 
     deviation the way KL was.

 What already points to the bottlenecks:
 - Rollout is 70% of a 1-GPU step, with CPU main 99%, so generation is bound by Python and kernel launches, not by GPU compute.
 - old_logprobs is 8% and redundant with 1 epoch.
 - The update is 21%.
 - At 2 GPUs: rollout imbalance 1.11, and the waiting lands in update/old_logprobs.

 The user's own profiling should confirm or overturn these with numbers.

 Timeline (user leads the observations; Claude provides tools, reviews and implements)

 ┌─────────┬─────────────────────────────────────────────────────────────────┬──────────────────────────────────────────────────────────┐
 │  Dates  │                              Phase                              │                          Output                          │
 ├─────────┼─────────────────────────────────────────────────────────────────┼──────────────────────────────────────────────────────────┤
 │ Nov     │ Observe (1 GPU). Read prof_1gpu's summary and trace; add cheap  │ A bottleneck list with numbers: per-phase time, decode   │
 │ 23–25   │ generation instrumentation (below); a short sync-timer run      │ ms per token step, decode steps vs mean response length, │
 │         │                                                                 │  CPU vs GPU busy time, top kernels                       │
 ├─────────┼─────────────────────────────────────────────────────────────────┼──────────────────────────────────────────────────────────┤
 │ Nov     │ Optimize (1 GPU). At most 3–4 attempts, about 1 day each. Each  │ A before/after table per attempt, including failed ones  │
 │ 26–29   │ one: implement → CPU test → 50-step timing run vs the           │ (they count as analysis)                                 │
 │         │ baseline's first 50 steps → keep or drop                        │                                                          │
 ├─────────┼─────────────────────────────────────────────────────────────────┼──────────────────────────────────────────────────────────┤
 │ Nov 30  │ Final runs. 300 steps with the kept optimizations: 1 GPU, 2     │                                                          │
 │ – Dec 1 │ GPUs strong, 2 GPUs weak (50 steps); 3–4 GPUs if multigpu is    │ Speedup and efficiency before vs after; accuracy parity  │
 │         │ approved                                                        │                                                          │
 ├─────────┼─────────────────────────────────────────────────────────────────┼──────────────────────────────────────────────────────────┤
 │ Dec 1   │ Freeze: tag, pin requirements, copy runs/ off /courses          │                                                          │
 ├─────────┼─────────────────────────────────────────────────────────────────┼──────────────────────────────────────────────────────────┤
 │ Dec 2–4 │ analysis/plots.py figures + summary table; CPU-scaling plot;    │                                                          │
 │         │ report draft                                                    │                                                          │
 ├─────────┼─────────────────────────────────────────────────────────────────┼──────────────────────────────────────────────────────────┤
 │ Dec 5–7 │ Slides; code comments pass + PIPELINE_GUIDE.md (M13.3/M13.4);   │                                                          │
 │         │ rehearsal                                                       │                                                          │
 └─────────┴─────────────────────────────────────────────────────────────────┴──────────────────────────────────────────────────────────┘

 Small tools Claude adds first (Nov 23–24, CPU-testable)

 1. Generation instrumentation (essential keys, no extra syncs inside the loop):
    - rollout_decode_steps (generated length = the longest response in the batch);
    - ms_per_decode_step = t_rollout / decode_steps;
    - decode_slot_efficiency = mean response length / decode steps (how much of each decode step does useful work; a few long answers keep 
      all 48 slots busy).

    This shows directly whether generation time is set by the longest answer.
 2. A profiler-reading helper (analysis/profile_report.py): per-phase CPU vs CUDA time from the grpo/<phase> record_function ranges; top 
    kernels; NCCL time per step. It reuses profiling/profiler.py::nccl_time.
 3. Tracker and plan updates:
    - move the code freeze in PROJECT_PLAN.md §10 from Nov 24 to Dec 1, with a revision note;
    - add a block B2 (observe/optimize) to docs/TASKS.csv.

 Candidate 1-GPU optimizations (decided only after the observations; listed with expected value)

 1. Skip the redundant old_logprobs pass (plan O1, in scope). With ppo_epochs: 1, the update's own forward gives the same log-probs.
    - Mathematically identical; about −8% per step.
    - Entropy moves into the update forward, computed from detached logits.
    - Needs a CPU test: identical loss and gradient with and without the skip.
 2. Generation launch overhead. The levers that cut Python and launch cost per token are a static KV cache plus CUDA graphs / torch.compile. 
    Plan §8 lists these as out of scope and they may not work on V100 (sm_70) with PyTorch 2.14, so this needs the user's explicit go-ahead and a strict half-day time box.
    - In-scope alternative: fewer decode steps per batch (see 3).
 3. Decode slot waste (if decode_slot_efficiency is low). Generation runs until the longest of 48 answers ends.
    - In scope: S2 length-aware assignment helps multi-GPU balance only.
    - Lowering max_new_tokens changes the algorithm, so it needs approval like KL.
 4. Update micro-batch size: 4 vs 8 gave only 3.5% (cal runs); revisit only if the profile shows launch-bound backward.
 5. Communication (multi-GPU): bucket size (P4) and fp16 compression (P5), short 2-GPU runs. These are expected to be small (one sync per step), which is still a measured result.

 CPU dimension for the rubric ("number of CPUs and/or GPUs"), cheap

 - Data-prep worker sweep: data.prepare --workers 1, 2, 4, 8, 16, 32 on the short partition. It already logs stage times and rows/s in its stats JSON. That gives a CPU strong-scaling curve for the grading stage.
 - Training CPU sensitivity (optional): generation is CPU-bound, so one 50-step run with --cpus-per-task 2 vs 8 shows whether more cores help (expected: no, because one Python thread dominates).

 Verification

 - Each optimization: a CPU test of equivalence (same loss, gradients and metrics), and a 50-step timing run within noise of identical rewards and losses at the same seed.
 - Final 300-step runs: held-out accuracy inside the before-runs' spread (45.9–48.4% at 1 GPU), and step time lower than 11.5–12.0 s.
 - Figures: every figure comes from run directories via analysis/plots.py or analysis/curves.py.