"""Compare runs side by side:  python compare_runs.py runs/test20_fp16 runs/test20_fp32"""
import json
import sys

runs = [(p.rstrip("/").split("/")[-1], json.load(open(f"{p}/summary.json"))) for p in sys.argv[1:]]
rows = [
    ("step time (s)", lambda s: f"{s['step_time_s']:.1f}"),
    ("rollout tok/s", lambda s: f"{s['rollout_tok_per_s']:.0f}"),
    ("train tok/s", lambda s: f"{s['train_tok_per_s']:.0f}"),
    ("% rollout", lambda s: f"{100 * s['phase_frac']['rollout']:.0f}"),
    ("% old+ref logprobs", lambda s: f"{100 * (s['phase_frac']['old_logprobs'] + s['phase_frac']['ref_logprobs']):.0f}"),
    ("% update", lambda s: f"{100 * s['phase_frac']['update']:.0f}"),
    ("peak memory (GB)", lambda s: f"{s['peak_mem_gb']:.1f}"),
    ("skipped updates", lambda s: f"{s['skipped_updates']}/{s['total_updates']}"),
    ("reward first5 -> last5", lambda s: f"{s['reward_first5']:.2f} -> {s['reward_last5']:.2f}"),
    ("format first5 -> last5", lambda s: f"{s['format_first5']:.2f} -> {s['format_last5']:.2f}"),
    ("accuracy first5 -> last5", lambda s: f"{s['correct_first5']:.2f} -> {s['correct_last5']:.2f}"),
    ("zero-advantage groups", lambda s: f"{s['zero_adv_frac']:.2f}"),
    ("truncated responses", lambda s: f"{s['truncated_frac']:.2f}"),
]
w = max(len(name) for name, _ in runs) + 2
print(f"{'':26}" + "".join(f"{name:>{max(w, 16)}}" for name, _ in runs))
for label, fn in rows:
    print(f"{label:26}" + "".join(f"{fn(s):>{max(w, 16)}}" for _, s in runs))
if len(runs) == 2:
    a, b = runs[0][1], runs[1][1]
    print(f"\nspeedup of {runs[0][0]} over {runs[1][0]}: {b['step_time_s'] / a['step_time_s']:.2f}x per step")
