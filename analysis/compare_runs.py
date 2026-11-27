"""Compare runs side by side:  python -m analysis.compare_runs runs/<reference> runs/<b> [...]

The first run is the reference (as in analysis.curves): speedup = reference time / run time, and
efficiency = speedup / (GPUs of the run / GPUs of the reference)."""
from __future__ import annotations

import json
import os
import sys

def _f(x) -> float:
    """NaN or missing (e.g. no ref_logprobs phase when kl_coef = 0) counts as 0."""
    return x if isinstance(x, (int, float)) and x == x else 0.0


ROWS = [
    ("step time (s)", lambda s: f"{s['step_time_s']:.1f}"),
    ("rollout tok/s", lambda s: f"{s['rollout_tok_per_s']:.0f}"),
    ("train tok/s", lambda s: f"{s['train_tok_per_s']:.0f}"),
    ("% rollout", lambda s: f"{100 * s['phase_frac']['rollout']:.0f}"),
    ("% old+ref logprobs", lambda s: f"{100 * (_f(s['phase_frac'].get('old_logprobs')) + _f(s['phase_frac'].get('ref_logprobs'))):.0f}"),
    ("% update", lambda s: f"{100 * s['phase_frac']['update']:.0f}"),
    ("rollout imbalance", lambda s: f"{s.get('rollout_imbalance', float('nan')):.2f}"),
    ("async ceiling (x)", lambda s: f"{s.get('async_ceiling', float('nan')):.2f}"),
    ("peak memory (GB)", lambda s: f"{s['peak_mem_gb']:.1f}"),
    ("skipped updates", lambda s: f"{s['skipped_updates']}/{s['total_updates']}"),
    ("reward first5 -> last5", lambda s: f"{s['reward_first5']:.2f} -> {s['reward_last5']:.2f}"),
    ("format first5 -> last5", lambda s: f"{s['format_first5']:.2f} -> {s['format_last5']:.2f}"),
    ("accuracy first5 -> last5", lambda s: f"{s['correct_first5']:.2f} -> {s['correct_last5']:.2f}"),
    ("zero-advantage groups", lambda s: f"{s['zero_adv_frac']:.2f}"),
    ("truncated responses", lambda s: f"{s['truncated_frac']:.2f}"),
]


def load_summaries(paths: list[str]) -> list[tuple[str, dict]]:
    """(name, summary) per run; summary["world_size"] is filled from config.json when missing."""
    out = []
    for p in paths:
        with open(os.path.join(p, "summary.json")) as f:
            s = json.load(f)
        cfg_path = os.path.join(p, "config.json")
        if "world_size" not in s and os.path.exists(cfg_path):
            with open(cfg_path) as f:
                s["world_size"] = json.load(f).get("world_size", 1)
        out.append((os.path.basename(p.rstrip("/")), s))
    return out


def speedup_lines(runs: list[tuple[str, dict]]) -> list[str]:
    """Each run vs the first: per-step speedup and, when both have it, training-time speedup."""
    (ref_name, ref), lines = runs[0], []
    n_ref = ref.get("world_size", 1)
    for name, s in runs[1:]:
        n = s.get("world_size", 1)
        parts = [f"per step {ref['step_time_s'] / s['step_time_s']:.2f}x"]
        if _f(ref.get("train_time_s")) > 0 and _f(s.get("train_time_s")) > 0:
            sp = ref["train_time_s"] / s["train_time_s"]
            parts.append(f"training time {sp:.2f}x")
        else:
            sp = ref["step_time_s"] / s["step_time_s"]
        if n != n_ref:
            parts.append(f"efficiency {100 * sp / (n / n_ref):.0f}% ({n} vs {n_ref} GPUs)")
        lines.append(f"{name} vs {ref_name}: " + ", ".join(parts))
    return lines


def table(runs: list[tuple[str, dict]]) -> str:
    """ROWS as a text table (one column per run), followed by the speedup lines."""
    w = max([len(n) for n, _ in runs] + [14]) + 2
    lines = [f"{'':26}" + "".join(f"{n:>{w}}" for n, _ in runs)]
    for label, fn in ROWS:
        lines.append(f"{label:26}" + "".join(f"{fn(s):>{w}}" for _, s in runs))
    if len(runs) > 1:
        lines.append("")
        lines += speedup_lines(runs)
    return "\n".join(lines)


def main(argv=None):
    paths = (argv if argv is not None else sys.argv[1:])
    if not paths:
        raise SystemExit(__doc__)
    print(table(load_summaries(paths)))


if __name__ == "__main__":
    main()
