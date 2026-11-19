"""Compare runs side by side:  python -m analysis.compare_runs runs/<a> runs/<b> [...]"""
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
    out = []
    for p in paths:
        with open(os.path.join(p, "summary.json")) as f:
            out.append((os.path.basename(p.rstrip("/")), json.load(f)))
    return out


def table(runs: list[tuple[str, dict]]) -> str:
    w = max([len(n) for n, _ in runs] + [14]) + 2
    lines = [f"{'':26}" + "".join(f"{n:>{w}}" for n, _ in runs)]
    for label, fn in ROWS:
        lines.append(f"{label:26}" + "".join(f"{fn(s):>{w}}" for _, s in runs))
    if len(runs) == 2:
        a, b = runs[0][1], runs[1][1]
        lines.append(f"\nspeedup of {runs[0][0]} over {runs[1][0]}: "
                     f"{b['step_time_s'] / a['step_time_s']:.2f}x per step")
    return "\n".join(lines)


def main(argv=None):
    paths = (argv if argv is not None else sys.argv[1:])
    if not paths:
        raise SystemExit(__doc__)
    print(table(load_summaries(paths)))


if __name__ == "__main__":
    main()
