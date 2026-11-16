"""Instrumentation overhead: python -m analysis.overhead runs/<minimal_run> runs/<standard_run>

overhead = (T_standard - T_minimal) / T_minimal.

Step time is dominated by how many tokens were generated, which varies with sampling, so the
plain comparison of mean step times is noisy (several percent either way). The headline number is
therefore PAIRED: both runs see the same prompts in the same order, so step i is compared only when
both runs did the same work on it (same longest response, same rollout and training token counts).
The unpaired numbers are printed for reference.
"""
from __future__ import annotations

import json
import os
import sys

MATCH_KEYS = ("resp_len_max", "rollout_tokens", "train_tokens")


def _rel(a, b):
    return (b - a) / a if a and a > 0 else float("nan")


def overhead(minimal: dict, standard: dict) -> dict:
    """Unpaired overhead from two summary.json dicts."""
    out = {"step_minimal_s": minimal["step_time_s"], "step_standard_s": standard["step_time_s"],
           "step_overhead": _rel(minimal["step_time_s"], standard["step_time_s"])}
    am, ast = minimal.get("time_accounting"), standard.get("time_accounting")
    if am and ast:
        out.update(iteration_minimal_s=am["iteration_s"], iteration_standard_s=ast["iteration_s"],
                   iteration_overhead=_rel(am["iteration_s"], ast["iteration_s"]))
    return out


def paired_overhead(minimal_metrics: list[dict], standard_metrics: list[dict], skip: int = 2) -> dict:
    """Overhead over steps where both runs did identical work (warm-up steps excluded)."""
    pairs = [(a["t_step"], b["t_step"]) for a, b in zip(minimal_metrics[skip:], standard_metrics[skip:])
             if all(a.get(k) == b.get(k) for k in MATCH_KEYS)]
    if not pairs:
        return {"matched_steps": 0, "paired_overhead": float("nan")}
    t_min = sum(a for a, _ in pairs) / len(pairs)
    t_std = sum(b for _, b in pairs) / len(pairs)
    return {"matched_steps": len(pairs), "paired_minimal_s": t_min, "paired_standard_s": t_std,
            "paired_overhead": _rel(t_min, t_std)}


def _load(run_dir: str):
    with open(os.path.join(run_dir, "summary.json")) as f:
        summary = json.load(f)
    with open(os.path.join(run_dir, "metrics.jsonl")) as f:
        metrics = [json.loads(line) for line in f if line.strip()]
    return summary, metrics


def main(argv=None):
    argv = argv if argv is not None else sys.argv[1:]
    if len(argv) != 2:
        raise SystemExit(__doc__)
    (s_min, m_min), (s_std, m_std) = _load(argv[0]), _load(argv[1])
    o = overhead(s_min, s_std)
    p = paired_overhead(m_min, m_std, skip=s_min.get("summary_excludes_first_steps", 2))
    total = max(len(m_min) - s_min.get("summary_excludes_first_steps", 2), 0)
    if p["matched_steps"]:
        print(f"PAIRED ({p['matched_steps']}/{total} steps with identical work): minimal "
              f"{p['paired_minimal_s']:.3f}s, standard {p['paired_standard_s']:.3f}s "
              f"-> overhead {100 * p['paired_overhead']:+.2f}%")
    else:
        print("PAIRED: no steps with identical work in both runs; only the unpaired numbers are available")
    print(f"unpaired step time: minimal {o['step_minimal_s']:.3f}s, standard {o['step_standard_s']:.3f}s "
          f"-> {100 * o['step_overhead']:+.2f}%")
    if "iteration_overhead" in o:
        print(f"unpaired iteration: minimal {o['iteration_minimal_s']:.3f}s, standard "
              f"{o['iteration_standard_s']:.3f}s -> {100 * o['iteration_overhead']:+.2f}%")
    print("(unpaired numbers mix in run-to-run differences in rollout length; use the paired one)")


if __name__ == "__main__":
    main()
