"""Instrumentation overhead: python -m analysis.overhead runs/<minimal_run> runs/<standard_run>

overhead = (T_standard - T_minimal) / T_minimal, for the step time and for the whole iteration
(the iteration also includes the psutil sampling and the extra logging done at standard).
"""
from __future__ import annotations

import json
import os
import sys


def overhead(minimal: dict, standard: dict) -> dict:
    def rel(a, b):
        return (b - a) / a if a and a > 0 else float("nan")
    out = {"step_minimal_s": minimal["step_time_s"], "step_standard_s": standard["step_time_s"],
           "step_overhead": rel(minimal["step_time_s"], standard["step_time_s"])}
    am, ast = minimal.get("time_accounting"), standard.get("time_accounting")
    if am and ast:
        out.update(iteration_minimal_s=am["iteration_s"], iteration_standard_s=ast["iteration_s"],
                   iteration_overhead=rel(am["iteration_s"], ast["iteration_s"]))
    return out


def main(argv=None):
    argv = argv if argv is not None else sys.argv[1:]
    if len(argv) != 2:
        raise SystemExit(__doc__)
    runs = []
    for p in argv:
        with open(os.path.join(p, "summary.json")) as f:
            runs.append(json.load(f))
    o = overhead(*runs)
    print(f"step time: minimal {o['step_minimal_s']:.3f}s, standard {o['step_standard_s']:.3f}s "
          f"-> overhead {100 * o['step_overhead']:+.2f}%")
    if "iteration_overhead" in o:
        print(f"iteration: minimal {o['iteration_minimal_s']:.3f}s, standard {o['iteration_standard_s']:.3f}s "
              f"-> overhead {100 * o['iteration_overhead']:+.2f}%")
    print("(differences within ~1% are run-to-run noise: rollout lengths vary with sampling)")


if __name__ == "__main__":
    main()
