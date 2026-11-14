"""Parity check: new repo vs reference/grpo_train_v100.py on the same GPU, seed and data.

    python -m analysis.parity runs/parity_ref runs/parity_new

Generation sampling may diverge slightly between the two, so rewards are shown side by side
but not required to match. Checks: same data order (gold answer per step), losses agree in sign
and magnitude (within 2x), mean phase times within 10% (excluding step 0), peak memory within 10%.
"""
from __future__ import annotations

import json
import math
import os
import sys

TIME_PHASES = ["t_step", "t_rollout", "t_old_logprobs", "t_ref_logprobs", "t_update"]  # t_reward is ms-scale noise
TIME_TOL = 0.10
MEM_TOL = 0.10
LOSS_RATIO = 2.0
LOSS_EPS = 1e-4     # |loss| below this counts as zero (e.g. all-zero-advantage steps)


def read_jsonl(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def load_run(run_dir: str) -> tuple[list[dict], list[dict]]:
    return read_jsonl(os.path.join(run_dir, "metrics.jsonl")), read_jsonl(os.path.join(run_dir, "samples.jsonl"))


def _mean(xs):
    xs = [x for x in xs if x is not None and math.isfinite(x)]
    return sum(xs) / len(xs) if xs else float("nan")


def compare(ref_metrics, ref_samples, new_metrics, new_samples) -> list[tuple[str, bool, str]]:
    checks = []
    n = min(len(ref_metrics), len(new_metrics))
    checks.append(("same number of steps", len(ref_metrics) == len(new_metrics) and n > 0,
                   f"ref {len(ref_metrics)} vs new {len(new_metrics)}"))

    golds_ref = [s["gold"] for s in ref_samples[:n]]
    golds_new = [s["gold"] for s in new_samples[:n]]
    checks.append(("same data order (gold answer per step)", golds_ref == golds_new,
                   f"ref {golds_ref} vs new {golds_new}"))

    bad = []
    for i in range(n):
        a, b = ref_metrics[i]["loss"], new_metrics[i]["loss"]
        if not (math.isfinite(a) and math.isfinite(b)):
            bad.append(f"step {i}: non-finite")
            continue
        if abs(a) < LOSS_EPS or abs(b) < LOSS_EPS:
            if max(abs(a), abs(b)) > 10 * LOSS_EPS and min(abs(a), abs(b)) < LOSS_EPS:
                bad.append(f"step {i}: {a:+.4f} vs {b:+.4f} (one is zero)")
            continue
        if (a > 0) != (b > 0) or max(abs(a), abs(b)) / min(abs(a), abs(b)) > LOSS_RATIO:
            bad.append(f"step {i}: {a:+.4f} vs {b:+.4f}")
    checks.append((f"losses agree in sign and magnitude (within {LOSS_RATIO:.0f}x)", not bad,
                   "; ".join(bad) or "all steps"))

    rm, nm = ref_metrics[1:n] or ref_metrics[:n], new_metrics[1:n] or new_metrics[:n]
    for k in TIME_PHASES:
        a, b = _mean([r.get(k) for r in rm]), _mean([r.get(k) for r in nm])
        rel = abs(b - a) / a if a > 0 else float("inf")
        checks.append((f"{k} within {100 * TIME_TOL:.0f}%", rel <= TIME_TOL,
                       f"ref {a:.2f}s vs new {b:.2f}s ({100 * (b - a) / a if a > 0 else float('nan'):+.1f}%)"))

    a, b = max(r["mem_peak"] for r in ref_metrics[:n]), max(r["mem_peak"] for r in new_metrics[:n])
    rel = abs(b - a) / a if a > 0 else float("inf")
    checks.append((f"peak memory within {100 * MEM_TOL:.0f}%", rel <= MEM_TOL, f"ref {a:.1f} GB vs new {b:.1f} GB"))
    return checks


def per_step_table(ref_metrics, new_metrics) -> str:
    lines = [f"{'step':>4} | {'reward ref':>10} {'new':>6} | {'loss ref':>9} {'new':>9} | "
             f"{'t_step ref':>10} {'new':>6} | {'skip ref':>8} {'new':>4}"]
    for i in range(min(len(ref_metrics), len(new_metrics))):
        a, b = ref_metrics[i], new_metrics[i]
        lines.append(f"{i:>4} | {a['reward']:>10.2f} {b['reward']:>6.2f} | {a['loss']:>+9.4f} {b['loss']:>+9.4f} | "
                     f"{a['t_step']:>10.2f} {b['t_step']:>6.2f} | {int(a['skipped_updates']):>8} "
                     f"{int(b['skipped_updates']):>4}")
    return "\n".join(lines)


def main(argv=None):
    argv = argv if argv is not None else sys.argv[1:]
    if len(argv) != 2:
        raise SystemExit(__doc__)
    rm, rs = load_run(argv[0])
    nm, ns = load_run(argv[1])
    print(per_step_table(rm, nm))
    print()
    checks = compare(rm, rs, nm, ns)
    for name, ok, detail in checks:
        print(f"[{'PASS' if ok else 'CHECK'}] {name}: {detail}")
    ok = all(c[1] for c in checks)
    print(f"\nparity: {'PASS' if ok else 'CHECK'}")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
