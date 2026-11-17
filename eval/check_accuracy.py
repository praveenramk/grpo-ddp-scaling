"""Is low accuracy a grading problem or genuinely hard problems? (port of reference/check_accuracy.py)

  python -m eval.check_accuracy runs/<run>            (CPU only; fine on the login node)

1) grader self-test, 2) logged samples with "gold appears in the response but graded wrong" flags,
3) per-step skipped updates, loss scale, format, response length and truncation,
4) two wrong responses in full. Uses the same grader as the training reward.
"""
from __future__ import annotations

import json
import os
import sys

from eval.grader import SELF_TEST_PAIRS, is_correct


def read_jsonl(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def possible_miss(sample: dict) -> bool:
    """Gold string appears in the response but the answer was graded wrong. Only golds of 2+
    characters count, since single digits appear in almost any response."""
    gold = str(sample["gold"]).strip()
    return len(gold) >= 2 and gold in sample.get("response", "") and not sample["correct"]


def report(run_dir: str) -> str:
    run_dir = run_dir.rstrip("/")
    with open(os.path.join(run_dir, "config.json")) as f:
        cfg = json.load(f)
    samples = read_jsonl(os.path.join(run_dir, "samples.jsonl"))
    metrics = read_jsonl(os.path.join(run_dir, "metrics.jsonl"))
    out = [f"run {run_dir} | data: {cfg.get('data_source')} | {cfg.get('n_problems')} problems"]

    out.append("\n1) Grader self-test (a human would accept all of these):")
    for g, p in SELF_TEST_PAIRS:
        out.append(f"   gold {g!r:16} pred {p!r:18} -> {is_correct(p, g)}")

    out.append(f"\n2) Logged samples ({len(samples)} steps, first rollout of each step):")
    misses = [s for s in samples if possible_miss(s)]
    for s in samples:
        flag = "  <-- gold in response, graded wrong" if possible_miss(s) else ""
        out.append(f"   step {s['step']:3d} | fmt {s['format']:.0f} | correct {str(s['correct']):5} | "
                   f"gold {str(s['gold'])!r:14.14} | pred {s['pred']!r:22.22}{flag}")
    empty = sum(1 for s in samples if not s["pred"])
    out.append(f"   empty predictions: {empty}/{len(samples)} | possible grading misses: {len(misses)}")

    out.append("\n3) Per step: skipped updates, loss scale, format, accuracy, length, truncation:")
    for m in metrics:
        out.append(f"   step {m['step']:3d} | skipped {int(m['skipped_updates'])} | scale {m['scale']:.0f} | "
                   f"fmt {m['format']:.2f} | acc {m['correct']:.2f} | zero-adv {m['zero_adv_frac']:.2f} | "
                   f"len {m['resp_len_mean']:.0f} | truncated {m['truncated_frac']:.2f}")

    wrong = misses or [s for s in samples if not s["correct"]]
    out.append("\n4) Two wrong responses in full:")
    for s in wrong[:2]:
        out.append(f"\n   --- step {s['step']} | gold {s['gold']!r} | pred {s['pred']!r} ---")
        out.append("   " + s.get("response", "").replace("\n", "\n   "))
    return "\n".join(out)


def main(argv=None):
    argv = argv if argv is not None else sys.argv[1:]
    if len(argv) != 1:
        raise SystemExit(__doc__)
    print(report(argv[0]))


if __name__ == "__main__":
    main()
