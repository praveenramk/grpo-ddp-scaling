"""Is low accuracy a grading problem or genuinely hard problems? (port of reference/check_accuracy.py)

  python -m eval.check_accuracy runs/<run>            (CPU only; fine on the login node)

1) grader self-test, 2) logged samples with "gold appears in the response but graded wrong" flags,
3) per-step skipped updates, loss scale, format, response length and truncation,
4) two wrong responses in full. Uses the same grader as the training reward.
"""
from __future__ import annotations

import json
import os
import re
import sys

from eval.grader import SELF_TEST_PAIRS, is_correct


def read_jsonl(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def gold_in_response(sample: dict) -> bool:
    """The gold appears in the response as a whole number (not inside a longer one, so gold 82
    does not match 167.82). Only golds of 2+ characters count: single digits appear everywhere."""
    gold = str(sample["gold"]).strip()
    if len(gold) < 2:
        return False
    return re.search(rf"(?<![\d.]){re.escape(gold)}(?![\d]|\.\d)", sample.get("response", "")) is not None


def possible_miss(sample: dict) -> bool:
    """A real grading suspect: there IS an <answer>, it was graded wrong, yet the gold appears."""
    return bool(sample["pred"]) and not sample["correct"] and gold_in_response(sample)


def untagged_gold(sample: dict) -> bool:
    """The model computed the gold but gave no <answer> tag: a format failure, correctly no credit."""
    return not sample["pred"] and gold_in_response(sample)


def report(run_dir: str) -> str:
    """The four-part text report for one run directory (needs config.json, samples.jsonl, metrics.jsonl)."""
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
        flag = ("  <-- gold in response, graded wrong" if possible_miss(s) else
                "  (gold in response, but no <answer> tag)" if untagged_gold(s) else "")
        out.append(f"   step {s['step']:3d} | fmt {s['format']:.0f} | correct {str(s['correct']):5} | "
                   f"gold {str(s['gold'])!r:14.14} | pred {s['pred']!r:22.22}{flag}")
    empty = sum(1 for s in samples if not s["pred"])
    untagged = sum(1 for s in samples if untagged_gold(s))
    out.append(f"   empty predictions: {empty}/{len(samples)} | possible grading misses: {len(misses)} | "
               f"gold computed but untagged: {untagged}")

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
