"""Next check: is the ~5% accuracy a grading problem or genuinely hard problems?

Run (CPU only, fine on the login node):
  $ENV/bin/python check_accuracy.py runs/test20_fp16
"""
import json
import sys

from math_verify import parse, verify

run = sys.argv[1].rstrip("/")
cfg = json.load(open(f"{run}/config.json"))
print(f"run {run} | data: {cfg['data_source']} | {cfg['n_problems']} problems")


def grade(gold, pred):
    """Same logic as is_correct() in grpo_train_v100.py."""
    if not pred:
        return False
    try:
        g, p = parse(f"${gold}$"), parse(f"${pred}$")
        return len(g) > 0 and len(p) > 0 and bool(verify(g, p))
    except Exception:
        return False


# 1) Grader self-test: a human would mark every one of these correct
cases = [("18", "18"), ("0.5", "\\frac{1}{2}"), ("\\frac{11}{3}", "11/3"),
         ("18", "\\$18"), ("18", "18 dollars"), ("[0,\\infty)", "[0, \\infty)")]
print("\n1) Grader self-test (a human would accept all of these):")
for g, p in cases:
    print(f"   gold {g!r:16} pred {p!r:18} -> {grade(g, p)}")

# 2) What the model actually answered (first rollout of each step)
samples = [json.loads(line) for line in open(f"{run}/samples.jsonl")]
print(f"\n2) Logged samples ({len(samples)} steps):")
suspicious = []
for s in samples:
    gold, pred = s["gold"].strip(), s["pred"]
    # gold string appears in the response but graded wrong -> possible grading miss
    # (only for golds of 2+ chars, since single digits appear everywhere)
    miss = len(gold) >= 2 and gold in s["response"] and not s["correct"]
    if miss:
        suspicious.append(s)
    print(f"   step {s['step']:2d} | fmt {s['format']:.0f} | correct {str(s['correct']):5} | "
          f"gold {gold!r:14.14} | pred {pred!r:22.22}" + ("  <-- gold in response, graded wrong" if miss else ""))
empty = sum(1 for s in samples if not s["pred"])
print(f"   empty predictions: {empty}/{len(samples)} | possible grading misses: {len(suspicious)}")

# 3) Skipped fp16 updates: clustered at the start (scaler calibrating) or spread out?
print("\n3) Skipped updates and loss scale per step:")
for line in open(f"{run}/metrics.jsonl"):
    m = json.loads(line)
    print(f"   step {m['step']:2d} | skipped {int(m['skipped_updates'])} | scale {m['scale']:.0f} | "
          f"resp len {m['resp_len_mean']:.0f} | truncated {m['truncated_frac']:.2f}")

# 4) Read two wrong answers in full
wrong = suspicious or [s for s in samples if not s["correct"]]
print("\n4) Two wrong responses in full:")
for s in wrong[:2]:
    print(f"\n   --- step {s['step']} | gold {s['gold']!r} | pred {s['pred']!r} ---")
    print("   " + s["response"].replace("\n", "\n   "))
