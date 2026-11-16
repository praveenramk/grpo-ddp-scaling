"""Check that OpenMathInstruct-2 works for this project, and measure what the proposal claims.

Streams a sample (no full download), so it runs on the login node in a few minutes:
  export HF_HOME=/scratch/$USER/hf_cache
  $ENV/bin/python check_dataset.py --split train_5M --n 5000

Note: streaming reads rows in file order, so the sample comes from the first shard(s).
Fine for a check; prep_data.py processes the full split.
"""
import argparse
import collections
import time

from datasets import load_dataset, load_dataset_builder
from math_verify import parse, verify
from transformers import AutoTokenizer

p = argparse.ArgumentParser()
p.add_argument("--split", default="train_5M")
p.add_argument("--n", type=int, default=5000)
p.add_argument("--tokenizer", default="Qwen/Qwen2.5-0.5B-Instruct")
p.add_argument("--max_problem_chars", type=int, default=1500, help="same filter as grpo_train_v100.py")
args = p.parse_args()
NAME = "nvidia/OpenMathInstruct-2"
FIELDS = {"problem", "generated_solution", "expected_answer", "problem_source"}

# 1) Official split sizes from the dataset metadata (nothing downloaded)
print("1) Split sizes from the dataset metadata:")
split_rows = None
try:
    splits = load_dataset_builder(NAME).info.splits or {}
    for name, s in splits.items():
        print(f"   {name:10} {s.num_examples:>12,} rows   {s.num_bytes / 1e9:6.2f} GB of text")
    if args.split in splits:
        split_rows = splits[args.split].num_examples
except Exception as e:
    print(f"   could not read metadata ({e}); continuing")
if not split_rows:
    print("   (no size metadata for this split; token estimate below assumes 5M rows)")
    split_rows = 5_000_000

# 2) Can we actually read it?
t0 = time.time()
rows = []
for r in load_dataset(NAME, split=args.split, streaming=True):
    rows.append(r)
    if len(rows) >= args.n:
        break
missing = FIELDS - set(rows[0])
print(f"\n2) Streamed {len(rows):,} rows from {args.split} in {time.time() - t0:.0f}s | "
      f"fields: {sorted(rows[0])}" + (f" | MISSING: {sorted(missing)}" if missing else ""))

# 3) Data quality for GRPO prompts
answers = [(r["expected_answer"] or "").strip() for r in rows]
empty = sum(1 for a in answers if not a)
unique = len({r["problem"] for r in rows})
too_long = sum(1 for r in rows if len(r["problem"]) > args.max_problem_chars)
print("\n3) Quality in this sample:")
print(f"   problem_source: {dict(collections.Counter(r['problem_source'] for r in rows))}")
print(f"   empty expected_answer: {empty} ({100 * empty / len(rows):.1f}%)")
print(f"   unique problems: {unique:,} of {len(rows):,} (rest are repeats with different solutions)")
print(f"   problems longer than {args.max_problem_chars} chars (dropped by the training script): {too_long}")


def grader_ok(ans):
    """Same check as prep_data.py: can the grader parse the answer and match it to itself?"""
    try:
        g = parse(f"${ans}$")
        return len(g) > 0 and bool(verify(g, parse(f"${ans}$")))
    except Exception:
        return False


by_src = collections.defaultdict(lambda: [0, 0])
for r, a in zip(rows, answers):
    if a:
        by_src[r["problem_source"]][0] += grader_ok(a)
        by_src[r["problem_source"]][1] += 1
ok, total = sum(v[0] for v in by_src.values()), sum(v[1] for v in by_src.values())
print(f"\n4) Grader can parse {ok}/{total} answers ({100 * ok / max(total, 1):.1f}%):")
for src, (k, n) in sorted(by_src.items()):
    print(f"   {src:16} {100 * k / n:5.1f}% of {n}")

# 5) Tokens: replaces the estimate in the proposal with a measurement
tok = AutoTokenizer.from_pretrained(args.tokenizer)
full = [r["problem"] + "\n" + r["generated_solution"] for r in rows]
ids = tok(full, add_special_tokens=False)["input_ids"]
prob_ids = tok([r["problem"] for r in rows], add_special_tokens=False)["input_ids"]
avg_tok = sum(map(len, ids)) / len(ids)
bytes_per_tok = sum(len(t.encode("utf-8")) for t in full) / sum(map(len, ids))
plen = sorted(map(len, prob_ids))
print("\n5) Tokens (problem + solution):")
print(f"   {avg_tok:.0f} tokens per row on average, {bytes_per_tok:.1f} bytes per token")
print(f"   estimated total for {args.split}: {avg_tok * split_rows / 1e9:.2f}B tokens over {split_rows:,} rows")
print(f"   problem (prompt) length: median {plen[len(plen) // 2]} tokens, "
      f"95th percentile {plen[int(0.95 * len(plen))]}, max {plen[-1]}")

# 6) A few rows to eyeball
print("\n6) Examples:")
for r in rows[:3]:
    print(f"   [{r['problem_source']}] {r['problem'][:160]!r}\n      -> answer {r['expected_answer']!r}")

print("\nVerdict: " + ("OK to use" if not missing and ok / max(total, 1) > 0.9 and empty / len(rows) < 0.02
                       else "CHECK the sections above before relying on this split"))
