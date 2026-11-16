"""Check 4: real problem count after dedup + answer verification.

Runs on CPU, so don't spend a GPU job on it:
  export HF_HOME=/scratch/$USER/hf_cache     # keep the ~3 GB download out of $HOME
  pip install datasets pandas pyarrow math-verify
  srun -p short -c 32 --mem=64G --time=02:00:00 --pty python prep_data.py

If you use a different grader for rewards (e.g. Raschka's), swap it into check():
the point is to test the same function your reward will call.
"""
import os
from multiprocessing import Pool

from datasets import load_dataset
from math_verify import parse, verify


def check(ans: str) -> bool:
    """Can the grader parse this answer and match it to itself?"""
    try:
        gold = parse(f"${ans}$")
        return len(gold) > 0 and verify(gold, parse(f"${ans}$"))
    except Exception:
        return False


if __name__ == "__main__":
    ds = load_dataset("nvidia/OpenMathInstruct-2", split="train_5M")
    df = ds.select_columns(["problem", "expected_answer", "problem_source"]).to_pandas()
    print("rows:", len(df))

    df = df[df["expected_answer"].str.strip() != ""]
    df = df.drop_duplicates("problem").reset_index(drop=True)
    print("unique problems with an answer:", len(df))

    n_cpu = len(os.sched_getaffinity(0))     # cores Slurm gave you, not the whole node
    with Pool(n_cpu) as pool:
        df["verifiable"] = pool.map(check, df["expected_answer"], chunksize=1000)

    print("\nper source: count and fraction verifiable")
    print(df.groupby("problem_source")["verifiable"].agg(["size", "mean"]))

    kept = df[df["verifiable"]].reset_index(drop=True)
    kept.to_parquet("omi2_grpo_prompts.parquet")
    print(f"\nkept {len(kept)} problems -> omi2_grpo_prompts.parquet")
