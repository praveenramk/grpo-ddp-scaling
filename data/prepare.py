"""CPU data pipeline: OpenMathInstruct-2 -> dedupe -> filter -> verify answers -> parquet + stats.

Run on a CPU node (short partition):
    export HF_HOME=/scratch/$USER/hf_cache
    $ENV/bin/python -m data.prepare --split train_5M --sources gsm8k_level
"""
from __future__ import annotations

import argparse
import json
import os
import time
from multiprocessing import Pool

from eval.grader import is_correct

DATASET = "nvidia/OpenMathInstruct-2"
COLUMNS = ["problem", "expected_answer", "problem_source"]
SOURCES = {
    "all": None,
    "gsm8k_level": {"gsm8k", "augmented_gsm8k"},
}
DEFAULT_OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "processed")


def verifiable(ans: str) -> bool:
    """Can the grader parse this answer and match it to itself? (same function as the reward)"""
    return is_correct(ans, ans)


def filter_rows(df, sources: str, max_problem_chars: int):
    """Drop empty answers, dedupe by exact problem text, drop long problems, keep chosen sources."""
    if sources not in SOURCES:
        raise ValueError(f"--sources must be one of {sorted(SOURCES)}")
    df = df.copy()
    df["expected_answer"] = df["expected_answer"].fillna("").astype(str).str.strip()
    df = df[df["expected_answer"] != ""]
    df = df.drop_duplicates("problem")
    df = df[df["problem"].str.len() <= max_problem_chars]
    keep = SOURCES[sources]
    if keep is not None:
        df = df[df["problem_source"].isin(keep)]
    return df.reset_index(drop=True)


def source_stats(df) -> dict:
    g = df.groupby("problem_source")["verifiable"].agg(["size", "mean"])
    return {src: {"count": int(r["size"]), "verifiable_rate": float(r["mean"])} for src, r in g.iterrows()}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="train_5M")
    p.add_argument("--sources", choices=sorted(SOURCES), default="gsm8k_level")
    p.add_argument("--max_problem_chars", type=int, default=1500)
    p.add_argument("--out_dir", default=DEFAULT_OUT_DIR)
    p.add_argument("--out_name", default=None, help="default: omi2_<sources>")
    p.add_argument("--limit", type=int, default=0, help="use only the first N rows (testing)")
    args = p.parse_args(argv)

    from datasets import load_dataset

    t0 = time.perf_counter()
    name = args.out_name or f"omi2_{args.sources}"
    split = f"{args.split}[:{args.limit}]" if args.limit else args.split
    ds = load_dataset(DATASET, split=split)
    df = ds.select_columns(COLUMNS).to_pandas()
    rows_in = len(df)
    print(f"rows in: {rows_in}", flush=True)

    df = filter_rows(df, args.sources, args.max_problem_chars)
    print(f"after empty/dedupe/length/source filters: {len(df)}", flush=True)

    n_cpu = len(os.sched_getaffinity(0))  # cores Slurm gave us, not the whole node
    with Pool(n_cpu) as pool:
        df["verifiable"] = pool.map(verifiable, df["expected_answer"], chunksize=1000)
    per_source = source_stats(df)

    kept = df[df["verifiable"]].drop(columns="verifiable").reset_index(drop=True)
    os.makedirs(args.out_dir, exist_ok=True)
    out = os.path.join(args.out_dir, f"{name}.parquet")
    kept.to_parquet(out)

    stats = {
        "dataset": DATASET, "split": args.split, "limit": args.limit, "sources": args.sources,
        "max_problem_chars": args.max_problem_chars, "rows_in": rows_in,
        "rows_after_filters": len(df), "rows_out": len(kept), "per_source": per_source,
        "n_cpu": n_cpu, "wall_time_s": time.perf_counter() - t0, "output": out,
    }
    with open(os.path.join(args.out_dir, f"{name}_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
