"""CPU data pipeline: OpenMathInstruct-2 -> dedupe -> filter -> verify answers -> parquet + stats.

Runs once, before training, and writes the parquet that data.dataset reads. Answers are kept only
if the training grader can parse them (verifiable), so no prompt has a gold answer that can never
earn the correctness reward. Verification is parallelized over a multiprocessing Pool.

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
    """Per problem_source: row count and the fraction of answers the grader can verify."""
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
    p.add_argument("--workers", type=int, default=0,
                   help="verification processes (default: all cores Slurm gave us)")
    args = p.parse_args(argv)

    from datasets import load_dataset

    t0 = time.perf_counter()
    stages = {}

    def mark(stage, since):
        stages[stage] = time.perf_counter() - since
        return time.perf_counter()

    name = args.out_name or f"omi2_{args.sources}"
    split = f"{args.split}[:{args.limit}]" if args.limit else args.split
    t = t0
    ds = load_dataset(DATASET, split=split)
    df = ds.select_columns(COLUMNS).to_pandas()
    rows_in = len(df)
    t = mark("load", t)
    print(f"rows in: {rows_in} ({stages['load']:.0f}s)", flush=True)

    df = filter_rows(df, args.sources, args.max_problem_chars)
    t = mark("filter_dedupe", t)
    print(f"after empty/dedupe/length/source filters: {len(df)} ({stages['filter_dedupe']:.1f}s)", flush=True)

    n_cpu = len(os.sched_getaffinity(0))  # cores Slurm gave us, not the whole node
    workers = args.workers or n_cpu
    with Pool(workers) as pool:
        df["verifiable"] = pool.map(verifiable, df["expected_answer"], chunksize=1000)
    t = mark("verify", t)
    per_source = source_stats(df)

    kept = df[df["verifiable"]].drop(columns="verifiable").reset_index(drop=True)
    os.makedirs(args.out_dir, exist_ok=True)
    out = os.path.join(args.out_dir, f"{name}.parquet")
    kept.to_parquet(out)
    mark("write", t)

    stats = {
        "dataset": DATASET, "split": args.split, "limit": args.limit, "sources": args.sources,
        "max_problem_chars": args.max_problem_chars, "rows_in": rows_in,
        "rows_after_filters": len(df), "rows_out": len(kept), "per_source": per_source,
        "n_cpu": n_cpu, "workers": workers, "stage_time_s": stages,
        "verify_rows_per_s": len(df) / stages["verify"] if stages["verify"] > 0 else None,
        "wall_time_s": time.perf_counter() - t0, "output": out,
    }
    with open(os.path.join(args.out_dir, f"{name}_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
