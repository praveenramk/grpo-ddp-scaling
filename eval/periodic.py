"""Held-out accuracy during training (cfg.eval): greedy GSM8K on a fixed test subset.

Every rank evaluates problems[rank::world_size] with the plain model (policy.module under DDP);
the counts are summed with one all-reduce, so the result is the same for any number of GPUs.
This runs between steps, outside the step timers, and its time is reported as t_eval.
"""
from __future__ import annotations

import math
import time

import torch
import torch.distributed as dist

from eval.evaluate import load_gsm8k, run_eval
from profiling.timers import sync

COUNT_KEYS = ["correct", "exact_match", "format", "truncated", "n", "generated_tokens"]


def wilson_interval(k: float, n: float, z: float = 1.96) -> tuple[float, float]:
    """95% interval for a proportion k/n (Wilson score); used to judge 'same accuracy'."""
    if n <= 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, centre - half), min(1.0, centre + half)


def shard(problems: list, rank: int, world_size: int) -> list:
    """Round-robin split: every problem is evaluated by exactly one rank."""
    return problems[rank::world_size]


def counts_to_result(c: dict) -> dict:
    """Summed counts -> rates with a Wilson 95% interval on accuracy."""
    n = c["n"]
    lo, hi = wilson_interval(c["correct"], n)
    return {"n": int(n), "accuracy": c["correct"] / n if n else float("nan"),
            "accuracy_ci95": [lo, hi],
            "exact_match": c["exact_match"] / n if n else float("nan"),
            "format": c["format"] / n if n else float("nan"),
            "truncated": c["truncated"] / n if n else float("nan"),
            "generated_tokens": int(c["generated_tokens"])}


def steps_to_run(cfg) -> int:
    """Steps this run executes: run.stop_after if set (and smaller), else run.max_steps."""
    s = cfg.run.stop_after
    return min(s, cfg.run.max_steps) if s > 0 else cfg.run.max_steps


class PeriodicEval:
    """Held-out evaluation inside a training run: a fixed GSM8K subset every eval.every steps, and
    optionally the full test set at the end. Greedy decoding with the training grader."""

    def __init__(self, cfg, st, tokenizer, autocast, problems: list[tuple[str, str]] | None = None,
                 gen_opts=None):
        self.cfg, self.st, self.tokenizer, self.autocast = cfg, st, tokenizer, autocast
        self.gen_opts = gen_opts
        e = cfg.eval
        self.enabled = e.every > 0
        if not self.enabled:
            return
        allp = problems if problems is not None else load_gsm8k(0 if e.final_full else e.n_problems)
        self.subset = allp[:e.n_problems]
        self.full = allp

    def due(self, step: int) -> bool:
        """After 0-based step `step`. False for the last step: train.py runs the final eval itself."""
        return self.enabled and (step + 1) % self.cfg.eval.every == 0 and step + 1 < steps_to_run(self.cfg)

    def run(self, model, full: bool = False) -> tuple[dict, float]:
        """(result, seconds). All ranks must call this together (one all-reduce of the counts).
        The time is synchronized at both ends and excluded from the training time."""
        problems = self.full if full else self.subset
        sync(self.st.device)
        t0 = time.perf_counter()
        mine = shard(problems, self.st.rank, self.st.world_size)
        items, timing = run_eval(model, self.tokenizer, mine, self.cfg.eval.batch_size,
                                 self.cfg.grpo.max_new_tokens, self.st.device, self.autocast,
                                 gen_opts=self.gen_opts)
        model.train()
        if self.st.device.type == "cuda":
            # The eval generates in batches of eval.batch_size (32) and leaves the caching allocator
            # fragmented; without this the first training step after an eval hit an allocator OOM retry
            # (runs/fmt0.25_ep1, step 26). Inside the timed region, so it counts as eval time.
            torch.cuda.empty_cache()
        c = {"correct": sum(i["correct"] for i in items), "exact_match": sum(i["exact_match"] for i in items),
             "format": sum(i["format"] for i in items), "truncated": sum(i["truncated"] for i in items),
             "n": len(items), "generated_tokens": timing["generated_tokens"]}
        if self.st.dist_on:
            t = torch.tensor([float(c[k]) for k in COUNT_KEYS], dtype=torch.float64, device=self.st.device)
            dist.all_reduce(t, op=dist.ReduceOp.SUM)
            c = dict(zip(COUNT_KEYS, t.tolist()))
        sync(self.st.device)
        return counts_to_result(c), time.perf_counter() - t0
