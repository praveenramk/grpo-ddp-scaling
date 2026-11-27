"""Greedy GSM8K evaluation of a checkpoint (or of the base model).

  python -m eval.evaluate --checkpoint runs/<run>/ckpt_final --limit 1319
  python -m eval.evaluate --checkpoint Qwen/Qwen2.5-0.5B-Instruct          # untrained baseline

Prompts come from data.dataset.build_prompt and answers are graded with the same functions the
training reward uses (train.rewards.extract_xml_answer + eval.grader.is_correct). Decoding is
greedy with the training max_new_tokens (from configs/base.yaml unless overridden with --set).
Qwen's generation_config adds top-k, top-p, temperature and a repetition penalty; all of them are
switched off here, as in training.

Writes <out_dir>/eval.json (accuracy, format rate, settings, timing) and eval_items.jsonl.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import re
import socket
import time
from datetime import datetime

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch

from data.dataset import build_prompt
from eval.grader import is_correct
from train.config import add_config_args, load_config
from train.rewards import extract_xml_answer, format_score
from train.rollout import GenOptions, build_eos_ids, gen_options

GSM8K = ("openai/gsm8k", "main")


# --------------------------------------------------------------------------
# Pure helpers (CPU-testable)
# --------------------------------------------------------------------------
def gsm8k_gold(answer_field: str) -> str:
    """GSM8K stores the solution, then '#### <answer>'; return the answer without commas."""
    return answer_field.split("####")[-1].strip().replace(",", "")


def length_sorted_batches(lengths: list[int], batch_size: int) -> list[list[int]]:
    """Indices grouped into batches of similar prompt length (longest first) to reduce padding."""
    order = sorted(range(len(lengths)), key=lambda i: -lengths[i])
    return [order[i:i + batch_size] for i in range(0, len(order), batch_size)]


def grade(responses: list[str], golds: list[str]) -> list[dict]:
    """correct = the shared training grader (math-verify + normalization), the headline metric.
    exact_match = the answer string equals the gold string (whitespace stripped), the stricter
    metric used by the original GRPO-from-scratch evaluation; reported for comparability."""
    items = []
    for resp, gold in zip(responses, golds):
        pred = extract_xml_answer(resp)
        items.append({"gold": gold, "pred": pred, "correct": is_correct(pred, gold),
                      "exact_match": bool(pred) and pred.strip() == gold.strip(),
                      "format": format_score(resp) > 0})
    return items


def summarize(items: list[dict]) -> dict:
    """Accuracy, exact match, format, empty-prediction and truncation rates over graded items."""
    n = len(items)
    return {"n": n,
            "accuracy": sum(i["correct"] for i in items) / n if n else float("nan"),
            "exact_match_accuracy": sum(i["exact_match"] for i in items) / n if n else float("nan"),
            "format_rate": sum(i["format"] for i in items) / n if n else float("nan"),
            "empty_pred_rate": sum(not i["pred"] for i in items) / n if n else float("nan"),
            "truncated_rate": sum(i.get("truncated", False) for i in items) / n if n else float("nan")}


def default_out_dir(checkpoint: str, out_root: str = "runs") -> str:
    """<checkpoint>/eval for a local checkpoint; runs/eval_<model name>_<timestamp> for a hub name."""
    if os.path.isdir(checkpoint):
        return os.path.join(checkpoint, "eval")
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", checkpoint)
    return os.path.join(out_root, f"eval_{safe}_{datetime.now():%Y%m%d_%H%M%S}")


def greedy_config(model, eos_ids: list[int], pad_id: int, max_new_tokens: int):
    """Greedy decoding with Qwen's sampling and repetition-penalty defaults switched off."""
    gen = copy.deepcopy(model.generation_config)
    gen.do_sample = False
    gen.temperature, gen.top_p, gen.top_k = None, None, None
    gen.repetition_penalty = 1.0
    gen.max_new_tokens = max_new_tokens
    gen.eos_token_id, gen.pad_token_id = eos_ids, pad_id
    return gen


# --------------------------------------------------------------------------
# Generation loop (model-agnostic: works with the tiny CPU test model too)
# --------------------------------------------------------------------------
def run_eval(model, tokenizer, problems: list[tuple[str, str]], batch_size: int, max_new_tokens: int,
             device: torch.device, autocast=None, gen_opts=None) -> tuple[list[dict], dict]:
    """problems = [(question, gold)]. Returns (items in the original order, timing dict).
    gen_opts: train.rollout.GenOptions (O2/O3 generation options), default off.

    Prompts are batched by length to reduce padding. Each batch's time (tokenize, generate,
    decode) is measured between two CUDA synchronizations; grading on the CPU is not timed."""
    from contextlib import nullcontext
    autocast = autocast or nullcontext
    gen_opts = gen_opts or GenOptions()
    eos_ids = build_eos_ids(model.generation_config.eos_token_id, tokenizer.eos_token_id)
    eos_tensor = torch.tensor(eos_ids, device=device)
    gen_cfg = greedy_config(model, eos_ids, tokenizer.pad_token_id, max_new_tokens)
    prompts = [tokenizer.apply_chat_template(build_prompt(q), tokenize=False, add_generation_prompt=True)
               for q, _ in problems]
    lengths = [len(tokenizer(p)["input_ids"]) for p in prompts]

    items: list[dict | None] = [None] * len(problems)
    batch_times, gen_tokens = [], 0
    model.eval()
    for idx in length_sorted_batches(lengths, batch_size):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        enc = tokenizer([prompts[i] for i in idx], return_tensors="pt", padding=True)
        input_ids, attn = enc["input_ids"].to(device), enc["attention_mask"].to(device)
        with torch.no_grad(), autocast(), gen_opts.context():
            out = model.generate(input_ids=input_ids, attention_mask=attn, generation_config=gen_cfg,
                                 **gen_opts.kwargs())
        resp = out[:, input_ids.shape[1]:]
        is_eos = torch.isin(resp, eos_tensor)
        after = (is_eos.long().cumsum(1) - is_eos.long()) > 0
        n_tok = (~after).sum(1).tolist()                    # tokens up to and including the first EOS
        truncated = (is_eos.sum(1) == 0).tolist()
        texts = tokenizer.batch_decode(resp, skip_special_tokens=True)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        batch_times.append(time.perf_counter() - t0)
        gen_tokens += sum(n_tok)
        graded = grade(texts, [problems[i][1] for i in idx])
        for j, i in enumerate(idx):
            items[i] = {"idx": i, "question": problems[i][0], **graded[j], "response": texts[j],
                        "n_tokens": n_tok[j], "truncated": bool(truncated[j])}
    total = sum(batch_times)
    timing = {"generation_s": total, "batches": len(batch_times),
              "time_per_batch_s": total / max(len(batch_times), 1),
              "generated_tokens": gen_tokens, "generation_tok_per_s": gen_tokens / total if total else 0.0,
              "problems_per_s": len(problems) / total if total else 0.0}
    return items, timing


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------
def load_gsm8k(limit: int) -> list[tuple[str, str]]:
    """GSM8K test set as (question, gold answer); the first `limit` problems (0 = all 1,319)."""
    from datasets import load_dataset
    ds = load_dataset(*GSM8K, split="test")
    rows = [(r["question"], gsm8k_gold(r["answer"])) for r in ds]
    return rows[:limit] if limit else rows


def load_model(checkpoint: str, fp16: bool, device: torch.device):
    """Model and left-padded tokenizer for standalone evaluation. Weights are loaded in fp16 in fp16
    mode (no optimizer, so no fp32 master copy is needed); in-training evaluation uses the fp32 policy."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint, dtype=torch.float16 if fp16 else torch.float32).to(device)
    return model, tokenizer


def main(argv=None):
    p = argparse.ArgumentParser(description="Greedy GSM8K evaluation")
    p.add_argument("--checkpoint", required=True, help="HF checkpoint directory or model name")
    p.add_argument("--limit", type=int, default=0, help="first N test problems (0 = all 1,319)")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--out_dir", default=None, help="default: <checkpoint>/eval, or runs/eval_<name>_<time>")
    add_config_args(p)          # --config / --set for max_new_tokens and precision
    args = p.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    fp16 = cfg.precision.mode == "fp16"
    if not torch.cuda.is_available():
        fp16 = False
    device = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")

    t_start = time.perf_counter()
    problems = load_gsm8k(args.limit)
    t_data = time.perf_counter() - t_start
    model, tokenizer = load_model(args.checkpoint, fp16, device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t_load = time.perf_counter() - t_start - t_data

    autocast = (lambda: torch.autocast("cuda", dtype=torch.float16)) if fp16 else None
    items, timing = run_eval(model, tokenizer, problems, args.batch_size, cfg.grpo.max_new_tokens,
                             device, autocast, gen_opts=gen_options(cfg, fp16))
    result = {
        "checkpoint": args.checkpoint, **summarize(items),
        "settings": {"split": "test", "dataset": "/".join(GSM8K), "limit": args.limit,
                     "batch_size": args.batch_size, "max_new_tokens": cfg.grpo.max_new_tokens,
                     "decoding": "greedy", "precision": "fp16" if fp16 else "fp32"},
        "timing": {"dataset_load_s": t_data, "model_load_s": t_load, **timing,
                   "total_s": time.perf_counter() - t_start},
        "env": {"gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                "hostname": socket.gethostname(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                "torch": torch.__version__},
    }
    out_dir = args.out_dir or default_out_dir(args.checkpoint)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "eval.json"), "w") as f:
        json.dump(result, f, indent=2)
    with open(os.path.join(out_dir, "eval_items.jsonl"), "w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    t = result["timing"]
    print(f"GSM8K test | {args.checkpoint} | n {result['n']} | accuracy {100 * result['accuracy']:.1f}% "
          f"(exact match {100 * result['exact_match_accuracy']:.1f}%) | format {100 * result['format_rate']:.1f}% | "
          f"truncated {100 * result['truncated_rate']:.1f}%")
    print(f"model load {t['model_load_s']:.1f}s | generation {t['generation_s']:.1f}s "
          f"({t['generation_tok_per_s']:.0f} tok/s, {t['time_per_batch_s']:.2f} s/batch of {args.batch_size}) | "
          f"total {t['total_s']:.1f}s")
    print(f"wrote {out_dir}/eval.json and eval_items.jsonl", flush=True)
    return result


if __name__ == "__main__":
    main()
