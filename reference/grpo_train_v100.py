"""
GRPO from scratch, adapted for V100s (based on mingyin0312/RLFromScratch).

What changed vs. the original grpo_train_from_scratch.py
  Required for V100 / correctness
    - Precision: bf16 -> fp32 master weights + fp16 autocast + GradScaler (--precision fp16),
      or plain fp32 (--precision fp32) for the comparison run. Logprobs are computed in fp32.
    - LR schedule: max_steps is now the number of steps you actually run (--max_steps),
      so warmup/decay finish inside the run.
    - Data: OpenMathInstruct-2 (problem / expected_answer) instead of GSM8K.
    - Reward: math-verify instead of exact string match; no credit if <answer> tags are missing.
    - Format regex: re.DOTALL so multi-line reasoning can pass.
    - Masks: response mask ends at the first EOS (EOS itself is trained, so the model learns
      to stop); prompt mask comes from the tokenizer, not from pad-token equality.
    - valid_mask off-by-one fixed ([:, 1:] aligns with the shifted labels), and the loss is
      masked so the logged value is meaningful (gradients are unchanged: masked positions
      had zero logprob and no gradient in the original either).
    - Sampling: top_k and repetition_penalty from the model's generation_config are disabled,
      so rollouts are sampled close to the policy whose logprobs we train on.
  Measurement
    - Per-phase timers (with cuda.synchronize) and per-phase peak memory.
    - One metrics reduction per step (replaces the per-PPO-epoch all_reduce used for printing).
    - metrics.jsonl (one line per step), samples.jsonl, config.json, summary.json.
    - On 1 GPU the model is NOT wrapped in DDP (true single-GPU baseline); --force_ddp to wrap.

Intentionally NOT optimized yet (these are the Phase 1 findings to measure, then fix):
    full logits materialized 6x per step, redundant old-logprob forward, HF generate for
    rollouts, full reference model per GPU, 4 gradient syncs per rollout batch.

Run
  1 GPU:   python grpo_train_v100.py --max_steps 20 --precision fp16 --run_name test20_fp16
  N GPUs:  torchrun --standalone --nproc_per_node=N grpo_train_v100.py --max_steps 20 ...
"""
import argparse
import json
import math
import os
import random
import re
import socket
import time
from contextlib import contextmanager, nullcontext
from datetime import datetime

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer
from math_verify import parse, verify


# --------------------------------------
# Arguments
# --------------------------------------
def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_name", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--data_path", default="omi2_grpo_prompts.parquet",
                   help="output of prep_data.py; if missing, a small slice of OMI-2 is streamed")
    p.add_argument("--num_stream_problems", type=int, default=2000)
    p.add_argument("--max_problem_chars", type=int, default=1500)
    p.add_argument("--precision", choices=["fp16", "fp32"], default="fp16")
    p.add_argument("--max_steps", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=4, help="prompts per GPU per step")
    p.add_argument("--K", type=int, default=4, help="rollouts per prompt")
    p.add_argument("--max_new_tokens", type=int, default=256)
    p.add_argument("--ppo_epochs", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--min_lr", type=float, default=1e-6)
    p.add_argument("--warmup_frac", type=float, default=0.1)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--max_grad_norm", type=float, default=0.1)
    p.add_argument("--ppo_clip_range", type=float, default=0.2)
    p.add_argument("--kl_coef", type=float, default=0.005)
    p.add_argument("--top_p", type=float, default=0.9)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out_dir", default="runs")
    p.add_argument("--run_name", default=None)
    p.add_argument("--summary_skip", type=int, default=2,
                   help="exclude the first N steps (warmup) from summary averages")
    p.add_argument("--save_every", type=int, default=0, help="checkpoint every N steps (0 = never)")
    p.add_argument("--force_ddp", action="store_true", help="wrap in DDP even on 1 GPU")
    return p.parse_args()


args = get_args()

# --------------------------------------
# Distributed setup (works with plain `python` or `torchrun`)
# --------------------------------------
dist_on = "RANK" in os.environ and "WORLD_SIZE" in os.environ
if dist_on:
    dist.init_process_group(backend="nccl")
    rank, world_size = dist.get_rank(), dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
else:
    rank, world_size, local_rank = 0, 1, 0
torch.cuda.set_device(local_rank)
device = torch.device("cuda", local_rank)
master = rank == 0
use_ddp = dist_on and (world_size > 1 or args.force_ddp)

seed = args.seed + rank
random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)

use_fp16 = args.precision == "fp16"
autocast = (lambda: torch.autocast("cuda", dtype=torch.float16)) if use_fp16 else nullcontext
K = args.K

# --------------------------------------
# Rewards
# --------------------------------------
SYSTEM_PROMPT = (
    "A conversation between User and Assistant. The user asks a question, and the Assistant solves it.\n"
    "The assistant first thinks about the reasoning process in the mind and then provides the user\n"
    "with the answer. The reasoning process and answer are enclosed within <reasoning> </reasoning> and\n"
    "<answer> </answer> tags, respectively.\n"
    "Example:\n"
    "<reasoning> ... </reasoning>\n"
    "<answer>42</answer>\n"
)
TASK_SPECIFIC_INSTRUCTIONS = (
    "Put only the final answer inside <answer></answer>: a number or a simplified LaTeX "
    "expression such as \\frac{3}{4}, with no units or words."
)
FORMAT_RE = re.compile(r"^\s*<reasoning>.*?</reasoning>\s*<answer>.*?</answer>\s*$", re.DOTALL)


def extract_xml_answer(text: str) -> str:
    if "<answer>" not in text:
        return ""  # no tags -> no correctness credit (prevents format-free reward)
    return text.split("<answer>")[-1].split("</answer>")[0].strip()


def format_score(text: str) -> float:
    return 1.0 if FORMAT_RE.match(text) else 0.0


def is_correct(pred: str, gold: str) -> bool:
    if not pred:
        return False
    try:
        g, p = parse(f"${gold}$"), parse(f"${pred}$")
        return len(g) > 0 and len(p) > 0 and bool(verify(g, p))
    except Exception:
        return False


def get_lr(it, max_steps):
    warmup = max(1, int(args.warmup_frac * max_steps))
    if it < warmup:
        return args.lr * (it + 1) / warmup
    decay_ratio = min(1.0, (it - warmup) / max(1, max_steps - warmup))
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return args.min_lr + coeff * (args.lr - args.min_lr)


# --------------------------------------
# Timing / memory helpers
# --------------------------------------
@contextmanager
def phase(name, times, mems):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    yield
    torch.cuda.synchronize()
    times[name] = times.get(name, 0.0) + time.perf_counter() - t0
    mems[name] = max(mems.get(name, 0.0), torch.cuda.max_memory_allocated() / 1e9)


SUM_KEYS = {"rollout_tokens", "train_tokens"}


def reduce_metrics(m):
    """Average across ranks; sum token counts; max for times and memory (slowest rank sets the pace)."""
    keys = sorted(m)
    if not dist_on:
        out = dict(m)
        out["rollout_imbalance"] = 1.0
        return out
    t = torch.tensor([float(m[k]) for k in keys], dtype=torch.float64, device=device)
    s, mx = t.clone(), t.clone()
    dist.all_reduce(s, op=dist.ReduceOp.SUM)
    dist.all_reduce(mx, op=dist.ReduceOp.MAX)
    out = {}
    for i, k in enumerate(keys):
        if k in SUM_KEYS:
            out[k] = s[i].item()
        elif k.startswith(("t_", "mem_")) or k.endswith("_max"):
            out[k] = mx[i].item()
        else:
            out[k] = s[i].item() / world_size
    i = keys.index("t_rollout")
    out["rollout_imbalance"] = mx[i].item() / max(s[i].item() / world_size, 1e-9)
    return out


# --------------------------------------
# Model & tokenizer
# --------------------------------------
tokenizer = AutoTokenizer.from_pretrained(args.model_name)
tokenizer.padding_side = "left"
if tokenizer.pad_token_id is None:
    tokenizer.pad_token = tokenizer.eos_token

policy = AutoModelForCausalLM.from_pretrained(args.model_name, dtype=torch.float32).to(device)
policy.train()
ref_model = AutoModelForCausalLM.from_pretrained(
    args.model_name, dtype=torch.float16 if use_fp16 else torch.float32).to(device)
ref_model.eval()
for p in ref_model.parameters():
    p.requires_grad = False

gen_cfg = policy.generation_config
eos_ids = gen_cfg.eos_token_id if gen_cfg.eos_token_id is not None else tokenizer.eos_token_id
eos_ids = sorted(set(eos_ids if isinstance(eos_ids, list) else [eos_ids]) | {tokenizer.eos_token_id})
eos_tensor = torch.tensor(eos_ids, device=device)

if use_ddp:
    policy = DDP(policy, device_ids=[local_rank], output_device=local_rank)
policy_core = policy.module if use_ddp else policy

params = {n: p for n, p in policy.named_parameters() if p.requires_grad}
optimizer = torch.optim.AdamW(
    [{"params": [p for p in params.values() if p.dim() >= 2], "weight_decay": args.weight_decay},
     {"params": [p for p in params.values() if p.dim() < 2], "weight_decay": 0.0}],
    lr=args.lr)
optimizer.zero_grad(set_to_none=True)
scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)
n_params = sum(p.numel() for p in policy_core.parameters())


# --------------------------------------
# Data
# --------------------------------------
def load_problems():
    if os.path.exists(args.data_path):
        import pandas as pd
        df = pd.read_parquet(args.data_path, columns=["problem", "expected_answer"])
        rows = list(zip(df["problem"], df["expected_answer"]))
        source = args.data_path
    else:
        from datasets import load_dataset
        stream = load_dataset("nvidia/OpenMathInstruct-2", split="train_1M", streaming=True)
        seen, rows = set(), []
        for r in stream:
            prob, ans = r["problem"], (r["expected_answer"] or "").strip()
            if ans and prob not in seen:
                seen.add(prob)
                rows.append((prob, ans))
            if len(rows) >= args.num_stream_problems:
                break
        source = f"streamed {len(rows)} problems from nvidia/OpenMathInstruct-2 train_1M"
    rows = [(p, str(a)) for p, a in rows if len(p) <= args.max_problem_chars]
    return rows, source


class ProblemDataset(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.rows[i]


def collate_fn(batch):
    prompts, answers = [], []
    for question, answer in batch:
        chat = [
            {"role": "system", "content": SYSTEM_PROMPT + "\n" + TASK_SPECIFIC_INSTRUCTIONS},
            {"role": "user", "content": "What is 2+2?"},
            {"role": "assistant", "content": "<reasoning>To calculate 2+2, we add the numbers: 2 + 2 = 4.</reasoning>\n<answer>4</answer>"},
            {"role": "user", "content": question},
        ]
        prompts.append(tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True))
        answers.append(answer)
    return prompts, answers


rows, data_source = load_problems()
train_data = ProblemDataset(rows)
assert len(train_data) >= args.batch_size * world_size, (
    f"only {len(train_data)} problems; need at least batch_size x world_size = {args.batch_size * world_size}")
sampler = DistributedSampler(train_data, num_replicas=world_size, rank=rank, shuffle=True) if dist_on else None
loader = DataLoader(train_data, batch_size=args.batch_size, sampler=sampler, shuffle=sampler is None,
                    collate_fn=collate_fn, num_workers=args.num_workers, drop_last=True)


def batches():
    epoch = 0
    while True:
        if sampler is not None:
            sampler.set_epoch(epoch)
        for b in loader:
            yield b
        epoch += 1


# --------------------------------------
# Logging setup
# --------------------------------------
run_name = args.run_name or f"{args.precision}_{world_size}gpu_{datetime.now():%Y%m%d_%H%M%S}"
log_dir = os.path.join(args.out_dir, run_name)
if master:
    os.makedirs(log_dir, exist_ok=True)
    props = torch.cuda.get_device_properties(local_rank)
    config = {
        "args": vars(args), "run_name": run_name, "start_time": datetime.now().isoformat(),
        "world_size": world_size, "ddp": use_ddp, "hostname": socket.gethostname(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "slurm_partition": os.environ.get("SLURM_JOB_PARTITION"),
        "gpu": props.name, "gpu_mem_gb": round(props.total_memory / 1e9, 1),
        "compute_capability": list(torch.cuda.get_device_capability(local_rank)),
        "torch": torch.__version__, "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
        "nccl": str(torch.cuda.nccl.version()) if dist_on else None,
        "transformers": transformers.__version__,
        "attn_implementation": getattr(policy_core.config, "_attn_implementation", None),
        "n_params": n_params, "eos_ids": eos_ids, "pad_id": tokenizer.pad_token_id,
        "data_source": data_source, "n_problems": len(train_data),
    }
    with open(os.path.join(log_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    open(os.path.join(log_dir, "metrics.jsonl"), "w").close()
    open(os.path.join(log_dir, "samples.jsonl"), "w").close()
    print(f"run {run_name} | {props.name} x{world_size} | {args.precision} | ddp={use_ddp} | "
          f"{n_params / 1e6:.0f}M params | {len(train_data)} problems | {args.max_steps} steps")
    print(f"per GPU per step: {args.batch_size} prompts x {K} rollouts, max {args.max_new_tokens} new tokens, "
          f"{args.ppo_epochs} PPO epochs")


def token_logprobs(logits, labels):
    """Per-token log-probs of the next token, computed in fp32. [N, T-1]"""
    logits = logits[:, :-1, :].float()
    tgt = labels[:, 1:]
    return -F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1),
                            reduction="none", ignore_index=-100).view(tgt.shape)


# --------------------------------------
# Training loop
# --------------------------------------
records = []
data_iter = batches()
t_prev = time.perf_counter()

for step in range(args.max_steps):
    prompts, answers = next(data_iter)
    t_data = time.perf_counter() - t_prev
    times, mems = {}, {}
    torch.cuda.synchronize()
    t_step0 = time.perf_counter()

    # ---- prompt tokenization ----
    with phase("prep", times, mems):
        enc = tokenizer(prompts, return_tensors="pt", padding=True)
        input_ids = enc["input_ids"].to(device)
        prompt_mask = enc["attention_mask"].to(device)
        B, prompt_len = input_ids.shape

    # ---- rollouts: K samples per prompt ----
    with phase("rollout", times, mems):
        policy.eval()
        with torch.no_grad(), autocast():
            gens = policy_core.generate(
                input_ids=input_ids, attention_mask=prompt_mask,
                max_new_tokens=args.max_new_tokens, do_sample=True, num_return_sequences=K,
                top_p=args.top_p, temperature=args.temperature, top_k=0, repetition_penalty=1.0,
                eos_token_id=eos_ids, pad_token_id=tokenizer.pad_token_id,
            )  # [B*K, prompt_len + resp_len], rows i*K..i*K+K-1 belong to prompt i
        policy.train()
        resp = gens[:, prompt_len:]
        is_eos = torch.isin(resp, eos_tensor)
        after_eos = (is_eos.long().cumsum(dim=1) - is_eos.long()) > 0  # strictly after the first EOS
        resp_mask = (~after_eos).long()                                 # keeps the EOS token itself
        attn_mask = torch.cat([prompt_mask.repeat_interleave(K, dim=0), resp_mask], dim=1)
        action_mask = torch.cat([torch.zeros_like(prompt_mask).repeat_interleave(K, dim=0), resp_mask], dim=1)
        labels = gens.clone()
        labels[action_mask == 0] = -100

    # ---- old-policy logprobs (redundant with PPO epoch 0: kept on purpose for the baseline) ----
    with phase("old_logprobs", times, mems):
        policy.eval()
        with torch.no_grad():
            with autocast():
                logits = policy(gens, attention_mask=attn_mask, use_cache=False).logits
            logprobs_old = token_logprobs(logits, labels).view(B, K, -1)
            del logits
        policy.train()

    # ---- reference logprobs ----
    with phase("ref_logprobs", times, mems):
        with torch.no_grad():
            with autocast():
                logits = ref_model(gens, attention_mask=attn_mask, use_cache=False).logits
            logprobs_ref = token_logprobs(logits, labels).view(B, K, -1)
            del logits

    # ---- rewards & group-relative advantages (CPU) ----
    with phase("reward", times, mems):
        texts = tokenizer.batch_decode(resp, skip_special_tokens=True)
        golds = [a for a in answers for _ in range(K)]
        preds = [extract_xml_answer(t) for t in texts]
        fmt = [format_score(t) for t in texts]
        cor = [2.0 if is_correct(p, g) else 0.0 for p, g in zip(preds, golds)]
        rewards = torch.tensor([f + c for f, c in zip(fmt, cor)], dtype=torch.float32).view(B, K)
        std = rewards.std(dim=-1, keepdim=True)
        zero_adv_frac = (std.squeeze(-1) < 1e-6).float().mean().item()
        adv = ((rewards - rewards.mean(dim=-1, keepdim=True)) / std.clamp_min(1e-6)).to(device)
        adv = adv.unsqueeze(2).expand_as(logprobs_ref)
        valid_mask = action_mask[:, 1:].float().view(B, K, -1)  # aligned with shifted labels
        count = valid_mask.sum(dim=-1).clamp_min(1.0)

    # ---- PPO updates ----
    lr = get_lr(step, args.max_steps)
    for g in optimizer.param_groups:
        g["lr"] = lr
    loss_sum, norms, skipped = 0.0, [], 0
    with phase("update", times, mems):
        for ppo_epoch in range(args.ppo_epochs):
            with autocast():
                logits = policy(gens, attention_mask=attn_mask, use_cache=False).logits
            logprobs_new = token_logprobs(logits, labels).view(B, K, -1)
            del logits
            ratio = torch.exp(logprobs_new - logprobs_old)
            ratio_clipped = torch.clamp(ratio, 1.0 - args.ppo_clip_range, 1.0 + args.ppo_clip_range)
            ppo_obj = torch.min(ratio * adv, ratio_clipped * adv)
            log_ratio_ref = logprobs_ref - logprobs_new
            kl = torch.exp(log_ratio_ref) - log_ratio_ref - 1
            per_resp = ((ppo_obj - args.kl_coef * kl) * valid_mask).sum(dim=-1) / count
            loss = -per_resp.mean()

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), max_norm=args.max_grad_norm)
            finite = bool(torch.isfinite(norm).item())
            if finite or use_fp16:          # GradScaler skips non-finite steps by itself
                scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            loss_sum += loss.item()
            if finite:
                norms.append(norm.item())
            else:
                skipped += 1

    torch.cuda.synchronize()
    t_step = time.perf_counter() - t_step0

    # ---- metrics (outside timed region) ----
    resp_lens = resp_mask.sum(dim=1).float()
    local = {
        "reward": rewards.mean().item(),
        "format": sum(fmt) / len(fmt),
        "correct": sum(c > 0 for c in cor) / len(cor),
        "zero_adv_frac": zero_adv_frac,
        "loss": loss_sum / args.ppo_epochs,
        "grad_norm": sum(norms) / len(norms) if norms else float("nan"),
        "skipped_updates": skipped,
        "resp_len_mean": resp_lens.mean().item(),
        "resp_len_max": resp_lens.max().item(),
        "truncated_frac": (is_eos.sum(dim=1) == 0).float().mean().item(),
        "pad_efficiency": (resp_lens.sum() / resp_mask.numel()).item(),  # useful decode slots / all slots
        "rollout_tokens": resp_lens.sum().item(),
        "train_tokens": attn_mask.sum().item() * args.ppo_epochs,
        "t_data": t_data, "t_step": t_step, "t_other": t_step - sum(times.values()),
        **{f"t_{k}": v for k, v in times.items()},
        **{f"mem_{k}": v for k, v in mems.items()},
        "mem_peak": max(mems.values()),
    }
    m = reduce_metrics(local)
    m["rollout_tok_per_s"] = m["rollout_tokens"] / max(m["t_rollout"], 1e-9)
    m["train_tok_per_s"] = m["train_tokens"] / max(m["t_update"], 1e-9)
    m.update(step=step, lr=lr, scale=scaler.get_scale() if use_fp16 else 1.0)

    if master:
        records.append(m)
        with open(os.path.join(log_dir, "metrics.jsonl"), "a") as f:
            f.write(json.dumps(m) + "\n")
        with open(os.path.join(log_dir, "samples.jsonl"), "a") as f:
            f.write(json.dumps({"step": step, "gold": golds[0], "pred": preds[0], "format": fmt[0],
                                "correct": cor[0] > 0, "response": texts[0][:1500]}) + "\n")
        frac = {k: 100 * m[f"t_{k}"] / m["t_step"] for k in ["rollout", "old_logprobs", "ref_logprobs", "reward", "update"]}
        print(f"step {step + 1:3d}/{args.max_steps} | reward {m['reward']:.2f} fmt {m['format']:.2f} "
              f"acc {m['correct']:.2f} zero-adv {m['zero_adv_frac']:.2f} | loss {m['loss']:+.4f} "
              f"gnorm {m['grad_norm']:.3f} scale {m['scale']:.0f} skip {int(m['skipped_updates'])} | "
              f"{m['t_step']:.1f}s (roll {frac['rollout']:.0f}% old {frac['old_logprobs']:.0f}% "
              f"ref {frac['ref_logprobs']:.0f}% rew {frac['reward']:.0f}% upd {frac['update']:.0f}%) | "
              f"{m['rollout_tok_per_s']:.0f} roll tok/s | len {m['resp_len_mean']:.0f} trunc {m['truncated_frac']:.2f} | "
              f"peak {m['mem_peak']:.1f} GB", flush=True)

    if args.save_every and master and (step + 1) % args.save_every == 0:
        ckpt = os.path.join(log_dir, f"ckpt_step{step + 1}")
        policy_core.save_pretrained(ckpt)
        tokenizer.save_pretrained(ckpt)
    t_prev = time.perf_counter()


# --------------------------------------
# Summary + smoke-test verdict
# --------------------------------------
if master and records:
    skip = args.summary_skip if len(records) > args.summary_skip else 0
    rs = records[skip:]

    def mean(k, recs=rs):
        vals = [r[k] for r in recs if not (isinstance(r[k], float) and math.isnan(r[k]))]
        return sum(vals) / len(vals) if vals else float("nan")

    phase_names = ["prep", "rollout", "old_logprobs", "ref_logprobs", "reward", "update", "other"]
    head, tail = records[:5], records[-5:]
    gpu_mem = torch.cuda.get_device_properties(local_rank).total_memory / 1e9
    summary = {
        "run_name": run_name, "steps": len(records), "summary_excludes_first_steps": skip,
        "step_time_s": mean("t_step"), "data_wait_s": mean("t_data"),
        "phase_time_s": {p: mean(f"t_{p}") for p in phase_names},
        "phase_frac": {p: mean(f"t_{p}") / mean("t_step") for p in phase_names},
        "rollout_tok_per_s": mean("rollout_tok_per_s"), "train_tok_per_s": mean("train_tok_per_s"),
        "rollout_imbalance": mean("rollout_imbalance"),
        "peak_mem_gb": max(r["mem_peak"] for r in records), "gpu_mem_gb": gpu_mem,
        "peak_mem_by_phase_gb": {p: max(r.get(f"mem_{p}", 0.0) for r in records) for p in phase_names[:-1]},
        "skipped_updates": int(sum(r["skipped_updates"] for r in records)),
        "total_updates": len(records) * args.ppo_epochs,
        "final_scale": records[-1]["scale"],
        "nonfinite_loss_steps": sum(1 for r in records if not math.isfinite(r["loss"])),
        "reward_first5": mean("reward", head), "reward_last5": mean("reward", tail),
        "format_first5": mean("format", head), "format_last5": mean("format", tail),
        "correct_first5": mean("correct", head), "correct_last5": mean("correct", tail),
        "zero_adv_frac": mean("zero_adv_frac"), "truncated_frac": mean("truncated_frac"),
        "resp_len_mean": mean("resp_len_mean"), "pad_efficiency": mean("pad_efficiency"),
    }
    with open(os.path.join(log_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    def verdict(ok):
        return "PASS" if ok else "CHECK"

    skip_rate = summary["skipped_updates"] / summary["total_updates"]
    print("\n================ summary ================")
    print(f"step time {summary['step_time_s']:.1f}s (excluding first {skip} steps) | "
          f"rollout {summary['rollout_tok_per_s']:.0f} tok/s | train {summary['train_tok_per_s']:.0f} tok/s")
    print("time by phase: " + ", ".join(f"{p} {100 * summary['phase_frac'][p]:.0f}%" for p in phase_names))
    print("peak memory by phase (GB): " + ", ".join(f"{p} {v:.1f}" for p, v in summary["peak_mem_by_phase_gb"].items()))
    print(f"reward {summary['reward_first5']:.2f} -> {summary['reward_last5']:.2f} | "
          f"format {summary['format_first5']:.2f} -> {summary['format_last5']:.2f} | "
          f"accuracy {summary['correct_first5']:.2f} -> {summary['correct_last5']:.2f}")
    print("\n------------- smoke test -------------")
    print(f"[{verdict(summary['nonfinite_loss_steps'] == 0)}] no NaN/inf loss "
          f"({summary['nonfinite_loss_steps']} bad steps)")
    print(f"[{verdict(skip_rate <= 0.10)}] skipped updates {summary['skipped_updates']}/{summary['total_updates']} "
          f"({100 * skip_rate:.0f}%; occasional skips are normal in fp16)"
          + (f" | final loss scale {summary['final_scale']:.0f}" if use_fp16 else ""))
    print(f"[{verdict(summary['peak_mem_gb'] < 0.9 * gpu_mem)}] peak memory {summary['peak_mem_gb']:.1f} / {gpu_mem:.0f} GB")
    print(f"[{verdict(summary['format_last5'] >= summary['format_first5'])}] format reward not falling "
          f"({summary['format_first5']:.2f} -> {summary['format_last5']:.2f}; correctness may stay flat in 20 steps)")
    print(f"\nlogs: {log_dir}/ (config.json, metrics.jsonl, samples.jsonl, summary.json)")

if dist_on:
    dist.barrier()
    dist.destroy_process_group()
