"""One GRPO step, phase by phase (ported from reference/grpo_train_v100.py, lines 366-482).

Phases (each CUDA-synchronized and labelled grpo/<phase> for torch.profiler):
  prep -> rollout -> old_logprobs -> ref_logprobs -> reward -> update
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import torch
from torch.profiler import record_function

from profiling.timers import PhaseTimer, StepTimer
from train.advantages import group_advantages
from train.distributed import DistState
from train.logprobs import token_logprobs
from train.loss import grpo_loss
from train.rewards import score_texts
from train.rollout import build_masks, generate, valid_mask_from
from train.schedule import get_lr

PHASES = ["prep", "rollout", "old_logprobs", "ref_logprobs", "reward", "update"]
# breakdown of prep and reward; reported as t_<name> but NOT part of sum(PHASES), so t_other is unaffected
SUB_PHASES = ["tokenize", "h2d", "decode", "grade", "advantages"]


def build_optimizer(model: torch.nn.Module, cfg) -> torch.optim.Optimizer:
    """AdamW; weight decay only on parameters with dim >= 2 (matrices, embeddings)."""
    params = [p for p in model.parameters() if p.requires_grad]
    return torch.optim.AdamW(
        [{"params": [p for p in params if p.dim() >= 2], "weight_decay": cfg.optim.weight_decay},
         {"params": [p for p in params if p.dim() < 2], "weight_decay": 0.0}],
        lr=cfg.optim.lr)


@dataclass
class StepContext:
    cfg: Any
    st: DistState
    policy: torch.nn.Module        # DDP wrapper when use_ddp, else the model itself
    policy_core: torch.nn.Module   # the underlying HF model (generate goes through this)
    ref_model: torch.nn.Module
    tokenizer: Any
    optimizer: torch.optim.Optimizer
    scaler: torch.amp.GradScaler
    eos_ids: list[int]
    eos_tensor: torch.Tensor
    autocast: Callable
    fp16: bool


def check_unimplemented(cfg) -> None:
    """Fail early on options whose implementation lands in a later milestone."""
    todo = {
        "memory.chunked_logprobs": (cfg.memory.chunked_logprobs, "P3 (Nov 15)"),
        "parallel.reuse_epoch0_logprobs": (cfg.parallel.reuse_epoch0_logprobs, "O1 (optional)"),
        "parallel.micro_batch_seqs": (cfg.parallel.micro_batch_seqs != 0, "S1 (stretch)"),
        "parallel.length_aware": (cfg.parallel.length_aware, "S2 (stretch)"),
    }
    on = [f"{k} ({m})" for k, (v, m) in todo.items() if v]
    if on:
        raise NotImplementedError("not implemented yet: " + ", ".join(on))


def grpo_step(ctx: StepContext, prompts: list[str], answers: list[str], step: int) -> tuple[dict, dict]:
    """Run one GRPO step. Returns (local per-rank metrics, one sample for samples.jsonl)."""
    cfg, dev = ctx.cfg, ctx.st.device
    g = cfg.grpo
    K = g.K
    autocast = ctx.autocast
    timed = cfg.profiling.level != "minimal"     # minimal: no per-phase syncs, only t_step
    times, mems, sub = {}, {}, {}
    pin = cfg.data.pin_memory and dev.type == "cuda"

    def phase(name):
        return _Phase(name, times, mems, dev, timed)

    def subphase(name):
        return PhaseTimer(name, sub, None, dev, enabled=timed)

    with StepTimer(dev) as step_timer:
        # ---- prompt tokenization + host-to-GPU copy ----
        with phase("prep"):
            with subphase("tokenize"):
                enc = ctx.tokenizer(prompts, return_tensors="pt", padding=True)
                input_ids, prompt_mask = enc["input_ids"], enc["attention_mask"]
                if pin:
                    input_ids, prompt_mask = input_ids.pin_memory(), prompt_mask.pin_memory()
            with subphase("h2d"):
                input_ids = input_ids.to(dev, non_blocking=pin)
                prompt_mask = prompt_mask.to(dev, non_blocking=pin)
            B, prompt_len = input_ids.shape

        # ---- rollouts: K samples per prompt ----
        with phase("rollout"):
            ctx.policy.eval()
            gens = generate(ctx.policy_core, input_ids, prompt_mask, cfg, ctx.eos_ids,
                            ctx.tokenizer.pad_token_id, autocast)
            ctx.policy.train()
            masks = build_masks(gens, prompt_mask, prompt_len, K, ctx.eos_tensor)
            attn_mask, labels = masks.attn_mask, masks.labels

        # ---- old-policy logprobs (redundant with PPO epoch 0: kept on purpose for the baseline) ----
        with phase("old_logprobs"):
            ctx.policy.eval()
            with torch.no_grad():
                with autocast():
                    logits = ctx.policy(gens, attention_mask=attn_mask, use_cache=False).logits
                logprobs_old = token_logprobs(logits, labels).view(B, K, -1)
                del logits
            ctx.policy.train()

        # ---- reference logprobs ----
        with phase("ref_logprobs"):
            with torch.no_grad():
                with autocast():
                    logits = ctx.ref_model(gens, attention_mask=attn_mask, use_cache=False).logits
                logprobs_ref = token_logprobs(logits, labels).view(B, K, -1)
                del logits

        # ---- rewards & group-relative advantages (CPU) ----
        with phase("reward"):
            with subphase("decode"):
                texts = ctx.tokenizer.batch_decode(masks.resp, skip_special_tokens=True)
            with subphase("grade"):
                golds = [a for a in answers for _ in range(K)]
                fmt, cor, preds = score_texts(texts, golds)
            with subphase("advantages"):
                rewards = torch.tensor([f + c for f, c in zip(fmt, cor)], dtype=torch.float32).view(B, K)
                adv, zero_adv_frac = group_advantages(rewards)
                adv = adv.to(dev).unsqueeze(2).expand_as(logprobs_ref)
                valid_mask = valid_mask_from(masks.action_mask, B, K)

        # ---- PPO updates ----
        lr = get_lr(step, cfg.run.max_steps, cfg.optim.lr, cfg.optim.min_lr, cfg.optim.warmup_frac)
        for grp in ctx.optimizer.param_groups:
            grp["lr"] = lr
        loss_sum, norms, skipped = 0.0, [], 0
        with phase("update"):
            for _ in range(g.ppo_epochs):
                with autocast():
                    logits = ctx.policy(gens, attention_mask=attn_mask, use_cache=False).logits
                logprobs_new = token_logprobs(logits, labels).view(B, K, -1)
                del logits
                loss = grpo_loss(logprobs_new, logprobs_old, logprobs_ref, adv, valid_mask,
                                 g.clip_range, g.kl_coef)

                ctx.scaler.scale(loss).backward()
                ctx.scaler.unscale_(ctx.optimizer)
                norm = torch.nn.utils.clip_grad_norm_(ctx.policy.parameters(), max_norm=cfg.optim.max_grad_norm)
                finite = bool(torch.isfinite(norm).item())
                if finite or ctx.fp16:          # GradScaler skips non-finite steps by itself
                    ctx.scaler.step(ctx.optimizer)
                ctx.scaler.update()
                ctx.optimizer.zero_grad(set_to_none=True)
                loss_sum += loss.item()
                if finite:
                    norms.append(norm.item())
                else:
                    skipped += 1

    t_step = step_timer.elapsed

    # ---- metrics (outside timed region) ----
    resp_mask, is_eos = masks.resp_mask, masks.is_eos
    resp_lens = resp_mask.sum(dim=1).float()
    local = {
        "reward": rewards.mean().item(),
        "format": sum(fmt) / len(fmt),
        "correct": sum(c > 0 for c in cor) / len(cor),
        "zero_adv_frac": zero_adv_frac,
        "loss": loss_sum / g.ppo_epochs,
        "grad_norm": sum(norms) / len(norms) if norms else float("nan"),
        "skipped_updates": skipped,
        "resp_len_mean": resp_lens.mean().item(),
        "resp_len_max": resp_lens.max().item(),
        "truncated_frac": (is_eos.sum(dim=1) == 0).float().mean().item(),
        "pad_efficiency": (resp_lens.sum() / resp_mask.numel()).item(),  # useful decode slots / all slots
        "rollout_tokens": resp_lens.sum().item(),
        "train_tokens": attn_mask.sum().item() * g.ppo_epochs,
        "t_step": t_step,
        "lr": lr,
    }
    if timed:
        local.update({
            "t_other": t_step - sum(times.values()),   # per rank, before reduction; sub-phases excluded
            **{f"t_{k}": v for k, v in times.items()},
            **{f"t_{k}": v for k, v in sub.items()},
            **{f"mem_{k}": v for k, v in mems.items()},
            "mem_peak": max(mems.values()),
        })
    sample = {"step": step, "gold": golds[0], "pred": preds[0], "format": fmt[0],
              "correct": cor[0] > 0, "response": texts[0][:1500]}
    return local, sample


class _Phase:
    """PhaseTimer + torch.profiler label in one context manager."""

    def __init__(self, name, times, mems, device, enabled=True):
        self.timer = PhaseTimer(name, times, mems, device, enabled=enabled)
        self.label = record_function(f"grpo/{name}")

    def __enter__(self):
        self.timer.__enter__()
        self.label.__enter__()
        return self

    def __exit__(self, *exc):
        self.label.__exit__(*exc)
        return self.timer.__exit__(*exc)
