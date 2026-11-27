"""One GRPO step, phase by phase (ported from reference/grpo_train_v100.py, lines 366-482).

Phases (each CUDA-synchronized and labelled grpo/<phase> for torch.profiler):
  prep -> rollout -> old_logprobs -> ref_logprobs -> reward -> update

parallel.reuse_epoch0_logprobs (O1): skip the old_logprobs phase. The rollout policy's log-probs are taken
from the update's own first forward (detached), per micro-batch, and reused by later PPO epochs. Exact:
before the first optimizer step the update runs the same weights on the same sequences (no dropout in
Qwen2.5), so the separate no-grad pass computes the same numbers. With ppo_epochs = 1 the ratio is then
exactly 1 and the gradient is A * grad(log pi), as before. Entropy moves into that first forward.

Micro-batching (parallel.micro_batch_seqs = m > 0): the B*K rollout sequences are processed m at a
time in the logprob passes and in every PPO epoch. Each epoch is still ONE optimizer step: micro-batch
losses are -sum(per_response)/N_rank, so they add up to the full-batch loss, and gradients accumulate.
Under DDP all but the last micro-batch run inside no_sync(), so there is one all-reduce per epoch, and
DDP's average over ranks (equal N_rank) gives the mean over the global batch: the same objective as on
one GPU. m = 0 processes all sequences at once (the reference behavior).
"""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Any, Callable

import torch
from torch.profiler import record_function

from profiling.timers import PhaseTimer, StepTimer
from train.advantages import group_advantages
from train.distributed import DistState
from train.logprobs import token_logprobs, token_logprobs_and_entropy
from train.loss import add_stats, grpo_loss_stats, grpo_per_response, stats_to_local
from train.rewards import combine_rewards, score_texts
from train.rollout import GenOptions, build_masks, generate, valid_mask_from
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
    ref_model: torch.nn.Module | None   # None when kl_coef == 0 (no KL term, no reference pass)
    tokenizer: Any
    optimizer: torch.optim.Optimizer
    scaler: torch.amp.GradScaler
    eos_ids: list[int]
    eos_tensor: torch.Tensor
    autocast: Callable
    fp16: bool
    gen_opts: GenOptions = field(default_factory=GenOptions)   # O2/O3 generation options


def check_unimplemented(cfg) -> None:
    """Fail early on options whose implementation lands in a later milestone."""
    todo = {
        "memory.chunked_logprobs": (cfg.memory.chunked_logprobs, "P3 (Nov 15)"),
        "parallel.length_aware": (cfg.parallel.length_aware, "S2 (stretch)"),
    }
    on = [f"{k} ({m})" for k, (v, m) in todo.items() if v]
    if on:
        raise NotImplementedError("not implemented yet: " + ", ".join(on))


def micro_slices(n_rows: int, micro: int) -> list[slice]:
    """Row slices of size `micro` (0 or >= n_rows: one slice with everything)."""
    if micro <= 0 or micro >= n_rows:
        return [slice(0, n_rows)]
    return [slice(s, min(s + micro, n_rows)) for s in range(0, n_rows, micro)]


def grpo_step(ctx: StepContext, prompts: list[str], answers: list[str], step: int) -> tuple[dict, dict]:
    """Run one GRPO step. Returns (local per-rank metrics, one sample for samples.jsonl)."""
    cfg, dev = ctx.cfg, ctx.st.device
    g = cfg.grpo
    K = g.K
    autocast = ctx.autocast
    timed = cfg.profiling.level != "minimal"     # minimal: no per-phase syncs, only t_step
    times, mems, sub = {}, {}, {}
    mem_base, mem_res = {}, {}                    # per phase: allocated at entry, allocator reserved peak
    pin = cfg.data.pin_memory and dev.type == "cuda"

    def phase(name):
        return _Phase(name, times, mems, dev, timed, bases=mem_base, reserved=mem_res)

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
                            ctx.tokenizer.pad_token_id, autocast, ctx.gen_opts)
            ctx.policy.train()
            masks = build_masks(gens, prompt_mask, prompt_len, K, ctx.eos_tensor)
            attn_mask, labels = masks.attn_mask, masks.labels

        n_rows = gens.shape[0]                                # B * K sequences on this rank
        slices = micro_slices(n_rows, cfg.parallel.micro_batch_seqs)

        # ---- old-policy logprobs (redundant with PPO epoch 0: skipped when reuse_epoch0_logprobs) ----
        # the same log_softmax also gives the policy entropy over the response tokens (no extra pass);
        # minimal level (overhead baseline) skips the entropy diagnostic entirely
        with_entropy = timed
        reuse_old = cfg.parallel.reuse_epoch0_logprobs
        logprobs_old, entropy = None, None
        if not reuse_old:
            with phase("old_logprobs"):
                ctx.policy.eval()
                lp_parts, ent_parts = [], []
                with torch.no_grad():
                    for sl in slices:
                        with autocast():
                            logits = ctx.policy(gens[sl], attention_mask=attn_mask[sl], use_cache=False).logits
                        if with_entropy:
                            lp, ent = token_logprobs_and_entropy(logits, labels[sl])
                            ent_parts.append(ent)
                        else:
                            lp = token_logprobs(logits, labels[sl])
                        lp_parts.append(lp)
                        del logits
                logprobs_old = torch.cat(lp_parts).view(B, K, -1)
                entropy = torch.cat(ent_parts) if with_entropy else None
                ctx.policy.train()

        # ---- reference logprobs (skipped without a KL term: no reference model is loaded) ----
        logprobs_ref = None
        if ctx.ref_model is not None:
            with phase("ref_logprobs"):
                lp_parts = []
                with torch.no_grad():
                    for sl in slices:
                        with autocast():
                            logits = ctx.ref_model(gens[sl], attention_mask=attn_mask[sl], use_cache=False).logits
                        lp_parts.append(token_logprobs(logits, labels[sl]))
                        del logits
                logprobs_ref = torch.cat(lp_parts).view(B, K, -1)

        # ---- rewards & group-relative advantages (CPU) ----
        with phase("reward"):
            with subphase("decode"):
                texts = ctx.tokenizer.batch_decode(masks.resp, skip_special_tokens=True)
            with subphase("grade"):
                golds = [a for a in answers for _ in range(K)]
                fmt, cor, preds = score_texts(texts, golds)
            with subphase("advantages"):
                rewards = torch.tensor(combine_rewards(fmt, cor, cfg.grpo.format_reward),
                                       dtype=torch.float32).view(B, K)
                adv_bk, zero_adv_frac = group_advantages(rewards)
                adv = adv_bk.to(dev).reshape(n_rows)                       # one advantage per sequence
                valid_mask = valid_mask_from(masks.action_mask, B, K)

        # ---- PPO updates ----
        lr = get_lr(step, cfg.run.max_steps, cfg.optim.lr, cfg.optim.min_lr, cfg.optim.warmup_frac)
        for grp in ctx.optimizer.param_groups:
            grp["lr"] = lr
        loss_sum, norms, skipped = 0.0, [], 0
        lp_old_rows = logprobs_old.view(n_rows, -1) if logprobs_old is not None else None
        reused_old = [None] * len(slices)    # reuse_epoch0_logprobs: epoch-0 log-probs per micro-batch
        ent_parts = []
        lp_ref_rows = logprobs_ref.view(n_rows, -1) if logprobs_ref is not None else None

        def ref_slice(sl):
            return lp_ref_rows[sl] if lp_ref_rows is not None else None
        valid_rows = valid_mask.view(n_rows, -1)
        ppo_stats = None
        with phase("update"):
            for epoch in range(g.ppo_epochs):
                last_epoch = epoch == g.ppo_epochs - 1
                loss = torch.zeros((), device=dev)
                for j, sl in enumerate(slices):
                    accumulate = j < len(slices) - 1
                    sync_ctx = ctx.policy.no_sync() if (accumulate and ctx.st.use_ddp) else nullcontext()
                    with sync_ctx:
                        with autocast():
                            logits = ctx.policy(gens[sl], attention_mask=attn_mask[sl], use_cache=False).logits
                        logprobs_new = token_logprobs(logits, labels[sl])
                        if reuse_old and epoch == 0:
                            # old-policy log-probs = this forward, before any optimizer step (exact)
                            reused_old[j] = logprobs_new.detach()
                            if with_entropy:            # the diagnostic the skipped pass used to compute
                                _, ent = token_logprobs_and_entropy(logits.detach(), labels[sl])
                                ent_parts.append(ent)
                        lp_old_mb = reused_old[j] if reuse_old else lp_old_rows[sl]
                        del logits
                        per_resp = grpo_per_response(logprobs_new, lp_old_mb, ref_slice(sl), adv[sl],
                                                     valid_rows[sl], g.clip_range, g.kl_coef)
                        # one slice: exactly the reference's -mean; several: shares of the same mean
                        loss_mb = -per_resp.mean() if len(slices) == 1 else -per_resp.sum() / n_rows
                        ctx.scaler.scale(loss_mb).backward()
                    loss = loss + loss_mb.detach()
                    if last_epoch:
                        ppo_stats = add_stats(ppo_stats, grpo_loss_stats(
                            logprobs_new.detach(), lp_old_mb, ref_slice(sl), adv[sl],
                            valid_rows[sl], g.clip_range))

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
    if reuse_old and with_entropy:
        entropy = torch.cat(ent_parts)

    # ---- metrics (outside timed region) ----
    resp_mask, is_eos = masks.resp_mask, masks.is_eos
    resp_lens = resp_mask.sum(dim=1).float()
    prompt_lens = prompt_mask.sum(dim=1).float()
    valid_flat = valid_mask.reshape(n_rows, -1)
    local = {
        "reward": rewards.mean().item(),
        "reward_std_in_group": rewards.std(dim=-1).mean().item(),
        "reward_min": rewards.min().item(),
        "reward_max": rewards.max().item(),
        "adv_std": adv_bk.std().item(),
        "adv_abs_mean": adv_bk.abs().mean().item(),
        "adv_pos_frac": (adv_bk > 0).float().mean().item(),
        **stats_to_local(ppo_stats),          # pol_* sums: ratios are formed after the cross-rank sum
        "prompt_len_mean": prompt_lens.mean().item(),
        "prompt_len_max": prompt_lens.max().item(),
        "resp_len_min": resp_lens.min().item(),
        "micro_batches": float(len(slices)),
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
    if entropy is not None:
        local["pol_entropy_sum"] = (entropy * valid_flat).sum().item()
    # generation cost per token step: generate() runs one forward pass per generated column for ALL rows
    # until the longest response ends, so decode steps = generated width, not the mean response length
    # (pad_efficiency = mean length / decode steps). Computed here, after t_step: no sync inside timers.
    decode_steps = resp_mask.shape[1]
    local["decode_steps_max"] = float(decode_steps)          # *_max: the slowest rank sets the pace
    local["seq_len_max"] = float(gens.shape[1])               # prompt (padded) + generated width
    if timed:
        local["ms_per_decode_step"] = 1000.0 * times["rollout"] / max(decode_steps, 1)
    if timed:
        local.update({
            "t_other": t_step - sum(times.values()),   # per rank, before reduction; sub-phases excluded
            **{f"t_{k}": v for k, v in times.items()},
            **{f"t_{k}": v for k, v in sub.items()},
            **{f"mem_{k}": v for k, v in mems.items()},
            **{f"mem_base_{k}": v for k, v in mem_base.items()},
            **{f"mem_reserved_{k}": v for k, v in mem_res.items()},
            "mem_peak": max(mems.values()),
        })
    sample = {"step": step, "gold": golds[0], "pred": preds[0], "format": fmt[0],
              "correct": cor[0] > 0, "response": texts[0][:1500]}
    return local, sample


class _Phase:
    """PhaseTimer + torch.profiler label in one context manager."""

    def __init__(self, name, times, mems, device, enabled=True, bases=None, reserved=None):
        self.timer = PhaseTimer(name, times, mems, device, enabled=enabled, bases=bases, reserved=reserved)
        self.label = record_function(f"grpo/{name}")

    def __enter__(self):
        self.timer.__enter__()
        self.label.__enter__()
        return self

    def __exit__(self, *exc):
        self.label.__exit__(*exc)
        return self.timer.__exit__(*exc)
