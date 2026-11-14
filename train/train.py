"""GRPO training entry point.

  1 GPU:   python -m train.train --config configs/single_gpu.yaml --set run.max_steps=20
  N GPUs:  torchrun --standalone --nproc_per_node=N -m train.train --config configs/ddp_2gpu.yaml

Setup order (seed -> tokenizer -> policy -> reference -> DDP -> optimizer -> data) follows
reference/grpo_train_v100.py so the RNG state, and therefore the data order and the first
rollouts, match the reference on the parity check.
"""
from __future__ import annotations

import argparse
import os
import time

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from torch.utils.data import DataLoader

from data.dataset import ProblemDataset, make_collate
from data.samplers import infinite_batches, make_sampler
from profiling.logger import (RunLogger, collect_env, default_run_name, print_summary, step_line,
                              summarize)
from train.config import add_config_args, load_config, to_dict
from train.distributed import reduce_metrics, seed_everything, setup, teardown, wrap_ddp
from train.precision import autocast_ctx, make_scaler, policy_dtype, ref_dtype, use_fp16
from train.rollout import build_eos_ids
from train.step import StepContext, build_optimizer, check_unimplemented, grpo_step


def load_models(cfg, device):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(cfg.model.name)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    policy = AutoModelForCausalLM.from_pretrained(cfg.model.name, dtype=policy_dtype()).to(device)
    policy.train()
    ref_model = AutoModelForCausalLM.from_pretrained(cfg.model.name, dtype=ref_dtype(cfg)).to(device)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad = False
    return tokenizer, policy, ref_model


def save_checkpoint(model, tokenizer, path: str) -> None:
    model.save_pretrained(path)
    tokenizer.save_pretrained(path)


def main(argv=None):
    args = add_config_args(argparse.ArgumentParser(description=__doc__.splitlines()[0])).parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    check_unimplemented(cfg)

    st = setup(cfg)
    seed_everything(cfg.run.seed + st.rank)
    fp16 = use_fp16(cfg)
    if fp16 and st.device.type != "cuda":
        raise RuntimeError("precision.mode=fp16 needs a GPU; use --set precision.mode=fp32 on CPU")

    # ---- models ----
    tokenizer, policy, ref_model = load_models(cfg, st.device)
    eos_ids = build_eos_ids(policy.generation_config.eos_token_id, tokenizer.eos_token_id)
    eos_tensor = torch.tensor(eos_ids, device=st.device)
    policy_core = policy
    policy = wrap_ddp(policy, cfg, st)
    optimizer = build_optimizer(policy, cfg)
    optimizer.zero_grad(set_to_none=True)
    scaler = make_scaler(cfg)

    # ---- data ----
    dataset = ProblemDataset.from_path(cfg.data.path, cfg.data.stream_fallback_n, cfg.data.max_problem_chars)
    need = cfg.grpo.batch_size * st.world_size
    assert len(dataset) >= need, f"only {len(dataset)} problems; need batch_size x world_size = {need}"
    sampler = make_sampler(dataset, st.world_size, st.rank, st.dist_on)
    loader = DataLoader(dataset, batch_size=cfg.grpo.batch_size, sampler=sampler, shuffle=sampler is None,
                        collate_fn=make_collate(tokenizer), num_workers=cfg.data.num_workers, drop_last=True)

    # ---- logging ----
    run_name = default_run_name(cfg, st.world_size)
    run_dir = os.path.join(cfg.run.out_dir, run_name)
    log = RunLogger(run_dir, st.master)
    env = collect_env(st, cfg, policy_core, tokenizer, dataset.source, len(dataset), eos_ids)
    log.write_config(run_name, to_dict(cfg), env)
    if st.master:
        g = cfg.grpo
        print(f"run {run_name} | {env['gpu']} x{st.world_size} | {cfg.precision.mode} | ddp={st.use_ddp} | "
              f"{env['n_params'] / 1e6:.0f}M params | {len(dataset)} problems | {cfg.run.max_steps} steps")
        print(f"per GPU per step: {g.batch_size} prompts x {g.K} rollouts, max {g.max_new_tokens} new tokens, "
              f"{g.ppo_epochs} PPO epochs", flush=True)

    ctx = StepContext(cfg=cfg, st=st, policy=policy, policy_core=policy_core, ref_model=ref_model,
                      tokenizer=tokenizer, optimizer=optimizer, scaler=scaler, eos_ids=eos_ids,
                      eos_tensor=eos_tensor, autocast=autocast_ctx(cfg), fp16=fp16)

    # ---- training loop ----
    records = []
    data_iter = infinite_batches(loader, sampler)
    t_prev = time.perf_counter()
    for step in range(cfg.run.max_steps):
        prompts, answers = next(data_iter)
        t_data = time.perf_counter() - t_prev

        local, sample = grpo_step(ctx, prompts, answers, step)
        local["t_data"] = t_data
        m = reduce_metrics(local, st)
        m["rollout_tok_per_s"] = m["rollout_tokens"] / max(m["t_rollout"], 1e-9)
        m["train_tok_per_s"] = m["train_tokens"] / max(m["t_update"], 1e-9)
        m.update(step=step, lr=local["lr"], scale=scaler.get_scale() if fp16 else 1.0)

        if st.master:
            records.append(m)
            log.log_metrics(m)
            log.log_sample(sample)
            print(step_line(m, cfg.run.max_steps), flush=True)
            if cfg.run.save_every and (step + 1) % cfg.run.save_every == 0:
                save_checkpoint(policy_core, tokenizer, os.path.join(run_dir, f"ckpt_step{step + 1}"))
        t_prev = time.perf_counter()

    # ---- summary ----
    if st.master and records:
        if cfg.run.save_final:
            save_checkpoint(policy_core, tokenizer, os.path.join(run_dir, "ckpt_final"))
        summary = summarize(records, run_name, cfg.run.summary_skip, cfg.grpo.ppo_epochs, env["gpu_mem_gb"])
        log.write_summary(summary)
        print_summary(summary, fp16, run_dir)
    teardown(st)


if __name__ == "__main__":
    main()
