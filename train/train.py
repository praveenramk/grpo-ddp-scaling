"""GRPO training entry point.

  1 GPU:   python -m train.train --config configs/single_gpu.yaml --set run.max_steps=20
  N GPUs:  torchrun --standalone --nproc_per_node=N -m train.train --config configs/ddp_2gpu.yaml

The same code runs on any GPU count; train/distributed.py::setup() detects how it was launched.
Each rank seeds with run.seed + rank (different rollouts per rank), loads its own policy copy and
optimizer, and reads a disjoint shard of the prompts. With grpo.global_batch_size > 0 (strong
scaling) the per-GPU batch is derived as global / world_size, and a world size that does not
divide it is an error, so a launch never silently changes the global batch.

Setup order (seed -> tokenizer -> policy -> reference -> DDP -> optimizer -> data) follows
reference/grpo_train_v100.py so the RNG state, and therefore the data order and the first
rollouts, match the reference on the parity check.

One iteration of the loop: fetch a batch (t_data) -> grpo_step (t_step, synchronized) ->
reduce_metrics + rank-0 logging (t_log) -> optional checkpoint (t_ckpt) -> optional held-out eval
(t_eval, excluded from training time) -> profiler/memory-snapshot step hooks.

Time accounting per iteration (plan §7): wall = t_data + t_step + t_log + t_ckpt + residual.
t_log and t_ckpt of an iteration are only known after its metrics line is written, so each line
carries the previous iteration's values (t_log_prev, t_ckpt_prev, t_iter_prev); summary.json uses
the complete in-memory record. These are rank-0 values (rank 0 does the logging I/O).
"""
from __future__ import annotations

import argparse
import json
import os
import time

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from torch.utils.data import DataLoader

from data.dataset import ProblemDataset, make_collate
from data.samplers import infinite_batches, make_sampler
from eval.periodic import PeriodicEval, steps_to_run
from profiling.logger import (RunLogger, collect_env, default_run_name, print_summary, step_line,
                              summarize)
from profiling.memory import MemorySnapshot, model_arch, model_memory_gb
from profiling.profiler import make_profiler, write_profiler_outputs
from profiling.resources import ResourceSampler
from profiling.timers import sync
from train.config import add_config_args, load_config, per_gpu_batch, to_dict
from train.distributed import (broadcast_object, reduce_metrics, seed_everything, setup, teardown,
                               wrap_ddp)
from train.loss import finalize_stats, uses_kl
from train.precision import autocast_ctx, make_scaler, policy_dtype, ref_dtype, use_fp16
from train.rollout import build_eos_ids, gen_options
from train.step import StepContext, build_optimizer, check_unimplemented, grpo_step


class Startup:
    """Timestamps of the startup stages on this rank -> startup_rank{r}.json."""

    def __init__(self, device):
        self.device, self.t0, self.last, self.stages = device, time.perf_counter(), time.perf_counter(), {}

    def mark(self, name: str) -> None:
        sync(self.device)
        now = time.perf_counter()
        self.stages[name] = now - self.last
        self.last = now

    def total(self) -> float:
        return time.perf_counter() - self.t0


def load_tokenizer(cfg):
    """Left padding: generate() appends new tokens on the right, so batched prompts must end aligned."""
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(cfg.model.name)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_policy(cfg, device):
    """The trainable policy in fp32 (master weights; autocast supplies fp16 compute)."""
    from transformers import AutoModelForCausalLM
    policy = AutoModelForCausalLM.from_pretrained(cfg.model.name, dtype=policy_dtype()).to(device)
    policy.train()
    return policy


def load_reference(cfg, device):
    """Frozen reference model for the KL term (fp16 in fp16 mode); loaded only when kl_coef > 0."""
    from transformers import AutoModelForCausalLM
    ref_model = AutoModelForCausalLM.from_pretrained(cfg.model.name, dtype=ref_dtype(cfg)).to(device)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad = False
    return ref_model


def save_checkpoint(model, tokenizer, path: str) -> None:
    """HF checkpoint of the unwrapped model + tokenizer (rank 0 only; loadable by eval.evaluate)."""
    model.save_pretrained(path)
    tokenizer.save_pretrained(path)


def main(argv=None):
    """Train with the config from --config/--set; every rank runs this same function."""
    args = add_config_args(argparse.ArgumentParser(description=__doc__.splitlines()[0])).parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    check_unimplemented(cfg)

    t_launch = time.perf_counter()
    st = setup(cfg)
    startup = Startup(st.device)
    startup.t0 = t_launch
    startup.mark("process_group")
    seed_everything(cfg.run.seed + st.rank)
    # strong scaling: a fixed global batch split over the GPUs (config.json records the per-GPU value)
    cfg.grpo.batch_size = per_gpu_batch(cfg.grpo.global_batch_size, cfg.grpo.batch_size, st.world_size)
    fp16 = use_fp16(cfg)
    if fp16 and st.device.type != "cuda":
        raise RuntimeError("precision.mode=fp16 needs a GPU; use --set precision.mode=fp32 on CPU")

    # ---- models (same order as the reference) ----
    tokenizer = load_tokenizer(cfg)
    startup.mark("tokenizer")
    policy = load_policy(cfg, st.device)
    startup.mark("policy_load")
    # no KL term (kl_coef = 0): no reference model at all, which saves its memory and its forward pass
    ref_model = None
    if uses_kl(cfg.grpo.kl_coef):
        ref_model = load_reference(cfg, st.device)
        startup.mark("reference_load")
    eos_ids = build_eos_ids(policy.generation_config.eos_token_id, tokenizer.eos_token_id)
    eos_tensor = torch.tensor(eos_ids, device=st.device)
    policy_core = policy                  # unwrapped model: generate(), held-out eval and checkpoints
    policy = wrap_ddp(policy, cfg, st)
    startup.mark("ddp_wrap")
    optimizer = build_optimizer(policy, cfg)
    optimizer.zero_grad(set_to_none=True)
    scaler = make_scaler(cfg)
    startup.mark("optimizer")

    # ---- data ----
    dataset = ProblemDataset.from_path(cfg.data.path, cfg.data.stream_fallback_n, cfg.data.max_problem_chars)
    need = cfg.grpo.batch_size * st.world_size
    assert len(dataset) >= need, f"only {len(dataset)} problems; need batch_size x world_size = {need}"
    sampler = make_sampler(dataset, st.world_size, st.rank, st.dist_on)
    workers = cfg.data.num_workers
    # drop_last: every rank gets exactly batch_size prompts per step (equal per-rank work and DDP weight)
    loader = DataLoader(dataset, batch_size=cfg.grpo.batch_size, sampler=sampler, shuffle=sampler is None,
                        collate_fn=make_collate(tokenizer), num_workers=workers, drop_last=True,
                        persistent_workers=workers > 0)
    startup.mark("dataset")

    # ---- logging (one run directory, named by rank 0) ----
    run_name = broadcast_object(default_run_name(cfg, st.world_size), st)
    run_dir = os.path.join(cfg.run.out_dir, run_name)
    os.makedirs(run_dir, exist_ok=True)
    log = RunLogger(run_dir, st.master, tensorboard=cfg.run.tensorboard, log=cfg.run.log,
                    samples_every=cfg.run.samples_every)
    try:
        env = collect_env(st, cfg, policy_core, tokenizer, dataset.source, len(dataset), eos_ids)
        env["use_reference"] = ref_model is not None
        try:                                    # for the memory breakdown (analysis/memory_report.py)
            env["model_arch"] = model_arch(policy_core.config)
        except AttributeError:                  # tiny CPU test models have no HF config
            env["model_arch"] = None
        log.write_config(run_name, to_dict(cfg), env)
        if st.master:
            g = cfg.grpo
            print(f"run {run_name} | {env['gpu']} x{st.world_size} | {cfg.precision.mode} | ddp={st.use_ddp} | "
                  f"{env['n_params'] / 1e6:.0f}M params | {len(dataset)} problems | {cfg.run.max_steps} steps | "
                  f"profiling {cfg.profiling.level}")
            print(f"per GPU per step: {g.batch_size} prompts x {g.K} rollouts, max {g.max_new_tokens} new tokens, "
                  f"{g.ppo_epochs} PPO epochs", flush=True)
        startup.mark("logging_setup")

        ctx = StepContext(cfg=cfg, st=st, policy=policy, policy_core=policy_core, ref_model=ref_model,
                          tokenizer=tokenizer, optimizer=optimizer, scaler=scaler, eos_ids=eos_ids,
                          eos_tensor=eos_tensor, autocast=autocast_ctx(cfg), fp16=fp16,
                          gen_opts=gen_options(cfg, fp16))
        periodic = PeriodicEval(cfg, st, tokenizer, autocast_ctx(cfg), gen_opts=ctx.gen_opts)
        startup.mark("eval_setup")
        resources = ResourceSampler() if cfg.profiling.level != "minimal" else None
        prof = make_profiler(cfg, run_dir, st.rank, st.device)
        snapshot = MemorySnapshot(cfg, run_dir, st.rank, st.device)
        startup_total = startup.total()

        # ---- training loop ----
        records, accounting = [], []
        prev = None                       # (t_log, t_ckpt, t_iter) of the previous iteration
        prompts_per_step = cfg.grpo.batch_size * st.world_size
        eval_total = 0.0                  # seconds spent in held-out evals so far (excluded from train time)

        def held_out_eval(step_done: int, train_elapsed_s: float, full: bool = False) -> float:
            """train_elapsed_s is taken by the caller BEFORE this eval, so it never includes eval time."""
            result, t_eval = periodic.run(policy_core, full=full)
            ctx.policy.train()
            rec = {"step": step_done, "prompts_seen": step_done * prompts_per_step,
                   "train_elapsed_s": train_elapsed_s, "t_eval": t_eval, "full": full, **result}
            log.log_eval(rec)
            if st.master:
                lo, hi = result["accuracy_ci95"]
                log.console(f"eval after step {step_done:4d} | {result['n']} problems | accuracy "
                            f"{100 * result['accuracy']:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}] | exact "
                            f"{100 * result['exact_match']:.1f}% | format {100 * result['format']:.1f}% | "
                            f"{t_eval:.0f}s")
            return t_eval

        data_iter = infinite_batches(loader, sampler)
        t_loop0 = time.perf_counter()
        if periodic.enabled and cfg.eval.at_start:
            eval_total += held_out_eval(0, 0.0)
        snapshot.start()
        if prof is not None:
            prof.start()
        n_run = steps_to_run(cfg)        # run.stop_after < max_steps: stop early, same LR schedule
        for step in range(n_run):
            t_iter0 = time.perf_counter()
            prompts, answers, t_collate = next(data_iter)
            t_data = time.perf_counter() - t_iter0

            local, sample = grpo_step(ctx, prompts, answers, step)
            local["t_data"] = t_data
            local["t_collate"] = t_collate
            if resources is not None:
                local.update(resources.sample())

            t_log0 = time.perf_counter()
            # the step's one cross-rank collective, outside t_step; counted as log time
            m = reduce_metrics(local, st)
            m.update(finalize_stats(m, cfg.grpo.kl_coef))   # token-weighted ratios from the summed pol_* parts
            if "t_rollout" in m:
                m["rollout_tok_per_s"] = m["rollout_tokens"] / max(m["t_rollout"], 1e-9)
            if "t_update" in m:
                m["train_tok_per_s"] = m["train_tokens"] / max(m["t_update"], 1e-9)
            m.update(step=step, lr=local["lr"], scale=scaler.get_scale() if fp16 else 1.0)
            if prev is not None:
                m.update(t_log_prev=prev[0], t_ckpt_prev=prev[1], t_iter_prev=prev[2])
            m.update(prompts_seen=(step + 1) * prompts_per_step,
                     wall_elapsed_s=time.perf_counter() - t_loop0,
                     train_elapsed_s=time.perf_counter() - t_loop0 - eval_total)
            if st.master:
                records.append(m)
                log.log_metrics(m)
                log.log_sample(sample, step)
                log.console(step_line(m, cfg.run.max_steps, lean=cfg.run.log == "essential"))
            t_log = time.perf_counter() - t_log0

            t_ckpt0 = time.perf_counter()
            if st.master and cfg.run.save_every and (step + 1) % cfg.run.save_every == 0:
                save_checkpoint(policy_core, tokenizer, os.path.join(run_dir, f"ckpt_step{step + 1}"))
            t_ckpt = time.perf_counter() - t_ckpt0

            t_eval = 0.0
            if periodic.due(step):
                t_eval = held_out_eval(step + 1, time.perf_counter() - t_loop0 - eval_total)
                eval_total += t_eval

            if prof is not None:
                prof.step()
            snapshot.after_step(step)
            t_iter = time.perf_counter() - t_iter0
            accounting.append({"t_data": t_data, "t_step": local["t_step"], "t_log": t_log,
                               "t_ckpt": t_ckpt, "t_eval": t_eval, "t_iter": t_iter})
            prev = (t_log, t_ckpt, t_iter)
            if step == 0:
                # exact persistent memory, once AdamW's state exists (after the first optimizer step)
                memory_static = model_memory_gb(policy_core, optimizer, ref_model, ddp=st.use_ddp)
                first = {"startup_total_s": startup_total, "stages_s": startup.stages,
                         "first_step_s": local["t_step"], "first_iteration_s": t_iter,
                         "rank": st.rank, "world_size": st.world_size}
                with open(os.path.join(run_dir, f"startup_rank{st.rank}.json"), "w") as f:
                    json.dump(first, f, indent=2)

        if prof is not None:
            prof.stop()
            write_profiler_outputs(prof, cfg, run_dir, st.rank)
        snapshot.stop()
        train_time_s = time.perf_counter() - t_loop0 - eval_total
        final_eval_s = 0.0
        if periodic.enabled:            # last point of the subset curve, then (optionally) the full test set
            final_eval_s = held_out_eval(n_run, train_time_s)
            if cfg.eval.final_full:
                final_eval_s += held_out_eval(n_run, train_time_s, full=True)

        # ---- summary ----
        if st.master and records:
            t_final = 0.0
            if cfg.run.save_final:
                t0 = time.perf_counter()
                save_checkpoint(policy_core, tokenizer, os.path.join(run_dir, "ckpt_final"))
                t_final = time.perf_counter() - t0
            summary = summarize(records, run_name, cfg.run.summary_skip, cfg.grpo.ppo_epochs, env["gpu_mem_gb"],
                                accounting=accounting)
            summary.update(memory_static_gb=memory_static, model_arch=env.get("model_arch"))
            summary.update(profiling_level=cfg.profiling.level, startup_total_s=startup_total,
                           final_checkpoint_s=t_final, train_time_s=train_time_s,
                           eval_time_s=eval_total + final_eval_s, prompts_seen=n_run * prompts_per_step,
                           global_batch_prompts=prompts_per_step, micro_batch_seqs=cfg.parallel.micro_batch_seqs)
            if n_run < cfg.run.max_steps:
                summary["stopped_early_at"] = n_run
            if log.evals:
                start = [e for e in log.evals if e["step"] == 0 and not e.get("full")]
                if start:                    # only a step-0 eval measures the untrained model
                    summary["eval_start"] = start[0]
                summary["eval_final"] = log.evals[-1]
            log.write_summary(summary)
            log.drain()                  # step/eval lines first, then the summary block
            print_summary(summary, fp16, run_dir)
    finally:
        log.close()
    teardown(st)


if __name__ == "__main__":
    main()
