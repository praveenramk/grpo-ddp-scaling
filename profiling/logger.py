"""Run logs: config.json, metrics.jsonl, samples.jsonl, eval_curve.jsonl, summary.json, TensorBoard
scalars (runs/<run>/tb) and console lines.

Only rank 0 writes. `summarize`, `verdicts` and `tb_tag` are pure (CPU-testable).

The last stage of each training iteration. The metrics it receives are already reduced across
ranks (train/distributed.py::reduce_metrics), so one line describes the whole step on every GPU
count. All per-step I/O is queued to a background thread (profiling/async_writer.py): on Explorer's
NFS storage, synchronous logging once took 82% of each iteration (docs/BOTTLENECK_ANALYSIS.md B1).
summary.json is built from the in-memory records, so it is complete even with run.log=essential.
"""
from __future__ import annotations

import json
import math
import os
import socket
from datetime import datetime

import torch

PHASE_NAMES = ["prep", "rollout", "old_logprobs", "ref_logprobs", "reward", "update", "other"]
SUB_PHASE_NAMES = ["tokenize", "h2d", "decode", "grade", "advantages"]
ACCOUNT_PARTS = ["data", "step", "log", "ckpt", "eval"]

# TensorBoard groups, matched in order on the metric name
TB_GROUPS = [
    ("eval", ("eval_",)),
    ("reward", ("reward", "format", "correct", "zero_adv_frac")),
    ("advantage", ("adv_",)),
    ("policy", ("entropy", "kl_ref", "approx_kl_old", "clip_frac", "ratio_", "loss", "pg_loss", "kl_loss",
                "grad_norm", "skipped_updates", "lr", "scale")),
    ("lengths", ("resp_len_", "prompt_len_", "truncated_frac", "pad_efficiency")),
    ("throughput", ("rollout_tok_per_s", "train_tok_per_s", "rollout_tokens", "train_tokens", "prompts_seen")),
    ("time", ("t_", "rollout_imbalance", "wall_elapsed_s", "train_elapsed_s")),
    ("memory", ("mem_", "host_rss_gb_max")),
    ("system", ("cpu_util_", "n_workers", "micro_batches")),
]


def tb_tag(key: str) -> str:
    """TensorBoard tag "<group>/<key>" from the first TB_GROUPS prefix match (else "other/<key>")."""
    for group, prefixes in TB_GROUPS:
        if key.startswith(prefixes):
            return f"{group}/{key}"
    return f"other/{key}"
RESIDUAL_TOL = 0.02          # unaccounted share of the iteration time (plan §7)
PRINT_PHASES = [("roll", "rollout"), ("old", "old_logprobs"), ("ref", "ref_logprobs"),
                ("rew", "reward"), ("upd", "update")]


def default_run_name(cfg, world_size: int) -> str:
    """run.run_name, or <precision>_<N>gpu_<timestamp>. Rank 0's value is broadcast to all ranks."""
    return cfg.run.run_name or f"{cfg.precision.mode}_{world_size}gpu_{datetime.now():%Y%m%d_%H%M%S}"


def collect_env(st, cfg, model, tokenizer, data_source: str, n_problems: int, eos_ids: list[int]) -> dict:
    """Environment info written next to the resolved config."""
    import transformers
    env = {
        "start_time": datetime.now().isoformat(),
        "world_size": st.world_size, "ddp": st.use_ddp, "hostname": socket.gethostname(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_partition": os.environ.get("SLURM_JOB_PARTITION"),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        "nccl": None, "transformers": transformers.__version__,
        "attn_implementation": getattr(model.config, "_attn_implementation", None),
        "n_params": sum(p.numel() for p in model.parameters()),
        "eos_ids": eos_ids, "pad_id": tokenizer.pad_token_id,
        "data_source": data_source, "n_problems": n_problems,
    }
    if st.device.type == "cuda":
        props = torch.cuda.get_device_properties(st.device)
        env.update(gpu=props.name, gpu_mem_gb=round(props.total_memory / 1e9, 1),
                   compute_capability=list(torch.cuda.get_device_capability(st.device)))
        if st.dist_on:
            env["nccl"] = ".".join(map(str, torch.cuda.nccl.version()))
    else:
        env.update(gpu=None, gpu_mem_gb=None, compute_capability=None)
    return env


# run.log = essential: the only keys written to metrics.jsonl each step (training signals, loss, timing).
# Everything else is still computed and still summarized in summary.json (from the in-memory records).
ESSENTIAL_KEYS = frozenset(
    ["step", "lr", "prompts_seen", "train_elapsed_s", "wall_elapsed_s",
     "loss", "pg_loss", "kl_loss", "grad_norm", "scale", "skipped_updates",
     "reward", "format", "correct", "zero_adv_frac",
     "entropy", "approx_kl_old", "clip_frac", "kl_ref",
     "resp_len_mean", "truncated_frac", "pad_efficiency", "decode_steps_max", "ms_per_decode_step",
     "t_step", "t_data", "t_log_prev", "t_ckpt_prev", "t_iter_prev",
     "rollout_tok_per_s", "train_tok_per_s", "rollout_tokens", "train_tokens", "rollout_imbalance",
     "mem_peak"] + [f"t_{p}" for p in PHASE_NAMES])


class RunLogger:
    """Rank 0 writes; other ranks no-op. Per-step files go through a background AsyncWriter (files kept
    open, flushed every few seconds), so the training thread never waits on the (NFS) filesystem."""

    def __init__(self, run_dir: str, master: bool, tensorboard: bool = False, log: str = "all",
                 samples_every: int = 1, flush_secs: float = 10.0):
        self.run_dir, self.master = run_dir, master
        self.essential, self.samples_every = log == "essential", samples_every
        self.evals: list[dict] = []
        self.tb = None
        self.writer = None
        if master:
            os.makedirs(run_dir, exist_ok=True)
            for name in ("metrics.jsonl", "samples.jsonl", "eval_curve.jsonl"):
                open(self.path(name), "w").close()
            if tensorboard:
                try:
                    from profiling.tb_writer import ScalarEventWriter
                    self.tb = ScalarEventWriter(self.path("tb"))
                except Exception as e:   # tensorboard not installed: logs still go to the JSON files
                    print(f"TensorBoard disabled: {e}", flush=True)
            from profiling.async_writer import AsyncWriter
            self.writer = AsyncWriter(flush_secs=flush_secs)

    def path(self, name: str) -> str:
        return os.path.join(self.run_dir, name)

    def write_config(self, run_name: str, resolved_cfg: dict, env: dict) -> None:
        """config.json: run name, fully resolved config, environment (env keys are top level)."""
        if self.master:
            with open(self.path("config.json"), "w") as f:
                json.dump({"run_name": run_name, "config": resolved_cfg, **env}, f, indent=2)

    def _append(self, name: str, obj: dict) -> None:
        if self.writer is not None:
            self.writer.write(self.path(name), json.dumps(obj) + "\n")

    def _tb(self, scalars: dict, step: int) -> None:
        if self.tb is not None and self.writer is not None:
            tb = self.tb
            self.writer.call(lambda: tb.add_scalars(scalars, step=step))

    def console(self, line: str) -> None:
        """A console line, printed in order by the writer thread (rank 0 only)."""
        if self.writer is not None:
            self.writer.console(line)

    def drain(self) -> None:
        if self.writer is not None:
            self.writer.drain()

    def log_metrics(self, m: dict) -> None:
        if not self.master:
            return
        if self.essential:
            m = {k: v for k, v in m.items() if k in ESSENTIAL_KEYS}
        self._append("metrics.jsonl", m)
        if self.tb is not None:
            self._tb({tb_tag(k): v for k, v in m.items()          # one record per step
                      if k != "step" and isinstance(v, (int, float)) and not isinstance(v, bool)
                      and math.isfinite(v)}, step=int(m["step"]) + 1)   # steps completed

    def log_eval(self, e: dict) -> None:
        """One held-out eval point (eval_curve.jsonl + TensorBoard eval/*)."""
        if not self.master:
            return
        self.evals.append(e)
        self._append("eval_curve.jsonl", e)
        if self.tb is None:
            return
        suffix = "_full" if e.get("full") else ""
        self._tb({f"eval/{k}{suffix}": e[k] for k in ("accuracy", "exact_match", "format", "truncated", "t_eval")},
                 step=int(e["step"]))
        self._tb({"eval/accuracy_vs_train_seconds" + suffix: e["accuracy"]}, step=int(e["train_elapsed_s"]))

    def close(self) -> None:
        """Flush and close everything (idempotent). Call on every exit path."""
        writer, self.writer = self.writer, None
        try:
            if writer is not None:
                writer.close()
        finally:
            if self.tb is not None:
                self.tb.close()
                self.tb = None

    def log_sample(self, s: dict, step: int = 0) -> None:
        """Every run.samples_every steps (0 = never)."""
        if self.samples_every > 0 and step % self.samples_every == 0:
            self._append("samples.jsonl", s)

    def write_summary(self, summary: dict) -> None:
        if self.master:
            with open(self.path("summary.json"), "w") as f:
                json.dump(summary, f, indent=2)


def step_line_lean(m: dict, max_steps: int) -> str:
    """run.log = essential: training signals, loss, step time and peak memory only."""
    line = (f"step {m['step'] + 1:4d}/{max_steps} | reward {m['reward']:.2f} fmt {m['format']:.2f} "
            f"acc {m['correct']:.2f} | loss {m['loss']:+.4f} gnorm {m['grad_norm']:.2f}")
    if int(m.get("skipped_updates", 0)):
        line += f" skip {int(m['skipped_updates'])}"
    if "clip_frac" in m:
        kl = f"kl {m['kl_ref']:.4f}" if "kl_ref" in m else f"kl_old {m['approx_kl_old']:.4f}"
        ent = f"ent {m['entropy']:.2f} " if "entropy" in m else ""
        line += f" | {ent}{kl} clip {m['clip_frac']:.2f}"
    line += f" | len {m['resp_len_mean']:.0f} trunc {m['truncated_frac']:.2f} | {m['t_step']:.1f}s"
    if "mem_peak" in m:
        line += f" | peak {m['mem_peak']:.1f} GB"
    return line


def step_line(m: dict, max_steps: int, lean: bool = False) -> str:
    """Console line for one reduced step: training signals, step time and, when phases were timed,
    each phase's share of the step (shares can sum past 100% on several GPUs: each is the max over ranks)."""
    if lean:
        return step_line_lean(m, max_steps)
    head = (f"step {m['step'] + 1:3d}/{max_steps} | reward {m['reward']:.2f} fmt {m['format']:.2f} "
            f"acc {m['correct']:.2f} zero-adv {m['zero_adv_frac']:.2f} | loss {m['loss']:+.4f} "
            f"gnorm {m['grad_norm']:.3f} scale {m['scale']:.0f} skip {int(m['skipped_updates'])} | "
            f"{m['t_step']:.1f}s")
    tail = f" | len {m['resp_len_mean']:.0f} trunc {m['truncated_frac']:.2f}"
    if "clip_frac" in m:
        kl = f"kl {m['kl_ref']:.4f}" if "kl_ref" in m else f"kl_old {m['approx_kl_old']:.4f}"   # no reference at kl_coef 0
        ent = f"ent {m['entropy']:.2f} " if "entropy" in m else ""      # not computed at level=minimal
        tail += f" | {ent}{kl} clip {m['clip_frac']:.2f}"
    if "t_rollout" not in m:   # profiling.level=minimal: no phase times
        return head + tail
    frac = {short: 100 * m[f"t_{k}"] / m["t_step"] for short, k in PRINT_PHASES if f"t_{k}" in m}
    return (head + " (" + " ".join(f"{s} {v:.0f}%" for s, v in frac.items()) + ") | "
            f"{m['rollout_tok_per_s']:.0f} roll tok/s" + tail + f" | peak {m['mem_peak']:.1f} GB")


def _mean(recs: list[dict], k: str) -> float:
    """Mean of key k over the records that have it, NaN values skipped; NaN if none."""
    vals = [r[k] for r in recs if k in r and not (isinstance(r[k], float) and math.isnan(r[k]))]
    return sum(vals) / len(vals) if vals else float("nan")


def async_ceiling(t_step: float, t_rollout: float) -> float:
    """Upper bound on the speedup if generation and training overlapped perfectly (plan §1):
    t_step / max(t_rollout, t_step - t_rollout). NaN if either time is missing or not positive."""
    if not (math.isfinite(t_step) and math.isfinite(t_rollout)) or t_step <= 0 or t_rollout <= 0:
        return float("nan")
    return t_step / max(t_rollout, t_step - t_rollout)


def time_accounting(accounting: list[dict]) -> dict:
    """Mean seconds per iteration of each part, their shares, and the unaccounted residual."""
    iter_s = _mean(accounting, "t_iter")
    # a part missing from every record (e.g. t_eval in runs without held-out eval) counts as 0
    parts = {p: (_mean(accounting, f"t_{p}") if any(f"t_{p}" in a for a in accounting) else 0.0)
             for p in ACCOUNT_PARTS}
    residual = iter_s - sum(parts.values())
    shares = {p: v / iter_s for p, v in parts.items()} if iter_s > 0 else {}
    return {"iteration_s": iter_s, "parts_s": parts, "shares": shares, "residual_s": residual,
            "residual_frac": residual / iter_s if iter_s > 0 else float("nan")}


def summarize(records: list[dict], run_name: str, summary_skip: int, ppo_epochs: int,
              gpu_mem_gb: float | None, accounting: list[dict] | None = None) -> dict:
    """Averages exclude the first `summary_skip` steps (when there are more steps than that).
    Phase, memory and resource entries are NaN/absent for profiling.level=minimal runs."""
    skip = summary_skip if len(records) > summary_skip else 0
    rs = records[skip:]
    head, tail = records[:5], records[-5:]
    step_time = _mean(rs, "t_step")
    data_wait = _mean(rs, "t_data")
    mem_peaks = [r["mem_peak"] for r in records if "mem_peak" in r]
    out = {
        "run_name": run_name, "steps": len(records), "summary_excludes_first_steps": skip,
        "step_time_s": step_time, "data_wait_s": data_wait,
        "data_wait_frac": data_wait / (data_wait + step_time) if step_time > 0 else float("nan"),
        "collate_s": _mean(rs, "t_collate"),
        "phase_time_s": {p: _mean(rs, f"t_{p}") for p in PHASE_NAMES},
        "sub_phase_time_s": {p: _mean(rs, f"t_{p}") for p in SUB_PHASE_NAMES},
        "phase_frac": {p: _mean(rs, f"t_{p}") / step_time for p in PHASE_NAMES},
        "rollout_tok_per_s": _mean(rs, "rollout_tok_per_s"), "train_tok_per_s": _mean(rs, "train_tok_per_s"),
        "rollout_imbalance": _mean(rs, "rollout_imbalance"),
        "async_ceiling": async_ceiling(step_time, _mean(rs, "t_rollout")),
        "peak_mem_gb": max(mem_peaks) if mem_peaks else float("nan"), "gpu_mem_gb": gpu_mem_gb,
        "peak_mem_by_phase_gb": {p: max(r.get(f"mem_{p}", 0.0) for r in records) for p in PHASE_NAMES[:-1]},
        # allocated when the phase starts, and the allocator's reserved peak (same records, max over steps)
        "mem_base_by_phase_gb": {p: max(r.get(f"mem_base_{p}", 0.0) for r in records) for p in PHASE_NAMES[:-1]},
        "mem_reserved_by_phase_gb": {p: max(r.get(f"mem_reserved_{p}", 0.0) for r in records)
                                     for p in PHASE_NAMES[:-1]},
        "seq_len": _mean(rs, "seq_len_max"),
        "skipped_updates": int(sum(r["skipped_updates"] for r in records)),
        "total_updates": len(records) * ppo_epochs,
        "final_scale": records[-1]["scale"],
        "nonfinite_loss_steps": sum(1 for r in records if not math.isfinite(r["loss"])),
        "reward_first5": _mean(head, "reward"), "reward_last5": _mean(tail, "reward"),
        "format_first5": _mean(head, "format"), "format_last5": _mean(tail, "format"),
        "correct_first5": _mean(head, "correct"), "correct_last5": _mean(tail, "correct"),
        "zero_adv_frac": _mean(rs, "zero_adv_frac"), "truncated_frac": _mean(rs, "truncated_frac"),
        "resp_len_mean": _mean(rs, "resp_len_mean"), "pad_efficiency": _mean(rs, "pad_efficiency"),
        "decode_steps": _mean(rs, "decode_steps_max"), "ms_per_decode_step": _mean(rs, "ms_per_decode_step"),
        "cpu_util_main": _mean(rs, "cpu_util_main"), "cpu_util_workers": _mean(rs, "cpu_util_workers"),
        "host_rss_gb_max": max([r["host_rss_gb_max"] for r in records if "host_rss_gb_max" in r],
                               default=float("nan")),
    }
    if accounting:
        out["time_accounting"] = time_accounting(accounting[skip:] or accounting)
    return out


def verdicts(summary: dict, fp16: bool) -> list[tuple[bool, str]]:
    """The smoke-test checks from the reference: (ok, description)."""
    s = summary
    skip_rate = s["skipped_updates"] / max(s["total_updates"], 1)
    mem_ok = s["gpu_mem_gb"] is None or not math.isfinite(s["peak_mem_gb"]) or s["peak_mem_gb"] < 0.9 * s["gpu_mem_gb"]
    gpu_mem = f"{s['gpu_mem_gb']:.0f}" if s["gpu_mem_gb"] else "?"
    out = [
        (s["nonfinite_loss_steps"] == 0, f"no NaN/inf loss ({s['nonfinite_loss_steps']} bad steps)"),
        (skip_rate <= 0.10, f"skipped updates {s['skipped_updates']}/{s['total_updates']} "
                            f"({100 * skip_rate:.0f}%; occasional skips are normal in fp16)"
                            + (f" | final loss scale {s['final_scale']:.0f}" if fp16 else "")),
        (mem_ok, f"peak memory {s['peak_mem_gb']:.1f} / {gpu_mem} GB"
                 + (" (not measured at level minimal)" if not math.isfinite(s["peak_mem_gb"]) else "")),
        (s["format_last5"] >= s["format_first5"],
         f"format reward not falling ({s['format_first5']:.2f} -> {s['format_last5']:.2f}; "
         f"correctness may stay flat in 20 steps)"),
    ]
    acc = s.get("time_accounting")
    if acc and math.isfinite(acc["residual_frac"]) and s.get("profiling_level") == "full":
        # the torch profiler collects and exports its trace between steps, outside every timer
        # (prof_1gpu: 47%, prof_2gpu: 59%); level=full runs are for traces, never for timing
        out.append((True, f"unaccounted time {100 * acc['residual_frac']:.1f}% of each iteration "
                          f"(expected at profiling.level=full: trace collection; not a timing run)"))
    elif acc and math.isfinite(acc["residual_frac"]):
        out.append((abs(acc["residual_frac"]) < RESIDUAL_TOL,
                     f"unaccounted time {100 * acc['residual_frac']:.1f}% of each iteration "
                     f"(limit {100 * RESIDUAL_TOL:.0f}%)"))
    return out


def memory_line(s: dict) -> str | None:
    """One-line memory breakdown: exact persistent state, the largest transient phase, allocator slack."""
    st = s.get("memory_static_gb")
    peaks = s.get("peak_mem_by_phase_gb") or {}
    if not st or not peaks or not any(peaks.values()):
        return None
    phase = max(peaks, key=peaks.get)
    base = (s.get("mem_base_by_phase_gb") or {}).get(phase, 0.0)
    res = max((s.get("mem_reserved_by_phase_gb") or {}).values(), default=0.0)
    parts = [f"weights {st['weights']:.1f}", f"AdamW {st['optimizer']:.1f}"]
    if st.get("reference"):
        parts.append(f"reference {st['reference']:.1f}")
    if st.get("ddp_buckets"):
        parts.append(f"DDP buckets ~{st['ddp_buckets']:.1f}")
    gpu = s.get("gpu_mem_gb")
    tail = f" of {gpu:.0f} GB ({100 * peaks[phase] / gpu:.0f}%)" if gpu else ""
    return (f"memory (GB): persistent {st['persistent']:.1f} ({', '.join(parts)}) | peak {peaks[phase]:.1f} in "
            f"{phase}{tail}: {base:.1f} in use at start + {peaks[phase] - base:.1f} transient "
            + (f"(grads {st['grads']:.1f} + activations/logits) " if phase == "update" else "")
            + f"| allocator reserved {res:.1f} "
            f"(cached, unused {max(res - peaks[phase], 0):.1f})")


def print_summary(summary: dict, fp16: bool, run_dir: str) -> None:
    """End-of-run console report: timing, memory, generation, time accounting, quality, smoke test."""
    s = summary
    phases_timed = math.isfinite(s["phase_time_s"]["rollout"])    # False at profiling.level=minimal
    print("\n================ summary ================")
    line = f"step time {s['step_time_s']:.1f}s (excluding first {s['summary_excludes_first_steps']} steps)"
    if phases_timed:
        line += (f" | rollout {s['rollout_tok_per_s']:.0f} tok/s | train {s['train_tok_per_s']:.0f} tok/s | "
                 f"async ceiling {s['async_ceiling']:.2f}x")
    print(line)
    if phases_timed:
        timed_phases = [p for p in PHASE_NAMES if math.isfinite(s["phase_frac"][p])]   # ref_logprobs absent at kl_coef 0
        print("time by phase: " + ", ".join(f"{p} {100 * s['phase_frac'][p]:.0f}%" for p in timed_phases))
        print("peak memory by phase (GB): " +
              ", ".join(f"{p} {v:.1f}" for p, v in s["peak_mem_by_phase_gb"].items() if p in timed_phases))
        line = memory_line(s)
        if line:
            print(line)
    if math.isfinite(s.get("ms_per_decode_step", float("nan"))):
        print(f"generation: {s['decode_steps']:.0f} decode steps per rollout x {s['ms_per_decode_step']:.1f} ms | "
              f"mean response {s['resp_len_mean']:.0f} tokens -> slot efficiency {100 * s['pad_efficiency']:.0f}% "
              f"(the longest response sets the number of steps)")
    acc = s.get("time_accounting")
    if acc:
        line = (f"per iteration {acc['iteration_s']:.2f}s: " +
                ", ".join(f"{p} {100 * v:.1f}%" for p, v in acc["shares"].items()) +
                f", unaccounted {100 * acc['residual_frac']:.1f}% | data wait {100 * s['data_wait_frac']:.2f}%")
        if math.isfinite(s["cpu_util_main"]):
            line += (f" | CPU main {s['cpu_util_main']:.0f}% workers {s['cpu_util_workers']:.0f}% | "
                     f"host RSS {s['host_rss_gb_max']:.1f} GB")
        print(line)
    print(f"reward {s['reward_first5']:.2f} -> {s['reward_last5']:.2f} | "
          f"format {s['format_first5']:.2f} -> {s['format_last5']:.2f} | "
          f"accuracy {s['correct_first5']:.2f} -> {s['correct_last5']:.2f}")
    if "train_time_s" in s:
        print(f"training time {s['train_time_s'] / 60:.1f} min ({s['prompts_seen']} prompts, "
              f"{s['global_batch_prompts']} per step) | held-out eval time {s['eval_time_s'] / 60:.1f} min")
    for key, label in (("eval_start", "held-out accuracy at start"), ("eval_final", "held-out accuracy at end")):
        e = s.get(key)
        if e:
            lo, hi = e["accuracy_ci95"]
            print(f"{label}: {100 * e['accuracy']:.1f}% [95% CI {100 * lo:.1f}-{100 * hi:.1f}] on {e['n']} "
                  f"problems (exact match {100 * e['exact_match']:.1f}%, format {100 * e['format']:.1f}%)")
    print("\n------------- smoke test -------------")
    for ok, text in verdicts(s, fp16):
        print(f"[{'PASS' if ok else 'CHECK'}] {text}")
    print(f"\nlogs: {run_dir}/ (config.json, metrics.jsonl, samples.jsonl, summary.json)", flush=True)
