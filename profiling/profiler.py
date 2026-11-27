"""torch.profiler at profiling.level=full: traces per rank, a top-30 kernel table, and NCCL time.

Never used for timing runs (overhead). Communication time = summed device time of CUDA kernels
whose name contains "nccl" (e.g. ncclDevKernel_AllReduce_Sum_f32_RING_LL), per profiled step.
On a multi-GPU run, a long NCCL time on the faster rank is time spent waiting for the slower rank.
"""
from __future__ import annotations

import json
import os

import torch
from torch.profiler import ProfilerActivity, profile, schedule, tensorboard_trace_handler


def make_profiler(cfg, run_dir: str, rank: int, device: torch.device):
    """A started-later torch.profiler.profile object, or None unless profiling.level == full.

    train.py calls prof.step() once per iteration, so the schedule counts training steps: skip
    `wait`, warm up for `warmup`, record `active` steps, once (repeat=1). The traces carry the
    grpo/<phase> labels from train/step.py. Shapes and stacks are off to keep the trace smaller."""
    if cfg.profiling.level != "full":
        return None
    p = cfg.profiling
    activities = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if device.type == "cuda" else [])
    return profile(
        activities=activities,
        schedule=schedule(wait=p.wait, warmup=p.warmup, active=p.active, repeat=1),
        on_trace_ready=tensorboard_trace_handler(os.path.join(run_dir, "profiler", f"rank{rank}")),
        profile_memory=True, record_shapes=False, with_stack=False)


def _device_time_us(evt) -> float:
    """Self device time of a key_averages() row; the attribute name differs across torch versions."""
    t = getattr(evt, "self_device_time_total", None)
    return float(t if t is not None else getattr(evt, "self_cuda_time_total", 0.0))


def _is_device_kernel(evt) -> bool:
    """True for GPU-side rows (or when the row carries no device type)."""
    dt = getattr(evt, "device_type", None)
    return dt is None or dt == torch.autograd.DeviceType.CUDA


def nccl_time(events, active_steps: int) -> dict:
    """Sum device time of NCCL kernels in key_averages() rows. Only device-side (kernel) rows are
    counted, so the CPU-side op that launched them is not counted twice."""
    total_us = sum(_device_time_us(e) for e in events if "nccl" in e.key.lower() and _is_device_kernel(e))
    return {"nccl_time_ms_total": total_us / 1e3,
            "nccl_time_ms_per_step": total_us / 1e3 / max(active_steps, 1),
            "profiled_steps": active_steps}


def write_profiler_outputs(prof, cfg, run_dir: str, rank: int) -> dict | None:
    """profiler_summary_rank{r}.txt (top 30 by self device time) and profiler_nccl_rank{r}.json."""
    if prof is None:
        return None
    try:
        events = prof.key_averages()
    except Exception as e:  # e.g. the run was shorter than wait + warmup + active steps
        print(f"[rank {rank}] no profiler results: {e}", flush=True)
        return None
    table = None
    for key in ("self_cuda_time_total", "self_device_time_total", "self_cpu_time_total"):
        try:
            table = events.table(sort_by=key, row_limit=30)
            break
        except Exception:
            continue
    with open(os.path.join(run_dir, f"profiler_summary_rank{rank}.txt"), "w") as f:
        f.write(table or "")
    comm = nccl_time(events, cfg.profiling.active)
    with open(os.path.join(run_dir, f"profiler_nccl_rank{rank}.json"), "w") as f:
        json.dump(comm, f, indent=2)
    return comm
