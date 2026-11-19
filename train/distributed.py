"""Process-group setup, DDP wrapping, comm hooks and the once-per-step metric reduction.

Works with plain `python -m ...` (no RANK env var: no process group, no DDP) and with torchrun.
"""
from __future__ import annotations

import os
import random
from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

SUM_KEYS = {"rollout_tokens", "train_tokens"}
SUM_PREFIXES = ("pol_",)   # raw policy-stat sums (train.loss.stats_to_local), normalized after the reduction


@dataclass
class DistState:
    dist_on: bool
    rank: int
    world_size: int
    local_rank: int
    device: torch.device
    use_ddp: bool

    @property
    def master(self) -> bool:
        return self.rank == 0


def setup(cfg, backend: str | None = None) -> DistState:
    dist_on = "RANK" in os.environ and "WORLD_SIZE" in os.environ
    cuda = torch.cuda.is_available()
    if dist_on:
        if not dist.is_initialized():
            dist.init_process_group(backend=backend or ("nccl" if cuda else "gloo"))
        rank, world_size = dist.get_rank(), dist.get_world_size()
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
    else:
        rank, world_size, local_rank = 0, 1, 0
    if cuda:
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")
    use_ddp = dist_on and (world_size > 1 or cfg.parallel.force_ddp)
    return DistState(dist_on, rank, world_size, local_rank, device, use_ddp)


def teardown(st: DistState) -> None:
    if st.dist_on and dist.is_initialized():
        # naming the device avoids NCCL's "barrier(): using the device under current context" warning
        dist.barrier(device_ids=[st.local_rank]) if st.device.type == "cuda" else dist.barrier()
        dist.destroy_process_group()


def seed_everything(seed: int) -> None:
    """Python, torch and CUDA RNGs (call with cfg.run.seed + rank)."""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def wrap_ddp(model: torch.nn.Module, cfg, st: DistState) -> torch.nn.Module:
    if not st.use_ddp:
        return model
    kw = {"bucket_cap_mb": cfg.parallel.bucket_cap_mb}
    if st.device.type == "cuda":
        kw.update(device_ids=[st.local_rank], output_device=st.local_rank)
    ddp = DDP(model, **kw)
    register_comm_hook(ddp, cfg)
    return ddp


def register_comm_hook(ddp: DDP, cfg) -> None:
    hook = cfg.parallel.comm_hook
    if hook == "none":
        return
    if hook == "fp16":
        from torch.distributed.algorithms.ddp_comm_hooks.default_hooks import fp16_compress_hook
        ddp.register_comm_hook(state=None, hook=fp16_compress_hook)
        return
    raise ValueError(f"unknown parallel.comm_hook {hook!r}")


def broadcast_object(obj, st: DistState):
    """Rank 0's value on every rank (used once at startup, e.g. for the run name)."""
    if not st.dist_on:
        return obj
    box = [obj]
    dist.broadcast_object_list(box, src=0)
    return box[0]


def reduce_metrics(m: dict, st: DistState) -> dict:
    """One cross-rank reduction per step: sum token counts and pol_* sums; max for times (t_*), memory (mem_*)
    and *_max (the slowest rank sets the pace); min for *_min; mean for everything else.
    Adds rollout_imbalance = max(t_rollout) / mean(t_rollout).
    The min rule rides on the MAX all-reduce (min(x) = -max(-x)), so there are still two collectives."""
    keys = sorted(m)
    if not st.dist_on:
        out = dict(m)
        if "t_rollout" in m:          # absent at profiling.level=minimal
            out["rollout_imbalance"] = 1.0
        return out
    # NCCL needs CUDA tensors; gloo (CPU tests) uses CPU tensors
    t = torch.tensor([float(m[k]) for k in keys], dtype=torch.float64, device=st.device)
    sign = torch.tensor([-1.0 if k.endswith("_min") else 1.0 for k in keys], dtype=torch.float64,
                        device=st.device)
    s, mx = t.clone(), t * sign
    dist.all_reduce(s, op=dist.ReduceOp.SUM)
    dist.all_reduce(mx, op=dist.ReduceOp.MAX)
    s, mx = s.tolist(), mx.tolist()
    out = {}
    for i, k in enumerate(keys):
        if k in SUM_KEYS or k.startswith(SUM_PREFIXES):
            out[k] = s[i]
        elif k.endswith("_min"):
            out[k] = -mx[i]
        elif k.startswith(("t_", "mem_")) or k.endswith("_max"):
            out[k] = mx[i]
        else:
            out[k] = s[i] / st.world_size
    if "t_rollout" in m:
        i = keys.index("t_rollout")
        out["rollout_imbalance"] = mx[i] / max(s[i] / st.world_size, 1e-9)
    return out
