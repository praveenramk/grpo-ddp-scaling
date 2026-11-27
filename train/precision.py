"""Precision policy for V100 (sm_70): fp32 master weights + fp16 autocast + GradScaler, or plain fp32.

bf16 is never used: V100 has no bf16 tensor cores.

fp16 mode: the policy's weights, gradients and AdamW state stay fp32; forward passes (generation,
logprob passes, update) run under torch.autocast(float16), which uses the fp16 tensor cores. The
loss is scaled before backward so small fp16 gradients do not underflow; GradScaler skips any step
whose gradients contain inf/NaN and lowers the scale. fp32 mode (precision.mode=fp32) is the
comparison point: no autocast, scaler disabled.
"""
from __future__ import annotations

from contextlib import nullcontext

import torch

MODES = ("fp16", "fp32")


def _check(cfg) -> str:
    mode = cfg.precision.mode
    if mode not in MODES:
        raise ValueError(f"precision.mode={mode!r}; only {MODES} are supported on V100 (no bf16)")
    return mode


def use_fp16(cfg) -> bool:
    """True for precision.mode=fp16; raises on any other mode than fp16/fp32."""
    return _check(cfg) == "fp16"


def autocast_ctx(cfg):
    """Factory returning a fresh autocast context each call (fp16 on CUDA, or a no-op in fp32)."""
    if use_fp16(cfg):
        return lambda: torch.autocast("cuda", dtype=torch.float16)
    return nullcontext


def make_scaler(cfg) -> torch.amp.GradScaler:
    """GradScaler starting at precision.init_scale (1024, as in the reference). Disabled in fp32 mode,
    where scale(), unscale_(), step() and update() pass through."""
    fp16 = use_fp16(cfg)
    return torch.amp.GradScaler("cuda", init_scale=cfg.precision.init_scale, enabled=fp16)


def policy_dtype() -> torch.dtype:
    """Policy weights are always fp32 (master copy); autocast makes the fp16 copies for compute."""
    return torch.float32


def ref_dtype(cfg) -> torch.dtype:
    """The frozen reference model has no optimizer, so in fp16 mode it is stored in fp16 (~1 GB saved)."""
    return torch.float16 if use_fp16(cfg) else torch.float32
