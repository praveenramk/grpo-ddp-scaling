"""Precision policy for V100 (sm_70): fp32 master weights + fp16 autocast + GradScaler, or plain fp32.

bf16 is never used: V100 has no bf16 tensor cores.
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
    return _check(cfg) == "fp16"


def autocast_ctx(cfg):
    """Factory returning a fresh autocast context each call (fp16 on CUDA, or a no-op in fp32)."""
    if use_fp16(cfg):
        return lambda: torch.autocast("cuda", dtype=torch.float16)
    return nullcontext


def make_scaler(cfg) -> torch.amp.GradScaler:
    fp16 = use_fp16(cfg)
    return torch.amp.GradScaler("cuda", init_scale=cfg.precision.init_scale, enabled=fp16)


def policy_dtype() -> torch.dtype:
    return torch.float32


def ref_dtype(cfg) -> torch.dtype:
    return torch.float16 if use_fp16(cfg) else torch.float32
