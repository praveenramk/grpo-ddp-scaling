"""Learning-rate schedule: linear warm-up, cosine decay to min_lr (ported from the reference)."""
from __future__ import annotations

import math


def get_lr(step: int, max_steps: int, lr: float, min_lr: float, warmup_frac: float) -> float:
    warmup = max(1, int(warmup_frac * max_steps))
    if step < warmup:
        return lr * (step + 1) / warmup
    decay_ratio = min(1.0, (step - warmup) / max(1, max_steps - warmup))
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (lr - min_lr)
