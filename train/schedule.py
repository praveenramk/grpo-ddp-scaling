"""Learning-rate schedule: linear warm-up, cosine decay to min_lr (ported from the reference)."""
from __future__ import annotations

import math


def get_lr(step: int, max_steps: int, lr: float, min_lr: float, warmup_frac: float) -> float:
    """Learning rate for 0-based `step`: linear warm-up over max(1, int(warmup_frac * max_steps))
    steps (reaching lr at the last warm-up step), then cosine from lr down to min_lr at max_steps.

    Always called with run.max_steps, also when run.stop_after ends the run earlier, so a short
    timing run follows the same schedule as the first steps of the full run."""
    warmup = max(1, int(warmup_frac * max_steps))
    if step < warmup:
        return lr * (step + 1) / warmup
    decay_ratio = min(1.0, (step - warmup) / max(1, max_steps - warmup))
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (lr - min_lr)
