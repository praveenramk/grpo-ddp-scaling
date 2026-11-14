"""Group-relative advantages (ported from reference/grpo_train_v100.py)."""
from __future__ import annotations

import torch

STD_EPS = 1e-6


def group_advantages(rewards: torch.Tensor) -> tuple[torch.Tensor, float]:
    """rewards: [B, K] (K rollouts per prompt). Returns (advantages [B, K], zero-advantage fraction).

    adv = (r - mean) / std.clamp_min(1e-6), with the unbiased std over each group of K.
    The zero-advantage fraction counts groups whose rewards are all equal (std < 1e-6).
    """
    std = rewards.std(dim=-1, keepdim=True)
    zero_adv_frac = (std.squeeze(-1) < STD_EPS).float().mean().item()
    adv = (rewards - rewards.mean(dim=-1, keepdim=True)) / std.clamp_min(STD_EPS)
    return adv, zero_adv_frac
