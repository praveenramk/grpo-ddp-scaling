"""PPO-clip + KL loss for GRPO (ported from reference/grpo_train_v100.py)."""
from __future__ import annotations

import torch


def grpo_loss(logprobs_new: torch.Tensor, logprobs_old: torch.Tensor, logprobs_ref: torch.Tensor,
              adv: torch.Tensor, valid_mask: torch.Tensor, clip_range: float, kl_coef: float) -> torch.Tensor:
    """Scalar GRPO loss.

    logprobs_*: [B, K, T-1]; adv: [B, K] or [B, K, T-1]; valid_mask: [B, K, T-1] float (1 = response token).
    Per token: min(ratio*A, clip(ratio, 1-eps, 1+eps)*A) - beta*KL, with
    KL = exp(lp_ref - lp_new) - (lp_ref - lp_new) - 1; masked, averaged per response
    (token count clamped >= 1), then over responses; loss is the negative.
    """
    if adv.dim() == logprobs_new.dim() - 1:
        adv = adv.unsqueeze(-1).expand_as(logprobs_new)
    count = valid_mask.sum(dim=-1).clamp_min(1.0)
    ratio = torch.exp(logprobs_new - logprobs_old)
    ratio_clipped = torch.clamp(ratio, 1.0 - clip_range, 1.0 + clip_range)
    ppo_obj = torch.min(ratio * adv, ratio_clipped * adv)
    log_ratio_ref = logprobs_ref - logprobs_new
    kl = torch.exp(log_ratio_ref) - log_ratio_ref - 1
    per_resp = ((ppo_obj - kl_coef * kl) * valid_mask).sum(dim=-1) / count
    return -per_resp.mean()
