"""PPO-clip + KL loss for GRPO (ported from reference/grpo_train_v100.py), plus diagnostics.

Used in the update phase of train/step.py, once per micro-batch:
- grpo_per_response: the objective that is backpropagated;
- grpo_loss_stats: detached sums for logging (last PPO epoch), accumulated with add_stats, turned
  into floats after the step timer (stats_to_local), summed across ranks by reduce_metrics, and
  normalized by the global token/response counts (finalize_stats).

Per token, with ratio = exp(lp_new - lp_old), eps = clip_range, beta = kl_coef:
  obj  = min(ratio * A, clip(ratio, 1 - eps, 1 + eps) * A)
  KL   = exp(lp_ref - lp_new) - (lp_ref - lp_new) - 1              (k3 estimator, >= 0)
  loss = -mean over responses of [ sum_t (obj - beta * KL) * valid / max(1, sum_t valid) ]
Each response is a token mean, then responses are averaged (long and short answers weigh the same).
In the first PPO epoch lp_new == lp_old, so ratio == 1 and the update is a plain policy-gradient
step; with ppo_epochs = 1 (the study config) the clip never activates.

Shapes: logprobs [..., T-1] (e.g. [B, K, T-1] or flattened [N, T-1]), fp32 (train/logprobs.py);
adv has one dim less (per response) or the same shape; valid_mask matches logprobs (1 = response token).

kl_coef = 0 (the strong-scaling study, configs/experiments/baseline_g12.yaml): the KL term is not
computed at all and logprobs_ref may be None. Multiplying it by zero is not enough: once the policy
drifts, exp(lp_ref - lp_new) can overflow to inf, and 0 * inf = NaN would poison the loss.
"""
from __future__ import annotations

import torch


def _per_token(logprobs_new, logprobs_old, logprobs_ref, adv, clip_range, with_kl: bool = True):
    """(ratio, clipped PPO objective, k3 KL or None), all shaped like logprobs_new. Unmasked: callers
    multiply by valid_mask. A per-response adv is broadcast over the token dimension."""
    if adv.dim() == logprobs_new.dim() - 1:
        adv = adv.unsqueeze(-1).expand_as(logprobs_new)
    ratio = torch.exp(logprobs_new - logprobs_old)
    ratio_clipped = torch.clamp(ratio, 1.0 - clip_range, 1.0 + clip_range)
    ppo_obj = torch.min(ratio * adv, ratio_clipped * adv)
    if not with_kl or logprobs_ref is None:
        return ratio, ppo_obj, None
    log_ratio_ref = logprobs_ref - logprobs_new
    kl = torch.exp(log_ratio_ref) - log_ratio_ref - 1          # k3 estimator, >= 0
    return ratio, ppo_obj, kl


def uses_kl(kl_coef: float) -> bool:
    """True when the KL term exists; also decides whether a reference model is loaded (train.py)."""
    return kl_coef != 0.0


def grpo_per_response(logprobs_new: torch.Tensor, logprobs_old: torch.Tensor, logprobs_ref: torch.Tensor,
                      adv: torch.Tensor, valid_mask: torch.Tensor, clip_range: float,
                      kl_coef: float) -> torch.Tensor:
    """Per-response objective (higher is better): masked token mean of
    min(ratio*A, clip(ratio, 1-eps, 1+eps)*A) - beta*KL, with the token count clamped >= 1.
    Micro-batching sums these and divides by the total number of responses.

    Inputs [..., T-1] (adv [...] or [..., T-1]); returns one value per response, shape [...].
    logprobs_old and logprobs_ref must be detached; the gradient flows only through logprobs_new."""
    with_kl = uses_kl(kl_coef)
    if with_kl and logprobs_ref is None:
        raise ValueError("kl_coef > 0 needs reference log-probs")
    _, ppo_obj, kl = _per_token(logprobs_new, logprobs_old, logprobs_ref, adv, clip_range, with_kl)
    count = valid_mask.sum(dim=-1).clamp_min(1.0)
    obj = ppo_obj - kl_coef * kl if with_kl else ppo_obj
    return (obj * valid_mask).sum(dim=-1) / count


def grpo_loss(logprobs_new: torch.Tensor, logprobs_old: torch.Tensor, logprobs_ref: torch.Tensor,
              adv: torch.Tensor, valid_mask: torch.Tensor, clip_range: float, kl_coef: float) -> torch.Tensor:
    """Scalar GRPO loss = minus the mean over responses of grpo_per_response."""
    return -grpo_per_response(logprobs_new, logprobs_old, logprobs_ref, adv, valid_mask,
                              clip_range, kl_coef).mean()


@torch.no_grad()
def grpo_loss_stats(logprobs_new, logprobs_old, logprobs_ref, adv, valid_mask, clip_range) -> dict:
    """SUMS over one (micro-)batch, as tensors (no .item(), so no sync inside timed regions).
    Combine micro-batches with add_stats, convert with stats_to_local, reduce across ranks, then
    turn them into metrics with finalize_stats.
    logprobs_ref=None (kl_coef = 0): the KL entries are left out."""
    ratio, ppo_obj, kl = _per_token(logprobs_new, logprobs_old, logprobs_ref, adv, clip_range,
                                    with_kl=logprobs_ref is not None)
    v = valid_mask
    count = v.sum(dim=-1).clamp_min(1.0)
    log_ratio = logprobs_new - logprobs_old
    out = {
        "tokens": v.sum(),
        "responses": torch.tensor(float(v.shape[:-1].numel()), device=v.device),
        "clipped": (((ratio - 1.0).abs() > clip_range).float() * v).sum(),
        "ratio_sum": (ratio * v).sum(),
        "ratio_max": torch.where(v > 0, ratio, torch.zeros_like(ratio)).max(),
        "approx_kl_old_sum": (((ratio - 1.0) - log_ratio) * v).sum(),   # k3 KL(old || new)
        "pg_resp_sum": ((ppo_obj * v).sum(dim=-1) / count).sum(),
    }
    if kl is not None:
        out["kl_ref_sum"] = (kl * v).sum()
        out["kl_resp_sum"] = ((kl * v).sum(dim=-1) / count).sum()
    return out


def add_stats(total: dict | None, part: dict) -> dict:
    """Combine two grpo_loss_stats dicts: sum, except *_max keys (elementwise max). Tensor ops only,
    so accumulating inside the update loop adds no host sync. total=None starts a new accumulation."""
    if total is None:
        return dict(part)
    return {k: (torch.maximum(total[k], part[k]) if k.endswith("_max") else total[k] + part[k]) for k in total}


POL_PREFIX = "pol_"    # summed across ranks by reduce_metrics, then turned into ratios by finalize_stats


def stats_to_local(s: dict) -> dict:
    """Per-rank SUMS as floats (outside timed regions). Ratios are not formed here: with several
    GPUs, numerators and token/response counts are summed across ranks first, so the metrics are
    token-weighted exactly as on one GPU (an average of per-rank ratios is not)."""
    out = {POL_PREFIX + k: v.item() for k, v in s.items() if not k.endswith("_max")}
    out.update({k: v.item() for k, v in s.items() if k.endswith("_max")})   # MAX across ranks
    return out


def finalize_stats(m: dict, kl_coef: float) -> dict:
    """Pops the pol_* sums from m (local or already reduced) and returns plain-float metrics.
    clip_frac, ratio_mean, approx_kl_old, kl_ref and entropy are per token; pg_loss and kl_loss are
    per response (matching the loss).
    pg_loss + kl_loss equals the logged loss of the same epoch. Without a KL term, kl_loss is 0 and
    kl_ref is absent (there is no reference model). entropy is present only if pol_entropy_sum is."""
    p = {k[len(POL_PREFIX):]: m.pop(k) for k in [k for k in m if k.startswith(POL_PREFIX)]}
    if not p:
        return {}
    tok = max(p["tokens"], 1.0)
    n = max(p["responses"], 1.0)
    out = {
        "clip_frac": p["clipped"] / tok,
        "ratio_mean": p["ratio_sum"] / tok,
        "approx_kl_old": p["approx_kl_old_sum"] / tok,
        "pg_loss": -p["pg_resp_sum"] / n,
        "kl_loss": 0.0,
    }
    if "ratio_max" in m:
        out["ratio_max"] = m["ratio_max"]
    if "kl_ref_sum" in p and uses_kl(kl_coef):
        out["kl_ref"] = p["kl_ref_sum"] / tok
        out["kl_loss"] = kl_coef * p["kl_resp_sum"] / n
    if "entropy_sum" in p:
        out["entropy"] = p["entropy_sum"] / tok
    return out
