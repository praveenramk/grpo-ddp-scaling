"""Per-token log-probs (full logits). The chunked memory-saving version is P3 (planned).

Used by three passes of train/step.py: old_logprobs and ref_logprobs (no grad) and every PPO epoch of
the update (with grad). Convention: logits[:, t] predicts labels[:, t + 1], so outputs have T-1
positions and align with valid_mask (train/rollout.py::valid_mask_from).

Log-probs are computed in fp32 even under fp16 autocast, as in the reference: a log-softmax over
Qwen's 152k-token vocabulary is imprecise in fp16, and the ratio exp(lp_new - lp_old) amplifies
small errors. The cost is memory:
the [N, T, V] logits plus their fp32 copy are the largest short-lived tensors of the logprob and
update phases (docs/BOTTLENECK_ANALYSIS.md §4); micro-batching bounds N.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from train.rollout import IGNORE_INDEX

ENTROPY_CHUNK = 128   # sequence positions per chunk when computing entropy (bounds the extra memory)


def token_logprobs(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Log-prob of each next token, computed in fp32. logits [N, T, V], labels [N, T] -> [N, T-1].
    Positions with label -100 get 0."""
    logits = logits[:, :-1, :].float()
    tgt = labels[:, 1:]
    return -F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1),
                            reduction="none", ignore_index=IGNORE_INDEX).view(tgt.shape)


@torch.no_grad()
def token_logprobs_and_entropy(logits: torch.Tensor, labels: torch.Tensor,
                               chunk: int = ENTROPY_CHUNK) -> tuple[torch.Tensor, torch.Tensor]:
    """(token_logprobs(logits, labels), entropy of the next-token distribution), both [N, T-1], fp32.

    For the no-grad old-policy pass. ONE log_softmax per chunk of positions gives both outputs:
    the log-prob is gathered from it (cross_entropy is exactly log_softmax + this gather, so the
    values equal token_logprobs) and the entropy -sum(p log p) reuses it, so there is no second
    vocabulary-wide normalization. Extra memory is bounded by `chunk` positions.

    Entropy is returned for every position, prompt included; callers weight it with valid_mask.
    With reuse_epoch0_logprobs (O1) the update calls this on detached logits, as a diagnostic only."""
    shifted = logits[:, :-1, :]
    tgt = labels[:, 1:]
    lp = torch.empty(tgt.shape, dtype=torch.float32, device=logits.device)
    ent = torch.empty(tgt.shape, dtype=torch.float32, device=logits.device)
    for s in range(0, shifted.shape[1], chunk):
        logp = torch.log_softmax(shifted[:, s:s + chunk, :].float(), dim=-1)
        t = tgt[:, s:s + chunk]
        valid = t != IGNORE_INDEX
        picked = logp.gather(-1, t.clamp_min(0).unsqueeze(-1)).squeeze(-1)
        lp[:, s:s + chunk] = torch.where(valid, picked, torch.zeros_like(picked))
        ent[:, s:s + chunk] = -(logp.exp() * logp).sum(dim=-1)
        del logp
    return lp, ent
