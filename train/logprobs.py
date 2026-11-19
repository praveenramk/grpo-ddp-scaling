"""Per-token log-probs (full logits). The chunked memory-saving version is P3 (planned)."""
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
    """(token_logprobs(logits, labels), entropy of the next-token distribution), both [N, T-1].

    For the no-grad old-policy pass. ONE log_softmax per chunk of positions gives both outputs:
    the log-prob is gathered from it (cross_entropy is exactly log_softmax + this gather, so the
    values equal token_logprobs) and the entropy -sum(p log p) reuses it, so there is no second
    vocabulary-wide normalization. Extra memory is bounded by `chunk` positions."""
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
