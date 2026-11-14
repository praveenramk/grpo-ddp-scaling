"""Per-token log-probs. The chunked (memory-saving) version is added in milestone P3."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from train.rollout import IGNORE_INDEX


def token_logprobs(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Log-prob of each next token, computed in fp32. logits [N, T, V], labels [N, T] -> [N, T-1].
    Positions with label -100 get 0."""
    logits = logits[:, :-1, :].float()
    tgt = labels[:, 1:]
    return -F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1),
                            reduction="none", ignore_index=IGNORE_INDEX).view(tgt.shape)
