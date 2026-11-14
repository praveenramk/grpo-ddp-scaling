"""Rollouts: generation, EOS set and EOS-aware masks/labels (ported from reference/grpo_train_v100.py)."""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass

import torch

IGNORE_INDEX = -100


def generate(policy_core, input_ids: torch.Tensor, prompt_mask: torch.Tensor, cfg, eos_ids: list[int],
             pad_token_id: int, autocast=nullcontext) -> torch.Tensor:
    """K sampled rollouts per prompt -> [B*K, prompt_len + resp_len]; rows i*K..i*K+K-1 = prompt i.

    top_k=0 and repetition_penalty=1.0 override Qwen's generation_config, which would otherwise
    add top-k and a repetition penalty (rollouts must be sampled from the policy we train on).
    Call through the unwrapped model (policy.module under DDP)."""
    g = cfg.grpo
    with torch.no_grad(), autocast():
        return policy_core.generate(
            input_ids=input_ids, attention_mask=prompt_mask,
            max_new_tokens=g.max_new_tokens, do_sample=True, num_return_sequences=g.K,
            top_p=g.top_p, temperature=g.temperature, top_k=0, repetition_penalty=1.0,
            eos_token_id=eos_ids, pad_token_id=pad_token_id,
        )


def build_eos_ids(gen_cfg_eos, tokenizer_eos: int) -> list[int]:
    """EOS ids = generation_config.eos_token_id (int or list, may be None) ∪ tokenizer.eos_token_id."""
    eos = gen_cfg_eos if gen_cfg_eos is not None else tokenizer_eos
    eos = eos if isinstance(eos, (list, tuple)) else [eos]
    return sorted(set(eos) | {tokenizer_eos})


@dataclass
class RolloutMasks:
    resp: torch.Tensor          # [B*K, R] generated tokens
    resp_mask: torch.Tensor     # [B*K, R] 1 up to and including the first EOS
    is_eos: torch.Tensor        # [B*K, R] bool
    attn_mask: torch.Tensor     # [B*K, P+R]
    action_mask: torch.Tensor   # [B*K, P+R] 1 only on kept response tokens
    labels: torch.Tensor        # [B*K, P+R] gens with -100 where action_mask == 0


def build_masks(gens: torch.Tensor, prompt_mask: torch.Tensor, prompt_len: int, K: int,
                eos_tensor: torch.Tensor) -> RolloutMasks:
    """gens: [B*K, P+R] from generate(num_return_sequences=K) (rows i*K..i*K+K-1 = prompt i);
    prompt_mask: [B, P] tokenizer attention mask (left padded)."""
    resp = gens[:, prompt_len:]
    is_eos = torch.isin(resp, eos_tensor)
    after_eos = (is_eos.long().cumsum(dim=1) - is_eos.long()) > 0  # strictly after the first EOS
    resp_mask = (~after_eos).long()                                 # keeps the EOS token itself
    attn_mask = torch.cat([prompt_mask.repeat_interleave(K, dim=0), resp_mask], dim=1)
    action_mask = torch.cat([torch.zeros_like(prompt_mask).repeat_interleave(K, dim=0), resp_mask], dim=1)
    labels = gens.clone()
    labels[action_mask == 0] = IGNORE_INDEX
    return RolloutMasks(resp, resp_mask, is_eos, attn_mask, action_mask, labels)


def valid_mask_from(action_mask: torch.Tensor, B: int, K: int) -> torch.Tensor:
    """[B, K, T-1] float mask aligned with the shifted labels (labels[:, 1:])."""
    return action_mask[:, 1:].float().view(B, K, -1)
