"""Rollouts: generation, EOS set and EOS-aware masks/labels (ported from reference/grpo_train_v100.py).

The rollout phase of train/step.py: generate() samples K responses per prompt with the policy being
trained (collocated, on-policy: no separate inference engine, no weight copy), then build_masks()
marks which positions are trained. Everything here is local to one rank.

Generation is the step's largest phase and the part that does not scale with more GPUs: it runs one
forward pass per generated token for all B*K rows until the longest response ends, and each token
step costs ~1,470 small kernels (docs/BOTTLENECK_ANALYSIS.md G1). GenOptions holds the two exact
speed switches for it, O2 (fp16 KV cache) and O3 (attention backend); both default off and apply to
generation only, never to the logprob or update passes.
"""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass

import torch

IGNORE_INDEX = -100


# --------------------------------------------------------------------------
# Generation speed options (docs/BOTTLENECK_ANALYSIS.md O2, O3). Both default off.
# --------------------------------------------------------------------------
def _cache_kwarg() -> str:
    """Name of generate()'s cache argument: `cache` in recent transformers, `past_key_values` before."""
    try:
        from transformers.generation.utils import ALL_CACHE_NAMES
        return "cache" if "cache" in ALL_CACHE_NAMES else "past_key_values"
    except ImportError:
        return "past_key_values"


def make_half_kv_cache(dtype: torch.dtype = torch.float16):
    """A DynamicCache that stores keys and values in `dtype` (O2).

    Under fp16 autocast, Qwen2's rotary embedding multiplies the fp16 keys by fp32 cos/sin, so the
    keys come out fp32 and the default cache stores them in fp32. Attention then casts the WHOLE
    key cache to fp16 again in every layer at every token step. Casting each new key once, when it
    is stored, gives attention bit-identical fp16 inputs: autocast would have produced exactly these
    values. Only the casts move; nothing that is computed changes."""
    from transformers import DynamicCache

    class HalfKVCache(DynamicCache):
        def update(self, key_states, value_states, layer_idx, *args, **kwargs):
            return super().update(key_states.to(dtype), value_states.to(dtype), layer_idx, *args, **kwargs)

    return HalfKVCache()



@dataclass
class GenOptions:
    """Generation-only options (O2/O3), built once from the config by gen_options()."""
    fp16_kv_cache: bool = False   # O2: store the KV cache in fp16 (exact; only with fp16 autocast)
    sdpa_backend: str = "default" # O3: attention kernel during generation only (default = PyTorch's choice)

    def kwargs(self) -> dict:
        """Extra generate() arguments; a fresh cache per call."""
        return {_cache_kwarg(): make_half_kv_cache()} if self.fp16_kv_cache else {}

    def context(self):
        """Context manager that restricts scaled-dot-product attention to the chosen backend."""
        if self.sdpa_backend == "default":
            return nullcontext()
        from torch.nn.attention import SDPBackend, sdpa_kernel
        return sdpa_kernel({"math": SDPBackend.MATH, "efficient": SDPBackend.EFFICIENT_ATTENTION}[self.sdpa_backend])


def gen_options(cfg, fp16: bool) -> GenOptions:
    """GenOptions from cfg.parallel. The fp16 KV cache is used only in fp16 mode: in fp32 mode the keys
    are already in the compute dtype, so there is no per-token cast to remove."""
    p = cfg.parallel
    return GenOptions(fp16_kv_cache=p.fp16_kv_cache and fp16, sdpa_backend=p.generate_sdpa)


def generate(policy_core, input_ids: torch.Tensor, prompt_mask: torch.Tensor, cfg, eos_ids: list[int],
             pad_token_id: int, autocast=nullcontext, opts: GenOptions | None = None) -> torch.Tensor:
    """K sampled rollouts per prompt -> [B*K, prompt_len + resp_len]; rows i*K..i*K+K-1 = prompt i.

    top_k=0 and repetition_penalty=1.0 override Qwen's generation_config, which would otherwise
    add top-k and a repetition penalty (rollouts must be sampled from the policy we train on).
    Call through the unwrapped model (policy.module under DDP): no DDP hooks, no communication.

    Output width = P + R, where R (<= max_new_tokens) is set by the longest response: finished rows
    keep being padded until every row has stopped. transformers checks "all rows finished?" on the
    host every token step (~2 syncs per token step in prof_1gpu); those syncs are part of the
    work, not of the instrumentation. No gradients; runs under fp16 autocast in fp16 mode."""
    g = cfg.grpo
    opts = opts or GenOptions()
    with torch.no_grad(), autocast(), opts.context():
        return policy_core.generate(
            input_ids=input_ids, attention_mask=prompt_mask,
            max_new_tokens=g.max_new_tokens, do_sample=True, num_return_sequences=g.K,
            top_p=g.top_p, temperature=g.temperature, top_k=0, repetition_penalty=1.0,
            eos_token_id=eos_ids, pad_token_id=pad_token_id, **opts.kwargs(),
        )


def build_eos_ids(gen_cfg_eos, tokenizer_eos: int) -> list[int]:
    """EOS ids = generation_config.eos_token_id (int or list, may be None) ∪ tokenizer.eos_token_id."""
    eos = gen_cfg_eos if gen_cfg_eos is not None else tokenizer_eos
    eos = eos if isinstance(eos, (list, tuple)) else [eos]
    return sorted(set(eos) | {tokenizer_eos})


@dataclass
class RolloutMasks:
    """Masks and labels of one rollout batch (N = B*K rows, P = padded prompt length, R = generated width)."""
    resp: torch.Tensor          # [B*K, R] generated tokens
    resp_mask: torch.Tensor     # [B*K, R] 1 up to and including the first EOS
    is_eos: torch.Tensor        # [B*K, R] bool
    attn_mask: torch.Tensor     # [B*K, P+R]
    action_mask: torch.Tensor   # [B*K, P+R] 1 only on kept response tokens
    labels: torch.Tensor        # [B*K, P+R] gens with -100 where action_mask == 0


def build_masks(gens: torch.Tensor, prompt_mask: torch.Tensor, prompt_len: int, K: int,
                eos_tensor: torch.Tensor) -> RolloutMasks:
    """gens: [B*K, P+R] from generate(num_return_sequences=K) (rows i*K..i*K+K-1 = prompt i);
    prompt_mask: [B, P] tokenizer attention mask (left padded).

    A response is kept up to and including its first EOS (any id in eos_tensor), so the model is
    trained to stop. Everything after it is masked out, which also covers padding when the pad id is
    itself an EOS id. Prompt tokens are attended to but never trained (action_mask 0, label -100).
    Rows without any EOS were truncated at max_new_tokens and are kept whole."""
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
