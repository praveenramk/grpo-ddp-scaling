"""O2 (fp16 KV cache) and O3 (attention backend during generation) in train/rollout.py.

CPU fp16 autocast runs the same Qwen2 module code and the same autocast cast rules as CUDA, so the
bit-exactness check here covers what O2 changes: where the fp32->fp16 key cast happens."""
import pytest
import torch

transformers = pytest.importorskip("transformers")
from torch.utils._python_dispatch import TorchDispatchMode

from train.config import load_config
from train.rollout import GenOptions, gen_options, generate, make_half_kv_cache

VOCAB, PAD, EOS = 64, 0, 1


def tiny_model():
    torch.manual_seed(0)
    cfg = transformers.Qwen2Config(vocab_size=VOCAB, hidden_size=32, intermediate_size=64,
                                   num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                                   max_position_embeddings=128, tie_word_embeddings=True,
                                   eos_token_id=EOS, pad_token_id=PAD)
    return transformers.Qwen2ForCausalLM(cfg).eval()


def cpu_fp16():
    return torch.autocast("cpu", dtype=torch.float16)


def prompts():
    ids = torch.randint(2, VOCAB, (2, 6), generator=torch.Generator().manual_seed(1))
    mask = torch.ones_like(ids)
    ids[1, :2], mask[1, :2] = PAD, 0            # left padding, as in training (mask -> repeat_kv path)
    return ids, mask


def rollout(model, opts, new_tokens=12):
    cfg = load_config(overrides=["grpo.K=3", f"grpo.max_new_tokens={new_tokens}"])
    ids, mask = prompts()
    torch.manual_seed(123)
    return generate(model, ids, mask, cfg, [EOS], PAD, cpu_fp16, opts)


class CastSizes(TorchDispatchMode):
    """Total elements of every fp32 -> fp16 conversion."""
    def __init__(self):
        super().__init__()
        self.elems = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        x = args[0] if args else None
        if (isinstance(x, torch.Tensor) and isinstance(out, torch.Tensor)
                and x.dtype == torch.float32 and out.dtype == torch.float16):
            self.elems += x.numel()
        return out


def test_half_cache_stores_fp16_and_appends():
    c = make_half_kv_cache()
    k, v = c.update(torch.randn(1, 2, 3, 4), torch.randn(1, 2, 3, 4), 0)
    assert k.dtype == v.dtype == torch.float16 and k.shape[-2] == 3
    k, v = c.update(torch.randn(1, 2, 1, 4), torch.randn(1, 2, 1, 4).half(), 0)
    assert k.dtype == torch.float16 and k.shape[-2] == 4


def test_default_cache_keys_are_fp32_under_autocast():
    """The bottleneck O2 removes: rotary embeddings promote keys to fp32, so they are cached in fp32."""
    model = tiny_model()
    ids, mask = prompts()
    with torch.no_grad(), cpu_fp16():
        cache = transformers.DynamicCache()
        model(ids, attention_mask=mask, past_key_values=cache, use_cache=True)
    k, _ = cache.update(torch.zeros(2, 2, 0, 8), torch.zeros(2, 2, 0, 8, dtype=torch.float16), 0)
    assert k.dtype == torch.float32


def test_fp16_kv_cache_is_bit_exact():
    model = tiny_model()
    base = rollout(model, GenOptions())
    opt = rollout(model, GenOptions(fp16_kv_cache=True))
    assert torch.equal(base, opt)


def test_fp16_kv_cache_scores_bit_exact():
    model = tiny_model()
    ids, mask = prompts()
    outs = []
    for opts in (GenOptions(), GenOptions(fp16_kv_cache=True)):
        with torch.no_grad(), cpu_fp16():
            o = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=10, min_new_tokens=10,
                               do_sample=False, output_scores=True, return_dict_in_generate=True,
                               pad_token_id=PAD, **opts.kwargs())
        outs.append(o)
    assert torch.equal(outs[0].sequences, outs[1].sequences)
    for a, b in zip(outs[0].scores, outs[1].scores):
        assert torch.equal(a, b)


def test_fp16_kv_cache_stops_cast_growth():
    """Default: fp32->fp16 cast volume grows with the sequence (the whole key cache, every token).
    O2: each token casts only its own new keys, so the volume per extra token stays small."""
    model = tiny_model()

    def cast_elems(opts, n):
        m = CastSizes()
        with m:
            rollout(model, opts, new_tokens=n)
        return m.elems

    grow_default = cast_elems(GenOptions(), 40) - cast_elems(GenOptions(), 4)
    half = GenOptions(fp16_kv_cache=True)
    grow_half = cast_elems(half, 40) - cast_elems(half, 4)
    assert grow_half < 0.4 * grow_default


def test_sdpa_backend_math_generates():
    model = tiny_model()
    out = rollout(model, GenOptions(sdpa_backend="math"))
    assert out.shape[0] == 2 * 3 and out.shape[1] > 6


def test_gen_options_from_config():
    cfg = load_config(overrides=["parallel.fp16_kv_cache=true", "parallel.generate_sdpa=math"])
    assert gen_options(cfg, fp16=True) == GenOptions(fp16_kv_cache=True, sdpa_backend="math")
    assert gen_options(cfg, fp16=False).fp16_kv_cache is False   # fp32 mode: nothing to cast
    off = gen_options(load_config(), fp16=True)
    assert off == GenOptions() and off.kwargs() == {}
    assert set(GenOptions(fp16_kv_cache=True).kwargs()) <= {"cache", "past_key_values"}
    with pytest.raises(ValueError):
        load_config(overrides=["parallel.generate_sdpa=flash"])
