"""End-to-end GRPO steps on CPU with a tiny random Qwen2 model (no download) and a stub tokenizer.

Catches shape/plumbing bugs in train/step.py before any GPU time is spent. fp32 only (CPU).
"""
import copy

import pytest
import torch

transformers = pytest.importorskip("transformers")

from tests._dist import run_world
from train.config import load_config
from train.distributed import DistState, reduce_metrics, seed_everything, setup, teardown, wrap_ddp
from train.precision import autocast_ctx, make_scaler
from train.rollout import build_eos_ids
from train.step import StepContext, build_optimizer, grpo_step

PAD, EOS, VOCAB = 0, 1, 64
OVERRIDES = ["precision.mode=fp32", "grpo.batch_size=2", "grpo.K=4", "grpo.max_new_tokens=8",
             "grpo.ppo_epochs=2", "run.max_steps=2"]
GOOD = "<reasoning>r</reasoning><answer>1</answer>"


class StubTokenizer:
    """Char-level tokenizer with left padding. Decoding maps a response to a well-formatted correct
    answer when its first token id is even, so rewards (and advantages) vary within a group."""
    pad_token_id, eos_token_id = PAD, EOS

    def __call__(self, prompts, return_tensors="pt", padding=True):
        ids = [[2 + (ord(c) % (VOCAB - 2)) for c in p] for p in prompts]
        n = max(map(len, ids))
        input_ids = torch.tensor([[PAD] * (n - len(x)) + x for x in ids])
        mask = torch.tensor([[0] * (n - len(x)) + [1] * len(x) for x in ids])
        return {"input_ids": input_ids, "attention_mask": mask}

    def batch_decode(self, seqs, skip_special_tokens=True):
        return [GOOD if int(s[0]) % 2 == 0 else "garbage" for s in seqs]


def tiny_model():
    cfg = transformers.Qwen2Config(vocab_size=VOCAB, hidden_size=32, intermediate_size=64,
                                   num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                                   max_position_embeddings=128, tie_word_embeddings=True,
                                   eos_token_id=EOS, pad_token_id=PAD)
    model = transformers.Qwen2ForCausalLM(cfg)
    model.generation_config.eos_token_id = EOS
    model.generation_config.pad_token_id = PAD
    return model


def make_ctx(cfg, st):
    tok = StubTokenizer()
    policy = tiny_model().to(st.device)
    ref = copy.deepcopy(policy).eval()
    for p in ref.parameters():
        p.requires_grad = False
    policy.train()
    eos_ids = build_eos_ids(policy.generation_config.eos_token_id, tok.eos_token_id)
    core = policy
    policy = wrap_ddp(policy, cfg, st)
    opt = build_optimizer(policy, cfg)
    return StepContext(cfg=cfg, st=st, policy=policy, policy_core=core, ref_model=ref, tokenizer=tok,
                       optimizer=opt, scaler=make_scaler(cfg), eos_ids=eos_ids,
                       eos_tensor=torch.tensor(eos_ids, device=st.device), autocast=autocast_ctx(cfg),
                       fp16=False)


PROMPTS, ANSWERS = ["What is 1?", "Say one"], ["1", "1"]
EXPECTED_KEYS = {"reward", "format", "correct", "zero_adv_frac", "loss", "grad_norm", "skipped_updates",
                 "resp_len_mean", "resp_len_max", "truncated_frac", "pad_efficiency", "rollout_tokens",
                 "train_tokens", "t_step", "t_other", "mem_peak", "lr"} | \
                {f"t_{p}" for p in ["prep", "rollout", "old_logprobs", "ref_logprobs", "reward", "update"]}


def test_two_steps_single_process():
    cfg = load_config([], OVERRIDES)
    st = DistState(False, 0, 1, 0, torch.device("cpu"), False)
    seed_everything(0)
    ctx = make_ctx(cfg, st)
    before = [p.detach().clone() for p in ctx.policy_core.parameters()]
    ref_before = [p.detach().clone() for p in ctx.ref_model.parameters()]
    for step in range(2):
        local, sample = grpo_step(ctx, PROMPTS, ANSWERS, step)
        assert EXPECTED_KEYS <= set(local)
        assert torch.isfinite(torch.tensor(local["loss"]))
        assert local["skipped_updates"] == 0
        assert 1 <= local["resp_len_mean"] <= cfg.grpo.max_new_tokens
        assert local["t_other"] >= -1e-3   # phases are nested inside the step timer
        assert local["train_tokens"] % cfg.grpo.ppo_epochs == 0
        assert set(sample) == {"step", "gold", "pred", "format", "correct", "response"}
        m = reduce_metrics(local, st)
        assert m["rollout_imbalance"] == 1.0
    assert any(not torch.equal(a, b) for a, b in zip(before, ctx.policy_core.parameters()))
    assert all(torch.equal(a, b) for a, b in zip(ref_before, ctx.ref_model.parameters()))
    assert ctx.policy_core.training


def _ddp_worker(rank, world_size):
    cfg = load_config([], OVERRIDES)
    st = setup(cfg)
    seed_everything(123)                # same init on all ranks (DDP also broadcasts rank 0's weights)
    ctx = make_ctx(cfg, st)
    seed_everything(123 + rank)         # different rollouts per rank, as in training
    local, _ = grpo_step(ctx, PROMPTS[rank:rank + 1], ANSWERS[rank:rank + 1], 0)
    m = reduce_metrics(local, st)
    flat = torch.cat([p.detach().flatten() for p in ctx.policy_core.parameters()])
    out = {"use_ddp": st.use_ddp, "ddp_type": type(ctx.policy).__name__, "m": m, "local": local,
           "param_checksum": flat.double().sum().item(), "param_absmax": flat.abs().max().item()}
    teardown(st)
    return out


def test_one_step_ddp_two_gloo_ranks(tmp_path):
    a, b = run_world(_ddp_worker, 2, tmp_path)
    assert a["use_ddp"] and a["ddp_type"] == "DistributedDataParallel"
    # DDP all-reduces gradients, so both replicas stay identical after the update
    assert a["param_checksum"] == pytest.approx(b["param_checksum"], rel=0, abs=1e-6)
    assert a["m"] == b["m"]
    assert a["m"]["rollout_tokens"] == a["local"]["rollout_tokens"] + b["local"]["rollout_tokens"]
    assert a["m"]["t_rollout"] == max(a["local"]["t_rollout"], b["local"]["t_rollout"])
