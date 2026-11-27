"""O1 (parallel.reuse_epoch0_logprobs): skipping the separate old_logprobs pass must not change the update.

Same weights and seed (same rollouts on CPU), switch off vs on. The old-policy log-probs then come from
the update's first forward instead of a separate no-grad pass over the same weights, so loss, gradient
norm, updated parameters and the PPO diagnostics (ratio, clip fraction, approx KL, entropy) must match.
Checked with 1 epoch (the study setting, ratio exactly 1) and 2 epochs (later epochs reuse epoch 0's
log-probs), with and without micro-batching.
"""
import pytest
import torch

pytest.importorskip("transformers")

from tests.test_microbatch import BASE, CPU
from tests.test_step_cpu import ANSWERS, PROMPTS, make_ctx
from train.config import load_config
from train.distributed import seed_everything
from train.loss import finalize_stats
from train.step import grpo_step


def run_once(reuse: bool, epochs: int, micro: int):
    cfg = load_config([], BASE + [f"grpo.ppo_epochs={epochs}", f"parallel.micro_batch_seqs={micro}",
                                  f"parallel.reuse_epoch0_logprobs={str(reuse).lower()}"])
    seed_everything(0)
    ctx = make_ctx(cfg, CPU)
    seed_everything(1)
    local, _ = grpo_step(ctx, PROMPTS, ANSWERS, 0)
    local.update(finalize_stats(local, cfg.grpo.kl_coef))
    return local, [p.detach().clone() for p in ctx.policy_core.parameters()]


@pytest.mark.parametrize("epochs, micro", [(1, 0), (1, 3), (2, 3)])
def test_reuse_matches_separate_old_pass(epochs, micro):
    base, p_base = run_once(False, epochs, micro)
    fast, p_fast = run_once(True, epochs, micro)
    assert base["rollout_tokens"] == fast["rollout_tokens"] and base["reward"] == fast["reward"]   # same rollouts
    assert "t_old_logprobs" in base and "t_old_logprobs" not in fast                              # the pass is gone
    assert fast["loss"] == pytest.approx(base["loss"], rel=1e-5, abs=1e-7)
    assert fast["grad_norm"] == pytest.approx(base["grad_norm"], rel=1e-5)
    for k in ["clip_frac", "ratio_mean", "approx_kl_old", "pg_loss", "kl_loss", "kl_ref", "entropy"]:
        assert fast[k] == pytest.approx(base[k], rel=1e-5, abs=1e-6), k
    for a, b in zip(p_base, p_fast):
        assert torch.allclose(a, b, atol=1e-7)
    if epochs == 1:
        assert fast["ratio_mean"] == pytest.approx(1.0) and fast["clip_frac"] == 0.0
