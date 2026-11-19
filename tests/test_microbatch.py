"""Micro-batching (gradient accumulation) must compute the same update as processing the whole batch.

Same weights, same seed (so the same rollouts on CPU), micro_batch_seqs 0 vs 3 (8 sequences ->
slices of 3, 3, 2). The loss and the pre-clip gradient norm detect any wrong loss scaling (AdamW
alone would hide it, since its update ignores the gradient's scale); parameters and PPO stats
must match too.
"""
import pytest
import torch

pytest.importorskip("transformers")

from tests._dist import run_world
from tests.test_step_cpu import ANSWERS, PROMPTS, make_ctx
from train.config import load_config
from train.distributed import DistState, reduce_metrics, seed_everything, setup, teardown
from train.loss import finalize_stats
from train.step import grpo_step, micro_slices

BASE = ["precision.mode=fp32", "grpo.batch_size=2", "grpo.K=4", "grpo.max_new_tokens=8",
        "grpo.ppo_epochs=2", "run.max_steps=2"]
CPU = DistState(False, 0, 1, 0, torch.device("cpu"), False)


def test_micro_slices():
    assert micro_slices(8, 0) == [slice(0, 8)]
    assert micro_slices(8, 8) == [slice(0, 8)] and micro_slices(8, 20) == [slice(0, 8)]
    assert micro_slices(8, 3) == [slice(0, 3), slice(3, 6), slice(6, 8)]


def run_once(micro: int):
    cfg = load_config([], BASE + [f"parallel.micro_batch_seqs={micro}"])
    seed_everything(0)
    ctx = make_ctx(cfg, CPU)
    seed_everything(1)
    local, _ = grpo_step(ctx, PROMPTS, ANSWERS, 0)
    local.update(finalize_stats(local, cfg.grpo.kl_coef))
    params = [p.detach().clone() for p in ctx.policy_core.parameters()]
    return local, params


def test_accumulated_update_equals_full_batch():
    full, p_full = run_once(0)
    micro, p_micro = run_once(3)
    assert full["micro_batches"] == 1 and micro["micro_batches"] == 3
    assert full["reward"] == micro["reward"] and full["rollout_tokens"] == micro["rollout_tokens"]  # same rollouts
    assert micro["loss"] == pytest.approx(full["loss"], rel=1e-5, abs=1e-7)
    assert micro["grad_norm"] == pytest.approx(full["grad_norm"], rel=1e-4)
    for k in ["clip_frac", "kl_ref", "approx_kl_old", "ratio_mean", "pg_loss", "kl_loss", "entropy"]:
        assert micro[k] == pytest.approx(full[k], rel=1e-4, abs=1e-7), k
    for a, b in zip(p_full, p_micro):
        assert torch.allclose(a, b, atol=1e-7)


def _ddp_micro_worker(rank, world_size):
    cfg = load_config([], BASE + ["parallel.micro_batch_seqs=2"])
    st = setup(cfg)
    seed_everything(123)
    ctx = make_ctx(cfg, st)
    seed_everything(123 + rank)
    local, _ = grpo_step(ctx, PROMPTS[rank:rank + 1], ANSWERS[rank:rank + 1], 0)   # 4 sequences, 2 slices
    m = reduce_metrics(local, st)
    m.update(finalize_stats(m, cfg.grpo.kl_coef))
    flat = torch.cat([p.detach().flatten() for p in ctx.policy_core.parameters()])
    out = {"micro_batches": local["micro_batches"], "checksum": flat.double().sum().item(), "m": m}
    teardown(st)
    return out


def test_ddp_no_sync_micro_batches_keep_replicas_identical(tmp_path):
    a, b = run_world(_ddp_micro_worker, 2, tmp_path)
    assert a["micro_batches"] == b["micro_batches"] == 2
    assert a["checksum"] == pytest.approx(b["checksum"], rel=0, abs=1e-6)
    assert a["m"] == b["m"]
