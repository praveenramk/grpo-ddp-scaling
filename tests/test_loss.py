import math

import pytest
import torch

from train.loss import grpo_loss

B, K, T = 2, 3, 5
CLIP, KL = 0.2, 0.005


def rand_inputs(seed=0):
    g = torch.Generator().manual_seed(seed)
    lp = lambda: -torch.rand(B, K, T, generator=g) * 3
    adv = torch.randn(B, K, generator=g)
    mask = (torch.rand(B, K, T, generator=g) > 0.3).float()
    return lp(), lp(), lp(), adv, mask


def reference_loop(new, old, ref, adv, mask):
    total = 0.0
    for b in range(B):
        for k in range(K):
            s, n = 0.0, 0.0
            for t in range(T):
                if mask[b, k, t] == 0:
                    continue
                ratio = torch.exp(new[b, k, t] - old[b, k, t])
                a = adv[b, k]
                obj = min(ratio * a, ratio.clamp(1 - CLIP, 1 + CLIP) * a)
                d = ref[b, k, t] - new[b, k, t]
                kl = torch.exp(d) - d - 1
                s += obj - KL * kl
                n += 1
            total += s / max(n, 1.0)
    return -total / (B * K)


def test_matches_hand_loop():
    new, old, ref, adv, mask = rand_inputs()
    got = grpo_loss(new, old, ref, adv, mask, CLIP, KL)
    assert torch.allclose(got, torch.as_tensor(reference_loop(new, old, ref, adv, mask)), atol=1e-6)


def test_identity_policy_ratio_one_kl_zero():
    new, _, _, adv, mask = rand_inputs()
    mask = torch.ones_like(mask)
    adv = adv - adv.mean(dim=-1, keepdim=True)  # group-normalized advantages sum to zero
    loss = grpo_loss(new, new.clone(), new.clone(), adv, mask, CLIP, KL)
    assert torch.allclose(loss, torch.tensor(0.0), atol=1e-6)
    # with a non-centred advantage the loss is just -mean(A)
    adv2 = torch.full((B, K), 0.7)
    assert torch.allclose(grpo_loss(new, new, new, adv2, mask, CLIP, KL), torch.tensor(-0.7))


def test_clipping_engages():
    mask = torch.ones(1, 1, 1)
    old = torch.zeros(1, 1, 1)
    adv = torch.ones(1, 1)
    # ratio = e^0.5 > 1.2 with A > 0: objective clipped -> no PPO gradient (only tiny KL gradient)
    new = torch.full((1, 1, 1), 0.5, requires_grad=True)
    loss = grpo_loss(new, old, new.detach(), adv, mask, CLIP, kl_coef=0.0)
    loss.backward()
    assert torch.allclose(loss, torch.tensor(-(1 + CLIP)))
    assert new.grad.abs().item() == 0.0
    # inside the trust region the gradient is -ratio * A
    new = torch.full((1, 1, 1), 0.05, requires_grad=True)
    grpo_loss(new, old, new.detach(), adv, mask, CLIP, kl_coef=0.0).backward()
    assert torch.allclose(new.grad, -torch.exp(torch.tensor(0.05)).view(1, 1, 1))
    # ratio < 1 - eps with A < 0: also clipped
    new = torch.full((1, 1, 1), -0.5, requires_grad=True)
    grpo_loss(new, old, new.detach(), -adv, mask, CLIP, kl_coef=0.0).backward()
    assert new.grad.abs().item() == 0.0


def test_masked_tokens_do_not_change_loss():
    new, old, ref, adv, mask = rand_inputs()
    base = grpo_loss(new, old, ref, adv, mask, CLIP, KL)
    noise = torch.randn(B, K, T) * 5 * (1 - mask)
    changed = grpo_loss(new + noise, old - noise, ref + 2 * noise, adv, mask, CLIP, KL)
    assert torch.allclose(base, changed, atol=1e-6)


def test_empty_response_counts_clamped():
    new, old, ref, adv, _ = rand_inputs()
    loss = grpo_loss(new, old, ref, adv, torch.zeros(B, K, T), CLIP, KL)
    assert torch.isfinite(loss) and loss.item() == 0.0


def test_accepts_expanded_advantages():
    new, old, ref, adv, mask = rand_inputs()
    a = grpo_loss(new, old, ref, adv, mask, CLIP, KL)
    b = grpo_loss(new, old, ref, adv.unsqueeze(-1).expand(B, K, T), mask, CLIP, KL)
    assert torch.equal(a, b)


# ---- diagnostics (grpo_loss_stats -> stats_to_local -> [cross-rank sum] -> finalize_stats) ----
from train.loss import add_stats, finalize_stats, grpo_loss_stats, grpo_per_response, stats_to_local


def fin(stats, kl_coef):
    return finalize_stats(stats_to_local(stats), kl_coef)


def test_stats_split_loss_into_pg_and_kl():
    new, old, ref, adv, mask = rand_inputs()
    loss = grpo_loss(new, old, ref, adv, mask, CLIP, KL)
    s = fin(grpo_loss_stats(new, old, ref, adv, mask, CLIP), KL)
    assert s["pg_loss"] + s["kl_loss"] == pytest.approx(loss.item(), abs=1e-6)
    assert s["kl_loss"] >= 0 and s["kl_ref"] >= 0


def test_stats_at_ratio_one():
    new, _, _, adv, mask = rand_inputs()
    s = fin(grpo_loss_stats(new, new.clone(), new.clone(), adv, mask, CLIP), KL)
    assert s["clip_frac"] == 0.0 and s["approx_kl_old"] == pytest.approx(0.0, abs=1e-7)
    assert s["ratio_mean"] == pytest.approx(1.0) and s["ratio_max"] == pytest.approx(1.0)
    assert s["kl_ref"] == pytest.approx(0.0, abs=1e-7)


def test_clip_fraction_counts_only_valid_tokens():
    old = torch.zeros(1, 1, 4)
    new = torch.tensor([[[0.5, 0.0, -0.5, 0.05]]])          # ratios e^.5, 1, e^-.5, e^.05
    mask = torch.tensor([[[1.0, 1.0, 1.0, 0.0]]])            # last token masked
    s = fin(grpo_loss_stats(new, old, new, torch.ones(1, 1), mask, CLIP), KL)
    assert s["clip_frac"] == pytest.approx(2 / 3)            # |ratio-1| > 0.2 on 2 of 3 valid tokens
    assert s["ratio_max"] == pytest.approx(math.exp(0.5))


def test_micro_batch_stats_combine_to_full_batch():
    new, old, ref, adv, mask = rand_inputs()
    n, kk, t = new.shape
    flat = lambda x: x.reshape(n * kk, *x.shape[2:])
    full = fin(grpo_loss_stats(new, old, ref, adv, mask, CLIP), KL)
    parts = None
    for sl in (slice(0, 4), slice(4, 6)):
        parts = add_stats(parts, grpo_loss_stats(flat(new)[sl], flat(old)[sl], flat(ref)[sl],
                                                  adv.reshape(-1)[sl], flat(mask)[sl], CLIP))
    combined = fin(parts, KL)
    for k in full:
        assert combined[k] == pytest.approx(full[k], rel=1e-6, abs=1e-8), k
    per_resp = grpo_per_response(new, old, ref, adv, mask, CLIP, KL)
    assert torch.allclose(-per_resp.mean(), grpo_loss(new, old, ref, adv, mask, CLIP, KL))


# ---- no KL term (kl_coef = 0, no reference model) ----
def test_no_kl_matches_ppo_term_only():
    new, old, ref, adv, mask = rand_inputs()
    without = grpo_per_response(new, old, None, adv, mask, CLIP, 0.0)
    with_ref_but_zero = grpo_per_response(new, old, ref, adv, mask, CLIP, 0.0)
    pg_only = -fin(grpo_loss_stats(new, old, ref, adv, mask, CLIP), KL)["pg_loss"]
    assert torch.equal(without, with_ref_but_zero)
    assert torch.allclose(without.mean(), torch.tensor(pg_only), atol=1e-6)


def test_no_kl_is_finite_where_kl_would_overflow():
    new, old, _, adv, mask = rand_inputs()
    huge_ref = new + 200.0                                   # exp(200) overflows fp32 to inf
    assert not torch.isfinite(grpo_loss(new, old, huge_ref, adv, mask, CLIP, KL))
    assert torch.isfinite(grpo_loss(new, old, huge_ref, adv, mask, CLIP, 0.0))   # KL skipped, not 0 * inf


def test_no_kl_stats_and_missing_reference_guard():
    new, old, _, adv, mask = rand_inputs()
    s = fin(grpo_loss_stats(new, old, None, adv, mask, CLIP), 0.0)
    assert "kl_ref" not in s and s["kl_loss"] == 0.0
    assert s["pg_loss"] == pytest.approx(grpo_loss(new, old, None, adv, mask, CLIP, 0.0).item(), abs=1e-6)
    with pytest.raises(ValueError):
        grpo_per_response(new, old, None, adv, mask, CLIP, KL)   # beta > 0 needs reference log-probs


def test_cross_rank_sums_are_token_weighted():
    """Two 'ranks' with very different response-token counts: summing the pol_* parts (what
    reduce_metrics does) and finalizing once must equal the stats of the combined batch, while the
    plain mean of per-rank ratios would not."""
    new, old, ref, adv, mask = rand_inputs()
    n, kk, t = new.shape
    flat = lambda x: x.reshape(n * kk, *x.shape[2:])
    mask = flat(mask).clone()
    mask[:4, 2:] = 0.0                                      # rank 0: short responses, rank 1: long ones
    full = fin(grpo_loss_stats(flat(new), flat(old), flat(ref), adv.reshape(-1), mask, CLIP), KL)
    ranks = [stats_to_local(grpo_loss_stats(flat(new)[sl], flat(old)[sl], flat(ref)[sl],
                                            adv.reshape(-1)[sl], mask[sl], CLIP))
             for sl in (slice(0, 4), slice(4, n * kk))]
    for r in ranks:
        r["pol_entropy_sum"] = 0.5 * r["pol_tokens"]       # entropy 0.5 per token on both ranks
    reduced = {k: (max(r[k] for r in ranks) if k.endswith("_max") else sum(r[k] for r in ranks))
               for k in ranks[0]}
    merged = finalize_stats(reduced, KL)
    assert not any(k.startswith("pol_") for k in reduced)   # finalize pops the raw sums
    for k in full:
        assert merged[k] == pytest.approx(full[k], rel=1e-6, abs=1e-8), k
    assert merged["entropy"] == pytest.approx(0.5)
    assert ranks[0]["pol_tokens"] != ranks[1]["pol_tokens"]
