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
