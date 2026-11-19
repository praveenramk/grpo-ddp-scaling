import math
import torch

from train.logprobs import token_logprobs


def test_matches_manual_log_softmax_gather():
    g = torch.Generator().manual_seed(0)
    N, T, V = 3, 6, 11
    logits = torch.randn(N, T, V, generator=g)
    labels = torch.randint(0, V, (N, T), generator=g)
    labels[0, :3] = -100
    out = token_logprobs(logits, labels)
    assert out.shape == (N, T - 1)
    lsm = torch.log_softmax(logits[:, :-1].float(), dim=-1)
    tgt = labels[:, 1:]
    manual = lsm.gather(-1, tgt.clamp_min(0).unsqueeze(-1)).squeeze(-1) * (tgt != -100)
    assert torch.allclose(out, manual, atol=1e-6)
    assert (out[0, :2] == 0).all()


def test_fp16_logits_computed_in_fp32():
    logits = torch.randn(1, 4, 7).half()
    labels = torch.randint(0, 7, (1, 4))
    assert token_logprobs(logits, labels).dtype == torch.float32


def test_logprobs_and_entropy():
    from train.logprobs import token_logprobs_and_entropy
    g = torch.Generator().manual_seed(1)
    N, T, V = 3, 7, 13
    logits = torch.randn(N, T, V, generator=g) * 3
    labels = torch.randint(0, V, (N, T), generator=g)
    labels[1, :4] = -100
    lp, ent = token_logprobs_and_entropy(logits, labels, chunk=4)     # chunk boundary inside T-1 = 6
    assert torch.equal(lp, token_logprobs(logits, labels))
    p = torch.softmax(logits[:, :-1], dim=-1)
    manual = -(p * torch.log(p)).sum(-1)
    assert ent.shape == (N, T - 1) and torch.allclose(ent, manual, atol=1e-5)
    assert (ent >= 0).all() and (ent <= math.log(V) + 1e-5).all()
