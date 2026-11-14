import math

import torch

from train.advantages import group_advantages


def test_hand_computed_group():
    r = torch.tensor([[0.0, 1.0, 3.0, 0.0]])
    adv, frac = group_advantages(r)
    mean = 1.0
    std = math.sqrt(((0 - 1) ** 2 + 0 + (3 - 1) ** 2 + 1) / 3)  # unbiased
    expected = [(x - mean) / std for x in [0.0, 1.0, 3.0, 0.0]]
    assert torch.allclose(adv[0], torch.tensor(expected))
    assert frac == 0.0


def test_all_equal_group_zero_advantage():
    adv, frac = group_advantages(torch.full((1, 4), 3.0))
    assert torch.equal(adv, torch.zeros(1, 4))
    assert frac == 1.0


def test_mixed_batch():
    r = torch.tensor([[1.0, 1.0, 1.0, 1.0], [0.0, 3.0, 0.0, 3.0]])
    adv, frac = group_advantages(r)
    assert frac == 0.5
    assert torch.equal(adv[0], torch.zeros(4))
    assert torch.allclose(adv[1].mean(), torch.tensor(0.0))
    assert torch.allclose(adv[1].std(), torch.tensor(1.0))
