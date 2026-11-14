import torch

from train.config import Config
from train.step import build_optimizer, check_unimplemented

import pytest


def test_weight_decay_only_on_matrices():
    model = torch.nn.Sequential(torch.nn.Embedding(10, 4), torch.nn.Linear(4, 4), torch.nn.LayerNorm(4))
    model[0].weight.requires_grad_(True)
    cfg = Config()
    opt = build_optimizer(model, cfg)
    decay, no_decay = opt.param_groups
    assert decay["weight_decay"] == cfg.optim.weight_decay and no_decay["weight_decay"] == 0.0
    assert all(p.dim() >= 2 for p in decay["params"]) and len(decay["params"]) == 2
    assert all(p.dim() < 2 for p in no_decay["params"]) and len(no_decay["params"]) == 3
    assert opt.param_groups[0]["lr"] == cfg.optim.lr


def test_frozen_params_excluded():
    model = torch.nn.Linear(4, 4)
    model.bias.requires_grad_(False)
    opt = build_optimizer(model, Config())
    assert sum(len(g["params"]) for g in opt.param_groups) == 1


def test_unimplemented_options_fail_early():
    check_unimplemented(Config())
    cfg = Config()
    cfg.memory.chunked_logprobs = True
    with pytest.raises(NotImplementedError, match="P3"):
        check_unimplemented(cfg)
