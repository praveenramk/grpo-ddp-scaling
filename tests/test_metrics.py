import pytest
import torch
import torch.distributed as dist

from tests._dist import run_world
from train.config import Config
from train.distributed import DistState, reduce_metrics, setup, teardown


def fake_metrics(rank):
    return {"t_rollout": [2.0, 4.0][rank], "t_update": [3.0, 1.0][rank], "mem_peak": [10.0, 12.0][rank],
            "resp_len_max": [100.0, 50.0][rank], "rollout_tokens": [100.0, 300.0][rank],
            "train_tokens": [10.0, 20.0][rank], "reward": [1.0, 2.0][rank], "loss": [0.5, -0.5][rank],
            "resp_len_min": [12.0, 7.0][rank], "reward_min": [-1.0, 0.5][rank],
            "pol_tokens": [10.0, 30.0][rank], "pol_clipped": [1.0, 9.0][rank]}


def test_single_process_is_identity():
    st = DistState(False, 0, 1, 0, torch.device("cpu"), False)
    m = fake_metrics(0)
    out = reduce_metrics(m, st)
    assert {k: out[k] for k in m} == m
    assert out["rollout_imbalance"] == 1.0


def _reduce_worker(rank, world_size):
    st = setup(Config())
    assert st.dist_on and st.world_size == world_size and st.device.type == "cpu"
    assert dist.get_backend() == "gloo"
    out = reduce_metrics(fake_metrics(rank), st)
    teardown(st)
    return out


def test_two_rank_rules(tmp_path):
    a, b = run_world(_reduce_worker, 2, tmp_path)
    assert a == b                                   # every rank gets the same reduced dict
    assert a["rollout_tokens"] == 400.0 and a["train_tokens"] == 30.0          # sum
    assert a["t_rollout"] == 4.0 and a["t_update"] == 3.0 and a["mem_peak"] == 12.0   # max
    assert a["resp_len_max"] == 100.0                                           # *_max -> max
    assert a["reward"] == 1.5 and a["loss"] == 0.0                              # mean
    assert a["rollout_imbalance"] == pytest.approx(4.0 / 3.0)                   # max / mean
    assert a["resp_len_min"] == 7.0 and a["reward_min"] == -1.0                 # *_min -> min
    assert a["pol_tokens"] == 40.0 and a["pol_clipped"] == 10.0                 # pol_* sums -> sum
