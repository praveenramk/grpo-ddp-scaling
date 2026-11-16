from types import SimpleNamespace

import torch

from profiling.profiler import nccl_time
from train.config import Config
from profiling.profiler import make_profiler

CUDA, CPU = torch.autograd.DeviceType.CUDA, torch.autograd.DeviceType.CPU


def evt(key, us, device=CUDA):
    return SimpleNamespace(key=key, self_device_time_total=us, device_type=device)


def test_nccl_time_counts_only_nccl_kernels():
    events = [evt("ncclDevKernel_AllReduce_Sum_f32_RING_LL", 3000.0),
              evt("ncclKernel_AllReduce_RING_LL_Sum_half", 1000.0),
              evt("nccl:all_reduce", 4000.0, device=CPU),       # CPU-side op: not double counted
              evt("ampere_sgemm_128x64", 9000.0)]
    out = nccl_time(events, active_steps=2)
    assert out["nccl_time_ms_total"] == 4.0
    assert out["nccl_time_ms_per_step"] == 2.0 and out["profiled_steps"] == 2


def test_older_attribute_name_is_supported():
    old = SimpleNamespace(key="ncclKernel_x", self_cuda_time_total=500.0, device_type=CUDA)
    assert nccl_time([old], 1)["nccl_time_ms_total"] == 0.5


def test_profiler_only_at_level_full(tmp_path):
    cfg = Config()
    assert make_profiler(cfg, str(tmp_path), 0, torch.device("cpu")) is None
    cfg.profiling.level = "full"
    assert make_profiler(cfg, str(tmp_path), 0, torch.device("cpu")) is not None
