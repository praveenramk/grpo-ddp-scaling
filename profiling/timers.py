"""Always-on, CUDA-synchronized phase timers with per-phase peak memory.

    times, mems = {}, {}
    with PhaseTimer("rollout", times, mems, device):
        ...
times[name] accumulates seconds over repeated entries; mems[name] keeps the max GB.
On CPU, synchronization and memory stats are skipped (memory is recorded as 0).
"""
from __future__ import annotations

import time

import torch


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


class PhaseTimer:
    def __init__(self, name: str, times: dict, mems: dict, device: torch.device):
        self.name, self.times, self.mems, self.device = name, times, mems, device

    def __enter__(self):
        sync(self.device)
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        sync(self.device)
        dt = time.perf_counter() - self.t0
        self.times[self.name] = self.times.get(self.name, 0.0) + dt
        mem = torch.cuda.max_memory_allocated(self.device) / 1e9 if self.device.type == "cuda" else 0.0
        self.mems[self.name] = max(self.mems.get(self.name, 0.0), mem)
        return False


class StepTimer:
    """Synchronized wall time of a whole step: `with StepTimer(device) as t: ...; t.elapsed`."""

    def __init__(self, device: torch.device):
        self.device = device
        self.elapsed = 0.0

    def __enter__(self):
        sync(self.device)
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        sync(self.device)
        self.elapsed = time.perf_counter() - self.t0
        return False
