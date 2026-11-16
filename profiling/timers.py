"""CUDA-synchronized phase timers with per-phase peak memory.

    times, mems = {}, {}
    with PhaseTimer("rollout", times, mems, device):
        ...
times[name] accumulates seconds over repeated entries; mems[name] keeps the max GB.

- mems=None makes a sub-timer: it times a part of an enclosing phase and does NOT reset the
  peak-memory counter (that would corrupt the enclosing phase's peak).
- enabled=False (profiling.level=minimal) records nothing and adds no synchronization.
- On CPU, synchronization and memory stats are skipped (memory is recorded as 0).
"""
from __future__ import annotations

import time

import torch


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


class PhaseTimer:
    def __init__(self, name: str, times: dict, mems: dict | None, device: torch.device, enabled: bool = True):
        self.name, self.times, self.mems, self.device, self.enabled = name, times, mems, device, enabled

    def __enter__(self):
        if not self.enabled:
            return self
        sync(self.device)
        if self.mems is not None and self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        if not self.enabled:
            return False
        sync(self.device)
        self.times[self.name] = self.times.get(self.name, 0.0) + time.perf_counter() - self.t0
        if self.mems is not None:
            mem = torch.cuda.max_memory_allocated(self.device) / 1e9 if self.device.type == "cuda" else 0.0
            self.mems[self.name] = max(self.mems.get(self.name, 0.0), mem)
        return False


class StepTimer:
    """Synchronized wall time of a whole step: `with StepTimer(device) as t: ...; t.elapsed`.
    Always on (also at level minimal): t_step is the headline number."""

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
