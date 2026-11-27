"""CUDA-synchronized phase timers with per-phase peak memory.

    times, mems = {}, {}
    with PhaseTimer("rollout", times, mems, device):
        ...
times[name] accumulates seconds over repeated entries; mems[name] keeps the max GB.

- bases / reserved (optional dicts): memory already allocated when the phase starts (persistent state
  plus tensors carried over from earlier phases) and the allocator's peak *reserved* memory during the
  phase. peak - base = the phase's own transient memory; reserved - peak = cached but unused (fragmentation).
  Both are host-side allocator counters: no extra GPU synchronization.
- mems=None makes a sub-timer: it times a part of an enclosing phase and does NOT reset the
  peak-memory counter (that would corrupt the enclosing phase's peak).
- enabled=False (profiling.level=minimal) records nothing and adds no synchronization.
- On CPU, synchronization and memory stats are skipped (memory is recorded as 0).

Why synchronize: CUDA kernels run asynchronously, so a host clock alone measures how long the CPU
took to queue work. The entry sync makes sure earlier phases' kernels are not billed to this phase;
the exit sync makes sure this phase's kernels are. The cost is that the CPU cannot run ahead into
the next phase; analysis/overhead.py measures it (level minimal vs standard).
"""
from __future__ import annotations

import time

import torch


def sync(device: torch.device) -> None:
    """Wait for all queued work on `device` (no-op on CPU)."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


class PhaseTimer:
    """Synchronized timer (+ peak memory) for one named phase; see the module docstring."""

    def __init__(self, name: str, times: dict, mems: dict | None, device: torch.device, enabled: bool = True,
                 bases: dict | None = None, reserved: dict | None = None):
        self.name, self.times, self.mems, self.device, self.enabled = name, times, mems, device, enabled
        self.bases, self.reserved = bases, reserved

    def __enter__(self):
        if not self.enabled:
            return self
        sync(self.device)
        if self.mems is not None and self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        if self.bases is not None:
            base = torch.cuda.memory_allocated(self.device) / 1e9 if self.device.type == "cuda" else 0.0
            self.bases[self.name] = max(self.bases.get(self.name, 0.0), base)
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
        if self.reserved is not None:
            res = torch.cuda.max_memory_reserved(self.device) / 1e9 if self.device.type == "cuda" else 0.0
            self.reserved[self.name] = max(self.reserved.get(self.name, 0.0), res)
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
