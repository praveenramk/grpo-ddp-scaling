"""CUDA memory snapshot (profiling.level=full and profiling.memory_snapshot=true).

Records allocator history for the first `steps` steps, then dumps mem_rank{r}.pickle
(open it at https://pytorch.org/memory_viz). No-op on CPU or when not enabled.
"""
from __future__ import annotations

import os

import torch


class MemorySnapshot:
    def __init__(self, cfg, run_dir: str, rank: int, device: torch.device, steps: int = 3):
        self.enabled = (cfg.profiling.level == "full" and cfg.profiling.memory_snapshot
                        and device.type == "cuda")
        self.path = os.path.join(run_dir, f"mem_rank{rank}.pickle")
        self.steps, self.done = steps, False

    def start(self) -> None:
        if self.enabled:
            torch.cuda.memory._record_memory_history(max_entries=100000)

    def after_step(self, step: int) -> None:
        if self.enabled and not self.done and step + 1 >= self.steps:
            self.stop()

    def stop(self) -> None:
        if self.enabled and not self.done:
            torch.cuda.memory._dump_snapshot(self.path)
            torch.cuda.memory._record_memory_history(enabled=None)
            self.done = True
