"""Samplers: DistributedSampler wrapper and an infinite batch iterator.

Under torchrun each rank reads a disjoint shard of the shuffled problem pool, so N GPUs see N
different batches per step. On one GPU there is no sampler and the DataLoader shuffles itself.

LengthAwareSampler (stretch goal S2) is added later.
"""
from __future__ import annotations

from typing import Iterable, Iterator, Optional

from torch.utils.data import Dataset
from torch.utils.data.distributed import DistributedSampler


def make_sampler(dataset: Dataset, world_size: int, rank: int, dist_on: bool,
                 seed: int = 0) -> Optional[DistributedSampler]:
    """Shuffled DistributedSampler under torchrun; None on a plain single-GPU run.

    seed must be identical on all ranks (it is NOT seed + rank); 0 matches the reference.
    """
    if not dist_on:
        return None
    return DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True, seed=seed)


def infinite_batches(loader: Iterable, sampler: Optional[DistributedSampler] = None) -> Iterator:
    """Cycle over the loader forever, calling sampler.set_epoch(epoch) each pass, so every pass over the
    data is a new shuffle that all ranks agree on. Training is counted in steps, not epochs."""
    epoch = 0
    while True:
        if sampler is not None:
            sampler.set_epoch(epoch)
        n = 0
        for b in loader:
            n += 1
            yield b
        if n == 0:
            raise RuntimeError("data loader produced no batches (dataset smaller than one batch?)")
        epoch += 1
