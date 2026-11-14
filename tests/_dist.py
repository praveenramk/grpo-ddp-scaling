"""Run a function in N CPU processes with a gloo process group (torchrun-like env vars)."""
import json
import os
import socket

import torch.multiprocessing as mp


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _entry(rank, fn, world_size, port, out_dir, args):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), RANK=str(rank),
                      LOCAL_RANK=str(rank), WORLD_SIZE=str(world_size))
    result = fn(rank, world_size, *args)
    with open(os.path.join(out_dir, f"rank{rank}.json"), "w") as f:
        json.dump(result, f)


def run_world(fn, world_size, out_dir, *args):
    """fn(rank, world_size, *args) -> JSON-able result; returns the list of results by rank."""
    mp.spawn(_entry, args=(fn, world_size, free_port(), str(out_dir), args), nprocs=world_size, join=True)
    results = []
    for r in range(world_size):
        with open(os.path.join(out_dir, f"rank{r}.json")) as f:
            results.append(json.load(f))
    return results
