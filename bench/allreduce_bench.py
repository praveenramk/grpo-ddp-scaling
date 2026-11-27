"""All-reduce microbenchmark (M7.1/M7.2): what pure communication costs, without any waiting.

    torchrun --standalone --nproc_per_node=2 -m bench.allreduce_bench --out runs/allreduce_2gpu.json

prof_2gpu shows ~2.7 s of rank 0's update spent inside the gradient all-reduce, but most of that is
waiting for the slower rank's rollout. This measures the transfer itself, at the sizes DDP uses:
one 25 MB bucket (bucket_cap_mb default) and all fp32 gradients of the 0.5B model (~1.98 GB),
plus a sweep from 1 MB. Ported from reference/allreduce_bench.py; NCCL on GPUs, gloo on CPU (tests).
"""
from __future__ import annotations

import argparse
import json
import os
import time

import torch
import torch.distributed as dist

QWEN_GRAD_MB_FP32 = 494_032_768 * 4 / 2**20   # Qwen2.5-0.5B parameters x fp32 = the DDP all-reduce per step
DEFAULT_SIZES_MB = [1, 4, 25, 64, 256, 1024, round(QWEN_GRAD_MB_FP32)]


def bandwidths(n_bytes: int, seconds: float, world: int) -> tuple[float, float]:
    """(algbw, busbw) in GB/s. busbw = algbw * 2(n-1)/n (NCCL's convention, comparable across
    GPU counts: the bytes each GPU actually sends and receives in a ring all-reduce)."""
    algbw = n_bytes / 1e9 / seconds
    return algbw, algbw * 2 * (world - 1) / world


def _sync(device):
    """Wait for queued GPU work before reading the clock (no-op on CPU)."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def bench(sizes_mb, dtype: torch.dtype, warmup: int, iters: int, device) -> list[dict]:
    """Mean time of `iters` back-to-back all-reduces per message size, after `warmup` untimed ones.
    A barrier lines the ranks up before the clock starts, so no rank's time includes waiting for a
    late peer (the opposite of what the training step's all-reduce measures). All ranks must call it."""
    world = dist.get_world_size()
    rows = []
    for mb in sizes_mb:
        n = int(mb * 2**20) // torch.tensor([], dtype=dtype).element_size()
        x = torch.ones(n, dtype=dtype, device=device)
        for _ in range(warmup):                  # excluded: NCCL sets up its channels on first use
            dist.all_reduce(x)
        _sync(device)
        dist.barrier()
        t0 = time.perf_counter()
        for _ in range(iters):
            dist.all_reduce(x)
        _sync(device)                            # wait for the GPU before reading the clock
        dt = (time.perf_counter() - t0) / iters
        algbw, busbw = bandwidths(x.numel() * x.element_size(), dt, world)
        rows.append({"size_mb": mb, "dtype": str(dtype).split(".")[1], "ms": dt * 1e3,
                     "algbw_gbps": algbw, "busbw_gbps": busbw})
        del x
    return rows


def main(argv=None) -> list[dict]:
    """Run the sweep on every rank; rank 0 prints the table and writes --out."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes-mb", type=float, nargs="+", default=DEFAULT_SIZES_MB)
    ap.add_argument("--dtypes", nargs="+", default=["float32", "float16"],
                    help="float32 = our gradients; float16 = what P5 compression would send")
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--out", default=None, help="JSON file (written by rank 0)")
    args = ap.parse_args(argv)

    cuda = torch.cuda.is_available()
    dist.init_process_group("nccl" if cuda else "gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    if cuda:
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    device = torch.device("cuda", torch.cuda.current_device()) if cuda else torch.device("cpu")
    rows = []
    for name in args.dtypes:
        rows += bench(args.sizes_mb, getattr(torch, name), args.warmup, args.iters, device)
    if rank == 0:
        gpu = torch.cuda.get_device_name(0) if cuda else "cpu"
        print(f"all-reduce, world size {world}, {gpu}")
        for r in rows:
            print(f"{r['dtype']:8s} {r['size_mb']:8.0f} MB  {r['ms']:9.2f} ms  "
                  f"algbw {r['algbw_gbps']:6.1f} GB/s  busbw {r['busbw_gbps']:6.1f} GB/s")
        if args.out:
            os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
            with open(args.out, "w") as f:
                json.dump({"world_size": world, "device": gpu, "backend": dist.get_backend(),
                           "iters": args.iters, "warmup": args.warmup, "rows": rows}, f, indent=2)
    dist.destroy_process_group()
    return rows


if __name__ == "__main__":
    main()
