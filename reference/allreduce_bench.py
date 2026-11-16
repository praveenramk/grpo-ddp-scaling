"""Check 3b: once you have a multi-GPU allocation, measure what communication costs.

Run inside a job with 2 or 4 GPUs:
  torchrun --standalone --nproc_per_node=2 allreduce_bench.py

Run it on an SXM2 node and a PCIe node: the gap is your NVLink-vs-PCIe result.
1 GB is roughly the fp16 gradients of a 0.5B model, i.e. one DDP sync per optimizer step.
"""
import os
import time
import torch
import torch.distributed as dist

dist.init_process_group("nccl")
rank, world = dist.get_rank(), dist.get_world_size()
torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
if rank == 0:
    print(f"world size {world} on {torch.cuda.get_device_name(0)}")

for mb in [1, 16, 128, 512, 1024]:
    x = torch.ones(mb * 2**20 // 2, dtype=torch.float16, device="cuda")
    for _ in range(5):                       # warmup
        dist.all_reduce(x)
    iters = 20
    torch.cuda.synchronize(); t0 = time.perf_counter()
    for _ in range(iters):
        dist.all_reduce(x)
    torch.cuda.synchronize(); dt = (time.perf_counter() - t0) / iters
    algbw = (mb / 1024) / dt                 # GB/s
    busbw = algbw * 2 * (world - 1) / world  # comparable across GPU counts (NCCL convention)
    if rank == 0:
        print(f"{mb:5d} MB  {dt * 1e3:8.2f} ms  algbw {algbw:6.1f} GB/s  busbw {busbw:6.1f} GB/s")

dist.destroy_process_group()
