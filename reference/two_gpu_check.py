"""Run with: torchrun --standalone --nproc_per_node=2 two_gpu_check.py
Proves that two GPUs are allocated, usable, and can talk to each other over NCCL."""
import os
import time
import torch
import torch.distributed as dist

dist.init_process_group("nccl")
rank, world = dist.get_rank(), dist.get_world_size()
local = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(local)

# 1) each process uses a different physical GPU
name = torch.cuda.get_device_name(local)
uuid = str(torch.cuda.get_device_properties(local).uuid) if hasattr(torch.cuda.get_device_properties(local), "uuid") else "n/a"
print(f"rank {rank}/{world}: cuda:{local} = {name} | uuid {uuid} | visible devices: {torch.cuda.device_count()}", flush=True)

# 2) both GPUs do real work at the same time
x = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
torch.cuda.synchronize(); t0 = time.perf_counter()
for _ in range(50):
    y = x @ x
torch.cuda.synchronize()
print(f"rank {rank}: 50 fp16 matmuls in {time.perf_counter() - t0:.2f}s", flush=True)

# 3) the two GPUs communicate: all-reduce of (rank + 1) must equal 1 + 2 = 3
t = torch.tensor([float(rank + 1)], device="cuda")
dist.all_reduce(t)
expected = world * (world + 1) / 2
ok = world == 2 and abs(t.item() - expected) < 1e-6
if rank == 0:
    print(f"all-reduce result {t.item():.0f} (expected {expected:.0f})", flush=True)
    print("PASS: 2 GPUs allocated, both computing, NCCL communication works" if ok
          else f"FAIL: world size {world}, all-reduce {t.item()}", flush=True)
dist.destroy_process_group()
