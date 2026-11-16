#!/bin/bash
# Check 2: what hardware did you get?
# Run inside a GPU job, e.g.:
#   srun -p gpu-short --gres=gpu:v100-sxm2:1 --time=00:15:00 --mem=8G --pty bash check_gpu.sh
# NOTE: Slurm usually hides GPUs you didn't allocate, so `topo -m` is only
# meaningful in a job with 2+ GPUs. Re-run this in your first multi-GPU job.

echo "=== GPU model and memory (16 GB or 32 GB?) ==="
nvidia-smi --query-gpu=index,name,memory.total,power.limit --format=csv

echo; echo "=== Interconnect (NV# = NVLink; PIX/PXB/PHB/NODE/SYS = PCIe paths) ==="
nvidia-smi topo -m

echo; echo "=== NVLink status (empty on PCIe cards) ==="
nvidia-smi nvlink --status 2>/dev/null | head -20

echo; echo "=== PyTorch view ==="
python - << 'PY'
import torch
cap = torch.cuda.get_device_capability(0)
print("torch", torch.__version__, "| CUDA", torch.version.cuda, "| NCCL", torch.cuda.nccl.version())
print("device:", torch.cuda.get_device_name(0), "| compute capability:", cap)
print("native bf16 tensor cores:", cap >= (8, 0), "(V100 = (7, 0) -> use fp16)")
PY
