"""Per-phase GPU busy time from a torch.profiler trace:  python -m analysis.profile_report runs/<run> [--rank 0]

Reads the Chrome trace(s) that profiling.level=full writes to runs/<run>/profiler/rank<r>/ and reports, for
every `grpo/<phase>` range (the record_function labels in train/step.py) and for each profiled step:

- wall:     CPU-side duration of the range
- busy:     time at least one GPU kernel / memcpy / memset was running inside the range (interval union)
- busy %:   busy / wall. Low = the GPU waits on the CPU (Python + kernel launches), i.e. launch bound.
- kernels:  number of GPU kernels and their mean duration (tiny kernels = overhead bound)
- launches: cudaLaunchKernel calls on the CPU; syncs: CPU-side synchronize calls (e.g. the per-token
            "all sequences finished?" check in transformers' generate)
- nccl:     GPU time in NCCL kernels (communication)

Each range opens right after PhaseTimer's entry synchronize, so no earlier phase's kernels run inside it.
It closes just before the exit synchronize (train/step.py::_Phase): kernels still queued at that moment
(at most a short tail, bounded by the CUDA launch queue) finish just outside the range and are not
counted for the phase. The update ends with host syncs of its own (.item() after the last epoch), so it
has no such tail.
Writes profile_report_rank<r>.json next to the trace.
"""
from __future__ import annotations

import argparse
import bisect
import glob
import gzip
import json
import os
from collections import defaultdict

GPU_CATS = {"kernel", "gpu_memcpy", "gpu_memset"}
RUNTIME_CATS = {"cuda_runtime", "cuda_driver"}
SYNC_NAMES = {"cudaStreamSynchronize", "cudaDeviceSynchronize", "cudaEventSynchronize", "cudaMemcpy"}


def find_traces(run_dir: str, rank: int = 0) -> list[str]:
    """Chrome trace files (.json or .json.gz) written for one rank, sorted by name."""
    d = os.path.join(run_dir, "profiler", f"rank{rank}")
    return sorted(glob.glob(os.path.join(d, "*.json")) + glob.glob(os.path.join(d, "*.json.gz")))


def load_trace(path: str) -> tuple[list[dict], list[dict]]:
    """(complete "X" events, GPU "[memory]" events) of one Chrome trace, read once.
    Memory events exist when the profiler ran with profile_memory=True; their args carry the allocator's
    "Total Allocated" / "Total Reserved" bytes after each allocation or free."""
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as f:
        data = json.load(f)
    events = data["traceEvents"] if isinstance(data, dict) else data
    xs = [e for e in events if e.get("ph") == "X" and "ts" in e and "dur" in e]
    mem = [e for e in events if e.get("name") == "[memory]" and "ts" in e and "Total Allocated" in e.get("args", {})
           and e["args"].get("Device Type", 1) == 1]          # 1 = CUDA (0 = CPU)
    return xs, mem


def load_events(path: str) -> list[dict]:
    """Complete ("X") events of one Chrome trace."""
    return load_trace(path)[0]


def union_length(intervals: list[tuple[float, float]]) -> float:
    """Total length covered by possibly overlapping [start, end) intervals."""
    total, cur_s, cur_e = 0.0, None, None
    for s, e in sorted(intervals):
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                total += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        total += cur_e - cur_s
    return total


class _Index:
    """Events sorted by start time, with fast lookup of those overlapping a window."""

    def __init__(self, events: list[dict]):
        self.ev = sorted(events, key=lambda e: e["ts"])
        self.starts = [e["ts"] for e in self.ev]
        self.max_dur = max((e["dur"] for e in self.ev), default=0.0)

    def overlapping(self, t0: float, t1: float) -> list[dict]:
        i = bisect.bisect_left(self.starts, t0 - self.max_dur)
        j = bisect.bisect_left(self.starts, t1)
        return [e for e in self.ev[i:j] if e["ts"] + e["dur"] > t0]


def _window_stats(t0: float, t1: float, gpu: _Index, rt: _Index) -> dict:
    """Wall, GPU-busy (interval union), kernel and NCCL time (us), launches and syncs in [t0, t1).
    GPU events that straddle the window are clipped to it."""
    ks = gpu.overlapping(t0, t1)
    clipped = [(max(e["ts"], t0), min(e["ts"] + e["dur"], t1)) for e in ks]
    kernels = [e for e in ks if e.get("cat") == "kernel"]
    runtime = rt.overlapping(t0, t1)
    return {
        "wall_us": t1 - t0,
        "busy_us": union_length(clipped),
        "kernels": len(kernels),
        "kernel_us": sum(min(e["ts"] + e["dur"], t1) - max(e["ts"], t0) for e in kernels),
        "nccl_us": sum(min(e["ts"] + e["dur"], t1) - max(e["ts"], t0) for e in kernels
                       if "nccl" in e["name"].lower()),
        "launches": sum(1 for e in runtime if "LaunchKernel" in e["name"]),
        "syncs": sum(1 for e in runtime if e["name"] in SYNC_NAMES),
    }


def _add(total: dict, part: dict) -> dict:
    return {k: total.get(k, 0) + v for k, v in part.items()}


def phase_report(events: list[dict], top: int = 15) -> dict:
    """{"phases": {name: stats}, "steps": [stats], "top_kernels": [...]} for one trace."""
    gpu = _Index([e for e in events if e.get("cat") in GPU_CATS])
    rt = _Index([e for e in events if e.get("cat") in RUNTIME_CATS])
    phases: dict[str, dict] = {}
    counts: dict[str, int] = defaultdict(int)
    for e in events:
        name = e.get("name", "")
        if name.startswith("grpo/") and e.get("cat") not in GPU_CATS | {"gpu_user_annotation"}:
            ph = name[len("grpo/"):]
            phases[ph] = _add(phases.get(ph, {}), _window_stats(e["ts"], e["ts"] + e["dur"], gpu, rt))
            counts[ph] += 1
    for ph, n in counts.items():
        phases[ph]["ranges"] = n
    # CPU-side step labels only: each ProfilerStep#N also appears once more as a gpu_user_annotation
    # (its GPU-side span), which would count every profiled step twice and halve all per-step values
    steps = [dict(_window_stats(e["ts"], e["ts"] + e["dur"], gpu, rt), name=e["name"])
             for e in sorted(events, key=lambda e: e["ts"])
             if e.get("name", "").startswith("ProfilerStep#")
             and e.get("cat") not in GPU_CATS | {"gpu_user_annotation"}]
    by_kernel: dict[str, list[float]] = defaultdict(lambda: [0, 0.0])
    for e in gpu.ev:
        if e.get("cat") == "kernel":
            by_kernel[e["name"]][0] += 1
            by_kernel[e["name"]][1] += e["dur"]
    all_kernel_us = sum(v[1] for v in by_kernel.values()) or 1.0
    top_k = sorted(by_kernel.items(), key=lambda kv: -kv[1][1])[:top]
    return {
        "phases": phases,
        "steps": steps,
        "top_kernels": [{"name": n, "count": c, "total_ms": t / 1e3, "share": t / all_kernel_us}
                        for n, (c, t) in top_k],
    }


def merge_reports(reports: list[dict]) -> dict:
    """Several trace files of one rank (one per profiled cycle) -> one report."""
    if len(reports) == 1:
        return reports[0]
    phases: dict[str, dict] = {}
    for r in reports:
        for ph, s in r["phases"].items():
            phases[ph] = _add(phases.get(ph, {}), s)
    return {"phases": phases, "steps": [s for r in reports for s in r["steps"]],
            "top_kernels": reports[0]["top_kernels"]}


def _row(label: str, s: dict, n_steps: int) -> str:
    per = max(n_steps, 1)
    wall, busy = s["wall_us"] / 1e3 / per, s["busy_us"] / 1e3 / per
    mean_k = s["kernel_us"] / s["kernels"] if s["kernels"] else float("nan")
    return (f"{label:14} {wall:10.1f} {busy:10.1f} {100 * busy / wall if wall else float('nan'):7.0f}% "
            f"{s['kernels'] / per:9.0f} {mean_k:9.1f} {s['launches'] / per:9.0f} {s['syncs'] / per:7.0f} "
            f"{s['nccl_us'] / 1e3 / per:8.1f}")


def format_report(rep: dict) -> str:
    n = len(rep["steps"]) or 1
    head = (f"{'per step':14} {'wall ms':>10} {'busy ms':>10} {'busy':>8} {'kernels':>9} {'us/kern':>9} "
            f"{'launches':>9} {'syncs':>7} {'nccl ms':>8}")
    lines = [f"profiled steps: {len(rep['steps'])} (values are per step)", head, "-" * len(head)]
    order = ["prep", "rollout", "old_logprobs", "ref_logprobs", "reward", "update"]
    for ph in order + sorted(set(rep["phases"]) - set(order)):
        if ph in rep["phases"]:
            lines.append(_row(ph, rep["phases"][ph], n))
    if rep["steps"]:
        total = {}
        for s in rep["steps"]:
            total = _add(total, {k: v for k, v in s.items() if k != "name"})
        lines.append("-" * len(head))
        lines.append(_row("whole step", total, n))
    lines.append("\ntop GPU kernels (all profiled steps):")
    for k in rep["top_kernels"]:
        lines.append(f"  {100 * k['share']:5.1f}%  {k['total_ms']:9.1f} ms  {k['count']:7d}x  {k['name'][:90]}")
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("run_dir")
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--top", type=int, default=15)
    args = p.parse_args(argv)
    paths = find_traces(args.run_dir, args.rank)
    if not paths:
        raise SystemExit(f"no trace under {args.run_dir}/profiler/rank{args.rank}/ (run with profiling.level=full)")
    rep = merge_reports([phase_report(load_events(pth), args.top) for pth in paths])
    print(f"{args.run_dir} rank {args.rank}: {len(paths)} trace file(s)")
    print(format_report(rep))
    out = os.path.join(args.run_dir, f"profile_report_rank{args.rank}.json")
    with open(out, "w") as f:
        json.dump(rep, f, indent=2)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
