"""Plots from a torch.profiler trace:  python -m analysis.profile_plots runs/<run> [--rank 0] [--out DIR]

Reads the Chrome trace once (profiling.level=full writes it to runs/<run>/profiler/rank<r>/) and writes:

1. <name>_gpu_busy_by_phase.png      per phase, per step: GPU-busy vs GPU-idle time
2. <name>_kernel_time_by_type.png    per phase, per step: GPU time split by kernel type
                                     (GEMM, attention, dtype casts, elementwise, sort/scan, NCCL, other)
3. <name>_kernel_durations.png       distribution of kernel durations, one panel per phase
4. <name>_step_timeline.png          one profiled step over time: GPU busy % (phase bands) and, when the
                                     trace has memory events (profile_memory=True), allocated vs reserved

plus profile_report_rank<r>.json (the same numbers as analysis.profile_report). <name> = run name + rank.
Caveat printed on every figure: the profiler adds CPU work per operation, so CPU-heavy phases (rollout)
look slower and idler than in a timing run; GPU kernel durations are barely affected.
Large traces take minutes to load; run on a compute node (srun -p short --mem=32G ...).
"""
from __future__ import annotations

import argparse
import bisect
import json
import os
from collections import defaultdict

from analysis.curves import GRID, SERIES, SURFACE, TEXT, TEXT_2, _style
from analysis.profile_report import GPU_CATS, find_traces, format_report, load_trace, phase_report

PHASE_ORDER = ["prep", "rollout", "old_logprobs", "ref_logprobs", "reward", "update"]
# phases are identified by labels, not hues: the categorical hues belong to the kernel types below
PHASE_BANDS = ("#efeee9", "#f7f6f2")          # alternating neutral bands in the timeline
# kernel types in fixed order; "other" is a neutral grey, not a 7th hue
KERNEL_TYPES = ["GEMM", "attention", "dtype casts / copies", "elementwise", "sort / scan (sampling)",
                "NCCL (communication)", "other"]
TYPE_COLOR = dict(zip(KERNEL_TYPES[:-1], SERIES[:6]), other="#b4b2ac")
IDLE = "#d9d7d1"
CAVEAT = "profiled run: the profiler slows the CPU side, so CPU-heavy phases look slower and idler than in timing runs"


def kernel_type(name: str) -> str:
    """Coarse kernel class from its CUDA name (order matters: fmha names also contain 'cutlass', and
    float16_copy kernels are instances of vectorized_elementwise_kernel)."""
    n = name.lower()
    if "nccl" in n:
        return "NCCL (communication)"
    if "fmha" in n or "attention" in n or "flash" in n:
        return "attention"
    if "gemm" in n or "cutlass" in n or n.startswith("volta_") or "s884" in n or "wmma" in n:
        return "GEMM"
    if "copy_kernel" in n or "_to_copy" in n:
        return "dtype casts / copies"
    if "sort" in n or "radix" in n or "scan" in n:
        return "sort / scan (sampling)"
    if "elementwise" in n:
        return "elementwise"
    return "other"


def _windows(events: list[dict], prefix: str) -> list[tuple[str, float, float]]:
    """CPU-side ranges whose name starts with prefix: (name, start, end), sorted."""
    out = [(e["name"], e["ts"], e["ts"] + e["dur"]) for e in events
           if e.get("name", "").startswith(prefix) and e.get("cat") not in GPU_CATS | {"gpu_user_annotation"}]
    return sorted(out, key=lambda w: w[1])


def collect(events: list[dict]) -> dict:
    """Per phase: kernel durations (us) and GPU time per kernel type (us), summed over profiled steps.
    A kernel belongs to the phase range it starts in (PhaseTimer syncs before a range closes)."""
    kernels = sorted((e for e in events if e.get("cat") == "kernel"), key=lambda e: e["ts"])
    starts = [k["ts"] for k in kernels]
    durations: dict[str, list[float]] = defaultdict(list)
    by_type: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for name, t0, t1 in _windows(events, "grpo/"):
        ph = name[len("grpo/"):]
        for k in kernels[bisect.bisect_left(starts, t0):bisect.bisect_left(starts, t1)]:
            durations[ph].append(k["dur"])
            by_type[ph][kernel_type(k["name"])] += k["dur"]
    return {"durations": dict(durations), "by_type": {p: dict(v) for p, v in by_type.items()}}


def timeline(events: list[dict], mem: list[dict], step_index: int = 0, bins: int = 600) -> dict | None:
    """GPU busy fraction in `bins` equal time bins over one profiled step, the phase ranges inside it,
    and the allocator's allocated/reserved GB over the same window."""
    steps = _windows(events, "ProfilerStep#")
    if not steps:
        return None
    name, t0, t1 = steps[min(step_index, len(steps) - 1)]
    width = (t1 - t0) / bins
    busy = [0.0] * bins
    # union of GPU activity first (overlapping kernels count once, as in profile_report), then bin it
    spans = sorted((max(e["ts"], t0), min(e["ts"] + e["dur"], t1)) for e in events
                   if e.get("cat") in GPU_CATS and e["ts"] < t1 and e["ts"] + e["dur"] > t0)
    merged: list[list[float]] = []
    for a, b in spans:
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    for s, f in merged:
        b0, b1 = int((s - t0) // width), min(int((f - t0) // width), bins - 1)
        for b in range(b0, b1 + 1):                       # spread the kernel over the bins it covers
            lo, hi = t0 + b * width, t0 + (b + 1) * width
            busy[b] += max(0.0, min(f, hi) - max(s, lo))
    phases = [(n[len("grpo/"):], max(a, t0), min(b, t1)) for n, a, b in _windows(events, "grpo/")
              if b > t0 and a < t1]
    m = sorted((e for e in mem if t0 <= e["ts"] <= t1), key=lambda e: e["ts"])
    return {"step": name, "t0": t0, "t1": t1,
            "busy": [min(1.0, x / width) for x in busy], "bin_s": width / 1e6,
            "phases": phases,
            "mem_t": [(e["ts"] - t0) / 1e6 for e in m],
            "allocated_gb": [e["args"]["Total Allocated"] / 1e9 for e in m],
            "reserved_gb": [e["args"].get("Total Reserved", float("nan")) / 1e9 for e in m]}


# ---------------------------------------------------------------------------------------------
def _caveat(fig):
    fig.text(0.01, 0.005, CAVEAT, fontsize=7.5, color=TEXT_2, ha="left", va="bottom")


def plot_busy(plt, rep: dict, title: str, path: str):
    n = max(len(rep["steps"]), 1)
    phs = [p for p in PHASE_ORDER if p in rep["phases"] and rep["phases"][p]["wall_us"] > 0]
    fig, ax = plt.subplots(figsize=(7.5, 0.55 * len(phs) + 1.6), facecolor=SURFACE)
    _style(ax, title, "seconds per step")
    for i, p in enumerate(reversed(phs)):
        s = rep["phases"][p]
        wall, busy = s["wall_us"] / 1e6 / n, s["busy_us"] / 1e6 / n
        ax.barh(i, busy, height=0.6, color=SERIES[0], edgecolor=SURFACE, linewidth=2,
                label="GPU busy" if i == 0 else None)
        ax.barh(i, wall - busy, left=busy, height=0.6, color=IDLE, edgecolor=SURFACE, linewidth=2,
                label="GPU idle" if i == 0 else None)
        ax.annotate(f"{wall:.2f} s, {100 * busy / wall:.0f}% busy" if wall else "", (wall, i),
                    xytext=(6, 0), textcoords="offset points", va="center", fontsize=8.5, color=TEXT)
    ax.set_yticks(range(len(phs)), list(reversed(phs)))
    ax.grid(axis="y", visible=False)
    ax.margins(x=0.25)
    ax.legend(frameon=False, fontsize=8.5, labelcolor=TEXT, loc="lower right")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    _caveat(fig)
    fig.savefig(path, dpi=160, facecolor=SURFACE)
    plt.close(fig)


def plot_types(plt, data: dict, n_steps: int, title: str, path: str, xmax: float | None = None):
    """xmax fixes the x-axis (seconds), so before/after charts of two runs share one scale."""
    n = max(n_steps, 1)
    phs = [p for p in PHASE_ORDER if p in data["by_type"]]
    fig, ax = plt.subplots(figsize=(7.5, 0.6 * len(phs) + 2.0), facecolor=SURFACE)
    _style(ax, title, "GPU kernel time per step (s)")
    for i, p in enumerate(reversed(phs)):
        left = 0.0
        tot = sum(data["by_type"][p].values()) / 1e6 / n
        for t in KERNEL_TYPES:
            v = data["by_type"][p].get(t, 0.0) / 1e6 / n
            if v <= 0:
                continue
            ax.barh(i, v, left=left, height=0.6, color=TYPE_COLOR[t], edgecolor=SURFACE, linewidth=2,
                    label=t if t not in ax.get_legend_handles_labels()[1] else None)
            left += v
        ax.annotate(f"{tot:.2f} s", (left, i), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=8.5, color=TEXT)
    ax.set_yticks(range(len(phs)), list(reversed(phs)))
    ax.grid(axis="y", visible=False)
    if xmax:
        ax.set_xlim(0, xmax)
    else:
        ax.margins(x=0.15)
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT, ncol=4, loc="upper center",
              bbox_to_anchor=(0.5, -0.22))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    _caveat(fig)
    fig.savefig(path, dpi=160, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def plot_durations(plt, data: dict, title: str, path: str):
    import math
    phs = [p for p in PHASE_ORDER if data["durations"].get(p)]
    fig, axes = plt.subplots(len(phs), 1, figsize=(7.5, 1.7 * len(phs) + 0.9), sharex=True,
                             facecolor=SURFACE, squeeze=False)
    allv = [d for p in phs for d in data["durations"][p] if d > 0]
    lo, hi = max(min(allv, default=1.0), 0.5), max(allv, default=10.0)
    edges = [10 ** (math.log10(lo) + i * (math.log10(hi) - math.log10(lo)) / 40) for i in range(41)]
    for ax, p in zip(axes[:, 0], phs):
        d = sorted(x for x in data["durations"][p] if x > 0)
        med = d[len(d) // 2] if d else float("nan")
        _style(ax, f"{p}: {len(d):,} kernels, median {med:.0f} µs", "")
        ax.hist(d, bins=edges, color=SERIES[0], edgecolor=SURFACE, linewidth=0.8)   # one series per panel
        ax.set_xscale("log")
        ax.grid(axis="x", visible=False)
    axes[-1, 0].set_xlabel("kernel duration (µs, log scale)", color=TEXT_2, fontsize=9)
    fig.suptitle(title, x=0.01, ha="left", color=TEXT, fontsize=11)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    _caveat(fig)
    fig.savefig(path, dpi=160, facecolor=SURFACE)
    plt.close(fig)


def plot_timeline(plt, tl: dict, title: str, path: str):
    has_mem = bool(tl["mem_t"])
    fig, axes = plt.subplots(2 if has_mem else 1, 1, figsize=(9, 5.2 if has_mem else 3.2), sharex=True,
                             facecolor=SURFACE, squeeze=False)
    ax = axes[0, 0]
    _style(ax, title, "" if has_mem else "seconds into the step", "GPU busy (%)")
    ax.set_title(title, loc="left", color=TEXT, fontsize=11, pad=20)     # room for the phase labels
    x = [(i + 0.5) * tl["bin_s"] for i in range(len(tl["busy"]))]
    for j, (name, a, b) in enumerate(tl["phases"]):
        a_s, b_s = (a - tl["t0"]) / 1e6, (b - tl["t0"]) / 1e6
        for row in axes[:, 0]:
            row.axvspan(a_s, b_s, color=PHASE_BANDS[j % 2], linewidth=0, zorder=0)
        if b_s - a_s > 0.04 * (tl["t1"] - tl["t0"]) / 1e6:     # label only phases wide enough to read
            ax.annotate(name, ((a_s + b_s) / 2, 103), ha="center", fontsize=8, color=TEXT,
                        annotation_clip=False)
    ax.plot(x, [100 * v for v in tl["busy"]], color=SERIES[0], linewidth=1.0)
    ax.set_ylim(0, 100)
    if has_mem:
        mx = axes[1, 0]
        _style(mx, "", "seconds into the step", "GPU memory (GB)")
        mx.step(tl["mem_t"], tl["reserved_gb"], where="post", color=SERIES[1], linewidth=2, label="reserved")
        mx.step(tl["mem_t"], tl["allocated_gb"], where="post", color=SERIES[0], linewidth=2, label="allocated")
        mx.set_ylim(0, max(tl["reserved_gb"] + tl["allocated_gb"]) * 1.15)
        mx.legend(frameon=False, fontsize=8.5, labelcolor=TEXT, loc="center left")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    _caveat(fig)
    fig.savefig(path, dpi=160, facecolor=SURFACE)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("run_dir")
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--out", default=None, help="output directory (default: <run>/profile_plots)")
    p.add_argument("--step", type=int, default=0, help="which profiled step the timeline shows (0 = first)")
    p.add_argument("--xmax", type=float, default=None,
                   help="fixed x-axis limit (s) of the kernel-type chart, to compare runs on one scale")
    args = p.parse_args(argv)
    paths = find_traces(args.run_dir, args.rank)
    if not paths:
        raise SystemExit(f"no trace under {args.run_dir}/profiler/rank{args.rank}/ (run with profiling.level=full)")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    print(f"loading {paths[-1]} ({os.path.getsize(paths[-1]) / 1e6:.0f} MB; large traces take minutes)...",
          flush=True)
    events, mem = load_trace(paths[-1])
    rep, data = phase_report(events), collect(events)
    tl = timeline(events, mem, args.step)
    out = args.out or os.path.join(args.run_dir, "profile_plots")
    os.makedirs(out, exist_ok=True)
    name = f"{os.path.basename(os.path.normpath(args.run_dir))}_rank{args.rank}"
    label = f"{os.path.basename(os.path.normpath(args.run_dir))} (rank {args.rank})"
    files = [os.path.join(out, f"{name}_{s}.png") for s in
             ("gpu_busy_by_phase", "kernel_time_by_type", "kernel_durations", "step_timeline")]
    plot_busy(plt, rep, f"GPU busy vs idle per phase: {label}", files[0])
    plot_types(plt, data, len(rep["steps"]), f"GPU time by kernel type: {label}", files[1], xmax=args.xmax)
    plot_durations(plt, data, f"Kernel durations per phase: {label}", files[2])
    if tl:
        plot_timeline(plt, tl, f"One training step on the GPU ({tl['step']}): {label}", files[3])
    with open(os.path.join(args.run_dir, f"profile_report_rank{args.rank}.json"), "w") as f:
        json.dump(rep, f, indent=2)
    print(format_report(rep))
    print("\nwrote:\n  " + "\n  ".join(f for f in files if os.path.exists(f)))


if __name__ == "__main__":
    main()
