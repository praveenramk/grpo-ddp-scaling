"""GPU memory breakdown of one run:  python -m analysis.memory_report runs/<run>

Combines three sources (all already in the run directory):
- exact persistent state (summary.json memory_static_gb): weights, AdamW state, reference, DDP buckets;
- per phase, measured on every step (rank 0 = slowest rank for memory, max over steps):
  in use at the start of the phase, peak, and the allocator's reserved peak;
- estimates of the short-lived tensors from the model shape (profiling.memory.transient_estimates_gb):
  KV cache, one micro-batch's logits, autocast's fp16 weight copy, and (update) the exact gradient size.

Per phase:  transient = peak - in use at start;  "other" = transient - the listed estimates, i.e. mostly
saved activations for backward (update) or workspace. reserved - peak = memory the caching allocator holds
but no tensor uses (fragmentation / cache). Writes memory_report.json next to the summary.
For a visual timeline, run with profiling.level=full profiling.memory_snapshot=true and open
mem_rank0.pickle at https://pytorch.org/memory_viz.
"""
from __future__ import annotations

import argparse
import json
import os

from profiling.memory import transient_estimates_gb

PHASES = ["prep", "rollout", "old_logprobs", "ref_logprobs", "reward", "update"]


def _load(run_dir: str, name: str) -> dict:
    path = os.path.join(run_dir, name)
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


def phase_parts(phase: str, est: dict, static: dict) -> dict:
    """Which estimated tensors live (at their peak) during each phase."""
    if phase == "rollout":
        return {"autocast fp16 weights": est["autocast_weights"], "KV cache": est["kv_cache"]}
    if phase in ("old_logprobs", "ref_logprobs"):
        return {"autocast fp16 weights": est["autocast_weights"], "logits (1 micro-batch)": est["logits_nograd"]}
    if phase == "update":
        return {"gradients (exact)": static.get("grads", 0.0), "autocast fp16 weights": est["autocast_weights"],
                "logits (1 micro-batch)": est["logits_update"]}
    return {}


def build_report(summary: dict, config: dict) -> dict:
    cfg = config.get("config", {})
    static = summary.get("memory_static_gb") or {}
    arch = summary.get("model_arch") or config.get("model_arch")
    rows = cfg.get("grpo", {}).get("batch_size", 0) * cfg.get("grpo", {}).get("K", 0)
    micro = summary.get("micro_batch_seqs") or cfg.get("parallel", {}).get("micro_batch_seqs") or rows
    seq_len = summary.get("seq_len")
    fp16 = cfg.get("precision", {}).get("mode", "fp16") == "fp16"
    est = None
    if arch and seq_len and seq_len == seq_len and rows:
        est = transient_estimates_gb(arch, int(config.get("n_params", 0)), rows, int(micro), int(seq_len), fp16)
    peaks = summary.get("peak_mem_by_phase_gb") or {}
    bases = summary.get("mem_base_by_phase_gb") or {}
    res = summary.get("mem_reserved_by_phase_gb") or {}
    phases = {}
    for ph in PHASES:
        if not peaks.get(ph):
            continue
        peak, base = peaks[ph], bases.get(ph)
        entry = {"in_use_at_start": base, "peak": peak, "reserved": res.get(ph)}
        if base is not None and base > 0:
            entry["transient"] = peak - base
            if est is not None:
                parts = phase_parts(ph, est, static)
                if parts:
                    entry["parts"] = parts
                    entry["other"] = entry["transient"] - sum(parts.values())
        phases[ph] = entry
    gpu = summary.get("gpu_mem_gb") or config.get("gpu_mem_gb")
    peak_all = max(peaks.values(), default=0.0)
    res_all = max((v for v in res.values() if v), default=None)
    return {"static": static, "estimates": est, "phases": phases, "gpu_mem_gb": gpu, "peak": peak_all,
            "reserved": res_all, "rows_per_gpu": rows, "micro_batch_seqs": micro, "seq_len": seq_len}


def format_report(rep: dict) -> str:
    lines = []
    st = rep["static"]
    if st:
        lines.append("persistent state (exact, from the tensors):")
        for k, label in (("weights", "policy weights (fp32 master)"), ("optimizer", "AdamW state (exp_avg + exp_avg_sq)"),
                         ("reference", "reference model"), ("ddp_buckets", "DDP gradient buckets (estimate)")):
            if st.get(k):
                lines.append(f"  {label:38} {st[k]:6.2f} GB")
        lines.append(f"  {'total, held for the whole run':38} {st['persistent']:6.2f} GB")
        lines.append(f"  {'gradients (only during the update)':38} {st['grads']:6.2f} GB")
    else:
        lines.append("persistent state: not recorded (run predates the memory breakdown)")
    if rep["estimates"]:
        e = rep["estimates"]
        lines.append(f"\nshort-lived tensors (estimates; {rep['rows_per_gpu']} sequences per GPU, micro-batch "
                     f"{rep['micro_batch_seqs']}, ~{rep['seq_len']:.0f} positions):")
        lines.append(f"  KV cache in generate        {e['kv_cache']:6.2f} GB")
        lines.append(f"  logits, one micro-batch     {e['logits_nograd']:6.2f} GB  no-grad pass (fp16 + fp32 per 128 positions)")
        lines.append(f"  logits, one micro-batch     {e['logits_update']:6.2f} GB  update (fp16 + fp32 copy + log_softmax for backward)")
        lines.append(f"  autocast fp16 weight copy   {e['autocast_weights']:6.2f} GB")
    lines.append(f"\n{'phase':14} {'at start':>9} {'peak':>7} {'transient':>10} {'reserved':>9}   explained by")
    for ph, d in rep["phases"].items():
        fmt = lambda v: f"{v:.2f}" if isinstance(v, (int, float)) else "-"
        tr = d.get("transient")
        expl = ""
        if d.get("parts"):
            expl = " + ".join(f"{k} {v:.2f}" for k, v in d["parts"].items()) + f" + other {d['other']:.2f}"
        lines.append(f"{ph:14} {fmt(d['in_use_at_start']):>9} {fmt(d['peak']):>7} {fmt(tr):>10} "
                     f"{fmt(d.get('reserved')):>9}   {expl}")
    gpu = rep["gpu_mem_gb"]
    if gpu:
        line = f"\nGPU {gpu:.1f} GB: peak allocated {rep['peak']:.1f} GB ({100 * rep['peak'] / gpu:.0f}%)"
        if rep["reserved"]:
            line += (f", allocator reserved {rep['reserved']:.1f} GB ({100 * rep['reserved'] / gpu:.0f}%), "
                     f"cached but unused {max(rep['reserved'] - rep['peak'], 0):.1f} GB, "
                     f"never touched {max(gpu - rep['reserved'], 0):.1f} GB")
        lines.append(line)
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("run_dir")
    args = p.parse_args(argv)
    summary, config = _load(args.run_dir, "summary.json"), _load(args.run_dir, "config.json")
    if not summary:
        raise SystemExit(f"no summary.json in {args.run_dir}")
    rep = build_report(summary, config)
    print(f"{args.run_dir}: memory breakdown")
    print(format_report(rep))
    with open(os.path.join(args.run_dir, "memory_report.json"), "w") as f:
        json.dump(rep, f, indent=2)


if __name__ == "__main__":
    main()
