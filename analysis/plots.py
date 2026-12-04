"""Report figures and the summary table, generated from run directories (plan §7, tracker M11.1).

    python -m analysis.plots \
        --unopt runs/fmt0.25_ep1 runs/base_2gpu      --unopt-weak runs/weak_2gpu \
        --opt   runs/opt_1gpu    runs/opt_2gpu       --opt-weak   runs/opt_weak_2gpu \
        --allreduce runs/allreduce_2gpu_<job>.json   --cpu-sweep  runs/cpu_sweep_<job> \
        --out docs/figures/report

Every input is optional; a figure is written when its inputs are there.
  --unopt / --opt          strong-scaling runs of one pipeline (same global batch). The run with the
                           fewest GPUs is that pipeline's reference.
  --unopt-weak / --opt-weak  weak-scaling runs (per-GPU batch of the 1-GPU reference, N times the global batch)

Outputs (light theme, the palette and axis style of analysis/curves.py):
  fig1_scaling.png          strong-scaling speedup, and strong + weak parallel efficiency, vs GPUs
  fig2_phase_breakdown.png  mean seconds per step by phase, one bar per configuration
  fig4_allreduce.png        all-reduce bus bandwidth vs message size (bench/allreduce_bench.py)
  fig5_imbalance.png        rollout imbalance (slowest / mean rank) and idle seconds per GPU per step
  accuracy_vs_step.png, accuracy_vs_time.png, training_curves.png   (analysis/curves.py, all strong runs)
  fig_cpu_scaling.png       data.prepare: speedup and efficiency vs CPU workers (verify stage, whole job)
  summary_table.csv / summary_table.md   one row per configuration
Figures 3 (chunked log-probs) and 6 (batch sweep) of the original plan were dropped with M5/M6.

Definitions (step times exclude warm-up steps, run.summary_skip):
  strong speedup  S(N) = T_step(reference) / T_step(N);   efficiency = S(N) / N
  weak efficiency E(N) = T_step(1 GPU) / T_step(N)  (N times the work in the same time = 100%).
                  T_step(1 GPU) is taken over the weak run's own steps (e.g. 3-50 of a 50-step weak run),
                  from the reference's metrics.jsonl, so both sides cover the same training phase (step
                  time follows answer length, which changes during training). Falls back to the
                  reference's whole-run mean when its metrics lack t_step or don't cover that window.
  idle per GPU    = t_rollout(slowest rank) * (1 - 1 / imbalance): mean wait of a rank for the slowest
  all-reduce share = benchmark time of one all-reduce of all fp32 gradients / step time: an upper
                     bound on communication per step if none of it overlapped with the backward pass
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os

from analysis.curves import (SERIES, SURFACE, TEXT, TEXT_2, _accuracy_plot, _phase_breakdown, _style,
                             _training_curves, final_eval, load_run, parity_check)

PIPELINES = (("unopt", "unoptimized"), ("opt", "optimized"))
COLORS = {"unopt": SERIES[0], "opt": SERIES[1]}


# ---------------------------------------------------------------------------------------------
# Pure helpers (CPU-testable)
# ---------------------------------------------------------------------------------------------
def step_time(run: dict) -> float:
    return float(run["summary"].get("step_time_s", float("nan")))


def reference(runs: list[dict]) -> dict | None:
    """The run with the fewest GPUs (first on ties)."""
    return min(runs, key=lambda r: r["world_size"]) if runs else None


def strong_points(runs: list[dict]) -> list[tuple[int, float, float]]:
    """(GPUs, speedup, efficiency) per strong-scaling run, against the fewest-GPU run."""
    ref = reference(runs)
    if ref is None:
        return []
    t1, n1 = step_time(ref), ref["world_size"]
    pts = [(r["world_size"], t1 / step_time(r), (t1 / step_time(r)) / (r["world_size"] / n1)) for r in runs]
    return sorted(pts)


def _warmup(run: dict) -> int:
    """Warm-up steps the run's summary excluded (run.summary_skip, default 2)."""
    return int(run["summary"].get("summary_excludes_first_steps", 2))


def _n_steps(run: dict) -> int:
    return int(run["summary"].get("steps", len(run["metrics"])))


def window_step_time(run: dict, first: int, end: int) -> float:
    """Mean per-step t_step over 0-based steps first <= step < end, from metrics.jsonl.
    NaN unless every step in the window is logged with t_step."""
    ts = [m["t_step"] for m in run.get("metrics", []) if "t_step" in m and first <= m["step"] < end]
    return sum(ts) / len(ts) if ts and len(ts) == end - first else float("nan")


def weak_reference_time(ref: dict, weak: dict) -> tuple[float, str]:
    """(1-GPU step time over the weak run's window, window label). The window is the weak run's
    averaged steps (after its warm-up); falls back to the reference's whole-run step time."""
    first, end = _warmup(weak), _n_steps(weak)
    t = window_step_time(ref, first, end)
    if t == t:
        return t, f"steps {first + 1}-{end}"
    return step_time(ref), "whole reference run"


def weak_points(ref: dict | None, runs: list[dict]) -> list[tuple[int, float]]:
    """(GPUs, weak efficiency) with the 1-GPU reference as the point (1, 1.0); each weak run is
    compared with the reference over the same steps (weak_reference_time)."""
    if ref is None or not runs:
        return []
    return sorted([(ref["world_size"], 1.0)] +
                  [(r["world_size"], weak_reference_time(ref, r)[0] / step_time(r)) for r in runs])


def idle_per_gpu(summary: dict) -> float:
    """Mean seconds per step a rank waits for the slowest rank's rollout."""
    imb = summary.get("rollout_imbalance")
    t_roll = summary.get("phase_time_s", {}).get("rollout")
    if not imb or not t_roll or imb != imb or t_roll != t_roll:
        return float("nan")
    return t_roll * (1.0 - 1.0 / imb)


def load_allreduce(path: str | None) -> dict | None:
    if not path:
        return None
    with open(path) as f:
        return json.load(f)


def full_gradient_ms(bench: dict | None, dtype: str = "float32") -> float:
    """Benchmark time of the largest message of `dtype` (= all fp32 gradients of the model)."""
    if not bench:
        return float("nan")
    rows = [r for r in bench["rows"] if r["dtype"] == dtype]
    return max(rows, key=lambda r: r["size_mb"])["ms"] if rows else float("nan")


def load_cpu_sweep(folder: str | None) -> list[dict]:
    """w<N>_stats.json files of scripts/slurm/cpu_sweep.sbatch, sorted by workers."""
    if not folder:
        return []
    out = []
    for p in glob.glob(os.path.join(folder, "w*_stats.json")):
        with open(p) as f:
            s = json.load(f)
        st = s["stage_time_s"]
        out.append({"workers": s["workers"], "verify_s": st["verify"], "wall_s": s["wall_time_s"],
                    "serial_s": s["wall_time_s"] - st["verify"], "rows": s["rows_after_filters"],
                    "verify_rows_per_s": s.get("verify_rows_per_s")})
    return sorted(out, key=lambda r: r["workers"])


def cpu_scaling(sweep: list[dict]) -> list[dict]:
    """Speedup and efficiency of the verify stage and of the whole job vs the fewest-worker run."""
    if not sweep:
        return []
    b = sweep[0]
    return [{**r, "verify_speedup": b["verify_s"] / r["verify_s"],
             "verify_eff": b["verify_s"] / r["verify_s"] / (r["workers"] / b["workers"]),
             "wall_speedup": b["wall_s"] / r["wall_s"]} for r in sweep]


def _pct(x: float, digits: int = 0) -> str:
    return "" if x != x else f"{100 * x:.{digits}f}"


def summary_rows(groups: dict[str, dict[str, list[dict]]], bench: dict | None) -> list[dict]:
    """One row per configuration. groups = {"unopt": {"strong": [...], "weak": [...]}, "opt": {...}}."""
    base1 = reference(groups.get("unopt", {}).get("strong", []))
    ar_ms = full_gradient_ms(bench)
    rows = []
    for key, label in PIPELINES:
        g = groups.get(key, {})
        ref = reference(g.get("strong", []))
        for kind in ("strong", "weak"):
            for r in sorted(g.get(kind, []), key=lambda r: r["world_size"]):
                s, n, t = r["summary"], r["world_size"], step_time(r)
                window = ""
                if ref is None:
                    sp = eff = float("nan")
                elif kind == "strong":
                    sp = step_time(ref) / t
                    eff = sp / (n / ref["world_size"])
                else:
                    t1, window = weak_reference_time(ref, r)
                    eff = t1 / t
                    sp = eff * n            # throughput speedup (scaled speedup)
                e = final_eval(r)
                rows.append({
                    "run": r["name"], "pipeline": label,
                    "scaling": "reference" if r is ref else kind, "gpus": n,
                    "global_batch": r["global_batch"],
                    "step_time_s": round(t, 2),
                    "rollout_tok_per_s": round(s.get("rollout_tok_per_s", float("nan")), 0),
                    "speedup": round(sp, 2), "efficiency_pct": _pct(eff),
                    "vs_unopt_1gpu": round(step_time(base1) / t, 2) if base1 and kind == "strong" else "",
                    "allreduce_share_pct": _pct(ar_ms / 1e3 / t, 1) if n == (bench or {}).get("world_size") else "",
                    "rollout_imbalance": round(s.get("rollout_imbalance", float("nan")), 2),
                    "peak_mem_gb": round(s.get("peak_mem_gb", float("nan")), 1),
                    "async_ceiling": round(s.get("async_ceiling", float("nan")), 2),
                    "accuracy_pct": f"{100 * e['accuracy']:.1f}" if e else "",
                    "accuracy_ci95": "-".join(f"{100 * x:.1f}" for x in e["accuracy_ci95"]) if e else "",
                    "weak_reference_window": window,
                })
    return rows


def markdown_table(rows: list[dict]) -> str:
    cols = [("run", "Run"), ("pipeline", "Pipeline"), ("scaling", "Scaling"), ("gpus", "GPUs"),
            ("step_time_s", "Step (s)"), ("speedup", "Speedup"), ("efficiency_pct", "Eff. (%)"),
            ("vs_unopt_1gpu", "vs unopt 1 GPU"), ("rollout_tok_per_s", "Rollout tok/s"),
            ("allreduce_share_pct", "All-reduce (% step)"), ("rollout_imbalance", "Imbalance"),
            ("peak_mem_gb", "Peak mem (GB)"), ("async_ceiling", "Async ceiling"),
            ("accuracy_pct", "GSM8K (%)"), ("accuracy_ci95", "95% CI")]
    lines = ["| " + " | ".join(h for _, h in cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(r[k]) for k, _ in cols) + " |" for r in rows]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------------------------
def _save(plt, fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def _gpu_ticks(ax, ns):
    ax.set_xticks(sorted(set(ns)))
    ax.margins(x=0.12)


def plot_scaling(plt, groups, path) -> bool:
    series = {k: (strong_points(groups.get(k, {}).get("strong", [])),
                  weak_points(reference(groups.get(k, {}).get("strong", [])), groups.get(k, {}).get("weak", [])))
              for k, _ in PIPELINES}
    if not any(len(s) > 1 or len(w) > 1 for s, w in series.values()):
        return False
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4), facecolor=SURFACE)
    _style(a1, "Strong scaling: speedup per step", "GPUs", "speedup (x)")
    _style(a2, "Parallel efficiency", "GPUs", "efficiency (%)")
    ns = [n for s, w in series.values() for n, *_ in s + w]
    top = max(ns) if ns else 1
    a1.plot([1, top], [1, top], color=TEXT_2, linewidth=1, linestyle=":", label="ideal")
    a2.axhline(100, color=TEXT_2, linewidth=1, linestyle=":")
    for key, label in PIPELINES:
        strong, weak = series[key]
        c = COLORS[key]
        if len(strong) > 1:
            x = [p[0] for p in strong]
            a1.plot(x, [p[1] for p in strong], "-o", color=c, linewidth=1.8, markersize=6,
                    markeredgecolor=SURFACE, markeredgewidth=1.5, label=label)
            for n, sp, _ in strong[1:]:
                a1.annotate(f"{sp:.2f}x", (n, sp), xytext=(6, -2), textcoords="offset points", fontsize=8.5, color=TEXT)
            a2.plot(x, [100 * p[2] for p in strong], "-o", color=c, linewidth=1.8, markersize=6,
                    markeredgecolor=SURFACE, markeredgewidth=1.5, label=f"{label}, strong")
        if len(weak) > 1:
            a2.plot([p[0] for p in weak], [100 * p[1] for p in weak], "--s", color=c, linewidth=1.6,
                    markersize=5.5, markeredgecolor=SURFACE, markeredgewidth=1.2, label=f"{label}, weak")
    for ax in (a1, a2):
        _gpu_ticks(ax, ns)
        ax.legend(frameon=False, fontsize=8.5, labelcolor=TEXT)
    a2.set_ylim(0, 110)
    _save(plt, fig, path)
    return True


def plot_allreduce(plt, bench, path) -> bool:
    if not bench:
        return False
    fig, ax = plt.subplots(figsize=(7.5, 4.2), facecolor=SURFACE)
    _style(ax, f"All-reduce bus bandwidth, {bench['world_size']} GPUs ({bench['device']})",
           "message size (MB, log scale)", "bus bandwidth (GB/s)")
    for i, dt in enumerate(sorted({r["dtype"] for r in bench["rows"]}, reverse=True)):
        rows = sorted((r for r in bench["rows"] if r["dtype"] == dt), key=lambda r: r["size_mb"])
        c = SERIES[2 + i]
        ax.plot([r["size_mb"] for r in rows], [r["busbw_gbps"] for r in rows], "-o", color=c, linewidth=1.8,
                markersize=5.5, markeredgecolor=SURFACE, markeredgewidth=1.2, label=dt)
        if dt == "float32":
            for r in rows:
                if r["size_mb"] == 25 or r is rows[-1]:
                    what = "DDP bucket" if r["size_mb"] == 25 else "all fp32 gradients"
                    ax.annotate(f"{what}: {r['ms']:.1f} ms", (r["size_mb"], r["busbw_gbps"]), xytext=(-10, 10),
                                textcoords="offset points", fontsize=8.5, color=TEXT, ha="right")
    ax.set_xscale("log")
    sizes = sorted({r["size_mb"] for r in bench["rows"]})
    ax.set_xticks(sizes, [f"{x:g}" for x in sizes])
    ax.minorticks_off()
    ax.legend(frameon=False, fontsize=8.5, labelcolor=TEXT, loc="lower right")
    _save(plt, fig, path)
    return True


def plot_imbalance(plt, groups, path) -> bool:
    rows = [(f"{label}, {kind}, {r['world_size']} GPUs", r["summary"], COLORS[key])
            for key, label in PIPELINES for kind in ("strong", "weak")
            for r in sorted(groups.get(key, {}).get(kind, []), key=lambda r: r["world_size"]) if r["world_size"] > 1]
    if not rows:
        return False
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 0.9 + 0.5 * len(rows)), facecolor=SURFACE)
    _style(a1, "Rollout imbalance (slowest / mean rank)", "ratio")
    _style(a2, "Idle per GPU waiting for the slowest rank", "seconds per step")
    for yi, (lbl, s, c) in enumerate(rows):
        imb, idle = s.get("rollout_imbalance", float("nan")), idle_per_gpu(s)
        a1.barh(yi, imb - 1.0, left=1.0, height=0.5, color=c)
        a1.text(imb, yi, f"  {imb:.2f}", va="center", fontsize=8.5, color=TEXT)
        a2.barh(yi, idle, height=0.5, color=c)
        a2.text(idle, yi, f"  {idle:.2f} s", va="center", fontsize=8.5, color=TEXT)
    for ax in (a1, a2):
        ax.grid(axis="y", visible=False)
        ax.set_yticks(range(len(rows)), [r[0] for r in rows] if ax is a1 else [""] * len(rows))
        ax.invert_yaxis()
        ax.margins(x=0.2)
    _save(plt, fig, path)
    return True


def plot_cpu(plt, sweep, path) -> bool:
    pts = cpu_scaling(sweep)
    if len(pts) < 2:
        return False
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4), facecolor=SURFACE)
    _style(a1, "Data pipeline: speedup vs CPU workers", "workers", "speedup (x)")
    _style(a2, "Time per stage", "workers", "seconds")
    w = [p["workers"] for p in pts]
    a1.plot(w, [x / w[0] for x in w], color=TEXT_2, linewidth=1, linestyle=":", label="ideal")
    a1.plot(w, [p["verify_speedup"] for p in pts], "-o", color=SERIES[0], linewidth=1.8, markersize=6,
            markeredgecolor=SURFACE, markeredgewidth=1.5, label="verify stage (parallel)")
    a1.plot(w, [p["wall_speedup"] for p in pts], "-s", color=SERIES[1], linewidth=1.8, markersize=5.5,
            markeredgecolor=SURFACE, markeredgewidth=1.2, label="whole job (load is serial)")
    a2.bar(range(len(pts)), [p["serial_s"] for p in pts], color=SERIES[3], label="load + dedupe + write (serial)")
    a2.bar(range(len(pts)), [p["verify_s"] for p in pts], bottom=[p["serial_s"] for p in pts],
           color=SERIES[0], label="verify (parallel)")
    a2.set_xticks(range(len(pts)), [str(x) for x in w])
    a2.grid(axis="x", visible=False)
    a1.set_xscale("log", base=2)
    a1.set_yscale("log", base=2)
    a1.set_xticks(w, [str(x) for x in w])
    a1.set_yticks(w, [str(x) for x in w])
    a1.minorticks_off()
    for ax in (a1, a2):
        ax.legend(frameon=False, fontsize=8.5, labelcolor=TEXT)
    _save(plt, fig, path)
    return True


# ---------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------
def load_groups(args) -> dict[str, dict[str, list[dict]]]:
    groups = {}
    for key, label in PIPELINES:
        g = {}
        for kind, paths in (("strong", getattr(args, key)), ("weak", getattr(args, f"{key}_weak"))):
            runs = [load_run(p) for p in paths or []]
            for r in runs:
                r["label"] = f"{label}, {r['world_size']} GPU{'s' if r['world_size'] > 1 else ''}" + \
                             (" (weak)" if kind == "weak" else "")
            g[kind] = runs
        groups[key] = g
    return groups


def main(argv=None):
    p = argparse.ArgumentParser(description="Report figures and summary table")
    for key, label in PIPELINES:
        p.add_argument(f"--{key}", nargs="*", default=[], help=f"{label} strong-scaling runs")
        p.add_argument(f"--{key}-weak", nargs="*", default=[], help=f"{label} weak-scaling runs")
    p.add_argument("--allreduce", default=None, help="JSON from bench/allreduce_bench.py")
    p.add_argument("--cpu-sweep", default=None, help="folder from scripts/slurm/cpu_sweep.sbatch")
    p.add_argument("--out", default="docs/figures/report")
    p.add_argument("--window", type=int, default=10, help="steps in the rolling mean of the training curves")
    args = p.parse_args(argv)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(args.out, exist_ok=True)
    groups = load_groups(args)
    bench = load_allreduce(args.allreduce)
    sweep = load_cpu_sweep(args.cpu_sweep)
    out = lambda name: os.path.join(args.out, name)
    written = []

    if plot_scaling(plt, groups, out("fig1_scaling.png")):
        written.append("fig1_scaling.png")
    configs = [r for key, _ in PIPELINES for kind in ("strong", "weak") for r in groups[key][kind]]
    if configs and _phase_breakdown(plt, configs, out("fig2_phase_breakdown.png")):
        written.append("fig2_phase_breakdown.png")
    if plot_allreduce(plt, bench, out("fig4_allreduce.png")):
        written.append("fig4_allreduce.png")
    if plot_imbalance(plt, groups, out("fig5_imbalance.png")):
        written.append("fig5_imbalance.png")
    strong = [r for key, _ in PIPELINES for r in groups[key]["strong"]]
    if any(r["evals"] for r in strong):
        _accuracy_plot(plt, strong, "step", "optimizer step", "Held-out accuracy vs step", out("accuracy_vs_step.png"))
        _accuracy_plot(plt, strong, "train_elapsed_s", "training time (minutes, eval excluded)",
                       "Held-out accuracy vs training time", out("accuracy_vs_time.png"))
        written += ["accuracy_vs_step.png", "accuracy_vs_time.png"]
    if any(r["metrics"] for r in strong):
        _training_curves(plt, strong, out("training_curves.png"), args.window)
        written.append("training_curves.png")
    if plot_cpu(plt, sweep, out("fig_cpu_scaling.png")):
        written.append("fig_cpu_scaling.png")

    rows = summary_rows(groups, bench)
    if rows:
        with open(out("summary_table.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        with open(out("summary_table.md"), "w") as f:
            f.write(markdown_table(rows))
        print(markdown_table(rows))
        written += ["summary_table.csv", "summary_table.md"]

    # accuracy parity: within each pipeline (more GPUs, same accuracy) and optimized vs unoptimized at 1 GPU
    for key, label in PIPELINES:
        for line in parity_check(groups[key]["strong"]):
            print(f"[{label}] {line}")
    r_un, r_op = reference(groups["unopt"]["strong"]), reference(groups["opt"]["strong"])
    if r_un and r_op:
        for line in parity_check([r_un, r_op]):
            print(f"[optimized vs unoptimized] {line}")
    for key, label in PIPELINES:
        ref = reference(groups[key]["strong"])
        for r in groups[key]["weak"] if ref else []:
            t1, window = weak_reference_time(ref, r)
            print(f"[{label}] weak {r['name']}: efficiency {100 * t1 / step_time(r):.1f}% "
                  f"({ref['name']} {t1:.2f} s over {window} vs {step_time(r):.2f} s); "
                  f"against the whole reference run {100 * step_time(ref) / step_time(r):.1f}%")
    for p_ in cpu_scaling(sweep):
        print(f"cpu workers {p_['workers']:3d}: verify {p_['verify_s']:.1f} s (x{p_['verify_speedup']:.2f}, "
              f"eff {100 * p_['verify_eff']:.0f}%), whole job {p_['wall_s']:.0f} s (x{p_['wall_speedup']:.2f})")
    print(f"wrote {', '.join(written) or 'nothing (no inputs)'} to {args.out}")


if __name__ == "__main__":
    main()
