"""Training curves and the accuracy-parity check across runs (e.g. 1 vs 2 vs 4 GPUs).

  python -m analysis.curves runs/baseline_1gpu [runs/g12_2gpu runs/g12_4gpu ...] [--out figures/curves]

Writes PNGs (light theme, for the report) and curves_summary.csv (the table view):
  accuracy_vs_step.png   held-out accuracy (fixed GSM8K subset) vs optimizer step, 95% band
  accuracy_vs_time.png   the same accuracy vs training wall-clock minutes (the time-savings figure)
  training_curves.png    reward, format, entropy, KL to reference, clip fraction, response length
  phase_breakdown.png    mean seconds per step by phase, one bar per run

Parity rule of this project: more GPUs must give the SAME accuracy (strong scaling: same global
batch, steps and schedule), only sooner. The check below flags any run whose final accuracy falls
outside the 95% interval of the run with the fewest GPUs, in either direction. Runs that are not a
matched strong-scaling pair (different global batch, steps, LR schedule, K or KL coefficient) or that
did not finish get "not comparable" and no verdict.
"""
from __future__ import annotations

import argparse
import csv
import json
import os

# reference categorical palette (light), fixed order; validated with the dataviz validator
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"]
SURFACE, TEXT, TEXT_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
PHASES = [("rollout", "rollout"), ("old_logprobs", "old logprobs"), ("ref_logprobs", "ref logprobs"),
          ("reward", "reward"), ("update", "update"), ("prep_other", "prep + other")]
PANELS = [("reward", "reward"), ("format", "format reward"), ("entropy", "entropy (nats)"),
          ("kl_ref", "KL to reference"), ("clip_frac", "clip fraction"), ("resp_len_mean", "response length (tokens)")]


# ---------------------------------------------------------------------------------------------
# Loading and pure helpers (CPU-testable)
# ---------------------------------------------------------------------------------------------
def _jsonl(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def load_run(run_dir: str) -> dict:
    """config, summary, metrics and eval curve of one run; global_batch = per-GPU batch x world size."""
    run_dir = run_dir.rstrip("/")
    with open(os.path.join(run_dir, "config.json")) as f:
        cfg = json.load(f)
    summary = {}
    if os.path.exists(os.path.join(run_dir, "summary.json")):
        with open(os.path.join(run_dir, "summary.json")) as f:
            summary = json.load(f)
    world = cfg.get("world_size", 1)
    batch = cfg["config"]["grpo"]["batch_size"]
    name = os.path.basename(run_dir)
    return {"dir": run_dir, "name": name, "world_size": world, "global_batch": batch * world,
            "config": cfg["config"],
            "label": f"{world} GPU{'s' if world > 1 else ''} ({name})",
            "metrics": _jsonl(os.path.join(run_dir, "metrics.jsonl")),
            "evals": _jsonl(os.path.join(run_dir, "eval_curve.jsonl")), "summary": summary}


def rolling_mean(values: list[float], window: int) -> list[float]:
    """Trailing mean over the last `window` values (shorter at the start); same length as values."""
    out, acc = [], []
    for v in values:
        acc.append(v)
        if len(acc) > window:
            acc.pop(0)
        out.append(sum(acc) / len(acc))
    return out


def final_eval(run: dict) -> dict | None:
    """Prefer the full-test-set eval at the end; else the last subset point."""
    full = [e for e in run["evals"] if e.get("full")]
    return full[-1] if full else (run["evals"][-1] if run["evals"] else None)


# settings that must match for a strong-scaling comparison: (section, key, label)
MATCHED = [("run", "max_steps", "steps"), ("optim", "lr", "lr"), ("optim", "min_lr", "min_lr"),
           ("optim", "warmup_frac", "warmup_frac"), ("grpo", "K", "K"), ("grpo", "kl_coef", "kl_coef"),
           ("grpo", "ppo_epochs", "ppo_epochs"), ("grpo", "format_reward", "format_reward")]


def _setting(run: dict, sec: str, key: str):
    return run.get("config", {}).get(sec, {}).get(key)


def incomplete_reason(run: dict) -> str | None:
    """Why a run cannot be judged (it stopped early or its final eval is an intermediate point)."""
    if not run["summary"]:
        return "no summary.json (run did not finish)"
    e = final_eval(run)
    steps = _setting(run, "run", "max_steps")
    if e is None:
        return "no held-out eval"
    if steps is not None and e["step"] != steps:
        return f"last eval at step {e['step']} of {steps}"
    return None


def comparability(base: dict, run: dict) -> list[str]:
    """Reasons why `run` is not a matched strong-scaling comparison with `base` (empty = comparable)."""
    reasons = []
    if run["global_batch"] != base["global_batch"]:
        reasons.append(f"global batch {run['global_batch']} vs {base['global_batch']}")
    for sec, key, label in MATCHED:
        a, b = _setting(run, sec, key), _setting(base, sec, key)
        if a != b:
            reasons.append(f"{label} {a} vs {b}")
    why = incomplete_reason(run)
    if why:
        reasons.append(why)
    e, b = final_eval(run), final_eval(base)
    if e and b and e["n"] != b["n"]:
        reasons.append(f"evaluated on {e['n']} problems vs {b['n']}")
    return reasons


def parity_check(runs: list[dict]) -> list[str]:
    """Lines describing each run's final accuracy against the fewest-GPU run's 95% interval.
    Only matched, finished runs get a verdict."""
    with_eval = [r for r in runs if final_eval(r)]
    if len(with_eval) < 2:
        return []
    base = min(with_eval, key=lambda r: r["world_size"])
    why = incomplete_reason(base)
    if why:
        return [f"reference {base['label']} is not usable ({why}); no parity verdicts"]
    b = final_eval(base)
    lo, hi = b["accuracy_ci95"]
    lines = [f"reference: {base['label']} final accuracy {100 * b['accuracy']:.1f}% "
             f"[95% CI {100 * lo:.1f}-{100 * hi:.1f}] on {b['n']} problems"]
    for r in with_eval:
        if r is base:
            continue
        reasons = comparability(base, r)
        if reasons:
            lines.append(f"  {r['label']}: not comparable ({'; '.join(reasons)}); no verdict")
            continue
        acc = final_eval(r)["accuracy"]
        if lo <= acc <= hi:
            verdict = "same accuracy (inside the interval)"
        elif acc > hi:
            verdict = "HIGHER than the reference: check the setup, more GPUs must not improve accuracy"
        else:
            verdict = "LOWER than the reference: check the setup"
        lines.append(f"  {r['label']}: {100 * acc:.1f}% -> {verdict}")
    return lines


def phase_seconds(run: dict) -> dict[str, float]:
    """Mean seconds per step by phase (warm-up excluded), from summary.json."""
    p = run["summary"].get("phase_time_s", {})

    def sec(k):   # NaN or missing (e.g. ref_logprobs when kl_coef = 0, no reference model) -> 0
        v = p.get(k)
        return v if isinstance(v, (int, float)) and v == v else 0.0
    out = {k: sec(k) for k, _ in PHASES if k != "prep_other"}
    out["prep_other"] = sec("prep") + max(sec("other"), 0.0)
    return out


def critical_path_seconds(run: dict) -> tuple[dict[str, float], float]:
    """(phase seconds along the slowest GPU's timeline, seconds the faster GPU idles).

    Each phase time in summary.json is the maximum over ranks (train/distributed.py::reduce_metrics).
    At N > 1 GPUs the slowest rollout and the longest update come from different ranks: the faster
    rank's update includes its wait at the gradient all-reduce. So the phases add up to more than the
    measured step, and the excess is that wait, counted twice. It is taken off the update here, so the
    phases add up to the step time; for 2 GPUs the excess is the faster GPU's idle time per step.
    1-GPU runs are returned unchanged (excess 0)."""
    secs = phase_seconds(run)
    step = run["summary"].get("step_time_s")
    if run.get("world_size", 1) <= 1 or not isinstance(step, (int, float)) or step != step:
        return secs, 0.0
    excess = max(sum(secs.values()) - step, 0.0)
    secs["update"] = max(secs["update"] - excess, 0.0)
    return secs, excess


def panels_for(runs: list[dict]) -> list[tuple[str, str]]:
    """Without a reference model (kl_coef = 0) there is no KL-to-reference; show the per-update
    drift from the rollout policy instead."""
    has_ref_kl = any("kl_ref" in m for r in runs for m in r["metrics"])
    return [p if p[0] != "kl_ref" or has_ref_kl else ("approx_kl_old", "KL to rollout policy (per update)")
            for p in PANELS]


def summary_rows(runs: list[dict]) -> list[dict]:
    rows = []
    for r in runs:
        e0 = next((e for e in r["evals"] if e["step"] == 0 and not e.get("full")), None)   # untrained model only
        s, e1 = r["summary"], final_eval(r)
        rows.append({
            "run": r["name"], "gpus": r["world_size"], "global_batch_prompts": r["global_batch"],
            "steps": s.get("steps", len(r["metrics"])),
            "train_time_min": round(s.get("train_time_s", float("nan")) / 60, 2),
            "step_time_s": round(s.get("step_time_s", float("nan")), 3),
            "accuracy_start": e0 and round(e0["accuracy"], 4),
            "accuracy_final": e1 and round(e1["accuracy"], 4),
            "accuracy_final_ci95": e1 and "-".join(f"{x:.4f}" for x in e1["accuracy_ci95"]),
            "final_eval_problems": e1 and e1["n"],
            "peak_mem_gb": s.get("peak_mem_gb"),
        })
    return rows


# ---------------------------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------------------------
def _style(ax, title: str, xlabel: str, ylabel: str | None = None):
    """Shared axis style (also used by analysis/profile_plots.py)."""
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", color=TEXT, fontsize=11, pad=8)
    ax.set_xlabel(xlabel, color=TEXT_2, fontsize=9)
    if ylabel:
        ax.set_ylabel(ylabel, color=TEXT_2, fontsize=9)
    ax.grid(True, color=GRID, linewidth=0.8, linestyle="-")
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=8.5, length=0)


def _end_label(ax, x, y, text):
    ax.annotate(text, (x, y), xytext=(6, 0), textcoords="offset points", va="center",
                fontsize=8.5, color=TEXT)


def _accuracy_plot(plt, runs, xkey, xlabel, title, path):
    fig, ax = plt.subplots(figsize=(7.5, 4.2), facecolor=SURFACE)
    _style(ax, title, xlabel, "held-out accuracy (%)")
    for i, r in enumerate(runs):
        pts = [e for e in r["evals"] if not e.get("full")]
        if not pts:
            continue
        c = SERIES[i % len(SERIES)]
        x = [e[xkey] / (60.0 if xkey == "train_elapsed_s" else 1.0) for e in pts]
        y = [100 * e["accuracy"] for e in pts]
        lo = [100 * e["accuracy_ci95"][0] for e in pts]
        hi = [100 * e["accuracy_ci95"][1] for e in pts]
        ax.fill_between(x, lo, hi, color=c, alpha=0.12, linewidth=0)
        ax.plot(x, y, color=c, linewidth=1.6, solid_capstyle="round", label=r["label"], zorder=3)
        ax.plot(x, y, "o", color=c, markersize=5.5, markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=4)
        if len(runs) <= 4:
            _end_label(ax, x[-1], y[-1], f"{r['world_size']} GPU{'s' if r['world_size'] > 1 else ''}")
    if len(runs) > 1:
        ax.legend(frameon=False, fontsize=8.5, labelcolor=TEXT, loc="lower right")
    ax.margins(x=0.08)
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor=SURFACE)
    plt.close(fig)


def _training_curves(plt, runs, path, window: int):
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), facecolor=SURFACE)
    for ax, (key, title) in zip(axes.flat, panels_for(runs)):
        _style(ax, title, "step")
        for i, r in enumerate(runs):
            xs = [m["step"] + 1 for m in r["metrics"] if key in m]
            ys = [m[key] for m in r["metrics"] if key in m]
            if not ys:
                continue
            c = SERIES[i % len(SERIES)]
            ax.plot(xs, ys, color=c, linewidth=0.8, alpha=0.25)
            ax.plot(xs, rolling_mean(ys, window), color=c, linewidth=1.6, label=r["label"])
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.text(0.01, 0.985, f"Training signals per step (thin: raw, thick: {window}-step mean)",
             ha="left", va="top", color=TEXT, fontsize=11)
    top = 0.93
    if len(runs) > 1 and handles:
        fig.legend(handles, labels, frameon=False, fontsize=8.5, labelcolor=TEXT, loc="upper left",
                   bbox_to_anchor=(0.005, 0.955), ncol=min(len(runs), 4))
        top = 0.89
    fig.tight_layout(rect=(0, 0, 1, top))
    fig.savefig(path, dpi=160, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def _phase_breakdown(plt, runs, path):
    rows = [(r["label"], r.get("world_size", 1), *critical_path_seconds(r))
            for r in runs if r["summary"].get("phase_time_s")]
    if not rows:
        return False
    fig, ax = plt.subplots(figsize=(8, 0.8 + 0.6 * len(rows)), facecolor=SURFACE)
    multi = any(n > 1 for _, n, _, _ in rows)
    _style(ax, "Mean time per step by phase (warm-up steps excluded"
               + ("; multi-GPU bars follow the slowest GPU)" if multi else ")"), "seconds per step")
    ax.title.set_position((0, 1.0))
    ax.set_title(ax.get_title(loc="left"), loc="left", color=TEXT, fontsize=11, pad=26)
    ax.grid(axis="y", visible=False)
    for yi, (label, n, secs, idle) in enumerate(rows):
        left, total = 0.0, sum(secs.values())
        for pi, (key, name) in enumerate(PHASES):
            w = secs[key]
            ax.barh(yi, w, left=left, height=0.5, color=SERIES[pi], edgecolor=SURFACE, linewidth=2,
                    label=name if yi == 0 else None)
            if total and w / total >= 0.08:
                ax.text(left + w / 2, yi, f"{100 * w / total:.0f}%", ha="center", va="center",
                        fontsize=8, color=TEXT)
            left += w
        note = f" · {'faster' if n == 2 else 'fastest'} GPU idles {idle:.1f} s" if idle >= 0.05 else ""
        ax.text(left, yi, f"  {total:.1f} s{note}", va="center", fontsize=8.5, color=TEXT)
    ax.set_yticks(range(len(rows)), [row[0] for row in rows])
    ax.invert_yaxis()
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT, ncol=len(PHASES), loc="lower left",
              bbox_to_anchor=(0, 1.0), handlelength=1.2, borderaxespad=0.2)
    ax.margins(x=0.12)
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    return True


def main(argv=None):
    p = argparse.ArgumentParser(description="Training curves and accuracy parity across runs")
    p.add_argument("runs", nargs="+")
    p.add_argument("--out", default=None, help="output folder (default: <first run>/curves)")
    p.add_argument("--window", type=int, default=10, help="steps in the rolling mean")
    args = p.parse_args(argv)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = sorted((load_run(r) for r in args.runs), key=lambda r: r["world_size"])
    out = args.out or os.path.join(runs[0]["dir"], "curves")
    os.makedirs(out, exist_ok=True)
    written = []
    if any(r["evals"] for r in runs):
        _accuracy_plot(plt, runs, "step", "optimizer step", "Held-out accuracy vs step",
                       os.path.join(out, "accuracy_vs_step.png"))
        _accuracy_plot(plt, runs, "train_elapsed_s", "training time (minutes, eval excluded)",
                       "Held-out accuracy vs training time", os.path.join(out, "accuracy_vs_time.png"))
        written += ["accuracy_vs_step.png", "accuracy_vs_time.png"]
    _training_curves(plt, runs, os.path.join(out, "training_curves.png"), args.window)
    written.append("training_curves.png")
    if _phase_breakdown(plt, runs, os.path.join(out, "phase_breakdown.png")):
        written.append("phase_breakdown.png")

    rows = summary_rows(runs)
    with open(os.path.join(out, "curves_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for row in rows:
        print(", ".join(f"{k}={v}" for k, v in row.items()))
    for line in parity_check(runs):
        print(line)
    print(f"wrote {', '.join(written)} and curves_summary.csv to {out}")


if __name__ == "__main__":
    main()
