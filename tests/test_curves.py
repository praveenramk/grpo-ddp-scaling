import json
import math
import random

import pytest

pytest.importorskip("matplotlib")

from analysis.curves import (critical_path_seconds, load_run, main, parity_check, phase_seconds, rolling_mean,
                             summary_rows)
from eval.periodic import wilson_interval


def make_run(root, name, world, acc_final, steps=60, step_time=16.0, seed=0, full_n=1319, global_batch=12,
             max_steps=None, lr=1e-5, start_eval=True, finished=True, ppo_epochs=1, format_reward=0.25):
    """Synthetic run dir. max_steps (default: steps) > steps mimics a run stopped early."""
    rng = random.Random(seed)
    d = root / name
    d.mkdir()
    cfg = {"grpo": {"batch_size": global_batch // world, "K": 4, "kl_coef": 0.0, "ppo_epochs": ppo_epochs,
                    "format_reward": format_reward},
           "run": {"max_steps": steps if max_steps is None else max_steps},
           "optim": {"lr": lr, "min_lr": 1e-6, "warmup_frac": 0.1}}
    (d / "config.json").write_text(json.dumps({"world_size": world, "config": cfg}))
    metrics = []
    for s in range(steps):
        frac = s / steps
        metrics.append({"step": s, "reward": 0.8 + 0.8 * frac + rng.gauss(0, 0.2), "format": min(1, 0.5 + frac),
                        "entropy": 0.9 - 0.3 * frac + rng.gauss(0, 0.03), "kl_ref": 0.01 * frac,
                        "clip_frac": 0.05 + rng.gauss(0, 0.01), "resp_len_mean": 180 - 40 * frac})
    (d / "metrics.jsonl").write_text("\n".join(json.dumps(m) for m in metrics))
    evals = []
    for s in range(0 if start_eval else 10, steps + 1, 10):
        acc = 0.15 + (acc_final - 0.15) * s / steps
        k = round(acc * 200)
        evals.append({"step": s, "train_elapsed_s": s * step_time, "accuracy": k / 200, "n": 200,
                      "accuracy_ci95": list(wilson_interval(k, 200)), "full": False})
    k = round(acc_final * full_n)
    evals.append({"step": steps, "train_elapsed_s": steps * step_time, "accuracy": k / full_n, "n": full_n,
                  "accuracy_ci95": list(wilson_interval(k, full_n)), "full": True})
    (d / "eval_curve.jsonl").write_text("\n".join(json.dumps(e) for e in evals))
    phases = {"prep": 0.01, "rollout": 0.55 * step_time, "old_logprobs": 0.03 * step_time,
              "ref_logprobs": 0.02 * step_time, "reward": 0.01 * step_time, "update": 0.38 * step_time,
              "other": 0.01 * step_time}
    if finished:
        (d / "summary.json").write_text(json.dumps({"steps": steps, "train_time_s": steps * step_time,
                                                    "step_time_s": step_time, "phase_time_s": phases,
                                                    "peak_mem_gb": 17.0}))
    return d


def test_rolling_mean():
    assert rolling_mean([1, 2, 3, 4], 2) == [1, 1.5, 2.5, 3.5]


def test_phase_seconds_folds_prep_and_other():
    run = {"summary": {"phase_time_s": {"prep": 0.1, "rollout": 5, "old_logprobs": 1, "ref_logprobs": 1,
                                        "reward": 0.2, "update": 4, "other": -0.01}}}
    s = phase_seconds(run)
    assert s["prep_other"] == pytest.approx(0.1) and s["rollout"] == 5


def test_parity_check_flags_higher_accuracy(tmp_path):
    a = load_run(str(make_run(tmp_path, "g12_1gpu", 1, 0.30)))
    same = load_run(str(make_run(tmp_path, "g12_2gpu", 2, 0.31, step_time=10)))
    higher = load_run(str(make_run(tmp_path, "g12_4gpu", 4, 0.40, step_time=7)))
    lines = parity_check([a, same, higher])
    assert "same accuracy" in lines[1] and "HIGHER" in lines[2]


def _no_verdict(line):
    return "not comparable" in line and not any(w in line for w in ("same accuracy", "HIGHER", "LOWER"))


@pytest.mark.parametrize("kwargs, reason", [
    ({"global_batch": 8}, "global batch 8 vs 12"),
    ({"steps": 50}, "steps 50 vs 60"),
    ({"lr": 2e-5}, "lr 2e-05 vs 1e-05"),
    ({"ppo_epochs": 4}, "ppo_epochs 4 vs 1"),
    ({"format_reward": 1.0}, "format_reward 1.0 vs 0.25"),
    ({"max_steps": 100}, "last eval at step 60 of 100"),       # interrupted: last eval is intermediate
    ({"finished": False}, "no summary.json"),
])
def test_parity_check_skips_unmatched_or_unfinished_runs(tmp_path, kwargs, reason):
    a = load_run(str(make_run(tmp_path, "g12_1gpu", 1, 0.30)))
    b = load_run(str(make_run(tmp_path, "other_2gpu", 2, 0.30, **kwargs)))
    lines = parity_check([a, b])
    assert len(lines) == 2 and _no_verdict(lines[1]) and reason in lines[1], lines


def test_parity_check_needs_a_finished_reference(tmp_path):
    a = load_run(str(make_run(tmp_path, "g12_1gpu", 1, 0.30, max_steps=100)))
    b = load_run(str(make_run(tmp_path, "g12_2gpu", 2, 0.30, max_steps=100)))
    lines = parity_check([a, b])
    assert len(lines) == 1 and "not usable" in lines[0]


def test_accuracy_start_only_from_step_zero(tmp_path):
    with_start = load_run(str(make_run(tmp_path, "a", 1, 0.30)))
    without = load_run(str(make_run(tmp_path, "b", 1, 0.30, start_eval=False)))
    rows = summary_rows([with_start, without])
    assert rows[0]["accuracy_start"] == pytest.approx(0.15) and rows[1]["accuracy_start"] is None


def test_main_writes_figures_and_table(tmp_path):
    r1 = make_run(tmp_path, "g12_1gpu", 1, 0.30)
    r2 = make_run(tmp_path, "g12_2gpu", 2, 0.30, step_time=10, seed=1)
    out = tmp_path / "fig"
    main([str(r1), str(r2), "--out", str(out)])
    for f in ["accuracy_vs_step.png", "accuracy_vs_time.png", "training_curves.png", "phase_breakdown.png",
              "curves_summary.csv"]:
        assert (out / f).stat().st_size > 0, f
    rows = (out / "curves_summary.csv").read_text().splitlines()
    assert rows[0].startswith("run,gpus,global_batch_prompts") and len(rows) == 3


def test_kl_panel_falls_back_without_reference(tmp_path):
    from analysis.curves import panels_for
    run = load_run(str(make_run(tmp_path, "nokl", 1, 0.3)))
    keys = [k for k, _ in panels_for([run])]
    assert "kl_ref" in keys                                   # synthetic metrics include kl_ref
    for m in run["metrics"]:
        m.pop("kl_ref"); m["approx_kl_old"] = 0.001
    keys = [k for k, _ in panels_for([run])]
    assert "kl_ref" not in keys and "approx_kl_old" in keys


def test_critical_path_removes_the_double_counted_wait():
    # 2 GPUs: max rollout from the slow rank, max update from the fast rank (which waited 1.4 s)
    phases = {"prep": 0.0, "rollout": 7.4, "old_logprobs": 0.8, "reward": 0.1, "update": 2.3, "other": 0.0}
    run = {"world_size": 2, "summary": {"phase_time_s": phases, "step_time_s": 9.2}}
    secs, idle = critical_path_seconds(run)
    assert idle == pytest.approx(1.4)
    assert secs["update"] == pytest.approx(0.9) and secs["rollout"] == 7.4
    assert sum(secs.values()) == pytest.approx(9.2)
    # 1 GPU: unchanged, even if the phases do not add up exactly
    one = {"world_size": 1, "summary": {"phase_time_s": phases, "step_time_s": 10.0}}
    assert critical_path_seconds(one) == (phase_seconds(one), 0.0)
    # no excess (phases under the step): unchanged
    short = {"world_size": 2, "summary": {"phase_time_s": phases, "step_time_s": 11.0}}
    assert critical_path_seconds(short) == (phase_seconds(short), 0.0)


def test_phase_seconds_without_reference_phase():
    s = phase_seconds({"summary": {"phase_time_s": {"prep": 0.1, "rollout": 5, "old_logprobs": 1,
                                                   "ref_logprobs": float("nan"), "reward": 0.2, "update": 4,
                                                   "other": 0.0}}})
    assert s["ref_logprobs"] == 0.0 and s["rollout"] == 5
