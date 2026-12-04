"""analysis/plots.py: scaling arithmetic, summary table, CPU sweep, and the CLI end to end."""
import json

import pytest

pytest.importorskip("matplotlib")

from analysis.curves import load_run
from analysis.plots import (cpu_scaling, full_gradient_ms, idle_per_gpu, load_cpu_sweep, main, markdown_table,
                            strong_points, summary_rows, weak_points, weak_reference_time, window_step_time)
from tests.test_curves import make_run


def _patch_summary(d, **kw):
    s = json.loads((d / "summary.json").read_text())
    s.update(kw)
    (d / "summary.json").write_text(json.dumps(s))
    return d


def _runs(tmp_path):
    u1 = _patch_summary(make_run(tmp_path, "u1", 1, 0.48, step_time=12.0), rollout_imbalance=1.0,
                        rollout_tok_per_s=780, async_ceiling=1.4)
    u2 = _patch_summary(make_run(tmp_path, "u2", 2, 0.47, step_time=9.0, seed=1), rollout_imbalance=1.1)
    uw = _patch_summary(make_run(tmp_path, "uw", 2, 0.47, step_time=12.5, global_batch=24, seed=2),
                        rollout_imbalance=1.2)
    o1 = _patch_summary(make_run(tmp_path, "o1", 1, 0.48, step_time=8.0, seed=3), rollout_imbalance=1.0)
    o2 = _patch_summary(make_run(tmp_path, "o2", 2, 0.48, step_time=5.0, seed=4), rollout_imbalance=1.1)
    return u1, u2, uw, o1, o2


def _bench(tmp_path):
    rows = [{"size_mb": mb, "dtype": dt, "ms": mb / 100, "algbw_gbps": 100.0, "busbw_gbps": 100.0}
            for dt in ("float32", "float16") for mb in (1, 25, 1884)]
    p = tmp_path / "ar.json"
    p.write_text(json.dumps({"world_size": 2, "device": "Tesla V100-SXM2-32GB", "backend": "nccl",
                             "iters": 20, "warmup": 5, "rows": rows}))
    return p


def _sweep(tmp_path):
    d = tmp_path / "cpu_sweep"
    d.mkdir()
    for n, verify in ((1, 64.0), (2, 33.0), (4, 17.0)):
        (d / f"w{n}_stats.json").write_text(json.dumps({
            "workers": n, "rows_after_filters": 81045, "verify_rows_per_s": 81045 / verify,
            "stage_time_s": {"load": 60.0, "filter_dedupe": 3.0, "verify": verify, "write": 0.3},
            "wall_time_s": 63.3 + verify}))
    return d


def test_strong_and_weak_points(tmp_path):
    u1, u2, uw, *_ = (load_run(str(p)) for p in _runs(tmp_path))
    pts = strong_points([u2, u1])
    assert pts[0] == (1, 1.0, 1.0)
    assert pts[1][0] == 2 and pts[1][1] == pytest.approx(12 / 9) and pts[1][2] == pytest.approx(12 / 9 / 2)
    assert weak_points(u1, [uw]) == [(1, 1.0), (2, pytest.approx(12 / 12.5))]


def _timed_run(name, world, step_times, skip=2):
    """In-memory run whose metrics.jsonl has per-step t_step and whose summary averages after `skip`."""
    rest = step_times[skip:]
    return {"name": name, "world_size": world, "metrics": [{"step": i, "t_step": t} for i, t in enumerate(step_times)],
            "summary": {"steps": len(step_times), "summary_excludes_first_steps": skip,
                        "step_time_s": sum(rest) / len(rest)}}


def test_weak_efficiency_uses_the_weak_runs_window():
    # 1-GPU reference: steps 3-50 at 10 s, steps 51-300 at 12 s (longer answers later in training)
    ref = _timed_run("ref", 1, [15.0, 15.0] + [10.0] * 48 + [12.0] * 250)
    weak = _timed_run("weak", 2, [15.0, 15.0] + [10.5] * 48)          # 50 steps, stop_after
    assert window_step_time(ref, 2, 50) == pytest.approx(10.0)
    assert weak_reference_time(ref, weak) == (pytest.approx(10.0), "steps 3-50")
    assert weak_points(ref, [weak]) == [(1, 1.0), (2, pytest.approx(10.0 / 10.5))]
    # the whole-run reference (11.66 s) would have claimed more than 100%
    assert ref["summary"]["step_time_s"] / 10.5 > 1.1


def test_weak_efficiency_falls_back_without_a_covering_window():
    ref = _timed_run("ref", 1, [15.0, 15.0] + [10.0] * 20)              # shorter than the weak run
    weak = _timed_run("weak", 2, [15.0, 15.0] + [10.5] * 48)
    assert window_step_time(ref, 2, 50) != window_step_time(ref, 2, 50)  # NaN: window not covered
    t, label = weak_reference_time(ref, weak)
    assert t == pytest.approx(10.0) and label == "whole reference run"
    no_t = {**ref, "metrics": [{"step": i} for i in range(22)]}         # metrics without t_step
    assert weak_reference_time(no_t, weak)[1] == "whole reference run"


def test_idle_per_gpu():
    assert idle_per_gpu({"rollout_imbalance": 1.25, "phase_time_s": {"rollout": 10.0}}) == pytest.approx(2.0)
    assert idle_per_gpu({"rollout_imbalance": 1.0, "phase_time_s": {"rollout": 10.0}}) == 0.0
    assert idle_per_gpu({}) != idle_per_gpu({})          # NaN when not measured


def test_summary_rows(tmp_path):
    u1, u2, uw, o1, o2 = (load_run(str(p)) for p in _runs(tmp_path))
    bench = json.loads(_bench(tmp_path).read_text())
    assert full_gradient_ms(bench) == pytest.approx(18.84)
    rows = summary_rows({"unopt": {"strong": [u1, u2], "weak": [uw]}, "opt": {"strong": [o1, o2], "weak": []}}, bench)
    by = {r["run"]: r for r in rows}
    assert by["u1"]["scaling"] == "reference" and by["uw"]["scaling"] == "weak"
    assert by["u2"]["speedup"] == pytest.approx(1.33) and by["u2"]["efficiency_pct"] == "67"
    assert by["uw"]["efficiency_pct"] == "96" and by["uw"]["speedup"] == pytest.approx(1.92)
    assert by["o2"]["vs_unopt_1gpu"] == pytest.approx(2.4) and by["o1"]["vs_unopt_1gpu"] == pytest.approx(1.5)
    assert by["u2"]["allreduce_share_pct"] == "0.2" and by["u1"]["allreduce_share_pct"] == ""
    assert by["o1"]["accuracy_pct"] == "48.0"
    md = markdown_table(rows)
    assert md.count("\n") == len(rows) + 2 and "| u2 | unoptimized | strong | 2 |" in md


def test_cpu_sweep(tmp_path):
    pts = cpu_scaling(load_cpu_sweep(str(_sweep(tmp_path))))
    assert [p["workers"] for p in pts] == [1, 2, 4]
    assert pts[2]["verify_speedup"] == pytest.approx(64 / 17)
    assert pts[2]["verify_eff"] == pytest.approx(64 / 17 / 4)
    assert pts[2]["wall_speedup"] == pytest.approx((63.3 + 64) / (63.3 + 17))   # Amdahl: the serial load caps it
    assert load_cpu_sweep(None) == [] and cpu_scaling([]) == []


def test_main_writes_everything(tmp_path, capsys):
    u1, u2, uw, o1, o2 = _runs(tmp_path)
    out = tmp_path / "fig"
    main(["--unopt", str(u1), str(u2), "--unopt-weak", str(uw), "--opt", str(o1), str(o2),
          "--allreduce", str(_bench(tmp_path)), "--cpu-sweep", str(_sweep(tmp_path)), "--out", str(out)])
    for f in ("fig1_scaling.png", "fig2_phase_breakdown.png", "fig4_allreduce.png", "fig5_imbalance.png",
              "accuracy_vs_step.png", "accuracy_vs_time.png", "training_curves.png", "fig_cpu_scaling.png",
              "summary_table.csv", "summary_table.md"):
        assert (out / f).stat().st_size > 0, f
    text = capsys.readouterr().out
    assert "[optimized vs unoptimized]" in text and "cpu workers   4" in text


def test_main_partial_inputs(tmp_path, capsys):
    u1, *_ = _runs(tmp_path)
    out = tmp_path / "fig"
    main(["--unopt", str(u1), "--out", str(out)])           # one run: no scaling figure, still a table
    assert not (out / "fig1_scaling.png").exists() and (out / "summary_table.md").exists()
    main(["--out", str(tmp_path / "empty")])
    assert "nothing (no inputs)" in capsys.readouterr().out
