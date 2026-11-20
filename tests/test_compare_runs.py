import json

from analysis.compare_runs import load_summaries, speedup_lines


def _run(root, name, step, train, world):
    d = root / name
    d.mkdir()
    (d / "summary.json").write_text(json.dumps({"step_time_s": step, "train_time_s": train}))
    (d / "config.json").write_text(json.dumps({"world_size": world}))
    return str(d)


def test_speedup_is_reference_over_run(tmp_path):
    runs = load_summaries([_run(tmp_path, "g1", 11.5, 3466.0, 1), _run(tmp_path, "g2", 9.2, 2756.0, 2)])
    (line,) = speedup_lines(runs)
    assert line.startswith("g2 vs g1:")
    assert "per step 1.25x" in line and "training time 1.26x" in line and "efficiency 63% (2 vs 1 GPUs)" in line


def test_same_gpu_count_has_no_efficiency(tmp_path):
    runs = load_summaries([_run(tmp_path, "a", 10.0, 0.0, 1), _run(tmp_path, "b", 12.5, 0.0, 1)])
    (line,) = speedup_lines(runs)
    assert line == "b vs a: per step 0.80x"
