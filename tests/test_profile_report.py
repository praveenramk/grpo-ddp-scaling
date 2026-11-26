import json

import pytest

from analysis.profile_report import find_traces, format_report, load_events, main, phase_report, union_length


def X(name, ts, dur, cat):
    return {"ph": "X", "name": name, "ts": ts, "dur": dur, "cat": cat}


def synthetic_trace():
    """One step (0-1000 us): rollout 0-600 us (GPU busy 150 us, launch bound), update 600-1000 us
    (GPU busy 360 us incl. a 100 us NCCL kernel). Overlapping kernels must not be double counted."""
    return [
        X("ProfilerStep#3", 0, 1000, "user_annotation"),
        X("grpo/rollout", 0, 600, "user_annotation"),
        X("grpo/rollout", 0, 600, "gpu_user_annotation"),          # GPU-side copy of the label: ignored
        X("k_small", 10, 50, "kernel"), X("k_small", 30, 50, "kernel"),   # overlap: union 70 us
        X("k_small", 300, 80, "kernel"),
        X("cudaLaunchKernel", 5, 2, "cuda_runtime"), X("cudaLaunchKernel", 25, 2, "cuda_runtime"),
        X("cudaLaunchKernel", 295, 2, "cuda_runtime"),
        X("cudaStreamSynchronize", 100, 150, "cuda_runtime"), X("cudaStreamSynchronize", 400, 150, "cuda_runtime"),
        X("grpo/update", 600, 400, "user_annotation"),
        X("gemm", 610, 260, "kernel"),
        X("ncclKernel_AllReduce_RING", 880, 100, "kernel"),
        X("cudaLaunchKernel", 605, 2, "cuda_runtime"),
        X("cudaDeviceSynchronize", 980, 20, "cuda_runtime"),
        {"ph": "i", "name": "marker", "ts": 5},                     # non-complete events are skipped
    ]


def test_union_length_merges_overlaps():
    assert union_length([(0, 10), (5, 20), (30, 40)]) == 30
    assert union_length([]) == 0


def test_phase_report_busy_kernels_syncs_nccl():
    rep = phase_report(synthetic_trace())
    ro, up = rep["phases"]["rollout"], rep["phases"]["update"]
    assert ro["wall_us"] == 600 and ro["busy_us"] == 150 and ro["ranges"] == 1     # 70 + 80
    assert ro["kernels"] == 3 and ro["launches"] == 3 and ro["syncs"] == 2 and ro["nccl_us"] == 0
    assert up["busy_us"] == 360 and up["nccl_us"] == 100 and up["syncs"] == 1
    assert len(rep["steps"]) == 1 and rep["steps"][0]["busy_us"] == 510
    assert rep["top_kernels"][0]["name"] == "gemm"


def test_cli_reads_trace_dir_and_writes_json(tmp_path, capsys):
    d = tmp_path / "run" / "profiler" / "rank0"
    d.mkdir(parents=True)
    (d / "host.123.pt.trace.json").write_text(json.dumps({"traceEvents": synthetic_trace()}))
    assert find_traces(str(tmp_path / "run")) and load_events(find_traces(str(tmp_path / "run"))[0])
    main([str(tmp_path / "run")])
    out = capsys.readouterr().out
    assert "rollout" in out and "25%" in out                       # 150 / 600 busy
    assert (tmp_path / "run" / "profile_report_rank0.json").exists()
    with pytest.raises(SystemExit):
        main([str(tmp_path / "empty")])


def test_format_report_has_whole_step_row():
    text = format_report(phase_report(synthetic_trace()))
    assert "whole step" in text and "ncclKernel_AllReduce_RING" in text


def test_gpu_side_step_label_not_counted_twice():
    ev = synthetic_trace() + [X("ProfilerStep#3", 2, 990, "gpu_user_annotation")]
    assert len(phase_report(ev)["steps"]) == 1
