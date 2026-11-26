import json

import pytest

pytest.importorskip("matplotlib")

from analysis.profile_plots import collect, kernel_type, main, timeline
from tests.test_profile_report import X, synthetic_trace


def trace_with_memory():
    ev = synthetic_trace() + [X("ProfilerStep#3", 2, 990, "gpu_user_annotation")]
    mem = [{"ph": "i", "name": "[memory]", "ts": t, "cat": "cpu_instant_event",
            "args": {"Total Allocated": a, "Total Reserved": r, "Device Type": 1}}
           for t, a, r in [(0, 6e9, 30e9), (300, 8e9, 30e9), (700, 17e9, 33e9), (990, 6e9, 33e9)]]
    mem.append({"ph": "i", "name": "[memory]", "ts": 50, "args": {"Total Allocated": 1, "Device Type": 0}})  # CPU
    return ev + mem


@pytest.mark.parametrize("name, kind", [
    ("void at::native::vectorized_elementwise_kernel<4, at::native::float16_copy_kernel_cuda(...)>", "dtype casts / copies"),
    ("fmha_cutlassF_f16_aligned_64x64_rf_sm70(PyTorchMemEffAttention::AttentionKernel<...>)", "attention"),
    ("volta_fp16_s884gemm_fp16_128x128_ldg8_f2f_tn", "GEMM"),
    ("void cutlass::Kernel2<cutlass_70_tensorop_f16_s884gemm_relu>", "GEMM"),
    ("void at_cuda_detail::cub::DeviceRadixSortOnesweepKernel<...>", "sort / scan (sampling)"),
    ("ncclDevKernel_AllReduce_Sum_f32_RING_LL", "NCCL (communication)"),
    ("void at::native::elementwise_kernel<128, 2, ...>", "elementwise"),
    ("void at::native::reduce_kernel<512, 1, ...>", "other"),
])
def test_kernel_type(name, kind):
    assert kernel_type(name) == kind


def test_collect_assigns_kernels_to_phases():
    data = collect(synthetic_trace())
    assert sorted(data["durations"]["rollout"]) == [50, 50, 80]
    assert data["by_type"]["update"] == {"GEMM": 260, "NCCL (communication)": 100}


def test_timeline_bins_busy_and_memory():
    ev = trace_with_memory()
    xs = [e for e in ev if e.get("ph") == "X"]
    mem = [e for e in ev if e.get("name") == "[memory]" and e["args"].get("Device Type", 1) == 1]
    tl = timeline(xs, mem, bins=10)                               # 100-us bins over the 1000-us step
    assert len(tl["busy"]) == 10
    assert tl["busy"][0] == pytest.approx(0.7)       # overlapping kernels 10-60 and 30-80 us: union 70 of 100
    assert tl["busy"][3] == pytest.approx(0.8)       # kernel 300-380 us
    assert tl["allocated_gb"] == [6.0, 8.0, 17.0, 6.0] and tl["reserved_gb"][-1] == 33.0
    assert [p[0] for p in tl["phases"]] == ["rollout", "update"]


def test_cli_writes_four_plots(tmp_path):
    d = tmp_path / "prof" / "profiler" / "rank0"
    d.mkdir(parents=True)
    (d / "h.1.pt.trace.json").write_text(json.dumps({"traceEvents": trace_with_memory()}))
    main([str(tmp_path / "prof"), "--out", str(tmp_path / "figs")])
    pngs = sorted(p.name for p in (tmp_path / "figs").iterdir())
    assert pngs == ["prof_rank0_gpu_busy_by_phase.png", "prof_rank0_kernel_durations.png",
                    "prof_rank0_kernel_time_by_type.png", "prof_rank0_step_timeline.png"]
    rep = json.loads((tmp_path / "prof" / "profile_report_rank0.json").read_text())
    assert len(rep["steps"]) == 1
