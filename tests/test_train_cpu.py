"""train.train.main() end to end on CPU: tiny model, stub tokenizer, tmp parquet, tmp run dir."""
import copy
import json
import math

import pandas as pd
import pytest

pytest.importorskip("transformers")

import train.train as train_mod
from profiling.resources import psutil as _psutil

HAVE_PSUTIL = _psutil is not None
from tests.test_step_cpu import StubTokenizer, tiny_model


class ChatStubTokenizer(StubTokenizer):
    eos_token = "<eos>"

    def apply_chat_template(self, chat, tokenize=False, add_generation_prompt=True):
        return chat[-1]["content"]


def run_main(tmp_path, monkeypatch, *extra, steps=3, name="cpu"):
    data = tmp_path / "p.parquet"
    pd.DataFrame({"problem": [f"q{i}" for i in range(8)], "expected_answer": ["1"] * 8}).to_parquet(data)
    holder = {}

    def fake_policy(cfg, device):
        holder["policy"] = tiny_model().to(device).train()
        return holder["policy"]

    def fake_reference(cfg, device):
        ref = copy.deepcopy(holder["policy"]).eval()
        for p in ref.parameters():
            p.requires_grad = False
        return ref

    monkeypatch.setattr(train_mod, "load_tokenizer", lambda cfg: ChatStubTokenizer())
    monkeypatch.setattr(train_mod, "load_policy", fake_policy)
    monkeypatch.setattr(train_mod, "load_reference", fake_reference)
    monkeypatch.delenv("RANK", raising=False)
    args = ["--set", "precision.mode=fp32", "--set", "grpo.max_new_tokens=6",
            "--set", "grpo.batch_size=2", "--set", "grpo.ppo_epochs=1", "--set", f"run.max_steps={steps}",
            "--set", f"data.path={data}", "--set", "data.num_workers=0",
            "--set", f"run.out_dir={tmp_path / 'runs'}", "--set", f"run.run_name={name}"]
    for e in extra:
        args += ["--set", e]
    train_mod.main(args)
    run = tmp_path / "runs" / name
    metrics = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    return run, metrics, json.loads((run / "summary.json").read_text())


def test_main_writes_all_run_files(tmp_path, monkeypatch):
    run, metrics, summary = run_main(tmp_path, monkeypatch)
    cfg = json.loads((run / "config.json").read_text())
    assert cfg["config"]["run"]["max_steps"] == 3 and cfg["n_problems"] == 8 and cfg["world_size"] == 1
    assert cfg["ddp"] is False and cfg["config"]["profiling"]["level"] == "standard"
    assert [m["step"] for m in metrics] == [0, 1, 2]
    assert all(m["rollout_imbalance"] == 1.0 and m["scale"] == 1.0 for m in metrics)
    assert len((run / "samples.jsonl").read_text().splitlines()) == 3
    assert summary["steps"] == 3 and summary["summary_excludes_first_steps"] == 2


def test_standard_level_accounting_and_breakdown(tmp_path, monkeypatch):
    run, metrics, summary = run_main(tmp_path, monkeypatch, steps=4)
    m = metrics[-1]
    for k in ["t_tokenize", "t_h2d", "t_decode", "t_grade", "t_advantages", "t_collate"]:
        assert k in m, k
    if HAVE_PSUTIL:            # without psutil the run works and just omits the host-resource keys
        assert "cpu_util_main" in m and "host_rss_gb_max" in m
    else:
        assert "cpu_util_main" not in m
    assert m["t_tokenize"] + m["t_h2d"] <= m["t_prep"] + 1e-6
    assert m["t_decode"] + m["t_grade"] + m["t_advantages"] <= m["t_reward"] + 1e-6
    assert "t_log_prev" not in metrics[0] and all("t_iter_prev" in r for r in metrics[1:])
    acc = summary["time_accounting"]
    assert set(acc["shares"]) == {"data", "step", "log", "ckpt"}
    assert acc["iteration_s"] >= acc["parts_s"]["step"] > 0
    assert math.isfinite(acc["residual_frac"]) and acc["residual_frac"] < 0.5   # loose: CPU timings are tiny
    startup = json.loads((run / "startup_rank0.json").read_text())
    assert {"process_group", "tokenizer", "policy_load", "reference_load", "dataset"} <= set(startup["stages_s"])
    assert startup["first_step_s"] > 0


def test_minimal_level_has_no_phase_times(tmp_path, monkeypatch):
    _, metrics, summary = run_main(tmp_path, monkeypatch, "profiling.level=minimal", name="min")
    assert all("t_rollout" not in m and "mem_peak" not in m and "cpu_util_main" not in m for m in metrics)
    assert all("t_step" in m and "t_data" in m and "reward" in m for m in metrics)
    assert math.isnan(summary["async_ceiling"]) and math.isnan(summary["peak_mem_gb"])
    assert summary["step_time_s"] > 0


def test_full_level_writes_profiler_outputs(tmp_path, monkeypatch):
    run, _, summary = run_main(tmp_path, monkeypatch, "profiling.level=full", "profiling.wait=1",
                               "profiling.warmup=1", "profiling.active=1", steps=4, name="full")
    assert summary["profiling_level"] == "full"
    assert (run / "profiler_summary_rank0.txt").read_text().strip()
    comm = json.loads((run / "profiler_nccl_rank0.json").read_text())
    assert comm["nccl_time_ms_total"] == 0.0 and comm["profiled_steps"] == 1   # no NCCL on 1 CPU process
    assert any((run / "profiler" / "rank0").iterdir())
