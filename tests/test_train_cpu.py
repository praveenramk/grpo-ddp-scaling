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
try:
    import tensorboard  # noqa: F401
    HAVE_TB = True
except ImportError:
    HAVE_TB = False
from tests.test_step_cpu import StubTokenizer, tiny_model


class ChatStubTokenizer(StubTokenizer):
    eos_token = "<eos>"

    def __call__(self, prompts, return_tensors="pt", padding=True):
        single = isinstance(prompts, str)            # eval tokenizes single prompts to sort by length
        out = super().__call__([prompts] if single else prompts)
        return {k: v[0].tolist() for k, v in out.items()} if single else out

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
    assert set(acc["shares"]) == {"data", "step", "log", "ckpt", "eval"}
    assert acc["iteration_s"] >= acc["parts_s"]["step"] > 0
    assert math.isfinite(acc["residual_frac"]) and acc["residual_frac"] < 0.5   # loose: CPU timings are tiny
    startup = json.loads((run / "startup_rank0.json").read_text())
    assert {"process_group", "tokenizer", "policy_load", "reference_load", "dataset"} <= set(startup["stages_s"])
    assert startup["first_step_s"] > 0


def test_minimal_level_has_no_phase_times(tmp_path, monkeypatch):
    _, metrics, summary = run_main(tmp_path, monkeypatch, "profiling.level=minimal", name="min")
    assert all("t_rollout" not in m and "mem_peak" not in m and "cpu_util_main" not in m for m in metrics)
    assert all("entropy" not in m and "clip_frac" in m for m in metrics)   # entropy skipped at minimal
    assert not any(k.startswith("pol_") for m in metrics for k in m)       # raw sums are not logged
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


def test_baseline_setup_micro_batches_eval_and_tensorboard(tmp_path, monkeypatch):
    import eval.periodic as periodic_mod
    monkeypatch.setattr(periodic_mod, "load_gsm8k", lambda limit: [(f"test {i}", "1") for i in range(9)])
    run, metrics, summary = run_main(tmp_path, monkeypatch, "parallel.micro_batch_seqs=3", "eval.every=2",
                                     "eval.n_problems=5", "eval.batch_size=4", steps=6, name="base")
    m = metrics[-1]
    assert m["micro_batches"] == 3                                   # 2 prompts x 4 rollouts in slices of 3
    for k in ["entropy", "kl_ref", "clip_frac", "approx_kl_old", "adv_std", "reward_std_in_group",
              "prompt_len_mean", "resp_len_min", "prompts_seen", "train_elapsed_s"]:
        assert k in m, k
    assert [r["prompts_seen"] for r in metrics] == [2, 4, 6, 8, 10, 12]
    curve = [json.loads(line) for line in (run / "eval_curve.jsonl").read_text().splitlines()]
    assert [(c["step"], c["n"], c["full"]) for c in curve] == [(0, 5, False), (2, 5, False), (4, 5, False),
                                                                (6, 5, False), (6, 9, True)]
    # evals after warm-up count as their own accounting part (warm-up steps are excluded from shares)
    assert summary["eval_start"]["step"] == 0 and summary["eval_final"]["n"] == 9
    # train_elapsed_s is taken before each eval: never includes that eval's own time
    assert curve[0]["train_elapsed_s"] == 0.0 and curve[0]["t_eval"] > 0
    assert curve[3]["train_elapsed_s"] == curve[4]["train_elapsed_s"] == summary["train_time_s"]
    assert summary["global_batch_prompts"] == 2 and summary["time_accounting"]["parts_s"]["eval"] > 0
    assert summary["train_time_s"] > 0 and summary["eval_time_s"] > 0
    if HAVE_TB:
        assert any((run / "tb").iterdir())


def test_no_kl_runs_without_reference_model(tmp_path, monkeypatch):
    loaded = []
    monkeypatch.setattr(train_mod, "load_reference", lambda cfg, device: loaded.append(1))
    run, metrics, summary = run_main(tmp_path, monkeypatch, "grpo.kl_coef=0.0", "parallel.micro_batch_seqs=3",
                                     steps=3, name="nokl")
    cfg = json.loads((run / "config.json").read_text())
    assert loaded == [] and cfg["use_reference"] is False
    assert all("t_ref_logprobs" not in m and "kl_ref" not in m for m in metrics)
    assert all(m["kl_loss"] == 0.0 and math.isfinite(m["loss"]) for m in metrics)
    assert "approx_kl_old" in metrics[-1] and "entropy" in metrics[-1]
    assert math.isnan(summary["phase_time_s"]["ref_logprobs"])
    startup = json.loads((run / "startup_rank0.json").read_text())
    assert "reference_load" not in startup["stages_s"]


def test_global_batch_size_sets_per_gpu_batch(tmp_path, monkeypatch):
    run, metrics, summary = run_main(tmp_path, monkeypatch, "grpo.global_batch_size=4", steps=2, name="g4")
    cfg = json.loads((run / "config.json").read_text())
    assert cfg["config"]["grpo"]["batch_size"] == 4 and cfg["config"]["grpo"]["global_batch_size"] == 4
    assert summary["global_batch_prompts"] == 4 and [m["prompts_seen"] for m in metrics] == [4, 8]


def test_start_accuracy_only_from_step_zero(tmp_path, monkeypatch):
    import eval.periodic as periodic_mod
    monkeypatch.setattr(periodic_mod, "load_gsm8k", lambda limit: [(f"test {i}", "1") for i in range(6)])
    _, _, summary = run_main(tmp_path, monkeypatch, "eval.every=2", "eval.n_problems=4", "eval.batch_size=4",
                             "eval.at_start=false", "eval.final_full=false", steps=2, name="nostart")
    assert "eval_start" not in summary and summary["eval_final"]["step"] == 2


def test_stop_after_keeps_schedule_and_evals(tmp_path, monkeypatch):
    """run.stop_after=3 of a 6-step schedule: same LR as the first 3 steps of the full run, evals at
    0, 2 and 3 (no duplicate at the end), summary marks the early stop. Essential logging is lean."""
    import eval.periodic as periodic_mod
    from profiling.logger import ESSENTIAL_KEYS
    monkeypatch.setattr(periodic_mod, "load_gsm8k", lambda limit: [(f"test {i}", "1") for i in range(5)])
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    _, full, _ = run_main(tmp_path / "a", monkeypatch, steps=6, name="full6")
    run, metrics, summary = run_main(tmp_path / "b", monkeypatch, "run.stop_after=3", "eval.every=2",
                                     "eval.n_problems=5", "eval.final_full=false", "run.log=essential",
                                     "run.samples_every=0", "run.tensorboard=false", steps=6, name="stop3")
    assert [m["lr"] for m in metrics] == [m["lr"] for m in full[:3]]
    curve = [json.loads(line) for line in (run / "eval_curve.jsonl").read_text().splitlines()]
    assert [c["step"] for c in curve] == [0, 2, 3]
    assert summary["steps"] == 3 and summary["stopped_early_at"] == 3 and summary["prompts_seen"] == 6
    assert all(set(m) <= ESSENTIAL_KEYS for m in metrics)
    assert "peak_mem_by_phase_gb" in summary and (run / "samples.jsonl").read_text() == ""


def test_format_weight_zero_and_one_epoch(tmp_path, monkeypatch):
    """grpo.format_reward=0: reward is correctness only (format is still logged as compliance).
    ppo_epochs=1: the update is on-policy, so the ratio is 1 and the PPO clip never activates."""
    run, metrics, summary = run_main(tmp_path, monkeypatch, "grpo.format_reward=0.0", "grpo.ppo_epochs=1",
                                     "grpo.kl_coef=0.0", steps=3, name="nofmt")
    for m in metrics:
        assert abs(m["reward"] - 2.0 * m["correct"]) < 1e-6
        assert 0.0 <= m["format"] <= 1.0
        assert m["clip_frac"] == 0.0 and abs(m["ratio_mean"] - 1.0) < 1e-4
    assert summary["total_updates"] == 3


def test_decode_step_metrics(tmp_path, monkeypatch):
    """decode_steps_max = generated width (every row runs until the longest response ends);
    ms_per_decode_step * decode steps = rollout time; pad_efficiency = mean length / decode steps."""
    run, metrics, summary = run_main(tmp_path, monkeypatch, "run.log=essential", steps=3, name="dec")
    for m in metrics:
        assert 1 <= m["decode_steps_max"] <= 6                       # grpo.max_new_tokens=6 in run_main
        assert m["ms_per_decode_step"] * m["decode_steps_max"] / 1000 == pytest.approx(m["t_rollout"], rel=1e-6)
        assert m["pad_efficiency"] <= m["resp_len_mean"] / m["decode_steps_max"] + 1e-9
    assert summary["decode_steps"] > 0 and summary["ms_per_decode_step"] > 0


def test_memory_breakdown_end_to_end(tmp_path, monkeypatch, capsys):
    """The summary carries the exact persistent state (weights, AdamW state after step 1) and the
    per-phase memory dicts; analysis.memory_report reads the run directory."""
    from analysis.memory_report import main as memory_main
    run, metrics, summary = run_main(tmp_path, monkeypatch, steps=3, name="mem")
    st = summary["memory_static_gb"]
    assert st["weights"] > 0 and st["optimizer"] >= 2 * st["grads"] > 0 and st["ddp_buckets"] == 0.0
    assert set(summary["mem_base_by_phase_gb"]) >= {"rollout", "update"}
    assert "mem_reserved_update" in metrics[-1] and metrics[-1]["seq_len_max"] >= metrics[-1]["decode_steps_max"]
    memory_main([str(run)])
    assert "AdamW state" in capsys.readouterr().out


def test_reuse_epoch0_logprobs_end_to_end(tmp_path, monkeypatch):
    """O1 on a full CPU run: no old_logprobs phase anywhere, entropy still logged, summary and the
    time accounting still complete (the missing phase is NaN in phase_time_s, like ref_logprobs)."""
    run, metrics, summary = run_main(tmp_path, monkeypatch, "parallel.reuse_epoch0_logprobs=true",
                                     "grpo.kl_coef=0.0", "parallel.micro_batch_seqs=3", steps=3, name="o1")
    assert all("t_old_logprobs" not in m for m in metrics)
    assert all("entropy" in m and m["clip_frac"] == 0.0 for m in metrics)
    assert math.isnan(summary["phase_time_s"]["old_logprobs"])
    assert summary["time_accounting"]["residual_frac"] < 0.5
