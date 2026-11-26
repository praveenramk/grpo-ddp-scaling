import json

import pytest
import torch

from analysis.memory_report import build_report, format_report, main
from profiling.memory import model_memory_gb, transient_estimates_gb
from profiling.timers import PhaseTimer


def test_model_memory_exact_after_first_step():
    m = torch.nn.Sequential(torch.nn.Linear(100, 50), torch.nn.Linear(50, 10))
    ref = torch.nn.Linear(100, 50).half()
    for p in ref.parameters():
        p.requires_grad = False
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    m(torch.randn(4, 100)).sum().backward()
    opt.step()
    n = sum(p.numel() for p in m.parameters())                      # 5060 fp32 params
    st = model_memory_gb(m, opt, ref, ddp=True)
    assert st["weights"] == pytest.approx(n * 4 / 1e9)
    assert st["grads"] == pytest.approx(n * 4 / 1e9)
    # AdamW: exp_avg + exp_avg_sq per parameter (fp32) + a scalar step counter per parameter tensor
    assert st["optimizer"] >= 2 * n * 4 / 1e9 and st["optimizer"] < 2 * n * 4 / 1e9 + 1e-6
    assert st["reference"] == pytest.approx(5050 * 2 / 1e9)
    assert st["ddp_buckets"] == st["grads"]
    assert st["persistent"] == pytest.approx(st["weights"] + st["optimizer"] + st["reference"] + st["ddp_buckets"])


def test_transient_estimates_formula():
    arch = {"vocab_size": 1000, "num_hidden_layers": 2, "num_key_value_heads": 2, "head_dim": 8, "hidden_size": 32}
    e = transient_estimates_gb(arch, n_params=10_000, rows=4, micro=2, seq_len=10, fp16=True)
    assert e["kv_cache"] == pytest.approx(4 * 10 * 2 * 2 * 2 * 8 * 2 / 1e9)
    assert e["logits_nograd"] == pytest.approx((2 * 10 * 1000 * 2 + 2 * 2 * 10 * 1000 * 4) / 1e9)  # chunk > seq_len
    assert e["logits_update"] == pytest.approx(2 * 10 * 1000 * 10 / 1e9)
    e32 = transient_estimates_gb(arch, 10_000, 4, 2, 10, fp16=False)
    assert e32["logits_update"] == pytest.approx(2 * 10 * 1000 * 8 / 1e9)
    assert e["autocast_weights"] == pytest.approx(10_000 * 2 / 1e9)
    assert transient_estimates_gb(arch, 10_000, 4, 2, 10, fp16=False)["autocast_weights"] == 0.0


def test_phase_timer_records_base_and_reserved_on_cpu():
    times, mems, bases, res = {}, {}, {}, {}
    with PhaseTimer("update", times, mems, torch.device("cpu"), bases=bases, reserved=res):
        pass
    assert bases == {"update": 0.0} and res == {"update": 0.0} and "update" in times


def _summary():
    return {"memory_static_gb": {"weights": 1.98, "grads": 1.98, "optimizer": 3.95, "reference": 0.0,
                                 "ddp_buckets": 0.0, "persistent": 5.93},
            "model_arch": {"vocab_size": 151936, "num_hidden_layers": 24, "num_key_value_heads": 2,
                           "head_dim": 64, "hidden_size": 896},
            "peak_mem_by_phase_gb": {"prep": 6.0, "rollout": 8.2, "old_logprobs": 7.8, "ref_logprobs": 0.0,
                                     "reward": 6.0, "update": 18.3},
            "mem_base_by_phase_gb": {"prep": 5.95, "rollout": 5.96, "old_logprobs": 6.0, "reward": 6.0,
                                     "update": 6.0},
            "mem_reserved_by_phase_gb": {"rollout": 9.0, "update": 21.0},
            "seq_len": 400.0, "gpu_mem_gb": 34.1, "micro_batch_seqs": 4}


def test_build_report_explains_update_transient():
    cfg = {"config": {"grpo": {"batch_size": 12, "K": 4}, "precision": {"mode": "fp16"}}, "n_params": 494_000_000}
    rep = build_report(_summary(), cfg)
    up = rep["phases"]["update"]
    assert up["transient"] == pytest.approx(12.3)
    assert up["parts"]["gradients (exact)"] == 1.98
    assert up["other"] == pytest.approx(12.3 - sum(up["parts"].values()))
    assert "ref_logprobs" not in rep["phases"]                     # absent at kl_coef = 0
    text = format_report(rep)
    assert "AdamW state" in text and "KV cache" in text and "cached but unused 2.7 GB" in text


def test_report_handles_old_runs_and_cli(tmp_path, capsys):
    run = tmp_path / "old"
    run.mkdir()
    (run / "summary.json").write_text(json.dumps({"peak_mem_by_phase_gb": {"update": 18.3}, "gpu_mem_gb": 34.1}))
    main([str(run)])
    out = capsys.readouterr().out
    assert "predates the memory breakdown" in out and (run / "memory_report.json").exists()
    with pytest.raises(SystemExit):
        main([str(tmp_path / "missing")])
