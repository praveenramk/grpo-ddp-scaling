import json
import math

import pytest

from profiling.logger import RunLogger, async_ceiling, step_line, summarize, verdicts

PHASES = ["prep", "rollout", "old_logprobs", "ref_logprobs", "reward", "update", "other"]


def rec(step, t_step=10.0, reward=1.0, fmt=0.5, loss=0.1, skipped=0, mem=16.0, scale=1024.0):
    r = {"step": step, "t_step": t_step, "t_data": 0.01, "reward": reward, "format": fmt, "correct": 0.25,
         "zero_adv_frac": 0.5, "loss": loss, "grad_norm": 0.3, "skipped_updates": skipped,
         "resp_len_mean": 100.0, "truncated_frac": 0.1, "pad_efficiency": 0.6, "rollout_tok_per_s": 300.0,
         "train_tok_per_s": 6000.0, "rollout_imbalance": 1.0, "mem_peak": mem, "scale": scale, "lr": 1e-5}
    for p in PHASES:
        r[f"t_{p}"] = t_step / len(PHASES)
        r[f"mem_{p}"] = mem if p == "update" else mem / 2
    return r


def test_summary_skips_warmup_and_fractions():
    recs = [rec(0, t_step=100.0), rec(1, t_step=100.0)] + [rec(i) for i in range(2, 10)]
    s = summarize(recs, "x", summary_skip=2, ppo_epochs=4, gpu_mem_gb=32.0)
    assert s["step_time_s"] == pytest.approx(10.0)
    assert s["summary_excludes_first_steps"] == 2
    assert sum(s["phase_frac"].values()) == pytest.approx(1.0)
    assert s["total_updates"] == 40
    assert s["peak_mem_by_phase_gb"]["update"] == 16.0
    assert "other" not in s["peak_mem_by_phase_gb"]


def test_summary_with_too_few_steps_uses_all():
    s = summarize([rec(0, t_step=4.0), rec(1, t_step=6.0)], "x", 2, 4, 32.0)
    assert s["summary_excludes_first_steps"] == 0 and s["step_time_s"] == 5.0


def test_first5_last5_and_nan_safe():
    recs = [rec(i, fmt=0.2) for i in range(5)] + [rec(i, fmt=0.8) for i in range(5, 10)]
    recs[3]["reward"] = float("nan")
    s = summarize(recs, "x", 2, 4, 32.0)
    assert s["format_first5"] == pytest.approx(0.2) and s["format_last5"] == pytest.approx(0.8)
    assert math.isfinite(s["reward_first5"])


def test_verdicts():
    good = summarize([rec(i) for i in range(10)], "x", 2, 4, 32.0)
    assert all(ok for ok, _ in verdicts(good, fp16=True))
    bad_recs = [rec(i, skipped=1, mem=30.0, loss=float("nan") if i == 4 else 0.1,
                    fmt=0.9 if i < 5 else 0.1) for i in range(10)]
    bad = summarize(bad_recs, "x", 2, 4, 32.0)
    assert [ok for ok, _ in verdicts(bad, fp16=True)] == [False, False, False, False]


def test_run_logger_files(tmp_path):
    log = RunLogger(str(tmp_path / "run"), master=True)
    log.write_config("run", {"grpo": {"K": 4}}, {"data_source": "s", "n_problems": 3})
    log.log_metrics({"a": 1})
    log.log_metrics({"a": 2})
    log.write_summary({"ok": True})
    log.drain()                                   # per-step files are written by the background writer
    cfg = json.loads((tmp_path / "run" / "config.json").read_text())
    assert cfg["config"]["grpo"]["K"] == 4 and cfg["data_source"] == "s" and cfg["n_problems"] == 3
    assert len((tmp_path / "run" / "metrics.jsonl").read_text().splitlines()) == 2
    assert (tmp_path / "run" / "samples.jsonl").exists()
    log.close()
    RunLogger(str(tmp_path / "other"), master=False).log_metrics({"a": 1})
    assert not (tmp_path / "other").exists()


def test_step_line_formats():
    line = step_line(rec(0), 30)
    assert line.startswith("step   1/30") and "roll" in line and "GB" in line


def test_async_ceiling_in_summary():
    s = summarize([rec(i) for i in range(10)], "x", 2, 4, 32.0)
    t_roll = 10.0 / len(PHASES)                      # rollout is the smaller part here
    assert s["async_ceiling"] == pytest.approx(10.0 / (10.0 - t_roll))


def test_async_ceiling_cases():
    assert async_ceiling(11.6, 6.4) == pytest.approx(11.6 / 6.4)   # rollout dominates
    assert async_ceiling(10.0, 5.0) == pytest.approx(2.0)          # perfect halves: best case
    assert math.isnan(async_ceiling(10.0, 0.0))
    assert math.isnan(async_ceiling(float("nan"), 3.0))
    recs = [rec(i) for i in range(3)]
    for r in recs:
        del r["t_rollout"]
    assert math.isnan(summarize(recs, "x", 0, 4, 32.0)["async_ceiling"])


def test_time_accounting_shares_and_residual():
    acc = [{"t_data": 0.1, "t_step": 9.7, "t_log": 0.05, "t_ckpt": 0.0, "t_iter": 10.0}] * 4
    s = summarize([rec(i) for i in range(4)], "x", 2, 4, 32.0, accounting=acc)
    a = s["time_accounting"]
    assert a["iteration_s"] == pytest.approx(10.0)
    assert a["shares"]["step"] == pytest.approx(0.97)
    assert a["residual_frac"] == pytest.approx(0.015)
    assert verdicts(s, fp16=True)[-1][0] is True                 # 1.5% < 2%
    bad = [dict(r, t_iter=11.0) for r in acc]
    assert verdicts(summarize([rec(i) for i in range(4)], "x", 2, 4, 32.0, accounting=bad), True)[-1][0] is False
    prof = dict(summarize([rec(i) for i in range(4)], "x", 2, 4, 32.0, accounting=bad), profiling_level="full")
    ok, text = verdicts(prof, True)[-1]
    assert ok and "expected at profiling.level=full" in text        # the profiler runs between steps


def test_minimal_records_summarize_without_phase_keys():
    recs = [{k: v for k, v in rec(i).items() if not k.startswith("mem_") and
             (not k.startswith("t_") or k in ("t_step", "t_data"))} for i in range(4)]
    s = summarize(recs, "x", 2, 4, 32.0)
    assert math.isnan(s["peak_mem_gb"]) and math.isnan(s["async_ceiling"])
    assert s["step_time_s"] == 10.0 and s["data_wait_frac"] == pytest.approx(0.01 / 10.01)
    assert verdicts(s, fp16=True)[2][0] is True                  # memory check skipped, not failed
    assert "roll" not in step_line(dict(recs[0], step=0, scale=1.0), 30)


def test_tb_tags():
    from profiling.logger import tb_tag
    assert tb_tag("reward_std_in_group") == "reward/reward_std_in_group"
    assert tb_tag("adv_pos_frac") == "advantage/adv_pos_frac"
    assert tb_tag("entropy") == "policy/entropy" and tb_tag("clip_frac") == "policy/clip_frac"
    assert tb_tag("prompt_len_mean") == "lengths/prompt_len_mean"
    assert tb_tag("t_rollout") == "time/t_rollout" and tb_tag("train_elapsed_s") == "time/train_elapsed_s"
    assert tb_tag("mem_update") == "memory/mem_update" and tb_tag("cpu_util_main") == "system/cpu_util_main"


def test_run_logger_tensorboard_and_eval_curve(tmp_path):
    pytest.importorskip("tensorboard")
    log = RunLogger(str(tmp_path / "run"), master=True, tensorboard=True)
    log.log_metrics(dict(rec(0), entropy=1.5, flag=True, name="x"))
    log.log_eval({"step": 0, "prompts_seen": 0, "train_elapsed_s": 0.0, "t_eval": 3.0, "full": False,
                  "accuracy": 0.15, "exact_match": 0.13, "format": 0.5, "truncated": 0.1, "n": 200,
                  "accuracy_ci95": [0.1, 0.2]})
    log.close()
    run = tmp_path / "run"
    assert any((run / "tb").iterdir())
    curve = [json.loads(line) for line in (run / "eval_curve.jsonl").read_text().splitlines()]
    assert curve[0]["accuracy"] == 0.15 and log.evals[0]["n"] == 200


def _read_events(run):
    from tensorboard.backend.event_processing.event_file_loader import RawEventFileLoader
    from tensorboard.compat.proto.event_pb2 import Event
    files = list((run / "tb").glob("events.out.tfevents.*"))
    assert len(files) == 1
    return [Event.FromString(r) for r in RawEventFileLoader(str(files[0])).Load()]


def test_tensorboard_one_record_per_step_and_readable(tmp_path):
    """The writer must not reopen the file per scalar (that cost ~89 s/step on Explorer's network
    filesystem): one file, one event record per logged step, values readable by TensorBoard."""
    pytest.importorskip("tensorboard")
    run = tmp_path / "run"
    log = RunLogger(str(run), master=True, tensorboard=True)
    for step in range(5):
        log.log_metrics({"step": step, **{f"reward_{i}": float(step + i) for i in range(100)},
                         "loss": float("nan"), "flag": True})
    log.log_eval({"step": 5, "train_elapsed_s": 12.7, "t_eval": 3.0, "full": True, "accuracy": 0.25,
                  "exact_match": 0.2, "format": 0.9, "truncated": 0.0})
    log.close()
    events = _read_events(run)
    assert events[0].file_version == "brain.Event:2"
    scalar_events = [e for e in events if e.HasField("summary")]
    assert len(scalar_events) == 5 + 2                               # 5 steps + 2 eval records
    last = scalar_events[4]
    vals = {v.tag: v.simple_value for v in last.summary.value}
    assert last.step == 5 and vals["reward/reward_7"] == 11.0 and len(vals) == 100   # NaN and bools dropped
    acc = {v.tag: (e.step, v.simple_value) for e in scalar_events[5:] for v in e.summary.value}
    assert acc["eval/accuracy_full"] == (5, 0.25)
    assert acc["eval/accuracy_vs_train_seconds_full"] == (12, 0.25)


# ---- background writer, essential logging (B1.14) ----

def test_async_writer_order_single_open_and_close(tmp_path, monkeypatch, capsys):
    import builtins
    from profiling.async_writer import AsyncWriter
    opens = []
    real_open = builtins.open
    monkeypatch.setattr(builtins, "open", lambda p, *a, **k: (opens.append(str(p)), real_open(p, *a, **k))[1])
    w = AsyncWriter(flush_secs=60)
    path = str(tmp_path / "m.jsonl")
    for i in range(200):
        w.write(path, f"{i}\n")
        w.console(f"line {i}")
    w.drain()
    assert (tmp_path / "m.jsonl").read_text().splitlines() == [str(i) for i in range(200)]
    w.write(path, "last\n")
    w.close()
    w.close()                                                     # idempotent
    assert (tmp_path / "m.jsonl").read_text().splitlines()[-1] == "last"
    assert opens.count(path) == 1                                 # opened once, never reopened
    out = capsys.readouterr().out.splitlines()
    assert out == [f"line {i}" for i in range(200)]


def test_async_writer_reraises_errors(tmp_path):
    from profiling.async_writer import AsyncWriter
    w = AsyncWriter()
    w.call(lambda: 1 / 0)
    with pytest.raises(RuntimeError):
        w.drain()
    w.close()


def test_essential_logging_filters_metrics_and_samples(tmp_path):
    from profiling.logger import ESSENTIAL_KEYS
    run = tmp_path / "run"
    log = RunLogger(str(run), master=True, log="essential", samples_every=0)
    full = dict(rec(0), adv_std=0.3, ratio_max=1.4, prompt_len_mean=120.0, cpu_util_main=50.0, mem_update=17.0)
    log.log_metrics(full)
    log.log_sample({"text": "x"}, step=0)
    log.close()
    written = json.loads((run / "metrics.jsonl").read_text())
    assert set(written) <= ESSENTIAL_KEYS and {"loss", "reward", "t_step", "step"} <= set(written)
    assert "adv_std" not in written and "cpu_util_main" not in written and "mem_update" not in written
    assert (run / "samples.jsonl").read_text() == ""
    assert not (run / "tb").exists()


def test_samples_every_n_steps(tmp_path):
    run = tmp_path / "run"
    log = RunLogger(str(run), master=True, samples_every=3)
    for step in range(7):
        log.log_sample({"step": step}, step=step)
    log.close()
    assert [json.loads(x)["step"] for x in (run / "samples.jsonl").read_text().splitlines()] == [0, 3, 6]


def test_step_line_lean():
    line = step_line(dict(rec(0), entropy=1.3, approx_kl_old=0.05, clip_frac=0.2, mem_peak=17.3), 1000, lean=True)
    assert line.startswith("step    1/1000 | reward") and "loss" in line and "ent 1.30 kl_old 0.0500" in line
    assert "roll tok/s" not in line and "zero-adv" not in line and "peak 17.3 GB" in line
