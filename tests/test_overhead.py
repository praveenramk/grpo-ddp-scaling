import math

import pytest

from analysis.overhead import overhead, paired_overhead


def test_overhead_relative_to_minimal():
    m = {"step_time_s": 10.0, "time_accounting": {"iteration_s": 10.2}}
    s = {"step_time_s": 10.05, "time_accounting": {"iteration_s": 10.302}}
    o = overhead(m, s)
    assert o["step_overhead"] == pytest.approx(0.005)
    assert o["iteration_overhead"] == pytest.approx(0.01)
    assert "iteration_overhead" not in overhead({"step_time_s": 1.0}, {"step_time_s": 1.1})


def rec(t, length=256, toks=1024, train=4000):
    return {"t_step": t, "resp_len_max": length, "rollout_tokens": toks, "train_tokens": train}


def test_paired_uses_only_steps_with_identical_work():
    # warm-up (2 steps), then: matched, matched, unmatched (different length) -- the unmatched step
    # is much slower in the minimal run and would make the unpaired overhead look negative
    minimal = [rec(20), rec(20), rec(7.0), rec(7.0), rec(9.0, length=256, toks=1024)]
    standard = [rec(20), rec(20), rec(7.07), rec(7.07), rec(5.0, length=143, toks=500)]
    p = paired_overhead(minimal, standard, skip=2)
    assert p["matched_steps"] == 2
    assert p["paired_overhead"] == pytest.approx(0.01)


def test_paired_without_matches():
    p = paired_overhead([rec(1), rec(1), rec(7.0)], [rec(1), rec(1), rec(7.0, length=10)], skip=2)
    assert p["matched_steps"] == 0 and math.isnan(p["paired_overhead"])
