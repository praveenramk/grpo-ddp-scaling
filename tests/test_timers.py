import time

import torch

from profiling.timers import PhaseTimer, StepTimer

CPU = torch.device("cpu")


def test_phase_timer_accumulates_and_cpu_memory_is_zero():
    times, mems = {}, {}
    for _ in range(2):
        with PhaseTimer("update", times, mems, CPU):
            time.sleep(0.01)
    with PhaseTimer("rollout", times, mems, CPU):
        pass
    assert times["update"] >= 0.02 and times["rollout"] < times["update"]
    assert mems == {"update": 0.0, "rollout": 0.0}


def test_phase_timer_records_on_exception():
    times, mems = {}, {}
    try:
        with PhaseTimer("x", times, mems, CPU):
            raise ValueError
    except ValueError:
        pass
    assert "x" in times


def test_step_timer():
    with StepTimer(CPU) as t:
        time.sleep(0.01)
    assert t.elapsed >= 0.01


def test_disabled_timer_records_nothing():
    times, mems = {}, {}
    with PhaseTimer("rollout", times, mems, CPU, enabled=False):
        time.sleep(0.001)
    assert times == {} and mems == {}


def test_sub_timer_has_no_memory_entry():
    times = {}
    with PhaseTimer("tokenize", times, None, CPU):
        pass
    assert "tokenize" in times
