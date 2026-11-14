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
