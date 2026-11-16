import pytest

from analysis.overhead import overhead


def test_overhead_relative_to_minimal():
    m = {"step_time_s": 10.0, "time_accounting": {"iteration_s": 10.2}}
    s = {"step_time_s": 10.05, "time_accounting": {"iteration_s": 10.302}}
    o = overhead(m, s)
    assert o["step_overhead"] == pytest.approx(0.005)
    assert o["iteration_overhead"] == pytest.approx(0.01)
    assert "iteration_overhead" not in overhead({"step_time_s": 1.0}, {"step_time_s": 1.1})
