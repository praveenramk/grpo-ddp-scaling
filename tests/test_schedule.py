import pytest

from train.schedule import get_lr

LR, MIN_LR, WF, N = 1e-5, 1e-6, 0.1, 30


def lrs(n=N):
    return [get_lr(s, n, LR, MIN_LR, WF) for s in range(n)]


def test_warmup_linear_and_peak():
    v = lrs()
    warmup = int(WF * N)  # 3
    assert v[:warmup] == pytest.approx([LR * (i + 1) / warmup for i in range(warmup)])
    assert v[warmup - 1] == pytest.approx(LR)
    assert max(v) == pytest.approx(LR)


def test_monotone_decay_to_min():
    v = lrs()
    decay = v[int(WF * N) - 1:]
    assert all(a >= b for a, b in zip(decay, decay[1:]))
    assert v[-1] >= MIN_LR and v[-1] - MIN_LR < 0.02 * (LR - MIN_LR)
    assert get_lr(N, N, LR, MIN_LR, WF) == pytest.approx(MIN_LR)


def test_short_runs_have_at_least_one_warmup_step():
    assert get_lr(0, 5, LR, MIN_LR, WF) == pytest.approx(LR)   # warmup = max(1, 0) = 1
