import copy

from analysis.parity import compare


def run(n=5, loss=0.05, t=10.0, gold="7", mem=16.0):
    metrics = [{"loss": loss, "reward": 1.0, "skipped_updates": 0, "mem_peak": mem, "t_step": t,
                "t_rollout": 0.55 * t, "t_old_logprobs": 0.03 * t, "t_ref_logprobs": 0.02 * t,
                "t_reward": 0.001, "t_update": 0.36 * t} for _ in range(n)]
    samples = [{"step": i, "gold": f"{gold}{i}"} for i in range(n)]
    return metrics, samples


def failed(checks):
    return [name for name, ok, _ in checks if not ok]


def test_identical_runs_pass():
    m, s = run()
    assert failed(compare(m, s, copy.deepcopy(m), copy.deepcopy(s))) == []


def test_small_differences_pass():
    m, s = run()
    m2, s2 = run(loss=0.08, t=10.5, mem=16.5)
    m2[0]["t_step"] = 100.0      # step 0 (warm-up) is excluded from timing checks
    assert failed(compare(m, s, m2, s2)) == []


def test_sign_flip_and_magnitude_fail():
    m, s = run()
    m2, s2 = run()
    m2[2]["loss"] = -0.05
    m2[3]["loss"] = 0.5
    assert failed(compare(m, s, m2, s2)) == ["losses agree in sign and magnitude (within 2x)"]


def test_zero_loss_steps_are_skipped_unless_one_sided():
    m, s = run(loss=0.0)
    m2, s2 = run(loss=0.00005)
    assert failed(compare(m, s, m2, s2)) == []
    m3, s3 = run(loss=0.05)
    assert "losses agree in sign and magnitude (within 2x)" in failed(compare(m, s, m3, s3))


def test_timing_data_order_and_memory_fail():
    m, s = run()
    m2, s2 = run(t=12.0, gold="8", mem=20.0)
    f = failed(compare(m, s, m2, s2))
    assert "same data order (gold answer per step)" in f
    assert "t_step within 10%" in f and "t_update within 10%" in f
    assert "peak memory within 10%" in f
