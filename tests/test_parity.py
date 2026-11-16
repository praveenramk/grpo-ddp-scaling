import copy

from analysis.parity import compare, divergence_step

MATCH = "losses match while rollouts are identical"
LOOSE = "losses agree in sign and magnitude (within 2x; rollouts differ from step 0)"


def run(n=5, loss=0.05, t=10.0, gold="7", mem=16.0, reward=1.0, resp="r"):
    metrics = [{"loss": loss, "reward": reward, "skipped_updates": 0, "mem_peak": mem, "t_step": t,
                "t_rollout": 0.55 * t, "t_old_logprobs": 0.03 * t, "t_ref_logprobs": 0.02 * t,
                "t_reward": 0.001, "t_update": 0.36 * t} for _ in range(n)]
    samples = [{"step": i, "gold": f"{gold}{i}", "response": f"{resp}{i}"} for i in range(n)]
    return metrics, samples


def failed(checks):
    return [name for name, ok, _ in checks if not ok]


def test_identical_runs_pass():
    m, s = run()
    assert failed(compare(m, s, copy.deepcopy(m), copy.deepcopy(s))) == []


def test_divergence_after_identical_steps_passes():
    # the Nov 16 parity run: steps 0-3 identical, rollouts diverge at step 4
    m, s = run()
    m2, s2 = copy.deepcopy(m), copy.deepcopy(s)
    m2[4].update(reward=1.5, loss=-0.04)
    s2[4]["response"] = "other"
    assert divergence_step(m, s, m2, s2) == 4
    checks = compare(m, s, m2, s2)
    assert failed(checks) == []
    assert "diverge at step 4" in dict((c[0], c[2]) for c in checks)[MATCH]


def test_loss_mismatch_on_identical_rollouts_fails():
    m, s = run()
    m2, s2 = copy.deepcopy(m), copy.deepcopy(s)
    m2[1]["loss"] = 0.06              # same rollouts, different loss -> real porting bug
    assert failed(compare(m, s, m2, s2)) == [MATCH]


def test_response_difference_counts_as_divergence():
    m, s = run()
    m2, s2 = copy.deepcopy(m), copy.deepcopy(s)
    s2[2]["response"] = "x"
    assert divergence_step(m, s, m2, s2) == 2


def test_loose_check_when_rollouts_differ_from_start():
    m, s = run()
    m2, s2 = run(loss=0.08, t=10.5, mem=16.5, reward=0.5)
    m2[0]["t_step"] = 100.0      # step 0 (warm-up) is excluded from timing checks
    assert failed(compare(m, s, m2, s2)) == []
    m3, s3 = run(reward=0.5)
    m3[2]["loss"] = -0.05
    assert failed(compare(m, s, m3, s3)) == [LOOSE]


def test_timing_data_order_and_memory_fail():
    m, s = run()
    m2, s2 = run(t=12.0, gold="8", mem=20.0)
    f = failed(compare(m, s, m2, s2))
    assert "same data order (gold answer per step)" in f
    assert "t_step within 10%" in f and "t_update within 10%" in f
    assert "peak memory within 10%" in f
