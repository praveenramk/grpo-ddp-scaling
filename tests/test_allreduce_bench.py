"""bench/allreduce_bench.py: bandwidth formula, and a 2-process gloo run end to end."""
import json

import pytest

from bench.allreduce_bench import bandwidths
from tests._dist import run_world


def test_bandwidths():
    algbw, busbw = bandwidths(2 * 10**9, 1.0, 2)
    assert algbw == pytest.approx(2.0)
    assert busbw == pytest.approx(2.0)          # 2(n-1)/n = 1 at n = 2
    assert bandwidths(10**9, 0.5, 4)[1] == pytest.approx(2.0 * 1.5)


def _run(rank, world, out):
    from bench.allreduce_bench import main
    rows = main(["--sizes-mb", "0.25", "1", "--dtypes", "float32", "--warmup", "1", "--iters", "2",
                 "--out", out])
    return rows


def test_bench_runs_on_gloo(tmp_path):
    out = str(tmp_path / "ar.json")
    results = run_world(_run, 2, tmp_path, out)
    rows = json.load(open(out))["rows"]
    assert [r["size_mb"] for r in rows] == [0.25, 1]
    assert all(r["ms"] > 0 and r["busbw_gbps"] > 0 for r in rows)
    assert len(results[1]) == 2
