import subprocess
import sys

import pytest

psutil = pytest.importorskip("psutil")

from profiling.resources import ResourceSampler


def test_sample_keys_and_values():
    s = ResourceSampler()
    sum(i * i for i in range(200_000))          # burn a little CPU between samples
    m = s.sample()
    assert set(m) == {"cpu_util_main", "cpu_util_workers", "n_workers", "host_rss_gb_max"}
    assert m["cpu_util_main"] >= 0 and m["host_rss_gb_max"] > 0 and m["n_workers"] >= 0


def test_child_processes_are_counted():
    s = ResourceSampler()
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(5)"])
    try:
        s.sample()                               # first sight of the child primes its counter
        m = s.sample()
        assert m["n_workers"] >= 1
    finally:
        child.kill()
        child.wait()
