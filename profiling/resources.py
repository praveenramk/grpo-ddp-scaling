"""Host resources per step (psutil): CPU utilization of the training process and its DataLoader
workers, and host memory (RSS). Sampled once per step, outside the timed regions, on every rank.

cpu_percent is measured since the previous call, so one call per step gives the average over that
iteration. 100 = one full core. Worker processes are tracked by pid so their counters persist
(the DataLoader uses persistent_workers, so workers live for the whole run).
"""
from __future__ import annotations

import os

try:
    import psutil
except ImportError:  # psutil is in requirements.txt; degrade gracefully if an env lacks it
    psutil = None


class ResourceSampler:
    """psutil sampler for this process and its DataLoader workers; one sample() per step."""

    def __init__(self):
        self.enabled = psutil is not None
        if not self.enabled:
            return
        self.proc = psutil.Process(os.getpid())
        self.proc.cpu_percent(None)  # prime: the first call always returns 0
        self.children: dict[int, "psutil.Process"] = {}

    def _children(self):
        alive = {}
        for c in self.proc.children(recursive=True):
            known = self.children.get(c.pid)
            if known is None:
                try:
                    c.cpu_percent(None)  # prime new workers; they report from the next sample
                except psutil.Error:
                    continue
                known = c
            alive[c.pid] = known
        self.children = alive
        return alive.values()

    def sample(self) -> dict:
        """{cpu_util_main, cpu_util_workers, n_workers, host_rss_gb_max}; {} without psutil."""
        if not self.enabled:
            return {}
        cpu_main = self.proc.cpu_percent(None)
        rss = self.proc.memory_info().rss
        cpu_workers, n = 0.0, 0
        for c in self._children():
            try:
                cpu_workers += c.cpu_percent(None)
                rss += c.memory_info().rss
                n += 1
            except psutil.Error:  # worker exited between listing and sampling
                pass
        return {"cpu_util_main": cpu_main, "cpu_util_workers": cpu_workers, "n_workers": float(n),
                "host_rss_gb_max": rss / 1e9}
