"""Peak resident memory of a stage: this process and every descendant, sampled from ``/proc``.

The rebuild stages run in this process or in children (TetGen, MMG, whole-model stages); the sum
of their resident sets at each sample is what a memory cap sees. The peak is a lower bound of the
true peak (sampling interval, shared pages counted once per process)."""

from __future__ import annotations

import os
import threading
from pathlib import Path

PAGE_MB = os.sysconf("SC_PAGE_SIZE") / 2**20


def _tree_rss_mb(root):
    parents, rss = {}, {}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            stat = (entry / "stat").read_text()
            parents[int(entry.name)] = int(stat[stat.rindex(")") + 2 :].split()[1])
            rss[int(entry.name)] = int((entry / "statm").read_text().split()[1]) * PAGE_MB
        except (OSError, ValueError):
            continue
    family, grew = {root}, True
    while grew:
        grew = False
        for pid, parent in parents.items():
            if parent in family and pid not in family:
                family.add(pid)
                grew = True
    return sum(rss.get(pid, 0.0) for pid in family)


class PeakMemory:
    """``with PeakMemory() as peak: ...`` then ``peak.mb`` (peak summed resident set, MB)."""

    def __init__(self, interval_s=0.5):
        self.interval_s, self.mb = interval_s, 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._sample, daemon=True)

    def _sample(self):
        while not self._stop.is_set():
            self.mb = max(self.mb, _tree_rss_mb(os.getpid()))
            self._stop.wait(self.interval_s)

    def __enter__(self):
        self.mb = _tree_rss_mb(os.getpid())
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()
        self.mb = max(self.mb, _tree_rss_mb(os.getpid()))
