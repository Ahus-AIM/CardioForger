"""Optional NVTX labels only: no synchronization, timers or numerical changes.

Solvers either pass an explicit ``enabled`` flag (fluid replay) or rely on the
process-wide switch set by ``simulate --profile-nvtx``. When profiling is off a
region is one shared ``nullcontext``: no CUDA call, no allocation.
"""

from contextlib import nullcontext
from functools import wraps

import torch

_DISABLED = nullcontext()
_enabled = False


def set_enabled(value):
    """Process-wide NVTX switch for the coupled heart; returns the previous value."""
    global _enabled
    previous, _enabled = _enabled, bool(value)
    return previous


def enabled():
    return _enabled


def region(name, enabled=None):
    """NVTX range when ``enabled`` (or, if None, the process-wide switch) is true."""
    if enabled is None:
        enabled = _enabled
    return torch.cuda.nvtx.range(name) if enabled else _DISABLED


def annotate(name):
    """Label existing methods only when their owning solver enables profiling."""

    def decorate(method):
        @wraps(method)
        def wrapped(self, *args, **kwargs):
            with region(name, _enabled or getattr(self, "profile_ranges", False)):
                return method(self, *args, **kwargs)

        return wrapped

    return decorate
