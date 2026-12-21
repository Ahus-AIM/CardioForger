"""First-use CUDA graph captures wait for this process's concurrent CUDA workers.

While a stream capture is open in the default (global) mode, CUDA refuses almost every call
another thread makes (``cudaErrorStreamCaptureUnsupported``: an allocation, a host copy, a
synchronization) and invalidates the capture (``cudaErrorStreamCaptureInvalidated``, 901 from
``cudaStreamEndCapture``). A device synchronization on another thread, which
``torch.cuda.graph`` itself issues on entry, invalidates a thread-local capture as well.

The heart stage runs two CPU workers beside the main thread: the speculative electrical
interval (``coupling.ep_pipeline``) and the overlapped shell valves
(``coupling.shell_overlap``). Each registers its running future here, and every first-use
capture calls ``quiesce`` first. The workers are started by the main thread only, once per
step, so after the wait no other thread issues CUDA calls until the capture has ended. A
capture made by a worker itself never waits (the main thread may be waiting for that worker).

Captured kernels and their order do not change; only the host-side start of a capture moves
behind the end of the worker's interval, on the few steps that capture a graph.
"""

import contextlib
import json
import threading
import time
from concurrent.futures import wait

_sources = {}
_local = threading.local()
waits = 0


def register(owner, active_future):
    """``active_future()`` returns the worker's running future, or None when it is idle."""
    _sources[id(owner)] = active_future


def unregister(owner):
    _sources.pop(id(owner), None)


@contextlib.contextmanager
def worker():
    """Marks the calling thread as a registered worker for the duration of its task."""
    _local.worker = True
    try:
        yield
    finally:
        _local.worker = False


def quiesce(site):
    """Block until no registered worker runs; returns the seconds waited (0.0 if none ran).

    A worker's own failure stays with its owner, which reports it when it joins the worker.
    """
    global waits
    if getattr(_local, "worker", False):
        return 0.0
    pending = [
        future
        for future in (active() for active in list(_sources.values()))
        if future is not None and not future.done()
    ]
    if not pending:
        return 0.0
    started = time.perf_counter()
    wait(pending)
    seconds = time.perf_counter() - started
    waits += 1
    print(
        json.dumps({"graph_capture_waited_for_worker": {"site": site, "seconds": seconds}}),
        flush=True,
    )
    return seconds
