"""Reversible CPU allocation policy for canonical imaging preparation/acquisition."""

from contextlib import contextmanager
from pathlib import Path
from threading import RLock, Thread

import numpy as np

_LOCK = RLock()
_ACTIVE = 0
_PREVIOUS = None
_PREFETCHED = False


def prefetch_cuda_kernels():
    """Start asynchronous readahead of the torch CUDA kernel library, once per process.

    CUDA loads kernels lazily from this ~1 GB library on first launch. When its pages
    are not resident, each first launch demand-faults scattered pages (measured up to
    about 2 s for one operator), serialized on the preparation path. One sequential
    background read (a readahead hint is ignored for this file) overlaps that with
    record I/O. Page cache only: no computation, library selection or CUDA policy changes.
    """
    global _PREFETCHED
    with _LOCK:
        if _PREFETCHED:
            return
        _PREFETCHED = True
    import torch

    path = Path(torch.__file__).parent / "lib" / "libtorch_cuda.so"
    if not path.is_file():
        return

    def read():
        buffer = memoryview(bytearray(1 << 23))
        try:
            with open(path, "rb", buffering=0) as stream:
                while stream.readinto(buffer):
                    pass
        except OSError:
            pass

    Thread(target=read, name="prefetch-cuda-kernels", daemon=True).start()


@contextmanager
def fast_numpy_allocations():
    """Avoid measured huge-page compaction stalls without changing array values.

    This is process-local NumPy allocation advice, including when NumPy was
    imported before imaging. Nested/concurrent scopes keep advice disabled until
    the final imaging scope exits, then restore the caller's original setting.
    No numerical library dispatch, dtype, CUDA policy or other process changes.
    """
    global _ACTIVE, _PREVIOUS
    with _LOCK:
        if _ACTIVE == 0:
            _PREVIOUS = np._core.multiarray._set_madvise_hugepage(False)
        _ACTIVE += 1
    try:
        yield
    finally:
        with _LOCK:
            _ACTIVE -= 1
            if _ACTIVE == 0:
                np._core.multiarray._set_madvise_hugepage(_PREVIOUS)
                _PREVIOUS = None


def contains_scanner_jobs(document):
    """Inspect valid-looking CT/MR/US declarations without changing validation errors."""
    jobs = document.get("jobs", ()) if isinstance(document, dict) else ()
    return isinstance(jobs, list) and any(
        isinstance(job, dict) and job.get("modality") in ("ct", "mr", "us") for job in jobs
    )
