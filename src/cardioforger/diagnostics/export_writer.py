"""Bounded background compression of immutable, already accepted CPU frame snapshots.

No worker reads a device tensor or live simulation state. Checkpoint publication
and successful simulation completion must first drain this writer.
"""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np


class FrameWriter:
    """One compression worker, at most two outstanding snapshots including work in flight."""

    def __init__(self):
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cardiac-frame")
        self._pending = deque()
        self._error = None
        self._closed = False

    def _finish_one(self):
        future = self._pending.popleft()
        try:
            future.result()
        except Exception as error:
            if self._error is None:
                self._error = error

    def submit(self, path, **arrays):
        """Snapshot CPU arrays before returning; block before a third outstanding frame."""
        if self._closed:
            raise RuntimeError("Frame writer is closed")
        while self._pending and self._pending[0].done():
            self._finish_one()
        if len(self._pending) >= 2:
            self._finish_one()
        if self._error is not None:
            raise self._error
        snapshot = {key: np.asarray(value).copy(order="K") for key, value in arrays.items()}
        self._pending.append(self._executor.submit(np.savez_compressed, Path(path), **snapshot))

    def drain(self):
        """Complete every submitted write, then propagate the first compression/I/O error."""
        while self._pending:
            self._finish_one()
        if self._error is not None:
            raise self._error

    def __enter__(self):
        return self

    def __exit__(self, kind, error, traceback):
        try:
            self.drain()
        except Exception as write_error:
            if error is None:
                raise
            error.add_note(f"Accepted frame write also failed: {write_error!r}")
        finally:
            self._closed = True
            self._executor.shutdown(wait=True)
        return False


def export_diagnostic_frame(output, heart, state, circulation=False, *, writer=None):
    """Write a raw state diagnostic; this is not a simulation beat record."""
    import numpy as np

    from cardioforger.cli import frame_arrays

    if getattr(heart, "mechanical_dt_seconds", 0.001) == 0.001:
        path = output / f"frame-{round(state.time_s * 1000):06d}.npz"
    else:
        path = output / f"frame-us-{round(state.time_s * 1e6):09d}.npz"
    write = np.savez_compressed if writer is None else writer.submit
    write(path, time_s=state.time_s, **frame_arrays(heart, state, circulation))
