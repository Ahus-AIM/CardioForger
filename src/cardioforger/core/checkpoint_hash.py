"""Overlap a complete checkpoint digest with setup without caching input bytes."""

import hashlib
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path


def _identity(stat):
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _digest(path):
    with path.open("rb") as stream:
        before = _identity(os.fstat(stream.fileno()))
        value = hashlib.file_digest(stream, "sha256").hexdigest()
        after = _identity(os.fstat(stream.fileno()))
    if before != after or after != _identity(path.stat()):
        raise ValueError("Checkpoint changed while computing its digest")
    return value, after


class CheckpointDigest:
    """One owned read; the caller still joins and validates it before restoring.

    This is not a persistent cache or a caller-supplied hash. Every invocation
    reads all checkpoint bytes. File replacement and modification invalidate it.
    """

    def __init__(self, path):
        self.path = Path(path).resolve()
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="checkpoint-sha")
        self.future = self.executor.submit(_digest, self.path)

    def validate(self, path):
        if Path(path).resolve() != self.path:
            raise ValueError("Checkpoint digest belongs to a different path")
        value, identity = self.future.result()
        self.close()
        if _identity(self.path.stat()) != identity:
            raise ValueError("Checkpoint changed after computing its digest")
        return value

    def close(self):
        if self.executor is not None:
            self.executor.shutdown(wait=True, cancel_futures=True)
            self.executor = None


@contextmanager
def background_checkpoint_digest(path):
    if not path:
        yield None
        return
    job = CheckpointDigest(path)
    try:
        yield job
    finally:
        job.close()
