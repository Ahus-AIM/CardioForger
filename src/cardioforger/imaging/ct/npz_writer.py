"""Parallel, bounded level-six DEFLATE for standard numeric NPZ members."""

import os
import zlib
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

_BLOCK_BYTES = 1 << 20
_DICTIONARY_BYTES = 32 << 10
_PARALLEL_THRESHOLD = 64 << 20


def _block(data, dictionary):
    stream = zlib.compressobj(6, wbits=-15, zdict=dictionary)
    return stream.compress(data) + stream.flush(zlib.Z_SYNC_FLUSH)


class _ParallelDeflate:
    def __init__(self, pool, workers):
        self.pool = pool
        self.limit = 2 * workers
        self.pending = deque()
        self.tail = b""

    def compress(self, data):
        # Each worker ends at a byte-aligned non-final block. It receives the
        # preceding history that the continuous decoder already has.
        chunks = memoryview(data).cast("B")
        ready = []
        for first in range(0, len(chunks), _BLOCK_BYTES):
            part = chunks[first : first + _BLOCK_BYTES]
            self.pending.append(self.pool.submit(_block, part, self.tail))
            self.tail = (
                (self.tail + bytes(part))[-_DICTIONARY_BYTES:]
                if len(part) < _DICTIONARY_BYTES
                else bytes(part[-_DICTIONARY_BYTES:])
            )
            if len(self.pending) >= self.limit:
                ready.append(self.pending.popleft().result())
        return b"".join(ready)

    def flush(self):
        finish = zlib.compressobj(6, wbits=-15).flush()
        ready = [job.result() for job in self.pending]
        self.pending.clear()
        return b"".join((*ready, finish))


def save_ct_npz(path, /, **arrays):
    """Write the standard compressed scanner archive without partial outputs."""
    workers = min(16, getattr(os, "process_cpu_count", os.cpu_count)() or 1)
    arrays = {name: np.asanyarray(value) for name, value in arrays.items()}
    large = {
        name
        for name, value in arrays.items()
        if value.nbytes >= _PARALLEL_THRESHOLD and not value.dtype.hasobject
    }
    path = Path(path)
    with TemporaryDirectory(prefix=f".{path.name}.", dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        if workers < 2 or not large:
            np.savez_compressed(temporary, **arrays)
        else:
            with (
                ZipFile(temporary, "w", compression=ZIP_DEFLATED, allowZip64=True) as archive,
                ThreadPoolExecutor(max_workers=workers) as pool,
            ):
                for name, value in arrays.items():
                    with archive.open(name + ".npy", "w", force_zip64=True) as member:
                        # Let ZipFile own the format, ZIP64 headers and CRC. Only
                        # substitute the stream compressor on implementations that expose it.
                        if name in large and hasattr(member, "_compressor"):
                            member._compressor = _ParallelDeflate(pool, workers)
                        np.lib.format.write_array(member, value, allow_pickle=True)
        temporary.replace(path)
