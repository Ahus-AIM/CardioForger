"""File and array hashing for input provenance."""

import hashlib
from pathlib import Path


def file_sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sha256_arrays(arrays):
    """Digest of named arrays (name, dtype, shape and bytes in sorted name order)."""
    import numpy as np  # here: the launch reader hashes files through this module without numpy

    h = hashlib.sha256()
    for k in sorted(arrays):
        a = np.ascontiguousarray(arrays[k])
        h.update(k.encode())
        h.update(str(a.dtype).encode())
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()
