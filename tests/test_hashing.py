"""The one file hash gives exactly the digest every removed local copy gave."""

import hashlib
import os

import pytest

from cardioforger.core.hashing import file_sha256


def _read_bytes_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _chunked_digest(path, chunk):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


@pytest.mark.parametrize("size", [0, 5, 1 << 20, (1 << 22) + 3, 3 * (1 << 23) + 1])
def test_file_hash_equals_read_bytes_and_chunked_digests(tmp_path, size):
    path = tmp_path / "payload.bin"
    path.write_bytes(os.urandom(size))
    expected = _read_bytes_digest(path)
    assert file_sha256(path) == expected
    assert file_sha256(str(path)) == expected
    for chunk in (1 << 20, 1 << 22, 8 << 20):
        assert _chunked_digest(path, chunk) == expected
