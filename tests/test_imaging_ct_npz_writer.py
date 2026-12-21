"""The CT export keeps standard ZIP64/NumPy member and array semantics."""

from zipfile import ZipFile

import numpy as np
import pytest

from cardioforger.imaging.ct import npz_writer


def test_parallel_ct_npz_round_trip_and_crc(monkeypatch, tmp_path):
    calls = 0
    reference = npz_writer._block

    def observe(data, dictionary):
        nonlocal calls
        calls += 1
        return reference(data, dictionary)

    monkeypatch.setattr(npz_writer, "_PARALLEL_THRESHOLD", 64)
    monkeypatch.setattr(npz_writer, "_BLOCK_BYTES", 1024)
    monkeypatch.setattr(npz_writer.os, "process_cpu_count", lambda: 2, raising=False)
    monkeypatch.setattr(npz_writer, "_block", observe)
    arrays = {
        "projections": np.arange(16128, dtype=np.float32).reshape(16, 16, 1, -1),
        "hu": np.asfortranarray(np.linspace(-1000, 1000, 1500).reshape(30, 50)),
        "origin_m": np.array([0.0, 1.0, 0.0]),
    }
    output = tmp_path / "scanner.npz"
    npz_writer.save_ct_npz(output, **arrays)
    assert calls > 3
    with ZipFile(output) as archive:
        assert archive.namelist() == [f"{key}.npy" for key in arrays]
        assert archive.testzip() is None
    with np.load(output, allow_pickle=False) as found:
        assert found.files == list(arrays)
        for key, value in arrays.items():
            assert found[key].dtype == value.dtype
            assert found[key].shape == value.shape
            assert found[key].tobytes() == value.tobytes()


def test_parallel_ct_npz_failed_write_keeps_previous_archive(monkeypatch, tmp_path):
    output = tmp_path / "scanner.npz"
    output.write_bytes(b"original")
    monkeypatch.setattr(npz_writer, "_PARALLEL_THRESHOLD", 64)
    monkeypatch.setattr(npz_writer.os, "process_cpu_count", lambda: 2, raising=False)

    def fail(data, dictionary):
        raise ValueError("injected compression failure")

    monkeypatch.setattr(npz_writer, "_block", fail)
    with pytest.raises(ValueError, match="injected compression failure"):
        npz_writer.save_ct_npz(output, hu=np.zeros((128, 128)))
    assert output.read_bytes() == b"original"
    assert list(tmp_path.iterdir()) == [output]
