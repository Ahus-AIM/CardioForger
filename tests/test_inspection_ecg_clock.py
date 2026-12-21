"""Committed electrical endpoints survive native mechanical clock roundoff."""

import hashlib
import json

import numpy as np
import pytest

from cardioforger.diagnostics.inspection_bundle import read_ecg


@pytest.mark.parametrize("reader", [read_ecg])
def test_native_clock_roundoff_retains_both_committed_ecg_endpoints(reader, tmp_path):
    start, end = 1.601, 2.4
    times = np.array([start - 2e-10, start, 1.602, 2.399, end, end + 2e-10])
    leads = np.arange(len(times) * 12).reshape(-1, 12) * 1e-4 - 0.002
    chunk = tmp_path / "chunk.npz"
    np.savez(chunk, time_s=times, leads_v=leads)
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "chunks": [
                    {"path": chunk.name, "sha256": hashlib.sha256(chunk.read_bytes()).hexdigest()}
                ]
            }
        )
    )
    result = reader(tmp_path, np.nextafter(start, np.inf), np.nextafter(end, -np.inf))
    np.testing.assert_array_equal(result["time_s"], times[1:-1])
    np.testing.assert_array_equal(result["leads_mv"], leads[1:-1] * 1000)
    assert len(result["leads"]) == 12


@pytest.mark.parametrize("reader", [read_ecg])
def test_endpoint_tolerance_preserves_ecg_chunk_checksum_checks(reader, tmp_path):
    chunk = tmp_path / "chunk.npz"
    np.savez(chunk, time_s=np.array([1.601, 2.4]), leads_v=np.zeros((2, 12)))
    (tmp_path / "manifest.json").write_text(
        json.dumps({"chunks": [{"path": chunk.name, "sha256": "invalid"}]})
    )
    with pytest.raises(ValueError, match="checksum"):
        reader(tmp_path, 1.601, 2.4)
