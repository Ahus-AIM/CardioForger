"""Recorded ECG source identities, units and temporal coverage."""

import json

import numpy as np
import pytest

from cardioforger.diagnostics.ecg_input import read_ecg


def ecg_fixture(directory, times):
    np.savez(directory / "chunk.npz", time_s=times, leads_v=np.ones((len(times), 12)) * 0.001)
    manifest = {
        "source_identity": {"run_id": "run", "configuration": {"model": "fixture"}},
        "chunks": [{"path": "chunk.npz"}],
    }
    (directory / "manifest.json").write_text(json.dumps(manifest))


def test_ecg_uses_recorded_leads_and_checks_run_identity(tmp_path):
    ecg_fixture(tmp_path, np.arange(804, 809) * 0.001)
    times, leads, _ = read_ecg(tmp_path, "run", {"model": "fixture"}, 0.804, 0.808)
    np.testing.assert_allclose(times, np.arange(804, 809) * 0.001)
    np.testing.assert_allclose(leads, 1)
    with pytest.raises(ValueError, match="identity"):
        read_ecg(tmp_path, "other-run", {"model": "fixture"}, 0.804, 0.808)


def test_missing_ecg_interval_fails_instead_of_interpolating(tmp_path):
    ecg_fixture(tmp_path, np.array([0.804, 0.805, 0.808]))
    with pytest.raises(ValueError, match="continuously"):
        read_ecg(tmp_path, "run", {"model": "fixture"}, 0.804, 0.808)
