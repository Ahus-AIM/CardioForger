import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cardioforger.imaging.us.rf_export import capture_native_rf


def fixture(monkeypatch):
    from cardioforger.imaging.us import record_support

    engine = SimpleNamespace(
        samples=4,
        scheme=SimpleNamespace(count=2),
        beamform=lambda tx, rf: rf[:, :2],
        demodulator=torch.ones(4, dtype=torch.complex64),
        element_x=torch.tensor([-0.01, 0.01]),
        pixels=torch.zeros((4, 3)),
        device="cpu",
        envelope=lambda iq, **kwargs: iq.abs(),
    )
    protocol = SimpleNamespace(
        frames=1, elements=2, samples_axial=2, lines=2, to_dict=lambda: {"frames": 1}
    )
    prepared = SimpleNamespace(
        protocol=protocol,
        materials=SimpleNamespace(
            properties=SimpleNamespace(sha256="material"),
            assignment=SimpleNamespace(sha256="roles"),
        ),
    )
    monkeypatch.setattr(record_support, "ensure_scene_record", lambda *args: engine)
    return prepared, engine


def test_export_preserves_channel_values_dtype_and_native_sum(tmp_path, monkeypatch):
    prepared, engine = fixture(monkeypatch)
    original = engine.beamform
    first = torch.arange(8, dtype=torch.float64).reshape(2, 4).to(torch.complex128) * (1 + 2j)
    second = first + 3j
    output = tmp_path / "rf"
    with capture_native_rf(prepared, [SimpleNamespace(time_s=0.202)], output):
        assert torch.equal(engine.beamform(0, first), original(0, first))
        assert torch.equal(engine.beamform(1, second), original(1, second))
    assert engine.beamform is original
    saved = np.load(output / "channel-rf.npy")
    assert saved.dtype == np.complex128
    np.testing.assert_array_equal(saved, np.stack([first.numpy(), second.numpy()]))
    np.testing.assert_array_equal(
        np.load(output / "native-polar-iq.npy"), (first[:, :2] + second[:, :2]).numpy()
    )
    assert json.loads((output / "metadata.json").read_text())["status"] == "complete"


def test_incomplete_or_repeated_sequence_cannot_be_complete(tmp_path, monkeypatch):
    prepared, engine = fixture(monkeypatch)
    with (
        pytest.raises(ValueError, match="repeated"),
        capture_native_rf(prepared, [SimpleNamespace(time_s=0.202)], tmp_path / "rf"),
    ):
        engine.beamform(0, torch.ones((2, 4), dtype=torch.complex64))
        engine.beamform(0, torch.ones((2, 4), dtype=torch.complex64))
    assert json.loads((tmp_path / "rf/metadata.json").read_text())["status"] == "incomplete"


def test_noise_calibration_is_outside_single_frame_capture(tmp_path, monkeypatch):
    from cardioforger.imaging.us import noise

    prepared, engine = fixture(monkeypatch)
    prepared.protocol.receive_noise_db = -85
    original = engine.beamform
    calibration_calls = []

    def calibrate(actual, noise_db):
        assert actual is engine and noise_db == -85
        assert actual.beamform is original
        for _ in range(2):
            for tx in range(2):
                actual.beamform(tx, torch.zeros((2, 4), dtype=torch.complex64))
                calibration_calls.append(tx)
        return 1.0

    monkeypatch.setattr(noise, "channel_sigma", calibrate)
    output = tmp_path / "rf"
    with capture_native_rf(prepared, [SimpleNamespace(time_s=0.202)], output):
        for tx in range(2):
            engine.beamform(tx, torch.full((2, 4), complex(tx + 1), dtype=torch.complex64))
    assert calibration_calls == [0, 1, 0, 1]
    saved = np.load(output / "channel-rf.npy")
    np.testing.assert_array_equal(saved[:, 0, 0], [1, 2])
