from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cardioforger.imaging.us import calibration_cache


def test_pinned_calibration_reuse_is_lossless_and_checks_key(tmp_path, monkeypatch):
    monkeypatch.setenv("CARDIAC_US_DEPTH_GAIN_CACHE_DIRECTORY", str(tmp_path))
    monkeypatch.setattr(calibration_cache, "implementation_identity", lambda: "same-implementation")
    engine = SimpleNamespace(device="cpu", protocol=SimpleNamespace(samples_axial=2))
    calls = []

    def build(engine):
        calls.append(True)
        return torch.tensor([1.0, 2.0]), {"seed": 7}, torch.tensor(0.123456789, dtype=torch.float64)

    expected = calibration_cache.load_or_build(engine, ("protocol",), build)
    actual = calibration_cache.load_or_build(engine, ("protocol",), build)
    assert len(calls) == 1 and engine.depth_gain_cache_metadata["hit"]
    assert torch.equal(actual[0], expected[0]) and actual[1] == expected[1]
    assert torch.equal(actual[2], expected[2])
    calibration_cache.load_or_build(engine, ("different-protocol",), build)
    assert len(calls) == 2
    path = tmp_path / (engine.depth_gain_cache_metadata["identity"] + ".npz")
    with path.open("wb") as stream:
        np.savez(
            stream,
            gain=np.array([-1.0, 2.0]),
            reference=np.array(0.1),
            description_json="{}",
            tensor_reference=False,
        )
    with pytest.raises(ValueError, match="invalid"):
        calibration_cache.load_or_build(engine, ("different-protocol",), build)


def test_real_calibration_python_float_contract_is_preserved(tmp_path, monkeypatch):
    monkeypatch.setenv("CARDIAC_US_DEPTH_GAIN_CACHE_DIRECTORY", str(tmp_path))
    monkeypatch.setattr(calibration_cache, "implementation_identity", lambda: "same")
    engine = SimpleNamespace(device="cpu", protocol=SimpleNamespace(samples_axial=2))

    def build(engine):
        return torch.tensor([1.0, 2.0]), {"seed": 7}, 0.123456789

    first = calibration_cache.load_or_build(engine, ("native-contract",), build)
    second = calibration_cache.load_or_build(engine, ("native-contract",), build)
    assert type(first[2]) is type(second[2]) is float
    assert first[2] == second[2]


@pytest.mark.parametrize("override", [None, ""])
def test_missing_override_uses_local_cache_and_reuses_calibration(tmp_path, monkeypatch, override):
    from pathlib import Path

    if override is None:
        monkeypatch.delenv("CARDIAC_US_DEPTH_GAIN_CACHE_DIRECTORY", raising=False)
    else:
        monkeypatch.setenv("CARDIAC_US_DEPTH_GAIN_CACHE_DIRECTORY", override)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    engine = SimpleNamespace(device="cpu", protocol=SimpleNamespace(samples_axial=2))
    calls = []

    def build(engine):
        calls.append(True)
        return torch.tensor([1.0, 2.0]), {}, 0.125

    first = calibration_cache.load_or_build(engine, ("default",), build)
    second = calibration_cache.load_or_build(engine, ("default",), build)
    assert len(calls) == 1 and torch.equal(first[0], second[0])
    path = Path(engine.depth_gain_cache_metadata["path"])
    assert path.parent == tmp_path / ".cache/cardioforger/us-depth-gain"
    assert path.is_file()


def test_concurrent_misses_build_one_complete_calibration(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    from time import sleep

    monkeypatch.setenv("CARDIAC_US_DEPTH_GAIN_CACHE_DIRECTORY", str(tmp_path))
    monkeypatch.setattr(calibration_cache, "implementation_identity", lambda: "shared")
    start = Barrier(2)
    calls = []

    def build(engine):
        calls.append(True)
        sleep(0.05)
        return torch.tensor([1.0, 2.0]), {"seed": 7}, 0.125

    def worker():
        engine = SimpleNamespace(device="cpu", protocol=SimpleNamespace(samples_axial=2))
        start.wait(timeout=5)
        value = calibration_cache.load_or_build(engine, ("same",), build)
        return value, engine.depth_gain_cache_metadata["hit"]

    with ThreadPoolExecutor(max_workers=2) as pool:
        a, b = [future.result(timeout=5) for future in [pool.submit(worker), pool.submit(worker)]]
    assert len(calls) == 1 and sorted([a[1], b[1]]) == [False, True]
    assert torch.equal(a[0][0], b[0][0]) and a[0][1:] == b[0][1:]
    assert not list(tmp_path.glob("*.partial"))
