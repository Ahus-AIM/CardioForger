"""Part histogram exactness, error semantics and bounded native execution policy."""

import pytest
import torch

from cardioforger.imaging import volume_counts

CASES = {
    "empty": [],
    "zeros": [0] * 257,
    "warp": list(range(32)),
    "tail": list(range(259)),
    "native_ids": [0] * 10003 + [30, 31, 32, 33, 60, 61, 130, 131, 132, 133, 1034, 1039],
    "capacity_edge": [0, 2047, 2047],
    "outside_capacity": [0, 1, 2048],
}


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("name", CASES)
def test_part_counts_match_original(name, device):
    if device != "cpu" and not torch.cuda.is_available():
        pytest.skip("CUDA part histogram")
    part = torch.tensor(CASES[name], dtype=torch.int32, device=device)
    expected = volume_counts._reference(part)
    assert volume_counts.count_parts(part) == expected
    assert volume_counts.count_parts(part, backend="torch") == expected


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("values", [[-1, 0, 30], [-(2**31), 2048]])
def test_negative_errors_match_original(values, device):
    if device != "cpu" and not torch.cuda.is_available():
        pytest.skip("CUDA part histogram")
    part = torch.tensor(values, dtype=torch.int32, device=device)
    with pytest.raises(RuntimeError) as expected:
        volume_counts._reference(part)
    with pytest.raises(RuntimeError) as actual:
        volume_counts.count_parts(part)
    assert str(actual.value) == str(expected.value)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA part histogram")
@pytest.mark.parametrize("case", ["int64", "strided", "negative_view", "imported", "inference"])
def test_unsupported_inputs_use_torch(case, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Unsupported part tensor reached native histogram")

    monkeypatch.setattr(volume_counts, "_module", unexpected)
    with torch.inference_mode(case == "inference"):
        part = torch.arange(256, dtype=torch.int32, device="cuda:0").reshape(16, 16)
        if case == "int64":
            part = part.long()
        elif case == "strided":
            part = part[:, ::2]
        elif case == "negative_view":
            part = torch._neg_view(-part)
        elif case == "imported":
            part = torch.from_dlpack(part)
        assert volume_counts.count_parts(part) == volume_counts._reference(part)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA part histogram")
def test_torch_debug_and_capture_policy_use_reference(monkeypatch):
    part = torch.tensor([0, 30, 30, 1039], dtype=torch.int32, device="cuda:0")
    expected = volume_counts._reference(part)

    def unexpected(*args, **kwargs):
        pytest.fail("Reference mode reached native histogram")

    monkeypatch.setattr(volume_counts, "_module", unexpected)
    assert volume_counts.count_parts(part, backend="torch") == expected
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert volume_counts.count_parts(part) == expected


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA part histogram")
def test_current_stream_and_input_lifetime():
    producer, consumer = torch.cuda.Stream(), torch.cuda.Stream()
    with torch.cuda.stream(producer):
        part = torch.zeros(100007, dtype=torch.int32, device="cuda:0")
        part[-4:] = torch.tensor([30, 31, 33, 1039], dtype=torch.int32, device="cuda:0")
    consumer.wait_stream(producer)
    with torch.cuda.stream(consumer):
        actual = volume_counts.count_parts(part)
    del part
    with torch.cuda.stream(producer):
        pressure = [torch.empty(100007, dtype=torch.int32, device="cuda:0").fill_(17)]
    consumer.synchronize()
    assert actual == {0: 100003, 30: 1, 31: 1, 33: 1, 1039: 1}
    del pressure


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="Two visible CUDA devices required")
def test_device_guard_restores_current_device_and_caches_per_device():
    import cupy

    original = torch.cuda.current_device()
    with torch.cuda.device(0), cupy.cuda.Device(0):
        first = torch.tensor([0, 30], dtype=torch.int32, device="cuda:0")
        second = torch.tensor([31, 31, 1039], dtype=torch.int32, device="cuda:1")
        assert volume_counts.count_parts(first) == {0: 1, 30: 1}
        assert volume_counts.count_parts(second) == {31: 2, 1039: 1}
        assert torch.cuda.current_device() == cupy.cuda.runtime.getDevice() == 0
        assert volume_counts._MODULES[0] is not volume_counts._MODULES[1]
    assert torch.cuda.current_device() == original


def test_invalid_backend():
    with pytest.raises(ValueError, match="backend"):
        volume_counts.count_parts(torch.zeros(1, dtype=torch.int32), backend="invalid")
