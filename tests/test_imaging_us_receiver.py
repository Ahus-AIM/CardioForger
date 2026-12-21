"""Receiver response: reference identity, pulse locality and channel noise."""

from dataclasses import replace

import pytest
import torch
from test_imaging_us import small_protocol

from cardioforger.imaging.us.engine import USEngine


@pytest.mark.parametrize("value", [-1, float("nan"), float("inf"), 1e7])
def test_invalid_receiver_rolloff_is_rejected(value):
    with pytest.raises(ValueError, match=r"receive\.low_frequency_rolloff_hz"):
        small_protocol(receive_low_frequency_rolloff_hz=value)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("depth_m", [0.02, 0.05, 0.1, 0.15, 0.2])
def test_receiver_suppresses_nonlocal_echo_tail_and_preserves_arrival(device, depth_m):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA receiver locality requires an available CUDA device")
    protocol = small_protocol(
        elements=8,
        transmits=1,
        lines=8,
        samples_axial=32,
        depth_m=0.2,
        attenuation_model="power_law",
    )
    points = torch.tensor([[0.0, 0.0, depth_m]], device=device)
    amplitude = torch.ones(1, device=device)
    engines = [
        USEngine(replace(protocol, receive_low_frequency_rolloff_hz=value), device)
        for value in (0.0, 1e6)
    ]
    traces = [engine.simulate_transmit(0, points, amplitude)[0] for engine in engines]
    peaks = [int(trace.abs().argmax()) for trace in traces]
    assert peaks[0] == peaks[1]
    ratio = float(traces[1].abs().max() / traces[0].abs().max())
    assert 10 ** (-1 / 20) <= ratio <= 10 ** (1 / 20)
    widths = []
    for trace, peak in zip(traces, peaks, strict=True):
        envelope = trace.abs().cpu()
        half = envelope[peak] * 10 ** (-6 / 20)
        left = peak
        right = peak
        while envelope[left] > half:
            left -= 1
        while envelope[right] > half:
            right += 1
        l_cross = left + float((half - envelope[left]) / (envelope[left + 1] - envelope[left]))
        r_cross = right - float((half - envelope[right]) / (envelope[right - 1] - envelope[right]))
        widths.append(r_cross - l_cross)
    assert abs(widths[1] / widths[0] - 1) <= 0.1
    # A direct point echo has no target at the late150-250us pulse lag.
    offset = torch.arange(len(traces[0]), device=device) - peaks[0]
    late = (offset >= round(150e-6 * protocol.sampling_rate_hz)) & (
        offset <= round(250e-6 * protocol.sampling_rate_hz)
    )
    tail = [trace[late].abs().square().mean().sqrt() for trace in traces]
    if depth_m >= 0.1:
        assert float(tail[1] / tail[0]) < 10 ** (-15 / 20)
    else:
        # At short paths the unchanged upper spectral cutoff dominates the tail;
        # the low-frequency receiver response does not remove that separate edge.
        assert float(tail[1] / tail[0]) <= 1.02


@pytest.mark.parametrize("attenuation_model", ["centre_frequency", "power_law"])
def test_receiver_response_shapes_noise_and_echo_spectra_consistently(attenuation_model):
    protocol = small_protocol(
        transmits=1,
        elements=8,
        lines=8,
        samples_axial=32,
        attenuation_model=attenuation_model,
    )
    reference = USEngine(protocol, "cpu")
    candidate = USEngine(replace(protocol, receive_low_frequency_rolloff_hz=1e6), "cpu")
    # Identical random channel draws isolate the receiver transfer function.
    a = reference.receive_noise(torch.Generator().manual_seed(81))
    b = candidate.receive_noise(torch.Generator().manual_seed(81))
    fa, fb = torch.fft.fft(a), torch.fft.fft(b)
    frequency = torch.arange(reference.samples) * protocol.sampling_rate_hz / reference.samples
    low = (frequency >= 0.5e6) & (frequency <= 0.8e6)
    passed = (frequency >= 1.1e6) & (frequency <= 3.5e6)
    assert float(fb[:, low].abs().square().sum() / fa[:, low].abs().square().sum()) < 0.8
    torch.testing.assert_close(fb[:, passed], fa[:, passed], atol=1e-6, rtol=2e-5)
    if attenuation_model == "power_law":
        bins = torch.arange(reference.power_first_bin, reference.last_bin + 1)
        low = bins * protocol.sampling_rate_hz / reference.samples < 0.2e6
        assert (
            float(candidate.class_pulse[:, low].abs().max())
            < float(reference.class_pulse[:, low].abs().max()) * 0.1
        )


def test_receiver_response_adds_no_per_pulse_fft(monkeypatch):
    protocol = small_protocol(transmits=1, lines=8, samples_axial=32)
    engines = [
        USEngine(replace(protocol, receive_low_frequency_rolloff_hz=value), "cpu")
        for value in (0.0, 1e6)
    ]
    original = torch.fft.ifft
    calls = []

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(torch.fft, "ifft", counted)
    counts = []
    for engine in engines:
        calls.clear()
        engine.simulate_transmit(0, torch.tensor([[0.0, 0.0, 0.05]]), torch.ones(1))
        engine.receive_noise(torch.Generator().manual_seed(7))
        counts.append(len(calls))
    assert counts == [2, 2]
