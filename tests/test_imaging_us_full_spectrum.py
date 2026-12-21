"""CPU oracles for full numerical spectrum support, independent of engine FFT shaping."""

import math
from dataclasses import replace

import numpy as np
import pytest
import torch
from scipy.integrate import quad
from scipy.signal import hilbert
from test_imaging_us import small_protocol

from cardioforger.imaging.us.engine import USEngine
from cardioforger.imaging.us.protocol import USProtocol


def full_protocol(**changes):
    values = {
        "elements": 8,
        "transmits": 1,
        "transmit_span_deg": 0,
        "lines": 8,
        "samples_axial": 32,
        "depth_m": 0.2,
        "attenuation_model": "power_law",
        "receive_low_frequency_rolloff_hz": 1e6,
        "spectrum_support": "full",
    }
    values.update(changes)
    return small_protocol(**values)


def gaussian_response(frequency, centre, sigma, rolloff):
    """Independent continuous pressure transfer, with no FFT analytic weighting."""
    gain = np.exp(-0.5 * ((frequency - centre) / sigma) ** 2)
    if rolloff:
        gain *= np.sin(np.minimum(frequency / rolloff, 1) * np.pi / 2) ** 2
    return gain


def quadrature_impulse(time_s, centre, sigma, fs, rolloff):
    """Positive-frequency continuous integral, in the discrete unit-impulse scale1/fs.

    Independent adaptive oscillatory quadrature, not another FFT of the same grid.
    Split at the receiver rolloff, whose second derivative is discontinuous.
    """
    intervals = [(0, rolloff), (rolloff, fs / 2)] if rolloff else [(0, fs / 2)]
    value = 0j
    for weight, imaginary in (("cos", False), ("sin", True)):
        integral = sum(
            quad(
                lambda frequency: gaussian_response(frequency, centre, sigma, rolloff),
                lo,
                hi,
                weight=weight,
                wvar=2 * np.pi * time_s,
                epsabs=1e-9,
                epsrel=1e-10,
                limit=200,
            )[0]
            for lo, hi in intervals
        )
        value += (1j if imaginary else 1) * 2 * integral / fs
    return value


@pytest.mark.parametrize("rolloff", [0.0, 1e6])
@pytest.mark.parametrize("broad_endpoint_fixture", [False, True])
def test_full_spectrum_matches_independent_real_filter_then_hilbert(
    rolloff, broad_endpoint_fixture
):
    protocol = full_protocol(
        receive_low_frequency_rolloff_hz=rolloff,
        **(
            {"fractional_bandwidth": 1.5, "sampling_rate_hz": 15e6}
            if broad_endpoint_fixture
            else {}
        ),
    )
    engine = USEngine(protocol, "cpu", deposit="torch")
    points = torch.tensor([[0.0, 0.0, 0.02], [0.001, 0.0, 0.19]])
    amplitude = torch.tensor([1.0, -0.4])
    impulses = engine._deposit_torch(0, points, amplitude).reshape(
        engine.classes, protocol.elements, engine.samples
    )
    frequency = np.fft.rfftfreq(engine.samples, 1 / protocol.sampling_rate_hz)
    sigma = (
        protocol.receive_frequency_hz
        * protocol.receive_fractional_bandwidth
        / (2 * math.sqrt(2 * math.log(2)))
    )
    alpha = (
        math.log(10)
        / 20
        * protocol.attenuation_db_cm_mhz
        * 100
        * (protocol.receive_frequency_hz / 1e6)
    )
    down = (
        alpha
        / protocol.receive_frequency_hz
        * sigma**2
        * (engine.samples / protocol.sampling_rate_hz * protocol.speed_of_sound_m_s)
    )
    centres = protocol.receive_frequency_hz - np.linspace(0, down, engine.classes)
    transfer = np.stack(
        [gaussian_response(frequency, centre, sigma, rolloff) for centre in centres]
    )
    # Real impulse filtering has ordinary endpoint weights. scipy Hilbert supplies
    # its independently implemented one-sided analytic construction afterwards.
    real_rf = np.fft.irfft(
        (np.fft.rfft(impulses.numpy(), axis=-1) * transfer[:, None]).sum(0),
        n=engine.samples,
        axis=-1,
    )
    oracle = hilbert(real_rf, axis=-1)
    actual = engine.simulate_transmit(0, points, amplitude).numpy()
    assert np.linalg.norm(actual - oracle) / np.linalg.norm(oracle) < 2e-6
    assert engine.first_bin == engine.power_first_bin == 0
    assert engine.last_bin == engine.samples // 2


def test_full_support_quadrature_checks_near_and_far_times():
    protocol = full_protocol()
    engine = USEngine(protocol, "cpu")
    sigma = (
        protocol.receive_frequency_hz
        * protocol.receive_fractional_bandwidth
        / (2 * math.sqrt(2 * math.log(2)))
    )
    # Double-precision response from the declared model tests frequency-grid
    # quadrature separately from float32 FFT/deposition roundoff.
    frequency = np.fft.rfftfreq(engine.samples, 1 / protocol.sampling_rate_hz)
    weight = np.full_like(frequency, 2)
    weight[[0, -1]] = 1
    times = [0.0, 0.2e-6, 1e-6, 10e-6, 100e-6, 200e-6, 250e-6, 300e-6]
    for centre in protocol.receive_frequency_hz + engine.class_shift_hz.numpy():
        spectrum = gaussian_response(frequency, centre, sigma, 1e6) * weight
        full = np.zeros(engine.samples, dtype=np.complex128)
        full[: len(spectrum)] = spectrum
        response = np.fft.ifft(full)
        peak = abs(response[0])
        for time_s in times:
            actual = response[round(time_s * protocol.sampling_rate_hz)]
            oracle = quadrature_impulse(time_s, centre, sigma, protocol.sampling_rate_hz, 1e6)
            # Absolute peak-normalized error; far-tail relative errors are
            # ill-conditioned, and finite-record periodic copies are retained.
            assert abs(actual - oracle) / peak < 1e-7


def test_full_endpoint_weights_are_one_not_two():
    protocol = full_protocol(receive_low_frequency_rolloff_hz=0)
    engine = USEngine(protocol, "cpu")
    sigma = (
        protocol.receive_frequency_hz
        * protocol.receive_fractional_bandwidth
        / (2 * math.sqrt(2 * math.log(2)))
    )
    frequency = np.array([0.0, protocol.sampling_rate_hz / 2])
    expected = gaussian_response(frequency, protocol.receive_frequency_hz, sigma, 0)
    np.testing.assert_allclose(engine.pulse[[0, -1]].numpy().real, expected, rtol=2e-5)
    for i, shift in enumerate(engine.class_shift_hz.numpy()):
        expected = gaussian_response(frequency, protocol.receive_frequency_hz + shift, sigma, 0)
        # Subnormal endpoint values may round tozero in complex64.
        np.testing.assert_allclose(
            engine.class_pulse[i, [0, -1]].numpy().real, expected, rtol=2e-5, atol=1e-44
        )


@pytest.mark.parametrize("rolloff", [0.0, 1e6])
def test_full_noise_endpoints_are_real_and_covariance_matches_real_hilbert_oracle(
    monkeypatch, rolloff
):
    protocol = full_protocol(receive_low_frequency_rolloff_hz=rolloff)
    engine = USEngine(protocol, "cpu")
    original_ifft = torch.fft.ifft
    spectra = []

    def capture(spectrum, *args, **kwargs):
        spectra.append(spectrum.detach().numpy())
        return original_ifft(spectrum, *args, **kwargs)

    monkeypatch.setattr(torch.fft, "ifft", capture)
    generator = torch.Generator().manual_seed(118)
    draws = torch.cat([engine.receive_noise(generator) for _ in range(16)]).numpy()
    assert all(np.all(s[:, 0].imag == 0) for s in spectra)
    if rolloff:
        assert all(np.all(s[:, 0] == 0) for s in spectra)
    assert all(np.all(s[:, engine.samples // 2].imag == 0) for s in spectra)
    frequency = np.fft.rfftfreq(engine.samples, 1 / protocol.sampling_rate_hz)
    sigma = (
        protocol.receive_frequency_hz
        * protocol.receive_fractional_bandwidth
        / (2 * math.sqrt(2 * math.log(2)))
    )
    transfer = gaussian_response(frequency, protocol.receive_frequency_hz, sigma, rolloff)
    for index in [0, engine.samples // 2]:
        if transfer[index] != 0:
            white_endpoint = np.concatenate(
                [s[:, index].astype(np.complex128) / transfer[index] for s in spectra]
            )
            assert np.all(white_endpoint.imag == 0)
            assert 0.6 < np.mean(white_endpoint.real**2) < 1.4
    # A real, iid unit-variance time stream has RFFT varianceN. Filtering it,
    # constructing its Hilbert signal, then dividing by sqrt(N) yields the same
    # channel-noise convention as unit-variance Fourier draws with real endpoints.
    rng = np.random.default_rng(91)
    white = rng.standard_normal(draws.shape)
    real_rf = np.fft.irfft(np.fft.rfft(white) * transfer, n=engine.samples)
    oracle = hilbert(real_rf, axis=-1) / math.sqrt(engine.samples)
    variance = np.mean(abs(oracle) ** 2)
    for lag in (0, 1, 2, 7, 20):
        actual = np.mean(draws * np.roll(draws.conj(), lag, axis=-1))
        expected = np.mean(oracle * np.roll(oracle.conj(), lag, axis=-1))
        assert abs(actual - expected) / variance < 0.025


@pytest.mark.parametrize("depth_m", [0.02, 0.1, 0.2])
def test_full_point_arrival_uses_known_geometric_time_of_flight(depth_m):
    protocol = full_protocol()
    engine = USEngine(protocol, "cpu")
    point = torch.tensor([[0.0, 0.0, depth_m]])
    trace = engine.simulate_transmit(0, point, torch.ones(1))[0].numpy()
    element = float(engine.element_x[0])
    closest = float(engine.element_x.abs().min())
    start_distance = math.hypot(protocol.virtual_source_depth_m, closest)
    path = depth_m + protocol.virtual_source_depth_m - start_distance + math.hypot(depth_m, element)
    expected_time = path / protocol.speed_of_sound_m_s
    actual_time = int(abs(trace).argmax()) / protocol.sampling_rate_hz
    assert abs(actual_time - expected_time) < 1 / protocol.sampling_rate_hz
    # A broad bound on the known Gaussian/receiver mainlobe, distinct from any
    # claim that fractional deposition or eight-class propagation is exact.
    half = abs(trace).max() * 10 ** (-6 / 20)
    peak = int(abs(trace).argmax())
    left = peak
    right = peak
    while abs(trace[left]) > half:
        left -= 1
    while abs(trace[right]) > half:
        right += 1
    width = (right - left) / protocol.sampling_rate_hz
    assert 0.5e-6 < width < 0.8e-6


def test_unit_impulse_sampling_units_are_one_over_sampling_rate():
    sigma = 2.5e6 * 0.6 / (2 * math.sqrt(2 * math.log(2)))
    responses = []
    for fs, samples in [(20e6, 16384), (40e6, 32768)]:
        frequency = np.fft.rfftfreq(samples, 1 / fs)
        spectrum = 2 * gaussian_response(frequency, 2.5e6, sigma, 1e6)
        spectrum[[0, -1]] *= 0.5
        full = np.zeros(samples, dtype=np.complex128)
        full[: len(spectrum)] = spectrum
        responses.append(np.fft.ifft(full)[0] * fs)
    # This checks units only: equal duration keeps the same frequency spacing,
    # so this equality is not an independent continuum-convergence proof.
    assert abs(responses[0] - responses[1]) / abs(responses[1]) < 1e-10


def test_full_support_preserves_current_scene_and_motion_selectors():
    original = small_protocol(
        motion_sampling="linear_saved_state",
        scene_material_ownership="replace_surround",
        scene_fibre_anisotropy=True,
    )
    candidate = replace(original, spectrum_support="full")
    restored = USProtocol.from_dict(candidate.to_dict())
    assert restored.to_dict() == candidate.to_dict()
    assert restored.identity() == candidate.identity() != original.identity()
    assert restored.motion_sampling == original.motion_sampling
    assert restored.scene_material_ownership == original.scene_material_ownership
    assert restored.scene_fibre_anisotropy == original.scene_fibre_anisotropy
    assert replace(restored, spectrum_support="reference").to_dict() == original.to_dict()
