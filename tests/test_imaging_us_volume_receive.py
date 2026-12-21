"""Independent signal checks for the volume receiver and causal foreground returns."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from test_imaging_us import small_protocol

from cardioforger.imaging.us.lung_clutter import LUNG
from cardioforger.imaging.us.volume_protocol import VolumeSpec
from cardioforger.imaging.us.volume_psf import crop_range
from cardioforger.imaging.us.volume_receive import (
    ClutterMotion,
    VolumeReceiver,
    filter_axis,
)


def test_artifact_drift_is_a_unit_energy_delay_without_extra_fft_or_anatomy_motion():
    p, spec, fixed = setup()
    amplitude = 3 * fixed.dr
    moving = VolumeReceiver(
        p,
        spec,
        device="cpu",
        clutter_motion={"amplitude_m": amplitude, "period_s": 5, "reference_time_s": 0},
    )
    signal = torch.zeros(256, 2, 3, dtype=torch.complex64)
    signal[16, 0, 0], signal[31, 1, 2] = 1 + 2j, -3 + 1j
    original = torch.fft.fft(signal, dim=0)
    at_zero = original.clone()
    assert moving.drift_spectrum(at_zero, 0) == 0
    assert torch.equal(at_zero, original)
    shifted = original.clone()
    assert moving.drift_spectrum(shifted, 1.25) == pytest.approx(amplitude)
    # Independent discrete delay oracle at the positive sinusoidal peak.
    torch.testing.assert_close(
        torch.fft.ifft(shifted, dim=0), signal.roll(3, 0), atol=2e-6, rtol=1e-5
    )
    torch.testing.assert_close(shifted.abs(), original.abs(), atol=1e-6, rtol=1e-6)
    disabled = original.clone()
    fixed.drift_spectrum(disabled, None)
    assert torch.equal(disabled, original)
    assert ClutterMotion(amplitude, 5, 0).offset(3.75) == pytest.approx(-amplitude)


@pytest.mark.parametrize("values", [(-0.001, 5, 0), (0.002, 0, 0), (float("nan"), 5, 0)])
def test_artifact_drift_rejects_invalid_motion(values):
    with pytest.raises(ValueError, match="Clutter motion"):
        ClutterMotion(*values)


def setup(**changes):
    p = small_protocol(
        samples_axial=129,
        lines=33,
        imaging="tissue_harmonic",
        sampling_rate_hz=20e6,
        elevation_focus_m=0.05,
        exposure_reference=1,
    )
    p = replace(
        p,
        realism=replace(
            p.realism, physical_transmit=1, receive_shadow=1, temporal_mode="frame_snapshot"
        ),
        **changes,
    )
    spec = VolumeSpec(
        p.near_m,
        p.depth_m,
        radial_samples=129,
        azimuth_lines=33,
        elevation_lines=17,
        azimuth_span_deg=p.sector_angle_deg,
        elevation_span_deg=8,
    )
    return p, spec, VolumeReceiver(p, spec, device="cpu")


def test_complex_fir_is_causal_and_preserves_axes():
    values = torch.zeros(9, 3, 5, dtype=torch.complex64)
    values[7, 1, 3] = 2 + 3j
    actual = filter_axis(values, torch.tensor([1.0, 2.0, 3.0]), 0, causal=True)
    expected = torch.zeros_like(actual)
    expected[7, 1, 3] = 2 + 3j
    expected[8, 1, 3] = 4 + 6j
    torch.testing.assert_close(actual, expected)


def test_foreground_lung_return_survives_lv_range_crop():
    p, spec, receiver = setup(lung_clutter_strength=0.3)
    entry = 45
    polar = torch.zeros(receiver.pixels.shape[:-1], dtype=torch.complex64)
    polar[entry - 2, :, :] = receiver.carrier[entry - 2]
    ids = torch.zeros(polar.shape, dtype=torch.int32)
    ids[entry:] = 1
    provider = SimpleNamespace(role_by_id={1: "lung"})
    tail, metadata = receiver.tail(polar, provider, LUNG, ids)
    assert torch.count_nonzero(tail[: entry + 1]) == 0
    assert tail[entry + 3 :].abs().max() > 0
    cropped_spec = replace(spec, near_m=float(receiver.radius[entry + 5]), radial_samples=73)
    cropped = crop_range(tail.abs(), p, cropped_spec)
    assert cropped.abs().max() > 0
    assert metadata["gated_rays"] == p.lines * spec.elevation_lines
    # An absent material anchor yields exactly zero, not a random image haze.
    absent, _ = receiver.tail(polar, provider, LUNG, torch.zeros_like(ids))
    assert torch.count_nonzero(absent) == 0


def test_three_dimensional_noise_is_seeded_correlated_and_has_unit_power(monkeypatch):
    from cardioforger.imaging.us import noise

    p, spec, receiver = setup(noise_floor_db=-46)
    engine = SimpleNamespace(protocol=p, device="cpu")
    monkeypatch.setattr(noise, "polar_sigma", lambda engine, db: 1.0)
    first = receiver.receiver_noise(engine, 7, 0)
    again = receiver.receiver_noise(engine, 7, 0)
    second = receiver.receiver_noise(engine, 7, 1)
    torch.testing.assert_close(first, again, atol=0, rtol=0)
    assert first.shape == (p.samples_axial, p.lines, spec.elevation_lines)
    assert abs(float(first.abs().square().mean()) - 1) < 0.15
    cross = (first.conj() * second).mean().abs()
    assert cross < 0.15
    # Adjacent elevations share the receive response, without copying a plane.
    assert not torch.equal(first[:, :, 0], first[:, :, 1])
    assert (first[:, :, :-1].conj() * first[:, :, 1:]).mean().real > 0.1


def test_coupling_is_sequence_fixed_and_adds_independent_power():
    p, spec, receiver = setup(coupling_strength=1)
    shape = (p.samples_axial, p.lines, spec.elevation_lines)
    zero = torch.zeros(shape)
    reference = receiver.coupling(zero)
    again = receiver.coupling(zero)
    torch.testing.assert_close(reference, again, atol=0, rtol=0)
    signal = torch.full(shape, 0.3)
    plus = receiver.coupling(signal)
    torch.testing.assert_close(
        plus.square() - signal.square(), reference.square(), atol=2e-8, rtol=1e-4
    )
    assert not torch.equal(reference[:, :, 0], reference[:, :, 1])


def test_disabled_receiver_effects_preserve_declared_depth_gain():
    _, _, receiver = setup()
    polar = torch.ones(receiver.pixels.shape[:-1], dtype=torch.complex64)
    engine = SimpleNamespace(envelope=lambda value: value.abs() * 2)
    envelope, metadata, components = receiver.apply(polar, engine, None, seed=7, frame_index=0)
    torch.testing.assert_close(envelope, torch.full_like(envelope, 2))
    assert metadata["returns"] == {}
    assert torch.count_nonzero(components["receiver_noise"]) == 0
    torch.testing.assert_close(components["depth_gain"], torch.full_like(polar[:, :, 0].real, 2))
    assert metadata["image_normalization"] is False


def test_enabled_tail_rejects_missing_owner():
    _, _, receiver = setup(lung_clutter_strength=0.3)
    polar = torch.ones(receiver.pixels.shape[:-1], dtype=torch.complex64)
    with pytest.raises(ValueError, match="material ownership"):
        receiver.apply(polar, SimpleNamespace(), None, seed=7, frame_index=0)


def test_post_gain_receiver_floor_has_flat_displayed_power(monkeypatch):
    from cardioforger.imaging.us import noise

    p, _spec, receiver = setup(noise_floor_post_gain_db=-46.0)
    gain = torch.linspace(0.1, 3.0, p.samples_axial)[:, None]
    engine = SimpleNamespace(
        protocol=p, device="cpu", polar_depth=receiver.radius[:, None], display_gain=lambda: gain
    )
    monkeypatch.setattr(noise, "polar_sigma", lambda *args: 1.0)
    power = torch.zeros(p.samples_axial)
    for k in range(24):
        iq = receiver.receiver_noise(engine, 7, k) * gain[:, :, None]
        power += iq.abs().square().mean((1, 2)) / 24
    reference = gain[(receiver.radius - 0.05).abs().argmin(), 0].square()
    torch.testing.assert_close(power.mean(), reference, rtol=0.12, atol=0)
    torch.testing.assert_close(power[:32].mean(), power[-32:].mean(), rtol=0.2, atol=0)


def test_receiver_reuses_exact_depth_gain_across_elevations():
    _, _, receiver = setup()
    polar = torch.randn(receiver.pixels.shape[:-1], dtype=torch.complex64).requires_grad_()
    gain = torch.linspace(0.1, 3, polar.shape[0])[:, None]
    calls = []

    def envelope(value):
        calls.append(value.shape)
        return value.abs() * gain

    actual, _, _ = receiver.apply(
        polar, SimpleNamespace(envelope=envelope), None, seed=7, frame_index=0
    )
    expected = torch.stack([polar[:, :, i].abs() * gain for i in range(polar.shape[2])], -1)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert not actual.requires_grad  # Existing scanner API remains inference-only.
    assert calls == [polar.shape[:2]]
