"""Explicit acoustic tensor controls retain configured forwards and derivatives."""

from dataclasses import replace

import pytest
import torch
from test_imaging_us import small_protocol

from cardioforger.imaging.us.engine import USEngine
from cardioforger.imaging.us.propagation import (
    USAberration,
    USReverberation,
    reverberate,
)
from cardioforger.imaging.us.tensor_acoustics import prepare_engine


def fixture():
    p = small_protocol(
        elements=5,
        transmits=1,
        lines=5,
        samples_axial=16,
        depth_m=0.06,
        scheme="plane_wave",
        elevation_profile="uniform",
        attenuation_model="power_law",
        spectrum_support="full",
    )
    engine = USEngine(p, "cpu", deposit="torch")
    q = torch.tensor([[0.0007, 0.0003, 0.029731], [-0.0012, 0.0002, 0.043217]])
    a = torch.tensor([0.7, -0.3])
    mask = torch.tensor([True, False])
    return engine, q, a, mask


@pytest.mark.parametrize("control", ["power", "rolloff", "screen", "reverb", "attenuation"])
def test_runtime_acoustics_matches_scalar_engine_without_changing_protocol(control):
    engine, q, a, mask = fixture()
    p = engine.protocol
    identity = p.identity()
    if control == "power":
        runtime = prepare_engine(engine, myocardial_power=torch.tensor(1.7, requires_grad=True))
        configured = replace(p, myocardial_backscatter_power=1.7)
    elif control == "rolloff":
        runtime = prepare_engine(engine, receiver_rolloff_hz=torch.tensor(1e6, requires_grad=True))
        configured = replace(p, receive_low_frequency_rolloff_hz=1e6)
    elif control == "screen":
        runtime = prepare_engine(engine, aberration_rms_s=torch.tensor(20e-9, requires_grad=True))
        configured = replace(p, aberration=USAberration(delay_rms_s=20e-9))
    elif control == "attenuation":
        runtime = prepare_engine(
            engine,
            attenuation_db_cm_mhz=torch.tensor(0.55, dtype=torch.float64, requires_grad=True),
        )
        configured = replace(p, attenuation_db_cm_mhz=0.55)
    else:
        runtime = prepare_engine(
            engine,
            reverberation_strength=torch.tensor(0.3, requires_grad=True),
            reverberation_decay=torch.tensor(0.4, requires_grad=True),
        )
        configured = replace(p, reverberation=USReverberation(strength=0.3, decay=0.4))
    reference = USEngine(configured, "cpu", deposit="torch")
    actual = runtime.simulate_transmit(0, q, a, myocardial_mask=mask)
    expected = reference.simulate_transmit(0, q, a, myocardial_mask=mask)
    torch.testing.assert_close(actual, expected, atol=2e-7, rtol=3e-5)
    assert runtime.protocol is engine.protocol
    assert engine.protocol.identity() == identity
    assert engine.delay_screen is None
    assert not hasattr(engine, "tensor_reverberation")


def test_zero_spectral_controls_remain_finite_and_reference_equivalent():
    engine, q, a, mask = fixture()
    power = torch.tensor(0.0, requires_grad=True)
    rolloff = torch.tensor(0.0, requires_grad=True)
    runtime = prepare_engine(engine, myocardial_power=power, receiver_rolloff_hz=rolloff)
    rf = runtime.simulate_transmit(0, q, a, myocardial_mask=mask)
    expected = engine.simulate_transmit(0, q, a, myocardial_mask=mask)
    torch.testing.assert_close(rf, expected, atol=2e-7, rtol=2e-6)
    gradients = torch.autograd.grad(rf.abs().square().sum(), (power, rolloff))
    assert all(torch.isfinite(x) for x in gradients)
    assert gradients[0].abs() > 1e-6
    assert gradients[1] == 0  # all-pass zero endpoint, including its fixed DC branch


def test_live_bandwidth_and_attenuation_power_match_the_configured_pulse_and_rf():
    engine, q, amplitude, mask = fixture()
    bandwidth = torch.tensor(0.74, dtype=torch.float64, requires_grad=True)
    power = torch.tensor(1.3, dtype=torch.float64, requires_grad=True)
    runtime = prepare_engine(engine, fractional_bandwidth=bandwidth, attenuation_power=power)
    reference = USEngine(
        replace(engine.protocol, fractional_bandwidth=0.74, attenuation_power=1.3),
        "cpu",
        deposit="torch",
    )
    torch.testing.assert_close(runtime.class_pulse, reference.class_pulse)
    actual = runtime.simulate_transmit(0, q, amplitude, myocardial_mask=mask)
    expected = reference.simulate_transmit(0, q, amplitude, myocardial_mask=mask)
    torch.testing.assert_close(actual, expected, atol=2e-7, rtol=3e-5)
    gradients = torch.autograd.grad(actual.abs().square().sum(), (bandwidth, power))
    assert all(torch.isfinite(value) and value != 0 for value in gradients)


def test_live_receive_aperture_matches_configured_beamforming_and_seeded_noise():
    from cardioforger.imaging.us.noise import polar

    prototype, _, _, _ = fixture()
    p = replace(prototype.protocol, receive_dynamic_aperture=True)
    engine = USEngine(p, "cpu", deposit="torch")
    f_number = torch.tensor(18.0, dtype=torch.float64, requires_grad=True)
    runtime = prepare_engine(engine, receive_f_number=f_number)
    reference = USEngine(replace(p, receive_f_number=18.0), "cpu", deposit="torch")
    rf = torch.randn(
        (p.elements, engine.samples),
        dtype=torch.complex64,
        generator=torch.Generator().manual_seed(13),
    )
    actual = runtime.beamform(0, rf)
    torch.testing.assert_close(actual, reference.beamform(0, rf))
    draw = polar(runtime, torch.Generator().manual_seed(26), 1.0)
    torch.testing.assert_close(draw, polar(reference, torch.Generator().manual_seed(26), 1.0))
    separately = [
        torch.autograd.grad(out.abs().square().sum(), f_number)[0] for out in (actual, draw)
    ]
    assert all(torch.isfinite(value) and value != 0 for value in separately)


def test_live_aberration_geometry_preserves_the_configured_draw():
    engine, q, _, _ = fixture()
    rms, correlation, depth = torch.tensor(
        [20e-9, 0.0021, 0.0008], dtype=torch.float64, requires_grad=True
    ).unbind()
    runtime = prepare_engine(
        engine,
        aberration_rms_s=rms,
        aberration_correlation_m=correlation,
        aberration_screen_depth_m=depth,
    )
    protocol = replace(
        engine.protocol,
        aberration=USAberration(delay_rms_s=20e-9, correlation_m=0.0021, screen_depth_m=0.0008),
    )
    configured = USEngine(protocol, "cpu", deposit="torch")
    actual = runtime.delay_screen.delay(q, engine.element_x)
    expected = configured.delay_screen.delay(q, configured.element_x)
    torch.testing.assert_close(actual, expected, atol=2e-14, rtol=2e-6)
    gradients = torch.autograd.grad(actual.square().sum(), (rms, correlation, depth))
    assert all(torch.isfinite(value) and value != 0 for value in gradients)


def test_live_elevation_focus_and_waist_match_the_native_profile():
    prototype, points, _, _ = fixture()
    p = replace(prototype.protocol, elevation_profile="gaussian_lens")
    engine = USEngine(p, "cpu", deposit="torch")
    focus = torch.tensor(0.073, dtype=torch.float64, requires_grad=True)
    waist = torch.tensor(0.0016, dtype=torch.float64, requires_grad=True)
    runtime = prepare_engine(engine, elevation_focus_m=focus, elevation_waist_m=waist)
    configured = USEngine(
        replace(p, elevation_focus_m=0.073, elevation_waist_m=0.0016), "cpu", deposit="torch"
    )
    actual = runtime.transmit_receive_lens(0, points)
    torch.testing.assert_close(actual, configured.transmit_receive_lens(0, points))
    gradients = torch.autograd.grad(actual.sum(), (focus, waist))
    assert all(torch.isfinite(value) and value != 0 for value in gradients)


def test_live_focused_transmit_geometry_matches_the_native_beamformer():
    prototype, _, _, _ = fixture()
    p = replace(
        prototype.protocol,
        scheme="focused",
        transmits=3,
        focus_depth_m=0.045,
        focus_model="gaussian_wavefront",
    )
    engine = USEngine(p, "cpu", deposit="torch")
    focus = torch.tensor(0.035, dtype=torch.float64, requires_grad=True)
    span = torch.tensor(21.0, dtype=torch.float64, requires_grad=True)
    runtime = prepare_engine(engine, focus_depth_m=focus, transmit_span_deg=span)
    reference = USEngine(
        replace(p, focus_depth_m=0.035, transmit_span_deg=21.0), "cpu", deposit="torch"
    )
    generator = torch.Generator().manual_seed(31)
    rf = torch.randn((p.elements, engine.samples), dtype=torch.complex64, generator=generator)
    actual = runtime.beamform(0, rf)
    expected = reference.beamform(0, rf)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-7)
    for left, right in zip(
        runtime.scheme.delays_and_apodization(0),
        reference.scheme.delays_and_apodization(0),
        strict=True,
    ):
        torch.testing.assert_close(left, right, rtol=1e-6, atol=1e-12)
    gradients = torch.autograd.grad(actual.abs().square().sum(), (focus, span))
    assert all(torch.isfinite(value) and value != 0 for value in gradients)


def test_zero_delay_screen_keeps_rms_derivative_of_fixed_realization():
    engine, q, _a, _mask = fixture()
    rms = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    screen = prepare_engine(engine, aberration_rms_s=rms).delay_screen
    delay = screen.delay(q, engine.element_x)
    assert torch.equal(delay, torch.zeros_like(delay))
    gradient = torch.autograd.grad(delay.sum(), rms)[0]
    finite_difference = (
        prepare_engine(engine, aberration_rms_s=1e-9).delay_screen.delay(q, engine.element_x).sum()
        / 1e-9
    )
    torch.testing.assert_close(gradient.float(), finite_difference, atol=1e-6, rtol=1e-6)


def test_zero_reverberation_strength_keeps_the_exact_causal_derivative():
    engine, *_ = fixture()
    strength = torch.tensor(0.0, requires_grad=True)
    decay = torch.tensor(0.4, requires_grad=True)
    runtime = prepare_engine(engine, reverberation_strength=strength, reverberation_decay=decay)
    impulses = torch.arange(512).float().reshape(2, 256) / 512
    output = reverberate(impulses, runtime.tensor_reverberation, engine.protocol.sampling_rate_hz)
    assert torch.equal(output, impulses)
    ds, dd = torch.autograd.grad(output.sum(), (strength, decay))
    config = USReverberation(strength=1, decay=0.4)
    expected = (reverberate(impulses, config, engine.protocol.sampling_rate_hz) - impulses).sum()
    torch.testing.assert_close(ds, expected)
    assert dd == 0


def test_zero_attenuation_keeps_nonlinear_harmonic_build_up_derivative():
    original, *_ = fixture()
    p = replace(original.protocol, imaging="tissue_harmonic", attenuation_power=1.1)
    original = USEngine(p, "cpu", deposit="torch")
    control = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    acoustic = prepare_engine(original, attenuation_db_cm_mhz=control)
    ranges = torch.tensor([0.02, 0.05], dtype=torch.float64)
    gain = acoustic.harmonic_build_up(ranges)
    derivative = torch.autograd.grad(gain.sum(), control)[0]
    step = 1e-5
    perturbed = prepare_engine(original, attenuation_db_cm_mhz=step)
    difference = (perturbed.harmonic_build_up(ranges) - gain.detach()).sum() / step
    assert torch.isfinite(derivative) and derivative > 0
    torch.testing.assert_close(derivative, difference, rtol=1e-4, atol=1e-5)


def test_complete_fixed_exposure_acoustic_controls_match_finite_differences():
    engine, q, a, mask = fixture()
    with torch.no_grad():
        exposure = engine.exposure_reference(engine.envelope(engine.image(q, a)))

    def objective(controls):
        runtime = prepare_engine(
            engine,
            myocardial_power=controls[0],
            receiver_rolloff_hz=controls[1] * 1e6,
            aberration_rms_s=controls[2] * 20e-9,
            reverberation_strength=controls[3],
            reverberation_decay=controls[4],
            attenuation_db_cm_mhz=controls[5],
        )
        rf = runtime.simulate_transmit(0, q, a, myocardial_mask=mask)
        envelope = runtime.envelope(runtime.beamform(0, rf))
        display = runtime.bmode(envelope, exposure)
        weights = torch.linspace(0.3, 1.3, display.numel()).reshape(display.shape)
        return (display * weights).square().mean()

    values = torch.tensor([1.4, 1.1, 0.8, 0.3, 0.4, 0.55], requires_grad=True)
    gradient = torch.autograd.grad(objective(values), values)[0]
    assert torch.isfinite(gradient).all() and bool((gradient.abs() > 1e-6).all())
    step = 0.003
    differences = torch.stack(
        [
            (objective(values + axis * step) - objective(values - axis * step)) / (2 * step)
            for axis in torch.eye(len(values))
        ]
    )
    torch.testing.assert_close(gradient, differences, atol=3e-5, rtol=1e-2)
