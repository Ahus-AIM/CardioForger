"""Piecewise derivatives of unchanged ultrasound deposition and aperture models."""

from dataclasses import replace

import pytest
import torch
from test_imaging_us import small_protocol

from cardioforger.imaging.us import adjoint, fused, pressure_fused
from cardioforger.imaging.us.engine import USEngine
from cardioforger.imaging.us.pressure_boundary import PressureBoundarySources
from cardioforger.imaging.us.propagation import DelayScreen, USAberration
from cardioforger.imaging.us.protocol import USSurfaces
from cardioforger.imaging.us.realism import USRealism

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA ultrasound adjoint kernels")


def scene(device, *, pressure=False, screen=False):
    p = small_protocol(
        elements=5,
        transmits=1,
        lines=3,
        samples_axial=8,
        depth_m=0.06,
        scheme="plane_wave",
        elevation_profile="uniform",
        attenuation_model="power_law",
        attenuation_db_cm_mhz=0.3,
        surfaces=USSurfaces(enabled=True, reflection_polarity="signed_chief_ray"),
        realism=USRealism(pressure_boundary=1 if pressure else 0),
        aberration=USAberration(delay_rms_s=20e-9 if screen else 0),
    )
    q = torch.tensor(
        [[0.0007, 0.0003, 0.029731], [-0.0012, 0.0002, 0.043217], [0.0015, -0.0004, 0.052193]],
        device=device,
    )
    amplitude = torch.tensor([0.7, -0.3, 0.9], device=device)
    vectors = torch.tensor(
        [[0.02, 0.01, -0.15], [-0.03, 0.02, -0.11], [0.01, 0.01, -0.13]], device=device
    )
    return p, q, amplitude, vectors


def constant_values(engine):
    p = engine.protocol
    return (
        p.speed_of_sound_m_s,
        p.sampling_rate_hz,
        p.receive_frequency_hz * p.element_width_m / p.speed_of_sound_m_s,
        0.05,
        engine.alpha_np_m,
        engine.alpha_slope_np_m_hz * engine.sigma,
        engine.max_path_m,
        int(engine.attenuation_model == "power_law"),
    )


@pytest.mark.parametrize("pressure", [False, True])
@pytest.mark.parametrize("screen", [False, True])
def test_receive_objective_matches_independent_torch_deposition(pressure, screen):
    """CPU reference controls run even where CUDA is explicitly unavailable."""
    p, q, a, vectors = scene("cpu", pressure=pressure, screen=screen)
    e = USEngine(p, "cpu", deposit="torch")
    q.requires_grad_()
    a.requires_grad_()
    vectors.requires_grad_()
    path, gain, lens = e.transmit_path_and_gain(0, q)
    ex = e.element_x
    incident = e.scheme.incident_direction(0, q)
    gain = gain * lens * (q[:, 2] > 0) * (1 if pressure else a)
    delay = e.delay_screen.delay(q, ex.new_zeros(1))[:, 0] if screen else None
    raw = e._deposit_torch(
        0, q, torch.ones_like(a) if pressure else a, pressure_vectors=vectors if pressure else None
    )
    upstream = torch.sin(torch.arange(raw.numel()) * 0.31)
    kref = 2 * torch.pi * p.center_frequency_hz / p.speed_of_sound_m_s
    inputs = (
        q,
        path,
        gain,
        ex,
        vectors if pressure else None,
        incident if pressure else None,
        delay,
    )
    objective = adjoint._receive_objective(
        inputs, (e.samples, e.classes, constant_values(e), kref, e.delay_screen, None), upstream
    )
    expected = (raw * upstream).sum()
    torch.testing.assert_close(objective, expected, rtol=5e-6, atol=1e-5)
    variables = (q, vectors) if pressure else (q, a)
    actual_grad = torch.autograd.grad(objective, variables, retain_graph=True)
    expected_grad = torch.autograd.grad(expected, variables)
    for actual, reference in zip(actual_grad, expected_grad, strict=True):
        torch.testing.assert_close(actual, reference, rtol=1e-4, atol=0.02)


@CUDA
@pytest.mark.parametrize("pressure", [False, True])
@pytest.mark.parametrize("screen", [False, True])
@pytest.mark.parametrize("power", [False, True])
def test_fused_engine_forward_and_adjoint_match_torch(pressure, screen, power, monkeypatch):
    monkeypatch.setattr(adjoint, "_ADJOINT_PAIRS", 8)
    device = "cuda:1" if torch.cuda.device_count() > 1 else "cuda:0"
    p, q, amplitude, vectors = scene(device, pressure=pressure, screen=screen)
    if not power:
        p = replace(p, attenuation_model="centre_frequency")
    candidate = USEngine(p, device, deposit="fused", fused_chunk=2, receive_accumulation="binned")
    reference = USEngine(p, device, deposit="torch", chunk=2)
    variables = (
        (q.requires_grad_(), vectors.requires_grad_())
        if pressure
        else (q.requires_grad_(), amplitude.requires_grad_())
    )
    payload = PressureBoundarySources(0, vectors) if pressure else None
    a = torch.zeros_like(amplitude) if pressure else amplitude
    actual = candidate.simulate_transmit(0, q, a, pressure_boundary=payload)
    expected = reference.simulate_transmit(0, q, a, pressure_boundary=payload)
    torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-6)
    upstream = torch.polar(
        torch.ones_like(actual.real),
        torch.arange(actual.numel(), device=device).reshape(actual.shape) * 0.17,
    )
    actual_grad = torch.autograd.grad((actual.conj() * upstream).real.sum(), variables)
    expected_grad = torch.autograd.grad((expected.conj() * upstream).real.sum(), variables)
    for derivative, target in zip(actual_grad, expected_grad, strict=True):
        torch.testing.assert_close(derivative, target, rtol=0.003, atol=0.02)
    assert candidate._receive_workspace is None  # gradients bypass untracked binned writes


@CUDA
@pytest.mark.parametrize("pressure", [False, True])
def test_direct_deposition_directional_finite_difference(pressure):
    device = "cuda:1" if torch.cuda.device_count() > 1 else "cuda:0"
    q = torch.tensor([[0.002, 0.001, 0.03113]], device=device, requires_grad=True)
    path = torch.tensor([0.02573], device=device, requires_grad=True)
    gain = torch.tensor([0.7], device=device, requires_grad=True)
    ex = torch.tensor([-0.001, 0.001], device=device, requires_grad=True)
    vector = torch.tensor([[0.04, 0.02, -0.15]], device=device, requires_grad=True)
    incident = torch.tensor([[0.0, 0.0, 1.0]], device=device, requires_grad=True)
    inputs = (q, path, gain, ex, vector, incident) if pressure else (q, path, gain, ex)
    directions = [torch.ones_like(x) for x in inputs]
    # Physical geometry changes stay well within one temporal/class/visibility cell.
    directions[0] *= 0.01
    directions[1] *= 0.01
    directions[3] *= 0.01
    samples, classes = 256, 3
    constants = (1540.0, 2e6, 0.4, 0.05, 6.0, 2.0, 0.2, 1)
    channels = 2 if pressure else 1
    upstream = torch.sin(torch.arange(channels * classes * 2 * samples, device=device) * 0.37)

    def evaluate(values):
        out = torch.zeros_like(upstream)
        options = dict(samples=samples, classes=classes, constants=constants)
        if pressure:
            qq, pp, gg, xx, vv, ii = values
            return pressure_fused.deposit_pressure_impulses(
                out, qq, pp, gg, vv, ii, xx, reference_wavenumber=10000.0, **options
            )
        return fused.deposit_impulses(out, *values, **options)

    derivative = torch.autograd.grad((evaluate(inputs) * upstream).sum(), inputs)
    analytic = sum((g * d).sum() for g, d in zip(derivative, directions, strict=True))
    step = 2e-4
    with torch.no_grad():
        plus = evaluate([x + step * d for x, d in zip(inputs, directions, strict=True)])
        minus = evaluate([x - step * d for x, d in zip(inputs, directions, strict=True)])
        finite = ((plus - minus) * upstream).sum() / (2 * step)
    torch.testing.assert_close(analytic, finite, rtol=0.005, atol=0.001)
    if pressure:
        assert torch.count_nonzero(derivative[-1]) == 0


@CUDA
def test_aperture_all_tensor_inputs_and_empty_gradients(monkeypatch):
    monkeypatch.setattr(adjoint, "_ADJOINT_PAIRS", 3)
    device = "cuda:1" if torch.cuda.device_count() > 1 else "cuda:0"
    q = torch.tensor(
        [[0.0012, 0.0005, 0.0427], [-0.0011, -0.0003, 0.0513]], device=device, requires_grad=True
    )
    ex = torch.tensor([-0.001, 0.0, 0.001], device=device, requires_grad=True)
    delay = torch.tensor([1e-8, 2e-8, 3e-8], device=device, requires_grad=True)
    apod = torch.tensor([0.4, 1.0, 0.7], device=device, requires_grad=True)
    constants = (10000.0, 1540.0, 0.4, 0.05, 2.1)
    options = dict(
        zip(("wavenumber", "speed", "directivity", "reference", "scale"), constants, strict=True)
    )
    actual = fused.aperture_field(q, ex, delay, apod, **options)
    expected = adjoint._aperture(q, ex, delay, apod, constants)
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
    actual_grad = torch.autograd.grad(actual.sum(), (q, ex, delay, apod))
    expected_grad = torch.autograd.grad(expected.sum(), (q, ex, delay, apod))
    for derivative, target in zip(actual_grad, expected_grad, strict=True):
        torch.testing.assert_close(derivative, target, rtol=2e-4, atol=0.01)
    direction = torch.tensor([[0.01, 0.02, -0.01], [-0.01, 0.01, 0.02]], device=device)
    step = 1e-4
    with torch.no_grad():
        finite = (
            fused.aperture_field(q + step * direction, ex, delay, apod, **options).sum()
            - fused.aperture_field(q - step * direction, ex, delay, apod, **options).sum()
        ) / (2 * step)
    torch.testing.assert_close((actual_grad[0] * direction).sum(), finite, rtol=0.02, atol=0.002)
    empty = q[:0]
    output = fused.aperture_field(empty, ex, delay, apod, **options)
    gradients = torch.autograd.grad(output.sum(), (q, ex, delay, apod))
    assert all(torch.count_nonzero(g) == 0 for g in gradients)


def test_unsupported_constant_and_screen_gradients_fail_explicitly():
    with pytest.raises(ValueError, match="fixed constants"):
        adjoint.fixed_parameters([torch.tensor(1540.0, requires_grad=True)])
    screen = DelayScreen(USAberration(delay_rms_s=20e-9), "cpu")
    screen.frequency.requires_grad_()
    with pytest.raises(ValueError, match="screen parameters"):
        adjoint.fixed_parameters([], screen)


@CUDA
def test_no_grad_forward_uses_original_kernels_and_binned_path():
    device = "cuda:1" if torch.cuda.device_count() > 1 else "cuda:0"
    p, q, a, _ = scene(device)
    direct = USEngine(p, device, deposit="fused", receive_accumulation="direct")
    binned = USEngine(p, device, deposit="fused", receive_accumulation="binned")
    q.requires_grad_()
    a.requires_grad_()
    with torch.no_grad():
        actual = binned.simulate_transmit(0, q, a)
        expected = direct.simulate_transmit(0, q, a)
    assert binned._receive_workspace is not None
    assert not actual.requires_grad
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    path = q[:, 2].detach()
    constants = (1540.0, 2e6, 0.4, 0.05, 6.0, 2.0, 0.2, 1)
    options = dict(samples=256, classes=3, constants=constants)
    original = torch.zeros(3 * len(direct.element_x) * 256, device=device)
    tracked = torch.zeros_like(original)
    fused._deposit_impulses(original, q.detach(), path, a.detach(), direct.element_x, **options)
    fused.deposit_impulses(tracked, q, path, a, direct.element_x, **options)
    assert tracked.requires_grad
    assert torch.equal(tracked, original)


@CUDA
@pytest.mark.parametrize("scheme", ["diverging_wave", "plane_wave", "focused"])
@pytest.mark.parametrize("harmonic", [False, True])
def test_production_image_to_log_display_loss_preserves_source_gradients(scheme, harmonic):
    """Compound, beamform, envelope, scan conversion and log display stay connected."""
    device = "cuda:1" if torch.cuda.device_count() > 1 else "cuda:0"
    p, q, amplitude, _ = scene(device)
    p = replace(
        p,
        scheme=scheme,
        transmits=2,
        transmit_span_deg=10.0,
        focus_depth_m=0.04 if scheme == "focused" else 0.0,
        imaging="tissue_harmonic" if harmonic else "fundamental",
        samples_axial=32,
        lines=9,
        pixels_per_mm=0.5,
    )
    production = USEngine(p, device)
    reference = USEngine(p, device, deposit="torch")
    assert production.deposit == "fused"
    q.requires_grad_()
    amplitude.requires_grad_()
    expected_envelope = reference.envelope(reference.image(q, amplitude))
    # Exposure is an explicit fixed measurement, independent of trial parameters.
    exposure = expected_envelope.detach().amax() * 2
    expected = reference.bmode(expected_envelope, exposure)
    actual = production.bmode(production.envelope(production.image(q, amplitude)), exposure)
    torch.testing.assert_close(actual, expected, rtol=0.002, atol=1e-4)
    weight = torch.sin(torch.arange(actual.numel(), device=device).reshape(actual.shape) * 0.31)
    loss = (actual * weight).sum() / actual.numel()
    expected_loss = (expected * weight).sum() / expected.numel()
    derivative = torch.autograd.grad(loss, (q, amplitude), retain_graph=True)
    target = torch.autograd.grad(expected_loss, (q, amplitude))
    for value, control in zip(derivative, target, strict=True):
        assert torch.isfinite(value).all()
        assert torch.count_nonzero(value) > 0
        torch.testing.assert_close(value, control, rtol=0.01, atol=0.002)
    # One representative complete-path FD supplements all six independent
    # all-component Torch adjoints above; low-level geometry FD has separate tests.
    if scheme != "focused" or not harmonic:
        return
    # Use a fixed bright pixel for independent FD: weak harmonic tails magnify
    # float32 rounding in submicrometre geometry perturbations of a global log loss.
    bright = actual.detach().flatten().argmax()
    bright_derivative = torch.autograd.grad(actual.flatten()[bright], (q, amplitude))
    directions = (
        q.new_tensor([[0.003, -0.001, 0.002], [-0.002, 0.001, -0.003], [0.001, 0.002, -0.001]]),
        amplitude.new_tensor([0.3, -0.2, 0.1]),
    )
    step = 1e-4

    def display_objective(points, source):
        envelope = production.envelope(production.image(points, source))
        return production.bmode(envelope, exposure).flatten()[bright]

    with torch.no_grad():
        plus = display_objective(q + step * directions[0], amplitude + step * directions[1])
        minus = display_objective(q - step * directions[0], amplitude - step * directions[1])
        finite = (plus - minus) / (2 * step)
    analytic = sum((g * d).sum() for g, d in zip(bright_derivative, directions, strict=True))
    torch.testing.assert_close(analytic, finite, rtol=0.03, atol=0.0002)
