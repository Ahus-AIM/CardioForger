"""Independent harmonic limits and combined point-element/source controls."""

import weakref

import pytest
import torch
from imaging_support import devices
from test_imaging_us import small_protocol

from cardioforger.imaging.us.engine import USEngine, alpha_np_m
from cardioforger.imaging.us.harmonic_propagation import (
    _available_device_bytes,
    _carrier_drives,
    _carrier_fields,
    _envelope_compensation,
    _transmit_block_width,
    carrier_coefficients,
    generation_build_up,
)
from cardioforger.imaging.us.pressure_boundary import PressureBoundarySources
from cardioforger.imaging.us.propagation import USAberration, USReverberation
from cardioforger.imaging.us.realism import USRealism
from cardioforger.imaging.us.realism_paths import HomogeneousShadowPaths
from cardioforger.imaging.us.realism_propagation import PropagationOperator


def engine(device="cpu", **changes):
    values = dict(
        elements=4,
        transmits=1,
        lines=3,
        samples_axial=16,
        imaging="tissue_harmonic",
        attenuation_model="power_law",
        spectrum_support="full",
        scheme="focused",
        focus_depth_m=0.05,
        focus_model="gaussian_wavefront",
        realism=USRealism(physical_transmit=1, pressure_boundary=1),
    )
    values.update(changes)
    return USEngine(small_protocol(**values), device, deposit="torch")


def test_generation_build_up_does_not_double_count_fundamental_attenuation():
    for power in (1.0, 1.5):
        e = engine(attenuation_power=power)
        r = torch.tensor([0.01, 0.04, 0.09], dtype=torch.float64)
        a1 = alpha_np_m(e.protocol, e.protocol.center_frequency_hz)
        a2 = alpha_np_m(e.protocol, e.protocol.receive_frequency_hz)
        actual = torch.exp(-2 * a1 * r) * generation_build_up(e, r)
        expected = torch.exp(-a2 * r) * e.harmonic_build_up(r)
        assert torch.allclose(actual, expected, rtol=1e-10, atol=1e-12)


def test_physical_harmonic_squares_the_coherent_field_before_receiving():
    e = engine(elements=2)
    q = torch.tensor([[0.0, 0.0, 0.05]])
    delay = torch.zeros((1, 2), dtype=torch.float64)
    chief = torch.zeros(1, dtype=torch.float64)
    shadow = torch.ones((1, 3))
    e.scheme.delays_and_apodization = lambda _tx: (torch.zeros(2), torch.ones(2))
    constructive = carrier_coefficients(e, 0, q, delay, chief, shadow)[0]
    half_cycle = 0.5 / e.protocol.center_frequency_hz
    e.scheme.delays_and_apodization = lambda _tx: (
        torch.tensor([0.0, half_cycle], dtype=torch.float64),
        torch.ones(2),
    )
    cancelled = carrier_coefficients(e, 0, q, delay, chief, shadow)[0]
    # A linear field at 2f would make these two drives constructive. Squaring
    # the physical fundamental field instead preserves its destructive null.
    assert constructive.abs().item() > 0.01
    assert cancelled.abs().item() < constructive.abs().item() * 1e-20


def test_pressure_keeps_incident_halfspaces_separate_before_harmonic_generation():
    e = engine(elements=2)
    e.scheme.delays_and_apodization = lambda _tx: (torch.zeros(2), torch.ones(2))
    q = torch.tensor([[0.0, 0.0, 0.05]])
    delay, chief, shadow = torch.zeros((1, 2)), torch.zeros(1), torch.ones((1, 3))
    whole = carrier_coefficients(e, 0, q, delay, chief, shadow)[0]
    positive, negative = carrier_coefficients(
        e, 0, q, delay, chief, shadow, torch.tensor([[1.0, 0.0, 0.0]])
    )
    assert torch.allclose(positive, negative, rtol=1e-7, atol=1e-10)
    assert torch.allclose(positive + negative, whole / 2, rtol=1e-7, atol=1e-10)


@pytest.mark.parametrize("device", devices())
@pytest.mark.parametrize("finite_echoes", [False, True])
@pytest.mark.parametrize("live_filter", [False, True])
def test_harmonic_spectrum_transpose_matches_torch_for_multiple_tiles(
    device, finite_echoes, live_filter
):
    from cardioforger.imaging.us.harmonic_receiver import (
        _HarmonicSpectrumAdjoint,
        _receiver_spectrum,
    )

    generator = torch.Generator(device=device).manual_seed(7)
    options = dict(device=device, dtype=torch.complex64, generator=generator)
    bank = torch.randn((2, 3, 64, 19), **options).requires_grad_()
    cp = torch.randn((3, 26), **options)
    transfer, weighting = (torch.randn((26,), **options) for _ in range(2))
    inputs = (bank,)
    if live_filter:
        transfer = transfer.real.contiguous()
        inputs += tuple(x.requires_grad_() for x in (cp, transfer, weighting))
    echoes = (USReverberation(strength=0.27, delay_s=1e-6), 20e6, 2) if finite_echoes else None
    wanted = _receiver_spectrum(bank, cp, transfer, weighting, echoes)
    actual = _HarmonicSpectrumAdjoint.apply(bank, cp, transfer, weighting, echoes)
    cotangent = torch.randn(actual.shape, **options)
    got = torch.autograd.grad(actual, inputs, cotangent)
    expected = torch.autograd.grad(wanted, inputs, cotangent)
    torch.testing.assert_close(actual, wanted)
    torch.testing.assert_close(got[0], expected[0], rtol=2e-5, atol=2e-6)
    for value, target in zip(got[1:], expected[1:], strict=True):
        torch.testing.assert_close(value, target, rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize("device", devices())
@pytest.mark.parametrize("pressure", (False, True))
def test_batched_carrier_matches_point_element_sum(device, pressure):
    e = engine(device, elements=32, transmits=7, lines=7, transmit_span_deg=40)
    generator = torch.Generator(device=device).manual_seed(421)
    q = torch.randn((41, 3), generator=generator, device=device) * 0.01
    q[:, 2] += 0.06
    delay = torch.randn((41, 32), generator=generator, device=device).double() * 20e-9
    chief = delay.mean(dim=1)
    shadow = torch.rand((41, 33), generator=generator, device=device)
    vectors = torch.randn(q.shape, generator=generator, device=device) if pressure else None
    actual = _carrier_fields(e, q, delay, shadow, _carrier_drives(e), vectors)
    build_up = generation_build_up(e, q.double().norm(dim=-1))
    reference = []
    for tx in range(e.scheme.count):
        reference.extend(carrier_coefficients(e, tx, q, delay, chief, shadow, vectors))
    estimate = []
    for tx in range(e.scheme.count):
        compensation = _envelope_compensation(e, tx, q, chief, build_up)
        estimate.extend(
            field[:, tx].to(torch.complex128).square() * compensation for field in actual
        )
    expected = torch.stack(reference)
    error = torch.stack(estimate) - expected
    assert error.norm() < 1e-6 * expected.norm()


def test_available_cache_memory_respects_allocator_and_device(monkeypatch):
    monkeypatch.setattr(
        torch.cuda,
        "memory_stats",
        lambda device: {
            "reserved_bytes.all.current": 350,
            "allocated_bytes.all.current": 240,
            "inactive_split_bytes.all.current": 10,
        },
    )
    monkeypatch.setattr(torch.cuda, "get_per_process_memory_fraction", lambda device: 0.5)
    for free, expected in [(500, 250), (60, 160)]:
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device, free=free: (free, 1000))
        assert _available_device_bytes("cuda") == expected


def test_carrier_block_width_reserves_cache_and_balances_last_block():
    assert _transmit_block_width(72, 10, 3000, 600) == 72
    assert _transmit_block_width(72, 10, 1500, 600) == 24
    assert _transmit_block_width(72, 10, 650, 600) == 1
    assert _transmit_block_width(72, 10, 400, 600) == 1
    assert _transmit_block_width(72, 0, 1500, 600) == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("limited_memory", [False, True])
@torch.no_grad()
def test_fused_receiver_preserves_native_channel_rf(monkeypatch, limited_memory):
    monkeypatch.delenv("CARDIAC_US_HARMONIC_DEVICE_POINT_CACHE_BYTES", raising=False)
    monkeypatch.delenv("CARDIAC_US_HARMONIC_HOST_CACHE_BYTES", raising=False)
    if limited_memory:
        monkeypatch.setattr(
            "cardioforger.imaging.us.harmonic_propagation._available_device_bytes",
            lambda device: 800_000,
        )
    transmits = 17 if limited_memory else 3
    e = engine(
        "cuda",
        elements=16,
        transmits=transmits,
        lines=transmits,
        transmit_span_deg=40,
        myocardial_backscatter_power=3.9,
        aberration=USAberration(delay_rms_s=20e-9),
        reverberation=USReverberation(strength=0.15),
        realism=USRealism(physical_transmit=1, pressure_boundary=1, receive_shadow=1),
    )
    generator = torch.Generator(device=e.device).manual_seed(94)
    q = 0.007 * torch.randn((2000, 3), generator=generator, device=e.device)
    q[:, 2] += 0.043
    a = torch.randn(len(q), generator=generator, device=e.device)
    a[1000:] = 0
    mask = (torch.arange(len(q), device=e.device) < 1000) & (q[:, 0] > 0)
    vectors = 0.1 * torch.randn((1000, 3), generator=generator, device=e.device)
    payload = PressureBoundarySources(1000, vectors)
    op = PropagationOperator(e, shadow_provider=HomogeneousShadowPaths())

    def frame():
        return op.prepare_frame(
            q,
            a,
            myocardial_mask=mask,
            pressure_boundary=payload,
            pre_shadow_amplitude=a,
            pre_shadow_pressure=payload,
        )

    fused, reference = frame(), frame()
    assert fused.fused_receiver
    if limited_memory:
        assert fused.point_cache is not None
        assert 1 < fused.transmit_block_size < e.scheme.count
    else:
        assert fused.aligned_receive_paths and fused.transmit_block_size == e.scheme.count
    reference.fused_receiver = reference.carrier_fields_enabled = False
    for tx in range(e.scheme.count):
        actual, expected = fused.simulate_transmit(tx), reference.simulate_transmit(tx)
        assert torch.isfinite(actual).all()
        assert (actual - expected).norm() < 5e-6 * expected.norm()


def combined_frame(e, device):
    q = torch.tensor([[0.001, 0.0, 0.04], [-0.002, 0.0, 0.055]], device=device)
    a = torch.tensor([0.7, 0.0], device=device)
    w = torch.tensor([[0.0, 0.0, 0.12]], device=device)
    payload = PressureBoundarySources(1, w)
    op = PropagationOperator(e, shadow_provider=HomogeneousShadowPaths())
    frame = op.prepare_frame(
        q,
        a,
        myocardial_mask=torch.tensor([True, False], device=device),
        pressure_boundary=payload,
        pre_shadow_amplitude=a,
        pre_shadow_pressure=payload,
    )
    return frame


@pytest.mark.parametrize("device", devices())
@pytest.mark.parametrize("elements", (4, 17))
def test_combined_harmonic_preserves_spectrum_pressure_and_receiver_controls(device, elements):
    e = engine(
        device,
        elements=elements,
        myocardial_backscatter_power=3.9,
        realism=USRealism(physical_transmit=1, pressure_boundary=1, receive_shadow=1),
    )
    frame = combined_frame(e, device)
    result = frame.simulate_transmit(0)
    assert result.shape == (elements, e.samples) and torch.isfinite(result).all()
    assert result.abs().max() > 0
    assert frame.formation["scalar"]["failures"] == [0, 0]
    assert frame.formation["pressure"]["failures"] == [0, 0]
    assert frame.cache_bytes == 0 and not frame.cache
    frequencies = (
        torch.arange(e.samples // 2 + 1, device=device) * e.protocol.sampling_rate_hz / e.samples
    )
    power = torch.fft.fft(result, dim=-1)[:, : len(frequencies)].abs().square().sum(0)
    centre = float((power * frequencies).sum() / power.sum())
    assert 4e6 < centre < 6e6
    if device != "cpu":
        reference = combined_frame(
            engine(
                elements=elements,
                myocardial_backscatter_power=3.9,
                realism=USRealism(physical_transmit=1, pressure_boundary=1, receive_shadow=1),
            ),
            "cpu",
        ).simulate_transmit(0)
        relative = (result.cpu().to(reference.dtype) - reference).norm() / reference.norm()
        assert float(relative) < 1e-5


def test_ordinary_source_amplitude_gradient_survives_harmonic_composition():
    e = engine()
    q = torch.tensor([[0.001, 0.0, 0.04]])
    amplitude = torch.tensor([0.7], requires_grad=True)
    op = PropagationOperator(e)
    result = op.prepare_frame(q, amplitude).simulate_transmit(0)
    loss = result.abs().square().sum()
    (derivative,) = torch.autograd.grad(loss, amplitude)
    assert torch.allclose(derivative, 2 * loss.detach() / amplitude.detach(), rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_native_harmonic_autograd_routes_through_fused_receiver():
    e = engine("cuda", myocardial_backscatter_power=1.1)
    q = torch.tensor([[0.001, 0.0, 0.04], [-0.002, 0.001, 0.055]], device="cuda")
    q.requires_grad_()
    a = torch.tensor([0.7, 0.1], device="cuda", requires_grad=True)
    w = torch.tensor([[0.02, 0.01, 0.12]], device="cuda", requires_grad=True)
    payload = PressureBoundarySources(1, w)
    op = PropagationOperator(e)
    frame = op.prepare_frame(q, a, pressure_boundary=payload)
    assert frame.fused_receiver
    actual = frame.simulate_transmit(0)
    grads = torch.autograd.grad(actual.abs().square().sum(), (q, a, w))
    assert all(grad.is_cuda and torch.isfinite(grad).all() and grad.any() for grad in grads)
    reference = op.prepare_frame(q, a, pressure_boundary=payload)
    reference.fused_receiver = False
    expected = reference.simulate_transmit(0)
    torch.testing.assert_close(actual, expected.to(actual), rtol=1e-4, atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_tensor_harmonic_display_replays_transmits_without_changing_gradients(monkeypatch):
    import torch.utils.checkpoint

    from cardioforger.imaging.us.tensor_scene import TensorUSFrame

    e = engine("cuda", transmits=2)
    q = torch.tensor([[0.001, 0.002, 0.04]], device="cuda", requires_grad=True)
    a = torch.tensor([0.7], device="cuda", requires_grad=True)
    with torch.no_grad():
        frame = PropagationOperator(e).prepare_frame(q.detach(), a.detach())
        nominal = TensorUSFrame(e, frame, q.detach(), a.detach(), a.detach(), None, None, None)
        exposure = 2 * nominal.render(torch.ones((), device="cuda")).envelope.amax()
    assert float(exposure) > 0

    def run():
        frame = PropagationOperator(e).prepare_frame(q, a)
        tensor_frame = TensorUSFrame(e, frame, q, a, a, None, None, None)
        result = tensor_frame.render(exposure)
        loss = (result.polar.abs() / exposure).square().sum()
        return result.bmode.detach(), torch.autograd.grad(loss, (q, a))

    actual, gradients = run()
    monkeypatch.setattr(
        torch.utils.checkpoint, "checkpoint", lambda operation, tx, **options: operation(tx)
    )
    expected, reference_gradients = run()
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-7)
    for gradient, reference in zip(gradients, reference_gradients, strict=True):
        assert torch.isfinite(gradient).all() and gradient.any()
        torch.testing.assert_close(gradient, reference, rtol=1e-4, atol=1e-6)


def test_receiver_workspace_releases_without_waiting_for_cyclic_gc():
    frame = combined_frame(engine(), "cpu")
    receiver = frame._receiver_operator()
    reference = weakref.ref(receiver)
    del receiver
    # A receiver -> callback -> receiver cycle would retain pressure normals
    # and the entire per-frame source cache across pulse/frame transitions.
    assert reference() is None


def test_harmonic_shadow_requires_qualified_law_not_old_anatomy_name():
    from types import SimpleNamespace

    from cardioforger.imaging.us.realism_paths import ThoraxShadowPaths

    for name in ("anatomy", "thorax"):
        layer = SimpleNamespace(name=name)
        paths = ThoraxShadowPaths(layer, [0, 0, 0], torch.eye(3), 0, 2.5e6, {}, 0)
        with pytest.raises(NotImplementedError, match="qualified one-way frequency law"):
            paths.at_frequency(5e6)
    layer = SimpleNamespace(linear_frequency_shadow_qualified=True)
    paths = ThoraxShadowPaths(layer, [0, 0, 0], torch.eye(3), 0, 2.5e6, {}, 0)
    assert paths.at_frequency(5e6).frequency == 5e6
    assert paths.frequency == 2.5e6


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
        ),
    ],
)
@pytest.mark.parametrize("cache_kind", ["host", "device"])
def test_lossless_host_geometry_cache_preserves_exact_values_and_guard(
    monkeypatch, device, cache_kind
):
    monkeypatch.setenv("CARDIAC_US_HARMONIC_HOST_CACHE_BYTES", str(1 << 20))
    monkeypatch.setenv(
        "CARDIAC_US_HARMONIC_DEVICE_POINT_CACHE_BYTES",
        str(1 << 20) if cache_kind == "device" else "0",
    )
    e = engine(device=device, aberration=USAberration(delay_rms_s=20e-9))
    e.harmonic_geometry_cache_bytes = 0
    frame = combined_frame(e, device)
    q = frame.scalar[0]
    expected = frame._query(q)
    actual = frame._query(q)
    assert frame.point_cache.statistics["computed"] == 1
    assert frame.point_cache.statistics[cache_kind + "_hits"] == 1
    assert frame.host_cache_bytes <= 1 << 20
    for a, b in zip(actual, expected, strict=True):
        assert torch.equal(a, b)
    # The optional host store changes storage only; source fitting still rejects.
    e2 = engine(device=device, aberration=USAberration(delay_rms_s=20e-9))
    e2.harmonic_geometry_cache_bytes = 0
    monkeypatch.setenv("CARDIAC_US_HARMONIC_HOST_CACHE_BYTES", "0")
    monkeypatch.setenv("CARDIAC_US_HARMONIC_DEVICE_POINT_CACHE_BYTES", "0")
    reference = combined_frame(e2, device)
    assert torch.equal(frame.simulate_transmit(0), reference.simulate_transmit(0))


def test_host_store_does_not_enable_unqualified_harmonic_fitting(monkeypatch):
    monkeypatch.setenv("CARDIAC_US_HARMONIC_HOST_CACHE_BYTES", str(1 << 20))
    e = engine()
    with pytest.raises(NotImplementedError, match="fixed-geometry fitting cache"):
        PropagationOperator(e, fixed_geometry=object()).prepare_frame(
            torch.tensor([[0.0, 0.0, 0.04]]), torch.ones(1)
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("pressure", [False, True])
@pytest.mark.parametrize("cached_ranges", [False, True])
@pytest.mark.parametrize("live_attenuation", [False, True])
def test_harmonic_receiver_vjp_matches_torch_deposition(pressure, cached_ranges, live_attenuation):
    from types import SimpleNamespace

    from cardioforger.imaging.us.harmonic_receiver import form_harmonic_receiver
    from cardioforger.imaging.us.realism_propagation import _kb_correction, _kb_lut

    e = engine("cuda", myocardial_backscatter_power=1.1)
    p = e.protocol
    alpha, sigma_slope = e.alpha_np_m, e.alpha_slope_np_m_hz * e.sigma
    attenuation = None
    if live_attenuation:
        attenuation = torch.tensor(
            [alpha * 0.95, sigma_slope * 1.05], device="cuda", requires_grad=True
        )
        e.tensor_harmonic_attenuation = attenuation
        alpha, sigma_slope = attenuation.unbind()
    q = torch.tensor([[0.001, 0.002, 0.041]], device="cuda", requires_grad=True)
    amplitude = torch.tensor(
        [[0.02, 0.03, 0.12]] if pressure else [0.7], device="cuda", requires_grad=True
    )
    coefficients = tuple(
        torch.tensor([value], device="cuda", requires_grad=True)
        for value in ([0.7 + 0.2j, -0.4 + 0.8j] if pressure else [0.7 + 0.2j])
    )
    lens = torch.tensor([0.9], device="cuda", requires_grad=True)
    path = torch.tensor([0.047], device="cuda", requires_grad=True)
    delay = torch.full(
        (1, p.elements), 1e-8, device="cuda", dtype=torch.float64, requires_grad=True
    )
    chief = torch.full((1,), 2e-8, device="cuda", dtype=torch.float64, requires_grad=True)
    shadow = torch.full((1, p.elements + 1), 0.8, device="cuda", requires_grad=True)
    delta = (
        q[:, None].double()
        - torch.stack(
            (e.element_x, torch.zeros_like(e.element_x), torch.zeros_like(e.element_x)), dim=-1
        )[None]
    )
    actual_range = delta.norm(dim=-1)
    ranges = actual_range.detach().requires_grad_() if cached_ranges else None
    if cached_ranges:
        delay = (
            (ranges.detach() / p.speed_of_sound_m_s + delay.detach()) * (2 * p.sampling_rate_hz)
        ).requires_grad_()
    mask = torch.tensor([True], device="cuda")
    frame = SimpleNamespace(engine=e, operator=None, chunk=16)
    actual = form_harmonic_receiver(
        frame, q, amplitude, mask, coefficients, path, lens, (delay, chief, shadow, ranges), None
    )

    distance = ranges if cached_ranges else actual_range
    total = path[:, None].double() + distance
    factor = (
        lens[:, None]
        * shadow[:, 1:]
        * torch.exp(-alpha * total.float() + 0.5 * (sigma_slope * total.float()).square())
    )
    if not cached_ranges:
        directivity = p.receive_frequency_hz * p.element_width_m / p.speed_of_sound_m_s
        factor = factor * torch.sinc(directivity * delta[..., 0].float() / distance.float())
        factor = factor * (0.05 / distance.float())
    centre = (
        delay
        + (path.double() / p.speed_of_sound_m_s + chief)[:, None] * (2 * p.sampling_rate_hz)
        + 6
        if cached_ranges
        else (total / p.speed_of_sound_m_s + delay + chief[:, None]) * (2 * p.sampling_rate_hz) + 6
    )
    base = (centre - 3).ceil().long()
    taps = base[..., None] + torch.arange(6, device="cuda")
    lut = _kb_lut(q.device)
    lut_index = ((taps - centre[..., None]).float().abs() * ((len(lut) - 1) / 3)).clamp(
        max=len(lut) - 1
    )
    i = lut_index.long().clamp(max=len(lut) - 2)
    weights = lut[i] + (lut[i + 1] - lut[i]) * (lut_index - i)
    x = (total.float() / e.max_path_m).clamp(0, 1) * (e.classes - 1)
    lower = x.long().clamp(max=e.classes - 2)
    up = x - lower
    if pressure:
        direction = (-delta / distance[..., None]).float()
        projection = (direction * amplitude[:, None]).sum(-1)
        # The test geometry hits the side selected by the first carrier.
        assert bool((projection < 0).all())
        derivative = (projection * factor) * coefficients[0][:, None]
        physical = [
            derivative
            / (2 * torch.pi * p.receive_frequency_hz / p.speed_of_sound_m_s * distance).float(),
            derivative,
        ]
        # The rejected side is present in the graph with an exact zero derivative.
        physical[0] = physical[0] + 0 * coefficients[1][:, None]
        channel_ids = [0, 1]
    else:
        physical = [factor * amplitude[:, None] * coefficients[0][:, None]]
        channel_ids = [1]

    samples = 2 * e.samples
    frequency, correction = _kb_correction(e)
    bank = torch.zeros((2, e.classes, p.elements, samples), dtype=torch.complex64, device="cuda")
    elements = torch.arange(p.elements, device="cuda")[None, :, None]
    for value, channel in zip(physical, channel_ids, strict=True):
        for offset, weight in enumerate((1 - up, up)):
            indices = (channel * e.classes + lower + offset)[..., None] * p.elements + elements
            indices = indices * samples + taps
            bank = (
                bank.flatten()
                .index_add(
                    0, indices.flatten(), (value[..., None] * weight[..., None] * weights).flatten()
                )
                .view_as(bank)
            )
    spectrum = torch.fft.fft(bank, dim=-1)[..., : len(frequency)]
    transfer = (
        1j * frequency / p.receive_frequency_hz
        if pressure
        else e.myocardial_transfer[: len(frequency)]
    )
    expected = (
        (spectrum[0] + spectrum[1] * transfer.to(spectrum.dtype)) * e.class_pulse[:, None]
    ).sum(0) * correction
    torch.testing.assert_close(actual, expected, rtol=3e-4, atol=1e-5)
    generator = torch.Generator(device="cuda").manual_seed(3)
    cotangent = torch.randn(actual.shape, dtype=actual.dtype, device="cuda", generator=generator)
    args = (q, amplitude, *coefficients, lens, path, delay, chief, shadow)
    if ranges is not None:
        args = (*args, ranges)
    if attenuation is not None:
        args = (*args, attenuation)
    actual_grad = torch.autograd.grad(actual, args, cotangent)
    expected_grad = torch.autograd.grad(expected, args, cotangent, materialize_grads=True)
    for got, want in zip(actual_grad, expected_grad, strict=True):
        assert torch.isfinite(got).all()
        scale = want.abs().amax().clamp_min(1e-6)
        assert (got - want).abs().amax() / scale < 2e-3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_harmonic_receiver_gradient_is_additive_across_adjoint_groups(monkeypatch):
    from types import SimpleNamespace

    from cardioforger.imaging.us import harmonic_receiver

    e = engine("cuda")
    frame = SimpleNamespace(engine=e, operator=None, chunk=1)
    q = torch.tensor([[0.001, 0.002, 0.041], [-0.003, 0.003, 0.049]], device="cuda")
    q.requires_grad_()
    amplitude = torch.tensor([0.7, -0.4], device="cuda", requires_grad=True)
    coefficients = torch.tensor([0.2 + 0.3j, -0.4 + 0.2j], device="cuda", requires_grad=True)
    shadow = torch.ones((2, e.protocol.elements + 1), device="cuda", requires_grad=True)
    delay = torch.zeros((2, e.protocol.elements), device="cuda", dtype=torch.float32)
    chief = torch.zeros(2, device="cuda", dtype=torch.float32)
    shared = tuple(
        (delay[row], chief[row], shadow[row], None, None) for row in (slice(0, 1), slice(1, 2))
    )
    mask = torch.tensor([True, False], device="cuda")
    path = torch.full((2,), 0.049, device="cuda")
    lens = torch.full((2,), 0.9, device="cuda")

    def evaluate():
        band = harmonic_receiver.form_harmonic_receiver(
            frame,
            q,
            amplitude,
            mask,
            (coefficients,),
            path,
            lens,
            None,
            None,
            shared_path_tiles=shared,
        )
        return torch.autograd.grad(band.abs().square().sum(), (q, amplitude, coefficients, shadow))

    together = evaluate()
    monkeypatch.setattr(harmonic_receiver, "_DEPOSIT_GROUP_CHUNKS", 1)
    separately = evaluate()
    torch.testing.assert_close(separately, together)
