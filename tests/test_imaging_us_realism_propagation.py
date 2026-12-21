"""Small independent channel/path controls for experimental propagation composition."""

from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch
from test_imaging_us import small_protocol

from cardioforger.imaging.us.engine import USEngine
from cardioforger.imaging.us.propagation import USAberration, USReverberation
from cardioforger.imaging.us.realism_paths import MyocardialPaths
from cardioforger.imaging.us.realism_propagation import (
    PropagationOperator,
    finite_strip_response,
)


def engine(device="cpu", **kw):
    p = small_protocol(
        elements=4,
        transmits=2,
        lines=3,
        samples_axial=16,
        spectrum_support="full",
        attenuation_model="power_law",
        scheme="focused",
        focus_depth_m=0.05,
        focus_model="gaussian_wavefront",
        **kw,
    )
    return USEngine(p, device, deposit="torch")


def sources(device="cpu"):
    return torch.tensor([[0.001, 0.0, 0.04]], device=device), torch.tensor([-0.7], device=device)


def test_exact_zero_strength_bypass_and_source_cache():
    e = engine()
    q, a = sources()
    op = PropagationOperator(e, NS())
    assert torch.equal(op.simulate_transmit(0, q, a), e.simulate_transmit(0, q, a))
    frame = op._last[1]
    op.simulate_transmit(1, q, a)
    assert op._last[1] is frame
    a.mul_(2)
    op.simulate_transmit(0, q, a)
    assert op._last[1] is not frame


def test_continuous_physical_pair_independent_formula():
    e = engine()
    q, a = sources()
    frame = PropagationOperator(e, NS(physical_transmit=1)).prepare_frame(q, a)
    j, k = 0, 3
    points = q.numpy().astype(float)[0]
    x = e.element_x.numpy().astype(float)
    radius = np.linalg.norm(points[None] - np.c_[x, np.zeros((4, 2))], axis=1)
    port = np.sinc(
        e.protocol.receive_frequency_hz
        * e.protocol.element_width_m
        / 1540
        * (points[0] - x)
        / radius
    ) * (0.05 / radius)
    total = radius[j] + radius[k]
    f = np.arange(e.samples // 2 + 1) * e.protocol.sampling_rate_hz / e.samples
    position = total / e.max_path_m * 7
    lower = min(int(position), 6)
    upper = position - lower
    pulse = (1 - upper) * e.class_pulse.numpy()[lower] + upper * e.class_pulse.numpy()[lower + 1]
    expected = (
        float(a[0])
        * port[j]
        * port[k]
        * np.exp(-e.alpha_np_m * total + 0.5 * (e.alpha_slope_np_m_hz * e.sigma * total) ** 2)
        * pulse
        * np.exp(-2j * np.pi * f * total / 1540)
    )
    assert np.linalg.norm(frame.FMC[j, k].numpy() - expected) / np.linalg.norm(expected) < 1e-12
    assert torch.equal(frame.FMC, frame.FMC.transpose(0, 1))


def test_reciprocal_material_delay_and_independent_shadow_strength():
    e = engine()
    q, a = sources()
    base = PropagationOperator(e, NS(physical_transmit=1)).prepare_frame(q, a)
    delta = torch.tensor([[-3.0, -1.0, -2.0, -4.0]], dtype=torch.float64) * 1e-8
    material = PropagationOperator(
        e,
        NS(physical_transmit=1, myocardial_delay=1),
        delay_provider=lambda q, x: torch.cat([delta[:, :1], delta], dim=1),
    ).prepare_frame(q, a)
    f = (
        torch.arange(e.samples // 2 + 1, dtype=torch.float64)
        * e.protocol.sampling_rate_hz
        / e.samples
    )
    expected = base.FMC * torch.exp(
        -2j * torch.pi * (delta[0, :, None] + delta[0, None, :])[:, :, None] * f
    )
    assert (
        torch.linalg.vector_norm(material.FMC - expected) / torch.linalg.vector_norm(expected)
        < 1e-12
    )
    S = torch.tensor([[0.5, 0.2, 0.4, 0.6, 0.8]])
    shadowed = PropagationOperator(
        e, NS(physical_transmit=1, receive_shadow=1), shadow_provider=lambda q, x: S
    ).prepare_frame(q, a * 0.25, pre_shadow_amplitude=a)
    expected = base.FMC * S[0, 1:, None, None] * S[0, None, 1:, None]
    assert (
        torch.linalg.vector_norm(shadowed.FMC - expected) / torch.linalg.vector_norm(expected)
        < 1e-12
    )
    with pytest.raises(ValueError, match="Pre-shadow"):
        PropagationOperator(
            e, NS(physical_transmit=1, receive_shadow=1), shadow_provider=lambda q, x: S
        ).prepare_frame(q, a)


def test_existing_screen_and_reverberation_not_ignored():
    q, a = sources()
    e = engine()
    plain = PropagationOperator(e, NS(physical_transmit=1)).prepare_frame(q, a)
    configured = engine(
        aberration=USAberration(delay_rms_s=20e-9), reverberation=USReverberation(strength=0.15)
    )
    after = PropagationOperator(configured, NS(physical_transmit=1)).prepare_frame(q, a)
    delay = configured.delay_screen.delay(q, configured.element_x).double()[0]
    f = (
        torch.arange(e.samples // 2 + 1, dtype=torch.float64)
        * e.protocol.sampling_rate_hz
        / e.samples
    )
    echo = configured.protocol.reverberation
    step = round(echo.delay_s * e.protocol.sampling_rate_hz) / e.protocol.sampling_rate_hz
    train = 1 + sum(
        echo.strength
        * (1 - echo.decay)
        * echo.decay ** (n - 1)
        * torch.exp(-2j * torch.pi * f * n * step)
        for n in range(1, echo.echoes + 1)
    )
    expected = (
        plain.FMC
        * torch.exp(-2j * torch.pi * (delay[:, None] + delay[None, :])[:, :, None] * f)
        * train
    )
    assert (
        torch.linalg.vector_norm(after.FMC - expected) / torch.linalg.vector_norm(expected) < 1e-12
    )


class Payload:
    source_start = 0

    def __init__(self, W):
        self.coefficient_vectors = W

    def validate(self, q):
        assert self.coefficient_vectors.shape == q.shape


def test_pressure_element_illumination_is_directed_and_not_BSC_coloured():
    e = engine(myocardial_backscatter_power=3.9)
    q, a = sources()
    W = torch.tensor([[0.1, 0.2, 1.0]])
    payload = Payload(W)
    frame = PropagationOperator(e, NS(physical_transmit=1)).prepare_frame(
        q, torch.zeros_like(a), pressure_boundary=payload
    )
    assert not torch.equal(frame.FMC, frame.FMC.transpose(0, 1))
    flat = engine()
    other = PropagationOperator(flat, NS(physical_transmit=1)).prepare_frame(
        q, torch.zeros_like(a), pressure_boundary=payload
    )
    assert torch.equal(frame.FMC, other.FMC)
    with pytest.raises(ValueError, match="Pressure rows"):
        PropagationOperator(e, NS()).prepare_frame(
            q, a, myocardial_mask=torch.ones(1, dtype=torch.bool), pressure_boundary=payload
        )


def cube():
    vertices = torch.tensor(
        [
            [-0.01, -0.01, 0.02],
            [0.01, -0.01, 0.02],
            [0.01, 0.01, 0.02],
            [-0.01, 0.01, 0.02],
            [-0.01, -0.01, 0.04],
            [0.01, -0.01, 0.04],
            [0.01, 0.01, 0.04],
            [-0.01, 0.01, 0.04],
        ],
        dtype=torch.float64,
    )
    cells = torch.tensor(
        [[0, 1, 2, 6], [0, 2, 3, 6], [0, 3, 7, 6], [0, 7, 4, 6], [0, 4, 5, 6], [0, 5, 1, 6]]
    )
    return vertices, cells


def test_native_union_path_grid_is_explicit_approximation_and_exact_reference():
    v, c = cube()
    provider = MyocardialPaths(v, c, path_step_m=0.005)
    q = torch.tensor([[0.0, 0.0, 0.06]])
    x = torch.tensor([0.0])
    exact = provider.exact(q, x)
    expected = 0.02 * (1 / 1580 - 1 / 1540)
    assert float(exact[0, 0]) == pytest.approx(expected, abs=1e-18)
    assert torch.allclose(provider(q, x), exact, atol=1e-18, rtol=0)
    assert provider.metadata["approximation"] is True
    zero = MyocardialPaths(v, c, path_step_m=0.005, myocardial_speed_m_s=1540)
    assert torch.count_nonzero(zero(q, x)) == 0


def test_finite_strip_reference_fixed_focus_and_native_pending():
    f = np.array([0.0, 2.5e6, 10e6])
    q = np.array([[0.0, 0.0, 0.08]])
    Q = finite_strip_response(q, np.array([0.0]), f)
    assert np.max(abs(Q - 1)) < 1e-12
    q = np.array([[0.001, 0.003, 0.05], [0.001, -0.003, 0.05]])
    Q = finite_strip_response(q, np.array([0.0]), f)
    assert np.max(abs(Q[0] - Q[1])) < 1e-12
    with pytest.raises(NotImplementedError, match="small-cloud"):
        PropagationOperator(engine(), NS(finite_elevation=1))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Root-owned small CUDA qualification")
def test_small_cuda_formation_vs_continuous_and_pressure():
    q, a = sources()
    cpu = engine()
    expected = PropagationOperator(cpu, NS(physical_transmit=1)).prepare_frame(q, a).FMC
    gpu = engine("cuda:0")
    actual = (
        PropagationOperator(gpu, NS(physical_transmit=1))
        .prepare_frame(q.cuda(), a.cuda())
        .FMC.cpu()
    )
    assert torch.linalg.vector_norm(actual - expected) / torch.linalg.vector_norm(expected) < 1e-5
    assert (
        torch.max(
            torch.linalg.vector_norm(actual - expected, dim=-1)
            / torch.linalg.vector_norm(expected, dim=-1)
        )
        < 1e-5
    )
    W = torch.tensor([[0.0, 0.0, 1.0]])
    expected = (
        PropagationOperator(cpu, NS(physical_transmit=1))
        .prepare_frame(q, a * 0, pressure_boundary=Payload(W))
        .FMC
    )
    actual = (
        PropagationOperator(gpu, NS(physical_transmit=1))
        .prepare_frame(q.cuda(), a.cuda() * 0, pressure_boundary=Payload(W.cuda()))
        .FMC.cpu()
    )
    assert torch.linalg.vector_norm(actual - expected) / torch.linalg.vector_norm(expected) < 1e-5


def test_gaussian_material_strength_adds_declared_chief_and_RX_legs():
    e = engine()
    q, a = sources()
    delta = -7e-9
    plain = PropagationOperator(e, NS()).prepare_frame(q, a)._form_reference(0)[0]
    operator = PropagationOperator(
        e,
        NS(myocardial_delay=1),
        delay_provider=lambda q, x: torch.full((len(q), len(x)), delta, dtype=torch.float64),
    )
    changed = operator.prepare_frame(q, a)._form_reference(0)[0]
    f = (
        torch.arange(e.samples // 2 + 1, dtype=torch.float64)
        * e.protocol.sampling_rate_hz
        / e.samples
    )
    expected = plain * torch.exp(-2j * torch.pi * f * 2 * delta)
    assert torch.linalg.vector_norm(changed - expected) / torch.linalg.vector_norm(expected) < 1e-12


def test_physical_drive_synthesis_matches_explicit_sum():
    e = engine()
    q, a = sources()
    frame = PropagationOperator(e, NS(physical_transmit=1)).prepare_frame(q, a)
    d, w = e.scheme.delays_and_apodization(1)
    f = (
        torch.arange(e.samples // 2 + 1, dtype=torch.float64)
        * e.protocol.sampling_rate_hz
        / e.samples
    )
    band = (
        w.double()[:, None, None]
        / w.double().sum()
        * torch.exp(-2j * torch.pi * d.double()[:, None, None] * f)
        * frame.FMC
    ).sum(0)
    expected = torch.fft.ifft(
        torch.nn.functional.pad(band, (0, e.samples - band.shape[-1])), dim=-1
    )
    assert torch.equal(frame.simulate_transmit(1), expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Root-owned short CUDA path control")
def test_sampled_native_path_cuda_matches_same_grid_CPU():
    v, c = cube()
    q = torch.tensor([[0.0, 0.0, 0.06], [0.006, 0.0, 0.035]])
    x = torch.tensor([-0.004, 0.0, 0.004])
    cpu = MyocardialPaths(v, c, path_step_m=0.005)
    gpu = MyocardialPaths(v.cuda(), c.cuda(), path_step_m=0.005)
    result = gpu(q.cuda(), x.cuda()).cpu()
    assert torch.allclose(result, cpu(q, x), rtol=0, atol=1e-18)


def test_boundary_chords_closed_union_inside_endpoints_and_overlap():
    v, c = cube()
    q = torch.tensor(
        [[0.003, 0.004, 0.06], [0.002, 0.003, 0.03], [0.01, 0.01, 0.06], [0.0, 0.0, 0.0]]
    )
    x = torch.tensor([-0.004, 0.0, 0.004])
    boundary = MyocardialPaths(v, c, backend="boundary")
    exact = MyocardialPaths(v, c, backend="tetrahedral").exact(q, x)
    assert torch.allclose(boundary(q, x), exact, atol=1e-18, rtol=0)
    assert boundary.metadata["closed_oriented_chain"]
    # Two closed native components overlap geometrically: integratepositivewinding,
    # notsigned-length multiplicity. Their union chord is30mm, not40mm.
    shift = torch.tensor([0.0, 0.0, 0.01])
    vv = torch.cat([v, v + shift])
    cc = torch.cat([c, c + len(v)])
    overlapping = MyocardialPaths(vv, cc, backend="boundary")
    ray = torch.tensor([[0.003, 0.004, 0.06]])
    reference = MyocardialPaths(vv, cc, backend="tetrahedral").exact(ray, torch.tensor([0.0]))
    assert torch.allclose(overlapping(ray, torch.tensor([0.0])), reference, atol=1e-18, rtol=0)
    assert overlapping.metadata["maximum_winding_observed"] == 2


def test_boundary_refuses_uncancellable_duplicate_native_cells():
    v, c = cube()
    with pytest.raises(ValueError, match="shared faces"):
        MyocardialPaths(v, torch.cat([c, c]), backend="boundary")


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Root-owned bounded exactboundary CUDA qualification"
)
def test_boundary_cuda_vs_independent_tetrahedral_union():
    v, c = cube()
    q = torch.tensor([[0.003, 0.004, 0.06], [0.002, 0.003, 0.03], [0.01, 0.01, 0.06]])
    x = torch.tensor([-0.004, 0.0, 0.004])
    provider = MyocardialPaths(v.cuda(), c.cuda(), backend="boundary")
    result = provider(q.cuda(), x.cuda()).cpu()
    expected = MyocardialPaths(v, c, backend="tetrahedral").exact(q, x)
    assert torch.allclose(result, expected, rtol=0, atol=1e-18)


def test_boundary_origin_inside_needs_forward_crossings_beyond_endpoint():
    v, c = cube()
    v = v - torch.tensor([0.0, 0.0, 0.03])
    q = torch.tensor([[0.003, 0.004, 0.04], [0.002, 0.003, 0.005]])
    x = torch.tensor([0.0])
    boundary = MyocardialPaths(v, c, backend="boundary")
    expected = MyocardialPaths(v, c, backend="tetrahedral").exact(q, x)
    assert torch.allclose(boundary(q, x), expected, atol=1e-18, rtol=0)
