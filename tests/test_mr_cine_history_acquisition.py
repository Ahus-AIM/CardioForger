"""Periodic source interpolation and physical FFT/gradient sign checks."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cardioforger.imaging.mr.cine_history_acquisition import (
    PreparedSpinBank,
    acquire_cine_history,
)
from cardioforger.imaging.mr.cine_schedule import SegmentedCineSchedule
from cardioforger.imaging.mr.cine_spin_history import SpinSource, grid_positions
from cardioforger.imaging.mr.gradient_phase import (
    GAMMA_RAD_PER_T_S,
    balanced_cartesian_gradient_events,
    rectangular_gradient_moments,
)
from cardioforger.imaging.mr.tensor_acquisition import grid_coordinates


def fixture(device="cpu", matrix=(8, 8), speed=0.0, dtype=torch.float64):
    nx, ny, nz = max(matrix[1] + 20, 28), max(matrix[0] + 20, 28), 4
    shape = nx, ny, nz
    origin = torch.tensor([-0.0085, -0.0085, -0.002], device=device, dtype=dtype)
    spacing = origin.new_tensor(0.001)
    positions = grid_positions(shape, origin, spacing)
    one = torch.ones((3, *shape), device=device, dtype=dtype)
    x, y = positions[..., 0], positions[..., 1]
    pd = one * (1 + 30 * x + 20 * y)
    velocity = one.new_zeros((3, 3, *shape))
    velocity[:, 0] = speed
    source = SpinSource(pd, one * 900, one * 80, one * 0, velocity, one)
    bank = PreparedSpinBank(one.new_tensor([0.004, 0.028, 0.052]), source, 0.048, 0.004)
    axis_x = torch.arange(matrix[1], device=device, dtype=dtype) * 0.001
    axis_y = torch.arange(matrix[0], device=device, dtype=dtype) * 0.001
    yy, xx = torch.meshgrid(axis_y, axis_x, indexing="ij")
    points = torch.stack((xx, yy, xx * 0), -1)[None]
    geometry = dict(origin_m=origin, spacing_m=spacing, positions_m=positions)
    coords = grid_coordinates(points, origin, spacing, shape)
    protocol = SimpleNamespace(
        sequence="bssfp_flow",
        matrix=matrix,
        fov_m=(matrix[0] * 0.001, matrix[1] * 0.001),
        phases=1,
        tr_ms=3.0,
        te_ms=1.5,
        flip_deg=55.0,
        cine_history=SimpleNamespace(zero_fill_factor=1),
    )
    return bank, protocol, geometry, coords, points


def single_pulse_schedule(ny=8, ky=5):
    # Partial schedule is intentional: one selected line, the remainder zero.
    return SegmentedCineSchedule(
        np.array([0.0]),
        np.array([0.0015]),
        np.array([0.0055]),
        np.array([0]),
        np.array([ky]),
        np.array([0]),
        0.048,
        0.004,
        0,
        1,
        ny,
        1,
    )


def test_periodic_bank_interpolation_and_parameter_gradient():
    bank, *_ = fixture()
    scale = torch.tensor(1.2, dtype=torch.float64, requires_grad=True)
    source = bank.sources
    temporal_pd = source.pd * source.pd.new_tensor([1.0, 2.0, 4.0])[:, None, None, None]
    bank = PreparedSpinBank(
        bank.times_s,
        SpinSource(
            temporal_pd * scale,
            source.t1_ms,
            source.t2_ms,
            source.frequency_hz,
            source.velocity_m_s,
            source.excitation_scale,
        ),
        bank.period_s,
        bank.source_start_s,
    )
    bank.validate()
    a, b = (
        bank.at(torch.tensor(0.012, dtype=torch.float64)),
        bank.at(torch.tensor(0.060, dtype=torch.float64)),
    )
    torch.testing.assert_close(a.pd, b.pd)
    a.pd.sum().backward()
    torch.testing.assert_close(a.pd, source.pd[0] * 1.5 * scale)
    torch.testing.assert_close(scale.grad, source.pd[0].sum() * 1.5)


def test_physical_encoded_integral_matches_selected_fft_row():
    bank, protocol, geometry, coords, points = fixture()
    schedule = single_pulse_schedule()
    result = acquire_cine_history(
        bank,
        protocol,
        geometry=geometry,
        slab_coordinates=coords,
        axes_world=torch.eye(3, dtype=torch.float64),
        schedule=schedule,
        checkpoint_history=False,
    )
    ky_index = 5
    ky = (ky_index - 4) / protocol.fov_m[0]
    amplitudes, starts, ends = balanced_cartesian_gradient_events(
        torch.tensor(-ky, dtype=torch.float64), -8 / protocol.fov_m[1]
    )
    keep = starts < 0.0015
    moment, _ = rectangular_gradient_moments(
        amplitudes[keep], starts[keep], ends[keep].clamp_max(0.0015)
    )
    spatial_phase = GAMMA_RAD_PER_T_S * (points[0] @ moment)
    # First RF at equilibrium has real demodulated transverse sin(alpha).
    pd = 1 + 30 * points[0, ..., 0] + 20 * points[0, ..., 1]
    image = pd * np.sin(np.deg2rad(55)) * np.exp(-1.5 / 80)
    physical_integral = (image * torch.exp(1j * spatial_phase)).sum() / 8
    actual = result.acquisition.kspace[0, 0, 0, 1, 0]
    torch.testing.assert_close(actual, physical_integral, atol=2e-8, rtol=2e-6)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda:0",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"),
        ),
    ],
)
def test_translating_phantom_velocity_phase_and_scanner_gradients(device):
    bank, protocol, geometry, coords, _ = fixture(device, matrix=(1, 8), speed=0.1)
    # A linearly translating PD phantom is represented exactly by this bank.
    t = (bank.times_s - bank.source_start_s).reshape(3, 1, 1, 1)
    pd = (bank.sources.pd - 30 * 0.1 * t).detach().requires_grad_()
    s = bank.sources
    bank = PreparedSpinBank(
        bank.times_s,
        SpinSource(pd, s.t1_ms, s.t2_ms, s.frequency_hz, s.velocity_m_s, s.excitation_scale),
        bank.period_s,
        bank.source_start_s,
    )
    schedule = single_pulse_schedule(1, 0)
    options = dict(
        geometry=geometry,
        slab_coordinates=coords,
        axes_world=torch.eye(3, device=device, dtype=torch.float64),
        schedule=schedule,
    )
    flip = torch.tensor(55.0, device=device, dtype=torch.float64, requires_grad=True)
    moving = acquire_cine_history(bank, protocol, flip_deg=flip, **options)
    still = PreparedSpinBank(
        bank.times_s,
        SpinSource(pd, s.t1_ms, s.t2_ms, s.frequency_hz, s.velocity_m_s * 0, s.excitation_scale),
        bank.period_s,
        bank.source_start_s,
    )
    baseline = acquire_cine_history(still, protocol, flip_deg=flip, **options)
    amplitudes, starts, ends = balanced_cartesian_gradient_events(
        torch.zeros((), device=device, dtype=torch.float64), -8 / protocol.fov_m[1]
    )
    keep = starts < 0.0015
    _, moment1 = rectangular_gradient_moments(
        amplitudes[keep], starts[keep], ends[keep].clamp_max(0.0015), reference_time_s=0.0015
    )
    expected_phase = GAMMA_RAD_PER_T_S * moment1[0] * 0.1
    a = moving.acquisition.kspace[0, 0, 0, 0, 0]
    b = baseline.acquisition.kspace[0, 0, 0, 0, 0]
    torch.testing.assert_close(a / b, torch.exp(1j * expected_phase), atol=2e-8, rtol=2e-6)
    moving.acquisition.cine.square().sum().backward()
    assert torch.isfinite(pd.grad).all() and pd.grad.abs().sum() > 0
    assert torch.isfinite(flip.grad) and flip.grad.abs() > 0


def test_streamed_rows_own_only_row_storage_and_retain_coil_gradients(monkeypatch):
    import cardioforger.imaging.mr.cine_history_acquisition as acquisition

    bank, protocol, geometry, coords, _ = fixture(matrix=(32, 32))
    schedule = single_pulse_schedule(32, 17)
    sensitivities = torch.ones((2, 32, 32), dtype=torch.complex128, requires_grad=True)
    original = acquisition.run_history
    checked = []

    def inspect_history(*args, readout, **kwargs):
        def inspect_row(*readout_args):
            row = readout(*readout_args)
            assert row.shape == (2, 32)
            # A plain slice retains 2*32*32 complex elements. Every streamed
            # row must instead own exactly 2*32, also in the autograd path.
            assert row.untyped_storage().nbytes() == row.numel() * row.element_size()
            checked.append(row.numel())
            return row

        return original(*args, readout=inspect_row, **kwargs)

    monkeypatch.setattr(acquisition, "run_history", inspect_history)
    result = acquire_cine_history(
        bank,
        protocol,
        geometry=geometry,
        slab_coordinates=coords,
        axes_world=torch.eye(3, dtype=torch.float64),
        schedule=schedule,
        sensitivities=sensitivities,
        checkpoint_history=False,
    )
    result.acquisition.kspace.abs().square().sum().backward()
    assert checked == [64]
    assert torch.isfinite(sensitivities.grad).all()
    assert sensitivities.grad.abs().sum() > 0


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.float64])
def test_row_only_readout_matches_complete_complex_acquisition_and_gradients(
    monkeypatch, state_dtype
):
    import cardioforger.imaging.mr.cine_history_acquisition as acquisition

    bank, protocol, geometry, coords, _ = fixture(matrix=(8, 8), speed=0.07, dtype=state_dtype)
    generator = torch.Generator().manual_seed(339)
    maps = torch.randn((3, 8, 8), dtype=torch.complex128, generator=generator).requires_grad_()
    flip = torch.tensor(53.0, dtype=torch.float64, requires_grad=True)
    times = np.arange(4) * 0.003
    schedule = SegmentedCineSchedule(
        times,
        times + 0.0015,
        0.004 + times + 0.0015,
        np.zeros(4, dtype=np.int64),
        np.array([5, -1, 2, 0]),
        np.zeros(4, dtype=np.int64),
        0.048,
        0.004,
        0,
        1,
        8,
        1,
    )
    noise = torch.randn((1, 3, 1, 8, 8), dtype=torch.complex128, generator=generator)
    keep = torch.tensor([True, False, True, True, True, False, True, True])
    options = dict(
        geometry=geometry,
        slab_coordinates=coords,
        axes_world=torch.eye(3, dtype=torch.float64),
        schedule=schedule,
        sensitivities=maps,
        noise=noise,
        sigma=0.03,
        keep_lines=keep,
        flip_deg=flip,
        checkpoint_history=False,
    )
    original_history = acquisition.run_history

    def use_graph_readout(*args, readout, **kwargs):
        def selected(signal, source, pulse, time):
            return readout.graph_readout(signal, readout.graph_rows[pulse])

        return original_history(*args, readout=selected, **kwargs)

    monkeypatch.setattr(acquisition, "run_history", use_graph_readout)
    actual = acquire_cine_history(bank, protocol, **options)

    class FullFFTReadout:
        def __init__(self, matrix, *, device, dtype):
            # The reference uses no phase table; expose empty owned storage for
            # the graph-input lifetime contract without sharing production math.
            self.weights = torch.empty(0, device=device, dtype=dtype)

        def __call__(self, image, sensitivities, row):
            return torch.fft.fft2(image[None] * sensitivities, norm="ortho")[:, row].clone()

    monkeypatch.setattr(acquisition, "FourierRowReadout", FullFFTReadout)
    expected = acquire_cine_history(bank, protocol, **options)
    torch.testing.assert_close(actual.acquisition.kspace, expected.acquisition.kspace)
    torch.testing.assert_close(actual.acquisition.cine, expected.acquisition.cine)
    torch.testing.assert_close(actual.final_state, expected.final_state, rtol=0, atol=0)
    assert actual.schedule.metadata() == expected.schedule.metadata()
    actual_loss = actual.acquisition.kspace.abs().square().sum()
    expected_loss = expected.acquisition.kspace.abs().square().sum()
    for a, b in zip(
        torch.autograd.grad(actual_loss, (maps, flip)),
        torch.autograd.grad(expected_loss, (maps, flip)),
        strict=True,
    ):
        torch.testing.assert_close(a, b)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_block_local_vjp_preserves_material_flip_slab_and_coil_gradients(monkeypatch, device):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from dataclasses import replace

    from cardioforger.imaging.mr import cine_block_adjoint

    bank, protocol, geometry, coordinates, _ = fixture(device=device, dtype=torch.float32)
    geometry["spacing_m"] = 0.001
    scale = torch.tensor(0.93, requires_grad=True, device=device)
    flip = torch.tensor(55.0, requires_grad=True, device=device)
    coords = coordinates.detach().requires_grad_()
    coils = torch.ones(
        (1, *protocol.matrix), dtype=torch.complex64, requires_grad=True, device=device
    )
    bank = replace(bank, sources=replace(bank.sources, t2_ms=bank.sources.t2_ms * scale))
    protocol.flip_deg = flip
    options = dict(
        geometry=geometry,
        slab_coordinates=coords,
        axes_world=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        sensitivities=coils,
        startup_cycles=0,
        lines_per_segment=2,
        block_pulses=2,
    )
    monkeypatch.setattr(cine_block_adjoint, "eligible", lambda *a: False)
    reference = acquire_cine_history(bank, protocol, **options).acquisition.cine
    want = torch.autograd.grad(
        reference.square().sum(), (scale, flip, coords, coils), retain_graph=True
    )
    monkeypatch.setattr(cine_block_adjoint, "eligible", lambda *a: True)
    actual = acquire_cine_history(bank, protocol, **options).acquisition.cine
    got = torch.autograd.grad(actual.square().sum(), (scale, flip, coords, coils))
    torch.testing.assert_close(actual, reference, atol=0, rtol=0)
    for candidate, expected in zip(got, want, strict=True):
        torch.testing.assert_close(candidate, expected, atol=2e-6, rtol=2e-6)
