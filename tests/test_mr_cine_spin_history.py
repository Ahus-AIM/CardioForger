"""Short moving-spin Bloch checks; CUDA fixtures skip explicitly if unavailable."""

import pytest
import torch

from cardioforger.imaging.mr import cine_spin_history as cs
from cardioforger.imaging.mr.tensor_flow import _relax


def fixture(device="cpu", shape=(12, 5, 4)):
    origin = torch.tensor([-0.006, -0.0025, -0.002], device=device, dtype=torch.float64)
    spacing = origin.new_tensor(0.001)
    one = torch.ones(shape, device=device, dtype=origin.dtype)
    source = cs.SpinSource(one, one * 900, one * 80, one * 13, one.new_zeros(3, *shape), one)
    positions = cs.grid_positions(shape, origin, spacing)
    return source, dict(positions_m=positions, origin_m=origin, spacing_m=spacing)


def test_stationary_bloch_reference():
    source, geometry = fixture()
    state = cs.equilibrium(source.pd.shape, device="cpu", dtype=torch.float64)
    state = cs.rf_rotate(state, 55.0, source.excitation_scale, pulse_index=0)
    expected = _relax(state, 1.0, source.t1_ms, source.t2_ms, 1.5, source.frequency_hz)
    actual = cs.advance(state, source, duration_s=0.0015, **geometry)
    torch.testing.assert_close(actual, expected)


def test_constant_velocity_gradient_and_derivatives():
    source, geometry = fixture()
    speed = torch.tensor(0.1, dtype=torch.float64, requires_grad=True)
    velocity = torch.stack((torch.ones_like(source.pd) * speed, source.pd * 0, source.pd * 0))
    source = cs.SpinSource(
        source.pd,
        source.t1_ms,
        source.t2_ms,
        source.frequency_hz * 0,
        velocity,
        source.excitation_scale,
    )
    state = cs.equilibrium(source.pd.shape, device="cpu", dtype=torch.float64)
    state[..., 0] = 1
    gradient = torch.tensor([0.003, 0.0, 0.0], dtype=torch.float64, requires_grad=True)
    dt = 0.00025
    result = cs.advance(state, source, duration_s=dt, gradient_t_m=gradient, **geometry)
    x = geometry["positions_m"][..., 0]
    phase = 267522187.44 * gradient[0] * (x * dt - 0.5 * speed * dt**2)
    expected = torch.complex(phase.cos(), phase.sin()) * torch.exp(-dt * 1000 / source.t2_ms)
    actual = torch.complex(result[..., 0], result[..., 1])
    torch.testing.assert_close(actual[2:-2], expected[2:-2])
    got = torch.autograd.grad(actual[2:-2].imag.sum(), (speed, gradient), retain_graph=True)
    ref = torch.autograd.grad(expected[2:-2].imag.sum(), (speed, gradient))
    for a, b in zip(got, ref, strict=True):
        torch.testing.assert_close(a, b)


def test_fresh_inflow_has_no_coverage_holes():
    source, geometry = fixture()
    source.velocity_m_s[0] = 10
    state = torch.zeros((*source.pd.shape, 3), dtype=torch.float64)
    actual = cs.advance(state, source, duration_s=0.1, **geometry)
    torch.testing.assert_close(actual[..., 2], torch.ones_like(source.pd))
    assert torch.count_nonzero(actual[..., :2]) == 0


def test_checkpoint_retains_controls():
    value = torch.tensor(0.6, requires_grad=True)
    state = torch.tensor(0.7, requires_grad=True)
    out = cs.checkpoint_block(lambda m, c: m * c.sin(), state, value)
    out.backward()
    torch.testing.assert_close(value.grad, state.detach() * value.detach().cos())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_short_history_finite_material_and_velocity_gradients():
    source, geometry = fixture("cuda:0")
    t1 = source.t1_ms.detach().requires_grad_()
    velocity = source.velocity_m_s.detach().requires_grad_()
    source = cs.SpinSource(
        source.pd, t1, source.t2_ms, source.frequency_hz, velocity, source.excitation_scale
    )
    state = cs.equilibrium(source.pd.shape, device="cuda:0", dtype=torch.float64)
    for pulse in range(3):
        state = cs.rf_rotate(state, 55, source.excitation_scale, pulse_index=pulse)
        state = cs.advance(state, source, duration_s=0.003, **geometry)
    cs.echo_signal(state, source, pulse_index=2).abs().sum().backward()
    assert torch.isfinite(t1.grad).all()
    assert torch.isfinite(velocity.grad).all()


def test_rotated_grid_matches_world_gradient():
    source, geometry = fixture()
    rotation = torch.tensor(
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float64
    )
    shape = source.pd.shape
    geometry["positions_m"] = cs.grid_positions(
        shape, geometry["origin_m"], geometry["spacing_m"], rotation
    )
    geometry["rotation"] = rotation
    state = cs.equilibrium(shape, device="cpu", dtype=torch.float64)
    state[..., 0] = 1
    actual = cs.advance(state, source, duration_s=0.001, **geometry)
    expected = _relax(state, 1.0, source.t1_ms, source.t2_ms, 1.0, source.frequency_hz)
    torch.testing.assert_close(actual, expected)


def test_envelope_exact_constant_velocity_carrier_cancellation():
    source, geometry = fixture()
    speed = torch.tensor(0.13, dtype=torch.float64, requires_grad=True)
    velocity = torch.stack((source.pd * speed, source.pd * 0, source.pd * 0))
    source = cs.SpinSource(
        source.pd,
        source.t1_ms,
        source.t2_ms,
        source.frequency_hz * 0,
        velocity,
        source.excitation_scale,
    )
    state = cs.equilibrium(source.pd.shape, device="cpu", dtype=torch.float64)
    state[..., 0] = 1
    gradient = state.new_tensor([0.003, 0, 0])
    moment = state.new_tensor([0.000002, 0, 0])
    dt = 0.00025
    actual = cs.advance(
        state, source, duration_s=dt, gradient_t_m=gradient, carrier_moment_t_s_m=moment, **geometry
    )
    phase = -267522187.44 * (moment[0] + 0.5 * dt * gradient[0]) * speed * dt
    expected = torch.complex(phase.cos(), phase.sin()) * torch.exp(-dt * 1000 / source.t2_ms)
    signal = torch.complex(actual[..., 0], actual[..., 1])
    torch.testing.assert_close(signal[2:-2], expected[2:-2])
    grad = torch.autograd.grad(signal[2:-2].imag.sum(), speed, retain_graph=True)[0]
    ref = torch.autograd.grad(expected[2:-2].imag.sum(), speed)[0]
    torch.testing.assert_close(grad, ref)


def test_continuous_history_checkpoint_and_static_gradient_cancellation():
    source, geometry = fixture()
    flip = torch.tensor(55.0, dtype=torch.float64, requires_grad=True)
    initial = cs.equilibrium(source.pd.shape, device="cpu", dtype=torch.float64)
    gradients = initial.new_zeros(4, 2, 3)
    gradients[:, 0, 0] = 0.01
    gradients[:, 1, 0] = -0.01
    options = dict(
        rf_times_s=torch.arange(4, dtype=torch.float64) * 0.003,
        event_edges_s=(0.0, 0.0015, 0.003),
        gradient_t_m=gradients,
        te_s=0.0015,
        source_at=lambda _: source,
        geometry=geometry,
        flip_deg=flip,
        acquired_pulses=(1, 3),
        readout=lambda signal, source, pulse, time: signal.mean(),
        block_pulses=2,
    )
    out = cs.run_history(initial, **options)
    ref = cs.run_history(
        initial, **{**options, "gradient_t_m": gradients * 0}, checkpoint_history=False
    )
    torch.testing.assert_close(torch.stack(out.readouts), torch.stack(ref.readouts))
    assert out.pulse_indices == (1, 3)
    actual_grad = torch.autograd.grad(torch.stack(out.readouts).abs().sum(), flip)[0]
    reference_grad = torch.autograd.grad(torch.stack(ref.readouts).abs().sum(), flip)[0]
    torch.testing.assert_close(actual_grad, reference_grad)


def test_nonuniform_velocity_envelope_grid_refinement():
    errors = []
    for nx in (12, 48):
        shape = (nx, 3, 3)
        origin = torch.tensor([-0.006, -0.0015, -0.0015], dtype=torch.float64)
        spacing = origin.new_tensor([0.012 / nx, 0.001, 0.001])
        positions = cs.grid_positions(shape, origin, spacing)
        one = torch.ones(shape, dtype=torch.float64)
        x = positions[..., 0]
        velocity = torch.stack((0.05 + 2 * x, one * 0, one * 0))
        source = cs.SpinSource(one, one * 1000, one * 100, one * 0, velocity, one)
        state = cs.equilibrium(shape, device="cpu", dtype=torch.float64)
        state[..., 0] = 1
        gradient = origin.new_tensor([0.003, 0, 0])
        dt = 0.00025
        for step in range(32):
            state = cs.advance(
                state,
                source,
                positions_m=positions,
                origin_m=origin,
                spacing_m=spacing,
                duration_s=dt,
                gradient_t_m=gradient,
                carrier_moment_t_s_m=gradient * (step * dt),
            )
        duration = 32 * dt
        integral = (x + 0.025) * (-torch.expm1(x.new_tensor(-2 * duration))) / 2 - 0.025 * duration
        phase = 267522187.44 * gradient[0] * (integral - duration * x)
        expected = torch.complex(phase.cos(), phase.sin()) * torch.exp(
            -duration * 1000 / source.t2_ms
        )
        actual = torch.complex(state[..., 0], state[..., 1])
        interior = x.abs() < 0.002
        errors.append(float((actual[interior] - expected[interior]).abs().mean()))
    assert errors[1] < errors[0] / 2


def test_fp64_geometry_with_fp32_source_state():
    source, geometry = fixture()
    source = cs.SpinSource(
        *(
            value.float()
            for value in (
                source.pd,
                source.t1_ms,
                source.t2_ms,
                source.frequency_hz,
                source.velocity_m_s,
                source.excitation_scale,
            )
        )
    )
    state = cs.equilibrium(source.pd.shape, device="cpu")
    state = cs.rf_rotate(state, 55, source.excitation_scale, pulse_index=0)
    actual = cs.advance(state, source, duration_s=0.0015, **geometry)
    expected = _relax(state, 1.0, source.t1_ms, source.t2_ms, 1.5, source.frequency_hz)
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, expected)
