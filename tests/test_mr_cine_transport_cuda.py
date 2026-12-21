"""Original-discretization checks for fused cine inference kernels."""

import pytest
import torch
from mr_cine_transport_reference import reference_advance, reference_rf_rotate

from cardioforger.imaging.mr import cine_spin_history as cs
from cardioforger.imaging.mr import cine_transport_cuda as fused


def fixture(device="cpu", *, rotated=False, shape=(13, 11, 6)):
    origin = torch.tensor([-0.099223442, -0.046338167, -0.12945685], device=device)
    rotation = (
        origin.new_tensor(
            [
                [0.8269418708242909, 0.2574751135732496, 0.4998736922144073],
                [0.554250303733886, -0.5230215903956545, -0.6474990477142769],
                [0.09472984265012278, 0.8124992196122053, -0.5752141123451688],
            ]
        )
        if rotated
        else None
    )
    points = cs.grid_positions(shape, origin, 0.0015, rotation)
    x = torch.arange(torch.tensor(shape).prod().item(), device=device).reshape(shape).float()
    one = torch.ones(shape, device=device)
    source = cs.SpinSource(
        one,
        950 + 20 * torch.sin(x),
        70 + 3 * torch.cos(x),
        10 * torch.sin(x * 0.2),
        torch.stack(
            (0.1 * torch.sin(x * 0.1), 0.07 * torch.cos(x * 0.3), 0.02 * torch.sin(x * 0.5))
        ),
        one * 0.9,
    )
    state = torch.stack((torch.sin(x) * 0.1, torch.cos(x) * 0.1, one * 0.7), -1)
    geometry = dict(positions_m=points, origin_m=origin, spacing_m=0.0015, rotation=rotation)
    return state, source, geometry


def assert_error(actual, expected):
    error = (actual - expected).double()
    assert (error.abs().max() / expected.abs().max()).item() <= 1e-6
    assert (error.square().mean().sqrt() / expected.double().square().mean().sqrt()).item() <= 1e-6


def test_cpu_autograd_stays_on_original_operator():
    state, source, geometry = fixture()
    state.requires_grad_()
    args = dict(duration_s=0.0003, **geometry)
    got = cs.advance(state, source, **args)
    ref = reference_advance(state, source, **args)
    torch.testing.assert_close(got, ref, rtol=0, atol=0)
    a = torch.autograd.grad(got.square().sum(), state)[0]
    b = torch.autograd.grad(ref.square().sum(), state)[0]
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert not fused.capture_supported(state, source, geometry, 60.0)


cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@cuda
@pytest.mark.parametrize("rotated", [False, True])
@pytest.mark.parametrize("with_gradient", [False, True])
@fused.strict_reference()
def test_cuda_fused_step_matches_original_and_preserves_inputs(rotated, with_gradient):
    state, source, geometry = fixture("cuda:0", rotated=rotated)
    gradient = state.new_tensor([0.002, 0.001, -0.001]) if with_gradient else None
    moment = state.new_tensor([1e-7, -2e-7, 3e-7]) if with_gradient else None
    args = dict(duration_s=0.0003, gradient_t_m=gradient, carrier_moment_t_s_m=moment, **geometry)
    originals = [x.clone() for x in (state, *source.__dict__.values(), geometry["positions_m"])]
    actual = cs.advance(state, source, **args)
    expected = reference_advance(state, source, **args)
    assert_error(actual, expected)
    for before, after in zip(
        originals, (state, *source.__dict__.values(), geometry["positions_m"]), strict=True
    ):
        torch.testing.assert_close(before, after, rtol=0, atol=0)
    assert fused.capture_supported(state, source, geometry, 60.0)
    for pulse in (0, 1):
        flip = state.new_tensor(60.0)
        got = cs.rf_rotate(state, flip, source.excitation_scale, pulse_index=pulse)
        ref = reference_rf_rotate(state, flip, source.excitation_scale, pulse_index=pulse)
        torch.testing.assert_close(got, ref, rtol=0, atol=0)


@cuda
@fused.strict_reference()
def test_cuda_nondefault_stream_and_capture():
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        state, source, geometry = fixture("cuda:0", rotated=True)
        args = dict(duration_s=0.0003, **geometry)
        reference = reference_advance(state, source, **args)
        cs.advance(state, source, **args)
        cs.rf_rotate(state, 60.0, source.excitation_scale, pulse_index=0)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        got = cs.advance(state, source, **args)
        rf = cs.rf_rotate(got, 60.0, source.excitation_scale, pulse_index=0)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(got, reference, rtol=0, atol=0)
    torch.testing.assert_close(
        rf,
        reference_rf_rotate(reference, 60.0, source.excitation_scale, pulse_index=0),
        rtol=0,
        atol=0,
    )
    state.add_(0.01)
    graph.replay()
    torch.cuda.synchronize()
    assert_error(got, reference_advance(state, source, **args))


@cuda
def test_cuda_tf32_keeps_original_autograd_path():
    state, source, geometry = fixture("cuda:0")
    original = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        assert not fused.capture_supported(state, source, geometry, 60.0)
        state.requires_grad_()
        got = cs.advance(state, source, duration_s=0.0003, **geometry)
        ref = reference_advance(state, source, duration_s=0.0003, **geometry)
        torch.testing.assert_close(got, ref, rtol=0, atol=0)
        torch.testing.assert_close(
            torch.autograd.grad(got.sum(), state)[0], torch.autograd.grad(ref.sum(), state)[0]
        )
    finally:
        torch.backends.cuda.matmul.allow_tf32 = original


@cuda
@fused.strict_reference()
def test_cuda_128_rf_history_matches_original_six_event_operator():
    actual, source, geometry = fixture("cuda:0", rotated=True, shape=(9, 7, 4))
    expected = actual.clone()
    gradient = actual.new_tensor([0.002, 0.001, -0.001])
    durations = (0.0003, 0.0003, 0.0002, 0.0002, 0.0003, 0.0003)
    with torch.no_grad():
        for pulse in range(128):
            actual = cs.rf_rotate(actual, 60.0, source.excitation_scale, pulse_index=pulse)
            expected = reference_rf_rotate(
                expected, 60.0, source.excitation_scale, pulse_index=pulse
            )
            moment = gradient.new_zeros(3)
            for event, dt in enumerate(durations):
                g = gradient if event < 3 else -gradient
                args = dict(duration_s=dt, gradient_t_m=g, carrier_moment_t_s_m=moment, **geometry)
                actual = cs.advance(actual, source, **args)
                expected = reference_advance(expected, source, **args)
                moment = moment + dt * g
    assert_error(actual, expected)


@cuda
def test_cuda_tensor_gamma_keeps_original_operator_and_derivative():
    state, source, geometry = fixture("cuda:0", rotated=True)
    gamma = state.new_tensor(267522187.44, requires_grad=True)
    args = dict(
        duration_s=0.0003,
        gradient_t_m=state.new_tensor([0.002, 0.001, -0.001]),
        carrier_moment_t_s_m=state.new_tensor([1e-7, -2e-7, 3e-7]),
        gamma_rad_s_t=gamma,
        **geometry,
    )
    assert fused.advance(state, source, **args) is None
    assert not fused.capture_supported(state, source, dict(geometry, gamma_rad_s_t=gamma), 60.0)
    assert not fused.capture_supported(
        state, source, dict(geometry, gamma_rad_s_t=gamma.detach()), 60.0
    )
    assert fused.capture_supported(state, source, dict(geometry, gamma_rad_s_t=267522187.44), 60.0)
    actual = cs.advance(state, source, **args)
    expected = reference_advance(state, source, **args)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    actual_grad = torch.autograd.grad(actual.square().sum(), gamma)[0]
    expected_grad = torch.autograd.grad(expected.square().sum(), gamma)[0]
    assert actual_grad.isfinite() and actual_grad != 0
    torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=0)


def test_fast_math_is_default_and_strict_oracle_scope_always_restores_it():
    assert fused.math_policy() == "fast_transcendentals"
    with fused.strict_reference():
        assert fused.math_policy() == "strict_reference"
        with fused.strict_reference():
            assert fused.math_policy() == "strict_reference"
        assert fused.math_policy() == "strict_reference"
    assert fused.math_policy() == "fast_transcendentals"
    with pytest.raises(RuntimeError, match="oracle failure"), fused.strict_reference():
        raise RuntimeError("oracle failure")
    assert fused.math_policy() == "fast_transcendentals"


@cuda
def test_normal_cuda_calls_use_fast_module_and_retain_explicit_strict_oracle():
    import cupy

    state, source, geometry = fixture("cuda:0", rotated=True)
    args = dict(duration_s=0.0003, **geometry)
    actual = cs.advance(state, source, **args)
    fast = fused._module(0, cupy)
    with fused.strict_reference():
        expected = cs.advance(state, source, **args)
        strict = fused._module(0, cupy)
    assert fast is not strict
    assert fused._module(0, cupy) is fast
    torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-6)
    assert (0, False) in fused._MODULES and (0, True) in fused._MODULES
