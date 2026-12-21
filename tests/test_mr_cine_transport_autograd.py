"""CUDA first-order history adjoints versus independent Torch/FP64 operators."""

from dataclasses import replace

import pytest
import torch
from mr_cine_transport_reference import reference_advance, reference_rf_rotate
from test_mr_cine_transport_cuda import fixture

from cardioforger.imaging.mr import cine_spin_history as cs
from cardioforger.imaging.mr import cine_transport_cuda as fused

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def compare(actual, reference, limit=1e-3):
    error = (actual - reference).double()
    assert error.abs().max() / reference.abs().max().clamp_min(1e-12) <= limit
    assert error.norm() / reference.double().norm().clamp_min(1e-12) <= limit


@pytest.mark.parametrize("rotated", [False, True])
@pytest.mark.parametrize("with_gradient", [False, True])
@fused.strict_reference()
def test_all_supported_field_adjoints_match_original(rotated, with_gradient):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(17)
    state, source, geometry = fixture("cuda:0", rotated=rotated)
    state = state.detach().requires_grad_()
    source = replace(
        source,
        **{
            name: getattr(source, name).detach().requires_grad_()
            for name in ("velocity_m_s", "t1_ms", "t2_ms", "frequency_hz")
        },
    )
    args = dict(duration_s=0.0003, **geometry)
    if with_gradient:
        args.update(
            gradient_t_m=state.new_tensor([0.002, 0.001, -0.001]),
            carrier_moment_t_s_m=state.new_tensor([1e-7, -2e-7, 3e-7]),
        )
    actual = cs.advance(state, source, **args)
    assert type(actual.grad_fn).__name__ == "_AdvanceBackward"
    reference = reference_advance(state, source, **args)
    compare(actual, reference, 1e-6)
    inputs = (state, source.velocity_m_s, source.t1_ms, source.t2_ms, source.frequency_hz)
    probe = torch.randn_like(actual)
    got = torch.autograd.grad(actual, inputs, probe)
    expected = torch.autograd.grad(reference, inputs, probe)
    for a, b in zip(got, expected, strict=True):
        compare(a, b)


@pytest.mark.parametrize("sign", [0, 1])
@pytest.mark.parametrize("degree_dtype", [torch.float32, torch.float64])
@fused.strict_reference()
def test_rf_flip_excitation_state_adjoints(sign, degree_dtype):
    torch.backends.cuda.matmul.allow_tf32 = False
    state, source, _ = fixture("cuda:0")
    state.requires_grad_()
    excitation = source.excitation_scale.detach().requires_grad_()
    degrees = torch.tensor(57.0, device="cuda:0", dtype=degree_dtype, requires_grad=True)
    actual = cs.rf_rotate(state, degrees, excitation, pulse_index=sign)
    assert type(actual.grad_fn).__name__ == "_RotateBackward"
    expected = reference_rf_rotate(state, degrees, excitation, pulse_index=sign)
    probe = torch.randn_like(actual)
    compare(actual, expected, 1e-6)
    a = torch.autograd.grad(actual, (state, degrees, excitation), probe)
    b = torch.autograd.grad(expected, (state, degrees, excitation), probe)
    for x, y in zip(a, b, strict=True):
        compare(x, y, 1e-5)


def test_geometry_derivatives_keep_torch_operator():
    state, source, geometry = fixture("cuda:0")
    state.requires_grad_()
    geometry["positions_m"] = geometry["positions_m"].detach().requires_grad_()
    assert (
        fused.advance(
            state,
            source,
            duration_s=0.0003,
            gradient_t_m=None,
            carrier_moment_t_s_m=None,
            gamma_rad_s_t=267522187.44,
            **geometry,
        )
        is None
    )
    actual = cs.advance(state, source, duration_s=0.0003, **geometry)
    ref = reference_advance(state, source, duration_s=0.0003, **geometry)
    g = torch.autograd.grad(actual.sum(), geometry["positions_m"])[0]
    r = torch.autograd.grad(ref.sum(), geometry["positions_m"])[0]
    torch.testing.assert_close(g, r, rtol=0, atol=0)


def test_cuda_adjoint_matches_independent_fp64_operator_off_interpolation_knots():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(23)
    state, source, geometry = fixture("cuda:0", rotated=True, shape=(9, 8, 5))
    geometry["positions_m"] = geometry["positions_m"] + state.new_tensor(
        [0.00019, 0.00031, 0.00043]
    )
    state = state.detach().requires_grad_()
    source = replace(
        source,
        **{
            k: getattr(source, k).detach().requires_grad_()
            for k in ("velocity_m_s", "t1_ms", "t2_ms", "frequency_hz")
        },
    )
    inputs = (state, source.velocity_m_s, source.t1_ms, source.t2_ms, source.frequency_hz)
    reference_inputs = tuple(v.detach().double().requires_grad_() for v in inputs)
    reference_source = replace(
        source,
        velocity_m_s=reference_inputs[1],
        t1_ms=reference_inputs[2],
        t2_ms=reference_inputs[3],
        frequency_hz=reference_inputs[4],
    )
    double_geometry = {
        k: v.double() if isinstance(v, torch.Tensor) else v for k, v in geometry.items()
    }
    probe = torch.randn_like(state)
    actual = cs.advance(state, source, duration_s=0.0003, **geometry)
    expected = reference_advance(
        reference_inputs[0], reference_source, duration_s=0.0003, **double_geometry
    )
    compare(actual.double(), expected)
    got = torch.autograd.grad(actual, inputs, probe)
    ref = torch.autograd.grad(expected, reference_inputs, probe.double())
    for a, b in zip(got, ref, strict=True):
        compare(a.double(), b)


def test_backward_keeps_cuda_stream_lifetimes():
    torch.backends.cuda.matmul.allow_tf32 = False
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        state, source, geometry = fixture("cuda:0")
        state.requires_grad_()
        source = replace(source, t1_ms=source.t1_ms.detach().requires_grad_())
        actual = cs.advance(state, source, duration_s=0.0003, **geometry)
        probe = torch.ones_like(actual)
        loss = (actual * probe).sum()
    torch.cuda.current_stream().wait_stream(stream)
    got = torch.autograd.grad(loss, (state, source.t1_ms))
    torch.cuda.current_stream().wait_stream(stream)
    expected = reference_advance(state, source, duration_s=0.0003, **geometry)
    ref = torch.autograd.grad(expected.sum(), (state, source.t1_ms))
    for a, b in zip(got, ref, strict=True):
        compare(a, b)


def test_standalone_rf_retains_second_derivatives():
    torch.backends.cuda.matmul.allow_tf32 = False
    state, source, _ = fixture("cuda:0")
    degrees = state.new_tensor(57.0, requires_grad=True)
    actual = cs.rf_rotate(state, degrees, source.excitation_scale, pulse_index=0)
    expected = reference_rf_rotate(state, degrees, source.excitation_scale, pulse_index=0)
    # A non-rotation-invariant objective has nonzero first and second derivatives.
    score = actual[..., 1].square().sum()
    ref_score = expected[..., 1].square().sum()
    first = torch.autograd.grad(score, degrees, create_graph=True)[0]
    ref_first = torch.autograd.grad(ref_score, degrees, create_graph=True)[0]
    second = torch.autograd.grad(first, degrees)[0]
    ref_second = torch.autograd.grad(ref_first, degrees)[0]
    compare(first, ref_first, 1e-5)
    compare(second, ref_second, 1e-5)


@pytest.mark.parametrize("shape", [(5, 4, 1), (1, 1, 1)])
def test_degenerate_grid_axes_retain_original_subgradients(shape):
    state, source, geometry = fixture("cuda:0", shape=shape)
    state.requires_grad_()
    velocity = source.velocity_m_s.detach().requires_grad_()
    source = replace(source, velocity_m_s=velocity)
    args = dict(
        duration_s=0.0003,
        gradient_t_m=None,
        carrier_moment_t_s_m=None,
        gamma_rad_s_t=267522187.44,
        **geometry,
    )
    assert fused.advance(state, source, **args) is None
    actual = cs.advance(state, source, **args)
    expected = reference_advance(state, source, **args)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    got = torch.autograd.grad(actual.square().sum(), (state, velocity))
    ref = torch.autograd.grad(expected.square().sum(), (state, velocity))
    for a, b in zip(got, ref, strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("kind", ["none", "partial", "full"])
def test_proven_velocity_jacobian_support_preserves_live_parameter_vjp(kind):
    from types import SimpleNamespace

    from test_mr_cine_transport_cuda import fixture

    state, source, geometry = fixture("cuda:0", rotated=True)
    support = torch.zeros_like(source.pd)
    if kind == "partial":
        support[4:8, 3:7, 2:4] = 1
    elif kind == "full":
        support.fill_(1)
    scale = state.new_tensor(0.03, requires_grad=True)
    state = state.detach().requires_grad_()
    t1 = source.t1_ms.detach().requires_grad_()
    t2 = source.t2_ms.detach().requires_grad_()
    frequency = source.frequency_hz.detach().requires_grad_()
    velocity = source.velocity_m_s + scale * support[None]
    values = dict(vars(source), velocity_m_s=velocity, t1_ms=t1, t2_ms=t2, frequency_hz=frequency)
    from cardioforger.imaging.mr.cine_spin_history import advance

    options = dict(
        **geometry,
        duration_s=0.0003,
        gradient_t_m=state.new_tensor([0.002, -0.001, 0.003]),
        carrier_moment_t_s_m=state.new_tensor([1e-7, -2e-7, 1e-7]),
    )
    reference = advance(state, SimpleNamespace(**values), **options)
    candidate = advance(
        state, SimpleNamespace(**values, velocity_gradient_support=support), **options
    )
    torch.testing.assert_close(candidate, reference, rtol=0, atol=0)
    leaves = (state, t1, t2, frequency, scale)
    wanted = torch.autograd.grad(reference.square().sum(), leaves, retain_graph=True)
    actual = torch.autograd.grad(candidate.square().sum(), leaves)
    for got, want in zip(actual, wanted, strict=True):
        torch.testing.assert_close(got, want, rtol=2e-5, atol=2e-6)


@fused.strict_reference()
def test_transport_adjoint_reads_saved_event_state_instead_of_workspace():
    state, source, geometry = fixture("cuda:0", rotated=True)
    state = state.detach().requires_grad_()
    scratch = torch.zeros_like(state, requires_grad=True)
    source = replace(source, velocity_m_s=source.velocity_m_s.detach().requires_grad_())
    options = dict(duration_s=0.0003, **geometry)
    expected = cs.advance(state, source, **options)
    next_state = expected.detach().clone()
    addresses = torch.ones((6,), dtype=torch.int64, device=state.device)
    tape = (scratch, state, scratch, scratch, scratch, next_state)
    fused._launch("set_tape_addresses", tape, (), addresses)
    actual = cs.advance(
        scratch,
        source,
        _replayed_state=next_state,
        _taped_input=addresses[1:2],
        **options,
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    probe = torch.randn_like(actual)
    want = torch.autograd.grad(expected, (state, source.velocity_m_s), probe)
    got = torch.autograd.grad(actual, (scratch, source.velocity_m_s), probe)
    for a, b in zip(got, want, strict=True):
        compare(a, b, 1e-5)
