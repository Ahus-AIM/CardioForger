"""Coherent receive controls: finite gradients, identity, carrier and filtering oracle."""

import numpy as np
import pytest
import torch
from scipy.ndimage import convolve1d

from cardioforger.imaging.us.volume_appearance import (
    CONTROL_LIMITS,
    controlled_iq,
    validate_controls,
)


def inputs():
    rng = torch.Generator().manual_seed(41)
    arrays = [torch.randn(13, 7, 5, dtype=torch.complex64, generator=rng) for _ in range(4)]
    radius = torch.linspace(0.001, 0.15, 13)
    carrier = torch.exp(1j * radius * 12000)[:, None, None]
    return arrays, radius, carrier


def test_zero_controls_reproduce_baseline_complex_response():
    arrays, radius, carrier = inputs()
    values = {k: 0.0 for k in CONTROL_LIMITS}
    actual = controlled_iq(*arrays, radius, carrier, values)
    torch.testing.assert_close(actual, sum(arrays), rtol=2e-6, atol=2e-6)
    validate_controls({"schema": 1, "values": values})


def test_filtering_matches_independent_scipy_baseband_oracle():
    arrays, radius, carrier = inputs()
    values = {k: 0.0 for k in CONTROL_LIMITS}
    values.update(axial_equalization=0.3, azimuth_equalization=-0.2, elevation_equalization=0.7)
    expected = sum(arrays).numpy()
    c = carrier.numpy()
    for axis, name in enumerate(
        ["axial_equalization", "azimuth_equalization", "elevation_equalization"]
    ):
        base = expected * c.conj() if axis == 0 else expected
        smooth = convolve1d(base, [0.25, 0.5, 0.25], axis=axis, mode="constant", cval=0)
        expected = base + values[name] * (smooth - base)
        if axis == 0:
            expected = expected * c
    np.testing.assert_allclose(
        controlled_iq(*arrays, radius, carrier, values).numpy(), expected, atol=2e-6, rtol=2e-6
    )


def test_all_receiver_control_gradients_match_finite_difference():
    arrays, radius, carrier = inputs()
    state = torch.zeros(len(CONTROL_LIMITS), requires_grad=True)
    values = dict(zip(CONTROL_LIMITS, state, strict=True))
    output = controlled_iq(*arrays, radius, carrier, values)
    weights = torch.linspace(0.2, 2, output.numel()).reshape(output.shape)
    loss = (output.real * weights).mean() + output.abs().square().mean()
    loss.backward()
    assert torch.isfinite(state.grad).all()
    for index, name in enumerate(CONTROL_LIMITS):
        step = 0.001
        plus = {k: 0.0 for k in CONTROL_LIMITS}
        minus = plus.copy()
        plus[name] = step
        minus[name] = -step

        def objective(v):
            out = controlled_iq(*arrays, radius, carrier, v)
            return (out.real * weights).mean() + out.abs().square().mean()

        expected = (objective(plus) - objective(minus)) / (2 * step)
        torch.testing.assert_close(state.grad[index], expected, atol=8e-4, rtol=0.03)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), True, 100])
def test_nonfinite_boolean_or_unbounded_controls_are_rejected(value):
    controls = {k: 0.0 for k in CONTROL_LIMITS}
    controls["signal_gain_db"] = value
    with pytest.raises(ValueError):
        validate_controls({"schema": 1, "values": controls})


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("axis", [0, 1, 2])
def test_native_receiver_fir_matches_complex_vjp_and_higher_order_on_side_stream(axis):
    from cardioforger.imaging.us.volume_fir_cuda import equalize
    from cardioforger.imaging.us.volume_receive import filter_axis

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        x = torch.randn(5, 4, 3, device="cuda", dtype=torch.complex64).requires_grad_()
        control = torch.tensor(0.31, device="cuda", requires_grad=True)
        weights = x.real.new_tensor([0.25, 0.5, 0.25])
        expected = x + control * (filter_axis(x, weights, axis) - x)
        actual = equalize(x, control, axis)
        cotangent = torch.randn_like(x)
        original = torch.autograd.grad(expected, (x, control), cotangent, create_graph=True)
        changed = torch.autograd.grad(actual, (x, control), cotangent, create_graph=True)
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)
        for a, b in zip(changed, original, strict=True):
            torch.testing.assert_close(a, b, atol=2e-5, rtol=2e-5)
        a = torch.autograd.grad(changed[0].real.sum(), control)[0]
        b = torch.autograd.grad(original[0].real.sum(), control)[0]
        torch.testing.assert_close(a, b, atol=2e-5, rtol=2e-5)
    stream.synchronize()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_native_receiver_fir_resolves_lazy_conjugate_and_negative_views():
    from cardioforger.imaging.us.volume_fir_cuda import equalize
    from cardioforger.imaging.us.volume_receive import filter_axis

    x = torch.randn(5, 4, 3, device="cuda", dtype=torch.complex64).conj().requires_grad_()
    control = torch._neg_view(torch.tensor(0.2, device="cuda")).requires_grad_()
    weights = x.real.new_tensor([0.25, 0.5, 0.25])
    expected = x + control * (filter_axis(x, weights, 1) - x)
    actual = equalize(x, control, 1)
    upstream = torch._neg_view(torch.randn_like(x).conj())
    a = torch.autograd.grad(actual, (x, control), upstream)
    b = torch.autograd.grad(expected, (x, control), upstream)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)
    for u, v in zip(a, b, strict=True):
        torch.testing.assert_close(u, v, atol=2e-5, rtol=2e-5)


def test_fake_cuda_receiver_uses_torch_without_native_launch(monkeypatch):
    from torch._subclasses.fake_tensor import FakeTensorMode

    from cardioforger.imaging.us import volume_fir_cuda

    def forbidden(*args, **kwargs):
        raise AssertionError("Native DLPack launch under FakeTensorMode")

    monkeypatch.setattr(volume_fir_cuda, "equalize", forbidden)
    with FakeTensorMode():
        arrays = [torch.empty(13, 7, 5, dtype=torch.complex64, device="cuda") for _ in range(4)]
        radius = torch.empty(13, device="cuda")
        carrier = torch.empty(13, 1, 1, dtype=torch.complex64, device="cuda")
        controls = {name: torch.empty((), device="cuda") for name in CONTROL_LIMITS}
        actual = controlled_iq(*arrays, radius, carrier, controls)
        assert actual.shape == arrays[0].shape
        assert not volume_fir_cuda.eligible(arrays[0], controls["noise_db"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_dispatch_receiver_uses_visible_torch_operations(monkeypatch):
    from torch.utils._python_dispatch import TorchDispatchMode

    from cardioforger.imaging.us import volume_fir_cuda

    class Count(TorchDispatchMode):
        calls = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            self.calls += 1
            return func(*args, **(kwargs or {}))

    def forbidden(*args, **kwargs):
        raise AssertionError("Opaque native launch under TorchDispatchMode")

    monkeypatch.setattr(volume_fir_cuda, "equalize", forbidden)
    arrays, radius, carrier = inputs()
    mode = Count()
    with mode:
        actual = controlled_iq(
            *[a.cuda() for a in arrays],
            radius.cuda(),
            carrier.cuda(),
            {k: 0.1 for k in CONTROL_LIMITS},
        )
    assert mode.calls > 0 and torch.isfinite(actual).all()
