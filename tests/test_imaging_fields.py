"""Fused Fourier fields retain the independently evaluated Torch definition."""

import pytest
import torch

from cardioforger.imaging.fields import CHUNK, smooth_field

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA Fourier field control")


@CUDA
@pytest.mark.parametrize(
    "kind,count", [(None, 7), (None, 256), ("global", 73), ("axis", 513), ("tensor", 768)]
)
@pytest.mark.parametrize("n", [0, 37, CHUNK + 3])
def test_fused_field_matches_reference_for_chunks_axes_and_strides(kind, count, n):
    generator = torch.Generator(device="cuda:0").manual_seed(127)
    points = (
        torch.randn((n, 6), generator=generator, device="cuda:0", dtype=torch.float64)[:, ::2]
        * 0.04
    )
    axis = torch.randn((n, 3), generator=generator, device="cuda:0", dtype=torch.float64)
    axis = axis / axis.norm(dim=1, keepdim=True)
    if kind == "tensor":
        # Interpolated fiber tensors, including off-diagonal and non-rank-one terms.
        axis = 0.8 * axis[:, :, None] * axis[:, None, :] + 0.2 * torch.eye(3, device="cuda:0")
    if kind == "global":
        axis = [1.0, -2.0, 0.5]
    args = {"correlation_m": 0.003, "seed": 44, "features": count}
    if kind:
        args["anisotropy"] = (axis, 3.0)
    expected = smooth_field(points, **args, backend="torch")
    actual = smooth_field(points, **args, backend="fused")
    assert actual.dtype == torch.float64 and actual.shape == (n,)
    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=2e-12)
    assert torch.equal(actual, smooth_field(points, **args))


@CUDA
def test_fused_field_current_stream_and_underflow_normalisation():
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        points = torch.zeros((33, 3), device="cuda:0", dtype=torch.float64)
        axis = torch.eye(3, device="cuda:0", dtype=torch.float64).repeat(33, 1, 1) * 1e10
        args = {"correlation_m": 0.001, "seed": 1, "anisotropy": (axis, 4)}
        expected = smooth_field(points, **args, backend="torch")
        actual = smooth_field(points, **args, backend="fused")
        done = torch.cuda.Event()
        done.record()
    done.synchronize()
    assert torch.equal(actual, expected) and torch.equal(actual, torch.zeros_like(actual))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=CUDA)])
def test_field_autograd_uses_reference(device):
    points = torch.tensor(
        [[0.01, 0.02, 0.03]], device=device, dtype=torch.float64, requires_grad=True
    )
    axis = torch.tensor([[0.5, 0.8, 0.1]], device=device, dtype=torch.float64, requires_grad=True)
    args = {"correlation_m": 0.01, "seed": 9, "anisotropy": (axis, 2), "features": 37}
    actual = smooth_field(points, **args)
    expected = smooth_field(points, **args, backend="torch")
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    grad = torch.autograd.grad(actual.sum(), (points, axis), retain_graph=True)
    reference = torch.autograd.grad(expected.sum(), (points, axis))
    for x, y in zip(grad, reference, strict=True):
        torch.testing.assert_close(x, y, rtol=0, atol=0)
    with pytest.raises(ValueError, match="autograd"):
        smooth_field(points, **args, backend="fused")
