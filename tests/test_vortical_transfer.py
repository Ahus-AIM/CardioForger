"""Explicit periodic CBS seam, derivatives, adjoint and frozen interior margins."""

import os

import pytest
import torch

from cardioforger.flow.vortical_flow import VorticalFlow
from cardioforger.flow.vortical_transfer import CompositeBSplineTransfer


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and (
        os.environ.get("CARDIAC_PRESSURE_HEAD_CUDA") != "1" or not torch.cuda.is_available()
    ):
        pytest.skip("Explicit reserved-GPU pressure-head component check not enabled")
    return request.param


def test_periodic_seam_interpolation_spread_and_derivatives(device):
    solver = VorticalFlow((12,) * 3, [0.0] * 3, 0.001, device=device, dtype=torch.float64)
    points = solver.velocity.new_tensor([[0.005, 0.006, 0.0], [0.006, 0.005, -0.0001]])
    other = points + solver.velocity.new_tensor([0.0, 0.0, 0.012])
    with pytest.raises(ValueError, match="two-cell margin"):
        CompositeBSplineTransfer(solver, points)
    first = CompositeBSplineTransfer(solver, points, periodic_axes=(2,))
    second = CompositeBSplineTransfer(solver, other, periodic_axes=(2,))
    generator = torch.Generator(device=device).manual_seed(1701)
    grid = torch.randn(
        solver.velocity.shape, generator=generator, device=device, dtype=solver.dtype
    )
    marker = torch.randn(points.shape, generator=generator, device=device, dtype=solver.dtype)
    torch.testing.assert_close(
        first.interpolate(grid), second.interpolate(grid), rtol=1e-12, atol=1e-13
    )
    torch.testing.assert_close(first.spread(marker), second.spread(marker), rtol=1e-12, atol=1e-13)
    torch.testing.assert_close(
        (first.interpolate(grid) * marker).sum(),
        (grid * first.spread(marker)).sum(),
        rtol=1e-12,
        atol=1e-13,
    )
    projected = solver.project_velocity(grid)[0]
    divergence = torch.zeros(len(points), device=device, dtype=solver.dtype)
    for axis in range(3):
        delta = torch.zeros_like(points)
        delta[:, axis] = 1e-8
        plus = CompositeBSplineTransfer(solver, points + delta, periodic_axes=(2,)).interpolate(
            projected
        )
        minus = CompositeBSplineTransfer(solver, points - delta, periodic_axes=(2,)).interpolate(
            projected
        )
        divergence += (plus[:, axis] - minus[:, axis]) / (2e-8)
    assert float(divergence.abs().max()) < 2e-5
    interior = points.clone()
    interior[:, 2] = 0.005
    original = CompositeBSplineTransfer(solver, interior)
    explicit_empty = CompositeBSplineTransfer(solver, interior, periodic_axes=())
    assert torch.equal(original.index, explicit_empty.index)
    assert torch.equal(original.weight, explicit_empty.weight)


def test_periodic_axis_does_not_remove_radial_margins():
    solver = VorticalFlow((12,) * 3, [0.0] * 3, 0.001, device="cpu", dtype=torch.float64)
    with pytest.raises(ValueError, match="two-cell margin"):
        CompositeBSplineTransfer(solver, [[0.0001, 0.005, 0.0]], periodic_axes=(2,))
    for axes in [(2, 2), (3,), (-1,), (True,)]:
        with pytest.raises(ValueError, match="distinct integers"):
            CompositeBSplineTransfer(solver, [[0.005, 0.005, 0.0]], periodic_axes=axes)


@pytest.mark.skipif(
    os.environ.get("CARDIAC_PRESSURE_HEAD_CUDA") != "1",
    reason="Explicit reserved-GPU fused periodic seam check not enabled",
)
def test_fused_cuda_periodic_stencils_match_torch_reference():
    from cardioforger.flow import vortical_kernels

    if not torch.cuda.is_available() or not vortical_kernels.available():
        pytest.skip("CUDA/CuPy fused fixture prerequisites unavailable")
    solver = VorticalFlow((12,) * 3, [0.0] * 3, 0.001, device="cuda:0", dtype=torch.float32)
    points = solver.velocity.new_tensor([[0.005, 0.006, 0.0], [0.006, 0.005, 0.0119]])
    fused = CompositeBSplineTransfer(solver, points, periodic_axes=(2,))
    solver.fused_kernels = False
    reference = CompositeBSplineTransfer(solver, points, periodic_axes=(2,))
    solver.fused_kernels = True
    generator = torch.Generator(device="cuda:0").manual_seed(1702)
    grid = torch.randn(solver.velocity.shape, generator=generator, device=solver.device)
    marker = torch.randn(points.shape, generator=generator, device=solver.device)
    torch.testing.assert_close(
        fused.interpolate(grid), reference.interpolate(grid), rtol=2e-5, atol=2e-6
    )
    torch.testing.assert_close(fused.spread(marker), reference.spread(marker), rtol=2e-5, atol=2e-6)
    interior = points.clone()
    interior[:, 2] = 0.005
    original = CompositeBSplineTransfer(solver, interior)
    explicit_empty = CompositeBSplineTransfer(solver, interior, periodic_axes=())
    assert torch.equal(original.cbs_weights, explicit_empty.cbs_weights)
    assert torch.equal(original.cbs_bases, explicit_empty.cbs_bases)
    assert torch.equal(original.diagonal, explicit_empty.diagonal)
