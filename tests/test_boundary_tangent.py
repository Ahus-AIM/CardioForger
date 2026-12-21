"""Consistent contact/follower tangents, including moving slave geometry and constraints."""

import pytest
import torch

from cardioforger.mechanics.boundary import ContactBoundary, pressure_jvp
from cardioforger.mechanics.boundary_tangent import (
    SumBoundaryTangent,
    pressure_linearize,
)


@pytest.fixture(params=["cpu", "cuda:0"])
def nodes(request):
    if request.param.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    return torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [0.01, 0.0, 0.0],
            [0.0, 0.01, 0.0],
            [0.0, 0.0, 0.002],
            [0.01, 0.0, 0.0024],
            [0.0, 0.01, 0.0021],
        ],
        dtype=torch.float64,
        device=request.param,
    )


@pytest.mark.parametrize("force_mode", ["upstream", "balanced"])
def test_contact_assembled_tangent_matches_full_jvp_and_constraints(nodes, force_mode):
    master = torch.tensor([[0, 1, 2]], device=nodes.device)
    slave = torch.tensor([[3, 4, 5]], device=nodes.device)
    fixed = torch.zeros_like(nodes, dtype=torch.bool)
    fixed[3, 0] = True
    boundary = ContactBoundary(nodes, master, slave, fixed=fixed, force_mode=force_mode)
    linear = boundary.linearize(nodes)
    assert linear.indices.shape == (3, 6)
    assert linear.matrix.shape == (3, 18, 18)
    v = torch.arange(nodes.numel(), device=nodes.device, dtype=nodes.dtype).cos().reshape_as(nodes)
    actual = linear.apply(v)
    torch.testing.assert_close(actual, boundary.jvp(nodes, v), atol=1e-8, rtol=1e-10)
    assert actual[3, 0] == 0
    free_v = v.masked_fill(fixed, 0)
    eps = 1e-9
    fd = (boundary.force(nodes + eps * free_v) - boundary.force(nodes - eps * free_v)) / (2 * eps)
    torch.testing.assert_close(actual, fd, atol=1e-5, rtol=1e-6)
    # No-contact slots retain fixed shape and a finite exactly zero local matrix.
    far = nodes.clone()
    far[3:, 2] += 0.1
    boundary.update(far)
    empty = boundary.linearize(far)
    torch.testing.assert_close(empty.matrix, torch.zeros_like(empty.matrix))
    torch.testing.assert_close(empty.apply(v), torch.zeros_like(v))


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_balanced_exterior_tangent_both_surfaces_and_rigid_motion(device):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from test_boundary import exterior_contact

    x, boundary = exterior_contact(device, "balanced")
    linear = boundary.linearize(x)
    force = boundary.force(x)
    v = torch.arange(x.numel(), device=x.device, dtype=x.dtype).cos().reshape_as(x)
    for moving in (slice(0, 3), slice(3, 6), slice(None)):
        direction = torch.zeros_like(v)
        direction[moving] = v[moving]
        actual = linear.apply(direction)
        torch.testing.assert_close(actual, boundary.jvp(x, direction), atol=1e-9, rtol=1e-11)
        eps = 1e-9
        fd = (boundary.force(x + eps * direction) - boundary.force(x - eps * direction)) / (2 * eps)
        torch.testing.assert_close(actual, fd, atol=2e-7, rtol=2e-6)
        torch.testing.assert_close(actual.sum(0), x.new_zeros(3), atol=1e-11, rtol=0)
        moment_jvp = (torch.linalg.cross(direction, force) + torch.linalg.cross(x, actual)).sum(0)
        torch.testing.assert_close(moment_jvp, x.new_zeros(3), atol=1e-13, rtol=0)
    translation = x.new_tensor([0.2, -0.3, 0.5]).expand_as(x)
    torch.testing.assert_close(linear.apply(translation), torch.zeros_like(x), atol=1e-11, rtol=0)
    omega = x.new_tensor([0.2, -0.3, 0.5]).expand_as(x)
    torch.testing.assert_close(
        linear.apply(torch.linalg.cross(omega, x)),
        torch.linalg.cross(omega, force),
        atol=1e-12,
        rtol=1e-11,
    )


def test_pressure_assembled_tangent_and_sum_operator(nodes):
    faces = torch.tensor([[0, 1, 2]], device=nodes.device)
    fixed = torch.zeros_like(nodes, dtype=torch.bool)
    fixed[0, 1] = True
    pressures, surfaces = {131: 1800.0}, {131: faces}
    linear = pressure_linearize(nodes, surfaces, pressures, fixed=fixed)
    v = torch.arange(nodes.numel(), device=nodes.device, dtype=nodes.dtype).sin().reshape_as(nodes)
    expected = pressure_jvp(nodes, v, surfaces, pressures, fixed=fixed)
    torch.testing.assert_close(linear.apply(v), expected, atol=1e-11, rtol=1e-11)
    # An open follower surface has a nonsymmetric tangent, so CG is inappropriate.
    assert (linear.matrix - linear.matrix.transpose(-1, -2)).norm() > 1.0
    combined = SumBoundaryTangent((linear, linear))
    torch.testing.assert_close(combined.apply(v), 2 * expected)
    empty = pressure_linearize(nodes, surfaces, {}, fixed=fixed)
    torch.testing.assert_close(empty.apply(v), torch.zeros_like(v))
