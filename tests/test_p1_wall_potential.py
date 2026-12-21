"""Material-area quadrature, exact transpose and frozen-world virtual work."""

import numpy as np
import pytest
import torch

from cardioforger.components.p1_wall_potential import (
    RULE_BARYCENTRIC,
    RULE_WEIGHTS,
    FrozenP1WallPotential,
    P1WallQuadrature,
)
from cardioforger.components.shell_wall_contact import NativeShellWall


def fixture(*, fixed=(False, False, False), shear=False, device="cpu", dtype=torch.float64):
    x = np.array([[0.2, 0.2, 0.005], [0.5, 0.2, 0.005], [0.2, 0.5, 0.005]])
    tri = np.array([[0, 1, 2]])
    fixed = np.array(fixed)
    quad = P1WallQuadrature(x, tri, np.full(3, 0.02), fixed, device=device)
    wall = NativeShellWall(
        [[-1.0, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]],
        [[0, 1, 2], [0, 2, 3]],
        [True, True],
        device=device,
        dtype=dtype,
        node_count=quad.query_count,
        candidates=None,
        closed_boundary=False,
    )
    matrix = np.array([[1.1, 0.2, 0.01], [0, 0.9, 0.02], [0, 0, 1.05]]) if shear else np.eye(3)
    offsets = np.zeros_like(x)
    if shear:
        offsets[:, 2] = [-0.001, -0.002, -0.0015]
    potential = FrozenP1WallPotential(quad, wall, matrix, offsets, registration_identity="fixture")
    local = torch.tensor(x[None], device=device, dtype=dtype)
    potential.update_candidates(local)
    return potential, local


def test_positive_rule_preserves_area_and_all_degree_two_moments():
    w, bary = RULE_WEIGHTS, RULE_BARYCENTRIC
    assert (w > 0).all()
    np.testing.assert_allclose(w.sum(), 1, rtol=0, atol=1e-15)
    np.testing.assert_allclose(w @ bary, np.full(3, 1 / 3), rtol=0, atol=1e-15)
    np.testing.assert_allclose(w @ bary**2, np.full(3, 1 / 6), rtol=0, atol=1e-15)
    for i, j in ((0, 1), (1, 2), (2, 0)):
        assert float(w @ (bary[:, i] * bary[:, j])) == pytest.approx(1 / 12, abs=1e-15)
    potential, _ = fixture()
    q = potential.quadrature
    torch.testing.assert_close(q.incidence_area.sum(-1), q.reference_area, rtol=0, atol=1e-16)


def test_deduplication_keeps_per_face_thickness_and_nonlinear_contributions():
    x = np.array([[0, 0, 0.01], [0.2, 0, 0.01], [0, 0.2, 0.01], [0.2, 0.2, 0.01]])
    tri = np.array([[0, 1, 2], [1, 3, 2]])
    h = np.array([0.012, 0.020, 0.030, 0.050])
    q = P1WallQuadrature(x, tri, h, np.zeros(4, bool))
    assert q.query_count == 4 + 5 + 2 < 2 * 7
    expected = 0.5 * (h[tri] @ RULE_BARYCENTRIC.T)
    np.testing.assert_allclose(q.incidence_half_thickness.numpy(), expected, rtol=0, atol=0)
    sampled_h = q.interpolate(torch.tensor(h[:, None]))[:, 0] / 2
    torch.testing.assert_close(
        sampled_h[q.incidence_ids], q.incidence_half_thickness, rtol=0, atol=1e-17
    )
    # Nonlinear clamping is per incidence, with actual physical field values.
    scalar = 0.5 * q.incidence_area * (q.incidence_half_thickness - 0.01).clamp_min(0).square()
    assert float(scalar.sum()) > 0
    assert not torch.allclose(
        scalar.sum(),
        0.5 * q.reference_area.sum() * (sampled_h.mean() - 0.01).clamp_min(0).square(),
        rtol=1e-4,
        atol=1e-15,
    )


@pytest.mark.parametrize("components", [1, 3])
def test_interpolation_and_transpose_are_exact_adjoint_for_batched_fields(components):
    potential, _ = fixture()
    q = potential.quadrature
    generator = torch.Generator().manual_seed(7)
    control = torch.randn((2, q.node_count, components), generator=generator, dtype=torch.float64)
    query = torch.randn((2, q.query_count, components), generator=generator, dtype=torch.float64)
    left = (q.interpolate(control) * query).sum()
    right = (control * q.transpose(query)).sum()
    torch.testing.assert_close(left, right, rtol=0, atol=2e-15)


def test_constant_plane_energy_and_free_force_match_original_nodal_law():
    potential, local = fixture()
    q = potential.quadrature
    area = q.reference_area[0]
    expected_energy = 0.5 * 2 * area * 0.005**2
    torch.testing.assert_close(potential.energy(local, 2), expected_energy, rtol=0, atol=1e-19)
    gradient, _, _ = potential.gradients(local, 2)
    expected = torch.zeros_like(local)
    expected[..., 2] = -2 * 0.005 * area / 3
    torch.testing.assert_close(gradient, expected, rtol=0, atol=1e-18)


def test_mixed_queries_report_fixed_reactions_without_changing_fixed_constraints():
    potential, local = fixture(fixed=(True, False, False))
    dynamic, support = potential.energy_components(local, 2)
    assert dynamic > 0 and support > 0
    gradient, _, _ = potential.gradients(local, 2)
    assert float(gradient[:, 0].norm()) > 0
    kinematic, _, _ = potential.kinematic_gradients(local, 2)
    assert torch.equal(kinematic[:, 1:], torch.zeros_like(kinematic[:, 1:]))
    total, _, _ = potential.gradients(local, 2, include_kinematic=True)
    torch.testing.assert_close(total, gradient + kinematic, rtol=1e-13, atol=1e-16)
    # For constant penetration the free nodal force is unchanged; fixed-query
    # bookkeeping is a different partition from old free-nodal contact area.
    expected_free = -2 * 0.005 * potential.quadrature.reference_area[0] / 3
    torch.testing.assert_close(gradient[:, 1:, 2], expected_free.expand(1, 2), rtol=0, atol=1e-18)
    all_fixed, x = fixture(fixed=(True, True, True))
    d, s = all_fixed.energy_components(x, 2)
    assert float(d) == 0 and float(s) > 0
    assert torch.equal(all_fixed.gradients(x, 2)[0], torch.zeros_like(x))
    assert float(all_fixed.gradients(x, 2, include_kinematic=True)[0].norm()) > 0


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_manual_scatter_pullback_matches_ad_and_finite_difference_virtual_work(device):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA required for explicit P1 world-potential force/work parity")
    potential, local = fixture(fixed=(True, False, False), shear=True, device=device)
    x = local.detach().requires_grad_(True)
    energy = potential.energy(x, 2)
    ad = torch.autograd.grad(energy, x)[0]
    manual, world, query = potential.gradients(local, 2)
    torch.testing.assert_close(manual, ad, rtol=1e-13, atol=1e-16)
    torch.testing.assert_close(world, potential.quadrature.transpose(query), rtol=0, atol=0)
    direction = torch.tensor([[[0.0, 0, 0], [0.2, -0.3, 0.1], [-0.1, 0.2, -0.4]]], device=device)
    work = (manual * direction).sum()
    world_work = (world * (direction.double() @ potential.matrix)).sum()
    torch.testing.assert_close(work, world_work, rtol=1e-13, atol=1e-16)
    step = 1e-7
    fd = (
        potential.energy(local + step * direction, 2)
        - potential.energy(local - step * direction, 2)
    ) / (2 * step)
    torch.testing.assert_close(fd, work, rtol=2e-5, atol=1e-12)


def test_invalid_material_fields_topology_and_query_dimensions_are_rejected():
    potential, local = fixture()
    assert bool(
        (potential.wall.half_thickness.double() >= potential.quadrature.query_half_thickness).all()
    )
    with pytest.raises(ValueError, match="physical thickness"):
        P1WallQuadrature(local[0].numpy(), np.array([[0, 1, 2]]), np.zeros(3), np.zeros(3, bool))
    with pytest.raises(ValueError, match="control vertex"):
        P1WallQuadrature(local[0].numpy(), np.array([[0, 1, 7]]), np.ones(3), np.zeros(3, bool))
    with pytest.raises(ValueError, match="dimensions"):
        potential.quadrature.interpolate(local[:, :2])


def test_public_world_core_matches_frozen_map_without_changing_reference_measure():
    potential, local = fixture(fixed=(True, False, False), shear=True)
    world = potential.world_control(local)
    for a, b in zip(
        potential.energy_components(local, 2),
        potential.world_energy_components(world, 2),
        strict=True,
    ):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    _, gradient, query = potential.gradients(local, 2)
    actual, actual_query = potential.world_gradients(world, 2)
    torch.testing.assert_close(actual, gradient, rtol=1e-13, atol=1e-16)
    torch.testing.assert_close(actual_query, query, rtol=0, atol=0)
    x = world.detach().requires_grad_(True)
    ad = torch.autograd.grad(potential.world_energy(x, 2), x)[0]
    torch.testing.assert_close(actual, ad, rtol=1e-13, atol=1e-16)
    kinematic, _ = potential.world_kinematic_gradients(world, 2)
    assert torch.equal(kinematic[:, 1:], torch.zeros_like(kinematic[:, 1:]))
