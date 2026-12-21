"""Geometry and full follower-force derivatives against independent expectations."""

import pytest
import torch

from cardioforger.mechanics.boundary import (
    ContactBoundary,
    cavity_volumes,
    pressure_force,
    pressure_jvp,
)


def tetra(device="cpu"):
    x = torch.tensor(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=torch.float64,
        device=device,
    )
    faces = torch.tensor([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], device=device)
    return x, faces


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_cavity_volume_orientation_closure_and_follower_pressure(device):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    x, faces = tetra(device)
    surfaces = {131: faces}
    volume = cavity_volumes(x, surfaces, order=(131,))
    torch.testing.assert_close(volume, x.new_tensor([1 / 6]))
    torch.testing.assert_close(cavity_volumes(x + 10, surfaces, order=(131,)), volume)
    torch.testing.assert_close(cavity_volumes(x, {131: faces.flip(1)}, order=(131,)), -volume)
    force = pressure_force(x, surfaces, {131: 6.0})
    torch.testing.assert_close(force.sum(0), x.new_zeros(3))
    torch.testing.assert_close(force[0], x.new_tensor([1.0, 1.0, 1.0]))
    v = torch.arange(12, dtype=x.dtype, device=x.device).reshape(4, 3).sin()
    eps = 1e-6
    fd = (
        pressure_force(x + eps * v, surfaces, {131: 6.0})
        - pressure_force(x - eps * v, surfaces, {131: 6.0})
    ) / (2 * eps)
    torch.testing.assert_close(pressure_jvp(x, v, surfaces, {131: 6.0}), fd, atol=1e-8, rtol=1e-8)


def contact(device="cpu", gap=0.002):
    x = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [0.01, 0.0, 0.0],
            [0.0, 0.01, 0.0],
            [0.0, 0.0, gap],
            [0.01, 0.0, gap],
            [0.0, 0.01, gap],
        ],
        dtype=torch.float64,
        device=device,
    )
    master = torch.tensor([[0, 1, 2]], device=device)
    slave = torch.tensor([[3, 4, 5]], device=device)
    return x, ContactBoundary(x, master, slave)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_contact_planar_force_and_full_moving_geometry_jvp(device):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    x, boundary = contact(device)
    torch.testing.assert_close(boundary.matches, torch.zeros_like(boundary.matches))
    f = boundary.force(x)
    # Three-point integration: total area * alpha * smooth gap / 3 per node.
    expected = 0.01 * 0.01 / 2 * 1e7 * (0.002 - 0.0001 / 2) / 3
    torch.testing.assert_close(f[:3, 2], x.new_full((3,), -expected))
    torch.testing.assert_close(f[3:, 2], x.new_full((3,), expected))
    torch.testing.assert_close(f.sum(0), x.new_zeros(3), atol=1e-14, rtol=0)
    v = torch.arange(18, dtype=x.dtype, device=x.device).reshape(6, 3).cos()
    eps = 1e-8
    fd = (boundary.force(x + eps * v) - boundary.force(x - eps * v)) / (2 * eps)
    torch.testing.assert_close(boundary.jvp(x, v), fd, atol=2e-6, rtol=2e-6)


def test_contact_same_side_sign_search_and_fixed_master_rejection():
    x, boundary = contact(gap=-0.002)
    assert boundary.force(x)[:3, 2].sum() > 0
    # Opposing slave normals fail the exact upstream same-normal search criterion.
    reversed_boundary = ContactBoundary(x, boundary.master, boundary.slave.flip(1))
    assert torch.all(reversed_boundary.matches == -1)
    torch.testing.assert_close(reversed_boundary.force(x), torch.zeros_like(x))
    fixed = torch.zeros_like(x, dtype=torch.bool)
    fixed[0, 0] = True
    fixed_boundary = ContactBoundary(x, boundary.master, boundary.slave, fixed=fixed)
    assert fixed_boundary.master.numel() == 0
    torch.testing.assert_close(fixed_boundary.force(x), torch.zeros_like(x))


def exterior_contact(device="cpu", force_mode="upstream"):
    """Two quadrature projections outside the slave, within upstream's area tolerance."""
    x, initial = contact(device)
    x[:3, 0] -= 0.0017
    x[4, 2] += 0.0004
    x[5, 2] += 0.0001
    return x, ContactBoundary(x, initial.master, initial.slave, force_mode=force_mode)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_balanced_exterior_contact_preserves_resultant_and_moment_and_upstream(device):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    import numpy as np

    from cardioforger.mechanics.boundary import _contact_pair_force

    x, upstream = exterior_contact(device)
    _, balanced = exterior_contact(device, "balanced")
    assert upstream.force_mode == "upstream"
    assert balanced.pair_active.all()
    torch.testing.assert_close(balanced.matches, upstream.matches)
    old, new = upstream.force(x), balanced.force(x)
    # An independent upstream oracle locks the defect into the explicit parity mode.
    np.testing.assert_allclose(
        old.cpu().numpy(), _numpy_contact_force(upstream, x.cpu().numpy()), atol=1e-14, rtol=1e-12
    )
    assert old.sum(0).norm() > 1e-3
    assert torch.linalg.cross(x, old).sum(0).norm() > 1e-6
    torch.testing.assert_close(new.sum(0), x.new_zeros(3), atol=2e-15, rtol=0)
    torch.testing.assert_close(
        torch.linalg.cross(x, new).sum(0), x.new_zeros(3), atol=2e-17, rtol=0
    )
    # Signed extrapolation is intentional: no clamping or movement of the IP.
    local = _contact_pair_force(
        x[balanced.pair_indices],
        balanced.pair_shape,
        balanced.pair_active,
        balanced.alpha,
        balanced.transition_distance,
        balanced.scaling,
        balanced.force_mode,
    )
    weights = -local[:, 3:, 2] / local[:, :3, 2].sum(1, keepdim=True)
    assert (weights < 0).any()
    torch.testing.assert_close(weights.sum(1), x.new_ones(3), atol=1e-15, rtol=0)
    torch.testing.assert_close(local.sum(1), x.new_zeros((3, 3)), atol=1e-15, rtol=0)
    torch.testing.assert_close(
        torch.linalg.cross(x[balanced.pair_indices], local).sum(1),
        x.new_zeros((3, 3)),
        atol=1e-17,
        rtol=0,
    )


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_minimum_cosine_refuses_nearly_perpendicular_surfaces(device):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    # A large slave plane through the small master, its normal 89.5 degrees from the master's.
    tilt = torch.deg2rad(torch.tensor(89.5, dtype=torch.float64, device=device))
    normal = torch.stack((tilt.sin(), torch.zeros_like(tilt), tilt.cos()))
    u = normal.new_tensor([0.0, 1.0, 0.0])
    v = torch.linalg.cross(normal, u)
    origin = normal.new_tensor([2e-4, 2e-4, 0.0])
    master_nodes = normal.new_tensor([[0.0, 0.0, 0.0], [1e-3, 0.0, 0.0], [0.0, 1e-3, 0.0]])
    x = torch.cat(
        (master_nodes, torch.stack((origin - u - v, origin + 3 * u - v, origin - u + 3 * v)))
    )
    master = torch.tensor([[0, 1, 2]], device=device)
    slave = torch.tensor([[3, 4, 5]], device=device)
    assert ContactBoundary(x, master, slave).pair_active.any()
    assert not ContactBoundary(x, master, slave, minimum_cosine=0.1).pair_active.any()


def test_contact_force_mode_validation():
    x, boundary = contact()
    with pytest.raises(ValueError, match="force_mode"):
        ContactBoundary(x, boundary.master, boundary.slave, force_mode="unknown")


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_fixed_shape_contact_retains_old_match_and_masks_inactive_jvp(device):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    x, initial = contact(device)
    # Two coincident valid slaves: first search chooses source-order zero.
    x = torch.cat((x, x[3:].clone()))
    slaves = torch.tensor([[3, 4, 5], [6, 7, 8]], device=device)
    boundary = ContactBoundary(x, initial.master, slaves)
    torch.testing.assert_close(boundary.matches, torch.zeros_like(boundary.matches))
    boundary.matches.fill_(1)
    boundary.update(x)
    torch.testing.assert_close(boundary.matches, torch.ones_like(boundary.matches))
    # Only failed old matches search alternatives, recovering slave zero.
    moved = x.clone()
    moved[6:, 2] += 0.02
    boundary.update(moved)
    torch.testing.assert_close(boundary.matches, torch.zeros_like(boundary.matches))
    moved[3:, 2] += 0.1
    boundary.update(moved)
    assert boundary.pair_master.shape == (3, 3)
    assert boundary.pair_slave.shape == (3, 3)
    assert not boundary.pair_active.any()
    force = boundary.force(moved)
    jvp = boundary.jvp(moved, torch.cos(moved))
    torch.testing.assert_close(force, torch.zeros_like(moved))
    torch.testing.assert_close(jvp, torch.zeros_like(moved))
    assert torch.isfinite(force).all() and torch.isfinite(jvp).all()
    empty = ContactBoundary(x, initial.master, slaves[:0])
    torch.testing.assert_close(empty.force(x), torch.zeros_like(x))
    torch.testing.assert_close(empty.jvp(x, torch.ones_like(x)), torch.zeros_like(x))


def _numpy_contact_force(boundary, nodes):
    """Independent vector arithmetic of the upstream force, including area-weight defect."""
    import numpy as np

    mx = nodes[boundary.pair_master.cpu().numpy()]
    sx = nodes[boundary.pair_slave.cpu().numpy()]
    shape = boundary.pair_shape.cpu().numpy()
    cross = np.cross(mx[:, 1] - mx[:, 0], mx[:, 2] - mx[:, 0])
    twice_area = np.linalg.norm(cross, axis=1)
    mn = cross / twice_area[:, None]
    scross = np.cross(sx[:, 1] - sx[:, 0], sx[:, 2] - sx[:, 0])
    slave_twice_area = np.linalg.norm(scross, axis=1)
    sn = scross / slave_twice_area[:, None]
    gp = (shape[..., None] * mx).sum(1)
    distance = np.abs(((gp - sx[:, 0]) * sn).sum(1))
    away = np.abs(((gp + distance[:, None] * mn - sx[:, 0]) * sn).sum(1))
    mn[away > distance] *= -1
    t = ((sx[:, 0] - gp) * sn).sum(1) / (mn * sn).sum(1)
    ip = gp + t[:, None] * mn
    d = np.linalg.norm(ip - gp, axis=1)
    gap = np.where(d < 1e-4, d**2 / (2e-4), d - 0.5e-4)
    contact = -twice_area[:, None] / 6 * mn * gap[:, None] * boundary.alpha
    contact[~boundary.pair_active.cpu().numpy()] = 0
    foot = ip + ((ip - sx[:, 0]) * sn).sum(1)[:, None] * sn
    weights = np.stack(
        [
            np.linalg.norm(np.cross(sx[:, a] - foot, sx[:, b] - foot), axis=1) / slave_twice_area
            for a, b in ((1, 2), (2, 0), (0, 1))
        ],
        axis=1,
    )
    force = np.zeros_like(nodes)
    np.add.at(
        force,
        boundary.pair_master.cpu().numpy().reshape(-1),
        (contact[:, None] * shape[..., None]).reshape(-1, 3),
    )
    np.add.at(
        force,
        boundary.pair_slave.cpu().numpy().reshape(-1),
        (-contact[:, None] * weights[..., None]).reshape(-1, 3),
    )
    # Absolute subareas can sum to more than one for a tolerated exterior IP.
    defect = (contact * (1 - weights.sum(1))[:, None]).sum(0)
    np.testing.assert_allclose(force.sum(0), defect, atol=1e-11, rtol=1e-10)
    if boundary.fixed is not None:
        force[boundary.fixed.cpu().numpy()] = 0
    return force


@pytest.mark.parametrize("force_mode", ["upstream", "balanced"])
def test_actual_mesh_contact_jvp_and_independent_force_balance(force_mode):
    import os
    import time

    import numpy as np

    fixture = os.environ.get("CARDIOFORGER_PRELOAD_FIXTURE")
    if not fixture:
        pytest.skip("set CARDIOFORGER_PRELOAD_FIXTURE for the actual pericardial contact check")
    if not torch.cuda.is_available():
        pytest.fail("the explicitly requested real-heart contact check requires CUDA")
    from cardioforger.core.case import load_case

    started = time.perf_counter()
    case = load_case(fixture)
    x = case.initial_position
    boundary = ContactBoundary(
        x, case.surfaces[160], case.surfaces[161], fixed=case.fixed, force_mode=force_mode
    )
    assert len(boundary.master) == 14848
    assert int(boundary.pair_active.sum()) > 40000
    # Compare the new early-exit CUDA search to the original tiled tensor oracle.
    cuda_matches = boundary.matches.clone()
    boundary._update_cpu(x, 128, 1024)
    torch.testing.assert_close(boundary.matches, cuda_matches)
    boundary.update(x)
    force = boundary.force(x)
    # Keep the independent upstream golden even while testing the corrected mode.
    original_mode = boundary.force_mode
    boundary.force_mode = "upstream"
    expected = _numpy_contact_force(boundary, x.cpu().numpy())
    np.testing.assert_allclose(boundary.force(x).cpu().numpy(), expected, atol=1e-11, rtol=1e-10)
    boundary.force_mode = original_mode
    if force_mode == "balanced":
        # This fixture has no removed contact-slave reactions; test absolute units.
        torch.testing.assert_close(force.sum(0), x.new_zeros(3), atol=1e-12, rtol=0)
        torch.testing.assert_close(
            torch.linalg.cross(x, force).sum(0), x.new_zeros(3), atol=1e-13, rtol=0
        )
    else:
        np.testing.assert_allclose(force.cpu().numpy(), expected, atol=1e-11, rtol=1e-10)
    v = torch.sin(torch.arange(x.numel(), dtype=x.dtype, device=x.device)).reshape(x.shape)
    eps = 1e-9
    fd = (boundary.force(x + eps * v) - boundary.force(x - eps * v)) / (2 * eps)
    jvp = boundary.jvp(x, v)
    assert float((jvp - fd).norm() / fd.norm()) < 1e-6
    assembled = boundary.linearize(x).apply(v)
    assert float((assembled - jvp).norm() / jvp.norm()) < 1e-11
    assert time.perf_counter() - started < 60
