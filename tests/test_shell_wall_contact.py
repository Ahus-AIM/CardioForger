import numpy as np
import pytest
import torch

from cardioforger.components.shell_wall_contact import NativeShellWall


def plane_wall(*, nodes=1, candidates=None, device="cpu", dtype=torch.float64):
    vertices = np.array([[-0.01, -0.01, 0], [0.01, -0.01, 0], [0.01, 0.01, 0], [-0.01, 0.01, 0]])
    return NativeShellWall(
        vertices,
        [[0, 1, 2], [0, 2, 3]],
        [True, True],
        device=device,
        dtype=dtype,
        node_count=nodes,
        candidates=candidates,
        closed_boundary=False,
    )


def force_energy(wall, point, *, dense=False):
    x = torch.tensor(
        np.asarray(point)[None, None], device=wall.device, dtype=wall.dtype, requires_grad=True
    )
    wall.update_candidates(x.detach())
    energy = wall.energy(
        x,
        x.new_tensor([1e-6]),
        x.new_tensor([0.4e-3]),
        torch.tensor([False], device=wall.device),
        2e9,
        dense=dense,
    )
    force = -torch.autograd.grad(energy, x)[0]
    return energy.detach(), force.detach()


@pytest.mark.parametrize(
    "point,expected",
    [
        ([0, 0, 0.1e-3], 0.2),
        ([0, 0, -0.1e-3], 0.6),
        ([0, 0, 0], 0.4),
        ([0.011, 0, -0.1e-3], None),
        ([0.011, 0.011, -0.1e-3], None),
        ([0, 0, 0.3e-3], 0),
    ],
)
def test_plane_face_edge_vertex_contact_has_one_sided_normal_force(point, expected):
    energy, force = force_energy(plane_wall(), point)
    if expected is not None:
        assert force[0, 0, 2].item() == pytest.approx(expected)
        assert force[..., :2].abs().max() < 1e-12
    else:
        assert force[0, 0, 2] > 0
        assert force[0, 0, 0] < 0
        assert torch.isfinite(force).all()
    assert energy >= 0


def test_wall_force_matches_energy_difference_at_an_edge():
    wall = plane_wall()
    point = np.array([0.011, 0, -0.1e-3])
    _, force = force_energy(wall, point)
    for axis in range(3):
        delta = np.eye(3)[axis] * 1e-8
        upper, _ = force_energy(wall, point + delta)
        lower, _ = force_energy(wall, point - delta)
        assert -(upper - lower).item() / 2e-8 == pytest.approx(force[0, 0, axis].item(), abs=1e-10)


def test_cached_wall_matches_dense_oracle_and_rejects_unproved_motion():
    wall = plane_wall(candidates=1)
    point = [-0.005, 0.004, 0.1e-3]
    cached = force_energy(wall, point)
    dense = force_energy(wall, point, dense=True)
    for left, right in zip(cached, dense, strict=True):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    assert bool(wall.candidate_coverage())
    wall.path_bound.fill_(1)
    assert not bool(wall.candidate_coverage())


def test_inactive_distance_certificate_covers_ties_but_rejects_crossing_and_outside():
    wall = plane_wall(candidates=1)
    wall.half_thickness.fill_(0.2e-3)
    inside = torch.tensor([[[0.0, 0, 0.01]]], dtype=torch.float64)
    wall.update_candidates(inside)
    assert wall.margin.item() == 0  # Equal-distance facets need no contact force.
    wall.path_bound.fill_(0.001)
    assert bool(wall.candidate_coverage())  # d >=10mm-1mm exceeds tissue reach.
    wall.advance(inside, -inside, 0.0)
    assert not bool(wall.candidate_coverage())  # A wall-crossing path is not certified.
    wall.update_candidates(-inside)
    assert not bool(wall.candidate_coverage())  # Outside is never declared inactive.


def test_proved_inactive_query_cannot_gain_force_from_an_unrelated_cached_facet():
    # Deliberate open component fixture: the distant face has the wrong local
    # sign for this query. A lost nearest-facet identity must not create force
    # when the global-distance/path certificate already proves no contact.
    lower = np.array([[-0.1, -0.1, 0], [0.1, -0.1, 0], [0.0, 0.1, 0]])
    vertices = np.vstack((lower, lower + np.array([0.0, 0, 0.01])))
    wall = NativeShellWall(
        vertices,
        [[0, 1, 2], [3, 4, 5]],
        [True, True],
        device="cpu",
        dtype=torch.float64,
        node_count=1,
        candidates=1,
        closed_boundary=False,
    )
    wall.half_thickness.fill_(0.2e-3)
    q = torch.tensor([[[0.0, 0, 0.001]]], dtype=torch.float64, requires_grad=True)
    wall.update_candidates(q.detach())
    wall.candidates.fill_(1)
    wall.margin.zero_()
    assert wall._pairs(q)[0].item() < 0
    energy = wall.energy(
        q, q.new_tensor([1e-6]), q.new_tensor([0.4e-3]), torch.tensor([False]), 2e9
    )
    force = -torch.autograd.grad(energy, q)[0]
    assert energy.item() == 0
    assert force.abs().max().item() == 0
    assert bool(wall.candidate_coverage())


def test_wall_motion_and_state_restore_are_atomic_and_translation_covariant():
    wall = plane_wall()
    point = np.array([0.001, -0.002, 0.1e-3])
    energy, force = force_energy(wall, point)
    state = wall.state_dict()
    translation = wall.positions.new_tensor([0.004, -0.003, 0.002])
    wall.set_motion(wall.positions + translation, torch.zeros_like(wall.positions))
    moved_energy, moved_force = force_energy(wall, point + translation.numpy())
    torch.testing.assert_close(moved_energy, energy)
    torch.testing.assert_close(moved_force, force)
    wall.load_state_dict(state)
    invalid = wall.state_dict()
    invalid["positions"] += 0.001
    invalid["velocities"][0, 0] = float("nan")
    with pytest.raises(ValueError):
        wall.load_state_dict(invalid)
    for name, value in state.items():
        torch.testing.assert_close(wall.state_dict()[name], value, rtol=0, atol=0)


def test_closed_boundary_winding_and_cap_exclusion_contract():
    vertices = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
    outward = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    with pytest.raises(ValueError, match="inward winding"):
        NativeShellWall(
            vertices,
            outward,
            [False, True, True, True],
            device="cpu",
            dtype=torch.float64,
            node_count=1,
        )
    wall = NativeShellWall(
        vertices,
        outward[:, ::-1],
        [False, True, True, True],
        device="cpu",
        dtype=torch.float64,
        node_count=1,
    )
    assert wall.physical_face_ids.tolist() == [1, 2, 3]
    assert len(wall.triangles) == 3


def test_closed_wall_edge_and_vertex_normals_repel_outside_queries():
    vertices = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
    inward = np.array([[0, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]])
    wall = NativeShellWall(
        vertices,
        inward,
        [True] * 4,
        device="cpu",
        dtype=torch.float64,
        node_count=1,
        candidates=None,
    )
    _, edge_force = force_energy(wall, [-0.01, -0.01, 0.1])
    assert edge_force[0, 0, 0] > 0 and edge_force[0, 0, 1] > 0
    assert abs(edge_force[0, 0, 2]) < 1e-12
    _, vertex_force = force_energy(wall, [-0.01, -0.01, -0.01])
    assert torch.all(vertex_force > 0)


def test_wall_damping_uses_prescribed_relative_velocity_and_dissipates():
    wall = plane_wall()
    wall.velocities[:, 2] = 0.03
    x = torch.tensor([[[0.0, 0, 0.1e-3]]], dtype=torch.float64)
    wall.update_candidates(x)
    velocity = torch.tensor([[[0.0, 0, 0.03]]], dtype=torch.float64)
    thickness, fixed = torch.tensor([0.4e-3]), torch.tensor([False])
    torch.testing.assert_close(wall.damp(x, velocity, thickness, fixed, 5e4, 2e-6), velocity)
    velocity[..., 2] += 0.1
    damped = wall.damp(x, velocity, thickness, fixed, 5e4, 2e-6)
    assert 0 < damped[0, 0, 2] - 0.03 < 0.1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Native wall CUDA graph needs a GPU")
def test_native_wall_cuda_graph_matches_eager_and_preserves_wall_history():
    from cardioforger.components.leaflet_shell import BenchOptions, LeafletShell, disc_mesh

    mesh = disc_mesh(0.005, rings=2, sectors=8, z=0.1e-3)
    shell = LeafletShell(
        mesh,
        device="cuda:0",
        dtype=torch.float32,
        options=BenchOptions(thickness_m=0.4e-3, contact_normal_damping_per_s=5e4),
    )
    wall = plane_wall(nodes=len(mesh.vertices), device="cuda:0", dtype=torch.float32)
    wall.set_motion(wall.positions, torch.full_like(wall.positions, 0.01))
    shell.set_native_wall(wall)
    x, v = shell.initial_state()
    shell.update_contact_candidates(x)
    initial = wall.state_dict()
    pressure = torch.zeros(1, device="cuda:0", dtype=torch.float64)
    for _ in range(10):
        x, v = shell.step(x, v, pressure, refresh=False)
    endpoint = wall.state_dict()
    wall.load_state_dict(initial)
    run, gx, gv, _ = shell.graph_runner(10)
    for name, value in initial.items():
        torch.testing.assert_close(wall.state_dict()[name], value, rtol=0, atol=0)
    run()
    torch.testing.assert_close(gx, x, rtol=1e-6, atol=1e-10)
    torch.testing.assert_close(gv, v, rtol=1e-6, atol=1e-8)
    for name, value in endpoint.items():
        torch.testing.assert_close(wall.state_dict()[name], value, rtol=1e-6, atol=1e-14)


@pytest.mark.parametrize("backend", ["reference", "static_closest_cached"])
def test_extracted_motion_matches_literal_legacy_arithmetic_and_signed_zeros(backend):
    device = "cuda:0" if backend == "static_closest_cached" else "cpu"
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA required for cached signed-zero advance parity")
    wall = plane_wall(nodes=2, device=device)
    wall.positions[0, 2] = -0.0
    wall.set_execution_backend(backend)
    if backend == "reference":
        wall.velocities.copy_(wall.positions * 0.01)
    else:
        wall.velocities.fill_(-0.0)
    old = torch.tensor(
        [[[0.001, 0.002, 0.0001], [0.002, 0.003, 0.0002]]], device=device, dtype=torch.float64
    )
    positions = wall.positions.clone()
    path = wall.path_bound.clone()
    for i in range(8):
        new = old + 1e-7 * (i + 1)
        path.add_((new - old).norm(dim=-1).detach())
        if backend == "static_closest_cached":
            if not wall._execution.zero_advance_is_noop:
                positions.add_(2e-6 * wall.velocities)
        else:
            path.add_(
                2e-6 * wall.velocities.index_select(0, wall.wall_vertex_ids).norm(dim=-1).max()
            )
            positions.add_(2e-6 * wall.velocities)
        wall.advance(old, new, 2e-6)
        assert torch.equal(wall.positions.view(torch.int64), positions.view(torch.int64))
        assert torch.equal(wall.path_bound.view(torch.int64), path.view(torch.int64))
        old = new
