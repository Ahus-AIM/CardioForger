"""Independent signed-distance gradient and cache lifecycle checks."""

import pytest
import torch

from cardioforger.components.shell_wall_contact import NativeShellWall


def wall_fixture(device, dtype, nodes=7):
    return NativeShellWall(
        [[-0.01, -0.01, 0], [0.01, -0.01, 0], [0.01, 0.01, 0], [-0.01, 0.01, 0]],
        [[0, 1, 2], [0, 2, 3]],
        [True, True],
        device=device,
        dtype=dtype,
        node_count=nodes,
        candidates=2,
        closed_boundary=False,
    )


POINTS = [
    [0, 0, 0.1e-3],
    [0, 0, -0.1e-3],
    [0, 0, 0],
    [0.011, 0, -0.1e-3],
    [0.011, 0.011, -0.1e-3],
    [0, 0, 0.3e-3],
    [0.0021, -0.0042, 0.2e-3],
]


@pytest.mark.parametrize("backend", ["static_geometry", "static_closest", "static_closest_cached"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_static_pairs_force_and_damping_match_face_edge_vertex_oracle(device, dtype, backend):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    wall = wall_fixture(device, dtype)
    x = torch.tensor([POINTS], device=device, dtype=dtype, requires_grad=True)
    wall.update_candidates(x.detach())
    area = x.new_full((len(POINTS),), 1e-6)
    thick = x.new_full((len(POINTS),), 0.4e-3)
    fixed = torch.zeros(len(POINTS), device=device, dtype=torch.bool)
    velocity = torch.arange(x.numel(), device=device, dtype=torch.float64).reshape(x.shape) / 10

    def evaluate():
        pairs = wall._pairs(x)
        energy = wall.energy(x, area, thick, fixed, 2e9)
        force = -torch.autograd.grad(energy, x)[0]
        damped = wall.damp(x.detach(), velocity, thick, fixed, 50000, 2e-6)
        return (*[t.detach().clone() for t in pairs], energy.detach(), force, damped)

    reference = evaluate()
    wall.set_execution_backend(backend)
    actual = evaluate()
    atol = 2e-6 if dtype == torch.float32 else 2e-12
    for left, right in zip(actual, reference, strict=True):
        if left.dtype == torch.int64 or backend == "static_geometry":
            torch.testing.assert_close(left, right, rtol=0, atol=0)
        else:
            torch.testing.assert_close(
                left, right, rtol=2e-5 if dtype == torch.float32 else 2e-12, atol=atol
            )
    assert reference[-2][0, 2, 2] > 0  # Exact-on-wall derivative must not vanish.


def test_static_pose_restore_refreshes_cache_and_rejects_motion_without_partial_write():
    wall = wall_fixture("cpu", torch.float64, nodes=1)
    wall.set_execution_backend("static_closest")
    x = torch.tensor([[[0.0, 0, 0.1e-3]]], dtype=torch.float64)
    wall.update_candidates(x)
    before = wall._pairs(x)[0].clone()
    saved = wall.state_dict()
    state = wall.state_dict()
    state["positions"][:, 2] += 0.2e-3
    wall.load_state_dict(state)
    wall.update_candidates(x)
    torch.testing.assert_close(wall._pairs(x)[0], -before)
    wall.load_state_dict(saved)
    wall.update_candidates(x)
    torch.testing.assert_close(wall._pairs(x)[0], before)
    invalid = wall.state_dict()
    invalid["velocities"].fill_(1)
    with pytest.raises(ValueError, match="zero prescribed"):
        wall.load_state_dict(invalid)
    for key, value in saved.items():
        torch.testing.assert_close(getattr(wall, key), value)
    wall.set_execution_backend("reference")
    assert wall.execution_backend == "reference"


def test_analytic_distance_vjp_matches_finite_difference_at_edge():
    wall = wall_fixture("cpu", torch.float64, nodes=1)
    wall.set_execution_backend("static_closest")
    x = torch.tensor([[[0.011, 0, -0.1e-3]]], dtype=torch.float64, requires_grad=True)
    wall.update_candidates(x.detach())
    derivative = torch.autograd.grad(wall._pairs(x)[0].sum(), x)[0]
    for axis in range(3):
        delta = torch.zeros_like(x)
        delta[..., axis] = 1e-8
        numerical = (wall._pairs(x.detach() + delta)[0] - wall._pairs(x.detach() - delta)[0]) / 2e-8
        torch.testing.assert_close(derivative[..., axis], numerical, rtol=1e-8, atol=1e-8)


def test_default_reference_unchanged_and_invalid_backend_rejected():
    wall = wall_fixture("cpu", torch.float64)
    assert wall.execution_backend == "reference"
    assert wall._execution is None
    with pytest.raises(ValueError, match="Unknown"):
        wall.set_execution_backend("approximate")
    assert wall._execution is None


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("point", [[0.5, 0, 0], [0, 0, 0], [1, 0, 0]])
def test_zero_distance_folded_edge_preserves_selected_projection_vjp(device, point):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    wall = NativeShellWall(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]],
        [[0, 1, 2], [1, 0, 3]],
        [True, True],
        device=device,
        dtype=torch.float64,
        node_count=1,
        candidates=2,
        closed_boundary=False,
    )
    x = torch.tensor([[point]], device=device, dtype=torch.float64, requires_grad=True)
    wall.update_candidates(x.detach())
    original = wall._pairs(x)
    gradient = torch.autograd.grad(original[0].sum(), x)[0]
    wall.set_execution_backend("static_closest")
    actual = wall._pairs(x)
    accelerated = torch.autograd.grad(actual[0].sum(), x)[0]
    torch.testing.assert_close(actual[1], original[1], rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(accelerated, gradient, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_nonfinite_cuda_trial_does_not_read_outside_candidate_cache(bad):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    wall = wall_fixture("cuda", torch.float32, nodes=1)
    good = torch.tensor([[[0.0, 0, 0.1e-3]]], device="cuda", dtype=torch.float32)
    wall.update_candidates(good)
    wall.set_execution_backend("static_closest")
    query = good.clone()
    query[..., 0] = bad
    signed = wall._pairs(query)[0]
    torch.cuda.synchronize()
    assert not bool(torch.isfinite(signed).all())
    assert bool(torch.isfinite(wall._pairs(good)[0]).all())


def test_captured_wall_backend_cannot_invalidate_geometry_buffer_addresses():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    wall = wall_fixture("cuda", torch.float32, nodes=1)
    x = torch.tensor([[[0.0, 0, 0.1e-3]]], device="cuda", dtype=torch.float32)
    wall.update_candidates(x)
    wall.set_execution_backend("static_geometry")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        wall._pairs(x)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        signed = wall._pairs(x)[0]
    execution = wall._execution
    wall.set_execution_backend("static_geometry")
    assert wall._execution is execution
    with pytest.raises(ValueError, match="before graph capture"):
        wall.set_execution_backend("reference")
    graph.replay()
    torch.testing.assert_close(signed, torch.full_like(signed, 0.1e-3))


def test_cuda_dense_candidate_distance_preserves_double_precision_search():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from cardioforger.valves.leaflet_wall_contact import _closest_on_triangles

    wall = NativeShellWall(
        [[0, 0, 0], [0.012, 0, 0], [0, 0.009, 0], [0, 0, 0.01]],
        [[0, 1, 2], [1, 0, 3]],
        [True, True],
        device="cuda",
        dtype=torch.float32,
        node_count=64,
        candidates=1,
        closed_boundary=False,
    )
    generator = torch.Generator(device="cuda").manual_seed(817)
    x = torch.randn((1, 64, 3), generator=generator, device="cuda", dtype=torch.float64) * 0.01
    triangle = wall.positions[wall.triangles]
    query = x[:, :, None]
    original = (query - _closest_on_triangles(query, triangle[None, None])).norm(dim=-1)
    wall.update_candidates(x)
    candidates = wall.candidates.clone()
    wall.set_execution_backend("static_closest")
    distance = wall._execution.candidate_distances(x)
    torch.testing.assert_close(distance, original, rtol=2e-14, atol=2e-18)
    wall.update_candidates(x)
    torch.testing.assert_close(wall.candidates, candidates, rtol=0, atol=0)


def test_accelerated_distance_does_not_silently_supply_incomplete_second_derivatives():
    wall = wall_fixture("cpu", torch.float64, nodes=1)
    x = torch.tensor([[[0.011, 0, -0.1e-3]]], dtype=torch.float64, requires_grad=True)
    wall.update_candidates(x.detach())
    wall.set_execution_backend("static_closest")
    first = torch.autograd.grad(wall._pairs(x)[0].sum(), x, create_graph=True)[0]
    with pytest.raises(RuntimeError):
        torch.autograd.grad(first.sum(), x)


@pytest.mark.parametrize("backend", ["static_closest", "static_closest_cached"])
def test_geometry_refresh_policy_is_explicit_and_preserves_cached_tensor_addresses(backend):
    wall = wall_fixture("cpu", torch.float64, nodes=1)
    original = wall._reference_geometry
    calls = []

    def counted(**options):
        calls.append(1)
        return original(**options)

    wall._reference_geometry = counted
    wall.set_execution_backend(backend)
    execution = wall._execution
    addresses = tuple(t.data_ptr() for t in execution.geometry)
    x = torch.tensor([[[0.0, 0, 0.1e-3]]], dtype=torch.float64)
    for _ in range(3):
        wall.update_candidates(x)
        wall.advance(x, x, 2e-6)
    state = wall.state_dict()
    wall.load_state_dict(state)
    wall.update_candidates(x)
    assert tuple(t.data_ptr() for t in execution.geometry) == addresses
    assert len(calls) == (1 if backend == "static_closest_cached" else 6)


@pytest.mark.parametrize("name", ["positions", "velocities", "triangles", "edge_faces"])
def test_cached_geometry_detects_raw_alias_mutation_without_version_increment(name):
    wall = wall_fixture("cpu", torch.float64, nodes=1)
    wall.set_execution_backend("static_closest_cached")
    tensor = getattr(wall, name)
    version = tensor._version
    tensor.data.reshape(-1)[0] += 1
    assert tensor._version == version
    x = torch.tensor([[[0.0, 0, 0.1e-3]]], dtype=torch.float64)
    with pytest.raises(ValueError, match="Cached wall geometry or zero velocity changed"):
        wall.update_candidates(x)


def test_cached_geometry_rejects_storage_alias_replacement_even_with_identical_values():
    wall = wall_fixture("cpu", torch.float64, nodes=1)
    wall.set_execution_backend("static_closest_cached")
    wall.positions = wall.positions.view_as(wall.positions)
    x = torch.tensor([[[0.0, 0, 0.1e-3]]], dtype=torch.float64)
    with pytest.raises(ValueError, match="storage or version changed"):
        wall.update_candidates(x)


def test_cached_changed_pose_restore_fails_before_any_state_write():
    wall = wall_fixture("cpu", torch.float64, nodes=1)
    wall.set_execution_backend("static_closest_cached")
    original = wall.state_dict()
    changed = wall.state_dict()
    changed["positions"][:, 2] += 1e-4
    changed["path_bound"].fill_(1)
    with pytest.raises(ValueError, match="changed prescribed pose"):
        wall.load_state_dict(changed)
    for name, value in original.items():
        torch.testing.assert_close(getattr(wall, name), value, rtol=0, atol=0)


@pytest.mark.parametrize("negative_position_zero", [False, True])
@pytest.mark.parametrize("negative_velocity_zero", [False, True])
@pytest.mark.parametrize("nonfinite_path", [False, True])
def test_cached_zero_wall_advance_preserves_reference_bits_and_nonfinite_leaflet_path(
    negative_position_zero, negative_velocity_zero, nonfinite_path
):
    walls = [wall_fixture("cpu", torch.float64, nodes=1) for _ in range(2)]
    for wall in walls:
        if negative_position_zero:
            wall.positions[0, 2] = -0.0
        if negative_velocity_zero:
            wall.velocities[0, 2] = -0.0
    walls[1].set_execution_backend("static_closest_cached")
    x = torch.tensor([[[0.0, 0, 0.1e-3]]], dtype=torch.float64)
    end = x + 1e-5
    if nonfinite_path:
        end[..., 0] = float("nan")
    for _ in range(3):
        for wall in walls:
            wall.advance(x, end, 2e-6)
    for name in ("positions", "path_bound"):
        left, right = (getattr(wall, name).view(torch.int64) for wall in walls)
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    assert walls[0].candidate_coverage() == walls[1].candidate_coverage()


def test_cached_zero_alias_sign_change_cannot_invalidate_noop_certificate():
    wall = wall_fixture("cpu", torch.float64, nodes=1)
    wall.positions[0, 2] = -0.0
    wall.velocities[0, 2] = -0.0
    wall.set_execution_backend("static_closest_cached")
    assert wall._execution.zero_advance_is_noop
    old_version = wall.velocities._version
    wall.velocities.data[0, 2] = +0.0
    assert wall.velocities._version == old_version
    x = torch.tensor([[[0.0, 0, 0.1e-3]]], dtype=torch.float64)
    with pytest.raises(ValueError, match="zero velocity changed"):
        wall.update_candidates(x)


def test_cached_signed_zero_velocity_restore_fails_before_any_state_write():
    wall = wall_fixture("cpu", torch.float64, nodes=1)
    wall.set_execution_backend("static_closest_cached")
    original = wall.state_dict()
    staged = wall.state_dict()
    staged["velocities"][0, 2] = -0.0
    staged["path_bound"].fill_(1)
    with pytest.raises(ValueError, match="zero-velocity baseline bits"):
        wall.load_state_dict(staged)
    for name, value in original.items():
        actual = getattr(wall, name)
        if value.dtype == torch.float64:
            actual, value = actual.view(torch.int64), value.view(torch.int64)
        torch.testing.assert_close(actual, value, rtol=0, atol=0)
