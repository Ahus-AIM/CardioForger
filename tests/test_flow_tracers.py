"""Real 3-D advection, explicit particle lifecycle and physical slab projection."""

import numpy as np
import pytest

from cardioforger.flow.flow_tracers import (
    TracerCloud,
    TracerStatus,
    VelocityGrid,
    advance_tracers,
    project_slab,
    sample_cap_injection,
    seed_uniform,
)


def grid(function, shape=(17, 17, 17), spacing=0.125):
    axes = [np.arange(n) * spacing - 1 for n in shape]
    coordinates = np.stack(np.meshgrid(*axes, indexing="ij"))
    return VelocityGrid(function(coordinates), np.ones(shape, bool), [-1, -1, -1], spacing)


def cloud_at(points, field):
    cloud = TracerCloud.empty()
    cloud.inject(points, time_s=0, source="initial_uniform", contains=field.contains)
    return cloud


def test_trilinear_affine_velocity_preserves_components_and_outside_is_nan():
    field = grid(lambda x: np.stack((x[0] + 2 * x[1], 3 * x[2], x[1] - x[2])))
    points = np.array([[0.13, -0.29, 0.18], [1, 1, 1], [-1, -1, -1]])
    expected = np.column_stack(
        (points[:, 0] + 2 * points[:, 1], 3 * points[:, 2], points[:, 1] - points[:, 2])
    )
    np.testing.assert_allclose(field.sample(points), expected, atol=1e-15)
    assert np.isnan(field.sample([[2, 0, 0]])).all()
    assert not field.contains([[np.nan, 0, 0]])[0]


def test_rk2_constant_translation_and_temporal_ramp_are_three_dimensional():
    velocity = np.array([0.2, -0.1, 0.3])
    field = grid(lambda x: np.broadcast_to(velocity[:, None, None, None], x.shape).copy())
    cloud = cloud_at([[0, 0, 0]], field)
    advance_tracers(cloud, field, field, start_s=0, end_s=0.2, max_step_s=0.01)
    np.testing.assert_allclose(cloud.position_m, [0.2 * velocity], atol=1e-14)
    assert cloud.distance_m[0] == pytest.approx(np.linalg.norm(0.2 * velocity))
    ramp = VelocityGrid(2 * field.velocity_m_s, field.fluid_mask, field.origin_m, field.spacing_m)
    cloud = cloud_at([[0, 0, 0]], field)
    advance_tracers(cloud, field, ramp, start_s=0, end_s=0.2, max_step_s=0.01)
    np.testing.assert_allclose(cloud.position_m, [0.3 * velocity], atol=1e-14)


def test_rk2_rotating_field_converges_to_actual_3d_helical_path():
    field = grid(lambda x: np.stack((-x[1], x[0], np.full_like(x[0], 0.1))))
    error = []
    for dt in (0.02, 0.01):
        cloud = cloud_at([[0.3, 0, 0]], field)
        advance_tracers(cloud, field, field, start_s=0, end_s=0.5, max_step_s=dt)
        expected = [0.3 * np.cos(0.5), 0.3 * np.sin(0.5), 0.05]
        error.append(np.linalg.norm(cloud.position_m[0] - expected))
    assert error[0] / error[1] == pytest.approx(4, rel=0.02)


def test_wall_crossing_stops_and_never_recycles_or_invents_distance():
    field = grid(lambda x: np.stack((np.ones_like(x[0]), 0 * x[0], 0 * x[0])))
    cloud = cloud_at([[0, 0, 0]], field)

    def inside(points, time):
        return (points[:, 0] < 0.13) & field.inside_grid(points)

    advance_tracers(cloud, field, field, start_s=0, end_s=0.3, max_step_s=0.01, contains=inside)
    assert cloud.status[0] == TracerStatus.WALL_CROSSING
    assert cloud.position_m[0, 0] <= 0.13
    before = cloud.snapshot()
    advance_tracers(cloud, field, field, start_s=0.3, end_s=0.4, contains=inside)
    np.testing.assert_array_equal(cloud.position_m, before["position_m"])
    np.testing.assert_array_equal(cloud.distance_m, before["distance_m"])
    cloud.inject([[0, 0, 0]], time_s=0.4, source="MV_injection", contains=field.contains)
    np.testing.assert_array_equal(cloud.particle_id, [0, 1])
    assert cloud.advected_steps[-1] == 0 and cloud.distance_m[-1] == 0
    assert cloud.source[-1] == "MV_injection"


def test_cap_exits_are_explicit_and_not_wall_or_traversed_paths():
    field = grid(lambda x: np.stack((np.ones_like(x[0]), 0 * x[0], 0 * x[0])))
    cloud = cloud_at([[0, 0, 0]], field)
    advance_tracers(
        cloud,
        field,
        field,
        start_s=0,
        end_s=0.2,
        max_step_s=0.01,
        contains=lambda points, time: points[:, 0] < 0.1,
        classify_exit=lambda old, attempted, time: np.full(len(old), TracerStatus.CAP_EXIT),
    )
    assert cloud.status[0] == TracerStatus.CAP_EXIT
    assert 0.1 <= cloud.terminal_time_s[0] <= 0.11
    assert cloud.distance_m[0] < 0.1


def test_uniform_seeding_is_deterministic_and_respects_dark_fluid_mask():
    field = grid(lambda x: x * 0)
    field.fluid_mask[:8] = False
    first = seed_uniform(field, 200, seed=217)
    np.testing.assert_array_equal(first, seed_uniform(field, 200, seed=217))
    assert field.contains(first).all()
    assert np.ptp(first[:, 0]) > 0.8
    with pytest.raises(ValueError, match="inside fluid"):
        cloud_at([[-0.5, 0, 0]], field)


def test_projection_uses_3d_slab_not_flattened_fake_streamlines():
    plane = dict(
        origin=np.zeros(3), u=np.array([1, 0, 0]), v=np.array([0, 1, 0]), normal=np.array([0, 0, 1])
    )
    selected, xy, alpha = project_slab(
        [[0.001, 0.002, 0], [0, 0, 0.002], [0, 0, -0.004], [0, 0, 0.005]], plane
    )
    np.testing.assert_array_equal(selected, [True, True, True, False])
    np.testing.assert_allclose(xy[0], [1, 2])
    np.testing.assert_allclose(alpha, [1, 0.6, 0.2])


def test_native_velocity_callback_is_used_without_planarization():
    field = grid(lambda x: x * 0)
    cloud = cloud_at([[0, 0, 0]], field)
    advance_tracers(
        cloud,
        field,
        field,
        start_s=0,
        end_s=0.1,
        sample_velocity=lambda points, time: np.broadcast_to([0.1, 0.2, 0.3], points.shape),
    )
    np.testing.assert_allclose(cloud.position_m, [[0.01, 0.02, 0.03]], atol=1e-15)


def test_area_weighted_cap_births_have_uniform_barycentres_and_inward_si_offset():
    # Disconnected triangular caps have areas 1/2 and 2: sampling ratio is 1:4.
    vertices = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [10, 0, 0], [12, 0, 0], [10, 2, 0]])
    faces = np.array([[0, 1, 2], [3, 4, 5]])
    births = sample_cap_injection(
        vertices, faces, 20000, offset_m=0.001, rng=np.random.default_rng(931)
    )
    first = births[:, 0] < 5
    assert first.mean() == pytest.approx(0.2, abs=0.01)
    np.testing.assert_allclose(births[:, 2], -0.001)
    np.testing.assert_allclose(births[first, :2].mean(0), [1 / 3, 1 / 3], atol=0.015)
    np.testing.assert_array_equal(
        births,
        sample_cap_injection(
            vertices, faces, 20000, offset_m=0.001, rng=np.random.default_rng(931)
        ),
    )
    with pytest.raises(ValueError, match="outside fluid"):
        sample_cap_injection(
            vertices,
            faces,
            2,
            offset_m=0.001,
            rng=np.random.default_rng(931),
            contains=lambda points: points[:, 2] > 0,
        )


def test_batched_surface_queries_match_exact_locator_on_tangent_and_nonstar_geometry():
    from cardioforger.flow.vortical_audit import SurfaceLocator
    from cardioforger.flow.vortical_tracer_replay import contains_vectorized

    vertices = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float)
    cube_faces = np.array(
        [
            [0, 1, 3],
            [0, 3, 2],
            [4, 6, 7],
            [4, 7, 5],
            [0, 4, 5],
            [0, 5, 1],
            [2, 3, 7],
            [2, 7, 6],
            [0, 2, 6],
            [0, 6, 4],
            [1, 5, 7],
            [1, 7, 3],
        ]
    )
    cells = [
        vertices + np.array([i, j, 0]) for i in range(3) for j in range(3) if i in (0, 2) or j == 0
    ]
    full = np.concatenate(cells)
    nodes, inverse = np.unique(full, axis=0, return_inverse=True)
    faces = np.concatenate([inverse[8 * i : 8 * (i + 1)][cube_faces] for i in range(len(cells))])
    _, first, counts = np.unique(
        np.sort(faces, axis=1), axis=0, return_index=True, return_counts=True
    )
    faces = faces[first[counts == 1]]
    locator = SurfaceLocator(nodes, faces, bin_width_m=0.7)
    rng = np.random.default_rng(917)
    queries = np.r_[
        rng.uniform([-0.2, -0.2, -0.2], [3.2, 3.2, 1.2], (1000, 3)),
        nodes,
        nodes[faces].mean(1),
        [[0.5, 2.5, 0.5], [1.5, 2.5, 0.5]],
    ]
    np.testing.assert_array_equal(contains_vectorized(locator, queries), locator.contains(queries))
    np.testing.assert_array_equal(contains_vectorized(locator, queries[-2:]), [True, False])
    tetra = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
    tetra_faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    locator = SurfaceLocator(tetra, tetra_faces, bin_width_m=0.2)
    queries = np.array(
        [[0.0, 0, 0.5], [0.5, 0.5, 0.5], [0.2, 0.2, 0.1], [0.5, 0.5, 0], [0, 0, -0.1]]
    )
    np.testing.assert_array_equal(contains_vectorized(locator, queries), locator.contains(queries))


@pytest.mark.parametrize("kind", ["affine_shear", "rigid_rotation", "nonlinear_face_values"])
def test_mac_sampler_matches_actual_face_offsets_and_native_transfer(kind):
    from types import SimpleNamespace

    import torch

    from cardioforger.flow.flow_tracers import MACVelocityGrid
    from cardioforger.flow.vortical_flow import _MarkerTransfer

    shape, h, origin = (9, 10, 11), 0.002, np.array([-0.01, -0.02, -0.03])
    centers = np.stack(
        np.meshgrid(*[origin[i] + np.arange(shape[i]) * h for i in range(3)], indexing="ij"),
        axis=-1,
    )
    matrix = np.array([[0.0, 3, 0], [0, 0, 2], [4, 0, 0]])
    if kind == "rigid_rotation":
        matrix = np.array([[0.0, -3, 2], [3, 0, -1], [-2, 1, 0]])
    raw = np.empty((3, *shape))
    for component in range(3):
        positions = centers.copy()
        positions[..., component] -= h / 2
        raw[component] = (positions @ matrix.T + [0.1, -0.2, 0.3])[..., component]
        if kind == "nonlinear_face_values":
            raw[component] += 800 * positions[..., component] ** 2
    field = MACVelocityGrid(raw, np.ones(shape, bool), origin, h)
    points = origin + np.random.default_rng(223).uniform(1, 6, (100, 3)) * h
    fake = SimpleNamespace(
        shape=shape,
        device=torch.device("cpu"),
        dtype=torch.float64,
        origin_m=torch.tensor(origin - h / 2),
        spacing_m=torch.full((3,), h, dtype=torch.float64),
    )
    expected = _MarkerTransfer(fake, torch.tensor(points)).interpolate(torch.tensor(raw)).numpy()
    np.testing.assert_allclose(field.sample(points), expected, atol=2e-15)
    if kind != "nonlinear_face_values":
        np.testing.assert_allclose(
            field.sample(points), points @ matrix.T + [0.1, -0.2, 0.3], atol=2e-15
        )
    else:
        face = origin + np.array([2.5, 3, 3]) * h
        assert field.sample(face[None])[0, 0] == pytest.approx(raw[0, 3, 3, 3], abs=1e-15)
    assert np.isnan(field.sample([origin - 2 * h])).all()
    assert np.isnan(field.sample([origin + (np.array(shape) - 1) * h])).all()


def translating_box(speed):
    from cardioforger.flow.vortical_tracer_replay import MovingSurface

    vertices = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float)
    faces = np.array(
        [
            [0, 1, 3],
            [0, 3, 2],
            [4, 6, 7],
            [4, 7, 5],
            [0, 4, 5],
            [0, 5, 1],
            [2, 3, 7],
            [2, 7, 6],
            [0, 2, 6],
            [0, 6, 4],
            [1, 5, 7],
            [1, 7, 3],
        ]
    )
    groups = np.zeros(12, int)
    groups[10:] = 2

    class Replay:
        times_s = np.array([0.0, 0.01])

        def interpolate_source_motion(self, stamp):
            return vertices + np.array([0, 0, speed * stamp]), np.broadcast_to(
                [0, 0, speed], vertices.shape
            )

    return MovingSurface(Replay(), faces, groups)


@pytest.mark.parametrize("wall_speed", [0.5, -0.5])
def test_paired_time_exit_finds_translating_cap_when_static_classifier_misses(wall_speed):
    field = grid(
        lambda x: np.stack((x[0] * 0, x[0] * 0, np.full_like(x[0], 0.7))),
        shape=(25, 25, 25),
        spacing=0.1,
    )
    point = [[0.5, 0.5, 0.99995]]
    surface = translating_box(wall_speed)
    old = cloud_at(point, field)
    advance_tracers(
        old,
        field,
        field,
        start_s=0,
        end_s=0.001,
        contains=surface.contains,
        classify_exit=surface.classify,
    )
    assert old.status[0] == TracerStatus.WALL_CROSSING
    corrected = cloud_at(point, field)
    advance_tracers(
        corrected,
        field,
        field,
        start_s=0,
        end_s=0.001,
        contains=surface.contains,
        classify_exit_timed=surface.classify_timed,
    )
    assert corrected.status[0] == TracerStatus.CAP_EXIT
    expected = 0.00005 / (0.7 - wall_speed)
    assert corrected.terminal_time_s[0] == pytest.approx(expected, abs=1e-9)
    assert corrected.distance_m[0] == pytest.approx(0.7 * expected, abs=1e-9)
    assert surface.events[-1]["reason"] == "certified_moving_cap_exit"
    assert surface.events[-1]["nearest_distance_m"] < 2e-7


def test_moving_exit_keeps_cap_rim_ambiguity_as_numerical_wall():
    field = grid(
        lambda x: np.stack((x[0] * 0, x[0] * 0, np.full_like(x[0], 0.7))),
        shape=(25, 25, 25),
        spacing=0.1,
    )
    surface = translating_box(0.5)
    cloud = cloud_at([[0.9999998, 0.5, 0.99995]], field)
    advance_tracers(
        cloud,
        field,
        field,
        start_s=0,
        end_s=0.001,
        contains=surface.contains,
        classify_exit_timed=surface.classify_timed,
    )
    assert cloud.status[0] == TracerStatus.WALL_CROSSING
    assert surface.events[-1]["reason"] == "ambiguous_boundary_group"


def test_loader_requires_known_velocity_layout_and_preserves_legacy(tmp_path):
    from cardioforger.flow.flow_tracers import MACVelocityGrid
    from cardioforger.flow.vortical_tracer_replay import read_field

    field = grid(lambda x: x * 0)
    data = dict(
        time_s=0.0,
        velocity_m_s=field.velocity_m_s,
        fluid_mask=field.fluid_mask,
        origin_m=field.origin_m,
        spacing_m=0.125,
        source_position_m=np.zeros((4, 3)),
        source_triangles=np.zeros((1, 3), int),
        source_group_ids=np.zeros(1, int),
    )
    np.savez(tmp_path / "legacy.npz", **data)
    assert read_field(tmp_path / "legacy.npz")[1].layout == "cell-centered"
    np.savez(tmp_path / "mac.npz", velocity_layout="mac-lower-faces", **data)
    assert isinstance(read_field(tmp_path / "mac.npz")[1], MACVelocityGrid)
    np.savez(tmp_path / "unknown.npz", velocity_layout="unknown", **data)
    with pytest.raises(ValueError, match="Unknown saved velocity layout"):
        read_field(tmp_path / "unknown.npz")


def test_composite_spline_matches_physical_torch_sampler_and_continuous_divergence():
    import torch

    from cardioforger.flow.flow_tracers import CompositeBSplineVelocityGrid
    from cardioforger.flow.vortical_flow import VorticalFlow
    from cardioforger.flow.vortical_transfer import CompositeBSplineTransfer

    solver = VorticalFlow((12, 13, 14), [-0.5, -0.7, -0.9], 0.1, device="cpu", dtype=torch.float64)
    generator = torch.Generator().manual_seed(719)
    raw = solver.project_velocity(
        torch.randn((3, *solver.shape), generator=generator, dtype=torch.float64)
    )[0]
    solver.velocity = raw
    points = solver.origin_m.numpy() + np.random.default_rng(411).uniform(3, 8, (100, 3)) * 0.1
    field = CompositeBSplineVelocityGrid(
        raw.numpy(), np.ones(solver.shape, bool), solver.origin_m.numpy() + 0.05, 0.1
    )
    expected = CompositeBSplineTransfer(solver, torch.tensor(points)).interpolate(raw).numpy()
    np.testing.assert_allclose(field.sample(points), expected, atol=4e-15)
    epsilon = 1e-6
    divergence = np.zeros(len(points))
    for axis in range(3):
        delta = np.eye(3)[axis] * epsilon
        divergence += (
            field.sample(points + delta)[:, axis] - field.sample(points - delta)[:, axis]
        ) / (2 * epsilon)
    np.testing.assert_allclose(divergence, 0, atol=5e-8)
    assert np.isnan(field.sample([solver.origin_m.numpy()])).all()


def test_composite_spline_reproduces_divergence_free_affine_field_on_native_faces():
    from cardioforger.flow.flow_tracers import CompositeBSplineVelocityGrid

    shape, h, origin = (12, 13, 14), 0.1, np.array([-0.45, -0.65, -0.85])
    matrix = np.array([[1.0, 2, 0], [0, -0.5, 3], [4, 0, -0.5]])
    centers = np.stack(
        np.meshgrid(*[origin[i] + np.arange(shape[i]) * h for i in range(3)], indexing="ij"),
        axis=-1,
    )
    raw = np.empty((3, *shape))
    for component in range(3):
        faces = centers.copy()
        faces[..., component] -= h / 2
        raw[component] = (faces @ matrix.T + [0.1, -0.2, 0.3])[..., component]
    field = CompositeBSplineVelocityGrid(raw, np.ones(shape, bool), origin, h)
    points = origin + np.random.default_rng(617).uniform(2, 8, (100, 3)) * h
    np.testing.assert_allclose(
        field.sample(points), points @ matrix.T + [0.1, -0.2, 0.3], atol=4e-15
    )
    assert np.trace(matrix) == 0


def test_p1_cap_births_match_area_mass_and_exact_barycentric_density():
    vertices = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [10, 0, 0], [12, 0, 0], [10, 2, 0]])
    triangles = np.array([[0, 1, 2], [3, 4, 5]])
    profile = np.array([1.0, 0, 0, 2, 2, 2])
    births = sample_cap_injection(
        vertices,
        triangles,
        80000,
        offset_m=0.001,
        rng=np.random.default_rng(736),
        nodal_profile=profile,
    )
    first = births[:, 0] < 5
    # Areas .5 and 2; integrated profile masses .5/3 and 4.
    assert first.mean() == pytest.approx(1 / 25, abs=0.002)
    barycentric = np.column_stack(
        (1 - births[first, 0] - births[first, 1], births[first, 0], births[first, 1])
    )
    np.testing.assert_allclose(barycentric.mean(0), [0.5, 0.25, 0.25], atol=0.015)
    np.testing.assert_allclose(births[~first, :2].mean(0), [10 + 2 / 3, 2 / 3], atol=0.01)
    np.testing.assert_allclose(births[:, 2], -0.001)
    with pytest.raises(ValueError, match="Positive integrated"):
        sample_cap_injection(
            vertices,
            triangles,
            1,
            offset_m=0.001,
            rng=np.random.default_rng(7),
            nodal_profile=np.zeros(6),
        )


def test_p1_cap_barycentric_mean_for_general_weights_matches_exact_integral():
    vertices = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0]])
    weights = np.array([0.2, 1.0, 3.0])
    births = sample_cap_injection(
        vertices,
        np.array([[0, 1, 2]]),
        40000,
        offset_m=0.001,
        rng=np.random.default_rng(83),
        nodal_profile=weights,
    )
    barycentric = np.column_stack((1 - births[:, 0] - births[:, 1], births[:, 0], births[:, 1]))
    expected = (weights.sum() + weights) / (4 * weights.sum())
    np.testing.assert_allclose(barycentric.mean(0), expected, atol=0.004)


def test_cbs_metadata_dispatch_and_authoritative_profile_override(tmp_path):
    from types import SimpleNamespace

    from cardioforger.flow.flow_tracers import CompositeBSplineVelocityGrid
    from cardioforger.flow.vortical_boundary import RimCapProfile, save_rim_cap_profile
    from cardioforger.flow.vortical_tracer_replay import load_inlet_profile, read_field

    field = grid(lambda x: x * 0)
    np.savez(
        tmp_path / "cbs.npz",
        time_s=0.0,
        velocity_m_s=field.velocity_m_s,
        fluid_mask=field.fluid_mask,
        origin_m=field.origin_m,
        spacing_m=0.125,
        source_position_m=np.zeros((4, 3)),
        source_triangles=np.zeros((1, 3), int),
        source_group_ids=np.zeros(1, int),
        velocity_layout="mac-lower-faces",
        interpolation_kernel="cbs4-3",
    )
    assert isinstance(read_field(tmp_path / "cbs.npz")[1], CompositeBSplineVelocityGrid)
    replay = SimpleNamespace(
        source_positions_m=np.zeros((2, 4, 3)),
        provenance={"source_geometry_fingerprint": "geometry-a"},
    )
    profile = RimCapProfile(
        np.array([0.0, 1, 0, 2]), np.array([0.0, 0.1, 0, 0.2]), "geometry-a", {}
    )
    save_rim_cap_profile(tmp_path / "canonical.npz", profile)
    save_rim_cap_profile(tmp_path / "same.npz", profile)
    producer = dict(
        boundary_mode="distributed", boundary_profile_path=str(tmp_path / "canonical.npz")
    )
    loaded, provenance = load_inlet_profile(producer, tmp_path, replay, tmp_path / "same.npz")
    np.testing.assert_array_equal(loaded.node_values, profile.node_values)
    assert provenance["source_geometry_fingerprint"] == "geometry-a"
    different = RimCapProfile(
        np.array([0.0, 2, 0, 2]), np.array([0.0, 0.1, 0, 0.2]), "geometry-a", {}
    )
    save_rim_cap_profile(tmp_path / "different.npz", different)
    with pytest.raises(ValueError, match="differs from the producer"):
        load_inlet_profile(producer, tmp_path, replay, tmp_path / "different.npz")
    with pytest.raises(ValueError, match="cannot change"):
        load_inlet_profile({}, tmp_path, replay, tmp_path / "canonical.npz")
    assert load_inlet_profile({}, tmp_path, replay)[0] is None


@pytest.mark.parametrize("kind", ["cell-centered", "mac", "cbs"])
def test_different_integer_crops_preserve_physical_velocity_and_advection(kind):
    from cardioforger.flow.flow_tracers import (
        CompositeBSplineVelocityGrid,
        MACVelocityGrid,
    )

    cls = {
        "cell-centered": VelocityGrid,
        "mac": MACVelocityGrid,
        "cbs": CompositeBSplineVelocityGrid,
    }[kind]
    shape, origin, h = (14, 15, 16), np.array([-0.65, -0.75, -0.85]), 0.1
    # Nonuniform samples detect a wrong crop origin or lost component offset;
    # constant velocity would mask either indexing mistake.
    velocity = np.random.default_rng(136).normal(scale=0.02, size=(3, *shape))
    full = cls(velocity, np.ones(shape, bool), origin, h)

    def crop(lower, upper):
        lower, upper = np.array(lower), np.array(upper)
        selection = tuple(slice(a, b) for a, b in zip(lower, upper, strict=True))
        return cls(
            velocity[(slice(None), *selection)],
            np.ones(tuple(upper - lower), bool),
            origin + lower * h,
            h,
        )

    first, last = crop([0, 1, 0], [12, 14, 15]), crop([1, 0, 1], [14, 13, 16])
    cloud = cloud_at([[0.0, 0, 0]], first)
    reference = cloud_at([[0.0, 0, 0]], full)
    advance_tracers(cloud, first, last, start_s=0, end_s=0.02)
    advance_tracers(reference, full, full, start_s=0, end_s=0.02)
    np.testing.assert_allclose(cloud.position_m, reference.position_m, atol=2e-18)
    np.testing.assert_array_equal(cloud.status, [TracerStatus.ACTIVE])
    shifted = cls(last.velocity_m_s, last.fluid_mask, last.origin_m + np.array([0.025, 0, 0]), h)
    with pytest.raises(ValueError, match="integer-aligned"):
        advance_tracers(cloud, first, shifted, start_s=0.02, end_s=0.03)


def test_missing_crop_stencil_is_grid_exit_not_nonfinite_or_synthetic_padding():
    first = grid(lambda x: np.stack((np.ones_like(x[0]) * 0.1, x[0] * 0, x[0] * 0)))
    last = VelocityGrid(
        first.velocity_m_s,
        first.fluid_mask,
        first.origin_m + np.array([3.0, 0, 0]),
        first.spacing_m,
    )
    cloud = cloud_at([[0.0, 0, 0]], first)
    advance_tracers(cloud, first, last, start_s=0, end_s=0.01)
    assert cloud.status[0] == TracerStatus.GRID_EXIT
    np.testing.assert_array_equal(cloud.position_m, [[0, 0, 0]])
    assert cloud.distance_m[0] == 0
