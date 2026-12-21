"""Independent NumPy/Torch replay agreement and nonconvex containment audits."""

from dataclasses import replace

import numpy as np
import pytest
import torch
from test_vortical_geometry import synthetic_replay

from cardioforger.flow.vortical_audit import SurfaceLocator, surface_flux_audit
from cardioforger.flow.vortical_replay import DeviceBoundaryReplay


def _moving_replay(mode):
    replay = synthetic_replay()
    interval_speed = np.diff(replay.source_positions_m, axis=0)[0] / np.diff(replay.times_s)[0]
    perturbation = np.sin(np.arange(interval_speed.size)).reshape(interval_speed.shape) * 0.002
    velocities = np.stack(
        (0.7 * interval_speed + perturbation, 1.3 * interval_speed - perturbation)
    )
    return replace(replay, motion_mode=mode, source_velocities_m_s=velocities)


@pytest.mark.parametrize("mode", ["linear", "hermite"])
def test_device_replay_matches_independent_cpu_motion_geometry_and_flux_ledger(mode):
    replay = _moving_replay(mode)
    device = DeviceBoundaryReplay(replay, device="cpu", dtype=torch.float64)
    for stamp in (0.0, 0.013, 0.05, 0.089, 0.1):
        expected_pose, expected_speed = replay.interpolate_source_motion(stamp)
        position, velocity, hydraulic = device.source_pose(stamp)
        np.testing.assert_allclose(position.numpy(), expected_pose, atol=1e-16, rtol=1e-13)
        np.testing.assert_allclose(velocity.numpy(), expected_speed, atol=1e-15, rtol=1e-12)
        np.testing.assert_allclose(
            hydraulic.numpy(),
            replay.hydraulic_flows_m3_s[0] * (1 - stamp / 0.1)
            + replay.hydraulic_flows_m3_s[1] * stamp / 0.1,
            atol=1e-20,
        )
        frame = replay.sample(stamp)
        for chamber in (0, 1):
            expected = frame.chamber(chamber)
            actual = device.sample(stamp, chamber)
            for field, expected_field in (
                ("position_m", "positions_m"),
                ("target_velocity_m_s", "target_velocity_m_s"),
                ("normal", "normals"),
                ("area_m2", "areas_m2"),
                ("wall_velocity_m_s", "wall_velocity_m_s"),
                ("port_id", "boundary_group_ids"),
            ):
                np.testing.assert_allclose(
                    getattr(actual, field).numpy(),
                    getattr(expected, expected_field),
                    atol=1e-14,
                    rtol=1e-11,
                )
            for field in (
                "raw_port_flow_m3_s",
                "port_correction_m3_s",
                "port_flow_m3_s",
                "raw_compatibility_residual_m3_s",
            ):
                np.testing.assert_allclose(
                    device.last_geometry[field].numpy(),
                    getattr(frame, field),
                    atol=1e-19,
                    rtol=1e-11,
                )
            flux = (
                (actual.target_velocity_m_s * actual.normal * actual.area_m2[:, None]).sum().item()
            )
            assert flux == pytest.approx(0, abs=1e-18)


def test_dense_device_audit_matches_independent_all_source_triangle_formula_and_units():
    replay = _moving_replay("hermite")
    device = DeviceBoundaryReplay(replay, device="cpu", dtype=torch.float64)
    stamp = 0.037
    # An analytic affine field gives an independent velocity sampler. Include
    # shear and translation so relative wall subtraction and all normals matter.
    matrix = torch.tensor(
        [[0.1, 0.2, 0.3], [-0.2, -0.1, 0.1], [0.3, -0.2, 0.0]], dtype=torch.float64
    )
    translation = torch.tensor([0.011, -0.007, 0.005], dtype=torch.float64)

    class AnalyticField:
        dtype = torch.float64

        def sample_velocity(self, positions):
            return positions @ matrix.T + translation

    field = AnalyticField()
    vertices, speeds = replay.interpolate_source_motion(stamp)
    face_chambers = replay.chamber_ids[replay.quadrature.triangle_marker_ids]
    groups = replay.boundary_group_ids[replay.quadrature.triangle_marker_ids]
    for chamber in (0, 1):
        selected = face_chambers == chamber
        faces = replay.quadrature.triangles[selected]
        sampled = field.sample_velocity(torch.tensor(vertices[faces].mean(1))).numpy()
        independent = surface_flux_audit(
            vertices,
            faces,
            groups[selected],
            sampled,
            speeds[faces].mean(1),
        )
        audited = device.dense_audit(field, stamp, chamber)
        for key in ("wall_normal_rms_m_s", "wall_net_leak_ml_s", "wall_absolute_leak_ml_s"):
            assert audited[key] == pytest.approx(independent[key], rel=1e-12, abs=1e-15)
        for group, value in independent["relative_port_flux_ml_s"].items():
            assert audited["relative_port_flux_ml_s"][group] == pytest.approx(value, rel=1e-12)
            assert audited["port_flux_error_ml_s"][group] == pytest.approx(
                value - audited["target_relative_port_flux_ml_s"][group],
                rel=1e-12,
            )


def test_device_replay_float32_outputs_preserve_double_precision_geometry_and_units():
    replay = _moving_replay("hermite")
    device = DeviceBoundaryReplay(replay, device="cpu", dtype=torch.float32)
    actual = device.sample(0.037, 1)
    expected = replay.sample(0.037).chamber(1)
    assert actual.position_m.dtype == torch.float32
    assert actual.target_velocity_m_s.dtype == torch.float32
    assert actual.area_m2.dtype == torch.float32
    assert actual.port_id.dtype == torch.int64
    assert device.last_geometry["position"].dtype == torch.float64
    assert device.last_geometry["port_flow_m3_s"].dtype == torch.float64
    np.testing.assert_allclose(actual.normal.norm(dim=1).numpy(), 1, atol=1e-7)
    np.testing.assert_allclose(
        actual.target_velocity_m_s.numpy(),
        expected.target_velocity_m_s,
        atol=1e-9,
        rtol=1e-7,
    )
    flux = (actual.target_velocity_m_s * actual.normal * actual.area_m2[:, None]).sum().item()
    assert abs(flux) < 1e-12


@pytest.mark.parametrize("stamp", [-0.01, 0.11, np.nan, np.inf, -np.inf])
def test_device_replay_rejects_invalid_times(stamp):
    device = DeviceBoundaryReplay(_moving_replay("hermite"), device="cpu", dtype=torch.float64)
    with pytest.raises(ValueError):
        device.source_pose(stamp)


@pytest.mark.parametrize("invalid", ["unknown_mode", "missing_saved_velocity"])
def test_device_replay_rejects_motion_that_cannot_match_cpu(invalid):
    replay = _moving_replay("hermite")
    if invalid == "unknown_mode":
        replay = replace(replay, motion_mode="unknown")
    else:
        replay = replace(replay, source_velocities_m_s=None)
    with pytest.raises(ValueError):
        DeviceBoundaryReplay(replay, device="cpu", dtype=torch.float64)


def _nonstar_u_surface():
    """Boundary of seven face-connected voxels: a non-star-shaped U prism."""
    occupied = {(x, y, 0) for x in range(3) for y in range(3) if y == 0 or x != 1}
    vertices, triangles, indices = [], [], {}
    for x, y, z in sorted(occupied):
        quads = (
            ((-1, 0, 0), [(x, y, z), (x, y, z + 1), (x, y + 1, z + 1), (x, y + 1, z)]),
            (
                (1, 0, 0),
                [(x + 1, y, z), (x + 1, y + 1, z), (x + 1, y + 1, z + 1), (x + 1, y, z + 1)],
            ),
            ((0, -1, 0), [(x, y, z), (x + 1, y, z), (x + 1, y, z + 1), (x, y, z + 1)]),
            (
                (0, 1, 0),
                [(x, y + 1, z), (x, y + 1, z + 1), (x + 1, y + 1, z + 1), (x + 1, y + 1, z)],
            ),
            ((0, 0, -1), [(x, y, z), (x, y + 1, z), (x + 1, y + 1, z), (x + 1, y, z)]),
            (
                (0, 0, 1),
                [(x, y, z + 1), (x + 1, y, z + 1), (x + 1, y + 1, z + 1), (x, y + 1, z + 1)],
            ),
        )
        for (dx, dy, dz), quad in quads:
            if (x + dx, y + dy, z + dz) in occupied:
                continue
            ids = []
            for point in quad:
                if point not in indices:
                    indices[point] = len(vertices)
                    vertices.append(point)
                ids.append(indices[point])
            triangles.extend(([ids[0], ids[1], ids[2]], [ids[0], ids[2], ids[3]]))
    return np.asarray(vertices, dtype=float), np.asarray(triangles, dtype=int)


def test_locator_handles_nonstar_concavity_coplanar_seams_and_orientation():
    vertices, triangles = _nonstar_u_surface()
    points = np.array(
        [
            [0.5, 2.5, 0.5],
            [2.5, 2.5, 0.5],
            [1.5, 0.5, 0.5],
            [1.5, 1.5, 0.5],
            [1.5, 2.5, 0.5],
            [0.5, 0.5, 1.5],
        ]
    )
    for faces in (triangles, triangles[:, ::-1]):
        locator = SurfaceLocator(vertices, faces, bin_width_m=0.7)
        np.testing.assert_array_equal(
            locator.contains(points), [True, True, True, False, False, False]
        )
        mask = locator.grid_mask((3, 3, 1), [0.5, 0.5, 0.5], 1.0)
        np.testing.assert_array_equal(
            mask[:, :, 0], [[True, True, True], [True, False, False], [True, True, True]]
        )


def test_locator_ray_touching_only_an_apex_does_not_invent_an_interior_column():
    vertices = np.array([[0, 0, 1], [1, 0, 0], [1, 1, 0], [0.8, -1, 0]], dtype=float)
    triangles = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    locator = SurfaceLocator(vertices, triangles, bin_width_m=0.3)
    np.testing.assert_array_equal(locator.contains([[0, 0, 0.5], [0.76, 0, 0.2]]), [False, True])
    np.testing.assert_array_equal(
        locator.grid_mask((1, 1, 3), [0, 0, 0.25], 0.25).reshape(-1),
        [False, False, False],
    )


def test_dense_output_clock_retains_source_knots_without_tiny_duplicate_intervals():
    from cardioforger.flow.vortical_replay import output_times

    source = 17.621 + np.arange(3) * (0.01 + 1.2e-14)
    times = output_times(source, source[0], source[-1], interval_ms=2)
    assert len(times) == 11
    np.testing.assert_allclose(np.diff(times), 0.002, atol=1e-12, rtol=0)
    assert times[0] == source[0] and times[-1] == source[-1]
    assert min(abs(times - source[1])) < 1e-10
    np.testing.assert_allclose(output_times(source, source[0], source[-1]), source)
    with pytest.raises(ValueError, match="positive"):
        output_times(source, source[0], source[-1], interval_ms=0)
    with pytest.raises(ValueError, match="collide"):
        output_times([0, 0.0001, 0.002], 0, 0.002, interval_ms=1)


def test_integer_native_crop_preserves_cbs_sampling_and_all_sample_bits():
    from cardioforger.flow.flow_tracers import CompositeBSplineVelocityGrid
    from cardioforger.flow.vortical_replay import field_grid_arrays

    rng = np.random.default_rng(7621)
    shape, spacing = (24, 25, 26), 0.0015
    origin = np.array([-0.02, 0.007, 0.03])
    velocity = rng.normal(size=(3, *shape)).astype(np.float32)
    pressure = rng.normal(size=shape).astype(np.float32)
    mask = np.ones(shape, dtype=bool)
    bounds = origin + spacing * np.array([[8, 7, 9], [13, 14, 15]])
    cropped = field_grid_arrays(
        velocity, mask, origin, spacing, pressure=pressure, crop_points=bounds
    )
    original_grid = CompositeBSplineVelocityGrid(velocity, mask, origin, spacing)
    cropped_grid = CompositeBSplineVelocityGrid(
        cropped["velocity_m_s"], cropped["fluid_mask"], cropped["origin_m"], spacing
    )
    points = rng.uniform(bounds[0], bounds[1], size=(100, 3))
    np.testing.assert_allclose(
        cropped_grid.sample(points), original_grid.sample(points), atol=2e-14, rtol=0
    )
    assert np.shares_memory(cropped["velocity_m_s"], velocity)
    assert np.shares_memory(cropped["pressure_fluctuation_pa"], pressure)
    assert cropped["velocity_m_s"].dtype == velocity.dtype
    assert cropped["velocity_m_s"].size < velocity.size
    minimal = field_grid_arrays(velocity, mask, origin, spacing)
    assert "pressure_fluctuation_pa" not in minimal
    np.testing.assert_array_equal(minimal["velocity_m_s"], velocity)
