"""Moving-surface quadrature, exact kinematics and conservative cap profiles."""

from dataclasses import replace

import numpy as np
import pytest

from cardioforger.flow.vortical_geometry import (
    VorticalReplay,
    conservative_port_correction,
    prepare_surface_quadrature,
    save_vortical_replay,
)


def two_chamber_boxes():
    nodes = (
        np.array(
            [
                [0, 0, 0],
                [1, 0, 0],
                [1, 1, 0],
                [0, 1, 0],
                [0, 0, 1],
                [1, 0, 1],
                [1, 1, 1],
                [0, 1, 1],
            ],
            dtype=float,
        )
        * 0.01
    )
    quads = np.array(
        [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]],
    )
    faces = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    groups_lv = np.tile([1, 2, 0, 0, 0, 0], 2)
    groups_la = np.tile([3, 4, 5, 6, 7, 0], 2)
    return (
        np.r_[nodes, nodes + np.array([0.03, 0, 0])],
        np.r_[faces, faces + 8],
        np.repeat([0, 1], len(faces)),
        np.r_[groups_lv, groups_la],
    )


def synthetic_replay():
    nodes, triangles, chambers, groups = two_chamber_boxes()
    quadrature = prepare_surface_quadrature(
        nodes,
        triangles,
        chambers,
        groups,
        spacing_m=0.02,
    )
    # A known affine motion in each chamber, with a distinct translation.
    following = nodes.copy()
    following[:8] = nodes[:8] * [1.1, 1.2, 0.95] + [0.001, 0, 0]
    following[8:] = (nodes[8:] - [0.03, 0, 0]) * [0.9, 1.05, 1.1] + [0.031, 0, 0]
    poses = [quadrature.evaluate(value) for value in (nodes, following)]
    return VorticalReplay(
        np.array([0.0, 0.1]),
        np.array([nodes, following]),
        np.array([[1e-6, 2e-6, 3e-6], [2e-6, 1e-6, 4e-6]]),
        quadrature,
        np.array([value["positions_m"] for value in poses]),
        np.array([value["area_vectors_m2"] for value in poses]),
        {},
    )


def test_connected_patches_preserve_port_identity_area_and_oriented_closure():
    nodes, triangles, chambers, groups = two_chamber_boxes()
    quadrature = prepare_surface_quadrature(
        nodes,
        triangles,
        chambers,
        groups,
        spacing_m=0.02,
    )
    assert quadrature.marker_count == 12  # two triangles per planar square
    sample = quadrature.evaluate(nodes)
    for marker in range(quadrature.marker_count):
        source = quadrature.triangle_marker_ids == marker
        assert np.unique(chambers[source]).tolist() == [quadrature.chamber_ids[marker]]
        assert np.unique(groups[source]).tolist() == [quadrature.boundary_group_ids[marker]]
    np.testing.assert_allclose(sample["areas_m2"], 1e-4)
    np.testing.assert_allclose(sample["surface_areas_m2"], sample["areas_m2"])
    for chamber in (0, 1):
        selection = quadrature.chamber_ids == chamber
        np.testing.assert_allclose(sample["area_vectors_m2"][selection].sum(0), 0, atol=1e-19)
    assert quadrature.diagnostics["marker_count"] < len(triangles)
    assert abs(quadrature.diagnostics["vector_area_norm_loss_fraction"]) < 1e-14


def test_motion_derivative_and_closed_surface_volume_rate_are_consistent():
    replay = synthetic_replay()
    time, delta = 0.04, 1e-7
    frame = replay.sample(time)
    measured = replay.sample(time + delta).positions_m - replay.sample(time - delta).positions_m
    np.testing.assert_allclose(frame.wall_velocity_m_s, measured / (2 * delta), atol=2e-10)
    np.testing.assert_allclose(
        frame.marker_volume_rate_m3_s,
        frame.source_volume_rate_m3_s,
        atol=1e-20,
    )
    # Analytic volume derivative of the anisotropically scaling LV box.
    fraction = time / 0.1
    scale, rate = 1 + fraction * np.array([0.1, 0.2, -0.05]), np.array([1.0, 2.0, -0.5])
    assert frame.source_volume_rate_m3_s[0] == pytest.approx(
        1e-6 * np.prod(scale) * np.sum(rate / scale),
        rel=1e-13,
    )


def test_hermite_preserves_saved_endpoints_derivative_and_reports_analytic_overshoot():
    replay = synthetic_replay()
    nodes = replay.source_positions_m[0]
    velocity = np.zeros_like(nodes)
    velocity[:, 0] = 1.0
    replay = replace(
        replay,
        source_positions_m=np.array([nodes, nodes]),
        source_velocities_m_s=np.array([velocity, -velocity]),
        motion_mode="hermite",
    )
    for time, expected_velocity in ((0.0, velocity), (0.1, -velocity)):
        position, speed = replay.interpolate_source_motion(time)
        np.testing.assert_allclose(position, nodes, atol=1e-16)
        np.testing.assert_allclose(speed, expected_velocity, atol=1e-16)
    time, delta = 0.037, 1e-7
    position, speed = replay.interpolate_source_motion(time)
    earlier, _ = replay.interpolate_source_motion(time - delta)
    later, _ = replay.interpolate_source_motion(time + delta)
    np.testing.assert_allclose(speed, (later - earlier) / (2 * delta), atol=1e-10)
    frame = replay.sample(time)
    earlier_frame, later_frame = replay.sample(time - delta), replay.sample(time + delta)
    np.testing.assert_allclose(
        frame.wall_velocity_m_s,
        (later_frame.positions_m - earlier_frame.positions_m) / (2 * delta),
        atol=2e-10,
    )
    np.testing.assert_allclose(position[:, 0] - nodes[:, 0], time * (1 - time / 0.1))
    bounds = replay.motion_bounds_report()
    assert bounds["maximum_coordinate_overshoot_beyond_interval_endpoints_m"] == pytest.approx(
        0.025
    )
    assert bounds["continuous_source_bounds_m"][1][0] == pytest.approx(nodes[:, 0].max() + 0.025)


def test_uniform_port_profiles_integrate_exactly_and_preserve_conservative_mitral_flux():
    replay = synthetic_replay()
    frame = replay.sample(0.037)
    relative = frame.target_velocity_m_s - frame.wall_velocity_m_s
    flux = np.sum(relative * frame.normals, axis=1) * frame.areas_m2
    integrated = np.bincount(frame.boundary_group_ids, weights=flux, minlength=8)
    np.testing.assert_allclose(integrated[1:], frame.port_flow_m3_s, atol=1e-20)
    assert integrated[0] == pytest.approx(0, abs=1e-20)
    assert frame.port_flow_m3_s[0] == pytest.approx(-frame.port_flow_m3_s[2], abs=1e-20)
    np.testing.assert_allclose(frame.corrected_compatibility_residual_m3_s, 0, atol=1e-20)
    assert np.linalg.norm(frame.port_correction_m3_s) > 0
    np.testing.assert_allclose(
        frame.port_flow_m3_s - frame.raw_port_flow_m3_s,
        frame.port_correction_m3_s,
    )
    assert len(frame.chamber(0).positions_m) == 6
    assert set(frame.chamber(1).boundary_group_ids) == {0, 3, 4, 5, 6, 7}
    with pytest.raises(ValueError, match="outside"):
        replay.sample(-0.01)


def test_port_correction_is_minimum_speed_and_not_an_independent_mitral_source():
    areas = np.array([1, 2, 3, 4, 5, 6, 7]) * 1e-4
    residual = np.array([2e-6, -3e-6])
    correction = conservative_port_correction(areas, residual)
    np.testing.assert_allclose([correction[:2].sum(), correction[2:].sum()], -residual)
    assert correction[0] == -correction[2]
    # Two feasible null-space variations must be orthogonal in the objective's
    # area-weighted inner product; perturbations strictly increase the cost.
    for variation in (
        np.array([-1, 1, 1, -1, 0, 0, 0]) * 1e-6,
        np.array([0, 0, 0, 1, -1, 0, 0]) * 1e-6,
    ):
        assert np.sum(correction * variation / areas) == pytest.approx(0, abs=1e-20)
        assert np.sum((correction + variation) ** 2 / areas) > np.sum(correction**2 / areas)
    with pytest.raises(ValueError, match="Positive"):
        conservative_port_correction(np.zeros(7), residual)


def test_prepared_arrays_are_external_explicit_and_no_pickle(tmp_path):
    replay = synthetic_replay()
    path = tmp_path / "boundary-replay.npz"
    save_vortical_replay(path, replay)
    with np.load(path, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["source_positions_m"], replay.source_positions_m)
        assert "compatibility" in str(data["metadata"])
    with pytest.raises(FileExistsError):
        save_vortical_replay(path, replay)
