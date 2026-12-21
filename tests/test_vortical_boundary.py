"""Independent FEM, source-conservative physical profiles and distributed rows."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_vortical_geometry import synthetic_replay

from cardioforger.flow.coarse_flow_geometry import PORT_NAMES, _rim
from cardioforger.flow.vortical_boundary import (
    DeviceDistributedBoundary,
    distributed_boundary_data,
    load_rim_cap_profile,
    prepare_rim_cap_profile,
    save_rim_cap_profile,
    validate_rim_cap_profile,
)
from cardioforger.flow.vortical_geometry import (
    VorticalReplay,
    prepare_surface_quadrature,
)
from cardioforger.flow.vortical_replay import DeviceBoundaryReplay


def refined_boxes(scale=1.0, reverse=False):
    base = synthetic_replay()
    positions = list(base.source_positions_m.transpose(1, 0, 2) * scale)
    faces, chambers, groups = [], [], []
    for chamber in (0, 1):
        for face in range(6):
            pair = np.array([chamber * 12 + face, chamber * 12 + face + 6])
            rim = _rim(base.quadrature.triangles[pair])
            center = len(positions)
            positions.append(base.source_positions_m[:, rim].mean(1) * scale)
            for first, last in zip(rim, np.roll(rim, -1), strict=True):
                faces.append([first, last, center])
                chambers.append(chamber)
                groups.append(base.boundary_group_ids[base.quadrature.triangle_marker_ids[pair[0]]])
    positions = np.asarray(positions).transpose(1, 0, 2)
    faces, groups, chambers = np.asarray(faces), np.asarray(groups), np.asarray(chambers)
    if reverse:
        faces = faces[:, ::-1]
    ports = tuple(
        SimpleNamespace(
            name=PORT_NAMES[group - 1],
            group_id=group,
            triangle_indices=np.flatnonzero(groups == group),
            rim_vertex_ids=_rim(faces[groups == group]),
        )
        for group in range(1, 8)
    )
    geometry = SimpleNamespace(
        source_node_ids=np.arange(len(positions[0])),
        reference_nodes_m=positions[0],
        triangles=faces,
        ports=ports,
        fingerprint=lambda: "synthetic-refined-boxes",
    )
    if reverse:
        return geometry, None
    quadrature = prepare_surface_quadrature(
        positions[0],
        faces,
        chambers,
        groups,
        spacing_m=0.02 * scale,
    )
    speed = (positions[1] - positions[0]) / 0.1
    pose = [quadrature.evaluate(nodes) for nodes in positions]
    replay = VorticalReplay(
        base.times_s,
        positions,
        base.hydraulic_flows_m3_s,
        quadrature,
        np.asarray([p["positions_m"] for p in pose]),
        np.asarray([p["area_vectors_m2"] for p in pose]),
        {"source_geometry_fingerprint": geometry.fingerprint()},
        np.stack((0.7 * speed, 1.3 * speed)),
        "hermite",
    )
    return geometry, replay


def test_reference_surface_fem_exact_center_scaling_winding_and_failure_policy(tmp_path):
    geometry, _ = refined_boxes()
    profile = prepare_rim_cap_profile(geometry)
    validate_rim_cap_profile(geometry, profile)
    assert not profile.node_values.flags.writeable
    # Every cap is a 1cm square with a single center vertex. The P1 weak
    # solution is exactly length^2/12 there, with a zero prescribed rim.
    for port in geometry.ports:
        interior = np.setdiff1d(
            np.unique(geometry.triangles[port.triangle_indices]), port.rim_vertex_ids
        )
        np.testing.assert_allclose(profile.poisson_solution_m2[interior], 0.01**2 / 12, rtol=1e-13)
        np.testing.assert_array_equal(profile.node_values[interior], 1)
        np.testing.assert_array_equal(profile.node_values[port.rim_vertex_ids], 0)
    scaled, _ = refined_boxes(scale=3)
    np.testing.assert_allclose(
        prepare_rim_cap_profile(scaled).poisson_solution_m2,
        profile.poisson_solution_m2 * 9,
        atol=1e-18,
    )
    reversed_geometry, _ = refined_boxes(reverse=True)
    np.testing.assert_allclose(
        prepare_rim_cap_profile(reversed_geometry).poisson_solution_m2,
        profile.poisson_solution_m2,
        atol=1e-18,
    )
    path = tmp_path / "profile.npz"
    save_rim_cap_profile(path, profile)
    assert load_rim_cap_profile(path, geometry).fingerprint() == profile.fingerprint()
    with pytest.raises(FileExistsError):
        save_rim_cap_profile(path, profile)
    with np.load(path, allow_pickle=False) as data:
        corrupted = {key: data[key].copy() for key in data.files}
    corrupted["node_values"] *= 0.9
    np.savez(tmp_path / "corrupted.npz", **corrupted)
    with pytest.raises(ValueError, match="fingerprint"):
        load_rim_cap_profile(tmp_path / "corrupted.npz")
    broken = replace(profile, node_values=np.ones_like(profile.node_values))
    with pytest.raises(ValueError, match="zero"):
        validate_rim_cap_profile(geometry, broken)
    no_interior = SimpleNamespace(**vars(geometry))
    no_interior.ports = tuple(
        SimpleNamespace(
            **{
                **vars(p),
                "rim_vertex_ids": np.unique(geometry.triangles[p.triangle_indices]),
            }
        )
        for p in geometry.ports
    )
    with pytest.raises(ValueError, match="no interior"):
        prepare_rim_cap_profile(no_interior)


@pytest.mark.parametrize("mode", ["linear", "hermite"])
def test_distributed_gpu_formulas_match_cpu_exact_source_closure_and_physical_targets(mode):
    geometry, replay = refined_boxes()
    replay = replace(replay, motion_mode=mode)
    profile = prepare_rim_cap_profile(geometry)
    device = DeviceDistributedBoundary(
        DeviceBoundaryReplay(replay, device="cpu", dtype=torch.float64),
        profile,
        spacing_m=0.002,
    )
    barycentric = np.array(
        [[1 / 3] * 3, [2 / 3, 1 / 6, 1 / 6], [1 / 6, 2 / 3, 1 / 6], [1 / 6, 1 / 6, 2 / 3]]
    )
    for stamp in (0.0, 0.023, 0.071, 0.1):
        data = distributed_boundary_data(replay, profile, stamp)
        for chamber in (0, 1):
            boundary = device.sample(stamp, chamber)
            selected = data["chamber_ids"] == chamber
            faces = data["triangles"][selected]
            count = len(faces)
            assert len(boundary.position_m) == 4 * count
            assert count > np.sum(replay.chamber_ids == chamber)  # no patch ghost centroids
            points = np.einsum("qv,fvc->fqc", barycentric, data["positions_m"][faces])
            wall = np.einsum("qv,fvc->fqc", barycentric, data["source_velocity_m_s"][faces])
            value = np.einsum("qv,fv->fq", barycentric, profile.node_values[faces])
            group = data["boundary_group_ids"][selected]
            coefficient = np.r_[0, data["port_flow_m3_s"] / data["profile_cap_integral_m2"]]
            target = (
                wall
                + (coefficient[group, None] * value)[:, :, None]
                * data["face_normals"][selected, None]
            )

            def rows(values):
                return np.concatenate((values[:, 0], values[:, 1:].reshape(-1, *values.shape[2:])))

            np.testing.assert_allclose(boundary.position_m.numpy(), rows(points), atol=1e-16)
            np.testing.assert_allclose(
                boundary.target_velocity_m_s.numpy(), rows(target), atol=1e-14
            )
            np.testing.assert_allclose(boundary.wall_velocity_m_s.numpy(), rows(wall), atol=1e-15)
            np.testing.assert_array_equal(
                boundary.normal_only.numpy(), np.arange(4 * count) >= count
            )
            weights = np.r_[
                np.ones(count),
                np.repeat(
                    np.sqrt(data["face_areas_m2"][selected] / (3 * 0.002**2)),
                    3,
                ),
            ]
            np.testing.assert_allclose(boundary.constraint_weights.numpy(), weights, atol=1e-14)
            for name in (
                "port_flow_m3_s",
                "raw_port_flow_m3_s",
                "port_correction_m3_s",
                "source_volume_rate_m3_s",
                "profile_cap_integral_m2",
            ):
                np.testing.assert_allclose(
                    device.last_geometry[name].numpy(), data[name], atol=1e-18
                )
            # Both independently usable sets integrate exactly the SAME physical
            # P1 cap profile and corrected Q. Areas must never be double-counted.
            relative = boundary.target_velocity_m_s - boundary.wall_velocity_m_s
            normal_flux = (relative * boundary.normal).sum(1) * boundary.area_m2
            for subset in (slice(0, count), slice(count, None)):
                measured = np.bincount(
                    boundary.port_id[subset].numpy(),
                    weights=normal_flux[subset].numpy(),
                    minlength=8,
                )
                for g in np.unique(group):
                    if g:
                        assert measured[g] == pytest.approx(
                            data["port_flow_m3_s"][g - 1], abs=1e-18
                        )
            source_rate = data["source_volume_rate_m3_s"]
            q = data["port_flow_m3_s"]
            np.testing.assert_allclose(
                source_rate + np.array([q[:2].sum(), q[2:].sum()]), 0, atol=1e-18
            )
            assert q[0] == -q[2]


def test_independent_duffy_audit_measures_an_analytic_affine_field():
    geometry, replay = refined_boxes()
    profile = prepare_rim_cap_profile(geometry)
    device = DeviceDistributedBoundary(
        DeviceBoundaryReplay(replay, device="cpu", dtype=torch.float64),
        profile,
        spacing_m=0.002,
    )

    class UniformTranslation:
        dtype = torch.float64

        def sample_velocity(self, positions):
            return torch.ones_like(positions) * 0.03

    for chamber in (0, 1):
        coarse = device.dense_audit(UniformTranslation(), 0.037, chamber, order=4)
        fine = device.dense_audit(UniformTranslation(), 0.037, chamber, order=8)
        assert coarse["wall_normal_rms_m_s"] == pytest.approx(
            fine["wall_normal_rms_m_s"], rel=1e-13
        )
        assert coarse["wall_absolute_leak_ml_s"] == pytest.approx(
            fine["wall_absolute_leak_ml_s"], rel=1e-13
        )
        assert coarse["profile_sha256"] == fine["profile_sha256"]
        assert coarse["source_geometry_fingerprint"] == geometry.fingerprint()
    with pytest.raises(ValueError, match="order"):
        device.dense_audit(UniformTranslation(), 0.037, 0, order=3)
