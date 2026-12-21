"""Shared-root prescribed prototype: actual seams/topology, not a simulated beat."""

import json
from dataclasses import replace

import numpy as np
import pytest

from cardioforger.components.rounded_aortic_geometry import (
    RoundedAorticSpec,
    export_rounded_aortic_geometry,
    generate_rounded_aortic_geometry,
    prescribed_pose,
    root_radius,
)


@pytest.fixture(scope="module")
def geometry():
    return generate_rounded_aortic_geometry()


def test_root_has_exact_nominal_ends_three_smooth_lobes_and_bound():
    spec = RoundedAorticSpec()
    theta = np.linspace(-np.pi, np.pi, 361)
    np.testing.assert_allclose(root_radius(theta, 0, spec)[0], 0.0124, atol=1e-15)
    np.testing.assert_allclose(
        root_radius(theta, spec.commissure_height_m, spec)[0], 0.013, atol=1e-15
    )
    centres = np.radians([90, 210, 330])
    np.testing.assert_allclose(
        root_radius(centres, spec.commissure_height_m / 2, spec)[0], 0.016, atol=1e-15
    )
    for z in np.linspace(0, spec.commissure_height_m, 31):
        a = root_radius(theta, z, spec)
        b = root_radius(theta + 2 * np.pi / 3, z, spec)
        for x, y in zip(a, b, strict=True):
            np.testing.assert_allclose(x, y, atol=1e-14, rtol=0)
        assert np.max(a[0]) <= 0.016 + 1e-15


def test_root_derivatives_match_direct_finite_differences():
    spec = RoundedAorticSpec()
    for theta, z in [(-np.pi, 0.005), (0.0, 0.008), (0.8, 0.012), (np.pi, 0.016)]:
        _, rt, rz = root_radius(theta, z, spec)
        ht, hz = 1e-6, 1e-8
        dt = (root_radius(theta + ht, z, spec)[0] - root_radius(theta - ht, z, spec)[0]) / (2 * ht)
        dz = (root_radius(theta, z + hz, spec)[0] - root_radius(theta, z - hz, spec)[0]) / (2 * hz)
        assert rt == pytest.approx(float(dt), abs=1e-11)
        assert rz == pytest.approx(float(dz), abs=1e-8)


def test_all_fixed_nodes_share_root_coordinates_for_every_design_pose(geometry):
    g = geometry
    ids = g["attachment_leaflet_vertex_ids"]
    roots = g["attachment_root_vertex_ids"]
    assert set(np.flatnonzero(g["fixed_mask"])) == set(ids)
    assert len(ids) == 75
    for opening in np.linspace(0, 1, 21):
        p = prescribed_pose(g, float(opening))
        np.testing.assert_array_equal(p[ids], g["root_vertices_m"][roots])
    assert g["metadata"]["cusp_centres_deg"] == [90, 210, 330]
    assert g["metadata"]["noncoronary_cusp_id"] == 2
    assert "Unrolled" in g["metadata"]["registration"]


def test_root_is_manifold_with_only_the_two_explicit_open_port_loops(geometry):
    t = geometry["root_triangles"]
    edges = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    unique, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    assert counts.max() == 2
    actual = {tuple(edge) for edge in unique[counts == 1]}
    expected = set()
    for key in ["root_inlet_vertex_ids", "root_outlet_vertex_ids"]:
        ids = geometry[key]
        expected.update(tuple(sorted(edge)) for edge in zip(ids, np.roll(ids, -1), strict=True))
    assert actual == expected


def test_prescribed_poses_stay_finite_inside_root_and_keep_nonzero_cells(geometry):
    g = geometry
    tri = g["sharedleaflet_triangles"]
    spec = RoundedAorticSpec()
    for opening in np.linspace(0, 1, 21):
        p = prescribed_pose(g, float(opening))
        assert np.isfinite(p).all()
        corners = p[tri]
        area = (
            np.linalg.norm(
                np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1
            )
            / 2
        )
        assert area.min() > 1e-9
        radius = np.linalg.norm(p[:, :2], axis=1)
        wall = root_radius(np.arctan2(p[:, 1], p[:, 0]), p[:, 2], spec)[0]
        assert np.max(radius - wall) < 1e-12
        low = p[:, 2] <= 0.005
        assert np.all(radius[low] <= 0.0134 + 0.8 * p[low, 2] + 1e-12)
        high = (p[:, 2] >= 0.007) & (p[:, 2] <= 0.013)
        assert np.all(radius[high] <= 0.016 + 1e-12)
        # Each triangle stays in its own convex 120-degree cusp sector. This
        # proves separation of sector interiors, not same-leaflet collision freedom.
        for cusp in range(3):
            nodes = np.unique(tri[g["triangle_leaflet_ids"] == cusp])
            phi = np.radians(90 + 120 * cusp)
            u = p[nodes, :2] @ np.array([np.cos(phi), np.sin(phi)])
            v = p[nodes, :2] @ np.array([-np.sin(phi), np.cos(phi)])
            assert np.min(np.sqrt(3) * u - abs(v)) > -1e-12


def test_mercedes_seam_ids_and_open_triangle_describe_geometry_not_a_seal(geometry):
    g = geometry
    pairs = g["closed_seam_vertex_pairs"]
    gaps = np.linalg.norm(
        g["leaflet_closed_vertices_m"][pairs[:, 0]] - g["leaflet_closed_vertices_m"][pairs[:, 1]],
        axis=1,
    )
    assert pairs.shape == (195, 2) and np.any(gaps > 0)
    assert np.any(g["band_mask"])
    heights = g["design_band_height_by_free_edge_m"]
    assert heights.min() == pytest.approx(0) and heights.max() == pytest.approx(
        RoundedAorticSpec().coaptation_band_height_m
    )
    summary = g["metadata"]["numeric_summary"]
    closed, opened = summary["closed_open_projected_free_boundary_area_m2"]
    assert opened > closed * 3 and opened > 100e-6
    assert summary["closed_seam_nominal_thickness_overlap_pairs_excluding_fixed"] > 0
    assert "No contact area" in summary["contact_limit"]
    assert summary["proper_crossing_audit"].startswith("Not performed")


def test_tangent_claim_is_restricted_to_analytic_nonzero_collar_columns(geometry):
    g = geometry
    root = g["root_vertices_m"][g["attachment_root_vertex_ids"]]
    theta = np.arctan2(root[:, 1], root[:, 0])
    rz = root_radius(theta, root[:, 2])[2]
    tangent = np.column_stack([rz * np.cos(theta), rz * np.sin(theta), np.ones(len(root))])
    for key in ["attachment_derivative_closed_m", "attachment_derivative_open_m"]:
        derivative = g[key]
        assert derivative.shape == root.shape
        active = np.linalg.norm(derivative, axis=1) > 1e-15
        assert np.any(active) and np.any(~active)
        np.testing.assert_allclose(np.cross(derivative[active], tangent[active]), 0, atol=1e-15)
    assert "C0 only" in g["metadata"]["continuity"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"annulus_radius_m": 0},
        {"sinus_radius_m": 0.02},
        {"across": 5},
        {"radial": 2.5},
        {"thickness_m": -1},
        {"nodule_thickness_scale": 0.5},
        {"free_edge_centre_height_m": np.nan},
    ],
)
def test_invalid_spec_rejected(kwargs):
    with pytest.raises(ValueError):
        RoundedAorticSpec(**kwargs)


def test_export_is_explicit_geometry_only_and_replay_matches_design(tmp_path, geometry):
    path = export_rounded_aortic_geometry(tmp_path / "prototype")
    metadata = json.loads(path.read_text())
    assert metadata["schema"] == "rounded-aortic-design-1"
    assert "no pressure solution" in metadata["poses"]
    assert "not a watertight" in metadata["ports"]
    with np.load(path.parent / metadata["archive"], allow_pickle=False) as saved:
        assert saved["prescribed_poses_m"].shape == (21, len(geometry["fixed_mask"]), 3)
        np.testing.assert_array_equal(
            saved["prescribed_poses_m"][0], geometry["leaflet_closed_vertices_m"]
        )
        np.testing.assert_array_equal(
            saved["prescribed_poses_m"][-1], geometry["leaflet_open_vertices_m"]
        )
    with pytest.raises(FileExistsError):
        export_rounded_aortic_geometry(tmp_path / "prototype")
    with pytest.raises(ValueError):
        prescribed_pose(geometry, 1.1)


def test_sampling_change_preserves_parameter_spec_and_same_chart():
    spec = replace(RoundedAorticSpec(), across=12, radial=6, band_rows=2, root_half_rows=3)
    g = generate_rounded_aortic_geometry(spec)
    assert g["metadata"]["spec"]["annulus_radius_m"] == 0.0124
    assert len(g["attachment_leaflet_vertex_ids"]) == 39
