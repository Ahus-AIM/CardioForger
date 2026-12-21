"""Opt-in main-lumen ownership, basal preservation and conforming local topology."""

import numpy as np
import pytest

from cardioforger.valves.aortic_connected_lumen import (
    _split_faces,
    build_native_aortic_hinge,
    connected_aortic_support,
    native_anchor_targets,
    native_geodesic_path,
    native_section_path,
    redistribute_native_material_band,
    refit_aortic_connected_lumen,
    repair_aortic_hinge_band,
)


def tube_fixture():
    n = 8
    theta = np.arange(n) * 2 * np.pi / n
    root = np.array(
        [[0.01 * np.cos(t), 0.01 * np.sin(t), z] for z in (0.0, 0.01, 0.02) for t in theta]
    )
    side = []
    for j in range(2):
        for i in range(n):
            a, b = j * n + i, j * n + (i + 1) % n
            side += [[a, b, b + n], [a, b + n, a + n]]
    side = np.array(side)
    # An independent closed pocket is close to the old off-wall cage point.
    points = np.vstack(
        (
            root,
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.02]],
            [
                [0.0107, 0.0, 0.01],
                [0.011, 0.0, 0.01],
                [0.0107, 0.0002, 0.01],
                [0.0107, 0.0, 0.0102],
            ],
        )
    )
    pocket = np.array([[26, 28, 27], [26, 27, 29], [26, 29, 28], [27, 28, 29]])
    inlet = np.array([[24, (i + 1) % n, i] for i in range(n)])
    outlet = np.array([[25, 16 + i, 16 + (i + 1) % n] for i in range(n)])
    case = {
        "initial_position": points,
        "triangles": np.vstack((side, pocket, inlet[:, ::-1], outlet)),
        "surface_ids": np.r_[
            np.full(len(side) + len(pocket), 175), np.full(n, 173), np.full(n, 176)
        ],
    }
    old_root = root.copy()
    old_root[8, 0] += 0.0008
    cusp = np.vstack((old_root[[0, 2, 4, 8]], [[0.0, 0.0, 0.01]]))
    opened = cusp.copy()
    opened[-1, 2] += 0.002
    arrays = {
        "frame_centre_m": np.zeros(3),
        "frame_basis": np.eye(3),
        "root_vertices_m": old_root,
        "root_triangles": side,
        "root_inlet_vertex_ids": np.arange(8),
        "root_outlet_vertex_ids": np.arange(16, 24),
        "basal_root_vertex_ids": np.array([0, 2, 4]),
        "basal_leaflet_vertex_ids": np.array([0, 1, 2]),
        "attachment_leaflet_vertex_ids": np.arange(4),
        "attachment_root_vertex_ids": np.array([0, 2, 4, 8]),
        "reference_vertices_m": cusp.copy(),
        "start_vertices_m": cusp.copy(),
        "open_vertices_m": opened,
        "fixed_mask": np.array([True] * 4 + [False]),
        "triangles": np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]]),
    }
    return case, arrays


def test_support_excludes_disconnected_pocket_even_when_it_is_nearer_to_old_root():
    case, _ = tube_fixture()
    main, report = connected_aortic_support(case)
    assert len(main) == 32
    assert not np.isin(main, np.arange(26, 30)).any()
    assert report["pockets_excluded"]["pocket_components_excluded"] == 1
    assert report["topology"]["closed_oriented_vertex_manifold"]


def test_refit_keeps_native_heart_old_arrays_topology_and_bases_while_fixing_ownership():
    case, arrays = tube_fixture()
    before = {key: value.copy() for key, value in arrays.items()}
    heart = case["initial_position"].copy()
    out, report = refit_aortic_connected_lumen(case, arrays)
    np.testing.assert_array_equal(case["initial_position"], heart)
    for key in arrays:
        np.testing.assert_array_equal(arrays[key], before[key])
    np.testing.assert_array_equal(out["triangles"], arrays["triangles"])
    np.testing.assert_array_equal(out["root_triangles"], arrays["root_triangles"])
    basal = arrays["basal_root_vertex_ids"]
    np.testing.assert_allclose(
        out["root_vertices_m"][basal], arrays["root_vertices_m"][basal], atol=1e-15
    )
    assert not np.isin(out["wall_lumen_nodes"], np.arange(26, 30)).any()
    assert report["root_motion_max_m"] > 0.0005
    for key in ("reference_vertices_m", "start_vertices_m", "open_vertices_m"):
        np.testing.assert_array_equal(out[key][:4], out["root_vertices_m"][[0, 2, 4, 8]])
    assert not report["native_sealing_qualified"]


def test_unsupported_basal_anchor_is_rejected_instead_of_relocated():
    case, arrays = tube_fixture()
    arrays["root_vertices_m"][0, 0] += 0.001
    with pytest.raises(ValueError, match="basal anchors"):
        refit_aortic_connected_lumen(case, arrays)


def test_local_refinement_preserves_exact_shared_supports_and_remote_material_shape():
    case, arrays = tube_fixture()
    arrays["vertex_thickness_m"] = np.full(5, 0.00045)
    arrays["thickness_scale"] = np.ones(5)
    arrays["triangle_leaflet_ids"] = np.zeros(4, dtype=np.int64)
    source, _ = refit_aortic_connected_lumen(case, arrays)
    out, report = repair_aortic_hinge_band(case, source)
    assert report["refined_edges"] > 0
    assert len(out["triangles"]) > len(source["triangles"])
    assert len(out["vertex_thickness_m"]) == len(out["fixed_mask"])
    assert len(out["wall_lumen_nodes"]) == len(out["root_vertices_m"])
    for key in ("reference_vertices_m", "start_vertices_m", "open_vertices_m"):
        np.testing.assert_array_equal(
            out[key][out["attachment_leaflet_vertex_ids"]],
            out["root_vertices_m"][out["attachment_root_vertex_ids"]],
        )
        # This free material vertex is beyond the explicit 4 mm band.
        np.testing.assert_array_equal(out[key][4], source[key][4])


@pytest.mark.parametrize("trace", [native_section_path, native_geodesic_path])
def test_native_facet_trace_stays_continuously_supported_after_nonaffine_heart_motion(trace):
    pytest.importorskip("pyvista")
    vertices = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.01, 0.0, 0.0],
            [0.0, 0.005, 0.0005],
            [0.01, 0.005, 0.0005],
            [0.0, 0.01, 0.0],
            [0.01, 0.01, 0.0],
        ]
    )
    faces = np.array([[0, 1, 3], [0, 3, 2], [2, 3, 5], [2, 5, 4]])
    route, parameter, source, bary = trace(
        np.array([0.005, 0.0, 0.0]), np.array([0.005, 0.01, 0.0]), vertices, faces
    )
    assert len(route) > 2 and np.all(np.diff(parameter) > 0)
    assert np.min(bary) > -1e-10
    moved = vertices.copy()
    moved[2:4, 2] += 0.0008
    moved[3, 0] += 0.0002
    carried = np.einsum("sek,skc->sec", bary, moved[source])
    np.testing.assert_allclose(carried[:-1, 1], carried[1:, 0], atol=1e-12)
    # Every point of each final straight segment is a positive combination of
    # this same moving source face, rather than merely seated endpoints.
    middle_bary = bary.mean(1)
    np.testing.assert_allclose(carried.mean(1), np.einsum("sk,skc->sc", middle_bary, moved[source]))


@pytest.mark.parametrize("trace", [native_section_path, native_geodesic_path])
def test_two_hinge_endpoints_inside_one_facet_do_not_overshoot_to_a_cut_line_end(trace):
    pytest.importorskip("pyvista")
    vertices = np.array([[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.0, 0.01, 0.0]])
    a, b = np.array([0.002, 0.002, 0.0]), np.array([0.004, 0.002, 0.0])
    route, _, _, _ = trace(a, b, vertices, np.array([[0, 1, 2]]))
    np.testing.assert_allclose(route, np.stack((a, b)), atol=1e-12)


def test_direct_native_mode_separates_fixed_P1_support_from_the_registration_cage():
    case, arrays = tube_fixture()
    case["initial_position"] *= 0.1
    for key in ("root_vertices_m", "reference_vertices_m", "start_vertices_m", "open_vertices_m"):
        arrays[key] *= 0.1
    arrays["vertex_thickness_m"] = np.full(5, 0.000045)
    arrays["thickness_scale"] = np.ones(5)
    arrays["triangle_leaflet_ids"] = np.zeros(4, dtype=np.int64)
    before = {key: value.copy() for key, value in arrays.items()}
    corrected, _ = refit_aortic_connected_lumen(case, arrays)
    out, report = build_native_aortic_hinge(case, arrays, case_identity="manufactured")
    np.testing.assert_array_equal(out["root_triangles"], corrected["root_triangles"])
    np.testing.assert_array_equal(out["root_vertices_m"], corrected["root_vertices_m"])
    assert len(out["native_hinge_vertex_ids"]) > len(out["attachment_leaflet_vertex_ids"])
    np.testing.assert_array_equal(out["native_hinge_vertex_ids"], np.flatnonzero(out["fixed_mask"]))
    assert report["runtime_scope"] == "case-reference-held-component-only"
    assert not report["moving_support_qualified"] and not report["native_sealing_qualified"]
    for key in arrays:
        np.testing.assert_array_equal(arrays[key], before[key])


def test_native_anchor_snap_uses_its_own_face_and_preserves_a_valid_basal_anchor():
    vertices = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.01, 0.0, 0.0],
            [0.0, 0.01, 0.0],
            [0.00001, 0.00001, 0.00001],
            [0.01, 0.0, 0.00001],
            [0.0, 0.01, 0.00001],
        ]
    )
    points = np.array([[0.00003, 0.00003, 0.0], [0.00003, 0.00003, 0.0]])
    target, report = native_anchor_targets(
        points, np.array([0, 1]), {1}, vertices, np.array([[0, 1, 2], [3, 4, 5]]), 0.0001
    )
    np.testing.assert_array_equal(target[0], vertices[0])
    np.testing.assert_array_equal(target[1], points[1])
    assert len(report) == 1 and report[0]["target_source_node"] == 0


def test_nonbasal_anchor_can_snap_to_its_own_source_edge_without_moving_a_basal_anchor():
    vertices = np.array([[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.0, 0.01, 0.0]])
    points = np.array([[0.003, 0.000003, 0.0], [0.003, 0.000003, 0.0]])
    target, report = native_anchor_targets(
        points, np.array([0, 1]), {1}, vertices, np.array([[0, 1, 2]]), 0.0001, snap_edges=True
    )
    np.testing.assert_allclose(target[0], [0.003, 0.0, 0.0], atol=1e-14)
    np.testing.assert_array_equal(target[1], points[1])
    assert report[0]["snap_kind"] == "native_edge"


def test_corner_snap_moves_only_new_crossings_on_their_shared_native_edge():
    vertices = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.01, 0.0, 0.0],
            [0.0, 0.005, 0.0005],
            [0.01, 0.005, 0.0005],
            [0.0, 0.01, 0.0],
            [0.01, 0.01, 0.0],
        ]
    )
    faces = np.array([[0, 1, 3], [0, 3, 2], [2, 3, 5], [2, 5, 4]])
    a, b = np.array([0.00005, 0.0, 0.0]), np.array([0.00005, 0.01, 0.0])
    report = {}
    route, _, source, weights = native_geodesic_path(
        a, b, vertices, faces, corner_snap_m=0.0001, diagnostics=report
    )
    np.testing.assert_array_equal(route[[0, -1]], np.stack((a, b)))
    assert report["snapped_crossings"] > 0 and report["corner_snap_motion_max_m"] <= 0.0001
    carried = np.einsum("sek,skc->sec", weights, vertices[source])
    np.testing.assert_allclose(carried[:, 0], route[:-1], atol=1e-12)
    np.testing.assert_allclose(carried[:, 1], route[1:], atol=1e-12)


def test_quality_redistribution_has_one_convex_material_map_and_keeps_hinges_remote_nodes():
    ref = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0001, 0.0, 0.0],
            [0.001, 0.0, 0.0],
            [0.001, 0.00005, 0.0],
            [0.0, 0.01, 0.0],
            [0.001, 0.01, 0.0],
        ]
    )
    opened = ref @ np.diag([1.0, 1.2, 1.0]) + [0.0, 0.0, 0.001]
    arrays = {
        "reference_vertices_m": ref.copy(),
        "start_vertices_m": ref.copy(),
        "open_vertices_m": opened,
        "triangles": np.array([[0, 1, 3], [1, 2, 3], [3, 2, 5], [3, 5, 4], [0, 3, 4]]),
        "fixed_mask": np.array([True, True, True, False, False, False]),
        "vertex_thickness_m": np.full(6, 0.00045),
        "thickness_scale": np.ones(6),
        "aortic_connected_lumen_provenance_json": np.asarray("{}"),
    }
    out, report = redistribute_native_material_band(arrays)
    matrix = np.zeros((6, 6))
    matrix[out["quality_material_parent_rows"], out["quality_material_parent_cols"]] = out[
        "quality_material_parent_weights"
    ]
    np.testing.assert_allclose(matrix.sum(1), 1.0, atol=1e-14)
    assert matrix.min() >= 0 and report["reference_motion_max_m"] <= 0.0006
    for key in ("reference_vertices_m", "start_vertices_m", "open_vertices_m"):
        np.testing.assert_allclose(out[key], matrix @ arrays[key], atol=1e-14)
        np.testing.assert_array_equal(out[key][[0, 1, 2, 4, 5]], arrays[key][[0, 1, 2, 4, 5]])


@pytest.mark.parametrize("mask", range(8))
def test_local_edge_splits_preserve_area_orientation_and_face_provenance(mask):
    v = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.5, 0.0, 0.0],
            [0.5, 0.5, 0.0],
            [0.0, 0.5, 0.0],
        ]
    )
    midpoint = {edge: 3 + i for i, edge in enumerate(((0, 1), (1, 2), (0, 2))) if mask & (1 << i)}
    faces, parent = _split_faces(np.array([[0, 1, 2]]), midpoint)
    tri = v[faces]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    assert (normal[:, 2] > 0).all()
    assert normal[:, 2].sum() / 2 == pytest.approx(0.5)
    assert not parent.any()
