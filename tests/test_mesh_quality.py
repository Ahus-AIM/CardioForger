"""Mesh-quality audit measures on small exact cases."""

import math

import numpy as np
import pytest

from cardioforger.diagnostics import mesh_quality as mq

REGULAR = np.array(
    [[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype=float
)  # regular tetrahedron, positive orientation checked below


def _positive(points):
    if np.linalg.det(points[1:] - points[:1]) < 0:
        points = points[[0, 1, 3, 2]]
    return points


def test_regular_tet_has_unit_quality_and_ideal_dihedrals():
    q = mq.tet_quality(_positive(REGULAR)[None])
    assert q["volume"][0] > 0
    assert q["mean_ratio"][0] == pytest.approx(1.0)
    assert q["radius_ratio"][0] == pytest.approx(1.0)
    assert q["edge_ratio"][0] == pytest.approx(1.0)
    ideal = math.degrees(math.acos(1 / 3))
    assert q["min_dihedral_deg"][0] == pytest.approx(ideal)
    assert q["max_dihedral_deg"][0] == pytest.approx(ideal)


def test_flat_sliver_and_inversion_are_flagged():
    sliver = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0.01]], float)
    sliver = _positive(sliver)
    inverted = _positive(REGULAR)[[0, 1, 3, 2]]
    q = mq.tet_quality(np.stack([sliver, inverted]))
    summary = mq._tet_summary(q)
    assert summary["inverted"] == 1
    assert q["min_dihedral_deg"][0] < 2 and q["max_dihedral_deg"][0] > 175
    assert q["mean_ratio"][0] < 0.05 and q["mean_ratio"][1] < 0
    assert summary["slivers_min_dihedral_lt_10deg"] >= 1


def test_reference_recovered_from_gradients_and_identity_jacobian():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(12, 3))
    cells = np.array([[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]])
    volume, grad = mq.shape_gradients(x, cells)
    flip = volume < 0
    cells[flip] = cells[flip][:, [0, 1, 3, 2]]
    volume, grad = mq.shape_gradients(x, cells)
    ref = mq.reference_from_gradient(grad, volume)
    np.testing.assert_allclose(ref[:, 1:], x[cells[:, 1:]] - x[cells[:, :1]], atol=1e-10)
    np.testing.assert_allclose(mq.deformation_jacobian(x, cells, grad), 1.0, atol=1e-10)
    np.testing.assert_allclose(mq.deformation_jacobian(2 * x, cells, grad), 8.0, atol=1e-9)


def _grid(n=3):
    v = np.array([(i, j, 0.0) for j in range(n + 1) for i in range(n + 1)]) * 1e-3
    tri = []
    for j in range(n):
        for i in range(n):
            a = j * (n + 1) + i
            tri += [(a, a + 1, a + n + 2), (a, a + n + 2, a + n + 1)]
    return v, np.array(tri)


def test_shell_quality_finds_unwelded_coincident_vertices():
    v, tri = _grid()
    report = mq.shell_quality(v, tri, np.zeros(len(tri), int))
    assert report["coincident_vertex_pairs_same_leaflet"] == 0
    assert report["boundary_edges"] == 12 and report["nonmanifold_edges"] == 0
    # Duplicate the centre-row vertex 5 for the triangles of the second row only.
    copy = len(v)
    v2 = np.vstack([v, v[5]])
    tri2 = tri.copy()
    tri2[6:][tri2[6:] == 5] = copy
    split = mq.shell_quality(v2, tri2, np.zeros(len(tri), int))
    assert split["coincident_vertex_pairs_same_leaflet"] == 1
    assert split["boundary_edges"] > report["boundary_edges"]


def test_shell_quality_orientation_and_chord_crossing():
    v, tri = _grid()
    leaflets = np.zeros(len(tri), int)
    bad = tri.copy()
    bad[0] = bad[0][[0, 2, 1]]
    # The corner triangle has two interior edges, both now traversed in the same direction.
    assert mq.shell_quality(v, bad, leaflets)["orientation_inconsistent_edges"] == 2
    # A second leaflet above the sheet with a chord from its vertex through the sheet.
    above = np.array([[1.3e-3, 1.4e-3, 1e-3], [2.0e-3, 1.4e-3, 1e-3], [1.3e-3, 2.0e-3, 1e-3]])
    v2 = np.vstack([v, above])
    tri2 = np.vstack([tri, [[16, 17, 18]]])
    leaflets2 = np.r_[leaflets, 1]
    chords = np.array([[16, 0]])
    down = mq.shell_quality(
        v2, tri2, leaflets2, chords=chords, chord_anchors=np.array([[1.3e-3, 1.4e-3, -1e-3]])
    )
    assert down["chords"]["reference_crossings"] == 1
    up = mq.shell_quality(
        v2, tri2, leaflets2, chords=chords, chord_anchors=np.array([[1.3e-3, 1.4e-3, 3e-3]])
    )
    assert up["chords"]["reference_crossings"] == 0


def test_closed_surface_is_manifold_with_positive_volume():
    x = _positive(REGULAR)
    faces = np.array([[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]])
    report = mq.surface_quality(x, faces, np.zeros(4, int))
    group = report["group_0"]
    assert group["boundary_edges"] == 0 and group["nonmanifold_edges"] == 0
    assert group["orientation_inconsistent_edges"] == 0
    assert group["euler_characteristic"] == 2
    assert group["signed_volume_ml"] == pytest.approx(8 / 3 * 1e6)


def test_wall_layers_counts_single_element_slab():
    # One layer of Kuhn tets between an RA cavity face (z=0) and an LA cavity face (z=1).
    nodes, index = [], {}
    for z in (0.0, 1.0):
        for y in (0.0, 1.0, 2.0):
            for x in (0.0, 1.0, 2.0):
                index[(x, y, z)] = len(nodes)
                nodes.append((x, y, z))
    nodes = np.array(nodes) * 1e-3
    kuhn = ((0, 1, 3, 7), (0, 1, 5, 7), (0, 2, 3, 7), (0, 2, 6, 7), (0, 4, 5, 7), (0, 4, 6, 7))
    cells = []
    for y in (0.0, 1.0):
        for x in (0.0, 1.0):
            corner = [index[(x + a, y + b, c)] for c in (0.0, 1.0) for b in (0, 1) for a in (0, 1)]
            cells += [[corner[v] for v in k] for k in kuhn]
    cells = np.array(cells)
    vol = np.linalg.det(nodes[cells[:, 1:]] - nodes[cells[:, :1]])
    cells[vol < 0] = cells[vol < 0][:, [0, 1, 3, 2]]
    faces = mq._boundary_faces(cells)
    z = nodes[faces].mean(1)[:, 2]
    ids = np.where(np.isclose(z, 0), mq.RA_CAVITY, np.where(np.isclose(z, 1e-3), mq.LA_CAVITY, 160))
    report = mq.wall_layers(nodes, cells, np.full(len(cells), mq.RA_WALL), faces, ids)
    septal = report[f"cavity_{mq.RA_CAVITY}_septal"]
    assert septal["nodes"] > 0
    assert septal["fraction_single_element_or_less"] == 1.0
    assert report["cells_with_all_vertices_on_boundary"] == len(cells)


def test_mapping_gaps_counts_unmapped_and_filler():
    n = 6
    mapping = {
        "coupled": np.array([1, 1, 1, 0, 1, 1], bool),
        "forward_mapped": np.array([1, 0, 1, 0, 1, 1], bool),
        "forward_ambiguous": np.array([0, 0, 1, 0, 0, 0], bool),
        "forward_unknown_material": np.zeros(n, bool),
        "weights": np.full((n, 4), 0.25),
        "reverse_elements": np.array([0, 4, 5, 5]),
        "reverse_weights": np.array([[0.25] * 4, [0.25] * 4, [1.1, -0.1, 0, 0], [0.25] * 4]),
        "reverse_mapped": np.array([1, 1, 1, 0], bool),
    }
    filler = np.array([0, 0, 0, 0, 1, 1], bool)
    report = mq.mapping_gaps(mapping, np.array([30, 30, 32, 60, 33, 33]), filler)
    assert report["all"]["coupled_not_forward_mapped"] == 1
    assert report["all"]["forward_ambiguous"] == 1
    assert report["all"]["uncoupled_materials"] == [60]
    assert report["septal_filler"]["coupled_not_forward_mapped"] == 0
    assert report["reverse"]["unmapped"] == 1
    assert report["reverse"]["nodes_owned_by_filler"] == 3
    assert report["reverse"]["filler_max_extrapolation"] == pytest.approx(0.1)


def test_surface_crossing_batches_preserve_pair_order_and_candidate_counts():
    plane = np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0]])
    crossing = np.array([[0.5, 0.5, -0.2], [0.5, 0.5, 0.2], [0.8, 0.2, 0.1]])
    tangent = crossing.copy()
    tangent[0, 2] = 0
    groups = [
        np.vstack((plane, crossing)),
        np.vstack((plane, crossing)) + np.array([10, 0, 0]),
        np.vstack((plane, tangent)) + np.array([20, 0, 0]),
        np.vstack((plane, crossing)) + np.array([30, 0, 0]),
    ]
    points = np.vstack(groups)
    triangles = np.arange(len(points)).reshape(-1, 3)
    triangles[3, 2] = 6  # a shared vertex excludes this otherwise crossing pair
    triangles = triangles[[0, 6, 4, 2, 7, 1, 3, 5]]
    expected_report = {"candidate_pairs": 3, "crossing_pairs": 2, "triangles_involved": 4}

    for chunk in (1, 2, 3, 200_000):
        pairs, report = mq.surface_self_intersections(points, triangles, chunk=chunk)
        np.testing.assert_array_equal(pairs, [[0, 5], [1, 4]])
        assert report == expected_report


def test_signed_tet_volumes_are_the_edge_determinant_and_change_sign_with_orientation():
    rng = np.random.default_rng(5)
    x = rng.normal(size=(40, 3))
    cells = rng.integers(0, 40, size=(30, 4))
    volume = mq.signed_tet_volumes(x, cells)
    edges = x[cells[:, 1:]] - x[cells[:, :1]]
    np.testing.assert_allclose(volume, np.linalg.det(edges) / 6.0, atol=1e-12)
    np.testing.assert_allclose(mq.signed_tet_volumes(x, cells[:, [0, 2, 1, 3]]), -volume)
    np.testing.assert_allclose(volume, mq.shape_gradients(x, cells)[0], atol=1e-12)
