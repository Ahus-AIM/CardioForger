import numpy as np

from cardioforger.anatomy.vascular import Junction, Segment, VascularNetwork
from cardioforger.anatomy.vascular_audit import (
    SurfaceDistance,
    audit_network,
    inside_closed_surface,
    inside_tetrahedra,
)


def test_conservative_triangle_search_finds_a_long_face_with_a_distant_centroid():
    vertices = np.array(
        [
            [0, 0, 0],
            [0.1, 0, 0],
            [0, 0.001, 0],
            [0.01, 0, 0.02],
            [0.011, 0, 0.02],
            [0.01, 0.001, 0.02],
        ]
    )
    query = np.array([[0.002, 0.0002, 0.001]])
    triangles = np.array([[0, 1, 2], [3, 4, 5]])
    search = SurfaceDistance(vertices, triangles)
    assert int(search.tree.query(query)[1][0]) == 1
    closest, normal, distance = search.query(query)
    assert np.allclose(closest[0], [0.002, 0.0002, 0])
    assert np.allclose(normal[0], [0, 0, 1])
    assert np.allclose(distance, [0.001])


def cube():
    p = (
        np.array(
            [
                [-1, -1, -1],
                [1, -1, -1],
                [1, 1, -1],
                [-1, 1, -1],
                [-1, -1, 1],
                [1, -1, 1],
                [1, 1, 1],
                [-1, 1, 1],
            ],
            dtype=float,
        )
        * 0.01
    )
    tri = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [3, 7, 6],
            [3, 6, 2],
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
        ]
    )
    return p, tri


def test_cavity_parity_uses_the_actual_closed_surface_and_handles_duplicates():
    p, tri = cube()
    q = np.array([[0, 0, 0], [0.005, -0.005, 0.005], [0.02, 0, 0], [0, -0.02, 0], [0, 0, 0.02]])
    expected = np.array([True, True, False, False, False])
    assert np.array_equal(inside_closed_surface(q, p, tri), expected)
    assert np.array_equal(inside_closed_surface(q, p, np.repeat(tri, 4, axis=0)), expected)


def test_native_cell_membership_distinguishes_myocardium_from_cavities():
    p = np.array([[0, 0, 0], [0.01, 0, 0], [0, 0.01, 0], [0, 0, 0.01]])
    q = np.array([[0.001, 0.001, 0.001], [0.009, 0.009, 0.009], [-0.01, 0, 0]])
    assert np.array_equal(inside_tetrahedra(q, p, np.array([[0, 1, 2, 3]])), [True, False, False])


def test_a_route_through_the_chamber_is_rejected_and_an_external_one_is_allowed():
    p, tri = cube()
    context = {
        "positions_m": p,
        "epicardial_triangles": tri,
        "myocardium_cells": np.array([[0, 1, 3, 4]]),
        **{f"cavity_{k}": tri for k in ("LV", "RV", "LA", "RA")},
    }
    for x, status in ((0.02, "verified_limited"), (0.0, "rejected")):
        points = np.array([[x, 0, 0], [x, 0.005, 0]])
        nodes = {str(i): Junction(str(i), point, str(i)) for i, point in enumerate(points)}
        edge = Segment(
            "test",
            "test",
            "test",
            "coronary_artery",
            "0",
            "1",
            points,
            np.full(2, 0.001),
            0.0002,
            "analytic",
        )
        network = VascularNetwork(nodes, {"test": edge})
        report = audit_network(network, context)
        assert report["status"] == status
        assert bool(report["inside_chamber_samples"]["LV"]) == (x == 0)


def test_closest_edge_sign_uses_both_faces_instead_of_an_arbitrary_face():
    # Outside a tetrahedron near its acute top/bottom edge, the nearest bottom
    # face normal alone points away from the query although the query is outside.
    vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    triangles = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    points = np.array([[0.7, 0.7, 0.01], [0.1, 0.1, 0.1], [-0.1, -0.1, -0.1]])
    expected_inside = inside_closed_surface(points, vertices, triangles)
    assert expected_inside.tolist() == [False, True, False]
    search = SurfaceDistance(vertices, triangles)
    closest, normal, distance = search.query(points, feature_normals=True)
    assert np.allclose(closest[0], [0.5, 0.5, 0.0])
    assert np.array_equal(((points - closest) * normal).sum(1) < 0, expected_inside)
    assert np.all(distance > 0)
    # Face ordering cannot change the sign at a shared geometric feature.
    other = SurfaceDistance(vertices, triangles[::-1])
    q, n, _ = other.query(points, feature_normals=True)
    assert np.array_equal(((points - q) * n).sum(1) < 0, expected_inside)
