"""The surface and tetrahedron intersection checks on small synthetic meshes.

Each test states what a correct check reports: tetrahedra that share a vertex, an edge fan that
wraps past a full turn and cells inside the mesh are tested, coplanar triangles that overlap and a
wall through a triangle that shares a vertex are found, a point inside a cell far larger than its
neighbors is found. The controls say what is not reported (touching is not overlapping). Gaps
found in the review of 8 December 2026.
"""

import numpy as np

from cardioforger.components.ct_mesh import hull_sac, morph_audit, pad_checks, valves

TET = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])


def test_overlapping_tetrahedra_sharing_a_vertex_are_found():
    inner = np.array([[0.9, 0.05, 0.05], [0.05, 0.9, 0.05], [0.05, 0.05, 0.9]])
    nodes = np.vstack([TET, inner])
    cells = np.array([[0, 1, 2, 3], [0, 4, 5, 6]])  # the second lies inside the first
    assert morph_audit.self_intersections(nodes, cells)["pairs"] >= 1


def test_a_tetrahedron_inside_an_interior_cell_is_found():
    from scipy.spatial import Delaunay

    points = np.random.default_rng(1).random((400, 3)) * 10
    cells = Delaunay(points).simplices
    p = points[cells]
    flip = np.einsum("ij,ij->i", np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), p[:, 3] - p[:, 0])
    cells[flip < 0] = cells[flip < 0][:, [0, 2, 1, 3]]
    faces = np.sort(cells[:, [[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]]].reshape(-1, 3), 1)
    _, inverse, count = np.unique(faces, axis=0, return_inverse=True, return_counts=True)
    interior = np.flatnonzero(~(count[inverse.reshape(-1)] == 1).reshape(len(cells), 4).any(1))
    big = interior[np.argmax(np.abs(flip[interior]))]
    centre = points[cells[big]].mean(0)
    small = centre + 0.05 * (points[cells[big]] - centre)
    nodes = np.vstack([points, small])
    cells = np.vstack([cells, np.arange(len(points), len(points) + 4)])
    assert morph_audit.self_intersections(nodes, cells)["pairs"] >= 1


def test_an_edge_fan_wrapped_past_a_full_turn_is_found():
    """Four positive tetrahedra of 100 degrees around one edge: the last overlaps the first."""
    angle = np.radians(100.0 * np.arange(5))
    ring = np.c_[np.cos(angle), np.sin(angle), np.zeros(5)]
    nodes = np.vstack([[[0, 0, 0], [0, 0, 1.0]], ring])
    cells = np.array([[0, 1, 2 + k, 3 + k] for k in range(4)])
    p = nodes[cells]
    volume = np.einsum(
        "ij,ij->i", np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), p[:, 3] - p[:, 0]
    )
    assert (volume > 0).all()
    assert morph_audit.self_intersections(nodes, cells)["pairs"] >= 1


def test_valve_audit_counts_coplanar_overlapping_leaflets():
    points = np.array(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0.2, 0.2, 0], [1.2, 0.2, 0], [0.2, 1.2, 0]]
    )
    count = valves.triangle_intersections(
        points, np.array([[0, 1, 2], [3, 4, 5]]), np.array([0, 1])
    )
    assert count == 1


def test_hull_sac_sees_coplanar_overlapping_triangles():
    points = np.array(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0.2, 0.2, 0], [1.2, 0.2, 0], [0.2, 1.2, 0]]
    )
    assert len(hull_sac.self_intersections(points, np.array([[0, 1, 2], [3, 4, 5]]))) == 1


def test_tube_tissue_gate_sees_a_wall_through_a_triangle_it_shares_a_vertex_with():
    """The aorta tube gate is ``hull_sac.surfaces_intersections`` on exterior faces."""
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0.3, 0.3, -1], [0.3, 0.3, 1]], float)
    tube, tissue = np.array([[0, 3, 4]]), np.array([[0, 1, 2]])  # edge 3-4 pierces the tissue face
    assert len(hull_sac.surfaces_intersections(points, tube, tissue)) == 1


def test_pad_overlap_finds_a_point_inside_a_cell_much_larger_than_its_neighbours():
    rng = np.random.default_rng(0)
    nodes, cells = list(TET * 100.0), [[0, 1, 2, 3]]
    for _ in range(60):  # small cells whose centroids are nearer to the point than the big one's
        o = np.array([10.0, 10.0, 10.0]) + rng.random(3)
        k = len(nodes)
        nodes += [
            o,
            o + np.array([0.1, 0, 0]),
            o + np.array([0, 0.1, 0]),
            o + np.array([0, 0, 0.1]),
        ]
        cells.append([k, k + 1, k + 2, k + 3])
    found = pad_checks.points_in_cells(
        np.array([[12.0, 12.0, 12.0]]), np.array(nodes), np.array(cells)
    )
    assert found[0] == 0


def _delaunay_mesh():
    from scipy.spatial import Delaunay

    points = np.random.default_rng(1).random((400, 3)) * 10
    cells = Delaunay(points).simplices
    p = points[cells]
    flip = np.einsum("ij,ij->i", np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), p[:, 3] - p[:, 0])
    cells[flip < 0] = cells[flip < 0][:, [0, 2, 1, 3]]
    return points, cells


def test_a_valid_tetrahedral_mesh_has_no_overlap_although_every_cell_touches_its_neighbours():
    points, cells = _delaunay_mesh()
    assert morph_audit.self_intersections(points, cells)["pairs"] == 0


def test_a_mesh_that_is_valid_in_every_cell_but_covers_a_region_twice_is_found():
    points, cells = _delaunay_mesh()
    shifted = points + np.array([0.01, 0.0, 0.0])  # the whole mesh once more, nearly on itself
    both = np.vstack([points, shifted])
    twice = np.vstack([cells, cells + len(points)])
    assert morph_audit.self_intersections(both, twice)["pairs"] > 0


def test_triangles_that_only_touch_are_not_an_intersection():
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0.0]])
    # share the vertex 0 only, in one plane, on opposite sides; and share the edge 0-1 flat opposite
    assert len(hull_sac.self_intersections(points, np.array([[0, 1, 2], [0, 3, 4]]))) == 0
    folded = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, -1, 0.0]])
    assert len(hull_sac.self_intersections(folded, np.array([[0, 1, 2], [0, 1, 3]]))) == 0


def test_triangles_that_touch_at_a_duplicated_vertex_are_not_an_intersection():
    """Two nodes at one position (a seam of leaflets) are one corner whatever their ids."""
    points = np.array(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 0], [-1, 0, 0.5], [0, -1, 0.5]], float
    )
    triangles = np.array([[0, 1, 2], [3, 4, 5]])
    assert len(hull_sac.self_intersections(points, triangles)) == 0
    through = points.copy()
    through[4] = [0.3, 0.3, 0.5]  # the other triangle now reaches over the first one: a crossing
    through[5] = [0.3, 0.3, -0.5]
    assert len(hull_sac.self_intersections(through, triangles)) == 1


def test_triangles_that_share_an_edge_and_lie_on_top_of_each_other_are_found():
    folded = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0.5, 0.5, 0.0]])
    assert len(hull_sac.self_intersections(folded, np.array([[0, 1, 2], [0, 1, 3]]))) == 1


def test_the_pad_point_search_finds_the_cell_nearest_among_those_that_hold_a_point():
    nodes = np.array(TET * 100.0)
    small = np.array([[10.0, 10, 10], [11, 10, 10], [10, 11, 10], [10, 10, 11]])
    cells = np.array([[0, 1, 2, 3], [4, 5, 6, 7]])
    both = np.vstack([nodes, small])
    points = np.array([[10.2, 10.2, 10.2], [50.0, 10, 10], [500.0, 0, 0]])
    found = pad_checks.points_in_cells(points, both, cells)
    assert found.tolist() == [1, 0, -1]  # inside both: the nearer centroid; the big one; neither
