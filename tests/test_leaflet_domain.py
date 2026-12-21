import numpy as np

from cardioforger.flow.leaflet_domain import leaflet_domain_report, surface_distance


def test_exact_distance_interior_projection_and_edge():
    triangle = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    points = np.array([[0.2, 0.2, 2.0], [2.0, 0.0, 0.0]])
    np.testing.assert_allclose(surface_distance(points, triangle, [[0, 1, 2]]), [2.0, 1.0])


def test_outside_free_sheet_rejected_even_with_thickness():
    vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    leaflet = np.array([[0.1, 0.1, -0.01], [0.2, 0.1, -0.01], [0.1, 0.2, -0.01]])
    kwargs = dict(triangle_thickness_m=np.array([0.03]))
    free = leaflet_domain_report(vertices, faces, leaflet, [[0, 1, 2]], **kwargs)
    assert not free["shared_domain_supported"]
    assert free["outside_free_triangles"] == 1
    fixed = leaflet_domain_report(
        vertices, faces, leaflet, [[0, 1, 2]], fixed_vertex_ids=[0, 1, 2], **kwargs
    )
    assert fixed["shared_domain_supported"]
    assert fixed["allowed_fixed_half_thickness"] == 1
