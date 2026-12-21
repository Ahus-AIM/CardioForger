from types import SimpleNamespace

import numpy as np

from cardioforger.components.leaflet_shell import ShellMesh
from cardioforger.components.shell_embedding import (
    embed_reference,
    ray_radius,
    section_center,
)


def test_native_reference_mapping_preserves_slack_and_distinct_start():
    ring = np.array([[2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-2.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    definition = SimpleNamespace(
        annulus=SimpleNamespace(
            source_node_ids=np.arange(4)[:, None], weights=np.ones((4, 1)), vertex_ids=np.arange(4)
        ),
        reference_source_nodes_m=ring,
        vertices_m=ring,
        pressure_normal=np.array([0.0, 0.0, 1.0]),
    )
    reference = np.array(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.1, 0.1, 0.2]]
    )
    anchors = np.array([[0.2, 0.2, 1.0]])
    distance = np.linalg.norm(reference[4] - anchors[0])
    mesh = ShellMesh(
        reference,
        np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]]),
        np.zeros(4, dtype=int),
        np.array([True, True, True, True, False]),
        chords=np.array([[4, 0]]),
        chord_anchors=anchors,
        chord_rest_m=np.array([distance * 1.1]),
        start_vertices=reference + np.array((0.0, 0.0, 0.01)),
    )
    mapped, metadata = embed_reference(mesh, definition, attachment_mid_surface_inset_m=0.01)
    np.testing.assert_array_equal(mapped.triangles, mesh.triangles)
    new_distance = np.linalg.norm(mapped.vertices[4] - mapped.chord_anchors[0])
    np.testing.assert_allclose(mapped.chord_rest_m / new_distance, [1.1])
    assert not np.array_equal(mapped.start_vertices, mapped.vertices)
    assert metadata["material_jacobian_determinant_min_max"][0] > 0
    np.testing.assert_array_equal(mesh.vertices, reference)


def test_section_center_and_wall_radius():
    polygon = np.array([[-2.0, -1.0], [2.0, -1.0], [2.0, 1.0], [-2.0, 1.0]])
    segments = np.stack((polygon, np.roll(polygon, -1, axis=0)), axis=1)
    center = section_center(segments)
    np.testing.assert_allclose(center, [0.0, 0.0])
    assert ray_radius(segments, center, np.array([1.0, 0.0])) == 2.0
    assert ray_radius(segments, center, np.array([0.0, 1.0])) == 1.0


def test_mixed_reference_root_geometry_is_rejected():
    import pytest

    ring = np.array([[2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-2.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    definition = SimpleNamespace(
        annulus=SimpleNamespace(
            source_node_ids=np.arange(4)[:, None], weights=np.ones((4, 1)), vertex_ids=np.arange(4)
        ),
        reference_source_nodes_m=ring,
        vertices_m=ring,
        pressure_normal=np.array([0.0, 0.0, 1.0]),
    )
    mesh = ShellMesh(
        ring, np.array([[0, 1, 2], [0, 2, 3]]), np.zeros(2, dtype=int), np.ones(4, dtype=bool)
    )
    with pytest.raises(ValueError, match="reference pose differs"):
        embed_reference(
            mesh,
            definition,
            root_vertices_m=ring + 0.001,
            root_source_node_ids=np.arange(4),
            root_triangles=mesh.triangles,
            commissure_height_m=0.01,
        )


def test_discrete_immersion_gate_rejects_folded_straight_triangles():
    from cardioforger.components.shell_embedding import reference_chart_quality

    mesh = ShellMesh(
        np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]]),
        np.array([[0, 1, 2], [1, 3, 2]]),
        np.zeros(2, dtype=int),
        np.zeros(4, dtype=bool),
    )
    assert reference_chart_quality(mesh, require_forward_graph=True)["quality_passed"]
    folded = mesh.vertices.copy()
    folded[3] = [-0.5, 0.5, 0.0]
    report = reference_chart_quality(mesh, folded, require_forward_graph=True)
    assert report["nonpositive_projected_graph_triangles"] == 1
    assert report["adjacent_dihedral_over_90_degrees"] == 1
    assert not report["quality_passed"]


def test_commissure_registration_uses_native_landmark_diameter():
    from cardioforger.components.shell_embedding import commissure_frame

    perimeter = np.array([[-2.0, 0.3, 0.0], [-1.0, -1.0, 0.0], [2.0, -0.2, 0.0], [1.0, 1.0, 0.0]])
    definition = SimpleNamespace(vertices_m=perimeter, commissure_ids=np.array([0, 2]))
    center, frame, metadata = commissure_frame(definition, perimeter, np.zeros(3), np.eye(3))
    expected_x = perimeter[2] - perimeter[0]
    expected_x /= np.linalg.norm(expected_x)
    np.testing.assert_allclose(frame[0], expected_x)
    np.testing.assert_allclose(frame @ frame.T, np.eye(3), atol=1e-15)
    np.testing.assert_allclose(center, perimeter[[0, 2]].mean(0))
    assert np.linalg.det(frame) > 0
    assert metadata["prepared_commissure_ids"] == [0, 2]
