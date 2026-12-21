"""Prevent a tetrahedral quality pass from consuming the pericardial fluid film."""

import numpy as np

from cardioforger.components.ct_mesh import label_interfaces, pad, tetmesh


def test_quality_repair_preserves_attachment_and_outward_half_spaces():
    inner = np.array([[0, 0, 0], [4, 0, 0], [0, 4, 0]], dtype=float)
    nodes = np.vstack((inner, inner + np.array([0, 0, 0.2])))
    cells, _ = pad.prism_tetrahedra(np.array([[0, 1, 2]]), 3)
    edges = nodes[cells[:, 1:]] - nodes[cells[:, :1]]
    negative = np.linalg.det(edges) < 0
    cells[negative, 1], cells[negative, 2] = (
        cells[negative, 2].copy(),
        cells[negative, 1].copy(),
    )
    boundary = label_interfaces.Dual(cells, len(nodes)).boundary_nodes
    normals = np.zeros_like(nodes)
    normals[:3, 2] = 1
    revised, report = tetmesh.optimize_nodes(
        nodes,
        cells,
        boundary,
        passes=3,
        max_surface_move=0.8,
        fixed_nodes=[0],
        outward_normals=normals,
    )
    np.testing.assert_array_equal(revised[0], nodes[0])
    assert (revised[:3, 2] >= nodes[:3, 2] - 1e-14).all()
    assert report["moves"] > 0
    determinant = np.linalg.det(revised[cells[:, 1:]] - revised[cells[:, :1]])
    assert (determinant > 0).all()
