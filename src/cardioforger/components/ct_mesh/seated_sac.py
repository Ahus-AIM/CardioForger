"""Triangle-mesh helpers of the sac geometry: edge table, vertex adjacency, vertex normals."""

import numpy as np
from scipy.sparse import coo_matrix


def edge_table(triangles):
    edges = np.sort(triangles[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    unique, inverse, counts = np.unique(edges, axis=0, return_inverse=True, return_counts=True)
    return unique, inverse.reshape(-1, 3), counts


def adjacency(triangles, n):
    edges, _, _ = edge_table(triangles)
    a = coo_matrix(
        (
            np.ones(2 * len(edges)),
            (np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]]),
        ),
        shape=(n, n),
    ).tocsr()
    return a, edges


def vertex_normals(x, triangles, smoothing=0):
    """Angle-weighted unit vertex normals, optionally Laplacian smoothed."""
    c = x[triangles]
    n = np.zeros_like(x)
    for j in range(3):
        e1 = c[:, (j + 1) % 3] - c[:, j]
        e2 = c[:, (j + 2) % 3] - c[:, j]
        face = np.cross(e1, e2)
        sin = np.linalg.norm(face, axis=1)
        cos = np.einsum("ij,ij->i", e1, e2)
        angle = np.arctan2(sin, cos)
        unit = face / np.maximum(sin, 1e-30)[:, None]
        np.add.at(n, triangles[:, j], unit * angle[:, None])
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-30)[:, None]
    if smoothing:
        a, _ = adjacency(triangles, len(x))
        degree = np.asarray(a.sum(1)).ravel() + 1
        for _ in range(smoothing):
            n = (a @ n + n) / degree[:, None]
            n /= np.maximum(np.linalg.norm(n, axis=1), 1e-30)[:, None]
    return n
