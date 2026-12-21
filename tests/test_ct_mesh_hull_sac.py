"""Study-side hull-fat sac geometry: reflection loops, caps, prism layers, offsets."""

import numpy as np

from cardioforger.components.ct_mesh import hull_sac


def _grid_sphere(n_theta=24, n_phi=48):
    theta = np.linspace(0, np.pi, n_theta + 1)
    phi = np.linspace(0, 2 * np.pi, n_phi, endpoint=False)
    pts = [(0.0, 0.0, 1.0)]
    pts.extend(
        (np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)) for t in theta[1:-1] for p in phi
    )
    pts.append((0.0, 0.0, -1.0))
    pts = np.array(pts) * 10.0
    tri = []
    ring = lambda k: 1 + (k - 1) * n_phi  # noqa: E731
    tri.extend((0, 1 + j, 1 + (j + 1) % n_phi) for j in range(n_phi))
    for k in range(1, n_theta - 1):
        for j in range(n_phi):
            a, b = ring(k) + j, ring(k) + (j + 1) % n_phi
            c, d = ring(k + 1) + j, ring(k + 1) + (j + 1) % n_phi
            tri += [(a, c, b), (b, c, d)]
    last = 1 + (n_theta - 2) * n_phi
    for j in range(n_phi):
        tri.append((len(pts) - 1, last + (j + 1) % n_phi, last + j))
    return pts, np.array(tri)


def _outward(points, tri):
    n = np.cross(points[tri[:, 1]] - points[tri[:, 0]], points[tri[:, 2]] - points[tri[:, 0]])
    inside = (n * points[tri].mean(1)).sum(1) < 0
    tri = tri.copy()
    tri[inside] = tri[inside][:, [0, 2, 1]]
    return tri


def test_prism_tetrahedra_fill_the_prism_and_conform():
    points = np.array(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1]],
        float,
    )
    base = np.array([[0, 1, 2], [1, 3, 2]])
    top = base + 4
    cells = hull_sac.prism_tetrahedra(points, base, top)
    p = points[cells]
    volume = np.einsum(
        "ij,ij->i", np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), p[:, 3] - p[:, 0]
    )
    assert (volume > 0).all()
    assert abs(volume.sum() / 6 - 1.0) < 1e-12
    faces = np.sort(
        np.vstack(
            [cells[:, [0, 1, 2]], cells[:, [0, 1, 3]], cells[:, [0, 2, 3]], cells[:, [1, 2, 3]]]
        ),
        axis=1,
    )
    _, count = np.unique(faces, axis=0, return_counts=True)
    assert (count <= 2).all()
    # the shared vertical quad is split identically by both prisms
    assert (count == 2).sum() >= 1


def test_zero_thickness_nodes_collapse_to_valid_tetrahedra():
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1]], float)
    base = np.array([[0, 1, 2]])
    top = np.array([[0, 4, 5]])  # first node keeps its id
    cells = hull_sac.prism_tetrahedra(points, base, top)
    assert all(len(set(c)) == 4 for c in cells.tolist())
    p = points[cells]
    volume = np.einsum(
        "ij,ij->i", np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), p[:, 3] - p[:, 0]
    )
    assert (volume > 0).all()
