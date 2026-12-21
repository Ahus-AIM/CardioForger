import numpy as np

from cardioforger.components.ct_mesh import seated_sac


def _plane(n=12):
    x, y = np.meshgrid(np.linspace(0, 11, n), np.linspace(0, 11, n))
    points = np.c_[x.ravel(), y.ravel(), np.zeros(n * n)]
    triangles = []
    for i in range(n - 1):
        for j in range(n - 1):
            a, b, c, d = i * n + j, i * n + j + 1, (i + 1) * n + j, (i + 1) * n + j + 1
            triangles += [[a, b, d], [a, d, c]]
    return points, np.array(triangles)


def test_vertex_normals_on_a_plane():
    points, triangles = _plane()
    normals = seated_sac.vertex_normals(points, triangles)
    assert np.allclose(normals, [0, 0, 1])
