def test_fill_preserves_all_border_components_and_bounded_holes():
    import numpy as np
    from scipy import ndimage

    from cardioforger.components.ct_mesh import joint_fat as F

    tissue = np.zeros((20, 21, 22), bool, order="F")
    tissue[5:8, 5:8, 5:8] = True
    tissue[6, 6, 6] = False
    barrier = np.zeros_like(tissue, order="C")
    for mode in ("simple", "split", "closed"):
        if mode == "split":
            barrier[11] = True
        if mode == "closed":
            barrier[[0, -1]] = barrier[:, [0, -1]] = barrier[:, :, [0, -1]] = True
        got = F.filled_heart(tissue, barrier)
        np.testing.assert_array_equal(got, ndimage.binary_fill_holes(tissue | barrier))


def test_rasterise_batches_keep_the_global_lattice():
    import numpy as np

    from cardioforger.components.ct_mesh import joint_fat as F

    grid = F.Grid([0, 0, 0], [9, 10, 11], 0.25)
    rng = np.random.default_rng(10)
    x = rng.uniform(-1, 10, size=(180, 3))
    tri = np.arange(len(x)).reshape(-1, 3)
    p = x[tri]
    n = int(np.ceil(np.linalg.norm(p - p[:, [1, 2, 0]], axis=2).max() / (0.5 * grid.h))) + 1
    a, b = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n), indexing="ij")
    keep = a + b <= 1
    w = np.stack([1 - a[keep] - b[keep], a[keep], b[keep]], 1)
    ii = grid.index(np.einsum("sk,tkd->tsd", w, p).reshape(-1, 3))
    expected = np.zeros(grid.shape, bool)
    expected[tuple(ii[((ii >= 0) & (ii < np.array(grid.shape))).all(1)].T)] = True
    np.testing.assert_array_equal(F.rasterise_triangles(grid, x, tri), expected)
