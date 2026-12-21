"""The level field of the fixed sac: one batched tree query, byte-identical to the per-slab one."""

import numpy as np

from cardioforger.anatomy import fixed_sac as fs


def reference_level_fields(sac, film_mm, grid_origin_mm, spacing_mm, low, shape, inverse, device):
    """The version before the batching: one tree query (``workers=-1``) per slab."""
    projector = fs.SheetProjector(sac, device)
    shift = sac.offset_m - film_mm * 1e-3 * sac.scale
    inner = np.full(shape, 1e3, np.float32)
    sheet = np.zeros(shape, bool)
    jk = np.stack(np.meshgrid(np.arange(shape[1]), np.arange(shape[2]), indexing="ij"), -1)
    jk = jk.reshape(-1, 2)
    for i in range(shape[0]):
        idx = np.concatenate([np.full((len(jk), 1), i), jk], axis=1)
        native = inverse(grid_origin_mm + (idx + np.asarray(low)) * spacing_mm)
        phi = projector.distance(native)
        value = phi + shift
        inner[i][tuple(jk.T)] = (value * 1e3).astype(np.float32)
        near = np.nonzero((value > -(fs.DEPTH_MM + 0.5) * 1e-3) & (value < 3e-3))[0]
        if not len(near):
            continue
        distance, _ = projector.tree.query(projector.foot(native[near], phi[near]), workers=-1)
        on = np.zeros(len(jk), bool)
        on[near] = distance <= projector.tolerance
        sheet[i][tuple(jk.T)] = on
    return inner, sheet


def sphere_sac():
    n, h, radius = 61, 0.002, 0.04
    axis = -0.06 + h * np.arange(n)
    x, y, z = np.meshgrid(axis, axis, axis, indexing="ij")
    phi = (np.sqrt(x**2 + y**2 + z**2) - radius).astype(np.float32)
    nodes = radius * np.array(
        [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float
    )
    triangles = np.array(
        [[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4], [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]]
    )
    return fs.SacField(phi, np.full(3, -0.06), h, 0.0, 1.0, nodes, triangles, "synthetic")


def test_the_batched_level_field_equals_the_per_slab_one_byte_for_byte():
    sac = sphere_sac()
    args = (sac, 0.5, np.zeros(3), 2.0, (0, 0, 0), (40, 40, 40), lambda mm: mm * 1e-3 - 0.04, "cpu")
    inner, sheet = fs.level_fields(*args)
    inner_reference, sheet_reference = reference_level_fields(*args)
    assert sheet.any() and not sheet.all()
    assert inner.tobytes() == inner_reference.tobytes()
    assert sheet.tobytes() == sheet_reference.tobytes()


def test_the_tree_query_uses_the_cores_the_process_may_use():
    cores = fs.allowed_cores()
    assert 1 <= cores <= len(__import__("os").sched_getaffinity(0))
