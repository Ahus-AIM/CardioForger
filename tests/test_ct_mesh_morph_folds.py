"""Fold repair of a fitted mesh (``morph_folds``) on a small block of tetrahedra."""

from __future__ import annotations

import itertools

import numpy as np

from cardioforger.components.ct_mesh import morph_clean as MC
from cardioforger.components.ct_mesh import morph_folds as FO
from cardioforger.components.ct_mesh import tetmesh as T

TOP = 133


def _block(nx=6, nz=2, height=3.0):
    """Block of Kuhn-split cubes (unit edge); the top face is the surface 133 (open, no closure)."""
    idx = {}
    pts = []
    for k, j, i in itertools.product(range(nz + 1), range(nx + 1), range(nx + 1)):
        idx[(i, j, k)] = len(pts)
        pts.append((i, j, k))
    cells = []
    for k, j, i in itertools.product(range(nz), range(nx), range(nx)):
        for perm in itertools.permutations(range(3)):
            p = np.array([i, j, k])
            path = [p.copy()]
            for ax in perm:
                p = p.copy()
                p[ax] += 1
                path.append(p)
            cells.append([idx[tuple(q)] for q in path])
    nodes = np.asarray(pts, float)
    nodes[:, 2] *= height  # tall cells: a deep pit keeps them valid
    cells = np.asarray(cells, np.int64)
    vol = T.tet_quality(nodes, cells)[0]
    neg = vol < 0
    cells[neg] = cells[neg][:, [0, 2, 1, 3]]
    tris = []
    for c in cells:
        for f in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)):
            t = c[list(f)]
            if (nodes[t, 2] == nz * height).all():
                tris.append(t)
    tris = np.asarray(tris, np.int64)
    ids = np.full(len(tris), TOP)
    closure = np.zeros(len(tris), bool)
    return nodes, cells, tris, ids, closure


def _pit(nodes, node, depth):
    """Push the plane of nodes below the row of ``node`` (constant y) down, most at the surface: a
    groove whose two flanks fold against each other; the cells stay positive."""
    x = nodes.copy()
    row = nodes[:, 1] == nodes[node, 1]
    x[row, 2] -= depth * nodes[row, 2] / nodes[:, 2].max()
    return x


def _centre_top(nodes, nx=6):
    top = nodes[:, 2] == nodes[:, 2].max()
    return int(np.flatnonzero(top & (nodes[:, 0] == nx // 2) & (nodes[:, 1] == nx // 2))[0])


def test_flat_surface_is_untouched():
    nodes, cells, tris, ids, closure = _block()
    out, rep = FO.repair_folds(
        nodes, cells, tris, ids, closure, np.zeros(0, int), log=lambda *_: None
    )
    assert rep["folds_before"] == 0 and rep["folds_after"] == 0
    assert np.array_equal(out, nodes)
    assert FO.count_folds(nodes, tris, ids, closure)[TOP] == 0


def test_pit_fold_is_repaired_and_quality_kept():
    nodes, cells, tris, ids, closure = _block()
    c = _centre_top(nodes)
    x = _pit(nodes, c, 3.0)
    assert FO.count_folds(x, tris, ids, closure)[TOP] > 0
    vol0, q0, d0, _ = T.tet_quality(x, cells)
    assert (vol0 > 0).all()
    out, rep = FO.repair_folds(
        x,
        cells,
        tris,
        ids,
        closure,
        np.zeros(0, int),
        dihedral_floor=5.0,
        ratio_floor=0.02,
        log=lambda *_: None,
    )
    assert rep["folds_after"] == 0 < rep["folds_before"]
    vol1, q1, d1, _ = T.tet_quality(out, cells)
    assert (vol1 > 0).all()
    # no cell falls below the floor it started with (or the floor given)
    assert (d1 >= np.minimum(d0, 5.0) - 1e-6).all()
    assert (q1 >= np.minimum(q0, 0.02) - 1e-9).all()
    assert np.linalg.norm(out - x, axis=1).max() <= 2.5 + 1e-9


def test_fixed_nodes_do_not_move():
    nodes, cells, tris, ids, closure = _block()
    c = _centre_top(nodes)
    x = _pit(nodes, c, 3.0)
    ends = np.asarray([c], np.int64)  # the pit node itself is a vessel end: it stays
    out, rep = FO.repair_folds(
        x,
        cells,
        tris,
        ids,
        closure,
        ends,
        dihedral_floor=5.0,
        ratio_floor=0.02,
        log=lambda *_: None,
    )
    assert np.array_equal(out[c], x[c])
    # the neighbors may only reduce the fold, never create one
    assert rep["folds_after"] <= rep["folds_before"]


def test_rejects_a_patch_that_would_break_the_floor():
    nodes, cells, tris, ids, closure = _block()
    x = _pit(nodes, _centre_top(nodes), 3.0)
    _v, _q, d0, _ = T.tet_quality(x, cells)
    # a floor above every cell's dihedral that nothing can meet: cells may keep their own value only
    out, _rep = FO.repair_folds(
        x, cells, tris, ids, closure, np.zeros(0, int), dihedral_floor=89.0, log=lambda *_: None
    )
    _v, _q, d1, _ = T.tet_quality(out, cells)
    assert (d1 >= d0 - 1e-6).all()
    assert (
        MC.fold_cosines(out, tris, MC.surface_pairs(tris, ids, closure)).min()
        >= MC.fold_cosines(x, tris, MC.surface_pairs(tris, ids, closure)).min() - 1e-9
    )


def test_post_cut_backtrack_requires_gain_and_rechecks_quality(monkeypatch):
    from types import SimpleNamespace

    nodes, cells, tris, ids, closure = _block()
    x = _pit(nodes, _centre_top(nodes), 3.0)

    # An overshoot moves the folded groove into a ridge. Half
    # of the proposed displacement makes the top flat again.
    def overshoot(fun, start, **kwargs):
        proposed = start.reshape(-1, 3).copy()
        proposed[proposed[:, 1] == 3, 2] *= factor
        return SimpleNamespace(x=proposed.ravel())

    monkeypatch.setattr("scipy.optimize.minimize", overshoot)

    def run(retry):
        return FO.repair_folds(
            x,
            cells,
            tris,
            ids,
            closure,
            np.zeros(0, int),
            cos_seed=0.0,
            schedule=((1, 6.0),),
            backtrack=retry,
        )

    factor = 3.0
    stock, report = run(False)
    np.testing.assert_array_equal(stock, x)
    assert report["folds_after"] > 0
    out, report = run(True)
    assert report["folds_after"] == 0
    assert report["backtracks"][0]["fraction"] == 0.5
    np.testing.assert_allclose(out[tris], nodes[tris])
    # Smaller lengths in the wrong direction cannot be accepted.
    factor = 0.0
    failed, report = run(True)
    assert report["patches_kept"] == 0
    np.testing.assert_array_equal(failed, x)


def test_native_cut_fold_repair_keeps_volume_floor():
    nodes, cells, tris, ids, closure = _block()
    x = _pit(nodes, _centre_top(nodes), 3.0)
    before = FO._lumped(x, cells, len(x))
    with MC.guard_finite_differences("batched"):
        y, rep = FO.repair_folds(
            x,
            cells,
            tris,
            ids,
            closure,
            np.zeros(0, int),
            cos_seed=0.0,
            dihedral_floor=5.0,
            ratio_floor=0.02,
            backtrack=True,
        )
    assert rep["folds_after"] == 0 < rep["folds_before"]
    assert FO._lumped(y, cells, len(y)).min() >= before.min() - 1e-12
