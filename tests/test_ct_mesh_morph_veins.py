"""CT mesh vein ends: the build completes the clamped end nodes; synthetic vein tube fixture."""

import numpy as np

from cardioforger.components.ct_mesh import build
from cardioforger.components.ct_mesh import label_interfaces as LI
from cardioforger.components.ct_mesh import tetmesh as T


def _prism_tets(bottom, top, ranks):
    """Three tetrahedra per prism, bottom (m, 3) and top (m, 3) node ids (top[i] above bottom[i]);
    the diagonal of every side quad runs from the lower-ranked bottom node to the top of the
    other, so neighboring prisms and layers conform."""
    o = np.argsort(ranks, axis=1)
    b = np.take_along_axis(bottom, o, axis=1)
    t = np.take_along_axis(top, o, axis=1)
    v0, v1, v2, v3, v4, v5 = b[:, 0], b[:, 1], b[:, 2], t[:, 0], t[:, 1], t[:, 2]
    return np.concatenate(
        [
            np.stack([v0, v1, v2, v5], 1),
            np.stack([v0, v1, v5, v4], 1),
            np.stack([v0, v4, v5, v3], 1),
        ]
    )


def _tube(r_in=4.0, wall=3.0, length=12.0, n_circ=16, layers=6, cap=183, lumen=133):
    """A vein-like tube along +z (lumen cavity 133, cap 183 at z = length, label 33)."""
    ang = np.linspace(0, 2 * np.pi, n_circ, endpoint=False)
    z = np.linspace(0.0, length, layers + 1)
    nodes = []
    for zk in z:
        for rad in (r_in, r_in + wall):
            nodes += [[rad * np.cos(a), rad * np.sin(a), zk] for a in ang]
    nodes = np.array(nodes)
    per = 2 * n_circ

    def nid(k, ring, j):
        return k * per + ring * n_circ + (j % n_circ)

    cells = []
    for k in range(layers):
        for j in range(n_circ):
            quad = [(0, j), (0, j + 1), (1, j + 1), (1, j)]
            for tri in ((quad[0], quad[1], quad[2]), (quad[0], quad[2], quad[3])):
                bottom = np.array([[nid(k, *p) for p in tri]])
                top = np.array([[nid(k + 1, *p) for p in tri]])
                rank = np.argsort(np.argsort(bottom, axis=1), axis=1)
                cells.append(_prism_tets(bottom, top, rank))
    cells = np.concatenate(cells)
    vol = LI.cell_volumes(nodes, cells)
    cells[vol < 0] = cells[vol < 0][:, [0, 2, 1, 3]]
    dual = LI.Dual(cells, len(nodes))
    bf = dual.boundary_nodes
    r = np.linalg.norm(nodes[bf][:, :, :2], axis=2)
    side = (r < r_in + 1e-9).all(1)
    lumen_rows = bf[side][:, ::-1]  # cavity surfaces face into the tissue
    rim = [nid(layers, 0, j) for j in range(n_circ)]
    cap_tris, _ok = T.triangulate_loop(nodes, rim)
    tris = np.concatenate([lumen_rows, cap_tris, cap_tris])
    ids = np.concatenate(
        [
            np.full(len(lumen_rows), lumen),
            np.full(len(cap_tris), cap),
            np.full(len(cap_tris), lumen),
        ]
    )
    clo = np.concatenate(
        [
            np.zeros(len(lumen_rows), bool),
            np.zeros(len(cap_tris), bool),
            np.ones(len(cap_tris), bool),
        ]
    )
    ends = np.array([nid(layers, ring, j) for ring in (0, 1) for j in range(n_circ)])
    return {
        "nodes": nodes * 1e-3,
        "cells": cells.astype(np.int64),
        "labels": np.full(len(cells), 33),
        "triangles": tris.astype(np.int64),
        "surface_ids": ids,
        "closure_copy": clo,
        "vessel_end_nodes": ends,
    }


def _rim_and_ring(mesh):
    n_circ = 16
    nodes = np.asarray(mesh["nodes"]) * 1e3
    top = np.flatnonzero(np.isclose(nodes[:, 2], nodes[:, 2].max()))
    r = np.linalg.norm(nodes[top][:, :2], axis=1)
    return top[r < 5.0], top, n_circ


def test_build_completion_covers_rim_and_annulus_of_every_cap():
    mesh = _tube()
    rim, ring, _ = _rim_and_ring(mesh)
    out = build.complete_vessel_end_nodes(
        mesh["nodes"] * 1e3,
        mesh["cells"],
        mesh["triangles"],
        mesh["surface_ids"],
        mesh["closure_copy"],
        ends=np.array([], np.int64),
    )
    assert set(rim.tolist()) <= set(out.tolist())
    assert set(ring.tolist()) <= set(out.tolist())
    # nodes well behind the end are not clamped
    behind = np.flatnonzero(np.asarray(mesh["nodes"])[:, 2] * 1e3 < 6.0)
    assert not set(behind.tolist()) & set(out.tolist())
