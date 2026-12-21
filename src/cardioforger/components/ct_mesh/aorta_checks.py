"""Build-time checks of the aorta on a built heart (default gates of ``heart_pipeline``).

* ``lumen_closure``: the aortic lumen 175 together with valve disk 173 (reversed: it faces out of
  the LV) and the distal cap 176 must be closed, edge-manifold, coherently oriented and one
  component; this is the launch check of the aortic lumen coupling
  (``coupling/aortic_lumen.py`` via ``flow/coarse_flow_geometry._closed_oriented``).
* ``tube_tissue_overlap``: boundary faces of the passive aortic tube (label 40, group AO) must not
  cross boundary faces of the rest of the mesh ("tube wall inside tissue").
"""

from __future__ import annotations

import numpy as np

from .joint_remesh import boundary_faces
from .joint_stub import _sorted_keys

LUMEN_IDS = (173, 175, 176)


OSTIUM_CAP = 188  # contract.OSTIUM_CAP


def lumen_closure(mesh, ids=LUMEN_IDS):
    """Coupling launch check on the built mesh. Closure copies are excluded. Returns a report
    with ``passed``, the face counts per id, the enclosed volume (mL) and the error text."""
    from cardioforger.flow.coarse_flow_geometry import (
        _closed_oriented,
        surface_geometry,
    )

    disk, wall, outlet = ids
    T, S = mesh["triangles"], mesh["surface_ids"]
    keep = ~np.asarray(mesh.get("closure_copy", np.zeros(len(S), bool)), bool)
    by_id = {int(i): int(((i == S) & keep).sum()) for i in ids}
    rep = dict(ids=list(ids), by_id=by_id, passed=False, volume_ml=None, error=None)
    if not all(by_id.values()):
        rep["error"] = f"missing surfaces {[i for i, n in by_id.items() if not n]}"
        return rep
    ports = T[(OSTIUM_CAP == S) & keep]  # coronary ostia: lumen port disks, like the outlet
    if len(ports):
        rep["by_id"][OSTIUM_CAP] = len(ports)
    f = np.concatenate(
        [T[(wall == S) & keep], T[(disk == S) & keep][:, ::-1], T[(outlet == S) & keep], ports]
    )
    try:
        _closed_oriented(f)
    except ValueError as e:
        rep["error"] = str(e)
        return rep
    rep["passed"] = True
    rep["volume_ml"] = float(surface_geometry(mesh["nodes"], f)["volume_m3"] * 1e6)
    return rep


def _pairs_sharing_one_vertex(points, tri_a, tri_b):
    """Index pairs (i of A, j of B) of triangles that share exactly one node and lie within reach
    of each other; ``hull_sac.surfaces_intersections`` leaves every pair that shares a node out."""
    from scipy.spatial import cKDTree

    ca, cb = points[tri_a].mean(1), points[tri_b].mean(1)
    ra = np.linalg.norm(points[tri_a] - ca[:, None], axis=2).max(1)
    rb = np.linalg.norm(points[tri_b] - cb[:, None], axis=2).max(1)
    lists = cKDTree(cb).query_ball_point(ca, ra + rb.max())
    pairs = np.array([(i, j) for i, js in enumerate(lists) for j in js], np.int64).reshape(-1, 2)
    same = tri_a[pairs[:, 0]][:, :, None] == tri_b[pairs[:, 1]][:, None, :]
    return pairs[same.sum((1, 2)) == 1], same[same.sum((1, 2)) == 1]


def crossings_through_a_shared_vertex(points, tri_a, tri_b):
    """Pairs of triangles of two surfaces that share one node and cross each other elsewhere: the
    edge opposite the shared node of one triangle passes through the other. Two triangles that
    share an edge are not tested (they cross only by folding back over each other)."""
    from .hull_sac import _segment_hits_triangle

    pairs, same = _pairs_sharing_one_vertex(points, tri_a, tri_b)
    if not len(pairs):
        return pairs
    ia, ib = same.any(2).argmax(1), same.any(1).argmax(1)  # corner of A and of B that is shared
    A, B = points[tri_a[pairs[:, 0]]], points[tri_b[pairs[:, 1]]]
    rows = np.arange(len(pairs))
    hit = np.zeros(len(pairs), bool)
    # the two corners other than the shared one: the edge opposite the shared node joins them
    pa, qa = A[rows, (ia + 1) % 3], A[rows, (ia + 2) % 3]
    pb, qb = B[rows, (ib + 1) % 3], B[rows, (ib + 2) % 3]
    hit |= _segment_hits_triangle(pa, qa, B[:, 0], B[:, 1], B[:, 2])
    hit |= _segment_hits_triangle(pb, qb, A[:, 0], A[:, 1], A[:, 2])
    return pairs[hit]


def tube_tissue_overlap(mesh, group="AO", label=40, tol_mm=0.0):
    """Gate "tube wall inside tissue": exterior boundary faces of the passive tube (cells of
    ``group`` and ``label``) crossing exterior boundary faces of the rest of the mesh (faces the
    two share are not exterior). Returns a report with ``passed``; ``skipped`` when the mesh has
    no such tube; ``unknown`` (and not passed) when it has no cell groups, so that the tube cannot
    be told from the rest. ``crossing_pairs_sharing_a_vertex`` counts the crossings of triangles
    that share a node, which ``crossing_pairs`` (the gate) leaves out; ``flags`` names them."""
    from .hull_sac import surfaces_intersections

    if "groups" not in mesh:
        return dict(unknown="mesh has no cell groups", passed=False)
    x = mesh["nodes"] * 1e3
    c = mesh["cells"]
    tube = (mesh["labels"] == label) & (np.asarray(mesh["groups"]).astype(str) == group)
    if not tube.any():
        return dict(skipped=f"no label {label} cells in group {group}", passed=True)
    bt, _ = boundary_faces(c[tube])
    bo, _ = boundary_faces(c[~tube])
    ko = set(_sorted_keys(bo))
    kt = set(_sorted_keys(bt))
    bt_x = bt[[k not in ko for k in _sorted_keys(bt)]]
    bo_x = bo[[k not in kt for k in _sorted_keys(bo)]]
    shared_n = np.intersect1d(np.unique(bt_x), np.unique(bo_x))
    hits = surfaces_intersections(x, bt_x, bo_x)
    through = crossings_through_a_shared_vertex(x, bt_x, bo_x)
    return dict(
        tube_faces=len(bt_x), other_faces=len(bo_x), shared_nodes=len(shared_n),
        crossing_pairs=len(hits), crossing_pairs_sharing_a_vertex=len(through),
        flags=["tube_wall_crosses_triangle_sharing_a_vertex"] if len(through) else [],
        tol_mm=tol_mm, passed=bool(len(hits) == 0),
    )  # fmt: skip
