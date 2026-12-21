"""Release over-fine rims of cell-less closure caps (experimental).

A closure cap (a cell-less disk such as the venous apertures 187, the vein caps 181-186 or the
valve disks 171-174) has all its vertices required in the MMG remesh (``joint_remesh.constraints``)
and every tet touching a required vertex is frozen. A rim that kept a fine input spacing
therefore keeps a pocket of micro-tetrahedra around it (case 250: the three right atrial bore
apertures, rim edges 0.02-0.2 mm against a 1.6 mm target).
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from . import joint_remesh as J


def _edges(tri):
    return np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), 1)


def caps(mesh, reuse=None):
    """Cell-less, non-closure-copy disks: list of dicts (surface id, triangle indices, rim loop
    edges). ``reuse``: the ``mesh_reuse.MeshReuse`` of this mesh (computed once, read-only)."""
    if reuse is not None:
        return reuse.caps(mesh)
    return _caps(mesh, J.constraints(mesh))


def _caps(mesh, cons):
    sel = np.flatnonzero(~cons["on_face"] & ~mesh["closure_copy"].astype(bool))
    tri = mesh["triangles"][sel]
    n = len(mesh["nodes"])
    e = _edges(tri)
    g = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    _, comp = connected_components(g, directed=False)
    out = []
    for cc in np.unique(comp[tri[:, 0]]):
        for s in np.unique(mesh["surface_ids"][sel][comp[tri[:, 0]] == cc]):
            k = sel[(comp[tri[:, 0]] == cc) & (mesh["surface_ids"][sel] == s)]
            u, cnt = np.unique(_edges(mesh["triangles"][k]), axis=0, return_counts=True)
            keys = {tuple(sorted(t)) for t in mesh["triangles"][k]}
            twins = [
                int(i)
                for i in np.flatnonzero(mesh["closure_copy"].astype(bool))
                if tuple(sorted(mesh["triangles"][i])) in keys
            ]
            twin_id = sorted({int(mesh["surface_ids"][i]) for i in twins})
            out.append(
                dict(
                    surface_id=int(s), triangles=k, rim=u[cnt == 1], twins=np.array(twins, int),
                    twin_ids=twin_id,
                )
            )  # fmt: skip
    return out


def _loop_centre(x, loop):
    """Length-weighted center of a closed polyline (independent of the vertex spacing)."""
    a = x[loop]
    b = np.roll(a, -1, 0)
    w = np.linalg.norm(b - a, axis=1)
    return ((a + b) / 2 * w[:, None]).sum(0) / w.sum()


def _polyline_distance(points, loop_points):
    """Distance of each point to a closed polyline."""
    a = loop_points
    b = np.roll(a, -1, 0)
    ab = b - a
    t = np.clip(
        np.einsum("pkj,kj->pk", points[:, None] - a[None], ab) / np.einsum("kj,kj->k", ab, ab), 0, 1
    )
    q = a[None] + t[..., None] * ab[None]
    return np.linalg.norm(points[:, None] - q, axis=2).min(1)


def _tet_edge_len(x, c):
    p = x[c]
    return np.mean(
        [np.linalg.norm(p[:, a] - p[:, b], axis=1) for a in range(4) for b in range(a + 1, 4)], 0
    )


def _loops(edges):
    """Closed loops (vertex sequences) of an edge set where every vertex has degree 2."""
    nb = {}
    for a, b in edges:
        nb.setdefault(int(a), []).append(int(b))
        nb.setdefault(int(b), []).append(int(a))
    if any(len(v) != 2 for v in nb.values()):
        raise ValueError("rim is not a set of simple closed loops")
    seen, loops = set(), []
    for s in nb:
        if s in seen:
            continue
        loop, prev, cur = [s], None, s
        seen.add(s)
        while True:
            nxt = next(v for v in nb[cur] if v != prev) if prev is not None else nb[cur][0]
            if nxt == s:
                break
            loop.append(nxt)
            seen.add(nxt)
            prev, cur = cur, nxt
        loops.append(loop)
    return loops


def ear_clip(points2d):
    """Triangulate a simple polygon (counter-clockwise or clockwise) by ear clipping."""
    idx = list(range(len(points2d)))
    p = np.asarray(points2d, float)
    area = 0.5 * np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1])
    if area < 0:
        idx = idx[::-1]
    tris = []

    def cross(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    guard = 0
    while len(idx) > 3 and guard < 10 * len(p) ** 2:
        guard += 1
        best = None
        for k in range(len(idx)):
            i0, i1, i2 = idx[k - 1], idx[k], idx[(k + 1) % len(idx)]
            a, b, c = p[i0], p[i1], p[i2]
            if cross(a, b, c) <= 1e-12:
                continue
            inside = False
            for j in idx:
                if j in (i0, i1, i2):
                    continue
                q = p[j]
                if min(np.abs(q - a).sum(), np.abs(q - b).sum(), np.abs(q - c).sum()) < 1e-12:
                    continue  # a bridge duplicate of a corner
                if cross(a, b, q) >= 0 and cross(b, c, q) >= 0 and cross(c, a, q) >= 0:
                    inside = True
                    break
            if inside:
                continue
            # prefer the ear with the best minimum angle
            e = [np.linalg.norm(b - a), np.linalg.norm(c - b), np.linalg.norm(a - c)]
            score = cross(a, b, c) / max(e) ** 2
            if best is None or score > best[0]:
                best = (score, k)
        if best is None:
            raise ValueError("ear clipping failed")
        k = best[1]
        tris.append((idx[k - 1], idx[k], idx[(k + 1) % len(idx)]))
        idx.pop(k)
    tris.append(tuple(idx))
    return np.array(tris, np.int64)


def disk_from_loop(x, loop, normal):
    """Planar ear-clipped disk on a rim loop, oriented with ``normal``."""
    q = x[loop]
    ctr = q.mean(0)
    _, _, vt = np.linalg.svd(q - ctr)
    u, v, n = vt
    if np.dot(n, normal) < 0:
        v = -v
        n = -n
    t = ear_clip(np.c_[(q - ctr) @ u, (q - ctr) @ v])
    tri = np.asarray(loop)[t]
    nn = np.cross(x[tri[:, 1]] - x[tri[:, 0]], x[tri[:, 2]] - x[tri[:, 0]])
    flip = nn @ normal < 0
    tri[flip] = tri[flip][:, [0, 2, 1]]
    return tri
