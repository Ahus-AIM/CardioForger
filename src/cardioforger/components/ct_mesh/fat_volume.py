"""Epicardial fat as a volume: a nodal level-set function phi on the true exterior tet mesh,
negative in fat, whose zero set (marching tetrahedra) is the fat top.

phi is built from four terms (lengths in mm):
a. the look: signed distance to the gradient-flow top S, sign from the generalized winding
   number of the closed shell (covered faces + S); folds of S in grooves become a union;
b. rim wedge where the nearest heart point is covered: min(phi, d_heart - min(h0, k g));
c. bare carve where the nearest heart point is bare, applied last:
   max(phi, min(c0, k g_b) - d_heart);
d. vessel cover: min(phi, d_tube - cap) for centerline balls over the footprint, then c again.
Heart nodes are prescribed (rim 0, covered < 0, bare > 0); free nodes are never zero. With the
preconditions of ``check_preconditions`` the zero set is an embedded surface meeting the heart
exactly along the rim edges.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

# ----------------------------------------------------------------------------- geometry


def closest_face(points, x, tri):
    """Closest point, face index and distance on a triangle set (VTK cell locator)."""
    import pyvista as pv

    used, loc = np.unique(tri, return_inverse=True)
    surf = pv.PolyData(x[used], np.c_[np.full(len(tri), 3), loc.reshape(-1, 3)].ravel())
    cid, cp = surf.find_closest_cell(points, return_closest_point=True)
    cp = np.asarray(cp)
    return cp, np.asarray(cid), np.linalg.norm(points - cp, axis=1)


# ----------------------------------------------------------------------------- phi


def reflection_zones(path, x, f, owner, margin_mm=3.0):
    """Faces beyond the pericardial reflection rings and within ``margin_mm`` proximal to them.

    ``path``: npz with ``<ring>_ring`` and ``<ring>_beyond`` heart node ids. A face is beyond
    when its three nodes are beyond nodes of one ring and its owner label is the ring's majority
    label among such faces (beyond lists may include corners of neighboring chambers, which
    stay untouched). Margin faces: same label, centroid within ``margin_mm`` of a ring node.
    Returns (beyond-face mask, margin-face mask, report)."""
    z = np.load(path)
    rings = sorted({k.rsplit("_", 1)[0] for k in z.files})
    beyond = np.zeros(len(f), bool)
    margin = np.zeros(len(f), bool)
    c = x[f].mean(1)
    rep = {}
    for r in rings:
        bn = np.zeros(len(x), bool)
        bn[z[f"{r}_beyond"]] = True
        cand = bn[f].all(1)
        if not cand.any():
            rep[r] = {"beyond_faces": 0}
            continue
        lab = np.bincount(owner[cand]).argmax()
        bf = cand & (owner == lab)
        ring = z[f"{r}_ring"]
        near = cKDTree(x[ring]).query(c)[0] < margin_mm
        mf = near & (owner == lab) & ~bf
        beyond |= bf
        margin |= mf
        rep[r] = {
            "label": int(lab),
            "beyond_faces": int(bf.sum()),
            "margin_faces": int(mf.sum()),
            "excluded_other_label_faces": int((cand & ~bf).sum()),
        }
    return beyond, margin, rep


def _tri_quality(T):
    n = np.cross(T[1] - T[0], T[2] - T[0])
    s = ((T - T[[1, 2, 0]]) ** 2).sum()
    return 2 * np.sqrt(3) * np.linalg.norm(n) / max(s, 1e-30)


def top_fill_readiness(y, fl, fixed):
    """Fill-ready gate figures: shortest non-rim edge, edges under 0.3 mm, worst triangle."""
    e = np.sort(np.concatenate([fl[:, [0, 1]], fl[:, [1, 2]], fl[:, [2, 0]]]), 1)
    u = np.unique(e, axis=0)
    L = np.linalg.norm(y[u[:, 0]] - y[u[:, 1]], axis=1)
    nonrim = ~(fixed[u[:, 0]] & fixed[u[:, 1]])
    q = np.array([_tri_quality(y[t]) for t in fl])
    return {
        "min_edge_nonrim_mm": float(L[nonrim].min()),
        "edges_under_0.3_nonrim": int((L[nonrim] < 0.3).sum()),
        "min_triangle_quality": float(q.min()),
        "triangles_under_0.15": int((q < 0.15).sum()),
    }


# fat versus heart tissue

# closer than this (mm) to a heart tet face means on it (shared nodes and faces), not inside
INSIDE_TOL_MM = 1e-6


class HeartLocator:
    """Point-in-heart-tet queries (VTK static cell locator). ``inside`` is True for points whose
    containing tet has all four face planes more than ``tol`` away, so points on shared faces,
    edges and nodes (distance below ``tol``, numerical noise of the shared nodes) are not inside."""

    def __init__(self, x, cells, tol=INSIDE_TOL_MM):
        import pyvista as pv
        import vtk

        self.x, self.cells, self.tol = x, cells, tol
        grid = pv.UnstructuredGrid(
            np.c_[np.full(len(cells), 4), cells].ravel(),
            np.full(len(cells), pv.CellType.TETRA),
            x,
        )
        self._grid = grid
        self._loc = vtk.vtkStaticCellLocator()
        self._loc.SetDataSet(grid)
        self._loc.BuildLocator()

    def cell_of(self, pts):
        return np.array([self._loc.FindCell(p) for p in np.atleast_2d(pts)], np.int64)

    def depth(self, pts):
        """(containing cell, smallest distance to the cell's face planes) for points inside a
        tet (cell -1 and depth 0 elsewhere)."""
        pts = np.atleast_2d(pts)
        ids = self.cell_of(pts)
        depth = np.zeros(len(pts))
        for k in np.flatnonzero(ids >= 0):
            T = self.x[self.cells[ids[k]]]
            lam = np.linalg.solve((T[1:] - T[0]).T, pts[k] - T[0])
            bary = np.r_[1 - lam.sum(), lam]
            # distance to the face opposite vertex a is bary[a] * height of a above that face
            heights = []
            for a in range(4):
                o = [i for i in range(4) if i != a]
                n = np.cross(T[o[1]] - T[o[0]], T[o[2]] - T[o[0]])
                heights.append(abs((T[a] - T[o[0]]) @ n) / (np.linalg.norm(n) + 1e-300))
            depth[k] = float(np.min(bary * np.array(heights)))
        return ids, depth

    def inside(self, pts):
        ids, depth = self.depth(pts)
        return (ids >= 0) & (depth > self.tol)


def fat_in_heart_report(P, FT, nh, locator):
    """Fat against heart tissue. Fat-only nodes (index >= nh) strictly inside a heart tet, and fat
    tets that overlap heart tets: a fat tet overlaps when its centroid, one of its six edge
    midpoints or four face centroids lies strictly inside a heart tet (shared nodes, faces and
    edges are on the boundary within ``INSIDE_TOL_MM`` and do not count). A volume overlap without
    any such sample needs crossing faces, which the envelope's exact self-intersection test
    reports. Returns a report with the offending node and tet indices."""
    used = np.unique(FT)
    fo = used[used >= nh]
    nodes_in = fo[locator.inside(P[fo])] if len(fo) else fo
    t = P[FT]
    samples = [t.mean(1)]
    for a, b in ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)):
        samples.append(0.5 * (t[:, a] + t[:, b]))
    for a, b, c in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)):
        samples.append((t[:, a] + t[:, b] + t[:, c]) / 3)
    hit = np.zeros(len(FT), bool)
    for q in samples:
        hit |= locator.inside(q)
    return {
        "fat_only_nodes_inside_heart_tets": len(nodes_in),
        "fat_tets_overlapping_heart_tets": int(hit.sum()),
        "tolerance_mm": locator.tol,
        "nodes": nodes_in.tolist()[:50],
        "tets": np.flatnonzero(hit).tolist()[:50],
    }
