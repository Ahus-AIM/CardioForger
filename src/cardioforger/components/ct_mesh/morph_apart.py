"""Local check that moving mesh nodes does not make the boundary surface cross itself.

The post-fit repair moves nodes to lift cells over the quality floor. Two vessel walls that the
template keeps about a millimetre apart can then cross although the fit output was clean. The
repair stages ask ``BoundaryCrossings`` about the faces around the nodes they move and keep a move
only when it adds no crossing; the global checker (``joint_remesh.boundary_self_intersections``)
stays the gate.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from .joint_remesh import boundary_faces


def _segment_hits_triangle(p, q, tri, eps=1e-12):
    """Proper crossings of segments ``p -> q`` with triangles ``tri`` (rows pair up)."""
    e1, e2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    d = q - p
    h = np.cross(d, e2)
    a = np.einsum("ij,ij->i", e1, h)
    ok = np.abs(a) > eps
    f = np.where(ok, 1.0 / np.where(ok, a, 1.0), 0.0)
    s = p - tri[:, 0]
    u = f * np.einsum("ij,ij->i", s, h)
    c = np.cross(s, e1)
    v = f * np.einsum("ij,ij->i", d, c)
    t = f * np.einsum("ij,ij->i", e2, c)
    return ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t >= 0) & (t <= 1)


def triangles_cross(a, b):
    """Rows of triangle pairs (n, 3, 3) that intersect (edge of one through the other)."""
    hit = np.zeros(len(a), bool)
    for src, dst in ((a, b), (b, a)):
        for i, j in ((0, 1), (1, 2), (2, 0)):
            hit |= _segment_hits_triangle(src[:, i], src[:, j], dst)
    return hit


def closest_point_on_triangles(p, tri):
    """Closest point of each triangle ``tri`` (n, 3, 3) to the point ``p`` (n, 3) (Ericson)."""
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = np.einsum("ij,ij->i", ab, ap), np.einsum("ij,ij->i", ac, ap)
    bp = p - b
    d3, d4 = np.einsum("ij,ij->i", ab, bp), np.einsum("ij,ij->i", ac, bp)
    cp = p - c
    d5, d6 = np.einsum("ij,ij->i", ab, cp), np.einsum("ij,ij->i", ac, cp)
    vc, vb, va = d1 * d4 - d3 * d2, d5 * d2 - d1 * d6, d3 * d6 - d5 * d4
    out = np.empty_like(p)
    done = np.zeros(len(p), bool)

    def take(mask, value):
        mask = mask & ~done
        out[mask] = value[mask]
        done[mask] = True

    take((d1 <= 0) & (d2 <= 0), a)
    take((d3 >= 0) & (d4 <= d3), b)
    take((d6 >= 0) & (d5 <= d6), c)
    safe = lambda x: np.where(np.abs(x) < 1e-30, 1e-30, x)  # noqa: E731
    take((vc <= 0) & (d1 >= 0) & (d3 <= 0), a + (d1 / safe(d1 - d3))[:, None] * ab)
    take((vb <= 0) & (d2 >= 0) & (d6 <= 0), a + (d2 / safe(d2 - d6))[:, None] * ac)
    take(
        (va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0),
        b + ((d4 - d3) / safe((d4 - d3) + (d5 - d6)))[:, None] * (c - b),
    )
    denom = safe(va + vb + vc)
    take(~done, a + (vb / denom)[:, None] * ab + (vc / denom)[:, None] * ac)
    return out


class BoundaryCrossings:
    """Boundary faces of a tetrahedral mesh and a local crossing count around moved nodes."""

    def __init__(self, cells, node_count, slack_mm=3.0):
        self.faces, _ = boundary_faces(cells)
        self.slack = float(slack_mm)
        order = np.argsort(self.faces.ravel(), kind="stable")
        self._order = order // 3
        self._ptr = np.searchsorted(self.faces.ravel()[order], np.arange(node_count + 1))
        self._tree = None

    def prepare(self, x):
        """Index the faces at positions ``x`` (mm); call once per repair round."""
        tri = x[self.faces]
        centre = tri.mean(1)
        reach = np.linalg.norm(tri - centre[:, None], axis=2).max(1)
        small = reach <= np.quantile(reach, 0.97)
        self._small = np.flatnonzero(small)
        self._big = np.flatnonzero(~small)
        self._reach_small = float(reach[small].max())
        self._tree = cKDTree(centre[small])
        self._big_centre, self._big_reach = centre[~small], reach[~small]
        if len(self._big):
            self._big_tree = cKDTree(self._big_centre)
            self._big_max = self._big_reach.max()
        return self

    def faces_of(self, nodes):
        return np.unique(
            np.concatenate([self._order[self._ptr[v] : self._ptr[v + 1]] for v in nodes])
        )

    def _candidates(self, centre, reach):
        """Face indices (with the owner row) that may touch a face of the given center and reach."""

        def pairs(tree, radius):
            nearby = tree.query_ball_point(centre, reach + radius + self.slack)
            rows = np.repeat(np.arange(len(nearby)), [len(r) for r in nearby])
            return rows, np.concatenate(nearby).astype(np.int64, copy=False)

        rows, j = pairs(self._tree, self._reach_small)
        cols = self._small[j]
        if not len(self._big):
            return rows, cols
        i, j = pairs(self._big_tree, self._big_max)
        d = np.linalg.norm(centre[i] - self._big_centre[j], axis=1)
        keep = d <= reach[i] + self._big_reach[j] + self.slack
        return np.concatenate((rows, i[keep])), np.concatenate((cols, self._big[j[keep]]))

    def count(self, x, nodes):
        """Number of face pairs that cross, one face around ``nodes`` (positions ``x``, mm)."""
        mine = self.faces_of(np.asarray(nodes, np.int64))
        if not len(mine):
            return 0
        tri = x[self.faces[mine]]
        centre = tri.mean(1)
        reach = np.linalg.norm(tri - centre[:, None], axis=2).max(1)
        a, b_face = self._candidates(centre, reach)
        # The tree indexes the start of the round. Bounds must use the live trial
        # coordinates, including neighbors moved earlier in this round.
        p, q, r = (x[self.faces[b_face, k]] for k in range(3))
        lower = np.minimum(np.minimum(p, q), r)
        upper = np.maximum(np.maximum(p, q), r)
        keep = ((lower <= tri.max(1)[a]) & (upper >= tri.min(1)[a])).all(1)
        a_face, b_face = mine[a[keep]], b_face[keep]
        # faces sharing a node touch by construction; they are not crossings
        share = (self.faces[a_face][:, :, None] == self.faces[b_face][:, None, :]).any((1, 2))
        a_face, b_face = a_face[~share], b_face[~share]
        if not len(a_face):
            return 0
        # one pair once: faces of ``mine`` against each other appear twice
        lo, hi = np.minimum(a_face, b_face), np.maximum(a_face, b_face)
        n = len(self.faces)
        keys = np.unique(lo * n + hi)
        hit = triangles_cross(x[self.faces[keys // n]], x[self.faces[keys % n]])
        return int(hit.sum())

    def clearances(self, x, nodes, margin_mm=0.25, reach_mm=1.5, hops=3):
        """Constraints that keep surface nodes ``nodes`` on their side of the opposing faces.

        For every boundary node among ``nodes`` and every face within ``reach_mm`` that is not part
        of its own surface neighborhood (``hops`` edges) one row (index into ``nodes``, closest
        point, unit direction from that point to the node, limit): a node stays at least
        ``min(its distance now, margin_mm)`` along the direction. None without such a pair."""
        nodes = np.asarray(nodes, np.int64)
        surface = [v for v in nodes if self._ptr[v + 1] > self._ptr[v]]
        if not surface:
            return None
        rows, points, normals, limits = [], [], [], []
        row_of = {int(v): i for i, v in enumerate(nodes)}
        for v in surface:
            mine = self.faces_of([v])
            near = set(self.faces[mine].ravel().tolist())
            for _ in range(hops - 1):
                near |= set(self.faces[self.faces_of(sorted(near))].ravel().tolist())
            centre = x[v][None]
            _, cand = self._candidates(centre, np.zeros(1))
            cand = np.unique(cand)
            cand = cand[~np.isin(self.faces[cand], list(near)).any(1)]
            if not len(cand):
                continue
            p = np.repeat(x[v][None], len(cand), 0)
            q = closest_point_on_triangles(p, x[self.faces[cand]])
            d = np.linalg.norm(p - q, axis=1)
            keep = (d <= reach_mm) & (d > 1e-9)
            for dist, point in zip(d[keep], q[keep], strict=True):
                rows.append(row_of[int(v)])
                points.append(point)
                normals.append((x[v] - point) / dist)
                limits.append(min(dist, margin_mm))
        if not rows:
            return None
        return (np.array(rows), np.array(points), np.array(normals), np.array(limits))
