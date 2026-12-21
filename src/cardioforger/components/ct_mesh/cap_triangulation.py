"""Triangulation of cell-less cap disks from their rim loop (no interior node).

``best_triangulation`` is the triangulation of an ordered rim loop, projected onto its best-fit
plane, that maximizes the smallest triangle quality (q = 4 sqrt(3) area / sum of squared edges,
as in ``cap_gate``); every triangle is positive in the plane and every diagonal lies inside the
projected loop, so the disk has no reversed triangle. ``retriangulate_disk`` replaces a disk by
it: the rim nodes and their boundary edges are kept exactly (neighboring faces stay
bit-identical), no node is added or removed, and the winding follows the old disk's
area-weighted normal. A rim that is not usable (out of plane beyond the cap gate's limit, or a
projected loop that crosses itself) or a best triangulation under the quality floor raises
``CapRepairError`` with its numbers; nothing is repaired silently."""

from __future__ import annotations

import numpy as np

from .cap_gate import CapGateParameters, disk_numbers


class CapRepairError(ValueError):
    def __init__(self, message, numbers):
        super().__init__(f"cap repair: {message}")
        self.numbers = numbers


def quality(x, t):
    """Triangle quality q of ``t`` on points ``x`` (1 = equilateral)."""
    a2 = np.linalg.norm(np.cross(x[t[:, 1]] - x[t[:, 0]], x[t[:, 2]] - x[t[:, 0]]), axis=1)
    s2 = sum(np.linalg.norm(x[t[:, (k + 1) % 3]] - x[t[:, k]], axis=1) ** 2 for k in range(3))
    return 2 * np.sqrt(3) * a2 / s2


def rim_loop(t):
    """Ordered rim loop of a disk, following its boundary edges in their own direction."""
    e = np.r_[t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]
    key = np.sort(e, 1)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    b = e[cnt[inv.ravel()] == 1]
    nxt = {int(a): int(c) for a, c in b}
    if len(nxt) != len(b):
        raise CapRepairError("rim is not a single simple loop", {"boundary_edges": len(b)})
    start = int(b[0, 0])
    loop, v = [start], nxt[start]
    while v != start:
        loop.append(v)
        v = nxt.get(v)
        if v is None or len(loop) > len(b):
            raise CapRepairError("rim is not a single loop", {"boundary_edges": len(b)})
    if len(loop) != len(b):
        raise CapRepairError("disk has more than one rim loop", {"boundary_edges": len(b)})
    return np.asarray(loop)


def _plane(x, loop, normal_hint):
    p = x[loop]
    c = p.mean(0)
    n = np.linalg.eigh(np.cov((p - c).T))[1][:, 0]
    if n @ normal_hint < 0:
        n = -n
    e1 = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    d = p - c
    return np.stack([d @ e1, d @ e2], 1), n


def _cross2(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _proper_cross(p, q, r, s):
    d1, d2 = _cross2(q - p, r - p), _cross2(q - p, s - p)
    d3, d4 = _cross2(s - r, p - r), _cross2(s - r, q - r)
    return (d1 * d2 < 0) & (d3 * d4 < 0)


def _inside(pt, poly):
    x, y = pt
    a, b = poly, np.roll(poly, -1, 0)
    hit = ((a[:, 1] > y) != (b[:, 1] > y)) & (
        x < (b[:, 0] - a[:, 0]) * (y - a[:, 1]) / (b[:, 1] - a[:, 1] + 1e-300) + a[:, 0]
    )
    return bool(hit.sum() % 2)


def occupied(mesh, disk):
    """Node triples (sorted) a re-triangulated ``disk`` may not use: faces of cells and
    triangles of other surfaces (a cell-less disk shares no triangle with them); restricted to
    triples on the disk's own nodes. For a new disk, supply the 1D rim node ids."""
    nodes = np.unique(disk)
    c = np.asarray(mesh["cells"]) if "cells" in mesh else np.zeros((0, 4), np.int64)
    c = c[np.isin(c, nodes).sum(1) >= 3]
    f = [np.sort(c[:, list(k)], 1) for k in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3))]
    t = np.sort(np.asarray(mesh["triangles"]), 1)
    t = t[np.isin(t, nodes).all(1)]
    own = {tuple(r) for r in np.sort(disk, 1).tolist()} if np.ndim(disk) == 2 else set()
    faces = np.vstack([*f, t]) if len(c) else t
    faces = faces[np.isin(faces, nodes).all(1)]
    return {tuple(r) for r in faces.tolist()} - own


def best_triangulation(x, loop, normal_hint, forbidden=frozenset()):
    """Max-min-quality triangulation of the ordered rim ``loop`` (node ids into ``x``, mm),
    wound in the input loop direction. Reverse a wall boundary loop to close it.
    ``normal_hint`` orients the projection plane only. Triangles in ``forbidden``
    (sorted node triples, see ``occupied``) are excluded. Returns (triangles, min q)."""
    loop = np.asarray(loop)
    xy, _ = _plane(x, loop, normal_hint)
    rev = 0.5 * _cross2(xy, np.roll(xy, -1, 0)).sum() < 0
    if rev:  # work counter-clockwise in the plane; flip back at the end
        loop, xy = loop[::-1], xy[::-1]
    n = len(loop)
    a, b = xy, np.roll(xy, -1, 0)
    if any(_proper_cross(a[i], b[i], a, b)[(np.arange(n) - i) % n > 1].any() for i in range(n)):
        raise CapRepairError("projected rim loop crosses itself", {"rim_nodes": n})
    ok = np.zeros((n, n), bool)
    for i in range(n):
        for j in range(i + 1, n):
            if j == i + 1 or (i == 0 and j == n - 1):
                ok[i, j] = True
                continue
            far = (np.arange(n) != i) & (np.arange(n) != j)
            far &= (np.roll(np.arange(n), -1) != i) & (np.roll(np.arange(n), -1) != j)
            if _proper_cross(xy[i], xy[j], a[far], b[far]).any():
                continue
            ok[i, j] = _inside(0.5 * (xy[i] + xy[j]), xy)
    best = np.full((n, n), -1.0)
    arg = np.full((n, n), -1, int)
    for i in range(n - 1):
        best[i, i + 1] = np.inf
    xs = x[loop]
    # All intervals of one length depend only on shorter intervals. Keep the
    # first maximizing split, including ties on symmetric rims.
    forbidden_indices = {}
    if forbidden:
        index = {int(node): i for i, node in enumerate(loop)}
        for face in forbidden:
            if all(node in index for node in face):
                i, k, j = sorted(index[node] for node in face)
                forbidden_indices.setdefault(j - i, []).append((i, k - i - 1))
    for gap in range(2, n):
        i = np.arange(n - gap)[:, None]
        j = i + gap
        k = i + np.arange(1, gap)
        score = np.minimum(best[i, k], best[k, j])
        valid = ok[i, j] & (score >= 0) & (_cross2(xy[k] - xy[i], xy[j] - xy[i]) > 0)
        for row, col in forbidden_indices.get(gap, ()):
            valid[row, col] = False
        left, col = np.nonzero(valid)
        triangles = np.column_stack((left, left + col + 1, left + gap))
        score[~valid] = -1
        score[valid] = np.minimum(score[valid], quality(xs, triangles))
        rows = i[:, 0]
        choice = np.argmax(score, axis=1)
        best[rows, rows + gap] = score[rows, choice]
        arg[rows, rows + gap] = rows + choice + 1
    if best[0, n - 1] < 0:
        raise CapRepairError("no valid triangulation of the projected rim", {"rim_nodes": n})
    tris, stack = [], [(0, n - 1)]
    while stack:
        i, j = stack.pop()
        if j - i < 2:
            continue
        k = arg[i, j]
        tris.append((loop[i], loop[k], loop[j]))
        stack += [(i, k), (k, j)]
    t = np.asarray(tris, np.int64)
    if rev:
        t = t[:, [0, 2, 1]]
    return t, float(best[0, n - 1])


def retriangulate_disk(
    x, t, prm: CapGateParameters | None = None, planar=True, floor=True, forbidden=frozenset()
):
    """New triangles of the disk ``t`` (same rim loop and edges, no new node); raises
    ``CapRepairError`` for an unusable rim or a result under the cap gate's quality floor.
    ``planar=False`` (valve disks: saddle-shaped annuli) skips the vessel-cap planarity limit;
    the projected rim must still be a simple loop. ``floor=False`` (rim-only disks, whose gate
    requires the rim optimum instead of the q floor) returns the optimum whatever its q."""
    prm = prm or CapGateParameters()
    before = disk_numbers(x, t)
    before.pop("_q")
    if planar and before["rim_deviation_fraction"] > prm.max_rim_deviation_fraction:
        raise CapRepairError("rim out of plane beyond the cap gate's limit", before)
    hint = np.cross(x[t[:, 1]] - x[t[:, 0]], x[t[:, 2]] - x[t[:, 0]]).sum(0)
    loop = rim_loop(t)
    new, qmin = best_triangulation(x, loop, hint, forbidden)
    if floor and qmin < prm.min_quality:
        raise CapRepairError(f"best rim triangulation q {qmin:.4f} under the floor", before)
    return new
