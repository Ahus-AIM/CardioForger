"""Aorta measurements for the CT mesh study: centerline, lumen sections, wall, field of view."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

# ------------------------------------------------------------------------------ surface helpers


def vertex_areas(points: np.ndarray, tris: np.ndarray) -> np.ndarray:
    a, b, c = (points[tris[:, i]] for i in range(3))
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    out = np.zeros(len(points))
    for i in range(3):
        np.add.at(out, tris[:, i], area / 3.0)
    return out


def surface_graph(points: np.ndarray, tris: np.ndarray, neighbour_factor: float = 2.2):
    e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    w = np.linalg.norm(points[e[:, 0]] - points[e[:, 1]], axis=1)
    n = len(points)
    rows, cols, wt = [e[:, 0], e[:, 1]], [e[:, 1], e[:, 0]], [w, w]
    if neighbour_factor > 0:
        # Euclidean neighbors within a few edge lengths: structured or skewed meshes make the
        # edge-only graph distance up to twice the surface distance
        pairs = cKDTree(points).query_pairs(
            neighbour_factor * float(np.mean(w)), output_type="ndarray"
        )
        if len(pairs):
            wp = np.linalg.norm(points[pairs[:, 0]] - points[pairs[:, 1]], axis=1)
            rows += [pairs[:, 0], pairs[:, 1]]
            cols += [pairs[:, 1], pairs[:, 0]]
            wt += [wp, wp]
    return coo_matrix(
        (np.concatenate(wt), (np.concatenate(rows), np.concatenate(cols))), (n, n)
    ).tocsr()


def compact(points: np.ndarray, tris: np.ndarray):
    """Renumber to the vertices used by ``tris``."""
    used = np.unique(tris)
    remap = -np.ones(len(points), np.int64)
    remap[used] = np.arange(len(used))
    return points[used], remap[tris], used


# ------------------------------------------------------------------------------ centerline


@dataclass
class Centreline:
    points: np.ndarray  # (n, 3) mm, one per ``step`` mm of arc length
    tangents: np.ndarray  # (n, 3) unit, pointing away from the start
    step: float

    @property
    def length(self) -> float:
        return float((len(self.points) - 1) * self.step)

    @property
    def s(self) -> np.ndarray:
        return np.arange(len(self.points)) * self.step


def _resample(poly: np.ndarray, step: float) -> np.ndarray:
    seg = np.linalg.norm(np.diff(poly, axis=0), axis=1)
    arc = np.r_[0.0, np.cumsum(seg)]
    t = np.arange(0.0, arc[-1] + 1e-9, step)
    return np.stack([np.interp(t, arc, poly[:, k]) for k in range(3)], 1)


def _smooth_polyline(poly: np.ndarray, sigma: float) -> np.ndarray:
    if len(poly) < 4 or sigma <= 0:
        return poly
    pad = np.vstack([2 * poly[0] - poly[1:4][::-1], poly, 2 * poly[-1] - poly[-4:-1][::-1]])
    sm = ndi.gaussian_filter1d(pad, sigma, axis=0, mode="nearest")
    return sm[3:-3]


def _project_arc(poly: np.ndarray, pts: np.ndarray, step: float):
    """Arc-length coordinate of the nearest polyline sample (clamped at the ends), and distance."""
    tree = cKDTree(poly)
    d, i = tree.query(pts)
    return i * step, d


class VoxeliserParityError(ValueError):
    """The x and y ray parities of ``voxelize_closed_surface`` disagree (open surface)."""


# The test point of every grid voxel is moved by this fixed vector (fractions of the spacing) so no
# ray meets a vertex or an edge of a mesh whose coordinates lie on the grid; the same point is
# classified along two axes.
_PARITY_NUDGE = np.array([0.3183098862e-6, 0.7071067812e-6, 0.5772156649e-6])


def _axis_parity(points, tris, lo, h, shape, axis, nudge):
    """Parity of the ray crossings below every grid point along ``axis`` (True: inside)."""
    u, v = [i for i in range(3) if i != axis]
    tri = points[tris]
    gu = lo[u] + nudge[u] + h * np.arange(shape[u])
    gv = lo[v] + nudge[v] + h * np.arange(shape[v])
    hits = []
    for t in tri:
        iu = np.flatnonzero((gu >= t[:, u].min()) & (gu <= t[:, u].max()))
        iv = np.flatnonzero((gv >= t[:, v].min()) & (gv <= t[:, v].max()))
        if len(iu) == 0 or len(iv) == 0:
            continue
        uu, vv = np.meshgrid(gu[iu], gv[iv], indexing="ij")
        a, b, c = t
        det = (b[v] - c[v]) * (a[u] - c[u]) + (c[u] - b[u]) * (a[v] - c[v])
        if abs(det) < 1e-14:
            continue
        l1 = ((b[v] - c[v]) * (uu - c[u]) + (c[u] - b[u]) * (vv - c[v])) / det
        l2 = ((c[v] - a[v]) * (uu - c[u]) + (a[u] - c[u]) * (vv - c[v])) / det
        inside = (l1 >= 0) & (l2 >= 0) & (1 - l1 - l2 >= 0)
        if not inside.any():
            continue
        position = (l1 * a[axis] + l2 * b[axis] + (1 - l1 - l2) * c[axis])[inside]
        first = np.clip(
            np.floor((position - lo[axis] - nudge[axis]) / h).astype(np.int64) + 1, 0, shape[axis]
        )
        hits.append((iu[np.nonzero(inside)[0]] * shape[v] + iv[np.nonzero(inside)[1]], first))
    count = np.zeros((shape[u] * shape[v], shape[axis] + 1), np.int64)
    if hits:
        column = np.concatenate([c for c, _ in hits])
        first = np.concatenate([f for _, f in hits])
        count = np.bincount(column * (shape[axis] + 1) + first, minlength=count.size).reshape(
            count.shape
        )
    inside = (np.cumsum(count, axis=1)[:, : shape[axis]] % 2).astype(bool)
    inside = inside.reshape(shape[u], shape[v], shape[axis])
    return np.transpose(inside, np.argsort([u, v, axis]))


def voxelize_closed_surface(points: np.ndarray, tris: np.ndarray, h: float):
    """Boolean mask (spacing ``h`` mm, origin returned) of the inside of a closed surface.

    Voxel centers are ``origin + h * index``. The inside test is a ray-crossing parity along x
    and along y at every center moved by a fixed vector of order 1e-6 h (so a ray never meets a
    vertex or edge of a mesh on the grid), for a closed, consistently triangulated surface. The
    two axes must give the same mask, else ``VoxeliserParityError`` names the number of voxels
    that differ (an open or self-intersecting surface); nothing is chosen silently."""
    points = np.ascontiguousarray(points, dtype=np.float64)
    tris = np.asarray(tris)
    lo = points.min(0) - 2 * h
    shape = tuple(int(n) for n in np.ceil((points.max(0) + 2 * h - lo) / h).astype(int) + 1)
    nudge = _PARITY_NUDGE * h
    along_x = _axis_parity(points, tris, lo, h, shape, 0, nudge)
    along_y = _axis_parity(points, tris, lo, h, shape, 1, nudge)
    differ = int((along_x != along_y).sum())
    if differ:
        raise VoxeliserParityError(
            f"Ray parity along x and y disagrees at {differ} of {along_x.size} voxels; "
            "the surface is not closed or crosses itself"
        )
    return along_x, lo


def centreline_from_mask(
    mask, h, origin, start_point, end_point=None, step=1.0, smooth_mm=4.0, extend_mm=0.0
):
    """Centerline of a tube-like voxel mask: cheapest path (cost 1/(wall distance)^2) from the
    voxel nearest ``start_point`` to the voxel nearest ``end_point`` (default: the far end of the
    mask, found by geodesic distance), smoothed and resampled every ``step`` mm.

    Returns the Centerline and, per point, the inscribed radius (mm)."""
    mask = np.asarray(mask, bool)
    origin = np.asarray(origin, float)
    rad = ndi.distance_transform_edt(mask, sampling=h)
    vox = np.argwhere(mask)
    idx = np.full(mask.shape, -1, np.int64)
    idx[tuple(vox.T)] = np.arange(len(vox))
    cost = 1.0 / (rad[tuple(vox.T)] + 0.5 * h) ** 2
    cost = cost * (rad.max() + 0.5 * h) ** 2 + 0.02  # scale-free, never zero
    rows, cols, w = [], [], []
    for off in _OFFS:
        nb = vox + np.array(off)
        ok = np.all((nb >= 0) & (nb < mask.shape), axis=1)
        j = np.full(len(vox), -1)
        j[ok] = idx[tuple(nb[ok].T)]
        good = np.flatnonzero(j >= 0)
        rows.append(good)
        cols.append(j[good])
        w.append(0.5 * (cost[good] + cost[j[good]]) * np.linalg.norm(off) * h)
    n = len(vox)
    graph = coo_matrix(
        (np.concatenate(w), (np.concatenate(rows), np.concatenate(cols))), (n, n)
    ).tocsr()
    pos = origin + vox * h

    def nearest(p, within_mm=None):
        d = np.linalg.norm(pos - p, axis=1)
        if within_mm is not None:
            near = np.flatnonzero(d <= within_mm)
            return int(near[np.argmax(rad[tuple(vox[near].T)])]) if len(near) else int(np.argmin(d))
        return int(np.argmin(d))

    i0 = nearest(np.asarray(start_point, float), within_mm=3.0)
    if end_point is None:
        # far end: Euclidean-step geodesic distance from the start; the end region is the voxels
        # within 6 mm of the maximum, its widest voxel
        geo = np.full(n, 0.0)
        unit = graph.copy()
        unit.data = np.ones_like(unit.data)
        # edge lengths for the plain geodesic
        rr = np.repeat(np.arange(n), np.diff(graph.indptr))
        unit.data = np.linalg.norm(pos[rr] - pos[graph.indices], axis=1)
        geo = dijkstra(unit, directed=False, indices=i0)
        gmax = geo[np.isfinite(geo)].max()
        end_zone = np.flatnonzero(geo >= gmax - 6.0)
        c_end = pos[end_zone].mean(0)
        sel = end_zone[np.argsort(np.linalg.norm(pos[end_zone] - c_end, axis=1))[:30]]
        i1 = int(sel[np.argmax(rad[tuple(vox[sel].T)])])
    else:
        i1 = nearest(np.asarray(end_point, float), within_mm=3.0)
    _d, pred = dijkstra(graph, directed=False, indices=i0, return_predecessors=True)
    path = [i1]
    while path[-1] != i0:
        nxt = pred[path[-1]]
        if nxt < 0:
            raise RuntimeError("end of the mask is not connected to its start")
        path.append(int(nxt))
    path = np.array(path[::-1])
    poly = pos[path]
    poly = _resample(poly, step)
    poly = _smooth_polyline(poly, smooth_mm / step)
    poly = _resample(poly, step)
    if extend_mm > 0 and len(poly) > 6:
        # the far-end voxel is inside the lumen: continue along the end tangent to the mask end
        t_end = poly[-1] - poly[-6]
        t_end /= np.linalg.norm(t_end)
        ext = []
        for k in range(1, int(extend_mm / (0.5 * step)) + 1):
            p_k = poly[-1] + t_end * 0.5 * step * k
            ix = np.rint((p_k - origin) / h).astype(int)
            if np.any(ix < 0) or np.any(ix >= mask.shape) or not mask[tuple(ix)]:
                break
            ext.append(p_k)
        if ext:
            poly = _resample(np.vstack([poly, np.array(ext)]), step)
    tan = np.gradient(poly, axis=0)
    tan = ndi.gaussian_filter1d(tan, 3.0 / step, axis=0, mode="nearest")
    tan /= np.maximum(np.linalg.norm(tan, axis=1, keepdims=True), 1e-12)
    # inscribed radius along the line
    ri = ndi.map_coordinates(rad, ((poly - origin) / h).T, order=1, mode="nearest")
    return Centreline(poly, tan, step), ri


def refine_centre(points, tris, cl: Centreline, rounds=2, smooth_mm=4.0) -> Centreline:
    """Move each centerline point to the centroid of its perpendicular section of the surface."""
    poly = cl.points.copy()
    tan = cl.tangents
    for _ in range(rounds):
        new = poly.copy()
        for i in range(0, len(poly)):
            loop = section_polygon(points, tris, poly[i], tan[i], reach=45.0)
            if loop is None:
                continue
            c = loop.mean(0)
            if np.linalg.norm(c - poly[i]) < 8.0:
                new[i] = c
        poly = _smooth_polyline(new, smooth_mm / cl.step)
        tan = np.gradient(poly, axis=0)
        tan = ndi.gaussian_filter1d(tan, 3.0 / cl.step, axis=0, mode="nearest")
        tan /= np.maximum(np.linalg.norm(tan, axis=1, keepdims=True), 1e-12)
    poly = _resample(poly, cl.step)
    tan = np.gradient(poly, axis=0)
    tan = ndi.gaussian_filter1d(tan, 3.0 / cl.step, axis=0, mode="nearest")
    tan /= np.maximum(np.linalg.norm(tan, axis=1, keepdims=True), 1e-12)
    return Centreline(poly, tan, cl.step)


_OFFS = [
    (i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1) if (i, j, k) > (0, 0, 0)
]


# ------------------------------------------------------------------------------ sections


def section_polygon(points, tris, centre, normal, reach):
    """Closed section loop (ordered 3D points) of the surface with the plane nearest ``centre``.

    ``reach``: only triangles with a vertex within this distance of ``centre`` are cut."""
    d = (points - centre) @ normal
    tv = d[tris]
    cross = (tv.min(1) < 0) & (tv.max(1) >= 0)
    near = np.linalg.norm(points[tris[:, 0]] - centre, axis=1) < reach
    cand = np.flatnonzero(cross & near)
    if len(cand) == 0:
        return None
    adj: dict = {}
    pos = {}
    for t in cand:
        tri = tris[t]
        keys = []
        for i in range(3):
            a, b = int(tri[i]), int(tri[(i + 1) % 3])
            if (d[a] < 0) != (d[b] < 0):
                key = (a, b) if a < b else (b, a)
                if key not in pos:
                    ta = d[key[0]] / (d[key[0]] - d[key[1]])
                    pos[key] = points[key[0]] + ta * (points[key[1]] - points[key[0]])
                keys.append(key)
        if len(keys) == 2:
            adj.setdefault(keys[0], []).append(keys[1])
            adj.setdefault(keys[1], []).append(keys[0])
    loops = []
    seen: set = set()
    for k0 in adj:
        if k0 in seen:
            continue
        loop = [k0]
        seen.add(k0)
        prev, cur = None, k0
        while True:
            nxt = [k for k in adj[cur] if k != prev and k not in seen]
            if not nxt:
                break
            prev, cur = cur, nxt[0]
            seen.add(cur)
            loop.append(cur)
        closed = k0 in adj[cur] and len(loop) > 2
        loops.append((closed, loop))
    best = None
    for closed, loop in loops:
        if not closed:
            continue
        p = np.array([pos[k] for k in loop])
        dist = np.linalg.norm(p.mean(0) - centre)
        if best is None or dist < best[0]:
            best = (dist, p)
    return None if best is None else best[1]


def polygon_metrics(poly: np.ndarray, normal: np.ndarray) -> dict:
    """Area, equivalent diameter and Feret extremes of a planar loop."""
    c = poly.mean(0)
    u = np.cross(normal, [1.0, 0.0, 0.0])
    if np.linalg.norm(u) < 1e-3:
        u = np.cross(normal, [0.0, 1.0, 0.0])
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)
    xy = np.stack([(poly - c) @ u, (poly - c) @ v], 1)
    x, y = xy[:, 0], xy[:, 1]
    area = 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    ang = np.linspace(0, np.pi, 90, endpoint=False)
    proj = xy @ np.stack([np.cos(ang), np.sin(ang)])
    width = proj.max(0) - proj.min(0)
    return {
        "area_mm2": float(area),
        "d_eq_mm": float(2 * np.sqrt(area / np.pi)),
        "d_max_mm": float(width.max()),
        "d_min_mm": float(width.min()),
        "centre": c.tolist(),
    }


def lumen_profile(points, tris, cl: Centreline, every_mm=1.0, s_range=None) -> list[dict]:
    """Section metrics along the centerline every ``every_mm`` (one record per section)."""
    rows = []
    k = max(1, round(every_mm / cl.step))
    lo, hi = (0.0, cl.length) if s_range is None else s_range
    for i in range(0, len(cl.points), k):
        s = i * cl.step
        if s < lo or s > hi:
            continue
        c, t = cl.points[i], cl.tangents[i]
        # reach: generous so that sinuses and tilted sections are whole
        loop = section_polygon(points, tris, c, t, reach=45.0)
        if loop is None:
            continue
        m = polygon_metrics(loop, t)
        # a loop that does not enclose the centerline point is a neighboring structure
        if np.linalg.norm(np.array(m["centre"]) - c) > 0.7 * m["d_eq_mm"] + 3.0:
            continue
        m["s_mm"] = float(s)
        rows.append(m)
    return rows


def characteristic_diameters(rows: list[dict]) -> dict:
    """Annulus, sinus, sinotubular junction and ascending diameters of a profile (area-equivalent).

    Annulus: median over the first 3 mm above the orifice plane; sinus: maximum within 5-30 mm;
    STJ: minimum between the sinus peak and 45 mm; ascending: median over 40-60 mm (or the
    mean of the last 15 mm of a shorter profile)."""
    if not rows:
        return {}
    s = np.array([r["s_mm"] for r in rows])
    d = np.array([r["d_eq_mm"] for r in rows])
    dmax = np.array([r["d_max_mm"] for r in rows])
    out: dict = {"length_profiled_mm": float(s.max())}

    def sel(a, b):
        m = (s >= a) & (s <= b)
        return m if m.any() else None

    m = sel(0.0, 3.0)
    if m is not None:
        out["annulus_d_eq_mm"] = float(np.median(d[m]))
    m = sel(5.0, 30.0)
    if m is not None:
        i = np.flatnonzero(m)[np.argmax(d[m])]
        out["sinus_d_eq_mm"] = float(d[i])
        out["sinus_d_feret_max_mm"] = float(dmax[m].max())
        out["sinus_s_mm"] = float(s[i])
        m2 = (s >= s[i]) & (s <= 45.0)
        if m2.any():
            j = np.flatnonzero(m2)[np.argmin(d[m2])]
            out["stj_d_eq_mm"] = float(d[j])
            out["stj_s_mm"] = float(s[j])
            out["sinus_to_stj_ratio"] = float(d[i] / d[j])
    m = sel(40.0, 60.0)
    if m is not None:
        out["ascending_d_eq_mm"] = float(np.median(d[m]))
    elif s.max() > 20:
        m = s >= s.max() - 15.0
        out["ascending_d_eq_mm"] = float(np.median(d[m]))
        out["ascending_note"] = "last 15 mm of a profile shorter than 40 mm"
    out["d_eq_max_mm"] = float(d.max())
    return out


# ------------------------------------------------------------------------------ meshes


def mesh_lumen(mesh: dict, ids=(173, 175, 176)):
    """Lumen of the aorta of a mesh dict/npz (nodes in metres): dict with ``points`` (mm), ``wall``
    (triangles of 175), ``closed`` (wall + disk 173 + outlet 176), ``start`` / ``end`` (rim
    vertices shared with 173 / 176, in the numbering of ``points``)."""
    nodes = np.asarray(mesh["nodes"]) * 1000.0
    tri = np.asarray(mesh["triangles"])
    sid = np.asarray(mesh["surface_ids"])
    closed = np.vstack([tri[sid == i] for i in ids])
    pts, ct, used = compact(nodes, closed)
    remap = -np.ones(len(nodes), np.int64)
    remap[used] = np.arange(len(used))
    wall = remap[tri[sid == ids[1]]]
    start = np.intersect1d(wall, remap[np.unique(tri[sid == ids[0]])])
    end = np.intersect1d(wall, remap[np.unique(tri[sid == ids[2]])])
    return {"points": pts, "wall": wall, "closed": ct, "start": start, "end": end}


def lumen_centreline(lumen: dict, h=0.8, refine=True):
    """Centerline of a ``mesh_lumen`` from the voxelised closed lumen, start at the rim centroid
    and end at the outlet centroid; returns it with the inscribed radius."""
    mask, lo = voxelize_closed_surface(lumen["points"], lumen["closed"], h)
    p0 = lumen["points"][lumen["start"]].mean(0)
    p1 = lumen["points"][lumen["end"]].mean(0)
    cl, rad = centreline_from_mask(mask, h, lo, p0, p1)
    if refine:
        cl = refine_centre(lumen["points"], lumen["wall"], cl)
    return cl, rad


def wall_thickness_profile(
    mesh: dict, cl: Centreline, label=40, lumen_ids=(173, 175, 176), bin_mm=5.0
):
    """Wall thickness of the cells of ``label`` along ``cl``: distance of their outer boundary
    nodes (boundary faces not on the lumen surfaces) to the lumen wall surface (175).

    Returns records per ``bin_mm`` of arc length: median, 5th and 95th percentile, node count."""
    nodes = np.asarray(mesh["nodes"]) * 1000.0
    cells = np.asarray(mesh["cells"])
    labels = np.asarray(mesh["labels"])
    tri = np.asarray(mesh["triangles"])
    sid = np.asarray(mesh["surface_ids"])
    base = np.int64(len(nodes))
    local = ([1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1])

    def keys(c):
        f = np.sort(np.concatenate([c[:, i] for i in local]), axis=1)
        return (f[:, 0] * base + f[:, 1]) * base + f[:, 2], f

    k_sel, f_sel = keys(cells[labels == label])
    u, cnt = np.unique(k_sel, return_counts=True)
    once = u[cnt == 1]  # a face of exactly one cell of the label: its outer boundary
    outer = f_sel[np.isin(k_sel, once)]
    lumen_keys = set()
    for i in lumen_ids:
        t = np.sort(tri[sid == i], axis=1)
        lumen_keys.update(((t[:, 0] * base + t[:, 1]) * base + t[:, 2]).tolist())
    ko = (outer[:, 0] * base + outer[:, 1]) * base + outer[:, 2]
    keep = np.array([k not in lumen_keys for k in ko.tolist()])
    onodes = np.unique(outer[keep])
    pts = nodes[onodes]
    wall = tri[sid == lumen_ids[1]]
    a, b, c = (nodes[wall[:, i]] for i in range(3))
    dense = np.vstack([a, (a + b) / 2, (b + c) / 2, (a + c) / 2, (a + b + c) / 3])
    tree = cKDTree(dense)
    dist, _ = tree.query(pts)
    other = tri[sid == 178]  # the pulmonary root shares label 40: keep nodes nearer to the aorta
    if len(other):
        a2, b2, c2 = (nodes[other[:, i]] for i in range(3))
        d2 = np.vstack([a2, (a2 + b2) / 2, (b2 + c2) / 2, (a2 + c2) / 2, (a2 + b2 + c2) / 3])
        dist_other, _ = cKDTree(d2).query(pts)
        dist = np.where(dist <= dist_other, dist, np.inf)
    s_arc, dcl = _project_arc(cl.points, pts, cl.step)
    near = dcl < 45.0  # outer nodes of the label that belong to the vessel, not to other tissue
    # the aorta's own outer nodes lie within wall thickness of its lumen; others (abutting)
    # nodes are kept as they are on this label's boundary
    rows = []
    for b0 in np.arange(0.0, cl.length, bin_mm):
        m = near & (s_arc >= b0) & (s_arc < b0 + bin_mm) & (dist < 15.0)
        if m.sum() < 5:
            continue
        v = dist[m]
        rows.append(
            {
                "s_mm": float(b0 + bin_mm / 2),
                "n": int(m.sum()),
                "median_mm": float(np.median(v)),
                "p5_mm": float(np.percentile(v, 5)),
                "p95_mm": float(np.percentile(v, 95)),
            }
        )
    return rows


# ------------------------------------------------------------------------------ label volumes


def mask_surface(mask: np.ndarray, spacing, origin, sigma_voxels=0.8):
    """Smoothed iso-surface of a binary mask (mm). The mask is padded by one voxel so that a mask
    touching the array border is closed there."""
    from .tetmesh import contour

    sp = np.asarray(spacing, float)
    if np.allclose(sp, sp[0]):
        h = float(sp[0])
    else:
        raise ValueError("isotropic grid expected (resample first)")
    pm = np.pad(mask, 2)
    inside = ndi.distance_transform_edt(pm, sampling=h)
    outside = ndi.distance_transform_edt(~pm, sampling=h)
    f = np.where(pm, -(inside - 0.5 * h), outside - 0.5 * h).astype(np.float32)
    if sigma_voxels > 0:
        f = ndi.gaussian_filter(f, sigma_voxels)
    pts, tri = contour(f, h, np.asarray(origin, float) - 2 * h)
    return pts, tri


def cut_mask_by_plane(mask, spacing, origin, centre, normal, seed_radius_mm=25.0):
    """Part of ``mask`` on the +normal side of the plane through ``centre``, restricted to the
    connected component that contains the voxels next to the plane within ``seed_radius_mm``."""
    idx = np.argwhere(mask)
    pos = origin + idx * spacing
    s = (pos - centre) @ normal
    keep = np.zeros(mask.shape, bool)
    sel = s >= 0.0
    keep[tuple(idx[sel].T)] = True
    lab, n = ndi.label(keep, structure=np.ones((3, 3, 3)))
    if n == 0:
        return keep
    near = sel & (s < 4.0) & (np.linalg.norm(pos - centre, axis=1) < seed_radius_mm)
    ids = np.unique(lab[tuple(idx[near].T)]) if near.any() else np.array([], int)
    ids = ids[ids > 0]
    if len(ids) == 0:
        return np.zeros(mask.shape, bool)
    sizes = np.bincount(lab.ravel())
    best = ids[np.argmax(sizes[ids])]
    return lab == best


def border_clearance(points, lo, hi):
    """Distance (mm) of each point to the nearest face of the box [lo, hi] (negative outside)."""
    return np.minimum(points - lo, hi - points).min(axis=1)


FACE_NAMES = ("left", "right", "posterior", "anterior", "inferior", "superior")


def _face_index(p, lo, hi) -> int:
    """Index into FACE_NAMES (x-, x+, y-, y+, z-, z+) of the box face nearest to ``p``."""
    d = np.empty(6)
    for a in range(3):
        d[2 * a] = p[a] - lo[a]
        d[2 * a + 1] = hi[a] - p[a]
    return int(np.argmin(d))


def disk_clearance_length(cl: Centreline, radius, lo, hi, margin_mm=5.0) -> float:
    """Arc length up to which the whole perpendicular section disk (center on the centerline,
    ``radius`` per point) stays ``margin_mm`` inside the box [lo, hi]: the longest planar cut
    perpendicular to the axis that is fully inside the field of view."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    sin = np.sqrt(np.clip(1.0 - cl.tangents**2, 0.0, 1.0))  # extent of the disk along each axis
    reach = np.asarray(radius)[:, None] * sin
    ok = np.all(
        (cl.points - reach >= lo + margin_mm) & (cl.points + reach <= hi - margin_mm), axis=1
    )
    bad = np.flatnonzero(~ok)
    first = int(bad[0]) if len(bad) else len(ok)
    return float(max(first - 1, 0) * cl.step)


def fov_extent(cl: Centreline, lo, hi, margin_mm=5.0) -> dict:
    """Length of the centerline from its start to the first point closer than ``margin_mm`` to
    the box [lo, hi], plus the arch statistics (z is the superior axis of the RAS grid)."""
    clr = border_clearance(cl.points, np.asarray(lo, float), np.asarray(hi, float))
    bad = np.flatnonzero(clr < margin_mm)
    first = int(bad[0]) if len(bad) else len(cl.points)
    z = cl.points[:, 2]
    i_pk = int(np.argmax(z))
    after = z[i_pk:]
    drop = float(z[i_pk] - after.min()) if len(after) else 0.0
    # centerline overall
    return {
        "length_total_mm": cl.length,
        "length_to_margin_mm": float(max(first - 1, 0) * cl.step),
        "touches_border_at_end": bool(clr[-1] < 1.5 * cl.step),
        "z_peak_mm": float(z[i_pk]),
        "z_start_mm": float(z[0]),
        "rise_to_peak_mm": float(z[i_pk] - z[0]),
        "arc_to_peak_mm": float(i_pk * cl.step),
        "descent_after_peak_mm": drop,
        "length_after_peak_mm": float(cl.length - i_pk * cl.step),
        "end_clearance_mm": float(clr[-1]),
        "end_face": FACE_NAMES[
            _face_index(cl.points[-1], np.asarray(lo, float), np.asarray(hi, float))
        ],
    }


# --------------------------------------------------------------- label volumes, per case


def _crop_resample(vol_data, spacing, origin, aorta, lv, h, pad_mm=10.0):
    """Crop to the aorta and LV masks (+ pad) and resample both to an ``h`` mm grid.

    Returns boolean masks on the new grid and its origin (world mm)."""
    from .labels import Canon, LabelVolume, resample_isotropic

    both = aorta | lv
    idx = np.argwhere(both)
    pad = np.ceil(pad_mm / spacing).astype(int)
    lo = np.maximum(idx.min(0) - pad, 0)
    hi = np.minimum(idx.max(0) + 1 + pad, both.shape)
    sl = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi, strict=True))
    data = np.zeros(both[sl].shape, np.uint8)
    data[lv[sl]] = int(Canon.LV)
    data[aorta[sl]] = int(Canon.AORTA)
    sub = LabelVolume(data, np.asarray(spacing, float), np.asarray(origin, float) + lo * spacing)
    res = resample_isotropic(sub, h)
    return res.data == int(Canon.AORTA), res.data == int(Canon.LV), res.origin


def analyse_label_aorta(
    aorta, lv, spacing, origin, shape, h=0.7, margin_mm=5.0, profile_to_mm=90.0, source="label"
):
    """Aorta of a label volume: orifice, centerline, lumen profile and field-of-view extent.

    ``aorta`` / ``lv`` are boolean arrays on the native RAS grid (``spacing``, ``origin``,
    ``shape`` in mm / voxels). Distances along the centerline start at the plane of the aortic
    orifice (fitted from the contact of the LV and aortic blood), in mm."""
    spacing = np.asarray(spacing, float)
    origin = np.asarray(origin, float)
    a, v, o_w = _crop_resample(None, spacing, origin, aorta, lv, h)
    # the component that touches the LV is the aortic root's; others (a separate descending aorta)
    # are recorded. Holes closed.
    from . import walls as W

    lab, n = ndi.label(a, structure=np.ones((3, 3, 3)))
    comps = []
    lv_near = ndi.binary_dilation(v, iterations=2)
    for k in range(1, n + 1):
        m = lab == k
        idx = np.argwhere(m)
        comps.append(
            {
                "ml": float(m.sum() * h**3 * 1e-3),
                "lv_contact_voxels": int((m & lv_near).sum()),
                "z_range_world_mm": [
                    float(o_w[2] + idx[:, 2].min() * h),
                    float(o_w[2] + idx[:, 2].max() * h),
                ],
            }
        )
    k_root = int(np.argmax([c["lv_contact_voxels"] for c in comps])) + 1 if n else 0
    if n and comps[k_root - 1]["lv_contact_voxels"] == 0:
        k_root = int(np.argmax([c["ml"] for c in comps])) + 1
    a = ndi.binary_fill_holes(lab == k_root) if n else a
    blood = np.zeros(a.shape, np.uint8)
    blood[v] = W.CH_LV
    blood[a] = W.CH_AO
    # as in the wall synthesis: one-voxel slits inside a pool are blood, then the orifice is fitted
    struct = ndi.generate_binary_structure(3, 1)
    for ch in (W.CH_LV, W.CH_AO):
        closed = ndi.binary_closing(blood == ch, structure=struct, iterations=2)
        blood[closed & (blood == 0)] = ch
    rec: dict = {
        "source": source,
        "h_mm": h,
        "aorta_ml": float(a.sum() * h**3 * 1e-3),
        "n_components": n,
        "components": comps,
        "root_component": k_root,
    }
    o = W.fit_orifice("aortic", blood, h)
    if o is None:
        rec["error"] = "no contact between LV and aortic blood"
        return rec, None
    rec["orifice"] = {
        "centre_world_mm": (o.centre + o_w).tolist(),
        "normal": o.normal.tolist(),
        "equivalent_radius_mm": float(np.sqrt(o.area_mm2 / np.pi)),
    }
    cut = cut_mask_by_plane(a, np.full(3, h), np.zeros(3), o.centre, o.normal)
    if cut.sum() < 200:
        rec["error"] = "aorta above the orifice plane is empty"
        return rec, None
    # the centerline starts 1 mm inside the aorta on the orifice normal
    cl, rad = centreline_from_mask(cut, h, np.zeros(3), o.centre + 1.0 * o.normal, extend_mm=30.0)
    pts, tri = mask_surface(cut, np.full(3, h), np.zeros(3))
    cl = refine_centre(pts, tri, cl)
    lo = origin - o_w
    hi = origin + (np.asarray(shape) - 1) * spacing - o_w
    ext = fov_extent(cl, lo, hi, margin_mm)
    ext["z_start_world_mm"] = float(cl.points[0, 2] + o_w[2])
    ext["z_peak_world_mm"] = float(ext["z_peak_mm"] + o_w[2])
    ext["fov_z_extent_mm"] = float(hi[2] - lo[2])
    rec["extent"] = ext
    rows = lumen_profile(pts, tri, cl, every_mm=1.0, s_range=(0.0, min(profile_to_mm, cl.length)))
    rec["profile"] = rows
    if rows:
        radius = np.interp(cl.s, [r["s_mm"] for r in rows], [0.5 * r["d_eq_mm"] for r in rows])
        ext["length_disk_to_margin_mm"] = disk_clearance_length(cl, radius, lo, hi, margin_mm)
        # sections beyond the last whole disc meet the scan border: the mask cap distorts them
        rec["profile_all_sections"] = rows
        rows = [r for r in rows if r["s_mm"] <= ext["length_disk_to_margin_mm"] + 2.0]
        rec["profile"] = rows
    rec["characteristic"] = characteristic_diameters(rows)
    rec["grid_origin_world_mm"] = o_w.tolist()
    return rec, {
        "mask": cut,
        "centreline": cl,
        "surface": (pts, tri),
        "origin": o_w,
        "inscribed": rad,
    }
