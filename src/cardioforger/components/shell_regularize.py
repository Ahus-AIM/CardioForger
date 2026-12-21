"""Topology and triangle-quality regularization of shell-valve template meshes.

The structured (s, t) grids of ``valve_templates`` collapse at the commissure
posts and band ends: whole grid columns land on the same point. Those copies are
separate vertices, so every triangle next to the post sees an artificial mesh
boundary (excluded from bending, weak free-boundary modes; see the native fold
diagnosis of), and the compressed rows next to them are needle
triangles that bound the explicit membrane step.

``weld_coincident`` merges vertices that coincide in both the stress-free
reference and the start configuration, within one leaflet only (neighboring
leaflets keep their own vertices).

``remesh_uniform`` rebuilds each (welded) leaflet with near-uniform triangles
from a finer sampling of the same template: the leaflet is flattened conformally
(least-squares conformal map), its boundary is resampled at the target spacing
between feature vertices (attachment/free-edge corners, chord attachments,
sharp turns), the interior by a greedy Poisson-disk selection, and the points are
Delaunay-triangulated in the flat chart, then improved by flips of nearly
coplanar pairs. Every output vertex *is* a vertex of the fine template, so it
lies exactly on the template surface in both the reference and the start
configuration and carries the template's own thickness scale and fixed flag;
chord vertices, anchors and rest lengths are the original ones.
"""

import heapq
import math
from dataclasses import replace

import numpy as np


def _normals(x, tri):
    n = np.cross(x[tri[:, 1]] - x[tri[:, 0]], x[tri[:, 2]] - x[tri[:, 0]])
    return n


def _min_angle(x, tri):
    """Smallest interior angle (radians) of each triangle."""
    a, b, c = (x[tri[:, k]] for k in range(3))
    out = np.full(len(tri), np.pi)
    for p, q, r in ((a, b, c), (b, c, a), (c, a, b)):
        u, w = q - p, r - p
        cos = np.einsum("ij,ij->i", u, w) / np.maximum(
            np.linalg.norm(u, axis=1) * np.linalg.norm(w, axis=1), 1e-300
        )
        out = np.minimum(out, np.arccos(np.clip(cos, -1, 1)))
    return out


def _configurations(mesh):
    start = mesh.vertices if mesh.start_vertices is None else mesh.start_vertices
    return (np.asarray(mesh.vertices, float), np.asarray(start, float))


def _compact(mesh, triangles, keep_vertex_of, weights=None):
    """Renumber to the vertices still used; ``keep_vertex_of`` maps old -> representative."""
    used = np.zeros(len(mesh.vertices), bool)
    used[triangles.ravel()] = True
    if len(mesh.chords):
        used[keep_vertex_of[mesh.chords[:, 0]]] = True
    index = -np.ones(len(mesh.vertices), np.int64)
    index[used] = np.arange(used.sum())
    scale = mesh.thickness_scale
    if scale is not None and weights is not None:
        scale = weights
    chords = mesh.chords.copy()
    if len(chords):
        chords[:, 0] = index[keep_vertex_of[chords[:, 0]]]
    return replace(
        mesh,
        vertices=np.asarray(mesh.vertices)[used],
        triangles=index[triangles],
        fixed=np.asarray(mesh.fixed)[used],
        chords=chords,
        thickness_scale=None if scale is None else np.asarray(scale)[used],
        start_vertices=None
        if mesh.start_vertices is None
        else np.asarray(mesh.start_vertices)[used],
    )


def weld_coincident(mesh, tol_m=1e-9):
    """Merge reference- and start-coincident vertices within each leaflet."""
    from scipy.spatial import cKDTree

    ref, start = _configurations(mesh)
    tri = np.asarray(mesh.triangles)
    leaflet_of_vertex = np.full(len(ref), -1)
    leaflet_of_vertex[tri.ravel()] = np.repeat(mesh.leaflet_of_triangle, 3)
    parent = np.arange(len(ref))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in cKDTree(ref).query_pairs(tol_m):
        if (
            leaflet_of_vertex[i] == leaflet_of_vertex[j]
            and leaflet_of_vertex[i] >= 0
            and np.linalg.norm(start[i] - start[j]) <= tol_m
        ):
            a, b = find(i), find(j)
            if a != b:
                parent[max(a, b)] = min(a, b)
    rep = np.array([find(i) for i in range(len(ref))])
    merged = int((rep != np.arange(len(ref))).sum())
    fixed = np.asarray(mesh.fixed).copy()
    np.logical_or.at(fixed, rep, np.asarray(mesh.fixed))
    scale = mesh.thickness_scale
    scale_change = 0.0
    if scale is not None:
        scale = np.asarray(scale, float)
        total = np.bincount(rep, weights=scale, minlength=len(ref))
        count = np.bincount(rep, minlength=len(ref))
        mean = np.where(count > 0, total / np.maximum(count, 1), scale)
        scale_change = float(np.abs(mean[rep] - scale).max()) if len(scale) else 0.0
        scale = mean
    new_tri = rep[tri]
    good = (
        (new_tri[:, 0] != new_tri[:, 1])
        & (new_tri[:, 1] != new_tri[:, 2])
        & (new_tri[:, 0] != new_tri[:, 2])
    )
    welded = replace(mesh, fixed=fixed, leaflet_of_triangle=mesh.leaflet_of_triangle[good])
    welded = _compact(welded, new_tri[good], rep, weights=scale)
    report = {
        "welded_vertices": merged,
        "dropped_triangles": int((~good).sum()),
        "max_thickness_scale_change": scale_change,
        "tolerance_m": tol_m,
    }
    return welded, report


class _Topology:
    def __init__(self, tri):
        self.tri = [tuple(t) for t in tri]
        self.alive = [True] * len(self.tri)
        self.vertex_tris = {}
        for k, t in enumerate(self.tri):
            for v in t:
                self.vertex_tris.setdefault(v, set()).add(k)

    def edge_tris(self, a, b):
        return [k for k in self.vertex_tris.get(a, ()) if b in self.tri[k]]

    def neighbours(self, v):
        out = set()
        for k in self.vertex_tris.get(v, ()):
            out.update(self.tri[k])
        out.discard(v)
        return out

    def edges(self):
        seen = set()
        for k, t in enumerate(self.tri):
            if not self.alive[k]:
                continue
            for i in range(3):
                a, b = t[i], t[(i + 1) % 3]
                key = (min(a, b), max(a, b))
                if key not in seen:
                    seen.add(key)
                    yield key

    def replace_tri(self, k, new):
        for v in self.tri[k]:
            self.vertex_tris[v].discard(k)
        self.tri[k] = tuple(new)
        for v in new:
            self.vertex_tris.setdefault(v, set()).add(k)

    def kill(self, k):
        for v in self.tri[k]:
            self.vertex_tris[v].discard(k)
        self.alive[k] = False

    def array(self):
        return np.array([t for t, ok in zip(self.tri, self.alive, strict=True) if ok], np.int64)


def flip_edges(mesh, *, max_dihedral_deg=20.0, min_gain_deg=1.0, max_passes=50):
    """Flip interior edges of nearly coplanar pairs when that raises their smallest angle."""
    configs = _configurations(mesh)
    topo = _Topology(np.asarray(mesh.triangles))
    cos_limit = math.cos(math.radians(max_dihedral_deg))
    gain = math.radians(min_gain_deg)
    flips = 0
    for _ in range(max_passes):
        changed = False
        for a, b in list(topo.edges()):
            shared = topo.edge_tris(a, b)
            if len(shared) != 2:
                continue
            t0, t1 = (topo.tri[k] for k in shared)
            c = next(v for v in t0 if v not in (a, b))
            d = next(v for v in t1 if v not in (a, b))
            if c == d or topo.edge_tris(c, d):
                continue
            # Keep each triangle's winding: in t0 = (a, b, c) up to rotation.
            i = t0.index(a)
            ordered = t0[i:] + t0[:i]
            if ordered[1] != b:
                a, b = b, a
                i = t0.index(a)
                ordered = t0[i:] + t0[:i]
            new = [(a, d, c), (d, b, c)]
            old = [t0, t1]
            ok = True
            improve = math.inf
            for x in configs:
                n_old = _normals(x, np.asarray(old))
                n_old /= np.linalg.norm(n_old, axis=1, keepdims=True)
                if float(n_old[0] @ n_old[1]) < cos_limit:
                    ok = False
                    break
                n_new = _normals(x, np.asarray(new))
                norm = np.linalg.norm(n_new, axis=1)
                if (norm <= 0).any():
                    ok = False
                    break
                n_new /= norm[:, None]
                if (n_new @ n_old.mean(0) <= 0).any() or float(n_new[0] @ n_new[1]) < cos_limit:
                    ok = False
                    break
                improve = min(
                    improve,
                    _min_angle(x, np.asarray(new)).min() - _min_angle(x, np.asarray(old)).min(),
                )
            if not ok or improve < gain:
                continue
            topo.replace_tri(shared[0], new[0])
            topo.replace_tri(shared[1], new[1])
            flips += 1
            changed = True
        if not changed:
            break
    tri = topo.array()
    return replace(mesh, triangles=tri), {"flipped_edges": flips}


def _boundary_loop(tri):
    """Ordered boundary vertex loop of a disk-topology triangle set (follows orientation)."""
    directed = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    key = np.sort(directed, 1)
    _, inverse, counts = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    boundary = directed[counts[inverse.ravel()] == 1]
    nxt = {int(a): int(b) for a, b in boundary}
    if len(nxt) != len(boundary):
        raise ValueError("Leaflet boundary is not a simple loop")
    loop = [int(boundary[0, 0])]
    while True:
        v = nxt[loop[-1]]
        if v == loop[0]:
            break
        loop.append(v)
        if len(loop) > len(boundary):
            raise ValueError("Leaflet boundary is not a simple loop")
    if len(loop) != len(boundary):
        raise ValueError("Leaflet has more than one boundary loop")
    return np.array(loop)


def lscm(vertices, tri, pins):
    """Least-squares conformal map (Levy et al. 2002) of a disk with two pinned vertices."""
    from scipy import sparse
    from scipy.sparse.linalg import spsolve

    x = np.asarray(vertices, float)
    n = len(x)
    p0, p1, p2 = (x[tri[:, k]] for k in range(3))
    e1 = p1 - p0
    normal = np.cross(e1, p2 - p0)
    area2 = np.linalg.norm(normal, axis=1)
    u = e1 / np.linalg.norm(e1, axis=1, keepdims=True)
    w = np.cross(normal / area2[:, None], u)
    local = [np.zeros((len(tri), 2)), np.c_[np.einsum("ij,ij->i", e1, u), np.zeros(len(tri))]]
    d2 = p2 - p0
    local.append(np.c_[np.einsum("ij,ij->i", d2, u), np.einsum("ij,ij->i", d2, w)])
    rows, cols, real, imag = [], [], [], []
    scale = 1 / np.sqrt(area2)
    for j in range(3):
        k, m = (j + 1) % 3, (j + 2) % 3
        wr = (local[m][:, 0] - local[k][:, 0]) * scale
        wi = (local[m][:, 1] - local[k][:, 1]) * scale
        rows.append(np.arange(len(tri)))
        cols.append(tri[:, j])
        real.append(wr)
        imag.append(wi)
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    real, imag = np.concatenate(real), np.concatenate(imag)
    m1 = sparse.csr_matrix((real, (rows, cols)), shape=(len(tri), n))
    m2 = sparse.csr_matrix((imag, (rows, cols)), shape=(len(tri), n))
    system = sparse.bmat([[m1, -m2], [m2, m1]]).tocsc()
    pinned = np.zeros(2 * n, bool)
    values = np.zeros(2 * n)
    pins = list(pins)
    target = np.array([[0.0, 0.0], [np.linalg.norm(x[pins[1]] - x[pins[0]]), 0.0]])
    for i, (a, b) in zip(pins, target, strict=True):
        pinned[[i, n + i]] = True
        values[i], values[n + i] = a, b
    free = ~pinned
    a_free = system[:, free]
    rhs = -system[:, pinned] @ values[pinned]
    solution = values.copy()
    solution[free] = spsolve((a_free.T @ a_free).tocsc(), a_free.T @ rhs)
    return np.c_[solution[:n], solution[n:]]


def _point_in_polygon(points, polygon):
    x, y = points[:, 0][:, None], points[:, 1][:, None]
    x0, y0 = polygon[:, 0][None], polygon[:, 1][None]
    x1, y1 = np.roll(polygon[:, 0], -1)[None], np.roll(polygon[:, 1], -1)[None]
    crosses = ((y0 > y) != (y1 > y)) & (
        x < (x1 - x0) * (y - y0) / np.where(y1 != y0, y1 - y0, 1e-300) + x0
    )
    return crosses.sum(1) % 2 == 1


def _resample_boundary(loop, x, features, spacing, tethered=()):
    """Boundary vertices: all features plus evenly spaced loop vertices between them.

    No vertex is inserted between two consecutive ``tethered`` (chord) vertices, so
    the free edge keeps exactly the template's chord density: an added untethered
    free-edge vertex would be a new, unsupported degree of freedom.
    """
    feature_positions = [k for k, v in enumerate(loop) if v in features]
    if not feature_positions:
        feature_positions = [0]
    keep = []
    count = len(loop)
    for a, start in enumerate(feature_positions):
        stop = feature_positions[(a + 1) % len(feature_positions)]
        span = (stop - start) % count or count
        idx = [(start + k) % count for k in range(span + 1)]
        seg = np.linalg.norm(np.diff(x[loop[idx]], axis=0), axis=1)
        arc = np.r_[0.0, np.cumsum(seg)]
        pieces = max(1, round(arc[-1] / spacing))
        if loop[start] in tethered and loop[stop] in tethered:
            pieces = 1
        keep.append(loop[start])
        for q in range(1, pieces):
            k = int(np.argmin(np.abs(arc - arc[-1] * q / pieces)))
            if 0 < k < span:
                keep.append(loop[idx[k]])
    out = []
    for v in keep:
        if not out or out[-1] != v:
            out.append(v)
    return np.array(out)


# A free-edge (boundary) vertex turning by more than this many degrees becomes a feature vertex.
TURN_FEATURE_DEG = 35.0

# Greedy Poisson-disk radius relative to the target edge: the resulting median edge
# of a Delaunay triangulation is about 1.25-1.3 times the disk radius.
POISSON_FRACTION = 0.8


def remesh_uniform(
    fine, edge_m, *, keep_vertices=(), turn_deg=TURN_FEATURE_DEG, seed=0, tethered_vertices=None
):
    """Near-uniform re-triangulation of every leaflet of a welded fine template mesh.

    ``tethered_vertices`` (default: ``keep_vertices``) are the kept boundary vertices
    between which no vertex is inserted (dense MV free-edge chords); sparse chord bundles
    pass ``()`` so the free edge between them is resampled at ``edge_m``.
    """
    tethered = keep_vertices if tethered_vertices is None else tethered_vertices
    from scipy.spatial import Delaunay

    ref, _start = _configurations(fine)
    fixed = np.asarray(fine.fixed, bool)
    keep_vertices = set(int(v) for v in keep_vertices)
    rng = np.random.default_rng(seed)
    out_tri, out_leaflet = [], []
    report = {"leaflets": {}}
    for leaflet in np.unique(fine.leaflet_of_triangle):
        tri = np.asarray(fine.triangles)[fine.leaflet_of_triangle == leaflet]
        loop = _boundary_loop(tri)
        # Feature vertices: attachment corners next to the free edge, chords, and the
        # sharpest boundary turns (one per half target spacing).
        features = set(int(v) for v in loop if v in keep_vertices)
        turns = []
        for k, v in enumerate(loop):
            prev, nxt = loop[k - 1], loop[(k + 1) % len(loop)]
            if fixed[v] and (not fixed[nxt] or not fixed[prev]):
                features.add(int(v))
            a, b = ref[v] - ref[prev], ref[nxt] - ref[v]
            na, nb = np.linalg.norm(a), np.linalg.norm(b)
            if na > 0 and nb > 0:
                cos = np.dot(a, b) / (na * nb)
                if cos < math.cos(math.radians(turn_deg)):
                    turns.append((cos, int(v)))
        for _, v in sorted(turns):
            if all(np.linalg.norm(ref[v] - ref[f]) >= 0.5 * edge_m for f in features):
                features.add(v)
        boundary = _resample_boundary(loop, ref, features, edge_m, set(int(v) for v in tethered))
        used, local = np.unique(tri, return_inverse=True)
        local = local.reshape(tri.shape)
        position = {int(v): k for k, v in enumerate(used)}
        uv = np.zeros((len(ref), 2))
        uv[used] = lscm(ref[used], local, (position[loop[0]], position[loop[len(loop) // 2]]))
        d1, d2 = uv[tri[:, 1]] - uv[tri[:, 0]], uv[tri[:, 2]] - uv[tri[:, 0]]
        flat_area = 0.5 * (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])
        if not ((flat_area > 0).all() or (flat_area < 0).all()):
            raise ValueError("Conformal flattening folds the leaflet; refine the template")
        sign = 1.0 if flat_area.sum() > 0 else -1.0
        # Interior: greedy Poisson-disk selection at ``spacing`` (3D) in a seeded order.
        spacing = POISSON_FRACTION * edge_m
        interior = np.setdiff1d(used, loop)
        interior = interior[np.argsort(rng.random(len(interior)), kind="stable")]
        protected = [int(v) for v in interior if v in keep_vertices]
        accepted = list(boundary) + protected
        points = ref[accepted]
        for v in interior:
            if v in keep_vertices:
                continue
            if np.min(np.linalg.norm(points - ref[v], axis=1)) < spacing:
                continue
            accepted.append(int(v))
            points = np.vstack([points, ref[v]])
        interior_chosen = np.array(accepted[len(boundary) :], np.int64)
        # Long boundary segments (between tethered chord vertices) would otherwise
        # take an interior apex much closer than their length: a cap triangle.
        a0, a1 = ref[boundary], ref[np.roll(boundary, -1)]
        length = np.linalg.norm(a1 - a0, axis=1)
        long = length > 1.5 * spacing
        if long.any() and len(interior_chosen):
            p = ref[interior_chosen][:, None]
            d = (a1 - a0)[long][None]
            t = np.clip(((p - a0[long][None]) * d).sum(-1) / (d * d).sum(-1), 0, 1)
            gap = np.linalg.norm(p - (a0[long][None] + t[..., None] * d), axis=-1)
            close = (gap < 0.5 * length[long][None]).any(1)
            interior_chosen = interior_chosen[~close | np.isin(interior_chosen, protected)]
        position_in_loop = {int(v): k for k, v in enumerate(loop)}
        for _attempt in range(16):
            chosen = np.r_[boundary, interior_chosen]
            simplices = chosen[Delaunay(uv[chosen]).simplices]
            simplices = simplices[_point_in_polygon(uv[simplices].mean(1), uv[boundary])]
            edges = {
                tuple(sorted(e))
                for t in simplices
                for e in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0]))
            }
            missing = [
                k
                for k in range(len(boundary))
                if tuple(sorted((boundary[k], boundary[(k + 1) % len(boundary)]))) not in edges
            ]
            if not missing:
                break
            # Remove interior points encroaching a missing segment's diametral circle
            # (flat chart); densify segments that nothing encroaches.
            additions = {}
            encroaching = np.zeros(len(interior_chosen), bool)
            for k in missing:
                b0, b1 = boundary[k], boundary[(k + 1) % len(boundary)]
                centre, radius = 0.5 * (uv[b0] + uv[b1]), 0.5 * np.linalg.norm(uv[b1] - uv[b0])
                inside = np.linalg.norm(uv[interior_chosen] - centre, axis=1) < radius
                inside &= ~np.isin(interior_chosen, protected)
                if inside.any():
                    encroaching |= inside
                    continue
                i0, i1 = position_in_loop[int(b0)], position_in_loop[int(b1)]
                span = (i1 - i0) % len(loop)
                if span < 2:
                    raise ValueError(f"Leaflet {leaflet}: boundary cannot be densified further")
                additions[k] = loop[(i0 + span // 2) % len(loop)]
            interior_chosen = interior_chosen[~encroaching]
            boundary = np.array(
                [
                    v
                    for k, b0 in enumerate(boundary)
                    for v in ((b0, additions[k]) if k in additions else (b0,))
                ]
            )
            # Interior points now too close to the new boundary vertices are dropped.
            close = np.zeros(len(interior_chosen), bool)
            for v in additions.values():
                close |= np.linalg.norm(ref[interior_chosen] - ref[v], axis=1) < 0.5 * spacing
            interior_chosen = interior_chosen[~close | np.isin(interior_chosen, protected)]
        else:
            raise ValueError(f"Remeshed leaflet {leaflet} boundary does not conform")
        # Orientation from the flat chart, matching the fine leaflet's (downstream) winding.
        d1 = uv[simplices[:, 1]] - uv[simplices[:, 0]]
        d2 = uv[simplices[:, 2]] - uv[simplices[:, 0]]
        flip = sign * (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) < 0
        simplices[flip] = simplices[flip][:, [0, 2, 1]]
        n_new = _normals(ref, simplices)
        out_tri.append(simplices)
        out_leaflet.append(np.full(len(simplices), leaflet))
        report["leaflets"][str(int(leaflet))] = {
            "boundary_vertices": len(boundary),
            "interior_vertices": len(chosen) - len(boundary),
            "triangles": len(simplices),
            "area_change": float(
                0.5
                * np.linalg.norm(n_new, axis=1).sum()
                / (0.5 * np.linalg.norm(_normals(ref, tri), axis=1).sum())
                - 1
            ),
        }
    tri = np.concatenate(out_tri)
    rep = np.arange(len(ref))
    mesh = replace(fine, triangles=tri, leaflet_of_triangle=np.concatenate(out_leaflet))
    mesh = _compact(mesh, tri, rep)
    mesh, report["flip"] = flip_edges(mesh)
    return mesh, report


def template_quality(mesh):
    ref = np.asarray(mesh.vertices, float)
    tri = np.asarray(mesh.triangles)
    lengths = np.linalg.norm(ref[tri] - ref[np.roll(tri, 1, axis=1)], axis=-1)
    angle = np.degrees(_min_angle(ref, tri))
    area = 0.5 * np.linalg.norm(_normals(ref, tri), axis=1)
    altitude = 2 * area / lengths.max(1)
    return {
        "vertices": len(ref),
        "triangles": len(tri),
        "min_edge_m": float(lengths.min()),
        "median_edge_m": float(np.median(lengths)),
        "max_edge_m": float(lengths.max()),
        "min_altitude_m": float(altitude.min()),
        "min_angle_deg": float(angle.min()),
        "triangles_min_angle_lt_10deg": int((angle < 10).sum()),
        "area_m2": float(area.sum()),
    }


def bisect_long_edges(mesh, max_edge_m):
    """Split every edge longer than ``max_edge_m`` at its midpoint (longest first).

    Midpoints lie on the piecewise-linear template surface in both configurations;
    thickness scale and start position are interpolated linearly, a midpoint is
    fixed only on an attachment (fixed-fixed boundary) edge.
    """
    ref, start = (list(map(np.asarray, c)) for c in _configurations(mesh))
    scale = (
        list(np.ones(len(ref)))
        if mesh.thickness_scale is None
        else list(np.asarray(mesh.thickness_scale, float))
    )
    fixed = list(np.asarray(mesh.fixed, bool))
    tri = [list(t) for t in np.asarray(mesh.triangles)]
    leaflet = list(np.asarray(mesh.leaflet_of_triangle))
    edge_tris = {}
    for k, t in enumerate(tri):
        for i in range(3):
            edge_tris.setdefault(frozenset((t[i], t[(i + 1) % 3])), set()).add(k)
    heap = []
    for e in edge_tris:
        a, b = tuple(e)
        length = float(np.linalg.norm(ref[a] - ref[b]))
        if length > max_edge_m:
            heapq.heappush(heap, (-length, a, b))
    splits = 0
    while heap:
        _, a, b = heapq.heappop(heap)
        key = frozenset((a, b))
        if key not in edge_tris:
            continue
        users = list(edge_tris.pop(key))
        m = len(ref)
        ref.append(0.5 * (ref[a] + ref[b]))
        start.append(0.5 * (start[a] + start[b]))
        scale.append(0.5 * (scale[a] + scale[b]))
        fixed.append(bool(fixed[a] and fixed[b] and len(users) == 1))
        for k in users:
            t = tri[k]
            i = next(i for i in range(3) if {t[i], t[(i + 1) % 3]} == {a, b})
            p, q, r = t[i], t[(i + 1) % 3], t[(i + 2) % 3]
            for e in ((q, r), (r, p)):
                edge_tris[frozenset(e)].discard(k)
            tri[k] = [p, m, r]
            tri.append([m, q, r])
            leaflet.append(leaflet[k])
            new = len(tri) - 1
            for owner, t2 in ((k, tri[k]), (new, tri[new])):
                for j in range(3):
                    edge_tris.setdefault(frozenset((t2[j], t2[(j + 1) % 3])), set()).add(owner)
            for e in ((p, m), (m, q), (m, r)):
                length = float(np.linalg.norm(ref[e[0]] - ref[e[1]]))
                if length > max_edge_m:
                    heapq.heappush(heap, (-length, e[0], e[1]))
        splits += 1
    out = replace(
        mesh,
        vertices=np.array(ref),
        triangles=np.array(tri, np.int64),
        leaflet_of_triangle=np.array(leaflet),
        fixed=np.array(fixed),
        thickness_scale=None if mesh.thickness_scale is None else np.array(scale),
        start_vertices=None if mesh.start_vertices is None else np.array(start),
    )
    return out, {"bisected_edges": splits, "max_edge_m": max_edge_m}


def regularize_template(coarse, fine, edge_m, *, weld_tol_m=1e-9, tether_free_edge=True):
    """Uniform ``edge_m`` remesh of ``coarse`` from its finer sampling ``fine``.

    ``fine`` must be the same template construction at an integer multiple of the
    grid resolution, so that every coarse chord vertex is also a fine vertex.
    """
    from scipy.spatial import cKDTree

    report = {"before": template_quality(coarse)}
    welded, report["weld_fine"] = weld_coincident(fine, weld_tol_m)
    keep = np.zeros(0, np.int64)
    if len(coarse.chords):
        distance, keep = cKDTree(welded.vertices).query(
            np.asarray(coarse.vertices)[coarse.chords[:, 0]]
        )
        if distance.max() > weld_tol_m:
            raise ValueError("Chord vertices are not vertices of the finer template")
        chords = np.asarray(coarse.chords).copy()
        chords[:, 0] = keep
        welded = replace(
            welded,
            chords=chords,
            chord_anchors=np.asarray(coarse.chord_anchors),
            chord_rest_m=np.asarray(coarse.chord_rest_m),
            chord_strut=coarse.chord_strut,
        )
    else:
        welded = replace(
            welded,
            chords=np.zeros((0, 2), np.int64),
            chord_anchors=np.zeros((0, 3)),
            chord_rest_m=np.zeros(0),
        )
    welded, report["bisect_fine"] = bisect_long_edges(welded, 0.5 * edge_m)
    mesh, report["remesh"] = remesh_uniform(
        welded, edge_m, keep_vertices=keep, tethered_vertices=None if tether_free_edge else ()
    )
    report["target_edge_m"] = edge_m
    report["after"] = template_quality(mesh)
    report["area_change"] = report["after"]["area_m2"] / report["before"]["area_m2"] - 1
    return mesh, report
