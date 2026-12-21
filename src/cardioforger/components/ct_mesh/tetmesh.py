"""Surfaces and tetrahedral mesh of the tissue image (TetGen), with solver labels/surface ids.

Pipeline: smooth signed distance of the tissue -> iso-surface at the mesh edge length
(vtk flying edges, relaxed on the iso-surface) -> triangle classes by the nearest blood
chamber -> boundary loops between classes become cell-less closure disks -> TetGen with the
surface nodes kept (``Y``) -> cell labels from the tissue image.

Surface ids (solver convention, see ``cardioforger/imaging/parts.py``):
  130 RV, 131 LV, 132 RA, 133 LA   closed cavity surfaces (wall + closure copies of disks)
  175 / 178                        aortic / pulmonary root lumen (open at disks 173/176, 174/177)
  171 mitral, 172 tricuspid, 173 aortic, 174 pulmonary orifice disks, oriented along the flow
  176 / 177                        distal outlet disks of aorta / pulmonary artery
  181 SVC, 182 IVC                 caval caps (cell-less, outward from the RA)
  183..186                         pulmonary vein caps (outward from the LA)
  160                              epicardium and every other outer tissue face, including the
                                   annular wall cut faces at vessel ends (no surface id there;
                                   their nodes are flagged by ``vessel_end_nodes``)
Cavity surfaces carry outward-of-cavity normals (into the tissue); other surfaces carry
outward-of-tissue normals.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass

import numpy as np
import scipy.ndimage as ndi
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from . import walls as W

CAVITY_SURFACE = {
    W.CH_LV: 131,
    W.CH_RV: 130,
    W.CH_LA: 133,
    W.CH_RA: 132,
    W.CH_AO: 175,
    W.CH_PA: 178,
}
CLOSED_CAVITIES = (W.CH_LV, W.CH_RV, W.CH_LA, W.CH_RA)
# (upstream, downstream) -> disk surface id (oriented upstream -> downstream)
ORIFICE_DISK = {
    (W.CH_LA, W.CH_LV): 171,
    (W.CH_RA, W.CH_RV): 172,
    (W.CH_LV, W.CH_AO): 173,
    (W.CH_RV, W.CH_PA): 174,
}
DISTAL_DISK = {W.CH_AO: 176, W.CH_PA: 177}
CAVA_CAP_IDS = (181, 182)  # SVC, IVC (RA_VEIN_CAP_SURFACES of the flow geometry)
LA_VEIN_CAP_IDS = (183, 184, 185, 186)  # LA_VEIN_CAP_SURFACES
EPICARDIUM = 160


@dataclass
class MeshParams:
    edge_mm: float = 2.5  # target interior element edge length (TetGen volume bound)
    surface_mm: float = 2.0  # surface sampling (iso-surface grid spacing)
    sdf_sigma_voxels: float = 0.6  # smoothing of the signed distance on the working grid
    relax_iterations: int = 8
    outer_smoothing_iterations: int = 50  # Taubin passes over the epicardial vertices
    short_edge_fraction: float = 0.3  # surface edges shorter than this x surface_mm are merged
    min_region_triangles: int = 40  # surface patches of one class smaller than this are merged
    quality_ratio: float = 1.5  # TetGen radius-edge bound
    min_dihedral: float = 8.0  # TetGen minimum dihedral angle goal (degrees)
    sliver_threshold_deg: float = 6.0  # tets below this are targeted by edge collapse
    optimize_threshold_deg: float = 12.0  # nodes of tets below this are relocated
    clip_cut_arteries: bool = False  # arterial clip leaves the lumens open (see build.json notes)
    clip_cut_planes: bool = True  # planar clip of the tissue field on the vessel cut planes
    sample_jitter_seed: int = 0  # offsets the 2 mm sampling grid (0 = none); a retry variant
    cut_rim_fairing_mm: float = 0.0  # in-plane fairing of the cut rims (0 = off)
    # > 0: the tissue beyond the plane of an arterial or caval stub is removed over the lumen
    # radius plus this (the wall), so that the end is planar all around (needs clip_cut_planes)
    cut_footprint_mm: float = 0.0
    # > 0: after the quality pass the rim loop of each cut is moved into its plane, the nodes of
    # this many rings around following, as far as the cells allow (planarize_cut_rims)
    cut_rim_polish_rings: int = 0
    cut_snap_mm: float = 0.0  # > 0: cut-face vertices within this of a cut plane lie exactly on it
    # > 0: the lumen rim loop of each cut is projected onto its plane and the displacement decays
    # over this many vertex rings on the cavity surface and the wall (needs ``cut_snap_mm`` > 0)
    cut_rim_rings: int = 0
    # largest normal displacement of a surface node in the quality pass (0.8 mm gives dimples:
    # the 95th percentile of the 160 normal deviation is 26 degrees, 16 degrees at 0.3 mm)
    surface_move_mm: float = 0.3

    def as_dict(self):
        return asdict(self)


# --------------------------------------------------------------------------------------
# iso-surface
# --------------------------------------------------------------------------------------


def signed_distance(mask: np.ndarray, h: float, sigma_voxels: float) -> np.ndarray:
    """Smoothed signed distance (mm, negative inside) of a binary mask, sub-voxel offset."""
    inside = ndi.distance_transform_edt(mask, sampling=h)
    outside = ndi.distance_transform_edt(~mask, sampling=h)
    f = np.where(mask, -(inside - 0.5 * h), outside - 0.5 * h).astype(np.float32)
    if sigma_voxels > 0:
        f = ndi.gaussian_filter(f, sigma_voxels)
    return f


def contour(f_coarse: np.ndarray, spacing: float, origin: np.ndarray):
    import vtk
    from vtk.util import numpy_support as ns

    img = vtk.vtkImageData()
    img.SetDimensions(*f_coarse.shape)
    img.SetSpacing(spacing, spacing, spacing)
    img.SetOrigin(*origin)
    arr = ns.numpy_to_vtk(
        np.ascontiguousarray(f_coarse.ravel(order="F"), dtype=np.float32), deep=True
    )
    arr.SetName("f")
    img.GetPointData().SetScalars(arr)
    fe = vtk.vtkFlyingEdges3D()
    fe.SetInputData(img)
    fe.SetValue(0, 0.0)
    fe.ComputeNormalsOff()
    fe.Update()
    clean = vtk.vtkCleanPolyData()
    clean.SetInputData(fe.GetOutput())
    clean.SetTolerance(0.0)
    clean.Update()
    out = clean.GetOutput()
    pts = ns.vtk_to_numpy(out.GetPoints().GetData()).astype(np.float64)
    polys = ns.vtk_to_numpy(out.GetPolys().GetData()).reshape(-1, 4)[:, 1:]
    return pts, polys.astype(np.int64)


def _interp(field, pts, h, order=1):
    return ndi.map_coordinates(field, (pts / h).T, order=order, mode="nearest")


def edge_manifold_report(tris: np.ndarray):
    """(#edges used by 1 face, #edges used by >2 faces) of a triangle list."""
    e = np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1)
    key = e[:, 0].astype(np.int64) * (tris.max() + 1) + e[:, 1]
    _, cnt = np.unique(key, return_counts=True)
    return int((cnt == 1).sum()), int((cnt > 2).sum())


def tidy_surface(pts, tris):
    """Drop degenerate triangles and unused points; keep the largest connected piece."""
    a, b, c = (tris[:, i] for i in range(3))
    keep = (a != b) & (b != c) & (c != a)
    tris = tris[keep]
    n = len(pts)
    graph = sp.coo_matrix(
        (np.ones(3 * len(tris)), (tris.ravel(), np.roll(tris, -1, axis=1).ravel())), shape=(n, n)
    )
    ncomp, comp = connected_components(graph, directed=False)
    used = np.zeros(n, bool)
    used[tris.ravel()] = True
    sizes = np.bincount(comp[used], minlength=ncomp)
    main = sizes.argmax()
    tris = tris[comp[tris[:, 0]] == main]
    used = np.zeros(n, bool)
    used[tris.ravel()] = True
    remap = np.cumsum(used) - 1
    return pts[used], remap[tris], int((sizes > 0).sum())


def _face_normals(p, tris):
    n = np.cross(p[tris[:, 1]] - p[tris[:, 0]], p[tris[:, 2]] - p[tris[:, 0]])
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-300)


def thin_contact_vertices(pts, tris, radius):
    """Vertices with a non-neighboring vertex (not within 3 graph rings) closer than ``radius``.

    These sit where two sheets of the surface almost touch (thin walls, narrow crevices)."""
    n = len(pts)
    e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    a = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
    a = ((a + a.T + sp.identity(n)) > 0).astype(np.float32)
    a3 = a @ a @ a
    pairs = cKDTree(pts).query_pairs(radius, output_type="ndarray")
    if len(pairs) == 0:
        return np.zeros(n, bool)
    near = np.asarray(a3[pairs[:, 0], pairs[:, 1]]).ravel() > 0
    far = pairs[~near]
    frozen = np.zeros(n, bool)
    frozen[far.ravel()] = True
    return frozen


def collapse_short_surface_edges(pts, tris, min_len, clearance=1.0):
    """Merge near-coincident iso-surface vertices (edges shorter than ``min_len``).

    Marching cubes puts vertices almost on top of each other where the surface passes close
    to a grid node; they end up as zero-length tetrahedron edges. Each collapse keeps the
    link condition, does not fold the neighboring triangles and keeps ``clearance`` (mm) to
    every part of the surface that is not topologically near (a collapse inside a thin wall
    or a narrow gap would make two sheets intersect). Returns (points, triangles, number of
    collapses).
    """
    pts = pts.copy()
    tris = tris.copy()
    alive = np.ones(len(tris), bool)
    inc = [set() for _ in range(len(pts))]
    for i, t in enumerate(tris):
        for v in t:
            inc[v].add(i)
    gone = np.zeros(len(pts), bool)
    e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    e = np.unique(np.sort(e, axis=1), axis=0)
    length = np.linalg.norm(pts[e[:, 0]] - pts[e[:, 1]], axis=1)
    count = 0
    centroids = pts[tris].mean(1)
    cloud = cKDTree(np.vstack([pts, centroids]))
    n_pts = len(pts)

    def nbrs(v):
        return {w for t_ in inc[v] for w in tris[t_]} - {v}

    def crowded(a, b, new):
        near = {a, b}
        for _hop in range(3):
            near |= {w for v in near for w in nbrs(v)}
        for k_ in cloud.query_ball_point(new, clearance):
            if k_ < n_pts:
                if k_ not in near and not gone[k_]:
                    return True
            elif not set(tris[k_ - n_pts]) <= near and alive[k_ - n_pts]:
                return True
        return False

    def normal(t):
        nrm = np.cross(pts[t[1]] - pts[t[0]], pts[t[2]] - pts[t[0]])
        return nrm / (np.linalg.norm(nrm) + 1e-300)

    for k in np.argsort(length):
        if length[k] >= min_len:
            break
        a, b = int(e[k, 0]), int(e[k, 1])
        if gone[a] or gone[b]:
            continue
        shared = inc[a] & inc[b]
        if len(shared) != 2:
            continue
        opposite = {w for t_ in shared for w in tris[t_]} - {a, b}
        if (nbrs(a) & nbrs(b)) != opposite:
            continue
        new = 0.5 * (pts[a] + pts[b])
        if crowded(a, b, new):
            continue
        ok = True
        saved = pts[b].copy()
        for t_ in (inc[a] | inc[b]) - shared:
            old = tris[t_]
            before = normal(old)
            pts[b] = new
            after = normal(np.where(old == a, b, old))
            pts[b] = saved
            if before @ after < 0.5:
                ok = False
                break
        if not ok:
            continue
        pts[b] = new
        gone[a] = True
        for t_ in list(inc[a]):
            if t_ in shared:
                alive[t_] = False
                for w in tris[t_]:
                    inc[w].discard(t_)
            else:
                tris[t_][tris[t_] == a] = b
                inc[b].add(t_)
        inc[a] = set()
        count += 1
    tris = tris[alive]
    used = np.zeros(len(pts), bool)
    used[tris.ravel()] = True
    remap = np.cumsum(used) - 1
    return pts[used], remap[tris], count


def closest_points_on_triangles(p, a, b, c):
    """Closest points of ``p`` (n, 3) on triangles (a, b, c) (n, 3 each); Ericson, vectorized."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = (ab * ap).sum(1), (ac * ap).sum(1)
    bp = p - b
    d3, d4 = (ab * bp).sum(1), (ac * bp).sum(1)
    cp = p - c
    d5, d6 = (ab * cp).sum(1), (ac * cp).sum(1)
    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4
    out = np.empty_like(p)
    eps = 1e-300
    denom = np.maximum(va + vb + vc, eps)
    v_, w_ = vb / denom, vc / denom
    out[:] = a + ab * v_[:, None] + ac * w_[:, None]  # interior
    m = (d1 <= 0) & (d2 <= 0)
    out[m] = a[m]
    m = (d3 >= 0) & (d4 <= d3)
    out[m] = b[m]
    m = (d6 >= 0) & (d5 <= d6)
    out[m] = c[m]
    m = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
    t = d1 / np.maximum(d1 - d3, eps)
    out[m] = (a + ab * t[:, None])[m]
    m = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
    t = d2 / np.maximum(d2 - d6, eps)
    out[m] = (a + ac * t[:, None])[m]
    m = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)
    t = (d4 - d3) / np.maximum((d4 - d3) + (d5 - d6), eps)
    out[m] = (b + (c - b) * t[:, None])[m]
    return out


def relax_surface(pts, tris, f, gradient, h, iterations, max_move, lam=0.5, frozen=None):
    """Tangential Laplacian relaxation, projected back onto the zero level set of ``f``.

    Safeguards for thin walls: no vertex ends up further than ``max_move`` from its
    iso-surface position, and vertices of triangles whose normal turned by more than
    ~70 degrees are put back.
    """
    n = len(pts)
    e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    e = np.concatenate([e, e[:, ::-1]])
    adj = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
    adj.data[:] = 1.0
    deg = np.asarray(adj.sum(1)).ravel()[:, None]
    p = pts.copy()
    n0 = _face_normals(pts, tris)
    for _ in range(iterations):
        mean = (adj @ p) / deg
        g = np.stack([_interp(gi, p, h) for gi in gradient], 1)
        g /= np.linalg.norm(g, axis=1, keepdims=True) + 1e-12
        move = mean - p
        move -= (move * g).sum(1, keepdims=True) * g  # tangential part only
        q = p + lam * move
        for _k in range(2):  # Newton projection on f = 0
            val = _interp(f, q, h)
            gq = np.stack([_interp(gi, q, h) for gi in gradient], 1)
            q = q - (val / (np.linalg.norm(gq, axis=1) ** 2 + 1e-12))[:, None] * gq
        bad = np.linalg.norm(q - pts, axis=1) > max_move
        if frozen is not None:
            bad |= frozen
        bad |= np.abs(_interp(f, q, h)) > 0.15 * h
        q[bad] = p[bad]
        flipped = (_face_normals(q, tris) * n0).sum(1) < 0.35
        if flipped.any():
            q[np.unique(tris[flipped])] = p[np.unique(tris[flipped])]
        p = q
    return p


# --------------------------------------------------------------------------------------
# triangle classes
# --------------------------------------------------------------------------------------


def triangle_neighbours(tris: np.ndarray):
    """(T,3) neighbor triangle across each edge (edge i = verts i, i+1); -1 if none."""
    t = len(tris)
    e = np.stack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]], axis=1).reshape(-1, 2)
    key = np.sort(e, axis=1)
    big = tris.max() + 1
    code = key[:, 0].astype(np.int64) * big + key[:, 1]
    order = np.argsort(code, kind="stable")
    code_s = code[order]
    nbr = np.full(3 * t, -1, np.int64)
    same = np.flatnonzero(code_s[1:] == code_s[:-1])
    a, b = order[same], order[same + 1]
    nbr[a] = b // 3
    nbr[b] = a // 3
    return nbr.reshape(t, 3)


def regularize_classes(cls, nbr, iterations=12):
    """Majority smoothing: a triangle follows two or three neighbors of another class."""
    cls = cls.copy()
    for _ in range(iterations):
        nc = np.where(nbr >= 0, cls[np.maximum(nbr, 0)], -1)
        new = cls.copy()
        for i in range(3):
            j = (i + 1) % 3
            agree = (nc[:, i] == nc[:, j]) & (nc[:, i] >= 0) & (nc[:, i] != cls)
            new[agree] = nc[agree, i]
        third = (nc[:, 0] == nc[:, 2]) & (nc[:, 0] >= 0) & (nc[:, 0] != cls)
        new[third] = nc[third, 0]
        if np.array_equal(new, cls):
            break
        cls = new
    return cls


def split_loop_chords(pts, tris, cls):
    """Split surface edges that join two non-consecutive vertices of one class-boundary loop.

    A closing disk may only use diagonals that are not surface edges (a repeated edge makes
    the cavity surface non-manifold, a repeated triangle duplicates a wall triangle). Where
    the surface itself short-cuts a loop, no admissible triangulation exists; splitting the
    short-cut edge at its midpoint (both adjacent triangles are split, the class is inherited)
    removes the obstruction without changing the surface. Returns (points, triangles,
    classes, number of split edges).
    """
    pts = list(pts)
    tris = [list(map(int, t)) for t in tris]
    cls = list(map(int, cls))
    split_total = 0
    for _round in range(4):
        arr = np.array(tris)
        c_arr = np.array(cls)
        nbr = triangle_neighbours(arr)
        directed: dict[tuple[int, int], list[tuple[int, int]]] = {}
        for t in range(len(arr)):
            for e in range(3):
                nb = nbr[t, e]
                other = int(c_arr[nb]) if nb >= 0 else -1
                if other != c_arr[t]:
                    directed.setdefault((int(c_arr[t]), other), []).append(
                        (int(arr[t, e]), int(arr[t, (e + 1) % 3]))
                    )
        edge_set = set()
        for t in arr:
            for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
                edge_set.add((min(int(a), int(b)), max(int(a), int(b))))
        todo = set()
        for edges in directed.values():
            loops, _simple = _trace_loops(edges)
            for loop in loops:
                n = len(loop)
                if n < 4:
                    continue
                pos = {v: i for i, v in enumerate(loop)}
                for i, a in enumerate(loop):
                    for b in loop[i + 2 :]:
                        j = pos[b]
                        if j - i in (1, n - 1):
                            continue
                        if (min(a, b), max(a, b)) in edge_set:
                            todo.add((min(a, b), max(a, b)))
        if not todo:
            break
        for a, b in sorted(todo):
            m = len(pts)
            pts.append(0.5 * (np.asarray(pts[a]) + np.asarray(pts[b])))
            hits = [t for t in range(len(tris)) if a in tris[t] and b in tris[t]]
            for t in hits:
                x, y, z = tris[t]
                # replace the triangle by two that share the new vertex
                third = next(v for v in (x, y, z) if v not in (a, b))
                i_a = tris[t].index(a)
                if tris[t][(i_a + 1) % 3] == b:  # winding a -> b -> third
                    tris[t] = [a, m, third]
                    tris.append([m, b, third])
                else:  # winding b -> a -> third
                    tris[t] = [b, m, third]
                    tris.append([m, a, third])
                cls.append(cls[t])
            split_total += 1
    return np.array(pts), np.array(tris, np.int64), np.array(cls, np.int64), split_total


def smooth_outer_surface(pts, tris, cls, fixed, iterations=50, max_move=1.5):
    """Taubin (shrink-free) smoothing of the outer (class 0) surface.

    The iso-surface of a voxel image carries stair-step noise whose normals deviate by
    ~10 degrees from the smooth wall; the epicardial contact projects along these normals, so
    they must follow the underlying smooth surface. Vertices that touch a cavity class
    (valve rims, vessel lumen edges) or are listed in ``fixed`` (planar vessel ends, scan
    border) stay; nobody moves more than ``max_move`` mm from the iso-surface. Returns the new
    points and the number of moved vertices.
    """
    n = len(pts)
    movable = np.ones(n, bool)
    movable[tris[cls > 0].ravel()] = False
    movable &= ~fixed
    edges = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    adj = sp.coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(n, n)).tocsr()
    adj = ((adj + adj.T) > 0).astype(float)
    degree = np.maximum(np.asarray(adj.sum(1)).ravel(), 1.0)
    q = pts.copy()
    for _ in range(iterations):
        for factor in (0.5, -0.53):
            q[movable] += factor * ((adj @ q) / degree[:, None] - q)[movable]
    step = q - pts
    length = np.linalg.norm(step, axis=1)
    over = length > max_move
    step[over] *= (max_move / length[over])[:, None]
    out = pts + step
    return out, int((length > 1e-6).sum())


def remove_pinches(cls, tris, nbr, passes=10):
    """Resolve vertices where one class meets itself twice around the vertex.

    The boundary loop of such a class touches itself at the vertex (not a simple cycle, so no
    disk can close it). Every extra sector of the class around the vertex, smallest first,
    takes the class of the neighboring sector with the most triangles. Returns the classes.
    """
    cls = cls.copy()
    n_vertex = int(tris.max()) + 1
    for _ in range(passes):
        incident = [[] for _ in range(n_vertex)]
        for t, tri in enumerate(tris):
            for v in tri:
                incident[v].append(t)
        changed = False
        for v, fan in enumerate(incident):
            if len(fan) < 4:
                continue
            classes = {int(cls[t]) for t in fan}
            if len(classes) < 2:
                continue
            fan_set = set(fan)
            # triangles of the fan sharing an edge through v are neighbors
            sector_of: dict[int, int] = {}
            sectors: list[list[int]] = []
            for t in fan:
                if t in sector_of:
                    continue
                stack = [t]
                sector_of[t] = len(sectors)
                members = [t]
                while stack:
                    u = stack.pop()
                    for e in range(3):
                        w = int(nbr[u, e])
                        touches = v in tris[w] and (tris[u][e] == v or tris[u][(e + 1) % 3] == v)
                        if w in fan_set and w not in sector_of and cls[w] == cls[u] and touches:
                            sector_of[w] = len(sectors)
                            members.append(w)
                            stack.append(w)
                sectors.append(members)
            by_class: dict[int, list[int]] = {}
            for k, members in enumerate(sectors):
                by_class.setdefault(int(cls[members[0]]), []).append(k)
            for ks in by_class.values():
                if len(ks) < 2:
                    continue
                ks.sort(key=lambda k: len(sectors[k]))
                for k in ks[:-1]:
                    around: dict[int, int] = {}
                    for u in sectors[k]:
                        for e in range(3):
                            w = int(nbr[u, e])
                            if w in fan_set and sector_of[w] != k:
                                around[int(cls[w])] = around.get(int(cls[w]), 0) + len(
                                    sectors[sector_of[w]]
                                )
                    if around:
                        new_class = max(around, key=around.get)
                        for u in sectors[k]:
                            cls[u] = new_class
                        changed = True
        if not changed:
            break
    return cls


def remove_tips(cls, nbr, passes=20):
    """Reassign triangles that touch a class boundary with two or more of their edges.

    Such a triangle is a one-triangle tip of its region: the closing disk of the boundary
    loop would contain it a second time (flat ear). It takes the class its neighbors across
    the boundary edges share (the most frequent one among its neighbors otherwise).
    """
    cls = cls.copy()
    for _ in range(passes):
        nb_cls = np.where(nbr >= 0, cls[np.maximum(nbr, 0)], -1)
        differs = nb_cls != cls[:, None]
        tips = np.flatnonzero(differs.sum(1) >= 2)
        if len(tips) == 0:
            break
        new = cls.copy()
        for t in tips:
            vals, counts = np.unique(nb_cls[t][differs[t]], return_counts=True)
            new[t] = vals[counts.argmax()] if vals[counts.argmax()] >= 0 else cls[t]
        if (new == cls).all():
            break
        cls = new
    return cls


def merge_small_regions(cls, nbr, min_triangles):
    """Reassign connected same-class regions below ``min_triangles`` to the neighbor class
    that borders them most (repeated; the largest regions are never touched)."""
    cls = cls.copy()
    t = len(cls)
    for _ in range(6):
        same = (nbr >= 0) & (cls[:, None] == cls[np.maximum(nbr, 0)])
        rows = np.repeat(np.arange(t), 3)[same.ravel()]
        cols = nbr.ravel()[same.ravel()]
        graph = sp.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(t, t))
        ncomp, comp = connected_components(graph, directed=False)
        size = np.bincount(comp, minlength=ncomp)
        small = np.flatnonzero(size < min_triangles)
        if len(small) == 0:
            break
        changed = False
        in_small = np.isin(comp, small)
        for c in small:
            members = np.flatnonzero(comp == c)
            nb = nbr[members].ravel()
            nb = nb[(nb >= 0)]
            nb = nb[comp[nb] != c]
            if len(nb) == 0:
                continue
            votes = np.bincount(cls[nb], minlength=cls.max() + 1)
            new = int(votes.argmax())
            if new != cls[members[0]]:
                cls[members] = new
                changed = True
        _ = in_small
        if not changed:
            break
    return cls


def _trace_loops(directed_edges):
    """Cycles through directed edges (u -> v); returns list of vertex lists and a flag."""
    nxt: dict[int, list[int]] = {}
    for u, v in directed_edges:
        nxt.setdefault(int(u), []).append(int(v))
    loops, simple = [], True
    used = set()
    for u0 in list(nxt):
        for v0 in nxt[u0]:
            if (u0, v0) in used:
                continue
            loop = [u0]
            u, v = u0, v0
            used.add((u, v))
            while v != u0:
                loop.append(v)
                cand = [w for w in nxt.get(v, []) if (v, w) not in used]
                if not cand:
                    simple = False
                    break
                if len(nxt[v]) > 1:
                    simple = False
                u, v = v, cand[0]
                used.add((u, v))
            loops.append(loop)
    return loops, simple


def ear_clip(points: np.ndarray, loop: list[int], forbidden: set | None = None):
    """Triangulate a closed 3D loop without interior points; triangles follow the loop order.

    ``forbidden`` holds undirected edges (sorted vertex pairs) that a diagonal must not
    reuse (edges of the wall surface), which keeps the closed cavity surface manifold.
    """
    forbidden = forbidden or set()
    idx = list(loop)
    p = points[idx]
    c = p.mean(0)
    nrm = np.zeros(3)
    for i in range(len(p)):  # Newell normal
        a, b = p[i] - c, p[(i + 1) % len(p)] - c
        nrm += np.cross(a, b)
    nrm /= np.linalg.norm(nrm) + 1e-300
    ref = np.array([1.0, 0, 0]) if abs(nrm[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(nrm, ref)
    u /= np.linalg.norm(u)
    v = np.cross(nrm, u)
    xy = np.stack([(p - c) @ u, (p - c) @ v], 1)
    verts = list(range(len(idx)))
    tris = []

    def area2(a, b, c_):
        return (xy[b, 0] - xy[a, 0]) * (xy[c_, 1] - xy[a, 1]) - (xy[b, 1] - xy[a, 1]) * (
            xy[c_, 0] - xy[a, 0]
        )

    def min_angle(a, b, c_):
        pts3 = xy[[a, b, c_]]
        ang = []
        for i in range(3):
            q, r, s = pts3[i], pts3[(i + 1) % 3], pts3[(i + 2) % 3]
            d1, d2 = r - q, s - q
            ang.append(
                np.arccos(
                    np.clip(d1 @ d2 / (np.linalg.norm(d1) * np.linalg.norm(d2) + 1e-300), -1, 1)
                )
            )
        return min(ang)

    guard = 0
    while len(verts) > 3 and guard < 10 * len(idx) ** 2:
        guard += 1
        best, best_i = -1.0, None
        m = len(verts)
        for i in range(m):
            a, b, c_ = verts[i - 1], verts[i], verts[(i + 1) % m]
            if area2(a, b, c_) <= 1e-12:
                continue
            if m > 3 and tuple(sorted((idx[a], idx[c_]))) in forbidden:
                continue
            ok = True
            for w in verts:
                if w in (a, b, c_):
                    continue
                d1, d2, d3 = area2(a, b, w), area2(b, c_, w), area2(c_, a, w)
                if d1 >= -1e-12 and d2 >= -1e-12 and d3 >= -1e-12:
                    ok = False
                    break
            if not ok:
                continue
            q = min_angle(a, b, c_)
            if q > best:
                best, best_i = q, i
        if best_i is None:  # no clean ear (degenerate loop): clip the flattest vertex
            areas = [abs(area2(verts[i - 1], verts[i], verts[(i + 1) % m])) for i in range(m)]
            best_i = int(np.argmin(areas))
        i = best_i
        a, b, c_ = verts[i - 1], verts[i], verts[(i + 1) % m]
        tris.append((idx[a], idx[b], idx[c_]))
        verts.pop(i)
    tris.append((idx[verts[0]], idx[verts[1]], idx[verts[2]]))
    return np.array(tris, np.int64)


def triangulate_loop(points: np.ndarray, loop: list[int], forbidden: set | None = None):
    """Minimum-weight triangulation of a closed 3D loop without interior points.

    Dynamic programme over the polygon projected on its Newell plane: only diagonals that lie
    inside the polygon and are not in ``forbidden`` (undirected edges of the wall surface;
    reusing one would make the cavity surface non-manifold or duplicate a wall triangle) are
    allowed, and the weight of a triangle is the inverse of its shape quality (so thin slivers
    are avoided). Triangles follow the loop order. Falls back to ``ear_clip`` when no
    admissible triangulation exists (the caller records that through the returned flag).
    Returns (triangles, admissible).
    """
    forbidden = forbidden or set()
    idx = [int(v) for v in loop]
    n = len(idx)
    if n < 3:
        raise ValueError("loop needs at least three vertices")
    if n == 3:
        return np.array([idx], np.int64), True
    p3 = points[idx]
    c = p3.mean(0)
    nrm = np.zeros(3)
    for i in range(n):
        nrm += np.cross(p3[i] - c, p3[(i + 1) % n] - c)
    nrm /= np.linalg.norm(nrm) + 1e-300
    ref = np.array([1.0, 0, 0]) if abs(nrm[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(nrm, ref)
    u /= np.linalg.norm(u)
    v = np.cross(nrm, u)
    xy = np.stack([(p3 - c) @ u, (p3 - c) @ v], 1)

    def orient(a, b, c_):
        return (xy[b, 0] - xy[a, 0]) * (xy[c_, 1] - xy[a, 1]) - (xy[b, 1] - xy[a, 1]) * (
            xy[c_, 0] - xy[a, 0]
        )

    def inside(pt):
        crossings = False
        for a in range(n):
            b = (a + 1) % n
            ya, yb = xy[a, 1], xy[b, 1]
            if (ya > pt[1]) != (yb > pt[1]):
                x_at = xy[a, 0] + (pt[1] - ya) * (xy[b, 0] - xy[a, 0]) / (yb - ya)
                if x_at > pt[0]:
                    crossings = not crossings
        return crossings

    def admissible(i, j):
        if tuple(sorted((idx[i], idx[j]))) in forbidden:
            return False
        for a in range(n):
            b = (a + 1) % n
            if a in (i, j) or b in (i, j):
                continue
            o1, o2 = orient(i, j, a), orient(i, j, b)
            o3, o4 = orient(a, b, i), orient(a, b, j)
            if o1 * o2 < 0 and o3 * o4 < 0:
                return False
        return inside(0.5 * (xy[i] + xy[j]))

    ok = np.zeros((n, n), bool)
    for i in range(n):
        for j in range(i + 1, n):
            ok[i, j] = ok[j, i] = (j - i == 1) or (i == 0 and j == n - 1) or admissible(i, j)
    edge2 = ((p3[:, None, :] - p3[None, :, :]) ** 2).sum(-1)
    inf = float("inf")
    f = np.zeros((n, n))
    choice = np.full((n, n), -1, np.int64)
    for span in range(2, n):
        for i in range(0, n - span):
            j = i + span
            best, best_k = inf, -1
            if not ok[i, j]:
                f[i, j] = inf
                continue
            for k in range(i + 1, j):
                if not (ok[i, k] and ok[k, j]):
                    continue
                left, right = f[i, k], f[k, j]
                if left == inf or right == inf:
                    continue
                if orient(i, k, j) <= 1e-12:
                    continue
                area = 0.5 * np.linalg.norm(np.cross(p3[k] - p3[i], p3[j] - p3[i]))
                weight = (edge2[i, k] + edge2[k, j] + edge2[i, j]) / (4 * np.sqrt(3) * area + 1e-12)
                cost = left + right + weight
                if cost < best:
                    best, best_k = cost, k
            f[i, j], choice[i, j] = best, best_k
    if f[0, n - 1] == inf:
        return ear_clip(points, loop, forbidden), False
    tris = []
    stack = [(0, n - 1)]
    while stack:
        i, j = stack.pop()
        if j - i < 2:
            continue
        k = int(choice[i, j])
        tris.append((idx[i], idx[k], idx[j]))
        stack += [(i, k), (k, j)]
    return np.array(tris, np.int64), True


# --------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------


@dataclass
class SurfaceResult:
    points: np.ndarray  # grid-frame mm
    triangles: np.ndarray  # tissue-outward orientation
    cls: np.ndarray  # 0 outside, 1..6 chamber
    report: dict
    warnings: list


def fair_cut_rims(pts, tris, cuts, iterations=20, max_move=0.8, slab_mm=1.0) -> int:
    """Smooth the stair-stepped rims of the planar vessel cuts in place (Taubin, in the plane).

    The vertices within ``slab_mm`` of a cut plane (the lumen and outer rim loops and the
    annulus between them) are relaxed along the plane only, so the cut stays planar and the
    stub stays round; no vertex moves more than ``max_move``. Returns the number of vertices.
    """
    moved = np.zeros(len(pts), bool)
    start = pts.copy()
    for cut in cuts:
        if str(cut["name"]).startswith("border_"):
            continue
        c0 = np.asarray(cut["centre_mm"])
        nrm = np.asarray(cut["normal"], float)
        rel = pts - c0
        plane = rel @ nrm
        lateral = np.linalg.norm(rel - plane[:, None] * nrm, axis=1)
        sel = (np.abs(plane) < slab_mm) & (lateral < 1.25 * cut["lumen_radius_mm"] + 8.0)
        idx = np.flatnonzero(sel)
        if len(idx) < 8:
            continue
        local = -np.ones(len(pts), np.int64)
        local[idx] = np.arange(len(idx))
        e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
        keep = sel[e[:, 0]] & sel[e[:, 1]]
        a, b = local[e[keep, 0]], local[e[keep, 1]]
        w = sp.coo_matrix((np.ones(len(a)), (a, b)), shape=(len(idx), len(idx))).tocsr()
        w = ((w + w.T) > 0).astype(float)
        deg = np.asarray(w.sum(1)).ravel()
        ok = deg > 0
        x = pts[idx].copy()
        for it in range(iterations):
            mean = (w @ x) / np.maximum(deg, 1)[:, None]
            d = mean - x
            d -= (d @ nrm)[:, None] * nrm
            d[~ok] = 0.0
            x = x + (0.5 if it % 2 == 0 else -0.53) * d
        step = x - start[idx]
        norm = np.linalg.norm(step, axis=1)
        scale = np.minimum(1.0, max_move / np.maximum(norm, 1e-12))
        pts[idx] = start[idx] + step * scale[:, None]
        moved[idx] = True
    return int(moved.sum())


def snap_cut_faces(pts, tris, cuts, slab_mm=2.0, cls=None) -> int:
    """Put the vertices of the planar cut faces of the vessel cuts exactly on their plane.

    A cut face is a surface triangle within ``slab_mm`` of the plane whose normal is within
    about 35 degrees of the plane normal; the vertices of these triangles (the annulus and both
    rim loops) are projected onto the plane (moves up to ``slab_mm``); where a vessel has no
    cut face (``cls``: class per triangle, > 0 on the cavity surface) the vertices of the
    boundary of the cavity surface within the slab are projected too. Returns the number of
    vertices moved.
    """
    moved = np.zeros(len(pts), bool)
    a, b, c = pts[tris[:, 0]], pts[tris[:, 1]], pts[tris[:, 2]]
    nt = np.cross(b - a, c - a)
    nt /= np.linalg.norm(nt, axis=1, keepdims=True) + 1e-300
    cen = (a + b + c) / 3
    for cut in cuts:
        if str(cut["name"]).startswith("border_"):
            continue
        c0 = np.asarray(cut["centre_mm"], float)
        n = np.asarray(cut["normal"], float)
        n = n / np.linalg.norm(n)
        rel = cen - c0
        plane = rel @ n
        lat = np.linalg.norm(rel - plane[:, None] * n, axis=1)
        face = (
            (np.abs(plane) < slab_mm)
            & (np.abs(nt @ n) > 0.82)
            & (lat < 1.25 * cut["lumen_radius_mm"] + 8.0)
        )
        idx = np.unique(tris[face])
        if cls is not None:
            cav = tris[cls > 0]
            e = np.sort(np.concatenate([cav[:, [0, 1]], cav[:, [1, 2]], cav[:, [2, 0]]]), axis=1)
            u, cnt = np.unique(e, axis=0, return_counts=True)
            bv = np.unique(u[cnt == 1])
            rel_v = pts[bv] - c0
            pl_v = rel_v @ n
            lat_v = np.linalg.norm(rel_v - pl_v[:, None] * n, axis=1)
            idx = np.union1d(
                idx, bv[(np.abs(pl_v) < slab_mm) & (lat_v < 1.25 * cut["lumen_radius_mm"] + 8.0)]
            )
        if len(idx) == 0:
            continue
        d = (pts[idx] - c0) @ n
        pts[idx] -= np.outer(d, n)
        moved[idx] = True
    return int(moved.sum())


def cut_rim_loops(pts, tris, cls, cuts):
    """Vertices of the lumen rim loop of each vessel cut: ``{cut index: vertex array}``.

    The loop is the connected boundary of the cavity surface (``cls`` > 0) against the wall
    that lies around the cut's center within about its lumen radius."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components

    n_v = len(pts)
    cav = tris[cls > 0]
    e = np.sort(np.concatenate([cav[:, [0, 1]], cav[:, [1, 2]], cav[:, [2, 0]]]), axis=1)
    u, cnt = np.unique(e, axis=0, return_counts=True)
    be = u[cnt == 1]
    out: dict[int, np.ndarray] = {}
    if len(be) == 0:
        return out
    g_b = sp.coo_matrix((np.ones(len(be)), (be[:, 0], be[:, 1])), shape=(n_v, n_v))
    _n_c, lab = connected_components(g_b + g_b.T, directed=False)
    on_b = np.zeros(n_v, bool)
    on_b[be.ravel()] = True
    for ci, cut in enumerate(cuts):
        if str(cut["name"]).startswith("border_"):
            continue
        c0 = np.asarray(cut["centre_mm"], float)
        n = np.asarray(cut["normal"], float)
        n = n / np.linalg.norm(n)
        r = float(cut["lumen_radius_mm"])
        best, best_d = None, np.inf
        for k in np.unique(lab[on_b]):
            idx = np.flatnonzero(on_b & (lab == k))
            rel = pts[idx] - c0
            pl = rel @ n
            lat = np.linalg.norm(rel - pl[:, None] * n, axis=1)
            if np.abs(pl).max() > 4.0 or lat.max() > 1.5 * r + 3.0 or len(idx) < 6:
                continue
            ctr = np.linalg.norm(rel.mean(0) - (rel.mean(0) @ n) * n)
            if ctr < best_d and 0.5 * r <= lat.mean() <= 1.4 * r + 1.0:
                best, best_d = idx, ctr
        if best is not None:
            out[ci] = best
    return out


def plane_cut_rim_loops(pts, tris, cls, cuts, rings=6, fixed=None) -> int:
    """Project the lumen rim loop of every vessel cut onto its plane, smoothly.

    The rim loop (``cut_rim_loops``) moves into the plane by its plane offset; the neighboring
    vertices follow with a weight falling linearly to zero over ``rings`` vertex rings (vertices
    already on the plane and ``fixed`` ones stay), so no triangle is pinched by a single
    displaced vertex. Returns the number of rim vertices moved.
    """
    import scipy.sparse as sp

    n_v = len(pts)
    ae = np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1)
    ae = np.unique(ae, axis=0)
    adj = sp.coo_matrix((np.ones(len(ae)), (ae[:, 0], ae[:, 1])), shape=(n_v, n_v))
    adj = (adj + adj.T).tocsr()
    fixed = np.zeros(n_v, bool) if fixed is None else fixed
    moved = 0
    for ci, best in cut_rim_loops(pts, tris, cls, cuts).items():
        cut = cuts[ci]
        c0 = np.asarray(cut["centre_mm"], float)
        n = np.asarray(cut["normal"], float)
        n = n / np.linalg.norm(n)
        disp = np.zeros((n_v, 3))
        have = np.zeros(n_v, bool)
        disp[best] = -np.outer((pts[best] - c0) @ n, n)
        have[best] = True
        on_plane = np.abs((pts - c0) @ n) < 1e-5  # the snapped cut face stays where it is
        frontier = best
        for ring in range(1, rings + 1):
            nb = np.unique(adj[frontier].indices)
            new = nb[~have[nb] & ~fixed[nb] & ~on_plane[nb]]
            if len(new) == 0:
                break
            for v in new:
                src = adj[v].indices
                src = src[have[src]]
                disp[v] = (
                    (1.0 - ring / (rings + 1.0))
                    * disp[src].mean(0)
                    / max(1.0 - (ring - 1) / (rings + 1.0), 1e-9)
                )
            have[new] = True
            frontier = new
        pts += disp
        moved += len(best)
    return moved


def _smooth_rim_targets(pts, c0, n):
    """Target positions of a rim loop: in the plane (``c0``, ``n``), on the ellipse fitted to the
    loop (second moments), at equal arc-length spacing in the loop's own angular order."""
    q = pts - np.outer((pts - c0) @ n, n)
    ctr = q.mean(0)
    _w, v = np.linalg.eigh(np.cov((q - ctr).T) + 1e-12 * np.eye(3))
    e1, e2 = v[:, 2], v[:, 1]  # the two in-plane axes (the plane normal has the smallest variance)
    u = np.stack([(q - ctr) @ e1, (q - ctr) @ e2], 1)
    a0, b0 = np.sqrt(2.0) * u.std(0)
    rho = np.hypot(u[:, 0] / a0, u[:, 1] / b0)
    a, b = a0 * rho.mean(), b0 * rho.mean()
    theta = np.arctan2(u[:, 1] / b, u[:, 0] / a)
    order = np.argsort(theta)
    m = len(pts)
    # equal arc-length positions on the ellipse
    t_d = np.linspace(0.0, 2 * np.pi, 2001)
    seg = np.hypot(a * np.sin(t_d), b * np.cos(t_d))
    arc = np.r_[0.0, np.cumsum(0.5 * (seg[1:] + seg[:-1]) * np.diff(t_d))]
    s_eq = np.arange(m) * arc[-1] / m
    th_eq = np.interp(s_eq, arc, t_d)
    th_eq = (th_eq + np.angle(np.mean(np.exp(1j * (theta[order] - th_eq))))) % (2 * np.pi)
    th_eq = np.where(th_eq > np.pi, th_eq - 2 * np.pi, th_eq)
    # keep the cyclic order: match sorted vertex k with the equal position nearest in sequence
    pos = np.sort(th_eq)
    shift = int(
        np.argmin(
            [
                np.abs(np.angle(np.exp(1j * (theta[order] - np.roll(pos, k))))).sum()
                for k in range(m)
            ]
        )
    )
    pos = np.roll(pos, shift)
    tgt = np.empty_like(pts)
    tgt[order] = ctr + np.outer(a * np.cos(pos), e1) + np.outer(b * np.sin(pos), e2)
    return tgt


def _guarded_rim_moves(nodes, cells, order, disp, steps, floor_deg=None):
    """Batch only moves with disjoint cell stars. Preserve the order on every tetrahedron."""
    import scipy.sparse as sp

    advanced = np.zeros(len(nodes))
    _, ratios, angles, _ = tet_quality(nodes, cells)
    ratio_floor = float(ratios.min())
    if floor_deg is None:
        floor_deg = float(angles.min())
    if not len(order):
        return advanced, floor_deg

    # Each row lists the incident tetrahedra in the same order as a flatnonzero scan.
    stars = sp.csr_matrix(
        (np.ones(cells.size, np.uint8), (cells.ravel(), np.repeat(np.arange(len(cells)), 4))),
        shape=(len(nodes), len(cells)),
    )
    levels = np.zeros(len(cells), dtype=int)
    batches = []
    for v in order:
        incident = stars.indices[stars.indptr[v] : stars.indptr[v + 1]]
        level = levels[incident].max()
        levels[incident] = level + 1
        if level == len(batches):
            batches.append([])
        batches[level].append(v)
    plan = []
    for group in batches:
        vertices = np.array(group)
        rows = stars[vertices]
        plan.append((vertices, rows.indices, rows.indptr[:-1], np.diff(rows.indptr)))
    base = nodes.copy()
    for k in range(1, steps + 1):
        lam = k / steps
        for v, idx, start, count in plan:
            old = nodes[v]
            nodes[v] = base[v] + lam * disp[v]
            vol, q, angle, _ = tet_quality(nodes, cells[idx])
            accept = np.logical_and.reduceat(vol > 0, start)
            for before, after, limit in ((angles, angle, floor_deg), (ratios, q, ratio_floor)):
                lower = np.minimum(np.minimum.reduceat(before[idx], start), limit)
                accept &= np.minimum.reduceat(after, start) >= lower - 1e-9
            advanced[v[accept]] = lam
            nodes[v[~accept]] = old[~accept]
            update = np.repeat(accept, count)
            ratios[idx[update]] = q[update]
            angles[idx[update]] = angle[update]
    return advanced, floor_deg


def planarize_cut_rims(
    nodes, cells, tris, cls, cuts, rings=3, steps=12, floor_deg=None, mode="project"
):
    """Move the lumen rim loop of every vessel cut into its plane, node by node, keeping cells.

    The target displacement of a rim node is its offset from the cut plane (along the plane
    normal); the nodes of the next ``rings`` cell-edge rings follow with a weight falling
    linearly to zero. It is applied in ``steps`` increments; a node advances only while every
    cell of its star keeps a positive volume and a minimum dihedral angle of at least
    min(its value before, ``floor_deg``): the mesh minimum never falls and no cell inverts.
    Nodes of the annular cut face (already in the plane) stay. Returns (nodes, report).
    """
    import scipy.sparse as sp

    nodes = nodes.copy()
    n_v = len(nodes)
    e = np.concatenate([cells[:, [i, j]] for i in range(4) for j in range(i + 1, 4)])
    adj = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n_v, n_v))
    adj = (adj + adj.T).tocsr()
    loops = cut_rim_loops(nodes, tris, cls, cuts)
    disp = np.zeros((n_v, 3))
    before = {}
    for ci, loop in loops.items():
        cut = cuts[ci]
        c0 = np.asarray(cut["centre_mm"], float)
        n = np.asarray(cut["normal"], float)
        n = n / np.linalg.norm(n)
        dev = (nodes[loop] - c0) @ n
        before[ci] = float(np.sqrt(np.mean(dev**2)))
        d_loop = np.zeros((n_v, 3))
        if mode == "project":
            d_loop[loop] = -np.outer(dev, n)
        else:  # "ellipse": in-plane move of an already planar loop onto an even ellipse
            d_loop[loop] = _smooth_rim_targets(nodes[loop], c0, n) - nodes[loop]
        have = np.zeros(n_v, bool)
        have[loop] = True
        locked = np.abs((nodes - c0) @ n) < 1e-6
        frontier = loop
        for ring in range(1, rings + 1):
            nb = np.unique(adj[frontier].indices)
            new = nb[~have[nb] & ~locked[nb]]
            if len(new) == 0:
                break
            for v in new:
                src = adj[v].indices
                src = src[have[src]]
                d_loop[v] = (
                    (1.0 - ring / (rings + 1.0))
                    / max(1.0 - (ring - 1) / (rings + 1.0), 1e-9)
                    * d_loop[src].mean(0)
                )
            have[new] = True
            frontier = new
        disp += d_loop
    movers = np.flatnonzero(np.abs(disp).sum(1) > 1e-9)
    order = movers[np.argsort(-np.linalg.norm(disp[movers], axis=1))]
    advanced, floor_deg = _guarded_rim_moves(nodes, cells, order, disp, steps, floor_deg)
    after = {}
    for ci, loop in loops.items():
        cut = cuts[ci]
        c0 = np.asarray(cut["centre_mm"], float)
        n = np.asarray(cut["normal"], float)
        n = n / np.linalg.norm(n)
        dev = (nodes[loop] - c0) @ n
        after[cuts[ci]["name"] + f"#{ci}"] = [
            before[ci],
            float(np.sqrt(np.mean(dev**2))),
            float(np.abs(dev).max()),
        ]
    rep = {
        "moved_nodes": int((advanced > 0).sum()),
        "fully_moved": int((advanced >= 1.0 - 1e-9).sum()),
        "rim_rms_before_after_max_after_mm": after,
        "floor_deg": floor_deg,
    }
    return nodes, rep


def round_outer_edges(nodes, cells, tris, cls, cuts, wall_mm, steps=10, depth_mm=4.0, max_move=1.6):
    """Put the outer surface near the open end of each tube stub on the tube's outer cylinder.

    The outer surface of a stub is the lumen ellipse (the tube of ``stub_tubes``) offset by the
    wall thickness (``wall_mm``: name -> mm); the iso-surface rounds the outer edge of the cut
    face by one to two millimetres, which thins the wall there. Outer nodes (not on a cavity
    surface) within ``depth_mm`` of the end plane whose in-plane distance from the axis differs
    by at most ``max_move`` from the ellipse move onto it, in ``steps`` guarded increments (a
    node advances only while its cells keep a positive volume, the mesh minimum dihedral angle
    and mean ratio do not fall). Returns (nodes, report)."""
    nodes = nodes.copy()
    n_v = len(nodes)
    cav_nodes = np.zeros(n_v, bool)
    cav_nodes[np.unique(tris[cls > 0])] = True
    outer = np.zeros(n_v, bool)
    outer[np.unique(tris[cls == 0])] = True
    outer &= ~cav_nodes
    targets = np.zeros((n_v, 3))
    active = np.zeros(n_v, bool)
    report = {}
    for cut in cuts:
        tube = cut.get("tube") or {}
        name = cut["name"]
        if "major" not in tube or name not in wall_mm:
            continue
        c0 = np.asarray(cut["centre_mm"], float)
        n = np.asarray(cut["normal"], float)
        n = n / np.linalg.norm(n)
        a_l, b_l = tube["semi_axes_far_near"][2], tube["semi_axes_far_near"][3]
        w = float(wall_mm[name])
        m1 = np.asarray(tube["major"], float)
        m1 = m1 - (m1 @ n) * n
        m1 /= np.linalg.norm(m1)
        m2 = np.cross(n, m1)
        rel = nodes - c0
        s_ = rel @ n
        lat = rel - np.outer(s_, n)
        x1, x2 = lat @ m1, lat @ m2
        r = np.hypot(x1, x2)
        e1, e2 = x1 / np.maximum(r, 1e-9), x2 / np.maximum(r, 1e-9)
        r_t = 1.0 / np.sqrt((e1 / (a_l + w)) ** 2 + (e2 / (b_l + w)) ** 2)
        sel = (
            outer
            & (s_ > -depth_mm)
            & (s_ <= 1e-6)
            & (np.abs(r - r_t) <= max_move)
            & (r > 0.5 * r_t)
        )
        idx = np.flatnonzero(sel & ~active)
        move = (r_t[idx] - r[idx])[:, None] * (lat[idx] / np.maximum(r[idx], 1e-9)[:, None])
        targets[idx] = nodes[idx] + move
        active[idx] = True
        report[f"{name}#{len(report)}"] = {
            "nodes": len(idx),
            "mean_abs_move_mm": float(np.abs(r_t[idx] - r[idx]).mean()) if len(idx) else 0.0,
        }
    done, _ = _guarded_rim_moves(nodes, cells, np.flatnonzero(active), targets - nodes, steps)
    report["fully_moved"] = int((done >= 1 - 1e-9).sum())
    report["moved_any"] = int((done > 0).sum())
    return nodes, report


def clip_cut_planes(
    f, model, pad: int, h: float, arteries_too: bool = True, footprint_mm: float = 0.0
) -> int:
    """Clip the tissue field on every planar vessel cut: ``f = max(f, s)`` beyond the plane.

    The tissue keeps ``cut_overshoot_mm`` of shell beyond each cut plane; clipping its signed
    distance on the plane makes the open end an exactly planar annulus with a smooth rim
    instead of the voxel stair of the removed shell. The clip applies only near the cut vessel:
    the stub zone of a vein/cava stub and the walls of the artery's own blood.
    """
    done = 0
    zone = getattr(model, "stub_zone", None)
    stub_cut = {}
    for k, stub in enumerate(getattr(model, "stubs", []), start=1):
        stub_cut[k] = np.asarray(stub["centre_mm"])
    arteries = {"aorta": W.CH_AO, "pulmonary_artery": W.CH_PA}
    near_art = {}
    for cut in model.cuts:
        name = cut["name"]
        c0 = np.asarray(cut["centre_mm"])
        nrm = np.asarray(cut["normal"], float)
        if name in arteries:
            if not arteries_too:
                continue
            ch = arteries[name]
            if not near_art:
                d_b, nb = ndi.distance_transform_edt(
                    model.blood == 0, sampling=h, return_indices=True
                )
                nearest_chamber = model.blood[tuple(nb)]
            if ch not in near_art:
                # the walls whose nearest blood is the artery's own, within the wall reach
                near_art[ch] = (nearest_chamber == ch) & (d_b <= 5.5)
            region = near_art[ch]
        elif zone is not None:
            ids = [k for k, c in stub_cut.items() if np.allclose(c, c0)]
            if not ids:
                continue
            region = zone == ids[0]
        else:
            continue
        idx = np.argwhere(region)
        if len(idx) == 0:
            continue
        s_ = (idx * h - c0) @ nrm
        beyond = s_ > -2.0 * h  # a little before the plane keeps the clip continuous
        idx, s_ = idx[beyond], s_[beyond]
        pi = idx + pad
        ok = np.all((pi >= 0) & (pi < np.asarray(f.shape)), axis=1)
        pi, s_ = pi[ok], s_[ok]
        f[tuple(pi.T)] = np.maximum(f[tuple(pi.T)], s_.astype(np.float32))
        done += 1
    if footprint_mm > 0:
        for cut in model.cuts:
            if cut["name"] in FOOTPRINT_CUTS:
                done += clip_cut_footprint(f, cut, pad, h, footprint_mm)
    return done


FOOTPRINT_CUTS = ("aorta", "pulmonary_artery", "superior_vena_cava", "inferior_vena_cava")


def clip_cut_footprint(f, cut, pad, h, margin_mm) -> int:
    """Clip the tissue field beyond the plane of a long vessel stub over the whole footprint.

    Any tissue beyond the plane within the lumen radius plus ``margin_mm`` (the wall) belongs to
    the cut-off part of the vessel or touches its end: it would otherwise reach the open lumen,
    where the surface then closes it by a face that is not in the plane. The clipped annulus
    is planar all around, whoever owns the wall voxels there."""
    c0 = np.asarray(cut["centre_mm"], float)
    n = np.asarray(cut["normal"], float)
    n = n / np.linalg.norm(n)
    tube = cut.get("tube") or {}
    semi = tube.get("semi_axes_far_near") or [0.0]
    radius = max(float(cut["lumen_radius_mm"]), float(max(semi))) + margin_mm
    reach = radius + 8.0
    lo = np.maximum(np.floor((c0 - reach) / h).astype(int) + pad, 0)
    hi = np.minimum(np.ceil((c0 + reach) / h).astype(int) + 1 + pad, f.shape)
    ax = [np.arange(a, b) for a, b in zip(lo, hi, strict=True)]
    grid = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
    rel = (grid - pad) * h - c0
    s_ = rel @ n
    lat = np.linalg.norm(rel - s_[:, None] * n, axis=1)
    sel = (s_ > -2.0 * h) & (lat <= radius)
    g = grid[sel]
    f[tuple(g.T)] = np.maximum(f[tuple(g.T)], s_[sel].astype(np.float32))
    return 1


def build_surface(model: W.TissueModel, params: MeshParams) -> SurfaceResult:
    h = model.h
    tissue = model.tissue > 0
    pad = 6
    tissue_p = np.pad(tissue, pad)
    blood_p = np.pad(model.blood, pad)
    warnings: list[str] = []
    report: dict = {}
    f = signed_distance(tissue_p, h, params.sdf_sigma_voxels)
    report["cut_planes_clipped"] = (
        clip_cut_planes(f, model, pad, h, params.clip_cut_arteries, params.cut_footprint_mm)
        if params.clip_cut_planes
        else 0
    )
    f[f == 0] = 1e-6
    # coarse sampling grid
    shape_mm = (np.asarray(tissue_p.shape) - 1) * h
    n_c = np.floor(shape_mm / params.surface_mm).astype(int) + 1
    offset = np.zeros(3)
    if params.sample_jitter_seed:
        offset = (
            np.random.default_rng(params.sample_jitter_seed).uniform(0.15, 0.85, 3)
            * params.surface_mm
        )
        n_c = np.floor((shape_mm - offset) / params.surface_mm).astype(int) + 1
    axes = [offset[i] + np.arange(n) * params.surface_mm for i, n in enumerate(n_c)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), 0).reshape(3, -1)
    f_coarse = ndi.map_coordinates(f, grid / h, order=1, mode="nearest").reshape(n_c)
    f_coarse[f_coarse == 0] = 1e-6
    pts, tris = contour(f_coarse, params.surface_mm, offset)
    pts, tris, n_pieces = tidy_surface(pts, tris)
    report["surface_components_before_filter"] = n_pieces
    if n_pieces > 1:
        warnings.append(f"iso-surface had {n_pieces} pieces; kept the largest")
    gradient = np.gradient(f, h)

    n_merged = 0
    for _k in range(3):
        pts, tris, k = collapse_short_surface_edges(
            pts, tris, params.short_edge_fraction * params.surface_mm
        )
        n_merged += k
        if k == 0:
            break
    report["short_edges_collapsed"] = n_merged
    frozen = thin_contact_vertices(pts, tris, 0.9 * params.surface_mm)
    report["frozen_vertices"] = int(frozen.sum())
    pts = relax_surface(
        pts, tris, f, gradient, h, params.relax_iterations, 0.3 * params.surface_mm, frozen=frozen
    )
    # outward of tissue = along +grad f
    a, b, c = (pts[tris[:, i]] for i in range(3))
    nrm = np.cross(b - a, c - a)
    cen = (a + b + c) / 3
    g = np.stack([_interp(gi, cen, h) for gi in gradient], 1)
    if (np.einsum("ij,ij->i", nrm, g) < 0).mean() > 0.5:
        tris = tris[:, ::-1].copy()
        nrm = -nrm
    # classification of every triangle by the nearest blood / outside distance
    blood_any = blood_p > 0
    outside = ~tissue_p & ~blood_any
    d_blood, idx_blood = ndi.distance_transform_edt(~blood_any, sampling=h, return_indices=True)
    d_out = ndi.distance_transform_edt(~outside, sampling=h)
    # probe a little outside the tissue along the gradient of f: blood there = cavity face
    gn = g / (np.linalg.norm(g, axis=1, keepdims=True) + 1e-12)
    probe = cen + 0.9 * h * gn
    db = _interp(d_blood.astype(np.float32), probe, h)
    do = _interp(d_out.astype(np.float32), probe, h)
    ci = np.clip(np.rint(probe / h).astype(int), 0, np.array(blood_p.shape) - 1)
    nearest = idx_blood[:, ci[:, 0], ci[:, 1], ci[:, 2]]
    chamber = blood_p[nearest[0], nearest[1], nearest[2]]
    cls = np.where(db < do, chamber, 0).astype(np.int64)
    nbr = triangle_neighbours(tris)
    cls = regularize_classes(cls, nbr)
    cls = merge_small_regions(cls, nbr, params.min_region_triangles)
    cls = remove_tips(cls, nbr)
    for _ in range(3):
        cls = remove_pinches(cls, tris, nbr)
        cls = remove_tips(cls, nbr)
    pts, tris, cls, n_split = split_loop_chords(pts, tris, cls)
    report["loop_chord_edges_split"] = n_split
    # shift to the unpadded grid frame (index*h of the unpadded array)
    pts = pts - pad * h
    cen = cen - pad * h
    if params.outer_smoothing_iterations > 0:
        extent = (np.asarray(model.blood.shape) - 1) * h
        fixed = ((pts < 1.6) | (pts > extent - 1.6)).any(1)
        for cut in model.cuts:
            plane = np.abs((pts - np.asarray(cut["centre_mm"])) @ np.asarray(cut["normal"]))
            lateral = np.linalg.norm(
                (pts - np.asarray(cut["centre_mm"]))
                - ((pts - np.asarray(cut["centre_mm"])) @ np.asarray(cut["normal"]))[:, None]
                * np.asarray(cut["normal"]),
                axis=1,
            )
            fixed |= (plane < 2.5) & (lateral < cut["lumen_radius_mm"] * 1.25 + 8.0)
        pts, n_smoothed = smooth_outer_surface(
            pts, tris, cls, fixed, params.outer_smoothing_iterations
        )
        report["outer_vertices_smoothed"] = n_smoothed
        if params.cut_rim_fairing_mm > 0:
            report["cut_rim_vertices_faired"] = fair_cut_rims(
                pts, tris, model.cuts, max_move=params.cut_rim_fairing_mm, slab_mm=0.6
            )
        if params.cut_snap_mm > 0:
            report["cut_vertices_snapped"] = snap_cut_faces(
                pts, tris, model.cuts, slab_mm=params.cut_snap_mm
            )
            if params.cut_rim_rings > 0:
                report["cut_rim_vertices_projected"] = plane_cut_rim_loops(
                    pts, tris, cls, model.cuts, rings=params.cut_rim_rings, fixed=fixed
                )
    report["surface"] = {
        "vertices": len(pts),
        "triangles": len(tris),
        "open_edges": edge_manifold_report(tris)[0],
        "nonmanifold_edges": edge_manifold_report(tris)[1],
    }
    if report["surface"]["open_edges"] or report["surface"]["nonmanifold_edges"]:
        warnings.append(f"iso-surface is not a closed manifold: {report['surface']}")
    return SurfaceResult(pts, tris, cls, report, warnings)


def assemble_surfaces(model: W.TissueModel, surf: SurfaceResult):
    """Triangle rows (with ids) from the classified surface plus closure disks.

    Returns (triangles, ids, is_closure, report, warnings, end_faces); ``end_faces`` flags
    the input surface triangles of the annular wall cut faces at vessel ends.
    """
    pts, tris, cls = surf.points, surf.triangles, surf.cls
    warnings = list(surf.warnings)
    nbr = triangle_neighbours(tris)
    out_tris = tris.copy()
    cavity = cls > 0
    out_tris[cavity] = tris[cavity][:, ::-1]  # cavity-outward = into tissue
    ids = np.where(cavity, np.vectorize(CAVITY_SURFACE.get)(np.maximum(cls, 1)), EPICARDIUM)
    ids = ids.astype(np.int64)
    # annular wall cut faces at vessel ends (cut planes and the scan border): they keep the
    # epicardial id; their nodes are reported as vessel ends
    centre = pts[tris].mean(1)
    a, b, c = (pts[tris[:, i]] for i in range(3))
    n_tri = np.cross(b - a, c - a)
    n_tri /= np.linalg.norm(n_tri, axis=1, keepdims=True) + 1e-300
    end_faces = np.zeros(len(tris), bool)
    for cut in model.cuts:
        cc, nn = np.array(cut["centre_mm"]), np.array(cut["normal"])
        rel = centre - cc
        s = rel @ nn
        lat = np.linalg.norm(rel - s[:, None] * nn, axis=1)
        r_cut = cut["lumen_radius_mm"] * 1.25 + 4.0 + 2.0
        end_faces |= (cls == 0) & (np.abs(s) < 1.6) & (lat < r_cut) & (np.abs(n_tri @ nn) > 0.7)
    extent = (np.asarray(model.blood.shape) - 1) * model.h
    for axis in range(3):
        for edge in (0.0, extent[axis]):
            end_faces |= (
                (cls == 0) & (np.abs(centre[:, axis] - edge) < 1.6) & (np.abs(n_tri[:, axis]) > 0.7)
            )
    rows = [out_tris]
    row_ids = [ids]
    closure = [np.zeros(len(out_tris), bool)]
    # boundary loops of each cavity against the neighboring class
    loops_report = []
    la_caps = 0
    la_loops = []
    ra_loops = []
    und = np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1)
    forbidden = set(map(tuple, np.unique(und, axis=0).tolist()))
    for k in sorted(set(cls[cavity].tolist())):
        sel = np.flatnonzero(cls == k)
        by_neighbour: dict[int, list[tuple[int, int]]] = {}
        for t in sel:
            for e in range(3):
                nb = nbr[t, e]
                other = cls[nb] if nb >= 0 else -1
                if other != k:
                    # cavity rows are flipped: the directed edge runs against the stored one
                    u, v = tris[t, (e + 1) % 3], tris[t, e]
                    by_neighbour.setdefault(int(other), []).append((int(u), int(v)))
        for other, edges in by_neighbour.items():
            loops, simple = _trace_loops(edges)
            if not simple:
                warnings.append(f"cavity {k}/{other}: boundary loops are not simple cycles")
            for loop in loops:
                if len(loop) < 3:
                    warnings.append(f"degenerate boundary loop {k}/{other} ignored")
                    continue
                # the closing disk traverses the boundary edges the other way round
                disk, clean = triangulate_loop(pts, loop[::-1], forbidden)
                if not clean:
                    warnings.append(
                        f"cap disk of loop {k}/{other}: no triangulation avoids the wall edges"
                    )
                kind = None
                downstream = None
                if other > 0:
                    pair = (k, other)
                    if pair in ORIFICE_DISK:
                        downstream, kind = other, ORIFICE_DISK[pair]
                    elif pair[::-1] in ORIFICE_DISK:
                        continue  # handled from the upstream side
                elif other == 0:
                    if k in DISTAL_DISK:
                        kind = DISTAL_DISK[k]
                    elif k == W.CH_LA:
                        kind = LA_VEIN_CAP_IDS[
                            min(la_caps, len(LA_VEIN_CAP_IDS) - 1)
                        ]  # provisional
                        la_caps += 1
                    elif k == W.CH_RA:
                        kind = CAVA_CAP_IDS[0]  # provisional; SVC/IVC fixed below
                if kind is None:
                    warnings.append(f"unexpected boundary loop between classes {k} and {other}")
                    kind = 199
                if k in CLOSED_CAVITIES and k != downstream:
                    rows.append(disk)
                    row_ids.append(np.full(len(disk), CAVITY_SURFACE[k]))
                    closure.append(np.ones(len(disk), bool))
                rows.append(disk)
                row_ids.append(np.full(len(disk), kind))
                closure.append(np.zeros(len(disk), bool))
                if downstream in CLOSED_CAVITIES:
                    rows.append(disk[:, ::-1])
                    row_ids.append(np.full(len(disk), CAVITY_SURFACE[downstream]))
                    closure.append(np.ones(len(disk), bool))
                xyz = pts[loop]
                cc = xyz.mean(0)
                w = np.linalg.eigvalsh(np.cov((xyz - cc).T))
                if other == 0 and k == W.CH_LA:
                    la_loops.append((len(loops_report), len(rows) - 1, cc))
                if other == 0 and k == W.CH_RA:
                    # the cap disk is the last block appended (no downstream cavity here)
                    ra_loops.append((len(loops_report), len(rows) - 1, float(cc[2])))
                loops_report.append(
                    {
                        "id": int(kind),
                        "cavity": int(k),
                        "neighbour": int(other),
                        "nodes": len(loop),
                        "centre_mm": cc.tolist(),
                        "mean_radius_mm": float(np.linalg.norm(xyz - cc, axis=1).mean()),
                        "planarity_rms_mm": float(np.sqrt(w[0])),
                        "disk_triangles": len(disk),
                    }
                )
    # pulmonary vein caps 183..186 by position (right superior, right inferior, left superior,
    # left inferior; the rule of ``anatomy/native_ports.name_veins``)
    la_report = {"count": len(la_loops), "names": {}}
    if la_loops:

        def centroid(ch):
            return np.argwhere(model.blood == ch).mean(0) * model.h

        la_c, ra_c = centroid(W.CH_LA), centroid(W.CH_RA)
        ventricles = 0.5 * (centroid(W.CH_LV) + centroid(W.CH_RV))
        up = 0.5 * (la_c + ra_c) - ventricles
        up /= np.linalg.norm(up) + 1e-300
        left = centroid(W.CH_LV) - ra_c
        left -= (left @ up) * up
        left /= np.linalg.norm(left) + 1e-300
        centres = np.array([r[2] for r in la_loops])
        lateral = (centres - la_c) @ left
        vertical = (centres - la_c) @ up
        if len(la_loops) == 4:
            by_left = np.argsort(lateral)
            sides = {int(i): ("r" if k < 2 else "l") for k, i in enumerate(by_left)}
        else:
            sides = {i: ("l" if lateral[i] > 0 else "r") for i in range(len(la_loops))}
        slots = {"rs": 0, "ri": 1, "ls": 2, "li": 3}
        taken: dict[int, str] = {}
        for side in ("r", "l"):
            members = sorted((i for i in sides if sides[i] == side), key=lambda i: -vertical[i])
            for rank, i in enumerate(members):
                if len(members) == 1:
                    name = side + ("s" if vertical[i] >= 0 else "i")
                else:
                    name = side + ("s" if rank == 0 else "i")
                slot = slots[name]
                if len(taken) >= 4:
                    warnings.append(
                        f"more than four left atrial vein mouths ({len(la_loops)}): the loop "
                        f"{loops_report[la_loops[i][0]]} has no cap id"
                    )
                    loops_report[la_loops[i][0]]["id"] = 199
                    row_ids[la_loops[i][1]] = np.full(len(rows[la_loops[i][1]]), 199)
                    continue
                while slot in taken:  # more veins on one side than the two slots: next free
                    slot = (slot + 1) % 4
                taken[slot] = name
                report_index, row_slot, _c = la_loops[i]
                kind = LA_VEIN_CAP_IDS[slot]
                row_ids[row_slot] = np.full(len(rows[row_slot]), kind)
                loops_report[report_index]["id"] = kind
                la_report["names"][int(kind)] = "pv_" + name
        if len(la_loops) != 4:
            warnings.append(
                f"la_vein_count={len(la_loops)}: the left atrium has {len(la_loops)} pulmonary "
                "vein mouths instead of four (common trunk or a missing vein); numbered by position"
            )
    # caval caps: the loop above the RA blood centroid is the SVC (181), below it the IVC (182)
    if ra_loops:
        ra_z = float(np.argwhere(model.blood == W.CH_RA)[:, 2].mean() * model.h)
        # grid frame z is the RAS z axis (superior = larger z)
        for report_index, row_slot, z in ra_loops:
            kind = CAVA_CAP_IDS[0] if z > ra_z else CAVA_CAP_IDS[1]
            row_ids[row_slot] = np.full(len(rows[row_slot]), kind)
            loops_report[report_index]["id"] = kind
        used = [loops_report[i]["id"] for i, _, _ in ra_loops]
        if len(set(used)) != len(used):
            warnings.append(f"caval caps are not one SVC and one IVC (ids {used})")
    return (
        np.concatenate(rows),
        np.concatenate(row_ids),
        np.concatenate(closure),
        {"loops": loops_report, "la_veins": la_report},
        warnings,
        end_faces,
    )


def closed_surface_volume(points, tris):
    """(divergence-theorem volume, open edges, non-opposite edges) of a triangle set."""
    a, b, c = (points[tris[:, i]] for i in range(3))
    vol = float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6)
    e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    n = points.shape[0]
    fwd = e[:, 0].astype(np.int64) * n + e[:, 1]
    bwd = e[:, 1].astype(np.int64) * n + e[:, 0]
    uf, cf = np.unique(fwd, return_counts=True)
    ub = np.unique(bwd)
    unmatched = np.setdiff1d(uf, ub).size
    return vol, int(unmatched), int((cf > 1).sum())


def tet_quality(nodes, cells):
    """Per-cell volume, mean-ratio quality in [0,1] and dihedral angles (deg) min/max."""
    p = nodes[cells]
    a, b, c, d = (p[:, i] for i in range(4))
    vol = np.einsum("ij,ij->i", np.cross(b - a, c - a), d - a) / 6
    edges = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    l2 = sum(((p[:, i] - p[:, j]) ** 2).sum(1) for i, j in edges)
    q = 12.0 * (3.0 * np.abs(vol)) ** (2.0 / 3.0) / np.maximum(l2, 1e-300)
    # dihedral angles from outward face normals (face i is opposite vertex i)
    normals = []
    for i in range(4):
        u, v, w = [j for j in range(4) if j != i]
        nrm = np.cross(p[:, v] - p[:, u], p[:, w] - p[:, u])
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-300
        flip = ((p[:, i] - p[:, u]) * nrm).sum(1) > 0
        nrm[flip] *= -1
        normals.append(nrm)
    ang = []
    for i in range(4):
        for j in range(i + 1, 4):
            cosang = -(normals[i] * normals[j]).sum(1)
            ang.append(np.degrees(np.arccos(np.clip(cosang, -1, 1))))
    ang = np.stack(ang, 1)
    return vol, q, ang.min(1), ang.max(1)


def _tetgen_child(connection, pts_mm, tris, holes, switches):
    try:
        import tetgen

        gen = tetgen.TetGen(pts_mm, tris.astype(np.int32))
        if holes is not None:
            for seed in np.asarray(holes, dtype=float).reshape(-1, 3):
                gen.add_hole(seed)
        nodes, tets, *_ = gen.tetrahedralize(switches=switches)
        connection.send(("ok", np.asarray(nodes, float), np.asarray(tets, np.int64)))
    except Exception as exc:  # reported to the parent as a failed attempt
        connection.send(("error", f"{type(exc).__name__}: {exc}", None))
    finally:
        connection.close()


def tetrahedralize(pts_mm, tris, params: MeshParams, holes=None, timeout_s=600.0):
    """TetGen in a child process: it can hang on a poor surface, which then counts as a failure."""
    import multiprocessing as mp

    t0 = time.time()
    max_vol = params.edge_mm**3 / (6.0 * np.sqrt(2.0))
    sw = f"pYq{params.quality_ratio}/{params.min_dihedral}a{max_vol:.6g}Q"
    ctx = mp.get_context("fork")
    parent, child = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=_tetgen_child, args=(child, pts_mm, tris, holes, sw), daemon=True)
    proc.start()
    child.close()
    if not parent.poll(timeout_s):
        proc.kill()
        proc.join()
        raise RuntimeError(f"TetGen did not finish within {timeout_s:.0f} s")
    status, first, second = parent.recv()
    proc.join()
    if status != "ok":
        raise RuntimeError(first)
    nodes, tets = first, second
    if not np.allclose(nodes[: len(pts_mm)], pts_mm, atol=1e-9):
        raise RuntimeError("TetGen did not keep the surface nodes in order")
    return nodes, tets, {"switches": sw, "seconds": time.time() - t0}


def cell_labels(model: W.TissueModel, nodes_mm, cells):
    """Solver cell label from the tissue image (nearest tissue voxel for centroids outside)."""
    h = model.h
    cen = nodes_mm[cells].mean(1)
    idx = np.rint(cen / h).astype(int)
    idx = np.clip(idx, 0, np.array(model.tissue.shape) - 1)
    lab = model.tissue[tuple(idx.T)].astype(np.int64)
    miss = lab == 0
    if miss.any():
        _, near = ndi.distance_transform_edt(model.tissue == 0, return_indices=True)
        lab[miss] = model.tissue[tuple(near[:, idx[miss, 0], idx[miss, 1], idx[miss, 2]])]
    return lab, int(miss.sum())


# labels whose cells may own the wall triangles of each cavity (subsets of the contract's sets:
# the aortic ring never touches the RV or the LA, the tricuspid ring never the LV)
WALL_OWNER_LABELS = {
    130: (30, 31, 34, 36),
    131: (31, 35, 37),
    132: (32, 36),
    133: (33, 37),
}
CHAMBER_MYOCARDIUM = {130: 30, 131: 31, 132: 32, 133: 33}
RING_LABELS = (34, 35, 36, 37)
WALL_MYOCARDIUM = (30, 31, 32, 33)
SOLVER_LABELS = (30, 31, 32, 33, 34, 35, 36, 37, 40)


def _face_tables(cells):
    n = len(cells)
    local = np.array([[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]])
    faces = cells[:, local].reshape(-1, 3)
    owner = np.repeat(np.arange(n), 4)
    nn = int(cells.max()) + 1
    srt = np.sort(faces, axis=1).astype(np.int64)
    key = srt[:, 0] * nn * nn + srt[:, 1] * nn + srt[:, 2]
    order = np.argsort(key, kind="stable")
    ks = key[order]
    same = np.flatnonzero(ks[1:] == ks[:-1])
    pairs = np.stack([owner[order[same]], owner[order[same + 1]]], 1)
    return key, owner, pairs, nn


def boundary_face_owner(cells, tris, *, with_adjacency=False):
    """Owner of each surface row (-1 for cell-less rows), optionally with cell neighbors."""
    key, owner, pairs, nn = _face_tables(cells)
    order = np.argsort(key, kind="stable")
    ks = key[order]
    srt = np.sort(tris, axis=1).astype(np.int64)
    tkey = srt[:, 0] * nn * nn + srt[:, 1] * nn + srt[:, 2]
    pos = np.searchsorted(ks, tkey)
    pos = np.minimum(pos, len(ks) - 1)
    found = ks[pos] == tkey
    out = np.where(found, owner[order[pos]], -1)
    return (out, pairs) if with_adjacency else out


def myocardial_node_volume(nodes_mm, cells, labels):
    """Lumped volume (a quarter of every incident myocardial cell) per node over the median.

    Returns (ratio, is_myocardial_node, is_ring_interface_node): the EP mesh keeps only the
    myocardial cells, so this is the nodal capacity of a ventricular/atrial EP node. A node
    shared with a ring (labels 34-37) can be squeezed to a sliver of it.
    """
    p = nodes_mm[cells]
    vol = (
        np.abs(
            np.einsum("ij,ij->i", np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), p[:, 3] - p[:, 0])
        )
        / 6.0
    )
    myo = np.isin(labels, WALL_MYOCARDIUM)
    lump = np.bincount(
        cells[myo].ravel(), weights=np.repeat(vol[myo] / 4.0, 4), minlength=len(nodes_mm)
    )
    has = lump > 0
    ring = np.zeros(len(nodes_mm), bool)
    ring[cells[np.isin(labels, RING_LABELS)].ravel()] = True
    ratio = lump / max(float(np.median(lump[has])), 1e-300)
    return ratio, has, has & ring


def guard_thin_myocardium(
    nodes_mm, cells, labels, tris=None, ids=None, closure=None, threshold=0.05, passes=3
):
    """No myocardial sliver between a ring and the surface: a ring/myocardium interface node whose
    myocardial lumped volume is below ``threshold`` x the median gives its myocardial cells to the
    ring they touch (the EP mesh then has no node there). Returns (labels, report)."""
    labels = labels.copy()
    ratio, has, iface = myocardial_node_volume(nodes_mm, cells, labels)
    rep = {
        "threshold": threshold,
        "min_myocardial_node_over_median_before": float(ratio[has].min()),
        "min_interface_node_over_median_before": float(ratio[iface].min()) if iface.any() else None,
        "interface_nodes_below_before": int((ratio[iface] < threshold).sum()),
        "cells_given_to_rings": 0,
    }
    allowed = {}  # cells owning a cavity wall keep a label the wall rules admit
    if tris is not None:
        owner = boundary_face_owner(cells, tris)
        for row in np.flatnonzero(np.isin(ids, list(WALL_OWNER_LABELS)) & ~closure & (owner >= 0)):
            lab_ok = set(WALL_OWNER_LABELS[int(ids[row])])
            c = int(owner[row])
            allowed[c] = allowed.get(c, lab_ok) & lab_ok
    for _ in range(passes):
        ratio, has, iface = myocardial_node_volume(nodes_mm, cells, labels)
        thin = iface & (ratio < threshold)
        if not thin.any():
            break
        is_myo = np.isin(labels, WALL_MYOCARDIUM)
        cand = np.flatnonzero(is_myo & thin[cells].any(1))
        ring_cells = np.flatnonzero(np.isin(labels, RING_LABELS))
        node_ring = {}
        for c in ring_cells:
            for v in cells[c]:
                node_ring.setdefault(int(v), []).append(int(labels[c]))
        changed = 0
        for c in cand:
            votes = [lab for v in cells[c] for lab in node_ring.get(int(v), [])]
            if c in allowed:
                votes = [v for v in votes if v in allowed[c]]
            if votes:
                labels[c] = max(set(votes), key=votes.count)
                changed += 1
        rep["cells_given_to_rings"] += changed
        if changed == 0:
            break
    ratio, has, iface = myocardial_node_volume(nodes_mm, cells, labels)
    rep["min_myocardial_node_over_median"] = float(ratio[has].min())
    rep["min_interface_node_over_median"] = float(ratio[iface].min()) if iface.any() else None
    rep["interface_nodes_below"] = int((ratio[iface] < threshold).sum())
    return labels, rep


def regularize_cell_labels(nodes_mm, cells, labels, tris, ids, closure, passes=3):
    """Clean the voxel-sampled cell labels: majority smoothing, wall-owner rules, stray cells.

    1. a cell whose face neighbors outvote it for another label takes that label;
    2. cells owning a cavity wall triangle must carry a label of ``WALL_OWNER_LABELS`` (e.g.
       the aortic ring never sits on the RV or LA wall): they take the best-supported allowed
       label among their neighbors (else the chamber myocardium);
    3. every ring is one face-connected piece and no label keeps islands of fewer than
       20 cells: pieces other than the largest take the majority label of their surroundings.
    Returns (labels, report).
    """
    labels = labels.copy()
    n = len(cells)
    key, owner, pairs, nn = _face_tables(cells)
    p = nodes_mm[cells]
    vol = (
        np.abs(
            np.einsum("ij,ij->i", np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), p[:, 3] - p[:, 0])
        )
        / 6
    )
    adj = sp.coo_matrix(
        (
            np.ones(2 * len(pairs)),
            (np.r_[pairs[:, 0], pairs[:, 1]], np.r_[pairs[:, 1], pairs[:, 0]]),
        ),
        shape=(n, n),
    ).tocsr()
    lab_index = {lab: i for i, lab in enumerate(SOLVER_LABELS)}
    lut = np.full(int(max(labels.max(), max(SOLVER_LABELS))) + 1, -1)
    for lab, i in lab_index.items():
        lut[lab] = i
    report = {"smoothing_changes": [], "wall_owner_changes": 0, "island_cells_relabelled": 0}

    def votes():
        z = np.zeros((n, len(SOLVER_LABELS)))
        z[np.arange(n), lut[labels]] = vol
        return adj @ z

    # wall faces: cavity row -> (owner cell) through the face keys of the cells
    uk, first = np.unique(key, return_index=True)
    face_owner = owner[first]
    counts = np.diff(np.r_[np.searchsorted(np.sort(key), uk), len(key)])
    boundary_key = uk[counts == 1]
    boundary_owner = dict(zip(boundary_key.tolist(), face_owner[counts == 1].tolist(), strict=True))
    srt = np.sort(tris, axis=1).astype(np.int64)
    tkey = srt[:, 0] * nn * nn + srt[:, 1] * nn + srt[:, 2]
    wall_rows = np.flatnonzero(np.isin(ids, list(WALL_OWNER_LABELS)) & ~closure)
    wall_cell = np.array([boundary_owner.get(int(tkey[r]), -1) for r in wall_rows])
    keep_rows = wall_cell >= 0
    wall_rows, wall_cell = wall_rows[keep_rows], wall_cell[keep_rows]
    wall_id = ids[wall_rows]

    def enforce_owners():
        changed = 0
        for _ in range(10):
            v = votes()
            bad = []
            for cid, allowed in WALL_OWNER_LABELS.items():
                sel = wall_id == cid
                cells_c = wall_cell[sel]
                wrong = ~np.isin(labels[cells_c], allowed)
                bad.append((cid, np.unique(cells_c[wrong])))
            if not any(len(b) for _, b in bad):
                break
            for cid, cs in bad:
                allowed = WALL_OWNER_LABELS[cid]
                cols = [lab_index[a] for a in allowed]
                for c in cs:
                    sub = v[c, cols]
                    best = (
                        allowed[int(np.argmax(sub))] if sub.max() > 0 else CHAMBER_MYOCARDIUM[cid]
                    )
                    labels[c] = best
                    changed += 1
        return changed

    for _ in range(passes):
        v = votes()
        own = v[np.arange(n), lut[labels]] + vol
        best = v.argmax(1)
        alt = v[np.arange(n), best]
        change = (best != lut[labels]) & (alt > own)
        report["smoothing_changes"].append(int(change.sum()))
        if not change.any():
            break
        labels[change] = np.asarray(SOLVER_LABELS)[best[change]]
    report["wall_owner_changes"] += enforce_owners()

    # stray pieces
    for _ in range(3):
        moved = 0
        for lab in SOLVER_LABELS:
            sel = labels == lab
            if not sel.any():
                continue
            sub = adj[sel][:, sel]
            ncomp, comp = sp.csgraph.connected_components(sub, directed=False)
            if ncomp == 1:
                continue
            sizes = np.bincount(comp)
            main = int(sizes.argmax())
            small = [k for k in range(ncomp) if k != main and (lab in RING_LABELS or sizes[k] < 20)]
            if not small:
                continue
            ids_sel = np.flatnonzero(sel)
            v = votes()
            v[:, lab_index[lab]] = -1
            for k in small:
                for c in ids_sel[comp == k]:
                    if v[c].max() > 0:
                        labels[c] = SOLVER_LABELS[int(v[c].argmax())]
                        moved += 1
        report["island_cells_relabelled"] += moved
        report["wall_owner_changes"] += enforce_owners()
        if moved == 0:
            break
    return labels, report


def enclosed_voids(model: W.TissueModel):
    """Seed points (grid mm) inside every void that is not connected to the outside."""
    void = model.tissue == 0
    void = np.pad(void, 1, constant_values=True)
    lab, n = ndi.label(void)
    outer = lab[0, 0, 0]
    seeds = []
    for k in range(1, n + 1):
        if k == outer:
            continue
        idx = np.argwhere(lab == k)
        if len(idx) < 5:
            continue
        d = ndi.distance_transform_edt(lab == k)
        centre = np.unravel_index(np.argmax(d), d.shape)
        seeds.append((np.array(centre) - 1) * model.h)
    return np.array(seeds)


# --------------------------------------------------------------------------------------
# sliver removal by edge collapse
# --------------------------------------------------------------------------------------


def _min_dihedral(nodes, cells):
    if len(cells) == 0:
        return np.zeros(0), np.zeros(0)
    vol, _q, dmin, _dmax = tet_quality(nodes, cells)
    return vol, dmin


def collapse_slivers(
    nodes, cells, tris, cls, protected, threshold_deg=6.0, max_passes=6, reasons=None
):
    """Remove flat boundary-wedge tetrahedra by edge collapse (fixed policy, no tuning).

    ``cells``/``tris`` are updated consistently (the surface follows the collapsed
    vertices); ``protected`` nodes (class-boundary vertices, later disk loops) are never
    removed. A collapse needs the link conditions in the tetrahedral mesh and, for surface
    edges, in the surface; it is accepted only if no tetrahedron inverts, no surface
    triangle turns by more than 60 degrees and the worst dihedral angle of the affected
    tetrahedra improves. Returns (cells, tris, cls, removed_nodes mask, report).
    """
    from collections import Counter

    reasons = Counter() if reasons is None else reasons
    nodes = nodes.copy()
    cells = cells.copy()
    tris = tris.copy()
    alive_t = np.ones(len(cells), bool)
    alive_s = np.ones(len(tris), bool)
    n = len(nodes)
    removed = np.zeros(n, bool)
    protected = np.asarray(protected, bool)
    stats = {"attempted": 0, "collapsed": 0, "passes": 0}

    def build():
        inc = [set() for _ in range(n)]
        for i in np.flatnonzero(alive_t):
            for v in cells[i]:
                inc[v].add(i)
        sinc = [set() for _ in range(n)]
        for i in np.flatnonzero(alive_s):
            for v in tris[i]:
                sinc[v].add(i)
        return inc, sinc

    inc, sinc = build()
    for _pass in range(max_passes):
        _, dmin_all = _min_dihedral(nodes, cells[alive_t])
        idx_alive = np.flatnonzero(alive_t)
        bad = idx_alive[dmin_all < threshold_deg]
        if len(bad) == 0:
            break
        stats["passes"] += 1
        progressed = 0
        for ti in bad:
            if not alive_t[ti]:
                continue
            tet = cells[ti]
            _, d_here = _min_dihedral(nodes, cells[ti : ti + 1])
            if d_here[0] >= threshold_deg:
                continue
            best = None
            for a in range(4):
                for b in range(a + 1, 4):
                    for u, v in ((tet[a], tet[b]), (tet[b], tet[a])):  # remove u, keep v
                        if removed[u] or protected[u]:
                            reasons["protected"] += 1
                            continue
                        su, sv = bool(sinc[u]), bool(sinc[v])
                        common_s = {w for t_ in sinc[u] & sinc[v] for w in tris[t_]} - {u, v}
                        on_surface_edge = len(sinc[u] & sinc[v]) > 0
                        if su and sv and not on_surface_edge:
                            reasons["pinch"] += 1
                            continue  # would pinch the surface
                        if on_surface_edge and (len(sinc[u] & sinc[v]) != 2 or len(common_s) != 2):
                            reasons["surface_link"] += 1
                            continue
                        around_u = inc[u]
                        with_edge = inc[u] & inc[v]
                        link = {w for t_ in with_edge for w in cells[t_]} - {u, v}
                        nu = {w for t_ in around_u for w in cells[t_]} - {u}
                        nv = {w for t_ in inc[v] for w in cells[t_]} - {v}
                        if (nu & nv) - {u, v} != link:
                            reasons["tet_link"] += 1
                            continue
                        keep_t = [t_ for t_ in around_u if t_ not in with_edge]
                        new_cells = cells[keep_t].copy()
                        new_cells[new_cells == u] = v
                        old_all = cells[list(around_u)]
                        v_new, d_new = _min_dihedral(nodes, new_cells)
                        if len(new_cells) and ((v_new <= 0).any()):
                            reasons["inverts"] += 1
                            continue
                        _, d_old = _min_dihedral(nodes, old_all)
                        new_min = d_new.min() if len(d_new) else 90.0
                        if new_min <= d_old.min() + 0.5:
                            reasons["no_gain"] += 1
                            continue
                        # surface triangles around u must not fold
                        ok = True
                        for t_ in sinc[u] - sinc[v]:
                            old_n = _face_normals(nodes, tris[t_][None])[0]
                            moved = np.where(tris[t_] == u, v, tris[t_])
                            new_n = _face_normals(nodes, moved[None])[0]
                            if old_n @ new_n < 0.5:
                                ok = False
                                break
                        if not ok:
                            reasons["surface_fold"] += 1
                            continue
                        if best is None or new_min > best[0]:
                            best = (new_min, u, v, keep_t, with_edge)
            stats["attempted"] += 1
            if best is None:
                continue
            _, u, v, keep_t, with_edge = best
            for t_ in with_edge:
                alive_t[t_] = False
                for w in cells[t_]:
                    inc[w].discard(t_)
            for t_ in keep_t:
                cells[t_][cells[t_] == u] = v
                inc[v].add(t_)
            inc[u] = set()
            for t_ in list(sinc[u]):
                if v in tris[t_]:
                    alive_s[t_] = False
                    for w in tris[t_]:
                        sinc[w].discard(t_)
                else:
                    tris[t_][tris[t_] == u] = v
                    sinc[v].add(t_)
            sinc[u] = set()
            removed[u] = True
            stats["collapsed"] += 1
            progressed += 1
        if progressed == 0:
            break
    stats["reasons"] = dict(reasons)
    return cells[alive_t], tris[alive_s], cls[alive_s], removed, stats


def face_keys(faces, n):
    """Order-independent integer key of every triangle: its sorted node ids packed in base ``n``."""
    f = np.sort(np.asarray(faces, np.int64), 1)
    return (f[:, 0] * n + f[:, 1]) * n + f[:, 2]


def drop_small_components(nodes, cells, tris, cls, max_fraction=0.02):
    """Keep the largest face-connected group of tetrahedra; smaller groups (pinched-off
    nubs) are removed with their surface triangles and unused nodes. Returns
    (nodes, cells, tris, cls, n_dropped_cells, old_to_new node map)."""
    n = len(nodes)
    faces = np.concatenate(
        [cells[:, [0, 1, 2]], cells[:, [0, 1, 3]], cells[:, [0, 2, 3]], cells[:, [1, 2, 3]]]
    )
    owner = np.tile(np.arange(len(cells)), 4)
    key = face_keys(faces, n)
    order = np.argsort(key, kind="stable")
    ks, os_ = key[order], owner[order]
    same = np.flatnonzero(ks[1:] == ks[:-1])
    graph = sp.coo_matrix((np.ones(len(same)), (os_[same], os_[same + 1])), shape=(len(cells),) * 2)
    ncomp, lab = connected_components(graph, directed=False)
    identity = np.arange(n)
    if ncomp == 1:
        return nodes, cells, tris, cls, 0, identity
    sizes = np.bincount(lab)
    main = sizes.argmax()
    drop_cells = lab != main
    if (sizes.sum() - sizes[main]) > max_fraction * len(cells):
        raise RuntimeError(f"tetrahedral mesh has {ncomp} large face-connected components")
    gone_faces = set(face_keys(faces[np.tile(drop_cells, 4)], n).tolist())
    keep_tri = np.array([k not in gone_faces for k in face_keys(tris, n)])
    cells = cells[~drop_cells]
    tris, cls = tris[keep_tri], cls[keep_tri]
    used = np.zeros(n, bool)
    used[cells.ravel()] = True
    remap = np.cumsum(used) - 1
    return (
        nodes[used],
        remap[cells],
        remap[tris],
        cls,
        int(drop_cells.sum()),
        np.where(used, remap, -1),
    )


# --------------------------------------------------------------------------------------
# node relocation (local optimization of the worst dihedral angle)
# --------------------------------------------------------------------------------------


def optimize_nodes(
    nodes,
    cells,
    tris,
    threshold_deg=12.0,
    ratio_threshold=0.15,
    passes=12,
    max_surface_move=0.8,
    max_interior_move=1.5,
    volume_floor=0.0,
    fixed_nodes=None,
    outward_normals=None,
):
    """Move nodes of poor tetrahedra to the nearby position with the best worst-cell score.

    A cell's score is min(min dihedral / threshold_deg, mean ratio / ratio_threshold, volume /
    volume_floor); cells below 1 are poor. Interior nodes move toward the centroid of their
    neighbors (or to a small perturbation); surface nodes may additionally move along the
    local normal (at most ``max_surface_move`` mm in either direction), which lifts the flat
    wedge tetrahedra under nearly planar surface pairs. A move is accepted only if it improves
    the worst score of the node's star, keeps every volume positive and does not turn any
    incident surface triangle by more than ~65 degrees. ``fixed_nodes`` remain
    exact. Nonzero rows of ``outward_normals`` are unit vectors that prevent
    motion inward from the supplied position, preserving an enclosed fluid film.
    Returns (nodes, report).
    """
    nodes = nodes.copy()
    n = len(nodes)
    fixed = np.zeros(n, dtype=bool)
    if fixed_nodes is not None:
        fixed[np.asarray(fixed_nodes, dtype=np.int64)] = True
    constrained_normals = (
        np.zeros_like(nodes) if outward_normals is None else np.asarray(outward_normals, float)
    )
    if constrained_normals.shape != nodes.shape or not np.isfinite(constrained_normals).all():
        raise ValueError("Outward constraints require one finite normal per node")
    length = np.linalg.norm(constrained_normals, axis=1)
    if ((length > 0) & (np.abs(length - 1) > 1e-8)).any():
        raise ValueError("Outward constraints must be unit vectors or zero")
    order = np.argsort(cells.ravel(), kind="stable")
    ptr = np.searchsorted(cells.ravel()[order], np.arange(n + 1))
    star_of = [order[ptr[v] : ptr[v + 1]] // 4 for v in range(n)]
    s_order = np.argsort(tris.ravel(), kind="stable")
    sptr = np.searchsorted(tris.ravel()[s_order], np.arange(n + 1))
    s_star = [s_order[sptr[v] : sptr[v + 1]] // 3 for v in range(n)]
    p0 = nodes.copy()
    rep = {"moves": 0, "passes": 0}
    rng = np.random.default_rng(0)

    def star_min(v):
        c = cells[star_of[v]]
        if len(c) == 0:
            return 90.0, True
        vol, q, dmin, _ = tet_quality(nodes, c)
        score = np.minimum(dmin / threshold_deg, q / ratio_threshold)
        if volume_floor > 0:
            score = np.minimum(score, vol / volume_floor)
        return float(score.min()), bool((vol > 0).all())

    for _p in range(passes):
        vol_all, q_all, dmin, _ = tet_quality(nodes, cells)
        score_all = np.minimum(dmin / threshold_deg, q_all / ratio_threshold)
        if volume_floor > 0:
            score_all = np.minimum(score_all, vol_all / volume_floor)
        bad = np.flatnonzero(score_all < 1.0)
        if len(bad) == 0:
            break
        rep["passes"] += 1
        todo = np.unique(cells[bad].ravel())
        moved = 0
        for v in todo:
            if fixed[v]:
                continue
            st = star_of[v]
            if len(st) == 0:
                continue
            cur, _ok = star_min(v)
            if cur >= 1.0:
                continue
            neigh = np.unique(cells[st].ravel())
            neigh = neigh[neigh != v]
            centroid = nodes[neigh].mean(0)
            x0 = nodes[v].copy()
            surf = len(s_star[v]) > 0
            cands = [x0 + lam * (centroid - x0) for lam in (0.3, 0.6, 1.0)]
            if surf:
                nrm = np.zeros(3)
                for t_ in s_star[v]:
                    a, b, c = nodes[tris[t_]]
                    nrm += np.cross(b - a, c - a)
                nrm /= np.linalg.norm(nrm) + 1e-300
                for depth in (0.2, 0.4, 0.6, 0.8):
                    if depth <= max_surface_move:
                        for sign in (-1.0, 1.0):
                            cands.append(x0 + sign * depth * nrm)
                            cands.append(centroid + sign * depth * nrm)
            else:
                cands.extend(x0 + rng.normal(size=3) * 0.3 for _k in range(4))
            best_val, best_x = cur, None
            for xc in cands:
                inward = min(float((xc - p0[v]) @ constrained_normals[v]), 0.0)
                xc = xc - inward * constrained_normals[v]
                if np.linalg.norm(xc - p0[v]) > (max_surface_move if surf else max_interior_move):
                    continue
                nodes[v] = xc
                val, pos = star_min(v)
                if not pos or val <= best_val + 0.01:
                    continue
                if surf:
                    fold = False
                    for t_ in s_star[v]:
                        a, b, c = nodes[tris[t_]]
                        a0, b0, c0 = (
                            (p0[tris[t_]] if False else nodes[tris[t_]]) if False else (None,) * 3
                        )
                        _ = (a0, b0, c0)
                        nn = np.cross(b - a, c - a)
                        nn /= np.linalg.norm(nn) + 1e-300
                        nodes[v] = x0
                        a, b, c = nodes[tris[t_]]
                        old = np.cross(b - a, c - a)
                        old /= np.linalg.norm(old) + 1e-300
                        nodes[v] = xc
                        if nn @ old < 0.4:
                            fold = True
                            break
                    if fold:
                        continue
                best_val, best_x = val, xc.copy()
            nodes[v] = x0 if best_x is None else best_x
            if best_x is not None:
                moved += 1
        rep["moves"] += moved
        if moved == 0:
            break
    return nodes, rep
