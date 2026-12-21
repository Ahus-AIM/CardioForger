"""Smooth epicardial fat layer on a frozen tetrahedral heart.

Stage of the joint-remesh route: (heart mesh, grid fat field, coronary surfaces,
parameters) -> fat tets sharing nodes with the frozen heart.

A. Footprint: covered exterior heart faces from the grid thickness, smoothed along
   the surface and cleaned by geodesic closing/opening, ear removal and hard exclusions.
B. Top: a copy of the footprint patch (rim nodes shared) moved onto the level surface
   of the smoothed fat field, relaxed tangentially, clamped by a minimum height above
   the heart, the coronary surfaces and the unsmoothed envelope.
C. Fill: TetGen of the closed shell (footprint faces + top), boundary preserved, then
   a guarded node optimization of the free nodes and the floor repair as last step.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse import csgraph
from scipy.spatial import cKDTree


@dataclass
class FatSurfaceParameters:
    thickness_min_mm: float = 0.5  # face covered when the smoothed thickness exceeds this
    smooth_mm: float = 2.0  # geodesic smoothing length of the thickness
    closing_mm: float = 2.5
    opening_mm: float = 2.5
    min_island_mm2: float = 25.0
    min_hole_mm2: float = 25.0
    ear_rounds: int = 6
    rim_smooth_mm: float = 2.0
    dilate_mm: float = 1.4
    vessel_keep_mm: float = 1.0  # faces within radius + this of a vessel's foot are covered
    ventricle_dilate_mm: float = 1.4  # further dilation on ventricular faces only
    ventricle_labels: tuple = (30, 31)
    rim_smooth_rounds: int = 3
    end_exclusion_mm: float = 8.5
    wall_radius_mm: float = 2.9
    # mesh groups that are the first stretch of a coronary vessel (the coronary sinus stub): their
    # label-40 wall is host tissue for the fat like a chamber wall, not passive vessel wall. The
    # stub wall stays bare within ``stub_end_clearance_mm`` of its cap ring (None: one local
    # element length, the median edge of the stub's exterior wall faces); regular vessel ends
    # keep ``end_exclusion_mm``. Faces touching a cap node are never covered.
    coronary_groups: tuple = ("CS",)
    stub_end_clearance_mm: float | None = None
    field_smooth_mm: float = 2.0  # Gaussian sigma of the fat field for the top level surface
    rim_height_mm: float = 0.6  # first ring of top nodes inside the rim
    min_height_mm: float = 0.5  # elsewhere
    bulge_tol_mm: float = 0.3  # top may rise this far above the unsmoothed envelope
    vessel_margin_mm: float = 0.05  # top at least this far outside the coronary surfaces
    top_edge_mm: float = 1.5
    flow_field: str = "heart"
    top_remesh: bool = False  # pymeshlab remeshing breaks the border and manifoldness
    shoulder_max_mm: float = 1.2
    remesh_rounds: int = 4
    tetgen_q: float = 1.6


# ----------------------------------------------------------------------------- surface tools


def face_normals(x, f):
    n = np.cross(x[f[:, 1]] - x[f[:, 0]], x[f[:, 2]] - x[f[:, 0]])
    a = np.linalg.norm(n, axis=1)
    return n / np.maximum(a, 1e-30)[:, None], 0.5 * a


def vertex_normals(x, f):
    n, a = face_normals(x, f)
    vn = np.zeros_like(x)
    for k in range(3):
        np.add.at(vn, f[:, k], n * a[:, None])
    return vn / np.maximum(np.linalg.norm(vn, axis=1), 1e-30)[:, None]


def face_graph(x, f):
    """Edge-adjacency graph of faces weighted by centroid distance (sparse CSR)."""
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1)
    fid = np.tile(np.arange(len(f)), 3)
    o = np.lexsort((e[:, 1], e[:, 0]))
    e, fid = e[o], fid[o]
    same = (e[1:] == e[:-1]).all(1)
    a, b = fid[:-1][same], fid[1:][same]
    c = x[f].mean(1)
    w = np.linalg.norm(c[a] - c[b], axis=1) + 1e-9
    n = len(f)
    g = sparse.coo_matrix((np.r_[w, w], (np.r_[a, b], np.r_[b, a])), shape=(n, n)).tocsr()
    return g


def geodesic_from(graph, seeds, limit):
    """Distance along the face graph from the set ``seeds`` (bool), up to ``limit``."""
    idx = np.flatnonzero(seeds)
    if not len(idx):
        return np.full(graph.shape[0], np.inf)
    return csgraph.dijkstra(graph, indices=idx, min_only=True, limit=limit)


def _components(graph, mask):
    sub = graph[mask][:, mask]
    n, lab = csgraph.connected_components(sub, directed=False)
    out = -np.ones(graph.shape[0], np.int64)
    out[np.flatnonzero(mask)] = lab
    return n, out


def remove_small(graph, mask, area, min_area):
    """Drop components of ``mask`` with area below ``min_area``."""
    n, lab = _components(graph, mask)
    if not n:
        return mask
    s = np.bincount(lab[mask], weights=area[mask], minlength=n)
    return mask & (s[np.maximum(lab, 0)] >= min_area)


def remove_ears(f, covered, candidate, rounds=6):
    """Single-face ears: a covered face with at most one covered edge-neighbor is removed,
    an uncovered candidate face with at least two covered neighbors is added."""
    g = face_graph(np.zeros((f.max() + 1, 3)), f)
    g.data[:] = 1
    c = covered.copy()
    for _ in range(rounds):
        k = np.asarray(g @ c.astype(float)).ravel()
        add = ~c & candidate & (k >= 2)
        drop = c & (k <= 1)
        if not add.any() and not drop.any():
            break
        c = (c | add) & ~drop
    return c


def rim_edges(f, covered):
    """Edges with exactly one covered incident face among ``f``."""
    fc = f[covered]
    e = np.sort(np.concatenate([fc[:, [0, 1]], fc[:, [1, 2]], fc[:, [2, 0]]]), 1)
    u, cnt = np.unique(e, axis=0, return_counts=True)
    return u[cnt == 1]


def footprint_metrics(x, f, covered, graph=None):
    """Rim length per covered area, islands, bare patches (holes and outer bare regions),
    rim turning angles (deg) p50/p90/p99, pinch vertices."""
    graph = face_graph(x, f) if graph is None else graph
    _, area = face_normals(x, f)
    r = rim_edges(f, covered)
    length = np.linalg.norm(x[r[:, 0]] - x[r[:, 1]], axis=1).sum()
    ni, _ = _components(graph, covered)
    nb, _ = _components(graph, ~covered)
    deg = np.bincount(r.ravel(), minlength=len(x))
    ang = []
    nb_of = {}
    for a, b in r:
        nb_of.setdefault(a, []).append(b)
        nb_of.setdefault(b, []).append(a)
    for v, nn in nb_of.items():
        if len(nn) == 2:
            d1 = x[v] - x[nn[0]]
            d2 = x[nn[1]] - x[v]
            c = d1 @ d2 / (np.linalg.norm(d1) * np.linalg.norm(d2))
            ang.append(np.degrees(np.arccos(np.clip(c, -1, 1))))
    ang = np.array(ang) if ang else np.zeros(1)
    zz = rim_zigzag(x, nb_of)
    return {
        "covered_faces": int(covered.sum()),
        "covered_mm2": float(area[covered].sum()),
        "rim_mm": float(length),
        "rim_per_area_per_mm": float(length / max(area[covered].sum(), 1e-9)),
        "islands": int(ni),
        "bare_patches": int(nb),
        "pinch_vertices": int((deg > 2).sum()),
        "rim_turning_deg_p50_p90_p99": [float(np.percentile(ang, q)) for q in (50, 90, 99)],
        "rim_zigzag_mm_p50_p95": [float(np.percentile(zz, q)) for q in (50, 95)],
    }


def rim_loops(nb_of):
    """Ordered vertex loops of a rim given as an adjacency dict (degree-2 vertices)."""
    seen, loops = set(), []
    for v0 in nb_of:
        if v0 in seen or len(nb_of[v0]) != 2:
            continue
        loop, prev, v = [v0], None, v0
        seen.add(v0)
        while True:
            nxt = [w for w in nb_of[v] if w != prev]
            if not nxt or nxt[0] == v0 or nxt[0] in seen or len(nb_of[nxt[0]]) != 2:
                break
            prev, v = v, nxt[0]
            loop.append(v)
            seen.add(v)
        loops.append(np.array(loop))
    return loops


def rim_zigzag(x, nb_of, half_window=3):
    """Distance of rim vertices from a moving average along their loop (mm)."""
    out = []
    for loop in rim_loops(nb_of):
        if len(loop) < 2 * half_window + 1:
            continue
        q = x[loop]
        k = np.arange(-half_window, half_window + 1)
        idx = (np.arange(len(loop))[:, None] + k) % len(loop)
        out.append(np.linalg.norm(q - q[idx].mean(1), axis=1))
    return np.concatenate(out) if out else np.zeros(1)


# ----------------------------------------------------------------------------- stage A


def face_thickness(grid, fat, x, f, step=0.3, reach=15.0):
    """Fat thickness along the outward normal of each face (mm), from the grid mask."""
    n, _ = face_normals(x, f)
    c = x[f].mean(1)
    ff = fat.astype(np.float32)
    t = np.arange(step / 2, reach, step)
    inside = np.stack([grid.sample(ff, c + s * n) > 0.5 for s in t], 1)
    started = np.cumsum(inside, 1) > 0
    # thickness = steps from the first fat sample (within 1 mm) to the first gap after it
    first = np.argmax(inside, 1)
    ok = inside.any(1) & (t[first] < 1.0)
    gap = started & ~inside
    end = np.where(gap.any(1), np.argmax(gap, 1), len(t))
    th = np.where(ok, (end - first) * step, 0.0)
    return th


def surface_smooth(graph, values, area, length_mm):
    """Approximate geodesic Gaussian smoothing by area-weighted neighbor averaging."""
    mean_w = np.median(graph.data)
    it = max(1, round((length_mm / mean_w) ** 2))
    g = graph.copy()
    g.data[:] = 1.0
    w = sparse.diags(area) @ g
    deg = np.asarray(w.sum(0)).ravel()
    v = values.astype(float)
    for _ in range(it):
        v = 0.5 * v + 0.5 * (np.asarray(v @ w).ravel() / np.maximum(deg, 1e-30))
    return v


def morph_close_open(graph, covered, allowed, closing, opening):
    """Geodesic closing then opening on the face graph."""
    c = covered.copy()
    if closing > 0:
        d = geodesic_from(graph, c, closing * 1.5)
        dil = (d <= closing) & allowed
        d2 = geodesic_from(graph, ~dil, closing * 1.5)
        c = (d2 > closing) | c
        c &= allowed
    if opening > 0:
        d = geodesic_from(graph, ~c, opening * 1.5)
        ero = d > opening
        d2 = geodesic_from(graph, ero, opening * 1.5)
        c = c & (d2 <= opening)
    return c


def footprint(x, f, thickness, allowed, p: FatSurfaceParameters, graph=None, owner=None, keep=None):
    """Covered faces: smoothed thickness over the threshold, closing/opening, exclusions,
    small islands and holes removed, ears removed; repeated once after the exclusions."""
    graph = face_graph(x, f) if graph is None else graph
    _, area = face_normals(x, f)
    ts = surface_smooth(graph, thickness, area, p.smooth_mm)
    c = ts > p.thickness_min_mm
    c = morph_close_open(graph, c, np.ones(len(f), bool), p.closing_mm, p.opening_mm)
    for _ in range(2):
        c &= allowed
        c = remove_small(graph, c, area, p.min_island_mm2)
        c = ~remove_small(graph, ~c, area, p.min_hole_mm2) & allowed
        c = remove_ears(f, c, allowed, p.ear_rounds)
        c = morph_close_open(graph, c, allowed, 0.0, p.opening_mm * 0.6)
    if keep is not None:  # faces under coronary vessels survive the opening (cover)
        c |= keep & allowed
    if p.dilate_mm > 0:  # reach about one element farther onto the tissue
        c = (geodesic_from(graph, c, p.dilate_mm * 1.5) <= p.dilate_mm) & allowed
    for _ in range(p.rim_smooth_rounds):  # curvature-flow-like rim smoothing
        c = (surface_smooth(graph, c.astype(float), area, p.rim_smooth_mm) > 0.5) & allowed
        c = remove_ears(f, c, allowed, p.ear_rounds)
    if keep is not None:
        c |= keep & allowed
    c = remove_small(graph, c, area, p.min_island_mm2)
    c = ~remove_small(graph, ~c, area, p.min_hole_mm2) & allowed
    if keep is not None:
        c |= keep & allowed
    c = clean_rim(f, c, allowed, protect=keep)
    if owner is not None and p.ventricle_dilate_mm > 0:  # one more element on the ventricles
        vent = np.isin(owner, p.ventricle_labels)
        d = geodesic_from(graph, c, p.ventricle_dilate_mm * 1.5)
        c |= (d <= p.ventricle_dilate_mm) & vent & allowed
        c = remove_ears(f, c, allowed, p.ear_rounds)
        if keep is not None:
            c |= keep & allowed
        c = clean_rim(f, c, allowed, protect=keep)
    return c, ts


def rim_defects(f, covered):
    """(covered all-rim faces, uncovered all-rim faces, rim vertices of rim valence > 2)."""
    r = rim_edges(f, covered)
    deg = np.bincount(r.ravel(), minlength=f.max() + 1)
    onrim = deg > 0
    allrim = onrim[f].all(1)
    return allrim & covered, allrim & ~covered, np.flatnonzero(deg > 2)


def clean_rim(f, covered, allowed, rounds=200, grow_rounds=3, debug=False, protect=None):
    """Footprint without rim defects: no covered or uncovered face with all three nodes on the
    rim and no rim vertex of rim valence above two. A short growth phase adds
    allowed faces: uncovered defect faces, the uncovered edge-neighbors of covered defect faces
    and the faces at pinch vertices. A shrink phase (monotone) then removes the covered faces at
    the vertices of the remaining defects."""
    c = covered.copy()
    g = face_graph(np.zeros((f.max() + 1, 3)), f)
    g.data[:] = 1
    for k in range(rounds):
        cov_bad, unc_bad, pinch = rim_defects(f, c)
        if debug:
            print(k, int(c.sum()), int(cov_bad.sum()), int(unc_bad.sum()), len(pinch))
        if not cov_bad.any() and not unc_bad.any() and not len(pinch):
            return c
        nb = np.asarray(g @ cov_bad.astype(float)).ravel() > 0
        add = ~c & allowed & (unc_bad | nb | np.isin(f, pinch).any(1))
        if k < grow_rounds and add.any():
            c |= add
            continue
        # minimal removal (monotone): the covered defect faces, the covered edge-neighbors of
        # bare defect faces (their vertex stars if they touch only at vertices), pinch stars
        drop = cov_bad.copy()
        if unc_bad.any():
            nb_u = (np.asarray(g @ unc_bad.astype(float)).ravel() > 0) & c
            drop |= nb_u
            lone = unc_bad & ~(np.asarray(g @ c.astype(float)).ravel() > 0)
            drop |= c & np.isin(f, f[lone]).any(1)
        drop |= c & np.isin(f, pinch).any(1)
        if protect is not None and (drop & ~protect).any():
            drop &= ~protect  # faces under coronary vessels go last
        c &= ~drop
    raise RuntimeError("footprint rim defects did not converge")


# ----------------------------------------------------------------------------- stage B


def patch_topology(f, covered):
    """Covered faces renumbered: (faces local, global node ids, rim mask of local nodes)."""
    fc = f[covered]
    nodes, loc = np.unique(fc, return_inverse=True)
    fl = loc.reshape(-1, 3)
    r = rim_edges(f, covered)
    rim = np.isin(nodes, r.ravel())
    return fl, nodes, rim


# ----------------------------------------------------------------------------- fields


# ----------------------------------------------------------------------------- inputs

LUMEN_IDS = (130, 131, 132, 133, 175, 176, 177, 178)
EXTERIOR_REFS = (1, 160, 2401)


def exterior_faces(m):
    """Exterior heart boundary faces, their owner labels and the allowed-mask ingredients."""
    from . import joint_remesh as J

    cons = J.constraints(m)
    b, own = J.boundary_faces(m["cells"])
    rk = {tuple(k): r for k, r in zip(np.sort(cons["btri"], 1), cons["bref"], strict=False)}
    ref = np.array([rk.get(tuple(k), 0) for k in np.sort(b, 1)])
    ext = np.isin(ref, EXTERIOR_REFS)
    cellless = m["triangles"][~cons["on_face"]]
    lum = np.unique(
        np.r_[cellless.ravel(), m["triangles"][np.isin(m["surface_ids"], LUMEN_IDS)].ravel()]
    )
    return b[ext], m["labels"][own[ext]], lum


def vessel_faces(x, f, centres, radius, reach_mm):
    """Faces under the coronary vessels: centroids within radius + ``reach_mm`` of the foot of
    each centerline point on the heart surface (the nearest face centroid)."""
    c = x[f].mean(1)
    t = cKDTree(c)
    _, j = t.query(centres)
    out = np.zeros(len(f), bool)
    for idx in t.query_ball_point(c[j], radius + reach_mm):
        out[idx] = True
    return out


def coronary_group_cells(m, groups):
    """Bool mask of the tets whose mesh group is in ``groups`` (none without groups)."""
    if not groups or "groups" not in m:
        return np.zeros(len(m["cells"]), bool)
    return np.isin(m["groups"], list(groups))


def coronary_stub_end_nodes(m, groups):
    """Nodes of the cap ring of a coronary stub: nodes of the cell-less triangles all of whose
    nodes belong to tets of the groups (the stub's free end closure, e.g. cap 187)."""
    from . import joint_remesh as J

    cells = coronary_group_cells(m, groups)
    if not cells.any():
        return np.zeros(0, np.int64)
    on_stub = np.zeros(len(m["nodes"]), bool)
    on_stub[np.unique(m["cells"][cells])] = True
    cellless = m["triangles"][~J.constraints(m)["on_face"]]
    cap = cellless[on_stub[cellless].all(1)]
    return np.unique(cap)


def coronary_stub_cap_triangles(m, groups):
    """Cell-less triangles all of whose nodes belong to a coronary stub (its free end closure)."""
    from . import joint_remesh as J

    cells = coronary_group_cells(m, groups)
    if not cells.any():
        return np.zeros((0, 3), np.int64)
    on_stub = np.zeros(len(m["nodes"]), bool)
    on_stub[np.unique(m["cells"][cells])] = True
    cellless = m["triangles"][~J.constraints(m)["on_face"]]
    return cellless[on_stub[cellless].all(1)]


def stub_end_clearance(x, stub_faces, override=None):
    """Clearance (mm) of the stub wall from its cap ring: ``override`` or one local element
    length, the median edge of the stub's exterior wall faces."""
    if override is not None:
        return float(override)
    e = np.concatenate([stub_faces[:, [0, 1]], stub_faces[:, [1, 2]], stub_faces[:, [2, 0]]])
    return float(np.median(np.linalg.norm(x[e[:, 0]] - x[e[:, 1]], axis=1)))


def coronary_stub_faces(m, f, groups):
    """Bool mask over the faces ``f`` (heart boundary faces) owned by a tet of the groups."""
    from . import joint_remesh as J

    cells = coronary_group_cells(m, groups)
    if not cells.any():
        return np.zeros(len(f), bool)
    b, own = J.boundary_faces(m["cells"])
    keys = {tuple(k) for k in np.sort(b[cells[own]], 1)}
    return np.array([tuple(k) in keys for k in np.sort(f, 1)], bool)


def allowed_faces(m, f, owner, lum, tree_points, p: FatSurfaceParameters):
    from . import joint_remesh as J

    x = m["nodes"] * 1e3
    c = x[f].mean(1)
    ends = x[np.concatenate(J.vessel_end_rings(m))]
    ok = cKDTree(ends).query(c)[0] >= p.end_exclusion_mm
    # The reflection distance is measured at face centers. A long face
    # can still touch an individually fixed end node, which must have only
    # passive vessel-wall cells attached after the fat is assembled.
    excluded = np.union1d(lum, m.get("vessel_end_nodes", ()))
    ok &= ~np.isin(f, excluded).any(1)
    # a coronary stub's own wall is host tissue; only its wall keeps a clearance from the cap ring
    # (the neighboring atrial and groove faces are ordinary heart surface)
    stub = coronary_stub_faces(m, f, p.coronary_groups)
    cap = coronary_stub_end_nodes(m, p.coronary_groups)
    if stub.any() and len(cap):
        clear = stub_end_clearance(x, f[stub], p.stub_end_clearance_mm)
        ok[stub] &= cKDTree(x[cap]).query(c[stub])[0] >= clear
    w = (owner == 40) & ~stub
    if w.any():
        dv = cKDTree(tree_points).query(c[w])[0]
        ok[np.flatnonzero(w)[dv > p.wall_radius_mm]] = False
    return ok


# ----------------------------------------------------------------------------- stage C


def shell_from_top(x, f, covered, yt, ft):
    """Closed shell from the covered heart faces and a top surface whose border nodes coincide
    with heart rim nodes. Returns (points, faces, heart node ids); the first points are the heart
    nodes of the covered faces in the order of the ids."""
    bottom = f[covered]
    hn = np.unique(bottom)
    d, j = cKDTree(x[hn]).query(yt)
    on = d < 1e-6
    n = len(hn)
    tid = np.where(on, j, n + np.cumsum(~on) - 1)
    pts = np.vstack([x[hn], yt[~on]])
    loc = np.searchsorted(hn, bottom)
    return pts, np.vstack([loc[:, ::-1], tid[ft]]), hn


# ----------------------------------------------------------------------------- level-set route


def triangle_distance(points, x, tri):
    """Unsigned distance (mm) from points to a triangle set (VTK implicit distance)."""
    import pyvista as pv

    if not len(tri):
        return np.full(len(points), np.inf)
    used, loc = np.unique(tri, return_inverse=True)
    surf = pv.PolyData(x[used], np.c_[np.full(len(tri), 3), loc.reshape(-1, 3)].ravel())
    d = pv.PolyData(points).compute_implicit_distance(surf)["implicit_distance"]
    return np.abs(np.asarray(d))


# ----------------------------------------------------------------------------- smooth-top route
