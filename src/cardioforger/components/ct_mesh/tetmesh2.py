"""Second tetrahedral mesher: smooth constrained surface -> TetGen (boundary refined) -> mesh.

``surface2`` gives a closed, isotropic triangle surface of the tissue whose class borders (valve
orifice rims, cut rims) are constrained curves. TetGen refines that surface where it needs to
(no frozen surface), the surface ids come from TetGen's boundary face markers, the cell-less
caps are triangulated afterwards from the rim loops of the output, and cell labels come from
smooth ownership fields of the wall model.

``build_mesh2`` has the interface of ``build.build_with_variants`` (mesh, report, model,
attempts, chosen) and fills the same ``mesh`` dictionary.
"""

from __future__ import annotations

import multiprocessing as mp
import time
from dataclasses import asdict, dataclass

import numpy as np
import scipy.ndimage as ndi
from scipy.spatial import Delaunay

from cardioforger.diagnostics.mesh_quality import signed_tet_volumes

from . import surface2 as S2
from . import walls as W
from .mesh2_remesh import FREE, LOOP, PLANAR, Projector

CAVITY_SURFACE = {
    W.CH_LV: 131,
    W.CH_RV: 130,
    W.CH_LA: 133,
    W.CH_RA: 132,
    W.CH_AO: 175,
    W.CH_PA: 178,
}
CLOSED = (W.CH_LV, W.CH_RV, W.CH_LA, W.CH_RA)
ORIFICE_DISK = {
    (W.CH_LA, W.CH_LV): 171,
    (W.CH_RA, W.CH_RV): 172,
    (W.CH_LV, W.CH_AO): 173,
    (W.CH_RV, W.CH_PA): 174,
}
DISTAL_DISK = {W.CH_AO: 176, W.CH_PA: 177}
CAVA_CAP_IDS = (181, 182)
LA_VEIN_CAP_IDS = (183, 184, 185, 186)
EPICARDIUM = 160
MARK = 10  # TetGen facet marker = MARK + class


@dataclass
class MeshParams2:
    edge_mm: float = 3.0  # interior element edge (TetGen volume bound)
    surface_mm: float = 2.4  # surface edge length of the constrained surface
    quality_ratio: float = 1.4  # TetGen radius-edge bound
    min_dihedral: float = 10.0  # TetGen dihedral goal (degrees)
    label_sigma_voxels: float = 1.0  # smoothing of the label indicator fields
    stub_collar_mm: float = 3.0
    tetgen_timeout_s: float = 900.0

    def as_dict(self):
        return asdict(self)


# --------------------------------------------------------------------------------------
# TetGen
# --------------------------------------------------------------------------------------


def _tetgen_child(connection, workdir, pts, tris, markers, switches):
    import os

    try:
        os.chdir(workdir)
        import tetgen

        gen = tetgen.TetGen(pts, tris.astype(np.int32), markers.astype(np.int32))
        nodes, elem, _attr, _fm = gen.tetrahedralize(switches=switches)
        connection.send(
            (
                "ok",
                np.asarray(nodes, float),
                np.asarray(elem, np.int64),
                np.asarray(gen.trifaces, np.int64),
                np.asarray(gen.triface_markers, np.int64),
            )
        )
    except Exception as exc:  # reported as a failed attempt
        connection.send(("error", f"{type(exc).__name__}: {exc}", None, None, None))
    finally:
        connection.close()


def run_tetgen(pts, tris, markers, switches, workdir, timeout_s):
    t0 = time.time()
    ctx = mp.get_context("fork")
    parent, child = ctx.Pipe(duplex=False)
    proc = ctx.Process(
        target=_tetgen_child, args=(child, str(workdir), pts, tris, markers, switches), daemon=True
    )
    proc.start()
    child.close()
    if not parent.poll(timeout_s):
        proc.kill()
        proc.join()
        raise S2.SurfaceFailure("tetgen_timeout", f"TetGen did not finish within {timeout_s:.0f} s")
    try:
        status, a, b, c, d = parent.recv()
    except EOFError:
        proc.join()
        raise S2.SurfaceFailure("tetgen_crash", "TetGen process died") from None
    proc.join()
    if status != "ok":
        raise S2.SurfaceFailure("tetgen_error", a)
    return a, b, c, d, {"switches": switches, "seconds": time.time() - t0}


# --------------------------------------------------------------------------------------
# element measures
# --------------------------------------------------------------------------------------


def tet_quality(x, cells):
    """(volume, mean ratio, min dihedral deg, max dihedral deg) per cell."""
    p = x[cells]
    a, b, c, d = (p[:, i] for i in range(4))
    vol = np.einsum("ij,ij->i", np.cross(b - a, c - a), d - a) / 6
    edges = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    l2 = sum(((p[:, i] - p[:, j]) ** 2).sum(1) for i, j in edges)
    q = 12.0 * (3.0 * np.abs(vol)) ** (2.0 / 3.0) / np.maximum(l2, 1e-300)
    normals = []
    for i in range(4):
        u, v, w = [j for j in range(4) if j != i]
        nrm = np.cross(p[:, v] - p[:, u], p[:, w] - p[:, u])
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-300
        flip = ((p[:, i] - p[:, u]) * nrm).sum(1) > 0
        nrm[flip] *= -1
        normals.append(nrm)
    ang = np.stack(
        [
            np.degrees(np.arccos(np.clip(-(normals[i] * normals[j]).sum(1), -1, 1)))
            for i in range(4)
            for j in range(i + 1, 4)
        ],
        1,
    )
    return vol, q, ang.min(1), ang.max(1)


def node_lumped_volume(n, cells, vol):
    out = np.zeros(n)
    for k in range(4):
        np.add.at(out, cells[:, k], np.abs(vol) / 4.0)
    return out


# --------------------------------------------------------------------------------------
# caps
# --------------------------------------------------------------------------------------


def triangulate_cap(points, loop, normal):
    """Triangulate a planar loop with its own vertices only (triangle normals follow ``normal``).

    Delaunay triangulation of the loop vertices when it reproduces the loop edges, otherwise
    best-angle ear clipping. Returns (triangles, method).
    """
    loop = list(loop)
    n = len(loop)
    if n < 3:
        raise S2.SurfaceFailure("cap_degenerate", f"loop of {n} vertices")
    xyz = points[loop]
    c = xyz.mean(0)
    u, v, _nn = S2._frame(np.asarray(normal, float))
    uv = np.stack([(xyz - c) @ u, (xyz - c) @ v], 1)
    loop_edges = {frozenset((i, (i + 1) % n)) for i in range(n)}
    tri = None
    method = "delaunay"
    try:
        d = Delaunay(uv)
        cand = d.simplices
        cen = uv[cand].mean(1)
        poly = np.asarray(uv)
        inside = _points_in_polygon(cen, poly)
        cand = cand[inside]
        edges = {}
        for t in cand:
            for k in range(3):
                e = frozenset((int(t[k]), int(t[(k + 1) % 3])))
                edges[e] = edges.get(e, 0) + 1
        boundary = {e for e, cnt in edges.items() if cnt == 1}
        if boundary == loop_edges and (np.abs(_area_signed(uv, cand)) > 1e-9).all():
            tri = cand
    except Exception:
        tri = None
    if tri is None:
        tri = _ear_clip(uv)
        method = "ear_clip"
    # orient the triangles with the requested normal
    area = _area_signed(uv, tri)
    # uv frame is (u, v, nn): positive 2D area means normal +nn
    flip = (area * 1.0) < 0
    tri = np.where(flip[:, None], tri[:, ::-1], tri)
    return np.asarray(loop)[tri], method


def _area_signed(uv, tri):
    a, b = uv[tri[:, 1]] - uv[tri[:, 0]], uv[tri[:, 2]] - uv[tri[:, 0]]
    return (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) / 2


def _points_in_polygon(pts, poly):
    x, y = pts[:, 0], pts[:, 1]
    inside = np.zeros(len(pts), bool)
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        cond = (y1 > y) != (y2 > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            xint = (x2 - x1) * (y - y1) / (y2 - y1) + x1
        inside ^= cond & (x < xint)
    return inside


def _ear_clip(uv):
    n = len(uv)
    # orientation of the polygon
    area = 0.5 * np.sum(uv[:, 0] * np.roll(uv[:, 1], -1) - np.roll(uv[:, 0], -1) * uv[:, 1])
    idx = list(range(n)) if area > 0 else list(range(n))[::-1]
    tris = []

    def quality(a, b, c):
        pa, pb, pc = uv[a], uv[b], uv[c]
        ar = (pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * (pc[0] - pa[0])
        if ar <= 1e-12:
            return -1.0
        l2 = ((pb - pa) ** 2).sum() + ((pc - pb) ** 2).sum() + ((pa - pc) ** 2).sum()
        return 4 * np.sqrt(3) * (ar / 2) / l2

    def contains(a, b, c, p):
        def s(p1, p2, p3):
            return (p1[0] - p3[0]) * (p2[1] - p3[1]) - (p2[0] - p3[0]) * (p1[1] - p3[1])

        d1, d2, d3 = s(p, uv[a], uv[b]), s(p, uv[b], uv[c]), s(p, uv[c], uv[a])
        neg = (d1 < 0) or (d2 < 0) or (d3 < 0)
        pos = (d1 > 0) or (d2 > 0) or (d3 > 0)
        return not (neg and pos)

    while len(idx) > 3:
        best, best_q = -1, -1.0
        m = len(idx)
        for k in range(m):
            a, b, c = idx[(k - 1) % m], idx[k], idx[(k + 1) % m]
            q = quality(a, b, c)
            if q <= 0:
                continue
            if any(contains(a, b, c, uv[o]) for o in idx if o not in (a, b, c)):
                continue
            if q > best_q:
                best, best_q = k, q
        if best < 0:
            raise S2.SurfaceFailure("cap_triangulation", "no ear found")
        a, b, c = idx[(best - 1) % m], idx[best], idx[(best + 1) % m]
        tris.append((a, b, c))
        idx.pop(best)
    tris.append(tuple(idx))
    return np.asarray(tris)


# --------------------------------------------------------------------------------------
# boundary of the tetrahedral mesh
# --------------------------------------------------------------------------------------

FACE_OPP = ((1, 2, 3), (0, 3, 2), (0, 1, 3), (0, 2, 1))  # outward faces of a positive cell


def _keys(f, n):
    f = np.sort(f, axis=1).astype(np.int64)
    return (f[:, 0] * n + f[:, 1]) * n + f[:, 2]


def orient_cells(nodes, cells):
    vol = signed_tet_volumes(nodes, cells)
    flip = vol < 0
    cells = cells.copy()
    cells[flip] = cells[flip][:, [0, 2, 1, 3]]
    return cells, int(flip.sum())


def boundary_faces(cells, n):
    """(faces, owner cell) of the tetrahedral boundary, outward for positive cells."""
    faces = cells[:, np.array(FACE_OPP)].reshape(-1, 3)
    owner = np.repeat(np.arange(len(cells)), 4)
    k = _keys(faces, n)
    order = np.argsort(k, kind="stable")
    ks = k[order]
    cnt = np.diff(np.r_[np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]]), len(ks)])
    first = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]])
    single = first[cnt == 1]
    sel = order[single]
    return faces[sel], owner[sel]


def match_markers(faces, tf, tm, n):
    """Marker of each boundary face from TetGen's face list (by sorted vertex triple)."""
    kt = _keys(tf, n)
    order = np.argsort(kt)
    ks = kt[order]
    k = _keys(faces, n)
    pos = np.searchsorted(ks, k)
    pos = np.clip(pos, 0, len(ks) - 1)
    ok = ks[pos] == k
    out = np.where(ok, tm[order[pos]], -1)
    return out, int((~ok).sum())


def class_loops_of(tris, cls, n):
    """Closed boundary loops between classes of a triangle soup: [(pair, vertices, closed)]."""
    e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    owner = np.tile(np.arange(len(tris)), 3)
    es = np.sort(e, axis=1)
    keys = es[:, 0].astype(np.int64) * n + es[:, 1]
    order = np.argsort(keys, kind="stable")
    ks, ow = keys[order], owner[order]
    same = np.flatnonzero(ks[1:] == ks[:-1])
    a_t, b_t = ow[same], ow[same + 1]
    diff = cls[a_t] != cls[b_t]
    pairs: dict[tuple[int, int], list] = {}
    for k_, a, b in zip(ks[same][diff], cls[a_t][diff], cls[b_t][diff], strict=True):
        pairs.setdefault((int(min(a, b)), int(max(a, b))), []).append((int(k_ // n), int(k_ % n)))
    out = []
    for pair, edges in sorted(pairs.items()):
        loops, bad = S2.loops_from_edges(edges)
        out += [(pair, lp, True) for lp in loops]
        out += [(pair, b, False) for b in bad]
    return out


# --------------------------------------------------------------------------------------
# cell labels
# --------------------------------------------------------------------------------------

LABELS = (30, 31, 32, 33, 34, 35, 36, 37, 40)
WALL_OWNERS = {
    130: {30, 31, 34, 35, 36},
    131: {30, 31, 33, 35, 37, 42},
    132: {32, 36},
    133: {31, 33, 37, 42},
}


def label_scores(model: W.TissueModel, centroids, sigma_voxels):
    """Smoothed indicator of each tissue label sampled at ``centroids`` (grid mm): (n, 9)."""
    h = model.h
    out = np.zeros((len(centroids), len(LABELS)), np.float32)
    lo = np.maximum(np.floor(centroids.min(0) / h).astype(int) - 8, 0)
    hi = np.minimum(np.ceil(centroids.max(0) / h).astype(int) + 9, model.tissue.shape)
    sl = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi, strict=True))
    idx = (centroids / h - lo).T
    for j, lab in enumerate(LABELS):
        ind = (model.tissue[sl] == lab).astype(np.float32)
        if not ind.any():
            continue
        g = ndi.gaussian_filter(ind, sigma_voxels)
        out[:, j] = ndi.map_coordinates(g, idx, order=1, mode="nearest")
    return out


def assign_labels(model, nodes, cells, wall_faces, wall_owner, wall_chamber_id, params):
    """Cell labels by the largest smoothed label field at the centroid, constrained by the
    wall-owner sets of the contract. Returns (labels, scores, report)."""
    cen = nodes[cells].mean(1)
    sc = label_scores(model, cen, params.label_sigma_voxels)
    lab_arr = np.array(LABELS)
    labels = lab_arr[sc.argmax(1)]
    report = {"cells_without_tissue_signal": int((sc.sum(1) < 1e-3).sum())}
    empty = sc.sum(1) < 1e-3
    if empty.any():
        _, near = ndi.distance_transform_edt(model.tissue == 0, return_indices=True)
        idx = np.clip(
            np.rint(cen[empty] / model.h).astype(int), 0, np.array(model.tissue.shape) - 1
        )
        labels[empty] = model.tissue[tuple(near[:, idx[:, 0], idx[:, 1], idx[:, 2]])]
    # wall-owner constraint
    allowed = [None] * len(cells)
    for cid, owner in zip(wall_chamber_id, wall_owner, strict=True):
        s = WALL_OWNERS.get(int(cid))
        if s is None:
            continue
        allowed[owner] = s if allowed[owner] is None else (allowed[owner] & s)
    changed = 0
    unsat = 0
    col = {lab: j for j, lab in enumerate(LABELS)}
    for ci, s in enumerate(allowed):
        if s is None or labels[ci] in s:
            continue
        opts = [lab for lab in LABELS if lab in s]
        if not opts:
            unsat += 1
            continue
        labels[ci] = max(opts, key=lambda lab: sc[ci, col[lab]])
        changed += 1
    report["wall_owner_relabelled"] = changed
    report["wall_owner_unsatisfiable"] = unsat
    return labels.astype(np.int64), sc, report


# --------------------------------------------------------------------------------------
# cap numbering
# --------------------------------------------------------------------------------------


def number_la_caps(centres, model: W.TissueModel):
    """Cap ids 183..186 of the left atrial vein mouths by position (right sup/inf, left sup/inf).

    ``centres``: (k, 3) loop centers in grid mm. Needs k == 4; returns {loop index: id}."""

    def centroid(ch):
        return np.argwhere(model.blood == ch).mean(0) * model.h

    la_c, ra_c = centroid(W.CH_LA), centroid(W.CH_RA)
    ventricles = 0.5 * (centroid(W.CH_LV) + centroid(W.CH_RV))
    up = 0.5 * (la_c + ra_c) - ventricles
    up /= np.linalg.norm(up) + 1e-300
    left = centroid(W.CH_LV) - ra_c
    left -= (left @ up) * up
    left /= np.linalg.norm(left) + 1e-300
    lateral = (centres - la_c) @ left
    vertical = (centres - la_c) @ up
    by_left = np.argsort(lateral)
    ids = {}
    slots = {"rs": 0, "ri": 1, "ls": 2, "li": 3}
    for side, members in (("r", by_left[:2]), ("l", by_left[2:])):
        members = sorted(members.tolist(), key=lambda i: -vertical[i])
        for rank, i in enumerate(members):
            ids[i] = LA_VEIN_CAP_IDS[slots[side + ("s" if rank == 0 else "i")]]
    return ids


# --------------------------------------------------------------------------------------
# the mesh
# --------------------------------------------------------------------------------------


def expected_loops(model: W.TissueModel, res: S2.SurfaceResult2):
    """Number of closed class loops per class pair that the wall model implies."""
    exp: dict[tuple[int, int], int] = {}
    for o in model.orifices.values():
        pair = (min(o.upstream, o.downstream), max(o.upstream, o.downstream))
        exp[pair] = exp.get(pair, 0) + 1
    for c in res.cuts:
        pair = (c.chamber, S2.END_FACE)
        exp[pair] = exp.get(pair, 0) + 1
    return exp


def topology_check(model, res: S2.SurfaceResult2):
    """Compare the class loops of the constrained surface with the wall model's cuts/orifices.

    Returns (failures, report): failures are named problems (code, message)."""
    n_pts = len(res.points)
    loops = class_loops_of(res.triangles, res.cls, n_pts)
    actual: dict[tuple[int, int], int] = {}
    open_chains = []
    for pair, lp, closed in loops:
        if pair[0] == 0 and pair[1] == S2.END_FACE:
            continue  # outer crease of an end face: no cap
        if not closed:
            open_chains.append((pair, len(lp)))
            continue
        actual[pair] = actual.get(pair, 0) + 1
    exp = expected_loops(model, res)
    fails = []
    live_skipped = [c for c in res.report.get("cuts_skipped", []) if not c["dead"]]
    if live_skipped:
        fails.append(
            (
                "cut_not_regularized",
                f"{len(live_skipped)} wall-model cuts have no lumen section: {live_skipped}",
            )
        )
    for pair in sorted(set(exp) | set(actual)):
        if exp.get(pair, 0) != actual.get(pair, 0):
            msg = (
                f"class pair {pair}: wall model implies {exp.get(pair, 0)} loops, "
                f"surface has {actual.get(pair, 0)}"
            )
            fails.append(("loop_count", msg))
    if open_chains:
        fails.append(("open_class_border", f"class borders that do not close: {open_chains}"))
    n_la = exp.get((W.CH_LA, S2.END_FACE), 0)
    if n_la != 4:
        fails.append(
            (
                "left_vein_count",
                f"the wall model leaves {n_la} pulmonary vein mouths on the left atrium; the "
                "flow geometry needs exactly four",
            )
        )
    n_ra = exp.get((W.CH_RA, S2.END_FACE), 0)
    if n_ra > 2:
        fails.append(("right_vein_count", f"{n_ra} caval mouths on the right atrium (at most 2)"))
    return fails, {
        "expected": {str(k): v for k, v in exp.items()},
        "actual": {str(k): v for k, v in actual.items()},
    }


def _orient_outward(nodes, faces, owner, cells):
    """Faces of the tetrahedral boundary oriented out of the tissue (away from the owner's apex)."""
    out = faces.copy()
    apex = np.empty(len(faces), np.int64)
    for k in range(len(faces)):
        c = cells[owner[k]]
        apex[k] = c[~np.isin(c, faces[k])][0]
    p = nodes[faces]
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    inward = ((nodes[apex] - p[:, 0]) * n).sum(1) > 0
    out[inward] = out[inward][:, [0, 2, 1]]
    return out


def project_boundary_nodes(nodes, faces, cls, res: S2.SurfaceResult2, cells, log=lambda *_: None):
    """Move the boundary nodes onto the smooth surface (rim nodes stay on their planes).

    Rolls back the moves of nodes whose cells would invert. Returns (nodes, report)."""
    n = len(nodes)
    h = res.points  # unused, for symmetry
    del h
    planes = res.planes
    kind = np.full(n, FREE, np.int8)
    plane = np.full(n, -1, np.int32)
    on_b = np.zeros(n, bool)
    on_b[faces.ravel()] = True
    # classes touching each boundary node
    node_cls = [set() for _ in range(n)]
    for k in range(3):
        for v, c in zip(faces[:, k], cls, strict=True):
            node_cls[v].add(int(c))
    # nearest plane within tolerance
    dist = np.abs(nodes @ planes[:, :3].T - planes[:, 3])
    near = dist.argmin(1)
    close = dist[np.arange(n), near] < 1e-6
    for v in np.flatnonzero(on_b):
        cs = node_cls[v]
        if S2.END_FACE in cs and close[v]:
            kind[v] = PLANAR if cs == {S2.END_FACE} else LOOP
            plane[v] = near[v]
        elif len(cs) > 1 and close[v]:
            kind[v] = LOOP
            plane[v] = near[v]
    proj = Projector(res.field, planes)
    idx = np.flatnonzero(on_b)
    moved = proj.project(nodes[idx], kind[idx], plane[idx])
    step = np.linalg.norm(moved - nodes[idx], axis=1)
    new = nodes.copy()
    new[idx] = moved
    # roll back moves that invert a cell
    bad_nodes = np.zeros(n, bool)
    for _ in range(4):
        vol = signed_tet_volumes(new, cells)
        bad = vol <= 0
        if not bad.any():
            break
        bad_nodes[np.unique(cells[bad])] = True
        sel = bad_nodes & on_b
        new[sel] = 0.5 * (new[sel] + nodes[sel])
    rep = {
        "boundary_nodes": int(on_b.sum()),
        "projection_move_mm_p50_p99_max": [
            float(np.median(step)),
            float(np.percentile(step, 99)),
            float(step.max()),
        ],
        "rolled_back_nodes": int(bad_nodes.sum()),
        "loop_nodes": int((kind == LOOP).sum()),
        "planar_nodes": int((kind == PLANAR).sum()),
    }
    return new, rep, kind, plane


def stub_zone_mask(model: W.TissueModel, centroids):
    """Smooth membership of points in the venous/caval stub zones of the wall model."""
    zone = getattr(model, "stub_zone", None)
    if zone is None:
        return np.zeros(len(centroids), bool)
    h = model.h
    lo = np.maximum(np.floor(centroids.min(0) / h).astype(int) - 6, 0)
    hi = np.minimum(np.ceil(centroids.max(0) / h).astype(int) + 7, zone.shape)
    sl = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi, strict=True))
    g = ndi.gaussian_filter((zone[sl] > 0).astype(np.float32), 1.0)
    return ndi.map_coordinates(g, (centroids / h - lo).T, order=1, mode="nearest") > 0.5


def assemble_surfaces(model, res, nodes, cells, labels, bfaces, bcls, bowner, warnings):
    """Rows (triangles, ids, closure flags) of every surface of the contract, plus a report."""
    n = len(nodes)
    rows, ids, closure = [], [], []

    def add(t, sid, closed=False):
        if len(t):
            rows.append(np.asarray(t, np.int64))
            ids.append(np.full(len(t), sid, np.int64))
            closure.append(np.full(len(t), closed, bool))

    for ch, sid in CAVITY_SURFACE.items():
        add(bfaces[bcls == ch][:, ::-1], sid)
    owner_label = labels[bowner]
    cen = nodes[bfaces].mean(1)
    outer = bcls == 0
    in_zone = np.zeros(len(bfaces), bool)
    if (outer | (bcls == S2.END_FACE)).any():
        in_zone = stub_zone_mask(model, cen)
    epi = outer & np.isin(owner_label, (30, 31, 32, 33)) & ~in_zone
    add(bfaces[epi], EPICARDIUM)
    report: dict = {
        "epicardium_triangles": int(epi.sum()),
        "outer_triangles_without_id": int((outer & ~epi).sum()),
        "outer_triangles_in_stub_zone": int((outer & in_zone).sum()),
    }
    # caps
    loops = class_loops_of(bfaces, bcls, n)
    cap_report = []
    la, ra = [], []
    entries = []
    for pair, lp, closed in loops:
        if pair == (0, S2.END_FACE):
            continue
        if not closed:
            raise S2.SurfaceFailure("open_class_border", f"class border {pair} does not close")
        entries.append((pair, lp))
    for pair, lp in entries:
        xyz = nodes[lp]
        centre = xyz.mean(0)
        if pair[1] == S2.END_FACE:
            ch = pair[0]
            d = np.abs(res.planes[: len(res.cuts), :3] @ centre - res.planes[: len(res.cuts), 3])
            cut = res.cuts[int(d.argmin())]
            normal = cut.normal
            if ch == W.CH_LA:
                la.append(len(cap_report))
                sid = None
            elif ch == W.CH_RA:
                ra.append(len(cap_report))
                sid = None
            else:
                sid = DISTAL_DISK.get(ch)
            up, down = ch, None
        else:
            up_dn = [
                (o.upstream, o.downstream, o)
                for o in model.orifices.values()
                if {o.upstream, o.downstream} == set(pair)
            ]
            if not up_dn:
                raise S2.SurfaceFailure("unexpected_class_border", f"class border {pair}")
            up, down, o = up_dn[0]
            normal = o.normal
            sid = ORIFICE_DISK[(up, down)]
        tri, method = triangulate_cap(nodes, lp, normal)
        cap_report.append(
            {
                "pair": list(pair),
                "nodes": len(lp),
                "centre_mm": centre.tolist(),
                "method": method,
                "triangles": len(tri),
                "id": sid,
                "up": int(up),
                "down": None if down is None else int(down),
                "tri": tri,
            }
        )
    if la:
        if len(la) == 4:
            num = number_la_caps(
                np.array([nodes[cap_report[i]["tri"].ravel()].mean(0) for i in la]), model
            )
            for j, i in enumerate(la):
                cap_report[i]["id"] = num[j]
        else:
            for k, i in enumerate(la):
                cap_report[i]["id"] = LA_VEIN_CAP_IDS[min(k, 3)]
    if ra:
        ra_z = float(np.argwhere(model.blood == W.CH_RA)[:, 2].mean() * model.h)
        for i in ra:
            z = float(nodes[cap_report[i]["tri"].ravel()][:, 2].mean())
            cap_report[i]["id"] = CAVA_CAP_IDS[0] if z > ra_z else CAVA_CAP_IDS[1]
    for c in cap_report:
        tri, sid, up, down = c["tri"], c["id"], c["up"], c["down"]
        if sid is None:
            raise S2.SurfaceFailure("cap_without_id", f"cap loop {c['pair']}")
        if down is not None:  # valve orifice
            add(tri, CAVITY_SURFACE[up], True) if up in CLOSED else None
            add(tri, sid)
            if down in CLOSED:
                add(tri[:, ::-1], CAVITY_SURFACE[down], True)
        else:  # vein mouth or arterial outlet
            if up in CLOSED:
                add(tri, CAVITY_SURFACE[up], True)
            add(tri, sid)
    report["caps"] = [{k: v for k, v in c.items() if k != "tri"} for c in cap_report]
    end_nodes = np.unique(bfaces[bcls == S2.END_FACE])
    return (
        np.concatenate(rows),
        np.concatenate(ids),
        np.concatenate(closure),
        end_nodes,
        report,
    )


BOUNDS = {
    "min_dihedral_deg": 5.0,  # hard floor (the target is 8)
    "min_mean_ratio": 0.05,
    "min_volume_over_median": 0.0135,
    "min_lumped_over_median": 0.02,
}


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def build_mesh2(
    vol,
    wall_params: W.WallParams,
    mesh_params: MeshParams2 | None = None,
    model: W.TissueModel | None = None,
    workdir=None,
    log=lambda *_: None,
    want_model: bool = False,
):
    """Canonical volume -> mesh dictionary and report (same keys as ``build.build_mesh``).

    Raises ``surface2.SurfaceFailure`` with a named code when the wall model does not give a
    topology the contract can represent or TetGen fails."""
    import os

    mp_ = mesh_params or MeshParams2()
    workdir = workdir or os.getcwd()
    report: dict = {"timing_s": {}, "mesher": "v2", "parameters": mp_.as_dict()}
    warnings: list[str] = []
    t0 = time.time()

    def stage(name, t):
        report["timing_s"][name] = round(time.time() - t, 2)

    t = time.time()
    if model is None:
        model = W.synthesize(vol, wall_params)
    stage("walls", t)
    warnings += model.warnings
    report["walls"] = model.report
    h = model.h

    t = time.time()
    sp = S2.SurfaceParams2(edge_mm=mp_.surface_mm)
    res = S2.build_surface2(model, wall_params, sp, log=log)
    res.report["h"] = h
    res.cls = S2.classify_triangles(res, model, wall_params)
    warnings += res.warnings
    stage("surface", t)
    report["surface"] = {
        **res.report,
        "vertices": len(res.points),
        "triangles": len(res.triangles),
        "class_counts": np.bincount(res.cls.astype(int), minlength=8).tolist(),
    }
    np.savez_compressed(
        os.path.join(workdir, "surface.npz"),
        points=res.points,
        triangles=res.triangles,
        cls=res.cls,
        kind=res.kind,
        cedges=np.asarray(res.cedges, np.int64).reshape(-1, 2),
    )
    fails, topo = topology_check(model, res)
    report["topology"] = topo
    if fails:
        report["failures"] = [{"code": c, "message": m} for c, m in fails]
        raise S2.SurfaceFailure(fails[0][0], fails[0][1], {"all": fails, "report": report})

    # tetrahedralisation
    t = time.time()
    max_vol = mp_.edge_mm**3 / (6.0 * np.sqrt(2.0))
    sw = f"pq{mp_.quality_ratio}/{mp_.min_dihedral}a{max_vol:.5g}Q"
    nodes, cells, tf, tm, tinfo = run_tetgen(
        res.points,
        res.triangles,
        MARK + res.cls.astype(np.int64),
        sw,
        workdir,
        mp_.tetgen_timeout_s,
    )
    stage("tetgen", t)
    report["tetgen"] = tinfo
    cells, _n_flipped = orient_cells(nodes, cells)
    n = len(nodes)
    bfaces, bowner = boundary_faces(cells, n)
    bmark, unmatched = match_markers(bfaces, tf, tm, n)
    if unmatched:
        raise S2.SurfaceFailure(
            "tetgen_boundary", f"{unmatched} boundary faces without a TetGen marker"
        )
    bcls = (bmark - MARK).astype(np.int64)
    bfaces = _orient_outward(nodes, bfaces, bowner, cells)

    # smooth boundary nodes
    t = time.time()
    nodes, prep, _kind, _plane = project_boundary_nodes(nodes, bfaces, bcls, res, cells, log)
    report["boundary_projection"] = prep
    stage("project", t)

    # labels
    t = time.time()
    wall_sel = np.isin(bcls, list(CAVITY_SURFACE))
    wall_id = np.array([CAVITY_SURFACE[int(c)] for c in bcls[wall_sel]])
    labels, _scores, lrep = assign_labels(
        model, nodes, cells, bfaces[wall_sel], bowner[wall_sel], wall_id, mp_
    )
    report["labels"] = lrep
    stage("labels", t)

    t = time.time()
    tris, ids, closure, end_nodes, srep = assemble_surfaces(
        model, res, nodes, cells, labels, bfaces, bcls, bowner, warnings
    )
    stage("surfaces_and_caps", t)
    report["surfaces"] = srep

    # frame: LPS metres as the v1 builder
    lps = np.diag([-1.0, -1.0, 1.0])
    nodes_m = ((nodes + vol.origin) @ lps) * 1e-3
    vol_mm = signed_tet_volumes(nodes, cells)
    volm, q, dmin, dmax = tet_quality(nodes, cells)
    lump = node_lumped_volume(n, cells, volm)
    median_v = float(np.median(np.abs(volm)))
    report["quality"] = {
        "min_dihedral_deg": float(dmin.min()),
        "dihedral_p0.1_p1_p5_deg": np.percentile(dmin, [0.1, 1, 5]).tolist(),
        "max_dihedral_deg": float(dmax.max()),
        "mean_ratio_min": float(q.min()),
        "mean_ratio_p1_p5_p50": np.percentile(q, [1, 5, 50]).tolist(),
        "cell_volume_min_over_median": float(np.abs(volm).min() / median_v),
        "cell_volume_median_mm3": median_v,
        "node_lumped_min_over_median": float(lump.min() / np.median(lump)),
        "cells_min_dihedral_below_5deg": int((dmin < 5).sum()),
        "bounds": BOUNDS,
    }
    del vol_mm
    report["mesh"] = {
        "nodes": n,
        "cells": len(cells),
        "label_cell_counts": {int(k): int((labels == k).sum()) for k in np.unique(labels)},
    }
    problems = []
    qd = report["quality"]
    if qd["min_dihedral_deg"] < BOUNDS["min_dihedral_deg"]:
        problems.append(f"min dihedral {qd['min_dihedral_deg']:.2f} deg")
    if qd["mean_ratio_min"] < BOUNDS["min_mean_ratio"]:
        problems.append(f"min mean ratio {qd['mean_ratio_min']:.3f}")
    if qd["cell_volume_min_over_median"] < BOUNDS["min_volume_over_median"]:
        problems.append(f"smallest cell {qd['cell_volume_min_over_median']:.4f} of the median")
    report["problems"] = problems
    report["warnings"] = warnings
    vend = np.zeros(n, bool)
    vend[end_nodes] = True
    report["vessel_end_nodes"] = int(vend.sum())
    mesh = {
        "nodes": nodes_m,
        "cells": cells.astype(np.int64),
        "labels": labels,
        "triangles": tris.astype(np.int64),
        "surface_ids": ids.astype(np.int64),
        "closure_copy": closure,
        "vessel_end_nodes": np.flatnonzero(vend).astype(np.int64),
        "vessel_end_mask": vend,
    }
    report["timing_s"]["total_mesher2"] = round(time.time() - t0, 2)
    return (mesh, report, model) if want_model else (mesh, report)
