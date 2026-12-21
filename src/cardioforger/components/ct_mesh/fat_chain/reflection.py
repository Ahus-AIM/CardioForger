"""Pericardial reflection rings of a heart: where each vessel leaves the pericardium, and the tissue
beyond (the fat must not reach it).

Lengths are millimetres. The heart arrays are the heart file's (nodes in metres).
"""

from __future__ import annotations

import collections
import json
from collections import defaultdict

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

from cardioforger.flow.coarse_flow_geometry import _closed_oriented

from .. import cap_triangulation, tetmesh2
from .. import vessel_table as VT

# Exterior surface tags of the heart (face_tags): epicardial myocardium and exterior vessel wall.
EXTERIOR_TAGS = (0, 160)


class NoReflectionStation(ValueError):
    """The vessel has no geometric reflection station on its existing wall."""


def boundary_faces(x, cells):
    """Outward-oriented boundary triangles and their owning cell."""
    local = np.array([[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]])
    faces = cells[:, local].reshape(-1, 3)
    owner = np.repeat(np.arange(len(cells)), 4)
    key = np.sort(faces, axis=1)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    b = cnt[inv.ravel()] == 1
    faces, owner = faces[b], owner[b]
    # Orient outward: the fourth vertex must lie on the negative side.
    # Each local face omits its own index. Keep the owner and that index together.
    fourth = cells[owner, np.flatnonzero(b) % 4]
    n = np.cross(x[faces[:, 1]] - x[faces[:, 0]], x[faces[:, 2]] - x[faces[:, 0]])
    flip = np.einsum("ij,ij->i", n, x[fourth] - x[faces[:, 0]]) > 0
    faces[flip] = faces[flip][:, ::-1]
    return faces, owner


def edge_key(a, b, n):
    return np.minimum(a, b) * n + np.maximum(a, b)


def face_adjacency(faces, n):
    """Pairs of faces sharing an edge (manifold edges only) and their edge keys."""
    e = faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    k = edge_key(e[:, 0], e[:, 1], n)
    f = np.repeat(np.arange(len(faces)), 3)
    order = np.argsort(k, kind="stable")
    k, f = k[order], f[order]
    same = np.flatnonzero(k[1:] == k[:-1])
    return f[same], f[same + 1], k[same]


def boundary_loops(faces):
    """Directed boundary edges of a triangle set grouped into closed loops."""
    e = faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    s = {tuple(r) for r in e}
    border = [tuple(r) for r in e if (r[1], r[0]) not in s]
    nxt = defaultdict(list)
    for a, b in border:
        nxt[a].append(b)
    if any(len(v) != 1 for v in nxt.values()):
        raise ValueError("Boundary is not a set of simple loops")
    nxt = {a: v[0] for a, v in nxt.items()}
    loops, seen = [], set()
    for start in nxt:
        if start in seen:
            continue
        loop, a = [], start
        while a not in seen:
            seen.add(a)
            loop.append(a)
            a = nxt[a]
        loops.append(np.array(loop))
    return loops


def wall_components(x, ext_faces, ext_labels):
    """Face-connected components of the exterior vessel wall (label 40) faces."""
    wall = ext_faces[ext_labels == 40]
    fa, fb, _ = face_adjacency(wall, len(x))
    g = coo_matrix((np.ones(len(fa)), (fa, fb)), shape=(len(wall), len(wall)))
    _, comp = connected_components(g, directed=False)
    return wall, comp


def vessel_root(x, cells, labels, groups, name, ext_faces, ext_labels, table=None):
    """Root point, initial axis and exterior wall faces of one vessel extension.

    Arteries start at their valve ring (``ring`` of the vessel table: 35 aortic, 34 pulmonary in
    case 250), axis = ring-plane normal away from the ventricle. A vein starts at the junction
    of its exterior wall component (the one
    holding its extension group) with the myocardial exterior, axis = junction-plane normal
    pointing into the wall component."""
    vessel = (table or VT.DEFAULT).get(name)
    wall, comp = wall_components(x, ext_faces, ext_labels)
    if vessel.ring is not None:
        ring_label, ventricle = vessel.ring
        pts = x[np.unique(cells[labels == ring_label])]
        away = pts.mean(axis=0) - x[np.unique(cells[labels == ventricle])].mean(axis=0)
        root = pts.mean(axis=0)
        tree = cKDTree(x[wall].mean(axis=1))
        _, nearest = tree.query(root, k=50)
        faces = wall[comp == np.bincount(comp[nearest]).argmax()]
    else:
        own = np.unique(cells[groups == name])
        member = np.isin(wall, own).any(axis=1)
        if not member.any():
            raise NoReflectionStation(f"{name}: no exterior wall on the retained extension")
        faces = wall[comp == np.bincount(comp[member]).argmax()]
        myo_nodes = np.unique(ext_faces[ext_labels != 40])
        junction = np.intersect1d(np.unique(faces), myo_nodes)
        pts = x[junction]
        root = pts.mean(axis=0)
        away = x[np.unique(faces)].mean(axis=0) - root
    axis = np.linalg.svd(pts - root, full_matrices=False)[2][2]
    axis = axis if axis @ away > 0 else -axis
    return root, axis, faces


def _plane_loop(x, faces, centre, normal, radius):
    """Boundary loop of the faces on the heart side of a plane inside a ball, around the center.

    The loop consists of existing edges whose vertices all lie on the heart side."""
    sd = (x - centre) @ normal
    near = np.linalg.norm(x[faces].mean(axis=1) - centre, axis=1) < radius
    sub = faces[near]
    below = (sd[sub] < 0).all(axis=1)
    above = ~below
    n = len(x)
    fa, fb, k = face_adjacency(sub, n)
    cut = below[fa] != above[fb]
    cut = (below[fa] & above[fb]) | (above[fa] & below[fb])
    ek = np.unique(k[cut])
    return ek, sub, below, sd


def find_rim(x, ext_faces, c, a, r0):
    """Rim ring on the outer wall of a vessel in the plane (c, a) of section radius r0.

    Returns a dict with the ring node loop (existing exterior nodes, oriented like the heart-side
    faces), the best-fit plane and planarity numbers."""
    fc = x[ext_faces].mean(axis=1) - c
    fr = np.linalg.norm(fc - np.outer(fc @ a, a), axis=1)
    vfaces = ext_faces[(fr < 2.5 * r0 + 10.0) & (np.abs(fc @ a) < 8.0)]
    ek, sub, below, _sd = _plane_loop(x, vfaces, c, a, 1e9)
    n = len(x)
    edges = np.c_[ek // n, ek % n]
    # Directed loop following the below faces' orientation.
    keyset = set(ek.tolist())
    directed = []
    for f in sub[below]:
        for i in range(3):
            p, q = f[i], f[(i + 1) % 3]
            if int(edge_key(p, q, n)) in keyset:
                directed.append((p, q))
    if len(directed) != len(edges):
        raise ValueError("Rim cut is not manifold")
    nxt = {}
    for p, q in directed:
        if p in nxt:
            raise ValueError("Rim cut touches itself")
        nxt[p] = q
    prev = {q: p for p, q in nxt.items()}
    loops, seen = [], set()
    for s0 in nxt:
        if s0 in seen:
            continue
        lp, v = [], s0
        while v in nxt and v not in seen:
            seen.add(v)
            lp.append(v)
            v = nxt[v]
        if v == s0 and s0 in prev:
            loops.append(np.array(lp))

    # Keep the loop that winds around the center line.
    def winding(lp):
        q = x[lp] - c
        e1 = np.cross(a, [1.0, 0, 0] if abs(a[0]) < 0.9 else [0, 1.0, 0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(a, e1)
        ang = np.unwrap(np.arctan2(q @ e2, q @ e1))
        return (
            ang[-1]
            - ang[0]
            + np.angle(
                np.exp(1j * (np.arctan2(q[0] @ e2, q[0] @ e1) - np.arctan2(q[-1] @ e2, q[-1] @ e1)))
            )
        ) / (2 * np.pi)

    around = [lp for lp in loops if abs(round(winding(lp))) == 1]
    if len(around) != 1:
        raise ValueError(
            f"Expected one rim loop around the vessel, found {len(around)} of {len(loops)}"
        )
    ring = around[0]
    pts = x[ring]
    centre = pts.mean(axis=0)
    normal = np.linalg.svd(pts - centre, full_matrices=False)[2][2]
    if normal @ a < 0:
        normal = -normal
    off = (pts - centre) @ normal
    radial = np.linalg.norm((pts - centre) - np.outer(off, normal), axis=1)
    seg = np.linalg.norm(pts - np.roll(pts, -1, axis=0), axis=1)
    return dict(
        ring=ring,
        centre=centre,
        normal=normal,
        loops_found=len(loops),
        nodes=len(ring),
        perimeter_mm=float(seg.sum()),
        edge_mm=[float(seg.min()), float(np.median(seg)), float(seg.max())],
        planarity_rms_mm=float(np.sqrt((off**2).mean())),
        planarity_max_mm=float(np.abs(off).max()),
        radius_mm=[float(radial.min()), float(radial.mean()), float(radial.max())],
    )


def junction_distance(x, tube, myo_nodes, root, junction_radius_mm=35.0):
    """Geodesic distance along the tube faces from the junction with the myocardial exterior."""
    nodes, inv = np.unique(tube, return_inverse=True)
    t = inv.reshape(-1, 3)
    e = np.vstack((t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]))
    w = np.linalg.norm(x[nodes[e[:, 0]]] - x[nodes[e[:, 1]]], axis=1)
    g = coo_matrix((w, (e[:, 0], e[:, 1])), shape=(len(nodes),) * 2).tocsr()
    jn = np.isin(nodes, myo_nodes) & (np.linalg.norm(x[nodes] - root, axis=1) < junction_radius_mm)
    if not jn.any():
        raise ValueError("Vessel wall has no junction with the myocardial exterior")
    d = np.full(len(x), np.inf)
    d[nodes] = dijkstra(g, directed=False, indices=np.flatnonzero(jn), min_only=True)
    return d, nodes[jn]


def planar_rim(x, tube, dist, level_mm, band_mm=3.0, window_mm=12.0):
    """Planar rim: the plane is fitted to the band of wall nodes at geodesic distance level +- band
    from the junction (center = mean, normal = least-variance direction, pointing away from the
    junction); the ring is the boundary loop of the heart-side faces of that plane among the wall
    faces within level +- window."""
    nodes = np.unique(tube)
    band = nodes[np.abs(dist[nodes] - level_mm) < band_mm]
    if len(band) < 12:
        raise ValueError("Too few wall nodes at the rim level")
    c = x[band].mean(axis=0)
    a = np.linalg.svd(x[band] - c, full_matrices=False)[2][2]
    nearer = nodes[np.abs(dist[nodes] - (level_mm - 2 * band_mm)) < band_mm]
    if len(nearer) and (x[nearer].mean(axis=0) - c) @ a > 0:
        a = -a
    fd = dist[tube].max(axis=1)
    sub = tube[np.isfinite(fd) & (np.abs(dist[tube].min(axis=1) - level_mm) < window_mm)]
    rim = find_rim(x, sub, c, a, 1e9)
    rim["level_mm"] = float(level_mm)
    return rim


def section_rim(x, faces, centre, axis, *, iterations=4, step_mm=2.0):
    """Planar rim on the closed tissue boundary `faces` around the vessel through `centre`.

    The plane through the current center with the current axis cuts the boundary; the loop (of
    existing edges, heart side) that winds once around the center with the smallest perimeter is
    the ring. The center is moved to the ring centroid and the axis to the line joining the ring
    centroids of two planes `step_mm` apart, `iterations` times."""
    c, a = np.asarray(centre, float), np.asarray(axis, float) / np.linalg.norm(axis)
    rim = None
    for it in range(iterations + 1):
        rim = _winding_loop(x, faces, c, a)
        if it == iterations:
            break
        ahead = _winding_loop(x, faces, rim["centre_poly"] + step_mm * a, a)
        d = ahead["centre_poly"] - rim["centre_poly"]
        if np.linalg.norm(d) > 0 and (d / np.linalg.norm(d)) @ a > 0.8:
            a = d / np.linalg.norm(d)
        c = rim["centre_poly"]
    if rim["normal"] @ a < 0:
        rim["normal"] = -rim["normal"]
    rim["axis"] = a
    rim["plane_centre"] = c
    return rim


def plane_section_loops(x, faces, c, a, radius=45.0):
    """Exact plane section of a closed manifold triangle surface as ordered loops of crossed edges.

    Returns a list of (crossing points, below-vertex node rings). Each node ring is a closed path of
    mesh edges through the heart-side vertices of consecutive crossed edges; repeated vertices are
    shortcut so the ring is simple."""
    sd = (x - c) @ a
    below = sd < 0
    f = faces[(below[faces].any(axis=1)) & (~below[faces]).any(axis=1)]
    f = f[np.linalg.norm(x[f].mean(axis=1) - c, axis=1) < radius]
    n = len(x)
    edge_faces = defaultdict(list)
    for fi, t in enumerate(f):
        for i in range(3):
            p, q = int(t[i]), int(t[(i + 1) % 3])
            if below[p] != below[q]:
                edge_faces[int(edge_key(p, q, n))].append(fi)
    face_edges = defaultdict(list)
    for k, fl in list(edge_faces.items()):
        if len(fl) != 2:
            del edge_faces[
                k
            ]  # open (outside the radius) or nonmanifold: chains through it are dropped
            continue
        for fi in fl:
            face_edges[fi].append(k)
    out, used = [], set()
    for start in edge_faces:
        if start in used:
            continue
        seq, k, fprev, closed = [], start, None, False
        while True:
            used.add(k)
            seq.append(k)
            f0, f1 = edge_faces[k]
            fn = f1 if f0 == fprev else f0
            e = face_edges[fn]
            if len(e) != 2:
                break
            k = e[1] if e[0] == k else e[0]
            fprev = fn
            if k == start:
                closed = True
                break
            if k in used or k not in edge_faces:
                break
        if not closed:
            continue
        ends = np.array([[k // n, k % n] for k in seq])
        lo = np.where(below[ends[:, 0]], ends[:, 0], ends[:, 1])
        hi = np.where(below[ends[:, 0]], ends[:, 1], ends[:, 0])
        w = sd[lo] / (sd[lo] - sd[hi])
        pts = x[lo] + w[:, None] * (x[hi] - x[lo])
        ring = [int(lo[0])]
        for v in lo[1:]:
            if v != ring[-1]:
                ring.append(int(v))
        if len(ring) > 1 and ring[-1] == ring[0]:
            ring.pop()
        # shortcut repeated vertices (keep the first visit)
        simple, pos = [], {}
        for v in ring:
            if v in pos:
                del simple[pos[v] + 1 :]
                pos = {u: i for i, u in enumerate(simple)}
            else:
                pos[v] = len(simple)
                simple.append(v)
        out.append((pts, np.array(simple)))
    return out


def _winding_loop(x, faces, c, a):
    e1, e2 = ring_frame(a)
    best = None
    for pts, ring in plane_section_loops(x, faces, c, a):
        q = pts - c
        ang = np.arctan2(q @ e2, q @ e1)
        turns = np.round(np.sum(np.angle(np.exp(1j * np.diff(np.r_[ang, ang[0]])))) / (2 * np.pi))
        if abs(turns) != 1 or len(ring) < 6:
            continue
        per = float(np.linalg.norm(pts - np.roll(pts, -1, axis=0), axis=1).sum())
        if best is None or per < best[0]:
            best = (per, pts, ring)
    if best is None:
        raise ValueError("No boundary loop winds around the vessel centre")
    _, pts, lp = best
    rec = ring_record(x, lp)
    q = pts - c
    uv = np.c_[q @ e1, q @ e2]
    cr = uv[:, 0] * np.roll(uv[:, 1], -1) - np.roll(uv[:, 0], -1) * uv[:, 1]
    area = 0.5 * cr.sum()
    cx = np.sum((uv[:, 0] + np.roll(uv[:, 0], -1)) * cr) / (6 * area)
    cy = np.sum((uv[:, 1] + np.roll(uv[:, 1], -1)) * cr) / (6 * area)
    rec["centre_poly"] = c + cx * e1 + cy * e2
    rec["area_mm2"] = abs(float(area))
    rec["section_points"] = pts
    return rec


def wall_angles(x, faces, rim):
    """Angle (deg) between the rim plane and the boundary faces adjacent to the ring on the heart
    side: 90 means the wall crosses the plane perpendicularly;
    small values mean a tangential cut."""
    if "outlet_cap" in rim:
        ring = rim["ring"]
        edges = edge_key(faces, np.roll(faces, -1, axis=1), len(x))
        adj = faces[np.isin(edges, edge_key(ring, np.roll(ring, -1), len(x))).any(axis=1)]
    else:
        ring = set(int(v) for v in rim["ring"])
        sd = (x - rim["centre"]) @ rim["normal"]
        adj = faces[np.isin(faces, list(ring)).sum(axis=1) >= 2]
        adj = adj[(sd[adj] < 1e-9).all(axis=1)]
    n = np.cross(x[adj[:, 1]] - x[adj[:, 0]], x[adj[:, 2]] - x[adj[:, 0]])
    n /= np.linalg.norm(n, axis=1)[:, None]
    return np.degrees(np.arccos(np.clip(np.abs(n @ rim["normal"]), 0, 1)))


def ring_record(x, ring, extra=None):
    pts = x[ring]
    centre = pts.mean(axis=0)
    normal = np.linalg.svd(pts - centre, full_matrices=False)[2][2]
    off = (pts - centre) @ normal
    radial = np.linalg.norm((pts - centre) - np.outer(off, normal), axis=1)
    seg = np.linalg.norm(pts - np.roll(pts, -1, axis=0), axis=1)
    rec = dict(
        ring=np.asarray(ring),
        centre=centre,
        normal=normal,
        nodes=len(ring),
        perimeter_mm=float(seg.sum()),
        edge_mm=[float(seg.min()), float(np.median(seg)), float(seg.max())],
        planarity_rms_mm=float(np.sqrt((off**2).mean())),
        planarity_max_mm=float(np.abs(off).max()),
        radius_mm=[float(radial.min()), float(radial.mean()), float(radial.max())],
    )
    rec.update(extra or {})
    return rec


def ring_frame(normal):
    e1 = np.cross(normal, [1.0, 0, 0] if abs(normal[0]) < 0.9 else [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(normal, e1)


def face_tags(x_count, faces, triangles, surface_ids):
    """Surface id of each face from the tagged triangles (0 where untagged, e.g. fat faces)."""
    n = x_count
    srt = lambda t: np.sort(t, axis=1).astype(np.int64)  # noqa: E731
    key = lambda t: (srt(t) * np.array([n * n, n, 1])).sum(axis=1)  # noqa: E731
    lookup = dict(zip(key(triangles).tolist(), np.asarray(surface_ids).tolist(), strict=True))
    return np.array([lookup.get(k, 0) for k in key(faces).tolist()], dtype=np.int64)


def _trim_ring_ears(env, rims):
    """Drop a ring node b when consecutive ring nodes a, b, c span an envelope
    triangle; the triangle
    then lies beyond the ring. Repeated until no ring chord is an envelope edge, so the planar cap
    never reuses an envelope edge (which would make the closed volume surface nonmanifold)."""
    rims = {k: dict(v, ring=np.asarray(v["ring"]).copy()) for k, v in rims.items()}
    tri_set = {frozenset(map(int, t)) for t in env}
    removed = set()
    changed = True
    while changed:
        changed = False
        for r in rims.values():
            if "outlet_cap" in r:
                continue
            ring = list(map(int, r["ring"]))
            m = len(ring)
            for i in range(m):
                a, b, c = ring[i - 1], ring[i], ring[(i + 1) % m]
                key = frozenset((a, b, c))
                if key in tri_set and m > 4:
                    tri_set.discard(key)
                    removed.add(key)
                    del ring[i]
                    r["ring"] = np.array(ring)
                    r["ears_trimmed"] = r.get("ears_trimmed", 0) + 1
                    changed = True
                    break
    keep = np.array([frozenset(map(int, t)) not in removed for t in env])
    return env[keep], rims


def heart_envelope(x, faces, tags, owner_labels, rims, exterior_tags=(0, 160)):
    """Heart + fat envelope (tag 193) and its closing caps.

    `faces` are the outward boundary faces of heart + fat, `tags` their surface ids. The flood
    starts on left-ventricular epicardium and crosses only exterior faces, never a rim ring edge.
    The envelope boundary must consist of the rim rings plus the epicardial mouths of coronary
    venous bores; each loop is closed by a planar cap of its own nodes (rim caps are the shared
    reflection caps of tags 190/191)."""
    n = len(x)
    ext = np.isin(tags, exterior_tags)
    idx = np.flatnonzero(ext)
    sub = faces[idx]
    fa, fb, k = face_adjacency(sub, n)
    blocked = set()
    for r in rims.values():
        ring = np.asarray(r["ring"])
        blocked.update(edge_key(ring, np.roll(ring, -1), n).tolist())
    keep = ~np.isin(k, list(blocked))
    g = coo_matrix((np.ones(keep.sum()), (fa[keep], fb[keep])), shape=(len(sub),) * 2)
    _, comp = connected_components(g, directed=False)
    seed = np.flatnonzero((tags[idx] == 160) & (owner_labels[idx] == 31))
    if not len(seed):
        seed = np.flatnonzero(owner_labels[idx] == 31)
    region = comp == np.bincount(comp[seed]).argmax()
    env = sub[region]
    env, rims = _trim_ring_ears(env, rims)
    loops = boundary_loops(env)
    ring_sets = {name: set(np.asarray(r["ring"]).tolist()) for name, r in rims.items()}
    caps, cap_names, others = [], [], []
    oriented = {
        (int(a), int(b)) for t in env for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0]))
    }
    for lp in loops:
        match = [name for name, rs in ring_sets.items() if set(lp.tolist()) == rs]
        if match:
            normal = rims[match[0]]["normal"]
        else:
            pts = x[lp] - x[lp].mean(axis=0)
            normal = np.cross(pts, np.roll(pts, -1, axis=0)).sum(axis=0)
            others.append(lp)
        source_cap = rims[match[0]].get("outlet_cap") if match else None
        if source_cap is not None:
            cap = source_cap
        else:
            cap, _ = tetmesh2.triangulate_cap(x, lp, normal)
        # The cap must traverse the loop opposite to the envelope.
        e = {(int(a), int(b)) for t in cap for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0]))}
        ring_edges = {(int(a), int(b)) for a, b in zip(lp, np.roll(lp, -1), strict=True)}
        ring_edges |= {(b, a) for a, b in ring_edges}
        same = sum((a, b) in oriented for a, b in e & ring_edges)
        opposite = sum((b, a) in oriented for a, b in e & ring_edges)
        if same > opposite:
            cap = cap[:, ::-1]
        caps.append(cap)
        cap_names.append(match[0] if match else "bore")
    missing = [name for name, rs in ring_sets.items() if name not in cap_names]
    if missing:
        raise ValueError(f"Rim rings not on the envelope boundary: {missing}")
    return dict(
        envelope=env,
        rims=rims,
        caps=caps,
        cap_names=cap_names,
        other_loops=[len(lp) for lp in others],
        components=int(comp.max() + 1),
    )


def signed_volume_ml(x, tri):
    p = x[tri]
    return float(np.einsum("ij,ij->i", p[:, 0], np.cross(p[:, 1], p[:, 2])).sum() / 6.0 / 1000.0)


def _lumen_loop(x, faces, c, a):
    """Smallest section loop of the full boundary (the lumen) winding around c."""
    return _winding_loop(x, faces, c, a)


def first_free_station(
    x,
    all_faces,
    ext_faces,
    wall_nodes,
    start,
    axis,
    *,
    step_mm=1.5,
    max_mm=120.0,
    area_ratio=2.2,
    margin_mm=3.0,
    forward=True,
):
    """March along a vessel from `start` following its lumen centroid and return the first station
    whose exterior section is a free tube: one exterior loop around the lumen whose nodes are all
    vessel wall (label 40) and whose area is below `area_ratio` x the lumen area (a fused block of
    vessel and atrial sleeve has neither). The rim is placed `margin_mm` further on. The fusion
    height is therefore measured, not prescribed. Returns (center, axis, station_mm, log)."""
    c, a = np.asarray(start, float), np.asarray(axis, float) / np.linalg.norm(axis)
    log, prev = [], None
    wall = np.zeros(len(x), bool)
    wall[wall_nodes] = True
    t = 0.0
    found = None
    while t <= max_mm:
        try:
            lum = _lumen_loop(x, all_faces, c, a)
            cen = lum["centre_poly"]
            if prev is not None:
                d = cen - prev
                if np.linalg.norm(d) > 1e-6 and (d / np.linalg.norm(d)) @ a > 0.7:
                    a = 0.7 * a + 0.3 * d / np.linalg.norm(d)
                    a /= np.linalg.norm(a)
            prev = cen
            c = cen
            try:
                ex = _winding_loop(x, ext_faces, c, a)
                free = bool(
                    wall[ex["ring"]].all() and ex["area_mm2"] < area_ratio * lum["area_mm2"]
                )
                log.append((t, round(lum["area_mm2"]), round(ex["area_mm2"]), free))
            except ValueError:
                free = False
                log.append((t, round(lum["area_mm2"]), None, False))
        except ValueError:
            free = False
            log.append((t, None, None, False))
        if not free:
            found = None
        elif found is None:
            found = t
        if found is not None and t >= found + margin_mm:
            return c, a, t, log
        c = c + step_mm * a
        t += step_mm
    raise NoReflectionStation(f"No free tube section within {max_mm} mm: {log[-6:]}")


def neighbour_count(x, rim, other_nodes, radius_extra_mm=3.0, half_height_mm=4.0):
    """Heart-side nodes of other structures within the ring radius + `radius_extra_mm` and
    +-`half_height_mm` of the ring plane: the room the sac needs to leave the wall."""
    q = x[other_nodes] - rim["centre"]
    h = q @ rim["normal"]
    a, r = _angles(x[other_nodes], rim)
    ra, rr = _angles(x[rim["ring"]], rim)
    o = np.argsort(ra)
    lim = np.interp(a, ra[o], rr[o], period=2 * np.pi) + radius_extra_mm
    return int(((np.abs(h) < half_height_mm) & (r < lim)).sum())


def best_vein_station(
    x, ext_faces, tube, myo_nodes, root, levels=(6, 7, 8, 9, 10, 11, 12, 13, 14), other_nodes=None
):
    """Vein rim rule: among stations at the given geodesic distances (mm) from the atrial junction,
    take the planar section ring with no other heart-side structure next to it (see
    `neighbour_count`) and, among those, the largest 5th-percentile wall angle."""
    dist, _ = junction_distance(x, tube, myo_nodes, root)
    best = None
    tube_nodes = np.unique(tube)
    for lev in levels:
        try:
            seed = planar_rim(x, tube, dist, lev)
            rim = section_rim(x, ext_faces, seed["centre"], seed["normal"], iterations=2)
        except ValueError:
            continue
        ang = wall_angles(x, ext_faces, rim)
        crowd = (
            0
            if other_nodes is None
            else neighbour_count(
                x,
                rim,
                np.setdiff1d(other_nodes, tube_nodes),
                radius_extra_mm=1.5,
                half_height_mm=2.5,
            )
        )
        rim["neighbour_nodes"] = crowd
        score = float(np.percentile(ang, 5)) - 10.0 * crowd
        rim["station_mm"] = float(lev)
        rim["wall_angle_p5_median_deg"] = [score, float(np.median(ang))]
        if best is None or score > best[0]:
            best = (score, rim)
    if best is None:
        raise NoReflectionStation("No vein rim station")
    return best[1]


def _angles(pts, rim):
    e1, e2 = ring_frame(rim["normal"])
    q = pts - rim["centre"]
    return np.arctan2(q @ e2, q @ e1), np.hypot(q @ e1, q @ e2)


# ----------------------------------------------------------------------------- reflection chain
RULES = {
    "AO": "first free station marching from the aortic valve plane: exact plane section of the "
    "exterior wall faces whose exterior loop uses only vessel-wall (label 40) nodes and has area "
    "< 2.2x the lumen area; the ring is placed 3 mm further on (heart-only rings, margin 3 mm)",
    "PA": "stations 2-10 mm in from the PA outlet; the one with the fewest other envelope nodes "
    "within ring radius + 1.5 mm and +-2.5 mm height",
    "veins": "stations at geodesic distance 6-14 mm from the atrial junction, maximising p5 wall "
    "angle minus 10 x crowding",
    "ring": "heart-side vertices of the exterior edges crossed by the station plane (an existing "
    "edge loop); normal points away from the heart",
    "beyond": "nodes connected through tetrahedron edges to the far side of the ring without "
    "passing the heart envelope nodes or the heart-side half-space within 1.5 ring radii of the "
    "ring centre",
}


def _heart_mesh(heart):
    """Heart nodes (mm), cells and labels."""
    x = 1000.0 * np.asarray(heart["nodes"], float)
    return x, np.asarray(heart["cells"]), np.asarray(heart["labels"])


def _terminal_rim(x, exterior, heart, vessel):
    """Use the measured pressure cap when its full rim is a physical exterior edge loop.

    There is no extrapolated vessel wall. The existing grid ring margin gives the fat
    clearance measured inwards from the cap plane.
    """
    surface_ids = np.asarray(heart["surface_ids"])
    copies = np.asarray(heart.get("closure_copy", np.zeros(len(surface_ids), bool)), dtype=bool)
    cap = np.asarray(heart["triangles"])[(surface_ids == vessel.cap) & ~copies]
    if not len(cap):
        raise NoReflectionStation(f"{vessel.name}: missing outlet cap {vessel.cap}")
    try:
        loop = cap_triangulation.rim_loop(cap)
    except cap_triangulation.CapRepairError as error:
        raise NoReflectionStation(f"{vessel.name}: unusable outlet cap {vessel.cap}") from error
    ext_keys, counts = np.unique(
        edge_key(exterior, np.roll(exterior, -1, axis=1), len(x)), return_counts=True
    )
    rim_keys = edge_key(loop, np.roll(loop, -1), len(x))
    if not np.isin(rim_keys, ext_keys[counts == 1]).all():
        raise NoReflectionStation(
            f"{vessel.name}: cap {vessel.cap} does not follow a complete exterior outlet rim"
        )
    points = x[cap]
    area = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
    normal = area.sum(axis=0)
    if not np.isfinite(normal).all() or np.linalg.norm(normal) == 0:
        raise NoReflectionStation(f"{vessel.name}: outlet cap {vessel.cap} has no normal")
    rim = ring_record(x, loop)
    if rim["normal"] @ normal < 0:
        rim["normal"] = -rim["normal"]
    rim.update(
        outlet_cap=cap,
        outlet_surface_id=vessel.cap,
        station_mm=0.0,
        station_reference="measured_outlet_cap",
        area_mm2=float(np.linalg.norm(area, axis=1).sum() / 2),
    )
    return rim


def build_reflection(heart, config, log=print, table=None):
    """Reflection rings and beyond-ring tissue of ``heart`` (the dict of its npz).

    ``config`` (the ``reflection`` block of the per-case config): ``rings`` (all ring names in
    output order: every vessel of the vessel table once), ``aorta_margin_mm`` and the candidate
    ``pa_stations_mm`` (distance in from the pulmonary outlet). The aorta, the pulmonary artery
    and the veins are the vessels of that kind in ``table`` (default: case 250's); a ring name the
    table lacks, or a table without an aorta or pulmonary artery, is a named error.

    Returns ``(arrays, vessels, parts)``: ``arrays`` is the content of the reflection npz
    (``<ring>_ring``, ``<ring>_beyond``, heart node ids), ``vessels`` the per-ring json block and
    ``parts`` the rims and envelope numbers for the run record."""
    table = table or VT.DEFAULT
    names = list(config["rings"])
    stale = sorted({"aorta", "pulmonary_artery", "veins"} & set(config))
    if stale:
        raise VT.VesselTableError(f"reflection config keys {stale} come from the vessel table now")
    table.select(names, "reflection.rings")
    if set(names) != set(table.names):
        raise VT.VesselTableError(
            f"reflection.rings {names} must list every vessel of the table {list(table.names)}"
        )
    ao = table.single("aorta").name
    pa = table.single("pulmonary_artery").name
    x, c, lab = _heart_mesh(heart)
    bf, ow = boundary_faces(x, c)
    tags = face_tags(len(x), bf, heart["triangles"], heart["surface_ids"])
    ext = np.isin(tags, EXTERIOR_TAGS)
    ef = bf[ext]
    el = lab[ow[ext]]
    # provisional envelope node set (exterior faces) for the crowd score of the station search
    envn = np.unique(ef)
    myo = np.unique(ef[el != 40])
    G = np.r_[heart["groups"], np.full(len(c) - len(heart["groups"]), "fat")]
    wall = np.unique(c[lab == 40])
    rims = {}
    # artery with a valve ring: first free station marching from the valve plane
    ring_label, ventricle = table.get(ao).ring
    ring = x[np.unique(c[lab == ring_label])]
    st = ring.mean(0)
    nrm = np.linalg.svd(ring - st)[2][2]
    if nrm @ (st - x[np.unique(c[lab == ventricle])].mean(0)) < 0:
        nrm = -nrm
    try:
        cc, a, t, _ = first_free_station(
            x, bf, ef, wall, st, nrm, margin_mm=float(config["aorta_margin_mm"])
        )
    except NoReflectionStation:
        r = _terminal_rim(x, ef, heart, table.get(ao))
    else:
        r = section_rim(x, ef, cc, a, iterations=0)
        r["station_mm"] = t
    rims[ao] = r
    # pulmonary artery: march inward from its outlet; the candidate with the fewest neighbors
    e = heart["vessel_end_nodes"]
    own = np.unique(c[pa == G])
    pe = x[np.intersect1d(e, own)]
    best = None
    if len(pe) >= 3:
        oc = pe.mean(0)
        on = np.linalg.svd(pe - oc)[2][2]
        if on @ (x[own].mean(0) - oc) < 0:
            on = -on
        for sst in config["pa_stations_mm"]:
            try:
                r = section_rim(x, ef, oc + sst * on, -on, iterations=0)
            except ValueError:
                continue
            r["station_mm"] = sst
            r["neighbour_nodes"] = neighbour_count(x, r, np.setdiff1d(envn, own))
            log(f"{pa} candidate station {sst} mm: {r['neighbour_nodes']} neighbour nodes")
            if best is None or r["neighbour_nodes"] < best["neighbour_nodes"]:
                best = r
    if best is None:
        best = _terminal_rim(x, ef, heart, table.get(pa))
    rims[pa] = best
    for vessel in table.of_kind("vein"):
        v = vessel.name
        try:
            root, _, tube = vessel_root(x, c, lab, G, v, ef, el, table)
            rims[v] = best_vein_station(x, ef, tube, myo, root, other_nodes=envn)
        except NoReflectionStation:
            # Excision can leave a labeled vessel cell without an exterior tube.
            rims[v] = _terminal_rim(x, ef, heart, vessel)
    for k, r in rims.items():
        ang = wall_angles(x, ef, r)
        log(
            f"{k} station {r.get('station_mm')} nodes {r['nodes']} "
            f"planarity {r['planarity_rms_mm']:.2f}/{r['planarity_max_mm']:.2f} mm "
            f"wall angle p5/median {np.percentile(ang, 5):.0f}/{np.median(ang):.0f} deg "
            f"area {r['area_mm2']:.0f} crowd {r.get('neighbour_nodes')}"
        )
    # each ring loop must be edge-manifold on the heart boundary
    _e = np.sort(bf[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), 1)
    _u, _k = np.unique(_e, axis=0, return_counts=True)
    _nm = set(_u[_k != 2].ravel().tolist())
    for k, r in rims.items():
        if _nm & set(np.asarray(r["ring"]).tolist()):
            raise ValueError(f"{k}: ring touches a nonmanifold boundary edge; move the station")
    # heart envelope closed by planar caps of the ring nodes
    rims0 = {
        k: {"ring": rims[k]["ring"], "normal": rims[k]["normal"], "centre": rims[k]["centre"]}
        for k in names
    }
    for k in names:
        if "outlet_cap" in rims[k]:
            rims0[k]["outlet_cap"] = rims[k]["outlet_cap"]
    E = heart_envelope(x, bf, tags, lab[ow], rims0)
    caps = np.vstack(E["caps"])
    closed = np.vstack([E["envelope"]] + E["caps"])
    if any("outlet_cap" in rim for rim in rims.values()):
        _closed_oriented(closed)
        if signed_volume_ml(x, closed) <= 0:
            raise ValueError("Short-outlet reflection envelope has nonpositive volume")
    parts = {
        "stations_mm": {k: float(rims[k].get("station_mm", np.nan)) for k in names},
        "envelope_faces": len(E["envelope"]),
        "cap_names": [str(s) for s in E["cap_names"]],
        "components": int(E["components"]) if np.ndim(E["components"]) == 0 else None,
        "closed_volume_ml": float(signed_volume_ml(x, closed)),
        "exterior_tag_census": [
            list(p) for p in collections.Counter(tags.tolist()).most_common(12)
        ],
    }
    try:
        parts["closed_loops_left"] = len(boundary_loops(closed))
    except ValueError as err:
        parts["closed_loops_left"] = f"closure: {err}"
    log(
        f"envelope faces {parts['envelope_faces']} caps {parts['cap_names']} "
        f"volume {parts['closed_volume_ml']:.1f} mL"
    )
    # tissue beyond each ring: through the vessel-wall tet graph, not across the envelope or the
    # heart-side half-space of a ring
    envn = np.unique(np.vstack([E["envelope"], caps]))
    n = len(x)
    blocked = np.zeros(n, bool)
    blocked[envn] = True
    for k in names:
        rc, rn = rims[k]["centre"], rims[k]["normal"]
        rad = np.linalg.norm(x[rims[k]["ring"]] - rc, axis=1).max()
        near = np.linalg.norm(x - rc, axis=1) < 1.5 * rad
        blocked |= near & ((x - rc) @ rn <= 0)
    cw = c[lab == 40]
    e = np.vstack([cw[:, [i, j]] for i in range(4) for j in range(i + 1, 4)])
    keep = ~blocked[e[:, 0]] & ~blocked[e[:, 1]]
    _, comp = connected_components(
        coo_matrix((np.ones(keep.sum()), (e[keep, 0], e[keep, 1])), shape=(n, n)), directed=False
    )
    out, arr = {}, {}
    for k in names:
        rc, rn = rims[k]["centre"], rims[k]["normal"]
        rad = np.linalg.norm(x[rims[k]["ring"]] - rc, axis=1).max()
        seeds = np.flatnonzero(
            ~blocked
            & (np.linalg.norm(x - rc, axis=1) < 1.2 * rad)
            & ((x - rc) @ rn > 0)
            & ((x - rc) @ rn < 3)
        )
        cs = np.unique(comp[seeds])
        nodes = np.flatnonzero(np.isin(comp, cs))
        labs = collections.Counter(
            lab[np.unique(np.flatnonzero(np.isin(c, nodes).any(1)))].tolist()
        )
        arr[k + "_ring"] = rims[k]["ring"]
        arr[k + "_beyond"] = nodes
        out[k] = {
            "ring_point_mm": rc.round(4).tolist(),
            "ring_unit_normal_away_from_heart": (rn / np.linalg.norm(rn)).round(6).tolist(),
            "ring_nodes": len(rims[k]["ring"]),
            "beyond_nodes": len(nodes),
            "beyond_cell_labels": {int(a): int(b) for a, b in labs.items()},
            "station_mm": float(rims[k].get("station_mm", np.nan)),
            "beyond_extent_z_mm": (
                [float(x[nodes, 2].min().round(1)), float(x[nodes, 2].max().round(1))]
                if len(nodes)
                else None
            ),
        }
        if "outlet_cap" in rims[k]:
            out[k]["station_reference"] = rims[k]["station_reference"]
            out[k]["outlet_surface_id"] = rims[k]["outlet_surface_id"]
        log(f"{k}: {out[k]['beyond_nodes']} beyond nodes, labels {dict(labs)}")
    # nodes beyond two rings are reported (the aortic and pulmonary tissue meet at the root)
    allb = np.concatenate([arr[k + "_beyond"] for k in names])
    _, cnt = np.unique(allb, return_counts=True)
    parts["nodes_in_two_beyond_sets"] = int((cnt > 1).sum())
    return arr, out, parts


def write_reflection(path_json, arrays, vessels, heart_sha256):
    """Write ``path_json`` and the sibling npz (the form ``joint_fat.load_reflection`` reads)."""
    npz = str(path_json).rsplit(".", 1)[0] + ".npz"
    np.savez(npz, **arrays)
    record = {
        "heart_sha256": heart_sha256,
        "units": "millimetres (heart file nodes are metres; multiply by 1000)",
        "node_ids": "row indices into the heart file nodes",
        "arrays": f"{npz.rsplit('/', 1)[-1]}: <ring>_ring (ring node ids, ordered loop), "
        "<ring>_beyond (heart node ids of all tissue beyond the ring)",
        "rules": RULES,
        "vessels": vessels,
    }
    with open(path_json, "w") as fh:
        json.dump(record, fh, indent=1)
    return npz
