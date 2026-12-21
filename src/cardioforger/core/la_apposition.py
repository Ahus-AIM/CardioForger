"""LA-aortic root apposition band (opt-in data version, ``+la-apposition-v1``).

Geometry (design = inflated state, mm):

1. Root outer surface: exterior faces of the aortic wall (largest material-40 component)
   that face free space or the band, without lumen/port/disk triangles. Each node casts a
   ray along its outward normal to the facing LA surface (material-33 faces towards free
   space or the band) within ``reach_mm``; ``G`` is the hit distance.
2. Wall sheet ``M``: the zone is every root node with a hit that touches the old band, plus
   (new band) every node below the sinotubular junction with a ``feather_mm`` smoothstep
   above it. Its new outer wall surface is the root surface lifted along the normal by
   ``min(G - target_mm, cap_mm)``; nodes of a cell of another material never lift (the
   sheet meets the wall there), the lift is limited by ``slope`` x the surface distance to
   the non-lifted nodes and lifts under ``snap_mm`` are dropped. Lifts are scaled down until
   the sheet keeps ``clear_mm`` from every other tissue surface and crosses no surface.
3. The old band (all material-41 cells) is removed and the gap is filled with TetGen
   (``-pYq``: the existing tissue surface and the sheet are kept unsplit, so the fill shares
   their nodes). Tetrahedra between the root surface and the sheet are wall (40, the root
   wall thickens outward); tetrahedra in free space that lie on a root-normal ray to the LA
   within ``gmax_mm`` (or an LA-normal ray to the root within ``gmax_la_mm``), hitting at
   most ``acos(cos_hit)`` off the normal, and below the junction plus feather or inside the
   old band, are band (41). Only band components touching the root and the LA are kept;
   fins (three free faces) are removed. Above the feather the transverse sinus stays free.
4. Non-design states of the new nodes: displacement interpolated from the nearest old nodes,
   then minimum-distortion relaxation (``pulmonary_trunk.relax_states``). Slivers of the new
   cells are removed by ``pulmonary_trunk.improve_new_cells`` (flips with the volume check)
   and, where that is not enough, by splitting an edge used only by new cells (kept when the
   worst new-cell quality rises); exposed new slivers without movable nodes are peeled and
   single-tetrahedron cavities enclosed by new cells are filled. Checks on the new cells:
   no minimum dihedral under 10 deg in any state, ``J`` against the unloaded state >= 0.6, no
   new cell or node inside an old cell, no closed cavity bounded by band cells.

References: kept cells keep the source references exactly; new cells are stress-free at the
design state (``root_continuity_prepare.match_references``). Material bases of new cells are
copied from the nearest old cell of the same material (both materials are isotropic).

TetGen (AGPL-3.0, optional ``prep-mesh`` extra) is used at preparation only, as in
``core.root_continuity_wall``.
"""

import json
import shutil
from pathlib import Path
from uuid import uuid4

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

from cardioforger.core.hashing import file_sha256

VERSION = "la-apposition-v1"
SUFFIX = "+" + VERSION
REPORT = "la-apposition.json"
WALL, BAND, LA = 40, 41, 33
LUMEN = 175
AORTIC_DISK = 173
# band (41) cells under 10 deg / band cells
ROOT8_BAND_SLIVER_RATE = 15 / 618
# LA nodes displaced at least this much (mm) define the displaced-region gap census
DISPLACED_MM = 0.5

OPTIONS = {
    "target_mm": 1.9,
    "cap_mm": 3.5,
    "feather_mm": 5.0,
    "reach_mm": 8.0,
    "slope": 5.0,
    "snap_mm": 0.5,
    "clear_mm": 1.2,
    "select_mm": 9.0,
    "gmax_mm": 8.0,
    "gmax_la_mm": 5.0,
    "cos_hit": 0.5,
    "old_band_margin_mm": 1.0,
    "quality": "1.5/12",
    "split_rounds": 40,
    # option C (user decision): the LA wall moves away from the root
    "wall_mm": 2.0,
    "push_margin_mm": -0.2,
    "push_feather_mm": 8.0,
    "push_slope": 1.0,
    "wall_reach_mm": 6.0,
    "push_depth_full_mm": 10.0,
    "push_depth_zero_mm": 14.0,
    "keep_feather_mm": 2.5,
    "fixed_feather_mm": 1.5,
    "push_rounds": 40,
    "push_smooth": 2,
    "follow_radius_mm": 15.0,
    "increments": 6,
    "keep_materials": (30, 31, 34, 35, 36, 37, 38, 39, 42, 60, 61),
    "contact_band_margin_mm": 0.8,
    "mid_gap_mm": 1.2,
}
LA_CAVITY = 133
EPICARDIUM = (160, 161)
# outward faces of a positively oriented tetrahedron
FACES = np.array([[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]])


# --------------------------------------------------------------------------- mesh helpers
def cell_faces(cells):
    return cells[:, FACES].reshape(-1, 3), np.repeat(np.arange(len(cells)), 4)


def face_neighbours(cells):
    """(faces, owner cell, neighbor cell or -1) of every cell face."""
    faces, owner = cell_faces(cells)
    key = np.sort(faces, 1)
    order = np.lexsort(key.T[::-1])
    ks = key[order]
    same = (ks[1:] == ks[:-1]).all(1)
    nb = -np.ones(len(faces), np.int64)
    i = np.flatnonzero(same)
    nb[order[i]] = owner[order[i + 1]]
    nb[order[i + 1]] = owner[order[i]]
    return faces, owner, nb


def triangle_normals(x, faces):
    n = np.cross(x[faces[:, 1]] - x[faces[:, 0]], x[faces[:, 2]] - x[faces[:, 0]])
    a = np.linalg.norm(n, axis=1)
    return n / np.maximum(a, 1e-30)[:, None], a / 2


def root_frame(x, cells, labels, triangles, surface_ids):
    """Aortic disk centroid, axis towards lumen 175, LA direction and side (unit vectors)."""
    disk = np.unique(triangles[surface_ids == AORTIC_DISK])
    centre = x[disk].mean(0)
    axis = np.linalg.svd(x[disk] - centre)[2][2]
    lumen = np.unique(triangles[surface_ids == LUMEN])
    if (x[lumen].mean(0) - centre) @ axis < 0:
        axis = -axis
    la = x[np.unique(cells[labels == LA])].mean(0) - centre
    post = la - (la @ axis) * axis
    post /= np.linalg.norm(post)
    return centre, axis, post, np.cross(axis, post)


def aortic_wall_cells(cells, labels, n):
    """Mask of the largest node-connected material-40 component (aortic root wall)."""
    wall = np.flatnonzero(labels == WALL)
    rows = np.repeat(np.arange(len(wall)), 4)
    a = sparse.csr_matrix((np.ones(len(rows)), (rows, cells[wall].ravel())), shape=(len(wall), n))
    _, lab = connected_components((a @ a.T) > 0)
    out = np.zeros(len(cells), bool)
    out[wall[lab == np.bincount(lab).argmax()]] = True
    return out


def raycast(points, directions, x, faces, t_max, facing=None):
    """First hit ``t`` in (1e-6, t_max] of each ray against ``faces`` and the face hit;
    ``facing``: face normals, only faces whose normal opposes the ray count."""
    a, b, c = x[faces[:, 0]], x[faces[:, 1]], x[faces[:, 2]]
    centre = (a + b + c) / 3
    radius = np.linalg.norm(np.stack([a, b, c], 1) - centre[:, None], axis=2).max()
    tree = cKDTree(centre)
    best = np.full(len(points), np.inf)
    which = -np.ones(len(points), np.int64)
    for i, (p, d) in enumerate(zip(points, directions, strict=True)):
        samples = p + np.linspace(0, t_max, int(t_max) + 2)[:, None] * d
        found = tree.query_ball_point(samples, radius + 1.0)
        ids = np.unique(np.concatenate([np.asarray(f, np.int64) for f in found]))
        if not len(ids):
            continue
        e1, e2 = b[ids] - a[ids], c[ids] - a[ids]
        pv = np.cross(d, e2)
        det = (e1 * pv).sum(1)
        ok = np.abs(det) > 1e-14
        inv = np.where(ok, 1 / np.where(ok, det, 1), 0)
        tv = p - a[ids]
        u = (tv * pv).sum(1) * inv
        qv = np.cross(tv, e1)
        v = (qv @ d) * inv
        t = (e2 * qv).sum(1) * inv
        hit = ok & (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9) & (t > 1e-6) & (t <= t_max)
        if facing is not None:
            hit &= (facing[ids] @ d) < 0
        if hit.any():
            j = np.argmin(np.where(hit, t, np.inf))
            best[i], which[i] = t[j], ids[j]
    return best, which


def nearest_on_faces(x, faces, points, radius):
    """Distance, closest point and face id of each point on ``faces`` (within ``radius``)."""
    a, b, c = x[faces[:, 0]], x[faces[:, 1]], x[faces[:, 2]]
    tree = cKDTree((a + b + c) / 3)
    size = np.linalg.norm(np.stack([a, b, c], 1) - ((a + b + c) / 3)[:, None], axis=2).max()
    dist = np.full(len(points), np.inf)
    closest = np.zeros((len(points), 3))
    face = -np.ones(len(points), np.int64)
    for i, ids in enumerate(tree.query_ball_point(points, radius + size)):
        if not ids:
            continue
        ids = np.asarray(ids)
        p = points[i]
        ab, ac = b[ids] - a[ids], c[ids] - a[ids]
        ap = p - a[ids]
        d00, d01, d11 = (ab * ab).sum(1), (ab * ac).sum(1), (ac * ac).sum(1)
        d20, d21 = (ap * ab).sum(1), (ap * ac).sum(1)
        den = np.maximum(d00 * d11 - d01 * d01, 1e-30)
        v = (d11 * d20 - d01 * d21) / den
        w = (d00 * d21 - d01 * d20) / den
        inside = (v >= 0) & (w >= 0) & (v + w <= 1)
        q_in = a[ids] + v[:, None] * ab + w[:, None] * ac

        def seg(s0, s1, p=p):
            e = s1 - s0
            t = np.clip(((p - s0) * e).sum(1) / np.maximum((e * e).sum(1), 1e-30), 0, 1)
            return s0 + t[:, None] * e

        cands = np.stack([q_in, seg(a[ids], b[ids]), seg(b[ids], c[ids]), seg(c[ids], a[ids])])
        dd = np.linalg.norm(cands - p, axis=2)
        dd[0, ~inside] = np.inf
        k = np.unravel_index(np.argmin(dd), dd.shape)
        dist[i], closest[i], face[i] = dd[k], cands[k], ids[k[1]]
    return dist, closest, face


def intersecting_pairs(x, faces, subject=None):
    """Triangle pairs that cross (an edge through the other's interior), sharing at most one
    vertex; candidate pairs from centroid distance up to the largest triangle span."""
    tri = x[faces]
    centre = tri.mean(1)
    radius = 2 * np.linalg.norm(tri - centre[:, None], axis=2).max() + 1e-6
    tree = cKDTree(centre)
    if subject is None:
        pairs = tree.query_pairs(radius, output_type="ndarray")
    else:
        s = np.flatnonzero(subject)
        found = tree.query_ball_point(centre[s], radius)
        pairs = np.array([(i, j) for i, near in zip(s, found, strict=True) for j in near if j != i])
        pairs = np.unique(np.sort(pairs.reshape(-1, 2), 1), axis=0)
    if not len(pairs):
        return pairs.reshape(-1, 2)
    shared = (faces[pairs[:, 0], :, None] == faces[pairs[:, 1], None, :]).any(2).sum(1)
    pairs = pairs[shared <= 1]

    def edge_hits(a_ids, b_ids):
        hit = np.zeros(len(a_ids), bool)
        b = tri[b_ids]
        n = np.cross(b[:, 1] - b[:, 0], b[:, 2] - b[:, 0])
        for k in range(3):
            p, q = tri[a_ids, k], tri[a_ids, (k + 1) % 3]
            on_p = (faces[a_ids, k][:, None] == faces[b_ids]).any(1)
            on_q = (faces[a_ids, (k + 1) % 3][:, None] == faces[b_ids]).any(1)
            dp = np.einsum("ij,ij->i", p - b[:, 0], n)
            dq = np.einsum("ij,ij->i", q - b[:, 0], n)
            cross = ((dp * dq) <= 0) & ~((np.abs(dp) < 1e-12) & (np.abs(dq) < 1e-12))
            with np.errstate(divide="ignore", invalid="ignore"):
                s = dp / (dp - dq)
            point = p + s[:, None] * (q - p)
            inside = np.ones(len(a_ids), bool)
            for j in range(3):
                e0, e1 = b[:, j], b[:, (j + 1) % 3]
                inside &= np.einsum("ij,ij->i", np.cross(e1 - e0, point - e0), n) >= -1e-9
            hit |= cross & inside & ~on_p & ~on_q
        return hit

    hit = edge_hits(pairs[:, 0], pairs[:, 1]) | edge_hits(pairs[:, 1], pairs[:, 0])
    return pairs[hit]


def folded_pairs(x, faces, degrees=3.0):
    """Edge-sharing triangle pairs folded onto each other (dihedral under ``degrees``)."""
    edges = {}
    for i, t in enumerate(faces):
        for a, b, c in ((t[0], t[1], t[2]), (t[1], t[2], t[0]), (t[2], t[0], t[1])):
            edges.setdefault((min(a, b), max(a, b)), []).append((i, c))
    out = []
    for (a, b), owners in edges.items():
        for k in range(len(owners)):
            for m in range(k + 1, len(owners)):
                (i, c), (j, d) = owners[k], owners[m]
                e = x[b] - x[a]
                e /= np.linalg.norm(e)
                u, v = x[c] - x[a], x[d] - x[a]
                u -= (u @ e) * e
                v -= (v @ e) * e
                cosine = u @ v / max(np.linalg.norm(u) * np.linalg.norm(v), 1e-30)
                if np.degrees(np.arccos(np.clip(cosine, -1, 1))) < degrees:
                    out.append((i, j))
    return np.array(out, np.int64).reshape(-1, 2)


def _smoothstep(s):
    s = np.clip(s, 0, 1)
    return s * s * (3 - 2 * s)


# --------------------------------------------------------------------------- geometry
def wall_sheet(x, cells, labels, triangles, surface_ids, stj_mm, options, log=print):
    """Step 2: the lifted outer wall surface. Returns a dict with the root faces, normals,
    lift per node (mm), the LA ray distances and a report."""
    from cardioforger.core.root_continuity import _face_keys

    o = options
    n = len(x)
    faces, owner, nb = face_neighbours(cells)
    nbl = np.where(nb >= 0, labels[np.maximum(nb, 0)], -1)
    centre, axis, _, _ = root_frame(x, cells, labels, triangles, surface_ids)
    height = (x - centre) @ axis
    aortic = aortic_wall_cells(cells, labels, n)
    surface = np.isin(_face_keys(faces, n), _face_keys(triangles, n))
    root = aortic[owner] & np.isin(nbl, [BAND, -1]) & ~surface
    rf = faces[root]
    rn, ra = triangle_normals(x, rf)
    normal = np.zeros((n, 3))
    np.add.at(normal, rf.ravel(), np.repeat(rn * ra[:, None], 3, 0))
    nodes = np.unique(rf)
    normal[nodes] /= np.linalg.norm(normal[nodes], axis=1)[:, None]
    other = np.zeros(n, bool)
    np.logical_or.at(other, cells[~np.isin(labels, [WALL, BAND])].ravel(), True)
    on_surface = np.zeros(n, bool)
    on_surface[triangles.ravel()] = True
    band_node = np.zeros(n, bool)
    band_node[faces[root & (nbl == BAND)].ravel()] = True
    la_faces = faces[(labels[owner] == LA) & np.isin(nbl, [BAND, -1])]
    la_normals, _ = triangle_normals(x, la_faces)
    g, _ = raycast(x[nodes], normal[nodes], x, la_faces, o["reach_mm"], la_normals)
    others = ((nb < 0) | (nbl == BAND)) & ~aortic[owner] & ~np.isin(labels[owner], [LA, BAND])
    other_faces = faces[others]
    go, _ = raycast(
        x[nodes], normal[nodes], x, other_faces, o["reach_mm"], triangle_normals(x, other_faces)[0]
    )
    G = np.full(n, np.inf)
    G[nodes] = g
    GO = np.full(n, np.inf)
    GO[nodes] = go
    zone = np.zeros(n, bool)
    zone[nodes] = np.isfinite(g) & (band_node[nodes] | (height[nodes] < stj_mm + o["feather_mm"]))
    lift = np.where(zone & ~other & ~on_surface, np.clip(G - o["target_mm"], 0, o["cap_mm"]), 0.0)
    fade = _smoothstep((stj_mm + o["feather_mm"] - height) / o["feather_mm"])
    lift = np.where(band_node | (height <= stj_mm), lift, lift * fade)
    lift = np.minimum(lift, np.maximum(0, GO - 1.0))
    # taper: lift <= slope x surface distance to the non-lifted nodes; snap small lifts
    edges = np.unique(
        np.sort(np.concatenate([rf[:, [0, 1]], rf[:, [1, 2]], rf[:, [2, 0]]]), 1), axis=0
    )
    local = -np.ones(n, np.int64)
    local[nodes] = np.arange(len(nodes))
    length = np.linalg.norm(x[edges[:, 0]] - x[edges[:, 1]], axis=1)
    graph = sparse.csr_matrix(
        (
            np.r_[length, length],
            (
                np.r_[local[edges[:, 0]], local[edges[:, 1]]],
                np.r_[local[edges[:, 1]], local[edges[:, 0]]],
            ),
        ),
        shape=(len(nodes),) * 2,
    )
    for _ in range(6):
        zero = np.flatnonzero(lift[nodes] <= 0)
        distance = dijkstra(graph, indices=zero, min_only=True)
        updated = np.minimum(lift[nodes], o["slope"] * distance)
        updated[updated < o["snap_mm"]] = 0
        if np.allclose(updated, lift[nodes]):
            break
        lift[nodes] = updated
    # clearance to every other tissue surface and no crossing of any surface
    keep = labels != BAND
    kf, ko, knb = face_neighbours(cells[keep])
    skin = kf[knb < 0]
    skin_owner = np.flatnonzero(keep)[ko[knb < 0]]
    nonroot = skin[~aortic[skin_owner]]
    rounds = []
    for _ in range(40):
        lifted = np.flatnonzero(lift > 0)
        sheet = x[lifted] + lift[lifted, None] * normal[lifted]
        dist, _, _ = nearest_on_faces(x, nonroot, sheet, o["target_mm"] + 4)
        bad = set(lifted[dist < o["clear_mm"]].tolist())
        new_id = -np.ones(n, np.int64)
        new_id[lifted] = n + np.arange(len(lifted))
        m_tri = rf[(lift[rf] > 0).any(1)]
        m_tri = np.where(new_id[m_tri] >= 0, new_id[m_tri], m_tri)
        xx = np.vstack([x, sheet])
        allf = np.vstack([nonroot, rf, m_tri])
        subject = np.r_[np.zeros(len(nonroot) + len(rf), bool), np.ones(len(m_tri), bool)]
        for pair in intersecting_pairs(xx, allf, subject):
            for f in allf[pair]:
                bad.update(int(lifted[v - n]) for v in f if v >= n)
        rounds.append({"lifted": len(lifted), "reduced": len(bad)})
        if not bad:
            break
        bad = np.array(sorted(bad))
        lift[bad] *= 0.75
        lift[lift < o["snap_mm"]] = 0
    else:
        raise RuntimeError("The wall sheet keeps crossing a tissue surface")
    lifted = np.flatnonzero(lift > 0)
    report = {
        "root_outer_faces": int(root.sum()),
        "zone_nodes": int(zone.sum()),
        "lifted_nodes": len(lifted),
        "lift_mm": {
            "p50": float(np.median(lift[lifted])) if len(lifted) else 0.0,
            "p90": float(np.percentile(lift[lifted], 90)) if len(lifted) else 0.0,
            "max": float(lift.max()),
        },
        "clearance_rounds": rounds,
    }
    log({"wall_sheet": report})
    return {
        "root_faces": rf,
        "normal": normal,
        "gap": G,
        "lift": lift,
        "zone": zone,
        "height": height,
        "frame": (centre, axis),
        "aortic": aortic,
        "report": report,
    }


def _tetgen():
    from cardioforger.core.root_continuity_wall import _tetgen as load

    return load()


def fill_band(x, cells, labels, sheet, stj_mm, options, *, old_band, contact_faces, log=print):
    """Step 3: TetGen fill of the gap with the sheet as an internal facet; classification
    into wall (40, under the sheet) and band (41). Returns new node coordinates (mm, design),
    new cells (global ids: old nodes keep theirs, sheet and Steiner nodes follow ``len(x)``),
    their labels and a report."""
    from cardioforger.core import root_continuity as rc

    o = options
    n = len(x)
    lift, normal, rf = sheet["lift"], sheet["normal"], sheet["root_faces"]
    centre, axis = sheet["frame"]
    lifted = np.flatnonzero(lift > 0)
    new_id = -np.ones(n, np.int64)
    new_id[lifted] = n + np.arange(len(lifted))
    m_tri = rf[(lift[rf] > 0).any(1)]
    m_tri = np.where(new_id[m_tri] >= 0, new_id[m_tri], m_tri)
    xa = np.vstack([x, x[lifted] + lift[lifted, None] * normal[lifted]])
    keep = labels != BAND
    kept = cells[keep]
    kf, ko, knb = face_neighbours(kept)
    skin = kf[knb < 0]
    skin_owner = np.flatnonzero(keep)[ko[knb < 0]]
    zone_points = np.vstack([x[sheet["zone"]], xa[n:]])
    near = cKDTree(zone_points).query(xa[skin].mean(1), distance_upper_bound=o["select_mm"])[0]
    selected = skin[near < o["select_mm"]]
    clash = np.zeros(len(selected), bool)
    clash[intersecting_pairs(xa, selected).ravel()] = True
    clash[folded_pairs(xa, selected).ravel()] = True
    plc_skin = selected[~clash]
    facets = np.vstack([plc_skin, m_tri])
    used = np.unique(facets)
    lo, hi = xa[used].min(0) - 3, xa[used].max(0) + 3
    box = np.array(
        [[a, b, c] for a in (lo[0], hi[0]) for b in (lo[1], hi[1]) for c in (lo[2], hi[2])]
    )
    quads = np.array(
        [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]]
    )
    box_tri = np.vstack([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    # mid-gap points: a vertex halfway across every gap wider than ``mid_gap_mm`` (TetGen keeps
    # the boundary unsplit, so without them a 2 mm gap meshes into slivers)
    zone_nodes = np.flatnonzero(sheet["zone"] & np.isfinite(sheet["gap"]))
    top = x[zone_nodes] + (lift[zone_nodes])[:, None] * normal[zone_nodes]
    width = sheet["gap"][zone_nodes] - lift[zone_nodes]
    mids = top + 0.5 * width[:, None] * normal[zone_nodes]
    mids = mids[width > o["mid_gap_mm"]]
    if len(mids):
        clearance, _, _ = nearest_on_faces(xa, facets, mids, 3.0)
        mids = mids[clearance > 0.4 * o["mid_gap_mm"]]
        mids = mids[~rc.inside_cells(mids * 1e-3, x * 1e-3, kept)]
    points = np.vstack([xa[used], box, mids])
    local = -np.ones(len(xa), np.int64)
    local[used] = np.arange(len(used))
    plc_faces = np.vstack([local[facets], box_tri + len(used)])
    tetgen = _tetgen()
    generator = tetgen.TetGen(points, plc_faces.astype(np.int32))
    nodes, tets, *_ = generator.tetrahedralize(switches=f"pYq{o['quality']}Q")
    nodes, tets = np.asarray(nodes, float), np.asarray(tets, np.int64)
    if not np.allclose(nodes[: len(points)], points):
        raise RuntimeError("TetGen did not keep the input points in order")
    gid = np.full(len(nodes), -1)
    gid[: len(used)] = used
    first_new = len(used) + len(box)
    gid[first_new:] = len(xa) + np.arange(len(nodes) - first_new)
    xn = np.vstack([xa, nodes[first_new:]])
    tg = gid[tets]
    nt = len(tg)
    in_box = (tg < 0).any(1)
    centroid = xn[np.maximum(tg, 0)].mean(1)
    big = len(xn) + 10

    def keys(f):
        k = np.sort(f, 1).astype(np.int64)
        return (k[:, 0] * big + k[:, 1]) * big + k[:, 2]

    constraint = set(keys(facets).tolist())
    tf = tg[:, FACES].reshape(-1, 3)
    tcell = np.repeat(np.arange(nt), 4)
    valid = (tf >= 0).all(1)
    tk = np.where(valid, keys(np.maximum(tf, 0)), -1)
    is_constraint = np.array([k in constraint for k in tk.tolist()])
    order = np.argsort(tk, kind="stable")
    ks = tk[order]
    same = (ks[1:] == ks[:-1]) & (ks[1:] >= 0)
    adjacent = -np.ones(len(tf), np.int64)
    i = np.flatnonzero(same)
    adjacent[order[i]] = tcell[order[i + 1]]
    adjacent[order[i + 1]] = tcell[order[i]]

    def flood(seed, allowed):
        label = np.zeros(nt, bool)
        label[seed] = True
        front = np.flatnonzero(label)
        while len(front):
            fa = (front[:, None] * 4 + np.arange(4)).ravel()
            nxt = adjacent[fa]
            nxt = np.unique(nxt[(nxt >= 0) & ~is_constraint[fa]])
            nxt = nxt[allowed[nxt] & ~label[nxt]]
            label[nxt] = True
            front = nxt
        return label

    sheet_key = dict(zip(keys(m_tri).tolist(), range(len(m_tri)), strict=True))
    sheet_normal, _ = triangle_normals(xa, m_tri)
    seeds = []
    for j in np.flatnonzero(is_constraint):
        q = sheet_key.get(int(tk[j]))
        if q is not None and (centroid[tcell[j]] - xa[m_tri[q]].mean(0)) @ sheet_normal[q] < 0:
            seeds.append(tcell[j])
    lens = flood(np.unique(np.asarray(seeds, np.int64)), ~in_box) if seeds else np.zeros(nt, bool)
    inside = rc.inside_cells(centroid * 1e-3, x * 1e-3, kept)
    candidate = ~in_box & ~lens & ~inside
    ci = np.flatnonzero(candidate)
    la_skin = skin[labels[skin_owner] == LA]
    root_skin = np.vstack([rf, m_tri])

    def sweep(source, target, pts, limit):
        dist, closest, face = nearest_on_faces(xn, source, pts, limit + 1)
        nrm, _ = triangle_normals(xn, source[np.maximum(face, 0)])
        t = ((pts - closest) * nrm).sum(1)
        hit_t = np.full(len(pts), np.inf)
        idx = np.flatnonzero((face >= 0) & (t > -1e-6))
        if len(idx):
            tn, _ = triangle_normals(xn, target)
            g, which = raycast(closest[idx] + 1e-4 * nrm[idx], nrm[idx], xn, target, limit, tn)
            cosine = np.where(which >= 0, (tn[np.maximum(which, 0)] * nrm[idx]).sum(1), 0)
            g[cosine > -o["cos_hit"]] = np.inf
            hit_t[idx] = g
        return np.isfinite(hit_t) & (t > -1e-6) & (dist < hit_t)

    swept = np.zeros(nt, bool)
    swept[ci] = sweep(root_skin, la_skin, centroid[ci], o["gmax_mm"]) | sweep(
        la_skin, root_skin, centroid[ci], o["gmax_la_mm"]
    )
    in_old = np.zeros(nt, bool)
    in_old[ci] = rc.inside_cells(centroid[ci] * 1e-3, x * 1e-3, old_band)
    of, _, onb = face_neighbours(old_band)
    near_old = np.full(nt, np.inf)
    near_old[ci] = nearest_on_faces(x, of[onb < 0], centroid[ci], o["old_band_margin_mm"] + 1)[0]
    near_contact = np.full(nt, np.inf)
    if len(contact_faces):
        limit = o["wall_mm"] + o["target_mm"] + o["contact_band_margin_mm"]
        near_contact[ci] = nearest_on_faces(x, contact_faces, centroid[ci], limit + 1)[0]
    height = (centroid - centre) @ axis
    band = candidate & (swept | in_old)
    band &= (
        (height <= stj_mm + o["feather_mm"])
        | in_old
        | (near_old <= o["old_band_margin_mm"])
        | (near_contact <= o["target_mm"] + o["contact_band_margin_mm"])
    )
    fins = 0
    for _ in range(10):
        members = np.flatnonzero(band)
        fa = (members[:, None] * 4 + np.arange(4)).ravel()
        nxt = adjacent[fa]
        exposed = ~is_constraint[fa] & ((nxt < 0) | ~band[np.maximum(nxt, 0)])
        drop = members[exposed.reshape(-1, 4).sum(1) >= 3]
        if not len(drop):
            break
        band[drop] = False
        fins += len(drop)
    la_keys, root_keys = set(keys(la_skin).tolist()), set(keys(root_skin).tolist())
    component = -np.ones(nt, np.int64)
    count = 0
    for seed in np.flatnonzero(band):
        if component[seed] < 0:
            component[flood(np.array([seed]), band)] = count
            count += 1
    kept_components = []
    for k in range(count):
        ids = np.flatnonzero(component == k)
        fk = tk[(ids[:, None] * 4 + np.arange(4)).ravel()].tolist()
        if any(v in la_keys for v in fk) and any(v in root_keys for v in fk):
            kept_components.append(k)
    band = np.isin(component, kept_components)
    # a Steiner vertex inside old tissue (where a crossing source face was left out of the
    # PLC) disqualifies its tetrahedra
    steiner = np.arange(len(xa), len(xn))
    inside_old = np.zeros(len(xn), bool)
    if len(steiner):
        inside_old[steiner] = rc.inside_cells(xn[steiner] * 1e-3, x * 1e-3, kept)
    tainted = inside_old[np.maximum(tg, 0)].any(1) & ~in_box
    lens &= ~tainted
    band &= ~tainted
    new_cells = np.vstack([tg[lens], tg[band]])
    new_labels = np.r_[np.full(int(lens.sum()), WALL), np.full(int(band.sum()), BAND)]
    report = {
        "old_band_cells_removed": len(old_band),
        "former_contact_faces": len(contact_faces),
        "plc": {
            "skin_faces": len(plc_skin),
            "sheet_faces": len(m_tri),
            "pre_existing_crossing_or_folded_faces_left_out": int(clash.sum()),
        },
        "tetgen": {
            "switches": f"pYq{o['quality']}Q",
            "nodes": len(nodes),
            "tets": nt,
            "mid_gap_points": len(mids),
        },
        "wall_cells": int(lens.sum()),
        "band_cells": int(band.sum()),
        "band_components": {"found": count, "kept": len(kept_components)},
        "fins_removed": fins,
        "tets_with_a_vertex_in_old_tissue_dropped": int(tainted.sum()),
    }
    log({"fill_band": report})
    return {"x": xn, "cells": new_cells, "labels": new_labels, "report": report}


def _quality_summary(mesh, select):
    from cardioforger.core import root_continuity as rc
    from cardioforger.diagnostics.mesh_quality import tet_quality

    cells = mesh["cells"][select]
    reference = rc.signed_volumes(mesh["states"]["unloaded"], cells)
    out = {"cells": len(cells)}
    for name, y in mesh["states"].items():
        dihedral = tet_quality(y[cells])["min_dihedral_deg"]
        row = {
            "lt_10deg": int((dihedral < 10).sum()),
            "min_dihedral_deg": float(dihedral.min()),
            "inverted": int((rc.signed_volumes(y, cells) <= 0).sum()),
        }
        if name != "unloaded":
            J = rc.signed_volumes(y, cells) / reference
            row["J_vs_unloaded_min"] = float(J.min())
            row["J_lt_0p6"] = int((J < 0.6).sum())
        out[name] = row
    return out


def _worst_dihedral(mesh, cells):
    from cardioforger.diagnostics.mesh_quality import tet_quality

    worst = np.full(len(cells), 180.0)
    for y in mesh["states"].values():
        worst = np.minimum(worst, tet_quality(y[cells])["min_dihedral_deg"])
    return worst


def _overlap(mesh, new):
    from cardioforger.core import root_continuity as rc

    out = {}
    for name, y in mesh["states"].items():
        old = mesh["cells"][~new]
        nodes = np.unique(mesh["cells"][new])
        nodes = nodes[nodes >= mesh["n_old"]]
        out[name] = {
            "new_cell_centroids_in_old_cells": int(
                rc.inside_cells(y[mesh["cells"][new]].mean(1), y, old).sum()
            ),
            "new_nodes_in_old_cells": int(rc.inside_cells(y[nodes], y, old).sum()),
        }
    return out


def face_components(cells):
    """Face-connected components of the cells: (count, component id per cell). A cell group that
    meets the rest of the mesh only at a vertex or an edge is a component of its own. Every pair of
    cells that share a face is connected, also at the few faces shared by three cells that the mesh
    inherits from its earlier build (``face_neighbours`` pairs only two)."""
    faces, owner = cell_faces(cells)
    key = np.sort(faces, 1)
    order = np.lexsort(key.T[::-1])
    same = (key[order][1:] == key[order][:-1]).all(1)
    a, b = owner[order][:-1][same], owner[order][1:][same]
    graph = sparse.coo_matrix((np.ones(len(a)), (a, b)), shape=(len(cells), len(cells)))
    return connected_components(graph, directed=False)


def drop_hinged_cells(mesh, new, n_source, log=print):
    """Remove the cells that are not face-connected to the main body (the largest face component):
    wall/band cells left hanging on one node or one edge after the separation and the band fill.
    Such a group has rigid-body modes the stiffness does not resist (zero-energy rotations about the
    hinge), which the mechanics' Krylov solver pays for in every linear solve; the resulting mesh is
    one face-connected body. Only wall and band cells whose nodes off the main body are copies or
    new nodes (ids >= ``n_source``) are removed, so no source node is orphaned. Returns mesh, new
    mask and the report."""
    from cardioforger.core import root_continuity as rc

    count, comp = face_components(mesh["cells"])
    if count == 1:
        return mesh, new, {"groups": 0, "cells_removed": 0}
    sizes = np.bincount(comp)
    main = int(np.argmax(sizes))
    on_main = np.zeros(len(mesh["markers"]), bool)
    on_main[mesh["cells"][comp == main].ravel()] = True
    drop = comp != main
    groups = []
    for q in np.flatnonzero(np.arange(count) != main):
        ids = np.flatnonzero(comp == q)
        nodes = np.unique(mesh["cells"][ids])
        private = nodes[~on_main[nodes]]
        labels = np.unique(mesh["labels"][ids])
        if not np.isin(labels, [WALL, BAND]).all() or (private < n_source).any():
            raise RuntimeError(
                f"A hinged cell group ({ids.tolist()}, materials {labels.tolist()}) holds "
                "source nodes or other tissue; it cannot be removed"
            )
        groups.append(
            {
                "cells": len(ids),
                "new_cells": int(new[ids].sum()),
                "materials": labels.tolist(),
                "hinge_nodes": int(len(nodes) - len(private)),
                "volume_mm3": float(
                    np.abs(
                        rc.signed_volumes(mesh["states"]["inflated"] * 1e3, mesh["cells"][ids])
                    ).sum()
                ),
            }
        )
    keep = ~drop
    out = dict(mesh)
    for key in ("cells", "labels", "bases", "cell_map"):
        out[key] = mesh[key][keep]
    report = {"groups": len(groups), "cells_removed": int(drop.sum()), "removed": groups}
    log({"hinged_cells_removed": report})
    return out, new[keep], report


def band_cavities(x, cells, labels, max_area_mm2=60.0):
    """Small closed boundary components of the mesh (mm) whose faces include band cells."""
    faces, owner, nb = face_neighbours(cells)
    b = np.flatnonzero(nb < 0)
    bf = faces[b]
    e = np.sort(np.concatenate([bf[:, [0, 1]], bf[:, [1, 2]], bf[:, [2, 0]]]), 1)
    fi = np.tile(np.arange(len(bf)), 3)
    key = e[:, 0] * len(x) + e[:, 1]
    order = np.argsort(key, kind="stable")
    same = key[order][1:] == key[order][:-1]
    rows, cols = fi[order][:-1][same], fi[order][1:][same]
    graph = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(bf), len(bf)))
    k, lab = connected_components(graph, directed=False)
    _, area = triangle_normals(x, bf)
    total = np.bincount(lab, area, minlength=k)
    out = []
    for j in np.flatnonzero(total < max_area_mm2):
        s = lab == j
        materials = sorted(set(labels[owner[b[s]]].tolist()))
        if BAND not in materials:
            continue
        p = x[bf[s]]
        out.append(
            {
                "faces": int(s.sum()),
                "area_mm2": float(area[s].sum()),
                "volume_mm3": float(
                    -np.einsum("ij,ij->i", p[:, 0], np.cross(p[:, 1], p[:, 2])).sum() / 6
                ),
                "owner_materials": materials,
                "nodes": np.unique(bf[s]).tolist(),
            }
        )
    return out


def _fill_cavity(mesh, cavity):
    """Tetrahedra of a closed cavity from its own boundary nodes (TetGen ``-pY`` without
    Steiner points); None when it needs Steiner points or a tetrahedron is under 10 deg."""
    nodes = np.asarray(cavity["nodes"])
    faces, _, nb = face_neighbours(mesh["cells"])
    bf = faces[nb < 0]
    bf = bf[np.isin(bf, nodes).all(1)]
    x = mesh["states"]["inflated"] * 1e3
    local = {int(v): i for i, v in enumerate(nodes)}
    try:
        generator = _tetgen().TetGen(x[nodes], np.vectorize(local.get)(bf).astype(np.int32))
        pts, tets, *_ = generator.tetrahedralize(switches="pYQ")
    except RuntimeError:
        return None
    if len(pts) != len(nodes) or not len(tets):
        return None
    tets = nodes[np.asarray(tets, np.int64)]
    y = mesh["states"]["inflated"][tets]
    flip = (
        np.einsum("ij,ij->i", np.cross(y[:, 1] - y[:, 0], y[:, 2] - y[:, 0]), y[:, 3] - y[:, 0]) < 0
    )
    tets[flip] = tets[flip][:, [0, 2, 1, 3]]
    if _worst_dihedral(mesh, tets).min() < 10:
        return None
    return tets


def _improve_local(mesh, new, free, options):
    """``pulmonary_trunk.improve_new_cells`` on the new cells and the old cells sharing a
    node with them (only new nodes move and only new cells change, so the rest of the mesh
    is untouched); returns the mesh with the cells replaced and the new-cell mask."""
    from cardioforger.core import pulmonary_trunk as pt

    cells = mesh["cells"]
    nodes = np.zeros(len(mesh["markers"]), bool)
    nodes[cells[new].ravel()] = True
    local = new | nodes[cells].any(1)
    ids = np.flatnonzero(local)
    tri = mesh["triangles"]
    keep_tri = nodes[tri].all(1)
    sub = {
        "states": mesh["states"],
        "cells": cells[ids],
        "labels": mesh["labels"][ids],
        "bases": mesh["bases"][ids],
        "cell_map": np.arange(len(ids)),
        "triangles": tri[keep_tri],
        "surface_ids": mesh["surface_ids"][keep_tri],
        "markers": mesh["markers"],
    }
    out, parent, _ = pt.improve_new_cells(
        sub, new[ids], free, target_cells=new[ids], options=options, log=lambda *a, **k: None
    )
    if len(out["triangles"]) != int(keep_tri.sum()):
        raise RuntimeError("The local quality pass changed a surface triangle")
    rest = np.flatnonzero(~local)
    result = dict(mesh)
    result["states"] = out["states"]
    result["cells"] = np.vstack([cells[rest], out["cells"]])
    result["labels"] = np.r_[mesh["labels"][rest], out["labels"]]
    result["bases"] = np.concatenate([mesh["bases"][rest], out["bases"]])
    result["cell_map"] = np.r_[mesh["cell_map"][rest], mesh["cell_map"][ids][parent]]
    return result, np.r_[new[rest], new[ids][parent]]


def improve(mesh, new, options, log=print):
    """Step 4 quality pass on the new cells (only new nodes move). Returns mesh, new mask,
    report."""
    import copy

    from cardioforger.core import pulmonary_trunk as pt
    from cardioforger.core import root_continuity_wall as rw

    quiet = lambda *a, **k: None  # noqa: E731
    report = {}
    keep, report["nonmanifold"] = rw.repair_nonmanifold(
        mesh["states"]["inflated"], mesh["cells"], new
    )
    for key in ("cells", "labels", "bases", "cell_map"):
        mesh[key] = mesh[key][keep]
    new = new[keep]
    free = np.zeros(len(mesh["markers"]), bool)
    free[mesh["n_old"] :] = True
    report["before"] = _quality_summary(mesh, new)
    states, _ = pt.relax_states(mesh, free, log=quiet)
    mesh["states"] = states
    flips = {"flip_volume_check": True, "threshold_deg": 12.0, "rounds": 20}
    for _ in range(3):
        mesh, new = _improve_local(mesh, new, free, flips)
        mesh["states"], _ = pt.relax_states(mesh, free, log=quiet)
    # peel exposed new slivers without a movable node
    peeled = 0
    for _ in range(5):
        _, _, nb = face_neighbours(mesh["cells"])
        exposed = (nb < 0).reshape(-1, 4).sum(1)
        worst = np.full(len(mesh["cells"]), 180.0)
        worst[new] = _worst_dihedral(mesh, mesh["cells"][new])
        movable = (mesh["cells"] >= mesh["n_old"]).any(1)
        drop = new & (worst < 10) & (exposed >= 1) & ~movable
        if not drop.any():
            break
        for key in ("cells", "labels", "bases", "cell_map"):
            mesh[key] = mesh[key][~drop]
        new = new[~drop]
        peeled += int(drop.sum())
    report["peeled"] = peeled

    def split(mesh, new, free, a, b):
        mesh = copy.deepcopy(mesh)
        nid = len(mesh["markers"])
        on = np.flatnonzero((mesh["cells"] == a).any(1) & (mesh["cells"] == b).any(1))
        for s in mesh["states"]:
            y = mesh["states"][s]
            mesh["states"][s] = np.vstack([y, 0.5 * (y[a] + y[b])])
        mesh["markers"] = np.r_[mesh["markers"], 0]
        mask = np.ones(len(mesh["cells"]), bool)
        mask[on] = False
        add = []
        for c in on:
            t1, t2 = mesh["cells"][c].copy(), mesh["cells"][c].copy()
            t1[t1 == b] = nid
            t2[t2 == a] = nid
            add += [t1, t2]
        twice = np.repeat(on, 2)
        for key in ("labels", "bases", "cell_map"):
            mesh[key] = np.concatenate([mesh[key][mask], mesh[key][twice]])
        mesh["cells"] = np.vstack([mesh["cells"][mask], np.array(add)])
        new = np.r_[new[mask], np.ones(len(add), bool)]
        free = np.r_[free, True]
        mesh["states"], _ = pt.relax_states(mesh, free, log=quiet)
        options6 = {**flips, "rounds": 6}
        mesh, new = _improve_local(mesh, new, free, options6)
        mesh["states"], _ = pt.relax_states(mesh, free, log=quiet)
        return mesh, new, free

    splits, tried = 0, set()
    for _ in range(options["split_rounds"]):
        worst = _worst_dihedral(mesh, mesh["cells"][new])
        ids = np.flatnonzero(new)
        if (worst >= 10).all():
            break
        score = (int((worst < 10).sum()), -float(worst.min()))
        progress = False
        for c in ids[worst < 10][np.argsort(worst[worst < 10], kind="stable")]:
            tet = mesh["cells"][c]
            y = mesh["states"]["inflated"]
            edges = sorted(
                (
                    (np.linalg.norm(y[tet[i]] - y[tet[j]]), int(tet[i]), int(tet[j]))
                    for i in range(4)
                    for j in range(i + 1, 4)
                ),
                reverse=True,
            )
            for _, a, b in edges:
                if (a, b) in tried:
                    continue
                tried.add((a, b))
                on = (mesh["cells"] == a).any(1) & (mesh["cells"] == b).any(1)
                if not new[on].all():
                    continue
                m2, n2, f2 = split(mesh, new, free, a, b)
                w2 = _worst_dihedral(m2, m2["cells"][n2])
                clean = all(
                    v["new_cell_centroids_in_old_cells"] == 0
                    for k, v in _overlap(m2, n2).items()
                    if k != "unloaded"
                )
                if clean and (int((w2 < 10).sum()), -float(w2.min())) < score:
                    mesh, new, free, progress = m2, n2, f2, True
                    splits += 1
                    break
            if progress:
                break
        if not progress:
            break
    report["edge_splits"] = splits
    # single-tetrahedron cavities enclosed by new cells
    filled = []
    for cavity in band_cavities(mesh["states"]["inflated"] * 1e3, mesh["cells"], mesh["labels"]):
        tets = _fill_cavity(mesh, cavity)
        if tets is None:
            continue
        mesh["cells"] = np.vstack([mesh["cells"], tets])
        mesh["labels"] = np.r_[mesh["labels"], np.full(len(tets), BAND)]
        band_basis = mesh["bases"][mesh["labels"][: -len(tets)] == BAND][-1:]
        mesh["bases"] = np.concatenate([mesh["bases"], np.repeat(band_basis, len(tets), 0)])
        mesh["cell_map"] = np.r_[mesh["cell_map"], -np.ones(len(tets), np.int64)]
        new = np.r_[new, np.ones(len(tets), bool)]
        filled.append(
            {"faces": cavity["faces"], "volume_mm3": cavity["volume_mm3"], "tets": len(tets)}
        )
    report["cavities_filled"] = filled
    mesh, new, report["remesh"] = remesh_bad(mesh, new, options, log=log)
    report["after"] = _quality_summary(mesh, new)
    report["overlap"] = _overlap(mesh, new)
    log({"improve": {k: report[k] for k in ("after", "overlap", "edge_splits", "peeled")}})
    return mesh, new, report


def _cell_scores(mesh, cells):
    """Per cell: worst dihedral over the states and min J against the unloaded state (-1
    when inverted in any state)."""
    from cardioforger.core import root_continuity as rc

    worst = _worst_dihedral(mesh, cells)
    reference = rc.signed_volumes(mesh["states"]["unloaded"], cells)
    J = np.where(reference > 0, np.inf, -1.0)
    for name, y in mesh["states"].items():
        v = rc.signed_volumes(y, cells)
        if name != "unloaded":
            J = np.minimum(
                J, np.where(reference > 0, v / np.where(reference > 0, reference, 1), -1.0)
            )
        J = np.where(v <= 0, -1.0, J)
    return worst, J


def _bad_new_cells(mesh, new):
    """New cells under 10 deg in any state, with J < 0.6 against the unloaded state, or
    inverted in any state."""
    ids = np.flatnonzero(new)
    worst, J = _cell_scores(mesh, mesh["cells"][ids])
    return ids[(worst < 10) | (J < 0.6)]


def _overlap_nodes(mesh, new):
    """New nodes (index >= n_old) inside an old cell in any state."""
    from cardioforger.core import root_continuity as rc

    nodes = np.unique(mesh["cells"][new])
    nodes = nodes[nodes >= mesh["n_old"]]
    old = mesh["cells"][~new]
    hit = np.zeros(len(nodes), bool)
    for y in mesh["states"].values():
        hit |= rc.inside_cells(y[nodes], y, old)
    return nodes[hit]


def _remesh_hole(mesh, region, cavity_faces, switches):
    """Tetrahedra (and Steiner points in every state) refilling the closed hole made of the
    ``region`` cells and the cavity faces with the hole boundary kept (interior nodes of
    the region are dropped); None when TetGen fails."""
    faces, _ = cell_faces(mesh["cells"][region])
    every = np.vstack([faces, cavity_faces]) if len(cavity_faces) else faces
    key = np.sort(every, 1)
    _, first, count = np.unique(key, axis=0, return_index=True, return_counts=True)
    if (count > 2).any():
        return None
    boundary = every[first[count == 1]]
    if not len(boundary):
        return None
    nodes = np.unique(boundary)
    x = mesh["states"]["inflated"] * 1e3
    local = np.full(len(x), -1)
    local[nodes] = np.arange(len(nodes))
    try:
        generator = _tetgen().TetGen(x[nodes], local[boundary].astype(np.int32))
        pts, tets, *_ = generator.tetrahedralize(switches=switches)
    except RuntimeError:
        return None
    pts, tets = np.asarray(pts, float), np.asarray(tets, np.int64)
    if (
        not len(tets)
        or len(pts) < len(nodes)
        or not np.allclose(pts[: len(nodes)], x[nodes], atol=1e-9)
    ):
        return None
    steiner = pts[len(nodes) :]
    tets = np.r_[nodes, len(x) + np.arange(len(steiner))][tets]
    extra = {}
    for name, y in mesh["states"].items():
        extra[name] = np.zeros((0, 3))
        if len(steiner):
            d = np.linalg.norm(steiner[:, None] - x[nodes][None], axis=2)
            w = 1 / np.maximum(d, 1e-6) ** 2
            w /= w.sum(1, keepdims=True)
            extra[name] = steiner * 1e-3 + w @ (y[nodes] - mesh["states"]["inflated"][nodes])
    y = np.vstack([mesh["states"]["inflated"], extra["inflated"]])
    v = np.einsum(
        "ij,ij->i",
        np.cross(y[tets[:, 1]] - y[tets[:, 0]], y[tets[:, 2]] - y[tets[:, 0]]),
        y[tets[:, 3]] - y[tets[:, 0]],
    )
    tets[v < 0] = tets[v < 0][:, [0, 2, 1, 3]]
    return tets, extra


def _star(mesh, seeds_nodes, movable, ring):
    region = np.isin(mesh["cells"], seeds_nodes).any(1) & movable
    for _ in range(ring - 1):
        region |= np.isin(mesh["cells"], np.unique(mesh["cells"][region])).any(1) & movable
    return np.flatnonzero(region)


def _apply_hole(mesh, new, region, tets, extra):
    keep = np.ones(len(mesh["cells"]), bool)
    keep[region] = False
    for key in mesh["states"]:
        mesh["states"][key] = np.vstack([mesh["states"][key], extra[key]])
    mesh["markers"] = np.r_[
        mesh["markers"], np.zeros(len(extra["inflated"]), mesh["markers"].dtype)
    ]
    basis = mesh["bases"][mesh["labels"] == BAND][-1:]
    mesh["cells"] = np.vstack([mesh["cells"][keep], tets])
    mesh["labels"] = np.r_[mesh["labels"][keep], np.full(len(tets), BAND)]
    mesh["bases"] = np.concatenate([mesh["bases"][keep], np.repeat(basis, len(tets), 0)])
    mesh["cell_map"] = np.r_[mesh["cell_map"][keep], -np.ones(len(tets), np.int64)]
    return mesh, np.r_[new[keep], np.ones(len(tets), bool)]


def _open_cavities(mesh, new):
    """Open each band cavity no refill closes by removing the new band cells on its faces.

    A refill is a tetrahedralization of the cavity in the inflated state; where the cavity folds in
    another node state none is valid. Removing the new band cells (41) that bound it joins the
    cavity to the free surface: the band recedes there, old cells and the checks are unchanged.
    Taken only when it lowers the cavity count. Returns mesh, new mask and a report (one entry per
    opened cavity).
    """
    from cardioforger.core import root_continuity_wall as rw

    opened = []
    for _ in range(4):
        x = mesh["states"]["inflated"] * 1e3
        cavities = band_cavities(x, mesh["cells"], mesh["labels"])
        if not cavities:
            break
        faces, owner, nb = face_neighbours(mesh["cells"])
        free = np.flatnonzero(nb < 0)
        progress = False
        for cavity in cavities:
            on = free[np.isin(faces[free], cavity["nodes"]).all(1)]
            drop = np.zeros(len(new), bool)
            drop[owner[on]] = True
            drop &= new & (mesh["labels"] == BAND)
            if not drop.any():
                continue
            keep2, repair = rw.repair_nonmanifold(
                mesh["states"]["inflated"], mesh["cells"][~drop], new[~drop]
            )
            keep = np.zeros(len(new), bool)
            keep[np.flatnonzero(~drop)[keep2]] = True
            after = band_cavities(x, mesh["cells"][keep], mesh["labels"][keep])
            if len(after) >= len(cavities) or not new[~keep].all():
                continue
            for key in ("cells", "labels", "bases", "cell_map"):
                mesh[key] = mesh[key][keep]
            new = new[keep]
            opened.append(
                {
                    "faces": cavity["faces"],
                    "area_mm2": cavity["area_mm2"],
                    "volume_mm3": cavity["volume_mm3"],
                    "band_cells_removed": int((~keep).sum()),
                    "nonmanifold_repair_cells": repair["cells_removed"],
                }
            )
            progress = True
            break
        if not progress:
            break
    return mesh, new, opened


def remesh_bad(mesh, new, options, log=print):
    """Last quality pass on the new band cells.

    1. Peel exposed new band cells that are under 10 deg, inverted or J < 0.6 (the free
       band edge recedes by one cell), then repair pinches.
    2. Around each remaining band cavity, new node inside an old cell and bad new cell,
       refill rings of 1-3 new band cells (``pYQ``, then ``pq1.3/14YQ``) with the hole
       boundary kept. A refill is taken when no tetrahedron is inverted or overlaps an
       old cell, J >= 0.6, and it is better than what it replaces: (cells under 10 deg,
       -worst dihedral) lower, or for a cavity or an overlapping node a worst dihedral of
       at least ``remesh_floor_deg``.
    Only new band cells change. Returns mesh, new mask, report."""
    from cardioforger.core import root_continuity as rc
    from cardioforger.core import root_continuity_wall as rw

    floor = options.get("remesh_floor_deg", 2.0)
    report = {"peeled": 0, "holes": []}
    for _ in range(8):
        _, _, nb = face_neighbours(mesh["cells"])
        exposed = (nb < 0).reshape(-1, 4).any(1)
        bad = np.zeros(len(new), bool)
        bad[_bad_new_cells(mesh, new)] = True
        drop = bad & exposed & (mesh["labels"] == BAND)
        if not drop.any():
            break
        keep = ~drop
        keep2, _ = rw.repair_nonmanifold(mesh["states"]["inflated"], mesh["cells"][keep], new[keep])
        idx = np.flatnonzero(keep)[keep2]
        keep = np.zeros(len(new), bool)
        keep[idx] = True
        for key in ("cells", "labels", "bases", "cell_map"):
            mesh[key] = mesh[key][keep]
        new = new[keep]
        report["peeled"] += int(len(keep) - keep.sum())
    tried = set()
    for _ in range(options.get("remesh_rounds", 60)):
        x = mesh["states"]["inflated"] * 1e3
        seeds = [("cavity", c) for c in band_cavities(x, mesh["cells"], mesh["labels"])]
        seeds += [("node", int(v)) for v in _overlap_nodes(mesh, new)]
        seeds += [("cell", int(c)) for c in _bad_new_cells(mesh, new)]
        if not seeds:
            break
        faces_all, _, nb_all = face_neighbours(mesh["cells"])
        movable = new & (mesh["labels"] == BAND)
        done = False
        for kind, seed in seeds:
            if kind == "cavity":
                touched = np.asarray(seed["nodes"])
                bf = np.flatnonzero(nb_all < 0)
                cavity_faces = faces_all[bf[np.isin(faces_all[bf], touched).all(1)]][:, ::-1]
                tag = ("cavity", tuple(sorted(touched.tolist())))
            elif kind == "node":
                touched = np.array([seed])
                cavity_faces = np.zeros((0, 3), np.int64)
                tag = ("node", seed)
            else:
                touched = mesh["cells"][seed]
                cavity_faces = np.zeros((0, 3), np.int64)
                tag = ("cell", tuple(sorted(touched.tolist())))
            if tag in tried:
                continue
            if kind == "node" and (nb_all < 0)[np.isin(faces_all, seed).any(1)].any():
                # on the band surface: peel the band cells using the node
                drop = np.isin(mesh["cells"], seed).any(1) & movable
                keep = ~drop
                keep2, _ = rw.repair_nonmanifold(
                    mesh["states"]["inflated"], mesh["cells"][keep], new[keep]
                )
                idx = np.flatnonzero(keep)[keep2]
                trial_keep = np.zeros(len(new), bool)
                trial_keep[idx] = True
                n_cav = len(band_cavities(x, mesh["cells"], mesh["labels"]))
                if (
                    drop.any()
                    and new[~trial_keep].all()
                    and len(band_cavities(x, mesh["cells"][trial_keep], mesh["labels"][trial_keep]))
                    <= n_cav
                ):
                    for key in ("cells", "labels", "bases", "cell_map"):
                        mesh[key] = mesh[key][trial_keep]
                    new = new[trial_keep]
                    report["holes"].append({"seed": "node", "peeled": int((~trial_keep).sum())})
                    done = True
                    break
                tried.add(tag)
                continue
            for ring in (0, 1, 2, 3) if kind == "cavity" else (1, 2, 3):
                region = _star(mesh, touched, movable, ring) if ring else np.zeros(0, np.int64)
                if kind == "cell" and seed not in set(region.tolist()):
                    break
                if not len(region) and kind != "cavity":
                    continue
                w_old, J_old = (
                    _cell_scores(mesh, mesh["cells"][region])
                    if len(region)
                    else (np.array([180.0]), np.array([1.0]))
                )
                score_old = (int((w_old < 10).sum()), -float(w_old.min()))
                for switches in ("pYQ", "pq1.3/14YQ"):
                    got = _remesh_hole(mesh, region, cavity_faces, switches)
                    if got is None:
                        continue
                    tets, extra = got
                    trial = {
                        "states": {k: np.vstack([y, extra[k]]) for k, y in mesh["states"].items()}
                    }
                    w, J = _cell_scores(trial, tets)
                    if J.min() < min(0.6, float(J_old.min())) or J.min() <= 0:
                        continue
                    if len(extra["inflated"]):
                        others = np.ones(len(mesh["cells"]), bool)
                        others[region] = False
                        old = mesh["cells"][others & ~new]
                        n0 = len(mesh["states"]["inflated"])
                        ids = n0 + np.arange(len(extra["inflated"]))
                        if any(
                            rc.inside_cells(y[ids], y, old).any() for y in trial["states"].values()
                        ):
                            continue
                    score = (int((w < 10).sum()), -float(w.min()))
                    good = (
                        (score[0], score[1] + 1e-3) < score_old
                        if kind == "cell"
                        else float(w.min()) >= min(floor, float(w_old.min()))
                    )
                    if good and kind != "cell":
                        keep = np.ones(len(mesh["cells"]), bool)
                        keep[region] = False
                        cells2 = np.vstack([mesh["cells"][keep], tets])
                        labels2 = np.r_[mesh["labels"][keep], np.full(len(tets), BAND)]
                        y2 = trial["states"]["inflated"] * 1e3
                        after = band_cavities(y2, cells2, labels2)
                        before = band_cavities(x, mesh["cells"], mesh["labels"])
                        good = (
                            len(after) < len(before)
                            if kind == "cavity"
                            else len(after) <= len(before)
                        )
                        if kind == "node":
                            good &= not np.isin(tets, seed).any()
                    if not good:
                        continue
                    mesh, new = _apply_hole(mesh, new, region, tets, extra)
                    report["holes"].append(
                        {
                            "seed": kind,
                            "ring": ring,
                            "switches": switches,
                            "removed": len(region),
                            "added": len(tets),
                            "steiner": len(extra["inflated"]),
                            "worst_deg_before_after": [float(w_old.min()), float(w.min())],
                        }
                    )
                    done = True
                    break
                if done:
                    break
            if done:
                break
            tried.add(tag)
        if not done:
            break
    mesh, new, report["opened_cavities"] = _open_cavities(mesh, new)
    x = mesh["states"]["inflated"] * 1e3
    report["left"] = {
        "cavities": len(band_cavities(x, mesh["cells"], mesh["labels"])),
        "overlap_nodes": len(_overlap_nodes(mesh, new)),
        "bad_cells": len(_bad_new_cells(mesh, new)),
    }
    log(
        {
            "remesh": {
                "peeled": report["peeled"],
                "holes": len(report["holes"]),
                "opened_cavities": report["opened_cavities"],
                "left": report["left"],
            }
        }
    )
    return mesh, new, report


def lumen_samples(x, triangles, surface_ids, per_triangle=24, seed=0):
    """Dense points on lumen 175 (vertices plus random barycentric samples), mm."""
    tri = triangles[surface_ids == LUMEN]
    a, b, c = x[tri[:, 0]], x[tri[:, 1]], x[tri[:, 2]]
    uv = np.random.default_rng(seed).random((len(tri), per_triangle, 2))
    flip = uv.sum(2) > 1
    uv[flip] = 1 - uv[flip]
    pts = a[:, None] + uv[..., :1] * (b - a)[:, None] + uv[..., 1:] * (c - a)[:, None]
    return np.vstack([x[np.unique(tri)], pts.reshape(-1, 3)])


def separate_contact(cells, labels, states):
    """Duplicate the nodes the aortic wall shares with the LA only (material set {33, 40}):
    the wall cells take the copies, so the walls separate across their shared faces.
    Junction nodes (shared with a ring, the curtain, the RA, ...) stay shared. Returns
    cells, states (copies appended at the same positions), the source id of each copy and
    the former contact faces on the wall side (copy ids)."""
    n = len(states["inflated"])
    in_wall = np.zeros(n, bool)
    in_wall[cells[labels == WALL].ravel()] = True
    in_la = np.zeros(n, bool)
    in_la[cells[labels == LA].ravel()] = True
    in_other = np.zeros(n, bool)
    in_other[cells[~np.isin(labels, [WALL, LA])].ravel()] = True
    split = np.flatnonzero(in_wall & in_la & ~in_other)
    copy = -np.ones(n, np.int64)
    copy[split] = n + np.arange(len(split))
    faces, owner, nb = face_neighbours(cells)
    contact = (labels[owner] == WALL) & (nb >= 0) & (labels[np.maximum(nb, 0)] == LA)
    out = cells.copy()
    wall = labels == WALL
    sub = out[wall]
    out[wall] = np.where(copy[sub] >= 0, copy[sub], sub)
    contact_faces = faces[contact]
    contact_faces = np.where(copy[contact_faces] >= 0, copy[contact_faces], contact_faces)
    states = {k: np.vstack([v, v[split]]) for k, v in states.items()}
    return out, states, split, contact_faces


def lumen_on_wall_copies(triangles, surface_ids, split, n):
    """``triangles`` with the lumen 175 nodes among ``split`` replaced by their wall copies
    (``n + i`` for ``split[i]``, as ``separate_contact`` numbers them). The lumen bounds wall
    cells only, but where the wall is one cell thick a lumen node is also an LA node and is
    split; its triangles must follow the wall side, or no tetrahedron owns them."""
    copy = np.arange(n + len(split))
    copy[split] = n + np.arange(len(split))
    lumen = surface_ids == LUMEN
    out = triangles.copy()
    out[lumen] = copy[triangles[lumen]]
    return out


def unowned_triangles(cells, labels, triangles, surface_ids, n):
    """Per surface id: the triangles that are no face of any cell; and the lumen 175
    triangles that are no face of a wall (material 40) cell."""
    from cardioforger.core.root_continuity import _face_keys

    faces, owner = cell_faces(cells)
    keys = _face_keys(faces, n)
    tri_keys = _face_keys(triangles, n)
    owned = np.isin(tri_keys, keys)
    on_wall = np.isin(tri_keys, keys[labels[owner] == WALL])
    unowned = {
        int(k): int(c)
        for k, c in zip(*np.unique(surface_ids[~owned], return_counts=True), strict=True)
    }
    return unowned, int(((surface_ids == LUMEN) & ~on_wall).sum())


def push_la(x, cells, labels, triangles, surface_ids, stj_mm, contact_nodes, options):
    """Design-state LA displacement (mm) moving the LA wall away from the root so the
    facing LA surface sits ``wall_mm + target_mm`` from lumen 175 (+ margin).

    Region: LA nodes on the outer LA surface (faces towards another material or free space)
    closer than the target, below the junction plus feather or in the former contact. Each
    asks for its deficit at its closest lumen point; every LA node takes the maximum request
    spread with a smoothstep over ``push_feather_mm`` (lumen-point distance), times a depth
    factor (full to ``push_depth_full_mm`` from the lumen, zero at ``push_depth_zero_mm``,
    so the whole local wall moves together) and an attenuation to zero at nodes of
    ``keep_materials`` (smoothstep over ``keep_feather_mm``); it moves away from its closest
    lumen point (direction smoothed over the LA graph). Iterated until the region clears.
    """
    o = options
    target = o["wall_mm"] + o["target_mm"] + o["push_margin_mm"]
    n = len(x)
    la_nodes = np.unique(cells[labels == LA])
    samples = lumen_samples(x, triangles, surface_ids)
    tree = cKDTree(samples)
    keep = np.zeros(n, bool)
    keep[cells[np.isin(labels, o["keep_materials"])].ravel()] = True
    keep_distance = cKDTree(x[keep]).query(x[la_nodes])[0]
    # lumen, orifice disks and ports never move (a few LA nodes lie on them)
    fixed = np.unique(triangles[(surface_ids >= 170) & (surface_ids < 180)])
    fixed_distance = cKDTree(x[fixed]).query(x[la_nodes])[0]
    attenuation = _smoothstep(keep_distance / o["keep_feather_mm"]) * _smoothstep(
        fixed_distance / o["fixed_feather_mm"]
    )
    faces, owner, nb = face_neighbours(cells)
    nbl = np.where(nb >= 0, labels[np.maximum(nb, 0)], -1)
    from cardioforger.core.root_continuity import _face_keys

    cavity = np.isin(_face_keys(faces, n), _face_keys(triangles[surface_ids == LA_CAVITY], n))
    outer = np.zeros(n, bool)
    outer[faces[(labels[owner] == LA) & (nbl != LA) & ~cavity].ravel()] = True
    centre, axis, _, _ = root_frame(x, cells, labels, triangles, surface_ids)
    local = -np.ones(n, np.int64)
    local[la_nodes] = np.arange(len(la_nodes))
    lc = local[cells[labels == LA]]
    pairs = np.concatenate([lc[:, [a, b]] for a in range(4) for b in range(a + 1, 4)])
    graph = sparse.coo_matrix(
        (
            np.ones(2 * len(pairs)),
            (np.r_[pairs[:, 0], pairs[:, 1]], np.r_[pairs[:, 1], pairs[:, 0]]),
        ),
        shape=(len(la_nodes),) * 2,
    ).tocsr()
    graph.data[:] = 1.0
    degree = np.asarray(graph.sum(1)).ravel()
    in_contact = np.isin(la_nodes, contact_nodes)
    surface_mask = outer[la_nodes]
    known = np.flatnonzero(surface_mask)
    outer_faces = faces[(labels[owner] == LA) & (nbl != LA) & ~cavity]
    outer_graph = graph[known][:, known]
    outer_degree = np.maximum(np.asarray(outer_graph.sum(1)).ravel(), 1)
    total = np.zeros((len(la_nodes), 3))
    rounds = []
    for _ in range(o["push_rounds"]):
        y = x[la_nodes] + total
        d, j = tree.query(y)
        q = samples[j]
        height = (y - centre) @ axis
        # junction nodes (on a kept material, or on the lumen) never move: no requests there
        region = (
            outer[la_nodes]
            & (d < target)
            & (attenuation >= 0.5)
            & (d > 0.3)
            & ((height <= stj_mm + o["feather_mm"]) | in_contact)
        )
        need = target - d
        if not region.any() or need[region].max() < 0.02:
            break
        where, request = q[region], need[region]
        amount = np.zeros(len(la_nodes))
        # a cone of slope ``push_slope`` around every request (the minimum smooth imprint:
        # a neighbor takes only what the slope leaves), feathering to zero within
        # ``push_feather_mm`` of the region
        reach = min(o["push_feather_mm"], request.max() / o["push_slope"])
        for k, hits in enumerate(cKDTree(where).query_ball_point(q, reach)):
            if hits:
                dist = np.linalg.norm(where[hits] - q[k], axis=1)
                cone = request[hits] - o["push_slope"] * dist
                cone *= 1 - _smoothstep(dist / o["push_feather_mm"]) ** 4
                amount[k] = max(cone.max(), 0.0)
        direction = (y - q) / np.maximum(d, 1e-9)[:, None]
        for _ in range(o["push_smooth"]):
            direction = 0.5 * direction + 0.5 * (graph @ direction) / degree[:, None]
        direction /= np.linalg.norm(direction, axis=1, keepdims=True)
        # only the root-facing outer surface carries the imprint (not the far LA wall)
        depth = 1 - _smoothstep(
            (d - o["push_depth_full_mm"]) / (o["push_depth_zero_mm"] - o["push_depth_full_mm"])
        )
        step = (amount * attenuation * depth)[:, None] * direction
        step[~surface_mask] = 0
        for _ in range(o["push_smooth"]):  # along the outer surface only
            step[surface_mask] = (
                0.5 * step[surface_mask]
                + 0.5 * (outer_graph @ step[surface_mask]) / outer_degree[:, None]
            )
        step[surface_mask] *= (attenuation[surface_mask] > 0)[:, None]
        # the rest of the wall (interior and cavity side) by harmonic extension: the whole
        # local wall thickness moves together, no thinning
        # interior and cavity-side nodes take the step of the outer surface across the wall
        # (inverse-distance mean of the nearest outer nodes): the wall translates
        # interior and cavity-side nodes take the step of the outer surface point straight
        # across the wall towards the lumen (barycentric on the outer face hit): the wall
        # translates; nodes without such a point within ``wall_reach_mm`` stay
        inner = np.flatnonzero(~surface_mask & (d < o["push_depth_zero_mm"] + o["wall_reach_mm"]))
        step_full = np.zeros((n, 3))
        step_full[la_nodes] = step
        yy = x.copy()
        yy[la_nodes] = y
        t_hit, face_hit = raycast(y[inner], -direction[inner], yy, outer_faces, o["wall_reach_mm"])
        ok = face_hit >= 0
        across = np.zeros((len(inner), 3))
        if ok.any():
            f = outer_faces[face_hit[ok]]
            p_hit = y[inner][ok] - t_hit[ok, None] * direction[inner][ok]
            a, b, c = yy[f[:, 0]], yy[f[:, 1]], yy[f[:, 2]]
            v0, v1, v2 = b - a, c - a, p_hit - a
            d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
            d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
            den = d00 * d11 - d01 * d01
            wb = (d11 * d20 - d01 * d21) / den
            wc = (d00 * d21 - d01 * d20) / den
            wa = 1 - wb - wc
            across[ok] = (
                wa[:, None] * step_full[f[:, 0]]
                + wb[:, None] * step_full[f[:, 1]]
                + wc[:, None] * step_full[f[:, 2]]
            )
        step[~surface_mask] = 0
        step[inner] = across
        total += step
        rounds.append(
            {
                "region_nodes": int(region.sum()),
                "max_need_mm": float(need[region].max()),
                "max_step_mm": float(np.linalg.norm(step, axis=1).max()),
            }
        )
    y = x[la_nodes] + total
    d, _ = tree.query(y)
    height = (y - centre) @ axis
    region = outer[la_nodes] & ((height <= stj_mm + o["feather_mm"]) | in_contact)
    region &= (attenuation >= 0.5) & (d > 0.3)
    displacement = np.zeros((n, 3))
    displacement[la_nodes] = total
    magnitude = np.linalg.norm(total, axis=1)
    moved = magnitude > 1e-6
    report = {
        "rounds": rounds,
        "target_lumen_to_la_mm": target,
        "la_nodes": len(la_nodes),
        "moved_nodes": int(moved.sum()),
        "displacement_mm": {
            "median_moved": float(np.median(magnitude[moved])) if moved.any() else 0.0,
            "p90_moved": float(np.percentile(magnitude[moved], 90)) if moved.any() else 0.0,
            "max": float(magnitude.max()),
        },
        "region_outer_nodes_below_target_after": int((region & (d < target - 0.1)).sum()),
        "region_min_lumen_distance_after_mm": float(d[region & (d < 20)].min()),
    }
    facing = la_nodes[region & (magnitude > 1e-6)]
    return displacement, report, facing


def restore_wall(x, cells, labels, triangles, surface_ids, nodes, options):
    """Design-state displacement (mm) of the given wall-outer nodes to ``wall_mm`` from the
    lumen (outward from the closest lumen point; thicker walls stay)."""
    samples = lumen_samples(x, triangles, surface_ids)
    d, j = cKDTree(samples).query(x[nodes])
    direction = (x[nodes] - samples[j]) / np.maximum(d, 1e-9)[:, None]
    shift = np.maximum(options["wall_mm"] - d, 0)
    displacement = np.zeros_like(x)
    displacement[nodes] = shift[:, None] * direction
    return displacement, {
        "nodes": len(nodes),
        "moved": int((shift > 0).sum()),
        "wall_before_mm": {"median": float(np.median(d)), "min": float(d.min())},
        "shift_mm": {
            "median": float(np.median(shift[shift > 0])) if (shift > 0).any() else 0.0,
            "max": float(shift.max()),
        },
    }


def _la_metrics(x, cells, labels, triangles, surface_ids, region_nodes):
    """LA cavity volume (ml, closed surface 133) and the LA wall thickness (mm) at the given
    outer nodes (distance to the cavity surface)."""
    from cardioforger.core.root_continuity import surface_volume_ml

    cav = triangles[surface_ids == LA_CAVITY]
    thickness = (
        nearest_on_faces(x, cav, x[region_nodes], 15.0)[0] if len(region_nodes) else np.zeros(0)
    )
    return {
        "volume_ml": surface_volume_ml(x * 1e-3, cav),
        "wall_thickness_mm": {
            "p10": float(np.percentile(thickness, 10)),
            "median": float(np.median(thickness)),
            "p90": float(np.percentile(thickness, 90)),
        }
        if len(thickness)
        else None,
    }


def _repair_states(states, cells, labels, triangles, surface_ids, rings=3):
    """Non-design states: nodes of cells inverted or crushed (J < 0.3 against the design
    shape) after the state transfer, and ``rings`` node rings around them, are relaxed by
    minimum distortion (``pulmonary_trunk.relax_states``); lumen, disk and port nodes stay."""
    from cardioforger.core import pulmonary_trunk as pt
    from cardioforger.core import root_continuity as rc

    design = rc.signed_volumes(states["inflated"], cells)
    bad = np.zeros(len(cells), bool)
    for name, y in states.items():
        if name != "inflated":
            bad |= rc.signed_volumes(y, cells) / design < 0.3
    report = {"cells": int(bad.sum())}
    if not bad.any():
        return states, report
    free = np.zeros(len(states["inflated"]), bool)
    free[cells[bad].ravel()] = True
    for _ in range(rings):
        free[cells[free[cells].any(1)].ravel()] = True
    protect = np.zeros(len(free), bool)
    protect[triangles[(surface_ids >= 170) & (surface_ids < 180)].ravel()] = True
    free &= ~protect
    from cardioforger.core import root_continuity_wall as rw

    states = dict(states)
    for name in states:
        if name != "inflated":
            states[name], report[f"untangle_{name}"] = rw.untangle(
                states[name], cells, np.abs(design), protect=protect | ~free, min_ratio=0.05
            )
    mesh = {"states": states, "cells": cells, "triangles": triangles}
    states, relax = pt.relax_states(mesh, free, log=lambda *a, **k: None)
    report["free_nodes"] = int(free.sum())
    report["relax"] = {k: v for k, v in relax.items() if k in ("original", "unloaded")}
    return states, report


def build_la_apposition(data, options=None, log=print):
    """The mesh (m) and a report from the prepared data version ``data``.

    Option C (user decision): (1) the old band is removed and the aortic wall
    separated from the LA at their shared faces; (2) the LA wall moves away from the root
    (``push_la``) to ``wall_mm + target_mm`` from lumen 175, the neighbors following by
    incremental elastic mesh motion (other states keep each cell's state-to-state gradient);
    (3) the wall outer surface along the former contact moves out to ``wall_mm``; (4) the
    wall sheet (thickening into the remaining wedges and standoffs), band fill and quality
    pass of ``fill_band``/``improve``.
    """
    from cardioforger.core import root_continuity as rc
    from cardioforger.core import root_continuity_wall as rw

    o = {**OPTIONS, **(options or {})}
    data = Path(data)
    source = rc.read_tetgen(data)
    stj_mm = (
        json.loads((data / "root-continuity.json").read_text())["ascending"]["stj_height_m"] * 1e3
    )
    n0 = len(source["markers"])
    labels0 = source["labels"].astype(np.int64)
    triangles, surface_ids = source["triangles"], source["surface_ids"]
    keep = labels0 != BAND
    old_band = source["cells"][~keep]
    cells, labels = source["cells"][keep], labels0[keep]
    states = {k: v.copy() for k, v in source["states"].items()}
    report = {"version": VERSION, "options": o, "stj_height_mm": stj_mm}
    # facing LA outer nodes below the junction (for LA metrics), before
    x0 = states["inflated"] * 1e3
    cells, states, split, contact_faces = separate_contact(cells, labels, states)
    report["separation"] = {
        "duplicated_nodes": len(split),
        "former_contact_faces": len(contact_faces),
        "lumen_nodes_moved_to_wall_copies": int(
            np.isin(source["triangles"][surface_ids == LUMEN], split).any(1).sum()
        ),
    }
    x = states["inflated"] * 1e3
    push, report["la_push"], facing = push_la(
        x, cells, labels, triangles, surface_ids, stj_mm, split, o
    )
    moved_la = np.flatnonzero(np.linalg.norm(push, axis=1) > 1e-6)
    report["la_before"] = _la_metrics(x0, source["cells"], labels0, triangles, surface_ids, facing)
    n = len(x)
    pinned = np.zeros(n, bool)
    pinned[cells[np.isin(labels, o["keep_materials"])].ravel()] = True
    fixed_surfaces = triangles[~np.isin(surface_ids, EPICARDIUM)].ravel()
    prescribed = np.zeros(n, bool)
    prescribed[cells[np.isin(labels, [LA, WALL])].ravel()] = True
    prescribed[fixed_surfaces] = True
    follow = {"follow_radius_m": o["follow_radius_mm"] * 1e-3, "increments": o["increments"]}
    states, report["la_follow"] = rw.follow_elastically(
        states,
        cells,
        labels,
        push * 1e-3,
        options=follow,
        prescribed=prescribed,
        pinned_nodes=np.flatnonzero(pinned & ~prescribed),
    )
    x = states["inflated"] * 1e3
    report["la_after"] = _la_metrics(x, cells, labels, triangles, surface_ids, facing)
    report["la_after"]["volume_change_ml"] = (
        report["la_after"]["volume_ml"] - report["la_before"]["volume_ml"]
    )
    # wall restoration along the former contact
    wall_outer = np.unique(contact_faces)
    shift, report["wall_restore"] = restore_wall(
        x, cells, labels, triangles, surface_ids, wall_outer, o
    )
    prescribed = np.zeros(n, bool)
    prescribed[cells[labels != WALL].ravel()] = True
    prescribed[fixed_surfaces] = True
    prescribed[wall_outer] = True
    states, report["wall_follow"] = rw.follow_elastically(
        states,
        cells,
        labels,
        shift * 1e-3,
        options=follow,
        prescribed=prescribed,
        pinned_nodes=np.flatnonzero(
            ~prescribed & ~np.isin(np.arange(n), cells[labels == WALL].ravel())
        ),
    )
    states, report["state_repair"] = _repair_states(states, cells, labels, triangles, surface_ids)
    x = states["inflated"] * 1e3
    for name, y in states.items():
        if (rc.signed_volumes(y, cells) <= 0).any():
            raise RuntimeError(f"The LA push or wall restoration inverted a cell ({name})")
    sheet = wall_sheet(x, cells, labels, triangles, surface_ids, stj_mm, o, log=log)
    fill = fill_band(
        x, cells, labels, sheet, stj_mm, o, old_band=old_band, contact_faces=contact_faces, log=log
    )
    new_cells, new_labels = fill["cells"], fill["labels"]
    used = np.unique(new_cells[new_cells >= n])
    remap = np.arange(len(fill["x"]))
    remap[used] = n + np.arange(len(used))
    new_cells = remap[new_cells]
    design = np.vstack([states["inflated"], fill["x"][used] * 1e-3])
    p = design[new_cells]
    flip = (
        np.einsum("ij,ij->i", np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), p[:, 3] - p[:, 0]) < 0
    )
    new_cells[flip] = new_cells[flip][:, [0, 2, 1, 3]]
    old_nodes = np.unique(cells)
    tree = cKDTree(states["inflated"][old_nodes])
    dist, idx = tree.query(design[n:], k=8)
    weight = 1 / np.maximum(dist, 1e-9) ** 2
    weight /= weight.sum(1, keepdims=True)
    new_states = {}
    for name in ("original", "unloaded", "inflated"):
        moved = states[name][old_nodes] - states["inflated"][old_nodes]
        new_states[name] = np.vstack(
            [states[name], design[n:] + (weight[..., None] * moved[idx]).sum(1)]
        )
    centroid_old = states["inflated"][cells].mean(1)
    centroid_new = design[new_cells].mean(1)
    bases_kept = source["bases"][keep]
    bases = np.empty((len(new_cells), 3, 3))
    for label in (WALL, BAND):
        pick = np.flatnonzero(labels == label)
        if label == BAND:  # no band left: bases of the removed band
            ob = source["states"]["inflated"][old_band].mean(1)
            mine = new_labels == label
            if mine.any():
                bases[mine] = source["bases"][~keep][cKDTree(ob).query(centroid_new[mine])[1]]
            continue
        mine = new_labels == label
        if mine.any():
            bases[mine] = bases_kept[pick[cKDTree(centroid_old[pick]).query(centroid_new[mine])[1]]]
    markers = np.r_[source["markers"], source["markers"][split], np.zeros(len(used), np.int64)]
    # source cell of every cell: kept cells keep theirs unless they hold a copy node (wall
    # cells along the former contact: stress-free at the new design, as every wall cell)
    cell_map = np.flatnonzero(keep).copy()
    cell_map[(cells >= n0).any(1)] = -1
    mesh = {
        "states": new_states,
        "cells": np.vstack([cells, new_cells]),
        "labels": np.r_[labels, new_labels],
        "triangles": triangles,
        "surface_ids": surface_ids,
        "markers": markers,
        "bases": np.concatenate([bases_kept, bases]),
        "cell_map": np.r_[cell_map, -np.ones(len(new_cells), np.int64)],
        "n_old": n,
    }
    new = np.r_[np.zeros(len(cells), bool), np.ones(len(new_cells), bool)]
    mesh, new, quality = improve(mesh, new, o, log=log)
    mesh, new, report["hinged_cells"] = drop_hinged_cells(mesh, new, n0, log=log)
    # the lumen takes the wall copies only now: the copies stay at their originals through the
    # geometry steps, and remapping before them changes the wall sheet and the follow
    mesh["triangles"] = lumen_on_wall_copies(mesh["triangles"], surface_ids, split, n0)
    # source nodes keep their ids; unused copies (n0..n) and new nodes are dropped
    node_source = np.r_[np.arange(n0), split, -np.ones(len(mesh["markers"]) - n, np.int64)]
    used_nodes = np.zeros(len(mesh["markers"]), bool)
    used_nodes[mesh["cells"].ravel()] = True
    used_nodes[:n0] = True
    used_nodes[mesh["triangles"].ravel()] = True
    remap = -np.ones(len(used_nodes), np.int64)
    remap[used_nodes] = np.arange(int(used_nodes.sum()))
    if not used_nodes.all():
        mesh["cells"] = remap[mesh["cells"]]
        mesh["triangles"] = remap[mesh["triangles"]]
        mesh["states"] = {k: v[used_nodes] for k, v in mesh["states"].items()}
        mesh["markers"] = mesh["markers"][used_nodes]
        mesh["n_old"] = int(used_nodes[: mesh["n_old"]].sum())
    mesh["node_source"] = node_source[used_nodes]
    moved_la = remap[moved_la]
    moved_la = moved_la[moved_la >= 0]
    mesh["la_moved_nodes"] = moved_la
    src_design = source["states"]["inflated"]
    has = mesh["node_source"] >= 0
    shift = np.zeros(len(mesh["markers"]))
    shift[has] = (
        np.linalg.norm(
            mesh["states"]["inflated"][has] - src_design[mesh["node_source"][has]], axis=1
        )
        * 1e3
    )
    la_nodes = np.zeros(len(mesh["markers"]), bool)
    la_nodes[mesh["cells"][mesh["labels"] == LA].ravel()] = True
    mesh["la_shift_mm"] = np.where(la_nodes, shift, 0.0)
    moved = mesh["la_shift_mm"] > 0.05
    report["la_displacement"] = {
        "nodes_moved_gt_0p05mm": int(moved.sum()),
        "nodes_moved_ge_0p5mm": int((mesh["la_shift_mm"] >= DISPLACED_MM).sum()),
        "median_mm": float(np.median(mesh["la_shift_mm"][moved])) if moved.any() else 0.0,
        "p90_mm": float(np.percentile(mesh["la_shift_mm"][moved], 90)) if moved.any() else 0.0,
        "max_mm": float(mesh["la_shift_mm"].max()),
    }
    mesh["n_source"] = n0
    cavities = band_cavities(mesh["states"]["inflated"] * 1e3, mesh["cells"], mesh["labels"])
    report.update(
        {
            "wall_sheet": sheet["report"],
            "fill": fill["report"],
            "quality": quality,
            "band_cavities_after": cavities,
            "nodes": {
                "source": n0,
                "duplicated": len(split),
                "added": int(len(mesh["markers"]) - n0),
            },
            "cells": {
                "kept": int(keep.sum()),
                "removed_old_band": int((~keep).sum()),
                "new_wall": int(((mesh["cell_map"] < 0) & (mesh["labels"] == WALL)).sum()),
                "new_band": int((mesh["labels"] == BAND).sum()),
            },
        }
    )
    faces, owner, nb = face_neighbours(mesh["cells"])
    shared = (mesh["labels"][owner] == WALL) & (nb >= 0) & (mesh["labels"][np.maximum(nb, 0)] == LA)
    junction = np.zeros(len(mesh["markers"]), bool)
    junction[mesh["cells"][np.isin(mesh["labels"], o["keep_materials"])].ravel()] = True
    at_junction = junction[faces].all(1)
    contact_left = int((shared & ~at_junction).sum())
    report["wall_la_shared_faces"] = {
        "off_junction": contact_left,
        "fibrous_junction": int((shared & at_junction).sum()),
        "fibrous_junction_area_mm2": float(
            triangle_normals(mesh["states"]["inflated"] * 1e3, faces[shared & at_junction])[1].sum()
        ),
        "note": "faces whose three nodes are also nodes of the AV ring, curtain or RA (the "
        "aorto-mitral fibrous continuity at the annulus) stay shared",
    }
    unowned_before, lumen_off_wall_before = unowned_triangles(
        source["cells"], labels0, source["triangles"], surface_ids, n0
    )
    unowned_after, lumen_off_wall = unowned_triangles(
        mesh["cells"], mesh["labels"], mesh["triangles"], surface_ids, len(mesh["markers"])
    )
    report["surface_ownership"] = {
        "unowned_triangles_source": unowned_before,
        "unowned_triangles": unowned_after,
        "lumen_triangles_not_on_wall_cells_source": lumen_off_wall_before,
        "lumen_triangles_not_on_wall_cells": lumen_off_wall,
        "note": "orifice disks, ports and interfaces (130-133, 171-174, 176, 177) bound no "
        "cell in the source either; the lumen also bounds ring 35, LV 31 and curtain 42 cells",
    }
    states_q = {k: v for k, v in quality["after"].items() if k != "cells"}
    gates = {
        # the lumen keeps its wall-owned triangles; no surface loses an owner
        "lumen_on_wall_cells_as_source": lumen_off_wall == lumen_off_wall_before,
        "no_new_unowned_surface_triangles": unowned_after == unowned_before,
        "new_cells_under_10deg_rate_le_root8_band": all(
            v["lt_10deg"] <= ROOT8_BAND_SLIVER_RATE * quality["after"]["cells"]
            for v in states_q.values()
        ),
        "new_cells_min_dihedral_ge_1deg": all(
            v["min_dihedral_deg"] >= 1.0 for v in states_q.values()
        ),
        "no_inverted": all(v["inverted"] == 0 for v in states_q.values()),
        "no_overlap": all(
            v["new_cell_centroids_in_old_cells"] == 0 and v["new_nodes_in_old_cells"] == 0
            for v in quality["overlap"].values()
        ),
        "no_band_cavity": not cavities,
        "no_wall_la_contact_faces_off_the_fibrous_junction": contact_left == 0,
        "one_face_connected_body": face_components(mesh["cells"])[0] == 1,
    }
    report["gates"] = gates
    if not all(gates.values()) and o.get("strict", True):
        raise RuntimeError(f"LA apposition mesh gates failed: {gates}")
    return mesh, report


# --------------------------------------------------------------------------- gap census
def apposition_gap(
    x, cells, labels, triangles, surface_ids, *, reach_mm=8.0, stj_mm=None, region_nodes=None
):
    """Root outer wall to LA wall census (mm, area weighted), the ``gap.py`` method.

    Root exterior faces (largest aortic-wall component, not on a surface, facing a non-wall
    cell or free space) cast a ray along their outward normal to the facing LA surface
    (material-33 faces towards another material or free space) within ``reach_mm``; what
    the ray crosses is sampled every 0.1 mm (band, filler 32, empty or other). Also counts
    the root faces shared with the LA (direct contact). ``region_nodes`` (node mask, e.g.
    the displaced LA nodes) adds the census of the root faces whose ray lands on an LA
    face with a node in it.
    """
    from cardioforger.core import root_continuity as rc

    n = len(x)
    faces, owner, nb = face_neighbours(cells)
    nbl = np.where(nb >= 0, labels[np.maximum(nb, 0)], -1)
    aortic = aortic_wall_cells(cells, labels, n)
    surface = np.isin(rc._face_keys(faces, n), rc._face_keys(triangles, n))
    root = aortic[owner] & (nbl != WALL) & ~surface
    rf = faces[root]
    rn, area = triangle_normals(x, rf)
    centroid = x[rf].mean(1)
    la_mask = (labels[owner] == LA) & (nbl != LA)
    la = faces[la_mask]
    ln, _ = triangle_normals(x, la)
    gap, la_face = raycast(centroid, rn, x, la, reach_mm, ln)
    hit = np.isfinite(gap) & (nbl[root] != LA)
    what = np.full(len(rf), "", dtype=object)
    centres = x[cells].mean(1)
    tree = cKDTree(centres)
    for i in np.flatnonzero(hit):
        steps = max(2, int(gap[i] / 0.1))
        pts = centroid[i] + ((np.arange(steps) + 0.5) / steps * gap[i])[:, None] * rn[i]
        _, cand = tree.query(pts, k=10)
        found = []
        for p, cs in zip(pts, cand, strict=True):
            label = 0
            for c in cs:
                t = x[cells[c]]
                bary = np.linalg.solve(np.c_[t[1] - t[0], t[2] - t[0], t[3] - t[0]], p - t[0])
                if (bary >= -1e-9).all() and bary.sum() <= 1 + 1e-9:
                    label = labels[c]
                    break
            found.append(label)
        found = np.asarray(found)
        share = {
            "band": (found == BAND).mean(),
            "filler": (found == 32).mean(),
            "empty": (found == 0).mean(),
        }
        share["other"] = 1 - sum(share.values())
        what[i] = max(share, key=share.get)
    centre, axis, _, _ = root_frame(x, cells, labels, triangles, surface_ids)
    height = (centroid - centre) @ axis

    def quantiles(sel):
        if not sel.any():
            return None
        o = np.argsort(gap[sel], kind="stable")
        cw = np.cumsum(area[sel][o]) / area[sel].sum()
        q = {
            f"p{int(k * 100)}": float(gap[sel][o][min(np.searchsorted(cw, k), len(o) - 1)])
            for k in (0.1, 0.25, 0.5, 0.75, 0.9)
        }
        q["min"] = float(gap[sel].min())
        q["max"] = float(gap[sel].max())
        q["area_mm2"] = float(area[sel].sum())
        return q

    root_level = height < (stj_mm if stj_mm is not None else np.inf)
    out = {
        "facing_hit_area_mm2": float(area[hit].sum()),
        "band": quantiles(hit & (what == "band")),
        "band_area_lt_1mm_mm2": float(area[hit & (what == "band") & (gap < 1.0)].sum()),
        "all_hits": quantiles(hit),
        "between_area_mm2": {
            k: float(area[hit & (what == k)].sum()) for k in ("band", "filler", "empty", "other")
        },
        "empty_standoff_mm2": {
            "below_stj": float(area[hit & (what == "empty") & root_level].sum()),
            "above_stj": float(area[hit & (what == "empty") & ~root_level].sum()),
        },
        "direct_contact": {
            "root_faces_shared_with_la_mm2": float(
                triangle_normals(x, faces[aortic[owner] & (nbl == LA)])[1].sum()
            ),
        },
        "stj_height_mm": stj_mm,
    }
    band = hit & (what == "band")
    zones = {"below_stj": root_level}
    landed = np.zeros(len(rf), bool)
    if region_nodes is not None:
        ok = hit & (la_face >= 0)
        landed[ok] = np.asarray(region_nodes, bool)[la[la_face[ok]]].any(1)
        zones["displaced_region"] = landed
    for name, zone in zones.items():
        out[name] = {
            "band": quantiles(band & zone),
            "all_hits": quantiles(hit & zone),
            "band_area_lt_1mm_mm2": float(area[band & zone & (gap < 1.0)].sum()),
            "band_area_gt_2p5mm_mm2": float(area[band & zone & (gap > 2.5)].sum()),
            "between_area_mm2": {
                k: float(area[hit & zone & (what == k)].sum())
                for k in ("band", "filler", "empty", "other")
            },
        }
    return out, {
        "centroid": centroid,
        "gap": gap,
        "what": what.astype(str),
        "area": area,
        "height": height,
        "hit": hit,
        "faces": rf,
        "landed": landed,
    }


# --------------------------------------------------------------------------- data version
def _with_suffix(text):
    return text if text.endswith(SUFFIX) else text + SUFFIX


REGENERATED_PREPARED = (
    "mechanics",
    "electrical",
    "electrical-conduction",
    "electrical-av",
    "electrical-main",
    "feedback",
    "mapping",
    "ecg-main",
    "coarse-flow.npz",
    "ring-valves",
    "right-valves",
    "valves",
)


def prepare_la_apposition(
    data, output, *, workers=8, options=None, reverse_tolerance=1e-3, mesh_cache=None, log=print
):
    """Write ``output``: ``data`` with the rebuilt LA apposition band.

    Regenerates the mechanics case and references, EP/feedback/mapping (the EP mesh is unchanged: no
    EP cell lies in the wall or band), coarse flow, the valve record identity, conduction, AV node
    and ECG. The ring-fit shells are not copied: prepare them on the output with
    ``prepare-right-valves --all-valves``. ``reverse_tolerance``: EP reverse mapping extrapolation
    tolerance.
    """
    from cardioforger.core import root_continuity as rc
    from cardioforger.core import root_continuity_prepare as rp
    from cardioforger.core.case import prepare_case
    from cardioforger.core.main_preparation import (
        CONFIG_NAMES,
        CONFIGS,
        MANIFEST,
        _files_sha256,
        _preparation_hashes,
        portable_path,
        read_main_manifest,
    )
    from cardioforger.coupling.feedback import prepare_feedback
    from cardioforger.coupling.mapping import prepare_ep_mapping
    from cardioforger.ecg.prepare import prepare_real
    from cardioforger.electrical.av_node_prepare import prepare_av_node
    from cardioforger.electrical.conduction import prepare_conduction
    from cardioforger.electrical.conduction_parameters import (
        prepare_conduction_parameters,
    )
    from cardioforger.electrical.ep_prepare import prepare_electrophysiology
    from cardioforger.flow.coarse_flow_geometry import (
        prepare_left_heart_boundaries_orifice_disks,
        save_coarse_flow_geometry,
    )

    data, output = Path(data).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Use a fresh output directory: {output}")
    record = read_main_manifest(data)
    if str(record.get("anatomy", "")).endswith(SUFFIX):
        raise ValueError("The data version already carries the LA apposition band")
    if not (data / "root-continuity.json").is_file():
        raise ValueError("prepare-la-apposition needs a root-continuity data version")
    cache = Path(mesh_cache) if mesh_cache else None
    if cache is not None and cache.is_file():
        # a pickle written by an earlier call with the same data and options
        import pickle

        with cache.open("rb") as handle:
            cached = pickle.load(handle)
        if cached["data"] != str(data) or cached["options"] != (options or {}):
            raise ValueError("The mesh cache was built from other data or options")
        mesh, report = cached["mesh"], cached["report"]
    else:
        mesh, report = build_la_apposition(data, options, log=log)
        if cache is not None:
            import pickle

            with cache.open("wb") as handle:
                pickle.dump(
                    {"data": str(data), "options": options or {}, "mesh": mesh, "report": report},
                    handle,
                )
    stage = output.with_name(f".{output.name}.preparing-{uuid4().hex}")
    skip = {f"prepared/{name}" for name in REGENERATED_PREPARED}

    def ignore(folder, names):
        relative = Path(folder).relative_to(data)
        return [
            name
            for name in names
            if (relative / name).as_posix() in skip
            or ((Path(folder) / name).is_symlink() and relative == Path("."))
        ]

    log("Copying the data version")
    shutil.copytree(data, stage, ignore=ignore, symlinks=True)
    target = stage / "source/JPhys"
    prepared = stage / "prepared"
    log("Writing TetGen files")
    rc.write_tetgen(target / "tetgen", mesh, data / "source/JPhys/tetgen")
    node_map = -np.ones(len(mesh["markers"]), np.int64)
    node_map[: mesh["n_source"]] = np.arange(mesh["n_source"])
    log("Electrophysiology mesh (EP nodes move with their mechanical parents)")
    import meshio

    from cardioforger.core.septum import write_petsc_matrix, write_petsc_vector
    from cardioforger.coupling.feedback import read_conductivity
    from cardioforger.electrical.ep_prepare import read_petsc_matrix, read_petsc_vector

    source_tg = rc.read_tetgen(data)
    fine = meshio.read(data / "source/JPhys/geoFiles/EP.vtu")
    fine_mesh = {
        "points": fine.points,
        "cells": fine.get_cells_type("tetra"),
        "cell_data": {k: v["tetra"] for k, v in fine.cell_data_dict.items()},
    }
    with np.load(data / "prepared/mapping/mapping.npz") as m:
        mapping = {k: m[k] for k in ("reverse_elements", "reverse_points", "reverse_weights")}
    stim_path = data / "source/JPhys/stimFiles/stimulation.acnd"
    stim_lines = stim_path.read_text().splitlines()
    ep = rp.remodel_ep(
        fine_mesh,
        read_petsc_vector(data / "source/JPhys/geoFiles/heart.vec").astype(np.int64),
        mapping,
        source_tg["states"]["original"],
        source_tg["cells"],
        source_tg["labels"],
        {"mesh": mesh, "node_root5": node_map, "cell_root5": mesh["cell_map"]},
        read_conductivity(data / "source/JPhys/materialFiles/materialIntra.def"),
        read_petsc_matrix(data / "source/JPhys/geoFiles/heart.mat"),
        read_petsc_matrix(data / "source/JPhys/geoFiles/heart.mass.mat"),
        np.loadtxt(stim_path, usecols=range(5), ndmin=2),
    )
    report["electrical"] = ep["report"]
    log({"ep": ep["report"]})
    meshio.write(
        target / "geoFiles/EP.vtu",
        meshio.Mesh(
            ep["points"].astype(fine.points.dtype),
            [("tetra", ep["cells"].astype(fine_mesh["cells"].dtype))],
            cell_data={
                k: [np.asarray(v).astype(fine_mesh["cell_data"][k].dtype)]
                for k, v in ep["cell_data"].items()
            },
        ),
        binary=True,
    )
    del fine, fine_mesh
    write_petsc_matrix(target / "geoFiles/heart.mat", ep["stiffness"])
    write_petsc_matrix(target / "geoFiles/heart.mass.mat", ep["mass"])
    write_petsc_vector(target / "geoFiles/heart.vec", ep["nodal_labels"].astype(np.float64))
    lines = [
        " ".join([str(int(node)), *line.split()[1:]])
        for line, node in zip(stim_lines, ep["stimulation_nodes"], strict=True)
    ]
    (target / "stimFiles/stimulation.acnd").write_text("\n".join(lines) + "\n")
    log("Mechanics case and references")
    prepare_case(target / "settings/ultrasound_IV.xml", prepared / "mechanics")
    report["references"] = rp.match_references(
        prepared / "mechanics/case.npz",
        data / "prepared/mechanics/case.npz",
        mesh["cell_map"],
        node_map,
    )
    log("Electrophysiology, feedback and mapping")
    prepare_electrophysiology(target, stage / "source/cell-fixtures", prepared / "electrical")
    prepare_feedback(
        target / "geoFiles/EP.vtu",
        target / "materialFiles/materialIntra.def",
        prepared / "feedback",
    )
    prepare_ep_mapping(
        target / "geoFiles/EP.vtu",
        prepared / "mechanics",
        prepared / "mapping",
        workers=workers,
        reverse=True,
        reverse_policy="minimum-extrapolation",
        reverse_tolerance=reverse_tolerance,
        forward_policy="containing-tissue",
    )
    log("Coarse flow boundaries and valve record")
    flow = prepare_left_heart_boundaries_orifice_disks(prepared / "mechanics")
    save_coarse_flow_geometry(prepared / "coarse-flow.npz", flow)
    # passive valves on the new node ids and re-referenced to the new initial state (the
    # LA push moves nodes, so the valve record's reference fingerprint must be rebuilt)
    report["valves"] = rp.reindex_valves(data / "prepared", prepared, node_map, log=log)
    log("Conduction, AV node, conduction parameters and ECG")
    case_path = prepared / "mechanics/case.npz"
    conduction, av, electrical = (
        prepared / n for n in ("electrical-conduction", "electrical-av", "electrical-main")
    )
    prepare_conduction(prepared / "electrical", case_path, CONFIGS / CONFIG_NAMES[0], conduction)
    prepare_av_node(conduction, case_path, CONFIGS / CONFIG_NAMES[1], av)
    prepare_conduction_parameters(
        av, CONFIGS / CONFIG_NAMES[0], CONFIGS / CONFIG_NAMES[2], electrical
    )
    prepare_real(electrical, prepared / "feedback", prepared / "ecg-main")
    report["coarse_flow_fingerprint"] = flow.fingerprint()
    with np.load(case_path) as case:
        gap, _ = apposition_gap(
            case["initial_position"] * 1e3,
            case["cells"],
            case["parameters"][:, 10].astype(np.int64),
            case["triangles"],
            case["surface_ids"],
            stj_mm=report["stj_height_mm"],
            region_nodes=mesh["la_shift_mm"] >= DISPLACED_MM,
        )
    gap["displaced_region_definition"] = (
        f"root faces whose ray lands on an LA face with a node displaced >= {DISPLACED_MM} mm"
    )
    report["gap_design"] = gap
    report["source"] = str(data)
    report["source_manifest_sha256"] = file_sha256(data / MANIFEST)
    (stage / REPORT).write_text(json.dumps(report, indent=1, default=float) + "\n")
    shutil.copy2(data / MANIFEST, stage / f"source-{MANIFEST}")
    files = _files_sha256(stage)
    manifest = dict(record)
    manifest.update(
        model=_with_suffix(record["model"]),
        anatomy=_with_suffix(record["anatomy"]),
        source_data=portable_path(data),
        source_model=record["model"],
        source_manifest_sha256=report["source_manifest_sha256"],
        preparation_staging_directory=portable_path(stage),
        workers=workers,
        preparation_sha256=_preparation_hashes(),
        configs_sha256={name: file_sha256(CONFIGS / name) for name in CONFIG_NAMES},
        files_sha256=files,
        la_apposition={
            "version": VERSION,
            "report": REPORT,
            "nodes_added": report["nodes"]["added"],
            "cells": report["cells"],
            "gates": report["gates"],
            "options": report["options"],
        },
    )
    manifest["root_continuity"] = {
        **manifest["root_continuity"],
        "case_sha256": files["prepared/mechanics/case.npz"],
        # the re-referenced AV definition (main_model._root6_definition_check)
        "aortic_definition_fingerprint": next(
            v["fingerprint"]
            for v in json.loads((prepared / "valves/valves.json").read_text())["valves"]
            if v["name"] == "aortic"
        ),
        "ep_reverse_mapping_tolerance": {
            "value": reverse_tolerance,
            "note": "explicit, as main-root8",
        },
    }
    (stage / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n")
    stage.rename(output)
    return report
