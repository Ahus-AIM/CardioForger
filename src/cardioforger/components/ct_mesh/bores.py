"""Polygonal vein-entry bores (experimental).

A vein-entry bore is a short tunnel through the atrial wall: its wall carries surface id
``wall_id`` (2401), it meets the cavity surface (132) along a rim closed by a cell-less cap
(``cap_id`` 187, with its cavity closure copy) and the epicardium (160) along an outer mouth.
Every bore is found by its wall id (connected components) and measured from the mesh: axis
from the center of the cavity rim to the center of the outer mouth, length, and the radius of
equal cross-sectional area (polar average of the wall nodes about the axis).

Sizing: with ``vessel_graphs`` (raw centerline graphs: points and radius in mm, edges) each bore
is matched to the graph end nearest its axis, and the prism's inscribed radius is the vessel
radius at entry (largest graph radius within ``entry_window_mm`` of that end) plus
``margin_mm``; without graphs the prism keeps the measured cross-sectional area. Gates fail the
build with a named ``BoreGateError`` instead of shrinking a bore: polygon diameter at most
``max_span_fraction`` of the local wall span, polygon at least ``valve_clearance_mm`` from any
valve ring (labels 34-37) and at least ``min_web_mm`` of wall between neighboring polygons.

Construction: the bore is rebuilt as a straight prism with a regular N-gon cross-section on the
same axis (``sides``: fixed, or N = clamp(round(circumference / local target), 8, 10)).
Each corner line ends on the old cavity and epicardial surfaces; rings of N nodes are spaced at
about the polygon edge along the axis and each wall quad is split into two triangles. The atrial
tissue within ``zone_mm`` of the bore is removed; the cavity and epicardial patches of that zone
are re-triangulated between the zone border and the new rings, the zone is filled by TetGen
(boundary kept) and then re-meshed by MMG at the local target size with the prism wall held
fixed (required triangles), the rings and the cap kept exactly. The cap is rebuilt as an ear-
clipped N-gon with its surface id, its closure copy and its orientation.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from . import cap_rims as C
from . import joint_remesh as J


@dataclass
class BoreParameters:
    wall_id: int = 2401
    cap_id: int = 187
    cavity_id: int = 132
    exterior_id: int = 160
    sides: int | None = None  # None: clamp(round(circumference / target), sides_min, sides_max)
    sides_min: int = 8
    sides_max: int = 10
    zone_mm: float = 2.5  # tissue within this distance of the bore surface is rebuilt
    remesh_margin_mm: float = 1.5  # MMG re-meshes this much beyond the rebuilt zone
    shell_mm: tuple = (3.0, 8.0)  # local target: median tet edge in this shell around the bore
    hausd_mm: float = 0.1
    loft_loops: int = 2  # intermediate loops between the zone border and each new ring
    debug_dir: str | None = None
    # sizing from the received vessel (only with vessel_graphs)
    vessel_graphs: tuple = ()  # raw centerline graphs (npz: points mm, radius mm, edges)
    margin_mm: float = 0.15  # inscribed radius = vessel outer radius in the bore + margin
    host_web_mm: float = 2.0  # wall between the polygon and the end of its host wall tissue
    valve_clearance_mm: float = 2.0  # polygon to the nearest valve-ring node (labels 34-37)
    valve_labels: tuple = (34, 35, 36, 37)
    min_web_mm: float = 1.0  # wall between neighboring polygons
    max_shift_mm: float = 0.10  # center displacement allowed to pass a web gate (margin - 0.05)
    min_vessel_clearance_mm: float = 0.05  # margin left after a center displacement
    end_match_mm: float = 10.0  # a bore's vessel: the graph end nearest its center, this close


class BoreGateError(ValueError):
    """A bore sized by rule fails a gate; the build stops instead of shrinking the bore."""

    def __init__(self, gate, message, numbers):
        super().__init__(f"bore gate {gate}: {message}")
        self.gate, self.numbers = gate, numbers


# ---------------------------------------------------------------- geometry helpers


def _basis(a):
    t = np.array([1.0, 0, 0]) if abs(a[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(a, t)
    u /= np.linalg.norm(u)
    return u, np.cross(a, u)


def _ordered_loop(edges):
    loops = C._loops(edges)
    if len(loops) != 1:
        raise ValueError(f"expected one loop, found {len(loops)}")
    return loops[0]


def _angles(x, centre, u, v):
    d = x - centre
    return np.arctan2(d @ v, d @ u)


def _orient_ccw(loop, x, centre, u, v):
    """Loop counter-clockwise about +a (u, v basis), starting at its smallest angle."""
    ang = np.unwrap(_angles(x[loop], centre, u, v))
    if ang[-1] < ang[0]:
        loop = loop[::-1]
        ang = np.unwrap(_angles(x[loop], centre, u, v))
    k = int(np.argmin(np.mod(_angles(x[loop], centre, u, v), 2 * np.pi)))
    return list(loop[k:]) + list(loop[:k])


def _project(points, tri):
    """Points projected onto the plane of their nearest triangle (by centroid)."""
    cen = tri.mean(1)
    _, j = cKDTree(cen).query(points, k=3)
    out = []
    for p, js in zip(points, j, strict=True):
        best = None
        for t in tri[js]:
            n = np.cross(t[1] - t[0], t[2] - t[0])
            n /= np.linalg.norm(n)
            q = p - ((p - t[0]) @ n) * n
            d = np.linalg.norm(q - t.mean(0))
            if best is None or d < best[0]:
                best = (d, q)
        out.append(best[1])
    return np.array(out)


def _segments_cross(p, q, r, s):
    def cr(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    return (cr(p, q, r) * cr(p, q, s) < 0) and (cr(r, s, p) * cr(r, s, q) < 0)


def annulus(outer, inner, x, normal):
    """Triangles of the region between two closed loops, by ear clipping of the bridged
    polygon in the plane normal to ``normal`` (no new points)."""
    n = normal / np.linalg.norm(normal)
    u, v = _basis(n)
    c = x[inner].mean(0)

    def flat(ids):
        d = x[ids] - c
        return np.c_[d @ u, d @ v]

    def signed(q):
        return 0.5 * np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1])

    outer, inner = list(outer), list(inner)
    if signed(flat(outer)) < 0:
        outer = outer[::-1]
    if signed(flat(inner)) > 0:
        inner = inner[::-1]
    po, pi = flat(outer), flat(inner)
    edges = [(po[k], po[(k + 1) % len(po)]) for k in range(len(po))]
    edges += [(pi[k], pi[(k + 1) % len(pi)]) for k in range(len(pi))]
    best = None
    for i in range(len(po)):
        for j in range(len(pi)):
            d = np.linalg.norm(po[i] - pi[j])
            if best is not None and d >= best[0]:
                continue
            if any(
                _segments_cross(po[i], pi[j], a, b)
                for a, b in edges
                if min(np.abs(a - po[i]).sum(), np.abs(b - po[i]).sum(),
                       np.abs(a - pi[j]).sum(), np.abs(b - pi[j]).sum()) > 1e-12
            ):  # fmt: skip
                continue
            best = (d, i, j)
    if best is None:
        raise ValueError("no bridge between the patch border and the bore ring")
    _, i, j = best
    poly = outer[: i + 1] + inner[j:] + inner[: j + 1] + outer[i:]
    t = C.ear_clip(flat(poly))
    tri = np.asarray(poly)[t]
    tri = tri[(tri[:, 0] != tri[:, 1]) & (tri[:, 1] != tri[:, 2]) & (tri[:, 0] != tri[:, 2])]
    return tri


# ---------------------------------------------------------------- measurement


def find_bores(mesh, prm: BoreParameters, reuse=None):
    """Wall-id components with their cavity rim, outer mouth, cap and measured geometry.
    ``reuse``: the ``mesh_reuse.MeshReuse`` of this mesh (computed once, read-only)."""
    if reuse is not None:
        return reuse.bores(mesh, prm)
    return _measure_bores(mesh, prm, J.constraints(mesh), C.caps(mesh))


def _measure_bores(mesh, prm, cons, caps):
    x = mesh["nodes"] * 1e3
    bt, br = cons["btri"], cons["bref"]
    wall = bt[br == prm.wall_id]
    n = len(x)
    e = C._edges(wall)
    g = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    _, comp = connected_components(g, directed=False)
    cav_e = {tuple(t) for t in C._edges(bt[br == prm.cavity_id])}
    ext_e = {tuple(t) for t in C._edges(bt[br == prm.exterior_id])}
    all_caps = [c for c in caps if c["surface_id"] == prm.cap_id]
    out = []
    for cc in np.unique(comp[wall[:, 0]]):
        faces = wall[comp[wall[:, 0]] == cc]
        we = {tuple(t) for t in C._edges(faces)}
        rim = np.array(sorted(we & cav_e), np.int64)
        mouth = np.array(sorted(we & ext_e), np.int64)
        inner, outer = _ordered_loop(rim), _ordered_loop(mouth)
        c_in, c_out = C._loop_centre(x, inner), C._loop_centre(x, outer)
        a = c_out - c_in
        length = float(np.linalg.norm(a))
        a /= length
        u, v = _basis(a)
        vs = np.unique(faces)
        d = x[vs] - c_in
        r = np.linalg.norm(d - np.outer(d @ a, a), axis=1)
        th = np.arctan2(d @ v, d @ u)
        bins = np.minimum(((th + np.pi) / (2 * np.pi) * 36).astype(int), 35)
        r2 = np.array(
            [np.mean(r[bins == k] ** 2) if (bins == k).any() else np.nan for k in range(36)]
        )
        area = float(0.5 * np.nansum(r2) * 2 * np.pi / 36 * 36 / np.isfinite(r2).sum())
        cap = [c for c in all_caps if set(np.unique(c["rim"]).tolist()) == set(inner)]
        if len(cap) != 1:
            raise ValueError("bore rim is not closed by exactly one cap")
        out.append(
            dict(
                wall_faces=faces, inner=inner, outer=outer, cap=cap[0], c_in=c_in, c_out=c_out,
                axis=a, u=u, v=v, length_mm=length, area_mm2=area,
                radius_mm=float(np.sqrt(area / np.pi)),
            )
        )  # fmt: skip
    return out


# ---------------------------------------------------------------- sizing by rule


def _segment_distance(q, a, b):
    d = b - a
    t = np.clip((q - a) @ d / (d @ d), 0.0, 1.0)
    return np.linalg.norm(q - (a + np.outer(t, d) if q.ndim == 2 else a + t * d), axis=-1)


def graph_ends(graph):
    """Degree-1 nodes of a centerline graph and the connected-component label of every node."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    e = np.asarray(graph["edges"])
    n = len(graph["points"])
    deg = np.bincount(e.ravel(), minlength=n)
    adj = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    return np.flatnonzero(deg == 1), connected_components(adj, directed=False)[1]


def match_vessel_ends(bores, graphs, max_mm=10.0):
    """Each bore's vessel: the graph end (degree-1 node) nearest the bore center (midpoint of
    the wall axis), within ``max_mm``, no end shared between bores. Returns per bore
    ``(graph index, component nodes, end node, distance)``; a named ``vessel_match`` error
    otherwise."""
    ends = []
    for gi, g in enumerate(graphs):
        e, comp = graph_ends(g)
        ends += [(gi, int(k), comp) for k in e]
    if not ends:
        raise BoreGateError("vessel_match", "the vessel graphs have no ends", {})
    pts = np.array([graphs[gi]["points"][k] for gi, k, _ in ends])
    out, used = [], {}
    for i, b in enumerate(bores):
        c = 0.5 * (b["c_in"] + b["c_out"])
        d = np.linalg.norm(pts - c, axis=1)
        j = int(np.argmin(d))
        where = np.round(b["c_in"], 1).tolist()
        if d[j] > max_mm:
            raise BoreGateError(
                "vessel_match", f"nearest vessel end {d[j]:.2f} mm from the bore at {where} "
                f"(limit {max_mm} mm)", {"end_distance_mm": float(d[j])},
            )  # fmt: skip
        if j in used:
            raise BoreGateError(
                "vessel_match", f"bores {used[j]} and {i} share the vessel end nearest to "
                f"them (at {np.round(pts[j], 1).tolist()})", {"end_distance_mm": float(d[j])},
            )  # fmt: skip
        used[j] = i
        gi, k, comp = ends[j]
        out.append((gi, np.flatnonzero(comp == comp[k]), k, float(d[j])))
    return out


def vessel_in_bore(bore, graphs, match=None):
    """The vessel a bore receives: the graph whose centerline points lie inside the bore (axial
    position within the bore length, distance from the axis below the measured bore radius),
    with the most such points. Its radius in the bore is the largest graph radius there (graph
    radii are the outer radii the seating places, ``coronary_graph.graphs_from_tree_json``); a
    named error when no vessel runs through the bore."""
    best = None
    cands = (
        [(gi, np.arange(len(g["points"]))) for gi, g in enumerate(graphs)]
        if match is None
        else [(match[0], match[1])]
    )  # with ``match`` (``match_vessel_ends``): only the matched end's component
    for gi, nodes in cands:
        g = graphs[gi]
        d = np.asarray(g["points"])[nodes] - bore["c_in"]
        s = d @ bore["axis"]
        perp = np.linalg.norm(d - np.outer(s, bore["axis"]), axis=1)
        inside = np.zeros(len(g["points"]), bool)
        inside[nodes] = (s >= 0) & (s <= bore["length_mm"]) & (perp < bore["radius_mm"])
        perp_all = np.full(len(g["points"]), np.inf)
        perp_all[nodes] = perp
        perp = perp_all
        if inside.any() and (best is None or inside.sum() > best[1]):
            r = np.asarray(g["radius"])[inside]
            best = (
                gi,
                int(inside.sum()),
                float(r.max()),
                float(r.min()),
                float(perp[inside].max()),
            )
            best_pts = (np.asarray(g["points"])[inside], r)
    if best is None:
        raise BoreGateError(
            "vessel_match", f"no vessel centreline runs through the bore at "
            f"{np.round(bore['c_in'], 1).tolist()}", {},
        )  # fmt: skip
    gi, n, rmax, rmin, off = best
    pts = best_pts[0]
    angle = 0.0
    if len(pts) >= 2:  # raw vessel direction in the bore (principal axis of its points)
        w = np.linalg.svd(pts - pts.mean(0))[2][0]
        angle = float(np.degrees(np.arccos(min(1.0, abs(w @ bore["axis"])))))
    return dict(vessel_graph=gi, points_in_bore=n, vessel_radius_mm=rmax,
                vessel_radius_min_mm=rmin, vessel_axis_offset_mm=off, vessel_angle_deg=angle,
                vessel_points=best_pts[0], vessel_point_radii=best_pts[1])  # fmt: skip


def vessel_fit(plan, c_in, c_out):
    """Smallest clearance between the vessel's cross-sections (centerline points in the bore
    with their radii) and the polygon's inscribed circle about the (displaced) axis, in mm: the
    seating's alignment gate on the seated vessel (the build gates the radius only)."""
    a = (c_out - c_in) / np.linalg.norm(c_out - c_in)
    d = plan["vessel_points"] - c_in
    perp = np.linalg.norm(d - np.outer(d @ a, a), axis=1)
    return float(np.min(plan["inscribed_radius_mm"] - perp - plan["vessel_point_radii"]))


def polygon_for(radius_mm, target_mm, prm: BoreParameters):
    """Regular N-gon for a vessel of outer radius ``radius_mm``: inscribed radius = radius +
    margin, N = clamp(round(circumference / target), sides_min, sides_max) (or ``sides``);
    returns (N, inscribed, circumradius, edge)."""
    r_in = radius_mm + prm.margin_mm
    n = prm.sides or int(np.clip(round(2 * np.pi * r_in / target_mm), prm.sides_min, prm.sides_max))
    R = r_in / np.cos(np.pi / n)
    return n, float(r_in), float(R), float(2 * R * np.sin(np.pi / n))


def wall_border_nodes(mesh, wall_label, prm: BoreParameters):
    """Nodes where the bore's host wall tissue ends: nodes of ``wall_label`` cells that are
    shared with a cell of another label or lie on a surface other than the cavity, the
    epicardium, the bore walls and their caps."""
    cells, labels = mesh["cells"], mesh["labels"]
    own = np.zeros(len(mesh["nodes"]), bool)
    own[cells[labels == wall_label]] = True
    other = np.zeros_like(own)
    other[cells[labels != wall_label]] = True
    keep = ~np.isin(mesh["surface_ids"], (prm.cavity_id, prm.exterior_id, prm.wall_id, prm.cap_id))
    surf = np.zeros_like(own)
    surf[mesh["triangles"][keep & ~np.asarray(mesh["closure_copy"], bool)]] = True
    return np.flatnonzero(own & (other | surf))


def _axis_samples(c_in, c_out, k=9):
    return c_in + np.linspace(0, 1, k)[:, None] * (c_out - c_in)


def _webs(x, border, valve, c_in, c_out, R):
    """(host web, nearest host-border point, valve clearance, nearest valve point) of a polygon
    of circumradius R about the axis segment c_in..c_out."""
    sa = _axis_samples(c_in, c_out)
    out = []
    for pts in (border, valve):
        if len(pts) == 0:
            out += [float("inf"), None]
            continue
        d, j = cKDTree(x[pts]).query(sa)
        k = int(np.argmin(d))
        out += [float(d[k]) - R, x[pts][j[k]]]
    return out


def gate_plan(mesh, bores, plans, prm: BoreParameters):
    """Host-web, valve-clearance and neighbour-web gates of the planned polygons before
    construction. When a web or clearance gate fails, the polygon center may be displaced
    perpendicular to the axis, away from the limiting point, by at most ``max_shift_mm``
    (the vessel then keeps a clearance of margin minus displacement); the plan's ``shift`` is
    set. Returns the per-bore numbers (with the ungated ``span_fraction`` diagnostic), raises
    ``BoreGateError`` on the first failure."""
    x = mesh["nodes"] * 1e3
    cells, labels = mesh["cells"], mesh["labels"]
    valve = np.unique(cells[np.isin(labels, prm.valve_labels)])
    numbers = []
    for b, pl in zip(bores, plans, strict=True):
        if b.get("virtual"):
            wl = b["host_label"]
        else:
            own = np.isin(cells, np.unique(b["wall_faces"])).any(1)
            wl = int(np.bincount(labels[own]).argmax())
        border = wall_border_nodes(mesh, wl, prm)
        R = pl["circumradius_mm"]
        a = b["c_out"] - b["c_in"]
        a = a / np.linalg.norm(a)
        shift = np.zeros(3)
        hw, hp, vc, vp = _webs(x, border, valve, b["c_in"], b["c_out"], R)
        need = max(prm.host_web_mm - hw, prm.valve_clearance_mm - vc, 0.0)
        if need > 0 and need <= prm.max_shift_mm:
            lim = hp if prm.host_web_mm - hw >= prm.valve_clearance_mm - vc else vp
            d = b["c_in"] - lim
            d = d - (d @ a) * a
            # the deficit plus 1 micrometre, so the gate does not fail on rounding
            shift = min(need + 1e-3, prm.max_shift_mm) * d / np.linalg.norm(d)
            hw, hp, vc, vp = _webs(x, border, valve, b["c_in"] + shift, b["c_out"] + shift, R)
        disp = float(np.linalg.norm(shift))
        # radius condition: the vessel's outer radius over the bore length fits the inscribed
        # circle with the margin left after the displacement (its alignment is the seating's)
        fit = (
            pl["inscribed_radius_mm"] - pl["vessel_radius_mm"] - disp
            if "vessel_radius_mm" in pl
            else None
        )
        n = dict(
            host_web_mm=hw, valve_clearance_mm=vc, shift_mm=disp,
            shift=shift.tolist(), vessel_clearance_mm=fit,
            wall_span_mm=2 * (hw + R), span_fraction=R / (hw + R),  # diagnostic, not gated
        )  # fmt: skip
        pl["shift"] = shift
        numbers.append(n)
        where = np.round(b["c_in"], 1).tolist()
        if hw < prm.host_web_mm:
            raise BoreGateError(
                "host_web", f"{hw:.2f} mm of host wall between the polygon and the end of its "
                f"wall tissue (limit {prm.host_web_mm} mm, displacement {disp:.2f} of at most "
                f"{prm.max_shift_mm} mm) at {where}", n,
            )  # fmt: skip
        if fit is not None and fit < prm.min_vessel_clearance_mm:
            raise BoreGateError(
                "vessel_fit", f"{fit:.3f} mm between the vessel radius and the inscribed circle "
                f"after the displacement (limit {prm.min_vessel_clearance_mm} mm) at {where}", n,
            )  # fmt: skip
        if vc < prm.valve_clearance_mm:
            raise BoreGateError(
                "valve_clearance", f"polygon {vc:.2f} mm from a valve ring (limit "
                f"{prm.valve_clearance_mm} mm, displacement {disp:.2f} of at most "
                f"{prm.max_shift_mm} mm) at {where}", n,
            )  # fmt: skip
    for i in range(len(bores)):
        webs = []
        for j in range(len(bores)):
            if i == j:
                continue
            si, sj = plans[i]["shift"], plans[j]["shift"]
            pi = _axis_samples(bores[i]["c_in"] + si, bores[i]["c_out"] + si)
            pj = _axis_samples(bores[j]["c_in"] + sj, bores[j]["c_out"] + sj)
            d = float(cKDTree(pj).query(pi)[0].min())
            webs.append(d - plans[i]["circumradius_mm"] - plans[j]["circumradius_mm"])
        numbers[i]["neighbour_web_mm"] = float(min(webs)) if webs else float("inf")
        if numbers[i]["neighbour_web_mm"] < prm.min_web_mm:
            raise BoreGateError(
                "neighbour_web", f"{numbers[i]['neighbour_web_mm']:.2f} mm of wall between "
                f"neighbouring bores (limit {prm.min_web_mm} mm) at "
                f"{np.round(bores[i]['c_in'], 1).tolist()}", numbers[i],
            )  # fmt: skip
    return numbers


def load_graphs(entries):
    """``vessel_graphs`` entries (dicts with ``path`` and ``sha256``, paths already resolved) as
    graph dicts; a hash mismatch is an error."""
    import hashlib

    out = []
    for e in entries:
        with open(e["path"], "rb") as f:
            h = hashlib.sha256(f.read()).hexdigest()
        if h != e["sha256"]:
            raise ValueError(f"hash mismatch: vessel graph {e['path']}")
        g = np.load(e["path"])
        out.append({k: g[k] for k in ("points", "radius", "edges")})
    return out


def local_target(mesh, nodes, shell_mm):
    x = mesh["nodes"] * 1e3
    c = mesh["cells"]
    d = cKDTree(x[nodes]).query(x[c].mean(1))[0]
    shell = (d > shell_mm[0]) & (d < shell_mm[1])
    return float(np.median(C._tet_edge_len(x, c)[shell]))


# ---------------------------------------------------------------- construction


def _axial_hits(origins, a, tri, fallback):
    """Axial parameter s where each line ``origins[k] + s a`` meets the triangles ``tri``
    (k x 3 x 3 coordinates), the hit nearest ``fallback[k]``; ``fallback`` where none. A polygon
    larger than the old bore must start and end on the old cavity and epicardial surfaces at its
    own radius, not at the axial heights of the old (smaller) rim."""
    a0, e1, e2 = tri[:, 0], tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    h = np.cross(a, e2)
    det = np.einsum("ij,ij->i", e1, h)
    ok = np.abs(det) > 1e-12
    out = np.array(fallback, float)
    for k, o in enumerate(origins):
        s_ = o - a0
        uu = np.einsum("ij,ij->i", s_, h) / np.where(ok, det, 1)
        q = np.cross(s_, e1)
        vv = (q @ a) / np.where(ok, det, 1)
        t = np.einsum("ij,ij->i", e2, q) / np.where(ok, det, 1)
        hit = ok & (uu >= -1e-9) & (vv >= -1e-9) & (uu + vv <= 1 + 1e-9)
        if hit.any():
            out[k] = t[hit][np.argmin(np.abs(t[hit] - fallback[k]))]
    return out


def _orient_faces(x, cells, faces):
    """Faces oriented outward of the single tet that owns each (boundary faces).

    Only the tets that touch a node of the faces can own one, so only those are indexed (their
    order is kept: the owners and their node order are those of an index over every tet)."""
    faces = np.asarray(faces)
    if len(faces):
        touching = np.flatnonzero(np.isin(cells, np.unique(faces)).any(1))
        cells = cells[touching]
    owner = {}
    for t, cell in enumerate(cells):
        for f in J._FACES:
            owner.setdefault(tuple(sorted(cell[list(f)])), []).append((t, cell[list(f)]))
    out = []
    for f in faces:
        own = owner.get(tuple(sorted(f)))
        if not own or len(own) != 1:
            raise ValueError("new surface face is not a boundary face of exactly one tet")
        out.append(own[0][1])
    return np.array(out, np.int64)


def rebuild_bore(mesh, bore, prm: BoreParameters, target, plan=None):
    """Replace one bore by its polygonal prism; returns (mesh, report, prism node ids). With
    ``plan`` (``sides``, ``circumradius_mm``, ``zone_mm``) the polygon is sized by rule; without
    it the polygon keeps the measured cross-sectional area."""
    import tetgen

    x = mesh["nodes"] * 1e3
    cells, labels = mesh["cells"], mesh["labels"]
    tri, sid = mesh["triangles"], mesh["surface_ids"]
    a, u, v, c_in = bore["axis"], bore["u"], bore["v"], bore["c_in"]
    if plan is None:
        n_sides = prm.sides or int(
            np.clip(round(2 * np.pi * bore["radius_mm"] / target), prm.sides_min, prm.sides_max)
        )
        R = float(np.sqrt(2 * bore["area_mm2"] / (n_sides * np.sin(2 * np.pi / n_sides))))
        zone_mm = prm.zone_mm
    else:
        n_sides, R, zone_mm = plan["sides"], plan["circumradius_mm"], plan["zone_mm"]
        c_in = c_in + np.asarray(plan.get("shift", np.zeros(3)))  # placement displacement
    edge = 2 * R * np.sin(np.pi / n_sides)
    cons = J.constraints(mesh)
    bt, br = cons["btri"], cons["bref"]
    virtual = bore.get("virtual", False)  # drilled into intact wall (``drill``)
    if virtual:  # zone: host tets with a node within R + zone_mm of the axis segment
        d = x - c_in
        sx = np.clip(d @ a, 0.0, bore["length_mm"])
        dn = np.linalg.norm(d - np.outer(sx, a), axis=1) - R
        wall_label = bore["host_label"]
        host = labels == wall_label
        if bore.get("host_groups") and "groups" in mesh:
            host &= np.isin(mesh["groups"], bore["host_groups"])
        zone = (dn[cells] < zone_mm).any(1) & host
    else:  # zone: tets with a node within zone_mm of the bore wall
        wall_nodes = np.unique(bore["wall_faces"])
        dn = cKDTree(x[wall_nodes]).query(x)[0]
        wall_label = np.bincount(labels[np.isin(cells, wall_nodes).any(1)]).argmax()
        zone = (dn[cells] < zone_mm).any(1) & (labels == wall_label)  # other tissue stays
    req = np.zeros(len(x), bool)
    req[cons["req_v"]] = True
    if not virtual:
        req[np.unique(bore["cap"]["rim"])] = False
    if req[np.unique(cells[zone])].any():
        raise ValueError("bore zone touches another required vertex")
    # zone boundary faces
    zc = cells[zone]
    f = np.concatenate([zc[:, list(k)] for k in J._FACES])
    key = np.sort(f, 1)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    bnd = f[cnt[inv.ravel()] == 1]
    bkey = {tuple(sorted(t)) for t in bnd}
    face_ref = {tuple(sorted(t)): r for t, r in zip(bt, br, strict=True)}
    refs = np.array([face_ref.get(tuple(sorted(t)), 0) for t in bnd])
    # zone boundary faces shared with a kept tet are the interface with the kept tissue
    kc = cells[~zone]
    kept_faces = {tuple(t) for t in np.sort(np.concatenate([kc[:, list(k)] for k in J._FACES]), 1)}
    shared = np.array([tuple(sorted(t)) in kept_faces for t in bnd])
    interface = bnd[shared]
    on_mesh_boundary = ~shared
    bad = set(np.unique(refs[on_mesh_boundary]).tolist()) - {
        prm.wall_id, prm.cavity_id, prm.exterior_id,
    }  # fmt: skip
    if bad:
        raise ValueError(f"bore zone reaches surfaces {sorted(bad)}")
    if not virtual and (refs == prm.wall_id).sum() != len(bore["wall_faces"]):
        raise ValueError("bore zone does not contain the whole bore wall")
    # border loops of the cavity and epicardial patches of the zone
    patch = {}
    for name, ref, rim in (
        ("cav", prm.cavity_id, bore["inner"]),
        ("ext", prm.exterior_id, bore["outer"]),
    ):
        pf = bnd[refs == ref]
        if not len(pf):
            raise BoreGateError("drill", f"the bore zone has no {name} surface", {})
        ue, ce = np.unique(C._edges(pf), axis=0, return_counts=True)
        border = ue[ce == 1]
        rim = [] if rim is None else rim
        rim_e = {tuple(sorted((rim[i], rim[(i + 1) % len(rim)]))) for i in range(len(rim))}
        outer_e = np.array([e for e in map(tuple, border) if e not in rim_e], np.int64)
        patch[name] = dict(faces=pf, loop=_ordered_loop(outer_e))
    # corner lines; each ends at the axial position of the old rim (cavity) and mouth
    # (epicardium) at its angle, so the new rings follow the two feature lines
    ang = 2 * np.pi * np.arange(n_sides) / n_sides
    dirs = np.outer(np.cos(ang), u) + np.outer(np.sin(ang), v)

    def axial_at(loop):
        d = x[loop] - c_in
        th = np.mod(np.arctan2(d @ v, d @ u), 2 * np.pi)
        o = np.argsort(th)
        return np.interp(ang, th[o], (d @ a)[o], period=2 * np.pi)

    if virtual:  # corners where their lines meet the cavity and the outer surface patches
        g_in, g_out = np.full(n_sides, 0.5), np.full(n_sides, bore["length_mm"])
        s_in = _axial_hits(c_in + R * dirs, a, x[patch["cav"]["faces"]], g_in)
        s_out = _axial_hits(c_in + R * dirs, a, x[patch["ext"]["faces"]], g_out)
        miss = int((s_in == g_in).sum() + (s_out == g_out).sum())
        if miss or (s_out <= s_in).any():
            raise BoreGateError("drill", f"{miss} corner lines miss the cavity or outer surface "
                                f"at {np.round(c_in, 1).tolist()}", dict(missing=miss))  # fmt: skip
        bore = dict(bore, c_out=c_in + float(np.mean(s_out)) * a)
    else:
        s_in, s_out = axial_at(bore["inner"]), axial_at(bore["outer"])
    if (
        plan is not None and not virtual
    ):  # sized polygon: corners where their lines meet the surface patches
        s_in = _axial_hits(c_in + R * dirs, a, x[patch["cav"]["faces"]], s_in)
        s_out = _axial_hits(c_in + R * dirs, a, x[patch["ext"]["faces"]], s_out)
    p_in = c_in + np.outer(s_in, a) + R * dirs
    p_out = c_in + np.outer(s_out, a) + R * dirs
    n_seg = max(1, round(float(np.mean(np.linalg.norm(p_out - p_in, axis=1))) / edge))
    rings = np.stack([p_in + (p_out - p_in) * s for s in np.linspace(0, 1, n_seg + 1)])
    # PLC: interface (old nodes) + loft patches + prism wall
    base = len(x)
    ring_ids = base + np.arange(rings.shape[0] * n_sides).reshape(rings.shape[0], n_sides)
    xa = np.vstack([x, rings.reshape(-1, 3)])
    wall = []
    for j in range(n_seg):
        for k in range(n_sides):
            k1 = (k + 1) % n_sides
            q = (ring_ids[j, k], ring_ids[j, k1], ring_ids[j + 1, k1], ring_ids[j + 1, k])
            wall += [(q[0], q[1], q[2]), (q[0], q[2], q[3])] if (j + k) % 2 else [
                (q[0], q[1], q[3]), (q[1], q[2], q[3])
            ]  # fmt: skip
    wall = np.array(wall, np.int64)
    lofts = {}
    for name, ring, centre, s_end in (
        ("cav", ring_ids[0], c_in, s_in),
        ("ext", ring_ids[-1], bore["c_out"], s_out),
    ):
        pf = patch[name]["faces"]
        # an offset ring half an edge outside the corner ring, on the old surface: the strip
        # between them keeps the patch triangulation from cutting across the prism wall
        off = _project(c_in + np.outer(s_end, a) + (R + 0.5 * edge) * dirs, x[pf])
        off_ids = len(xa) + np.arange(n_sides)
        xa = np.vstack([xa, off])
        strip = []
        for k in range(n_sides):
            k1 = (k + 1) % n_sides
            strip += [(ring[k], ring[k1], off_ids[k1]), (ring[k], off_ids[k1], off_ids[k])]
        lo = _orient_ccw(patch[name]["loop"], xa, centre, u, v)
        nrm = np.cross(x[pf[:, 1]] - x[pf[:, 0]], x[pf[:, 2]] - x[pf[:, 0]]).sum(0)
        lofts[name] = np.r_[np.array(strip, np.int64), annulus(lo, list(off_ids), xa, nrm)]
    plc = np.concatenate([interface, lofts["cav"], lofts["ext"], wall])
    used, loc = np.unique(plc, return_inverse=True)
    if prm.debug_dir:
        np.savez(
            Path(prm.debug_dir) / f"plc_{c_in[0]:.1f}.npz", x=xa[used], f=loc.reshape(-1, 3),
            part=np.repeat(
                [0, 1, 2, 3], [len(interface), len(lofts["cav"]), len(lofts["ext"]), len(wall)]
            ),
        )  # fmt: skip
    # an interior node of the zone that is not on the PLC is dropped (it is re-meshed)
    nodes_t, elems = tetgen.TetGen(xa[used], loc.reshape(-1, 3).astype(np.int32)).tetrahedralize(
        switches="pYq1.4Q"
    )[:2]
    nodes_t, elems = np.asarray(nodes_t), np.asarray(elems, np.int64)
    if len(elems) == 0:
        raise ValueError("TetGen produced no tets for the bore zone")
    gid = np.r_[used, len(xa) + np.arange(len(nodes_t) - len(used))]
    xb = np.vstack([xa, nodes_t[len(used) :]])
    new_cells = gid[elems]
    p = xb[new_cells]
    neg = (
        np.einsum("ij,ij->i", np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), p[:, 3] - p[:, 0]) < 0
    )
    new_cells[neg] = new_cells[neg][:, [0, 2, 1, 3]]
    # assemble: kept tets + new tets; triangles without the zone's old faces, cap and copies
    zone_label = int(np.bincount(labels[zone]).argmax())
    cells2 = np.vstack([cells[~zone], new_cells])
    labels2 = np.r_[labels[~zone], np.full(len(new_cells), zone_label)]
    drop = np.array([tuple(sorted(t)) in bkey for t in tri])
    if not virtual:
        drop[bore["cap"]["triangles"]] = True
        drop[bore["cap"]["twins"]] = True
    keep = ~drop
    surf = []
    for faces, ref in (
        (lofts["cav"], prm.cavity_id),
        (lofts["ext"], prm.exterior_id),
        (wall, prm.wall_id),
    ):
        if ref == 1:  # untagged outer boundary (aortic root): no surface triangles
            surf.append((np.zeros((0, 3), np.int64), ref))
            continue
        o = _orient_faces(xb, new_cells, faces)
        surf.append((o[:, [0, 2, 1]] if ref in J.INTO_TISSUE else o, ref))
    if virtual:  # the cap stands in for the cavity patch it opens: wound like that surface
        old_cap = np.array(
            [t for t in tri[(sid == prm.cavity_id) & ~mesh["closure_copy"].astype(bool)]
             if tuple(sorted(t)) in bkey]
        )  # fmt: skip
        twin_ids = bore["twin_ids"]
    else:
        old_cap = tri[bore["cap"]["triangles"]]
        twin_ids = bore["cap"]["twin_ids"]
    nrm = np.cross(x[old_cap[:, 1]] - x[old_cap[:, 0]], x[old_cap[:, 2]] - x[old_cap[:, 0]]).sum(0)
    disk = C.disk_from_loop(xb, list(ring_ids[0]), nrm)
    tris = [tri[keep]] + [s[0] for s in surf] + [disk] * (1 + len(twin_ids))
    ids = [sid[keep]] + [np.full(len(s[0]), s[1]) for s in surf]
    ids += [np.full(len(disk), prm.cap_id)] + [np.full(len(disk), t) for t in twin_ids]
    copy = [mesh["closure_copy"][keep].astype(bool)] + [np.zeros(len(s[0]), bool) for s in surf]
    copy += [np.zeros(len(disk), bool)] + [np.ones(len(disk), bool)] * len(twin_ids)
    used_nodes = np.unique(
        np.r_[cells2.ravel(), np.concatenate(tris).ravel(), mesh["vessel_end_nodes"]]
    )
    remap = -np.ones(len(xb), np.int64)
    remap[used_nodes] = np.arange(len(used_nodes))
    out = dict(
        nodes=xb[used_nodes] * 1e-3,
        cells=remap[cells2],
        labels=labels2,
        triangles=remap[np.concatenate(tris)],
        surface_ids=np.concatenate(ids),
        closure_copy=np.concatenate(copy),
        vessel_end_nodes=remap[np.asarray(mesh["vessel_end_nodes"])],
    )
    if "groups" in mesh:
        g = mesh["groups"][zone]
        out["groups"] = np.r_[mesh["groups"][~zone], np.full(len(new_cells), g[0], dtype=g.dtype)]
    prism = remap[ring_ids.ravel()]
    inscribed = R * np.cos(np.pi / n_sides)
    rep = dict(
        centre_in_mm=c_in.round(3).tolist(),
        centre_out_mm=bore["c_out"].round(3).tolist(),
        axis=a.round(4).tolist(),
        length_mm=float(np.mean(s_out - s_in)) if virtual else bore["length_mm"],
        radius_mm=bore["radius_mm"],
        area_mm2=bore["area_mm2"],
        target_mm=target,
        sides=n_sides,
        circumradius_mm=R,
        inscribed_radius_mm=float(inscribed),
        polygon_edge_mm=float(edge),
        rings=n_seg + 1,
        zone_mm=float(zone_mm),
        zone_tets=int(zone.sum()),
        new_tets=len(new_cells),
    )
    return out, rep, prism


def measure_prism(mesh, prism, n_sides, bore_rep):
    """Regularity, area and axis/centre shift of a built prism (rings of n_sides nodes)."""
    x = mesh["nodes"] * 1e3
    rings = x[prism].reshape(-1, n_sides, 3)
    a = np.array(bore_rep["axis"])
    u, v = _basis(a)
    area, edges, circ = [], [], []
    for r in rings:
        c = r.mean(0)
        q = np.c_[(r - c) @ u, (r - c) @ v]
        area.append(
            0.5 * abs(np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1]))
        )
        edges.append(np.linalg.norm(q - np.roll(q, -1, 0), axis=1))
        circ.append(np.linalg.norm(q, axis=1))
    edges, circ = np.array(edges), np.array(circ)
    ax = rings[-1].mean(0) - rings[0].mean(0)
    ax /= np.linalg.norm(ax)
    long_e = np.linalg.norm(rings[1:] - rings[:-1], axis=2)
    return dict(
        cross_section_area_mm2=float(np.mean(area)),
        area_change_pct=float(100 * (np.mean(area) / bore_rep["area_mm2"] - 1)),
        edge_mm=[float(edges.min()), float(edges.max())],
        axial_edge_mm=[float(long_e.min()), float(long_e.max())],
        circumradius_spread_mm=float(circ.max() - circ.min()),
        axis_change_deg=float(np.degrees(np.arccos(np.clip(abs(ax @ a), -1, 1)))),
        centre_shift_mm=float(
            np.linalg.norm(rings[0].mean(0) - np.array(bore_rep["centre_in_mm"]))
        ),
    )


def prescribed_vessel(bore, prescribed, max_mm):
    """The opening record (``c``: center on the cavity side, ``outer_radius_mm``) nearest the
    bore's cavity-rim center, as the received vessel; a named error beyond ``max_mm``."""
    d = [float(np.linalg.norm(np.asarray(o["c"]) - bore["c_in"])) for o in prescribed]
    k = int(np.argmin(d))
    if d[k] > max_mm:
        raise BoreGateError(
            "vessel_match", f"no opening record within {max_mm} mm of the bore at "
            f"{np.round(bore['c_in'], 1).tolist()} (nearest {d[k]:.1f} mm)", {},
        )  # fmt: skip
    r = float(prescribed[k]["outer_radius_mm"])
    return dict(opening=k, opening_distance_mm=d[k], vessel_radius_mm=r, vessel_radius_min_mm=r,
                vessel_points=np.zeros((0, 3)), vessel_point_radii=np.zeros(0))  # fmt: skip


def virtual_bore(op, host_label, host_groups=None, twin_ids=()):
    """A bore to drill into intact wall: center ``op['c']`` just inside the cavity, unit axis
    out of it, ``length_mm`` to beyond the outer surface (``rebuild_bore`` finds the ends)."""
    a = np.asarray(op["axis"], float)
    a = a / np.linalg.norm(a)
    u, v = _basis(a)
    c = np.asarray(op["c"], float)
    r = float(op["outer_radius_mm"])
    return dict(
        virtual=True, c_in=c, c_out=c + op["length_mm"] * a, axis=a, u=u, v=v,
        length_mm=float(op["length_mm"]), radius_mm=r, area_mm2=float(np.pi * r * r),
        host_label=host_label, host_groups=host_groups, twin_ids=list(twin_ids),
        wall_faces=np.zeros((0, 3), np.int64), inner=None, outer=None,
    )  # fmt: skip


def plan_bores(mesh, graphs, prm: BoreParameters, prescribed=None, bores=None):
    """Polygons sized by rule for every bore of ``mesh`` (or the given virtual ``bores``) from
    the vessel ``graphs`` (or the ``prescribed`` opening records), gated before construction;
    returns (bores, plans) with the gate numbers in each plan."""
    bores = find_bores(mesh, prm) if bores is None else bores
    matches = (
        [None] * len(bores) if prescribed else match_vessel_ends(bores, graphs, prm.end_match_mm)
    )
    plans = []
    for b, m in zip(bores, matches, strict=True):
        if b.get("virtual"):
            near = cKDTree(mesh["nodes"] * 1e3).query_ball_point(b["c_in"], b["radius_mm"] + 2.0)
            t = local_target(mesh, np.asarray(near, np.int64), prm.shell_mm)
        else:
            t = local_target(mesh, np.unique(b["wall_faces"]), prm.shell_mm)
        if prescribed:
            v = prescribed_vessel(b, prescribed, prm.end_match_mm)
        else:
            v = vessel_in_bore(b, graphs, m)
            v.update(end_node=m[2], end_distance_mm=m[3])
        n, r_in, R, edge = polygon_for(v["vessel_radius_mm"], t, prm)
        plans.append(
            dict(v, target_mm=t, sides=n, inscribed_radius_mm=r_in, circumradius_mm=R,
                 polygon_edge_mm=edge, measured_radius_mm=b["radius_mm"],
                 zone_mm=prm.zone_mm + (0.0 if b.get("virtual") else max(0.0, R - b["radius_mm"])))
        )  # fmt: skip
    for pl, n in zip(plans, gate_plan(mesh, bores, plans, prm), strict=True):
        pl["gates"] = n
        pl["shift"] = np.asarray(pl["shift"]).tolist()
    for pl in plans:
        pl.pop("vessel_points"), pl.pop("vessel_point_radii")
    return bores, plans


def polygonal_bores(
    mesh,
    workdir,
    remesh: J.RemeshParameters,
    prm: BoreParameters | None = None,
    graphs=None,
    prescribed=None,
    virtual=None,
):
    """Rebuild every bore as a polygonal prism and re-mesh around it; returns (mesh, report).
    With vessel ``graphs`` every polygon is sized by rule (``plan_bores``) and gated first."""
    prm = prm or BoreParameters()
    reports, prisms, wall_labels = [], [], set()
    if virtual:  # drilled openings (openings.py): prescribed calibre, no bore on the mesh yet
        prescribed = [dict(c=b["c_in"], outer_radius_mm=b["radius_mm"]) for b in virtual]
        bores0, plans = plan_bores(mesh, None, prm, prescribed, bores=virtual)
    elif graphs or prescribed:
        bores0, plans = plan_bores(mesh, graphs, prm, prescribed)
    else:
        bores0, plans = find_bores(mesh, prm), None
    centres = [b["c_in"] for b in bores0]
    for i, centre in enumerate(centres):  # re-found each time: node ids change after each rebuild
        bore = (
            virtual[i]
            if virtual
            else min(find_bores(mesh, prm), key=lambda b: np.linalg.norm(b["c_in"] - centre))
        )
        if plans is None:
            t, plan = local_target(mesh, np.unique(bore["wall_faces"]), prm.shell_mm), None
        else:
            plan = plans[i]
            t = plan["target_mm"]
        if virtual:
            wall_labels.add(int(bore["host_label"]))
        else:
            own = np.isin(mesh["cells"], np.unique(bore["wall_faces"])).any(1)
            wall_labels.add(int(np.bincount(mesh["labels"][own]).argmax()))
        mesh, rep, prism = rebuild_bore(mesh, bore, prm, t, plan)
        if plan is not None:
            rep["plan"] = plan
        # follow earlier prisms through the renumbering by coordinates
        tree = cKDTree(mesh["nodes"])
        prisms = [(tree.query(xp)[1], n) for xp, n in prisms]
        prisms.append((prism, rep["sides"]))
        prisms = [(mesh["nodes"][p], n) for p, n in prisms]
        reports.append(rep)
    # MMG: re-mesh the rebuilt zones at their targets, prism walls fixed
    x = mesh["nodes"] * 1e3
    size = np.full(len(x), np.inf)
    free_v = np.zeros(len(x), bool)
    for (xp, _), rep in zip(prisms, reports, strict=True):
        d = cKDTree(xp * 1e3).query(x)[0]
        z = d < rep["zone_mm"] + prm.remesh_margin_mm
        free_v |= z
        size[z] = np.minimum(size[z], rep["target_mm"])
    # only the bore tissue (the atrial wall label) is re-meshed; other tissue stays as it is
    other = np.zeros(len(x), bool)
    other[mesh["cells"][~np.isin(mesh["labels"], sorted(wall_labels))]] = True
    free_v &= ~other
    p = replace(
        remesh,
        exterior_refs=(1, prm.exterior_id, prm.cavity_id),  # the wall (2401) stays fixed
        hausd_mm=prm.hausd_mm,
        role_surface=None,
        fine_surface_labels=(),
        coarsen_surface_refs=(),
        ridge_angle_deg=None,
    )
    Path(workdir).mkdir(parents=True, exist_ok=True)
    mesh = J._band_pass(
        mesh, workdir, p, free_v, "bores", freeze_required_star=False, size_override=size
    )
    # clean-up cycles: MMG passes around tets below the local quality targets, then short-edge
    # collapses (prism nodes held like vessel ends, so the polygon cannot move)
    prism_x = np.vstack([xp for xp, _ in prisms])
    rim_pairs = ((prm.wall_id, prm.cavity_id), (prm.wall_id, prm.exterior_id))
    local, collapses = [], []
    for cycle in range(3):
        for k in range(remesh.local_rounds):
            xm = mesh["nodes"] * 1e3
            bad = np.flatnonzero(
                J.below_floor(
                    xm, mesh["cells"], remesh.local_min_dihedral_deg, remesh.local_min_ratio
                )
            )
            near = cKDTree(prism_x * 1e3).query(xm[mesh["cells"][bad]].mean(1))[0]
            zmax = max(r["zone_mm"] for r in reports)
            bad = bad[near < zmax + prm.remesh_margin_mm + remesh.local_radius_mm]
            if not len(bad):
                break
            r = cKDTree(xm[mesh["cells"][bad]].mean(1)).query(xm)[0]
            oth = np.zeros(len(xm), bool)
            oth[mesh["cells"][~np.isin(mesh["labels"], sorted(wall_labels))]] = True
            mesh = J._band_pass(
                mesh, workdir, p, (r < remesh.local_radius_mm) & ~oth, f"bores-local{cycle}{k}",
                freeze_required_star=False,
            )  # fmt: skip
            local.append(len(bad))
        ends = np.asarray(mesh["vessel_end_nodes"])
        held = np.unique(np.r_[ends, cKDTree(mesh["nodes"]).query(prism_x)[1]])
        mesh, crep = J.collapse_short_edges(
            dict(mesh, vessel_end_nodes=held),
            min_dihedral_deg=remesh.floor_dihedral_deg,
            min_ratio=remesh.floor_ratio,
            keep_surfaces=True,
            protected_rim_pairs=rim_pairs,
        )
        mesh["vessel_end_nodes"] = ends
        used = np.unique(mesh["cells"])
        if len(used) != len(mesh["nodes"]):  # collapsed nodes are dropped, ids compacted
            remap = -np.ones(len(mesh["nodes"]), np.int64)
            remap[used] = np.arange(len(used))
            mesh["nodes"] = mesh["nodes"][used]
            mesh["cells"] = remap[mesh["cells"]]
            mesh["triangles"] = remap[mesh["triangles"]]
            mesh["vessel_end_nodes"] = remap[ends]
        collapses.append(crep)
        if crep["remaining_below_floor"] == 0:
            break
    guard = None
    if collapses[-1]["remaining_below_floor"]:
        # bounded node optimization (as the exterior remesh), prism nodes and caps held
        from . import morph_clean

        held = np.unique(np.r_[mesh["vessel_end_nodes"], cKDTree(mesh["nodes"]).query(prism_x)[1]])
        crossings0 = len(J.boundary_self_intersections(mesh))
        x_before = mesh["nodes"] * 1e3
        xm, guard = morph_clean.guard_quality(
            x_before, mesh["cells"], mesh["triangles"], mesh["surface_ids"],
            mesh["closure_copy"], held, ratio_floor=remesh.floor_ratio + 0.01,
            dihedral_floor=remesh.floor_dihedral_deg + 1.0, max_move_mm=remesh.guard_move_mm,
            rounds=6, lump_floor=0.0, log=lambda *a: None,
        )  # fmt: skip
        guard_mode = "free"
        if len(J.boundary_self_intersections(dict(mesh, nodes=xm * 1e-3))) > crossings0:
            # the optimization must not add boundary crossings: put back the nodes of the faces
            # that cross, keep the rest; nothing moves when that does not work either
            xr = J.revert_crossing_nodes(x_before, xm, mesh["cells"], crossings0)
            xm, guard_mode = (x_before, "none") if xr is None else (xr, "crossing-nodes-reverted")
        mesh["nodes"] = xm * 1e-3
        guard = {k: guard[k] for k in ("before", "after") if k in guard}
        if guard_mode != "free":
            guard["mode"] = guard_mode
    tree = cKDTree(mesh["nodes"] * 1e3)
    for (xp, n), rep in zip(prisms, reports, strict=True):
        d, j = tree.query(xp * 1e3)
        if d.max() > 1e-6:
            raise ValueError("a prism node moved in the re-mesh")
        rep.update(measure_prism(mesh, j, n, rep))
        rep["prism_node_ids"] = j.tolist()
    q = J.below_floor(
        mesh["nodes"] * 1e3, mesh["cells"], remesh.floor_dihedral_deg, remesh.floor_ratio
    )
    return mesh, dict(
        bores=reports,
        local_pass_seeds=local,
        collapse=collapses,
        guard=guard,
        below_floor=int(q.sum()),
    )
