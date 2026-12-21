"""Coronary trees as centerline graphs (point, radius) seated on a solid heart.

All geometry acts on the graph: seating (axis signed distance to the solid heart equal to the
local radius plus a clearance), artery-vein separation, separation of non-neighboring branches
of one tree, and a graph smoothness term. Surfaces are regenerated from the graph as the zero
level of a signed-distance union of spheres and cone frustums, so every tree is one closed
surface without self-intersections by construction.
"""

from __future__ import annotations

import itertools
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

from . import edt_cuda


@dataclass
class Graph:
    points: np.ndarray  # (n, 3) mm
    radius: np.ndarray  # (n,) mm
    edges: np.ndarray  # (m, 2)

    def adjacency(self):
        n = len(self.points)
        e = self.edges
        w = np.linalg.norm(self.points[e[:, 0]] - self.points[e[:, 1]], axis=1)
        a = sparse.coo_matrix(
            (np.r_[w, w], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)
        )
        return a.tocsr()

    def length(self):
        e = self.edges
        return float(np.linalg.norm(self.points[e[:, 0]] - self.points[e[:, 1]], axis=1).sum())

    def lumen_ml(self):
        e = self.edges
        r = 0.5 * (self.radius[e[:, 0]] + self.radius[e[:, 1]])
        return float(
            (
                np.pi * r**2 * np.linalg.norm(self.points[e[:, 0]] - self.points[e[:, 1]], axis=1)
            ).sum()
            / 1000
        )


ENVELOPE_RULE = "envelope-v1"
"""The seat rule of every accepted heart: the centreline is held at ``radius + clearance_mm`` from
the solid heart (the tube surface 0.15 mm above it, the wall of the vessel not counted)."""
WALL_AWARE_RULE = "wall-aware-v2"
"""The arterial tree is seated with the outer wall of its tube on the surface: the centreline at
``radius + wall_mm + lift_margin_mm``, the height the imaging fit's lift criterion needs (wall
0.3 mm and the margin); the venous tree keeps the envelope rule."""
SEAT_RULES = (ENVELOPE_RULE, WALL_AWARE_RULE)
DEFAULT_SEAT_RULE = ENVELOPE_RULE
WALL_AWARE_TREES = ("arterial",)


@dataclass
class SeatParameters:
    rule: str = DEFAULT_SEAT_RULE
    wall_mm: float = 0.3  # vessel wall the lift criterion counts (wall-aware-v2)
    lift_margin_mm: float = 0.05  # clearance above that wall the lift needs (wall-aware-v2)
    clearance_mm: float = 0.15  # tube surface above the heart surface
    av_margin_mm: float = 0.2  # artery-vein: axis distance >= r_a + r_v + margin
    self_margin_mm: float = 0.2  # non-neighbor branches of one tree
    neighbour_factor: float = (
        3.0  # graph distance below factor x (r_i + r_j) + 1 mm counts as neighbor
    )
    step_cap_mm: float = 0.3  # per-iteration displacement cap
    smooth: float = 0.3  # graph Laplacian weight on the displacement (curvature penalty)
    iterations: int = 200
    final_iterations: int = 60  # separation with weaker seating (down-pull scaled by final_seat)
    final_seat: float = 0.3
    ring_min_radius_mm: float = 1.2  # ring check only for vessels at least this thick
    ring_samples: int = (
        8  # tube cross-section samples: the whole tube, not only the axis, stays out
    )
    separation_gain: float = (
        1.0  # fraction of the overlap removed per iteration (split between the two)
    )
    max_total_mm: float = 8.0  # bound on total displacement per point
    fixed_radius_mm: float = (
        2.0  # points this close to an anchor (ostium, sinus mouth, tissue entry) stay
    )
    ramp_mm: float = (
        4.0  # displacement weight ramps from 0 at the fixed radius to 1 over this length
    )
    stretch: float = 0.15  # edge lengths kept within (1 +- stretch) x rest length

    hold_passage: bool | None = None  # None: by the rule (held with wall-aware-v2, not otherwise)

    def holds_passage(self, tree):
        """Whether the ostial passage of ``tree`` stays where it was generated (see
        ``passage_nodes``)."""
        wanted = self.rule == WALL_AWARE_RULE if self.hold_passage is None else self.hold_passage
        return bool(wanted and tree in WALL_AWARE_TREES)

    def __post_init__(self):
        if self.rule not in SEAT_RULES:
            raise ValueError(f"seat rule {self.rule!r} is not one of {SEAT_RULES}")

    def offset_mm(self, tree):
        """Height of the centerline above its radius that the seat holds for ``tree``."""
        if self.rule == WALL_AWARE_RULE and tree in WALL_AWARE_TREES:
            return self.wall_mm + self.lift_margin_mm
        return self.clearance_mm


PASSAGE_SKIN_MM = 0.15
"""Half a voxel of the seat's solid field: a centreline this far inside the solid mask still counts
as on its skin."""


def passage_nodes(g: Graph, height_mm):
    """The ostial passage of a generated arterial tree whose roots start at their first exit
    (``coronary_ostial.trim_arterial_roots``): the nodes connected to a root (one of the two
    thickest ends of the graph) through nodes whose centerline is outside the solid (within
    ``PASSAGE_SKIN_MM`` of its skin) and whose tube overlaps it (``height_mm`` < radius); a node
    deeper in the solid is pushed out as before, never held in the heart. Beside the aortic root
    wall the generated course can overlap the solid by a millimetre while the imaging fit's lift
    accepts it; pushing it out of the solid drives it, in a cleft narrower than the tube, into
    the myocardium (heart 301 seed 7), so the seat leaves it where it was."""
    degree = np.asarray(g.adjacency().astype(bool).sum(1)).ravel()
    height = np.asarray(height_mm)
    inside = (height >= -PASSAGE_SKIN_MM) & (height < g.radius)
    ends = np.flatnonzero(degree == 1)
    roots = ends[np.argsort(-g.radius[ends])[:2]]
    keep = inside[g.edges[:, 0]] & inside[g.edges[:, 1]]
    n = len(g.points)
    a = sparse.coo_matrix(
        (np.ones(int(keep.sum())), (g.edges[keep, 0], g.edges[keep, 1])), shape=(n, n)
    )
    _, label = connected_components(a, directed=False)
    seeds = roots[inside[roots]]
    return np.flatnonzero(np.isin(label, np.unique(label[seeds])) & inside)


def _banded_signed_distance(solid, h, limit, slab=48, device=None):
    """The signed distance map of ``SolidField`` with distances capped at ``limit`` mm, exact within
    the band and identical in every voxel on both paths (``edt_cuda``): the card when one is
    usable (``device`` or ``$CARDIAC_EDT_DEVICE``), else scipy in slabs of ``slab`` planes along
    the first axis with a halo of ``limit``."""
    return edt_cuda.banded_signed_distance(solid, h, limit, device=device, slab=slab)


def _field_gradient(sd, h, out=None):
    """One derivative at a time, into memory or the shared file used by the workers."""
    if out is None:
        out = np.empty((3, *sd.shape), dtype=np.float32)
    for axis in range(3):
        # Uniform spacing, first-order edges as in np.gradient. Reuse the
        # destination for the difference instead of allocating full volumes.
        if sd.dtype != np.float32 or out.dtype != np.float32 or sd.shape[axis] < 2:
            out[axis] = np.gradient(sd, h, axis=axis)
            continue
        x, d = np.moveaxis(sd, axis, 0), np.moveaxis(out[axis], axis, 0)
        np.subtract(x[2:], x[:-2], out=d[1:-1])
        np.divide(d[1:-1], 2.0 * h, out=d[1:-1])
        d[0] = (x[1] - x[0]) / h
        d[-1] = (x[-1] - x[-2]) / h
    return out


class SolidField:
    """Signed distance (mm, positive outside) to a solid voxel mask, trilinear."""

    def __init__(self, lo, h, solid, max_distance_mm=None):
        """``max_distance_mm``: distances beyond it are reported as that distance (the exact map
        of a 0.3 mm heart grid of 380 million voxels needs more than 16 GB in scipy); the values
        within it are identical to the exact map. ``None``: the exact map."""
        self.lo = np.asarray(lo, float)
        self.h = float(h)
        if max_distance_mm is None:
            out = ndimage.distance_transform_edt(~solid, sampling=h)
            ins = ndimage.distance_transform_edt(solid, sampling=h)
            self.sd = np.where(solid, -ins + 0.5 * h, out - 0.5 * h).astype(np.float32)
        else:
            self.sd = _banded_signed_distance(solid, h, float(max_distance_mm))
        self.grad = _field_gradient(self.sd, h)

    def _idx(self, p):
        return ((np.asarray(p) - self.lo) / self.h).T

    def __call__(self, p):
        return ndimage.map_coordinates(self.sd, self._idx(p), order=1, mode="nearest")

    def gradient(self, p):
        idx = self._idx(p)
        g = np.stack(
            [ndimage.map_coordinates(c, idx, order=1, mode="nearest") for c in self.grad],
            1,
        )
        return g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)


def _neighbour_keys(g: Graph, factor):
    """Sorted i*n+j keys of branch neighbors, using the fixed post-pin edge lengths.

    Only the spatial coordinates change during seating. Keep just the upper triangle
    within the pair-specific graph cutoff, in bounded batches of source vertices.
    """
    adj = g.adjacency()
    n = len(g.points)
    cutoff = factor * (g.radius.max() + g.radius.max()) + 1.0
    chunk = max(1, min(512, 4_000_000 // n))
    keys = []
    for start in range(0, n, chunk):
        src = np.arange(start, min(start + chunk, n))
        distances = dijkstra(adj, indices=src, limit=float(cutoff))
        row, j = np.nonzero(np.isfinite(distances))
        i = row + start
        near = (i < j) & (distances[row, j] <= factor * (g.radius[i] + g.radius[j]) + 1.0)
        keys.append(i[near] * n + j[near])
    return np.concatenate(keys)


def _contacts(g: Graph, neighbours, margin):
    """Keep the original lexicographic force accumulation order for actual contacts."""
    n = len(g.points)
    pairs = cKDTree(g.points).query_pairs(2 * g.radius.max() + margin, output_type="ndarray")
    i, j = pairs.T
    need = g.radius[i] + g.radius[j] + margin
    distance = np.linalg.norm(g.points[i] - g.points[j], axis=1)
    hit = distance < need
    keys = i[hit] * n + j[hit]
    order = np.argsort(keys)
    if len(neighbours):
        at = np.searchsorted(neighbours, keys[order])
        order = order[neighbours[np.minimum(at, len(neighbours) - 1)] != keys[order]]
    return pairs[hit][order], (need[hit] - distance[hit])[order]


def bore_pins(graph: Graph, bores, max_end_mm=10.0):
    """Pins of a graph's in-bore stretches on the bore axes (seating's alignment rule): for each
    bore (dicts with ``c_in``, ``c_out``, optional ``shift`` and ``radius_mm`` the search radius),
    the nodes of the component whose end lies nearest the bore center (within ``max_end_mm``)
    with axial position inside the bore and within ``radius_mm`` of the axis are moved onto the
    axis (radius unchanged). A bore with ``pin_length_mm`` pins that much of the axis from the
    cavity side instead of the bore length (the terminal rule's straight stretch beyond the
    wall, ``coronary_terminal``). Returns (node indices, target points)."""
    from scipy.sparse.csgraph import connected_components

    n = len(graph.points)
    e = graph.edges
    deg = np.bincount(e.ravel(), minlength=n)
    comp = connected_components(graph.adjacency(), directed=False)[1]
    ends = np.flatnonzero(deg == 1)
    idx, tgt = [], []
    for b in bores:
        sh = np.asarray(b.get("shift", np.zeros(3)), float)
        c_in, c_out = np.asarray(b["c_in"], float) + sh, np.asarray(b["c_out"], float) + sh
        a = c_out - c_in
        length = float(np.linalg.norm(a))
        a /= length
        d = np.linalg.norm(graph.points[ends] - 0.5 * (c_in + c_out), axis=1)
        if not len(d) or d.min() > max_end_mm:
            raise ValueError(f"no graph end within {max_end_mm} mm of the bore at {c_in.round(1)}")
        nodes = np.flatnonzero(comp == comp[ends[np.argmin(d)]])
        q = graph.points[nodes] - c_in
        s = q @ a
        perp = np.linalg.norm(q - np.outer(s, a), axis=1)
        reach = float(b.get("pin_length_mm", length))
        k = (s >= 0) & (s <= reach) & (perp < b["radius_mm"])
        idx.append(nodes[k])
        tgt.append(c_in + np.outer(s[k], a))
    return np.concatenate(idx), np.concatenate(tgt)


def apply_pins(graph: Graph, idx, target, blend_mm):
    """Move pinned nodes to ``target`` and carry their displacement into the rest of the graph,
    fading with graph distance over ``blend_mm`` (smoothstep): the bend outside the wall that
    the seating's smoothness then takes up. Returns the moved points."""
    if not len(idx) or blend_mm <= 0:  # no fade: only the pinned nodes move
        x = graph.points.copy()
        x[idx] = target
        return x
    d, _, src = dijkstra(
        graph.adjacency(), indices=idx, min_only=True, return_predecessors=True,
        limit=blend_mm,
    )  # fmt: skip
    disp = np.zeros_like(graph.points)
    pin_disp = np.zeros_like(graph.points)
    pin_disp[idx] = target - graph.points[idx]
    ok = np.isfinite(d)
    u = np.clip(1 - d[ok] / blend_mm, 0, 1)
    disp[ok] = pin_disp[src[ok]] * (u * u * (3 - 2 * u))[:, None]
    disp[idx] = pin_disp[idx]
    return graph.points + disp


def seat_trees(
    trees: dict, field: SolidField, anchors, p: SeatParameters, log=print, pins=None,
    pin_blend_mm=6.0,
):  # fmt: skip
    """Seat graphs on the solid heart with separations. ``trees`` maps name -> Graph
    (arterial first, venous second). ``anchors`` is one point array for all trees or a dict
    name -> points (per-tree anchors, e.g. by surface id). ``pins`` (name -> (node ids, target
    points), from ``bore_pins``) fixes in-bore stretches on the bore axes, the displacement
    faded into the graph over ``pin_blend_mm`` before seating. Returns (seated dict, report)."""
    names = list(trees)
    g0 = {k: Graph(v.points.copy(), v.radius.copy(), v.edges.copy()) for k, v in trees.items()}
    gs = {k: Graph(v.points.copy(), v.radius.copy(), v.edges.copy()) for k, v in trees.items()}
    pins = pins or {}
    for k, (idx, tgt) in pins.items():
        gs[k].points = apply_pins(gs[k], idx, tgt, pin_blend_mm)
    neighbours = {k: _neighbour_keys(v, p.neighbour_factor) for k, v in gs.items()}
    per_tree = isinstance(anchors, dict)
    wgt = {}
    for k, v in gs.items():
        an = anchors.get(k, ()) if per_tree else anchors
        ta = cKDTree(an) if len(an) else None
        da = ta.query(v.points)[0] if ta else np.full(len(v.points), 1e9)
        u = np.clip((da - p.fixed_radius_mm) / p.ramp_mm, 0, 1)
        wgt[k] = u * u * (3 - 2 * u)
        if k in pins:
            wgt[k][pins[k][0]] = 0.0
    passage = {}
    for k in gs:
        if p.holds_passage(k):
            passage[k] = passage_nodes(g0[k], field(g0[k].points))
            wgt[k][passage[k]] = 0.0
    fixed = {k: w == 0 for k, w in wgt.items()}
    rest = {
        k: np.linalg.norm(v.points[v.edges[:, 0]] - v.points[v.edges[:, 1]], axis=1)
        for k, v in gs.items()
    }
    lap = {}
    for k, v in gs.items():
        n = len(v.points)
        a = sparse.coo_matrix(
            (
                np.ones(2 * len(v.edges)),
                (np.r_[v.edges[:, 0], v.edges[:, 1]], np.r_[v.edges[:, 1], v.edges[:, 0]]),
            ),
            shape=(n, n),
        ).tocsr()
        deg = np.asarray(a.sum(1)).ravel()
        lap[k] = (a, np.maximum(deg, 1))
    rings = {k: np.flatnonzero(v.radius >= p.ring_min_radius_mm) for k, v in gs.items()}
    angles = np.linspace(0, 2 * np.pi, p.ring_samples, endpoint=False)
    directions = list(zip(np.cos(angles), np.sin(angles), strict=True))
    hist = []
    for it in range(p.iterations + p.final_iterations):
        final = it >= p.iterations
        move = {}
        for k, v in gs.items():
            s = field(v.points)
            gr = field.gradient(v.points)
            offset = p.offset_mm(k)
            err = s - (v.radius + offset)  # >0 floats above, <0 sinks in
            big = rings[k]
            if directions and len(big):
                # deepest point of the cross-section ring (perpendicular to the local tangent)
                tang = np.zeros_like(v.points)
                np.add.at(tang, v.edges[:, 0], v.points[v.edges[:, 1]] - v.points[v.edges[:, 0]])
                np.add.at(tang, v.edges[:, 1], v.points[v.edges[:, 1]] - v.points[v.edges[:, 0]])
                tang = tang[big]
                tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-9)
                u1 = np.cross(tang, gr[big])
                u1 /= np.maximum(np.linalg.norm(u1, axis=1, keepdims=True), 1e-9)
                u2 = np.cross(tang, u1)
                pos, radius = v.points[big], v.radius[big, None]
                worst = np.full(len(big), np.inf)
                for cosine, sine in directions:
                    worst = np.minimum(worst, field(pos + radius * (cosine * u1 + sine * u2)))
                err[big] = np.minimum(err[big], worst - offset)
            if final:
                err = np.where(err > 0, p.final_seat * err, err)
            move[k] = -err[:, None] * gr
        # artery-vein separation
        a, b = names[0], names[1]
        tb = cKDTree(gs[b].points)
        ta_ = cKDTree(gs[a].points)
        prs = ta_.sparse_distance_matrix(
            tb,
            2 * max(gs[a].radius.max(), gs[b].radius.max()) + p.av_margin_mm,
            output_type="ndarray",
        )
        av = 0
        if len(prs):
            i, j = prs["i"], prs["j"]
            dv = gs[a].points[i] - gs[b].points[j]
            d = np.linalg.norm(dv, axis=1)
            need = gs[a].radius[i] + gs[b].radius[j] + p.av_margin_mm
            hit = d < need
            av = int(hit.sum())
            u = (
                dv[hit]
                / np.maximum(d[hit], 1e-9)[:, None]
                * ((need - d)[hit] * 0.5 * p.separation_gain)[:, None]
            )
            np.add.at(move[a], i[hit], u)
            np.add.at(move[b], j[hit], -u)
        # non-neighbor branches of one tree
        sc = 0
        for k, v in gs.items():
            prs, depth = _contacts(v, neighbours[k], p.self_margin_mm)
            sc += len(prs)
            if len(prs):
                dv = v.points[prs[:, 0]] - v.points[prs[:, 1]]
                u = (
                    dv
                    / np.maximum(np.linalg.norm(dv, axis=1, keepdims=True), 1e-9)
                    * (0.5 * p.separation_gain * depth)[:, None]
                )
                np.add.at(move[k], prs[:, 0], u)
                np.add.at(move[k], prs[:, 1], -u)
        for k, v in gs.items():
            m = move[k]
            a_, deg = lap[k]
            m = (1 - p.smooth) * m + p.smooth * (a_ @ m) / deg[:, None]
            mag = np.linalg.norm(m, axis=1, keepdims=True)
            m *= np.minimum(1, p.step_cap_mm / np.maximum(mag, 1e-9))
            m *= wgt[k][:, None]
            new = v.points + m
            e = v.edges
            for _ in range(10):  # keep edge lengths near rest (position-based projection)
                dv = new[e[:, 1]] - new[e[:, 0]]
                L = np.linalg.norm(dv, axis=1)
                tgt = np.clip(L, (1 - p.stretch) * rest[k], (1 + p.stretch) * rest[k])
                bad = np.abs(L - tgt) > 1e-6
                if not bad.any():
                    break
                corr = (dv * ((L - tgt) / np.maximum(L, 1e-9))[:, None])[bad]
                wa, wb = wgt[k][e[bad, 0]], wgt[k][e[bad, 1]]
                sw = np.maximum(wa + wb, 1e-9)
                np.add.at(new, e[bad, 0], corr * (wa / sw)[:, None])
                np.add.at(new, e[bad, 1], -corr * (wb / sw)[:, None])
            tot = new - g0[k].points
            tn = np.linalg.norm(tot, axis=1, keepdims=True)
            new = g0[k].points + tot * np.minimum(1, p.max_total_mm / np.maximum(tn, 1e-9))
            v.points = new
        if it % 10 == 0 or it == p.iterations + p.final_iterations - 1:
            hist.append({"it": it, "av_pairs": av, "self_contacts": sc})
            log(hist[-1])
    rep = {"history": hist}
    for k, v in gs.items():
        dsp = np.linalg.norm(v.points - g0[k].points, axis=1)
        rep[k] = {
            "nodes": len(v.points),
            "fixed": int(fixed[k].sum()),
            **({"passage_held_nodes": len(passage[k])} if k in passage else {}),
            "displacement_mm_p50_p95_max": [float(np.percentile(dsp, q)) for q in (50, 95, 100)],
            "length_mm_before_after": [g0[k].length(), v.length()],
            "lumen_ml_before_after": [g0[k].lumen_ml(), v.lumen_ml()],
        }
    return gs, rep


def drop_degenerate(s, merge_mm=1e-5):
    """Merge coincident vertices and remove zero-area contour faces (edge collapse keeps the
    surface closed). Uses pymeshlab (extra ``joint-remesh``)."""
    import pymeshlab as ml
    import pyvista as pv

    ms = ml.MeshSet()
    ms.add_mesh(ml.Mesh(np.asarray(s.points, float), s.faces.reshape(-1, 4)[:, 1:]))
    ms.meshing_merge_close_vertices(threshold=ml.PureValue(merge_mm))
    ms.meshing_remove_null_faces()
    ms.meshing_remove_duplicate_faces()
    ms.meshing_remove_unreferenced_vertices()
    m = ms.current_mesh()
    f = m.face_matrix()
    return pv.PolyData(m.vertex_matrix(), np.c_[np.full(len(f), 3), f].ravel())


@dataclass
class TubeRoot:
    """A prescribed root of a tree: a declared connection to host tissue (the end ring of a stub,
    or a bore) whose plane the tube must end on. ``axis`` points from the root into the vessel."""

    centre_mm: np.ndarray
    axis: np.ndarray
    inner_radius_mm: float = 0.0
    kind: str = "stub_end_ring"


ROOT_KINDS = ("stub_end_ring", "bore")


def tube_roots_from_record(record):
    """``TubeRoot`` list from a vessel-registry mesh entry: its ``cs_root`` (and ``bore_roots``)
    connection records. Coordinates come from the record, never from the caller."""
    out = []
    rec = [record["cs_root"]] if record.get("cs_root") else []
    rec += list(record.get("bore_roots", []))
    for r in rec:
        if r.get("kind") in ROOT_KINDS:
            a = np.asarray(r["axis"], float)
            out.append(
                TubeRoot(
                    np.asarray(r["centre_mm"], float),
                    a / np.linalg.norm(a),
                    float(r.get("inner_radius_mm", 0.0)),
                    r["kind"],
                )
            )
    return out


def tube_surface(g: Graph, spacing_mm=0.15, min_radius_mm=0.2, pad_mm=1.0, roots=()):
    """Closed surface of the union of spheres (nodes) and cone frustums (edges): the zero level of
    the union's signed distance on a grid, via flying edges. Returns pyvista PolyData.

    ``roots`` (``TubeRoot``): where a tree starts at a declared connection the tube ends flush on
    the root plane, open, with no rounded start cap: nothing of the tube lies behind the plane
    (inside the stub lumen or the bore) and there are no faces on the plane. Free distal tips keep
    their rounded ends. A root applies to a tree with a node within its radius of the center."""
    import pyvista as pv

    r = np.maximum(g.radius, min_radius_mm)
    lo = g.points.min(0) - r.max() - pad_mm
    hi = g.points.max(0) + r.max() + pad_mm
    shape = tuple(np.ceil((hi - lo) / spacing_mm).astype(int) + 1)
    # VTK consumes x-fastest scalar data. Build in that order to avoid a second
    # full volume when the grid is handed off, and reuse the three coordinate axes.
    f = np.full(shape, 10.0, np.float32, order="F")
    axes = [lo[k] + spacing_mm * np.arange(shape[k]) for k in range(3)]
    for i, j in g.edges:
        a, b = g.points[i], g.points[j]
        ra, rb = r[i], r[j]
        rm = max(ra, rb) + 2 * spacing_mm
        l0 = np.maximum(np.floor((np.minimum(a, b) - rm - lo) / spacing_mm).astype(int), 0)
        l1 = np.minimum(np.ceil((np.maximum(a, b) + rm - lo) / spacing_mm).astype(int) + 1, shape)
        sl = tuple(slice(l0[k], l1[k]) for k in range(3))
        q = np.empty((*f[sl].shape, 3))
        q[..., 0] = axes[0][sl[0], None, None]
        q[..., 1] = axes[1][None, sl[1], None]
        q[..., 2] = axes[2][None, None, sl[2]]
        ab = b - a
        L2 = max(float(ab @ ab), 1e-12)
        t = np.clip(((q - a) @ ab) / L2, 0, 1)
        d = np.linalg.norm(q - (a + t[..., None] * ab), axis=-1) - (ra + t * (rb - ra))
        np.minimum(f[sl], d, out=f[sl])
    active = []
    for root in roots:
        c, a = np.asarray(root.centre_mm, float), np.asarray(root.axis, float)
        near = np.linalg.norm(g.points - c, axis=1)
        reach = max(root.inner_radius_mm, float(r[np.argmin(near)])) + 2 * spacing_mm
        if near.min() > reach:
            continue
        active.append((c, a, reach))
        # only a box around the root can change: tube parts farther than the largest radius in
        # front of the plane are unaffected, behind it the clip is exact inside the cylinder
        w = reach + float(r.max()) + 3 * spacing_mm
        l0 = np.maximum(np.floor((c - w - lo) / spacing_mm).astype(int), 0)
        l1 = np.minimum(np.ceil((c + w - lo) / spacing_mm).astype(int) + 1, shape)
        ax_ = [lo[k] + spacing_mm * np.arange(l0[k], l1[k]) for k in range(3)]
        q = np.stack(np.meshgrid(*ax_, indexing="ij"), -1) - c
        s_ax = q @ a
        lat = np.linalg.norm(q - s_ax[..., None] * a, axis=-1)
        # f = max(f, -s) inside the root cylinder: exactly linear across the plane, so the zero
        # level lies on the plane and no vertex falls behind it (interior points stay inside)
        sl = tuple(slice(l0[k], l1[k]) for k in range(3))
        f[sl] = np.where(lat < reach, np.maximum(f[sl], (-s_ax).astype(np.float32)), f[sl])
    img = pv.ImageData(dimensions=shape, spacing=(spacing_mm,) * 3, origin=lo)
    img.point_data["d"] = f.ravel(order="F")
    s = img.contour([-1e-3 * spacing_mm], scalars="d", method="flying_edges").clean().triangulate()
    s = drop_degenerate(s)
    for c, a, reach in active:  # the flat face the clip leaves on the root plane: open the tube
        P = np.asarray(s.points)
        faces = s.faces.reshape(-1, 4)[:, 1:]
        sd = (P - c) @ a
        lat = np.linalg.norm((P - c) - sd[:, None] * a, axis=1)
        flat = (np.abs(sd[faces]) < 0.05 * spacing_mm).all(1) & (lat[faces] < reach).all(1)
        if flat.any():
            keep = faces[~flat]
            s = pv.PolyData(P, np.c_[np.full(len(keep), 3), keep].ravel()).clean()
    return s


def components(g: Graph):
    n = len(g.points)
    a = sparse.coo_matrix((np.ones(len(g.edges)), (g.edges[:, 0], g.edges[:, 1])), shape=(n, n))
    return connected_components(a + a.T, directed=False)


def _chain(points, radius, offset):
    n = len(points)
    return np.c_[np.arange(n - 1), np.arange(1, n)] + offset


def graphs_from_tree_json(tree: dict, wall_mm=None):
    """Arterial and venous graphs from a joint-coronary ``tree.json``
    (arteries: points, lumen radius, branches as index chains; veins: courses with outer radius,
    each joined at its end to the
    nearest point of the course it drains into). Arterial radius is lumen plus wall."""
    wall = tree.get("wall_mm", 0.3) if wall_mm is None else wall_mm
    P, R, E, off = [], [], [], 0
    for t in tree["trees"]:
        p = np.asarray(t["points_lps_mm"], float)
        P.append(p)
        R.append(np.asarray(t["radius_mm"], float) + wall)
        for b in t["branches"]:
            b = np.asarray(b)
            E.append(np.c_[b[:-1], b[1:]] + off)
        off += len(p)
    e = np.unique(np.sort(np.vstack(E), 1), axis=0)
    art = Graph(np.vstack(P), np.concatenate(R), e[e[:, 0] != e[:, 1]])
    courses = tree["veins"]["courses"]
    P, R, E, start, off = [], [], [], {}, 0
    for c in courses:
        p = np.asarray(c["points_lps_mm"], float)
        r = np.asarray(c["outer_radius_mm"], float)
        r = np.full(len(p), float(r)) if r.ndim == 0 else r
        start[c["name"]] = (off, len(p))
        P.append(p)
        R.append(r)
        E.append(_chain(p, r, off))
        off += len(p)
    pts = np.vstack(P)
    for c in courses:
        tgt = c.get("drains_to")
        if tgt in start:
            o, n = start[c["name"]]
            to, tn = start[tgt]
            tt = cKDTree(pts[to : to + tn])
            ends = [o, o + n - 1]
            d = [tt.query(pts[k]) for k in ends]
            k = int(np.argmin([x[0] for x in d]))
            E.append(np.array([[ends[k], to + d[k][1]]]))
    ven = Graph(pts, np.concatenate(R), np.unique(np.sort(np.vstack(E), 1), axis=0))
    return art, ven


def save_field(path, field: SolidField):
    np.savez_compressed(path, lo=field.lo, h=field.h, sd=field.sd)


def load_field(path, *, with_gradient=True, shared=None):
    """The field saved by ``save_field``. ``shared`` (a folder made by ``write_shared_field`` for
    this very file) opens the same arrays from uncompressed ``.npy`` files with ``mmap_mode="r"``:
    several processes then hold one copy of the map and of its gradient in the page cache, and the
    values are the ones this function computes from the compressed file."""
    f = SolidField.__new__(SolidField)
    if shared is not None:
        shared = Path(shared)
        _check_shared_field(path, shared)
        f.lo, f.h = np.load(shared / "lo.npy"), float(np.load(shared / "h.npy"))
        f.sd = np.load(shared / "sd.npy", mmap_mode="r")
        if with_gradient:
            f.grad = np.load(shared / "grad.npy", mmap_mode="r")
        return f
    z = np.load(path)
    f.lo, f.h, f.sd = z["lo"], float(z["h"]), z["sd"]
    if with_gradient:
        f.grad = _field_gradient(f.sd, f.h)
    return f


SHARED_FIELD_RECORD = "source.json"


def _source_stat(path):
    stat = Path(path).resolve().stat()
    return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def _check_shared_field(path, shared):
    """The shared form belongs to ``path`` as it is now (size and modification time recorded when
    it was written); a mismatch is an error, never a silent read of another field."""
    record = json.loads((Path(shared) / SHARED_FIELD_RECORD).read_text())
    if record["source"] != _source_stat(path):
        raise ValueError(f"the shared field {shared} was made from another file than {path}")


def write_shared_field(path, shared):
    """Scratch copy of the field of ``path`` for ``load_field(shared=...)``: ``lo``, ``h``, ``sd``
    and the gradient as uncompressed ``.npy`` (the gradient exactly as ``load_field`` computes it).
    The compressed file stays the saved field and the only identity; this folder is never hashed
    and is removed when the processes that share it are done."""
    shared = Path(shared)
    shared.mkdir(parents=True, exist_ok=True)
    field = load_field(path, with_gradient=False)
    np.save(shared / "lo.npy", field.lo)
    np.save(shared / "h.npy", np.asarray(field.h))
    np.save(shared / "sd.npy", field.sd)
    # Keep a single derivative volume in memory while filling the workers' shared file.
    grad = np.lib.format.open_memmap(
        shared / "grad.npy", mode="w+", dtype=np.float32, shape=(3, *field.sd.shape)
    )
    _field_gradient(field.sd, field.h, grad)
    del grad
    (shared / SHARED_FIELD_RECORD).write_text(json.dumps({"source": _source_stat(path)}) + "\n")
    return shared


def resample(g: Graph, max_edge_mm=0.3):
    """Subdivide edges longer than ``max_edge_mm`` (linear points and radii), so separation acts on
    segments rather than on sparse nodes."""
    P, R, E = [g.points], [g.radius], []
    n = len(g.points)
    for i, j in g.edges:
        L = np.linalg.norm(g.points[j] - g.points[i])
        k = int(np.ceil(L / max_edge_mm))
        if k <= 1:
            E.append((i, j))
            continue
        s = np.arange(1, k) / k
        P.append(g.points[i] + s[:, None] * (g.points[j] - g.points[i]))
        R.append(g.radius[i] + s * (g.radius[j] - g.radius[i]))
        ids = [i, *range(n, n + k - 1), j]
        n += k - 1
        E.extend(itertools.pairwise(ids))
    return Graph(np.vstack(P), np.concatenate(R), np.asarray(E, np.int64))
