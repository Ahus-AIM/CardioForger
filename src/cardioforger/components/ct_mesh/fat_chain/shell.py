"""Shell fat: the epicardial fat of every heart, a layer of prisms extruded from the heart surface.

The one construction of simulated epicardial fat (mesh label 2001). The stages ``tubes``,
``reflection`` and ``grid`` of the fat chain prepare its inputs; this module builds the fat as
tetrahedra that conform to the heart by definition, in seconds, and writes ``points`` (millimetres;
the heart's nodes first and unchanged, then the new nodes), ``fat_cells`` and an empty
``void_cells``.

The rule
--------
1. Footprint: the exterior heart faces the fat may cover (``fat_surface.allowed_faces``: not near a
   vessel end, not the lumen, not beyond a pericardial reflection ring, vessel wall only within
   ``wall_radius_mm`` of a coronary vessel). The groove and vessel rule of the grid fat
   (``fat_surface.footprint``: faces where the smoothed grid fat is at least ``floor_mm`` thick,
   faces within vessel radius + ``vessel_keep_mm`` of a coronary foot, geodesic closing and
   opening, small islands and holes and ears removed, ``clean_rim``: no pinch vertex, no all-rim
   face, no single-face tongue) gives the seed. The layer then spreads over the free wall as far
   as the cell budget allows (``grow_footprint``): the thin layer is as wide as the 15 % fat share
   lets it be, grown from the grooves and the vessels outward by the largest geodesic distance
   whose cleaned footprint stays within ``budget_margin`` of the share.
2. Every footprint vertex gets an outward direction (the area-weighted vertex normal of the whole
   exterior surface, smoothed ``normal_rounds`` times so that it does not turn in a one-element
   crease) and a column height t.
3. The height has a lower bound ``lower`` and an upper bound ``ceiling``. Lower: the quality bound
   ``max(floor_mm, edge_fraction * s)`` (s the longest altitude of the footprint triangles at the
   vertex: a flat prism of height t over an equilateral triangle of side L has a smallest tet
   dihedral of about 66 deg * t / L, so ``edge_fraction = tan(3 * 4 deg) = 0.21`` keeps the
   dihedral of the flattest tet at three times the 4 degree floor), the grid fat thickness along
   the face normals smoothed over ``smooth_mm`` (thick where the surface has a crevice: the
   grooves, the roots), and the height that covers the coronary tubes above the vertex (step 6).
   Upper: ``max_mm``, a fraction of the free path along the direction to the next heart face
   (``medial_fraction``: the medial-axis limit of a concave groove), the distance at which the
   columns of an edge meet (``converge_fraction``), and the rim taper (step 7).
4. The heights are the discrete obstacle problem of a membrane stretched over the lower bound
   (``Patch.membrane``): ``t = clip(c + W t, lower, ceiling)``, the height at which the top lies
   on the mean of its neighbors' tops. Where the lower bound is not touched the top has zero
   discrete mean curvature: a crevice is bridged by a smooth top, a bump of the lower bound (a
   vessel) is blended into its surroundings, the free wall carries the thin floor layer. The outer
   surface is smooth wherever no bound pins it; a ceiling that a test pinned at one column falls
   off over its neighbors (``Patch.lipschitz_down``).
5. Validity by construction and by test: the footprint is cut into prisms of one layer (``layers``
   1 to 3 are possible; ``prism_tets``: each quadrilateral is split along the diagonal through its
   smallest node id, so neighboring prisms conform). The result is tested for inverted tets, tets
   under the 4 deg / 0.04 floor, self-intersection of the envelope (fat boundary plus the heart's
   exterior faces) and fat inside heart tets. The nodes of a failing tet or face get their ceiling
   lowered (``shrink``), never below the quality bound, and the construction is repeated. Faces
   still failing at the quality bound are removed from the footprint, which is cleaned again.
6. Vessel cover: a tube surface vertex (radius at least ``cover_min_radius_mm``) above the
   footprint raises the lower bound of the nearest footprint face by its height plus the margin;
   the exact envelope test of the finished shell raises it further within the ceilings
   (``cover_passes``). Tubes are enclosed, not carved out of the fat. The share of tube vertices
   that stays outside the envelope is reported with the shell (``tube_cover``).
7. Rim taper: the column height at a node is at most ``min(height_cap_mm, rim_taper_base_mm +
   rim_taper_slope * d)``, d the distance in mm along the footprint surface to the footprint rim,
   and never below the quality bound; at nodes at least ``cover_exception_min_rim_mm`` from the
   rim the cap is raised to the height the vessel cover needs there. A column at the rim that
   stands at the full ceiling is a tall soft prism on a small base: in four hearts the few dozen
   such columns were the displacement maximum, the deepest sac crossing and most of the crossed
   area.

The hard gates (``shell_gates``): heart nodes unchanged, quality floor, no inverted cell, closed
manifold envelope, no self-intersection, no fat inside the heart, no enclosed void, the fat budget.
"""

from __future__ import annotations

import json
import math
import os
import resource
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse import csgraph
from scipy.sparse import linalg as sparse_linalg
from scipy.spatial import cKDTree

from cardioforger.core.hashing import file_sha256
from cardioforger.diagnostics.mesh_quality import tet_quality

from .. import fat_budget as FB
from .. import fat_gate_report as GR
from .. import fat_surface as FS
from .. import fat_volume as FV
from .. import joint_fat as F
from .. import joint_remesh as J
from ..chain_stages import digest
from ..chain_stages import stage as run_stage
from . import gates

TREES = ("arterial", "venous")
FLOOR_DIHEDRAL_DEG = 4.0
FLOOR_MEAN_RATIO = 0.04
MIN_DIRECTION_COSINE = 0.5  # 60 degrees between a column and a face normal
CREASE_COSINE = 0.34  # a node whose direction stays beyond 70 degrees ends the footprint
DIHEDRAL_SAFETY = 3.0  # the flattest tet of a bounded-below layer stays this many floors above


def edge_fraction(floor_deg=FLOOR_DIHEDRAL_DEG, safety=DIHEDRAL_SAFETY):
    """Smallest thickness over the longest triangle altitude: tan(safety * floor)."""
    return math.tan(math.radians(safety * floor_deg))


@dataclass
class ShellParameters:
    floor_mm: float = 1.0  # thickness at the rim step and everywhere at least
    max_mm: float = 9.0
    slope: float = 1.0  # a ceiling pinned at one column rises at most this per mm around it
    smooth_mm: float = 2.0  # surface smoothing length of the thickness
    normal_rounds: int = 8
    layers: object = 1  # 1, 2, 3 or "auto"
    max_layers: int = 3
    layer_aspect: float = 3.0
    budget_margin: float = 0.95  # of the 15 % fat share the shell may use
    converge_fraction: float = 0.7  # of the thickness at which neighboring columns meet
    medial_fraction: float = 0.45  # a layer takes at most this part of the room before the heart
    cover_min_radius_mm: float = 0.5
    cover_passes: int = 4
    cover_margin_mm: float = 0.2  # tube vertices end this far inside the envelope
    rounds: int = 24
    shrink: float = 0.75
    trim_rounds: int = 3
    edge_fraction: float | None = None  # None: tan(3 * 4 deg)
    footprint: dict = field(
        default_factory=lambda: {"vessel_keep_mm": 4.5, "wall_radius_mm": 6.0}
    )  # FatSurfaceParameters overrides: faces within vessel radius + 4.5 mm of a coronary foot are
    # covered, vessel-wall faces within 6 mm of a coronary vessel are allowed (the aortic root)
    # rim taper (step 7)
    height_cap_mm: float = 6.0  # absolute cap on the column height
    rim_taper_base_mm: float = 3.0  # cap at the rim: base + slope * distance to the rim
    rim_taper_slope: float = 2.0
    # cover exception: where the distance to the rim is at least this (mm), the cap is raised to the
    # height the vessel cover needs there (bounded by the ceiling without the cap)
    cover_exception_min_rim_mm: float = 1.0

    def resolved_edge_fraction(self):
        return edge_fraction() if self.edge_fraction is None else self.edge_fraction


class ShellFatError(RuntimeError):
    """The shell cannot be built within the gates."""


# ------------------------------------------------------------------------------------ footprint
def grow_footprint(x, f, cov, allowed, keep, graph, fp, budget_faces):
    """Grow the footprint ``cov`` by the largest geodesic distance (mm) whose cleaned footprint
    stays within ``budget_faces`` faces: bisection on the distance, each candidate cleaned with
    the stock rim rules (ears, small islands and holes, rim smoothing, ``clean_rim``). Returns
    the footprint and a report."""
    _, area = FS.face_normals(x, f)
    reach = 60.0
    dist = FS.geodesic_from(graph, cov, reach)

    def candidate(d):
        c = (dist <= d) & allowed
        for _ in range(fp.rim_smooth_rounds):  # curvature-flow-like rim smoothing
            c = (FS.surface_smooth(graph, c.astype(float), area, fp.rim_smooth_mm) > 0.5) & allowed
            c = FS.remove_ears(f, c, allowed, fp.ear_rounds)
        c |= keep & allowed
        c = FS.remove_small(graph, c, area, fp.min_island_mm2)
        c = ~FS.remove_small(graph, ~c, area, fp.min_hole_mm2) & allowed
        c |= keep & allowed
        return FS.clean_rim(f, c, allowed, grow_rounds=10, protect=keep)

    base = int(cov.sum())
    if base >= budget_faces:
        return cov, {"grown_mm": 0.0, "faces": base, "budget_faces": int(budget_faces)}
    lo, hi = 0.0, reach
    best = cov
    for _ in range(14):
        mid = 0.5 * (lo + hi)
        c = candidate(mid)
        if c.sum() <= budget_faces:
            lo, best = mid, c
        else:
            hi = mid
    return best, {"grown_mm": lo, "faces": int(best.sum()), "budget_faces": int(budget_faces)}


def build_footprint(m, g0, grid, trees_dir, reflection_npz, prm, log=print):
    """Covered exterior faces (the groove and vessel rule grown to the cell budget). Returns a
    dict with the faces ``f``, owners, the mask ``cov``, ``allowed``, the grid face thickness
    ``th`` and a report."""
    x = m["nodes"] * 1e3
    fkw = {
        "vessel_keep_mm": 2.0,
        "thickness_min_mm": prm.floor_mm,
        "dilate_mm": 0.0,
        "ventricle_dilate_mm": 0.0,
        **prm.footprint,
    }
    fp = FS.FatSurfaceParameters(**fkw)
    layers = 1 if prm.layers == "auto" else int(prm.layers)
    allowed_tets = int(prm.budget_margin * FB.maximum_fat_tetrahedra(len(m["cells"])))
    budget_faces = allowed_tets // (3 * layers)
    f, owner, lum = FS.exterior_faces(m)
    gz = [np.load(Path(trees_dir) / f"{n}-graph.npz") for n in TREES]
    tp = np.vstack([g["points"] for g in gz])
    rad = np.concatenate([g["radius"] for g in gz])
    allowed = FS.allowed_faces(m, f, owner, lum, tp, fp)
    beyond, margin, _ = FV.reflection_zones(reflection_npz, x, f, owner, 3.0)
    allowed &= ~beyond & ~margin
    bn = np.unique(f[beyond])
    if len(bn):
        near = cKDTree(x[bn]).query(x[f].reshape(-1, 3))[0].reshape(-1, 3).min(1)
        allowed &= ~(near < 2.5)  # clearance to tissue beyond the reflection rings
    graph = FS.face_graph(x, f)
    th = FS.face_thickness(g0, grid["fat"], x, f)
    keep = FS.vessel_faces(x, f, tp, rad, fp.vessel_keep_mm) & allowed
    cov, _ = FS.footprint(x, f, th, allowed, fp, graph, owner, keep)
    cov &= allowed
    seed_faces = int(cov.sum())
    # the layer spreads from the grooves and the vessels over the free wall as far as the cell
    # budget allows: the thin layer is as wide as the 15 % share lets it be
    cov, grown = grow_footprint(x, f, cov, allowed, keep, graph, fp, budget_faces)
    log(
        "footprint",
        seed_faces,
        "faces by the groove and vessel rule,",
        int(cov.sum()),
        "after growth",
        grown,
    )
    return {
        "f": f,
        "owner": owner,
        "cov": cov,
        "allowed": allowed,
        "keep": keep,
        "th": th,
        "graph": graph,
        "report": {
            "faces": int(cov.sum()),
            "seed_faces": seed_faces,
            "growth": grown,
            "exterior_faces": len(f),
            "metrics": FS.footprint_metrics(x, f, cov, graph),
            "parameters": fkw,
        },
    }


def footprint_defects(f, cov):
    """Rim defects of the footprint: pinch vertices, covered and bare all-rim faces, and covered
    faces with at most one covered edge neighbor (tongues). All must be zero."""
    cov_bad, unc_bad, pinch = FS.rim_defects(f, cov)
    g = FS.face_graph(np.zeros((f.max() + 1, 3)), f)
    g.data[:] = 1
    k = np.asarray(g @ cov.astype(float)).ravel()
    return {
        "pinch_vertices": len(pinch),
        "covered_all_rim_faces": int(cov_bad.sum()),
        "bare_all_rim_faces": int(unc_bad.sum()),
        "tongue_faces": int((cov & (k <= 1)).sum()),
    }


def _fit_budget(f, cov, keep, thickness, limit):
    """Peel shallow, unprotected boundary vertices without creating a rim defect.

    The exterior is a closed triangle manifold. At a rim vertex the covered
    faces form a single fan. Erasing this fan exposes its opposite path.
    That path can meet the previous rim only at its two endpoints.
    """
    protected = cov & keep
    if int(protected.sum()) > limit:
        raise ShellFatError("Protected coronary footprint exceeds the fat budget")
    mask = cov.copy()
    total = np.bincount(f.ravel())
    filled = np.bincount(f[mask].ravel(), minlength=len(total))
    rim = (filled > 0) & (filled < total)
    blocked = np.zeros_like(rim)
    blocked[f[protected]] = True
    order = np.argsort(f.ravel(), kind="stable") // 3
    offsets = np.r_[0, total.cumsum()]

    def star(i):
        return order[offsets[i] : offsets[i + 1]]

    count = int(mask.sum())
    while count > limit:
        candidates = np.flatnonzero(rim & ~blocked)
        before = count
        for vertex in sorted(candidates, key=lambda v: thickness[star(v)].mean()):
            if not rim[vertex]:
                continue
            incident = star(vertex)
            remove = incident[mask[incident]]
            fan = np.unique(f[remove])
            if count <= len(remove) or len(fan) <= 3 or rim[fan].sum() != 3:
                continue
            # A newly exposed vertex cannot leave any neighbor with
            # all three vertices on the rim, on either side.
            was_rim = rim[fan]
            near = np.concatenate([star(i) for i in fan[~was_rim]])
            rim[fan] = True
            rim[vertex] = False
            if rim[f[near]].all(1).any():
                rim[fan] = was_rim
                continue
            mask[remove] = False
            count -= len(remove)
            if count <= limit:
                break
        if count == before:
            raise ShellFatError("No safe unprotected rim remains within the fat budget")
    if (protected & ~mask).any() or any(footprint_defects(f, mask).values()):
        raise ShellFatError("Cannot preserve coronary coverage and rim topology")
    return mask


def trim_footprint(f, cov, drop_nodes):
    """Remove the covered faces at ``drop_nodes`` and clean the rim again (never growing)."""
    none = np.zeros(len(f), bool)
    c = cov & ~np.isin(f, drop_nodes).any(1)
    return FS.clean_rim(f, FS.remove_ears(f, c, none), none)


# ------------------------------------------------------------------------------------- geometry
class Patch:
    """The footprint as a patch: nodes (global heart ids), local faces, rim, normals, graph."""

    def __init__(self, x, f, cov, normal_rounds):
        self.fl, self.nodes, self.rim = FS.patch_topology(f, cov)
        self.xb = x[self.nodes]
        n = len(self.nodes)
        # normals of the whole exterior surface, smoothed over its node graph
        vn = FS.vertex_normals(x, f)
        e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
        a = sparse.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(x),) * 2).tocsr()
        a = ((a + a.T) > 0).astype(float)
        for _ in range(normal_rounds):
            vn = a @ vn + vn
            vn /= np.maximum(np.linalg.norm(vn, axis=1), 1e-30)[:, None]
        local = FS.vertex_normals(x, f)[self.nodes]
        self.normal = vn[self.nodes]
        tri = self.xb[self.fl]
        fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        fn /= np.maximum(np.linalg.norm(fn, axis=1), 1e-30)[:, None]
        self.face_normal = fn

        def cosines(d):
            c = np.full(len(self.nodes), 2.0)
            for k in range(3):
                np.minimum.at(c, self.fl[:, k], np.einsum("ij,ij->i", d[self.fl[:, k]], fn))
            return c

        # a direction more than 60 degrees off one of the faces it extrudes turns toward the
        # node's own normal (a sharp crease or ridge cannot be averaged away)
        cmin = cosines(self.normal)
        for w in (0.25, 0.5, 0.75, 1.0):
            bad = cmin < MIN_DIRECTION_COSINE
            if not bad.any():
                break
            blend = (1 - w) * vn[self.nodes] + w * local
            blend /= np.maximum(np.linalg.norm(blend, axis=1), 1e-30)[:, None]
            self.normal[bad] = blend[bad]
            cmin = cosines(self.normal)
        self.cos_min = cmin
        e = np.concatenate([self.fl[:, [0, 1]], self.fl[:, [1, 2]], self.fl[:, [2, 0]]])
        e = np.unique(np.sort(e, 1), axis=0)
        self.edges = e
        self.length = np.linalg.norm(self.xb[e[:, 0]] - self.xb[e[:, 1]], axis=1)
        self.adjacency = sparse.coo_matrix(
            (np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])),
            shape=(n, n),
        ).tocsr()
        el = np.linalg.norm(tri - tri[:, [1, 2, 0]], axis=2)
        area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        self.area = area
        altitude = 2 * area / np.maximum(el.min(1), 1e-9)  # longest altitude of a triangle
        self.scale = np.zeros(n)
        for k in range(3):
            np.maximum.at(self.scale, self.fl[:, k], altitude)
        self.mean_edge = float(self.length.mean())

    def convergence_limit(self, fraction):
        """Largest thickness per node before the columns of an edge meet: for the edge (i, j) the
        columns x_i + s d_i and x_j + s d_j meet at s = |dx|^2 / (dx . (d_i - d_j)) when positive.
        The node limit is ``fraction`` of the smallest s over its edges (inf where none)."""
        a, b = self.edges[:, 0], self.edges[:, 1]
        dx = self.xb[b] - self.xb[a]
        rate = np.einsum("ij,ij->i", dx, self.normal[a] - self.normal[b])
        s = np.where(rate > 1e-12, (dx**2).sum(1) / np.maximum(rate, 1e-12), np.inf)
        out = np.full(len(self.nodes), np.inf)
        np.minimum.at(out, a, fraction * s)
        np.minimum.at(out, b, fraction * s)
        return out

    def rim_distance(self):
        """Distance in mm along the footprint surface (its edges) from each node to the nearest rim
        node; zero on the rim."""
        n = len(self.nodes)
        if not self.rim.any():
            return np.full(n, np.inf)
        w = sparse.coo_matrix(
            (
                np.r_[self.length, self.length],
                (
                    np.r_[self.edges[:, 0], self.edges[:, 1]],
                    np.r_[self.edges[:, 1], self.edges[:, 0]],
                ),
            ),
            shape=(n, n),
        ).tocsr()
        return csgraph.dijkstra(w, directed=False, indices=np.flatnonzero(self.rim), min_only=True)

    def vertex_mean(self, face_values):
        num, den = np.zeros(len(self.nodes)), np.zeros(len(self.nodes))
        for k in range(3):
            np.add.at(num, self.fl[:, k], face_values * self.area)
            np.add.at(den, self.fl[:, k], self.area)
        return num / np.maximum(den, 1e-30)

    def smooth(self, values, length_mm):
        deg = np.maximum(np.asarray(self.adjacency.sum(1)).ravel(), 1)
        v = values.astype(float)
        for _ in range(max(1, round((length_mm / self.mean_edge) ** 2))):
            v = 0.5 * v + 0.5 * (self.adjacency @ v) / deg
        return v

    def membrane_system(self):
        """The smoothing operator of the columns, ``target(t) = c + W t``: the column's own
        height that puts its top on the mean of its neighbors' tops (the mean position of the
        neighbor tops projected on the column direction). ``W[i, j] = d_i . d_j / deg_i`` and
        ``c[i]`` the mean of ``(x_j - x_i) . d_i`` over the neighbors."""
        n = len(self.nodes)
        a, b = self.edges[:, 0], self.edges[:, 1]
        deg = np.maximum(np.asarray(self.adjacency.sum(1)).ravel(), 1.0)
        cosab = np.einsum("ij,ij->i", self.normal[a], self.normal[b])
        w = sparse.coo_matrix(
            (np.r_[cosab / deg[a], cosab / deg[b]], (np.r_[a, b], np.r_[b, a])), shape=(n, n)
        ).tocsr()
        dx = self.xb[b] - self.xb[a]
        c = np.zeros(n)
        np.add.at(c, a, np.einsum("ij,ij->i", dx, self.normal[a]))
        np.add.at(c, b, -np.einsum("ij,ij->i", dx, self.normal[b]))
        return w, c / deg

    def membrane(self, lower, ceiling, max_iterations=100):
        """Column heights ``t`` with ``lower <= t <= ceiling`` whose tops are as smooth as those
        bounds allow: ``t = clip(c + W t, lower, ceiling)``, the discrete obstacle problem of a
        membrane stretched over the lower bound. Where the lower bound is not touched the top is
        the mean of its neighbors' tops (zero discrete mean curvature, so a crevice is bridged
        and a bump of the lower bound is blended into its surroundings); where it is touched the
        top follows the bound. Solved by primal-dual active sets (a sparse solve per sweep);
        ``ceiling`` wins over ``lower`` where they cross."""
        w, c = self.membrane_system()
        n = len(self.nodes)
        hi = np.maximum(ceiling, 0.0)
        lo = np.minimum(lower, hi)
        at_lo = np.ones(n, bool)
        at_hi = np.zeros(n, bool)
        ident = sparse.identity(n, format="csr")
        t = lo.copy()
        for _ in range(max_iterations):
            fixed = at_lo | at_hi
            value = np.where(at_lo, lo, hi)
            free = np.flatnonzero(~fixed)
            t = value.copy()
            if len(free):
                a = (ident - w).tocsr()
                rhs = c[free] + w[free][:, np.flatnonzero(fixed)] @ value[fixed]
                t[free] = sparse_linalg.spsolve(a[free][:, free].tocsc(), rhs)
            target = c + w @ t
            new_lo = target <= lo
            new_hi = (target >= hi) & ~new_lo
            if np.array_equal(new_lo, at_lo) and np.array_equal(new_hi, at_hi):
                break
            at_lo, at_hi = new_lo, new_hi
        else:  # no fixed point of the active sets: sweeps of the clipped smoothing finish it
            for _ in range(200):
                t = np.clip(c + w @ t, lo, hi)
        return np.clip(t, lo, hi)

    def lipschitz_down(self, c, slope, floor, rounds=200):
        """Lower c so that c_i <= c_j + slope * |x_i - x_j| along every edge (only lowers, never
        below ``floor``): a ceiling that a test pinned at one column falls off over its
        neighbors instead of leaving a dimple in the top."""
        c = c.copy()
        a, b = self.edges[:, 0], self.edges[:, 1]
        rise = slope * self.length
        for _ in range(rounds):
            new = c.copy()
            np.minimum.at(new, a, c[b] + rise)
            np.minimum.at(new, b, c[a] + rise)
            new = np.maximum(new, floor)
            if np.array_equal(new, c):
                break
            c = new
        return c


def height_cap(rim_distance, prm):
    """Column height cap in mm for the given distances to the rim: ``min(height_cap_mm,
    rim_taper_base_mm + rim_taper_slope * d)``."""
    cap = prm.rim_taper_base_mm + prm.rim_taper_slope * np.asarray(rim_distance, float)
    return np.minimum(cap, prm.height_cap_mm)


def column_ceiling(ceiling, need, rim_distance, hard, prm):
    """The ceiling of every column after the rim taper: ``ceiling`` (the free-path, convergence
    and ``max_mm`` bounds) lowered to the height cap, where the cover exception (``prm.
    cover_exception_min_rim_mm``) raises the cap to the height the vessel cover needs (``need``)
    at nodes at least that far from the rim, and never below the quality bound ``hard``."""
    cap = height_cap(rim_distance, prm)
    far = rim_distance >= prm.cover_exception_min_rim_mm
    cap = np.where(far, np.maximum(cap, need), cap)
    return np.maximum(np.minimum(ceiling, cap), hard)


COLUMN_WARN_HEIGHT_MM = 6.0  # provisional: no limit is set yet (report only)


def column_record(patch, t, ceiling, prm):
    """The rest-state column measures of the finished shell, recorded in ``shell.json`` (report
    only, no refusal; limits are set when more hearts exist): maximum column height, columns above
    6 mm, columns at their own ceiling and at ``max_mm``, the largest step at the footprint rim,
    and the best rest predictor of the flaps seen in four beats, ``height / (1 + rim distance)``
    at its maximum (mm per mm, distance in mm)."""
    d = patch.rim_distance()
    d = np.where(np.isfinite(d), d, 0.0)
    rim = patch.rim
    predictor = t / (1.0 + d)
    n_above = int((t > COLUMN_WARN_HEIGHT_MM).sum())
    near = prm.cover_exception_min_rim_mm
    n_above_near_rim = int(((t > COLUMN_WARN_HEIGHT_MM) & (d < near)).sum())
    return {
        "nodes": len(t),
        "max_column_height_mm": float(t.max()),
        "columns_above_6mm": n_above,
        "columns_above_6mm_closer_to_the_rim_than_the_exception_distance": n_above_near_rim,
        "columns_at_own_ceiling": int((t >= ceiling * (1 - 1e-9)).sum()),
        "columns_at_max_mm": int((t >= (1 - 1e-3) * prm.max_mm).sum()),
        "largest_rim_step_mm": float(t[rim].max()) if rim.any() else None,
        "max_height_over_1_plus_rim_distance": float(predictor.max()),
        "status": "warning" if n_above_near_rim else "ok",
        "status_rule": "provisional, report only: warning when a column above 6 mm is closer to "
        "the rim than the cover exception distance (every column above 6 mm without an "
        "exception); the interior columns above 6 mm of the exception are by design; no limit "
        "is enforced",
    }


def extrude(patch, x_count, t, layers):
    """Points (the new nodes only) and tets of ``layers`` prism layers of thickness ``t`` along
    the patch normals. Layer k of patch node i has the global id ``x_count + (k - 1) * n + i``.
    The three tets of a prism are ``cs_stub.prism_tets`` (each quadrilateral split along the
    diagonal through its smallest node id, so neighboring prisms conform), vectorized."""
    n = len(patch.nodes)
    new = np.vstack(
        [patch.xb + (k / layers) * t[:, None] * patch.normal for k in range(1, layers + 1)]
    )
    ids = [patch.nodes] + [x_count + k * n + np.arange(n) for k in range(layers)]
    out = []
    rot = np.array(
        [
            (0, 1, 2, 3, 4, 5),
            (1, 2, 0, 4, 5, 3),
            (2, 0, 1, 5, 3, 4),
            (3, 5, 4, 0, 2, 1),
            (4, 3, 5, 1, 0, 2),
            (5, 4, 3, 2, 1, 0),
        ]
    )
    for k in range(layers):
        v = np.concatenate([ids[k][patch.fl], ids[k + 1][patch.fl]], axis=1)  # (F, 6)
        m = np.argmin(v, axis=1)
        w = np.take_along_axis(v, rot[m], axis=1)
        a, b, c, d, e, f6 = (w[:, i] for i in range(6))
        first = np.minimum(b, f6) < np.minimum(c, e)
        t1 = np.where(
            first[:, None],
            np.stack([a, b, c, f6], 1),
            np.stack([a, b, c, e], 1),
        )
        t2 = np.where(
            first[:, None],
            np.stack([a, b, f6, e], 1),
            np.stack([a, e, c, f6], 1),
        )
        t3 = np.stack([a, e, f6, d], 1)
        out.append(np.concatenate([t1, t2, t3]))
    return new, np.concatenate(out).astype(np.int64)


# ------------------------------------------------------------------------------------ evaluation
QUALITY_MARGIN = 1.1  # the construction is judged 10 % above the floors it must keep


def _tet_bad(P, tets):
    q = tet_quality(P[tets])
    below = (q["min_dihedral_deg"] < QUALITY_MARGIN * FLOOR_DIHEDRAL_DEG) | (
        q["mean_ratio"] < QUALITY_MARGIN * FLOOR_MEAN_RATIO
    )
    return (q["volume"] <= 0) | below, q


def _envelope_faces(heart_cells, fat_cells):
    b, _ = J.boundary_faces(np.vstack([heart_cells, fat_cells]))
    return b


def _crossing_nodes(P, f_ext, fat_cells, nh):
    """Nodes of the fat's outer faces (top and rim walls: faces with a new node) that intersect
    another face of (fat outer faces + heart exterior faces); the bottom faces are heart faces."""
    fb, _ = J.boundary_faces(fat_cells)
    outer = fb[(fb >= nh).any(1)]
    faces = np.vstack([f_ext, outer])
    hit = F._si_mask(P, faces)[len(f_ext) :]
    return np.unique(outer[hit]), int(hit.sum())


def _fat_inside_heart(P, fat_cells, nh, locator):
    """Fat-only nodes and tet centroids strictly inside heart tets (the cheap in-loop test; the
    gate ``shell_gates`` uses the full ``fat_in_heart_report``)."""
    used = np.unique(fat_cells)
    new = used[used >= nh]
    nodes = new[locator.inside(P[new])] if len(new) else new
    centroids = locator.inside(P[fat_cells].mean(1))
    return nodes, int(centroids.sum()), np.unique(fat_cells[centroids])


class _TubeVertices:
    """Surface vertices of the coronary tubes with radius >= ``min_radius`` (the cover test)."""

    def __init__(self, trees_dir, min_radius, max_points=40000):
        import pyvista as pv

        pts = []
        self.radius = []
        self.tree = []
        for name in TREES:
            s = pv.read(f"{trees_dir}/{name}.vtp").triangulate()
            X = np.asarray(s.points)
            gz = np.load(f"{trees_dir}/{name}-graph.npz")
            r = gz["radius"][cKDTree(gz["points"]).query(X)[1]]
            ok = r >= min_radius
            pts.append(X[ok])
            self.radius.append(r[ok])
            self.tree.append(np.full(int(ok.sum()), TREES.index(name)))
        self.points = np.vstack(pts)
        self.radius = np.concatenate(self.radius)
        self.tree = np.concatenate(self.tree)
        if len(self.points) > max_points:  # a fixed stride keeps the run reproducible
            keep = np.arange(0, len(self.points), math.ceil(len(self.points) / max_points))
            self.points, self.radius, self.tree = (
                self.points[keep],
                self.radius[keep],
                self.tree[keep],
            )


COVER_OUTSIDE_MM = 0.2  # a tube vertex counts as outside the fat by more than this (the margin)


def tube_cover_record(m, P, tets, tube):
    """Cover outcome of the finished shell per tree, report only: the share of the tube surface
    vertices (radius at least ``cover_min_radius_mm``, the cover test's own subsample) that lie
    outside the envelope of heart plus fat by more than 0.2 mm, the count over 2 mm and the worst
    distance in mm."""
    sd = _outside_envelope(tube.points, P, _envelope_faces(m["cells"], tets))
    out = {}
    for k, name in enumerate(TREES):
        d = np.maximum(sd[tube.tree == k], 0.0)
        out[name] = {
            "vertices": len(d),
            "outside_gt_0.2mm": int((d > COVER_OUTSIDE_MM).sum()),
            "outside_gt_0.2mm_share": float((d > COVER_OUTSIDE_MM).mean()) if len(d) else None,
            "outside_gt_2mm": int((d > 2.0).sum()),
            "worst_mm": float(d.max()) if len(d) else None,
        }
    return out


def _outside_envelope(points, P, faces):
    import pyvista as pv

    env = pv.PolyData(P, np.c_[np.full(len(faces), 3), faces].ravel()).clean()
    return np.asarray(pv.PolyData(points).compute_implicit_distance(env)["implicit_distance"])


# --------------------------------------------------------------------------------------- build
def _budget_layers(prm, nonfat, n_faces):
    allowed = int(prm.budget_margin * FB.maximum_fat_tetrahedra(nonfat))
    return min(prm.max_layers, max(1, allowed // max(3 * n_faces, 1))), allowed


def free_path(patch, f, x, reach_mm):
    """Distance from each patch node along its extrusion direction to the next heart exterior face
    (``reach_mm`` where there is none): the room that the layer has before it meets the heart again
    (the medial-axis limit of a concave groove)."""
    import pyvista as pv
    import vtk

    surf = pv.PolyData(x, np.c_[np.full(len(f), 3), f].ravel())
    tree = vtk.vtkOBBTree()
    tree.SetDataSet(surf)
    tree.BuildLocator()
    hits = vtk.vtkPoints()
    out = np.full(len(patch.nodes), float(reach_mm))
    start = patch.xb + 0.2 * patch.normal  # leave the node's own neighborhood
    for i, (p, d) in enumerate(zip(start, patch.normal, strict=True)):
        hits.Reset()
        tree.IntersectWithLine(p, p + reach_mm * d, hits, None)
        if hits.GetNumberOfPoints():
            q = np.array([hits.GetPoint(k) for k in range(hits.GetNumberOfPoints())])
            out[i] = 0.2 + np.linalg.norm(q - p, axis=1).min()
    return out


def cover_requirement(patch, tube, margin_mm):
    """Thickness each patch node needs so that the tube vertices above its faces are inside: the
    distance of the vertex to its closest footprint point plus the margin, for vertices whose
    closest point is under them (the direction to it within 60 degrees of the face normal)."""
    need = np.zeros(len(patch.nodes))
    if not len(tube.points):
        return need, 0
    cp, cid, dist = FV.closest_face(tube.points, patch.xb, patch.fl)
    tri = patch.xb[patch.fl[cid]]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    fn /= np.maximum(np.linalg.norm(fn, axis=1), 1e-30)[:, None]
    above = np.einsum("ij,ij->i", tube.points - cp, fn) >= 0.5 * np.maximum(dist, 1e-9)
    for k in range(3):
        np.maximum.at(need, patch.fl[cid[above], k], dist[above] + 1.1 * margin_mm)
    return need, int(above.sum())


def _evaluate(patch, P, tets, f, heart_cells, locator, nh):
    """Validity of one construction: the offending patch columns and the defect counts."""
    n = len(patch.nodes)
    bad, q = _tet_bad(P, tets)
    bad_nodes = np.unique(tets[bad])
    cross_nodes, cross_faces = _crossing_nodes(P, f, tets, nh)
    inside_nodes, inside_tets, tet_nodes = _fat_inside_heart(P, tets, nh, locator)
    found = np.unique(np.concatenate([bad_nodes, cross_nodes, inside_nodes, tet_nodes]))
    column = np.unique(
        np.concatenate(
            [(found[found >= nh] - nh) % n, np.flatnonzero(np.isin(patch.nodes, found[found < nh]))]
        )
    ).astype(int)
    info = {
        "inverted_or_floor_tets": int(bad.sum()),
        "crossing_faces": cross_faces,
        "fat_nodes_inside_heart": len(inside_nodes),
        "fat_tet_centroids_inside_heart": inside_tets,
        "offending_columns": len(column),
        "fat_ml": float(np.abs(q["volume"]).sum() / 1000),
    }
    return info, column


def _uncovered(P, tets, heart_cells, tube, margin_mm):
    sd = _outside_envelope(tube.points, P, _envelope_faces(heart_cells, tets)) + margin_mm
    return sd


def build(m, f, cov, th, tube, prm, log=print, *, protected_faces=None):
    """Extrude the footprint ``cov`` (see the module docstring, steps 2 to 7). Returns
    (points, fat_cells, report, final footprint, patch, thickness)."""
    x = m["nodes"] * 1e3
    nh = len(x)
    heart_cells = m["cells"]
    locator = FV.HeartLocator(x, heart_cells)
    efrac = prm.resolved_edge_fraction()
    report = {"trims": [], "rounds": [], "cover": []}
    t0 = time.time()
    budget_trimmed = False
    for trim in range(prm.trim_rounds + 1):
        patch = Patch(x, f, cov, prm.normal_rounds)
        n = len(patch.nodes)
        # the perpendicular height t * cos(tilt) must reach the quality bound
        hard = efrac * patch.scale / np.maximum(patch.cos_min, CREASE_COSINE)
        floor = np.maximum(prm.floor_mm, hard)  # preferred minimum; ``hard`` is the quality bound
        room = free_path(patch, f, x, prm.max_mm / prm.medial_fraction)
        ceiling = np.clip(prm.medial_fraction * room, 0.0, prm.max_mm)
        ceiling = np.minimum(ceiling, patch.convergence_limit(prm.converge_fraction))
        # no room for a layer of the quality bound: the footprint ends before these nodes
        crevice = (ceiling < hard) | (patch.cos_min < CREASE_COSINE)
        if crevice.any() and trim < prm.trim_rounds:
            before = int(cov.sum())
            cov = trim_footprint(f, cov, patch.nodes[crevice])
            report["trims"].append(
                {"rule": "crevice", "nodes": int(crevice.sum()), "faces": before - int(cov.sum())}
            )
            log("shell trim", report["trims"][-1])
            continue
        ceiling = np.maximum(ceiling, hard)
        need, n_above = cover_requirement(patch, tube, prm.cover_margin_mm)
        ceiling = column_ceiling(ceiling, need, patch.rim_distance(), hard, prm)
        fill = patch.smooth(patch.vertex_mean(th[cov]), prm.smooth_mm)
        report["cover_requirement_vertices"] = n_above
        lower = np.maximum(np.maximum(fill, floor), np.minimum(need, ceiling))
        t = patch.membrane(lower, ceiling)
        layers, budget = _budget_layers(prm, len(heart_cells), len(patch.fl))
        if prm.layers == "auto":
            by_aspect = math.ceil(np.percentile(t, 95) / (prm.layer_aspect * patch.mean_edge))
            layers = max(1, min(layers, by_aspect))
        else:
            layers = int(prm.layers)
        if 3 * layers * len(patch.fl) > budget:
            if protected_faces is not None and not budget_trimmed and trim < prm.trim_rounds:
                limit = budget // (3 * layers)
                cov = _fit_budget(f, cov, protected_faces, th, limit)
                budget_trimmed = True
                report["trims"].append(
                    dict(rule="budget", faces=len(patch.fl) - int(cov.sum()), maximum_faces=limit)
                )
                log("shell trim", report["trims"][-1])
                continue
            raise ShellFatError(
                f"{3 * layers * len(patch.fl)} tets exceed the fat budget {budget} "
                f"({len(patch.fl)} footprint faces, {layers} layers)"
            )
        report["layers"], report["budget_tets"] = layers, budget
        stuck = np.zeros(n, bool)
        valid, cover_passes, last_valid = False, 0, None
        for rnd in range(prm.rounds + 1):
            new, tets = extrude(patch, nh, t, layers)
            P = np.vstack([x, new])
            info, column = _evaluate(patch, P, tets, f, heart_cells, locator, nh)
            info.update(round=rnd, thickness_median_mm=float(np.median(t)), s=time.time() - t0)
            report["rounds"].append(info)
            log("shell round", info)
            valid = not len(column)
            if valid:
                last_valid = (P, tets, t.copy())
            if rnd == prm.rounds:
                break
            if len(column):
                lowered = prm.shrink * np.minimum(t, ceiling)[column]
                ceiling[column] = np.maximum(hard[column], lowered)
                stuck[column] |= ceiling[column] <= hard[column] * (1 + 1e-9)
                ceiling = patch.lipschitz_down(ceiling, prm.slope, hard)
            else:  # valid: one exact cover test per pass, raising within the ceilings
                sd = _uncovered(P, tets, heart_cells, tube, prm.cover_margin_mm)
                miss = sd > 0
                report["cover"].append({"uncovered": int(miss.sum()), "vertices": len(sd)})
                log("shell cover", report["cover"][-1])
                if not miss.any() or cover_passes >= prm.cover_passes:
                    break
                cover_passes += 1
                _, cid, _ = FV.closest_face(tube.points[miss], patch.xb, patch.fl)
                lift = np.zeros(n)
                for k in range(3):
                    np.maximum.at(lift, patch.fl[cid, k], 1.5 * sd[miss])  # tilt costs height
                if not (np.minimum(t + lift, ceiling) > t + 1e-9).any():
                    break
                lower = np.maximum(lower, np.minimum(t + lift, ceiling))
            t = patch.membrane(lower, ceiling)
        if not valid and last_valid is not None:
            # a cover pass lifted the shell into a defect that the rounds left did not clear: keep
            # the last valid construction (the cover it reached is reported)
            P, tets, t = last_valid
            valid = True
            report["cover_pass_abandoned"] = True
        if valid:
            break
        drop = patch.nodes[stuck] if stuck.any() else patch.nodes[column]
        before = int(cov.sum())
        cov = trim_footprint(f, cov, drop)
        report["trims"].append(
            {
                "rule": "test",
                "nodes": len(drop),
                "faces": before - int(cov.sum()),
                "node_ids": drop.tolist(),
            }
        )
        log("shell trim", report["trims"][-1])
    else:
        raise ShellFatError("the shell is not valid after the trims")
    patch.ceiling, patch.lower, patch.hard = ceiling, lower, hard
    report["columns"] = column_record(patch, t, ceiling, prm)
    report["thickness_mm"] = {
        "min": float(t.min()),
        "median": float(np.median(t)),
        "p95": float(np.percentile(t, 95)),
        "max": float(t.max()),
    }
    return P, tets, report, cov, patch, t


# ------------------------------------------------------------------------------------ the gates
def _boundary_components(cells, n_points):
    b, _ = J.boundary_faces(cells)
    e = np.concatenate([b[:, [0, 1]], b[:, [1, 2]], b[:, [2, 0]]])
    a = sparse.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n_points, n_points))
    _, lab = csgraph.connected_components(a, directed=False)
    return len(np.unique(lab[np.unique(b)]))


def shell_gates(m, P, tets, nh, f_cov, th_report=None):
    """Hard gates of the stage evaluated on the shell. Every value is a count that must be zero
    unless stated."""
    x = m["nodes"] * 1e3
    heart_cells = m["cells"]
    q = tet_quality(P[tets])
    below = (q["min_dihedral_deg"] < FLOOR_DIHEDRAL_DEG) | (q["mean_ratio"] < FLOOR_MEAN_RATIO)
    cells = np.vstack([heart_cells, tets])
    b, _ = J.boundary_faces(cells)
    e = np.sort(np.concatenate([b[:, [0, 1]], b[:, [1, 2]], b[:, [2, 0]]]), 1)
    _, c = np.unique(e, axis=0, return_counts=True)
    # an enclosed void is a closed boundary component that the heart alone does not have
    voids = _boundary_components(cells, len(P)) - _boundary_components(heart_cells, len(P))
    si = int(F._si_mask(P, b).sum())
    locator = FV.HeartLocator(x, heart_cells)
    inside = FV.fat_in_heart_report(P, tets, nh, locator)
    sum_ratio = {
        "min_dihedral_deg": float(q["min_dihedral_deg"].min()),
        "min_mean_ratio": float(q["mean_ratio"].min()),
        "min_radius_ratio": float(q["radius_ratio"].min()) if "radius_ratio" in q else None,
    }
    return {
        "heart_nodes_identical": bool(np.array_equal(P[:nh], x)),
        "tets": len(tets),
        "negative_or_zero_volume": int((q["volume"] <= 0).sum()),
        "below_floor": int(below.sum()),
        **sum_ratio,
        "envelope_edges_not_shared_by_two_faces": int((c != 2).sum()),
        "envelope_self_intersecting_faces": si,
        "fat_nodes_inside_heart_tets": inside["fat_only_nodes_inside_heart_tets"],
        "fat_tets_overlapping_heart_tets": inside["fat_tets_overlapping_heart_tets"],
        "extra_boundary_components_enclosed_voids": int(voids),
        "not_applicable": {
            "fill_ready_top": "no TetGen fill; the shell has no free-form top mesh",
            "budget_ladder": "one construction, the layer count is checked against the budget",
            "void_repairs": "no volume mesher, hence no voids to drop or unpinch",
            "exterior_pocket_test": "the shell never meshes the exterior",
        },
    }


# ---------------------------------------------------------------------------------- the stage
def stage_shell(heart, tdir, refl_json, grid_npz, cfg, out, log=print):
    """Build the shell fat of ``heart`` (dict) and write ``out``/stage/fat-best.npz; returns the
    shell report."""
    t0 = time.time()
    prm = ShellParameters(**cfg.get("shell", {}))
    m = heart
    x = m["nodes"] * 1e3
    nh = len(x)
    gz = np.load(grid_npz)
    g0 = F.Grid(gz["lo"], gz["lo"] + 1, float(gz["h"]))
    g0.shape = gz["fat"].shape
    grid = {k: gz[k] for k in ("filled", "fat", "vessels")}
    fpr = build_footprint(m, g0, grid, tdir, str(Path(refl_json).with_suffix(".npz")), prm, log)
    f, cov = fpr["f"], fpr["cov"]
    tube = _TubeVertices(tdir, prm.cover_min_radius_mm)
    t_fp = time.time() - t0
    P, tets, report, cov, patch, t = build(
        m, f, cov, fpr["th"], tube, prm, log, protected_faces=fpr["keep"]
    )
    t_build = time.time() - t0 - t_fp
    sdir = Path(out) / "stage"
    sdir.mkdir(parents=True, exist_ok=True)
    np.savez(
        sdir / "fat-best.npz",
        points=P,
        fat_cells=tets,
        void_cells=np.zeros((0, 4), np.int64),
    )
    np.savez(
        sdir / "footprint.npz",
        f=f,
        cov=cov,
        nodes=patch.nodes,
        thickness=t,
        normal=patch.normal,
        ceiling=patch.ceiling,
        lower=patch.lower,
        hard=patch.hard,
    )
    report["footprint"] = {
        **fpr["report"],
        "final_faces": int(cov.sum()),
        "defects": footprint_defects(f, cov),
    }
    report["columns"]["tube_cover"] = tube_cover_record(m, P, tets, tube)
    report["gates"] = shell_gates(m, P, tets, nh, cov)
    report["parameters"] = asdict(prm) | {"edge_fraction_resolved": prm.resolved_edge_fraction()}
    report["seconds"] = {
        "footprint": t_fp,
        "build": t_build,
        "gates": time.time() - t0 - t_fp - t_build,
    }
    report["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    (sdir / "shell.json").write_text(json.dumps(report, indent=1, default=float))
    return report


def run_shell_stage(*, out, receipts, cfg, heart, shas, stages, tdir, refl_json, grid_npz, ids,
                    t_start, log):  # fmt: skip
    """Stages ``shell`` and ``gates`` of the fat chain, called by ``fat_chain.run`` after the grid
    stage."""
    out = Path(out)
    sdir = out / "stage"
    fat_best = sdir / "fat-best.npz"
    shell_cfg = cfg.get("shell", {})
    sources = [Path(__file__), Path(FS.__file__)]
    key = digest(
        stages["grid"]["key"],
        stages["reflection"]["key"],
        shell_cfg,
        [file_sha256(p) for p in sources],
    )

    def shell():
        rep = stage_shell(heart, tdir, refl_json, grid_npz, cfg, out, log)
        return {
            "error": None,
            "tets": rep["gates"]["tets"],
            "seconds": rep["seconds"],
            "columns": rep["columns"],
        }

    stages["stage"] = run_stage(receipts, "stage", key, [fat_best], shell, log)
    import shutil

    shutil.copyfile(fat_best, out / "fat-best.npz")

    def gate_stage():
        g = out / "gates"
        fat = out / "fat-best.npz"

        def put(name, rep):
            (g / f"{name}.json").write_text(json.dumps(rep, indent=1, default=float))

        t = {}
        for name, fn in (
            ("gates", lambda: gates.fat_gates(heart, fat, tdir, refl_json, ids)),
            ("xgates", lambda: gates.extra_gates(heart, fat, tdir)),
            ("measure", lambda: gates.measure(heart, fat, tdir, ids)),
            ("wall_above", lambda: gates.wall_above(heart, fat, tdir, ids)),
        ):
            t0 = time.time()
            put(name, fn())
            t[name] = time.time() - t0
        t0 = time.time()
        d = np.load(fat)
        rep = {
            "stub_cap": GR.stub_cap_check(heart, d["points"], d["fat_cells"], (ids["cs_group"],)),
            "coverage": GR.tree_coverage(
                heart, d["points"], d["fat_cells"], str(tdir), GR.CoverageLimits(), None
            ),
        }
        put("gate_report", rep)
        t["gate_report"] = time.time() - t0
        return {"seconds": t}

    key = digest(stages["stage"]["key"], ids)
    stages["gates"] = run_stage(
        receipts, "gates", key, [out / "gates" / "gate_report.json"], gate_stage, log
    )
    d = np.load(out / "fat-best.npz")
    receipt = {
        "construction": "shell fat",
        "config": cfg,
        "config_sha256": digest(cfg),
        "inputs_sha256": shas,
        "fat_best_sha256": file_sha256(out / "fat-best.npz"),
        "fat_tets": len(d["fat_cells"]),
        "peak_rss_mb_this_invocation": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "wall_s": {k: v["wall_s"] for k, v in stages.items()},
        "wall_s_total": sum(v["wall_s"] for v in stages.values()),
        "this_invocation_s": time.time() - t_start,
        "threads": {
            k: os.environ.get(k)
            for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
        },
        "stages": stages,
    }
    (out / "fat-chain.json").write_text(json.dumps(receipt, indent=1, default=float))
    log(f"shell fat sha256 {receipt['fat_best_sha256']}; total {receipt['wall_s_total']:.0f} s")
    return receipt
