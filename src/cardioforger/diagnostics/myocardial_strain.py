"""Structured LV myocardial strain (longitudinal, circumferential, radial) from saved beats.

Reads a unified :class:`BeatRecord` and its matching prepared mechanics case only; nothing is
re-simulated.

* LV myocardium: ventricular cells (labels 30/31) except the RV free wall. A ventricular cell is
  RV free wall when its mean graph distance to the RV endocardium (130) and to the epicardium (160)
  are both shorter than to the LV endocardium (131); the septum therefore belongs to the LV, as
  in ``core.shape_variant`` (``lv_wall_factor``).
* Frame at the strain reference (end-diastole): long axis from the mitral disk centroid to the
  LV endocardial apex (``core.shape_variant.heart_frame``); a centerline of LV endocardial slab
  centroids; angle about it from the bisector of the two RV insertion lines, positive towards
  the anatomical anterior (-y of the mechanics/source frame, checked against the pulmonary ring).
* AHA 17 segments: thirds of the base (mitral plane) to endocardial apex distance, 60 degree
  sectors (basal, mid) and 90 degree sectors (apical) centered on the septal bisector, and the
  apical cap beyond the endocardial apex as segment 17.
* Lagrangian engineering strain ``L/L0 - 1`` of material line segments embedded at the
  reference (endocardial, midwall and outer-surface points on a short-axis level x angle grid):
  circumferential rings, base-to-apex meridians, transmural chords (radial = thickness change).
* Green-Lagrange tensor components ``e.E.e`` with ``E = (F^T F - I)/2`` per tetrahedron,
  relative to the same reference, directions fixed in the reference configuration.
"""

import argparse
import csv
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from cardioforger.core.beat_record import BeatRecord
from cardioforger.core.hashing import file_sha256
from cardioforger.core.shape_variant import (
    EPICARDIUM_SURFACE,
    LV_SURFACE,
    RV_SURFACE,
    VENTRICULAR,
    Mesh,
    _graph_distance,
    heart_frame,
)
from cardioforger.coupling.circulation import CAVITY_VOLUME_INDICES
from cardioforger.diagnostics.beat_compare import valve_events
from cardioforger.diagnostics.inspection_physiology import end_diastole_frames

SCHEMA = "myocardial-strain-v1"
PULMONARY_RING_LABEL = 34  # ring of the pulmonary root (docs/beat-record.md)
ANTERIOR_SOURCE_AXIS = np.array([0.0, -1.0, 0.0])  # ecg.config: source frame y is posterior
GRAPH_LIMIT_M = 0.08
COMPONENTS = ("longitudinal", "circumferential", "radial")
MEASURES = ("lagrangian_length", "green_lagrange_tensor")
LAYERS = ("endo", "mid", "epi", "full")
SEGMENT_NAMES = (
    "basal_anterior",
    "basal_anteroseptal",
    "basal_inferoseptal",
    "basal_inferior",
    "basal_inferolateral",
    "basal_anterolateral",
    "mid_anterior",
    "mid_anteroseptal",
    "mid_inferoseptal",
    "mid_inferior",
    "mid_inferolateral",
    "mid_anterolateral",
    "apical_anterior",
    "apical_septal",
    "apical_inferior",
    "apical_lateral",
    "apex",
)
REGIONS = (
    *(f"seg{i:02d}" for i in range(1, 18)),
    "ring_basal",
    "ring_mid",
    "ring_apical",
    "global",
    "global_segment_mean",
)
RINGS = {"ring_basal": range(1, 7), "ring_mid": range(7, 13), "ring_apical": range(13, 17)}
DEFAULT_LEVELS = 30
DEFAULT_ANGLES = 72
LEVEL_RANGE = (0.02, 0.96)
MAX_THICKNESS_M = 0.035


# ------------------------------------------------------------------------------ pure geometry
def aha_segment(s, phi_deg):
    """AHA segment (1..17) from normalized height ``s`` (0 base plane, 1 endocardial apex) and
    angle ``phi_deg`` (0 at the septal bisector, positive towards anterior).

    Basal/mid: 60 degree sectors, anteroseptal [0, 60), anterior [60, 120), anterolateral
    [120, 180), inferolateral [-180, -120), inferior [-120, -60), inferoseptal [-60, 0).
    Apical: septal [-45, 45), anterior [45, 135), inferior [-135, -45), lateral otherwise.
    ``s < 0`` counts as basal, ``s >= 1`` as the apical cap (17).
    """
    s = np.asarray(s, dtype=float)
    phi = (np.asarray(phi_deg, dtype=float) + 180.0) % 360.0 - 180.0
    sector6 = np.floor((phi + 180.0) / 60.0).astype(int) % 6  # 0: [-180,-120) ... 5: [120,180)
    # map [-180,-120)->5 (inferolateral), [-120,-60)->4, [-60,0)->3, [0,60)->2, [60,120)->1,
    # [120,180)->6
    order6 = np.array([5, 4, 3, 2, 1, 6])
    base = order6[sector6]
    sector4 = np.floor((phi + 135.0) / 90.0).astype(int) % 4  # 0: inferior, 1 septal, 2 ant, 3 lat
    apical = np.array([15, 14, 13, 16])[sector4]
    out = np.where(s < 1 / 3, base, np.where(s < 2 / 3, base + 6, apical))
    return np.where(s >= 1.0, 17, out).astype(int)


def tetra_edges(x, cells):
    """Edge matrices ``[x1-x0, x2-x0, x3-x0]`` as columns, shape (n, 3, 3)."""
    p = x[cells]
    return np.stack([p[:, 1] - p[:, 0], p[:, 2] - p[:, 0], p[:, 3] - p[:, 0]], axis=2)


def green_lagrange(reference_inverse, x, cells):
    """Green-Lagrange tensors per cell, ``reference_inverse`` = inverse reference edge matrices."""
    f = tetra_edges(x, cells) @ reference_inverse
    return 0.5 * (np.einsum("nki,nkj->nij", f, f) - np.eye(3))


def directional_components(e, directions):
    """``d.E.d`` for each row of ``directions`` (n, 3 components, 3): returns (3, n)."""
    return np.einsum("nci,nij,ncj->cn", directions, e, directions)


def embed_points(x, ids, weights):
    """Material points: ``weights``-weighted sums of the node positions ``ids`` (n, k)."""
    return np.einsum("nk,nkd->nd", weights, x[ids])


def segment_lengths(points, pairs):
    return np.linalg.norm(points[pairs[:, 1]] - points[pairs[:, 0]], axis=1)


def pooled_length_strain(lengths, reference, groups, count):
    """Length-based strain per group ``sum L / sum L0 - 1``; NaN for empty groups."""
    total = np.bincount(groups, weights=lengths, minlength=count)
    total0 = np.bincount(groups, weights=reference, minlength=count)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(total0 > 0, total / total0 - 1.0, np.nan)


def weighted_mean(values, weights, groups, count):
    total = np.bincount(groups, weights=values * weights, minlength=count)
    norm = np.bincount(groups, weights=weights, minlength=count)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(norm > 0, total / norm, np.nan)


def _ray_hits(origins, directions, triangles_xyz, eps=1e-12):
    """All forward Moller-Trumbore hits: list per ray of (t, triangle, u, v) sorted by t."""
    v0, v1, v2 = triangles_xyz[:, 0], triangles_xyz[:, 1], triangles_xyz[:, 2]
    e1, e2 = v1 - v0, v2 - v0
    out = []
    for start in range(0, len(origins), 64):
        o = origins[start : start + 64, None, :]
        d = directions[start : start + 64, None, :]
        p = np.cross(d, e2[None])
        det = np.einsum("rtk,tk->rt", p, e1)
        ok = np.abs(det) > eps
        inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        s = o - v0[None]
        u = np.einsum("rtk,rtk->rt", s, p) * inv
        q = np.cross(s, e1[None])
        v = np.einsum("rtk,rtk->rt", np.broadcast_to(d, q.shape), q) * inv
        t = np.einsum("rtk,tk->rt", q, e2) * inv
        hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0)
        for r in range(hit.shape[0]):
            index = np.flatnonzero(hit[r])
            order = np.argsort(t[r, index])
            index = index[order]
            out.append([(t[r, i], i, u[r, i], v[r, i]) for i in index])
    return out


def _faces(cells):
    return np.sort(cells[:, ((1, 2, 3), (0, 3, 2), (0, 1, 3), (0, 2, 1))].reshape(-1, 3), axis=1)


def _owned_triangles(triangles, cells):
    """Mask of ``triangles`` that are faces of ``cells``."""
    faces = {tuple(f) for f in _faces(cells)}
    return np.array([tuple(t) in faces for t in np.sort(triangles, axis=1)], dtype=bool)


def _locate(points, x, cells, tree, k=48):
    """Containing cell and barycentric weights for each point (cells from ``tree`` indices)."""
    ids = np.full(len(points), -1)
    weights = np.full((len(points), 4), np.nan)
    _, near = tree.query(points, k=min(k, len(cells)))
    for i, p in enumerate(points):
        best, best_w = -np.inf, None
        for c in near[i]:
            edges = tetra_edges(x, cells[c : c + 1])[0]
            try:
                b = np.linalg.solve(edges, p - x[cells[c, 0]])
            except np.linalg.LinAlgError:
                continue
            w = np.r_[1.0 - b.sum(), b]
            if w.min() > best:
                best, best_w, ids[i] = w.min(), w, c
            if best >= -1e-9:
                break
        if best_w is not None and best >= -0.02:
            weights[i] = np.clip(best_w, 0, None) / np.clip(best_w, 0, None).sum()
        else:
            ids[i] = -1
    return ids, weights


# ------------------------------------------------------------------------------ the LV model
def lv_partition(mesh, x):
    """LV myocardial cell indices and the RV-free-wall cell indices (graph-distance rule)."""
    ventricular = np.flatnonzero(np.isin(mesh.labels, VENTRICULAR))
    vcells = mesh.cells[ventricular]
    vnodes = np.unique(vcells)
    lv_endo = np.intersect1d(mesh.surface_nodes(LV_SURFACE), vnodes)
    rv_endo = np.intersect1d(mesh.surface_nodes(RV_SURFACE), vnodes)
    epi = np.intersect1d(mesh.surface_nodes(EPICARDIUM_SURFACE), vnodes)
    own = _graph_distance(x, vcells, lv_endo, GRAPH_LIMIT_M)
    rival = _graph_distance(x, vcells, rv_endo, GRAPH_LIMIT_M)
    outer = _graph_distance(x, vcells, epi, GRAPH_LIMIT_M)
    d_own, d_rival, d_outer = (np.mean(d[vcells], axis=1) for d in (own, rival, outer))
    rv_free = (d_rival < d_own) & (d_outer < d_own)
    return ventricular[~rv_free], ventricular[rv_free]


class LVModel:
    """LV coordinates, segments, material lines and tensor directions at one reference state."""

    def __init__(
        self,
        mesh,
        reference,
        *,
        levels=DEFAULT_LEVELS,
        angles=DEFAULT_ANGLES,
        lv_cells=None,
        rv_free_cells=None,
        insertion_override_deg=None,
    ):
        self.mesh, self.x = mesh, np.asarray(reference, dtype=float)
        x = self.x
        if lv_cells is None:
            lv_cells, rv_free_cells = lv_partition(mesh, x)
        self.lv_cells = np.asarray(lv_cells)
        self.rv_free_cells = np.asarray(rv_free_cells if rv_free_cells is not None else [], int)
        cells = mesh.cells[self.lv_cells]
        self.cells = cells
        lv_nodes = np.unique(cells)
        self.lv_nodes = lv_nodes
        owned = _owned_triangles(mesh.triangles, cells)
        self.endo_tri = mesh.triangles[owned & (mesh.surface_ids == LV_SURFACE)]
        # outer boundary: epicardium, septal RV endocardium and the RV free-wall attachment
        interface = np.empty((0, 3), int)
        if len(self.rv_free_cells):
            lv_faces = _faces(cells)
            rv_faces = {tuple(f) for f in _faces(mesh.cells[self.rv_free_cells])}
            interface = lv_faces[np.array([tuple(f) in rv_faces for f in lv_faces], dtype=bool)]
        self.outer_tri = np.vstack(
            [
                mesh.triangles[owned & np.isin(mesh.surface_ids, (EPICARDIUM_SURFACE, RV_SURFACE))],
                interface,
            ]
        )
        # chords end where they first leave the LV myocardium (any non-endocardial boundary)
        all_faces = _faces(cells)
        _, inverse, count = np.unique(all_faces, axis=0, return_inverse=True, return_counts=True)
        boundary = all_faces[count[inverse.ravel()] == 1]
        endo_keys = {tuple(f) for f in np.sort(self.endo_tri, axis=1)}
        self.exit_tri = boundary[np.array([tuple(f) not in endo_keys for f in boundary], bool)]
        if not len(self.endo_tri) or not len(self.outer_tri):
            raise ValueError("LV wall needs owned endocardial and outer surface triangles")
        frame = heart_frame(mesh, x)
        self.long = frame["long"]
        self.apex_node = int(
            mesh.surface_nodes(LV_SURFACE)[
                np.argmin(np.linalg.norm(x[mesh.surface_nodes(LV_SURFACE)] - frame["apex"], axis=1))
            ]
        )
        self.apex = x[self.apex_node]
        self.base = 2.0 * frame["centre"] - frame["apex"]  # mitral disk centroid
        self.length = float((self.apex - self.base) @ self.long)
        # centerline: LV endocardial slab centroids, in their exact short-axis planes
        endo_nodes = np.unique(self.endo_tri)
        s_endo = self.height(x[endo_nodes])
        grid = np.linspace(0.0, 1.0, 41)
        centres = []
        for s in grid:
            near = np.abs(s_endo - s) < 0.04
            if near.sum() < 6:
                centres.append(None)
                continue
            p = x[endo_nodes[near]].mean(0)
            centres.append(p - ((p - self.base) @ self.long) * self.long)  # in the base plane
        known = [i for i, c in enumerate(centres) if c is not None]
        self._centre_s = grid[known]
        self._centre_base = np.array([centres[i] for i in known])
        # provisional angle basis: RV direction, then anatomical anterior sign
        septal = frame["septal"]
        anterior = np.cross(self.long, septal)
        if anterior @ ANTERIOR_SOURCE_AXIS < 0:
            anterior = -anterior
        self._e1, self._e2 = septal, anterior
        self.insertions = self._insertions(insertion_override_deg)
        bisector = np.radians(self.insertions["bisector_deg"])
        e1 = np.cos(bisector) * septal + np.sin(bisector) * anterior
        self._e1, self._e2 = e1, np.cross(self.long, e1)
        if self._e2 @ anterior < 0:
            self._e2 = -self._e2
        # pulmonary ring check of the anterior sign
        ring = np.unique(mesh.cells[mesh.labels == PULMONARY_RING_LABEL])
        self.pulmonary_anterior_mm = (
            float((x[ring].mean(0) - self.base) @ self._e2 * 1e3) if len(ring) else None
        )
        # per cell coordinates
        centroid = x[cells].mean(1)
        self.cell_s = self.height(centroid)
        self.cell_phi = self.angle(centroid)
        self.cell_segment = aha_segment(self.cell_s, self.cell_phi)
        edges = tetra_edges(x, cells)
        self.cell_volume = np.abs(np.linalg.det(edges)) / 6.0
        self.reference_inverse = np.linalg.inv(edges)
        self.node_s = self.height(x[lv_nodes])
        self.node_phi = self.angle(x[lv_nodes])
        self.node_segment = aha_segment(self.node_s, self.node_phi)
        self._depth(lv_nodes)
        self._directions(centroid)
        self._material_lines(levels, angles)

    # coordinates
    def height(self, p):
        return (np.asarray(p) - self.base) @ self.long / self.length

    def _centre_point(self, s):
        """Centerline point in the short-axis plane of each height ``s``."""
        s = np.atleast_1d(np.asarray(s, dtype=float))
        sc = np.clip(s, self._centre_s[0], self._centre_s[-1])
        q = np.stack([np.interp(sc, self._centre_s, self._centre_base[:, k]) for k in range(3)], -1)
        return q + (s * self.length)[:, None] * self.long

    def _radial(self, p):
        p = np.atleast_2d(np.asarray(p, dtype=float))
        rel = p - self._centre_point(self.height(p))
        return rel - np.outer(rel @ self.long, self.long)

    def angle(self, p):
        rel = self._radial(np.atleast_2d(p))
        return np.degrees(np.arctan2(rel @ self._e2, rel @ self._e1))

    def _insertions(self, override):
        if override is not None:
            anterior, inferior = (float(a) for a in override)
            source = "override"
            counts = (0, 0)
        else:
            if not len(self.rv_free_cells):
                raise ValueError("RV insertion needs RV free-wall cells")
            lv_set = np.unique(self.mesh.cells[self.lv_cells])
            rv_set = np.unique(self.mesh.cells[self.rv_free_cells])
            epi = self.mesh.surface_nodes(EPICARDIUM_SURFACE)
            junction = np.intersect1d(np.intersect1d(lv_set, rv_set), epi)
            s = self.height(self.x[junction])
            junction = junction[(s > 0.15) & (s < 0.85)]
            phi = self.angle(self.x[junction])
            a, b = phi[phi > 0], phi[phi < 0]
            if len(a) < 3 or len(b) < 3:
                raise ValueError("RV insertion lines not found on both sides of the septum")
            anterior, inferior = float(np.median(a)), float(np.median(b))
            source = "lv/rv-free-wall junction on the epicardium, 0.15 < s < 0.85, median angle"
            counts = (len(a), len(b))
        # the septum is the arc between the insertions that contains the RV direction (0)
        return {
            "anterior_deg_from_rv_direction": anterior,
            "inferior_deg_from_rv_direction": inferior,
            "bisector_deg": 0.5 * (anterior + inferior),
            "separation_deg": anterior - inferior,
            "junction_nodes_anterior_inferior": counts,
            "source": source,
        }

    def _depth(self, lv_nodes):
        endo_nodes = np.unique(self.endo_tri)
        outer_nodes = np.setdiff1d(np.unique(self.outer_tri), endo_nodes)
        d_endo = cKDTree(self.x[endo_nodes]).query(self.x[lv_nodes])[0]
        d_outer = cKDTree(self.x[outer_nodes]).query(self.x[lv_nodes])[0]
        depth = np.zeros(len(self.x))
        depth[lv_nodes] = d_endo / np.maximum(d_endo + d_outer, 1e-12)
        self.node_depth = depth[lv_nodes]
        self._depth_all = depth
        self.cell_depth = depth[self.cells].mean(1)

    def _directions(self, centroid):
        """Reference-state local (l, c, r) per cell; NaN where undefined."""
        # transmural gradient of the depth, smoothed once cell -> node -> cell
        grad_n = np.einsum("nki,nk->ni", self._shape_gradients(), self._depth_all[self.cells])
        node_sum = np.zeros((len(self.x), 3))
        weight = np.zeros(len(self.x))
        for k in range(4):
            np.add.at(node_sum, self.cells[:, k], grad_n * self.cell_volume[:, None])
            np.add.at(weight, self.cells[:, k], self.cell_volume)
        node_grad = node_sum / np.maximum(weight, 1e-30)[:, None]
        radial = node_grad[self.cells].mean(1)
        rel = self._radial(centroid)
        circ = np.cross(self.long, rel)
        circ /= np.maximum(np.linalg.norm(circ, axis=1, keepdims=True), 1e-30)
        radial = radial - np.sum(radial * circ, axis=1, keepdims=True) * circ
        norm = np.linalg.norm(radial, axis=1, keepdims=True)
        radial = radial / np.maximum(norm, 1e-30)
        longitudinal = np.cross(circ, radial)
        bad = (norm[:, 0] < 1e-6) | (np.linalg.norm(rel, axis=1) < 1e-4)
        directions = np.stack([longitudinal, circ, radial], axis=1)
        directions[bad] = np.nan
        self.cell_directions = directions

    def _shape_gradients(self):
        """Gradient of the 4 linear shape functions per cell in the reference state (n, 4, 3)."""
        g = self.reference_inverse  # rows: gradients of N1..N3
        n0 = -g.sum(1, keepdims=True)
        return np.concatenate([n0, g], axis=1)

    # material lines
    def _surface_point(self, hit, triangles):
        _, tri, u, v = hit
        return triangles[tri], np.array([1.0 - u - v, u, v])

    def _material_lines(self, levels, angles):
        x = self.x
        s_levels = np.linspace(*LEVEL_RANGE, levels)
        phi = np.arange(angles) * 360.0 / angles
        e1, e2 = self._e1, self._e2
        dirs = np.cos(np.radians(phi))[:, None] * e1 + np.sin(np.radians(phi))[:, None] * e2
        origins, directions = [], []
        for s in s_levels:
            c = self._centre_point(s)[0]
            origins.extend([c] * angles)
            directions.extend(dirs)
        # apex chord along the long axis
        origins.append(self.apex - 1e-4 * self.long)
        directions.append(self.long)
        origins, directions = np.array(origins), np.array(directions)
        endo_hits = _ray_hits(origins, directions, x[self.endo_tri])
        outer_hits = _ray_hits(origins, directions, x[self.exit_tri])
        n = len(origins)
        ids = {layer: np.zeros((n, 4), int) for layer in ("endo", "mid", "epi")}
        weights = {layer: np.full((n, 4), np.nan) for layer in ("endo", "mid", "epi")}
        valid = np.zeros(n, bool)
        mid_points = np.full((n, 3), np.nan)
        hit_counts = np.zeros(n, int)
        for r in range(n):
            hits = endo_hits[r]
            hit_counts[r] = len(hits)
            if r == n - 1:
                t_endo = 1e-4
                ids["endo"][r] = [self.apex_node] * 4
                weights["endo"][r] = [1.0, 0, 0, 0]
            else:
                if not hits:
                    continue
                hit = hits[-1]  # outermost endocardial crossing: the wall, not a trabecula
                t_endo = hit[0]
                nodes, w = self._surface_point(hit, self.endo_tri)
                ids["endo"][r, :3], weights["endo"][r] = nodes, np.r_[w, 0.0]
                ids["endo"][r, 3] = nodes[0]
            beyond = [h for h in outer_hits[r] if h[0] > t_endo + 1e-6]
            if not beyond or beyond[0][0] - t_endo > MAX_THICKNESS_M:
                continue
            nodes, w = self._surface_point(beyond[0], self.exit_tri)
            ids["epi"][r, :3], weights["epi"][r] = nodes, np.r_[w, 0.0]
            ids["epi"][r, 3] = nodes[0]
            valid[r] = True
        endo_xyz = embed_points(x, ids["endo"], np.nan_to_num(weights["endo"]))
        epi_xyz = embed_points(x, ids["epi"], np.nan_to_num(weights["epi"]))
        mid_points[valid] = 0.5 * (endo_xyz[valid] + epi_xyz[valid])
        tree = cKDTree(x[self.cells].mean(1))
        cell, w = _locate(mid_points[valid], x, self.cells, tree)
        located = np.flatnonzero(valid)
        ids["mid"][located] = np.where(cell[:, None] >= 0, self.cells[np.maximum(cell, 0)], 0)
        weights["mid"][located] = w
        valid[located[cell < 0]] = False
        self.point_ids, self.point_weights, self.point_valid = ids, weights, valid
        self.point_hit_counts = hit_counts
        self.s_levels, self.phi_levels = s_levels, phi
        K, J, apex = levels, angles, n - 1
        grid = np.arange(K * J).reshape(K, J)
        circ = np.stack([grid.ravel(), np.roll(grid, -1, axis=1).ravel()], 1)
        long_pairs = np.stack([grid[:-1].ravel(), grid[1:].ravel()], 1)
        long_pairs = np.vstack([long_pairs, np.stack([grid[-1], np.full(J, apex)], 1)])
        radial = np.arange(n)[:, None]
        self.pairs = {"longitudinal": long_pairs, "circumferential": circ, "radial": radial}
        self.reference_points = {
            layer: embed_points(x, ids[layer], np.nan_to_num(weights[layer]))
            for layer in ("endo", "mid", "epi")
        }
        self.line_segments, self.line_reference, self.line_region = {}, {}, {}
        for component, pairs in self.pairs.items():
            if component == "radial":
                keep = valid
                mid = 0.5 * (self.reference_points["endo"] + self.reference_points["epi"])
                self.line_segments[("radial", "full")] = np.flatnonzero(keep)
                ref = np.linalg.norm(
                    self.reference_points["epi"] - self.reference_points["endo"], axis=1
                )
                self.line_reference[("radial", "full")] = ref[keep]
                region = aha_segment(self.height(mid[keep]), self.angle(mid[keep]))
                self.line_region[("radial", "full")] = region
                continue
            keep = valid[pairs[:, 0]] & valid[pairs[:, 1]]
            for layer in ("endo", "mid", "epi"):
                p = self.reference_points[layer]
                kept = pairs[keep]
                ref = segment_lengths(p, kept)
                good = ref > 1e-6
                self.line_segments[(component, layer)] = kept[good]
                self.line_reference[(component, layer)] = ref[good]
                mid = 0.5 * (p[kept[good, 0]] + p[kept[good, 1]])
                self.line_region[(component, layer)] = aha_segment(
                    self.height(mid), self.angle(mid)
                )

    # strain at one state
    def strain(self, x):
        """Strain array (component, measure, layer, region) at positions ``x``."""
        out = np.full((len(COMPONENTS), len(MEASURES), len(LAYERS), len(REGIONS)), np.nan)
        points = {
            layer: embed_points(x, self.point_ids[layer], np.nan_to_num(self.point_weights[layer]))
            for layer in ("endo", "mid", "epi")
        }
        for (component, layer), segments in self.line_segments.items():
            if component == "radial":
                length = np.linalg.norm(points["epi"][segments] - points["endo"][segments], axis=1)
            else:
                length = segment_lengths(points[layer], segments)
            ref = self.line_reference[(component, layer)]
            region = self.line_region[(component, layer)]
            values = _aggregate_lengths(length, ref, region)
            out[COMPONENTS.index(component), 0, LAYERS.index(layer)] = values
        e = green_lagrange(self.reference_inverse, x, self.cells)
        comps = directional_components(e, self.cell_directions)
        ok = np.isfinite(comps).all(0)
        bands = {
            "endo": self.cell_depth < 1 / 3,
            "mid": (self.cell_depth >= 1 / 3) & (self.cell_depth < 2 / 3),
            "epi": self.cell_depth >= 2 / 3,
            "full": np.ones(len(self.cells), bool),
        }
        for layer, band in bands.items():
            mask = band & ok
            for c in range(3):
                out[c, 1, LAYERS.index(layer)] = _aggregate_cells(
                    comps[c, mask], self.cell_volume[mask], self.cell_segment[mask]
                )
        return out


def _regional(segment_values, pooled_rings, pooled_global, include_apex):
    out = np.full(len(REGIONS), np.nan)
    out[:17] = segment_values
    for name, value in pooled_rings.items():
        out[REGIONS.index(name)] = value
    out[REGIONS.index("global")] = pooled_global
    take = segment_values if include_apex else segment_values[:16]
    finite = take[np.isfinite(take)]
    out[REGIONS.index("global_segment_mean")] = finite.mean() if len(finite) else np.nan
    return out


def _aggregate_lengths(length, reference, segment):
    per = pooled_length_strain(length, reference, segment - 1, 17)
    rings = {}
    for name, r in RINGS.items():
        m = np.isin(segment, list(r))
        rings[name] = pooled_length_strain(length[m], reference[m], np.zeros(int(m.sum()), int), 1)[
            0
        ]
    total = pooled_length_strain(length, reference, np.zeros(len(length), int), 1)[0]
    return _regional(per, rings, total, include_apex=np.isfinite(per[16]))


def _aggregate_cells(values, volume, segment):
    per = weighted_mean(values, volume, segment - 1, 17)
    rings = {}
    for name, r in RINGS.items():
        m = np.isin(segment, list(r))
        rings[name] = weighted_mean(values[m], volume[m], np.zeros(int(m.sum()), int), 1)[0]
    total = weighted_mean(values, volume, np.zeros(len(values), int), 1)[0]
    return _regional(per, rings, total, include_apex=True)


# ------------------------------------------------------------------------------ events
def _index(times, t):
    return None if t is None else int(np.argmin(np.abs(times - t)))


def cardiac_events(record):
    """Reference (end-diastole) and event clocks recoverable from the saved record."""
    times = np.asarray(record.times, dtype=float)
    circulation = record.series("circulation")
    volume = np.asarray(circulation, dtype=float)[:, CAVITY_VOLUME_INDICES[0]]
    if not np.isfinite(volume).all():
        raise ValueError("Saved LV volume has missing values; no end-diastole")
    frames, _ = end_diastole_frames(volume)
    if not frames:
        raise ValueError("No end-diastole: LV volume never peaks and then falls")
    ed = int(frames[0])
    events = {"ed_s": float(times[ed])}
    notes = {
        "ed_s": (
            "first saved frame of largest LV volume (circulation LvVolume) that is followed by a "
            "fall of a quarter of the record's volume swing, at least 2 ml "
            "(diagnostics.inspection_physiology.end_diastole_frames)"
        )
    }
    aortic = record.series("shell_aortic_area_m2")
    mitral = record.series("shell_mitral_area_m2")
    av = valve_events(times, aortic) if aortic is not None else {}
    avo, avc = av.get("opening_s"), av.get("closure_s")
    events["avo_s"], events["avc_s"] = avo, avc
    notes["avo_s"] = notes["avc_s"] = (
        "aortic shell orifice area rises above / falls below max(2 x min, 5 % of peak) "
        "(diagnostics.beat_compare.valve_events)"
    )
    mvc = mvo = None
    if mitral is not None:
        stop = _index(times, avo) if avo is not None else ed + 1
        mvc = valve_events(times[: stop + 1], mitral[: stop + 1]).get("closure_s")
        if avc is not None:
            start = _index(times, avc)
            mvo = valve_events(times[start:], mitral[start:]).get("opening_s")
            if mvo is not None and mvo <= times[start]:
                mvo = None  # still open at aortic closure: no recovered opening
    events["mvc_s"], events["mvo_s"] = mvc, mvo
    notes["mvc_s"] = (
        "first mitral shell area fall below the same threshold after its pre-ejection peak"
    )
    notes["mvo_s"] = "first mitral shell area rise above the same threshold after aortic closure"
    after = np.arange(len(times)) >= ed
    if mvo is not None:
        after &= times <= mvo
    events["lv_volume_min_s"] = float(times[after][np.argmin(volume[after])])
    notes["lv_volume_min_s"] = "smallest saved LV volume between end-diastole and mitral opening"
    events["es_s"] = avc if avc is not None else events["lv_volume_min_s"]
    notes["es_s"] = "aortic valve closure (echo convention); LV volume minimum if AVC is missing"
    ecg = None
    try:
        ecg = record.ecg()
    except (FileNotFoundError, KeyError, ValueError):
        ecg = None
    if ecg is not None and len(ecg["time_s"]):
        window = ecg["time_s"] <= (avc if avc is not None else times[-1])
        lead_ii = ecg["leads_v"][window, 1]
        events["ecg_r_peak_lead_ii_s"] = float(ecg["time_s"][window][np.argmax(lead_ii)])
        notes["ecg_r_peak_lead_ii_s"] = (
            "maximum of synthetic, uncalibrated lead II before aortic closure (1 ms ECG clock)"
        )
    return ed, events, notes, volume


# ------------------------------------------------------------------------------ one run


def load_case_mesh(case_npz):
    with np.load(case_npz) as case:
        return Mesh(
            x=case["initial_position"].copy(),
            cells=case["cells"].copy(),
            labels=case["parameters"][:, 10].round().astype(np.int64),
            triangles=case["triangles"].copy(),
            surface_ids=case["surface_ids"].copy(),
            fixed=case["fixed"].any(1),
        )


def analysis_identity():
    source = Path(__file__)
    try:
        commit = subprocess.run(
            ["git", "-C", str(source.parent), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "-C", str(source.parent), "status", "--porcelain", "--", str(source)],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
        )
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = None, None
    return {
        "module": "cardioforger.diagnostics.myocardial_strain",
        "implementation_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "git_commit": commit,
        "module_modified_since_commit": dirty,
    }


def extract(run, *, case_npz=None, levels=DEFAULT_LEVELS, angles=DEFAULT_ANGLES, log=print):
    """Strain arrays and metadata of one saved beat; reads the record and case only."""
    run = Path(run)
    record = BeatRecord.open(run)
    if record.layout != "unified":
        raise ValueError("A unified beat record is required")
    times = np.asarray(record.times, dtype=float)
    steps = np.diff(times)
    cadence = float(np.median(steps))
    if not np.allclose(steps, cadence, rtol=0, atol=1e-9):
        raise ValueError("Non-uniform saved cadence; strain curves need the native clock")
    manifest = record.provenance or {}
    provenance = manifest.get("provenance", {})
    recorded_case = provenance.get("case_npz")
    case_npz = Path(case_npz or recorded_case)
    case_sha = file_sha256(case_npz)
    if provenance.get("case_npz_sha256") and provenance["case_npz_sha256"] != case_sha:
        raise ValueError("Prepared case differs from the one recorded with the beat")
    mesh = load_case_mesh(case_npz)
    static = record.static.mesh
    if not (
        np.array_equal(mesh.cells, static["cells"])
        and np.array_equal(mesh.labels, np.asarray(static["cell_labels"]).round().astype(int))
        and np.array_equal(mesh.triangles, static["triangles"])
    ):
        raise ValueError("Case topology or labels differ from the recorded mesh")
    ed, events, notes, volume = cardiac_events(record)
    reference = np.asarray(record._arrays(ed, ["position"])["position"], dtype=float)
    log(f"{run}: reference frame {ed} ({times[ed]:.3f} s), building LV model")
    model = LVModel(mesh, reference, levels=levels, angles=angles)
    strain = np.full(
        (len(COMPONENTS), len(MEASURES), len(LAYERS), len(REGIONS), len(times)), np.nan
    )
    for row in record.iter_arrays(["position"]):
        strain[..., row["index"]] = model.strain(np.asarray(row["position"], dtype=float))
    pressures = record.series("pressure_mmhg_lv_ra_rv_la")
    series = {
        "lv_volume_ml": volume,
        "pressure_mmhg_lv_ra_rv_la": np.asarray(pressures, dtype=float),
        "shell_aortic_area_m2": np.asarray(record.series("shell_aortic_area_m2"), dtype=float),
        "shell_mitral_area_m2": np.asarray(record.series("shell_mitral_area_m2"), dtype=float),
    }
    counts = {}
    for (component, layer), region in model.line_region.items():
        counts[f"{component}/{layer}"] = np.bincount(region, minlength=18)[1:].tolist()
    segment_volume = np.bincount(model.cell_segment - 1, weights=model.cell_volume, minlength=17)
    metadata = {
        "schema": SCHEMA,
        "run": str(run.resolve()),
        "record": {
            "layout": record.layout,
            "layout_version": record.layout_version,
            "record_detail": record.record_detail,
            "run_id": provenance.get("run_id"),
            "manifest_status": manifest.get("status"),
            "frames": len(times),
            "first_time_s": float(times[0]),
            "last_time_s": float(times[-1]),
        },
        "frame_interval_s": cadence,
        "frame_interval_source": "median and uniformity of the saved record clock (rec.times)",
        "curves": (
            "native saved cadence; no resampling, smoothing or filtering of any stored curve"
        ),
        "case": {"path": str(case_npz.resolve()), "sha256": case_sha},
        "reference": {
            "frame": ed,
            "time_s": float(times[ed]),
            "choice": "end-diastole: " + notes["ed_s"],
            "lv_volume_ml": float(volume[ed]),
        },
        "events_s": events,
        "event_definitions": notes,
        "beat_context": (
            "Each run is one beat started from rest: the frames before end-diastole are the "
            "first filling from the initial state, not a periodic steady state, and the record "
            "ends before the next end-diastole. Strain before the reference frame is relative "
            "to that later reference and is not a previous beat."
        ),
        "geometry": {
            "lv_cells": len(model.lv_cells),
            "rv_free_wall_cells": len(model.rv_free_cells),
            "lv_myocardial_volume_ml_at_reference": float(model.cell_volume.sum() * 1e6),
            "long_axis_unit": model.long.tolist(),
            "base_point_m": model.base.tolist(),
            "endocardial_apex_node": model.apex_node,
            "base_to_endocardial_apex_mm": model.length * 1e3,
            "septal_bisector_unit": model._e1.tolist(),
            "anterior_unit": model._e2.tolist(),
            "rv_insertions": model.insertions,
            "pulmonary_ring_anterior_offset_mm": model.pulmonary_anterior_mm,
            "anterior_sign_check": (
                None
                if model.pulmonary_anterior_mm is None
                else bool(model.pulmonary_anterior_mm > 0)
            ),
            "transmural_chord_mm_at_reference_p10_p50_p90": (
                np.percentile(model.line_reference[("radial", "full")], [10, 50, 90]) * 1e3
            ).tolist(),
            "cells_above_base_plane_fraction": float((model.cell_s < 0).mean()),
            "segment_volume_fraction": (segment_volume / segment_volume.sum()).tolist(),
            "segment_cell_counts": np.bincount(model.cell_segment, minlength=18)[1:].tolist(),
            "material_grid": {
                "levels": levels,
                "angles": angles,
                "level_range_s": list(LEVEL_RANGE),
                "valid_point_fraction": float(model.point_valid.mean()),
            },
            "line_counts_per_segment": counts,
            "cells_without_directions": int(np.isnan(model.cell_directions).any(axis=(1, 2)).sum()),
        },
        "analysis": analysis_identity(),
    }
    arrays = {
        "time_s": times,
        "strain": strain,
        "component_names": np.array(COMPONENTS),
        "measure_names": np.array(MEASURES),
        "layer_names": np.array(LAYERS),
        "region_names": np.array(REGIONS),
        "segment_names": np.array(SEGMENT_NAMES),
        "reference_index": np.array(ed),
        "reference_time_s": np.array(times[ed]),
        "lv_cell_ids": model.lv_cells,
        "lv_cell_segment": model.cell_segment.astype(np.int8),
        "lv_cell_height": model.cell_s,
        "lv_cell_angle_deg": model.cell_phi,
        "lv_cell_depth": model.cell_depth,
        "lv_cell_volume_m3": model.cell_volume,
        "lv_cell_directions_lcr": model.cell_directions,
        "lv_node_ids": model.lv_nodes,
        "lv_node_segment": model.node_segment.astype(np.int8),
        "rv_free_wall_cell_ids": model.rv_free_cells,
        "grid_height_levels": model.s_levels,
        "grid_angle_deg": model.phi_levels,
        "grid_point_valid": model.point_valid,
        **{f"grid_{layer}_node_ids": model.point_ids[layer] for layer in ("endo", "mid", "epi")},
        **{
            f"grid_{layer}_weights": np.nan_to_num(model.point_weights[layer])
            for layer in ("endo", "mid", "epi")
        },
        **{
            f"grid_{layer}_reference_m": model.reference_points[layer]
            for layer in model.reference_points
        },
        **{
            f"lines_{component}_{layer}_{name}": value
            for (component, layer) in model.line_segments
            for name, value in (
                ("points", model.line_segments[(component, layer)]),
                ("reference_length_m", model.line_reference[(component, layer)]),
                ("segment", model.line_region[(component, layer)].astype(np.int8)),
            )
        },
        **series,
    }
    return arrays, metadata


# ------------------------------------------------------------------------------ outputs
LONG_COLUMNS = ("run", "region", "component", "measure", "layer", "time_s", "strain")
SUMMARY_COLUMNS = (
    "run",
    "component",
    "measure",
    "layer",
    "region",
    "peak_strain",
    "peak_time_s",
    "peak_time_from_ed_ms",
    "strain_at_es",
    "es_s",
    "window",
)


def long_rows(run_name, arrays):
    strain, times = arrays["strain"], arrays["time_s"]
    for c, component in enumerate(COMPONENTS):
        for m, measure in enumerate(MEASURES):
            for layer_index, layer in enumerate(LAYERS):
                for r, region in enumerate(REGIONS):
                    curve = strain[c, m, layer_index, r]
                    if not np.isfinite(curve).any():
                        continue
                    for t, value in zip(times, curve, strict=True):
                        if np.isfinite(value):
                            yield (
                                run_name,
                                region,
                                component,
                                measure,
                                layer,
                                f"{t:.6f}",
                                f"{value:.7g}",
                            )


def summary_rows(run_name, arrays, metadata, regions=REGIONS):
    """QC peaks: min (L, C) or max (R) between end-diastole and mitral opening (or record end)."""
    strain, times = arrays["strain"], arrays["time_s"]
    events = metadata["events_s"]
    ed, es, mvo = events["ed_s"], events.get("es_s"), events.get("mvo_s")
    window = (times >= ed - 1e-9) & (times <= (mvo if mvo is not None else times[-1]) + 1e-9)
    label = "ed..mvo" if mvo is not None else "ed..end"
    for c, component in enumerate(COMPONENTS):
        for m, measure in enumerate(MEASURES):
            for layer_index, layer in enumerate(LAYERS):
                for region in regions:
                    curve = strain[c, m, layer_index, REGIONS.index(region)]
                    values = np.where(window, curve, np.nan)
                    if not np.isfinite(values).any():
                        continue
                    k = np.nanargmax(values) if component == "radial" else np.nanargmin(values)
                    at_es = curve[int(np.argmin(np.abs(times - es)))] if es is not None else None
                    yield (
                        run_name,
                        component,
                        measure,
                        layer,
                        region,
                        f"{values[k]:.7g}",
                        f"{times[k]:.6f}",
                        f"{(times[k] - ed) * 1e3:.1f}",
                        "" if at_es is None else f"{at_es:.7g}",
                        "" if es is None else f"{es:.6f}",
                        label,
                    )


def quality(arrays, metadata):
    """Reference-frame zero check and second-difference roughness of the global curves."""
    strain = arrays["strain"]
    ref = int(arrays["reference_index"])
    g = REGIONS.index("global")
    roughness = {}
    for c, component in enumerate(COMPONENTS):
        for m, measure in enumerate(MEASURES):
            for layer_index, layer in enumerate(LAYERS):
                curve = strain[c, m, layer_index, g]
                if not np.isfinite(curve).all():
                    continue
                second = np.abs(np.diff(curve, 2))
                roughness[f"{component}/{measure}/{layer}"] = {
                    "max_abs_second_difference": float(second.max()),
                    "median_abs_second_difference": float(np.median(second)),
                    "range": float(np.ptp(curve)),
                }
    return {
        "max_abs_strain_at_reference": float(np.nanmax(np.abs(strain[..., ref]))),
        "global_curve_roughness": roughness,
    }


def write_run(output, run_name, arrays, metadata):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    metadata = {**metadata, "run_name": run_name, "quality": quality(arrays, metadata)}
    metadata["files"] = {
        "arrays": "strain.npz",
        "long_table": "strain_long.csv",
        "summary": "strain_summary.csv",
    }
    metadata["definitions"] = DEFINITIONS
    np.savez_compressed(output / "strain.npz", **arrays)
    with open(output / "strain_long.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(LONG_COLUMNS)
        writer.writerows(long_rows(run_name, arrays))
    with open(output / "strain_summary.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(SUMMARY_COLUMNS)
        writer.writerows(summary_rows(run_name, arrays, metadata))
    (output / "strain.json").write_text(json.dumps(metadata, indent=2, default=_json) + "\n")
    return metadata


def _json(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value))


DEFINITIONS = {
    "units": "dimensionless fraction (multiply by 100 for percent); no percent values are stored",
    "sign": "shortening/thinning negative, lengthening/thickening positive",
    "reference": "end-diastole of the same record (see reference)",
    "strain_axes": "strain[component, measure, layer, region, time]",
    "lagrangian_length": (
        "engineering strain L(t)/L0 - 1 of material line segments fixed at the reference: "
        "longitudinal = base-to-apex meridian segments, circumferential = short-axis ring "
        "segments, radial = transmural chord from the endocardial to the outer point "
        "(wall-thickness change, layer 'full' only). Regional and global values pool lengths: "
        "sum L / sum L0 - 1 over the segments whose reference midpoint lies in the region."
    ),
    "green_lagrange_tensor": (
        "e.E.e with E = (F^T F - I)/2 per tetrahedron, F relative to the reference positions, "
        "e the reference-state longitudinal, circumferential and transmural unit vectors of the "
        "cell; reference-volume-weighted means per region and layer band"
    ),
    "layers": (
        "lagrangian_length: endo = endocardial surface points, mid = midpoint of endocardial "
        "and outer point located in its reference tetrahedron, epi = outer point (epicardium; "
        "the RV-side septal surface for the septum). green_lagrange_tensor: transmural depth "
        "thirds of the cell (0 endocardium, 1 outer surface); full = all LV cells"
    ),
    "regions": (
        "seg01..seg17 AHA segments; ring_basal (1-6), ring_mid (7-12), ring_apical (13-16) and "
        "global pooled over all lines or cells; global_segment_mean = unweighted mean of the "
        "available segment values (16 for longitudinal/circumferential lengths, which have no "
        "line inside the apical cap)"
    ),
    "frame": (
        "long axis: mitral disk centroid to LV endocardial apex at the reference "
        "(core.shape_variant.heart_frame); height s = 0 at the mitral plane, 1 at the "
        "endocardial apex; centreline = LV endocardial node centroids in 0.04-high slabs; "
        "angle about the centreline, 0 at the bisector of the RV insertion lines, positive "
        "towards anatomical anterior (-y of the source frame, ecg.config)"
    ),
    "aha_segments": (
        "basal s < 1/3, mid 1/3..2/3, apical 2/3..1, apex cap s >= 1 (segment 17); s < 0 counts "
        "as basal. 60 degree sectors: anteroseptal [0, 60), anterior [60, 120), anterolateral "
        "[120, 180), inferolateral [-180, -120), inferior [-120, -60), inferoseptal [-60, 0); "
        "apical 90 degree sectors: septal [-45, 45), anterior [45, 135), lateral, inferior "
        "[-135, -45). Cells by reference centroid, lines by reference midpoint."
    ),
    "lv_myocardium": (
        "labels 30/31 minus RV free wall: a ventricular cell is RV free wall when its mean "
        "graph distance (mesh edges) to the RV endocardium (130) and to the epicardium (160) "
        "are both shorter than to the LV endocardium (131). The septum belongs to the LV."
    ),
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run", type=Path, required=True, help="beat record directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--name", help="run name in the tables (default: parent folder name)")
    parser.add_argument("--case", type=Path, help="case.npz (default: recorded in the manifest)")
    parser.add_argument("--levels", type=int, default=DEFAULT_LEVELS)
    parser.add_argument("--angles", type=int, default=DEFAULT_ANGLES)
    args = parser.parse_args(argv)
    arrays, metadata = extract(args.run, case_npz=args.case, levels=args.levels, angles=args.angles)
    name = args.name or args.run.resolve().parent.name
    write_run(args.output, name, arrays, metadata)


if __name__ == "__main__":
    main()
