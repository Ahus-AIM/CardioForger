"""Coronary vessel layers of the run viewer: seated trees carried with the heart wall.

The coronary arteries and veins are not part of the simulated mesh. They exist as centerline
graphs (points in mm, one radius per point) that were seated on one particular heart mesh. A
registry names, for each input heart mesh (sha256), the graphs seated on it; a run shows a tree
only when its reference geometry is that mesh. Nothing in a run directory is read except the
prepared case, and nothing is written there.

Carrying (``vessel-carry-v6``), every centerline point is bound once, in the reference shape:

* to the nearest outer-surface triangle of the heart (barycentric foot point and the seated
  offset in a frame of that triangle: tangent, tangent, vertex-normal-interpolated normal), so a
  vessel keeps its seated height above the wall while the wall moves and bends;
* to the tetrahedron nearest to it (barycentric, extrapolated outside the tissue), which gives
  the local deformation gradient (and the same motion for vessels deeper than ``SURFACE_MAX_MM``);
* where it lies inside a vein-entry bore (wall surface 2401), also to that bore's own wall: the
  least-squares affine map of the bore's wall nodes (both rims and the rings between). The
  point follows the bore fully inside and ``MOUTH_MM`` beyond its mouths, and blends to the
  surface binding over ``BLEND_MM`` after that.

The drawn tube has the seated radius everywhere except in and just outside a bore, where the
vein is compliant: its reference section is carried with the bore's affine map (scaled and
sheared) and never exceeds the bore's current outline. Rings have ``SIDES_THICK`` vertices from
``SIDES_SPLIT_MM`` radius upward and ``SIDES_THIN`` below; rings of different counts are joined by
a strip.

The carried points are only the targets of a per-frame relaxation (:mod:`vessel_relax`): the
drawn centerline is a bend-averse elastic line softly tied to them (firm along the wall normal,
soft along the surface, clamped in a bore and at an arterial stem on the aortic root), whose
stiffness grows with the fourth power of the calibre. Ring frames are parallel-transported along
the relaxed line from the root rings. This displays a carried geometry; it is not a
simulation of vessels, flow or vessel mechanics.
"""

import argparse
import hashlib
import json
import logging
import os
import shutil
from collections import defaultdict
from dataclasses import dataclass, replace
from itertools import pairwise
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse import csgraph
from scipy.spatial import cKDTree

from cardioforger.core.artifacts import artifact_root
from cardioforger.core.hashing import file_sha256
from cardioforger.diagnostics import vessel_relax as relax

LOG = logging.getLogger(__name__)
RULE = "vessel-carry-v6"
RELAX = relax.RelaxConfig()  # the relaxation parameters the viewer uses
ROOT_REACH_MM = 1.5  # an arterial end this near the aortic root wall is a stem, clamped to it
SIDES_THICK = 12  # ring vertices of a vessel of at least SIDES_SPLIT_MM radius
SIDES_THIN = 8
SIDES_SPLIT_MM = 1.0
FLARE_RADII = 1.0  # a side branch flares where it leaves its trunk, this many trunk radii out
FLARE_SHARE = 0.3  # by this share of the radius difference (1.1 radii when they are equal)
STRAIGHT_THROUGH = (
    0.8  # a trunk is drawn straight past a junction node this near its chord, in radii
)
MITRE_MAX = (
    1.5  # a ring at a bend is stretched in the bend plane by 1 / cos(half the turn), up to this
)
LOFT_RINGS = 2  # rings between a vein's end ring and the bore's outer rim loop
OPENING_RULE = "stub-end-ring-v1"  # a stub's free end ring is an opening (see stub_openings)
BORE_REACH_MM = 8.0  # a vein end this near a bore, aligned with it, is the vein of that bore
MOUTH_MM = 1.5  # a vein follows the bore fully this far beyond its mouth
BLEND_MM = 4.0  # then blends to the surface binding over this distance
MOUTH_RADII = 1.0  # a wide bore holds its vein for this many bore radii when that is longer
BLEND_RADII = 2.0  # and blends over this many
SURFACE_MAX_MM = 6.0
OUTLINE_BINS = 64
OUTLINE_MARGIN = 0.98
BORE_SURFACE = 2401
# Tissue boundary that is outside the heart: the epicardium (160) and the great vessels' outer
# wall, which carries no surface id; every named surface (chambers, lumen, closures, bores) is not.
OUTER_SURFACES = (160, -1)
PROXY_LABELS = (38, 39)  # blood-passage meshing proxies, not tissue
TREE_LAYERS = {"coronary_arteries": "arterial", "coronary_veins": "venous"}
LAYER_NAMES = {"coronary_arteries": "Coronary arteries", "coronary_veins": "Coronary veins"}
REGISTRY_ENV = "CARDIAC_RUN_VIEWER_VESSEL_REGISTRY"  # only to point at another registry
REGISTRY_DIRECTORY = "cardiac/viewer-vessels"  # under the artifact root: registry + graphs/


def default_registry_path():
    """The pinned registry the viewer uses unless told otherwise: ``vessel-registry.json`` in
    ``<artifact root>/cardiac/viewer-vessels/`` (graph files next to it, in ``graphs/``).
    Outside Git; found through :func:`cardioforger.core.artifacts.artifact_root`."""
    return artifact_root() / REGISTRY_DIRECTORY / "vessel-registry.json"


# What the viewer states next to the layers (the layer note).
NOTE = (
    "Coronary arteries and veins: seated centrelines carried with the wall and relaxed as "
    "bend-averse tubes, not simulated (no vessel mechanics or flow). Each point is first given "
    "its seated height above the epicardium as the wall moves; the line is then relaxed so that "
    "it may slide a little over the myocardium but refuses to follow the wall's wrinkles over a "
    "length of a few radii (thicker vessels turn less sharply). In a vein-entry bore and at its "
    "mouth a vein is held to the bore's own wall and its section conforms to the opening (never "
    "larger than it), blending back over a few mm; arterial stems are held to the aortic root "
    "wall. Radius is constant elsewhere. There is no ostium opening yet."
)
# Gates of a tree on a heart (see fit_report): every one must hold before a tree is registered.
GATES = {
    "centreline_points_in_tissue": 0,  # a centerline point inside a tetrahedron is a misfit
    # points closer to the outer surface than their radius; owner set 3 %
    # (was 2 %), one limit for both trees
    "tube_embedded_fraction_max": 0.03,
    "bore_offset_mm_max": 0.6,  # centerline distance from the bore axis in and at a bore
    "bore_reach_mm": 1.5,  # a vein ends inside a bore or within this of its mouth
    "bore_points_min": 3,  # every bore has a vein
}


def _unit(v, eps=1e-12):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, eps)


# ---------------------------------------------------------------------------------- geometry


def closest_on_triangles(p, a, b, c):
    """Closest point of triangles (a, b, c) to points p, all (n, 3); Ericson's region test."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = (ab * ap).sum(1), (ac * ap).sum(1)
    bp = p - b
    d3, d4 = (ab * bp).sum(1), (ac * bp).sum(1)
    cp = p - c
    d5, d6 = (ab * cp).sum(1), (ac * cp).sum(1)
    vc, vb, va = d1 * d4 - d3 * d2, d5 * d2 - d1 * d6, d3 * d6 - d5 * d4
    out = np.empty_like(p)
    done = np.zeros(len(p), bool)

    def put(mask, value):
        nonlocal done
        mask = mask & ~done
        out[mask] = value[mask]
        done |= mask

    put((d1 <= 0) & (d2 <= 0), a)
    put((d3 >= 0) & (d4 <= d3), b)
    put((d6 >= 0) & (d5 <= d6), c)
    with np.errstate(divide="ignore", invalid="ignore"):
        v = d1 / (d1 - d3)
        put((vc <= 0) & (d1 >= 0) & (d3 <= 0), a + v[:, None] * ab)
        w = d2 / (d2 - d6)
        put((vb <= 0) & (d2 >= 0) & (d6 <= 0), a + w[:, None] * ac)
        u = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        put((va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0), b + u[:, None] * (c - b))
        denominator = 1.0 / (va + vb + vc)
        face = a + ab * (vb * denominator)[:, None] + ac * (vc * denominator)[:, None]
    put(np.ones(len(p), bool), face)
    return out


def boundary_faces(cells):
    """Faces used by exactly one tetrahedron, wound outward: (faces (m, 3), owner (m,))."""
    cells = np.asarray(cells)
    local = np.array([[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]])
    faces = cells[:, local].reshape(-1, 3)
    owner = np.repeat(np.arange(len(cells)), 4)
    _, inverse, counts = np.unique(
        np.sort(faces, axis=1), axis=0, return_inverse=True, return_counts=True
    )
    once = counts[inverse.ravel()] == 1
    return faces[once], owner[once]


def orient_outward(nodes, cells, faces, owner):
    """Wind faces so their normal points away from the owner tetrahedron's fourth node."""
    a, b, c = (nodes[faces[:, k]] for k in range(3))
    normal = np.cross(b - a, c - a)
    opposite = nodes[cells[owner]].mean(1)  # centroid lies on the inner side of the face
    flip = ((opposite - a) * normal).sum(1) > 0
    out = faces.copy()
    out[flip] = faces[flip][:, [0, 2, 1]]
    return out


def barycentric(points, corners):
    """Barycentric coordinates (n, 4) of points (n, 3) in tetrahedra corners (n, 4, 3)."""
    edges = (corners[:, 1:] - corners[:, :1]).transpose(0, 2, 1)
    weights = np.linalg.solve(edges, (points - corners[:, 0])[..., None])[..., 0]
    return np.concatenate((1.0 - weights.sum(1, keepdims=True), weights), axis=1)


def triangle_barycentric(p, a, b, c):
    v0, v1, v2 = b - a, c - a, p - a
    d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
    d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
    denominator = np.maximum(d00 * d11 - d01 * d01, 1e-30)
    v = (d11 * d20 - d01 * d21) / denominator
    w = (d00 * d21 - d01 * d20) / denominator
    return np.stack((1.0 - v - w, v, w), axis=1)


def vertex_normals(nodes, faces, count=None):
    """Area-weighted unit vertex normals of outward-wound faces (zero where unused)."""
    a, b, c = (nodes[faces[:, k]] for k in range(3))
    area_normal = np.cross(b - a, c - a)
    total = np.zeros((len(nodes) if count is None else count, 3))
    for k in range(3):
        np.add.at(total, faces[:, k], area_normal)
    return _unit(total)


@dataclass
class TetBinding:
    cell: np.ndarray  # (n,) bound tetrahedron
    weights: np.ndarray  # (n, 4) barycentric, negative where extrapolated
    distance: np.ndarray  # (n,) distance of the point to its tetrahedron; 0 inside the tissue
    inside: np.ndarray  # (n,) bool
    inverse_edges: np.ndarray  # (n, 3, 3) inverse of the reference edge matrix


class TissueIndex:
    """Tetrahedra of one reference shape, searchable by containment and by nearest face."""

    def __init__(self, nodes, cells, candidates=24):
        self.nodes = np.asarray(nodes, float)
        self.cells = np.asarray(cells)
        self.candidates = candidates
        self.centroids = cKDTree(self.nodes[self.cells].mean(1))
        faces, owner = boundary_faces(self.cells)
        self.face_owner = owner
        self.faces = orient_outward(self.nodes, self.cells, faces, owner)
        self.face_tree = cKDTree(self.nodes[faces].mean(1))

    def containing(self, points):
        """(cell, weights) of the tetrahedron containing each point, cell -1 where none does."""
        k = min(self.candidates, len(self.cells))
        _, near = self.centroids.query(points, k=k)
        best = np.full(len(points), -np.inf)
        cell = np.full(len(points), -1)
        weights = np.zeros((len(points), 4))
        for j in range(near.shape[1]):
            tet = near[:, j]
            lam = barycentric(points, self.nodes[self.cells[tet]])
            low = lam.min(1)
            better = low > best
            best[better], cell[better], weights[better] = low[better], tet[better], lam[better]
        found = best >= -1e-9
        cell[~found] = -1
        return cell, weights

    def bind(self, points):
        """Bind points once: containing tetrahedron, else the owner of the nearest tissue face."""
        points = np.asarray(points, float)
        cell, weights = self.containing(points)
        inside = cell >= 0
        distance = np.zeros(len(points))
        if (~inside).any():
            face, nearest, _ = nearest_on_faces(
                self.nodes, self.faces, self.face_tree, points[~inside]
            )
            cell[~inside] = self.face_owner[face]
            distance[~inside] = nearest
        corners = self.nodes[self.cells[cell]]
        weights = np.where(inside[:, None], weights, barycentric(points, corners))
        edges = (corners[:, 1:] - corners[:, :1]).transpose(0, 2, 1)
        return TetBinding(cell, weights, distance, inside, np.linalg.inv(edges))


def nearest_on_faces(nodes, faces, tree, points, k=16):
    """(face index, distance, closest point) of the nearest of ``faces`` to each point.

    ``tree`` is a KD-tree of the face centroids that proposes candidates.
    """
    k = min(k, len(faces))
    _, near = tree.query(points, k=k)
    near = near.reshape(len(points), -1)
    best = np.full(len(points), np.inf)
    face = np.zeros(len(points), int)
    foot = np.zeros_like(points)
    for j in range(near.shape[1]):
        f = near[:, j]
        tri = nodes[faces[f]]
        q = closest_on_triangles(points, tri[:, 0], tri[:, 1], tri[:, 2])
        d = np.linalg.norm(points - q, axis=1)
        better = d < best
        best[better], face[better], foot[better] = d[better], f[better], q[better]
    return face, best, foot


def face_surface_ids(index, triangles, surface_ids):
    """Surface id of each boundary face of ``index`` (-1 for a face no named surface has)."""
    named = {}
    for t, s in zip(
        np.sort(np.asarray(triangles), axis=1).tolist(),
        np.asarray(surface_ids).tolist(),
        strict=True,
    ):
        named[tuple(t)] = s
    return np.array([named.get(tuple(sorted(f)), -1) for f in index.faces.tolist()])


def outer_faces(index, triangles, surface_ids):
    """Outward-wound tissue boundary faces on the outside of the heart (epicardium, vessel wall)."""
    ids = face_surface_ids(index, triangles, surface_ids)
    return index.faces[np.isin(ids, OUTER_SURFACES)]


def root_wall_faces(index, triangles, surface_ids, cell_labels):
    """Outer faces of the aortic wall (label 40 tetrahedra): where arterial stems start."""
    ids = face_surface_ids(index, triangles, surface_ids)
    return index.faces[(ids == -1) & (np.asarray(cell_labels)[index.face_owner] == 40)]


@dataclass
class SurfaceBinding:
    """Seated height above the outer surface: foot triangle and offset in its local frame."""

    faces: np.ndarray  # (F, 3) outer faces, outward
    face: np.ndarray  # (n,) foot triangle
    weights: np.ndarray  # (n, 3) barycentric foot
    offset: np.ndarray  # (n, 3) offset in (tangent 1, tangent 2, normal)
    height: np.ndarray  # (n,) signed height along the interpolated normal at seating


def _surface_frame(nodes, faces, face, weights, normals):
    corners = nodes[faces[face]]
    n = _unit(np.einsum("nk,nkd->nd", weights, normals[faces[face]]))
    t1 = corners[:, 1] - corners[:, 0]
    t1 = _unit(t1 - (t1 * n).sum(1, keepdims=True) * n)
    t2 = np.cross(n, t1)
    foot = np.einsum("nk,nkd->nd", weights, corners)
    return foot, t1, t2, n


def bind_to_surface(nodes, faces, points):
    tree = cKDTree(nodes[faces].mean(1))
    face, _, foot = nearest_on_faces(nodes, faces, tree, points)
    tri = nodes[faces[face]]
    weights = triangle_barycentric(foot, tri[:, 0], tri[:, 1], tri[:, 2])
    normals = vertex_normals(nodes, faces)
    foot, t1, t2, n = _surface_frame(nodes, faces, face, weights, normals)
    d = points - foot
    offset = np.stack(((d * t1).sum(1), (d * t2).sum(1), (d * n).sum(1)), axis=1)
    return SurfaceBinding(faces, face, weights, offset, offset[:, 2].copy())


# ---------------------------------------------------------------------------------- bores


@dataclass
class Bore:
    """One vein-entry hole: its wall nodes and their reference frame (all in mm)."""

    nodes: np.ndarray  # wall node ids
    centre: np.ndarray
    axis: np.ndarray
    reference: np.ndarray  # (b, 3) wall node offsets from the center
    inverse_scatter: np.ndarray  # inverse of the reference node scatter (3, 3)
    z0: float  # axial extent of the wall about the center
    z1: float
    radius: float  # median radial distance of the wall nodes
    side: np.ndarray  # reference unit vector perpendicular to the axis
    edges: np.ndarray = (
        None  # (e, 2) wall edges as rows of ``nodes``: their projection is the outline
    )
    rims: list = None  # the two rim loops: mesh node ids in cyclic order (the wall's free edges)
    wall: np.ndarray = None  # (t, 3) the bore wall's own triangles (mesh node ids)
    outer: int = None  # which rim loop is the outer one (the vein arrives at it); None: unknown
    rim_sign: float = 1.0  # sign that makes the rim loop's Newell normal point into the heart
    rim_centre0: np.ndarray = None  # reference center of the outer rim loop
    rim_axis0: np.ndarray = None  # reference axis: from the outer toward the inner rim loop
    planar: bool = False  # one flat loop (a stub's end ring), not a wall between two loops


def find_bores(nodes_mm, triangles, surface_ids):
    """Connected pieces of the bore wall surface with their axis, extent, radius and edges."""
    wall = np.asarray(triangles)[np.asarray(surface_ids) == BORE_SURFACE]
    if not len(wall):
        return []
    ids = np.unique(wall)
    local = np.searchsorted(ids, wall)
    edges = np.concatenate((local[:, [0, 1]], local[:, [1, 2]], local[:, [2, 0]]))
    graph = sparse.coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), (len(ids),) * 2)
    count, piece = csgraph.connected_components(graph, directed=False)
    bores = []
    for k in range(count):
        members = np.flatnonzero(piece == k)
        tris = wall[piece[local[:, 0]] == k]
        corners = nodes_mm[tris]
        normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        # the wall is a prism: its face normals are perpendicular to the axis
        _, vectors = np.linalg.eigh(normal.T @ normal / max(1e-12, (normal**2).sum()))
        axis = vectors[:, 0]
        points = nodes_mm[ids[members]]
        centre = points.mean(0)
        along = (points - centre) @ axis
        radial = np.linalg.norm((points - centre) - np.outer(along, axis), axis=1)
        offsets = points - centre
        helper = np.eye(3)[np.argmin(np.abs(axis))]
        side = _unit(np.cross(axis, helper))
        rims = rim_loops(tris)
        bores.append(
            Bore(
                ids[members],
                centre,
                axis,
                offsets,
                np.linalg.inv(offsets.T @ offsets),
                float(along.min()),
                float(along.max()),
                float(np.median(radial)),
                side,
                np.unique(
                    np.sort(np.searchsorted(members, edges[piece[edges[:, 0]] == k]), axis=1),
                    axis=0,
                ),
                rims,
                tris,
            )
        )
    return bores


def stub_openings(nodes_mm, triangles, surface_ids, cs_root):
    """The opening a vein ends on that is not a bore: the free end ring of a passive stub of the
    heart mesh (the registry's ``cs_root`` of kind ``stub_end_ring``). It is the closed loop of
    free surface edges, on any surface of the mesh other than the bore walls, whose center is
    nearest to the registered center (within 1 mm). Returns [] when there is none."""
    if not cs_root or cs_root.get("kind") != "stub_end_ring":
        return []
    target = np.asarray(cs_root["centre_mm"], float)
    triangles, surface_ids = np.asarray(triangles), np.asarray(surface_ids)
    best = None
    for surface in np.unique(surface_ids):
        if surface == BORE_SURFACE:
            continue
        for loop in rim_loops(triangles[surface_ids == surface]):
            centre = nodes_mm[np.asarray(loop)].mean(0)
            gap = float(np.linalg.norm(centre - target))
            if gap < 1.0 and (best is None or gap < best[0]):
                best = (gap, np.asarray(loop))
    if best is None:
        return []
    loop = best[1]
    centre, normal = rim_frame(nodes_mm, loop)
    offsets = nodes_mm[loop] - centre
    helper = np.eye(3)[np.argmin(np.abs(normal))]
    k = len(loop)
    return [
        Bore(
            loop,
            centre,
            normal,
            offsets,
            np.linalg.pinv(offsets.T @ offsets),
            0.0,
            0.0,
            float(np.linalg.norm(offsets, axis=1).mean()),
            _unit(np.cross(normal, helper)),
            np.stack([np.arange(k), (np.arange(k) + 1) % k], axis=1),
            [loop],
            np.zeros((0, 3), dtype=np.int64),
            planar=True,
        )
    ]


def rim_frame(nodes_mm, loop):
    """Center and (Newell) normal of a closed loop of mesh nodes."""
    pts = nodes_mm[np.asarray(loop)]
    centre = pts.mean(0)
    normal = np.cross(pts - centre, np.roll(pts, -1, axis=0) - centre).sum(0)
    return centre, _unit(normal)


def seat_rims(bores, nodes_mm, points, weights):
    """Decide each bore's outer rim loop (the one nearest the line that follows the bore) and
    store the reference frame of that loop: center, axis (outer toward inner) and the sign that
    orients its Newell normal along it."""
    for k, bore in enumerate(bores):
        if not bore.rims or len(bore.rims) > 2:
            continue
        mine = weights[:, k] > 0.5 if weights.shape[1] else np.zeros(len(points), bool)
        if not mine.any():
            continue
        centres = [nodes_mm[np.asarray(loop)].mean(0) for loop in bore.rims]
        bore.outer = int(
            np.argmin([np.linalg.norm(points[mine].mean(0) - centre) for centre in centres])
        )
        c_out, normal = rim_frame(nodes_mm, bore.rims[bore.outer])
        if len(bore.rims) == 1:  # a flat end ring: into the heart is away from its vein
            along = _unit(c_out - points[mine].mean(0))
            along = normal if normal @ along >= 0 else -normal
        else:
            along = _unit(centres[1 - bore.outer] - centres[bore.outer])
        bore.rim_sign = 1.0 if normal @ along >= 0 else -1.0
        bore.rim_centre0, bore.rim_axis0 = c_out, along


def rim_loops(triangles):
    """Closed loops of mesh nodes along the free edges of a surface piece, each in cyclic order.

    A bore's wall is an open prism; its two rims are the edges that belong to one triangle only.
    """
    count = defaultdict(int)
    for tri in np.asarray(triangles):
        for k in range(3):
            count[tuple(sorted((int(tri[k]), int(tri[(k + 1) % 3]))))] += 1
    neighbours = defaultdict(list)
    for (a, b), c in count.items():
        if c == 1:
            neighbours[a].append(b)
            neighbours[b].append(a)
    loops, seen = [], set()
    for start in sorted(neighbours):
        if start in seen:
            continue
        loop, previous, current = [start], None, start
        seen.add(start)
        while True:
            options = [v for v in neighbours[current] if v != previous and v not in seen]
            if not options:
                break
            previous, current = current, options[0]
            loop.append(current)
            seen.add(current)
        loops.append(np.array(loop, dtype=np.int64))
    return loops


def _smooth_down(distance, width):
    """1 at distance <= 0 falling smoothly to 0 at ``width``."""
    s = np.clip(1.0 - distance / width, 0.0, 1.0)
    return s * s * (3.0 - 2.0 * s)


def _smooth_up(value, low, high):
    """0 at ``low`` rising smoothly to 1 at ``high``."""
    s = np.clip((value - low) / (high - low), 0.0, 1.0)
    return s * s * (3.0 - 2.0 * s)


def point_tangents(points, edges):
    """Unit direction (sign arbitrary) of the centerline at every point of a graph."""
    neighbours = defaultdict(list)
    for a, b in edges:
        neighbours[int(a)].append(int(b))
        neighbours[int(b)].append(int(a))
    tangent = np.zeros_like(points, dtype=float)
    for i in range(len(points)):
        others = neighbours[i]
        directions = _unit(points[others] - points[i]) if others else np.zeros((1, 3))
        if len(others) >= 2:  # the most opposed pair is the way through a junction
            gram = directions @ directions.T
            a, b = np.unravel_index(np.argmin(gram), gram.shape)
            tangent[i] = _unit(directions[b] - directions[a])
        else:
            tangent[i] = directions[0]
    return tangent


def bore_weights(points, bore, tangents=None, radius=None):
    """Weight (0..1) with which each point follows ``bore`` rather than the outer surface.

    Geometric: 1 within the wall's axial extent and radius and ``MOUTH_MM`` beyond its mouths,
    then falling to 0 over ``BLEND_MM``. When the centerline's tangent and radius are given,
    only the bore's own vein
    follows it: aligned with the axis (cos 0.6 to 0.85) and of the bore's calibre (0.4 to 0.7
    of its radius), so a small vessel passing across the opening is not squeezed into it.
    """
    along = (points - bore.centre) @ bore.axis
    radial = np.linalg.norm((points - bore.centre) - np.outer(along, bore.axis), axis=1)
    mouth, blend = (
        max(MOUTH_MM, MOUTH_RADII * bore.radius),
        max(BLEND_MM, BLEND_RADII * bore.radius),
    )
    beyond = np.maximum(np.maximum(bore.z0 - along, along - bore.z1) - mouth, 0.0)
    outside = np.maximum(radial - bore.radius, 0.0)
    weight = _smooth_down(beyond, blend) * _smooth_down(outside, 0.5 * bore.radius)
    if tangents is not None:
        weight = weight * _smooth_up(np.abs(tangents @ bore.axis), 0.6, 0.85)
    if radius is not None:
        weight = weight * _smooth_up(np.asarray(radius) / bore.radius, 0.4, 0.7)
    return weight


@dataclass
class BoreState:
    """A bore at one frame: affine map of its wall, axis frame and outline table."""

    matrix: np.ndarray  # (3, 3) linear part of the least-squares affine map of the wall nodes
    centre: np.ndarray
    axis: np.ndarray
    b1: np.ndarray
    b2: np.ndarray
    outline: np.ndarray  # (OUTLINE_BINS,) radius of the opening about the axis
    section_ratio: float  # minor/major axis of the reference circle carried by the map


def bore_state(bore, nodes_mm):
    """The bore's affine map and outline at current node positions."""
    current = nodes_mm[bore.nodes]
    centre = current.mean(0)
    matrix = ((current - centre).T @ bore.reference) @ bore.inverse_scatter
    if bore.planar:  # a flat loop does not fix the map along its axis: that is its normal
        _, normal = rim_frame(nodes_mm, bore.rims[0])
        normal = normal if normal @ bore.axis >= 0 else -normal
        matrix = matrix + np.outer(normal, bore.axis)
    axis = _unit(matrix @ bore.axis)
    b1 = matrix @ bore.side
    b1 = _unit(b1 - (b1 @ axis) * axis)
    b2 = np.cross(axis, b1)
    angle = 2 * np.pi * np.arange(OUTLINE_BINS) / OUTLINE_BINS
    direction = np.stack((np.cos(angle), np.sin(angle)), axis=1)
    q = current - centre
    poly = np.stack((q @ b1, q @ b2), axis=1)
    start, edge = poly[bore.edges[:, 0]], poly[bore.edges[:, 1]] - poly[bore.edges[:, 0]]
    cross_de = direction[:, None, 0] * edge[None, :, 1] - direction[:, None, 1] * edge[None, :, 0]
    cross_pe = start[None, :, 0] * edge[None, :, 1] - start[None, :, 1] * edge[None, :, 0]
    cross_pd = start[None, :, 0] * direction[:, None, 1] - start[None, :, 1] * direction[:, None, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        rho = cross_pe / cross_de
        t = cross_pd / cross_de
    hit = (rho > 0) & (t >= -1e-9) & (t <= 1 + 1e-9)
    # the wall's edges project onto the opening's outline (and chords inside it, which can only
    # make the outline smaller): the nearest one in each direction bounds the opening
    outline = np.where(hit, rho, np.inf).min(1)
    if not np.isfinite(outline).all():
        radial = np.hypot(poly[:, 0], poly[:, 1])
        outline = np.where(np.isfinite(outline), outline, radial.min())
    # reference circle in the plane perpendicular to the reference axis
    plane = np.stack((bore.side, np.cross(bore.axis, bore.side)), axis=1)
    mapped = matrix @ plane
    mapped = mapped - np.outer(axis, axis @ mapped)
    singular = np.linalg.svd(mapped, compute_uv=False)
    return BoreState(matrix, centre, axis, b1, b2, outline, float(singular[1] / singular[0]))


# ---------------------------------------------------------------------------------- the tube


@dataclass
class Tube:
    """Display tube of one tree: decimated graph, rings, triangles (fixed topology)."""

    keep: np.ndarray  # (m,) original point index of each kept node
    ring_point: np.ndarray  # (R,) kept-node row of the ring's center
    ring_prev: np.ndarray  # (R,) kept-node row for the tangent (== ring_point when none)
    ring_next: np.ndarray
    ring_radius: np.ndarray  # (R,)
    ring_e1: np.ndarray  # (R, 3) reference frame
    ring_tangent: np.ndarray  # (R, 3) reference tangent
    cells: np.ndarray  # (T, 3) triangles over the vertices of all rings
    edges: np.ndarray  # (E, 2) kept-node rows joined by a segment of the drawn line
    ring_parent: np.ndarray  # (R,) ring the frame is transported from, -1 for a root
    levels: list  # rings by depth below a root (1, 2, ...): the order of transport
    ring_toward: np.ndarray  # (R,) kept-node row the ring's center moves toward (itself: none)
    ring_lerp: np.ndarray  # (R,) fraction of the way to that node
    ring_count: np.ndarray  # (R,) vertices of the ring
    ring_start: np.ndarray  # (R + 1,) first vertex of every ring
    junction_node: np.ndarray  # (J,) kept-node row of every junction
    junction_ring: np.ndarray  # (J,) the ring the trunk runs through at that junction
    rim_ring: np.ndarray  # (K,) rings that are a bore rim loop: their vertices are mesh nodes
    rim_nodes: list  # (K,) mesh node ids of those rings, in vertex order
    anchors: list  # (ring, rim ring, rim node of its vertex 0, angle, sign) frames set by a rim
    anchor_rest: list  # (k, 3) rest positions of each anchor's outer rim loop, in vertex order
    anchor_frame: list  # (3,) rest e1 of each anchor's end ring, perpendicular to the rim axis
    crossed_bores: frozenset  # bore indices the tube crosses natively (no outline clipping)
    ring_flip: np.ndarray  # (R,) bool: the ring's frame runs against its tangent (flow reverses)
    lofts: list  # (ring, end ring, rim ring, share): vertices blended from the end ring to the rim
    rim_fractions: dict  # rim ring -> angles of its vertices as fractions of a turn

    @property
    def vertex_count(self):
        return int(self.ring_start[-1])

    @property
    def vertex_ring(self):
        """(V,) ring of every vertex."""
        return np.repeat(np.arange(len(self.ring_count)), self.ring_count)


def decimate(points, radius, edges, floor_mm=0.8, end_gap=0.5):
    """Kept nodes: ends and junctions always; along a chain a node once it is ``max(floor, radius)``
    from the last one in a straight line, and not within ``end_gap`` of that distance of the
    chain's far end.

    The spacing is measured as a chord, not as arc length: a centerline that wiggles at a scale
    below its radius (a fitted skeleton does) would otherwise be kept at points a few hundredths
    of a millimetre apart, and rings that close cross each other and crumple the tube.
    """
    n = len(points)
    adjacent = defaultdict(list)
    for a, b in edges:
        adjacent[int(a)].append(int(b))
        adjacent[int(b)].append(int(a))
    degree = np.array([len(adjacent[i]) for i in range(n)])
    keep = degree != 2
    # a closed loop of degree-2 nodes has no end: keep one of it so that it is drawn
    visited = np.zeros(n, bool)
    for seed in list(np.flatnonzero(keep)) + list(range(n)):
        if visited[seed]:
            continue
        if not keep[seed]:
            keep[seed] = True
        stack = [int(seed)]
        visited[seed] = True
        while stack:
            for v in adjacent[stack.pop()]:
                if not visited[v]:
                    visited[v] = True
                    stack.append(v)
    for start in np.flatnonzero(keep):
        for first in adjacent[int(start)]:
            chain, previous, current = [int(start)], int(start), first
            while degree[current] == 2 and not keep[current]:
                chain.append(current)
                nxt = next(v for v in adjacent[current] if v != previous)
                previous, current = current, nxt
            chain.append(current)
            last = chain[0]
            for node in chain[1:-1]:
                spacing = max(floor_mm, radius[node])
                if (
                    np.linalg.norm(points[node] - points[last]) >= spacing
                    and np.linalg.norm(points[node] - points[chain[-1]]) >= end_gap * spacing
                ):
                    keep[node], last = True, node
    return np.flatnonzero(keep)


def contract_short(points, radius, chains, kept, factor=0.6):
    """Remove spurs and merge junctions that lie closer than ``factor`` radii.

    Rings of a thick vessel at two junctions a fraction of a radius apart would overlap and the
    tube would crumple there. A short chain to an end is dropped with that end; a short chain
    between two nodes of which one is a junction merges the thinner into the thicker one.
    Returns the remaining chains and kept nodes.
    """
    kept, edges = set(kept), set(chains)
    while True:
        degree = defaultdict(int)
        for u, v in edges:
            degree[u] += 1
            degree[v] += 1
        best = None
        for u, v in edges:
            if (degree[u] == 2 and degree[v] == 2) or (degree[u] == 1 and degree[v] == 1):
                continue
            length = float(np.linalg.norm(points[u] - points[v]))
            if length < factor * max(radius[u], radius[v]) and (best is None or length < best[0]):
                best = (length, u, v)
        if best is None:
            return sorted(edges), kept
        _, u, v = best
        if degree[u] == 1:
            into, drop = v, u
        elif degree[v] == 1:
            into, drop = u, v
        else:
            into, drop = (u, v) if radius[u] >= radius[v] else (v, u)
        merged = set()
        for a, b in edges:
            a, b = (into if a == drop else a), (into if b == drop else b)
            if a != b:
                merged.add((min(a, b), max(a, b)))
        edges = merged
        kept.discard(drop)


def bore_attachments(points, radius, plan, bores, nodes_mm):
    """Where the line of a vein enters a bore wall: the vein's end near each bore.

    For every bore, the end of the (kept) graph nearest to it that points along its axis and has
    about its calibre is that bore's vein. The line is followed back from the end; the nodes
    inside the wall (past the outer rim, less 0.6 radii) are ``dropped``: they are not drawn,
    the tube ends at the first node before them (``root``) and is lofted onto the outer rim loop
    and joined to the inner rim loop (:func:`build_tube`). Returns one dict per bore that has
    such a vein: ``root``, ``dropped``, ``rims`` (the two loops, mesh node ids) and ``nodes_mm``.
    """
    keep, chains = plan
    adjacent = defaultdict(list)
    for u, v in chains:
        adjacent[u].append(v)
        adjacent[v].append(u)
    used, out = set(), []
    for bore_index, bore in enumerate(bores):
        if not bore.rims or len(bore.rims) > 2:
            continue
        centres = [nodes_mm[loop].mean(0) for loop in bore.rims]
        if bore.outer is None:
            continue
        best = None
        for end in (int(k) for k in keep):
            if len(adjacent[end]) != 1 or end in used:
                continue
            tangent = _unit(points[end] - points[adjacent[end][0]])
            near = min(range(len(centres)), key=lambda k: np.linalg.norm(points[end] - centres[k]))
            distance = float(np.linalg.norm(points[end] - centres[near]))
            ratio = radius[end] / bore.radius
            if (
                abs(tangent @ bore.axis) >= 0.6
                and 0.4 <= ratio <= 1.6
                and distance <= BORE_REACH_MM
                and (best is None or distance < best[0])
            ):
                best = (distance, end)
        if best is None:
            continue
        end = best[1]
        chain, previous, current = [end], None, end
        while True:
            options = [v for v in adjacent[current] if v != previous]
            if len(options) != 1:
                break
            previous, current = current, options[0]
            if len(adjacent[current]) != 2:
                break
            chain.append(current)
        outer = bore.outer
        along = bore.rim_axis0
        gap = 0.6 * radius[end]
        dropped, root = [], None
        for node in chain:
            if (points[node] - centres[outer]) @ along > -gap:
                dropped.append(node)
            else:
                root = node
                break
        if root is None:
            continue
        used.add(end)
        # the vein's end is held to the rim frame (full weight to ``root``, then blending out
        # along the line), whatever its alignment before: it arrives straight on the bore axis
        follow = {int(node): 1.0 for node in dropped}
        follow[int(root)] = 1.0
        travelled, last = 0.0, root
        for node in chain[chain.index(root) + 1 :]:
            travelled += float(np.linalg.norm(points[node] - points[last]))
            last = node
            follow[int(node)] = float(
                _smooth_down(np.array([travelled]), BLEND_RADII * radius[end])[0]
            )
        out.append(
            {
                "root": root,
                "dropped": dropped,
                "rims": bore.rims,
                "outer": bore.outer,
                "sign": bore.rim_sign,
                "bore": bore_index,
                "follow": follow,
                "wall": bore.wall,
                "nodes_mm": nodes_mm,
            }
        )
    return out


def plan_graph(points, radius, edges):
    """(kept node ids, chains between kept nodes as (u, v) pairs) of a centerline graph: the
    decimated line that is drawn."""
    keep = decimate(points, radius, edges)
    adjacent = defaultdict(list)
    for a, b in edges:
        adjacent[int(a)].append(int(b))
        adjacent[int(b)].append(int(a))
    kept = {int(k) for k in keep}
    chains = set()  # edges of the decimated graph
    for u in kept:
        for first in adjacent[u]:
            previous, current = u, first
            while current not in kept:
                nxt = next(v for v in adjacent[current] if v != previous)
                previous, current = current, nxt
            if u < current:
                chains.add((u, current))
    chains, kept = contract_short(points, radius, chains, kept)
    return np.array(sorted(kept)), sorted(chains)


def build_tube(points, radius, edges, plan=None, attach=None):
    """Rings and triangles of the tube of a centerline graph (reference shape, mm).

    ``plan``: the kept nodes and chains of :func:`plan_graph` when the points were moved after
    the graph was decimated (smoothing), so that the same nodes are drawn. ``attach``: where the
    tube crosses a bore wall (:func:`bore_attachments`): the nodes of the line inside the wall
    are not drawn; the tube ends at the first of them with a ring that is lofted onto the
    bore's outer rim loop, which is then joined to its inner rim loop. Those two rings are the
    mesh's own nodes.
    """
    keep, chains = plan_graph(points, radius, edges) if plan is None else plan
    kept = {int(k) for k in keep}
    attach = attach or []
    dropped = set().union(*[set(a["dropped"]) for a in attach]) if attach else set()
    roots = [int(a["root"]) for a in attach]
    row = {int(k): i for i, k in enumerate(keep)}
    kadj = defaultdict(list)
    for u, v in chains:
        kadj[u].append(v)
        kadj[v].append(u)
    # orientation: breadth-first from the lowest id of every component, parent to child
    parent_of, order, oriented = {}, [], []
    for root in roots + sorted(kept):
        if root in parent_of:
            continue
        parent_of[root] = None
        queue = [root]
        while queue:
            u = queue.pop(0)
            order.append(u)
            for v in sorted(kadj[u]):
                if v not in parent_of:
                    parent_of[v] = u
                    oriented.append((u, v))
                    queue.append(v)
    tree = {frozenset(e) for e in oriented}
    tree_edges = list(oriented)
    oriented += [(u, v) for u, v in chains if frozenset((u, v)) not in tree]
    incoming, outgoing = defaultdict(list), defaultdict(list)
    for u, v in oriented:
        outgoing[u].append(v)
        incoming[v].append(u)
    e1_node = {}
    for u in order:
        if parent_of[u] is None:
            t = _unit(points[outgoing[u][0]] - points[u]) if outgoing[u] else np.array([0, 0, 1.0])
        else:
            t = _unit(points[u] - points[parent_of[u]])
        helper = np.eye(3)[np.argmin(np.abs(t))]
        previous = e1_node[parent_of[u]] if parent_of[u] is not None else np.cross(t, helper)
        e = previous - (previous @ t) * t
        e1_node[u] = _unit(e) if np.linalg.norm(e) > 1e-9 else _unit(np.cross(t, helper))
    # a ring: node, prev, next (its tangent), the node it moves toward and by which fraction
    # (a flare ring sits part of the way along a side branch), and its radius
    rings, ring_of = [], {}

    def add(node, prev, nxt, key, radius_of=None, toward=None, lam=0.0):
        ring_of[key] = len(rings)
        rings.append(
            (
                node,
                prev,
                nxt,
                node if toward is None else toward,
                lam,
                radius[node if radius_of is None else radius_of],
            )
        )

    junction_through = {}
    straight = []  # (junction, trunk node before, trunk node after) drawn straight through
    for u in sorted(kept):
        if u in dropped:
            continue
        if len(kadj[u]) <= 2:
            prev = incoming[u][0] if incoming[u] else u
            nxt = outgoing[u][0] if outgoing[u] else u
            if prev == u and len(outgoing[u]) == 2:  # a root inside a chain
                prev, nxt = sorted(outgoing[u], key=lambda v: v not in dropped)
            if prev == u and nxt == u:
                continue
            add(u, prev, nxt, (u, None))
        else:
            # the trunk runs through the junction on one ring (so the line is closed there); every
            # other branch starts inside it with its own radius and flares out where it leaves
            a_, b_ = relax.through_pair(points, radius, u, kadj[u])
            if parent_of[u] is not None and parent_of[u] not in (a_, b_):
                # entered by a side branch: the trunk runs on into its wider branch
                if radius[a_] > radius[b_]:
                    a_, b_ = b_, a_
            elif (
                parent_of[u] is not None
                and (points[b_] - points[a_]) @ (points[u] - points[parent_of[u]]) < 0
            ):
                a_, b_ = b_, a_  # the ring's tangent runs with the flow, as its parent's does
            through = {a_, b_}
            junction_through[u] = (a_, b_)
            chord = points[b_] - points[a_]
            lam = float((points[u] - points[a_]) @ chord / max(float(chord @ chord), 1e-12))
            off = float(np.linalg.norm(points[u] - points[a_] - lam * chord))
            if 0.0 < lam < 1.0 and off < STRAIGHT_THROUGH * radius[u]:
                # the junction node lies near the trunk's chord: the trunk is drawn straight
                # through, its ring on the chord, so a kink at the node cannot crumple it
                straight.append((u, a_, b_))
                add(
                    a_,
                    a_,
                    b_,
                    (u, "through"),
                    radius_of=u,
                    toward=b_,
                    lam=min(max(lam, 0.15), 0.85),
                )
            else:
                add(u, a_, b_, (u, "through"))
            for v in through:
                ring_of[(u, v)] = ring_of[(u, "through")]
            for v in incoming[u]:
                if v not in through and v not in dropped:
                    add(u, v, u, (u, v), radius_of=v)
            for v in outgoing[u]:
                if v not in through and v not in dropped:
                    add(u, u, v, (u, v), radius_of=v)
                    reach = float(np.linalg.norm(points[v] - points[u]))
                    trunk = max(radius[u], radius[v])
                    out = FLARE_RADII * trunk
                    if out < 0.7 * reach:
                        wide = radius[v] + FLARE_SHARE * max(radius[u] - radius[v], 0.0)
                        if radius[u] < 1.1 * radius[v]:
                            wide = 1.1 * radius[v]
                        rings_before = len(rings)
                        ring_of[(u, v, "flare")] = rings_before
                        rings.append((u, u, v, v, out / reach, wide))
    for u, a_, b_ in straight:
        # the trunk's neighboring rings see the chord, not the off-chord junction node, as the
        # next point of their line (else their mitre bends toward a node the trunk does not pass)
        for w, other in ((a_, b_), (b_, a_)):
            r = ring_of.get((w, None))
            if r is not None:
                node, prev, nxt, toward, lam, rad = rings[r]
                rings[r] = (
                    node,
                    other if prev == u else prev,
                    other if nxt == u else nxt,
                    toward,
                    lam,
                    rad,
                )
    rim_info = []
    for a in attach:  # the two rim loops of the bore this tube enters: rings of mesh nodes
        on_loops = {int(n) for loop in a["rims"] for n in loop}
        extra = sorted({int(n) for n in np.unique(a["wall"])} - on_loops)
        rim_info.append((a, len(rings), len(rings) + 1, len(rings) + 2 + LOFT_RINGS, extra))
        rings += [(int(a["root"]),) * 4 + (0.0, 0.0)] * (2 + LOFT_RINGS + (1 if extra else 0))
    tangent = np.zeros((len(rings), 3))
    for i, (c, a, b, _, _, _) in enumerate(rings):
        vector = np.zeros(3)
        if a != c:
            vector += _unit(points[c] - points[a])
        if b != c:
            vector += _unit(points[b] - points[c])
        tangent[i] = _unit(vector)
    e1 = np.array([e1_node[r[0]] for r in rings])
    e1 = _unit(e1 - (e1 * tangent).sum(1, keepdims=True) * tangent)
    # parallel transport of ring frames runs from parent to child rings: a ring's parent is the
    # ring its tree edge comes from (a junction's side rings take the junction's through ring)
    ring_parent = np.full(len(rings), -1)
    for u, v in tree_edges:
        ru = ring_of.get((u, None), ring_of.get((u, v)))
        rv = ring_of.get((v, None), ring_of.get((v, u)))
        if ru is None or rv is None:
            continue
        if ring_parent[ru] < 0 and (u, "through") in ring_of and ring_of[(u, "through")] != ru:
            ring_parent[ru] = ring_of[(u, "through")]
        flare = ring_of.get((u, v, "flare"))
        if flare is not None:
            ring_parent[flare] = ru
            ru = flare
        if ring_parent[rv] < 0 and rv != ru:
            ring_parent[rv] = ru
            through_ring = ring_of.get((v, "through"))
            if through_ring is not None and through_ring != rv and ring_parent[through_ring] < 0:
                ring_parent[through_ring] = rv  # a junction entered by a side branch
    level = np.zeros(len(rings), int)
    for r in range(len(rings)):  # parents may come later in ring order: climb the chain
        depth, p = 0, ring_parent[r]
        while p >= 0 and depth <= len(rings):
            depth += 1
            p = ring_parent[p]
        level[r] = depth
    levels = (
        [np.flatnonzero(level == k) for k in range(1, int(level.max()) + 1)] if len(rings) else []
    )
    # a trunk runs both ways from a junction it is entered into by a side branch: the rings on the
    # far side have tangents against their parent's. Their frame axis is turned round (flip) so
    # that frames are transported without a half turn and every vertex keeps its angle
    ring_flip = np.zeros(len(rings), bool)
    frame_axis = tangent.copy()
    for rows in levels:
        parent = ring_parent[rows]
        sign = np.where((frame_axis[parent] * tangent[rows]).sum(1) < 0, -1.0, 1.0)
        frame_axis[rows] = tangent[rows] * sign[:, None]
        ring_flip[rows] = sign < 0
    ring_radius = np.array([r[5] for r in rings])
    ring_count = np.where(ring_radius >= SIDES_SPLIT_MM, SIDES_THICK, SIDES_THIN)
    rim_ring, rim_nodes, anchors, rim_fractions, lofts = [], [], [], {}, []
    anchor_rest, anchor_frame = [], []
    for a, outer, inner, wall_ring, extra in rim_info:
        ring_a = ring_of[(int(a["root"]), None)]
        t, e1_a = tangent[ring_a], e1[ring_a]
        e2_a = np.cross(t, e1_a)
        loops = [np.asarray(loop) for loop in a["rims"]]
        for ring, loop in (
            ((outer, loops[a["outer"]]), (inner, loops[1 - a["outer"]]))
            if len(loops) == 2
            else ((outer, loops[0]),)  # a stub's end ring: one loop, no wall
        ):
            offset = a["nodes_mm"][loop] - a["nodes_mm"][loop].mean(0)
            angle = np.mod(np.arctan2(offset @ e2_a, offset @ e1_a), 2 * np.pi)
            order = np.argsort(angle)
            rim_ring.append(ring)
            rim_nodes.append(loop[order])
            rim_fractions[ring] = angle[order] / (2 * np.pi)
            ring_count[ring] = len(loop)
            if ring == outer:
                # the sign orients the Newell normal of the loop in its original cyclic order;
                # the vertices are sorted by angle about the end ring, which may reverse it
                same = (
                    rim_frame(a["nodes_mm"], loop[order])[1] @ rim_frame(a["nodes_mm"], loop)[1]
                ) >= 0
                anchors.append(
                    (
                        ring_a,
                        ring,
                        int(loop[order[0]]),
                        float(angle[order[0]]),
                        a["sign"] if same else -a["sign"],
                    )
                )
                anchor_rest.append(np.array(a["nodes_mm"][loop[order]]))
                # the end ring's rest frame, made perpendicular to the rim's own axis (the end
                # ring lies parallel to the rim at run time, whatever its rest tangent was)
                rest_axis = -a["sign"] * rim_frame(a["nodes_mm"], loop)[1]
                # and with the rim's first vertex at angle 0, so the free rings (which inherit this
                # frame by parallel transport) have their vertices over the end ring's, not turned
                # against them, and the strip between them does not waist
                first = a["nodes_mm"][loop[order[0]]] - a["nodes_mm"][loop].mean(0)
                e1_rest = first - (first @ rest_axis) * rest_axis
                if np.linalg.norm(e1_rest) < 1e-6:
                    e1_rest = np.cross(rest_axis, np.eye(3)[np.argmin(np.abs(rest_axis))])
                anchor_frame.append(_unit(e1_rest))
                # the end ring and the loft rings have the outer loop's vertex count and angles:
                # vertex i of each lies over vertex i of the loop, so no strip runs diagonally
                for r in (ring_a, *[inner + 1 + k for k in range(LOFT_RINGS)]):
                    ring_count[r] = len(loop)
                    rim_fractions[r] = angle[order] / (2 * np.pi)
        if len(loops) == 1:
            ring_count[inner] = 0  # no inner loop: the slot stays empty
        # the end ring's vertices, drawn toward the rim
        lofts.extend(
            (inner + 1 + k, ring_a, outer, (k + 1) / (LOFT_RINGS + 1)) for k in range(LOFT_RINGS)
        )
        if extra:  # wall nodes inside the opening that are on neither loop
            rim_ring.append(wall_ring)
            rim_nodes.append(np.array(extra))
            ring_count[wall_ring] = len(extra)
    ring_start = np.concatenate([[0], np.cumsum(ring_count)])
    triangles = []
    for u, v in oriented:
        ru = ring_of.get((u, None), ring_of.get((u, v)))
        rv = ring_of.get((v, None), ring_of.get((v, u)))
        if ru is None or rv is None:
            continue
        chain = [ru, rv]
        if (u, v, "flare") in ring_of:
            chain = [ru, ring_of[(u, v, "flare")], rv]
        for first, second in pairwise(chain):
            if ring_flip[second]:
                first, second = second, first  # ahead along the frame axis comes second
            triangles += strip(ring_start, ring_count, first, second, rim_fractions)
    for a, outer, inner, wall_ring, _ in rim_info:
        ring_a = ring_of[(int(a["root"]), None)]
        # the vein's end ring, lofted onto the outer rim loop; and the bore wall itself, the
        # mesh's own triangles between the two loops (no strip of mine between them)
        chain = [outer, *[inner + LOFT_RINGS - k for k in range(LOFT_RINGS)], ring_a]
        for first, second in pairwise(chain):
            triangles += strip(ring_start, ring_count, first, second, rim_fractions)
        vertex_of = {}
        for ring in (outer, inner, wall_ring):
            for j, node in enumerate(rim_nodes[rim_ring.index(ring)] if ring in rim_ring else []):
                vertex_of[int(node)] = int(ring_start[ring]) + j
        triangles += [[vertex_of[int(n)] for n in tri] for tri in a["wall"]]
    nodes = np.array([r[0] for r in rings])
    return Tube(
        keep=keep,
        ring_point=np.array([row[c] for c in nodes]),
        ring_prev=np.array([row[r[1]] for r in rings]),
        ring_next=np.array([row[r[2]] for r in rings]),
        ring_radius=ring_radius,
        ring_e1=e1,
        ring_tangent=tangent,
        cells=np.array(triangles, dtype=np.int64).reshape(-1, 3),
        edges=np.array([(row[u], row[v]) for u, v in oriented], dtype=np.int64).reshape(-1, 2),
        ring_parent=ring_parent,
        levels=levels,
        ring_toward=np.array([row[r[3]] for r in rings]),
        ring_lerp=np.array([r[4] for r in rings]),
        ring_count=ring_count,
        ring_start=ring_start,
        junction_node=np.array([row[u] for u in sorted(junction_through)], dtype=np.int64),
        junction_ring=np.array(
            [ring_of[(u, "through")] for u in sorted(junction_through)], dtype=np.int64
        ),
        rim_ring=np.array(rim_ring, dtype=np.int64),
        rim_nodes=rim_nodes,
        anchors=anchors,
        anchor_rest=anchor_rest,
        anchor_frame=anchor_frame,
        crossed_bores=frozenset(int(a["bore"]) for a in attach),
        ring_flip=ring_flip,
        lofts=lofts,
        rim_fractions=rim_fractions,
    )


def strip(ring_start, ring_count, first, second, fractions=None):
    """Triangles joining two rings of vertices at equal angles from a shared frame (counts may
    differ): the one whose next vertex comes first advances.

    ``fractions`` maps a ring to the angles (as fractions of a turn, ascending) of its vertices
    when they are not equally spaced (a bore rim loop); the second ring is started at the vertex
    nearest to the first one's first.
    """
    fractions = fractions or {}
    na, nb = int(ring_count[first]), int(ring_count[second])
    fa = np.asarray(fractions.get(first, np.arange(na) / na), float)
    fb = np.asarray(fractions.get(second, np.arange(nb) / nb), float)
    a0, b0 = int(ring_start[first]), int(ring_start[second])
    shift = int(np.argmin(np.abs(((fb - fa[0]) + 0.5) % 1.0 - 0.5)))
    fb = np.roll(fb, -shift)
    fb = fb + (fb < fb[0]) * 1.0  # increasing from the start vertex
    next_a = np.append(fa, fa[0] + 1.0)
    next_b = np.append(fb, fb[0] + 1.0)
    i = j = 0
    out = []
    while i < na or j < nb:
        if j >= nb or (i < na and next_a[i + 1] <= next_b[j + 1] + 1e-12):
            out.append((a0 + i, a0 + (i + 1) % na, b0 + (shift + j) % nb))
            i += 1
        else:
            out.append((a0 + i % na, b0 + (shift + j + 1) % nb, b0 + (shift + j) % nb))
            j += 1
    return out


def ring_centres(tube, centres):
    """Centers (R, 3) of the rings from kept-node centers (m, 3)."""
    c = centres[tube.ring_point]
    return c + tube.ring_lerp[:, None] * (centres[tube.ring_toward] - c)


def ring_pairs(tube):
    """(P, 2) pairs of rings joined by the tube's triangles (neighbors along the line)."""
    ring = tube.vertex_ring[tube.cells]
    pairs = np.concatenate((ring[:, [0, 1]], ring[:, [1, 2]], ring[:, [2, 0]]))
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    return np.unique(np.sort(pairs, axis=1), axis=0)


def tube_vertices(tube, centres, gradients, weights, states, rotmin=False, nodes_mm=None):
    """Ring vertices (V, 3) from carried kept-node centers and gradients.

    ``weights`` (m, B) are the bore weights of the kept nodes; ``states`` the bore states. A ring
    with bore weight w is (1 - w) its constant-radius circle plus w its section carried by the
    bore's map and clipped to the bore's current outline. Ring frames are the reference frame
    carried by the deformation gradient, or with ``rotmin`` parallel-transported along the line from
    the root rings (continuous in time, free of the wall's shear, and without twist from ring to
    ring).

    ``nodes_mm``: current positions of the mesh nodes, from which the rings that are bore rim
    loops take their vertices (the reference rim when not given).
    """
    c = ring_centres(tube, centres)
    a, b = centres[tube.ring_prev], centres[tube.ring_next]
    p = centres[tube.ring_point]
    has_a, has_b = tube.ring_prev != tube.ring_point, tube.ring_next != tube.ring_point
    t = _unit(
        np.where(has_a[:, None], _unit(p - a), 0.0) + np.where(has_b[:, None], _unit(b - p), 0.0)
    )

    if nodes_mm is not None:
        for ring, rim, _, _, sign in tube.anchors:
            # the end ring lies parallel to the bore's rim, its axis the normal of the outer rim
            # loop (into the heart): the vein arrives square onto the opening
            k = int(np.flatnonzero(tube.rim_ring == rim)[0])
            t[ring] = -_unit(sign * rim_frame(nodes_mm, tube.rim_nodes[k])[1])

    def anchor(e1):
        for (ring, rim, _, _, _), rest, frame in zip(
            tube.anchors, tube.anchor_rest, tube.anchor_frame, strict=True
        ):
            # the one material frame of the vessel is fixed at its clamped end by the rim: the
            # rigid rotation (Kabsch) of the rim loop from its rest shape turns the end ring's
            # rest frame; every other ring follows it by parallel transport. A single vertex of
            # the loop would make the whole vein roll with the wall's local wobble.
            if nodes_mm is None:
                continue
            loop = nodes_mm[tube.rim_nodes[int(np.flatnonzero(tube.rim_ring == rim)[0])]]
            u_, _, vt = np.linalg.svd((rest - rest.mean(0)).T @ (loop - loop.mean(0)))
            rotation = vt.T @ np.diag([1.0, 1.0, np.sign(np.linalg.det(vt.T @ u_.T))]) @ u_.T
            e1[ring] = rotation @ frame
        return e1

    axis = np.where(tube.ring_flip[:, None], -t, t)  # the frame axis: the tangent, or against it
    if rotmin:
        # roots: the reference frame turned onto the new tangent; every other ring: its parent's
        # frame parallel-transported (smallest rotation) along the line
        e1 = anchor(relax.minimal_rotation(tube.ring_tangent, t, tube.ring_e1))
        for rows in tube.levels:
            parent = tube.ring_parent[rows]
            e1[rows] = relax.minimal_rotation(axis[parent], axis[rows], e1[parent])
    else:
        e1 = anchor(np.einsum("rij,rj->ri", gradients[tube.ring_point], tube.ring_e1))
    e1 = e1 - (e1 * t).sum(1, keepdims=True) * t
    degenerate = np.linalg.norm(e1, axis=1) < 1e-9
    if degenerate.any():  # the carried frame collapsed: restart from any perpendicular
        helper = np.eye(3)[np.argmin(np.abs(t[degenerate]), axis=1)]
        e1[degenerate] = np.cross(t[degenerate], helper)
    e1 = _unit(e1)
    e2 = np.cross(axis, e1)
    # mitre: a ring in the plane that bisects a bend must be stretched along the bend by
    # 1 / cos(half the turn) or the tube is thinner than its radius there
    into, out = _unit(p - a), _unit(b - p)
    bend = out - into
    bend_length = np.linalg.norm(bend, axis=1)
    both = has_a & has_b & (bend_length > 1e-9)
    mitre_axis = np.where(both[:, None], bend / np.maximum(bend_length, 1e-12)[:, None], 0.0)
    half_cos = np.sqrt(np.clip((1.0 + (into * out).sum(1)) / 2.0, 0.0, 1.0))
    stretch = np.where(both, np.minimum(1.0 / np.maximum(half_cos, 1e-6), MITRE_MAX), 1.0)
    vertices = np.zeros((tube.vertex_count, 3))
    for count in np.unique(tube.ring_count):
        rows = np.flatnonzero(tube.ring_count == count)
        angle = 2 * np.pi * np.arange(count) / count
        cos, sin = np.cos(angle)[None, :, None], np.sin(angle)[None, :, None]
        r = tube.ring_radius[rows][:, None, None]
        offset = r * (cos * e1[rows, None, :] + sin * e2[rows, None, :])
        along = (offset * mitre_axis[rows, None, :]).sum(2, keepdims=True)
        offset = offset + along * (stretch[rows, None, None] - 1.0) * mitre_axis[rows, None, :]
        circle = c[rows, None, :] + offset
        if weights.shape[1]:
            ring_weight = weights[tube.ring_point[rows]]
            for k, state in enumerate(states):
                if k in tube.crossed_bores:
                    # a vein that ends on the bore's own rim loops needs no clipping: its rings lie
                    # outside the wall, and squeezing them into an off-center outline waists them
                    continue
                hit = np.flatnonzero(ring_weight[:, k] > 0)
                if not len(hit):
                    continue
                w = ring_weight[hit, k][:, None, None]
                # the ring keeps its own transported frame (no roll of its own): only its size is
                # limited to the opening, so blending with the free ring cannot twist the tube
                conformed = circle[hit]
                q = conformed - state.centre
                q = q - (q @ state.axis)[..., None] * state.axis
                x1, x2 = q @ state.b1, q @ state.b2
                rho = np.hypot(x1, x2)
                theta = np.mod(np.arctan2(x2, x1), 2 * np.pi) * OUTLINE_BINS / (2 * np.pi)
                lo = np.floor(theta).astype(int) % OUTLINE_BINS
                f = theta - np.floor(theta)
                limit = OUTLINE_MARGIN * (
                    (1 - f) * state.outline[lo] + f * state.outline[(lo + 1) % OUTLINE_BINS]
                )
                scale = np.minimum(1.0, limit / np.maximum(rho, 1e-12))
                conformed = conformed - (1 - scale)[..., None] * q
                circle[hit] = (1 - w) * circle[hit] + w * conformed
        index = tube.ring_start[rows][:, None] + np.arange(count)[None, :]
        vertices[index.ravel()] = circle.reshape(-1, 3)
    for ring, ids in zip(tube.rim_ring, tube.rim_nodes, strict=True):
        if nodes_mm is not None:
            vertices[tube.ring_start[ring] : tube.ring_start[ring] + len(ids)] = nodes_mm[ids]
    if nodes_mm is not None:
        for ring, rim, _, _, _ in tube.anchors:
            # the end ring's vertices sit at the angles of the outer rim loop's, about its own axis
            loop = nodes_mm[tube.rim_nodes[int(np.flatnonzero(tube.rim_ring == rim)[0])]]
            q = loop - loop.mean(0)
            q = q - (q @ t[ring])[:, None] * t[ring]
            theta = np.arctan2(q @ e2[ring], q @ e1[ring])
            start = tube.ring_start[ring]
            vertices[start : start + len(loop)] = c[ring] + tube.ring_radius[ring] * (
                np.cos(theta)[:, None] * e1[ring] + np.sin(theta)[:, None] * e2[ring]
            )
    for ring, end, rim, share in tube.lofts:
        # vertex i of the end ring moves the share of the way to vertex i of the rim loop
        count = int(tube.ring_count[end])
        ends = vertices[tube.ring_start[end] : tube.ring_start[end] + count]
        rims = vertices[tube.ring_start[rim] : tube.ring_start[rim] + count]
        vertices[tube.ring_start[ring] : tube.ring_start[ring] + count] = (
            1 - share
        ) * ends + share * rims
    return vertices


# ---------------------------------------------------------------------------------- carrying


@dataclass
class Carried:
    position: np.ndarray  # (n, 3) carried centerline, mm
    gradient: np.ndarray  # (n, 3, 3) local deformation gradient of the bound tetrahedron
    states: list  # BoreState per bore
    normal: np.ndarray = None  # (n, 3) wall normal at the surface foot, zero where not bound to it
    foot: np.ndarray = None  # (n, 3) the wall point below each node


@dataclass
class Carrier:
    """Reference binding of one tree's points to a heart mesh."""

    points: np.ndarray  # (n, 3) reference centerline, mm
    cells: np.ndarray  # the tetrahedra bound to, (M, 4)
    tet: TetBinding
    surface: SurfaceBinding
    use_surface: np.ndarray  # (n,) bool
    bores: list
    bore_weight: np.ndarray  # (n, B)

    def carry(self, nodes_mm, method="auto"):
        """Carried centerline and gradients at current node positions.

        ``method``: "auto" (surface where bound to it, bore where in a bore), "tet" (nearest
        tetrahedron alone, no bore map: the comparison binding).
        """
        corners = nodes_mm[self.cells[self.tet.cell]]
        by_tet = np.einsum("nk,nkd->nd", self.tet.weights, corners)
        edges = (corners[:, 1:] - corners[:, :1]).transpose(0, 2, 1)
        gradient = edges @ self.tet.inverse_edges
        if method == "tet":
            return Carried(by_tet, gradient, [], np.zeros_like(by_tet), by_tet)
        s = self.surface
        normals = vertex_normals(nodes_mm, s.faces)
        foot, t1, t2, n = _surface_frame(nodes_mm, s.faces, s.face, s.weights, normals)
        by_surface = foot + s.offset[:, :1] * t1 + s.offset[:, 1:2] * t2 + s.offset[:, 2:] * n
        position = np.where(self.use_surface[:, None], by_surface, by_tet)
        states = [bore_state(b, nodes_mm) for b in self.bores]
        for k, (bore, state) in enumerate(zip(self.bores, states, strict=True)):
            w = self.bore_weight[:, k]
            active = w > 0
            if not active.any():
                continue
            wa = w[active][:, None]
            if bore.outer is not None:
                # the line follows the outer rim loop's center and normal, and lies on its axis
                # where it is clamped (weight 1): it arrives straight on the bore axis
                centre, normal = rim_frame(nodes_mm, bore.rims[bore.outer])
                axis = _unit(bore.rim_sign * normal)
                depth = (self.points[active] - bore.rim_centre0) @ bore.rim_axis0
                radial = self.points[active] - bore.rim_centre0 - depth[:, None] * bore.rim_axis0
                turned = relax.minimal_rotation(
                    np.broadcast_to(bore.rim_axis0, radial.shape),
                    np.broadcast_to(axis, radial.shape),
                    radial,
                )
                moved = centre + depth[:, None] * axis + (1 - wa) * turned
            else:
                moved = state.centre + (self.points[active] - bore.centre) @ state.matrix.T
            position[active] = (1 - wa) * position[active] + wa * moved
            gradient[active] = (1 - wa[..., None]) * gradient[active] + wa[..., None] * state.matrix
        normal = np.where(self.use_surface[:, None], n, 0.0)
        return Carried(position, gradient, states, normal, foot)


def make_carrier(
    points, nodes_mm, index, outer, triangles, surface_ids, radius=None, edges=None, cs_root=None
):
    """Bind ``points`` (mm) to the tissue of ``index`` and the ``outer`` faces.

    ``radius`` and ``edges`` of the graph select which points follow a bore (see bore_weights).
    """
    points = np.asarray(points, float)
    tet = index.bind(points)
    surface = bind_to_surface(nodes_mm, outer, points)
    bores = [
        *find_bores(nodes_mm, triangles, surface_ids),
        *stub_openings(nodes_mm, triangles, surface_ids, cs_root),
    ]
    tangents = point_tangents(points, edges) if edges is not None else None
    weights = (
        np.stack([bore_weights(points, b, tangents, radius) for b in bores], axis=1)
        if bores
        else np.zeros((len(points), 0))
    )
    if weights.shape[1] > 1:  # a point follows at most one bore: the strongest
        strongest = weights.argmax(1)
        weights = weights * (np.arange(weights.shape[1])[None, :] == strongest[:, None])
    seat_rims(bores, nodes_mm, points, weights)
    use_surface = np.abs(surface.height) <= SURFACE_MAX_MM
    return Carrier(points, index.cells, tet, surface, use_surface, bores, weights)


# ---------------------------------------------------------------------------------- identity


NODE_TOLERANCE_M = (
    1e-9  # a re-derived copy of a mesh differs by about 1e-12 m; a real change by far more
)


def mesh_reference(nodes_m, cells, triangles, surface_ids):
    """What identifies a reference heart mesh: exact topology, and its node coordinates checked
    numerically (mean, rms and 64 sampled nodes), since the prepared case recomputes them to
    about 1e-12 m."""
    nodes_m = np.asarray(nodes_m, float)
    digest = hashlib.sha256()
    for array in (cells, triangles, surface_ids):
        digest.update(np.ascontiguousarray(array, dtype="<i8").tobytes())
    sample = np.linspace(0, len(nodes_m) - 1, 64).astype(int)
    return {
        "nodes": len(nodes_m),
        "cells": len(cells),
        "triangles": len(triangles),
        "topology_sha256": digest.hexdigest(),
        "node_mean_m": nodes_m.mean(0).tolist(),
        "node_rms_m": np.sqrt((nodes_m**2).mean(0)).tolist(),
        "node_sample": nodes_m[sample].tolist(),
    }


def reference_matches(reference, nodes_m, cells, triangles, surface_ids):
    """(True, "") when the arrays are the registered mesh, else (False, what differs)."""
    other = mesh_reference(nodes_m, cells, triangles, surface_ids)
    if other["topology_sha256"] != reference["topology_sha256"] or any(
        other[k] != reference[k] for k in ("nodes", "cells", "triangles")
    ):
        return False, "topology differs"
    for key in ("node_mean_m", "node_rms_m"):
        if np.abs(np.array(other[key]) - np.array(reference[key])).max() > NODE_TOLERANCE_M:
            return False, f"node {key} differs"
    if (
        np.abs(np.array(other["node_sample"]) - np.array(reference["node_sample"])).max()
        > NODE_TOLERANCE_M
    ):
        return False, "sampled nodes differ"
    return True, ""


def input_mesh_sha256(case_npz):
    """The sha256 recorded for the input heart mesh of the run that prepared ``case_npz``.

    The run's ``input/SHA256SUMS`` names its ``mesh.npz``; it is found above the case file.
    """
    for directory in list(Path(case_npz).parents)[:8]:
        sums = directory / "input" / "SHA256SUMS"
        if sums.is_file():
            for line in sums.read_text().splitlines():
                parts = line.split()
                if len(parts) == 2 and parts[1].endswith("mesh.npz"):
                    return parts[0]
            return None
    return None


class Registry:
    """Which graphs were seated on which input heart mesh (sha256); a JSON file."""

    def __init__(self, path):
        self.path = Path(path)
        text = self.path.read_text()
        self.digest = hashlib.sha256(text.encode()).hexdigest()
        data = json.loads(text)
        if data.get("schema") != "run-viewer-vessel-registry-v1":
            raise ValueError("Not a vessel registry")
        self.entries = {e["mesh_sha256"]: e for e in data["meshes"]}

    @classmethod
    def load(cls, path=None):
        """The registry named by ``path`` or the environment, else the pinned one in the artifact
        root; None (no layers, no error) when there is none or it is unusable."""
        path = path or os.environ.get(REGISTRY_ENV) or default_registry_path()
        if not Path(path).is_file():
            LOG.info("No vessel registry at %s: coronary layers are not offered", path)
            return None
        try:
            return cls(path)
        except (OSError, ValueError, KeyError) as exc:
            LOG.warning("Vessel registry unusable (%s): %s", path, exc)
            return None

    def entry(self, mesh_sha256):
        return self.entries.get(mesh_sha256)

    def problem(self, entry):
        """Why an entry's graph files cannot be used (missing or changed), else None."""
        files = {info["file"]: info["sha256"] for info in entry.get("trees", {}).values()}
        for name, digest in files.items():
            path = self.path.parent / name
            if not path.is_file():
                return f"registered file {name} is missing next to {self.path}"
            if file_sha256(path) != digest:
                return f"registered file {name} changed on disk"
        return None

    def graph(self, entry, tree):
        """The seated graph (points mm, radius mm, edges), its file hash checked."""
        info = entry["trees"].get(tree)
        if info is None:
            return None
        path = self.path.parent / info["file"]
        if file_sha256(path) != info["sha256"]:
            raise ValueError(f"Registered graph {info['file']} changed on disk")
        with np.load(path, allow_pickle=False) as data:
            return data["points"], data["radius"], data["edges"]


def failed_fit_checks(fit):
    """Names of the checks a stored fit block says failed; None when it records no checks.

    ``[]`` means every recorded check passed. The layer notes state a non-empty list or None;
    refusing such an entry at load would be one more line in ``Registry.problem``.
    """
    checks = (fit or {}).get("checks")
    if not checks:
        return None
    failed = [name for name, ok in checks.items() if not ok]
    if not failed and fit.get("passed") is False:
        failed = ["the fit as a whole"]
    return failed


def tree_check_numbers(name, fit):
    """Measured value and limit of one failed tree check, from the fit block; None if unknown."""
    trees = fit.get("trees") or {}
    tree, _, what = name.partition(": ")
    info = trees.get(tree)
    if info and what == "tube embedded fraction":
        points = info.get("points")
        count = (
            f" ({round(info['tube_embedded_fraction'] * points):,} of {points:,})" if points else ""
        )
        return (
            f"share of tube points inside heart tissue {100 * info['tube_embedded_fraction']:.1f}%"
            f"{count}, limit {100 * GATES['tube_embedded_fraction_max']:.0f}%"
        )
    if info and what == "no centreline point in tissue":
        return (
            f"centreline points inside heart tissue {info['centreline_points_in_tissue']}, "
            f"limit {GATES['centreline_points_in_tissue']}"
        )
    if name.startswith("bore "):
        bores = fit.get("bores") or []
        index = int(name.split(":")[0].split()[1])
        if index < len(bores):
            bore = bores[index]
            if "ends in it" in name:
                return (
                    f"{bore.get('points')} vein points in reach, "
                    f"at least {GATES['bore_points_min']} needed"
                )
            return (
                f"vein offset from the bore axis {bore.get('offset_max')} mm, "
                f"limit {GATES['bore_offset_mm_max']} mm"
            )
    return None


def fit_statement(fit, numbers=tree_check_numbers):
    """The layer-note sentence for a fit block that did not pass, built from the block itself.

    Empty when every recorded check passed; "Fit not checked." when the block records none.
    ``numbers(name, fit)`` gives the measured value and limit of one check (None if unknown).
    """
    failed = failed_fit_checks(fit)
    if failed is None:
        return "Fit not checked."
    if not failed:
        return ""
    parts = []
    for name in failed:
        detail = numbers(name, fit) if name != "the fit as a whole" else None
        parts.append(f"{name} ({detail})" if detail else name)
    return "Shown without having passed the fit checks: " + "; ".join(parts) + "."


def seating_sentence(entry):
    """Plain statement of what the trees were seated on and how well they fit this heart."""
    fit = (entry.get("fit") or {}).get("trees")
    if fit:
        points = sum(t["centreline_points_in_tissue"] for t in fit.values())
        depth = max(t["tube_embedded_depth_mm_max"] for t in fit.values())
        measured = (
            f"Measured fit on this heart in its reference shape: {points} centreline points in "
            f"tissue, largest embedding of a tube in the wall {depth:.2f} mm."
        )
    else:
        measured = "No measured fit is registered for this heart."
    statement = fit_statement(entry.get("fit"))
    if not fit:  # no measured numbers: "fit not checked" is the whole statement
        measured, statement = "No measured fit is registered for this heart: fit not checked.", ""
    measured = f"{measured} {statement}" if statement else measured
    status = f" Status: {entry['status']}." if entry.get("status") else ""
    if entry.get("seated_on_this_heart"):
        return f"Trees: {entry['label']}, seated on this heart. {measured}{status}"
    return (
        f"Trees: {entry['label']}. They were seated on a different mesh, {entry['seated_on']}, "
        f"not on this heart; they are shown here because they fit it numerically. "
        f"{measured}{status}"
    )


def carry_revision(config=None):
    """Identity of the carry, relaxation and tube rule: its name, constants and parameters.

    Part of every vessel cache key and of the stored metadata key. Change ``RULE`` whenever the
    carried geometry changes in any other way (the constants are covered automatically).
    """
    return hashlib.sha256(
        json.dumps(
            [
                RULE,
                SIDES_THICK,
                SIDES_THIN,
                SIDES_SPLIT_MM,
                FLARE_RADII,
                FLARE_SHARE,
                MITRE_MAX,
                STRAIGHT_THROUGH,
                BORE_REACH_MM,
                OPENING_RULE,
                MOUTH_RADII,
                BLEND_RADII,
                LOFT_RINGS,
                MOUTH_MM,
                BLEND_MM,
                SURFACE_MAX_MM,
                OUTLINE_BINS,
                ROOT_REACH_MM,
                (config or RELAX).identity(),
            ]
        ).encode()
    ).hexdigest()[:12]


def tree_identity(entry, config=None):
    """What a cached frame of this run's vessel layers depends on."""
    return hashlib.sha256(
        json.dumps(
            [
                carry_revision(config),
                entry["mesh_sha256"],
                entry["reference"],
                {k: v["sha256"] for k, v in sorted(entry["trees"].items())},
            ],
            sort_keys=True,
        ).encode()
    ).hexdigest()[:20]


class VesselSet:
    """The registered trees of one run: tubes and carriers, built lazily and held."""

    def __init__(self, registry, entry, reference, config=None):
        """``reference``: dict of nodes_mm, cells, labels, triangles, surface_ids (input prefix);
        ``config``: relaxation parameters (default :data:`RELAX`)."""
        self.registry, self.entry, self.reference = registry, entry, reference
        self.config = config or RELAX
        self.identity = tree_identity(entry, self.config)
        self._shared = None
        self._layers = {}
        self._relaxers = {}
        self._clamps = {}
        self.rest_report = {}
        self._solved = {}

    def shared(self):
        if self._shared is None:
            r = self.reference
            cells = r["cells"][~np.isin(r["labels"], PROXY_LABELS)]
            index = TissueIndex(r["nodes_mm"], cells)
            outer = outer_faces(index, r["triangles"], r["surface_ids"])
            self._shared = index, outer
            labels = np.asarray(r["labels"])[~np.isin(r["labels"], PROXY_LABELS)]
            self._root = root_wall_faces(index, r["triangles"], r["surface_ids"], labels)
        return self._shared

    def pose_clamp(self, name, carrier, keep, rows):
        """(m,) weight with which each kept node is held at a pose: a vein in its bore, an
        arterial stem on the aortic root (position and direction)."""
        clamp = np.zeros(len(keep))
        if carrier.bore_weight.shape[1]:
            clamp = np.maximum(clamp, carrier.bore_weight[keep].max(1))
        self.shared()
        if TREE_LAYERS[name] == "arterial" and len(self._root):
            adjacent = defaultdict(list)
            for u, v in rows:
                adjacent[int(u)].append(int(v))
                adjacent[int(v)].append(int(u))
            nodes = self.reference["nodes_mm"]
            tree = cKDTree(nodes[self._root].mean(1))
            _, distance, _ = nearest_on_faces(nodes, self._root, tree, carrier.points[keep])
            for end in range(len(keep)):
                if len(adjacent[end]) == 1 and distance[end] < ROOT_REACH_MM:
                    clamp[[end, *adjacent[end]]] = 1.0
        return clamp

    def relaxer(self, name):
        """(skeleton, clamp weights, seated heights) of a layer's drawn line (kept nodes)."""
        if name not in self._relaxers:
            _, tube, carrier = self.layer(name)
            keep = tube.keep
            radius = self.registry.graph(self.entry, TREE_LAYERS[name])[1][keep]
            skeleton = relax.Skeleton(carrier.points[keep], radius, tube.edges, self.config)
            self._relaxers[name] = (skeleton, self._clamps[name], carrier.surface.height[keep])
        return self._relaxers[name]

    def layer(self, name):
        """(graph, tube, carrier) of a layer, or None when the registry has no such tree.

        The graph is the generated one; the carrier and tube are built on its smoothed rest course
        (:func:`vessel_relax.smooth_rest`) when ``config.rest_max_kr`` is positive.
        """
        if name not in self._layers:
            graph = self.registry.graph(self.entry, TREE_LAYERS[name])
            if graph is None:
                self._layers[name] = None
            else:
                points, radius, edges = graph
                index, outer = self.shared()
                r = self.reference

                def carrier_of(p):
                    return make_carrier(
                        p,
                        r["nodes_mm"],
                        index,
                        outer,
                        r["triangles"],
                        r["surface_ids"],
                        radius,
                        edges,
                        self.entry.get("cs_root"),
                    )

                carrier = carrier_of(points)
                plan = plan_graph(points, radius, edges)
                keep = plan[0]
                rows = np.searchsorted(keep, np.array(plan[1], dtype=np.int64).reshape(-1, 2))
                clamp = self.pose_clamp(name, carrier, keep, rows)
                if self.config.rest_max_kr > 0:
                    degree = np.bincount(rows.ravel(), minlength=len(keep))
                    hold = np.where(degree != 2, 1.0, clamp)  # ends and junctions stay in place
                    carried = carrier.carry(r["nodes_mm"])
                    smooth, report = relax.smooth_rest(
                        points[keep], radius[keep], rows, carried.normal[keep], hold, self.config
                    )
                    moved = points.copy()
                    moved[keep] = smooth
                    report["radius_mm"] = radius[keep]
                    self.rest_report[name] = report
                    points = moved
                    carrier = carrier_of(points)
                attach = (
                    bore_attachments(points, radius, plan, carrier.bores, r["nodes_mm"])
                    if TREE_LAYERS[name] == "venous"
                    else []
                )
                for a in attach:
                    for node, weight in a["follow"].items():
                        column = carrier.bore_weight[:, a["bore"]]
                        column[node] = max(column[node], weight)
                if attach:
                    clamp = np.maximum(clamp, carrier.bore_weight[keep].max(1))
                self._clamps[name] = clamp
                tube = build_tube(points, radius, edges, plan, attach)
                self._layers[name] = (graph, tube, carrier)
        return self._layers[name]

    def geometry(self, name):
        """Static topology of a layer, in the form of the viewer's other polygon layers."""
        _, tube, _ = self.layer(name)
        identity = hashlib.sha256(self.identity.encode())
        identity.update(name.encode())
        identity.update(np.ascontiguousarray(tube.cells, dtype="<u4").tobytes())
        return dict(
            cells=tube.cells,
            node_count=tube.vertex_count,
            geometry_id="coronary-tube-v6:" + identity.hexdigest(),
        )

    def solved(self, name, nodes_mm):
        """(carried, relaxed) of a layer from its own targets only, kept for the latest frame."""
        key = hash(np.ascontiguousarray(nodes_mm[::211]).tobytes())
        store = self._solved
        if store.get("key") != key:
            store = self._solved = {"key": key}  # another frame: a threaded caller keeps its own
        if name not in store:
            _, tube, carrier = self.layer(name)
            skeleton, clamp, seated = self.relaxer(name)
            carried = carrier.carry(nodes_mm)
            keep = tube.keep
            store[name] = (
                carried,
                skeleton.relax(
                    carried.position[keep],
                    carried.normal[keep],
                    carried.gradient[keep],
                    clamp,
                    carried.foot[keep],
                    seated,
                ),
            )
        return store[name]

    def relaxed(self, name, nodes_mm):
        """(carried, relaxed) of a layer: the targets and the drawn kept nodes (mm), after an
        artery and a vein that overlap have been moved apart (:func:`vessel_relax.separate`)."""
        carried, result = self.solved(name, nodes_mm)
        others = [n for n in TREE_LAYERS if n != name and self.layer(n) is not None]
        if not self.config.separate_trees or not others:
            return carried, result
        other = others[0]
        _, tube, _ = self.layer(name)
        _, other_tube, _ = self.layer(other)
        _, clamp, _ = self.relaxer(name)
        radius = self.registry.graph(self.entry, TREE_LAYERS[name])[1][tube.keep]
        other_radius = self.registry.graph(self.entry, TREE_LAYERS[other])[1][other_tube.keep]
        points = relax.separate(
            result.position,
            radius,
            tube.edges,
            carried.normal[tube.keep],
            clamp,
            self.solved(other, nodes_mm)[1].position,
            other_radius,
            other_tube.edges,
            yield_ties=TREE_LAYERS[name] == "venous",
        )
        if points is result.position:
            return carried, result
        moved = replace(result, position=points)
        return carried, moved

    def vertices(self, name, nodes_mm, method="relaxed"):
        """Tube vertices (mm) of a layer for current mesh node positions (mm).

        ``method``: "relaxed" (the viewer's) or "carried" (the targets as they are, the earlier
        rule, for comparison).
        """
        _, tube, carrier = self.layer(name)
        weights = carrier.bore_weight[tube.keep]
        if method == "carried":
            carried = carrier.carry(nodes_mm)
            return tube_vertices(
                tube,
                carried.position[tube.keep],
                carried.gradient[tube.keep],
                weights,
                carried.states,
                nodes_mm=nodes_mm,
            )
        carried, result = self.relaxed(name, nodes_mm)
        return tube_vertices(
            tube,
            result.position,
            carried.gradient[tube.keep],
            weights,
            carried.states,
            rotmin=True,
            nodes_mm=nodes_mm,
        )


# ---------------------------------------------------------------------------------- fit


def fit_report(nodes_mm, cells, triangles, surface_ids, graphs, labels=None):
    """Numbers saying whether seated graphs fit a heart in its reference shape.

    ``graphs`` maps tree name to (points mm, radius mm, edges). Tissue is every tetrahedron whose
    label is not a blood-passage proxy. "Outer surface" is ``outer_faces``.
    """
    cells = np.asarray(cells)
    if labels is not None:
        cells = cells[~np.isin(labels, PROXY_LABELS)]
    index = TissueIndex(nodes_mm, cells)
    outer = outer_faces(index, triangles, surface_ids)
    outer_tree = cKDTree(nodes_mm[outer].mean(1))
    bores = find_bores(nodes_mm, triangles, surface_ids)
    report = {"trees": {}, "bores": []}
    for name, (points, radius, _) in graphs.items():
        cell, _ = index.containing(points)
        _, best, _ = nearest_on_faces(nodes_mm, outer, outer_tree, points)
        gap = best - radius
        report["trees"][name] = {
            "points": len(points),
            "centreline_points_in_tissue": int((cell >= 0).sum()),
            "distance_to_outer_surface_mm_p5_p50_p95": np.percentile(best, [5, 50, 95])
            .round(3)
            .tolist(),
            "tube_embedded_fraction": float((gap < 0).mean()),
            "tube_embedded_depth_mm_max": float(max(0.0, -gap.min())),
        }
    for bore in bores:
        entry = {"centre_mm": bore.centre.round(2).tolist(), "radius_mm": round(bore.radius, 3)}
        best = {"points": 0, "offset_max": None, "offset_median": None}
        reach = GATES["bore_reach_mm"]
        for name, (points, radius, _) in graphs.items():
            along = (points - bore.centre) @ bore.axis
            radial = np.linalg.norm((points - bore.centre) - np.outer(along, bore.axis), axis=1)
            # the bore's own vein: of its calibre, on its axis, in it or within reach of its mouth
            gap = np.maximum(np.maximum(bore.z0 - along, along - bore.z1), 0.0)
            mine = (gap <= reach) & (radial < bore.radius) & (radius >= 0.7 * bore.radius)
            if mine.sum() > best["points"]:
                near = np.flatnonzero(mine)
                near = (
                    near[gap[near] <= 0.5]
                    if (gap[near] <= 0.5).any()
                    else near[np.argsort(gap[near])[:3]]
                )
                best = {
                    "tree": name,
                    "points": int(mine.sum()),
                    "nearest_gap_to_bore_mm": round(float(gap[mine].min()), 3),
                    "offset_max": round(float(radial[near].max()), 3),
                    "offset_median": round(float(np.median(radial[near])), 3),
                    "vein_radius_median": round(float(np.median(radius[mine])), 3),
                }
        report["bores"].append({**entry, **best})
    checks = {}
    for name, info in report["trees"].items():
        checks[f"{name}: no centreline point in tissue"] = (
            info["centreline_points_in_tissue"] <= GATES["centreline_points_in_tissue"]
        )
        checks[f"{name}: tube embedded fraction"] = (
            info["tube_embedded_fraction"] <= GATES["tube_embedded_fraction_max"]
        )
    for k, info in enumerate(report["bores"]):
        checks[f"bore {k}: a vein ends in it or within {GATES['bore_reach_mm']} mm"] = (
            info["points"] >= GATES["bore_points_min"]
        )
        checks[f"bore {k}: vein within {GATES['bore_offset_mm_max']} mm of axis"] = (
            info["offset_max"] is not None and info["offset_max"] <= GATES["bore_offset_mm_max"]
        )
    report["checks"] = checks
    report["passed"] = bool(checks) and all(checks.values())
    return report


# ---------------------------------------------------------------------------------- registration


def register(registry_path, mesh_npz, graphs, label, source_note, seated_on=None, status=None):
    """Verify seated graphs on a heart mesh and add them to the registry (copies the graphs).

    Refuses (ValueError with the report) when any gate fails; nothing is written then.
    """
    with np.load(mesh_npz, allow_pickle=False) as mesh:
        nodes, cells = mesh["nodes"], mesh["cells"]
        labels = mesh["labels"] if "labels" in mesh.files else None
        triangles, surface_ids = mesh["triangles"], mesh["surface_ids"]
        groups = mesh["groups"] if "groups" in mesh.files else None
    if groups is not None and (groups == "fat").any():
        # a heart extended by simulated fat cells: the trees belong to (and are checked on) the
        # heart part, which must be the leading cells and nodes (the viewer compares that prefix)
        heart = np.flatnonzero(groups != "fat")
        if len(heart) != heart.max() + 1:
            raise ValueError("The fat cells do not follow the heart's cells")
        cells = cells[heart]
        nodes = nodes[: int(cells.max()) + 1]
        labels = labels[heart] if labels is not None else None
    loaded = {}
    for name, path in graphs.items():
        with np.load(path, allow_pickle=False) as data:
            loaded[name] = (data["points"], data["radius"], data["edges"])
    report = fit_report(nodes * 1e3, cells, triangles, surface_ids, loaded, labels)
    if not report["passed"]:
        raise ValueError("Trees do not fit this heart: " + json.dumps(report["checks"], indent=1))
    registry_path = Path(registry_path)
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    mesh_sha = file_sha256(mesh_npz)
    entry = {
        "mesh_sha256": mesh_sha,
        "label": label,
        "source_note": source_note,
        "seated_on_this_heart": seated_on is None,
        "seated_on": seated_on or "this mesh",
        "reference": mesh_reference(nodes, cells, triangles, surface_ids),
        "trees": {},
        "fit": report,
    }
    if status:  # shown in the layer note, e.g. that the run is experimental
        entry["status"] = status
    (registry_path.parent / "graphs").mkdir(exist_ok=True)
    for name, path in graphs.items():
        target = Path("graphs") / f"{mesh_sha[:12]}-{name}.npz"
        shutil.copyfile(path, registry_path.parent / target)
        entry["trees"][name] = {
            "file": str(target),
            "sha256": file_sha256(registry_path.parent / target),
            "original": str(Path(path).resolve()),
            "original_sha256": file_sha256(path),
        }
    data = {"schema": "run-viewer-vessel-registry-v1", "meshes": []}
    if registry_path.is_file():
        data = json.loads(registry_path.read_text())
    data["meshes"] = [m for m in data["meshes"] if m["mesh_sha256"] != mesh_sha] + [entry]
    registry_path.write_text(json.dumps(data, indent=1))
    return entry


def main():
    parser = argparse.ArgumentParser(description="Register seated coronary trees for the viewer.")
    parser.add_argument("registry", type=Path)
    parser.add_argument("mesh", type=Path, help="the input heart mesh.npz the trees were seated on")
    parser.add_argument("--arterial", type=Path, required=True)
    parser.add_argument("--venous", type=Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--note", default="")
    parser.add_argument("--status", help="plain-words status shown in the layer note")
    parser.add_argument(
        "--seated-on",
        help="what the trees were seated on when that is not this mesh (omit if it is this mesh)",
    )
    args = parser.parse_args()
    entry = register(
        args.registry,
        args.mesh,
        {"arterial": args.arterial, "venous": args.venous},
        args.label,
        args.note,
        args.seated_on,
        args.status,
    )
    print(json.dumps(entry["fit"], indent=1))


if __name__ == "__main__":
    main()
