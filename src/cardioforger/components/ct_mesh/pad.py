"""Surround pad of a candidate mesh: labels 60/61, inner contact face 161, fixed outer nodes.

* 4,358 cells = 3 x 1,436 inner triangles: every inner triangle is extruded into a prism that is
  split into three tetrahedra; no node is shared with the heart;
* inner face 161: edges 8-9.7 mm (median 9.0), 497 cm2 against 433 cm2 of 160, wound like 160
  (normal pointing away from the heart, into the pad cell); it covers 97-99.6 % of the epicardium of
  each of RV, LV, RA, LA (labels 30-33) and nothing of the great vessels (label 40) or the valve
  rings 35/36 (it ends at a single open rim at the base);
* thickness 15 mm (10.8 to 15.3 mm); label 60 (basal, soft) where the face centroid is above 0.5 of
  the apex-to-mitral axis, 61 (apical) below; identity fiber frames;
* the pad's boundary nodes that are not on 161 (736 of 1,474) are fixed in all three directions.

``build_pad`` reproduces this from the mesh alone: the inner face is the epicardial faces of cells
labeled 30-33 (filtered here, whatever else surface 160 contains), decimated and relaxed to the
target edge, extruded along smoothed outward normals and split into tetrahedra with the
index-ordered rule that keeps neighboring prisms conforming. Prisms that would reach into the
heart are removed. Materials come from the settings (``Mat_60``, ``Mat_61``); this module only
sets labels.
"""

from __future__ import annotations

import copy
import time
from dataclasses import asdict, dataclass, replace
from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg  # noqa: F401  (sp.linalg.spsolve)
from scipy.spatial import cKDTree

from cardioforger.components.ct_mesh import contract as contract_module
from cardioforger.components.ct_mesh import pad_checks

PAD_LABELS = (60, 61)
EPICARDIAL_LABELS = (30, 31, 32, 33)
MASTER_SURFACE, PAD_FACE = 160, 161
# Named pad rules (chosen per case in the whole-model configuration, ``"pad": {"rule": NAME}``; a
# case without the key keeps the first one). They differ only in the gap pruning below.
DEFAULT_PAD_RULE = "open-faces-v1"
PAD_RULES = {
    "open-faces-v1": "gap pruning pairs the pad against the open faces of 160 only (every pad "
    "built, case 250's included)",
    "all-faces-v2": "gap pruning pairs the pad against every epicardial face of 160, the sulcus "
    "faces too, as the contract and the solver do: a pad face seated on a groove lip that "
    "overhangs the groove floor by more than max_pair_gap_m is removed",
}
FIXED_MARKER = 7  # TetGen node marker bits 1, 2, 4: fixed in x, y, z (core/case.py:154)


def pruning_master(rule, every_face, open_faces):
    """The master faces the gap pruning pairs the pad against under the named ``rule``."""
    if rule not in PAD_RULES:
        raise ValueError(f"unknown pad rule {rule!r}; rules: {', '.join(PAD_RULES)}")
    return every_face if rule == "all-faces-v2" else open_faces


def far_triangles(points, master, inner_triangles, max_gap_m):
    """Indices of the inner-face triangles with a contact pair (first accepted slave, minimum
    cosine of the launch) farther than ``max_gap_m`` from ``master``."""
    table = pad_checks.contact_pairs(
        points, master, inner_triangles, minimum_cosine=pad_checks.LAUNCH_MINIMUM_COSINE
    )
    return np.unique(table["triangle"][np.abs(table["gap"]) > max_gap_m])


@dataclass(frozen=True)
class PadParameters:
    """Geometry of the pad: the thickness is the measured value of main-root12; the inner face is
    built finer than root12's (see ``refine_*``) because the morphed CT meshes have grooves and
    vessel roots that an 8 mm planar facet cannot follow."""

    thickness_m: float = 0.015
    edge_m: float = 0.008
    basal_height: float = 0.5  # of the apex-to-mitral axis: label 60 above, 61 below
    relaxation_iterations: int = 30
    normal_smoothing: tuple = (2, 10, 20, 40, 80)  # tried in turn until every prism is positive
    min_triangle_quality: float = 0.2  # inner triangles below this (slivers at rims) are dropped
    min_island_triangles: int = 3  # smaller edge-connected pieces of the inner face are dropped,
    min_island_area_m2: float = 0.0  # and those of less area (off: the thickness floor keeps
    # small islands from being patches of near-massless prisms)
    overlap_flag_depth_m: float = 0.001  # prisms reaching deeper than this into the heart act:
    max_raise_m: float = 0.001  # inner nodes are raised (<= this) out of the myocardium; a prism
    # that reaches into other tissue (rings, vessels) or deeper than this is removed
    raise_margin_m: float = 0.0005
    min_cell_ratio: float = 0.06  # prisms with a tetrahedron below these are removed (the contract
    min_cell_dihedral_deg: float = 5.0
    thinning_factor: float = 0.8  # a prism that fails (overlap, shape, fold) first gets thinner:
    max_thinnings: int = 5  # its inner nodes' thickness is scaled this often, then it is removed
    trim_rounds: int = 12
    fit_iterations: int = 6  # least-squares fit of the inner face to the master quadrature points
    fit_regularisation: float = 0.05  # Tikhonov weight (relative to the pair count per vertex)
    fit_outlier_m: float = 0.003  # pairs with a larger gap do not drive the fit
    fit_max_shift_m: float = 0.003
    max_pair_gap_m: float = 0.004  # a triangle with a matched pair beyond this is removed
    prune_rounds: int = 4
    seed: int = 0
    # Local refinement: a planar facet over a bulge or groove of radius R cuts into the tissue or
    # hovers over it by the sagitta L^2 / 8R; the prism is then thinned or removed. Triangles
    # whose matched pairs are further than refine_gap_m from 160 are split (edges down to
    # refine_max_edge_m), refine_rounds times; a prism that still fails after its thinnings splits
    # its triangle (failure_refine_rounds) instead of being dropped with it. A small triangle under
    # a 15 mm layer makes needle-like tetrahedra, which the shape guard answers by thinning the
    # prism to the floor: fine refinement (3.5 mm edges) left a quarter of the free nodes at 1-5 %
    # of the mass of a node of the open pad, so the defaults refine only to 6 mm.
    refine_rounds: int = 1
    refine_gap_m: float = 0.0015
    refine_max_edge_m: float = 0.006
    failure_refine_rounds: int = 2
    taper_slope: float = 1.0  # > 0: thickness changes by at most this per unit length along the
    # inner face (a thinned prism tapers into its neighbors instead of standing next to a full one)
    guard_rounds: int = 4  # final check of the built pad (cell shape, folds, overlap, weak nodes)
    # after pruning (it changes the vertex normals around the holes); the last round removes what
    # is still defective, so no pad cell leaves below the floors
    order_by_degree: bool = True  # split prisms so the nodes of fewest triangles get most cells
    # (by index a tip of the layer can be held by one tetrahedron)
    # Thickness floor. The pad is built with each of these numbers of thinnings in turn (floor =
    # thickness_m x thinning_factor ** n: 9.6, 7.7, 6.1, 4.9 mm), the thickest first, until the
    # contact coverage of the open faces reaches coverage_target; the last build stays if none
    # does. () builds once with max_thinnings. The coupled runs ran away at pad nodes of 3-5 mm
    # prisms (4.9 mm too); main-root12 has no prism thinner than 10.8 mm.
    coverage_ladder: tuple = (2, 3, 4, 5)
    coverage_target: float = 0.955
    sulcus_width_m: float = 0.010  # > 0: 160 faces whose outward normal meets another wall of the
    # heart within this distance (a sulcus or crevice) get no pad. A pad there cannot be thick
    # (3-5 mm) and is crushed when the walls approach: the thin free nodes at the mouths of the
    # interventricular sulci ran away in the coupled runs
    rim_min_scale: float = 0.0  # > 0: no vertex on the rim of the inner face is thinner than
    # this fraction of the thickness (the prisms of such a rim vertex go, ring by ring)
    sulcus_buffer_rings: int = 0  # rings of faces around a sulcus that get no pad either
    min_node_triangles: int = 0  # off: a free (inner-face) node of fewer inner triangles, or with
    min_node_volume: float = 0.0  # less lumped volume than this fraction of the design layer's,
    # loses its prisms; it costs 3-7 % of the coverage at a fraction of 0.1
    rule: str = DEFAULT_PAD_RULE  # a key of ``PAD_RULES``


@dataclass
class PadResult:
    mesh: contract_module.CandidateMesh
    record: dict
    # positions (m) of what the construction changed: ``dropped_cleaning``, ``removed`` (prism
    # centroids), ``thinned`` and ``lifted`` (inner nodes); kept for diagnosis
    history: dict | None = None


# ----------------------------------------------------------------------------- geometry
def landmarks(mesh):
    """Apex, mitral-ring center, axis (apex to mitral) and length; see ``pad_checks.landmarks``."""
    return pad_checks.landmarks(
        np.asarray(mesh.nodes),
        np.asarray(mesh.cells),
        np.asarray(mesh.labels),
        np.asarray(mesh.triangles),
        np.asarray(mesh.surface_ids),
    )


def epicardial_patch(mesh):
    """Triangles (outward wound) of the epicardium of the four chambers, and a source note.

    Surface 160 filtered to faces of cells labeled 30-33 (the builder's 160 may include faces of
    other labels); when 160 is absent, the mesh boundary faces of those cells that no surface
    lists."""
    cells, labels = np.asarray(mesh.cells), np.asarray(mesh.labels)
    index = contract_module._Index(mesh)
    triangles = np.asarray(mesh.triangles)
    ids = np.asarray(mesh.surface_ids)
    note = {}
    if (ids == MASTER_SURFACE).any():
        candidate = triangles[ids == MASTER_SURFACE]
        note["source"] = "surface 160 filtered to faces of cells labelled 30-33"
    else:
        listed = np.isin(
            contract_module._tri_keys(index.faces, index.n),
            contract_module._tri_keys(triangles, index.n),
        )
        candidate = index.faces[index.boundary & ~listed]
        note["source"] = "mesh boundary faces of cells labelled 30-33 in no surface"
    count, face = index.find(candidate)
    owner = np.where(face >= 0, index.owner[np.maximum(face, 0)], -1)
    keep = (count == 1) & np.isin(labels[np.maximum(owner, 0)], EPICARDIAL_LABELS) & (owner >= 0)
    note["candidate_triangles"] = len(candidate)
    note["dropped_not_30_33"] = int((~keep).sum())
    patch, owner = candidate[keep], owner[keep]
    opposite = cells[owner].sum(1) - patch.sum(1)
    nodes = np.asarray(mesh.nodes)
    normal = np.cross(
        nodes[patch][:, 1] - nodes[patch][:, 0], nodes[patch][:, 2] - nodes[patch][:, 0]
    )
    inward = ((nodes[opposite] - nodes[patch][:, 0]) * normal).sum(1) > 0
    patch = np.where(inward[:, None], patch[:, [0, 2, 1]], patch)
    note["reoriented"] = int(inward.sum())
    return patch, note


def _compact(nodes, triangles):
    used, inverse = np.unique(triangles, return_inverse=True)
    return nodes[used], inverse.reshape(-1, 3), used


def _vertex_graph(count, triangles):
    e = np.sort(
        np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]), 1
    )
    unique, per_edge = np.unique(e, axis=0, return_counts=True)
    graph = sp.coo_matrix(
        (
            np.ones(2 * len(unique)),
            (np.r_[unique[:, 0], unique[:, 1]], np.r_[unique[:, 1], unique[:, 0]]),
        ),
        shape=(count, count),
    ).tocsr()
    boundary = np.zeros(count, bool)
    boundary[unique[per_edge == 1].ravel()] = True
    return graph, boundary, unique, per_edge


def triangle_quality(points, triangles):
    """4 sqrt(3) A / sum(l^2): 1 for an equilateral triangle."""
    a, b, c = (points[triangles[:, i]] for i in range(3))
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
    squares = ((b - a) ** 2).sum(1) + ((c - b) ** 2).sum(1) + ((a - c) ** 2).sum(1)
    return 4 * np.sqrt(3) * area / np.maximum(squares, 1e-300)


def _decimate(points, triangles, target_triangles):
    import vtk
    from vtk.util import numpy_support as ns

    poly = vtk.vtkPolyData()
    vp = vtk.vtkPoints()
    vp.SetData(ns.numpy_to_vtk(np.ascontiguousarray(points), deep=True))
    poly.SetPoints(vp)
    cells = vtk.vtkCellArray()
    flat = np.hstack([np.full((len(triangles), 1), 3), triangles]).astype(np.int64).ravel()
    cells.SetCells(len(triangles), ns.numpy_to_vtkIdTypeArray(flat, deep=True))
    poly.SetPolys(cells)
    reduction = float(np.clip(1 - target_triangles / len(triangles), 0.0, 0.999))
    decimator = vtk.vtkQuadricDecimation()
    decimator.SetInputData(poly)
    decimator.SetTargetReduction(reduction)
    decimator.VolumePreservationOn()
    decimator.Update()
    out = decimator.GetOutput()
    return (
        ns.vtk_to_numpy(out.GetPoints().GetData()).copy(),
        ns.vtk_to_numpy(out.GetPolys().GetData()).reshape(-1, 4)[:, 1:].copy().astype(np.int64),
    )


def inner_surface(nodes, patch, params, history=None):
    """Decimate and relax the epicardial patch to the target edge; outward wound, on the patch.

    Quadric decimation (VTK) to the triangle count of an equilateral mesh of ``edge_m``, then
    tangential Laplacian relaxation of the interior vertices, each projected back to the nearest
    point sample of the original patch, so the surface stays within about 1 mm of it. Boundary
    vertices (rims at vessels and rings) stay where decimation put them."""
    pts, tri, _ = _compact(nodes, patch)
    area = pad_checks.triangle_normals(pts, tri)[1].sum()
    target = int(area / (np.sqrt(3) / 4 * params.edge_m**2) * 1.15)
    p, t = _decimate(pts, tri, target)
    used = np.unique(t)
    remap = np.full(len(p), -1)
    remap[used] = np.arange(len(used))
    p, t = p[used], remap[t]
    rng = np.random.default_rng(params.seed)
    bary = rng.dirichlet([1, 1, 1], (len(tri), 3))
    sample = (bary[..., None] * pts[tri][:, None]).sum(2).reshape(-1, 3)
    sample = np.vstack([sample, pts])
    sample_normal = np.vstack(
        [np.repeat(pad_checks.triangle_normals(pts, tri)[0], 3, axis=0), np.zeros((len(pts), 3))]
    )
    vertex_normal = np.zeros((len(pts), 3))
    tn, ta = pad_checks.triangle_normals(pts, tri)
    for k in range(3):
        np.add.at(vertex_normal, tri[:, k], tn * ta[:, None])
    sample_normal[-len(pts) :] = vertex_normal / np.maximum(
        np.linalg.norm(vertex_normal, axis=1, keepdims=True), 1e-300
    )
    tree = cKDTree(sample)
    # winding: agree with the original outward normals at the nearest sample
    centroid = p[t].mean(1)
    _, nearest = tree.query(centroid)
    normal = pad_checks.triangle_normals(p, t)[0]
    flip = (normal * sample_normal[nearest]).sum(1) < 0
    t = np.where(flip[:, None], t[:, [0, 2, 1]], t)
    graph, boundary, _, _ = _vertex_graph(len(p), t)
    degree = np.asarray(graph.sum(1)).ravel()
    for _ in range(params.relaxation_iterations):
        moved = graph @ p / np.maximum(degree, 1)[:, None]
        moved = np.where(boundary[:, None], p, moved)
        _, nearest = tree.query(moved)
        p = np.where(boundary[:, None], p, sample[nearest])
    return _clean_surface(p, t, params, history)


def _clean_surface(p, t, params, history=None):
    """Drop folded triangles, slivers and small islands of the inner face.

    ``history`` (dict) receives the centroids of the dropped triangles (``dropped_cleaning``)."""
    before = t
    for _ in range(3):
        vertex = _vertex_normals(p, t, 2)
        tn = pad_checks.triangle_normals(p, t)[0]
        agree = (tn * vertex[t].mean(1)).sum(1)
        keep = (agree > 0.5) & (triangle_quality(p, t) >= params.min_triangle_quality)
        t = t[keep]
    t = _drop_islands(p, t, params)
    if history is not None:
        kept = {tuple(r) for r in np.sort(t, axis=1)}
        gone = np.array([tuple(r) not in kept for r in np.sort(before, axis=1)])
        history["dropped_cleaning"] = p[before[gone]].mean(1) if gone.any() else np.zeros((0, 3))
    return p, t


def _drop_islands(points, triangles, params):
    """Triangles of the edge-connected pieces of the inner face with at least
    ``min_island_triangles`` triangles and ``min_island_area_m2``: a small piece is a floating
    patch of thin prisms with little mass and elastic support against its contact force."""
    piece = _edge_components(triangles)
    area = pad_checks.triangle_normals(points, triangles)[1]
    keep = (np.bincount(piece) >= params.min_island_triangles) & (
        np.bincount(piece, weights=area) >= params.min_island_area_m2
    )
    return triangles[keep[piece]]


def _edge_components(triangles):
    """Component label per triangle, triangles being connected through shared edges."""
    e = np.sort(
        np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]), axis=1
    )
    ids = np.tile(np.arange(len(triangles)), 3)
    order = np.lexsort((e[:, 1], e[:, 0]))
    e, ids = e[order], ids[order]
    same = (e[1:] == e[:-1]).all(1)
    graph = sp.coo_matrix(
        (np.ones(int(same.sum())), (ids[:-1][same], ids[1:][same])), shape=(len(triangles),) * 2
    )
    return sp.csgraph.connected_components(graph, directed=False)[1]


def fit_inner_surface(nodes, patch, inner, tri, params):
    """Move the inner vertices along their normals so the matched contact gaps vanish in the
    least-squares sense.

    The relaxed inner face has its vertices on 160 and planar triangles between them, so the
    gaps are one-sided chord errors (inside convex, outside concave regions). Each matched master
    quadrature point (the solver's own search, ``pad_checks.contact_pairs``) asks for the plane of
    its slave triangle to move by ``-gap`` at the hit point; with barycentric weights ``l_v`` and
    normal shifts ``d_v`` that is ``sum_v l_v d_v (N_v . n_s) / (n_m . n_s) = -gap``. Solved with a
    small Tikhonov term, pairs beyond ``fit_outlier_m`` left out, ``fit_iterations`` times."""
    used = np.unique(tri)
    remap = np.full(len(inner), -1)
    remap[used] = np.arange(len(used))
    local = remap[tri]
    history = []
    inner = inner.copy()
    for _ in range(params.fit_iterations):
        points = np.vstack([nodes, inner[used]])
        slave = local + len(nodes)
        table = pad_checks.contact_pairs(
            points, patch, slave, minimum_cosine=pad_checks.LAUNCH_MINIMUM_COSINE
        )
        gap = table["gap"]
        keep = np.abs(gap) <= params.fit_outlier_m
        history.append(
            {
                "pairs": len(gap),
                "median_abs_gap_mm": float(np.median(np.abs(gap)) * 1e3),
                "p99_abs_gap_mm": float(np.percentile(np.abs(gap), 99) * 1e3),
            }
        )
        t = table["triangle"][keep]
        lam = table["barycentric"][keep]
        g = gap[keep]
        normals = _vertex_normals(inner[used], local, 0)
        n_s = pad_checks.triangle_normals(inner[used], local)[0][t]
        cos = (table["master_normal"][keep] * n_s).sum(1)
        columns = local[t]  # (pairs, 3) vertex ids
        factor = (normals[columns] * n_s[:, None]).sum(2) / cos[:, None]  # (pairs, 3)
        rows = np.repeat(np.arange(len(g)), 3)
        jac = sp.coo_matrix(
            ((lam * factor).ravel(), (rows, columns.ravel())), shape=(len(g), len(used))
        ).tocsr()
        gram = (jac.T @ jac).tocsr()
        count = np.asarray(abs(jac).T.sum(axis=1)).ravel()
        ridge = sp.diags(params.fit_regularisation * np.maximum(count, 1.0) + 1e-9)
        shift = sp.linalg.spsolve((gram + ridge).tocsc(), -(jac.T @ g))
        shift = np.clip(shift, -params.fit_max_shift_m, params.fit_max_shift_m)
        inner[used] = inner[used] + shift[:, None] * normals
    return inner, history


def _snap(inner, count, sample, tree, minimum_m=3e-4):
    """Move the vertices ``inner[count:]`` (new edge midpoints) to the nearest patch sample, except
    where that would put one within ``minimum_m`` of another vertex (a zero-area triangle)."""
    midpoint = inner[count:].copy()
    inner[count:] = sample[tree.query(midpoint)[1]]
    vertices = cKDTree(inner)
    pairs = vertices.query_pairs(minimum_m, output_type="ndarray")
    if len(pairs):
        clash = np.unique(pairs[pairs.max(1) >= count].max(1))
        inner[clash] = midpoint[clash - count]


def refine_marked(points, triangles, marked):
    """Conforming longest-edge refinement of the triangles in ``marked`` (bool per triangle).

    The longest edge of every marked triangle is split; a triangle that gets a split edge which is
    not its longest splits its own longest edge too (Rivara propagation), so the result has no
    hanging node. Children are bisected across every further split edge; winding is kept. Returns
    ``(points, triangles, parent)`` with the new vertices appended at the edge midpoints and
    ``parent`` the source triangle of every new triangle."""
    n = len(points)
    e = np.sort(
        np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]), axis=1
    )
    unique, inverse = np.unique(e, axis=0, return_inverse=True)
    inverse = inverse.reshape(3, -1).T  # edge ids of (ab, bc, ca) per triangle
    length = np.linalg.norm(points[unique[:, 0]] - points[unique[:, 1]], axis=1)
    # total order of the edges (length, then id): the same longest edge on both sides of an edge
    rank = np.empty(len(unique), np.int64)
    rank[np.lexsort((np.arange(len(unique)), length))] = np.arange(len(unique))
    longest = inverse[np.arange(len(triangles)), np.argmax(rank[inverse], axis=1)]
    split = np.zeros(len(unique), bool)
    split[longest[marked]] = True
    while True:
        grow = longest[split[inverse].any(1)]
        if split[grow].all():
            break
        split[grow] = True
    mid = np.full(len(unique), -1, np.int64)
    mid[split] = n + np.arange(int(split.sum()))
    new_points = 0.5 * (points[unique[split, 0]] + points[unique[split, 1]])
    key = {(int(a), int(b)): i for i, (a, b) in enumerate(unique)}

    def edge_id(a, b):  # -1 for the edges created by the bisection itself (never split again)
        return key.get((a, b) if a < b else (b, a), -1)

    out, parent = [], []

    def bisect(a, b, c, source):
        edges = ((a, b), (b, c), (c, a))
        cut = [i for i in range(3) if edge_id(*edges[i]) >= 0 and mid[edge_id(*edges[i])] >= 0]
        if not cut:
            out.append((a, b, c))
            parent.append(source)
            return
        best = max(cut, key=lambda i: rank[edge_id(*edges[i])])
        u, v = edges[best]
        w = (a, b, c)[(best + 2) % 3]
        m = int(mid[edge_id(u, v)])
        bisect(u, m, w, source)
        bisect(m, v, w, source)

    for k, (a, b, c) in enumerate(triangles):
        bisect(int(a), int(b), int(c), k)
    return (
        np.vstack([points, new_points]),
        np.array(out, dtype=np.int64),
        np.array(parent, dtype=np.int64),
    )


def refine_inner_surface(nodes, patch, inner, tri, params):
    """Split the inner triangles whose planar fit leaves matched pairs further than
    ``refine_gap_m`` from the master face, snap the new vertices to the patch and fit again;
    ``refine_rounds`` times.

    A planar facet over a bulge or groove of small radius cuts into the myocardium or hovers over
    it by the sagitta ``L^2 / 8R`` (about 1 mm for 8 mm edges and R = 8 mm); such a prism is
    thinned or removed later. Returns ``(inner, tri, record)``."""
    pts, ptri, _ = _compact(nodes, patch)
    rng = np.random.default_rng(params.seed + 1)
    bary = rng.dirichlet([1, 1, 1], (len(ptri), 3))
    sample = np.vstack([(bary[..., None] * pts[ptri][:, None]).sum(2).reshape(-1, 3), pts])
    tree = cKDTree(sample)
    record = []
    for _ in range(params.refine_rounds):
        used = np.unique(tri)
        remap = np.full(len(inner), -1)
        remap[used] = np.arange(len(used))
        table = pad_checks.contact_pairs(
            np.vstack([nodes, inner[used]]),
            patch,
            remap[tri] + len(nodes),
            minimum_cosine=pad_checks.LAUNCH_MINIMUM_COSINE,
        )
        worst = np.zeros(len(tri))
        np.maximum.at(worst, table["triangle"], np.abs(table["gap"]))
        longest = _edge_lengths(inner, tri).reshape(3, -1).T.max(1)
        marked = (worst > params.refine_gap_m) & (longest > params.refine_max_edge_m)
        record.append({"triangles": len(tri), "marked": int(marked.sum())})
        if not marked.any():
            break
        count = len(inner)
        inner, tri, _ = refine_marked(inner, tri, marked)
        _snap(inner, count, sample, tree)
        inner, fit_record = fit_inner_surface(nodes, patch, inner, tri, params)
        record[-1]["fit_after"] = fit_record[-1]
    return inner, tri, record


def _taper(scale, inner, triangles, params):
    """Limit the thickness slope: ``scale_v <= scale_u + slope * |x_u - x_v| / thickness`` for
    every edge (u, v) of the inner face, by repeated relaxation (a distance transform on the
    edge graph). Only lowers values."""
    e = np.unique(
        np.sort(
            np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]), 1
        ),
        axis=0,
    )
    allowed = params.taper_slope * np.linalg.norm(inner[e[:, 0]] - inner[e[:, 1]], axis=1)
    allowed = allowed / params.thickness_m
    scale = scale.copy()
    for _ in range(10_000):
        low = np.minimum(scale[e[:, 0]], scale[e[:, 1]]) + allowed
        before = scale.copy()
        np.minimum.at(scale, e[:, 0], low)
        np.minimum.at(scale, e[:, 1], low)
        if np.array_equal(scale, before):
            break
    return scale


def refine_failed(nodes, patch, inner, tri, failed, params):
    """Split the triangles of ``tri`` whose vertex triples are in ``failed`` (rows of vertex ids,
    any order) unless their longest edge is already at most ``refine_max_edge_m``; the new
    vertices go onto the patch and the inner face is fitted again. Returns
    ``(inner, tri, info)``."""
    key = {tuple(sorted(int(v) for v in t)) for t in failed}
    hit = np.array([tuple(sorted(int(v) for v in t)) in key for t in tri])
    longest = _edge_lengths(inner, tri).reshape(3, -1).T.max(1)
    marked = hit & (longest > params.refine_max_edge_m)
    info = {"failed": int(hit.sum()), "split": int(marked.sum()), "triangles_before": len(tri)}
    if not marked.any():
        return inner, tri, info
    pts, ptri, _ = _compact(nodes, patch)
    rng = np.random.default_rng(params.seed + 2)
    bary = rng.dirichlet([1, 1, 1], (len(ptri), 3))
    sample = np.vstack([(bary[..., None] * pts[ptri][:, None]).sum(2).reshape(-1, 3), pts])
    count = len(inner)
    inner, tri, _ = refine_marked(inner, tri, marked)
    _snap(inner, count, sample, cKDTree(sample))
    inner, fit_record = fit_inner_surface(nodes, patch, inner, tri, params)
    info["triangles_after"] = len(tri)
    info["fit_after"] = fit_record[-1]
    return inner, tri, info


def weak_node_prisms(built, tri, n0, params):
    """Prisms that carry a weak free node: an inner-face node of fewer than ``min_node_triangles``
    inner triangles, or whose lumped volume (a quarter of the volume of its cells) is below
    ``min_node_volume`` of the volume the design layer would give it (the third of the area of its
    triangles times half the design thickness, which a node in a full-thickness interior gets).
    Such a node has little inertia and elastic support against the contact force of the master
    quadrature points it carries: tips and rims of the layer, thinned prisms. Returns
    ``(prism ids, number of weak nodes)``."""
    count = built["inner_count"]
    local = built["cells"] - n0
    lumped = np.bincount(
        local.ravel(), weights=np.repeat(built["volume"] / 4, 4), minlength=2 * count
    )
    local_tri = np.searchsorted(np.unique(tri), tri)
    base = built["points"][:count]
    area = pad_checks.triangle_normals(base, local_tri)[1]
    share = np.zeros(count)
    degree = np.zeros(count, np.int64)
    for k in range(3):
        np.add.at(share, local_tri[:, k], area / 3)
        np.add.at(degree, local_tri[:, k], 1)
    present = degree > 0
    ratio = lumped[:count] / np.maximum(share * params.thickness_m / 2, 1e-30)
    weak = present & ((degree < params.min_node_triangles) | (ratio < params.min_node_volume))
    return np.flatnonzero(weak[local_tri].any(1)), int(weak.sum())


def _vertex_normals(points, triangles, smoothing):
    n, a = pad_checks.triangle_normals(points, triangles)
    out = np.zeros((len(points), 3))
    for k in range(3):
        np.add.at(out, triangles[:, k], n * a[:, None])
    graph = _vertex_graph(len(points), triangles)[0]
    degree = np.asarray(graph.sum(1)).ravel() + 1
    out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-300)
    for _ in range(smoothing):
        out = (out + graph @ out) / degree[:, None]
        out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-300)
    return out


def prism_tetrahedra(triangles, outer_offset, rank=None):
    """Three conforming tetrahedra per prism (inner triangle ``a, b, c``; outer copy ``+ offset``).

    With the inner vertices ordered a < b < c (by index, or by ``rank`` when given: any one total
    order of the vertices) the tetrahedra are (a,b,c,c'), (a,b,b',c'), (a,a',b',c'): the diagonal
    of every side quadrilateral joins the lower inner node to the higher outer node, so
    neighboring prisms agree on it. ``a`` is in all three tetrahedra, ``c`` in one: ranking the
    vertices by their number of triangles gives the tips of the layer the most cells. Returns
    ``(cells, source triangle)``."""
    key = triangles if rank is None else rank[triangles]
    order = np.take_along_axis(triangles, np.argsort(key, axis=1, kind="stable"), axis=1)
    a, b, c = order[:, 0], order[:, 1], order[:, 2]
    a2, b2, c2 = a + outer_offset, b + outer_offset, c + outer_offset
    cells = np.stack(
        [
            np.stack([a, b, c, c2], 1),
            np.stack([a, b, b2, c2], 1),
            np.stack([a, a2, b2, c2], 1),
        ],
        axis=1,
    ).reshape(-1, 4)
    return cells, np.repeat(np.arange(len(triangles)), 3)


def _orient(points, cells):
    p = points[cells]
    volume = (
        np.einsum("ij,ij->i", p[:, 1] - p[:, 0], np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 0])) / 6
    )
    swap = volume < 0
    cells = cells.copy()
    cells[swap] = cells[swap][:, [0, 2, 1, 3]]
    return cells, np.abs(volume)


def _assemble(mesh, inner, triangles, params, geometry, smoothing, raised, scale):
    """Pad nodes, cells, labels and the 161 triangles of one extrusion (global node indices).

    ``raised``: per inner vertex, how far it is moved out along its normal before extrusion;
    ``scale``: per inner vertex, the fraction of the thickness it is extruded."""
    apex, axis, length = geometry
    n0 = len(mesh.nodes)
    used = np.unique(triangles)
    remap = np.full(len(inner), -1)
    remap[used] = np.arange(len(used))
    tri = remap[triangles]
    normal = _vertex_normals(inner[used], tri, smoothing)
    base = inner[used] + raised[used][:, None] * normal
    outer = base + params.thickness_m * scale[used][:, None] * normal
    points = np.vstack([base, outer])
    rank = None
    if params.order_by_degree:
        degree = np.bincount(tri.ravel(), minlength=len(used))
        rank = np.argsort(np.argsort(degree * (len(used) + 1) + np.arange(len(used))))
    cells, source = prism_tetrahedra(tri, len(used), rank)
    cells, volume = _orient(points, cells)
    height = ((base[tri].mean(1) - apex) @ axis) / length
    cell_labels = np.where(height[source] >= params.basal_height, 60, 61)
    return {
        "points": points,
        "cells": cells + n0,
        "labels": cell_labels,
        "inner_triangles": tri + n0,
        "source": source,
        "volume": volume,
        "inner_count": len(used),
        "min_volume": float(volume.min()),
    }


def _fixed_pad_nodes(cells, inner_triangles, n_total):
    """Pad boundary nodes that are not on 161: the root12 rule (measured exactly: 736 of 1,474)."""
    pad_mesh = contract_module.CandidateMesh(
        nodes=np.zeros((n_total, 3)),
        cells=cells,
        labels=np.zeros(len(cells), int),
        triangles=np.zeros((0, 3), int),
        surface_ids=np.zeros(0, int),
        basis=np.zeros((len(cells), 3, 3)),
    )
    index = contract_module._Index(pad_mesh)
    boundary_nodes = np.unique(index.faces[index.boundary])
    return np.setdiff1d(boundary_nodes, np.unique(inner_triangles))


def build_pad(mesh, parameters=None, *, geometry=None):
    """Add the surround pad to ``mesh``; returns ``PadResult`` (new ``CandidateMesh`` + record).

    Simulated epicardial fat (label 2001, ``contract_module.FAT``) is passive tissue attached to
    the myocardium: the pad is built on the myocardial epicardium exactly as for the same heart
    without fat (the fat cells are not part of the pad's patch, obstacle set or guards) and the
    fat cells are attached again after the pad, behind the pad's cells. The pad therefore
    overlaps the fat geometrically; ``record["fat"]`` states how much."""
    labels = np.asarray(mesh.labels)
    fat = labels == contract_module.FAT
    heart = mesh
    if fat.any():
        heart = replace(
            mesh,
            cells=np.asarray(mesh.cells)[~fat],
            labels=labels[~fat],
            basis=np.asarray(mesh.basis)[~fat],
        )
    if geometry is None:
        result = _build_pad_on_heart(heart, parameters)
    else:
        from .pad_parallel import attach

        result = attach(geometry, heart, parameters or PadParameters())
    if heart is mesh:
        return result
    built = result.mesh
    attached = replace(
        built,
        cells=np.vstack([built.cells, np.asarray(mesh.cells)[fat]]),
        labels=np.concatenate([built.labels, labels[fat]]),
        basis=np.vstack([np.asarray(built.basis), np.asarray(mesh.basis)[fat]]),
    )
    inside = pad_checks.overlap_samples(
        attached.nodes,
        attached.cells,
        attached.labels,
        PAD_LABELS,
        ignore_labels=np.setdiff1d(np.unique(attached.labels), [contract_module.FAT]),
    )
    result.record["fat"] = {
        "rule": "pad built on the myocardial epicardium with the fat cells left out of the pad "
        "stage; the fat cells attached again after the pad cells",
        "fat_cells": int(fat.sum()),
        "pad_samples_inside_fat_fraction": float(inside["hit"].mean()),
    }
    return replace(result, mesh=attached)


def _build_pad_on_heart(mesh, parameters=None):
    """``build_pad`` of a mesh without fat cells.

    With ``coverage_ladder`` the pad is built with each number of thinnings in turn (a thicker
    thickness floor first: where the epicardium faces a crevice narrower than the floor the pad
    cannot be thick, and the faces there stay unmatched) and the first build that reaches
    ``coverage_target`` is kept; ``record["floor_ladder"]`` lists the attempts."""
    params = parameters or PadParameters()
    if not params.coverage_ladder:
        return _build_pad(mesh, params)
    attempts, result, surface, master = [], None, None, None
    for thinnings in params.coverage_ladder:
        started = time.perf_counter()
        trial = replace(params, max_thinnings=int(thinnings), coverage_ladder=())
        if surface is None:  # the same for every floor: made once
            surface = _pad_surface(mesh, trial)
        result = _build_pad(mesh, trial, surface)
        built = result.mesh
        if master is None:  # the open faces of the heart: no pad cell enters them
            master = _open_master(surface, built)
        slave = built.triangles[built.surface_ids == PAD_FACE]
        coverage = pad_checks.contact_statistics(built.nodes, master, slave)[
            "coverage_area_fraction"
        ]
        attempts.append(
            {
                "max_thinnings": int(thinnings),
                "seconds": time.perf_counter() - started,
                "thickness_floor_mm": params.thickness_m * params.thinning_factor**thinnings * 1e3,
                "coverage": coverage,
            }
        )
        if coverage >= params.coverage_target:
            break
    # Count the shared surface once and include every discarded floor and coverage check.
    result.record["seconds"] = sum(row["seconds"] for row in attempts)
    result.record["floor_ladder"] = attempts
    return result


def _pad_surface(mesh, params):
    """The part of a pad build that does not depend on the thickness floor (``max_thinnings``): the
    epicardial patch, the faces a sulcus leaves without pad, the landmarks and the fitted and
    refined inner face. A coverage ladder builds the pad for several floors on one heart and
    makes this once; the parameters it reads are the same for every floor."""
    start = time.perf_counter()
    nodes = np.asarray(mesh.nodes, dtype=np.float64)
    labels0 = np.asarray(mesh.labels)
    if np.isin(labels0, PAD_LABELS).any():
        raise ValueError("the mesh already has pad labels 60/61")
    if params.rule not in PAD_RULES:
        raise ValueError(f"unknown pad rule {params.rule!r}; rules: {', '.join(PAD_RULES)}")
    record = {}
    patch, record["patch"] = epicardial_patch(mesh)
    every_face = patch  # every epicardial face: the sulcus faces are cut from ``patch`` below
    free = None
    if params.sulcus_width_m > 0:
        free = pad_checks.free_path(
            nodes, np.asarray(mesh.cells), labels0, patch, reach=params.sulcus_width_m
        )
        shut = free < params.sulcus_width_m
        for _ in range(params.sulcus_buffer_rings):  # the pad ends a few faces from the crevice
            touched = np.zeros(len(nodes), bool)
            touched[patch[shut].ravel()] = True
            shut = shut | touched[patch].any(1)
        _, patch_area = pad_checks.triangle_normals(nodes, patch)
        record["sulcus"] = {
            "width_mm": params.sulcus_width_m * 1e3,
            "faces": int(shut.sum()),
            "area_fraction": float(patch_area[shut].sum() / patch_area.sum()),
        }
        patch = patch[~shut]
    apex, mitral, axis, length = landmarks(mesh)
    record["landmarks"] = {
        "apex_m": apex.tolist(),
        "mitral_m": mitral.tolist(),
        "apex_mitral_length_mm": length * 1e3,
    }
    history = {}
    inner, tri = inner_surface(nodes, patch, params, history)
    history["removed"] = []
    inner, fit_history = fit_inner_surface(nodes, patch, inner, tri, params)
    record["fit"] = fit_history
    if params.refine_rounds:
        inner, tri, record["refine"] = refine_inner_surface(nodes, patch, inner, tri, params)
    history["stage_fit"] = (inner.copy(), tri.copy())
    q = triangle_quality(inner, tri)
    record["inner_surface"] = {
        "triangles_before_trimming": len(tri),
        "triangle_quality_percentiles_0_5_50": [float(v) for v in np.percentile(q, [0, 5, 50])],
        "edge_mm_percentiles_5_50_95": [
            float(v) * 1e3 for v in np.percentile(_edge_lengths(inner, tri), [5, 50, 95])
        ],
    }
    return SimpleNamespace(
        nodes=nodes,
        labels0=labels0,
        tissue=pad_checks.HeartTissue(nodes, np.asarray(mesh.cells)),  # the heart of every sample
        patch=patch,
        every_face=every_face,
        free_path=free,  # of the sulcus pass: only what is nearer than ``sulcus_width_m``
        free_reach=params.sulcus_width_m,
        geometry=(apex, axis, length),
        inner=inner,
        tri=tri,
        record=record,
        history=history,
        seconds=time.perf_counter() - start,
    )


def _open_master(surface, built):
    """``pad_checks.open_master`` of a built pad. The sulcus pass of the surface has measured the
    free path of the epicardial faces of this heart already: when its faces are the master's (the
    same rows in the same order and winding), that free path is taken and not walked again."""
    epicardial = pad_checks.epicardial_master(
        built.nodes, built.cells, built.labels, built.triangles, built.surface_ids
    )
    if (
        surface.free_path is not None
        and surface.free_reach >= pad_checks.SULCUS_WIDTH_M > 0
        and np.array_equal(epicardial, surface.every_face)
    ):
        return epicardial[surface.free_path >= pad_checks.SULCUS_WIDTH_M]
    return pad_checks.open_master(
        built.nodes, built.cells, built.labels, built.triangles, built.surface_ids
    )


def _build_pad(mesh, params, surface=None):
    """One build of the pad with ``params`` (see ``build_pad``); ``surface``: the ``_pad_surface``
    of this heart when the caller has it from an earlier build with another thickness floor.

    The heart arrays are untouched; pad nodes are appended (no node is shared). The fiber frame
    of pad cells is the identity (as in the reference); ``markers`` fixes the pad's outer nodes and
    the heart's ``vessel_end_nodes`` (bits 1|2|4)."""
    start = time.perf_counter()
    floor = params.thinning_factor**params.max_thinnings  # no vertex gets thinner than this
    made_surface = surface is None
    if made_surface:
        surface = _pad_surface(mesh, params)
    nodes, labels0, tissue = surface.nodes, surface.labels0, surface.tissue
    patch, every_face, geometry = surface.patch, surface.every_face, surface.geometry
    inner, tri = surface.inner, surface.tri
    record = {"parameters": asdict(params), "rule": params.rule, **copy.deepcopy(surface.record)}
    history = copy.deepcopy(surface.history)
    tri_fit = tri.copy()
    for outer in range(params.failure_refine_rounds + 1):
        try:
            tri = tri_fit.copy()
            failed = []
            history["removed"] = []
            history.pop("removal_log", None)
            history["stage_fit"] = (inner.copy(), tri_fit.copy())
            raised = np.zeros(len(inner))
            attempts = np.zeros(len(inner), np.int64)
            scale = np.ones(len(inner))
            thinned = np.zeros(len(inner), np.int64)
            smoothing_used, built, extrusion = None, None, []
            for smoothing in params.normal_smoothing:
                trial = _assemble(mesh, inner, tri, params, geometry, smoothing, raised, scale)
                extrusion.append(
                    {"normal_smoothing": smoothing, "min_cell_volume_m3": trial["min_volume"]}
                )
                if trial["min_volume"] > 0:
                    built, smoothing_used = trial, smoothing
                    break
            if built is None:
                raise ValueError(
                    f"extrusion inverts cells for every normal smoothing tried: {extrusion}"
                )
            record["extrusion"] = extrusion
            rounds = []
            for round_ in range(params.trim_rounds + 1):
                full = (
                    np.vstack([nodes, built["points"]]),
                    np.vstack([mesh.cells, built["cells"]]),
                    np.concatenate([labels0, built["labels"]]),
                )
                samples = pad_checks.overlap_samples(*full, PAD_LABELS, heart=tissue)
                prism = built["source"][samples["cell"]]
                inside = samples["hit"] & (samples["depth"] > params.overlap_flag_depth_m)
                remove = inside & (
                    ~np.isin(samples["label"], EPICARDIAL_LABELS)
                    | (samples["depth"] > params.max_raise_m)
                )
                lift = inside & ~remove
                # a node lifted twice without success: the prisms on it go
                again = lift & (attempts[tri[prism]].max(1) >= 2)
                remove |= again
                lift &= ~again
                flags = np.zeros(
                    (len(tri), 5), bool
                )  # per prism: other label, deep, lift failed, shape, fold
                other = inside & ~np.isin(samples["label"], EPICARDIAL_LABELS)
                deep = (
                    inside
                    & np.isin(samples["label"], EPICARDIAL_LABELS)
                    & (samples["depth"] > params.max_raise_m)
                )
                flags[prism[other], 0] = True
                flags[prism[deep], 1] = True
                flags[prism[again], 2] = True
                ratio, lowest, _ = contract_module.element_quality(full[0], built["cells"])
                defective = built["source"][
                    (ratio < params.min_cell_ratio) | (lowest < params.min_cell_dihedral_deg)
                ]
                fold = _folded_prisms(built, full[0], len(nodes))
                flags[defective, 3] = True
                flags[fold, 4] = True
                problem = np.unique(np.concatenate([prism[remove], defective, fold]))
                # first thinner, then gone
                spent = thinned[tri[problem]].max(1) >= params.max_thinnings
                removed = problem[spent]
                history.setdefault("removal_log", []).append(
                    {
                        "round": round_,
                        "centroid": inner[tri[problem]].mean(1),
                        "flags": flags[problem],
                        "removed": spent,
                    }
                )
                thin = np.unique(tri[problem[~spent]])
                lifted = np.setdiff1d(np.unique(prism[lift]), problem)
                rounds.append(
                    {
                        "round": round_,
                        "samples_inside_heart": int(samples["hit"].sum()),
                        "deepest_mm": float(samples["depth"].max()) * 1e3,
                        "prisms_with_overlap_beyond_lift": len(np.unique(prism[remove])),
                        "prisms_poor_shape": len(np.unique(defective)),
                        "prisms_folded": len(fold),
                        "prisms_thinned": int(len(problem) - len(removed)),
                        "prisms_removed": len(removed),
                        "prisms_lifted": len(lifted),
                    }
                )
                if round_ == params.trim_rounds or not (len(problem) or len(lifted)):
                    break
                for k in np.flatnonzero(np.isin(prism, lifted) & lift):
                    ids = tri[prism[k]]
                    raised[ids] = np.maximum(
                        raised[ids],
                        min(samples["depth"][k] + params.raise_margin_m, params.max_raise_m),
                    )
                attempts[np.unique(tri[lifted])] += 1
                scale[thin] = np.maximum(scale[thin] * params.thinning_factor, floor)
                thinned[thin] += 1
                if params.taper_slope > 0:
                    scale = _taper(scale, inner, tri, params)
                if len(removed):
                    failed.append(tri[removed].copy())
                    history["removed"].append(inner[tri[removed]].mean(1))
                    tri = np.delete(tri, removed, axis=0)
                    tri = _drop_islands(inner, tri, params)
                built = _assemble(mesh, inner, tri, params, geometry, smoothing_used, raised, scale)
                if built["min_volume"] <= 0:
                    raise ValueError("lifting the inner face inverted a cell")
            record["trimming"] = rounds
            history["stage_trim"] = (inner.copy(), tri.copy())
            pruned = []
            for round_ in range(params.prune_rounds):
                far = far_triangles(
                    np.vstack([nodes, built["points"]]),
                    pruning_master(params.rule, every_face, patch),
                    built["inner_triangles"],
                    params.max_pair_gap_m,
                )
                pruned.append({"round": round_, "triangles_removed": len(far)})
                if not len(far):
                    break
                # built["inner_triangles"] is in the order of ``tri``: remove those prisms, rebuild
                failed.append(tri[far].copy())
                history["removed"].append(inner[tri[far]].mean(1))
                tri = np.delete(tri, far, axis=0)
                tri = _drop_islands(inner, tri, params)
                built = _assemble(mesh, inner, tri, params, geometry, smoothing_used, raised, scale)
                if built["min_volume"] <= 0:
                    raise ValueError("removing far prisms inverted a cell")
            record["gap_pruning"] = pruned
            guard = []
            # removing prisms moves the vertex normals around the hole: from the last round on
            # every round removes what it finds, until a round finds nothing
            for round_ in range(params.guard_rounds + (8 if params.guard_rounds else 0)):
                # pruning and island removal change the vertex normals around the holes: check again
                points = np.vstack([nodes, built["points"]])
                ratio, lowest, _ = contract_module.element_quality(points, built["cells"])
                defective = built["source"][
                    (ratio < params.min_cell_ratio) | (lowest < params.min_cell_dihedral_deg)
                ]
                fold = _folded_prisms(built, points, len(nodes))
                samples = pad_checks.overlap_samples(
                    points,
                    np.vstack([mesh.cells, built["cells"]]),
                    np.concatenate([labels0, built["labels"]]),
                    PAD_LABELS,
                    heart=tissue,
                )
                prism = built["source"][samples["cell"]]
                bad = (
                    samples["hit"]
                    & (samples["depth"] > params.overlap_flag_depth_m)
                    & (
                        ~np.isin(samples["label"], EPICARDIAL_LABELS)
                        | (samples["depth"] > params.max_raise_m)
                    )
                )
                problem = np.unique(np.concatenate([prism[bad], defective, fold]))
                weak, weak_nodes = (
                    weak_node_prisms(built, tri, len(nodes), params)
                    if params.min_node_triangles or params.min_node_volume
                    else (np.zeros(0, np.int64), 0)
                )
                rim = _thin_rim_prisms(tri, scale, params.rim_min_scale)
                weak = np.union1d(weak, rim)  # a thin rim: the prisms go, no thinning
                last = round_ >= params.guard_rounds - 1
                spent = (thinned[tri[problem]].max(1) >= params.max_thinnings) | last
                removed = problem[spent]
                problem = np.union1d(problem, weak)  # weak nodes: the prisms go, no thinning
                spent = np.isin(problem, weak) | np.isin(problem, removed)
                removed = problem[spent]
                guard.append(
                    {
                        "round": round_,
                        "problem_prisms": len(problem),
                        "weak_nodes": weak_nodes,
                        "thin_rim_prisms": len(rim),
                        "removed": len(removed),
                        "min_ratio": float(ratio.min()),
                        "min_dihedral_deg": float(lowest.min()),
                    }
                )
                if not len(problem):
                    break
                thin = np.unique(tri[problem[~spent]])
                scale[thin] = np.maximum(scale[thin] * params.thinning_factor, floor)
                thinned[thin] += 1
                if params.taper_slope > 0:
                    scale = _taper(scale, inner, tri, params)
                if len(removed):
                    failed.append(tri[np.setdiff1d(removed, weak)].copy())
                    history["removed"].append(inner[tri[removed]].mean(1))
                    tri = np.delete(tri, removed, axis=0)
                    tri = _drop_islands(inner, tri, params)
                built = _assemble(mesh, inner, tri, params, geometry, smoothing_used, raised, scale)
                if built["min_volume"] <= 0:
                    raise ValueError("the pad guard inverted a cell")
            if guard:
                record["guard"] = guard
            good = (
                inner.copy(),
                built,
                tri,
                raised,
                scale,
                smoothing_used,
                {k: record.get(k) for k in ("extrusion", "trimming", "gap_pruning", "guard")},
            )
        except ValueError as error:
            # a refined surface that cannot be extruded: keep the previous pad
            if outer == 0:
                raise
            record["failure_refine_aborted"] = {"round": outer, "error": str(error)[:300]}
            inner, built, tri, raised, scale, smoothing_used, kept = good
            record.update({k: v for k, v in kept.items() if v is not None})
            break
        if outer == params.failure_refine_rounds or not failed:
            break
        inner, tri_fit, info = refine_failed(
            nodes, patch, inner, tri_fit, np.vstack(failed), params
        )
        record.setdefault("failure_refine", []).append(info)
        if not info["split"]:
            break
    n0 = len(nodes)
    all_nodes = np.vstack([nodes, built["points"]])
    fixed = _fixed_pad_nodes(built["cells"], built["inner_triangles"], len(all_nodes))
    markers = np.zeros(len(all_nodes), np.int64)
    if mesh.markers is not None:
        markers[:n0] = np.asarray(mesh.markers)
    if mesh.vessel_end_nodes is not None:
        markers[np.asarray(mesh.vessel_end_nodes, dtype=np.int64)] = FIXED_MARKER
    markers[fixed] = FIXED_MARKER
    basis = np.vstack([np.asarray(mesh.basis), np.tile(np.eye(3), (len(built["cells"]), 1, 1))])
    result = contract_module.CandidateMesh(
        nodes=all_nodes,
        cells=np.vstack([mesh.cells, built["cells"]]),
        labels=np.concatenate([labels0, built["labels"]]),
        triangles=np.vstack([mesh.triangles, built["inner_triangles"]]),
        surface_ids=np.concatenate(
            [mesh.surface_ids, np.full(len(built["inner_triangles"]), PAD_FACE)]
        ),
        basis=basis,
        markers=markers,
        unloaded=None,
        inflated=None,
        source=mesh.source,
        vessel_end_nodes=mesh.vessel_end_nodes,
    )
    record["pad"] = {
        "cells": len(built["cells"]),
        "cells_by_label": {int(k): int((built["labels"] == k).sum()) for k in PAD_LABELS},
        "inner_triangles": len(built["inner_triangles"]),
        "volume_ml": float(built["volume"].sum() * 1e6),
        "nodes": len(built["points"]),
        "fixed_pad_nodes": len(fixed),
        "fixed_vessel_end_nodes": 0
        if mesh.vessel_end_nodes is None
        else len(mesh.vessel_end_nodes),
        "normal_smoothing_used": smoothing_used,
        "raised_nodes": int((raised > 0).sum()),
        "thinned_nodes": int((scale < 1).sum()),
        "max_raise_mm": float(raised.max()) * 1e3,
    }
    record["node_support"] = pad_checks.node_support(
        all_nodes, result.cells, result.labels, result.triangles, result.surface_ids, markers
    )
    record["node_support_failed"] = pad_checks.node_support_verdict(record["node_support"])
    # the seconds of a build of its own: a shared surface counts with the time it took to make
    record["seconds"] = time.perf_counter() - start + (0.0 if made_surface else surface.seconds)
    history["removed"] = np.vstack(history["removed"]) if history["removed"] else np.zeros((0, 3))
    history["thinned"] = inner[scale < 1]
    history["lifted"] = inner[raised > 0]
    return PadResult(result, record, history)


def _thin_rim_prisms(triangles, scale, minimum):
    """Prisms with a vertex on the rim of the inner face (a boundary edge) thinner than ``minimum``
    of the design thickness: a thin prism at a rim hangs with few cells and little mass at the
    edge of a hole (a sulcus left without pad), where the contact force acts."""
    if minimum <= 0 or not len(triangles):
        return np.zeros(0, np.int64)
    edges = np.sort(
        np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]), axis=1
    )
    unique, count = np.unique(edges, axis=0, return_counts=True)
    rim = np.zeros(len(scale), bool)
    rim[unique[count == 1].ravel()] = True
    return np.flatnonzero((rim[triangles] & (scale[triangles] < minimum)).any(1))


def _folded_prisms(built, points, n0):
    """Triangles whose extrusion points against their own winding (normal . offset <= 0.3)."""
    k = built["inner_count"]
    base, outer = points[n0 : n0 + k], points[n0 + k :]
    tri = built["inner_triangles"] - n0
    normal = pad_checks.triangle_normals(base, tri)[0]
    offset = (outer - base)[tri].mean(1)
    offset /= np.maximum(np.linalg.norm(offset, axis=1, keepdims=True), 1e-300)
    return np.flatnonzero((normal * offset).sum(1) <= 0.3)


def _edge_lengths(points, triangles):
    e = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
    return np.linalg.norm(points[e[:, 0]] - points[e[:, 1]], axis=1)
