"""Mesh-quality audit of a prepared case (and optionally a recorded coupled run).

Reports, without changing any input:

* mechanics T4 quality of the reference element shapes (recovered from the
  prepared shape-function gradients, i.e. exactly what the solver integrates):
  minimum/maximum dihedral angle, edge ratio, radius ratio ``3 r_in / R_circ``,
  mean-ratio volume quality ``6 sqrt(2) V / l_rms^3`` (1 for a regular tet) and
  inverted/degenerate counts, by material and for the septal filler;
* the deformation Jacobian ``det F`` and deformed-element quality of every
  saved step of a run's beat record;
* atrial wall thickness in element layers: unweighted node-graph hops from each
  atrial cavity node to the nearest node of any other boundary surface, through
  atrial (RA/LA wall and filler) elements, split into septal and free-wall nodes;
* EP <-> mechanics mapping gaps (unmapped, ambiguous, unknown material,
  extrapolated reverse weights), by region;
* triangle quality and topology of valve meshes: reduced passive valves
  (``prepared/valves/*.npz``), the shell-bench templates of every preset and
  recorded shell frames (edge ratio, angles, coincident vertices within a leaflet,
  non-manifold and boundary edges, orientation, chord sanity);
* manifoldness/orientation of the coarse-flow surface.

usage: python -m cardioforger.diagnostics.mesh_quality PREPARED
       [--run RUN_DIR] [--frame-stride N] [--shell-presets v1 v2 v3] [--output JSON]
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

TET_EDGES = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
# Dihedral angle at edge (i, j) is between the faces opposite the other two vertices.
TET_EDGE_OPPOSITE = ((2, 3), (1, 3), (1, 2), (0, 3), (0, 2), (0, 1))
RA_WALL, LA_WALL = 32, 33
RA_CAVITY, LA_CAVITY = 132, 133
SLIVER_DIHEDRAL_DEG = 10.0
FLAT_DIHEDRAL_DEG = 165.0
POOR_MEAN_RATIO = 0.1


def _percentiles(values, q=(0, 1, 5, 50, 95, 99, 100)):
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return None
    return {f"p{p}": float(v) for p, v in zip(q, np.percentile(values, q), strict=True)}


def _round(value, digits=6):
    if isinstance(value, dict):
        return {k: _round(v, digits) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_round(v, digits) for v in value]
    if isinstance(value, float | np.floating):
        return float(f"{float(value):.{digits}g}") if math.isfinite(value) else float(value)
    if isinstance(value, np.integer):
        return int(value)
    return value


# --------------------------------------------------------------------------- tets
def signed_tet_volumes(x, cells):
    """Signed volumes (C,) of T4 cells by the triple product of the edges from vertex 0."""
    v = x[cells]
    return (
        np.einsum("ij,ij->i", np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), v[:, 3] - v[:, 0]) / 6
    )


def shape_gradients(x, cells):
    """Signed volume and linear shape-function gradients (C, 4, 3) of T4 cells."""
    p = x[cells]
    e = p[:, 1:] - p[:, :1]  # (C, 3, 3) rows are edge vectors from vertex 0
    det = np.linalg.det(e)
    volume = det / 6.0
    grad = np.zeros((len(cells), 4, 3))
    ok = np.abs(det) > 0
    inv = np.zeros_like(e)
    inv[ok] = np.linalg.inv(e[ok])  # columns: gradients of N1..N3
    grad[:, 1:] = np.swapaxes(inv, 1, 2)
    grad[:, 0] = -grad[:, 1:].sum(1)
    return volume, grad


def reference_from_gradient(gradient, volume=None):
    """Reference vertex positions (C, 4, 3), vertex 0 at the origin, from prepared gradients.

    ``grad N_a . (X_b - X_0) = delta_ab`` for a, b in 1..3, so the edge matrix is
    the inverse of the stacked gradients. A cell whose own reference shape differs
    from the nodal coordinates is therefore audited in the shape the solver uses.
    """
    g = gradient[:, 1:]  # (C, 3, 3) rows grad N1..N3
    edges = np.swapaxes(np.linalg.inv(g), 1, 2)  # rows X1-X0, X2-X0, X3-X0
    ref = np.zeros((len(gradient), 4, 3))
    ref[:, 1:] = edges
    if volume is not None:
        sign = np.sign(np.linalg.det(edges))
        if np.any(sign * np.sign(volume) < 0):
            raise ValueError("Prepared volume and gradient orientation disagree")
    return ref


def _tet_geometry(points):
    """Common geometry for the complete audit and the repair objective."""
    e = points[:, 1:] - points[:, :1]
    volume = np.linalg.det(e) / 6.0
    # Edge order 01, 02, 03, 12, 13, 23. Each column pair below spans
    # the face opposite vertex 0, 1, 2 or 3 in that order.
    edges = np.concatenate(
        (e, points[:, 2:] - points[:, 1:2], points[:, 3:] - points[:, 2:3]), axis=1
    )
    length = np.linalg.norm(edges, axis=-1)
    normals = np.cross(edges[:, (3, 1, 0, 0)], edges[:, (4, 2, 2, 1)])
    area_vec = 0.5 * normals
    area = np.linalg.norm(area_vec, axis=-1)
    unit = area_vec / np.maximum(area, 1e-300)[..., None]
    outward = np.einsum("ijk,ijk->ij", unit, points[:, (1, 0, 0, 0)] - points) >= 0
    unit *= np.where(outward, 1.0, -1.0)[..., None]
    dots = np.stack(
        [np.einsum("ij,ij->i", unit[:, i], unit[:, j]) for i, j in TET_EDGE_OPPOSITE], 1
    )
    dihedral = np.pi - np.arccos(np.clip(dots, -1, 1))
    l_rms = np.sqrt((length**2).mean(1))
    ratio = 6 * math.sqrt(2) * volume / np.maximum(l_rms**3, 1e-300)
    return e, volume, length, area, dihedral, ratio, normals[:, 3].copy()


def repair_measures(points):
    """Triple-product volume, mean ratio and minimum dihedral, in the guard's arithmetic.

    The ratio uses a determinant. The mass and inversion terms need the independent
    triple product of signed_tet_volumes. Neither needs radii or edge ratios.
    """
    e, _, _, _, dihedral, ratio, cross = _tet_geometry(points)
    volume = np.einsum("ij,ij->i", cross, e[:, 2]) / 6
    return volume, ratio, np.degrees(dihedral.min(1))


def tet_quality(points):
    """Quality measures of tetrahedra given as corner positions (C, 4, 3)."""
    e, volume, length, area, dihedral, ratio, cross = _tet_geometry(points)
    abs_volume = np.abs(volume)
    inradius = 3 * abs_volume / np.maximum(area.sum(1), 1e-300)
    a, b, c = e[:, 0], e[:, 1], e[:, 2]
    num = (
        (a * a).sum(1)[:, None] * np.cross(b, c)
        + (b * b).sum(1)[:, None] * np.cross(c, a)
        + (c * c).sum(1)[:, None] * cross
    )
    circumradius = np.linalg.norm(num, axis=1) / np.maximum(12 * abs_volume, 1e-300)
    return {
        "volume": volume,
        "min_dihedral_deg": np.degrees(dihedral.min(1)),
        "max_dihedral_deg": np.degrees(dihedral.max(1)),
        "edge_ratio": length.max(1) / np.maximum(length.min(1), 1e-300),
        "radius_ratio": 3 * inradius / np.maximum(circumradius, 1e-300),
        "mean_ratio": ratio,
        "min_edge_m": length.min(1),
        "max_edge_m": length.max(1),
    }


def _tet_summary(quality, select=None):
    sel = slice(None) if select is None else select
    q = {k: v[sel] for k, v in quality.items()}
    n = len(q["volume"])
    if n == 0:
        return {"cells": 0}
    return {
        "cells": n,
        "inverted": int((q["volume"] <= 0).sum()),
        "slivers_min_dihedral_lt_10deg": int((q["min_dihedral_deg"] < SLIVER_DIHEDRAL_DEG).sum()),
        "flat_max_dihedral_gt_165deg": int((q["max_dihedral_deg"] > FLAT_DIHEDRAL_DEG).sum()),
        "poor_mean_ratio_lt_0.1": int((q["mean_ratio"] < POOR_MEAN_RATIO).sum()),
        "min_dihedral_deg": _percentiles(q["min_dihedral_deg"], (0, 1, 5, 50)),
        "max_dihedral_deg": _percentiles(q["max_dihedral_deg"], (50, 95, 99, 100)),
        "edge_ratio": _percentiles(q["edge_ratio"], (50, 95, 99, 100)),
        "radius_ratio": _percentiles(q["radius_ratio"], (0, 1, 5, 50)),
        "mean_ratio": _percentiles(q["mean_ratio"], (0, 1, 5, 50)),
        "edge_mm": _percentiles(1e3 * np.r_[q["min_edge_m"], q["max_edge_m"]], (0, 5, 50, 95)),
    }


def _groups(materials, filler):
    groups = {"all": None, "septal_filler": filler}
    for m in np.unique(materials):
        groups[f"material_{int(m)}"] = materials == m
    return groups


def deformation_jacobian(position, cells, gradient):
    """``det F`` with ``F = sum_a x_a (grad N_a)^T`` on the prepared reference gradients."""
    F = np.einsum("cai,caj->cij", position[cells], gradient)
    return np.linalg.det(F)


# --------------------------------------------------------------------------- wall layers
def _boundary_faces(cells):
    faces = np.concatenate([cells[:, f] for f in ((1, 2, 3), (0, 2, 3), (0, 1, 3), (0, 1, 2))])
    key = np.sort(faces, 1)
    _, index, counts = np.unique(key, axis=0, return_index=True, return_counts=True)
    return faces[index[counts == 1]]


def wall_layers(nodes, cells, materials, triangles, surface_ids, wall=(RA_WALL, LA_WALL)):
    """Through-wall element layers of the atrial myocardium at its cavity nodes."""
    atrial = np.isin(materials, wall)
    sub = cells[atrial]
    n = len(nodes)
    i = np.concatenate([sub[:, a] for a, _ in TET_EDGES])
    j = np.concatenate([sub[:, b] for _, b in TET_EDGES])
    graph = sparse.coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n)).tocsr()
    graph = graph + graph.T
    region_nodes = np.unique(sub)
    # Boundary of the atrial sub-mesh: cavity surfaces plus every other exterior/interface face.
    boundary = _boundary_faces(sub)
    cavity = {}
    for label in (RA_CAVITY, LA_CAVITY):
        tri = triangles[surface_ids == label]
        cavity[label] = np.unique(tri)
    cavity_keys = {
        label: {tuple(t) for t in np.sort(triangles[surface_ids == label], 1)}
        for label in (RA_CAVITY, LA_CAVITY)
    }
    sorted_boundary = np.sort(boundary, 1)
    on_cavity = np.array(
        [
            tuple(t) in cavity_keys[RA_CAVITY] or tuple(t) in cavity_keys[LA_CAVITY]
            for t in sorted_boundary
        ]
    )
    other_nodes = np.unique(boundary[~on_cavity])
    report = {"atrial_cells": int(atrial.sum()), "atrial_nodes": len(region_nodes)}
    # all-boundary cells: every vertex on the atrial sub-mesh boundary
    boundary_nodes = np.zeros(n, bool)
    boundary_nodes[np.unique(boundary)] = True
    report["cells_with_all_vertices_on_boundary"] = int(boundary_nodes[sub].all(1).sum())
    tree_other = {}
    for label, own in cavity.items():
        own = np.intersect1d(own, region_nodes)
        opposite_label = LA_CAVITY if label == RA_CAVITY else RA_CAVITY
        targets = np.union1d(other_nodes, np.intersect1d(cavity[opposite_label], region_nodes))
        hops = dijkstra(graph, indices=targets, unweighted=True, min_only=True)[own]
        # Septal: nearest Euclidean other-side node lies on the opposite cavity.
        tree = tree_other.setdefault(label, cKDTree(nodes[targets]))
        distance, nearest = tree.query(nodes[own])
        septal = np.isin(targets[nearest], cavity[opposite_label])
        for name, select in (("septal", septal), ("free_wall", ~septal)):
            h = hops[select]
            h = h[np.isfinite(h)]
            counts = {str(k): int((h == k).sum()) for k in range(0, 3)} | {
                "3+": int((h >= 3).sum())
            }
            report[f"cavity_{label}_{name}"] = {
                "nodes": int(select.sum()),
                "hops_to_other_surface": counts,
                "fraction_single_element_or_less": float((h <= 1).mean()) if len(h) else None,
                "euclidean_thickness_mm": _percentiles(1e3 * distance[select], (5, 50, 95)),
            }
    return report


# --------------------------------------------------------------------------- mapping
def mapping_gaps(mapping, materials, filler, ep_count=None):
    coupled = mapping["coupled"]
    report = {}
    for name, select in (("all", np.ones(len(coupled), bool)), ("septal_filler", filler)):
        c = coupled & select
        entry = {
            "cells": int(select.sum()),
            "coupled": int(c.sum()),
            "coupled_not_forward_mapped": int((c & ~mapping["forward_mapped"]).sum()),
            "forward_ambiguous": int((select & mapping["forward_ambiguous"]).sum()),
            "forward_unknown_material": int((select & mapping["forward_unknown_material"]).sum()),
            "uncoupled_materials": sorted(int(m) for m in np.unique(materials[select & ~coupled])),
        }
        w = mapping["weights"][c]
        if len(w):
            entry["forward_min_weight"] = float(w.min())
            entry["forward_cells_with_negative_weight_lt_-1e-6"] = int((w.min(1) < -1e-6).sum())
        report[name] = entry
    reverse_elements = mapping["reverse_elements"]
    reverse_weights = mapping["reverse_weights"]
    report["reverse"] = {
        "nodes": len(reverse_elements),
        "unmapped": int((~mapping["reverse_mapped"]).sum()),
        "extrapolated_lt_-1e-9": int((reverse_weights.min(1) < -1e-9).sum()),
        "max_extrapolation": float(max(0.0, -reverse_weights.min())),
    }
    in_filler = filler[np.clip(reverse_elements, 0, len(filler) - 1)] & (reverse_elements >= 0)
    report["reverse"]["nodes_owned_by_filler"] = int(in_filler.sum())
    if in_filler.any():
        report["reverse"]["filler_max_extrapolation"] = float(
            max(0.0, -reverse_weights[in_filler].min())
        )
    # EP nodes owned by uncoupled mechanics cells receive no deformation of their own tissue.
    owner_coupled = coupled[np.clip(reverse_elements, 0, len(coupled) - 1)]
    report["reverse"]["nodes_owned_by_uncoupled_cells"] = int((~owner_coupled).sum())
    return report


# --------------------------------------------------------------------------- triangles
def _triangle_measures(v, tri):
    a, b, c = (v[tri[:, k]] for k in range(3))
    edges = np.stack([b - a, c - b, a - c], 1)
    length = np.linalg.norm(edges, axis=-1)
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    angles = []
    for k in range(3):
        u, w = -edges[:, (k + 2) % 3], edges[:, k]
        cos = np.einsum("ij,ij->i", u, w) / np.maximum(
            np.linalg.norm(u, axis=1) * np.linalg.norm(w, axis=1), 1e-300
        )
        angles.append(np.degrees(np.arccos(np.clip(cos, -1, 1))))
    angles = np.stack(angles, 1)
    return length, area, angles


def edge_topology(tri):
    """Undirected edge use counts and directed-orientation consistency of a triangle set."""
    directed = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    key = np.sort(directed, 1)
    uniq, inverse, counts = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.ravel()
    forward = directed[:, 0] < directed[:, 1]
    fwd = np.bincount(inverse, weights=forward, minlength=len(uniq))
    interior = counts == 2
    inconsistent = interior & (fwd != 1)
    return {
        "edges": len(uniq),
        "boundary_edges": int((counts == 1).sum()),
        "nonmanifold_edges": int((counts > 2).sum()),
        "orientation_inconsistent_edges": int(inconsistent.sum()),
        "boundary_vertices": np.unique(uniq[counts == 1]),
    }


def coincident_pairs(v, tol):
    tree = cKDTree(v)
    return np.array(sorted(tree.query_pairs(tol)), dtype=np.int64).reshape(-1, 2)


def _segment_triangle_hits(p, q, v, tri):
    """Proper crossings of segment pq with triangles (Moller-Trumbore, open interval)."""
    a, b, c = (v[tri[:, k]] for k in range(3))
    d = q - p
    e1, e2 = b - a, c - a
    h = np.cross(d[None], e2)
    det = np.einsum("ij,ij->i", e1, h)
    ok = np.abs(det) > 1e-30
    inv = np.where(ok, 1 / np.where(ok, det, 1), 0)
    s = p[None] - a
    u = inv * np.einsum("ij,ij->i", s, h)
    qv = np.cross(s, e1)
    w = inv * (qv @ d)
    t = inv * np.einsum("ij,ij->i", e2, qv)
    eps = 1e-9
    return ok & (u > eps) & (w > eps) & (u + w < 1 - eps) & (t > eps) & (t < 1 - eps)


def shell_quality(
    vertices, triangles, leaflets, *, fixed=None, chords=None, chord_anchors=None, tol=1e-9
):
    """Quality/topology report of one valve triangle mesh (all leaflets)."""
    v, tri, leaflets = np.asarray(vertices, float), np.asarray(triangles), np.asarray(leaflets)
    length, area, angles = _triangle_measures(v, tri)
    used = np.zeros(len(v), bool)
    used[tri.ravel()] = True
    report = {
        "vertices": len(v),
        "triangles": len(tri),
        "unused_vertices": int((~used).sum()),
        "degenerate_triangles_area_lt_1e-12": int((area < 1e-12).sum()),
        "edge_mm": _percentiles(1e3 * length.ravel(), (0, 5, 50, 95, 100)),
        "edge_spread_p95_over_p5": float(np.percentile(length, 95) / np.percentile(length, 5)),
        "triangle_edge_ratio": _percentiles(length.max(1) / length.min(1), (50, 95, 100)),
        "min_angle_deg": _percentiles(angles.min(1), (0, 1, 5, 50)),
        "max_angle_deg": _percentiles(angles.max(1), (50, 95, 100)),
        "triangles_min_angle_lt_10deg": int((angles.min(1) < 10).sum()),
        "triangles_max_angle_gt_150deg": int((angles.max(1) > 150).sum()),
    }
    vertex_leaflet = np.full(len(v), -1)
    vertex_leaflet[tri.ravel()] = np.repeat(leaflets, 3)
    pairs = coincident_pairs(v, tol)
    same = (
        vertex_leaflet[pairs[:, 0]] == vertex_leaflet[pairs[:, 1]]
        if len(pairs)
        else np.zeros(0, bool)
    )
    report["coincident_vertex_pairs_same_leaflet"] = int(same.sum())
    report["coincident_vertex_pairs_across_leaflets"] = int((~same).sum())
    per = {}
    free_boundary_total = 0
    for leaflet in np.unique(leaflets):
        t = tri[leaflets == leaflet]
        topo = edge_topology(t)
        bverts = topo.pop("boundary_vertices")
        if fixed is not None:
            free_b = int((~np.asarray(fixed)[bverts]).sum())
            topo["free_boundary_vertices"] = free_b
            free_boundary_total += free_b
        topo["boundary_vertices"] = len(bverts)
        # Connected components through shared vertices.
        n = len(v)
        i = np.r_[t[:, 0], t[:, 1], t[:, 2]]
        j = np.r_[t[:, 1], t[:, 2], t[:, 0]]
        g = sparse.coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n))
        _, labels = sparse.csgraph.connected_components(g, directed=False)
        topo["components"] = len(np.unique(labels[np.unique(t)]))
        per[str(int(leaflet))] = topo
    report["leaflets"] = per
    report["boundary_edges"] = sum(p["boundary_edges"] for p in per.values())
    report["nonmanifold_edges"] = sum(p["nonmanifold_edges"] for p in per.values())
    report["orientation_inconsistent_edges"] = sum(
        p["orientation_inconsistent_edges"] for p in per.values()
    )
    if fixed is not None:
        report["fixed_vertices"] = int(np.asarray(fixed).sum())
        report["free_boundary_vertices"] = free_boundary_total
    if chords is not None and len(chords):
        chords = np.asarray(chords)
        report["chords"] = _chord_sanity(v, tri, chords, chord_anchors, fixed)
    return report


def _chord_sanity(v, tri, chords, anchors, fixed):
    """Chord endpoint validity and reference crossings through leaflet triangles."""
    out = {"count": len(chords)}
    if anchors is not None:
        anchors = np.asarray(anchors, float).reshape(-1, 3)
        p_all = v[chords[:, 0]]
        q_all = anchors if len(anchors) == len(chords) else anchors[chords[:, 1]]
    else:
        p_all, q_all = v[chords[:, 0]], v[chords[:, 1]]
    lengths = np.linalg.norm(q_all - p_all, axis=1)
    out["length_mm"] = _percentiles(1e3 * lengths, (0, 50, 100))
    out["zero_length"] = int((lengths < 1e-9).sum())
    if fixed is not None:
        out["attached_to_fixed_vertex"] = int(np.asarray(fixed)[chords[:, 0]].sum())
    crossings = 0
    for k, (p, q) in enumerate(zip(p_all, q_all, strict=True)):
        ends = {int(chords[k, 0])} | ({int(chords[k, 1])} if anchors is None else set())
        keep = ~np.isin(tri, list(ends)).any(1)
        crossings += int(_segment_triangle_hits(p, q, v, tri[keep]).sum())
    out["reference_crossings"] = crossings
    return out


def _proper_triangle_crossings(corner, block):
    eps = 1e-9
    found = np.zeros(len(block), bool)
    for first, second in ((0, 1), (1, 0)):
        a, b, c = (corner[block[:, second], k] for k in range(3))
        e1, e2 = b - a, c - a
        for i, j in ((0, 1), (1, 2), (2, 0)):
            p, q = corner[block[:, first], i], corner[block[:, first], j]
            d = q - p
            h = np.cross(d, e2)
            det = np.einsum("ij,ij->i", e1, h)
            ok = np.abs(det) > 1e-30
            inv = np.where(ok, 1 / np.where(ok, det, 1), 0)
            s = p - a
            u = inv * np.einsum("ij,ij->i", s, h)
            qv = np.cross(s, e1)
            w = inv * np.einsum("ij,ij->i", d, qv)
            t = inv * np.einsum("ij,ij->i", e2, qv)
            found |= ok & (u > eps) & (w > eps) & (u + w < 1 - eps) & (t > eps) & (t < 1 - eps)
    return found


def surface_self_intersections(vertices, triangles, *, chunk=200_000):
    """Pairs of non-adjacent triangles of one surface that properly cross (edge through face).

    Query bounded centroid neighborhoods and reject pairs outside the sum of
    their circumradii or sharing a vertex. Returns (pairs (k, 2), report dict).
    """
    if chunk < 1:
        raise ValueError("chunk must be positive")

    v, tri = np.asarray(vertices, float), np.asarray(triangles)
    corner = v[tri]
    centre = corner.mean(1)
    reach = np.linalg.norm(corner - centre[:, None], axis=-1).max(1)
    tree = cKDTree(centre)
    max_reach = reach.max()
    radii = np.minimum(np.nextafter(reach + max_reach, np.inf), 2 * max_reach)
    counts = tree.query_ball_point(centre, radii, return_length=True)
    offsets = np.r_[0, np.cumsum(counts)]

    crossings = []
    candidate_pairs = 0
    start = 0
    while start < len(tri):
        stop = np.searchsorted(offsets, offsets[start] + chunk, side="right") - 1
        # A single neighborhood may exceed the budget, but uses only O(n) storage.
        stop = max(start + 1, stop)
        nearby = tree.query_ball_point(centre[start:stop], radii[start:stop], return_sorted=True)
        first = np.repeat(np.arange(start, stop), counts[start:stop])
        second = np.concatenate(nearby).astype(np.int64, copy=False)
        forward = first < second
        pairs = np.column_stack((first[forward], second[forward]))
        for block_start in range(0, len(pairs), chunk):
            block = pairs[block_start : block_start + chunk]
            i, j = block.T
            close = np.linalg.norm(centre[i] - centre[j], axis=1) <= reach[i] + reach[j]
            block = block[close]
            shared = (tri[block[:, 0], :, None] == tri[block[:, 1], None, :]).any((1, 2))
            block = block[~shared]
            candidate_pairs += len(block)
            hits = block[_proper_triangle_crossings(corner, block)]
            if len(hits):
                crossings.append(hits)
        start = stop

    crossing = np.concatenate(crossings) if crossings else np.empty((0, 2), dtype=np.int64)
    return crossing, {
        "candidate_pairs": candidate_pairs,
        "crossing_pairs": len(crossing),
        "triangles_involved": len(np.unique(crossing)),
    }


def surface_quality(vertices, triangles, groups):
    """Manifoldness, orientation and closure of a triangle surface, per group."""
    v, tri = np.asarray(vertices, float), np.asarray(triangles)
    length, area, angles = _triangle_measures(v, tri)
    report = {
        "triangles": len(tri),
        "degenerate_area_lt_1e-12": int((area < 1e-12).sum()),
        "duplicate_triangles": len(tri) - len(np.unique(np.sort(tri, 1), axis=0)),
        "min_angle_deg": _percentiles(angles.min(1), (0, 1, 5, 50)),
        "triangles_min_angle_lt_10deg": int((angles.min(1) < 10).sum()),
        "edge_mm": _percentiles(1e3 * length.ravel(), (0, 5, 50, 95, 100)),
        "coincident_vertex_pairs": len(coincident_pairs(v[np.unique(tri)], 1e-9)),
    }
    for g in np.unique(groups):
        t = tri[groups == g]
        topo = edge_topology(t)
        topo.pop("boundary_vertices")
        vids = np.unique(t)
        topo["euler_characteristic"] = int(len(vids) - topo["edges"] + len(t))
        a, b, c = (v[t[:, k]] for k in range(3))
        topo["signed_volume_ml"] = float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6 * 1e6)
        report[f"group_{int(g)}"] = topo
    return report


# --------------------------------------------------------------------------- frames
def open_run(run):
    """The beat record of ``run`` (or of its ``run`` subdirectory)."""
    from cardioforger.core.beat_record import BeatRecord

    run = Path(run)
    return BeatRecord.open(run if run.is_dir() and not (run / "run").is_dir() else run / "run")


def audit_frames(record, stride, cells, gradient, materials, filler, passive=None):
    """Per-step deformed-element extremes and reduced passive-valve triangle extremes."""
    rows = []
    worst = {"J": math.inf}
    worst_cells = np.zeros(len(cells), np.int64)
    for index in range(0, len(record), stride):
        frame = record.frame(index)
        x, time_s = frame.position, frame.time_s
        topology = record.static.reduced_valves
        valves = {
            name: (
                frame.reduced_valves[f"valve_{name}_position_m"],
                topology[f"valve_{name}_triangles"],
            )
            for name in ("mitral", "tricuspid", "aortic")
            if f"valve_{name}_position_m" in frame.reduced_valves
            and f"valve_{name}_triangles" in topology
        }
        J = deformation_jacobian(x, cells, gradient)
        q = tet_quality(x[cells])
        k = int(np.argmin(J))
        row = {
            "time_s": time_s,
            "min_J": float(J[k]),
            "min_J_cell": k,
            "min_J_material": int(materials[k]),
            "min_J_in_filler": bool(filler[k]),
            "inverted": int((J <= 0).sum()),
            "J_lt_0.5": int((J < 0.5).sum()),
            "max_J": float(J.max()),
            "deformed_min_dihedral_deg": float(q["min_dihedral_deg"].min()),
            "deformed_slivers_lt_10deg": int((q["min_dihedral_deg"] < SLIVER_DIHEDRAL_DEG).sum()),
            "filler_min_J": float(J[filler].min()) if filler.any() else None,
        }
        worst_cells[np.argsort(J)[:20]] += 1
        for name, (vx, vt) in valves.items():
            _, area, angles = _triangle_measures(vx, vt)
            row[f"{name}_min_area_mm2"] = float(1e6 * area.min())
            row[f"{name}_min_angle_deg"] = float(angles.min())
        rows.append(row)
        if row["min_J"] < worst["J"]:
            worst = {"J": row["min_J"], "time_s": time_s, "cell": k}
    if not rows:
        return {"frames": 0}
    summary = {
        "frames": len(rows),
        "time_s_range": [rows[0]["time_s"], rows[-1]["time_s"]],
        "min_J": worst,
        "frames_with_inversion": sum(r["inverted"] > 0 for r in rows),
        "max_inverted_in_a_frame": max(r["inverted"] for r in rows),
        "max_cells_J_lt_0.5_in_a_frame": max(r["J_lt_0.5"] for r in rows),
        "max_J": max(r["max_J"] for r in rows),
        "deformed_min_dihedral_deg": min(r["deformed_min_dihedral_deg"] for r in rows),
        "max_deformed_slivers_lt_10deg": max(r["deformed_slivers_lt_10deg"] for r in rows),
        "filler_min_J": min(
            (r["filler_min_J"] for r in rows if r["filler_min_J"] is not None), default=None
        ),
    }
    recurrent = np.argsort(-worst_cells)[:10]
    summary["recurrent_worst_cells"] = [
        {
            "cell": int(c),
            "frames_in_worst20": int(worst_cells[c]),
            "material": int(materials[c]),
            "filler": bool(filler[c]),
        }
        for c in recurrent
        if worst_cells[c] > 0
    ]
    for name in ("mitral", "tricuspid", "aortic"):
        key = f"{name}_min_area_mm2"
        if key in rows[0]:
            summary[f"passive_{name}_min_area_mm2"] = min(r[key] for r in rows)
            summary[f"passive_{name}_min_angle_deg"] = min(r[f"{name}_min_angle_deg"] for r in rows)
    return summary


def audit_shell_frames(record, stride=1):
    """Recorded world shell poses of a beat record against the first valid pose."""
    out = {}
    for name, shell in record.static.shells.items():
        tri, leaf = shell.triangles, shell.leaflet
        frames = []
        for index in range(0, len(record), stride):
            vertices = getattr(record.frame(index), f"shell_{name}_position_m")
            if vertices is not None:
                frames.append(np.asarray(vertices, dtype=np.float64))
        if not frames:
            continue
        ref = frames[0]
        a, b, c = (ref[tri[:, k]] for k in range(3))
        n0 = np.cross(b - a, c - a)
        min_angle, flipped, min_area = [], [], []
        for x in frames:
            _, area, angles = _triangle_measures(x, tri)
            a, b, c = (x[tri[:, k]] for k in range(3))
            n = np.cross(b - a, c - a)
            # Triangles whose normal turned more than 120 deg from the start: local folds.
            cos = np.einsum("ij,ij->i", n, n0) / np.maximum(
                np.linalg.norm(n, axis=1) * np.linalg.norm(n0, axis=1), 1e-300
            )
            flipped.append(int((cos < -0.5).sum()))
            min_angle.append(float(angles.min()))
            min_area.append(float(area.min()))
        out[name] = {
            "frames": len(frames),
            "start": shell_quality(ref, tri, leaf),
            "min_angle_deg_over_run": min(min_angle),
            "min_area_mm2_over_run": 1e6 * min(min_area),
            "max_triangles_normal_reversed_vs_start": max(flipped),
            "frames_with_reversed_triangles": sum(f > 0 for f in flipped),
        }
    return out


# --------------------------------------------------------------------------- EP mesh
def ep_quality(prepared, filler_children=0, chunk=1_000_000):
    """Fine EP tetrahedra quality and non-M-matrix (positive off-diagonal) stiffness entries.

    Positive off-diagonal entries of the diffusion stiffness come from obtuse
    dihedral angles; they break the discrete maximum principle locally.
    """
    prepared = Path(prepared)
    points = np.load(prepared / "electrical/points.npy").astype(np.float64)
    cells = np.load(prepared / "feedback/cells.npy", mmap_mode="r")
    n = len(cells)
    new = np.zeros(n, bool)
    if filler_children:
        new[n - filler_children :] = True
    acc = {"all": [], "septal_filler_children": []}
    for start in range(0, n, chunk):
        stop = min(n, start + chunk)
        c = np.asarray(cells[start:stop], dtype=np.int64)
        q = tet_quality(points[c])
        keep = (
            "volume",
            "min_dihedral_deg",
            "max_dihedral_deg",
            "mean_ratio",
            "min_edge_m",
            "max_edge_m",
            "edge_ratio",
            "radius_ratio",
        )
        q = {k: q[k] for k in keep}
        acc["all"].append(q)
        sel = new[start:stop]
        if sel.any():
            acc["septal_filler_children"].append({k: v[sel] for k, v in q.items()})
    report = {}
    for name, parts in acc.items():
        if parts:
            merged = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
            report[name] = _tet_summary(merged)
            report[name].pop("edge_mm", None)
            report[name]["edge_mm_units_note"] = "EP points are millimetres; edge_m fields are mm"
    with np.load(prepared / "electrical/stiffness.npz") as z:
        k = sparse.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"]))
    coo = k.tocoo()
    off = coo.row != coo.col
    diag = np.abs(k.diagonal())
    positive = off & (coo.data > 0)
    ratio = coo.data[positive] / np.maximum(diag[coo.row[positive]], 1e-300)
    filler_nodes = np.zeros(len(points), bool)
    if filler_children:
        filler_nodes[np.unique(np.asarray(cells[n - filler_children :]))] = True
    report["stiffness"] = {
        "offdiagonal_entries": int(off.sum()),
        "positive_offdiagonal": int(positive.sum()),
        "positive_offdiagonal_rel_to_diag": _percentiles(ratio, (50, 99, 100)),
        "positive_offdiagonal_in_filler_rows": int(positive[filler_nodes[coo.row]].sum())
        if filler_children
        else 0,
        "rows_with_positive_row_sum_gt_1e-9_rel": int(
            (np.abs(np.asarray(k.sum(1)).ravel()) > 1e-9 * np.maximum(diag, 1e-300)).sum()
        ),
    }
    return report


# --------------------------------------------------------------------------- drivers
def _filler_mask(prepared, ncells):
    filler = np.zeros(ncells, bool)
    record = Path(prepared).parent / "septum-remodel.json"
    if record.is_file():
        count = int(json.loads(record.read_text())["filler"]["filler_cells"])
        filler[ncells - count :] = True
    return filler


def audit_passive_valves(valves_dir):
    out = {}
    for path in sorted(Path(valves_dir).glob("*.npz")):
        with np.load(path) as d:
            fixed = np.zeros(len(d["vertices_m"]), bool)
            fixed[d["annulus_vertex_ids"]] = True
            if "root_vertex_ids" in d:
                fixed[d["root_vertex_ids"]] = True
            out[path.stem] = shell_quality(
                d["vertices_m"],
                d["triangles"],
                d["triangle_leaflet_ids"],
                fixed=fixed,
                chords=d["chord_edges"] if len(d["chord_edges"]) else None,
            )
    return out


def audit_shell_templates(presets=("v1", "v2", "v3"), **template_overrides):
    """Shell-bench templates (the meshes the ``--shell-valves`` side model integrates)."""
    from cardioforger.components import shell_bench

    out = {}
    for preset in presets:
        for valve in ("aortic", "mitral"):
            args = shell_bench.default_args(valve, "cpu", preset)
            mesh, _ = _template(shell_bench, valve, args, **template_overrides)
            out[f"{preset}/{valve}"] = shell_quality(
                mesh.vertices,
                mesh.triangles,
                mesh.leaflet_of_triangle,
                fixed=mesh.fixed,
                chords=mesh.chords if len(mesh.chords) else None,
                chord_anchors=mesh.chord_anchors if len(mesh.chords) else None,
            )
    return out


def _template(shell_bench, valve, args, **overrides):
    """The template mesh ``shell_bench.build`` would integrate, without building a shell."""
    from cardioforger.components.valve_templates import aortic_template, mitral_template

    if valve == "mitral":
        kwargs = shell_bench.mitral_template_kwargs(args)
        kwargs.update(overrides)
        return mitral_template(args.mitral_area_m2, **kwargs)
    kwargs = shell_bench.aortic_template_kwargs(args)
    kwargs.update(overrides)
    return aortic_template(args.annulus_radius_m, **kwargs)


def _filler_children(prepared):
    record = Path(prepared).parent / "septum-remodel.json"
    if record.is_file():
        return int(json.loads(record.read_text())["electrical"]["filler_child_cells"])
    return 0


def audit_prepared(
    prepared, *, run=None, frame_stride=1, shell_presets=("v1", "v2", "v3"), ep=False
):
    prepared = Path(prepared)
    report = {"prepared": str(prepared)}
    with np.load(prepared / "mechanics/case.npz") as d:
        nodes, cells = d["nodes"], d["cells"]
        gradient, volume = d["gradient"], d["volume"]
        materials = d["parameters"][:, 10].astype(np.int64)
        triangles, surface_ids = d["triangles"], d["surface_ids"]
        initial = d.get("initial_position", nodes)
        original = d.get("original_nodes", None)
    filler = _filler_mask(prepared, len(cells))
    groups = _groups(materials, filler)
    reference = reference_from_gradient(gradient, volume)
    q_ref = tet_quality(reference)
    report["mechanics"] = {
        "nodes": len(nodes),
        "cells": len(cells),
        "reference_from_gradients": {
            name: _tet_summary(q_ref, sel) for name, sel in groups.items()
        },
        "nodal_reference": _tet_summary(tet_quality(nodes[cells])),
        "initial_position": _tet_summary(tet_quality(initial[cells])),
    }
    if original is not None:
        report["mechanics"]["original_nodes"] = _tet_summary(tet_quality(original[cells]))
    J0 = deformation_jacobian(initial, cells, gradient)
    report["mechanics"]["initial_J"] = _percentiles(J0, (0, 1, 50, 99, 100))
    report["wall_layers"] = wall_layers(nodes, cells, materials, triangles, surface_ids)
    mapping_path = prepared / "mapping/mapping.npz"
    if mapping_path.is_file():
        with np.load(mapping_path) as m:
            mapping = {k: m[k] for k in m.files}
        report["mapping"] = mapping_gaps(mapping, materials, filler)
    if (prepared / "valves").is_dir():
        report["passive_valves"] = audit_passive_valves(prepared / "valves")
    if shell_presets:
        report["shell_templates"] = audit_shell_templates(shell_presets)
    flow = prepared / "coarse-flow.npz"
    if flow.is_file():
        with np.load(flow) as f:
            v = f["reference_source_nodes_m"][f["source_node_ids"]]
            report["coarse_flow"] = surface_quality(v, f["triangles"], f["chamber_ids"])
    if ep and (prepared / "electrical/points.npy").is_file():
        report["electrical"] = ep_quality(prepared, _filler_children(prepared))
    if run is not None:
        record = open_run(run)
        report["run"] = {"directory": str(run)}
        report["run"]["frames"] = audit_frames(
            record, frame_stride, cells, gradient, materials, filler
        )
        if record.static.shells:
            report["run"]["shell_valves"] = audit_shell_frames(record, frame_stride)
    return _round(report)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("prepared", type=Path, help="prepared/ directory of a case")
    parser.add_argument("--run", type=Path, help="run directory with a beat record")
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument("--shell-presets", nargs="*", default=["v1", "v2", "v3"])
    parser.add_argument("--ep", action="store_true", help="also audit the fine EP mesh (minutes)")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    report = audit_prepared(
        args.prepared,
        run=args.run,
        frame_stride=args.frame_stride,
        shell_presets=tuple(args.shell_presets),
        ep=args.ep,
    )
    text = json.dumps(report, indent=1)
    if args.output:
        args.output.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
