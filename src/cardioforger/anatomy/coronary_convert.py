"""A heart's own generated coronary arteries as a ``VascularNetwork`` template.

The default coronary template (``vascular_geometry.build_network``) routes a fixed set of named
vessels over the epicardial surface of the default heart. A CT-derived heart can carry coronary
trees that were generated against its own mesh (the viewer registry,
``diagnostics/run_viewer_vessels``: a polyline graph of ``points`` [mm], ``radius`` [mm] and
``edges`` per tree, registered by the sha256 of the mesh they were seated on). This module turns
the arterial graph of such an entry into the template the fit reads (``fit-anatomy
--coronary-template``): the same contract, schema and screen, no routing rule of its own.

Rules (no tuning, nothing specific to one heart):

* The registry entry is found by the sha256 of the case's input mesh or named; the case must be
  that mesh node for node on the registered reference (``mesh_reference`` tolerance). The graph is
  read and its geometry never changed, but it is expressed in the fit's reference frame: the trees
  are seated on the mesh at the case's ``initial_position`` while the template, the tubes and the
  epicardial screen of the fit use ``case.nodes``; the two differ by up to 14 mm in a CT-derived
  case (the stored state is inflated), so every point keeps its barycentric coordinates in its
  tetrahedron and radii stay (``to_reference_frame``).
* Each connected tree is one coronary. Its root is the end point of largest radius (the ostium); the
  graph is oriented away from it (blood flow). The tree whose root is nearer to the template's left
  ostium (``coronaries.build_coronaries``, the heart's own aortic-root frame) is the left tree.
* Branch nodes (degree 3) are junctions. A segment runs between two junctions or a junction and a
  terminal. At a branch the child of larger first-point radius continues the parent's named vessel,
  the others start named vessels of their own. The first vessel of the left tree ends at its first
  branch (``left_main``, the template's contract); the first vessel of the right tree is ``rca``
  and is cut at its branches (``rca.1`` is the root segment). Other vessels are named by tree and
  order of discovery; no anatomical name is claimed that the rule cannot justify.
* The registered roots lie outside the aortic root wall (arterial ostia are not open in the mesh).
  Each coronary starts where it leaves the wall and an ostial takeoff segment (id
  ``<side>_ostial_takeoff``: a new declared structure, not one of the default fit's, excluded from
  the screens by the id rule they already have) joins it to the lumen. The tree proper starts at
  ``wall_exit``: the point of the root wall's exposed outer surface (a face of the wall whose other
  side is fat, a surround pad or the mesh boundary, never the lumen or the myocardium) nearest to
  the registered root whose distance
  from the epicardium is at least the tube's radius, its wall and ``EXIT_MARGIN_MM``. The takeoff
  runs from the center of the lumen section at that level to the exit; ``takeoff_check`` samples it
  and refuses a course that leaves the union of lumen and wall (the valve ring, label 35, is not
  wall). When the nearest exit's takeoff fails that test, the next admissible exits in order of
  distance from the root are tried, each within ``EXIT_BEYOND_NEAREST_MM`` of the nearest exit, and
  the first whose takeoff passes is taken (``exit_choice`` in the record: rank, distances, height,
  turning angles; absent from the conversion when the nearest exit passed, so that output is
  unchanged); none passing keeps the refusal of the nearest exit, with the number tried. The tree
  proper then continues from the exit in a straight line to the registered root
  (``extend_to_exits``), and the takeoff is the straight segment from the lumen section center to
  the exit (``build_template``).
* Arterial ostia are the tree roots; ``audit_network`` judges the tree as for the default template
  (its verdict is reported, not enforced here) and the fit's screen then judges the lifted tree.
  Veins of the registry entry are not part of the contract.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from cardioforger.anatomy.coronary_v2 import (
    TAKEOFF_DECLARATION,
    WALL_LABEL,
    takeoff_check,
)
from cardioforger.anatomy.vascular import Junction, Segment, VascularNetwork

SOURCE = "generated_coronary_tree (viewer registry); display geometry, no flow"
VIEWER_UNIT_M = 1e-3
"""Graph points and radii of the registry are in millimetres."""
TAKEOFF_SOURCE = "generated_coronary_ostial_takeoff: lumen section centre to the root-wall exit"
WALL_M = 0.0003
"""Wall thickness of a coronary segment: ``vascular_template_v1.json`` ``wall_m``."""


def registry_entry(registry_path, mesh_sha256):
    """The entry of ``vessel-registry.json`` whose mesh sha256 starts with ``mesh_sha256``."""
    data = json.loads(Path(registry_path).read_text())
    rows = [m for m in data["meshes"] if m["mesh_sha256"].startswith(mesh_sha256)]
    if len(rows) != 1:
        raise ValueError(f"{len(rows)} registry entries match mesh {mesh_sha256!r}")
    return rows[0]


def load_graph(registry_path, entry, tree="arterial"):
    """``points`` [m], ``radius`` [m], ``edges`` of one registered tree (sha256 checked)."""
    info = entry["trees"][tree]
    path = Path(registry_path).parent / info["file"]
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != info["sha256"]:
        raise ValueError(f"{path.name}: sha256 differs from the registry")
    with np.load(path) as z:
        return z["points"] * VIEWER_UNIT_M, z["radius"] * VIEWER_UNIT_M, z["edges"].astype(np.int64)


def check_seat(entry, case_nodes, case_cells, case_triangles, case_surface_ids):
    """Raise unless the case is the registered mesh (leading nodes, ``mesh_reference`` rule).

    The registered reference is the heart part of the case's mesh: its leading nodes, cells and
    triangles (the whole-model case appends vessel extensions, fat and pads after them). Returns
    the record of the check."""
    from cardioforger.diagnostics.run_viewer_vessels import reference_matches

    ref = entry["reference"]
    n, m, k = int(ref["nodes"]), int(ref["cells"]), int(ref["triangles"])
    cells, tri = np.asarray(case_cells)[:m], np.asarray(case_triangles)[:k]
    if len(case_cells) < m or len(case_triangles) < k or (cells >= n).any() or (tri >= n).any():
        raise ValueError("The case does not start with the registered heart mesh")
    ok, why = reference_matches(
        ref, np.asarray(case_nodes)[:n], cells, tri, np.asarray(case_surface_ids)[:k]
    )
    if not ok:
        raise ValueError(f"The case is not the registered mesh: {why}")
    return {"registered_nodes": n, "case_nodes": len(case_nodes), "cells": m, "triangles": k}


def _adjacency(edges, n):
    a = coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(n, n)).tocsr()
    return (a + a.T).tolil().rows


def _trees(points, radius, edges):
    n = len(points)
    graph = coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(n, n))
    count, label = connected_components(graph, directed=False)
    out = []
    degree = np.bincount(edges.ravel(), minlength=n)
    distinct = np.unique(np.sort(edges, axis=1), axis=0)  # a repeated edge is one edge
    for c in range(count):
        members = np.flatnonzero(label == c)
        # the walk in ``build_template`` ends only on a tree: a loop would never end it
        owned = int(np.isin(distinct[:, 0], members).sum())
        if len(members) < 2 or owned != len(members) - 1:
            raise ValueError(
                f"A coronary graph component of {len(members)} points has {owned} edges: a tree "
                "has one fewer edge than points (isolated point, loop or self-edge)"
            )
        leaves = members[degree[members] == 1]
        root = int(leaves[np.argmax(radius[leaves])])
        out.append((members, root))
    return out


ROOT_SEARCH_MM = 12.0
"""Farthest a tree root may lie from the exposed outer surface of the aortic root wall."""
EXIT_MARGIN_MM = 0.1
"""Clearance beyond tube radius plus wall asked of a wall exit (the screen itself asks none)."""
EXIT_BEYOND_NEAREST_MM = 6.0
"""How far from the nearest admissible exit a farther one may be chosen when the nearest one's
takeoff leaves lumen and wall (candidates in order of distance from the root, each within this
distance of the nearest exit point; none passing within it keeps the refusal of the nearest)."""
EXIT_MAX_TURN_DEG = 60.0
"""Largest turning angle at the exit (between the takeoff and the continuation to the registered
root) accepted for an exit that is not the nearest one. Evidence: the moved exit of case 464 turns
49.7 deg (accepted), that of 395 91.4 deg (refused: its generated root is placed badly, a fix at
generation); the nearest exits of the accepted hearts turn 3 to 60.5 deg (373) and are not subject
to it."""
SURROUND_PADS = (60, 61)
"""Labels of the surround pads (numerical padding at fixed nodes)."""
EXPOSED_NEIGHBOURS = (2001, *SURROUND_PADS)
"""Cell labels an outer wall face may border (simulated epicardial fat, surround pads)."""


def to_reference_frame(points, source, target, cells):
    """``points`` (seated on the mesh at ``source`` node positions) carried to the same mesh at
    ``target`` positions: each point keeps its barycentric coordinates in the tetrahedron that holds
    it (the one with the largest least coordinate when none does: the linear map of the nearest
    tetrahedron continues it a little outside, as for a root just off the wall). Returns the points
    and the record (how many lay outside every tetrahedron, the farthest by its coordinate)."""
    points, source, target = (np.asarray(a, np.float64) for a in (points, source, target))
    cells = np.asarray(cells, np.int64)
    corners = source[cells]
    centre = corners.mean(1)
    reach = float(np.linalg.norm(corners - centre[:, None], axis=2).max())
    tree = cKDTree(centre)
    inverse = np.linalg.inv((corners[:, :3] - corners[:, 3, None]).transpose(0, 2, 1))
    out = np.empty_like(points)
    outside, worst = 0, 0.0
    for k, point in enumerate(points):
        near = np.asarray(tree.query_ball_point(point, reach), np.int64)
        if not len(near):
            raise ValueError("A graph point lies far from every tetrahedron of the mesh")
        b3 = np.einsum("nij,nj->ni", inverse[near], point - corners[near, 3])
        bary = np.c_[b3, 1.0 - b3.sum(1)]
        best = int(np.argmax(bary.min(1)))
        floor = float(bary[best].min())
        if floor < -1e-9:
            outside += 1
            worst = min(worst, floor)
        out[k] = bary[best] @ target[cells[near[best]]]
    return out, {
        "points": len(points),
        "outside_every_tetrahedron": outside,
        "least_barycentric_coordinate": worst,
        "max_displacement_mm": float(np.linalg.norm(out - points, axis=1).max() * 1e3),
        "mean_displacement_mm": float(np.linalg.norm(out - points, axis=1).mean() * 1e3),
    }


def exposed_wall_faces(
    cells, labels, node_count, lumen_triangles, *, neighbours=EXPOSED_NEIGHBOURS
):
    """Triangles (node ids, [F, 3]) of the root wall that face fat, a surround pad or nothing.

    A face of a wall cell counts when its other owner has a label in ``neighbours`` or it has none,
    and it is not part of the lumen surface (``lumen_triangles``: the open lumen is a hole in the
    mesh, its wall faces have no second owner). Wall faces shared with another wall cell, with the
    myocardium or with a valve block are not exposed."""
    cells, labels = np.asarray(cells, np.int64), np.asarray(labels)
    n = int(node_count)
    corner = np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]])
    faces = np.sort(cells[:, corner], axis=2).reshape(-1, 3)
    key = (faces[:, 0] * n + faces[:, 1]) * n + faces[:, 2]
    order = np.argsort(key, kind="stable")
    sorted_key = key[order]
    twin = sorted_key[1:] == sorted_key[:-1]
    other = np.full(len(key), -1, np.int64)
    first = order[:-1][twin]
    second = order[1:][twin]
    other[first], other[second] = second // 4, first // 4
    owner = np.arange(len(key)) // 4
    lumen = np.sort(np.asarray(lumen_triangles, np.int64), axis=1)
    lumen_key = np.unique((lumen[:, 0] * n + lumen[:, 1]) * n + lumen[:, 2])
    wall = labels[owner] == WALL_LABEL
    neighbour = np.where(other >= 0, labels[np.maximum(other, 0)], -1)
    exposed = wall & ((other < 0) | np.isin(neighbour, neighbours)) & ~np.isin(key, lumen_key)
    return faces[exposed]


def wall_exit_candidates(root, centroids, clearance_mm, need_mm, search_mm=ROOT_SEARCH_MM):
    """The admissible exposed wall faces for ``root`` in order of distance from it: ``(order,
    distance, record)`` with ``order`` the indices into ``centroids`` (admissible: within
    ``search_mm`` and with an epicardial clearance of at least ``need_mm``), ``distance`` of every
    centroid from the root, and the counts. A root with no such face is refused by name."""
    distance = np.linalg.norm(centroids - root, axis=1)
    near = np.flatnonzero(distance <= search_mm * 1e-3)
    if not len(near):
        raise ValueError(f"No exposed root-wall face within {search_mm:.0f} mm of the root")
    clear = clearance_mm(centroids[near])
    good = near[clear >= need_mm]
    if not len(good):
        raise ValueError(
            f"No exposed root-wall face within {search_mm:.0f} mm of the root keeps {need_mm:.2f} "
            f"mm from the epicardium (best {clear.max():.2f} mm)"
        )
    return good[np.argsort(distance[good], kind="stable")], distance, len(near), len(good)


def exit_record(root, centroids, clearance_mm, need_mm, pick, distance, near, good):
    return {
        "root_to_exit_m": float(distance[pick]),
        "exit_clearance_mm": float(clearance_mm(centroids[pick][None])[0]),
        "needed_clearance_mm": float(need_mm),
        "candidates_within_search": near,
        "candidates_clear": good,
    }


def wall_exit(root, centroids, clearance_mm, need_mm, search_mm=ROOT_SEARCH_MM):
    """The exposed wall point nearest to ``root`` whose epicardial clearance is at least
    ``need_mm`` (``clearance_mm(points)`` -> distance in mm). Returns ``(point, record)``; a root
    with no such point within ``search_mm`` is refused by name."""
    order, distance, near, good = wall_exit_candidates(
        root, centroids, clearance_mm, need_mm, search_mm
    )
    pick = order[0]
    return centroids[pick], exit_record(
        root, centroids, clearance_mm, need_mm, pick, distance, near, good
    )


def extend_to_exits(points, radius, edges, exits):
    """The graph with each tree's root continued in a straight line to its wall exit.

    ``exits``: {root node: exit point (m)}. The new end point has the root's radius and becomes the
    tree's root (the root node is no longer a leaf). Returns the new graph."""
    points, radius, edges = np.asarray(points), np.asarray(radius), np.asarray(edges)
    new_points, new_radius, new_edges = [], [], []
    for root, point in exits.items():
        index = len(points) + len(new_points)
        new_points.append(np.asarray(point, float))
        new_radius.append(radius[root])
        new_edges.append([index, root])
    return (
        np.vstack([points, new_points]),
        np.r_[radius, new_radius],
        np.vstack([edges, new_edges]),
    )


def assign_sides(points, radius, edges, left_ostium, right_ostium):
    """``(trees, sides)``: the two trees ``(members, root)`` and their side names. The tree whose
    root is nearer to the template's left ostium (relative to the right one) is the left tree."""
    trees = _trees(points, radius, edges)
    if len(trees) != 2:
        raise ValueError(f"Two coronary trees are expected, the graph has {len(trees)}")
    ostia = {"left": np.asarray(left_ostium, float), "right": np.asarray(right_ostium, float)}
    gap = [
        np.linalg.norm(points[root] - ostia["left"]) - np.linalg.norm(points[root] - ostia["right"])
        for _, root in trees
    ]
    sides = ("left", "right") if gap[0] < gap[1] else ("right", "left")
    return trees, sides, ostia


def build_template(points, radius, edges, left_ostium, right_ostium, levels=None):
    """``(VascularNetwork, record)`` of an arterial graph (units metres). See the module text.

    ``levels`` ({"left": point, "right": point} in the aortic lumen, or None) adds the ostial
    takeoff of each tree: a two-point segment from that point to the tree's root, the declared
    structure the screens exclude by its id."""
    n = len(points)
    adjacency = _adjacency(edges, n)
    degree = np.array([len(a) for a in adjacency])
    trees, sides, ostia = assign_sides(points, radius, edges, left_ostium, right_ostium)
    junctions, segments, record = {}, {}, {"trees": {}}

    def junction(key, point, label):
        if key not in junctions:
            junctions[key] = Junction(key, np.asarray(point, float).copy(), label)
        return key

    for side, (members, root) in zip(sides, trees, strict=True):
        order = {"vessels": 0, "junctions": 0, "terminals": 0}
        start_key = junction(f"{side}_ostium", points[root], f"{side.capitalize()} coronary ostium")
        # depth-first walk from the root: (start node, first step or None, vessel, start junction,
        # vessel distance)
        stack = [(root, None, f"{side}_main" if side == "left" else "rca", start_key, 0.0)]
        vessels = {}  # name -> list of (start key, end key, points, radii)
        order_names = []
        while stack:
            node, step, vessel, key, start_m = stack.pop()
            path, rad = [points[node]], [radius[node]]
            current, before = node, -1
            if step is not None:
                before, current = node, step
                path.append(points[current])
                rad.append(radius[current])
            while True:
                nxt = [v for v in adjacency[current] if v != before]
                if len(nxt) != 1:
                    break
                before, current = current, nxt[0]
                path.append(points[current])
                rad.append(radius[current])
            children = [v for v in adjacency[current] if v != before]
            if len(children) == 0:
                order["terminals"] += 1
                end = junction(
                    f"{side}_terminal_{order['terminals']}",
                    points[current],
                    f"{side.capitalize()} coronary terminal {order['terminals']}",
                )
            else:
                order["junctions"] += 1
                end = junction(
                    f"{side}_branch_point_{order['junctions']}",
                    points[current],
                    f"{side.capitalize()} coronary branch point {order['junctions']}",
                )
            if vessel not in vessels:
                vessels[vessel] = []
                order_names.append(vessel)
            p, r = np.asarray(path), np.asarray(rad)
            vessels[vessel].append((key, end, p, r, start_m))
            if children:
                ranked = sorted(children, key=lambda v: -radius[v])
                # the root vessel of the left tree ends at its first branch (left main); at every
                # other branch the child of larger first radius continues the named vessel
                first_left = side == "left" and vessel == "left_main"
                for k, child in enumerate(reversed(ranked)):
                    big = k == len(ranked) - 1
                    if big and not first_left:
                        name, begin = (
                            vessel,
                            start_m + float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()),
                        )
                    else:
                        order["vessels"] += 1
                        name, begin = f"{side}_branch_{order['vessels']}", 0.0
                    stack.append((current, child, name, end, begin))
        # segments; a chain of a vessel is continuous by construction (each starts where the
        # previous ended); the walk's start node repeats the junction point
        for vessel in order_names:
            rows = sorted(vessels[vessel], key=lambda t: t[4])
            for i, (up, down, p, r, begin) in enumerate(rows):
                p = np.asarray(p, float)
                r = np.asarray(r, float)
                p[0] = junctions[up].position_m
                p[-1] = junctions[down].position_m
                keep = np.r_[True, np.linalg.norm(np.diff(p, axis=0), axis=1) > 1e-9]
                keep[-1] = True
                p, r = p[keep], r[keep]
                if len(p) < 2:
                    raise ValueError(f"{vessel}: degenerate segment")
                sid = vessel if len(rows) == 1 else f"{vessel}.{i + 1}"
                label = (
                    "Left main coronary artery"
                    if vessel == "left_main"
                    else "Right coronary artery (generated trunk)"
                    if vessel == "rca"
                    else f"Generated {side} coronary branch {vessel.rsplit('_', 1)[-1]}"
                )
                segments[sid] = Segment(
                    sid, vessel, label, "coronary_artery", up, down, p, r, WALL_M, SOURCE, (), begin
                )
        if levels is not None:
            level_key = junction(
                f"{side}_ostial_level", levels[side], f"{side.capitalize()} ostial takeoff level"
            )
            segments[f"{side}_ostial_takeoff"] = Segment(
                f"{side}_ostial_takeoff",
                f"{side}_ostial_takeoff",
                f"{side.capitalize()} coronary ostial takeoff",
                "coronary_artery",
                level_key,
                start_key,
                np.asarray([levels[side], points[root]], float),
                np.full(2, float(radius[root])),
                WALL_M,
                TAKEOFF_SOURCE,
            )
        record["trees"][side] = {
            "root_node": root,
            "root_m": points[root].tolist(),
            "root_radius_m": float(radius[root]),
            "distance_root_to_template_ostium_m": float(np.linalg.norm(points[root] - ostia[side])),
            "points": len(members),
            "branch_nodes": int((degree[members] >= 3).sum()),
            "terminals": order["terminals"],
            "vessels": order["vessels"] + 1,
        }
    # a named vessel's start distance must be the arc length of its earlier segments
    for vessel in {e.vessel for e in segments.values()}:
        rows = sorted((e for e in segments.values() if e.vessel == vessel), key=lambda e: e.start_m)
        start = 0.0
        for e in rows:
            segments[e.id] = Segment(**{**e.__dict__, "start_m": start})
            start += e.length_m
    metadata = {
        "status": "experimental_anatomical_template",
        "model_effect": "prepared imaging attachment",
        "directions": "arteries away from the aortic root",
        "anatomical_basis": (
            "arterial trees generated against the heart's own mesh (viewer registry)"
        ),
        "coverage": {
            "coronary_arteries": (
                "the registered generated arterial trees, every branch of the graph"
            ),
            "coronary_veins": "not part of the template contract",
            "great_vessels": "not part of this template",
        },
        "limitations": [
            "Generated by rule, not patient-specific; not yet formally accepted by the owner",
            "Display geometry: no coronary flow, wall mechanics or perfusion",
            "Arterial ostia are not open in the mesh; the connector paints the opening",
        ],
    }
    return VascularNetwork(junctions, segments, metadata).validate(), record


def _turn_deg(a, b, c):
    """Turning angle (deg) at ``b`` of the path ``a -> b -> c``."""
    u, w = b - a, c - b
    return float(
        np.degrees(np.arccos(np.clip(u @ w / (np.linalg.norm(u) * np.linalg.norm(w)), -1, 1)))
    )


def takeoff_passes(takeoff):
    """Whether a side's record from ``takeoff_geometry`` has every sample in lumen or wall and
    starts in the lumen (the converter's own condition)."""
    check = takeoff["check"]
    return not (check["outside_samples"] or not check["start_in_lumen"])


def takeoff_geometry(parts, x, scene, points, radius, edges, *, refuse=True):
    """The takeoff of both trees: from the lumen section to where each tree leaves the root wall.

    ``parts`` (``MeshParts``), ``x`` the reference node positions [m], ``scene`` the coronary scene
    of the mesh (``coronaries.build_coronaries``: the template ostia and the epicardial surface) and
    the graph (``points`` [m], ``radius`` [m], ``edges``) in that frame. Returns ``(exits, levels,
    takeoffs)``: the exit point per root node, the lumen section center per side and the record per
    side (the exit rule's numbers, the ``takeoff_check`` of the straight segment, the alternative).
    A takeoff with a sample in neither lumen nor wall, or not starting in the lumen, is refused by
    name (``refuse``); with ``refuse=False`` the record is returned for the caller to judge
    (``takeoff_passes``), for a check ahead of the conversion: the coronary stage's QA calls this
    very function."""
    from cardioforger.anatomy import aortic_root
    from cardioforger.anatomy.vascular_audit import (
        CellMembership,
        SurfaceDistance,
        inside_closed_surface,
    )

    ostia = scene.summary["ostia_m"]
    cells = parts.cells.cpu().numpy()
    labels = parts.labels.cpu().numpy()
    lumen = parts.native_arterial_lumens["aortic"]
    lumen_triangles = np.concatenate(
        [
            np.asarray(
                getattr(lumen, n).cpu() if hasattr(getattr(lumen, n), "cpu") else getattr(lumen, n)
            )
            for n in ("proximal_triangles", "distal_triangles", "lateral_triangles")
        ]
    )
    epicardial = scene.pericardium.surface.triangles.cpu().numpy()
    trees, sides, _ostia = assign_sides(
        points, radius, edges, ostia["left_ostium"], ostia["right_ostium"]
    )
    faces = exposed_wall_faces(cells, labels, parts.node_count, lumen_triangles)
    centroids = x[faces].mean(1)
    surface = SurfaceDistance(x, epicardial)
    wall_cells = CellMembership(x, cells[labels == WALL_LABEL])

    def lumen_inside(p):
        return inside_closed_surface(p, x, lumen_triangles)

    lumen_nodes = x[np.unique(lumen_triangles)]
    lumen_tree = cKDTree(lumen_nodes)
    exits, levels, takeoffs = {}, {}, {}
    for (_members, root), side in zip(trees, sides, strict=True):
        need = (radius[root] + WALL_M) * 1e3 + EXIT_MARGIN_MM

        def clearance(p):
            return surface.query(p)[2] * 1e3

        order, distance, near, good = wall_exit_candidates(points[root], centroids, clearance, need)
        # the nearest admissible exit unless its takeoff leaves lumen and wall: then the nearest
        # one within EXIT_BEYOND_NEAREST_MM of it whose takeoff does not (the test is unchanged)
        nearest_exit = centroids[order[0]]
        tried, chosen, turn_refused = 0, None, 0
        for rank, pick in enumerate(order):
            if (
                rank
                and np.linalg.norm(centroids[pick] - nearest_exit) * 1e3 > EXIT_BEYOND_NEAREST_MM
            ):
                continue
            frame = aortic_root.level_frame(x, lumen, centroids[pick])
            check = takeoff_check(
                frame["section_centre"], centroids[pick], lumen_inside, wall_cells.contains
            )
            tried += 1
            if rank == 0:
                first = (pick, frame, check)
            if check["outside_samples"] or not check["start_in_lumen"]:
                continue
            if rank and (
                _turn_deg(frame["section_centre"], centroids[pick], points[root])
                > EXIT_MAX_TURN_DEG
            ):
                turn_refused += 1  # a line that passes but bends the tree too sharply at the exit
                continue
            chosen = (rank, pick, frame, check)
            break
        if chosen is None:
            rank, (pick, frame, check) = 0, first
            if refuse:
                raise ValueError(
                    f"The {side} takeoff leaves the lumen and wall: {json.dumps(check)}"
                    f" (the nearest exit and {tried - 1} further exits within "
                    f"{EXIT_BEYOND_NEAREST_MM:g} mm of it were tried: of the further ones "
                    f"{tried - 1 - turn_refused} failed the line test and {turn_refused} passed it "
                    f"with a turn at the exit above {EXIT_MAX_TURN_DEG:g} deg)"
                )
        else:
            rank, pick, frame, check = chosen
        point = centroids[pick]
        found = exit_record(points[root], centroids, clearance, need, pick, distance, near, good)
        first_frame = frame if rank == 0 else first[1]
        out_edge = np.asarray(edges)[(np.asarray(edges) == root).any(1)]
        neighbour = out_edge[out_edge != root][:1]

        choice = {
            "rank": rank,
            "candidates_tried": tried,
            "candidates_refused_for_the_turn": turn_refused,
            "bound_beyond_nearest_mm": EXIT_BEYOND_NEAREST_MM,
            "passes": not (check["outside_samples"] or not check["start_in_lumen"]),
            "root_to_exit_mm": float(distance[pick] * 1e3),
            "nearest_root_to_exit_mm": float(distance[order[0]] * 1e3),
            "extra_distance_beyond_nearest_mm": float((distance[pick] - distance[order[0]]) * 1e3),
            "exit_moved_from_nearest_mm": float(np.linalg.norm(point - nearest_exit) * 1e3),
            "height_above_annulus_plane_mm": float(frame["height_m"] * 1e3),
            "nearest_height_above_annulus_plane_mm": float(first_frame["height_m"] * 1e3),
            "turn_at_exit_deg": _turn_deg(frame["section_centre"], point, points[root]),
            "turn_at_registered_root_deg": (
                _turn_deg(point, points[root], points[neighbour[0]]) if len(neighbour) else None
            ),
            "nearest_turn_at_exit_deg": _turn_deg(
                first_frame["section_centre"], nearest_exit, points[root]
            ),
            "nearest_turn_at_registered_root_deg": (
                _turn_deg(nearest_exit, points[root], points[neighbour[0]])
                if len(neighbour)
                else None
            ),
        }
        # the alternative the rule replaces: the nearest wall point on the ray from the registered
        # root to the lumen (not exempted; recorded for the owner's review)
        _distance, nearest = lumen_tree.query(points[root])
        ray = points[root] + np.linspace(0, 1, 201)[:, None] * (lumen_nodes[nearest] - points[root])
        hit = np.flatnonzero(wall_cells.contains(ray))
        alternative = None
        if len(hit):
            clear = float(surface.query(ray[hit[:1]])[2][0] * 1e3)
            alternative = {
                "point_m": ray[hit[0]].tolist(),
                "root_to_point_mm": float(np.linalg.norm(ray[hit[0]] - points[root]) * 1e3),
                "clearance_mm": clear,
                "needed_clearance_mm": float((radius[root] + WALL_M) * 1e3),
                "shortfall_mm": float(max((radius[root] + WALL_M) * 1e3 - clear, 0.0)),
            }
        exits[root], levels[side] = point, frame["section_centre"]
        takeoffs[side] = {
            "exit_m": point.tolist(),
            "level_m": frame["section_centre"].tolist(),
            "radius_m": float(radius[root]),
            "wall_exit": found,
            "exit_choice": choice,
            "registered_root_m": points[root].tolist(),
            "alternative_nearest_wall_point_on_ray": alternative,
            "check": check,
            "height_above_annulus_plane_mm": float(frame["height_m"] * 1e3),
            "lumen_section_radius_mm": float(frame["section_radius_m"] * 1e3),
            "root_height_above_annulus_plane_mm": float(
                (points[root] - frame["annulus_centre"]) @ frame["axis"] * 1e3
            ),
        }
    return exits, levels, takeoffs


def convert(case_directory, registry_path, output, *, mesh_sha256=None):
    """Convert the registered arterial trees of a case's mesh; the audit runs unchanged.

    Writes ``output/vascular.json`` (+ geometry), ``geometry-audit.json`` and
    ``conversion.json``; ``output`` must not exist. A tree set the audit rejects is written all the
    same (evidence) and raises."""
    from cardioforger.anatomy import aortic_root
    from cardioforger.anatomy.vascular_audit import (
        audit_network,
    )
    from cardioforger.core.case import load_case
    from cardioforger.diagnostics.run_viewer_vessels import input_mesh_sha256
    from cardioforger.imaging.parts import MeshParts
    from cardioforger.imaging.scene import coronaries

    case_directory, output = Path(case_directory), Path(output)
    if output.exists():
        raise FileExistsError(output)
    sha = mesh_sha256 or input_mesh_sha256(case_directory / "case.npz")
    if sha is None:
        raise ValueError("The input mesh sha256 of the case is unknown; name it")
    entry = registry_entry(registry_path, sha)
    case = load_case(case_directory, device="cpu")
    with np.load(case_directory / "case.npz") as arrays:
        seat = check_seat(
            entry,
            arrays["initial_position"],
            arrays["cells"],
            arrays["triangles"],
            arrays["surface_ids"],
        )
    parts = MeshParts.from_case(case, {})
    # the registered trees are seated on the mesh at ``initial_position``; the fit's reference
    # (``case.nodes``, the frame of the template, the tubes and the epicardial screen) is the same
    # mesh at the case's reference positions: carry the graph there, node-wise by the mesh
    reference = case.nodes.double()
    scene = coronaries.build_coronaries(parts, reference, coronaries.load_coronary_spec())
    ostia = scene.summary["ostia_m"]
    points, radius, edges = load_graph(registry_path, entry)
    cells = parts.cells.cpu().numpy()
    labels = parts.labels.cpu().numpy()
    # the surround pads (labels 60 and 61) are numerical padding at fixed nodes, not tissue that
    # follows the heart between the two states: the carry uses the deforming tetrahedra only
    deforming = ~np.isin(labels, SURROUND_PADS)
    points, frame_record = to_reference_frame(
        points, case.initial_position.double().numpy(), reference.numpy(), cells[deforming]
    )
    x = reference.numpy()
    lumen = parts.native_arterial_lumens["aortic"]
    epicardial = scene.pericardium.surface.triangles.cpu().numpy()
    context = {
        "positions_m": x,
        "epicardial_triangles": epicardial,
        "myocardium_cells": cells[np.isin(labels, (30, 31, 32, 33))],
    }
    for name, tri in parts.cavity_triangles.items():
        context[f"cavity_{name}"] = tri.cpu().numpy()
    exits, levels, takeoffs = takeoff_geometry(parts, x, scene, points, radius, edges)
    for row in takeoffs.values():
        if (
            row["exit_choice"]["rank"] == 0
        ):  # the nearest exit: the record is that of the rule before
            del row["exit_choice"]
    points, radius, edges = extend_to_exits(points, radius, edges, exits)
    network, record = build_template(
        points, radius, edges, ostia["left_ostium"], ostia["right_ostium"], levels
    )
    for side in ("left", "right"):
        model = np.asarray(ostia[f"{side}_ostium"])
        frame = aortic_root.level_frame(x, lumen, model)
        takeoffs[side]["model_ostium_m"] = model.tolist()
        takeoffs[side]["model_ostium_height_above_annulus_plane_mm"] = float(
            frame["height_m"] * 1e3
        )
        takeoffs[side]["exit_to_model_ostium_mm"] = float(
            np.linalg.norm(np.asarray(takeoffs[side]["exit_m"]) - model) * 1e3
        )
    record["takeoffs"] = takeoffs
    record["reference_frame"] = {
        "registry_seat": "case initial_position",
        "template_frame": "case nodes (the fit's reference)",
        **frame_record,
    }
    record["declaration"] = TAKEOFF_DECLARATION
    report = audit_network(network, context)
    network.metadata["input"] = {
        "case_directory": str(case_directory.resolve()),
        "case_sha256": hashlib.sha256((case_directory / "case.npz").read_bytes()).hexdigest(),
        "mesh_sha256": entry["mesh_sha256"],
        "registry": str(Path(registry_path).resolve()),
        "registry_tree": entry["trees"]["arterial"],
        "seat": seat,
    }
    network.metadata["geometry_screen"] = report
    network.metadata["conversion"] = record
    network.save(output, context=context)
    (output / "geometry-audit.json").write_text(json.dumps(report, indent=2) + "\n")
    (output / "conversion.json").write_text(json.dumps(record, indent=2) + "\n")
    return network, report


def main(argv=None):
    import argparse

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--case", required=True)
    p.add_argument("--registry", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--mesh-sha256", default=None)
    a = p.parse_args(argv)
    _, report = convert(a.case, a.registry, a.output, mesh_sha256=a.mesh_sha256)
    print(json.dumps({k: report[k] for k in ("status", "coronary_centreline_samples")}))


if __name__ == "__main__":
    main()
