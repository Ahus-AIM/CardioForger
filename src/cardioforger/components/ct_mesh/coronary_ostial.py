"""The ostial passage and the proximal clearance of a coronary tree against the heart; the length
inside native tissue beyond the ostium is the QA criterion ``coronary_qa.ostial_passage_criterion``
(2.0 mm).

The imaging fit lifts the tree into the fat and then keeps its tubes clear of every native part
(``coronary_v2.clear_native``) and reads the result back (``coronary_v2.tree_checks``): per tree the
path length of the ostial opening (from the start of the root segment to the first exit of the
native heart, ``_first_exit``, plus ``OSTIUM_FREE_MM``) and, beyond it, the centerline length inside
any native part and its least clearance. A tree can pass the takeoff and the lift screen and still
not clear there (heart 823: the left main 9.0 mm inside native tissue beyond a 16.8 mm opening,
-1.37 mm; the clearing did not converge).
"""

from __future__ import annotations

import numpy as np

from . import coronary_atlas

SAMPLE_MM = 0.5
"""Sample spacing along the tubes (the fit's check step)."""


def envelope_distance(heart):
    """``distance(points_mm)``: signed distance (mm) of points to the outer envelope of the heart
    mesh (``coronary_atlas.Envelope``: negative inside the wall, caps and chamber interiors)."""
    with np.load(heart, allow_pickle=True) as saved:
        mesh = {key: saved[key] for key in ("nodes", "cells", "labels", "triangles", "surface_ids")}
    x, _wall, faces, _dual = coronary_atlas.surface_arrays(mesh)
    envelope = coronary_atlas.Envelope(x, faces)

    def distance(points):
        return np.fromiter(
            (envelope.distance.EvaluateFunction(q) for q in np.asarray(points, float)),
            float,
            len(points),
        )

    return distance


class TrimRefused(ValueError):
    """The generated tree has no clean first exit to trim at (named in the message)."""


def _root_path(neighbours, root):
    """Nodes from ``root`` along degree-2 nodes up to the first junction or end (inclusive)."""
    path, previous = [root], -1
    while True:
        nxt = [m for m in neighbours[path[-1]] if m != previous]
        if len(nxt) != 1:
            return path
        previous = path[-1]
        path.append(nxt[0])


def trim_arterial_roots(graph, distance_mm):
    """The arterial ``graph`` (``coronary_graph.Graph``, mm) cut at the first exit of each root
    from the native heart: a root is an end of the graph inside the heart (``distance_mm(points)``
    < 0, ``envelope_distance``); along the path from it to the first junction the samples (every
    ``SAMPLE_MM``) are tested with the one first-exit rule of the fit and of ``passage_opening_mm``
    (``coronary_v2._first_exit``: the tube has left the heart for four samples in a row), the nodes
    before that exit are dropped and the first node at or after it becomes the root, so the
    tree starts at the wall as the seated trees of the accepted hearts do and the converter's
    straight takeoff runs from the lumen to that exit. A graph whose roots start outside is
    returned unchanged. Refused by name (``TrimRefused``): a root that reaches a junction or an end
    of the graph before it has left the heart (a branch inside the wall, or no exit at all). What
    comes after the exit is not looked at: a re-entry stays in the tree for ``ostial_passage``.
    Returns ``(trimmed graph, record)``; the record has per root the nodes dropped, the exit arc
    and the path length."""
    from cardioforger.anatomy import coronary_v2 as C

    from . import coronary_graph as G

    n = len(graph.points)
    neighbours = [[] for _ in range(n)]
    for a, b in graph.edges:
        neighbours[int(a)].append(int(b))
        neighbours[int(b)].append(int(a))
    ends = [i for i in range(n) if len(neighbours[i]) == 1]
    inside = np.asarray(distance_mm(graph.points[ends])) < 0
    dropped, record = set(), {}
    for root, is_inside in zip(ends, inside, strict=True):
        if not is_inside:
            continue
        path = _root_path(neighbours, root)
        points = graph.points[path]
        arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
        count = max(2, int(np.ceil(arc[-1] / SAMPLE_MM)) + 1)
        station = np.linspace(0.0, arc[-1], count)
        dense = np.column_stack([np.interp(station, arc, points[:, j]) for j in range(3)])
        flags = np.asarray(distance_mm(dense)) < 0
        exit_index = C._first_exit(flags)
        if exit_index >= count or flags[exit_index:].all():
            where = "a junction" if len(neighbours[path[-1]]) > 1 else "the end of the graph"
            raise TrimRefused(
                f"the arterial root at node {root} reaches {where} {arc[-1]:.1f} mm along "
                "before it has left the native heart (no clean first exit to trim at)"
            )
        exit_arc = float(station[exit_index])
        keep = int(np.searchsorted(arc, exit_arc, side="left"))
        dropped.update(path[:keep])
        record[str(root)] = {
            "nodes_dropped": keep,
            "exit_arc_mm": exit_arc,
            "path_to_first_junction_mm": float(arc[-1]),
            "branch_point_inside_the_trimmed_part": False,
        }
    if not dropped:
        return graph, {"roots": record, "nodes_dropped": 0}
    keep_ids = np.array([i for i in range(n) if i not in dropped])
    index = -np.ones(n, int)
    index[keep_ids] = np.arange(len(keep_ids))
    edges = np.array(
        [(index[a], index[b]) for a, b in graph.edges if a not in dropped and b not in dropped]
    )
    trimmed = G.Graph(graph.points[keep_ids], graph.radius[keep_ids], edges)
    return trimmed, {"roots": record, "nodes_dropped": len(dropped)}


def ostial_report(capture, heart, *, margin_mm=0.3):
    """Per tree of the lifted network ``capture['lifted']``: the opening length, the centerline
    length inside the native heart beyond it, the samples inside, the least centerline distance and
    the number of samples nearer than ``margin_mm`` (the fit's clearing margin), over the segments
    within the clearing window (80 mm of path from the ostium)."""
    from cardioforger.anatomy import coronary_v2 as C

    network, placed = capture["lifted"], capture["placed"]
    mesh = {key: heart[key] for key in ("nodes", "cells", "labels", "triangles", "surface_ids")}
    mesh["nodes"] = np.asarray(placed, float)
    x, _wall, faces, _dual = coronary_atlas.surface_arrays(mesh)
    envelope = coronary_atlas.Envelope(x, faces)
    arcs = C.junction_arcs_mm(network)
    edges = list(network.segments.values())
    samples = {}
    for edge in edges:
        points = np.asarray(edge.points_m, float)
        length = float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum()) * 1e3
        count = max(2, int(np.ceil(length / SAMPLE_MM)) + 1)
        station = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
        target = np.linspace(0.0, station[-1], count)
        dense = np.column_stack([np.interp(target, station, points[:, j]) for j in range(3)])
        distance = np.fromiter(
            (envelope.distance.EvaluateFunction(q) for q in dense * 1e3), float, count
        )
        samples[edge.id] = (arcs[edge.upstream] + np.linspace(0.0, length, count), distance)
    report = {}
    for root in (e for e in edges if e.upstream in C.OSTIUM_JUNCTIONS.values()):
        arc, distance = samples[root.id]
        first = min(C._first_exit(distance < 0), len(arc) - 1)  # all inside: the whole segment
        opening = float(arc[first] - arc[0] + C.OSTIUM_FREE_MM)
        members, frontier = {root.id}, {root.downstream}
        while frontier:
            nxt = {e.downstream for e in edges if e.upstream in frontier and e.id not in members}
            members |= {e.id for e in edges if e.upstream in frontier}
            frontier = nxt
        inside, near, count, least, where = 0, 0, 0, np.inf, None
        for edge in edges:
            if edge.id not in members:
                continue
            arc, distance = samples[edge.id]
            beyond = (arc <= C.WINDOW_ARC_MM) & (arc - arcs[root.upstream] > opening)
            if not beyond.any():
                continue
            d = distance[beyond]
            inside += int((d < 0).sum())
            near += int((d < margin_mm).sum())
            count += int(beyond.sum())
            if d.min() < least:
                least, where = float(d.min()), edge.id
        report[root.id] = {
            "ostium_opening_length_mm": opening,
            "length_inside_native_beyond_ostium_mm": inside * SAMPLE_MM,
            "samples_inside_native_beyond_ostium": inside,
            "samples_nearer_than_margin": near,
            "samples_checked": count,
            "min_centreline_distance_beyond_ostium_mm": None if np.isinf(least) else least,
            "at_segment": where,
            "margin_mm": margin_mm,
        }
    return {
        "evaluated": True,
        "frame": "the fit's heart scale; envelope of the mesh, CPU; the fit's GPU raster differs",
        "trees": report,
        "note": "gate: coronary_qa.ostial_passage_criterion (2.0 mm inside native)",
    }


WINDOW_MM = 80.0
"""Path length from the root over which the clearance is reported (the fit's clearing window)."""
