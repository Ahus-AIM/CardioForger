"""Source-indexed local corrections after the ordinary coronary seat, in LPS millimetres."""

from itertools import pairwise

import numpy as np
from scipy.optimize import minimize
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from . import coronary_graph as G
from . import coronary_terminal as T


def daughter_paths(tree, raw, *, side, labels, spacing_mm):
    """Resolve named source daughter segments onto the stock resampled artery graph."""
    original, _ = G.graphs_from_tree_json(tree)
    reconstructed = G.resample(original, spacing_mm)
    if any(
        not np.array_equal(getattr(reconstructed, key), getattr(raw, key))
        for key in ("points", "radius", "edges")
    ):
        raise ValueError("local seating recipe does not match the generated arterial graph")
    split, next_node = {}, len(original.points)
    for i, j in original.edges:
        length = np.linalg.norm(original.points[i] - original.points[j])
        count = max(int(np.ceil(length / spacing_mm)) - 1, 0)
        split[i, j] = np.arange(next_node, next_node + count)
        next_node += count
    offsets = np.r_[0, np.cumsum([len(t["points_lps_mm"]) for t in tree["trees"]])]
    (tree_id,) = [i for i, t in enumerate(tree["trees"]) if t["side"] == side]
    selected = tree["trees"][tree_id]
    paths = []
    for label in labels:
        (branch,) = [
            indices
            for segment, indices in zip(selected["segments"], selected["branches"], strict=True)
            if segment["label"] == label
        ]
        branch = np.asarray(branch) + offsets[tree_id]
        path = [branch[0]]
        for i, j in pairwise(branch):
            path.extend(split[i, j] if i < j else split[j, i][::-1])
            path.append(j)
        paths.append(np.asarray(path))
    if len(paths) != 2 or paths[0][0] != paths[1][0] or np.intersect1d(*paths).size != 1:
        raise ValueError("arterial correction requires two distinct daughters of one source fork")
    return paths


def blend_bore_transitions(raw, seated, openings, transitions):
    """Extend the pinned-to-free transition with zero endpoint slope and curvature."""
    bores = [opening for opening in openings if opening["kind"] == "bore"]
    points = seated.points.copy()
    claimed = set()
    for adjustment in transitions:
        bore_index = adjustment["bore_index"]
        if not 0 <= bore_index < len(bores):
            raise ValueError("local seating recipe does not identify a measured venous bore")
        opening = bores[bore_index]
        start, width = adjustment["start_mm"], adjustment["width_mm"]
        if not np.isfinite([start, width]).all() or start < 0 or width <= 0:
            raise ValueError("local venous transition requires a finite positive arc interval")
        prm = T.TerminalRuleParameters()
        end = T.opening_end(raw, opening, prm)
        ids, arc = T._chain_from_end(
            raw, end, start + width + prm.span_mm + 1, through_branches=False
        )
        if arc[-1] < start + width or claimed.intersection(ids):
            raise ValueError("local venous transitions must fit distinct source courses")
        claimed.update(ids)
        fraction = np.clip((arc - start) / width, 0, 1)
        blend = fraction**3 * (10 - 15 * fraction + 6 * fraction**2)
        changed = fraction < 1
        rows = ids[changed]
        points[rows] = raw.points[rows] + blend[changed, None] * (points[rows] - raw.points[rows])
    return G.Graph(points, seated.radius, seated.edges)


def separate_daughters(raw, artery, vein, field, paths, *, active_arc_mm, stretch, log):
    """Separate two proximal arterial courses while retaining the fork and rest of the graph."""
    if not np.isfinite(active_arc_mm) or active_arc_mm <= 0:
        raise ValueError("arterial separation requires a finite positive active arc")
    radius, points, n = artery.radius, artery.points, len(artery.points)
    joined = np.vstack([points, vein.points])
    radii = np.r_[radius, vein.radius]
    degree = np.bincount(artery.edges.ravel(), minlength=n)
    arcs = [
        np.r_[0, np.cumsum(np.linalg.norm(np.diff(points[path], axis=0), axis=1))] for path in paths
    ]
    active = np.unique(
        np.concatenate(
            [
                path[(arc > 0.55) & (arc < active_arc_mm)]
                for path, arc in zip(paths, arcs, strict=True)
            ]
        )
    )
    active = active[degree[active] == 2]
    if not len(active):
        raise ValueError("arterial correction has no unpinned stations on its daughter arcs")
    set_mask = np.isin(np.arange(n), active)
    native_edges = artery.edges[set_mask[artery.edges].any(1)]
    raw_lengths = np.linalg.norm(
        raw.points[native_edges[:, 0]] - raw.points[native_edges[:, 1]], axis=1
    )
    old_lengths = np.linalg.norm(points[native_edges[:, 0]] - points[native_edges[:, 1]], axis=1)
    upper = np.maximum((1 + stretch) * raw_lengths, old_lengths)
    lower = np.minimum((1 - stretch) * raw_lengths, old_lengths)
    minimum_field = np.minimum(field(points[active]), radius[active])
    graph_dist = dijkstra(artery.adjacency(), indices=active, limit=15.0)
    pairs = cKDTree(points[active]).sparse_distance_matrix(
        cKDTree(joined), 2.0 * radii.max() + 4.0, output_type="ndarray"
    )
    i, j = active[pairs["i"]], pairs["j"]
    dis = pairs["v"]
    arterial = j < n
    geod = np.full(len(i), np.inf)
    geod[arterial] = graph_dist[pairs["i"][arterial], j[arterial]]
    sums = radii[i] + radii[j]
    siblings = (np.isin(i, paths[0]) & np.isin(j, paths[1])) | (
        np.isin(i, paths[1]) & np.isin(j, paths[0])
    )
    valid = ((geod > 3 * sums + 1) | (siblings & (geod > 3 * sums + 0.6))) & (dis < sums + 4.0)
    i, j, sums, siblings, dis = [p[valid] for p in (i, j, sums, siblings, dis)]
    if not siblings.any():
        raise ValueError("arterial correction has no separate daughter interfaces")
    pair_target = np.minimum(dis, sums)
    pair_target[siblings] = sums[siblings] - 0.18
    is_sibling_weight = np.where(siblings, 55.0, 100.0)
    eps = np.eye(3) * 0.02

    def objective(control, penalty, details=False):
        model = joined.copy()
        model[active] += control.reshape(-1, 3)
        derivative = np.zeros_like(model)
        delta = model[i] - model[j]
        separation = np.linalg.norm(delta, axis=1)
        short = np.maximum(pair_target - separation, 0)
        coeff = is_sibling_weight * penalty
        flow = -2 * coeff[:, None] * short[:, None] * delta / np.maximum(separation[:, None], 1e-9)
        np.add.at(derivative, i, flow)
        np.add.at(derivative, j, -flow)
        energy = float(coeff @ short**2)
        a, b = native_edges.T
        edge = model[a] - model[b]
        length = np.linalg.norm(edge, axis=1)
        error = length - np.clip(length, lower, upper)
        edge_weights = 400 * penalty / np.maximum(raw_lengths, 0.15) ** 2
        elastic = edge_weights * 2 * error / np.maximum(length, 1e-9)
        np.add.at(derivative, a, elastic[:, None] * edge)
        np.add.at(derivative, b, -elastic[:, None] * edge)
        energy += float(edge_weights @ error**2)
        shell = np.maximum(minimum_field - field(model[active]), 0)
        if shell.any():
            surface_grad = np.column_stack(
                [(field(model[active] + dx) - field(model[active] - dx)) / 0.04 for dx in eps]
            )
            derivative[active] -= (2 * 240 * penalty * shell)[:, None] * surface_grad
        energy += float(240 * penalty * (shell @ shell))
        displacement = model[:n] - points
        ddelta = displacement[a] - displacement[b]
        np.add.at(derivative, a, 15 * ddelta)
        np.add.at(derivative, b, -15 * ddelta)
        energy += float(7.5 * np.sum(ddelta**2) + 0.5 * (control @ control))
        if details:
            return model[:n], dict(
                outer_sibling_overlap_mm=float(np.max(sums[siblings] - separation[siblings])),
                new_foreign_contact_mm=float(np.max(short[~siblings], initial=0)),
                new_native_solid_penetration_mm=float(np.max(shell)),
                max_new_edge_strain=float(np.max(np.abs(error) / np.maximum(raw_lengths, 1e-9))),
                max_displacement_mm=float(np.max(np.linalg.norm(displacement, axis=1))),
            )
        return energy, (derivative[active].ravel() + control)

    control = np.zeros(3 * len(active))
    stats = []
    for penalty in (1, 8, 50):
        result = minimize(
            objective,
            control,
            args=(penalty,),
            jac=True,
            method="L-BFGS-B",
            bounds=[(-2.0, 2.0)] * len(control),
            options={"maxiter": 260, "ftol": 1e-11},
        )
        control = result.x
        moved, audit = objective(control, penalty, details=True)
        audit.update(penalty=penalty, iterations=result.nit, objective=result.fun)
        stats.append(audit)
        log("local arterial seating", audit)
    if (
        audit["outer_sibling_overlap_mm"] >= 0.30
        or audit["new_foreign_contact_mm"] >= 0.05
        or audit["new_native_solid_penetration_mm"] >= 0.05
        or audit["max_new_edge_strain"] >= 0.02
    ):
        raise ValueError(f"local arterial seating correction failed measured fit: {audit}")
    return G.Graph(moved, artery.radius, artery.edges), {
        "selected": audit,
        "trial": stats,
        "active_nodes": len(active),
    }
