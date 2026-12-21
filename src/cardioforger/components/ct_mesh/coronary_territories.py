"""Assign synthetic ventricular supply labels on the tetrahedral myocardial wall."""

from itertools import count, pairwise

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree
from scipy.special import logsumexp

from . import contract, label_interfaces
from .tetmesh import face_keys

# Stable graph order in the calibrated atlas. Parents supply the union of their daughters.
BRANCH_NAMES = (
    ("RCA", "Right coronary"),
    ("RM", "Right marginal"),
    ("dRCA", "Distal right coronary"),
    ("LM", "Left main"),
    ("LCx", "Circumflex"),
    ("LAD", "Anterior descending"),
)
UNASSIGNED = 255


def split_at_takeoffs(tree, side, extra_ids):
    """Create maximal graph edges. Every takeoff is an endpoint on the host artery."""
    paths = tree["branches"]
    widths = tree.get("branch_radius_mm")
    starts = {path[0] for path in paths}
    branches = []
    radii = []
    segments = []
    courses = []
    family_counts = {}
    additions = tree.get("coverage_branches", [])
    small = tree.get("small_parents", [])
    first_small = len(paths) - len(small)
    first_local = first_small - len(additions)
    for i, path in enumerate(paths):
        if i < 3:
            key, name = BRANCH_NAMES[3 * side + i]
        elif i >= first_small:
            parent = courses[small[i - first_small]]
            family = parent["label"] + ".s"
            family_counts[family] = family_counts.get(family, 0) + 1
            key = family + str(family_counts[family])
            name = parent["name"] + f" small branch {family_counts[family]}"
        elif i >= first_local:
            host = additions[i - first_local]["host"]
            key = host + ".local"
            name = next(c["name"] for c in courses if c["label"] == host) + " local branch"
        elif i >= 3 + len(tree["lateral_parents"]):
            host = tree["distal_parents"][i - 3 - len(tree["lateral_parents"])]
            key = courses[host]["label"] + ".b"
            name = courses[host]["name"] + " distal branch"
        else:
            host = 3 * side + tree["lateral_parents"][i - 3]
            family, title = {4: ("OM", "Obtuse marginal"), 5: ("D", "Diagonal")}.get(
                host, (BRANCH_NAMES[host][0] + "b", BRANCH_NAMES[host][1] + " branch")
            )
            family_counts[family] = family_counts.get(family, 0) + 1
            key = f"{family}{family_counts[family]}"
            name = f"{title} {family_counts[family]}"
        cuts = [0, *[j for j in range(1, len(path) - 1) if path[j] in starts], len(path) - 1]
        course_ids = []
        for j, (a, b) in enumerate(pairwise(cuts)):
            edge = 3 * side + i if j == 0 and i < 3 else next(extra_ids)
            if edge >= UNASSIGNED:
                raise ValueError("Too many coronary segments for territory encoding")
            course_ids.append(edge)
            branches.append(path[a : b + 1])
            if widths is not None:
                radii.append(widths[i][a : b + 1])
            if len(cuts) > 2:
                position = (
                    "proximal" if j == 0 else "distal" if j == len(cuts) - 2 else f"middle {j}"
                )
                label = f"{key}.{j + 1}"
                title = f"{name} ({position})"
            else:
                label, title = key, name
            segments.append(dict(id=edge, label=label, name=title, course=key))
        courses.append(dict(label=key, name=name, edges=course_ids))
    ending = {path[-1]: meta["id"] for meta, path in zip(segments, branches, strict=True)}
    children = {s["id"]: [] for s in segments}
    for meta, path in zip(segments, branches, strict=True):
        parent = ending.get(path[0])
        meta["parent"] = parent
        if parent is not None:
            children[parent].append(meta["id"])

    def terminals(edge):
        return (
            sorted(leaf for child in children[edge] for leaf in terminals(child))
            if children[edge]
            else [edge]
        )

    for meta in segments:
        edge = meta["id"]
        meta["children"] = children[edge]
        meta["supplied_leaf_ids"] = terminals(edge)
    tree.update(branches=branches, segments=segments, courses=courses)
    if widths is not None:
        tree["branch_radius_mm"] = radii


def lumen_shares(tree):
    """Split the tree's relative supply at each fork using its daughters' inlet calibres."""
    segments = tree["segments"]
    radii = tree.get("branch_radius_mm")
    if radii is None:
        return {}
    # Proximal diameter scales approximately with supplied mass to the power 0.41
    # in coronary casts (doi:10.1152/japplphysiol.01261.2007). We assume uniform density.
    capacity = {}
    for segment, widths in zip(segments, radii, strict=True):
        radius = float(np.median(widths[:3]))
        if not np.isfinite(radius) or radius <= 0:
            raise ValueError("Terminal supply needs positive finite inlet radii")
        capacity[segment["id"]] = radius**2.4
    feeds = {s["id"]: s["children"] for s in segments}
    shares = {}

    def distribute(siblings, volume):
        total = sum(capacity[i] for i in siblings)
        for i in siblings:
            share = volume * capacity[i] / total
            if feeds[i]:
                distribute(feeds[i], share)
            else:
                shares[i] = share

    distribute([s["id"] for s in segments if s["parent"] is None], 1.0)
    return shares


def calibre_partition(distances, volumes, shares, direct):
    """Balance local tissue-path distances with a soft volume preference at each leaf."""
    cost = np.log(np.maximum(distances, 1e-8))
    # Extra distance past a nearer terminal costs real traversal of myocardial tissue.
    # Use the characteriztic radius of one bed as the length scale, in millimetres.
    spacing_mm = np.cbrt(1000 * volumes.sum() / len(shares))
    shortest = distances.min(0)
    if direct is None:
        # A provisional bed suggests where a truncated outlet could extend.
        cost += np.maximum((distances - shortest) / spacing_mm - 0.5, 0.0) ** 2
    else:
        # Physical proximity alone can shortcut a cavity. Among tissue-accessible
        # alternatives prefer the near course, with room to share a local bed by calibre.
        accessible = distances <= np.maximum(1.6 * spacing_mm, 1.5 * shortest + 0.75 * spacing_mm)
        nearest = np.where(accessible, direct, np.inf).min(0)
        local = accessible & (direct <= 1.2 * nearest + 0.45 * spacing_mm)
        local |= (direct <= 1.5 * spacing_mm) & np.isfinite(distances)
        cost[~local] = np.inf
        cost += np.maximum((direct - nearest) / spacing_mm - 0.5, 0.0) ** 2
    mass = volumes / volumes.sum()
    log_share = np.log(shares)
    location = np.arange(len(mass))

    def objective(preference):
        adjusted = preference[:, None] - cost
        owner = adjusted.argmax(0)
        actual = np.bincount(owner, weights=mass, minlength=len(shares))
        expected = log_share - preference / 2
        norm = logsumexp(expected)
        # A twofold increase in geodesic reach permits the realised supply fraction
        # to fall by sqrt(2) relative to its calibre prediction, before renormalization.
        value = np.dot(mass, adjusted[owner, location]) + 2 * norm
        return value, actual - np.exp(expected - norm)

    result = minimize(
        objective,
        np.zeros(len(shares)),
        method="L-BFGS-B",
        jac=True,
        options={"ftol": 1e-10, "gtol": 1e-5},
    )
    return (cost - result.x[:, None]).argmin(0)


def reconnect_territories(owners, eligible, footprint, a, b, edges, seeds):
    """Attach isolated patches to a locally supplied bed across shared tissue faces."""
    same = eligible[a] & eligible[b] & (owners[a] == owners[b])
    shape = (len(owners), len(owners))
    graph = coo_matrix((edges[same], (a[same], b[same])), shape=shape).tocsr()
    n, labels = connected_components(graph, directed=False)
    attached = np.zeros(n, dtype=bool)
    for branch, cells in seeds.items():
        attached[labels[cells[owners[cells] == branch]]] = True
    floating = eligible & ~attached[labels]
    same_side = eligible[a] & eligible[b] & (footprint[a] == footprint[b])
    touch = same_side & (floating[a] | floating[b])
    start = np.unique(np.r_[a[touch & ~floating[a]], b[touch & ~floating[b]]])
    if len(start):
        graph = coo_matrix((edges[touch], (a[touch], b[touch])), shape=shape).tocsr()
        dist, _, source = dijkstra(
            graph, directed=False, indices=start, min_only=True, return_predecessors=True
        )
        fix = floating & np.isfinite(dist)
        owners[fix] = owners[source[fix]]
        floating[fix] = False
    return int(floating.sum())


def assign(mesh, trees, *, planning=False):
    """Partition ventricular tissue from its generated coronary supply tree.

    Costs start at coronary-to-epicardium distance and continue between face-adjacent
    ventricular tetrahedra. The labels describe the generated supply model.
    """
    cells = mesh["cells"]
    x = mesh["nodes"] * 1000
    labels = mesh["labels"]
    centres = x[cells].mean(1)
    ventricular = np.isin(labels, label_interfaces.VENTRICULAR)
    dual = label_interfaces.Dual(cells, len(x))
    wall = mesh["triangles"][mesh["surface_ids"] == contract.EPICARDIUM]
    keys = face_keys(wall, len(x))
    exterior = np.isin(face_keys(dual.boundary_nodes, len(x)), keys)
    use = exterior & ventricular[dual.boundary_cells]
    if not use.any():
        raise ValueError("Missing ventricular epicardial facets")
    candidates = dual.boundary_cells[use]
    lookup = cKDTree(x[dual.boundary_nodes[use]].mean(1))
    adj = ventricular[dual.a] & ventricular[dual.b]
    a, b = dual.a[adj], dual.b[adj]
    edges = np.linalg.norm(centres[a] - centres[b], axis=1)
    rows = [a, b]
    cols = [b, a]
    costs = [edges, edges]
    course_lookup = {}
    projected_seeds = {}
    reserved = set()
    leaf_ids = []
    names = {}
    share_by_id = {}
    sides = []
    assigned_ids = {s["id"] for tree in trees for s in tree.get("segments", [])}
    extra_ids = (i for i in count(6) if i not in assigned_ids)
    for side, tree in enumerate(trees):
        points = np.asarray(tree["points_lps_mm"])
        if "segments" not in tree:
            split_at_takeoffs(tree, side, extra_ids)
        share_by_id.update(lumen_shares(tree))
        for segment, path in zip(tree["segments"], tree["branches"], strict=True):
            if segment["children"]:
                continue
            branch = segment["id"]
            names[branch] = segment["label"]
            sides.append(side)
            coords = points[path]
            if branch in share_by_id and not planning:
                course_lookup[branch] = cKDTree(
                    np.linspace(coords[:-1], coords[1:], 5).reshape(-1, 3)
                )
            points_on_branch = coords[1:]
            seed = candidates[lookup.query(points_on_branch)[1]]
            offset = np.linalg.norm(points_on_branch - centres[seed], axis=1)
            unique, inverse = np.unique(seed, return_inverse=True)
            minimum = np.full(len(unique), np.inf)
            np.minimum.at(minimum, inverse, offset)
            # Give each terminal course one distinct epicardial source at its distal
            # footprint. Propagate from that source even for a short marginal branch.
            _, choices = lookup.query(points_on_branch[-1], k=min(64, len(candidates)))
            anchor = next(
                int(candidates[j]) for j in np.atleast_1d(choices) if candidates[j] not in reserved
            )
            reserved.add(anchor)
            if anchor in unique:
                minimum[unique == anchor] = 0.0
            else:
                unique = np.r_[unique, anchor]
                minimum = np.r_[minimum, 0.0]
            rows.append(np.full(len(unique), len(cells) + len(leaf_ids)))
            cols.append(unique)
            costs.append(minimum)
            leaf_ids.append(branch)
            projected_seeds[branch] = unique
    n = len(cells) + len(leaf_ids)
    graph = coo_matrix(
        (np.concatenate(costs), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)
    ).tocsr()
    dist = dijkstra(graph, indices=np.arange(len(cells), n))[:, : len(cells)]
    eligible = ventricular & np.isfinite(dist.min(0))
    owners = np.full(len(cells), UNASSIGNED, np.uint8)
    volumes = np.abs(label_interfaces.cell_volumes(x, cells)) / 1000
    branches = np.asarray(leaf_ids)
    side_index = np.asarray(sides)
    # Preserve the spatial footprint of the left and right coronary trees. Within each
    # footprint the feeding calibre weights distance through the actual myocardial wall.
    footprint = side_index[dist.argmin(0)]
    for side in np.unique(side_index):
        leaves = np.flatnonzero(side_index == side)
        bed = eligible & (footprint == side)
        if not bed.any():
            continue
        tissue_dist = dist[np.ix_(leaves, bed)]
        if all(branches[i] in share_by_id for i in leaves):
            shares = np.asarray([share_by_id[branches[i]] for i in leaves])
            direct = None
            if not planning:
                direct = np.array(
                    [course_lookup[branches[i]].query(centres[bed])[0] for i in leaves]
                )
            local = calibre_partition(tissue_dist, volumes[bed], shares, direct)
        else:
            local = tissue_dist.argmin(0)
        owners[bed] = branches[leaves[local]]
    seedless = (
        reconnect_territories(owners, eligible, footprint, a, b, edges, projected_seeds)
        if share_by_id
        else 0
    )
    isolated = ventricular & ~eligible
    for label in label_interfaces.VENTRICULAR:
        missing = isolated & (labels == label)
        if missing.any():
            valid = np.flatnonzero(eligible & (labels == label))
            if not len(valid):
                raise ValueError("A whole ventricle has no territory seeds")
            nearest = cKDTree(centres[valid]).query(centres[missing])[1]
            owners[missing] = owners[valid[nearest]]
    report = {
        "model": "calibre and tissue-path distance" if share_by_id else "tissue-path distance",
        "within_tree_calibre_share": {names[i]: share for i, share in share_by_id.items()},
        "cells_in_reachable_beds_without_local_seed": seedless,
        "ventricular_cells": int(ventricular.sum()),
        "assigned_cells": int((owners != UNASSIGNED).sum()),
        "disconnected_cells_assigned_from_nearest_same_chamber": int(
            (ventricular & ~eligible).sum()
        ),
        "leaf_volume_ml": {
            names[i]: {
                name: float(volumes[(labels == label) & (owners == i)].sum(dtype=np.float64))
                for label, name in ((30, "RV"), (31, "LV"))
            }
            for i in leaf_ids
        },
    }
    if not all(np.any(owners == i) for i in leaf_ids):
        raise ValueError("A generated terminal artery has no myocardial territory")
    return owners, report
