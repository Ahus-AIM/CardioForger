"""Extend terminal tubes along uncovered ventricular epicardium in their preliminary bed."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from . import contract, coronary_course, label_interfaces
from .tetmesh import face_keys


class VentricularSurface:
    def __init__(self, mesh, dual):
        xyz = mesh["nodes"] * 1000
        wall = mesh["triangles"][mesh["surface_ids"] == contract.EPICARDIUM]
        keys = face_keys(wall, len(xyz))
        surface = np.isin(face_keys(dual.boundary_nodes, len(xyz)), keys)
        surface &= np.isin(mesh["labels"][dual.boundary_cells], label_interfaces.VENTRICULAR)
        nodes, faces = np.unique(dual.boundary_nodes[surface], return_inverse=True)
        self.points = xyz[nodes]
        tri = faces.reshape(-1, 3)
        self.faces = tri
        self.cells = dual.boundary_cells[surface]
        edge = np.unique(np.sort(tri[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0)
        lengths = np.linalg.norm(self.points[edge[:, 0]] - self.points[edge[:, 1]], axis=1)
        self.edges = edge
        self.lengths = lengths
        self.lookup = cKDTree(self.points)
        self.centres = self.points[tri].mean(1)
        self.area = (
            np.linalg.norm(
                np.cross(
                    self.points[tri[:, 1]] - self.points[tri[:, 0]],
                    self.points[tri[:, 2]] - self.points[tri[:, 0]],
                ),
                axis=1,
            )
            / 2
        )


def _join(curve, tangent, envelope, wall, inlet_gap, neighbours, other_routes):
    """Round the continuation into the original tangent and recheck the outer wall."""
    points = curve[:, :3].copy()
    root = points[0].copy()
    s = coronary_course.arc(points)
    transition = min(max(5.0, 6 * curve[0, 3]), 0.5 * s[-1])
    weight = np.maximum(1 - s / transition, 0) ** 2
    points += weight[:, None] * (root + s[:, None] * tangent - points)
    for _ in range(3):
        distance, normal = envelope.query(points)
        correction = np.maximum(curve[:, 3] + wall + min(0.08, inlet_gap) - distance, 0)
        correction[0] = 0
        points += normal * correction[:, None]
    samples = np.linspace(points[:-1], points[1:], 7).reshape(-1, 3)
    widths = np.linspace(curve[:-1, 3], curve[1:, 3], 7).ravel()
    if np.min(envelope.query(samples)[0] - widths - wall) < -0.002:
        return None
    tree, radii = neighbours
    distances, idx = tree.query(samples)
    away = np.linalg.norm(samples - root, axis=1) > 6
    if (distances[away] < radii[idx[away]] + widths[away] + 2 * wall).any():
        return None
    if other_routes is not None:
        foreign, foreign_radii = other_routes
        nearby = foreign.query_ball_point(samples, widths + 2 * wall + foreign_radii.max() + 0.05)
        for point, width, indices in zip(samples, widths, nearby, strict=True):
            ids = np.asarray(indices, dtype=int)
            if np.any(
                np.linalg.norm(foreign.data[ids] - point, axis=1)
                < width + foreign_radii[ids] + 2 * wall + 0.05
            ):
                return None
    return np.column_stack([points, curve[:, 3]])


def _extension(
    course, widths, bed, surface, neighbours, envelope, wall, gap, smooth, bend, other_routes=None
):
    if not np.any(bed):
        return None
    tip = course[-1]
    tangent = tip - course[max(0, len(course) - 5)]
    tangent /= max(np.linalg.norm(tangent), 1e-9)
    pts = surface.points
    tip_radius = widths[-1]
    inlet_gap = float(envelope.query(tip[None])[0][0] - tip_radius - wall)
    distances, near = neighbours[0].query(pts)
    free = distances - neighbours[1][near] - tip_radius - 2 * wall
    offset = pts - tip
    norm = np.linalg.norm(offset, axis=1)
    heading = offset @ tangent / np.maximum(norm, 1e-8)
    # Existing arteries are expensive to follow or cross. Leave the current tip in its
    # forward half-plane, then follow the connected ventricular surface around the heart.
    penalty = 1 + 8 * np.maximum(3 - free, 0) * np.minimum(norm / 8, 1)
    penalty += 7 * np.maximum(0.45 - heading, 0) * np.exp(-norm / 12)
    a, b = surface.edges.T
    weight = surface.lengths * (penalty[a] + penalty[b]) / 2
    graph = coo_matrix(
        (np.r_[weight, weight], (np.r_[a, b], np.r_[b, a])), shape=(len(pts), len(pts))
    ).tocsr()
    _, start = surface.lookup.query(tip)
    costs, pred = dijkstra(graph, indices=start, return_predecessors=True)
    triangles = surface.faces[bed]
    centres = surface.centres[bed]
    # Score a cluster of exposed faces by its area, available room and cost of reaching it.
    candidates = triangles[np.arange(len(triangles)), costs[triangles].argmin(1)]
    own = cKDTree(course).query(centres)[0]
    clearance = neighbours[0].query(centres)[0]
    demand = np.minimum(own, clearance)
    valid = np.isfinite(costs[candidates]) & (norm[candidates] > 9) & (heading[candidates] > -0.35)
    if not valid.any():
        return None
    target_points = centres[valid]
    target_nodes = candidates[valid]
    demand = demand[valid]
    mass = surface.area[bed][valid] * np.maximum(demand - 4, 0)
    nearby = cKDTree(target_points).query_ball_point(target_points, 8.0)
    scores = (
        np.array([mass[ix].sum() for ix in nearby]) / np.maximum(costs[target_nodes], 8) ** 0.45
    )
    tried = []
    for j in np.argsort(-scores):
        target = target_nodes[j]
        if scores[j] <= 0 or len(tried) >= 4:
            break
        if any(np.linalg.norm(pts[target] - old) < 7 for old in tried):
            continue
        tried.append(pts[target])
        nodes = [target]
        while nodes[-1] != start:
            nodes.append(pred[nodes[-1]])
        raw = np.vstack([tip, pts[nodes[::-1]]])
        s = coronary_course.arc(raw)
        keep = np.r_[True, np.diff(s) > 1e-6]
        raw, s = raw[keep], s[keep]
        # Model a taper into the bed; the truncated CT does not resolve distal calibre.
        length = min(s[-1], max(18, min(65, 48 * np.sqrt(tip_radius))))
        if length < 10:
            continue
        along = np.linspace(0, length, int(np.ceil(length)) + 1)
        guide = np.column_stack([np.interp(along, s, c) for c in raw.T])
        radius = tip_radius * np.exp(-np.log(2) * along / length)
        curve = coronary_course.lateral_course(
            guide, radius, tip, neighbours, envelope, wall, gap, smooth, bend, inlet_gap=inlet_gap
        )
        if curve is None:
            continue
        arc = coronary_course.arc(curve[:, :3])
        local = curve[min(np.searchsorted(arc, 3), len(curve) - 1), :3] - tip
        if local @ tangent < 0.05 * np.linalg.norm(local):
            continue
        if np.linalg.norm(curve[-1, :3] - guide[-1]) > 6:
            continue
        joined = _join(curve, tangent, envelope, wall, inlet_gap, neighbours, other_routes)
        if joined is not None:
            return joined
    return None


def _obstacles(trees, host):
    samples, widths, foreign = [], [], []
    for tree in trees:
        xyz = np.asarray(tree["points_lps_mm"])
        routes = list(zip(tree["branches"], tree["branch_radius_mm"], strict=True))
        routes.extend(
            (a["nodes"], a["widths"]) for a in tree.get("coverage_branches", []) if "nodes" in a
        )
        for route, rr in routes:
            p = xyz[route]
            w = np.linspace(rr[:-1], rr[1:], 3).ravel()
            samples.append(np.linspace(p[:-1], p[1:], 3).reshape(-1, 3))
            widths.append(w)
            foreign.append(np.full(len(w), route is not host))
    points, radii, mask = np.vstack(samples), np.concatenate(widths), np.concatenate(foreign)
    return (cKDTree(points), radii), (cKDTree(points[mask]), radii[mask])


def extend(mesh, dual, trees, owners, envelope, wall, gap, smooth, bend):
    surface = VentricularSurface(mesh, dual)
    for tree in trees:
        tree["terminal_extensions_mm"] = {}
    # Extend wider truncated conduits first. Leaves retain their existing anatomical IDs.
    leaves = sorted(
        (
            (w[-1], side, k)
            for side, t in enumerate(trees)
            for k, (segment, w) in enumerate(zip(t["segments"], t["branch_radius_mm"], strict=True))
            if not segment["children"]
        ),
        reverse=True,
    )
    for _, side, k in leaves:
        tree = trees[side]
        path = tree["branches"][k]
        widths = tree["branch_radius_mm"][k]
        coords = np.asarray(tree["points_lps_mm"])[path]
        neighbours, other_routes = _obstacles(trees, path)
        seg = tree["segments"][k]
        curve = _extension(
            coords,
            widths,
            owners[surface.cells] == seg["id"],
            surface,
            neighbours,
            envelope,
            wall,
            gap,
            smooth,
            bend,
            other_routes,
        )
        if curve is None:
            continue
        start = len(tree["points_lps_mm"])
        path.extend(range(start, start + len(curve) - 1))
        tree["points_lps_mm"].extend(curve[1:, :3].tolist())
        tree["radius_mm"].extend(curve[1:, 3].tolist())
        widths.extend(curve[1:, 3].tolist())
        tree["terminal_extensions_mm"][seg["course"]] = float(coronary_course.arc(curve[:, :3])[-1])

    fill_uncovered(surface, trees, envelope, wall, gap, smooth, bend)


def fill_uncovered(surface, trees, envelope, wall, gap, smooth, bend):
    """Add local daughters where a visible upstream course passes an underserved wall patch."""
    samples = []
    hosts = []
    occupied = []
    for side, tree in enumerate(trees):
        tree["coverage_branches"] = []
        points = np.asarray(tree["points_lps_mm"])
        for k, (seg, path) in enumerate(zip(tree["segments"], tree["branches"], strict=True)):
            p = points[path]
            if not seg["children"]:
                samples.extend(p)
                continue
            # Use side branches off existing epicardial trunks. Keep clear of all forks,
            # the aortic passage and any explicitly embedded myocardial bridge.
            s = coronary_course.arc(p)
            eligible = (s > 5) & (s[-1] - s > 5)
            if seg["parent"] is None:
                eligible &= s > tree["root_wall_length_mm"] + 5
            if tree.get("bridge") and seg["course"] == "LAD":
                eligible &= (np.asarray(path) < tree["bridge"]["first_node"]) | (
                    np.asarray(path) > tree["bridge"]["last_node"]
                )
            for j in np.flatnonzero(eligible):
                hosts.append((side, k, j))
                occupied.append(p[j])
    if not hosts:
        return
    sites = surface.centres
    host_dist, which = cKDTree(occupied).query(sites)
    spacing = np.sqrt(
        surface.area.sum() / (np.pi * sum(not s["children"] for t in trees for s in t["segments"]))
    )
    available = np.ones(len(sites), dtype=bool)
    # Each successful route must cover a distinct patch. Limit extra courses per primary trunk.
    used = set()
    for _ in range(6 * len(trees)):
        pending = cKDTree(samples).query(sites)[0]
        score = np.minimum(pending, 45) - np.maximum(host_dist - 16, 0)
        eligible = available & (pending > spacing) & (host_dist > 6) & (host_dist < 40)
        choices = np.flatnonzero(eligible)
        if not len(choices):
            break
        target = choices[np.argmax(score[choices])]
        centre = sites[target]
        nearby = np.linalg.norm(sites - centre, axis=1) < 12
        available[nearby] = False
        side, k, j = hosts[which[target]]
        tree = trees[side]
        seg = tree["segments"][k]
        if (side, seg["course"]) in used:
            continue
        path = tree["branches"][k]
        p = np.asarray(tree["points_lps_mm"])[path]
        root = p[j]
        direction = centre - root
        normal = envelope.query(root[None])[1][0]
        direction -= normal * np.dot(direction, normal)
        direction /= max(np.linalg.norm(direction), 1e-8)
        host_direction = p[j + 1] - p[j - 1]
        host_direction /= np.linalg.norm(host_direction)
        if abs(np.dot(host_direction, direction)) > 0.9:
            continue
        width = float(tree["branch_radius_mm"][k][j]) * 0.57
        obs, foreign = _obstacles(trees, path)
        curve = _extension(
            np.vstack([root - direction * 2, root]),
            [width, width],
            nearby,
            surface,
            obs,
            envelope,
            wall,
            gap,
            smooth,
            bend,
            foreign,
        )
        if curve is None:
            continue
        # Require new epicardial coverage before introducing another takeoff.
        gain = pending[nearby] - cKDTree(curve[:, :3]).query(sites[nearby])[0]
        if np.average(gain, weights=surface.area[nearby]) < 5:
            continue
        start = len(tree["points_lps_mm"])
        tree["points_lps_mm"].extend(curve[1:, :3].tolist())
        tree["radius_mm"].extend(curve[1:, 3].tolist())
        tree["coverage_branches"].append(
            dict(
                host=seg["course"],
                source=path[j],
                nodes=[path[j], *range(start, start + len(curve) - 1)],
                widths=curve[:, 3].tolist(),
            )
        )
        samples.extend(curve[:, :3])
        used.add((side, seg["course"]))
    for tree in trees:
        if not tree["coverage_branches"]:
            continue
        ids = {s["id"]: i for i, s in enumerate(tree["segments"])}
        paths = []
        widths = []
        for course in tree["courses"]:
            path = []
            width = []
            for edge in course["edges"]:
                j = ids[edge]
                start = int(bool(path))
                path.extend(tree["branches"][j][start:])
                width.extend(tree["branch_radius_mm"][j][start:])
            paths.append(path)
            widths.append(width)
        for addition in tree["coverage_branches"]:
            paths.append(addition.pop("nodes"))
            widths.append(addition.pop("widths"))
        tree["branches"], tree["branch_radius_mm"] = paths, widths
        del tree["segments"], tree["courses"]
