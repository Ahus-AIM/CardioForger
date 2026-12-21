"""Generate epicardial daughter branches and fine terminal courses."""

import numpy as np
from scipy.spatial import cKDTree

from .coronary_course import arc


def _unit(vector):
    return vector / np.maximum(np.linalg.norm(vector, axis=-1, keepdims=True), 1e-10)


def _candidate(root, tangent, normal, angle, donor, width, env, wall, gap, rng):
    """Transport a donor's smooth turning profile over the recipient surface."""
    donor_line = np.asarray(donor["line"])
    donor_tangent = _unit(np.gradient(donor_line, axis=0))
    axis = _unit(np.cross(donor_tangent[0], donor_tangent[-1]))
    turns = np.cross(donor_tangent[:-1], donor_tangent[1:]) @ axis
    turns = np.clip(np.cumsum(turns), -0.65, 0.65)
    length = rng.uniform(13, 23) * np.clip(np.sqrt(width), 0.7, 1.3)
    stations = np.linspace(0, length, int(np.ceil(length)) + 1)
    profile = np.minimum.accumulate(donor["radius"])
    radius = width * np.interp(
        stations / length, np.linspace(0, 1, len(profile)), profile / profile[0]
    )
    headings = np.interp(stations / length, np.linspace(0, 1, len(turns) + 1), np.r_[0, turns])
    direction = _unit(tangent - np.dot(tangent, normal) * normal)
    direction = direction * np.cos(angle) + np.cross(normal, direction) * np.sin(angle)
    points = [root]
    root_height = env.query(root[None])[0][0]
    for j, ds in enumerate(np.diff(stations), 1):
        direction = _unit(direction - np.dot(direction, normal) * normal)
        delta = headings[j] - headings[j - 1]
        direction = direction * np.cos(delta) + np.cross(normal, direction) * np.sin(delta)
        point = points[-1] + direction * ds
        height = radius[j] + wall + gap
        height += (root_height - width - wall - gap) * np.exp(-stations[j] / 3.5)
        for _ in range(3):
            distance, normals = env.query(point[None])
            normal = normals[0]
            point = point + normal * np.clip(height - distance[0], -0.9, 0.9)
        points.append(point)
    return np.asarray(points), radius


def _neighbors(trees, tree, host):
    """Sample existing tubes and mark the parent so the two walls may meet at the takeoff."""
    coords, widths, parent = [], [], []
    for other in trees:
        points = np.asarray(other["points_lps_mm"])
        for k, path in enumerate(other["branches"]):
            p = points[path]
            r = np.asarray(other["branch_radius_mm"][k])
            for f in (0, 0.5, 1):
                coords.append((1 - f) * p[:-1] + f * p[1:])
                widths.append((1 - f) * r[:-1] + f * r[1:])
                parent.append(np.full(len(p) - 1, other is tree and k == host))
    return cKDTree(np.vstack(coords)), np.concatenate(widths), np.concatenate(parent)


def _route(root, tangent, donor, width, env, wall, gap, neighbors, rng):
    lookup, neighbor_width, parent = neighbors
    collar = parent & (np.linalg.norm(lookup.data - root, axis=1) < 6)
    normal = env.query(root[None])[1][0]
    sign = rng.choice([-1, 1])
    for angle in (48, -48, 65, -65, 78, -78, 32, -32):
        points, widths = _candidate(
            root, tangent, normal, np.deg2rad(sign * angle), donor, width, env, wall, gap + 0.4, rng
        )
        sample = np.linspace(points[:-1], points[1:], 5).reshape(-1, 3)
        rw = np.linspace(widths[:-1], widths[1:], 5).ravel()
        if np.min(env.query(sample)[0] - rw - wall) < 0.025:
            continue
        nearby = lookup.query_ball_point(sample, rw + neighbor_width.max() + 2 * wall + 0.12)
        for point, radius, indices in zip(sample, rw, nearby, strict=True):
            ix = np.asarray(indices, dtype=int)
            if np.linalg.norm(point - root) < 5.5:
                ix = ix[~collar[ix]]
            if np.any(
                np.linalg.norm(lookup.data[ix] - point, axis=1)
                < radius + neighbor_width[ix] + 2 * wall + 0.12
            ):
                break
        else:
            return points, widths
    return None


def grow(trees, atlas, envelope, wall, gap, seed):
    """Visit a frozen set of tips once. Preserve the extant distal continuation at each fork."""
    rng = np.random.default_rng(np.random.SeedSequence([7 if seed is None else seed, 1]))
    _grow_generation(trees, atlas, envelope, wall, gap, rng, fine=False)


def _grow_generation(trees, atlas, envelope, wall, gap, rng, *, fine):
    for tree, entry in zip(trees, atlas["sides"], strict=True):
        donors = [branch for group in entry.get("donor_laterals", []) for branch in group]
        parents = tree.setdefault("small_parents" if fine else "distal_parents", [])
        if not donors:
            continue
        paths = tree["branches"]
        starts = {path[0] for path in paths}
        hosts = [i for i, path in enumerate(paths) if path[-1] not in starts]
        for host in hosts:
            path = paths[host]
            xyz = np.asarray(tree["points_lps_mm"])
            radius = np.asarray(tree["branch_radius_mm"][host])
            first = max(j for j, node in enumerate(path) if j == 0 or node in starts)
            bridge = tree["bridge"]
            if bridge and bridge["last_node"] in path:
                first = max(first, path.index(bridge["last_node"]))
            coords = xyz[path]
            stations = arc(coords)
            available = stations[-1] - stations[first]
            if available < (9 if fine else 2) or len(path) - first < 3:
                continue
            sites = range(first + 1, len(path) - 1)
            neighbors = _neighbors(trees, tree, host)
            donor = donors[rng.integers(len(donors))]
            ratio = rng.uniform(0.48, 0.68)
            tried = set()
            for fraction in (rng.uniform(0.4, 0.6), 0.72, 0.32, 0.84):
                target = stations[first] + fraction * available
                site = min(sites, key=lambda j: abs(stations[j] - target))
                if site in tried:
                    continue
                tried.add(site)
                if fine and (radius[site] < 0.16 or stations[site] - stations[first] < 3.5):
                    continue
                tangent = _unit(coords[site + 1] - coords[site - 1])
                curve = _route(
                    coords[site],
                    tangent,
                    donor,
                    radius[site] * ratio,
                    envelope,
                    wall,
                    gap,
                    neighbors,
                    rng,
                )
                if curve is None:
                    continue
                points, widths = curve
                start = len(xyz)
                paths.append([path[site], *range(start, start + len(points) - 1)])
                tree["points_lps_mm"].extend(points[1:].tolist())
                tree["radius_mm"].extend(widths[1:].tolist())
                tree["branch_radius_mm"].append(widths.tolist())
                parents.append(host)
                break


def complete_terminals(trees, atlas, envelope, wall, gap, seed):
    """Branch the fitted distal beds twice, then taper only beyond each final takeoff."""
    for tree in trees:
        if "courses" in tree:
            # Reach planning may leave a tree split into selectable edges.
            by_id = {seg["id"]: i for i, seg in enumerate(tree["segments"])}
            for key in ("branches", "branch_radius_mm"):
                edges = tree[key]
                tree[key] = [
                    [
                        v
                        for j, edge in enumerate(course["edges"])
                        for v in edges[by_id[edge]][int(j > 0) :]
                    ]
                    for course in tree["courses"]
                ]
            del tree["courses"], tree["segments"]
    rng = np.random.default_rng(np.random.SeedSequence([7 if seed is None else seed, 2]))
    for _ in range(2):
        _grow_generation(trees, atlas, envelope, wall, gap, rng, fine=True)
    for tree in trees:
        points = np.asarray(tree["points_lps_mm"])
        starts = {branch[0] for branch in tree["branches"]}
        for path, radii in zip(tree["branches"], tree["branch_radius_mm"], strict=True):
            if path[-1] in starts:
                continue
            last_fork = max(i for i, node in enumerate(path) if node in starts)
            distance = arc(points[path])
            first = max(last_fork, int(np.searchsorted(distance, distance[-1] - 18)))
            first = min(first, len(path) - 2)
            span = distance[-1] - distance[first]
            if span <= 0:
                raise ValueError("Coincident terminal coronary stations")
            u = (distance[first:] - distance[first]) / span
            # A finite terminal represents the resolution limit of the surface tree.
            # Preserve narrower native tips and the lumen at the final takeoff.
            tip = min(0.09, 0.32 * radii[first], radii[-1])
            profile = radii[first] + (tip - radii[first]) * (u * u * (3 - 2 * u))
            radii[first:] = np.minimum.accumulate(np.minimum(profile, radii[first:])).tolist()
            for node, radius in zip(path[first + 1 :], radii[first + 1 :], strict=True):
                tree["radius_mm"][node] = radius
