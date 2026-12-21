"""Route a full-width coronary takeoff from the aortic lumen through neighboring outlets."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from cardioforger.components.ct_mesh.coronary_course import arc


def distances(envelope, points):
    return np.fromiter((envelope.distance.EvaluateFunction(q) for q in points), float, len(points))


def tract(points, source_radii, aorta, lumen, obstacles, wall, reference_floor):
    """Use the donor stem calibre along the entire route, including the ostial passage."""
    root, exit_point = points[:2]
    stations = np.linspace(0, 1, len(source_radii))

    def profile(coords):
        along = arc(coords)
        return np.interp(along / along[-1], stations, source_radii)

    # Most ostia have a direct passage. Keep the originally selected lumen point when clear.
    direct = np.linspace(
        root, exit_point, max(3, int(np.ceil(np.linalg.norm(exit_point - root) / 0.5)) + 1)
    )
    coords = np.vstack([direct, points[2:]])
    widths = profile(coords)
    if np.all(np.abs(distances(obstacles, direct)) >= widths[: len(direct)] + wall + 0.3):
        return coords, widths, arc(direct)[-1]

    # The lattice initializes the bend through the aortopulmonary groove. The continuous
    # fit subsequently uses the radius at each station on the emitted curve.
    spacing = 1.0
    extent = max(18.0, np.linalg.norm(root - exit_point) + 12)
    axis = np.arange(-np.ceil(extent), np.ceil(extent) + 1, spacing)
    grid = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3) + root
    grid = grid[np.linalg.norm(grid - root, axis=1) <= extent]
    clearance = reference_floor + wall
    ds = np.abs(distances(obstacles, grid))
    grid = grid[ds >= clearance + 0.10]
    grid = grid[distances(lumen, grid) >= 0.85 * clearance]
    if len(grid) < 16:
        raise ValueError("Too few exterior sites for a coronary takeoff")
    lookup = cKDTree(grid)
    a, b = lookup.query_pairs(spacing * np.sqrt(3) + 1e-8, output_type="ndarray").T
    length = np.linalg.norm(grid[a] - grid[b], axis=1)
    faces = aorta.faces.reshape(-1, 4)[:, 1:]
    centres = aorta.points[faces].mean(axis=1)
    roots = centres[np.linalg.norm(centres - root, axis=1) < min(extent, 24.0)]
    roots = roots[np.abs(distances(obstacles, roots)) >= source_radii[0] + wall + 0.12]
    if not len(roots):
        raise ValueError("No coronary-width ostium on this aortic root")
    distance, near = lookup.query(roots, k=6)
    ports = {}
    for c, ds, js in zip(roots, distance, near, strict=True):
        for d, j in zip(ds, js, strict=True):
            if d > 7:
                continue
            cost = d + 1.5 * np.linalg.norm(c - root)
            if j in ports and ports[j][0] <= cost:
                continue
            q = np.linspace(c, grid[j], 11)
            if (np.abs(distances(obstacles, q)) < source_radii[0] + wall + 0.1).any():
                continue
            if (np.diff(distances(lumen, q)) < -0.04).any():
                continue
            ports[j] = (cost, c)
    n = len(grid)
    srcs = np.fromiter(ports, int)
    edges = coo_matrix(
        (
            np.r_[length, length, [ports[j][0] for j in srcs]],
            (np.r_[a, b, np.full(len(srcs), n)], np.r_[b, a, srcs]),
        ),
        shape=(n + 1, n + 1),
    ).tocsr()
    cost, parent = dijkstra(edges, indices=n, return_predecessors=True)
    last_dist, ends = lookup.query(exit_point, k=16)
    for i in np.argsort(cost[ends] + last_dist):
        end = ends[i]
        if not np.isfinite(cost[end]):
            break
        last = np.linspace(grid[end], exit_point, 9)
        if np.abs(distances(obstacles, last)).min() < clearance:
            continue
        ids = [end]
        while parent[ids[-1]] != n:
            ids.append(parent[ids[-1]])
        initial = np.vstack([ports[ids[-1]][1], grid[ids[::-1]], exit_point])
        initial = initial[np.r_[True, np.linalg.norm(np.diff(initial, axis=0), axis=1) > 1e-7]]
        coords = np.vstack([initial, points[2:]])
        return coords, profile(coords), arc(initial)[-1]
    raise ValueError(
        f"No connected passage for a coronary radius of {clearance:.2f} mm "
        f"near aortic root {root.round(1).tolist()}"
    )


def fit_wall_clearance(curve, exit_id, obstacles, wall, reference_floor, *, floor_fraction=1.0):
    """Keep the outer proximal wall clear through curved grooves in the fitted anatomy.

    ``floor_fraction`` (1 = the reference lumen range as is) lets the proximal lumen follow a
    passage narrower than the smallest reference radius down to that fraction of it (recorded in
    the result)."""
    reference_floor = reference_floor * floor_fraction
    points, radius = curve[: exit_id + 1, :3], curve[: exit_id + 1, 3]
    before = radius.copy()
    segments = np.linalg.norm(np.diff(points, axis=0), axis=1)
    max_radius = np.full(len(points), np.inf)
    for k, length in enumerate(segments):
        n = max(2, int(np.ceil(length / 0.18)) + 1)
        sample = np.linspace(points[k], points[k + 1], n)
        # A Lipschitz bound between adjacent samples covers the continuous swept tube.
        limit = np.min(np.abs(distances(obstacles, sample))) - wall - length / (2 * (n - 1)) - 0.15
        max_radius[k : k + 2] = np.minimum(max_radius[k : k + 2], limit)
    if np.any(max_radius < np.minimum(radius, reference_floor)):
        raise ValueError("The coronary passage is narrower than the reference lumen range")
    # Taper into and out of the locally constrained region. Keep the measured calibre
    # along the rest of the stem. The taper spans several local lumen radii.
    reduction = np.maximum(radius - max_radius, 0.0)
    along = arc(points)
    for k in np.flatnonzero(reduction > 0):
        span = 4 * before[k]
        weight = 0.5 + 0.5 * np.cos(np.pi * np.minimum(np.abs(along - along[k]) / span, 1))
        radius[:] = np.minimum(radius, before - reduction[k] * weight)
    radius[:] = np.maximum(radius, np.minimum(before, reference_floor))
    return dict(
        maximum_radius_reduction_mm=float(np.max(before - radius)),
        minimum_lumen_radius_mm=float(radius.min()),
        **({} if floor_fraction == 1.0 else {"floor_fraction": floor_fraction}),
    )
