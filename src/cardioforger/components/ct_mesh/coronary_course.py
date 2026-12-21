"""Transfer measured CT bends, calibre and lateral takeoffs onto a fitted exterior."""

import numpy as np
import pyvista as pv
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree


def outer_radius(model, lumen):
    """Limit distal wall thickness to a fraction of lumen radius in fine-branch models."""
    lumen = np.asarray(lumen)
    wall = model["wall_mm"]
    if "wall_to_lumen_max_ratio" in model:
        wall = np.minimum(wall, model["wall_to_lumen_max_ratio"] * lumen)
    return lumen + wall


def arc(points):
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]


def interpolate(values, stations):
    grid = np.linspace(0, 1, len(values))
    return np.column_stack([np.interp(stations, grid, v) for v in values.T])


def conform(curve, guide, gaps, envelope, wall, clearance, fixed_end=False):
    """Transfer donor-scale tangent bends and place the outer wall at its local offset."""
    p = curve[:, :3].copy()
    radius = curve[:, 3]
    distance = arc(p)
    if distance[-1] < 1.0:
        return curve
    t = distance / distance[-1]
    sigma = 7.0 / max(arc(guide)[-1] / (len(guide) - 1), 0.1)
    low = ndimage.gaussian_filter1d(guide, sigma, axis=0, mode="nearest")
    residual = interpolate(guide - low, t)
    _, n = envelope.query(p)
    tangent = residual - (residual * n).sum(1)[:, None] * n
    # Keep the shared junction continuous. The distal tip may follow the wall.
    freedom = np.minimum(distance / 5, 1.0)
    if fixed_end:
        freedom = np.minimum(freedom, (distance[-1] - distance) / 5)
    q = p + 1.35 * freedom[:, None] * tangent
    # Near-contact CT measurements and fat-separated courses require different offsets.
    # The lumen is measured in CT; use the assumed wall once to locate its outer boundary.
    measured = np.interp(t, np.linspace(0, 1, len(gaps)), gaps)
    gap = np.maximum(measured, 0.035)
    base = envelope.query(p)[0] - radius - wall
    weight = np.clip(gap, 0, 1) * 0.2
    gap = (1 - weight) * gap + weight * np.maximum(base, 0.04)
    desired = radius + wall + gap
    for _ in range(7):
        sd, n = envelope.query(q)
        q += np.clip(desired - sd, -1.0, 1.0)[:, None] * n * freedom[:, None]
    # A tight groove can give a different nearest face along adjacent samples.
    # Test each finite-radius edge, reverting a displaced control locally when needed.
    for _ in range(9):
        blends = np.array([0.0, 0.25, 0.5, 0.75, 1.0])[:, None, None]
        samples = q[:-1] * (1 - blends) + q[1:] * blends
        rr = radius[:-1] * (1 - blends[:, :, 0]) + radius[1:] * blends[:, :, 0]
        sd = envelope.query(samples.reshape(-1, 3))[0].reshape(rr.shape)
        local_gap = np.minimum(gap, clearance)
        minimum = local_gap[:-1] * (1 - blends[:, :, 0]) + local_gap[1:] * blends[:, :, 0]
        bad = (sd < rr + wall + minimum - 0.02).any(0)
        if not bad.any():
            break
        v = np.r_[bad, False] | np.r_[False, bad]
        q[v] = (q[v] + p[v]) / 2
    return np.column_stack([q, radius])


def lateral_course(guide, radii, root, neighbors, env, wall, gap, smooth, bend, *, inlet_gap=None):
    """Route a measured side course from its actual shared takeoff to the exterior."""
    # Anchor the donor course to the fitted parent even if the donor groove is displaced.
    distances = arc(guide)
    guide = guide + (root - guide[0]) * np.exp(-distances[:, None] / 35.0)
    spacing = 1.25
    lo = np.floor((guide.min(0) - 12) / spacing) * spacing
    dims = np.ceil((guide.max(0) + 12 - lo) / spacing).astype(int) + 1
    cloud = lo + spacing * np.indices(dims).reshape(3, -1).T
    route = cKDTree(guide)
    dev, ix = route.query(cloud)
    keep = dev < 12.0
    pts = cloud[keep]
    dev = dev[keep]
    ix = ix[keep]
    sd = env.query(pts)[0]
    # Discourage a second tube along another artery except in its takeoff collar.
    tree, neighbor_r = neighbors
    dist, near = tree.query(pts)
    from_root = np.linalg.norm(pts - root, axis=1)
    clear = dist - neighbor_r[near] - radii[ix] - 2 * wall
    good = (sd >= radii[ix] + wall + gap + 0.1) & ((clear > 0.3) | (from_root < 5.5))
    if not np.any(good):
        return None
    pts = pts[good]
    ix = ix[good]
    sd = sd[good]
    dev = dev[good]
    clear = clear[good]
    lookup = cKDTree(pts)
    a, b = lookup.query_pairs(spacing * 1.74, output_type="ndarray").T
    cost = 1 + (dev / 2.5) ** 2 + ((sd - radii[ix] - wall - gap - 0.45) / 2.0) ** 2
    cost += 2 * np.maximum(1 - clear, 0) ** 2
    edges = np.linalg.norm(pts[a] - pts[b], axis=1) * (cost[a] + cost[b]) * 0.5
    take = np.asarray(lookup.query_ball_point(root, 3.25), dtype=int)
    if not len(take):
        return None
    n = len(pts)
    graph = coo_matrix(
        (
            np.r_[edges, edges, np.linalg.norm(pts[take] - root, axis=1)],
            (np.r_[a, b, np.full(len(take), n)], np.r_[b, a, take]),
        ),
        shape=(n + 1, n + 1),
    ).tocsr()
    d, pred = dijkstra(graph, indices=n, return_predecessors=True)
    candidates = np.flatnonzero(np.isfinite(d[:n]) & (np.linalg.norm(pts - guide[-1], axis=1) < 8))
    if not len(candidates):
        return None
    tip = candidates[
        np.argmin(d[candidates] + 5 * np.linalg.norm(pts[candidates] - guide[-1], axis=1))
    ]
    ids = [tip]
    while pred[ids[-1]] != n:
        ids.append(pred[ids[-1]])
    points = np.vstack([root, pts[ids[::-1]]])
    length = arc(points)
    if length[-1] < max(10.0, 0.5 * distances[-1]):
        return None
    radius = np.interp(length / length[-1], np.linspace(0, 1, len(radii)), radii)
    curve = smooth(points, radius, env, wall, gap + 0.1)
    curve = conform(curve, guide, np.full(len(guide), gap + 0.45), env, wall, gap)
    if bend is not None:
        curve, _ = fair_calibre(curve[:, :3], curve[:, 3], env, wall, bend)
    # Verify against both myocardium and other vessels after smoothing.
    q = curve[:, :3]
    r = curve[:, 3]
    fractions = np.array([0.0, 0.25, 0.5, 0.75, 1.0])[:, None, None]
    sample = (q[:-1] * (1 - fractions) + q[1:] * fractions).reshape(-1, 3)
    width = (r[:-1] * (1 - fractions[:, :, 0]) + r[1:] * fractions[:, :, 0]).ravel()
    minimum = gap - 0.1
    if inlet_gap is not None:
        # Retain a near-contact existing endpoint. Recover the requested clearance
        # over the first 4 mm while requiring a positive wall gap on every edge.
        fraction = np.minimum(np.linalg.norm(sample - root, axis=1) / 4, 1)
        minimum = (1 - fraction) * min(minimum, max(0, inlet_gap - 0.01)) + fraction * minimum
    if (env.query(sample)[0] - width - wall < minimum).any():
        return None
    dd, nn = tree.query(sample)
    if np.any(
        (np.linalg.norm(sample - root, axis=1) > 6) & (dd - neighbor_r[nn] - width - 2 * wall < 0)
    ):
        return None
    return curve


def clear_major_junctions(points, radii, paths, envelope, wall, gap):
    """Protect shared junctions using the emitted radius, including interpolated edges."""
    edges = np.concatenate([np.column_stack((b[:-1], b[1:])) for b in paths])
    a, b = edges[edges[:, 0] != 0].T
    # In a narrow groove, adjoining points can bind to opposite moving walls.
    # Reserve space only at such material transitions and feather it along the course.
    _, normal = envelope.query(points)
    reserve = np.zeros(len(points))
    for path in paths:
        path = path[1:] if path[0] == 0 else path
        if len(path) < 2:
            continue
        angle = (normal[path[1:]] * normal[path[:-1]]).sum(1)
        jump = np.maximum(np.r_[0, 1 - angle], np.r_[1 - angle, 0])
        extra = ndimage.gaussian_filter1d(
            ndimage.maximum_filter1d(np.clip(jump - 0.35, 0, 1), 5), 1
        )
        np.maximum.at(reserve, path, extra)
    # The bisector of opposing walls can differ from either nearest-face normal.
    # Find the shortest displacement giving the required clearance in these grooves.
    count = 48
    z = 1 - 2 * (np.arange(count) + 0.5) / count
    phi = np.arange(count) * np.pi * (3 - np.sqrt(5))
    axes = np.column_stack([np.sqrt(1 - z * z) * np.cos(phi), np.sqrt(1 - z * z) * np.sin(phi), z])
    signed = envelope.query(points)[0]
    floor = np.clip(signed - radii - wall, 0.045, gap)
    for i in np.flatnonzero((reserve > 0.1) & (signed < radii + wall + gap + reserve)):
        for length in np.arange(0.2, 4.1, 0.2):
            ring = points[i] + length * axes
            dist = envelope.query(ring)[0]
            if dist.max() >= radii[i] + wall + gap + reserve[i]:
                points[i] = ring[dist.argmax()]
                break
    for _ in range(12):
        sd, n = envelope.query(points[1:])
        correction = np.maximum(radii[1:] + wall + floor[1:] - sd, 0)
        points[1:] += correction[:, None] * n
        mid = (points[a] + points[b]) * 0.5
        sd, n = envelope.query(mid)
        short = np.maximum((radii[a] + radii[b] + floor[a] + floor[b]) * 0.5 + wall - sd, 0)
        if max(short.max(), correction.max()) < 0.015:
            break
        move = np.zeros_like(points)
        for ids in (a, b):
            np.add.at(move, ids, short[:, None] * n)
        points += move / np.bincount(np.r_[a, b], minlength=len(points)).clip(1)[:, None]


def lumen_tube(points, radii, *, n_sides=12, capping=True):
    """Triangulate the contrast-filled lumen. Radii and points are in millimetres."""
    line = pv.PolyData(points)
    line.lines = np.r_[len(points), np.arange(len(points))]
    line.point_data["lumen_radius_mm"] = radii
    line.point_data["station"] = np.arange(len(points), dtype=float)
    return line.tube(
        scalars="lumen_radius_mm", absolute=True, n_sides=n_sides, capping=capping
    ).triangulate()


def labelled_tubes(tree, origin=0, *, n_sides=12, extend_ends=False):
    """Sweep each named course once. A branchpoint divides labels at a shared ring."""
    points = np.asarray(tree["points_lps_mm"]) - origin
    segments = tree["segments"]
    by_id = {s["id"]: i for i, s in enumerate(segments)}
    courses = tree.get("courses", [dict(edges=[s["id"]]) for s in segments])
    for course in courses:
        path = []
        radii = []
        labels = []
        for edge in course["edges"]:
            j = by_id[edge]
            branch = tree["branches"][j]
            widths = (
                tree["branch_radius_mm"][j]
                if "branch_radius_mm" in tree
                else np.asarray(tree["radius_mm"])[branch]
            )
            start = int(bool(path))
            path.extend(branch[start:])
            radii.extend(widths[start:])
            labels.extend([edge] * (len(branch) - 1))
        line = points[path]
        tube = lumen_tube(line, radii, n_sides=n_sides)
        if extend_ends:
            for i, neighbor in ((0, 1), (len(line) - 1, len(line) - 2)):
                direction = line[i] - line[neighbor]
                tube.points[tube["station"] == i] += 0.001 * direction / np.linalg.norm(direction)
        faces = tube.faces.reshape(-1, 4)[:, 1:]
        interval = np.floor(tube["station"][faces].mean(1)).astype(int).clip(0, len(labels) - 1)
        tube.cell_data["branch_id"] = np.asarray(labels, np.int32)[interval]
        yield tube


def _rooted_component(surface, side):
    parts = surface.decompose()
    root = max(parts, key=lambda piece: piece.volume())
    if len(parts) > 1:
        # A folded sweep at an old takeoff can leave an isolated Boolean speck.
        # Keep a physically disconnected daughter from being hidden by that cleanup.
        debris = sum(piece.volume() for piece in parts if piece is not root)
        if debris > 1e-6 * root.volume():
            raise ValueError(f"Unconnected {side} coronary surface")
    return root


def joined_solid(tree, origin=0, *, n_sides=12, extend_ends=False):
    """Union the course interiors while retaining segment ownership on every face."""
    from manifold3d import Error, Manifold, Mesh64, OpType

    solids = []
    for tube in labelled_tubes(tree, origin, n_sides=n_sides, extend_ends=extend_ends):
        tube = tube.clean(tolerance=0)
        faces = tube.faces.reshape(-1, 4)[:, 1:]
        solid = Manifold(
            Mesh64(
                np.ascontiguousarray(tube.points, dtype=np.float64),
                np.ascontiguousarray(faces, dtype=np.uint64),
                face_id=np.ascontiguousarray(tube["branch_id"], dtype=np.uint64),
            )
        )
        if solid.status() != Error.NoError or solid.volume() <= 0:
            raise ValueError(f"Invalid coronary sweep for branch {tube['branch_id'][0]}")
        solids.append(solid)
    joined = Manifold.batch_boolean(solids, OpType.Add)
    if joined.status() != Error.NoError or joined.is_empty():
        raise ValueError(f"Invalid joined {tree['side']} coronary solid")
    return _rooted_component(joined, tree["side"])


def joined_surface(model, tree, origin=0, *, wall=False, n_sides=12):
    """Render one connected labeled lumen surface or a finite wall with free rims."""
    from manifold3d import Error

    lumen = joined_solid(tree, origin, n_sides=n_sides, extend_ends=wall)
    if wall:
        radii = tree.get("branch_radius_mm")
        if radii is None:
            values = np.asarray(tree["radius_mm"])
            radii = [values[path] for path in tree["branches"]]
        outer_tree = {**tree, "branch_radius_mm": [outer_radius(model, r) for r in radii]}
        surface = joined_solid(outer_tree, origin, n_sides=n_sides) - lumen
    else:
        surface = lumen
    if surface.status() != Error.NoError or surface.is_empty():
        raise ValueError(f"Invalid joined {tree['side']} coronary surface")
    result = _rooted_component(surface, tree["side"]).to_mesh64()
    faces = result.tri_verts
    output = pv.PolyData(
        result.vert_properties[:, :3].copy(),
        np.column_stack((np.full(len(faces), 3), faces)).astype(np.int64),
    )
    output.cell_data["branch_id"] = np.asarray(result.face_id, dtype=np.int32)
    if set(output["branch_id"]) != {branch["id"] for branch in tree["segments"]}:
        raise ValueError(f"Joined {tree['side']} coronary surface lost a branch ID")
    return output


def triangle_surface(model):
    """Export the same communicating labeled lumens used by the viewer."""
    tubes = [joined_surface(model, tree) for tree in model["trees"]]
    return tubes[0].append_polydata(*tubes[1:])


def bend_samples(points, radii):
    """Local circumradius at a 3 mm chord scale, paired with lumen diameter."""
    distance = arc(points)
    at = np.arange(3, distance[-1] - 3, 0.5)

    def sample(t):
        return np.column_stack([np.interp(t, distance, v) for v in points.T])

    u = sample(at) - sample(at - 3)
    v = sample(at + 3) - sample(at)
    den = 2 * np.linalg.norm(np.cross(u, v), axis=1)
    rr = (
        np.linalg.norm(u, axis=1)
        * np.linalg.norm(v, axis=1)
        * np.linalg.norm(u + v, axis=1)
        / np.maximum(den, 1.0e-10)
    )
    return np.column_stack([2 * np.interp(at, distance, radii), rr])


def learn_bends(samples):
    """Estimate a lower reference bend radius in equal-sized calibre groups."""
    d, r = np.vstack(samples).T
    bins = np.array_split(np.argsort(d), 4)
    return dict(
        diameter_mm=[float(np.median(d[g])) for g in bins],
        bend_radius_mm=np.maximum.accumulate([np.percentile(r[g], 20) for g in bins]).tolist(),
    )


def fair_calibre(
    points, radii, env, wall, bend, exit_distance=0.0, fix_end=True, ostial_obstacles=None
):
    """Penalize bends tighter than the reference radius for this local lumen calibre."""
    from scipy.optimize import minimize

    orig_arc = arc(points)
    n = max(3, int(np.ceil(orig_arc[-1])) + 1)
    at = np.linspace(0, orig_arc[-1], n)
    if exit_distance > 0:
        at = np.unique(
            np.r_[
                np.linspace(0, exit_distance, max(2, int(np.ceil(exit_distance)) + 1)),
                np.linspace(
                    exit_distance,
                    orig_arc[-1],
                    max(2, int(np.ceil(orig_arc[-1] - exit_distance)) + 1),
                ),
            ]
        )
    p = np.column_stack([np.interp(at, orig_arc, v) for v in points.T])
    r = np.interp(at, orig_arc, radii)
    exit_id = int(np.searchsorted(at, exit_distance))
    # A fixed ostium and an exterior waypoint let the wall passage meet the
    # visible vessel smoothly without moving the ostium off the aortic lumen.
    fixed = np.zeros(len(p), bool)
    fixed[[0, exit_id]] = True
    fixed[-1] |= fix_end
    ds = np.diff(at)
    # Unequal stations adjacent to the exit waypoint need their actual spacing.
    h = (ds[1:] + ds[:-1]) / 2
    dmin = np.interp(2 * r[1:-1], bend["diameter_mm"], bend["bend_radius_mm"])
    sd0, _ = env.query(p)
    target = np.clip(sd0 - r - wall, 0.055, 1.1) + r + wall
    external = at >= exit_distance
    # Use the tangent nearest the takeoff to initialize a C1 wall passage.
    if 1 < exit_id < len(p) - 2 and orig_arc[1] >= exit_distance - 1e-6:
        direction = p[min(exit_id + 4, len(p) - 1)] - p[exit_id]
        direction /= max(np.linalg.norm(direction), 1.0e-8)
        chord = p[exit_id] - p[0]
        length = np.linalg.norm(chord)
        t = (at[:exit_id] / exit_distance)[:, None]
        p[:exit_id] = p[0] + t * chord + (t * t * t - t * t) * (direction * length - chord)

    def objective(flat):
        q = p.copy()
        q[~fixed] = flat.reshape(-1, 3)
        offset = q - p
        speed = np.diff(q, axis=0) / ds[:, None]
        accel = np.diff(speed, axis=0) / h[:, None]
        mag = np.linalg.norm(accel, axis=1).clip(1e-10)
        excess = np.maximum(mag - 1 / dmin, 0)
        # Penalize stretch to retain arclength as the curvature parameter.
        stretch = np.linalg.norm(speed, axis=1).clip(1e-10) - 1
        sd, normal = env.query(q[external])
        short = np.minimum(sd - target[external], 0)
        loss = (
            0.065 * (offset * offset).sum()
            + 300 * np.sum(excess**2)
            + 4 * np.sum(stretch**2)
            + 150 * np.sum(short**2)
        )
        grad = 0.13 * offset
        g = 600 * (excess / (mag * h))[:, None] * accel
        g0 = g / ds[:-1, None]
        g1 = g / ds[1:, None]
        grad[:-2] += g0
        grad[1:-1] -= g0 + g1
        grad[2:] += g1
        gs = 8 * (stretch / ((stretch + 1) * ds))[:, None] * speed
        grad[:-1] -= gs
        grad[1:] += gs
        grad[external] += 300 * short[:, None] * normal
        if ostial_obstacles is not None:
            positions = q[: exit_id + 1]
            sd, direction = ostial_obstacles.query(positions)
            clearance = np.abs(sd) - r[: exit_id + 1] - wall - 0.30
            short = np.minimum(clearance, 0)
            loss += 10000 * (short * short).sum()
            grad[: exit_id + 1] += (20000 * short * np.sign(sd))[:, None] * direction
        return loss, grad[~fixed].ravel()

    if np.any(~fixed):
        fit = minimize(
            objective,
            p[~fixed].ravel(),
            jac=True,
            method="L-BFGS-B",
            options=dict(maxiter=180, ftol=1e-9),
        )
        p[~fixed] = fit.x.reshape(-1, 3)
    return np.column_stack([p, r]), exit_id


def add_lad_bridge(points, radii, paths, mesh, env, wall, length, cover):
    """Place an explicitly requested synthetic bridge wholly within labeled ventricular muscle."""
    if not np.isfinite([length, cover]).all() or min(length, cover) <= 0:
        raise ValueError("Bridge length and myocardial cover must be positive millimetres")
    path = paths[2]
    p = points[path]
    r = radii[path] + wall
    distance = arc(p)
    sd, normal = env.query(p)
    # Blend the entry and exit gradually. Preserve all existing ostia and takeoffs.
    ramp = max(8.0, 3 * np.sqrt(np.max(r) * (cover + np.max(r))))
    sites = np.array([p0[0] for p0 in paths[3:]])
    muscle = pv.UnstructuredGrid({pv.CellType.TETRA: mesh["cells"]}, mesh["nodes"] * 1000)
    for mid in np.argsort(np.abs(distance / distance[-1] - 0.55)):
        along = np.abs(distance - distance[mid])
        span = along <= length / 2 + ramp
        plateau = along <= length / 2
        if span[0] or span[-1] or np.any(np.isin(path[span], sites)) or plateau.sum() < 3:
            continue
        w = 0.5 + 0.5 * np.cos(np.pi * np.clip((along - length / 2) / ramp, 0, 1))
        n = ndimage.gaussian_filter1d(normal, 2, axis=0, mode="nearest")
        n /= np.linalg.norm(n, axis=1)[:, None].clip(1e-8)
        q = p - w[:, None] * (sd + r + cover)[:, None] * n
        # Every tested cross-section must remain clear of the LV blood pool.
        tangent = np.gradient(q, axis=0)
        tangent /= np.linalg.norm(tangent, axis=1)[:, None].clip(1e-8)
        u = np.cross(tangent, np.eye(3)[np.argmin(np.abs(tangent), axis=1)])
        u /= np.linalg.norm(u, axis=1)[:, None].clip(1e-8)
        angle = np.arange(16) * 2 * np.pi / 16
        ring = (
            u[:, None] * np.cos(angle)[None, :, None]
            + np.cross(tangent, u)[:, None] * np.sin(angle)[None, :, None]
        )
        sample = np.concatenate([q[:, None], q[:, None] + r[:, None, None] * ring], axis=1)[span]
        loc = muscle.find_containing_cell(sample.reshape(-1, 3)).reshape(sample.shape[:2])
        covered = plateau[span]
        if (loc[covered] < 0).any() or (~np.isin(mesh["labels"][loc[covered]], (30, 31))).any():
            continue
        signed = env.query(sample.reshape(-1, 3))[0].reshape(loc.shape)
        if np.any(
            (signed < -0.1) & ((loc < 0) | (~np.isin(mesh["labels"][loc.clip(0)], (30, 31))))
        ):
            continue
        minimum = -np.max(signed[covered])
        if minimum < 0.65 * cover:
            continue
        points[path] = q
        return dict(
            source="explicit synthetic LAD bridge",
            length_mm=length,
            requested_cover_mm=cover,
            sampled_minimum_cover_mm=float(minimum),
            material_labels=np.unique(mesh["labels"][loc[covered]]).tolist(),
            first_node=int(path[span][0]),
            last_node=int(path[span][-1]),
            covered_nodes=path[plateau].tolist(),
        )
    raise ValueError(
        "No unbranched LAD span accommodates the requested bridge inside ventricular myocardium"
    )
