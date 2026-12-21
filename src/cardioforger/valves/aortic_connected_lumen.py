"""Opt-in rounded AV refit to the same main lumen used by flow and imaging.

The mechanical heart and old shell inputs are untouched. This preparation repairs
the contact cage's support ownership and carries existing cusp poses through that
cage; it supplies no new material, contact, closure or fluid-sealing law.
"""

import json
from itertools import pairwise

import numpy as np

from cardioforger.flow.connected_flow_geometry import (
    _main_lumen,
    validate_closed_genus_zero,
)
from cardioforger.valves.root_binding import (
    _ordered_ring,
    _ring_fan,
    embed_on_surface,
    mean_value_weights,
)

POLICY = "aortic-connected-native-lumen-refit-v1"


def connected_aortic_support(case):
    """Exact source selection shared with connected flow and native arterial imaging."""
    x = np.asarray(case["initial_position"], float)
    faces = np.asarray(case["triangles"], dtype=np.int64)
    ids = np.asarray(case["surface_ids"])
    lateral, distal, proximal = (faces[ids == sid] for sid in (175, 176, 173))
    if not all(len(part) for part in (lateral, distal, proximal)):
        raise ValueError("Connected aortic support needs native175,176 and173 surfaces")
    closing = np.concatenate((distal, proximal[:, ::-1]))
    main, keep, pockets = _main_lumen(lateral, closing, x)
    if not keep[: len(distal)].all() or not keep[len(distal) :].any():
        raise ValueError("Aortic ports must bound the same connected native main lumen")
    topology = validate_closed_genus_zero(np.concatenate((main, closing[keep])))
    return main, {
        "selection": "flow.connected_flow_geometry._main_lumen; "
        "identical to native arterial imaging",
        "surface_ids": {"lateral": 175, "distal": 176, "proximal": 173},
        "source_lateral_faces": len(lateral),
        "main_lateral_faces": len(main),
        "pockets_excluded": pockets,
        "topology": topology,
    }


def native_aortic_cuff_support(case):
    """Native LV/main-root wall, including the existing pocket-floor wall convention."""
    from cardioforger.flow.connected_flow_geometry import _face_keys

    main, report = connected_aortic_support(case)
    x, faces, ids = case["initial_position"], case["triangles"], case["surface_ids"]
    port, disk = faces[ids == 176], faces[ids == 173]
    _, keep, _ = _main_lumen(faces[ids == 175], np.concatenate((port, disk[:, ::-1])), x)
    removed = set(_face_keys(disk[keep[len(port) :]]))
    removed.update(_face_keys(faces[ids == 171]))
    lv = faces[ids == 131]
    wall = np.concatenate((lv[[key not in removed for key in _face_keys(lv)]], main))
    return wall, {
        **report,
        "native_LV_cuff_faces": len(wall) - len(main),
        "pocket_floor_policy": "Existing flow policy: excluded pocket disk stays LV wall; "
        "no new closure or inferred geometry",
        "excluded_caps": "MainAV173, distal176, MV171; no port cap becomes a new attachment",
    }


def native_section_path(
    a,
    b,
    vertices,
    wall,
    *,
    max_offset_m=0.002,
    max_length_ratio=2.0,
    axis_origin=None,
    axis_direction=None,
):
    """Near, monotone native-facet section through two supported hinge endpoints.

    Every returned segment carries one source triangle and two barycentric rows.
    It is therefore the same P1 surface segment at every deformed source pose.
    """
    import pyvista as pv
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra

    delta = b - a
    chord = np.linalg.norm(delta)
    if chord <= 1e-10:
        raise ValueError("A source hinge edge has coincident endpoints")
    tid, _, endpoint_gap = embed_on_surface(np.stack((a, b)), vertices, wall, k=64)
    if endpoint_gap.max() > 1e-8:
        raise ValueError("Native section endpoints must already lie on the selected blood wall")
    if (axis_origin is None) != (axis_direction is None):
        raise ValueError("Native radial section needs both anatomical axis fields")
    if axis_origin is None:
        normals = _normals(vertices, wall[tid])
        normals /= np.linalg.norm(normals, axis=1)[:, None]
        transverse = normals.sum(0)
    else:
        axis = np.asarray(axis_direction) / np.linalg.norm(axis_direction)
        radial = (a + b) / 2 - np.asarray(axis_origin)
        transverse = radial - axis * (radial @ axis)
    normal = np.cross(delta, transverse)
    if np.linalg.norm(normal) <= 1e-12:
        raise ValueError("Native hinge section plane is not transverse to its support")
    mesh = pv.PolyData(vertices, np.c_[np.full(len(wall), 3), wall])
    section = mesh.slice(normal=normal, origin=a, generate_triangles=False)
    if not len(section.lines):
        raise ValueError("Native hinge plane has no surface section")
    points, first, inverse = np.unique(
        np.rint(section.points / 1e-10).astype(np.int64),
        axis=0,
        return_index=True,
        return_inverse=True,
    )
    points = np.asarray(section.points)[first]
    lines, offset = [], 0
    while offset < len(section.lines):
        count = section.lines[offset]
        row = inverse[section.lines[offset + 1 : offset + 1 + count]]
        lines.extend(pairwise(row))
        offset += count + 1
    lines = np.asarray(lines, dtype=np.int64)
    keep = lines[:, 0] != lines[:, 1]
    lines = np.unique(np.sort(lines[keep], axis=1), axis=0)
    start, end = points[lines[:, 0]], points[lines[:, 1]]
    all_points = np.vstack((points, a, b))
    cuts = []
    for p in (a, b):
        u = np.clip(((p - start) * (end - start)).sum(1) / ((end - start) ** 2).sum(1), 0, 1)
        closest = start + u[:, None] * (end - start)
        near = np.linalg.norm(closest - p, axis=1).argmin()
        if np.linalg.norm(closest[near] - p) > 1e-8:
            raise ValueError("Native plane section misses a supported endpoint")
        cuts.append((u, np.linalg.norm(closest - p, axis=1) <= 1e-8))
    # Split the cut line at BOTH endpoint locations. Attaching each endpoint only
    # to the original line ends would create a false overshoot/backtrack when
    # two hinge endpoints lie within the same native facet.
    split_lines = []
    for i, (u, v) in enumerate(lines):
        chain = [(0.0, int(u)), (1.0, int(v))]
        chain.extend((cuts[j][0][i], len(points) + j) for j in range(2) if cuts[j][1][i])
        chain.sort()
        split_lines.extend((left[1], right[1]) for left, right in pairwise(chain))
    lines = np.unique(np.sort(np.asarray(split_lines, dtype=np.int64), axis=1), axis=0)
    lengths = np.linalg.norm(all_points[lines[:, 1]] - all_points[lines[:, 0]], axis=1)
    row, col = np.r_[lines[:, 0], lines[:, 1]], np.r_[lines[:, 1], lines[:, 0]]
    graph = coo_matrix(
        (np.maximum(np.r_[lengths, lengths], 1e-15), (row, col)), shape=(len(all_points),) * 2
    ).tocsr()
    distance, predecessor = dijkstra(
        graph, directed=False, indices=len(points), return_predecessors=True
    )
    if not np.isfinite(distance[-1]):
        raise ValueError("Native hinge section endpoints lie on disconnected wall branches")
    path, index = [], len(all_points) - 1
    while index != len(points):
        path.append(index)
        index = int(predecessor[index])
    path.append(len(points))
    route = all_points[path[::-1]]
    route = route[np.r_[True, np.linalg.norm(np.diff(route, axis=0), axis=1) > 1e-10]]
    if np.linalg.norm(route[-1] - b) > 1e-10:
        route = np.vstack((route, b))
    else:
        route[-1] = b
    parameter = ((route - a) @ delta) / chord**2
    offset = np.linalg.norm(route - (a + parameter[:, None] * delta), axis=1)
    length = np.linalg.norm(np.diff(route, axis=0), axis=1).sum()
    if offset.max() > max_offset_m or length > max_length_ratio * chord:
        raise ValueError("Native hinge trace left its declared local shape corridor")
    if np.any(np.diff(parameter) <= 1e-10):
        raise ValueError("Native hinge trace reverses along its source edge")
    source_triangles, source_weights = [], []
    for p, q in pairwise(route):
        face, _, _ = embed_on_surface(((p + q) / 2)[None], vertices, wall, k=64)
        triangle = wall[face[0]]
        bary = np.linalg.lstsq(
            np.vstack((vertices[triangle].T, np.ones(3))),
            np.vstack((np.stack((p, q)).T, np.ones(2))),
            rcond=None,
        )[0].T
        if (
            bary.min() < -1e-8
            or np.linalg.norm(bary @ vertices[triangle] - [p, q], axis=1).max() > 1e-8
        ):
            raise ValueError("A native trace segment lacks one continuous source-face support")
        source_triangles.append(triangle)
        source_weights.append(bary)
    return route, parameter, np.asarray(source_triangles), np.asarray(source_weights)


def native_geodesic_path(
    a,
    b,
    vertices,
    wall,
    *,
    max_offset_m=0.002,
    max_length_ratio=2.0,
    corner_snap_m=0.0,
    diagnostics=None,
):
    """Native-face corridor followed by bounded facet unfolding, with explicit P1 support.

    The face graph chooses a nearby surface route rather than forcing a planar
    intersection through a folded wall. Unfolding changes only edge-crossing
    coordinates inside that fixed source-face corridor, not the native wall.
    """
    from itertools import combinations

    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    from scipy.spatial import cKDTree

    from cardioforger.valves.root_binding import _closest_point_triangle

    corners = vertices[wall]
    raw_edges = np.sort(np.concatenate([wall[:, q] for q in ((0, 1), (1, 2), (2, 0))]), axis=1)
    edges, inverse = np.unique(raw_edges, axis=0, return_inverse=True)
    midpoints = vertices[edges].mean(1)
    nodes = np.vstack((midpoints, corners.mean(1), a, b))
    face_nodes = np.column_stack((inverse.reshape(3, -1).T, len(edges) + np.arange(len(wall))))
    pairs, owners = [], []
    for i, j in combinations(range(4), 2):
        pairs.extend(face_nodes[:, [i, j]].tolist())
        owners.extend(range(len(wall)))
    tree = cKDTree(corners.mean(1))
    for node, p in ((len(nodes) - 2, a), (len(nodes) - 1, b)):
        _, candidate = tree.query(p, k=min(64, len(wall)))
        candidate = np.atleast_1d(candidate)
        c = corners[candidate]
        closest, _ = _closest_point_triangle(
            np.broadcast_to(p, (len(c), 3)), c[:, 0], c[:, 1], c[:, 2]
        )
        containing = candidate[np.linalg.norm(closest - p, axis=1) <= 1e-8]
        if not len(containing):
            raise ValueError("Geodesic endpoints must lie on the selected native blood wall")
        for face in containing:
            pairs.extend((node, int(v)) for v in face_nodes[face])
            owners.extend([int(face)] * 4)
    pairs, owners = np.asarray(pairs), np.asarray(owners)
    # Same-facet endpoints require the direct supported segment.
    face_sets = []
    for p in (a, b):
        _, near = tree.query(p, k=min(64, len(wall)))
        near = np.atleast_1d(near)
        c = corners[near]
        q, _ = _closest_point_triangle(np.broadcast_to(p, (len(c), 3)), c[:, 0], c[:, 1], c[:, 2])
        face_sets.append(set(near[np.linalg.norm(q - p, axis=1) <= 1e-8].tolist()))
    if common := face_sets[0] & face_sets[1]:
        pairs = np.vstack((pairs, [len(nodes) - 2, len(nodes) - 1]))
        owners = np.r_[owners, min(common)]
    pairs, first = np.unique(np.sort(pairs, axis=1), axis=0, return_index=True)
    owners = owners[first]
    lengths = np.maximum(np.linalg.norm(nodes[pairs[:, 0]] - nodes[pairs[:, 1]], axis=1), 1e-15)
    graph = coo_matrix(
        (
            np.r_[lengths, lengths],
            (np.r_[pairs[:, 0], pairs[:, 1]], np.r_[pairs[:, 1], pairs[:, 0]]),
        ),
        shape=(len(nodes),) * 2,
    ).tocsr()
    distance, predecessor = dijkstra(
        graph, directed=False, indices=len(nodes) - 2, return_predecessors=True
    )
    if not np.isfinite(distance[-1]):
        raise ValueError("Native face graph cannot connect the hinge endpoints")
    lookup = {
        tuple(sorted(pair)): int(face) for pair, face in zip(pairs.tolist(), owners, strict=True)
    }
    path, index = [], len(nodes) - 1
    while index != len(nodes) - 2:
        path.append(index)
        index = int(predecessor[index])
    path.append(index)
    path.reverse()
    arc_faces = [lookup[tuple(sorted((i, j)))] for i, j in pairwise(path)]
    route, sequence = [a.copy()], []
    for i, face in enumerate(arc_faces):
        if not sequence or sequence[-1] != face:
            if sequence:
                route.append(nodes[path[i]])
            sequence.append(face)
    route.append(b.copy())
    route, sequence = np.asarray(route), np.asarray(sequence)
    for _ in range(8):
        for i in range(1, len(route) - 1):
            edge = np.intersect1d(wall[sequence[i - 1]], wall[sequence[i]])
            if len(edge) != 2:
                raise ValueError("Native corridor changes face without a shared source edge")
            s, e = vertices[edge]
            tangent = (e - s) / np.linalg.norm(e - s)
            p, q = route[i - 1] - s, route[i + 1] - s
            xp, xq = p @ tangent, q @ tangent
            yp, yq = np.linalg.norm(p - xp * tangent), np.linalg.norm(q - xq * tangent)
            if yp + yq > 1e-15:
                coordinate = np.clip((xp * yq + xq * yp) / (yp + yq), 0, np.linalg.norm(e - s))
                route[i] = s + coordinate * tangent
    original_route = route.copy()
    if not np.isfinite(corner_snap_m) or corner_snap_m < 0:
        raise ValueError("Native corner snap distance must be finite and nonnegative")
    for i in range(1, len(route) - 1):
        # This is the SAME native edge shared by both incident source faces;
        # no spatial-neighbor search may merge another wall branch.
        edge = np.intersect1d(wall[sequence[i - 1]], wall[sequence[i]])
        distance = np.linalg.norm(vertices[edge] - route[i], axis=1)
        if distance.min() <= corner_snap_m:
            route[i] = vertices[edge[distance.argmin()]]
    if diagnostics is not None:
        movement = np.linalg.norm(route - original_route, axis=1)
        diagnostics.update(
            snapped_crossings=int((movement > 0).sum()),
            corner_snap_motion_max_m=float(movement.max(initial=0)),
        )
    chord_vector = b - a
    chord = np.linalg.norm(chord_vector)
    parameter = ((route - a) @ chord_vector) / chord**2
    offset = np.linalg.norm(route - (a + np.clip(parameter, 0, 1)[:, None] * chord_vector), axis=1)
    lengths = np.linalg.norm(np.diff(route, axis=0), axis=1)
    if offset.max() > max_offset_m or lengths.sum() > max_length_ratio * chord:
        raise ValueError("Native geodesic left the declared local shape corridor")
    keep = lengths > 1e-10
    segment_points = np.stack((route[:-1][keep], route[1:][keep]), axis=1)
    sequence = sequence[keep]
    route = np.vstack((segment_points[:, 0], segment_points[-1, 1]))
    # Material coordinates follow arclength on this supported native surface.
    # A corrugated native wall may locally backtrack relative to the old straight
    # edge; source-face continuity plus both physical shape bounds remain required.
    parameter = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(route, axis=0), axis=1))]
    parameter /= parameter[-1]
    bary = []
    for endpoints, face in zip(segment_points, sequence, strict=True):
        weights = np.linalg.lstsq(
            np.vstack((vertices[wall[face]].T, np.ones(3))),
            np.vstack((endpoints.T, np.ones(2))),
            rcond=None,
        )[0].T
        if (
            weights.min() < -1e-8
            or np.linalg.norm(weights @ vertices[wall[face]] - endpoints, axis=1).max() > 1e-8
        ):
            raise ValueError("Native geodesic segment lacks continuous source-face support")
        weights[abs(weights) <= 1e-10] = 0
        weights /= weights.sum(1, keepdims=True)
        bary.append(weights)
    return route, parameter, wall[sequence], np.asarray(bary)


def _cage(points, inlet, outlet):
    return np.vstack((points, points[inlet].mean(0), points[outlet].mean(0)))


def _normals(points, faces):
    p = points[faces]
    return np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])


def _split_faces(faces, midpoint):
    """Conforming oriented bisection, retaining the source face of every child."""
    result, parent = [], []
    for index, row in enumerate(faces):
        a, b, c = map(int, row)
        mids = [midpoint.get(tuple(sorted(edge))) for edge in ((a, b), (b, c), (c, a))]
        count = sum(value is not None for value in mids)
        if count == 0:
            children = [(a, b, c)]
        elif count == 3:
            ab, bc, ca = mids
            children = [(a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)]
        else:
            shift = next(
                i
                for i in range(3)
                if mids[i] is not None and (count == 1 or mids[(i + 1) % 3] is not None)
            )
            a, b, c = np.roll(row, -shift).tolist()
            ab = mids[shift]
            if count == 1:
                children = [(a, ab, c), (ab, b, c)]
            else:
                bc = mids[(shift + 1) % 3]
                children = [(a, ab, c), (ab, bc, c), (ab, b, bc)]
        result.extend(children)
        parent.extend([index] * len(children))
    return np.asarray(result, dtype=np.int64), np.asarray(parent, dtype=np.int64)


def _insert_root_point(root, faces, point, inlet, outlet):
    """Local stellar insertion; reject geometric reversal rather than removing guards."""
    distance = np.linalg.norm(root - point, axis=1)
    if distance.min() < 1e-12:
        return root, faces, int(distance.argmin()), inlet, outlet
    triangle, bary, _ = embed_on_surface(point[None], root, faces, k=64)
    face = faces[triangle[0]]
    index = len(root)
    edge = None
    if bary[0].min() < 1e-8:
        edge = tuple(sorted(np.delete(face, int(bary[0].argmin())).tolist()))
        updated, parent = _split_faces(faces, {edge: index})
    else:
        a, b, c = face.tolist()
        updated = np.concatenate(
            (np.delete(faces, triangle[0], axis=0), [[a, b, index], [b, c, index], [c, a, index]])
        )
        parent = np.r_[np.delete(np.arange(len(faces)), triangle[0]), np.full(3, triangle[0])]
    new_root = np.vstack((root, point))
    if np.any(np.linalg.norm(_normals(new_root, updated), axis=1) <= 2e-16):
        raise ValueError("A native hinge insertion collapsed a rounded-root facet")
    if np.any((_normals(new_root, updated) * _normals(root, faces)[parent]).sum(1) <= 0):
        raise ValueError("A native hinge insertion reversed a rounded-root facet")
    if edge is not None:
        for ring in (inlet, outlet):
            for i, a in enumerate(ring):
                if tuple(sorted((a, ring[(i + 1) % len(ring)]))) == edge:
                    ring.insert(i + 1, index)
                    break
    return new_root, updated, index, inlet, outlet


def _retopologize_root(arrays, targets_local, parent_ids, alpha):
    """Periodic material-chart retopology; every existing root coordinate is literal."""
    from scipy.sparse import coo_matrix, diags
    from scipy.sparse.linalg import spsolve
    from scipy.spatial import Delaunay, cKDTree

    old, faces = arrays["root_vertices_m"], arrays["root_triangles"]
    inlet, outlet = arrays["root_inlet_vertex_ids"], arrays["root_outlet_vertex_ids"]
    edges = np.unique(
        np.sort(np.concatenate([faces[:, q] for q in ((0, 1), (1, 2), (2, 0))]), axis=1), axis=0
    )
    a, b = np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]]
    w = coo_matrix((np.ones(len(a)), (a, b)), shape=(len(old),) * 2).tocsr()
    laplace = diags(np.asarray(w.sum(1)).ravel()) - w
    u = np.zeros(len(old))
    u[outlet] = 1
    fixed = np.zeros(len(old), bool)
    fixed[np.r_[inlet, outlet]] = True
    u[~fixed] = spsolve(laplace[~fixed][:, ~fixed], -laplace[~fixed][:, fixed] @ u[fixed])
    radius = np.median(np.linalg.norm(old[:, :2], axis=1))
    height = float(np.median(old[outlet, 2]) - np.median(old[inlet, 2]))
    if radius <= 0 or height <= 0:
        raise ValueError("Native root needs a valid cylindrical material chart")
    theta = np.arctan2(old[:, 1], old[:, 0])
    lookup = dict(
        zip(
            arrays["attachment_leaflet_vertex_ids"].tolist(),
            arrays["attachment_root_vertex_ids"].tolist(),
            strict=True,
        )
    )
    root_parents = np.array([[lookup[int(a)], lookup[int(b)]] for a, b in parent_ids])
    delta = np.angle(np.exp(1j * (theta[root_parents[:, 1]] - theta[root_parents[:, 0]])))
    new_theta = theta[root_parents[:, 0]] + alpha * delta
    new_u = (1 - alpha) * u[root_parents[:, 0]] + alpha * u[root_parents[:, 1]]
    chart = np.column_stack((np.mod(theta, 2 * np.pi) * radius, u * height)).tolist()
    root, root_ids = old.tolist(), []
    for point, t, h in zip(targets_local, new_theta, new_u, strict=True):
        coordinate = np.array([np.mod(t, 2 * np.pi) * radius, h * height])
        difference = abs(np.asarray(chart) - coordinate)
        difference[:, 0] = np.minimum(difference[:, 0], 2 * np.pi * radius - difference[:, 0])
        near = np.linalg.norm(difference, axis=1).argmin()
        if np.linalg.norm(difference[near]) < 1e-10:
            if np.linalg.norm(np.asarray(root[near]) - point) > 1e-8:
                raise ValueError("One material-chart point maps to different native wall points")
            root_ids.append(int(near))
        else:
            root_ids.append(len(root))
            root.append(point.tolist())
            chart.append(coordinate.tolist())
    root, chart = np.asarray(root), np.asarray(chart)
    count, period = len(root), 2 * np.pi * radius
    period_vector = np.array([period, 0.0])
    tiled = np.vstack((chart - period_vector, chart, chart + period_vector))
    simplices = Delaunay(tiled).simplices
    centroid = tiled[simplices].mean(1)
    middle = (centroid[:, 0] >= 0) & (centroid[:, 0] < period)
    result = simplices[middle] % count
    z = chart[result, 1]
    flat = (np.ptp(z, axis=1) < 1e-14) & (
        (abs(z).max(1) < 1e-14) | (abs(z - height).max(1) < 1e-14)
    )
    result = result[~flat]
    new_n, old_n = _normals(root, result), _normals(old, faces)
    if np.any(np.linalg.norm(new_n, axis=1) <= 2e-16):
        raise ValueError("Material-chart retopology collapsed a root facet")
    near = cKDTree(old[faces].mean(1)).query(root[result].mean(1))[1]
    if np.any((new_n * old_n[near]).sum(1) <= 0):
        raise ValueError("Material-chart retopology reversed a root facet")
    inlet = np.flatnonzero(abs(chart[:, 1]) < 1e-14)
    outlet = np.flatnonzero(abs(chart[:, 1] - height) < 1e-14)
    inlet, outlet = _ordered_ring(inlet, result), _ordered_ring(outlet, result)
    validate_closed_genus_zero(
        np.vstack((result, _ring_fan(inlet, count, True), _ring_fan(outlet, count + 1, True)))
    )
    return root, result, np.asarray(root_ids), inlet, outlet


def repair_aortic_hinge_band(case, arrays, *, band_width_m=0.004):
    """One bounded local refinement using native support and a smooth material-band lift.

    Split only edges deviating by more than half their available leaflet
    half-thickness. This is a conservative geometric resolution target, not a
    fluid-sealing certificate or a change to the earlier gap diagnostic.
    """
    from scipy.sparse import coo_matrix, diags
    from scipy.sparse.csgraph import dijkstra
    from scipy.sparse.linalg import spsolve

    if not np.isfinite(band_width_m) or band_width_m <= 0:
        raise ValueError("Positive finite material-band width required")
    out = {key: np.array(value, copy=True) for key, value in arrays.items()}
    main, support = connected_aortic_support(case)
    x = np.asarray(case["initial_position"], float)
    centre, basis = arrays["frame_centre_m"], arrays["frame_basis"]
    world = lambda p: p @ basis.T + centre  # noqa: E731
    faces, fixed = arrays["triangles"], arrays["fixed_mask"]
    n_old = len(fixed)
    edges = np.unique(
        np.sort(np.concatenate([faces[:, q] for q in ((0, 1), (1, 2), (2, 0))]), axis=1),
        axis=0,
    )
    edges = edges[fixed[edges].all(1)]
    reference = world(arrays["reference_vertices_m"])
    t = np.linspace(0, 1, 17)
    samples = (
        reference[edges[:, 0], None] * (1 - t[None, :, None])
        + reference[edges[:, 1], None] * t[None, :, None]
    )
    _, _, gap = embed_on_surface(samples.reshape(-1, 3), x, main, k=64)
    gap = gap.reshape(len(edges), -1).max(1)
    half_thickness = np.asarray(arrays["vertex_thickness_m"])[edges].min(1) / 2
    selected = edges[gap > half_thickness / 2]
    if not len(selected):
        return out, {"refined_edges": 0, "support": support}
    middle = reference[selected].mean(1)
    tri, bary, _ = embed_on_surface(middle, x, main, k=64)
    target_world = np.einsum("rk,rkc->rc", bary, x[main[tri]])
    target = (target_world - centre) @ basis
    midpoint = {tuple(edge): n_old + i for i, edge in enumerate(selected.tolist())}
    new_faces, parent = _split_faces(faces, midpoint)
    for key in ("reference_vertices_m", "start_vertices_m", "open_vertices_m"):
        out[key] = np.vstack((arrays[key], np.asarray(arrays[key])[selected].mean(1)))
    for key in ("vertex_thickness_m", "thickness_scale"):
        out[key] = np.r_[arrays[key], np.asarray(arrays[key])[selected].mean(1)]
    out["fixed_mask"] = np.r_[fixed, np.ones(len(selected), bool)]
    if "source_vertex_ids" in out:
        out["source_vertex_ids"] = np.r_[out["source_vertex_ids"], np.full(len(selected), -1)]
    if "band_mask" in out:
        out["band_mask"] = np.r_[out["band_mask"], out["band_mask"][selected].any(1)]
    out["triangles"] = new_faces
    out["triangle_leaflet_ids"] = arrays["triangle_leaflet_ids"][parent]
    # The same material displacement acts on closed, start and open poses, retaining
    # their difference field. Remote free vertices are pinned at the band boundary.
    ref = out["reference_vertices_m"]
    all_edges = np.unique(
        np.sort(np.concatenate([new_faces[:, q] for q in ((0, 1), (1, 2), (2, 0))]), axis=1),
        axis=0,
    )
    length = np.linalg.norm(ref[all_edges[:, 0]] - ref[all_edges[:, 1]], axis=1)
    a, b = np.r_[all_edges[:, 0], all_edges[:, 1]], np.r_[all_edges[:, 1], all_edges[:, 0]]
    graph = coo_matrix((np.r_[length, length], (a, b)), shape=(len(ref),) * 2).tocsr()
    distance = dijkstra(graph, directed=False, indices=np.arange(n_old, len(ref)), min_only=True)
    free = (~out["fixed_mask"]) & (distance < band_width_m)
    weights = coo_matrix((1 / np.r_[length, length], (a, b)), shape=graph.shape).tocsr()
    laplace = diags(np.asarray(weights.sum(1)).ravel()) - weights
    displacement = np.zeros_like(ref)
    displacement[n_old:] = target - ref[n_old:]
    if free.any():
        displacement[free] = spsolve(
            laplace[free][:, free], -laplace[free][:, ~free] @ displacement[~free]
        )
    for key in ("reference_vertices_m", "start_vertices_m", "open_vertices_m"):
        out[key] += displacement
        out[key][n_old:] = target
    root, root_faces = world(arrays["root_vertices_m"]), arrays["root_triangles"].copy()
    inlet, outlet = (
        arrays["root_inlet_vertex_ids"].tolist(),
        arrays["root_outlet_vertex_ids"].tolist(),
    )
    root_ids = []
    for point in target_world:
        root, root_faces, index, inlet, outlet = _insert_root_point(
            root, root_faces, point, inlet, outlet
        )
        root_ids.append(index)
    out["root_vertices_m"] = (root - centre) @ basis
    out["root_triangles"] = root_faces
    out["root_inlet_vertex_ids"], out["root_outlet_vertex_ids"] = (
        np.asarray(inlet),
        np.asarray(outlet),
    )
    out["attachment_leaflet_vertex_ids"] = np.r_[
        arrays["attachment_leaflet_vertex_ids"], np.arange(n_old, len(ref))
    ]
    out["attachment_root_vertex_ids"] = np.r_[arrays["attachment_root_vertex_ids"], root_ids]
    for key in ("reference_vertices_m", "start_vertices_m", "open_vertices_m"):
        out[key][out["attachment_leaflet_vertex_ids"]] = out["root_vertices_m"][
            out["attachment_root_vertex_ids"]
        ]
    tri, bary, _ = embed_on_surface(root, x, main, k=64)
    out["wall_lumen_nodes"], out["wall_barycentric"] = main[tri], bary
    return out, {
        "refined_edges": len(selected),
        "new_leaflet_vertices": len(ref) - n_old,
        "new_root_vertices": len(root) - len(arrays["root_vertices_m"]),
        "material_band_width_m": band_width_m,
        "free_vertices_carried": int(free.sum()),
        "free_displacement_max_m": float(np.linalg.norm(displacement[:n_old], axis=1).max()),
        "available_half_thickness_min_m": float(half_thickness.min()),
        "criterion": "Refine only where sampled deviation exceeds half the local half-thickness",
        "continuation": "Pinned positive-weight graph harmonic material displacement; "
        "same field on closed/start/open poses; no free-vertex clipping",
        "support": support,
    }


def repair_aortic_native_hinge(
    case,
    arrays,
    *,
    case_identity,
    band_width_m=0.004,
    contact_chart_retopology=False,
    _direct_native_support=False,
    corner_snap_m=0.0,
    _cuff_support=None,
    _native_policy="aortic-connected-native-face-hinge-v3",
    _provenance_key="aortic_connected_lumen_provenance_json",
):
    """Opt-in P1-supported native hinge trace with a smooth local material continuation."""
    from scipy.sparse import coo_matrix, diags
    from scipy.sparse.csgraph import dijkstra
    from scipy.sparse.linalg import spsolve

    from cardioforger.valves.right_valve_binding import pulmonary_binding_arrays

    if not case_identity or not np.isfinite(band_width_m) or band_width_m <= 0:
        raise ValueError("Native AV repair needs a source case identity and finite positive band")
    out = {key: np.array(value, copy=True) for key, value in arrays.items()}
    wall, support = (_cuff_support or native_aortic_cuff_support)(case)
    x = case["initial_position"]
    centre, basis = arrays["frame_centre_m"], arrays["frame_basis"]
    reference = arrays["reference_vertices_m"] @ basis.T + centre
    faces, labels = arrays["triangles"].copy(), arrays["triangle_leaflet_ids"].copy()
    edges = np.unique(
        np.sort(np.concatenate([faces[:, q] for q in ((0, 1), (1, 2), (2, 0))]), axis=1), axis=0
    )
    edges = edges[arrays["fixed_mask"][edges].all(1)]
    n_old = len(reference)
    new_parents, targets, source_nodes, source_bary, segment_ids = [], [], [], [], []
    path_reports = []
    for a, b in edges:
        diagnostics = {}
        route, t, nodes, weights = native_geodesic_path(
            reference[a],
            reference[b],
            x,
            wall,
            corner_snap_m=corner_snap_m,
            diagnostics=diagnostics,
        )
        chord = reference[b] - reference[a]
        projected = ((route - reference[a]) @ chord) / np.linalg.norm(chord)
        path_reports.append(
            {
                "source_edge": [int(a), int(b)],
                "native_segments": len(nodes),
                "length_ratio": float(
                    np.linalg.norm(np.diff(route, axis=0), axis=1).sum() / np.linalg.norm(chord)
                ),
                "projected_backtrack_m": float(max(0, -np.diff(projected).min())),
                **diagnostics,
            }
        )
        ids = [int(a)]
        left = int(a)
        for j in range(1, len(route) - 1):
            index = n_old + len(targets)
            new_parents.append((int(a), int(b), float(t[j])))
            targets.append(route[j])
            ids.append(index)
            faces, parent = _split_faces(faces, {tuple(sorted((left, int(b)))): index})
            labels = labels[parent]
            left = index
        ids.append(int(b))
        segment_ids.extend(pairwise(ids))
        source_nodes.extend(nodes)
        source_bary.extend(weights)
    target_world = np.asarray(targets)
    parents = np.asarray(new_parents)
    parent_ids, t = parents[:, :2].astype(np.int64), parents[:, 2]
    n_new = n_old + len(targets)
    for key in (
        "reference_vertices_m",
        "start_vertices_m",
        "open_vertices_m",
        "vertex_thickness_m",
        "thickness_scale",
    ):
        value = arrays[key]
        alpha = t[:, None] if value.ndim == 2 else t
        middle = value[parent_ids[:, 0]] * (1 - alpha) + value[parent_ids[:, 1]] * alpha
        out[key] = np.concatenate((value, middle))
    out["fixed_mask"] = np.r_[arrays["fixed_mask"], np.ones(len(targets), bool)]
    out["triangles"], out["triangle_leaflet_ids"] = faces, labels
    if "source_vertex_ids" in out:
        out["source_vertex_ids"] = np.r_[arrays["source_vertex_ids"], np.full(len(targets), -1)]
    if "band_mask" in out:
        out["band_mask"] = np.r_[arrays["band_mask"], arrays["band_mask"][parent_ids].any(1)]
    ref = out["reference_vertices_m"]
    all_edges = np.unique(
        np.sort(np.concatenate([faces[:, q] for q in ((0, 1), (1, 2), (2, 0))]), axis=1), axis=0
    )
    length = np.linalg.norm(ref[all_edges[:, 0]] - ref[all_edges[:, 1]], axis=1)
    a, b = np.r_[all_edges[:, 0], all_edges[:, 1]], np.r_[all_edges[:, 1], all_edges[:, 0]]
    graph = coo_matrix((np.r_[length, length], (a, b)), shape=(n_new,) * 2).tocsr()
    distance = dijkstra(graph, directed=False, indices=np.arange(n_old, n_new), min_only=True)
    free = (~out["fixed_mask"]) & (distance < band_width_m)
    w = coo_matrix((1 / np.r_[length, length], (a, b)), shape=graph.shape).tocsr()
    laplace = diags(np.asarray(w.sum(1)).ravel()) - w
    displacement = np.zeros_like(ref)
    displacement[n_old:] = (target_world - centre) @ basis - ref[n_old:]
    if free.any():
        displacement[free] = spsolve(
            laplace[free][:, free], -laplace[free][:, ~free] @ displacement[~free]
        )
    for key in ("reference_vertices_m", "start_vertices_m", "open_vertices_m"):
        out[key] += displacement
    if _direct_native_support:
        segments = np.asarray(segment_ids, dtype=np.int64)
        nodes = np.asarray(source_nodes, dtype=np.int64)
        barycentric = np.maximum(np.asarray(source_bary), 0.0)
        barycentric /= barycentric.sum(2, keepdims=True)
        vertex_support = {}
        coefficient_error = 0.0
        for edge, source, weights in zip(segments, nodes, barycentric, strict=True):
            for vertex, weight in zip(edge, weights, strict=True):
                coefficients = {
                    int(node): float(value) for node, value in zip(source, weight, strict=True)
                }
                if int(vertex) in vertex_support:
                    old_nodes, old_weights = vertex_support[int(vertex)]
                    old = dict(zip(old_nodes.tolist(), old_weights.tolist(), strict=True))
                    coefficient_error = max(
                        coefficient_error,
                        max(
                            abs(old.get(node, 0.0) - coefficients.get(node, 0.0))
                            for node in old.keys() | coefficients.keys()
                        ),
                    )
                else:
                    vertex_support[int(vertex)] = (source.copy(), weight.copy())
        if coefficient_error > 1e-8:
            raise ValueError("Native hinge segments disagree on a shared global P1 support")
        ids = np.asarray(sorted(vertex_support), dtype=np.int64)
        if not np.array_equal(ids, np.flatnonzero(out["fixed_mask"])):
            raise ValueError("Native P1 support must cover every actual fixed vertex")
        vertex_nodes = np.stack([vertex_support[int(i)][0] for i in ids])
        vertex_weights = np.stack([vertex_support[int(i)][1] for i in ids])
        world = np.einsum("vk,vkc->vc", vertex_weights, x[vertex_nodes])
        local = (world - centre) @ basis
        for key in ("reference_vertices_m", "start_vertices_m", "open_vertices_m"):
            out[key][ids] = local
        out.update(
            native_hinge_vertex_ids=ids,
            native_hinge_source_nodes=vertex_nodes,
            native_hinge_barycentric=vertex_weights,
            native_hinge_reference_world_m=world,
            native_hinge_segment_vertex_ids=segments,
            native_hinge_segment_source_nodes=nodes,
            native_hinge_segment_barycentric_endpoints=barycentric,
            native_hinge_policy=np.asarray(_native_policy),
            connected_lumen_source_triangles=wall.copy(),
        )
        report = {
            "policy": _native_policy,
            "case_identity": case_identity,
            "source_node_count": len(x),
            "source_pose": {"kind": "case_reference", "field": "initial_position"},
            "runtime_scope": "case-reference-held-component-only",
            "frame_centre_m": centre.tolist(),
            "frame_basis": basis.tolist(),
            "support": support,
            "paths": path_reports,
            "material_parameter": "Native-path arclength; source-face P1 support",
            "max_path_offset_m": 0.002,
            "max_length_ratio": 2.0,
            "material_band_width_m": band_width_m,
            "corner_snap_m": corner_snap_m,
            "free_displacement_max_m": float(np.linalg.norm(displacement[:n_old], axis=1).max()),
            "added_leaflet_vertices": len(targets),
            "P1_junction_coefficient_error_max": coefficient_error,
            "rounded_cage_role": "Free-body registration scaffold only; native wall owns contact",
            "rounded_cage_geometry_preserved": True,
            "native_heart_modified": False,
            "static_geometry_qualified": False,
            "moving_support_qualified": False,
            "native_sealing_qualified": False,
            "reference_change": "New geometry/material reference; area and mass must be audited",
        }
        out[_provenance_key] = np.asarray(json.dumps(report, sort_keys=True))
        return out, report
    if contact_chart_retopology:
        local_root, root_faces, root_ids, inlet, outlet = _retopologize_root(
            arrays, (target_world - centre) @ basis, parent_ids, t
        )
        root = local_root @ basis.T + centre
    else:
        root = arrays["root_vertices_m"] @ basis.T + centre
        root_faces = arrays["root_triangles"].copy()
        inlet, outlet = (
            arrays["root_inlet_vertex_ids"].tolist(),
            arrays["root_outlet_vertex_ids"].tolist(),
        )
        root_ids = []
        for point in target_world:
            root, root_faces, index, inlet, outlet = _insert_root_point(
                root, root_faces, point, inlet, outlet
            )
            root_ids.append(index)
    out["root_vertices_m"], out["root_triangles"] = (root - centre) @ basis, root_faces
    out["root_inlet_vertex_ids"], out["root_outlet_vertex_ids"] = (
        np.asarray(inlet),
        np.asarray(outlet),
    )
    out["attachment_leaflet_vertex_ids"] = np.r_[
        arrays["attachment_leaflet_vertex_ids"], np.arange(n_old, n_new)
    ]
    out["attachment_root_vertex_ids"] = np.r_[arrays["attachment_root_vertex_ids"], root_ids]
    for key in ("reference_vertices_m", "start_vertices_m", "open_vertices_m"):
        out[key][out["attachment_leaflet_vertex_ids"]] = out["root_vertices_m"][
            out["attachment_root_vertex_ids"]
        ]
    # Bind every root point to this same native LV/main-root authority. At a shared
    # source edge either incident face gives the same global P1 coefficients.
    tri, bary, gap = embed_on_surface(root, x, wall, k=64)
    if gap.max() > 1e-8:
        raise ValueError("Inserted rounded-root support left the authoritative blood wall")
    out["wall_lumen_nodes"], out["wall_barycentric"] = wall[tri], bary
    out["connected_lumen_source_triangles"] = wall.copy()
    out["native_hinge_segment_vertex_ids"] = np.asarray(segment_ids, dtype=np.int64)
    out["native_hinge_segment_source_nodes"] = np.asarray(source_nodes, dtype=np.int64)
    out["native_hinge_segment_barycentric_endpoints"] = np.asarray(source_bary)
    out.update(pulmonary_binding_arrays(case, (centre, basis), out, "aortic"))
    report = {
        "policy": "aortic-connected-native-face-hinge-v2",
        "case_identity": case_identity,
        "support": support,
        "paths": path_reports,
        "material_parameter": "Arclength on the continuous native-face path; "
        "projected backtracking retained",
        "max_path_offset_m": 0.002,
        "max_length_ratio": 2.0,
        "material_band_width_m": band_width_m,
        "contact_chart_retopology": contact_chart_retopology,
        "free_displacement_max_m": float(np.linalg.norm(displacement[:n_old], axis=1).max()),
        "added_leaflet_vertices": len(targets),
        "added_root_vertices": len(root) - len(arrays["root_vertices_m"]),
        "native_heart_modified": False,
        "continuous_attachment_qualified": False,
        "native_sealing_qualified": False,
        "reference_change": "Geometry/material reference change; "
        "area, mass and quality require explicit audit",
    }
    out["aortic_connected_lumen_provenance_json"] = np.asarray(json.dumps(report, sort_keys=True))
    return out, report


def build_native_aortic_hinge(
    case,
    legacy_arrays,
    *,
    case_identity,
    band_width_m=0.004,
    corner_snap_m=0.0001,
    anchor_snap_m=0.0001,
    anchor_snap_edges=True,
):
    """Prepare the opt-in held-reference AV; older input arrays are never mutated.

    The native wall/contact provider and strict loader contract are independent of the retained
    rounded registration cage. Moving mechanics are not supported.
    """
    corrected, cage_report = refit_aortic_connected_lumen(case, legacy_arrays)
    corrected, anchor_report = snap_native_nonbasal_anchors(
        case,
        corrected,
        limit_m=anchor_snap_m,
        band_width_m=band_width_m,
        snap_edges=anchor_snap_edges,
    )
    out, report = repair_aortic_native_hinge(
        case,
        corrected,
        case_identity=case_identity,
        band_width_m=band_width_m,
        _direct_native_support=True,
        corner_snap_m=corner_snap_m,
    )
    report["registration_cage_refit"] = cage_report
    report["nonbasal_anchor_snap"] = anchor_report
    report["legacy_input_preserved"] = True
    out["aortic_connected_lumen_provenance_json"] = np.asarray(json.dumps(report, sort_keys=True))
    return out, report


def native_anchor_targets(points, ids, basal_ids, vertices, wall, limit_m, *, snap_edges=False):
    """Snap only to a vertex of each anchor's OWN containing source face."""
    if not np.isfinite(limit_m) or limit_m < 0:
        raise ValueError("Native anchor snap distance must be finite and nonnegative")
    tri, _, gap = embed_on_surface(points, vertices, wall, k=64)
    if gap.max(initial=0) > 1e-8:
        raise ValueError("Anchor snap requires existing support on the selected native wall")
    targets, report = points.copy(), []
    for i, vertex in enumerate(ids):
        if vertex in basal_ids:
            continue
        face = wall[tri[i]]
        distance = np.linalg.norm(vertices[face] - points[i], axis=1)
        near = int(distance.argmin())
        if 1e-14 < distance[near] <= limit_m:
            targets[i] = vertices[face[near]]
            report.append(
                {
                    "vertex_id": int(vertex),
                    "source_face_nodes": face.tolist(),
                    "target_source_node": int(face[near]),
                    "motion_m": float(distance[near]),
                    "snap_kind": "native_vertex",
                }
            )
        elif snap_edges:
            corners = vertices[face]
            edge = corners[[1, 2, 0]] - corners
            alpha = np.clip(((points[i] - corners) * edge).sum(1) / (edge * edge).sum(1), 0, 1)
            projected = corners + alpha[:, None] * edge
            gap = np.linalg.norm(projected - points[i], axis=1)
            near = int(gap.argmin())
            if 1e-14 < gap[near] <= limit_m:
                targets[i] = projected[near]
                report.append(
                    {
                        "vertex_id": int(vertex),
                        "source_face_nodes": face.tolist(),
                        "target_source_edge_nodes": [int(face[near]), int(face[(near + 1) % 3])],
                        "edge_parameter": float(alpha[near]),
                        "motion_m": float(gap[near]),
                        "snap_kind": "native_edge",
                    }
                )
    return targets, report


def snap_native_nonbasal_anchors(
    case, arrays, *, limit_m=0.0001, band_width_m=0.004, snap_edges=False, _cuff_support=None
):
    """Small explicit reference change, continued jointly through the material band."""
    from scipy.sparse import coo_matrix, diags
    from scipy.sparse.csgraph import dijkstra
    from scipy.sparse.linalg import spsolve

    out = {key: np.array(value, copy=True) for key, value in arrays.items()}
    wall, _ = (_cuff_support or native_aortic_cuff_support)(case)
    ids = np.flatnonzero(arrays["fixed_mask"])
    centre, basis = arrays["frame_centre_m"], arrays["frame_basis"]
    world = arrays["reference_vertices_m"][ids] @ basis.T + centre
    target, report = native_anchor_targets(
        world,
        ids,
        set(arrays["basal_leaflet_vertex_ids"].tolist()),
        case["initial_position"],
        wall,
        limit_m,
        snap_edges=snap_edges,
    )
    displacement = np.zeros_like(arrays["reference_vertices_m"])
    displacement[ids] = (target - world) @ basis
    changed = ids[np.linalg.norm(displacement[ids], axis=1) > 1e-14]
    if len(changed):
        faces, ref = arrays["triangles"], arrays["reference_vertices_m"]
        edges = np.unique(
            np.sort(np.concatenate([faces[:, q] for q in ((0, 1), (1, 2), (2, 0))]), axis=1), axis=0
        )
        length = np.linalg.norm(ref[edges[:, 0]] - ref[edges[:, 1]], axis=1)
        a, b = np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]]
        graph = coo_matrix((np.r_[length, length], (a, b)), shape=(len(ref),) * 2).tocsr()
        distance = dijkstra(graph, directed=False, indices=changed, min_only=True)
        free = (~arrays["fixed_mask"]) & (distance < band_width_m)
        w = coo_matrix((1 / np.r_[length, length], (a, b)), shape=graph.shape).tocsr()
        laplace = diags(np.asarray(w.sum(1)).ravel()) - w
        displacement[free] = spsolve(
            laplace[free][:, free], -laplace[free][:, ~free] @ displacement[~free]
        )
        for key in ("reference_vertices_m", "start_vertices_m", "open_vertices_m"):
            out[key] += displacement
    return out, {
        "limit_m": limit_m,
        "anchors": report,
        "affected_anchors": len(report),
        "annular_basal_anchors_preserved_literally": all(
            np.array_equal(
                out[key][arrays["basal_leaflet_vertex_ids"]],
                arrays[key][arrays["basal_leaflet_vertex_ids"]],
            )
            for key in ("reference_vertices_m", "start_vertices_m", "open_vertices_m")
        ),
        "free_motion_max_m": float(
            np.linalg.norm(displacement[~arrays["fixed_mask"]], axis=1).max(initial=0)
        ),
    }


def redistribute_native_material_band(
    arrays,
    *,
    band_width_m=0.004,
    max_motion_m=0.0006,
    passes=10,
    provenance_key="aortic_connected_lumen_provenance_json",
):
    """One bounded mesh-quality pass using common convex material weights on all poses.

    Hinge/remote vertices stay literal. No wall projection or body clipping is
    performed. This is an explicit discretization/reference change.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra

    from cardioforger.valves.right_valve_templates import triangle_quality

    out = {key: np.array(value, copy=True) for key, value in arrays.items()}
    faces, fixed = arrays["triangles"], arrays["fixed_mask"]
    configs = [arrays["reference_vertices_m"].copy(), arrays["open_vertices_m"].copy()]
    original = [value.copy() for value in configs]
    normals = [_normals(value, faces) for value in original]
    edges = np.unique(
        np.sort(np.concatenate([faces[:, q] for q in ((0, 1), (1, 2), (2, 0))]), axis=1), axis=0
    )
    length = np.linalg.norm(configs[0][edges[:, 0]] - configs[0][edges[:, 1]], axis=1)
    a, b = np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]]
    graph = coo_matrix((np.r_[length, length], (a, b)), shape=(len(fixed),) * 2).tocsr()
    distance = dijkstra(graph, directed=False, indices=np.flatnonzero(fixed), min_only=True)
    free = np.flatnonzero((~fixed) & (distance < band_width_m))
    adjacent = {int(i): np.flatnonzero((faces == i).any(1)) for i in free}
    neighbours = {int(i): np.setdiff1d(np.unique(faces[adjacent[int(i)]]), [i]) for i in free}
    material = np.eye(len(fixed))
    accepted = 0
    for _ in range(passes):
        changed = False
        quality = np.maximum(*(triangle_quality(value, faces)[1] for value in configs))
        order = sorted(free.tolist(), key=lambda i: -quality[adjacent[i]].max())
        for vertex in order:
            incident = adjacent[vertex]
            before = max(triangle_quality(value, faces[incident])[1].max() for value in configs)
            if before <= 10:
                continue
            near = neighbours[vertex]
            for alpha in (0.25, 0.125, 0.0625):
                candidates = [
                    (1 - alpha) * value[vertex] + alpha * value[near].mean(0) for value in configs
                ]
                if (
                    max(
                        np.linalg.norm(candidate - source[vertex])
                        for candidate, source in zip(candidates, original, strict=True)
                    )
                    > max_motion_m
                ):
                    continue
                after, oriented = 0.0, True
                for value, candidate, normal in zip(configs, candidates, normals, strict=True):
                    old = value[vertex].copy()
                    value[vertex] = candidate
                    area, aspect = triangle_quality(value, faces[incident])
                    oriented &= bool(
                        (area > 1e-16).all()
                        and ((_normals(value, faces[incident]) * normal[incident]).sum(1) > 0).all()
                    )
                    after = max(after, float(aspect.max()))
                    value[vertex] = old
                if not oriented or after >= before * (1 - 1e-8):
                    continue
                for value, candidate in zip(configs, candidates, strict=True):
                    value[vertex] = candidate
                material[vertex] = (1 - alpha) * material[vertex] + alpha * material[near].mean(0)
                changed, accepted = True, accepted + 1
                break
        if not changed:
            break
    for key in (
        "reference_vertices_m",
        "start_vertices_m",
        "open_vertices_m",
        "vertex_thickness_m",
        "thickness_scale",
    ):
        out[key] = material @ arrays[key]
        out[key][fixed] = arrays[key][fixed]
    if "source_vertex_ids" in out:
        moved = (
            np.linalg.norm(out["reference_vertices_m"] - arrays["reference_vertices_m"], axis=1)
            > 1e-14
        )
        out["source_vertex_ids"][moved] = -1
    row, col = np.nonzero(material)
    out["quality_material_parent_rows"] = row
    out["quality_material_parent_cols"] = col
    out["quality_material_parent_weights"] = material[row, col]
    report = {
        "accepted_vertex_updates": accepted,
        "passes_max": passes,
        "material_band_width_m": band_width_m,
        "motion_cap_m": max_motion_m,
        "reference_motion_max_m": float(
            np.linalg.norm(
                out["reference_vertices_m"] - arrays["reference_vertices_m"], axis=1
            ).max()
        ),
        "open_motion_max_m": float(
            np.linalg.norm(out["open_vertices_m"] - arrays["open_vertices_m"], axis=1).max()
        ),
        "common_material_map": True,
        "all_fixed_supports_preserved_literally": True,
        "wall_projection_or_body_clipping": False,
    }
    metadata = json.loads(str(out[provenance_key]))
    metadata["material_band_quality_redistribution"] = report
    out[provenance_key] = np.asarray(json.dumps(metadata, sort_keys=True))
    return out, report


def refit_aortic_connected_lumen(case, arrays, *, device="cpu", batch_size=96):
    """Return a separate opt-in array package; retain topology and annular basal points.

    Existing wall_lumen_nodes/barycentric registration consumes the new support
    without changing the runtime operator or any older input. Native vertices
    between hinge anchors are not inferred: continuous edges and finite-thickness
    attachment require a separate geometric audit before accepting this package.
    """
    if batch_size < 1:
        raise ValueError("Positive cage-mapping batch size required")
    main, selection = connected_aortic_support(case)
    x = np.asarray(case["initial_position"], float)
    centre, basis = np.asarray(arrays["frame_centre_m"]), np.asarray(arrays["frame_basis"])
    if basis.shape != (3, 3) or not np.allclose(basis.T @ basis, np.eye(3), atol=1e-12, rtol=0):
        raise ValueError("Aortic frame must be orthonormal")
    world = lambda p: np.asarray(p, float) @ basis.T + centre  # noqa: E731
    local = lambda p: (np.asarray(p, float) - centre) @ basis  # noqa: E731
    old_root = world(arrays["root_vertices_m"])
    root_faces = np.asarray(arrays["root_triangles"], dtype=np.int64)
    tri, bary, gap = embed_on_surface(old_root, x, main, k=64)
    fitted = np.einsum("rk,rkc->rc", bary, x[main[tri]])
    basal = np.asarray(arrays["basal_root_vertex_ids"], dtype=np.int64)
    basal_motion = np.linalg.norm(fitted[basal] - old_root[basal], axis=1)
    # Preserve native bases, rather than moving them to pass a contact certificate.
    if basal_motion.max() > 1e-8:
        raise ValueError("Existing annular basal anchors are not on the connected lumen")
    old_n, new_n = _normals(old_root, root_faces), _normals(fitted, root_faces)
    area = np.linalg.norm(new_n, axis=1) / 2
    if np.any(area <= 1e-16) or np.any((old_n * new_n).sum(1) <= 0):
        raise ValueError("Connected-lumen refit collapsed or reversed a rounded-root triangle")
    inlet = _ordered_ring(arrays["root_inlet_vertex_ids"], root_faces)
    outlet = _ordered_ring(arrays["root_outlet_vertex_ids"], root_faces)
    n = len(old_root)
    cage_faces = np.vstack((root_faces, _ring_fan(inlet, n, True), _ring_fan(outlet, n + 1, True)))
    old_cage, target = _cage(old_root, inlet, outlet), _cage(fitted, inlet, outlet)
    corners = old_cage[cage_faces]
    if np.einsum("ij,ij->i", corners[:, 0], np.cross(corners[:, 1], corners[:, 2])).sum() < 0:
        cage_faces = cage_faces[:, [1, 0, 2]]
    validate_closed_genus_zero(cage_faces)
    attachment = np.asarray(arrays["attachment_leaflet_vertex_ids"], dtype=np.int64)
    root_attachment = np.asarray(arrays["attachment_root_vertex_ids"], dtype=np.int64)
    out = {key: np.array(value, copy=True) for key, value in arrays.items()}
    motion, exact_attachment_adjustment = {}, {}
    for key in ("reference_vertices_m", "start_vertices_m", "open_vertices_m"):
        if key not in arrays:
            continue
        source = world(arrays[key])
        mapped = np.concatenate(
            [
                mean_value_weights(source[i : i + batch_size], old_cage, cage_faces, device)
                @ target
                for i in range(0, len(source), batch_size)
            ]
        )
        exact_attachment_adjustment[key] = float(
            np.linalg.norm(mapped[attachment] - fitted[root_attachment], axis=1).max()
        )
        mapped[attachment] = fitted[root_attachment]
        motion[key] = {
            "max_m": float(np.linalg.norm(mapped - source, axis=1).max()),
            "p95_m": float(np.percentile(np.linalg.norm(mapped - source, axis=1), 95)),
        }
        out[key] = local(mapped)
        # Literal local correspondence avoids reintroducing numerical attachment gaps.
        out[key][attachment] = local(fitted)[root_attachment]
    out["root_vertices_m"] = local(fitted)
    out["wall_lumen_nodes"] = main[tri].copy()
    out["wall_barycentric"] = bary.copy()
    out["connected_lumen_source_triangles"] = main.copy()
    report = {
        "policy": POLICY,
        "support": selection,
        "root_motion_max_m": float(gap.max()),
        "annular_basal_motion_m": basal_motion.tolist(),
        "annular_basal_preservation_roundoff_m": 1e-8,
        "root_min_triangle_area_m2": float(area.min()),
        "root_topology_unchanged": np.array_equal(out["root_triangles"], arrays["root_triangles"]),
        "leaflet_topology_unchanged": np.array_equal(out["triangles"], arrays["triangles"]),
        "leaflet_pose_motion": motion,
        "exact_attachment_adjustment_m": exact_attachment_adjustment,
        "native_heart_modified": False,
        "continuous_attachment_qualified": False,
        "native_sealing_qualified": False,
        "runtime": "Existing wall barycentric root and mean-value cusp registration; "
        "no new operator",
    }
    out["aortic_connected_lumen_provenance_json"] = np.asarray(json.dumps(report, sort_keys=True))
    return out, report
