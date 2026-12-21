"""Tricuspid and pulmonary shell templates refitted to the hollow rings of the root-continuity mesh.

* the hinge is ON the ring: a smooth closed curve on the boundary surface of the hollow
  ring (tricuspid material 36, pulmonary material 34) that follows the rim of the orifice
  interface disk (tricuspid surface 172, pulmonary surface 174). It is obtained by
  alternating loop smoothing and closest-point projection onto the ring surface, so every
  hinge vertex carries the barycentric coordinates of a ring face and stays on the ring
  through the beat;
* the orifice is the whole disk: the hinge encloses the disk (planar areas agree to a few
  per cent) and the hydraulic ceiling is the current disk area.

Everything here is CPU preparation in the local valve frame (metres, +z downstream: into
the RV for the tricuspid, into the pulmonary trunk for the pulmonary valve). Generated
geometry is a model prior, not measured leaflet anatomy.
"""

import math

import numpy as np

DISK_SURFACES = {"mitral": 171, "tricuspid": 172, "aortic": 173, "pulmonary": 174}
RING_MATERIALS = {"mitral": 37, "tricuspid": 36, "aortic": 35, "pulmonary": 34}
RV_MATERIAL, LV_MATERIAL = 30, 31
AORTIC_DISK_SURFACE = 173
MITRAL_DISK_SURFACE = 171
TRICUSPID_FRACTIONS = (0.43, 0.27, 0.30)  # anterior, posterior, septal
TRICUSPID_LEAFLETS = ("anterior", "posterior", "septal")
# Stored in every prepared right-valves.json (mitral.chord_routing.policy) and so in the file
# hashes of the prepared data: the string keeps its earlier spelling.
MV_CHORD_ROUTING_RECORD = "legacy"

# Tricuspid chord-route fallback (acts only where the three supports leave an insertion without
# a non-crossing straight chord; every other chord keeps today's route) and the report-only
# hinge-shape warning.
TV_ROUTE_FALLBACK_RULE = "native-wall-node-fallback-v1"
TV_ROUTE_GATE = "tricuspid_chord_route"
TV_MAX_FALLBACK_CHORDS = 2  # a valve needing more refuses (its depth ladder moves on)
TV_HINGE_SHAPE_GATE = "valve_hinge_shape_outlier"
TV_HINGE_SHAPE_WARNING = (
    0.54  # smallest accepted min/max hinge plan radius (heart 823); report only
)


class TricuspidChordRouteError(ValueError):
    """An insertion has no non-crossing straight chord, neither to its three supports nor to a
    native wall node within the bound; ``gate`` names it, ``numbers`` has the record."""

    gate = TV_ROUTE_GATE

    def __init__(self, vertex, numbers):
        super().__init__(f"{TV_ROUTE_GATE}: No non-crossing chord route for insertion {vertex}")
        self.numbers = {"vertex": int(vertex), **numbers}


# ------------------------------------------------------------------ mesh helpers


def boundary_faces(cells, tags, material):
    """Mesh boundary faces (F, 3) owned by a tetrahedron of one material (its blood side)."""
    cells = np.asarray(cells)
    faces = np.concatenate(
        (cells[:, [0, 1, 2]], cells[:, [0, 1, 3]], cells[:, [0, 2, 3]], cells[:, [1, 2, 3]])
    )
    owner = np.tile(np.arange(len(cells)), 4)
    key = np.sort(faces, axis=1)
    _, inverse, counts = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    keep = (counts[inverse] == 1) & (np.asarray(tags)[owner] == material)
    return faces[keep]


def face_owner_tags(cells, tags, faces):
    """Material of the tetrahedron owning each face, -1 for faces that are no tet face
    (orifice interface disks are cavity caps, not tissue)."""
    cells = np.asarray(cells)
    all_faces = np.concatenate(
        (cells[:, [0, 1, 2]], cells[:, [0, 1, 3]], cells[:, [0, 2, 3]], cells[:, [1, 2, 3]])
    )
    owner = np.tile(np.arange(len(cells)), 4)
    lookup = {
        tuple(k): int(np.asarray(tags)[o])
        for k, o in zip(np.sort(all_faces, 1), owner, strict=True)
    }
    return np.array([lookup.get(tuple(k), -1) for k in np.sort(np.asarray(faces), 1)])


def disk_rim(triangles, surface_ids, surface):
    """Ordered rim node ids of an orifice interface disk."""
    from cardioforger.flow.coarse_flow_geometry import _rim

    return _rim(np.asarray(triangles)[np.asarray(surface_ids) == surface])


def ring_sets(data):
    """Per-valve ``{"material", "rim_node_ids", "ring_node_ids"}`` recorded by the data
    version: ``main-prepared.json`` ``root_continuity.ring_node_sets`` (root7), else the
    root-continuity manifest ``geometry.anatomical_rings``; ``{}`` when neither has them."""
    import json
    from pathlib import Path

    rings = {}
    prepared = Path(data) / "main-prepared.json"
    if prepared.exists():
        rings = json.loads(prepared.read_text()).get("root_continuity", {}).get("ring_node_sets")
        rings = rings or {}
    path = Path(data) / "root-continuity.json"
    if not rings and path.exists():
        rings = json.loads(path.read_text()).get("geometry", {}).get("anatomical_rings", {})
    return {
        name: {
            "material": int(entry["material"]),
            "rim_node_ids": np.asarray(entry["rim_node_ids"], np.int64),
            "ring_node_ids": np.asarray(entry["ring_node_ids"], np.int64),
        }
        for name, entry in rings.items()
        if isinstance(entry, dict) and "rim_node_ids" in entry and "ring_node_ids" in entry
    }


def valve_rim(case, name):
    """Ordered disk rim of ``name``; checked against the manifest rim set when recorded."""
    rim = disk_rim(case["triangles"], case["surface_ids"], DISK_SURFACES[name])
    recorded = case.get("ring_sets", {}).get(name)
    if recorded is not None and set(rim.tolist()) != set(recorded["rim_node_ids"].tolist()):
        raise ValueError(f"{name} disk rim differs from the manifest rim node set")
    return rim


def ring_material(case, name):
    recorded = case.get("ring_sets", {}).get(name)
    return RING_MATERIALS[name] if recorded is None else recorded["material"]


def polygon_area(points_xy):
    x, y = np.asarray(points_xy)[:, 0], np.asarray(points_xy)[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - y * np.roll(x, -1)))


def native_frame(case, name):
    """Local valve frame at the reference state: (center (3,), basis (3, 3) columns x, y, z).

    Center: rim centroid of the orifice disk. z: disk normal, downstream (into the RV for
    the tricuspid, into the LV for the mitral, away from the ventricles for the semilunar
    valves). In-plane reference direction: tricuspid +x toward the LV centroid (the septal
    leaflet faces +x); pulmonary +x toward the aortic disk; aortic +x toward the mitral
    disk; mitral +y toward the aortic disk (the template's anterior leaflet is at +y).
    Cusp names follow from these directions (model assumption).
    """
    x = np.asarray(case["initial_position"], float)
    cells = np.asarray(case["cells"])
    tags = np.asarray(case["parameters"])[:, 10].astype(int)
    rim = valve_rim(case, name)
    centre = x[rim].mean(0)
    _, _, axes = np.linalg.svd(x[rim] - centre, full_matrices=False)
    z = axes[2]
    ventricle = x[
        np.unique(
            cells[tags == (RV_MATERIAL if name in ("tricuspid", "pulmonary") else LV_MATERIAL)]
        )
    ].mean(0)
    z = z if (z @ (ventricle - centre) > 0) == (name in ("tricuspid", "mitral")) else -z

    def disk_centre(surface):
        return x[disk_rim(case["triangles"], case["surface_ids"], surface)].mean(0)

    target = {
        "tricuspid": lambda: x[np.unique(cells[tags == LV_MATERIAL])].mean(0),
        "pulmonary": lambda: disk_centre(AORTIC_DISK_SURFACE),
        "aortic": lambda: disk_centre(MITRAL_DISK_SURFACE),
        "mitral": lambda: disk_centre(AORTIC_DISK_SURFACE),
    }[name]()
    a = target - centre
    a -= (a @ z) * z
    a /= np.linalg.norm(a)
    if name == "mitral":  # anterior (+y) toward the aorta
        return centre, np.stack((np.cross(a, z), a, z), axis=1)
    return centre, np.stack((a, np.cross(z, a), z), axis=1)


# ------------------------------------------------------------------ hinge on the ring


def _fourier(angle, values, order):
    def features(t):
        return np.stack(
            [np.ones_like(t)] + [f(k * t) for k in range(1, order + 1) for f in (np.cos, np.sin)],
            axis=-1,
        )

    coefficients = np.linalg.lstsq(features(angle), values, rcond=None)[0]
    return lambda t: features(np.asarray(t, float)) @ coefficients


def annulus_cells(case, name):
    """Tetrahedra that carry the hinge: the hollow ring and, for the atrioventricular valves,
    the annular myocardium touching the disk rim (root6 closes the tricuspid ring there
    where material 36 is absent on 21 of 57 rim nodes)."""
    cells = np.asarray(case["cells"])
    tags = np.asarray(case["parameters"])[:, 10].astype(int)
    rim = valve_rim(case, name)
    ring = tags == ring_material(case, name)
    if name in ("pulmonary", "aortic"):
        return np.flatnonzero(ring)
    touching = np.isin(cells, rim).any(1)
    myocardium = (30, 31, 32) if name == "tricuspid" else (30, 31, 33)
    return np.flatnonzero(ring | (touching & np.isin(tags, myocardium)))


def embed_in_cells(points, nodes, cells, candidates, k=24):
    """Barycentric embedding (4 node ids, 4 weights) in the best-containing candidate tet.

    Exact at the reference state (weights may be slightly negative just outside a tet);
    the embedded point then moves with that tetrahedron's affine map.
    """
    from scipy.spatial import cKDTree

    nodes, cells = np.asarray(nodes, float), np.asarray(cells)
    candidates = np.asarray(candidates)
    tets = cells[candidates]
    _, near = cKDTree(nodes[tets].mean(1)).query(points, k=min(k, len(candidates)))
    near = np.atleast_2d(near)
    best_ids = np.zeros((len(points), 4), np.int64)
    best_w = np.zeros((len(points), 4))
    outside = np.full(len(points), np.inf)
    for column in range(near.shape[1]):
        tet = tets[near[:, column]]
        corners = nodes[tet]
        matrix = (corners[:, 1:] - corners[:, :1]).transpose(0, 2, 1)
        local = np.linalg.solve(matrix, (points - corners[:, 0])[..., None])[..., 0]
        weights = np.column_stack((1 - local.sum(1), local))
        score = np.maximum(-weights.min(1), 0)
        better = score < outside
        outside[better] = score[better]
        best_ids[better] = tet[better]
        best_w[better] = weights[better]
    reconstructed = np.einsum("pk,pkc->pc", best_w, nodes[best_ids])
    if np.abs(reconstructed - points).max() > 1e-12:
        raise ValueError("Tetrahedral hinge embedding is not exact")
    return best_ids, best_w, outside


# (plan, height) Fourier orders tried in turn; the height order stays low as long as
# possible because a wavy saddle (not the plan outline) degrades the TV closure (bench).
HINGE_ORDERS = ((4, 4), (5, 4), (6, 4), (6, 6), (8, 6), (8, 8), (10, 10), (12, 12))
HINGE_RIM_MEDIAN_M, HINGE_RIM_MAX_M = 1.0e-3, 2.5e-3
HINGE_RIM_MAX_BY_VALVE_M = {"tricuspid": 2.7e-3}


# Hinge ON the ring surface (default stack): the MV and TV hinge is the smoothed
# rim curve projected (closest point) onto the blood-facing, orifice-facing boundary faces of
# the annulus cells near the disk rim, so every hinge point lies on a ring face at the
# reference and its tetrahedral embedding keeps it there through the beat (the residual is
# the polyline between projected samples, i.e. mesh faceting). No rim-distance limit: the
# Fourier curve only smooths the zig-zag rim before projection (median rule kept).
RING_SURFACE_HINGE = ("mitral", "tricuspid")
RING_SURFACE_REACH_M = 6e-3  # faces within this distance of a rim node
ORIFICE_FACING_COS = 0.2  # outward face normal. (toward the valve axis, in plane)


def ring_surface(case, name, frame=None):
    """Orifice-facing ring faces (F, 3) near the disk rim: mesh boundary faces owned by the
    valve's annulus cells whose outward (blood-side) normal points toward the valve axis."""
    from scipy.spatial import cKDTree

    x = np.asarray(case["initial_position"], float)
    cells = np.asarray(case["cells"])
    key = "_boundary_faces"
    if key not in case:
        faces = np.concatenate(
            (cells[:, [0, 1, 2]], cells[:, [0, 1, 3]], cells[:, [0, 2, 3]], cells[:, [1, 2, 3]])
        )
        opposite = np.concatenate((cells[:, 3], cells[:, 2], cells[:, 1], cells[:, 0]))
        owner = np.tile(np.arange(len(cells)), 4)
        _, inverse, counts = np.unique(
            np.sort(faces, axis=1), axis=0, return_inverse=True, return_counts=True
        )
        once = counts[inverse.ravel()] == 1
        case[key] = (faces[once], opposite[once], owner[once])
    faces, opposite, owner = case[key]
    take = np.isin(owner, annulus_cells(case, name))
    faces, opposite = faces[take], opposite[take]
    centre, basis = native_frame(case, name) if frame is None else frame
    p = x[faces]
    normal = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    centroid = p.mean(1)
    normal *= np.sign(((centroid - x[opposite]) * normal).sum(1))[:, None]
    local = (centroid - centre) @ basis
    inward = -local[:, :2] / np.linalg.norm(local[:, :2], axis=1)[:, None]
    facing = ((normal @ basis)[:, :2] * inward).sum(1) > ORIFICE_FACING_COS
    rim = valve_rim(case, name)
    near = cKDTree(x[rim]).query(centroid)[0] < RING_SURFACE_REACH_M
    return faces[facing & near]


def meridian_projection(points, triangles_local, chunk=1024):
    """Closest point to each local point on the section of the triangles by the meridian
    half-plane through the valve axis at the point's polar angle (the angle is kept, so a
    star-shaped curve stays star-shaped). Returns (points (N, 3), found (N,))."""
    points = np.atleast_2d(np.asarray(points, float))
    tri = np.asarray(triangles_local, float)
    out = points.copy()
    found = np.zeros(len(points), bool)
    edges = ((0, 1), (1, 2), (2, 0))
    for start in range(0, len(points), chunk):
        p = points[start : start + chunk]
        theta = np.arctan2(p[:, 1], p[:, 0])
        e = np.column_stack((np.cos(theta), np.sin(theta), np.zeros_like(theta)))
        n = np.column_stack((-np.sin(theta), np.cos(theta), np.zeros_like(theta)))
        d = np.einsum("fkc,pc->pfk", tri, n)  # (P, F, 3) signed distance to the plane
        ends = []
        for a, b in edges:
            da, db = d[..., a], d[..., b]
            cross = (da * db) < 0
            t = np.where(cross, da / np.where(cross, da - db, 1.0), 0.0)
            q = tri[None, :, a] + t[..., None] * (tri[None, :, b] - tri[None, :, a])
            ends.append((cross, q))
        # each crossing triangle has two crossing edges: take them in order
        (c0, q0), (c1, q1), (c2, q2) = ends
        first = np.where(c0[..., None], q0, q1)
        second = np.where((c0 & c1)[..., None], q1, q2)
        valid = (c0.astype(int) + c1 + c2) == 2
        radial = (np.einsum("pfc,pc->pf", first, e) > 0) & (np.einsum("pfc,pc->pf", second, e) > 0)
        valid &= radial
        seg = second - first
        u = np.einsum("pfc,pfc->pf", p[:, None] - first, seg) / np.maximum(
            np.einsum("pfc,pfc->pf", seg, seg), 1e-30
        )
        closest = first + np.clip(u, 0, 1)[..., None] * seg
        dist = np.linalg.norm(closest - p[:, None], axis=2)
        dist[~valid] = np.inf
        best = np.argmin(dist, axis=1)
        ok = np.isfinite(dist[np.arange(len(p)), best])
        out[start : start + len(p)][ok] = closest[np.arange(len(p)), best][ok]
        found[start : start + len(p)] = ok
    return out, found


def _projected(smooth, case, name, frame):
    """``smooth`` (angles -> local points) followed by the meridian projection onto the
    orifice-facing ring surface; returns (callable, faces)."""
    x = np.asarray(case["initial_position"], float)
    centre, basis = frame
    faces = ring_surface(case, name, frame)
    if not len(faces):
        raise ValueError(f"No orifice-facing ring surface for the {name} hinge")
    triangles_local = (x[faces] - centre) @ basis

    def projected(angles):
        local = np.atleast_2d(smooth(np.asarray(angles, float)))
        on, found = meridian_projection(local, triangles_local)
        if not found.all():
            raise ValueError(f"{name} hinge: {int((~found).sum())} angles miss the ring surface")
        return on.reshape(np.shape(smooth(np.asarray(angles, float))))

    return projected, faces


def _fourier_pair(angle, values, plan, height):
    xy = _fourier(angle, values[:, :2], plan)
    z = _fourier(angle, values[:, 2:], height)
    return lambda t: np.concatenate((xy(t), z(t)), axis=-1)


def _hinge_fit(local_rim, order, rim_max_m=HINGE_RIM_MAX_M):
    angle = np.arctan2(local_rim[:, 1], local_rim[:, 0])
    if order is not None:
        plan, height = (order, order) if np.isscalar(order) else order
        return _fourier_pair(angle, local_rim, plan, height), [plan, height]
    for plan, height in HINGE_ORDERS:
        smooth = _fourier_pair(angle, local_rim, plan, height)
        dense = smooth(np.linspace(-np.pi, np.pi, 720, endpoint=False))
        distance = np.min(np.linalg.norm(local_rim[:, None] - dense[None], axis=2), axis=1)
        turn = np.diff(np.unwrap(np.arctan2(dense[:, 1], dense[:, 0])))
        if (
            np.median(distance) <= HINGE_RIM_MEDIAN_M
            and distance.max() <= rim_max_m
            and np.all(turn > 0)
        ):
            return smooth, [plan, height]
    raise ValueError(
        f"No smooth star-shaped hinge within 1 mm (median) / {rim_max_m * 1e3:g} mm of the rim"
    )


def ring_hinge(case, name, angles, *, order=None, on_surface=None):
    """Smooth hinge through the orifice-disk rim, attached to the ring (local frame, metres).

    The rim of a tetrahedral orifice disk zig-zags by up to 2-3 mm (mesh edges, a 3.6 mm
    tooth on the pulmonary rim); the hinge is the periodic Fourier fit of the rim in the
    valve frame, sampled at ``angles``, of the lowest (plan, height) orders
    (``HINGE_ORDERS``) whose curve stays within 1 mm (median) and 2.5 mm (max; 2.7 mm for
    the TV, ``HINGE_RIM_MAX_BY_VALVE_M``) of the rim nodes (``order`` fixes them).
    Each hinge point is embedded in its best-containing annulus tetrahedron
    (``annulus_cells``), exactly at the reference state, so the world hinge moves with the
    ring tissue. Returns ``{"local_m", "world_m",
    "cell_nodes", "weights", "frame", "rim_node_ids", "report"}``.
    """
    x = np.asarray(case["initial_position"], float)
    centre, basis = native_frame(case, name)
    rim = valve_rim(case, name)
    local_rim = (x[rim] - centre) @ basis
    if polygon_area(local_rim) < 0:
        rim = rim[::-1]
        local_rim = local_rim[::-1]
    on_surface = name in RING_SURFACE_HINGE if on_surface is None else on_surface
    rim_max = np.inf if on_surface else HINGE_RIM_MAX_BY_VALVE_M.get(name, HINGE_RIM_MAX_M)
    if on_surface and order is None and name == "tricuspid":
        order = (4, 4)  # the smooth saddle that closes (bench); the rim limit is dropped
    smooth, order = _hinge_fit(local_rim, order, rim_max)
    fitted = smooth
    if on_surface:
        smooth, surface = _projected(fitted, case, name, (centre, basis))
    local = smooth(np.asarray(angles, float))
    world = centre + local @ basis.T
    candidates = annulus_cells(case, name)
    ids, weights, outside = embed_in_cells(world, x, case["cells"], candidates)
    dense = smooth(np.linspace(-np.pi, np.pi, 720, endpoint=False))
    turn = np.diff(np.unwrap(np.arctan2(dense[:, 1], dense[:, 0])))
    rim_distance = np.min(np.linalg.norm(local_rim[:, None] - dense[None], axis=2), axis=1)
    report = {
        "valve": name,
        "disk_surface": DISK_SURFACES[name],
        "ring_material": ring_material(case, name),
        "ring_source": "manifest" if name in case.get("ring_sets", {}) else "data defaults",
        "rim_nodes": len(rim),
        "annulus_tetrahedra": len(candidates),
        "hinge_points": len(local),
        "fourier_order": order,
        "disk_planar_area_mm2": polygon_area(local_rim[:, :2]) * 1e6,
        "hinge_planar_area_mm2": polygon_area(dense[:, :2]) * 1e6,
        "rim_to_hinge_limit_mm_median_max": [HINGE_RIM_MEDIAN_M * 1e3, rim_max * 1e3],
        "rim_to_hinge_distance_mm_median_max": [
            float(np.median(rim_distance) * 1e3),
            float(rim_distance.max() * 1e3),
        ],
        "hinge_outside_tetrahedron_barycentric_max": float(outside.max()),
        "hinge_height_range_mm": [float(local[:, 2].min() * 1e3), float(local[:, 2].max() * 1e3)],
        "angles_monotone": bool(np.all(turn > 0)),
        "binding": "barycentric in the best-containing annulus tetrahedron (exact at reference)",
    }
    if on_surface:
        from cardioforger.valves.root_binding import embed_on_surface

        fit_dense = fitted(np.linspace(-np.pi, np.pi, 720, endpoint=False))
        shift = np.linalg.norm(dense - fit_dense, axis=1)
        _, _, gap = embed_on_surface(centre + dense @ basis.T, x, surface)
        report.update(
            hinge_on="ring surface: smoothed rim curve projected onto the orifice-facing "
            "annulus boundary faces in the meridian half-plane (polar angle kept)",
            rim_to_hinge_limit_mm_median_max=[HINGE_RIM_MEDIAN_M * 1e3, None],
            ring_surface_faces=len(surface),
            projection_shift_mm_median_max=[
                float(np.median(shift) * 1e3),
                float(shift.max() * 1e3),
            ],
            hinge_to_ring_surface_mm_max=float(gap.max() * 1e3),
        )
    if not report["angles_monotone"]:
        raise ValueError(f"{name} hinge is not star-shaped about the valve axis: {report}")
    return {
        "local_m": local,
        "world_m": world,
        "cell_nodes": ids,
        "weights": weights,
        "frame": (centre, basis),
        "rim_node_ids": rim,
        "smooth": smooth,
        "report": report,
    }


def triangle_quality(vertices, triangles):
    """Areas (m^2) and aspect ratios (longest edge / (2 sqrt(3) inradius), 1 = equilateral)."""
    p = np.asarray(vertices)[np.asarray(triangles)]
    a = np.linalg.norm(p[..., 1, :] - p[..., 2, :], axis=-1)
    b = np.linalg.norm(p[..., 2, :] - p[..., 0, :], axis=-1)
    c = np.linalg.norm(p[..., 0, :] - p[..., 1, :], axis=-1)
    area = 0.5 * np.linalg.norm(
        np.cross(p[..., 1, :] - p[..., 0, :], p[..., 2, :] - p[..., 0, :]), axis=-1
    )
    s = 0.5 * (a + b + c)
    inradius = area / np.maximum(s, 1e-30)
    longest = np.maximum(np.maximum(a, b), c)
    aspect = longest / np.maximum(2 * math.sqrt(3) * inradius, 1e-30)
    return area, aspect


# ------------------------------------------------------------------ tricuspid leaflets

TRICUSPID_DESIGN = {
    # Sectors, off-center shallow meeting point, 18 chord bundles, three supports.
    "sector_fractions": TRICUSPID_FRACTIONS,
    "meeting_point_m": (0.002, 0.0, 0.004),
    # Dynamic corrections of the static review design (pressure-hold bench, 25 mmHg
    # closure; the review left tension and slack unsolved). With the review's 0.65 mm
    # belly, 2 mm band and tips 28 mm below the commissures the loaded leaflets billow
    # toward the RA, the free edges retract 1-3 mm from the coaptation rays and 54 mm2
    # stay open. A 3 mm ventricular belly (closed arc length that absorbs the systolic
    # billow, the MV ventricular-belly rule), a 6 mm coaptation band (normal tricuspid
    # coaptation length) and tips 24 mm deep at 0.45 of the commissure plan position
    # (inward chord component holds the free edges at the center) close to 9 mm2.
    "belly_m": 0.003,
    "coaptation_band_m": 0.006,
    "papillary_depth_m": 0.024,
    "papillary_plan_ratio": 0.45,
    "chord_slack_m": 0.0,
    "native_septal_support": True,
    "marginal_columns": (4, 9, 15, 20),
    "body_row_column": (7, (8, 16)),
    "thickness_m": 0.4e-3,
    "post_inset_m": 2e-3,
    "commissure_taper": 0.15,
    # Per leaflet (anterior, posterior, septal). The septal leaflet hangs at 60 deg from
    # the valve axis: with the MV's 28 deg it reaches the septal wall in diastole (3.8 mm
    # coupled penetration); 60 deg keeps it at 1.2-1.4 mm (template change, no wall term).
    "funnel_angle_deg": (28.0, 28.0, 60.0),
    # Stress-free free-edge curl toward the valve axis (quadratic in hanging arc length);
    # 0 is the plain MV funnel.
    "free_edge_inward_m": 0.0,
    "rows": 10,
    "band_rows": 2,
    "columns": 24,
}


def _smoothstep(q):
    q = np.clip(q, 0.0, 1.0)
    return q * q * (3 - 2 * q)


def tricuspid_template(hinge, *, refine=1, design=None):
    """Three-leaflet tricuspid ShellMesh in the local frame (stress-free funnel reference).

    ``hinge(angles)`` returns local hinge points. Closed construction (chord rest lengths,
    closed design pose): each leaflet spans its sector (43/27/30 %, septal centered on +x)
    from the hinge to two coaptation rays that run from the inset commissure posts to the
    off-center meeting point (2, 0, 4) mm, with a 0.65 mm belly into the RV and a 2 mm
    contact band hanging into the RV. Bands start half a band thickness apart (MV rule).
    Stress-free reference: the MV ch4 funnel, every column hanging straight from its
    hinge point at 28 deg toward its closed free-edge point with the closed hinge-to-node
    distances. Fixed: hinge row and commissure posts. Returns ``(mesh, info)``; ``info``
    holds the closed pose and the grid ids used for chord insertions.
    """
    from cardioforger.components.leaflet_shell import ShellMesh

    d = {**TRICUSPID_DESIGN, **(design or {})}
    rows, band_rows, columns = (refine * d[k] for k in ("rows", "band_rows", "columns"))
    fractions = np.asarray(d["sector_fractions"])
    stops = np.r_[0, np.cumsum(fractions)] * 2 * np.pi
    stops -= 0.5 * (stops[2] + stops[3])  # septal sector centered on +x
    meeting = np.asarray(d["meeting_point_m"], float)
    h = d["thickness_m"]
    commissures = hinge(stops[:3])
    posts = []
    for c in commissures:
        direction = meeting - c
        direction /= np.linalg.norm(direction)
        posts.append(c + d["post_inset_m"] * direction)
    posts = np.array(posts)
    vertices, closed, triangles, leaflet_ids, fixed, scales = [], [], [], [], [], []
    grids, logical_columns = [], []
    total_rows = rows + band_rows
    for k in range(3):
        u = np.linspace(0, 1, refine * d["columns"] + 1)
        angles = np.linspace(stops[k], stops[k + 1], refine * d["columns"] + 1)
        columns = len(u) - 1
        logical_columns.append(
            np.array([np.argmin(np.abs(u - j / d["columns"])) for j in range(d["columns"] + 1)])
        )
        attach = hinge(angles)
        start_post, end_post = posts[k], posts[(k + 1) % 3]
        sector_centre = 0.5 * (stops[k] + stops[k + 1])
        outward = np.array([np.cos(sector_centre), np.sin(sector_centre), 0.0])
        grid = np.zeros((total_rows + 1, columns + 1, 3))
        for j in range(columns + 1):
            s = j / columns
            if s <= 0.5:
                line = start_post + 2 * s * (meeting - start_post)
                tangent = meeting - start_post
            else:
                line = meeting + (2 * s - 1) * (end_post - meeting)
                tangent = end_post - meeting
            end = j in (0, columns)
            taper = _smoothstep(min(s, 1 - s) / d["commissure_taper"])
            normal = np.array([-tangent[1], tangent[0], 0.0])
            normal /= np.linalg.norm(normal)
            if normal @ outward < 0:
                normal = -normal
            top = line + normal * 0.5 * 1.5 * 1.02 * h * (0.0 if end else 1.0)
            bottom = top + np.array([0.0, 0.0, d["coaptation_band_m"]]) * taper
            for i in range(rows + 1):
                t = i / rows
                p = attach[j] + t * (top - attach[j])
                p[2] += d["belly_m"] * math.sin(math.pi * t) * math.sin(math.pi * s) * taper
                if end:  # fixed commissure post from the hinge to its inset point
                    p = attach[j] + t * (top - attach[j])
                grid[i, j] = p
            for i in range(1, band_rows + 1):
                grid[rows + i, j] = top + i / band_rows * (bottom - top)
        # Funnel stress-free reference (MV ch4): straight hanging columns.
        funnel = d["funnel_angle_deg"]
        alpha = math.radians(funnel[k] if isinstance(funnel, (list, tuple)) else funnel)
        relaxed = grid.copy()
        for j in range(1, columns):
            s = j / columns
            blend = _smoothstep(min(s, 1 - s) / d["commissure_taper"])
            a = grid[0, j]
            inward = grid[-1, j] - a
            inward[2] = 0.0
            inward /= max(np.linalg.norm(inward), 1e-12)
            direction = math.cos(alpha) * np.array([0.0, 0.0, 1.0]) + math.sin(alpha) * inward
            arc = np.maximum.accumulate(np.linalg.norm(grid[:, j] - a, axis=1))
            curl = d["free_edge_inward_m"] * (arc / max(arc[-1], 1e-12)) ** 2
            for i in range(1, total_rows + 1):
                hanging = a + arc[i] * direction + curl[i] * inward
                relaxed[i, j] = (1 - blend) * grid[i, j] + blend * hanging
        offset = len(vertices)
        vertices.extend(relaxed.reshape(-1, 3))
        closed.extend(grid.reshape(-1, 3))
        grids.append(
            offset + np.arange((total_rows + 1) * (columns + 1)).reshape(total_rows + 1, -1)
        )
        for i in range(total_rows + 1):
            band = min(max((i - rows) / band_rows, 0.0), 1.0)
            for j in range(columns + 1):
                fixed.append(i == 0 or j in (0, columns))
                scales.append(1 + 0.5 * band)
        for i in range(total_rows):
            for j in range(columns):
                v00 = offset + i * (columns + 1) + j
                v01, v10, v11 = v00 + 1, v00 + columns + 1, v00 + columns + 2
                triangles += [(v00, v01, v11), (v00, v11, v10)]
                leaflet_ids += [k, k]
    vertices, closed = np.array(vertices), np.array(closed)
    triangles, leaflet_ids = np.array(triangles), np.array(leaflet_ids)
    for k in range(3):
        selected = leaflet_ids == k
        tri = triangles[selected]
        normal = np.cross(
            closed[tri[:, 1]] - closed[tri[:, 0]], closed[tri[:, 2]] - closed[tri[:, 0]]
        )
        if normal[:, 2].sum() < 0:
            triangles[selected] = tri[:, [0, 2, 1]]
    corners = vertices[triangles]
    area_ref = 0.5 * np.linalg.norm(
        np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1
    )
    corners = closed[triangles]
    area_closed = 0.5 * np.linalg.norm(
        np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1
    )
    keep = (area_ref > 1e-13) & (area_closed > 1e-13)
    used = np.zeros(len(vertices), bool)
    used[triangles[keep].ravel()] = True
    index = -np.ones(len(vertices), np.int64)
    index[used] = np.arange(used.sum())
    mesh = ShellMesh(
        vertices[used],
        index[triangles[keep]],
        leaflet_ids[keep],
        np.array(fixed)[used],
    )
    mesh.thickness_scale = np.array(scales)[used]
    info = {
        "closed_vertices_m": closed[used],
        "grids": [index[g] for g in grids],
        "logical_columns": logical_columns,
        "posts_m": posts,
        "commissures_m": commissures,
        "stops_rad": stops,
        "design": {k: (list(v) if isinstance(v, tuple) else v) for k, v in d.items()},
        "refine": refine,
    }
    return mesh, info


def tricuspid_supports(case, hinge, info):
    """Two generated papillary tips and one native septal-side RV wall node (local frame).

    Review rule: targets below the three commissure hinge points (depth and plan ratio of
    ``TRICUSPID_DESIGN``); the first two are
    generated papillary-tip proxies, the third is replaced by the closest RV endocardial
    node (surface 130, myocardial owner) deeper than 16 mm. No papillary muscle body.
    """
    x = np.asarray(case["initial_position"], float)
    tags = np.asarray(case["parameters"])[:, 10].astype(int)
    centre, basis = hinge["frame"]
    points = (x - centre) @ basis
    faces = np.asarray(case["triangles"])[np.asarray(case["surface_ids"]) == 130]
    owners = face_owner_tags(case["cells"], tags, faces)
    candidates = np.unique(faces[np.isin(owners, (RV_MATERIAL, LV_MATERIAL))])
    candidates = candidates[points[candidates, 2] > 0.016]
    targets = info["commissures_m"].copy()
    targets[:, :2] *= info["design"]["papillary_plan_ratio"]
    targets[:, 2] = info["design"]["papillary_depth_m"]
    wall = int(candidates[np.argmin(np.linalg.norm(points[candidates] - targets[2], axis=1))])
    supports = targets.copy()
    if info["design"].get("native_septal_support", True):
        supports[2] = points[wall]
    return supports, wall


def tricuspid_wall_pool(case, hinge):
    """Native RV endocardial nodes the third support is drawn from (surface 130, RV or LV owner,
    deeper than 16 mm in the local frame): ``(node ids, local points)``."""
    x = np.asarray(case["initial_position"], float)
    tags = np.asarray(case["parameters"])[:, 10].astype(int)
    centre, basis = hinge["frame"]
    points = (x - centre) @ basis
    faces = np.asarray(case["triangles"])[np.asarray(case["surface_ids"]) == 130]
    owners = face_owner_tags(case["cells"], tags, faces)
    candidates = np.unique(faces[np.isin(owners, (RV_MATERIAL, LV_MATERIAL))])
    candidates = candidates[points[candidates, 2] > 0.016]
    return candidates, points[candidates]


def _radius_stats_mm(points):
    radius = np.linalg.norm(np.asarray(points, float)[:, :2], axis=1) * 1e3
    return {
        "min": float(radius.min()),
        "median": float(np.median(radius)),
        "max": float(radius.max()),
        "min_over_max": float(radius.min() / radius.max()),
    }


def hinge_shape(hinge, samples=96):
    """Plan radius (mm, local frame) of a valve hinge curve sampled at ``samples`` angles: min,
    median, max and min over max. Report only."""
    angles = np.linspace(-np.pi, np.pi, samples, endpoint=False)
    return {
        "source": f"hinge curve at {samples} angles",
        "plan_radius_mm": _radius_stats_mm(np.asarray(hinge["smooth"](angles))),
    }


def tricuspid_hinge_shape(coarse, info):
    """Hinge shape of the tricuspid template (hinge rows of the three leaflets, as the chord
    search sees them) and the reference plan radius of each leaflet's free edge. Report only; the
    warning ``valve_hinge_shape_outlier`` names a min over max below ``TV_HINGE_SHAPE_WARNING``."""
    reference = np.asarray(coarse.vertices)
    d = info["design"]
    refine = info["refine"]
    free_row = refine * (d["rows"] + d["band_rows"])
    grids = [np.asarray(g) for g in info["grids"]]
    hinge_points = np.concatenate([reference[g[0][g[0] >= 0]] for g in grids])
    stats = _radius_stats_mm(hinge_points)
    ratio = stats["min_over_max"]
    return {
        "source": "template hinge rows of the three leaflets (local frame)",
        "plan_radius_mm": stats,
        "free_edge_reference_plan_radius_mm": {
            name: {
                k: v
                for k, v in _radius_stats_mm(reference[g[free_row][g[free_row] >= 0]]).items()
                if k != "min_over_max"
            }
            for name, g in zip(TRICUSPID_LEAFLETS, grids, strict=True)
        },
        "warning_threshold_min_over_max": TV_HINGE_SHAPE_WARNING,
        "warnings": [TV_HINGE_SHAPE_GATE] if ratio < TV_HINGE_SHAPE_WARNING else [],
    }


def _crossing_triangles(start, end, triangles):
    """Indices of the triangles ``_segment_crosses_shell`` counts as crossed by the segment
    (same algebra; for records only)."""
    direction = end - start
    edge1, edge2 = triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    h = np.cross(direction, edge2)
    determinant = np.einsum("ij,ij->i", edge1, h)
    keep = np.abs(determinant) > 1e-14
    inverse = np.divide(1.0, determinant, out=np.zeros_like(determinant), where=keep)
    relative = start - triangles[:, 0]
    u = np.einsum("ij,ij->i", relative, h) * inverse
    q = np.cross(relative, edge1)
    v = np.einsum("j,ij->i", direction, q) * inverse
    t = np.einsum("ij,ij->i", edge2, q) * inverse
    epsilon = 1e-8
    mask = keep & (u > epsilon) & (v > epsilon) & (u + v < 1 - epsilon) & (t > epsilon)
    return np.flatnonzero(mask & (t < 1 - epsilon))


def _vertex_normal(vertices, triangles, vertex):
    incident = triangles[(triangles == vertex).any(axis=1)]
    corners = vertices[incident]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    mean = normals.mean(axis=0)
    return mean / np.linalg.norm(mean)


# MV ch preset chordal law: E 40 MPa, 0.5 mm2 per chordal group (shell_bench PRESETS).
CHORD_GROUP_EA_N = 40e6 * 0.5e-6


def tricuspid_chordae(mesh, info, supports, wall_pool=None, max_fallback=TV_MAX_FALLBACK_CHORDS):
    """Chord strands (vertex, anchor position, closed rest length, strut flag) and bundles.

    Review layout: four marginal and two body bundles per leaflet (18). Each bundle runs to
    the nearest support whose straight segment crosses neither the closed nor the reference
    leaflet surface. Marginal bundles fan out over the free edge as in the MV template:
    every interior free-edge vertex is a strand of its nearest marginal bundle (same
    support); body bundles are single strands. Rest length: closed-design distance.

    Fallback (``native-wall-node-fallback-v1``), only for an insertion that none of the three
    supports reaches without a crossing: ``wall_pool()`` (``tricuspid_wall_pool``) gives native RV
    wall nodes; the nearest one no farther from the closed vertex than the farthest regular
    support, whose straight segment crosses neither pose, becomes an extra anchor (index 3 and up
    of ``info["chord_anchor_catalog"]``). Every chord the search routes today takes the identical
    path. Without such a node, or for a valve that needs the fallback for more than
    ``max_fallback`` chords, a ``TricuspidChordRouteError`` carries the record.
    """
    from cardioforger.valves.valve_geometry import _segment_crosses_shell

    refine = info["refine"]
    d = info["design"]
    rows, band_rows, columns = (refine * d[k] for k in ("rows", "band_rows", "columns"))
    body_row, body_columns = d["body_row_column"]
    closed = info["closed_vertices_m"]
    reference = np.asarray(mesh.vertices)
    shells = ((closed, closed[mesh.triangles]), (reference, reference[mesh.triangles]))

    extra_anchors, extra_nodes, fallback = [], [], []
    pool = {}
    poses = (("closed", closed, shells[0][1]), ("reference", reference, shells[1][1]))

    def route(vertex, where=None):
        order = np.argsort(np.linalg.norm(supports - closed[vertex], axis=1), kind="stable")
        for k in order:
            if not any(_segment_crosses_shell(supports[k], p[vertex], t) for p, t in shells):
                return int(k)
        return fall_back(vertex, order, where or {})

    def regular_supports(vertex, order):
        return [
            {
                "support": int(k),
                "distance_mm": float(np.linalg.norm(supports[k] - closed[vertex]) * 1e3),
                **{
                    name: _crossing_triangles(supports[k], p[vertex], t).tolist()
                    for name, p, t in poses
                },
            }
            for k in order
        ]

    def fall_back(vertex, order, where):
        if len(fallback) >= max_fallback:
            raise TricuspidChordRouteError(
                vertex,
                {
                    **where,
                    "rule": TV_ROUTE_FALLBACK_RULE,
                    "reason": f"more than {max_fallback} chords need the fallback",
                    "fallback_chords_so_far": [
                        {k: c[k] for k in ("leaflet", "kind", "column", "vertex", "wall_node")}
                        for c in fallback
                    ],
                    "regular_supports": regular_supports(vertex, order),
                },
            )
        if not pool:
            nodes, points = wall_pool() if wall_pool else (np.zeros(0, np.int64), np.zeros((0, 3)))
            pool["nodes"], pool["points"] = nodes, points
        bound = float(np.linalg.norm(supports - closed[vertex], axis=1).max())
        distance = np.linalg.norm(pool["points"] - closed[vertex], axis=1)
        within = np.flatnonzero(distance <= bound)
        within = within[np.argsort(distance[within], kind="stable")]
        for tried, j in enumerate(within, start=1):
            point = pool["points"][j]
            if any(_segment_crosses_shell(point, p[vertex], t) for p, t in shells):
                continue
            node = int(pool["nodes"][j])
            if node not in extra_nodes:
                extra_nodes.append(node)
                extra_anchors.append(point.copy())
            index = 3 + extra_nodes.index(node)
            fallback.append(
                {
                    **where,
                    "vertex": int(vertex),
                    "rule": TV_ROUTE_FALLBACK_RULE,
                    "wall_node": node,
                    "anchor_index": index,
                    "anchor_local_mm": (point * 1e3).tolist(),
                    "distance_mm": float(distance[j] * 1e3),
                    "bound_mm": bound * 1e3,
                    "candidates_tried": tried,
                    "chord_normal_cosine": {
                        name: float(
                            (point - p[vertex])
                            @ _vertex_normal(p, mesh.triangles, vertex)
                            / np.linalg.norm(point - p[vertex])
                        )
                        for name, p, _ in poses
                    },
                    "regular_supports_rejected": regular_supports(vertex, order),
                }
            )
            return index
        raise TricuspidChordRouteError(
            vertex,
            {
                **where,
                "rule": TV_ROUTE_FALLBACK_RULE,
                "bound_mm": bound * 1e3,
                "wall_pool_nodes": len(pool["nodes"]),
                "wall_nodes_within_bound": len(within),
                "nearest_wall_node_mm": float(distance.min() * 1e3) if len(distance) else None,
                "regular_supports": regular_supports(vertex, order),
            },
        )

    strands, anchors, strut, bundles = [], [], [], []
    bundle_ids = []
    marginal = np.asarray(d["marginal_columns"]) * refine
    for leaflet, grid in enumerate(info["grids"]):
        free = grid[rows + band_rows]
        logical = info.get("logical_columns", [np.arange(columns + 1)] * 3)[leaflet]
        supports_of = {}
        bundle_of = {}
        for column in marginal:
            supports_of[column] = route(
                free[logical[column]],
                {"leaflet": leaflet, "kind": "marginal", "column": int(column)},
            )
            bundle_of[column] = len(bundles)
            if supports_of[column] >= 3:
                fallback[-1]["bundle"] = len(bundles)
            bundles.append(
                {
                    "leaflet": leaflet,
                    "kind": "marginal",
                    "column": int(column),
                    "support": supports_of[column],
                }
            )
        for column in range(1, columns):
            nearest = marginal[np.argmin(np.abs(marginal - column))]
            if free[logical[column]] < 0:
                raise ValueError("A free-edge vertex was removed with a degenerate triangle")
            strands.append(free[logical[column]])
            anchors.append(supports_of[nearest])
            strut.append(False)
            bundle_ids.append(bundle_of[nearest])
        for column in body_columns:
            vertex = grid[body_row * refine, logical[column]]
            k = route(vertex, {"leaflet": leaflet, "kind": "body", "column": int(column * refine)})
            bundle_ids.append(len(bundles))
            if k >= 3:
                fallback[-1]["bundle"] = len(bundles)
            bundles.append(
                {"leaflet": leaflet, "kind": "body", "column": int(column * refine), "support": k}
            )
            strands.append(vertex)
            anchors.append(k)
            strut.append(True)
    strands, anchors = np.asarray(strands, np.int64), np.asarray(anchors, np.int64)
    strut = np.asarray(strut)
    catalog = np.vstack([supports, *extra_anchors]) if extra_anchors else supports
    rest = np.linalg.norm(closed[strands] - catalog[anchors], axis=1) + d["chord_slack_m"]
    info["chord_bundle_ids"] = np.asarray(bundle_ids, np.int64)
    info["chord_anchor_catalog"] = catalog
    info["chord_extra_wall_nodes"] = np.asarray(extra_nodes, np.int64)
    for entry in fallback:
        entry["strands"] = int((np.asarray(bundle_ids) == entry["bundle"]).sum())
    info["chord_route_fallback"] = fallback
    return strands, anchors, rest, strut, bundles


def build_tricuspid_shell(
    case,
    *,
    edge_m=1.2e-3,
    refine=4,
    design=None,
):
    """Regularized tricuspid ShellMesh (local frame) with chordae, plus its hinge binding.

    The coarse and the ``refine``-times finer constructions are remeshed to near-uniform
    ``edge_m`` triangles (``shell_regularize.regularize_template``, the MV v2r recipe);
    fixed vertices and chord insertions are kept. Returns ``(mesh, report, arrays)``.
    """
    from dataclasses import replace

    from cardioforger.components.shell_regularize import (
        regularize_template,
        template_quality,
    )

    hinge = ring_hinge(case, "tricuspid", np.zeros(3))
    smooth = hinge["smooth"]
    coarse, info = tricuspid_template(smooth, refine=1, design=design)
    fine, fine_info = tricuspid_template(smooth, refine=refine, design=design)
    supports, wall_node = tricuspid_supports(case, hinge, info)
    shape_record = tricuspid_hinge_shape(coarse, info)
    insertions, routes, rest, strut, bundles = tricuspid_chordae(
        coarse, info, supports, wall_pool=lambda: tricuspid_wall_pool(case, hinge)
    )
    catalog = info["chord_anchor_catalog"]
    coarse = replace(
        coarse,
        chords=np.column_stack((insertions, np.arange(len(insertions)))),
        chord_anchors=catalog[routes],
        chord_rest_m=rest,
        chord_strut=strut,
    )
    # The fine construction carries both the reference (funnel) and the closed pose; keep
    # all fixed vertices so the hinge stays exactly the ring-bound curve.
    fine_closed = fine_info["closed_vertices_m"]
    fine.start_vertices = fine_closed.copy()  # used only to transport the closed pose
    mesh, report = regularize_template(coarse, fine, edge_m)
    # Remeshing selects fine vertices or bisection midpoints, carrying both poses.
    closed = np.asarray(mesh.start_vertices, float).copy()
    mesh = replace(mesh, start_vertices=None)
    area, aspect = triangle_quality(mesh.vertices, mesh.triangles)
    area_closed, aspect_closed = triangle_quality(closed, mesh.triangles)
    arrays = {
        "reference_vertices_m": np.asarray(mesh.vertices),
        "closed_vertices_m": closed,
        "triangles": np.asarray(mesh.triangles),
        "triangle_leaflet_ids": np.asarray(mesh.leaflet_of_triangle),
        "fixed_mask": np.asarray(mesh.fixed),
        "thickness_scale": np.asarray(mesh.thickness_scale),
        "chords": np.asarray(mesh.chords),
        "chord_anchors_m": np.asarray(mesh.chord_anchors),
        "chord_rest_m": np.asarray(mesh.chord_rest_m),
        "chord_strut": np.asarray(mesh.chord_strut, bool),
        "chord_support_index": routes,
        "chord_marginal_ea_n": np.float64(CHORD_GROUP_EA_N * 12 / int((~strut).sum())),
        "supports_m": supports,
        "support_wall_node": np.int64(wall_node),
    }
    fallback = info["chord_route_fallback"]
    if fallback:
        arrays["chord_extra_anchors_m"] = catalog[len(supports) :]
        arrays["chord_extra_anchor_wall_nodes"] = info["chord_extra_wall_nodes"]
    report = {
        "hinge": hinge["report"],
        "regularization": report,
        "quality_reference": template_quality(mesh),
        "min_triangle_area_mm2": {
            "reference": float(area.min() * 1e6),
            "closed": float(area_closed.min() * 1e6),
        },
        "max_aspect": {"reference": float(aspect.max()), "closed": float(aspect_closed.max())},
        "chordae": {
            "bundles": len(bundles),
            "bundle_layout": bundles,
            "marginal_strands": int((~strut).sum()),
            "body_strands": int(strut.sum()),
            "marginal_strand_ea_n": CHORD_GROUP_EA_N * 12 / int((~strut).sum()),
            "ea_rule": "MV ch law: E 40 MPa x 0.5 mm2 per group, 12 marginal groups shared "
            "by the free-edge strands; body strands use the MV strut EA (10 N)",
            "support_types": [
                "generated papillary tip",
                "generated papillary tip",
                "native septal-side RV wall node",
            ],
            "native_wall_source_node_id": wall_node,
            "routes_per_support": np.bincount(routes, minlength=3).tolist(),
            "route_fallback": {
                "rule": TV_ROUTE_FALLBACK_RULE,
                "used": len(fallback),
                "bound": "no farther from the closed-pose vertex than the farthest of the "
                "insertion's three regular supports",
                "chords": fallback,
            },
            "rest_length_mm_range": [float(rest.min() * 1e3), float(rest.max() * 1e3)],
            "rest_length_rule": "closed-design distance (taut at closure), MV rule",
        },
        "design": info["design"],
        "hinge_shape": shape_record,
        "warnings": list(shape_record["warnings"]),
    }
    return mesh, report, arrays, hinge


# ------------------------------------------------------------------ pulmonary root and cusps

# Rounded aortic construction with pulmonary dimensions, scaled in plan to the native annulus
# (heights unscaled).
PULMONARY_SPEC = {
    "annulus_radius_m": 0.012,
    "commissure_height_m": 0.012,
    "stj_radius_m": 0.0124,
    "sinus_radius_m": 0.014,
    "sinus_lobe_amplitude_m": 0.0008,
    "free_edge_centre_height_m": 0.010,
    "coaptation_band_height_m": 0.002,
    "thickness_m": 0.00035,
    "band_thickness_scale": 1.15,
    "nodule_thickness_scale": 1.5,
    "open_side_rounding_m": 0.001,
    "across": 24,
    "radial": 10,
    "band_rows": 3,
}
# Generator cusp centers are 90/210/330 deg; -30 deg puts two cusps at +-60 deg about the
# aortic side (+x) and one at 180 deg (away from the aorta).
PULMONARY_ROLL_DEG = -30.0
ROUNDED_ROLL_DEG = {"pulmonary": PULMONARY_ROLL_DEG, "aortic": -20.0}


def _polar_hinge(smooth, samples=1440):
    """Hinge radius and height as periodic functions of the local polar angle."""
    return _polar_curve(smooth(np.linspace(-np.pi, np.pi, samples, endpoint=False)))


def _polar_curve(dense):
    """Radius and height of a star-shaped closed curve as functions of the polar angle."""
    dense = np.asarray(dense, float)
    angle = np.unwrap(np.arctan2(dense[:, 1], dense[:, 0]))
    order = np.argsort(angle, kind="stable")
    angle, dense = angle[order], dense[order]
    radius = np.hypot(dense[:, 0], dense[:, 1])
    a = np.r_[angle - 2 * np.pi, angle, angle + 2 * np.pi]

    def evaluate(theta):
        theta = np.mod(np.asarray(theta, float) - angle[0], 2 * np.pi) + angle[0]
        return np.interp(theta, a, np.tile(radius, 3)), np.interp(theta, a, np.tile(dense[:, 2], 3))

    return evaluate


def map_rounded_to_hinge(points, polar, spec, roll_deg=None):
    """Template (r, theta, z) -> local valve frame: plan radius scaled to the hinge radius at
    theta, hinge height added and faded to zero at the commissure height."""
    p = np.asarray(points, float)
    roll = math.radians(PULMONARY_ROLL_DEG if roll_deg is None else roll_deg)
    c, s = math.cos(roll), math.sin(roll)
    xy = p[:, :2] @ np.array([[c, s], [-s, c]])
    theta = np.arctan2(xy[:, 1], xy[:, 0])
    radius, height = polar(theta)
    scale = radius / spec["annulus_radius_m"]
    u = np.clip(p[:, 2] / spec["commissure_height_m"], 0.0, 1.0)
    out = np.empty_like(p)
    out[:, :2] = xy * scale[:, None]
    out[:, 2] = p[:, 2] + height * (1 - u)
    return out


def _root_chart(points, spec):
    """Unrolled chart (theta, z) of template root points (before the hinge mapping)."""
    p = np.asarray(points, float)
    return np.arctan2(p[:, 1], p[:, 0]), p[:, 2]


def remesh_rounded_root(design, arrays, polar, spec, *, spacing_m=1.2e-3, roll_deg=None):
    """Quality root triangulation that keeps the inlet/outlet rings and attachment vertices.

    The generator's root rows converge on the scalloped attachment and leave slivers (the AV root
    has 97 triangles with aspect > 10). Here the root is re-triangulated by a periodic Delaunay
    triangulation in the unrolled (theta * mean radius, z) chart: required vertices (inlet ring,
    outlet ring, every attachment vertex) plus a regular interior lattice at ``spacing_m`` kept at
    least half a spacing from them; positions on the same analytic surface. Attachment ids are
    renumbered; leaflets are untouched.
    """
    from scipy.spatial import Delaunay

    from cardioforger.components.rounded_aortic_geometry import (
        RoundedAorticSpec,
        _surface,
    )

    rounded = RoundedAorticSpec(**spec)
    old_root = design["root_vertices_m"]
    theta_old, z_old = _root_chart(old_root, spec)
    inlet, outlet = arrays["root_inlet_vertex_ids"], arrays["root_outlet_vertex_ids"]
    attached = np.unique(arrays["attachment_root_vertex_ids"])
    # Near each basal point the scalloped attachment is tangent to the inlet ring and only
    # a few tenths of a mm above it. Attachment vertices lower than ``basal_band_m`` join the
    # inlet loop (their exact coordinates kept; level with the ring in the chart only) and
    # ring points between them are dropped, so no sliver crescent remains under the nadir.
    basal_band_m = 0.3e-3
    low = attached[(z_old[attached] < basal_band_m) & ~np.isin(attached, inlet)]
    keep_inlet = np.ones(len(inlet), bool)
    for basal in arrays["basal_root_vertex_ids"]:
        cluster = low[np.abs(np.angle(np.exp(1j * (theta_old[low] - theta_old[basal])))) < 0.6]
        if not len(cluster):
            continue
        spread = np.angle(np.exp(1j * (theta_old[cluster] - theta_old[basal])))
        lo, hi = spread.min(), spread.max()
        offset = np.angle(np.exp(1j * (theta_old[inlet] - theta_old[basal])))
        keep_inlet &= ~((offset > lo - 1e-9) & (offset < hi + 1e-9) & (inlet != basal))
    inlet = np.concatenate((inlet[keep_inlet], low))
    inlet = inlet[np.argsort(np.mod(theta_old[inlet] - np.pi / 6, 2 * np.pi), kind="stable")]
    required = np.unique(np.concatenate((inlet, outlet, attached)))
    height = spec["commissure_height_m"]
    mean_radius = float(np.mean(polar(np.linspace(-np.pi, np.pi, 72, endpoint=False))[0]))
    rows = max(2, round(height / spacing_m))
    columns = max(36, round(2 * np.pi * mean_radius / spacing_m))
    grid_theta, grid_z = np.meshgrid(
        np.pi / 6 + (np.arange(columns) + 0.5) * 2 * np.pi / columns,
        np.linspace(0, height, rows + 1)[1:-1],
    )
    # Staggered (hexagonal) rows and a fixed tiny jitter: no co-circular lattice quads, so
    # the periodic copies of the Delaunay triangulation agree across the seam.
    grid_theta[1::2] += np.pi / columns
    jitter = np.random.default_rng(0).uniform(-0.02, 0.02, grid_theta.shape)
    grid_theta += jitter * 2 * np.pi / columns
    chart_required = np.column_stack(
        (theta_old[required] * mean_radius, np.where(np.isin(required, low), 0.0, z_old[required]))
    )
    candidate = np.column_stack((grid_theta.ravel() * mean_radius, grid_z.ravel()))
    period = 2 * np.pi * mean_radius

    def wrapped_distance(a, b):
        d = np.abs(a[:, None] - b[None])
        d[..., 0] = np.minimum(d[..., 0], period - d[..., 0])
        return np.linalg.norm(d, axis=-1)

    keep = wrapped_distance(candidate, chart_required).min(1) >= 0.5 * spacing_m
    chart = np.vstack((chart_required, candidate[keep]))
    chart[:, 0] = np.mod(chart[:, 0] - np.pi / 6 * mean_radius, period)
    count = len(chart)
    tiled = np.vstack((chart - np.array([period, 0]), chart, chart + np.array([period, 0])))
    triangulation = Delaunay(tiled).simplices
    centroid = tiled[triangulation].mean(1)
    middle = (centroid[:, 0] >= 0) & (centroid[:, 0] < period)
    triangles = triangulation[middle] % count
    # Drop triangles spanning across the inlet/outlet (Delaunay of a strip is convex).
    chart_z = chart[triangles, 1]
    flat = np.ptp(chart_z, axis=1) < 1e-15
    on_edge = (np.isclose(chart_z, 0.0).all(1) | np.isclose(chart_z, height).all(1)) & flat
    triangles = triangles[~on_edge]
    edges = np.sort(
        np.concatenate((triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]])), 1
    )
    _, counts = np.unique(edges, axis=0, return_counts=True)
    if counts.max() > 2:
        bad = _[counts > 2]
        raise ValueError(f"Root chart triangulation is not manifold: {chart[bad[:5]].tolist()}")
    theta = chart[:, 0] / mean_radius + np.pi / 6
    template = _surface(theta, chart[:, 1], rounded).reshape(-1, 3)
    template[: len(required)] = old_root[required]  # literal required coordinates
    vertices = map_rounded_to_hinge(template, polar, spec, roll_deg)
    # Orientation: same sense as the generator root (normals outward from the axis).
    corners = vertices[triangles]
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    radial = corners.mean(1).copy()
    radial[:, 2] = 0
    flip = np.einsum("ij,ij->i", normal, radial) < 0
    triangles[flip] = triangles[flip][:, [0, 2, 1]]
    lookup = np.full(len(old_root), -1, np.int64)
    lookup[required] = np.arange(len(required))
    return {
        "root_vertices_m": vertices,
        "root_triangles": triangles.astype(np.int64),
        "root_inlet_vertex_ids": lookup[inlet],
        "root_outlet_vertex_ids": lookup[outlet],
        "attachment_root_vertex_ids": lookup[arrays["attachment_root_vertex_ids"]],
        "basal_root_vertex_ids": lookup[arrays["basal_root_vertex_ids"]],
    }


def build_pulmonary_shell(case, *, edge_m=1.2e-3, spec=None):
    """Rounded pulmonary root and cusps on the ring-34 hinge (``build_rounded_shell``)."""
    return build_rounded_shell(case, "pulmonary", edge_m=edge_m, spec=spec)


def rounded_template_on_hinge(case, name, *, spec=None, roll_deg=None):
    """The rounded semilunar design (``"pulmonary"`` or ``"aortic"`` spec) mapped to the ring hinge
    of ``case``, before any remeshing. Returns ``(design, mapped, spec, roll_deg, hinge)``: the
    template geometry, the same with its root and leaflet vertices on the hinge, the spec with
    its overrides, the roll and the ring hinge (``ring_hinge``)."""
    from dataclasses import asdict

    from cardioforger.components.rounded_aortic_geometry import (
        RoundedAorticSpec,
        generate_rounded_aortic_geometry,
    )

    base = PULMONARY_SPEC if name == "pulmonary" else asdict(RoundedAorticSpec())
    roll_deg = ROUNDED_ROLL_DEG[name] if roll_deg is None else roll_deg
    spec = {**base, **(spec or {})}
    design = generate_rounded_aortic_geometry(RoundedAorticSpec(**spec))
    hinge = ring_hinge(case, name, np.zeros(3))
    polar = _polar_hinge(hinge["smooth"])
    mapped = dict(design)
    for key in ("root_vertices_m", "leaflet_closed_vertices_m", "leaflet_open_vertices_m"):
        mapped[key] = map_rounded_to_hinge(design[key], polar, spec, roll_deg)
    return design, mapped, spec, roll_deg, hinge


def build_rounded_shell(case, name, *, edge_m=1.2e-3, spec=None, roll_deg=None):
    """Rounded semilunar root and cusps on the ring hinge (local frame) for the shell.

    ``name`` is ``"pulmonary"`` (review spec ``PULMONARY_SPEC``) or ``"aortic"`` (the rounded AV
    spec, ``RoundedAorticSpec`` defaults). The template is mapped to the fitted ring hinge (plan
    radius scaled by hinge radius / template annulus radius at each polar angle, heights unscaled),
    so it refits to any ring size without code changes. Returns ``(arrays, report, hinge)``:
    ``arrays`` has the layout of the rounded aortic ``mechanical-geometry.npz`` (closed reference,
    open design pose, root, exact attachment/basal correspondence, thickness) so
    ``build_rounded_input`` can load it.
    """
    from cardioforger.components.rounded_aortic_mechanical_geometry import (
        build_rounded_mechanical_geometry,
    )

    design, mapped, spec, roll_deg, hinge = rounded_template_on_hinge(
        case, name, spec=spec, roll_deg=roll_deg
    )
    polar = _polar_hinge(hinge["smooth"])
    candidate = build_rounded_mechanical_geometry(mapped, edge_m)
    arrays = candidate["arrays"]
    arrays.update(
        remesh_rounded_root(design, arrays, polar, spec, spacing_m=edge_m, roll_deg=roll_deg)
    )
    attached = arrays["attachment_leaflet_vertex_ids"]
    for key in ("reference_vertices_m", "start_vertices_m", "open_vertices_m"):
        if not np.array_equal(
            arrays[key][attached], arrays["root_vertices_m"][arrays["attachment_root_vertex_ids"]]
        ):
            raise ValueError(f"Remeshed {name} root lost an exact attachment coordinate")
    inlet = arrays["root_inlet_vertex_ids"]
    root = arrays["root_vertices_m"]
    radius, height = polar(np.arctan2(root[inlet, 1], root[inlet, 0]))
    inlet_error = max(
        float(np.abs(np.hypot(root[inlet, 0], root[inlet, 1]) - radius).max()),
        float(np.abs(root[inlet, 2] - height).max()),
    )
    rq_area, rq_aspect = triangle_quality(root, arrays["root_triangles"])
    report = {
        "hinge": hinge["report"],
        "spec": spec,
        "roll_deg": roll_deg,
        "cusp_centres_deg": [(c + roll_deg) % 360 for c in (90.0, 210.0, 330.0)],
        "reference_side": "+x toward the aortic disk 173"
        if name == "pulmonary"
        else "+x toward the mitral disk 171 (left-non-coronary commissure)",
        "mapping": (
            f"plan radius scaled by hinge radius / {spec['annulus_radius_m'] * 1e3:g} mm at "
            "each polar angle; hinge height added and faded linearly to zero at the "
            f"{spec['commissure_height_m'] * 1e3:g} mm commissure height"
        ),
        "inlet_on_hinge_error_m": inlet_error,
        "remesh": candidate["metadata"]["remesh"],
        "after_closed": candidate["metadata"]["after_closed"],
        "after_open": candidate["metadata"]["after_open"],
        "root_min_triangle_area_mm2": float(rq_area.min() * 1e6),
        "root_max_aspect": float(rq_aspect.max()),
    }
    arrays["metadata"] = np.str_(
        __import__("json").dumps(
            {
                "schema": f"rounded-{name}-mechanical-candidate-1",
                "change": f"rounded aortic construction, {name} spec, mapped to the ring hinge",
                **{k: v for k, v in candidate["metadata"].items() if k not in ("remesh", "weld")},
            },
            default=float,
        )
    )
    return arrays, report, hinge


# ------------------------------------------------------------------ mitral (ring refit)

MITRAL_FADE_M = 0.008
MITRAL_PLAN_SCALE_CLAMP = (0.95, 1.05)


def map_mitral_to_hinge(
    points,
    template_polar,
    ring_polar,
    template_annulus,
    fade_m=MITRAL_FADE_M,
    clamp=MITRAL_PLAN_SCALE_CLAMP,
):
    """Template MV frame -> ring frame, hinge row only: the leaflet plan keeps the template
    shape up to a radial scale clamped to ``clamp`` (ring / template annulus radius at each
    polar angle); the hinge row takes the full ratio and the ring-minus-template annulus
    height, faded (smoothstep) to the clamped body over ``fade_m`` of distance from the
    template annulus curve."""
    from scipy.spatial import cKDTree

    p = np.asarray(points, float)
    theta = np.arctan2(p[:, 1], p[:, 0])
    r_t, h_t = template_polar(theta)
    r_r, h_r = ring_polar(theta)
    full = r_r / r_t
    body = np.clip(full, *clamp)
    distance = cKDTree(np.asarray(template_annulus, float)).query(p)[0]
    w = _smoothstep(1.0 - distance / fade_m)
    out = np.empty_like(p)
    out[:, :2] = p[:, :2] * (body + (full - body) * w)[:, None]
    out[:, 2] = p[:, 2] + (h_r - h_t) * w
    return out


def fit_ellipse_centre(polar, a, b):
    """Center (x, y) of the ellipse with half-widths ``a``, ``b`` (axes along the frame)
    that best fits the polar hinge curve (least squares on the radius ratio)."""
    from scipy.optimize import least_squares

    t = np.linspace(-np.pi, np.pi, 720, endpoint=False)
    radius = polar(t)[0]
    c, s = np.cos(t), np.sin(t)

    def residual(centre):
        x0, y0 = centre
        qa = (c / a) ** 2 + (s / b) ** 2
        qb = -2 * (x0 * c / a**2 + y0 * s / b**2)
        qc = (x0 / a) ** 2 + (y0 / b) ** 2 - 1
        return radius / ((-qb + np.sqrt(qb * qb - 4 * qa * qc)) / (2 * qa)) - 1

    return least_squares(residual, [0.0, 0.0]).x


# Ring-built MV template (default stack): the template annulus IS the ring hinge
# (polar radius and height), so the hinge mapping below is the identity and no leaflet is
# stretched near the hinge; the coaptation line and tips sit about the fitted ellipse center.
MITRAL_RING_TEMPLATE = True


def build_mitral_shell(
    case,
    *,
    preset="v2r-img-ch4-root5",
    ring_template=MITRAL_RING_TEMPLATE,
    on_surface=None,
):
    """The shell MV of ``preset`` (template, regularized mesh, chordae) refitted to the ring hinge:
    the template annulus area is set to the fitted hinge area and every vertex and chord anchor is
    mapped by ``map_mitral_to_hinge``, so the template hinge row lands exactly on the ring curve
    (local frame, anterior +y toward the aorta). Chord rest lengths scale with the mapped reference
    distances. Returns ``(arrays, report, hinge)``.
    """
    from cardioforger.components.shell_bench import default_args, template_mesh

    hinge = ring_hinge(case, "mitral", np.zeros(3), on_surface=on_surface)
    # A projected hinge is a polyline on the ring faces: sample it finely.
    ring_polar = _polar_hinge(hinge["smooth"], 5760 if hinge["report"].get("hinge_on") else 1440)
    args = default_args("mitral", "cpu", preset)
    args.mitral_area_m2 = hinge["report"]["hinge_planar_area_mm2"] * 1e-6
    t = np.linspace(-np.pi, np.pi, 2880, endpoint=False)
    centre_fit = None
    if ring_template:
        a0 = math.sqrt(args.mitral_area_m2 / math.pi * 4 / 3)
        centre_fit = fit_ellipse_centre(ring_polar, a0, 0.75 * a0)
        args.mitral_annulus_polar = ring_polar
        args.mitral_annulus_centre_m = tuple(float(v) for v in centre_fit)
    mesh, info = template_mesh("mitral", args)
    a, b = info["intercommissural_m"] / 2, info["anteroposterior_m"] / 2
    if ring_template:
        r, h = ring_polar(t)
        annulus = np.column_stack((r * np.cos(t), r * np.sin(t), h))
        template_polar = ring_polar
    else:
        annulus = np.column_stack(
            (a * np.cos(t), b * np.sin(t), 0.5 * info["saddle_height_m"] * np.cos(2 * t))
        )
        template_polar = _polar_curve(annulus)
    vertices = map_mitral_to_hinge(mesh.vertices, template_polar, ring_polar, annulus)
    anchors_t = np.asarray(mesh.chord_anchors, float)
    anchors = map_mitral_to_hinge(anchors_t, template_polar, ring_polar, annulus)
    chords = np.asarray(mesh.chords, np.int64)
    before = np.linalg.norm(np.asarray(mesh.vertices)[chords[:, 0]] - anchors_t, axis=1)
    after = np.linalg.norm(vertices[chords[:, 0]] - anchors, axis=1)
    rest = np.asarray(mesh.chord_rest_m, float) * after / before
    fixed = np.asarray(mesh.fixed, bool)
    dense = hinge["smooth"](np.linspace(-np.pi, np.pi, 20000, endpoint=False))
    from scipy.spatial import cKDTree

    on_template_annulus = fixed & (cKDTree(annulus).query(mesh.vertices)[0] < 5e-5)
    hinge_gap = cKDTree(dense).query(vertices[on_template_annulus])[0]
    template_xy = np.asarray(mesh.vertices, float)[:, :2]
    body = cKDTree(annulus).query(mesh.vertices)[0] >= MITRAL_FADE_M
    body &= np.linalg.norm(template_xy, axis=1) > 1e-4
    body_scale = np.linalg.norm(vertices[body, :2], axis=1) / np.linalg.norm(
        template_xy[body], axis=1
    )
    area, aspect = triangle_quality(vertices, mesh.triangles)
    area_t, aspect_t = triangle_quality(mesh.vertices, mesh.triangles)
    strut = (
        np.zeros(len(chords), bool)
        if mesh.chord_strut is None
        else np.asarray(mesh.chord_strut, bool)
    )
    arrays = {
        "reference_vertices_m": vertices,
        "triangles": np.asarray(mesh.triangles, np.int64),
        "triangle_leaflet_ids": np.asarray(mesh.leaflet_of_triangle, np.int64),
        "fixed_mask": fixed,
        "thickness_scale": np.asarray(
            getattr(mesh, "thickness_scale", np.ones(len(vertices))), float
        ),
        "chords": chords,
        "chord_anchors_m": anchors,
        "chord_rest_m": rest,
        "chord_strut": strut,
    }
    report = {
        "hinge": hinge["report"],
        "preset": preset,
        "chord_routing": {"policy": MV_CHORD_ROUTING_RECORD},
        "template_area_mm2": args.mitral_area_m2 * 1e6,
        "template_annulus": "ring hinge (polar radius and height); coaptation line and tips "
        f"about the fitted ellipse centre {np.round(centre_fit * 1e3, 3).tolist()} mm"
        if ring_template
        else "4:3 ellipse with the template saddle",
        "mapping": "hinge row only: hinge row at ring/template annulus radius and ring "
        "height at each polar angle; leaflet body plan scale clamped to "
        f"{MITRAL_PLAN_SCALE_CLAMP}; smoothstep fade over {MITRAL_FADE_M * 1e3:g} mm from "
        "the template annulus; chord rest lengths x mapped/template distance",
        "hinge_row_vertices": int(on_template_annulus.sum()),
        "hinge_row_on_ring_curve_mm_max": float(hinge_gap.max() * 1e3),
        "fixed_vertices": int(fixed.sum()),
        "hinge_plan_scale_range": [
            float(np.min(ring_polar(t)[0] / template_polar(t)[0])),
            float(np.max(ring_polar(t)[0] / template_polar(t)[0])),
        ],
        "body_plan_scale_clamp": list(MITRAL_PLAN_SCALE_CLAMP),
        "body_vertices": int(body.sum()),
        "body_vertices_plan_scale_range": [float(body_scale.min()), float(body_scale.max())],
        "min_triangle_area_mm2": {
            "template": float(area_t.min() * 1e6),
            "mapped": float(area.min() * 1e6),
        },
        "max_aspect": {"template": float(aspect_t.max()), "mapped": float(aspect.max())},
        "chord_rest_scale_range": [float((after / before).min()), float((after / before).max())],
        "chords": len(chords),
    }
    return arrays, report, hinge
