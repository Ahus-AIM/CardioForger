"""Root wall, apposition band and ascending segment of ``prepare-root-continuity``.

Geometry is designed on the inflated (initial) node state in metres. The rounded contact
root (registered as in the run) is the lumen wall from the leaflet hinge to the STJ; the
ascending segment continues it as a straight, slightly tapered tube after a short bend away
from the atria.
"""

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

ASCENDING = {
    "length_m": 35e-3,
    "tilt_deg": 25.0,
    "azimuth_deg": 225.0,
    "bend_length_m": 10e-3,
    "end_radius_m": 12e-3,
    "taper_length_m": 35e-3,
    "ring_spacing_m": 1.4e-3,
}


def _tetgen():
    try:
        import tetgen
    except ModuleNotFoundError as error:  # pragma: no cover - depends on the environment
        raise ModuleNotFoundError(
            "prepare-root-continuity meshes the root wall with TetGen: install the optional "
            "extra 'prep-mesh' (uv sync --extra prep-mesh). Runtime and tests do not need it."
        ) from error
    return tetgen


def rigid_frame(local, world):
    """Rotation R and translation t with world = local @ R + t (Kabsch, no scaling)."""
    a, b = local - local.mean(0), world - world.mean(0)
    u, _, vh = np.linalg.svd(a.T @ b)
    rotation = u @ np.diag([1, 1, np.linalg.det(u @ vh)]) @ vh
    return rotation, world.mean(0) - local.mean(0) @ rotation


@dataclass(frozen=True)
class Centreline:
    """Arc-length parametrized centerline in root-local coordinates (m)."""

    start: np.ndarray
    axis: np.ndarray
    tilt_unit: np.ndarray
    bend_angle: float
    bend_length: float
    length: float
    radius0: float
    radius1: float
    taper_length: float

    def frame(self, s):
        """Point, tangent and two normals at arc length ``s`` (array)."""
        s = np.atleast_1d(np.asarray(s, dtype=float))
        a, u = self.axis, self.tilt_unit
        phi = np.minimum(s, self.bend_length) / self.bend_length * self.bend_angle
        if self.bend_angle > 0:
            rho = self.bend_length / self.bend_angle
            bend_point = rho * np.sin(phi)[:, None] * a + rho * (1 - np.cos(phi))[:, None] * u
        else:
            bend_point = s[:, None] * a
        tangent = np.cos(phi)[:, None] * a + np.sin(phi)[:, None] * u
        straight = np.maximum(s - self.bend_length, 0)
        point = self.start + bend_point + straight[:, None] * tangent
        binormal = np.cross(a, u)
        normal = np.cross(binormal[None], tangent)
        return point, tangent, normal, np.broadcast_to(binormal, tangent.shape)

    def radius(self, s):
        return self.radius0 + (self.radius1 - self.radius0) * np.clip(s / self.taper_length, 0, 1)


def ascending_centreline(local_outlet, options=None):
    """Bend-then-straight centerline from the STJ ring of the contact root (local frame)."""
    o = {**ASCENDING, **(options or {})}
    centre = local_outlet.mean(0)
    _, _, vh = np.linalg.svd(local_outlet - centre)
    axis = vh[2] * np.sign(vh[2][2])
    az = np.radians(o["azimuth_deg"])
    direction = np.array([np.cos(az), np.sin(az), 0.0])
    tilt = direction - (direction @ axis) * axis
    tilt /= np.linalg.norm(tilt)
    radius0 = float(np.linalg.norm(local_outlet - centre, axis=1).mean())
    return Centreline(
        centre,
        axis,
        tilt,
        np.radians(o["tilt_deg"]),
        o["bend_length_m"],
        o["length_m"],
        radius0,
        o["end_radius_m"],
        min(o["taper_length_m"], o["length_m"]),
    )


def ascending_tube(local_outlet, centreline, spacing_m=ASCENDING["ring_spacing_m"]):
    """Ring vertices of the ascending tube (rings 1..N; ring 0 is the STJ ring itself).

    Each STJ vertex keeps its angle and its radius ratio, so the tube starts exactly on
    the contact root's outlet ring and tapers linearly to the end radius.
    """
    point0, _, n0, b0 = centreline.frame(0.0)
    offset = local_outlet - point0[0]
    angle = np.arctan2(offset @ b0[0], offset @ n0[0])
    ratio = np.linalg.norm(offset, axis=1) / centreline.radius0
    count = max(2, int(np.ceil(centreline.length / spacing_m)))
    s = np.linspace(0, centreline.length, count + 1)[1:]
    point, _, normal, binormal = centreline.frame(s)
    radius = centreline.radius(s)[:, None, None] * ratio[None, :, None]
    ring = point[:, None] + radius * (
        np.cos(angle)[None, :, None] * normal[:, None]
        + np.sin(angle)[None, :, None] * binormal[:, None]
    )
    return ring, s


def tube_triangles(first_ring_ids, rings_ids):
    """Quad strips between consecutive rings (shortest diagonal not needed: same angles)."""
    tris = []
    previous = np.asarray(first_ring_ids)
    for ids in rings_ids:
        ids = np.asarray(ids)
        nxt_p, nxt_i = np.roll(previous, -1), np.roll(ids, -1)
        tris.append(np.c_[previous, nxt_p, nxt_i])
        tris.append(np.c_[previous, nxt_i, ids])
        previous = ids
    return np.concatenate(tris)


# --------------------------------------------------------------------------- lumen surface
def _angular_order(points, centre, frame_rows):
    q = (points - centre) @ frame_rows.T
    return np.argsort(np.arctan2(q[:, 1], q[:, 0]), kind="stable")


def vertex_normals(vertices, triangles):
    cross = np.cross(
        vertices[triangles[:, 1]] - vertices[triangles[:, 0]],
        vertices[triangles[:, 2]] - vertices[triangles[:, 0]],
    )
    normal = np.zeros_like(vertices)
    for k in range(3):
        np.add.at(normal, triangles[:, k], cross)
    return normal / np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-30)


@dataclass(frozen=True)
class Lumen:
    """Lumen wall of root + ascending segment (root-local and world inflated coordinates).

    ``vertices_local``/``vertices`` (V x 3), ``triangles`` (outward normals: out of the
    blood), ``height`` (local axial coordinate for the contact root, STJ height + arc
    length on the tube), ``inlet``/``outlet`` ring ids (angular order), ``contact_root``
    count of leading vertices that are the contact root's own vertices.
    """

    vertices_local: np.ndarray
    vertices: np.ndarray
    triangles: np.ndarray
    height: np.ndarray
    inlet: np.ndarray
    outlet: np.ndarray
    contact_root: int
    stj_height: float
    centreline: Centreline
    rotation: np.ndarray
    translation: np.ndarray
    stj: np.ndarray = None
    uw: np.ndarray = None

    @property
    def normals(self):
        return vertex_normals(self.vertices, self.triangles)

    def to_world(self, local):
        return local @ self.rotation + self.translation

    def to_local(self, world):
        return (world - self.translation) @ self.rotation.T


def build_lumen(root_local, root_triangles, inlet, outlet, root_world, options=None):
    """Contact root (unchanged vertices and triangles) plus the ascending tube.

    ``root_world`` is the contact root registered on the design (inflated) state; the tube
    is built in the root's local frame and moved with the same rigid registration.
    """
    rotation, translation = rigid_frame(root_local, root_world)
    o = {**ASCENDING, **(options or {})}
    centre = root_local[outlet].mean(0)
    _, _, vh = np.linalg.svd(root_local[outlet] - centre)
    outlet = np.asarray(outlet)[_angular_order(root_local[outlet], centre, vh)]
    centre_in = root_local[inlet].mean(0)
    inlet = np.asarray(inlet)[_angular_order(root_local[inlet], centre_in, vh)]
    centreline = ascending_centreline(root_local[outlet], o)
    rings, s = ascending_tube(root_local[outlet], centreline, o["ring_spacing_m"])
    n0 = len(root_local)
    ring_ids = [n0 + k * len(outlet) + np.arange(len(outlet)) for k in range(len(rings))]
    vertices_local = np.vstack([root_local, rings.reshape(-1, 3)])
    tube = tube_triangles(outlet, ring_ids)
    triangles = np.vstack([root_triangles, tube])
    stj = float(root_local[outlet, 2].mean())
    height = np.r_[root_local[:, 2], stj + np.repeat(s, len(outlet))]
    # orient every triangle out of the blood (away from the centerline)
    world = vertices_local @ rotation + translation
    lumen = Lumen(
        vertices_local,
        world,
        triangles,
        height,
        inlet,
        ring_ids[-1],
        n0,
        stj,
        centreline,
        rotation,
        translation,
        outlet,
    )
    return _orient_outward(lumen)


def _axis_point(lumen, local):
    """Closest centreline-or-root-axis point for local points (root axis below the STJ)."""
    cl = lumen.centreline
    below = local[:, 2] <= lumen.stj_height
    result = np.empty_like(local)
    result[below] = np.c_[np.zeros((below.sum(), 2)), local[below, 2]]
    if (~below).any():
        s = np.linspace(0, cl.length, 400)
        points = cl.frame(s)[0]
        _, k = cKDTree(points).query(local[~below])
        result[~below] = points[k]
    return result


def _orient_outward(lumen):
    tri = lumen.vertices_local[lumen.triangles]
    centre = tri.mean(1)
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    radial = centre - _axis_point(lumen, centre)
    flip = np.einsum("ij,ij->i", cross, radial) < 0
    triangles = lumen.triangles.copy()
    triangles[flip] = triangles[flip][:, ::-1]
    if flip.any() and not flip.all():
        # mixed orientation is fine only if the source surface was mixed; report via count
        pass
    return Lumen(**{**lumen.__dict__, "triangles": triangles})


def closest_on_lumen(points, lumen, part=None, k=12):
    """Closest point, signed distance (positive outside the blood) and triangle per point."""
    tri_ids = np.arange(len(lumen.triangles)) if part is None else np.flatnonzero(part)
    tri = lumen.vertices[lumen.triangles[tri_ids]]
    _, near = cKDTree(tri.mean(1)).query(points, k=min(k, len(tri_ids)))
    near = near.reshape(len(points), -1)
    best = np.full(len(points), np.inf)
    best_point = np.zeros_like(points)
    best_tri = np.zeros(len(points), int)
    for column in range(near.shape[1]):
        t = tri[near[:, column]]
        a, b, c = t[:, 0], t[:, 1], t[:, 2]
        point = _closest_point_triangle(points, a, b, c)
        d = np.linalg.norm(points - point, axis=1)
        better = d < best
        best[better], best_point[better] = d[better], point[better]
        best_tri[better] = tri_ids[near[better, column]]
    t = lumen.vertices[lumen.triangles[best_tri]]
    normal = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    sign = np.sign(np.einsum("ij,ij->i", points - best_point, normal))
    sign[sign == 0] = 1
    return best_point, sign * best, best_tri, normal


def _closest_point_triangle(p, a, b, c):
    """Vectorized closest point on triangles (Ericson, Real-Time Collision Detection 5.1.5)."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = (ab * ap).sum(1), (ac * ap).sum(1)
    bp = p - b
    d3, d4 = (ab * bp).sum(1), (ac * bp).sum(1)
    cp = p - c
    d5, d6 = (ab * cp).sum(1), (ac * cp).sum(1)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    denom = va + vb + vc
    denom = np.where(np.abs(denom) < 1e-300, 1e-300, denom)
    result = a + ab * (vb / denom)[:, None] + ac * (vc / denom)[:, None]
    m_a = (d1 <= 0) & (d2 <= 0)
    m_b = (d3 >= 0) & (d4 <= d3)
    m_c = (d6 >= 0) & (d5 <= d6)
    t = d1 / np.where(d1 - d3 == 0, 1e-300, d1 - d3)
    m_ab = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
    t2 = d2 / np.where(d2 - d6 == 0, 1e-300, d2 - d6)
    m_ac = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
    t3 = (d4 - d3) / np.where((d4 - d3) + (d5 - d6) == 0, 1e-300, (d4 - d3) + (d5 - d6))
    m_bc = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)
    result = np.where(m_bc[:, None], b + (c - b) * t3[:, None], result)
    result = np.where(m_ac[:, None], a + ac * t2[:, None], result)
    result = np.where(m_ab[:, None], a + ab * t[:, None], result)
    result = np.where(m_c[:, None], c, result)
    result = np.where(m_b[:, None], b, result)
    result = np.where(m_a[:, None], a, result)
    return result


# --------------------------------------------------------------------------- LA push
PUSH = {
    "clearance_m": 1.0e-3,
    "feather_m": 10.0e-3,
    "sector_above_stj_m": 6.0e-3,
    "column_radius_m": 1.5e-3,
    "depth_full_m": 2.0e-3,
    "depth_zero_m": 8.0e-3,
    "follow_radius_m": 15.0e-3,
    "increments": 6,
    "smooth_iterations": 0,
}


def _smoothstep(s):
    s = np.clip(s, 0, 1)
    return 3 * s**2 - 2 * s**3


def push_atrium(
    states,
    cells,
    labels,
    lumen,
    *,
    design="inflated",
    material=33,
    keep_materials=(30, 32, 60, 61),
    options=None,
):
    """Imprint the root into the LA wall: move it out to ``clearance_m`` of the lumen.

    Sector: LA nodes closer than ``clearance_m`` to the lumen (contact root and the first
    ``sector_above_stj_m`` of the ascending segment; negative = inside the lumen). Each
    sector node asks for its deficit at its closest lumen point; the push field on the
    lumen is the maximum of these requests, each spread with a smoothstep falloff of
    ``feather_m`` (a smooth concave imprint). Every LA node moves radially away from the
    root axis (a smooth direction field) by the field at its closest point, fully through
    the wall up to ``depth_full_m`` from the lumen and fading to zero at ``depth_zero_m``
    (the wall translates and thins slightly under the imprint instead of being squeezed),
    and to zero within ``feather_m`` / 2 of nodes of ``keep_materials`` (RV, RA and the
    surround never move). Iterated until the sector clears. The same displacement is
    returned for the design state; :func:`follow_elastically` carries it to neighbors and
    other node states. Returns (displacement, report).
    """
    o = {**PUSH, **(options or {})}
    x = states[design]
    nodes = np.unique(cells[labels == material])
    keep = np.zeros(len(x), bool)
    keep[np.unique(cells[np.isin(labels, keep_materials)])] = True
    keep_distance = cKDTree(x[keep & ~np.isin(np.arange(len(x)), nodes)]).query(x[nodes])[0]
    attenuation = _smoothstep(keep_distance / (o["feather_m"] / 2))
    part = lumen.height[lumen.triangles].mean(1) <= lumen.stj_height + o["sector_above_stj_m"]
    total = np.zeros_like(x)
    report = {"iterations": []}
    # LA node graph (edges of LA cells) for Laplacian smoothing of the push
    index = np.full(len(x), -1)
    index[nodes] = np.arange(len(nodes))
    la_cells = index[cells[labels == material]]
    pairs = np.concatenate([la_cells[:, [i, j]] for i in range(4) for j in range(4) if i < j])
    from scipy import sparse as _sparse

    graph = _sparse.coo_matrix(
        (
            np.ones(2 * len(pairs)),
            (np.r_[pairs[:, 0], pairs[:, 1]], np.r_[pairs[:, 1], pairs[:, 0]]),
        ),
        shape=(len(nodes),) * 2,
    ).tocsr()
    graph.data[:] = 1.0
    degree = np.asarray(graph.sum(1)).ravel()
    for _ in range(6):
        y = x + total
        point, signed, _, _ = closest_on_lumen(y[nodes], lumen, part)
        need = o["clearance_m"] - signed
        sector = need > 2e-5
        if not sector.any():
            break
        requests, where = need[sector], point[sector]
        tree = cKDTree(where)
        amount = np.zeros(len(nodes))
        for i, hits in enumerate(tree.query_ball_point(point, o["feather_m"])):
            if hits:
                d = np.linalg.norm(where[hits] - point[i], axis=1)
                amount[i] = (requests[hits] * (1 - _smoothstep(d / o["feather_m"]))).max()
        depth = 1 - _smoothstep(
            (signed - o["depth_full_m"]) / (o["depth_zero_m"] - o["depth_full_m"])
        )
        local = lumen.to_local(point)
        radial = local - _axis_point(lumen, local)
        radial[:, 2] = np.where(local[:, 2] <= lumen.stj_height, 0.0, radial[:, 2])
        radial /= np.linalg.norm(radial, axis=1, keepdims=True)
        direction = radial @ lumen.rotation
        step = (amount * depth * attenuation)[:, None] * direction
        for _ in range(o["smooth_iterations"]):
            step = 0.5 * step + 0.5 * (graph @ step) / degree[:, None]
        step *= attenuation[:, None] > 0
        total[nodes] += step
        report["iterations"].append(
            {
                "sector_nodes": int(sector.sum()),
                "max_need_mm": float(need.max() * 1e3),
                "max_step_mm": float(np.linalg.norm(step, axis=1).max() * 1e3),
            }
        )
    _, final, _, _ = closest_on_lumen((x + total)[nodes], lumen, part)
    magnitude = np.linalg.norm(total[nodes], axis=1)
    report.update(
        {
            "la_nodes": len(nodes),
            "moved_nodes": int((magnitude > 1e-9).sum()),
            "max_displacement_mm": float(magnitude.max() * 1e3),
            "min_clearance_after_mm": float(final.min() * 1e3),
            "options": o,
        }
    )
    return total, report


def follow_elastically(
    states,
    cells,
    labels,
    displacement,
    *,
    design="inflated",
    options=None,
    pinned_materials=(30, 32, 60, 61),
    prescribed=None,
    pinned_nodes=None,
):
    """Carry the LA push to the neighboring LV, ring and vessel nodes without inversion.

    LA nodes keep the prescribed push; free nodes are the other nodes within
    ``follow_radius_m`` of a pushed node that do not belong to a pinned material (RV, RA,
    surround), solved by incremental linear-elastic mesh motion on the design state. Other
    node states follow with each cell's own state-to-state gradient
    (:func:`septum.transfer_state`). Returns (states, report).
    """
    from cardioforger.core.septum import (
        _elastic_increment,
        signed_volumes,
        transfer_state,
    )

    o = {**PUSH, **(options or {})}
    x = states[design]
    la = np.zeros(len(x), bool)
    la[np.unique(cells[labels == 33])] = True
    fixed = la if prescribed is None else prescribed
    pushed = fixed & (np.linalg.norm(displacement, axis=1) > 0)
    pinned = np.zeros(len(x), bool)
    pinned[np.unique(cells[np.isin(labels, pinned_materials)])] = True
    if pinned_nodes is not None:
        pinned[np.asarray(pinned_nodes)] = True
    pinned &= ~fixed
    free = (cKDTree(x[pushed]).query(x)[0] < o["follow_radius_m"]) & ~fixed & ~pinned
    prescribed = np.where(fixed[:, None], displacement, 0.0)
    y = x.copy()
    reference = signed_volumes(x, cells)
    worst = []
    for _ in range(o["increments"]):
        y = y + _elastic_increment(y, cells, free, prescribed / o["increments"])
        worst.append(float((signed_volumes(y, cells) / reference).min()))
    y, untangled = untangle(y, cells, reference, protect=np.zeros(len(x), bool))
    moved = np.abs(y - x).max(1) > 0
    result = {design: y}
    for name, value in states.items():
        if name != design:
            result[name] = transfer_state(x, y, value, cells, moved)
    return result, {
        "free_nodes": int(free.sum()),
        "prescribed_nodes": int(pushed.sum()),
        "followed_nodes_moved": int((moved & ~la).sum()),
        "follow_max_mm": float(np.linalg.norm((y - x)[~la], axis=1).max() * 1e3),
        "min_volume_ratio_per_increment": worst,
        "untangle": untangled,
        "min_volume_ratio_final": float((signed_volumes(y, cells) / reference).min()),
    }


def untangle(y, cells, reference_volumes, *, protect, rounds=60, min_ratio=0.05):
    """Laplacian smoothing of the nodes of inverted or crushed cells until none is left.

    Each round moves every node of a cell whose volume ratio (to ``reference_volumes``)
    is below ``min_ratio`` to the mean of its edge neighbors (half step); ``protect``
    nodes never move. Returns (positions, report).
    """
    from cardioforger.core.septum import signed_volumes

    pairs = np.concatenate([cells[:, [i, j]] for i in range(4) for j in range(4) if i < j])
    pairs = np.unique(np.sort(pairs, 1), axis=0)
    from scipy import sparse as _sparse

    n = len(y)
    graph = _sparse.coo_matrix(
        (
            np.ones(2 * len(pairs)),
            (np.r_[pairs[:, 0], pairs[:, 1]], np.r_[pairs[:, 1], pairs[:, 0]]),
        ),
        shape=(n, n),
    ).tocsr()
    degree = np.asarray(graph.sum(1)).ravel()
    y = y.copy()
    touched = np.zeros(n, bool)
    for round_ in range(rounds):
        ratio = signed_volumes(y, cells) / reference_volumes
        bad = ratio < min_ratio
        if not bad.any():
            return y, {"rounds": round_, "nodes_smoothed": int(touched.sum())}
        nodes = np.zeros(n, bool)
        nodes[np.unique(cells[bad])] = True
        nodes &= ~protect
        mean = (graph @ y) / np.maximum(degree, 1)[:, None]
        y[nodes] = 0.5 * y[nodes] + 0.5 * mean[nodes]
        touched |= nodes
    ratio = signed_volumes(y, cells) / reference_volumes
    return y, {
        "rounds": rounds,
        "nodes_smoothed": int(touched.sum()),
        "left": int((ratio < min_ratio).sum()),
    }


# --------------------------------------------------------------------------- wall fill
WALL = {
    "wall_m": 2.0e-3,
    "wall_min_m": 1.0e-3,
    "la_fuse_m": 2.5e-3,
    "band_max_m": 4.4e-3,
    "band_gap_m": 1.9e-3,
    "other_fuse_m": 1.5e-3,
    "other_gap_m": 0.5e-3,
    "surround_fuse_m": 8.0e-3,
    "surround_cut_margin_m": 3.0e-3,
    "near_m": 12.0e-3,
    "fillet_m": 1.0e-3,
    "smooth_iterations": 6,
    "quality": "1.5/12",
    # pre-existing tissue-tissue overlaps (heart/surround contact) farther than this from
    # the lumen leave the constraint set
    "overlap_drop_m": 3.0e-3,
    # cavity tetrahedra within this distance of the inlet ring may still be wall
    "cavity_hinge_margin_m": 1.5e-3,
}
WALL_MATERIAL, BAND_MATERIAL = 40, 41
GROUPS = {
    "LA": (33,),
    "RA": (32,),
    "RV": (30,),
    "LV": (31, 34, 35, 36, 37, 38, 39),
    "surround": (60, 61),
}
# Vessel profiles of the wall builder. ``aortic`` (3b, the defaults): LA fused below
# ``la_fuse_m`` with the apposition band (41) above; RA, RV and LV (ring and vessel blocks
# included) fused below ``other_fuse_m``. ``pulmonary`` (GV1 trunk): every neighbor group,
# the aortic wall and band included, is fused below ``other_fuse_m`` and no band is made;
# the aortic wall is never cleared from the lumen.
VESSELS = {
    "aortic": {
        "groups": GROUPS,
        "band": True,
        "intrusion_exempt": ("surround", "LA"),
        "orifice_surface": 173,
        "lumen_surface": 175,
        "port_surface": 176,
    },
    "pulmonary": {
        "groups": {
            "LA": (33,),
            "RA": (32,),
            "RV": (30,),
            "LV": (31, 34, 35, 36, 37, 38, 39),
            "Ao": (40, 41),
            "surround": (60, 61),
        },
        "band": False,
        "intrusion_exempt": ("LA", "Ao"),
        "intrusion_crossing": True,
        "drop_inverting_bridges": True,
        "blood_cavities": (130,),
        "elastic_increments": 40,
        # the ascending port (176, a cap, not a tetrahedron face) of the aortic wall stays
        "keep_surfaces": (176,),
        "wall": {"overlap_drop_m": 0.0, "cavity_hinge_margin_m": 0.4e-3},
        # the root sinus reaches the surround through the thin RV free wall: surround cells
        # in the root are cut and refilled up to the wall as along the tube
        "passage_from_root": True,
        # no fusion patches in the hinge row region of the contact root (splice slivers)
        "patch": {"inlet_margin_m": 3.0e-3},
        "orifice_surface": 174,
        "lumen_surface": 178,
        "port_surface": 177,
        # the thin RV free wall at the pulmonary root overlaps the surround (native contact
        # overlap) within 1-3 mm of the lumen: such faces leave the constraint set at any distance
    },
}


def _fuse_groups(groups, band):
    """Neighbor groups fused below ``other_fuse_m`` (LA has its own rule with a band)."""
    return tuple(g for g in groups if g != "surround" and not (band and g == "LA"))


def _signed_distance(points, x, cells, mask):
    from cardioforger.core.root_continuity import signed_distance_to_material

    if not mask.any():
        return np.full(len(points), np.inf)
    return signed_distance_to_material(points, x, cells, mask)


def tube_region(points, lumen, extra_m, beyond_m=3e-3):
    """Whether points lie within ``radius + extra_m`` of the ascending centerline."""
    cl = lumen.centreline
    local = lumen.to_local(points)
    s = np.linspace(-1e-3, cl.length + beyond_m, 600)
    centre = cl.frame(s)[0]
    d, k = cKDTree(centre).query(local)
    return (d < cl.radius(np.clip(s[k], 0, cl.length)) + extra_m) & (s[k] > 0)


def cut_surround(x, cells, labels, lumen, *, options=None):
    """Surround cells crossed by the ascending segment (lumen + wall + margin) are removed.

    The tube solid is sampled (axis to outer wall, every ~0.7 mm) beyond the port by 3 mm;
    a surround cell containing a sample, or with a node inside the tube region, goes.
    Returns the removed mask and the sample count.
    """
    from cardioforger.core.root_continuity import inside_cells

    o = {**WALL, **(options or {})}
    surround = np.isin(labels, GROUPS["surround"])
    cl = lumen.centreline
    s = np.arange(0, cl.length + 3e-3, 0.7e-3)
    point, _, normal, binormal = cl.frame(s)
    samples = []
    for fraction in np.linspace(0, 1, 6):
        radius = (cl.radius(s) + o["wall_m"] + o["surround_cut_margin_m"]) * fraction
        count = max(1, int(2 * np.pi * radius.max() / 0.7e-3)) if fraction > 0 else 1
        angle = np.linspace(0, 2 * np.pi, count, endpoint=False)
        ring = point[:, None] + radius[:, None, None] * (
            np.cos(angle)[None, :, None] * normal[:, None]
            + np.sin(angle)[None, :, None] * binormal[:, None]
        )
        samples.append(ring.reshape(-1, 3))
    samples = lumen.to_world(np.vstack(samples))
    ids = np.flatnonzero(surround)
    removed = np.zeros(len(cells), bool)
    centre = x[cells[ids]].mean(1)
    tree = cKDTree(samples)
    near = ids[tree.query(centre)[0] < 15e-3]
    if len(near):
        # containment test of every sample in the nearby surround cells
        from scipy.spatial import Delaunay  # noqa: F401  (kept local)

        hit = np.zeros(len(near), bool)
        v = x[cells[near]]
        edges = np.stack([v[:, 1] - v[:, 0], v[:, 2] - v[:, 0], v[:, 3] - v[:, 0]], -1)
        inverse = np.linalg.inv(edges)
        cell_tree = cKDTree(v.mean(1))
        for start in range(0, len(samples), 20000):
            chunk = samples[start : start + 20000]
            _, k = cell_tree.query(chunk, k=min(16, len(near)))
            k = k.reshape(len(chunk), -1)
            for column in range(k.shape[1]):
                c = k[:, column]
                lam = np.einsum("nij,nj->ni", inverse[c], chunk - v[c, 0])
                inside = (lam >= -1e-9).all(1) & (lam.sum(1) <= 1 + 1e-9)
                hit[c[inside]] = True
        removed[near[hit]] = True
        inside_nodes = tube_region(x, lumen, o["wall_m"] + o["surround_cut_margin_m"])
        removed[ids[inside_nodes[cells[ids]].any(1)]] = True
    del inside_cells
    return removed, len(samples)


def lumen_intrusions(
    x, cells, labels, lumen, *, keep_nodes=(), tolerance_m=0.1e-3, vessel=None, keep_cells=()
):
    """Cells (not surround, not LA) that reach into the lumen above the hinge.

    A cell intrudes when it contains a lumen vertex, or one of its nodes lies inside the
    lumen or within ``tolerance_m`` of it above the inlet ring. These are fibrous ring and
    myocardium slivers inside the contact root; the wall replaces them. Raises if removing
    them would orphan a ``keep_nodes`` node (a valve attachment). Returns the mask.
    """
    from cardioforger.core.root_continuity import inside_cells

    _, signed, _, _ = closest_on_lumen(x, lumen)
    local = lumen.to_local(x)
    inlet = lumen.vertices_local[lumen.inlet]
    theta_in = np.arctan2(inlet[:, 1], inlet[:, 0])
    order = np.argsort(theta_in, kind="stable")
    z_in = np.interp(
        np.arctan2(local[:, 1], local[:, 0]), theta_in[order], inlet[order, 2], period=2 * np.pi
    )
    inside_node = (signed < tolerance_m) & (local[:, 2] > z_in)
    v = VESSELS["aortic"] if vessel is None else vessel
    exempt = [m for g in v["intrusion_exempt"] for m in v["groups"][g]]
    candidates = ~np.isin(labels, exempt)
    contain = np.zeros(len(cells), bool)
    ids = np.flatnonzero(candidates)
    tree = cKDTree(x[cells[ids]].mean(1))
    for vertex in lumen.vertices:
        near = ids[tree.query_ball_point(vertex, 4e-3)]
        if len(near):
            hit = near[[inside_cells(vertex[None], x, cells[[i]])[0] for i in near]]
            contain[hit] = True
    intrude = candidates & (inside_node[cells].any(1) | contain)
    if v.get("intrusion_crossing"):
        # also cells whose faces cross the lumen without a node inside it
        near = np.flatnonzero(candidates & ~intrude)
        near = near[closest_on_lumen(x[cells[near]].mean(1), lumen)[1] < 3e-3]
        faces = cells[near][:, [[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]]].reshape(-1, 3)
        points = np.vstack([x, lumen.vertices])
        allf = np.vstack([faces, lumen.triangles + len(x)])
        is_lumen = np.r_[np.zeros(len(faces), bool), np.ones(len(lumen.triangles), bool)]
        pairs = triangle_intersections(points, allf, subject=is_lumen)
        pairs = pairs[is_lumen[pairs].sum(1) == 1]
        tissue = np.where(is_lumen[pairs[:, 0]], pairs[:, 1], pairs[:, 0])
        intrude[near[np.unique(tissue) // 4]] = True
    # cells that carry a contact root's fixed supports stay (pulmonary trunk, GV1)
    intrude[np.asarray(keep_cells, dtype=np.int64)] = False
    held = np.zeros(len(x), bool)
    held[np.unique(cells[~intrude])] = True
    orphan = np.setdiff1d(np.asarray(keep_nodes, int), np.flatnonzero(held))
    if len(orphan):
        raise ValueError(f"Clearing the lumen would orphan {len(orphan)} valve attachment nodes")
    return intrude


def wall_zones(lumen, x, cells, labels, *, passage=None, options=None, vessel=None):
    """Per lumen vertex: clearances, fused flag, band flag and wall thickness (m)."""
    o = {**WALL, **(options or {})}
    vs = VESSELS["aortic"] if vessel is None else vessel
    groups, with_band = vs["groups"], vs["band"]
    v = lumen.vertices
    clear = {
        name: _signed_distance(v, x, cells, np.isin(labels, mats)) for name, mats in groups.items()
    }
    t = np.full(len(v), o["wall_m"])
    fused = np.zeros(len(v), bool)
    band = np.zeros(len(v), bool)
    reason = np.full(len(v), "", dtype=object)
    la = clear["LA"]
    if with_band:
        hit = la < o["la_fuse_m"]
        fused |= hit
        reason[hit] = "LA"
        band = (la >= o["la_fuse_m"]) & (la <= o["band_max_m"])
        t = np.where(
            band, np.minimum(t, np.clip(la - o["band_gap_m"], o["wall_min_m"], o["wall_m"])), t
        )
    fuse_groups = _fuse_groups(groups, with_band)
    for name in fuse_groups:
        c = clear[name]
        hit = c < o["other_fuse_m"]
        reason[hit & ~fused] = name
        fused |= hit
        t = np.where(
            c >= o["other_fuse_m"],
            np.minimum(t, np.clip(c - o["other_gap_m"], o["wall_min_m"], o["wall_m"])),
            t,
        )
    passage_zone = np.zeros(len(v), bool)
    if passage is not None:
        # through the surround: a free 2 mm wall; the cut surround is refilled up to it
        passage_zone = passage & (clear["surround"] < o["surround_fuse_m"]) & ~fused
        reason[passage_zone] = "surround"
    else:
        t = np.where(
            clear["surround"] >= o["other_fuse_m"],
            np.minimum(
                t, np.clip(clear["surround"] - o["other_gap_m"], o["wall_min_m"], o["wall_m"])
            ),
            t,
        )
    band &= ~fused
    # gap to the tissue that a fused vertex fills up to
    gap = np.min(np.stack([clear[n] for n in groups if n != "surround"]), 0)
    if passage is not None:
        gap = np.where(passage, np.minimum(gap, clear["surround"]), gap)
    # smooth the free thickness over the lumen graph (never above its own limit)
    limit = t.copy()
    edges = np.concatenate(
        [lumen.triangles[:, [0, 1]], lumen.triangles[:, [1, 2]], lumen.triangles[:, [2, 0]]]
    )
    from scipy import sparse as _sparse

    n = len(v)
    graph = _sparse.coo_matrix(
        (
            np.ones(2 * len(edges)),
            (np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]]),
        ),
        shape=(n, n),
    ).tocsr()
    graph.data[:] = 1.0
    degree = np.asarray(graph.sum(1)).ravel()
    for _ in range(o["smooth_iterations"]):
        t = np.minimum(0.5 * t + 0.5 * (graph @ t) / degree, limit)
    return {
        "clearance": clear,
        "fused": fused,
        "band": band,
        "thickness": t,
        "gap": gap,
        "reason": reason,
        "la_gap": la,
        "passage": passage_zone,
    }


def _tet_faces(tets):
    faces = tets[:, [[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]]].reshape(-1, 3)
    return faces, np.repeat(np.arange(len(tets)), 4)


def _keys(faces, n):
    f = np.sort(np.asarray(faces, dtype=np.int64), 1)
    return (f[:, 0] * n + f[:, 1]) * n + f[:, 2]


def _tet_adjacency(tets, n):
    faces, owner = _tet_faces(tets)
    keys = _keys(faces, n)
    order = np.argsort(keys, kind="stable")
    k = keys[order]
    same = np.flatnonzero(k[1:] == k[:-1])
    return owner[order[same]], owner[order[same + 1]], k[same]


def smooth_normals(lumen, iterations=8):
    """Outward vertex normals averaged over the lumen graph; radial on the inlet rim."""
    normals = lumen.normals
    edges = np.concatenate(
        [lumen.triangles[:, [0, 1]], lumen.triangles[:, [1, 2]], lumen.triangles[:, [2, 0]]]
    )
    from scipy import sparse as _sparse

    n = len(normals)
    graph = _sparse.coo_matrix(
        (
            np.ones(2 * len(edges)),
            (np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]]),
        ),
        shape=(n, n),
    ).tocsr()
    graph.data[:] = 1.0
    local = lumen.vertices_local[lumen.inlet]
    radial = np.c_[local[:, :2], np.zeros(len(local))]
    radial /= np.linalg.norm(radial, axis=1, keepdims=True)
    for _ in range(iterations):
        normals = normals + graph @ normals
        normals[lumen.inlet] = radial @ lumen.rotation
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    return normals


def build_plc(x, cells, lumen, zones, *, options=None, columns=None, log=print):
    """Constraint set of the wall fill, made free of intersections.

    Intersections of the outer surface E with anything shrink the local thickness (to at
    least half the minimum wall); pre-existing tissue-tissue overlaps (the native RA and
    surround contact) farther than 3 mm from the lumen are left out of the constraint set.
    """
    o = {**WALL, **(options or {})}
    thickness = zones["thickness"].copy()
    opened = np.zeros(len(thickness), bool)
    dropped = np.zeros(0, np.int64)
    history = []
    for _ in range(12):
        plc = _assemble_plc(x, cells, lumen, zones, thickness, dropped, o, opened, columns)
        faces, markers = plc["faces"], plc["markers"]
        pairs = triangle_intersections(plc["points"], faces, subject=markers != 3)
        tissue_pairs = triangle_intersections(plc["points"], faces, subject=markers == 3)
        pairs = np.unique(np.vstack([pairs.reshape(-1, 2), tissue_pairs.reshape(-1, 2)]), axis=0)
        history.append(len(pairs))
        last = (
            markers[pairs].tolist(),
            lumen.to_local(plc["points"][faces[pairs.ravel()]].mean(1)).tolist(),
        )
        if not len(pairs):
            plc["thickness"] = thickness
            plc["opened"] = opened
            plc["resolve"] = {
                "intersections_per_round": history,
                "dropped_tissue_faces": len(dropped),
                "outer_vertices_thinned": int((thickness < zones["thickness"]).sum()),
                "outer_vertices_opened": int(opened.sum()),
            }
            return plc
        kinds = markers[pairs]
        both_tissue = (kinds == 3).all(1)
        far = plc["tissue_distance"][pairs].min(1) > o["overlap_drop_m"]
        if (both_tissue & ~far).any():
            raise ValueError("Native tissue surfaces intersect near the lumen (overlap_drop_m)")
        dropped = np.union1d(dropped, plc["tissue_face_ids"][pairs[both_tissue].ravel()])
        outer = pairs[~both_tissue].ravel()
        outer = outer[markers[outer] == 2]
        vertices = np.unique(plc["outer_lumen_vertex"][faces[outer]])
        vertices = vertices[vertices >= 0]
        at_floor = thickness[vertices] <= o["wall_min_m"] / 2 + 1e-12
        # E stays out where it keeps folding at the minimum (tiny inlet-cusp triangles)
        opened[vertices[at_floor]] = True
        thickness[vertices] = np.maximum(thickness[vertices] * 0.7, o["wall_min_m"] / 2)
        if (~both_tissue).any() and not len(vertices):
            raise ValueError("Lumen or annulus constraint intersects native tissue")
    raise ValueError(f"Wall constraints still intersect after shrinking: {history} {last}")


PRISM_PERMUTATIONS = np.array(
    [
        [0, 1, 2, 3, 4, 5],
        [1, 2, 0, 4, 5, 3],
        [2, 0, 1, 5, 3, 4],
        [3, 5, 4, 0, 2, 1],
        [4, 3, 5, 1, 0, 2],
        [5, 4, 3, 2, 1, 0],
    ]
)


def split_prisms(prisms, points):
    """Conforming split of prisms (bottom a,b,c; top A,B,C) into three tets each.

    Dompierre et al. (1999): every quad face is cut from its smallest-index vertex, so
    neighboring prisms agree on shared quads. Tets are returned positively oriented.
    """
    prisms = np.asarray(prisms)
    first = np.argmin(prisms, 1)
    v = np.take_along_axis(prisms, PRISM_PERMUTATIONS[first], 1)
    case = np.minimum(v[:, 1], v[:, 5]) < np.minimum(v[:, 2], v[:, 4])
    a = np.stack([v[:, [0, 1, 2, 5]], v[:, [0, 1, 5, 4]], v[:, [0, 4, 5, 3]]], 1)
    b = np.stack([v[:, [0, 1, 2, 4]], v[:, [0, 4, 2, 5]], v[:, [0, 4, 5, 3]]], 1)
    tets = np.where(case[:, None, None], a, b).reshape(-1, 4)
    flip = _signed(points, tets) < 0
    tets[flip] = tets[flip][:, [0, 2, 1, 3]]
    return tets


def _assemble_plc(x, cells, lumen, zones, thickness, dropped, o, opened, columns=None):
    """One attempt of :func:`build_plc` with a given outer thickness and dropped faces.

    The free wall (outer surface E) is a prism layer between the lumen and E; with
    ``columns`` (see :func:`splice_lumen`) the patch vertices take their mid node as E and
    carry a second prism layer up to their tissue face (shared nodes). The prism layers'
    boundary joins the constraint set; tissue faces that are column tops are not repeated.
    """
    from cardioforger.core.root_continuity import boundary_faces

    nv = len(lumen.vertices)
    normals = smooth_normals(lumen)
    fused, t = zones["fused"].copy(), thickness
    is_column = np.zeros(nv, bool)
    if columns is not None:
        is_column[columns["vertices"]] = True
        fused &= ~is_column
    # existing tissue boundary near the lumen
    faces, _ = boundary_faces(cells)
    d_near = np.abs(closest_on_lumen(x[faces].mean(1), lumen)[1])
    selected = np.flatnonzero(d_near < o["near_m"])
    selected = np.setdiff1d(selected, dropped)
    if columns is not None:
        tops = _keys(columns["top_faces"], len(x))
        selected = selected[~np.isin(_keys(faces[selected], len(x)), tops)]
        extra_nodes = columns["tissue_nodes"]
    else:
        extra_nodes = np.zeros(0, np.int64)
    tissue_nodes = np.union1d(np.unique(faces[selected]), extra_nodes)
    tissue_faces = faces[selected]
    tissue_local = np.searchsorted(tissue_nodes, tissue_faces)
    # E: offset of free lumen vertices, the mid node for column vertices
    free = ~fused & ~opened & ~is_column
    has_e = free | is_column
    e_tri_mask = has_e[lumen.triangles].all(1)
    used_e = np.zeros(nv, bool)
    used_e[np.unique(lumen.triangles[e_tri_mask])] = True
    e_points = lumen.vertices + t[:, None] * normals
    if columns is not None:
        e_points[columns["vertices"]] = columns["mid"]
    e_ids = np.full(nv, -1)
    e_ids[used_e] = np.arange(used_e.sum())
    e_points = e_points[used_e]
    end = np.asarray(lumen.outlet)
    if not used_e[end].all():
        raise ValueError("Outlet ring must be free of tissue (extend the ascending segment)")
    n_t = len(tissue_nodes)
    points = np.vstack([x[tissue_nodes], lumen.vertices, e_points])
    lum = n_t + np.arange(nv)
    e_glob = np.where(e_ids >= 0, n_t + nv + e_ids, -1)
    tri = lumen.triangles
    prisms = np.c_[lum[tri[e_tri_mask]], e_glob[tri[e_tri_mask]]]
    prism_labels = [np.full(len(prisms), WALL_MATERIAL)]
    if columns is not None:
        top = np.full(nv, -1)
        top[columns["vertices"]] = np.searchsorted(tissue_nodes, columns["tissue_nodes"])
        ct = tri[columns["triangles"]]
        upper = np.c_[e_glob[ct], top[ct]]
        prisms = np.vstack([prisms, upper])
        prism_labels.append(np.where(columns["upper_band"], BAND_MATERIAL, WALL_MATERIAL))
    prism_labels = np.concatenate(prism_labels)
    prism_tets = split_prisms(prisms, points)
    prism_tet_labels = np.repeat(prism_labels, 3)
    pf, _ = _tet_faces(prism_tets)
    pk = _keys(pf, len(points))
    _, first, counts = np.unique(pk, return_index=True, return_counts=True)
    prism_boundary = pf[first[counts == 1]]
    lumen_faces = lum[tri]
    e_faces = e_glob[tri[e_tri_mask & ~is_column[tri].all(1)]]
    other_lumen = lumen_faces[~e_tri_mask]
    plc_faces = np.vstack([tissue_local, other_lumen, prism_boundary])
    markers = np.r_[
        np.full(len(tissue_local), 3),
        np.full(len(other_lumen), 1),
        np.full(len(prism_boundary), 2),
    ]
    outer_vertex = np.full(len(points), -1)
    outer_vertex[e_glob[used_e]] = np.flatnonzero(used_e)
    outer_vertex[e_glob[is_column & used_e]] = -1  # column mids are fixed
    return {
        "points": points,
        "faces": plc_faces,
        "markers": markers,
        "tissue_nodes": tissue_nodes,
        "lumen_index": lum,
        "lumen_faces": lumen_faces,
        "outer_faces": e_faces,
        "outer_triangle_mask": e_tri_mask & ~is_column[tri].all(1),
        "annulus": np.zeros((0, 3), int),
        "tissue_faces": tissue_local,
        "tissue_face_ids": np.r_[selected, np.full(len(plc_faces) - len(selected), -1)],
        "tissue_distance": np.r_[d_near[selected], np.full(len(plc_faces) - len(selected), np.inf)],
        "outer_lumen_vertex": outer_vertex,
        "prism_tets": prism_tets,
        "prism_labels": prism_tet_labels,
        "prisms": prisms,
        "prism_row_labels": prism_labels,
        "lower_prisms": int(e_tri_mask.sum()),
        "column_vertices": is_column,
    }


def winding_number(points, x, faces, chunk=200):
    """Generalized winding number of a closed triangle surface at ``points``."""
    a, b, c = x[faces[:, 0]], x[faces[:, 1]], x[faces[:, 2]]
    out = np.zeros(len(points))
    for start in range(0, len(points), chunk):
        p = points[start : start + chunk, None]
        ra, rb, rc_ = a[None] - p, b[None] - p, c[None] - p
        la, lb, lc = (np.linalg.norm(v, axis=2) for v in (ra, rb, rc_))
        det = np.einsum("pfi,pfi->pf", ra, np.cross(rb, rc_))
        den = (
            la * lb * lc
            + np.einsum("pfi,pfi->pf", ra, rb) * lc
            + np.einsum("pfi,pfi->pf", rb, rc_) * la
            + np.einsum("pfi,pfi->pf", rc_, ra) * lb
        )
        out[start : start + chunk] = np.arctan2(det, den).sum(1) / (2 * np.pi)
    return np.abs(out)


def fill_wall(
    x,
    cells,
    labels,
    lumen,
    zones,
    *,
    options=None,
    columns=None,
    cut_cells=None,
    cut_labels=None,
    orifice=None,
    cavity_faces=None,
    log=print,
):
    """Conforming tetrahedral fill of the root wall and apposition band (TetGen, -pYc).

    PLC: the existing tissue boundary within ``near_m`` of the lumen (kept unsplit, so the
    fill shares their nodes), the lumen wall, the outer wall surface E (lumen offset by the
    local thickness where the wall is not fused) and the annular end face. Tetrahedra are
    classified by flood fill from the lumen through faces that are not constraints: wall
    up to E, or up to the tissue where fused (shared nodes); band from E outward up to the
    LA in the band zone. Returns a dict with new node positions (design state), new cells
    in global node ids (existing nodes keep theirs, new ones follow ``len(x)``), labels and
    a report.
    """
    o = {**WALL, **(options or {})}
    from cardioforger.core.root_continuity import inside_cells

    plc = build_plc(x, cells, lumen, zones, options=o, columns=columns, log=log)
    log({"plc_resolve": plc["resolve"]})
    points, plc_faces, markers = plc["points"], plc["faces"], plc["markers"]
    tissue_nodes, lum = plc["tissue_nodes"], plc["lumen_index"]
    lumen_faces, e_faces, e_tri_mask = (
        plc["lumen_faces"],
        plc["outer_faces"],
        plc["outer_triangle_mask"],
    )
    tissue_local, annulus = plc["tissue_faces"], plc["annulus"]
    n_t = len(tissue_nodes)
    fused, band, gap = zones["fused"], zones["band"], zones["gap"]
    t = plc["thickness"]
    tetgen = _tetgen()
    generator = tetgen.TetGen(points * 1e3, plc_faces.astype(np.int32), markers.astype(np.int32))
    nodes, tets, *_ = generator.tetrahedralize(switches="pYcQ")
    nodes, tets = np.asarray(nodes, float) * 1e-3, np.asarray(tets, np.int64)
    if not np.allclose(nodes[: len(points)], points, atol=1e-12):
        raise RuntimeError("TetGen did not keep the input points in order")
    log(
        {
            "tetgen": {
                "input_points": len(points),
                "facets": len(plc_faces),
                "nodes": len(nodes),
                "tets": len(tets),
            }
        }
    )
    nn = len(nodes)
    # classification
    centre = nodes[tets].mean(1)
    near = np.abs(closest_on_lumen(centre, lumen)[1]) < o["near_m"] - 2e-3
    tissue = np.zeros(len(tets), bool)
    tissue[near] = inside_cells(centre[near], x, cells)
    closest, signed, tri, _ = closest_on_lumen(centre, lumen)
    vertex = lumen.triangles[tri][
        np.arange(len(tri)),
        np.argmin(
            np.linalg.norm(lumen.vertices[lumen.triangles[tri]] - closest[:, None], axis=2), 1
        ),
    ]
    local = lumen.to_local(centre)
    # below the inlet rim: inside the hinge radius is blood (the passage to the LV)
    inlet_local = lumen.vertices_local[lumen.inlet]
    theta_in = np.arctan2(inlet_local[:, 1], inlet_local[:, 0])
    order = np.argsort(theta_in, kind="stable")
    theta = np.arctan2(local[:, 1], local[:, 0])
    r_in = np.interp(theta, theta_in[order], np.hypot(*inlet_local[order, :2].T), period=2 * np.pi)
    z_in = np.interp(theta, theta_in[order], inlet_local[order, 2], period=2 * np.pi)
    below = local[:, 2] < z_in + 0.3e-3
    blood = (signed < 0) & ~below
    blood |= below & (np.hypot(local[:, 0], local[:, 1]) < r_in)
    # tets on the aortic orifice disk (a virtual interface) are blood
    if orifice is not None and len(orifice):
        local_id = np.full(len(x), -1)
        local_id[plc["tissue_nodes"]] = np.arange(len(plc["tissue_nodes"]))
        disk = local_id[orifice]
        disk = disk[(disk >= 0).all(1)]
        all_faces, all_owner = _tet_faces(tets)
        on_disk = np.zeros(len(tets), bool)
        on_disk[all_owner[np.isin(_keys(all_faces, len(nodes)), _keys(disk, len(nodes)))]] = True
        blood |= on_disk
    # beyond the port plane
    cl = lumen.centreline
    p_end, t_end, _, _ = cl.frame(cl.length)
    beyond = (local - p_end[0]) @ t_end[0] > 0
    per_vertex = np.where(fused, gap + 0.5e-3, t - 0.1e-3)
    per_vertex = np.where(plc["opened"], zones["thickness"], per_vertex)
    if columns is not None:
        per_vertex[columns["vertices"]] = columns["height"] - 0.1e-3
    allow = per_vertex[lumen.triangles[tri]].max(1)
    allow = np.where(below, np.maximum(allow, t[vertex] + o["fillet_m"]), allow)
    # tets inside the prism layer are replaced by the prisms themselves
    prism_tets = plc["prism_tets"]
    in_prism = np.zeros(len(tets), bool)
    reach = t.max() if columns is None else max(t.max(), columns["gap"].max())
    close = np.abs(signed) < reach + 0.5e-3
    in_prism[close] = inside_cells(centre[close], nodes, prism_tets)
    candidate = near & ~tissue & ~blood & ~beyond & ~in_prism & (np.abs(signed) <= allow)
    in_cavity = np.zeros(len(tets), bool)
    cavity_any = np.zeros(len(tets), bool)
    if cavity_faces is not None and len(cavity_faces):
        # tetrahedra inside a ventricular cavity (closed surface) are blood
        ids = np.flatnonzero(near & ~tissue & ~blood & ~beyond & ~in_prism)
        in_cavity[ids] = winding_number(centre[ids], x, cavity_faces) > 0.5
        cavity_any = in_cavity.copy()
        # the inlet ring lies on the cavity's ring faces: the wall closes there
        hinge_d, _ = cKDTree(lumen.vertices[lumen.inlet]).query(centre)
        in_cavity &= hinge_d > o["cavity_hinge_margin_m"]
        blood |= in_cavity
        candidate &= ~in_cavity
        log({"cavity_blood_tets": int(in_cavity.sum())})
    # flood fill through non-constraint faces
    left, right, shared = _tet_adjacency(tets, nn)
    constraint = np.isin(shared, _keys(plc_faces, nn))
    left, right = left[~constraint], right[~constraint]
    from scipy import sparse as _sparse
    from scipy.sparse.csgraph import connected_components

    def grow(seeds, allowed):
        ok = allowed[left] & allowed[right]
        graph = _sparse.coo_matrix(
            (np.ones(ok.sum()), (left[ok], right[ok])), shape=(len(tets),) * 2
        )
        _, comp = connected_components(graph, directed=False)
        keep = np.isin(comp, np.unique(comp[seeds & allowed]))
        return keep & allowed

    faces_all, face_owner = _tet_faces(tets)
    face_keys = _keys(faces_all, nn)
    lumen_keys = _keys(lumen_faces, nn)
    prism_faces, _ = _tet_faces(prism_tets)
    on_lumen = np.zeros(len(tets), bool)
    on_lumen[face_owner[np.isin(face_keys, np.r_[lumen_keys, _keys(prism_faces, nn)])]] = True
    wall = grow(on_lumen & candidate, candidate)
    # every lumen face outside the prisms gets the tet on its outer side (no wall holes)
    outside_lumen = np.zeros(len(tets), bool)
    outside_lumen[face_owner[np.isin(face_keys, lumen_keys)]] = True
    forced = outside_lumen & (signed > 0) & ~tissue & ~in_prism & ~beyond & ~in_cavity
    wall |= forced
    # band: outside E in the band zone, up to the LA
    band_e = e_faces[band[lumen.triangles[e_tri_mask]].all(1)]
    on_e = np.zeros(len(tets), bool)
    on_e[face_owner[np.isin(face_keys, _keys(band_e, nn))]] = True
    band_allow = band[vertex] & (signed <= zones["la_gap"][vertex] + 0.5e-3) & (signed > 0)
    band_candidate = near & ~tissue & ~blood & ~beyond & ~wall & ~in_prism & band_allow
    bands = grow(on_e & band_candidate, band_candidate)
    # surround refill: outside E in the passage, inside the removed surround cells
    refill = np.zeros(len(tets), bool)
    refill_label = np.zeros(len(tets), int)
    if cut_cells is not None and zones["passage"].any():
        passage = zones["passage"]
        pe = e_faces[passage[lumen.triangles[e_tri_mask]].all(1)]
        on_pe = np.zeros(len(tets), bool)
        on_pe[face_owner[np.isin(face_keys, _keys(pe, nn))]] = True
        maybe = ~tissue & ~blood & ~beyond & ~wall & ~bands & ~in_prism & (signed > 0)
        inside_cut = np.full(len(tets), -1)
        inside_cut[maybe] = _containing_cell(centre[maybe], x, cut_cells)
        # the surround slides on the heart (contact 160/161): the refill never takes a heart node
        heart = np.zeros(nn, bool)
        heart[:n_t] = np.isin(tissue_nodes, np.unique(cells[~np.isin(labels, GROUPS["surround"])]))
        refill_candidate = maybe & (inside_cut >= 0) & ~heart[tets].any(1) & ~cavity_any
        refill = grow(on_pe & refill_candidate, refill_candidate)
        refill_label[refill] = cut_labels[inside_cut[refill]]
    # clean-up: drop selected tets hanging by fewer than two faces, fill enclosed voids
    selected = wall | bands | refill
    tissue = tissue | in_prism
    for _ in range(10):
        solid = selected | tissue
        both = np.zeros(len(tets), int)
        adj_l, adj_r, _ = _tet_adjacency(tets, nn)
        np.add.at(both, adj_l, solid[adj_r])
        np.add.at(both, adj_r, solid[adj_l])
        drop = selected & (both <= 1) & ~forced
        add = ~selected & ~tissue & ~blood & ~beyond & near & (both >= 4)
        if not drop.any() and not add.any():
            break
        selected &= ~drop
        wall = (wall | add) & selected | add
        bands &= selected
        refill &= selected
        selected = wall | bands | refill
    # flat pass-1 tets (cocircular tube points) follow their non-constraint neighbors
    volume = np.abs(_signed(nodes, tets))
    flat = volume < 1e-4 * np.median(volume[selected])
    for _ in range(4):
        votes = np.zeros(len(tets))
        np.add.at(votes, left, selected[right].astype(float))
        np.add.at(votes, right, selected[left].astype(float))
        degree = np.zeros(len(tets))
        np.add.at(degree, left, 1.0)
        np.add.at(degree, right, 1.0)
        follow = flat & ~tissue & ~blood & ~beyond & (votes > 0.5 * np.maximum(degree, 1))
        drop_flat = flat & selected & ~follow
        if not (follow & ~selected).any() and not drop_flat.any():
            break
        wall |= follow & ~selected
        selected = (selected | follow) & ~drop_flat
        wall &= selected
        bands &= selected
        refill &= selected
    region = np.where(bands, BAND_MATERIAL, np.where(refill, refill_label, WALL_MATERIAL))
    nodes2, tets2, labels2, pass2 = _remesh_selected(nodes, tets, selected, region, o, log)
    prism_tets, prism_tet_labels, tets2, labels2, caps = _fix_flat_caps(
        nodes2, plc, tets2, labels2, n_t, len(lumen.vertices)
    )
    log({"flat_caps": caps})
    material = np.r_[prism_tet_labels, labels2]
    new_tets = np.vstack([prism_tets, tets2])
    nodes = nodes2
    nn = len(nodes)
    # node numbering: tissue nodes keep their global ids, the rest are appended
    used = np.unique(new_tets)
    glob = np.full(nn, -1)
    is_tissue = used < n_t
    glob[used[is_tissue]] = tissue_nodes[used[is_tissue]]
    fresh = used[~is_tissue]
    glob[fresh] = len(x) + np.arange(len(fresh))
    cells_new = glob[new_tets]
    report = {
        "plc": {
            "tissue_faces": len(tissue_local),
            "lumen_faces": len(lumen_faces),
            "outer_faces": len(e_faces),
            "annulus_faces": len(annulus),
        },
        "tetgen_switches": ["pYcQ (pass 1, classification)", f"pYq{o['quality']}Q (pass 2)"],
        "prism_tets": len(prism_tets),
        "pass2": pass2,
        "flat_caps": caps,
        "wall_cells": int((material == WALL_MATERIAL).sum()),
        "band_cells": int((material == BAND_MATERIAL).sum()),
        "surround_refill_cells": int(np.isin(material, GROUPS["surround"]).sum()),
        "pass1_flat_tets": int(flat.sum()),
        "forced_lumen_cover_tets": int(forced.sum()),
        "new_nodes": len(fresh),
        "lumen_vertices_used": int(np.isin(lum, used).sum()),
    }
    return {
        "positions": nodes[fresh],
        "fresh_plc_index": fresh,
        "cells": cells_new,
        "labels": material,
        "lumen_global": np.where(np.isin(lum, used), glob[lum], -1),
        "plc_nodes": nodes,
        "tets": tets,
        "classes": {
            "wall": wall,
            "band": bands,
            "refill": refill,
            "tissue": tissue,
            "blood": blood,
            "beyond": beyond,
        },
        "glob": glob,
        "n_tissue_points": n_t,
        "report": report,
    }


def triangle_intersections(points, faces, radius=None, subject=None):
    """Pairs of triangles that intersect without sharing a vertex (edge-through-face test).

    Candidate pairs come from centroid proximity (``radius`` defaults to the longest edge).
    Pairs sharing a vertex are skipped. Returns an (k, 2) array of face indices.
    """
    tri = points[faces]
    centre = tri.mean(1)
    edge = np.linalg.norm(tri - np.roll(tri, 1, 1), axis=2).max()
    if subject is None:
        pairs = cKDTree(centre).query_pairs(radius or edge, output_type="ndarray")
    else:
        # pairs with at least one ``subject`` face (radius: both half-sizes)
        subject = np.flatnonzero(subject)
        size = np.linalg.norm(tri - centre[:, None], axis=2).max(1)
        found = cKDTree(centre).query_ball_point(centre[subject], size[subject] + size.max())
        pairs = np.array(
            [(i, j) for i, near in zip(subject, found, strict=True) for j in near if j != i],
            dtype=np.int64,
        ).reshape(-1, 2)
        pairs = np.unique(np.sort(pairs, 1), axis=0)
    if not len(pairs):
        return pairs.reshape(-1, 2)
    share = (faces[pairs[:, 0], :, None] == faces[pairs[:, 1], None, :]).any((1, 2))
    pairs = pairs[~share]

    def edge_hits(a_ids, b_ids):
        hit = np.zeros(len(a_ids), bool)
        b = tri[b_ids]
        n = np.cross(b[:, 1] - b[:, 0], b[:, 2] - b[:, 0])
        for k in range(3):
            p, q = tri[a_ids, k], tri[a_ids, (k + 1) % 3]
            dp = np.einsum("ij,ij->i", p - b[:, 0], n)
            dq = np.einsum("ij,ij->i", q - b[:, 0], n)
            cross = (dp * dq) < 0
            with np.errstate(divide="ignore", invalid="ignore"):
                s = dp / (dp - dq)
            point = p + s[:, None] * (q - p)
            inside = np.ones(len(a_ids), bool)
            for j in range(3):
                e0, e1 = b[:, j], b[:, (j + 1) % 3]
                inside &= np.einsum("ij,ij->i", np.cross(e1 - e0, point - e0), n) >= 0
            hit |= cross & inside
        return hit

    hit = edge_hits(pairs[:, 0], pairs[:, 1]) | edge_hits(pairs[:, 1], pairs[:, 0])
    return pairs[hit]


def _signed(points, tets):
    v = points[tets]
    return (
        np.einsum("ij,ij->i", np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), v[:, 3] - v[:, 0]) / 6
    )


def _remesh_selected(nodes, tets, selected, region, o, log):
    """Closed-domain TetGen re-mesh (-pYq) of the selected pass-1 tetrahedra.

    The boundary of the selection (lumen, tissue, outer and cut faces) and the interfaces
    between regions of different material are kept as constraints without Steiner points,
    so every node on them is reused; interior Steiner points restore quality. Labels come
    from the pass-1 tet that contains each new centroid. Coordinates in mm for TetGen.
    """
    n = len(nodes)
    faces, owner = _tet_faces(tets)
    keys = _keys(faces, n)
    pick = selected[owner]
    order = np.argsort(keys[pick], kind="stable")
    k = keys[pick][order]
    f = faces[pick][order]
    o_ = owner[pick][order]
    _unique, start, counts = np.unique(k, return_index=True, return_counts=True)
    boundary = f[start[counts == 1]]
    pair = start[counts == 2]
    interface = region[o_[pair]] != region[o_[pair + 1]]
    internal = f[pair[interface]]
    plc = np.vstack([boundary, internal])
    used, local = np.unique(plc, return_inverse=True)
    local = local.reshape(-1, 3).astype(np.int32)
    tetgen = _tetgen()
    generator = tetgen.TetGen(nodes[used] * 1e3, local)
    switches = f"pYq{o['quality']}Q"
    nodes2, tets2, *_ = generator.tetrahedralize(switches=switches)
    nodes2, tets2 = np.asarray(nodes2, float) * 1e-3, np.asarray(tets2, np.int64)
    if not np.allclose(nodes2[: len(used)], nodes[used], atol=1e-12):
        raise RuntimeError("TetGen pass 2 did not keep the constraint points in order")
    vol = _signed(nodes2, tets2)
    tets2[vol < 0] = tets2[vol < 0][:, [0, 2, 1, 3]]
    # labels from the containing pass-1 tet
    centre = nodes2[tets2].mean(1)
    ids = np.flatnonzero(selected)
    v = nodes[tets[ids]]
    ok = np.abs(_signed(nodes, tets[ids])) > 0
    inverse = np.zeros((len(ids), 3, 3))
    inverse[ok] = np.linalg.inv(
        np.stack([v[ok, 1] - v[ok, 0], v[ok, 2] - v[ok, 0], v[ok, 3] - v[ok, 0]], -1)
    )
    _, near = cKDTree(v.mean(1)).query(centre, k=min(12, len(ids)))
    label = np.full(len(tets2), WALL_MATERIAL)
    found = np.zeros(len(tets2), bool)
    for column in range(near.shape[1]):
        c = near[:, column]
        lam = np.einsum("nij,nj->ni", inverse[c], centre - v[c, 0])
        inside = ok[c] & (lam >= -1e-6).all(1) & (lam.sum(1) <= 1 + 1e-6) & ~found
        label[inside] = region[ids[c[inside]]]
        found |= inside
    label[~found] = region[ids[near[~found, 0]]]
    # map back: constraint points keep their pass-1 index, Steiner points are appended
    index = np.r_[used, n + np.arange(len(nodes2) - len(used))]
    all_nodes = np.vstack([nodes, nodes2[len(used) :]])
    report = {
        "switches": switches,
        "constraint_faces": len(plc),
        "interface_faces": len(internal),
        "steiner_points": len(nodes2) - len(used),
        "tets": len(tets2),
        "labels_by_nearest": int((~found).sum()),
    }
    log({"tetgen_pass2": report})
    return all_nodes, index[tets2], label, report


def _containing_cell(points, x, cells, k=16):
    """Index of the cell containing each point (-1 outside)."""
    v = x[cells]
    edges = np.stack([v[:, 1] - v[:, 0], v[:, 2] - v[:, 0], v[:, 3] - v[:, 0]], -1)
    inverse = np.linalg.inv(edges)
    _, near = cKDTree(v.mean(1)).query(points, k=min(k, len(cells)))
    near = near.reshape(len(points), -1)
    result = np.full(len(points), -1)
    for column in range(near.shape[1]):
        c = near[:, column]
        lam = np.einsum("nij,nj->ni", inverse[c], points - v[c, 0])
        inside = (lam >= -1e-9).all(1) & (lam.sum(1) <= 1 + 1e-9) & (result < 0)
        result[inside] = c[inside]
    return result


# --------------------------------------------------------------------------- lumen (u, w)
def lumen_uw(lumen):
    """Angle u (root-local, STJ angle carried along the tube) and height w per lumen vertex."""
    if lumen.uw is not None:
        return lumen.uw.copy()
    local = lumen.vertices_local
    u = np.arctan2(local[:, 1], local[:, 0])
    n0 = lumen.contact_root
    count = len(lumen.stj)
    tube = np.arange(n0, len(local))
    u[tube] = u[lumen.stj[(tube - n0) % count]]
    return np.c_[u, lumen.height]


def project_uw(points, lumen, uw=None):
    """Closest lumen point, signed distance and (u, w) of points (u unwrapped per triangle)."""
    uw = lumen_uw(lumen) if uw is None else uw
    point, signed, tri, normal = closest_on_lumen(points, lumen)
    t = lumen.triangles[tri]
    a, b, c = (lumen.vertices[t[:, i]] for i in range(3))
    v0, v1, v2 = b - a, c - a, point - a
    d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
    d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
    den = np.maximum(d00 * d11 - d01 * d01, 1e-30)
    wb, wc = (d11 * d20 - d01 * d21) / den, (d00 * d21 - d01 * d20) / den
    wa = 1 - wb - wc
    u = uw[t, 0]
    u = u[:, :1] + np.angle(np.exp(1j * (u - u[:, :1])))
    result = np.c_[
        wa * u[:, 0] + wb * u[:, 1] + wc * u[:, 2],
        wa * uw[t[:, 0], 1] + wb * uw[t[:, 1], 1] + wc * uw[t[:, 2], 1],
    ]
    result[:, 0] = np.angle(np.exp(1j * result[:, 0]))
    return point, signed, result, normal


PATCH = {
    "la_limit_m": 4.4e-3,
    "other_limit_m": 1.5e-3,
    "inlet_margin_m": 1.5e-3,
    "facing_cos": 0.3,
    "min_uw_area_ratio": 0.05,
}


def _uw_area(uw, faces, scale):
    p = uw[faces]
    du = np.angle(np.exp(1j * (p[:, :, 0] - p[:, :1, 0]))) * scale
    dw = p[:, :, 1] - p[:, :1, 1]
    return 0.5 * (du[:, 1] * dw[:, 2] - du[:, 2] * dw[:, 1])


def select_patches(x, cells, labels, lumen, *, w_max=None, options=None, vessel=None):
    """Tissue boundary faces that the root wall fuses to, projected onto the lumen.

    LA faces within ``la_limit_m`` (fused below 2.5 mm, apposition band above) and RA, RV,
    LV, ring and vessel faces within ``other_limit_m`` of the lumen, facing it, above the
    inlet row and below ``w_max``. Faces whose projection folds (orientation opposite to
    the majority in (u, w)) or overlaps a nearer face are dropped; components smaller than
    three faces are dropped. Returns a dict (faces in global node ids, per-node projection
    and distance, per-face group) and a report.
    """
    from cardioforger.core.root_continuity import boundary_faces

    o = {**PATCH, **(options or {})}
    uw_l = lumen_uw(lumen)
    faces, owner = boundary_faces(cells)
    material = labels[owner]
    vs = VESSELS["aortic"] if vessel is None else vessel
    groups, with_band = vs["groups"], vs["band"]
    group = np.full(len(faces), "", dtype=object)
    group[np.isin(material, groups["LA"])] = "LA"
    for name in _fuse_groups(groups, with_band):
        group[np.isin(material, groups[name])] = name
    limit = np.where((group == "LA") & with_band, o["la_limit_m"], o["other_limit_m"])
    candidate = group != ""
    nodes = np.unique(faces[candidate])
    point, signed, uw, _ = project_uw(x[nodes], lumen, uw_l)
    lookup = np.full(len(x), -1)
    lookup[nodes] = np.arange(len(nodes))
    d = np.full(len(x), np.inf)
    d[nodes] = signed
    inlet = lumen.vertices_local[lumen.inlet]
    theta = np.arctan2(inlet[:, 1], inlet[:, 0])
    order = np.argsort(theta, kind="stable")
    z_in = np.interp(uw[:, 0], theta[order], inlet[order, 2], period=2 * np.pi)
    ok_node = np.zeros(len(x), bool)
    ok_node[nodes] = (signed > 0) & (uw[:, 1] > z_in + o["inlet_margin_m"])
    if w_max is not None:
        ok_node[nodes] &= uw[:, 1] < w_max
    candidate &= ok_node[faces].all(1) & (d[faces] <= limit[:, None]).all(1)
    # facing the lumen
    tri = x[faces]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-30)
    centre_point, _, _, _ = closest_on_lumen(tri.mean(1), lumen)
    towards = centre_point - tri.mean(1)
    towards /= np.maximum(np.linalg.norm(towards, axis=1, keepdims=True), 1e-30)
    candidate &= np.einsum("ij,ij->i", normal, towards) > o["facing_cos"]
    ids = np.flatnonzero(candidate)
    face_uw = np.full((len(x), 2), np.nan)
    face_uw[nodes] = uw
    scale = 13e-3
    area = _uw_area(face_uw, faces[ids], scale)
    sign = np.sign(np.median(area))
    real = 0.5 * np.linalg.norm(
        normal[ids] * 0 + np.cross(tri[ids, 1] - tri[ids, 0], tri[ids, 2] - tri[ids, 0]), axis=1
    )
    good = (np.sign(area) == sign) & (np.abs(area) > o["min_uw_area_ratio"] * real)
    ids = ids[good]
    # overlaps in (u, w): a face whose centroid lies in a nearer face's projection goes
    centre_uw = np.c_[
        np.angle(np.exp(1j * face_uw[faces[ids], 0])).mean(1), face_uw[faces[ids], 1].mean(1)
    ]
    mean_d = d[faces[ids]].mean(1)
    tree = cKDTree(np.c_[centre_uw[:, 0] * scale, centre_uw[:, 1]])
    drop = np.zeros(len(ids), bool)
    for i, near in enumerate(
        tree.query_ball_point(np.c_[centre_uw[:, 0] * scale, centre_uw[:, 1]], 4e-3)
    ):
        for j in near:
            if j == i or mean_d[j] >= mean_d[i]:
                continue
            p = face_uw[faces[ids[j]]]
            q = np.c_[
                np.angle(np.exp(1j * (p[:, 0] - centre_uw[i, 0]))) * scale,
                p[:, 1] - centre_uw[i, 1],
            ]
            # centroid of i (origin) inside triangle j?
            s1 = q[0, 0] * q[1, 1] - q[0, 1] * q[1, 0]
            s2 = q[1, 0] * q[2, 1] - q[1, 1] * q[2, 0]
            s3 = q[2, 0] * q[0, 1] - q[2, 1] * q[0, 0]
            if (s1 > 0 and s2 > 0 and s3 > 0) or (s1 < 0 and s2 < 0 and s3 < 0):
                drop[i] = True
                break
    ids = ids[~drop]
    # components through shared edges; drop tiny ones
    from scipy import sparse as _sparse
    from scipy.sparse.csgraph import connected_components

    f = faces[ids]
    edges = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1)
    owner_e = np.tile(np.arange(len(ids)), 3)
    key = edges[:, 0] * len(x) + edges[:, 1]
    order = np.argsort(key, kind="stable")
    same = np.flatnonzero(key[order][1:] == key[order][:-1])
    a, b = owner_e[order[same]], owner_e[order[same + 1]]
    graph = _sparse.coo_matrix((np.ones(len(a)), (a, b)), shape=(len(ids),) * 2)
    _, comp = connected_components(graph, directed=False)
    sizes = np.bincount(comp)
    keep = sizes[comp] >= 3
    ids = ids[keep]
    used = np.unique(faces[ids])
    return {
        "faces": faces[ids],
        "group": group[ids],
        "material": material[ids],
        "nodes": used,
        "projection": point[lookup[used]],
        "uw": face_uw[used],
        "distance": d[used],
        "points": x[used],
        "orientation": float(sign),
    }, {
        "faces": len(ids),
        "by_group": {g: int((group[ids] == g).sum()) for g in groups if g != "surround"},
        "dropped_folded": int((~good).sum()),
        "dropped_overlap": int(drop.sum()),
        "dropped_small_components": int((~keep).sum()),
    }


# --------------------------------------------------------------------------- 2-D helpers
def _cross2(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _polygon_area(q):
    return 0.5 * np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1])


def _segments_cross(p1, p2, q1, q2):
    d1 = _cross2(q2 - q1, p1 - q1)
    d2 = _cross2(q2 - q1, p2 - q1)
    d3 = _cross2(p2 - p1, q1 - p1)
    d4 = _cross2(p2 - p1, q2 - p1)
    return (d1 * d2 < 0) & (d3 * d4 < 0)


def _min_angle(a, b, c):
    def angle(p, q, r):
        u, v = q - p, r - p
        cos = (u * v).sum(-1) / np.maximum(
            np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1), 1e-30
        )
        return np.degrees(np.arccos(np.clip(cos, -1, 1)))

    return np.minimum(np.minimum(angle(a, b, c), angle(b, c, a)), angle(c, a, b))


def ear_clip(q, loop):
    """Best-ear triangulation of a simple CCW polygon given by ``loop`` indices into ``q``."""
    remaining = list(loop)
    triangles = []
    while len(remaining) > 3:
        m = len(remaining)
        best, best_angle = None, -1.0
        idx = np.array(remaining)
        for j in range(m):
            i0, i1, i2 = remaining[j - 1], remaining[j], remaining[(j + 1) % m]
            a, b, c = q[i0], q[i1], q[i2]
            if _cross2(b - a, c - a) <= 1e-18:
                continue
            others = idx[(idx != i0) & (idx != i1) & (idx != i2)]
            t = q[others]
            inside = (
                (_cross2(b - a, t - a) > -1e-15)
                & (_cross2(c - b, t - b) > -1e-15)
                & (_cross2(a - c, t - c) > -1e-15)
            )
            # coincident duplicates (bridge vertices) do not block
            same = (
                (np.abs(t - a).sum(1) < 1e-15)
                | (np.abs(t - b).sum(1) < 1e-15)
                | (np.abs(t - c).sum(1) < 1e-15)
            )
            if (inside & ~same).any():
                continue
            angle = _min_angle(a, b, c)
            if angle > best_angle:
                best, best_angle = j, angle
        if best is None:
            raise ValueError("Gap polygon could not be ear-clipped")
        m = len(remaining)
        triangles.append((remaining[best - 1], remaining[best], remaining[(best + 1) % m]))
        remaining.pop(best)
    triangles.append(tuple(remaining))
    return np.asarray(triangles)


def polygon_with_hole(q, outer, hole):
    """Single polygon from a CCW outer loop and a CW hole loop joined by a visible bridge."""
    outer, hole = list(outer), list(hole)
    hq = q[hole]
    start = int(np.argmax(hq[:, 0]))
    h = hole[start]
    candidates = sorted(range(len(outer)), key=lambda i: np.linalg.norm(q[outer[i]] - q[h]))
    edges_o = [(outer[i], outer[(i + 1) % len(outer)]) for i in range(len(outer))]
    edges_h = [(hole[i], hole[(i + 1) % len(hole)]) for i in range(len(hole))]
    for i in candidates:
        o = outer[i]
        blocked = False
        for a, b in edges_o + edges_h:
            if o in (a, b) or h in (a, b):
                continue
            if _segments_cross(q[o], q[h], q[a], q[b]):
                blocked = True
                break
        if not blocked:
            ring = hole[start:] + hole[:start]
            return outer[: i + 1] + ring + [h, o] + outer[i + 1 :]
    raise ValueError("No visible bridge between gap loops")


def _boundary_loops(triangles):
    """Directed boundary loops (as vertex lists) of an oriented triangle set."""
    edges = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
    key = {tuple(e) for e in edges.tolist()}
    open_edges = [e for e in edges.tolist() if (e[1], e[0]) not in key]
    nxt = {}
    for a, b in open_edges:
        if a in nxt:
            raise ValueError("Non-manifold boundary vertex")
        nxt[a] = b
    loops, seen = [], set()
    for a in list(nxt):
        if a in seen:
            continue
        loop, v = [], a
        while v not in seen:
            seen.add(v)
            loop.append(v)
            v = nxt[v]
        loops.append(loop)
    return loops


def retriangulate_lumen(lumen, patch, *, margin_m=0.8e-3, scale=13e-3):
    """Lumen surface with the fusion patches' own triangulation (projected) spliced in.

    Lumen triangles within ``margin_m`` of a patch (in the (u, w) chart, u scaled by
    ``scale``) are removed; the gap between their hole loop and the patch boundary is
    ear-clipped. Returns vertices (3-D, on the lumen), (u, w), triangles (lumen outward),
    the source of each vertex (lumen vertex id, or -1 - patch node index) and a report.
    """
    from scipy import sparse as _sparse
    from scipy.sparse.csgraph import connected_components

    uw = lumen_uw(lumen)
    nv = len(uw)
    faces_g = patch["faces"]
    lookup = {int(n): i for i, n in enumerate(patch["nodes"])}
    pf = np.vectorize(lookup.get)(faces_g)
    pn = len(patch["nodes"])
    # patch components
    edges = np.sort(np.concatenate([pf[:, [0, 1]], pf[:, [1, 2]], pf[:, [2, 0]]]), 1)
    owner = np.tile(np.arange(len(pf)), 3)
    key = edges[:, 0] * pn + edges[:, 1]
    order = np.argsort(key, kind="stable")
    same = np.flatnonzero(key[order][1:] == key[order][:-1])
    graph = _sparse.coo_matrix(
        (np.ones(len(same)), (owner[order[same]], owner[order[same + 1]])), shape=(len(pf),) * 2
    )
    _, comp = connected_components(graph, directed=False)
    # orient patch faces like the lumen (outward = out of the blood) in (u, w)
    sign = patch["orientation"]
    lumen_sign = np.sign(np.median(_uw_area(uw, lumen.triangles, scale)))
    if sign != lumen_sign:
        pf = pf[:, ::-1]
    removed = np.zeros(len(lumen.triangles), bool)
    gap_tris = []
    report = {"components": int(comp.max() + 1), "gap_triangles": 0, "removed_lumen_triangles": 0}
    puw = patch["uw"]
    for c in range(comp.max() + 1):
        f = pf[comp == c]
        u0 = np.angle(np.mean(np.exp(1j * puw[np.unique(f), 0])))

        def chart(u, w, u0=u0):
            return np.c_[np.angle(np.exp(1j * (u - u0))) * scale, w]

        lq = chart(uw[:, 0], uw[:, 1])
        pq = chart(puw[:, 0], puw[:, 1])
        loops = _boundary_loops(f)
        if len(loops) != 1:
            raise ValueError(f"Fusion patch {c} has {len(loops)} boundary loops (holes)")
        ploop = loops[0]
        poly = pq[ploop]
        # lumen vertices near or inside the patch
        inside = np.zeros(nv, bool)
        k = len(poly)
        for i in range(k):
            a, b = poly[i], poly[(i + 1) % k]
            cross = ((a[1] > lq[:, 1]) != (b[1] > lq[:, 1])) & (
                lq[:, 0] < (b[0] - a[0]) * (lq[:, 1] - a[1]) / (b[1] - a[1] + 1e-300) + a[0]
            )
            inside ^= cross
        seg_a, seg_b = poly, np.roll(poly, -1, 0)
        ab = seg_b - seg_a
        tparam = np.clip(
            np.einsum("vkj,kj->vk", lq[:, None] - seg_a[None], ab)
            / np.maximum((ab * ab).sum(1), 1e-30),
            0,
            1,
        )
        dist = np.linalg.norm(
            lq[:, None] - (seg_a[None] + tparam[..., None] * ab[None]), axis=2
        ).min(1)
        near = inside | (dist < margin_m)
        hit = near[lumen.triangles].any(1)
        # triangles crossing the patch loop
        tri_q = lq[lumen.triangles]
        far = np.abs(tri_q[:, :, 0]).max(1) < np.pi * scale * 0.9
        for e in range(3):
            p1, p2 = tri_q[:, e], tri_q[:, (e + 1) % 3]
            for i in range(k):
                hit |= far & _segments_cross(p1, p2, seg_a[i][None], seg_b[i][None])
        removed |= hit
        holes = _boundary_loops(lumen.triangles[hit])
        if len(holes) != 1:
            raise ValueError(f"Patch {c}: removed lumen region has {len(holes)} loops")
        # the removed region's boundary runs CCW around it (lumen orientation); the gap
        # polygon is that loop with the patch boundary (reversed) as its hole
        q = np.vstack([lq, pq])
        outer = list(holes[0])
        if _polygon_area(q[outer]) < 0:
            outer = outer[::-1]
        hole = [nv + i for i in ploop]
        if _polygon_area(q[hole]) > 0:
            hole = hole[::-1]
        polygon = polygon_with_hole(q, outer, hole)
        tris = delaunay_flip(q, ear_clip(q, polygon))
        gap_tris.append(tris)
        report["gap_triangles"] += len(tris)
        report[f"patch_{c}"] = {
            "faces": len(f),
            "gap_triangles": len(tris),
            "removed": int(hit.sum()),
        }
    report["removed_lumen_triangles"] = int(removed.sum())
    gap = np.vstack(gap_tris) if gap_tris else np.zeros((0, 3), int)
    triangles = np.vstack([lumen.triangles[~removed], gap, pf + nv])
    # orient every triangle like the lumen in the (u, w) chart (local unwrap per triangle)
    all_uw = np.vstack([uw, puw])
    area = _uw_area(all_uw, triangles, scale)
    flip = np.sign(area) != lumen_sign
    triangles[flip] = triangles[flip][:, ::-1]
    vertices = np.vstack([lumen.vertices, patch["projection"]])
    used = np.unique(triangles)
    remap = np.full(len(vertices), -1)
    remap[used] = np.arange(len(used))
    source = np.r_[np.arange(nv), -1 - np.arange(pn)][used]
    report["gap_min_angle_deg"] = (
        float(_min_angle(*(np.c_[all_uw[t][:, 0] * scale, all_uw[t][:, 1]] for t in gap.T)).min())
        if len(gap)
        else None
    )
    return vertices[used], all_uw[used], remap[triangles], source, report


def delaunay_flip(q, triangles, *, iterations=200):
    """Lawson edge flips (2-D chart ``q``) among the given CCW triangles; boundary fixed."""
    tris = np.asarray(triangles).copy()
    for _ in range(iterations):
        edge_map = {}
        for t, tri in enumerate(tris.tolist()):
            for e in range(3):
                a, b = tri[e], tri[(e + 1) % 3]
                edge_map.setdefault((min(a, b), max(a, b)), []).append((t, tri[(e + 2) % 3]))
        flipped, touched = 0, set()
        for (a, b), owners in edge_map.items():
            if len(owners) != 2:
                continue
            (t1, c), (t2, d) = owners
            if t1 in touched or t2 in touched:
                continue
            pa, pb, pc, pd = q[a], q[b], q[c], q[d]

            def angle(p, x, y):
                u, v = x - p, y - p
                return np.arccos(
                    np.clip(u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-30), -1, 1)
                )

            if angle(pc, pa, pb) + angle(pd, pa, pb) <= np.pi + 1e-9:
                continue
            # convex quad: c and d on opposite sides of a-b, a and b on opposite sides of c-d
            if _cross2(pd - pc, pa - pc) * _cross2(pd - pc, pb - pc) >= 0:
                continue
            n1, n2 = [c, d, a], [d, c, b]
            if _cross2(q[n1[1]] - q[n1[0]], q[n1[2]] - q[n1[0]]) < 0:
                n1 = n1[::-1]
            if _cross2(q[n2[1]] - q[n2[0]], q[n2[2]] - q[n2[0]]) < 0:
                n2 = n2[::-1]
            tris[t1], tris[t2] = n1, n2
            touched |= {t1, t2}
            flipped += 1
        if not flipped:
            break
    return tris


COLUMN = {
    "la_fuse_m": WALL["la_fuse_m"],
    "band_gap_m": WALL["band_gap_m"],
    "wall_m": WALL["wall_m"],
    "wall_min_m": WALL["wall_min_m"],
}


def splice_lumen(lumen, patch, *, options=None, band=True):
    """Lumen with the fusion patches spliced in, plus the two-layer column description.

    Every patch node gets a lumen vertex (its projection onto the contact root/tube, so the
    lumen stays on the contact root) and a mid node on the straight column towards the
    tissue node, at the wall height ``min(clip(gap - band_gap, wall_min, wall), gap / 2)``.
    Columns: lower layer lumen -> mid (wall, 40); upper layer mid -> tissue face (band, 41,
    where the face's mean gap is at least ``la_fuse_m`` and it is LA; wall otherwise).
    """
    if not len(patch["faces"]):
        return (
            lumen,
            None,
            {"components": 0, "patch_vertices": 0, "upper_wall_faces": 0, "upper_band_faces": 0},
        )
    o = {**COLUMN, **(options or {})}
    vertices, uw, triangles, source, report = retriangulate_lumen(lumen, patch)
    old = np.full(len(lumen.vertices), -1)
    kept = source >= 0
    old[source[kept]] = np.flatnonzero(kept)
    for name in ("inlet", "outlet"):
        ring = getattr(lumen, name)
        if (old[ring] < 0).any():
            raise ValueError(f"Patch splice removed {name} ring vertices")
    local = lumen.to_local(vertices)
    spliced = Lumen(
        local,
        vertices,
        triangles,
        uw[:, 1],
        old[lumen.inlet],
        old[lumen.outlet],
        int((source[kept] < lumen.contact_root).sum()),
        lumen.stj_height,
        lumen.centreline,
        lumen.rotation,
        lumen.translation,
        None,  # the STJ row is partly re-triangulated; (u, w) is carried in ``uw``
        uw,
    )
    patch_vertex = np.where(~kept, -1 - source, -1)  # lumen' vertex -> patch node index
    pv = np.flatnonzero(patch_vertex >= 0)
    tissue = patch["nodes"][patch_vertex[pv]]
    bottom = vertices[pv]
    target = patch["points"][patch_vertex[pv]]
    gap = np.linalg.norm(target - bottom, axis=1)
    height = np.minimum(np.clip(gap - o["band_gap_m"], o["wall_min_m"], o["wall_m"]), 0.5 * gap)
    direction = (target - bottom) / gap[:, None]
    mid = bottom + height[:, None] * direction
    # patch triangles of the spliced lumen and their tissue faces (same vertex order)
    lookup = np.full(len(vertices), -1)
    lookup[pv] = np.arange(len(pv))
    is_patch_tri = (patch_vertex[triangles] >= 0).all(1)
    tri_patch = triangles[is_patch_tri]
    top = tissue[lookup[tri_patch]]
    key = {tuple(sorted(f)): k for k, f in enumerate(patch["faces"].tolist())}
    face_index = np.array([key.get(tuple(sorted(f)), -1) for f in top.tolist()])
    if (face_index < 0).any():
        raise ValueError("Spliced patch triangle without its tissue face")
    group = patch["group"][face_index]
    face_gap = gap[lookup[tri_patch]].mean(1)
    upper_band = (group == "LA") & (face_gap >= o["la_fuse_m"]) & band
    report = {
        **report,
        "patch_vertices": len(pv),
        "column_gap_mm": [
            float(gap.min() * 1e3),
            float(np.median(gap) * 1e3),
            float(gap.max() * 1e3),
        ],
        "wall_height_mm": [
            float(height.min() * 1e3),
            float(np.median(height) * 1e3),
            float(height.max() * 1e3),
        ],
        "upper_band_faces": int(upper_band.sum()),
        "upper_wall_faces": int((~upper_band).sum()),
    }
    columns = {
        "vertices": pv,
        "tissue_nodes": tissue,
        "mid": mid,
        "gap": gap,
        "height": height,
        "triangles": np.flatnonzero(is_patch_tri),
        "top_faces": top,
        "upper_band": upper_band,
        "group": group,
    }
    return spliced, columns, report


def _fix_flat_caps(nodes, plc, tets, labels, n_t, nv, max_dihedral_deg=5.0):
    """Remove flat filler caps sitting on two lumen or two outer-wall triangles.

    A cap on two lumen triangles is dropped (the blood boundary takes its other two faces,
    same four vertices). A cap on two prism tops (free outer wall E) is dropped and the two
    prisms take the cap's other diagonal (their lumen triangles flip with them), so the
    filler stays conforming. Returns prism tets and labels, filler tets and labels, report.
    """
    from cardioforger.diagnostics.mesh_quality import tet_quality

    prisms = plc["prisms"].copy()
    row_labels = plc["prism_row_labels"]
    lower = plc["lower_prisms"]
    md = tet_quality(nodes[tets])["min_dihedral_deg"]
    is_lumen = (tets >= n_t) & (tets < n_t + nv)
    e_to_l = {}
    for row in prisms[:lower]:
        for k in range(3):
            e_to_l[int(row[3 + k])] = int(row[k])
    # column mids carry an upper layer: never re-diagonalise those prisms
    upper_nodes = set(prisms[lower:, :3].ravel().tolist())
    is_e = np.vectorize(lambda v: v in e_to_l and v not in upper_nodes)(tets)
    top_key = {}
    for r in range(lower):
        top_key[tuple(sorted(prisms[r, 3:].tolist()))] = r
    faces = [(1, 2, 3), (0, 3, 2), (0, 1, 3), (0, 2, 1)]
    drop = np.zeros(len(tets), bool)
    report = {"lumen_caps": 0, "outer_caps": 0, "skipped": 0}
    used_rows = set()
    all_tets = np.vstack([split_prisms(prisms, nodes), tets])
    all_faces, _ = _tet_faces(all_tets)
    count = {}
    for key in _keys(all_faces, len(nodes)).tolist():
        count[key] = count.get(key, 0) + 1
    for i in np.flatnonzero(md < max_dihedral_deg):
        t = tets[i]
        shared = sum(count[k] == 2 for k in _keys(t[[list(f) for f in faces]], len(nodes)).tolist())
        if is_lumen[i].all() and shared == 2:
            drop[i] = True
            report["lumen_caps"] += 1
            continue
        if not is_e[i].all():
            continue
        rows = [top_key.get(tuple(sorted(t[list(f)].tolist()))) for f in faces]
        hit = [(k, r) for k, r in enumerate(rows) if r is not None]
        if len(hit) != 2 or {hit[0][1], hit[1][1]} & used_rows:
            report["skipped"] += 1
            continue
        other = [faces[k] for k in range(4) if rows[k] is None]
        new_rows = []
        for f in other:
            top = t[list(f)]
            new_rows.append(np.r_[[e_to_l[int(v)] for v in top], top])
        trial = split_prisms(np.array(new_rows), nodes)
        if (_signed(nodes, trial) <= 0).any() or (
            tet_quality(nodes[trial])["min_dihedral_deg"] < max_dihedral_deg
        ).any():
            report["skipped"] += 1
            continue
        (_, r1), (_, r2) = hit
        prisms[r1], prisms[r2] = new_rows
        used_rows |= {r1, r2}
        drop[i] = True
        report["outer_caps"] += 1
    prism_tets = split_prisms(prisms, nodes)
    return prism_tets, np.repeat(row_labels, 3), tets[~drop], labels[~drop], report


def collapse_slivers(
    points, cells, movable, *, threshold_deg=5.0, target_deg=10.0, max_move_m=1.2e-3, rounds=6
):
    """Edge collapses that remove slivers of thin fused gaps (lumen or outer wall on tissue).

    A sliver (minimum dihedral below ``threshold_deg``) loses one edge u -> w where ``u`` is
    ``movable`` (a new lumen, outer-wall or Steiner node: only new cells contain it) and
    ``w`` any node within ``max_move_m``; u's cells are re-pointed to w and the cells on the
    edge vanish. A collapse needs the link condition (common neighbors of u and w are
    exactly the opposite nodes of the edge's cells), every changed cell positive and its
    worst dihedral at least ``min(target_deg, before + 2)``. Returns cells, a keep mask over
    the input cells (dropped cells False), the merged node map and a report.
    """
    from cardioforger.diagnostics.mesh_quality import tet_quality

    cells = np.asarray(cells).copy()
    alive = np.ones(len(cells), bool)
    merged = {}
    node_cells = {}
    for c, tet in enumerate(cells.tolist()):
        for v in tet:
            node_cells.setdefault(v, set()).add(c)

    def dihedral(tets):
        return tet_quality(points[np.asarray(tets).reshape(-1, 4)])["min_dihedral_deg"]

    def neighbours(v):
        out = set()
        for c in node_cells.get(v, ()):
            out.update(cells[c].tolist())
        out.discard(v)
        return out

    report = {"collapses": 0, "rejected": 0, "moved_mm_max": 0.0}
    for _ in range(rounds):
        idx = np.flatnonzero(alive)
        md = dihedral(cells[idx])
        bad = idx[np.argsort(md, kind="stable")][np.sort(md) < threshold_deg]
        done = 0
        for c in bad.tolist():
            if not alive[c]:
                continue
            if dihedral(cells[c])[0] >= threshold_deg:
                continue
            tet = cells[c].tolist()
            options = []
            for u in tet:
                if not movable[u]:
                    continue
                for w in tet:
                    if w != u:
                        d = float(np.linalg.norm(points[u] - points[w]))
                        if d <= max_move_m:
                            options.append((d, u, w))
            accepted = False
            for d, u, w in sorted(options):
                edge_cells = node_cells[u] & node_cells.get(w, set())
                opposite = set()
                for e in edge_cells:
                    opposite.update(cells[e].tolist())
                opposite -= {u, w}
                if (neighbours(u) & neighbours(w)) != opposite:
                    continue
                changed = sorted(node_cells[u] - edge_cells)
                new = cells[changed].copy()
                new[new == u] = w
                before = dihedral(cells[sorted(node_cells[u] | node_cells.get(w, set()))]).min()
                if len(changed):
                    vol = _signed(points, new)
                    if (vol <= 0).any():
                        continue
                    after = dihedral(new).min()
                    if after < min(target_deg, before + 2.0):
                        continue
                for e in edge_cells:
                    alive[e] = False
                    for v in cells[e].tolist():
                        node_cells[v].discard(e)
                for k, e in enumerate(changed):
                    cells[e] = new[k]
                    node_cells[w].add(e)
                node_cells[u] = set()
                merged[u] = w
                report["moved_mm_max"] = max(report["moved_mm_max"], d * 1e3)
                done += 1
                accepted = True
                break
            if not accepted:
                report["rejected"] += 1
        report["collapses"] += done
        if not done:
            break
    # resolve chains u -> w -> z
    for u in list(merged):
        w = merged[u]
        while w in merged:
            w = merged[w]
        merged[u] = w
    md = dihedral(cells[alive])
    report.update(
        {
            "after_lt_10deg": int((md < 10).sum()),
            "after_lt_5deg": int((md < 5).sum()),
            "after_lt_1deg": int((md < 1).sum()),
            "after_min_deg": float(md.min()),
        }
    )
    return cells, alive, merged, report


# --------------------------------------------------------------------------- driver
ROOT_LUMEN_SURFACE, OUTLET_PORT_SURFACE = 175, 176
FIXED_MARKER = 7
ELASTIC_INCREMENTS = 10
COLLAPSE = {"threshold_deg": 10.0, "target_deg": 12.0, "max_move_m": 1.6e-3, "rounds": 12}


def build_root_wall(out, lumen, *, keep_nodes, options=None, vessel=None, keep_cells=(), log=print):
    """Root wall, apposition band, ascending segment and surround refill on a hollowed mesh.

    ``out``: the hollowed mesh (``root_continuity.hollow_and_close``; states, cells,
    labels, triangles, surface ids, markers, bases); ``lumen``: :func:`build_lumen` on
    its inflated state; ``keep_nodes``: valve attachment nodes (hollowed numbering).
    Steps: cut the surround along the tube, drop ring cells inside the lumen, select the
    fusion patches and splice them into the lumen, wall zones, fill (prism layer, fusion
    columns, TetGen joint/band/refill), sliver collapse. Returns the new inflated mesh
    (``x``, ``cells``, ``labels``), its provenance (``cell_source`` into ``out`` cells or
    -1, ``node_source`` into ``out`` nodes or -1), the spliced lumen, the lumen vertex
    -> node map and a report. Other node states and surfaces: :func:`complete_root_wall`.
    """
    from cardioforger.core.root_continuity import inside_cells

    vs = VESSELS["aortic"] if vessel is None else vessel
    o = {**WALL, **vs.get("wall", {}), **(options or {})}
    x = out["states"]["inflated"]
    cells, labels = out["cells"], out["labels"]
    cut, samples = cut_surround(x, cells, labels, lumen, options=o)
    intrusions = lumen_intrusions(
        x, cells, labels, lumen, keep_nodes=keep_nodes, vessel=vs, keep_cells=keep_cells
    )
    if vs.get("passage_from_root"):
        through = intrusions & np.isin(labels, vs["groups"]["surround"])
        cut, intrusions = cut | through, intrusions & ~through
    kept = ~cut & ~intrusions
    cells2, labels2 = cells[kept], labels[kept]
    w_max = lumen.stj_height + lumen.centreline.length - 3e-3
    patch, patch_report = select_patches(
        x, cells2, labels2, lumen, w_max=w_max, options=vs.get("patch"), vessel=vs
    )
    log({"patches": patch_report})
    spliced, columns, splice_report = splice_lumen(lumen, patch, band=vs["band"])
    log({"splice": {k: v for k, v in splice_report.items() if not k.startswith("patch_")}})
    normals = spliced.normals
    probe = np.vstack([spliced.vertices + f * 1e-3 * normals for f in (1.5, 3.0)])
    inside = inside_cells(probe, x, cells[cut]).reshape(2, -1).any(0)
    passage_low = (
        spliced.vertices_local[spliced.inlet, 2].min()
        if vs.get("passage_from_root")
        else spliced.stj_height
    )
    passage = (
        inside
        & (spliced.height > passage_low)
        & (spliced.height < spliced.stj_height + spliced.centreline.length - 3e-3)
    )
    zones = wall_zones(spliced, x, cells2, labels2, passage=passage, options=o, vessel=vs)
    fill = fill_wall(
        x,
        cells2,
        labels2,
        spliced,
        zones,
        options=o,
        columns=columns,
        cut_cells=cells[cut],
        cut_labels=labels[cut],
        orifice=out["triangles"][out["surface_ids"] == vs["orifice_surface"]],
        cavity_faces=(
            out["triangles"][np.isin(out["surface_ids"], vs["blood_cavities"])]
            if vs.get("blood_cavities")
            else None
        ),
        log=log,
    )
    points = np.vstack([x, fill["positions"]])
    all_cells = np.vstack([cells2, fill["cells"]])
    all_labels = np.r_[labels2, fill["labels"]]
    source = np.r_[np.flatnonzero(kept), np.full(len(fill["cells"]), -1)]
    movable = np.zeros(len(points), bool)
    movable[len(x) :] = True
    lumen_nodes = fill["lumen_global"]
    for ring in (spliced.inlet, spliced.outlet):
        if (lumen_nodes[ring] < 0).any():
            raise ValueError("Lumen inlet or outlet ring vertex is not in the wall mesh")
        movable[lumen_nodes[ring]] = False
    collapsed, alive, merged, collapse_report = collapse_slivers(
        points, all_cells, movable, **COLLAPSE
    )
    log({"collapse": collapse_report})
    collapsed, all_labels, source = collapsed[alive], all_labels[alive], source[alive]
    manifold_report = {"pinched_boundary_edges": len(_nonmanifold_edges(collapsed, len(points)))}
    log({"pinches": manifold_report})
    # compact: nodes of removed cells only (surround cut, ring intrusions) go
    used = np.unique(collapsed)
    keep_node = np.zeros(len(points), bool)
    keep_node[used] = True
    if not keep_node[np.asarray(keep_nodes)].all():
        raise ValueError("Root wall construction orphaned a valve attachment node")
    remap = np.full(len(points), -1)
    remap[keep_node] = np.arange(keep_node.sum())
    for u, w in merged.items():
        remap[u] = remap[w]
    # a lumen vertex merged into another node no longer sits on the lumen: drop it
    merged_ids = np.fromiter(merged, dtype=np.int64, count=len(merged))
    lumen_nodes = np.where(np.isin(lumen_nodes, merged_ids), -1, lumen_nodes)
    lumen_nodes = np.where(lumen_nodes >= 0, remap[np.maximum(lumen_nodes, 0)], -1)
    report = {
        "surround_cut_cells": int(cut.sum()),
        "surround_cut_samples": samples,
        "lumen_intrusion_cells": int(intrusions.sum()),
        "patches": patch_report,
        "splice": splice_report,
        "zones": {
            "lumen_vertices": len(spliced.vertices),
            "fused_by_reason": {
                r: int(((zones["reason"] == r) & zones["fused"]).sum())
                for r in vs["groups"]
                if r != "surround"
            },
            "column_vertices": 0 if columns is None else len(columns["vertices"]),
            "band_vertices": int(zones["band"].sum()),
            "passage_vertices": int(zones["passage"].sum()),
            "min_clearance_mm": {g: float(c.min() * 1e3) for g, c in zones["clearance"].items()},
        },
        "fill": fill["report"],
        "collapse": {**collapse_report, "merged_nodes": len(merged)},
        "pinches": manifold_report,
    }
    wall = {
        "x": points[keep_node],
        "cells": remap[collapsed],
        "labels": all_labels,
        "cell_source": source,
        "node_source": np.r_[np.arange(len(x)), np.full(len(points) - len(x), -1)][keep_node],
        "lumen": spliced,
        "lumen_nodes": lumen_nodes,
        "zones": zones,
        "columns": columns,
        "cut": cut,
        "intrusions": intrusions,
        "report": report,
    }
    wall, repair = repair_root_lumen(out, wall, vessel=vs)
    report["lumen_repair"] = repair
    log({"lumen_repair": repair})
    return wall


def boundary_face_pairs(points, faces):
    """Adjacent pairs of boundary faces (outward from the tissue) across their edges.

    Two faces on a manifold edge pair up. Around a pinched edge (more than two boundary
    faces) faces are ordered by angle about the edge and paired across the empty sectors
    only, so a surface flood never jumps from one side of a pinch to the other.
    """
    n = len(points)
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    third = np.concatenate([faces[:, 2], faces[:, 0], faces[:, 1]])
    owner = np.tile(np.arange(len(faces)), 3)
    key = np.sort(e, 1)
    key = key[:, 0] * n + key[:, 1]
    order = np.argsort(key, kind="stable")
    k = key[order]
    starts = np.flatnonzero(np.r_[True, k[1:] != k[:-1]])
    counts = np.diff(np.r_[starts, len(k)])
    pairs = []
    two = starts[counts == 2]
    pairs.append(np.c_[owner[order[two]], owner[order[two + 1]]])
    normal = np.cross(
        points[faces[:, 1]] - points[faces[:, 0]], points[faces[:, 2]] - points[faces[:, 0]]
    )
    for start, count in zip(starts[counts > 2].tolist(), counts[counts > 2].tolist(), strict=True):
        rows = order[start : start + count]
        a, b = np.sort(e[rows[0]])
        axis = points[b] - points[a]
        axis /= np.linalg.norm(axis)
        r = points[third[rows]] - points[a]
        r -= (r @ axis)[:, None] * axis
        r /= np.linalg.norm(r, axis=1, keepdims=True)
        ref = r[0]
        theta = np.arctan2(np.cross(ref, r) @ axis, r @ ref)
        sort = np.argsort(theta, kind="stable")
        rows, r = rows[sort], r[sort]
        tangent = np.cross(axis, r)
        forward = np.einsum("ij,ij->i", normal[owner[rows]], tangent) > 0
        pairs.extend(
            np.array([[owner[rows[i]], owner[rows[(i + 1) % count]]]])
            for i in np.flatnonzero(forward)
        )
    return np.vstack(pairs), key, owner


def _surface_component(points, faces, member, seeds, barrier_edges):
    """Member faces reachable from ``seeds`` across non-barrier edges (pinch-aware)."""
    from scipy import sparse as _sparse
    from scipy.sparse.csgraph import connected_components

    n = len(points)
    pairs, _, _ = boundary_face_pairs(points, faces)
    shared = []
    for p, q in pairs.tolist():
        shared.append((p, q))
    pairs = np.array(shared, dtype=np.int64).reshape(-1, 2)

    # the edge each pair crosses
    def edge_key(p, q):
        common = np.sort(np.intersect1d(faces[p], faces[q]))
        return common[0] * n + common[-1] if len(common) == 2 else -1

    barrier = np.sort(np.asarray(barrier_edges), 1)
    blocked_keys = set((barrier[:, 0] * n + barrier[:, 1]).tolist())
    ok = np.array(
        [member[p] and member[q] and edge_key(p, q) not in blocked_keys for p, q in pairs.tolist()],
        bool,
    )
    pairs = pairs[ok]
    graph = _sparse.coo_matrix(
        (np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(faces),) * 2
    )
    _, comp = connected_components(graph, directed=False)
    return member & np.isin(comp, np.unique(comp[seeds & member]))


def _loop_edges(loop):
    loop = np.asarray(loop)
    return np.c_[loop, np.roll(loop, -1)]


def complete_root_wall(
    out, wall, root_local, root_world, *, vessel=None, untangle_out_nodes=(), log=print
):
    """All node states, surfaces, markers and bases of the mesh from :func:`build_root_wall`.

    Lumen nodes follow the contact root's rigid registration in each state; the other new
    nodes take the inverse-distance displacement of the nearest kept and lumen nodes; new
    cells that would invert in a state are untangled by smoothing their new nodes. Source
    surfaces are carried (triangles that stopped being boundary faces, e.g. epicardial
    contact faces now fused under the wall, are dropped); the root lumen (175) is the
    boundary component between the aortic orifice rim and the port ring; the port (176)
    is a disk on the end ring; refill faces on the former surround contact face become
    contact slave faces (161); refill nodes on the former fixed surround boundary and the
    end ring nodes are fixed (marker 7). Returns the mesh dict and a report.
    """
    from cardioforger.core.root_continuity import (
        CAVITY_SURFACES,
        ORIFICE_SURFACE_IDS,
        boundary_faces,
        face_owners,
        signed_volumes,
    )

    vs = VESSELS["aortic"] if vessel is None else vessel
    x = wall["x"]
    n = len(x)
    node_source = wall["node_source"]
    bridges = 0
    if vs.get("drop_inverting_bridges"):
        # a new cell spanning four existing nodes cannot be untangled (its nodes keep their
        # source states): drop it where it inverts in another node state
        kept_nodes = node_source >= 0
        bridge = (wall["cell_source"] < 0) & kept_nodes[wall["cells"]].all(1)
        drop = np.zeros(len(wall["cells"]), bool)
        for name in root_world:
            if name == "inflated":
                continue
            y = x.copy()
            y[kept_nodes] = out["states"][name][node_source[kept_nodes]]
            drop |= bridge & (signed_volumes(y, wall["cells"]) <= 0)
        bridges = int(drop.sum())
        if bridges:
            wall = {
                **wall,
                "cells": wall["cells"][~drop],
                "labels": wall["labels"][~drop],
                "cell_source": wall["cell_source"][~drop],
            }
    old_to_new = np.full(len(out["states"]["inflated"]), -1)
    old_to_new[node_source[node_source >= 0]] = np.flatnonzero(node_source >= 0)
    lumen, lumen_nodes = wall["lumen"], wall["lumen_nodes"]
    present = np.flatnonzero(lumen_nodes >= 0)
    fresh_lumen = np.zeros(n, bool)
    fresh_lumen[lumen_nodes[present][node_source[lumen_nodes[present]] < 0]] = True
    lumen_vertex = np.full(n, -1)
    lumen_vertex[lumen_nodes[present]] = present
    cells, labels = wall["cells"], wall["labels"]
    new_cells = wall["cell_source"] < 0
    states, report = {}, {"states": {}, "dropped_inverting_bridge_cells": bridges}
    from cardioforger.core.septum import _elastic_increment

    kept = node_source >= 0
    free_ids = np.flatnonzero(~kept)
    for name in root_world:
        y = x.copy()
        if name != "inflated":
            y[kept] = out["states"][name][node_source[kept]]
            target = y.copy()
            y = x.copy()
            increments = vs.get("elastic_increments", ELASTIC_INCREMENTS)
            step = np.where(kept[:, None], (target - x) / increments, 0.0)
            for _ in range(increments):
                y = y + _elastic_increment(y, cells, ~kept, step)
            y[kept] = target[kept]
        reference = signed_volumes(x, cells)
        protect = np.ones(n, bool)
        protect[free_ids] = False
        if name != "inflated" and len(untangle_out_nodes):
            # kept nodes already moved in the fused sector may also be untangled here
            protect[np.flatnonzero(np.isin(node_source, untangle_out_nodes))] = False
        before = int((signed_volumes(y, cells) <= 0).sum())
        if before:
            y, untangled = untangle(
                y, cells, reference, protect=protect, rounds=200, min_ratio=0.05
            )
        else:
            untangled = None
        inverted = int((signed_volumes(y, cells) <= 0).sum())
        report["states"][name] = {
            "new_nodes": (
                "incremental linear-elastic extension of the kept nodes' motion "
                "from the design state"
            ),
            "inverted_before_untangle": before,
            "untangle": untangled,
            "inverted": inverted,
        }
        if inverted:
            log({"inverted": report["states"][name]})
            bad = np.flatnonzero(signed_volumes(y, cells) <= 0)
            raise ValueError(
                f"Root wall cells invert in the {name} state: cells {bad.tolist()} labels "
                f"{labels[bad].tolist()} new {new_cells[bad].tolist()} kept nodes "
                f"{kept[cells[bad]].tolist()} at "
                f"{np.round(x[cells[bad]].mean(1) * 1e3, 1).tolist()}"
            )
        states[name] = y
    if not np.array_equal(states["inflated"], x):
        delta = np.abs(states["inflated"] - x).max()
        if delta > 1e-9:
            raise ValueError(f"Inflated state must be the design state (moved {delta})")
        states["inflated"] = x
    # surfaces
    tri = out["triangles"]
    sid = out["surface_ids"]
    mapped = old_to_new[tri]
    alive = (mapped >= 0).all(1)
    tri, sid = mapped[alive], sid[alive]
    faces, owner = boundary_faces(cells)
    n_keys = lambda f: (np.sort(f, 1)[:, 0] * n + np.sort(f, 1)[:, 1]) * n + np.sort(f, 1)[:, 2]  # noqa: E731
    boundary = np.isin(n_keys(tri), n_keys(faces))
    disks = np.isin(sid, list(ORIFICE_SURFACE_IDS.values()))
    cavity = np.isin(sid, list(CAVITY_SURFACES.values()))
    owners = face_owners(cells, tri)
    closure = cavity & (owners == -1)  # orifice disks inside the cavity lists
    if not (boundary | closure | disks)[cavity].all():
        bad = cavity & ~(boundary | closure | disks)
        allf = np.sort(cells[:, [[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]]].reshape(-1, 3), 1)
        keyf = (allf[:, 0] * n + allf[:, 1]) * n + allf[:, 2]
        both = [
            [(int(labels[i // 4]), bool(new_cells[i // 4])) for i in np.flatnonzero(keyf == k)]
            for k in n_keys(tri[bad])[:6]
        ]
        log({"covered_cavity_faces_cells": both})
        raise ValueError(
            "A cavity triangle stopped being a boundary face: surfaces "
            f"{sid[bad].tolist()} owners {labels[owners[bad]].tolist()} at "
            f"{np.round(x[tri[bad]].mean(1) * 1e3, 1).tolist()[:10]}"
        )
    dropped = ~boundary & ~disks & ~cavity & ~np.isin(sid, vs.get("keep_surfaces", ()))
    report["dropped_surface_triangles"] = {
        int(s): int((dropped & (sid == s)).sum()) for s in np.unique(sid[dropped])
    }
    tri, sid = tri[~dropped], sid[~dropped]
    # root lumen: boundary component from the lumen faces, cut at the orifice rim and port
    capture = capture_root_lumen(x, faces, owner, labels, tri, sid, lumen_nodes, lumen, vs)
    free, free_owner, component = capture["free"], owner[capture["free"]], capture["component"]
    root_faces, port, planarity = capture["root_faces"], capture["port"], capture["planarity"]
    closed, open_edges = capture["closed"], capture["open_edges"]
    report["root_lumen"] = {
        "faces": len(root_faces),
        "owners": {
            int(m): int((labels[free_owner[component]] == m).sum())
            for m in np.unique(labels[free_owner[component]])
        },
        "closed_with_orifice_and_port": not len(open_edges),
        "open_edges": len(open_edges),
        "nonmanifold_edges": capture["nonmanifold_edges"],
        "flood": capture["flood"],
        "port_triangles": len(port),
        "port_planarity_mm": planarity * 1e3,
    }
    if len(open_edges):
        raise ValueError(
            f"Root lumen is not closed by the aortic orifice and the port: {len(open_edges)} edges"
        )
    vol = (
        np.einsum("ij,ij->i", x[closed[:, 0]], np.cross(x[closed[:, 1]], x[closed[:, 2]])).sum() / 6
    )
    if vol <= 0:
        root_faces, port = root_faces[:, ::-1], port[:, ::-1]
        vol = -vol
    report["root_lumen"]["volume_ml_with_orifice_and_port"] = float(vol * 1e6)
    # refill faces: contact slave where they replace former surround contact faces
    refill_face = free & np.isin(labels[owner], (60, 61)) & (wall["cell_source"][owner] < 0)
    old_161 = out["triangles"][out["surface_ids"] == 161]
    gone_161 = old_161[
        (old_to_new[old_161] < 0).any(1)
        | ~np.isin(n_keys(np.maximum(old_to_new[old_161], 0)), n_keys(faces))
    ]
    contact = np.zeros(len(faces), bool)
    if len(gone_161) and refill_face.any():
        centre = x[faces[refill_face]].mean(1)
        old_x = out["states"]["inflated"]
        d, _ = cKDTree(old_x[gone_161].mean(1)).query(centre)
        near_plane = d < 3e-3
        contact[np.flatnonzero(refill_face)[near_plane]] = True
    report["refill_contact_slave_faces"] = int(contact.sum())
    tri = np.vstack([tri, faces[contact], root_faces, port])
    sid = np.r_[
        sid,
        np.full(int(contact.sum()), 161),
        np.full(len(root_faces), vs["lumen_surface"]),
        np.full(len(port), vs["port_surface"]),
    ]
    # markers: kept nodes keep theirs; refill nodes on the former fixed boundary, end ring
    markers = np.zeros(n, int)
    markers[node_source >= 0] = out["markers"][node_source[node_source >= 0]]
    fixed_old = np.flatnonzero(out["markers"] == FIXED_MARKER)
    refill_nodes = np.unique(cells[np.isin(labels, (60, 61)) & new_cells])
    refill_nodes = refill_nodes[node_source[refill_nodes] < 0]
    if len(refill_nodes):
        d, _ = cKDTree(out["states"]["inflated"][fixed_old]).query(x[refill_nodes])
        bf_nodes = np.unique(faces[free])
        on_fixed = (d < 1.5e-3) & np.isin(refill_nodes, bf_nodes)
        markers[refill_nodes[on_fixed]] = FIXED_MARKER
        report["refill_fixed_nodes"] = int(on_fixed.sum())
    outlet = lumen_nodes[lumen.outlet]
    end_ring = np.unique(faces[np.isin(faces, outlet).any(1) & (wall["cell_source"][owner] < 0)])
    cl = lumen.centreline
    p_end, t_end, _, _ = cl.frame(cl.length)
    s_local = (lumen.to_local(x[end_ring]) - p_end[0]) @ t_end[0]
    end_nodes = end_ring[np.abs(s_local) < 0.2e-3]
    markers[end_nodes] = FIXED_MARKER
    report["end_ring_fixed_nodes"] = len(end_nodes)
    bases = np.zeros((len(cells), 3, 3))
    source = wall["cell_source"]
    bases[source >= 0] = out["bases"][source[source >= 0]]
    bases[source < 0] = np.eye(3)
    return {
        "states": states,
        "cells": cells,
        "labels": labels,
        "bases": bases,
        "triangles": tri,
        "surface_ids": sid,
        "markers": markers,
        "node_map": old_to_new,
        "cell_map": source,
    }, report


def _lumen_neighbourhood(faces, nodes, n):
    """Faces with a node in ``nodes`` plus faces whose three edges each border such a face
    (a face whose corners were all merged away inside the lumen). Topological only."""
    on = np.zeros(n, bool)
    on[nodes] = True
    touch = on[faces].any(1)
    e = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), 1)
    key = e[:, 0] * n + e[:, 1]
    bordered = np.isin(key, key[np.tile(touch, 3)]).reshape(3, -1).all(0)
    return touch | bordered


def capture_root_lumen(x, faces, owner, labels, tri, sid, lumen_nodes, lumen, vessel):
    """Root lumen surface of a wall mesh and its closure by the orifice disk and the port.

    ``faces``/``owner``: outward boundary faces of the cells; ``tri``/``sid``: the carried
    surfaces (wall node ids). The lumen is the pinch-aware surface component of the free
    boundary faces (not in a carried surface) reached from the lumen faces of the wall
    (all corners lumen vertices, owner 40/41) without crossing the orifice rim or the port
    ring. When that surface does not close, the flood is repeated inside the lumen
    neighborhood only (faces touching a lumen vertex or a rim node,
    :func:`_lumen_neighbourhood`): a defect at the rim (a tissue face exposed between the
    wall and the disk) then shows up as a few open edges at the defect instead of a flood
    over the whole heart surface, which :func:`repair_root_lumen` can act on. Returns the
    free mask, the component (over the free faces), the blood-outward root faces, the port,
    the closed surface, its open (directed) edges, the number of its edges shared by more
    than two faces and which flood was used.
    """
    from cardioforger.core.root_continuity import triangulate_loop

    n = len(x)
    present = np.flatnonzero(lumen_nodes >= 0)
    lumen_vertex = np.full(n, -1)
    lumen_vertex[lumen_nodes[present]] = present
    n_keys = lambda f: (np.sort(f, 1)[:, 0] * n + np.sort(f, 1)[:, 1]) * n + np.sort(f, 1)[:, 2]  # noqa: E731
    free = ~np.isin(n_keys(faces), n_keys(tri))
    free_faces, free_owner = faces[free], owner[free]
    is_lumen = (lumen_vertex[free_faces] >= 0).all(1) & np.isin(labels[free_owner], (40, 41))
    aortic = tri[sid == vessel["orifice_surface"]]
    rim = _boundary_edge_list(aortic)
    outlet = lumen_nodes[lumen.outlet]
    seeds = np.zeros(len(faces), bool)
    seeds[np.flatnonzero(free)[is_lumen]] = True
    barrier = np.vstack([rim, _loop_edges(outlet)])
    port0, _, planarity = triangulate_loop(x, outlet)
    member = free
    for flood in ("free boundary", "lumen neighbourhood"):  # noqa: B007 (reported)
        component = _surface_component(x, faces, member, seeds, barrier)[free]
        root_faces = free_faces[component][:, ::-1]  # blood-outward (cavity convention)
        closed = np.vstack([root_faces, aortic[:, ::-1], port0])
        port = _orient_like(closed, port0, len(root_faces) + len(aortic))
        closed = np.vstack([root_faces, aortic[:, ::-1], port])
        open_edges = _boundary_edge_list(closed)
        if not len(open_edges):
            break
        member = free & _lumen_neighbourhood(faces, np.r_[lumen_nodes[present], rim.ravel()], n)
    edges = np.sort(np.concatenate([closed[:, [0, 1]], closed[:, [1, 2]], closed[:, [2, 0]]]), 1)
    _, count = np.unique(edges[:, 0] * n + edges[:, 1], return_counts=True)
    return {
        "free": free,
        "component": component,
        "root_faces": root_faces,
        "port": port,
        "planarity": planarity,
        "closed": closed,
        "open_edges": open_edges,
        "nonmanifold_edges": int((count > 2).sum()),
        "flood": flood,
    }


def _drop_wall_cells(wall, drop):
    """``wall`` without the cells ``drop`` and the nodes only they used (renumbered)."""
    keep = ~drop
    cells = wall["cells"][keep]
    used = np.zeros(len(wall["x"]), bool)
    used[cells.ravel()] = True
    remap = np.full(len(used), -1)
    remap[used] = np.arange(int(used.sum()))
    lumen_nodes = wall["lumen_nodes"]
    alive = lumen_nodes >= 0
    lumen_nodes = np.where(alive, remap[np.where(alive, lumen_nodes, 0)], -1)
    return {
        **wall,
        "x": wall["x"][used],
        "cells": remap[cells],
        "labels": wall["labels"][keep],
        "cell_source": wall["cell_source"][keep],
        "node_source": wall["node_source"][used],
        "lumen_nodes": lumen_nodes,
    }


def repair_root_lumen(out, wall, *, vessel=None, rounds=6):
    """Peel new wall cells that keep the root lumen from closing; a no-op when it closes.

    Sliver collapse can leave a new wall cell (40/41) sticking into the lumen with two or three
    exposed faces whose base folds over the neighboring lumen faces: the captured surface then has
    open (same-direction) edges around it. Which cells end up so depends on micrometre differences
    of the input. Per round, every such spike that owns two or more captured faces on an open edge
    is removed (never a cell whose removal would orphan an existing or lumen ring node) and the
    lumen is captured again. The closure check of :func:`complete_root_wall` is unchanged: if open
    edges remain, it still fails. Returns the wall and a report.
    """
    from cardioforger.core.root_continuity import boundary_faces

    vs = VESSELS["aortic"] if vessel is None else vessel
    report = {"open_edges_per_round": [], "peeled_cells": 0, "peeled_at_mm": [], "rounds": 0}
    lumen = wall["lumen"]
    for round_ in range(rounds + 1):
        x, cells, labels = wall["x"], wall["cells"], wall["labels"]
        n = len(x)
        node_source = wall["node_source"]
        old_to_new = np.full(len(out["states"]["inflated"]), -1)
        old_to_new[node_source[node_source >= 0]] = np.flatnonzero(node_source >= 0)
        mapped = old_to_new[out["triangles"]]
        alive = (mapped >= 0).all(1)
        tri, sid = mapped[alive], out["surface_ids"][alive]
        faces, owner = boundary_faces(cells)
        capture = capture_root_lumen(
            x, faces, owner, labels, tri, sid, wall["lumen_nodes"], lumen, vs
        )
        open_edges = capture["open_edges"]
        report["open_edges_per_round"].append(len(open_edges))
        report["flood"] = capture["flood"]
        if not len(open_edges) or round_ == rounds:
            break
        captured = np.flatnonzero(capture["free"])[capture["component"]]
        bad = np.zeros(n, bool)
        bad[open_edges.ravel()] = True
        on_defect = captured[bad[faces[captured]].sum(1) >= 2]
        per_cell = np.bincount(owner[captured], minlength=len(cells))
        spikes = np.unique(owner[on_defect])
        spikes = spikes[
            (per_cell[spikes] >= 2)
            & (wall["cell_source"][spikes] < 0)
            & np.isin(labels[spikes], (40, 41))
        ]
        protected = np.zeros(n, bool)
        protected[node_source >= 0] = True
        rings = wall["lumen_nodes"][np.r_[lumen.inlet, lumen.outlet]]
        protected[rings[rings >= 0]] = True
        drop = np.zeros(len(cells), bool)
        drop[spikes] = True
        uses = np.bincount(cells[~drop].ravel(), minlength=n)
        orphan = (uses == 0) & protected
        if orphan.any():
            spikes = spikes[~orphan[cells[spikes]].any(1)]
            drop[:] = False
            drop[spikes] = True
        if not len(spikes):
            break
        report["peeled_cells"] += len(spikes)
        report["peeled_at_mm"] += np.round(x[cells[spikes]].mean(1) * 1e3, 2).tolist()
        report["rounds"] += 1
        wall = _drop_wall_cells(wall, drop)
    return wall, report


def _boundary_edge_list(triangles):
    edges = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
    directed = {tuple(e) for e in edges.tolist()}
    return np.array(
        [e for e in edges.tolist() if (e[1], e[0]) not in directed], dtype=np.int64
    ).reshape(-1, 2)


def _orient_like(surface, part, start):
    """Flip ``part`` (rows ``start``: of ``surface``) to match its neighbors' orientation."""
    rest = surface[:start]
    directed = set(
        map(tuple, np.concatenate([rest[:, [0, 1]], rest[:, [1, 2]], rest[:, [2, 0]]]).tolist())
    )
    edges = np.concatenate([part[:, [0, 1]], part[:, [1, 2]], part[:, [2, 0]]]).tolist()
    same = sum(tuple(e) in directed for e in edges)
    opposite = sum((e[1], e[0]) in directed for e in edges)
    return part[:, ::-1] if same > opposite else part


def _nonmanifold_edges(cells, n):
    from cardioforger.core.root_continuity import boundary_faces

    faces, _ = boundary_faces(cells)
    e = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), 1)
    key, count = np.unique(e[:, 0] * n + e[:, 1], return_counts=True)
    key = key[count > 2]
    return np.c_[key // n, key % n]


def repair_nonmanifold(points, cells, new, *, rounds=20):
    """Remove new cells at boundary edges shared by more than two boundary faces (pinches).

    Per non-manifold edge the smallest new cell on it goes; repeated until none is left.
    Returns the keep mask over ``cells`` and a report (edges left that only source cells
    touch are reported, not repaired).
    """
    from cardioforger.core.root_continuity import signed_volumes

    n = len(points)
    keep = np.ones(len(cells), bool)
    volume = np.abs(signed_volumes(points, cells))
    history = []
    for _ in range(rounds):
        edges = _nonmanifold_edges(cells[keep], n)
        history.append(len(edges))
        if not len(edges):
            break
        ids = np.flatnonzero(keep)
        sub = cells[ids]
        removed = 0
        for a, b in edges.tolist():
            on = ids[(sub == a).any(1) & (sub == b).any(1)]
            on = on[new[on] & keep[on]]
            if not len(on):
                continue
            keep[on[np.argmin(volume[on])]] = False
            removed += 1
        if not removed:
            break
    left = _nonmanifold_edges(cells[keep], n)
    return keep, {
        "nonmanifold_edges_per_round": history,
        "cells_removed": int((~keep).sum()),
        "left": len(left),
    }
