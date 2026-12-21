"""The heart side of the vessel tubes: attachment rings, atrial entry candidates, swept heart.

Arrays and a ``Placement`` only (native metres to chest millimetres); the case is read by the
caller. ``ring_end`` gives the moving ring of an artery (a port, or a material station of
the root lumen); ``AtrialSurface`` the endocardial surface of an atrium over the beat with smoothed
inward normals and the wall thickness; ``entry_patch`` the vertices a vein may enter through;
``entry_frames`` and ``entry_end`` the frame of a vertex that rides with the wall and the heart end
(position, direction inside a cone around the outward wall normal, radius) of a vein entering there.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from cardioforger.anatomy.vessel_tubes import HeartEnd

TAPER_RADII = 2.0
"""Length over which the ostium relaxes to the patient's calibre (the antral taper), in ostial
radii (a funnel of about 18 degrees half angle for a 3 mm vein at an 8.5 mm ostium)."""
NORMAL_SMOOTHING_PASSES = 3
CONE_DEG = 45.0
"""Half angle of the cone around the inward wall normal reversed inside which a vein may leave the
wall. The mouth of an oblique vein is oval, section over the cosine of the angle, but its opening
is measured across the vein's own axis (``audit-moving-anatomy``), so the obliquity is not a
defect; what it costs is the acute side, where the lumen runs along the atrial wall."""
WIDE_CONE_DEG = 60.0
"""Half angle where the oval mouth (semi-major axis ostial radius over the cosine of the angle,
plus the margin of the caller) still lies on free wall: not near another chamber, no ridge."""
POLAR_STEPS = (0.25, 0.5, 0.75, 1.0)
AZIMUTHS = 8


def linear_part(placement):
    """(rotation, scale) of the similarity native metres -> chest millimetres of a ``Placement``."""
    a = np.asarray(placement.matrix, np.float64)
    scale = float(np.cbrt(abs(np.linalg.det(a))))
    return placement.rotation @ (a / scale), scale


def to_chest(placement, positions_m):
    """Chest millimetres of native metres, any leading shape."""
    p = np.asarray(positions_m, np.float64)
    y = np.einsum("ij,...j->...i", np.asarray(placement.matrix, np.float64), p) + placement.offset
    y = np.einsum("ij,...j->...i", placement.rotation, y - placement.pivot)
    return y + placement.pivot + placement.translation  # ``Placement.forward``, without BLAS


def ring_end(centre_mm, axis, radius_mm, wall_mm, *, transition_mm, exempt_mm, neighbours=None):
    """``HeartEnd`` of an artery ring: per-frame center [F,3], unit axis [F,3] pointing away from
    the heart, lumen radius [F] and wall [F] (all chest millimetres). ``neighbours``: the name of
    the tube's field of neighbor points (``Fields.neighbours``): the tube is then checked against
    them over its whole length, with no exemption by length and no lowering to the patient's
    contact at the hand-over (the field itself carries what the native root touches at its ring)."""
    if neighbours is not None:
        return HeartEnd(
            centre_mm, axis, radius_mm, wall_mm, transition_mm, 0.0, "ring", neighbours, "none"
        )
    return HeartEnd(centre_mm, axis, radius_mm, wall_mm, transition_mm, exempt_mm, "ring")


def station_ring(
    positions_m,
    reference_m,
    lateral_nodes,
    proximal_m,
    distal_m,
    station_mm,
    *,
    scale,
    band_mm=1.0,
    stations_mm=None,
):
    """Moving ring of a root lumen at a material station.

    ``lateral_nodes`` are the node ids of the lumen's lateral surface; stations are measured in
    the reference positions along the proximal-to-distal axis (``proximal_m``, ``distal_m`` native
    metres). The ring is the lateral nodes within ``band_mm`` of the station. The axis per frame is
    the direction from the centroid of the nodes 4 to 9 mm behind the station to that of the nodes
    4 to 9 mm ahead (``scale`` converts native metres to millimetres of the chest). Returns the
    ring center [F,3], unit axis [F,3] and radius [F] in native metres and the ring node ids.
    ``stations_mm`` (one per lateral node, from ``stub_stations``) replaces the projection onto the
    chord, which is the station of a straight root only."""
    if stations_mm is None:
        ref = np.asarray(reference_m)[lateral_nodes]
        axis0 = np.asarray(distal_m) - np.asarray(proximal_m)
        axis0 = axis0 / np.linalg.norm(axis0)
        st = (ref - np.asarray(proximal_m)) @ axis0 * scale
    else:
        st = np.asarray(stations_mm, np.float64)
    ring = np.abs(st - station_mm) <= band_mm
    back = (st >= station_mm - 9.0) & (st <= station_mm - 4.0)
    fwd = (st >= station_mm + 4.0) & (st <= station_mm + 9.0)
    if ring.sum() < 6 or back.sum() < 6 or fwd.sum() < 6:
        raise ValueError(f"the root lumen has too few nodes around station {station_mm} mm")
    x = np.asarray(positions_m)[:, lateral_nodes]
    centre = x[:, ring].mean(1)
    axis = x[:, fwd].mean(1) - x[:, back].mean(1)
    axis = axis / np.linalg.norm(axis, axis=1, keepdims=True)
    rel = x[:, ring] - centre[:, None]
    perp = rel - (rel * axis[:, None]).sum(-1, keepdims=True) * axis[:, None]
    return centre, axis, np.linalg.norm(perp, axis=-1).mean(1), lateral_nodes[ring]


def plane_section(x, triangles, point, normal):
    """The closed section of a triangle surface by a plane, as a polygon: the loop nearest to
    ``point`` of the intersection of the surface (nodes ``x`` [N,3], ``triangles`` [T,3]) with the
    plane through ``point`` of unit ``normal``. Returns ``(centroid, area_radius, loop)``: the
    centroid of the polygon (the lumen section's center), the radius of the circle of its area and
    the loop's points [K,3] in order, or ``None`` where the plane meets no closed loop.

    The section of the lateral surface of a root is a robust measure of its lumen at a station: the
    nodes of a narrow band around the station are few, irregular, and their mean distance from an
    axis changes by a fifth of the radius from one band to the next, which the section's area does
    not."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    x = np.asarray(x, np.float64)
    tri = np.asarray(triangles)
    point = np.asarray(point, np.float64)
    normal = np.asarray(normal, np.float64)
    d = (x - point) @ normal
    pos = d[tri] > 0.0
    cut = pos.any(1) & ~pos.all(1)
    tri = tri[cut]
    pos = pos[cut]
    if not len(tri):
        return None
    # the two edges of a crossing triangle that change side, as sorted node pairs
    pairs = np.stack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]], axis=1)  # [T,3,2]
    flips = pos[:, [0, 1, 2]] != pos[:, [1, 2, 0]]  # [T,3] edge k changes side
    first = np.argmax(flips, axis=1)
    last = 2 - np.argmax(flips[:, ::-1], axis=1)
    e0 = np.sort(pairs[np.arange(len(tri)), first], axis=1)
    e1 = np.sort(pairs[np.arange(len(tri)), last], axis=1)
    edges, inverse = np.unique(np.concatenate([e0, e1]), axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    a, b = inverse[: len(tri)], inverse[len(tri) :]
    da, db = d[edges[:, 0]], d[edges[:, 1]]
    w = da / (da - db)
    points = x[edges[:, 0]] + w[:, None] * (x[edges[:, 1]] - x[edges[:, 0]])
    graph = coo_matrix((np.ones(len(a)), (a, b)), shape=(len(edges),) * 2)
    graph = (graph + graph.T).tocsr()
    count, label = connected_components(graph, directed=False)
    best, best_distance = None, np.inf
    for k in range(count):
        members = np.nonzero(label == k)[0]
        if len(members) < 6:
            continue
        distance = float(np.linalg.norm(points[members].mean(0) - point))
        if distance < best_distance:
            best, best_distance = members, distance
    if best is None:
        return None
    # walk the loop
    start = int(best[0])
    order, previous, current = [start], -1, start
    while True:
        neighbours = graph.indices[graph.indptr[current] : graph.indptr[current + 1]]
        step = [int(n) for n in neighbours if n != previous and n != current]
        if not step:
            break
        nxt = step[0]
        if nxt == start:
            break
        order.append(nxt)
        previous, current = current, nxt
        if len(order) > len(best):
            break
    loop = points[np.array(order)]
    # polygon area and centroid in the plane
    u = np.cross(normal, [1.0, 0.0, 0.0] if abs(normal[0]) < 0.9 else [0.0, 1.0, 0.0])
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)
    p2 = np.stack([(loop - point) @ u, (loop - point) @ v], axis=1)
    q2 = np.roll(p2, -1, axis=0)
    cross = p2[:, 0] * q2[:, 1] - q2[:, 0] * p2[:, 1]
    area2 = cross.sum()
    if abs(area2) < 1e-18:
        return None
    cx = ((p2[:, 0] + q2[:, 0]) * cross).sum() / (3.0 * area2)
    cy = ((p2[:, 1] + q2[:, 1]) * cross).sum() / (3.0 * area2)
    centroid = point + cx * u + cy * v
    return centroid, float(np.sqrt(abs(area2) / (2.0 * np.pi))), loop


SECTION_HALF_MM = 6.0
"""Distance along a bent root on either side of a station between the sections whose centres give
the axis there."""


def section_ring(
    positions_m,
    reference_m,
    lateral_triangles,
    lateral_nodes,
    stations_mm,
    station_mm,
    *,
    scale,
    band_mm=1.5,
):
    """Moving ring of a bent root lumen at a station, from plane sections of its lateral surface.

    The counterpart of ``station_ring`` for a root whose stations are arc lengths
    (``stub_stations``, ``straight`` False). At every frame the center is the centroid of the
    section of the lateral surface (``lateral_triangles`` of ``lateral_nodes``) by the plane
    through the station normal to the axis, the radius that of the circle of the section's area,
    and the axis the direction between the section centroids ``SECTION_HALF_MM`` behind and
    ahead (a first axis from the node means of the bands behind and ahead places the planes).
    ``stations_mm`` are the stations of ``lateral_nodes``; positions and the returned center,
    axis and radius are native metres, ``scale`` the millimetres of the chest per metre.
    Returns ``(center [F,3], axis [F,3], radius [F], ring node ids)``; the ring nodes are the
    lateral nodes within ``band_mm`` of the station (the nodes the envelope rim is built from)."""
    st = np.asarray(stations_mm, np.float64)
    nodes = np.asarray(lateral_nodes)
    triangles = np.asarray(lateral_triangles)
    half = SECTION_HALF_MM

    def band(station, width):
        return np.abs(st - station) <= width

    ring = band(station_mm, band_mm)
    back = (st >= station_mm - 9.0) & (st <= station_mm - 4.0)
    fwd = (st >= station_mm + 4.0) & (st <= station_mm + 9.0)
    if ring.sum() < 6 or back.sum() < 6 or fwd.sum() < 6:
        raise ValueError(f"the root lumen has too few nodes around station {station_mm} mm")
    x_all = np.asarray(positions_m, np.float64)
    centre = np.empty((len(x_all), 3))
    axis = np.empty((len(x_all), 3))
    radius = np.empty(len(x_all))
    for f, x in enumerate(x_all):
        lat = x[nodes]
        first = lat[fwd].mean(0) - lat[back].mean(0)
        first /= np.linalg.norm(first)
        centres = []
        for shift in (-half, half):
            near = band(station_mm + shift, band_mm)
            section = plane_section(x, triangles, lat[near].mean(0), first)
            if section is None:
                raise ValueError(f"no lumen section at station {station_mm + shift} mm")
            centres.append(section[0])
        direction = centres[1] - centres[0]
        direction /= np.linalg.norm(direction)
        section = plane_section(x, triangles, lat[ring].mean(0), direction)
        if section is None:
            raise ValueError(f"no lumen section at station {station_mm} mm")
        centre[f], radius[f], axis[f] = section[0], section[1], direction
    return centre, axis, radius, nodes[ring]


STRAIGHT_STUB_PERP_MM = 30.0
"""A native root is straight when every node of its lateral surface lies within this distance of the
chord from its proximal to its distal centre (case 250's root: 19 mm at most). The template
route's aortic stub is the whole thoracic aorta (ascending part, arch, descending limb): its chord
runs from the valve to the end of the descending limb and points away from the ascending part, so
a station by projection onto it lands on the descending limb."""


def stub_stations(reference_m, lateral_triangles, proximal_triangles, proximal_m, distal_m, scale):
    """Stations of the lateral nodes of a native root: ``(nodes, station_mm, straight, chord_mm)``,
    ``chord_mm`` being the largest distance of a lateral node from the chord (the number the rule
    is decided on).

    A straight root (``STRAIGHT_STUB_PERP_MM``) keeps the projection onto the chord from the
    center of its proximal cap to that of its distal end, as it always had. A root that bends
    takes the length of the shortest path over the edges of its lateral surface from the nodes it
    shares with its proximal cap: the arc length from the valve, monotonic along the root however
    it turns. ``scale`` converts native metres to millimetres of the chest; ``nodes`` are the
    sorted node ids of the lateral surface. ``proximal_m`` and ``distal_m`` are the centers of the
    two ends (native metres)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra

    reference = np.asarray(reference_m, np.float64)
    triangles = np.asarray(lateral_triangles)
    nodes = np.unique(triangles)
    ref = reference[nodes]
    proximal_nodes = np.unique(np.asarray(proximal_triangles))
    proximal = np.asarray(proximal_m, np.float64)
    chord = np.asarray(distal_m, np.float64) - proximal
    chord /= np.linalg.norm(chord)
    along = (ref - proximal) @ chord
    perp = np.linalg.norm(ref - proximal - np.outer(along, chord), axis=1) * scale
    chord_mm = float(perp.max())
    if chord_mm <= STRAIGHT_STUB_PERP_MM:
        return nodes, (ref - proximal) @ chord * scale, True, chord_mm
    index = {int(n): i for i, n in enumerate(nodes)}
    edges = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
    a = np.array([index[int(n)] for n in edges[:, 0]])
    b = np.array([index[int(n)] for n in edges[:, 1]])
    w = np.linalg.norm(reference[edges[:, 0]] - reference[edges[:, 1]], axis=1) * scale
    graph = coo_matrix((w, (a, b)), shape=(len(nodes),) * 2).tocsr()
    graph = graph.maximum(graph.T)
    sources = [index[int(n)] for n in proximal_nodes if int(n) in index]
    if not sources:
        sources = [int(np.argmin(np.linalg.norm(ref - proximal, axis=1)))]
    return nodes, dijkstra(graph, indices=sources, min_only=True), False, chord_mm


COLLAR_STEP_MM = 1.0
COLLAR_BAND_MM = 1.5


def other_chamber_clearance(positions_m, lateral_nodes, stations_mm, others, *, scale):
    """Per station of a root, the smallest distance (mm of the chest) over the beat from its lumen
    surface to the blood of the neighbors: ``(stations [S], clearance [S], by_neighbour)``.

    ``others`` maps a name to the triangles [T,3] (node ids) of a neighbor's blood surface (the
    atria, the ventricles' chambers, the other root); ``positions_m`` [F,N,3] are the frames of the
    beat. A neighbor is sampled by its nodes, edge midpoints and triangle centers (about 1 mm
    apart), so the distance of a lumen node to it is not limited by the mesh spacing. A station is
    the lateral nodes within ``COLLAR_BAND_MM`` of it."""
    nodes = np.asarray(lateral_nodes)
    st = np.asarray(stations_mm, np.float64)
    grid = np.arange(np.ceil(st.min()), np.floor(st.max()) + 1e-9, COLLAR_STEP_MM)
    best = {name: np.full((len(grid),), np.inf) for name in others}
    rows = [np.nonzero(np.abs(st - g) <= COLLAR_BAND_MM)[0] for g in grid]
    for x in np.asarray(positions_m, np.float64):
        for name, tri in others.items():
            tri = np.asarray(tri)
            pts = np.concatenate(
                [x[np.unique(tri)], x[tri].mean(1)]
                + [(x[tri[:, i]] + x[tri[:, j]]) / 2 for i, j in ((0, 1), (1, 2), (2, 0))]
            )
            d = cKDTree(pts).query(x[nodes])[0] * scale
            for k, r in enumerate(rows):
                if len(r):
                    best[name][k] = min(best[name][k], float(d[r].min()))
    clearance = np.min([best[n] for n in others], axis=0)
    return grid, clearance, best


def collar_station(grid_mm, clearance_mm, floor_mm, need_mm, length_mm):
    """The collar of a bent root: the first station at or above ``floor_mm`` from which the
    clearance to the neighbors stays at ``need_mm`` or more for ``length_mm`` of the root
    (``None`` where there is none). ``clearance_mm`` is per station of ``grid_mm``."""
    grid = np.asarray(grid_mm, np.float64)
    ok = np.asarray(clearance_mm) >= need_mm
    for k in np.nonzero(grid >= floor_mm)[0]:
        ahead = (grid >= grid[k]) & (grid <= grid[k] + length_mm)
        if ok[ahead].all() and grid[ahead].max() >= grid[k] + length_mm - COLLAR_STEP_MM:
            return float(grid[k])
    return None


def nodes_beyond_station(
    reference_m, nodes, station_mm, collar_mm, reach_mm, scale, straight, proximal_m, distal_m
):
    """Ids of the nodes of the mesh that lie beyond the collar of a root, within ``reach_mm`` of its
    surface: a straight root (the chord rule it always had) keeps the cylinder about its chord;
    a bent root takes the nodes whose nearest lateral node lies beyond the collar."""
    from scipy.spatial import cKDTree

    reference = np.asarray(reference_m, np.float64)
    if straight:
        axis0 = np.asarray(distal_m) - np.asarray(proximal_m)
        axis0 = axis0 / np.linalg.norm(axis0)
        st = (reference - np.asarray(proximal_m)) @ axis0
        perp = reference - np.asarray(proximal_m) - np.outer(st, axis0)
        return np.nonzero(
            (st * scale > collar_mm + 0.5) & (np.linalg.norm(perp, axis=1) * scale <= reach_mm)
        )[0]
    distance, nearest = cKDTree(reference[nodes]).query(reference)
    return np.nonzero((distance * scale <= reach_mm) & (station_mm[nearest] > collar_mm + 0.5))[0]


def own_wall_nodes(nodes, cells, labels, tissue_labels=range(30, 38)):
    """``nodes`` that belong to no cell of a tissue other than the root wall (label 40): the nodes
    a root shares with an atrium, a ventricle or a valve are that tissue's surface too, and stay."""
    cells = np.asarray(cells)
    other = np.isin(np.asarray(labels), list(tissue_labels))
    nodes = np.asarray(nodes)
    shared = np.zeros(max(int(cells.max()), int(nodes.max(initial=0))) + 1, bool)
    shared[np.unique(cells[other])] = True
    return nodes[~shared[nodes]]


def own_root_wall_nodes(reference_m, cells, labels, own_nodes, other_nodes, scale, reach_mm):
    """Every node of a root's own wall, from the valve to the end of the native stub: the nodes of
    root-wall cells (label 40) that no other tissue shares (``own_wall_nodes``), nearer to the
    root's own lateral surface (``own_nodes``) than to the other root's (``other_nodes``), within
    ``reach_mm`` (mm of the chest, at ``scale`` mm per metre) of it. The tube that replaces the root
    is checked against everything but these: the own root is the only neighbor it does not have to
    clear."""
    reference = np.asarray(reference_m, np.float64)
    wall = own_wall_nodes(np.unique(np.asarray(cells)[np.asarray(labels) == 40]), cells, labels)
    da = cKDTree(reference[np.asarray(own_nodes)]).query(reference[wall])[0] * scale
    dp = cKDTree(reference[np.asarray(other_nodes)]).query(reference[wall])[0] * scale
    return wall[(da <= dp) & (da <= reach_mm)]


def neighbour_groups(cells, labels, exclude_nodes, cavities, positions_mm):
    """``{group: points [M,3]}`` of everything a tube that replaces a root has to clear, over the
    beat: ``RA``, ``LA`` and ``ventricles`` (the nodes of their wall cells and the nodes and
    triangle centers of their cavity surfaces), ``valve_blocks``, and ``other_root_wall`` (the
    nodes of root-wall cells, label 40, without ``exclude_nodes``: the tube's own root, and the
    other root beyond its collar where its own tube replaces it). ``cavities`` maps ``RA``, ``LA``,
    ``LV``, ``RV`` to their cavity triangles [T,3]; ``positions_mm`` [F,N,3] are the frames in the
    chest. A distance to these points is the clearance of a tube from its neighbors without the
    swept envelope's filled shell and rim discs."""
    cells, labels = np.asarray(cells), np.asarray(labels)
    n_nodes = positions_mm.shape[1]

    def nodes(*which):
        mask = np.zeros(n_nodes, bool)
        mask[np.unique(cells[np.isin(labels, which)])] = True
        return mask

    wall = nodes(40)
    wall[np.asarray(exclude_nodes, int)] = False
    members = {
        "RA": (nodes(32), ["RA"]),
        "LA": (nodes(33), ["LA"]),
        "ventricles": (nodes(30, 31), ["LV", "RV"]),
        "valve_blocks": (nodes(34, 35, 36, 37), []),
        "other_root_wall": (wall, []),
    }
    out = {}
    for group, (mask, chambers) in members.items():
        ids = np.nonzero(mask)[0]
        frames = []
        for x in positions_mm:
            parts = [x[ids]]
            for chamber in chambers:
                tri = np.asarray(cavities[chamber])
                parts += [x[np.unique(tri)], x[tri].mean(1)]
            frames.append(np.concatenate(parts))
        out[group] = np.concatenate(frames)
    return out


def circle_rim(centre, axis, radius, points=24):
    """Rim polygon [F,points,3] per frame: the circle of ``radius`` [F] about ``centre`` [F,3] in
    the plane normal to ``axis`` [F,3] (what closes the swept envelope at the cut of a root)."""
    centre, axis, radius = (np.asarray(a, np.float64) for a in (centre, axis, radius))
    helper = np.where(np.abs(axis[:, :1]) < 0.9, [[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]])
    u = np.cross(axis, helper)
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    v = np.cross(axis, u)
    a = np.linspace(0.0, 2.0 * np.pi, points, endpoint=False)
    return centre[:, None] + radius[:, None, None] * (
        np.cos(a)[None, :, None] * u[:, None] + np.sin(a)[None, :, None] * v[:, None]
    )


# ----------------------------------------------------------------------------- atrium
def _vertex_normals(x, tri):
    """Area-weighted vertex normals of a triangle mesh, x [V,3] -> [V,3] (unit)."""
    a, b, c = x[tri[:, 0]], x[tri[:, 1]], x[tri[:, 2]]
    n = np.cross(b - a, c - a)
    out = np.zeros_like(x)
    for k in range(3):
        np.add.at(out, tri[:, k], n)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


def orient_triangles(tri):
    """Consistently wound copy of a closed triangle mesh (breadth-first over shared edges)."""
    tri = np.array(tri, np.int64)
    edge_tris = {}
    for t, (a, b, c) in enumerate(tri):
        for u, v in ((a, b), (b, c), (c, a)):
            edge_tris.setdefault((min(u, v), max(u, v)), []).append(t)
    seen = np.zeros(len(tri), bool)
    for seed in range(len(tri)):
        if seen[seed]:
            continue
        seen[seed] = True
        stack = [seed]
        while stack:
            t = stack.pop()
            a, b, c = tri[t]
            for u, v in ((a, b), (b, c), (c, a)):
                for o in edge_tris[(min(u, v), max(u, v))]:
                    if seen[o]:
                        continue
                    oa, ob, oc = tri[o]
                    same = any((x, y) == (u, v) for x, y in ((oa, ob), (ob, oc), (oc, oa)))
                    if same:  # shared edge traversed the same way: flip the neighbor
                        tri[o] = (oa, oc, ob)
                    seen[o] = True
                    stack.append(o)
    return tri


@dataclass
class AtrialSurface:
    """Endocardial surface of one atrium over the beat."""

    node_ids: np.ndarray
    triangles: np.ndarray
    """[T,3] indices into ``node_ids``."""
    position_mm: np.ndarray
    """[F,V,3]."""
    normal_in: np.ndarray
    """[F,V,3] smoothed unit normals pointing into the cavity."""
    wall_mm: np.ndarray
    """[F,V] distance to the nearest outer surface node (the local wall thickness)."""

    @classmethod
    def build(cls, cavity_triangles, positions_mm, outer_nodes_mm, centroid_mm):
        """``cavity_triangles`` [T,3] native node ids; ``positions_mm`` [F,N,3] all nodes in the
        chest; ``outer_nodes_mm`` [F,M,3] the outer (epicardial) surface nodes; ``centroid_mm``
        [F,3] the cavity centroid used to orient the normals inward."""
        ids, local = np.unique(cavity_triangles, return_inverse=True)
        tri = orient_triangles(local.reshape(-1, 3))
        pos = positions_mm[:, ids]
        nin = np.zeros_like(pos)
        wall = np.zeros(pos.shape[:2])
        # one-ring adjacency for smoothing
        e = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
        e = np.unique(np.concatenate([e, e[:, ::-1]]), axis=0)
        for f in range(len(pos)):
            n = _vertex_normals(pos[f], tri)
            if ((centroid_mm[f] - pos[f]) * n).sum(-1).mean() < 0:
                n = -n
            for _ in range(NORMAL_SMOOTHING_PASSES):
                acc = n.copy()
                np.add.at(acc, e[:, 0], n[e[:, 1]])
                n = acc / np.maximum(np.linalg.norm(acc, axis=1, keepdims=True), 1e-12)
            nin[f] = n
            wall[f] = cKDTree(outer_nodes_mm[f]).query(pos[f])[0]
        return cls(ids, tri, pos, nin, wall)

    @property
    def n_vertices(self):
        return len(self.node_ids)


def entry_patch(surface, base_mm, *, radius_mm, centroid_mm, axes, allow, frame=0, outward_cos=0.3):
    """Vertex indices a vein may enter through.

    Within ``radius_mm`` of the stub base ``base_mm`` (chest millimetres at ``frame``), on the
    convex part of the wall (outward normal against the direction from the chamber centroid at
    least ``outward_cos``), and inside the half spaces of ``allow``: a list of ``(axis_name, lo,
    hi)`` bounds on the offset from the centroid along ``axes[axis_name]`` (a unit vector)."""
    x = surface.position_mm[frame]
    keep = np.linalg.norm(x - base_mm, axis=1) <= radius_mm
    out = -surface.normal_in[frame]
    to_wall = x - centroid_mm
    to_wall = to_wall / np.maximum(np.linalg.norm(to_wall, axis=1, keepdims=True), 1e-9)
    keep &= (out * to_wall).sum(-1) >= outward_cos
    for name, lo, hi in allow:
        off = (x - centroid_mm) @ np.asarray(axes[name])
        keep &= (off >= lo) & (off <= hi)
    return np.nonzero(keep)[0]


def cone_table(cone_deg=WIDE_CONE_DEG, polar_steps=POLAR_STEPS, azimuths=AZIMUTHS):
    """(polar, azimuth) angles in radians of the directions scanned inside the cone: the wall
    normal itself and rings of ``azimuths`` directions at ``polar_steps`` of the half angle (15, 30,
    45 and 60 degrees)."""
    rows = [(0.0, 0.0)]
    for frac in polar_steps:
        if frac <= 0:
            continue
        rows.extend(
            (np.radians(cone_deg) * frac, 2 * np.pi * k / azimuths) for k in range(azimuths)
        )
    return np.array(rows)


def entry_frames(surface, vertices, reference):
    """Orthonormal frames [F,V,3,3] (outward normal, e1, e2) of the vertices at every frame, ride
    with the wall: the normal is the smoothed outward normal of the frame, e1 the previous frame's
    e1 projected on its tangent plane (the first from ``reference``, a direction in chest space),
    so a direction written in this frame turns with the wall and never jumps."""
    n = -surface.normal_in[:, np.asarray(vertices)]
    f_count = len(n)
    e1 = np.zeros_like(n)
    ref = np.asarray(reference, np.float64)
    prev = np.broadcast_to(ref, n[0].shape)
    for f in range(f_count):
        e = prev - (prev * n[f]).sum(-1, keepdims=True) * n[f]
        bad = np.linalg.norm(e, axis=-1) < 1e-6
        if bad.any():  # the reference lies along the normal: take any perpendicular
            alt = np.cross(n[f], np.array([1.0, 0.0, 0.0]))
            along_x = np.linalg.norm(alt, axis=-1) < 1e-6  # the normal is the x axis itself
            alt = np.where(along_x[:, None], np.cross(n[f], np.array([0.0, 1.0, 0.0])), alt)
            e = np.where(bad[:, None], alt, e)
        e1[f] = e / np.linalg.norm(e, axis=-1, keepdims=True)
        prev = e1[f]
    e2 = np.cross(n, e1)
    return np.stack([n, e1, e2], axis=2)


def frame_direction(frames, polar, azimuth):
    """Unit directions [F,V,3] of the ``(polar, azimuth)`` direction of the cone in ``frames``."""
    n, e1, e2 = frames[:, :, 0], frames[:, :, 1], frames[:, :, 2]
    return np.cos(polar) * n + np.sin(polar) * (np.cos(azimuth) * e1 + np.sin(azimuth) * e2)


def entry_end(
    surface, vertex, direction, ostial_radius_mm, vein_wall_mm, *, taper_radii=TAPER_RADII
):
    """``HeartEnd`` of a vein entering at ``vertex`` with the per-frame ``direction`` [F,3]: the
    tube starts on the endocardium (that vertex, which rides with the wall), the lumen has the
    anatomical ostial radius there and runs to the patient's calibre over ``taper_radii`` ostial
    radii plus the wall thickness (the antrum). The tube is exempt from the swept heart over the
    wall, the excursion of the wall and the ostial radius, along the (tilted) axis."""
    centre = surface.position_mm[:, vertex]
    wall_t = surface.wall_mm[:, vertex]
    mean = centre.mean(0)
    excursion = float(np.linalg.norm(centre - mean, axis=-1).max())
    cos_tilt = float(np.min(np.sum(direction * -surface.normal_in[:, vertex], axis=-1)))
    exempt = float(wall_t.max() + excursion + ostial_radius_mm + 1.0) / max(cos_tilt, 0.5)
    f = len(centre)
    return HeartEnd(
        centre, direction, np.full(f, float(ostial_radius_mm)),
        np.maximum(np.asarray(wall_t, np.float64), float(vein_wall_mm)),
        taper_radii * ostial_radius_mm + float(wall_t.max()), exempt, "entry",
    )  # fmt: skip
