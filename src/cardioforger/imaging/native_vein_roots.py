"""Native venous ports backed by the atrial and vessel walls of the mesh.

* a cell-less **lid** (surface ids ``VEIN_CAP_SURFACES``, 181-186) where the lumen meets the cavity,
  a part of the atrium's closed cavity surface;
* the **lumen**: one connected piece of label-39 tetrahedra behind the lid (there is no label 38);
* the **tube wall**: atrial wall tetrahedra (labels 32 and 33; the mesh has no vessel-wall label)
  around the lumen;
* the **port**: the free faces of the lumen piece at its far end (the mesh boundary that is not
  the lid), the end where the fitted tube takes over.

One rule from the mesh content decides which of the two a mesh is (``is_native_vein_roots``): no
label 38, one label-39 piece per lid, each piece has the faces of exactly one lid, and the lid
faces are faces of no other element. A mesh with label-38 closures keeps the stub path unchanged.

A third layout, the **wall tube with a cap** (the CT-fitted four-chamber meshes), has no vein cells
of its own at all: a vein is a tube of atrial wall tetrahedra (labels 32 and 33) whose blood is a
part of the atrium's closed cavity surface, and whose open end is closed by a cell-less **cap**
disk (the surface ids 181-186 again, but here at the *distal* end: no cell has a face of the cap, no
label 38 or 39 exists; ``is_cap_tube_veins``). There is no lumen piece to leave out and no lumen
surface to add: the tube wall and its blood stay native, the cap is the port where the fitted
vein takes over. ``find_tube_roots`` gives such a vein the same record as a native root: the
**port** is the cap (center, normal from its loop's vector area, rim loop, wall annulus), the
**mouth** is a section of the tube where the lumen opens into the atrial body (its nodes follow
the beat), found by marching a centerline from the cap into the atrium (rays in the plane
perpendicular to the local tangent, center, calibre and tangent at every step), and the tube's
nodes are the cavity-surface nodes around that centerline ordered by arc from the mouth. Every
consumer of a root (anchors, ports, exclusion, the tubes of the layered model) therefore reads the
three layouts through ``roots_of``: ``None`` for stubs, the roots of the two native layouts
otherwise (``VeinRoot.layout``). A cap can also bound an ostium on the atrial wall itself.
Such a cap has a rim supported by the real atrial cavity wall without a resolved native tube.
Its mouth and port are the same measured opening, and the external tube starts there.

A vein root is described by its anchors: ``mouth`` (lid center, normal into the lumen, area),
``port`` (free distal faces: center, normal from the summed area vector, area) and the ordering of
its lumen nodes along the tube (geodesic distance from the lid through the lumen's own edges), from
which ``Centreline`` takes the tube's own axis and calibre at every frame: the axis may bend, no
chord between the mouth and the port is assumed.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra

from cardioforger.imaging import parts as mesh_parts

VEIN_LID_SURFACES = mesh_parts.VEIN_CAP_SURFACES
LUMEN_LABEL = mesh_parts.NATIVE_VESSEL_PROXY_LABEL
CLOSURE_LABEL = mesh_parts.NATIVE_CLOSURE_PROXY_LABEL
WALL_LABELS = (32, 33)
STATION_STEP_MM = 2.0
"""Spacing of the stations of a root's centreline (the tube nodes)."""
PORT_FACING = 0.5
"""Least ``normal . axis`` of a wall face that belongs to the annulus at the port."""
_FACES = np.array([[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]])
LAYOUT_STUBS, LAYOUT_ROOTS, LAYOUT_TUBES = "stubs", "roots", "tubes"
"""The three vein layouts of a mesh: solid label-39 stubs on label-38 closures; native roots
(a label-39 lumen piece behind a lid); wall tubes with a cell-less cap at their open end."""
RAY_COUNT = 24
"""Rays of a section of a wall tube (equal angles in the plane perpendicular to the tangent)."""
MARCH_STEP_MM = 1.0
CAP_OFFSET_MM = 1.0
"""Least depth behind the cap plane of the first section of a tube; it is also behind the deepest
node of the cap's rim by ``CAP_CLEARANCE_MM`` (the rim of a cap is not planar: a section plane
above a deep part of it would see the open end of the tube there)."""
CAP_CLEARANCE_MM = 0.5
TANGENT_SPAN = 4
"""Sections back to the one whose centre gives the course of the tube (the centre of a section
moves about a step sideways with the mesh: a longer baseline smooths the tangent)."""
START_RETRY_MM = 4.0
"""A first section that finds no closed surface is retried this much deeper, in steps."""
MAX_TUBE_LENGTH_MM = 60.0
"""Longest tube followed from its cap; a tube that has not opened by then ends there."""
MIN_TUBE_LENGTH_MM = 3.0
OPENING_GROWTH = 1.35
"""Calibre (equivalent radius of a section) over the reference calibre at which the lumen is taken
to open into the atrial body: the tube ends at the last section before."""
REFERENCE_LENGTH_MM = 4.0
"""The reference calibre is the median calibre of the sections within this depth of the cap."""


def _unit(v):
    v = np.asarray(v, np.float64)
    return v / np.linalg.norm(v)


def _face_keys(faces, n):
    s = np.sort(faces, axis=1).astype(np.int64)
    return (s[:, 0] * n + s[:, 1]) * n + s[:, 2]


def _cell_faces(cells):
    """Faces [4T, 3], opposite vertex [4T] and tetra [4T] of every face."""
    f = cells[:, _FACES].reshape(-1, 3)  # tetra-major: face j of a tetra lacks its vertex j
    opposite = cells.reshape(-1)
    tet = np.repeat(np.arange(len(cells)), 4)
    return f, opposite, tet


def _outward(faces, opposite, x):
    a, b, c = x[faces[:, 0]], x[faces[:, 1]], x[faces[:, 2]]
    inward = (np.cross(b - a, c - a) * (x[opposite] - (a + b + c) / 3)).sum(1) > 0
    out = faces.copy()
    out[inward] = faces[inward][:, [0, 2, 1]]
    return out


def _vector_area(faces, x):
    a, b, c = x[faces[:, 0]], x[faces[:, 1]], x[faces[:, 2]]
    return 0.5 * np.cross(b - a, c - a)


def _boundary_edges(faces, n):
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]).astype(np.int64)
    forward = edges[:, 0] * n + edges[:, 1]
    reverse = edges[:, 1] * n + edges[:, 0]
    return edges[~np.isin(forward, reverse)]


def _components(rows, n):
    index = np.repeat(np.arange(len(rows)), rows.shape[1])
    graph = coo_matrix((np.ones(len(index)), (index, rows.ravel())), shape=(len(rows), n)).tocsr()
    return connected_components(graph @ graph.T)


def lid_arrays(lid_triangles):
    """``{surface id: int64 array [T, 3]}`` of the vein lids of a mesh (numpy or torch input)."""
    out = {}
    for sid, tri in (lid_triangles or {}).items():
        t = tri.detach().cpu().numpy() if hasattr(tri, "detach") else np.asarray(tri)
        if len(t):
            out[int(sid)] = np.asarray(t, np.int64)
    return out


def is_native_vein_roots(cells, labels, lid_triangles, node_count):
    """Whether the mesh's veins are native roots (the rule in the module docstring)."""
    cells, labels = np.asarray(cells, np.int64), np.asarray(labels)
    lids = lid_arrays(lid_triangles)
    if len(lids) != len(VEIN_LID_SURFACES) or (labels == CLOSURE_LABEL).any():
        return False
    lumen = cells[labels == LUMEN_LABEL]
    if not len(lumen):
        return False
    count, piece = _components(lumen, node_count)
    if count != len(lids):
        return False
    faces, _, tet = _cell_faces(lumen)
    keys = _face_keys(faces, node_count)
    all_faces, _, _ = _cell_faces(cells)
    _, inverse, counts = np.unique(
        _face_keys(all_faces, node_count), return_inverse=True, return_counts=True
    )
    free_keys = set(_face_keys(all_faces, node_count)[counts[inverse] == 1].tolist())
    owners = set()
    for tri in lids.values():
        lk = _face_keys(tri, node_count)
        if not set(lk.tolist()) <= free_keys:
            return False
        hit = np.isin(keys, lk)
        pieces = set(piece[tet[hit]].tolist())
        if len(pieces) != 1 or int(hit.sum()) != len(tri):
            return False
        owners |= pieces
    return len(owners) == len(lids)


@dataclass
class VeinRoot:
    """One native vein root of the reference mesh (native metres)."""

    lid: int
    chamber: str
    tets: np.ndarray
    """Element indices of the lumen piece."""
    nodes: np.ndarray
    lid_faces: np.ndarray
    """Lid triangles wound with the normal pointing into the lumen (away from the atrium)."""
    mouth_centre: np.ndarray
    mouth_normal: np.ndarray
    mouth_area: float
    port_faces: np.ndarray
    """Free distal faces wound with the normal pointing out of the lumen (away from the heart)."""
    port_centre: np.ndarray
    port_normal: np.ndarray
    port_area: float
    rim_edges: np.ndarray
    """Directed boundary edges of the port patch (their vector area points away from the heart)."""
    annulus_faces: np.ndarray
    """Faces of the wall tetrahedra around the port that face away from the heart."""
    arc: np.ndarray
    """Geodesic distance (m) from the lid through the lumen's edges, per entry of ``nodes``."""
    length_m: float
    """Mean arc of the port nodes."""
    lid_nodes: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    layout: str = LAYOUT_ROOTS
    """``roots`` (label-39 lumen piece behind the lid, port at its far end) or ``tubes`` (wall tube,
    the port is the cap at the open end, ``lid_*`` and ``mouth_*`` are the section where the
    lumen opens into the atrium, ``tets`` is empty: nothing is left out)."""
    axis_centre_m: np.ndarray | None = None
    axis_radius_m: np.ndarray | None = None
    axis_arc_m: np.ndarray | None = None
    """Tubes: centre [S, 3], calibre (equivalent radius of the section) [S] and arc [S] from the
    mouth of the sections of the tube at the reference positions, from the mouth to the cap."""
    report: dict = field(default_factory=dict)
    """Tubes: how the tube was found (stop reason, sections, cap flatness, axis against normal)."""

    @property
    def rim_nodes(self):
        return np.unique(self.rim_edges)

    @property
    def is_atrial_ostium(self):
        return self.report.get("opening_kind") == "atrial_ostium"


def root_pieces(cells, labels, lid_triangles, cavity_triangles, node_count):
    """``[(lid surface id, chamber, lumen element indices)]`` of the roots, in the order of the
    lids: the label-39 piece that owns the faces of a lid, and the atrium whose closed cavity
    surface holds those faces."""
    cells, labels = np.asarray(cells, np.int64), np.asarray(labels)
    n = node_count
    lids = lid_arrays(lid_triangles)
    lumen_index = np.nonzero(labels == LUMEN_LABEL)[0]
    count, piece = _components(cells[lumen_index], n)
    cavities = {
        k: set(_face_keys(np.asarray(v.cpu() if hasattr(v, "cpu") else v), n).tolist())
        for k, v in cavity_triangles.items()
    }
    out = []
    for sid in sorted(lids):
        lid_keys = _face_keys(lids[sid], n)
        chamber = [k for k in ("RA", "LA") if set(lid_keys.tolist()) <= cavities.get(k, set())]
        if len(chamber) != 1:
            raise ValueError(f"vein lid {sid} is not a part of one atrial cavity surface")
        mine = None
        for p in range(count):
            tets = lumen_index[piece == p]
            f = _cell_faces(cells[tets])[0]
            if np.isin(_face_keys(f, n), lid_keys).sum() == len(lids[sid]):
                mine = tets
                break
        if mine is None:
            raise ValueError(f"vein lid {sid} is not a face set of one label-39 piece")
        out.append((sid, chamber[0], mine))
    return out


def lumen_surfaces(cells, labels, lid_triangles, cavity_triangles, node_count):
    """``{chamber: [T, 3] triangles}``: the closed surfaces of the lumens of the roots of each
    atrium (the boundary faces of the lumen pieces: lateral wall, lid and port), or ``{}`` for a
    mesh with stubs. Painted as the atrium's blood, they make the lumen of a root part of the
    cavity in every scanner path (ray parity, as the native arterial lumens)."""
    cells, labels = np.asarray(cells, np.int64), np.asarray(labels)
    if not is_native_vein_roots(cells, labels, lid_triangles, node_count):
        return {}
    out = {}
    for _, chamber, tets in root_pieces(cells, labels, lid_triangles, cavity_triangles, node_count):
        f = _cell_faces(cells[tets])[0]
        _, inverse, counts = np.unique(
            _face_keys(f, node_count), return_inverse=True, return_counts=True
        )
        out.setdefault(chamber, []).append(f[counts[inverse] == 1])
    return {k: np.concatenate(v) for k, v in out.items()}


def find_roots(cells, labels, x, lid_triangles, cavity_triangles):
    """The six native vein roots of a mesh, in the order of their lids.

    ``x`` the reference positions (native metres), ``lid_triangles`` the ``{surface id: triangles}``
    of the lids, ``cavity_triangles`` the ``{chamber: triangles}`` of the four closed cavity
    surfaces (a lid is part of its atrium's)."""
    cells, labels = np.asarray(cells, np.int64), np.asarray(labels)
    x = np.asarray(x, np.float64)
    n = len(x)
    lids = lid_arrays(lid_triangles)
    faces_all, opposite_all, tet_all = _cell_faces(cells)
    keys_all = _face_keys(faces_all, n)
    _, inverse, counts = np.unique(keys_all, return_inverse=True, return_counts=True)
    free = counts[inverse] == 1
    wall_mask = np.isin(labels, WALL_LABELS)
    pieces = {sid: (chamber, tets) for sid, chamber, tets in
              root_pieces(cells, labels, lid_triangles, cavity_triangles, n)}  # fmt: skip
    roots = []
    for sid in sorted(lids):
        lid = lids[sid]
        lid_keys = _face_keys(lid, n)
        chamber, mine = pieces[sid]
        sel = np.isin(tet_all, mine)
        piece_free = sel & free
        is_lid = np.isin(keys_all, lid_keys)
        lid_f = _outward(faces_all[sel & is_lid], opposite_all[sel & is_lid], x)  # out of lumen
        port_f = _outward(faces_all[piece_free & ~is_lid], opposite_all[piece_free & ~is_lid], x)
        if not len(port_f):
            raise ValueError(f"vein root of lid {sid} has no free distal face")
        a_lid = _vector_area(lid_f, x)
        a_port = _vector_area(port_f, x)
        mouth_normal = -_unit(a_lid.sum(0))  # into the lumen
        port_normal = _unit(a_port.sum(0))
        w_lid = np.linalg.norm(a_lid, axis=1)
        w_port = np.linalg.norm(a_port, axis=1)
        mouth_centre = (w_lid[:, None] * x[lid_f].mean(1)).sum(0) / w_lid.sum()
        port_centre = (w_port[:, None] * x[port_f].mean(1)).sum(0) / w_port.sum()
        if mouth_normal @ (port_centre - mouth_centre) < 0:
            raise ValueError(f"vein root of lid {sid} points back into the atrium")
        nodes = np.unique(cells[mine])
        # geodesic distance from the lid through the lumen's own edges
        local = np.full(n, -1, np.int64)
        local[nodes] = np.arange(len(nodes))
        e = cells[mine][:, [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]]].reshape(-1, 2)
        e = np.unique(np.sort(e, axis=1), axis=0)
        w = np.linalg.norm(x[e[:, 0]] - x[e[:, 1]], axis=1)
        g = coo_matrix(
            (np.concatenate([w, w]), (np.concatenate([local[e[:, 0]], local[e[:, 1]]]),
                                      np.concatenate([local[e[:, 1]], local[e[:, 0]]]))),
            shape=(len(nodes), len(nodes)),
        ).tocsr()  # fmt: skip
        lid_nodes = np.unique(lid)
        arc = dijkstra(g, indices=local[lid_nodes], min_only=True)
        rim = _boundary_edges(port_f, n)
        rim_nodes = np.unique(rim)
        length = float(arc[local[rim_nodes]].mean())
        # the wall around the port: free faces of wall tetrahedra that touch the rim, face away
        wsel = wall_mask[tet_all] & free & np.isin(faces_all, rim_nodes).any(1)
        wf = _outward(faces_all[wsel], opposite_all[wsel], x)
        if len(wf):
            av = _vector_area(wf, x)
            nrm = av / np.linalg.norm(av, axis=1, keepdims=True).clip(1e-300)
            wf = wf[nrm @ port_normal >= PORT_FACING]
        roots.append(
            VeinRoot(
                sid, chamber, mine, nodes, np.ascontiguousarray(lid_f[:, ::-1]), mouth_centre,
                mouth_normal, float(w_lid.sum()), port_f, port_centre, port_normal,
                float(w_port.sum()), rim, wf, arc, length, lid_nodes,
            )
        )  # fmt: skip
    return roots


# ------------------------------------------------------------------ wall tubes with a cap
def is_cap_tube_veins(cells, labels, lid_triangles, node_count):
    """Whether the mesh's veins are wall tubes with caps: the six cap surfaces exist, no cell has
    a face of any of them and the mesh has neither label 38 nor label 39 (the veins have no cells
    of their own; their blood is a part of the atrial cavity surface)."""
    cells, labels = np.asarray(cells, np.int64), np.asarray(labels)
    lids = lid_arrays(lid_triangles)
    if len(lids) != len(VEIN_LID_SURFACES):
        return False
    if (labels == CLOSURE_LABEL).any() or (labels == LUMEN_LABEL).any():
        return False
    cell_keys = np.unique(_face_keys(_cell_faces(cells)[0], node_count))
    return not any(np.isin(_face_keys(t, node_count), cell_keys).any() for t in lids.values())


def vein_layout(cells, labels, lid_triangles, node_count):
    """``"roots"``, ``"tubes"`` or ``"stubs"``: which of the three vein layouts the mesh has."""
    if is_native_vein_roots(cells, labels, lid_triangles, node_count):
        return LAYOUT_ROOTS
    if is_cap_tube_veins(cells, labels, lid_triangles, node_count):
        return LAYOUT_TUBES
    return LAYOUT_STUBS


def _ordered_loop(faces, n):
    """Nodes of the one simple boundary loop of the triangle set ``faces``, in order."""
    edges = _boundary_edges(faces, n)
    nxt = {int(a): int(b) for a, b in edges}
    if not len(edges) or len(nxt) != len(edges) or set(nxt) != {int(b) for b in edges[:, 1]}:
        raise ValueError("the cap has no single simple boundary loop")
    loop = [int(edges[0, 0])]
    while nxt[loop[-1]] != loop[0]:
        loop.append(nxt[loop[-1]])
        if len(loop) > len(edges):
            raise ValueError("the cap's boundary is more than one loop")
    if len(loop) != len(edges):
        raise ValueError("the cap's boundary is more than one loop")
    return np.asarray(loop, np.int64)


def _first_hits(origin, directions, a, e1, e2):
    """Nearest hit (distance [K], triangle [K]; inf and -1 where none) of the rays from ``origin``
    [3] along ``directions`` [K, 3] on the triangles with corner ``a`` [T, 3] and edges ``e1``,
    ``e2`` (Moeller-Trumbore, both sides)."""
    d = directions[:, None, :]
    h = np.cross(d, e2[None])
    det = (e1[None] * h).sum(-1)
    ok = np.abs(det) > 1e-30
    f = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    s = origin[None, None, :] - a[None]
    u = f * (s * h).sum(-1)
    q = np.cross(s, e1[None])
    v = f * (d * q).sum(-1)
    t = f * (e2[None] * q).sum(-1)
    edge = 1e-9  # a ray along an edge belongs to both triangles that share it
    hit = ok & (u >= -edge) & (v >= -edge) & (u + v <= 1 + edge) & (t > 1e-9)
    t = np.where(hit, t, np.inf)
    index = t.argmin(1)
    best = t[np.arange(len(t)), index]
    return best, np.where(np.isfinite(best), index, -1)


@dataclass
class _Section:
    """One section of a wall tube: center, tangent (towards the atrium), calibre (equivalent
    radius of the section polygon), its area and the mesh node nearest to each ray's hit."""

    centre: np.ndarray
    tangent: np.ndarray
    radius: float
    area: float
    nodes: np.ndarray


def _section(x, tris, point, tangent, u, reach):
    """Section of the cavity surface ``tris`` by the plane through ``point`` perpendicular to
    ``tangent``, seen by ``RAY_COUNT`` rays from a point in that plane: ``point`` moved towards the
    centroid of the section polygon as far as every ray still finds the surface (a point outside
    the closed surface has rays that find none). ``None`` when not even ``point`` is inside."""
    v = np.cross(tangent, u)
    angle = 2 * np.pi * np.arange(RAY_COUNT) / RAY_COUNT
    d = np.cos(angle)[:, None] * u + np.sin(angle)[:, None] * v
    a = x[tris[:, 0]]
    e1, e2 = x[tris[:, 1]] - a, x[tris[:, 2]] - a
    nxt = np.roll(np.arange(RAY_COUNT), -1)

    def cast(p):
        h, index = _first_hits(p, d, a, e1, e2)
        return (h, index) if np.isfinite(h).all() and (h <= reach).all() else None

    got = cast(point)
    if got is None:
        return None
    for _ in range(3):  # towards the centroid, halving the move while a ray escapes
        h, index = got
        q = point + h[:, None] * d
        w = 0.5 * h * h[nxt] * np.sin(2 * np.pi / RAY_COUNT)  # fan triangles about ``point``
        shift = (w[:, None] * (q + q[nxt] + point) / 3).sum(0) / w.sum() - point
        shift -= (shift @ tangent) * tangent
        for fraction in (1.0, 0.5, 0.25):
            moved = cast(point + fraction * shift)
            if moved is not None:
                point, got = point + fraction * shift, moved
                break
        else:
            break
    h, index = got
    q = point + h[:, None] * d
    area = float((0.5 * h * h[nxt] * np.sin(2 * np.pi / RAY_COUNT)).sum())
    owner = tris[index]  # [K, 3] corner nodes of the hit triangles
    closest = np.argmin(np.linalg.norm(x[owner] - q[:, None], axis=-1), axis=1)
    nodes = owner[np.arange(RAY_COUNT), closest]
    return _Section(point, tangent, float(np.sqrt(area / np.pi)), area, nodes)


def _march_tube(x, tris, cap_centre, axis_in, cover, u, first_depth):
    """Sections of a wall tube from its cap into the atrium. ``axis_in``: unit vector from the cap
    into the atrium, ``cover`` the covering radius of the cap, ``u`` a vector not along the axis
    (the first ray's direction), ``first_depth`` the depth of the first section (metres). Returns
    ``(sections, depths, reason)``: the depth (metres) of each section behind the cap plane and
    why the march ended; the last section is the mouth."""
    step = MARCH_STEP_MM * 1e-3
    reach = 3.0 * cover + 6e-3
    centroid = x[tris].mean(1)
    depth = first_depth
    point = cap_centre + depth * axis_in
    tangent = axis_in
    u = u - (u @ tangent) * tangent
    u /= np.linalg.norm(u)
    sections, depths, reference, reason = [], [], None, "max_length"
    while depth <= MAX_TUBE_LENGTH_MM * 1e-3 + 1e-12:
        near = tris[np.linalg.norm(centroid - point, axis=1) < reach + 6e-3]
        section = _section(x, near, point, tangent, u, reach)
        if section is None and sections:  # a bend took the step out of the lumen: a half step
            for fraction in (0.5, 0.25):
                point = sections[-1].centre + fraction * step * tangent
                near = tris[np.linalg.norm(centroid - point, axis=1) < reach + 6e-3]
                section = _section(x, near, point, tangent, u, reach)
                if section is not None:
                    depth = depths[-1] + fraction * step
                    break
        if section is None and not sections and depth < first_depth + START_RETRY_MM * 1e-3:
            point, depth = point + step * tangent, depth + step  # the start was not in the lumen
            continue
        if section is None:
            reason = "rays_left_the_surface"
            break
        if reference is not None and not (
            reference / OPENING_GROWTH <= section.radius <= OPENING_GROWTH * reference
        ):
            reason = "calibre_grew" if section.radius > reference else "calibre_shrank"
            break
        if len(sections) >= 2:  # the tangent: half the old, half the course of the last sections
            base = sections[max(len(sections) - TANGENT_SPAN, 0)]
            tangent = _unit(0.5 * tangent + 0.5 * _unit(section.centre - base.centre))
        section.tangent = tangent
        sections.append(section)
        depths.append(depth)
        if reference is None and depth >= REFERENCE_LENGTH_MM * 1e-3:
            reference = float(np.median([s.radius for s in sections]))
        u = u - (u @ tangent) * tangent
        u /= np.linalg.norm(u)
        point = section.centre + step * tangent
        depth += step
    return sections, np.asarray(depths), reason


def _atrial_rim_support(cavity, cap_faces, rim, boundary, labels, x, normal, chamber):
    """Locate one real atrial wall facet and owning tetrahedron at every rim edge."""
    n = len(x)
    cavity = cavity[~np.isin(_face_keys(cavity, n), _face_keys(cap_faces, n))]
    lookup = {tuple(edge): [] for edge in np.sort(rim, axis=1)}
    for a, b, c in cavity:
        for u, v in ((a, b), (b, c), (c, a)):
            edge = (min(u, v), max(u, v))
            if edge in lookup:
                lookup[edge].append((a, b, c))
    if any(len(faces) != 1 for faces in lookup.values()):
        return None
    adjacent = np.asarray([faces[0] for faces in lookup.values()])
    keys = _face_keys(adjacent, n)
    boundary_keys, indices, owners = boundary
    loc = np.searchsorted(boundary_keys, keys).clip(0, len(boundary_keys) - 1)
    if not np.array_equal(boundary_keys[loc], keys):
        return None
    label = 32 if chamber == "RA" else 33
    if not np.all(labels[owners[loc]] == label):
        return None
    outward = indices[loc]
    area = _vector_area(outward, x)
    facing = (area @ normal) / np.linalg.norm(area, axis=1)
    # The cavity wall of a tube runs along the cap's axis. A direct
    # atrial opening turns into the atrial wall around the rim.
    flare = float(np.median(np.abs(facing)))
    if not np.isfinite(flare) or flare < PORT_FACING:
        return None
    return outward, flare


def _cavity_winding(faces, x, point):
    a, b, c = (x[faces] - point).transpose(1, 0, 2)
    la, lb, lc = (np.linalg.norm(v, axis=1) for v in (a, b, c))
    numerator = np.einsum("ij,ij->i", a, np.cross(b, c))
    denominator = la * lb * lc + (a * b).sum(1) * lc + (b * c).sum(1) * la + (c * a).sum(1) * lb
    return float(np.arctan2(numerator, denominator).sum() / (2 * np.pi))


def _atrial_ostium(
    sid,
    chamber,
    cap_faces,
    rim,
    annulus,
    centre,
    out,
    area,
    x,
    cavity,
    boundary,
    labels,
    report,
):
    support = _atrial_rim_support(cavity, cap_faces, rim, boundary, labels, x, out, chamber)
    if support is None or not len(annulus):
        return None
    wall, flare = support
    # A flush opening is witnessed by the free tissue faces themselves:
    # behind an outward cap normal there must be true cavity blood just
    # on the non-solid side of a real rim facet. A stored cap is an
    # artificial closure and can be warped between its boundary nodes.
    tri = x[wall]
    av = _vector_area(wall, x)
    nv = av / np.linalg.norm(av, axis=1, keepdims=True)
    pick = np.argsort(np.linalg.norm(av, axis=1))[-min(8, len(wall)) :]
    depth = min(CAP_CLEARANCE_MM * 1e-3, float(np.sqrt(area / np.pi)) / 10)
    checked = 0
    for index in pick:
        p = tri[index].mean(0)
        wall_axis = nv[index]
        inside = _cavity_winding(cavity, x, p + depth * wall_axis)
        outside = _cavity_winding(cavity, x, p - depth * wall_axis)
        if abs(inside) > 0.5 and abs(outside) < 0.5:
            checked += 1
    if checked == 0:
        return None
    nodes = np.unique(rim)
    return VeinRoot(
        lid=sid,
        chamber=chamber,
        tets=np.empty(0, np.int64),
        nodes=nodes,
        lid_faces=cap_faces,
        mouth_centre=centre,
        mouth_normal=out,
        mouth_area=area,
        port_faces=cap_faces,
        port_centre=centre,
        port_normal=out,
        port_area=area,
        rim_edges=rim,
        annulus_faces=annulus,
        arc=np.zeros(len(nodes)),
        length_m=0.0,
        lid_nodes=nodes,
        layout=LAYOUT_TUBES,
        report={
            **report,
            "opening_kind": "atrial_ostium",
            "length_mm": 0.0,
            "atrial_wall_supported_rim_edges": len(rim),
            "atrial_wall_flare": flare,
            "cavity_side_probes": checked,
            "cavity_side_probes_tested": len(pick),
        },
    )


class MissingVeinTube(ValueError):
    """A valid cap for which neither a tube nor an atrial ostium could be established."""

    def __init__(self, surface_id, reason, sections):
        self.surface_id = int(surface_id)
        super().__init__(f"no tube behind vein cap {surface_id} ({reason}, {sections} sections)")


def find_tube_roots(cells, labels, x, lid_triangles, cavity_triangles):
    """The six vein roots of a mesh with wall tubes and caps, in the order of their caps, as
    ``VeinRoot`` records of the layout ``tubes`` (module docstring).

    ``x`` the reference positions (native metres), ``lid_triangles`` the ``{surface id: triangles}``
    of the caps, ``cavity_triangles`` the ``{chamber: triangles}`` of the four closed cavity
    surfaces (a cap is a part of its atrium's). Raises ``ValueError`` naming the cap whose tube
    cannot be found."""
    cells, labels = np.asarray(cells, np.int64), np.asarray(labels)
    x = np.asarray(x, np.float64)
    n = len(x)
    lids = lid_arrays(lid_triangles)
    cavity = {
        k: np.asarray(v.cpu() if hasattr(v, "cpu") else v, np.int64)
        for k, v in cavity_triangles.items()
    }
    cavity_keys = {k: _face_keys(v, n) for k, v in cavity.items()}
    centroid = {k: x[np.unique(v)].mean(0) for k, v in cavity.items()}
    faces_all, opposite_all, tet_all = _cell_faces(cells)
    _, inverse, counts = np.unique(
        _face_keys(faces_all, n), return_inverse=True, return_counts=True
    )
    free = counts[inverse] == 1
    # The cap-lumen topology locates the vein independently of its wall material.
    wall_mask = np.isin(labels, (*WALL_LABELS, 40))
    wall_nodes = np.unique(cells[wall_mask])
    roots = []
    for sid in sorted(lids):
        cap = lids[sid]
        chamber = [
            k for k in ("RA", "LA") if np.isin(_face_keys(cap, n), cavity_keys.get(k, [])).all()
        ]
        if len(chamber) != 1:
            raise ValueError(f"vein cap {sid} is not a part of one atrial cavity surface")
        chamber = chamber[0]
        loop = _ordered_loop(cap, n)
        if not np.isin(loop, wall_nodes).all():
            raise ValueError(f"the rim of vein cap {sid} does not lie on atrial or vessel wall")
        # the cap's normal from the vector area of its loop (independent of how the disk is
        # triangulated), pointing away from the atrium; the cap's faces are wound to agree
        ring = x[loop]
        vector = 0.5 * np.cross(ring, np.roll(ring, -1, axis=0)).sum(0)
        out = _unit(vector)
        signed = _vector_area(cap, x) @ out  # a non-convex rim has faces of either sign
        cap_centre = (signed[:, None] * x[cap].mean(1)).sum(0) / signed.sum()
        if out @ (cap_centre - centroid[chamber]) < 0:
            out = -out
        cap_faces = np.ascontiguousarray(
            cap if _vector_area(cap, x).sum(0) @ out > 0 else cap[:, ::-1]
        )
        rim = _boundary_edges(cap_faces, n)
        rim_nodes = np.unique(rim)
        offset = x[rim_nodes] - cap_centre
        cover = float(np.linalg.norm(offset - np.outer(offset @ out, out), axis=1).max())
        # the tube behind the cap, by sections towards the atrium
        lateral = cavity[chamber]  # the cap closes the surface: a section cut by it is bounded
        helper = [0.0, 0.0, 1.0] if abs(out[2]) < 0.9 else [1.0, 0.0, 0.0]
        behind = float(((cap_centre - x[rim_nodes]) @ out).max())  # deepest rim node
        first = max(CAP_OFFSET_MM * 1e-3, behind + CAP_CLEARANCE_MM * 1e-3)
        sections, depths, reason = _march_tube(
            x, lateral, cap_centre, -out, cover, np.cross(out, helper), first
        )
        # Use the existing wall-annulus measurement for a tube and for an
        # atrial-wall opening. Only the fallback classifies the latter.
        wsel = wall_mask[tet_all] & free & np.isin(faces_all, rim_nodes).any(1)
        annulus = _outward(faces_all[wsel], opposite_all[wsel], x)
        if len(annulus):
            av = _vector_area(annulus, x)
            facing = av / np.linalg.norm(av, axis=1, keepdims=True).clip(1e-300)
            annulus = annulus[facing @ out >= PORT_FACING]
        if not len(sections) or depths[-1] < MIN_TUBE_LENGTH_MM * 1e-3:
            # Resolve wall backing using free, oriented original T4 faces.
            free_faces = _outward(faces_all[free], opposite_all[free], x)
            free_keys = _face_keys(free_faces, n)
            order = np.argsort(free_keys)
            boundary = (free_keys[order], free_faces[order], tet_all[free][order])
            root = _atrial_ostium(
                sid,
                chamber,
                cap_faces,
                rim,
                annulus,
                cap_centre,
                out,
                float(np.linalg.norm(vector)),
                x,
                lateral,
                boundary,
                labels,
                {
                    "stop": reason,
                    "sections": len(sections),
                    "cap_cover_radius_mm": cover * 1e3,
                    "cap_flatness_mm": float(np.abs(offset @ out).max() * 1e3),
                },
            )
            if root is None:
                raise MissingVeinTube(sid, reason, len(sections))
            roots.append(root)
            continue
        mouth, length = sections[-1], float(depths[-1])
        lid_nodes = np.asarray(list(dict.fromkeys(int(v) for v in mouth.nodes)), np.int64)
        if len(lid_nodes) < 6:
            raise ValueError(f"the mouth of the tube of vein cap {sid} has no ring of nodes")
        fan = np.array(
            [[lid_nodes[0], lid_nodes[i], lid_nodes[i + 1]] for i in range(1, len(lid_nodes) - 1)]
        )
        if _vector_area(fan, x).sum(0) @ -mouth.tangent < 0:  # wound into the lumen, to the cap
            fan = fan[:, ::-1]
        # the tube's nodes: cavity-surface nodes whose nearest section is within a step along
        # the tangent and a calibre and a half from its axis, with the arc from the mouth
        centres = np.array([s.centre for s in sections])
        tangents = np.array([s.tangent for s in sections])
        radii = np.array([s.radius for s in sections])
        candidates = np.setdiff1d(np.unique(lateral), rim_nodes)
        nearest = np.linalg.norm(x[candidates][:, None, :] - centres[None], axis=-1).argmin(1)
        rel = x[candidates] - centres[nearest]
        axial = (rel * tangents[nearest]).sum(1)
        radial = np.linalg.norm(rel - axial[:, None] * tangents[nearest], axis=1)
        keep = (np.abs(axial) <= 0.75 * MARCH_STEP_MM * 1e-3) & (
            radial <= 1.5 * radii[nearest] + 1e-3
        )
        nodes = np.concatenate([candidates[keep], rim_nodes])
        arc = np.concatenate([length - depths[nearest[keep]], np.full(len(rim_nodes), length)])
        order = np.argsort(nodes, kind="stable")
        angle = lambda a, b: float(np.degrees(np.arccos(np.clip(a @ b, -1.0, 1.0))))  # noqa: E731
        report = {
            "stop": reason,
            "sections": len(sections),
            "length_mm": length * 1e3,
            "calibre_cap_mm": float(radii[0] * 1e3),
            "calibre_mouth_mm": float(radii[-1] * 1e3),
            "cap_cover_radius_mm": cover * 1e3,
            "cap_flatness_mm": float(np.abs(offset @ out).max() * 1e3),
            "cap_axis_angle_deg": angle(out, _unit(centres[0] - centres[-1])),  # cap normal, chord
            "axis_bend_deg": angle(tangents[0], tangents[-1]),
        }
        roots.append(
            VeinRoot(
                sid, chamber, np.zeros(0, np.int64), nodes[order], np.ascontiguousarray(fan),
                mouth.centre, -mouth.tangent, mouth.area, cap_faces, cap_centre, out,
                float(np.linalg.norm(vector)), rim, annulus, np.clip(arc[order], 0.0, None),
                length, lid_nodes, LAYOUT_TUBES, centres[::-1].copy(), radii[::-1].copy(),
                (length - depths)[::-1].copy(), report,
            )
        )  # fmt: skip
    return roots


def roots_of(parts, positions=None):
    """The native vein roots of mesh ``parts`` at the reference positions (``positions`` when the
    parts carry none), or ``None`` when the mesh's veins are stubs; of the layouts ``roots`` and
    ``tubes`` (``VeinRoot.layout``). The roots are found once and
    kept with the parts (``derived``; ``native_exclusion.parts_without`` hands them on, so the
    mesh without its lumen tetrahedra still knows its roots)."""
    cached = parts.derived.get("vein_roots")
    if cached is not None:
        return cached
    cells = parts.cells.detach().cpu().numpy()
    labels = parts.labels.detach().cpu().numpy()
    lids = getattr(parts, "vein_lid_triangles", None)
    layout = LAYOUT_STUBS if not lids else vein_layout(cells, labels, lids, parts.node_count)
    if layout == LAYOUT_STUBS:
        return None
    ref = parts.reference_positions_m if parts.reference_positions_m is not None else positions
    x = ref.detach().cpu().numpy() if hasattr(ref, "detach") else np.asarray(ref)
    find = find_roots if layout == LAYOUT_ROOTS else find_tube_roots
    roots = find(cells, labels, x, lids, parts.cavity_triangles)
    parts.derived["vein_roots"] = roots
    return roots


# ------------------------------------------------------------------------ the tube's own axis
@dataclass
class Centreline:
    """Stations of one root: the node sets that carry them and their rest arcs.

    ``stations`` are lists of node ids (material nodes: they follow the beat), ``arc_mm`` the arc
    (rest, millimetres) of each station from the lid."""

    stations: list
    arc_mm: np.ndarray

    def at(self, positions_m):
        """Centers [F, K, 3] and calibre radii [F, K] (largest distance of a station's nodes from
        the axis through its center, along the local tangent; metres) of frames ``positions_m``
        [F, N, 3]."""
        p = np.asarray(positions_m, np.float64)
        centre = np.stack([p[:, s].mean(1) for s in self.stations], axis=1)
        tangent = np.gradient(centre, axis=1)
        tangent /= np.linalg.norm(tangent, axis=-1, keepdims=True).clip(1e-12)
        radius = np.zeros(centre.shape[:2])
        for k, s in enumerate(self.stations):
            rel = p[:, s] - centre[:, k, None]
            perp = rel - (rel * tangent[:, k, None]).sum(-1, keepdims=True) * tangent[:, k, None]
            radius[:, k] = np.linalg.norm(perp, axis=-1).max(1)
        return centre, radius


def centreline(root, step_mm=STATION_STEP_MM, end_gap_mm=1.2):
    """Stations every ``step_mm`` of arc from the lid to ``end_gap_mm`` short of the port.

    A station is the set of lumen nodes within half a step of its arc (at least four; the window
    widens until there are). The first station is the lid nodes themselves."""
    if root.is_atrial_ostium:
        raise ValueError("An atrial ostium has no native vessel centreline")
    arc_mm = root.arc * 1e3
    last = root.length_m * 1e3 - end_gap_mm
    wanted = np.arange(0.0, last + 1e-9, step_mm)
    stations, arcs = [], []
    for s in wanted:
        half = step_mm / 2
        while True:
            pick = np.nonzero(np.abs(arc_mm - s) <= half)[0]
            if len(pick) >= 4 or half > 4 * step_mm:
                break
            half *= 1.5
        if s == 0.0:
            pick = np.nonzero(arc_mm <= 1e-9)[0]
        stations.append(root.nodes[pick])
        arcs.append(float(arc_mm[pick].mean()))
    return Centreline(stations, np.asarray(arcs))
