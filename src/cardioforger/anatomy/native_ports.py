"""Native ports: where the simulated heart's vessel stubs end, and how they move.

Every great vessel of the anatomy model ends on a native stub of the simulated heart. A *port*
is the distal rim of that stub (the cut ring where the chest vessel must continue), a fixed set of
mesh nodes found once from the case topology; per frame its center, axis, in-plane axes, radius and
wall follow from the rim nodes. ``PortMotion`` objects for the vessel graph library are derived
from these frames relative to the pinned source frame.

Definition (``define_ports``; native metres, reference positions; geometry is only used for the
distal cut of the venous stubs, which the case leaves untagged):

* arteries ``aortic`` and ``pulmonary``: the native root (label 40) is hollow; its lumen is closed
  at the distal cut by the disc surface (176/177). The rim is the boundary loop of that disc, so it
  lies ON THE LUMEN and its area is the lumen area. The wall is the annulus of the label 40 tetra
  around it (boundary faces that touch the rim and face away from the heart).
* veins ``svc``, ``ivc`` and four ``pv_*``: each label 39 piece (connected tetra) is solid blood
  whose boundary is the OUTER wall of the stub; its lateral wall is declared as a band of
  ``wall_band_m`` inside it. The distal cut is the patch of its free faces (not shared with another
  label) that face away from the heart, ``normal . chord >= END_FACING`` with ``chord`` from the
  opening (faces shared with the closure, label 38) to the piece centroid, connected to the face
  reaching farthest along the chord. The rim is the boundary of that patch (an oblique or domed
  cut keeps a closed loop). Lumen radius = rim radius - band; wall = band (declared, not meshed).

Chambers come from the nearest cavity surface of the opening; two pieces at the right atrium and
four at the left atrium are required. **Naming rule:** ``superior`` is the unit vector from the
IVC to the SVC rim center (the SVC is the RA piece with the larger projection on the ventricles to
atria axis); ``left`` is the vector from the RA to the LV cavity centroid with its ``superior``
component removed; the two LA pieces with the smaller projection on ``left`` are right veins, the
others left veins; in each pair the larger projection on ``superior`` is the superior vein.

Per frame (``PortSet.measure``, batched over frames on the device): center = mean of the rim nodes;
axis = unit vector area of the rim loop (``1/2 sum x_a x x_b`` over the directed rim edges, which
point away from the heart by construction); in-plane axes follow the material through the
least-squares rigid fit (Kabsch) of the rim nodes to the reference frame; radius from the area of
the rim loop; ellipticity ``sqrt(l1/l2)`` of the in-plane second moments of the loop; wall as
above. ``PortFrames.motions`` gives ``PortMotion`` per frame relative to the reference frame.
"""

from dataclasses import dataclass, field

import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from cardioforger.anatomy import labels as codes
from cardioforger.anatomy.vessel_attachment import PortMotion
from cardioforger.anatomy.vessel_graph import PORT_NAMES

CLOSURE_LABEL = codes.NATIVE_PASSAGE_PROXIES[0] - codes.NATIVE_OFFSET
STUB_LABEL = codes.NATIVE_PASSAGE_PROXIES[1] - codes.NATIVE_OFFSET
ROOT_WALL_LABEL = codes.NATIVE_ROOT_WALL[0] - codes.NATIVE_OFFSET
END_FACING = 0.5
"""Minimum ``normal . chord`` of a venous stub face that belongs to its distal cut."""
ANNULUS_FACING = 0.5
"""Minimum ``normal . axis`` of an arterial root wall face that belongs to the distal annulus."""
ARTERIES = ("aortic", "pulmonary")
VEINS = ("svc", "ivc", "pv_rs", "pv_ri", "pv_ls", "pv_li")
OSTIA = ("left", "right")
SOURCE_LUMEN = "lumen"
SOURCE_OUTER = "outer"


# ------------------------------------------------------------------------ mesh helpers
def _arr(x, dtype=None):
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype)


def _tet_faces(cells):
    """Faces [4T,3], the opposite vertex [4T] and the tetra [4T] of every tetra face."""
    f = np.concatenate(
        [cells[:, [1, 2, 3]], cells[:, [0, 2, 3]], cells[:, [0, 1, 3]], cells[:, [0, 1, 2]]]
    )
    opposite = np.concatenate([cells[:, 0], cells[:, 1], cells[:, 2], cells[:, 3]])
    return f, opposite, np.tile(np.arange(len(cells)), 4)


def _face_key(faces, n):
    s = np.sort(faces, axis=1).astype(np.int64)
    return (s[:, 0] * n + s[:, 1]) * n + s[:, 2]


def _components(rows, n):
    """Connected component of each row (tetra or triangle); rows sharing a node join."""
    if not len(rows):
        return 0, np.zeros(0, int)
    index = np.repeat(np.arange(len(rows)), rows.shape[1])
    graph = coo_matrix((np.ones(len(index)), (index, rows.ravel())), shape=(len(rows), n)).tocsr()
    return connected_components(graph @ graph.T)


def _outward(faces, opposite, x):
    """Faces wound so that their normal points away from the ``opposite`` vertex."""
    a, b, c = x[faces[:, 0]], x[faces[:, 1]], x[faces[:, 2]]
    inward = (np.cross(b - a, c - a) * (x[opposite] - (a + b + c) / 3)).sum(1) > 0
    out = faces.copy()
    out[inward] = faces[inward][:, [0, 2, 1]]
    return out


def _vector_area(faces, x):
    a, b, c = x[faces[:, 0]], x[faces[:, 1]], x[faces[:, 2]]
    return 0.5 * np.cross(b - a, c - a).sum(0)


def _boundary_edges(faces, n):
    """Directed edges of oriented ``faces`` whose reverse is absent (the boundary loop)."""
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]).astype(np.int64)
    forward = edges[:, 0] * n + edges[:, 1]
    reverse = edges[:, 1] * n + edges[:, 0]
    return edges[~np.isin(forward, reverse)]


def _face_neighbours(faces, n):
    """Pairs of face indices that share an edge."""
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    key = np.sort(edges, axis=1).astype(np.int64)
    key = key[:, 0] * n + key[:, 1]
    owner = np.tile(np.arange(len(faces)), 3)
    order = np.argsort(key, kind="stable")
    same = key[order][1:] == key[order][:-1]
    return np.stack([owner[order][:-1][same], owner[order][1:][same]], 1)


def _unit(v):
    v = np.asarray(v, np.float64)
    return v / np.linalg.norm(v)


# ------------------------------------------------------------------------ definitions
@dataclass(frozen=True)
class PortSection:
    """One native port: rim, section and the properties fixed by the case topology."""

    name: str
    chamber: str
    source: str
    """``lumen`` (rim on the lumen, arteries) or ``outer`` (rim on the outer stub wall, veins)."""
    rim_nodes: np.ndarray
    rim_edges: np.ndarray
    """Directed rim edges [E,2]; their vector area points away from the heart."""
    declared_wall_m: float
    """Veins: declared wall band inside the rim. Arteries: 0 (the wall is measured)."""
    annulus_faces: np.ndarray
    """Arteries: outward oriented faces of the wall annulus [A,3]; empty for veins."""
    direction: np.ndarray
    """Unit stub direction (opening to rim) at the reference positions."""
    piece_nodes: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    """Nodes of the stub piece (veins) or lateral lumen (arteries), for reference."""


@dataclass(frozen=True)
class OstiumPatch:
    """A coronary ostium on the aortic root lumen: a surface patch plus the template point."""

    name: str
    faces: np.ndarray
    """Lumen surface triangles of the patch, wound with the normal pointing out of the lumen."""
    triangle: np.ndarray
    """Nodes of the triangle holding the template point."""
    barycentric: np.ndarray
    point_m: np.ndarray
    """Template ostium (reference positions)."""
    surface_gap_m: float
    """Distance from the template point to the lumen surface at the reference positions."""
    radius_m: float


def name_veins(rim_centres, chambers, ventricle_atrium, left_hint):
    """Anatomical names of the six venous pieces (the rule in the module docstring).

    ``rim_centres`` [6,3] and ``chambers`` (``RA``/``LA`` each) per piece; ``ventricle_atrium`` is
    the vector from the ventricles to the atria centroids, ``left_hint`` the vector from the RA to
    the LV centroid. Returns ``(names, report)`` with the axes and the separations (metres) that
    decide each assignment.
    """
    c = np.asarray(rim_centres, np.float64)
    ra = [i for i, ch in enumerate(chambers) if ch == "RA"]
    la = [i for i, ch in enumerate(chambers) if ch == "LA"]
    if len(ra) != 2 or len(la) != 4:
        raise ValueError(f"expected 2 stubs at the RA and 4 at the LA, got {len(ra)} and {len(la)}")
    up0 = _unit(ventricle_atrium)
    ivc, svc = sorted(ra, key=lambda i: c[i] @ up0)
    superior = _unit(c[svc] - c[ivc])
    left = np.asarray(left_hint, np.float64)
    left = _unit(left - (left @ superior) * superior)
    posterior = np.cross(superior, left)
    by_left = sorted(la, key=lambda i: c[i] @ left)
    names = [""] * 6
    names[svc], names[ivc] = "svc", "ivc"
    separation = {}
    for pair, side in ((by_left[:2], "r"), (by_left[2:], "l")):
        low, high = sorted(pair, key=lambda i: c[i] @ superior)
        names[high], names[low] = f"pv_{side}s", f"pv_{side}i"
        separation[f"pv_{side}_superior_gap_m"] = float((c[high] - c[low]) @ superior)
    separation["left_right_gap_m"] = float((c[by_left[2]] - c[by_left[1]]) @ left)
    separation["left_right_spread_m"] = [
        float(abs((c[by_left[1]] - c[by_left[0]]) @ left)),
        float(abs((c[by_left[3]] - c[by_left[2]]) @ left)),
    ]
    report = {
        "rule": (
            "superior = unit(SVC - IVC rim centres), SVC = RA piece with the larger projection on "
            "(atria - ventricles centroid); left = RA->LV centroid vector minus its superior "
            "component; LA pieces with the smaller left projection are right veins; the larger "
            "superior projection within a side is the superior vein"
        ),
        "superior": superior.tolist(),
        "left": left.tolist(),
        "posterior": posterior.tolist(),
        **separation,
    }
    return names, report


def _stub_pieces(cells, labels, x, n, cavity_nodes):
    """Venous pieces: opening, free faces, chamber, in the order of their first tetra."""
    stub_cells = cells[labels == STUB_LABEL]
    if not len(stub_cells):
        raise ValueError("the mesh has no label 39 vessel stub")
    others = cells[labels != STUB_LABEL]
    other_faces, _, _ = _tet_faces(others)
    other_keys = _face_key(other_faces, n)
    count, piece = _components(stub_cells, n)
    faces, opposite, tet = _tet_faces(stub_cells)
    keys = _face_key(faces, n)
    _, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)
    single = counts[inverse] == 1
    shared = np.isin(keys, other_keys)
    faces = _outward(faces, opposite, x)
    pieces = []
    for k in range(count):
        mine = piece[tet] == k
        opening = faces[mine & single & shared]
        free = faces[mine & single & ~shared]
        if not len(opening) or not len(free):
            raise ValueError("a label 39 piece has no identifiable opening or free surface")
        nodes = np.unique(stub_cells[piece == k])
        opening_points = x[np.unique(opening)]
        distance = {
            name: float(cKDTree(x[ids]).query(opening_points)[0].min())
            for name, ids in cavity_nodes.items()
            if name in ("RA", "LA")
        }
        pieces.append(
            {
                "nodes": nodes,
                "opening": opening,
                "free": free,
                "chamber": min(distance, key=distance.get),
            }
        )
    return pieces


def _distal_cut(free, opening, nodes, x, n):
    """Distal cut patch of a venous piece: ``(faces, chord)``."""
    chord = _unit(x[nodes].mean(0) - x[np.unique(opening)].mean(0))
    a, b, c = x[free[:, 0]], x[free[:, 1]], x[free[:, 2]]
    cross = np.cross(b - a, c - a)
    normal = cross / np.linalg.norm(cross, axis=1, keepdims=True).clip(1e-300)
    facing = normal @ chord >= END_FACING
    if not facing.any():
        raise ValueError("a venous stub has no distal cut facing away from the heart")
    reach = ((a + b + c) / 3) @ chord
    seed = np.nonzero(facing)[0][np.argmax(reach[facing])]
    pairs = _face_neighbours(free, n)
    pairs = pairs[facing[pairs[:, 0]] & facing[pairs[:, 1]]]
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(free),) * 2)
    _, part = connected_components(graph, directed=False)
    return free[part == part[seed]], chord


def _arterial_section(name, lumen, cells, labels, x, n):
    disc = _arr(lumen.distal_triangles, np.int64)
    proximal = _arr(lumen.proximal_triangles, np.int64)
    lateral = _arr(lumen.lateral_triangles, np.int64)
    direction = _unit(x[disc].mean((0, 1)) - x[proximal].mean((0, 1)))
    vector = _vector_area(disc, x)
    if vector @ direction < 0:
        disc = disc[:, [0, 2, 1]]
    rim = _boundary_edges(disc, n)
    rim_nodes = np.unique(rim)
    # Wall annulus: free faces of the root wall tetra that touch the rim and face away.
    wall = cells[labels == ROOT_WALL_LABEL]
    faces, opposite, _ = _tet_faces(wall)
    keys = _face_key(faces, n)
    all_keys, all_counts = np.unique(_face_key(_tet_faces(cells)[0], n), return_counts=True)
    boundary = np.isin(keys, all_keys[all_counts == 1])  # on the mesh boundary
    touches = np.isin(faces, rim_nodes).any(1)
    lumen_keys = _face_key(lateral, n)
    candidates = boundary & touches & ~np.isin(keys, lumen_keys)
    faces = _outward(faces[candidates], opposite[candidates], x)
    a, b, c = x[faces[:, 0]], x[faces[:, 1]], x[faces[:, 2]]
    cross = np.cross(b - a, c - a)
    facing = (cross / np.linalg.norm(cross, axis=1, keepdims=True).clip(1e-300)) @ direction
    annulus = faces[facing >= ANNULUS_FACING]
    return PortSection(
        name,
        "LV" if name == "aortic" else "RV",
        SOURCE_LUMEN,
        rim_nodes,
        rim,
        0.0,
        annulus,
        direction,
        np.unique(lateral),
    )


def define_ports(
    cells,
    labels,
    reference_m,
    cavity_triangles,
    arterial_lumens,
    *,
    wall_band_m,
    ostium_spec=None,
    ostium_axes=None,
    vein_roots=None,
):
    """Ports of one native case (all inputs are the case topology; reference positions in metres).

    ``cavity_triangles`` maps ``LV``, ``RV``, ``RA``, ``LA`` to their surface triangles,
    ``arterial_lumens`` maps ``aortic`` and ``pulmonary`` to objects with ``distal_triangles``,
    ``proximal_triangles`` and ``lateral_triangles``, ``wall_band_m`` is the declared wall band of
    the label 39 stub. ``ostium_spec`` optionally gives the coronary ostia (see ``define_ostia``);
    ``ostium_axes`` their anatomical axes (default: the ones of the naming rule).

    ``vein_roots`` (``imaging.native_vein_roots.VeinRoot`` list) replaces the stubs: a mesh whose
    veins are native roots has no label-38 closure and no stub whose distal cut faces along a
    chord. The port of a root is the free distal patch of its lumen piece (a ring on the lumen, like
    the arteries' rim, so ``SOURCE_LUMEN``), its axis the unit area vector of that patch, its wall
    the annulus of the tube-wall faces around it.
    """
    cells, labels = _arr(cells, np.int64), _arr(labels).astype(np.int64)
    x = _arr(reference_m, np.float64)
    n = len(x)
    cavity = {k: np.unique(_arr(v, np.int64)) for k, v in cavity_triangles.items()}
    centroid = {k: x[v].mean(0) for k, v in cavity.items()}
    if vein_roots is None:
        pieces = _stub_pieces(cells, labels, x, n, cavity)
    else:
        pieces = [{"nodes": r.nodes, "chamber": r.chamber} for r in vein_roots]
    sections = {}
    for name in ARTERIES:
        if name not in arterial_lumens:
            raise ValueError(f"the case has no native {name} lumen port")
        sections[name] = _arterial_section(name, arterial_lumens[name], cells, labels, x, n)
    rims = []
    if vein_roots is None:
        for piece in pieces:
            patch, chord = _distal_cut(piece["free"], piece["opening"], piece["nodes"], x, n)
            edges = _boundary_edges(patch, n)
            rims.append((patch, edges, chord))
    else:
        rims = [(r.port_faces, r.rim_edges, r.port_normal) for r in vein_roots]
    centres = np.array([x[np.unique(e)].mean(0) for _, e, _ in rims])
    atria = 0.5 * (centroid["RA"] + centroid["LA"]) - 0.5 * (centroid["LV"] + centroid["RV"])
    names, naming = name_veins(
        centres, [p["chamber"] for p in pieces], atria, centroid["LV"] - centroid["RA"]
    )
    for index, (piece, (patch, edges, chord), name) in enumerate(
        zip(pieces, rims, names, strict=True)
    ):
        direction = _unit(chord)
        vector = _vector_area(patch, x)
        if vector @ direction < 0:  # winding is outward by construction; guard the sign
            edges = edges[:, ::-1]
        root = None if vein_roots is None else vein_roots[index]
        sections[name] = PortSection(
            name,
            piece["chamber"],
            SOURCE_OUTER if root is None else SOURCE_LUMEN,
            np.unique(edges),
            edges,
            float(wall_band_m) if root is None else 0.0,
            np.zeros((0, 3), np.int64) if root is None else root.annulus_faces,
            direction,
            piece["nodes"],
        )
    ordered = tuple(sections[p] for p in PORT_NAMES)
    ostia = ()
    if ostium_spec is not None:
        ostia = define_ostia(
            ostium_spec,
            arterial_lumens["aortic"],
            x,
            ostium_axes or {k: naming[k] for k in ("superior", "left", "posterior")},
            n,
        )
    return PortSet(ordered, ostia, naming, {k: v.tolist() for k, v in centroid.items()})


def define_ostia(spec, aortic_lumen, x, axes, n):
    """Coronary ostia as lumen surface patches, placed exactly as the coronary template does.

    ``spec`` maps ``left`` and ``right`` to ``height_fraction`` (of the root from the proximal
    end to the distal disc center), ``toward`` (weights on the anatomical axes ``left``,
    ``posterior``, ``superior``) and ``radius_m`` (lumen radius of the coronary at its origin, the
    patch radius). The template point is ``proximal + h (disc center - proximal) + R toward_perp``
    with ``R`` the lumen radius of the distal disc; the patch is the lumen triangles whose center is
    within the radius of the point projected onto the surface (at least the nearest triangle).
    """
    disc = _arr(aortic_lumen.distal_triangles, np.int64)
    lateral = _arr(aortic_lumen.lateral_triangles, np.int64)
    tri = x[disc]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(cross, axis=1) / 2
    axis = _unit(cross.sum(0))
    centre = (area[:, None] * tri.mean(1)).sum(0) / area.sum()
    proximal_ref = x[_arr(aortic_lumen.proximal_triangles, np.int64)].mean((0, 1))
    if axis @ (centre - proximal_ref) < 0:
        axis = -axis
    radius = float(np.sqrt(area.sum() / np.pi))
    stub = x[np.unique(lateral)]
    from cardioforger.anatomy.aortic_root import long_root_frame

    long_root = long_root_frame(x, aortic_lumen)  # None for a stub: the lines below as before
    if long_root is not None:
        stub, axis = long_root["stub_points"], long_root["axis"]
        centre, radius = long_root["centre"], long_root["radius_m"]
    proj = stub @ axis
    proximal = stub[proj <= proj.min() + 0.0025].mean(0)
    # lumen triangles wound outward from the lumen axis
    lat = x[lateral]
    mid = lat.mean(1)
    normal = np.cross(lat[:, 1] - lat[:, 0], lat[:, 2] - lat[:, 0])
    radial = (mid - proximal) - np.outer((mid - proximal) @ axis, axis)
    flip = (normal * radial).sum(1) < 0
    lateral = lateral.copy()
    lateral[flip] = lateral[flip][:, [0, 2, 1]]
    out = []
    for side in OSTIA:
        s = spec[side]
        point_axis = proximal + s["height_fraction"] * (centre - proximal)
        toward = sum(float(w) * np.asarray(axes[a]) for a, w in s["toward"].items())
        toward = toward - (toward @ axis) * axis
        toward = _unit(toward)
        point = point_axis + radius * toward
        face, bary, closest = _closest_on_triangles(point, x, lateral)
        near = np.linalg.norm(x[lateral].mean(1) - closest, axis=1) <= s["radius_m"]
        near[face] = True
        out.append(
            OstiumPatch(
                f"{side}_ostium",
                lateral[near],
                lateral[face],
                bary,
                point,
                float(np.linalg.norm(point - closest)),
                float(s["radius_m"]),
            )
        )
    return tuple(out)


def _closest_on_triangles(p, x, faces):
    """Triangle, barycentric coordinates and point of the surface point nearest to ``p``."""
    a, b, c = (x[faces[:, i]] for i in range(3))
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = (ab * ap).sum(1), (ac * ap).sum(1)
    bp, cp = p - b, p - c
    d3, d4 = (ab * bp).sum(1), (ac * bp).sum(1)
    d5, d6 = (ab * cp).sum(1), (ac * cp).sum(1)
    # Ericson, Real-Time Collision Detection 5.1.5, vectorized over triangles
    out = np.zeros((len(faces), 3))
    for i in range(len(faces)):
        out[i] = _closest_triangle_bary(d1[i], d2[i], d3[i], d4[i], d5[i], d6[i])
    point = (out[:, :, None] * np.stack([a, b, c], 1)).sum(1)
    dist = np.linalg.norm(point - p, axis=1)
    i = int(np.argmin(dist))
    return i, out[i], point[i]


def _closest_triangle_bary(d1, d2, d3, d4, d5, d6):
    if d1 <= 0 and d2 <= 0:
        return np.array([1.0, 0, 0])
    if d3 >= 0 and d4 <= d3:
        return np.array([0, 1.0, 0])
    vc = d1 * d4 - d3 * d2
    if vc <= 0 and d1 >= 0 and d3 <= 0:
        v = d1 / (d1 - d3)
        return np.array([1 - v, v, 0])
    if d6 >= 0 and d5 <= d6:
        return np.array([0, 0, 1.0])
    vb = d5 * d2 - d1 * d6
    if vb <= 0 and d2 >= 0 and d6 <= 0:
        w = d2 / (d2 - d6)
        return np.array([1 - w, 0, w])
    va = d3 * d6 - d5 * d4
    if va <= 0 and (d4 - d3) >= 0 and (d5 - d6) >= 0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        return np.array([0, 1 - w, w])
    denom = 1.0 / (va + vb + vc)
    v, w = vb * denom, vc * denom
    return np.array([1 - v - w, v, w])


def define_ports_from_parts(parts, ostia=True):
    """``define_ports`` for a ``MeshParts`` of the imaging loader (``imaging.inputs.load_inputs``).

    The ostia use the default coronary template spec (``scene_coronaries_default.json``) and the
    first-segment lumen radius of its left main and RCA.
    """
    spec = None
    if ostia:
        from cardioforger.imaging.scene import coronaries

        template = coronaries.load_coronary_spec()
        spec = {
            side: {
                **template.ostia[side],
                "radius_m": float(
                    template.vessels["left_main" if side == "left" else "rca"]["radius_m"][0]
                ),
            }
            for side in OSTIA
        }
    lumens = getattr(parts, "native_arterial_lumens", None) or {}
    from cardioforger.imaging import native_vein_roots

    roots = native_vein_roots.roots_of(parts)
    axes = None
    if ostia:
        # the axes the coronary template itself uses, so the ostia coincide with its origins
        from cardioforger.imaging.scene import vessels

        found = vessels.find_anchors(parts, parts.reference_positions_m, 0.0025)[1]
        axes = {k: np.asarray(v, np.float64) for k, v in found.items()}
    return define_ports(
        _arr(parts.cells),
        _arr(parts.labels),
        _arr(parts.reference_positions_m),
        {k: _arr(v) for k, v in parts.cavity_triangles.items()},
        lumens,
        wall_band_m=parts.wall_band_m[STUB_LABEL] if roots is None else 0.0,
        ostium_spec=spec,
        ostium_axes=axes,
        vein_roots=roots,
    )


# ------------------------------------------------------------------------ the port set
@dataclass(frozen=True, eq=False)
class PortSet:
    """The eight ports (``PORT_NAMES`` order) and two ostia of one native case."""

    sections: tuple
    ostia: tuple
    naming: dict
    cavity_centroids_m: dict

    def __post_init__(self):
        if tuple(s.name for s in self.sections) != PORT_NAMES:
            raise ValueError(f"sections must be {PORT_NAMES} in that order")
        ids = [s.rim_nodes for s in self.sections] + [
            s.annulus_faces.ravel() for s in self.sections
        ]
        ids += [o.faces.ravel() for o in self.ostia] + [o.triangle for o in self.ostia]
        nodes = np.unique(np.concatenate([np.asarray(i, np.int64).ravel() for i in ids]))
        object.__setattr__(self, "nodes", nodes)

    @property
    def names(self):
        return tuple(s.name for s in self.sections)

    def section(self, name):
        return self.sections[PORT_NAMES.index(name)]

    def select(self, positions):
        """The rows of full-mesh ``positions`` [..., N, 3] that the ports need."""
        return np.asarray(positions)[..., self.nodes, :]

    def read(self, record, start=0, stop=None):
        """Times and node table positions [F, len(nodes), 3] of a beat record's steps."""
        times, rows = [], []
        for step in record.iter_arrays(("position",), start=start, stop=stop):
            times.append(float(step["time_s"]))
            rows.append(np.asarray(step["position"], np.float64)[self.nodes])
        return np.array(times), np.stack(rows)

    def _local(self, ids):
        return np.searchsorted(self.nodes, ids)

    def _pack(self, device):
        cached = self.__dict__.get("_packed", {})
        if str(device) in cached:
            return cached[str(device)]
        p = len(self.sections)
        kmax = max(len(s.rim_nodes) for s in self.sections)
        emax = max(len(s.rim_edges) for s in self.sections)
        amax = max(max(len(s.annulus_faces) for s in self.sections), 1)
        rim = np.zeros((p, kmax), np.int64)
        rim_m = np.zeros((p, kmax), bool)
        edge = np.zeros((p, emax, 2), np.int64)
        edge_m = np.zeros((p, emax), bool)
        ann = np.zeros((p, amax, 3), np.int64)
        ann_m = np.zeros((p, amax), bool)
        for i, s in enumerate(self.sections):
            k, e, a = len(s.rim_nodes), len(s.rim_edges), len(s.annulus_faces)
            rim[i, :k], rim_m[i, :k] = self._local(s.rim_nodes), True
            edge[i, :e], edge_m[i, :e] = self._local(s.rim_edges), True
            ann[i, :a], ann_m[i, :a] = self._local(s.annulus_faces), True
        t = lambda a, dtype=None: torch.as_tensor(a, device=device, dtype=dtype)  # noqa: E731
        packed = {
            "rim": t(rim),
            "rim_mask": t(rim_m),
            "edge": t(edge),
            "edge_mask": t(edge_m),
            "annulus": t(ann),
            "annulus_mask": t(ann_m),
            "wall": t([s.declared_wall_m for s in self.sections], torch.float64),
            "is_artery": t([s.source == SOURCE_LUMEN for s in self.sections]),
            "direction": t(np.array([s.direction for s in self.sections]), torch.float64),
        }
        if self.ostia:
            m = max(len(o.faces) for o in self.ostia)
            of = np.zeros((len(self.ostia), m, 3), np.int64)
            om = np.zeros((len(self.ostia), m), bool)
            for i, o in enumerate(self.ostia):
                of[i, : len(o.faces)], om[i, : len(o.faces)] = self._local(o.faces), True
            packed.update(
                ostium_faces=t(of),
                ostium_mask=t(om),
                ostium_triangle=t(self._local(np.array([o.triangle for o in self.ostia]))),
                ostium_bary=t(np.array([o.barycentric for o in self.ostia]), torch.float64),
            )
        self.__dict__.setdefault("_packed", {})[str(device)] = packed
        return packed

    def measure(self, positions, reference, *, device="cuda:0", dtype=torch.float64):
        """Frames [F] of the ports for ``positions`` [F, len(nodes), 3] against ``reference``
        [len(nodes), 3] (the pinned source frame; metres), batched on ``device``."""
        pk = self._pack(device)
        x = torch.as_tensor(np.asarray(positions), dtype=dtype, device=device)
        ref = torch.as_tensor(np.asarray(reference), dtype=dtype, device=device)
        if x.ndim != 3 or x.shape[1:] != (len(self.nodes), 3) or ref.shape != (len(self.nodes), 3):
            raise ValueError("positions must be [F, len(nodes), 3] and reference [len(nodes), 3]")
        sup = torch.as_tensor(np.asarray(self.naming["superior"]), dtype=dtype, device=device)
        left = torch.as_tensor(np.asarray(self.naming["left"]), dtype=dtype, device=device)
        frames = _measure(pk, x, ref, sup, left, len(self.ostia) > 0)
        reference_frame = _measure(pk, ref[None], ref, sup, left, len(self.ostia) > 0)
        frames["wall_declared"] = pk["wall"]
        return PortFrames(
            self.names, "m", {k: v for k, v in frames.items()}, _single(reference_frame)
        )


def _single(frame):
    return {k: v[0] if v.dim() > 0 and v.shape[0] == 1 else v for k, v in frame.items()}


def _batched_polygon_moments(a, b, mask):
    """Length, centroid and second-moment tensor of polylines given as directed edges ``a`` -> ``b``
    ([..., E, 3] ends, ``mask`` [..., E]); moments are about the centroid."""
    length = (b - a).norm(dim=-1) * mask
    total = length.sum(-1).clamp_min(1e-300)
    mid = 0.5 * (a + b)
    centre = (length[..., None] * mid).sum(-2) / total[..., None]
    a, b = a - centre[..., None, :], b - centre[..., None, :]
    outer = lambda u, v: u[..., :, None] * v[..., None, :]  # noqa: E731
    second = (length / 3)[..., None, None] * (outer(a, a) + outer(b, b))
    second = second + (length / 6)[..., None, None] * (outer(a, b) + outer(b, a))
    return total, centre, second.sum(-3) / total[..., None, None]


def _kabsch(p0, p, mask):
    """Rotation [..,3,3] with ``p - mean(p) ~ R (p0 - mean(p0))`` (rows masked)."""
    w = mask[..., None].to(p.dtype)
    n = w.sum(-2).clamp_min(1.0)
    q0 = (p0 - (p0 * w).sum(-2, keepdim=True) / n[..., None]) * w
    q = (p - (p * w).sum(-2, keepdim=True) / n[..., None]) * w
    h = q0.transpose(-1, -2) @ q  # [..,3,3], H = sum q0 q^T
    u, _, vh = torch.linalg.svd(h)
    r = vh.transpose(-1, -2) @ u.transpose(-1, -2)
    sign = torch.sign(torch.linalg.det(r))
    fix = torch.diag_embed(torch.stack([torch.ones_like(sign), torch.ones_like(sign), sign], -1))
    return vh.transpose(-1, -2) @ fix @ u.transpose(-1, -2)


def _measure(pk, x, ref, sup, left, with_ostia):
    """Everything per frame and port; ``x`` [F,N,3], ``ref`` [N,3] (shared node table)."""
    f = x.shape[0]
    p = pk["rim"].shape[0]
    rim = pk["rim"]
    rim_m = pk["rim_mask"]
    pos = x[:, rim]  # [F,P,K,3]
    pos0 = ref[rim]  # [P,K,3]
    w = rim_m[None, :, :, None].to(x.dtype)
    count = rim_m.sum(-1).to(x.dtype)
    centre = (pos * w).sum(2) / count[None, :, None]
    centre0 = (pos0 * rim_m[..., None]).sum(1) / count[:, None]

    # vector area of the rim loop from its directed edges, about the center (translation invariant)
    ea = x[:, pk["edge"][..., 0].reshape(-1)].reshape(f, p, -1, 3)
    eb = x[:, pk["edge"][..., 1].reshape(-1)].reshape(f, p, -1, 3)
    em = pk["edge_mask"][None, :, :, None].to(x.dtype)
    ca, cb = (ea - centre[:, :, None]) * em, (eb - centre[:, :, None]) * em
    vec = 0.5 * torch.cross(ca, cb, dim=-1).sum(2)
    area = vec.norm(dim=-1)
    normal = vec / area[..., None].clamp_min(1e-300)
    # reference frame quantities
    ea0 = ref[pk["edge"][..., 0]]
    eb0 = ref[pk["edge"][..., 1]]
    em0 = pk["edge_mask"][..., None].to(x.dtype)
    vec0 = 0.5 * torch.cross(
        (ea0 - centre0[:, None]) * em0, (eb0 - centre0[:, None]) * em0, dim=-1
    ).sum(1)
    normal0 = vec0 / vec0.norm(dim=-1, keepdim=True).clamp_min(1e-300)
    # in-plane axis at the reference: the superior axis (the left axis where it is parallel)
    pick = torch.where(((normal0 @ sup).abs() > 0.95)[:, None], left[None], sup[None])
    e10 = pick - (pick * normal0).sum(-1, keepdim=True) * normal0
    e10 = e10 / e10.norm(dim=-1, keepdim=True).clamp_min(1e-300)
    # rigid fit of the rim nodes to the reference rim
    rot = _kabsch(pos0[None].expand(f, -1, -1, -1), pos, rim_m[None].expand(f, -1, -1))
    e1 = (rot @ e10[None, :, :, None])[..., 0]
    e1 = e1 - (e1 * normal).sum(-1, keepdim=True) * normal
    e1 = e1 / e1.norm(dim=-1, keepdim=True).clamp_min(1e-300)
    e2 = torch.cross(normal, e1, dim=-1)
    axes = torch.stack([e1, e2, normal], -1)  # columns e1, e2, axis
    # radius: area of the rim loop
    r_rim = torch.sqrt(area / torch.pi)
    # in-plane second moments -> ellipticity; out of plane scatter -> planarity
    _, _, second = _batched_polygon_moments(ca, cb, pk["edge_mask"][None].expand(f, -1, -1))
    m1 = torch.einsum("fpij,fpi->fpj", second, e1)  # second @ e1
    s11 = (m1 * e1).sum(-1)
    s12 = (m1 * e2).sum(-1)
    s22 = (torch.einsum("fpij,fpi->fpj", second, e2) * e2).sum(-1)
    tr, det = s11 + s22, s11 * s22 - s12**2
    disc = torch.sqrt(((tr / 2) ** 2 - det).clamp_min(0))
    l1, l2 = tr / 2 + disc, (tr / 2 - disc).clamp_min(1e-300)
    ellipticity = torch.sqrt(l1 / l2)
    offset = ((pos - centre[:, :, None]) * normal[:, :, None]).sum(-1)
    planarity = torch.sqrt((offset**2 * rim_m[None]).sum(-1) / count[None])
    # wall of the arteries: annulus area projected on the axis
    face = pk["annulus"]
    fa = x[:, face[..., 0].reshape(-1)].reshape(f, p, -1, 3)
    fb = x[:, face[..., 1].reshape(-1)].reshape(f, p, -1, 3)
    fc = x[:, face[..., 2].reshape(-1)].reshape(f, p, -1, 3)
    fm = pk["annulus_mask"][None, :, :, None].to(x.dtype)
    ann_vec = 0.5 * (torch.cross(fb - fa, fc - fa, dim=-1) * fm).sum(2)
    ann_area = (ann_vec * normal).sum(-1).clamp_min(0)
    r_outer_artery = torch.sqrt((area + ann_area) / torch.pi)
    is_artery = pk["is_artery"][None]
    wall = torch.where(is_artery, r_outer_artery - r_rim, pk["wall"][None].expand(f, -1))
    r_lumen = torch.where(is_artery, r_rim, r_rim - pk["wall"][None])
    # non-rigid residual of the rim nodes (rigid, and rigid plus radial scale about the axis)
    mean0 = centre0[None, :, None]
    q0 = pos0[None] - mean0
    pred = (rot[:, :, None] @ q0[..., None])[..., 0] + centre[:, :, None]
    err = (pos - pred) * w
    res_rigid = torch.sqrt((err**2).sum((-1, -2)) / count[None])
    s = (r_rim / _reference_radius(pk, ref, centre0, normal0, vec0))[:, :, None, None]
    para = (q0 * normal0[None, :, None]).sum(-1, keepdim=True) * normal0[None, :, None]
    q_scaled = para + s * (q0 - para)
    pred_s = (rot[:, :, None] @ q_scaled[..., None])[..., 0] + centre[:, :, None]
    res_scaled = torch.sqrt((((pos - pred_s) * w) ** 2).sum((-1, -2)) / count[None])
    out = {
        "centre": centre,
        "axes": axes,
        "area": area,
        "radius_rim": r_rim,
        "radius_lumen": r_lumen,
        "wall": wall,
        "ellipticity": ellipticity,
        "planarity_rms": planarity,
        "rigid_rotation": rot,
        "residual_rigid": res_rigid,
        "residual_rigid_scaled": res_scaled,
        "centre_ref": centre0,
    }
    if with_ostia:
        out.update(_measure_ostia(pk, x))
    return out


def _reference_radius(pk, ref, centre0, normal0, vec0):
    return torch.sqrt(vec0.norm(dim=-1) / torch.pi)[None]


def _measure_ostia(pk, x):
    f = x.shape[0]
    tri = pk["ostium_triangle"]  # [2,3]
    corner = x[:, tri.reshape(-1)].reshape(f, tri.shape[0], 3, 3)
    point = (corner * pk["ostium_bary"][None, :, :, None]).sum(2)
    face = pk["ostium_faces"]
    a = x[:, face[..., 0].reshape(-1)].reshape(f, face.shape[0], -1, 3)
    b = x[:, face[..., 1].reshape(-1)].reshape(f, face.shape[0], -1, 3)
    c = x[:, face[..., 2].reshape(-1)].reshape(f, face.shape[0], -1, 3)
    m = pk["ostium_mask"][None, :, :, None].to(x.dtype)
    vec = 0.5 * (torch.cross(b - a, c - a, dim=-1) * m).sum(2)
    area = (0.5 * torch.cross(b - a, c - a, dim=-1).norm(dim=-1) * m[..., 0]).sum(-1)
    return {
        "ostium_point": point,
        "ostium_normal": vec / vec.norm(dim=-1, keepdim=True).clamp_min(1e-300),
        "ostium_area": area,
    }


# ------------------------------------------------------------------------ frames and motions
def _min_rotation(u, v):
    """Smallest rotation matrices taking unit ``u`` [...,3] to ``v``."""
    c = (u * v).sum(-1)
    w = torch.cross(u, v, dim=-1)
    k = torch.zeros((*u.shape[:-1], 3, 3), dtype=u.dtype, device=u.device)
    k[..., 0, 1], k[..., 0, 2], k[..., 1, 0] = -w[..., 2], w[..., 1], w[..., 2]
    k[..., 1, 2], k[..., 2, 0], k[..., 2, 1] = -w[..., 0], -w[..., 1], w[..., 0]
    eye = torch.eye(3, dtype=u.dtype, device=u.device)
    return eye + k + (k @ k) / (1.0 + c).clamp_min(1e-12)[..., None, None]


@dataclass(frozen=True, eq=False)
class PortFrames:
    """Port frames of F frames (tensors [F,P,...]) and of the reference frame ([P,...]).

    ``unit`` is ``m`` (native) or ``mm`` (chest). ``axes`` columns are ``e1``, ``e2`` and the
    axis pointing away from the heart.
    """

    names: tuple
    unit: str
    data: dict
    reference: dict

    @property
    def n_frames(self):
        return self.data["centre"].shape[0]

    def to_chest_mm(self, native_to_volume, position=None):
        """Frames in chest millimetres through a similarity ``native_to_volume(points_m)``.

        ``native_to_volume`` is ``AnatomicalModel.native_to_volume`` bound to a position
        (``lambda p: model.native_to_volume(p, "ct_mr")``); it must be a rigid transform with a
        uniform scale (checked). Centers map through it, axes through its rotation, lengths scale.
        """
        if self.unit != "m":
            raise ValueError("frames are already converted")
        probe = np.zeros((5, 3))
        probe[1:4] = np.eye(3) * 0.1
        probe[4] = (0.037, -0.021, 0.013)
        mapped = np.asarray(native_to_volume(probe), np.float64)
        linear = (mapped[1:4] - mapped[0]).T / 0.1
        determinant = float(np.linalg.det(linear))
        if not determinant > 0.0:  # a mirror or a collapse is orthogonal up to scale but not rigid
            raise ValueError("native_to_volume is not a similarity transform")
        scale = float(np.cbrt(determinant))
        rotation = linear / scale
        if np.abs(rotation @ rotation.T - np.eye(3)).max() > 1e-6 or np.abs(
            mapped[4] - (linear @ probe[4] + mapped[0])
        ).max() > 1e-6 * max(scale, 1.0):
            raise ValueError("native_to_volume is not a similarity transform")
        dev = self.data["centre"].device
        q = torch.as_tensor(rotation, dtype=torch.float64, device=dev)
        b = torch.as_tensor(mapped[0], dtype=torch.float64, device=dev)

        def apply(d):
            out = dict(d)
            for k in ("centre", "centre_ref", "ostium_point"):
                if k in d:
                    out[k] = scale * (d[k] @ q.T) + b
            if "axes" in d:
                out["axes"] = q @ d["axes"]
            if "ostium_normal" in d:
                out["ostium_normal"] = d["ostium_normal"] @ q.T
            if "rigid_rotation" in d:
                out["rigid_rotation"] = q @ d["rigid_rotation"] @ q.T
            for k in ("radius_rim", "radius_lumen", "wall", "planarity_rms", "wall_declared"):
                if k in d:
                    out[k] = d[k] * scale
            for k in ("residual_rigid", "residual_rigid_scaled"):
                out[k] = d[k] * scale
            for k in ("area", "ostium_area"):
                if k in d:
                    out[k] = d[k] * scale**2
            return out

        return PortFrames(self.names, "mm", apply(self.data), apply(self.reference))

    # ---------------------------------------------------------------------- derived series
    def swing_deg(self):
        """Angle between the axis and the reference axis, degrees [F,P]."""
        n, n0 = self.data["axes"][..., 2], self.reference["axes"][..., 2]
        return torch.rad2deg(
            torch.atan2(torch.cross(n0.expand_as(n), n, dim=-1).norm(dim=-1), (n * n0).sum(-1))
        )

    def twist_deg(self):
        """Signed rotation about the axis of ``e1`` beyond the minimal swing, degrees [F,P]."""
        n0 = self.reference["axes"][..., 2].expand_as(self.data["axes"][..., 2])
        n = self.data["axes"][..., 2]
        moved = (_min_rotation(n0, n) @ self.reference["axes"][..., 0][..., None])[..., 0]
        e1 = self.data["axes"][..., 0]
        sin = (n * torch.cross(moved, e1, dim=-1)).sum(-1)
        return torch.rad2deg(torch.atan2(sin, (moved * e1).sum(-1)))

    def excursion(self):
        """Distance of the center from the reference center, in the frame's unit [F,P]."""
        return (self.data["centre"] - self.reference["centre"]).norm(dim=-1)

    def radius_scale(self):
        """Lumen radius over the reference lumen radius [F,P]."""
        return self.data["radius_lumen"] / self.reference["radius_lumen"]

    def at(self, frame, name):
        """Center, axes, lumen radius and wall of one port at one frame (host arrays)."""
        j = self.names.index(name)
        return {
            "centre": self.data["centre"][frame, j].cpu().numpy(),
            "axes": self.data["axes"][frame, j].cpu().numpy(),
            "axis": self.data["axes"][frame, j, :, 2].cpu().numpy(),
            "radius_lumen": float(self.data["radius_lumen"][frame, j]),
            "wall": float(self.data["wall"][frame, j]),
        }

    def motion_arrays(self, port_position=None):
        """``rotation`` [F,P,3,3], ``translation`` [F,P,3] and ``radius_scale`` [F,P] of every
        port relative to the reference frame, in the frame's unit, as ``PortMotion`` takes them.

        The rotation is ``E_f E_0^T`` of the port frames; it acts about the graph port position
        ``port_position`` [P,3] (default: the reference center, where an attached graph end sits).
        """
        rot = self.data["axes"] @ self.reference["axes"].transpose(-1, -2)
        c0 = self.reference["centre"]
        pos = (
            c0
            if port_position is None
            else torch.as_tensor(port_position, dtype=c0.dtype, device=c0.device)
        )
        shift = (rot @ (pos - c0)[None, ..., None])[..., 0] + self.data["centre"] - pos[None]
        return {"rotation": rot, "translation": shift, "radius_scale": self.radius_scale()}

    def motions(self, frame=None, port_position=None):
        """``PortMotion`` objects: a list per frame (``frame=None``) or the list of one frame."""
        arrays = {k: v.cpu().numpy() for k, v in self.motion_arrays(port_position).items()}

        def one(f):
            return [
                PortMotion(
                    name,
                    arrays["rotation"][f, j],
                    arrays["translation"][f, j],
                    float(arrays["radius_scale"][f, j]),
                )
                for j, name in enumerate(self.names)
            ]

        if frame is not None:
            return one(frame)
        return [one(f) for f in range(self.n_frames)]


__all__ = [
    "OstiumPatch",
    "PortFrames",
    "PortSection",
    "PortSet",
    "define_ostia",
    "define_ports",
    "define_ports_from_parts",
    "name_veins",
]
