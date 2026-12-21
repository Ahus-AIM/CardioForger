"""Main pulmonary trunk.

1. The pulmonary stub (the face-connected material-39 component on ring 34) and its outlet
   cap (surface 159) are removed, together with the ring and RV tissue that lies across the
   orifice above disk 174 (inside the rim projection, below the sinutubular junction).
   Disk 174 and every ring-34 node outside the orifice keep their identity.
2. The lumen is a rounded pulmonary root on the disk-174 frame (inlet row on the ring just
   above the disk rim, three sinus lobes, sinutubular junction at ``stj_height_m``; the
   dimensions of the right-valve package's rounded pulmonary root) continued by a slightly
   tapered tube that bends posterior-superior and leftward over the aortic root.
3. The 3b wall builder makes a 2 mm wall (material 40, the vessel-wall law of the
   ascending aorta), fused where the lumen comes within ``other_fuse_m`` of the aorta, the
   LA appendage or the heart, passing through the surround with a refilled rim, and a new
   outlet port (surface 177) at the trunk end; the trunk lumen is surface 178.
"""

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from cardioforger.core import root_continuity as rc
from cardioforger.core import root_continuity_wall as rw

PULMONARY_DISK, RING, STUB, CAP = 174, 34, 39, 159
TRUNK_LUMEN, TRUNK_PORT = 178, 177
LID_MATERIALS = (30, 31, 34)
ANATOMY_SUFFIX = "+gv1-pulmonary-trunk-v1"
EP_REVERSE_TOLERANCE = 1e-3
# Root: right-valve package rounded pulmonary root (annulus 12 mm, sinus 14 mm with 0.8 mm
# lobes, sinutubular junction 12.4 mm at 12 mm above the hinge), scaled in plan to the ring.
# Trunk: bend then straight, 35 mm beyond the sinutubular junction, slight taper.
TRUNK = {
    "inlet_lift_m": 1.5e-3,
    "inlet_outset_m": 0.3e-3,
    "inlet_vertices": 60,
    "stj_height_m": 12e-3,
    "annulus_radius_m": 12e-3,
    "sinus_radius_m": 14e-3,
    "stj_radius_m": 12.4e-3,
    "lobe_amplitude_m": 0.8e-3,
    "lobe_centres_deg": (60.0, 180.0, 300.0),
    "root_rows": 9,
    "tilt_deg": 20.0,
    "azimuth_deg": -55.0,
    "bend_length_m": 12e-3,
    "length_m": 40e-3,
    "end_radius_m": 11.5e-3,
    "taper_length_m": 35e-3,
    "ring_spacing_m": 1.4e-3,
    "lid_margin_m": 0.3e-3,
    "rim_clear_m": 0.2e-3,
    "rim_follow_m": 6e-3,
    "rim_rounds": 6,
    "rim_below_hinge_m": 0.5e-3,
    "rim_out_of_hinge_m": 0.25e-3,
    # iteration l: state relaxation and sliver removal of the new cells after completion
    "post_quality": True,
}
# Minimum-distortion positions of the new (and hinge-pushed) nodes in the non-design states.
RELAX = {"maxiter": 1500, "min_det": 1e-6, "volume_weight": 10.0}
# Sliver removal in the new cells, worst dihedral over the three states.
IMPROVE = {
    "threshold_deg": 10.0,
    "rounds": 12,
    "smooth_steps": (1.0, 0.6, 0.3, 0.15),
    "max_collapse_m": 1.6e-3,
    "collapse": False,
    # iteration m: the score also caps by the volume ratio against the stress-free state, and a
    # node may move away from the face opposite it in the worst cell of its star
    "J_min": 0.6,
    "J_reference": "unloaded",
    "push_steps": (0.15, 0.3, 0.5),
    "directions": 14,
    "direction_steps": (0.08, 0.2),
    "edge_ring_max": 7,
    "single_state": True,
    "climb_iterations": 8,
    "peel_height_m": 0.5e-3,
    "design": "inflated",
    "flip_volume_check": False,
}
# Iteration m: the trunk root band (nodes within ``band_radius_m`` of disk 174) joins the pass;
# its trunk-wall, surround and refill cells are target cells.
POST = {
    "band_radius_m": 15e-3,
    "band_materials": (34, 40, 41, 60, 61),
    "keep_old": (40, 41, 42),
    "passes": 3,
}


GENERATED_ROOT_OPTIONS = (
    "inlet_lift_m",
    "inlet_outset_m",
    "inlet_vertices",
    "stj_height_m",
    "annulus_radius_m",
    "sinus_radius_m",
    "stj_radius_m",
    "lobe_amplitude_m",
    "lobe_centres_deg",
    "root_rows",
)


def pulmonary_frame(x, triangles, surface_ids):
    """Disk-174 frame: center, axis out of the RV (into the trunk), +x towards the aortic disk."""
    rim = np.unique(triangles[surface_ids == PULMONARY_DISK])
    centre = x[rim].mean(0)
    _, _, vh = np.linalg.svd(x[rim] - centre)
    axis = vh[2]
    rv = x[np.unique(triangles[surface_ids == rc.CAVITY_SURFACES["RV"]])].mean(0)
    if (rv - centre) @ axis > 0:
        axis = -axis
    aortic = x[np.unique(triangles[surface_ids == rc.ORIFICE_SURFACE_IDS["aortic"]])].mean(0)
    ex = (aortic - centre) - ((aortic - centre) @ axis) * axis
    ex /= np.linalg.norm(ex)
    return centre, np.vstack([ex, np.cross(axis, ex), axis])


def to_frame(points, centre, rows):
    return (points - centre) @ rows.T


def _fourier(angle, values, order):
    basis = [np.ones_like(angle)]
    for k in range(1, order + 1):
        basis += [np.cos(k * angle), np.sin(k * angle)]
    basis = np.stack(basis, 1)
    coefficients = np.linalg.lstsq(basis, values, rcond=None)[0]

    def evaluate(theta):
        b = [np.ones_like(theta)]
        for k in range(1, order + 1):
            b += [np.cos(k * theta), np.sin(k * theta)]
        return np.stack(b, 1) @ coefficients

    return evaluate


def rim_profile(x, triangles, surface_ids, centre, rows, order=4):
    """Smoothed rim radius and height of disk 174 as functions of the frame angle."""
    rim = to_frame(x[np.unique(triangles[surface_ids == PULMONARY_DISK])], centre, rows)
    angle = np.arctan2(rim[:, 1], rim[:, 0])
    radius = _fourier(angle, np.hypot(rim[:, 0], rim[:, 1]), order)
    height = _fourier(angle, rim[:, 2], order)
    return radius, height


def stub_cells(cells, labels):
    """The material-39 component face-connected to ring 34 (the pulmonary stub)."""
    a, b = rc._cell_adjacency(cells)
    vessel = labels == STUB
    keep = vessel[a] & vessel[b]
    ids = np.flatnonzero(vessel)
    local = np.full(len(cells), -1)
    local[ids] = np.arange(len(ids))
    graph = sparse.coo_matrix(
        (
            np.ones(2 * keep.sum()),
            (np.r_[local[a[keep]], local[b[keep]]], np.r_[local[b[keep]], local[a[keep]]]),
        ),
        shape=(len(ids),) * 2,
    )
    _, component = connected_components(graph, directed=False)
    touching = np.r_[a[vessel[a] & (labels[b] == RING)], b[vessel[b] & (labels[a] == RING)]]
    found = np.unique(component[local[touching]])
    if len(found) != 1:
        raise ValueError("Expected exactly one material-39 vessel on the pulmonary ring")
    return ids[component == found[0]]


def orifice_lid(x, cells, labels, centre, rows, radius, height, options=None):
    """Ring/RV/LV cells across the orifice above disk 174: centroid inside the rim projection
    (less ``lid_margin_m``), above the rim and below the sinutubular junction."""
    o = {**TRUNK, **(options or {})}
    local = to_frame(x[cells].mean(1), centre, rows)
    angle = np.arctan2(local[:, 1], local[:, 0])
    r = np.hypot(local[:, 0], local[:, 1])
    z_rim = height(angle)
    stj = float(height(np.linspace(-np.pi, np.pi, 360)).mean()) + o["stj_height_m"]
    return (
        np.isin(labels, LID_MATERIALS)
        & (r < radius(angle) - o["lid_margin_m"])
        & (local[:, 2] > z_rim - o["lid_margin_m"])
        & (local[:, 2] < stj)
    )


def root_surface(radius, height, options=None):
    """Rounded pulmonary root in the disk frame: vertices, triangles, inlet and outlet rows.

    Rows from the inlet (rim lifted by ``inlet_lift_m``, pushed out by ``inlet_outset_m``)
    to a planar sinutubular junction; radius from the inlet radius through the sinus
    (three lobes) to the junction radius, all scaled in plan by mean inlet radius /
    ``annulus_radius_m``.
    """
    o = {**TRUNK, **(options or {})}
    k = o["inlet_vertices"]
    theta = np.linspace(-np.pi, np.pi, k, endpoint=False)
    r_in = radius(theta) + o["inlet_outset_m"]
    z_in = height(theta) + o["inlet_lift_m"]
    scale = r_in.mean() / o["annulus_radius_m"]
    z_stj = float(z_in.mean()) + o["stj_height_m"]
    centres = np.radians(np.asarray(o["lobe_centres_deg"]))
    nearest = np.abs(np.angle(np.exp(1j * (theta[:, None] - centres[None])))).min(1)
    lobe = np.cos(3 * nearest)  # +1 at the cusp centers, -1 at the commissures
    sinus = scale * o["sinus_radius_m"] + o["lobe_amplitude_m"] * lobe
    stj = scale * o["stj_radius_m"]
    rows = []
    for u in np.linspace(0, 1, o["root_rows"]):
        base = (1 - u) * r_in + u * stj
        bulge = np.sin(np.pi * u) * np.maximum(sinus - 0.5 * (r_in + stj), 0)
        r = base + bulge
        z = (1 - u) * z_in + u * z_stj
        rows.append(np.c_[r * np.cos(theta), r * np.sin(theta), z])
    vertices = np.vstack(rows)
    ids = [np.arange(k) + j * k for j in range(len(rows))]
    triangles = rw.tube_triangles(ids[0], ids[1:])
    return vertices, triangles, ids[0], ids[-1]


def load_contact_root(path):
    """The right-valve package's rounded pulmonary contact root (``pulmonary.npz``): local
    vertices (valve frame, +z into the trunk, +x towards the aortic disk), triangles, inlet
    (hinge on ring 34) and outlet (sinutubular junction) rows, the frame, and the root7 nodes
    of its fixed supports (inlet binding cells and affine registration nodes)."""
    with np.load(path) as z:
        return {
            "vertices_local": z["root_vertices_m"],
            "triangles": z["root_triangles"],
            "inlet": z["root_inlet_vertex_ids"],
            "outlet": z["root_outlet_vertex_ids"],
            "frame_centre": z["frame_centre_m"],
            "frame_basis": z["frame_basis"],
            "binding_cell_nodes_root7": z["binding_fixed_cell_nodes"],
            "affine_nodes_root7": z["binding_affine_node_ids"],
            "source": str(path),
        }


def trunk_lumen(x, triangles, surface_ids, options=None, root=None):
    """Lumen (``root_continuity_wall.Lumen``) of root + trunk on the design state ``x``.

    ``root`` (:func:`load_contact_root`): the right-valve package's contact root is the
    inner wall from the hinge to the sinutubular junction, as the aortic contact root is in
    3b; without it a rounded root of the same dimensions is generated on the disk frame.
    """
    o = {**TRUNK, **(options or {})}
    centre, rows = pulmonary_frame(x, triangles, surface_ids)
    radius, height = rim_profile(x, triangles, surface_ids, centre, rows)
    if root is None:
        local, tri, inlet, outlet = root_surface(radius, height, o)
        world = local @ rows + centre
    else:
        local, tri = root["vertices_local"], root["triangles"]
        inlet, outlet = root["inlet"], root["outlet"]
        world = local @ np.asarray(root["frame_basis"]).T + root["frame_centre"]
    tube = {
        k: o[k]
        for k in (
            "tilt_deg",
            "azimuth_deg",
            "bend_length_m",
            "length_m",
            "end_radius_m",
            "taper_length_m",
            "ring_spacing_m",
        )
    }
    lumen = rw.build_lumen(local, tri, inlet, outlet, world, tube)
    return lumen, (centre, rows, radius, height)


def _clear_lumen(x, cells, lumen, protected, clear_m, guard):
    """Per-node outward shifts that take the faces of the ``guard`` cells (kept whatever
    the lumen) crossing the lumen to ``clear_m`` beyond the crossed lumen triangle
    (protected nodes stay)."""
    tissue = cells[guard][:, [[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]]].reshape(-1, 3)
    points = np.vstack([x, lumen.vertices])
    lumen_faces = lumen.triangles + len(x)
    allf = np.vstack([tissue, lumen_faces])
    is_lumen = np.r_[np.zeros(len(tissue), bool), np.ones(len(lumen_faces), bool)]
    pairs = rw.triangle_intersections(points, allf, subject=is_lumen)
    pairs = pairs[is_lumen[pairs].sum(1) == 1]
    shift = np.zeros_like(x)
    if not len(pairs):
        return shift, {"pairs": 0}
    lum = np.where(is_lumen[pairs[:, 0]], pairs[:, 0], pairs[:, 1])
    tis = np.where(is_lumen[pairs[:, 0]], pairs[:, 1], pairs[:, 0])
    t = points[allf[lum]]
    normal = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    blocked = 0
    for k in range(len(pairs)):
        nodes = allf[tis[k]]
        free = nodes[~protected[nodes]]
        if not len(free):
            blocked += 1
            continue
        depth = (x[free] - t[k, 0]) @ normal[k]
        need = np.maximum(clear_m - depth, 0.0)[:, None] * normal[k]
        bigger = np.linalg.norm(need, axis=1) > np.linalg.norm(shift[free], axis=1)
        shift[free[bigger]] = need[bigger]
    return shift, {"pairs": len(pairs), "blocked_by_protected_nodes": blocked}


def _closest_on_segments(p, segments):
    a, b = segments[:, 0], segments[:, 1]
    ab = b - a
    t = np.clip(np.einsum("ij,ij->i", p - a, ab) / np.einsum("ij,ij->i", ab, ab), 0, 1)
    q = a + t[:, None] * ab
    return q[np.argmin(np.linalg.norm(q - p, axis=1))]


def out_to_7_ids(node7, ids):
    """node ids of compacted node ids."""
    return np.flatnonzero(node7 >= 0)[np.asarray(ids, dtype=np.int64)]


def _ring_node_ids(cells, labels, material):
    return np.unique(cells[labels == material])


def build_root8_geometry(built7, *, options=None, root=None, log=print):
    """built geometry -> built geometry with the pulmonary trunk, provenance chained to the base
    mesh. Raises when a disk rim, an aortic lumen or a valve attachment node would go, or when the
    lumen would cut the aortic wall."""
    o = {**TRUNK, **(options or {})}
    mesh7 = built7["mesh"]
    x7, cells7, labels7 = mesh7["states"]["inflated"], mesh7["cells"], mesh7["labels"]
    tri7, sid7 = mesh7["triangles"], mesh7["surface_ids"]
    centre, rows = pulmonary_frame(x7, tri7, sid7)
    radius, height = rim_profile(x7, tri7, sid7, centre, rows)
    stub = stub_cells(cells7, labels7)
    removed = np.zeros(len(cells7), bool)
    removed[stub] = True
    lid = orifice_lid(x7, cells7, labels7, centre, rows, radius, height, o) & ~removed
    removed |= lid
    # surface triangles that lose their cell: the stub cap (159) and the stub's outer faces
    faces, _ = rc.boundary_faces(cells7, ~removed)
    n7 = len(x7)
    key = lambda f: (np.sort(f, 1)[:, 0] * n7 + np.sort(f, 1)[:, 1]) * n7 + np.sort(f, 1)[:, 2]  # noqa: E731
    boundary = np.isin(key(tri7), key(faces))
    tissue_faces = np.isin(sid7, (CAP, 160, 161))
    drop = ~boundary & tissue_faces
    gone = np.zeros(n7, bool)
    gone[np.unique(cells7[removed])] = True
    gone[np.unique(cells7[~removed])] = False
    if gone[tri7[~drop]].any():
        raise ValueError("Removing the pulmonary stub orphans a node of a kept surface")
    dropped = {int(s): int((drop & (sid7 == s)).sum()) for s in np.unique(sid7[drop])}
    log({"stub_cells": len(stub), "lid_cells": int(lid.sum()), "dropped_triangles": dropped})
    out = rc.compact(
        mesh7["states"],
        cells7,
        labels7,
        tri7[~drop],
        sid7[~drop],
        mesh7["markers"],
        mesh7["bases"],
        removed,
    )
    node7 = out["node_map"]
    # nodes that must survive: orifice disk rims, the aortic lumen, the 3b valve attachments
    keep7 = np.unique(
        np.r_[
            np.unique(tri7[np.isin(sid7, list(rc.ORIFICE_SURFACE_IDS.values()))]),
            np.asarray(built7["lumen_nodes"]),
            np.flatnonzero(np.isin(built7["node_root5"], built7["keep_root5"])),
        ]
    )
    if (node7[keep7] < 0).any():
        raise ValueError("Removing the stub and the orifice lid removed a protected node")
    keep_out = node7[keep7]
    x = out["states"]["inflated"]
    lumen, _ = trunk_lumen(x, out["triangles"], out["surface_ids"], o, root=root)
    vessel = rw.VESSELS["pulmonary"]
    log("Pulmonary trunk wall")
    # Disk 174 stays: the ring cells holding its rim nodes are kept. Their tissue faces that
    # the contact root crosses near the hinge are moved out of the lumen (to ``rim_clear_m``
    # beyond the crossed lumen triangle; nodes with neighbors carried elastically); this is
    # the fused root sector, the only place where nodes move.
    x0 = x.copy()
    guard = np.isin(
        out["cells"], np.unique(out["triangles"][out["surface_ids"] == PULMONARY_DISK])
    ).any(1)
    rim_nodes = np.unique(out["triangles"][out["surface_ids"] == PULMONARY_DISK])
    protected = np.zeros(len(x), bool)
    protected[keep_out] = True
    rounds, follow, moved_total = [], None, np.zeros(len(x), bool)
    # The rim moves onto the contact root's hinge (``rim_below_hinge_m`` under it), so the
    # orifice disk meets the root where the cusps hinge; the rim keeps its node identities.
    hinge = lumen.vertices[lumen.inlet]
    segments = np.stack([hinge, np.roll(hinge, -1, 0)], 1)
    rim_target = np.array([_closest_on_segments(p, segments) for p in x[rim_nodes]])
    from scipy.spatial import cKDTree

    _, nearest = cKDTree(hinge).query(rim_target)
    rim_target += (
        o["rim_out_of_hinge_m"] * lumen.normals[lumen.inlet][nearest]
        - o["rim_below_hinge_m"] * rows[2]
    )
    rim_shift = np.zeros_like(x)
    rim_shift[rim_nodes] = rim_target - x[rim_nodes]
    protected[rim_nodes] = True
    for k in range(o["rim_rounds"]):
        x = out["states"]["inflated"]
        if k == 0:
            shift, crossing = rim_shift, {"rim_to_hinge": True}
        else:
            shift, crossing = _clear_lumen(
                x, out["cells"], lumen, protected, o["rim_clear_m"], guard
            )
        crossing["max_shift_mm"] = float(np.linalg.norm(shift, axis=1).max() * 1e3)
        rounds.append(crossing)
        log({"hinge_clearance_round": crossing})
        moved = np.flatnonzero(np.linalg.norm(shift, axis=1) > 0)
        if not len(moved):
            break
        prescribed = np.zeros(len(x), bool)
        prescribed[moved] = True
        pinned = protected & ~prescribed
        states, follow = rw.follow_elastically(
            out["states"],
            out["cells"],
            out["labels"],
            shift,
            options={"follow_radius_m": o["rim_follow_m"]},
            pinned_materials=(32, 33, 40, 41, 60, 61),
            prescribed=prescribed,
            pinned_nodes=np.flatnonzero(pinned),
        )
        for name, y in states.items():
            bad = rc.signed_volumes(y, out["cells"]) <= 0
            if bad.any():
                where = lumen.to_local(y[out["cells"][bad]].mean(1)) * 1e3
                raise ValueError(
                    f"Clearing the root at the hinge inverts {int(bad.sum())} cells ({name}): "
                    f"labels {out['labels'][bad].tolist()} local mm {np.round(where, 1).tolist()} "
                    f"rounds {rounds}"
                )
        out["states"] = states
        moved_total[moved] = True
    if rounds and rounds[-1].get("pairs"):
        x = out["states"]["inflated"]
        last, _ = _clear_lumen(x, out["cells"], lumen, protected, o["rim_clear_m"], guard)
        if np.linalg.norm(last, axis=1).max() > 0:
            raise ValueError(f"Tissue still crosses the contact root at the hinge: {rounds}")
    x = out["states"]["inflated"]
    rim_push = {
        "guarded_rim_cells": int(guard.sum()),
        "crossings_per_round": rounds,
        "prescribed_nodes": int(moved_total.sum()),
        "max_move_mm": float(np.linalg.norm(out["states"]["inflated"] - x0, axis=1).max() * 1e3),
        "follow_last_round": follow,
        "all_moved_nodes": int((np.abs(out["states"]["inflated"] - x0).max(1) > 0).sum()),
        "moved_root7_node_ids": out_to_7_ids(
            node7, np.flatnonzero(np.abs(out["states"]["inflated"] - x0).max(1) > 0)
        ).tolist(),
    }
    log({"rim_push": {k: v for k, v in rim_push.items() if k != "moved_root7_node_ids"}})
    # the contact root's inlet (its fixed supports, on ring 34) becomes wall nodes, as the
    # aortic contact root's inlet in 3b; the right-valve package re-binds to the lumen 178
    wall = rw.build_root_wall(
        out, lumen, keep_nodes=keep_out, vessel=vessel, keep_cells=np.flatnonzero(guard), log=log
    )
    intruded = wall["intrusions"]
    mesh, complete_report = rw.complete_root_wall(
        out,
        wall,
        None,
        {name: None for name in out["states"]},
        vessel=vessel,
        untangle_out_nodes=np.flatnonzero(np.abs(out["states"]["inflated"] - x0).max(1) > 0),
        log=log,
    )
    src = wall["node_source"]
    post = None
    if o["post_quality"]:
        mesh, _parent, post = post_quality(
            mesh,
            new_nodes=src < 0,
            pushed_nodes=np.isin(
                src, np.flatnonzero(np.abs(out["states"]["inflated"] - x0).max(1) > 0)
            ),
            keep_nodes=np.isin(src, keep_out),
            new_cells=mesh["cell_map"] < 0,
            log=log,
        )
    out_to_7 = np.flatnonzero(node7 >= 0)
    node_7 = np.where(src >= 0, out_to_7[np.maximum(src, 0)], -1)
    node_root5 = np.where(node_7 >= 0, built7["node_root5"][np.maximum(node_7, 0)], -1)
    csrc = mesh["cell_map"]  # wall cells less any dropped bridge cells
    cell_7 = np.where(csrc >= 0, out["cell_map"][np.maximum(csrc, 0)], -1)
    cell_root5 = np.where(cell_7 >= 0, built7["cell_root5"][np.maximum(cell_7, 0)], -1)
    to_final = np.full(n7, -1)
    to_final[node_7[node_7 >= 0]] = np.flatnonzero(node_7 >= 0)
    lumen_nodes = to_final[np.asarray(built7["lumen_nodes"])]
    if (lumen_nodes < 0).any():
        raise ValueError("The trunk wall removed an aortic lumen node")
    ring7 = _ring_node_ids(cells7, labels7, RING)
    ring8 = to_final[ring7]
    trunk_cells = np.flatnonzero((cell_7 < 0) & (mesh["labels"] == rw.WALL_MATERIAL))
    zones = wall["report"]["zones"]
    report = {
        "rule": "remove the pulmonary stub (39) and its cap (159) and the ring/RV tissue across "
        "the orifice above disk 174; rounded pulmonary root on the disk-174 frame plus a tapered "
        "trunk; 3b wall builder, vessel profile 'pulmonary' (wall 40, fused below 1.5 mm to "
        "aorta 40/41, LA, RA, RV, LV and rings, no band)",
        "options_mm_deg": {
            k.removesuffix("_m"): (v * 1e3 if k.endswith("_m") else v)
            for k, v in o.items()
            if root is None or k not in GENERATED_ROOT_OPTIONS
        },
        "root_source": "generated rounded root" if root is None else root["source"],
        "contact_root_support": None
        if root is None
        else {
            "fixed_inlet_binding_nodes": int(np.unique(root["binding_cell_nodes_root7"]).size),
            "fixed_inlet_binding_nodes_kept": int(
                (to_final[np.unique(root["binding_cell_nodes_root7"])] >= 0).sum()
            ),
            "affine_registration_nodes": len(root["affine_nodes_root7"]),
            "affine_registration_nodes_kept": int(
                (to_final[root["affine_nodes_root7"]] >= 0).sum()
            ),
        },
        "frame": {
            "centre_world_m": centre.tolist(),
            "axis_world": rows[2].tolist(),
            "x_towards_aortic_disk_world": rows[0].tolist(),
        },
        "removed_stub_cells": len(stub),
        "removed_lid_cells_by_material": {
            int(m): int((labels7[lid] == m).sum()) for m in np.unique(labels7[lid])
        },
        "dropped_surface_triangles": dropped,
        "rim_push": rim_push,
        "intrusion_cells_by_material": {
            int(m): int((out["labels"][intruded] == m).sum())
            for m in np.unique(out["labels"][intruded])
        },
        "surround_cut_cells": int(wall["cut"].sum()),
        "fused_lumen_vertices_by_reason": zones["fused_by_reason"],
        "min_clearance_mm": zones["min_clearance_mm"],
        "lumen_vertices": zones["lumen_vertices"],
        "trunk_wall_cells": len(trunk_cells),
        "ring_34_nodes_before_after": [len(ring7), int((ring8 >= 0).sum())],
        "nodes_before_after": [n7, len(mesh["states"]["inflated"])],
        "cells_before_after": [len(cells7), len(mesh["cells"])],
        "wall": wall["report"],
        "complete": complete_report,
        "post_quality": post,
    }
    built = dict(built7)
    built.update(
        mesh=mesh,
        node_root5=node_root5,
        cell_root5=cell_root5,
        lumen_nodes=lumen_nodes,
        trunk_lumen=wall["lumen"],
        trunk_lumen_nodes=wall["lumen_nodes"],
        node_root7=node_7,
        cell_root7=cell_7,
        trunk_wall_cells=trunk_cells,
        reports={**built7["reports"], "pulmonary_trunk": report},
    )
    return built


def prepare_root8_data(
    source,
    native,
    output,
    *,
    built,
    prepare_kwargs,
    reverse_tolerance=EP_REVERSE_TOLERANCE,
    log=print,
):
    """Write ``output``: the root-continuity preparation of ``built`` (with the
    ``+gv1-pulmonary-trunk-v1`` identity) followed, as its last step, by ``prepare-tissue-labels``
    (aorto-mitral curtain label 42, ``+tissue-labels-v1``), so the data version itself carries the
    labels. The unlabeled intermediate is removed."""
    import shutil
    from pathlib import Path
    from uuid import uuid4

    from cardioforger.core import root_continuity_prepare as rp
    from cardioforger.core import tissue_labels as tl
    from cardioforger.core.pulmonary_annulus import ANATOMY_SUFFIX as ROOT7_SUFFIX

    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Use a fresh output directory: {output}")
    stage = output.with_name(f".{output.name}.unlabelled-{uuid4().hex}")
    report = rp.prepare_root_continuity_data(
        source,
        native,
        stage,
        built=built,
        model=rp.MODEL + ROOT7_SUFFIX + ANATOMY_SUFFIX,
        anatomy=rp.ANATOMY + ROOT7_SUFFIX + ANATOMY_SUFFIX,
        reverse_tolerance=reverse_tolerance,
        log=log,
        **prepare_kwargs,
    )
    log("Tissue labels (last step)")
    labels = tl.prepare_tissue_labels(stage, output, reverse_tolerance=reverse_tolerance, log=log)
    shutil.rmtree(stage)
    import json

    manifest_path = output / "main-prepared.json"
    manifest = json.loads(manifest_path.read_text())
    from cardioforger.core.main_preparation import portable_path

    manifest["source_data"] = portable_path(source)
    manifest["tissue_labels"]["applied_as"] = (
        "last step of the main-root8 preparation (unlabelled intermediate removed)"
    )
    manifest["root_continuity"]["ep_reverse_mapping_tolerance"] = {
        "value": reverse_tolerance,
        "note": "explicit (main-root6/7: 2e-4): 4 EP nodes at the PV hinge sit 5-6e-4 barycentric "
        "outside the nearest myocardium cell after the trunk wall refill",
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return report, labels


def _lbfgs(f, z, maxiter, memory=20, gtol=1e-7):
    """L-BFGS with an Armijo backtracking line search that treats inversion as failure."""
    e, g = f(z)
    S, Y = [], []
    message = "maxiter"
    for it in range(maxiter):
        q = g.copy()
        alpha = []
        for s_, y_ in reversed(list(zip(S, Y, strict=True))):
            a_ = (s_ @ q) / (y_ @ s_)
            alpha.append(a_)
            q -= a_ * y_
        if S:
            q *= (S[-1] @ Y[-1]) / (Y[-1] @ Y[-1])
        else:
            q /= max(np.linalg.norm(g), 1e-300) / 0.1  # first step 0.1 mm
        for (s_, y_), a_ in zip(zip(S, Y, strict=True), reversed(alpha), strict=True):
            b_ = (y_ @ q) / (y_ @ s_)
            q += (a_ - b_) * s_
        d = -q
        if g @ d >= 0:
            d = -g / max(np.linalg.norm(g), 1e-300) * 0.1
            S, Y = [], []
        t = 1.0
        while True:
            e1, g1 = f(z + t * d)
            if e1 <= e + 1e-4 * t * (g @ d):
                break
            t *= 0.5
            if t < 1e-12:
                return z, it, "line search failed"
        s_, y_ = t * d, g1 - g
        z, e, g = z + s_, e1, g1
        if y_ @ s_ > 1e-16:
            S.append(s_)
            Y.append(y_)
            if len(S) > memory:
                S.pop(0)
                Y.pop(0)
        if np.abs(g).max() < gtol:
            message = "converged"
            break
    return z, it + 1, message


def surface_normals(x, triangles, nodes):
    """Unit normal of the surface at each of ``nodes`` (area-weighted principal direction of
    the normals of the surface triangles at the node, orientation-free)."""
    tri = np.asarray(triangles)
    t = x[tri]
    nrm = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])  # length = 2 area
    outer = (
        np.einsum("ti,tj->tij", nrm, nrm)
        / np.maximum(np.linalg.norm(nrm, axis=1), 1e-30)[:, None, None]
    )
    acc = np.zeros((len(x), 3, 3))
    for k in range(3):
        np.add.at(acc, tri[:, k], outer)
    _, vec = np.linalg.eigh(acc[np.asarray(nodes)])
    return vec[:, :, 2]


def relax_states(mesh, free, *, design="inflated", tangential=None, options=None, log=print):
    """Positions of the ``free`` nodes in every non-design state by minimum distortion of the
    map from the design state: the volume-weighted symmetric Dirichlet energy
    ``|F|^2 + |F^-1|^2 + volume_weight (ln J)^2`` of every cell touching a free node
    (L-BFGS, inversion rejected), started from the current positions. The other nodes stay;
    ``tangential`` free nodes (a mask) move in the tangent plane of their surface in the state.
    Returns new states and a report with the worst ``J = det F`` per state before and after."""
    o = {**RELAX, **(options or {})}
    cells = np.asarray(mesh["cells"])
    free = np.asarray(free, bool)
    tangential = np.zeros(len(free), bool) if tangential is None else np.asarray(tangential, bool)
    sel = np.flatnonzero(free[cells].any(1))
    tets = cells[sel]
    X0 = np.asarray(mesh["states"][design], float)
    Dm = np.stack([X0[tets[:, k]] - X0[tets[:, 0]] for k in (1, 2, 3)], -1)
    Dm_inv = np.linalg.inv(Dm)
    w = np.abs(np.linalg.det(Dm)) / 6
    w = w / w.sum()
    scale = 1e3  # optimize in mm
    ids = np.flatnonzero(free)
    on_plane = tangential[ids]
    states = {s: np.array(v, float) for s, v in mesh["states"].items()}
    report = {"free_nodes": len(ids), "tangential_nodes": int(on_plane.sum()), "cells": len(sel)}

    def jac(x):
        Ds = np.stack([x[tets[:, k]] - x[tets[:, 0]] for k in (1, 2, 3)], -1)
        return np.linalg.det(Ds @ Dm_inv)

    for name, x in states.items():
        if name == design:
            continue
        before = jac(x)
        P = np.repeat(np.eye(3)[None], len(ids), 0)
        if on_plane.any():
            n = surface_normals(x, mesh["triangles"], ids[on_plane])
            P[on_plane] -= np.einsum("ni,nj->nij", n, n)
        start = x[ids].copy()

        def energy(z, x=x, P=P, start=start):
            y = x.copy()
            y[ids] = start + np.einsum("nij,nj->ni", P, z.reshape(-1, 3)) / scale
            Ds = np.stack([y[tets[:, k]] - y[tets[:, 0]] for k in (1, 2, 3)], -1)
            F = Ds @ Dm_inv
            J = np.linalg.det(F)
            if (o["min_det"] >= J).any():
                return 1e30, np.zeros_like(z)
            Fi = np.linalg.inv(F)
            FiT = np.swapaxes(Fi, 1, 2)
            logJ = np.log(J)
            e = (
                w * ((F**2).sum((1, 2)) + (Fi**2).sum((1, 2)) + o["volume_weight"] * logJ**2)
            ).sum()
            P_ = 2 * F - 2 * FiT @ Fi @ FiT + 2 * o["volume_weight"] * logJ[:, None, None] * FiT
            G = w[:, None, None] * (P_ @ np.swapaxes(Dm_inv, 1, 2))  # dE/dDs (cells, 3, 3)
            idx = np.concatenate([tets[:, 1], tets[:, 2], tets[:, 3], tets[:, 0]])
            val = np.concatenate([G[:, :, 0], G[:, :, 1], G[:, :, 2], -G.sum(2)])
            g = np.stack([np.bincount(idx, val[:, j], minlength=len(y)) for j in range(3)], 1)
            return e, np.einsum("nij,nj->ni", P, g[ids]).ravel() / scale

        z, nit, message = _lbfgs(energy, np.zeros(3 * len(ids)), o["maxiter"])
        x[ids] = start + np.einsum("nij,nj->ni", P, z.reshape(-1, 3)) / scale
        after = jac(x)
        report[name] = {
            "iterations": int(nit),
            "message": str(message),
            "J_min_max_before": [float(before.min()), float(before.max())],
            "J_min_max_after": [float(after.min()), float(after.max())],
            "moved_mm_max": float(
                np.linalg.norm(x[ids] - mesh["states"][name][ids], axis=1).max() * 1e3
            ),
        }
    log({"relax_states": report})
    return states, report


def improve_new_cells(
    mesh, new_cells, movable, *, target_cells=None, loose=None, options=None, log=print
):
    """Sliver removal in the new (trunk wall and refill) cells, evaluated in every state.

    A cell's score is the worst minimum dihedral over the states, capped by
    ``threshold_deg * J / J_min`` with ``J`` its worst volume ratio against the ``J_reference``
    (stress-free) state; a ``target_cells`` cell (default: the new cells) is bad below
    ``threshold_deg``. Worst cells first, each bad cell tries, in order: relocation of one of its
    ``movable`` nodes (per state, towards the centroid of its link or away from the face opposite
    it in the worst cell of its star; a node on one surface stays in the tangent plane of that
    surface and moves towards its surface neighbors), a 2-3 flip with a face neighbor, a 3-2
    flip on one of its edges and an edge collapse of a movable node. Flips only join new cells
    of one label across faces that are no surface triangle. An operation is kept when every
    changed cell is positive in every state and the worst score over the changed cells rises.
    Returns the mesh (cells, labels, bases, cell_map and states replaced), ``parent`` (source
    cell of every output cell) and a report; node ids are unchanged (collapsed nodes stay,
    unused, and are dropped by the caller via ``used``).
    """
    import itertools

    from cardioforger.diagnostics.mesh_quality import tet_quality

    o = {**IMPROVE, **(options or {})}
    names = list(mesh["states"])
    X = {s: np.array(mesh["states"][s], float) for s in names}
    ref = o["J_reference"] if o["J_reference"] in X else None
    cells = [list(map(int, c)) for c in np.asarray(mesh["cells"])]
    parent = list(range(len(cells)))
    alive = [True] * len(cells)
    label = list(map(int, mesh["labels"]))
    is_new = list(map(bool, np.asarray(new_cells)))
    target = list(map(bool, np.asarray(new_cells if target_cells is None else target_cells)))
    movable = np.asarray(movable, bool).copy()
    loose = np.zeros(len(movable), bool) if loose is None else np.asarray(loose, bool)
    triangles = np.asarray(mesh["triangles"])
    tri_list = [list(map(int, t)) for t in triangles]
    sid_list = list(map(int, np.asarray(mesh["surface_ids"])))
    tri_alive = [True] * len(tri_list)
    surface = {tuple(sorted(t)): k for k, t in enumerate(tri_list)}  # face key -> triangle
    surface_edges = set()
    for t in surface:
        for a, b in itertools.combinations(t, 2):
            surface_edges.add((a, b))
    node_surfaces, node_triangles = {}, {}
    for k, (t, sid) in enumerate(zip(tri_list, sid_list, strict=True)):
        for v in t:
            node_surfaces.setdefault(v, set()).add(sid)
            node_triangles.setdefault(v, []).append(k)
    node_cells = {}
    for c, tet in enumerate(cells):
        for v in tet:
            node_cells.setdefault(v, set()).add(c)

    golden = np.pi * (3 - np.sqrt(5))
    k_ = np.arange(o["directions"]) + 0.5
    z_ = 1 - 2 * k_ / max(o["directions"], 1)
    directions = np.c_[
        np.sqrt(1 - z_**2) * np.cos(golden * k_), np.sqrt(1 - z_**2) * np.sin(golden * k_), z_
    ]

    def volumes(p):
        return np.einsum(
            "ij,ij->i", np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), p[:, 3] - p[:, 0]
        )

    def quality(tets):
        tets = np.asarray(tets, np.int64).reshape(-1, 4)
        worst = np.full(len(tets), np.inf)
        positive = np.ones(len(tets), bool)
        vol = {}
        for s in names:
            p = X[s][tets]
            vol[s] = volumes(p)
            positive &= vol[s] > 0
            worst = np.minimum(worst, tet_quality(p)["min_dihedral_deg"])
        if ref is not None and o["J_min"]:
            for s in names:
                if s != ref:
                    J = vol[s] / np.where(vol[ref] > 0, vol[ref], 1.0)
                    worst = np.minimum(worst, o["threshold_deg"] * J / o["J_min"])
        return np.where(positive, worst, -1.0)

    def oriented(tet):
        p = X[names[0]][tet]
        vol = np.cross(p[1] - p[0], p[2] - p[0]) @ (p[3] - p[0])
        return tet if vol > 0 else [tet[0], tet[2], tet[1], tet[3]]

    def same_volume(new_tets, old_tets):
        return all(
            np.isclose(
                volumes(X[s][np.asarray(new_tets)]).sum(),
                volumes(X[s][np.asarray(old_tets)]).sum(),
                rtol=1e-9,
                atol=0,
            )
            for s in names
        )

    def replace(old, new_tets, lab):
        for c in old:
            alive[c] = False
            for v in cells[c]:
                node_cells[v].discard(c)
        src = old[0]
        for t in new_tets:
            cells.append(list(t))
            alive.append(True)
            label.append(lab)
            is_new.append(True)
            target.append(True)
            parent.append(parent[src])
            for v in t:
                node_cells.setdefault(v, set()).add(len(cells) - 1)

    def plane(u, s, d):
        """Displacement ``d`` of node ``u`` in state ``s``, kept in its surface's tangent plane."""
        own_triangles = [tri_list[k] for k in node_triangles.get(u, ()) if tri_alive[k]]
        if not own_triangles:
            return d
        t = X[s][np.asarray(own_triangles)]
        nrm = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        acc = np.einsum("ti,tj->ij", nrm, nrm / np.linalg.norm(nrm, axis=1, keepdims=True))
        n = np.linalg.eigh(acc)[1][:, 2]
        return d - (d @ n) * n

    def candidates(u, star, link):
        for t in o["smooth_steps"]:
            yield {s: t * (X[s][link].mean(0) - X[s][u]) for s in names}
        worst = star[int(np.argmin(quality([cells[k] for k in star])))]
        face = [v for v in cells[worst] if v != u]
        disp = {}
        for s in names:
            a, b, c = X[s][face]
            n = np.cross(b - a, c - a)
            n /= np.linalg.norm(n)
            h = (X[s][u] - a) @ n
            disp[s] = (np.sign(h) if h else 1.0) * n * max(abs(h), 1e-5)
        for t in o["push_steps"]:
            yield {s: t * disp[s] for s in names}
        if o["single_state"]:  # one state at a time (the others stay)
            for one in names:
                zero = {s: np.zeros(3) for s in names}
                for t in o["smooth_steps"]:
                    yield {**zero, one: t * (X[one][link].mean(0) - X[one][u])}
                for t in o["push_steps"]:
                    yield {**zero, one: t * disp[one]}
        if o["directions"]:
            near = {s: np.linalg.norm(X[s][link] - X[s][u], axis=1).min() for s in names}
            for t in o["direction_steps"]:
                for d in directions:
                    yield {s: t * near[s] * d for s in names}

    def climb(u, star, start, floor, own):
        """Hill climb of the worst score of ``u``'s star, one state at a time: forward-difference
        ascent direction (in the tangent plane where the node keeps to its surface), backtracking
        steps. Returns (score, positions) or None; ``X`` is restored."""
        saved = {s: X[s][u].copy() for s in names}
        cur = {s: start[s].copy() for s in names}

        def score(pos):
            for s in names:
                X[s][u] = pos[s]
            q = quality([cells[k] for k in star])
            return q.min() if (q >= floor).all() else -np.inf

        f = score(cur)
        if not np.isfinite(f):
            cur, f = saved, score(saved)
        for one in names:
            in_plane = own and (one == o["design"] or not loose[u])
            near = np.linalg.norm(
                X[one][[v for k in star for v in cells[k] if v != u]] - cur[one], axis=1
            ).min()
            for _ in range(o["climb_iterations"]):
                eps = 1e-3 * near
                grad = np.zeros(3)
                for axis in np.eye(3):
                    step = plane(u, one, axis) if in_plane else axis
                    trial = {**cur, one: cur[one] + eps * step}
                    grad += (score(trial) - f) / eps * step
                if not np.isfinite(grad).all() or np.linalg.norm(grad) == 0:
                    break
                d = grad / np.linalg.norm(grad)
                for t in (0.2, 0.1, 0.05, 0.02, 0.01):
                    trial = {**cur, one: cur[one] + t * near * d}
                    f1 = score(trial)
                    if f1 > f + 1e-9:
                        cur, f = trial, f1
                        break
                else:
                    break
        for s in names:
            X[s][u] = saved[s]
        return (f, cur) if np.isfinite(f) else None

    def try_smooth(c):
        before = min(quality([cells[k] for k in set().union(*(node_cells[v] for v in cells[c]))]))
        best = None
        for u in cells[c]:
            if not movable[u]:
                continue
            star = sorted(node_cells[u])
            link = sorted({v for k in star for v in cells[k]} - {u})
            own = node_surfaces.get(u)
            if own:  # a surface node moves within its surface: towards its surface neighbors
                if len(own) > 1:
                    continue
                link = [v for v in link if node_surfaces.get(v, set()) >= own]
                if len(link) < 3:
                    continue
            q_old = quality([cells[k] for k in star])
            q0, floor = q_old.min(), np.minimum(q_old, o["threshold_deg"]) - 1e-9
            saved = {s: X[s][u].copy() for s in names}
            for move in candidates(u, star, link):
                for s in names:
                    in_plane = own and (s == o["design"] or not loose[u])
                    X[s][u] = saved[s] + (plane(u, s, move[s]) if in_plane else move[s])
                q_new = quality([cells[k] for k in star])
                q1 = q_new.min()
                # no cell of the star may fall below the threshold or its own score below it
                if q1 > q0 + 1e-9 and (q_new >= floor).all() and (best is None or q1 > best[0]):
                    best = (q1, u, {s: X[s][u].copy() for s in names})
                for s in names:
                    X[s][u] = saved[s]
            if o["climb_iterations"]:
                start = best[2] if best is not None and best[1] == u else saved
                climbed = climb(u, star, start, floor, own)
                if (
                    climbed is not None
                    and climbed[0] > q0 + 1e-9
                    and (best is None or climbed[0] > best[0])
                ):
                    best = (climbed[0], u, climbed[1])
        if best is not None and best[0] > before:
            for s in names:
                X[s][best[1]] = best[2][s]
            return True
        return False

    def try_flip23(c):
        tet = cells[c]
        for skip in range(4):
            face = [tet[i] for i in range(4) if i != skip]
            key = tuple(sorted(face))
            if key in surface:
                continue
            other = (node_cells[face[0]] & node_cells[face[1]] & node_cells[face[2]]) - {c}
            if len(other) != 1:
                continue
            d = other.pop()
            if not is_new[d] or label[d] != label[c]:
                continue
            a, b = tet[skip], (set(cells[d]) - set(face)).pop()
            if node_cells[a] & node_cells[b]:
                continue  # edge a-b exists already
            new = [oriented([a, b, face[i], face[j]]) for i, j in ((0, 1), (1, 2), (2, 0))]
            if o["flip_volume_check"] and not same_volume(new, [cells[c], cells[d]]):
                continue
            q = quality(new)
            if (q > 0).all() and q.min() > quality([cells[c], cells[d]]).min():
                replace([c, d], new, label[c])
                return True
        return False

    def try_flip32(c):
        tet = cells[c]
        for i, j in itertools.combinations(range(4), 2):
            a, b = tet[i], tet[j]
            if (min(a, b), max(a, b)) in surface_edges:
                continue
            ring = sorted(node_cells[a] & node_cells[b])
            if len(ring) != 3 or any(not is_new[k] or label[k] != label[c] for k in ring):
                continue
            others = sorted({v for k in ring for v in cells[k]} - {a, b})
            if len(others) != 3 or any(sum(v in cells[k] for k in ring) != 2 for v in others):
                continue  # not a closed ring of three cells around an interior edge
            new = [oriented([a, *others]), oriented([b, *others])]
            if o["flip_volume_check"] and not same_volume(new, [cells[k] for k in ring]):
                continue
            q = quality(new)
            if (q > 0).all() and q.min() > quality([cells[k] for k in ring]).min():
                replace(ring, new, label[c])
                return True
        return False

    def try_edge_removal(c):
        """Removal of an interior edge of ``c`` whose ring holds 4..``edge_ring_max`` new cells
        of one label: the best triangulation of the ring polygon (max-min score, dynamic
        programming) coned to the two edge ends."""
        tet = cells[c]
        for i, j in itertools.combinations(range(4), 2):
            a, b = tet[i], tet[j]
            if (min(a, b), max(a, b)) in surface_edges:
                continue
            ring = sorted(node_cells[a] & node_cells[b])
            n = len(ring)
            if n < 4 or n > o["edge_ring_max"]:
                continue
            if any(not is_new[k] or label[k] != label[c] for k in ring):
                continue
            pairs = [tuple(v for v in cells[k] if v not in (a, b)) for k in ring]
            nbr = {}
            for p_, q_ in pairs:
                nbr.setdefault(p_, []).append(q_)
                nbr.setdefault(q_, []).append(p_)
            if len(nbr) != n or any(len(v) != 2 for v in nbr.values()):
                continue
            poly = [pairs[0][0]]
            prev = None
            while len(poly) < n:
                nxt = next(v for v in nbr[poly[-1]] if v != prev)
                prev = poly[-1]
                poly.append(nxt)
            if poly[0] not in nbr[poly[-1]]:
                continue
            memo = {}

            def tri_q(i_, k_, j_, poly=poly, memo=memo, a=a, b=b):
                key = (i_, k_, j_)
                if key not in memo:
                    t3 = [poly[i_], poly[k_], poly[j_]]
                    memo[key] = quality([oriented([a, *t3]), oriented([b, *t3])]).min()
                return memo[key]

            best = {}
            for gap in range(2, n):
                for i_ in range(n - gap):
                    j_ = i_ + gap
                    cand = []
                    for k_ in range(i_ + 1, j_):
                        left = best[(i_, k_)][0] if k_ - i_ > 1 else np.inf
                        right = best[(k_, j_)][0] if j_ - k_ > 1 else np.inf
                        cand.append((min(left, right, tri_q(i_, k_, j_)), k_))
                    best[(i_, j_)] = max(cand)
            score, _ = best[(0, n - 1)]
            if score <= quality([cells[k] for k in ring]).min():
                continue
            tris, stack = [], [(0, n - 1)]
            while stack:
                i_, j_ = stack.pop()
                if j_ - i_ < 2:
                    continue
                k_ = best[(i_, j_)][1]
                tris.append([poly[i_], poly[k_], poly[j_]])
                stack += [(i_, k_), (k_, j_)]
            diagonals = {
                tuple(sorted((t3[x], t3[y]))) for t3 in tris for x, y in ((0, 1), (1, 2), (0, 2))
            }
            diagonals -= {tuple(sorted((poly[k], poly[(k + 1) % n]))) for k in range(n)}
            if any(node_cells[u] & node_cells[w] for u, w in diagonals):
                continue  # a diagonal is an edge of the mesh already
            new = [oriented([e, *t3]) for t3 in tris for e in (a, b)]
            q = quality(new)
            if not (q > 0).all():
                continue
            ok = all(
                np.isclose(
                    volumes(X[s][np.asarray(new)]).sum(),
                    volumes(X[s][np.asarray([cells[k] for k in ring])]).sum(),
                    rtol=1e-9,
                    atol=0,
                )
                for s in names
            )
            if ok:
                replace(ring, new, label[c])
                return True
        return False

    def outward(face, owner):
        """Whether ``face`` (node order) points away from cell ``owner`` (design state)."""
        p = X[names[0]][face]
        n = np.cross(p[1] - p[0], p[2] - p[0])
        return n @ (p[0] - X[names[0]][cells[owner]].mean(0)) > 0

    def try_peel(c):
        """Removal of a flat new cell on the boundary: two or three of its faces are boundary
        faces of one surface (or of none), its height is below ``peel_height_m`` in every state
        and each other face has one neighbor; the faces it uncovers join that surface (same
        orientation relative to their cell). No node moves or goes."""
        if not o["peel_height_m"] or not is_new[c]:
            return False
        tet = cells[c]
        for s in names:
            p = X[s][tet]
            vol = abs(volumes(p[None])[0])
            areas = [
                np.linalg.norm(np.cross(p[j] - p[i], p[k] - p[i]))
                for i, j, k in ((1, 2, 3), (0, 2, 3), (0, 1, 3), (0, 1, 2))
            ]
            if vol / max(areas) > o["peel_height_m"]:  # min height = 6V / (2 max area)
                return False
        bound, inner = [], []
        for skip in range(4):
            face = [tet[i] for i in range(4) if i != skip]
            other = (node_cells[face[0]] & node_cells[face[1]] & node_cells[face[2]]) - {c}
            if not other:
                bound.append(face)
            elif len(other) == 1:
                inner.append((face, other.pop()))
            else:
                return False
        if len(bound) not in (2, 3):
            return False
        ids = {
            sid_list[surface[tuple(sorted(f))]] if tuple(sorted(f)) in surface else None
            for f in bound
        }
        if len(ids) != 1:
            return False
        sid = ids.pop()
        if any(node_cells[v] == {c} for v in tet):
            return False
        if (
            len(bound) == 2
        ):  # the shared edge of the two uncovered faces must not be on the boundary
            p_, q_ = sorted(set(inner[0][0]) & set(inner[1][0]))
            for k in (node_cells[p_] & node_cells[q_]) - {c}:
                for w in cells[k]:
                    if w in (p_, q_):
                        continue
                    if not ((node_cells[p_] & node_cells[q_] & node_cells[w]) - {k}):
                        return False
        relation = None
        if sid is not None:
            k0 = surface[tuple(sorted(bound[0]))]
            relation = outward(tri_list[k0], c)
        alive[c] = False
        for v in tet:
            node_cells[v].discard(c)
        for f in bound:
            key = tuple(sorted(f))
            if key in surface:
                tri_alive[surface.pop(key)] = False
        for face, d in inner:
            if sid is None:
                continue
            face = list(face)
            if outward(face, d) != relation:
                face = [face[0], face[2], face[1]]
            tri_list.append(face)
            sid_list.append(sid)
            tri_alive.append(True)
            surface[tuple(sorted(face))] = len(tri_list) - 1
            for a, b in itertools.combinations(sorted(face), 2):
                surface_edges.add((a, b))
            for v in face:
                node_triangles.setdefault(v, []).append(len(tri_list) - 1)
        for v in tet:
            node_surfaces[v] = {sid_list[k] for k in node_triangles.get(v, ()) if tri_alive[k]}
            if not node_surfaces[v]:
                del node_surfaces[v]
        peeled.append([int(c), sid])
        return True

    def try_collapse(c):
        tet = cells[c]
        options_ = sorted(
            (float(np.linalg.norm(X[names[0]][u] - X[names[0]][w])), u, w)
            for u in tet
            if movable[u]
            for w in tet
            if w != u
        )
        for d, u, w in options_:
            if d > o["max_collapse_m"]:
                break
            edge = node_cells[u] & node_cells[w]
            if any(not is_new[k] for k in node_cells[u]):
                continue
            nu = {v for k in node_cells[u] for v in cells[k]} - {u}
            nw = {v for k in node_cells[w] for v in cells[k]} - {w}
            opposite = {v for k in edge for v in cells[k]} - {u, w}
            if nu & nw != opposite:
                continue
            changed = sorted(node_cells[u] - edge)
            new = [[w if v == u else v for v in cells[k]] for k in changed]
            q = quality(new)
            before = quality([cells[k] for k in node_cells[u] | node_cells[w]]).min()
            if (q > 0).all() and q.min() > before:
                for k, t in zip(changed, new, strict=True):
                    for v in cells[k]:
                        node_cells[v].discard(k)
                    cells[k] = t
                    for v in t:
                        node_cells[v].add(k)
                for k in edge:
                    alive[k] = False
                    for v in cells[k]:
                        node_cells[v].discard(k)
                movable[u] = False
                return True
        return False

    peeled = []
    report = {"rounds": [], "threshold_deg": o["threshold_deg"]}
    for _ in range(o["rounds"]):
        idx = [k for k in range(len(cells)) if alive[k] and target[k]]
        q = quality([cells[k] for k in idx])
        bad = [idx[k] for k in np.argsort(q, kind="stable") if q[k] < o["threshold_deg"]]
        done = {
            "smooth": 0,
            "flip23": 0,
            "flip32": 0,
            "edge_removal": 0,
            "peel": 0,
            "collapse": 0,
            "bad": len(bad),
            "target_min_score": round(float(q.min()), 3) if len(q) else None,
        }
        for c in bad:
            if not alive[c] or quality([cells[c]])[0] >= o["threshold_deg"]:
                continue
            ops = [("smooth", try_smooth), ("flip23", try_flip23), ("flip32", try_flip32)]
            if o["edge_ring_max"] >= 4:
                ops.append(("edge_removal", try_edge_removal))
            ops.append(("peel", try_peel))
            if o["collapse"]:
                ops.append(("collapse", try_collapse))
            for name, op in ops:
                if op(c):
                    done[name] += 1
                    break
        report["rounds"].append(done)
        log({"improve_new_cells": done})
        if sum(v for k, v in done.items() if k not in ("bad", "target_min_score")) == 0:
            break
    keep = np.flatnonzero(alive)
    parent = np.asarray(parent)[keep]
    out = dict(mesh)
    out["cells"] = np.asarray(cells, np.int64)[keep]
    out["labels"] = np.asarray(label, np.asarray(mesh["labels"]).dtype)[keep]
    out["bases"] = np.asarray(mesh["bases"])[parent]
    out["cell_map"] = np.asarray(mesh["cell_map"])[parent]
    out["states"] = X
    live = np.flatnonzero(tri_alive)
    out["triangles"] = np.asarray(tri_list, np.asarray(mesh["triangles"]).dtype).reshape(-1, 3)[
        live
    ]
    out["surface_ids"] = np.asarray(sid_list, np.asarray(mesh["surface_ids"]).dtype)[live]
    report["peeled_cells_surface"] = peeled
    new_mask = np.asarray(target)[keep]
    q = quality(out["cells"][new_mask])
    report.update(
        {
            "target_cells": int(new_mask.sum()),
            "new_lt_threshold_after": int((q < o["threshold_deg"]).sum()),
            "new_min_deg_after": float(q.min()) if len(q) else None,
        }
    )
    return out, parent, report


def post_quality(mesh, *, new_nodes, pushed_nodes, keep_nodes, new_cells, options=None, log=print):
    """Iterations l and m: state relaxation, sliver removal, state relaxation, sliver removal.

    Never moved: a fixed (marker) node, a disk rim, an aortic lumen or a valve attachment node,
    a node on more than one surface. Free in the non-design states (``relax_states``) and
    movable by the sliver removal (every state): the new nodes and the hinge-pushed nodes, and
    (iteration m) every node within ``band_radius_m`` of disk 174 (the trunk root band: the
    trunk wall from the hinge to the sinutubular junction and the surround and fused tissue
    around it); an old node on a surface moves in its tangent plane, a new node on a surface is
    free in the non-design states and tangential in the sliver removal. Target cells of the
    sliver removal: the new cells and every band cell of the trunk wall, surround and refill
    materials. Returns the mesh, parent (source cell of every output cell) and a report with
    the new-cell and band quality against the stress-free (unloaded) state before and after."""
    from scipy.spatial import cKDTree

    from cardioforger.diagnostics.mesh_quality import tet_quality

    o = {**POST, **(options or {})}
    tri, sid = np.asarray(mesh["triangles"]), np.asarray(mesh["surface_ids"])
    n = len(mesh["markers"])
    surfaces = {}
    for t, s in zip(tri, sid, strict=True):
        for v in t:
            surfaces.setdefault(int(v), set()).add(int(s))
    count = np.array([len(surfaces.get(i, ())) for i in range(n)])
    on_surface = count > 0
    fixed = (np.asarray(mesh["markers"]) != 0) | keep_nodes
    fixed[np.unique(tri[np.isin(sid, list(rc.ORIFICE_SURFACE_IDS.values()))])] = True
    x = np.asarray(mesh["states"]["inflated"])
    disk = x[np.unique(tri[sid == PULMONARY_DISK])]
    band = cKDTree(disk).query(x)[0] <= o["band_radius_m"]
    new_nodes, pushed_nodes = np.asarray(new_nodes, bool), np.asarray(pushed_nodes, bool)
    cells = np.asarray(mesh["cells"])
    labels = np.asarray(mesh["labels"])
    old_vessel = np.zeros(n, bool)  # the 3b aortic wall, band and curtain stay as they are
    old_vessel[np.unique(cells[~np.asarray(new_cells, bool) & np.isin(labels, o["keep_old"])])] = (
        True
    )
    free = (new_nodes | pushed_nodes | (band & (count <= 1) & ~old_vessel)) & ~fixed
    tangential = free & on_surface & ~new_nodes & ~pushed_nodes
    movable = free & (count <= 1)
    band_cells = band[cells].any(1) & np.isin(labels, o["band_materials"])

    def summary(m, cells_new, cells_band):
        c = np.asarray(m["cells"])
        out = {}
        ref = m["states"]["unloaded"]
        for part, sel in (("new", cells_new), ("band", cells_band)):
            v0 = rc.signed_volumes(ref, c[sel])
            out[part] = {"cells": int(np.sum(sel))}
            for name, y in m["states"].items():
                q = tet_quality(y[c[sel]])["min_dihedral_deg"]
                row = {"lt_10deg": int((q < 10).sum()), "min_dihedral_deg": float(q.min())}
                if name != "unloaded":
                    J = rc.signed_volumes(y, c[sel]) / v0
                    row["J_vs_unloaded_min_p1"] = [float(J.min()), float(np.percentile(J, 1))]
                    row["J_lt_0p6"] = int((J < 0.6).sum())
                out[part][name] = row
        return out

    report = {
        "free_nodes": int(free.sum()),
        "tangential_nodes": int(tangential.sum()),
        "band_nodes": int((band & free).sum()),
        "options_mm": {k: (v * 1e3 if k.endswith("_m") else v) for k, v in o.items()},
    }
    new_cells = np.asarray(new_cells, bool)
    report["before"] = summary(mesh, new_cells, band_cells)
    target = new_cells | band_cells
    parent = np.arange(len(cells))
    for k in range(o["passes"]):
        states, report[f"relax_{k + 1}"] = relax_states(mesh, free, tangential=tangential, log=log)
        mesh = {**mesh, "states": states}
        mesh, p, report[f"improve_{k + 1}"] = improve_new_cells(
            mesh, new_cells, movable, target_cells=target, loose=free & ~tangential, log=log
        )
        parent, new_cells, target, band_cells = parent[p], new_cells[p], target[p], band_cells[p]
    for name, y in mesh["states"].items():
        if (rc.signed_volumes(y, mesh["cells"]) <= 0).any():
            raise RuntimeError(f"Trunk post-quality pass inverted a cell in the {name} state")
    lumen = np.asarray(mesh["triangles"])[
        np.isin(mesh["surface_ids"], (TRUNK_LUMEN, TRUNK_PORT, PULMONARY_DISK))
    ]
    edges = np.sort(lumen[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), 1)
    _, uses = np.unique(edges, axis=0, return_counts=True)
    if (uses != 2).any():
        raise RuntimeError("The trunk post-quality pass opened the trunk lumen")
    report["lumen_closed"] = True
    report["after"] = summary(mesh, new_cells, band_cells)
    log({"post_quality": {k: report[k] for k in ("before", "after")}})
    return mesh, parent, report
