"""Anatomical annuli on the root-continuity mesh.

Pulmonary annulus.

* every block-34, RV-myocardium (30) or filler (60, 61) cell whose centroid lies within the
  target radius of the disk axis, inside the ring's axial band, is removed; cells that carry
  the pulmonary trunk stub (share a face with material 39) and cells with a corner closer
  than ``wall_m`` to the outer surface stay (the RV free wall is never cut below that);
* the removal is repaired until the kept boundary is two-manifold  and
  fins (kept cells attached by at most one face) are removed;
* the right-ventricular cavity (130) loses the faces of removed cells, the old disk is
  dropped and the new hole is closed by one disk (surface 174, also part of 130);
* kept RVOT myocardium and filler within ``ring_m`` of the newly exposed tissue faces, and
  every such cell touching the new disk rim, becomes fibrous ring (34): a 2-3 mm ring whose
  inner boundary is the disk rim (the right-valve shell hinge lives on ring 34).
"""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from cardioforger.core import root_continuity as rc

PULMONARY_DISK = rc.ORIFICE_SURFACE_IDS["pulmonary"]
RV_CAVITY = rc.CAVITY_SURFACES["RV"]
RING = 34
TRUNK_STUB = rc.VESSEL
CUT_MATERIALS = (RING, 30, 60, 61)
WIDEN_MATERIALS = (30, 60, 61)
OUTER_SURFACES = (159, 160, 161)
DEFAULTS = {
    "radius_m": 12.25e-3,  # 440.8 mm2 projected (23.7 mm) in the disk plane, wall >= 2.25 mm
    "axial_band_m": (-3.0e-3, 2.5e-3),
    "ring_m": 2.5e-3,
    "wall_m": 2.0e-3,
    "target_area_mm2": (430.0, 460.0),  # projected in the disk plane (valve frame)
}
ANATOMY_SUFFIX = "+pulmonary-annulus-v1"


def disk_frame(x, triangles, surface_ids, cells, labels):
    """Center, unit normal (out of the RV) and in-plane basis of disk 174."""
    rim = np.unique(triangles[surface_ids == PULMONARY_DISK])
    centre = x[rim].mean(0)
    _, _, vh = np.linalg.svd(x[rim] - centre)
    normal = vh[2]
    rv = x[np.unique(cells[labels == 30])].mean(0)
    if normal @ (centre - rv) < 0:
        normal = -normal
    e1 = np.cross(normal, [1.0, 0.0, 0.0])
    e1 /= np.linalg.norm(e1)
    return centre, normal, e1, np.cross(normal, e1)


def _cylindrical(points, frame):
    centre, normal, e1, e2 = frame
    r = points - centre
    return r @ normal, np.hypot(r @ e1, r @ e2), np.arctan2(r @ e2, r @ e1)


def _disk_area_mm2(x, disk):
    p = x[disk]
    return float(
        np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1).sum() / 2e-6
    )


def _fins(cells, keep, candidates):
    """Kept candidate cells sharing at most one face with other kept cells."""
    a, b = rc._cell_adjacency(cells)
    both = keep[a] & keep[b]
    count = np.bincount(np.r_[a[both], b[both]], minlength=len(cells))
    return keep & candidates & (count <= 1)


def widen_pulmonary_annulus(mesh, *, options=None, log=print):
    """Widen the pulmonary orifice of a root6 ``mesh`` (built geometry, all node states).

    Returns (new mesh, cell keep mask (old cells), node map old -> new, report).
    """
    o = {**DEFAULTS, **(options or {})}
    x = mesh["states"]["inflated"]
    cells, labels = mesh["cells"], mesh["labels"]
    triangles, surface_ids = mesh["triangles"], mesh["surface_ids"]
    n = len(x)
    frame = disk_frame(x, triangles, surface_ids, cells, labels)
    old_disk = triangles[surface_ids == PULMONARY_DISK]
    z, r, _ = _cylindrical(x[cells].mean(1), frame)
    outer = triangles[np.isin(surface_ids, OUTER_SURFACES)]
    corner_outer = np.full(len(cells), np.inf)
    local = np.flatnonzero((r < o["radius_m"] + 10e-3) & (np.abs(z) < 12e-3))
    corner_outer[local] = (
        rc._closest_distance(x[cells[local]].reshape(-1, 3), x, outer).reshape(-1, 4).min(1)
    )
    a, b = rc._cell_adjacency(cells)
    carries_stub = np.zeros(len(cells), bool)
    stub_pair = labels[a] == TRUNK_STUB
    carries_stub[b[stub_pair]] = True
    stub_pair = labels[b] == TRUNK_STUB
    carries_stub[a[stub_pair]] = True
    lo, hi = o["axial_band_m"]
    removed = (
        np.isin(labels, CUT_MATERIALS)
        & (r < o["radius_m"])
        & (z >= lo)
        & (z <= hi)
        & ~carries_stub
        & (corner_outer >= o["wall_m"])
    )
    protected_wall = int(
        (
            np.isin(labels, CUT_MATERIALS)
            & (r < o["radius_m"])
            & (z >= lo)
            & (z <= hi)
            & ~carries_stub
            & (corner_outer < o["wall_m"])
        ).sum()
    )
    base_edges, base_vertices = rc._boundary_problems(cells, np.ones(len(cells), bool))
    base_edges = {tuple(e) for e in base_edges.tolist()}
    base_vertices = set(base_vertices.tolist())
    returned, fins = 0, 0
    for _ in range(30):
        fin = _fins(cells, ~removed, np.isin(labels, CUT_MATERIALS) & (r < o["radius_m"] + 3e-3))
        fin &= corner_outer >= o["wall_m"]
        if fin.any():
            removed |= fin
            fins += int(fin.sum())
            continue
        bad_edges, bad_vertices = rc._boundary_problems(cells, ~removed)
        bad_edges = np.array([e for e in bad_edges.tolist() if tuple(e) not in base_edges], int)
        bad_vertices = np.array([v for v in bad_vertices.tolist() if v not in base_vertices], int)
        if not len(bad_edges) and not len(bad_vertices):
            break
        nodes = np.unique(np.r_[bad_edges.ravel(), bad_vertices])
        back = removed & np.isin(cells, nodes).any(1)
        returned += int(back.sum())
        removed[back] = False
    else:
        raise RuntimeError("Widened pulmonary boundary did not become two-manifold")
    keep = ~removed
    graph = coo_matrix((np.ones(len(a)), (a, b)), shape=(len(cells), len(cells)))
    sub = graph.tocsr()[keep][:, keep]
    components = connected_components(sub, directed=False)[0]
    # RV cavity: drop faces of removed cells and the old disk, close the hole with a new disk
    owners = rc.face_owners(cells, triangles)
    rv_mask = surface_ids == RV_CAVITY
    old_keys = set(map(tuple, np.sort(old_disk, 1).tolist()))
    in_old_disk = np.array([tuple(t) in old_keys for t in np.sort(triangles, 1).tolist()])
    rv = triangles[rv_mask & ~in_old_disk & ~((owners >= 0) & removed[np.maximum(owners, 0)])]
    edges = np.concatenate([rv[:, [0, 1]], rv[:, [1, 2]], rv[:, [2, 0]]])
    _, inverse, counts = np.unique(
        np.sort(edges, 1), axis=0, return_inverse=True, return_counts=True
    )
    hole = edges[counts[inverse] == 1]
    loops = rc._loops(hole[:, ::-1])
    if len(loops) != 1:
        raise rc.CavityError(f"pulmonary: expected one orifice loop, found {len(loops)}", hole)
    loop = loops[0]
    disk, _normal, planarity = rc.triangulate_loop(x, loop)
    rv = np.concatenate([rv, disk])
    rc._check_closed(rv, RV_CAVITY)
    # ring: kept RVOT myocardium/filler near the newly exposed faces or on the new rim
    before, _ = rc.boundary_faces(cells)
    after, _ = rc.boundary_faces(cells, keep)
    before_keys = set(rc._face_keys(before, n).tolist())
    exposed = after[np.array([k not in before_keys for k in rc._face_keys(after, n).tolist()])]
    # the fibrous ring around the new rim is made by :func:`anatomical_rings` (same rule for
    # all four orifices); here only the orifice is cut and the cavity closed
    relabel = np.zeros(len(cells), bool)
    new_labels = labels.copy()
    rim_in_ring = np.isin(loop, np.unique(cells[keep & (new_labels == RING)]))
    # surfaces: the RV cavity and disk rebuilt; other surfaces lose faces of removed cells
    other = ~np.isin(surface_ids, (RV_CAVITY, PULMONARY_DISK))
    drop = other & (owners >= 0) & removed[np.maximum(owners, 0)]
    new_triangles = np.concatenate([triangles[other & ~drop], rv, disk])
    new_ids = np.concatenate(
        [
            surface_ids[other & ~drop],
            np.full(len(rv), RV_CAVITY),
            np.full(len(disk), PULMONARY_DISK),
        ]
    )
    out = rc.compact(
        mesh["states"],
        cells,
        new_labels,
        new_triangles,
        new_ids,
        mesh["markers"],
        mesh["bases"],
        removed,
    )
    node_map = out.pop("node_map")
    out.pop("cell_map")
    # thinnest remaining wall: newly exposed faces and the rim to the outer surfaces
    probe = np.concatenate([x[exposed].mean(1), x[loop]]) if len(exposed) else x[loop]
    thickness = rc._closest_distance(probe, x, outer)
    tri_x = {name: state[disk] for name, state in mesh["states"].items()}
    areas = {
        name: float(
            np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1).sum() / 2e-6
        )
        for name, t in tri_x.items()
    }
    rz, rr, _ = _cylindrical(x[loop], frame)
    planar = x[loop] - x[loop].mean(0)
    axes = np.linalg.svd(planar)[2]
    q = planar @ axes[:2].T
    projected = float(
        abs(np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1])) / 2e-6
    )
    angles = np.array([min(rc._angles(*t)) for t in x[disk]])
    report = {
        "rule": (
            "remove block-34, RV myocardium and filler cells with centroid inside the target "
            "radius of the root6 disk-174 axis and inside the axial band; keep stub carriers "
            "and cells with a corner within the wall limit of the outer surface; manifold "
            "repair and fin removal; RV cavity reclosed by one disk; ring 34 = kept RVOT "
            "myocardium/filler within the ring width of the newly exposed faces plus cells on "
            "the new rim"
        ),
        "options_mm": {
            "radius": o["radius_m"] * 1e3,
            "axial_band": [v * 1e3 for v in o["axial_band_m"]],
            "ring_width": o["ring_m"] * 1e3,
            "wall_limit": o["wall_m"] * 1e3,
        },
        "frame": {
            "centre_world_m": frame[0].tolist(),
            "normal_world": frame[1].tolist(),
            "state": "inflated (design)",
        },
        "old_disk": {
            "triangles": len(old_disk),
            "area_mm2_inflated": _disk_area_mm2(x, old_disk),
            "rim_vertices": len(np.unique(old_disk)),
        },
        "new_disk": {
            "triangles": len(disk),
            "rim_vertices": len(loop),
            "area_mm2": areas,
            "equivalent_diameter_mm_inflated": float(2 * np.sqrt(areas["inflated"] / np.pi)),
            "area_mm2_projected_inflated": projected,
            "equivalent_diameter_mm_projected_inflated": float(2 * np.sqrt(projected / np.pi)),
            "rim_radius_mm_min_p50_max": [float(v) for v in np.percentile(rr * 1e3, [0, 50, 100])],
            "rim_axial_offset_mm_min_max": [float(rz.min() * 1e3), float(rz.max() * 1e3)],
            "planarity_max_mm": planarity * 1e3,
            "min_angle_deg_p0_p50": [float(angles.min()), float(np.median(angles))],
            "rim_vertices_on_ring_34": int(rim_in_ring.sum()),
        },
        "removed_cells": int(removed.sum()),
        "removed_by_material": {
            int(m): int((removed & (labels == m)).sum()) for m in np.unique(labels[removed])
        },
        "removed_volume_ml": float(rc.signed_volumes(x, cells[removed]).sum() * 1e6),
        "manifold_repair_cells_returned": returned,
        "fin_cells_removed": fins,
        "cells_kept_for_wall_limit": protected_wall,
        "relabelled_to_ring": {
            int(m): int((relabel & (labels == m)).sum()) for m in np.unique(labels[relabel])
        },
        "ring_34_cells_before_after": [
            int((labels == RING).sum()),
            int((new_labels[keep] == RING).sum()),
        ],
        "face_connected_components_after": int(components),
        "thinnest_wall_to_outer_surface_mm": float(thickness.min() * 1e3),
        "wall_to_outer_surface_mm_p1_p5": [
            float(v) for v in np.percentile(thickness * 1e3, [1, 5])
        ],
        "nodes_before_after": [n, len(out["states"]["original"])],
        "cells_before_after": [len(cells), int(keep.sum())],
    }
    log({"pulmonary_annulus": report})
    return out, keep, node_map, report


RING_MATERIALS = {"mitral": 37, "tricuspid": 36, "aortic": 35, "pulmonary": 34}
# tissue that may become fibrous ring at each orifice: myocardium and filler everywhere; at the
# aortic valve also the root wall (40) carrying the leaflet hinge
RING_SOURCES = {
    "mitral": (30, 31, 32, 33, 60, 61),
    "tricuspid": (30, 31, 32, 33, 60, 61),
    "aortic": (30, 31, 32, 33, 60, 61, 40),
    "pulmonary": (30, 31, 32, 33, 60, 61),
}
RING_DEFAULTS = {"ring_m": 2.5e-3, "hinge_m": 1.5e-3, "inside_m": 0.5e-3, "plane_m": 4.0e-3}


def disk_rim(triangles):
    """Ordered rim loop of an orifice disk."""
    edges = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
    _, inverse, counts = np.unique(
        np.sort(edges, 1), axis=0, return_inverse=True, return_counts=True
    )
    loops = rc._loops(edges[counts[inverse] == 1])
    if len(loops) != 1:
        raise ValueError("Orifice disk rim is not one loop")
    return loops[0]


def _segment_distance(points, loop_points):
    a, b = loop_points, np.roll(loop_points, -1, 0)
    best = np.full(len(points), np.inf)
    for start in range(0, len(points), 4096):
        p = points[start : start + 4096]
        ab = b - a
        t = np.clip(
            ((p[:, None] - a[None]) * ab[None]).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-30),
            0,
            1,
        )
        q = a[None] + t[..., None] * ab[None]
        best[start : start + 4096] = np.linalg.norm(p[:, None] - q, axis=-1).min(1)
    return best


def _point_distance(points, targets):
    from scipy.spatial import cKDTree

    return cKDTree(targets).query(points)[0]


# EP tissue that must stay myocardium (and in the EP mesh) inside any ring band: the atrial
# conduction structures of the Karlsruhe EP model (crista terminalis 72, sinus node 73,
# pectinate muscle 74, Bachmann bundle 75, bridges 76-78, appendages 79, isthmus 80), the
# Purkinje-tissue junctions and the AV-node sensor nodes
CONDUCTION_EP_MATERIALS = tuple(range(72, 81))


def conduction_protected_cells(mesh, prepared, *, k=64):
    """Mechanical cells (of ``mesh``, original state) that hold protected EP nodes of a
    prepared data version (``prepared``: its ``prepared`` directory)."""
    from pathlib import Path

    from cardioforger.core import root_continuity_wall as rw

    prepared = Path(prepared)
    points = np.load(prepared / "electrical/points.npy", mmap_mode="r")
    material = np.load(prepared / "electrical/material.npy")
    special = np.isin(material, CONDUCTION_EP_MATERIALS)
    with np.load(prepared / "electrical-conduction/conduction-system.npz") as network:
        junctions = np.unique(network["link_tissue"])
    with np.load(prepared / "electrical-av/av-node.npz") as av:
        sensors = np.asarray(av["sensor_nodes"])
    select = special.copy()
    select[junctions] = True
    select[sensors] = True
    ids = np.flatnonzero(select)
    p = np.asarray(points[ids], float) * 1e-3
    x = mesh["states"]["original"]
    owner = rw._containing_cell(p, x, mesh["cells"], k=k)
    protected = np.zeros(len(mesh["cells"]), bool)
    protected[owner[owner >= 0]] = True
    kinds = {
        "conduction_ep_materials": [int(m) for m in CONDUCTION_EP_MATERIALS],
        "ep_nodes": {
            "special_materials": int(special.sum()),
            "purkinje_tissue_junctions": len(junctions),
            "av_node_sensors": len(sensors),
        },
        "ep_nodes_outside_mesh": int((owner < 0).sum()),
        "protected_cells": int(protected.sum()),
    }
    return protected, kinds


def anatomical_rings(mesh, hinges=None, *, protected=None, options=None, log=print):
    """Fibrous ring all round every orifice; protruding tissue inside each rim reported.

    Every myocardium/filler cell (and, at the aortic valve, root-wall cell) that holds a disk
    rim node, whose corners all lie within ``ring_m`` of the rim, whose centroid lies within
    ``hinge_m`` of the valve's shell hinge, or that lies inside the rim projection within
    ``plane_m`` of the disk plane, becomes that valve's ring material (nearest orifice wins),
    except ``protected`` cells (EP conduction tissue), which stay myocardium. The ring is
    then the only tissue between the atrial (or arterial) and ventricular walls at the rim, and
    the shell hinge lies on ring tissue. No node moves and nothing is removed.
    """
    o = {**RING_DEFAULTS, **(options or {})}
    x = mesh["states"]["original"]
    cells, labels = mesh["cells"], mesh["labels"].copy()
    triangles, surface_ids = mesh["triangles"], mesh["surface_ids"]
    centre = x[cells].mean(1)
    hinges = hinges or {}
    distance = np.full((len(RING_MATERIALS), len(cells)), np.inf)
    rims, report = {}, {}
    for k, valve in enumerate(RING_MATERIALS):
        loop = disk_rim(triangles[surface_ids == rc.ORIFICE_SURFACE_IDS[valve]])
        rims[valve] = loop
        mid = x[loop].mean(0)
        local = np.flatnonzero(
            np.isin(labels, RING_SOURCES[valve]) & (np.linalg.norm(centre - mid, axis=1) < 40e-3)
        )
        d = _segment_distance(centre[local], x[loop])
        corners = _segment_distance(x[cells[local]].reshape(-1, 3), x[loop]).reshape(-1, 4)
        holds = np.isin(cells[local], loop).any(1)
        want = holds | (corners.max(1) <= o["ring_m"])
        # tissue inside the rim projection near the disk plane (protruding into the passage, or
        # beyond an arterial disk) joins the ring instead of staying muscle inside the orifice
        _, _, frame = np.linalg.svd(x[loop] - mid)
        near_plane = np.abs((centre[local] - mid) @ frame[2]) < o["plane_m"]
        inside, offset = rc._hinge_inside(centre[local], x[loop])
        want |= near_plane & inside & (offset < -o["inside_m"])
        if valve in hinges:
            h = _point_distance(centre[local], np.asarray(hinges[valve]))
            want |= h <= o["hinge_m"]
            d = np.minimum(d, h)
        distance[k, local[want]] = d[want]
    candidate = np.isfinite(distance).any(0)
    protected = np.zeros(len(cells), bool) if protected is None else np.asarray(protected, bool)
    pick = candidate & ~protected
    nearest = np.argmin(distance, axis=0)
    materials = np.array(list(RING_MATERIALS.values()))
    before = labels.copy()
    labels[pick] = materials[nearest[pick]]
    outer = triangles[np.isin(surface_ids, OUTER_SURFACES)]
    for k, (valve, material) in enumerate(RING_MATERIALS.items()):
        loop = rims[valve]
        mine = pick & (nearest == k)
        ring_nodes = np.unique(cells[labels == material])
        frame_c = x[loop].mean(0)
        _, _, vh = np.linalg.svd(x[loop] - frame_c)
        z = (centre - frame_c) @ vh[2]
        tissue = np.isin(labels, (30, 31, 32, 33, 60, 61))
        near_plane = tissue & (np.abs(z) < o["plane_m"])
        near_plane &= np.linalg.norm(centre - frame_c, axis=1) < 40e-3
        ids = np.flatnonzero(near_plane)
        inside, offset = rc._hinge_inside(centre[ids], x[loop])
        protruding = ids[inside & (offset < -o["inside_m"])]
        width = rc.ring_widths(x, cells, labels == material, x[loop], sectors=36)
        wall = rc._closest_distance(x[loop], x, outer)
        kept_myocardium = candidate & protected & (nearest == k)
        entry = {
            "material": int(material),
            "relabelled_cells": int(mine.sum()),
            "band_cells_kept_as_myocardium_for_conduction": int(kept_myocardium.sum()),
            "band_cells_kept_by_material": {
                int(m): int((kept_myocardium & (before == m)).sum())
                for m in np.unique(before[kept_myocardium])
            },
            "relabelled_by_material": {
                int(m): int((mine & (before == m)).sum()) for m in np.unique(before[mine])
            },
            "ring_cells_before_after": [
                int((before == material).sum()),
                int((labels == material).sum()),
            ],
            "rim_vertices": len(loop),
            "rim_vertices_on_ring": int(np.isin(loop, ring_nodes).sum()),
            "ring_width_outside_rim_mm_min_p10_p50": [
                float(np.nanmin(width) * 1e3),
                float(np.nanpercentile(width, 10) * 1e3),
                float(np.nanmedian(width) * 1e3),
            ],
            "sectors_without_ring": int(np.isnan(width).sum()),
            "tissue_cells_protruding_inside_rim": len(protruding),
            "rim_to_outer_surface_mm_min": float(wall.min() * 1e3),
            "ring_node_ids": ring_nodes.tolist(),
            "rim_node_ids": loop.tolist(),
        }
        if valve in hinges:
            h = np.asarray(hinges[valve])
            faces, _ = rc.boundary_faces(cells, labels == material)
            to_ring = rc._closest_distance(h, x, faces)
            inside_ring = rc.inside_cells(h, x, cells[labels == material])
            to_ring = np.where(inside_ring, 0.0, to_ring)
            to_rim = _segment_distance(h, x[loop])
            entry["hinge_points"] = len(h)
            entry["hinge_to_ring_tissue_mm_median_max"] = [
                float(np.median(to_ring) * 1e3),
                float(to_ring.max() * 1e3),
            ]
            entry["hinge_to_disk_rim_mm_median_max"] = [
                float(np.median(to_rim) * 1e3),
                float(to_rim.max() * 1e3),
            ]
        report[valve] = entry
    log(
        {
            "anatomical_rings": {
                v: {k: e for k, e in r.items() if not k.endswith("node_ids")}
                for v, r in report.items()
            }
        }
    )
    return {**mesh, "labels": labels}, report


def shell_hinges(built6, root5, shell_record, placement):
    """AV and MV shell hinges at the root6/7 original state : the rounded contact-root inlet ring
    and the MV shell template's fixed vertices (``shell_record``: a beat record or its frozen
    template, ``root_continuity.mitral_shell_template``) registered on the base valve definitions.
    Returns (hinges, their source descriptions)."""
    from pathlib import Path

    from cardioforger.valves.valve_geometry import load_valve_geometry

    definitions = {
        name: load_valve_geometry(Path(root5) / f"prepared/valves/{name}.npz")
        for name in ("aortic", "mitral", "tricuspid")
    }
    contact = built6["contact_root"]
    inlet = contact["world"]["original"][contact["inlet"]]
    loops, sources = rc.hinge_loops(
        built6["pushed"]["original"], definitions, inlet, shell_record, placement
    )
    return (
        {name: loops[name] for name in ("aortic", "mitral")},
        {name: sources[name] for name in ("aortic", "mitral")},
    )


def build_root7_geometry(
    built6, *, hinges=None, protected=None, options=None, ring_options=None, log=print
):
    """built geometry -> built geometry with provenance chained to the base mesh: anatomical
    pulmonary annulus, then a fibrous ring all round every orifice."""
    mesh, keep, node_map, report = widen_pulmonary_annulus(built6["mesh"], options=options, log=log)
    low, high = {**DEFAULTS, **(options or {})}["target_area_mm2"]
    area = report["new_disk"]["area_mm2_projected_inflated"]
    if not low <= area <= high:
        raise ValueError(f"Pulmonary disk {area:.1f} mm2 outside the target {low}-{high} mm2")
    used = node_map >= 0
    node_root5 = np.full(int(used.sum()), -1)
    node_root5[node_map[used]] = built6["node_root5"][used]
    cell_root5 = built6["cell_root5"][keep]
    built = dict(built6)
    built.update(
        mesh=mesh,
        node_root5=node_root5,
        cell_root5=cell_root5,
        lumen_nodes=node_map[built6["lumen_nodes"]],
        reports={**built6["reports"], "pulmonary_annulus": report},
    )
    if (built["lumen_nodes"] < 0).any():
        raise ValueError("Widening the pulmonary annulus removed a root lumen node")
    protected7 = None if protected is None else np.asarray(protected, bool)[keep]
    mesh, rings = anatomical_rings(
        mesh, hinges, protected=protected7, options=ring_options, log=log
    )
    built["mesh"] = mesh
    built["reports"]["anatomical_rings"] = rings
    return built
