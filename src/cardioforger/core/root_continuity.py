"""``prepare-root-continuity``: geometry of.

No input file is changed and nothing here touches the solver. The geometry is staged for
review with :func:`prepare_root_continuity_review`; a data version is written only when the
root wall exists.
"""

import json
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import Delaunay, cKDTree

STATES = ("original", "unloaded", "inflated")
ATRIAL = (32, 33)
LA, RA = 33, 32
SURROUND = (60, 61)
VESSEL = 39
OUTLET_SURFACE = 159
CAVITY_SURFACES = {"LV": 131, "RV": 130, "LA": 133, "RA": 132}
# valve: (block material, cavity closed by the interface disk, cavity that receives the
# hollowed tunnel or None). Atrioventricular disks sit at the atrial rim of the former block
# so the atrial volumes keep their native value; arterial disks close the ventricle.
VALVES = {
    "mitral": (37, 133, 131),
    "tricuspid": (36, 132, 130),
    "aortic": (35, 131, None),
    "pulmonary": (34, 130, None),
}
ORIFICE_SURFACE_IDS = {"mitral": 171, "tricuspid": 172, "aortic": 173, "pulmonary": 174}
LABELS = {
    "fibrous_annulus": "fibrous annulus ring (hollowed valve block 34-37; keeps material id)",
    "orifice_interface": "orifice interface: blood-blood boundary at the annulus plane, kept "
    "as closed cavity cap for volume bookkeeping only, never a wall",
}
DEFAULTS = {
    "blend_m": 16e-3,
    "ring_width_m": 2.5e-3,
    "hinge_tolerance_m": 0.5e-3,
    "wall_m": 2.0e-3,
    "gap_m": 1.9e-3,
}
FACES = np.array([[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]])  # outward for positive tets


# --------------------------------------------------------------------------- basic helpers
def read_tetgen(data):
    """Node states (m), cells, labels, triangles, surface ids, node markers, bases."""
    tetgen = Path(data) / "source/JPhys/tetgen"
    read = lambda name: np.loadtxt(tetgen / name, skiprows=1)  # noqa: E731
    nodes = read("heartT4.node")
    elements = np.loadtxt(tetgen / "heartT4.ele", skiprows=1, dtype=np.int64)
    surfaces = np.loadtxt(tetgen / "heartT4.sur", skiprows=1, dtype=np.int64)
    states = {
        "original": nodes[:, 1:4] * 1e-3,
        "unloaded": read("UnloadedState_Final.node")[:, 1:4] * 1e-3,
        "inflated": read("InflatedState.node")[:, 1:4] * 1e-3,
    }
    return {
        "states": states,
        "cells": elements[:, 1:5] - 1,
        "labels": elements[:, 5],
        "triangles": surfaces[:, 1:4] - 1,
        "surface_ids": surfaces[:, 4],
        "markers": nodes[:, 4].astype(np.int64),
        "bases": read("heartT4.bases")[:, 1:].reshape(-1, 3, 3),
    }


def signed_volumes(x, cells):
    v = x[cells]
    return (
        np.einsum("ij,ij->i", np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), v[:, 3] - v[:, 0]) / 6
    )


def surface_volume_ml(x, triangles):
    p = x[triangles]
    return float(np.einsum("ij,ij->i", p[:, 0], np.cross(p[:, 1], p[:, 2])).sum() / 6 * 1e6)


def _face_keys(faces, n):
    f = np.sort(np.asarray(faces, dtype=np.int64), axis=1)
    return (f[:, 0] * n + f[:, 1]) * n + f[:, 2]


def _cell_faces(cells):
    return cells[:, FACES].reshape(-1, 3), np.repeat(np.arange(len(cells)), 4)


def boundary_faces(cells, mask=None):
    """Outward boundary faces of the selected cells and their owner cell ids."""
    selected = np.arange(len(cells)) if mask is None else np.flatnonzero(mask)
    faces, owner = _cell_faces(cells[selected])
    owner = selected[owner]
    keys = _face_keys(faces, int(cells.max()) + 1)
    _, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)
    keep = counts[inverse] == 1
    return faces[keep], owner[keep]


def face_owners(cells, faces):
    """Owner cell of each face (-1 if none, -2 if two), by node keys."""
    n = int(max(cells.max(), np.max(faces))) + 1
    all_faces, owner = _cell_faces(cells)
    keys = _face_keys(all_faces, n)
    order = np.argsort(keys, kind="stable")
    sorted_keys = keys[order]
    target = _face_keys(faces, n)
    lo = np.searchsorted(sorted_keys, target, "left")
    hi = np.searchsorted(sorted_keys, target, "right")
    result = np.full(len(faces), -1)
    single = hi - lo == 1
    result[single] = owner[order[lo[single]]]
    result[hi - lo > 1] = -2
    return result


def _cell_adjacency(cells):
    faces, owner = _cell_faces(cells)
    keys = _face_keys(faces, int(cells.max()) + 1)
    order = np.argsort(keys, kind="stable")
    k = keys[order]
    same = np.flatnonzero(k[1:] == k[:-1])
    return owner[order[same]], owner[order[same + 1]]


def _closest_distance(points, x, faces, k=12):
    """Unsigned closest distance of points to a triangle set."""
    tri = x[faces]
    _, near = cKDTree(tri.mean(1)).query(points, k=min(k, len(faces)))
    near = near.reshape(len(points), -1)
    best = np.full(len(points), np.inf)
    for column in range(near.shape[1]):
        a, b, c = (tri[near[:, column], i] for i in range(3))
        e0, e1, p = b - a, c - a, points - a
        d00, d01, d11 = (e0 * e0).sum(1), (e0 * e1).sum(1), (e1 * e1).sum(1)
        d20, d21 = (p * e0).sum(1), (p * e1).sum(1)
        den = np.maximum(d00 * d11 - d01 * d01, 1e-30)
        v = np.clip((d11 * d20 - d01 * d21) / den, 0, 1)
        w = np.clip((d00 * d21 - d01 * d20) / den, 0, 1)
        scale = np.maximum(v + w, 1.0)
        v, w = v / scale, w / scale
        point = a + v[:, None] * e0 + w[:, None] * e1
        best = np.minimum(best, np.linalg.norm(points - point, axis=1))
    return best


def inside_cells(points, x, cells, k=24):
    """Whether each point lies in one of ``cells`` (barycentric test on near cells)."""
    centre = x[cells].mean(1)
    _, near = cKDTree(centre).query(points, k=min(k, len(cells)))
    near = near.reshape(len(points), -1)
    inside = np.zeros(len(points), bool)
    for column in range(near.shape[1]):
        v = x[cells[near[:, column]]]
        edges = np.stack([v[:, 1] - v[:, 0], v[:, 2] - v[:, 0], v[:, 3] - v[:, 0]], -1)
        lam = np.linalg.solve(edges, (points - v[:, 0])[..., None])[..., 0]
        inside |= (np.c_[1 - lam.sum(1), lam] >= -1e-12).all(1)
    return inside


def signed_distance_to_material(points, x, cells, mask):
    """Signed distance (m) to the tissue of the selected cells; negative inside."""
    faces, _ = boundary_faces(cells, mask)
    distance = _closest_distance(points, x, faces)
    return np.where(inside_cells(points, x, cells[mask]), -distance, distance)


def _edge_graph(x, cells):
    edges = np.unique(
        np.sort(cells[:, [0, 0, 0, 1, 1, 2, 1, 2, 3, 2, 3, 3]].reshape(-1, 2, 6), axis=1)
        .transpose(0, 2, 1)
        .reshape(-1, 2),
        axis=0,
    )
    length = np.linalg.norm(x[edges[:, 0]] - x[edges[:, 1]], axis=1)
    n = len(x)
    return sparse.coo_matrix(
        (np.r_[length, length], (np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]])),
        shape=(n, n),
    ).tocsr()


# --------------------------------------------------------------------------- 1. atria
def restore_atria(native, source, *, blend_m=DEFAULTS["blend_m"], log=print):
    """Atrial nodes back to their native positions; blended neighbors; surround carried.

    ``native`` and ``source`` are :func:`read_tetgen` dicts of ``data/main`` and the base data
    version (same cells). Returns (states, report).
    """
    from cardioforger.core.aortic_root import follow_contact

    cells, labels = source["cells"], source["labels"]
    if not (
        np.array_equal(cells, native["cells"])
        and np.array_equal(labels, native["labels"])
        and np.array_equal(source["triangles"], native["triangles"])
    ):
        raise ValueError("Atrial restore needs the native and remodelled meshes of one topology")
    n = len(source["states"]["original"])
    atrial = np.zeros(n, bool)
    atrial[np.unique(cells[np.isin(labels, ATRIAL)])] = True
    surround = np.zeros(n, bool)
    surround[np.unique(cells[np.isin(labels, SURROUND)])] = True
    heart_cells = ~np.isin(labels, SURROUND)
    graph = _edge_graph(native["states"]["original"], cells[heart_cells])
    distance = dijkstra(graph, indices=np.flatnonzero(atrial), min_only=True, limit=2 * blend_m)
    s = np.clip(distance / blend_m, 0, 1)
    weight = 1 - (3 * s**2 - 2 * s**3)
    weight[atrial] = 1.0
    weight[surround] = 0.0
    states, contact = {}, {}
    for name in STATES:
        x0, x5 = native["states"][name], source["states"][name]
        heart = x5 + weight[:, None] * (x0 - x5)
        heart[surround] = x0[surround]
        moved, contact[name] = follow_contact(
            x0, heart, cells, labels, source["triangles"], source["surface_ids"]
        )
        moved[~surround] = heart[~surround]
        states[name] = moved
    report = {
        "blend_m": blend_m,
        "atrial_nodes": int(atrial.sum()),
        "blended_non_atrial_nodes": int(((weight > 0) & (weight < 1) & ~atrial).sum()),
        "contact_follow": contact,
    }
    log({"atrial_restore": {k: v for k, v in report.items() if k != "contact_follow"}})
    return states, report


def atrial_restore_audit(native, source, states, cells, labels, triangles, surface_ids):
    """Check quantities of increment 1 per state: LA displacement, cavity volumes, quality."""
    from cardioforger.diagnostics.mesh_quality import _tet_summary, tet_quality

    n = len(states["original"])
    la = np.zeros(n, bool)
    la[np.unique(cells[labels == LA])] = True
    out = {}
    for name in STATES:
        x0, x5, x = native["states"][name], source["states"][name], states[name]
        displacement = np.linalg.norm(x[la] - x0[la], axis=1) * 1e3
        quality = {
            key: _tet_summary(tet_quality(state[cells]))
            for key, state in (("main", x0), ("root5", x5), ("restored", x))
        }
        keep = ("inverted", "slivers_min_dihedral_lt_10deg", "min_dihedral_deg")
        out[name] = {
            "LA_wall_displacement_vs_main_mm": {
                "p50": float(np.median(displacement)),
                "p95": float(np.percentile(displacement, 95)),
                "max": float(displacement.max()),
            },
            "LA_wall_displacement_root5_vs_main_mm_p95_max": [
                float(np.percentile(np.linalg.norm(x5[la] - x0[la], axis=1) * 1e3, 95)),
                float(np.linalg.norm(x5[la] - x0[la], axis=1).max() * 1e3),
            ],
            "cavity_volume_ml_main_root5_restored": {
                str(surface): [
                    round(surface_volume_ml(state, triangles[surface_ids == surface]), 3)
                    for state in (x0, x5, x)
                ]
                for surface in CAVITY_SURFACES.values()
            },
            "quality": {k: {q: v.get(q) for q in keep} for k, v in quality.items()},
            "min_volume_ratio_vs_main_by_material": {
                str(int(m)): round(
                    float(
                        (
                            signed_volumes(x, cells[labels == m])
                            / signed_volumes(x0, cells[labels == m])
                        ).min()
                    ),
                    3,
                )
                for m in np.unique(labels)
            },
        }
    return out


# --------------------------------------------------------------------------- 3. feasibility
def contact_root_world(states, valve_definition, geometry, placement):
    """Rounded contact root vertices registered on each node state (the run's registration)."""
    from cardioforger.valves.shell_frames import register_local_shell

    with np.load(geometry) as saved:
        local = saved["root_vertices_m"]
        inlet = saved["root_inlet_vertex_ids"]
        outlet = saved["root_outlet_vertex_ids"]
    correction = json.loads(Path(placement).read_text())["aortic"]
    correction = (np.asarray(correction["rotation"]), np.asarray(correction["translation_m"]))
    world = {
        name: register_local_shell(local, np.zeros((0, 3)), valve_definition, x, correction)[0]
        for name, x in states.items()
    }
    return world, local, inlet, outlet


def definition_hinge(definition, x):
    """World hinge loop of a prepared valve definition, rigidly moved to the pose ``x``."""
    ids, weights = definition.annulus.source_node_ids, definition.annulus.weights
    reference = (definition.reference_source_nodes_m[ids] * weights[..., None]).sum(1)
    target = (x[ids] * weights[..., None]).sum(1)
    a, b = reference - reference.mean(0), target - target.mean(0)
    u, _, vh = np.linalg.svd(a.T @ b)
    rotation = u @ np.diag([1, 1, np.linalg.det(u @ vh)]) @ vh
    loop = definition.vertices_m[definition.annulus.vertex_ids]
    return (loop - reference.mean(0)) @ rotation + target.mean(0)


def mitral_shell_template(shell_record):
    """MV shell template (local reference vertices, fixed mask) of a beat record, or of its
    fixed copy (``bootstrap/model-inputs/mitral-shell-template.npz``: the only arrays the
    hinge reads from the record)."""
    path = Path(shell_record)
    if path.is_file() and path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as saved:
            return np.asarray(saved["reference_vertices_m"]), np.asarray(saved["fixed"], bool)
    from cardioforger.core.beat_record import BeatRecord

    shell = BeatRecord.open(shell_record).static.shells["mitral"]
    return np.asarray(shell.reference_vertices_m), np.asarray(shell.fixed, bool)


def hinge_loops(x, definitions, root_inlet_world, shell_record=None, placement=None):
    """Leaflet hinge loops at the annulus on pose ``x``.

    Aortic: the rounded contact root inlet ring. Mitral: the fixed vertices of the shell
    template of ``shell_record`` (a run of the default model) when given, otherwise the
    prepared definition's annulus. Tricuspid: the prepared definition's annulus.
    """
    from cardioforger.valves.shell_frames import register_local_shell

    loops = {"aortic": root_inlet_world, "tricuspid": definition_hinge(definitions["tricuspid"], x)}
    loops["mitral"] = definition_hinge(definitions["mitral"], x)
    source = "prepared mitral.npz annulus"
    if shell_record is not None:
        reference, fixed = mitral_shell_template(shell_record)
        correction = json.loads(Path(placement).read_text())["mitral"]
        correction = (np.asarray(correction["rotation"]), np.asarray(correction["translation_m"]))
        world = register_local_shell(
            reference, np.zeros((0, 3)), definitions["mitral"], x, correction
        )[0]
        loops["mitral"] = world[fixed]
        source = f"shell template fixed vertices of {shell_record}"
    return loops, {
        "aortic": "rounded contact root inlet ring",
        "mitral": source,
        "tricuspid": "prepared tricuspid.npz annulus",
        "pulmonary": "none (no leaflets): ring width rule",
    }


def root_wall_feasibility(
    states, cells, labels, root_world, root_local, *, wall_m, gap_m, neighbours=(30, 31, 32, 33)
):
    """Clearance of the contact root to each neighbor tissue, against wall + band.

    A root vertex is feasible for a neighbor when its signed distance to that tissue is at
    least ``wall_m + gap_m`` (wall plus apposition band). For the LV outflow myocardium
    (31) the wall joins the tissue at the annulus, so only the overlap (distance < 0) is a
    violation there. Returns a report; ``feasible`` is False if any vertex fails.
    """
    need = wall_m + gap_m
    z = root_local[:, 2] * 1e3
    theta = np.degrees(np.arctan2(root_local[:, 1], root_local[:, 0])) % 360
    report = {"wall_mm": wall_m * 1e3, "gap_mm": gap_m * 1e3, "states": {}}
    feasible = True
    for name, x in states.items():
        root = root_world[name]
        rows = {}
        for material in neighbours:
            sd = signed_distance_to_material(root, x, cells, labels == material) * 1e3
            limit = 0.0 if material == 31 else need * 1e3
            deficit = np.clip(limit - sd, 0, None)
            short = deficit > 0
            rows[str(material)] = {
                "min_signed_distance_mm": float(sd.min()),
                "vertices_inside_tissue": int((sd < 0).sum()),
                "required_clearance_mm": limit,
                "vertices_short": int(short.sum()),
                "vertices_short_pct": float(100 * short.mean()),
                "deficit_mm_p50_p95_max": [
                    float(np.median(deficit[short])) if short.any() else 0.0,
                    float(np.percentile(deficit[short], 95)) if short.any() else 0.0,
                    float(deficit.max()),
                ],
                "short_vertex_height_mm_min_max": [float(z[short].min()), float(z[short].max())]
                if short.any()
                else None,
                "short_vertex_local_angle_deg_p5_p95": [
                    float(np.percentile(theta[short], 5)),
                    float(np.percentile(theta[short], 95)),
                ]
                if short.any()
                else None,
            }
            feasible &= not short.any()
        report["states"][name] = rows
    report["feasible"] = bool(feasible)
    return report


# --------------------------------------------------------------------------- 2. hollowing
def aortic_stub(cells, labels):
    """Cell ids of the material-39 component that is face-connected to the aortic block."""
    a, b = _cell_adjacency(cells)
    vessel = labels == VESSEL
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
    touching = np.r_[a[vessel[a] & (labels[b] == 35)], b[vessel[b] & (labels[a] == 35)]]
    found = np.unique(component[local[touching]])
    if len(found) != 1:
        raise ValueError("Expected exactly one material-39 vessel on the aortic block")
    return ids[component == found[0]]


def _ring_cells(x, cells, labels, material, removed, width_m):
    """Block cells within ``width_m`` of the block's attachment to other kept tissue."""
    block = labels == material
    a, b = _cell_adjacency(cells)
    faces, owner = _cell_faces(cells)
    keys = _face_keys(faces, len(x))
    other = np.zeros(len(cells), bool)
    other[~block & ~removed & (labels != VESSEL)] = True
    # Lateral faces: block faces shared with kept non-block, non-vessel tissue.
    lateral_pairs = (block[a] & other[b]) | (block[b] & other[a])
    block_side = np.where(block[a[lateral_pairs]], a[lateral_pairs], b[lateral_pairs])
    nb_side = np.where(block[a[lateral_pairs]], b[lateral_pairs], a[lateral_pairs])
    lateral_keys = set()
    for cell, nb in zip(block_side, nb_side, strict=True):
        shared = np.intersect1d(cells[cell], cells[nb])
        lateral_keys.add(tuple(np.sort(shared)))
    lateral = np.array(sorted(lateral_keys), dtype=np.int64)
    ids = np.flatnonzero(block)
    distance = _closest_distance(x[cells[ids]].mean(1), x, lateral)
    ring = np.zeros(len(cells), bool)
    ring[ids[distance <= width_m]] = True
    del keys, owner
    return ring, lateral, ids, distance, block_side


def _boundary_problems(cells, keep):
    """Non-manifold boundary edges and vertices of the kept cells."""
    faces, _ = boundary_faces(cells, keep)
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), 1)
    uniq, counts = np.unique(edges, axis=0, return_counts=True)
    bad_edges = uniq[counts != 2]
    # vertex fans: boundary faces around a vertex must form one edge-connected component
    bad_vertices = []
    incident = {}
    for index, face in enumerate(faces):
        for v in face:
            incident.setdefault(int(v), []).append(index)
    for v, around in incident.items():
        if len(around) < 3:
            continue
        local = faces[around]
        # adjacency of faces in the fan through edges containing v
        others = [tuple(sorted(int(u) for u in f if u != v)) for f in local]
        parent = list(range(len(around)))

        def find(i, parent=parent):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        by_node = {}
        for i, pair in enumerate(others):
            for u in pair:
                by_node.setdefault(u, []).append(i)
        for group in by_node.values():
            for j in group[1:]:
                parent[find(j)] = find(group[0])
        if len({find(i) for i in range(len(around))}) > 1:
            bad_vertices.append(v)
    return bad_edges, np.asarray(bad_vertices, dtype=np.int64)


def _hinge_inside(points, loop):
    """Whether points project inside a star-shaped hinge loop (polar interpolation)."""
    centre = loop.mean(0)
    _, _, vh = np.linalg.svd(loop - centre)

    def polar(p):
        q = (p - centre) @ vh.T
        return np.hypot(q[:, 0], q[:, 1]), np.arctan2(q[:, 1], q[:, 0])

    r_loop, t_loop = polar(loop)
    order = np.argsort(t_loop, kind="stable")
    r, t = polar(points)
    hinge = np.interp(t, t_loop[order], r_loop[order], period=2 * np.pi)
    return r < hinge, r - hinge


def hollow_valve_blocks(
    x,
    cells,
    labels,
    removed,
    *,
    width_m=DEFAULTS["ring_width_m"],
    keep_nodes=(),
    hinges=None,
    hinge_tolerance_m=DEFAULTS["hinge_tolerance_m"],
):
    """Select the fibrous ring of each valve block; the rest of the block is removed.

    With a hinge loop (world points of the leaflet attachment at the annulus) a block cell
    is removed when its centroid projects inside the loop, so nothing of the ring lies
    inside the leaflet hinge seen down the valve axis. Without one (pulmonary: no leaflets
    yet) the ring is every block cell within ``width_m`` of the attachment to myocardium.
    Block cells that share a face with kept tissue and cells holding a ``keep_nodes`` node
    always stay. The selection is repaired until the kept boundary is two-manifold (removed
    cells next to a new non-manifold edge or vertex return to the ring). Returns (removed
    mask, per-valve report with the ring's radial width outside the hinge).
    """
    removed = removed.copy()
    hinges = hinges or {}
    report = {}
    keep_nodes = np.asarray(keep_nodes, dtype=np.int64)
    for valve, (material, _, _) in VALVES.items():
        ring, lateral, ids, distance, attached = _ring_cells(
            x, cells, labels, material, removed, width_m
        )
        rule = f"within {width_m * 1e3:.1f} mm of the attachment"
        outside = None
        if valve in hinges:
            _, outside = _hinge_inside(x[cells[ids]].mean(1), hinges[valve])
            _, corner = _hinge_inside(x[cells[ids]].reshape(-1, 3), hinges[valve])
            ring[ids] = corner.reshape(-1, 4).min(1) >= -hinge_tolerance_m
            rule = (
                "every corner outside the leaflet hinge loop "
                f"(tolerance {hinge_tolerance_m * 1e3:.2f} mm)"
            )
        else:
            ring[attached] = True
            if len(keep_nodes):
                ring[ids[np.isin(cells[ids], keep_nodes).any(1)]] = True
        report[valve] = {
            "rule": rule,
            "block_cells": len(ids),
            "lateral_faces": len(lateral),
            "attached_cells": len(np.unique(attached)),
            "block_cell_distance_to_attachment_mm_max": float(distance.max() * 1e3),
        }
        if outside is not None and ring[ids].any():
            beyond = outside[ring[ids]] * 1e3
            report[valve]["ring_cell_radial_offset_from_hinge_mm_p5_p50_p95"] = [
                float(v) for v in np.percentile(beyond, [5, 50, 95])
            ]
        removed[ids[~ring[ids]]] = True
    base_edges, base_vertices = _boundary_problems(cells, np.ones(len(cells), bool))
    base_edges = {tuple(e) for e in base_edges.tolist()}
    base_vertices = set(base_vertices.tolist())
    repaired = 0
    for _ in range(20):
        bad_edges, bad_vertices = _boundary_problems(cells, ~removed)
        bad_edges = np.array(
            [e for e in bad_edges.tolist() if tuple(e) not in base_edges], int
        ).reshape(-1, 2)
        bad_vertices = np.array([v for v in bad_vertices.tolist() if v not in base_vertices], int)
        if not len(bad_edges) and not len(bad_vertices):
            break
        nodes = np.unique(np.r_[bad_edges.ravel(), bad_vertices])
        block = np.isin(labels, [m for m, _, _ in VALVES.values()])
        refill = removed & block & np.isin(cells, nodes).any(1)
        if not refill.any():
            raise RuntimeError(
                f"Hollowing leaves {len(bad_edges)} non-manifold edges and "
                f"{len(bad_vertices)} vertices outside the valve blocks"
            )
        repaired += int(refill.sum())
        removed[refill] = False
    else:
        raise RuntimeError("Hollowed boundary did not become two-manifold")
    for valve, (material, _, _) in VALVES.items():
        block = labels == material
        report[valve]["ring_cells"] = int((block & ~removed).sum())
        report[valve]["removed_cells"] = int((block & removed).sum())
        report[valve]["removed_volume_ml"] = float(
            signed_volumes(x, cells[block & removed]).sum() * 1e6
        )
    report["manifold_repair_cells_returned"] = repaired
    report["source_boundary_non_manifold_edges_vertices"] = [len(base_edges), len(base_vertices)]
    return removed, report


def _loops(edges):
    """Directed boundary edges -> list of closed vertex cycles."""
    nxt = {}
    for a, b in edges:
        if int(a) in nxt:
            raise ValueError("Boundary loop vertex has two outgoing edges")
        nxt[int(a)] = int(b)
    loops, seen = [], set()
    for start in nxt:
        if start in seen:
            continue
        cycle, v = [], start
        while v not in seen:
            seen.add(v)
            cycle.append(v)
            v = nxt[v]
        if v != start:
            raise ValueError("Open boundary chain")
        loops.append(np.asarray(cycle, dtype=np.int64))
    return loops


def triangulate_loop(x, loop):
    """Disk triangulation of one closed loop using only its vertices.

    Projected on the loop's best-fit plane; Delaunay triangles inside the polygon are kept
    when they reproduce every loop edge, otherwise best-ear clipping (largest minimum
    angle first). Orientation follows the loop direction (right-hand normal).
    """
    p = x[loop]
    centre = p.mean(0)
    _, _, vh = np.linalg.svd(p - centre)
    u, v = vh[0], vh[1]
    normal = np.cross(u, v)
    q = np.c_[(p - centre) @ u, (p - centre) @ v]
    area = 0.5 * np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1])
    if area < 0:
        q[:, 1] *= -1
        normal = -normal
    k = len(loop)

    def inside(points):
        result = np.zeros(len(points), bool)
        for i in range(k):
            a, b = q[i], q[(i + 1) % k]
            cross = ((a[1] > points[:, 1]) != (b[1] > points[:, 1])) & (
                points[:, 0] < (b[0] - a[0]) * (points[:, 1] - a[1]) / (b[1] - a[1] + 1e-300) + a[0]
            )
            result ^= cross
        return result

    triangles = None
    try:
        dt = Delaunay(q).simplices
        dt = dt[inside(q[dt].mean(1))]
        want = {tuple(sorted((i, (i + 1) % k))) for i in range(k)}
        have = {tuple(sorted(e)) for t in dt for e in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0]))}
        if len(dt) == k - 2 and want <= have:
            triangles = dt
    except Exception:
        triangles = None
    if triangles is None:
        remaining = list(range(k))
        triangles = []
        while len(remaining) > 3:
            best, best_angle = None, -1.0
            m = len(remaining)
            for j in range(m):
                i0, i1, i2 = remaining[j - 1], remaining[j], remaining[(j + 1) % m]
                a, b, c = q[i0], q[i1], q[i2]
                if (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]) <= 0:
                    continue
                others = [r for r in remaining if r not in (i0, i1, i2)]
                if others:
                    t = q[others]
                    d1 = (b[0] - a[0]) * (t[:, 1] - a[1]) - (b[1] - a[1]) * (t[:, 0] - a[0])
                    d2 = (c[0] - b[0]) * (t[:, 1] - b[1]) - (c[1] - b[1]) * (t[:, 0] - b[0])
                    d3 = (a[0] - c[0]) * (t[:, 1] - c[1]) - (a[1] - c[1]) * (t[:, 0] - c[0])
                    if ((d1 > 0) & (d2 > 0) & (d3 > 0)).any():
                        continue
                angle = min(_angles(a, b, c))
                if angle > best_angle:
                    best, best_angle = j, angle
            if best is None:
                raise ValueError("Orifice loop is not a simple polygon in its plane")
            m = len(remaining)
            triangles.append((remaining[best - 1], remaining[best], remaining[(best + 1) % m]))
            remaining.pop(best)
        triangles.append(tuple(remaining))
        triangles = np.asarray(triangles)
    triangles = np.asarray(triangles)
    # orient with the loop direction: counter-clockwise in (u, v) means +normal
    a, b, c = (q[triangles[:, i]] for i in range(3))
    ccw = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    triangles[ccw < 0] = triangles[ccw < 0][:, [0, 2, 1]]
    out = loop[triangles]
    planarity = float(np.abs((p - centre) @ normal).max())
    return out, normal, planarity


def _angles(a, b, c):
    def angle(p, q, r):
        u, v = q - p, r - p
        return np.degrees(
            np.arccos(np.clip(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)), -1, 1))
        )

    return angle(a, b, c), angle(b, c, a), angle(c, a, b)


MYOCARDIUM = (30, 31, 32, 33)
# myocardium that may be trimmed inside each hinge: the atria never at the aortic valve
# (the LA there is cleared by the apposition push, not cut)
TRIM_MATERIALS = {"aortic": (30, 31), "mitral": (31, 33), "tricuspid": (30, 32)}


def _hinge_frame(loop):
    """Center and orthonormal rows (in-plane u, v, normal) of a hinge loop's best-fit plane."""
    centre = loop.mean(0)
    _, _, vh = np.linalg.svd(loop - centre)
    return centre, vh


def ring_widths(x, cells, ring, loop, sectors=36):
    """Radial extent outside the hinge of a ring, per angular sector (m; nan if empty)."""
    centre, frame = _hinge_frame(loop)
    corners = x[cells[ring]].reshape(-1, 3)
    _, offset = _hinge_inside(corners, loop)
    q = (corners - centre) @ frame.T
    sector = (
        np.floor((np.arctan2(q[:, 1], q[:, 0]) % (2 * np.pi)) / (2 * np.pi) * sectors)
    ).astype(int) % sectors
    width = np.full(sectors, np.nan)
    for k in range(sectors):
        hit = sector == k
        if hit.any():
            width[k] = offset[hit].max()
    return width


def trim_and_widen(
    x,
    cells,
    labels,
    removed,
    hinges,
    triangles,
    surface_ids,
    *,
    tolerance_m=DEFAULTS["hinge_tolerance_m"],
    axial_window_m=5e-3,
    ring_min_width_m=2e-3,
    widen_axial_m=7e-3,
    rounds=4,
    aortic_up=None,
    log=print,
):
    """Remove myocardium inside each leaflet hinge; widen thin AV rings into myocardium.

    Trim (all hinge valves): a myocardium cell (30-33) node-adjacent to the valve's block or
    to an already trimmed cell is removed when its centroid projects inside the hinge loop by
    more than ``tolerance_m`` and all corners lie within ``axial_window_m`` of the loop
    plane (the sawtooth of the native blocks). Cells that bound a cavity other than the
    valve's own two are never trimmed, so no other chamber opens.
    Widen (mitral, tricuspid): in each 10-degree sector whose ring extends less than
    ``ring_min_width_m`` outside the hinge, kept myocardium cells face-adjacent to the ring,
    within ``widen_axial_m`` of the loop plane and wholly outside the hinge, take the ring's
    material, nearest first, until the sector reaches the width (never into the orifice).
    Returns (removed, labels, trimmed mask, relabeled mask, owner valve per removed cell,
    report).
    """
    removed, labels0, labels = removed.copy(), labels, labels.copy()
    trimmed, relabelled = np.zeros(len(cells), bool), np.zeros(len(cells), bool)
    owner = {}
    np.isin(labels, MYOCARDIUM)
    node_cells = sparse.csr_matrix(
        (np.ones(cells.size), (cells.ravel(), np.repeat(np.arange(len(cells)), 4))),
        shape=(len(x), len(cells)),
    )
    a, b = _cell_adjacency(cells)
    cavity_owner = {
        surface: face_owners(cells, triangles[surface_ids == surface])
        for surface in CAVITY_SURFACES.values()
    }
    report = {}
    for valve in ("aortic", "mitral", "tricuspid"):
        material = VALVES[valve][0]
        loop = hinges[valve]
        centre, frame = _hinge_frame(loop)
        corners = x[cells].reshape(-1, 3)
        _, offset = _hinge_inside(corners, loop)
        offset = offset.reshape(-1, 4)
        signed = (x[cells] - centre) @ frame[2]
        if valve == "aortic" and aortic_up is not None:
            # the root lumen continues above the hinge: clear it up to the STJ
            signed = signed * np.sign(frame[2] @ aortic_up)
            height = np.where(signed > 0, signed / 20e-3, -signed / 6e-3) * axial_window_m
        else:
            height = np.abs(signed)
        centroid_offset = _hinge_inside(x[cells].mean(1), loop)[1]
        inside = (centroid_offset < -tolerance_m) & (height < axial_window_m).all(1)
        allowed_cavities = {s for s in VALVES[valve][1:] if s is not None}
        foreign = np.zeros(len(cells), bool)
        for surface in set(CAVITY_SURFACES.values()) - allowed_cavities:
            hit = cavity_owner[surface]
            foreign[hit[hit >= 0]] = True
        inside &= ~foreign
        front = (labels == material).copy()
        mine = np.zeros(len(cells), bool)
        for _ in range(rounds):
            nodes = np.zeros(len(x), bool)
            nodes[np.unique(cells[front])] = True
            touching = np.asarray(node_cells[nodes].sum(0)).ravel() > 0
            new = touching & np.isin(labels, TRIM_MATERIALS[valve]) & ~removed & inside & ~mine
            if not new.any():
                break
            mine |= new
            front = new
        removed |= mine
        trimmed |= mine
        owner[valve] = mine
        row = {
            "trimmed_cells": int(mine.sum()),
            "trimmed_by_material": {
                str(m): int((mine & (labels == m)).sum())
                for m in MYOCARDIUM
                if (mine & (labels == m)).any()
            },
            "trimmed_volume_ml": float(signed_volumes(x, cells[mine]).sum() * 1e6),
        }
        if valve != "aortic":
            ring = (labels == material) & ~removed
            before = ring_widths(x, cells, ring, loop)
            grown = np.zeros(len(cells), bool)
            for _ in range(12):
                width = ring_widths(x, cells, ring, loop)
                q = (x[cells].mean(1) - centre) @ frame.T
                sector = (
                    np.floor((np.arctan2(q[:, 1], q[:, 0]) % (2 * np.pi)) / (2 * np.pi) * 36)
                ).astype(int) % 36
                thin = ~(width >= ring_min_width_m)
                # grow from the ring or, where a sector has none, from the orifice edge
                seed = ring | (removed & ((labels0 == material) | mine))
                adjacent = np.zeros(len(cells), bool)
                pair = seed[a] & ~seed[b]
                adjacent[b[pair]] = True
                pair = seed[b] & ~seed[a]
                adjacent[a[pair]] = True
                candidate = (
                    adjacent
                    & np.isin(labels, MYOCARDIUM)
                    & ~removed
                    & (offset >= -2 * tolerance_m).all(1)
                    & (offset.min(1) < ring_min_width_m)
                    & (height < widen_axial_m).all(1)
                    & thin[sector]
                )
                if not candidate.any():
                    break
                labels[candidate] = material
                ring |= candidate
                grown |= candidate
            relabelled |= grown
            after = ring_widths(x, cells, ring, loop)
            row.update(
                {
                    "relabelled_cells": int(grown.sum()),
                    "relabelled_by_material": {
                        str(m): int((grown & (labels0 == m)).sum())
                        for m in MYOCARDIUM
                        if (grown & (labels0 == m)).any()
                    },
                    "ring_width_mm_before_min_p50": [
                        float(np.nanmin(before) * 1e3),
                        float(np.nanmedian(before) * 1e3),
                    ],
                    "ring_width_mm_after_min_p10_p50": [
                        float(np.nanmin(after) * 1e3),
                        float(np.nanpercentile(after, 10) * 1e3),
                        float(np.nanmedian(after) * 1e3),
                    ],
                    "sectors_below_min_width": int(np.sum(~(after >= ring_min_width_m))),
                }
            )
        report[valve] = row
    log(
        {
            "trim_and_widen": {
                k: {kk: vv for kk, vv in v.items() if "material" not in kk}
                for k, v in report.items()
            }
        }
    )
    return removed, labels, trimmed, relabelled, owner, report


def build_cavities(
    x, cells, labels, triangles, surface_ids, removed, hinges=None, trimmed_by_valve=None
):
    """Cavity surfaces after hollowing, with one interface disk per orifice.

    Cavity triangles owned by removed cells are dropped. For an atrioventricular valve the
    hole left in the atrial cavity is closed by one disk spanned by its rim nodes; the
    ventricle receives the ring's newly exposed faces (the tunnel through the former block)
    and the same disk with opposite orientation. For an arterial valve the disk closes the
    ventricle and the exposed ring faces stay free (the root side). Returns (cavity
    triangles by surface id, interface disks, report).
    """
    n = len(x)
    owners = face_owners(cells, triangles)
    cavities = {}
    for surface in CAVITY_SURFACES.values():
        mask = surface_ids == surface
        keep = mask & ~((owners >= 0) & removed[np.maximum(owners, 0)])
        cavities[surface] = triangles[keep]
    # newly exposed tissue faces: boundary faces of kept cells that were interior before
    before, _ = boundary_faces(cells)
    after, after_owner = boundary_faces(cells, ~removed)
    before_keys = set(_face_keys(before, n).tolist())
    exposed_mask = np.array([k not in before_keys for k in _face_keys(after, n).tolist()])
    exposed, _exposed_owner = after[exposed_mask], after_owner[exposed_mask]
    interfaces, report = {}, {}
    for valve, (material, near, far) in VALVES.items():
        # exposed faces of this valve's ring (tunnel and top) -> cavity beyond, reversed
        # faces exposed by this valve's removed cells (ring or neighboring myocardium)
        mine_cells = removed & (labels == material)
        if trimmed_by_valve and valve in trimmed_by_valve:
            mine_cells = mine_cells | trimmed_by_valve[valve]
        gone, gone_owner = _cell_faces(cells[mine_cells])
        gone_owner = np.flatnonzero(mine_cells)[gone_owner]
        exposed_keys = _face_keys(exposed, n)
        mine = np.isin(exposed_keys, _face_keys(gone, n))
        side_near = np.zeros(len(exposed), bool)
        if far is not None and trimmed_by_valve and valve in trimmed_by_valve:
            # faces uncovered by trimmed myocardium of the near (atrial) chamber's own wall
            # stay with that chamber; the rest of the passage belongs to the far chamber
            atrial = {133: LA, 132: RA}[near]
            lookup = dict(zip(_face_keys(gone, n).tolist(), gone_owner.tolist(), strict=True))
            for i in np.flatnonzero(mine):
                cell = lookup[int(exposed_keys[i])]
                side_near[i] = trimmed_by_valve[valve][cell] and labels[cell] == atrial
        tunnel = exposed[mine & ~side_near][:, ::-1]  # tissue-outward -> cavity-outward
        if side_near.any():
            cavities[near] = np.concatenate([cavities[near], exposed[side_near][:, ::-1]])
        face_set = cavities[near]
        edges = np.concatenate([face_set[:, [0, 1]], face_set[:, [1, 2]], face_set[:, [2, 0]]])
        key = np.sort(edges, 1)
        _uniq, inverse, counts = np.unique(key, axis=0, return_inverse=True, return_counts=True)
        open_edges = edges[counts[inverse] == 1]
        # the hole of this valve: open edges whose vertices are nodes of this valve block
        block_nodes = np.unique(cells[(labels == material) | mine_cells])
        hole = open_edges[np.isin(open_edges, block_nodes).all(1)]
        starts, count = np.unique(hole[:, 1], return_counts=True)
        if (count > 1).any():
            raise CavityError(f"{valve}: orifice loop is pinched", starts[count > 1])
        loops = _loops(hole[:, ::-1])  # the disk runs opposite to the surface's hole edges
        if len(loops) != 1:
            raise ValueError(f"{valve}: expected one orifice loop, found {len(loops)}")
        disk, _normal, planarity = triangulate_loop(x, loops[0])
        cavities[near] = np.concatenate([cavities[near], disk])
        if far is not None:
            cavities[far] = np.concatenate([cavities[far], tunnel, disk[:, ::-1]])
        interfaces[valve] = disk
        tri = x[disk]
        cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        angles = np.array([min(_angles(*t)) for t in tri])
        report[valve] = {
            "loop_vertices": len(loops[0]),
            "disk_triangles": len(disk),
            "disk_area_mm2": float(np.linalg.norm(cross, axis=1).sum() / 2 * 1e6),
            "disk_equivalent_diameter_mm": float(
                2 * np.sqrt(np.linalg.norm(cross, axis=1).sum() / 2 / np.pi) * 1e3
            ),
            "loop_planarity_max_mm": planarity * 1e3,
            "disk_min_angle_deg_p0_p50": [float(angles.min()), float(np.median(angles))],
            "loop_radial_offset_from_hinge_mm_min_p50": [
                float(np.min(_hinge_inside(x[loops[0]], hinges[valve])[1]) * 1e3),
                float(np.median(_hinge_inside(x[loops[0]], hinges[valve])[1]) * 1e3),
            ]
            if hinges and valve in hinges
            else None,
            "loop_nodes_in_myocardium_only": int(
                (~np.isin(loops[0], np.unique(cells[(labels == material) & ~removed]))).sum()
            ),
            "disk_closes": int(near),
            "tunnel_faces_to": int(far) if far is not None else None,
            "exposed_ring_faces": len(tunnel),
        }
    for surface, faces in cavities.items():
        _check_closed(faces, surface)
    return cavities, interfaces, report


class CavityError(ValueError):
    """A cavity surface that is not closed and manifold; ``nodes`` are the offending ones."""

    def __init__(self, message, nodes):
        super().__init__(message)
        self.nodes = nodes


def _check_closed(faces, surface):
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    unique, inverse, counts = np.unique(
        np.sort(edges, 1), axis=0, return_inverse=True, return_counts=True
    )
    signs = np.where(edges[:, 0] < edges[:, 1], 1, -1)
    bad = (counts != 2) | (np.bincount(inverse, weights=signs) != 0)
    if bad.any():
        raise CavityError(
            f"Cavity {surface} is not closed, manifold and coherently oriented",
            np.unique(unique[bad]),
        )


def compact(states, cells, labels, triangles, surface_ids, markers, bases, removed):
    """Delete removed cells and orphan nodes; renumber. Returns arrays and the node map."""
    kept_cells = ~removed
    used = np.zeros(len(states["original"]), bool)
    used[np.unique(cells[kept_cells])] = True
    old_to_new = np.full(len(used), -1)
    old_to_new[used] = np.arange(used.sum())
    if (old_to_new[triangles] < 0).any():
        raise ValueError("A kept surface triangle references a removed node")
    return {
        "states": {k: v[used] for k, v in states.items()},
        "cells": old_to_new[cells[kept_cells]],
        "labels": labels[kept_cells],
        "bases": bases[kept_cells],
        "triangles": old_to_new[triangles],
        "surface_ids": surface_ids,
        "markers": markers[used],
        "node_map": old_to_new,
        "cell_map": np.flatnonzero(kept_cells),
    }


def _repair_trim(
    x, cells, labels, removed, trimmed, owner, hinges, nodes, cavity_owner, keep_nodes=()
):
    """Fix a non-manifold or pinched boundary at ``nodes`` after trimming.

    First trim further: kept myocardium cells at the nodes whose centroid lies at most
    1.5 mm outside the nearest trimmed valve's hinge join that valve's trim (a pinch is a
    tooth left between trimmed neighbors). Only if there is none, return the trimmed
    cells at the nodes. Returns (removed, trimmed, owner, trimmed more, returned).
    """
    at = np.isin(cells, nodes).any(1)
    candidate = at & ~removed & np.isin(labels, MYOCARDIUM)
    if len(keep_nodes):
        candidate &= ~np.isin(cells, keep_nodes).any(1)
    more = np.zeros(len(cells), bool)
    for valve, mine in owner.items():
        if not mine.any():
            continue
        offset = _hinge_inside(x[cells].mean(1), hinges[valve])[1]
        touching = np.zeros(len(x), bool)
        touching[np.unique(cells[mine])] = True
        foreign = np.zeros(len(cells), bool)
        for surface, hit in cavity_owner.items():
            if surface not in VALVES[valve][1:]:
                foreign[hit[hit >= 0]] = True
        allowed = np.isin(labels, TRIM_MATERIALS[valve])
        pick = candidate & allowed & touching[cells].any(1) & (offset < 1.5e-3) & ~more & ~foreign
        owner[valve] = owner[valve] | pick
        more |= pick
    if more.any():
        removed, trimmed = removed | more, trimmed | more
        return removed, trimmed, owner, int(more.sum()), 0
    back = trimmed & at
    if not back.any():
        raise RuntimeError("Non-manifold boundary after trimming lies outside trimmed cells")
    removed, trimmed = removed & ~back, trimmed & ~back
    for valve in owner:
        owner[valve] = owner[valve] & ~back
    return removed, trimmed, owner, 0, int(back.sum())


FIN_VALENCE = 3


def _remove_fins(
    cells, labels, removed, trimmed, owner, hinges, x, keep_nodes, base_valence, protected
):
    """Trim fins left at the cut: kept cells with a node that removal left in at most
    ``FIN_VALENCE`` cells (the source mesh has none). Such a node is held by one or two
    soft myocardium cells, carries the unbalanced prestress of its removed neighbors, and
    makes the first Newton step of the settled state invert. Only cells next to an
    atrioventricular valve's removed cells, of that valve's trim materials (not its ring), and
    holding no valve attachment node are removed; they join that valve's trim (cavity
    ownership as for trimmed cells). Returns (removed, trimmed, owner, count).
    """
    kept = ~removed
    valence = np.bincount(cells[kept].ravel(), minlength=len(x))
    thin = (valence <= FIN_VALENCE) & (valence < base_valence) & (valence > 0)
    candidate = kept & thin[cells].any(1) & ~protected
    if len(keep_nodes):
        candidate &= ~np.isin(cells, keep_nodes).any(1)
    count = 0
    for valve, (material, _near, far) in VALVES.items():
        if far is None or valve not in owner:
            continue
        gone = (removed & (labels == material)) | owner[valve]
        touching = np.zeros(len(x), bool)
        touching[np.unique(cells[gone])] = True
        pick = candidate & touching[cells].any(1) & np.isin(labels, TRIM_MATERIALS[valve])
        if pick.any():
            owner[valve] = owner[valve] | pick
            removed, trimmed = removed | pick, trimmed | pick
            candidate &= ~pick
            count += int(pick.sum())
    return removed, trimmed, owner, count


def hollow_and_close(
    states,
    mesh,
    *,
    ring_width_m=DEFAULTS["ring_width_m"],
    hinge_tolerance_m=DEFAULTS["hinge_tolerance_m"],
    keep_nodes=(),
    hinges=None,
    trim=False,
    aortic_up=None,
    rounds=4,
    log=print,
):
    """Increment 2 on restored states: stub and cap removal, rings, orifice interfaces.

    With ``trim`` the myocardium inside each hinge is removed and the thin mitral and
    tricuspid rings are widened into myocardium (:func:`trim_and_widen`).
    """
    x = states["original"]
    cells, labels = mesh["cells"], mesh["labels"]
    triangles, surface_ids = mesh["triangles"], mesh["surface_ids"]
    removed = np.zeros(len(cells), bool)
    stub = aortic_stub(cells, labels)
    removed[stub] = True
    removed, rings = hollow_valve_blocks(
        x,
        cells,
        labels,
        removed,
        width_m=ring_width_m,
        keep_nodes=keep_nodes,
        hinges=hinges,
        hinge_tolerance_m=hinge_tolerance_m,
    )
    trim_report, trimmed, relabelled, owner = None, None, None, None
    if trim and hinges:
        removed, labels, trimmed, relabelled, owner, trim_report = trim_and_widen(
            x,
            cells,
            labels,
            removed,
            hinges,
            triangles,
            surface_ids,
            tolerance_m=hinge_tolerance_m,
            aortic_up=aortic_up,
            rounds=rounds,
            log=log,
        )
        # valve attachment nodes keep a holding cell: return trimmed cells that hold them
        keep_nodes = np.asarray(keep_nodes, dtype=np.int64)
        held = np.zeros(len(x), bool)
        held[np.unique(cells[~removed])] = True
        orphan = keep_nodes[~held[keep_nodes]]
        back = trimmed & np.isin(cells, orphan).any(1)
        removed, trimmed = removed & ~back, trimmed & ~back
        for valve in owner:
            owner[valve] = owner[valve] & ~back
        trim_report["returned_for_valve_attachments"] = int(back.sum())
        base_edges, base_vertices = _boundary_problems(cells, np.ones(len(cells), bool))
        base = ({tuple(e) for e in base_edges.tolist()}, set(base_vertices.tolist()))
        trim_report["repair_cells_trimmed_more"] = 0
        trim_report["repair_cells_returned"] = 0
        trim_report["fin_cells_removed"] = 0
        base_valence = np.bincount(cells.ravel(), minlength=len(x))
        cavity_owner = {
            surface: face_owners(cells, triangles[surface_ids == surface])
            for surface in CAVITY_SURFACES.values()
        }
    # fins and boundary repair alternate: fin trimming never takes a cell the repair returned
    protected = np.zeros(len(cells), bool)
    for _outer in range(6):
        fins_now = 0
        if trimmed is not None:
            for _fin_round in range(8):
                removed, trimmed, owner, fins = _remove_fins(
                    cells,
                    labels,
                    removed,
                    trimmed,
                    owner,
                    hinges,
                    x,
                    keep_nodes,
                    base_valence,
                    protected,
                )
                fins_now += fins
                if not fins:
                    break
            trim_report["fin_cells_removed"] += fins_now
        if _outer and not fins_now:
            break
        for _ in range(40):
            nodes = np.zeros(0, int)
            if trimmed is not None:
                bad_edges, bad_vertices = _boundary_problems(cells, ~removed)
                nodes = np.unique(
                    np.r_[
                        np.array(
                            [e for e in bad_edges.tolist() if tuple(e) not in base[0]], int
                        ).ravel(),
                        np.array([v for v in bad_vertices.tolist() if v not in base[1]], int),
                    ]
                )
            if not len(nodes):
                try:
                    cavities, interfaces, disks = build_cavities(
                        x, cells, labels, triangles, surface_ids, removed, hinges, owner
                    )
                    break
                except CavityError as error:
                    if trimmed is None:
                        raise
                    nodes = error.nodes
            before = trimmed.copy()
            removed, trimmed, owner, more, back = _repair_trim(
                x, cells, labels, removed, trimmed, owner, hinges, nodes, cavity_owner, keep_nodes
            )
            protected |= before & ~trimmed
            trim_report["repair_cells_trimmed_more"] += more
            trim_report["repair_cells_returned"] += back
        else:
            raise RuntimeError("Trimmed boundary and cavities did not become two-manifold")
        if trimmed is None:
            break
    if trimmed is not None:
        # fins the repair needed (or that hold valve attachments) join the ring instead
        valence = np.bincount(cells[~removed].ravel(), minlength=len(x))
        thin = (valence <= FIN_VALENCE) & (valence < base_valence) & (valence > 0)
        labels = labels.copy()
        joined = {}
        for valve, (material, _near, far) in VALVES.items():
            if far is None or valve not in owner:
                continue
            gone = (removed & (labels == material)) | owner[valve]
            touching = np.zeros(len(x), bool)
            touching[np.unique(cells[gone])] = True
            pick = (
                ~removed
                & thin[cells].any(1)
                & touching[cells].any(1)
                & np.isin(labels, TRIM_MATERIALS[valve])
            )
            labels[pick] = material
            relabelled |= pick
            joined[valve] = int(pick.sum())
        valence_left = (thin[cells] & ~removed[:, None] & np.isin(labels, MYOCARDIUM)[:, None]).any(
            1
        )
        trim_report["fin_cells_joined_to_ring"] = joined
        trim_report["thin_nodes"] = int(thin.sum())
        trim_report["myocardium_cells_at_thin_nodes_left"] = int(valence_left.sum())
    owners = face_owners(cells, triangles)
    other = ~np.isin(surface_ids, list(CAVITY_SURFACES.values()))
    drop = other & (owners >= 0) & removed[np.maximum(owners, 0)]
    outlet_removed = int((drop & (surface_ids == OUTLET_SURFACE)).sum())
    rows = [(triangles[other & ~drop], surface_ids[other & ~drop])]
    for surface, faces in cavities.items():
        rows.append((faces, np.full(len(faces), surface)))
    for valve, disk in interfaces.items():
        rows.append((disk, np.full(len(disk), ORIFICE_SURFACE_IDS[valve])))
    new_triangles = np.concatenate([r[0] for r in rows])
    new_ids = np.concatenate([r[1] for r in rows])
    out = compact(
        states, cells, labels, new_triangles, new_ids, mesh["markers"], mesh["bases"], removed
    )
    none = np.zeros(len(cells), bool)
    out["trimmed_source_cells"] = none if trimmed is None else trimmed
    out["relabelled_source_cells"] = none if relabelled is None else relabelled
    report = {
        "trim_and_widen": trim_report,
        "aortic_stub_cells": len(stub),
        "outlet_cap_triangles_removed": outlet_removed,
        "rings": rings,
        "orifice_interfaces": disks,
        "removed_cells": int(removed.sum()),
        "nodes_before_after": [len(x), len(out["states"]["original"])],
        "cells_before_after": [len(cells), len(out["cells"])],
    }
    log({"hollow": {k: v for k, v in report.items() if k not in ("rings", "orifice_interfaces")}})
    return out, report


def hollow_audit(native, restored, out, mesh, valve_nodes):
    """Mesh quality, cavity volumes and attachment retention after increment 2."""
    from cardioforger.diagnostics.mesh_quality import _tet_summary, tet_quality

    result = {"quality": {}, "cavity_volume_ml": {}}
    keep = ("cells", "inverted", "slivers_min_dihedral_lt_10deg", "min_dihedral_deg", "mean_ratio")
    for name in STATES:
        x = out["states"][name]
        q = _tet_summary(tet_quality(x[out["cells"]]))
        result["quality"][name] = {k: q.get(k) for k in keep}
        result["quality"][name]["inverted_signed"] = int(
            (signed_volumes(x, out["cells"]) <= 0).sum()
        )
        result["cavity_volume_ml"][name] = {
            str(s): {
                "main": round(
                    surface_volume_ml(
                        native["states"][name], mesh["triangles"][mesh["surface_ids"] == s]
                    ),
                    3,
                ),
                "restored_before_hollowing": round(
                    surface_volume_ml(restored[name], mesh["triangles"][mesh["surface_ids"] == s]),
                    3,
                ),
                "hollowed": round(
                    surface_volume_ml(x, out["triangles"][out["surface_ids"] == s]), 3
                ),
            }
            for s in CAVITY_SURFACES.values()
        }
    retained = {}
    for valve, nodes in valve_nodes.items():
        mapped = out["node_map"][nodes]
        retained[valve] = {
            "source_nodes": len(nodes),
            "missing_after_compaction": int((mapped < 0).sum()),
        }
    result["valve_source_nodes"] = retained
    bad_edges, bad_vertices = _boundary_problems(out["cells"], np.ones(len(out["cells"]), bool))
    result["boundary_non_manifold_edges_vertices"] = [len(bad_edges), len(bad_vertices)]
    return result


def write_tetgen(directory, out, source_tetgen):
    """Write node states, elements, bases and surfaces in the source TetGen format."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for name, file in (
        ("original", "heartT4.node"),
        ("unloaded", "UnloadedState_Final.node"),
        ("inflated", "InflatedState.node"),
    ):
        header = Path(source_tetgen, file).read_text().splitlines()[0].split()
        x = out["states"][name] / 1e-3
        lines = [" ".join([str(len(x)), *header[1:]])]
        lines += [
            f"{i + 1} {p[0]:.9f} {p[1]:.9f} {p[2]:.9f} {int(m)}"
            for i, (p, m) in enumerate(zip(x, out["markers"], strict=True))
        ]
        (directory / file).write_text("\n".join(lines) + "\n")
    cells = out["cells"]
    lines = [f"{len(cells)} 4 1"] + [
        f"{i + 1} {' '.join(str(int(v) + 1) for v in c)} {int(lab)}"
        for i, (c, lab) in enumerate(zip(cells, out["labels"], strict=True))
    ]
    (directory / "heartT4.ele").write_text("\n".join(lines) + "\n")
    lines = [f"{len(cells)} 1"] + [
        f"{i + 1} {' '.join(f'{v:.6f}' for v in b.ravel())}" for i, b in enumerate(out["bases"])
    ]
    (directory / "heartT4.bases").write_text("\n".join(lines) + "\n")
    tri = out["triangles"]
    lines = [f"{len(tri)} 3 2"] + [
        f"{i + 1} {' '.join(str(int(v) + 1) for v in t)} {int(s)} {int(s)}"
        for i, (t, s) in enumerate(zip(tri, out["surface_ids"], strict=True))
    ]
    (directory / "heartT4.sur").write_text("\n".join(lines) + "\n")


# --------------------------------------------------------------------------- driver
def prepare_root_continuity_review(
    source, native, output, *, geometry, placement, shell_record=None, options=None, log=print
):
    """Run increments 1-2 and the root-wall feasibility check; stage a review bundle.

    ``source``: the base data version; ``native``: ``data/main``. ``output`` receives
    ``root-continuity-review.json`` (all check quantities), ``geometry.npz`` (restored and hollowed
    node states, cells, labels, cavities, interfaces, node map) and the hollowed TetGen files under
    ``tetgen/``. Returns the report; ``report["root_wall"]["feasible"]`` False means the root wall
    (increment 3) is refused and no data version is written.
    """
    from cardioforger.valves.valve_geometry import load_valve_geometry

    options = {**DEFAULTS, **(options or {})}
    source, native, output = Path(source), Path(native), Path(output)
    if output.exists():
        raise FileExistsError(f"Use a fresh review directory: {output}")
    root5, main = read_tetgen(source), read_tetgen(native)
    log("Increment 1: restoring the atria to their native positions")
    restored, restore_report = restore_atria(main, root5, blend_m=options["blend_m"], log=log)
    audit1 = atrial_restore_audit(
        main,
        root5,
        restored,
        root5["cells"],
        root5["labels"],
        root5["triangles"],
        root5["surface_ids"],
    )
    definitions = {
        name: load_valve_geometry(source / f"prepared/valves/{name}.npz")
        for name in ("aortic", "mitral", "tricuspid")
    }
    valve_nodes = {
        name: np.unique(
            np.r_[
                d.annulus.source_node_ids.ravel(),
                d.roots.source_node_ids.ravel() if d.roots is not None else np.zeros(0, int),
            ]
        )
        for name, d in definitions.items()
    }
    log("Increment 3 check: contact root against the restored anatomy")
    with np.load(source / "prepared/mechanics/case.npz") as case:
        if not np.array_equal(case["initial_position"], root5["states"]["inflated"]):
            raise ValueError("Source case initial state is not the TetGen inflated state")
    world, local, inlet, _ = contact_root_world(
        restored, definitions["aortic"], geometry, placement
    )
    world5, _, _, _ = contact_root_world(
        root5["states"], definitions["aortic"], geometry, placement
    )
    feasibility = root_wall_feasibility(
        restored,
        root5["cells"],
        root5["labels"],
        world,
        local,
        wall_m=options["wall_m"],
        gap_m=options["gap_m"],
    )
    feasibility["root5_reference"] = root_wall_feasibility(
        {"inflated": root5["states"]["inflated"]},
        root5["cells"],
        root5["labels"],
        {"inflated": world5["inflated"]},
        local,
        wall_m=options["wall_m"],
        gap_m=options["gap_m"],
    )["states"]["inflated"]
    feasibility["zero_wall_zero_gap"] = root_wall_feasibility(
        {"inflated": restored["inflated"]},
        root5["cells"],
        root5["labels"],
        {"inflated": world["inflated"]},
        local,
        wall_m=0.0,
        gap_m=0.0,
    )["states"]["inflated"]
    log("Increment 2: removing the aortic stub and hollowing the valve blocks")
    keep = np.unique(np.concatenate(list(valve_nodes.values())))
    hinges, hinge_sources = hinge_loops(
        restored["original"], definitions, world["original"][inlet], shell_record, placement
    )
    out, hollow_report = hollow_and_close(
        restored,
        root5,
        ring_width_m=options["ring_width_m"],
        hinge_tolerance_m=options["hinge_tolerance_m"],
        keep_nodes=keep,
        hinges=hinges,
        log=log,
    )
    hollow_report["hinge_sources"] = hinge_sources
    audit2 = hollow_audit(main, restored, out, root5, valve_nodes)
    output.mkdir(parents=True)
    write_tetgen(output / "tetgen", out, source / "source/JPhys/tetgen")
    np.savez(
        output / "geometry.npz",
        **{f"restored_{k}_m": v for k, v in restored.items()},
        **{f"hollowed_{k}_m": v for k, v in out["states"].items()},
        cells=out["cells"],
        labels=out["labels"],
        triangles=out["triangles"],
        surface_ids=out["surface_ids"],
        node_map=out["node_map"],
        cell_map=out["cell_map"],
        contact_root_restored_inflated_m=world["inflated"],
        contact_root_root5_inflated_m=world5["inflated"],
    )
    report = {
        "schema": "root-continuity-review-v1",
        "source": str(source),
        "native": str(native),
        "options": options,
        "labels": LABELS,
        "orifice_surface_ids": ORIFICE_SURFACE_IDS,
        "increment_1_atrial_restore": {**restore_report, "audit": audit1},
        "increment_2_hollow": {**hollow_report, "audit": audit2},
        "root_wall": feasibility,
        "data_version_written": False,
        "limits": "Review geometry only: no EP, mapping, valve, coarse-flow or ECG regeneration, "
        "no mechanics. The root wall is refused while root_wall.feasible is false.",
    }
    (output / "root-continuity-review.json").write_text(
        json.dumps(report, indent=1, default=float) + "\n"
    )
    return report
