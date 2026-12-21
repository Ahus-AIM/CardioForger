"""Electrophysiology stage of the CT-mesh pipeline: EP mesh, rules and the prepared EP chain."""

from __future__ import annotations

import json
import shutil
import time
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from cardioforger.core.hashing import file_sha256
from cardioforger.core.main_model import reference_data_directory

DEFAULT_SOURCE = reference_data_directory()
VENTRICULAR_PARENTS = (30, 31)
ATRIAL_PARENTS = (32, 33)
FAMILY_PARENTS = {"ventricle": VENTRICULAR_PARENTS, "atrium": ATRIAL_PARENTS}
VENTRICULAR_IDS = (1, 2, 3)
RIGHT_ATRIUM_ID, LEFT_ATRIUM_ID = 32, 33
SVC_CAP, IVC_CAP = 181, 182
RA_CAVITY, LA_CAVITY = 132, 133
LV_CAVITY = 131
VEIN_WALL_LABELS = (RIGHT_ATRIUM_ID, 40)  # atrial wall and the passive vessel wall
TRICUSPID_RING = 36
MITRAL_RING = 37


@dataclass(frozen=True)
class EPRules:
    """Rule constants; each carries its root12 measurement."""

    layer_endo_depth: float = 0.17
    layer_epi_depth: float = 0.79
    septum_blend_lo: float = 0.3
    septum_blend_hi: float = 0.7
    sinus_rim_offset_mm: float = 5.2
    # Junction rule (``svc_junction``): the section of the vein lumen is followed from the cap into
    # the atrium in steps. The atrium is reached where the area exceeds ``mouth_body_growth`` times
    # the median area of the stations at least ``reference_gap_mm`` behind (the first ``skip_mm``
    # after the cap are not used: the cap rim is irregular); the mouth is the last station before
    # that whose area is within ``mouth_growth`` times the same median (the start of the flare).
    mouth_step_mm: float = 1.5
    mouth_growth: float = 1.5
    mouth_body_growth: float = 3.0
    mouth_skip_mm: float = 3.0
    mouth_reference_gap_mm: float = 3.0
    mouth_max_length_mm: float = 150.0
    mouth_neighbourhood_mm: float = 160.0
    # candidate site nodes lie at most this far on the vein side of the mouth plane
    mouth_vein_slack_mm: float = 1.0
    sinus_lumped_volume_mm3: float = 65.7
    sinus_row: tuple[float, float, float, float] = (80.0, 0.8, 0.003, 0.0)
    # The ventricular rows upstream (-80, 0.8, 0.003, offsets 0.16-0.172) are removed by
    # ``prepare_conduction``, which also takes the His schedule from them; one placeholder row.
    ventricular_placeholder_row: tuple[float, float, float, float] = (-80.0, 0.8, 0.003, 0.16)
    reverse_tolerance: float = 0.001
    # Weak tips (``prune_weak_tips``): a node of at most ``tip_max_valence`` cells hangs
    # on the mesh by one or two cells; if the positive off-diagonal sum of its stiffness row exceeds
    # ``tip_ratio_floor`` times its diagonal (a row that is not diagonally dominated by its
    # negative couplings: the discrete maximum principle fails by more than the whole self
    # coupling) its cells are removed. Measured on the cohort EP meshes (red level 1, identity
    # deformation): the median row ratio is 0.13 and the 99.9th percentile 0.58; only 27 of 333k
    # nodes of a heart exceed 1.0, the worst a valence-1 node at 2.14 (dihedrals 8-164 degrees).
    tip_max_valence: int = 2
    tip_ratio_floor: float = 1.0
    tip_rounds: int = 4
    # His-Purkinje surface walks (``prepare_conduction_walkable``): when the production walk cannot
    # reach a waypoint because a thin recess of the cavity surface lies between it and the start,
    # the surface handed to the walk drops the triangles that face another triangle of the same
    # surface across less than these gaps (mm, tried in order). The recess found on case 170 is
    # 3-4 mm wide; 3 mm releases it with 7 % of the RV surface area, 5 mm is the limit.
    walk_recess_gaps_mm: tuple[float, ...] = (3.0, 4.0, 5.0)


# ------------------------------------------------------------------------------------- inputs


@dataclass
class EPInputs:
    """Mechanics-side arrays the EP stage reads (coordinates in mm, original configuration)."""

    nodes_mm: np.ndarray
    cells: np.ndarray
    labels: np.ndarray
    basis: np.ndarray
    triangles: np.ndarray
    surface_ids: np.ndarray
    fields: dict
    case_dir: Path | None = None
    provenance: dict = field(default_factory=dict)


def ventricular_depth(d_lv, d_rv, lv_fraction, rules: EPRules):
    """Transmural depth: LV and RV depth fields blended like the fiber frames (bislerp weight)."""
    t = np.clip(
        (lv_fraction - rules.septum_blend_lo) / (rules.septum_blend_hi - rules.septum_blend_lo),
        0,
        1,
    )
    weight = t * t * (3.0 - 2.0 * t)
    d_lv = np.where(np.isnan(d_lv), d_rv, d_lv)
    d_rv = np.where(np.isnan(d_rv), d_lv, d_rv)
    return weight * d_lv + (1.0 - weight) * d_rv


def _fibre_fields(nodes_m, cells, labels, triangles, surface_ids, basis, stored):
    """``d_lv``, ``d_rv``, ``lv_fraction`` per node: stored fiber fields, else regenerated."""
    names = ("d_lv", "d_rv", "lv_fraction")
    if stored is not None:
        for prefix in ("", "node_", "field_"):
            if all(prefix + n in stored.files for n in names):
                return {n: np.asarray(stored[prefix + n], float) for n in names}, {
                    "fibre_fields": "stored in fibres.npz"
                }
    from cardioforger.components.ct_mesh import fibres

    result = fibres.generate_fibres(nodes_m, cells, labels, triangles, surface_ids)
    vent = np.isin(labels, VENTRICULAR_PARENTS)
    # the regenerated frames reproduce the stored frames (same rule, same arrays): a check that the
    # fields belong to the mesh whose frames the EP cells inherit
    cosine = np.abs((result.basis[vent][:, :, 0] * basis[vent][:, :, 0]).sum(1))
    return {n: np.asarray(result.fields[n], float) for n in names}, {
        "fibre_fields": "regenerated with fibres.generate_fibres (not stored in fibres.npz)",
        "regenerated_fibre_axis_agreement_deg_max": float(
            np.degrees(np.arccos(np.clip(cosine, 0, 1))).max()
        ),
    }


def load_inputs(run_dir) -> EPInputs:
    """Inputs from a ``pipeline.run_case`` output directory (``case/case.npz``, ``fibres.npz``)."""
    run_dir = Path(run_dir)
    return inputs_from_case(run_dir / "case", stored_fibres=run_dir / "fibres.npz")


def inputs_from_case(case_dir, stored_fibres=None) -> EPInputs:
    """Inputs from a prepared mechanics case directory (also root12's ``prepared/mechanics``)."""
    case_dir = Path(case_dir)
    with np.load(case_dir / "case.npz") as case:
        nodes_m = np.asarray(case["original_nodes"], float)
        cells = np.asarray(case["cells"], np.int64)
        labels = np.asarray(case["parameters"][:, 10]).round().astype(int)
        basis = np.asarray(case["original_basis"], float)
        triangles = np.asarray(case["triangles"], np.int64)
        surface_ids = np.asarray(case["surface_ids"], np.int64)
    stored = None
    if stored_fibres is not None and Path(stored_fibres).is_file():
        stored = np.load(stored_fibres)
    fields, note = _fibre_fields(nodes_m, cells, labels, triangles, surface_ids, basis, stored)
    return EPInputs(
        nodes_mm=nodes_m * 1000.0,
        cells=cells,
        labels=labels,
        basis=basis,
        triangles=triangles,
        surface_ids=surface_ids,
        fields=fields,
        case_dir=case_dir,
        provenance={"case": str(case_dir), **note},
    )


# ------------------------------------------------------------------------------------ refinement


def _signed_volumes(points, cells):
    edges = points[cells[:, 1:]] - points[cells[:, :1]]
    return np.linalg.det(edges) / 6.0


def red_refine(points, cells, level, node_values=None):
    """Nested red refinement (``coarse_prepare.refine_tetrahedra``) ``level`` times.

    ``node_values`` (n, k) are interpolated linearly like the coordinates. Returns
    ``(points, values, cells, parent)`` with ``parent`` indexing the input cells.
    """
    from cardioforger.electrical.coarse_prepare import EDGES, refine_tetrahedra

    points = np.asarray(points, float)
    cells = np.asarray(cells, np.int64)
    values = None if node_values is None else np.asarray(node_values, float)
    parent = np.arange(len(cells))
    negative = _signed_volumes(points, cells) < 0
    cells = cells.copy()
    cells[negative] = cells[negative][:, [0, 1, 3, 2]]
    for _ in range(level):
        edge_pairs = np.sort(cells[:, EDGES], axis=2).reshape(-1, 2)
        unique = np.unique(edge_pairs, axis=0)
        nodes, children, step, _ = refine_tetrahedra(points, cells)
        if len(nodes) != len(points) + len(unique) or not np.allclose(
            nodes[len(points) :: max(1, len(unique) // 997)],
            points[unique].mean(1)[:: max(1, len(unique) // 997)],
        ):
            raise ValueError("red refinement midpoint order differs from the edge table")
        if values is not None:
            values = np.vstack((values, values[unique].mean(1)))
        points, cells, parent = nodes, children, parent[step]
    return points, values, cells, parent


def _contains_point(points, cells, query, chunk=1_500_000):
    """Cells whose closed tetrahedron contains ``query[i]`` (barycentric >= -1e-9)."""
    inside = np.zeros(len(cells), bool)
    for start in range(0, len(cells), chunk):
        end = min(start + chunk, len(cells))
        tet = points[cells[start:end]]
        edges = (tet[:, 1:] - tet[:, :1]).transpose(0, 2, 1)
        tail = np.linalg.solve(edges, (query[start:end] - tet[:, 0])[..., None])[..., 0]
        bary = np.concatenate((1 - tail.sum(1, keepdims=True), tail), axis=1)
        inside[start:end] = bary.min(1) >= -1e-9
    return inside


def layer_ids(depth, rules: EPRules):
    return np.where(
        depth < rules.layer_endo_depth, 1, np.where(depth >= rules.layer_epi_depth, 3, 2)
    )


@dataclass
class EPMesh:
    points_mm: np.ndarray
    cells: np.ndarray
    material: np.ndarray  # per cell: 1/2/3 ventricular, 32/33 atrial
    parent: np.ndarray  # mechanics cell of each EP cell
    node_family: np.ndarray  # 0 ventricle, 1 atrium
    frames: np.ndarray  # (cells, 3, 3), parent's frame
    depth: np.ndarray  # per cell transmural depth, NaN for atria
    level: int
    pruning: dict = field(default_factory=dict)  # ``prune_weak_tips`` audit per family

    @property
    def volumes_mm3(self):
        return np.abs(_signed_volumes(self.points_mm, self.cells))


def stiffness_row_ratios(points_mm, cells, frames, material, conductivity, nodes):
    """Positive off-diagonal sum over the diagonal of the stiffness rows of ``nodes``.

    The operator is the one the EP model starts from (``coarse_prepare.assemble_operators``,
    identity deformation, the cells' own frames and conductivities); only the cells incident to
    ``nodes`` are assembled, which gives those rows exactly. A node whose row has no positive
    off-diagonal entry has ratio 0 (the discrete maximum principle holds at it)."""
    from cardioforger.electrical.coarse_prepare import assemble_operators

    nodes = np.asarray(nodes, np.int64)
    incident = np.isin(cells, nodes).any(1)
    _, stiffness = assemble_operators(
        points_mm,
        cells[incident],
        frames[incident],
        np.asarray(material)[incident].astype(np.int64),
        conductivity,
    )
    diagonal = stiffness.diagonal()[nodes]
    rows = stiffness.tocsr()[nodes]
    positive = np.maximum(rows.data, 0.0)
    owner = np.repeat(np.arange(len(nodes)), np.diff(rows.indptr))
    total = np.bincount(owner, weights=positive, minlength=len(nodes))
    with np.errstate(divide="ignore", invalid="ignore"):
        return (total - np.maximum(diagonal, 0.0)) / diagonal


def _node_components(cells, count):
    """Connected-component label of every node that belongs to a cell (-1 for the others)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    pairs = np.concatenate([cells[:, [a, b]] for a in range(4) for b in range(a + 1, 4)])
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(count, count))
    _, label = connected_components(graph, directed=False)
    label = label.astype(np.int64)
    label[np.bincount(cells.ravel(), minlength=count) == 0] = -1
    return label


def prune_weak_tips(points_mm, cells, frames, material, conductivity, rules: EPRules):
    """Cells to keep when the weak tips of the mesh are removed; ``(keep, audit)``.

    The red refinement inherits the mechanics numbering, so a mechanics tetrahedron that hangs on
    the tissue by one face (a sliver the mesher leaves at a groove or a stub root) leaves a corner
    child with a node of valence 1; the stiffness row of such a node is the single cell's, and
    flat cells (dihedral angles of 8 and 164 degrees) give positive off-diagonal sums of two to
    three times the diagonal. With mechano-electric feedback the operator is reassembled every
    step from the deformed positions and the voltage at such a node oscillates at the wavefront
    until it is not finite. A node of at most ``tip_max_valence`` cells whose row ratio
    (``stiffness_row_ratios``) exceeds ``tip_ratio_floor`` loses all its cells; the removal can
    expose the next node of the chain, so the rule is repeated (``tip_rounds``). A removal that
    would separate the remaining nodes of the removed cells into different pieces is not made.
    Every other cell, node set, layer id and parent keeps its meaning (the central children that
    carry the forward-mapping query point have no node of valence 1)."""
    count = len(points_mm)
    keep = np.ones(len(cells), bool)
    audit = {"rounds": [], "removed_cells": 0, "kept_for_connectivity": 0}
    for _ in range(rules.tip_rounds):
        live = np.flatnonzero(keep)
        valence = np.bincount(cells[live].ravel(), minlength=count)
        tips = np.flatnonzero((valence > 0) & (valence <= rules.tip_max_valence))
        if not len(tips):
            break
        ratio = stiffness_row_ratios(
            points_mm, cells[live], frames[live], material[live], conductivity, tips
        )
        flagged = tips[ratio > rules.tip_ratio_floor]
        if not len(flagged):
            break
        owned = np.isin(cells[live], flagged)
        trial = keep.copy()
        trial[live[owned.any(1)]] = False
        label = _node_components(cells[trial], count)
        kept = 0
        for node in flagged:
            mine = live[(cells[live] == node).any(1)]
            others = np.unique(cells[mine])
            others = others[(others != node) & (label[others] >= 0)]
            if len(np.unique(label[others])) > 1:
                trial[mine] = True
                kept += 1
        audit["rounds"].append(
            {
                "tips": len(tips),
                "flagged": len(flagged),
                "ratio_max": float(ratio.max()),
                "ratio_flagged": np.sort(ratio[ratio > rules.tip_ratio_floor]).tolist(),
                "kept_for_connectivity": kept,
                "removed_cells": int((keep & ~trial).sum()),
            }
        )
        audit["kept_for_connectivity"] += kept
        if (keep & ~trial).sum() == 0:
            break
        keep = trial
    audit["removed_cells"] = int((~keep).sum())
    return keep, audit


def build_ep_mesh(
    inp: EPInputs,
    level: int = 1,
    rules: EPRules | None = None,
    material_file=None,
    prune: bool = True,
) -> EPMesh:
    """Red-refined EP mesh of the myocardial cells, weak tips removed (``prune_weak_tips``;
    ``prune=False`` keeps the refinement as it is, for comparisons). ``material_file`` is the
    ``materialIntra.def`` whose conductivities define the stiffness rows the removal rule reads."""
    from cardioforger.coupling.feedback import read_conductivity

    rules = rules or EPRules()
    if level < 1:
        raise ValueError("EP refinement level must be at least 1")
    conductivity = read_conductivity(
        material_file or DEFAULT_SOURCE / "source/JPhys/materialFiles/materialIntra.def"
    )
    parts, offset, pruning = [], 0, {}
    for family, parent_labels in FAMILY_PARENTS.items():
        parents = np.flatnonzero(np.isin(inp.labels, parent_labels))
        if not len(parents):
            raise ValueError(f"no mechanics cells of the {family} family {parent_labels}")
        used, local = np.unique(inp.cells[parents], return_inverse=True)
        local = local.reshape(-1, 4)
        points = inp.nodes_mm[used]
        negative = _signed_volumes(points, local) < 0
        local[negative] = local[negative][:, [0, 1, 3, 2]]
        if family == "ventricle":
            values = np.column_stack([inp.fields[n][used] for n in ("d_lv", "d_rv", "lv_fraction")])
            if np.isnan(values[:, [0, 2]]).any():
                raise ValueError("ventricular fibre fields missing at ventricular nodes")
        else:
            values = None
        pts, vals, cells, step = red_refine(points, local, level, values)
        parent_cell = parents[step]
        depth = np.full(len(cells), np.nan)
        material = inp.labels[parent_cell].astype(np.int64)  # atria: 32 / 33
        if family == "ventricle":
            node_depth = ventricular_depth(vals[:, 0], vals[:, 1], vals[:, 2], rules)
            depth = node_depth[cells].mean(1)
            material = layer_ids(depth, rules)
            # the parent centroid carries the parent's own id (forward-mapping query point)
            coarse_depth = ventricular_depth(values[:, 0], values[:, 1], values[:, 2], rules)
            parent_id = layer_ids(coarse_depth[local].mean(1), rules)
            query = points[local].mean(1)[step]
            touching = _contains_point(pts, cells, query)
            material[touching] = parent_id[step[touching]]
        if prune:
            keep, audit = prune_weak_tips(
                pts, cells, inp.basis[parent_cell], material, conductivity, rules
            )
            audit["cells_before"], audit["nodes_before"] = len(cells), len(pts)
            if not keep.all():
                used, renumbered = np.unique(cells[keep], return_inverse=True)
                pts, cells = pts[used], renumbered.reshape(-1, 4)
                parent_cell, material, depth = parent_cell[keep], material[keep], depth[keep]
            audit["cells_after"], audit["nodes_after"] = len(cells), len(pts)
            pruning[family] = audit
        parts.append((pts, cells + offset, parent_cell, material, depth, family))
        offset += len(pts)
    points = np.vstack([p[0] for p in parts])
    cells = np.vstack([p[1] for p in parts])
    parent = np.concatenate([p[2] for p in parts])
    material = np.concatenate([p[3] for p in parts])
    depth = np.concatenate([p[4] for p in parts])
    node_family = np.concatenate([np.full(len(p[0]), i, np.int8) for i, p in enumerate(parts)])
    return EPMesh(
        points, cells, material, parent, node_family, inp.basis[parent], depth, level, pruning
    )


def refinement_sizes(mesh: EPMesh):
    """Nodes and cells of the built level and of the next one (nodes(L+1) = nodes(L) + edges(L))."""
    from cardioforger.electrical.coarse_prepare import EDGES

    pairs = np.sort(mesh.cells[:, EDGES], axis=2).reshape(-1, 2)
    edges = len(np.unique(pairs, axis=0))
    return {
        str(mesh.level): {"nodes": len(mesh.points_mm), "cells": len(mesh.cells)},
        str(mesh.level + 1): {
            "nodes": len(mesh.points_mm) + edges,
            "cells": 8 * len(mesh.cells),
            "note": "exact count, not built",
        },
    }


def node_labels(mesh: EPMesh):
    """Node material (``heart.vec``): the lowest id of the incident cells.

    Reproduces root12's nodal labels for 99.9 % of its ventricular nodes (0.9992 of id 1 / 0.9997 of
    id 2 / 1.0 of id 3 nodes have the lowest incident id equal to their label)."""
    label = np.full(len(mesh.points_mm), 999, np.int64)
    for k in range(4):
        np.minimum.at(label, mesh.cells[:, k], mesh.material)
    return label


# ------------------------------------------------------------------------------------- stimulus


def _surface_nodes(inp: EPInputs, surface):
    return np.unique(inp.triangles[inp.surface_ids == surface])


def ra_cap(inp: EPInputs, surface):
    """Centroid, equivalent radius and nodes of a cap if it closes the RA, else None."""
    triangles = inp.triangles[inp.surface_ids == surface]
    if not len(triangles):
        return None
    nodes = np.unique(triangles)
    in_ra = np.isin(nodes, _surface_nodes(inp, RA_CAVITY)).mean()
    in_la = np.isin(nodes, _surface_nodes(inp, LA_CAVITY)).mean()
    if in_ra < 0.99 or in_la > 0.5:
        return None
    corners = inp.nodes_mm[triangles]
    cross = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    area = np.linalg.norm(cross, axis=1) / 2
    centroid = (corners.mean(1) * area[:, None]).sum(0) / area.sum()
    return {
        "centroid_mm": centroid,
        "radius_mm": float(np.sqrt(area.sum() / np.pi)),
        "area_mm2": float(area.sum()),
        "nodes": nodes,
    }


def _wall_boundary_triangles(inp: EPInputs, centre, radius_mm, labels=VEIN_WALL_LABELS):
    """Boundary triangles (faces owned by one cell) of the atrial and vessel-wall cells within
    ``radius_mm`` of ``centre``. They cover the lumen, whether or not its faces carry a surface id
    (the extended stubs do not), and the outer surface."""
    cells = inp.cells[np.isin(inp.labels, labels)]
    near = np.linalg.norm(inp.nodes_mm[cells].mean(1) - centre, axis=1) <= radius_mm
    cells = cells[near]
    faces = np.concatenate(
        [cells[:, [1, 2, 3]], cells[:, [0, 3, 2]], cells[:, [0, 1, 3]], cells[:, [0, 2, 1]]]
    )
    _, first, count = np.unique(
        np.sort(faces, axis=1), axis=0, return_index=True, return_counts=True
    )
    return faces[first[count == 1]]


def _plane_basis(normal):
    u = np.cross(normal, [1.0, 0.0, 0.0])
    if np.linalg.norm(u) < 0.1:
        u = np.cross(normal, [0.0, 1.0, 0.0])
    u /= np.linalg.norm(u)
    return u, np.cross(normal, u)


def _plane_loop(points, triangles, centre, normal):
    """The smallest closed section of the surface by the plane through ``centre`` that surrounds
    ``centre``: ``(area_mm2, loop_points, loop_centroid)`` or None. The area is the polygon of the
    section points ordered by angle (exact for convex sections)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    height = (points[triangles] - centre) @ normal
    cut = (height.min(1) < 0) & (height.max(1) > 0)
    if not cut.any():
        return None
    tri, h = triangles[cut], height[cut]
    edges = np.stack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]], 1)
    side = np.stack([h[:, [0, 1]], h[:, [1, 2]], h[:, [2, 0]]], 1)
    crossing = side[..., 0] * side[..., 1] < 0
    keep = crossing.sum(1) == 2
    edges, crossing = edges[keep], crossing[keep]
    if not len(edges):
        return None
    order = np.argsort(~crossing, axis=1, kind="stable")[:, :2]
    pair = np.sort(np.take_along_axis(edges, order[..., None], 1), axis=2)
    unique, inverse = np.unique(pair.reshape(-1, 2), axis=0, return_inverse=True)
    segment = inverse.reshape(-1, 2)
    a, b = points[unique[:, 0]], points[unique[:, 1]]
    da, db = (a - centre) @ normal, (b - centre) @ normal
    section = a + (da / (da - db))[:, None] * (b - a)
    graph = coo_matrix(
        (np.ones(len(segment)), (segment[:, 0], segment[:, 1])), shape=(len(section),) * 2
    )
    _, component = connected_components(graph, directed=False)
    u, v = _plane_basis(normal)
    best = None
    for k in np.unique(component):
        loop = section[component == k]
        if len(loop) < 6:
            continue
        angle = np.sort(np.arctan2((loop - centre) @ v, (loop - centre) @ u))
        if np.diff(np.r_[angle, angle[0] + 2 * np.pi]).max() > 0.7 * np.pi:
            continue  # does not surround the center
        centroid = loop.mean(0)
        x, y = (loop - centroid) @ u, (loop - centroid) @ v
        o = np.argsort(np.arctan2(y, x))
        x, y = x[o], y[o]
        area = 0.5 * abs(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
        if best is None or area < best[0]:
            best = (float(area), loop, centroid)
    return best


def _cone(axis, angles_deg, azimuths=8):
    u, v = _plane_basis(axis)
    directions = [axis]
    for angle in np.radians(angles_deg):
        for k in range(azimuths):
            phi = 2 * np.pi * k / azimuths
            directions.append(
                np.cos(angle) * axis + np.sin(angle) * (np.cos(phi) * u + np.sin(phi) * v)
            )
    return directions


def _smallest_section(points, triangles, centre, axis, angles_deg):
    """The section of smallest area among the planes tilted by up to ``angles_deg`` from
    ``axis``: for a tube it is the perpendicular one. ``(loop, direction)`` or None."""
    best = None
    for direction in _cone(axis, angles_deg):
        loop = _plane_loop(points, triangles, centre, direction)
        if loop is not None and (best is None or loop[0] < best[0][0]):
            best = (loop, direction)
    return best


def svc_junction(inp: EPInputs, cap, rules: EPRules):
    """The mouth of the SVC stub on the atrial body, independent of the stub's length.

    The lumen section (boundary of the atrial and vessel-wall cells, labels 32 and 40) is followed
    from the cap towards the atrium: the first plane 3 mm inside the cap is tilted (up to 60
    degrees from the cap normal) to the smallest section, which fixes the vein axis; then every
    ``mouth_step_mm`` the plane is re-centered on the section centroid and re-aimed (a few degrees
    around the trend of the last centroids). The section area is compared with the median area of
    the stations between ``mouth_skip_mm`` and ``mouth_reference_gap_mm`` behind (a robust tube
    calibre: a narrowing near the cap or a stub extended by rings of another calibre does not
    trigger). The atrial body is reached where the area exceeds ``mouth_body_growth`` (3) times that
    median; the mouth is the last station before it that is not above ``mouth_growth`` (1.5) times
    the median, i.e. the start of the flare. The stub must offer three reference stations (about
    9 mm of tube); if the section ends or the length limit is reached before the flare is found
    (a stub of a few millimetres, or no tube at all) the rule is not applicable.

    Returns a dict (``mouth_mm`` along the followed axis, ``centre_mm``, ``axis`` pointing into the
    atrium, the section points ``ring_mm``, ``area_mm2`` and the area profile) or None when the
    rule is not applicable (the caller falls back to the cap rule)."""
    points = inp.nodes_mm
    cap_nodes = points[cap["nodes"]]
    triangles = _wall_boundary_triangles(inp, cap["centroid_mm"], rules.mouth_neighbourhood_mm)
    if len(triangles) < 20:
        return None
    ra_centroid = points[_surface_nodes(inp, RA_CAVITY)].mean(0)
    _, vectors = np.linalg.eigh(np.cov((cap_nodes - cap_nodes.mean(0)).T))
    axis = vectors[:, 0]
    if axis @ (ra_centroid - cap["centroid_mm"]) < 0:
        axis = -axis
    first = _smallest_section(
        points, triangles, cap["centroid_mm"] + axis * rules.mouth_skip_mm, axis, (15, 30, 45, 60)
    )
    if first is None:
        return None
    axis = first[1]
    step, gap = rules.mouth_step_mm, rules.mouth_reference_gap_mm
    stations, centroids = [], []
    centre = cap["centroid_mm"] + axis * 1.0
    mouth = None
    for k in range(int(rules.mouth_max_length_mm / step)):
        found = _smallest_section(points, triangles, centre, axis, (8,))
        if found is None:
            break
        (area, loop, centroid), axis = found
        distance = 1.0 + k * step
        stations.append((distance, area, centroid, axis, loop))
        centroids.append(centroid)
        past = [a for d, a, *_ in stations[:-1] if rules.mouth_skip_mm <= d <= distance - gap]
        if len(past) >= 3 and area > rules.mouth_body_growth * float(np.median(past)):
            reference = float(np.median(past))
            mouth = len(stations) - 1
            while mouth > 0 and stations[mouth][1] > rules.mouth_growth * reference:
                mouth -= 1
            break
        if len(centroids) > 1:
            trend = centroid - centroids[max(0, len(centroids) - 4)]
            if np.linalg.norm(trend) > 1e-6 and trend @ axis > 0:
                axis = 0.5 * axis + 0.5 * trend / np.linalg.norm(trend)
                axis /= np.linalg.norm(axis)
        centre = centroid + axis * step
    if mouth is None:
        return None  # no atrial flare after a few stations of tube: the rule does not apply
    distance, area, centroid, direction, loop = stations[mouth]
    return {
        "mouth_mm": float(distance),
        "centre_mm": centroid,
        "axis": direction,
        "ring_mm": loop,
        "area_mm2": area,
        "profile": [(float(d), float(a)) for d, a, *_ in stations],
    }


def _cap_rule_target(inp: EPInputs, cap, ra_centroid, rules: EPRules):
    """The earlier rule: 5.2 mm beyond the cap's equivalent radius along IVC to SVC."""
    ivc = ra_cap(inp, IVC_CAP)
    origin = ivc["centroid_mm"] if ivc is not None else ra_centroid
    axis = cap["centroid_mm"] - origin
    axis /= np.linalg.norm(axis)
    target = cap["centroid_mm"] + axis * (cap["radius_mm"] + rules.sinus_rim_offset_mm)
    return target, "IVC cap 182" if ivc is not None else "RA cavity centroid"


def sinus_site(inp: EPInputs, mesh: EPMesh, rules: EPRules):
    """The EP node of the sinus site (RA wall) and how it was chosen.

    With an RA cap 181 (SVC) the site is anchored at the SVC-RA junction (``svc_junction``), not at
    the cap, which for a CT stub lies tens of millimetres up the vein and moves with the stub's
    length: target = the mean of the mouth section's points within 25 degrees of the lateral
    direction (from the left ventricular cavity centroid to the RA cavity centroid, projected on
    the mouth plane), the
    nearest conducting RA node on the atrial side of the mouth plane. Only nodes of the atrial EP
    mesh (cells 32) are candidates, so stub cells beyond the mouth may be label 32 or the passive
    vessel wall 40. Where no section can be followed the earlier cap rule (target 5.2 mm beyond the
    cap radius along the IVC-SVC axis, nearest RA node; the root12 calibration) is used and the
    reason is reported under ``junction_unavailable``. Without an RA cap 181 (closed RA, or 181
    numbered for a pulmonary vein): the RA node farthest from the tricuspid ring along the
    ring-to-RA-centroid direction (13.0 mm from root12's stimulated center, the best of four tried
    rules; reported as a fallback).
    """
    ra_cells = mesh.cells[mesh.material == RIGHT_ATRIUM_ID]
    ra_nodes = np.unique(ra_cells)
    points = mesh.points_mm
    ra_centroid = inp.nodes_mm[_surface_nodes(inp, RA_CAVITY)].mean(0)
    cap = ra_cap(inp, SVC_CAP)
    info = {"ra_nodes": len(ra_nodes)}
    if cap is not None:
        legacy_target, axis_from = _cap_rule_target(inp, cap, ra_centroid, rules)
        legacy = ra_nodes[np.argmin(np.linalg.norm(points[ra_nodes] - legacy_target, axis=1))]
        junction = svc_junction(inp, cap, rules)
        info.update(
            fallback=False,
            cap_centroid_mm=cap["centroid_mm"].tolist(),
            cap_radius_mm=cap["radius_mm"],
            cap_rule_site_mm=points[legacy].tolist(),
        )
        if junction is not None:
            centre, axis, ring = junction["centre_mm"], junction["axis"], junction["ring_mm"]
            lv = _surface_nodes(inp, LV_CAVITY)
            reference = inp.nodes_mm[lv].mean(0) if len(lv) else inp.nodes_mm.mean(0)
            side = ra_centroid - reference
            side -= axis * (side @ axis)
            side /= np.linalg.norm(side)
            offset = ring - centre
            along = offset @ side / np.maximum(np.linalg.norm(offset, axis=1), 1e-9)
            sector = along >= np.cos(np.radians(25.0))
            target = ring[sector].mean(0) if sector.any() else ring[np.argmax(along)]
            atrial_side = (points[ra_nodes] - centre) @ axis >= -rules.mouth_vein_slack_mm
            candidates = ra_nodes[atrial_side] if atrial_side.any() else ra_nodes
            site = candidates[np.argmin(np.linalg.norm(points[candidates] - target, axis=1))]
            info.update(
                rule="svc_junction",
                mouth_distance_from_cap_mm=junction["mouth_mm"],
                mouth_centre_mm=centre.tolist(),
                mouth_axis=axis.tolist(),
                mouth_area_mm2=junction["area_mm2"],
                lateral_direction=side.tolist(),
                target_mm=target.tolist(),
                target_to_site_mm=float(np.linalg.norm(points[site] - target)),
                site_to_cap_rule_site_mm=float(np.linalg.norm(points[site] - points[legacy])),
                section_profile=[[round(d, 1), round(a, 1)] for d, a in junction["profile"][::2]],
            )
        else:
            site = legacy
            info.update(
                rule="svc_cap",
                axis_from=axis_from,
                target_mm=legacy_target.tolist(),
                target_to_site_mm=float(np.linalg.norm(points[site] - legacy_target)),
                junction_unavailable="no vein lumen with an atrial flare was found from cap 181",
            )
    else:
        ring = inp.nodes_mm[np.unique(inp.cells[inp.labels == TRICUSPID_RING])]
        direction = ra_centroid - ring.mean(0)
        direction /= np.linalg.norm(direction)
        site = ra_nodes[np.argmax(points[ra_nodes] @ direction)]
        info.update(
            rule="farthest_from_tricuspid_ring",
            fallback=True,
            reason=(
                "no RA cap 181 (the surface is absent or closes a pulmonary vein)"
                if (inp.surface_ids == SVC_CAP).any()
                else "no cap 181 in the mesh (RA mouths closed)"
            ),
            direction=direction.tolist(),
        )
    info["site_mm"] = points[site].tolist()
    return int(site), ra_nodes, info


def nodal_volumes_mm3(mesh: EPMesh):
    """Lumped volume per node: a quarter of each incident cell (the mass matrix row sum)."""
    out = np.zeros(len(mesh.points_mm))
    quarter = mesh.volumes_mm3 / 4.0
    for k in range(4):
        np.add.at(out, mesh.cells[:, k], quarter)
    return out


def sinus_stimulus(inp: EPInputs, mesh: EPMesh, rules: EPRules):
    """Rows [node, amplitude, period, duration, offset] of the sinus site and its report."""
    site, ra_nodes, info = sinus_site(inp, mesh, rules)
    volume = nodal_volumes_mm3(mesh)
    order = ra_nodes[
        np.argsort(np.linalg.norm(mesh.points_mm[ra_nodes] - mesh.points_mm[site], axis=1))
    ]
    take = int(np.searchsorted(np.cumsum(volume[order]), rules.sinus_lumped_volume_mm3)) + 1
    nodes = np.sort(order[: min(take, len(order))])
    amplitude, period, duration, offset = rules.sinus_row
    rows = np.column_stack(
        [
            nodes,
            np.full(len(nodes), amplitude),
            np.full(len(nodes), period),
            np.full(len(nodes), duration),
            np.full(len(nodes), offset),
        ]
    )
    spread = np.linalg.norm(mesh.points_mm[nodes] - mesh.points_mm[site], axis=1)
    info.update(
        nodes=len(nodes),
        lumped_volume_mm3=float(volume[nodes].sum()),
        target_lumped_volume_mm3=rules.sinus_lumped_volume_mm3,
        max_radius_from_site_mm=float(spread.max()),
        root12_reference={"nodes": 413, "lumped_volume_mm3": 65.7, "max_radius_mm": 4.35},
    )
    return rows, info


def placeholder_ventricular_row(mesh: EPMesh, labels, rules: EPRules):
    """One ventricular row: ``prepare_conduction`` takes the His schedule from ventricular rows."""
    node = int(np.flatnonzero(labels == 1)[0])
    amplitude, period, duration, offset = rules.ventricular_placeholder_row
    return np.array([[node, amplitude, period, duration, offset]])


# ---------------------------------------------------------------------------------- stage files


def write_stimulation(path, rows):
    with open(path, "w") as handle:
        for node, amplitude, period, duration, offset in rows:
            handle.write(
                f"{int(node)} {amplitude:.3f} {period:.3f} {duration:.3f} {offset:.3f} Ii\n"
            )


def write_source_files(stage: Path, source: Path, mesh: EPMesh, labels, rows, material_order):
    """``source/JPhys`` and ``source/cell-fixtures`` of a stage: fixtures and definitions copied
    from ``source`` (pinned, small), ``heart.vec`` and ``stimulation.acnd`` from the rules."""
    from cardioforger.core.septum import write_petsc_vector

    jphys = stage / "source/JPhys"
    for sub in ("geoFiles", "materialFiles", "settings", "stimFiles"):
        (jphys / sub).mkdir(parents=True, exist_ok=True)
    (stage / "source/cell-fixtures").mkdir(parents=True, exist_ok=True)
    for name in ("materialFiles/materialIntra.def", "settings/IV.aclt"):
        shutil.copyfile(source / "source/JPhys" / name, jphys / name)
    for path in sorted((source / "source/cell-fixtures").iterdir()):
        shutil.copyfile(path, stage / "source/cell-fixtures" / path.name)
    write_petsc_vector(jphys / "geoFiles/heart.vec", np.asarray(labels, float))
    write_stimulation(jphys / "stimFiles/stimulation.acnd", rows)
    return {
        name: file_sha256(jphys / name)
        for name in (
            "materialFiles/materialIntra.def",
            "settings/IV.aclt",
            "geoFiles/heart.vec",
            "stimFiles/stimulation.acnd",
        )
    }


# ------------------------------------------------------------------------------------- the chain


def own_parent_reverse_owners(mapping_dir, mesh: EPMesh, case_path, tolerance_mm=1e-3):
    """Make the reference position of every EP node continuous across the mechanics cells.

    ``prepare_ep_mapping`` gives each EP node the mechanics cell that contains it (original
    coordinates), preferring the deepest interior. Where the mechanics mesh overlaps itself (two
    sheets of tissue interpenetrate) that cell can belong to the other sheet, and the node's
    unloaded reference position then comes from a different deformation than its neighbors':
    EP cells invert in the reference and ``prepare_feedback`` flags them. An EP node belongs to the
    mechanics cells its own EP cells were refined from (``mesh.parent``). A node whose owner is not
    one of them *and* whose reference position differs from the best own parent's by more than
    ``tolerance_mm`` takes that parent (deepest barycentric interior, same signed unclipped
    weights); every other node keeps the production owner, so a conforming mesh is unchanged.
    The mapping fingerprint is rewritten. Returns the audit counts."""
    import hashlib

    mapping_dir, case_path = Path(mapping_dir), Path(case_path)
    with np.load(mapping_dir / "mapping.npz") as stored:
        arrays = {name: stored[name] for name in stored.files}
    with np.load(case_path) as case:
        original, reference = (
            np.asarray(case["original_nodes"], float),
            np.asarray(case["nodes"], float),
        )
        mechanics = np.asarray(case["cells"], np.int64)
        case_arrays = {
            "initial_position": case["initial_position"]
            if "initial_position" in case.files
            else case["nodes"]
        }
    initial = np.asarray(case_arrays["initial_position"], float)
    owner, mapped = arrays["reverse_elements"], arrays["reverse_mapped"].astype(bool)
    count, total = len(mesh.points_mm), len(mechanics)
    original_ep = (mesh.points_mm.astype(np.float32) / 1000).astype(np.float64)

    def invalid_counts(a):
        """Reference-invalid and current-invalid EP cells (production's flags, replayed)."""

        def at(nodes):
            moved = (nodes[a["reverse_points"]] * a["reverse_weights"][..., None]).sum(1)
            return np.where(mapped[:, None], moved, original_ep)

        v_ref = _signed_volumes(at(reference), mesh.cells)
        v_now = _signed_volumes(at(initial), mesh.cells)
        with np.errstate(all="ignore"):
            determinant = v_now / v_ref
        return (
            int((~(np.isfinite(v_ref) & (v_ref > 0))).sum()),
            int((~(np.isfinite(determinant) & (determinant > 0))).sum()),
        )

    before = invalid_counts(arrays)
    key = np.unique(mesh.cells.ravel().astype(np.int64) * total + np.repeat(mesh.parent, 4))
    node, parent = key // total, key % total
    own = np.isin(np.arange(count, dtype=np.int64) * total + owner, key)
    foreign = np.flatnonzero(mapped & ~own)
    audit = {
        "ep_nodes": count,
        "owner_not_an_own_parent": len(foreign),
        "reassigned": 0,
        "largest_reference_jump_mm": 0.0,
        "reference_invalid_before": before[0],
        "current_invalid_before": before[1],
    }
    if len(foreign):
        pick = np.isin(node, foreign)
        node, parent = node[pick], parent[pick]
        points = (mesh.points_mm.astype(np.float32) / 1000)[node].astype(np.float64)
        tet = original[mechanics[parent]]
        edges = (tet[:, 1:] - tet[:, :1]).transpose(0, 2, 1)
        tail = np.linalg.solve(edges, (points - tet[:, 0])[..., None])[..., 0]
        weights = np.concatenate((1 - tail.sum(1, keepdims=True), tail), axis=1)
        order = np.lexsort((-weights.min(1), node))
        node, parent, weights = node[order], parent[order], weights[order]
        first = np.r_[True, np.diff(node) != 0]
        node, parent, weights = node[first], parent[first], weights[first]
        new_reference = (reference[mechanics[parent]] * weights[..., None]).sum(1)
        old_reference = (
            reference[arrays["reverse_points"][node]] * arrays["reverse_weights"][node][..., None]
        ).sum(1)
        jump_mm = np.linalg.norm(new_reference - old_reference, axis=1) * 1000.0
        change = jump_mm > tolerance_mm
        audit["largest_reference_jump_mm"] = float(jump_mm.max())
        node, parent, weights = node[change], parent[change], weights[change]
        audit["reassigned"] = len(node)
        if len(node):
            arrays["reverse_elements"] = owner.copy()
            arrays["reverse_elements"][node] = parent
            arrays["reverse_points"] = arrays["reverse_points"].copy()
            arrays["reverse_points"][node] = mechanics[parent]
            arrays["reverse_weights"] = arrays["reverse_weights"].copy()
            arrays["reverse_weights"][node] = weights
            audit["reference_invalid_after"], audit["current_invalid_after"] = invalid_counts(
                arrays
            )
            np.savez(mapping_dir / "mapping.npz", **arrays)
            with (mapping_dir / "mapping.npz").open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            metadata = json.loads((mapping_dir / "mapping.json").read_text())
            metadata["mapping_sha256"] = digest
            metadata["reverse_owner_reassigned_to_own_parent"] = audit
            metadata["reverse_owner_reassignment"] = (
                "ct_mesh.ep.own_parent_reverse_owners: nodes whose production owner is not a "
                "mechanics cell their EP cells were refined from and whose unloaded reference "
                "position then differs from that parent's"
            )
            (mapping_dir / "mapping.json").write_text(json.dumps(metadata, indent=2))
    audit.setdefault("reference_invalid_after", before[0])
    audit.setdefault("current_invalid_after", before[1])
    return audit


def thin_recess_triangles(nodes_mm, triangles, gap_mm):
    """Triangles of a cavity surface that face another triangle of it across less than ``gap_mm``.

    The triangles wind with the normal out of the cavity (into the wall). Triangle ``i`` is on one
    side of a thin recess when another triangle ``j`` within ``gap_mm`` lies on its cavity side
    and faces back at it (cavity-side normals more than 120 degrees apart). Returns a boolean
    mask over ``triangles``."""
    from scipy.spatial import cKDTree

    corners = np.asarray(nodes_mm, float)[np.asarray(triangles)]
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-300)
    cavity_side = -normal
    centre = corners.mean(1)
    flagged = np.zeros(len(corners), bool)
    for i, near in enumerate(cKDTree(centre).query_ball_point(centre, gap_mm)):
        near = np.array([j for j in near if j != i], dtype=np.int64)
        if not len(near):
            continue
        offset = centre[near] - centre[i]
        length = np.linalg.norm(offset, axis=1)
        flagged[i] = bool(
            (
                (offset @ cavity_side[i] > 0.3 * length)
                & ((cavity_side[near] * cavity_side[i]).sum(1) < -0.5)
                & ((-offset * cavity_side[near]).sum(1) > 0)
            ).any()
        )
    return flagged


def write_walkable_case(case_path, output, gaps_mm):
    """Copy of the mechanics case for the His-Purkinje geometry whose cavity surfaces ``gaps_mm``
    (``{chamber: gap}``, ``"LV"``/``"RV"``) lose their thin-recess triangles; every other array
    is unchanged. The mechanics case and everything else is untouched. Returns the audit."""
    from cardioforger.electrical.conduction import CAVITY_SURFACES

    with np.load(case_path) as stored:
        arrays = {name: stored[name] for name in stored.files}
    nodes = arrays["original_nodes"] * 1000.0
    triangles, ids = arrays["triangles"], arrays["surface_ids"]
    keep = np.ones(len(triangles), bool)
    audit = {}
    for chamber, gap in gaps_mm.items():
        index = np.flatnonzero(ids == CAVITY_SURFACES[chamber])
        flagged = thin_recess_triangles(nodes, triangles[index], gap)
        keep[index[flagged]] = False
        corners = nodes[triangles[index]]
        area = 0.5 * np.linalg.norm(
            np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1
        )
        audit[chamber] = {
            "gap_mm": gap,
            "triangles": len(index),
            "dropped": int(flagged.sum()),
            "dropped_area_fraction": float(area[flagged].sum() / max(area.sum(), 1e-300)),
        }
    arrays["triangles"], arrays["surface_ids"] = triangles[keep], ids[keep]
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, **arrays)
    return audit


def prepare_conduction_walkable(prepare, electrical, case_path, config, output, stage, rules):
    """``prepare_conduction`` (passed as ``prepare``), and where the production surface walk fails
    ("Surface walk on the RV did not reach its target": a thin recess of the cavity surface lies
    between a waypoint and the walk's start, so the greedy geodesic walk stalls at it) the same call
    on a copy of the case whose failing chamber surface lacks the recess triangles
    (``write_walkable_case``, gaps ``rules.walk_recess_gaps_mm`` in order). The network is
    generated from that surface only; the mechanics case is the one it was. Returns the attempts."""
    import re

    attempts, gaps, handed = [], {}, case_path
    while True:
        try:
            prepare(electrical, handed, config, output)
            return attempts
        except ValueError as error:
            found = re.search(r"Surface walk on the (LV|RV) did not reach", str(error))
            if not found:
                raise
            chamber = found.group(1)
            used = gaps.get(chamber)
            options = [g for g in rules.walk_recess_gaps_mm if used is None or g > used]
            attempts.append({"failed": str(error), "gaps_mm": dict(gaps)})
            if not options:
                raise
            gaps[chamber] = options[0]
            handed = Path(stage) / "conduction-case/case.npz"
            attempts[-1]["next"] = write_walkable_case(case_path, handed, gaps)
            if Path(output).exists() and not any(Path(output).iterdir()):
                Path(output).rmdir()


GEOMETRY_FOLDERS = ("source/JPhys/geoFiles", "prepared/feedback", "prepared/mapping")
"""The folders of an ``ep`` folder that the sinus cycle length does not enter (see
``run_chain``): the files of ``ep_vtu`` and ``operators``, ``feedback`` and ``mapping``."""


GEOMETRY_STEPS = ("ep_vtu", "operators", "feedback", "mapping", "reverse_owners")
"""The steps of ``run_chain`` that ``take_geometry`` replaces, by the name of their seconds."""


def take_geometry(geometry: Path, stage: Path, log=print):
    """The geometry folders of an earlier ``ep`` folder linked or copied into ``stage`` (the
    ``heart.vec`` that ``write_source_files`` wrote is kept: the same labels, checked) and the
    records the earlier run made of the operators and the reverse owners."""
    from .stage_reuse import link_or_copy

    geometry, stage = Path(geometry), Path(stage)
    for folder in GEOMETRY_FOLDERS:
        for path in sorted((geometry / folder).rglob("*")):
            if not path.is_file():
                continue
            target = stage / folder / path.relative_to(geometry / folder)
            if target.exists():
                if file_sha256(target) != file_sha256(path):
                    raise ValueError(f"EP geometry of {geometry}: {target} differs from this run's")
                continue
            link_or_copy(path, target)
    chain = json.loads((geometry / "ep.json").read_text())["chain"]
    log(f"  EP geometry taken from {geometry}")
    return chain["operators"], chain["reverse_owners"]


def run_chain(
    stage: Path, mesh: EPMesh, labels, rules: EPRules, workers: int, log=print, geometry=None
):
    """The preparation of ``core/ep_canonical.regenerate_ep`` without the ECG step.

    Same entry points in the same order: EP.vtu and frame-assembled operators, ``prepare_
    electrophysiology``, ``prepare_feedback``, ``prepare_ep_mapping``, ``prepare_conduction``,
    ``prepare_av_node``, ``prepare_conduction_parameters``. ECG weights are not prepared: its
    electrode frame assumes root12's source frame (``ecg/config.py:77``)."""
    from cardioforger.core import ep_canonical, fibre_code
    from cardioforger.core.main_preparation import CONFIG_NAMES, CONFIGS
    from cardioforger.coupling.feedback import prepare_feedback
    from cardioforger.coupling.mapping import prepare_ep_mapping
    from cardioforger.electrical.av_node_prepare import prepare_av_node
    from cardioforger.electrical.conduction import prepare_conduction
    from cardioforger.electrical.conduction_parameters import (
        prepare_conduction_parameters,
    )
    from cardioforger.electrical.ep_prepare import prepare_electrophysiology

    source, prepared = stage / "source/JPhys", stage / "prepared"
    seconds = {}

    def timed(name, call):
        started = time.perf_counter()
        result = call()
        seconds[name] = round(time.perf_counter() - started, 2)
        log(f"  {name}: {seconds[name]} s")
        return result

    case_path = prepared / "mechanics/case.npz"
    if geometry is None:
        codes = fibre_code.encode(mesh.frames)
        frames = fibre_code.decode(codes)
        timed(
            "ep_vtu",
            lambda: ep_canonical.write_ep_mesh(
                source / "geoFiles/EP.vtu", mesh.points_mm, mesh.cells, mesh.material, frames
            ),
        )
        operators = timed(
            "operators",
            lambda: ep_canonical.write_operators(
                source / "geoFiles",
                mesh.points_mm,
                mesh.cells,
                frames,
                mesh.material,
                source / "materialFiles/materialIntra.def",
            ),
        )
    else:
        operators, reverse_owners = timed(
            "geometry_taken", lambda: take_geometry(geometry, stage, log)
        )
    timed(
        "electrophysiology",
        lambda: prepare_electrophysiology(
            source, stage / "source/cell-fixtures", prepared / "electrical"
        ),
    )
    if geometry is None:
        timed(
            "feedback",
            lambda: prepare_feedback(
                source / "geoFiles/EP.vtu",
                source / "materialFiles/materialIntra.def",
                prepared / "feedback",
            ),
        )
        ep_canonical.add_fibre_code(prepared / "feedback", codes)
        timed(
            "mapping",
            lambda: prepare_ep_mapping(
                source / "geoFiles/EP.vtu",
                prepared / "mechanics",
                prepared / "mapping",
                workers=workers,
                reverse_tolerance=rules.reverse_tolerance,
                forward_fill_nearest=False,
                **ep_canonical.MAPPING_OPTIONS,
            ),
        )
        reverse_owners = timed(
            "reverse_owners",
            lambda: own_parent_reverse_owners(prepared / "mapping", mesh, case_path),
        )
    conduction, av, main = (
        prepared / n for n in ("electrical-conduction", "electrical-av", "electrical-main")
    )
    walks = timed(
        "conduction",
        lambda: prepare_conduction_walkable(
            prepare_conduction,
            prepared / "electrical",
            case_path,
            CONFIGS / CONFIG_NAMES[0],
            conduction,
            stage,
            rules,
        ),
    )
    attempts = []

    def av_node():
        for radius in (None, 3.0, 4.0):
            config = CONFIGS / CONFIG_NAMES[1]
            if radius is not None:
                spec = json.loads(config.read_text())
                spec["sensor"]["radius_mm"] = radius
                config = stage / f"av_node_radius_{radius:g}mm.json"
                config.write_text(json.dumps(spec, indent=1) + "\n")
            try:
                report = prepare_av_node(conduction, case_path, config, av)
                attempts.append({"radius_mm": radius or 2.0, "status": "ok"})
                return report
            except ValueError as error:
                if "Too few right-atrial" not in str(error) or radius == 4.0:
                    raise
                attempts.append({"radius_mm": radius or 2.0, "status": f"failed: {error}"})

    timed("av_node", av_node)
    timed(
        "conduction_parameters",
        lambda: prepare_conduction_parameters(
            av, CONFIGS / CONFIG_NAMES[0], CONFIGS / CONFIG_NAMES[2], main
        ),
    )
    return {
        "operators": operators,
        "seconds": seconds,
        "av_sensor_attempts": attempts,
        "reverse_owners": reverse_owners,
        "conduction_walk_attempts": walks,
    }


def layer_statistics(mesh: EPMesh):
    volume = mesh.volumes_mm3
    out = {}
    vent = np.isin(mesh.material, VENTRICULAR_IDS)
    total = volume[vent].sum()
    out["ventricular_volume_mm3"] = float(total)
    out["ventricular_volume_fraction"] = {
        str(k): float(volume[mesh.material == k].sum() / total) for k in VENTRICULAR_IDS
    }
    atrial = ~vent
    out["atrial_volume_mm3"] = {
        str(k): float(volume[mesh.material == k].sum()) for k in (RIGHT_ATRIUM_ID, LEFT_ATRIUM_ID)
    }
    out["cells_by_material"] = {
        str(int(k)): int((mesh.material == k).sum()) for k in np.unique(mesh.material)
    }
    del atrial
    return out


def separation_checks(mesh: EPMesh, stage: Path):
    """Atria and ventricles are electrically separate except through the AV node and His path."""
    material = mesh.material
    atrial = np.isin(material, (RIGHT_ATRIUM_ID, LEFT_ATRIUM_ID))
    ventricular = np.isin(material, VENTRICULAR_IDS)
    node_atrial = np.zeros(len(mesh.points_mm), bool)
    node_ventricular = np.zeros(len(mesh.points_mm), bool)
    node_atrial[mesh.cells[atrial].ravel()] = True
    node_ventricular[mesh.cells[ventricular].ravel()] = True
    from scipy.spatial import cKDTree

    a, v = np.flatnonzero(node_atrial), np.flatnonzero(node_ventricular)
    near = cKDTree(mesh.points_mm[a]).query(mesh.points_mm[v], workers=-1)[0]
    result = {
        "ep_cells_other_than_ventricular_or_atrial": int((~(atrial | ventricular)).sum()),
        "nodes_shared_atrial_ventricular": int((node_atrial & node_ventricular).sum()),
        "ventricular_nodes_coincident_with_an_atrial_node_1e-3mm": int((near < 1e-3).sum()),
        "root12_nodes_shared_atrial_ventricular": 0,
    }
    prepared = stage / "prepared"
    try:
        with np.load(prepared / "electrical-main/conduction-system.npz") as network:
            links = network["link_tissue"]
    except (OSError, KeyError):
        links = None
    if links is not None:
        result["pmj_tissue_nodes_in_atria"] = int(node_atrial[np.asarray(links, int)].sum())
    with np.load(prepared / "electrical-main/av-node.npz") as sensor:
        result["av_sensor_nodes"] = len(sensor["sensor_nodes"])
        result["av_sensor_nodes_in_ventricles"] = int(
            node_ventricular[sensor["sensor_nodes"]].sum()
        )
    return result


def prepare_ep(
    run_dir,
    output,
    *,
    level=1,
    source=DEFAULT_SOURCE,
    workers=8,
    rules=None,
    case_dir=None,
    log=print,
    geometry=None,
):
    """EP preparation of one pipeline case into the fresh directory ``output`` (never overwritten).

    ``geometry``: the ``ep`` folder of an earlier run whose geometry part has the key of this run
    (``preparation_reuse.ep_geometry_key``; the caller checks it). The EP mesh is built here (the
    stimulus, the separation checks and the record need it), but its files, the operators, the
    feedback and the mapping with its reverse owners are taken from that folder
    (``take_geometry``); the stimulus-dependent steps run as always.

    Layout: ``prepared/{mechanics -> case, electrical, electrical-conduction, electrical-av,
    electrical-main, feedback, mapping}``, ``source/JPhys``, ``source/cell-fixtures``, ``ep.json``.
    A failure is recorded in ``ep.json`` (``failure``) and returned, not raised."""
    run_dir, output, source = Path(run_dir), Path(output), Path(source)
    rules = rules or EPRules()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Use a fresh output directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    record = {
        "run": str(run_dir),
        "level": level,
        "rules": asdict(rules),
        "source_data": str(source),
        "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    try:
        t = time.perf_counter()
        case_dir = Path(case_dir) if case_dir is not None else run_dir / "case"
        inp = inputs_from_case(case_dir, stored_fibres=run_dir / "fibres.npz")
        record["inputs"] = {**inp.provenance, "seconds": round(time.perf_counter() - t, 2)}
        t = time.perf_counter()
        mesh = build_ep_mesh(
            inp, level, rules, source / "source/JPhys/materialFiles/materialIntra.def"
        )
        labels = node_labels(mesh)
        record["mesh"] = {
            "nodes": len(mesh.points_mm),
            "cells": len(mesh.cells),
            "nodes_by_family": {
                "ventricle": int((mesh.node_family == 0).sum()),
                "atrium": int((mesh.node_family == 1).sum()),
            },
            "min_cell_volume_mm3": float(mesh.volumes_mm3.min()),
            "pruning": mesh.pruning,
            "seconds": round(time.perf_counter() - t, 2),
            **layer_statistics(mesh),
            "node_labels": {str(int(k)): int((labels == k).sum()) for k in np.unique(labels)},
        }
        record["sizes_by_level"] = refinement_sizes(mesh)
        rows, sinus = sinus_stimulus(inp, mesh, rules)
        record["sinus"] = sinus
        rows = np.vstack([rows, placeholder_ventricular_row(mesh, labels, rules)])
        stage = output
        (stage / "prepared").mkdir(exist_ok=True)
        link = stage / "prepared/mechanics"
        link.symlink_to(case_dir.resolve(), target_is_directory=True)
        record["source_files_sha256"] = write_source_files(stage, source, mesh, labels, rows, None)
        record["chain"] = run_chain(stage, mesh, labels, rules, workers, log, geometry=geometry)
        record["separation"] = separation_checks(mesh, stage)
        record["conduction"] = _conduction_summary(stage)
        record["status"] = "ok"
    except Exception as error:  # recorded, not hidden
        record["status"] = "failed"
        record["failure"] = {
            "error": f"{type(error).__name__}: {error}",
            "traceback": traceback.format_exc(),
        }
        log(f"EP preparation failed: {error}")
    record["seconds"] = round(time.perf_counter() - started, 2)
    (output / "ep.json").write_text(json.dumps(record, indent=1, default=_json) + "\n")
    return record


def _json(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value))


def _conduction_summary(stage: Path):
    prepared = stage / "prepared"
    report = json.loads((prepared / "electrical-conduction/conduction-report.json").read_text())
    av = json.loads((prepared / "electrical-main/av-node-report.json").read_text())
    with np.load(prepared / "electrical-main/conduction-system.npz") as network:
        counts = {
            "cable_nodes": len(network["points_mm"]),
            "edges": len(network["edges"]),
            "junctions": len(network["junction_nodes"]),
            "pmj_links": len(network["link_tissue"]),
        }
    return {
        **counts,
        "junctions_by_chamber": report["junctions_by_chamber"],
        "tissue_nodes_per_junction_min_median_max": report["tissue_nodes_per_junction"],
        "his_stimulus": report["his_stimulus"],
        "estimated_his_to_junction_ms_min_median_max": report[
            "estimated_his_to_junction_ms_min_median_max"
        ],
        "av_sensor": {
            k: av["av_node"]["sensor"][k]
            for k in ("nodes", "centre_to_his_mm", "radius_mm", "material_counts")
        },
        "root12": {
            "cable_nodes": 72592,
            "junctions": 4039,
            "av_sensor_nodes": 41,
            "centre_to_his_mm": 3.79,
        },
    }


def summary_row(name, record):
    """One row of the cohort table from an ``ep.json`` record."""
    row = {"case": name, "status": record["status"], "seconds": record.get("seconds")}
    if record["status"] != "ok":
        row["failure"] = record["failure"]["error"]
    mesh = record.get("mesh")
    if mesh:
        row.update(
            nodes=mesh["nodes"],
            cells=mesh["cells"],
            layers=[round(mesh["ventricular_volume_fraction"][k], 3) for k in ("1", "2", "3")],
            next_level_nodes=record["sizes_by_level"][str(record["level"] + 1)]["nodes"],
            next_level_cells=record["sizes_by_level"][str(record["level"] + 1)]["cells"],
        )
    if record.get("sinus"):
        row["sinus"] = {
            k: record["sinus"][k] for k in ("rule", "fallback", "nodes", "lumped_volume_mm3")
        }
    if record.get("conduction"):
        c = record["conduction"]
        row.update(
            cable_nodes=c["cable_nodes"],
            junctions=c["junctions"],
            av_sensor_nodes=c["av_sensor"]["nodes"],
            av_sensor_to_his_mm=round(c["av_sensor"]["centre_to_his_mm"], 2),
        )
    if record.get("chain"):
        row["chain_seconds"] = round(sum(record["chain"]["seconds"].values()), 1)
        row["av_sensor_radius_mm"] = record["chain"]["av_sensor_attempts"][-1]["radius_mm"]
    if record.get("separation"):
        s = record["separation"]
        row["shared_atrial_ventricular_nodes"] = s["nodes_shared_atrial_ventricular"]
    return row


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description="EP preparation of pipeline cases")
    parser.add_argument(
        "runs", nargs="+", help="pipeline case directories (with case/, fibres.npz)"
    )
    parser.add_argument("--output", required=True, help="fresh root; one folder per case")
    parser.add_argument("--level", type=int, default=1)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--source", default=str(DEFAULT_SOURCE))
    args = parser.parse_args(argv)
    output = Path(args.output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Use a fresh output directory: {output}")
    rows = []
    for run in map(Path, args.runs):
        print(f"{run.name}", flush=True)
        record = prepare_ep(
            run,
            output / run.name,
            level=args.level,
            source=Path(args.source),
            workers=args.workers,
        )
        rows.append(summary_row(run.name, record))
        print(json.dumps(rows[-1]), flush=True)
    (output / "summary.json").write_text(json.dumps(rows, indent=1, default=_json) + "\n")
    return rows


if __name__ == "__main__":
    main()
