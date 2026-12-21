"""Tissue-label corrections on a prepared root-continuity data version.

1. **Identification (geometry only).** The mitral (surface 171) and aortic (173) orifice
   disks are bounded by the annulus hinges. Along the mitral rim, the distance to the
   aortic rim stays on a plateau where the two annuli are in fibrous continuity and rises
   steeply where ventricular myocardium separates them; the curtain arc is the contiguous
   run around the closest point with a gap of at most ``max_annular_gap_m``, its two ends
   are the fibrous trigones. The curtain cells are the ventricular-myocardium cells (30/31)
   between the two arcs: bounded by the two trigone planes (through an arc end and its
   aortic partner, perpendicular to the best-fit plane of both arcs), projecting between
   the arcs (nothing behind either hinge beyond ``end_margin_m``), and inside the prolate
   region whose path through the cell centroid from the mitral arc to the aortic arc is at
   most ``slack_m`` longer than the direct inter-annular distance. The slack is chosen
   where the selected volume saturates (no ventricular myocardium remains between the
   arcs).
2. **Relabel only.** The cells take label 42 (``Mat_42``: the NeoHooke law of the fibrous
   rings 34-37). Nodes, cells, surfaces, fixed supports and all node states are unchanged.
   Relabeled cells are stress-free at the design state (a myocardium reference carried into
   the 1 MPa ring law is a prestress the ring never had; as in root continuity).
3. **EP domain.** The curtain is not excitable: EP cells whose centroid lies in a
   relabeled cell (original state), and EP cells with a node that no excitable mechanical
   cell contains, are removed; orphan EP nodes are compacted, the monodomain operators are
   patched by subtracting the removed element matrices, and EP, feedback, mapping,
   conduction, AV node, conduction parameters and ECG are re-prepared.
4. **Bookkeeping.** Left-heart coarse-flow boundaries are re-prepared (wall owners change),
   the passive-valve record is re-bound to the new case identity (valve geometry, attachments
   and fingerprints unchanged), and the manifest records the new anatomy
   ``...+tissue-labels-v1`` with all file hashes.

The step is idempotent: on a data version whose curtain is already fibrous it finds no
myocardium to relabel and writes an unchanged copy with a report of zero changes.
"""

import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from uuid import uuid4

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

from cardioforger.core.hashing import file_sha256

VERSION = "tissue-labels-v1"
REPORT = "tissue-labels.json"
CURTAIN_LABEL = 42
MITRAL_DISK, AORTIC_DISK = 171, 173
VENTRICULAR = (30, 31)
CURTAIN = {
    "max_annular_gap_m": 11.5e-3,
    "slack_m": 6e-3,
    "search_radius_m": 35e-3,
    "end_margin_m": 1e-3,
}
CURTAIN_MATERIAL = {
    "comment": "Aorto-mitral curtain (fibrous skeleton; NeoHooke as the fibrous rings Mat_34-37)",
    "a": "1e6",
    "k": "650e3",
}
FACES = np.array([[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]])


# --------------------------------------------------------------------------- geometry
def rim_loop(triangles):
    """Ordered boundary loop (node ids) of a disk triangulation; refuses non-disks."""
    edges = np.sort(np.vstack([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]))
    unique, count = np.unique(edges, axis=0, return_counts=True)
    boundary = unique[count == 1]
    neighbours = {}
    for a, b in boundary:
        neighbours.setdefault(int(a), []).append(int(b))
        neighbours.setdefault(int(b), []).append(int(a))
    if any(len(v) != 2 for v in neighbours.values()):
        raise ValueError("Orifice disk boundary is not a simple loop")
    start = int(boundary[0, 0])
    loop, previous, current = [start], None, start
    while True:
        following = next(k for k in neighbours[current] if k != previous)
        if following == start:
            break
        loop.append(following)
        previous, current = current, following
    if len(loop) != len(boundary):
        raise ValueError("Orifice disk boundary has more than one loop")
    return np.asarray(loop, dtype=np.int64)


def closest_on_polyline(points, polyline):
    """Closest point on an open polyline and its distance, for each point."""
    a, b = polyline[:-1], polyline[1:]
    ab = b - a
    length2 = np.maximum((ab * ab).sum(1), 1e-30)
    t = np.clip(((points[:, None, :] - a[None]) * ab[None]).sum(2) / length2[None], 0.0, 1.0)
    q = a[None] + t[..., None] * ab[None]
    distance = np.linalg.norm(points[:, None, :] - q, axis=2)
    best = distance.argmin(1)
    rows = np.arange(len(points))
    return q[rows, best], distance[rows, best]


def _circular_run(ok, centre):
    n = len(ok)
    run = [centre]
    k = centre
    while ok[(k + 1) % n] and len(run) < n:
        k = (k + 1) % n
        run.append(k)
    k = centre
    while ok[(k - 1) % n] and len(run) < n:
        k = (k - 1) % n
        run.insert(0, k)
    return np.asarray(run, dtype=np.int64)


def _lateral_side(points, origin, partner, ribbon_normal, toward):
    """Signed distance to the plane through ``origin``-``partner`` across the ribbon."""
    normal = np.cross(partner - origin, ribbon_normal)
    normal /= np.linalg.norm(normal)
    if normal @ (toward - origin) < 0:
        normal = -normal
    return (points - origin) @ normal


def identify_curtain(x, cells, labels, triangles, surface_ids, options=None):
    """Aorto-mitral curtain cells of a hollowed-annulus mesh (design state ``x``, metres).

    Returns the indices of ventricular-myocardium cells (30/31) in the curtain and the
    measured geometry (arcs, inter-annular gap, intertrigonal chord, volumes).
    """
    o = {**CURTAIN, **(options or {})}
    x = np.asarray(x, dtype=np.float64)
    cells, labels = np.asarray(cells), np.asarray(labels).astype(np.int64)
    triangles, surface_ids = np.asarray(triangles), np.asarray(surface_ids)
    for sid in (MITRAL_DISK, AORTIC_DISK):
        if not np.any(surface_ids == sid):
            raise ValueError(
                f"Surface {sid} missing: the curtain is identified between the orifice "
                "interface disks of a root-continuity data version (main-root6 or later)"
            )
    mitral_loop = rim_loop(triangles[surface_ids == MITRAL_DISK])
    aortic_loop = rim_loop(triangles[surface_ids == AORTIC_DISK])
    pm_all, pa_all = x[mitral_loop], x[aortic_loop]
    gap, partner = cKDTree(pa_all).query(pm_all)
    run = _circular_run(gap <= o["max_annular_gap_m"], int(np.argmin(gap)))
    if len(run) < 3 or len(run) == len(mitral_loop):
        raise ValueError(
            f"No bounded aorto-mitral continuity: {len(run)} of {len(mitral_loop)} mitral rim "
            f"nodes lie within {o['max_annular_gap_m'] * 1e3:.1f} mm of the aortic rim"
        )
    matched = sorted(set(partner[run].tolist()))
    na = len(aortic_loop)
    start, span = min(
        ((s, max((q - s) % na for q in matched)) for s in matched), key=lambda item: item[1]
    )
    aortic_run = np.asarray([(start + i) % na for i in range(span + 1)], dtype=np.int64)
    pm, pa = pm_all[run], pa_all[aortic_run]
    if len(pa) < 2:
        raise ValueError("Aortic side of the curtain has fewer than two rim nodes")
    ends, _ = closest_on_polyline(pm[[0, -1]], pa)
    ribbon = np.vstack([pm, pa])
    ribbon_normal = np.linalg.svd(ribbon - ribbon.mean(0), full_matrices=False)[2][2]
    centroids = x[cells].mean(1)
    centre = (pm.mean(0) + pa.mean(0)) / 2
    near = np.flatnonzero(np.linalg.norm(centroids - centre, axis=1) < o["search_radius_m"])
    near = near[np.isin(labels[near], VENTRICULAR)]
    p = centroids[near]
    qm, dm = closest_on_polyline(p, pm)
    qa, da = closest_on_polyline(p, pa)
    span = np.linalg.norm(qm - qa, axis=1)
    excess = dm + da - span
    # between the arcs: the projection onto qm -> qa falls within the segment (+- margin)
    along = np.einsum("ij,ij->i", p - qm, qa - qm) / np.maximum(span, 1e-12)
    between = (along >= -o["end_margin_m"]) & (along <= span + o["end_margin_m"])
    inside = (_lateral_side(p, pm[0], ends[0], ribbon_normal, centre) >= 0) & (
        _lateral_side(p, pm[-1], ends[1], ribbon_normal, centre) >= 0
    )
    selected = np.sort(near[inside & between & (excess <= o["slack_m"])])
    volume = (
        np.abs(
            np.einsum(
                "ij,ij->i",
                np.cross(
                    x[cells[selected, 1]] - x[cells[selected, 0]],
                    x[cells[selected, 2]] - x[cells[selected, 0]],
                ),
                x[cells[selected, 3]] - x[cells[selected, 0]],
            )
        ).sum()
        / 6
    )
    report = {
        "options": o,
        "state": "design (initial/inflated) node positions",
        "mitral_rim_nodes": len(mitral_loop),
        "aortic_rim_nodes": len(aortic_loop),
        "mitral_arc_node_ids": mitral_loop[run].tolist(),
        "aortic_arc_node_ids": aortic_loop[aortic_run].tolist(),
        "annular_gap_mm": (gap[run] * 1e3).round(3).tolist(),
        "minimum_annular_gap_mm": float(gap.min() * 1e3),
        "mitral_arc_length_mm": float(np.linalg.norm(np.diff(pm, axis=0), axis=1).sum() * 1e3),
        "intertrigonal_chord_mm": float(np.linalg.norm(pm[-1] - pm[0]) * 1e3),
        "trigone_points_mm": [
            ((pm[0] + ends[0]) / 2 * 1e3).tolist(),
            ((pm[-1] + ends[1]) / 2 * 1e3).tolist(),
        ],
        "cells": len(selected),
        "cells_by_label": {
            int(k): int(v)
            for k, v in zip(*np.unique(labels[selected], return_counts=True), strict=True)
        },
        "volume_ml": float(volume * 1e6),
    }
    return selected, report


def curtain_from_case(case_npz, options=None):
    with np.load(case_npz, allow_pickle=False) as case:
        return identify_curtain(
            case["initial_position"],
            case["cells"],
            case["parameters"][:, 10],
            case["triangles"],
            case["surface_ids"],
            options,
        )


# --------------------------------------------------------------------------- source files
def add_curtain_material(settings_path):
    """Insert ``Mat_42`` before ``</Materials>`` (idempotent)."""
    text = Path(settings_path).read_text()
    if f"<Mat_{CURTAIN_LABEL}>" in text:
        return False
    if text.count("</Materials>") != 1:
        raise ValueError("Settings must contain exactly one </Materials>")
    block = (
        f"    <!-- {CURTAIN_MATERIAL['comment']} -->\n"
        f"    <Mat_{CURTAIN_LABEL}>\n"
        f"        <Type>NeoHooke</Type>\n"
        f"        <NeoHooke>\n"
        f"            <a>{CURTAIN_MATERIAL['a']}</a>\n"
        f"            <k>{CURTAIN_MATERIAL['k']}</k>\n"
        f"        </NeoHooke>\n"
        f"    </Mat_{CURTAIN_LABEL}>\n"
    )
    text = text.replace("</Materials>", block + "</Materials>")
    ET.fromstring("<root>" + text + "</root>")
    Path(settings_path).write_text(text)
    return True


def relabel_elements(ele_path, cells, label):
    """Rewrite the material field of the given 0-based cells; other lines keep their bytes."""
    lines = Path(ele_path).read_text().splitlines(keepends=True)
    for cell in np.asarray(cells, dtype=np.int64):
        fields = lines[cell + 1].split()
        if int(fields[0]) != cell + 1 or len(fields) != 6:
            raise ValueError(f"Unexpected TetGen element line {cell + 1}")
        lines[cell + 1] = " ".join([*fields[:5], str(int(label))]) + "\n"
    Path(ele_path).write_text("".join(lines))


# --------------------------------------------------------------------------- EP
def _containing(points, x, cells, k=24, tolerance=1e-9):
    """Index into ``cells`` of the tetrahedron containing each point (barycentric
    coordinates >= -``tolerance``), or -1."""
    owner = np.full(len(points), -1, dtype=np.int64)
    if not len(cells) or not len(points):
        return owner
    centre = x[cells].mean(1)
    k = min(k, len(cells))
    _, candidates = cKDTree(centre).query(points, k=k)
    candidates = candidates.reshape(len(points), k)
    for j in range(k):
        todo = np.flatnonzero(owner < 0)
        if not len(todo):
            break
        tet = x[cells[candidates[todo, j]]]
        edges = np.stack([tet[:, 1] - tet[:, 0], tet[:, 2] - tet[:, 0], tet[:, 3] - tet[:, 0]], -1)
        local = np.linalg.solve(edges, (points[todo] - tet[:, 0])[..., None])[..., 0]
        bary = np.c_[1 - local.sum(1), local]
        inside = (bary >= -tolerance).all(1)
        owner[todo[inside]] = candidates[todo[inside], j]
    return owner


REVERSE_TOLERANCE = 1e-4  # below the EP reverse-mapping tolerance (2e-4)


def remove_ep_children(
    fine,
    nodal_labels,
    original_m,
    mech_cells,
    removed,
    conductivity,
    stiffness,
    mass,
    stimulation,
    coupled=None,
):
    """EP mesh without the children of ``removed`` mechanical cells; no node moves.

    EP cells whose centroid (original state, EP millimetres) lies in a removed mechanical
    cell are deleted. With ``coupled`` (the mechanical cells that stay excitable), EP cells
    with a node near the removed cells that lies in no coupled cell (barycentric tolerance
    ``REVERSE_TOLERANCE``) are deleted too: every kept EP node must still map into excitable
    tissue. Orphan EP nodes are compacted in order, and both operators are the source
    operators minus the deleted element matrices (matrix positions coupled only by deleted
    elements are dropped from both), restricted to the kept nodes.
    """
    from cardioforger.electrical.coarse_prepare import assemble_operators

    points = np.asarray(fine["points"], np.float64)
    cells = np.asarray(fine["cells"], np.int64)
    removed_cells = np.asarray(mech_cells)[np.asarray(removed, dtype=np.int64)]
    centre = points[cells].mean(1) * 1e-3
    delete = np.zeros(len(cells), bool)
    if len(removed_cells):
        mech = original_m[removed_cells]
        lo, hi = mech.min((0, 1)) - 1e-3, mech.max((0, 1)) + 1e-3
        candidate = np.flatnonzero(((centre >= lo) & (centre <= hi)).all(1))
        owner = _containing(centre[candidate], original_m, removed_cells)
        delete[candidate[owner >= 0]] = True
    stray = 0
    if len(removed_cells) and coupled is not None:
        coupled_cells = np.asarray(mech_cells)[np.asarray(coupled, dtype=np.int64)]
        near = np.zeros(len(points), bool)
        near[np.unique(cells[candidate])] = True
        used = np.zeros(len(points), bool)
        used[np.unique(cells[~delete])] = True
        check = np.flatnonzero(near & used)
        owner = _containing(
            points[check] * 1e-3, original_m, coupled_cells, tolerance=REVERSE_TOLERANCE
        )
        lost = np.zeros(len(points), bool)
        lost[check[owner < 0]] = True
        extra = ~delete & lost[cells].any(1)
        stray = int(extra.sum())
        delete |= extra
    kept = ~delete
    used = np.zeros(len(points), bool)
    used[np.unique(cells[kept])] = True
    n = len(points)
    remove = np.flatnonzero(delete)
    basis = np.stack([fine["cell_data"][k] for k in ("Fiber", "Sheet", "Sheetnormal")], -1).astype(
        np.float64
    )
    material = np.asarray(fine["cell_data"]["Material"]).astype(np.int64)
    index = np.flatnonzero(used)

    def pair_keys(tets):
        rows = np.repeat(tets, 4, axis=1).ravel().astype(np.int64)
        return np.unique(rows * n + np.tile(tets, (1, 4)).ravel())

    dead = np.zeros(0, dtype=np.int64)
    if len(remove):
        # Matrix positions coupled only by deleted elements: dropped from both operators,
        # so mass and stiffness keep one pattern (the element pairs of the kept cells).
        boundary = np.zeros(n, bool)
        boundary[cells[remove]] = True
        adjacent = kept & boundary[cells].any(1)
        dead = np.setdiff1d(pair_keys(cells[remove]), pair_keys(cells[adjacent]))

    def patch(old, minus):
        old, minus = sparse.coo_matrix(old), sparse.coo_matrix(minus)
        out = sparse.coo_matrix(
            (
                np.concatenate([old.data, -minus.data]),
                (np.concatenate([old.row, minus.row]), np.concatenate([old.col, minus.col])),
            ),
            shape=(n, n),
        ).tocsr()
        out.sum_duplicates()
        if len(dead):
            out = out.tocoo()
            keep = ~np.isin(out.row.astype(np.int64) * n + out.col, dead)
            out = sparse.csr_matrix((out.data[keep], (out.row[keep], out.col[keep])), shape=(n, n))
        out = out[index][:, index].tocsr()
        out.sort_indices()
        return out

    if len(remove):
        m_remove, k_remove = assemble_operators(
            points, cells[remove], basis[remove], material[remove], conductivity
        )
    else:
        m_remove = k_remove = sparse.csr_matrix((n, n))
    new_mass, new_stiffness = patch(mass, m_remove), patch(stiffness, k_remove)
    renumber = np.full(n, -1)
    renumber[used] = np.arange(used.sum())
    stim = np.asarray(stimulation)
    stim_nodes = stim[:, 0].astype(np.int64)
    if (renumber[stim_nodes] < 0).any():
        raise ValueError("A stimulus node lost its EP tissue")
    report = {
        "deleted_ep_cells": int(delete.sum()),
        "deleted_ep_cells_with_a_node_outside_excitable_tissue": stray,
        "deleted_ep_cells_by_material": {
            int(m): int((delete & (material == m)).sum()) for m in np.unique(material[delete])
        },
        "orphan_ep_nodes_removed": int((~used).sum()),
        "ep_nodes_before_after": [n, int(used.sum())],
        "ep_cells_before_after": [len(cells), int(kept.sum())],
        "moved_ep_nodes": 0,
    }
    return {
        "points": points[used],
        "cells": renumber[cells[kept]],
        "cell_data": {k: np.asarray(v)[kept] for k, v in fine["cell_data"].items()},
        "nodal_labels": np.asarray(nodal_labels)[used],
        "mass": new_mass,
        "stiffness": new_stiffness,
        "stimulation_nodes": renumber[stim_nodes],
        "kept_nodes": index,
        "report": report,
    }


# --------------------------------------------------------------------------- mechanics
GEOMETRY_KEYS = (
    "nodes",
    "original_nodes",
    "original_basis",
    "original_gradient",
    "original_volume",
    "initial_position",
    "cells",
    "fixed",
    "triangles",
    "surface_ids",
)


def carry_case(new_case_npz, source_case_npz, relabelled):
    """Final case: source arrays exactly, new material rows, stress-free relabeled cells.

    ``new_case_npz`` was prepared from the relabeled TetGen files; its geometry must equal
    the source case (labels-only change). Unchanged cells keep the source reference
    gradient, volume and basis; relabeled cells keep the source basis and become
    stress-free at the design state (initial position).
    """
    with np.load(new_case_npz) as data:
        new = dict(data)
    with np.load(source_case_npz) as data:
        source = dict(data)
    if set(new) != set(source):
        raise ValueError("Prepared case arrays differ from the source case")
    differences = {
        key: float(np.max(np.abs(new[key].astype(np.float64) - source[key].astype(np.float64))))
        if new[key].shape == source[key].shape
        else float("inf")
        for key in GEOMETRY_KEYS
    }
    if any(value != 0 for value in differences.values()):
        raise ValueError(f"Relabelling changed the case geometry: {differences}")
    relabelled = np.asarray(relabelled, dtype=np.int64)
    changed = np.flatnonzero(np.any(new["parameters"] != source["parameters"], axis=1))
    if not np.array_equal(changed, np.sort(relabelled)):
        raise ValueError("Material parameters changed outside the relabelled cells")
    case = dict(source)
    case["parameters"] = new["parameters"]
    if len(relabelled):
        x = source["initial_position"]
        c = source["cells"][relabelled]
        reference = (x[c[:, 1:]] - x[c[:, :1]]).transpose(0, 2, 1)
        determinant = np.linalg.det(reference)
        if (determinant <= 0).any():
            raise RuntimeError("A relabelled design-state cell is not positively oriented")
        inverse = np.linalg.inv(reference)
        case["gradient"] = source["gradient"].copy()
        case["volume"] = source["volume"].copy()
        case["gradient"][relabelled] = np.concatenate((-inverse.sum(1)[:, None], inverse), axis=1)
        case["volume"][relabelled] = np.abs(determinant) / 6
    np.savez(new_case_npz, **case)
    return {
        "geometry_max_abs_difference": differences,
        "unchanged_cells_exact": int(len(source["cells"]) - len(relabelled)),
        "relabelled_cells_stress_free_at_design": len(relabelled),
    }


def rebind_valves(valves_json, case_metadata):
    """Point the passive-valve record at the relabeled case (geometry unchanged).

    Only the file identities (settings and source hashes) change; the recorded
    constitutive fields of the valve preparation's case load are kept.
    """
    record = json.loads(Path(valves_json).read_text())
    previous = dict(record["source_case"])
    record["source_case"] = {
        **previous,
        "settings_sha256": case_metadata["settings_sha256"],
        "source_sha256": case_metadata["source_sha256"],
    }
    record["tissue_labels_rebind"] = (
        "source_case file identities re-bound to the relabelled case (labels and Mat_42 "
        "only); node positions, valve geometry, attachments and fingerprints unchanged"
    )
    Path(valves_json).write_text(json.dumps(record, indent=1))
    return {
        "previous_settings_sha256": previous.get("settings_sha256"),
        "settings_sha256": case_metadata["settings_sha256"],
    }


# --------------------------------------------------------------------------- driver
REGENERATED_PREPARED = (
    "mechanics",
    "electrical",
    "electrical-conduction",
    "electrical-av",
    "electrical-main",
    "feedback",
    "mapping",
    "ecg-main",
    "coarse-flow.npz",
)


def _with_suffix(text):
    return text if text.endswith("+" + VERSION) else text + "+" + VERSION


def prepare_tissue_labels(
    data, output, *, workers=8, options=None, reverse_tolerance=2e-4, log=print
):
    """Write ``output``: ``data`` with the aorto-mitral curtain relabeled fibrous (42).

    ``reverse_tolerance``: EP reverse-mapping extrapolation tolerance (explicit, no fallback).
    """
    import meshio

    from cardioforger.core.case import prepare_case
    from cardioforger.core.main_preparation import (
        CONFIG_NAMES,
        CONFIGS,
        MANIFEST,
        _files_sha256,
        _preparation_hashes,
        portable_path,
        read_main_manifest,
    )
    from cardioforger.core.septum import write_petsc_matrix, write_petsc_vector
    from cardioforger.coupling.feedback import prepare_feedback, read_conductivity
    from cardioforger.coupling.mapping import prepare_ep_mapping
    from cardioforger.ecg.prepare import prepare_real
    from cardioforger.electrical.av_node_prepare import prepare_av_node
    from cardioforger.electrical.conduction import prepare_conduction
    from cardioforger.electrical.conduction_parameters import (
        prepare_conduction_parameters,
    )
    from cardioforger.electrical.ep_prepare import (
        prepare_electrophysiology,
        read_petsc_matrix,
        read_petsc_vector,
    )
    from cardioforger.flow.coarse_flow_geometry import (
        prepare_left_heart_boundaries_orifice_disks,
        save_coarse_flow_geometry,
    )

    data, output = Path(data).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Use a fresh output directory: {output}")
    record = read_main_manifest(data)
    source_case = data / "prepared/mechanics/case.npz"
    curtain, identification = curtain_from_case(source_case, options)
    log(
        {
            "curtain": {
                k: identification[k] for k in ("cells", "volume_ml", "intertrigonal_chord_mm")
            }
        }
    )
    stage = output.with_name(f".{output.name}.preparing-{uuid4().hex}")
    skip = {f"prepared/{name}" for name in REGENERATED_PREPARED} if len(curtain) else set()

    def ignore(folder, names):
        relative = Path(folder).relative_to(data)
        out = []
        for name in names:
            path = Path(folder) / name
            rel = (relative / name).as_posix()
            if rel in skip or (path.is_symlink() and relative == Path(".")):
                out.append(name)
        return out

    log("Copying the data version")
    shutil.copytree(data, stage, ignore=ignore, symlinks=True)
    report = {
        "schema": VERSION,
        "source": str(data),
        "source_manifest_sha256": file_sha256(data / MANIFEST),
        "label": {str(CURTAIN_LABEL): "aorto-mitral curtain (fibrous skeleton)"},
        "material": {str(CURTAIN_LABEL): CURTAIN_MATERIAL},
        "curtain": identification,
        "changed_cells": len(curtain),
        "changed_volume_ml": identification["volume_ml"],
    }
    if not len(curtain):
        report["note"] = "No ventricular myocardium in the curtain: unchanged copy (idempotent)"
        (stage / REPORT).write_text(json.dumps(report, indent=1, default=float) + "\n")
        stage.rename(output)
        return report
    target = stage / "source/JPhys"
    prepared = stage / "prepared"
    log("Relabelling elements and adding Mat_42")
    relabel_elements(target / "tetgen/heartT4.ele", curtain, CURTAIN_LABEL)
    add_curtain_material(target / "settings/ultrasound_IV.xml")
    log("Mechanics case (labels only)")
    prepare_case(target / "settings/ultrasound_IV.xml", prepared / "mechanics")
    report["mechanics"] = carry_case(prepared / "mechanics/case.npz", source_case, curtain)
    log("Electrophysiology mesh without the curtain")
    with np.load(source_case) as case:
        original_m, mech_cells = case["original_nodes"], case["cells"]
        new_labels = case["parameters"][:, 10].astype(np.int64)
    new_labels[curtain] = CURTAIN_LABEL
    fine = meshio.read(data / "source/JPhys/geoFiles/EP.vtu")
    fine_mesh = {
        "points": fine.points,
        "cells": fine.get_cells_type("tetra"),
        "cell_data": {k: v["tetra"] for k, v in fine.cell_data_dict.items()},
    }
    stim_path = data / "source/JPhys/stimFiles/stimulation.acnd"
    stim_lines = stim_path.read_text().splitlines()
    ep = remove_ep_children(
        fine_mesh,
        read_petsc_vector(data / "source/JPhys/geoFiles/heart.vec").astype(np.int64),
        original_m,
        mech_cells,
        curtain,
        read_conductivity(data / "source/JPhys/materialFiles/materialIntra.def"),
        read_petsc_matrix(data / "source/JPhys/geoFiles/heart.mat"),
        read_petsc_matrix(data / "source/JPhys/geoFiles/heart.mass.mat"),
        np.loadtxt(stim_path, usecols=range(5), ndmin=2),
        coupled=np.flatnonzero(np.isin(new_labels, (30, 31, 32, 33))),
    )
    log({"ep": ep["report"]})
    meshio.write(
        target / "geoFiles/EP.vtu",
        meshio.Mesh(
            ep["points"].astype(fine.points.dtype),
            [("tetra", ep["cells"].astype(fine_mesh["cells"].dtype))],
            cell_data={
                k: [np.asarray(v).astype(fine_mesh["cell_data"][k].dtype)]
                for k, v in ep["cell_data"].items()
            },
        ),
        binary=True,
    )
    del fine, fine_mesh
    write_petsc_matrix(target / "geoFiles/heart.mat", ep["stiffness"])
    write_petsc_matrix(target / "geoFiles/heart.mass.mat", ep["mass"])
    write_petsc_vector(target / "geoFiles/heart.vec", ep["nodal_labels"].astype(np.float64))
    lines = [
        " ".join([str(int(node)), *line.split()[1:]])
        for line, node in zip(stim_lines, ep["stimulation_nodes"], strict=True)
    ]
    (target / "stimFiles/stimulation.acnd").write_text("\n".join(lines) + "\n")
    np.savez(prepared / ".ep-kept-nodes.npz", kept_nodes=ep["kept_nodes"])
    report["electrical"] = ep["report"]
    log("Electrophysiology, feedback and mapping")
    prepare_electrophysiology(target, stage / "source/cell-fixtures", prepared / "electrical")
    prepare_feedback(
        target / "geoFiles/EP.vtu",
        target / "materialFiles/materialIntra.def",
        prepared / "feedback",
    )
    prepare_ep_mapping(
        target / "geoFiles/EP.vtu",
        prepared / "mechanics",
        prepared / "mapping",
        workers=workers,
        reverse=True,
        reverse_policy="minimum-extrapolation",
        reverse_tolerance=reverse_tolerance,
        forward_policy="containing-tissue",
    )
    log("Coarse flow boundaries and valve record")
    flow = prepare_left_heart_boundaries_orifice_disks(prepared / "mechanics")
    save_coarse_flow_geometry(prepared / "coarse-flow.npz", flow)
    case_metadata = json.loads((prepared / "mechanics/case.json").read_text())
    report["valves"] = rebind_valves(prepared / "valves/valves.json", case_metadata)
    log("Conduction, AV node, conduction parameters and ECG")
    case_path = prepared / "mechanics/case.npz"
    conduction, av, electrical = (
        prepared / n for n in ("electrical-conduction", "electrical-av", "electrical-main")
    )
    prepare_conduction(prepared / "electrical", case_path, CONFIGS / CONFIG_NAMES[0], conduction)
    prepare_av_node(conduction, case_path, CONFIGS / CONFIG_NAMES[1], av)
    prepare_conduction_parameters(
        av, CONFIGS / CONFIG_NAMES[0], CONFIGS / CONFIG_NAMES[2], electrical
    )
    prepare_real(electrical, prepared / "feedback", prepared / "ecg-main")
    (prepared / ".ep-kept-nodes.npz").rename(stage / "ep-kept-nodes.npz")
    report["coarse_flow_fingerprint"] = flow.fingerprint()
    (stage / REPORT).write_text(json.dumps(report, indent=1, default=float) + "\n")
    shutil.copy2(data / MANIFEST, stage / f"source-{MANIFEST}")
    files = _files_sha256(stage)
    manifest = dict(record)
    manifest.update(
        model=_with_suffix(record["model"]),
        anatomy=_with_suffix(record["anatomy"]),
        source_data=portable_path(data),
        source_model=record["model"],
        source_manifest_sha256=report["source_manifest_sha256"],
        preparation_staging_directory=portable_path(stage),
        workers=workers,
        preparation_sha256=_preparation_hashes(),
        configs_sha256={name: file_sha256(CONFIGS / name) for name in CONFIG_NAMES},
        files_sha256=files,
        tissue_labels={
            "version": VERSION,
            "labels": report["label"],
            "materials": report["material"],
            "changed_cells": report["changed_cells"],
            "changed_volume_ml": report["changed_volume_ml"],
            "report": REPORT,
        },
    )
    if isinstance(manifest.get("root_continuity"), dict):
        manifest["root_continuity"] = {
            **manifest["root_continuity"],
            "case_sha256": files["prepared/mechanics/case.npz"],
        }
    (stage / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n")
    stage.rename(output)
    return report
