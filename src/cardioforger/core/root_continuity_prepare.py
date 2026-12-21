"""Data version with the contact root as a real aortic wall.

1. geometry (``core/root_continuity`` and ``core/root_continuity_wall``): atria restored,
   LA imprint push, aortic stub removed, valve blocks hollowed to rings with orifice
   interface disks, sawtooth myocardium trimmed inside the hinges, rings widened, root
   wall (40), apposition band (41), ascending segment through the surround with a
   refilled pericardial reflection, outlet port;
2. TetGen files, materials 40/41 in the settings, the EP mesh without the children of
   trimmed or relabeled myocardium (operators patched, orphan EP nodes compacted);
3. the mechanics case with source references for kept cells (unmoved cells exact, moved
   cells keep their source initial deformation) and stress-free design references for
   new cells; EP, feedback and mapping; left-heart flow boundaries with orifice-disk
   ports; valves re-indexed (attachments unchanged); conduction, AV node, conduction
   parameters and ECG.

TetGen (AGPL-3.0, optional ``prep-mesh`` extra) is used only by the preparation.
"""

import dataclasses
import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from uuid import uuid4

import numpy as np
from scipy import sparse

from cardioforger.core import root_continuity as rc
from cardioforger.core import root_continuity_wall as rw
from cardioforger.core.hashing import file_sha256

MODEL = "thin-ias-v6+conduction-av-v1+aortic-root-v1+rounded-av-v1+root-continuity-v1"
ANATOMY = "thin-ias-v6+aortic-root-v1+root-continuity-v1"
REPORT = "root-continuity.json"
ASCENDING = {
    "tilt_deg": 40.0,
    "azimuth_deg": 180.0,
    "bend_length_m": 12e-3,
    "length_m": 43e-3,
    "end_radius_m": 11e-3,
    "taper_length_m": 15e-3,
}
PUSH = {"sector_above_stj_m": 20e-3}
MATERIALS = {
    40: {
        "comment": (
            "Aortic root and ascending wall (root continuity; vessel-wall NeoHooke as Mat_39)"
        ),
        "a": "15.18e3",
        "k": "650e3",
    },
    41: {
        "comment": "Aorta-LA apposition band (soft connective tissue; NeoHooke as Mat_61)",
        "a": "1e4",
        "k": "650e3",
    },
}
MYOCARDIUM = (30, 31, 32, 33)


# --------------------------------------------------------------------------- geometry
def build_root6_geometry(source, native, *, geometry, placement, shell_record, log=print):
    """Increments 1-3 on the base data version: returns the final mesh and its provenance."""
    from cardioforger.valves.valve_geometry import load_valve_geometry

    source, native = Path(source), Path(native)
    root5, main = rc.read_tetgen(source), rc.read_tetgen(native)
    cells, labels = root5["cells"], root5["labels"]
    log("Restoring the atria")
    restored, restore_report = rc.restore_atria(main, root5, log=lambda m: None)
    definitions = {
        name: load_valve_geometry(source / f"prepared/valves/{name}.npz")
        for name in ("aortic", "mitral", "tricuspid")
    }
    keep = np.unique(
        np.concatenate(
            [
                np.r_[
                    d.annulus.source_node_ids.ravel(),
                    d.roots.source_node_ids.ravel() if d.roots is not None else np.zeros(0, int),
                ]
                for d in definitions.values()
            ]
        ).astype(np.int64)
    )
    world, local, inlet, outlet = rc.contact_root_world(
        restored, definitions["aortic"], geometry, placement
    )
    with np.load(geometry) as g:
        root_triangles = g["root_triangles"]
    lumen = rw.build_lumen(local, root_triangles, inlet, outlet, world["inflated"], ASCENDING)
    log("LA imprint push")
    displacement, push_report = rw.push_atrium(restored, cells, labels, lumen, options=PUSH)
    pushed, follow_report = rw.follow_elastically(
        restored, cells, labels, displacement, options=PUSH, pinned_nodes=keep
    )
    moved_root = max(
        float(np.abs(w - world[k]).max())
        for k, w in rc.contact_root_world(pushed, definitions["aortic"], geometry, placement)[
            0
        ].items()
    )
    if moved_root > 1e-12:
        raise ValueError(f"The LA push moved the contact root by {moved_root} m")
    log("Hinges, hollowing and trimming")
    hinges, hinge_sources = rc.hinge_loops(
        pushed["original"], definitions, world["original"][inlet], shell_record, placement
    )
    up = world["original"][outlet].mean(0) - world["original"][inlet].mean(0)
    up /= np.linalg.norm(up)
    out, hollow_report = rc.hollow_and_close(
        pushed,
        root5,
        keep_nodes=keep,
        hinges=hinges,
        trim=True,
        aortic_up=up,
        rounds=8,
        log=lambda m: None,
    )
    hollow_report["hinge_sources"] = hinge_sources
    keep_out = out["node_map"][keep]
    if (keep_out < 0).any():
        raise ValueError("Hollowing removed a valve attachment node")
    log("Root wall, band, ascending segment and surround refill")
    wall = rw.build_root_wall(out, lumen, keep_nodes=keep_out, log=log)
    mesh, complete_report = rw.complete_root_wall(out, wall, local, world, log=log)
    out_to_root5 = np.flatnonzero(out["node_map"] >= 0)
    node_source = wall["node_source"]
    node_root5 = np.where(node_source >= 0, out_to_root5[np.maximum(node_source, 0)], -1)
    cell_source = wall["cell_source"]
    cell_root5 = np.where(cell_source >= 0, out["cell_map"][np.maximum(cell_source, 0)], -1)
    return {
        "mesh": mesh,
        "node_root5": node_root5,
        "cell_root5": cell_root5,
        "root5": root5,
        "main": main,
        "restored": restored,
        "pushed": pushed,
        "keep_root5": keep,
        "lumen": wall["lumen"],
        "lumen_nodes": wall["lumen_nodes"],
        "contact_root": {"local": local, "world": world, "inlet": inlet, "outlet": outlet},
        "definitions": definitions,
        "reports": {
            "restore": restore_report,
            "push": {k: v for k, v in push_report.items() if k != "options"},
            "follow": follow_report,
            "hollow": hollow_report,
            "wall": wall["report"],
            "complete": complete_report,
        },
        "zones": wall["zones"],
    }


# --------------------------------------------------------------------------- settings
def add_materials(settings_path):
    """Insert Mat_40 and Mat_41 NeoHooke blocks before ``</Materials>`` (idempotent)."""
    text = Path(settings_path).read_text()
    if "<Mat_40>" in text:
        return
    blocks = []
    for label, m in MATERIALS.items():
        blocks.append(
            f"    <!-- {m['comment']} -->\n"
            f"    <Mat_{label}>\n"
            f"        <Type>NeoHooke</Type>\n"
            f"        <NeoHooke>\n"
            f"            <a>{m['a']}</a>\n"
            f"            <k>{m['k']}</k>\n"
            f"        </NeoHooke>\n"
            f"    </Mat_{label}>\n"
        )
    if text.count("</Materials>") != 1:
        raise ValueError("Settings must contain exactly one </Materials>")
    text = text.replace("</Materials>", "".join(blocks) + "</Materials>")
    ET.fromstring("<root>" + text + "</root>")  # still parses
    Path(settings_path).write_text(text)


# --------------------------------------------------------------------------- EP
def remodel_ep(
    fine,
    nodal_labels,
    mapping,
    root5_original_m,
    root5_cells,
    root5_labels,
    built,
    conductivity,
    stiffness,
    mass,
    stimulation,
    *,
    drop_inverted=False,
    drop_cells=None,
    keep_inside_final_myocardium=False,
    min_volume_ratio=1e-9,
    final_node_moves=None,
    drop_nodes_in_cells=None,
):
    """EP mesh for root6: children of trimmed/relabelled myocardium removed, nodes moved.

    EP cells whose centroid lies in a base myocardium cell that the new mesh removed or relabeled
    (trim, ring widening, lumen intrusions) are deleted; orphan EP nodes go and the rest are
    renumbered in order. EP nodes move with their mechanical parents (reverse mapping, original
    state). Operators: the source entries minus the deleted and moved cells at the old points plus
    the moved cells at the new points, then compacted.
    """
    from cardioforger.electrical.coarse_prepare import assemble_operators

    points = np.asarray(fine["points"], np.float64)
    cells = np.asarray(fine["cells"], np.int64)
    mesh = built["mesh"]
    node_root5, cell_root5 = built["node_root5"], built["cell_root5"]
    kept_cells = np.zeros(len(root5_cells), bool)
    kept_cells[cell_root5[cell_root5 >= 0]] = True
    final_label = np.full(len(root5_cells), -1)
    final_label[cell_root5[cell_root5 >= 0]] = mesh["labels"][cell_root5 >= 0]
    myo = np.isin(root5_labels, MYOCARDIUM)
    gone = myo & (~kept_cells | ~np.isin(final_label, MYOCARDIUM))
    # EP cells inside gone mechanical cells (original state, EP in mm)
    reverse_elements = mapping["reverse_elements"]
    touch = np.zeros(len(points), bool)
    touch[(reverse_elements >= 0) & gone[np.maximum(reverse_elements, 0)]] = True
    candidate = np.flatnonzero(touch[cells].any(1))
    centre = points[cells[candidate]].mean(1) * 1e-3
    # k = 64: with many gone cells the containing one can fall outside the 24 nearest centroids
    if gone.any() and len(candidate):
        owner = rw._containing_cell(centre, root5_original_m, root5_cells[gone], k=64)
    else:  # no myocardium removed or relabeled (e.g. the LA apposition remesh)
        owner = np.full(len(candidate), -1)
    delete = np.zeros(len(cells), bool)
    delete[candidate[owner >= 0]] = True
    kept_inside = 0
    if keep_inside_final_myocardium and delete.any():
        # Hand-remeshed variants: a replaced mechanical cell is "gone" although the tissue is still
        # there. Only EP cells that end up outside the final myocardium go.
        doomed = np.flatnonzero(delete)
        rp_, wts_ = mapping["reverse_points"], mapping["reverse_weights"]
        moved_to = np.zeros_like(root5_original_m)
        present_ = node_root5 >= 0
        moved_to[node_root5[present_]] = mesh["states"]["original"][present_]
        has_ = np.zeros(len(root5_original_m), bool)
        has_[node_root5[present_]] = True
        step = np.where(has_[:, None], moved_to - root5_original_m, 0.0) * 1e3
        shifted = points + np.einsum("nk,nkj->nj", wts_, step[rp_])
        final_cells = mesh["cells"][np.isin(mesh["labels"], MYOCARDIUM)]
        centres = shifted[cells[doomed]].mean(1) * 1e-3
        inside = (
            rw._containing_cell(centres, mesh["states"]["original"], final_cells, k=8) >= 0
        )  # nearly all are found in the first few; the wide search only for the rest
        rest = np.flatnonzero(~inside)
        if len(rest):
            inside[rest] = (
                rw._containing_cell(centres[rest], mesh["states"]["original"], final_cells, k=64)
                >= 0
            )
        delete[doomed[inside]] = False
        kept_inside = int(inside.sum())
    if drop_cells is not None:  # rim variant: EP cells the caller found collapsed
        delete |= np.asarray(drop_cells, bool)
    # node motion (original state)
    new_original = np.zeros_like(root5_original_m)
    present = node_root5 >= 0
    new_original[node_root5[present]] = mesh["states"]["original"][present]
    has_new = np.zeros(len(root5_original_m), bool)
    has_new[node_root5[present]] = True
    displacement = np.where(has_new[:, None], new_original - root5_original_m, 0.0) * 1e3
    rp, wts = mapping["reverse_points"], mapping["reverse_weights"]
    shift = np.einsum("nk,nkj->nj", wts, displacement[rp])
    moved_nodes = np.abs(shift).max(1) > 0
    new_points = points.copy()
    new_points[moved_nodes] += shift[moved_nodes]
    hand_moved = np.zeros(0, np.int64)
    before_hand = new_points  # which cells are dropped never depends on the hand moves
    if final_node_moves is not None:
        # Hand repair of sliver EP cells: (from_mm, to_mm), nodes found by final position. A node
        # that is not exactly there stops the build: the list belongs to another mesh.
        from scipy.spatial import cKDTree

        from_mm, to_mm = (np.asarray(a, np.float64) for a in final_node_moves)
        distance, hand_moved = cKDTree(new_points).query(from_mm)
        if (distance > 1e-3).any() or len(np.unique(hand_moved)) != len(hand_moved):
            raise ValueError("An EP node to move is not at its listed position")
        before_hand = new_points.copy()
        new_points[hand_moved] = to_mm
        moved_nodes = moved_nodes.copy()
        moved_nodes[hand_moved] = True
    if drop_nodes_in_cells is not None:
        # Cells made non-excitable by a label rule (core.tissue_labels): as there, every EP node
        # left must map into excitable tissue, so EP cells with a node inside them go.
        from cardioforger.core import tissue_labels

        inside = tissue_labels._containing(
            before_hand * 1e-3,
            mesh["states"]["original"],
            mesh["cells"][np.asarray(drop_nodes_in_cells, np.int64)],
            tolerance=tissue_labels.REVERSE_TOLERANCE,
        )
        delete |= (inside >= 0)[cells].any(1)
    kept = ~delete
    used = np.zeros(len(points), bool)
    used[np.unique(cells[kept])] = True
    if not used[hand_moved].all():
        raise ValueError("An EP node to move has no EP cell left")
    moved_cells = kept & moved_nodes[cells].any(1)
    signed = rc.signed_volumes(new_points, cells[kept])
    # a cell squashed to rounding level has no reliable sign: it counts as inverted
    flat = rc.signed_volumes(before_hand, cells[kept]) <= min_volume_ratio * np.abs(
        rc.signed_volumes(points, cells[kept])
    )
    inverted_dropped = int(flat.sum()) if drop_inverted else 0
    if inverted_dropped:  # rim variant: the nodes moved up to a few mm
        delete[np.flatnonzero(kept)[flat]] = True
        kept = ~delete
        used = np.zeros(len(points), bool)
        used[np.unique(cells[kept])] = True
        moved_cells = kept & moved_nodes[cells].any(1)
        signed = rc.signed_volumes(new_points, cells[kept])
    if (signed <= 0).any():
        raise RuntimeError(f"{int((signed <= 0).sum())} EP cells invert after remodelling")
    basis = np.stack([fine["cell_data"][k] for k in ("Fiber", "Sheet", "Sheetnormal")], -1).astype(
        np.float64
    )
    material = fine["cell_data"]["Material"].astype(np.int64)
    remove = np.flatnonzero(delete | moved_cells)
    add = np.flatnonzero(moved_cells)
    m_remove, k_remove = assemble_operators(
        points, cells[remove], basis[remove], material[remove], conductivity
    )
    m_add, k_add = assemble_operators(
        new_points, cells[add], basis[add], material[add], conductivity
    )
    n = len(points)

    def patch(old, minus, plus):
        old, minus, plus = (sparse.coo_matrix(m) for m in (old, minus, plus))
        out = sparse.csr_matrix(
            (
                np.concatenate([old.data, -minus.data, plus.data]),
                (
                    np.concatenate([old.row, minus.row, plus.row]),
                    np.concatenate([old.col, minus.col, plus.col]),
                ),
            ),
            shape=(n, n),
        )
        out.sum_duplicates()
        index = np.flatnonzero(used)
        out = out[index][:, index].tocsr()
        out.sort_indices()
        return out

    new_mass, new_stiffness = patch(mass, m_remove, m_add), patch(stiffness, k_remove, k_add)
    renumber = np.full(n, -1)
    renumber[used] = np.arange(used.sum())
    stim = np.asarray(stimulation)
    stim_nodes = stim[:, 0].astype(np.int64)
    if (renumber[stim_nodes] < 0).any():
        raise ValueError("A stimulus node lost its EP tissue")
    report = {
        "gone_mechanical_myocardium_cells": int(gone.sum()),
        "gone_by_material": {int(m): int((gone & (root5_labels == m)).sum()) for m in MYOCARDIUM},
        "ep_cells_kept_inside_final_myocardium": kept_inside,
        "deleted_ep_cells": int(delete.sum()),
        "deleted_ep_cells_by_material": {
            int(m): int((delete & (material == m)).sum()) for m in np.unique(material[delete])
        },
        "orphan_ep_nodes_removed": int((~used).sum()),
        "moved_ep_nodes": int(moved_nodes.sum()),
        "hand_moved_ep_nodes": len(hand_moved),
        "moved_ep_cells": int(moved_cells.sum()),
        "ep_nodes_before_after": [n, int(used.sum())],
        "ep_cells_before_after": [len(cells), int(kept.sum())],
        "min_cell_volume_ratio_moved": float(
            (
                rc.signed_volumes(new_points, cells[moved_cells])
                / rc.signed_volumes(points, cells[moved_cells])
            ).min()
        )
        if moved_cells.any()
        else 1.0,
    }
    return {
        "points": new_points[used],
        "cells": renumber[cells[kept]],
        "cell_data": {k: np.asarray(v)[kept] for k, v in fine["cell_data"].items()},
        "nodal_labels": np.asarray(nodal_labels)[used],
        "mass": new_mass,
        "stiffness": new_stiffness,
        "stimulation_nodes": renumber[stim_nodes],
        "kept_source_cells": np.flatnonzero(kept),
        "report": report,
    }


# --------------------------------------------------------------------------- references
def match_references(case_npz, source_case_npz, cell_root5, node_root5, reorder_vertices=False):
    """Reference shapes of the root6 case.

    Kept cells whose nodes did not move keep the source gradient, volume and basis exactly; kept
    cells with a moved node get inv(F_source) times their design (initial) edges and the source
    basis (their initial deformation equals the source's); new cells, and kept cells whose material
    changed (myocardium relabeled into a widened valve ring), are stress-free at the design state:
    a source deformation carried into another material would be a prestress that material never had.
    ``reorder_vertices``: a fixed geometry (core.hand_mesh) keeps the vertex order of its own source
    build, in which the slit filler was numbered differently: same cells, so the source rows are
    permuted to the mesh's order.
    """
    with np.load(case_npz) as data:
        case = dict(data)
    with np.load(source_case_npz) as data:
        source = {
            k: data[k]
            for k in (
                "cells",
                "nodes",
                "initial_position",
                "gradient",
                "volume",
                "basis",
                "parameters",
            )
        }
    kept = cell_root5 >= 0
    relabelled = np.zeros(len(cell_root5), bool)
    relabelled[kept] = case["parameters"][kept, 10] != source["parameters"][cell_root5[kept], 10]
    kept &= ~relabelled
    src = cell_root5[kept]
    mapped = node_root5[case["cells"][kept]]
    if reorder_vertices and (mapped >= 0).all():
        for row in np.flatnonzero((mapped != source["cells"][src]).any(1)):
            cell = source["cells"][src[row]]
            order = np.argsort(cell)[np.searchsorted(np.sort(cell), mapped[row])]
            if np.array_equal(cell[order], mapped[row]):
                source["cells"][src[row]] = mapped[row]
                source["gradient"][src[row]] = source["gradient"][src[row]][order]
    if (mapped < 0).any() or not np.array_equal(mapped, source["cells"][src]):
        raise ValueError("Kept cells must keep their source node order")
    node_ok = node_root5 >= 0
    same = np.zeros(len(node_root5), bool)
    same[node_ok] = (
        np.abs(case["nodes"][node_ok] - source["nodes"][node_root5[node_ok]]).max(1) == 0
    ) & (
        np.abs(
            case["initial_position"][node_ok] - source["initial_position"][node_root5[node_ok]]
        ).max(1)
        == 0
    )
    ids = np.flatnonzero(kept)
    unmoved = same[case["cells"][ids]].all(1)
    for key in ("gradient", "volume", "basis"):
        case[key][ids[unmoved]] = source[key][src[unmoved]]
    moved_ids, moved_src = ids[~unmoved], src[~unmoved]
    gradient = np.einsum(
        "eia,eib->eab",
        source["initial_position"][source["cells"][moved_src]],
        source["gradient"][moved_src],
    )
    inflated = case["initial_position"]
    c = case["cells"][moved_ids]
    edges = (inflated[c[:, 1:]] - inflated[c[:, :1]]).transpose(0, 2, 1)
    reference = np.linalg.solve(gradient, edges)
    new_ids = np.flatnonzero(~kept)
    case["basis"][relabelled] = source["basis"][cell_root5[relabelled]]
    c = case["cells"][new_ids]
    new_reference = (inflated[c[:, 1:]] - inflated[c[:, :1]]).transpose(0, 2, 1)
    for index, ref in ((moved_ids, reference), (new_ids, new_reference)):
        if (np.linalg.det(ref) <= 0).any():
            raise RuntimeError("A root6 reference shape is not positively oriented")
        inverse = np.linalg.inv(ref)
        case["gradient"][index] = np.concatenate((-inverse.sum(1)[:, None], inverse), axis=1)
        case["volume"][index] = np.abs(np.linalg.det(ref)) / 6
    case["basis"][moved_ids] = source["basis"][moved_src]
    np.savez(case_npz, **case)
    return {
        "kept_unmoved_cells_exact": int(unmoved.sum()),
        "kept_moved_cells_source_initial_deformation": len(moved_ids),
        "new_cells_stress_free_at_design": len(new_ids),
        "of_which_relabelled_kept_cells": int(relabelled.sum()),
    }


# --------------------------------------------------------------------------- valves
def reindex_valves(source_prepared, prepared, node_root5, log=print):
    """Valve definitions on root6 node ids (attachments unchanged), then the valve system."""
    from cardioforger.core.case import load_case
    from cardioforger.valves.passive_valves import PassiveValveOptions
    from cardioforger.valves.valve_geometry import (
        load_valve_geometry,
        save_valve_geometry,
    )
    from cardioforger.valves.valve_system import VALVE_NAMES, prepare_valve_system

    source_prepared, prepared = Path(source_prepared), Path(prepared)
    with np.load(prepared / "mechanics/case.npz") as case:
        new = case["initial_position"]
    root5_to_6 = np.full(int(node_root5.max()) + 1, -1)
    root5_to_6[node_root5[node_root5 >= 0]] = np.flatnonzero(node_root5 >= 0)
    record = json.loads((source_prepared / "valves/valves.json").read_text())
    staged = prepared / ".valves-reindexed"
    staged.mkdir()
    report = {}
    for name in VALVE_NAMES:
        geometry = load_valve_geometry(source_prepared / f"valves/{name}.npz")
        old = geometry.reference_source_nodes_m

        def remap(attachment, name=name, old=old):
            ids = root5_to_6[attachment.source_node_ids]
            if (ids < 0).any():
                raise ValueError(f"{name}: a valve attachment node is not in root6")
            shift = float(np.linalg.norm(new[ids] - old[attachment.source_node_ids], axis=-1).max())
            return dataclasses.replace(attachment, source_node_ids=ids), shift

        annulus, shift = remap(geometry.annulus)
        roots, root_shift = (None, 0.0) if geometry.roots is None else remap(geometry.roots)
        shift = max(shift, root_shift)
        if name == "aortic" and shift > 1e-9:
            raise ValueError(f"aortic valve attachments moved {shift * 1e3:.6f} mm")
        provenance = dict(geometry.provenance)
        with np.load(source_prepared / f"valves/{name}.npz", allow_pickle=False) as saved:
            provenance["root_continuity_source_fingerprint"] = json.loads(str(saved["metadata"]))[
                "fingerprint"
            ]
        root_record = provenance.get("aortic_root")
        if isinstance(root_record, dict) and "annulus_ring_source_node_ids" in root_record:
            ring = np.asarray(root_record["annulus_ring_source_node_ids"])
            if (root5_to_6[ring] < 0).any():
                raise ValueError(f"{name}: an annulus ring node is not in root6")
            provenance["aortic_root"] = {
                **root_record,
                "annulus_ring_source_node_ids": root5_to_6[ring].tolist(),
                "annulus_ring_source_node_ids_main_root5": ring.tolist(),
            }
        provenance["root_continuity_reindex"] = (
            "main-root5 definition re-indexed to main-root6 nodes and re-referenced to the "
            "main-root6 initial state (as prepare-aortic-root re-referenced it); leaflets, chords "
            f"and offsets unchanged; attached nodes moved at most {shift * 1e3:.3f} mm "
            "(atrial restore toward data/main)"
        )
        save_valve_geometry(
            staged / f"{name}.npz",
            dataclasses.replace(
                geometry,
                annulus=annulus,
                roots=roots,
                reference_source_nodes_m=new.copy(),
                provenance=provenance,
            ),
        )
        report[name] = {"attachment_shift_mm_vs_main_root5": shift * 1e3}
    metadata = prepare_valve_system(
        load_case(prepared / "mechanics", device="cpu"),
        prepared / "valves",
        supplied={name: staged / f"{name}.npz" for name in VALVE_NAMES},
        options=PassiveValveOptions(**record["mechanical_options"]),
    )
    shutil.rmtree(staged)
    for key in set(record) - set(metadata):
        metadata[key] = record[key]
    metadata["root_continuity_reindex"] = (
        "main-root5 valves re-indexed to main-root6 nodes; geometry unchanged"
    )
    (prepared / "valves/valves.json").write_text(json.dumps(metadata, indent=1))
    for extra in sorted((source_prepared / "valves").iterdir()):
        if extra.is_dir() and not (prepared / "valves" / extra.name).exists():
            shutil.copytree(extra, prepared / "valves" / extra.name)
    return report


# --------------------------------------------------------------------------- driver
REGENERATED = {
    "JPhys/geoFiles/EP.vtu",
    "JPhys/geoFiles/heart.mat",
    "JPhys/geoFiles/heart.mass.mat",
    "JPhys/geoFiles/heart.vec",
    "JPhys/tetgen/heartT4.node",
    "JPhys/tetgen/UnloadedState_Final.node",
    "JPhys/tetgen/InflatedState.node",
    "JPhys/tetgen/heartT4.ele",
    "JPhys/tetgen/heartT4.bases",
    "JPhys/tetgen/heartT4.sur",
    "JPhys/stimFiles/stimulation.acnd",
}


def _ascending_record(lumen):
    cl = lumen.centreline
    p0, t0, _, _ = cl.frame(0.0)
    p1, t1, _, _ = cl.frame(cl.length)
    to_world = lambda p: (np.asarray(p) @ lumen.rotation + lumen.translation).tolist()  # noqa: E731
    return {
        **ASCENDING,
        "frame": "root-local (z = root axis, inlet -> STJ) and world inflated (m)",
        "stj_height_m": float(lumen.stj_height),
        "axis_start_local_m": np.asarray(p0[0]).tolist(),
        "axis_start_world_m": to_world(p0[0]),
        "axis_end_local_m": np.asarray(p1[0]).tolist(),
        "axis_end_world_m": to_world(p1[0]),
        "end_tangent_world": (np.asarray(t1[0]) @ lumen.rotation).tolist(),
        "start_tangent_world": (np.asarray(t0[0]) @ lumen.rotation).tolist(),
        "start_radius_m": float(cl.radius(0.0)),
        "end_radius_m_measured": float(cl.radius(cl.length)),
        "port": {
            "surface_id": rw.OUTLET_PORT_SURFACE,
            "centre_world_m": to_world(p1[0]),
            "normal_world": (np.asarray(t1[0]) @ lumen.rotation).tolist(),
            "radius_m": float(cl.radius(cl.length)),
            "arc_length_m": float(cl.length),
        },
        "deviations_from_round_3": {
            "bend_length_m": "12 mm, not 4 mm: a 4 mm bend at 40 deg has a 5.7 mm bend radius, "
            "smaller than the 13 mm tube radius, so the tube folds",
            "length_m": "43 mm so the port ring is fully clear of the surround",
        },
    }


def prepare_root_continuity_data(
    source,
    native,
    output,
    *,
    geometry,
    placement,
    shell_record,
    workers=8,
    built=None,
    model=MODEL,
    anatomy=ANATOMY,
    continuity_extra=None,
    reverse_tolerance=2e-4,
    log=print,
):
    """Write ``output`` from the base ``source`` and native ``native``.

    ``built`` may be a successor geometry chained to the base mesh with its own
    ``model``/``anatomy``; ``continuity_extra`` adds entries to the manifest's ``root_continuity``
    identity (e.g. the ring node sets). ``reverse_tolerance`` is the EP reverse-mapping
    extrapolation tolerance.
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
    )
    from cardioforger.core.septum import write_petsc_matrix, write_petsc_vector
    from cardioforger.coupling.feedback import prepare_feedback, read_conductivity
    from cardioforger.coupling.mapping import prepare_ep_mapping
    from cardioforger.diagnostics.mesh_quality import _tet_summary, tet_quality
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

    source, native, output = Path(source).resolve(), Path(native).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Use a fresh output directory: {output}")
    source_record = json.loads((source / MANIFEST).read_text())
    if built is None:
        built = build_root6_geometry(
            source,
            native,
            geometry=geometry,
            placement=placement,
            shell_record=shell_record,
            log=log,
        )
    mesh = built["mesh"]
    stage = output.with_name(f".{output.name}.preparing-{uuid4().hex}")
    shutil.copytree(
        source / "source",
        stage / "source",
        ignore=lambda folder, names: [
            n
            for n in names
            if str((Path(folder) / n).relative_to(source / "source")) in REGENERATED
        ],
    )
    for name in ("septum-remodel.json", "aortic-root-remodel.json"):
        if (source / name).is_file():
            shutil.copy2(source / name, stage / name)
    shutil.copy2(source / MANIFEST, stage / f"source-{MANIFEST}")
    target = stage / "source/JPhys"
    log("Writing TetGen files and materials")
    rc.write_tetgen(target / "tetgen", mesh, source / "source/JPhys/tetgen")
    add_materials(target / "settings/ultrasound_IV.xml")
    log("Electrophysiology mesh")
    root5 = built["root5"]
    fine = meshio.read(source / "source/JPhys/geoFiles/EP.vtu")
    fine_mesh = {
        "points": fine.points,
        "cells": fine.get_cells_type("tetra"),
        "cell_data": {k: v["tetra"] for k, v in fine.cell_data_dict.items()},
    }
    nodal = read_petsc_vector(source / "source/JPhys/geoFiles/heart.vec").astype(np.int64)
    with np.load(source / "prepared/mapping/mapping.npz") as m:
        mapping = {k: m[k] for k in ("reverse_elements", "reverse_points", "reverse_weights")}
    stim_path = source / "source/JPhys/stimFiles/stimulation.acnd"
    stim_lines = stim_path.read_text().splitlines()
    stimulation = np.loadtxt(stim_path, usecols=range(5), ndmin=2)
    ep = remodel_ep(
        fine_mesh,
        nodal,
        mapping,
        root5["states"]["original"],
        root5["cells"],
        root5["labels"],
        built,
        read_conductivity(source / "source/JPhys/materialFiles/materialIntra.def"),
        read_petsc_matrix(source / "source/JPhys/geoFiles/heart.mat"),
        read_petsc_matrix(source / "source/JPhys/geoFiles/heart.mass.mat"),
        stimulation,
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
    lines = []
    for line, node in zip(stim_lines, ep["stimulation_nodes"], strict=True):
        parts = line.split()
        lines.append(" ".join([str(int(node)), *parts[1:]]))
    (target / "stimFiles/stimulation.acnd").write_text("\n".join(lines) + "\n")
    prepared = stage / "prepared"
    log("Mechanics case and references")
    prepare_case(target / "settings/ultrasound_IV.xml", prepared / "mechanics")
    references = match_references(
        prepared / "mechanics/case.npz",
        source / "prepared/mechanics/case.npz",
        built["cell_root5"],
        built["node_root5"],
        reorder_vertices=bool(built.get("reorder_source_vertices")),
    )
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
    log("Left-heart flow boundaries and valves")
    with np.load(prepared / "mechanics/case.npz") as case:
        initial = case["initial_position"]
    geometry_flow = prepare_left_heart_boundaries_orifice_disks(prepared / "mechanics")
    save_coarse_flow_geometry(prepared / "coarse-flow.npz", geometry_flow)
    valves = reindex_valves(source / "prepared", prepared, built["node_root5"], log=log)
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
    quality = {
        name: {
            k: v
            for k, v in _tet_summary(tet_quality(state[mesh["cells"]])).items()
            if k
            in (
                "cells",
                "inverted",
                "slivers_min_dihedral_lt_10deg",
                "min_dihedral_deg",
                "mean_ratio",
            )
        }
        for name, state in mesh["states"].items()
    }
    report = {
        "schema": "root-continuity-v1",
        "source": str(source),
        "native": str(native),
        "labels": {
            **rc.LABELS,
            "40": "aortic root and ascending wall"
            + ("; main pulmonary trunk wall" if (mesh["surface_ids"] == 178).any() else ""),
            "41": "aorta-LA apposition band",
        },
        "surfaces": {
            **{str(v): f"{k} orifice interface disk" for k, v in rc.ORIFICE_SURFACE_IDS.items()},
            str(rw.ROOT_LUMEN_SURFACE): "aortic root and ascending lumen (blood side of the wall)",
            str(rw.OUTLET_PORT_SURFACE): "ascending outlet port disk",
            **(
                {
                    "178": "main pulmonary trunk lumen (blood side of the trunk wall)",
                    "177": "pulmonary trunk outlet port disk",
                }
                if (mesh["surface_ids"] == 178).any()
                else {}
            ),
        },
        "materials": MATERIALS,
        # a fixed geometry (core.hand_mesh) carries the record instead of the lumen object
        "ascending": built.get("ascending") or _ascending_record(built["lumen"]),
        "geometry": built["reports"],
        "mesh_quality": quality,
        "electrical": ep["report"],
        "references": references,
        "coarse_flow_fingerprint": geometry_flow.fingerprint(),
        "valves": valves,
        "initial_nodes": len(initial),
    }
    (stage / REPORT).write_text(json.dumps(report, indent=1, default=float) + "\n")
    record = {
        "schema": 1,
        "status": "complete",
        "model": model,
        "anatomy": anatomy,
        "electrical": "prepared/electrical-main",
        "ecg": "prepared/ecg-main",
        "source_data": portable_path(source),
        "source_model": source_record.get("model"),
        "source_manifest_sha256": file_sha256(source / MANIFEST),
        "preparation_staging_directory": portable_path(stage),
        "workers": workers,
        "preparation_sha256": _preparation_hashes(),
        "configs_sha256": {name: file_sha256(CONFIGS / name) for name in CONFIG_NAMES},
        "septum_options": source_record.get("septum_options"),
        "aortic_root_design": source_record.get("aortic_root_design"),
        "root_continuity": {
            "labels": report["labels"],
            "surfaces": report["surfaces"],
            "ascending": report["ascending"],
            "materials": MATERIALS,
        },
        "files_sha256": (files := _files_sha256(stage)),
        "limits": "Root continuity (main-root6): the root wall carries no lumen pressure "
        "(as the main-root5 proxy block); see root-continuity.json.",
    }
    aortic = json.loads((prepared / "valves/valves.json").read_text())["valves"]
    record["root_continuity"]["aortic_definition_fingerprint"] = next(
        v["fingerprint"] for v in aortic if v["name"] == "aortic"
    )
    record["root_continuity"]["case_sha256"] = files["prepared/mechanics/case.npz"]
    record["root_continuity"].update(continuity_extra or {})
    (stage / MANIFEST).write_text(json.dumps(record, indent=2) + "\n")
    stage.rename(output)
    return report
