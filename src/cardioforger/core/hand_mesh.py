"""Data version from the fixed hand-edited mechanics mesh (``hand-mesh-v1``, main-root12).

Checks that stop the build: after the removals, no EP cell may collapse in a mechanical reference
state (``_ep_collapse_rules``), since a cell that does is what stops a beat within its first
milliseconds; EP nodes must still be inside the rules of ``remodel_ep``. A new removal is never made
silently: it means the list does not match this mesh.
"""

import dataclasses
import io
import json
import lzma
import pickle
import shutil
import time
from pathlib import Path

import numpy as np

from cardioforger.core.hashing import file_sha256

VERSION = "hand-mesh-v1"
SUFFIX = "+" + VERSION
REPORT = "hand-mesh.json"
TRUNK8_FILE = "trunk-root8.npz.xz"
TRUNK9_FILE = "trunk-root9.npz.xz"
MESH_FILE = "hand-mesh.npz.xz"
EP_FILE = "hand-mesh-ep.npz"
# EP operators and quality of cells moved with the mesh; values of the build the first beat ran on.
MIN_VOLUME_RATIO = 0.1
START_DEFORMATION = (0.45, 6.0)
MIN_SHAPE_QUALITY = 0.09
REVERSE_TOLERANCE = 1e-3
# The mesher accepts the AV shell only where each cusp's free edge has one sharp turn (the rim was
# redesigned): the design roll -20 deg plus this offset, the smallest that works on this mesh.
DESIGN_STATE = "inflated"  # the case's initial position: the state of the curtain rule
AORTIC_ROLL_OFFSET_DEG = 4.5
AORTIC_ROLL_SEARCH_DEG = 8.0
WINDING = ((130, 1), (131, 1), (132, 1), (133, 1), (161, 1), (175, 1), (178, 1), (160, -1))
_FACES = np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]])
_OPPOSITE = np.array([3, 2, 1, 0])
_EDGES = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))


def _plain(value):
    """JSON form of a report value (numpy scalars and arrays included)."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _save_xz(path, arrays):
    """``np.savez`` content in xz: deterministic bytes, a third smaller than deflate."""
    buffer = io.BytesIO()
    np.savez(buffer, **arrays)
    Path(path).write_bytes(lzma.compress(buffer.getvalue(), preset=9 | lzma.PRESET_EXTREME))


def _load_xz(path):
    with np.load(io.BytesIO(lzma.decompress(Path(path).read_bytes())), allow_pickle=False) as saved:
        return {key: saved[key] for key in saved.files}


def _mesh_arrays(mesh, keys=None):
    arrays = {f"state_{k}": np.asarray(v) for k, v in mesh["states"].items()}
    scalars = {}
    for key, value in mesh.items():
        if key == "states" or (keys is not None and key not in keys):
            continue
        if isinstance(value, np.ndarray):
            arrays[f"array_{key}"] = value
        elif isinstance(value, dict):  # lists of node ids per rim, kept as JSON
            scalars[key] = _plain(value)
        else:
            scalars[key] = _plain(value)
    arrays["scalars"] = np.array(json.dumps(scalars, sort_keys=True))
    return arrays


def _mesh_from(saved):
    mesh = {"states": {}}
    for key, value in saved.items():
        if key.startswith("state_"):
            mesh["states"][key.removeprefix("state_")] = value
        elif key.startswith("array_"):
            mesh[key.removeprefix("array_")] = value
    mesh.update(json.loads(str(saved["scalars"])))
    return mesh


# --------------------------------------------------------------------------- the fixed mesh
def compact_mesh(edited, source):
    """``edited`` (the viewer's mesh, unused nodes kept) without unused nodes, and its maps.

    ``cell_map``: source cell of a cell whose nodes did not change (one per source cell), else -1;
    ``node_map``: source node of a node, -1 for a new one.
    """
    cells, triangles = np.asarray(edited["cells"]), np.asarray(edited["triangles"])
    used = np.unique(np.r_[cells.ravel(), triangles.ravel()])
    if not set(np.unique(triangles).tolist()) <= set(np.unique(cells).tolist()):
        raise ValueError("A surface triangle sits on a node without a cell")
    renumber = -np.ones(len(edited["markers"]), np.int64)
    renumber[used] = np.arange(len(used))
    source_nodes = len(source["markers"])
    node_map = np.where(used < source_nodes, used, -1)
    compact = renumber[cells]
    parent = np.asarray(edited["parent"])
    source_cells = np.asarray(source["cells"])
    cell_map = np.where((node_map[compact] == source_cells[parent]).all(1), parent, -1)
    _, first = np.unique(cell_map[cell_map >= 0], return_index=True)
    once = np.zeros(len(cells), bool)
    once[np.flatnonzero(cell_map >= 0)[first]] = True
    cell_map = np.where(once, cell_map, -1)
    labels = np.asarray(edited["labels"])
    report = {
        "nodes": [source_nodes, len(used)],
        "new_nodes": int((node_map < 0).sum()),
        "cells": [len(source_cells), len(cells)],
        "kept_cells": int(once.sum()),
        "new_cells": int((~once).sum()),
        "new_cell_labels": {
            int(k): int(v)
            for k, v in zip(*np.unique(labels[~once], return_counts=True), strict=True)
        },
    }
    mesh = {
        "states": {k: np.asarray(v)[used] for k, v in edited["states"].items()},
        "cells": compact,
        "labels": labels,
        "bases": np.asarray(edited["bases"]),
        "cell_map": cell_map,
        "node_map": node_map,
        "triangles": renumber[triangles],
        "surface_ids": np.asarray(edited["surface_ids"]),
        "markers": np.asarray(edited["markers"])[used],
    }
    return mesh, report


def fix_winding(mesh):
    """Winding of the tissue surfaces as in every earlier version: cavities, lumens and filler
    contact point into their own cell, heart contact 160 away from it. No node moves. Disks, ports
    and caps have no cell and stay; a contact triangle between two cells is no outer surface."""
    x = np.asarray(mesh["states"]["original"])
    cells = np.asarray(mesh["cells"])
    triangles = np.asarray(mesh["triangles"]).copy()
    surfaces = np.asarray(mesh["surface_ids"])
    n = len(x)
    faces = np.sort(cells[:, _FACES].reshape(-1, 3), 1)
    keys = (faces[:, 0] * n + faces[:, 1]) * n + faces[:, 2]
    opposite = cells[np.repeat(np.arange(len(cells)), 4), np.tile(_OPPOSITE, len(cells))]
    order = np.argsort(keys)
    keys, opposite = keys[order], opposite[order]
    out = {}
    for sid, sign in WINDING:
        index = np.flatnonzero(surfaces == sid)
        sorted_t = np.sort(triangles[index], 1)
        query = (sorted_t[:, 0] * n + sorted_t[:, 1]) * n + sorted_t[:, 2]
        low, high = np.searchsorted(keys, query, "left"), np.searchsorted(keys, query, "right")
        one = high - low == 1
        index, low = index[one], low[one]
        normal = np.cross(
            x[triangles[index, 1]] - x[triangles[index, 0]],
            x[triangles[index, 2]] - x[triangles[index, 0]],
        )
        side = np.einsum("ij,ij->i", normal, x[opposite[low]] - x[triangles[index]].mean(1)) * sign
        wrong = index[side < 0]
        triangles[wrong] = triangles[wrong][:, [0, 2, 1]]
        out[str(sid)] = {
            "flipped": len(wrong),
            "of": len(index),
            "not_on_one_cell": int((~one).sum()),
        }
    sorted_all = np.sort(triangles, 1)
    query = (sorted_all[:, 0] * n + sorted_all[:, 1]) * n + sorted_all[:, 2]
    inner = (surfaces == 160) & (
        np.searchsorted(keys, query, "right") - np.searchsorted(keys, query, "left") == 2
    )
    out["contact_triangles_inside_tissue_dropped"] = triangles[inner].tolist()
    return {**mesh, "triangles": triangles[~inner], "surface_ids": surfaces[~inner]}, out


def apply_curtain_rule(mesh):
    """Ventricular cells the aorto-mitral curtain rule selects become fibrous (label 42), as on
    every earlier version. The hand edits added muscle there. The build removes their EP: cells
    whose center lies in them and cells with a node in them (``remodel_ep``). A second pass selects
    nothing."""
    from cardioforger.core import tissue_labels

    selected, report = tissue_labels.identify_curtain(
        mesh["states"][DESIGN_STATE], mesh["cells"], mesh["labels"], mesh["triangles"],
        mesh["surface_ids"],
    )  # fmt: skip
    labels = np.asarray(mesh["labels"]).copy()
    labels[selected] = tissue_labels.CURTAIN_LABEL
    record = {
        "cells": selected.tolist(),
        "from_labels": np.asarray(mesh["labels"])[selected].tolist(),
        "new_cells_only": bool((mesh["cell_map"][selected] < 0).all()),
        "volume_ml": report["volume_ml"],
    }
    return {**mesh, "labels": labels}, record


def freeze_mesh(edited_pickle, base, output, *, report=None):
    """Write ``hand-mesh.npz.xz`` from the viewer's pickle and the base the mesh was edited on.
    Maintainer tool: no preparation stage calls it."""
    from cardioforger.core import root_continuity as rc

    with Path(edited_pickle).open("rb") as handle:
        edited = pickle.load(handle)
    mesh, compact_report = compact_mesh(edited, rc.read_tetgen(base))
    mesh, winding = fix_winding(mesh)
    mesh, curtain = apply_curtain_rule(mesh)
    record = {
        **compact_report,
        "surface_winding_fixed": winding,
        "curtain_rule": curtain,
        **(report or {}),
    }
    _save_xz(output, {**_mesh_arrays(mesh), "report": np.array(json.dumps(record, sort_keys=True))})
    return record


def load_mesh(path):
    """The fixed mesh as ``write_tetgen``/``remodel_ep`` read it, and its report."""
    saved = _load_xz(path)
    return _mesh_from(saved), json.loads(str(saved["report"]))


def freeze_trunk(study, root5, old_root5, output8, output9):
    """Write the two trunk meshes from the pickles in ``study``. Maintainer tool.

    ``root5``: the pinned base mesh of ``prepare_all`` (its slit filler is numbered canonically),
    ``old_root5``: the earlier base mesh the pickles chain to; ``cell_root5`` moves to the former.
    """
    from cardioforger.core import root_continuity as rc
    from cardioforger.core.prepare_all import root8_continuity_extra
    from cardioforger.core.root_continuity_prepare import _ascending_record

    study = Path(study)

    def read(name):
        with (study / name).open("rb") as handle:
            return pickle.load(handle)

    built = read("experimental-root8-v2.pkl")
    trial = read("root8-wall-patch-optimized-v3.pkl")
    parent = trial["parent"]
    built["mesh"] = trial["mesh"]
    built["cell_root5"] = built["cell_root5"][parent]
    built["cell_root7"] = built["cell_root7"][parent]
    built["trunk_wall_cells"] = np.flatnonzero(
        (built["cell_root7"] < 0) & (built["mesh"]["labels"] == 40)
    )
    built["reports"]["experimental_cleanup"] = {
        "status": "unqualified",
        "aortic_ra_static_surface_crossings": 0,
        "pulmonary_ra_static_surface_crossings": 0,
        "states_checked": ["inflated", "original", "unloaded"],
        "dynamic_clearance": "not tested",
        "additional_quality_audit": "audit-static-candidate.log",
        "root_shift_mm": 1.0,
        "root_tilt_deg": 25.0,
        "distal_surface_fraction_approx": 0.28,
        "fixed_valve_hinge_rebinding_required": True,
    }
    extra = root8_continuity_extra(
        read("experimental-root7-ra-pushed-v3.pkl"),
        built,
        "experimental-root7-pulmonary-shift-refined.npz",
    )
    old = np.sort(rc.read_tetgen(old_root5)["cells"], 1)
    new = np.sort(rc.read_tetgen(root5)["cells"], 1)
    numbers = {tuple(cell): k for k, cell in enumerate(new.tolist())}
    moved = np.array([numbers[tuple(cell)] for cell in old.tolist()], np.int64)
    cell_root5 = built["cell_root5"]
    pinned = np.where(cell_root5 >= 0, moved[np.maximum(cell_root5, 0)], -1)
    arrays = _mesh_arrays(built["mesh"])
    arrays.update(
        node_root5=np.asarray(built["node_root5"]),
        cell_root5=pinned,
        reports=np.array(json.dumps(_plain(built["reports"]), sort_keys=True)),
        continuity_extra=np.array(json.dumps(_plain(extra), sort_keys=True)),
        ascending=np.array(json.dumps(_plain(_ascending_record(built["lumen"])), sort_keys=True)),
    )
    _save_xz(output8, arrays)
    cached = read("root9-dynamic-clearance-verified-mesh-cache.pkl")
    _save_xz(
        output9,
        {
            **_mesh_arrays(cached["mesh"]),
            "report": np.array(json.dumps(_plain(cached["report"]), sort_keys=True)),
            "options": np.array(json.dumps(cached["options"], sort_keys=True)),
        },
    )


def prepare_trunk_root8(root5, main, output, frozen, paths, *, workers=6, log=print):
    """``output``: the trunk-clearance mesh chained to ``root5``."""
    from cardioforger.core import pulmonary_trunk as pt
    from cardioforger.core import root_continuity as rc

    saved = _load_xz(frozen)
    built = {
        "mesh": _mesh_from(saved),
        "node_root5": saved["node_root5"],
        "cell_root5": saved["cell_root5"],
        "root5": rc.read_tetgen(root5),
        "reports": json.loads(str(saved["reports"])),
        "ascending": json.loads(str(saved["ascending"])),
        "reorder_source_vertices": True,
    }
    pt.prepare_root8_data(
        root5,
        main,
        output,
        built=built,
        prepare_kwargs={
            "geometry": paths["mechanical-geometry.npz"],
            "placement": paths["placement.json"],
            "shell_record": paths["mitral-shell-template.npz"],
            "workers": workers,
            "continuity_extra": json.loads(str(saved["continuity_extra"])),
        },
        log=log,
    )


def prepare_trunk_root9(root8, output, frozen, *, workers=6, log=print):
    """``output``: the base of the hand mesh: LA apposition of the fixed mesh on ``root8``."""
    from cardioforger.core import la_apposition as la

    saved = _load_xz(frozen)
    options = json.loads(str(saved["options"]))
    cache = Path(output).with_name(f".{Path(output).name}.mesh-cache.pkl")
    with cache.open("wb") as handle:
        pickle.dump(
            {
                "data": str(Path(root8).resolve()),
                "options": options,
                "mesh": _mesh_from(saved),
                "report": json.loads(str(saved["report"])),
            },
            handle,
        )
    la.prepare_la_apposition(
        root8, output, workers=workers, options=options, mesh_cache=cache, log=log
    )
    cache.unlink()


def load_ep_edits(path):
    """Fixed EP edits: ``(vertex tuples of the base EP cells to drop, hand moves or None)``."""
    with np.load(path, allow_pickle=False) as saved:
        moves = None
        if "from_mm" in saved.files:
            moves = (saved["from_mm"].copy(), saved["to_mm"].copy())
        return saved["drop_tuples"].copy(), moves


def freeze_ep_edits(output, base_ep_cells, drop_cells, *, moves=None):
    """Write ``hand-mesh-ep.npz``: the listed base cells as sorted vertex tuples (cell order is
    not stable between builds of the base, the cells are) and optional node moves."""
    tuples = np.sort(np.asarray(base_ep_cells)[np.asarray(drop_cells)], 1).astype(np.uint32)
    arrays = {"drop_tuples": tuples[np.lexsort(tuples.T[::-1])]}
    if moves is not None:
        arrays.update(from_mm=np.asarray(moves[0]), to_mm=np.asarray(moves[1]))
    np.savez_compressed(output, **arrays)


def _cells_of_tuples(cells, tuples):
    """Mask of ``cells`` (any vertex order) listed in ``tuples``; every tuple must be found."""
    ordered = np.sort(np.asarray(cells, np.int64), 1)
    base = int(ordered.max()) + 1
    key = lambda t: ((t[:, 0] * base + t[:, 1]) * base + t[:, 2]) * base + t[:, 3]  # noqa: E731
    wanted = key(np.asarray(tuples, np.int64))
    mask = np.isin(key(ordered), wanted)
    if mask.sum() != len(np.unique(wanted)):
        raise ValueError(
            f"Only {int(mask.sum())} of the {len(wanted)} frozen EP removals exist in this base"
        )
    return mask


# --------------------------------------------------------------------------- the build
def _ep_collapse_rules(ep_mesh, mapping, mesh):
    """EP cells that would collapse when their nodes follow the mechanics to a reference state.

    A beat measures an EP cell's deformation against its unloaded shape, and its four nodes follow
    the mechanical cells that own them. These rules separate the cells that passed the strict beat
    from those that stop it: nearly vanishing or thin in a state, a start deformation beyond the
    range of the beat that ran, nodes on mechanical cells that share no node, atrial and
    ventricular owners joined by at most one node. Returns (mask, report).
    """
    from cardioforger.core import root_continuity as rc

    cells = ep_mesh.get_cells_type("tetra")
    points = np.asarray(ep_mesh.points, np.float64) * 1e-3
    with np.load(mapping) as saved:
        rp, rw, rm, re_ = (
            saved[k]
            for k in ("reverse_points", "reverse_weights", "reverse_mapped", "reverse_elements")
        )
    v0 = rc.signed_volumes(points, cells)
    bad = np.zeros(len(cells), bool)
    volumes, out = {}, {}
    quality = np.ones(len(cells))
    for state in ("unloaded", "inflated", "original"):
        x = np.where(rm[:, None], np.einsum("nk,nkj->nj", rw, mesh["states"][state][rp]), points)
        volumes[state] = rc.signed_volumes(x, cells)
        ratio = volumes[state] / v0
        out[state] = [
            int((ratio <= 0).sum()),
            int((ratio < MIN_VOLUME_RATIO).sum()),
            float(ratio.min()),
        ]
        bad |= ratio < MIN_VOLUME_RATIO
        edge2 = sum(((x[cells[:, a]] - x[cells[:, b]]) ** 2).sum(1) for a, b in _EDGES)
        quality = np.minimum(quality, 12 * (3 * np.abs(volumes[state])) ** (2 / 3) / edge2)
    start = np.stack(
        [volumes["inflated"] / volumes["unloaded"], volumes["original"] / volumes["unloaded"]]
    )
    rule_start = (start.min(0) < START_DEFORMATION[0]) | (start.max(0) > START_DEFORMATION[1])
    owners = rp[cells]
    shared = np.full(len(cells), 4, np.int8)
    for a, b in _EDGES:
        common = (owners[:, a][:, :, None] == owners[:, b][:, None, :]).any(2).sum(1)
        shared = np.minimum(shared, common)
    labels = np.asarray(mesh["labels"])[re_[cells]]
    atrioventricular = np.isin(labels, (30, 31)).any(1) & np.isin(labels, (32, 33)).any(1)
    rule_bridge = shared == 0
    rule_one_node = (shared <= 1) & atrioventricular
    rule_thin = quality < MIN_SHAPE_QUALITY
    out["moving_tissue_rules"] = {
        "thin": int(rule_thin.sum()),
        "thinnest": float(quality.min()),
        "no_shared_node": int(rule_bridge.sum()),
        "start_deformation": int(rule_start.sum()),
        "atrioventricular_one_node": int(rule_one_node.sum()),
        "start_deformation_range": [float(start.min()), float(start.max())],
    }
    return bad | rule_start | rule_bridge | rule_one_node | rule_thin, out


def _reindex_valves(source_prepared, prepared, node_map):
    """As ``root_continuity_prepare.reindex_valves``, but an attachment node that is gone takes
    the nearest new node and the AV attachments may move: the rims were redesigned, and the shell
    valves carry the leaflets."""
    from scipy.spatial import cKDTree

    from cardioforger.core.case import load_case
    from cardioforger.valves.passive_valves import PassiveValveOptions
    from cardioforger.valves.valve_geometry import (
        load_valve_geometry,
        save_valve_geometry,
    )
    from cardioforger.valves.valve_system import VALVE_NAMES, prepare_valve_system

    with np.load(prepared / "mechanics/case.npz") as case:
        new = case["initial_position"]
    to_new = np.full(int(node_map.max()) + 1, -1)
    to_new[node_map[node_map >= 0]] = np.flatnonzero(node_map >= 0)
    record = json.loads((source_prepared / "valves/valves.json").read_text())
    staged = prepared / ".valves-reindexed"
    staged.mkdir()
    tree = cKDTree(new)
    report = {}
    for name in VALVE_NAMES:
        geometry = load_valve_geometry(source_prepared / f"valves/{name}.npz")
        old = geometry.reference_source_nodes_m

        def renumber(ids, old=old):
            ids = np.asarray(ids)
            result = np.where(ids < len(to_new), to_new[np.minimum(ids, len(to_new) - 1)], -1)
            lost = result < 0
            if lost.any():
                result[lost] = tree.query(old[ids[lost]])[1]
            return result, int(lost.sum())

        def remap(attachment, old=old):
            ids, lost = renumber(attachment.source_node_ids)
            shift = np.linalg.norm(new[ids] - old[attachment.source_node_ids], axis=-1).max()
            return dataclasses.replace(attachment, source_node_ids=ids), float(shift), lost

        annulus, shift1, lost1 = remap(geometry.annulus)
        roots, shift2, lost2 = (None, 0.0, 0) if geometry.roots is None else remap(geometry.roots)
        provenance = dict(geometry.provenance)
        with np.load(source_prepared / f"valves/{name}.npz", allow_pickle=False) as saved:
            provenance["root_continuity_source_fingerprint"] = json.loads(str(saved["metadata"]))[
                "fingerprint"
            ]
        root = provenance.get("aortic_root")
        if isinstance(root, dict) and "annulus_ring_source_node_ids" in root:
            provenance["aortic_root"] = {
                **root,
                "annulus_ring_source_node_ids": renumber(root["annulus_ring_source_node_ids"])[
                    0
                ].tolist(),
            }
        provenance["hand_mesh_reindex"] = (
            "re-indexed to the hand-edited mesh; lost attachment nodes take the nearest new node"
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
        report[name] = {
            "attachment_shift_mm": round(max(shift1, shift2) * 1e3, 3),
            "lost_nodes": lost1 + lost2,
        }
    meta = prepare_valve_system(
        load_case(prepared / "mechanics", device="cpu"),
        prepared / "valves",
        supplied={name: staged / f"{name}.npz" for name in VALVE_NAMES},
        options=PassiveValveOptions(**record["mechanical_options"]),
    )
    shutil.rmtree(staged)
    for key in set(record) - set(meta):
        meta[key] = record[key]
    (prepared / "valves/valves.json").write_text(json.dumps(meta, indent=1))
    for extra in sorted((source_prepared / "valves").iterdir()):
        target = prepared / "valves" / extra.name
        if extra.is_dir() and not target.exists():
            shutil.copytree(extra, target)
    return report


def prepare_hand_mesh_root9(base, output, mesh_file, ep_file, *, workers=6, log=print):
    """``output``: ``base`` with the hand-edited mesh, EP following it."""
    import meshio

    from cardioforger.core import la_apposition as la
    from cardioforger.core import root_continuity as rc
    from cardioforger.core import root_continuity_prepare as rp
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
    from cardioforger.valves.right_valve_templates import DISK_SURFACES, disk_rim

    base, output = Path(base).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Use a fresh output directory: {output}")
    record = read_main_manifest(base)
    source = rc.read_tetgen(base)
    mesh, report = load_mesh(mesh_file)
    node_map = mesh["node_map"]
    kept = mesh["cell_map"] >= 0
    if not np.array_equal(
        node_map[mesh["cells"][kept]], np.asarray(source["cells"])[mesh["cell_map"][kept]]
    ):
        raise ValueError("The frozen hand mesh was not edited on this base")
    drop_tuples, moves = load_ep_edits(ep_file)
    stage = output.with_name(f".{output.name}.preparing")
    if stage.exists():
        shutil.rmtree(stage)
    skip = {f"prepared/{name}" for name in la.REGENERATED_PREPARED}

    def ignore(folder, names):
        relative = Path(folder).relative_to(base)
        return [
            name
            for name in names
            if (relative / name).as_posix() in skip
            or ((Path(folder) / name).is_symlink() and relative == Path("."))
        ]

    log("Copying the base")
    shutil.copytree(base, stage, ignore=ignore, symlinks=True)
    target, prepared = stage / "source/JPhys", stage / "prepared"
    log("TetGen files of the frozen mesh")
    rc.write_tetgen(target / "tetgen", mesh, base / "source/JPhys/tetgen")
    log("EP follows the mesh")
    fine = meshio.read(base / "source/JPhys/geoFiles/EP.vtu")
    fine_cells = fine.get_cells_type("tetra")
    field = {k: v["tetra"] for k, v in fine.cell_data_dict.items()}
    with np.load(base / "prepared/mapping/mapping.npz") as saved:
        mapping = {k: saved[k] for k in ("reverse_elements", "reverse_points", "reverse_weights")}
    stimulus_path = base / "source/JPhys/stimFiles/stimulation.acnd"
    stimulus_lines = stimulus_path.read_text().splitlines()
    drop = _cells_of_tuples(fine_cells, drop_tuples)
    extra = {} if moves is None else {"final_node_moves": moves}
    if curtain := report.get("curtain_rule", {}).get("cells"):
        extra["drop_nodes_in_cells"] = curtain
    ep = rp.remodel_ep(
        {"points": fine.points, "cells": fine_cells, "cell_data": field},
        read_petsc_vector(base / "source/JPhys/geoFiles/heart.vec").astype(np.int64),
        mapping,
        source["states"]["original"],
        source["cells"],
        source["labels"],
        {"mesh": mesh, "node_root5": node_map, "cell_root5": mesh["cell_map"]},
        read_conductivity(base / "source/JPhys/materialFiles/materialIntra.def"),
        read_petsc_matrix(base / "source/JPhys/geoFiles/heart.mat"),
        read_petsc_matrix(base / "source/JPhys/geoFiles/heart.mass.mat"),
        np.loadtxt(stimulus_path, usecols=range(5), ndmin=2),
        drop_inverted=True,
        drop_cells=drop,
        keep_inside_final_myocardium=True,
        min_volume_ratio=MIN_VOLUME_RATIO,
        **extra,
    )
    report["electrical"] = ep["report"]
    log(ep["report"])
    meshio.write(
        target / "geoFiles/EP.vtu",
        meshio.Mesh(
            ep["points"].astype(fine.points.dtype),
            [("tetra", ep["cells"].astype(fine_cells.dtype))],
            cell_data={
                k: [np.asarray(v).astype(field[k].dtype)] for k, v in ep["cell_data"].items()
            },
        ),
        binary=True,
    )
    write_petsc_matrix(target / "geoFiles/heart.mat", ep["stiffness"])
    write_petsc_matrix(target / "geoFiles/heart.mass.mat", ep["mass"])
    write_petsc_vector(target / "geoFiles/heart.vec", ep["nodal_labels"].astype(np.float64))
    (target / "stimFiles/stimulation.acnd").write_text(
        "\n".join(
            " ".join([str(int(node)), *line.split()[1:]])
            for line, node in zip(stimulus_lines, ep["stimulation_nodes"], strict=True)
        )
        + "\n"
    )
    del fine, fine_cells, field
    log("Mechanics case")
    prepare_case(target / "settings/ultrasound_IV.xml", prepared / "mechanics")
    report["references"] = rp.match_references(
        prepared / "mechanics/case.npz",
        base / "prepared/mechanics/case.npz",
        mesh["cell_map"],
        node_map,
    )
    log("EP operators, feedback and mapping")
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
        reverse_tolerance=REVERSE_TOLERANCE,
        forward_policy="containing-tissue",
        forward_fill_nearest=True,
    )
    bad, collapse = _ep_collapse_rules(
        meshio.read(target / "geoFiles/EP.vtu"), prepared / "mapping/mapping.npz", mesh
    )
    report["ep_collapse_gate"] = collapse
    report["ep_cells_dropped_frozen"] = int(drop.sum())
    report["ep_node_moves"] = 0 if moves is None else len(moves[0])
    log({"ep_collapse_gate": collapse, "would_drop": int(bad.sum())})
    if bad.any():
        raise RuntimeError(
            f"{int(bad.sum())} EP cells still collapse on the frozen hand mesh ({collapse}): "
            "the frozen removal list does not fit this mesh"
        )
    log("Coarse flow and valve records")
    flow = prepare_left_heart_boundaries_orifice_disks(prepared / "mechanics")
    save_coarse_flow_geometry(prepared / "coarse-flow.npz", flow)
    report["valves"] = _reindex_valves(base / "prepared", prepared, node_map)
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
    report["coarse_flow_fingerprint"] = flow.fingerprint()
    (stage / REPORT).write_text(json.dumps(report, indent=1, default=float) + "\n")
    shutil.copy2(base / MANIFEST, stage / f"source-{MANIFEST}")
    files = _files_sha256(stage)
    manifest = dict(record)
    manifest.update(
        source_data=portable_path(base),
        source_model=record["model"],
        source_manifest_sha256=file_sha256(base / MANIFEST),
        preparation_staging_directory=portable_path(stage),
        workers=workers,
        preparation_sha256=_preparation_hashes(),
        configs_sha256={name: file_sha256(CONFIGS / name) for name in CONFIG_NAMES},
        files_sha256=files,
        hand_mesh={
            "version": VERSION,
            "report": REPORT,
            "mesh_sha256": file_sha256(mesh_file),
            "ep_edits_sha256": file_sha256(ep_file),
            "aortic_roll_offset_deg": AORTIC_ROLL_OFFSET_DEG,
        },
    )
    valves = json.loads((prepared / "valves/valves.json").read_text())["valves"]
    continuity = {
        **manifest["root_continuity"],
        "case_sha256": files["prepared/mechanics/case.npz"],
        "aortic_definition_fingerprint": next(
            v["fingerprint"] for v in valves if v["name"] == "aortic"
        ),
        "ep_reverse_mapping_tolerance": {
            "value": REVERSE_TOLERANCE,
            "note": "explicit, as main-root8: the hand-edited rims and vein mouths keep it",
        },
    }
    with np.load(case_path) as case:
        cells, triangles, surfaces = case["cells"], case["triangles"], case["surface_ids"]
        labels = case["parameters"][:, 10].astype(int)
    sets = dict(continuity["ring_node_sets"])
    for name, entry in sets.items():
        if isinstance(entry, dict) and "rim_node_ids" in entry:
            sets[name] = {
                **entry,
                "rim_node_ids": disk_rim(triangles, surfaces, DISK_SURFACES[name]).tolist(),
                "ring_node_ids": np.unique(cells[labels == int(entry["material"])]).tolist(),
            }
    continuity["ring_node_sets"] = sets
    manifest["root_continuity"] = continuity
    (stage / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n")
    stage.rename(output)
    return report


def finish_identity(data):
    """Last step of the canonical build: the model and anatomy carry ``+hand-mesh-v1``."""
    path = Path(data) / "main-prepared.json"
    manifest = json.loads(path.read_text())
    if str(manifest["anatomy"]).endswith(SUFFIX):
        return
    manifest["model"] += SUFFIX
    manifest["anatomy"] += SUFFIX
    path.write_text(json.dumps(manifest, indent=2) + "\n")


def prepare_hand_mesh(base, output, work, mesh_file, ep_file, *, workers=6, log=print):
    """``base`` -> ``work``/root9, root10 -> ``output`` (fresh)."""
    from cardioforger.core.ep_canonical import prepare_ep_canonical
    from cardioforger.core.fibre_code import prepare_fibre_code

    start = time.perf_counter()
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    root9, root10 = work / "hand-root9", work / "hand-root10"
    if not root9.exists():
        prepare_hand_mesh_root9(base, root9, mesh_file, ep_file, workers=workers, log=log)
    if not root10.exists():
        prepare_fibre_code(root9, root10, log=log)
    prepare_ep_canonical(root10, output, workers=workers, log=log)
    finish_identity(output)
    log({"hand_mesh_wall_s": round(time.perf_counter() - start, 1)})


def prepare_ring_valves(data, *, aortic_roll_offset_deg=AORTIC_ROLL_OFFSET_DEG):
    """The four ring-fit shells; the AV shell at its recorded roll (see the module constants)."""
    from cardioforger.core.right_valves_prepare import prepare_right_valves
    from cardioforger.valves.right_valve_templates import ROUNDED_ROLL_DEG

    return prepare_right_valves(
        data, left=True, aortic_roll_deg=ROUNDED_ROLL_DEG["aortic"] + aortic_roll_offset_deg
    )


def working_aortic_roll_offset(case, *, step_deg=0.5):
    """The smallest offset from the recorded one at which the mesher accepts this ``case``'s AV
    shell, searched up to ``AORTIC_ROLL_SEARCH_DEG`` further; the same rule as the recorded one."""
    from cardioforger.valves.right_valve_templates import (
        ROUNDED_ROLL_DEG,
        build_rounded_shell,
    )

    failure = None
    for extra in np.arange(0.0, AORTIC_ROLL_SEARCH_DEG + step_deg / 2, step_deg):
        offset = AORTIC_ROLL_OFFSET_DEG + float(extra)
        try:
            build_rounded_shell(case, "aortic", roll_deg=ROUNDED_ROLL_DEG["aortic"] + offset)
        except ValueError as error:
            failure = error
        else:
            return offset
    raise ValueError(f"No aortic roll within the search accepts this mesh: {failure}")
