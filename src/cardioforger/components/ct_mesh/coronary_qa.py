"""Coronary QA gate of the delivered trees of one heart, and the seed-order selection that uses it.

* opening clearance: for every measured opening (stub end ring, two venous bores) the clearance of
  the delivered venous centerline plus its radius inside the straight opening capsule, at least
  ``MIN_CLEARANCE_MM`` (+0.05 mm; the value the chain's own opening fit is held to);
* bend: the largest curvature x radius over the stub window, the sinus root ring and the bore windows
  of the chain's evaluation, at most ``MAX_BEND`` (0.5, the seating limit);
* centerline in tissue: every centerline edge of both delivered trees is clipped exactly against the
  native tetrahedra; a segment inside tissue that does not lie in an opening capsule counts, and the
  count must be zero;
* cycles: the delivered graphs have no independent cycle;
* takeoffs: the straight takeoff of each arterial tree, from the lumen section of the aortic root to
  where the tree leaves the exposed root wall, has every sample in the lumen or the root wall
  (label 40) and starts in the lumen, the condition the imaging conversion
  (``coronary_convert.convert``, "The left takeoff leaves the lumen and wall") refuses a heart for
  after the whole build and a beat; it calls the converter's own ``takeoff_geometry`` on the heart
  mesh alone (no fat yet: the exposed wall and the epicardial clearance are those of the heart);
* ostial passage: per arterial tree the centerline length inside the native heart beyond the ostial
  opening (``coronary_ostial.ostial_report`` of the lifted tree), at most ``OSTIAL_NATIVE_LIMIT_MM``
  (2.0 mm; warning between 0 and 2.0 mm, recorded); a tree whose passage is not evaluated does not
  pass;
* the chain's own gates (``gate_*`` of its evaluation) all true.
"""

from __future__ import annotations

import json
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from cardioforger.core.hashing import file_sha256

from . import coronary_atlas as atlas_module
from . import coronary_chain, coronary_vein_match
from . import coronary_graph as G
from . import coronary_terminal as T

MIN_CLEARANCE_MM = 0.05
MAX_BEND = 0.5
SEED_ORDER = (7, 2, 4)
DERIVED_SEEDS = None
"""Seeds tried when the order is derived from the heart (``derived_seed_order``): None = one seed of
every donor of the atlas (the heart's own donor excepted), the tries stopping at the first pass."""
SEED_SCAN = 400
NATIVE_REFUSE_DEPTH_MM = 0.3
"""Depth inside the native parts (mm) beyond which ``native_clearance`` refuses a tree: the
clearing's own margin, a deficit that the fit's clearing has not been seen to remove (case 823 seed
7 -1.21 mm, 823 old seed 4 -0.69 mm). A tree inside by less than this is only a warning in the record
(case 395 seed 7, -0.20 mm, and case 464 seed 4, -0.14 mm: the first passed its real screen)."""
OSTIAL_NATIVE_LIMIT_MM = 2.0
"""Centreline length inside native tissue beyond the ostium above which a delivered tree is refused
(``ostial_passage_criterion``); between 0 and this value the tree passes with a warning. Chosen on
the 16 trees with an imaging verdict: 0 mm on
every tree the fit accepted, 3.5 to 14 mm on five of the nine it refused."""


class CoronaryQaError(RuntimeError):
    """No seed produced trees that pass the QA gate. ``gate`` names it (``coronary_qa``), ``numbers``
    has every seed's outcome with the failed criteria (the takeoff numbers among them)."""

    gate = "coronary_qa"

    def __init__(self, message, numbers=None):
        super().__init__(message)
        self.numbers = numbers


def derived_seed_order(heart_sha256, atlas, count=DERIVED_SEEDS, *, own_case=None):
    """One seed of every donor of the atlas (``count`` None) or of ``count`` distinct donors, in an
    order derived from the heart's sha256: the donors are permuted by a generator seeded with the
    hash, so that the first donor of a cohort spreads evenly over the donors of the atlas, and each
    donor is represented by its lowest seed. The
    donor that is the heart's own case (``own_case``) is skipped, as ``generate_fixed_seeds``
    refuses a target that is a donor. Returns ``[(seed, donor), ...]``."""
    by_donor = {}
    for seed in range(1, SEED_SCAN):
        by_donor.setdefault(atlas_module.donor_of_seed(atlas, seed), seed)
    donors = sorted(by_donor)
    order = np.random.default_rng(int(heart_sha256[:16], 16)).permutation(len(donors))
    ranked = [donors[i] for i in order if own_case is None or donors[i] != int(own_case)]
    return [(by_donor[donor], donor) for donor in ranked[:count]]


def _why(outcome):
    """One seed's reason for failing, with the numbers of a failed takeoff."""
    if outcome.get("refused"):
        return outcome["refused"]
    failed = [k for k, v in outcome.get("qa", {}).get("criteria", {}).items() if not v["pass"]]
    notes = []
    takeoffs = outcome.get("qa", {}).get("criteria", {}).get("takeoffs", {})
    for side, row in takeoffs.get("sides", {}).items():
        if not row["pass"]:
            check = row["check"]
            notes.append(
                f"{side} takeoff {check['outside_samples']} samples ({check['outside_mm']:.2f} mm) "
                f"in neither lumen nor wall"
                + ("" if check["start_in_lumen"] else ", not starting in the lumen")
            )
    if takeoffs.get("refused"):
        notes.append(f"takeoff refused: {takeoffs['refused']}")
    lift = outcome.get("qa", {}).get("criteria", {}).get("lift_outcome", {})
    if lift.get("evaluated") and not lift["pass"]:
        notes.append(
            f"lift {lift['status']}: {lift['worst_segment']} {lift['worst_clearance_mm']:.2f} mm "
            f"from the myocardium, {len(lift['failing_segments'])} segment(s) failing"
        )
    native = outcome.get("qa", {}).get("criteria", {}).get("native_clearance", {})
    if native.get("ostial_segment_never_exits"):
        notes.append(f"native clearance: {native['ostial_segment_never_exits']}")
    if native.get("evaluated") and native.get("cleared_screen_verified") is False:
        notes.append(
            "native clearance: the screen after the clearing at rest is not verified "
            f"({native['after_rest_clearing_report_only']['why']})"
        )
    if native.get("evaluated") and not native["pass"]:
        for tree, row in native["trees"].items():
            if row.get("verdict", "refuse") == "refuse" and row["samples_inside"]:
                notes.append(
                    f"native clearance {tree} {row['samples_inside']} samples "
                    f"({row['length_inside_mm']:.1f} mm) inside native parts, "
                    f"{row['min_clearance_mm']:.2f} mm"
                )
    passage = outcome.get("qa", {}).get("criteria", {}).get("ostial_passage", {})
    if passage.get("evaluated") and not passage["pass"]:
        notes.append(
            "ostial passage "
            + ", ".join(
                f"{k} {passage['trees'][k]['inside_native_mm']:.1f} mm inside native tissue"
                for k in passage["refused_trees"]
            )
        )
    return "qa fail: " + ", ".join(failed) + (f" ({'; '.join(notes)})" if notes else "")


def _graph(path):
    with np.load(path) as data:
        return G.Graph(data["points"], data["radius"], data["edges"])


def _leaves(g):
    return np.flatnonzero(np.bincount(g.edges.ravel(), minlength=len(g.points)) == 1)


def terminal_gap(g, op, overrides):
    """Clearance of the delivered venous graph in the straight opening capsule of ``op``: the
    opening's inscribed radius less the largest transverse offset plus vessel radius."""
    prm = T.TerminalRuleParameters(**overrides)
    entry, _, axis, length = T._frame(op)
    end = T.opening_end(g, op, prm)
    radius = g.radius[end]
    path, arc = T._chain_from_end(g, end, length + 2 * radius + 2, through_branches=True)
    if length == 0:
        offset = np.linalg.norm(g.points[end] - entry)
        return float(op["r_in"] - radius - offset)
    x = g.points[path] - entry
    along = x @ axis
    crossing = np.flatnonzero(along >= length)
    if not (np.all(np.diff(along[arc <= length]) > 0) and len(crossing) and crossing[0] > 0):
        return float("-inf")
    j = crossing[0]
    w = (length - along[j - 1]) / (along[j] - along[j - 1])
    tip = (1 - w) * x[j - 1] + w * x[j]
    tip_radius = (1 - w) * g.radius[path[j - 1]] + w * g.radius[path[j]]
    p = np.vstack([x[:j], tip])
    r = np.r_[g.radius[path[:j]], tip_radius]
    perpendicular = np.linalg.norm(p - (p @ axis)[:, None] * axis, axis=1)
    return float(op["r_in"] - np.max(perpendicular + r))


def _tissue_locator(heart):
    import pyvista as pv
    from vtkmodules.vtkCommonDataModel import vtkStaticCellLocator

    with np.load(heart, allow_pickle=True) as mesh:
        xyz, indices = mesh["nodes"] * 1000, mesh["cells"]
    grid = pv.UnstructuredGrid(
        np.c_[np.full(len(indices), 4), indices].ravel(),
        np.full(len(indices), pv.CellType.TETRA, np.uint8),
        xyz,
    )
    locator = vtkStaticCellLocator()
    locator.SetDataSet(grid)
    locator.BuildLocator()
    return locator, xyz[indices]


def centreline_tissue_segments(fitted, anatomy, ops):
    """Centerline pieces of ``fitted`` inside native tetrahedra (exact barycentric clipping of
    every edge); each lists the opening capsules it lies in (a registered entry has one)."""
    from vtkmodules.vtkCommonCore import vtkIdList

    locator, tetra = anatomy
    candidates = vtkIdList()
    rows = []
    for edge, (start, finish) in enumerate(fitted.points[fitted.edges]):
        bounds = np.c_[
            np.nextafter(np.minimum(start, finish), -np.inf),
            np.nextafter(np.maximum(start, finish), np.inf),
        ].ravel()
        candidates.Reset()
        locator.FindCellsWithinBounds(bounds, candidates)
        nearby = np.array([candidates.GetId(i) for i in range(candidates.GetNumberOfIds())], int)
        if not len(nearby):
            continue
        tets = tetra[nearby]
        a = (tets[:, 1:] - tets[:, :1]).transpose(0, 2, 1)
        rhs = np.stack([start - tets[:, 0], finish - tets[:, 0]], axis=-1)
        bary = np.linalg.solve(a, rhs)
        w = np.concatenate([1 - bary.sum(axis=1, keepdims=True), bary], axis=1)
        left, right = w[..., 0], w[..., 1]
        gradient = right - left
        bound = np.divide(1e-8 - left, gradient, out=np.zeros_like(left), where=gradient != 0)
        enter = np.maximum(np.where(gradient > 0, bound, -np.inf).max(axis=1), 0)
        leave = np.minimum(np.where(gradient < 0, bound, np.inf).min(axis=1), 1)
        covered = ((gradient != 0) | (left > 1e-8)).all(axis=1) & (leave - enter > 1e-10)
        for k in np.flatnonzero(covered):
            phase = (enter[k] + leave[k]) * 0.5
            point = start + phase * (finish - start)
            ends = fitted.radius[fitted.edges[edge]]
            radius = (1 - phase) * ends[0] + phase * ends[1]
            entries = []
            for op in ops:
                c, _, direction, length = T._frame(op)
                p = point - c
                axial = float(p @ direction)
                transverse = float(np.linalg.norm(p - axial * direction))
                if -radius <= axial <= length + radius and transverse <= op["r_in"]:
                    entries.append(op["kind"])
            rows.append(
                {
                    "edge": edge,
                    "advance_mm": float(np.linalg.norm(finish - start) * (leave[k] - enter[k])),
                    "registered_openings": entries,
                }
            )
    return rows


_HEART_PARTS = {}  # content key -> (parts, scene) of the last heart prepared in this process
HEART_PARTS_KEPT = 1


def _heart_parts(heart, nodes):
    """``(parts, scene)`` of a heart mesh: the mesh parts and the coronary scene of the converter
    (the template ostia and the epicardial surface, about 4 s). They depend on the heart alone, so
    they are made once per heart in this process and every ``_prepare`` of an equal heart (the
    pre-chain screen and the delivered-tree QA of every seed) shares them; the key is the content
    of the arrays the two are built from."""
    import hashlib

    import torch

    from cardioforger.imaging.parts import MeshParts
    from cardioforger.imaging.scene import coronaries

    digest = hashlib.sha256()
    for key in ("nodes", "triangles", "surface_ids", "cells", "labels"):
        array = np.ascontiguousarray(nodes if key == "nodes" else heart[key])
        digest.update(f"{key}{array.dtype}{array.shape}".encode())
        digest.update(array.data)
    key = digest.hexdigest()
    if key in _HEART_PARTS:
        _HEART_PARTS[key] = _HEART_PARTS.pop(key)  # most recently used last
        return _HEART_PARTS[key]
    triangles, ids = heart["triangles"], heart["surface_ids"]
    surfaces = {int(k): triangles[ids == k] for k in np.unique(ids)}
    parts = MeshParts.from_arrays(
        heart["cells"], heart["labels"], surfaces, len(nodes), "coronary-qa", {}, "cpu",
        reference_positions=nodes,
    )  # fmt: skip
    scene = coronaries.build_coronaries(
        parts, torch.as_tensor(nodes), coronaries.load_coronary_spec()
    )
    _HEART_PARTS[key] = parts, scene
    while len(_HEART_PARTS) > HEART_PARTS_KEPT:
        del _HEART_PARTS[next(iter(_HEART_PARTS))]
    return parts, scene


def _prepare(heart, arterial_graph):
    """The heart mesh as parts, the coronary scene of the converter and the graph in metres: what
    the takeoff and the lift criteria share (the parts and the scene are those of the heart,
    ``_heart_parts``)."""
    from types import SimpleNamespace

    from cardioforger.anatomy import coronary_convert as converter

    if isinstance(heart, (str, Path)):
        with np.load(heart, allow_pickle=True) as saved:
            heart = {key: saved[key] for key in saved.files}
    nodes = np.asarray(heart["nodes"], np.float64)
    parts, scene = _heart_parts(heart, nodes)
    graph = _graph(arterial_graph)
    scale = converter.VIEWER_UNIT_M
    return SimpleNamespace(
        heart=heart,
        nodes=nodes,
        parts=parts,
        scene=scene,
        points=graph.points * scale,
        radius=graph.radius * scale,
        edges=graph.edges,
    )


def _takeoffs(prepared):
    """``(exits, levels, takeoffs)`` of ``takeoff_geometry`` (not refusing) or the converter's
    refusal by name."""
    from cardioforger.anatomy import coronary_convert as converter

    try:
        return converter.takeoff_geometry(
            prepared.parts, prepared.nodes, prepared.scene, prepared.points, prepared.radius,
            prepared.edges, refuse=False,
        ), None  # fmt: skip
    except ValueError as error:
        return None, str(error)


def _takeoff_record(prepared, result):
    from cardioforger.anatomy import coronary_convert as converter

    result, refused = result
    if refused:
        return {"pass": False, "refused": refused, "sides": {}}
    sides = {
        side: {
            "check": row["check"],
            "pass": bool(converter.takeoff_passes(row)),
            "level_m": row["level_m"],
            "exit_choice": row["exit_choice"],
            "exit_m": row["exit_m"],
        }
        for side, row in result[2].items()
    }
    return {"pass": all(v["pass"] for v in sides.values()), "sides": sides}


def takeoff_record(heart, arterial_graph):
    """The takeoff checks of one arterial graph (``arterial-graph.npz``, viewer units) on the heart
    mesh (``heart.npz``/``mesh.npz`` path or arrays), by the converter's own function
    (``coronary_convert.takeoff_geometry``, not refusing): per side the ``takeoff_check`` numbers,
    ``pass``; a graph or root the converter refuses by name (no exposed wall face within reach, not
    two trees) is a failure with the message. No fat is needed: only the root wall, the lumen and
    the epicardial clearance of the heart."""
    prepared = _prepare(heart, arterial_graph)
    return _takeoff_record(prepared, _takeoffs(prepared))


_GPU_SCREEN = {}  # content key -> GpuScreen of the last heart screened in this process
GPU_SCREENS_KEPT = 1


def screen_device():
    """The device of the lift's epicardial distance and the geometry screen: the current CUDA
    device when one is available (the exhaustive FP64 CUDA ports of ``vascular_audit_gpu``), else
    ``cpu`` (the KD-tree reference operators of ``vascular_audit``). Both give the same verdicts and
    the same delivered trees; the device belongs in the stage record, never in an identity."""
    import torch

    if torch.cuda.is_available():
        return f"cuda:{torch.cuda.current_device()} ({torch.cuda.get_device_name()})"
    return "cpu"


def _screens(context):
    """``(surface, audit)`` for a template ``context``: ``surface.query(points,
    feature_normals=True)`` as the lift reads it and ``audit(network)`` the geometry screen, on the
    device ``screen_device`` names. The CUDA structures of a heart are built once per process
    (``GPU_SCREENS_KEPT`` hearts, by the content of the arrays they are built from) and shared by
    the lifts, the local repairs and the native-clearance screens of every seed."""
    import hashlib

    import torch

    from cardioforger.anatomy.vascular_audit import audit_network, heart_screen

    if not torch.cuda.is_available():
        return heart_screen(context).surface, lambda network: audit_network(network, context)
    from cardioforger.anatomy.vascular_audit_gpu import GpuScreen, audit_network_gpu

    digest = hashlib.sha256()
    for name in sorted(context):
        array = np.ascontiguousarray(context[name])
        digest.update(f"{name}{array.dtype}{array.shape}".encode())
        digest.update(array.data)
    key = digest.hexdigest()
    if key in _GPU_SCREEN:
        _GPU_SCREEN[key] = _GPU_SCREEN.pop(key)  # most recently used last
    else:
        _GPU_SCREEN[key] = GpuScreen(context, torch.device("cuda", torch.cuda.current_device()))
        while len(_GPU_SCREEN) > GPU_SCREENS_KEPT:
            del _GPU_SCREEN[next(iter(_GPU_SCREEN))]
    screen = _GPU_SCREEN[key]
    return screen.surface, lambda network: audit_network_gpu(network, context, screen)


def lift_outcome(prepared, result, *, template_file=None, capture=None, state=None):
    """Whether the pericardial composition's coronary lift clears this tree (the fit's screen).

    The fit places the heart at scale 1.0 (``anatomy.merged.HEART_SCALE``; builds before 6 December
    2026 were screened at 0.90, ``cohort_chain_report.recorded_build_scale``) and lifts
    the converted tree into the fat bed, repairs it and screens it; a tree in a recess too narrow
    for its tube is pushed through the far wall and the fit refuses the heart (case 464, after the
    whole build and a beat). This runs the fit's own functions on the heart mesh alone: the
    converter's template, saved and loaded as the fit does,
    ``pericardium_v2_prepare.lift_and_screen`` (lift, repair, screen, local repair) with the
    epicardial distance and the screen (``audit_network``) of ``_screens``: CUDA when a card is
    available, else the CPU reference operators, the same verdicts. Returns the
    record: ``pass``, the screen's status, the worst clearance and its segment, the samples inside
    the myocardium and the seconds. ``state`` (a dict) receives what ``native_clearance`` continues
    from: the lifted network, the lift record, the takeoffs, the placed heart's parts and nodes."""
    import tempfile
    import time

    from cardioforger.anatomy import coronary_convert as converter
    from cardioforger.anatomy import pericardium_v2_prepare as P
    from cardioforger.anatomy.merged import HEART_SCALE

    started = time.time()
    exits_levels_takeoffs, refused = result
    if refused or not all(
        converter.takeoff_passes(row) for row in exits_levels_takeoffs[2].values()
    ):
        return {"pass": False, "evaluated": False, "why": "the takeoff criterion fails first"}
    exits, levels, _ = exits_levels_takeoffs
    heart, nodes, parts = prepared.heart, prepared.nodes, prepared.parts
    ostia = prepared.scene.summary["ostia_m"]
    template_file = None if template_file is None else Path(template_file)
    points, radius, edges = converter.extend_to_exits(
        prepared.points, prepared.radius, prepared.edges, exits
    )
    network, _ = converter.build_template(
        points, radius, edges, ostia["left_ostium"], ostia["right_ostium"], levels
    )
    cells, labels = parts.cells.cpu().numpy(), parts.labels.cpu().numpy()
    context = {
        "positions_m": nodes,
        "epicardial_triangles": prepared.scene.pericardium.surface.triangles.cpu().numpy(),
        "myocardium_cells": cells[np.isin(labels, (30, 31, 32, 33))],
    }
    for name, tri in parts.cavity_triangles.items():
        context[f"cavity_{name}"] = tri.cpu().numpy()
    scale = HEART_SCALE
    chambers = np.unique(heart["triangles"][np.isin(heart["surface_ids"], (130, 131, 132, 133))])
    centre = nodes[chambers].mean(0)
    with tempfile.TemporaryDirectory(prefix="lift-outcome-") as folder:
        network.save(Path(folder) / "template", context=context)  # as the fit reads it
        template = P.coronary_template(template_file or Path(folder) / "template" / "vascular.json")
    return lift_on_template(
        prepared, template, scale, centre, state=state, capture=capture, started=started
    )


def lift_on_template(prepared, template, scale, centre, *, state=None, capture=None, started=None):
    """The fit's lift and screen of a scaled coronary template on the heart of ``prepared`` (its
    ``nodes`` are the frame the lift runs in: the CT start frame for the build's check, the prepared
    case's unloaded reference for ``lift_preflight``), at the heart scale ``scale`` about
    ``centre``, with the epicardial distance and screen of ``_screens``. Returns the ``lift_outcome``
    record."""
    import time

    import torch

    from cardioforger.anatomy import coronary_v2 as C
    from cardioforger.anatomy import pericardium_v2 as V
    from cardioforger.anatomy import pericardium_v2_prepare as P
    from cardioforger.anatomy.vascular_audit import first_near_minimum
    from cardioforger.imaging.parts import MeshParts
    from cardioforger.imaging.scene.epicardium import (
        epicardial_surface,
        groove_indicators,
    )

    started = time.time() if started is None else started
    surface_distance, audit = _screens(template.context)
    heart, nodes = prepared.heart, prepared.nodes
    placed = centre + scale * (nodes - centre)
    reference = torch.as_tensor(placed)
    surfaces = {
        int(k): heart["triangles"][heart["surface_ids"] == k]
        for k in np.unique(heart["surface_ids"])
    }
    placed_parts = MeshParts.from_arrays(
        heart["cells"], heart["labels"], surfaces, len(nodes), "coronary-qa", {}, "cpu",
        reference_positions=placed,
    )  # fmt: skip
    recipe = V.load_recipe()
    surface = epicardial_surface(placed_parts, reference)
    grooves = groove_indicators(placed_parts, surface, reference)
    _, _, extra, _ = V.vertex_thickness_mm(placed_parts, surface, grooves, reference, recipe)
    lv_weight = (
        ((extra["side"] == 0).double() * (1 - torch.maximum(extra["av"], extra["iv"])))
        .cpu()
        .numpy()
    )

    lifted, lift, verdict, *_rest = P.lift_and_screen(
        template,
        placed_parts,
        placed,
        C.Context(reference[surface.vertex_ids].cpu().numpy(), lv_weight),
        recipe,
        surface_distance,
        audit,
    )
    if capture is not None:  # for the report-only ostial measurement (``coronary_ostial``)
        capture.update(lifted=lifted, placed=placed)
    minima = verdict["wall_clearance_minima"]
    worst = first_near_minimum(minima, lambda k: minima[k]["clearance_m"])
    if state is not None:
        state.update(
            lifted=lifted,
            lift=lift,
            verdict=verdict,
            takeoffs=_rest[1],
            template=template,
            parts=placed_parts,
            placed=placed,
            reference=reference,
            recipe=recipe,
            surface=surface_distance,
            audit=audit,
            heart_scale=scale,
        )
    return {
        "pass": verdict["status"] == "verified_limited",
        "evaluated": True,
        "status": verdict["status"],
        "worst_clearance_mm": minima[worst]["clearance_m"] * 1e3,
        "worst_segment": worst,
        "samples_inside_myocardium": verdict["inside_native_myocardium_samples"],
        "failing_segments": sorted(k for k, v in minima.items() if v["clearance_m"] < -1e-6),
        "local_repair_steps": len(lift.get("local_screened_clearance_repair", [])),
        "heart_scale": scale,
        "fallback": lift.get("fallback"),
        "calibre_adaptation": lift.get("calibre_adaptation"),
        "screen": "audit_network and the epicardial surface distance of the fit, on the device of the stage record",
        "seconds": time.time() - started,
    }


def native_clearance(prepared, result, state):
    """Whether the lifted tree lies clear of every native part at rest (the build-time filter).

    ``lift_outcome`` tests the epicardial surface, the myocardium cells and the cavities at one
    frame; the fit then keeps the centerline 0.3 mm clear of the union of every native part (the
    aortic root and ascending wall of label 40, the root lumen, the leaflets, valve blocks,
    cavities and myocardium) and reports per tree with ``coronary_v2.tree_checks`` what lies
    inside beyond the ostial opening. A tree squeezed in a cleft between the root wall and a
    neighbor passes the first and fails the second (case 823, seed 7: the lift passed at
    +0.0013 mm; the fit's clearing left 1.4 to 1.5 mm of deficit, the left main/LAD 18 samples
    inside the root wall and the right ventricular lumen, and the imaging readback refused).

    The gate is the form the calibration selected: the lifted tree at the rest frame of the heart
    at the fit's similarity scale, BEFORE any clearing, measured with the fit's own stage
    (``pericardium_v2_prepare.clear_and_attach`` with ``clear=False``: the native raster, the
    ostial connectors and ``tree_checks``) on the CPU, about 15 s. Two levels per tree: ``refuse``
    when a sample lies inside a native part beyond the ostial opening (the course to the first exit
    from the root at the source frame, plus 3 mm) by more than ``NATIVE_REFUSE_DEPTH_MM`` (0.3 mm,
    the clearing's own margin), ``warn`` when samples lie inside by less (recorded, nothing is
    skipped: the clearing removes such deficits, as in case 395 seed 7 at -0.20 mm whose real screen
    passed), ``clear`` otherwise. The seed fails on any ``refuse``. Recorded per tree: samples and
    length inside, least clearance, the opening length, the part ids and the path positions of the
    samples. Report only, next to it (``after_rest_clearing_report_only``): the fit's clearing at
    the rest frame (``clear_native``) and the same checks after it, with its iterations and final
    deficit.

    What the calibration of 5 December shows (``validation/ct-coronary-native-clearance``):
    with the lift criterion this filter caught every refusal larger than 0.3 mm of the real fit
    (823 seed 7 -1.37 mm, 626 seed 7 -1.27 mm, 464 seeds 7 and 2) and refuses none of the seven passing
    trees (250, 375, 146, 879 seed 7, 395 seed 7 as a warning, 823 seeds 23 and the new seed 7); it
    names the other tree on two marginal cases (464 seed 4, 823 old seed 4), and it misses 823's new generator
    seed 7 (the GPU lift screen at the source frame, -0.13 mm) and the 375 refit (a centerline
    crossing). It reads ONE frame: the fit clears at the source frame and four frames of the beat,
    and clearing at rest alone hides the defect (it converges on 823 seed 7), so a pass is not a
    proof. The beat-frame screen after the first beat (``beat_screen``, the real fit with the
    candidate trees) remains the gate for imaging."""
    import time

    import torch

    from cardioforger.anatomy import coronary_v2 as C
    from cardioforger.anatomy import pericardium_v2_prepare as P
    from cardioforger.imaging.parts import part_ids

    started = time.time()
    if not state:
        return {"pass": False, "evaluated": False, "why": "the lift outcome fails first"}
    state["lifted"].metadata["geometry_screen"] = state["verdict"]  # as the fit records it
    frame = torch.as_tensor(state["placed"])
    arguments = (state["parts"], frame, frame, (), state["lifted"])
    options = {
        "device": "cpu",
        "refuse": False,
        "clearance_fields": P.native_clearance_fields(state["parts"], (frame,), "cpu"),
    }
    rest = (
        state["takeoffs"],
        C.SurfaceHeight(state["surface"]),
        state["audit"],
        state["recipe"],
    )
    names = {value: key for key, value in part_ids().items()}

    def per_tree(checks, detail):
        trees = {}
        for tree, row in checks.items():
            rows = [d for d in detail if d["tree"] == tree]
            parts = {}
            for d in rows:
                name = names.get(d["part_id"], "no part id")
                parts[name] = parts.get(name, 0) + 1
            samples = row["samples_inside_native_beyond_ostium"]
            deepest = row["min_clearance_beyond_ostium_mm"]
            trees[tree] = {
                "verdict": "clear"
                if not samples
                else ("refuse" if deepest < -NATIVE_REFUSE_DEPTH_MM else "warn"),
                "samples_inside": samples,
                "length_inside_mm": row["length_inside_native_beyond_ostium_mm"],
                "min_clearance_mm": row["min_clearance_beyond_ostium_mm"],
                "ostium_opening_length_mm": row["ostium_opening_length_mm"],
                "parts_of_the_samples": parts,
                "segments": sorted({d["segment"] for d in rows}),
                "path_mm_along_segment": [
                    min((d["arc_mm"] for d in rows), default=None),
                    max((d["arc_mm"] for d in rows), default=None),
                ],
            }
        return trees

    detail, lift = [], dict(state["lift"])
    try:
        *_, ostia, checks = P.clear_and_attach(
            *arguments, lift, *rest, clear=False, detail=detail, **options
        )
    except C.OstialEdgeNeverExits as error:  # no first exit, no opening: the tree fails by name
        return {
            "pass": False,
            "evaluated": True,
            "ostial_segment_never_exits": str(error),
            "trees": {},
            "form": "the ostial segment of a tree has no first exit from the native heart",
            "seconds": time.time() - started,
        }
    trees = per_tree(checks, detail)
    after_detail = []
    cleared_verified = True
    try:
        _cleared, verdict, *_layer, after = P.clear_and_attach(
            *arguments, lift, *rest, detail=after_detail, **options
        )
        after_report = {
            "trees": per_tree(after, after_detail),
            "cleared_screen_status": verdict["status"],
            "clearing_iterations": len(lift["clearing"]["worst_deficit_mm_by_iteration"]),
            "clearing_final_worst_deficit_mm": (
                lift["clearing"]["worst_deficit_mm_by_iteration"] or [None]
            )[-1],
        }
    except ValueError as error:
        # the clearing at rest left a geometry screen that is not verified_limited (the tree layer
        # refuses to be built on it): the tree fails by name, it neither crashes the QA nor passes
        cleared_verified = False
        after_report = {"evaluated": False, "why": f"{type(error).__name__}: {error}"}
    return {
        "pass": bool(cleared_verified and all(v["verdict"] != "refuse" for v in trees.values())),
        "cleared_screen_verified": cleared_verified,
        "evaluated": True,
        "form": "lifted tree at rest, no clearing, samples inside any native part beyond the "
        f"opening; refused deeper than {NATIVE_REFUSE_DEPTH_MM} mm, a warning above that",
        "warnings": {k: v for k, v in trees.items() if v["verdict"] == "warn"},
        "refuse_depth_mm": NATIVE_REFUSE_DEPTH_MM,
        "trees": trees,
        "after_rest_clearing_report_only": after_report,
        "frames": "rest frame only (the fit also clears at four frames of the beat)",
        "heart_scale": state["heart_scale"],
        "ostia": [e["segment"] for e in ostia],
        "screen": "native raster and chamfer clearance on the CPU; audit_network and the epicardial surface distance on the device of the stage record",
        "seconds": time.time() - started,
    }


def ostium_report(prepared, takeoff_result):
    """Report-only anatomy of the two coronary exits (not a gate; case 464 seed 4 took its left main
    off the root 22 mm above the annulus plane while every other heart does at 4 to 7 mm).

    Measured with ``coronary_sinuses.SinusFrame``, the one definition of the sinus sectors, azimuth
    and height fraction that the generator (``sinus-roots-v2``) uses: the aortic valve's own frame
    (``right_valve_templates.native_frame``), the rounded root's commissures and cusp nadirs on the
    ring hinge, the cusps named by the heart's landmarks (right opposite the mitral disk,
    non-coronary toward the right atrium). Per side: the sector the exit lies in, its azimuth from
    the sector's center and from the nearest commissure (degrees), the height above that cusp's
    nadir (mm) and as a fraction of the rise from the nadir to the commissure top (the scaled
    design height, also the sinotubular junction), the height along the lumen axis above the
    annulus plane, and the angle around the axis and the distance between the two exits."""
    from cardioforger.anatomy import aortic_root

    from . import coronary_sinuses

    result, refused = takeoff_result
    if refused:
        return {"evaluated": False, "why": "the takeoff refused"}
    frame = coronary_sinuses.SinusFrame(prepared.heart)
    lumen = prepared.parts.native_arterial_lumens["aortic"]
    report = {
        "evaluated": True,
        "frame": "aortic valve frame, rounded root on the ring hinge, cusps named by landmarks",
        "valve": frame.record(),
        "sides": {},
    }
    exits = {}
    for side, row in result[2].items():
        point_mm = np.asarray(row["exit_m"], float) * 1e3
        where = frame.locate(point_mm)
        phi = float(frame.local(point_mm[None])[0][0])
        exits[side] = (phi, point_mm)
        final = atlas_module.ROOT_FINAL_HEIGHT if side == "left" else None  # the right holds none
        outside = atlas_module.exit_outside_window(where, side, final)
        report["sides"][side] = {
            **where,
            "exit_in_its_own_sector": where["sector"] == side,
            "exit_outside_the_generators_sinus_window": outside,
            "height_above_annulus_along_lumen_axis_mm": float(
                aortic_root.level_frame(prepared.nodes, lumen, row["exit_m"])["height_m"] * 1e3
            ),
        }
    if len(exits) == 2:
        (phi_l, q_l), (phi_r, q_r) = exits["left"], exits["right"]
        wrapped = (phi_l - phi_r + np.pi) % (2 * np.pi) - np.pi
        report["angle_between_exits_deg"] = float(abs(np.degrees(wrapped)))
        report["distance_between_exits_mm"] = float(np.linalg.norm(q_l - q_r))
    report["warnings"] = [
        f"the {side} exit lies outside the generator's sinus window (sector {row['sector']}, "
        f"azimuth {row['azimuth_from_centre_deg']:.0f} deg from the centre, height fraction "
        f"{row['height_fraction']:.3f}; window: sector {side}, within "
        f"{atlas_module.ROOT_FINAL_AZIMUTH_DEG:.0f} deg"
        + (
            f", height {atlas_module.ROOT_FINAL_HEIGHT[0]} to {atlas_module.ROOT_FINAL_HEIGHT[1]}"
            if side == "left"
            else ""
        )
        + ")"
        for side, row in report["sides"].items()
        if row["exit_outside_the_generators_sinus_window"]
    ]
    report["note"] = "report only, no gate"
    return report


def _ostial(prepared, capture):
    """``coronary_ostial.ostial_report`` of the lifted tree the lift criterion left in ``capture``."""
    from . import coronary_ostial

    if "lifted" not in capture:
        return {"evaluated": False, "why": "the lift criterion did not run"}
    return coronary_ostial.ostial_report(capture, prepared.heart)


def ostial_passage_criterion(report):
    """The criterion ``ostial_passage`` from ``coronary_ostial.ostial_report``: each tree's
    centerline length inside native tissue beyond its ostium at most ``OSTIAL_NATIVE_LIMIT_MM``;
    a report that was not evaluated does not pass (unknown is not a pass)."""
    if not report.get("evaluated"):
        return {"pass": False, "evaluated": False, "why": report.get("why", "not evaluated")}
    trees = {
        name: {
            "inside_native_mm": row["length_inside_native_beyond_ostium_mm"],
            "samples_inside": row["samples_inside_native_beyond_ostium"],
            "min_centreline_distance_mm": row["min_centreline_distance_beyond_ostium_mm"],
        }
        for name, row in report["trees"].items()
    }
    over = sorted(k for k, v in trees.items() if v["inside_native_mm"] > OSTIAL_NATIVE_LIMIT_MM)
    warn = sorted(
        k for k, v in trees.items() if 0 < v["inside_native_mm"] <= OSTIAL_NATIVE_LIMIT_MM
    )
    return {
        "pass": not over and bool(trees),
        "evaluated": True,
        "limit_mm": OSTIAL_NATIVE_LIMIT_MM,
        "trees": trees,
        "refused_trees": over,
        "warning_trees": warn,
    }


def _vein_end_match(tree_json, bores_json, cs_stub_json, config):
    """``coronary_vein_match.check`` with the chain configuration's edge length and sinus rule."""
    settings = json.loads(Path(config).read_text())
    return coronary_vein_match.check(
        tree_json,
        bores_json,
        cs_stub_json,
        settings.get("resample_max_edge_mm", 0.3),
        stub_refuses=settings.get("sinus_connection", "connect_required") == "connect_required",
    )


def _vein_end_match_record(tree_json, bores_json, cs_stub_json, config):
    """``_vein_end_match`` with an error recorded as unknown: ``evaluated`` False and ``ok`` None
    (never a pass), the reason under ``why``. The next tree measures it again."""
    record = _report_only(_vein_end_match, tree_json, bores_json, cs_stub_json, config)
    return record if coronary_vein_match.known(record) else {**record, "ok": None}


def _report_only(function, *args):
    """A measurement whose error is recorded as not evaluated instead of raised (a criterion built
    on it, ``ostial_passage_criterion``, then does not pass)."""
    try:
        return function(*args)
    except Exception as error:
        return {"evaluated": False, "why": f"{type(error).__name__}: {error}"}


def _named_report(ostia, prepared, takeoff_result):
    """``coronary_roots_report.named_criteria`` of the delivered arterial graph (report only)."""
    from . import coronary_roots_report

    if not ostia.get("evaluated"):
        return {"evaluated": False, "why": "the ostium report did not run"}
    exits = {  # metres to millimetres
        side: np.asarray(row["exit_m"], float) * 1e3 for side, row in takeoff_result[0][2].items()
    }
    graph = G.Graph(prepared.points * 1e3, prepared.radius * 1e3, prepared.edges)
    return {
        "evaluated": True,
        **coronary_roots_report.named_criteria(
            ostia, graph, exits, ostia["valve"]["annulus_radius_mm"]
        ),
    }


def qualify(chain_dir, heart, bores_json, cs_stub_json):
    """The criteria of the module docstring for the output directory of one ``coronary_chain`` run.
    Returns a record with each criterion and ``pass``."""
    chain_dir = Path(chain_dir)
    evaluation = json.loads((chain_dir / "trees" / "evaluation.json").read_text())
    ops, overrides = T.openings_for_heart(bores_json, cs_stub_json)
    venous = _graph(chain_dir / "trees" / "venous-graph.npz")
    sinus = evaluation["venous"].get("sinus_connection", {"status": "connected"})
    withheld = sinus.get("status") == "withheld"  # connect_or_trim delivered the trunk unconnected
    gaps, measured_ops = [], []
    for op, o in zip(ops, overrides, strict=True):
        if withheld and op["kind"] == "stub_end_ring":
            continue  # no trunk reaches this opening: nothing to measure, recorded as withheld
        gaps.append(terminal_gap(venous, op, o))
        measured_ops.append(op["kind"])
    # the measured opening fit exists only with fit_measured_venous_calibre; without it the
    # clearance still comes from the delivered graph and the bends from the terminal rule windows
    fit = evaluation["venous"].get("measured_opening_fit", {"bores": []})
    bends = [bore["max_curvature_x_radius"] for bore in fit["bores"]]
    root = evaluation["venous"].get("cs_root_ring_row_all_branches")
    if root:
        bends.append(root["max_curvature_x_radius"])
    bends += [
        r["window_max_curvature_x_radius"] for r in evaluation["venous"]["terminal_rule_trunk"]
    ]
    gates = {}
    for name, section in (("sinus_root", root or {}), ("opening_fit", fit)):
        gates.update({f"{name}.{k}": v for k, v in section.items() if k.startswith("gate_")})
    for i, bore in enumerate(fit["bores"]):
        gates.update({f"bore{i}.{k}": v for k, v in bore.items() if k.startswith("gate_")})
    for i, row in enumerate(evaluation["venous"]["terminal_rule_trunk"]):
        gates.update({f"trunk{i}.{k}": v for k, v in row.items() if k.startswith("gate_")})
    anatomy = _tissue_locator(heart)
    prepared = _prepare(heart, chain_dir / "trees" / "arterial-graph.npz")
    takeoff_result = _takeoffs(prepared)
    capture = {}
    graphs = {}
    for kind in ("arterial", "venous"):
        g = _graph(chain_dir / "trees" / f"{kind}-graph.npz")
        components = int(G.components(g)[0])
        cycles = len(np.unique(np.sort(g.edges, axis=1), axis=0)) - len(g.points) + components
        segments = centreline_tissue_segments(g, anatomy, ops)
        unregistered = [s for s in segments if not s["registered_openings"]]
        graphs[kind] = {
            "components": components,
            "independent_cycles": int(cycles),
            "terminal_nodes": len(_leaves(g)),
            "unregistered_tissue_intervals": len(unregistered),
            "unregistered_tissue_length_mm": float(sum(s["advance_mm"] for s in unregistered)),
            "registered_opening_intervals": len(segments) - len(unregistered),
        }
    lift_state = {}
    lift_record = lift_outcome(prepared, takeoff_result, capture=capture, state=lift_state)
    criteria = {
        "opening_clearance_mm": {
            "values": gaps,
            "openings": measured_ops,
            "minimum": min(gaps),
            "floor": MIN_CLEARANCE_MM,
            "pass": bool(min(gaps) >= MIN_CLEARANCE_MM),
        },
        "bend_curvature_x_radius": {
            "values": bends,
            "maximum": max(bends),
            "limit": MAX_BEND,
            "pass": bool(max(bends) <= MAX_BEND),
        },
        "centreline_in_tissue": {
            "pass": all(g["unregistered_tissue_intervals"] == 0 for g in graphs.values())
        },
        "cycles": {"pass": all(g["independent_cycles"] == 0 for g in graphs.values())},
        "takeoffs": _takeoff_record(prepared, takeoff_result),
        "lift_outcome": lift_record,
        "native_clearance": native_clearance(
            prepared, takeoff_result, lift_state if lift_record.get("pass") else None
        ),
        "chain_gates": {"values": gates, "pass": bool(all(gates.values()))},
    }
    ostial = _report_only(_ostial, prepared, capture)
    criteria["ostial_passage"] = ostial_passage_criterion(ostial)
    ostia = _report_only(ostium_report, prepared, takeoff_result)
    return {
        "graphs": graphs,
        "ostia": ostia,
        "report_only_criteria": _report_only(_named_report, ostia, prepared, takeoff_result),
        "ostial_passage": ostial,
        "criteria": criteria,
        "sinus_connection": {
            k: v
            for k, v in sinus.items()
            if k in ("status", "refused_gate", "refusal", "trunk_end_to_ring_mm")
        },
        "sinus_connected": not withheld,
        "pass": all(c["pass"] for c in criteria.values()),
    }


def prescreen_lift(heart, tree_json, config, work):
    """The fit's lift outcome of a generated tree before the chain runs: the tree as the chain's raw
    arterial graph (``coronary_chain.raw_graphs`` at the config's resample edge), through the same
    ``lift_outcome`` as the delivered-tree criterion (13 to 22 s against the 4 to 9 minutes of the
    chain). Returns ``lift_outcome``'s record, or the converter's refusal as not evaluated."""
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    settings = json.loads(Path(config).read_text())
    edge = settings["resample_max_edge_mm"]
    graph = coronary_chain.raw_graphs(tree_json, edge)["arterial"]
    if settings.get("seat_rule") == G.WALL_AWARE_RULE:  # the chain trims the roots the same way
        from . import coronary_ostial

        graph, _ = coronary_ostial.trim_arterial_roots(
            graph, coronary_ostial.envelope_distance(heart)
        )
    path = work / "raw-arterial-graph.npz"
    np.savez(path, points=graph.points, radius=graph.radius, edges=graph.edges)
    prepared = _prepare(heart, path)
    return lift_outcome(prepared, _takeoffs(prepared))


_PER_ATTEMPT = ("chain", "qa", "wall_s", "refused", "seat_rule", "second_step")
SEAT_BLIND_CRITERIA = ("opening_clearance_mm", "bend_curvature_x_radius")
"""Criteria of the venous tree alone: a second seat rule (arterial) cannot change them."""


def second_step_can_help(attempt):
    """Whether delivering the same tree with another seat rule could change why ``attempt``
    failed: not when the tree was refused before the chain (the screen of the raw tree), not when
    only criteria of the venous tree failed (``SEAT_BLIND_CRITERIA``) and not when it passed."""
    if attempt.get("chain") == "skipped":
        return False
    record = attempt.get("qa")
    if record is None:
        return True  # the chain refused: the seat may be what it refused
    failed = [k for k, v in record["criteria"].items() if not v["pass"]]
    if not failed and record["pass"]:
        return False
    return bool(set(failed) - set(SEAT_BLIND_CRITERIA)) or not failed


def _rule_config(config, folder, rule, step):
    """The chain configuration of one rung of the seat ladder: ``config`` itself without a ladder,
    else a copy in the tree's folder that names ``rule``."""
    if rule is None:
        return config
    settings = json.loads(Path(config).read_text())
    settings["seat_rule"] = rule
    path = Path(folder) / f"coronary-{rule}.json"
    path.write_text(json.dumps(settings, indent=2) + "\n")
    return path


@dataclass
class LadderTask:
    """One seed of the ladder at one stage: the unit that is tried (its generators and, per tree,
    its seat rules in turn) and judged as a whole. ``name`` is the folder of its first generator
    under ``out/seeds``; ``folder_names`` are the folders of all its generators."""

    index: int
    stage: int
    generators: tuple
    level: int
    seed: int
    pattern: str
    fallback_stage: bool

    def rung_name(self, rung):
        name = self.pattern.format(self.seed)
        if rung:
            name = f"{self.generators[rung].rsplit('-', 1)[-1]}-{name}"
        return name

    @property
    def name(self):
        return self.rung_name(0)

    @property
    def folder_names(self):
        return [self.rung_name(rung) for rung in range(len(self.generators))]


@dataclass(frozen=True)
class LadderContext:
    """What a seed of the ladder needs besides the seed (picklable: it is sent to the workers)."""

    heart: object
    bores_json: object
    cs_stub_json: object
    atlas_path: object
    config: object
    out: Path
    seat_rules: tuple
    excluded: dict | None
    labelled: bool
    shared_field: object = None  # a ``coronary_graph.write_shared_field`` folder of the worker pool


@dataclass
class SeedResult:
    """What one seed of the ladder did: its outcome rows (one per generator and seat rule tried),
    the pass it took (``chosen``: the row and the generator), the unconnected pass it noted
    (``withheld``), and what it read of the state that earlier seeds leave: ``events`` (the trees it
    looked up as judged, ``("lookup", sha256, label or None)``, and the trees it judged,
    ``("add", sha256, label)``) and the venous end match (``vein_assumed``: the one it was given;
    ``vein_match``: the one it made itself, which a refusal of ends the ladder: ``vein_refused``)."""

    outcomes: list
    chosen: tuple | None = None
    withheld: tuple | None = None
    events: list = field(default_factory=list)
    vein_assumed: dict | None = None
    vein_match: dict | None = None
    vein_refused: bool = False


def ladder_workers(requested, tasks):
    """The number of processes that try seeds ahead: ``requested`` (``None`` or less than 2: one),
    at most the cores this job may use (``fixed_sac.allowed_cores``: the cgroup quota) and at most
    one per seed."""
    count = 1 if requested is None else int(requested)
    if count < 2 or tasks < 2:
        return 1
    from cardioforger.anatomy.fixed_sac import allowed_cores

    return max(1, min(count, allowed_cores(), tasks))


def try_seed(ladder, mesh, atlas, task, chain_out, judged, vein, exit_windows, log):
    """Generate one seed's tree with each generator in turn, screen it, deliver it with each seat
    rule in turn into ``chain_out`` and judge it with ``qualify``: the body of the serial ladder's
    loop. ``judged`` (tree sha256 -> the seed that judged that tree) is read and extended; ``vein``
    is the venous end match once one is known (else it is made here on the first tree that gets that
    far); ``exit_windows`` caches the exit windows of a relax level. The generated trees and the
    delivered copies of the trees go to ``ladder.out/seeds/<folder name>``."""
    heart, bores_json, cs_stub_json = ladder.heart, ladder.bores_json, ladder.cs_stub_json
    config, out, excluded = ladder.config, ladder.out, ladder.excluded
    seed, level = task.seed, task.level
    outcomes = []
    found = SeedResult(outcomes, vein_assumed=vein)
    for rung, stage_generator in enumerate(task.generators):
        legacy = stage_generator == atlas_module.LEGACY_GENERATOR
        folder = out / "seeds" / task.rung_name(rung)
        folder.parent.mkdir(parents=True, exist_ok=True)
        outcome = {
            "seed": seed,
            **({"generator": stage_generator} if ladder.labelled else {}),
            **({"relax": level} if level else {}),
        }
        outcomes.append(outcome)
        row = excluded.get(seed) if excluded and not task.fallback_stage else None
        rule_rows = row["rules"] if row and "rules" in row else {}  # only these seat rules
        if row and not rule_rows:
            outcome.update(
                generated=False,
                excluded={k: row[k] for k in ("receipt", "receipt_sha256", "reason")},
                refused=f"excluded: {row['reason']} (receipt {row['receipt']})",
            )
            log(f"seed {seed}: {outcome['refused']}")
            break  # every generator of an excluded seed is skipped: one record
        started = time.time()
        if stage_generator in atlas_module.EXIT_GENERATORS and not (folder / "tree.json").is_file():
            if level not in exit_windows:
                exit_windows[level] = atlas_module.exit_window_candidates(mesh, level)
                if not all(exit_windows[level].values()):
                    log(f"{stage_generator} level {level}: no exposed root-wall face in the window")
            if not all(exit_windows[level].values()):
                empty = [k for k, v in exit_windows[level].items() if not v]
                outcome.update(
                    generated=False,
                    refused=f"generation: level skipped, no exposed root-wall face in the "
                    f"sinus window of the {'/'.join(empty)} coronary",
                )
                continue
        try:
            if not (folder / "tree.json").is_file():
                result, attachment, territory = atlas_module.generate(
                    mesh,
                    atlas,
                    seed,
                    **({} if legacy else {"generator": stage_generator}),
                    **({"window_relax": level} if level else {}),
                )
                atlas_module._write_generation(folder, result, attachment, territory)
            outcome.update(
                generated=True,
                donor_case=json.loads((folder / "tree.json").read_text())
                .get("variant", {})
                .get("donor"),
                tree_sha256=file_sha256(folder / "tree.json"),
            )
        except (RuntimeError, ValueError) as error:
            outcome.update(generated=False, refused=f"generation: {error}")
            log(f"seed {seed}: generation refused: {error}")
            continue
        sha = outcome["tree_sha256"]
        if level:
            found.events.append(("lookup", sha, judged.get(sha)))
        if level and sha in judged:  # the nominal tree, already judged
            outcome.update(
                same_tree_as_outcome=judged[sha],
                refused=f"the tree of {judged[sha]}, already refused",
            )
            continue
        if sha not in judged:
            found.events.append(("add", sha, f"{stage_generator} seed {seed}"))
        judged.setdefault(sha, f"{stage_generator} seed {seed}")
        # the same for every donor: one tree decides the heart (until one is evaluated)
        if not coronary_vein_match.known(vein):
            vein = found.vein_match = _vein_end_match_record(
                folder / "tree.json", bores_json, cs_stub_json, config
            )
            if coronary_vein_match.known(vein) and not vein["ok"]:
                reason = "venous end match: " + coronary_vein_match.message(vein)
                outcome.update(chain="not run", refused=reason)
                log(f"seed {seed}: {reason}")
                found.vein_refused = True
                return found
        if not legacy or task.stage > 0:  # the screen runs for sinus-roots-v2 and for a fallback
            early = prescreen_lift(heart, folder / "tree.json", config, folder / "prescreen")
            outcome["prescreen_lift"] = early
            if early.get("evaluated") and early["failing_segments"]:
                outcome.update(
                    chain="skipped",
                    refused=f"lift before the chain: {early['worst_segment']} "
                    f"{early['worst_clearance_mm']:.2f} mm from the myocardium",
                )
                log(f"seed {seed}: {outcome['refused']}")
                continue
        rules = list(ladder.seat_rules) or [None]
        attempt = outcome
        tried = 0  # rungs that ran for this tree (an excluded rung is recorded, not run)
        for step, rule in enumerate(rules):
            if rule in rule_rows:
                row = rule_rows[rule]
                skipped = {**{k: v for k, v in outcome.items() if k not in _PER_ATTEMPT}}
                skipped.update(
                    seat_rule=rule,
                    excluded={k: row[k] for k in ("receipt", "receipt_sha256", "reason")},
                    refused=f"excluded ({rule}): {row['reason']} (receipt {row['receipt']})",
                )
                outcomes.append(skipped)
                log(f"seed {seed}: {skipped['refused']}")
                continue
            if tried:
                if not second_step_can_help(attempt):
                    attempt["second_step"] = f"{rule} skipped: the failure is not the seat's"
                    break
                attempt = {**{k: v for k, v in outcome.items() if k not in _PER_ATTEMPT}}
                outcomes.append(attempt)
                started = time.time()
            tried += 1
            rule_config = _rule_config(config, folder, rule, step)
            if rule is not None:
                attempt["seat_rule"] = rule
            try:
                coronary_chain.run(
                    heart, bores_json, cs_stub_json, folder / "tree.json", rule_config, chain_out,
                    log, **({} if ladder.shared_field is None else {"shared_field": ladder.shared_field}),
                )  # fmt: skip
            except (RuntimeError, ValueError, AssertionError) as error:
                attempt.update(chain="refused", refused=f"{type(error).__name__}: {error}")
                log(f"seed {seed}: coronary chain refused ({rule}): {error}")
                continue
            kept = folder / ("delivered" if not step else f"delivered-{rule}")
            if kept.exists():
                shutil.rmtree(kept)
            shutil.copytree(chain_out / "trees", kept)
            record = qualify(chain_out, heart, bores_json, cs_stub_json)
            if chain_out != out:  # a worker's own folder: the record names the folder of the ladder
                record = rename_folder(record, chain_out, out)
                rename_folder_in_files(kept, chain_out, out)
            attempt.update(chain="delivered", qa=record, wall_s=round(time.time() - started))
            log(
                "seed {}{}: QA {}".format(
                    seed,
                    "" if rule is None else f" ({rule})",
                    "pass"
                    if record["pass"]
                    else _why({"qa": record}).replace("qa fail: ", "fail: "),
                )
            )
            if record["pass"] and record["sinus_connected"]:
                found.chosen = (attempt, stage_generator)
                break
            if record["pass"] and found.withheld is None:
                # passes, trunk delivered unconnected
                found.withheld = (attempt, stage_generator, folder, rule_config)
            if record["pass"]:
                break  # a pass is never judged by the next rule
        if found.chosen is not None:
            break
    return found


def refuse_vein_end_match(out, seeds, ladder_generators, vein_match, outcomes):
    """The ladder ends: the venous ends of the generated trees do not match the heart's openings.
    The record of what was tried is written and the error raised."""
    (out / "coronary-selection.json").write_text(
        json.dumps(
            {
                "seed_order": list(seeds),
                "generators": list(ladder_generators),
                "vein_end_match": vein_match,
                "outcomes": outcomes,
            },
            indent=1,
            default=float,
        )
        + "\n"
    )
    reason = outcomes[-1]["refused"]
    raise CoronaryQaError(
        f"the heart cannot be built with any donor: {reason}",
        {"vein_end_match": vein_match, "outcomes": outcomes},
    )


def rename_folder(value, old, new):
    """``value`` (nested lists, dicts and strings) with the folder ``old`` named ``new`` in every
    string: the paths a worker recorded in its own folder, as the serial ladder records them."""
    old, new = str(old), str(new)
    if isinstance(value, str):
        return value.replace(old, new)
    if isinstance(value, dict):
        return {rename_folder(k, old, new): rename_folder(v, old, new) for k, v in value.items()}
    if isinstance(value, list):
        return [rename_folder(v, old, new) for v in value]
    if isinstance(value, tuple):
        return tuple(rename_folder(v, old, new) for v in value)
    return value


def rename_folder_in_files(folder, old, new):
    """The same for the ``.json`` files under ``folder`` (text replacement of the path)."""
    for path in sorted(Path(folder).rglob("*.json")):
        if path.is_symlink() or not path.is_file():
            continue
        text = path.read_text()
        if str(old) in text:
            path.write_text(text.replace(str(old), str(new)))


def select(
    heart,
    bores_json,
    cs_stub_json,
    atlas_path,
    atlas_sha256,
    config,
    out,
    *,
    seeds=SEED_ORDER,
    generator=atlas_module.LEGACY_GENERATOR,
    fallback=None,
    relax=(),
    seat_rules=(),
    excluded=None,
    generators=(),
    log=print,
    workers=1,
    _backend="process",
):
    """Generate the trees of ``seeds`` in order, run the chain on each and take the first that
    passes ``qualify``. With a generator other than ``atlas-v1`` a tree whose raw graph has a segment
    inside the fit's wall clearance (``prescreen_lift``: a failing segment of the lift) is skipped
    before the chain; the lift criterion on the delivered tree stays in ``qualify`` whatever the
    generator. A raw tree rejected without a failing segment (a marginal screen on another count,
    as on heart 626 seed 7, where the delivered tree passes) is not skipped.

    ``fallback`` (``{"generator": ..., "seeds": [...]}``, absent = none): when no seed of the first
    list passes, the seeds of the fallback generator are tried in order with the same screen and QA
    (the pre-chain screen also for the fallback). The selection record then names the fallback, the
    generator of every outcome and ``chosen_generator``; a configuration without it records nothing
    new. Writes ``out/trees`` (the chosen delivered trees), ``out/coronary-selection.json`` (every
    seed's outcome) and the generated trees and per-seed delivered trees under ``out/seeds/seed-N``
    (``out/seeds/fallback-<generator>-seed-N``). Raises :class:`CoronaryQaError` when none passes.

    ``excluded`` (``{seed: {"receipt": path, "receipt_sha256": ..., "reason": ...}}``): seeds of the
    primary generator's list (its nominal and relaxed passes, not the fallback's) whose tree a later
    stage refused; each is recorded as an outcome ``excluded`` with its reason and the receipt, no
    tree is generated or judged for it, and the ladder moves on. The record gets ``excluded_seeds``.

    ``seat_rules`` (a list of seat rule names, e.g. ``["envelope-v1", "wall-aware-v2"]``; empty = the
    configuration's own rule): per tree the chain delivers it with the first rule and judges it with
    ``qualify``; only when that fails, and the failure is one the next rule could change
    (``second_step_can_help``), the same generated tree is delivered with the next rule and judged by
    the same QA (``out/seeds/<name>/delivered-<rule>``), then the next seed. A tree that passes with
    the first rule is never touched by the others, so every heart that passes today is unchanged.
    Each (tree, rule) is an outcome with its ``seat_rule``; the record gets ``seat_rules`` and
    ``chosen_seat_rule``.

    ``generators`` (e.g. ``["sinus-roots-v3", "sinus-roots-v2"]``; empty = ``generator`` alone):
    per seed the first generator's tree is delivered and judged (with the seat rules above); when
    it is refused at generation or fails the QA, the same seed is generated by the next generator
    (``out/seeds/v2-seed-N``) and judged the same way, then the next seed. A level whose window has
    no exposed root-wall face for ``sinus-roots-v3`` (``coronary_atlas.exit_window_candidates``, a
    property of the heart) refuses every seed of v3 at once and is not generated. The record gets
    ``generators`` and ``chosen_generator``.

    ``workers`` (default 1 = the serial ladder, every rung writing into ``out``): above 1 the
    seeds of the ladder are tried ahead in that many worker processes (``coronary_ladder``), each in
    a folder of its own, and the results are taken in the ladder's order, so that the chosen tree,
    every delivered file and every outcome up to the winner equal the serial ladder's; what was
    tried beyond the winner is discarded and listed under ``parallel.speculative`` of the record.
    The count is bounded by the cores of the job and the number of seeds."""
    out, atlas_path = Path(out), Path(atlas_path)
    if file_sha256(atlas_path) != atlas_sha256:
        raise CoronaryQaError(f"the atlas {atlas_path} is not the pinned file {atlas_sha256}")
    mesh = atlas_module.read_mesh(heart)
    atlas = json.loads(atlas_path.read_text())
    ladder = tuple(generators) or (generator,)
    if any(g not in atlas_module.GENERATORS for g in ladder):
        raise CoronaryQaError(f"unknown generator in {ladder}")
    generator = ladder[0]
    plan = [(ladder, tuple(seeds), "seed-{}", 0)]
    for level in relax:  # only after the whole nominal list has failed (the loop stops at a pass)
        if atlas_module.LEGACY_GENERATOR in ladder:
            raise CoronaryQaError("relaxed attempts belong to the sinus-roots generators")
        plan.append((ladder, tuple(seeds), f"relax{level}-seed-{{}}", int(level)))
    if fallback:
        if fallback["generator"] not in atlas_module.GENERATORS:
            raise CoronaryQaError(f"unknown fallback generator {fallback['generator']!r}")
        plan.append(
            (
                (fallback["generator"],),
                tuple(fallback["seeds"]),
                f"fallback-{fallback['generator']}-seed-{{}}",
                0,
            )
        )
    labelled = bool(fallback or relax or len(ladder) > 1)
    tasks = [
        LadderTask(
            index=0,
            stage=stage,
            generators=tuple(stage_generators),
            level=level,
            seed=seed,
            pattern=pattern,
            fallback_stage=bool(fallback) and stage == len(plan) - 1,
        )
        for stage, (stage_generators, stage_seeds, pattern, level) in enumerate(plan)
        for seed in stage_seeds
    ]
    for index, task in enumerate(tasks):
        task.index = index
    context = LadderContext(
        heart=heart,
        bores_json=bores_json,
        cs_stub_json=cs_stub_json,
        atlas_path=atlas_path,
        config=config,
        out=out,
        seat_rules=tuple(seat_rules),
        excluded=excluded,
        labelled=labelled,
    )
    outcomes, chosen, withheld, vein_match, vein_refused, parallel = (
        [],
        None,
        None,
        None,
        False,
        None,
    )
    count = ladder_workers(workers, len(tasks))
    if count > 1:
        from . import coronary_ladder

        found = coronary_ladder.run_parallel(context, tasks, count, log, backend=_backend)
        if found is not None:
            outcomes, chosen, withheld, vein_match, vein_refused, parallel = found
    if parallel is None:  # the serial ladder: one process, every rung writes into ``out``
        judged = {}  # tree sha256 -> the outcome that already judged that very tree
        exit_windows = {}  # relax level -> exit_window_candidates (sinus-roots-v3 pre-check)
        for task in tasks:
            found = try_seed(context, mesh, atlas, task, out, judged, vein_match, exit_windows, log)
            outcomes.extend(found.outcomes)
            if not coronary_vein_match.known(vein_match) and found.vein_match is not None:
                vein_match = found.vein_match
            if found.vein_refused:
                vein_refused = True
                break
            if found.withheld is not None and withheld is None:
                withheld = found.withheld
            if found.chosen is not None:
                chosen = found.chosen
                break
    if vein_refused:
        refuse_vein_end_match(out, seeds, ladder, vein_match, outcomes)
    if chosen is None and withheld is not None:
        # no seed connects the sinus trunk: take the first seed that passes with it withheld
        log(f"no seed with a connected sinus trunk; taking seed {withheld[0]['seed']} (withheld)")
        coronary_chain.run(
            heart, bores_json, cs_stub_json, withheld[2] / "tree.json", withheld[3], out, log
        )
        chosen = withheld[:2]
    selection = {
        "seed_order": list(seeds),
        **({} if generator == atlas_module.LEGACY_GENERATOR else {"generator": generator}),
        **(
            {
                "fallback": {"generator": fallback["generator"], "seeds": list(fallback["seeds"])},
                "chosen_generator": None if chosen is None else chosen[1],
            }
            if fallback
            else {}
        ),
        **(
            {
                "relax": list(relax),
                "chosen_relax": None if chosen is None else chosen[0].get("relax", 0),
            }
            if relax
            else {}
        ),
        **(
            {
                "generators": list(ladder),
                "chosen_generator": None if chosen is None else chosen[1],
            }
            if len(ladder) > 1
            else {}
        ),
        **(
            {
                "seat_rules": list(seat_rules),
                "chosen_seat_rule": None if chosen is None else chosen[0].get("seat_rule"),
            }
            if seat_rules
            else {}
        ),
        **({"excluded_seeds": {str(k): v for k, v in excluded.items()}} if excluded else {}),
        **({} if vein_match is None else {"vein_end_match": vein_match}),
        "atlas_sha256": atlas_sha256,
        "chosen_seed": None if chosen is None else chosen[0]["seed"],
        "chosen_sinus_connected": None if chosen is None else chosen[0]["qa"]["sinus_connected"],
        "outcomes": outcomes,
        **({"parallel": parallel} if parallel else {}),
    }
    (out / "coronary-selection.json").write_text(
        json.dumps(selection, indent=1, default=float) + "\n"
    )
    if chosen is None:
        raise CoronaryQaError(
            "no seed passed the coronary QA gate: "
            + "; ".join(
                f"{o.get('generator', '')} seed {o['seed']}: {_why(o)}".strip() for o in outcomes
            ),
            {"seed_order": list(seeds), "outcomes": outcomes},
        )
    return selection
