"""Template morphing route: deform one good mesh onto a target segmentation (experimental).

    python -m cardioforger.components.ct_mesh.morph target --case 250 \
        --schema totalsegmentator
    python -m cardioforger.components.ct_mesh.morph run --case 250 --out DIR \
        [--device cuda:1]

``target`` builds the cached wall model of a case (``morph_target``); ``run`` registers the
template onto it (``morph_fit``), records the topology substitutions (``morph_topology``) and
the metrics (``morph_eval``), and writes ``mesh.npz`` (template cells, labels, surface rows and
ids; morphed nodes in metres, LPS) plus ``morph.json``. One deterministic setting for all cases.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from cardioforger.core.artifacts import artifact_root

from . import morph_eval as E
from . import morph_fit as F
from . import morph_target as G
from . import morph_template as MT
from . import morph_topology as TP

ARTIFACTS = artifact_root() / "cardiac" / "ct-mesh-cohort"
TEMPLATE = ARTIFACTS / "morph2" / "template" / "mesh.npz"  # cleaned thick-RV-wall case 1
TARGETS = ARTIFACTS / "morph" / "targets"
# templates of the same case with the ascending aorta cut at 40 (the original), 50, 60 and 70 mm
# geodesic length from the root blood (``build.py --aorta-extent scan``); a patient takes the
# nearest one to the cut of its own target (``Target.meta['aorta_extent']``)
# S' family (clean end tubes, vessel-ends): 40 and 50 mm. The 60 and 70 mm variants are
# still the earlier ext20c/ext30c builds (S' w60 is built but not cleaned, S' w70 fails its
# contract). Former paths of the 40/50 entries: TEMPLATE (morph2/template) and
# morph3/template/ext10/mesh.npz.
VESSEL_ENDS = ARTIFACTS / "vessel-ends"
TEMPLATE_VARIANTS = {
    40.0: VESSEL_ENDS / "template" / "w40" / "mesh.npz",
    50.0: VESSEL_ENDS / "template" / "w50" / "mesh.npz",
    60.0: ARTIFACTS / "morph3" / "template" / "ext20c" / "mesh.npz",
    70.0: ARTIFACTS / "morph3" / "template" / "ext30c" / "mesh.npz",
}


def pick_template(tgt: G.Target) -> tuple[Path, float]:
    """Template variant (path, its aorta cut) nearest to the aortic cut of the target (40 mm where
    the target was built without ``--aorta-max-length-mm``)."""
    cut = float((tgt.meta.get("aorta_extent") or {}).get("cut_aorta_mm", 40.0))
    best = min(TEMPLATE_VARIANTS, key=lambda c: abs(c - cut))
    return TEMPLATE_VARIANTS[best], best


def load_template(path=TEMPLATE, template_target=TARGETS / "1") -> MT.Template:
    tpl = MT.Template.load(path)
    TP.attach_laa(tpl, G.Target.load(template_target))
    return tpl


# What the margin lift aims at, above the contract's floors
# (``contract.check_mesh``: minimum dihedral 4.0 degrees, mean ratio 0.04). Both equal the finished
# template's own worst cell (case 250 template: dihedral 5.0, mean ratio 0.05), so the target asks
# for no more than the template met. The stages before it aim at 7 degrees / 0.06 and stop when no
# step of that size is admissible (a cell between two lumen walls needs a move that crosses them);
# a step to this target is a few microns. The lift runs only on the last attempt of the fit loop
# and only when that attempt's contract fails on element quality (``_fit_attempts``), so the loop
# decides exactly as without it and an attempt that passes keeps the floors the repair left.
REPAIR_MARGIN_DIHEDRAL_DEG = 5.0
REPAIR_MARGIN_MEAN_RATIO = 0.05
REPAIR_MARGIN_ROUNDS = 6


def repair_fixed_nodes(tpl, cfg):
    """Nodes the repair may not move: the vessel ends and, when the fit holds the template's
    functional features rigid (``cfg.w_feature``), the nodes of the feature surfaces (the bore
    walls), whose shape the repair would otherwise pinch again."""
    protected = getattr(tpl, "protected_nodes", None)
    if protected is None or cfg is None or cfg.w_feature <= 0:
        return tpl.vessel_end_nodes
    return np.union1d(tpl.vessel_end_nodes, protected)


def _repair(tpl, nodes, rec, log, cfg=None):
    """Quality guard, fold smoothing, overlap resolution and a final guard of a fitted mesh, with
    the guard's finite differences evaluated as ``cfg.guard_finite_differences`` says."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    from contextlib import ExitStack

    import __main__
    from cardioforger.anatomy.fixed_sac import allowed_cores

    from . import morph_clean as MC

    mode = "stars" if cfg is None else cfg.guard_finite_differences
    with MC.guard_finite_differences(mode), ExitStack() as stack:
        pool = None
        # The cohort CLI is an importable module. Keep interactive and script
        # calls serial and never fork a process with a live CUDA context.
        if mode == "batched" and __main__.__spec__ is not None and not mp.current_process().daemon:
            workers = min(4, allowed_cores())
            if workers > 1:
                pool = stack.enter_context(
                    ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"))
                )
        return _repair_guarded(tpl, nodes, rec, log, cfg, pool=pool)


def _repair_guarded(tpl, nodes, rec, log, cfg=None, *, pool=None):
    import copy

    from . import morph_clean as MC
    from . import tetmesh as T

    tpl = copy.copy(
        tpl
    )  # the repair sees the protected nodes as fixed; the template keeps its markers
    tpl.vessel_end_nodes = repair_fixed_nodes(tpl, cfg)
    fitted = nodes
    keep_apart = None
    if cfg is not None and cfg.repair_keep_apart:
        from .morph_apart import BoundaryCrossings

        keep_apart = BoundaryCrossings(tpl.cells, len(nodes))
    nodes, rec["guard"] = MC.guard_quality(
        nodes,
        tpl.cells,
        tpl.tris,
        tpl.ids,
        tpl.closure,
        tpl.vessel_end_nodes,
        log=log,
        keep_apart=keep_apart,
        pool=pool,
    )
    # near-folded adjacent surface triangles (cosine < 0.5) left by the deformation: smooth them
    # without lowering the worst dihedral (the conduction setup walks along the endocardium)
    _v, _q, dmin, _ = T.tet_quality(nodes, tpl.cells)
    mesh_c = MC.Mesh(
        nodes, tpl.cells, tpl.labels, tpl.tris, tpl.ids, tpl.closure, tpl.vessel_end_nodes
    )
    rec["fold_smoothing"] = MC.smooth_folds(
        mesh_c,
        cos_target=0.5,
        dihedral_floor=min(7.0, float(dmin.min())),
        max_move_mm=2.0,
        passes=40,
        log=log,
    )
    nodes = mesh_c.x.copy()
    # tetrahedra that interpenetrate without sharing a vertex (cap-rim/stub compression)
    from .morph_audit import OverlapTracker

    tracker = OverlapTracker(tpl.cells)
    nodes, rec["overlap_resolution"] = MC.resolve_overlaps(
        nodes,
        tpl.cells,
        tpl.tris,
        tpl.ids,
        tpl.closure,
        tpl.vessel_end_nodes,
        dihedral_floor=min(7.0, float(dmin.min())),
        log=log,
        tracker=tracker,
    )
    # the smoothing and the overlap resolution keep the dihedral floor, not the mean-ratio floor
    nodes, rec["guard_final"] = MC.guard_quality(
        nodes,
        tpl.cells,
        tpl.tris,
        tpl.ids,
        tpl.closure,
        tpl.vessel_end_nodes,
        log=log,
        keep_apart=keep_apart,
        pool=pool,
    )
    # the guard and the overlap resolution re-create folds at the vein ostia: smooth once more and
    # keep the result only if the worst mean ratio stays within 10 %, the worst dihedral above
    # 6 degrees (or its own value) and the overlap count does not grow
    nodes, rec["fold_smoothing_final"] = _final_fold_smoothing(tpl, nodes, tracker, log)
    # what the smoothing and the guard leave at the vein-stub mouths: local, quality-keeping repair
    from . import morph_folds as FO

    nodes, rec["fold_repair"] = FO.repair_folds(
        nodes, tpl.cells, tpl.tris, tpl.ids, tpl.closure, tpl.vessel_end_nodes, log=log
    )
    mesh = {
        "nodes": nodes * 1e-3,
        "cells": tpl.cells,
        "labels": tpl.labels,
        "triangles": tpl.tris,
        "surface_ids": tpl.ids,
        "vessel_end_nodes": tpl.vessel_end_nodes,
    }
    corrected, rec["boundary_clearance"] = MC.restore_boundary_clearance(
        fitted, mesh, resolve_inherited=keep_apart is not None
    )
    changed = np.any(corrected != mesh["nodes"], axis=1)
    result = nodes.copy()
    result[changed] = corrected[changed] * 1e3
    if keep_apart is not None and changed.any():
        result = _polish_after_untangling(tpl, result, rec, log, keep_apart)
    return result


def _lift_to_margin(tpl, nodes, log, cfg):
    """Last resort of the final attempt: ``_lift_cells`` with the repair's fixed nodes and, when the
    recipe keeps the boundary apart, its crossing check. Returns (nodes_mm, report)."""
    import copy

    tpl = copy.copy(tpl)
    tpl.vessel_end_nodes = repair_fixed_nodes(tpl, cfg)
    keep_apart = None
    if cfg.repair_keep_apart:
        from .morph_apart import BoundaryCrossings

        keep_apart = BoundaryCrossings(tpl.cells, len(nodes))
    from . import morph_clean

    with morph_clean.guard_finite_differences(cfg.guard_finite_differences):
        return _lift_cells(tpl, nodes, log, keep_apart)


def _lift_cells(tpl, nodes, log, keep_apart):
    """Lift the cells still below the repair's margin over the contract floors, by small moves.

    The guard of the earlier stages aims at 7 degrees and mean ratio 0.06 and gives up on a cell
    whose moves of that size cross a wall; the cells a stage leaves, or the later stages (fold
    smoothing, overlap resolution) take down to the worst cell's level, can end a hair under the
    contract. As the last resort of the final attempt, this pass runs the guard once more with the
    margin as its target (``REPAIR_MARGIN_*``), so the moves are as small as the margin needs.
    Nothing changes where no cell is below the margin. The result is kept only when the worst
    dihedral and mean ratio do not fall and no boundary crossing (with ``keep_apart``),
    tetrahedron overlap or surface fold is added."""
    from . import contract
    from . import joint_remesh as J
    from . import morph_audit as AU
    from . import morph_clean as MC
    from . import morph_folds as FO
    from . import tetmesh as T

    q0, d0, _ = contract.element_quality(nodes, tpl.cells)
    below = int(((q0 < REPAIR_MARGIN_MEAN_RATIO) | (d0 < REPAIR_MARGIN_DIHEDRAL_DEG)).sum())
    report = {
        "targets": {
            "min_dihedral_deg": REPAIR_MARGIN_DIHEDRAL_DEG,
            "min_mean_ratio": REPAIR_MARGIN_MEAN_RATIO,
        },
        "cells_below_before": below,
        "min_dihedral_deg_before": float(d0.min()),
        "min_mean_ratio_before": float(q0.min()),
        "accepted": False,
    }
    if not below:
        return nodes, report
    # the lumped-volume floor is the earlier stages' business: here only the cells count
    lifted, guard = MC.guard_quality(
        nodes,
        tpl.cells,
        tpl.tris,
        tpl.ids,
        tpl.closure,
        tpl.vessel_end_nodes,
        ratio_floor=REPAIR_MARGIN_MEAN_RATIO,
        dihedral_floor=REPAIR_MARGIN_DIHEDRAL_DEG,
        lump_floor=0.0,
        rounds=REPAIR_MARGIN_ROUNDS,
        log=log,
        keep_apart=keep_apart,
    )
    q1, d1, _ = contract.element_quality(lifted, tpl.cells)
    vol = T.tet_quality(lifted, tpl.cells)[0]
    report.update(
        cells_below_after=int(
            ((q1 < REPAIR_MARGIN_MEAN_RATIO) | (d1 < REPAIR_MARGIN_DIHEDRAL_DEG)).sum()
        ),
        min_dihedral_deg_after=float(d1.min()),
        min_mean_ratio_after=float(q1.min()),
        rounds=len(guard["rounds"]),
    )
    ok = bool(
        (vol > 0).all()
        and d1.min() >= d0.min()
        and q1.min() >= q0.min()
        and AU.self_intersections(lifted, tpl.cells)["pairs"]
        <= AU.self_intersections(nodes, tpl.cells)["pairs"]
        and sum(FO.count_folds(lifted, tpl.tris, tpl.ids, tpl.closure).values())
        <= sum(FO.count_folds(nodes, tpl.tris, tpl.ids, tpl.closure).values())
    )
    if ok and keep_apart is not None:
        boundary = keep_apart.faces
        ok = not len(
            np.setdiff1d(
                J.surface_self_intersections(lifted, boundary),
                J.surface_self_intersections(nodes, boundary),
            )
        )
    report["accepted"] = ok
    if ok:
        report["cells_lifted"] = below - report["cells_below_after"]
        report["max_move_mm"] = float(np.linalg.norm(lifted - nodes, axis=1).max())
    return (lifted, report) if ok else (nodes, report)


def _polish_after_untangling(tpl, nodes, rec, log, keep_apart):
    """Lift the cells the untangler left near the contract floor, without new crossings.

    The untangler accepts moves down to its own floor (mean ratio 0.04 in its own measure), so
    a cell can end a little under the contract's. The guard runs again with the crossing check
    on the untangled mesh; its result is kept only when the boundary stays as clean as it was."""
    from . import joint_remesh as J
    from . import morph_clean as MC

    boundary = keep_apart.faces
    before = J.surface_self_intersections(nodes, boundary)
    polished, rec["guard_untangled"] = MC.guard_quality(
        nodes,
        tpl.cells,
        tpl.tris,
        tpl.ids,
        tpl.closure,
        tpl.vessel_end_nodes,
        log=log,
        keep_apart=keep_apart,
    )
    after = J.surface_self_intersections(polished, boundary)
    ok = not len(np.setdiff1d(after, before))
    rec["guard_untangled"].update(
        accepted=ok, crossings_before=len(before), crossings_after=len(after)
    )
    return polished if ok else nodes


def _final_fold_smoothing(tpl, nodes, tracker, log):
    from . import morph_clean as MC
    from . import tetmesh as T

    _v, q0, d0, _ = T.tet_quality(nodes, tpl.cells)
    si0 = len(tracker.pairs(nodes))
    mesh_c = MC.Mesh(
        nodes, tpl.cells, tpl.labels, tpl.tris, tpl.ids, tpl.closure, tpl.vessel_end_nodes
    )
    st = MC.smooth_folds(
        mesh_c,
        cos_target=0.5,
        dihedral_floor=min(7.0, float(d0.min())),
        max_move_mm=2.0,
        passes=40,
        log=log,
    )
    _v, q1, d1, _ = T.tet_quality(mesh_c.x, tpl.cells)
    si1 = len(tracker.pairs(mesh_c.x))
    ok = q1.min() >= 0.9 * q0.min() and d1.min() >= min(float(d0.min()), 6.0) - 1e-9 and si1 <= si0
    st.update(accepted=bool(ok), overlaps_before=int(si0), overlaps_after=int(si1))
    return (mesh_c.x.copy() if ok else nodes), st


def _polish_ends(tpl, nodes, clearance):
    from . import morph_ends as ME

    proposal, report = ME.polish_ends(tpl, nodes)
    if clearance is None:
        return proposal, report

    from . import joint_remesh as J

    faces = J.boundary_self_intersections({"nodes": proposal * 1e-3, "cells": tpl.cells})
    new = np.setdiff1d(faces, clearance["remaining_faces"])
    report.update(accepted=not len(new), new_crossing_faces=new.tolist())
    if len(new):
        return nodes, report

    clearance.update(
        remaining_faces=faces.tolist(),
        accepted=not len(np.setdiff1d(faces, clearance["inherited_faces"])),
    )
    return proposal, report


def lumen_section_at_plane(nodes_mm, lumen_tris, centre, normal, within_mm=45.0):
    """Area (mm2) of the lumen's cross-section at a plane: the convex hull of the points where the
    lumen surface's edges cross it, within ``within_mm`` of ``centre`` (None without a section)."""
    from scipy.spatial import ConvexHull

    n = np.asarray(normal, float)
    n = n / np.linalg.norm(n)
    edges = np.concatenate([lumen_tris[:, [0, 1]], lumen_tris[:, [1, 2]], lumen_tris[:, [2, 0]]])
    a, b = nodes_mm[edges[:, 0]], nodes_mm[edges[:, 1]]
    da, db = (a - centre) @ n, (b - centre) @ n
    cross = da * db < 0
    t = da[cross] / (da[cross] - db[cross])
    pts = a[cross] + t[:, None] * (b[cross] - a[cross])
    pts = pts[np.linalg.norm(pts - centre, axis=1) < within_mm]
    if len(pts) < 6:
        return None
    basis = np.linalg.svd(pts - pts.mean(0))[2][:2]
    return float(ConvexHull((pts - pts.mean(0)) @ basis.T).volume)


SCAN_SECTION_PLANES_MM = (4.0, 8.0, 12.0)
SCAN_SECTION_MIN_MM2 = 10.0


def scan_section(tgt, art, cut, nodes_mm=None, lumen_tris=None):
    """The scan's lumen section next to one of its cuts per plane, and the fitted mesh's at the
    same planes: facts only, no judgement.

    The scan's blood mask of the class ``art`` ends at the cut plane itself, so its section there is
    a half voxel. The sections are taken at the planes 4, 8 and 12 mm on the heart side of the cut
    (voxels of the class in a slab of four voxels' thickness around the plane, within 40 mm of the
    cut center, area = voxels x h^2 / 4). ``planes`` holds, per plane, its distance from the cut,
    the scan's section and the fitted mesh's; ``scan_section_mm2`` and ``fitted_section_mm2`` are
    those of the plane nearest the cut (the comparison value); ``flare_ratio`` is the scan's last
    plane over its first (a vessel that widens away from the cut reads above 1). ``usable`` is False
    when the scan's section at the nearest plane is empty or below ``SCAN_SECTION_MIN_MM2`` (no
    lumen to compare against); ``cut_by_scan_border`` records that the cut is the scan's edge. The
    wall model's ``lumen_radius_mm`` (95th percentile of the distance of a geodesic shell of voxels
    from its centroid) is not used here; it exceeds this section's equivalent radius by 5 to 20 %.
    """
    centre = np.asarray(cut["centre_mm"], float)
    normal = np.asarray(cut["normal"], float)
    normal = normal / np.linalg.norm(normal)
    pts = tgt.voxel_to_mesh(np.argwhere(tgt.mask(art))) * 1e3
    out = {
        "method": "scan mask section per plane, 4, 8, 12 mm inside the cut; nearest plane = value",
        "cut_name": cut["name"],
        "cut_by_scan_border": str(cut["name"]).startswith("border"),
        "min_section_mm2": SCAN_SECTION_MIN_MM2,
    }
    near = pts[np.linalg.norm(pts - centre, axis=1) < 30.0] if len(pts) else pts
    if not len(near):
        return {
            **out,
            "usable": False,
            "reason": "no voxel of the class near the cut",
            "planes": [],
        }
    if ((near - centre) @ normal).mean() > 0:
        normal = -normal  # the normal now points away from the mask (the heart side)
    h = float(tgt.h)
    planes = []
    for offset in SCAN_SECTION_PLANES_MM:
        plane = centre - offset * normal
        slab = pts[np.abs((pts - plane) @ normal) < 2.0 * h]
        slab = slab[np.linalg.norm(slab - plane, axis=1) < 40.0]
        row = {"distance_from_cut_mm": float(offset), "scan_mm2": float(len(slab) * h * h / 4.0)}
        if nodes_mm is not None:
            row["fitted_mm2"] = lumen_section_at_plane(nodes_mm, lumen_tris, plane, normal)
        planes.append(row)
    first, last = planes[0]["scan_mm2"], planes[-1]["scan_mm2"]
    usable = first >= SCAN_SECTION_MIN_MM2
    out.update(
        planes=planes,
        scan_section_mm2=first,
        flare_ratio=float(last / first) if first > 0 else None,
        usable=usable,
        reason=None if usable else "scan section at the nearest plane is below the minimum",
    )
    if planes[0].get("fitted_mm2") is not None:
        out["fitted_section_mm2"] = planes[0]["fitted_mm2"]
        out["fitted_over_scan_by_plane"] = [
            None
            if r.get("fitted_mm2") is None or r["scan_mm2"] <= 0
            else r["fitted_mm2"] / r["scan_mm2"]
            for r in planes
        ]
    return out


def scan_sections_of(tpl, tgt, nodes_mm, rec):
    """``scan_section`` of the matched aortic and pulmonary cuts (key AO, PA)."""
    result = {}
    cuts = TP.target_cuts(tgt)
    for art, lumen_id in (("AO", 175), ("PA", 178)):
        index = rec.get("topology", {}).get("matches", {}).get(f"{art}_outlet", {}).get("cut_index")
        cut = next((c for c in cuts if c["index"] == index), None)
        if cut is not None:
            result[art] = scan_section(tgt, art, cut, nodes_mm, tpl.tris[tpl.ids == lumen_id])
    return result


def outlet_size_record(tpl, nodes_mm, rec, cfg, scan_sections=None):
    """Planned and delivered size of the two arterial outlets, as a recorded fact.

    For extended templates the scan cuts match the rings at the tube roots.
    The compact template uses its actual pressure caps and has no extension rings.
    ``scan_sections`` (from
    ``scan_sections_of``) holds the scan's own lumen section next to each cut and the fitted
    mesh's at the same planes: ``delivered_over_scan`` is the fitted over the scan's section (the
    cohort label 'outlet 0.xx of the scan'), None with ``delivered_over_scan_status`` when the
    scan's section is not usable. ``recorded_cut_mm2`` is the area of the wall model's recorded
    cut radius (``lumen_radius_mm``), kept as its own field: it exceeds the scan's section.

    Pulmonary: ``planned_from_scan_mm2`` is what the scan asks for the cap (its cut clipped to the
    valve band), ``plan_cap_scale`` the configured cap on that plan (0: none), ``planned_mm2`` the
    plan the fit was given and ``delivered_mm2`` the cap area. The aortic plan is the template's
    cap / valve ratio on the target valve disk. Only a separate aortic extension root has a
    ``ring_area_mm2`` (the ring's lumen hull)."""
    from .morph_template import ART_OUT, DISKS

    def area(points, tris):
        p = points[tris]
        cross = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        return float(0.5 * np.linalg.norm(cross, axis=1).sum())

    def ring_area(points, ring):
        from scipy.spatial import ConvexHull

        p = points[ring]
        c = p.mean(0)
        vt = np.linalg.svd(p - c, full_matrices=False)[2]
        return float(ConvexHull((p - c) @ vt[:2].T).volume)

    plan = (rec.get("fit", {}).get("init", {}) or {}).get("port_size", {}) or {}
    out = {}
    for name, disk in (("AO", "aortic"), ("PA", "pulmonary")):
        cap_t = tpl.tris[tpl.ids == ART_OUT[name]]
        disk_t = tpl.tris[tpl.ids == DISKS[disk]]
        match = rec.get("topology", {}).get("matches", {}).get(f"{name}_outlet", {})
        radius = match.get("target_radius_mm")
        row = {"recorded_cut_mm2": float(np.pi * radius**2) if radius else None}
        a_cap0, a_disk0 = area(tpl.nodes, cap_t), area(tpl.nodes, disk_t)
        if name == "PA" and "PA" in plan:
            p = plan["PA"]
            row.update(
                planned_from_scan_mm2=float(p.get("planned_from_scan_scale", p["target_scale"]))
                ** 2
                * a_cap0,
                plan_cap_scale=float(cfg.plan_cap_scale),
                planned_mm2=float(p["target_scale"]) ** 2 * a_cap0,
                plan_source=p["source"],
            )
        else:
            radius_t = rec.get("orifices", {}).get(disk, {}).get("equivalent_radius_mm_target")
            planned = float(a_cap0 / a_disk0 * np.pi * radius_t**2) if radius_t else None
            row.update(
                planned_from_scan_mm2=planned,
                plan_cap_scale=0.0,
                planned_mm2=planned,
                plan_source="template_ratio_on_target_valve",
            )
        delivered = area(nodes_mm, cap_t)
        planned = row["planned_mm2"]
        row["delivered_mm2"] = delivered
        row["delivered_over_plan"] = delivered / planned if planned else None
        section = (scan_sections or {}).get(name)
        row["scan_section"] = section
        row["delivered_over_scan"] = None
        if section is None:
            row["delivered_over_scan_status"] = "unknown: no scan section"
        elif not section["usable"]:
            row["delivered_over_scan_status"] = "not given: " + str(section["reason"])
        elif "fitted_section_mm2" not in section:
            row["delivered_over_scan_status"] = "not given: no fitted section at the nearest plane"
        else:
            row["delivered_over_scan"] = section["fitted_section_mm2"] / section["scan_section_mm2"]
            row["delivered_over_scan_status"] = "ok (fitted over scan at the plane nearest the cut)"
        if name == "AO" and "AO" in getattr(tpl, "rings", {}):
            row["ring_area_mm2"] = ring_area(nodes_mm, tpl.rings["AO"])
        out[name] = row
    return out


def _fit_attempts(tpl, tgt_fit, cfg, topo, nodes_start, nodes_template, rec, log):
    """Fit, repair and check up to ``1 + len(cfg.quality_retry_norms)`` times; the last attempt's
    mesh is the delivered one. Returns (nodes_mm, fit result, attempt records)."""
    from dataclasses import replace

    attempts = []
    attempt_norms = (cfg.quality_norm, *cfg.quality_retry_norms)
    for attempt, qn in enumerate(attempt_norms):
        cfg_a = replace(cfg, quality_norm=qn)
        log(f"fit attempt {attempt + 1}/{len(attempt_norms)} quality_norm={qn:g}")
        tpl.nodes = nodes_start.copy()
        try:
            res = F.fit(tpl, tgt_fit, cfg_a, topology=topo, log=log)
        finally:
            tpl.nodes = nodes_template
        rec["fit"] = {
            "seconds": res.seconds,
            "min_j": res.min_j,
            "inverted_cells_in_fit": res.inverted,
            "rejected_steps": res.rejected_steps,
            "init": res.init,
            "history_tail": res.history[-3:],
            "stages": res.stages,
            "quality_norm": qn,
            "attempt": attempt,
        }
        # Only the last attempt's mesh is delivered. A stalled earlier attempt
        # cannot win even after repair, so skip its repair and contract checks.
        last = attempt + 1 == len(attempt_norms)
        entry = {
            "quality_norm": qn,
            "fit": rec["fit"],
            "stalled": bool(res.min_j < 0.01),
            "repair_seconds": 0.0,
            "contract_seconds": 0.0,
            "contract_failed": None,
        }
        attempts.append(entry)
        if entry["stalled"] and not last:
            entry["repair"] = "not evaluated: the fit stalled and a further attempt follows"
            log(f"retry stalled fit (min J {res.min_j:.6g}, {res.rejected_steps} rejected steps)")
            continue
        nodes = res.nodes_mm
        if cfg.guard:
            start = time.perf_counter()
            nodes = _repair(tpl, nodes, rec, log, cfg)
            entry["repair_seconds"] = time.perf_counter() - start
        start = time.perf_counter()
        rec["contract"] = E.contract_report(tpl, nodes)
        entry["contract_seconds"] = time.perf_counter() - start
        entry["contract_failed"] = rec["contract"]["failed"]
        if "element_quality" not in entry["contract_failed"]:
            break
        if cfg.guard and last:
            start = time.perf_counter()
            nodes, lift = _lift_to_margin(tpl, nodes, log, cfg)
            entry["repair_seconds"] += time.perf_counter() - start
            entry["margin_lift"] = lift
            if lift["accepted"]:
                start = time.perf_counter()
                rec["contract"] = E.contract_report(tpl, nodes)
                entry["contract_seconds"] += time.perf_counter() - start
                entry["contract_failed_before_margin_lift"] = entry["contract_failed"]
                entry["contract_failed"] = rec["contract"]["failed"]
    rec["repair_seconds"] = sum(a["repair_seconds"] for a in attempts)
    return nodes, res, attempts


def run_case(
    case: str,
    out: Path,
    cfg: F.FitConfig | None = None,
    template: MT.Template | None = None,
    template_path: Path = TEMPLATE,
    targets_dir: Path = TARGETS,
    figures: bool = True,
    vessel_plan: bool = False,
    venous_label: int = 0,
    log=print,
    *,
    target: G.Target | None = None,
    native_cuff_plan: Path | None = None,
    native_labels: Path | None = None,
) -> dict:
    """Morph the template to a target. ``vessel_plan``: assign the patient's pulmonary-vein mouths
    to the four template vein slots (``morph_vessels``) and condition the stubs before the fit."""
    cfg = cfg or F.FitConfig()
    if cfg.guard:
        from .joint_remesh import require_boundary_checker

        require_boundary_checker()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    target_dir = Path(targets_dir) / str(case)
    tgt = G.Target.load(target_dir) if target is None else target
    if str(case) != tgt.case:
        raise ValueError(f"Target identity {tgt.case!r} differs from requested case {case!r}")
    if (native_cuff_plan is None) != (native_labels is None):
        raise ValueError("native cuff fitting requires both a plan and its native labels")
    if native_cuff_plan is not None:
        from .native_cuff_sections import load_cuff_plan

        tgt.meta["native_cuff_anchors"] = load_cuff_plan(
            target_dir, native_cuff_plan, native_labels, tgt.meta
        )
    if str(template_path) == "auto":
        template_path, _cut = pick_template(tgt)
    tpl = template or load_template(template_path)
    tgt_fit = tgt
    rec: dict = {"case": str(case), "config": cfg.as_dict(), "template": str(template_path)}
    if target is None:
        rec["target_dir"] = str(target_dir)
    if native_cuff_plan is not None:
        rec["native_cuff_plan"] = {
            "path": str(native_cuff_plan),
            "anchors": tgt.meta["native_cuff_anchors"],
        }
    # topology: matched on the coarse pre-fit (similarity, affine, 24 mm velocity level)
    from dataclasses import replace

    if cfg.open_rv_mm > 0:
        # Opening changes only the chamber labels and their distance fields.
        tgt_fit = replace(tgt, blood=tgt.blood.copy(), tissue=tgt.tissue.copy(), _sdf={})
        rec["cavity_opening"] = tgt_fit.fill_thin_cavity("RV", cfg.open_rv_mm)
    distance_start = time.perf_counter()
    tgt.prepare_fit_distances(tgt_fit, cfg.device)
    rec["distance_seconds"] = time.perf_counter() - distance_start
    pre = F.fit(tpl, tgt_fit, cfg.topology_prefit(), log=lambda *_: None)
    rec["prefit_stages"] = pre.stages
    topo = TP.match(tpl, tgt, pre.nodes_mm)
    nodes_template = tpl.nodes.copy()
    if vessel_plan:
        from . import morph_vessels as V

        if vessel_plan == "lite":
            topo, rec["vessel_plan"] = V.prepare_lite(tpl, tgt, pre.nodes_mm, topo)
        else:
            topo, rec["vessel_plan"] = V.prepare(tpl, tgt, pre.nodes_mm, topo)
    rec["topology"] = {
        k: v for k, v in topo.items() if k not in ("matched_planes", "excluded_cylinders")
    }
    t1 = time.time()
    nodes_start = tpl.nodes.copy()  # template nodes, conditioned by the vessel plan if requested
    nodes, _res, attempts = _fit_attempts(
        tpl, tgt_fit, cfg, topo, nodes_start, nodes_template, rec, log
    )
    rec["fit_attempts"] = attempts
    if cfg.end_polish:
        nodes, rec["end_polish"] = _polish_ends(tpl, nodes, rec.get("boundary_clearance"))
        rec["contract"] = E.contract_report(tpl, nodes)
    if cfg.guard and not rec["boundary_clearance"]["accepted"]:
        analysis = rec["contract"]
        analysis["counts"]["fail"] = analysis["counts"].get("fail", 0) + 1
        analysis["failed"].append("boundary_clearance")
        analysis["failed_messages"]["boundary_clearance"] = (
            "The repair introduced boundary intersections outside the fitted crossing rows."
        )
    t2 = time.time()
    tsurf = E.target_surfaces(tgt, tissue_owned_epicardium=cfg.tissue_owned_epicardium)
    if cfg.tissue_owned_epicardium:
        rec["exposed_lv_blood"] = E.exposed_lv_blood(tgt)
    rec["distances_mm"] = E.surface_distances(tpl, nodes, tgt, topo, tsurf)
    rec["orifices"] = E.orifice_errors(tpl, nodes, tgt)
    rec["scan_sections"] = scan_sections_of(tpl, tgt, nodes, rec)
    rec["outlet_size"] = outlet_size_record(tpl, nodes, rec, cfg, rec["scan_sections"])
    rec["planarity_morphed"] = E.planarity(tpl, nodes)
    rec["planarity_template"] = E.planarity(tpl, tpl.nodes)
    rec["volumes_ml"] = E.cavity_volumes(tpl, nodes, tgt)
    rec["lv_wall_thickness_mm"] = E.lv_wall_thickness(tpl, nodes, tgt)
    rec["quality_morphed"] = E.quality(nodes, tpl.cells)
    rec["quality_template"] = E.quality(tpl.nodes, tpl.cells)
    from . import morph_audit as AU

    rec["audit"] = AU.audit(
        tpl, nodes, tpl.cells, tpl.labels, tgt, rec["topology"], rec["distances_mm"]
    )
    rec["coverage_status"] = {
        "rejected": tgt.meta["coverage"]["rejected"],
        "reasons": tgt.meta["coverage"]["reasons"],
    }
    rec["seconds"] = {
        "total": time.time() - t0,
        "topology_prefit": t1 - t0,
        "fit": sum(a["fit"]["seconds"] for a in attempts),
        "repair": rec["repair_seconds"],
        "contract": sum(a["contract_seconds"] for a in attempts),
        "evaluation": time.time() - t2,
    }
    np.savez_compressed(
        out / "mesh.npz",
        nodes=nodes * 1e-3,
        cells=tpl.cells,
        labels=tpl.labels,
        triangles=tpl.tris,
        surface_ids=tpl.ids,
        closure_copy=tpl.closure,
        vessel_end_nodes=tpl.vessel_end_nodes,
    )
    if venous_label:
        # the distal stub wall as its own passive label, in a second mesh file; the audit above
        # and ``mesh.npz`` keep the atrial labels
        labels_v, rec["venous_wall"] = MT.venous_wall_labels(tpl, venous_label)
        vol_c = (
            np.abs(
                np.einsum(
                    "ij,ij->i",
                    np.cross(
                        nodes[tpl.cells[:, 1]] - nodes[tpl.cells[:, 0]],
                        nodes[tpl.cells[:, 2]] - nodes[tpl.cells[:, 0]],
                    ),
                    nodes[tpl.cells[:, 3]] - nodes[tpl.cells[:, 0]],
                )
            )
            / 6.0
        )
        rec["venous_wall"]["label"] = int(venous_label)
        rec["venous_wall"]["volume_ml"] = float(vol_c[labels_v == venous_label].sum() * 1e-3)
        np.savez_compressed(
            out / "mesh_venous.npz",
            nodes=nodes * 1e-3,
            cells=tpl.cells,
            labels=labels_v,
            triangles=tpl.tris,
            surface_ids=tpl.ids,
            closure_copy=tpl.closure,
            vessel_end_nodes=tpl.vessel_end_nodes,
        )
    with open(out / "morph.json", "w") as fh:
        json.dump(G._jsonable(rec), fh, indent=1)
    if figures:
        from . import morph_figures

        morph_figures.render(tpl, nodes, tgt, out, case)
    return rec


def summarise(run_dir: Path, cases: list[str]) -> dict:
    """One row per case from the ``morph.json`` files (failures and missing runs are kept)."""
    rows = []
    for c in cases:
        p = Path(run_dir) / str(c) / "morph.json"
        if not p.exists():
            rows.append({"case": str(c), "status": "no result"})
            continue
        d = json.loads(Path(p).read_text())
        ds = d["distances_mm"]
        q = d["quality_morphed"]
        topo = d["topology"]
        row = {
            "case": str(c),
            "status": "ok",
            "contract_failed": d["contract"]["failed"],
            "contract_pass": not d["contract"]["failed"] and q["inverted_cells"] == 0,
            "inverted_cells": q["inverted_cells"],
            "min_dihedral_deg": q["min_dihedral_deg"],
            "mean_ratio_min": q["mean_ratio_min"],
            "mean_ratio_min_over_median": q["mean_ratio_min_over_median"],
            "volume_min_over_median": q["volume_min_over_median"],
            "lumped_min_over_median": q["lumped_min_over_median"],
            "fit_seconds": d["seconds"]["fit"],
            "total_seconds": d["seconds"]["total"],
            "rejected_steps": d["fit"]["rejected_steps"],
            "substitutions": topo["substitutions"],
            "unrepresented_target": [
                {"label": u["label"], "radius_mm": u["radius_mm"]}
                for u in topo["unrepresented_target"]
            ],
            "notes": topo["notes"],
            "target_laa_ml": topo.get("target_laa_ml"),
            "laa_clip": topo.get("laa_clip"),
            "pv_cuts_used": topo.get("target_pv_cuts_used"),
            "pv_mouths_found": topo.get("target_vein_mouths_found"),
            "coverage_rejected": d["coverage_status"]["rejected"],
        }
        for k in ("LV", "RV", "LA", "RA", "AO", "PA", "EPI"):
            row[f"{k}_fwd_p50"] = ds[k]["template_to_target"]["p50"]
            row[f"{k}_fwd_p95"] = ds[k]["template_to_target"]["p95"]
            row[f"{k}_fwd_max"] = ds[k]["template_to_target"]["max"]
            row[f"{k}_rev_p50"] = ds[k]["target_to_template"]["p50"]
            row[f"{k}_rev_p95"] = ds[k]["target_to_template"]["p95"]
            row[f"{k}_rev_max"] = ds[k]["target_to_template"]["max"]
        for k, v in d["volumes_ml"].items():
            row[f"{k}_vol_rel"] = v["rel_diff"]
        th = d["lv_wall_thickness_mm"]
        row["lv_thickness_mesh_p50"] = th["mesh_epi_nodes"]["p50"]
        row["lv_thickness_target_p50"] = th["target_at_mesh_nodes"]["p50"]
        row["lv_thickness_diff_p95"] = th["node_difference_abs"]["p95"]
        if "audit" in d:
            row["audit_failed"] = [
                k for k, v in d["audit"]["checks"].items() if v["status"] == "fail"
            ]
        rows.append(row)
    out = {"rows": rows}
    with open(Path(run_dir) / "summary.json", "w") as fh:
        json.dump(G._jsonable(out), fh, indent=1)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("target")
    a.add_argument("--case", required=True)
    a.add_argument("--schema", required=True)
    a.add_argument("--out", default=None)
    sm = sub.add_parser("summary")
    sm.add_argument("--run-dir", required=True)
    sm.add_argument("--cases", nargs="+", required=True)
    r = sub.add_parser("run")
    r.add_argument("--case", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--device", default="cuda:1")
    r.add_argument("--no-figures", action="store_true")
    r.add_argument(
        "--vessel-plan",
        nargs="?",
        const="conditioned",
        default=False,
        help="plan the pulmonary-vein mouths (morph_vessels); 'lite': plan without conditioning",
    )
    r.add_argument("--template", default=str(TEMPLATE), help="mesh.npz, or 'auto' (by aortic cut)")
    r.add_argument("--targets-dir", default=str(TARGETS))
    r.add_argument("--native-cuff-plan", type=Path, help="source-supported cuff anchor JSON")
    r.add_argument("--native-labels", type=Path, help="native canonical labels used for the plan")
    r.add_argument(
        "--venous-label",
        type=int,
        default=0,
        help="also write mesh_venous.npz with the distal vein/cava stub wall under this label",
    )
    r.add_argument(
        "--set", nargs="*", default=[], help="FitConfig overrides, name=value (Python literal)"
    )
    args = ap.parse_args(argv)
    if args.cmd == "summary":
        summarise(Path(args.run_dir), args.cases)
    elif args.cmd == "target":
        out = Path(args.out or TARGETS / args.case)
        G.build_target(args.case, args.schema, out)
    else:
        import ast

        over = {k: ast.literal_eval(v) for k, v in (kv.split("=", 1) for kv in args.set)}
        cfg = F.FitConfig(device=args.device, **over)
        rec = run_case(
            args.case,
            Path(args.out),
            cfg,
            figures=not args.no_figures,
            vessel_plan=args.vessel_plan,
            venous_label=args.venous_label,
            template_path=args.template if args.template == "auto" else Path(args.template),
            targets_dir=Path(args.targets_dir),
            native_cuff_plan=args.native_cuff_plan,
            native_labels=args.native_labels,
        )
        print(
            json.dumps(
                {k: rec[k] for k in ("case", "seconds", "contract", "quality_morphed")},
                default=float,
                indent=1,
            )
        )


if __name__ == "__main__":
    main()
