"""Prepare a fitted model with the pericardium-composition-v2 recipe (experimental).

Takes an existing prepared model (its ``ct_mr`` envelope supplies the restored background and the
source eligibility, its native case and saved frame supply the heart and the coronary template)
and writes a new immutable model with the v2 fat/film/sac envelope for both positions, the lifted
coronary network, ostial connectors and scenes. The timed core (``compose``) is the placed-heart
preparation: regional fat prior, GPU distance fields, coronary attachment, level field, film and
sac; compatibility volumes, interfaces and manifests are written afterwards.
"""

import argparse
import hashlib
import json
import time
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from scipy.spatial import cKDTree

from cardioforger.anatomy import coronary_calibre as calibre
from cardioforger.anatomy import coronary_v2 as C
from cardioforger.anatomy import pericardium_v2 as V
from cardioforger.anatomy.coronary_local_repair import repair_local_routes
from cardioforger.anatomy.model import (
    AnatomicalModel,
    _digest,
    default_fit_inputs,
    envelope_box,
)
from cardioforger.anatomy.native_layer import SURROUND_LABELS
from cardioforger.anatomy.pericardium import ContinuousEnvelope
from cardioforger.anatomy.vascular_audit import first_near_minimum
from cardioforger.core.hashing import file_sha256

STEP_M = 0.0005


class Clock:
    def __init__(self):
        self.rows = {}

    def __call__(self, name):
        clock = self

        class Timer:
            def __enter__(self):
                torch.cuda.synchronize()
                self.t = time.perf_counter()

            def __exit__(self, *exc):
                torch.cuda.synchronize()
                clock.rows[name] = clock.rows.get(name, 0.0) + time.perf_counter() - self.t

        return Timer()


def load_native(model):
    """Case, mesh parts, reference nodes and the saved source-frame positions."""
    from cardioforger.core.case import load_case
    from cardioforger.imaging.parts import MeshParts

    doc = model.document
    case_path = Path(model.context.spec["case"])
    if not case_path.is_absolute():
        case_path = model.context.path.parent / case_path
    case = load_case(case_path.parent, device="cuda:0")
    parts = MeshParts.from_case(case, {})
    reference = case.nodes.double()
    expected = doc["source_frame"]["source_frame_sha256"]
    paths = [Path(p) for p, h in doc["files"].items() if h == expected and Path(p).suffix == ".npz"]
    if len(paths) != 1:
        raise ValueError("Preparation needs the exact saved source frame")
    with np.load(paths[0]) as arrays:
        positions = torch.as_tensor(arrays["position"], dtype=torch.float64)
    return parts, reference, positions


FAT_PART = "scene:epicardial_fat"
"""Part id name of the mesh's simulated epicardial fat in the native raster."""


def native_raster(parts, positions, device="cuda:0"):
    """``raster`` for ``coronary_v2.ostium_connectors``: native part ids at the given nodes."""
    from cardioforger.imaging.frames import ImagingFrame
    from cardioforger.imaging.volume import VoxelGrid, rasterize_grid

    frame = ImagingFrame(
        time_s=0.0,
        positions_m=np.asarray(positions),
        vertex_ids=np.arange(parts.node_count),
        mesh_identity=parts.mesh_identity,
        source_identity="0" * 64,
    )

    def raster(low, high, step):
        shape = tuple(int(n) for n in np.ceil((high - low) / step))
        grid = VoxelGrid(tuple(low.tolist()), step, shape)
        return rasterize_grid(frame, parts, grid, device).part_id.cpu().numpy(), np.asarray(low)

    return raster


@dataclass(frozen=True)
class PlacedHeart:
    """The heart at one position: native mesh parts, reference nodes and the source-frame nodes."""

    parts: object
    reference_nodes_m: torch.Tensor
    positions_m: torch.Tensor
    frames_m: tuple = ()
    """Node positions of more frames of the beat (the coronary course is kept clear at each)."""


@dataclass(frozen=True)
class ChestField:
    """Restored source field of one position on the envelope box (``ContinuousEnvelope`` inputs).

    ``to_volume`` maps native metres to the volume's millimetres of this position;
    ``classes`` is the model document's class table (it names the classes the layers may
    displace)."""

    background: np.ndarray
    eligible: np.ndarray
    low: np.ndarray
    spacing_mm: float
    origin_mm: np.ndarray
    classes: dict
    to_volume: Callable


@dataclass(frozen=True)
class CoronaryTemplate:
    """Unlifted coronary network and the geometry the screen needs (``positions_m``,
    ``epicardial_triangles``, ``myocardium_cells``, ``cavity_LV/RV/LA/RA``)."""

    network: object
    context: dict


@dataclass
class CoronaryTree:
    """Lifted, screened network, ostial connectors and the recipe dictionary of the scene layer
    (``network`` and ``network_sha256`` are filled when it is written)."""

    network: object
    recipe: dict
    ostia: list
    layer: object


@dataclass
class Composition:
    envelope: ContinuousEnvelope
    tree: CoronaryTree
    report: dict
    fields: object


TREE_PROVENANCE = (
    "Source-bound synthetic coronary tree lifted into the epicardial fat bed "
    "(pericardium-composition-v2) with ostial connectors through the aortic root "
    "wall; approximating B-spline motion; no coronary flow or wall mechanics."
)


FALLBACK_RULES = (
    {"field_sigma_mm": 2.0, "junction_blend_mm": 0.0},
    {"field_sigma_mm": 4.0, "junction_blend_mm": 0.0},
    {"field_sigma_mm": 6.0, "junction_blend_mm": 0.0},
    {"field_sigma_mm": 0.0, "junction_blend_mm": 4.0},
    {"field_sigma_mm": 2.0, "junction_blend_mm": 4.0},
)
"""The lifts that ``lift_and_screen`` tries, in turn, when the first lift fails the screen
(``coronary_v2.lift_network``): the lift vectors smoothed in space (``field_sigma_mm``), the vector
of a shared end point decaying into its neighbours' (``junction_blend_mm``), both."""
FALLBACK_REPAIR_STEPS = 24
FALLBACK_MIN_GAIN_M = 1e-5
"""Steps of the local repair inside the fallback: it goes on while a step lowers the wall-deficit
sum of the score by at least ``FALLBACK_MIN_GAIN_M`` (counts first), up to
``FALLBACK_REPAIR_STEPS``; the first lift keeps the six steps it always had."""


def lift_and_screen(template, parts, reference_m, context, recipe, surface, audit, *, clock=None):
    """The coronary lift of a template and its screen: ``C.lift_network``, ``C.repair_network``,
    the screen, and, when it still fails, ``repair_local_routes``. ``surface`` is the epicardial
    surface (``query(points, feature_normals=True)``: the GPU surface of the fit, or the CPU
    ``SurfaceDistance`` of the build's check), ``audit`` the screen on a network. Returns ``(lifted,
    lift record, verdict, tree network, takeoffs, takeoff record)``; the caller refuses a verdict
    that is not ``verified_limited``.

    When that lift and its local repair fail the screen, the lift is redone with each of
    ``FALLBACK_RULES`` in turn (each with the longer local repair and its own screen); the first
    that passes is returned and ``lift["fallback"]`` says so (the rule, the verdict it replaced and
    the largest change of any point against the first lift). A tree that the first lift passes is
    never touched: no model changes. If none passes, the first result is returned (the refusal is
    that of the lift as it always was), with the tries recorded."""
    clock = clock or (lambda name: nullcontext())  # the CPU check needs no CUDA clock
    height = C.SurfaceHeight(surface)
    tree_network, takeoffs = C.split_takeoffs(template.network)
    with clock("coronary_lift"):
        takeoff_record = C.check_takeoffs(takeoffs, parts, reference_m)

    def attempt(rule):
        with clock("coronary_lift"):
            if rule:
                lifted, lift = C.lift_network(tree_network, height, context, recipe, **rule)
            else:
                lifted, lift = C.lift_network(tree_network, height, context, recipe)
            lifted, repair = C.repair_network(lifted, height)  # no-op when the screen is met
            if repair["passes"]:
                lift["clearance_repair"] = repair
        with clock("geometry_screen_gate"):
            verdict = audit(lifted)
            if verdict["status"] != "verified_limited":
                longer = (
                    {"max_steps": FALLBACK_REPAIR_STEPS, "min_gain_m": FALLBACK_MIN_GAIN_M}
                    if rule
                    else {}
                )
                lifted, local, verdict = repair_local_routes(
                    lifted, tree_network, verdict, surface, audit, takeoffs, **longer
                )
                lift["local_screened_clearance_repair"] = local
        return lifted, lift, verdict

    first = attempt(None)
    if first[2]["status"] == "verified_limited":
        return (*first, tree_network, takeoffs, takeoff_record)
    attempts = [(None, *first)]
    minima = first[2]["wall_clearance_minima"]
    fallback = {
        "replaced_verdict": {
            "worst_wall_clearance_mm": min(v["clearance_m"] for v in minima.values()) * 1e3,
            "crossings": [
                [x["segments"], x["min_centreline_distance_m"] * 1e3]
                for x in first[2]["nonjunction_near_centreline_crossings"]
            ],
            "inside_native_myocardium_samples": first[2]["inside_native_myocardium_samples"],
        },
        "tries": [],
        "used_rule": None,
    }
    for rule in FALLBACK_RULES:
        lifted, lift, verdict = attempt(rule)
        attempts.append((rule, lifted, lift, verdict))
        tried = verdict["wall_clearance_minima"]
        fallback["tries"].append(
            {
                **rule,
                "status": verdict["status"],
                "local_repair_steps": len(lift.get("local_screened_clearance_repair", [])),
                "worst_wall_clearance_mm": min(v["clearance_m"] for v in tried.values()) * 1e3,
                "crossings": [
                    [x["segments"], x["min_centreline_distance_m"] * 1e3]
                    for x in verdict["nonjunction_near_centreline_crossings"]
                ],
            }
        )
        if verdict["status"] == "verified_limited":
            fallback["used_rule"] = rule
            fallback["max_change_against_the_first_lift_mm"] = 1e3 * max(
                float(
                    np.linalg.norm(
                        np.asarray(e.points_m) - np.asarray(first[0].segments[k].points_m), axis=1
                    ).max()
                )
                for k, e in lifted.segments.items()
            )
            lift["fallback"] = fallback
            return lifted, lift, verdict, tree_network, takeoffs, takeoff_record
    # the last rule: the calibre of tubes that miss the wall clearance alone by a hair
    wall_only = [a for a in attempts if calibre.wall_only(a[3])]
    if wall_only:
        rule, lifted, lift, verdict = first_near_minimum(
            wall_only, lambda a: calibre.worst_deficit_m(a[3])
        )
        adapted, result, record = calibre.adapt(
            lifted, height, verdict, audit, float(default_fit_inputs()["heart_scale"])
        )
        record["follows_the_position_rule"] = rule
        fallback["calibre_adaptation_tried"] = {k: v for k, v in record.items() if k != "segments"}
        if adapted is not None:
            fallback["used_rule"] = {"calibre_adaptation": True, "after": rule}
            fallback["max_change_against_the_first_lift_mm"] = 1e3 * max(
                float(
                    np.linalg.norm(
                        np.asarray(e.points_m) - np.asarray(first[0].segments[k].points_m), axis=1
                    ).max()
                )
                for k, e in adapted.segments.items()
            )
            lift["fallback"] = fallback
            lift["calibre_adaptation"] = record
            return adapted, lift, result, tree_network, takeoffs, takeoff_record
    first[1]["fallback"] = fallback
    return (*first, tree_network, takeoffs, takeoff_record)


def native_clearance_fields(parts, frames, device):
    """Return a field builder for one fixed set of native frames.

    The rest checks before and after clearing use the same native parts, frame
    and box. Retain one box within this pair only. A new tree or placement gets
    its own builder, and a changed box always rasterizes again.
    """
    from cardioforger.imaging.parts import part_ids

    surround_ids = [part_ids()[str(label)] for label in SURROUND_LABELS if str(label) in part_ids()]
    # the simulated epicardial fat of a CT whole-model heart is the bed the tubes lie in,
    # not heart to keep them clear of (a mesh without it has no such part)
    if FAT_PART in part_ids():
        surround_ids.append(part_ids()[FAT_PART])

    @lru_cache(maxsize=1)
    def fields(box_low, box_high):
        low, high = np.asarray(box_low) - 0.012, np.asarray(box_high) + 0.012
        return [
            C.NativeClearance.from_raster(
                native_raster(parts, np.asarray(f), device),
                low,
                high,
                C.CLEARANCE_STEP_M,
                surround_ids,
                device=device,
            )
            for f in frames
        ]

    return fields


def clear_and_attach(
    parts,
    reference,
    positions,
    frames_m,
    lifted,
    lift,
    takeoffs,
    height,
    audit,
    recipe,
    *,
    device="cuda:0",
    refuse=True,
    detail=None,
    clear=True,
    template_network=None,
    clearance_fields=None,
):
    """The coronary course kept clear of the native heart, and the tube layer with its ostia.

    The template runs on a CT heart's epicardium; ``C.clear_native`` keeps the tubes out of this
    heart's root, cavities, myocardium and leaflets at the source frame ``positions`` and the
    extra frames of the beat ``frames_m`` (node positions, native metres), ``C.repair_network``
    finishes the screen, ``audit`` screens the cleared network, the ostial connectors open the root
    wall and ``C.tree_checks`` reports per tree what still lies inside a native part beyond its
    ostial opening. ``lift`` (the lift record) gets ``clearing`` (and ``clearing_repair``).
    ``refuse`` False returns a failed screen's verdict instead of raising (the build-time check
    of the coronary QA reads it). ``device`` is that of the native rasters and clearance fields
    (the fit: CUDA; the build-time check: CPU). Returns ``(lifted, verdict, layer, tree_recipe,
    ostia, tree_checks)``; ``detail`` (a list) receives the records of the samples
    ``C.tree_checks`` counts. ``template_network``: the template's tree network (the lift's third
    result) for the local repair of a cleared screen that fails; None leaves the failure as it is.
    With clear=False the checks measure the lifted tree before clearing and repair.
    Supply clearance_fields only for the same fixed native frames across both QA passes."""
    from cardioforger.imaging.parts import part_ids
    from cardioforger.imaging.scene.coronary_tree import FORMAT_V2, CoronaryTreeLayer

    fingerprint = hashlib.sha256(reference.cpu().numpy().tobytes()).hexdigest()
    draft = {
        "format": FORMAT_V2,
        "network": "",
        "network_sha256": "",
        "reference_sha256": fingerprint,
        "plaque": [],
        "ostia": [],
        "provenance": TREE_PROVENANCE,
    }

    def build_layer(network):
        return CoronaryTreeLayer.from_network(parts, reference.cpu(), draft, network)

    # the template runs on a CT heart's epicardium: keep the tubes out of this heart's
    # root, cavities and myocardium at the source frame and the extra frames of the beat
    frames = [positions, *frames_m]
    start = build_layer(lifted)
    box_low, box_high = C.proximal_box(start, frames)
    if clearance_fields is None:
        clearance_fields = native_clearance_fields(parts, frames, device)
    clearances = clearance_fields(tuple(box_low), tuple(box_high))
    if clear:
        lifted, clearing = C.clear_native(lifted, build_layer, frames, clearances, height)
        lift["clearing"] = clearing
        lifted, repair = C.repair_network(lifted, height)  # no-op when the screen is met
        if repair["passes"]:
            lift["clearing_repair"] = repair
    verdict = audit(lifted)
    if verdict["status"] != "verified_limited" and clear and template_network is not None:
        # the clearing moves the tubes again: what it leaves at the screen's limit (a pair of
        # vessels 0.28 mm apart after the local repair had put them at 0.30) is repaired by the
        # same local repair as after the lift, with the same screen
        lifted, steps, verdict = repair_local_routes(
            lifted, template_network, verdict, height.surface, audit, takeoffs
        )
        lift["post_clearing_local_repair"] = steps
    if verdict["status"] != "verified_limited" and refuse:
        raise ValueError("Cleared coronary geometry screen failed: " + json.dumps(verdict))
    lifted.metadata["geometry_screen"] = verdict
    layer = build_layer(lifted)
    root_ids = [part_ids()["lumen:LV"], part_ids()["40"]]
    ostia = C.ostium_connectors(
        layer,
        SimpleNamespace(positions_m=positions),
        native_raster(parts, positions.numpy(), device),
        recipe,
        root_ids,
        takeoffs=takeoffs,
    )
    tree_recipe = {**draft, "ostia": ostia}
    layer = CoronaryTreeLayer.from_network(parts, reference.cpu(), tree_recipe, lifted)
    return (
        lifted,
        verdict,
        layer,
        tree_recipe,
        ostia,
        C.tree_checks(layer, frames, clearances, ostia, detail=detail),
    )


class SimulatedFatWithoutSac(ValueError):
    """A heart with mesh fat (label 2001) given without its fixed sac."""


def compose_placed_heart(
    heart: PlacedHeart,
    chest: ChestField,
    template: CoronaryTemplate,
    *,
    fat_volume_ml=None,
    recipe=None,
    device="cuda:0",
    clock=None,
    screen=None,
    regional_fat_share=None,
    sleeves=None,
    sac=None,
):
    """Pericardial and pericoronary composition of one placed heart; writes no file.

    ``sac``: the fixed sac of a case that comes with one (``fixed_sac.level_fields`` arrays of the
    chest field's box: ``inner_mm``, ``sheet`` and the sac record). The envelope is then the
    simulation's sac (``fixed_sac.build_envelope``): no regional fat, no pocket fill, no cuff, no
    gain solved; the only fat the model adds is a bed around the coronary tubes inside the drawn
    sac.

    ``fat_volume_ml`` is the fat volume the preparation must meet within the recipe tolerance
    (None: the recipe default, 66 mL for s0011); ``recipe`` a loaded v2 recipe (None: the packaged
    one); ``screen`` an optional ``GpuScreen`` of the template kept between calls. Returns a
    ``Composition``: the ``ContinuousEnvelope`` (level field and fluid weight) at the chest
    field's position, the ``CoronaryTree`` and a report with the achieved volumes and timings.

    ``regional_fat_share`` (region name of ``pericardium_v2.REGIONS`` -> share of the fat volume, as
    a chest asset measures it on its own CT inside the pericardium) sets the regional pattern; the
    swellings are counted inside each region's share. None: the recipe's regional ratios (the
    ImageCAS fallback).

    ``sleeves``: ``pericardium_v2.sleeve_cells`` volumes (cells of the chest field's box), one per
    vessel with the arc length of its pericardial reflection; the envelope encloses the heart and
    these vessel parts together (None: the heart solid alone, as before).
    """
    # the one source of cardiac fat is the mesh's label 2001 (the simulated fat of a CT whole-model
    # heart). A heart that has it is composed on its fixed sac only: the model adds no regional
    # layer, closing or cuff over it. A heart without it (the Karlsruhe reference heart) takes
    # the regional model fat below.
    if bool((heart.parts.labels == V.FAT).any()) and sac is None:
        raise SimulatedFatWithoutSac(
            "the heart mesh carries simulated fat (label 2001) and no fixed sac (sac_field.npz) "
            "was given: its fat is the mesh's own and the model lays no fat over it"
        )
    import cupy

    from cardioforger.anatomy.vascular_audit_gpu import GpuScreen, audit_network_gpu
    from cardioforger.imaging.scene.epicardium import (
        epicardial_surface,
        groove_indicators,
    )

    recipe = recipe or V.load_recipe()
    clock = clock or Clock()
    dev = torch.device(device)
    with torch.cuda.device(dev), cupy.cuda.Device(dev.index or 0):
        parts, reference, positions = heart.parts, heart.reference_nodes_m, heart.positions_m
        spacing, to_volume = chest.spacing_mm, chest.to_volume

        def to_idx(p_mm):
            return (np.asarray(p_mm) - chest.origin_mm) / spacing - chest.low

        with clock("fat_prior_regional"):
            surface = epicardial_surface(parts, reference)
            grooves = groove_indicators(parts, surface, reference)
            area = V.epicardial_area_cm2(surface, reference)
            vertex_native = reference[surface.vertex_ids].cpu().numpy()
            vertex_mm = to_volume(vertex_native)
            _, _w, extra, _ = V.vertex_thickness_mm(parts, surface, grooves, reference, recipe)
            lv_weight = (
                ((extra["side"] == 0).double() * (1 - torch.maximum(extra["av"], extra["iv"])))
                .cpu()
                .numpy()
            )
        ratio = recipe.area_ratio(area)
        spec = recipe.reference_spec(ratio)

        with clock("screen_structures"):
            screen = screen or GpuScreen(template.context, device)
        context = C.Context(vertex_native, lv_weight)
        height = C.SurfaceHeight(screen.surface)
        lifted, lift, verdict, tree_network, takeoffs, takeoff_record = lift_and_screen(
            template,
            parts,
            reference.cpu().numpy(),
            context,
            recipe,
            screen.surface,
            lambda network: audit_network_gpu(network, template.context, screen),
            clock=clock,
        )
        if verdict["status"] != "verified_limited":
            raise ValueError("Lifted coronary geometry screen failed: " + json.dumps(verdict))
        lifted.metadata["geometry_screen"] = verdict

        with clock("coronary_attachment"):
            lifted, verdict, layer, tree_recipe, ostia, tree_checks = clear_and_attach(
                parts,
                reference,
                positions,
                heart.frames_m,
                lifted,
                lift,
                takeoffs,
                height,
                lambda network: audit_network_gpu(network, template.context, screen),
                recipe,
                template_network=tree_network,
            )
            frames = [positions, *heart.frames_m]
            frame = SimpleNamespace(positions_m=positions)
            native, points, radius, wall, arc, name = C.tree_arrays(layer, frame, to_volume, STEP_M)

            def cuff_for(scale):
                return C.cuff_samples(
                    native,
                    points,
                    radius,
                    wall,
                    arc,
                    name,
                    context,
                    recipe,
                    height,
                    to_volume,
                    scale,
                )

        target_ml = recipe.default_fat_volume_ml if fat_volume_ml is None else float(fat_volume_ml)
        hard = V.report_regions(parts, surface, reference).cpu().numpy()
        vertex_tree = cKDTree(vertex_mm)
        cuff = {"scale": 1.0}
        cuff["centres"], cuff["outer"] = cuff_for(1.0)

        def envelope_for(regions_mm, final=True):
            # A fat budget below what the swellings need thins their margin (floor kept) instead
            # of failing; the scale used is reported.
            for scale in [x for x in (1.0, 0.6, 0.35, 0.15, 0.0) if x <= cuff["scale"]]:
                if scale != cuff["scale"]:
                    cuff["scale"] = scale
                    cuff["centres"], cuff["outer"] = cuff_for(scale)
                try:
                    return _envelope_pass(regions_mm, final)
                except V.SwellingExceedsTarget:
                    if scale == 0.0:
                        raise
            raise AssertionError("unreachable")

        def _envelope_pass(regions_mm, final):
            thickness, *_ = V.vertex_thickness_mm(
                parts, surface, grooves, reference, recipe, regions_mm
            )
            with clock("gpu_distance_fields"):
                fields = V.prepare_fields(
                    chest.background,
                    spacing,
                    to_idx(vertex_mm),
                    thickness.cpu().numpy(),
                    recipe,
                    spec,
                    sleeves,
                )
            with clock("cuff_and_level"):
                return V.build_envelope(
                    chest.background,
                    chest.eligible,
                    chest.low,
                    spacing,
                    None,
                    None,
                    recipe,
                    fat_volume_ml=target_ml,
                    area_ratio=ratio,
                    cuff=(to_idx(cuff["centres"]), cuff["outer"]),
                    expand_codes=V.expansion_codes(chest.classes),
                    fields=fields,
                    close_envelope=final,
                )

        pattern = None
        if sac is not None:
            from cardioforger.anatomy import fixed_sac as FS

            samples = {}
            for i, f in enumerate(frames):
                _n, pts, rad, wal, _a, nm = C.tree_arrays(
                    layer, SimpleNamespace(positions_m=f), to_volume, STEP_M
                )
                samples[i] = (pts, rad, nm)
                wall_mm = float(np.mean(wal))
            with clock("fixed_sac_envelope"):
                # mesh fat + coronary bed: the one fat construction of a heart with a sac
                envelope, sac_report, n_bed = FS.mesh_fat_and_coronary_bed(
                    chest, sac, samples, to_idx, wall_mm, recipe
                )
            sac_report["bed_spheres"] = n_bed
            sac_report["coronary_against_sac"] = FS.coronary_outside(
                sac["inner_mm"], sac["sheet"], samples, to_idx, STEP_M * 1e3
            )
            sac_report["coronary_frames"] = len(frames)
            sac_report["sac_record"] = sac["record"]
            fields = None
            report = {
                "policy": V.POLICY,
                "recipe_sha256": recipe.sha256,
                "area_ratio": ratio,
                "fat_gain": None,
                "fat_volume_target_ml": None,
                "fat_volume_calibration_ml": sac_report["coronary_bed_fat_ml"],
                "fat_volume_relative_error": None,
                "pericoronary_swelling_added_ml": 0.0,
                "envelope_closing_mm": 0.0,
                "envelope_pocket_fat_ml": 0.0,
                "occupied_volume_ml": sac_report["occupied_volume_ml"],
                "fluid_scale_mm": FS.DEPTH_MM,
                "fixed_sac": sac_report,
                "timings_s": {},
            }
        elif regional_fat_share is None:
            envelope, fields, report = envelope_for(None)
        else:
            with clock("regional_pattern"):
                regions, _ = V.regions_for_shares(
                    parts, surface, grooves, reference, recipe, regional_fat_share
                )
            envelope, fields, report = envelope_for(regions, final=False)
            # Second pass: the swellings (about their cross-section) lie in the regions of their
            # vessels and count inside those regions' shares.
            with clock("regional_pattern"):
                weight = np.zeros(len(V.REGIONS))
                sphere_region = hard[vertex_tree.query(cuff["centres"])[1]]
                good = sphere_region >= 0
                np.add.at(weight, sphere_region[good], cuff["outer"][good] ** 2)
                swelling = (
                    report["pericoronary_swelling_added_ml"] * weight / max(weight.sum(), 1e-9)
                )
                want = np.array([regional_fat_share.get(n, 0.0) for n in V.REGIONS], float)
                want = want / want.sum() * target_ml
                layer_ml = np.maximum(want - swelling, 0.05 * want)
                regions, achieved = V.regions_for_shares(
                    parts,
                    surface,
                    grooves,
                    reference,
                    recipe,
                    dict(zip(V.REGIONS, (layer_ml / layer_ml.sum()).tolist(), strict=True)),
                )
            envelope, fields, report = envelope_for(regions)
            pattern = {
                "requested_share": dict(zip(V.REGIONS, (want / want.sum()).tolist(), strict=True)),
                "layer_share_after_swelling": dict(
                    zip(V.REGIONS, (layer_ml / layer_ml.sum()).tolist(), strict=True)
                ),
                "swelling_ml_by_region": dict(zip(V.REGIONS, swelling.tolist(), strict=True)),
                "nominal_mm": regions,
                "mesh_layer_share": achieved,
            }
    report.update(
        {
            "epicardial_area_cm2": area,
            "lift": lift,
            "coronary_tree_checks": tree_checks,
            "coronary_clearing": lift["clearing"],
            "coronary_lift": {
                "rule": "first lift"
                if "fallback" not in lift
                else (f"fallback: {lift['fallback']['used_rule']}"),
                "lift_mm": lift["lift_mm"],
                "local_repair_steps": len(lift.get("local_screened_clearance_repair", [])),
                "post_clearing_local_repair_steps": len(lift.get("post_clearing_local_repair", [])),
                "fallback": lift.get("fallback"),
                "calibre_adaptation": lift.get("calibre_adaptation"),
            },
            "geometry_screen": verdict,
            "cuff": {
                "spheres": len(cuff["centres"]),
                "margin_scale": cuff["scale"],
                "outer_radius_mm_mean": float(np.mean(cuff["outer"])),
            },
            "ostia": [e["segment"] for e in ostia],
            "device": str(dev),
            "regional_pattern": pattern,
        }
    )
    if takeoffs:
        report["ostial_takeoffs"] = {
            "declaration": C.TAKEOFF_DECLARATION,
            "checked_in_lumen_and_wall": takeoff_record,
        }
    report["timings_s"].update(clock.rows)
    report["timings_total_composition_s"] = float(sum(clock.rows.values()))
    lifted = C.with_takeoffs(lifted, takeoffs, template.network.junctions)
    return Composition(envelope, CoronaryTree(lifted, tree_recipe, ostia, layer), report, fields)


def write_tree(tree, workdir, context):
    """Write the network and the scene recipe of a ``CoronaryTree``; returns the recipe path."""
    workdir = Path(workdir)
    tree.network.save(workdir / "network", context=context)
    network_file = workdir / "network" / "vascular.json"
    recipe = {
        **tree.recipe,
        "network": str(network_file),
        "network_sha256": file_sha256(network_file),
    }
    path = workdir / "coronaries.json"
    path.write_text(json.dumps(recipe, indent=2) + "\n")
    return path, recipe


def chest_field(model, position="ct_mr"):
    """``ChestField`` of a prepared model's position (the restored source envelope box)."""
    doc = model.document
    env = model.envelope(position)
    return ChestField(
        np.asarray(env.background),
        np.asarray(env.eligible),
        np.asarray(env.low),
        doc["grid"]["spacing_mm"],
        np.asarray(doc["grid"]["origin_mm"]),
        doc["classes"],
        lambda p_m: model.native_to_volume(np.asarray(p_m), position),
    )


def coronary_template(network_path):
    from cardioforger.anatomy.vascular import VascularNetwork

    manifest = json.loads(Path(network_path).read_text())
    with np.load(Path(network_path).parent / manifest["geometry"]) as arrays:
        context = {
            k.removeprefix("context_"): arrays[k] for k in arrays.files if k.startswith("context_")
        }
    return CoronaryTemplate(VascularNetwork.load(network_path), context)


def bake(model, position, owner, output):
    """Compatibility volume of one position: the source volume with the owner's box rendered."""
    volume = np.array(model.volume(position))
    box = envelope_box(owner, volume.shape)
    cells = torch.as_tensor(
        np.indices(owner.background.shape, dtype=np.float32).reshape(3, -1).T
        + np.asarray(owner.low, np.float32),
        device="cuda",
    )
    codes = np.empty(len(cells), np.uint16)
    for start in range(0, len(cells), 1 << 20):
        codes[start : start + (1 << 20)] = (
            owner.torch_query(cells[start : start + (1 << 20)]).cpu().numpy().astype(np.uint16)
        )
    before = volume[box].copy()
    volume[box] = codes.reshape(owner.background.shape)
    path = output / (position + ".npy")
    np.save(path, volume)
    changed = before != volume[box]
    return path, {
        "changed_voxels": int(changed.sum()),
        "changed_volume_ml": float(
            changed.sum() * model.document["grid"]["spacing_mm"] ** 3 / 1000
        ),
    }


def prepare(
    model_path,
    output,
    *,
    recipe_path=None,
    network_path=None,
    fat_volume_ml=None,
    regional_fat_share=None,
):
    """File-writing wrapper of ``compose_placed_heart``: a new immutable model directory."""
    from cardioforger.anatomy.pericardium_prepare import export_interfaces
    from cardioforger.imaging.scene.layer import model_default_scene

    model = AnatomicalModel.load(model_path)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    recipe = V.load_recipe(recipe_path)
    doc = json.loads(json.dumps(model.document))
    doc.pop("identity")
    if network_path is None:
        network_path = Path(doc["default_scenes"]["ct_mr"]).parent / "network" / "vascular.json"
    parts, reference, positions = load_native(model)
    clock = Clock()
    template = coronary_template(network_path)
    composition = compose_placed_heart(
        PlacedHeart(parts, reference, positions),
        chest_field(model, "ct_mr"),
        template,
        fat_volume_ml=fat_volume_ml,
        recipe=recipe,
        clock=clock,
        regional_fat_share=regional_fat_share,
    )
    envelope, report = composition.envelope, composition.report
    with clock("write_tree"):
        recipe_file, recipe_json = write_tree(composition.tree, output, template.context)
    with clock("second_position"):
        us = V.transport_owner(envelope, model.envelope("us"), V.expansion_codes(doc["classes"]))
    report["timings_s"].update(clock.rows)
    report["positions"] = {}
    for position, owner in (("ct_mr", envelope), ("us", us)):
        path, changed = bake(model, position, owner, output)
        owner_path = output / (position + "-pericardium.npz")
        owner.save(owner_path)
        doc["positions"][position].update(volume=str(path), pericardium=str(owner_path))
        report["positions"][position] = changed
    surfaces = output / "pericardial-interfaces.npz"
    context_offset = (np.asarray(doc["grid"]["origin_mm"]) - model.context.labels.origin_mm) / doc[
        "grid"
    ]["spacing_mm"]
    from dataclasses import replace

    export_interfaces(
        replace(envelope, low=envelope.low + context_offset, level_low=None),
        model.context,
        surfaces,
    )
    doc["pericardium"] = {
        **doc["pericardium"],
        "composition": V.POLICY,
        "composition_recipe": str(output / "pericardium_envelope_v2.json"),
        "interfaces": str(surfaces),
    }
    (output / "pericardium_envelope_v2.json").write_text(json.dumps(recipe.data, indent=2) + "\n")
    doc["attached_detail_specs"]["coronary_arteries"] = _digest(recipe_json)
    for position in ("ct_mr", "us"):
        source = model_default_scene(model, position)
        scene = json.loads(source.read_text())
        for entry in scene["layers"]:
            if entry["layer"] == "anatomy":
                entry["spec"]["model"] = "@prepared"
            elif entry["layer"] == "coronary_arteries":
                entry["spec"] = str(recipe_file)
            elif isinstance(entry.get("spec"), str) and (source.parent / entry["spec"]).exists():
                entry["spec"] = str((source.parent / entry["spec"]).resolve())
        target = output / ("scene-" + position + ".json")
        target.write_text(json.dumps(scene, indent=2) + "\n")
        doc["default_scenes"][position] = str(target)
    (output / "regeneration.json").write_text(json.dumps(report, indent=2) + "\n")
    doc["composition_v2"] = report
    doc["files"].update({str(p): file_sha256(p) for p in output.rglob("*") if p.is_file()})
    doc["identity"] = _digest(doc)
    target = output / "model.json"
    target.write_text(json.dumps(doc, indent=2) + "\n")
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--recipe", type=Path)
    parser.add_argument("--network", type=Path)
    parser.add_argument(
        "--fat-pattern", type=Path, help="JSON of regional fat shares (chest asset)"
    )
    parser.add_argument("--fat-volume-ml", type=float, help="fat volume target (recipe default)")
    args = parser.parse_args()
    print(
        prepare(
            args.model,
            args.output,
            recipe_path=args.recipe,
            network_path=args.network,
            fat_volume_ml=args.fat_volume_ml,
            regional_fat_share=json.loads(args.fat_pattern.read_text())["share"]
            if args.fat_pattern
            else None,
        )
    )


if __name__ == "__main__":
    main()
