"""The accommodation of the mediastinum inside the fit.

``accommodate`` is called once per position after the poses. It receives the vessel scene and the
chest classifier of that position, the placement, the swept heart (``SweptEnvelope``, read once by
the pose step) and the model grid, and ``inputs`` (``accommodation_inputs``: per position, the data
of the case that those do not carry, ``PositionInputs``). It returns an ``Accommodated``: the
objects the scene is built from (``AccommodatedVesselScene``, ``AccommodatedChest``), a per-frame
provider and the ``Built`` position that ``accommodation_store`` writes into the model.

Per position it builds the static map (one landmark for each of the six veins, its ostial station
onto the center of the base ring of the stub that the model leaves out, and the arterial ones as
before; a first map gives the arterial elbows and, where an elbow cannot be carried by that
landing, a second map is aimed at the nominal elbow), the plan of the joins (an elbow for each
artery, ``accommodation_join``; an entry tube for each vein, ``accommodation_entry``) and the
per-frame provider. The fit's ``SweptEnvelope`` supplies the swept heart.
"""

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from cardioforger.anatomy import accommodation as ac
from cardioforger.anatomy import accommodation_entry as ae
from cardioforger.anatomy import accommodation_join as aj
from cardioforger.anatomy import accommodation_prepare as prep
from cardioforger.anatomy.layered_scene import Transform, grid_clip_box


@dataclass
class PositionInputs:
    """What the accommodation needs of the case besides the seam's arguments (one per position;
    ``N`` native nodes, metres; chest frame in mm of the position unless stated).

    - ``patient``: ``accommodation_prepare.PatientFields.load(directory, device)``, the pinned
      patient descriptor (signed-distance fields of the CT structures and the pose's rigid and
      yielding sets on the CT grids, the eight ports' CT records: centerline ``position_mm``
      (S, 3), ``tangent`` (S, 3), ``station_mm`` (S,), ``radius_mm`` (S,)). Built offline by
      ``prepare_patient`` from the round-4 graph and bodies; the same for both positions.
    - ``vessel_layer``: ``VesselLayer`` of that graph and its bodies (patient CT frame).
    - ``native_layer``: ``NativeLayer`` of the source frame; ``classify`` takes native metres
      (M, 3) and returns int class codes (M,); ``box_m()`` its box.
    - ``ports``: ``{name: {"centre": (3,), "axis": (3,) unit outward normal, "radius": float lumen
      radius, "polygon": (K, 3) lumen polygon of the rim, "wall": float wall mm}}`` for the eight
      names ``aortic, pulmonary, svc, ivc, pv_rs, pv_ri, pv_ls, pv_li``.
    - ``tubes``: ``{name: {"tube": bool, "direction": (3,), "length_mm": float | None}}`` from
      ``accommodation_prepare.stub_tubes`` (arterial stub direction and length behind each rim).
    - ``rims``: ``accommodation_join.RimProvider`` (port sections of the native frame, the
      position's ``Transform``, wall and band thicknesses in mm, the source positions); ``at(None)``
      gives the source frame's ``RimFrame`` per arterial port, ``at(positions_m)`` those of a frame.
    - ``entries``: ``accommodation_entry.EntryProvider`` (the base rings of the left-out venous
      stubs and the cavity surfaces of the atria); ``at(None)`` gives the source frame's
      ``EntryFrame`` per vein, ``at(positions_m)`` those of a frame.
    - ``source_positions_m``: (N, 3) float64, native nodes of the source frame (0.204 s).
    - ``beat_positions_m``: list of about 16 (N, 3) arrays spread over the beat (the swept volume
      of the stubs); ``positions_at(time_s) -> (N, 3)``: nodes of the saved frame nearest that time.
    - ``drivers``: (D,) int array, epicardial and outer block-surface node indices
      (``AnatomyLayer._motion_drivers``) that drive the per-frame field.
    - ``classes``: the chest class table ``{"<code>": {"name": str, "category": str}}``
      (selects the yielding tissue)."""

    patient: Any
    vessel_layer: Any
    native_layer: Any
    ports: dict
    tubes: dict
    rims: Any
    entries: Any
    source_positions_m: np.ndarray
    beat_positions_m: list
    positions_at: Any
    drivers: Any
    classes: dict
    settings: Any = None
    join_settings: Any = None
    heart_data: Any = None
    """``vessel_tubes_build.heart_data``: with it the eight vessels at the heart base are tubes
    (``vessel_tubes_build``) instead of elbows and entry tubes."""
    section_radius_mm: Any = None
    tube_context: Any = None
    """``{"orphans": callable(graph, replaced, tube_vessels) -> fields,
    "aorta_collar_mm": float}``."""
    """Lumen section radius of the patient's bodies at every node of the graph (CT frame, NaN where
    unknown; ``vessel_tubes_sections``): the calibre the tubes take from the patient."""


@dataclass
class Built:
    """One position's accommodation as the fit built it: what ``accommodation_store`` writes."""

    frames: Any  # ``accommodation.AccommodationFrames``
    report: dict
    rims: Any  # ``accommodation_join.RimProvider``
    entries: Any  # ``accommodation_entry.EntryProvider``
    match_stations: dict
    heart: Any  # ``GridField`` of the simulated heart's envelope (chest mm, signed distance)
    rigid: Any  # ``GridField`` of the distance from rigid tissue
    anchors: Any  # zero-displacement anchors of the per-frame field (chest mm)
    rigid_of_patient: bool = False  # ``rigid`` is the patient descriptor's own field, clamped


@dataclass
class Accommodated:
    vessels: Any  # static ``AccommodatedVesselScene``
    chest: Any  # static ``AccommodatedChest``
    frame: Callable[[float], tuple[Any, Any]]
    """``frame(time_s) -> (vessels, chest)`` for the moving frames of the beat."""
    built: Built
    report: dict


class _Scene:
    """The two attributes ``heart_fields`` reads of a layered scene."""

    def __init__(self, native, transform):
        self.native, self.transform = native, transform


def _tube_step(position, inp, acc, problem, layer, placement, chest, grid, device):
    """The vessels at the heart base as tubes: ``vessel_tubes_build`` on the accommodated graph;
    returns the ``TubeSet`` and its record."""
    from cardioforger.anatomy import vessel_tubes_build as vb
    from cardioforger.anatomy.vessel_tubes_record import record_dict
    from cardioforger.anatomy.vessel_tubes_scene import TubeSet

    graph = acc.warp_graph(layer.graph)
    section = None
    if inp.section_radius_mm is not None:  # the body's own calibre, carried like the graph's radius
        sec = np.asarray(inp.section_radius_mm, np.float64)
        scale = graph.radius_mm / np.maximum(layer.graph.radius_mm, 1e-6)
        section = np.where(np.isfinite(sec), sec * scale, np.nan)
    airway = inp.patient.fields["airway"]
    inverse_chest = getattr(chest, "inverse", None)
    scene_chest = ac.AccommodatedChest(chest, acc, ac.yielding_codes(inp.classes), device)

    def airway_fn(points):
        y = acc.inverse(points).contiguous()
        return airway.sample(inverse_chest(y) if inverse_chest is not None else y)

    res = vb.build_tubes(
        inp.heart_data, placement, graph, grid, position, device,
        section_mm=section, rigid_fn=problem.rigid.sample, airway_fn=airway_fn,
        aorta_collar_mm=(inp.tube_context or {}).get("aorta_collar_mm"),
        artery_stations=(inp.tube_context or {}).get("artery_stations"),
        artery_collars_mm=(inp.tube_context or {}).get("artery_collars_mm"),
        class_fn=None
        if chest is None
        else (lambda points: scene_chest.classify(np.asarray(points, np.float32))),
        class_names=inp.classes,
    )  # fmt: skip
    tubes = TubeSet.from_result(res, inp.heart_data)
    orphans = (inp.tube_context or {}).get("orphans")
    if orphans is not None:
        tube_vessels = {n.split(":", 1)[1] for n in tubes.vessel_names}
        tubes.orphans, computed = orphans(layer.graph, tubes.replaced, tube_vessels)
        res["timings"]["orphans_computed"] = computed
    tubes.record = json.loads(json.dumps(record_dict(res), default=float))
    tubes.record["orphan_ml"] = {k: v[4] for k, v in tubes.orphans.items()}
    return tubes, tubes.record


RESERVE_LENGTH_MM = 18.0
"""How far beyond the port of a native vein root the patient's anatomy is kept off (the room of the
tube's start)."""
RESERVE_CLEARANCE_MM = 4.0
"""Wall and clearance added to the covering radius of the port for that room."""


def build_position(position, inp, *, placement, envelope, grid, device, chest=None):
    """Static map, plan and frames of one position; returns its ``Built``."""
    import time

    settings = inp.settings or ac.AccommodationSettings()
    cfg = inp.join_settings or aj.JoinSettings()
    timing, clock = {}, [time.perf_counter()]

    def lap(name):
        torch.cuda.synchronize()
        now = time.perf_counter()
        timing[name] = timing.get(name, 0.0) + now - clock[0]
        clock[0] = now

    transform = Transform.from_placement(placement)
    scene = _Scene(inp.native_layer, transform)
    lo, hi = prep.sim_box(scene.native, transform, device)
    lattice = prep.source_lattice(inp.patient, (lo, hi), settings)
    lap("lattice")
    swept = envelope.field(placement, grid, device)
    lap("swept_field")
    roots = (
        tuple(n for n in ae.VEIN_PORTS if f"root_{n}_length_m" in inp.heart_data)
        if inp.heart_data is not None and bool(inp.heart_data["native_roots"])
        else ()
    )
    reserved = []
    for n in roots:  # the room beyond the port of a native vein root (the tube starts there)
        c = np.asarray(inp.ports[n]["centre"], float)
        a = np.asarray(inp.ports[n]["axis"], float)
        a = a / np.linalg.norm(a)
        if a @ (c - np.asarray(inp.entries.at(None)[n].base, float)) < 0:
            a = -a
        poly = np.asarray(inp.ports[n].get("polygon_mm", [c]), float).reshape(-1, 3)
        cover = max(float(np.linalg.norm(poly - c, axis=1).max()), float(inp.ports[n]["radius"]))
        reserved.append((c, a, cover + RESERVE_CLEARANCE_MM, RESERVE_LENGTH_MM))
    heart = prep.heart_fields(scene, lattice, inp.source_positions_m, inp.beat_positions_m,
                              inp.ports, device, swept_field=swept, reserved=reserved)  # fmt: skip
    heart.ports = {p: {**inp.ports[p], **inp.tubes[p]} for p in inp.tubes}
    lap("heart_fields")
    layer = inp.vessel_layer
    ct = lambda pts: layer.classify(torch.as_tensor(pts, device=device).float())[0]  # noqa: E731
    rims = inp.rims.at(None)
    entries0 = inp.entries.at(None)
    lap("entries")
    # the veins: one landmark each, the ostial station onto the center of the base ring of the
    # stub that the model leaves out; the arteries as before (a first map gives the elbows and,
    # where an elbow cannot be carried by that landing, a second map is aimed at the nominal one)
    lm, record = prep.port_landmarks(inp.patient.ports(), inp.ports, inp.tubes, entries0,
                                     aim_station_mm=cfg.aim_station_mm,
                                     native_roots=roots)  # fmt: skip
    problem = prep.build_problem(inp.patient, heart, lm, lattice, settings)
    acc = ac.build(problem, settings, device)
    lap("map1")
    match = {p: record[p]["match_station_mm"] for p in record}
    tubes, tube_report, elbows = None, {}, {}
    if inp.heart_data is not None:
        # the vessels at the heart base are tubes: no elbows, no entry tubes, one map
        tubes, tube_report = _tube_step(
            position, inp, acc, problem, layer, placement, chest, grid, device
        )
        lap("tubes")
        plan = aj.JoinPlan({}, cfg, heart.obstacle, {})
    else:
        paths = prep.port_paths(
            layer.graph, acc.warp_graph(layer.graph), inp.patient.ports(), match
        )
        elbows = aj.elbow_targets({k: v for k, v in paths.items() if k in aj.ARTERIAL_PORTS},
                                  rims, ct, cfg)  # fmt: skip
        lap("elbow_targets")
        problem = None
        if any(t.aimed for t in elbows.values()):
            lm, record = prep.port_landmarks(
                inp.patient.ports(), inp.ports, inp.tubes, entries0,
                elbows=elbows, aim_station_mm=cfg.aim_station_mm,
            )  # fmt: skip
            aimed = [t for t in elbows.values() if t.aimed]
            free = np.concatenate(
                [
                    np.vstack(
                        [t.landing + f * (t.end - t.landing) for f in (0, 0.5, 1.0)]
                        + [t.end + 4.0 * t.direction]
                    )
                    for t in aimed
                ]
            )
            problem = prep.build_problem(inp.patient, heart, lm, lattice, settings,
                                         free_points_mm=free)  # fmt: skip
            acc = ac.build(problem, settings, device)
        problem = problem or prep.build_problem(inp.patient, heart, lm, lattice, settings)
        lap("map2")
        graph = acc.warp_graph(layer.graph)
        paths = prep.port_paths(layer.graph, graph, inp.patient.ports(), match)
        static = ac.AccommodatedVesselLayer(layer, acc, graph=graph)
        img = lambda pts: static.classify(torch.as_tensor(pts, device=device).float())[0]  # noqa: E731
        plan = aj.plan_joins({k: v for k, v in paths.items() if k in aj.ARTERIAL_PORTS}, rims,
                             elbows, ct, img, cfg, obstacle=heart.obstacle)  # fmt: skip
        plan.entries = ae.plan_entries({k: v for k, v in paths.items() if k in ae.VEIN_PORTS},
                                       entries0, ct, img, heart.obstacle, cfg)  # fmt: skip
        lap("plan_joins")
    anchors = ac.frame_anchors(heart.envelope, problem.rigid, acc.lattice, device)
    field = ac.FrameField(
        np.asarray(inp.source_positions_m), inp.drivers, anchors,
        lambda p: heart.envelope.sample(p), transform, device, rigid=problem.rigid,
    )  # fmt: skip
    lap("frame_field")
    stage = prep.build_coarse_stage(inp.patient, heart, (lo, hi), device)
    lap("coarse_stage")
    frames = ac.AccommodationFrames(
        acc,
        layer,
        float(grid["spacing_mm"]),
        field,
        plan,
        inp.rims,
        stage=stage,
        clip_mm=grid_clip_box(grid),
        entries=inp.entries,
        tubes=tubes,
    )
    report = {
        "method": "accommodation",
        "position": position,
        "steps_used": acc.audit["steps_used"],
        "coarse_stage": {
            "steps_used": stage.audit["steps_used"],
            "regularity_visible": stage.audit["regularity"]["visible"],
            "limit_flags": stage.limit_flags(),
            "max_displacement_mm": float(stage.forward_field.reshape(3, -1).norm(dim=0).max()),
        },
        "regularity_visible": acc.audit["regularity"]["visible"],
        "limit_flags": acc.limit_flags(),
        "ports": {n: p.record for n, p in plan.ports.items()},
        "entries": {n: p.record for n, p in plan.entries.items()},
        "join": {
            **{
                n: {
                    "status": "accommodation: elbow (criteria are measured by the audits, not by "
                    "the fit)",
                    "passing": False,
                    "stub_rim_centre_mm": [float(x) for x in inp.ports[n]["centre_mm"]],
                    "stub_radius_mm": float(inp.ports[n]["radius_mm"]),
                }
                for n in plan.ports
            },
            **{
                n: {
                    "status": "accommodation: entry tube into the atrium (criteria are measured by "
                    "the audits, not by the fit)",
                    "passing": False,
                    "base_ring_centre_mm": [float(x) for x in entries0[n].base],
                    "wall_mm": float(entries0[n].wall_mm),
                }
                for n in plan.entries
            },
        },
        "aimed_ports": sorted(n for n, t in elbows.items() if t.aimed),
        "entry_ports": sorted(plan.entries),
        "timing_s": timing,
    }
    if tubes is not None:
        report["join"] = {
            n: {
                "status": "vessel-tubes-v1: elastic centreline tube attached to the heart "
                "(criteria are measured by the audits, not by the fit)",
                "passing": False,
            }
            for n in tubes.names
        }
        report["tubes"] = tube_report
    return Built(
        frames, report, inp.rims, inp.entries, match, heart.envelope, problem.rigid, anchors,
        rigid_of_patient="yielding_distance" not in inp.patient.fields,
    )  # fmt: skip


def accommodate(position, *, placement, envelope, chest, grid, device, inputs):
    """The accommodation of one position; ``inputs`` is ``{position: PositionInputs}``."""
    inp = inputs[position]
    built = build_position(
        position,
        inp,
        placement=placement,
        envelope=envelope,
        grid=grid,
        device=device,
        chest=chest,
    )
    frames = built.frames
    yielding = ac.yielding_codes(inp.classes)
    scene, classifier = frames.vessel_scene(), frames.chest(chest, yielding)

    def frame(time_s):
        positions = inp.positions_at(float(time_s))
        return frames.vessel_scene(positions), frames.chest(chest, yielding, positions)

    return Accommodated(
        vessels=scene, chest=classifier, frame=frame, built=built, report=built.report
    )
