"""Valve leaflets of a CT-fitted heart (experimental): preparation, audit, circulation areas.

A CT-fitted heart has the rings (labels 34-37), the planar orifice disks (surfaces 171-174), the
arterial lumens (175, 178) and the cavity surfaces, but no leaflets, papillary muscles or chordae.
The production valve preparation builds everything from exactly those mesh items (the valve
frames, commissure positions and cusp centers follow from the disk rims and the neighboring
disks and chambers; the generated templates are scaled to each rim), so this module only calls it
on the CT case and changes no production code:

* ``prepare``: ``right_valves_prepare.prepare_right_valves(left=True)`` (the four ring-fit shells
  of the standard launch: mitral 2, tricuspid 3, aortic 3, pulmonary 3 leaflets, chordae of the
  mitral and tricuspid shells to generated supports and one native septal wall node), the
  ``prepare-passive-valves`` generation of the reduced valves (``valve_system.prepare_valve_system``
  with the CLI's options; the coarse-flow coupling and the seed stage need them) and the
  coarse-flow geometry (``coarse_flow_geometry``). Files: ``valves/``, ``ring-valves/``,
  ``coarse-flow.npz``, ``ct-valves.json``.
* ``right_valve_area_references``: the circulation settings' tricuspid and pulmonary reference
  areas follow the patient's orifice disks at the reference model's ratio (see there).
* ``geometry_report``: independent audit of the generated leaflets in the CT geometry
  (attachment, penetration of wall tissue, coaptation, lengths, aortic cusps against the sinuses).

Everything here is generated model anatomy on measured rings, not recovered leaflet anatomy.
"""

from __future__ import annotations

import argparse
import itertools
import json
import re
import shutil
import time
from pathlib import Path

import numpy as np

from cardioforger.components.ct_mesh import hull_sac, stage_reuse
from cardioforger.core.hashing import file_sha256

PRODUCER = "cardioforger.components.ct_mesh.valves (CT-mesh study driver)"
RECEIPT = "ct-valves.json"
SCHEMA = "ct-mesh-valves-v1"
VALVES = ("mitral", "tricuspid", "aortic", "pulmonary")
LEAFLET_COUNT = {"mitral": 2, "tricuspid": 3, "aortic": 3, "pulmonary": 3}
TISSUE_LABELS = (30, 31, 32, 33, 40)  # myocardium and arterial wall (rings 34-37 are separate)
RING_LABELS = {"mitral": 37, "tricuspid": 36, "aortic": 35, "pulmonary": 34}
# surfaces whose union bounds the blood: cavities and the arterial lumens
BLOOD_SURFACES = (130, 131, 132, 133, 175, 178)
# circulation settings' reference areas (cm2) that the right shells' ceilings are checked against
RIGHT_AREA_TAGS = {"tricuspid": "RavValveAreaRef", "pulmonary": "PulArtValveAreaRef"}


# --------------------------------------------------------------------------------------------
# preparation
# --------------------------------------------------------------------------------------------


def prepare_shells(case_dir, output, adjust, aortic_roll_deg, log=print):
    """The ring-fit shells of ``output/data`` with the tricuspid depth ladder: ``(manifest, depth
    record, level records)``. Without ``adjust["tricuspid"]["depth_ladder"]`` one level (the
    design as given); with it the first level of ``TRICUSPID_DEPTH_LADDER`` whose chords all route
    (``tricuspid_chordae``) is taken and a refused level's record is kept. When none routes the
    receipt gets the refusal with every level's record and the named
    ``TricuspidChordRouteError`` is raised."""
    from cardioforger.core.right_valves_prepare import prepare_right_valves
    from cardioforger.valves.right_valve_templates import TricuspidChordRouteError

    with (
        _semilunar_specs(adjust),
        _mitral_args(adjust.get("mitral")),
    ):
        levels = (adjust.get("tricuspid") or {}).get("depth_ladder", {}).get("levels") or [
            {"depth_factor": None, "design": (adjust.get("tricuspid") or {}).get("design")}
        ]
        tried = []
        for number, level in enumerate(levels):
            try:
                manifest = prepare_right_valves(
                    output / "data",
                    output / "ring-valves",
                    left=True,
                    aortic_roll_deg=aortic_roll_deg,
                    tricuspid_design=level["design"],
                )
            except TricuspidChordRouteError as error:
                # this level does not route: its record, then the next level (or the named
                # refusal with every level's record, not a bare traceback)
                shutil.rmtree(output / "ring-valves", ignore_errors=True)
                tried.append(_level_record(level, error))
                if number + 1 < len(levels):
                    log(f"tricuspid chord route refused at depth factor {level['depth_factor']}")
                    continue
                (output / RECEIPT).write_text(
                    json.dumps(
                        {
                            "schema": SCHEMA,
                            "producer": PRODUCER,
                            "case_dir": str(Path(case_dir).resolve()),
                            "adjustment": adjust or None,
                            "refusal": {
                                "gate": error.gate,
                                "error": str(error),
                                **error.numbers,
                                "depth_levels": tried,
                            },
                        },
                        indent=1,
                    )
                    + "\n"
                )
                raise
            tried.append(_level_record(level, None, manifest))
            break
        depth = {
            "ladder": TRICUSPID_DEPTH_LADDER_VERSION if len(levels) > 1 else None,
            "level_taken": levels[number]["depth_factor"],
            "papillary_depth_mm": (levels[number]["design"] or {}).get("papillary_depth_m", 0) * 1e3
            or None,
            "levels": tried,
            "relaxed": number > 0,
        }
    return manifest, depth, tried


def prepare(
    case_dir,
    output,
    *,
    aortic_roll_deg=None,
    adjust=None,
    closure_device=None,
    log=print,
    reuse_from=(),
):
    """Prepare shells, reduced valves and coarse-flow geometry of one pipeline case.

    ``case_dir`` is a pipeline case directory (``<case>/case/{case.npz,case.json}``); ``output``
    must not exist. Nothing is read from or written to the case directory. Returns the receipt.

    ``adjust`` (study inputs to the generators, e.g. chosen from the CT leaflets)
    is ``{"aortic": {"spec": {...}, "roll_deg": r}, "pulmonary": {"spec": {...}}}``: ``spec``
    entries override fields of the rounded semilunar template spec (``RoundedAorticSpec``,
    ``PULMONARY_SPEC``) that ``right_valve_templates.build_rounded_shell`` already accepts;
    ``roll_deg`` is its roll argument. ``"tricuspid": {"design": {...}}`` overrides entries of
    ``TRICUSPID_DESIGN`` (``prepare_right_valves(tricuspid_design=...)``) and
    ``"mitral": {"area_scale": k, "args": {...}}`` scales the mitral template area that
    ``build_mitral_shell`` takes from the fitted hinge (``args.mitral_area_m2``) and sets other
    ``shell_bench`` arguments of the mitral preset.
    Nothing else of the generators changes. ``scaled_adjustment`` derives all of them from the
    annulus sizes.

    ``closure_device`` (a CUDA device): the closure test of the semilunar shells
    (``valve_closure``, gate ``valve_shell_closure``) runs on the finished shells, its record is in
    the receipt (``closure``) pass or not, and a refused valve raises ``ValveClosureError`` after
    the receipt is written. Without a device the record says ``not_run``.

    ``reuse_from``: earlier valves folders (the ``output`` of an earlier run). The folder whose
    ``stage-piece.json`` records the key of this run's inputs (``valves_key``: the arrays and the
    content of the case, the adjustment, the roll, the closure device and the implementation) with
    its files unchanged is taken (``take_valves``): its files are linked or copied and the few that
    name the earlier run (``ct-valves.json``, ``right-valves.json``, ``valves.json`` and the case
    copy) are written again for this run's case. Otherwise the shells are made as below. The record
    ``stage-piece.json`` is written when the receipt is. A taken folder carries the earlier run's
    start pose (CUDA, equal to a recomputation only to the solver's run-to-run noise).
    """
    from cardioforger.core.case import load_case
    from cardioforger.flow.coarse_flow_geometry import (
        prepare_left_heart_boundaries_orifice_disks,
        save_coarse_flow_geometry,
    )
    from cardioforger.valves.passive_valves import PassiveValveOptions
    from cardioforger.valves.valve_system import prepare_valve_system

    source = Path(case_dir).resolve() / "case"
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    try:
        key = valves_key(source, adjust, aortic_roll_deg, closure_device)
        earlier, record, reasons = stage_reuse.find(reuse_from, "valves", key)
    except Exception as error:  # computing is always safe; the failure is the stage's own below
        key, earlier, reasons = None, None, [{"reason": f"unknown: no key: {error!r}"}]
    if earlier is not None:
        taken = take_valves(earlier, record, output, case_dir, log)
        if taken is not None:
            stage_reuse.write_record(
                output,
                "valves",
                key,
                stage_reuse.outputs_of(output, _files(output)),
                seconds=record["seconds_when_computed"],
                reused_from=earlier,
            )
            return taken
        reasons = [{"folder": str(earlier), "reason": "refused: a path of the earlier run"}]
    if reuse_from:
        log(f"valves computed: {reasons}")
    mechanics = output / "data/prepared/mechanics"
    mechanics.mkdir(parents=True)
    for name in ("case.npz", "case.json"):
        shutil.copyfile(source / name, mechanics / name)  # pinned copy: the shells' manifest hash
    started = time.perf_counter()
    adjust = adjust or {}
    if aortic_roll_deg is None:
        aortic_roll_deg = (adjust.get("aortic") or {}).get("roll_deg")
    manifest, depth, tried = prepare_shells(case_dir, output, adjust, aortic_roll_deg, log)
    log(f"ring-fit shells: {time.perf_counter() - started:.0f} s")
    # the start pose of the tricuspid shell (relaxed at zero pressure under the beat's own shell
    # dynamics; ``valve_start_pose``), CUDA like the beat's shell solve: without a device the
    # record says ``not_run`` and the shells keep their reference as start
    start_pose = {
        "status": "not_run",
        "reason": "no CUDA device given for the start-pose relaxation",
    }
    if closure_device is not None:
        from cardioforger.components.ct_mesh import valve_start_pose

        try:
            manifest, relaxed = valve_start_pose.relax(output, closure_device, log=log)
            start_pose = {"status": "applied", **relaxed}
        except valve_start_pose.StartPoseError as error:
            (output / RECEIPT).write_text(
                json.dumps(
                    {
                        "schema": SCHEMA,
                        "producer": PRODUCER,
                        "case_dir": str(Path(case_dir).resolve()),
                        "adjustment": adjust or None,
                        "refusal": {"gate": error.gate, "error": str(error), **error.numbers},
                    },
                    indent=1,
                )
                + "\n"
            )
            raise
    chordae = manifest["tricuspid"]["chordae"]["route_fallback"]
    if chordae["used"]:
        log(
            f"tricuspid chord route fallback ({chordae['rule']}): "
            + ", ".join(
                f"leaflet {c['leaflet']} {c['kind']} column {c['column']} to wall node "
                f"{c['wall_node']} ({c['distance_mm']:.1f} of {c['bound_mm']:.1f} mm)"
                for c in chordae["chords"]
            )
        )
    warnings = list(manifest["warnings"])
    for name in manifest["warnings"]:
        log(
            f"valve warning {name}: tricuspid hinge plan radius min over max "
            f"{manifest['hinge_shape']['tricuspid']['plan_radius_mm']['min_over_max']:.2f}"
        )
    if depth["relaxed"]:
        warnings.append(TRICUSPID_DEPTH_RELAXED_GATE)
        log(
            f"valve warning {TRICUSPID_DEPTH_RELAXED_GATE}: tricuspid papillary depth factor "
            f"{depth['level_taken']} ({depth['papillary_depth_mm']:.1f} mm) after "
            + ", ".join(
                f"{t['depth_factor']} refused ({t['reason']})" for t in tried if t["reason"]
            )
        )
    # the options of ``cardioforger prepare-passive-valves`` without --options
    options = PassiveValveOptions(
        kinematics="unilateral_columns", newton_iterations=12, contact_penalty_scale=4.0
    )
    reduced = prepare_valve_system(
        load_case(mechanics, device="cpu"), output / "valves", options=options
    )
    flow = prepare_left_heart_boundaries_orifice_disks(mechanics)
    save_coarse_flow_geometry(output / "coarse-flow.npz", flow)
    receipt = {
        "schema": SCHEMA,
        "producer": PRODUCER,
        "case_dir": str(Path(case_dir).resolve()),
        "case_npz_sha256": file_sha256(mechanics / "case.npz"),
        "aortic_roll_deg": aortic_roll_deg,
        "adjustment": adjust or None,
        "shells": "right_valves_prepare.prepare_right_valves(left=True): ring-valves/",
        "reduced_valves": "valve_system.prepare_valve_system with the prepare-passive-valves "
        "options (unilateral_columns, 12 Newton iterations, contact penalty 4): valves/",
        "coarse_flow": "prepare_left_heart_boundaries_orifice_disks: coarse-flow.npz",
        "ring_valves_sha256": manifest["files_sha256"],
        "reduced_valves_fingerprint": {v["name"]: v["fingerprint"] for v in reduced["valves"]},
        "coarse_flow_fingerprint": flow.fingerprint(),
        "wall_seconds": time.perf_counter() - started,
        "limits": "Generated model anatomy scaled to the measured rings and disks; no leaflet, "
        "papillary muscle or chorda was recovered from the CT. No wall-clearance certificate.",
        "closure": {"status": "not_run", "reason": "no CUDA device given for the closure test"},
        # report only (right-valves.json has them in full)
        "right_valve_records": {
            "hinge_shape": manifest["hinge_shape"],
            "tricuspid_chord_route_fallback": chordae,
            "tricuspid_depth": depth,
            "start_pose": start_pose,
            "warnings": warnings,
        },
    }
    refusal = None
    if closure_device is not None:
        from cardioforger.components.ct_mesh import valve_closure

        try:
            receipt["closure"] = valve_closure.closure_test(output, closure_device)
            done = receipt["closure"]
            log(f"closure test: {done['status']}, {done['seconds']:.0f} s")
        except valve_closure.ValveClosureError as error:
            receipt["closure"], refusal = error.numbers, error
    (output / RECEIPT).write_text(json.dumps(receipt, indent=1) + "\n")
    if refusal is not None:
        raise refusal
    if key is not None:
        stage_reuse.write_record(
            output,
            "valves",
            key,
            stage_reuse.outputs_of(output, _files(output)),
            seconds=round(time.perf_counter() - started, 2),
            reuse_record={"folders": reasons} if reuse_from else None,
        )
    return receipt


# ---------------------------------------------------------------------------- reuse


def _files(folder):
    """The relative names of every file below ``folder`` except the piece record."""
    return sorted(
        str(path.relative_to(folder))
        for path in Path(folder).rglob("*")
        if path.is_file() and path.name != stage_reuse.RECORD
    )


def valves_key(source, adjust, aortic_roll_deg, closure_device):
    """The content key of a valves folder: the case (arrays and content of ``case.json``), the
    adjustment and the roll (everything ``scaled_adjustment`` took from the calibre), the closure
    test and the card model it ran on, and the implementation."""
    from . import piece_reuse as reuse

    device = None
    if closure_device is not None:
        import torch

        device = torch.cuda.get_device_name(torch.device(closure_device))
    return reuse.make_key(
        "valves",
        {
            **stage_reuse.case_inputs(source),
            "adjust": adjust,
            "aortic_roll_deg": aortic_roll_deg,
            "closure_device_model": device,
            "implementation_sha256": stage_reuse.valves_implementation()["sha256"],
        },
    )


def _dump_like(text, value):
    """``value`` as JSON in the form of ``text`` (indent and final newline), or ``None`` when no
    form reproduces ``text``'s own value exactly."""
    original = json.loads(text)
    for indent in (1, 2, 4, None):
        for end in ("\n", ""):
            if json.dumps(original, indent=indent) + end == text:
                return json.dumps(value, indent=indent) + end
    return None


def take_valves(earlier, record, output, case_dir, log=print):
    """The valves folder ``earlier`` as ``output`` for the case ``case_dir``; its receipt, or
    ``None`` when a path of the earlier run remains in a JSON file or a file's form is not
    reproduced (the folder is then removed and the shells are made)."""
    earlier, output, case_dir = Path(earlier).resolve(), Path(output).resolve(), Path(case_dir)
    for relative in _files(earlier):
        if not relative.endswith(".json"):
            stage_reuse.link_or_copy(earlier / relative, output / relative)
    this = json.loads((case_dir / "case/case.json").read_text())
    mechanics = output / "data/prepared/mechanics"
    shutil.copyfile(case_dir / "case/case.json", mechanics / "case.json")
    earlier_case = json.loads((earlier / "data/prepared/mechanics/case.json").read_text())
    bound = {
        RECEIPT: ("case_dir", str(case_dir.resolve())),
        "ring-valves/right-valves.json": ("data", str(output / "data")),
    }
    for relative in _files(earlier):
        if not relative.endswith(".json") or relative == "data/prepared/mechanics/case.json":
            continue
        text = (earlier / relative).read_text()
        document = json.loads(text)
        if relative in bound:
            name, value = bound[relative]
            document[name] = value
        elif relative == "valves/valves.json":
            extras = {
                k: v
                for k, v in document["source_case"].items()
                if earlier_case.get(k, _MISSING) != v
            }
            document["source_case"] = {**this, **extras}
        # what is left of the earlier run, outside this run's own case metadata (which names its
        # baseline legitimately: the reused calibration)
        rest = {k: v for k, v in document.items() if k != "source_case"}
        if str(earlier.parent) in json.dumps(rest):
            log(f"valves of {earlier}: {relative} still names the earlier run; not taken")
            shutil.rmtree(output)
            return None
        rewritten = _dump_like(text, document)
        if rewritten is None:
            log(f"valves of {earlier}: {relative} has a form that is not reproduced; not taken")
            shutil.rmtree(output)
            return None
        (output / relative).parent.mkdir(parents=True, exist_ok=True)
        (output / relative).write_text(rewritten)
    log(f"valves taken from {earlier} (computed in {record['seconds_when_computed']:.0f} s)")
    return json.loads((output / RECEIPT).read_text())


_MISSING = object()


def _level_record(level, error, manifest=None):
    """Record of one depth level of the ladder: its factor, papillary depth, the fallback chords
    it needed (taken) or the reason it was refused."""
    record = {
        "depth_factor": level["depth_factor"],
        "papillary_depth_mm": (level["design"] or {}).get("papillary_depth_m", 0) * 1e3 or None,
        "reason": None,
    }
    if error is not None:
        record["reason"] = str(error)
        record["refusal"] = {"gate": error.gate, **error.numbers}
    else:
        chordae = manifest["tricuspid"]["chordae"]["route_fallback"]
        record["fallback_chords"] = chordae["used"]
    return record


def _semilunar_specs(adjust):
    """Context in which ``build_rounded_shell`` gets the ``spec`` overrides of ``adjust`` (the
    function takes ``spec`` and ``prepare_right_valves`` only does not forward it)."""
    from unittest import mock

    from cardioforger.valves import right_valve_templates as templates

    original = templates.build_rounded_shell

    def build(case, name, **kwargs):
        spec = (adjust.get(name) or {}).get("spec")
        if spec:
            kwargs["spec"] = {**(kwargs.get("spec") or {}), **spec}
        return original(case, name, **kwargs)

    return mock.patch.object(templates, "build_rounded_shell", build)


def _mitral_args(mitral):
    """Context for the mitral generator arguments of ``adjust["mitral"]``.

    ``area_scale`` multiplies the template area ``build_mitral_shell`` sets from the fitted hinge
    (``args.mitral_area_m2``; the hinge mapping takes the template back to the ring, so this barely
    changes the leaflets); ``template`` is a dict of ``mitral_template`` keyword arguments
    (``scale``: the leaflet lengths relative to Sakai 23.4 / 13.8 mm, default 0.85); ``args`` is a
    dict of other ``shell_bench`` arguments of the mitral preset (for example
    ``mitral_coaptation_band_m``, ``papillary_depth_m``). ``None`` or an empty dict: nothing
    changes.
    """
    from contextlib import nullcontext
    from unittest import mock

    mitral = mitral or {}
    scale, extra = mitral.get("area_scale"), mitral.get("args") or {}
    template = mitral.get("template") or {}
    if scale is None and not extra and not template:
        return nullcontext()
    from cardioforger.components import shell_bench

    original = shell_bench.default_args
    original_kwargs = shell_bench.mitral_template_kwargs

    class Args(type(original("mitral", "cpu"))):
        def __setattr__(self, key, value):
            if key == "mitral_area_m2" and scale is not None:
                value = value * scale
            super().__setattr__(key, value)

    def default_args(*args, **kwargs):
        plain = original(*args, **kwargs)
        scaled = Args()
        scaled.__dict__.update(plain.__dict__)
        for key, value in extra.items():
            if not hasattr(scaled, key):
                raise ValueError(f"Unknown mitral generator argument: {key}")
            scaled.__dict__[key] = value
        return scaled

    def template_kwargs(args):
        return {**original_kwargs(args), **template}

    from contextlib import ExitStack

    stack = ExitStack()
    stack.enter_context(mock.patch.object(shell_bench, "default_args", default_args))
    stack.enter_context(mock.patch.object(shell_bench, "mitral_template_kwargs", template_kwargs))
    return stack


# Equivalent diameters of the orifice disks of the reference heart (reference-audit.json, mm) and
# the plan size of the semilunar templates (RoundedAorticSpec 12.4 mm, PULMONARY_SPEC 12 mm radius)
REFERENCE_DIAMETER_MM = {"mitral": 32.0, "tricuspid": 37.5, "aortic": 23.7, "pulmonary": 24.9}
TEMPLATE_RADIUS_MM = {"aortic": 12.4, "pulmonary": 12.0}


# The CT default of the atrioventricular settings (measured on one-beat coupled runs of cases 375,
# 250 and 750; ct-mesh-cohort valves study): tricuspid design lengths x1.25 D/D_ref, chord anchors
# at 0.45 of the design depth; ``ct_aortic`` (case 375 only) puts the aortic cusps at CT heights.
TRICUSPID_SIZE = 1.25
TRICUSPID_DEPTH = 0.45
# The scaled pass of ``valves prepare --scaled-from`` tries these papillary-depth factors in order
# and takes the first at which every chord routes (``tricuspid_chordae``, at most two fallback
# chords): the default 0.45 is today's path, the later levels act only where it fails
# (tests/test_tricuspid_chord_route.py). An explicit ``--tricuspid-depth`` is not laddered.
TRICUSPID_DEPTH_LADDER = (0.45, 0.60, 0.75)
TRICUSPID_DEPTH_LADDER_VERSION = "tricuspid-depth-ladder-v1"
TRICUSPID_DEPTH_RELAXED_GATE = "tricuspid_depth_relaxed"
CT_AORTIC_CASES = ("375",)


def semilunar_adjustment(name, diameter_mm, ct_aortic=False):
    """``{"spec", "height_factor"[, "roll_deg"]}`` of one semilunar valve of orifice diameter
    ``diameter_mm`` (``scaled_adjustment``): the three heights of the template times
    ``D / (2 R_template)``, and for ``ct_aortic`` the CT heights of the aortic cusps."""
    from cardioforger.components.rounded_aortic_geometry import RoundedAorticSpec
    from cardioforger.valves.right_valve_templates import PULMONARY_SPEC

    base = {"aortic": RoundedAorticSpec().__dict__, "pulmonary": PULMONARY_SPEC}[name]
    k = diameter_mm / (2 * TEMPLATE_RADIUS_MM[name])
    spec = {
        key: base[key] * k
        for key in ("commissure_height_m", "free_edge_centre_height_m", "coaptation_band_height_m")
    }
    adjustment = {"spec": spec, "height_factor": k}
    if ct_aortic and name == "aortic":
        spec["free_edge_centre_height_m"] = spec["commissure_height_m"] / 2
        spec["coaptation_band_height_m"] = spec["commissure_height_m"] / 3
        adjustment["roll_deg"] = -10.0
    return adjustment


def scaled_adjustment(
    valves_dir,
    size=TRICUSPID_SIZE,
    ct_aortic=None,
    mitral_band_m=0.008,
    tricuspid_depth=TRICUSPID_DEPTH,
    tricuspid_plan_ratio=None,
    case=None,
    tricuspid_depth_ladder=False,
):
    """Generator inputs that scale the leaflets with the patient's annulus.

    Rule (``D`` the equivalent diameter of an orifice disk of this heart, ``D_ref`` that of the
    reference heart, ``size`` an extra factor of the tricuspid valve, 1 = proportional; the CT
    default is the measured 1.25):

    * aortic, pulmonary: the three heights of the rounded template (commissure height, free-edge
      center height, coaptation band) times ``D / (2 R_template)``; plan radii follow the
      hinge as before (``size`` does not apply);
    * tricuspid: the lengths of the design (belly, coaptation band, papillary depth, meeting
      point) times ``size * D / D_ref``; ``tricuspid_depth`` (a factor of the papillary depth) and
      ``tricuspid_plan_ratio`` (the chord-anchor plan ratio, design default 0.45) shorten and
      pull in the chords: depth 0.45 (default) cut the open-valve wall penetration from 1.7-4.3 to
      0.7-1.4 mm and the regurgitation on 250 and 375 at 2-3 % lower forward volume (depth 0.6
      with ratio 0.30 where 0.45 costs more than 3 % forward volume, as on 750);
    * mitral: the leaflet length factor ``scale`` of ``mitral_template`` (0.85 for the 825 mm2
      template annulus) times ``sqrt(A / 825 mm2)`` with ``A`` the orifice disk area (``size``
      does not apply), and the hanging coaptation band ``mitral_coaptation_band_m`` of the
      accepted preset (5 mm) at ``mitral_band_m`` (8 mm: on 750 it cut the mitral leak per
      beat from 17.3 to 4.8 mL; larger leaflets alone did not).

    ``tricuspid_depth_ladder`` (the ``--scaled-from`` command without an explicit depth) also lists
    the tricuspid design of every level of ``TRICUSPID_DEPTH_LADDER`` under
    ``adjust["tricuspid"]["depth_ladder"]``; ``prepare`` takes the first level whose chords route.

    ``ct_aortic`` (default: ``case`` in ``CT_AORTIC_CASES``) also moves the aortic free edge and
    coaptation band to the heights the closed cusps have in the contrast CT (case 375: sheets
    0-6.5 mm above the annulus plane; the
    candidate that sealed in the coupled run, free-edge center 7.5 mm, band 5 mm, roll -10 degrees
    on a 15.1 mm commissure height): free-edge center = commissure height / 2, band = commissure
    height / 3.
    """
    if ct_aortic is None:
        ct_aortic = case in CT_AORTIC_CASES

    shells = load_shells(valves_dir)
    diameter = {
        n: 2 * float(np.sqrt(float(s["disk_area_m2"]) * 1e6 / np.pi)) for n, s in shells.items()
    }
    adjust = {
        "rule": "semilunar heights x D/(2 R_template); tricuspid design lengths x size D/D_ref; "
        "mitral template scale 0.85 sqrt(A/825 mm2), coaptation band 8 mm",
        "diameters_mm": diameter,
    }
    adjust["size"] = size
    for name in ("aortic", "pulmonary"):
        adjust[name] = semilunar_adjustment(name, diameter[name], ct_aortic)
    k = size * diameter["tricuspid"] / REFERENCE_DIAMETER_MM["tricuspid"]
    from cardioforger.valves.right_valve_templates import TRICUSPID_DESIGN

    design = {
        key: TRICUSPID_DESIGN[key] * k
        for key in ("belly_m", "coaptation_band_m", "papillary_depth_m")
    }
    design["meeting_point_m"] = tuple(v * k for v in TRICUSPID_DESIGN["meeting_point_m"])
    base_depth = design["papillary_depth_m"]
    design["papillary_depth_m"] = base_depth * tricuspid_depth
    if tricuspid_plan_ratio is not None:
        design["papillary_plan_ratio"] = tricuspid_plan_ratio
    adjust["tricuspid"] = {"design": design, "length_factor": k}
    if tricuspid_depth_ladder:
        adjust["tricuspid"]["depth_ladder"] = {
            "version": TRICUSPID_DEPTH_LADDER_VERSION,
            "levels": [
                {
                    "depth_factor": factor,
                    "design": {**design, "papillary_depth_m": base_depth * factor},
                }
                for factor in TRICUSPID_DEPTH_LADDER
            ],
        }
    scale = 0.85 * float(np.sqrt(diameter["mitral"] ** 2 * np.pi / 4 / 825.0))
    adjust["mitral"] = {"template": {"scale": scale}, "length_factor": scale / 0.85}
    if mitral_band_m is not None:
        adjust["mitral"]["args"] = {"mitral_coaptation_band_m": mitral_band_m}
    return adjust


def case_arrays(valves_dir, case_file=None):
    """``initial_position, cells, tags, triangles, surface_ids`` of the pinned case copy."""
    case_file = case_file or Path(valves_dir) / "data/prepared/mechanics/case.npz"
    with np.load(case_file, allow_pickle=False) as z:
        return (
            z["initial_position"],
            z["cells"],
            z["parameters"][:, 10].astype(int),
            z["triangles"],
            z["surface_ids"],
        )


def load_shells(valves_dir):
    """``{valve: dict}`` of the ring-fit shell arrays (local valve frames, metres)."""
    shells = {}
    for name in VALVES:
        with np.load(Path(valves_dir) / "ring-valves" / f"{name}.npz", allow_pickle=False) as z:
            shells[name] = {key: z[key] for key in z.files}
    return shells


def to_world(shell, local):
    """World coordinates of local valve-frame points (``right_valve_templates.native_frame``)."""
    return shell["frame_centre_m"] + np.asarray(local) @ shell["frame_basis"].T


def closed_vertices(name, shell):
    """The closed leaflet pose of a shell: semilunar ``start``, TV ``closed``, MV reference."""
    key = {
        "aortic": "start_vertices_m",
        "pulmonary": "start_vertices_m",
        "tricuspid": "closed_vertices_m",
        "mitral": "reference_vertices_m",
    }[name]
    return shell[key]


# --------------------------------------------------------------------------------------------
# circulation reference areas of the right valves
# --------------------------------------------------------------------------------------------


def _setting(text, tag):
    match = re.search(rf"<{tag}>\s*([-+0-9.eE]+)\s*</{tag}>", text)
    if match is None:
        raise ValueError(f"settings have no {tag}")
    return float(match.group(1))


def right_valve_area_references(settings_in, settings_out, valves_dir, reference_data=None):
    """Write ``settings_out``: ``settings_in`` with the tricuspid and pulmonary reference areas
    scaled to the patient's orifice disks.

    The shell coupling needs each right shell's orifice-disk area below the circulation's
    reference area (``right_shell_hydraulics.hydraulic_parameters``). The periodic-circulation
    study rule scales the reference areas by the cavity-volume ratio ** 2/3, which put the CT
    heart's areas (10.2, 4.8 cm2 for case 375) below its annulus disks (12.2, 5.2 cm2): the disks
    are an anatomical size, the volume ratio is not. The reference model's reference area over its
    own disk area (15 / 11.04 and 7 / 4.86) is kept and applied to the patient's disk area; nothing
    else in the settings changes. A modeling choice of this study, not a production default.
    """
    from cardioforger.components.ct_mesh.first_beat import REFERENCE_DATA

    reference = Path(reference_data or REFERENCE_DATA)
    reference_text = (reference / "source/JPhys/settings/ultrasound_IV.xml").read_text()
    reference_shells = json.loads(
        (reference / "prepared/ring-valves/right-valves.json").read_text()
    )
    text = Path(settings_in).read_text()
    shells = load_shells(valves_dir)
    record = {}
    for name, tag in RIGHT_AREA_TAGS.items():
        ratio = _setting(reference_text, tag) / (
            reference_shells[name]["hinge"]["disk_planar_area_mm2"] * 1e-2
        )
        disk_cm2 = float(shells[name]["disk_area_m2"]) * 1e4
        new = ratio * disk_cm2
        record[tag] = {
            "valve": name,
            "previous_cm2": _setting(text, tag),
            "reference_model_ratio_aref_over_disk": ratio,
            "disk_area_cm2": disk_cm2,
            "new_cm2": new,
        }
        text = re.sub(
            rf"(<{tag}>\s*)[-+0-9.eE]+(\s*</{tag}>)",
            lambda m, v=new: m.group(1) + repr(v) + m.group(2),
            text,
        )
    Path(settings_out).write_text(text)
    return {
        "rule": "reference area = reference-model (Aref / orifice-disk area) x the patient's "
        "orifice-disk area, tricuspid and pulmonary only (the shell ceilings must stay below it)",
        "reference_data": str(reference),
        "areas": record,
        "output": str(settings_out),
        "output_sha256": file_sha256(settings_out),
    }


# --------------------------------------------------------------------------------------------
# geometry audit
# --------------------------------------------------------------------------------------------


class TetLocator:
    """Which tetrahedron (of a subset) contains a point; centroid search then barycentric test."""

    def __init__(self, nodes, cells, k=24):
        from scipy.spatial import cKDTree

        self.cells = cells
        corners = nodes[cells]
        self.origin = corners[:, 0]
        edges = np.stack([corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0],
                          corners[:, 3] - corners[:, 0]], axis=2)  # fmt: skip
        self.inverse = np.linalg.inv(edges)
        self.tree = cKDTree(corners.mean(1))
        self.k = min(k, len(cells))

    def containing(self, points, tolerance=1e-9):
        """Index of a containing cell per point, -1 outside every cell of the subset."""
        _, candidates = self.tree.query(points, k=self.k)
        candidates = candidates.reshape(len(points), -1)
        local = np.einsum(
            "nkij,nkj->nki", self.inverse[candidates], points[:, None] - self.origin[candidates]
        )
        inside = (local >= -tolerance).all(-1) & (local.sum(-1) <= 1 + tolerance)
        first = inside.argmax(1)
        found = candidates[np.arange(len(points)), first]
        return np.where(inside.any(1), found, -1)


def _surface_samples(nodes, triangles, surface_ids, surfaces):
    chosen = triangles[np.isin(surface_ids, surfaces)]
    a, b, c = (nodes[chosen[:, i]] for i in range(3))
    return np.vstack([a, b, c, (a + b + c) / 3, (a + b) / 2, (b + c) / 2, (a + c) / 2])


def _leaflet_boundary(triangles, leaflet_ids, leaflet):
    """Boundary vertex ids of one leaflet (edges used by one of its triangles only)."""
    edges = np.sort(
        np.concatenate([triangles[leaflet_ids == leaflet][:, e] for e in ((0, 1), (1, 2), (2, 0))]),
        axis=1,
    )
    unique, count = np.unique(edges, axis=0, return_counts=True)
    return unique[count == 1]


def _geodesic_from(vertices, triangles, sources):
    """Surface (edge-path) distance from the vertex set ``sources`` to every vertex."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra

    edges = np.concatenate([triangles[:, e] for e in ((0, 1), (1, 2), (2, 0))])
    length = np.linalg.norm(vertices[edges[:, 0]] - vertices[edges[:, 1]], axis=1)
    n = len(vertices)
    graph = coo_matrix((length, (edges[:, 0], edges[:, 1])), shape=(n, n)).tocsr()
    return dijkstra(graph, directed=False, indices=np.flatnonzero(sources), min_only=True)


def triangle_areas(vertices, triangles):
    a, b, c = (vertices[triangles[:, i]] for i in range(3))
    return 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)


def _free_margin(shell, vertices, leaflet):
    """Free-margin polyline length (mm) of a semilunar cusp from the shell's ordered
    ``free_edge_vertex_ids``; MV and TV shells record none (empty dict)."""
    if "free_edge_offsets" not in shell:
        return {}
    ids = shell["free_edge_vertex_ids"][
        shell["free_edge_offsets"][leaflet] : shell["free_edge_offsets"][leaflet + 1]
    ]
    return {
        "free_edge_length_mm": float(np.linalg.norm(np.diff(vertices[ids], axis=0), axis=1).sum())
    }


def leaflet_dimensions(name, shell):
    """Per leaflet (closed pose, mm): area, hinge-to-free-edge surface length, free boundary length.

    The hinge is the leaflet's fixed (annulus or attachment) vertices; the free boundary is its
    mesh boundary away from them, which for the mitral and tricuspid shells includes the
    commissural sides (``free_boundary_length_mm``); semilunar cusps also give the free margin
    alone (``free_edge_length_mm``, the shell's recorded free-edge vertices). Lengths are edge
    paths on the mesh, a slight overestimate of the geodesic.
    """
    vertices = closed_vertices(name, shell) * 1e3
    local_z = vertices[:, 2]  # the valve frame's z (downstream) in mm: height above the disk plane
    triangles, leaflet_ids = shell["triangles"], shell["triangle_leaflet_ids"]
    fixed = shell["fixed_mask"].astype(bool)
    out = []
    for leaflet in np.unique(leaflet_ids):
        mine = triangles[leaflet_ids == leaflet]
        used = np.zeros(len(vertices), bool)
        used[mine.ravel()] = True
        boundary = _leaflet_boundary(triangles, leaflet_ids, leaflet)
        on_boundary = np.zeros(len(vertices), bool)
        on_boundary[boundary.ravel()] = True
        hinge = used & fixed
        free = on_boundary & ~fixed
        # distance on this leaflet's own mesh
        local_map = -np.ones(len(vertices), int)
        local_map[np.flatnonzero(used)] = np.arange(used.sum())
        distance = _geodesic_from(vertices[used], local_map[mine], hinge[used])
        free_distance = distance[local_map[np.flatnonzero(free)]]
        free_edges = boundary[free[boundary[:, 0]] & free[boundary[:, 1]]]
        free_length = np.linalg.norm(
            vertices[free_edges[:, 0]] - vertices[free_edges[:, 1]], axis=1
        )
        out.append(
            {
                "leaflet": int(leaflet),
                **_free_margin(shell, vertices, int(leaflet)),
                "area_mm2": float(triangle_areas(vertices, mine).sum()),
                "hinge_vertices": int(hinge.sum()),
                "hinge_length_mm": float(
                    np.linalg.norm(
                        vertices[boundary[fixed[boundary[:, 0]] & fixed[boundary[:, 1]]][:, 0]]
                        - vertices[boundary[fixed[boundary[:, 0]] & fixed[boundary[:, 1]]][:, 1]],
                        axis=1,
                    ).sum()
                ),
                "free_boundary_length_mm": float(free_length.sum()),
                "height_median_mm": float(np.median(free_distance)),
                "height_max_mm": float(free_distance.max()),
                "height_min_mm": float(free_distance.min()),
                "free_edge_z_mm_min_median_max": [
                    float(v) for v in np.percentile(local_z[free], [0, 50, 100])
                ],
                "hinge_z_mm_min_max": [float(local_z[hinge].min()), float(local_z[hinge].max())],
            }
        )
    return out


def _dense_samples(vertices, triangles):
    a, b, c = (vertices[triangles[:, i]] for i in range(3))
    third = (2 * a + b + c) / 4, (a + 2 * b + c) / 4, (a + b + 2 * c) / 4
    return np.vstack([a, b, c, (a + b + c) / 3, (a + b) / 2, (b + c) / 2, (a + c) / 2, *third])


def coaptation(name, shell, near_mm=0.3):
    """Closed pose, per pair of leaflets (mm): distance of the free-edge vertices of one leaflet to
    dense samples of the other (the nearest surface point is within the sampling spacing), the
    median and 90th percentile over the pair's free-edge vertices that are within 3 mm of the other
    leaflet, and how many of those lie within ``near_mm``. Shared commissure vertices are excluded.
    """
    from scipy.spatial import cKDTree

    vertices = closed_vertices(name, shell) * 1e3
    triangles, leaflet_ids = shell["triangles"], shell["triangle_leaflet_ids"]
    fixed = shell["fixed_mask"].astype(bool)
    ids = [int(i) for i in np.unique(leaflet_ids)]
    sets = {i: np.unique(triangles[leaflet_ids == i]) for i in ids}
    pairs = {}
    for k, a in enumerate(ids):
        for b in ids[k + 1 :]:
            shared = np.intersect1d(sets[a], sets[b])
            boundary = np.unique(_leaflet_boundary(triangles, leaflet_ids, a))
            free = np.setdiff1d(boundary[~fixed[boundary]], shared)
            tree = cKDTree(_dense_samples(vertices, triangles[leaflet_ids == b]))
            distance = tree.query(vertices[free])[0]
            close = distance[distance < 3.0]
            pairs[f"{a}-{b}"] = {
                "shared_vertices": len(shared),
                "free_edge_vertices_of_a_within_3mm": len(close),
                "gap_mm_min": float(distance.min()),
                "gap_mm_median_of_close": float(np.median(close)) if len(close) else None,
                "gap_mm_p90_of_close": float(np.percentile(close, 90)) if len(close) else None,
                "within_near_mm": int((close < near_mm).sum()),
            }
    return pairs


def coaptation_zone(name, shell, near_mm=1.0):
    """Closed pose, per leaflet: the zone within ``near_mm`` of another leaflet's surface.

    Coaptation height is the edge-path distance from the leaflet's free boundary into the leaflet
    of the zone's vertices (max and median); the line length is the length of the free-boundary
    edges whose two ends are in the zone (for the tricuspid and mitral it includes commissural
    sides near the neighbor). Midsurfaces of touching leaflets are about one thickness apart.
    """
    from scipy.spatial import cKDTree

    vertices = closed_vertices(name, shell) * 1e3
    triangles, leaflet_ids = shell["triangles"], shell["triangle_leaflet_ids"]
    fixed = shell["fixed_mask"].astype(bool)
    out = []
    for leaflet in np.unique(leaflet_ids):
        mine = triangles[leaflet_ids == leaflet]
        used = np.unique(mine)
        others = triangles[leaflet_ids != leaflet]
        tree = cKDTree(_dense_samples(vertices, others))
        distance = np.full(len(vertices), np.inf)
        distance[used] = tree.query(vertices[used])[0]
        zone = distance < near_mm
        boundary = _leaflet_boundary(triangles, leaflet_ids, leaflet)
        free = np.zeros(len(vertices), bool)
        free[boundary.ravel()] = True
        free &= ~fixed
        local_map = -np.ones(len(vertices), int)
        local_map[used] = np.arange(len(used))
        depth = _geodesic_from(vertices[used], local_map[mine], free[used])[
            local_map[np.flatnonzero(zone & (local_map >= 0))]
        ]
        edges = boundary[
            zone[boundary[:, 0]]
            & zone[boundary[:, 1]]
            & free[boundary[:, 0]]
            & free[boundary[:, 1]]
        ]
        out.append(
            {
                "leaflet": int(leaflet),
                "near_mm": near_mm,
                "zone_vertices": len(depth),
                "height_max_mm": float(depth.max()) if len(depth) else 0.0,
                "height_median_mm": float(np.median(depth)) if len(depth) else 0.0,
                "line_length_mm": float(
                    np.linalg.norm(vertices[edges[:, 0]] - vertices[edges[:, 1]], axis=1).sum()
                ),
            }
        )
    return out


def _raster(polygons, bounds, scale):
    """Boolean image of filled polygons ((n, 2) mm arrays) on ``bounds`` at ``scale`` px/mm."""
    from PIL import Image, ImageDraw

    (x0, y0), (x1, y1) = bounds
    width, height = int(np.ceil((x1 - x0) * scale)), int(np.ceil((y1 - y0) * scale))
    image = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(image)
    for polygon in polygons:
        draw.polygon([((x - x0) * scale, (y - y0) * scale) for x, y in polygon], fill=1)
    return np.asarray(image, bool)


def closed_projection(name, shell, nodes, triangles, surface_ids, scale=10.0, state=None):
    """Residual opening of a pose seen along the valve axis (projection on the annulus plane).

    The annulus is the orifice disk (surface 171-174) in the valve frame; the leaflets are the
    projected triangles of the pose (``state``: default the closed pose). The gap is the disk area
    not covered by any projected leaflet, after removing one-pixel seams between triangles
    (3 x 3 opening at ``scale`` px/mm). A covered projection is necessary, not sufficient, for a
    seal: it does not show that the leaflets touch where they overlap in projection. Returns the
    areas (mm2), the largest gap component, and the arrays for plotting.
    """
    from scipy.ndimage import binary_opening, label

    disk_id = {"mitral": 171, "tricuspid": 172, "aortic": 173, "pulmonary": 174}[name]
    local = (nodes - shell["frame_centre_m"]) @ shell["frame_basis"] * 1e3
    disk = [local[t][:, :2] for t in triangles[surface_ids == disk_id]]
    lo = np.min([d.min(0) for d in disk], axis=0) - 3
    hi = np.max([d.max(0) for d in disk], axis=0) + 3
    pose = closed_vertices(name, shell) if state is None else state
    leaflet = [pose[t][:, :2] * 1e3 for t in shell["triangles"]]
    disk_mask = _raster(disk, (lo, hi), scale)
    leaflet_mask = _raster(leaflet, (lo, hi), scale)
    gap = binary_opening(disk_mask & ~leaflet_mask, np.ones((3, 3), bool))
    pixel = 1.0 / scale**2
    components, count = label(gap)
    sizes = np.bincount(components.ravel())[1:] * pixel if count else np.zeros(0)
    return {
        "disk_area_mm2": float(disk_mask.sum() * pixel),
        "covered_area_mm2": float((disk_mask & leaflet_mask).sum() * pixel),
        "gap_area_mm2": float(gap.sum() * pixel),
        "gap_fraction_of_disk": float(gap.sum() / max(disk_mask.sum(), 1)),
        "gap_components": int(count),
        "largest_gap_component_mm2": float(sizes.max()) if count else 0.0,
        "scale_px_per_mm": scale,
        "_arrays": {"disk": disk_mask, "leaflet": leaflet_mask, "gap": gap, "origin": lo},
    }


def triangle_intersections(vertices, triangles, leaflet_ids):
    """Number of intersecting triangle pairs of different leaflets, by the exact test of
    ``hull_sac.triangle_pairs_intersect`` on pairs within the sum of their circumradii: edges that
    pierce a triangle, pairs that share a vertex and cross beyond it, and coplanar overlap."""
    from scipy.spatial import cKDTree

    corners = vertices[triangles]
    centres = corners.mean(1)
    radii = np.linalg.norm(corners - centres[:, None], axis=2).max(1)
    pairs = cKDTree(centres).query_pairs(2 * radii.max(), output_type="ndarray")
    pairs = pairs[leaflet_ids[pairs[:, 0]] != leaflet_ids[pairs[:, 1]]]
    near = np.linalg.norm(centres[pairs[:, 0]] - centres[pairs[:, 1]], axis=1) <= (
        radii[pairs[:, 0]] + radii[pairs[:, 1]]
    )
    pairs = pairs[near]
    return int(
        hull_sac.triangle_pairs_intersect(vertices, triangles, vertices, triangles, pairs).sum()
    )


def wall_clearance(name, shell, case, tetrahedra):
    """Leaflet vertices (non-hinge) of the closed pose inside wall tissue, and how deep (mm).

    ``tetrahedra`` is ``(TetLocator of tissue cells, blood samples KD tree)``; the depth of a
    vertex in tissue is its distance to the nearest sampled blood boundary point.
    """
    locator, blood = tetrahedra
    out = {}
    states = {"closed": closed_vertices(name, shell)}
    if "open_vertices_m" in shell:
        states["open"] = shell["open_vertices_m"]
    free = ~shell["fixed_mask"].astype(bool)
    for state, local in states.items():
        points = to_world(shell, local)[free]
        inside = locator.containing(points) >= 0
        depth = blood.query(points[inside])[0] * 1e3 if inside.any() else np.zeros(0)
        clearance = blood.query(points[~inside])[0] * 1e3
        out[state] = {
            "free_vertices": int(free.sum()),
            "clearance_to_blood_boundary_mm_min_p5": [
                float(clearance.min()),
                float(np.percentile(clearance, 5)),
            ],
            "in_tissue": int(inside.sum()),
            "depth_max_mm": float(depth.max()) if len(depth) else 0.0,
            "depth_p95_mm": float(np.percentile(depth, 95)) if len(depth) else 0.0,
        }
    return out


def attachment(name, shell, ring_locator, rim_points, wall_points=None):
    """Hinge (fixed) vertices of the closed pose against the mesh.

    Always: the fraction inside the ring label's tetrahedra and the distance (mm) to the orifice
    disk's rim nodes. The attachment line of a semilunar valve is the scalloped curve of each cusp
    up to its commissures on the arterial wall, not the ring, so for those ``wall_points`` (samples
    of the arterial lumen) give the distance of every hinge vertex to the wall, and the basal
    vertices (``basal_leaflet_vertex_ids``) are checked against the rim separately.
    """
    from scipy.spatial import cKDTree

    fixed = shell["fixed_mask"].astype(bool)
    hinge = to_world(shell, closed_vertices(name, shell)[fixed])
    inside = ring_locator.containing(hinge) >= 0
    rim_tree = cKDTree(rim_points)
    distance = rim_tree.query(hinge)[0] * 1e3
    out = {
        "hinge_vertices": len(hinge),
        "in_ring_tissue": int(inside.sum()),
        "distance_to_rim_nodes_mm_median": float(np.median(distance)),
        "distance_to_rim_nodes_mm_max": float(distance.max()),
    }
    if wall_points is not None:
        wall = cKDTree(wall_points).query(hinge)[0] * 1e3
        out["distance_to_arterial_wall_mm_median"] = float(np.median(wall))
        out["distance_to_arterial_wall_mm_max"] = float(wall.max())
        basal = to_world(shell, closed_vertices(name, shell)[shell["basal_leaflet_vertex_ids"]])
        out["basal_vertices_distance_to_rim_nodes_mm_max"] = float(
            rim_tree.query(basal)[0].max() * 1e3
        )
    return out


def semilunar_alignment(name, shell, nodes, triangles, surface_ids, lumen):
    """Cusp center azimuths against the lobes of the arterial lumen (valve frame, degrees).

    The lumen's radius is sampled at the sinus levels (4 to 16 mm above the disk plane) and
    averaged in 5-degree bins; the sinus centers are the maxima of the profile smoothed over 25
    degrees (those separated by at least 60 degrees, the three highest). A cusp's center is the
    azimuth of the mean of its free (non-fixed) vertices in the closed pose. Returns the
    azimuths and the signed offset of each cusp from the nearest sinus center.
    """
    local = (nodes[np.unique(triangles[surface_ids == lumen])] - shell["frame_centre_m"]) @ shell[
        "frame_basis"
    ]
    local = local * 1e3
    band = local[(local[:, 2] > 4) & (local[:, 2] < 16)]
    azimuth = np.degrees(np.arctan2(band[:, 1], band[:, 0]))
    radius = np.linalg.norm(band[:, :2], axis=1)
    edges = np.arange(-180, 181, 5)
    centre = 0.5 * (edges[:-1] + edges[1:])
    profile = np.array(
        [
            radius[(azimuth >= lo) & (azimuth < hi)].mean()
            if ((azimuth >= lo) & (azimuth < hi)).any()
            else np.nan
            for lo, hi in itertools.pairwise(edges)
        ]
    )
    profile = np.where(np.isnan(profile), np.nanmean(profile), profile)
    padded = np.concatenate([profile[-2:], profile, profile[:2]])
    smooth = np.convolve(padded, np.ones(5) / 5, "valid")
    order = np.argsort(smooth)[::-1]
    sinus = []
    for i in order:
        if all(abs((centre[i] - c + 180) % 360 - 180) >= 60 for c in sinus):
            sinus.append(float(centre[i]))
        if len(sinus) == 3:
            break
    sinus = np.array(sorted(sinus))
    vertices = closed_vertices(name, shell) * 1e3
    fixed = shell["fixed_mask"].astype(bool)
    ids = shell["triangle_leaflet_ids"]
    cusp = []
    for leaflet in np.unique(ids):
        used = np.unique(shell["triangles"][ids == leaflet])
        used = used[~fixed[used]]
        mean = vertices[used].mean(0)
        cusp.append(float(np.degrees(np.arctan2(mean[1], mean[0]))))
    offsets = []
    for angle in cusp:
        difference = (angle - sinus + 180) % 360 - 180
        offsets.append(float(difference[np.abs(difference).argmin()]))
    return {
        "lumen_surface": lumen,
        "sinus_azimuth_deg": [float(s) for s in sinus],
        "sinus_profile_radius_mm_min_max": [float(smooth.min()), float(smooth.max())],
        "cusp_centre_azimuth_deg": cusp,
        "cusp_minus_nearest_sinus_deg": offsets,
    }


def geometry_report(valves_dir, log=print, case_file=None, names=VALVES):
    """Independent audit of the generated leaflets in the CT geometry (output of ``prepare``)."""
    from scipy.spatial import cKDTree

    valves_dir = Path(valves_dir)
    nodes, cells, tags, triangles, surface_ids = case_arrays(valves_dir, case_file)
    shells = load_shells(valves_dir)
    tissue = TetLocator(nodes, cells[np.isin(tags, TISSUE_LABELS)])
    blood = cKDTree(_surface_samples(nodes, triangles, surface_ids, BLOOD_SURFACES))
    report = {"schema": "ct-mesh-valves-geometry-v1", "valves": {}}
    for name in names:
        shell = shells[name]
        log(f"audit {name}")
        ring = TetLocator(nodes, cells[tags == RING_LABELS[name]])
        disk = {"mitral": 171, "tricuspid": 172, "aortic": 173, "pulmonary": 174}[name]
        rim = nodes[np.unique(triangles[surface_ids == disk])]
        world = to_world(shell, closed_vertices(name, shell))
        closed = closed_vertices(name, shell)
        entry = {
            "leaflets": len(np.unique(shell["triangle_leaflet_ids"])),
            "vertices": len(closed),
            "triangles": len(shell["triangles"]),
            "disk_area_mm2": float(shell["disk_area_m2"]) * 1e6,
            "annulus_equivalent_diameter_mm": float(
                2 * np.sqrt(shell["disk_area_m2"] / np.pi) * 1e3
            ),
            "attachment": attachment(
                name,
                shell,
                ring,
                rim,
                _surface_samples(nodes, triangles, surface_ids, [175 if name == "aortic" else 178])
                if name in ("aortic", "pulmonary")
                else None,
            ),
            "wall_tissue": wall_clearance(name, shell, None, (tissue, blood)),
            "dimensions": leaflet_dimensions(name, shell),
            "coaptation_closed": coaptation(name, shell),
            "coaptation_zone_closed": coaptation_zone(name, shell),
            "projection_closed": {
                k: v
                for k, v in closed_projection(name, shell, nodes, triangles, surface_ids).items()
                if k != "_arrays"
            },
            "intersecting_triangle_pairs_closed": triangle_intersections(
                world, shell["triangles"], shell["triangle_leaflet_ids"]
            ),
            "thickness_mm_median": float(np.median(shell["vertex_thickness_m"]) * 1e3)
            if "vertex_thickness_m" in shell
            else None,
        }
        if "open_vertices_m" in shell:
            opened = to_world(shell, shell["open_vertices_m"])
            entry["intersecting_triangle_pairs_open"] = triangle_intersections(
                opened, shell["triangles"], shell["triangle_leaflet_ids"]
            )
            entry["projection_open"] = {
                k: v
                for k, v in closed_projection(
                    name, shell, nodes, triangles, surface_ids, state=shell["open_vertices_m"]
                ).items()
                if k != "_arrays"
            }
        if name in ("aortic", "pulmonary"):
            entry["sinus_alignment"] = semilunar_alignment(
                name, shell, nodes, triangles, surface_ids, 175 if name == "aortic" else 178
            )
        if "chords" in shell:
            lengths = shell["chord_rest_m"] * 1e3
            entry["chords"] = {
                "count": len(lengths),
                "rest_length_mm_min_median_max": [
                    float(lengths.min()),
                    float(np.median(lengths)),
                    float(lengths.max()),
                ],
            }
        report["valves"][name] = entry
    return report


def closure_device(args):
    """The device of the closure test: the final shells (``--scaled-from``) are tested on CUDA 0
    when there is a CUDA device, unless ``--closure-test off``."""
    if args.closure_test == "off" or not args.scaled_from:
        return None
    import torch

    return "cuda:0" if torch.cuda.is_available() else None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("prepare")
    one.add_argument("case_dir", type=Path)
    one.add_argument("output", type=Path)
    one.add_argument("--aortic-roll-deg", type=float, default=None)
    one.add_argument("--adjust", type=Path, default=None, help="JSON of study generator inputs")
    one.add_argument(
        "--scaled-from",
        type=Path,
        default=None,
        help="prepared valves of this heart: scale leaflets with its annuli (scaled_adjustment)",
    )
    one.add_argument(
        "--size", type=float, default=TRICUSPID_SIZE, help="tricuspid factor of --scaled-from"
    )
    one.add_argument("--case-name", default=None, help="case label: 375 gets the CT aortic rule")
    one.add_argument(
        "--ct-aortic",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="with --scaled-from: aortic cusps at CT heights (default: only --case-name 375)",
    )
    one.add_argument(
        "--tricuspid-depth",
        type=float,
        default=None,
        help=f"papillary depth factor (an explicit value is used as given, no ladder; default "
        f"{TRICUSPID_DEPTH} with the ladder {TRICUSPID_DEPTH_LADDER})",
    )
    one.add_argument("--tricuspid-plan-ratio", type=float, default=None)
    one.add_argument(
        "--reuse-from",
        type=Path,
        action="append",
        default=[],
        help="an earlier valves folder (the output of an earlier run, with stage-piece.json), "
        "repeatable: taken when its recorded key equals this run's",
    )
    one.add_argument(
        "--closure-test",
        choices=("auto", "off"),
        default="auto",
        help="closure test of the final semilunar shells (gate valve_shell_closure; with "
        "--scaled-from, on CUDA 0 when there is one)",
    )
    audit = commands.add_parser("audit")
    audit.add_argument("valves_dir", type=Path)
    audit.add_argument("--output", type=Path, default=None)
    audit.add_argument("--only", nargs="+", choices=VALVES, default=None, help="audit these valves")
    reference = commands.add_parser(
        "audit-reference", help="the same audit of the reference heart's own generated leaflets"
    )
    reference.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "audit-reference":
        from cardioforger.components.ct_mesh.first_beat import REFERENCE_DATA

        report = geometry_report(
            REFERENCE_DATA / "prepared", case_file=REFERENCE_DATA / "prepared/mechanics/case.npz"
        )
        args.output.write_text(json.dumps(report, indent=1) + "\n")
        print(args.output)
        return 0
    if args.command == "prepare":
        adjust = json.loads(args.adjust.read_text()) if args.adjust else None
        if args.scaled_from:
            adjust = scaled_adjustment(
                args.scaled_from,
                args.size,
                args.ct_aortic,
                tricuspid_depth=TRICUSPID_DEPTH
                if args.tricuspid_depth is None
                else args.tricuspid_depth,
                tricuspid_plan_ratio=args.tricuspid_plan_ratio,
                case=args.case_name,
                tricuspid_depth_ladder=args.tricuspid_depth is None,
            )
        receipt = prepare(
            args.case_dir,
            args.output,
            aortic_roll_deg=args.aortic_roll_deg,
            adjust=adjust,
            closure_device=closure_device(args),
            reuse_from=args.reuse_from,
        )
        print(json.dumps({k: receipt[k] for k in ("case_npz_sha256", "wall_seconds")}))
        return 0
    report = geometry_report(args.valves_dir, names=args.only or VALVES)
    path = args.output or Path(args.valves_dir) / "geometry-audit.json"
    path.write_text(json.dumps(report, indent=1) + "\n")
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
