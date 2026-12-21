"""The rounded semilunar valve shells of a heart mesh, built from the mesh alone.

``check_valve_shells`` builds the aortic and the pulmonary shell (``right_valve_templates.
build_rounded_shell``, the builder of the valves stage) from a fitted heart and reports, per valve,
how far it is from the failure that the valves stage would raise after the 15 minutes of
preparation before it. It needs only the heart mesh (``nodes``, ``cells``, ``labels``,
``triangles``, ``surface_ids`` of a ``mesh.npz``, the fit stage's or the heart stage's), runs on
the CPU and takes about 0.5 s for both valves.

The shells are built as the valves stage builds them: heights scaled to the orifice
(``valves.semilunar_adjustment``), root fitted to the lumen, leaflets cleared of the native wall.

Per valve the record has the weakest cusp's sharpest free-edge turn of the template mapped to the
ring hinge, against the feature threshold of the remesh (35 deg, ``TURN_FEATURE_DEG``): a free edge
without a turn above it has no vertex between its commissure corners in the template, so it is
resampled at the edge length (``rounded_aortic_mechanical_geometry``). The margin is a report; it is
no gate since the remesh keeps such a free edge. ``margin_warning`` flags a margin under
``MARGIN_WARNING_DEG``. It also has the residual of the ring rim to its smooth hinge against that
fit's limit (``HINGE_RIM_MAX_M``), whose breach refuses the build.

``wall_clearance`` is the clearance ``s - thickness / 2`` of the free leaflet vertices to the
native wall at the reference pose (``semilunar_clearance``; ``s`` is the beat's signed distance),
before and after the builder lifts the violators off the wall. A negative raw clearance
(``clearance_warning``) is the signature of a valve thrown at its first step (heart 395: -1.9 mm,
82 vertices outside; the five beats' hearts have 0.11 to 0.51 mm). The builder lifts it, so it is
a report; the check refuses (gate ``valve_shell_wall_clearance``) only when the lift exceeds
``MAXIMUM_LIFT_MM`` or the clearance is still negative afterwards. ``cusp_distortion`` compares
the cusps the wall fit leaves with the design (``right_valve_binding.cusp_distortion``): where the
lumen intrudes into the design root (heart 395: tissue covers 34 % of the pulmonary root, fit check
``outflow_patency``) the root cage collapses and the cusps are crushed (a triangle keeps 0.10 of its
area, the free edge spreads 10.6 mm in height, against at least 0.32 and at most 2.5 mm on the beat
hearts); a triangle under 0.2 refuses the fit (gate ``valve_shell_cusp_distortion``). A shell
that cannot be built is refused with the named gate ``valve_shell_build``
(:class:`ValveShellError`), with the builder's message and the valve.
"""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np

GATE = "valve_shell_build"
CLEARANCE_GATE = "valve_shell_wall_clearance"
VALVES = ("aortic", "pulmonary")
MARGIN_WARNING_DEG = 5.0  # a weakest-cusp turn margin under this is flagged, not refused
MAXIMUM_LIFT_MM = 3.0  # the builder's largest lift of a leaflet vertex off the wall (395: 2.0 mm)
# Warnings, not refusals (evidence: two leaking valves, heart 424's aortic and the first 395 fit's
# pulmonary; the closers have at least 0.92 and at most 7.81 mm; ``valve_closure`` is the gate):
ASYMMETRY_GATE = "valve_shell_cusp_asymmetry"
ASYMMETRY_WARNING = 0.85  # aortic shell: shortest over longest free edge of the three cusps
ROOT_OFFSET_GATE = "valve_shell_root_offset"
ROOT_OFFSET_WARNING_MM = 9.0  # the root moves further than this when the wall fit seats it


class ValveShellError(RuntimeError):
    """A rounded valve shell cannot be built from the heart, or its leaflets cannot be cleared
    of the native wall; ``gate`` names it, ``numbers`` has the valve, the error and what was
    measured."""

    def __init__(self, valve, error, numbers=None, gate=GATE):
        super().__init__(f"{gate}: the {valve} shell: {type(error).__name__}: {error}")
        self.gate = gate
        self.numbers = {
            "valve": valve,
            "error": f"{type(error).__name__}: {error}",
            **(numbers or {}),
        }


def case_from_heart(heart):
    """The ``case`` mapping of the shell builder (``initial_position``, ``cells``, ``parameters``
    whose column 10 is the cell label, ``triangles``, ``surface_ids``, empty ring sets: the data
    defaults of the valves stage) from a heart ``mesh.npz`` path or a mapping of its arrays."""
    if isinstance(heart, (str, Path)):
        with np.load(heart) as saved:
            heart = {key: saved[key] for key in saved.files}
    parameters = np.zeros((len(heart["cells"]), 12))
    parameters[:, 10] = heart["labels"]
    return {
        "initial_position": np.asarray(heart["nodes"], float),
        "cells": heart["cells"],
        "parameters": parameters,
        "triangles": heart["triangles"],
        "surface_ids": heart["surface_ids"],
        "ring_sets": {},
    }


def free_edge_turns_deg(mapped):
    """Sharpest turning angle (deg) at a free-edge vertex of each cusp of the template geometry
    ``mapped`` (as ``rounded_template_on_hinge`` returns it), measured on the welded template the
    remesh starts from: the angle between the two boundary segments at the vertex."""
    from cardioforger.components.leaflet_shell import ShellMesh
    from cardioforger.components.shell_regularize import _boundary_loop, weld_coincident

    thickness = np.asarray(mapped["vertex_thickness_m"])
    template = ShellMesh(
        np.asarray(mapped["leaflet_closed_vertices_m"]).copy(),
        mapped["sharedleaflet_triangles"].copy(),
        mapped["triangle_leaflet_ids"].copy(),
        np.asarray(mapped["fixed_mask"]).copy(),
        thickness_scale=thickness / thickness.min(),
        start_vertices=np.asarray(mapped["leaflet_open_vertices_m"]).copy(),
    )
    welded, _ = weld_coincident(template, tol_m=1e-12)
    x, fixed = welded.vertices, welded.fixed
    sharpest = []
    for cusp in np.unique(welded.leaflet_of_triangle):
        loop = _boundary_loop(welded.triangles[welded.leaflet_of_triangle == cusp])
        turns = [0.0]
        for k, v in enumerate(loop):
            if fixed[v]:
                continue
            a, b = x[v] - x[loop[k - 1]], x[loop[(k + 1) % len(loop)]] - x[v]
            cos = a @ b / (np.linalg.norm(a) * np.linalg.norm(b))
            turns.append(float(np.degrees(np.arccos(np.clip(cos, -1, 1)))))
        sharpest.append(max(turns))
    return sharpest


def _scaled_spec(case, valve, case_name):
    """Spec and roll of the valve as the valves stage builds it (heights times D / 2R_template)."""
    from cardioforger.components.ct_mesh import valves
    from cardioforger.valves.right_valve_templates import rounded_template_on_hinge

    area_mm2 = rounded_template_on_hinge(case, valve)[4]["report"]["disk_planar_area_mm2"]
    diameter = 2 * float(np.sqrt(area_mm2 / np.pi))
    adjustment = valves.semilunar_adjustment(valve, diameter, case_name in valves.CT_AORTIC_CASES)
    return adjustment["spec"], adjustment.get("roll_deg")


def _wall_clearance(case, valve, arrays, frame):
    """``(arrays after the lift, record)``: the clearance of the free leaflet vertices before and
    after ``clear_of_native_wall`` and the size of the lift."""
    from cardioforger.valves import semilunar_clearance as clearance
    from cardioforger.valves.right_valve_binding import clear_of_native_wall

    framed = {**arrays, "frame_centre_m": frame[0], "frame_basis": frame[1]}
    raw = clearance.clearance_summary(*clearance.leaflet_clearance(case, framed, valve)[:2])
    arrays, report = clear_of_native_wall(case, frame, arrays, valve)
    after, lift = report["after"], report["max_shift_mm"]
    return arrays, {
        "before": raw,
        "after": after,
        "gap_mm": report["gap_mm"],
        "lifted": lift > 0,
        "max_lift_mm": lift,
        "vertices_lifted": report["vertices_moved"],
        "maximum_lift_mm": MAXIMUM_LIFT_MM,
    }


def free_edge_lengths_mm(arrays):
    """Length (mm) of the free edge of each cusp of a shell's arrays (``build_rounded_shell``)."""
    x = np.asarray(arrays["reference_vertices_m"])
    ids, offsets = (
        np.asarray(arrays["free_edge_vertex_ids"]),
        np.asarray(arrays["free_edge_offsets"]),
    )
    return [
        float(np.linalg.norm(np.diff(x[ids[a:b]], axis=0), axis=1).sum() * 1e3)
        for a, b in itertools.pairwise(offsets)
    ]


def shape_warnings(valve, free_edge_mm, distortion):
    """``(record, names)``: the free-edge symmetry of the cusps and the root offset of the wall fit
    (``None`` when there was no fit) with the names of the warnings they raise (the cusp symmetry
    applies to the aortic shell: the pulmonary cusps are asymmetric on every heart)."""
    symmetry = min(free_edge_mm) / max(free_edge_mm)
    offset = None if distortion is None else float(distortion["root_offset_mm_max"])
    names = []
    if valve == "aortic" and symmetry < ASYMMETRY_WARNING:
        names.append(ASYMMETRY_GATE)
    if offset is not None and offset > ROOT_OFFSET_WARNING_MM:
        names.append(ROOT_OFFSET_GATE)
    return {
        "free_edge_length_mm_per_cusp": free_edge_mm,
        "free_edge_min_over_max": symmetry,
        "short_cusp": int(np.argmin(free_edge_mm)),
        "root_offset_mm_max": offset,
        "warnings": names,
    }, names


def check_valve(case, valve, case_name=None):
    """Build one rounded shell from ``case`` as the valves stage does and return its record (see
    the module docstring); :class:`ValveShellError` when it cannot be built or cleared."""
    from cardioforger.components.shell_regularize import TURN_FEATURE_DEG
    from cardioforger.core.right_valves_prepare import TRUNK_LUMEN_SURFACE
    from cardioforger.valves.right_valve_binding import (
        AORTIC_LUMEN_SURFACE,
        CuspDistortionError,
        fit_root_to_lumen,
    )
    from cardioforger.valves.right_valve_templates import (
        build_rounded_shell,
        rounded_template_on_hinge,
    )

    measured = {}
    distortion = None
    try:
        spec, roll = _scaled_spec(case, valve, case_name)
        _, mapped, _, roll, hinge = rounded_template_on_hinge(case, valve, spec=spec, roll_deg=roll)
        rim = hinge["report"]["rim_to_hinge_distance_mm_median_max"]
        limit = hinge["report"]["rim_to_hinge_limit_mm_median_max"]
        measured = {"rim_to_hinge_mm_median_max": rim, "rim_to_hinge_limit_mm_median_max": limit}
        turns = free_edge_turns_deg(mapped)
        measured["cusp_sharpest_turn_deg"] = turns
        arrays, report, hinge = build_rounded_shell(case, valve, spec=spec, roll_deg=roll)
        wall = None
        lumen = TRUNK_LUMEN_SURFACE if valve == "pulmonary" else AORTIC_LUMEN_SURFACE
        if lumen in set(np.asarray(case["surface_ids"]).tolist()):
            arrays, fit = fit_root_to_lumen(case, hinge["frame"], arrays, lumen_surface=lumen)
            distortion = fit["cusp_distortion"]
            measured["cusp_distortion"] = distortion
            arrays, wall = _wall_clearance(case, valve, arrays, hinge["frame"])
    except CuspDistortionError as error:
        raise ValveShellError(
            valve, error, {**measured, "cusp_distortion": error.numbers}, gate=error.gate
        ) from error
    except Exception as error:
        raise ValveShellError(valve, error, measured) from error
    if wall is not None:
        measured["wall_clearance"] = wall
        numbers = {
            "clearance before the lift": wall["before"]["min_clearance_mm"],
            "clearance after the lift": wall["after"]["min_clearance_mm"],
            "lift": wall["max_lift_mm"],
        }
        unknown = [name for name, value in numbers.items() if not np.isfinite(value)]
        if unknown:  # a NaN compares false with every limit and would pass them all
            raise ValveShellError(
                valve,
                ValueError(f"the wall clearance is not a finite number ({', '.join(unknown)})"),
                measured,
                gate=CLEARANCE_GATE,
            )
        if wall["after"]["min_clearance_mm"] < 0 or wall["max_lift_mm"] > MAXIMUM_LIFT_MM:
            raise ValveShellError(
                valve,
                ValueError(
                    f"leaflets {wall['before']['min_clearance_mm']:.2f} mm from the native wall "
                    f"(lift {wall['max_lift_mm']:.2f} mm, at most {MAXIMUM_LIFT_MM:g} mm)"
                ),
                measured,
                gate=CLEARANCE_GATE,
            )
    weakest = min(turns)
    margin = weakest - TURN_FEATURE_DEG
    chains = np.diff(arrays["free_edge_offsets"]).tolist()
    record = {
        "built": True,
        "roll_deg": roll,
        "fourier_order": hinge["report"]["fourier_order"],
        "disk_planar_area_mm2": hinge["report"]["disk_planar_area_mm2"],
        "weakest_cusp_turn_deg": weakest,
        "cusp_sharpest_turn_deg": turns,
        "turn_feature_threshold_deg": TURN_FEATURE_DEG,
        "turn_margin_deg": margin,
        "margin_warning": bool(margin < MARGIN_WARNING_DEG),
        "free_edge_vertices_per_cusp": chains,
        "rim_to_hinge_mm_median_max": rim,
        "rim_to_hinge_limit_mm_median_max": limit,
        "rim_to_hinge_max_margin_mm": limit[1] - rim[1],
        "shell_min_angle_deg": report["after_closed"]["min_angle_deg"],
        "cusp_distortion": distortion,
        "wall_clearance": wall,
        "clearance_warning": bool(wall is not None and wall["before"]["min_clearance_mm"] < 0),
    }
    record["shape"], record["shape_warnings"] = shape_warnings(
        valve, free_edge_lengths_mm(arrays), distortion
    )
    return record


def check_valve_shells(heart, case_name=None):
    """Both rounded shells of the heart (a ``mesh.npz`` path or its arrays): ``{"aortic": ...,
    "pulmonary": ..., "margin_warning": bool, "clearance_warning": bool}``. Raises
    :class:`ValveShellError` for the first valve whose shell cannot be built or cleared of the wall.
    Usable on any fitted heart (the fit stage's ``mesh.npz``); ``case_name`` selects the CT aortic
    heights of case 375 (``valves.CT_AORTIC_CASES``)."""
    case = case_from_heart(heart)
    record = {valve: check_valve(case, valve, case_name) for valve in VALVES}
    record["margin_warning"] = any(record[v]["margin_warning"] for v in VALVES)
    record["clearance_warning"] = any(record[v]["clearance_warning"] for v in VALVES)
    record["shape_warning"] = any(record[v]["shape_warnings"] for v in VALVES)
    return record


def check_tricuspid_hinge(heart):
    """Hinge shape of the tricuspid template of the heart (a ``mesh.npz`` path or its arrays) as the
    valves stage will see it: plan radius min / median / max and min over max of the template's
    hinge rows, the reference plan radius of each leaflet's free edge, and the report-only warning
    ``valve_hinge_shape_outlier`` when min over max is below ``TV_HINGE_SHAPE_WARNING``. About 1 s,
    CPU; no threshold acts."""
    from cardioforger.valves.right_valve_templates import (
        ring_hinge,
        tricuspid_hinge_shape,
        tricuspid_template,
    )

    try:
        hinge = ring_hinge(case_from_heart(heart), "tricuspid", np.zeros(3))
        coarse, info = tricuspid_template(hinge["smooth"], refine=1)
    except (ValueError, KeyError, IndexError) as error:  # a report, never a refusal
        return {"unavailable": f"{type(error).__name__}: {error}", "warnings": []}
    return tricuspid_hinge_shape(coarse, info)
