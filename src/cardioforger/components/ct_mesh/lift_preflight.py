"""Lift preflight of a heart's coronary trees on its prepared case (the fit's lift, on the CPU).

    python -m cardioforger.components.ct_mesh.lift_preflight --case 823 \\
        --run-folder RUN --trees TREES --output OUT

The build's ``coronary_qa.lift_outcome`` lifts the tree on the heart as built (the CT start frame).
The fit lifts it in the prepared case's unloaded reference (``case.npz`` ``nodes``, produced by the
preparation stage; 4 mm from the CT frame on average and up to 14 to 22 mm on the hearts measured),
at heart scale 1.0 (``anatomy.merged.HEART_SCALE``, the scale of the screen and the imaging stage;
a build made before 6 December 2026 was screened at 0.90). Case 870 passed
the build's check (-0.0008 mm) and was refused by the fit at -1.86 mm for that reason. This module
runs the fit's own steps on the prepared case, after the preparation stage and before the beat:
the registry is bound to the case and the arterial template converted into the reference frame
(``coronary_convert.convert``, as ``beat_screen`` does), the template is used as the fit
uses it, and ``pericardium_v2_prepare.lift_and_screen`` (lift, clearance repair, screen, local
repair) runs with the epicardial distance and the screen of ``coronary_qa.lift_on_template`` (CUDA
when the process has a device, else the CPU reference operators). About 2 minutes on the CPU.

Result ``OUT/preflight.json``: the lifted-screen verdict with the fit's fields (status, worst wall
clearance and segment, failing segments, samples in the myocardium, crossings, repair steps), the
frame difference to the CT frame, and ``pass``. It reads the reference frame only: the later frames
of the beat enter the fit at the clearing (native clearance at five frames, the cleared screen and
the readback), which ``beat_screen`` judges after the beat. Report only.
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path

import numpy as np


def prepared_heart(mechanics, registry_entry):
    """The heart of a prepared case as the QA's ``heart`` mapping, in the unloaded reference frame
    (``nodes``) with the CT frame (``initial_position``) kept for the scaling center."""
    ref = registry_entry["reference"]
    n, m, k = int(ref["nodes"]), int(ref["cells"]), int(ref["triangles"])
    with np.load(Path(mechanics) / "case.npz", allow_pickle=False) as case:
        heart = {
            "nodes": np.asarray(case["nodes"][:n], np.float64),
            "cells": np.asarray(case["cells"][:m]),
            "labels": np.asarray(case["parameters"][:m, 10]).astype(int),
            "triangles": np.asarray(case["triangles"][:k]),
            "surface_ids": np.asarray(case["surface_ids"][:k]),
        }
        start = np.asarray(case["initial_position"][:n], np.float64)
    return heart, start


def preflight(case, beat_run, heart_npz, trees, output, reuse_from=()):
    """Bind, convert and lift; returns the record (also written to ``output/preflight.json``).

    The lift runs at heart scale 1.0 (``anatomy.merged.HEART_SCALE``), the scale the screen and
    the imaging stage judge at; the scale the build recorded is in the record as
    ``build_recorded_heart_scale``.

    ``reuse_from``: lift-preflight folders of earlier runs of this heart. Its conversion of the
    arterial template (the larger part of the time) is taken from the first that made the same
    conversion (``beat_screen.conversion_key``: the case file, the heart, the registry and graphs
    and the code); the lift and the screen below always run on this run's case."""
    from cardioforger.anatomy import pericardium_v2_prepare as P
    from cardioforger.anatomy.coronary_convert import registry_entry
    from cardioforger.anatomy.merged import HEART_SCALE
    from cardioforger.components.ct_mesh import beat_screen, coronary_qa

    started = time.time()
    output = Path(output)
    output.mkdir(parents=True)
    conversion = beat_screen.bind_and_convert(
        case, beat_run, heart_npz, trees, output, reuse_from=reuse_from
    )
    mechanics = beat_screen.prepared_mechanics(beat_run, case)
    entry = registry_entry(output / "registry" / "vessel-registry.json", conversion["heart_sha256"])
    heart, start = prepared_heart(mechanics, entry)
    scale = HEART_SCALE
    chambers = np.unique(heart["triangles"][np.isin(heart["surface_ids"], (130, 131, 132, 133))])
    centre = start[chambers].mean(0)  # the fit's heart scale: the CT frame's chamber centroid
    with tempfile.TemporaryDirectory(prefix="lift-preflight-") as folder:
        graph = Path(folder) / "arterial-graph.npz"
        arterial = output / "registry" / entry["trees"]["arterial"]["file"]
        graph.write_bytes(arterial.read_bytes())
        prepared = coronary_qa._prepare(heart, graph)
        template = P.coronary_template(conversion["template"])
        record = coronary_qa.lift_on_template(prepared, template, scale, centre)
    shift = np.linalg.norm(heart["nodes"] - start, axis=1) * 1e3
    record["build_recorded_heart_scale"] = beat_screen.build_recorded_scale(trees)
    record["frame"] = {
        "reference_minus_ct_frame_mm": {
            "mean": float(shift.mean()),
            "p95": float(np.percentile(shift, 95)),
            "max": float(shift.max()),
        },
        "frame_of_the_lift": "case nodes (unloaded reference) scaled about the CT chamber centroid",
    }
    record["conversion"] = {k: conversion[k] for k in ("static_conversion_status", "takeoffs")}
    key_file = output / beat_screen.CONVERSION_RECORD  # written by ``bind_and_convert``
    record["conversion"]["reused_from"] = (
        json.loads(key_file.read_text()).get("reused_from") if key_file.is_file() else None
    )
    record["seconds_total"] = time.time() - started
    (output / "preflight.json").write_text(json.dumps(record, indent=1, default=float) + "\n")
    return record


def summary(record):
    """The numbers of a preflight record that a stage record and a receipt keep."""
    crossings = []
    fallback = record.get("fallback") or {}
    verdict = fallback.get("replaced_verdict") or {}
    for pair, distance_mm in verdict.get("crossings", []):
        crossings.append({"segments": pair, "min_centreline_distance_mm": distance_mm})
    return {
        "pass": record["pass"],
        "status": record["status"],
        "worst_segment": record["worst_segment"],
        "worst_clearance_mm": record["worst_clearance_mm"],
        "failing_segments": record["failing_segments"],
        "samples_inside_myocardium": record["samples_inside_myocardium"],
        "local_repair_steps": record["local_repair_steps"],
        "crossings_of_the_refused_first_lift": crossings,
        "fallback_rule": fallback.get("used_rule"),
        "heart_scale": record["heart_scale"],
        "build_recorded_heart_scale": record.get("build_recorded_heart_scale"),
        "conversion_reused_from": (record.get("conversion") or {}).get("reused_from"),
        "frame_shift_mm": record["frame"]["reference_minus_ct_frame_mm"],
        "seconds": record["seconds_total"],
    }


def refusal_text(record, output):
    """One line for the refusal: the verdict the fit would raise, with its numbers."""
    numbers = summary(record)
    crossings = "; ".join(
        f"{'/'.join(c['segments'])} {c['min_centreline_distance_mm']:.4f} mm"
        for c in numbers["crossings_of_the_refused_first_lift"]
    )
    return (
        f"the fit's lift on the prepared case is {record['status']}: worst wall clearance "
        f"{record['worst_clearance_mm']:+.4f} mm on {record['worst_segment']}, failing "
        f"{record['failing_segments']}, centreline crossings [{crossings}] at heart scale "
        f"{record['heart_scale']} (the build recorded "
        f"{record.get('build_recorded_heart_scale')}; record "
        f"{Path(output) / 'lift-preflight' / 'preflight.json'})"
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--case", required=True)
    parser.add_argument("--run-folder", type=Path)
    parser.add_argument("--beat-run", type=Path)
    parser.add_argument("--heart", type=Path)
    parser.add_argument("--trees", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    folder = args.run_folder
    beat_run = args.beat_run or (folder / "beat" / "run" if folder else None)
    heart = args.heart or (folder / "beat" / "inputs" / "heart.npz" if folder else None)
    if None in (beat_run, heart):
        parser.error("give --run-folder or both --beat-run and --heart")
    record = preflight(args.case, beat_run, heart, args.trees, args.output)
    print(
        f"case {args.case}: lift preflight {'pass' if record['pass'] else 'FAIL'}: "
        f"{record['status']}, worst wall clearance {record['worst_clearance_mm']:+.4f} mm "
        f"on {record['worst_segment']}, failing {record['failing_segments']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
