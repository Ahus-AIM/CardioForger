"""Beat-frame screen of a heart's coronary trees on its first beat: the imaging fit before imaging.

    python -m cardioforger.components.ct_mesh.beat_screen --case 823 \\
        --run-folder RUN --trees TREES --output OUT [--device cuda:0]

The fit of the anatomy for imaging (``cardioforger fit-anatomy``, the route of case 879's MR) clears
the generated coronary tubes against the native heart at the source frame and four frames of the
beat; a tree squeezed in the cleft between the aortic root wall and the right ventricular outflow
fails there and nowhere earlier (case 823, seed 7: the build's lift criterion and its rest-frame
checks pass, the fit leaves 18 samples inside the root wall and the imaging readback refuses). This
module runs that fit unchanged with a candidate's trees on a beat that already exists, so that the
trees are judged in minutes (about one of CPU, three of one GPU) instead of after a rebuild of the
fat, the mesh, the preparation, the beat and the replay.

Result ``OUT/screen.json``: ``pass`` is true when the fit ran and, for both trees, no centerline
sample lies inside a native part beyond the ostial opening (the imaging readback's gate, unchanged:
``samples_inside_native_beyond_ostium == 0``). Recorded: the takeoffs, per tree the samples and
length inside, the least clearance and the opening length, the clearing's iterations and final
deficit (the gap between that deficit and the readback's least clearance is the defect of the
clearing, not of the tree), and a refusal of the fit by its own message with the worst segment, its
clearance, the failing segments and the centerline crossings of the screen. A refused or failing
tree is a result, not an error: the exit status is 0 whenever the screen could be evaluated.
Reproduced on 5 December: 823 seed 7 (18 and 10 samples, the real fit's numbers), 464 seed 4
(3 samples, the readback of that heart), 823 seed 23 (pass) and the refusals of 626 and 375.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

from cardioforger.core.hashing import file_sha256

from . import cycle


def fit_route(beat=1, period_s=cycle.DEFAULT_CYCLE_S):
    """The fit's route arguments of case 879's MR for beat ``beat`` of the cycle length
    ``period_s`` (``cycle.fit_route_arguments``: the source frame 0.252 s into the beat and the
    sweep of the beat from its first frame); beat 1 of 0.8 s is the route of the accepted cines,
    ``--time-s 0.252 --initial-pose landmarks --sweep-relative .25 .55 .04 --positions ct_mr``."""
    time_flag, frame, sweep_flag, *window = cycle.fit_route_arguments(beat, period_s)
    return (
        time_flag,
        frame,
        "--initial-pose",
        "landmarks",
        sweep_flag,
        *window,
        "--positions",
        "ct_mr",
    )


TOLERANCE_NOTE = "pass = fit ran and no sample inside a native part beyond either ostium"


def prepared_mechanics(beat_run, case):
    """The prepared case of a whole-model run: ``sac/CASE/launch-prepared/mechanics`` once the beat
    stage has made it, else ``sac/CASE/case`` (the sac stage's case; the launch directory holds
    hard links of the same files, so the lift preflight can run between the sac stage and the
    beat)."""
    sac = Path(beat_run) / "sac" / str(case)
    launch = sac / "launch-prepared" / "mechanics"
    return launch if (launch / "case.npz").is_file() else sac / "case"


CONVERSION_RECORD = "conversion-key.json"
CONVERSION_FILES = ("conversion.json", "geometry-audit.json", "geometry.npz", "vascular.json")


def conversion_key(mech, heart_sha, trees):
    """The content key of the conversion of a tree set on a prepared case: the case file, the
    heart, the registry and its two graphs, and the implementation of the conversion. The same
    conversion is asked for by the lift preflight, the screen and the imaging stage of a heart."""
    from cardioforger.components.ct_mesh import piece_reuse

    trees = Path(trees)
    implementation = piece_reuse.implementation(
        piece_reuse.running_source_root(),
        ("beat_screen",),
        closure=False,
        files=("cardioforger/anatomy/coronary_convert.py",),
    )
    return piece_reuse.make_key(
        "coronary_conversion",
        {
            "case_npz_sha256": file_sha256(Path(mech) / "case.npz"),
            "heart_sha256": heart_sha,
            "registry_sha256": file_sha256(trees / "vessel-registry.json"),
            "arterial_graph_sha256": file_sha256(trees / "arterial-graph.npz"),
            "venous_graph_sha256": file_sha256(trees / "venous-graph.npz"),
            "implementation_sha256": implementation["sha256"],
        },
    )


def _taken_conversion(folders, key, output, mech):
    """``(record, folder)`` of the first folder in ``folders`` (an earlier ``bind_and_convert``
    output) that made the same conversion, its files copied into ``output`` and the two paths that
    the conversion writes into ``vascular.json`` (the case it read and the registry copy)
    pointing at this run's; ``None`` when no folder has it or its files differ from its record."""

    for folder in map(Path, folders):
        path = folder / CONVERSION_RECORD
        if not path.is_file():
            continue
        record = json.loads(path.read_text())
        template = folder / "arterial-template"
        files = {
            name: file_sha256(template / name)
            for name in CONVERSION_FILES
            if (template / name).is_file()
        }
        if (record.get("key") or {}).get("key") != key["key"] or files != record.get("files"):
            continue
        shutil.copytree(template, output / "arterial-template")
        vascular = output / "arterial-template" / "vascular.json"
        document = json.loads(vascular.read_text())
        document["metadata"]["input"]["case_directory"] = str(Path(mech).resolve())
        document["metadata"]["input"]["registry"] = str(
            (output / "registry" / "vessel-registry.json").resolve()
        )
        vascular.write_text(json.dumps(document, indent=2) + "\n")
        return record, folder
    return None


def bind_and_convert(case, beat_run, heart, trees, output, reuse_from=()):
    """Bind the candidate registry to the beat's case and convert the arterial template.

    Returns the conversion record ``(status, takeoffs, template_path)``; raises what
    ``coronary_convert`` raises (a registry for another mesh, a refused takeoff).

    ``reuse_from``: folders of earlier ``bind_and_convert`` outputs of this heart, besides the lift
    preflight's of the same beat run (the screen's, for the imaging stage). The conversion is a
    function of the case file, the heart, the registry and its graphs and the conversion code
    (``conversion_key``); one with the same key is copied instead of computed (the registry is
    bound and checked here in any case)."""
    import numpy as np

    from cardioforger.anatomy.coronary_convert import (
        check_seat,
        convert,
        load_graph,
        registry_entry,
    )

    beat_run, heart, trees, output = Path(beat_run), Path(heart), Path(trees), Path(output)
    mech = prepared_mechanics(beat_run, case)
    heart_sha = hashlib.sha256(heart.read_bytes()).hexdigest()
    registry_dir = output / "registry"
    (registry_dir / "trees").mkdir(parents=True)
    registry = registry_dir / "vessel-registry.json"
    shutil.copy2(trees / "vessel-registry.json", registry)
    entry = registry_entry(registry, heart_sha)
    with np.load(mech / "case.npz", allow_pickle=False) as arrays:
        seat = check_seat(
            entry,
            arrays["initial_position"],
            arrays["cells"],
            arrays["triangles"],
            arrays["surface_ids"],
        )
    for side in ("arterial", "venous"):
        shutil.copy2(
            trees / Path(entry["trees"][side]["file"]).name,
            registry_dir / entry["trees"][side]["file"],
        )
        points, radius, edges = load_graph(registry, entry, side)
        if not (np.isfinite(points).all() and (radius > 0).all() and edges.min() >= 0):
            raise ValueError(f"The {side} graph of the registry is not a valid tree")
    key = conversion_key(mech, heart_sha, trees)
    earlier = [beat_run / "lift-preflight", *map(Path, reuse_from)]  # the preflight made one first
    taken = _taken_conversion(earlier, key, output, mech)
    if taken is None:
        _, report = convert(mech, registry, output / "arterial-template", mesh_sha256=heart_sha)
    conversion = json.loads((output / "arterial-template" / "conversion.json").read_text())
    takeoffs = {
        side: {
            "exit_choice_rank": row.get("exit_choice", {}).get("rank", 0),
            "turn_at_exit_deg": row.get("exit_choice", {}).get("turn_at_exit_deg"),
            "lumen_mm": row["check"]["lumen_mm"],
            "wall_mm": row["check"]["wall_mm"],
            "outside_samples": row["check"]["outside_samples"],
        }
        for side, row in conversion["takeoffs"].items()
    }

    template = output / "arterial-template"
    status = taken[0]["static_conversion_status"] if taken else report["status"]
    result = {
        "seat": seat,
        "static_conversion_status": status,
        "takeoffs": takeoffs,
        "template": str(template / "vascular.json"),
        "heart_sha256": heart_sha,
    }
    (output / CONVERSION_RECORD).write_text(
        json.dumps(
            {
                "key": key,
                "files": {name: file_sha256(template / name) for name in CONVERSION_FILES},
                "static_conversion_status": status,
                "reused_from": None if taken is None else str(taken[1]),
            },
            indent=1,
        )
        + "\n"
    )
    return result


def build_recorded_scale(trees):
    """The heart scale the build recorded for its coronary selection (``None``: none recorded). A
    fact about the pack (0.90 before 6 December 2026); no stage takes its scale from it."""
    from . import cohort_chain_report as report

    return report.recorded_build_scale(report.load(Path(trees).parent / "coronary-selection.json"))


def fit_arguments(
    case,
    beat_run,
    output,
    template,
    name,
    beat=1,
    period_s=None,
    *,
    chest,
    device="cuda:0",
):
    """The ``fit-anatomy`` arguments of the 879 route on beat ``beat`` in the named ``chest``
    (``anatomy.merged.fit_arguments``: the heart at scale 1.0, the chest scaled)."""
    from cardioforger.anatomy import merged

    beat_run = Path(beat_run)
    return merged.fit_arguments(
        prepared_mechanics_launch(beat_run, case),
        beat_run / "full-beat",
        Path(output) / "fit",
        chest=chest,
        route=fit_route(beat, period_s or cycle.DEFAULT_CYCLE_S),
        device=device,
        name=name,
        template=template,
    )


def prepared_mechanics_launch(beat_run, case):
    """The launch-prepared mechanics case of the beat stage (``sac/CASE/launch-prepared``)."""
    return Path(beat_run) / "sac" / str(case) / "launch-prepared" / "mechanics"


def parse_refusal(log_text):
    """What the fit's own refusal says: the message and, for a screen failure, the numbers of its
    verdict (status, worst segment and clearance, failing segments, centerline crossings)."""
    found = []
    for line in log_text.splitlines():
        if "Error" not in line and "failed" not in line:
            continue
        marker = line.find("screen failed: {")
        if marker < 0:
            found.append({"message": line.strip()[:300]})
            continue
        verdict = json.loads(line[marker + len("screen failed: ") :])
        minima = verdict["wall_clearance_minima"]
        worst = min(minima, key=lambda key: minima[key]["clearance_m"])
        found.append(
            {
                "message": line[: marker + len("screen failed")].strip(),
                "status": verdict["status"],
                "inside_native_myocardium_samples": verdict["inside_native_myocardium_samples"],
                "worst_segment": worst,
                "worst_clearance_mm": minima[worst]["clearance_m"] * 1e3,
                "worst_point_m": minima[worst]["point_m"],
                "failing_segments": sorted(
                    key for key, row in minima.items() if row["clearance_m"] < -1e-6
                ),
                "samples_more_than_0_2mm_inside_epicardium": verdict.get(
                    "samples_more_than_0_2mm_inside_epicardium"
                ),
                "centreline_crossings": verdict.get("nonjunction_near_centreline_crossings"),
                "junction_max_gap_m": verdict.get("junction_max_gap_m"),
            }
        )
    return found


def read_model(model_path):
    """Per tree checks and the clearing record of a fitted model's composition summary."""
    summary = json.loads(Path(model_path).read_text())["pericardium"]["composition_summary"]
    trees = {
        name: {key: value for key, value in row.items() if key != "segments"}
        for name, row in summary["coronary_tree_checks"].items()
    }
    deficits = summary["coronary_clearing"]["worst_deficit_mm_by_iteration"]
    return {
        "tree_checks": trees,
        "clearing_iterations": len(deficits),
        "clearing_final_worst_deficit_mm": deficits[-1] if deficits else None,
        # no tree checked is no pass: ``all`` of nothing is true
        "passes": bool(trees)
        and all(row["samples_inside_native_beyond_ostium"] == 0 for row in trees.values()),
    }


def screen_record(fit_exit, log_text, model_path):
    """The screen's verdict from the fit's exit status, its log and its model (if it wrote one)."""
    record = {"fit_exit": fit_exit, "rule": TOLERANCE_NOTE}
    if fit_exit == 0 and Path(model_path).is_file():
        record.update(read_model(model_path))
        record["pass"] = record.pop("passes")
    else:
        record["pass"] = False
        record["fit_refusal"] = parse_refusal(log_text)
    return record


def run(
    case,
    beat_run,
    replay,
    heart,
    trees,
    output,
    *,
    device="cuda:0",
    name=None,
    beat=1,
    period_s=cycle.DEFAULT_CYCLE_S,
    chest,
):
    """Bind, convert, fit, read back; writes ``output/screen.json`` and returns it. The fit reads
    beat ``beat`` of the record (cycle length ``period_s``); both are in the result."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    result = {
        "case": str(case),
        "trees": str(trees),
        "beat_run": str(beat_run),
        "replay": str(replay),
        "beat": beat,
        "cycle_length_s": period_s,
        "chest": chest,  # the registered chest of the fit, named
    }
    result["conversion"] = bind_and_convert(case, beat_run, heart, trees, output)
    from cardioforger.anatomy import merged

    # the build recorded the scale its coronaries were screened at (0.90 before 6 December 2026);
    # the screen judges the trees at the scale of the rule, whatever the pack records
    result["heart_scale"] = {
        "scale": merged.HEART_SCALE,
        "build_recorded": build_recorded_scale(trees),
        "rule": "heart scale is always 1.0; the chest scales (anatomy.merged)",
    }
    result["chest_identity"] = merged.chest_identity(chest)
    arguments = fit_arguments(
        case,
        beat_run,
        output,
        result["conversion"]["template"],
        name or f"screen-{case}",
        beat,
        period_s,
        chest=chest,
        device=device,
    )
    command = merged.fit_process(arguments)
    with (output / "fit.log").open("w") as log:
        done = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
    # the imaging stage reads the screen's fit in place when its inputs are the same
    # (cohort_imaging.fit_reuse)
    result["screen"] = screen_record(
        done.returncode, (output / "fit.log").read_text(), output / "fit" / "model.json"
    )
    result["pass"] = result["screen"]["pass"]
    (output / "screen.json").write_text(json.dumps(result, indent=1, default=float) + "\n")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--case", required=True)
    parser.add_argument(
        "--run-folder", type=Path, help="holds beat/run, beat/inputs/heart.npz, replay-run/replay"
    )
    parser.add_argument("--beat-run", type=Path)
    parser.add_argument("--heart", type=Path)
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--trees", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--beat", type=int, default=1, help="the beat of the record the fit reads (default 1)"
    )
    parser.add_argument(
        "--cycle-length-s",
        type=float,
        default=cycle.DEFAULT_CYCLE_S,
        help="the cycle length of the record (default 0.8 s)",
    )
    parser.add_argument(
        "--chest",
        required=True,
        help="the registered chest (chest_assets.json) to fit the heart in",
    )
    args = parser.parse_args(argv)
    folder = args.run_folder
    beat_run = args.beat_run or (folder / "beat" / "run" if folder else None)
    heart = args.heart or (folder / "beat" / "inputs" / "heart.npz" if folder else None)
    replay = args.replay or (folder / "replay-run" / "replay" if folder else None)
    if None in (beat_run, heart, replay):
        parser.error("give --run-folder or all of --beat-run, --heart and --replay")
    result = run(
        args.case,
        beat_run,
        replay,
        heart,
        args.trees,
        args.output,
        device=args.device,
        beat=args.beat,
        period_s=cycle.validate(args.cycle_length_s),
        chest=args.chest,
    )
    verdict = "pass" if result["pass"] else "FAIL"
    print(
        f"case {args.case}: screen {verdict}: {json.dumps(result['screen'], default=float)[:1500]}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
