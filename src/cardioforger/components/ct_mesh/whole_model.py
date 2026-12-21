"""One command for the heart stage of the whole model of a CT case (experimental).

    python -m cardioforger.components.ct_mesh.whole_model run --output DIR [--config JSON]
        [--device cuda:0] [--to STAGE] [--dry-run] [sac options]

Stages (``DIR/stages/NN-name.json`` holds each one's identity, command, exit code, wall seconds
and the GPU and concurrent compute processes seen at its start). The pericardium model is the
fixed tight sac with the combined law (``sac_defaults``):

  0 assembly      heart mesh + simulated fat (label 2001) -> ``input/<case>/mesh.npz`` and
                  ``input/SHA256SUMS`` (the run viewer's key to the coronary trees of this mesh)
  1 preparation   ``ct_mesh.pipeline`` (pad on the myocardium, fat attached, declared fat
                  material)
  2 aortic_wall   ``ct_mesh.aortic_wall prepare``: calibrated stiffening -> ``stiffened/<case>``
  3 sac           ``ct_mesh.fixed_sac_case`` on the stiffened case -> ``sac/<case>``: pad cut,
                  the tight sac and its signed distance field are built (``sac_field.npz``), the
                  stiffening and wave files are carried; the exit check re-reads the builder
                  checks, the wave-file verification and the field hash (named refusals, no
                  fallback to the pad)
  4 valves        ``ct_mesh.valves prepare`` twice on the case that the beats run on
  5 beats         ``ct_mesh.first_beat run ... --valves --aortic-lumen`` (start-up acceptance); the
                  segmented wave lumen is the default when stage 2 wrote ``aortic-wave.npz``;
                  the exit check refuses a run whose ventricles do not activate
                  (``ventricular_capture``: below 0.99 of the cells of either ventricle in a beat)
  6 replay        ``ct_mesh.whole_model_replay`` (resolved 3D flow, both hearts) of the last beat of
                  stage 5 -> ``DIR/replay``; exit needs a complete replay, no non-converged substep
                  and, with the lumen coupling, the record/replay lumen volume agreement
  7 receipt       ``whole-model.json``: wall seconds, identities, per-beat health, replay checks

The earlier chain without stage 3 (the groove-following pad on the myocardium as the
pericardium) was removed on 7 December 2026; its records (28 November) are reproducible from the
git history before that commit. Sac options:
film stiffness, offset, smoothing sigma, added fluid (effusion), capacity reduction
(constriction), load ramp, backstop and crossed area limit, and the bilinear film (outward stiffness
ratios of the muscle and the fat faces, blend width, film stiffness per wall label).

The default config names the case 250 inputs by artifact-root-relative path and sha256. The source
is copied to ``DIR/source-pin`` and every stage imports only that copy. A stage is reused only
when its stage json exists, exited 0 and every recorded input identity (files, options, source
tree) is unchanged; otherwise it and every later stage run again (the older output is moved to
``DIR/stale``). The beats and replay stages are never reused: a repeat needs a new DIR. Nothing here
refuses or waits for a busy GPU; the concurrent load is recorded. No check is bypassable.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from cardioforger.components.ct_mesh import (
    cycle,
    sac_defaults,
    stage_reuse,
    valve_start_pose,
    ventricular_capture,
    vessel_table,
)
from cardioforger.core.hashing import file_sha256

CONFIG = Path(__file__).resolve().parent / "configs" / "whole-model-case250.json"
STAGES = (
    "assembly",
    "preparation",
    "aortic_wall",
    "sac",
    "valves",
    "beats",
    "replay",
    "receipt",
)
NEVER_REUSED = ("beats", "replay")
ELECTRICAL_OVERLAY_FILE = "electrical-overlay.json"
CIRCULATION_REFERENCE_KEYS = ("circulation_reference_lv_ml",)


def circulation_reference(beats):
    """The beat's ``--circulation-reference-lv-ml`` as arguments (the overlay key
    ``circulation_reference_lv_ml``: a shape study that holds its parent's circulation); none when
    it is not set."""
    value = beats.get("circulation_reference_lv_ml")
    return [] if value is None else ["--circulation-reference-lv-ml", repr(float(value))]


# ``data/ct<N>-mesh`` holds the finished heart and fat of case N (pack ``bootstrap/ct<N>-mesh``: the
# files of the repository's own rebuild); ``load_config`` checks their sha256.
MODULE = "cardioforger.components.ct_mesh"


class WholeModelError(RuntimeError):
    """A named, non-bypassable failure of the whole-model chain."""


# ----------------------------------------------------------------------------- config


def case_config(case):
    """The whole-model config of ``case``: ``configs/whole-model-case<case>.json`` (case 250), else
    the one inside the unpacked mesh pack ``data/ct<case>-mesh`` (named error with the unpack
    command when it is absent)."""
    from cardioforger.components.ct_mesh import ct_inputs
    from cardioforger.core.artifacts import data_root, require_unpacked

    named = CONFIG.parent / f"whole-model-case{case}.json"
    if named.is_file():
        return named
    return require_unpacked(
        data_root() / ct_inputs.data_name(case, "mesh") / "whole-model-config.json",
        ct_inputs.unpack_command(case, "mesh"),
    )


def load_config(path=CONFIG, artifact_root=None):
    """The config with its input files resolved and their sha256 checked."""
    from cardioforger.components.ct_mesh.ct_inputs import unpack_command_for
    from cardioforger.core.artifacts import require_unpacked, resolve_input

    config = json.loads(Path(path).read_text())
    if config.get("schema") != "ct-whole-model-config-v1":
        raise WholeModelError(f"{path} is not a whole-model config")
    config["case"] = str(config["case"])
    for key in ("heart", "fat"):
        entry = config[key]
        resolved = resolve_input(entry["path"], artifact_root)
        if Path(entry["path"]).parts[:1] == ("data",) and not resolved.is_file():
            require_unpacked(  # the rebuilt or unpacked finished mesh
                resolved,
                f"{unpack_command_for(Path(entry['path']).parts[1])} "
                "(or the rebuild: python -m cardioforger.components.ct_mesh.rebuild)",
            )
        if not resolved.is_file():
            raise WholeModelError(f"InputMissing: {key} {resolved}")
        actual = file_sha256(resolved)
        if actual != entry["sha256"]:
            raise WholeModelError(
                f"InputShaMismatch: {key} {resolved} is {actual}, the config says {entry['sha256']}"
            )
        entry["resolved"] = str(resolved)
    if config.get("settings"):
        entry = config["settings"]
        resolved = resolve_input(entry["path"], artifact_root)
        if not resolved.is_file() or file_sha256(resolved) != entry["sha256"]:
            raise WholeModelError(f"InputShaMismatch: settings {resolved}")
        entry["resolved"] = str(resolved)
    lift = config.get("coronary_lift_preflight")
    if (
        lift
    ):  # the coronary trees of the lift preflight: a pack's ``data/ct<N>-mesh/trees`` or a folder
        folder = resolve_input(lift["trees"], artifact_root)
        registry = folder / "vessel-registry.json"
        if Path(lift["trees"]).parts[:1] == ("data",) and not registry.is_file():
            require_unpacked(registry, unpack_command_for(Path(lift["trees"]).parts[1]))
        if not registry.is_file():
            raise WholeModelError(f"InputMissing: coronary_lift_preflight trees {folder}")
        lift["resolved"] = str(folder)
    if "vessel_table" in config:
        source = vessel_table.resolve_path(config["vessel_table"]).resolve()
        config["vessel_table"] = str(source)
        config["vessel_table_sha256"] = vessel_table.read(source).sha256()
    rule = config.get("pad", {}).get("rule")
    if rule is not None:
        from cardioforger.components.ct_mesh import pad

        if rule not in pad.PAD_RULES:
            raise WholeModelError(f"unknown pad rule {rule!r}; rules: {', '.join(pad.PAD_RULES)}")
    return config


# ----------------------------------------------------------------------------- source pin
def source_tree_sha(src):
    digest = hashlib.sha256()
    for path in sorted(Path(src).rglob("*.py")):
        digest.update(str(path.relative_to(src)).encode())
        digest.update(file_sha256(path).encode())
    return digest.hexdigest()


def pin_source(output):
    """``output/source-pin``: a copy of this source tree (reused when present) and its identity."""
    import cardioforger

    live = Path(cardioforger.__file__).resolve().parents[1]
    pin = Path(output) / "source-pin"
    if not (pin / "src").is_dir():
        shutil.copytree(live, pin / "src", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        git = lambda *a: subprocess.run(  # noqa: E731
            ["git", "-C", str(live), *a], capture_output=True, text=True
        ).stdout.strip()
        (pin / "pinned-source.json").write_text(
            json.dumps(
                {
                    "commit": git("rev-parse", "HEAD"),
                    "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
                    "uncommitted_in_source": git("status", "--porcelain", "--", str(live)) or None,
                    "source_tree_sha256": source_tree_sha(pin / "src"),
                },
                indent=1,
            )
            + "\n"
        )
    return pin


def pinned_environment(pin):
    from cardioforger.core.artifacts import DATA_ENVIRONMENT_VARIABLE, data_root

    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(Path(pin) / "src")
    # The pin is a source copy without the checkout's ``data/``: the stages read the unpacked
    # packages of the checkout that launched them.
    environment[DATA_ENVIRONMENT_VARIABLE] = str(data_root())
    overlay = environment.get("CARDIAC_RAW_CT_RUNTIME_SITE")
    if overlay:
        declared = (data_root() / "raw-ct-heart-v1" / "joint_remesh_runtime").resolve()
        if Path(overlay).resolve() != declared or not declared.is_dir():
            raise WholeModelError("RawCTRuntimeChanged: expected the frozen joint-remesh overlay")
        environment["PYTHONPATH"] += os.pathsep + str(declared)
    environment.setdefault("PYTHONUNBUFFERED", "1")
    return environment


def assert_import_path(pin, environment):
    """Every stage must import this package from the pinned copy, never the live tree."""
    seen = subprocess.run(
        [sys.executable, "-c", "import cardioforger; print(cardioforger.__file__)"],
        capture_output=True,
        text=True,
        env=environment,
    ).stdout.strip()
    if not seen.startswith(str(Path(pin) / "src")):
        raise WholeModelError(f"WrongImportPath: {seen} is not inside {pin}/src")
    return seen


# ----------------------------------------------------------------------------- stage records
def stage_path(output, index):
    return Path(output) / "stages" / f"{index:02d}-{STAGES[index]}.json"


def read_stage(output, index):
    path = stage_path(output, index)
    return json.loads(path.read_text()) if path.is_file() else None


def reusable(output, index, identity):
    """A stage is reused only when its json exists, exited 0 and its identity is unchanged."""
    if STAGES[index] in NEVER_REUSED:
        return False
    record = read_stage(output, index)
    return bool(record) and record.get("exit_code") == 0 and record.get("identity") == identity


def retire(output, directories):
    """Move the outputs of a stage that runs again aside (never delete)."""
    stale = Path(output) / "stale" / time.strftime("%Y%m%dT%H%M%S")
    for name in directories:
        source = Path(output) / name
        if source.exists() or source.is_symlink():
            stale.mkdir(parents=True, exist_ok=True)
            source.rename(stale / name)


def concurrent_load(device):
    """GPU records and every compute process on the machine, for the timing's context."""
    try:
        from cardioforger.components.ct_mesh import first_beat

        gpu = first_beat.gpu_record(device)
    except Exception as error:  # recorded, the load is context and never a gate
        gpu = {"error": str(error)}
    apps = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=gpu_bus_id,pid,used_memory",
            "--format=csv,noheader",
        ],
        capture_output=True,
        text=True,
    ).stdout.strip()
    return {"gpu": gpu, "compute_processes": apps.splitlines()}


# ----------------------------------------------------------------------------- exit checks
def check_preparation(case_dir):
    """Contract without fail or unknown; launch gate allowed without overrides."""
    record = json.loads((Path(case_dir) / "pipeline.json").read_text())
    counts = record["contract"]["counts"]
    if counts["fail"] or counts["unknown"]:
        raise WholeModelError(f"ContractNotClean: {counts}")
    gate = record["launch_gate"]
    if not gate["allowed"] or gate["overrides"]:
        raise WholeModelError(f"LaunchGateBlocked: {gate}")
    return {"contract": counts, "launch_gate": gate}


def wave_preparation(output_dir):
    """The wave lumen geometry stage 2 writes beside the stiffened case (the default lumen)."""
    path = Path(output_dir) / "aortic-wave.json"
    if not (Path(output_dir) / "aortic-wave.npz").is_file() or not path.is_file():
        raise WholeModelError("AorticWaveMissing: stage 2 wrote no aortic-wave geometry")
    record = json.loads(path.read_text())
    return {
        "segments": record["segments"],
        "centreline_length_mm": record["centreline_length_mm"],
        "characteristic_impedance_mmhg_s_ml": record["characteristic_impedance_mmhg_s_ml"],
        "predicted_transit_time_ms": record["predicted_transit_time_ms"],
        "segment_compliance_sum_ml_per_mmhg": record["total_compliance_ml_per_mmhg"],
        "closure_difference_ml": record["closure_difference_ml"],
        "geometry_sha256": record["sha256"],
    }


def check_aortic_wall(output_dir, wall):
    """The written factor and the ladder points next to it converged, and a positive selection.
    A ladder point further away does not enter the result: one that did not converge is reported
    (``not_converged_factors``), not refused. ``wall`` is the ``aortic_wall`` block of the config:
    an absolute target, or a share of the case's SysArtCompli (the stage resolved it: the record
    names the number and the compliance)."""
    if not isinstance(wall, dict):  # an absolute target given as a number
        wall = {"target_wall_compliance_ml_per_mmhg": wall}
    record = json.loads((Path(output_dir) / "aortic-wall.json").read_text())
    rows = record["calibration"]
    unmeasured = [row["factor"] for row in rows if not row["measured"]]
    chosen = record["factor"]
    used = {
        chosen,
        max((row["factor"] for row in rows if row["factor"] < chosen), default=chosen),
        min((row["factor"] for row in rows if row["factor"] > chosen), default=chosen),
    }
    if used.intersection(unmeasured):
        raise WholeModelError(f"CalibrationNotConverged: factors {unmeasured}")
    if "target_share_of_sys_art_compli" in wall:
        compliance = record["sys_art_compli_ml_per_mmhg"]
        mismatch = (
            abs(
                record["target_wall_compliance_ml_per_mmhg"]
                - wall["target_share_of_sys_art_compli"] * compliance
            )
            > 1e-12 * compliance
        )
    else:
        mismatch = (
            abs(
                record["target_wall_compliance_ml_per_mmhg"]
                - wall["target_wall_compliance_ml_per_mmhg"]
            )
            > 0
        )
    if record["selected_cells"] <= 0 or mismatch:
        raise WholeModelError("AorticWallRecordMismatch: selection or target")
    return {
        "target_wall_compliance_ml_per_mmhg": record["target_wall_compliance_ml_per_mmhg"],
        "sys_art_compli_ml_per_mmhg": record.get("sys_art_compli_ml_per_mmhg"),
        "target_share_of_sys_art_compli": record.get("target_share_of_sys_art_compli"),
        "factor": record["factor"],
        "ladder": record.get("ladder"),
        "not_converged_factors": unmeasured,
        "selected_cells": record["selected_cells"],
        "measured_wall_compliance_ml_per_mmhg": record["measured_wall_compliance_ml_per_mmhg"],
        "wave": wave_preparation(output_dir),
    }


def check_valves_on_stiffened(valves_dir, stiffened_case_dir, error="ValvesNotOnSacCase"):
    receipt = json.loads((Path(valves_dir) / "ct-valves.json").read_text())
    actual = file_sha256(Path(stiffened_case_dir) / "case/case.npz")
    if receipt["case_npz_sha256"] != actual:
        raise WholeModelError(error)
    checks = {"case_npz_sha256": actual}
    records = receipt.get("right_valve_records")
    if records:  # report only: the tricuspid depth level, its fallback chords and the warnings
        depth = records["tricuspid_depth"]
        checks["tricuspid"] = {
            "depth_level_taken": depth["level_taken"],
            "papillary_depth_mm": depth["papillary_depth_mm"],
            "depth_levels_refused": [t["depth_factor"] for t in depth["levels"] if t["reason"]],
            "fallback_chords": records["tricuspid_chord_route_fallback"]["used"],
            "warnings": records["warnings"],
        }
        pose = records.get("start_pose")
        if pose:  # report only: what the relaxation did
            checks["tricuspid"]["start_pose"] = {"status": pose["status"]}
            if pose["status"] == "applied":
                relaxed = pose["valves"]["tricuspid"]
                checks["tricuspid"]["start_pose"].update(
                    applied=pose["applied"],
                    move_from_reference_mm=relaxed["move_from_start_mm"]["max"],
                    chord_length_over_rest_max=relaxed["chord_length_over_rest_max"]["relaxed"],
                    orifice_area_mm2=relaxed["orifice_area_mm2"],
                    settled_from_s=relaxed["settled_from_s"],
                )
    return checks


# ----------------------------------------------------------------------------- the fixed sac
SAC_OPTION_NAMES = (
    "film_stiffness_pa_per_m",
    "film_damping_pa_s_per_m",
    "film_patch",
    "film_stiffness_fat_pa_per_m",
    "film_outward_stiffness_ratio",
    "film_outward_stiffness_ratio_fat",
    "film_outward_blend_width_mm",
    "film_stiffness_by_label",
    "offset_mm",
    "smoothing_sigma_mm",
    "added_fluid_ml",
    "capacity_reduction_ml",
    "load_ramp_s",
    "backstop",
    "crossed_area_limit",
    "newton_globalization",
)
# the builder checks that a sac case must pass (``fixed_sac.check_fixed_sac`` and the case's own)
SAC_CHECKS = (
    "fixed_sac_rest_gap",
    "fixed_sac_no_node_through",
    "fixed_sac_no_island",
    "fixed_sac_oriented_manifold_open_rim",
    "fixed_sac_min_sheet_width",
    "fixed_sac_cavities_sealed",
    "fixed_sac_hole_loops_accounted",
    "fixed_sac_fixed_nodes",
    "fixed_sac_tags_known",
    "fixed_sac_mouth_exclusion",
)


def sac_options(**given):
    """The sac options of a run: the declared defaults of ``sac_defaults`` unless given.

    ``smoothing_sigma_mm`` 0 or None is the unsmoothed rule; the effusion, constriction and ramp
    options default to zero (the normal heart). Invalid values are named errors.
    """
    unknown = set(given) - set(SAC_OPTION_NAMES)
    if unknown:
        raise WholeModelError(f"UnknownSacOption: {sorted(unknown)}")
    options = {
        "film_stiffness_pa_per_m": sac_defaults.DEFAULT_FILM_STIFFNESS_PA_PER_M,
        "film_damping_pa_s_per_m": sac_defaults.DEFAULT_FILM_DAMPING_PA_S_PER_M,
        "film_patch": sac_defaults.DEFAULT_FILM_PATCH,
        "film_stiffness_fat_pa_per_m": sac_defaults.DEFAULT_FILM_STIFFNESS_FAT_PA_PER_M,
        "offset_mm": sac_defaults.DEFAULT_FILM_OFFSET_M * 1e3,
        "smoothing_sigma_mm": (sac_defaults.DEFAULT_SMOOTHING_SIGMA_M or 0.0) * 1e3,
        "added_fluid_ml": 0.0,
        "capacity_reduction_ml": 0.0,
        "load_ramp_s": None,
        "backstop": sac_defaults.DEFAULT_BACKSTOP,
        "crossed_area_limit": sac_defaults.DEFAULT_CROSSED_AREA_LIMIT,
        "newton_globalization": sac_defaults.DEFAULT_NEWTON_GLOBALIZATION,
    }
    options.update({k: v for k, v in given.items() if v is not None})
    # the bilinear film is named in the options (and so in the stage identity) only when it is on
    ratio = options.pop(
        "film_outward_stiffness_ratio", sac_defaults.DEFAULT_FILM_OUTWARD_STIFFNESS_RATIO
    )
    ratio_fat = options.pop(
        "film_outward_stiffness_ratio_fat", sac_defaults.DEFAULT_FILM_OUTWARD_STIFFNESS_RATIO_FAT
    )
    width = options.pop(
        "film_outward_blend_width_mm", sac_defaults.DEFAULT_FILM_OUTWARD_BLEND_WIDTH_M * 1e3
    )
    if not (
        np.isfinite(ratio)
        and ratio >= 1.0
        and np.isfinite(ratio_fat)
        and ratio_fat >= 1.0
        and np.isfinite(width)
        and width > 0
    ):
        raise WholeModelError(
            f"FilmOutwardInvalid: ratio {ratio}, fat {ratio_fat}, blend width {width} mm"
        )
    try:
        by_label = sac_defaults.normalise_film_stiffness_by_label(
            options.pop("film_stiffness_by_label", None)
        )
    except ValueError as error:
        raise WholeModelError(str(error)) from None
    if by_label:  # named (and so in the stage identity) only when there is one
        options["film_stiffness_by_label"] = sac_defaults.format_film_stiffness_by_label(by_label)
    if ratio != 1.0 or ratio_fat != 1.0 or any(r != 1.0 for _, r in by_label.values()):
        options["film_outward_stiffness_ratio"] = float(ratio)
        options["film_outward_blend_width_mm"] = float(width)
        if ratio_fat != 1.0:
            options["film_outward_stiffness_ratio_fat"] = float(ratio_fat)
    if not (
        np.isfinite(options["film_stiffness_pa_per_m"]) and options["film_stiffness_pa_per_m"] > 0
    ):
        raise WholeModelError(f"FilmStiffnessInvalid: {options['film_stiffness_pa_per_m']}")
    if not (np.isfinite(options["offset_mm"]) and options["offset_mm"] > 0):
        raise WholeModelError(f"SacOffsetInvalid: {options['offset_mm']}")
    for name in (
        "film_damping_pa_s_per_m",
        "smoothing_sigma_mm",
        "added_fluid_ml",
        "capacity_reduction_ml",
    ):
        if not (np.isfinite(options[name]) and options[name] >= 0):
            raise WholeModelError(f"SacOptionInvalid: {name} = {options[name]}")
    if options["film_patch"] not in ("all", "epicardium"):
        raise WholeModelError(f"FilmPatchUnknown: {options['film_patch']!r}")
    if options["film_patch"] == "epicardium" and not (
        np.isfinite(options["film_stiffness_fat_pa_per_m"])
        and 0.0 <= options["film_stiffness_fat_pa_per_m"] <= options["film_stiffness_pa_per_m"]
    ):
        raise WholeModelError(f"FilmStiffnessFatInvalid: {options['film_stiffness_fat_pa_per_m']}")
    if options["backstop"] not in ("contact", "none"):
        raise WholeModelError(f"SacBackstopUnknown: {options['backstop']!r}")
    if not (np.isfinite(options["crossed_area_limit"]) and 0 < options["crossed_area_limit"] < 1):
        raise WholeModelError(f"SacCrossedAreaLimitInvalid: {options['crossed_area_limit']}")
    if options["newton_globalization"] not in ("none", "backtracking"):
        raise WholeModelError(f"NewtonGlobalizationUnknown: {options['newton_globalization']!r}")
    ramp = options["load_ramp_s"]
    if ramp is not None and not (np.isfinite(ramp) and ramp >= 0):
        raise WholeModelError(f"SacOptionInvalid: load_ramp_s = {ramp}")
    return options


def check_sac(sac_case_dir, options):
    """Re-read the sac case: builder checks, wave files, field and law parameters, all named.

    Nothing is recomputed; the record the builder wrote is held against the plan.
    """
    case_dir = Path(sac_case_dir)
    record = json.loads((case_dir / "case/case.json").read_text()).get("fixed_sac")
    if not record:
        raise WholeModelError("SacRecordMissing: case.json has no fixed_sac record")
    field = case_dir / "case/sac_field.npz"
    if not field.is_file():
        raise WholeModelError("SacFieldMissing: case/sac_field.npz")
    if file_sha256(field) != record["field"]["sha256"]:
        raise WholeModelError("SacFieldHashMismatch: sac_field.npz differs from the record")
    checks = {c["name"]: c for c in record["checks"]}
    missing = [n for n in SAC_CHECKS if n not in checks]
    failed = [n for n, c in checks.items() if c["status"] != "pass"]
    if missing or failed:
        raise WholeModelError(f"SacChecksFailed: missing {missing}, not passed {failed}")
    wave = record.get("wave_lumen_files")
    if not wave or not wave.get("verified") or not wave.get("stiffened_parameters_equal"):
        raise WholeModelError(f"SacWaveFilesNotVerified: {wave}")
    for name in ("aortic-wave.npz", "aortic-wave.json", "aortic-wall.json", "aortic-wall-mask.npy"):
        if not (case_dir / name).is_file():
            raise WholeModelError(f"SacCaseWithoutStiffening: {name} was not carried")
    expected = {
        "film_stiffness_pa_per_m": options["film_stiffness_pa_per_m"],
        "film_damping_pa_s_per_m": options["film_damping_pa_s_per_m"],
        "added_fluid_ml": options["added_fluid_ml"],
        "capacity_reduction_ml": options["capacity_reduction_ml"],
        **(
            {"crossed_area_limit": options["crossed_area_limit"]}
            if options["backstop"] == "none"
            else {}
        ),
    }
    if record.get("film_patch", "all") != options["film_patch"] or (
        options["film_patch"] == "epicardium"
        and record.get("film_stiffness_fat_pa_per_m") != options["film_stiffness_fat_pa_per_m"]
    ):
        raise WholeModelError(f"SacRecordMismatch: film patch {record.get('film_patch')}")
    if record.get("backstop", "contact") != options["backstop"]:
        raise WholeModelError(f"SacRecordMismatch: backstop {record.get('backstop')}")
    outward = {
        key: options.get(key, default)
        for key, default in (
            ("film_outward_stiffness_ratio", 1.0),
            ("film_outward_stiffness_ratio_fat", 1.0),
        )
    }
    outward_width = options.get("film_outward_blend_width_mm")
    if any(record.get(key, 1.0) != value for key, value in outward.items()) or record.get(
        "film_outward_blend_width_m"
    ) != (None if outward_width is None else outward_width * 1e-3):
        raise WholeModelError(
            "SacRecordMismatch: bilinear film "
            f"{record.get('film_outward_stiffness_ratio')} / "
            f"{record.get('film_outward_stiffness_ratio_fat')} / "
            f"{record.get('film_outward_blend_width_m')}"
        )
    declared = sac_defaults.normalise_film_stiffness_by_label(
        options.get("film_stiffness_by_label")
    )
    if (
        sac_defaults.normalise_film_stiffness_by_label(record.get("film_stiffness_by_label"))
        != declared
    ):
        raise WholeModelError(
            f"SacRecordMismatch: film stiffness by label {record.get('film_stiffness_by_label')} "
            f"against {options.get('film_stiffness_by_label')}"
        )
    wrong = {k: (record.get(k), v) for k, v in expected.items() if record.get(k) != v}
    if record.get("film_form") != "field" or wrong:
        raise WholeModelError(f"SacRecordMismatch: {wrong or record.get('film_form')}")
    parameters = record["build"]["parameters"]
    if abs(parameters["film_offset_m"] * 1e3 - options["offset_mm"]) > 1e-9:
        raise WholeModelError("SacRecordMismatch: offset")
    return {
        **(
            {"film_stiffness_by_label": record["film_stiffness_by_label"]}
            if record.get("film_stiffness_by_label")
            else {}
        ),
        "format": record["format"],
        "shape": record["build"]["shape"].get("rule"),
        "offset_mm": parameters["film_offset_m"] * 1e3,
        "smoothing_sigma_m": parameters.get("smoothing_sigma_m"),
        "closing_radius_m": parameters.get("closing_radius_m"),
        "atrial_reach_ring_radii": parameters.get("atrial_reach_ring_radii"),
        "film_stiffness_pa_per_m": record["film_stiffness_pa_per_m"],
        "film_damping_pa_s_per_m": record["film_damping_pa_s_per_m"],
        "film_patch": record.get("film_patch", "all"),
        "film_stiffness_fat_pa_per_m": record.get("film_stiffness_fat_pa_per_m"),
        "film_outward_stiffness_ratio": record.get("film_outward_stiffness_ratio", 1.0),
        "film_outward_stiffness_ratio_fat": record.get("film_outward_stiffness_ratio_fat", 1.0),
        "film_outward_blend_width_m": record.get("film_outward_blend_width_m"),
        "backstop": record.get("backstop", "contact"),
        "crossed_area_limit": record.get("crossed_area_limit"),
        "maximum_contact_penetration_m": record["maximum_contact_penetration_m"],
        "triangles": record["build"]["triangles"],
        "sac_area_cm2": record["build"]["area_cm2"],
        "boundary_loops": record["build"]["boundary_loops"],
        "minimum_faced_gap_mm": record["build"]["minimum_faced_gap_mm"],
        "surface": record["surface_statistics"],
        "pad_cells_removed": record["pad_cells_removed"],
        "checks": {n: checks[n]["status"] for n in SAC_CHECKS},
        "field_sha256": record["field"]["sha256"],
        "wave_files": {k: v for k, v in wave.items() if k.startswith(("wall_cells", "mask_rows"))},
        "fibres": record.get("fibres_check"),
    }


def check_coronary_lift_preflight(config, output, case):
    """The fit's coronary lift on the prepared sac case, before the beat (``lift_preflight``).

    A configuration that carries ``coronary_lift_preflight: {"trees": DIR}`` (the build's coronary
    trees of this heart; the cohort driver writes it, a pack names its ``data/ct<N>-mesh/trees``;
    ``load_config`` resolves it to ``resolved`` and refuses a missing folder by name) runs the
    fit's own lift, clearance repair, screen and local repair on the unloaded reference frame of
    the sac stage's launch case, the frame the screen after the beat lifts in. The build's check
    lifts in the CT start frame, which differs by 4 mm on average and up to 22 mm, and cannot
    know. A tree that this lift refuses would be refused after about 90 minutes of beat and
    replay; it is refused here, by the name ``coronary_lift_preflight``, with the screen's numbers
    (status, worst wall clearance, failing segments, centerline crossings). The record is
    ``OUTPUT/lift-preflight/preflight.json``.
    Returns the summary kept in the stage record, or None without the key."""
    settings = config.get("coronary_lift_preflight")
    if not settings:
        return None
    from cardioforger.components.ct_mesh import lift_preflight

    trees = settings.get("resolved", settings["trees"])
    record = lift_preflight.preflight(
        case,
        output,
        config["heart"]["resolved"],
        trees,
        Path(output) / "lift-preflight",
        reuse_from=[Path(run) / "lift-preflight" for run in config.get("reuse_from") or []],
    )
    summary = {**lift_preflight.summary(record), "trees": str(trees)}  # the folder it read
    if not record["pass"]:
        raise WholeModelError(
            "coronary_lift_preflight: " + lift_preflight.refusal_text(record, Path(output))
        )
    return summary


def _foot(t, p, fraction):
    """Time the rise to the maximum first reaches ``fraction`` of its height (interpolated)."""
    peak = int(p.argmax())
    start = int(p[: peak + 1].argmin())
    level = p[start] + fraction * (p[peak] - p[start])
    k = start + int((p[start : peak + 1] >= level).argmax())
    if k == 0:
        return float(t[0])
    return float(t[k - 1] + (level - p[k - 1]) / (p[k] - p[k - 1]) * (t[k] - t[k - 1]))


def wave_beat(window, beat, period=cycle.DEFAULT_CYCLE_S):
    """Root and distal pressures, foot arrival, rebound and segment residual of a beat.

    The foot window (0.2 to 0.45 s), the valve closure search from 0.3 s and the 20 ms rebound
    delay are absolute times after the atrial stimulus, not fractions of the period: ejection
    follows the AV delay and the isovolumic phase (see ``cycle``); ``period`` only places the beat
    on the run's clock."""
    lumen = [r["coarse_flow"]["aortic_lumen"] for r in window]
    time = np.array([r["time_s"] for r in window]) - 1e-3 - (beat - 1) * period
    pressure = np.array([a["wave_pressure_mmhg"] for a in lumen])
    valve = np.array([a["inflow_ml_s"] for a in lumen])

    def stats(column):
        v = pressure[:, column]
        return {"min": float(v.min()), "max": float(v.max()), "mean": float(v.mean())}

    systole = (time >= 0.2) & (time < 0.45)
    foot = {
        f"foot_{int(f * 100)}_percent_ms": float(
            (
                _foot(time[systole], pressure[systole, -1], f)
                - _foot(time[systole], pressure[systole, 0], f)
            )
            * 1e3
        )
        for f in (0.1, 0.5)
    }
    closed = np.flatnonzero((time >= 0.3) & (valve < 5.0))
    rebound = {}
    if len(closed):
        after = slice(int(closed[0]) + 20, None)  # 20 ms after the valve closes
        for name, column in (("root", 0), ("distal", -1)):
            v = pressure[after, column]
            rebound[name] = float((v - np.minimum.accumulate(v)).max()) if len(v) else None
    return {
        "root_pressure_mmhg": stats(0),
        "distal_pressure_mmhg": stats(-1),
        "downstream_node_pressure_mmhg": {
            "min": min(a["wave_node_pressure_mmhg"] for a in lumen),
            "max": max(a["wave_node_pressure_mmhg"] for a in lumen),
            "mean": float(np.mean([a["wave_node_pressure_mmhg"] for a in lumen])),
        },
        **foot,
        "post_closure_rebound_mmhg": rebound,
        "segment_mass_residual_max_ml": float(
            max(abs(x) for a in lumen for x in a["wave_segment_mass_residual_ml"])
        ),
        "node_residual_max_ml": float(max(abs(a["wave_node_residual_ml"]) for a in lumen)),
    }


def whole_beats(steps, period=cycle.DEFAULT_CYCLE_S):
    """The whole beats of ``period`` that ``steps`` solver steps hold: ``steps`` is the beats, with
    or without the trailing window (shorter than any cycle), so it is a floor, never a rounding
    (rounding counted 750 steps of 0.5 s, one beat and its window, as two beats)."""
    return steps // round(cycle.validate(period) / cycle.SOLVER_STEP_S)


def beats_cycle(beats):
    """``(cycle length s, number of beats)`` of a ``beats`` configuration: ``cycle_length_s``
    (default 0.8 s) and ``count`` (default: the whole beats that ``steps`` hold, the configurations
    of case 250). A ``count`` must agree with ``steps`` (``cycle.beat_steps``): the run is the beats
    and the trailing window of the realism report, nothing else."""
    period = cycle.validate(beats.get("cycle_length_s", cycle.DEFAULT_CYCLE_S))
    if "count" not in beats:
        return period, whole_beats(beats["steps"], period)
    count = cycle.count_of(beats["count"])
    if beats["steps"] != cycle.beat_steps(count, period):
        raise WholeModelError(
            f"BeatSteps: {count} beats of {period:g} s are {cycle.beat_steps(count, period)} "
            f"steps with the trailing window, the configuration says {beats['steps']}"
        )
    return period, count


def beat_health(metrics, steps, period=cycle.DEFAULT_CYCLE_S, count=None):
    """Per-beat solver health and aortic lumen ranges from a record's ``metrics.json``."""
    document = json.loads(Path(metrics).read_text())
    rows = document["steps"]
    if len(rows) != steps:
        raise WholeModelError(f"BeatSteps: {len(rows)} recorded of {steps}")
    # a record made before the half-step retry existed has no entry: unknown, not zero
    halves_recorded = "half_step_retry" in document
    out = {}
    count = whole_beats(steps, period) if count is None else count
    for beat in range(1, count + 1):
        window = [
            r
            for r in rows
            if (beat - 1) * period - 1e-9 <= r["time_s"] - 1e-3 < beat * period - 1e-9
        ]
        lumen = [
            (r.get("coarse_flow") or {}).get("aortic_lumen")
            for r in window
            if (r.get("coarse_flow") or {}).get("aortic_lumen")
        ]
        out[f"beat{beat}"] = {
            "steps": len(window),
            "retries": int(sum(r["solver_retry_count"] for r in window)),
            "half_step_retries": (
                sum(bool(r.get("half_step_retry")) for r in window) if halves_recorded else None
            ),
            "half_step_retries_s": (
                [r["time_s"] for r in window if r.get("half_step_retry")]
                if halves_recorded
                else None
            ),
            "invalid_cells_max": int(max(r["invalid_deformation_cells"] for r in window)),
            "max_residual": max(r["mechanical_relative_residual"] for r in window),
            "min_jacobian": min(r["minimum_jacobian"] for r in window),
            "step_wall_s": sum(r["wall_seconds"] for r in window),
            **(
                {
                    "lumen_pressure_mmhg": [
                        min(a["pressure_mmhg"] for a in lumen),
                        max(a["pressure_mmhg"] for a in lumen),
                    ],
                    "lumen_volume_excursion_ml": max(a["volume_ml"] for a in lumen)
                    - min(a["volume_ml"] for a in lumen),
                    "lumen_mass_residual_max_ml": max(abs(a["mass_residual_ml"]) for a in lumen),
                }
                if lumen
                else {}
            ),
            **(
                {"wave": wave_beat(window, beat, period)}
                if lumen and "wave_pressure_mmhg" in lumen[0]
                else {}
            ),
            **sac_beat(window),
        }
    return out


def sac_beat(window):
    """Ranges of the sac's own step numbers within a beat (empty without a sac)."""
    reports = [
        (r.get("coarse_flow") or {}).get("fixed_sac")
        for r in window
        if (r.get("coarse_flow") or {}).get("fixed_sac")
    ]
    if not reports:
        return {}

    def span(key):
        values = [x[key] for x in reports if key in x]
        return [min(values), max(values)] if values else None

    def peak(key):
        return max((x[key] for x in reports if key in x), default=None)

    return {
        "sac": {
            "sac_pressure_mmhg": span("sac_pressure_mmhg"),
            "sac_excess_volume_ml": span("sac_excess_volume_ml"),
            "sac_film_volume_ml": span("sac_film_volume_ml"),
            "minimum_matched_gap_mm": span("minimum_matched_gap_mm"),
            "penetrating_contact_fraction_max": max(
                x["penetrating_contact_fraction"] for x in reports
            ),
            "film_traction_max_abs_pa": max(x["film_traction_max_abs_pa"] for x in reports)
            if "film_traction_max_abs_pa" in reports[0]
            else None,
            "crossed_area_fraction_max": max(
                (
                    x["sac_crossed_area_fraction"]
                    for x in reports
                    if "sac_crossed_area_fraction" in x
                ),
                default=None,
            ),
            "crossed_depth_mm_max": max(
                (x["sac_crossed_depth_mm"] for x in reports if "sac_crossed_depth_mm" in x),
                default=None,
            ),
            # the gate's total is split by what crosses: outer fat faces, bare-wall faces; the depth
            # of the wall under the fat is reported too (it carries no gate area)
            "crossed_split": {
                name: {
                    "area_fraction_max": peak(f"sac_crossed_area_fraction_{name}")
                    if name != "wall_under_fat"
                    else None,
                    "depth_mm_max": peak(f"sac_crossed_depth_mm_{name}"),
                }
                for name in ("fat", "wall", "wall_under_fat")
            },
            "retried_steps_s": [r["time_s"] for r in window if r.get("solver_retry_count")],
            "sac_pressure_failed_steps": int(
                sum(bool(x.get("sac_pressure_failed")) for x in reports)
            ),
        }
    }


def check_replay(replay_dir, lumen_coupled):
    """The replay's own record: complete, nothing non-converged, lumen volume agreement.

    Withheld or unknown preflights are reported as they are and never counted as passed.
    """
    replay = Path(replay_dir)
    metrics = json.loads((replay / "metrics.json").read_text())
    if not metrics.get("complete"):
        raise WholeModelError("ReplayNotComplete: metrics.json has complete != true")
    frames = [s for s in metrics["steps"] if "substeps" in s]
    if not frames:
        raise WholeModelError("ReplayNoFrames: no advanced frame in metrics.json")
    summaries = [s["substep_boundary_summary"] for s in frames]

    def total(key):
        return int(sum(b[key] for b in summaries))

    nonconverged = total("true_regularized_nonconverged_substeps") + total(
        "regularized_nonconverged_substeps"
    )
    if nonconverged:
        raise WholeModelError(f"ReplayNonConvergedSubsteps: {nonconverged}")
    root = (metrics.get("source_provenance") or {}).get("aortic_root") or {}
    lumen = {"coupled": bool(lumen_coupled)}
    if lumen_coupled:
        mismatch, limit = (
            root.get("lumen_volume_mismatch_max_ml"),
            root.get("lumen_volume_tolerance_ml"),
        )
        if mismatch is None or limit is None or not mismatch <= limit:
            raise WholeModelError(f"LumenVolumeAgreement: {mismatch} ml against {limit} ml")
        lumen.update(
            mismatch_max_ml=mismatch,
            tolerance_ml=limit,
            passed=True,
            outlet_flux_rule=root.get("outlet_flux_rule"),
            storage_rate_range_ml_s=root.get("lumen_storage_rate_range_ml_s"),
        )

    def status(name, key="status"):
        try:
            return json.loads((replay / name).read_text())[key]
        except (OSError, KeyError, ValueError):
            return "unknown"

    dense = [s["dense_surface"] for s in frames]
    substeps = sum(s["substeps"] for s in frames)
    return {
        "complete": True,
        "setup_wall_seconds": metrics.get("setup_wall_seconds"),
        "wall_seconds": metrics.get("wall_seconds"),
        "advance_wall_seconds": sum(s["phase_wall_seconds"]["advance"] for s in frames),
        "frames": len(frames),
        "first_ms": frames[0]["time_s"] * 1e3,
        "last_ms": frames[-1]["time_s"] * 1e3,
        "grid": metrics["grid"]["shape"],
        "nonconverged_substeps": nonconverged,
        "breakdown_substeps": total("breakdown_substeps"),
        "cfl_rejected_substeps": total("cfl_rejected_substeps"),
        "boundary_iterations_per_substep": total("iterations_total") / max(substeps, 1),
        "boundary_iterations_max_per_substep": max(b["iterations_max"] for b in summaries),
        "max_speed_m_s": max(s["max_speed_m_s"] for s in frames),
        "wall_normal_rms_mean_m_s": sum(d["wall_normal_rms_m_s"] for d in dense) / len(dense),
        "wall_leak_mean_ml_s": sum(d["wall_absolute_leak_ml_s"] for d in dense) / len(dense),
        "target_compatibility_residual_max_ml_s": max(
            abs(d["target_global_compatibility_residual_ml_s"]) for d in dense
        ),
        "leaflet_clock_preflight": status("leaflet-clock-preflight.json"),
        "leaflet_domain_preflight": status("leaflet-domain-preflight.json"),
        "lumen": lumen,
    }


def report_beat_realism(run_dir, period=cycle.DEFAULT_CYCLE_S):
    """Write ``beat-realism.json`` next to the beats metrics and name the last beat's flags in one
    log line. Report only: a failure of the report is named in the line and never fails the run."""
    try:
        from cardioforger.components.ct_mesh import beat_realism

        return beat_realism.summary_line(beat_realism.write_report(run_dir, period))
    except Exception as error:
        return f"beat realism report failed (report only): {type(error).__name__}: {error}"


def check_beats(run_output, steps, sac_case, options, period=cycle.DEFAULT_CYCLE_S, count=None):
    """The beats record: complete, with lumen and start-up acceptance, healthy per beat.

    The run must be on ``sac_case`` and its record must carry the fixed sac's identity with the
    declared film stiffness (any other case is never accepted as a sac run).
    """
    receipt = json.loads(Path(str(run_output) + ".main-run.json").read_text())
    if receipt["status"] != "complete":
        raise WholeModelError(f"BeatsNotComplete: {receipt['status']}")
    argv = receipt["commands"][-1]["argv"]
    if "--aortic-lumen" not in argv or argv[argv.index("--startup-acceptance") + 1] != "require":
        raise WholeModelError("BeatsLaunchedWithoutLumenOrAcceptance")
    health = beat_health(Path(run_output) / "metrics.json", steps, period, count)
    # start-up solves that missed the acceptance and were repeated (the seed run does the start-up);
    # recorded beside the retried steps, only when there were any
    seed = Path(str(run_output) + "-seed") / "metrics.json"
    repeats = json.loads(seed.read_text()).get("startup_repeats") if seed.is_file() else None
    if repeats and health:
        health[sorted(health)[0]]["startup_repeats"] = repeats
    if "--aortic-uniform" in argv:
        raise WholeModelError("BeatsLaunchedWithUniformLumen")
    # the launch names the case through its prepared subdirectories (mechanics, mapping, ...); the
    # launcher records resolved paths, so a run folder reached through a link is the same case
    case = Path(sac_case).resolve()
    if not any("/" in arg and Path(arg).resolve().is_relative_to(case) for arg in argv):
        raise WholeModelError(f"SacNotInRun: the beats did not run on {sac_case}")
    identity = json.loads((Path(run_output) / "metrics.json").read_text())["configuration"]
    law = (identity.get("fixed_sac") or {}).get("field_law")
    if not law or law["film_stiffness_pa_per_m"] != options["film_stiffness_pa_per_m"]:
        raise WholeModelError("SacNotInRun: the record carries no field law of the declared film")
    if (identity.get("fixed_sac") or {}).get("film_patch", "all") != options["film_patch"]:
        raise WholeModelError("SacNotInRun: the record's film faces differ from the declared")
    if law.get("film_damping_pa_s_per_m", 0.0) != options["film_damping_pa_s_per_m"]:
        raise WholeModelError("SacNotInRun: the record's film damper differs from the declared")
    if any(
        (identity.get("fixed_sac") or {}).get(key, 1.0) != options.get(key, 1.0)
        for key in ("film_outward_stiffness_ratio", "film_outward_stiffness_ratio_fat")
    ):
        raise WholeModelError("SacNotInRun: the record's outward film ratio differs")
    if sac_defaults.normalise_film_stiffness_by_label(
        (identity.get("fixed_sac") or {}).get("film_stiffness_by_label")
    ) != sac_defaults.normalise_film_stiffness_by_label(options.get("film_stiffness_by_label")):
        raise WholeModelError("SacNotInRun: the record's film stiffness by label differs")
    wanted = options["newton_globalization"]
    if wanted != "none" and (
        "--newton-globalization" not in argv
        or argv[argv.index("--newton-globalization") + 1] != wanted
    ):
        raise WholeModelError(f"SacNotInRun: the beats ran without the {wanted} globalization")
    if any("sac" not in beat for beat in health.values()):
        raise WholeModelError("SacNotInRun: a beat has no sac report")
    return health


# ----------------------------------------------------------------------------- plan and run
def replay_window(count, period=cycle.DEFAULT_CYCLE_S, beat=None):
    """Start (ms) and duration (ms) of the flow replay of beat ``beat`` (default the last of
    ``count``); ``cycle.replay_window_ms``."""
    return cycle.replay_window_ms(cycle.declared_beat(beat, count), period)


def pad_rule(config):
    """The named pad rule of a configuration when it is not the default one, else ``None``: an
    absent key and a case that names the default (``open-faces-v1``, the rule of every accepted
    pad) give the same commands, stage identities and pads."""
    from cardioforger.components.ct_mesh import pad

    rule = config.get("pad", {}).get("rule")
    return None if rule in (None, pad.DEFAULT_PAD_RULE) else rule


def preparation_inputs(config):
    """Preparation arguments shared by the CPU pad checkpoint and complete preparation."""
    settings = ["--settings", config["settings"]["resolved"]] if config.get("settings") else []
    vessels = ["--vessel-table", config["vessel_table"]] if "vessel_table" in config else []
    rule = pad_rule(config)  # the default rule, named or not, adds no argument
    return settings + vessels + (["--pad-rule", rule] if rule else [])


def reuse_arguments(config, folder):
    """``--reuse-from`` options of a stage that can take a piece from an earlier run: the build's
    preparation folder (``pad.reuse``, for the preparation) and the ``folder`` of every earlier
    whole-model run named in ``reuse_from`` (the run folders of earlier runs of this heart). The
    stages that take a piece are the preparation, the aortic wall (``stiffened``), the sac
    (``sac``) and the valves (``valve-calibre``, ``valves``); each decides by its own content key
    (``stage_reuse``, ``piece_reuse``) and computes when the key differs."""
    folders = (
        [config["pad"]["reuse"]]
        if folder == "preparation" and config.get("pad", {}).get("reuse")
        else []
    )
    folders += [str(Path(run) / folder) for run in config.get("reuse_from") or []]
    return [item for entry in folders for item in ("--reuse-from", entry)]


def build_plan(config, output, device, sac=None):
    """The stages with their commands and identity options (no file is read beyond the config).

    The sac stage follows the aortic wall stage; valves and beats run on the sac case. ``sac``:
    ``sac_options()``.
    """
    out, case = Path(output), config["case"]
    run_case = out / "sac" / case
    py = sys.executable
    wall, beats = config["aortic_wall"], config["beats"]
    period, count = beats_cycle(beats)
    start, duration = replay_window(count, period)
    plan = [
        {
            "name": "assembly",
            "command": None,
            "options": {"heart": config["heart"]["sha256"], "fat": config["fat"]["sha256"]},
        },
        {
            "name": "preparation",
            "command": [
                py,
                "-m",
                f"{MODULE}.pipeline",
                str(out / "input" / case / "mesh.npz"),
                "--output",
                str(out / "preparation"),
                *preparation_inputs(config),
                *reuse_arguments(config, "preparation"),
                *(
                    ["--preflight-waiver-from", str(config["preflight_waiver_from"])]
                    if config.get("preflight_waiver_from")
                    else []
                ),
                *(["--cycle-length-s", repr(period)] if period != cycle.DEFAULT_CYCLE_S else []),
                "--device",
                device,
            ],
            "options": {
                "settings": config.get("settings"),
                **({"cycle_length_s": period} if period != cycle.DEFAULT_CYCLE_S else {}),
                **(
                    {"vessel_table_sha256": config["vessel_table_sha256"]}
                    if "vessel_table" in config
                    else {}
                ),
                **({"pad_rule": pad_rule(config)} if pad_rule(config) else {}),
            },
        },
        {
            "name": "aortic_wall",
            "command": [
                py,
                "-m",
                f"{MODULE}.aortic_wall",
                "prepare",
                str(out / "preparation" / case),
                str(out / "stiffened" / case),
                *(
                    [
                        "--target-share-of-sys-art-compli",
                        str(wall["target_share_of_sys_art_compli"]),
                    ]
                    if "target_share_of_sys_art_compli" in wall
                    else [
                        "--target-wall-compliance",
                        str(wall["target_wall_compliance_ml_per_mmhg"]),
                    ]
                ),
                "--factors",
                ",".join(f"{f:g}" for f in wall["factors"]),
                *reuse_arguments(config, "stiffened"),
                # a share is of the SysArtCompli of the circulation the beat runs with; an absolute
                # target is checked against it and records its share of it (not of the unscaled 2.5)
                "--circulation",
                beats["circulation"],
                *circulation_reference(beats),
                "--device",
                device,
            ],
            "options": {
                **wall,
                "circulation": beats["circulation"],
                **{k: beats[k] for k in CIRCULATION_REFERENCE_KEYS if k in beats},
            },
        },
        {
            "name": "valves",
            "command": [
                [
                    py,
                    "-m",
                    f"{MODULE}.valves",
                    "prepare",
                    str(run_case),
                    str(out / "valve-calibre"),
                    *reuse_arguments(config, "valve-calibre"),
                ],
                [
                    py,
                    "-m",
                    f"{MODULE}.valves",
                    "prepare",
                    str(run_case),
                    str(out / "valves"),
                    "--scaled-from",
                    str(out / "valve-calibre"),
                    "--case-name",
                    case,
                    *reuse_arguments(config, "valves"),
                ],
            ],
            "options": {},
        },
        {
            "name": "beats",
            "command": [
                py,
                "-m",
                f"{MODULE}.first_beat",
                "run",
                str(run_case),
                "--name",
                "coupled-beat",
                "--root",
                str(out / "attempts"),
                "--output",
                str(out / "full-beat"),
                "--device",
                device,
                "--steps",
                str(beats["steps"]),
                "--checkpoint-every",
                str(beats["checkpoint_every"]),
                "--circulation",
                beats["circulation"],
                *circulation_reference(beats),
                "--valves",
                str(out / "valves"),
                "--aortic-lumen",
                *(
                    ["--electrical-overlay", str(out / ELECTRICAL_OVERLAY_FILE)]
                    if config.get("electrical")
                    else []
                ),
            ],
            "options": {
                **beats,
                **({"electrical": config["electrical"]} if config.get("electrical") else {}),
            },
        },
        {
            "name": "replay",
            "command": [
                py,
                "-m",
                f"{MODULE}.whole_model_replay",
                str(out / "full-beat"),
                "--output",
                str(out / "replay"),
                "--device",
                device,
                "--start-offset-ms",
                str(start),
                "--duration-ms",
                str(duration),
            ],
            "options": {**config["replay"], "start_offset_ms": start, "duration_ms": duration},
        },
    ]
    options = sac_options(**(sac or {}))
    command = [
        py,
        "-m",
        f"{MODULE}.fixed_sac_case",
        str(out / "stiffened" / case),
        str(run_case),
        "--wave-source",
        str(out / "stiffened" / case),
        "--film-stiffness-pa-per-m",
        repr(options["film_stiffness_pa_per_m"]),
        "--film-offset-mm",
        repr(options["offset_mm"]),
        "--film-damping-pa-s-per-m",
        repr(options["film_damping_pa_s_per_m"]),
        "--film-patch",
        options["film_patch"],
        "--film-stiffness-fat-pa-per-m",
        repr(options["film_stiffness_fat_pa_per_m"]),
        *(
            ["--film-stiffness-by-label", options["film_stiffness_by_label"]]
            if "film_stiffness_by_label" in options
            else []
        ),
        # always named: the builder's own default is the declared one, a ratio of 1 (absent
        # from the options) must reach it as 1
        "--film-outward-stiffness-ratio",
        repr(options.get("film_outward_stiffness_ratio", 1.0)),
        "--film-outward-blend-width-mm",
        repr(
            options.get(
                "film_outward_blend_width_mm",
                sac_defaults.DEFAULT_FILM_OUTWARD_BLEND_WIDTH_M * 1e3,
            )
        ),
        "--film-outward-stiffness-ratio-fat",
        repr(options.get("film_outward_stiffness_ratio_fat", 1.0)),
        "--smoothing-sigma-mm",
        repr(options["smoothing_sigma_mm"]),
        "--added-fluid-ml",
        repr(options["added_fluid_ml"]),
        "--capacity-reduction-ml",
        repr(options["capacity_reduction_ml"]),
        "--backstop",
        options["backstop"],
        "--crossed-area-limit",
        repr(options["crossed_area_limit"]),
        *(
            ["--load-ramp-s", repr(options["load_ramp_s"])]
            if options["load_ramp_s"] is not None
            else []
        ),
        *reuse_arguments(config, "sac"),
    ]
    plan.insert(3, {"name": "sac", "command": command, "options": options})
    beats = next(stage for stage in plan if stage["name"] == "beats")
    if options["newton_globalization"] != "none":
        beats["command"] += ["--newton-globalization", options["newton_globalization"]]
    beats["options"] = {
        **beats["options"],
        "newton_globalization": options["newton_globalization"],
    }
    assert [stage["name"] for stage in plan] == list(STAGES[: len(plan)])
    return plan


def wave_receipt(results, output):
    """Preparation numbers and the last beat's wave numbers (the wave lumen is the default)."""
    prepared = results["aortic_wall"]["checks"]["wave"]
    beats = results["beats"]["checks"]
    last = beats[max(beats, key=lambda name: int(name[4:]))]
    block = {"preparation": prepared, "last_beat": last["wave"]}
    metrics = Path(output) / "full-beat" / "metrics.json"
    if metrics.is_file():
        identity = json.loads(metrics.read_text())["configuration"]["coarse_flow"]["aortic_lumen"]
        peripheral = identity["peripheral_resistance_mmhg_s_ml"]
        impedance = identity["characteristic_impedance_mmhg_s_ml"]
        block["peripheral_resistance_after_impedance_mmhg_s_ml"] = peripheral
        block["impedance_share_of_total_resistance"] = impedance / (impedance + peripheral)
    return block


def _run(command, environment, log, cwd):
    with open(log, "w") as stream:
        return subprocess.run(
            command, stdout=stream, stderr=subprocess.STDOUT, env=environment, cwd=cwd
        ).returncode


def heart_line(config):
    """The one line a run starts with: which heart it simulates (case, pack, heart file)."""
    heart = config["heart"]
    parts = Path(heart["path"]).parts
    pack = f", pack {parts[1]}" if parts[:1] == ("data",) and len(parts) > 2 else ""
    return (
        f"heart: CT case {config['case']}{pack}, heart file {heart.get('resolved', heart['path'])}"
        + (" (the repository's default heart)" if str(config["case"]) == "250" else "")
    )


def run(
    config,
    output,
    device="cuda:0",
    to="receipt",
    dry_run=False,
    log=print,
    sac=None,
):
    output = Path(output).absolute()
    log(heart_line(config))
    plan = build_plan(config, output, device, sac)
    if to not in STAGES:
        raise WholeModelError(f"UnknownStage: {to!r} is not a stage of the chain")
    last = STAGES.index(to)
    replay_index = STAGES.index("replay")
    case_dir = output / "sac" / config["case"]
    if dry_run:
        for index, stage in enumerate(plan[: last + 1]):
            log(f"{index} {stage['name']}: {stage['command'] or 'fat_assembly (in process)'}")
        return plan
    output.mkdir(parents=True, exist_ok=True)
    if config.get("electrical"):  # the beats stage derives its electrical copy from this file
        (output / ELECTRICAL_OVERLAY_FILE).write_text(
            json.dumps(config["electrical"], indent=1, sort_keys=True) + "\n"
        )
    if "vessel_table" in config:
        table = vessel_table.read(config["vessel_table"])
        digest = config["vessel_table_sha256"]
        if table.sha256() != digest:
            raise WholeModelError("VesselTableChanged: declared vessel geometry input changed")
        table_path = output.resolve() / "vessel-tables" / f"{digest}.json"
        table_path.parent.mkdir(exist_ok=True)
        if not table_path.exists():
            table_path.write_text(json.dumps(table.to_dict(), indent=2) + "\n")
        if vessel_table.read(table_path).sha256() != digest:
            raise WholeModelError("VesselTableChanged: pinned vessel geometry input changed")
        plan = build_plan({**config, "vessel_table": str(table_path)}, output, device, sac)
    (output / "stages").mkdir(exist_ok=True)
    pin = pin_source(output)
    environment = pinned_environment(pin)
    assert_import_path(pin, environment)
    pinned = json.loads((pin / "pinned-source.json").read_text())
    dirty = False
    results, case = {}, config["case"]
    for index, stage in enumerate(plan[: min(last, replay_index) + 1]):
        name = stage["name"]
        identity = {"options": stage["options"], "source_tree_sha256": pinned["source_tree_sha256"]}
        if index == 0:
            identity["heart_sha256"], identity["fat_sha256"] = (
                config["heart"]["sha256"],
                config["fat"]["sha256"],
            )
        else:
            previous = read_stage(output, index - 1)
            identity["previous"] = previous and previous.get("identity_sha256")
        identity_sha = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        identity["identity_sha256"] = identity_sha
        if not dirty and reusable(output, index, identity):
            log(f"{index} {name}: reused")
            results[name] = read_stage(output, index)
            continue
        dirty = True
        directories = {
            "assembly": ("input",),
            "preparation": ("preparation",),
            "aortic_wall": ("stiffened",),
            "sac": ("sac", "lift-preflight"),
            "valves": ("valve-calibre", "valves"),
            "beats": ("full-beat", "full-beat.main-run.json", "attempts"),
            "replay": ("replay",),
        }[name]
        if name in NEVER_REUSED and any((output / d).exists() for d in directories):
            raise WholeModelError(f"OutputExists: stage {name} never reuses; use a new directory")
        retire(output, directories)
        for later in range(index, len(STAGES)):
            if stage_path(output, later).is_file():
                stage_path(output, later).unlink()
        record = {
            "stage": name,
            "index": index,
            "identity": identity,
            "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "load": concurrent_load(device) if index >= 1 else None,
        }
        started = time.perf_counter()
        exit_code, checks = 0, None
        if name == "assembly":
            from cardioforger.components.ct_mesh import fat_assembly

            target = output / "input" / case / "mesh.npz"
            target.parent.mkdir(parents=True)
            checks = fat_assembly.assemble(
                config["heart"]["resolved"], config["fat"]["resolved"], target
            )
            # the run viewer finds the coronary trees seated on this mesh through this file
            (output / "input" / "SHA256SUMS").write_text(
                f"{file_sha256(target)}  {case}/mesh.npz\n"
            )
        else:
            commands = (
                stage["command"] if isinstance(stage["command"][0], list) else [stage["command"]]
            )
            for number, command in enumerate(commands):
                exit_code = _run(
                    command, environment, output / f"{index:02d}-{name}-{number}.log", output
                )
                record.setdefault("commands", []).append({"argv": command, "exit_code": exit_code})
                if exit_code:
                    break
        record["wall_seconds"], record["exit_code"] = time.perf_counter() - started, exit_code
        if exit_code == 0:
            try:
                if name == "preparation":
                    checks = check_preparation(output / "preparation" / case)
                elif name == "aortic_wall":
                    checks = check_aortic_wall(
                        output / "stiffened" / case,
                        config["aortic_wall"],
                    )
                elif name == "sac":
                    checks = check_sac(case_dir, stage["options"])
                    piece = stage_reuse.summary(case_dir)
                    if piece is not None:
                        checks = {**checks, "stage_piece": piece}
                    preflight = check_coronary_lift_preflight(config, output, case)
                    if preflight is not None:
                        checks = {**checks, "coronary_lift_preflight": preflight}
                elif name == "valves":
                    checks = check_valves_on_stiffened(output / "valves", case_dir)
                    pieces = {
                        folder: stage_reuse.summary(output / folder)
                        for folder in ("valve-calibre", "valves")
                    }
                    if any(pieces.values()):
                        checks = {**checks, "stage_pieces": pieces}
                elif name == "beats":
                    period, count = beats_cycle(config["beats"])
                    checks = check_beats(
                        output / "full-beat",
                        config["beats"]["steps"],
                        case_dir,
                        plan[STAGES.index("sac")]["options"],
                        period,
                        count,
                    )
                    if any("wave" not in beat for beat in checks.values()):
                        raise WholeModelError("WaveModelNotRun: the beats record has no wave lumen")
                    log(report_beat_realism(output / "full-beat", period))
                    capture = ventricular_capture.measure(output / "full-beat", period, count)
                    record["ventricular_capture"] = capture
                    missed = ventricular_capture.refusals(capture)
                    if missed:
                        raise WholeModelError(
                            "ventricular_capture: fewer than "
                            f"{ventricular_capture.CAPTURE_LIMIT:g} of the cells of a ventricle "
                            "activate in a beat (a pulseless run): " + "; ".join(missed)
                        )
                    first_frame, refuse = valve_start_pose.check_first_frame_move(
                        output / "full-beat", output / "valves"
                    )
                    record["valve_first_frame_move"] = first_frame
                    if refuse:
                        raise WholeModelError(
                            f"{valve_start_pose.MOVE_GATE}: a shell valve's first recorded frame "
                            f"moved more than {first_frame['limit_mm']:g} mm from its start pose: "
                            + ", ".join(
                                f"{v} {r['max_mm']:.1f} mm"
                                for v, r in first_frame["valves"].items()
                                if r["status"] == "refused"
                            )
                        )
                elif name == "replay":
                    argv = json.loads((output / "full-beat.main-run.json").read_text())["commands"]
                    coupled = any("--aortic-lumen" in c["argv"] for c in argv)
                    checks = check_replay(output / "replay", coupled)
            except WholeModelError as error:
                record["exit_code"], record["failed_check"] = 1, str(error)
        record["checks"] = checks
        stage_path(output, index).write_text(json.dumps(record, indent=1, default=float) + "\n")
        results[name] = record
        log(f"{index} {name}: exit {record['exit_code']}, {record['wall_seconds']:.1f} s")
        if record["exit_code"]:
            raise WholeModelError(
                f"StageFailed: {name}: {record.get('failed_check') or exit_code}; see {output}"
            )
    if last == len(STAGES) - 1:
        receipt = {
            "schema": "ct-whole-model-receipt-v1",
            "config": {
                k: config[k]
                for k in (
                    "case",
                    "heart",
                    "fat",
                    "settings",
                    "aortic_wall",
                    "beats",
                    "replay",
                    "variant",
                    "electrical",
                    "reuse_from",
                    "preflight_waiver_from",
                )
                if k in config
            },
            "source": pinned,
            "device": device,
            "pericardium": {
                "model": sac_defaults.DEFAULT_PERICARDIUM,
                "options": plan[STAGES.index("sac")]["options"],
                "defaults_module": "ct_mesh/sac_defaults.py",
                "sac": results["sac"]["checks"],
            },
            "wall_seconds": {name: r["wall_seconds"] for name, r in results.items()},
            "total_wall_seconds": sum(r["wall_seconds"] for r in results.values()),
            "heart_stage_wall_seconds": sum(
                r["wall_seconds"] for n, r in results.items() if n != "replay"
            ),
            "replay": results["replay"]["checks"],
            "wave": wave_receipt(results, output),
            "stages": {
                name: {
                    "identity_sha256": r["identity"]["identity_sha256"],
                    "checks": r.get("checks"),
                    "load": r.get("load"),
                }
                for name, r in results.items()
            },
            "files_sha256": {
                key: file_sha256(output / path)
                for key, path in {
                    "mesh": f"input/{case}/mesh.npz",
                    "pad_mesh": f"preparation/{case}/pad_mesh.npz",
                    "prepared_case": f"preparation/{case}/case/case.npz",
                    "stiffened_case": f"stiffened/{case}/case/case.npz",
                    "sac_case": f"sac/{case}/case/case.npz",
                    "sac_field": f"sac/{case}/case/sac_field.npz",
                    "beats_metrics": "full-beat/metrics.json",
                    "beats_receipt": "full-beat.main-run.json",
                }.items()
                if (output / path).is_file()
            },
        }
        (output / "whole-model.json").write_text(
            json.dumps(receipt, indent=1, default=float) + "\n"
        )
        log(f"receipt: {output / 'whole-model.json'}")
    return results


def require_reference_data(to):
    """Named failure before any stage when the stages up to ``to`` need the reference data version
    (settings, material and reference case of main-root12) and it is not unpacked."""
    from cardioforger.core.artifacts import require_unpacked
    from cardioforger.core.main_model import (
        UNPACK_REFERENCE_DATA,
        reference_data_directory,
    )

    if to in STAGES and STAGES.index(to) >= STAGES.index("preparation"):
        require_unpacked(reference_data_directory(), UNPACK_REFERENCE_DATA)


def failure_line(error):
    """``Name: message`` with the exception's name once: ``PackageMissing`` and the pack errors
    already begin their message with it."""
    name = type(error).__name__
    text = str(error)
    return text if text.startswith(f"{name}:") else f"{name}: {text}"


def require_card(device, to):
    """Named failure before any stage when the stages up to ``to`` run on a card and ``device`` is
    not one (preparation starts the first CUDA work; only the assembly stage needs no card)."""
    from cardioforger.core.artifacts import card_problem

    if to not in STAGES or STAGES.index(to) < STAGES.index("preparation"):
        return
    problem = card_problem(device)
    if problem:
        raise WholeModelError(
            f"NoCard: the stages from preparation on run on an NVIDIA GPU: {problem}; --dry-run "
            "prints the plan without a card, --to assembly is the one stage that runs without"
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    sub = commands.add_parser("run")
    sub.add_argument("--output", type=Path, required=True)
    which = sub.add_mutually_exclusive_group()
    which.add_argument("--config", type=Path, default=CONFIG)
    which.add_argument(
        "--case",
        help="a case of the repository: its config in ct_mesh/configs (case 250), else the one of "
        "its unpacked mesh pack (scripts/ct_inputs.py unpack --case N --pack mesh)",
    )
    sub.add_argument("--device", default="cuda:0")
    sub.add_argument(
        "--to",
        choices=STAGES,
        default="receipt",
        help="last stage to run",
    )
    sub.add_argument("--dry-run", action="store_true", help="print the plan; touches no file")
    group = sub.add_argument_group("sac options")
    group.add_argument("--film-stiffness-pa-per-m", type=float, default=None)
    group.add_argument("--film-damping-pa-s-per-m", type=float, default=None)
    group.add_argument("--film-patch", choices=("all", "epicardium"), default=None)
    group.add_argument("--film-stiffness-fat-pa-per-m", type=float, default=None)
    group.add_argument(
        "--film-outward-stiffness-ratio",
        type=float,
        default=None,
        help="bilinear film: stiffness multiple towards and through the sac (gap below rest), "
        "1 = the single-stiffness film",
    )
    group.add_argument(
        "--film-outward-stiffness-ratio-fat",
        type=float,
        default=None,
        help="the same for the outer surface of the fat (default 1)",
    )
    group.add_argument("--film-outward-blend-width-mm", type=float, default=None)
    group.add_argument(
        "--film-stiffness-by-label",
        default=None,
        help="film stiffness (Pa/m) and outward ratio per wall label, LABEL=STIFFNESS:RATIO[,...], "
        "e.g. 30=1e7:1 (RV free wall); default none = the uniform film",
    )
    group.add_argument("--sac-offset-mm", type=float, default=None)
    group.add_argument(
        "--sac-smoothing-sigma-mm", type=float, default=None, help="0 = the unsmoothed rule"
    )
    group.add_argument("--added-fluid-ml", type=float, default=None, help="effusion")
    group.add_argument("--capacity-reduction-ml", type=float, default=None, help="constriction")
    group.add_argument("--load-ramp-s", type=float, default=None)
    group.add_argument(
        "--backstop",
        choices=("contact", "none"),
        default=None,
        help="contact: one-sided penalty contact with its penetration gate; none: the film alone, "
        "the heart may cross the sac over at most the crossed area limit",
    )
    group.add_argument("--crossed-area-limit", type=float, default=None)
    group.add_argument(
        "--newton-globalization",
        choices=("none", "backtracking"),
        default=None,
        help="beats stage Newton globalization (default: sac_defaults)",
    )
    args = parser.parse_args(argv)
    sac = {
        "film_stiffness_pa_per_m": args.film_stiffness_pa_per_m,
        "film_damping_pa_s_per_m": args.film_damping_pa_s_per_m,
        "film_patch": args.film_patch,
        "film_stiffness_fat_pa_per_m": args.film_stiffness_fat_pa_per_m,
        "film_outward_stiffness_ratio": args.film_outward_stiffness_ratio,
        "film_outward_stiffness_ratio_fat": args.film_outward_stiffness_ratio_fat,
        "film_outward_blend_width_mm": args.film_outward_blend_width_mm,
        "film_stiffness_by_label": args.film_stiffness_by_label,
        "offset_mm": args.sac_offset_mm,
        "smoothing_sigma_mm": args.sac_smoothing_sigma_mm,
        "added_fluid_ml": args.added_fluid_ml,
        "capacity_reduction_ml": args.capacity_reduction_ml,
        "load_ramp_s": args.load_ramp_s,
        "backstop": args.backstop,
        "crossed_area_limit": args.crossed_area_limit,
        "newton_globalization": args.newton_globalization,
    }
    from cardioforger.core.artifacts import PackageMissing

    try:
        config = load_config(case_config(args.case) if args.case else args.config)
        require_reference_data(args.to)
        if not args.dry_run:
            require_card(args.device, args.to)
        run(
            config,
            args.output,
            args.device,
            args.to,
            args.dry_run,
            sac=sac,
        )
    except (WholeModelError, PackageMissing) as error:
        # the exception's own name leads the line, as a traceback's last line does: the chain
        # driver names a failed stage from it ("whole_model: " in front hid it, exit 2 only)
        print(failure_line(error), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
