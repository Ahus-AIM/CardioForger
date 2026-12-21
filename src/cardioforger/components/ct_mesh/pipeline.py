"""Chain a built CT mesh to a prepared mechanics case: fibers, contract, export, ``prepare_case``.

For each ``mesh.npz`` of the builder (``nodes``, ``cells``, ``labels``, ``triangles``,
``surface_ids``, optional ``closure_copy`` and ``vessel_end_nodes``) the driver

A failed or non-converged unloading blocks everything after the contract (export, EP, coupled
construction, pre-flight) unless ``allow_unconverged_unload`` is set; the override is recorded
(``overrides``). ``launch_gate`` of ``pipeline.json`` states whether the full run may start: every
stage ok and the pre-flight passed, else the reasons.

Everything goes to a new output directory with one ``pipeline.json`` per case and one for the run.
No full run is started.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import traceback
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from cardioforger.components.ct_mesh import contract as contract_module
from cardioforger.components.ct_mesh import (
    cycle,
    fat_material,
    pad_reuse,
    piece_reuse,
    preparation_reuse,
    template_patch,
)
from cardioforger.components.ct_mesh import ep as ep_module
from cardioforger.components.ct_mesh import ep_check as ep_check_module
from cardioforger.components.ct_mesh import export as export_module
from cardioforger.components.ct_mesh import fibres as fibres_module
from cardioforger.components.ct_mesh import fibres_validation as validation
from cardioforger.components.ct_mesh import pad as pad_module
from cardioforger.core.hashing import file_sha256
from cardioforger.core.main_model import reference_data_directory

# The settings of the existing model: the only source of the material blocks and the circulation.
DEFAULT_SETTINGS = reference_data_directory() / "source/JPhys/settings/ultrasound_IV.xml"
# Tolerances of the unloading: the solver's start-up fails with the loose 0.1 / 0.5 mm state
UNLOAD_TOLERANCE_P99_MM = 0.01
UNLOAD_TOLERANCE_MAX_MM = 0.05
UNLOAD_MAX_ITERATIONS = 60
UNLOAD_RESTART_RATIO = None  # Anderson restart on a residual that is no improvement (None: off)
UNLOAD_PRESSURE_RAMP = ()  # continuation fractions of the load before the full one
UNLOAD_FINAL_STEPS = None  # pseudo-time steps of the last load level (None: the loader's 80)
# Pre-flight: 0.26 s of the launch (dt 1 ms). The deterministic first-cohort failures were at
# 0.22-0.23 s (ventricular activation with mechano-electric feedback).
PREFLIGHT_STEPS = 260
PREFLIGHT_CIRCULATION = "periodic-lv"
LEGACY_OUTLET_SURFACE = 159
MESH_KEYS = ("nodes", "cells", "labels", "triangles", "surface_ids")


def load_built_mesh(path):
    """Arrays of a builder ``mesh.npz`` plus the record of what the driver normalized."""
    with np.load(path, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    missing = [key for key in MESH_KEYS if key not in arrays]
    if missing:
        raise ValueError(f"{path}: missing arrays {missing}")
    note = {
        "closure_copy_triangles": int(arrays["closure_copy"].sum())
        if "closure_copy" in arrays
        else None
    }
    from cardioforger.components.ct_mesh import fat_budget

    if np.any(arrays["labels"] == fat_budget.FAT):
        note["fat_solver_budget"] = fat_budget.enforce(arrays)
    ids = arrays["surface_ids"]
    legacy = ids == LEGACY_OUTLET_SURFACE
    ends = arrays.get("vessel_end_nodes")
    if legacy.any():
        derived = np.unique(arrays["triangles"][legacy])
        note["surface_159_triangles_removed"] = int(legacy.sum())
        if ends is None:
            ends = derived
            note["vessel_end_nodes"] = "derived from the nodes of surface 159"
        arrays["triangles"] = arrays["triangles"][~legacy]
        arrays["surface_ids"] = ids[~legacy]
        if "closure_copy" in arrays:
            arrays["closure_copy"] = arrays["closure_copy"][~legacy]
    elif ends is not None:
        note["vessel_end_nodes"] = "given by the builder"
    else:
        note["vessel_end_nodes"] = "absent: no node is fixed"
    arrays["vessel_end_nodes"] = None if ends is None else np.asarray(ends, dtype=np.int64)
    return arrays, note


def fibre_record(result, params):
    """Diagnostics of a ``FibreResult`` for the pipeline record."""
    info = result.diagnostics
    counts = info["region_counts"]
    vent = counts["lv_free_wall"] + counts["septum"] + counts["rv_free_wall"]
    ventricles = info.get("ventricles", {})
    repaired = ventricles.get("n_zero_gradient_elements_repaired_where_used", {})
    atria = {}
    for name, entry in info.get("atria", {}).items():
        n = counts["right_atrium" if name == "ra" else "left_atrium"]
        atria[name] = {
            "mouths_from": entry["mouths_from"],
            "mouth_nodes": entry["n_mouth_nodes"],
            "mouth_nodes_from_caps": entry["n_mouth_nodes_from_caps"],
            "geometric_fallback": entry["mouths_from_geometric_fallback"],
            "fallback_axis_fraction": entry["n_degenerate_axes"] / max(n, 1),
            "repaired_gradient_fraction": [
                v / max(n, 1) for v in entry["n_zero_gradient_elements_repaired"]
            ],
        }
    return {
        "quality": info["quality"],
        "seconds": info["seconds"],
        "region_counts": counts,
        "ventricles": {
            "fallback_axis_fraction": ventricles.get("n_degenerate_axes", 0) / max(vent, 1),
            "repaired_gradient_fraction": {k: v / max(vent, 1) for k, v in repaired.items()},
            "base_apex_length_mm": 1e3 * ventricles.get("base_apex_length_m", float("nan")),
        },
        "atria": atria,
        "helix_rule": validation.helix_rule_check(result, params),
        "parameters": asdict(params),
    }


def _case_checks(case_dir, mesh):
    """``load_case`` on CPU and the arithmetic the solver relies on."""
    from cardioforger.core.case import load_case

    case = load_case(case_dir, device="cpu")
    volume = case.volume.numpy()
    start = case.initial_position.numpy()
    same_state = bool(np.array_equal(case.nodes.numpy(), start))
    deviation = (
        float(np.abs(start - np.asarray(mesh.nodes, float)).max())
        if start.shape == np.shape(mesh.nodes)
        else float("inf")
    )
    return {
        "load_case": "ok",
        "cells": len(case.cells),
        "nodes": len(case.nodes),
        "surfaces": sorted(int(s) for s in case.surfaces),
        "min_volume_m3": float(volume.min()),
        "all_finite": bool(
            np.isfinite(case.gradient.numpy()).all() and np.isfinite(case.basis.numpy()).all()
        ),
        "start_equals_reference_nodes": same_state,
        # the solver starts from the CT geometry, with or without an unloaded reference
        # (the text export rounds coordinates; the deviation is recorded)
        "start_ct_max_deviation_m": deviation,
        "start_equals_ct_nodes": bool(deviation <= 1e-9),
        "loaded_unloaded_state": bool(case.metadata.get("loaded_unloaded_state")),
        "fixed_nodes": int(case.fixed.any(dim=1).sum()),
        "labels": sorted({int(v) for v in case.parameters[:, 10].numpy()}),
        "cavity_volumes_ml": {
            str(sid): float(
                contract_module._surface_volume(start, case.surfaces[sid].numpy()) * 1e6
            )
            for sid in contract_module.CAVITY_SURFACES
            if sid in case.surfaces
        },
    }


def run_case(
    mesh_path,
    output,
    settings=DEFAULT_SETTINGS,
    *,
    parameters=None,
    legacy=False,
    vessels=None,
    pad_parameters=None,
    pad_geometry=None,
    ep_level=1,
    ep=True,
    construct_coupled=True,
    unload=True,
    unload_tolerance_p99_mm=UNLOAD_TOLERANCE_P99_MM,
    unload_tolerance_max_mm=UNLOAD_TOLERANCE_MAX_MM,
    unload_max_iterations=UNLOAD_MAX_ITERATIONS,
    unload_restart_ratio=UNLOAD_RESTART_RATIO,
    unload_final_steps=UNLOAD_FINAL_STEPS,
    unload_pressure_ramp=UNLOAD_PRESSURE_RAMP,
    allow_unconverged_unload=False,
    preflight=True,
    preflight_steps=PREFLIGHT_STEPS,
    preflight_circulation=PREFLIGHT_CIRCULATION,
    device="cuda:0",
    ep_workers=8,
    stop_after=None,
    reuse_from=(),
    preflight_waiver_from=None,
    cycle_length_s=cycle.DEFAULT_CYCLE_S,
    log=print,
):
    """Run every stage on one built mesh; returns (and writes) the record.

    ``cycle_length_s``: the sinus cycle length baked into the electrical preparation
    (``cycle.ep_rules``: the sinus stimulus and the placeholder ventricular row of the His
    schedule); it is part of the electrical piece's key, so another cycle length recomputes that
    piece only.

    ``reuse_from``: preparation folders of earlier runs of this case (the build's, an earlier
    beat's). A piece whose content key (``piece_reuse``, ``pad_reuse``, ``preparation_reuse``)
    equals the one recorded in an earlier folder, with its recorded files present, is taken from
    there instead of being computed: the fibers, candidate contract and pad, the unloaded and
    inflated states, the mechanical contract of the padded mesh, the electrical preparation. The
    case file takes the earlier file's bytes when its arrays are equal. Every piece records its key
    in ``record["pieces"]``; what was not found is computed and the reason is recorded. Without
    ``reuse_from`` everything is computed.

    ``preflight_waiver_from``: the whole-model run folder of an earlier run of the same mesh that
    passed a beat. When ``preparation_reuse.preflight_waiver`` verifies it (same pad key, earlier
    gate allowed, earlier beats stage exit 0) the preflight beat is not run and the record says so
    (a settings-only variation, owner decision of 6 December 2026); otherwise it runs.

    ``stop_after="pad"`` ends the record after the pad stage (fibers, candidate contract, pad:
    CPU only, nothing of the unloading, export or launch stages); the launch gate then says so.

    Stage failures are recorded with their traceback, never hidden; later stages that need the
    failed one are skipped. A failed unloading (not converged within the tolerances, or any
    error) skips the export and everything after it, unless ``allow_unconverged_unload``: then
    the state of the best iteration is exported and the override recorded."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    params = parameters or fibres_module.FibreParameters()
    vessel_options = {"vessels": vessels} if vessels is not None else {}
    record = {
        "mesh": str(mesh_path),
        "settings": str(settings),
        "stages": {},
        "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }

    def stage(name, function):
        start = time.perf_counter()
        try:
            value = function()
            record["stages"][name] = {"status": "ok", "seconds": time.perf_counter() - start}
            return value
        except Exception as error:  # recorded below, never swallowed
            record["stages"][name] = {
                "status": "failed",
                "seconds": time.perf_counter() - start,
                "error": f"{type(error).__name__}: {error}",
                "traceback": traceback.format_exc(),
            }
            log(f"  {name} failed: {error}")
            return None

    loaded = stage("load", lambda: load_built_mesh(mesh_path))
    if loaded is None:
        return _finish(record, output)
    arrays, record["normalised"] = loaded
    nodes, cells, labels = arrays["nodes"], arrays["cells"], arrays["labels"]
    if (labels == contract_module.FAT).any():
        # Fat cells need a Mat_2001 block: the declared prior unless the template has its own.
        fat_settings = output / "settings-with-fat.xml"
        declared = fat_material.with_declared_fat_material(settings, fat_settings)
        if declared is not None:
            record.setdefault("declared_defaults", {})["fat_material"] = declared
            record["settings_template"], settings = str(settings), fat_settings
    sources = [Path(folder) for folder in reuse_from]
    record["pieces"] = {}
    prior, prior_folder, pad_key = None, None, None
    try:
        pad_key = pad_reuse.pad_key(mesh_path, settings, vessels, params, pad_parameters, legacy)
        if (labels == 43).any():
            record["pad_reuse"] = {
                "used": False,
                "reason": "the deformable pericardium case has no pad stage",
            }
        elif sources:
            prior_folder, prior, why = pad_reuse.reusable(sources, pad_key)
            record["pad_reuse"] = {
                "used": prior is not None,
                "folders": [str(folder) for folder in sources],
                **({"from": str(prior_folder)} if prior is not None else why),
            }
    except Exception as error:  # recomputing is always safe
        record["pad_reuse"] = {"used": False, "reason": f"unknown: {type(error).__name__}: {error}"}
    triangles, ids = arrays["triangles"], arrays["surface_ids"]
    record["mesh_size"] = {"nodes": len(nodes), "cells": len(cells), "triangles": len(triangles)}

    if prior is not None:  # the build's fibers, byte for byte
        pad_reuse.copy_files(prior_folder, output)
        result, basis = True, pad_reuse.load_basis(output)
        record["fibres"] = prior["fibres"]
        record["stages"]["fibres"] = pad_reuse.reused_stage(prior, "fibres", prior_folder)
    else:
        result = stage(
            "fibres",
            lambda: fibres_module.generate_fibres(nodes, cells, labels, triangles, ids, params),
        )
        if result is not None:
            record["fibres"] = fibre_record(result, params)
            np.savez_compressed(
                output / "fibres.npz",
                basis=result.basis,
                region=result.region,
                **{f"node_{k}": v for k, v in result.fields.items()},
                **{f"element_{k}": v for k, v in result.element_fields.items()},
            )
        basis = result.basis if result is not None else np.tile(np.eye(3), (len(cells), 1, 1))

    mesh = contract_module.CandidateMesh(
        nodes=nodes,
        cells=cells,
        labels=labels,
        triangles=triangles,
        surface_ids=ids,
        basis=basis,
        vessel_end_nodes=arrays["vessel_end_nodes"],
        source=str(mesh_path),
    )
    if (labels == 43).any():
        sac_input = Path(mesh_path).with_name("pericardial-sac.json")
        configuration = json.loads(sac_input.read_text())
        if not configuration.get("deformable") or configuration.get("mesh_sha256") != file_sha256(
            mesh_path
        ):
            raise ValueError("Pericardial configuration must match the input mesh SHA256")
        mesh.pericardial_sac = configuration
        record["pericardial_sac"] = configuration
    template_labels = export_module.material_labels(settings) if Path(settings).is_file() else None

    def contract_stage(name, candidate, which, file_name):
        report = stage(
            name,
            lambda: contract_module.check_mesh(
                candidate,
                legacy=legacy,
                stage=which,
                material_labels=template_labels,
                **vessel_options,
            ),
        )
        if report is not None:
            (output / file_name).write_text(json.dumps(report.to_dict(), indent=1) + "\n")
            record[name] = {
                "counts": report.counts(),
                "passed": report.passed,
                "complete": report.complete,
                "failed": [c.name for c in report.failures],
                "unknown": [c.name for c in report.checks if c.status == contract_module.UNKNOWN],
            }
            if candidate.pericardial_sac is not None and not report.passed:
                failures = ", ".join(record[name]["failed"])
                record["stages"][name].update(status="failed", error=f"Failed checks: {failures}")
        return report

    if prior is not None:
        candidate = None
        record["contract_candidate"] = prior["contract_candidate"]
        record["stages"]["contract_candidate"] = pad_reuse.reused_stage(
            prior, "contract_candidate", prior_folder
        )
    else:
        candidate = contract_stage(
            "contract_candidate", mesh, "candidate", "contract_candidate.json"
        )
    if mesh.pericardial_sac is not None and (candidate is None or not candidate.passed):
        record["launch_blocked"] = "The complete mesh with pericardial sac failed its input checks"
        return _finish(record, output)
    if result is None:
        record["stages"]["export"] = record["stages"]["prepare_case"] = {
            "status": "skipped",
            "reason": "no fibre frames",
        }
        return _finish(record, output)
    built = None
    if mesh.pericardial_sac is None and prior is not None:
        built = SimpleNamespace(mesh=pad_reuse.rebuild_padded(mesh, output), record=prior["pad"])
        record["stages"]["pad"] = pad_reuse.reused_stage(prior, "pad", prior_folder)
    elif mesh.pericardial_sac is None:
        built = stage(
            "pad", lambda: pad_module.build_pad(mesh, pad_parameters, geometry=pad_geometry)
        )
    if mesh.pericardial_sac is not None:
        if mesh.vessel_end_nodes is None or not len(mesh.vessel_end_nodes):
            raise ValueError("Missing vessel-end support for the deformable pericardium case")
        mesh.markers = np.zeros(len(mesh.nodes), np.int64)
        mesh.markers[mesh.vessel_end_nodes] = 7
        padded = mesh
    elif built is not None:
        padded = built.mesh
        record["pad"] = built.record
        record["mesh_size_with_pad"] = {
            "nodes": len(padded.nodes),
            "cells": len(padded.cells),
            "triangles": len(padded.triangles),
        }
        if prior is None:
            np.savez_compressed(
                output / "pad_mesh.npz",
                nodes=padded.nodes,
                cells=padded.cells,
                labels=padded.labels,
                triangles=padded.triangles,
                surface_ids=padded.surface_ids,
                markers=padded.markers,
            )
        if pad_key is not None and all((output / name).is_file() for name in pad_reuse.FILES):
            record["pieces"]["pad"] = piece_reuse.piece_entry(
                pad_key,
                pad_reuse.pad_outputs(output),
                seconds=record["stages"]["pad"].get("seconds_when_computed")
                or record["stages"]["pad"]["seconds"],
                reused_from=prior_folder if prior is not None else None,
            )
    else:
        padded = None
    if padded is not None and "pa_parent_cells" in arrays:
        padded.pa_ancestry = template_patch.pulmonary_ancestry(arrays)
    if stop_after == "pad":
        record["stopped_after"] = "pad"
        return _finish(record, output)
    if padded is None:
        markers = np.zeros(len(nodes), np.int64)
        if mesh.vessel_end_nodes is not None:
            markers[mesh.vessel_end_nodes] = 7
        padded = contract_module.CandidateMesh(**{**mesh.__dict__, "markers": markers})
        record["pad_missing"] = "the export has no pad: the pad stage failed"
        record["stages"]["unload"] = {"status": "skipped", "reason": "no pad"}
    elif unload:
        stage(
            "unload",
            lambda: _unload(
                padded,
                output,
                settings,
                record,
                sources=sources,
                tolerance_p99_mm=unload_tolerance_p99_mm,
                tolerance_max_mm=unload_tolerance_max_mm,
                max_iterations=unload_max_iterations,
                restart_ratio=unload_restart_ratio,
                final_steps=unload_final_steps,
                pressure_ramp=unload_pressure_ramp,
                device=device,
                log=log,
                **vessel_options,
            ),
        )
    else:
        record["stages"]["unload"] = {"status": "skipped", "reason": "unloading disabled"}
    if mesh.pericardial_sac is not None:
        report = contract_stage("contract", padded, "case", "contract.json")
        if report is None or not report.passed:
            record["launch_blocked"] = (
                "Prepared deformable pericardium case failed the mechanical contract"
            )
            return _finish(record, output)
    elif built is not None:
        taken = _take_contract(
            padded, template_labels, vessel_options, legacy, sources, output, record
        )
        if not taken:
            report = contract_stage("contract", padded, "case", "contract.json")
            if report is not None:
                record["pad"]["measures"] = _check_numbers(report, "pad_contact_coverage")
                record["pad"]["pair_gaps"] = _check_numbers(report, "pad_pair_gaps")
                _record_contract_piece(record, output)
    unload_failed = record["stages"].get("unload", {}).get("status") == "failed"
    if unload_failed and not allow_unconverged_unload:
        reason = "unloading failed: " + record["stages"]["unload"]["error"]
        record["launch_blocked"] = reason
        for name in ("export", "prepare_case", "load_case", "ep", "coupled_heart", "preflight"):
            record["stages"][name] = {"status": "skipped", "reason": reason}
        return _finish(record, output)
    if unload_failed:
        record.setdefault("overrides", []).append(
            {
                "option": "allow_unconverged_unload",
                "what": "export and launch from a state that does not meet the unloading "
                "tolerances: " + record["stages"]["unload"]["error"],
                "unload": {k: v for k, v in record.get("unload", {}).items() if k != "history"},
            }
        )
    exported = padded
    manifest = stage(
        "export",
        lambda: export_module.export_candidate(
            exported, output / "export", settings, check=False, **vessel_options
        ),
    )
    if manifest is None:
        return _finish(record, output)
    record["export"] = {
        "load_unloaded_state": manifest["load_unloaded_state"],
        "settings_sha256": manifest["settings_sha256"],
        "tetgen_sha256": manifest["tetgen_sha256"],
        "material_labels_written": sorted(int(v) for v in np.unique(exported.labels)),
        "contact_master_exclusion": {
            k: v for k, v in manifest["contact_master_exclusion"].items() if k != "triangles"
        },
    }
    inflated = output / "export/tetgen/InflatedState.node"
    if "unload" in record["pieces"] and inflated.is_file():
        record["pieces"]["unload"]["outputs"]["export/tetgen/InflatedState.node"] = file_sha256(
            inflated
        )

    def prepare_case():
        case = export_module.prepare_exported(output / "export", output / "case")
        if "groups" in arrays:  # a template-route heart: the pulmonary trunk patch is required
            record["template_patch"] = template_patch.require(case)
        return case

    case_dir = stage("prepare_case", prepare_case)
    if case_dir is not None:
        try:
            record["pieces"]["case"] = preparation_reuse.canonical_case(
                case_dir / "case.npz", sources
            )
        except Exception as error:  # the case file stays as prepare_case wrote it
            record["pieces"]["case"] = {"error": f"{type(error).__name__}: {error}"}
    checks = None
    if case_dir is not None:
        checks = stage("load_case", lambda: _case_checks(case_dir, exported))
        if checks is not None:
            record["case"] = checks
    if checks is None or not ep:
        for name in ("ep", "coupled_heart", "preflight"):
            record["stages"][name] = {
                "status": "skipped",
                "reason": "ep disabled" if not ep else "no loadable case",
            }
        return _finish(record, output)

    rules = cycle.ep_rules(cycle_length_s)

    def prepare():
        ep_record, key, found, gkey, gfound = None, None, None, None, None
        try:
            ep_inputs = (
                output / "case/case.npz",
                output / "fibres.npz",
                ep_level,
                rules,
                ep_module.DEFAULT_SOURCE,
            )
            key = preparation_reuse.ep_key(*ep_inputs)
            found = piece_reuse.find(sources, "ep", key) if sources else None
            gkey = preparation_reuse.ep_geometry_key(*ep_inputs)
            if found is None and sources:  # the cycle length only: the geometry part may match
                gfound = piece_reuse.find(sources, "ep_geometry", gkey)
        except Exception as error:  # computing is always safe
            record["ep_reuse"] = {"used": False, "reason": f"unknown: {error!r}"}
        if found is not None and piece_reuse.verified(found[0], found[2]) is None:
            ep_record = preparation_reuse.take_ep(found[0], output, output / "case")
            record["ep_reuse"] = {"used": True, "from": str(found[0])}
        else:
            geometry = None
            if gfound is not None and piece_reuse.verified(gfound[0], gfound[2]) is None:
                geometry = Path(gfound[0]) / "ep"
            if key is not None and sources:
                record["ep_reuse"] = {
                    "used": False,
                    "folders": piece_reuse.why_not(sources, "ep", key),
                    "geometry": (
                        {"used": True, "from": str(gfound[0])}
                        if geometry is not None
                        else {
                            "used": False,
                            "folders": piece_reuse.why_not(sources, "ep_geometry", gkey),
                        }
                    ),
                }
            ep_record = ep_module.prepare_ep(
                output,
                output / "ep",
                level=ep_level,
                workers=ep_workers,
                rules=rules,
                log=log,
                geometry=geometry,
            )
        record["ep"] = {
            k: ep_record.get(k)
            for k in ("status", "level", "mesh", "sinus", "separation", "conduction", "seconds")
        }
        if key is not None and ep_record["status"] == "ok":
            record["pieces"]["ep"] = piece_reuse.piece_entry(
                key,
                {"ep/": piece_reuse.tree_digest(output / "ep")},
                seconds=ep_record.get("seconds"),
                reused_from=found[0] if record.get("ep_reuse", {}).get("used") else None,
            )
            if gkey is not None:
                reuse_record = record.get("ep_reuse") or {}
                if reuse_record.get("used"):  # the whole preparation was taken
                    taken, earlier_entry = (
                        found[0],
                        ((found[1] or {}).get("pieces") or {}).get("ep_geometry"),
                    )
                elif (reuse_record.get("geometry") or {}).get("used"):
                    taken, earlier_entry = gfound[0], gfound[2]
                else:
                    taken, earlier_entry = None, None
                steps = (ep_record.get("chain") or {}).get("seconds") or {}
                seconds = (earlier_entry or {}).get("seconds_when_computed") if taken else None
                record["pieces"]["ep_geometry"] = piece_reuse.piece_entry(
                    gkey,
                    {
                        f"ep/{folder}/": piece_reuse.tree_digest(output / "ep" / folder)
                        for folder in ep_module.GEOMETRY_FOLDERS
                    },
                    seconds=seconds
                    if seconds is not None
                    else sum(steps.get(name, 0.0) for name in ep_module.GEOMETRY_STEPS),
                    reused_from=taken,
                )
        if ep_record["status"] != "ok":
            raise RuntimeError(ep_record["failure"]["error"])
        # the first accepted step's feedback flags, replayed on the files; unavailable is not a pass
        try:
            record["ep_launch_validity"] = ep_check_module.launch_validity(output, output / "ep")
        except Exception as error:  # recorded, the coupled_heart stage then reports unknown
            record["ep_launch_validity"] = {"status": "unavailable", "error": repr(error)}
        return ep_record

    ep_record = stage("ep", prepare)
    if ep_record is None or not construct_coupled:
        for name in ("coupled_heart", "preflight"):
            record["stages"][name] = {
                "status": "skipped",
                "reason": "no EP model" if ep_record is None else "construction disabled",
            }
        return _finish(record, output)

    def construct():
        heart, info = ep_check_module.construct_coupled(output, output / "ep", device)
        record["coupled_heart"] = info
        if info["status"] != "constructed":
            raise RuntimeError(
                info["failure"]["error"] + " at " + " <- ".join(info["failure"]["where"][::-1][:2])
            )
        reasons = list((record.get("ep_launch_validity") or {}).get("reasons", []))
        if "reasons" not in (record.get("ep_launch_validity") or {}):
            reasons.append("pre-launch validity of the EP reference is unknown (check unavailable)")
        try:
            info["first_interval"] = ep_check_module.first_step_finite(heart, output / "ep")
            if info["first_interval"]["voltage_non_finite_after_first_interval"]:
                reasons.append(
                    f"{info['first_interval']['voltage_non_finite_after_first_interval']} "
                    "non-finite voltages after the first 1 ms interval"
                )
        except Exception as error:  # unknown is not a pass
            info["first_interval"] = {"status": "failed", "error": repr(error)}
            reasons.append(f"first-interval check failed: {error!r}")
        del heart
        import torch

        torch.cuda.empty_cache()
        if reasons:
            message = "launch would stop at the first step: " + "; ".join(reasons)
            info.update(constructed=True, status="launch_invalid", failure={"error": message})
            raise RuntimeError(message)
        return info

    constructed = stage("coupled_heart", construct)
    if constructed is None or not preflight:
        record["stages"]["preflight"] = {
            "status": "skipped",
            "reason": "no constructed coupled heart" if constructed is None else "disabled",
        }
        return _finish(record, output)
    if preflight_waiver_from is not None:
        waiver = (
            preparation_reuse.preflight_waiver(preflight_waiver_from, output.name, pad_key)
            if pad_key is not None
            else {"verified": False, "reasons": ["no pad key"]}
        )
        record["preflight_waiver"] = waiver
        if waiver["verified"]:
            record["stages"]["preflight"] = {
                "status": "waived",
                "seconds": 0.0,
                "reason": "settings-only variation of a mesh that passed a beat: "
                + waiver["baseline_run"],
            }
            return _finish(record, output)

    def run_preflight():
        outcome = run_preflight_launch(
            output, device, preflight_steps, preflight_circulation, log=log
        )
        record["preflight"] = outcome
        if not outcome["passed"]:
            raise RuntimeError(
                f"pre-flight run stopped at t = {outcome.get('last_time_s')} s of "
                f"{outcome['target_time_s']:.3f} s: {outcome.get('failure')}"
            )
        return outcome

    stage("preflight", run_preflight)
    return _finish(record, output)


def run_preflight_launch(case_dir, device, steps, circulation, log=print):
    """Short coupled run of the prepared case with the launch's flags (``first_beat run``, the
    ``cardioforger simulate`` recipe, ``prepared`` layout): returns the outcome record.

    The run directory ``<case>/preflight/`` keeps ``run.json``, the log and the receipt; the
    checkpoint is removed (the full run starts from t = 0 again). ``passed`` needs exit code 0,
    the last logged step at the target time and a finite minimum Jacobian."""
    import subprocess

    case_dir = Path(case_dir)
    root = case_dir / "preflight"
    argv = [
        sys.executable,
        "-m",
        "cardioforger.components.ct_mesh.first_beat",
        "run",
        str(case_dir),
        "--name",
        "attempt",
        "--root",
        str(root),
        "--device",
        device,
        "--steps",
        str(steps),
        "--stage",
        "preflight",
        "--circulation",
        circulation,
        "--checkpoint-every",
        str(steps + 1000),
    ]
    sac_record = Path(case_dir) / "case" / "case.json"
    if sac_record.is_file() and json.loads(sac_record.read_text()).get("pericardial_sac"):
        from cardioforger.components.ct_mesh import valves

        raw = root / "valve-calibre"
        scaled = root / "valves"
        valves.prepare(case_dir, raw)
        adjustment = valves.scaled_adjustment(raw, valves.TRICUSPID_SIZE, None, case=case_dir.name)
        valves.prepare(case_dir, scaled, adjust=adjustment)
        argv.extend(("--valves", str(scaled)))
    started = time.perf_counter()
    process = subprocess.run(argv, capture_output=True, text=True)
    attempt = root / "attempt"
    outcome = {
        "argv": argv,
        "exit_code": process.returncode,
        "steps": steps,
        "target_time_s": steps * 1e-3,
        "wall_seconds": round(time.perf_counter() - started, 1),
        "directory": str(attempt),
    }
    outcome.update(parse_simulate_log(attempt / "simulate.log", steps * 1e-3))
    outcome["passed"] = bool(
        process.returncode == 0
        and outcome.get("reached_target")
        and outcome.get("minimum_jacobian_last") is not None
        and np.isfinite(outcome["minimum_jacobian_last"])
    )
    if not outcome["passed"] and "failure" not in outcome:
        outcome["failure"] = (process.stderr or process.stdout)[-400:]
    for path in attempt.rglob("checkpoint*.pt"):
        path.unlink()
    log(f"  preflight: {'passed' if outcome['passed'] else 'FAILED'} {outcome}")
    return outcome


def parse_simulate_log(path, target_time_s):
    """Last step record and the failure line of a ``simulate`` log (the solver's JSON per step)."""
    last, failure, retries, minimum, halved = None, None, 0, None, []
    try:
        lines = Path(path).read_text().splitlines()
    except OSError as error:
        return {"failure": f"no simulate log: {error}"}
    for line in lines:
        if line.startswith('{"time_s"'):
            try:
                last = json.loads(line)
            except ValueError:
                continue
            retries = max(retries, int(last.get("solver_retry_count") or 0))
            if last.get("half_step_retry"):
                halved.append(last["time_s"])
            value = last.get("minimum_jacobian")
            minimum = value if minimum is None or value is None else min(minimum, value)
        elif line.startswith(("RuntimeError", "ValueError", "FloatingPointError")):
            failure = line[:600]
    out = {"failure": failure} if failure else {}
    if last is not None:
        out.update(
            last_time_s=last["time_s"],
            reached_target=bool(last["time_s"] >= target_time_s - 1e-6),
            minimum_jacobian_last=last.get("minimum_jacobian"),
            minimum_jacobian_min=minimum,
            maximum_tension_pa_last=last.get("maximum_tension_pa"),
            max_solver_retry_count=retries,
            half_step_retried_steps=len(halved),
            half_step_retried_steps_s=halved,
            invalid_deformation_cells_last=last.get("invalid_deformation_cells"),
        )
    else:
        out.update(last_time_s=None, reached_target=False)
    return out


def _check_numbers(report, name):
    return next((c.numbers for c in report.checks if c.name == name), None)


UNLOAD_FIELDS = (
    "converged",
    "iterations",
    "state_iteration",
    "p99_mm",
    "max_mm",
    "mean_mm",
    "load_complete",
    "load_reached_fraction",
    "min_det_F_ct_to_unloaded",
    "tolerance_p99_mm",
    "tolerance_max_mm",
)
"""The entries of ``padded.unload``: what the mesh contract reads of the unloading."""


def _unload(padded, output, settings, record, *, device, log, sources=(), vessels=None, **options):
    """Unloaded reference of the padded mesh: the CT geometry is exported without states, prepared,
    and ``unload.unload`` finds the stress-free state that the circulation's initial pressures
    load back onto it (pad nodes keep their positions). On return ``padded`` carries both states
    and the record the contract checks; a state that misses the tolerances is a stage failure.

    The unloading is a piece (``preparation_reuse.unload_key``): when an earlier run of this heart
    recorded the same key (the same prepared case arrays, initial pressures, cavity surfaces,
    contact alpha, options and implementation) and its files are on disk, its states are taken and
    nothing is solved; otherwise the solve runs and its key is recorded."""
    from cardioforger.components.ct_mesh import unload as unload_module

    started = time.perf_counter()
    export_module.export_candidate(
        padded,
        output / "unload/export",
        settings,
        check=False,
        **({"vessels": vessels} if vessels is not None else {}),
    )
    case = export_module.prepare_exported(output / "unload/export", output / "unload/case")
    key, found = None, None
    try:
        key = preparation_reuse.unload_key(
            case / "case.npz",
            output / "unload/export/settings/ultrasound_IV.xml",
            {
                "tolerance_p99_mm": options["tolerance_p99_mm"],
                "tolerance_max_mm": options["tolerance_max_mm"],
                "max_iterations": options["max_iterations"],
                "restart_ratio": options["restart_ratio"],
                "final_steps": options["final_steps"],
                "pressure_ramp": list(options["pressure_ramp"]),
            },
        )
        found = piece_reuse.find(sources, "unload", key) if sources else None
    except Exception as error:  # computing is always safe
        record["unload_reuse"] = {"used": False, "reason": f"unknown: {error!r}"}
    if found is not None:
        folder, earlier, entry = found
        usable = earlier["stages"].get("unload", {}).get("status") == "ok"
        found = found if usable and piece_reuse.verified(folder, entry) is None else None
    if found is not None:
        folder, earlier, entry = found
        padded.unloaded, padded.inflated, earlier_unload = preparation_reuse.take_unload(
            folder, output, earlier
        )
        padded.unload = {name: earlier_unload[name] for name in UNLOAD_FIELDS}
        record["unload"] = {**earlier_unload, "reused_from": str(folder)}
        record["unload_reuse"] = {"used": True, "from": str(folder)}
        record["pieces"]["unload"] = piece_reuse.piece_entry(
            key,
            {"unload/unloaded-nodes-m.npy": file_sha256(output / "unload/unloaded-nodes-m.npy")},
            seconds=entry.get("seconds_when_computed"),
            reused_from=folder,
        )
        return None
    if key is not None and sources:
        record["unload_reuse"] = {
            "used": False,
            "folders": piece_reuse.why_not(sources, "unload", key),
        }
    result = unload_module.unload(
        case,
        output / "unload/export/settings/ultrasound_IV.xml",
        tolerance_p99_mm=options["tolerance_p99_mm"],
        tolerance_max_mm=options["tolerance_max_mm"],
        max_iterations=options["max_iterations"],
        restart_ratio=options["restart_ratio"],
        final_steps=options["final_steps"],
        pressure_ramp=options["pressure_ramp"],
        device=device,
        log=log,
    )
    # the state exported is the one the record describes: the converged last iteration, else the
    # best complete one (``UnloadResult.best``)
    last = result.history[result.best] if result.best >= 0 else result.history[-1]
    padded.unloaded, padded.inflated = result.unloaded, result.inflated
    padded.unload = {
        "converged": bool(result.converged),
        "iterations": len(result.history),
        "state_iteration": int(last["iteration"]),
        "p99_mm": last["p99_mm"],
        "max_mm": last["max_mm"],
        "mean_mm": last["mean_mm"],
        "load_complete": bool(last["load_complete"]),
        "load_reached_fraction": last["load_reached_fraction"],
        "min_det_F_ct_to_unloaded": result.summary["min_det_F_ct_to_unloaded"],
        "tolerance_p99_mm": options["tolerance_p99_mm"],
        "tolerance_max_mm": options["tolerance_max_mm"],
    }
    record["unload"] = {
        **padded.unload,
        "summary": result.summary,
        "history": [
            {k: row[k] for k in ("iteration", "p99_mm", "max_mm", "omega", "load_complete")}
            for row in result.history
        ],
    }
    np.save(output / "unload/unloaded-nodes-m.npy", result.unloaded)
    if not result.converged:
        raise RuntimeError(
            f"unloading did not converge in {len(result.history)} iterations: best state "
            f"(iteration {last['iteration']}) p99 {last['p99_mm']:.4f} mm, max "
            f"{last['max_mm']:.4f} mm"
            + (
                ""
                if last["load_complete"]
                else f", load reached {last['load_reached_fraction']:.3f}"
            )
        )
    if key is not None:
        record["pieces"]["unload"] = piece_reuse.piece_entry(
            key,
            {"unload/unloaded-nodes-m.npy": file_sha256(output / "unload/unloaded-nodes-m.npy")},
            seconds=time.perf_counter() - started,
        )
    return result


def _take_contract(padded, labels_template, vessel_options, legacy, sources, output, record):
    """Take the mechanical contract of the padded mesh from an earlier run when its key matches
    (``preparation_reuse.contract_key``); returns whether it did. The key and, when computed, the
    outputs are recorded by ``_record_contract_piece``."""
    try:
        key = preparation_reuse.contract_key(
            padded, labels_template, vessel_options.get("vessels"), legacy
        )
        record["pieces"]["contract_key_pending"] = key
        # an earlier run's pipeline.json that cannot be read (truncated) is no reason to stop
        found = piece_reuse.find(sources, "contract", key) if sources else None
    except Exception as error:  # computing is always safe
        record["contract_reuse"] = {"used": False, "reason": f"unknown: {error!r}"}
        return False
    if found is not None:
        folder, earlier, entry = found
        stage_record = earlier["stages"].get("contract", {})
        if stage_record.get("status") == "ok" and piece_reuse.verified(folder, entry) is None:
            shutil.copyfile(folder / "contract.json", output / "contract.json")
            record["contract"] = earlier["contract"]
            record["pad"]["measures"] = earlier["pad"]["measures"]
            record["pad"]["pair_gaps"] = earlier["pad"]["pair_gaps"]
            record["stages"]["contract"] = {
                "status": "ok",
                "seconds": 0.0,
                "reused_from": str(folder),
                "seconds_when_computed": stage_record.get(
                    "seconds_when_computed", stage_record["seconds"]
                ),
            }
            record["pieces"]["contract"] = piece_reuse.piece_entry(
                key,
                {"contract.json": file_sha256(output / "contract.json")},
                seconds=entry.get("seconds_when_computed"),
                reused_from=folder,
            )
            record["contract_reuse"] = {"used": True, "from": str(folder)}
            del record["pieces"]["contract_key_pending"]
            return True
    if sources:
        try:
            folders = piece_reuse.why_not(sources, "contract", key)
        except Exception as error:  # the same unreadable record
            folders = [{"reason": f"unknown: {error!r}"}]
        record["contract_reuse"] = {"used": False, "folders": folders}
    return False


def _record_contract_piece(record, output):
    """The piece entry of a contract that was computed (its key was set aside before the run)."""
    key = record["pieces"].pop("contract_key_pending", None)
    path = output / "contract.json"
    if key is not None and path.is_file() and record["stages"]["contract"]["status"] == "ok":
        record["pieces"]["contract"] = piece_reuse.piece_entry(
            key,
            {"contract.json": file_sha256(path)},
            seconds=record["stages"]["contract"]["seconds"],
        )


GATE_STAGES = ("unload", "export", "prepare_case", "load_case", "ep", "coupled_heart", "preflight")


def launch_gate(record):
    """May the full run start from this case? ``{"allowed", "reasons", "overrides"}``: every stage
    named in ``GATE_STAGES`` ok (an unloading failure counts as overridden when the record carries
    the override) and the pre-flight passed. A skipped stage, also a disabled pre-flight, blocks."""
    stages = record["stages"]
    overridden = {o["option"] for o in record.get("overrides", [])}
    reasons = [
        f"{name}: {stages[name]['error']}"
        for name in ("contract_candidate", "contract")
        if stages.get(name, {}).get("status") == "failed"
    ]
    for name in GATE_STAGES:
        status = stages.get(name, {}).get("status", "missing")
        if status == "ok":
            continue
        if name == "unload" and status == "failed" and "allow_unconverged_unload" in overridden:
            continue
        if (
            name == "preflight"
            and status == "waived"
            and (record.get("preflight_waiver") or {}).get("verified") is True
        ):
            continue
        reasons.append(
            f"{name}: {status}"
            + (
                f" ({stages[name].get('error') or stages[name].get('reason')})"
                if name in stages
                else ""
            )
        )
    return {
        "allowed": not reasons,
        "reasons": reasons,
        "overrides": sorted(overridden),
    }


def _finish(record, output):
    record["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    record["ok"] = all(s["status"] != "failed" for s in record["stages"].values())
    record["launch_gate"] = launch_gate(record)
    (Path(output) / "pipeline.json").write_text(json.dumps(record, indent=1, default=float) + "\n")
    return record


def summary_row(name, record):
    """One-line summary of a case record."""
    contract = record.get("contract", {})
    fibres = record.get("fibres", {})
    helix = fibres.get("helix_rule", {})
    lv = helix.get("lv") or {}
    return {
        "case": name,
        "stages": {k: v["status"] for k, v in record["stages"].items()},
        "contract_counts": contract.get("counts"),
        "ep": record.get("ep", {}).get("status"),
        "coupled_heart": record.get("coupled_heart", {}).get("status"),
        "coupled_failure": (record.get("coupled_heart", {}).get("failure") or {}).get("error"),
        "ep_reference_invalid": (record.get("ep_launch_validity") or {}).get("reference_invalid"),
        "ep_current_invalid": (record.get("ep_launch_validity") or {}).get("current_invalid"),
        "contract_failed": contract.get("failed"),
        "fibre_orthonormality": fibres.get("quality", {}).get("max_orthonormality_error"),
        "fibre_left_handed": fibres.get("quality", {}).get("n_left_handed"),
        "ventricular_fallback_axis_fraction": fibres.get("ventricles", {}).get(
            "fallback_axis_fraction"
        ),
        "atrial_mouths": {k: v["mouths_from"] for k, v in fibres.get("atria", {}).items()},
        "lv_helix_endo_mid_epi_deg": [
            lv.get("helix_median_endo_deg"),
            lv.get("helix_median_mid_deg"),
            lv.get("helix_median_epi_deg"),
        ],
        "lv_within_20deg": lv.get("fraction_within_20deg_of_rule"),
    }


def run_cohort(
    meshes,
    output,
    settings=DEFAULT_SETTINGS,
    *,
    parameters=None,
    legacy=False,
    reuse_from_roots=(),
    preflight_waiver_from=None,
    log=print,
    **options,
):
    """``meshes``: mapping name -> mesh.npz. Returns the per-case summaries; ``options`` go to
    ``run_case`` (``ep_level``, ``ep``, ``construct_coupled``, ``device``, ``ep_workers``). An
    unexpected exception in one case is recorded and the next case runs."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for name, path in meshes.items():
        log(f"{name}: {path}")
        try:
            record = run_case(
                path,
                output / name,
                settings,
                parameters=parameters,
                legacy=legacy,
                log=log,
                reuse_from=[Path(root) / name for root in reuse_from_roots],
                preflight_waiver_from=preflight_waiver_from,
                **options,
            )
        except Exception as error:  # one case never stops the cohort
            record = {
                "ok": False,
                "stages": {
                    "run_case": {"status": "failed", "error": f"{type(error).__name__}: {error}"}
                },
            }
            log(f"  case failed outside the stages: {error}")
        rows.append(summary_row(name, record))
        log(f"  ok={record['ok']} contract={record.get('contract', {}).get('counts')}")
    (output / "pipeline.json").write_text(
        json.dumps({"cases": rows}, indent=1, default=float) + "\n"
    )
    return rows


def main(argv=None):
    from cardioforger.components.ct_mesh import vessel_table

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("meshes", nargs="+", help="mesh.npz files (the case name is the folder)")
    parser.add_argument("--output", required=True, help="new directory")
    parser.add_argument("--settings", default=str(DEFAULT_SETTINGS), help="settings XML template")
    parser.add_argument(
        "--vessel-table", type=Path, help="declared native vessel end caps for the case"
    )
    parser.add_argument("--legacy", action="store_true", help="admit labels 38/39/41")
    parser.add_argument(
        "--pad-rule",
        choices=tuple(pad_module.PAD_RULES),
        help=f"named pad rule (default {pad_module.DEFAULT_PAD_RULE})",
    )
    parser.add_argument("--pad-geometry", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--ep-level", type=int, default=1, help="EP mesh red-refinement level")
    parser.add_argument("--ep-workers", type=int, default=8)
    parser.add_argument("--no-ep", action="store_true", help="stop after load_case")
    parser.add_argument("--no-coupled", action="store_true", help="skip CoupledHeart construction")
    parser.add_argument("--no-unload", action="store_true", help="skip the unloading stage")
    parser.add_argument("--unload-tolerance-p99-mm", type=float, default=UNLOAD_TOLERANCE_P99_MM)
    parser.add_argument("--unload-tolerance-max-mm", type=float, default=UNLOAD_TOLERANCE_MAX_MM)
    parser.add_argument("--unload-max-iterations", type=int, default=UNLOAD_MAX_ITERATIONS)
    parser.add_argument(
        "--unload-restart-ratio",
        type=float,
        default=UNLOAD_RESTART_RATIO,
        help="restart the Anderson history at the best iterate when the residual norm is not "
        "below this ratio of the best",
    )
    parser.add_argument("--unload-final-steps", type=int, default=UNLOAD_FINAL_STEPS)
    parser.add_argument(
        "--unload-pressure-ramp",
        type=float,
        nargs="*",
        default=list(UNLOAD_PRESSURE_RAMP),
        help="load fractions solved first (continuation), e.g. 0.25 0.5 0.75",
    )
    parser.add_argument(
        "--allow-unconverged-unload",
        action="store_true",
        help="continue (export, EP, launch) from the best state of a non-converged unloading; "
        "recorded as an override",
    )
    parser.add_argument(
        "--stop-after",
        choices=("pad",),
        help="end after the pad stage (fibers, candidate contract, pad: CPU, no unloading)",
    )
    parser.add_argument(
        "--reuse-from",
        type=Path,
        action="append",
        default=[],
        help="a folder of earlier preparations (<root>/<case>/pipeline.json), repeatable: a piece "
        "(fibers, candidate contract and pad; unloaded states; mechanical contract; electrical "
        "preparation) whose recorded content key equals this run's key, with its recorded files "
        "present, is taken from the first folder that has it; else it is computed and the reason "
        "is recorded",
    )
    parser.add_argument(
        "--preflight-waiver-from",
        type=Path,
        help="the whole-model run folder of an earlier run of this mesh that passed a beat: when "
        "its pad key is this run's, its launch gate was allowed and its beats stage exited 0, the "
        "preflight beat is not run (settings-only variation); else it runs",
    )
    parser.add_argument(
        "--cycle-length-s",
        type=float,
        default=cycle.DEFAULT_CYCLE_S,
        help="the sinus cycle length of the electrical preparation (default 0.8 s)",
    )
    parser.add_argument("--no-preflight", action="store_true", help="skip the 0.26 s coupled run")
    parser.add_argument("--preflight-steps", type=int, default=PREFLIGHT_STEPS)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args(argv)
    meshes = {Path(p).parent.name: p for p in args.meshes}
    rows = run_cohort(
        meshes,
        args.output,
        args.settings,
        legacy=args.legacy,
        **({"vessels": vessel_table.read(args.vessel_table)} if args.vessel_table else {}),
        ep=not args.no_ep,
        construct_coupled=not args.no_coupled,
        unload=not args.no_unload,
        unload_tolerance_p99_mm=args.unload_tolerance_p99_mm,
        unload_tolerance_max_mm=args.unload_tolerance_max_mm,
        unload_max_iterations=args.unload_max_iterations,
        unload_restart_ratio=args.unload_restart_ratio,
        unload_final_steps=args.unload_final_steps,
        unload_pressure_ramp=tuple(args.unload_pressure_ramp),
        allow_unconverged_unload=args.allow_unconverged_unload,
        preflight=not args.no_preflight,
        preflight_steps=args.preflight_steps,
        ep_level=args.ep_level,
        ep_workers=args.ep_workers,
        stop_after=args.stop_after,
        pad_geometry=args.pad_geometry,
        reuse_from_roots=args.reuse_from,
        preflight_waiver_from=args.preflight_waiver_from,
        cycle_length_s=cycle.validate(args.cycle_length_s),
        device=args.device,
        **(
            {"pad_parameters": pad_module.PadParameters(rule=args.pad_rule)}
            if args.pad_rule
            else {}
        ),
    )
    json.dump(rows, sys.stdout, indent=1, default=float)
    print()


if __name__ == "__main__":
    main()
