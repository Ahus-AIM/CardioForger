"""Keys and reuse of the pieces of ``pipeline.run_case`` after the pad (see ``piece_reuse``).

``pad_reuse`` has the pad. Here are the other pieces of a preparation that a run of the same heart
with other solver settings can take from an earlier run, each with what it is a function of:

``unload``    the unloaded and inflated states. A function of the case prepared from the padded mesh
              (all its arrays: geometry, bases and the per-cell material parameters that
              ``prepare_case`` read from the settings), of the initial chamber pressures, the cavity
              surface numbers and the pressure unit of the circulation, of the contact alpha, of the
              unloading options and of the implementation of the unloading. Not of the other
              circulation values, the activation law or the sac, which the unloading never reads.
``contract``  the mechanical contract of the padded mesh with its states (``contract.json``):
              the padded arrays, the states as the export writes them, the unload record, the set of
              material labels, the vessel table and the implementation of the contract.
``case``      the arrays of the final ``case.npz``. Not a computed piece: when the arrays of this
              run's case equal those of an earlier run's, the earlier file is copied over this run's
              (same arrays, same bytes). Everything that is bound to the case file by its sha256
              (the electrical mapping, the AV node, the saved-run viewer's source binding) then
              holds for the earlier run's files as well.
``ep``        the electrical preparation: a function of the case file, the fibers, the level, the
              rules, the source data and the implementation of the electrical preparation.
``ep_geometry``  its part that does not depend on the sinus cycle length (``ep_geometry_key``): the
              same inputs without the period of the stimulus rows. A variant that changes only
              the cycle length takes it and makes the stimulus-dependent steps again.

A piece found in an earlier run (``piece_reuse.find``) is taken only when its recorded outputs are
on disk with their recorded sha256. The preflight beat is a different kind of thing: see
``preflight_waiver``.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import asdict
from pathlib import Path

import numpy as np

from cardioforger.core.hashing import file_sha256

from . import piece_reuse as reuse

UNLOAD_IMPLEMENTATION = {"roots": ("unload", "export", "contract")}
CONTRACT_IMPLEMENTATION = {"roots": ("contract", "pad_checks")}
EP_IMPLEMENTATION = {
    "roots": ("ep", "fibres"),
    "directories": ("cardioforger/electrical",),
}
STATE_FILES = ("UnloadedState_Final.node", "InflatedState.node")


def _implementation(spec):
    return reuse.implementation(reuse.running_source_root(), **spec)


# ---------------------------------------------------------------------------- unload


def circulation_values(settings):
    """What the unloading reads of the circulation and the contact blocks of a settings file."""
    from cardioforger.core.settings_tree import read_settings

    root = read_settings(settings)
    circ = root.find("Plugins/Circulation/Circs/Circ_1")
    unit = root.find("Plugins/Circulation")
    contact = root.find("Plugins/ContactHandling")
    return {
        "initial_pressures": {
            node.tag: node.text.strip()
            for node in circ.find("InitialConditions")
            if node.tag.endswith("Pressure")
        },
        "cavity_surfaces": {node.tag: node.text.strip() for node in circ.find("Cavities")},
        "pressure_unit": unit.findtext("PressureUnit", "").strip(),
        "contact_alpha": None if contact is None else contact.findtext("Alpha", "").strip(),
    }


def unload_key(case_npz, settings, options):
    """The key of the unloading of the case ``case_npz`` (the case prepared from the padded mesh
    without states) under the circulation of ``settings`` and the unloading ``options``."""
    return reuse.make_key(
        "unload",
        {
            "case_arrays_sha256": reuse.npz_digest(case_npz),
            "circulation": circulation_values(settings),
            "options": options,
            "implementation_sha256": _implementation(UNLOAD_IMPLEMENTATION)["sha256"],
        },
    )


def read_state_nodes(path):
    """Node positions (metres) of a TetGen ``.node`` state file, as ``prepare_case`` reads them."""
    return np.loadtxt(path, skiprows=1)[:, 1:4] * 1e-3


def take_unload(folder, output, record):
    """``(unloaded, inflated, unload record)`` of an earlier run's unloading and its files copied
    into ``output/unload``. The unloaded state is read from the earlier run's full-precision array;
    the inflated state from its exported text (the form every later step reads): exporting it again
    gives the same text."""
    folder, output = Path(folder), Path(output)
    unloaded = np.load(folder / "unload/unloaded-nodes-m.npy")
    inflated = read_state_nodes(folder / "export/tetgen/InflatedState.node")
    (output / "unload").mkdir(parents=True, exist_ok=True)
    shutil.copy2(folder / "unload/unloaded-nodes-m.npy", output / "unload/unloaded-nodes-m.npy")
    return unloaded, inflated, record["unload"]


# ---------------------------------------------------------------------------- contract


def states_text_sha256(padded):
    """sha256 of the two state files as ``export.write_tetgen`` writes them (``None`` without)."""
    from .export import _node_text

    markers = np.zeros(len(padded.nodes), np.int64) if padded.markers is None else padded.markers
    return {
        name: None
        if getattr(padded, name) is None
        else reuse.sha256_text(_node_text(getattr(padded, name), markers, 1e-3, 9))
        for name in ("unloaded", "inflated")
    }


def contract_key(padded, labels_template, vessels, legacy):
    """The key of the case-stage mechanical contract of a padded mesh with its states."""
    arrays = reuse.digest_arrays(
        (name, np.asarray(getattr(padded, name)))
        for name in (
            "nodes",
            "cells",
            "labels",
            "triangles",
            "surface_ids",
            "markers",
            "basis",
            "vessel_end_nodes",
        )
        if getattr(padded, name, None) is not None
    )
    return reuse.make_key(
        "contract",
        {
            "padded_arrays_sha256": arrays,
            "states_text_sha256": states_text_sha256(padded),
            "unload": getattr(padded, "unload", None),
            "material_labels": None if labels_template is None else sorted(labels_template),
            "vessel_table_sha256": "none" if vessels is None else vessels.sha256(),
            "legacy": bool(legacy),
            "implementation_sha256": _implementation(CONTRACT_IMPLEMENTATION)["sha256"],
        },
    )


# ---------------------------------------------------------------------------- case file


def case_arrays_sha256(case_npz):
    return reuse.npz_digest(case_npz)


def canonical_case(case_npz, folders):
    """Make the case file the one of an earlier run when their arrays are equal.

    ``folders``: earlier preparation folders. Returns the ``pieces["case"]`` record: the arrays'
    sha256, the file's sha256 and, when an earlier file with the same arrays was copied over
    ``case_npz``, where from. A copy is made only from a file whose arrays digest was recorded and
    is verified again here."""
    case_npz = Path(case_npz)
    arrays = case_arrays_sha256(case_npz)
    for folder in folders:
        record = reuse.load_record(folder)
        entry = ((record or {}).get("pieces") or {}).get("case")
        earlier = Path(folder) / "case/case.npz"
        if not entry or entry.get("arrays_sha256") != arrays or not earlier.is_file():
            continue
        if file_sha256(earlier) != entry.get("file_sha256"):
            continue
        if case_arrays_sha256(earlier) != arrays:
            continue
        shutil.copyfile(earlier, case_npz)
        return {
            "arrays_sha256": arrays,
            "file_sha256": file_sha256(case_npz),
            "canonicalized_from": str(earlier),
        }
    return {"arrays_sha256": arrays, "file_sha256": file_sha256(case_npz)}


# ---------------------------------------------------------------------------- electrical


def _ep_parts(case_npz, fibres_npz, level, rules, source):
    source = Path(source)
    jphys = source / "source/JPhys"
    return {
        "case_npz_sha256": file_sha256(case_npz),
        "fibres_arrays_sha256": reuse.npz_digest(fibres_npz),
        "level": int(level),
        "rules": asdict(rules),
        "source_files_sha256": {
            name: file_sha256(jphys / name)
            for name in ("materialFiles/materialIntra.def", "settings/IV.aclt")
        },
        "cell_fixtures_sha256": reuse.tree_digest(source / "source/cell-fixtures"),
        "implementation_sha256": _implementation(EP_IMPLEMENTATION)["sha256"],
    }


def ep_key(case_npz, fibres_npz, level, rules, source):
    """The key of the electrical preparation (``ep.prepare_ep``) of a case."""
    return reuse.make_key("ep", _ep_parts(case_npz, fibres_npz, level, rules, source))


def ep_geometry_key(case_npz, fibres_npz, level, rules, source):
    """The key of the part of the electrical preparation that does not depend on the sinus cycle
    length: the EP mesh, its operators, the feedback and the mapping with its reverse owners
    (``ep.GEOMETRY_FOLDERS``). The same inputs as ``ep_key`` with the period of the stimulus rows
    left out (``cycle.ep_rules`` replaces only those two numbers): the cycle length enters
    ``stimulation.acnd`` and from there ``prepare_electrophysiology`` (the stimulus table), the
    conduction (the His schedule is taken from the ventricular row, its recorded period) and the
    AV node, which are made again for every cycle length."""
    parts = _ep_parts(case_npz, fibres_npz, level, rules, source)
    for row in ("sinus_row", "ventricular_placeholder_row"):
        values = list(parts["rules"][row])
        values[1] = None
        parts["rules"][row] = values
    return reuse.make_key("ep_geometry", parts)


def take_ep(folder, output, case_dir):
    """Copy an earlier run's ``ep`` folder into ``output/ep`` and point ``prepared/mechanics`` at
    this run's own case."""
    folder, output = Path(folder), Path(output)
    shutil.copytree(folder / "ep", output / "ep", symlinks=True)
    link = output / "ep/prepared/mechanics"
    if link.is_symlink():
        link.unlink()
    link.symlink_to(Path(case_dir).resolve(), target_is_directory=True)
    return json.loads((output / "ep/ep.json").read_text())


# ---------------------------------------------------------------------------- the preflight beat


def preflight_waiver(baseline_run, case, pad_key):
    """The record that lets a variant of a mesh that has passed a beat skip the preflight beat.

    ``baseline_run``: the whole-model run folder of the earlier run. Owner decision of 6 December
    2026: a settings-only variation of a mesh that has already passed a beat does not repeat the
    260-step preflight; a new mesh always runs it. ``verified`` is true only when, in the earlier
    run, the preparation's launch gate was allowed with a passed preflight, the beats stage exited
    0, and the earlier run's pad piece has the key of this run's (the same mesh arrays, vessel
    table, pad and fiber parameters and label set). Anything else is listed in ``reasons`` and the
    preflight runs."""
    baseline_run = Path(baseline_run)
    prepared = baseline_run / "preparation" / str(case) / "pipeline.json"
    reasons, summary = [], {}
    if not prepared.is_file():
        return {"verified": False, "baseline_run": str(baseline_run), "reasons": [f"{prepared}"]}
    record = json.loads(prepared.read_text())
    summary["baseline_pipeline_sha256"] = file_sha256(prepared)
    gate = record.get("launch_gate") or {}
    preflight = record.get("preflight") or {}
    if not gate.get("allowed"):
        reasons.append("the earlier preparation's launch gate was not allowed")
    if not preflight.get("passed"):
        reasons.append("the earlier preparation has no passed preflight")
    beats = sorted((baseline_run / "stages").glob("*-beats.json"))
    stage = json.loads(beats[-1].read_text()) if beats else {}
    if not beats or stage.get("exit_code") != 0:
        reasons.append("the earlier run's beats stage did not exit 0")
    else:
        summary["baseline_beats_stage_sha256"] = file_sha256(beats[-1])
    earlier = ((record.get("pieces") or {}).get("pad") or {}).get("key") or {}
    if earlier.get("key") != pad_key["key"]:
        reasons.append(
            "the earlier run's pad key differs: "
            + ", ".join(reuse.differing_parts(earlier, pad_key) or ["no record"])
        )
    return {
        "verified": not reasons,
        "baseline_run": str(baseline_run),
        "reasons": reasons,
        "baseline_preflight": {
            k: preflight.get(k) for k in ("passed", "steps", "reached_target", "wall_seconds")
        },
        "decision": "owner, 6 December 2026: no preflight beat for a settings-only variation of "
        "a mesh that has already passed a beat; a new mesh keeps it",
        **summary,
    }
