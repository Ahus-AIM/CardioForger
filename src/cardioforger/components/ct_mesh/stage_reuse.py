"""Content keys and take-over of the stages after the preparation that a variant repeats.

A variant (``cohort_chain --variant``) changes settings of a heart whose mesh, pad and fibers are
those of its baseline. The sac, the valves (calibre, scaled shells, start pose, closure test) and
the coronary lift conversion are functions of the case file the preparation wrote and of their own
options, and the case file of a rate or afterload overlay is the baseline's (the arrays are equal):
recomputing them cost 120 to 150 s per variant for the same bytes.

This module is the piece mechanism of ``piece_reuse`` for the two stages that are not pieces of the
preparation. A stage that computed writes ``stage-piece.json`` beside its outputs: the key (the
sha256 of its real inputs, parts named) and the sha256 of every output that is content. A later
run that names the earlier run (``--reuse-from``) takes the stage when

* its own key, computed from its own inputs here, equals the recorded one (no list of overlay keys
  decides: an overlay that changes an input changes the key), and
* every recorded output is on disk with its recorded sha256.

Anything else is a named reason (``no record``, ``key differs: <parts>``, ``output changed``) and
the stage computes. The outputs that carry a path of the earlier run or the digest of its settings
(the ``*.json`` files and the links) are not taken: each stage writes them again from this run's own
sources (``fixed_sac_case``, ``valves``), so that an adopted stage and a computed one have the same
files. After taking, a path of the earlier run left in a JSON file refuses the take-over.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

from cardioforger.core.hashing import file_sha256

from . import piece_reuse as reuse

RECORD = "stage-piece.json"
SCHEMA = "stage-piece-v1"

# What a case's ``case.json`` records about where a file came from, not what it is. A key that
# hashed these would differ in every run of the same heart; no stage reads them (the settings
# digest is read by the imaging checks of the run, not by the sac, valves or lift conversion).
RUN_BOUND_CASE_FIELDS = (
    ("settings_sha256",),
    ("aortic_wall_stiffening", "source_case"),
    ("aortic_wall_stiffening", "reused_calibration"),
    ("fixed_sac", "fibres_check", "file"),
    ("fixed_sac", "wave_lumen_files", "wave_source"),
)


def case_content(metadata):
    """The ``case.json`` content of a case without its run-bound fields (a copy)."""
    content = json.loads(json.dumps(metadata))
    for path in RUN_BOUND_CASE_FIELDS:
        node = content
        for name in path[:-1]:
            node = node.get(name) if isinstance(node, dict) else None
        if isinstance(node, dict):
            node.pop(path[-1], None)
    return content


def case_inputs(case_dir):
    """The key parts of a case folder (``<case_dir>/case``): the arrays of ``case.npz`` and the
    content of ``case.json``."""
    folder = Path(case_dir)
    metadata = json.loads((folder / "case.json").read_text())
    return {
        "case_npz_arrays_sha256": reuse.npz_digest(folder / "case.npz"),
        "case_json_content_sha256": reuse.sha256_text(reuse.json_canonical(case_content(metadata))),
    }


# ---------------------------------------------------------------------------- records


def link_or_copy(source, target):
    """A hard link (files are never written in place) where the file system allows, else a copy."""
    Path(target).parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def outputs_of(folder, relatives):
    """``{relative: sha256}`` of the named files of ``folder``."""
    return {name: file_sha256(Path(folder) / name) for name in relatives}


def write_record(
    folder, piece, key, outputs, *, seconds, reused_from=None, reuse_record=None, extra=None
):
    """Write ``stage-piece.json`` of a computed or adopted stage into ``folder``."""
    document = {
        "schema": SCHEMA,
        "piece": piece,
        "key": key,
        "outputs": outputs,
        "seconds_when_computed": seconds,
        **({"reused_from": str(reused_from)} if reused_from else {}),
        **({"reuse": reuse_record} if reuse_record else {}),
        **(extra or {}),
    }
    (Path(folder) / RECORD).write_text(json.dumps(document, indent=1) + "\n")
    return document


def read_record(folder):
    path = Path(folder) / RECORD
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text())
    except ValueError:
        return {"unreadable": str(path)}


def find(folders, piece, key, check=None):
    """``(folder, record, reasons)``: the first of ``folders`` whose record of ``piece`` has the key
    ``key`` and whose recorded outputs are on disk unchanged, else ``(None, None, reasons)`` with
    one named reason per folder. ``check(folder, record)``: a further test of the folder that
    returns the name of what is wrong, or ``None``."""
    reasons = []
    for folder in map(Path, folders):
        record = read_record(folder)
        if record is None:
            reasons.append({"folder": str(folder), "reason": "unknown: no stage-piece.json"})
            continue
        if record.get("unreadable") or record.get("piece") != piece:
            reasons.append({"folder": str(folder), "reason": "unknown: record unreadable"})
            continue
        earlier = record.get("key") or {}
        if earlier.get("key") != key["key"]:
            reasons.append(
                {
                    "folder": str(folder),
                    "reason": "inputs differ",
                    "differs": reuse.differing_parts(earlier, key),
                }
            )
            continue
        changed = None
        for relative, recorded in (record.get("outputs") or {}).items():
            path = folder / relative
            if recorded is None or not path.is_file() or file_sha256(path) != recorded:
                changed = relative
                break
        if changed is not None:
            reasons.append(
                {"folder": str(folder), "reason": f"output missing or changed: {changed}"}
            )
            continue
        wrong = check(folder, record) if check else None
        if wrong:
            reasons.append({"folder": str(folder), "reason": f"record not borne out: {wrong}"})
            continue
        return folder, record, reasons
    return None, None, reasons or [{"reason": "no earlier run given"}]


def summary(folder):
    """What a receipt keeps of a stage folder's piece record: the key, where the stage was taken
    from (``None``: computed here), the seconds it took when computed and, for a stage that
    computed although earlier runs were named, why each was not taken. ``None`` without a
    record."""
    record = read_record(folder)
    if not record or record.get("unreadable"):
        return None
    return {
        "piece": record.get("piece"),
        "key": (record.get("key") or {}).get("key"),
        "reused_from": record.get("reused_from"),
        "seconds_when_computed": record.get("seconds_when_computed"),
        **({"not_taken": record["reuse"]["folders"]} if record.get("reuse") else {}),
    }


# ---------------------------------------------------------------------------- implementations


def sac_implementation():
    return reuse.implementation(reuse.running_source_root(), ("fixed_sac_case", "stage_reuse"))


def valves_implementation():
    """The valves module, the start pose and the closure test with the ``ct_mesh`` modules they
    import (``first_beat`` for the beat's launch options) and, as directories, the shell, valve
    and core code that those reach below their direct imports."""
    return reuse.implementation(
        reuse.running_source_root(),
        ("valves", "valve_start_pose", "valve_closure", "stage_reuse"),
        directories=(
            "cardioforger/valves",
            "cardioforger/core",
            "cardioforger/flow",
        ),
    )
