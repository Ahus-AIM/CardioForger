"""What two anatomy fits of one heart have in common: the content key and the inputs key.

The coronary screen and the imaging stage of the cohort chain each run ``fit-anatomy`` on the same
beat. The two folders hold the same fit (the data arrays are byte for byte equal) but differ in the
metadata that ``AnatomicalModel.identity`` hashes: the output paths, the context ``--name`` and the
wall times of the stages. This module separates the two:

``content_key(fit_dir)``
    sha256 over the data arrays of the fit folder and over its scene, accommodation and envelope
    records and the coronary network with the folder paths, the names and the timing fields taken
    out. Two folders with the same key hold the same fit.
``inputs_key(case, beat_run, template, route, chest)``
    sha256 over what ``fit-anatomy`` reads: the prepared case, the beat manifest, the coronary
    template (with its registry path taken out), the fit arguments of the route
    (``beat_screen.fit_route``: the declared beat and the cycle length are in them) and the chest
    (its name and the content hash of its registered asset; the heart is always at scale 1.0,
    ``anatomy.merged``). Equal keys mean
    the same inputs, so the screen's fit can be used by the imaging stage in place.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from cardioforger.core.hashing import file_sha256

ARRAYS = (
    "accommodation-ct_mr.npz",
    "ct_mr-pericardium.npz",
    "ct_mr.npy",
    "native-excluded.npz",
    "pericardial-interfaces.npz",
    "source-frame.npz",
    "network/geometry.npz",
)
RECORDS = (
    "accommodation-ct_mr.json",
    "scene-ct_mr.json",
    "scene-us.json",
    "pericardium_envelope_default.json",
    "pericardium_envelope_v2.json",
    "network/vascular.json",
)
TIMING_PARTS = ("timing", "seconds")
UNREPEATABLE_KEYS = ("orphans_computed",)
REGISTRY_PATH = ("metadata", "input", "registry")


def canonical(document, folder=None, *, drop_path=None):
    """The JSON ``document`` without wall times, without the path-like value at ``drop_path`` and
    with the fit folder named ``<FIT>`` (and its scaled copy ``<FIT-SCALED>``); sorted keys."""
    folder = None if folder is None else str(Path(folder).resolve())

    def clean(value, path):
        if isinstance(value, dict):
            return {
                key: clean(item, (*path, key))
                for key, item in value.items()
                if not any(part in key for part in TIMING_PARTS)
                and key not in UNREPEATABLE_KEYS
                and (*path, key) != drop_path
            }
        if isinstance(value, list):
            return [clean(item, path) for item in value]
        if isinstance(value, str) and folder:
            return value.replace(folder + "-scaled-heart", "<FIT-SCALED>").replace(folder, "<FIT>")
        return value

    return json.dumps(clean(document, ()), sort_keys=True)


def _digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def content_key(fit_dir):
    """``{"key", "parts"}`` of a fit folder: the sha256 of every array and of every canonical
    record, and the sha256 over all of them. A missing member is named and gives no key."""
    fit_dir = Path(fit_dir)
    parts, missing = {}, []
    for name in ARRAYS:
        path = fit_dir / name
        if path.is_file():
            parts[name] = file_sha256(path)
        else:
            missing.append(name)
    for name in RECORDS:
        path = fit_dir / name
        if path.is_file():
            drop = REGISTRY_PATH if name == "network/vascular.json" else None
            parts[name] = _digest(canonical(json.loads(path.read_text()), fit_dir, drop_path=drop))
        else:
            missing.append(name)
    if missing:
        return {"key": None, "parts": parts, "missing": missing}
    return {"key": _digest(json.dumps(parts, sort_keys=True)), "parts": parts, "missing": []}


def same_content(first, second):
    """``{"equal", "imaging", "screen", "differing"}`` for two content keys; ``equal`` is ``None``
    when either folder lacks a member (unknown, never a pass)."""
    if first["key"] is None or second["key"] is None:
        return {"equal": None, "imaging": first["key"], "screen": second["key"], "differing": []}
    differing = sorted(
        name for name in set(first["parts"]) | set(second["parts"])
        if first["parts"].get(name) != second["parts"].get(name)
    )  # fmt: skip
    return {
        "equal": first["key"] == second["key"],
        "imaging": first["key"],
        "screen": second["key"],
        "differing": differing,
    }


def inputs_key(case, beat_run, template, route, chest):
    """The key of the inputs of one ``fit-anatomy`` run on a beat (see the module text); ``chest``
    is required (named, registered and unpacked)."""
    from cardioforger.anatomy import merged

    from .beat_screen import prepared_mechanics

    beat_run, template = Path(beat_run), Path(template)
    identity = merged.chest_identity(chest)
    parts = {
        "case_npz": file_sha256(prepared_mechanics(beat_run, case) / "case.npz"),
        "beat_manifest": file_sha256(beat_run / "full-beat" / "beat-manifest.json"),
        "template": _digest(canonical(json.loads(template.read_text()), drop_path=REGISTRY_PATH)),
        "arguments": list(route),
        "chest": {
            "name": identity["name"],
            "asset_manifest_sha256": identity["asset_manifest_sha256"],
        },
        "heart_scale": merged.HEART_SCALE,
    }
    return {"key": _digest(json.dumps(parts, sort_keys=True)), "parts": parts}
