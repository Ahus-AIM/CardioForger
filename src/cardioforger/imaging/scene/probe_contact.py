"""Inspect probe contact against fixed fitted anatomy; never build a probe-local body."""

import argparse
import json
from pathlib import Path

import numpy as np

from cardioforger.anatomy.labels import PROBE_TARGET_HEART
from cardioforger.anatomy.model import AnatomicalModel, Position
from cardioforger.imaging.us.protocol import USProbe


def contact_geometry_checks(model, probe, *, position=Position.US):
    """One physical central ray through immutable anatomy (not an aperture audit)."""
    if not isinstance(model, AnatomicalModel):
        raise ValueError("Contact checks require the canonical anatomical model, not a thorax spec")
    depth = np.arange(-0.010, 0.300, 0.00025)
    points = np.asarray(probe.origin_m) + depth[:, None] * np.asarray(probe.axis)
    ct = model.native_to_volume(points, position)
    labels = model.query_volume(ct, position)
    nonair = (labels != 0) & (labels != 65535)
    entering = np.flatnonzero(nonair & np.r_[False, labels[:-1] == 0])
    if not len(entering):
        raise ValueError("Probe ray has no observed skin entry inside prepared CT coverage")
    entry = int(entering[np.argmin(abs(depth[entering]))])
    native = PROBE_TARGET_HEART
    heart = np.flatnonzero(np.isin(labels, native) & (np.arange(len(labels)) >= entry))
    if not len(heart):
        raise ValueError("Probe ray does not reach fixed heart inside anatomical coverage")
    path = labels[entry : heart[0]]
    lung = [int(k) for k, v in model.document["classes"].items() if v["category"] == "lung"]
    bone = [int(k) for k, v in model.document["classes"].items() if v["category"] == "bone"]
    outside = bool(np.any(path == 65535))
    return {
        "anatomy_identity": model.identity,
        "position": Position(position).value,
        "skin_contact_abs_error_m": float(abs(depth[entry])),
        "skin_entry_depth_m": float(depth[entry]),
        "lung_path_m": float(np.isin(path, lung).sum() * 0.00025),
        "bone_path_m": float(np.isin(path, bone).sum() * 0.00025),
        "outside_coverage": outside,
        "passed": bool(
            not outside and abs(depth[entry]) <= 0.001 and not np.isin(path, [*lung, *bone]).any()
        ),
        "limits": "One central ray, not a full myocardial TX/RX aperture; anatomy unchanged.",
    }


def anatomy_from_scene(scene_path, model_path=None):
    path = Path(scene_path)
    scene = json.loads(path.read_text())
    entries = [x for x in scene.get("layers", []) if x.get("layer") == "anatomy"]
    if len(entries) != 1:
        raise ValueError(
            "Expected one canonical fitted anatomy layer; contact refitting is retired"
        )
    spec = entries[0].get("spec")
    base = path.parent
    if isinstance(spec, str):
        spec_path = base / spec
        base = spec_path.parent
        spec = json.loads(spec_path.read_text())
    selected = spec["model"]
    if selected == "@prepared":
        if model_path is None:
            raise ValueError("Anatomy model must be supplied explicitly")
        selected = model_path
    selected = Path(selected)
    if not selected.is_absolute():
        selected = base / selected
    return AnatomicalModel.load(selected), Position(spec["position"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--anatomy", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    model = AnatomicalModel.load(args.anatomy)
    probe = USProbe(**json.loads(args.protocol.read_text())["probe"])
    audit = contact_geometry_checks(model, probe)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "probe-contact.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(args.output / "probe-contact.json")


if __name__ == "__main__":
    main()
