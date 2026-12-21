"""Composable MR realism: every feature a declared toggle, any set of toggles composes.

A *spec* names the toggles and their parameters (every key is optional; absent = off)::

``compose_request`` turns a base imaging request plus a spec into a new request folder (protocol,
scene, request, and the B0 map, built once per content key and reused). Run it with::

    python -m cardioforger.imaging.mr.realism compose REQUEST.json OUT_DIR \\
        --preset realism [--spec SPEC.json] [--jobs four-chamber]

and render it with ``python -m cardioforger.cli render-imaging --settings
OUT_DIR/request.json --device cuda:0``. The scanner result carries a ``realism`` record that lists
every toggle, on or off, with its parameters and input identities.
"""

import argparse
import copy
import fcntl
import hashlib
import json
import tempfile
import time
from importlib import resources
from pathlib import Path

from cardioforger.imaging.mr.effects import (
    MRFatSpectrum,
    MRPhaseFold,
    MRRFInterference,
    MRRhythm,
)
from cardioforger.imaging.mr.susceptibility_roles import LUNG_RULES

BASES = {"default": "mr_cine_default.json", "clinical": "mr_cine_clinical_timing.json"}
FEATURES = (
    "chest_interior",
    "lung_chi",
    "b0_map",
    "phase_fold",
    "rf_interference",
    "rhythm",
    "zero_fill",
    "fat_spectrum",
)
B0_KEYS = {"shim_order": 2, "coarse_mm": 4.0, "half_size_m": 0.32}
BLOCKS = {
    "phase_fold": MRPhaseFold,
    "rf_interference": MRRFInterference,
    "rhythm": MRRhythm,
    "fat_spectrum": MRFatSpectrum,
}
PRESETS_FILE = "mr_realism_presets.json"


def _config(name):
    return resources.files("cardioforger.imaging") / "configs" / name


def load_presets():
    return json.loads(_config(PRESETS_FILE).read_text())


def _interior(value):
    from cardioforger.anatomy.chest_interior import normalized_families

    if value in (False, None):
        return False
    if isinstance(value, list):
        value = {"families": value}
    if not isinstance(value, dict) or set(value) - {"families", "directory"}:
        raise ValueError("chest_interior is false, a list of families or {families, directory}")
    families = value.get("families")
    return {
        "families": list(normalized_families(families)),
        "directory": None if value.get("directory") is None else str(value["directory"]),
    }


def normalize_spec(spec):
    """Validated spec with every toggle present (off toggles are ``False``)."""
    spec = dict(spec or {})
    unknown = set(spec) - {"base", "name", *FEATURES}
    if unknown:
        raise ValueError(f"unknown realism toggles {sorted(unknown)}; known: {sorted(FEATURES)}")
    base = spec.get("base", "default")
    if base not in BASES:
        raise ValueError(f"base must be one of {sorted(BASES)}")
    out = {"base": base, "chest_interior": _interior(spec.get("chest_interior"))}
    lung = spec.get("lung_chi", "protocol")
    if lung not in LUNG_RULES:
        raise ValueError(f"lung_chi must be one of {LUNG_RULES}")
    if lung != "protocol" and (
        not out["chest_interior"] or "lung" not in out["chest_interior"]["families"]
    ):
        raise ValueError("lung_chi other than protocol needs chest_interior with the lung family")
    out["lung_chi"] = lung
    b0 = spec.get("b0_map", False)
    if b0 in (None, False):
        out["b0_map"] = False
    else:
        if not isinstance(b0, dict) or set(b0) - set(B0_KEYS):
            raise ValueError(f"b0_map takes {sorted(B0_KEYS)}")
        out["b0_map"] = {**B0_KEYS, **b0}
        if out["b0_map"]["shim_order"] not in (0, 1, 2):
            raise ValueError("b0_map shim_order must be 0, 1 or 2")
    for name, cls in BLOCKS.items():
        value = spec.get(name, False)
        if value in (None, False):
            out[name] = False
            continue
        if not isinstance(value, dict):
            raise ValueError(f"{name} is false or a parameter dict")
        try:
            out[name] = cls(**value).to_dict()  # validates every parameter, refuses unknown ones
        except TypeError as error:
            raise ValueError(f"{name}: {error}") from error
    zero_fill = spec.get("zero_fill", False)
    if zero_fill in (None, False):
        out["zero_fill"] = False
    elif isinstance(zero_fill, bool) or not isinstance(zero_fill, int) or not 2 <= zero_fill <= 4:
        raise ValueError("zero_fill is false or an integer reconstruction factor of 2 to 4")
    else:
        out["zero_fill"] = zero_fill
    if "name" in spec:
        out["name"] = str(spec["name"])
    return out


def default_preset():
    """The versioned selector for new MR acquisitions."""
    return load_presets()["default_preset"]


def resolve(preset=None, spec=None):
    """Spec of a named preset, then overridden key by key by ``spec`` (both optional)."""
    values = {}
    if preset is not None:
        presets = load_presets()["presets"]
        if preset not in presets:
            raise ValueError(f"unknown preset {preset!r}; known: {sorted(presets)}")
        values.update(presets[preset])
    values.update(spec or {})
    return normalize_spec(values)


def default_overlay_directory():
    """The overlay of the registry's default chest set (``overlay_directory`` of the presets):
    the unpacked chest imaging pack or the artifact root (``chest_imaging_pack.locate``)."""
    from cardioforger.anatomy import chest_imaging_pack

    return chest_imaging_pack.locate(load_presets()["overlay_directory"])


def known_overlays():
    """``[(directory, chest field decoded sha256 or None)]`` of ``known_overlay_directories`` and
    of the interior overlays of the prepared chests (``anatomy/chest_registry.py``).

    The field sha is the one the overlay's own manifest records (``chest_field_decoded_sha256``);
    ``None`` where the directory or its manifest is missing."""
    from cardioforger.anatomy import chest_imaging_pack, chest_registry
    from cardioforger.core.artifacts import artifact_root

    found = []
    listed = load_presets()["known_overlay_directories"]
    # the overlays of the prepared chests (chest registry) are known too, once each
    for name in [*listed, *(d for d in chest_registry.overlay_directories() if d not in listed)]:
        # a packed overlay that is neither unpacked nor in the artifact root is simply not known
        directory = chest_imaging_pack.locate(name, required=False) or artifact_root() / name
        try:
            sha = json.loads((directory / "manifest.json").read_text())[
                "chest_field_decoded_sha256"
            ]
        except (OSError, KeyError, ValueError):
            sha = None
        found.append((directory, sha))
    return found


def model_field_sha(model_path):
    """Decoded sha256 of the chest field a fitted model pins through its chest asset, else ``None``.

    Reads the model document and the asset manifest (small files; the asset manifest is checked
    against the sha256 the model pins). ``None`` for a document that names no chest asset (a v1
    model) or that cannot be read: the model's own loading reports that later."""
    from cardioforger.core.hashing import file_sha256

    try:
        document = json.loads(Path(model_path).read_text())
        asset = document.get("chest_asset")
        if not asset:
            return None
        manifest = Path(asset["directory"]) / "manifest.json"
        if file_sha256(manifest) != asset["manifest_sha256"]:
            raise ValueError(f"{manifest}: differs from the chest asset the model pins")
        return json.loads(manifest.read_text())["chest_field"]["decoded_sha256"]
    except (OSError, KeyError, TypeError):
        return None


def overlay_for_model(model_path):
    """The default chest-interior overlay of a model: the known overlay built for its chest field.

    Exactly one known overlay must record the model's field sha256, else the same named refusal as
    ``ChestInterior.require_matches`` (naming the field and the known overlays). A model that
    names no chest field falls back to ``default_overlay_directory()``. An explicit directory
    (a request's or a scene's) never comes here."""
    from cardioforger.anatomy import chest_imaging_pack

    sha = model_field_sha(model_path) if model_path else None
    if sha is None:
        return default_overlay_directory()
    known = known_overlays()
    matches = [directory for directory, built in known if built == sha]
    if len(matches) != 1:
        listed = ", ".join(f"{d} (field {b[:12] if b else 'missing'})" for d, b in known)
        listed += "".join(
            f"; the overlay of chest {chest!r} is in neither the artifact root nor an unpacked "
            f"pack: {chest_imaging_pack.unpack_command(chest)}"
            for chest in chest_imaging_pack.chests_missing()
        )
        raise ValueError(
            f"{len(matches)} known chest interior overlays were built for chest field {sha[:12]} "
            f"of the model {model_path}; known overlays: {listed}: rebuild the overlay for this "
            "model (chest_interior_build) or render without it"
        )
    return matches[0]


def protocol_values(spec, b0_map_path=None):
    """Protocol dict of a normalized spec: the base file with the acquisition blocks applied."""
    values = json.loads(_config(BASES[spec["base"]]).read_text())
    notes = [f"base {BASES[spec['base']]}"]
    if spec["b0_map"]:
        # The map carries the susceptibility dipole field and its shim: the analytic detuning terms
        # and the in-slab per-role susceptibility are replaced by it (counted once).
        values["off_resonance"] = {
            "offset_hz": 0.0,
            "linear_hz_per_m": [0.0, 0.0, 0.0],
            "quadratic_hz_per_m2": [0.0, 0.0, 0.0],
            "map_path": None if b0_map_path is None else str(b0_map_path),
        }
        values.pop("susceptibility", None)
        notes.append(f"B0 map shim order {spec['b0_map']['shim_order']}")
    if spec["zero_fill"]:
        values["cine_history"] = {**values["cine_history"], "zero_fill_factor": spec["zero_fill"]}
        notes.append(f"zero-fill reconstruction x{spec['zero_fill']}")
    for name in BLOCKS:
        if spec[name]:
            values[name] = spec[name]
            notes.append(name)
    if len(notes) > 1:
        values["provenance"] = (
            values.get("provenance", "") + " | Composed (mr/realism.py): " + ", ".join(notes) + "."
        )
    return values


def map_key(model, position, spec, materials_sha):
    """Content key of the B0 map a spec needs (everything the map depends on)."""
    from cardioforger.imaging.mr import b0_map
    from cardioforger.imaging.mr.susceptibility_roles import (
        default_protocol_role_ppm,
        load_table,
    )

    interior = spec["chest_interior"]
    overlay_sha = None
    if interior:
        overlay_sha = json.loads((Path(interior["directory"]) / "manifest.json").read_text())[
            "overlay_sha256"
        ]
    content = {
        "model": model.document.get("identity"),
        "position": position,
        "overlay_sha256": overlay_sha,
        "families": interior["families"] if interior else None,
        "lung_chi": spec["lung_chi"],
        "b0": spec["b0_map"],
        "builder": b0_map.BUILDER_VERSION,
        "role_ppm": default_protocol_role_ppm(),
        "table_sha256": load_table()[1],
        "materials_sha256": materials_sha,
        **({"prepared_organ_interior": 1} if model.document.get("source_organ_interior") else {}),
    }
    return hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()[:16]


def ensure_b0_map(model_path, spec, maps_directory, *, materials=None, position="ct_mr"):
    """Build (or reuse) the B0 map a normalized spec needs; ``(path, record, seconds_built)``."""
    from cardioforger.anatomy.model import AnatomicalModel
    from cardioforger.imaging.anatomy_materials import load_anatomy_materials
    from cardioforger.imaging.mr import b0_map

    model = AnatomicalModel.load(model_path)
    interior = spec["chest_interior"]
    materials_sha = load_anatomy_materials(materials, supplement=bool(interior)).sha256
    key = map_key(model, position, spec, materials_sha)
    path = Path(maps_directory) / f"b0-{key}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        record = b0_map.map_build_record(path)
        if path.is_file() and record is not None:
            return path, record, 0.0
        started = time.perf_counter()
        options = {
            "shim_order": spec["b0_map"]["shim_order"],
            "coarse_mm": spec["b0_map"]["coarse_mm"],
            "half_size_m": spec["b0_map"]["half_size_m"],
        }
        if interior:
            options["interior"] = {
                "directory": interior["directory"],
                "families": interior["families"],
                "lung_chi": spec["lung_chi"],
                "materials": materials,
            }
        # Keep the basename recorded by the builder. Readers only receive a path
        # after the map and its build record have both been installed.
        with tempfile.TemporaryDirectory(dir=path.parent, prefix=f".{path.stem}-") as tmp:
            staged = Path(tmp) / path.name
            record = b0_map.build_b0_map(model, position, staged, **options)
            staged.replace(path)
            staged.with_suffix(".record.json").replace(path.with_suffix(".record.json"))
        return path, record, time.perf_counter() - started


def _absolute(value, base):
    path = Path(value)
    return str(path if path.is_absolute() else (base / path).resolve())


def _with_interior(scene, spec, model_path=None):
    """Apply the selected MR anatomy overlays to a copy of the scene.

    The overlay of a request that names none is the one built for the scene's model
    (``overlay_for_model``; ``model_path`` or the model the anatomy layer names)."""
    scene = copy.deepcopy(scene)
    for layer in scene.get("layers", []):
        if layer["layer"] != "anatomy":
            continue
        anatomy = layer["spec"]
        scene_overlay = anatomy.get("chest_interior")
        named = anatomy.get("model")
        for key in ("chest_interior", "chest_interior_families", "chest_interior_lung_chi"):
            anatomy.pop(key, None)
        interior = spec["chest_interior"]
        if interior:
            model = model_path or (named if named not in (None, "@prepared") else None)
            anatomy["chest_interior"] = str(
                interior["directory"]
                or scene_overlay
                or (overlay_for_model(model) if model else default_overlay_directory())
            )
            anatomy["chest_interior_families"] = interior["families"]
            if spec["lung_chi"] != "protocol":
                anatomy["chest_interior_lung_chi"] = spec["lung_chi"]
    return scene


def read_scene(scene_path):
    """Read a scene and make its paths absolute before relocating it."""
    if scene_path is None:
        return {}
    scene_path = Path(scene_path)
    scene = json.loads(scene_path.read_text())
    for layer in scene.get("layers", []):
        base = scene_path.parent
        if isinstance(layer["spec"], str):
            path = _absolute(layer["spec"], base)
            if layer["layer"] != "anatomy":
                layer["spec"] = path
                continue
            layer["spec"] = json.loads(Path(path).read_text())
            base = Path(path).parent
        if layer["layer"] == "anatomy":
            anatomy = layer["spec"]
            for key in ("materials", "model", "chest_interior"):
                if key in anatomy and anatomy[key] != "@prepared":
                    anatomy[key] = _absolute(anatomy[key], base)
    return scene


def scene_values(scene_path, spec):
    """Scene with the anatomy toggles written into the fitted layer."""
    return _with_interior(read_scene(scene_path), spec)


def acquisition_values(scene, spec, *, anatomy_model=None, case=None, maps_directory=None):
    """Compose the effective MR scene and protocol once using the same model for B0 and anatomy."""
    from cardioforger.anatomy.model import prepared_model_path
    from cardioforger.core.artifacts import cache_directory

    # the model comes first: an overlay that the request does not name is the one built for it
    model_path = None
    named = next((x["spec"] for x in scene.get("layers", []) if x["layer"] == "anatomy"), None)
    if (spec["chest_interior"] or spec["b0_map"]) and named and named.get("position") == "ct_mr":
        model_path = named["model"]
        if model_path == "@prepared":
            model_path = str(prepared_model_path(anatomy_model, case_path=case))
    scene = _with_interior(scene, spec, model_path)
    record = None
    map_path = None
    anatomy = next(
        (layer["spec"] for layer in scene.get("layers", []) if layer["layer"] == "anatomy"), None
    )
    if spec["chest_interior"] or spec["b0_map"]:
        if anatomy is None or anatomy["position"] != "ct_mr":
            raise ValueError("MR realism needs a fitted ct_mr anatomy scene")
        if anatomy["model"] == "@prepared":
            anatomy["model"] = str(prepared_model_path(anatomy_model, case_path=case))
    if spec["b0_map"]:
        interior = spec["chest_interior"]
        if interior:
            spec = {**spec, "chest_interior": {**interior, "directory": anatomy["chest_interior"]}}
        maps = (
            Path(maps_directory)
            if maps_directory
            else cache_directory("cardiac/mr-realism/b0-maps")
        )
        map_path, build, seconds = ensure_b0_map(
            anatomy["model"], spec, maps, materials=anatomy.get("materials")
        )
        record = {
            "path": str(map_path),
            "sha256": build["map"]["sha256"],
            "built_seconds": seconds,
            "scene_state": build["scene_state"],
        }
    return scene, protocol_values(spec, map_path), record


def compose_request(request_path, out_directory, spec, *, jobs=None, maps_directory=None):
    """Write a protocol, scene and request for the selected MR jobs."""
    from cardioforger.anatomy.model import AnatomicalModel, prepared_model_path
    from cardioforger.imaging.scene.layer import (
        default_scene_redirect,
        packaged_scene_position,
    )
    from cardioforger.imaging.settings import path_ref, source_paths

    spec = normalize_spec(spec)
    request_path, out = Path(request_path).resolve(), Path(out_directory).resolve()
    request = json.loads(request_path.read_text())
    request["jobs"] = [job for job in request["jobs"] if jobs is None or job["id"] in jobs]
    scene_keys = {job.get("scene") for job in request["jobs"] if job["modality"] == "mr"}
    if len(scene_keys) != 1:
        raise ValueError("compose needs MR jobs that share one scene")
    scene_key = scene_keys.pop()
    base = request_path.parent
    source = request["source"]
    scene_ref = (
        _config("scene_full_default.json")
        if scene_key is None
        else path_ref(request["scenes"][scene_key], base)
    )
    paths = source_paths(source, base)
    model, case = paths.get("anatomy"), paths["case"]
    if packaged_scene_position(scene_ref) is not None:
        model = prepared_model_path(model, case_path=case)
        scene_ref = default_scene_redirect(scene_ref, AnatomicalModel.load(model)) or scene_ref
    scene, protocol, record = acquisition_values(
        read_scene(scene_ref), spec, anatomy_model=model, case=case, maps_directory=maps_directory
    )
    summary = {"spec": spec, "map": record}
    out.mkdir(parents=True, exist_ok=True)
    protocol_file = out / "protocol.json"
    protocol_file.write_text(json.dumps(protocol, indent=1))
    from cardioforger.imaging.mr.protocol import MRProtocol

    # validates blocks and their pairs; the pulmonary sources are bound by the runner
    MRProtocol.from_dict({k: v for k, v in protocol.items() if k != "pulmonary"})
    scene_file = out / "scene.json"
    scene_file.write_text(json.dumps(scene, indent=1))
    for field, value in source.items():
        source[field] = str(path_ref(value, base))
    request["roles"] = str(path_ref(request["roles"], base))
    scenes = request.setdefault("scenes", {})
    for key, value in scenes.items():
        scenes[key] = str(path_ref(value, base))
    for key, value in request.get("views", {}).items():
        if not isinstance(value, dict) or set(value) <= {"artifact", "config"}:
            request["views"][key] = str(path_ref(value, base))
    composed_scene = "mr-realism"
    while composed_scene in scenes:
        composed_scene += "-composed"
    scenes[composed_scene] = str(scene_file)
    for job in request["jobs"]:
        for field in ("protocol", "acquisition", "materials", "volume", "property_refinement"):
            if field in job:
                job[field] = str(path_ref(job[field], base))
        if job["modality"] == "mr":
            job.pop("preset", None)
            job.update(scene=composed_scene, protocol=str(protocol_file))
    request["name"] = spec.get("name") or f"{request['name']}-realism"
    request["output"] = {**request["output"], "directory": str(out / "scanner")}
    request_file = out / "request.json"
    request_file.write_text(json.dumps(request, indent=1))
    (out / "realism-spec.json").write_text(json.dumps(spec, indent=1))
    summary.update(request=str(request_file), protocol=str(protocol_file), scene=str(scene_file))
    return summary


def realism_record(job, protocol, map_record=None, fold_record=None, fat_record=None):
    """State of every toggle for the scanner result (off ones listed too), from the job itself."""
    from cardioforger.imaging.mr.susceptibility_roles import (
        effective_role_ppm,
        scene_interior,
    )

    scene = getattr(getattr(job, "prepared", None), "scene", None)
    layers = [layer for layer in getattr(scene, "layers", ()) if hasattr(layer, "anatomy_identity")]
    interior = next(
        (
            layer.chest_interior_record
            for layer in layers
            if getattr(layer, "chest_interior_record", None) is not None
        ),
        None,
    )
    clinical = json.loads(_config(BASES["clinical"]).read_text())
    default = json.loads(_config(BASES["default"]).read_text())
    timing = {k: getattr(protocol, k) for k in ("tr_ms", "te_ms", "noise_relative")}
    timing["lines_per_segment"] = protocol.cine_history.lines_per_segment
    timing["readout_duration_ms"] = (
        None if protocol.acquisition is None else protocol.acquisition.readout_duration_ms
    )
    kinds = {"default": default, "clinical": clinical}
    timing["named"] = next(
        (
            name
            for name, v in kinds.items()
            if (v["tr_ms"], v["te_ms"], v["noise_relative"], v["cine_history"]["lines_per_segment"])
            == (
                timing["tr_ms"],
                timing["te_ms"],
                timing["noise_relative"],
                timing["lines_per_segment"],
            )
        ),
        "custom",
    )
    off = protocol.off_resonance
    declared = scene_interior(scene)
    sus = protocol.susceptibility
    return {
        "timing": timing,
        "chest_interior": {"on": False}
        if interior is None
        else {
            "on": bool(interior["applied"]),
            "overlay_sha256": interior["overlay_sha256"],
            "families": interior["families_resolved"],
            "lung_chi": interior["lung_chi"],
            "directory": interior["directory"],
        },
        "susceptibility_per_role": {"on": False}
        if sus is None or sus.is_zero
        else {
            "on": True,
            "role_ppm": effective_role_ppm(job),
            "overlay_families": None if declared is None else list(declared[0]),
        },
        "b0_map": {"on": False}
        if map_record is None
        else {
            "on": True,
            "sha256": map_record["sha256"],
            "shim_order": (map_record.get("build_record") or {}).get("shim_order"),
            "scene_state": (map_record.get("build_record") or {}).get("scene_state"),
        },
        "phase_fold": {"on": protocol.phase_fold is not None}
        | ({} if protocol.phase_fold is None else protocol.phase_fold.to_dict()),
        "rf_interference": {"on": protocol.rf_interference is not None}
        | ({} if protocol.rf_interference is None else protocol.rf_interference.to_dict()),
        "rhythm": {"on": protocol.rhythm is not None}
        | ({} if protocol.rhythm is None else protocol.rhythm.to_dict()),
        "fat_spectrum": {"on": protocol.fat_spectrum is not None}
        | ({} if protocol.fat_spectrum is None else protocol.fat_spectrum.to_dict())
        | ({} if fat_record is None else {"identity_sha256": fat_record.get("identity_sha256")}),
        "zero_fill": {"on": protocol.cine_history.zero_fill_factor != 1}
        | {"factor": protocol.cine_history.zero_fill_factor},
        "off_resonance_analytic": {
            "offset_hz": off.offset_hz,
            "linear_hz_per_m": list(off.linear_hz_per_m),
        }
        if off is not None
        else None,
        "seed": job.renderer.seed,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    compose = sub.add_parser("compose", help="write a request folder for a set of toggles")
    compose.add_argument("request", type=Path)
    compose.add_argument("out", type=Path)
    compose.add_argument("--preset", help="named set of toggles (configs/mr_realism_presets.json)")
    compose.add_argument("--spec", type=Path, help="JSON toggles; overrides the preset key by key")
    compose.add_argument("--jobs", nargs="+", help="keep only these job ids")
    compose.add_argument("--maps", type=Path, help="directory of cached B0 maps")
    args = parser.parse_args(argv)
    preset = args.preset if args.preset is not None or args.spec is not None else default_preset()
    spec = resolve(preset, json.loads(args.spec.read_text()) if args.spec else None)
    print(
        json.dumps(
            compose_request(args.request, args.out, spec, jobs=args.jobs, maps_directory=args.maps),
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
