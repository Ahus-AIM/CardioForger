"""The small recipes that ``fit-anatomy`` inherits, as plain files in Git.

They are ``bootstrap/fit-recipes-v1``. A fit inherits from the v1 model of the default chest
(``cardiac/coronary-default/s0011-v9``) its default scenes (the layers of the CT/MR scene:
material table, texture, native partition, coronary specification), the coronary
template, three recorded blocks and the digests of the small JSON files that model pins (earlier
recipe and material tables, lung vessel manifests).
These files are chest-independent settings of the model default, a few hundred kilobytes, and are
stored once per content (the v1 model pins one material table fourteen times) with their sha256
under ``files/``; ``inherit.json`` lists them and the scenes that name them. A clone needs no
artifact-root folder of earlier models: ``fit_defaults.inherit_from`` of
``anatomy/configs/default_prepared_models.json`` is this document.

``load`` reads the document and checks every listed file against its sha256 (a changed byte is the
named :class:`FitRecipesMismatch`); ``build`` is the maintainer step that writes the folder from the
v1 model (``scripts/fit_recipes.py build``). The scene files are rewritten once: the paths of their
layers are names of the files beside them (the source scene's own sha256 is recorded in
``source_sha256``); ``fit-anatomy`` writes the scenes of the fitted model with those paths made
absolute.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

FORMAT = "fit-recipes-v1"
DOCUMENT = "inherit.json"
SKIPPED = ("model.json", "review.json", "heart-pose.json", "regeneration.json")
"""Names of v1 files that are records of another model, not recipes (as ``fit`` always skipped)."""
LIMIT_BYTES = 8 << 20


class FitRecipesMismatch(ValueError):
    """A recipe file whose content differs from the sha256 that ``inherit.json`` records."""


def _sha256(data):
    return hashlib.sha256(data).hexdigest()


def load(path):
    """The recipes document at ``path`` (``inherit.json``) with the files checked.

    Returns ``(document, base directory)``; every file named in ``files`` is read and hashed."""
    path = Path(path)
    document = json.loads(path.read_text())
    if document.get("format") != FORMAT:
        raise ValueError(f"{path}: not a {FORMAT} document")
    for name, digest in document["sha256"].items():
        found = _sha256((path.parent / name).read_bytes())
        if found != digest:
            raise FitRecipesMismatch(
                f"{path.parent / name}: sha256 {found[:12]} differs from {digest[:12]} recorded "
                f"in {path}"
            )
    return document, path.parent


def is_recipes(path):
    """Whether ``path`` is a recipes document (else it is a v1 ``model.json``)."""
    try:
        return json.loads(Path(path).read_text()).get("format") == FORMAT
    except (OSError, ValueError):
        return False


def build(source_model, output, *, log=print):
    """Write the recipes folder ``output`` from the v1 model ``source_model`` (maintainer step).

    Every small JSON file the model pins, and the files its default scenes name, are stored once
    per content as ``files/<sha16>-<name>``; the scenes are rewritten to name them by file name."""
    source_model, output = Path(source_model), Path(output)
    model_bytes = source_model.read_bytes()
    model = json.loads(model_bytes)
    stored, names, by_digest = {}, {}, {}

    def store(path):
        path = Path(path)
        data = path.read_bytes()
        digest = _sha256(data)
        name = by_digest.setdefault(digest, f"files/{digest[:16]}-{path.name}")
        stored[name] = (digest, data)
        names.setdefault(name, []).append(str(path))
        return name

    own_scenes = {str(Path(s)) for s in model["default_scenes"].values()}
    pinned = [
        Path(n)
        for n in model["files"]
        if str(Path(n)) not in own_scenes  # rewritten below, not stored twice
        and Path(n).suffix == ".json"
        and Path(n).is_file()
        and Path(n).stat().st_size < LIMIT_BYTES
        and Path(n).name not in SKIPPED
    ]
    by_source = {str(p): store(p) for p in pinned}
    scenes = {}
    for position, scene_path in model["default_scenes"].items():
        scene_path = Path(scene_path)
        scene = json.loads(scene_path.read_text())
        for layer in scene["layers"]:
            spec = layer.get("spec")
            if layer["layer"] == "anatomy" and isinstance(spec, dict) and "materials" in spec:
                key = str(spec["materials"])
                spec["materials"] = Path(by_source.get(key) or store(key)).name
            elif isinstance(spec, str) and Path(spec).is_absolute():
                spec_path = Path(spec)
                if spec_path.is_file():
                    spec = Path(by_source.get(spec) or store(spec_path)).name
                    layer["spec"] = spec
        rewritten = (json.dumps(scene, indent=2) + "\n").encode()
        digest = _sha256(rewritten)
        name = f"files/{digest[:16]}-{scene_path.name}"
        stored[name] = (digest, rewritten)
        names.setdefault(name, []).append(
            f"{scene_path} (paths rewritten; source sha256 {_sha256(scene_path.read_bytes())})"
        )
        scenes[position] = name
    template = Path(model["default_scenes"]["ct_mr"]).parent / "network" / "vascular.json"
    template_name = by_source.get(str(template)) or store(template)
    # the template's geometry archive is read beside it under the name its manifest gives
    # (``pericardium_v2_prepare.coronary_template``): stored under exactly that name, and checked
    # against the digest the manifest records
    network = json.loads(template.read_text())
    geometry = template.parent / network["geometry"]
    geometry_data = geometry.read_bytes()
    if _sha256(geometry_data) != network["geometry_sha256"]:
        raise FitRecipesMismatch(f"{geometry}: differs from the geometry_sha256 of {template}")
    geometry_name = f"files/{network['geometry']}"
    stored[geometry_name] = (_sha256(geometry_data), geometry_data)
    names.setdefault(geometry_name, []).append(str(geometry))
    (output / "files").mkdir(parents=True, exist_ok=True)
    for name, (_digest, data) in stored.items():
        (output / name).write_bytes(data)
    document = {
        "format": FORMAT,
        "provenance": "Small recipes that fit-anatomy inherits from the v1 model of the default "
        "chest (anatomy/configs/default_prepared_models.json, fit_defaults): its default scenes, "
        "coronary template, detail-spec digests and the small JSON files it pins, stored once per "
        "content. Written by scripts/fit_recipes.py build.",
        "source_model": str(source_model),
        "source_model_sha256": _sha256(model_bytes),
        "files": sorted(stored),
        "sha256": {name: stored[name][0] for name in sorted(stored)},
        "recorded_as": {name: sorted(names[name]) for name in sorted(stored)},
        "default_scenes": scenes,
        "coronary_template": template_name,
        **{
            k: model[k]
            for k in ("attached_detail_specs", "realism_default", "leaflet_imaging")
            if k in model
        },
    }
    (output / DOCUMENT).write_text(json.dumps(document, indent=1) + "\n")
    load(output / DOCUMENT)
    log(f"{len(stored)} files, {sum(len(d) for _, d in stored.values())} bytes in {output}")
    return document
