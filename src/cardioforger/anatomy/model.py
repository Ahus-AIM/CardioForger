"""The two immutable fitted-anatomy positions shared by every modality.

A model pins one native case/context and two categorical realizations. Rendering
options are deliberately not part of this geometry contract. Unknown coverage
is never replaced by an analytic body or an independently fitted chest.
"""

import argparse
import hashlib
import json
import os
import shutil
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

import numpy as np

from cardioforger.anatomy.context import AnatomyContext
from cardioforger.anatomy.us_position import RigidPose
from cardioforger.core.hashing import file_sha256

FORMAT = "fitted-anatomical-model-v1"
DEFAULT_REGISTRY = Path(__file__).with_name("configs") / "default_prepared_models.json"


def entry_version(entry):
    """Model version of a registry entry (``model_version``; an entry without it is v2 when its name
    starts with ``v2``, else v1)."""
    return int(entry.get("model_version", 2 if str(entry["name"]).startswith("v2") else 1))


def default_model_path(case_path=None, *, version=None):
    """Current fitted default, selected by exact native case rather than guessed anatomy.

    A case selects the entries with its fingerprint AND a model version: ``version`` when given,
    else the newest version the case has. One native case can therefore carry a v1 model and a v2
    model (the unscaled default heart does) and neither lookup is ambiguous; a v1 lookup is pinned
    with ``version=1`` or by name (``named_model_path``). Without a case: the entry flagged
    default."""
    from cardioforger.anatomy.chest_mesh import case_file_fingerprint

    registry = json.loads(DEFAULT_REGISTRY.read_text())
    fingerprint = None
    if case_path is not None:
        fingerprint = case_file_fingerprint(case_path)
    matches = [
        entry
        for entry in registry["models"]
        if (entry["case_fingerprint"] == fingerprint if fingerprint else entry.get("default"))
    ]
    if fingerprint and matches:
        wanted = entry_version(max(matches, key=entry_version)) if version is None else int(version)
        matches = [entry for entry in matches if entry_version(entry) == wanted]
    if len(matches) != 1:
        raise ValueError(
            "No unique prepared default for this native case and model version; "
            "build a matching fitted anatomical model with reconstruct_anatomy.py"
        )
    return _checked_entry_path(matches[0])


def named_model_path(name):
    """The model of the registry entry called ``name`` (a pinned lookup: v1 models of earlier
    records are reached by name, whatever the default is)."""
    registry = json.loads(DEFAULT_REGISTRY.read_text())
    named = [entry for entry in registry["models"] if entry["name"] == name]
    if len(named) != 1:
        raise ValueError(f"The registry has no unique entry called {name!r}")
    return _checked_entry_path(named[0], strict=False)


def _checked_entry_path(entry, strict=True):
    from cardioforger.core.artifacts import artifact_root

    selected = artifact_root() / entry["model"]
    if not selected.is_file():
        raise ValueError(f"Prepared default anatomy is not installed: {selected}")
    if not strict:  # a pinned lookup by name: the model of an earlier record, as recorded
        return selected
    document = json.loads(selected.read_text())
    context_spec = json.loads(_path(selected.parent, document["context"]).read_text())
    if context_spec["identities"]["case_fingerprint"] != entry["case_fingerprint"]:
        raise ValueError("Default model registry and pinned native case differ")
    if document.get("pericardium", {}).get("policy") != "normal-envelope-v1":
        raise ValueError("Installed anatomy does not use the current pericardial default")
    return selected


def v1_reference_model_path():
    """The v1 model (``fitted-anatomical-model-v1``) that v1 tooling and v1 regeneration start
    from: the registry entry named by ``v1_reference``, whatever the current default is."""
    from cardioforger.core.artifacts import artifact_root

    registry = json.loads(DEFAULT_REGISTRY.read_text())
    named = [e for e in registry["models"] if e["name"] == registry["v1_reference"]]
    if len(named) != 1:
        raise ValueError("The registry names no unique v1 reference model")
    selected = artifact_root() / named[0]["model"]
    if not selected.is_file():
        raise ValueError(f"The v1 reference anatomy is not installed: {selected}")
    return selected


def default_fit_inputs():
    """Inputs of ``cardioforger fit-anatomy`` that the registry names (absolute paths).

     ``asset``: the pinned chest asset of the default patient; ``inherit_from``: the recipes
     in Git (``bootstrap/fit-recipes-v1``, written from the v1 model of the default chest) whose
     default scenes, detail recipes and coronary template a fit inherits; ``heart_scale``:
     the similarity scale of the simulated heart in this chest (1.0 since the owner's rule of
    : the heart is never scaled); ``chest_scale``: ``"auto"`` or a number in
     [0.80, 1.20], the similarity of the chest around the unscaled heart. One place with the model
     entries.

     The asset is the unpacked chest imaging pack or the artifact root
     (``chest_imaging_pack.locate``); one that is in neither is the artifact-root path here (a fit
     with an explicit ``--asset`` needs no default asset) and the named error
     :class:`PackageMissing` when ``ChestAsset.load`` opens it."""
    from cardioforger.anatomy import chest_imaging_pack
    from cardioforger.core.artifacts import artifact_root, resolve_input

    block = json.loads(DEFAULT_REGISTRY.read_text())["fit_defaults"]
    from cardioforger.anatomy.merged import require_scale

    require_scale(block["heart_scale"])  # the heart is never scaled (anatomy.merged)
    asset = chest_imaging_pack.locate(block["asset"], required=False)
    return {
        "asset": asset if asset is not None else artifact_root() / block["asset"],
        "inherit_from": resolve_input(block["inherit_from"]),
        "heart_scale": float(block["heart_scale"]),
        "chest_scale": block.get("chest_scale"),
    }


def prepared_model_path(explicit=None, *, case_path=None, version=None):
    """Model behind the ``@prepared`` selector: the explicitly selected model when one is
    given, otherwise the registry default for ``case_path`` (``None``: the global default) at the
    model ``version`` (default: the newest the case has)."""
    if explicit is not None:
        return explicit
    if version is None:
        return default_model_path(case_path=case_path)
    return default_model_path(case_path=case_path, version=version)


class Position(StrEnum):
    CT_MR = "ct_mr"
    US = "us"


REPOSITORY = Path(__file__).resolve().parents[3]


def relocated(path):
    """``path`` (an absolute path recorded in a manifest) that names a file of the repository's own
    tree (``bootstrap/...`` recipes, ``src/cardioforger/...`` configs) in a checkout that no longer
    exists, found at the same repository-relative place of this checkout; ``path`` itself when it
    exists or names no such file. The loader still verifies the file by its recorded checksum."""
    if path.exists():
        return path
    parts = path.parts
    for k, part in enumerate(parts[:-1]):
        if part == "bootstrap" or (part == "src" and parts[k + 1] == "cardioforger"):
            candidate = REPOSITORY.joinpath(*parts[k:])
            if candidate.exists():
                return candidate
    return path


def _path(base, value):
    path = Path(value)
    return relocated(path.resolve()) if path.is_absolute() else (base / path).resolve()


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _names_existing(path):
    """Whether ``path`` exists. A string that cannot be a file name (a component longer than the
    file system allows, such as a recorded refusal text) is not a path: it does not exist, and the
    system's refusal to look it up (``OSError``, ``ENAMETOOLONG``) is no error of the document."""
    try:
        return path.exists()
    except OSError:
        return False


def relative_document(doc, base, root):
    """Manifest with every existing absolute path under ``root`` written relative to ``base``
    (keys of ``files`` included); ``_path`` resolves them back. Paths outside ``root`` (such
    as the SSD source case) stay absolute. The identity is recomputed."""
    base, root = Path(base).resolve(), Path(root).resolve()

    def rel(value):
        path = Path(value)
        if not (
            path.is_absolute() and _names_existing(path) and path.resolve().is_relative_to(root)
        ):
            return value
        return os.path.relpath(path.resolve(), base)

    def walk(node):
        if isinstance(node, dict):
            return {rel(k) if isinstance(k, str) else k: walk(v) for k, v in node.items()}
        if isinstance(node, list):
            return [walk(v) for v in node]
        return rel(node) if isinstance(node, str) else node

    result = walk({k: v for k, v in doc.items() if k != "identity"})
    result["identity"] = _digest(result)
    return result


def absolute_document(doc, base):
    """Inverse of ``relative_document``: every relative path-valued string (value or key,
    ``files`` keys included) written absolute against ``base``. A string is path-valued
    when it has a separator or suffix and names an existing file or directory under
    ``base``. ``identity`` is kept: it names the document as stored, so a writer copying
    this document recomputes it (every prepare step does)."""
    base = Path(base).resolve()

    def ab(value):
        path = Path(value)
        if (
            path.is_absolute()
            or not ("/" in value or path.suffix)
            or not _names_existing(base / path)
        ):
            return value
        return str((base / path).resolve())

    def walk(node):
        if isinstance(node, dict):
            return {ab(k) if isinstance(k, str) else k: walk(v) for k, v in node.items()}
        if isinstance(node, list):
            return [walk(v) for v in node]
        return ab(node) if isinstance(node, str) else node

    return walk(doc)


def _selects_trabeculae(name):
    """Whether the small JSON file ``name`` is a scene with the older ``trabeculae`` layer."""
    path = Path(name)
    if path.suffix != ".json" or not path.is_file() or path.stat().st_size > (1 << 20):
        return False
    try:
        document = json.loads(path.read_text())
    except ValueError:
        return False
    layers = document.get("layers") if isinstance(document, dict) else None
    return isinstance(layers, list) and any(
        isinstance(e, dict) and e.get("layer") == "trabeculae" for e in layers
    )


def derive_attached_detail_model(source, output, recipes, *, provenance):
    """Fork explicit imaging detail while retaining the fitted chest and native case.

    A fresh manifest pins replacement recipes; the source manifest and all fitted
    arrays remain immutable. Scanner consumers still validate their recipe hashes.
    """
    from cardioforger.imaging.scene.layer import model_default_scene
    from cardioforger.imaging.scene.subvalvular import (
        SubvalvularSpec,
        TricuspidSubvalvularSpec,
    )

    if not isinstance(provenance, str) or not provenance.strip():
        raise ValueError("Detail derivation requires explicit provenance")
    allowed = {"subvalvular", "tricuspid_subvalvular"}
    if not recipes or set(recipes) - allowed:
        raise ValueError("Only explicit intraventricular recipes may be derived")
    model = AnatomicalModel.load(source)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    document = json.loads(json.dumps(model.document))
    document.get("attached_detail_specs", {}).pop("trabeculae", None)
    # The dense trabecular layer's recipe files, and the earlier scenes that select it, are not
    # carried by a descendant.
    for name in list(document["files"]):
        if "trabeculae" in Path(name).name or _selects_trabeculae(name):
            del document["files"][name]
    written = {}
    for kind, values in recipes.items():
        cls = SubvalvularSpec if kind == "subvalvular" else TricuspidSubvalvularSpec
        values = cls(**values).recipe()
        written[kind] = values
        path = output / (kind + ".json")
        path.write_text(json.dumps(values, indent=2, allow_nan=False) + "\n")
        document.setdefault("attached_detail_specs", {})[kind] = _digest(values)
        document["files"][str(path)] = file_sha256(path)
    # A descendant owns its scenes too: inherited scenes still select the parent's
    # detail files, which the scanner correctly rejects against the new hashes.
    for position in document.get("default_scenes", {}):
        source_scene = model_default_scene(model, position)
        scene = json.loads(source_scene.read_text())
        # The dense trabecular layer was replaced by cords inside the intraventricular recipes.
        scene["layers"] = [e for e in scene["layers"] if e["layer"] != "trabeculae"]
        for entry in scene["layers"]:
            if entry["layer"] == "anatomy":
                entry["spec"]["model"] = "@prepared"
            elif entry["layer"] in recipes:
                entry["spec"] = str(output / (entry["layer"] + ".json"))
            elif isinstance(entry.get("spec"), str):
                selected = source_scene.parent / entry["spec"]
                if selected.exists():
                    entry["spec"] = str(selected.resolve())
        scene.update(written)
        target = output / ("scene-" + position + ".json")
        target.write_text(json.dumps(scene, indent=2, allow_nan=False) + "\n")
        document["default_scenes"][position] = str(target)
        document["files"][str(target)] = file_sha256(target)
    document["detail_derivation"] = {
        "source_model": str(model.path),
        "source_identity": model.identity,
        "recipes": sorted(recipes),
        "provenance": provenance,
        "scope": "Imaging-only attached detail; native mechanics and fitted volumes unchanged",
    }
    document["files"][str(model.path)] = file_sha256(model.path)
    document["identity"] = _digest({k: v for k, v in document.items() if k != "identity"})
    path = output / "model.json"
    path.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n")
    # The prepared arrays and tables beside the source manifest are read by name from the
    # model's own folder: the descendant links them (the source files stay the only copies).
    for item in model.path.parent.iterdir():
        if not (output / item.name).exists():
            (output / item.name).symlink_to(item.resolve())
    return AnatomicalModel.load(path)


def envelope_box(envelope, shape):
    """The owner's background box on the prepared grid (its rigid query moves only levels)."""
    low = np.asarray(envelope.low, float)
    start = np.rint(low).astype(int)
    stop = start + np.asarray(envelope.background.shape)
    if not np.allclose(low, start) or (start < 0).any() or (stop > np.asarray(shape)).any():
        raise ValueError("Pericardial owner is not an integer box of this prepared volume")
    return tuple(slice(a, b) for a, b in zip(start, stop, strict=True))


def rendered(labels, envelope=None):
    """The categorical owner a scanner query sees at every voxel center, as (copy, box).

    Outside the pericardial owner's box: ``labels``. Inside: ``ContinuousEnvelope.query``
    at the integer center, i.e. the owner background with eligible cells re-layered from
    ``level_mm``/``fluid_weight`` (2001 below 0, 2002 within the fluid, 2003 within the
    sac). This is ``AnatomyLayer._query`` at the reference pose; the heart-motion pull-back
    of later frames is not part of it.
    """
    seen = np.array(labels)
    if envelope is None:
        return seen, None
    box = envelope_box(envelope, seen.shape)
    inside = np.array(envelope.background)
    cells = np.argwhere(envelope.eligible)
    if len(cells):
        inside[tuple(cells.T)] = envelope.query(cells + np.asarray(envelope.low))
    seen[box] = inside
    return seen, box


def us_transport_controls(doc, base):
    """``positions.us.transport_controls`` = {path, sha256, grid}: the saved phase-one US
    transport (soft tissue around the rigid heart). Read from the document when pinned;
    an unpinned (older) document is resolved once by the checksum its US run records
    (None without a recorded US run)."""
    pinned = doc["positions"]["us"].get("transport_controls")
    if pinned is not None:
        return {**pinned, "path": str(_path(base, pinned["path"]))}
    runs = [
        _path(base, p).parent for p in doc["files"] if Path(p).name == "first-position-labels.npy"
    ]
    return _locate_transport_controls(runs[0]) if runs else None


def _locate_transport_controls(us_run):
    review = json.loads((us_run / "review.json").read_text())
    expected = review["input_provenance"]["placement_controls_sha256"]
    matches = [
        p
        for p in sorted(us_run.parent.glob("*/transport-controls.npz"))
        if file_sha256(p) == expected
    ]
    if len(matches) != 1:
        raise ValueError("US phase-one transport controls not found by their recorded checksum")
    grid = json.loads((matches[0].parent / "review.json").read_text())["position"]["grid"]
    return {"path": str(matches[0]), "sha256": expected, "grid": grid}


@dataclass
class AnatomicalModel:
    path: Path
    document: dict
    _context: AnatomyContext | None
    identity: str
    _envelopes: dict = field(default_factory=dict, init=False, repr=False)
    _volumes: dict = field(default_factory=dict, init=False, repr=False)

    @classmethod
    def load(cls, path):
        path = Path(path).resolve()
        doc = json.loads(path.read_text())
        if doc.get("format") == "fitted-anatomical-model-v2":
            from cardioforger.anatomy.model_v2 import load_v2

            return load_v2(path)
        if doc.get("format") != FORMAT or set(doc.get("positions", {})) != set(Position):
            raise ValueError("Anatomical model requires exactly ct_mr and us fitted positions")
        identity = doc.get("identity")
        if identity != _digest({k: v for k, v in doc.items() if k != "identity"}):
            raise ValueError("Anatomical model manifest identity differs")
        for name in doc["files"]:
            if not _path(path.parent, name).exists():
                raise FileNotFoundError(f"Anatomical model input missing: {name}")
        context_spec = AnatomyContext.specification(_path(path.parent, doc["context"]))
        if AnatomyContext.declared_identity(context_spec) != doc["context_identity"]:
            raise ValueError("Anatomical model belongs to another fitted context")
        shape = tuple(doc["grid"]["shape"])
        for value in doc["positions"].values():
            array = np.load(_path(path.parent, value["volume"]), mmap_mode="r", allow_pickle=False)
            if array.shape != shape or array.dtype != np.uint16:
                raise ValueError("Anatomical position has a different grid or label dtype")
        controls = doc["positions"]["us"].get("transport_controls")
        if controls is not None and (
            set(controls) != {"path", "sha256", "grid"}
            or doc["files"].get(controls["path"]) != controls["sha256"]
        ):
            raise ValueError("US transport controls must be a listed file with its sha256 and grid")
        # Copies of the document never inherit paths relative to this directory.
        return cls(path, absolute_document(doc, path.parent), None, identity)

    @property
    def context(self):
        """Load fitted arrays only for a geometric consumer, never to resolve settings."""
        if self._context is None:
            self._context = AnatomyContext.load(_path(self.path.parent, self.document["context"]))
        return self._context

    def require_position(self, position):
        """``Position(position)``, refused by name when this model was fitted without it (a model
        fitted with ``fit-anatomy --positions ct_mr`` has no ultrasound position)."""
        position = Position(position)
        if position not in self.document["positions"]:
            fitted = self.document.get("fitted_positions", list(self.document["positions"]))
            raise ValueError(
                f"This anatomical model has no {position.value} position (fitted positions: "
                f"{fitted}): {self.document.get('positions_reason', 'not fitted')}"
            )
        return position

    def volume(self, position):
        """Read-only memory map, opened once so repeated queries reuse its pages."""
        position = self.require_position(position)
        if position not in self._volumes:
            self._volumes[position] = np.load(
                _path(self.path.parent, self.document["positions"][position]["volume"]),
                mmap_mode="r",
                allow_pickle=False,
            )
        return self._volumes[position]

    def pose(self, position):
        position = self.require_position(position)
        raw = self.document["positions"][position]["heart_pose"]
        return RigidPose(
            np.array(raw["pivot_mm"]),
            np.array(raw["translation_mm"]),
            np.array(raw["rotation_vector_rad"]),
        )

    def patient_direction_to_native(self, direction, position=Position.CT_MR):
        """Rigid patient RAS direction in native imaging coordinates, without dense input reads.

        The fitted CT is RAS millimetres. Undo the prepared position's rigid
        pose, then the declared CT/heart frame transforms. Translation cancels.
        This defines global patient axes, not local axes of a deformed organ.
        """
        from cardioforger.anatomy.chest_mesh import Placement

        direction = np.asarray(direction, dtype=float)
        if direction.shape != (3,) or not np.isfinite(direction).all():
            raise ValueError("Patient direction must be a finite three-vector")
        if np.linalg.norm(direction) <= 1e-12:
            raise ValueError("Patient direction must be nonzero")
        context_path = _path(self.path.parent, self.document["context"])
        spec = AnatomyContext.specification(context_path)
        placement_path = _path(context_path.parent, spec["chest"]) / "placement.json"
        placement = Placement.from_json(json.loads(placement_path.read_text()))
        points = self.pose(position).inverse(np.stack((np.zeros(3), direction)))
        return (points[1] - points[0]) @ placement.ct_rotation @ placement.heart_rotation.T

    def envelope(self, position):
        """One canonical continuous owner, shared by diagnostics and scanners."""
        position = self.require_position(position)
        name = self.document["positions"][position].get("pericardium")
        if name is None:
            return None  # explicitly loaded earlier categorical reference
        if position not in self._envelopes:
            from cardioforger.anatomy.pericardium import ContinuousEnvelope

            self._envelopes[position] = ContinuousEnvelope.load(_path(self.path.parent, name))
        return self._envelopes[position]

    def query_volume(self, points_mm, position):
        """Material identities at continuous prepared-position coordinates."""
        from cardioforger.anatomy.material_grid import sample

        grid = self.document["grid"]
        indices = (np.asarray(points_mm) - grid["origin_mm"]) / grid["spacing_mm"]
        result = sample(
            self.volume(position),
            np.array(grid["origin_mm"]),
            grid["spacing_mm"],
            np.asarray(points_mm),
        )
        owner = self.envelope(position)
        if owner is not None:
            codes = owner.query(indices)
            valid = codes != 65535
            result[valid] = codes[valid]
        return result

    def material_fractions(self, points_mm, position, *, footprint_mm, samples=2):
        """Normalized subcell quadrature of the same owner, never label interpolation."""
        from itertools import product

        if samples not in (2, 3, 4) or not np.isfinite(footprint_mm) or footprint_mm < 0:
            raise ValueError("Finite nonnegative footprint and2/3/4 samples required")
        points = np.asarray(points_mm)
        fractions = {}
        offsets = list(product((np.arange(samples) + 0.5) / samples - 0.5, repeat=3))
        for offset in offsets:
            codes = self.query_volume(points + np.array(offset) * footprint_mm, position)
            for code in np.unique(codes):
                if int(code) not in fractions:
                    fractions[int(code)] = np.zeros(len(points))
                fractions[int(code)] += (codes == code) / len(offsets)
        return fractions

    def native_to_volume(self, points_m, position):
        return self.pose(position).forward(self.context.to_ct_mm(points_m))

    def volume_to_native(self, points_mm, position):
        return self.context.to_native_m(self.pose(position).inverse(points_mm))

    def dependencies(self):
        paths = [self.path, *[_path(self.path.parent, name) for name in self.document["files"]]]
        context_path = _path(self.path.parent, self.document["context"])
        context = AnatomyContext.specification(context_path)
        for name, files in {
            "chest": ("manifest.json", "chest-mesh.npz", "vessel_mesh.npz", "placement.json"),
            "labels": ("manifest.json", "labels.nii.gz", "labels.json"),
        }.items():
            paths.extend(_path(context_path.parent, context[name]) / filename for filename in files)
        paths.append(_path(context_path.parent, context["case"]))
        return list(dict.fromkeys(paths))

    def scanner_spec(self, position, *, provenance, **options):
        if options.keys() - {
            "regions",
            "materials",
            "max_scatterers",
            "disabled_categories",
            "acoustic_policy",
            "attenuation_policy",
            "surroundings_motion",
        }:
            raise ValueError(
                "Only material/sampling/visibility/acoustic/surroundings-motion options may "
                "supplement fixed anatomy"
            )
        return {
            "schema": 1,
            "model": str(self.path),
            "position": Position(position).value,
            "provenance": provenance,
            **options,
        }

    def metadata(self, position):
        return {
            "format": FORMAT,
            "identity": self.identity,
            "context_identity": self.context.identity,
            "position": self.require_position(position).value,
            "source": str(self.path),
            "limits": self.document["limits"],
            "pericardium_policy": self.document.get("pericardium", {}).get("policy", "legacy"),
            "leaflet_imaging": self.document.get("leaflet_imaging"),
        }


def export_model(
    context_path,
    reference_review,
    us_run,
    heart_pose,
    output,
    *,
    source_frame=None,
):
    """The continuous-envelope model: the categorical reference promoted by the pericardium."""
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("Anatomical models are immutable; use a fresh manifest path")
    from cardioforger.anatomy.pericardium_prepare import prepare

    reference = json.loads(Path(reference_review).read_text())
    if source_frame is None:
        expected = reference["source_frame"]["source_frame_sha256"]
        matches = [
            Path(p)
            for p, h in reference.get("source_files", {}).items()
            if h == expected and Path(p).suffix == ".npz" and Path(p).is_file()
        ]
        if len(matches) != 1:
            raise ValueError("Default continuous anatomy requires its exact --source-frame")
        source_frame = matches[0]
    base = _export_categorical_reference(
        context_path,
        reference_review,
        us_run,
        heart_pose,
        output.parent / "categorical-reference" / "model.json",
    )
    promoted = prepare(base.path, source_frame, us_run, output.parent / "normal-envelope")
    output.write_bytes(promoted.path.read_bytes())
    return AnatomicalModel.load(output)


def _export_categorical_reference(context_path, reference_review, us_run, heart_pose, output):
    """The original categorical/normal-offset reference, the input of the pericardium."""
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("Anatomical models are immutable; use a fresh manifest path")
    context = AnatomyContext.load(context_path)
    reference_review = Path(reference_review).resolve()
    us_run = Path(us_run).resolve()
    reference = json.loads(reference_review.read_text())
    us = json.loads((us_run / "review.json").read_text())
    pose = json.loads(Path(heart_pose).read_text())["rigid"]
    if any(d["context"]["identity"] != context.identity for d in (reference, us)):
        raise ValueError("The two positions must belong to one fitted anatomical context")
    if us["input_provenance"]["material_review_sha256"] != file_sha256(reference_review):
        raise ValueError("US geometry uses another reference material interpretation")
    if us.get("heart_pose", pose) != pose:
        raise ValueError("US heart pose does not match its exported placement")
    if us["input_provenance"].get("pose_sha256", file_sha256(heart_pose)) != file_sha256(
        heart_pose
    ):
        raise ValueError("US heart pose differs from its source binding")
    if (
        us["input_provenance"]["source_frame_sha256"]
        != reference["source_frame"]["source_frame_sha256"]
    ):
        raise ValueError("Anatomical positions use different source native frames")
    if not us.get("volume_audits") or not us["volume_audits"][-1]["passed"]:
        raise ValueError("US model requires a passed full-volume exposure audit")
    standard = reference_review.parent / "reference-labels.npy"
    ultrasound = us_run / "us-labels.npy"
    shape = np.load(standard, mmap_mode="r").shape
    if np.load(ultrasound, mmap_mode="r").shape != shape:
        raise ValueError("Reference and US position grids differ")
    codes = set(map(int, np.unique(np.load(standard, mmap_mode="r"))))
    codes.update(map(int, np.unique(np.load(ultrasound, mmap_mode="r"))))
    if codes & {4000, 9000, 1060, 1061}:
        raise ValueError("Model contains retired lung caps or unresolved numerical material")
    classes = {str(k): reference["tissues"][str(k)] for k in sorted(codes)}
    zero = RigidPose(np.zeros(3), np.zeros(3), np.zeros(3)).metadata()
    files = [
        Path(context_path).resolve(),
        standard,
        ultrasound,
        reference_review,
        us_run / "review.json",
        Path(heart_pose).resolve(),
    ]
    from cardioforger.imaging.materials import default_config_path

    details = {
        kind: default_config_path(filename)
        for kind, filename in {
            "coronary_arteries": "scene_coronaries_default.json",
        }.items()
    }
    # A prepared model must outlive the temporary checkout that built it.
    recipe = output.parent / "recipe"
    recipe.mkdir(parents=True, exist_ok=False)
    for kind, path in details.items():
        target = recipe / path.name
        shutil.copy2(path, target)
        details[kind] = target
    files.extend(details.values())
    doc = {
        "attached_detail_specs": {
            kind: _digest(json.loads(path.read_text())) for kind, path in details.items()
        },
        "format": FORMAT,
        "context": str(Path(context_path).resolve()),
        "context_identity": context.identity,
        "grid": {**reference["grid"], "shape": list(shape)},
        "classes": classes,
        "positions": {
            "ct_mr": {"volume": str(standard), "heart_pose": zero},
            "us": {"volume": str(ultrasound), "heart_pose": pose},
        },
        "files": {str(p): file_sha256(p) for p in files},
        "source_frame": reference["source_frame"],
        "time_s": reference["time_s"],
        "landmarks": reference["landmarks"],
        "us_field": us["field"],
        "limits": [
            "Native cells, cavities and saved leaflets retain dynamic cardiac ownership.",
            "The fitted environment is pinned; dynamic joints/contact remain unqualified.",
            "Prepared volume coverage is finite; no implicit mesh/analytic extrapolation.",
            "Only ct_mr and us are anatomical positions; visibility is a rendering choice.",
        ],
    }
    if "placement_controls_sha256" in us["input_provenance"]:
        controls = _locate_transport_controls(us_run)
        doc["positions"]["us"]["transport_controls"] = controls
        doc["files"][controls["path"]] = controls["sha256"]
    doc["identity"] = _digest(doc)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
    return AnatomicalModel.load(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("context", "reference-review", "us-run", "heart-pose", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--source-frame", type=Path)
    a = parser.parse_args()
    print(
        export_model(
            a.context,
            a.reference_review,
            a.us_run,
            a.heart_pose,
            a.output,
            source_frame=a.source_frame,
        ).path
    )


if __name__ == "__main__":
    main()
