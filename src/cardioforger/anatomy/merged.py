"""The one way a simulated heart is merged with a chest.

A merged scene is the fitted anatomical model of a heart placed in a named chest
(``fit-anatomy``: the heart at scale 1.0, the chest scaled by ``auto`` within 0.80 to 1.20, the
great vessels as tubes clamped to the moving heart). Every consumer (the coronary screen, the MR
cines, the echo views, any scene render) obtains it here, so that heart, chest and scales are the
same everywhere and a wrong or missing one is a named error, never a silent default:

* :func:`fit_arguments` builds the ``fit-anatomy`` command (no heart scale exists to give; the
  chest must be named);
* :func:`merged_scene` loads a fitted folder through ``AnatomicalModel.load`` (checksums of the
  model's files and context identity), checks it against the heart's native case, the named chest
  (its registered asset by content hash) and the scale rule, and returns the model, its scene and
  the identity record that every output carries;
* :func:`inputs_identity` is what the reuse of one fit by another stage compares.

Errors derive from :class:`MergeError`; each has a ``criterion``.
"""

from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path

from cardioforger.anatomy.chest_registry import ChestNotNamed  # noqa: F401 (re-export)
from cardioforger.core.hashing import file_sha256

HEART_SCALE = 1.0
"""The scale of every simulated heart: 1, never another (owner's rule). The
chest is scaled to fit the heart (``CHEST_SCALE_BOUNDS``), by ``chest_room.choose_similarity``."""
CHEST_SCALE_BOUNDS = (0.80, 1.20)
"""The allowed chest scale (``chest_scale.CHEST_SCALE_MIN/MAX``)."""
CHEST_SCALE_FORMAT = "chest-similarity-v1"
SCALED_CASE_RECORD = "heart-scale.json"


class MergeError(ValueError):
    """A heart and a chest that are not merged as required: the base of the named errors."""

    criterion = "merge"

    def __init__(self, message, numbers=None):
        super().__init__(f"{self.criterion}: {message}")
        self.numbers = numbers


class HeartScaleRefused(MergeError):
    """A heart at another scale than 1.0 (a scaled case, or a model that records a scale)."""

    criterion = "heart_scale"


class ChestScaleRefused(MergeError):
    """A model without a chest scale record, or with one outside ``CHEST_SCALE_BOUNDS``."""

    criterion = "chest_scale"


class IdentityMismatch(MergeError):
    """The fitted model is not the one of this heart, this chest or this model's own files."""

    criterion = "identity"


class FitMissing(MergeError):
    """A fitted folder that is not a complete ``ct_mr`` model of the layered anatomy."""

    criterion = "fit_missing"


class AorticCollarMissing(MergeError):
    """A scene whose aortic tube records no collar: the native root wall (label 40) beyond the
    heart's own root would stay beside the tube (a second wall), so such a scene is not used."""

    criterion = "aortic_collar"


def require_unscaled_case(case_dir):
    """Refuse a native case that is a scaled copy (a ``heart-scale.json`` beside it)."""
    record = Path(case_dir).parent / SCALED_CASE_RECORD
    if record.is_file():
        raise HeartScaleRefused(
            f"{case_dir} is a scaled copy of a heart ({record}): the heart is fitted at scale "
            f"{HEART_SCALE}, the chest is the one that scales"
        )


def require_scale(scale):
    """``HEART_SCALE`` for 1.0 (or ``None``, an unscaled record), else ``HeartScaleRefused``."""
    if scale is not None and float(scale) != HEART_SCALE:
        raise HeartScaleRefused(f"heart scale {scale} is not {HEART_SCALE}")
    return HEART_SCALE


def chest_identity(chest):
    """``{"name", "asset", "asset_manifest_sha256"}`` of a registered, usable chest. The chest has
    to be named (:class:`ChestNotNamed`); its asset has to be unpacked (``PackageMissing``)."""
    from cardioforger.anatomy import chest_registry

    directory = chest_registry.asset_path(chest)
    return {
        "name": chest,
        "asset": str(directory),
        "asset_manifest_sha256": file_sha256(Path(directory) / "manifest.json"),
    }


def case_sha256(case_dir):
    """The identity of a native heart: sha256 of the mechanics ``case.npz`` of ``case_dir``."""
    path = Path(case_dir) / "case.npz"
    if not path.is_file():
        raise FitMissing(f"no case.npz in {case_dir}")
    return file_sha256(path)


def fit_arguments(
    case_dir, run_dir, output, *, chest, route, device, name, template=None
) -> list[str]:
    """The ``fit-anatomy`` arguments of a merged scene: ``route`` (``beat_screen.fit_route``: the
    source frame, the initial pose, the sweep window and ``--positions``), the named chest with
    ``--chest-scale auto``, no heart scale. ``chest`` is required."""
    chest_identity(chest)  # named, registered and unpacked, before a minute of fit is spent
    require_unscaled_case(case_dir)
    return [
        "fit-anatomy",
        "--case",
        str(case_dir),
        "--run",
        str(run_dir),
        "--output",
        str(output),
        *route,
        "--chest",
        chest,
        "--chest-scale",
        "auto",
        "--device",
        device,
        *([] if template is None else ["--coronary-template", str(template)]),
        "--name",
        name,
    ]


def fit_process(arguments):
    """The command line of a ``fit-anatomy`` run (``fit_arguments``) as a Python subprocess."""
    return [
        sys.executable,
        "-c",
        "from cardioforger.cli import main; raise SystemExit(main())",
        *arguments,
    ]


def _digest(document):
    return hashlib.sha256(json.dumps(document, sort_keys=True, default=float).encode()).hexdigest()


def inputs_identity(case_dir, chest, route, template_sha256=None):
    """The identity the reuse of a fit compares: the heart's case content, the chest by name and
    asset content, the heart scale, the route arguments and (when given) the coronary template."""
    return {
        "heart_case_sha256": case_sha256(case_dir),
        "chest": chest_identity(chest) | {"asset": None},
        "heart_scale": HEART_SCALE,
        "route": list(route),
        "template_sha256": template_sha256,
    }


@dataclass(frozen=True)
class MergedScene:
    """A verified merged scene: the fitted model, its ``ct_mr`` scene file and the identity."""

    model: object
    model_path: Path
    scene_path: Path
    identity: dict

    def position_scene(self, position):
        """The default scene file of a fitted ``position`` (``ct_mr`` or ``us``); a position the
        fit did not make is a named ``FitMissing`` (a ``--positions ct_mr`` fit has no ``us``)."""
        document = self.model.document
        fitted = document.get("fitted_positions", list(document["positions"]))
        if position not in fitted:
            raise FitMissing(
                f"{self.model_path} has no {position} position (fitted: {fitted}): "
                f"{document.get('positions_reason', 'not fitted')}"
            )
        return Path(document["default_scenes"][position])


def _read(path):
    return json.loads(Path(path).read_text())


def merged_scene(prepared, *, chest, native_case, device=None):
    """Load the fitted folder ``prepared`` (``model.json``) as the merged scene of the heart whose
    mechanics case is ``native_case`` (a folder holding ``case.npz``) in the named ``chest``.

    ``chest`` is required. Raises a :class:`MergeError` (``FitMissing``, ``HeartScaleRefused``,
    ``ChestScaleRefused``, ``IdentityMismatch``, ``AorticCollarMissing``) or the loader's own
    error (``AnatomicalModel.load`` verifies the model's identity digest and file checksums) for
    anything that is not exactly this heart in exactly this chest at the scales of the rule.
    ``device`` is unused by the checks (scene painting takes the card of the request)."""
    from cardioforger.anatomy.model import AnatomicalModel

    prepared = Path(prepared)
    model_path = prepared / "model.json" if prepared.is_dir() else prepared
    if not model_path.is_file():
        raise FitMissing(f"no model.json at {model_path}")
    wanted = chest_identity(chest)
    heart = case_sha256(native_case)
    require_unscaled_case(native_case)
    loaded = AnatomicalModel.load(model_path)
    document = loaded.document  # paths made absolute by the loader
    if document.get("format") != "fitted-anatomical-model-v2":
        raise FitMissing(f"{model_path} is a {document.get('format')!r}, not a layered model v2")
    fitted = document.get("fitted_positions", list(document["positions"]))  # absent: both
    if "ct_mr" not in fitted:
        raise FitMissing(f"{model_path} has no ct_mr position: {fitted}")
    scene_path = Path(document["default_scenes"]["ct_mr"])
    if not scene_path.is_file():
        raise FitMissing(f"the model's ct_mr scene {scene_path} is missing")
    native = document["native"]
    require_scale(native.get("heart_scale"))
    if native["case_sha256"] != heart:
        raise IdentityMismatch(
            f"the model was fitted to another heart: case {native['case_sha256'][:12]}, "
            f"this heart's case {heart[:12]}"
        )
    if document["chest_asset"]["manifest_sha256"] != wanted["asset_manifest_sha256"]:
        raise IdentityMismatch(
            f"the model was fitted in another chest than {chest!r}: asset manifest "
            f"{document['chest_asset']['manifest_sha256'][:12]}, {chest!r} is "
            f"{wanted['asset_manifest_sha256'][:12]}"
        )
    scale = document.get("chest_scale")
    low, high = CHEST_SCALE_BOUNDS
    if scale is None:
        raise ChestScaleRefused("the model records no chest scale")
    if scale.get("format") != CHEST_SCALE_FORMAT or not low <= float(scale["scale"]) <= high:
        raise ChestScaleRefused(
            f"chest scale {scale.get('scale')} outside [{low}, {high}] or in another format",
            scale,
        )
    _require_aortic_collar(document)
    identity = {
        "heart_case_sha256": heart,
        "heart_scale": HEART_SCALE,
        "chest": chest,
        "chest_asset_manifest_sha256": wanted["asset_manifest_sha256"],
        "chest_scale": float(scale["scale"]),
        "model_identity": document["identity"],
        "fit_config_sha256": _digest(
            {
                "heart_scale": HEART_SCALE,
                "chest": chest,
                "chest_asset_manifest_sha256": wanted["asset_manifest_sha256"],
                "chest_scale": scale,
                "time_s": native["time_s"],
                "sweep_window_s": native["sweep_window_s"],
                "positions": fitted,
            }
        ),
    }
    return MergedScene(loaded, model_path, scene_path, identity)


def _require_aortic_collar(document):
    """The ct_mr tubes have to record an aortic collar: the scene then carves the native root wall
    (label 40) beyond it, so that the tube is the only wall there. A model without one is refused
    by name, never imaged with the native wall kept beside the tube."""
    record = document["positions"]["ct_mr"].get("accommodation") or {}
    path = record.get("document")
    if path is None:
        raise AorticCollarMissing("the model's ct_mr position has no accommodation record")
    tubes = ((_read(path).get("tubes") or {}).get("record") or {}).get("info") or {}
    if tubes.get("aorta_collar_mm") is None:
        raise AorticCollarMissing(f"the tubes of {path} record no aorta_collar_mm")
