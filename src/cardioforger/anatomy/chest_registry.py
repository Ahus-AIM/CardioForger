"""Prepared chests by name (``configs/chest_assets.json``).

A chest asset (``chest_asset.py``) and its interior overlay (``chest_interior.py``) are prepared
once per chest (``cardioforger/components/chest_fit/chest_cohort_build.py``). This registry names
them, with the descriptor numbers of the chest and the verdict of its preparation, so that
``cardioforger fit-anatomy --chest NAME`` and the scanner's overlay lookup can use any prepared
chest without a path. The default entry is the chest of the registry default model; a refused
chest is kept with its reason and cannot be selected. Paths are relative to the artifact root.
"""

import json
from pathlib import Path

REGISTRY = Path(__file__).with_name("configs") / "chest_assets.json"
SCHEMA = 1
USABLE = (
    "accepted",
    "screened",
)  # screened: built and past the port screen, functional proof pending
VERDICTS = ("accepted", "screened", "refused", "preflight_refused")
# the imaging contract of a chest (``imaging_contract`` of its entry): the effective role-assignment
# and MR-material hashes that the scanner records for a cine fitted in this chest (they follow the
# chest's class table, not the heart) and the sha256 of the chest asset's class table; written when
# the chest is registered and reviewed, compared by the cohort imaging qualification
IMAGING_CONTRACT_KEYS = ("role_assignment_sha256", "mr_materials_sha256", "class_table_sha256")
# preflight_refused: the CT-only pre-flight (chest_preflight.py) flagged the chest before any
# graph stage; the entry names the flagged criteria (``criterion``), the numbers are in its reason
DESCRIPTORS = (
    "chest_width_mm",
    "chest_depth_mm",
    "subcutaneous_fat_mm",
    "lungs_ml",
    "heart_ml",
)


class ChestRefused(ValueError):
    """A chest whose preparation was refused (its reason is in the message)."""


class ChestNotNamed(ValueError):
    """No chest was named. A heart is merged with a chest that is named; the registry's ``default``
    is the chest of the registry's default model, never a chest chosen for a heart by omission."""


def _named(name):
    if not isinstance(name, str) or not name:
        raise ChestNotNamed(f"a chest must be named (one of {names()}), not {name!r}")
    return name


def load(path=REGISTRY):
    """The registry document, checked: schema, names, verdicts, usable paths and the default."""
    document = json.loads(Path(path).read_text())
    if document.get("schema") != SCHEMA:
        raise ValueError(f"{path}: chest registry schema {document.get('schema')} is not {SCHEMA}")
    seen = set()
    for chest in document["chests"]:
        name = chest["name"]
        if name in seen:
            raise ValueError(f"{path}: chest {name!r} is listed twice")
        seen.add(name)
        if chest["verdict"] not in VERDICTS:
            raise ValueError(
                f"{path}: chest {name!r} has verdict {chest['verdict']!r}, not one of {VERDICTS}"
            )
        if chest["verdict"] in USABLE:
            contract = chest.get("imaging_contract")
            if contract is not None and any(k not in contract for k in IMAGING_CONTRACT_KEYS):
                raise ValueError(
                    f"{path}: chest {name!r} imaging_contract lacks {IMAGING_CONTRACT_KEYS}"
                )
            for key in ("asset", "overlay"):
                if not chest.get(key) or Path(chest[key]).is_absolute():
                    raise ValueError(
                        f"{path}: chest {name!r} needs a {key} path relative to the artifact root"
                    )
            missing = [d for d in DESCRIPTORS if d not in chest.get("descriptors", {})]
            if missing:
                raise ValueError(f"{path}: chest {name!r} lacks descriptors {missing}")
        elif not chest.get("reason"):
            raise ValueError(f"{path}: refused chest {name!r} must record its reason")
        elif chest["verdict"] == "preflight_refused" and not chest.get("criterion"):
            raise ValueError(f"{path}: pre-flight refused chest {name!r} must name its criterion")
    default = document["default"]
    if (
        default not in seen
        or next(c for c in document["chests"] if c["name"] == default)["verdict"] not in USABLE
    ):
        raise ValueError(f"{path}: the default chest {default!r} is not a usable entry")
    return document


def entry(name, path=REGISTRY):
    """Registry entry of a usable chest; no name, refused or unknown: named error."""
    document = load(path)
    name = _named(name)
    matches = [c for c in document["chests"] if c["name"] == name]
    if not matches:
        raise KeyError(
            f"No chest {name!r} in the registry; known: {names(path=path, usable=False)}"
        )
    chest = matches[0]
    if chest["verdict"] not in USABLE:
        raise ChestRefused(f"Chest {name!r} was refused: {chest['reason']}")
    return chest


def imaging_contract(name, path=REGISTRY):
    """The registered imaging contract of a usable chest, or ``None`` where none was written."""
    return entry(name, path).get("imaging_contract")


def overlay_identity(name, *, root=None, path=REGISTRY):
    """The ``overlay_sha256`` of a usable chest's registered interior overlay (its manifest)."""
    manifest = overlay_path(name, root=root, path=path) / "manifest.json"
    return json.loads(manifest.read_text())["overlay_sha256"]


def default_name(path=REGISTRY):
    return load(path)["default"]


def names(path=REGISTRY, usable=True):
    return [c["name"] for c in load(path)["chests"] if not usable or c["verdict"] in USABLE]


def asset_path(name, *, root=None, path=REGISTRY):
    """Absolute chest asset directory of a usable chest: the unpacked chest imaging pack or the
    artifact root (``chest_imaging_pack.locate``); an explicit ``root`` is a plain artifact root."""
    from cardioforger.anatomy import chest_imaging_pack

    return chest_imaging_pack.locate(entry(name, path)["asset"], artifacts=root)


def overlay_path(name, *, root=None, path=REGISTRY):
    """Absolute interior overlay directory of a usable chest (as :func:`asset_path`)."""
    from cardioforger.anatomy import chest_imaging_pack

    return chest_imaging_pack.locate(entry(name, path)["overlay"], artifacts=root)


def overlay_directories(path=REGISTRY):
    """Overlay directories (relative to the artifact root) of every usable chest."""
    return [c["overlay"] for c in load(path)["chests"] if c["verdict"] in USABLE]
