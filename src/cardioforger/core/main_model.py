"""Portable input contract for the unified IAS and rounded AV main model."""

import hashlib
import json
import shutil
from pathlib import Path

from cardioforger.core.artifacts import artifact_root, data_root

MODEL = "thin-ias-v6+conduction-av-v1+aortic-root-v1+rounded-av-v1"
ANATOMY = "thin-ias-v6+aortic-root-v1"
CASE_SHA256 = "32f73e42ce63e64804e52822507b4790d2f6b9232b27330086f1c03c0039eafd"
ROOT_DESIGN = {
    "sinus_mm": 34.0,
    "stj_mm": 30.0,
    "cusp_height_mm": 18.55,
    "annulus_mm": 0.0,
    "gap_mm": 3.0,
    "decay_mm": 15.0,
    "z_below_mm": 5.0,
    "z_above_mm": 10.0,
    "top_mm": 0.0,
    "theta_bins": 72,
    "dz_mm": 1.0,
    "ray_step_mm": 0.25,
    "ray_max_mm": 45.0,
    "smooth_bins": 4.0,
    "smooth_z_bins": 4.0,
    "rounds": 3,
    "envelope_margin_mm": 1.5,
    "hinge_band_mm": 2.0,
    "fade_below_rim": False,
}
INPUTS = "prepared/valves/rounded-aortic"
ACCEPTED = "cardiac/root5-rounded/frozen-inputs"
HASHES = {
    "mechanical-geometry.npz": "de63dd3a83e07564e5f0b7cbfc1c445ec6391e4d5fe9afd1012646af391c8ba6",
    "placement.json": "0241e82c0e558495aeb97ea4d2eb3c4dd707fa635a7090d1ba2a758208f995ce",
    "native-root-envelope.npz": "f6f2bd1afa51e4df1c6c97c902ee1918762c58bbf1e0fa55a3b88db433314647",
}


# The assets and the fixed chain inputs of ``core.prepare_all`` are tracked in Git
# (``bootstrap/model-inputs``, see its ``inputs.json``); the artifact root is the fallback.
TRACKED_INPUTS = Path(__file__).resolve().parents[3] / "bootstrap/model-inputs"


def accepted_inputs():
    root = artifact_root()
    return {
        name: TRACKED_INPUTS / name
        if (TRACKED_INPUTS / name).is_file()
        else root
        / ("cardiac/default-main-v1" if name == "native-root-envelope.npz" else ACCEPTED)
        / name
        for name in HASHES
    }


def verify_inputs(paths):
    """Verify three model assets, never a whole data/run inventory."""
    for name, expected in HASHES.items():
        path = Path(paths[name])
        if not path.is_file():
            raise ValueError(
                f"Missing accepted main-model asset: {path}. Restore the recorded "
                "artifact inputs (CARDIOFORGER_ARTIFACTS), or select a historical profile."
            )
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Accepted main-model asset differs: {path}")


ROOT6_ANATOMY = "thin-ias-v6+aortic-root-v1+root-continuity-v1"
ROOT7_ANATOMY = ROOT6_ANATOMY + "+pulmonary-annulus-v1"
TISSUE_LABELS_SUFFIX = "+tissue-labels-v1"
ROOT6_LABELS_ANATOMY = ROOT6_ANATOMY + TISSUE_LABELS_SUFFIX
ROOT7_LABELS_ANATOMY = ROOT7_ANATOMY + TISSUE_LABELS_SUFFIX
ROOT8_ANATOMY = ROOT7_ANATOMY + "+gv1-pulmonary-trunk-v1" + TISSUE_LABELS_SUFFIX
ROOT9_ANATOMY = ROOT8_ANATOMY + "+la-apposition-v1"
ROOT10_ANATOMY = ROOT9_ANATOMY + "+fibre-q32-v1"
ROOT11_ANATOMY = ROOT10_ANATOMY + "+ep-canonical-v1"
ROOT12_ANATOMY = ROOT11_ANATOMY + "+hand-mesh-v1"
# Head of the data-version stack (tests/test_default_stack.py guards its identity).
# The launcher's Karlsruhe heart (core.main_simulation.REFERENCE_DATA_DIR, DEFAULT_PROFILE) is the
# stack head with the default stack profile (four ring-fit shells; PV root on trunk lumen 178).
REFERENCE_DATA_VERSION = "main-root12"


def reference_data_directory():
    """``<data root>/main-root12``: the unpacked package of the reference data version, the
    Karlsruhe reference heart (path only; ``artifacts.require_unpacked`` checks it,
    ``scripts/data_package.py unpack`` creates it)."""
    return data_root() / REFERENCE_DATA_VERSION


UNPACK_REFERENCE_DATA = "uv run python scripts/data_package.py unpack"
DATA_IDENTITIES = {
    "main-root8": {
        "identity": "be89a556bd6926c48773b21a52ef6abb6b4e838f5b461bb487f48866160fb0a6",
        "content_sha256": "2163578969b3bc0b4b6a38413ac165649216b2fd4a014f0a5d186e729ad03be5",
        "ring_valves_sha256": "fd41beb7dfb023ed6e4f712bd31cb938f35eda62344baf3e5d13ccb6d7b225c9",
        "manifest_sha256": "271f775c949ae3601573386b6c6e1ab1b441d6c5a41cfcf9eb98991441e5b937",
    },
    # the default: hinged cells removed, default chord routings (before:
    # c689738e...)
    "main-root9": {
        "identity": "4fb85239960c9fafe50d57bc8d8387420a21618b000603ab5892b9498dc0b51c",
        "content_sha256": "8aa4761015a667b590f6f20bb73674925b98ffbf954a63f655374f3deff8c8ec",
        "ring_valves_sha256": "bcca05120c030a55b9dd11ca004c35652d4765cefcdecda5484b44659d9b0f5b",
        "manifest_sha256": "8764a0abad8af4660446994329c3987a8d3525ff37979eec0f20e1ef15768834",
    },
    "main-root10": {
        "identity": "a872b7449e4e24f63b994fca4e22cad06e608ab2f53928b0ad6f6ac0b5640038",
        "content_sha256": "1ca577448bfb7a71f1fb972521e0926f65eb2f62f122eab81e77c284cf357a5f",
        "ring_valves_sha256": "bcca05120c030a55b9dd11ca004c35652d4765cefcdecda5484b44659d9b0f5b",
        "manifest_sha256": "2d118c0d3e59177f2ccbda7ae27d060746b3edef375bccbfe647a3150dc95940",
    },
    "main-root11": {
        "identity": "9196c612866e68c3d1c5a7ec568c4912877d9877059c723ea12ca9f1071c2f15",
        "content_sha256": "c94433937e4db65270e266d18b885fe6900b2a48a2a7f683bd6bfcd45ed1246c",
        "ring_valves_sha256": "bcca05120c030a55b9dd11ca004c35652d4765cefcdecda5484b44659d9b0f5b",
        "manifest_sha256": "4995537f6c042e6b3343ae99cdcc372913779790c99d108ea7027cc48f12010f",
    },
    # the default: the fixed hand mesh on the trunk-clearance base
    "main-root12": {
        "identity": "1fad456d9a9088c5ee184c45aa397e645b1fc1f2ba0b29642bef44bb1602378c",
        "content_sha256": "040832c02cd1e27ccc062b890473c2e753f1a2850e8790d6614aa12adb975cd2",
        "ring_valves_sha256": "18bbb860f635ff4af960382315e71fc2df50fc6ae073f39a63515f308d7680ad",
        "manifest_sha256": "9ceb7dce52ac2af612ca7bd3e7ac4150fcc531b152c90ef6f7fa656446887fb4",
    },
}


def _root6_definition_check(data, record):
    """Root continuity: its own recorded case and re-indexed AV definition."""
    import numpy as np

    continuity = record.get("root_continuity") or {}
    expected = continuity.get("aortic_definition_fingerprint")
    if not expected or not continuity.get("case_sha256"):
        raise ValueError("main-root6 manifest lacks its root-continuity identity")
    if (
        record.get("files_sha256", {}).get("prepared/mechanics/case.npz")
        != continuity["case_sha256"]
    ):
        raise ValueError("main-root6 mechanics case differs from its recorded preparation")
    definition = Path(data) / "prepared/valves/aortic.npz"
    if not definition.is_file():
        raise ValueError("main-root6 model requires prepared aortic.npz")
    with np.load(definition, allow_pickle=False) as saved:
        metadata = json.loads(str(saved["metadata"]))
    if metadata.get("fingerprint") != expected:
        raise ValueError("main-root6 aortic definition differs from its recorded preparation")
    return metadata


def resolve_model_options(data, record, options):
    """Resolve portable tokens and reject stale/unprepared anatomy.

    Accepts the base anatomy and its root-continuity versions (same fixed rounded inputs; their own
    recorded case and re-indexed AV definition).
    """
    from cardioforger.core.main_preparation import strip_shape_variant

    anatomy = None if record is None else strip_shape_variant(str(record.get("anatomy")))
    if anatomy in (
        ROOT6_ANATOMY,
        ROOT7_ANATOMY,
        ROOT6_LABELS_ANATOMY,
        ROOT7_LABELS_ANATOMY,
        ROOT8_ANATOMY,
        ROOT9_ANATOMY,
        ROOT10_ANATOMY,
        ROOT11_ANATOMY,
        ROOT12_ANATOMY,
    ):
        if record.get("aortic_root_design") != ROOT_DESIGN:
            raise ValueError("main-root6 must carry the accepted main-root5 root design recipe")
        metadata = _root6_definition_check(data, record)
        options = dict(options)
        # The meshed root wall carries the shell: wall registration unless explicitly chosen.
        options.setdefault("shell-aortic-root-registration", "wall")
        right = Path(data) / "prepared/right-valves"
        if (right / "right-valves.json").is_file():
            options.setdefault("shell-right-valves", str(right))
        return _resolve_rounded_inputs(data, metadata, options)
    if record is None or record.get("anatomy") != ANATOMY:
        raise ValueError(
            "Default model requires prepared main-root5 unified IAS/root anatomy; "
            "prepare a fresh output or select an explicit historical profile"
        )
    if record.get("files_sha256", {}).get("prepared/mechanics/case.npz") != CASE_SHA256:
        raise ValueError("Default model requires the recorded accepted main-root5 mechanics case")
    if record.get("aortic_root_design") != ROOT_DESIGN:
        raise ValueError("Default model requires the accepted main-root5 root design recipe")
    import numpy as np

    definition = Path(data) / "prepared/valves/aortic.npz"
    if not definition.is_file():
        raise ValueError("Default main-root5 model requires prepared aortic.npz")
    with np.load(definition, allow_pickle=False) as saved:
        metadata = json.loads(str(saved["metadata"]))
    if (
        metadata.get("fingerprint")
        != "c6a11c35028fa2ccd20395f842fcccf5c60b4d4b1fb33491c7c56870d7e5e1eb"
    ):
        raise ValueError(
            "Default rounded model differs from accepted main-root5 prepared definition"
        )
    return _resolve_rounded_inputs(data, metadata, options)


def _resolve_rounded_inputs(data, metadata, options):
    registration = (
        metadata.get("provenance", {}).get("aortic_root", {}).get("shell_registration", {})
    )
    if registration.get("template_roll_deg") != 129.55748132074328:
        raise ValueError("Default rounded model requires recorded main-root5 positive roll")
    local = Path(data) / INPUTS
    paths = accepted_inputs()
    for name in ("mechanical-geometry.npz", "placement.json"):
        if (local / name).is_file():
            paths[name] = local / name
        path = paths[name]
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != HASHES[name]:
            raise ValueError(f"Missing or changed accepted rounded main-model input: {path}")
    tokens = {
        "@main-model/geometry": paths["mechanical-geometry.npz"],
        "@main-model/placement": paths["placement.json"],
    }
    return {
        key: str(tokens[value]) if isinstance(value, str) and value in tokens else value
        for key, value in options.items()
    }


def stage_model_inputs(output):
    """Copy accepted geometry inputs without regenerating physical arrays."""
    paths = accepted_inputs()
    verify_inputs(paths)
    destination = Path(output) / INPUTS
    destination.mkdir(parents=True, exist_ok=False)
    for name in ("mechanical-geometry.npz", "placement.json"):
        shutil.copyfile(paths[name], destination / name)
    record = {
        "schema": 1,
        "model": MODEL,
        "inputs_sha256": HASHES,
        "native_root_recipe": "RootDesign defaults with frozen native-root-envelope.npz",
        "limits": "Experimental main model; recorded MV/flow/periodicity limits remain.",
    }
    (destination / "model.json").write_text(json.dumps(record, indent=2) + "\n")
    return record
