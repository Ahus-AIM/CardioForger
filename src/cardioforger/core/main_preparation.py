"""Rebuild the main anatomy and conduction together using the existing preparation APIs."""

import ast
import json
import re
from pathlib import Path
from uuid import uuid4

from cardioforger.core.hashing import file_sha256

MODEL = "thin-ias-v6+conduction-av-v1"
MANIFEST = "main-prepared.json"
PACKAGE = Path(__file__).resolve().parents[1]
CONFIGS = PACKAGE / "electrical/configs"
CONFIG_NAMES = ("conduction_system_v1.json", "av_node_v1.json", "conduction_properties_v1.json")


SOURCE_TREE = PACKAGE.parents[1]


def portable_path(path):
    """Provenance path for a manifest: relative to the source tree when inside it (a clone's
    ``data/...``, also when ``data/X`` is a symlink to another disk), else absolute. Identity never
    depends on it (``core.data_identity``)."""
    raw = Path(path).absolute()
    for candidate in (raw, raw.resolve()):
        if candidate.is_relative_to(SOURCE_TREE):
            return candidate.relative_to(SOURCE_TREE).as_posix()
    return str(raw.resolve())


def _files_sha256(root):
    """Hash each hard-linked payload once, retaining every relative file identity."""
    files = [path for name in ("source", "prepared") for path in (root / name).rglob("*")]
    if (root / "septum-remodel.json").is_file():
        files.append(root / "septum-remodel.json")
    hashes, linked = {}, {}
    for path in sorted(files):
        if not path.is_file():
            continue
        stat = path.stat()
        identity = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        if identity not in linked:
            linked[identity] = file_sha256(path)
        hashes[path.relative_to(root).as_posix()] = linked[identity]
    return hashes


def _preparation_hashes():
    """Track local Python dependencies of the preparation, including lazy imports."""
    pending = [Path(__file__).resolve()]
    found = {}
    prefix = "cardioforger"
    while pending:
        path = pending.pop()
        name = path.relative_to(PACKAGE).as_posix()
        if name in found:
            continue
        found[name] = file_sha256(path)
        for node in ast.walk(ast.parse(path.read_text())):
            modules = []
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                modules = [node.module, *(node.module + "." + alias.name for alias in node.names)]
            for module in modules:
                if module == prefix or module.startswith(prefix + "."):
                    target = PACKAGE.joinpath(*module.split(".")[1:])
                    candidates = (target.with_suffix(".py"), target / "__init__.py")
                    pending.extend(candidate for candidate in candidates if candidate.is_file())
    return dict(sorted(found.items()))


def strip_shape_variant(text):
    """The anatomy or model of a variant's base (``core.shape_variant``); others are unchanged."""
    return re.sub(r"\+shape-variant-v1-[0-9a-f]{12}$", "", text)


def read_main_manifest(data):
    """Read the launch contract without rehashing large prepared arrays.

    Explicit preparation/reuse verifies all payload hashes. A launch checks the
    completed contract and selected directories; checkpoint loaders retain their
    own geometry and configuration identity checks.
    """
    data = Path(data).resolve()
    record = json.loads((data / MANIFEST).read_text())
    # prepare-aortic-root (opt-in) writes the same launch contract for its remodeled anatomy.
    models = {
        (MODEL, "thin-ias-v6"),
        (MODEL + "+aortic-root-v1", "thin-ias-v6+aortic-root-v1"),
        (MODEL + "+aortic-root-v1+rounded-av-v1", "thin-ias-v6+aortic-root-v1"),
        (
            MODEL + "+aortic-root-v1+rounded-av-v1+root-continuity-v1",
            "thin-ias-v6+aortic-root-v1+root-continuity-v1",
        ),
        (
            MODEL + "+aortic-root-v1+rounded-av-v1+root-continuity-v1+pulmonary-annulus-v1",
            "thin-ias-v6+aortic-root-v1+root-continuity-v1+pulmonary-annulus-v1",
        ),
        (
            MODEL
            + "+aortic-root-v1+rounded-av-v1+root-continuity-v1+pulmonary-annulus-v1"
            + "+gv1-pulmonary-trunk-v1",
            "thin-ias-v6+aortic-root-v1+root-continuity-v1+pulmonary-annulus-v1"
            + "+gv1-pulmonary-trunk-v1",
        ),
    }
    suffix = "+tissue-labels-v1"
    experimental_suffix = "+trunk-ra-clearance-experimental-v1"
    experimental = str(record.get("anatomy", "")).endswith(experimental_suffix)
    if experimental != str(record.get("model", "")).endswith(experimental_suffix):
        raise ValueError("Experimental trunk clearance model and anatomy identities must match")
    if (
        experimental
        and record.get("experimental_trunk_ra_clearance", {}).get("status") != "unqualified"
    ):
        raise ValueError("Experimental trunk clearance data must declare its unqualified status")
    pair = tuple(
        strip_shape_variant(str(record.get(key)))
        .removesuffix(experimental_suffix)
        .removesuffix("+hand-mesh-v1")
        .removesuffix("+ep-canonical-v1")
        .removesuffix("+fibre-q32-v1")
        .removesuffix("+la-apposition-v1")
        .removesuffix(suffix)
        for key in ("model", "anatomy")
    )
    if record.get("schema") != 1 or record.get("status") != "complete" or pair not in models:
        raise ValueError("Unsupported or incomplete main preparation manifest")
    for key in ("electrical", "ecg"):
        value = record.get(key)
        if not isinstance(value, str):
            raise ValueError(f"Main preparation requires a relative {key} directory")
        path = Path(value)
        if path.is_absolute() or not path.parts or ".." in path.parts:
            raise ValueError(f"Main preparation requires a relative {key} directory")
        selected = (data / path).resolve()
        if not selected.is_relative_to(data) or not selected.is_dir():
            raise ValueError(f"Missing or external main preparation {key} directory: {value}")
    return record


def _source_contract(data):
    if (data / "septum-remodel.json").exists() or (data / MANIFEST).exists():
        raise ValueError(
            "Main preparation starts from upstream bootstrap data, not remodelled data"
        )
    for name in (
        "source/JPhys/geoFiles/EP.vtu",
        "source/JPhys/geoFiles/heart.mat",
        "source/JPhys/geoFiles/heart.mass.mat",
        "source/JPhys/geoFiles/heart.vec",
        "prepared/mechanics/case.npz",
        "prepared/mapping/mapping.npz",
        "prepared/mapping/mapping.json",
        "prepared/electrical/manifest.json",
        "prepared/coarse-flow.npz",
    ):
        if not (data / name).is_file():
            raise ValueError(f"Main preparation needs complete bootstrap data; missing {name}")
    for name in ("source/cell-fixtures", "prepared/valves"):
        if not (data / name).is_dir() or not any((data / name).iterdir()):
            raise ValueError(f"Main preparation needs complete bootstrap data; missing {name}")


def prepare_thin_ias_data(data, output, *, workers=4):
    """Prepare thin IAS, His-Purkinje, AV node, cable properties and matched ECG.

    Existing source data and explicit reference preparation APIs stay unchanged.
    A failed attempt remains in its unique staging directory for diagnosis; only
    a complete, hashed model is renamed to the requested output directory.
    """
    from cardioforger.core.septum import DEFAULTS, prepare_septum_data
    from cardioforger.ecg.prepare import prepare_real
    from cardioforger.electrical.av_node_prepare import prepare_av_node
    from cardioforger.electrical.conduction import prepare_conduction
    from cardioforger.electrical.conduction_parameters import (
        prepare_conduction_parameters,
    )

    if type(workers) is not int or workers < 1:
        raise ValueError("Preparation workers must be a positive integer")
    data, output = Path(data).resolve(), Path(output).resolve()
    if data == output or output.is_relative_to(data):
        raise ValueError("Main output must be separate from its bootstrap source")
    _source_contract(data)
    identity = {
        "source_files_sha256": _files_sha256(data),
        "preparation_sha256": _preparation_hashes(),
        "configs_sha256": {name: file_sha256(CONFIGS / name) for name in CONFIG_NAMES},
        "septum_options": dict(DEFAULTS),
    }
    if output.exists():
        if not (output / MANIFEST).is_file():
            raise FileExistsError(f"Refusing to overwrite unrecognized main data: {output}")
        record = read_main_manifest(output)
        if any(record.get(key) != value for key, value in identity.items()):
            raise ValueError(
                "Main preparation source or recipe changed; use a fresh output directory"
            )
        if record.get("files_sha256") != _files_sha256(output):
            raise ValueError("Main prepared files changed; use a fresh output directory")
        return record

    output.parent.mkdir(parents=True, exist_ok=True)
    stage = output.with_name(f".{output.name}.preparing-{uuid4().hex}")
    print(f"Preparing the unified model in {stage}", flush=True)
    prepare_septum_data(data, stage, options=identity["septum_options"], workers=workers)
    prepared = stage / "prepared"
    case = prepared / "mechanics/case.npz"
    conduction, av, electrical = (
        prepared / name for name in ("electrical-conduction", "electrical-av", "electrical-main")
    )
    print("Preparing His-Purkinje conduction on the remodelled anatomy", flush=True)
    prepare_conduction(prepared / "electrical", case, CONFIGS / CONFIG_NAMES[0], conduction)
    prepare_av_node(conduction, case, CONFIGS / CONFIG_NAMES[1], av)
    prepare_conduction_parameters(
        av, CONFIGS / CONFIG_NAMES[0], CONFIGS / CONFIG_NAMES[2], electrical
    )
    print("Preparing ECG weights for the remodelled electrical mesh", flush=True)
    prepare_real(electrical, prepared / "feedback", prepared / "ecg-main")
    if identity["source_files_sha256"] != _files_sha256(data):
        raise RuntimeError("Bootstrap source changed during main preparation; output withheld")
    if identity["preparation_sha256"] != _preparation_hashes() or identity["configs_sha256"] != {
        name: file_sha256(CONFIGS / name) for name in CONFIG_NAMES
    }:
        raise RuntimeError("Preparation recipe changed while running; output withheld")
    record = {
        "schema": 1,
        "status": "complete",
        "model": MODEL,
        "anatomy": "thin-ias-v6",
        "electrical": "prepared/electrical-main",
        "ecg": "prepared/ecg-main",
        "source_data": portable_path(data),
        "preparation_staging_directory": portable_path(stage),
        "workers": workers,
        **identity,
        "files_sha256": _files_sha256(stage),
        "limits": "Prepared anatomy and conduction template; numerical/full-heart qualification "
        "is separate. AV parameters and homogeneous-conductor ECG electrodes are illustrative, "
        "not fitted patient anatomy or clinical calibration. No solver policy or gate is changed.",
    }
    temporary = stage / (MANIFEST + ".tmp")
    temporary.write_text(json.dumps(record, indent=2) + "\n")
    temporary.replace(stage / MANIFEST)
    # All component reports keep the actual staging paths used during preparation.
    # The relative launch contract remains valid after publication or relocation.
    read_main_manifest(stage)
    if output.exists():
        raise FileExistsError(f"Main output appeared during preparation: {output}")
    stage.rename(output)
    return record


def prepare_main_data(data, output, *, workers=4):
    """Prepare unified IAS/root/rounded AV (thin IAS, native root, rounded AV).

    The fixed envelope is part of the native root recipe. Rounded material arrays
    are staged unchanged, not regenerated from a new shape or guessed annular fit.
    """
    from cardioforger.core import main_model
    from cardioforger.core.aortic_root import RootDesign
    from cardioforger.core.aortic_root_prepare import prepare_aortic_root_data

    data, output = Path(data).resolve(), Path(output).resolve()
    if output.exists():
        record = read_main_manifest(output)
        main_model.resolve_model_options(output, record, {})
        return record
    paths = main_model.accepted_inputs()
    main_model.verify_inputs(paths)
    intermediate = output.with_name(f".{output.name}.unified-{uuid4().hex}")
    root_stage = output.with_name(f".{output.name}.rounded-{uuid4().hex}")
    prepare_thin_ias_data(data, intermediate, workers=workers)
    prepare_aortic_root_data(
        intermediate,
        root_stage,
        design=RootDesign(**main_model.ROOT_DESIGN),
        workers=workers,
        shell=paths["native-root-envelope.npz"],
    )
    record = read_main_manifest(root_stage)
    main_model.resolve_model_options(root_stage, record, {})
    inputs = main_model.stage_model_inputs(root_stage)
    record.update(
        model=main_model.MODEL,
        main_model_inputs=inputs,
        intermediate_unified_data=portable_path(intermediate),
        files_sha256=_files_sha256(root_stage),
    )
    (root_stage / MANIFEST).write_text(json.dumps(record, indent=2) + "\n")
    read_main_manifest(root_stage)
    if output.exists():
        raise FileExistsError(f"Main output appeared during preparation: {output}")
    root_stage.rename(output)
    return record
