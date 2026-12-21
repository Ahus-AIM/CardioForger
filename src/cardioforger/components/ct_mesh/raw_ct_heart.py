"""Run the frozen raw-CT heart reconstruction recipe with resumable stage receipts."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path
from types import MappingProxyType

from cardioforger.core.artifacts import data_root, source_root
from cardioforger.core.hashing import file_sha256

STAGES = ("frontend", "geometry", "assembly", "qualification")
PRESET = Path(__file__).with_name("configs") / "raw-ct-heart-v1.json"
PUBLISHED_NUDF_PRESET = PRESET.with_name("raw-ct-heart-published-nudf-v1.json")
TEMPLATE250_PRESET = PRESET.with_name("raw-ct-heart-template250-v1.json")
REVIEW_PROTOCOL = PRESET.with_name("raw-ct-independent-review-v1.json")


class StageRefusal(ValueError):
    """A named, recorded stage refusal that preserves the attempt directory."""

    def __init__(self, code: str, detail: str):
        self.code = code
        self.detail = detail
        super().__init__(f"{code}: {detail}")


@dataclass(frozen=True)
class StageInput:
    ct: Path
    metadata: Path | None
    assets: Mapping[str, Path]
    config: Mapping
    upstream: Mapping[str, Mapping[str, Path]]
    device: str


def add_arguments(parser):
    parser.allow_abbrev = False
    parser.add_argument("ct", type=Path, help="raw CT intensity volume (.nii or .nii.gz)")
    parser.add_argument("output", type=Path, help="local run directory")
    parser.add_argument("--metadata", type=Path, help="optional raw CT acquisition metadata JSON")
    parser.add_argument("--resume", action="store_true", help="resume the same frozen run")
    parser.add_argument("--device", default="cuda:0", help="runtime device, pinned at run creation")
    parser.add_argument(
        "--recipe",
        choices=("stock", "published-nudf", "template250"),
        default="stock",
        help="select an optional research recipe (published LAA candidate; case 250 template "
        "fit); resume with the same recipe",
    )
    parser.add_argument(
        "--through",
        choices=STAGES,
        default=STAGES[-1],
        help="stop after this stage for development; full qualification by default",
    )


def _read_json(path):
    with path.open() as stream:
        return json.load(stream)


def _write_json(path, document):
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(document, sort_keys=True, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def _utc_now():
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def _config_identity(config):
    encoded = json.dumps(config, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def _file_identity(path):
    return {"bytes": path.stat().st_size, "sha256": file_sha256(path)}


def _update_tree_digest(digest, root):
    for path in sorted(root.rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc":
            digest.update(f"{root.name}/{path.relative_to(root)}\0{file_sha256(path)}\n".encode())


def _tree_digest(root):
    digest = hashlib.sha256()
    _update_tree_digest(digest, root)
    return digest.hexdigest()


def _source_identity():
    build = source_root()
    if not (build / ".git").exists():
        raise StageRefusal("UnpinnedSource", "Run from a clean, pinned Git checkout.")
    git = ["git", "-C", str(build)]

    def read_git(*args):
        return subprocess.run([*git, *args], check=True, capture_output=True, text=True).stdout

    scope = ("src", "scripts", "bootstrap", "pyproject.toml", "uv.lock")
    commit = read_git("rev-parse", "HEAD").strip()
    if read_git("status", "--porcelain=v1", "--", *scope):
        raise StageRefusal("UnpinnedSource", "Commit the runtime source and protocol files.")

    roots = ("src", "scripts", "bootstrap")
    tracked = set(read_git("ls-files", "-z", "--", *roots).rstrip("\0").split("\0"))
    files = {}
    for root in roots:
        for path in sorted((build / root).rglob("*")):
            relative = path.relative_to(build)
            if ".ruff_cache" in relative.parts:
                continue
            if path.parent.name == "__pycache__" and path.suffix == ".pyc":
                continue
            if not path.is_symlink() and path.is_dir():
                continue
            name = relative.as_posix()
            if name not in tracked or not path.is_file() or path.is_symlink():
                raise StageRefusal("UnknownRuntimeSource", f"Unexpected runtime entry: {name}")
            files[name] = file_sha256(path)
    if files.keys() != tracked:
        raise StageRefusal(
            "UnpinnedSource",
            "The tracked runtime file list differs from the checkout. Use a full checkout "
            f"including bootstrap. First missing path: {min(tracked - files.keys())}",
        )

    return {
        "package_sha256": _config_identity(files),
        "source_files_sha256": files,
        "dependency_lock_sha256": file_sha256(build / "uv.lock"),
        "project_metadata_sha256": file_sha256(build / "pyproject.toml"),
        "git_commit_at_start": commit,
    }


def _runtime_identity(stage):
    # Fingerprint only the packages and tools used by the selected CT stage.
    packages = ["numpy", "scipy", "torch", "nibabel"]
    if stage != "frontend":
        packages += ["mmgpy", "pymeshlab", "tetgen", "pyvista", "vtk", "cupy-cuda12x"]
    result = {"python": sys.version.split()[0], "distributions": {}, "native_tools": {}}
    for name in packages:
        try:
            installed = distribution(name)
        except PackageNotFoundError:
            result["distributions"][name] = None
            continue
        receipt = installed.read_text("RECORD")
        result["distributions"][name] = {
            "version": installed.version,
            "wheel_record_sha256": hashlib.sha256(receipt.encode()).hexdigest()
            if receipt
            else None,
        }
        if name in {"tetgen", "pymeshlab"}:
            for file in installed.files or ():
                if len(file.parts) == 2 and file.parts[0] == name and file.name.endswith(".so"):
                    binary = Path(installed.locate_file(file))
                    if binary.is_file():
                        result["native_tools"][str(file)] = _file_identity(binary)
    if stage in {"geometry", "assembly"}:
        from .joint_remesh import mmg3d_executable, mmgs_executable

        for name, lookup in (("mmg3d", mmg3d_executable), ("mmgs", mmgs_executable)):
            try:
                binary = lookup()
            except RuntimeError:
                binary = None
            result["native_tools"][name] = (
                _file_identity(Path(binary)) if binary and Path(binary).is_file() else None
            )
    return result


def _same_source(left, right):
    names = (
        "package_sha256",
        "source_files_sha256",
        "dependency_lock_sha256",
        "project_metadata_sha256",
        "git_commit_at_start",
    )
    return all(left.get(key) == right.get(key) for key in names)


def _ct_suffix(path):
    if path.name.lower().endswith(".nii.gz"):
        return ".nii.gz"
    if path.suffix.lower() == ".nii":
        return ".nii"
    raise StageRefusal("UnsupportedCTFormat", "Expected a raw NIfTI CT volume (.nii or .nii.gz).")


def _verify_user_input(path, expected, role):
    if not path.is_file():
        raise StageRefusal("MissingRunInput", f"The supplied {role} file is missing.")
    if _file_identity(path) != expected:
        raise StageRefusal("RunInputChanged", f"The {role} differs from the immutable run input.")


def _snapshot_input(source, destination, role):
    if not source.is_file() or not source.stat().st_size:
        raise StageRefusal("MissingRunInput", f"The {role} file is missing or empty.")
    identity = _file_identity(source)
    if destination.exists():
        _verify_user_input(destination, identity, role)
    else:
        pending = destination.with_name(destination.name + ".pending")
        shutil.copyfile(source, pending)
        _verify_user_input(pending, identity, role)
        pending.chmod(0o444)
        pending.replace(destination)
    return {"path": destination.name, **identity}


def _review_protocol_spec(preset):
    expected = preset["stages"]["qualification"].get("config", {}).get("review_protocol_sha256")
    try:
        identity = _file_identity(REVIEW_PROTOCOL)
        document = _read_json(REVIEW_PROTOCOL)
    except (OSError, ValueError) as error:
        raise StageRefusal(
            "ReviewProtocolUnavailable", "The frozen review protocol is unreadable."
        ) from error
    if expected != identity["sha256"] or not document.get("id"):
        raise StageRefusal(
            "FrozenReviewProtocolChanged", "The recipe's review protocol does not match."
        )
    return {"id": document["id"], "path": "review-protocol.json", **identity}


def _init_run(args, output, preset, source, *, recipe_path=None):
    recipe_path = PRESET if recipe_path is None else recipe_path
    review = _review_protocol_spec(preset)
    manifest = output / "run.json"
    if manifest.exists():
        if not args.resume:
            raise StageRefusal("RunAlreadyExists", "Use --resume for this existing run.")
        current = _read_json(manifest)
        if (
            not (output / "recipe.json").is_file()
            or file_sha256(output / "recipe.json") != current["preset_sha256"]
        ):
            raise StageRefusal("FrozenRecipeChanged", "The local frozen recipe receipt changed.")
        if current["preset_sha256"] != file_sha256(recipe_path) or not _same_source(
            current["source"], source
        ):
            raise StageRefusal("FrozenRecipeChanged", "Use the original source and frozen preset.")
        review_path = output / review["path"]
        if (
            current.get("review_protocol") != review
            or not review_path.is_file()
            or _file_identity(review_path) != {key: review[key] for key in ("sha256", "bytes")}
        ):
            raise StageRefusal("FrozenReviewProtocolChanged", "The saved review protocol changed.")
        if args.device != current["device"]:
            raise StageRefusal("RunDeviceChanged", "Resume with the device used to create the run.")
        if (args.metadata is None) != (current["inputs"]["metadata"] is None):
            raise StageRefusal(
                "RunInputChanged", "Metadata presence differs from the original run."
            )
        for key, supplied in (("ct", args.ct), ("metadata", args.metadata)):
            if supplied is not None:
                entry = current["inputs"][key]
                expected = {k: entry[k] for k in ("bytes", "sha256")}
                _verify_user_input(supplied, expected, key)
                _verify_user_input(output / "inputs" / entry["path"], expected, key)
        return current
    if args.resume:
        raise StageRefusal("MissingRunReceipt", "Start the run without --resume.")
    if any(
        path.name not in {".run.lock", "inputs", "recipe.json", "run.pending", review["path"]}
        for path in output.iterdir()
    ):
        raise StageRefusal("OutputDirectoryNotEmpty", "Choose a new run directory.")
    snapshots = output / "inputs"
    snapshots.mkdir(exist_ok=True)
    if args.metadata is not None:
        try:
            metadata = _read_json(args.metadata)
        except (OSError, ValueError) as error:
            raise StageRefusal(
                "InvalidCTMetadata", "Metadata must be a readable JSON object."
            ) from error
        if not isinstance(metadata, dict):
            raise StageRefusal("InvalidCTMetadata", "Expected a JSON object.")
    inputs = {
        "ct": _snapshot_input(args.ct, snapshots / ("ct" + _ct_suffix(args.ct)), "CT"),
        "metadata": None,
    }
    if args.metadata is not None:
        inputs["metadata"] = _snapshot_input(args.metadata, snapshots / "metadata.json", "metadata")
    recipe = _snapshot_input(recipe_path, output / "recipe.json", "frozen recipe")
    protocol_snapshot = _snapshot_input(REVIEW_PROTOCOL, output / review["path"], "review protocol")
    if protocol_snapshot["sha256"] != review["sha256"]:
        raise StageRefusal(
            "FrozenReviewProtocolChanged", "The review protocol changed during staging."
        )
    created = _utc_now()
    current = {
        "schema": "raw-ct-heart-run-v1",
        "created_at_utc": created,
        "updated_at_utc": created,
        "preset_version": preset["version"],
        "preset_sha256": recipe["sha256"],
        "review_protocol": review,
        "source": source,
        "device": args.device,
        "inputs": inputs,
        "stages": {},
        "status": "running",
    }
    _write_json(manifest, current)
    return current


def _stage_assets(preset, stage):
    result = {}
    for name in preset["stages"][stage].get("assets", []):
        spec = preset["assets"].get(name)
        if spec is None:
            raise StageRefusal("FrozenAssetMissing", f"The preset has no frozen {name} asset.")
        path = Path(spec["path"])
        if not path.is_absolute():
            path = data_root() / path
        path = path.resolve()
        if "files" in spec or "trees" in spec:
            if not path.is_dir() or not (spec.get("files") or spec.get("trees")):
                raise StageRefusal(
                    "FrozenAssetMissing", f"Missing verified directory asset {name}."
                )
            for relative, digest in spec.get("files", {}).items():
                member = path / relative
                if Path(relative).is_absolute() or ".." in Path(relative).parts:
                    raise StageRefusal("InvalidFrozenAsset", f"Unsafe manifest member for {name}.")
                if not member.is_file() or file_sha256(member) != digest:
                    raise StageRefusal("FrozenAssetChanged", f"Incorrect frozen member in {name}.")
            for relative, digest in spec.get("trees", {}).items():
                if Path(relative).is_absolute() or ".." in Path(relative).parts:
                    raise StageRefusal("InvalidFrozenAsset", f"Unsafe manifest subtree for {name}.")
                subtree = path / relative
                if not subtree.is_dir() or _tree_digest(subtree) != digest:
                    raise StageRefusal("FrozenAssetChanged", f"Incorrect frozen subtree in {name}.")
        elif not path.is_file() or file_sha256(path) != spec["sha256"]:
            raise StageRefusal("FrozenAssetChanged", f"Missing or incorrect frozen asset {name}.")
        result[name] = path
    return result


def _enable_stage_runtime(assets):
    overlay = assets.get("joint_remesh_runtime")
    if overlay is None:
        return
    site = str(overlay)
    source = str(Path(__file__).resolve().parents[3])
    if site in sys.path:
        sys.path.remove(site)
    sys.path.insert(1, site)
    existing = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p and p != site]
    os.environ["PYTHONPATH"] = os.pathsep.join(dict.fromkeys([source, site, *existing]))
    os.environ["CARDIAC_MMG_BIN"] = str(overlay / "mmgpy" / "bin")
    os.environ["CARDIAC_RAW_CT_RUNTIME_SITE"] = site
    for pkg in ("mmgpy", "pymeshlab"):
        module = sys.modules.get(pkg)
        if module and not Path(module.__file__).resolve().is_relative_to(overlay):
            raise StageRefusal(
                "StageRuntimeChanged", f"{pkg} was loaded outside the frozen runtime."
            )


def _artifacts(paths, attempt):
    if not isinstance(paths, Mapping) or not paths:
        raise StageRefusal("MissingStageArtifacts", "An accepted stage must expose named files.")
    result = {}
    for name, location in sorted(paths.items()):
        path = Path(location).resolve()
        if not path.is_relative_to(attempt) or not path.is_file():
            raise StageRefusal(
                "InvalidStageArtifact", f"Artifact {name} is not a file inside this attempt."
            )
        result[name] = {"path": str(path.relative_to(attempt)), **_file_identity(path)}
    return result


def _read_accepted(output, stage, record):
    attempt = output / stage / record["attempt"]
    files = {key: attempt / info["path"] for key, info in record["artifacts"].items()}
    try:
        actual = _artifacts(files, attempt)
    except StageRefusal as error:
        raise StageRefusal("StageArtifactsChanged", f"Accepted {stage} outputs changed.") from error
    if actual != record["artifacts"]:
        raise StageRefusal("StageArtifactsChanged", f"Accepted {stage} outputs changed.")
    return files


def _stage_entrypoint(stage):
    module = f"{__package__}.raw_ct_{stage}"
    try:
        stage_module = importlib.import_module(module)
        run = getattr(stage_module, "run", None)
        if not callable(run):
            raise StageRefusal("StageUnavailable", f"The frozen {stage} stage has no entrypoint.")
        return run
    except ModuleNotFoundError as error:
        if error.name != module:
            raise StageRefusal(
                "StageDependencyMissing", f"Missing dependency {error.name} for {stage}."
            ) from error
        raise StageRefusal(
            "StageUnavailable", f"The frozen {stage} stage is unavailable."
        ) from error


def _run_stage(stage, preset, output, current, upstream):
    attempts = output / stage
    attempts.mkdir(exist_ok=True)
    attempt = attempts / f"attempt-{1 + len(list(attempts.glob('attempt-*'))):04d}"
    attempt.mkdir()
    config = preset["stages"][stage].get("config", {})
    started = _utc_now()
    record = {
        "attempt": attempt.name,
        "status": "running",
        "started_at_utc": started,
        "config_sha256": _config_identity(config),
    }
    current["stages"][stage] = record
    current["status"] = "running"
    current["updated_at_utc"] = started
    receipt = output / "run.json"
    _write_json(receipt, current)
    try:
        assets = _stage_assets(preset, stage)
        _enable_stage_runtime(assets)
        run = _stage_entrypoint(stage)
        record["runtime"] = _runtime_identity(stage)
        ct = output / "inputs" / current["inputs"]["ct"]["path"]
        metadata = (
            output / "inputs" / current["inputs"]["metadata"]["path"]
            if current["inputs"]["metadata"]
            else None
        )
        state = StageInput(
            ct,
            metadata,
            MappingProxyType(assets),
            MappingProxyType(config),
            MappingProxyType({key: MappingProxyType(value) for key, value in upstream.items()}),
            current["device"],
        )
        paths = run(state, attempt)
        if not _same_source(current["source"], _source_identity()):
            raise StageRefusal("FrozenRecipeChanged", "Source changed during the stage.")
        if _runtime_identity(stage) != record["runtime"]:
            raise StageRefusal(
                "StageRuntimeChanged", f"The {stage} runtime changed during execution."
            )
        _stage_assets(preset, stage)
        record["assets"] = sorted(assets)
        for role, path in (("ct", ct), ("metadata", metadata)):
            if path is not None:
                entry = current["inputs"][role]
                _verify_user_input(path, {k: entry[k] for k in ("bytes", "sha256")}, role)
        for name in upstream:
            _read_accepted(output, name, current["stages"][name])
        record["artifacts"] = _artifacts(paths, attempt)
        record["status"] = "accepted"
    except StageRefusal as error:
        record.update(status="refused", code=error.code, detail=error.detail)
        current["status"] = "refused"
        raise
    except SystemExit as error:
        record.update(status="failed", code="StageExited", exit_status=error.code)
        current["status"] = "failed"
        raise StageRefusal(
            "StageExited", f"The {stage} implementation exited without a result."
        ) from error
    except KeyboardInterrupt:
        record.update(status="interrupted", code="StageInterrupted")
        current["status"] = "interrupted"
        raise
    except Exception as error:
        record.update(status="failed", code="StageFailed", exception=type(error).__name__)
        current["status"] = "failed"
        raise
    finally:
        finished = _utc_now()
        record["finished_at_utc"] = finished
        current["updated_at_utc"] = finished
        _write_json(attempt / "stage.json", record)
        _write_json(receipt, current)
    return _read_accepted(output, stage, record)


def run(args):
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    recipe_path = {
        "stock": PRESET,
        "published-nudf": PUBLISHED_NUDF_PRESET,
        "template250": TEMPLATE250_PRESET,
    }[args.recipe]
    preset = _read_json(recipe_path)
    try:
        with (output / ".run.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise StageRefusal("RunLocked", "Another process is using this run.") from error
            current = _init_run(args, output, preset, _source_identity(), recipe_path=recipe_path)
            upstream = {}
            for stage in STAGES[: STAGES.index(args.through) + 1]:
                record = current["stages"].get(stage, {})
                if record.get("status") == "accepted":
                    _enable_stage_runtime(_stage_assets(preset, stage))
                    if _runtime_identity(stage) != record.get("runtime"):
                        raise StageRefusal(
                            "StageRuntimeChanged", f"The accepted {stage} runtime changed."
                        )
                    upstream[stage] = _read_accepted(output, stage, record)
                else:
                    upstream[stage] = _run_stage(stage, preset, output, current, upstream)
            status = "staged"
            if args.through == STAGES[-1]:
                report = upstream["qualification"].get("qualification")
                if report is None:
                    raise StageRefusal(
                        "MissingQualificationReceipt", "The generation report is missing."
                    )
                status = _read_json(report).get("status")
                if status not in {"qualified", "pending_review", "physically_withheld", "withheld"}:
                    raise StageRefusal(
                        "InvalidQualificationReceipt",
                        "The generation report has no recognized status.",
                    )
            if current["status"] != status and not any(
                stage in current["stages"] for stage in STAGES[STAGES.index(args.through) + 1 :]
            ):
                current["status"] = status
                current["updated_at_utc"] = _utc_now()
            _write_json(output / "run.json", current)
    except StageRefusal as error:
        print(f"ct-heart refused: {error}")
        return 2
    print(f"ct-heart {status} through {args.through}: {output / 'run.json'}")
    return 0 if status in {"staged", "qualified"} else 2


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    return run(parser.parse_args(argv))


if __name__ == "__main__":
    # Stage implementations import StageRefusal from the package. Use that same
    # module here so a named refusal is handled identically under python -m.
    from . import raw_ct_heart

    raise SystemExit(raw_ct_heart.main())
