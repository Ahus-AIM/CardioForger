"""Verify the bundled primary inputs and rebuild a relocatable full-heart case."""

import argparse
import hashlib
import json
import math
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path, PurePosixPath
from uuid import uuid4

from cardioforger.core.hashing import file_sha256 as sha256
from cardioforger.core.settings_tree import resolve_settings
from cardioforger.core.simulate_defaults import pin_reference_defaults


def array_sha256(array):
    return hashlib.sha256(array.tobytes(order="C")).hexdigest()


def _relative(name):
    path = PurePosixPath(name)
    if path.is_absolute() or not path.parts or any(p in ("..", ".") for p in path.parts):
        raise ValueError(f"Unsafe bundle path: {name}")
    return path


def verify_parts(bundle):
    bundle = Path(bundle)
    manifest = json.loads((bundle / "manifest.json").read_text())
    if manifest.get("format") != "cardiac-bootstrap-v1" or not manifest.get("parts"):
        raise ValueError("Unsupported or empty bootstrap bundle")
    for part in manifest["parts"]:
        path = bundle / _relative(part["path"])
        if (
            path.is_symlink()
            or path.stat().st_size != part["bytes"]
            or sha256(path) != part["sha256"]
        ):
            raise ValueError(f"Bundle part failed size/SHA-256 verification: {path}")
    return manifest


def unpack(bundle, destination):
    """Verify every chunk, archive and member before publishing extracted inputs."""
    bundle, destination = Path(bundle), Path(destination)
    manifest = verify_parts(bundle)
    if destination.exists():
        raise FileExistsError(f"Extraction destination exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".bundle-", dir=destination.parent) as temporary:
        stage = Path(temporary)
        archive = stage / "inputs.tar.xz"
        digest = hashlib.sha256()
        with archive.open("wb") as output:
            for part in manifest["parts"]:
                with (bundle / part["path"]).open("rb") as stream:
                    for block in iter(lambda: stream.read(8 << 20), b""):
                        output.write(block)
                        digest.update(block)
        if digest.hexdigest() != manifest["archive_sha256"]:
            raise ValueError("Joined archive SHA-256 mismatch")
        extracted = stage / "extracted"
        extracted.mkdir()
        expected = manifest["files"]
        seen = set()
        with tarfile.open(archive, "r:xz") as source:
            for member in source:
                name = str(_relative(member.name))
                if name in seen or name not in expected or not member.isfile():
                    raise ValueError(f"Unexpected, duplicate or non-regular bundle member: {name}")
                if member.size != expected[name]["bytes"]:
                    raise ValueError(f"Bundle member size mismatch: {name}")
                target = extracted / name
                target.parent.mkdir(parents=True, exist_ok=True)
                with source.extractfile(member) as stream, target.open("wb") as output:
                    shutil.copyfileobj(stream, output)
                if sha256(target) != expected[name]["sha256"]:
                    raise ValueError(f"Bundle member SHA-256 mismatch: {name}")
                seen.add(name)
        if seen != set(expected):
            raise ValueError("Bundle is missing declared members")
        extracted.rename(destination)
    return manifest


def decode_array(root, entry):
    import numpy as np

    dtype = np.dtype(entry["dtype"])
    shape = tuple(entry["shape"])
    if dtype.hasobject or dtype.kind not in "biuf" or any(n < 0 for n in shape):
        raise ValueError("Bundle arrays must have finite dimensions and numeric dtypes")
    count = math.prod(shape)
    path = Path(root) / _relative(entry["path"])
    if count * dtype.itemsize != path.stat().st_size or count * dtype.itemsize > 2 << 30:
        raise ValueError("Array shape/dtype does not match bounded payload size")
    if entry["codec"] != "byte-shuffle-v1":
        raise ValueError("Unknown lossless array codec")
    packed = np.fromfile(path, dtype=np.uint8).reshape(dtype.itemsize, count)
    array = packed.T.copy().reshape(-1).view(dtype).reshape(shape)
    if array_sha256(array) != entry["array_sha256"]:
        raise ValueError(f"Decoded array SHA-256 mismatch: {entry['path']}")
    return array


def reconstruct_sources(payload, source, manifest):
    """Restore PETSc binaries byte-for-byte and all original VTK array bits."""
    import meshio
    import numpy as np

    shutil.copytree(Path(payload) / "source", source)
    arrays = manifest["arrays"]
    points = decode_array(payload, arrays["ep_points"])
    cells = decode_array(payload, arrays["ep_cells"])
    fields = {
        name: [decode_array(payload, arrays[key])] for name, key in manifest["mesh_fields"].items()
    }
    mesh_path = source / "JPhys/geoFiles/EP.vtu"
    meshio.write(mesh_path, meshio.Mesh(points, [("tetra", cells)], cell_data=fields), binary=True)
    restored = meshio.read(mesh_path)
    checks = {"ep_points": restored.points, "ep_cells": restored.cells[0].data}
    checks.update(
        {key: restored.cell_data[name][0] for name, key in manifest["mesh_fields"].items()}
    )
    for key, array in checks.items():
        if (
            array.dtype.str != arrays[key]["dtype"]
            or list(array.shape) != arrays[key]["shape"]
            or array_sha256(array) != arrays[key]["array_sha256"]
        ):
            raise ValueError(f"VTK round trip changed array bits: {key}")
    del restored, checks, fields, points, cells
    counts = decode_array(payload, arrays["matrix_counts"])
    columns = decode_array(payload, arrays["matrix_columns"])
    for name, key in (("heart.mat", "stiffness_values"), ("heart.mass.mat", "mass_values")):
        values = decode_array(payload, arrays[key])
        path = source / "JPhys/geoFiles" / name
        with path.open("wb") as output:
            np.array([1211216, len(counts), len(counts), len(columns)], dtype=">i4").tofile(output)
            counts.astype(">i4").tofile(output)
            columns.astype(">i4").tofile(output)
            values.astype(">f8").tofile(output)
        if sha256(path) != manifest["petsc_sha256"][name]:
            raise ValueError(f"Reconstructed PETSc bytes differ: {name}")


def prepare(bundle, destination, workers=2):
    from cardioforger.core.case import prepare_case
    from cardioforger.coupling.feedback import prepare_feedback
    from cardioforger.coupling.mapping import prepare_ep_mapping
    from cardioforger.electrical.ep_prepare import prepare_electrophysiology

    destination = Path(destination).resolve()
    manifest = verify_parts(bundle)
    package = Path(__file__).resolve().parents[1]
    preparation_hashes = {
        name: sha256(package / name)
        for name in (
            "core/bootstrap.py",
            "core/case.py",
            "coupling/feedback.py",
            "coupling/mapping.py",
            "coupling/forward_mapping.py",
            "electrical/ep_prepare.py",
        )
    }
    if destination.exists():
        record_path = destination / "prepared-manifest.json"
        if not record_path.exists():
            raise FileExistsError(
                f"Refusing to overwrite unrecognized data directory: {destination}"
            )
        record = json.loads(record_path.read_text())
        if record["bundle_sha256"] != sha256(Path(bundle) / "manifest.json"):
            raise ValueError("Data belongs to a different bundle; choose a fresh --data-dir")
        if record["preparation_sha256"] != preparation_hashes:
            raise ValueError("Preparation code changed; choose a fresh --data-dir to regenerate")
        for name, digest in record["files_sha256"].items():
            if sha256(destination / name) != digest:
                raise ValueError(f"Prepared input changed: {name}; choose a fresh --data-dir")
        print(f"Verified existing prepared inputs: {destination}", flush=True)
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".prepare-", dir=destination.parent) as temporary:
        stage = Path(temporary)
        payload, source = stage / "payload", stage / "source"
        unpack(bundle, payload)
        print("Reconstructing lossless source inputs", flush=True)
        reconstruct_sources(payload, source, manifest)
        result = stage / "result"
        result.mkdir()
        shutil.move(str(source), result / "source")
        source = result / "source/JPhys"
        prepared = result / "prepared"
        prepared.mkdir()
        settings = source / "settings/ultrasound_IV.xml"
        print("Preparing mechanics and native electrical operators", flush=True)
        prepare_case(settings, prepared / "mechanics")
        prepare_electrophysiology(source, result / "source/cell-fixtures", prepared / "electrical")
        print("Preparing original FULL-feedback arrays", flush=True)
        prepare_feedback(
            source / "geoFiles/EP.vtu",
            source / "materialFiles/materialIntra.def",
            prepared / "feedback",
        )
        print("Preparing containing forward and minimum-extrapolation reverse transfer", flush=True)
        prepare_ep_mapping(
            source / "geoFiles/EP.vtu",
            prepared / "mechanics",
            prepared / "mapping",
            workers=workers,
            reverse=True,
            reverse_policy="minimum-extrapolation",
            reverse_tolerance=2e-4,
            forward_policy="containing-tissue",
        )
        shutil.copytree(result / "source/valves", prepared / "valves")
        shutil.copy2(result / "source/coarse-flow.npz", prepared / "coarse-flow.npz")
        # Record regenerated bytes, not hashes from a different VTK container encoding.
        record = {
            "preparation_sha256": preparation_hashes,
            "bundle_sha256": sha256(Path(bundle) / "manifest.json"),
            "files_sha256": {
                str(p.relative_to(result)): sha256(p)
                for p in sorted(result.rglob("*"))
                if p.is_file()
            },
            "regeneration": "Original preparation APIs; no checkpoint or precomputed map reused",
        }
        (result / "prepared-manifest.json").write_text(json.dumps(record, indent=2) + "\n")
        result.rename(destination)
    return destination


def simulation_command(
    data, output, steps=2, device="cuda:0", full=False, valves=False, builtin_defaults=False
):
    """The ``simulate`` argv of a prepared data directory.

    By default this is the reference recipe of the seed stage, the schema-1 launch profiles
    and ``run_simulation``: its solver options are explicit, and callers complete it with
    ``simulate_defaults.pin_reference_defaults``. ``builtin_defaults=True`` states only the
    inputs, so the run takes the built-in production policy of ``simulate``.
    """
    data = Path(data).resolve()
    prepared = data / "prepared"
    command = [sys.executable, "-m", "cardioforger.cli", "simulate"]
    for flag, value in (
        ("case", prepared / "mechanics"),
        ("electrical", prepared / "electrical"),
        ("mapping", prepared / "mapping"),
        ("feedback", prepared / "feedback"),
        ("settings", resolve_settings(data / "source/JPhys/settings/ultrasound_IV.xml")),
        ("output", output),
        ("device", device),
        ("steps", steps),
    ):
        command.extend(("--" + flag, str(value)))
    if builtin_defaults:
        if full or valves:
            command.extend(("--passive-valves", str(prepared / "valves")))
        if full:
            command.extend(
                (
                    "--resume",
                    str(Path(output).with_name(Path(output).name + "-seed") / "checkpoint.pt"),
                    "--initialize-coarse-flow",
                    "--coarse-flow",
                    str(prepared / "coarse-flow.npz"),
                )
            )
        return command
    for flag, value in (
        ("export-every", 1),
        ("checkpoint-every", steps),
        ("electrical-solver", "conditional_fused_scalar"),
        ("mechanical-vector-backend", "fused"),
        ("linear-operator", "assembled_full"),
        ("linear-termination", "conditional"),
        ("newton-iterations", 4),
        ("linear-iterations", 120),
        ("coupling-iterations", 4),
        ("electrical-iterations", 32),
        ("fiber-stretch-backend", "fused"),
    ):
        command.extend(("--" + flag, str(value)))
    command.extend(("--cuda-graphs", "--skip-converged-linear-solves", "--retry-on-failure"))
    if full or valves:
        command.extend(
            (
                "--passive-valves",
                str(prepared / "valves"),
                "--passive-valve-gradient-backend",
                "reuse",
            )
        )
    if full:
        command.extend(
            (
                "--resume",
                str(Path(output).with_name(Path(output).name + "-seed") / "checkpoint.pt"),
                "--initialize-coarse-flow",
                "--coarse-flow",
                str(prepared / "coarse-flow.npz"),
                "--coarse-interface-recovery",
                "cached_restart",
            )
        )
    return command


def run_simulation(data, output, steps=2, device="cuda:0", full=False):
    """Build a local valve seed before the explicit coarse-flow fork."""
    print(
        f"heart: Karlsruhe example heart (the bundled primary inputs, {data}); the repository's "
        "default heart is CT case 250",
        flush=True,
    )
    output = Path(output)
    seed = output.with_name(output.name + "-seed")
    if output.exists() or (full and seed.exists()):
        raise FileExistsError("Simulation and seed outputs must be fresh directories")
    if full:
        print("Creating accepted passive-valve seed for coarse-flow initialization", flush=True)
        subprocess.run(
            pin_reference_defaults(
                [*simulation_command(data, seed, 2, device, valves=True), "--no-beat-record"]
            ),
            check=True,
        )
    subprocess.run(
        pin_reference_defaults(simulation_command(data, output, steps, device, full)), check=True
    )


def smoke(data, output, device="cuda:0", full=False):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            "Smoke simulation requires an NVIDIA CUDA GPU; --prepare-only is CPU-only"
        )
    if Path(output).exists():
        raise FileExistsError("Smoke output must be a fresh directory")
    properties = torch.cuda.get_device_properties(device)
    print(
        f"Smoke GPU: {properties.name}, {properties.total_memory / (1 << 30):.1f} GiB", flush=True
    )
    run_simulation(data, output, device=device, full=full)
    report = json.loads((Path(output) / "metrics.json").read_text())
    rows = report["steps"]
    if len(rows) != 2 or not (Path(output) / "checkpoint.pt").exists():
        raise RuntimeError("Smoke did not produce both coupled steps and a checkpoint")
    for row in rows:
        if not (
            row["minimum_jacobian"] > 0
            and row["mechanical_relative_residual"] <= 1e-7
            and row["electrical_relative_residual"] <= 2e-10
        ):
            raise RuntimeError("Smoke simulation failed original numerical checks")
    print(
        "PASS: two native coupled steps, finite accepted mechanics/EP, saved checkpoint", flush=True
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[3]
    parser.add_argument("--bundle", type=Path, default=root / "bootstrap/bundle")
    parser.add_argument("--data-dir", type=Path, default=root / "data/bootstrap")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--full", action="store_true", help="include bundled passive valves and coarse flow"
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    data = prepare(args.bundle, args.data_dir, args.workers)
    if args.prepare_only:
        print(f"Prepared and verified (CPU only, no simulation run): {data}", flush=True)
    else:
        output = args.output or data / ("smoke-" + uuid4().hex[:12])
        smoke(data, output, args.device, args.full)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
