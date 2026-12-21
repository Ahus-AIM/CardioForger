"""The imaging inputs of a registered chest, packed in Git (``bootstrap/chest-imaging-<chest>``).

The MR chain places the heart in a chest (``fit-anatomy``, the coronary screen, the imaging stage)
and reads three derived inputs of that chest: the chest asset (``chest_asset.py``: vessel graph and
bodies, obstacle fields, patient descriptor, ...), its chest field (``chest_field.py``: class and
weight volumes) and its interior overlay (``chest_interior.py``). They live in the artifact root.
This module packs them by chest name, unpacks them into the data root and makes every reader
resolve them through one function, :func:`locate`::

    uv run python scripts/chest_inputs.py unpack --chest s0011  # -> data/chest-imaging-s0011
    uv run python scripts/chest_inputs.py verify --chest s0011
    uv run python scripts/chest_inputs.py pack --chest s0011    # maintainer: artifact root -> Git

``locate(relative)`` takes an artifact-root-relative component path (``asset`` / ``overlay`` of a
registry entry, a ``fit_defaults`` or preset path) and returns the unpacked pack under the data
root when it is there, else the artifact root as before. Either way the content identity recorded
in the pack's manifest in Git is checked (sha256 of the component's ``manifest.json``, which pins
the files and the field; the size of every member), so that both sources are proven to be the
same thing. A packed component found in neither source is the named error
:class:`PackageMissing` that says which unpack command to run. A path that no pack names is the
artifact root path unchanged.

What is packed is exactly what the MR chain reads: the asset without ``us_prep.npz`` (the rib and
sternum sets and the helper lattice of the ultrasound position; the manifest lists it under
``omitted``), the field and the overlay. A pack holds derived arrays, never CT images. An
ultrasound run from a pack fails by name (:class:`ChestImagingOmitted`) when it asks for an omitted
file. Archives are deterministic: members sorted by name, each file cut into raw chunks of
``CHUNK_BYTES`` and compressed one by one with xz at a fixed preset (no timestamps, no ordering
by directory listing), so that packing twice gives identical bytes; every payload file stays
below 50 MB (GitHub refuses 100 MB).
"""

from __future__ import annotations

import hashlib
import json
import lzma
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from cardioforger.core.hashing import file_sha256

FORMAT = "chest-imaging-pack-v1"
MANIFEST = "manifest.json"
PAYLOAD = "payload"
CHUNK_BYTES = 32 << 20
"""Raw bytes of one chunk; a chunk is compressed on its own, so one payload file is never larger
than a chunk plus xz framing (about 32 MB), far below GitHub's 100 MB limit."""
PRESET = 6
COMPONENTS = ("asset", "field", "interior")
OMITTED = {
    "asset": {
        "us_prep.npz": "ultrasound input (rib and sternum point sets with their roots, the "
        "interface and guard points and the air-depth helper lattice of the us position); the MR "
        "chain never reads it"
    }
}
"""Files of a chest that a pack leaves out, by component, with the reason recorded in the
manifest."""
LOADABLE_MANIFEST_FORMATS = {
    "asset": "chest-asset-v1",
    "field": "chest-field-v1",
    "interior": "chest-interior-v1",
}


class ChestPackError(RuntimeError):
    """A named, non-bypassable failure of a chest imaging pack."""


class ChestIdentityMismatch(ChestPackError):
    """A chest component whose content identity differs from the pack's manifest in Git."""


class ChestImagingOmitted(ChestPackError):
    """A file that the chest imaging pack leaves out (ultrasound input) was asked for."""


def package_name(chest):
    return f"chest-imaging-{chest}"


def unpack_command(chest):
    """The command that unpacks the pack of a chest (named in the errors of a missing component)."""
    return f"uv run python scripts/chest_inputs.py unpack --chest {chest}"


def package_directory(chest, source=None):
    from cardioforger.core.artifacts import source_root

    return Path(source or source_root()) / "bootstrap" / package_name(chest)


def unpacked_directory(chest, data=None):
    from cardioforger.core.artifacts import data_root

    return Path(data or data_root()) / package_name(chest)


def _sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def read_manifest(chest=None, package=None):
    """The manifest of a pack directory in Git (default ``bootstrap/chest-imaging-<chest>``)."""
    package = Path(package or package_directory(chest))
    path = package / MANIFEST
    if not path.is_file():
        raise ChestPackError(
            f"PackMissing: {path} (no chest imaging pack for {chest!r} in this checkout)"
        )
    manifest = json.loads(path.read_text())
    if manifest.get("format") != FORMAT:
        raise ChestPackError(f"{path} is not a {FORMAT} manifest")
    if chest is not None and manifest.get("chest") != chest:
        raise ChestPackError(
            f"{path} is the pack of chest {manifest.get('chest')!r}, not {chest!r}"
        )
    return manifest


def packs(source=None):
    """``{chest: manifest}`` of every chest imaging pack in ``bootstrap/`` (sorted by name)."""
    from cardioforger.core.artifacts import source_root

    root = Path(source or source_root()) / "bootstrap"
    found = {}
    for path in sorted(root.glob(package_name("*") + "/" + MANIFEST)):
        manifest = json.loads(path.read_text())
        if manifest.get("format") == FORMAT:
            found[manifest["chest"]] = manifest
    return found


def _members(manifest, component):
    """``{name relative to the component directory: entry}`` of one component."""
    prefix = manifest["components"][component]["directory"] + "/"
    return {
        entry["name"][len(prefix) :]: entry
        for entry in manifest["files"]
        if entry["name"].startswith(prefix)
    }


# ---------------------------------------------------------------------------------- identity
_checked = {}


def check_component(directory, manifest, component):
    """Check a component directory (unpacked or in the artifact root) against the pack's manifest
    in Git: the sha256 of its ``manifest.json`` and the size of every member. Raises
    :class:`ChestIdentityMismatch` naming the difference; returns the directory."""
    directory = Path(directory)
    spec = manifest["components"][component]
    manifest_file = directory / MANIFEST
    if not manifest_file.is_file():
        raise ChestIdentityMismatch(
            f"{directory} has no {MANIFEST} (chest {manifest['chest']!r}, component {component}); "
            f"run `{unpack_command(manifest['chest'])}`"
        )
    stamp = (str(directory), manifest["version"], manifest_file.stat().st_mtime_ns)
    if stamp in _checked:
        return directory
    found = file_sha256(manifest_file)
    if found != spec["manifest_sha256"]:
        raise ChestIdentityMismatch(
            f"{manifest_file}: sha256 {found[:12]} differs from {spec['manifest_sha256'][:12]} "
            f"recorded by the chest imaging pack {manifest['version']} (chest "
            f"{manifest['chest']!r}, component {component})"
        )
    for name, entry in _members(manifest, component).items():
        member = directory / name
        if not member.is_file() or member.stat().st_size != entry["bytes"]:
            size = member.stat().st_size if member.is_file() else None
            raise ChestIdentityMismatch(
                f"{member}: size {size} differs from {entry['bytes']} recorded by the chest "
                f"imaging pack {manifest['version']}; run `{unpack_command(manifest['chest'])}`"
            )
    _checked[stamp] = True
    return directory


def _unpacked_manifest_ok(chest, manifest, data, source):
    """The unpacked pack, when it exists: its manifest copy must be the one in Git."""
    root = unpacked_directory(chest, data)
    copy = root / MANIFEST
    if not copy.is_file():
        return None
    if file_sha256(copy) != _sha256_bytes(
        (package_directory(chest, source) / MANIFEST).read_bytes()
    ):
        raise ChestIdentityMismatch(
            f"{root} is another version of the chest imaging pack than this checkout's "
            f"{manifest['version']}; run `{unpack_command(chest)}`"
        )
    return root


def _owner(relative, source):
    """``(manifest, component)`` of the pack that names the artifact-root-relative path, or None."""
    relative = Path(relative).as_posix()
    for manifest in packs(source).values():
        for component, spec in manifest["components"].items():
            if spec.get("artifact_path") == relative:
                return manifest, component
    return None


def locate(relative, *, artifacts=None, source=None, data=None, required=True):
    """The directory that holds the component at the artifact-root-relative path ``relative``.

    The unpacked chest imaging pack under the data root when it is there, else the artifact root as
    before; the content identity of the pack's manifest in Git is checked either way
    (:class:`ChestIdentityMismatch`). Neither present: :class:`PackageMissing` naming the unpack
    command (``required=False``: ``None``). A path that no pack names is
    ``artifact_root() / relative`` unchanged (and not checked)."""
    from cardioforger.core.artifacts import PackageMissing, artifact_root

    artifacts = Path(artifacts) if artifacts else artifact_root()
    owner = _owner(relative, source)
    if owner is None:
        return artifacts / relative
    manifest, component = owner
    chest = manifest["chest"]
    root = _unpacked_manifest_ok(chest, manifest, data, source)
    if root is not None:
        return check_component(
            root / manifest["components"][component]["directory"], manifest, component
        )
    from_artifacts = artifacts / relative
    if (from_artifacts / MANIFEST).is_file():
        return check_component(from_artifacts, manifest, component)
    if not required:
        return None
    raise PackageMissing(
        f"PackageMissing: the {component} of chest {chest!r} is in neither the unpacked chest "
        f"imaging pack {unpacked_directory(chest, data)} nor the artifact root "
        f"({from_artifacts}); create it with: {unpack_command(chest)}"
    )


def explain_missing(directory, *, artifacts=None, source=None, data=None):
    """Raise :class:`PackageMissing` naming the unpack command when ``directory`` is the
    artifact-root path of a packed chest component that does not exist (else nothing)."""
    from cardioforger.core.artifacts import PackageMissing, artifact_root

    directory = Path(directory)
    if (directory / MANIFEST).exists():
        return
    root = Path(artifacts) if artifacts else artifact_root()
    for manifest in packs(source).values():
        for component, spec in manifest["components"].items():
            if "artifact_path" in spec and directory in (
                root / spec["artifact_path"],
                (root / spec["artifact_path"]).resolve(),
            ):
                chest = manifest["chest"]
                raise PackageMissing(
                    f"PackageMissing: the {component} of chest {chest!r} is in neither the "
                    f"unpacked chest imaging pack {unpacked_directory(chest, data)} nor the "
                    f"artifact root ({directory}); create it with: {unpack_command(chest)}"
                )


def chests_missing(source=None):
    """Chests that have a pack in Git whose overlay is in neither the unpacked pack nor the
    artifact root (the ones to name in an error that finds no overlay)."""
    return [
        chest
        for chest, manifest in packs(source).items()
        if locate(manifest["components"]["interior"]["artifact_path"], required=False) is None
    ]


def pack_root(component_directory):
    """The unpacked pack directory that holds ``component_directory``, else None."""
    directory = Path(component_directory)
    manifest = directory.parent / MANIFEST
    if directory.name in COMPONENTS and manifest.is_file():
        try:
            document = json.loads(manifest.read_text())
        except ValueError:
            return None
        if document.get("format") == FORMAT:
            return directory.parent
    return None


def omitted_names(asset_directory):
    """Names of the files that the pack of an unpacked asset leaves out (empty: not from a pack)."""
    root = pack_root(asset_directory)
    if root is None:
        return frozenset()
    document = json.loads((root / MANIFEST).read_text())
    return frozenset(o["name"] for o in document["components"]["asset"].get("omitted", []))


def require_present(asset_directory, name):
    """Raise :class:`ChestImagingOmitted` when ``name`` is a file the pack leaves out."""
    if name in omitted_names(asset_directory):
        root = pack_root(asset_directory)
        chest = json.loads((root / MANIFEST).read_text())["chest"]
        raise ChestImagingOmitted(
            f"ChestImagingOmitted: {name} is not in the chest imaging pack of chest {chest!r} "
            f"({root}): it is an ultrasound input and the pack holds the MR inputs only; use the "
            "chest asset of the artifact root for an ultrasound run"
        )


def field_directory(asset_directory, pinned):
    """The chest field of an asset: ``field/`` of its pack when the asset was unpacked from one,
    else the directory the asset manifest pins (as before). The asset manifest's own pins
    (``manifest_sha256``, ``decoded_sha256``) are checked by the caller either way."""
    root = pack_root(asset_directory)
    if root is None:
        return Path(pinned)
    return root / json.loads((root / MANIFEST).read_text())["components"]["field"]["directory"]


# ------------------------------------------------------------------------------------- pack
def _compress_chunk(args):
    path, offset, size, target = args
    with open(path, "rb") as stream:
        stream.seek(offset)
        data = stream.read(size)
    raw = lzma.compress(data, format=lzma.FORMAT_XZ, check=lzma.CHECK_CRC64, preset=PRESET)
    Path(target).parent.mkdir(parents=True, exist_ok=True)
    Path(target).write_bytes(raw)
    return {"bytes": len(raw), "sha256": _sha256_bytes(raw)}


def _source_lists(chest, entry, artifacts):
    """``({member name: source path}, components record)`` of a registered chest."""
    asset_dir = Path(artifacts) / entry["asset"]
    interior_dir = Path(artifacts) / entry["overlay"]
    asset_manifest = json.loads((asset_dir / MANIFEST).read_text())
    if asset_manifest.get("format") != LOADABLE_MANIFEST_FORMATS["asset"]:
        raise ChestPackError(f"{asset_dir}: not a chest asset")
    pinned = asset_manifest["chest_field"]
    field_dir = Path(pinned["directory"])
    if file_sha256(field_dir / MANIFEST) != pinned["manifest_sha256"]:
        raise ChestPackError(f"{field_dir}: the chest field differs from the asset's pin")
    field_manifest = json.loads((field_dir / MANIFEST).read_text())
    interior_manifest = json.loads((interior_dir / MANIFEST).read_text())
    if interior_manifest.get("chest_field_decoded_sha256") != pinned["decoded_sha256"]:
        raise ChestPackError(
            f"{interior_dir}: the overlay was built for another chest field than the asset's"
        )
    omitted = {n: why for n, why in OMITTED["asset"].items() if n in asset_manifest["files"]}
    members = {}
    for name in [*asset_manifest["files"], MANIFEST]:
        if name not in omitted:
            members[f"asset/{name}"] = asset_dir / name
    for name in [*field_manifest["files"], MANIFEST]:
        members[f"field/{name}"] = field_dir / name
    for name in ("overlay.npy", MANIFEST):
        members[f"interior/{name}"] = interior_dir / name
    components = {
        "asset": {
            "directory": "asset",
            "artifact_path": entry["asset"],
            "format": asset_manifest["format"],
            "manifest_sha256": file_sha256(asset_dir / MANIFEST),
            "omitted": [
                {
                    "name": name,
                    "bytes": asset_manifest["sizes"][name],
                    "sha256": asset_manifest["files"][name],
                    "reason": why,
                }
                for name, why in sorted(omitted.items())
            ],
        },
        "field": {
            "directory": "field",
            "recorded_directory": pinned["directory"],
            "format": field_manifest["format"],
            "manifest_sha256": file_sha256(field_dir / MANIFEST),
            "decoded_sha256": pinned["decoded_sha256"],
        },
        "interior": {
            "directory": "interior",
            "artifact_path": entry["overlay"],
            "format": interior_manifest["format"],
            "manifest_sha256": file_sha256(interior_dir / MANIFEST),
            "overlay_sha256": interior_manifest["overlay_sha256"],
        },
    }
    pins = {f"asset/{n}": d for n, d in asset_manifest["files"].items()}
    pins.update({f"field/{n}": d for n, d in field_manifest["files"].items()})
    pins["interior/overlay.npy"] = interior_manifest["overlay_sha256"]
    return members, components, pins


def pack(chest, output=None, *, version=None, artifacts=None, registry=None, jobs=None, log=print):
    """Write the pack of a registered chest into ``output`` (default
    ``bootstrap/chest-imaging-<chest>``) and verify it by decoding every payload file.

    Maintainer step. Reads the chest's registry entry (``anatomy/configs/chest_assets.json``): its
    asset and overlay below the artifact root, its field from the asset manifest's pin. Every member
    is hashed and compared with the pins of the component manifests before it is compressed."""
    from cardioforger.anatomy import chest_registry
    from cardioforger.core.artifacts import artifact_root

    artifacts = Path(artifacts) if artifacts else artifact_root()
    entry = chest_registry.entry(chest, registry or chest_registry.REGISTRY)
    members, components, pins = _source_lists(chest, entry, artifacts)
    output = Path(output or package_directory(chest))
    if output.exists() and any(output.iterdir()):
        raise ChestPackError(f"{output} is not empty: remove it or pack into a new directory")
    tasks, files = [], []
    for name in sorted(members):
        source = members[name]
        size = source.stat().st_size
        chunks = []
        for index, offset in enumerate(range(0, max(size, 1), CHUNK_BYTES)):
            target = output / PAYLOAD / f"{name}.{index:03d}.xz"
            chunks.append(target)
            tasks.append((str(source), offset, min(CHUNK_BYTES, size - offset), str(target)))
        files.append((name, source, size, chunks))
    context = multiprocessing.get_context("spawn")  # no fork of a threaded process
    with ProcessPoolExecutor(
        max_workers=jobs or min(8, os.cpu_count() or 1), mp_context=context
    ) as pool:
        results = list(pool.map(_compress_chunk, tasks))
    manifest_files, position = [], 0
    for name, source, size, chunks in files:
        sha = file_sha256(source)
        if name in pins and pins[name] != sha:
            raise ChestPackError(
                f"{source}: content differs from the pin of its component manifest"
            )
        entries = []
        for target in chunks:
            result = results[position]
            position += 1
            entries.append(
                {
                    "file": target.relative_to(output).as_posix(),
                    "bytes": result["bytes"],
                    "sha256": result["sha256"],
                }
            )
        log(
            f"{name}: {size} -> {sum(c['bytes'] for c in entries)} bytes in {len(entries)} chunk(s)"
        )
        manifest_files.append({"name": name, "bytes": size, "sha256": sha, "chunks": entries})
    manifest = {
        "format": FORMAT,
        "version": version or f"{package_name(chest)}-unversioned",
        "chest": chest,
        "registry": {
            "verdict": entry["verdict"],
            "descriptors": entry["descriptors"],
            "asset": entry["asset"],
            "overlay": entry["overlay"],
        },
        "contents": "the MR inputs of the chest: asset (without the ultrasound input), chest field "
        "and interior overlay; derived arrays and tables, no CT image",
        "omits": "ultrasound: a run that asks for an omitted file fails with ChestImagingOmitted",
        "chunk_bytes": CHUNK_BYTES,
        "xz_preset": PRESET,
        "components": components,
        "files": manifest_files,
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / MANIFEST).write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    verify(chest, output)
    return manifest


# ---------------------------------------------------------------------------- unpack, verify
def _decode_chunk(package, chunk):
    payload = Path(package) / chunk["file"]
    if not payload.is_file():
        raise ChestPackError(f"PayloadMissing: {payload}")
    raw = payload.read_bytes()
    if len(raw) != chunk["bytes"] or _sha256_bytes(raw) != chunk["sha256"]:
        raise ChestPackError(f"PayloadHashMismatch: {payload}")
    return lzma.decompress(raw)


def _decode_member(package, entry):
    """Decoded bytes of one member, one chunk at a time (a generator); the whole is checked."""
    digest, total = hashlib.sha256(), 0
    for chunk in entry["chunks"]:
        data = _decode_chunk(package, chunk)
        digest.update(data)
        total += len(data)
        yield data
    if total != entry["bytes"] or digest.hexdigest() != entry["sha256"]:
        raise ChestPackError(f"DecodedHashMismatch: {entry['name']}")


def verify(chest=None, package=None):
    """Decode every payload file of a pack in Git and check chunk and member hashes."""
    package = Path(package or package_directory(chest))
    manifest = read_manifest(chest, package)
    for entry in manifest["files"]:
        for _ in _decode_member(package, entry):
            pass
    return manifest


def verify_unpacked(chest=None, *, output=None, manifest=None, data=None):
    """Hash every member of the unpacked directory against the manifest (no decoding)."""
    output = Path(output or unpacked_directory(chest, data))
    manifest = manifest or read_manifest(chest)
    for entry in manifest["files"]:
        path = output / entry["name"]
        if not path.is_file():
            raise ChestPackError(
                f"UnpackedFileMissing: {path}; run `{unpack_command(manifest['chest'])}`"
            )
        if path.stat().st_size != entry["bytes"] or file_sha256(path) != entry["sha256"]:
            raise ChestPackError(f"UnpackedHashMismatch: {path}")
    return manifest


def unpack(chest, *, package=None, output=None, log=print):
    """Decode a pack into ``output`` (default ``data/chest-imaging-<chest>``); members already
    there with the right hash are kept. Ends by verifying every member."""
    package = Path(package or package_directory(chest))
    output = Path(output or unpacked_directory(chest))
    manifest = read_manifest(chest, package)
    for entry in manifest["files"]:
        target = output / entry["name"]
        if (
            target.is_file()
            and target.stat().st_size == entry["bytes"]
            and file_sha256(target) == entry["sha256"]
        ):
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.name + ".part")
        with open(temporary, "wb") as stream:
            for data in _decode_member(package, entry):
                stream.write(data)
        temporary.replace(target)
    verify_unpacked(chest, output=output, manifest=manifest)
    (output / MANIFEST).write_bytes((package / MANIFEST).read_bytes())
    log(f"{manifest['version']}: {len(manifest['files'])} files verified in {output}")
    return manifest


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in (
        ("unpack", "bootstrap/chest-imaging-<chest> -> data/chest-imaging-<chest>"),
        ("verify", "decode every payload file (or hash the unpacked files with --unpacked)"),
        ("pack", "maintainer: write the pack of a registered chest from the artifact root"),
    ):
        command = commands.add_parser(name, help=text)
        command.add_argument("--chest", required=True, help="registered chest name (s0011)")
        if name == "unpack":
            command.add_argument("--package", type=Path)
            command.add_argument("--output", type=Path)
        elif name == "verify":
            command.add_argument("--package", type=Path)
            command.add_argument("--unpacked", action="store_true")
        else:
            command.add_argument("--output", type=Path)
            command.add_argument("--version")
            command.add_argument("--jobs", type=int)
    args = parser.parse_args(argv)
    try:
        if args.command == "unpack":
            unpack(args.chest, package=args.package, output=args.output)
        elif args.command == "verify":
            if args.unpacked:
                manifest = verify_unpacked(args.chest)
            else:
                manifest = verify(args.chest, args.package)
            print(f"{manifest['version']}: {len(manifest['files'])} files verified")
        else:
            manifest = pack(args.chest, args.output, version=args.version, jobs=args.jobs)
            print(f"{manifest['version']}: {len(manifest['files'])} files verified")
    except ChestPackError as error:
        print(error, file=sys.stderr)
        return 1
    return 0
