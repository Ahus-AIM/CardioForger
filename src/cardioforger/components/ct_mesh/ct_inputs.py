"""Level 1 inputs and finished mesh of one CT case, packed in Git (``bootstrap/ct<N>-inputs``,
``bootstrap/ct<N>-mesh``; case 250 is the default case).

The heart build (``heart_pipeline``, the heart config of the case) starts from a repaired
pressure heart and a few derived files that the repository could not regenerate (the CT to
pressure-heart chain is not one command). They are stored here byte for byte as xz files with
the sha256 of the payload and of the decoded file, so that a clone of the repository rebuilds
the mesh without any external or artifact-root file::

    uv run python scripts/ct_inputs.py unpack [--case N]       # inputs: bootstrap/ct<N>-inputs -> data/ct<N>-inputs
    uv run python scripts/ct_inputs.py unpack --pack mesh      # finished mesh -> data/ct<N>-mesh
    uv run python scripts/ct_inputs.py verify                  # check payloads and decoded hashes only
    uv run python scripts/ct_inputs.py pack --case N --pack mesh OUT_DIR --metadata M.json  # maintainer
    uv run python scripts/ct_inputs.py pack --case N --from RUN_FOLDER   # maintainer: cohort heart, see cohort_pack.py

``scripts/ct250_inputs.py`` is the same tool for the default case 250 (its documented commands
are unchanged). The ``inputs`` pack is the seed of the rebuild (``ct_mesh.rebuild --case N``);
the ``mesh`` pack is the finished heart, fat and coronary trees the rebuild reproduces bit for
bit, so that a clone can run the whole model without the build. The rebuild never reads the
``mesh`` pack.

The pack format is ``ct-pack-v1`` (manifest keys: ``format``, ``version``, ``case``, ``pack``,
the license block and ``files``, each with ``name``, ``role``, ``source_record``, decoded and
payload sizes and hashes). The case 250 manifests carry the format name they were written with,
``ct250-pack-v1`` (same layout; accepted for case 250 only, so the payloads and manifests in Git
stay byte for byte as they were). The maintainer table of a case (artifact-root source of each
file, role, record, pack version) is the ``pack_sources`` block of ``configs/rebuild-case<N>.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import lzma
import re
import sys
from pathlib import Path

from cardioforger.core.hashing import file_sha256

FORMAT = "ct-pack-v1"
CASE_250_FORMAT = "ct250-pack-v1"  # what the case 250 manifests in Git say (same layout)
DEFAULT_CASE = "250"
INDEX = "manifest.json"
PRESET = 9 | lzma.PRESET_EXTREME
KINDS = ("inputs", "mesh")


class PackError(RuntimeError):
    """A named, non-bypassable failure of the pack (hash mismatch, missing payload)."""


def data_name(case, kind="inputs"):
    """Name of the pack and of its unpacked directory: ``ct<case>-inputs`` / ``ct<case>-mesh``."""
    if kind not in KINDS:
        raise PackError(f"unknown pack {kind!r}; packs: {', '.join(KINDS)}")
    return f"ct{case}-{kind}"


def unpack_command(case=DEFAULT_CASE, kind="inputs"):
    """The command that unpacks a pack (named in the errors of a missing file)."""
    return f"uv run python scripts/ct_inputs.py unpack --case {case}" + (
        " --pack mesh" if kind == "mesh" else ""
    )


def unpack_command_for(name):
    """The command that creates the data directory ``data/<name>`` (a ``ct<N>-inputs`` or
    ``ct<N>-mesh`` pack, or the reference data package ``main-root12``)."""
    match = re.fullmatch(r"ct(\d+)-(inputs|mesh)", name)
    if match:
        return unpack_command(match[1], match[2])
    if name == "main-root12":
        return "uv run python scripts/data_package.py unpack"
    return "the data package"


def heart_line(case, detail=""):
    """The one line a command prints at its start: which CT heart it works on (case, mesh pack,
    its unpacked directory under the data root)."""
    from cardioforger.core.artifacts import data_root

    named = f"CT case {case}" + (
        " (the repository's default heart)" if str(case) == DEFAULT_CASE else ""
    )
    return (
        f"heart: {named}, pack bootstrap/{data_name(case, 'mesh')}, "
        f"data {data_root() / data_name(case, 'mesh')}" + (f"; {detail}" if detail else "")
    )


def package_directory(case=DEFAULT_CASE, kind="inputs"):
    from cardioforger.core.artifacts import source_root

    return source_root() / "bootstrap" / data_name(case, kind)


def unpacked_directory(case=DEFAULT_CASE, kind="inputs"):
    from cardioforger.core.artifacts import data_root

    return data_root() / data_name(case, kind)


def _sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def read_manifest(package=None, kind="inputs", case=DEFAULT_CASE):
    """The manifest of a pack directory (default: the checkout's ``bootstrap/ct<case>-<kind>``);
    its format, case and pack kind must be the requested ones."""
    package = Path(package or package_directory(case, kind))
    path = package / INDEX
    if not path.is_file():
        raise PackError(f"PackMissing: {path} (no seed pack for case {case} in this checkout)")
    manifest = json.loads(path.read_text())
    accepted = (FORMAT, CASE_250_FORMAT) if str(case) == "250" else (FORMAT,)
    if manifest.get("format") not in accepted:
        raise PackError(f"{path} is not a {' / '.join(accepted)} manifest")
    if str(manifest.get("case")) != str(case) or manifest.get("pack") != kind:
        raise PackError(
            f"{path} is the {manifest.get('pack')} pack of case {manifest.get('case')}, "
            f"not the {kind} pack of case {case}"
        )
    return manifest


def _decode(package, entry):
    """Decoded bytes of one file; payload and decoded sha256 and size are checked."""
    payload = Path(package) / entry["payload"]["file"]
    if not payload.is_file():
        raise PackError(f"PayloadMissing: {payload}")
    raw = payload.read_bytes()
    if len(raw) != entry["payload"]["bytes"] or _sha256_bytes(raw) != entry["payload"]["sha256"]:
        raise PackError(f"PayloadHashMismatch: {payload}")
    data = lzma.decompress(raw)
    if len(data) != entry["bytes"] or _sha256_bytes(data) != entry["sha256"]:
        raise PackError(f"DecodedHashMismatch: {entry['name']}")
    return data


def verify(package=None, kind="inputs", case=DEFAULT_CASE):
    """Check every payload and decoded file against the manifest; returns the manifest."""
    package = Path(package or package_directory(case, kind))
    manifest = read_manifest(package, kind, case)
    for entry in manifest["files"]:
        _decode(package, entry)
    return manifest


def verify_unpacked(output=None, manifest=None, kind="inputs", case=DEFAULT_CASE):
    """Hash every file of the unpacked directory against the manifest (no decoding)."""
    output = Path(output or unpacked_directory(case, kind))
    manifest = manifest or read_manifest(kind=kind, case=case)
    for entry in manifest["files"]:
        path = output / entry["name"]
        if not path.is_file():
            raise PackError(f"UnpackedFileMissing: {path}; run `{unpack_command(case, kind)}`")
        if file_sha256(path) != entry["sha256"]:
            raise PackError(f"UnpackedHashMismatch: {path}")
    return manifest


def unpack(case=DEFAULT_CASE, kind="inputs", *, package=None, output=None, log=print):
    """Decode a package into ``output`` (default ``data/ct<case>-<kind>``); files already there
    with the right hash are kept."""
    package = Path(package or package_directory(case, kind))
    output = Path(output or unpacked_directory(case, kind))
    manifest = read_manifest(package, kind, case)
    for entry in manifest["files"]:
        target = output / entry["name"]
        if target.is_file() and file_sha256(target) == entry["sha256"]:
            continue
        data = _decode(package, entry)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.name + ".part")
        temporary.write_bytes(data)
        temporary.replace(target)
    verify_unpacked(output, manifest, kind, case)
    (output / INDEX).write_text((package / INDEX).read_text())
    log(f"{manifest['version']}: {len(manifest['files'])} files verified in {output}")
    return manifest


def _write_entry(name, path, role, record, output, log):
    """Compress one file into ``output/<name>.xz`` and return its manifest entry."""
    data = Path(path).read_bytes()
    raw = lzma.compress(data, format=lzma.FORMAT_XZ, check=lzma.CHECK_CRC64, preset=PRESET)
    target = Path(output) / (name + ".xz")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(raw)
    log(f"{name}: {len(data)} -> {len(raw)} bytes")
    return {
        "name": name,
        "role": role,
        "source_record": record,
        "bytes": len(data),
        "sha256": _sha256_bytes(data),
        "payload": {"file": name + ".xz", "bytes": len(raw), "sha256": _sha256_bytes(raw)},
    }


def pack(sources, output, *, metadata, version, case, kind, log=print):
    """Write a package. ``sources``: {name: (path, role, source_record)}; ``metadata``: the
    non-file manifest keys (license block, description, notes). Maintainer step; the pack is then
    unpacked and verified by the caller."""
    output = Path(output)
    entries = [
        _write_entry(name, path, role, record, output, log)
        for name, (path, role, record) in sources.items()
    ]
    manifest = {
        "format": FORMAT,
        "version": version,
        "case": str(case),
        **metadata,
        "pack": kind,
        "files": entries,
    }
    (output / INDEX).write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


def append(package, sources, *, kind, case, version, update, log=print):
    """Add files to a verified pack and leave every existing payload and manifest entry as it was.

    ``sources`` as for :func:`pack`; a name already in the manifest is refused. ``version``
    replaces the manifest's version, ``update(manifest)`` may add keys to the other blocks (it
    runs on the manifest read from the pack, before the new entries are appended). The manifest
    is rewritten in the format :func:`pack` writes."""
    package = Path(package)
    manifest = verify(package, kind, case)
    taken = {entry["name"] for entry in manifest["files"]}
    clash = sorted(set(sources) & taken)
    if clash:
        raise PackError(f"PackFileExists: {', '.join(clash)} already in {package / INDEX}")
    update(manifest)
    manifest["version"] = version
    manifest["files"] = [
        *manifest["files"],
        *(
            _write_entry(name, path, role, record, package, log)
            for name, (path, role, record) in sources.items()
        ),
    ]
    (package / INDEX).write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


def pack_sources(case, kind, *, config=None):
    """(version, {name: (artifact-root path, role, record)}) of a maintainer pack: the
    ``pack_sources`` block of the case's rebuild config."""
    path = (
        Path(config) if config else Path(__file__).parent / "configs" / f"rebuild-case{case}.json"
    )
    if not path.is_file():
        raise PackError(f"no maintainer table for case {case}: {path} is missing")
    parameters = json.loads(path.read_text())
    if str(parameters.get("case")) != str(case):
        raise PackError(f"the maintainer table {path} does not name requested case {case}")
    block = parameters.get("pack_sources", {}).get(kind)
    if block is None:
        raise PackError(f"{path} has no pack_sources.{kind}")
    return block["version"], {
        name: (row["artifact_path"], row["role"], row["record"])
        for name, row in block["files"].items()
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--case", default=DEFAULT_CASE, help="CT case number (default 250)")
    commands = parser.add_subparsers(dest="command", required=True)
    choices = (*KINDS, "all")
    unpack_parser = commands.add_parser(
        "unpack", parents=[common], help="bootstrap/ct<N>-{inputs,mesh} -> data/ct<N>-{inputs,mesh}"
    )
    unpack_parser.add_argument("--pack", choices=choices, default="inputs")
    unpack_parser.add_argument("--package", type=Path)
    unpack_parser.add_argument("--output", type=Path)
    verify_parser = commands.add_parser(
        "verify", parents=[common], help="check payload and decoded hashes"
    )
    verify_parser.add_argument("--pack", choices=choices, default="all")
    verify_parser.add_argument("--package", type=Path)
    pack_parser = commands.add_parser(
        "pack",
        parents=[common],
        help="maintainer: write a package from the artifact root, or (--from) the mesh pack of a "
        "cohort heart from its run folder",
    )
    pack_parser.add_argument("--pack", choices=KINDS, default=None)
    pack_parser.add_argument(
        "output", type=Path, nargs="?", help="default with --from: bootstrap/ct<N>-mesh"
    )
    pack_parser.add_argument(
        "--metadata", type=Path, default=None, help="JSON of the non-file keys (not with --from)"
    )
    pack_parser.add_argument("--config", type=Path, help="alternate case rebuild config")
    from_group = pack_parser.add_argument_group(
        "--from: the mesh pack of a cohort heart (ct_mesh/cohort_pack.py)"
    )
    from_group.add_argument("--from", dest="run", type=Path, help="the heart's saved run folder")
    from_group.add_argument("--rebuild", type=Path, help="rebuild output (holds rebuild.json)")
    from_group.add_argument("--beat-config", type=Path, help="whole-model config of the beat")
    from_group.add_argument(
        "--beat-run", type=Path, help="output of the beat (stages/, source-pin/)"
    )
    from_group.add_argument(
        "--fit-folder", type=Path, help="the fit folder, when batch.json lacks it"
    )
    from_group.add_argument(
        "--accepted",
        action="append",
        default=[],
        metavar="TEXT",
        help="an item the owner for this heart (recorded in the labels; repeatable)",
    )
    from_group.add_argument(
        "--note",
        action="append",
        default=[],
        dest="notes",
        metavar="TEXT",
        help="a recorded fact about this heart that the run records do not carry (repeatable)",
    )
    from_group.add_argument(
        "--add-lift-preflight",
        action="store_true",
        help="write the lift-preflight entry (the packed trees) when the beat configuration has "
        "none; recorded in the manifest as added at re-pack (default: the config as the beat ran)",
    )
    from_group.add_argument("--version", help="pack version (default ct<N>-mesh-<date>)")
    from_group.add_argument(
        "--add-build-records",
        action="store_true",
        help="instead of --from: add the build's coronary-selection.json and build-record.json to "
        "the existing mesh pack (OUTPUT, default bootstrap/ct<N>-mesh) from its recorded build "
        "folder (--rebuild overrides); every existing payload stays byte for byte",
    )
    from_group.add_argument(
        "--replace-fat",
        type=Path,
        metavar="FAT_CHAIN_OUT",
        help="instead of --from RUN: replace the fat of the existing mesh pack (OUTPUT, default "
        "bootstrap/ct<N>-mesh) by the fat chain output FAT_CHAIN_OUT; --from names the "
        "cohort_chain folder of the heart run on that fat",
    )
    args = parser.parse_args(argv)
    kinds = KINDS if args.pack == "all" else (args.pack,)
    print(heart_line(args.case, f"command {args.command}"), flush=True)
    try:
        if args.command == "pack":
            if args.add_build_records:
                from cardioforger.components.ct_mesh import cohort_pack

                if args.run or args.pack not in (None, "mesh") or args.metadata or args.config:
                    parser.error(
                        "--add-build-records takes no --from, --pack, --metadata, --config"
                    )
                manifest = cohort_pack.add_build_records(
                    args.case,
                    args.output,
                    rebuild=args.rebuild,
                    fit_folder=args.fit_folder,
                    version=args.version,
                )
                print(f"{manifest['version']}: {len(manifest['files'])} files verified")
                return 0
            if args.replace_fat:
                from cardioforger.components.ct_mesh import cohort_pack

                if not args.run or args.pack not in (None, "mesh") or args.metadata or args.config:
                    parser.error("--replace-fat needs --from CHAIN and takes no --pack, --metadata")
                manifest = cohort_pack.replace_fat(
                    args.case, args.run, args.replace_fat, args.output, version=args.version
                )
                print(f"{manifest['version']}: {len(manifest['files'])} files verified")
                return 0
            if args.run:
                from cardioforger.components.ct_mesh import cohort_pack

                if args.pack not in (None, "mesh") or args.metadata or args.config:
                    parser.error(
                        "--from writes the mesh pack alone (no --pack inputs, --metadata, --config)"
                    )
                options = {
                    key: getattr(args, key)
                    for key in (
                        "rebuild",
                        "beat_config",
                        "beat_run",
                        "fit_folder",
                        "accepted",
                        "notes",
                        "add_lift_preflight",
                    )
                }
                manifest = cohort_pack.pack_run(
                    args.case,
                    args.run,
                    args.output,
                    **options,
                    version=args.version,
                    command=cohort_pack.command_line(args.case, args.run, **options),
                )
                print(f"{manifest['version']}: {len(manifest['files'])} files verified")
                return 0
            if not (args.pack and args.output and args.metadata):
                parser.error("pack needs --from RUN, or --pack, OUTPUT and --metadata")
            from cardioforger.core.artifacts import artifact_root

            version, table = pack_sources(args.case, args.pack, config=args.config)
            sources = {
                name: (artifact_root() / path, role, record)
                for name, (path, role, record) in table.items()
            }
            pack(
                sources,
                args.output,
                metadata=json.loads(args.metadata.read_text()),
                version=version,
                case=args.case,
                kind=args.pack,
            )
            verify(args.output, args.pack, args.case)
            return 0
        for kind in kinds:
            if args.command == "unpack":
                unpack(args.case, kind, package=args.package, output=args.output)
            else:
                manifest = verify(args.package, kind, args.case)
                print(f"{manifest['version']}: {len(manifest['files'])} files verified")
    except PackError as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
