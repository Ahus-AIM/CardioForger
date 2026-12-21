"""Portable identity of a prepared data version (``main-prepared.json`` plus its ring valves).

The raw sha256 of ``main-prepared.json`` (what the launcher records as ``manifest_sha256``)
also hashes where and with which source revision the version was built: absolute source and
staging paths, the uuid staging directory, the hashes of the preparation code and the raw
hash of the intermediate manifest. Several prepared report files (ECG metadata, conduction
and AV-node reports, ``septum-remodel.json``) record the same staging paths and are part of
``files_sha256``. A rebuild of the same data in another place therefore never reproduces the
raw sha, even when every array is byte-identical.

``content_identity`` is the sha256 of the manifest with that provenance removed:

* the keys in ``PROVENANCE_KEYS`` are dropped wherever they occur;
* the hash of each JSON file listed in ``files_sha256`` is replaced by the hash of its
  canonical content with every absolute path string replaced by ``"<path>"``;
* every other file keeps its recorded sha256 (the arrays must be byte-identical).

``version_identity`` adds the ring-valve files (``prepared/ring-valves``) the default stack
runs with. Both read only small JSON files; the arrays are trusted to match the hashes the
preparation recorded (``read_main_manifest``/``load_right_valves`` re-verify on use).
"""

import hashlib
import json
from pathlib import Path

MANIFEST = "main-prepared.json"
RING_MANIFEST = "prepared/ring-valves/right-valves.json"
PROVENANCE_KEYS = frozenset(
    {
        "source_data",
        "preparation_staging_directory",
        "intermediate_unified_data",
        "derived_from_data",
        "contact_root",
        "workers",
        "preparation_sha256",
        "source_manifest_sha256",
    }
)
PATH_TOKEN = "<path>"


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()


def strip_provenance(value):
    """``value`` without provenance keys (any depth)."""
    if isinstance(value, dict):
        return {k: strip_provenance(v) for k, v in value.items() if k not in PROVENANCE_KEYS}
    if isinstance(value, list):
        return [strip_provenance(v) for v in value]
    return value


def normalise_paths(value):
    """``value`` with every absolute path string replaced by ``PATH_TOKEN``."""
    if isinstance(value, dict):
        return {k: normalise_paths(v) for k, v in value.items()}
    if isinstance(value, list):
        return [normalise_paths(v) for v in value]
    if isinstance(value, str) and value.startswith("/"):
        return PATH_TOKEN
    return value


def json_content_sha256(path):
    """sha256 of a JSON file's canonical content with absolute paths normalized."""
    return hashlib.sha256(
        _canonical(normalise_paths(json.loads(Path(path).read_text())))
    ).hexdigest()


def content_record(data):
    """The manifest of ``data`` as hashed by ``content_identity``."""
    data = Path(data)
    record = strip_provenance(json.loads((data / MANIFEST).read_text()))
    files = dict(record.get("files_sha256") or {})
    for name in files:
        if name.endswith(".json") and (data / name).is_file():
            files[name] = json_content_sha256(data / name)
    record["files_sha256"] = files
    return record


def content_identity(data):
    return hashlib.sha256(_canonical(content_record(data))).hexdigest()


def ring_valves_identity(data):
    """sha256 of the ring-valve file hashes and their mechanics case, or None when absent."""
    path = Path(data) / RING_MANIFEST
    if not path.is_file():
        return None
    manifest = json.loads(path.read_text())
    selected = {key: manifest[key] for key in ("schema", "case_npz_sha256", "files_sha256")}
    return hashlib.sha256(_canonical(selected)).hexdigest()


def version_identity(data):
    """``{"manifest_sha256", "content_sha256", "ring_valves_sha256", "identity"}`` of ``data``;
    ``identity`` combines content and ring valves and is what a rebuild must reproduce."""
    data = Path(data)
    content, ring = content_identity(data), ring_valves_identity(data)
    return {
        "manifest_sha256": hashlib.sha256((data / MANIFEST).read_bytes()).hexdigest(),
        "content_sha256": content,
        "ring_valves_sha256": ring,
        "identity": hashlib.sha256(
            _canonical({"content": content, "ring_valves": ring})
        ).hexdigest(),
    }


def _npz_deviation(a, b):
    import numpy as np

    out = {}
    with np.load(a, allow_pickle=False) as x, np.load(b, allow_pickle=False) as y:
        for key in sorted(set(x.files) | set(y.files)):
            if key not in x.files or key not in y.files:
                out[key] = "missing"
                continue
            u, v = x[key], y[key]
            if u.shape != v.shape or u.dtype != v.dtype:
                out[key] = f"shape/dtype {u.shape} {u.dtype} vs {v.shape} {v.dtype}"
            elif not np.array_equal(u, v):
                if u.dtype.kind in "fc":
                    out[key] = float(np.max(np.abs(u.astype(float) - v.astype(float))))
                else:
                    out[key] = f"{int(np.sum(u != v))} entries differ"
    return out


def compare_versions(reference, candidate, skip=("scenarios",)):
    """File-by-file comparison of two prepared data versions.

    Binary files must be byte-identical (a differing ``.npz`` reports its arrays' max absolute
    deviation); JSON files are compared after provenance keys are dropped and absolute paths
    normalized. Top-level directories in ``skip`` (launch caches) are ignored.
    """
    reference, candidate = Path(reference), Path(candidate)

    def files(root):
        return {
            p.relative_to(root).as_posix()
            for p in root.rglob("*")
            if p.is_file() and p.relative_to(root).parts[0] not in skip
        }

    a, b = files(reference), files(candidate)
    report = {
        "only_reference": sorted(a - b),
        "only_candidate": sorted(b - a),
        "identical": 0,
        "json_equal_after_normalisation": 0,
        "differ": {},
    }
    for name in sorted(a & b):
        x, y = reference / name, candidate / name
        if hashlib.sha256(x.read_bytes()).digest() == hashlib.sha256(y.read_bytes()).digest():
            report["identical"] += 1
        elif name.endswith(".json"):
            left, right = (
                normalise_paths(strip_provenance(json.loads(p.read_text()))) for p in (x, y)
            )
            if name.endswith(MANIFEST):
                left, right = (
                    strip_provenance(content_record(p.parent)) if p.name == MANIFEST else v
                    for p, v in ((x, left), (y, right))
                )
            if left == right:
                report["json_equal_after_normalisation"] += 1
            else:
                report["differ"][name] = "json content"
        elif name.endswith(".npz"):
            try:
                report["differ"][name] = _npz_deviation(x, y)
            except (OSError, ValueError):  # not a plain-array archive
                report["differ"][name] = "bytes"
        else:
            report["differ"][name] = "bytes"
    report["byte_identical_binaries"] = not report["differ"] and not (
        report["only_reference"] or report["only_candidate"]
    )
    return report


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description="Identity or comparison of data versions")
    parser.add_argument("data", type=Path)
    parser.add_argument("--compare", type=Path, help="reference data version")
    args = parser.parse_args(argv)
    result = {"identity": version_identity(args.data)}
    if args.compare is not None:
        result["reference_identity"] = version_identity(args.compare)
        result["comparison"] = compare_versions(args.compare, args.data)
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
