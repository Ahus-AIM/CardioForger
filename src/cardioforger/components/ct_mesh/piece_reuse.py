"""Content keys for the pieces of a heart's preparation that two runs of one heart share.

A run of the whole-model chain is made of pieces whose results depend on a small, known set of
inputs: the pad on the mesh and the pad parameters, the unloaded state on the padded mesh and the
material and pressure values the unloading reads, the electrical preparation on the case and its
fibers, the aortic wall calibration on the prepared case and its target. A run that differs from an
earlier run of the same heart in a solver setting (afterload, contractility, stiffness, pericardial
fluid) recomputes only the pieces whose inputs changed.

``make_key`` turns the inputs of a piece into a key: the sha256 of their canonical JSON. The inputs
are *content*, never file bytes of unrelated files: arrays are hashed by dtype, shape and values
(``digest_arrays``), the settings enter through the values a piece reads (not through the file),
and the implementation enters through the sha256 of the source files that define the piece
(``implementation``: the module and the ``ct_mesh`` modules it imports, the solver modules those
import directly, and the named functions of ``pipeline.py``), never through a hash of the whole
source tree. A change of code that the piece reaches only through a deeper import (the solver
kernels below the directly imported modules) is not seen by a key: such a change needs a new
baseline run.

A piece that was computed or reused is recorded in ``pipeline.json`` (``pieces``) with its key, the
parts of the key and the sha256 of its outputs; ``find`` looks a key up in the records of earlier
runs and verifies the outputs on disk before anything is taken. Anything that cannot be verified
(a missing record, a missing file, a different sha256) is unknown and the piece is computed.
"""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

import numpy as np

from cardioforger.core.hashing import file_sha256

PACKAGE = "cardioforger.components.ct_mesh"
KEY_SCHEMA = "piece-key-v1"


def sha256_text(text):
    return hashlib.sha256(text.encode()).hexdigest()


def digest_arrays(named):
    """sha256 over ``(name, array)`` pairs: names, dtypes, shapes and values, in the order given."""
    digest = hashlib.sha256()
    for name, array in named:
        array = np.ascontiguousarray(array)
        digest.update(f"{name}|{array.dtype.str}|{array.shape}|".encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def npz_digest(path, names=None):
    """``digest_arrays`` of the arrays of an ``.npz`` (all, sorted by name, or just ``names``)."""
    with np.load(path, allow_pickle=False) as data:
        keys = sorted(data.files if names is None else names)
        return digest_arrays((key, data[key]) for key in keys)


def tree_digest(folder):
    """sha256 over the relative path, size and sha256 of every regular file below ``folder``
    (symbolic links are listed by name only: they point out of the piece)."""
    folder = Path(folder)
    digest = hashlib.sha256()
    for path in sorted(folder.rglob("*")):
        relative = str(path.relative_to(folder))
        if path.is_symlink():
            digest.update(f"link|{relative}\n".encode())
        elif path.is_file():
            digest.update(f"{relative}|{path.stat().st_size}|{file_sha256(path)}\n".encode())
    return digest.hexdigest()


def json_canonical(value):
    return json.dumps(value, sort_keys=True, default=_json_default)


def _json_default(value):
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (set, frozenset)):
        return sorted(value)
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value))


def make_key(piece, parts):
    """``{"piece", "schema", "key", "parts"}``: the key is the sha256 of the canonical JSON of the
    piece name and its parts; the parts stay in the record so that a difference can be named."""
    document = {"piece": piece, "schema": KEY_SCHEMA, "parts": json.loads(json_canonical(parts))}
    return {**document, "key": sha256_text(json_canonical(document))}


def differing_parts(first, second):
    """Names of the parts that differ between two keys of one piece."""
    a, b = first.get("parts") or {}, second.get("parts") or {}
    return sorted(name for name in set(a) | set(b) if a.get(name) != b.get(name))


# ---------------------------------------------------------------------------- implementation


def _module_file(src_root, module):
    path = Path(src_root).joinpath(*module.split("."))
    if path.with_suffix(".py").is_file():
        return path.with_suffix(".py")
    if (path / "__init__.py").is_file():
        return path / "__init__.py"
    return None


def _imports(module, file):
    """Modules a source file imports, relative imports resolved, ``from m import n`` giving both
    ``m`` and ``m.n``."""
    found = set()
    for node in ast.walk(ast.parse(file.read_text())):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = module.split(".")[: -node.level]
                name = ".".join(base + ([node.module] if node.module else []))
            else:
                name = node.module or ""
            found.add(name)
            found.update(f"{name}.{alias.name}" for alias in node.names)
    return found


def _function_source(file, name):
    text = file.read_text()
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return ast.get_source_segment(text, node)
    raise KeyError(f"{file}: no function {name}")


_IMPLEMENTATIONS = {}


def implementation(src_root, roots, *, closure=True, functions=(), files=(), directories=()):
    """The identity of what implements a piece: ``{"sha256", "files"}``.

    ``roots``: module names relative to the ``ct_mesh`` package. With ``closure`` the ``ct_mesh``
    modules that they import (transitively) are added, and every other ``cardioforger`` module that
    one of these imports directly (not what that module imports). ``functions``: ``(module,
    name)`` pairs, where ``module`` is relative to ``ct_mesh``; the source text of that function
    only (used for the part of ``pipeline.py`` that belongs to a piece). ``files`` and
    ``directories``: paths below ``src_root`` taken as they are. ``src_root`` is the source tree
    that the run imports (its source pin): the files are read there."""
    src_root = Path(src_root)
    memo = (
        str(src_root),
        tuple(roots),
        closure,
        tuple(functions),
        tuple(files),
        tuple(directories),
    )
    if memo in _IMPLEMENTATIONS:
        return _IMPLEMENTATIONS[memo]
    taken = {}
    pending = [f"{PACKAGE}.{root}" for root in roots]
    while pending:
        module = pending.pop()
        if module in taken:
            continue
        file = _module_file(src_root, module)
        if file is None:
            continue
        taken[module] = file
        if not closure:
            continue
        for name in _imports(module, file):
            if name.startswith(PACKAGE + "."):
                pending.append(name)
            elif name.startswith("cardioforger.") and name not in taken:
                other = _module_file(src_root, name)
                if other is not None:
                    taken[name] = other  # directly imported: itself, not its own imports
    hashed = {str(path.relative_to(src_root)): file_sha256(path) for path in taken.values()}
    for relative in files:
        hashed[str(relative)] = file_sha256(src_root / relative)
    for relative in directories:
        for path in sorted((src_root / relative).rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts:
                hashed[str(path.relative_to(src_root))] = file_sha256(path)
    for module, name in functions:
        file = _module_file(src_root, f"{PACKAGE}.{module}")
        hashed[f"{file.relative_to(src_root)}::{name}"] = sha256_text(_function_source(file, name))
    result = {"sha256": sha256_text(json_canonical(hashed)), "files": hashed}
    _IMPLEMENTATIONS[memo] = result
    return result


def running_source_root():
    """The source tree this process imports ``cardioforger`` from (a run's source pin)."""
    import cardioforger

    return Path(cardioforger.__file__).resolve().parents[1]


# ---------------------------------------------------------------------------- records


def piece_entry(key, outputs, *, seconds=None, reused_from=None):
    """The record of a piece in ``pipeline.json["pieces"]``."""
    return {
        "key": key,
        "outputs": outputs,
        "seconds_when_computed": seconds,
        **({"reused_from": str(reused_from)} if reused_from else {}),
    }


def load_record(folder):
    path = Path(folder) / "pipeline.json"
    return json.loads(path.read_text()) if path.is_file() else None


def find(folders, name, key):
    """``(folder, record, entry)`` of the first earlier run whose recorded piece ``name`` has this
    key (``key["key"]``), else ``None``. The outputs are verified by the caller (``verified``)."""
    for folder in folders:
        record = load_record(folder)
        entry = ((record or {}).get("pieces") or {}).get(name)
        if entry and (entry.get("key") or {}).get("key") == key["key"]:
            return Path(folder), record, entry
    return None


def why_not(folders, name, key):
    """What the earlier runs say about a piece that was not found: for every folder, whether it has
    a record of the piece and which parts of the key differ (the first folder that has one)."""
    reasons = []
    for folder in folders:
        record = load_record(folder)
        entry = ((record or {}).get("pieces") or {}).get(name)
        if not record:
            reasons.append({"folder": str(folder), "reason": "unknown: no pipeline.json"})
        elif not entry:
            reasons.append({"folder": str(folder), "reason": "unknown: no record of the piece"})
        else:
            reasons.append(
                {
                    "folder": str(folder),
                    "reason": "inputs differ",
                    "differs": differing_parts(entry["key"], key),
                }
            )
    return reasons or [{"reason": "no earlier run given"}]


def verified(folder, entry):
    """Whether the files an entry names exist in ``folder`` with the recorded sha256 (``None``
    when they do, else the name of the first that does not)."""
    for relative, recorded in (entry.get("outputs") or {}).items():
        path = Path(folder) / relative
        if recorded is None:
            return relative
        if relative.endswith("/"):  # a folder: the digest of its files
            if not path.is_dir() or tree_digest(path) != recorded:
                return relative
        elif not path.is_file() or file_sha256(path) != recorded:
            return relative
    return None
