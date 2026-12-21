"""Content-keyed reuse of the two-step seed stage of a main simulation.

The seed integrates the first 2 ms from rest with fixed inputs, so its checkpoint is a
function of those inputs. An entry is reused only when all of these hold:

- the same seed command (paths included, the output excepted);
- every input file has the same size, mtime, ctime and inode (a rebuild or edit changes them);
- every source file the seed process actually imported, and every non-Python runtime file,
  has the same sha256, and the set of source file names is unchanged (a new module may shadow);
- the same torch build.

Every reuse is still checked by hash at run time: the coupled process reads all checkpoint
bytes and refuses anything but the sha256 recorded here (``--resume-sha256``), and
``load_checkpoint`` compares the configuration identity as for any resume.
Set ``CARDIOFORGER_SETUP_CACHE`` to a directory, or to ``off`` to always run the seed.
"""

import atexit
import hashlib
import importlib.metadata
import json
import os
import shutil
import sys
import time
from pathlib import Path

ENVIRONMENT_VARIABLE = "CARDIOFORGER_SETUP_CACHE"
LOADED_MODULES_VARIABLE = "CARDIOFORGER_LOADED_MODULES"
SCHEMA = 1
KEEP_ENTRIES = 8
_RACY_MARGIN_NS = 2_000_000_000
# Options naming the files a seed reads. A directory stands for every file below it.
_INPUT_OPTIONS = ("case", "electrical", "mapping", "feedback", "settings", "passive-valves", "ecg")


def cache_root():
    """``None`` when disabled. The default sits on the home disk, which is local and fast here."""
    configured = os.environ.get(ENVIRONMENT_VARIABLE)
    if configured == "off":
        return None
    return Path(configured) if configured else Path.home() / ".cache/cardioforger/setup"


def write_loaded_modules(path):
    """Write the source files this process has imported."""
    files = sorted(
        {
            str(Path(module.__file__).resolve())
            for module in list(sys.modules.values())
            if getattr(module, "__file__", None)
        }
    )
    Path(path).write_text(json.dumps(files))


def record_loaded_modules(path):
    """Do ``write_loaded_modules`` when the process exits (seed provenance)."""
    atexit.register(write_loaded_modules, path)


def source_hashes(paths, relative_to):
    """``{relative path: sha256}``; a file whose stat is unchanged keeps its recorded hash.

    The record is trusted only when the file's times are older than the hash by a margin, so an
    edit in the same clock tick as the hash cannot pass (the rule git uses for its index).
    """
    root = cache_root()
    memo_path = None if root is None else root / "source-hashes.json"
    memo = {}
    if memo_path is not None and memo_path.is_file():
        try:
            memo = json.loads(memo_path.read_text())
        except ValueError:
            memo = {}
    result, updated = {}, {}
    now = time.time_ns()
    for path in paths:
        identity = list(_file_identity(path))
        recorded = memo.get(str(path))
        if recorded is not None and recorded[:4] == identity:
            digest = recorded[4]
        else:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
        result[str(path.relative_to(relative_to))] = digest
        if now - max(identity[1], identity[2]) > _RACY_MARGIN_NS:
            updated[str(path)] = [*identity, digest]
    if memo_path is not None and updated != memo:
        memo_path.parent.mkdir(parents=True, exist_ok=True)
        partial = memo_path.with_name(f".{memo_path.name}.{os.getpid()}.partial")
        partial.write_text(json.dumps(updated))
        partial.replace(memo_path)
    return result


def _option(argv, name):
    flag = "--" + name
    return argv[argv.index(flag) + 1] if flag in argv else None


def _file_identity(path):
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino


def input_signature(argv):
    """Identity of every file behind the seed's input options; ``ValueError`` if missing.

    Stat for the prepared data, and content for a file written beside this run (the settings of a
    scenario overlay), whose stat differs every launch and whose path is in the run directory.
    """
    run = _run_directory(argv)
    files = {}
    for name in _INPUT_OPTIONS:
        value = _option(argv, name)
        if value is None:
            continue
        path = Path(value)
        if not path.exists():
            raise ValueError(f"Seed input {path} does not exist")
        if path.is_file() and path.parent == run:
            files[f"<run>/{path.name}"] = hashlib.sha256(path.read_bytes()).hexdigest()
            continue
        for file in sorted(p for p in path.rglob("*") if p.is_file()) if path.is_dir() else [path]:
            files[str(file)] = _file_identity(file)
    return files


def _run_directory(argv):
    return Path(_option(argv, "output")).parent


def seed_key(argv):
    """Key of a seed command: everything but the interpreter's path and its own output."""
    run = str(_run_directory(argv))
    command = [
        "<run>" + value[len(run) :] if value.startswith(run + "/") else value for value in argv[1:]
    ]
    command[command.index("--output") + 1] = "<output>"
    payload = {
        "schema": SCHEMA,
        "argv": command,
        "inputs": input_signature(argv),
        "torch": importlib.metadata.version("torch"),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _runtime_subset(sources, loaded, source_tree):
    """Files that can change the seed: imported sources plus all non-Python runtime files."""
    subset = {key: value for key, value in sources.items() if not key.endswith(".py")}
    imported = {str(Path(path).resolve()) for path in loaded}
    subset.update(
        {
            key: value
            for key, value in sources.items()
            if key.endswith(".py") and str((Path(source_tree) / key).resolve()) in imported
        }
    )
    return subset


def lookup(argv, sources):
    """Valid entry directory and record of this seed, or ``(None, reason)``."""
    root = cache_root()
    if root is None:
        return None, "disabled"
    entry = root / seed_key(argv)
    record_path = entry / "entry.json"
    if not record_path.is_file():
        return None, "no entry"
    record = json.loads(record_path.read_text())
    if record.get("schema") != SCHEMA:
        return None, "other schema"
    if record["source_names"] != sorted(key for key in sources if key.endswith(".py")):
        return None, "source files added or removed"
    changed = sorted(key for key, value in record["sources"].items() if sources.get(key) != value)
    if changed:
        return None, f"sources changed: {changed[:5]}"
    os.utime(record_path)  # most recently used, see _prune
    return entry, record


def _link_or_copy(source, destination):
    """Share the bytes where possible: checkpoints are replaced by rename, never edited in place."""
    try:
        os.link(source, destination)
    except OSError:  # Another filesystem, or links unavailable.
        shutil.copy2(source, destination)


def publish(argv, seed_output, sources, source_tree, loaded_modules_path, *, wall_s, commit):
    """Put a finished seed in the cache; atomic, so readers never see a partial entry."""
    root = cache_root()
    if root is None:
        return None
    loaded_path = Path(loaded_modules_path)
    if loaded_path.is_file():
        subset = _runtime_subset(sources, json.loads(loaded_path.read_text()), source_tree)
    else:  # No record of the imports: every source file counts.
        subset = dict(sources)
    key = seed_key(argv)
    entry = root / key
    root.mkdir(parents=True, exist_ok=True)
    partial = root / f".{key}.{os.getpid()}.partial"
    shutil.copytree(seed_output, partial, copy_function=_link_or_copy)
    with (partial / "checkpoint.pt").open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    (partial / "entry.json").write_text(
        json.dumps(
            {
                "schema": SCHEMA,
                "kind": "seed",
                "argv": list(argv),
                "checkpoint_sha256": digest,
                "sources": subset,
                "source_names": sorted(key for key in sources if key.endswith(".py")),
                "seed_wall_s": wall_s,
                "source_commit": commit,
            },
            indent=2,
        )
        + "\n"
    )
    if entry.exists():  # It failed lookup, or another process just published the same seed.
        shutil.rmtree(entry, ignore_errors=True)
    try:
        partial.rename(entry)
    except OSError:  # Another process won the race between those two lines.
        shutil.rmtree(partial)
    _prune(root)
    return entry


def _prune(root):
    entries = sorted(
        (path for path in root.iterdir() if (path / "entry.json").is_file()),
        key=lambda path: (path / "entry.json").stat().st_mtime,
    )
    for path in entries[:-KEEP_ENTRIES]:  # another process may be pruning the same entries
        shutil.rmtree(path, ignore_errors=True)
