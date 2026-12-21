"""Location of external run directories, checkpoints and the viewing gallery.

They stay outside Git in ``<repository>/artifacts`` (ignored), or wherever
``$CARDIOFORGER_ARTIFACTS`` points. Linked Git worktrees share the primary
checkout's directory so runs are never split across worktrees.
"""

import os
from pathlib import Path

ENVIRONMENT_VARIABLE = "CARDIOFORGER_ARTIFACTS"
DATA_ENVIRONMENT_VARIABLE = "CARDIOFORGER_DATA"


def repository_root():
    """Primary checkout of this source tree (``src/cardioforger/core``)."""
    repository = Path(__file__).resolve().parents[3]
    marker = repository / ".git"
    if marker.is_file():  # Linked worktree: "gitdir: <common>/worktrees/<name>".
        gitdir = Path(marker.read_text().split(":", 1)[1].strip())
        if not gitdir.is_absolute():
            gitdir = (repository / gitdir).resolve()
        common = gitdir / "commondir"
        common_dir = (
            (gitdir / common.read_text().strip()).resolve()
            if common.is_file()
            else gitdir.parents[1]
        )
        return common_dir.parent
    return repository


def source_root():
    """The checkout (or clone) that holds the running source; ``data/`` of it is the data root."""
    return Path(__file__).resolve().parents[3]


def data_root():
    """Directory of the unpacked data packages (``<checkout>/data``, ``scripts/data_package.py
    unpack``, ``scripts/ct_inputs.py unpack --case N``); ``$CARDIOFORGER_DATA`` overrides it.

    Unlike the artifact root it is per checkout: the packages are rebuilt from the Git
    contents of that checkout, never read from another one."""
    configured = os.environ.get(DATA_ENVIRONMENT_VARIABLE)
    return Path(configured) if configured else source_root() / "data"


class PackageMissing(FileNotFoundError):
    """A file that a repository package unpacks is absent; the message names the command."""


def require_unpacked(path, command):
    """``path`` if it exists, else :class:`PackageMissing` naming ``command`` (never a guess)."""
    path = Path(path)
    if not path.exists():
        raise PackageMissing(
            f"PackageMissing: {path} does not exist; create it with: {command} "
            f"(data root {data_root()}, override ${DATA_ENVIRONMENT_VARIABLE}; in a worktree "
            "run through scripts/py to reuse the primary checkout's unpacked data)"
        )
    return path


def card_problem(device):
    """Why ``device`` (``cuda`` or ``cuda:N``) cannot run a simulation, or None when it can.

    Every stage that integrates the heart runs on an NVIDIA card; the callers refuse with this text
    before the first stage instead of failing minutes later inside a CUDA call."""
    import torch

    kind, _, number = str(device).partition(":")
    if kind != "cuda" or (number and not number.isdigit()):
        return f"{device} is not a CUDA device (cuda or cuda:N)"
    if not torch.cuda.is_available():
        return (
            "no NVIDIA GPU is available to PyTorch (torch.cuda.is_available() is False, "
            f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r})"
        )
    if int(number or 0) >= torch.cuda.device_count():
        return f"{device} does not exist ({torch.cuda.device_count()} card(s) visible)"
    return None


def resolve_input(path, artifacts=None):
    """Absolute ``path`` unchanged; ``bootstrap/...`` against the checkout (Git contents),
    ``data/...`` against :func:`data_root` (unpacked packages); any other relative path against
    the artifact root (``artifacts``, default :func:`artifact_root`)."""
    path = Path(path)
    if path.is_absolute():
        return path
    if path.parts[:1] == ("bootstrap",):
        return source_root() / path
    if path.parts[:1] == ("data",):
        return data_root().joinpath(*path.parts[1:])
    return (Path(artifacts) if artifacts else artifact_root()) / path


def artifact_root():
    """Current external artifact root; ``cardiac/`` holds run directories."""
    configured = os.environ.get(ENVIRONMENT_VARIABLE)
    return Path(configured) if configured else repository_root() / "artifacts"


def _writable_directory(path):
    """Whether ``path`` can be created or written: its nearest existing ancestor is writable (a
    read-only file system or a read-only root answers no)."""
    path = Path(path)
    while not path.exists():
        if path.parent == path:
            return False
        path = path.parent
    return path.is_dir() and os.access(path, os.W_OK | os.X_OK)


def cache_directory(relative):
    """Folder of a content-keyed cache that a stage writes and recomputes on demand, named by its
    artifact-root-relative path (``cardiac/mr-realism/b0-maps``).

    The artifact root's folder while that root can be written; when the root is absent or read-only
    (a clean clone, a read-only mount) the same name under ``<data root>/cache``, so that no stage
    fails because the root cannot be written. Entries are keyed by their content, so the two
    places never disagree."""
    relative = Path(relative)
    root = artifact_root()
    primary = root / relative
    if root.is_dir() and _writable_directory(primary):
        return primary
    return data_root() / "cache" / relative


def recorded_path(value):
    """Resolve a path read from a record, mapping the former root onto the current one."""
    text = os.fspath(value)
    return Path(text)


def load_recorded_module(name, path):
    """Execute an archived helper script with former-root paths mapped onto the current root.

    The file on disk is never rewritten (bundles fingerprint it) and no bytecode is
    read from or written to the archive.
    """
    import importlib.machinery
    import importlib.util

    class RecordedSourceLoader(importlib.machinery.SourceFileLoader):
        def get_data(self, filename):
            data = super().get_data(filename)
            return data

        def path_stats(self, filename):
            raise OSError("archived helper: compile from mapped source only")

    loader = RecordedSourceLoader(name, str(path))
    spec = importlib.util.spec_from_file_location(name, path, loader=loader)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
