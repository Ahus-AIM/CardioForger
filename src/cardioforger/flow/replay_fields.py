"""Replay field files: per-step arrays in ``flow-<GROUP>-<ms>.npz``, constants once.

A connected-flow replay writes one npz per output clock. The arrays that are the same in every file
(boundary triangles and group ids, the original valve-cap triangles, the leaflet triangles and
thicknesses) are written once to ``flow-static.npz`` beside the fields (layout 2,
docs/beat-record.md) and the per-step files keep the velocity, mask, grid and the moving positions.
Readers open a field with :func:`open_flow_file`, which behaves like ``np.load`` of a self-contained
file: keys that the step file lacks are served from the static file, so both layouts read alike.
Files that hold their own copy (layout 1) win over the static file.
"""

from pathlib import Path

import numpy as np

STATIC_FILE = "flow-static.npz"
_VALVES = ("AV", "MV", "TV", "PV")
STATIC_KEYS = frozenset(
    (
        "source_triangles",
        "source_group_ids",
        "original_mv_triangles",
        "original_mv_triangles_lv",
        "original_mv_triangles_la",
        "right_source_triangles",
        "right_source_group_ids",
        "right_original_tv_triangles_rv",
        "right_original_tv_triangles_ra",
        *(f"leaflet_{v}_triangles" for v in _VALVES),
        *(f"leaflet_{v}_triangle_thickness_m" for v in _VALVES),
    )
)
_cache = {}


def split_static(arrays):
    """``(static, per_step)`` partition of the arrays of one field file by :data:`STATIC_KEYS`."""
    static = {k: v for k, v in arrays.items() if k in STATIC_KEYS}
    return static, {k: v for k, v in arrays.items() if k not in STATIC_KEYS}


def write_static(directory, static):
    """Publish ``flow-static.npz`` atomically (once per replay)."""
    path = Path(directory) / STATIC_FILE
    temporary = path.with_name(path.name + ".partial")
    with temporary.open("wb") as stream:
        np.savez(stream, **{k: np.asarray(v) for k, v in static.items()})
    temporary.replace(path)
    return path


def read_static(directory):
    """The constants of a replay directory (``{}`` for an old replay without the file)."""
    path = Path(directory) / STATIC_FILE
    try:
        stat = path.stat()
    except FileNotFoundError:
        return {}
    key = (str(path), stat.st_mtime_ns, stat.st_size)
    if key not in _cache:
        with np.load(path, allow_pickle=False) as data:
            _cache.clear()
            _cache[key] = {name: data[name] for name in data.files}
    return _cache[key]


_stores = {}


def _store(directory):
    """The cached :class:`replay_zarr.ReplayZarr` of a layout-3 replay directory, or ``None``."""
    from cardioforger.flow import replay_zarr

    key = str(Path(directory).resolve())
    if key not in _stores:
        _stores.clear()
        _stores[key] = (
            replay_zarr.ReplayZarr(directory) if replay_zarr.has_store(directory) else None
        )
    return _stores[key]


def field_paths(directory, groups=None):
    """``{clock ms: path}`` of the fields of a replay directory, any layout.

    A layout-3 replay (``replay.zarr``) has no per-clock files: its paths are the names the old
    files would have (``flow-FH-000002.npz``), which :func:`open_flow_file` serves from the
    store. ``groups`` restricts to ``("FH",)`` / ``("LH",)`` etc.
    """
    import re

    directory = Path(directory)
    found = {}
    for path in sorted(directory.glob("flow-*-*.npz")):
        match = re.fullmatch(r"flow-([A-Z]{2})-(\d+)\.npz", path.name)
        if match and (groups is None or match.group(1) in groups):
            found[int(match.group(2))] = path
    store = _store(directory)
    if store is not None and (groups is None or store.group_name in groups):
        for clock in store.clocks:
            found.setdefault(clock, directory / f"flow-{store.group_name}-{clock:06d}.npz")
    return found


def flow_time_s(path):
    """Read the actual saved clock without reconstructing a Zarr flow field.

    Explicit NPZ payloads take precedence over the replay store, as in FlowFile.
    Filename milliseconds identify a record, never replace its stored time_s.
    """
    from cardioforger.flow import replay_zarr

    path = Path(path)
    if path.exists():
        with np.load(path, allow_pickle=False) as data:
            return float(data["time_s"])
    parsed = replay_zarr.parse_name(path.name)
    store = _store(path.parent)
    if parsed is None or store is None or parsed[1] not in store:
        raise FileNotFoundError(path)
    return store.time_s(parsed[1])


class FlowFile:
    """A replay field file with the replay's constants merged in (read-only, like ``NpzFile``)."""

    def __init__(self, path):
        from cardioforger.flow import replay_zarr

        self.path = Path(path)
        self._static = None
        if self.path.exists():
            self._data = np.load(self.path, allow_pickle=False)
            return
        parsed = replay_zarr.parse_name(self.path.name)
        store = _store(self.path.parent)
        if parsed is None or store is None or parsed[1] not in store:
            raise FileNotFoundError(self.path)
        self._data = _DictFile(store.field(parsed[1]))

    def _constants(self):
        if self._static is None:
            self._static = read_static(self.path.parent)
        return self._static

    @property
    def files(self):
        own = list(self._data.files)
        return own + [k for k in self._constants() if k not in own]

    def __contains__(self, key):
        return key in self._data.files or key in self._constants()

    def __getitem__(self, key):
        if key in self._data.files:
            return self._data[key]
        constants = self._constants()
        if key in constants:
            return constants[key].copy()
        raise KeyError(key)

    def close(self):
        self._data.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


class _DictFile:
    """``NpzFile``-like view of the dict of one Zarr replay field."""

    def __init__(self, arrays):
        self._arrays = arrays
        self.files = list(arrays)

    def __getitem__(self, key):
        return self._arrays[key]

    def close(self):
        return None


def open_flow_file(path):
    """Open one ``flow-<GROUP>-<ms>.npz``; use as a context manager like ``np.load``."""
    return FlowFile(path)
