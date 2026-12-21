"""Replay layout 3: the connected-flow fields as a Zarr v3 store (docs/beat-record.md).

``replay/replay.zarr`` holds one group per ~50 output clocks (``g000000`` ...). Per group:

* ``velocity_q`` (int16, flat) with ``velocity_offsets`` (fields + 1) and per field and component
  ``velocity_scale`` / ``velocity_offset`` (float64): the velocity box of the field **only on the
  fluid mask grown by two cells** (:func:`support_mask`: the 4-point CBS sampler and the MAC
  face averaging never read further out; everything beyond reads back as 0, where the solver
  held extrapolated values nobody samples), quantized per field and component from its min/max;
* ``mask_bits`` (uint8, ``np.packbits`` of ``fluid_mask``, flat) with ``mask_offsets``;
* every other per-clock array of the old field file stacked along the first axis (box shape and
  crop, origin, ``time_s``, the moving source surfaces, leaflet positions/velocities). The
  source surfaces are quantized to int16 per group and axis like the heart record; leaflets stay
  float64.

String and constant description fields (layout, kernel, cropping) are stored once in
``replay-index.json`` with the group list and hashes. ``flow-static.npz`` is unchanged.
:class:`ReplayZarr` serves one clock as a dict with the keys of the old ``flow-<G>-<ms>.npz``,
so readers go through ``replay_fields.open_flow_file`` as before and see a float32 box.
"""

import bisect
import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from cardioforger.core import record_zarr

STORE = "replay.zarr"
INDEX = "replay-index.json"
GROUP = "g{:06d}"
GROUP_FIELDS = 50
ROW_CHUNK = 5  # fields per Zarr chunk of a stacked per-field array
VELOCITY_CHUNK = 1 << 20  # int16 values (2 MB) per chunk of the flat velocity array
MASK_CHUNK = 1 << 15
SUPPORT_CELLS = 2
_SKIP = ("velocity_m_s", "fluid_mask")
_QUANTISED = {"source_position_m": 16, "right_source_position_m": 16}


def support_mask(mask):
    """The voxels whose velocity is stored: the fluid mask grown by two cells (cube)."""
    from scipy import ndimage

    grown = mask.astype(np.uint8)
    for axis in range(3):  # a cube dilation is separable
        grown = ndimage.maximum_filter1d(
            grown, size=2 * SUPPORT_CELLS + 1, axis=axis, mode="constant", cval=0
        )
    return grown.astype(bool)


def field_name(group, clock_ms):
    return f"flow-{group}-{int(clock_ms):06d}.npz"


def _tree(path):
    return record_zarr._tree_digest(path)


class ReplayZarrWriter:
    """Collects fields and writes a group of ``GROUP_FIELDS`` clocks off the caller's thread."""

    def __init__(self, output, *, group, level=None, fields_per_group=GROUP_FIELDS):
        import zarr

        self.output = Path(output)
        self.group = group
        self.level = record_zarr.ZSTD_LEVEL if level is None else level
        self.fields_per_group = fields_per_group
        self.buffer = []
        self.groups = []
        self.constants = None
        self.timers = {"encode_s": 0.0, "encode_max_group_s": 0.0, "support_s": 0.0}
        zarr.open_group(self.output / STORE, mode="w", zarr_format=3)
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="replay-zarr")
        self._pool = ThreadPoolExecutor(max_workers=6, thread_name_prefix="rz")
        self._pending = []

    def add(self, clock_ms, per_step):
        """One output clock: the per-step arrays of the old field file (after ``split_static``)."""
        arrays = {k: np.asarray(v) for k, v in per_step.items()}
        strings = {k: str(v) for k, v in arrays.items() if v.dtype.kind in "US"}
        if self.constants is None:
            self.constants = strings
        elif strings != self.constants:
            raise RuntimeError("A replay description field changed between clocks")
        self.buffer.append((int(clock_ms), {k: v for k, v in arrays.items() if k not in strings}))
        if len(self.buffer) >= self.fields_per_group:
            self.flush()

    def flush(self):
        if not self.buffer:
            return
        index = len(self.groups) + len(self._pending)
        fields, self.buffer = self.buffer, []
        self._pending.append(self._executor.submit(self._write, index, fields))

    def _write(self, index, fields):
        import time

        began = time.perf_counter()
        clocks = np.array([c for c, _ in fields], np.int64)
        velocity, v_offsets, v_scale, v_offset = [], [0], [], []
        masks, m_offsets = [], [0]
        for _, a in fields:
            mask = a["fluid_mask"].astype(bool)
            support = support_mask(mask)
            values = a["velocity_m_s"].astype(np.float32)[:, support]  # (3, n support)
            lo, hi = values.min(1).astype(np.float64), values.max(1).astype(np.float64)
            mid, span = (lo + hi) / 2, hi - lo
            scale = np.where(span > 0, span / 65534, 1.0)
            q = np.rint(
                (values - mid[:, None].astype(np.float32)) / scale[:, None].astype(np.float32)
            )
            velocity.append(q.astype(np.int16).ravel())
            v_offsets.append(v_offsets[-1] + velocity[-1].size)
            v_scale.append(scale)
            v_offset.append(mid)
            bits = np.packbits(mask.ravel())
            masks.append(bits)
            m_offsets.append(m_offsets[-1] + bits.size)
        keys = [k for k in fields[0][1] if k not in _SKIP]
        stacked = {k: np.stack([a[k] for _, a in fields]) for k in keys}
        group_arrays = {
            "clock_ms": clocks,
            "velocity_q": np.concatenate(velocity),
            "velocity_offsets": np.array(v_offsets, np.int64),
            "velocity_scale": np.stack(v_scale),
            "velocity_offset": np.stack(v_offset),
            "mask_bits": np.concatenate(masks),
            "mask_offsets": np.array(m_offsets, np.int64),
            **stacked,
        }
        path = self.output / STORE / GROUP.format(index)
        meta, _ = record_zarr.write_chunk(
            path,
            group_arrays,
            pool=self._pool,
            level=self.level,
            quantised=_QUANTISED,
            rows=ROW_CHUNK,
            elements={"velocity_q": VELOCITY_CHUNK, "mask_bits": MASK_CHUNK},
        )
        spent = time.perf_counter() - began
        self.timers["encode_s"] += spent
        self.timers["encode_max_group_s"] = max(self.timers["encode_max_group_s"], spent)
        return {
            "group": GROUP.format(index),
            "index": index,
            "first_clock_ms": int(clocks[0]),
            "last_clock_ms": int(clocks[-1]),
            "clocks_ms": clocks.tolist(),
            "sha256": meta["sha256"],
            "bytes": meta["bytes"],
            "arrays": {
                k: {"stored": v["stored"], "bytes": v["bytes"]} for k, v in meta["arrays"].items()
            },
        }

    def close(self):
        self.flush()
        for future in self._pending:
            self.groups.append(future.result())
        self._pending = []
        self.groups.sort(key=lambda g: g["index"])
        index = {
            "schema": "replay-zarr-1",
            "group": self.group,
            "store": STORE,
            "layout_version": 3,
            "codecs": ["shuffle", f"zstd-{self.level}"],
            "velocity": {
                "stored": "int16 on the fluid mask grown by two cells, per field and component "
                "min/max quantisation; zero elsewhere",
                "support_cells": SUPPORT_CELLS,
            },
            "constants": self.constants or {},
            "groups": self.groups,
            "fields": sum(len(g["clocks_ms"]) for g in self.groups),
            "bytes": sum(g["bytes"] for g in self.groups),
            "timing_s": self.timers,
        }
        text = json.dumps(index, indent=1) + "\n"
        (self.output / INDEX).write_text(text)
        self._executor.shutdown(wait=True)
        self._pool.shutdown(wait=True)
        return index


class ReplayZarr:
    """Read access to ``replay.zarr``: ``clocks``, ``field(clock_ms)`` -> dict of the old keys."""

    def __init__(self, directory):
        self.directory = Path(directory)
        self.index = json.loads((self.directory / INDEX).read_text())
        self.group_name = self.index["group"]
        self._where = {}
        for g in self.index["groups"]:
            for row, clock in enumerate(g["clocks_ms"]):
                self._where[int(clock)] = (g["group"], row)
        self._cache = (None, None)
        self._lock = threading.Lock()
        self._time_arrays = {}
        self._ahead = {}  # clock -> Future of the next field(s), decoded by a worker thread
        self._worker = None
        self._order = sorted(self._where)

    @property
    def clocks(self):
        return sorted(self._where)

    def time_s(self, clock_ms):
        """Exact stored scalar clock without loading velocity, masks or surfaces."""
        name, row = self._where[int(clock_ms)]
        with self._lock:
            if name not in self._time_arrays:
                self._time_arrays[name] = record_zarr.FastArray(
                    self.directory / STORE / name / "time_s"
                )
            value = self._time_arrays[name].rows(row, row + 1)[0]
        return float(value)

    def __contains__(self, clock):
        return int(clock) in self._where

    def _group(self, name):
        """Group NAME: array metadata read once, small bookkeeping arrays decoded once."""
        with self._lock:
            if self._cache[0] == name:
                return self._cache[1]
            path = self.directory / STORE / name
            arrays = {
                key: record_zarr.FastArray(path / key) for key in record_zarr.list_arrays(path)
            }
            small = {
                key: arrays[key].all()
                for key in (
                    "clock_ms",
                    "velocity_offsets",
                    "velocity_scale",
                    "velocity_offset",
                    "mask_offsets",
                    "crop_lower_index",
                    "crop_upper_index",
                )
            }
            self._cache = (name, (arrays, small))
            return self._cache[1]

    def field(self, clock_ms):
        """One clock; the next clock is decoded by a worker thread while the caller works."""
        clock = int(clock_ms)
        future = self._ahead.pop(clock, None)
        result = future.result() if future is not None else self._field(clock)
        self._ahead = {c: f for c, f in self._ahead.items() if c > clock}  # drop stale
        position = bisect.bisect_right(self._order, clock)
        if position < len(self._order) and self._order[position] not in self._ahead:
            if self._worker is None:
                from concurrent.futures import ThreadPoolExecutor

                self._worker = ThreadPoolExecutor(1, thread_name_prefix="replay-ahead")
            following = self._order[position]
            self._ahead[following] = self._worker.submit(self._field, following)
        return result

    def _field(self, clock_ms):
        name, row = self._where[int(clock_ms)]
        arrays, small = self._group(name)
        shape = tuple(
            int(x) for x in small["crop_upper_index"][row] - small["crop_lower_index"][row]
        )
        m0, m1 = small["mask_offsets"][row], small["mask_offsets"][row + 1]
        bits = arrays["mask_bits"].rows(int(m0), int(m1))
        mask = np.unpackbits(bits)[: int(np.prod(shape))].astype(bool).reshape(shape)
        support = support_mask(mask)
        v0, v1 = small["velocity_offsets"][row], small["velocity_offsets"][row + 1]
        flat = arrays["velocity_q"].rows(int(v0), int(v1)).reshape(3, -1)
        values = flat.astype(np.float32)
        values *= small["velocity_scale"][row][:, None].astype(np.float32)
        values += small["velocity_offset"][row][:, None].astype(np.float32)
        stored = self.index["constants"].get("velocity_storage", "")
        dtype = np.float16 if "float16" in stored else np.float32
        velocity = np.zeros((3, *shape), dtype)  # the dtype the npz field file carried
        velocity[:, support] = values
        out = {}
        for key, array in arrays.items():
            if key in _BOOKKEEPING:
                continue
            value = array.rows(row, row + 1)[0]
            if array.attrs.get("quantised"):
                value = record_zarr.dequantise(value, array.attrs["scale"], array.attrs["offset"])
            out[key] = value
        out.update(velocity_m_s=velocity, fluid_mask=mask)
        out.update({k: np.str_(v) for k, v in self.index["constants"].items()})
        return out


_BOOKKEEPING = frozenset(
    (
        "clock_ms",
        "velocity_q",
        "velocity_offsets",
        "velocity_scale",
        "velocity_offset",
        "mask_bits",
        "mask_offsets",
    )
)

_FIELD = re.compile(r"flow-(?P<group>[A-Z]{2})-(?P<ms>\d+)\.npz$")


def parse_name(name):
    match = _FIELD.match(Path(name).name)
    return (match.group("group"), int(match.group("ms"))) if match else None


def has_store(directory):
    return (Path(directory) / INDEX).is_file()
