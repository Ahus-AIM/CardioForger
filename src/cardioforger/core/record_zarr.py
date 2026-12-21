"""Zarr v3 storage of the economic beat record (layout 3, docs/beat-record.md).

One time chunk of the record is one Zarr group directory ``record.zarr/c<index>`` that holds one
array per field, each stored as a single Zarr chunk (shuffle then zstd). A reader that wants one
array of one time window opens that group and reads that array's single chunk file; the other
arrays are not touched. The big state arrays are quantized to integers per time chunk and per
array (per axis for the 3-vectors) from the chunk's own min/max, with no clipping:

    q = rint((x - offset) / scale),   x = q * scale + offset,   offset = (lo + hi) / 2,
    scale = (hi - lo) / (2 * qmax)    (1 if the chunk is constant)

``scale`` and ``offset`` (float64) are attributes of the Zarr array. A chunk that holds a
non-finite value in a quantized array is stored unquantized (float32) instead, so nothing is
ever clipped or lost. The worst error of any value is half a step, ``scale / 2``.

Only the codecs ``Shuffle`` and ``Zstd`` (``zarr.codecs.numcodecs``) are used.
"""

import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np

ZSTD_LEVEL = 19
# stored integer width in bits of the quantized arrays; every other array is stored as it is
QUANTISED_BITS = {
    "position": 16,
    "velocity": 16,
    "stretch": 16,
    "tension_pa": 8,
    "voltage_mv": 8,
    "voltage_purkinje_mv": 8,
}
PER_AXIS = frozenset(
    ("position", "velocity", "source_position_m", "right_source_position_m")
)  # (steps, nodes, 3): one scale/offset per axis
_INT = {16: np.int16, 8: np.int8}
SCALAR_LEVEL = 3  # tiny float64 arrays (shells, pressures, flows): cheap level
ROW_CHUNK = 10  # steps per Zarr chunk inside a time-chunk group: a frame decodes 10, not 50


def quantise(name, values, bits=None):
    """``(integers, scale, offset)`` of a chunk array; ``None`` if it has a non-finite value."""
    bits = QUANTISED_BITS[name] if bits is None else bits
    values = np.asarray(values)
    if values.dtype != np.float64:
        values = values.astype(np.float32, copy=False)
    if not np.isfinite(values).all():
        return None
    qmax = (1 << (bits - 1)) - 1
    axis = tuple(range(values.ndim - 1)) if name in PER_AXIS else None
    lo = values.min(axis=axis).astype(np.float64)
    hi = values.max(axis=axis).astype(np.float64)
    offset = (lo + hi) / 2
    span = hi - lo
    scale = np.where(span > 0, span / (2 * qmax), 1.0)
    work = np.float64 if values.dtype == np.float64 else np.float32
    q = np.rint((values - offset.astype(work)) / scale.astype(work))
    return q.astype(_INT[bits]), scale, offset


def dequantise(q, scale, offset, dtype=np.float32):
    out = q.astype(dtype)  # one allocation: the multiply and add run in place
    out *= np.asarray(scale, dtype=dtype)
    out += np.asarray(offset, dtype=dtype)
    return out


def _codecs():
    from zarr.codecs.numcodecs import Shuffle, Zstd

    return Shuffle, Zstd


def _store_array(group, name, data, level, attributes=None, rows=None, elements=None):
    import zarr

    Shuffle, Zstd = _codecs()
    data = np.ascontiguousarray(data)
    itemsize = max(int(data.dtype.itemsize), 1)
    compressors = [Shuffle(elementsize=itemsize), Zstd(level=level)] if data.size else None
    array = group.create_array(
        name,
        shape=data.shape,
        chunks=(
            (min(elements, data.shape[0]),)
            if elements and data.ndim == 1
            else (min(rows, data.shape[0]), *data.shape[1:])
            if rows and data.ndim
            else data.shape
        ),
        dtype=data.dtype,
        compressors=compressors,
        serializer=zarr.codecs.BytesCodec(),
        attributes=attributes or {},
    )
    if data.size:
        array[...] = data
    return array


def _tree_digest(path):
    """``(sha256, bytes)`` over the sorted relative names and file hashes of a directory tree."""
    digest = hashlib.sha256()
    total = 0
    for file in sorted(p for p in Path(path).rglob("*") if p.is_file()):
        h = hashlib.sha256()
        with file.open("rb") as stream:
            for block in iter(lambda: stream.read(1 << 22), b""):
                h.update(block)
        total += file.stat().st_size
        digest.update(f"{file.relative_to(path).as_posix()} {h.hexdigest()}\n".encode())
    return digest.hexdigest(), total


def write_chunk(path, arrays, *, pool, level=ZSTD_LEVEL, quantised=None, rows=None, elements=None):
    """Write ``arrays`` (name -> stacked time chunk) as the Zarr group ``path``.

    Arrays are quantized, shuffled and compressed in parallel on ``pool``. The group is built
    under ``<path>.partial`` and renamed when complete. Returns ``(meta, seconds)``: ``meta`` has
    per-array stored dtype/shape/bytes/quantisation and the chunk's ``sha256`` and ``bytes``;
    ``seconds`` is ``{"encode_s": wall, "cpu_s": summed per-array seconds}``.
    """
    import zarr

    quantised = QUANTISED_BITS if quantised is None else quantised
    path = Path(path)
    partial = path.with_name(path.name + ".partial")
    if partial.exists():
        shutil.rmtree(partial)
    group = zarr.open_group(partial, mode="w", zarr_format=3)
    started = time.perf_counter()

    def one(name, values):
        began = time.perf_counter()
        values = np.asarray(values)
        info = {"dtype": str(values.dtype), "shape": list(values.shape)}
        packed = quantise(name, values, quantised[name]) if name in quantised else None
        if packed is not None:
            q, scale, offset = packed
            attrs = {
                "quantised": True,
                "scale": np.atleast_1d(scale).tolist(),
                "offset": np.atleast_1d(offset).tolist(),
                "decoded_dtype": "float32",
            }
            _store_array(group, name, q, level, attrs, rows, (elements or {}).get(name))
            info.update(
                stored=str(q.dtype),
                scale=attrs["scale"],
                offset=attrs["offset"],
                max_error=float(np.max(scale)) / 2,
            )
        else:
            stored = values.astype(np.float32) if name in quantised else values
            _store_array(
                group,
                name,
                stored,
                SCALAR_LEVEL if values.itemsize == 8 else level,
                None,
                rows,
                (elements or {}).get(name),
            )
            info["stored"] = str(stored.dtype)
            if name in quantised:
                info["unquantised"] = "non-finite values in this chunk"
        return name, info, time.perf_counter() - began

    results = list(pool.map(lambda item: one(*item), list(arrays.items())))
    meta_arrays = {name: info for name, info, _ in results}
    cpu = sum(seconds for _, _, seconds in results)
    partial.rename(path)
    sha, size = _tree_digest(path)
    for name in meta_arrays:
        meta_arrays[name]["bytes"] = sum(
            f.stat().st_size for f in (path / name).rglob("*") if f.is_file()
        )
    return (
        {"arrays": meta_arrays, "sha256": sha, "bytes": size},
        {"encode_s": time.perf_counter() - started, "cpu_s": cpu},
    )


def chunk_files(path):
    return sorted(p for p in Path(path).rglob("*") if p.is_file())


_SCRATCH = {}
_DECODE_POOL = None


def _decode_pool():
    global _DECODE_POOL
    if _DECODE_POOL is None:
        import os
        from concurrent.futures import ThreadPoolExecutor

        _DECODE_POOL = ThreadPoolExecutor(min(8, os.cpu_count() or 1), thread_name_prefix="rz-read")
    return _DECODE_POOL


class FastArray:
    """Direct reader of one Zarr v3 array written by :func:`write_chunk`.

    The store is ordinary Zarr (``zarr.json`` plus ``c/<i>/0/0`` chunk files: bytes, shuffle,
    zstd), so ``zarr.open_array`` reads it too; this reader parses ``zarr.json`` once and decodes
    chunk files with numcodecs directly. The zarr API goes through an asyncio event loop for
    every selection (milliseconds each), which costs more than decoding a frame. Chunks are
    along the first axis only. Chunk decodes of one read run on a thread pool (zstd releases
    the GIL).
    """

    def __init__(self, path):
        self.path = Path(path)
        meta = json.loads((self.path / "zarr.json").read_text())
        if meta.get("node_type") != "array":
            raise ValueError(f"{path} is not a Zarr array")
        self.shape = tuple(meta["shape"])
        self.ndim = len(self.shape)
        self.chunk_shape = tuple(meta["chunk_grid"]["configuration"]["chunk_shape"])
        if self.shape and tuple(self.chunk_shape[1:]) != tuple(self.shape[1:]):
            raise ValueError("Only chunking along the first axis is read")
        self.dtype = np.dtype(meta["data_type"])
        self.attrs = meta.get("attributes", {})
        self.fill_value = meta.get("fill_value", 0)
        self.shuffle = None
        self.zstd = False
        for codec in meta["codecs"]:
            if codec["name"].endswith("shuffle"):
                self.shuffle = int(codec["configuration"]["elementsize"])
            elif codec["name"].endswith("zstd"):
                self.zstd = True
        self.size = int(np.prod(self.shape)) if self.shape else 1
        self.rows_per_chunk = self.chunk_shape[0] if self.shape else 1
        self._last = (None, None)

    def _chunk(self, index):
        if self._last[0] == index:  # sequential readers ask for the same block repeatedly
            return self._last[1]
        block = self._decode_chunk(index)
        self._last = (index, block)
        return block

    def _decode_chunk(self, index):
        key = "c" if not self.shape else "c/" + "/".join([str(index)] + ["0"] * (self.ndim - 1))
        try:
            raw = (self.path / key).read_bytes()
        except FileNotFoundError:  # zarr does not write chunks equal to the fill value
            return np.full(self.chunk_shape, self.fill_value, self.dtype)
        if self.zstd:
            from numcodecs.zstd import decompress

            raw = decompress(raw)
        if self.shuffle and self.shuffle > 1:
            from numcodecs import Shuffle

            raw = Shuffle(elementsize=self.shuffle).decode(raw)
        return np.frombuffer(raw, self.dtype).reshape(self.chunk_shape)

    def rows(self, low, high):
        """Rows ``low:high`` along the first axis as a new array."""
        if not self.shape:
            return self._chunk(0).reshape(())
        high = min(high, self.shape[0])
        first, last = low // self.rows_per_chunk, (high - 1) // self.rows_per_chunk
        indices = list(range(first, last + 1))
        if len(indices) > 2:
            blocks = list(_decode_pool().map(self._chunk, indices))
        else:
            blocks = [self._chunk(i) for i in indices]
        base = first * self.rows_per_chunk
        if len(blocks) == 1:
            return blocks[0][low - base : high - base].copy()
        return np.concatenate(blocks)[low - base : high - base]

    def all(self):
        return self.rows(0, self.shape[0]) if self.shape else self.rows(0, 1)


def list_arrays(path):
    """Names of the Zarr arrays directly under group ``path`` (no zarr API)."""
    names = []
    for entry in sorted(Path(path).iterdir()):
        meta = entry / "zarr.json"
        if (
            entry.is_dir()
            and meta.is_file()
            and json.loads(meta.read_text()).get("node_type") == "array"
        ):
            names.append(entry.name)
    return names


class LazyRows:
    """Row-indexable view of a stored array: ``view[i]`` decodes only the Zarr chunk of row i."""

    LAZY_BYTES = 1 << 20

    def __init__(self, array, attrs, name=""):
        self._name = name
        self._array = array
        self._attrs = attrs
        self.shape = array.shape
        self.ndim = array.ndim
        self.rows = array.rows_per_chunk
        self.dtype = np.dtype(attrs.get("decoded_dtype", array.dtype))
        self._block = (None, None)

    def __len__(self):
        return self.shape[0]

    def _decode(self, values, scratch=True):
        if not self._attrs.get("quantised"):
            return values
        if not scratch:
            return dequantise(values, self._attrs["scale"], self._attrs["offset"])
        # block decode into a reused buffer: fresh multi-MB allocations per frame page-fault
        # (and compact) badly on a loaded box; callers copy the row they take (never keep it)
        key = (self._name, values.shape)
        out = _SCRATCH.get(key)
        if out is None:
            out = _SCRATCH[key] = np.empty(values.shape, np.float32)
        np.multiply(values, np.asarray(self._attrs["scale"], np.float32), out=out, casting="unsafe")
        out += np.asarray(self._attrs["offset"], np.float32)
        return out

    def __getitem__(self, key):
        if isinstance(key, (int, np.integer)):
            row = int(key) % self.shape[0]
            index, offset = divmod(row, self.rows)
            if self._block[0] != index:
                low = index * self.rows
                values = self._array.rows(low, low + self.rows)
                self._block = (index, self._decode(values))
            return self._block[1][offset]
        return np.asarray(self)[key]

    def __array__(self, dtype=None, copy=None):
        out = self._decode(self._array.all(), scratch=False)
        return out if dtype is None else out.astype(dtype)


class ZarrChunk:
    """Read access to one chunk group with ``NpzFile``-like ``files`` / ``[]`` / ``close``.

    ``chunk[name]`` returns the array, dequantized to float32 where it is quantized; arrays of
    1 MB or more come back as :class:`LazyRows` (a row decodes only its 10-step block).
    Metadata is read once per array and kept.
    """

    def __init__(self, path):
        self.path = Path(path)
        if not self.path.is_dir():
            raise FileNotFoundError(self.path)
        self._files = None
        self._arrays = {}

    @property
    def files(self):
        # Listing reads one metadata file per array; a named read needs only its own.
        if self._files is None:
            self._files = list_arrays(self.path)
        return self._files

    def __contains__(self, name):
        try:
            self.array(name)
        except (KeyError, ValueError):
            return False
        return True

    def __iter__(self):
        return iter(self.files)

    def array(self, name):
        if name not in self._arrays and (
            (self._files is not None and name not in self._files)
            or (self._files is None and not (self.path / name / "zarr.json").is_file())
        ):
            raise KeyError(name)
        if name not in self._arrays:
            self._arrays[name] = FastArray(self.path / name)
        return self._arrays[name]

    def __getitem__(self, name):
        array = self.array(name)
        if array.size and not (self.path / name / "c").exists():
            raise FileNotFoundError(f"Zarr chunk data missing: {self.path / name}")
        attrs = array.attrs
        if array.ndim and array.size * array.dtype.itemsize >= LazyRows.LAZY_BYTES:
            return LazyRows(array, attrs, name)
        values = array.all() if array.size else np.zeros(array.shape, array.dtype)
        if attrs.get("quantised"):
            return dequantise(values, attrs["scale"], attrs["offset"])
        return values

    def attributes(self, name):
        return dict(self.array(name).attrs)

    def close(self):
        return None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False
