"""Chest label volume around the Karlsruhe reference heart (CADS CT frame, mm; s0011 by default): lungs, organs, great vessels and the
lung vessel tree as one connected label volume, for scanner rendering (prepared ``AnatomicalModel``).

Package ``bootstrap/chest-labels-s0011`` (format ``chest-labels-v1``): ``labels.nii.gz`` (uint16, isotropic, RAS mm,
the frame of the chest fit's NIfTIs), ``labels.json`` (per label id: name and the chest part it renders as) and
``manifest.json`` (grid, sha256 of payload and decoded labels, provenance). Parts are the fitted-chest anatomy names of
``imaging/configs/anatomy_materials_default.json`` (material by name), ``"heart"`` (the simulated heart owns that space)
or ``"left_blood"`` / ``"right_blood"`` (systemic arterial + pulmonary venous / systemic venous + pulmonary arterial).
"""

from __future__ import annotations

import gzip
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from cardioforger.core.hashing import file_sha256

FORMAT = "chest-labels-v1"
PAYLOAD = "labels.nii.gz"
TABLE = "labels.json"
MANIFEST = "manifest.json"
HEART, LEFT_BLOOD, RIGHT_BLOOD = "heart", "left_blood", "right_blood"
# chest-mesh parts whose geometry the volume replaces (their mesh interfaces are not reflectors)
SUPERSEDED_MESH_PARTS = ("Aorta", "Pulmonary artery", "Inferior vena cava", "Pulmonary vein")


def read_nii(path):
    """(array, voxel-0 origin mm, spacing mm) of an axis-aligned NIfTI-1 .nii.gz (stored values)."""
    raw = gzip.decompress(Path(path).read_bytes())
    dim = np.frombuffer(raw[40:56], "<i2")
    dtype = {2: np.uint8, 4: np.int16, 512: np.uint16, 16: np.float32}[
        int(np.frombuffer(raw[70:72], "<i2")[0])
    ]
    pixdim = np.frombuffer(raw[76:108], "<f4")
    off = int(np.frombuffer(raw[108:112], "<f4")[0])
    srow = np.frombuffer(raw[280:328], "<f4").reshape(3, 4)
    shape = tuple(int(d) for d in dim[1:4])
    arr = np.frombuffer(raw[off:], dtype, count=int(np.prod(shape))).reshape(shape, order="F")
    return arr, srow[:, 3].astype(float), pixdim[1:4].astype(float)


def write_nii(path, arr, origin, spacing, descrip, scl=(1.0, 0.0)):
    """axis-aligned NIfTI-1, gzip (mtime 0, deterministic); value = scl[0] * stored + scl[1]."""
    arr = np.asarray(arr)
    code, bits = {
        np.dtype(np.uint8): (2, 8),
        np.dtype(np.uint16): (512, 16),
        np.dtype(np.int16): (4, 16),
        np.dtype(np.float32): (16, 32),
    }[arr.dtype]
    h = bytearray(352)

    def put(off, fmt, *vals):
        b = np.array(vals, fmt).tobytes()
        h[off : off + len(b)] = b

    put(0, "<i4", 348)
    h[38:39] = b"r"
    put(40, "<i2", 3, *arr.shape, 1, 1, 1, 1)
    put(70, "<i2", code, bits)
    put(76, "<f4", 1.0, *spacing, 1, 1, 1, 1)
    put(108, "<f4", 352.0)
    put(112, "<f4", *scl)
    h[123] = 2  # mm
    d = descrip.encode()[:79]
    h[148 : 148 + len(d)] = d
    put(252, "<i2", 1, 1)  # qform, sform: scanner
    put(256, "<f4", 0.0, 0.0, 0.0, *origin)
    put(
        280,
        "<f4",
        spacing[0],
        0,
        0,
        origin[0],
        0,
        spacing[1],
        0,
        origin[1],
        0,
        0,
        spacing[2],
        origin[2],
    )
    h[344:348] = b"n+1\0"
    with gzip.GzipFile(path, "wb", compresslevel=6, mtime=0) as f:
        f.write(bytes(h))
        f.write(np.asfortranarray(arr).tobytes(order="F"))


@dataclass
class ChestLabels:
    labels: np.ndarray  # (nx, ny, nz) uint16, CT frame
    origin_mm: np.ndarray  # center of voxel 0
    spacing_mm: float
    names: dict  # label id -> name
    parts: dict  # label id -> chest part name / HEART / LEFT_BLOOD / RIGHT_BLOOD
    manifest: dict

    def index(self, p_ct_mm):
        """nearest voxel index (n, 3) and whether it lies in the volume."""
        ix = np.rint((np.asarray(p_ct_mm, float) - self.origin_mm) / self.spacing_mm).astype(
            np.int64
        )
        inside = np.all((ix >= 0) & (ix < np.array(self.labels.shape)), axis=-1)
        return np.clip(ix, 0, np.array(self.labels.shape) - 1), inside

    def sha256(self) -> str:
        return self.manifest["decoded_sha256"]


def decoded_sha256(labels: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(labels, dtype="<u2").tobytes()).hexdigest()


def pack(
    labels, origin_mm, spacing_mm, names, parts, package_dir: Path, extra: dict, subject="s0011"
) -> dict:
    """write the package; ``names`` / ``parts``: {label id: str} for every id present;
    ``subject``: the CADS chest whose CT frame the grid is in."""
    package_dir = Path(package_dir)
    package_dir.mkdir(parents=True, exist_ok=True)
    labels = np.asarray(labels, np.uint16)
    present = sorted(int(v) for v in np.unique(labels))
    missing = [k for k in present if k not in names or k not in parts]
    if missing:
        raise ValueError(f"labels without name/part: {missing}")
    write_nii(
        package_dir / PAYLOAD,
        labels,
        np.asarray(origin_mm, float),
        (spacing_mm,) * 3,
        f"{subject} chest labels, connected vessels",
    )
    table = {str(k): {"name": names[k], "part": parts[k]} for k in present}
    (package_dir / TABLE).write_text(json.dumps(table, indent=1) + "\n")
    manifest = {
        "format": FORMAT,
        "payload": PAYLOAD,
        "payload_sha256": file_sha256(package_dir / PAYLOAD),
        "table_sha256": file_sha256(package_dir / TABLE),
        "decoded_sha256": decoded_sha256(labels),
        "grid": {
            "shape": list(labels.shape),
            "spacing_mm": float(spacing_mm),
            "origin_mm": [float(v) for v in origin_mm],
            "frame": f"CADS {subject} CT frame, RAS mm (chest-fit NIfTIs); origin = voxel 0 centre",
        },
        **extra,
    }
    (package_dir / MANIFEST).write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


def _contiguous_labels(array):
    """Copy NIfTI's Fortran layout in cache-sized tiles without changing values."""
    if array.ndim != 3 or array.flags.c_contiguous:
        return np.ascontiguousarray(array, dtype=np.uint16)
    labels = np.empty(array.shape, dtype=np.uint16, order="C")
    for x in range(0, array.shape[0], 32):
        for y in range(0, array.shape[1], 32):
            for z in range(0, array.shape[2], 32):
                block = np.s_[x : x + 32, y : y + 32, z : z + 32]
                labels[block] = array[block]
    return labels


def _read_labels(package_dir, man):
    arr, origin, spacing = read_nii(package_dir / PAYLOAD)
    grid = man["grid"]
    if (
        arr.dtype != np.uint16
        or list(arr.shape) != grid["shape"]
        or not np.array_equal(origin, np.asarray(grid["origin_mm"], dtype=np.float32))
        or not np.array_equal(spacing, np.full(3, grid["spacing_mm"], dtype=np.float32))
    ):
        raise ValueError(f"{package_dir}: label grid differs from the manifest")
    return _contiguous_labels(arr), origin, spacing


def _manifest_table(package_dir):
    man = json.loads((package_dir / MANIFEST).read_text())
    if man.get("format") != FORMAT:
        raise ValueError(f"{package_dir}: format {man.get('format')!r}, expected {FORMAT!r}")
    return man, json.loads((package_dir / TABLE).read_text())


def load(package_dir: Path) -> ChestLabels:
    package_dir = Path(package_dir)
    man, table = _manifest_table(package_dir)
    labels, origin, spacing = _read_labels(package_dir, man)
    return ChestLabels(
        labels,
        origin,
        float(spacing[0]),
        {int(k): v["name"] for k, v in table.items()},
        {int(k): v["part"] for k, v in table.items()},
        man,
    )


class DeferredChestLabels(ChestLabels):
    """Package metadata now; voxels decoded and checked only for a consumer of them."""

    def __init__(self, package_dir):
        self.package_dir = Path(package_dir)
        self.manifest, table = _manifest_table(self.package_dir)
        grid = self.manifest["grid"]
        # The grid is declared in FP32 NIfTI values, which decoding verifies exactly.
        self.origin_mm = np.asarray(grid["origin_mm"], dtype=np.float32).astype(float)
        self.spacing_mm = float(np.float32(grid["spacing_mm"]))
        self.names = {int(k): v["name"] for k, v in table.items()}
        self.parts = {int(k): v["part"] for k, v in table.items()}
        self._labels = None

    @property
    def labels(self):
        if self._labels is None:
            self._labels, _, _ = _read_labels(self.package_dir, self.manifest)
        return self._labels
