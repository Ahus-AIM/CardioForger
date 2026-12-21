"""Input adapters: segmentation volumes of several schemas -> one canonical label map.

The canonical map lives on an isotropic grid in right-handed RAS world millimetres
(x to the patient's right, y anterior, z superior) as ``LabelVolume``. A schema is a
table from source values to ``Canon`` classes (``SCHEMAS``); NIfTI reading is a small
own reader (no nibabel) that recovers the sform/qform affine and reorients to RAS.
"""

from __future__ import annotations

import enum
import gzip
import os
import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import scipy.ndimage as ndi

from cardioforger.core.hashing import file_sha256

from . import edt_cuda


class Canon(enum.IntEnum):
    """Canonical classes. Blood pools carry the cavity they belong to."""

    BACKGROUND = 0
    LV_MYO = 1
    LV = 2
    RV = 3
    LA = 4
    RA = 5
    AORTA = 6
    PA = 7
    PV = 8  # pulmonary veins (blood, open into the LA)
    LAA = 9  # left atrial appendage (blood, part of the LA cavity)
    SVC = 10  # superior vena cava (blood, opens into the RA); TotalSegmentator `total` only
    IVC = 11  # inferior vena cava (blood, opens into the RA); TotalSegmentator `total` only


REQUIRED_CLASSES = (Canon.LV_MYO, Canon.LV, Canon.RV, Canon.LA, Canon.RA, Canon.AORTA, Canon.PA)


def _lut_apply(mapping: dict[int, Canon], source: np.ndarray) -> np.ndarray:
    lut = np.zeros(max(256, int(max(mapping)) + 1), np.uint8)
    for value, canon in mapping.items():
        lut[value] = int(canon)
    if source.dtype == np.uint8:
        # Network layers are byte-valued and NIfTI stores axis 0 fastest.
        # Map every possible byte in storage order, including dropped IDs.
        return lut[source]
    out = np.zeros(source.shape, np.uint8)
    valid = (source >= 0) & (source < len(lut))
    out[valid] = lut[source[valid]]
    return out


@dataclass(frozen=True)
class Schema:
    """Source value -> canonical class tables; values not listed are dropped (background).

    ``layers`` is a tuple of (file stem or None, mapping). A schema with one layer reads a
    single segmentation file; a multi-file schema reads ``<directory>/<stem>.nii.gz`` per layer.
    Where layers overlap, the earlier layer wins: later layers only fill voxels that are still
    background.
    """

    name: str
    layers: tuple[tuple[str | None, dict[int, Canon]], ...]
    description: str
    verified: bool = False  # True only where the mapping was checked against data in this repo
    missing: tuple[Canon, ...] = ()  # canonical classes this schema cannot provide

    @property
    def mapping(self) -> dict[int, Canon]:
        out: dict[int, Canon] = {}
        for _stem, m in self.layers:
            out.update(m)
        return out

    @property
    def files(self) -> tuple[str, ...]:
        return tuple(stem for stem, _ in self.layers if stem)

    def apply(self, source: np.ndarray, layer: int = 0) -> np.ndarray:
        return _lut_apply(self.layers[layer][1], source)


SCHEMAS: dict[str, Schema] = {
    "canonical_native": Schema(
        "canonical_native",
        ((None, {int(label): label for label in Canon if label}),),
        "Canonical cardiac class IDs on the native CT grid.",
        verified=True,
    ),
    # Default: TotalSegmentator, two files per case. heartchambers_highres supplies the
    # chambers, the LV myocardium, aorta and PA (ids 1-7 identical to STACOM 1-7); `total`
    # (roi_subset run) supplies what highres lacks: pulmonary veins (53), left atrial
    # appendage (61), superior (62) and inferior (63) vena cava. total's `heart` (51) and
    # `aorta` (52) are not used. Precedence: highres wins wherever it labels a voxel (so the
    # IVC and the appendage only fill voxels highres leaves empty; the parts that highres
    # already puts into RA/LA are blood of the same cavity anyway).
    "totalsegmentator": Schema(
        "totalsegmentator",
        (
            (
                "heartchambers_highres",
                {
                    1: Canon.LV_MYO,
                    2: Canon.LA,
                    3: Canon.LV,
                    4: Canon.RA,
                    5: Canon.RV,
                    6: Canon.AORTA,
                    7: Canon.PA,
                },
            ),
            ("total", {53: Canon.PV, 61: Canon.LAA, 62: Canon.SVC, 63: Canon.IVC}),
        ),
        "TotalSegmentator heartchambers_highres + total (roi_subset).",
        verified=True,
    ),
    "stacom": Schema(
        "stacom",
        (
            (
                None,
                {
                    1: Canon.LV_MYO,
                    2: Canon.LA,
                    3: Canon.LV,
                    4: Canon.RA,
                    5: Canon.RV,
                    6: Canon.AORTA,
                    7: Canon.PA,
                    8: Canon.LAA,
                    # 9 coronary arteries: ignored (dropped)
                    10: Canon.PV,
                },
            ),
        ),
        "STACOM2025 / ImageCAS label maps (info/readme.txt of the dataset); no vena cavae.",
        verified=True,
        missing=(Canon.SVC, Canon.IVC),
    ),
    # Not checked against data here: CADS lacks aorta, veins and appendage.
    "cads_553": Schema(
        "cads_553",
        (
            (
                None,
                {3: Canon.LV_MYO, 4: Canon.LA, 5: Canon.LV, 6: Canon.RA, 7: Canon.RV, 8: Canon.PA},
            ),
        ),
        "CADS group 553 (myocardium 3, LA 4, LV 5, RA 6, RV 7, PA 8).",
        missing=(Canon.AORTA, Canon.PV, Canon.LAA, Canon.SVC, Canon.IVC),
    ),
}

DEFAULT_SCHEMA = "totalsegmentator"

STACOM_ENVIRONMENT_VARIABLE = "CT_MESH_STACOM_ROOT"


class StacomRootMissing(RuntimeError):
    """A stage that reads the raw STACOM2025/ImageCAS CT or label maps ran without their root."""


def stacom_root(root: Path | str | None = None) -> Path:
    """The dataset root (``images/``, ``segmentations/``): ``root`` or ``$CT_MESH_STACOM_ROOT``.

    The dataset is external and never in the repository; only the stages from the CT volume
    (labels, morph fit, segmentation) need it. The rebuild of the functional mesh from the
    repository's Level 1 inputs (``bootstrap/ct<N>-inputs``) does not."""
    chosen = root or os.environ.get(STACOM_ENVIRONMENT_VARIABLE)
    if not chosen:
        raise StacomRootMissing(
            "StacomRootMissing: this stage reads the external STACOM2025/ImageCAS dataset; pass "
            f"its root or set ${STACOM_ENVIRONMENT_VARIABLE} (the heart and mesh rebuild from "
            "bootstrap/ct<N>-inputs does not need it)"
        )
    return Path(chosen)


def stacom_paths(case_id: int | str, root: Path | None = None) -> dict[str, Path]:
    root = stacom_root(root)
    return {
        "segmentation": root / "segmentations" / f"{case_id}.img.nii.gz",
        "image": root / "images" / f"{case_id}.img.nii.gz",
    }


def _default_totalseg_root() -> Path:
    env = os.environ.get("CT_MESH_TOTALSEG_ROOT")
    if env:
        return Path(env)
    from cardioforger.core.artifacts import artifact_root

    return artifact_root() / "cardiac" / "ct-mesh-cohort" / "totalseg"


def totalseg_dir(case_id: int | str, root: Path | None = None) -> Path:
    """Directory of one case's TotalSegmentator outputs (``<root>/<case>/<stem>.nii.gz``)."""
    return Path(root or _default_totalseg_root()) / str(case_id)


# --------------------------------------------------------------------------------------
# NIfTI-1 reader
# --------------------------------------------------------------------------------------

_NIFTI_DTYPES = {
    2: np.uint8,
    4: np.int16,
    8: np.int32,
    16: np.float32,
    64: np.float64,
    256: np.int8,
    512: np.uint16,
    768: np.uint32,
}


def _qform_matrix(quatern, qoffset, pixdim, qfac):
    b, c, d = quatern
    a = np.sqrt(max(0.0, 1.0 - (b * b + c * c + d * d)))
    r = np.array(
        [
            [a * a + b * b - c * c - d * d, 2 * b * c - 2 * a * d, 2 * b * d + 2 * a * c],
            [2 * b * c + 2 * a * d, a * a + c * c - b * b - d * d, 2 * c * d - 2 * a * b],
            [2 * b * d - 2 * a * c, 2 * c * d + 2 * a * b, a * a + d * d - c * c - b * b],
        ]
    )
    zoom = np.array([pixdim[0], pixdim[1], pixdim[2] * (-1.0 if qfac < 0 else 1.0)])
    m = np.eye(4)
    m[:3, :3] = r * zoom
    m[:3, 3] = qoffset
    return m


@dataclass
class Nifti:
    data: np.ndarray  # voxel order as stored (i, j, k)
    affine: np.ndarray  # voxel index -> world mm in the file's declared (RAS+) convention
    affine_source: str  # "sform", "qform" or "pixdim"
    pixdim: tuple[float, float, float]
    header: dict = field(default_factory=dict)


def read_nifti(path: Path | str) -> Nifti:
    """Read a NIfTI-1 file (.nii or .nii.gz). sform wins over qform, as in the standard."""
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as fh:
        raw = fh.read()
    for order in ("<", ">"):
        if struct.unpack(order + "i", raw[:4])[0] == 348:
            break
    else:
        raise ValueError(f"{path}: not a NIfTI-1 header")
    e = order
    dim = struct.unpack(e + "8h", raw[40:56])
    datatype = struct.unpack(e + "h", raw[70:72])[0]
    pixdim = struct.unpack(e + "8f", raw[76:108])
    vox_offset = int(struct.unpack(e + "f", raw[108:112])[0])
    slope, inter = struct.unpack(e + "2f", raw[112:120])
    qform_code, sform_code = struct.unpack(e + "2h", raw[252:256])
    quatern = struct.unpack(e + "3f", raw[256:268])
    qoffset = struct.unpack(e + "3f", raw[268:280])
    srow = np.array(struct.unpack(e + "12f", raw[280:328])).reshape(3, 4)
    ndim = dim[0]
    if ndim < 3 or datatype not in _NIFTI_DTYPES:
        raise ValueError(f"{path}: unsupported dim {dim[: ndim + 1]} / datatype {datatype}")
    shape = tuple(int(v) for v in dim[1 : ndim + 1])
    dtype = np.dtype(_NIFTI_DTYPES[datatype]).newbyteorder(e)
    data = np.frombuffer(raw, dtype=dtype, count=int(np.prod(shape)), offset=vox_offset)
    data = data.reshape(shape, order="F")
    if ndim > 3:
        data = data.reshape((*shape[:3], -1), order="F")[..., 0]
    if sform_code > 0:
        affine = np.vstack([srow, [0, 0, 0, 1]])
        source = "sform"
    elif qform_code > 0:
        affine = _qform_matrix(quatern, qoffset, pixdim[1:4], pixdim[0])
        source = "qform"
    else:
        affine = np.diag([pixdim[1], pixdim[2], pixdim[3], 1.0])
        source = "pixdim"
    header = {
        "dim": list(dim[: ndim + 1]),
        "datatype": datatype,
        "scl_slope": slope,
        "scl_inter": inter,
        "qform_code": qform_code,
        "sform_code": sform_code,
    }
    return Nifti(data, affine, source, tuple(pixdim[1:4]), header)


def reorient_ras(data: np.ndarray, affine: np.ndarray, tol: float = 1e-3):
    """Permute/flip voxel axes so the affine becomes diagonal and positive (right-handed RAS).

    Returns (data_ras, spacing(3), origin(3 mm of voxel [0,0,0])). Raises for oblique
    acquisitions (off-diagonal terms above ``tol`` of the voxel size) instead of resampling.
    """
    lin = affine[:3, :3]
    axis = np.argmax(np.abs(lin), axis=0)  # world axis of every voxel axis
    if sorted(axis) != [0, 1, 2]:
        raise ValueError("affine maps two voxel axes to one world axis")
    size = np.linalg.norm(lin, axis=0)
    off = np.abs(lin).sum(axis=0) - np.abs(lin[axis, np.arange(3)])
    if np.any(off > tol * size):
        raise ValueError(f"oblique affine not supported: {lin.tolist()}")
    out = np.moveaxis(data, [0, 1, 2], list(axis))  # voxel axis i -> world axis axis[i]
    sign = np.sign(lin[axis, np.arange(3)])
    spacing = np.zeros(3)
    origin = np.zeros(3)
    corner = affine[:3, 3].copy()
    for i in range(3):
        w = axis[i]
        spacing[w] = size[i]
        if sign[i] < 0:
            out = np.flip(out, axis=w)
            origin[w] = corner[w] + sign[i] * size[i] * (data.shape[i] - 1)
        else:
            origin[w] = corner[w]
    return np.ascontiguousarray(out), spacing, origin


# --------------------------------------------------------------------------------------
# Canonical volume
# --------------------------------------------------------------------------------------


@dataclass
class LabelVolume:
    """Canonical labels (uint8 ``Canon``) on a grid: world_mm = origin + index * spacing."""

    data: np.ndarray
    spacing: np.ndarray
    origin: np.ndarray
    info: dict = field(default_factory=dict)

    @property
    def shape(self):
        return self.data.shape

    def voxel_volume_mm3(self) -> float:
        return float(np.prod(self.spacing))

    def class_volume_ml(self, canon: Canon) -> float:
        return float((self.data == int(canon)).sum() * self.voxel_volume_mm3() * 1e-3)

    def world(self, index) -> np.ndarray:
        return self.origin + np.asarray(index, float) * self.spacing


def load_segmentation(path: Path | str, schema: str = DEFAULT_SCHEMA) -> tuple[LabelVolume, dict]:
    """Read a segmentation (file, or directory for multi-file schemas) into canonical RAS."""
    sch = SCHEMAS[schema]
    path = Path(path)
    sources = []
    if sch.files:
        sources.extend((stem, path / f"{stem}.nii.gz") for stem in sch.files)
    else:
        sources.append((None, path))
    canon = None
    present: dict[str, list[int]] = {}
    dropped: dict[str, list[int]] = {}
    base = None
    files = {}
    for layer, (stem, file) in enumerate(sources):
        nii = read_nifti(file)
        if base is None:
            base = nii
        elif nii.data.shape != base.data.shape or not np.allclose(
            nii.affine, base.affine, atol=1e-4
        ):
            raise ValueError(f"{file}: grid differs from {sources[0][1]}")
        source = np.asarray(nii.data)
        if not np.issubdtype(source.dtype, np.integer):
            rounded = np.rint(source)
            if np.abs(source - rounded).max() > 1e-3:
                raise ValueError("segmentation holds non-integer values")
            source = rounded.astype(np.int64)
        layer_canon = sch.apply(source, layer)
        canon = layer_canon if canon is None else np.where(canon == 0, layer_canon, canon)
        key = stem or "segmentation"
        present[key] = sorted(int(v) for v in np.unique(source))
        dropped[key] = sorted(set(present[key]) - set(sch.layers[layer][1]) - {0})
        files[key] = {"path": str(file), "sha256": file_sha256(file)}
    data, spacing, origin = reorient_ras(canon, base.affine)
    info = {
        "schema": sch.name,
        "schema_verified": sch.verified,
        "files": files,
        "source_values_present": present,
        "source_values_dropped": dropped,
        "affine_source": base.affine_source,
        "affine": base.affine.tolist(),
        "header": base.header,
        "shape_ras": list(data.shape),
        "spacing_mm": spacing.tolist(),
        "origin_ras_mm": origin.tolist(),
        "missing_classes": [c.name for c in sch.missing],
    }
    return LabelVolume(data, spacing, origin, info), info


def occupied_bounds(mask: np.ndarray):
    """Return inclusive voxel bounds using projections rather than foreground coordinates."""
    axes = [
        np.flatnonzero(mask.any(axis=tuple(other for other in range(3) if other != axis)))
        for axis in range(3)
    ]
    if not len(axes[0]):
        return None
    return np.array([indices[0] for indices in axes]), np.array([indices[-1] for indices in axes])


def crop_to_heart(
    vol: LabelVolume, margin_mm: float = 45.0, keep: np.ndarray | None = None
) -> LabelVolume:
    """Crop to the cardiac chambers plus a margin (room for the vessel truncation length).

    ``keep`` (boolean, shape of ``vol.data``): voxels the box must also contain (the longer
    aorta of ``aorta_path_mask``); the margin applies to the chambers only."""
    core = np.isin(
        vol.data,
        [int(c) for c in (Canon.LV_MYO, Canon.LV, Canon.RV, Canon.LA, Canon.RA)],
    )
    bounds = occupied_bounds(core)
    if bounds is None:
        raise ValueError("Cannot crop a target without a cardiac chamber or myocardium label")
    m = np.ceil(margin_mm / vol.spacing).astype(int)
    lo, hi = bounds
    lo, hi = lo - m, hi + 1 + m
    if keep is not None and (kept := occupied_bounds(keep)) is not None:
        lo = np.minimum(lo, kept[0] - 2)
        hi = np.maximum(hi, kept[1] + 3)
    lo = np.maximum(lo, 0)
    hi = np.minimum(hi, vol.shape)
    sl = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi, strict=True))
    return LabelVolume(
        np.ascontiguousarray(vol.data[sl]),
        vol.spacing.copy(),
        vol.origin + lo * vol.spacing,
        {**vol.info, "crop_lo_voxel": lo.tolist(), "crop_hi_voxel": hi.tolist()},
    )


def aorta_path_mask(vol: LabelVolume, length_mm: float, coarse_mm: float = 1.5) -> np.ndarray:
    """Aorta voxels within ``length_mm`` of vessel path length from the LV (coarse 1.5 mm grid).

    The aorta component that touches the LV is walked from its contact with the ventricular
    blood; a separate descending aorta (STACOM label 6 holds one) is not reached. The result is
    the box the crop must keep so that a longer aorta (``--aorta-extent scan``) is not cut by it."""
    from .walls import geodesic_distance

    aorta = vol.data == int(Canon.AORTA)
    lv = vol.data == int(Canon.LV)
    out = np.zeros(vol.data.shape, bool)
    if not aorta.any() or not lv.any():
        return out
    st = np.maximum(1, np.round(coarse_mm / vol.spacing).astype(int))
    sl = tuple(slice(None, None, int(k)) for k in st)
    ca = aorta[sl]
    h = float(np.mean(vol.spacing * st))
    contact = ca & ndi.binary_dilation(lv[sl], iterations=2)
    if not contact.any():
        return out
    path = geodesic_distance(ca, contact, h)
    near = np.isfinite(path) & (path <= length_mm)
    coarse_idx = np.argwhere(near)
    if len(coarse_idx) == 0:
        return out
    full = coarse_idx * st
    for off in np.ndindex(*[int(k) for k in st]):
        ok = full + np.array(off)
        ok = ok[np.all(ok < np.array(vol.data.shape), axis=1)]
        out[tuple(ok.T)] = True
    return out & aorta


def resample_isotropic(vol: LabelVolume, h_mm: float) -> LabelVolume:
    """Label resampling to an h_mm cube grid: area-averaged class indicators, then argmax.

    Voxel centers are preserved at the grid origin; the grid covers the same extent.
    """
    boxes = ndi.find_objects(vol.data, max_label=int(max(Canon)))
    extent = (np.asarray(vol.shape) - 1) * vol.spacing
    new_shape = np.floor(extent / h_mm).astype(int) + 1
    # output voxel o sits at world origin + o*h; its index in the source grid
    scale = h_mm / vol.spacing
    best = np.zeros(tuple(new_shape), np.float32)
    out = np.zeros(tuple(new_shape), np.uint8)
    footprint = np.maximum(np.rint(scale).astype(int), 1)
    # ``uniform_filter`` of an even size f averages source voxels i-f/2 .. i+f/2-1: it is centered
    # half a voxel below i, so its value at i belongs to position i - 0.5. The value centered on
    # source index x is read at x + 0.5 on every axis with an even footprint (odd ones are centered).
    half_voxel = np.where(footprint % 2 == 0, 0.5, 0.0)
    axes = [np.arange(n) * s + o for n, s, o in zip(new_shape, scale, half_voxel, strict=True)]
    # Background competes everywhere and wins ties. Other classes have finite
    # support: half a filter width and one more sample for linear interpolation.
    # Keep the global sample positions, even when a box meets an image face.
    for c in Canon:
        if c == Canon.BACKGROUND:
            source = tuple(slice(0, n) for n in vol.shape)
        else:
            box = boxes[c - 1]
            if box is None:
                continue
            source = tuple(
                slice(max(0, edge.start - pad), min(n, edge.stop + pad))
                for edge, pad, n in zip(box, footprint // 2 + 1, vol.shape, strict=True)
            )
        target = tuple(
            slice(axis.searchsorted(edge.start), axis.searchsorted(edge.stop))
            for edge, axis in zip(source, axes, strict=True)
        )
        coords = np.stack(
            np.meshgrid(
                *[
                    axis[dest] - edge.start
                    for edge, axis, dest in zip(source, axes, target, strict=True)
                ],
                indexing="ij",
            )
        )
        field_ = (vol.data[source] == c).astype(np.float32)
        if np.any(footprint > 1):
            ndi.uniform_filter(field_, size=tuple(footprint), mode="nearest", output=field_)
        value = ndi.map_coordinates(field_, coords, order=1, mode="nearest")
        take = value > best[target]
        best[target][take] = value[take]
        out[target][take] = c
    return LabelVolume(out, np.full(3, float(h_mm)), vol.origin.copy(), dict(vol.info))


def _largest(mask: np.ndarray, keep_fraction: float = 0.0, min_voxels: int = 1) -> np.ndarray:
    lab, n = ndi.label(mask)
    if n <= 1:
        return mask
    sizes = np.bincount(lab.ravel())[1:]
    keep = np.flatnonzero((sizes >= keep_fraction * sizes.max()) & (sizes >= min_voxels)) + 1
    return np.isin(lab, keep)


def clean_canonical(vol: LabelVolume, *, edt_device="cpu") -> tuple[LabelVolume, dict]:
    """Remove isolated fragments (no per-case tuning): each class keeps its dominant component.

    Cleaning drops only voxels that are far from the structure they belong to; vein and
    appendage fragments are kept when they touch the left atrium. Returns the cleaned
    volume and a report of the removed volumes (mL).
    """
    data = vol.data.copy()
    vv = vol.voxel_volume_mm3() * 1e-3
    removed = {}
    struct26 = ndi.generate_binary_structure(3, 3)
    for c in (Canon.LV_MYO, Canon.LV, Canon.RV, Canon.LA, Canon.RA, Canon.AORTA, Canon.PA):
        m = data == int(c)
        if not m.any():
            continue
        frac = 0.05 if c == Canon.LV_MYO else 0.0
        keep = _largest(m, keep_fraction=frac)
        drop = m & ~keep
        removed[c.name] = float(drop.sum() * vv)
        data[drop] = 0
    la = data == int(Canon.LA)
    near_la = ndi.binary_dilation(la, structure=struct26, iterations=3)
    # TotalSegmentator's veins stop 1-3 mm short of the atrial label: the background between
    # a vein and its atrium (within bridge_mm of both) becomes vein
    bridge_mm = 4.0
    bridged = {}
    for c, target in (
        (Canon.PV, (Canon.LA, Canon.LAA)),
        (Canon.SVC, (Canon.RA,)),
        (Canon.IVC, (Canon.RA,)),
    ):
        vein = data == int(c)
        pool = np.isin(data, [int(t) for t in target])
        if not vein.any() or not pool.any():
            continue
        d_vein = edt_cuda.distance_transform_edt(~vein, vol.spacing, device=edt_device)
        d_pool = edt_cuda.distance_transform_edt(~pool, vol.spacing, device=edt_device)
        fill = (data == 0) & (d_vein <= bridge_mm) & (d_pool <= bridge_mm)
        data[fill] = int(c)
        bridged[c.name] = float(fill.sum() * vv)
    removed["bridged_gap_ml"] = bridged
    ra = data == int(Canon.RA)
    near_ra = ndi.binary_dilation(ra, structure=struct26, iterations=3)
    for c, near in (
        (Canon.PV, near_la),
        (Canon.LAA, near_la),
        (Canon.SVC, near_ra),
        (Canon.IVC, near_ra),
    ):
        m = data == int(c)
        if not m.any():
            continue
        lab, _n = ndi.label(m)
        touching = np.unique(lab[near & m])
        keep = np.isin(lab, touching[touching > 0])
        removed[c.name] = float((m & ~keep).sum() * vv)
        data[m & ~keep] = 0
    return LabelVolume(data, vol.spacing, vol.origin, vol.info), removed


# --------------------------------------------------------------------------------------
# Input coverage QC: how each structure meets the scan border (before any meshing)
# --------------------------------------------------------------------------------------

FACE_NAMES = (
    "left",
    "right",
    "posterior",
    "anterior",
    "inferior",
    "superior",
)  # RAS x-,x+,y-,y+,z-,z+


@dataclass
class CoverageRules:
    """Clearances (mm) between structures and the scan border.

    ``body_margin_mm``: ventricles, atrial bodies (LAA included) and the LV myocardium must lie
    this far inside the field of view. The synthesised wall around blood is at most 4.0 mm
    (RV), the pool smoothing reaches 0.84 mm and the vessel-border cut works at 8 mm, so the
    wall and its smoothed surface need 4 + 1 = 5 mm; the pad (a 9 mm offset of the
    epicardium) is built outside the scan and needs nothing.

    ``root_margin_mm`` over the root zone (arterial blood within ``root_zone_mm`` of vessel
    path length from the ventricular blood: ring axial 4 mm plus 6 mm of root): root wall
    3.5 mm, plus ring radial 3 mm, plus 1.5 mm = 8 mm.

    Great vessels and veins may leave the field of view. They need a stub: the extent
    (distance from the connected chamber) of vessel blood that stays at least
    ``stub_clearance_mm`` (the vessel border cut) from the border, measured as vessel path
    length from the chamber contact.

    Adaptations instead of rejection: the pulmonary artery has no root-zone clearance rule; its
    root is cut as short as the field of view requires down to ``pa_stub_min_mm`` above the valve
    (ring axial 4 mm + one lumen radius of about 13 mm for a straight round outlet section + 3 mm
    wall; the existing mesh has 50 mm). When only the left atrial appendage lacks the body
    margin, its tip is clipped on the margin planes and closed as wall (``clip_appendage_tip``)
    as long as at most ``laa_clip_max_fraction`` of its volume is removed.
    """

    body_margin_mm: float = 5.0
    root_margin_mm: float = 8.0
    root_zone_mm: float = 10.0
    stub_clearance_mm: float = 5.0
    stub_min_mm: float = 15.0
    pa_stub_min_mm: float = 20.0
    vein_stub_min_mm: float = 10.0
    laa_clip_max_fraction: float = 0.6
    coarse_mm: float = 1.5

    def as_dict(self) -> dict:
        return {k: float(getattr(self, k)) for k in self.__dataclass_fields__}


def _face_clearance(lo_idx: np.ndarray, hi_idx: np.ndarray, shape, spacing) -> dict:
    """Distance (mm) of the extreme voxel faces to the six volume faces."""
    shape = np.asarray(shape)
    sp = np.asarray(spacing, float)
    out = {}
    for a in range(3):
        out[FACE_NAMES[2 * a]] = float(lo_idx[a] * sp[a])
        out[FACE_NAMES[2 * a + 1]] = float((shape[a] - 1 - hi_idx[a]) * sp[a])
    return out


def _border_surface_fraction(mask: np.ndarray, spacing, stride) -> float:
    """Share of the structure's surface area that lies on the volume border."""
    st = np.broadcast_to(np.asarray(stride, int), (3,))
    m = mask[:: st[0], :: st[1], :: st[2]]
    sp = np.asarray(spacing, float) * st
    area = [sp[1] * sp[2], sp[0] * sp[2], sp[0] * sp[1]]
    total = border = 0.0
    for a in range(3):
        d = np.diff(m.astype(np.int8), axis=a)
        total += float(np.count_nonzero(d)) * area[a]
        for face in (0, -1):
            n = float(np.take(m, face, axis=a).sum()) * area[a]
            border += n
            total += n
    return border / total if total > 0 else 0.0


def _laa_clip_mask(vol: LabelVolume, margin_mm: float) -> np.ndarray:
    """LAA voxels closer than ``margin_mm`` to a face of the volume."""
    laa = vol.data == int(Canon.LAA)
    clip = np.zeros(laa.shape, bool)
    for a in range(3):
        k = int(np.ceil(margin_mm / float(vol.spacing[a])))
        lo = [slice(None)] * 3
        hi = [slice(None)] * 3
        lo[a] = slice(0, k)
        hi[a] = slice(max(laa.shape[a] - k, 0), None)
        clip[tuple(lo)] = True
        clip[tuple(hi)] = True
    return laa & clip


def laa_clip_summary(vol: LabelVolume, margin_mm: float) -> dict:
    laa = int((vol.data == int(Canon.LAA)).sum())
    cut = int(_laa_clip_mask(vol, margin_mm).sum())
    vv = vol.voxel_volume_mm3() * 1e-3
    return {
        "margin_mm": margin_mm,
        "removed_ml": cut * vv,
        "laa_ml": laa * vv,
        "removed_fraction": cut / max(laa, 1),
    }


def clip_appendage_tip(vol: LabelVolume, margin_mm: float) -> tuple[LabelVolume, dict]:
    """Clip the appendage on the margin planes of the volume (the LA body is never touched)."""
    summary = laa_clip_summary(vol, margin_mm)
    data = vol.data.copy()
    data[_laa_clip_mask(vol, margin_mm)] = 0
    return LabelVolume(data, vol.spacing, vol.origin, vol.info), summary


def input_coverage(vol: LabelVolume, rules: CoverageRules | None = None, missing=()) -> dict:
    """Measure how each structure meets the border; list the structures that violate the rules.

    ``vol`` is the native (uncropped) canonical volume. ``missing`` names classes the schema
    does not provide (they are not required). The result has ``rejected`` and ``reasons``
    (structure, rule, face and the missing millimetres).
    """
    rules = rules or CoverageRules()
    spacing = vol.spacing
    shape = np.array(vol.shape)
    stride_ax = np.maximum(1, np.round(rules.coarse_mm / spacing).astype(int))
    structures: dict = {}
    reasons: list[dict] = []

    def describe(m, required_mm=None):
        n = int(m.sum())
        if n == 0:
            return {"voxels": 0, "present": False}, None
        lo, hi = occupied_bounds(m)
        clear = _face_clearance(lo, hi, shape, spacing)
        faces = {}
        for a in range(3):
            faces[FACE_NAMES[2 * a]] = int(np.take(m, 0, axis=a).sum())
            faces[FACE_NAMES[2 * a + 1]] = int(np.take(m, -1, axis=a).sum())
        face = min(clear, key=clear.get)
        rec = {
            "voxels": n,
            "present": True,
            "volume_ml": float(n * np.prod(spacing) * 1e-3),
            "face_voxels": faces,
            "face_clearance_mm": clear,
            "min_clearance_mm": clear[face],
            "limiting_face": face,
            "border_surface_fraction": _border_surface_fraction(m, spacing, stride_ax),
        }
        if required_mm is not None:
            rec["required_mm"] = required_mm
            rec["short_by_mm"] = float(max(0.0, required_mm - clear[face]))
        return rec, (lo, hi)

    adaptations: dict = {}
    for label in (Canon.LV_MYO, Canon.LV, Canon.RV, Canon.LA, Canon.RA, Canon.LAA):
        if label == Canon.LAA and label in missing:
            continue
        name = label.name
        m = vol.data == label
        rec, _ = describe(m, rules.body_margin_mm)
        if label == Canon.LAA and not rec["present"]:
            continue
        structures[name] = rec
        if not rec["present"]:
            reasons.append({"structure": name, "rule": "absent", "short_by_mm": None})
        elif name == "LAA" and rec["short_by_mm"] > 0:
            clip = laa_clip_summary(vol, rules.body_margin_mm)
            adaptations["laa_clip"] = clip
            rec["clip"] = clip
            if clip["removed_fraction"] > rules.laa_clip_max_fraction:
                reasons.append(
                    {
                        "structure": "LAA",
                        "rule": "appendage_clip",
                        "face": rec["limiting_face"],
                        "clearance_mm": rec["min_clearance_mm"],
                        "required_mm": rules.body_margin_mm,
                        "removed_fraction": clip["removed_fraction"],
                        "short_by_mm": rec["short_by_mm"],
                    }
                )
        elif rec["short_by_mm"] > 0:
            reasons.append(
                {
                    "structure": name,
                    "rule": "body_margin",
                    "face": rec["limiting_face"],
                    "clearance_mm": rec["min_clearance_mm"],
                    "required_mm": rules.body_margin_mm,
                    "short_by_mm": rec["short_by_mm"],
                }
            )

    # --- coarse grid: block-any pooling, conservative clearances of the blocks
    from .walls import geodesic_distance

    def coarse(m):
        pad = [(0, int((-n) % k)) for n, k in zip(m.shape, stride_ax, strict=True)]
        p = np.pad(m, pad)
        s = p.shape
        k = stride_ax
        return p.reshape(s[0] // k[0], k[0], s[1] // k[1], k[1], s[2] // k[2], k[2]).any(
            axis=(1, 3, 5)
        )

    cs = spacing * stride_ax
    h = float(cs.mean())
    cshape = (shape + stride_ax - 1) // stride_ax
    pairs = (
        (Canon.AORTA, Canon.LV, rules.stub_min_mm, "AORTA"),
        (Canon.PA, Canon.RV, rules.pa_stub_min_mm, "PA"),
        (Canon.PV, Canon.LA, rules.vein_stub_min_mm, "PV"),
        (Canon.SVC, Canon.RA, rules.stub_min_mm, "SVC"),
        (Canon.IVC, Canon.RA, rules.stub_min_mm, "IVC"),
    )
    for vessel, chamber, stub_min, name in pairs:
        if vessel in missing:
            structures[name] = {"present": None, "note": "class not provided by the schema"}
            continue
        m = vol.data == vessel
        rec, bounds = describe(m)
        structures[name] = rec
        if not rec["present"]:
            reasons.append({"structure": name, "rule": "absent", "short_by_mm": None})
            continue
        # Preserve the full-volume pooling lattice. One coarse-cell halo
        # retains source contact with the neighboring chamber.
        lo, hi = bounds
        start = np.maximum(lo // stride_ax - 1, 0)
        stop = np.minimum(hi // stride_ax + 2, cshape)
        roi = tuple(
            slice(int(a), int(b))
            for a, b in zip(start * stride_ax, np.minimum(stop * stride_ax, shape), strict=True)
        )
        cm = coarse(m[roi])
        contact = cm & ndi.binary_dilation(coarse(vol.data[roi] == chamber), iterations=1)
        clearance = [
            np.minimum(blocks * k * pitch, np.maximum((size - (blocks + 1) * k) * pitch, 0.0))
            for blocks, k, pitch, size in zip(
                (np.arange(a, b) for a, b in zip(start, stop, strict=True)),
                stride_ax,
                spacing,
                shape,
                strict=True,
            )
        ]
        c0, c1, c2 = np.ix_(*clearance)
        clear = np.minimum(np.minimum(c0, c1), c2)
        touches = any(v > 0 for v in rec["face_voxels"].values())
        rec["touches_border"] = bool(touches)
        usable = cm & (clear >= rules.stub_clearance_mm)
        upath = geodesic_distance(usable, contact & usable, h)
        extent = float(upath[np.isfinite(upath)].max()) if np.isfinite(upath).any() else 0.0
        rec["stub_extent_mm"] = extent
        rec["stub_required_mm"] = stub_min
        if vessel is Canon.AORTA:
            path = geodesic_distance(cm, contact, h)
            zone = cm & (path <= rules.root_zone_mm)
            zc = float(clear[zone].min()) if zone.any() else 0.0
            rec["root_zone_clearance_mm"] = zc
            rec["root_required_mm"] = rules.root_margin_mm
            rec["root_short_by_mm"] = float(max(0.0, rules.root_margin_mm - zc))
            if rec["root_short_by_mm"] > 0:
                reasons.append(
                    {
                        "structure": f"{name}_root",
                        "rule": "root_margin",
                        "clearance_mm": zc,
                        "required_mm": rules.root_margin_mm,
                        "short_by_mm": rec["root_short_by_mm"],
                    }
                )
        if vessel is Canon.PA:
            adaptations["pa_length_mm"] = min(extent, 30.0)  # cut_pulmonary default 30 mm
            adaptations["pa_usable_extent_mm"] = extent
        if touches and extent < stub_min:
            rec["stub_short_by_mm"] = stub_min - extent
            reasons.append(
                {
                    "structure": f"{name}_stub",
                    "rule": "vessel_stub",
                    "extent_mm": extent,
                    "required_mm": stub_min,
                    "short_by_mm": stub_min - extent,
                }
            )
    worst = max(
        reasons,
        key=lambda r: np.inf if r["short_by_mm"] is None else r["short_by_mm"],
        default=None,
    )
    return {
        "rules": rules.as_dict(),
        "grid": {
            "shape": shape.tolist(),
            "spacing_mm": spacing.tolist(),
            "coarse_stride": stride_ax.tolist(),
        },
        "structures": structures,
        "rejected": bool(reasons),
        "reasons": reasons,
        "adaptations": adaptations,
        "limiting_structure": worst["structure"] if worst else None,
    }
