"""Vessel bodies ``vessel-body-v1``: the lumen shape of a vessel system as a smooth signed distance.

A body is the signed distance (mm, negative inside) to the lumen surface of one vessel system,
stored as float16 on a regular grid in the chest frame (voxel centers at ``origin_mm + index *
spacing_mm``, C order, z fastest) over the bounding box of the lumen plus a margin, clamped to
``+-band_mm``. The band must hold the thickest wall plus the interpolation and the radius scale
a deformation may apply: the default 5 mm covers a 2 mm aorta wall scaled by 1.5 with 2 mm to
spare; a distance read from a body is exact only inside the band and saturates at the band
(times the local scale after a deformation). float16 keeps 0.004 mm resolution at 5 mm.

The body is built from a boolean label mask on a CT grid: the mask is opened by one voxel (parts
under about three voxels across are not body and come back as the residual mask, to stay
analytic in the vessel graph), its indicator is smoothed by a Gaussian exactly as the chest
field smooths class indicators (``chest_field.smoothed_top_two``), resampled trilinearly to the
body grid, and the 0.5 level set is turned into a true signed distance inside the band: the
distance of every voxel within the band to the triangles of the level surface (marching
tetrahedra on the body grid), signed by the field.

On disk a directory holds ``vessel-body.json`` and one ``<system>.npy`` per body. The manifest
records, per body, the grid, spacing, band, vessels it represents and the sha256 of the array
file, and the checksum of the vessel graph the bodies belong to (``arrays_sha256`` of its
manifest). ``load_bodies`` verifies both; arrays can be memory-mapped.
"""

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage
from scipy.spatial import cKDTree

from cardioforger.anatomy.chest_field import _convolve_axis
from cardioforger.anatomy.vessel_graph import SYSTEMS, VesselGraph
from cardioforger.anatomy.vessel_surface import _CORNER, _march
from cardioforger.core.hashing import sha256_arrays

FORMAT = "vessel-body-v1"
MANIFEST_FILE = "vessel-body.json"
BAND_MM = 5.0
SPACING_MM = 0.75
SIGMA_MM = 1.0
THIN_VOXELS = 1
MIN_RESIDUAL_VOXELS = 3
NEIGHBOURS = 32
QUERY_CHUNK = 120_000
MIN_PLANE_AREA2 = 4e-8


def graph_sha256(graph: VesselGraph) -> str:
    """The checksum a body set records for the graph it belongs to."""
    return sha256_arrays(graph.arrays())


def graph_identity(graph: VesselGraph) -> str:
    """Everything of a vessel graph a derived result can depend on: the node arrays and the vessel
    table (names, systems, parents), which ``graph_sha256`` leaves out. Keys of caches use this."""
    h = hashlib.sha256(graph_sha256(graph).encode())
    for v in graph.vessels:
        h.update(f"|{v.name}|{v.system}|{v.parent_vessel}".encode())
    return h.hexdigest()


@dataclass(frozen=True, eq=False)
class VesselBody:
    """Signed lumen distance (mm, negative inside) of one system on a regular chest-frame grid."""

    system: str
    vessels: tuple
    sdf: np.ndarray
    origin_mm: np.ndarray
    spacing_mm: float
    band_mm: float = BAND_MM
    provenance: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.system not in SYSTEMS:
            raise ValueError(f"unknown system {self.system!r}; expected one of {SYSTEMS}")
        if self.sdf.ndim != 3 or self.sdf.dtype != np.float16:
            raise ValueError("sdf must be a float16 array [nx,ny,nz]")
        if min(self.sdf.shape) < 2:
            raise ValueError("the body grid needs at least two voxels per axis")
        object.__setattr__(self, "vessels", tuple(self.vessels))
        object.__setattr__(self, "origin_mm", np.asarray(self.origin_mm, np.float64).reshape(3))
        if not (self.spacing_mm > 0 and self.band_mm > 0):
            raise ValueError("spacing and band must be positive")

    @property
    def shape(self):
        return tuple(int(n) for n in self.sdf.shape)

    @property
    def bounds_mm(self):
        """(lo, hi) of the voxel centers."""
        return self.origin_mm, self.origin_mm + (np.array(self.shape) - 1) * self.spacing_mm

    def sha256(self):
        return hashlib.sha256(np.ascontiguousarray(self.sdf).tobytes()).hexdigest()

    def identity(self):
        """``sha256`` of the grid together with what places and names it (system, vessels, origin,
        spacing, band, shape): two bodies with equal arrays but another frame differ. Keys of
        caches use this; ``sha256`` stays the checksum of the array file."""
        h = hashlib.sha256(self.sha256().encode())
        h.update(f"|{self.system}|{','.join(self.vessels)}|{self.shape}".encode())
        h.update(np.ascontiguousarray(self.origin_mm, np.float64).tobytes())
        h.update(np.float64(self.spacing_mm).tobytes() + np.float64(self.band_mm).tobytes())
        return h.hexdigest()

    def distance(self, points):
        """Trilinear distance at ``points`` [P,3] (float64, edges replicate); a CPU reference."""
        p = (np.asarray(points, np.float64).reshape(-1, 3) - self.origin_mm) / self.spacing_mm
        p = np.clip(p, 0, np.array(self.shape) - 1)
        return ndimage.map_coordinates(self.sdf.astype(np.float32), p.T, order=1, mode="nearest")


@dataclass(frozen=True, eq=False)
class BodySet:
    """Bodies by system, with the checksum of the graph they were built for."""

    bodies: dict
    graph_sha256: str | None = None
    provenance: dict = field(default_factory=dict)
    support: dict = field(default_factory=dict)
    """Optional precomputed support of the bodies (``vessel_layer.body_support``), by system:
    ``{"node_mm", "body_sha256", "support_mm", "surface_mm"}``; a layer with the same node spacing
    uses it instead of measuring the bodies again."""

    def check(self, graph: VesselGraph):
        if self.graph_sha256 is not None and self.graph_sha256 != graph_sha256(graph):
            raise ValueError("the bodies belong to a different vessel graph (checksum mismatch)")
        names = set(graph.vessel_names)
        for body in self.bodies.values():
            missing = sorted(set(body.vessels) - names)
            if missing:
                raise ValueError(
                    f"{body.system} body names vessels {missing} absent from the graph"
                )
            systems = {graph.vessels[graph.vessel_names.index(v)].system for v in body.vessels}
            if systems - {body.system}:
                raise ValueError(f"{body.system} body names vessels of {sorted(systems)}")


def save_bodies(bodies, directory, graph: VesselGraph | None = None, provenance=None):
    """Write ``bodies`` (dict system -> VesselBody, or an iterable of bodies) and the manifest."""
    bodies = dict(bodies) if isinstance(bodies, dict) else {b.system: b for b in bodies}
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    entries = {}
    for system, body in bodies.items():
        if body.system != system:
            raise ValueError(f"body of {body.system} stored under {system}")
        np.save(directory / f"{system}.npy", np.ascontiguousarray(body.sdf))
        entries[system] = {
            "file": f"{system}.npy",
            "sha256": body.sha256(),
            "shape": list(body.shape),
            "origin_mm": [float(v) for v in body.origin_mm],
            "spacing_mm": float(body.spacing_mm),
            "band_mm": float(body.band_mm),
            "dtype": "float16",
            "vessels": list(body.vessels),
            "provenance": body.provenance,
        }
    manifest = {
        "format": FORMAT,
        "graph_sha256": None if graph is None else graph_sha256(graph),
        "systems": entries,
        "provenance": provenance or {},
    }
    (directory / MANIFEST_FILE).write_text(json.dumps(manifest, indent=1))
    return directory / MANIFEST_FILE


SUPPORT_FILE = "support.npz"


def save_support(directory, support):
    """Write ``support`` (``BodySet.support``) next to the bodies."""
    arrays, meta = {}, {}
    for system, row in support.items():
        arrays[f"{system}.surface_mm"] = np.asarray(row["surface_mm"], np.float64)
        meta[system] = {
            "node_mm": float(row["node_mm"]),
            "body_sha256": row["body_sha256"],
            "support_mm": float(row["support_mm"]),
        }
    np.savez(Path(directory) / SUPPORT_FILE, meta=json.dumps(meta), **arrays)


def load_support(directory):
    """``BodySet.support`` from ``support.npz`` of a body directory (empty when absent)."""
    path = Path(directory) / SUPPORT_FILE
    if not path.is_file():
        return {}
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        return {
            system: {**row, "surface_mm": z[f"{system}.surface_mm"]} for system, row in meta.items()
        }


def load_bodies(path, graph: VesselGraph | None = None, *, mmap=True, verify=True) -> BodySet:
    """Load a body directory (or its manifest); checks every array against its recorded checksum
    and shape, and the bodies against ``graph`` when given."""
    path = Path(path)
    directory = path if path.is_dir() else path.parent
    manifest = json.loads((directory / MANIFEST_FILE).read_text())
    if manifest.get("format") != FORMAT:
        raise ValueError(f"unsupported format {manifest.get('format')!r}")
    bodies = {}
    for system, e in manifest["systems"].items():
        sdf = np.load(directory / e["file"], mmap_mode="r" if mmap else None)
        if sdf.dtype != np.float16 or list(sdf.shape) != e["shape"]:
            raise ValueError(f"{system}: array does not match the manifest")
        body = VesselBody(
            system,
            tuple(e["vessels"]),
            sdf,
            e["origin_mm"],
            float(e["spacing_mm"]),
            float(e["band_mm"]),
            e.get("provenance", {}),
        )
        if verify and body.sha256() != e["sha256"]:
            raise ValueError(f"{system}: array sha256 mismatch")
        bodies[system] = body
    result = BodySet(
        bodies,
        manifest.get("graph_sha256"),
        manifest.get("provenance", {}),
        load_support(directory),
    )
    if graph is not None:
        result.check(graph)
    return result


# ------------------------------------------------------------------------------ builder
@dataclass(frozen=True, eq=False)
class BodyBuild:
    """A built body, the residual mask (the part of the input that stays analytic) and a report."""

    body: VesselBody
    residual: np.ndarray
    report: dict


def _grid_axes(affine):
    a = np.asarray(affine, np.float64)
    lin = a[:3, :3]
    if np.abs(lin - np.diag(np.diag(lin))).max() > 1e-6 or (np.diag(lin) <= 0).any():
        raise ValueError("the mask affine must be diagonal with positive voxel sizes")
    h = np.diag(lin)
    if not np.allclose(h, h[0], rtol=1e-6):
        raise ValueError("the mask voxels must be isotropic")
    return a[:3, 3].copy(), float(h[0])


def smooth_indicator(mask, sigma_mm, spacing_mm, device):
    """Gaussian-smoothed float32 indicator of a boolean array (edges replicate), the smoothing
    of ``chest_field.smoothed_top_two`` (kernel radius 3 sigma)."""
    out = torch.as_tensor(np.asarray(mask), device=device).float()
    radius = int(np.ceil(3 * sigma_mm / spacing_mm)) if sigma_mm > 0 else 0
    if radius:
        x = torch.arange(-radius, radius + 1, device=device, dtype=torch.float32)
        kernel = torch.exp(-0.5 * (x * spacing_mm / sigma_mm) ** 2)
        kernel = kernel / kernel.sum()
        for axis in range(3):
            out = _convolve_axis(out, kernel, radius, axis)
    return out


def _lerp_axis(volume, positions, axis):
    i0 = np.minimum(np.floor(positions).astype(np.int64), max(volume.shape[axis] - 2, 0))
    i1 = np.minimum(i0 + 1, volume.shape[axis] - 1)
    t = torch.as_tensor(positions - i0, device=volume.device, dtype=torch.float32)
    t = t.reshape([-1 if b == axis else 1 for b in range(3)])
    index = lambda i: torch.as_tensor(i, device=volume.device)  # noqa: E731
    return volume.index_select(axis, index(i0)) * (1 - t) + volume.index_select(axis, index(i1)) * t


def resample(volume, origin_mm, spacing_mm, grid_origin_mm, grid_spacing_mm, shape):
    """Trilinear resampling of a torch volume to a regular grid (edges replicate)."""
    out = volume
    for axis in range(3):
        p = (grid_origin_mm[axis] + np.arange(shape[axis]) * grid_spacing_mm - origin_mm[axis]) / (
            spacing_mm
        )
        out = _lerp_axis(out, np.clip(p, 0, volume.shape[axis] - 1), axis)
    return out


def volume_level(f, volume_mm3, spacing_mm, lo=0.2, hi=0.8, steps=24):
    """Level of a smoothed indicator at which ``f > level`` encloses ``volume_mm3``."""
    for _ in range(steps):
        mid = 0.5 * (lo + hi)
        if (f > mid).sum().item() * spacing_mm**3 > volume_mm3:
            lo = mid
        else:
            hi = mid
    return float(0.5 * (lo + hi))


def _mixed_cubes(f, level):
    """Index [C,3] of the cubes of a grid whose corners straddle ``level``."""
    inside = (f > level).float()[None, None]
    top = torch.nn.functional.max_pool3d(inside, 2, 1)[0, 0]
    bottom = -torch.nn.functional.max_pool3d(-inside, 2, 1)[0, 0]
    return torch.nonzero((top > 0) & (bottom < 1))


def level_surface(f, level, spacing_mm, origin_mm, chunk=1_500_000):
    """Triangles (vertices [V,3] mm, triangles [T,3]) of the ``level`` set of a torch field on a
    regular grid by marching tetrahedra; vertices are shared along grid edges."""
    dev = f.device
    cubes = _mixed_cubes(f, level)
    corner = torch.as_tensor(_CORNER, device=dev)
    lattice = max(f.shape) + 2
    origin = torch.as_tensor(np.asarray(origin_mm), dtype=torch.float64, device=dev)
    verts, keys = [], []
    for s in range(0, len(cubes), chunk):
        c = cubes[s : s + chunk]
        node = c[:, None, :] + corner[None]
        values = level - f[node[..., 0], node[..., 1], node[..., 2]]
        values = torch.where(values == 0, torch.full_like(values, 1e-7), values)
        pos = (origin + node.double() * spacing_mm).float()
        key = (node[..., 0] * lattice + node[..., 1]) * lattice + node[..., 2]
        out = _march(values, pos, key)
        if out is not None:
            verts.append(out[0])
            keys.append(out[1])
    if not verts:
        return torch.zeros((0, 3), device=dev), torch.zeros((0, 3), dtype=torch.int64, device=dev)
    verts, keys = torch.cat(verts), torch.cat(keys)
    flat = (keys[..., 0] * (2 * lattice**2) + (keys[..., 1] - keys[..., 0])).reshape(-1)
    unique, inverse = torch.unique(flat, return_inverse=True)
    position = torch.zeros((len(unique), 3), device=dev)
    position[inverse] = verts.reshape(-1, 3)
    return position, inverse.reshape(-1, 3)


def _segment_distance2(p, a, b):
    ab = b - a
    t = ((p - a) * ab).sum(-1) / (ab * ab).sum(-1).clamp_min(1e-20)
    return ((p - (a + t.clamp(0, 1)[..., None] * ab)) ** 2).sum(-1)


def point_triangle_distance(p, a, b, c):
    """Euclidean distance of points to triangles (broadcast over leading dimensions)."""
    n = torch.cross(b - a, c - a, dim=-1)
    n2 = (n * n).sum(-1)
    safe = n2.clamp_min(1e-20)
    proj = p - (((p - a) * n).sum(-1) / safe)[..., None] * n
    wa = (torch.cross(b - proj, c - proj, dim=-1) * n).sum(-1) / safe
    wb = (torch.cross(c - proj, a - proj, dim=-1) * n).sum(-1) / safe
    # the plane of a collapsed sliver (area under 1e-4 mm2) is round-off: use its edges only
    inside = (wa >= 0) & (wb >= 0) & (wa + wb <= 1) & (n2 > MIN_PLANE_AREA2)
    plane = ((p - proj) ** 2).sum(-1)
    edges = torch.minimum(
        torch.minimum(_segment_distance2(p, a, b), _segment_distance2(p, b, c)),
        _segment_distance2(p, c, a),
    )
    return torch.where(inside, torch.minimum(plane, edges), edges).sqrt()


def signed_distance(f, level, spacing_mm, origin_mm, band_mm):
    """Signed distance (float32, negative where ``f > level``) of a torch field to its level
    surface within ``band_mm`` of it, ``+-band_mm`` elsewhere."""
    dev = f.device
    inside = f > level
    value = torch.where(inside, -band_mm, band_mm).float()
    vertices, triangles = level_surface(f, level, spacing_mm, origin_mm)
    if len(triangles) == 0:
        return value
    cubes = _mixed_cubes(f, level)
    near = torch.zeros(f.shape, dtype=torch.float32, device=dev)
    for c in _CORNER:
        near[cubes[:, 0] + c[0], cubes[:, 1] + c[1], cubes[:, 2] + c[2]] = 1.0
    reach = int(np.ceil(band_mm / spacing_mm)) + 1
    near = torch.nn.functional.max_pool3d(near[None, None], 2 * reach + 1, 1, reach)[0, 0] > 0
    index = torch.nonzero(near)
    tri = vertices[triangles]
    tree = cKDTree(tri.mean(1).cpu().numpy())
    k = min(NEIGHBOURS, len(triangles))
    origin = torch.as_tensor(np.asarray(origin_mm), dtype=torch.float32, device=dev)
    for s in range(0, len(index), QUERY_CHUNK):
        ix = index[s : s + QUERY_CHUNK]
        p = origin + ix.float() * spacing_mm
        cand = torch.as_tensor(
            tree.query(p.cpu().numpy(), k=k, workers=-1)[1].reshape(len(ix), k), device=dev
        )
        t = tri[cand]
        d = point_triangle_distance(p[:, None, :], t[..., 0, :], t[..., 1, :], t[..., 2, :])
        d = d.min(1)[0].clamp(max=band_mm)
        value[ix[:, 0], ix[:, 1], ix[:, 2]] = torch.where(
            inside[ix[:, 0], ix[:, 1], ix[:, 2]], -d, d
        )
    return value


def split_thin(mask, thin_voxels=THIN_VOXELS, min_voxels=MIN_RESIDUAL_VOXELS):
    """(body mask, residual mask) of a boolean array. Thin parts, those a ``thin_voxels`` ball
    (6-connected) does not fit in, so under three voxels across, are found by opening the mask;
    the residual is what the opening removed, minus one voxel around the opened mask, in
    components of at least ``min_voxels`` voxels; the body mask is the mask without the
    residual."""
    mask = np.asarray(mask, bool)
    structure = ndimage.generate_binary_structure(3, 1)
    padded = np.pad(mask, thin_voxels + 1, mode="edge")
    opened = ndimage.binary_opening(padded, structure, iterations=thin_voxels)
    sl = (slice(thin_voxels + 1, -thin_voxels - 1),) * 3
    opened = opened[sl]
    rest = mask & ~ndimage.binary_dilation(opened, structure)
    labels, count = ndimage.label(rest, ndimage.generate_binary_structure(3, 3))
    if count:
        sizes = np.bincount(labels.ravel())
        rest &= (sizes >= min_voxels)[labels]
    return mask & ~rest, rest


def build_body(
    mask,
    affine,
    *,
    system,
    vessels,
    spacing_mm=SPACING_MM,
    sigma_mm=SIGMA_MM,
    band_mm=BAND_MM,
    thin_voxels=THIN_VOXELS,
    match_volume=True,
    device="cuda:0",
    provenance=None,
) -> BodyBuild:
    """Body of one system from a boolean label ``mask`` on a CT grid with ``affine`` (diagonal,
    voxel center ``affine @ [i, j, k, 1]``, chest-frame mm). ``vessels`` names the graph vessels
    the body represents; thin parts of the mask are returned in ``residual`` and stay analytic.

    Smoothing moves the 0.5 level of a curved object inward (about sigma^2 / R for a tube of
    radius R); with ``match_volume`` the level is the one at which the body encloses the volume
    of the opened mask, so the mean radius is unbiased (the level used is reported)."""
    mask = np.asarray(mask, bool)
    if not mask.any():
        raise ValueError("empty mask")
    ct_origin, h = _grid_axes(affine)
    body_mask, residual = split_thin(mask, thin_voxels)
    if not body_mask.any():
        raise ValueError("the mask is thinner than the opening; it stays entirely analytic")
    radius = int(np.ceil(3 * sigma_mm / h)) + 1
    idx = np.argwhere(body_mask)
    lo = idx.min(0) - radius
    hi = idx.max(0) + 1 + radius
    pad_lo, pad_hi = np.maximum(-lo, 0), np.maximum(hi - np.array(mask.shape), 0)
    crop = body_mask[tuple(slice(max(a, 0), b) for a, b in zip(lo, hi, strict=True))]
    crop = np.pad(crop, list(zip(pad_lo, pad_hi, strict=True)), mode="edge")
    crop_origin = ct_origin + lo * h
    dev = torch.device(device)
    f_ct = smooth_indicator(crop, sigma_mm, h, dev)
    margin = band_mm + 2.0 * spacing_mm
    lo_mm = crop_origin + (radius - 0.5) * h - margin
    hi_mm = crop_origin + (np.array(crop.shape) - radius - 0.5) * h + margin
    shape = np.ceil((hi_mm - lo_mm) / spacing_mm).astype(int) + 1
    grid_origin = lo_mm
    f = resample(f_ct, crop_origin, h, grid_origin, spacing_mm, shape)
    level = 0.5
    if match_volume:
        # count only grid voxels inside the mask's own volume (the margin beyond a cropped
        # vessel end is an extrusion)
        window = []
        for a in range(3):
            x = grid_origin[a] + np.arange(shape[a]) * spacing_mm
            inside = np.nonzero(
                (x >= ct_origin[a] - 0.5 * h) & (x <= ct_origin[a] + (mask.shape[a] - 0.5) * h)
            )[0]
            window.append(slice(int(inside[0]), int(inside[-1]) + 1))
        level = volume_level(f[tuple(window)], body_mask.sum() * h**3, spacing_mm)
    sdf = signed_distance(f, level, spacing_mm, grid_origin, band_mm)
    body = VesselBody(
        system,
        tuple(vessels),
        sdf.cpu().numpy().astype(np.float16),
        grid_origin,
        spacing_mm,
        band_mm,
        {
            "builder": "vessel_body.build_body",
            "sigma_mm": sigma_mm,
            "thin_voxels": thin_voxels,
            "level": level,
            "mask_voxel_mm": h,
            "mask_voxels": int(mask.sum()),
            **(provenance or {}),
        },
    )
    report = {
        "mask_voxels": int(mask.sum()),
        "body_mask_voxels": int(body_mask.sum()),
        "residual_voxels": int(residual.sum()),
        "level": level,
        "grid_shape": [int(n) for n in shape],
        "grid_megabytes": float(np.prod(shape) * 2 / 1e6),
        "lumen_volume_mm3": float((sdf < 0).sum().item() * spacing_mm**3),
    }
    return BodyBuild(body, residual, report)
