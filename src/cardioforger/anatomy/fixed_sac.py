"""Pericardium of a heart that comes with the simulation's fixed sac (imaging only, CUDA).

A simulation case with a fixed pericardial sac (``ct_mesh.fixed_sac``) carries the sac as a signed
distance field ``phi`` (``sac_field.npz`` beside ``case.json``: ``phi`` in metres, negative towards
the heart, zero on the sac surface) in the case frame, and the delivered sheet of triangles (mesh
surface tag 194; the sheet is open at the base, round the vessels and over the far atria, which the
smooth field does not know). The anatomical model draws the pericardium from that field:

* the DRAWN parietal sac is the level set ``phi = -(offset - film)`` (``film`` in case units before
  the heart scale), i.e. ``film`` outside the closed heart-and-fat solid; the sac wall of the recipe
  (0.9 mm) lies outside it;
* between the drawn sac and the heart is serous fluid (everything inside the drawn sac to
  ``DEPTH_MM``; the moving heart, with its simulated fat, owns its own voxels first, and where the
  heart leaves a place the fluid is there);
* fat is only the simulated fat (mesh label 2001, native heart); the model adds a coronary bed of
  fat inside the drawn sac around the screened coronary tubes, nothing else (no pocket fill, no
  closing, no regional layer);
* sac and fluid exist only where the delivered sheet exists: a point belongs to the drawn sac when
  its projection on the sac surface lies within ``SHEET_TOLERANCE_MM`` of the sheet;
* the whole complex is FIXED in the heart's native frame (placed by the fit's pose and scale, it
  does not follow the motion of the heart; ``ContinuousEnvelope.fixed``).

The level field handed to the existing continuous classifier is ``L = inner + DEPTH_MM`` with
``inner`` the signed distance (mm) to the drawn sac's inner face: fluid for ``0 <= L < DEPTH_MM``,
sac wall for ``DEPTH_MM <= L < DEPTH_MM + wall``, fat bed ``L < 0``.
"""

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

SAC_FIELD_FILE = "sac_field.npz"
SAC_SURFACE_TAG = 194
DEFAULT_FILM_MM = 0.5
DEPTH_MM = 20.0
SHEET_TOLERANCE_MM = 1.5
OUTSIDE_MARGIN_MM = 5.0
BED_LEVEL = -1.0


@dataclass(frozen=True)
class SacField:
    """The sac of a case in the case frame, metres. ``scale`` is the heart scale already applied
    to every length of the record (``offset_m``, the field and the sheet)."""

    phi: np.ndarray
    origin_m: np.ndarray
    spacing_m: float
    offset_m: float
    scale: float
    nodes_m: np.ndarray
    triangles: np.ndarray
    sha256: str

    @classmethod
    def exists(cls, case_dir):
        return (Path(case_dir) / SAC_FIELD_FILE).is_file()

    @classmethod
    def load(cls, case_dir):
        from cardioforger.core.hashing import file_sha256

        path = Path(case_dir) / SAC_FIELD_FILE
        with np.load(path, allow_pickle=False) as data:
            if "offset_m" not in data.files:  # the case as simulated (heart scale 1)
                return cls._unscaled(Path(case_dir), data, file_sha256(path))
            for name in (
                "phi",
                "origin_m",
                "spacing_m",
                "offset_m",
                "scale",
                "nodes_m",
                "triangles",
            ):
                if name not in data.files:
                    raise ValueError(f"{path} lacks '{name}' (write it with write_scaled_field)")
            return cls(
                np.asarray(data["phi"], np.float32),
                np.asarray(data["origin_m"], np.float64),
                float(data["spacing_m"]),
                float(data["offset_m"]),
                float(data["scale"]),
                np.asarray(data["nodes_m"], np.float64),
                np.asarray(data["triangles"], np.int64),
                file_sha256(path),
            )

    @classmethod
    def _unscaled(cls, case_dir, data, sha256):
        import json

        meta = json.loads((case_dir / "case.json").read_text())
        if "heart_scale" in meta:
            raise ValueError("A scaled case needs its scaled sac_field.npz (heart_scale writes it)")
        nodes, triangles = _sheet_of_case(case_dir)
        return cls(
            np.asarray(data["phi"], np.float32),
            np.asarray(data["origin_m"], np.float64),
            float(data["spacing_m"]),
            float(meta["fixed_sac"]["build"]["contour_offset_mm"]) * 1e-3,
            1.0,
            nodes,
            triangles,
            sha256,
        )

    def record(self, film_mm):
        return {
            "file_sha256": self.sha256,
            "heart_scale": self.scale,
            "simulation_offset_mm": self.offset_m * 1e3,
            "film_mm_case_units": film_mm,
            "film_mm_scaled": film_mm * self.scale,
            "drawn_sac_inner_face": "phi = -(offset - film) of the simulation sac field",
            "field_shape": list(self.phi.shape),
            "field_spacing_mm": self.spacing_m * 1e3,
            "sheet_triangles": len(self.triangles),
        }


def write_scaled_field(
    target, phi, origin_m, spacing_m, offset_m, nodes_m, triangles, scale, centroid_m
):
    """Write the sac of a case scaled like the heart (``x' = c + s (x - c)``, lengths times s)."""
    c = np.asarray(centroid_m, np.float64)
    s = float(scale)
    np.savez_compressed(
        target,
        phi=(np.asarray(phi, np.float64) * s).astype(np.float32),
        origin_m=c + s * (np.asarray(origin_m, np.float64) - c),
        spacing_m=s * float(spacing_m),
        offset_m=s * float(offset_m),
        scale=s,
        nodes_m=c + s * (np.asarray(nodes_m, np.float64) - c),
        triangles=np.asarray(triangles, np.int64),
    )


def _sheet_of_case(case_dir):
    """The delivered sac sheet of a case: its triangles of surface tag 194 and their nodes at
    the initial position (the sac is fixed)."""
    with np.load(Path(case_dir) / "case.npz", allow_pickle=False) as data:
        take = np.asarray(data["surface_ids"]) == SAC_SURFACE_TAG
        triangles = np.asarray(data["triangles"])[take]
        nodes = np.asarray(data["initial_position"], np.float64)
    if not len(triangles):
        raise ValueError(f"{case_dir}/case.npz has no sac surface (tag {SAC_SURFACE_TAG})")
    used = np.unique(triangles)
    remap = np.full(len(nodes), -1, np.int64)
    remap[used] = np.arange(len(used))
    return nodes[used], remap[triangles]


def scale_sac_field(case_dir, scale, output, centroid_m, sheet=None):
    """Scaled copy of ``case_dir/sac_field.npz`` for a scaled copy of the case (None if the case
    has no sac). The offset is read from ``case.json`` (``fixed_sac.build.contour_offset_mm``) and
    the sheet from the case's surface tag 194 (or from ``sheet``, an ``sac_surface.npz``)."""
    import json

    case_dir = Path(case_dir)
    source = case_dir / SAC_FIELD_FILE
    if not source.is_file():
        return None
    with np.load(source, allow_pickle=False) as data:
        if "offset_m" in data.files:
            raise ValueError("The sac field of this case is already scaled")
        phi, origin, spacing = data["phi"], data["origin_m"], float(data["spacing_m"])
    meta = json.loads((case_dir / "case.json").read_text())["fixed_sac"]
    offset_m = float(meta["build"]["contour_offset_mm"]) * 1e-3
    if sheet is not None:
        with np.load(sheet, allow_pickle=False) as data:
            nodes, triangles = data["nodes_m"], data["triangles"]
    else:
        nodes, triangles = _sheet_of_case(case_dir)
    write_scaled_field(output, phi, origin, spacing, offset_m, nodes, triangles, scale, centroid_m)
    return output


# ---------------------------------------------------------------------------- the level field


def _sheet_points(nodes_m, triangles, step_m=0.0005):
    """Points on the sheet at about ``step_m`` (barycentric lattice of every triangle)."""
    a, b, c = (nodes_m[triangles[:, i]] for i in range(3))
    edge = np.maximum(np.linalg.norm(b - a, axis=1), np.linalg.norm(c - a, axis=1))
    n = max(1, int(np.ceil(edge.max() / step_m)))
    out = []
    for i in range(n + 1):
        for j in range(n + 1 - i):
            u, v = i / n, j / n
            out.append(a + u * (b - a) + v * (c - a))
    return np.concatenate(out)


def _sampler(field, origin, spacing, device):
    tensor = torch.as_tensor(np.ascontiguousarray(field), dtype=torch.float32, device=device)
    shape = torch.tensor(tensor.shape, dtype=torch.float32, device=device)
    origin = torch.as_tensor(origin, dtype=torch.float64, device=device)

    def sample(points_m, fill):
        p = (torch.as_tensor(points_m, device=device, dtype=torch.float64) - origin) / spacing
        g = (2 * p / (shape.double() - 1) - 1)[:, [2, 1, 0]].float().reshape(1, 1, 1, -1, 3)
        out = torch.nn.functional.grid_sample(
            tensor[None, None], g, mode="bilinear", padding_mode="border", align_corners=True
        ).reshape(-1)
        inside = (g.abs() <= 1).all(-1).reshape(-1)
        return torch.where(inside, out, torch.full_like(out, fill))

    return sample


class SheetProjector:
    """Distance of native points to the sac (``phi``), and whether their projection on the sac
    surface lies on the delivered sheet (the sheet 'faces' them)."""

    def __init__(self, sac, device="cuda:0"):
        from scipy.spatial import cKDTree

        self.sac = sac
        dev = torch.device(device)
        self.phi = _sampler(sac.phi, sac.origin_m, sac.spacing_m, dev)
        grads = np.gradient(sac.phi.astype(np.float32), sac.spacing_m, axis=(0, 1, 2))
        self.grad = [_sampler(g, sac.origin_m, sac.spacing_m, dev) for g in grads]
        self.tree = cKDTree(_sheet_points(sac.nodes_m, sac.triangles))
        self.tolerance = SHEET_TOLERANCE_MM * 1e-3 * sac.scale

    def distance(self, x):
        """phi (metres) at native points; ``1e3`` outside the stored field."""
        return self.phi(x, 1e3).double().cpu().numpy()

    def foot(self, x, phi=None):
        """Projection of native points on the sac surface along the field's gradient."""
        phi = self.distance(x) if phi is None else phi
        g = np.stack([f(x, 0.0).cpu().numpy() for f in self.grad], 1).astype(np.float64)
        norm = np.linalg.norm(g, axis=1, keepdims=True)
        return x - phi[:, None] * g / np.maximum(norm, 1e-6)

    def on_sheet_foot(self, foot, workers=None):
        """Whether projections lie within the tolerance of the delivered sheet: one tree query,
        bounded just above the tolerance (a point with no sheet point that near gets ``inf``; the
        decision ``distance <= tolerance`` is that of the unbounded query, which took 85 s of the
        133 s of ``compose_pericardium`` on heart 853, most points being far from the sheet)."""
        distance, _ = self.tree.query(
            foot,
            workers=allowed_cores() if workers is None else workers,
            distance_upper_bound=self.tolerance * (1.0 + 1e-9),
        )
        return distance <= self.tolerance


def allowed_cores():
    """Cores this process may use: the smallest CPU quota (``cpu.max``) of its cgroup and its
    parents (``capped`` sets one: ``-c`` cores), else the affinity set. A tree query with
    ``workers=-1`` starts one thread per CPU of the host (48) whatever the quota, and the quota then
    throttles all of them."""
    cores = float(len(os.sched_getaffinity(0)))
    try:
        path = Path("/sys/fs/cgroup") / Path(
            Path("/proc/self/cgroup").read_text().split("::", 1)[1].strip()
        ).relative_to("/")
        while path != path.parent and path.is_relative_to("/sys/fs/cgroup"):
            quota = path / "cpu.max"
            if quota.is_file():
                limit, period = quota.read_text().split()
                if limit != "max":
                    cores = min(cores, float(limit) / float(period))
            path = path.parent
    except (OSError, IndexError, ValueError):
        pass
    return max(1, int(cores))


def level_fields(sac, film_mm, grid_origin_mm, spacing_mm, low, shape, inverse, device="cuda:0"):
    """``inner_mm`` (signed distance to the drawn sac's inner face, positive outside, far values
    outside the field) and ``sheet`` (bool: the delivered sheet exists there) on the crop of a
    position. ``inverse`` maps chest millimetres to native metres (the position's placement);
    ``grid_origin_mm`` is the center of the grid's voxel 0 and ``low`` the crop's first index."""
    projector = SheetProjector(sac, device)
    # the drawn inner face is film (scaled) outside the closed solid, phi is metres
    shift = sac.offset_m - film_mm * 1e-3 * sac.scale
    inner = np.full(shape, 1e3, np.float32)
    sheet = np.zeros(shape, bool)
    jk = np.stack(np.meshgrid(np.arange(shape[1]), np.arange(shape[2]), indexing="ij"), -1)
    jk = jk.reshape(-1, 2)
    feet, slabs = [], []  # the projections of the near points of every slab: one tree query for all
    for i in range(shape[0]):
        idx = np.concatenate([np.full((len(jk), 1), i), jk], axis=1)
        native = inverse(grid_origin_mm + (idx + np.asarray(low)) * spacing_mm)
        phi = projector.distance(native)
        value = phi + shift
        inner[i][tuple(jk.T)] = (value * 1e3).astype(np.float32)
        near = np.nonzero((value > -(DEPTH_MM + 0.5) * 1e-3) & (value < 3e-3))[0]
        if not len(near):
            continue
        feet.append(projector.foot(native[near], phi[near]))
        slabs.append((i, near))
    if feet:
        on_all = projector.on_sheet_foot(np.concatenate(feet))
        start = 0
        for (i, near), foot in zip(slabs, feet, strict=True):
            on = np.zeros(len(jk), bool)
            on[near] = on_all[start : start + len(foot)]
            start += len(foot)
            sheet[i][tuple(jk.T)] = on
    return inner, sheet


def build_envelope(background, eligible, low, spacing, inner_mm, sheet, expand_codes, recipe,
                   bed_level=None):  # fmt: skip
    """The fixed ``ContinuousEnvelope`` of a case's sac and its report.

    ``background``/``eligible``/``low``: the crop of the position as ``pericardium_v2`` takes
    them; ``inner_mm``/``sheet``: ``level_fields``; ``bed_level``: the signed distance (mm) to the
    coronary fat bed (negative inside; None: no bed). Fat exists only in the bed and only inside
    the drawn sac; nothing is closed, filled or solved for."""
    from cardioforger.anatomy import pericardium_v2 as V
    from cardioforger.anatomy.pericardium import ContinuousEnvelope

    spec = recipe.reference_spec(1.0)
    wall = float(spec.sac_mm)
    inner = torch.as_tensor(inner_mm, device="cuda")
    sheet_t = torch.as_tensor(sheet, device="cuda")
    none = DEPTH_MM + wall + OUTSIDE_MARGIN_MM
    owns = sheet_t & (inner >= -DEPTH_MM) & (inner < wall)
    # continuous across the drawn sac's outer face (a jump to a far value there would thin the
    # wall at the interpolation of the continuous query); only where there is no sheet is the
    # inside of the sac (fluid and wall) left out
    base = inner + DEPTH_MM
    level = torch.where(owns | (inner >= wall), base, torch.full_like(inner, none))
    if bed_level is not None:
        bed = torch.as_tensor(bed_level, device="cuda") < 0
        bed = bed & sheet_t & (inner < 0) & (inner >= -DEPTH_MM)
        level = torch.where(bed, torch.full_like(level, BED_LEVEL), level)
    weight = np.ones(level.shape, np.float32)
    allowed = torch.as_tensor(np.isin(background, expand_codes), device="cuda")
    elig = torch.as_tensor(eligible, device="cuda") | (allowed & (level < DEPTH_MM + wall + 1.0))
    occupancy = V.Occupancy(level, torch.as_tensor(weight, device="cuda"), elig, spacing,
                            DEPTH_MM + wall, samples=2)  # fmt: skip
    volumes = occupancy.volumes(DEPTH_MM, wall)
    spec = type(spec)(
        **{**spec.__dict__, "fluid_volume_ml": float(min(max(volumes[str(V.FLUID)], 1e-3), 50.0))}
    )
    elig_np = elig.cpu().numpy()
    envelope = ContinuousEnvelope(
        np.asarray(background), elig_np, level.cpu().numpy(), weight, np.asarray(low), spacing,
        DEPTH_MM, spec, fixed=True,
    )  # fmt: skip
    report = {
        "occupied_volume_ml": volumes,
        "fluid_volume_reported_ml": volumes[str(V.FLUID)],
        "fluid_depth_mm": DEPTH_MM,
        "sheet_tolerance_mm": SHEET_TOLERANCE_MM,
        "sac_wall_mm": wall,
        "coronary_bed_fat_ml": volumes[str(V.FAT)],
        "owned_voxels": int(owns.sum()),
        "bed_level_given": bed_level is not None,
    }
    return envelope, report


def coronary_outside(inner_mm, sheet, samples, to_index, step_mm):
    """Where the coronary tubes lie against the drawn sac, per frame.

    ``samples``: ``{frame: (points_mm, radius_mm, names)}`` (dense centerline samples of the tree
    at that frame, ``step_mm`` apart). A sample is ``outside`` when its centerline lies beyond the
    drawn sac's inner face (``inner > 0``) where the sheet exists, ``cut_through`` when the tube
    reaches the face (``inner > -radius``) but the center is inside, and ``no_sheet`` when the
    sheet does not exist there (open base, vessel clearance, far atrium)."""
    from scipy.ndimage import map_coordinates

    out = {}
    for frame, (points, radius, names) in samples.items():
        q = to_index(points).T
        inner = map_coordinates(inner_mm, q, order=1, mode="nearest")
        has = map_coordinates(sheet.astype(np.float32), q, order=1, mode="nearest") > 0.5
        outside = has & (inner > 0)
        touching = has & (inner <= 0) & (inner > -radius)
        row = {
            "length_mm": float(len(points) * step_mm),
            "outside_length_mm": float(outside.sum() * step_mm),
            "outside_volume_mm3": float((np.pi * radius**2 * step_mm)[outside].sum()),
            "reaching_face_length_mm": float(touching.sum() * step_mm),
            "no_sheet_length_mm": float((~has).sum() * step_mm),
            "max_inner_mm": float(inner.max()),
            "by_vessel": {},
        }
        for name in np.unique(names):
            m = names == name
            row["by_vessel"][str(name)] = {
                "length_mm": float(m.sum() * step_mm),
                "outside_length_mm": float((outside & m).sum() * step_mm),
                "reaching_face_length_mm": float((touching & m).sum() * step_mm),
                "no_sheet_length_mm": float((~has & m).sum() * step_mm),
            }
        out[str(frame)] = row
    return out


BED_MARGIN_MM = 1.0
"""Fat of the bed beyond the lumen and wall of a tube, mm."""


def bed_spheres(inner_mm, samples, to_index, wall_mm, margin_mm=BED_MARGIN_MM):
    """Sphere centers (crop voxel indices) and radii (mm) of the fat bed of the coronary tubes.

    A tube sample gets a bed (``radius + wall + margin``) when the tube reaches the drawn sac's
    inner face or lies beyond it (``inner > -radius``) at any of the frames in ``samples``: the
    simulated fat is too thin there to carry it. A tube inside the simulated fat gets none (no
    pericoronary cuff). ``build_envelope`` clips the bed to the interior of the drawn sac."""
    from scipy.ndimage import map_coordinates

    centres, radii = [], []
    for points, radius, _names in samples.values():
        index = to_index(points)
        inner = map_coordinates(inner_mm, index.T, order=1, mode="nearest")
        keep = inner > -radius
        centres.append(index[keep])
        radii.append(radius[keep] + wall_mm + margin_mm)
    if not centres:
        return np.zeros((0, 3)), np.zeros(0)
    return np.concatenate(centres), np.concatenate(radii)


FAT_SOURCES = ("mesh label 2001", "coronary bed")
"""The only places cardiac fat comes from in a case that has a fixed sac: the simulated fat of the
heart mesh (label 2001, carried by the mechanics) and the coronary bed of this module."""


def mesh_fat_and_coronary_bed(chest, sac, samples, to_index, wall_mm, recipe):
    """The one fat construction of a heart with simulated fat: mesh fat plus the coronary bed.

    The mesh's own fat (label 2001) is already in ``chest.background`` and is left as it is. The
    bed is the only fat added: spheres around the coronary tube samples that reach the drawn sac
    (``bed_spheres``), clipped to the interior of the sac (``build_envelope``). Returns
    ``(ContinuousEnvelope, report, n_spheres)``; ``report["coronary_bed_fat_ml"]`` is the volume
    of the bed."""
    import cupy

    from cardioforger.anatomy import pericardium_v2 as V

    centres, radii = bed_spheres(sac["inner_mm"], samples, to_index, wall_mm)
    bed = V.cuff_level(chest.background.shape, centres, radii, chest.spacing_mm)
    envelope, report = build_envelope(
        chest.background, chest.eligible, chest.low, chest.spacing_mm, sac["inner_mm"],
        sac["sheet"], V.expansion_codes(chest.classes), recipe, bed_level=cupy.asnumpy(bed),
    )  # fmt: skip
    report["fat_sources"] = list(FAT_SOURCES)
    return envelope, report, len(centres)
