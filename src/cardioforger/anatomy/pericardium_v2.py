"""Regional, data-driven pericardial composition (recipe ``pericardium-composition-v2``)."""

import hashlib
import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch

from cardioforger.anatomy import labels as vocab
from cardioforger.anatomy.pericardium import (
    ContinuousEnvelope,
    ReferenceSpec,
)

POLICY = "pericardium-composition-v2"
DEFAULT_RECIPE = Path(__file__).with_name("configs") / "pericardium_envelope_v2.json"
FAT, FLUID, SAC = 2001, 2002, 2003
REGIONS = (
    "av_groove",
    "iv_groove",
    "rv_free_wall",
    "lv_apex",
    "lv_lateral",
    "lv_anteroinferior",
    "atria",
)
_TOP_KEYS = {
    "policy",
    "schema",
    "status",
    "provenance",
    "evidence",
    "envelope",
    "fat",
    "fluid",
    "coronary",
    "restoration",
}
BIG_MM = 50.0
SOLID_CODES = tuple(sorted({*vocab.NATIVE_HEART, *vocab.DECLARED_STUB_WALL}))
"""The heart solid the envelope is built on: native tissue, cavities, root lumens, leaflets and the
declared stub wall (the great-artery roots and the vessel stubs belong to the heart's outer
envelope; ``ENVELOPE_SEED`` of the default recipe leaves them out)."""


@dataclass(frozen=True)
class Recipe:
    """Parsed, validated v2 recipe with the identity of its bytes."""

    data: dict
    sha256: str

    @property
    def fat(self):
        return self.data["fat"]

    @property
    def coronary(self):
        return self.data["coronary"]

    @property
    def regions_mm(self):
        return self.fat["region_thickness_mm"]

    def reference_spec(self, area_ratio=1.0):
        """Envelope spec with the fluid volume scaled by the epicardial area (thickness fixed)."""
        values = dict(self.data["envelope"])
        if self.data["fluid"]["scale_with_area"]:
            values["fluid_volume_ml"] = values["fluid_volume_ml"] * float(area_ratio)
        return ReferenceSpec(**values)

    @property
    def default_fat_volume_ml(self):
        return float(self.fat["volume"]["default_target_ml"])

    @property
    def fat_volume_tolerance(self):
        return float(self.fat["volume"]["tolerance"])

    def area_ratio(self, area_cm2):
        return float(area_cm2) / float(self.fat["volume"]["reference_epicardial_area_cm2"])


def load_recipe(path=None):
    path = DEFAULT_RECIPE if path is None else Path(path)
    raw = path.read_bytes()
    data = json.loads(raw)
    if set(data) != _TOP_KEYS or data["policy"] != POLICY or data["schema"] != 2:
        raise ValueError("Not a pericardium-composition-v2 recipe")
    regions = data["fat"]["region_thickness_mm"]
    if set(regions) != set(REGIONS) or not all(0 <= v <= 20 for v in regions.values()):
        raise ValueError("Regional fat thicknesses must name every region, 0 to 20 mm")
    values = data["coronary"]["fat_fraction_by_path_mm"]
    if len(values["values"]) != len(values["edges"]) + 1:
        raise ValueError("Path-band fat fractions need one value per band")
    return Recipe(data, hashlib.sha256(raw).hexdigest())


# ---------------------------------------------------------------- mesh side (regional prior)


def _smoothstep(x):
    x = x.clamp(0, 1)
    return x * x * (3 - 2 * x)


def heart_frame(parts, points):
    """LV long-axis frame from the cavity meshes: base, unit axis, length, septal direction."""
    device = points.device
    lv = torch.unique(parts.cavity_triangles["LV"].to(device))
    la = torch.unique(parts.cavity_triangles["LA"].to(device))
    rv = torch.unique(parts.cavity_triangles["RV"].to(device))
    p_lv = points[lv]
    near_la = torch.cdist(p_lv, points[la]).min(1).values
    base = p_lv[near_la <= near_la.min() + 0.004].mean(0)
    apex = p_lv[(p_lv - base).norm(dim=1).argmax()]
    axis = apex - base
    length = axis.norm()
    axis = axis / length
    septal = points[rv].mean(0) - p_lv.mean(0)
    septal = septal - (septal @ axis) * axis
    return {
        "base": base,
        "axis": axis,
        "length": length,
        "septal": septal / septal.norm(),
    }


def vertex_regions(parts, surface, grooves, points, recipe):
    """Smooth region weights (V, 7) on the epicardial vertices and the long-axis coordinates.

    Rows follow ``REGIONS``. Groove weights are Gaussian bands of the distance to the AV annulus
    ring and the interventricular locus; the remaining weight is split among the ventricular and
    atrial regions of the vertex by its side and its LV long-axis position.
    """
    fat = recipe.fat
    ids = surface.vertex_ids
    x = points[ids]
    frame = heart_frame(parts, points)
    rel = x - frame["base"]
    along = rel @ frame["axis"]
    f = along / frame["length"]
    radial = rel - along[:, None] * frame["axis"]
    cosine = -(radial @ frame["septal"]) / radial.norm(dim=1).clamp(min=1e-9)
    side = grooves.side[ids]
    lv, rv, atria = side == 0, side == 1, side == -1
    lo, hi = fat["apex_fraction_range"]
    apex = _smoothstep((f - lo) / (hi - lo))
    lo, hi = fat["lateral_cosine_range"]
    lateral = _smoothstep((cosine - lo) / (hi - lo))
    av_d = (grooves.av_m[ids] - fat["av_locus_offset_mm"] * 1e-3).clamp(min=0) * 1e3
    av = torch.exp(-0.5 * (av_d / fat["av_groove_sigma_mm"]) ** 2)
    iv = torch.exp(-0.5 * (grooves.iv_m[ids] * 1e3 / fat["iv_groove_sigma_mm"]) ** 2)
    av = torch.nan_to_num(av, nan=0.0)
    iv = torch.nan_to_num(iv, nan=0.0)
    groove = torch.maximum(av, iv)
    base_w = 1 - groove
    weights = torch.zeros(len(ids), len(REGIONS), dtype=torch.float64, device=points.device)
    weights[:, 0] = torch.where(av >= iv, av, torch.zeros_like(av))
    weights[:, 1] = torch.where(iv > av, iv, torch.zeros_like(iv))
    weights[:, 2] = base_w * rv
    weights[:, 3] = base_w * lv * apex
    weights[:, 4] = base_w * lv * (1 - apex) * lateral
    weights[:, 5] = base_w * lv * (1 - apex) * (1 - lateral)
    weights[:, 6] = base_w * atria
    return weights, {"f": f, "cosine": cosine, "av": av, "iv": iv, "side": side}, frame


def vertex_thickness_mm(parts, surface, grooves, points, recipe, regions_mm=None):
    """Fat thickness (mm) at ``surface.vertex_ids`` plus the region weights and landmarks.

    Thickness is the regional base blended by the region weights, plus the groove gains
    ``(groove target - base) * band`` as in the default prior; it is a smooth function of the
    mesh geometry, not of the heart's size. ``regions_mm`` overrides the recipe's nominal values.
    """
    regions = recipe.regions_mm if regions_mm is None else regions_mm
    weights, extra, frame = vertex_regions(parts, surface, grooves, points, recipe)
    targets = torch.tensor(
        [regions[name] for name in REGIONS], dtype=torch.float64, device=points.device
    )
    ventricular = weights[:, 2:7].sum(1)
    base = (weights[:, 2:7] * targets[2:7]).sum(1) / ventricular.clamp(min=1e-9)
    base = torch.where(ventricular > 1e-9, base, targets[6])
    groove = weights[:, 0] + weights[:, 1]
    target_groove = (weights[:, 0] * targets[0] + weights[:, 1] * targets[1]) / groove.clamp(
        min=1e-9
    )
    thickness = base + groove * (torch.maximum(target_groove, base) - base)
    return thickness, weights, extra, frame


# Region rules of the tissue report (``tc_lib.region_of``), here on the epicardial vertices.
D_NEAR_MM, D_AV_ATRIUM_MM, D_AV_VENTRICLE_MM = 18.0, 14.0, 16.0
_APEX_FRACTION, _LATERAL_COSINE = 0.8, 0.5


def report_regions(parts, surface, points):
    """Hard region (index into ``REGIONS``, -1 beyond 18 mm of every cavity) of every epicardial
    vertex by the report's rules on distances to the cavity surfaces and the LV long axis; the
    CT measurement of the chest's own fat pattern attributes fat by the same rules."""
    ids = surface.vertex_ids
    x = points[ids]
    device = points.device

    def distance(names):
        cavity = torch.unique(
            torch.cat([parts.cavity_triangles[n].to(device).flatten() for n in names])
        )
        return torch.cdist(x, points[cavity]).min(1).values * 1e3

    d_atria, d_lv, d_rv = distance(("LA", "RA")), distance(("LV",)), distance(("RV",))
    frame = heart_frame(parts, points)
    rel = x - frame["base"]
    along = rel @ frame["axis"]
    radial = rel - along[:, None] * frame["axis"]
    cosine = -(radial @ frame["septal"]) / radial.norm(dim=1).clamp(min=1e-9)
    f = along / frame["length"]
    ventricle = torch.minimum(d_lv, d_rv)
    near_lv, near_rv = d_lv <= D_NEAR_MM, d_rv <= D_NEAR_MM
    av = (d_atria <= D_AV_ATRIUM_MM) & (ventricle <= D_AV_VENTRICLE_MM)
    iv = ~av & near_lv & near_rv
    atria = ~av & ~iv & (d_atria <= D_AV_ATRIUM_MM)
    rv_wall = ~av & ~iv & ~atria & near_rv
    lv_wall = ~av & ~iv & ~atria & ~rv_wall & near_lv
    apex = lv_wall & (f >= _APEX_FRACTION)
    lateral = lv_wall & ~apex & (cosine >= _LATERAL_COSINE)
    other = lv_wall & ~apex & ~lateral
    out = torch.full((len(ids),), -1, dtype=torch.long, device=device)
    for mask, name in (
        (av, "av_groove"),
        (iv, "iv_groove"),
        (atria, "atria"),
        (rv_wall, "rv_free_wall"),
        (apex, "lv_apex"),
        (lateral, "lv_lateral"),
        (other, "lv_anteroinferior"),
    ):
        out[mask] = REGIONS.index(name)
    return out


def vertex_areas(surface, points):
    """Area (m^2) of every epicardial vertex: a third of its adjacent triangles."""
    tri = surface.triangles
    a, b, c = (points[tri[:, i]] for i in range(3))
    area = 0.5 * torch.cross(b - a, c - a, dim=1).norm(dim=1)
    total = torch.zeros(len(points), dtype=points.dtype, device=points.device)
    for k in range(3):
        total.index_add_(0, tri[:, k], area / 3)
    return total[surface.vertex_ids]


def regions_for_shares(parts, surface, grooves, points, recipe, shares, iterations=12):
    """Nominal regional thicknesses whose mesh fat volumes split as ``shares`` (name -> share).

    The volume of a report region is the sum of thickness times vertex area over its vertices;
    each nominal value is scaled by (wanted / current) until the split is met (the groove
    weights mix regions, so a few iterations are needed). Only ratios matter: the volume target
    later fixes the gain. Returns ``(regions_mm, achieved shares)``.
    """
    hard = report_regions(parts, surface, points)
    area = vertex_areas(surface, points)
    want = torch.tensor([float(shares.get(n, 0.0)) for n in REGIONS], dtype=torch.float64)
    want = want / want.sum()
    nominal = dict(recipe.regions_mm)
    for _ in range(iterations):
        thickness, *_ = vertex_thickness_mm(parts, surface, grooves, points, recipe, nominal)
        volume = torch.zeros(len(REGIONS), dtype=torch.float64, device=points.device)
        for k in range(len(REGIONS)):
            volume[k] = (thickness * area)[hard == k].sum()
        have = (volume / volume.sum()).cpu()
        for k, name in enumerate(REGIONS):
            if want[k] > 0 and have[k] > 1e-9:
                nominal[name] = float(
                    min(max(nominal[name] * (want[k] / have[k]) ** 0.9, 0.02), 60.0)
                )
    thickness, *_ = vertex_thickness_mm(parts, surface, grooves, points, recipe, nominal)
    volume = torch.stack([(thickness * area)[hard == k].sum() for k in range(len(REGIONS))])
    return nominal, dict(zip(REGIONS, (volume / volume.sum()).cpu().tolist(), strict=True))


def epicardial_area_cm2(surface, points):
    tri = surface.triangles
    a, b, c = (points[tri[:, i]] for i in range(3))
    return float(0.5 * torch.cross(b - a, c - a, dim=1).norm(dim=1).sum()) * 1e4


# ---------------------------------------------------------------- GPU fields


def _gpu():
    import cupy
    import cupyx.scipy.ndimage as ndi

    return cupy, ndi


def _tensor(array):
    """Zero-copy view of a CuPy array, or a device copy of a host array."""
    if hasattr(array, "__cuda_array_interface__"):
        return torch.as_tensor(array, device="cuda")
    return torch.as_tensor(np.ascontiguousarray(array), device="cuda")


def gaussian_filter(field, sigma_voxels, truncate=4.0):
    """Separable Gaussian smoothing on the GPU (edge values held), CuPy in and out.

    CuPy's own ``gaussian_filter`` needs an NVRTC header set this environment lacks, so the
    convolutions run in torch.
    """
    cupy, _ = _gpu()
    x = _tensor(field).float()[None, None]
    sigma = float(sigma_voxels)
    if sigma <= 0:
        return field
    radius = max(1, int(truncate * sigma + 0.5))
    t = torch.arange(-radius, radius + 1, device="cuda", dtype=torch.float32)
    kernel = torch.exp(-0.5 * (t / sigma) ** 2)
    kernel = kernel / kernel.sum()
    for axis in range(3):
        shape = [1, 1, 1, 1, 1]
        shape[2 + axis] = len(kernel)
        pad = [0, 0, 0, 0, 0, 0]
        pad[2 * (2 - axis) : 2 * (2 - axis) + 2] = [radius, radius]
        x = torch.nn.functional.pad(x, pad, mode="replicate")
        x = torch.nn.functional.conv3d(x, kernel.reshape(shape))
    return cupy.asarray(x[0, 0])


def fill_holes(mask):
    """Cells not connected (6-neighbor) to the box corner, which must lie outside the solid."""
    cupy, ndi = _gpu()
    labelled, _ = ndi.label(~cupy.asarray(mask, dtype=bool))
    if int(labelled[0, 0, 0]) == 0:  # the corner is solid: the "outside" would be label 0 itself
        raise ValueError("fill_holes: the box corner lies inside the solid, the box is too small")
    return labelled != labelled[0, 0, 0]


def signed_distance(mask, spacing):
    """Positive outside the mask (mm), exact Euclidean transforms on the GPU."""
    cupy, ndi = _gpu()
    mask = cupy.asarray(mask, dtype=bool)
    out = ndi.distance_transform_edt(~mask, sampling=spacing)
    inside = ndi.distance_transform_edt(mask, sampling=spacing)
    return (out - inside).astype(cupy.float32)


def sleeve_cells(shape, spacing_mm, centreline_vox, outer_radius_mm, reflection_mm):
    """The part of a vessel the pericardial sleeve encloses, as host bool cells of the ROI box.

    ``centreline_vox`` is the vessel's centerline in ROI voxel units, ordered from the heart (arc
    length 0) outward; ``outer_radius_mm`` its outer radius (lumen and wall) per point;
    ``reflection_mm`` the arc length from the heart end at which the serous pericardium reflects
    onto the vessel (the aorta and pulmonary trunk a few centimetres above the valves, a vein at
    or just outside its entry into the atrium). The tube runs from arc length 0 to the
    reflection, with the radius interpolated along it, and ends in a round cap of the end radius;
    nothing beyond belongs to the envelope. Added to the heart solid, the closed envelope runs
    round the heart and every sleeve together and ends on each vessel there."""
    points = torch.as_tensor(
        np.ascontiguousarray(centreline_vox, float), device="cuda", dtype=torch.float64
    )
    radius = torch.as_tensor(
        np.ascontiguousarray(outer_radius_mm, float), device="cuda", dtype=torch.float64
    )
    step = (points[1:] - points[:-1]).norm(dim=1) * spacing_mm
    arc = torch.cat([step.new_zeros(1), step.cumsum(0)])
    cut = float(reflection_mm)
    keep = int((arc < cut).sum())
    if keep < len(points):  # the reflection falls inside segment keep-1 .. keep: end it exactly
        t = (cut - arc[keep - 1]) / (arc[keep] - arc[keep - 1])
        points = torch.cat(
            [points[:keep], (points[keep - 1] + t * (points[keep] - points[keep - 1]))[None]]
        )
        radius = torch.cat(
            [radius[:keep], (radius[keep - 1] + t * (radius[keep] - radius[keep - 1]))[None]]
        )
    out = torch.zeros(tuple(shape), dtype=torch.bool, device="cuda")
    reach = float(radius.max()) / spacing_mm + 1.0
    for a in range(len(points) - 1):
        p0, p1, r0, r1 = points[a], points[a + 1], radius[a], radius[a + 1]
        lo = (torch.minimum(p0, p1) - reach).floor().clamp(min=0).long().tolist()
        hi = (torch.maximum(p0, p1) + reach).ceil().long().tolist()
        box = tuple(slice(a0, min(a1 + 1, n)) for a0, a1, n in zip(lo, hi, shape, strict=True))
        if any(sl.start >= sl.stop for sl in box):
            continue
        grid = torch.stack(
            torch.meshgrid(
                *[
                    torch.arange(sl.start, sl.stop, device="cuda", dtype=torch.float64)
                    for sl in box
                ],
                indexing="ij",
            ),
            -1,
        )
        axis = p1 - p0
        t = (((grid - p0) @ axis) / (axis @ axis).clamp(min=1e-12)).clamp(0, 1)
        nearest = p0 + t[..., None] * axis
        distance = (grid - nearest).norm(dim=-1) * spacing_mm
        out[box] |= distance <= r0 + t * (r1 - r0)
    return out.cpu().numpy()


def heart_cores(background, spacing, closing_mm, sleeves=None):
    """Unclosed and closed heart solids (CuPy bool) from the restored background; ``sleeves``
    (host bool cells of the same box, from ``sleeve_cells``) join the solid."""
    cupy, ndi = _gpu()
    seed = cupy.asarray(np.isin(background, SOLID_CODES))
    for sleeve in sleeves or ():
        seed |= cupy.asarray(sleeve, dtype=bool)
    solid = fill_holes(seed)
    if closing_mm <= 0:
        return solid, solid
    dilated = ndi.distance_transform_edt(~solid, sampling=spacing) <= closing_mm
    closed = ndi.distance_transform_edt(dilated, sampling=spacing) > closing_mm
    return solid, fill_holes(closed | solid)


def _dilate_one_cell(mask):
    """CuPy bool mask grown by one cell in every direction (26-neighborhood; via torch because
    CuPy's morphology kernels need the CUDA headers)."""
    cupy, _ = _gpu()
    grown = torch.nn.functional.max_pool3d(_tensor(mask).float()[None, None], 3, 1, 1)[0, 0]
    return cupy.asarray(grown.bool())


def border_exterior(inside):
    """The free space (``inside`` False) that reaches the border of the volume through 6-connected
    cells (CuPy bool in and out)."""
    cupy, ndi = _gpu()
    free, _ = ndi.label(~inside)
    border = cupy.unique(
        cupy.concatenate(
            [
                free[0].ravel(),
                free[-1].ravel(),
                free[:, 0].ravel(),
                free[:, -1].ravel(),
                free[:, :, 0].ravel(),
                free[:, :, -1].ravel(),
            ]
        )
    )
    return cupy.isin(free, border[border > 0])


def layer_defects(heart, fat, fluid, sac, spacing_mm, depth_mm=6.0, margin_mm=12.0):
    """Where the complex is not one envelope with fat inside it (CuPy bool masks, cropped).

    The fibrous sac and the fluid film exist once, on the outer envelope of the heart, and the fat
    lies between it and the tissue. The exterior is the part of the free space (neither heart nor
    layer) that reaches the border of the crop (``margin_mm`` around everything) through
    6-connected cells. Returns ``(masks, box)``, ``box`` the slices of the crop in the input
    volumes and ``masks`` a dict of:

    * ``disconnected_fluid``, ``disconnected_sac``: cells outside the largest 26-connected
      component of the fluid and sac cells (the outer shell);
    * ``deep_fluid``, ``deep_sac``: fluid and sac farther than ``depth_mm`` from the exterior
      (inside the envelope);
    * ``island``: cells of the 26-connected components of fat, fluid and sac other than the
      largest that do not touch the heart (detached);
    * ``piece``: every such component, touching the heart or not (a fat cuff cut off by a vessel
      or a stub wall is a piece but not an island)."""
    cupy, ndi = _gpu()
    heart, fat, fluid, sac = (cupy.asarray(m, dtype=bool) for m in (heart, fat, fluid, sac))
    layers, sheet = fat | fluid | sac, fluid | sac
    inside = heart | layers
    pad = int(np.ceil(margin_mm / spacing_mm))
    box = []
    for axis in range(3):
        other = tuple(i for i in range(3) if i != axis)
        where = cupy.nonzero(inside.any(axis=other))[0]
        if not len(where):
            return {}, None
        box.append(slice(max(int(where[0]) - pad, 0), int(where[-1]) + pad + 1))
    box = tuple(box)
    heart, fat, fluid, sac, layers, sheet, inside = (
        m[box] for m in (heart, fat, fluid, sac, layers, sheet, inside)
    )
    ones = cupy.ones((3, 3, 3), dtype=bool)

    def outside_the_largest(mask):
        label, count = ndi.label(mask, structure=ones)
        if count <= 1:
            return cupy.zeros_like(mask)
        sizes = cupy.bincount(label.ravel(), minlength=count + 1)
        return mask & (label != int(cupy.argmax(sizes[1:])) + 1)

    shell_gap = outside_the_largest(sheet)
    exterior = border_exterior(inside)
    far = ndi.distance_transform_edt(~exterior, sampling=spacing_mm) > depth_mm
    piece = outside_the_largest(layers)
    # a piece that touches the heart is cut off by a vessel or a native wall, not detached
    label, _count = ndi.label(piece, structure=ones)
    touching = cupy.unique(label[_dilate_one_cell(heart) & piece])
    detached = piece & ~cupy.isin(label, touching[touching > 0])
    masks = {
        "disconnected_fluid": fluid & shell_gap,
        "disconnected_sac": sac & shell_gap,
        "deep_fluid": fluid & far,
        "deep_sac": sac & far,
        "island": detached,
        "piece": piece,
    }
    return masks, box


def outer_envelope_level(level, core, spacing, closing_mm, smoothing_mm):
    """Level field of the one outer envelope of the heart's fat (CuPy in and out).

    ``level`` is the signed distance-like field of the fat layer (negative in fat and heart),
    ``core`` the heart solid. The fat that touches the heart is closed by a ball of
    ``closing_mm`` (a groove or recess narrower than twice that is bridged, the outer shape is
    kept), the cavities of the result are filled, and the signed distance of that solid, smoothed
    like the layer level, is returned: negative in the fat and the heart, the zero set a closed
    surface without pockets. Fat apart from the heart (an island of the thickness field) is
    dropped."""
    cupy, ndi = _gpu()
    fat = level < 0
    label, _ = ndi.label(fat)
    touching = cupy.unique(label[core])
    fat = cupy.isin(label, touching[touching > 0])
    dilated = ndi.distance_transform_edt(~fat, sampling=spacing) <= closing_mm
    closed = ndi.distance_transform_edt(dilated, sampling=spacing) > closing_mm
    solid = fill_holes(closed | fat)
    distance = signed_distance(solid, spacing)
    smooth = gaussian_filter(distance, smoothing_mm / spacing)
    grad = cupy.sqrt(sum(g**2 for g in cupy.gradient(smooth, spacing)))
    return (smooth / cupy.maximum(grad, 0.5)).astype(cupy.float32)


def seed_thickness(shape, indices, values, spacing, sigma_mm):
    """Nearest-surface feature transform of per-vertex values, then Gaussian smoothing (mm)."""
    cupy, ndi = _gpu()
    cell = np.clip(np.rint(indices).astype(np.int64), 0, np.array(shape) - 1)
    flat = np.ravel_multi_index(cell.T, shape)
    total = np.bincount(flat, weights=values, minlength=int(np.prod(shape)))
    count = np.bincount(flat, minlength=int(np.prod(shape)))
    seeds = cupy.asarray(count.reshape(shape) > 0)
    mean = cupy.asarray((total / np.maximum(count, 1)).reshape(shape).astype(np.float32))
    nearest = ndi.distance_transform_edt(~seeds, return_distances=False, return_indices=True)
    field = mean[tuple(nearest)]
    return gaussian_filter(field, sigma_mm / spacing)


def layer_level(distance, thickness, gain, spacing, smoothing_mm):
    """``D - gain*T`` smoothed and normalized by its gradient, as the default construction."""
    cupy, _ndi = _gpu()
    level = gaussian_filter(distance - gain * thickness, smoothing_mm / spacing)
    grad = cupy.sqrt(sum(g**2 for g in cupy.gradient(level, spacing)))
    return (level / cupy.maximum(grad, 0.5)).astype(cupy.float32)


def cuff_level(shape, centres, radii_mm, spacing, chunk=24000):
    """``min_k |x - c_k| - R_k`` in the band around the centerline samples, else ``BIG_MM``.

    ``centres`` are voxel coordinates of the ROI. Exact over every sample (the variable radius
    means the nearest center alone does not give the minimum).
    """
    cupy, ndi = _gpu()
    out = cupy.full(shape, BIG_MM, dtype=cupy.float32)
    if len(centres) == 0:
        return out
    seeds = np.zeros(shape, bool)
    cell = np.clip(np.rint(centres).astype(np.int64), 0, np.array(shape) - 1)
    seeds[tuple(cell.T)] = True
    reach = float(radii_mm.max()) + 3 * spacing
    near = ndi.distance_transform_edt(~cupy.asarray(seeds), sampling=spacing) <= reach
    rows = cupy.argwhere(near)
    points = _tensor(rows).float()
    c = torch.as_tensor(centres, dtype=torch.float32, device="cuda")
    r = torch.as_tensor(radii_mm, dtype=torch.float32, device="cuda")
    values = torch.empty(len(points), dtype=torch.float32, device="cuda")
    for start in range(0, len(points), chunk):
        block = points[start : start + chunk]
        d = torch.cdist(block, c) * spacing - r[None, :]
        values[start : start + chunk] = d.min(1).values
    out[tuple(rows.T)] = cupy.asarray(values)
    return out


def smooth_min(a, b, width_mm):
    """Polynomial smooth minimum: exact outside ``width_mm`` of equality, below the minimum by
    at most a quarter of the width where both fields are equal."""
    cupy, _ = _gpu()
    if width_mm <= 0:
        return cupy.minimum(a, b)
    h = cupy.clip(0.5 + 0.5 * (b - a) / width_mm, 0, 1)
    return (b * (1 - h) + a * h - width_mm * h * (1 - h)).astype(cupy.float32)


def fluid_weight_field(thickness, recipe):
    cupy, _ = _gpu()
    fluid = recipe.data["fluid"]
    return (
        fluid["weight_base"]
        + fluid["weight_gain"] * cupy.clip(thickness / fluid["weight_saturation_mm"], 0, 1)
    ).astype(cupy.float32)


# ---------------------------------------------------------------- occupancy


def _trilinear(field, points):
    """Trilinear samples of a (X, Y, Z) tensor at voxel coordinates, edge values held."""
    shape = torch.tensor(field.shape, device=field.device)
    p = torch.minimum(points.clamp_min(0), (shape - 1).float())
    lower = torch.minimum(p.floor().long(), shape - 2)
    f = p - lower
    out = torch.zeros(len(p), dtype=field.dtype, device=field.device)
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = (
                    (f[:, 0] if dx else 1 - f[:, 0])
                    * (f[:, 1] if dy else 1 - f[:, 1])
                    * (f[:, 2] if dz else 1 - f[:, 2])
                )
                out += w * field[lower[:, 0] + dx, lower[:, 1] + dy, lower[:, 2] + dz]
    return out


class Occupancy:
    """Sub-cell quadrature of the three layers for a fixed level and weight field.

    Cells far inside the fat count whole; cells near an interface are sampled on ``n**3``
    points per cell with the continuous query's own rule (nearest-cell eligibility, trilinear
    level and weight). Reusing the samples makes every bisection step cheap.
    """

    def __init__(self, level, weight, eligible, spacing, reach_mm, samples=2):
        level_t, weight_t = _tensor(level), _tensor(weight)
        eligible_t = _tensor(eligible)
        self.cell_ml = spacing**3 / 1000
        inner = eligible_t & (level_t < -1.5 * spacing)
        band = eligible_t & (level_t >= -1.5 * spacing) & (level_t < reach_mm + 1.5 * spacing)
        self.inner = int(inner.sum())
        cells = torch.nonzero(band).float()
        offsets = (torch.arange(samples, device="cuda").float() + 0.5) / samples - 0.5
        grid = torch.stack(torch.meshgrid(offsets, offsets, offsets, indexing="ij"), -1)
        grid = grid.reshape(-1, 3)
        levels, weights = [], []
        for chunk in cells.split(200_000):
            points = (chunk[:, None, :] + grid[None]).reshape(-1, 3)
            levels.append(_trilinear(level_t, points).reshape(len(chunk), -1))
            weights.append(_trilinear(weight_t, points).reshape(len(chunk), -1))
        self.level = torch.cat(levels) if levels else torch.empty(0, 1, device="cuda")
        self.weight = torch.cat(weights) if weights else torch.empty(0, 1, device="cuda")

    def volumes(self, fluid_scale_mm, sac_mm):
        fat = (self.level < 0).float().mean(1).sum() + self.inner
        film = fluid_scale_mm * self.weight
        fluid = ((self.level >= 0) & (self.level < film)).float().mean(1).sum()
        sac = ((self.level >= film) & (self.level < film + sac_mm)).float().mean(1).sum()
        return {
            str(FAT): float(fat) * self.cell_ml,
            str(FLUID): float(fluid) * self.cell_ml,
            str(SAC): float(sac) * self.cell_ml,
        }


FLUID_TOLERANCE_ML = 0.5
FLUID_TOLERANCE_FRACTION = 0.03
"""The occupied fluid volume must meet its target within the larger of these two (the rule of the
first envelope, ``pericardium.py``)."""


class FluidVolumeNotReached(ValueError):
    """The fluid film cannot reach its target volume within its bounds and tolerance."""

    def __init__(self, achieved, target, scale, bounds):
        super().__init__(
            f"Occupied fluid {achieved:.2f} mL misses the {target:.2f} mL target by more than "
            f"{max(FLUID_TOLERANCE_ML, FLUID_TOLERANCE_FRACTION * target):.2f} mL "
            f"(film scale {scale:.3f} mm of the bounds {bounds[0]} to {bounds[1]} mm)"
        )
        self.achieved, self.target, self.scale = achieved, target, scale


def calibrate_fluid_scale(occupancy, target_ml, sac_mm, bounds=(0.02, 3.0), steps=14):
    """The film scale (mm) whose occupied fluid volume meets ``target_ml``; bisection on the
    volume. ``FluidVolumeNotReached`` when the scale found, at the bounds or not, misses the
    target by more than the tolerance (a target outside the volumes of the bounds saturates)."""
    lo, hi = bounds
    for _ in range(steps):
        mid = 0.5 * (lo + hi)
        if occupancy.volumes(mid, sac_mm)[str(FLUID)] < target_ml:
            lo = mid
        else:
            hi = mid
    scale = 0.5 * (lo + hi)
    achieved = occupancy.volumes(scale, sac_mm)[str(FLUID)]
    if abs(achieved - target_ml) > max(FLUID_TOLERANCE_ML, FLUID_TOLERANCE_FRACTION * target_ml):
        raise FluidVolumeNotReached(achieved, target_ml, scale, bounds)
    return scale


# ---------------------------------------------------------------- the envelope


@dataclass
class Fields:
    """GPU arrays kept for calibration and the second position."""

    distance: object
    distance_open: object
    thickness: object
    cuff: object | None
    core: object = None


def prepare_fields(
    background,
    spacing,
    vertex_indices,
    vertex_mm,
    recipe,
    spec,
    sleeves=None,
):
    """Distances and the smoothed regional thickness on the ROI (all on the GPU)."""
    solid, core = heart_cores(background, spacing, spec.closing_mm, sleeves)
    distance = signed_distance(core, spacing)
    distance_open = signed_distance(solid, spacing) if solid is not core else distance
    thickness = seed_thickness(
        background.shape, vertex_indices, vertex_mm, spacing, recipe.fat["seed_smoothing_mm"]
    )
    return Fields(distance, distance_open, thickness, None, distance < 0)


def compose_level(fields, gain, spacing, recipe, spec):
    level = layer_level(fields.distance, fields.thickness, gain, spacing, spec.smoothing_mm)
    if fields.cuff is not None:
        level = smooth_min(level, fields.cuff, recipe.coronary["union_blend_mm"])
    return level


def fat_volume_ml_of(level, eligible, spacing):
    return Occupancy(level, level * 0 + 1, eligible, spacing, 0.0, samples=2).volumes(0.0, 0.0)[
        str(FAT)
    ]


def expansion_codes(document_classes):
    """Source classes the fat, film and sac may displace outside the base eligibility."""
    names = ("Mediastinum", "Subcutaneous tissue", "Soft tissue (body)", "Soft tissue (other)")
    codes = [
        int(k)
        for k, v in document_classes.items()
        if "lung" in v["name"].lower() or v["name"] in names
    ]
    return tuple(sorted({*codes, 2001, 2002, 2003, 2005}))


class SwellingExceedsTarget(ValueError):
    """The fat volume cannot be met: a vanishing regional layer plus the swellings exceeds it."""

    def __init__(self, achieved, target, gain, tolerance):
        super().__init__(
            f"Fat volume {achieved:.1f} mL misses the {target:.1f} mL target by more than "
            f"{tolerance:.0%} (gain {gain:.3f}); the swellings alone may exceed it"
        )
        self.achieved, self.target = achieved, target


def build_envelope(
    background,
    eligible,
    low,
    spacing,
    vertex_indices,
    vertex_mm,
    recipe,
    *,
    fat_volume_ml=None,
    area_ratio=1.0,
    cuff=None,
    expand_codes=(),
    fields=None,
    close_envelope=True,
    sleeves=None,
):
    """Reference-position ``ContinuousEnvelope`` of the v2 composition and its report.

    This is the model fat of a heart whose mesh has none (no label 2001, the Karlsruhe reference
    heart); a heart with simulated fat is composed by ``fixed_sac.build_envelope`` instead.

    ``fat_volume_ml`` is the fat volume (regional layer plus pericoronary swellings) the global
    thickness gain is solved for (recipe default when None); the regional thicknesses are only
    ratios. ``area_ratio`` scales the fluid film only.

    ``background``/``eligible`` are the ROI arrays of the restored source (``eligible`` is the
    base eligibility before the cuff); ``vertex_indices`` are epicardial vertex coordinates in
    ROI voxel units and ``vertex_mm`` their thickness targets; ``cuff`` is ``(centers in ROI
    voxel units, radius mm)`` or None. ``close_envelope`` (the recipe's
    ``fat.envelope_closing_mm`` > 0): the level is the one closed envelope of the fat
    (``outer_envelope_level``), so fluid film and sac lie once on the outside and the pockets
    and grooves hold fat only; False keeps the layered level of the fat (a preliminary pass).
    """
    import time

    timings = {}
    spec = recipe.reference_spec(area_ratio)
    clock = time.perf_counter()
    if fields is None:
        fields = prepare_fields(
            background,
            spacing,
            vertex_indices,
            vertex_mm,
            recipe,
            spec,
            sleeves,
        )
    if cuff is not None:
        fields.cuff = cuff_level(background.shape, cuff[0], cuff[1], spacing)
    _sync(timings, "distance_and_thickness_fields", clock)

    clock = time.perf_counter()
    cupy, _ndi = _gpu()
    target = recipe.default_fat_volume_ml if fat_volume_ml is None else float(fat_volume_ml)
    # Expanded eligibility first: the cuff and a thicker layer may reach lung and generic tissue.
    allowed = cupy.asarray(np.isin(background, expand_codes))
    elig = cupy.asarray(eligible)
    weight = fluid_weight_field(fields.thickness, recipe)
    reach = 2.5 + spec.sac_mm + 2.0

    def eligibility(level):
        return elig | (allowed & (level < reach))

    closing_mm = float(recipe.fat.get("envelope_closing_mm", 0.0)) if close_envelope else 0.0

    def level_at(gain, closed, with_cuff=True):
        saved = fields.cuff
        if not with_cuff:
            fields.cuff = None
        try:
            level = compose_level(fields, gain, spacing, recipe, spec)
            if closed and closing_mm > 0:
                level = outer_envelope_level(
                    level, fields.core, spacing, closing_mm, spec.smoothing_mm
                )
            return level
        finally:
            fields.cuff = saved

    def volume_at(gain, closed=False, with_cuff=True):
        level = level_at(gain, closed, with_cuff)
        return fat_volume_ml_of(level, eligibility(level), spacing)

    tolerance = recipe.fat_volume_tolerance

    def solve(goal):
        """Gain whose unclosed fat volume is ``goal`` (bisection on log gain)."""
        lo, hi = np.log(0.001), np.log(4.0)
        gain, achieved = 1.0, None
        for _ in range(18):
            gain = float(np.exp(0.5 * (lo + hi)))
            achieved = volume_at(gain)
            if abs(achieved - goal) <= 0.25 * tolerance * goal:
                break
            lo, hi = (np.log(gain), hi) if achieved < goal else (lo, np.log(gain))
        return gain, achieved

    pockets_ml = 0.0
    gain, achieved = solve(target)
    if closing_mm > 0:
        # the closing adds the fat of the pockets and grooves it bridges: the unclosed goal is the
        # target less that (it varies slowly with the gain)
        for _ in range(4):
            closed_ml = volume_at(gain, closed=True)
            if abs(closed_ml - target) <= 0.25 * tolerance * target:
                break
            pockets_ml = closed_ml - volume_at(gain)
            gain, _ = solve(max(target - pockets_ml, 0.05 * target))
        achieved = volume_at(gain, closed=True)
        if abs(achieved - target) > tolerance * target:
            # a pocket bridged at this gain makes the closed volume jump: bisect it directly
            # (it grows with the gain)
            lo, hi = np.log(0.001), np.log(4.0)
            for _ in range(16):
                gain = float(np.exp(0.5 * (lo + hi)))
                achieved = volume_at(gain, closed=True)
                if abs(achieved - target) <= 0.25 * tolerance * target:
                    break
                lo, hi = (np.log(gain), hi) if achieved < target else (lo, np.log(gain))
        pockets_ml = achieved - volume_at(gain)
    if abs(achieved - target) > tolerance * target:
        raise SwellingExceedsTarget(achieved, target, gain, tolerance)
    swelling_ml = (
        achieved - volume_at(gain, closed=closing_mm > 0, with_cuff=False)
        if fields.cuff is not None
        else 0.0
    )
    level = level_at(gain, True)
    elig = eligibility(level)
    _sync(timings, "fat_level_and_volume_calibration", clock)

    clock = time.perf_counter()
    occupancy = Occupancy(level, weight, elig, spacing, 3.5 + spec.sac_mm)
    scale = calibrate_fluid_scale(occupancy, spec.fluid_volume_ml, spec.sac_mm)
    volumes = occupancy.volumes(scale, spec.sac_mm)
    _sync(timings, "fluid_scale_and_volumes", clock)

    envelope = ContinuousEnvelope(
        np.asarray(background),
        cupy.asnumpy(elig),
        cupy.asnumpy(level),
        cupy.asnumpy(weight),
        np.asarray(low),
        spacing,
        float(scale),
        spec,
    )
    report = {
        "policy": POLICY,
        "recipe_sha256": recipe.sha256,
        "area_ratio": area_ratio,
        "fat_gain": gain,
        "fat_volume_target_ml": target,
        "fat_volume_calibration_ml": achieved,
        "fat_volume_relative_error": (achieved - target) / target,
        "pericoronary_swelling_added_ml": swelling_ml,
        "envelope_closing_mm": closing_mm,
        "envelope_pocket_fat_ml": pockets_ml,
        "occupied_volume_ml": volumes,
        "fluid_scale_mm": float(scale),
        "timings_s": timings,
    }
    return envelope, fields, report


def _sync(timings, name, clock):
    import time

    torch.cuda.synchronize()
    timings[name] = time.perf_counter() - clock


def transport_owner(reference, position_owner, allowed_codes):
    """The reference field with a position's own background and eligibility, expanded over
    ``allowed_codes`` wherever the layers reach (the second, rigidly transported position)."""
    cupy, ndi = _gpu()
    level = cupy.asarray(reference.level_mm)
    weight = cupy.asarray(reference.fluid_weight)
    shape = position_owner.background.shape
    low = position_owner.low if position_owner.level_low is None else position_owner.level_low
    cells = torch.stack(
        torch.meshgrid(
            *[torch.arange(n, device="cuda", dtype=torch.float64) for n in shape], indexing="ij"
        ),
        -1,
    ).reshape(-1, 3) + torch.as_tensor(position_owner.low, device="cuda", dtype=torch.float64)
    matrix = torch.as_tensor(position_owner.query_matrix, device="cuda", dtype=torch.float64)
    offset = torch.as_tensor(position_owner.query_offset, device="cuda", dtype=torch.float64)
    shifted = cells @ matrix + offset - torch.as_tensor(low, device="cuda", dtype=torch.float64)
    coords = cupy.asarray(shifted.T.contiguous().float())
    sampled = ndi.map_coordinates(level, coords, order=1, mode="nearest")
    film = reference.fluid_scale_mm * ndi.map_coordinates(weight, coords, order=1, mode="nearest")
    reaches = (sampled < film + reference.spec.sac_mm).reshape(shape)
    expand = reaches & cupy.asarray(np.isin(position_owner.background, allowed_codes))
    return replace(
        position_owner,
        level_mm=reference.level_mm,
        fluid_weight=reference.fluid_weight,
        fluid_scale_mm=reference.fluid_scale_mm,
        spec=reference.spec,
        eligible=position_owner.eligible | cupy.asnumpy(expand),
    )


# ---------------------------------------------------------------- classification and audits


def cell_codes(envelope):
    """The class of every cell center of the envelope box (GPU), as ``query`` returns it."""
    level = _tensor(envelope.level_mm)
    weight = _tensor(envelope.fluid_weight)
    background = torch.as_tensor(
        np.asarray(envelope.background, dtype=np.int32), device="cuda"
    ).long()
    eligible = torch.as_tensor(np.asarray(envelope.eligible), device="cuda")
    film = envelope.fluid_scale_mm * weight
    codes = background.clone()
    codes = torch.where(eligible & (level < 0), FAT, codes)
    codes = torch.where(eligible & (level >= 0) & (level < film), FLUID, codes)
    codes = torch.where(
        eligible & (level >= film) & (level < film + envelope.spec.sac_mm), SAC, codes
    )
    return codes


def layer_components(envelope):
    """6-connected component counts and sizes (voxels) of fat, fluid and sac cells."""
    cupy, ndi = _gpu()
    codes = cupy.asarray(cell_codes(envelope))
    out = {}
    for code in (FAT, FLUID, SAC):
        labelled, count = ndi.label(codes == code)
        sizes = np.sort(cupy.asnumpy(cupy.bincount(labelled.ravel())[1:]))[::-1]
        out[str(code)] = {
            "components_6_connected": int(count),
            "largest_voxels": int(sizes[0]) if len(sizes) else 0,
            "voxels": int(sizes.sum()),
            "components_under_10_voxels": int((sizes < 10).sum()),
            "largest_fraction": float(sizes[0] / sizes.sum()) if len(sizes) else 0.0,
        }
    return out
