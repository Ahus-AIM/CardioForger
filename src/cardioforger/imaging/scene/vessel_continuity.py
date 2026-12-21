"""Is each vessel tube one lumen from its chamber to the chest's own vessel? (a recorded measure)

A tube replaces the part of a great vessel next to the heart; the blood of its chamber must reach
the blood of the chest's own vessel through it, and its lumen must not be pinched on the way. The
measure is made on the painted 0.5 mm raster (``circuits.SPACING_M``), per tube and frame, with
the strict circuit classes of ``circuits``:

* the corridor of a tube is the blood voxels of its circuit within ``CORRIDOR_MM`` of its lumen
  radius from its centerline, in slabs of 1 mm at the stations of the path (every
  ``STATION_MM``) and ``BEYOND_MM`` straight beyond its end;
* ``chamber_linked``: the corridor component at the first two stations lies in a 6-connected
  component of the whole raster that holds the chamber's own blood;
* ``chest_linked``: the same corridor component reaches blood of the chest's own vessel (class
  2830 or 2831 of the circuit) at the stations ``CHEST_FROM_MM`` or more beyond the tube's end;
* ``min_section_ratio``: the smallest cross-section of that component (voxels of the slab times
  the voxel volume over 1 mm) over the nominal ``pi r^2``, from the second station to the end.

A tube whose lumen radius at its end is below ``TAPER_RADIUS_MM`` (a voxel of the 1.5 mm scene
raster) cannot be resolved where it meets the chest's vessel: its chest link is recorded, not
asked (``tapers_below_raster``). The measure has no limit that refuses; it records flags with
provisional figures (``PROVISIONAL``), to become a verdict only when all hearts of the cohort
have been measured.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

STATION_MM = 1.0
BEYOND_MM = 12.0
CHEST_FROM_MM = 2.0
CORRIDOR_MM = 1.0
TAPER_RADIUS_MM = 1.5
RATIO_FLAG = 0.5
RATIO_LIMIT = 0.15
PROVISIONAL = (
    "provisional figures of 6 December 2026, set on three hearts (532, 748, 853): section ratio "
    "flag below 0.5 and below 0.15, taper radius 1.5 mm; to be revisited when all hearts are "
    "measured"
)
DEFINITION = (
    "vessel continuity: per tube and frame of the painted 0.5 mm raster, whether the corridor of "
    "the tube (blood of its circuit within the lumen radius plus 1 mm of its centreline, stations "
    "of 1 mm, 12 mm straight beyond the end) is one 6-connected lumen from the blood of its "
    "chamber to the chest's own vessel blood of its circuit, and the smallest cross-section of "
    "that lumen over the nominal section; a tube that tapers below 1.5 mm at its end is not asked "
    "for the chest link"
)
SYSTEM_BLOOD = {
    "aorta": ("left", "lumen:LV"),
    "pulmonary_artery": ("right", "lumen:RV"),
    "pulmonary_vein": ("left", "lumen:LA"),
    "svc": ("right", "lumen:RA"),
    "ivc": ("right", "lumen:RA"),
}
"""Circuit and chamber blood class of each tube system (the chamber that a vessel ends in or "
"leaves)."""


def _unit(v):
    return v / max(float(np.linalg.norm(v)), 1e-12)


def stations(path_mm, radius_mm):
    """Stations every ``STATION_MM`` along the path and ``BEYOND_MM`` beyond its end: points [S,3],
    lumen radius [S], tangents [S,3], the number of stations inside the tube and the length (mm)."""
    path_mm, radius_mm = np.asarray(path_mm, np.float64), np.asarray(radius_mm, np.float64)
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path_mm, axis=0), axis=1))])
    total = float(arc[-1])
    grid = np.arange(0.0, total + BEYOND_MM + 1e-9, STATION_MM)
    inside = grid <= total
    points = np.zeros((len(grid), 3))
    radii = np.zeros(len(grid))
    for dim in range(3):
        points[inside, dim] = np.interp(grid[inside], arc, path_mm[:, dim])
    radii[inside] = np.interp(grid[inside], arc, radius_mm)
    end = _unit(path_mm[-1] - path_mm[-2])
    for q in np.nonzero(~inside)[0]:
        points[q] = path_mm[-1] + (grid[q] - total) * end
        radii[q] = radius_mm[-1]
    step = np.gradient(points, axis=0)
    tangents = step / np.maximum(np.linalg.norm(step, axis=1, keepdims=True), 1e-12)
    return points, radii, tangents, int(inside.sum()), total, grid


def measure_tube(
    volume, origin_mm, spacing_mm, labels, path_mm, radius_mm, chamber_id, chest_id, chamber_labels
):
    """The record of one tube in the painted ``volume`` (class ids) whose circuit's 6-connected
    components are ``labels`` (0 elsewhere); ``chamber_labels`` the set of components that hold the
    chamber's blood; ``origin_mm`` the corner of voxel [0,0,0] (native mm)."""
    pts, rs, tg, n_in, total, grid = stations(path_mm, radius_mm)
    lo = np.floor((pts.min(0) - rs.max() - 3 - origin_mm) / spacing_mm).astype(int).clip(min=0)
    hi = np.ceil((pts.max(0) + rs.max() + 3 - origin_mm) / spacing_mm).astype(int) + 1
    hi = np.minimum(hi, np.array(labels.shape))
    sl = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi, strict=True))
    sub = labels[sl]
    ii = np.argwhere(sub > 0)
    entry = {
        "tube_length_mm": round(total, 1),
        "radius_start_mm": round(float(radius_mm[0]), 2),
        "radius_end_mm": round(float(radius_mm[-1]), 2),
    }
    if not len(ii):
        return {
            **entry,
            "chamber_linked": False,
            "chest_linked": False,
            "tapers_below_raster": bool(radius_mm[-1] < TAPER_RADIUS_MM),
            "flags": ["no blood of the circuit along the tube"],
        }
    xyz = origin_mm + (ii + lo + 0.5) * spacing_mm
    tree = cKDTree(pts)
    _, near = tree.query(xyz)
    rel = xyz - pts[near]
    axial = (rel * tg[near]).sum(1)
    radial = np.linalg.norm(rel - axial[:, None] * tg[near], axis=1)
    inside = (radial <= rs[near] + CORRIDOR_MM) & (np.abs(axial) <= 0.5 * STATION_MM)
    corridor = np.zeros(sub.shape, bool)
    corridor[tuple(ii[inside].T)] = True
    cl, _ = ndi.label(corridor)
    labelled = cl[tuple(ii[inside].T)]
    station = near[inside]
    classes = volume[sl][tuple(ii[inside].T)]
    start = set(np.unique(labelled[station <= 1]).tolist()) - {0}
    beyond = (station >= n_in + int(CHEST_FROM_MM / STATION_MM)) & (classes == chest_id)
    end = set(np.unique(labelled[beyond]).tolist()) - {0}
    chest_linked = bool(start & end)
    global_start = set(np.unique(labels[sl][tuple(ii[inside].T)][station <= 1]).tolist()) - {0}
    chamber_linked = bool(global_start & chamber_labels)
    keep = np.isin(labelled, list(start & end if chest_linked else start))
    counts = np.bincount(station[keep], minlength=len(pts))
    area = counts * spacing_mm**3 / STATION_MM
    ratio = area / np.maximum(np.pi * rs**2, 1e-9)
    body = np.nonzero((grid >= STATION_MM) & (grid <= total))[0]
    tapers = bool(radius_mm[-1] < TAPER_RADIUS_MM)
    flags = []
    if not chamber_linked:
        flags.append("not linked to the chamber's blood")
    if not chest_linked:
        flags.append(
            "tapers_below_raster: no chest link asked"
            if tapers
            else "not linked to the chest's vessel blood"
        )
    entry.update(
        chamber_linked=chamber_linked, chest_linked=chest_linked, tapers_below_raster=tapers
    )
    if len(body):
        q = body[int(np.argmin(ratio[body]))]
        entry.update(
            min_section_mm2=round(float(area[q]), 2),
            nominal_section_mm2=round(float(np.pi * rs[q] ** 2), 2),
            min_section_ratio=round(float(ratio[q]), 3),
            min_section_at_mm=float(grid[q]),
        )
        if ratio[q] < RATIO_LIMIT:
            flags.append(f"section ratio {ratio[q]:.2f} below {RATIO_LIMIT}")
        elif ratio[q] < RATIO_FLAG:
            flags.append(f"section ratio {ratio[q]:.2f} below {RATIO_FLAG}")
    entry["flags"] = flags
    return entry


def measure_volume(volume, origin_mm, spacing_mm, tubes, ids):
    """``{tube name: record}`` for ``tubes`` = ``{name: (system, path_mm [N,3], lumen radius mm
    [N])}`` in the painted ``volume`` (uint16 class ids, voxel [0,0,0] at ``origin_mm`` native
    mm); ``ids`` the part ids by class name."""
    from cardioforger.imaging import parts as mp
    from cardioforger.imaging.scene import circuits

    left = mp.ids_in(volume, [ids[n] for n in circuits.LEFT_NAMES])
    right = mp.ids_in(volume, [ids[n] for n in circuits.RIGHT_NAMES])
    labels = {"left": ndi.label(left)[0], "right": ndi.label(right)[0]}
    del left, right
    chest = {
        "left": ids["scene:fitted_chest_left_blood"],
        "right": ids["scene:fitted_chest_right_blood"],
    }
    chamber_labels = {}
    out = {}
    for name, (system, path_mm, radius_mm) in tubes.items():
        circuit, chamber = SYSTEM_BLOOD[system]
        key = (circuit, chamber)
        if key not in chamber_labels:
            chamber_labels[key] = set(
                np.unique(labels[circuit][volume == ids[chamber]]).tolist()
            ) - {0}
        out[name] = measure_tube(
            volume,
            np.asarray(origin_mm, np.float64),
            spacing_mm,
            labels[circuit],
            path_mm,
            radius_mm,
            ids[chamber],
            chest[circuit],
            chamber_labels[key],
        )
    return out


MARGIN_M = 0.025
TUBE_MARGIN_M = 0.008
SLAB = 48


def tube_records(prepared, frame, layer=None):
    """``{tube name: (system, path_mm [N,3], lumen radius mm [N])}`` of the chest's tubes at the
    frame, the stored solved frames blended as the scene does, in native millimetres."""
    import torch

    scene = prepared.scene
    layer = layer or next(item for item in scene.layers if hasattr(item, "_root_lumens"))
    tubes = layer.scene.accommodation.tubes
    positions = layer._frame_positions(frame)
    positions = positions.detach().cpu().numpy() if hasattr(positions, "detach") else positions
    f0, f1, w = tubes.weights(positions)
    out = {}
    for index, name in enumerate(tubes.vessel_names):
        selected = np.nonzero(tubes.vessel == index)[0]
        path = (1 - w) * tubes.position_mm[f0][selected] + w * tubes.position_mm[f1][selected]
        radius = (1 - w) * tubes.radius_mm[f0][selected] + w * tubes.radius_mm[f1][selected]
        native = layer.scene.transform.to_native(
            torch.as_tensor(path, dtype=torch.float64), "cpu"
        ).numpy()
        out[name] = (tubes.vessel_system[index], native * 1e3, np.asarray(radius, np.float64))
    return out


def measure_frame(prepared, frame, spacing_m=0.0005, *, layer=None, cache=None):
    """The records of every tube of one frame of a prepared scanner job, from a raster painted at
    ``spacing_m`` over the heart box and 25 mm beyond it joined with the box of every tube and 8 mm
    around it: ``{"spacing_mm", "tubes": {name: record}}``."""
    import torch

    from cardioforger.imaging import parts as mp
    from cardioforger.imaging.volume import VoxelGrid

    cache = cache or prepared.cache
    tubes = tube_records(prepared, frame, layer)
    positions = np.asarray(frame.positions_m, np.float64)
    low, high = positions.min(0) - MARGIN_M, positions.max(0) + MARGIN_M
    for _, path_mm, radius_mm in tubes.values():
        reach = (float(radius_mm.max()) + 3.0) * 1e-3 + TUBE_MARGIN_M
        low = np.minimum(low, path_mm.min(0) * 1e-3 - reach)
        high = np.maximum(high, path_mm.max(0) * 1e-3 + reach)
    low = np.floor(low / spacing_m) * spacing_m
    shape = tuple(int(n) for n in np.ceil((high - low) / spacing_m - 1e-9))
    volume = np.zeros(shape, np.uint16)
    with torch.no_grad():
        for z0 in range(0, shape[2], SLAB):
            n = min(SLAB, shape[2] - z0)
            grid = VoxelGrid((low[0], low[1], low[2] + z0 * spacing_m), spacing_m, (*shape[:2], n))
            cache.clear()
            painted = cache.get(frame, prepared.parts, grid, prepared.scene).part_id
            volume[:, :, z0 : z0 + n] = painted.cpu().numpy().astype(np.uint16)
            cache.clear()
    records = measure_volume(volume, low * 1e3, spacing_m * 1e3, tubes, mp.part_ids())
    return {"spacing_mm": spacing_m * 1e3, "tubes": records}


def summary(frames, numbers=None):
    """The flags of a cine's records by tube: ``{tube: {flag: [phase numbers]}}``; ``numbers`` are
    the 1-based phase numbers of ``frames`` (all phases in order when omitted)."""
    out = {}
    numbers = range(1, len(frames) + 1) if numbers is None else numbers
    for number, frame in zip(numbers, frames, strict=True):
        for name, record in frame["tubes"].items():
            for flag in record["flags"]:
                out.setdefault(name, {}).setdefault(flag, []).append(number)
    return out


CAPTION_RADIUS_MM = 2.0
CAPTION_RATIO = 1.0 / 3.0


def caption_sentence(views):
    """The caption sentence of a cine's continuity records, from the records alone.

    ``views`` is ``{view: the ground truth's "vessel_continuity" block}`` (its ``phases`` and
    ``frames``). It names every tube of nominal lumen radius ``CAPTION_RADIUS_MM`` or more (the
    larger of its radii at the two ends) whose section ratio is below ``CAPTION_RATIO`` or whose
    chest link is lost (a tube that tapers below the raster is not asked for it) in a measured
    phase, with the phases and its smallest ratio. A tube is a fact of the record, not a verdict
    of the image."""
    named, measured = {}, []
    for view, block in views.items():
        measured.append(f"{view} {', '.join(str(n) for n in block['phases'])}")
        for number, frame in zip(block["phases"], block["frames"], strict=True):
            for name, record in frame["tubes"].items():
                radius = max(record["radius_start_mm"], record["radius_end_mm"])
                if radius < CAPTION_RADIUS_MM:
                    continue
                ratio = record.get("min_section_ratio", 0.0)
                low = ratio < CAPTION_RATIO
                cut = not record["chest_linked"] and not record["tapers_below_raster"]
                if not (low or cut):
                    continue
                entry = named.setdefault(
                    name, {"radius": radius, "ratio": ratio, "low": {}, "cut": {}}
                )
                entry["ratio"] = min(entry["ratio"], ratio)
                if low:
                    entry["low"].setdefault(view, []).append(number)
                if cut:
                    entry["cut"].setdefault(view, []).append(number)
    where = "; ".join(measured)
    head = f"Vessel continuity (painted 0.5 mm raster; phases measured: {where}): "
    if not named:
        return (
            head
            + f"no tube of nominal lumen radius {CAPTION_RADIUS_MM:g} mm or more has a section "
            f"ratio below one third or a lost link to the chest's vessel blood."
        )

    def phases(found):
        return ", ".join(f"{view} {', '.join(str(n) for n in ns)}" for view, ns in found.items())

    parts = []
    for name, entry in sorted(named.items()):
        facts = []
        if entry["low"]:
            facts.append(f"section ratio below one third in {phases(entry['low'])}")
        if entry["cut"]:
            facts.append(f"link to the chest's vessel blood lost in {phases(entry['cut'])}")
        parts.append(
            f"{name} (radius up to {entry['radius']:.1f} mm; smallest ratio "
            f"{entry['ratio']:.2f}): {'; '.join(facts)}"
        )
    return (
        head
        + f"tubes of nominal lumen radius {CAPTION_RADIUS_MM:g} mm or more with a section ratio "
        "below one third or a lost link to the chest's vessel blood: " + "; ".join(parts) + "."
    )
