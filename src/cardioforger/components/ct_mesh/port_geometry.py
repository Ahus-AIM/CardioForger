"""The flow ports of a fitted heart mesh: the check that the flow replay's prescribed ports need.

The resolved-flow replay prescribes a flow through every external port (the aortic and pulmonary
outlet caps, the two caval and four pulmonary-venous inlet caps, the coronary sinus mouth). A cap
that is small, flat or a long ellipse for the flow it must carry, or a vein stub that pinches off
behind its mouth, gives a replay that passes its own gates with a useless field (blood at 50 to
90 m/s at the port) after the preparation, the beat and 15 minutes of replay. The replay's
port-passage report names such ports after the fact; this module measures the same things on the
static fitted heart, on the CPU in a few seconds, so the build can refuse or warn first
(``python -m cardioforger.components.ct_mesh.port_geometry NAME=FIT/mesh.npz ...``).

Per port, from ``nodes``, ``triangles`` and ``surface_ids`` of a fit's ``mesh.npz`` or the heart
stage's ``heart.npz`` (a path or a mapping of the arrays):

* ``cap_area_mm2``, ``rim_aspect_ratio`` and ``rim_planarity_rms_mm`` / ``rim_planarity_max_mm``:
  ``port_passage_report.cap_measures`` itself on the static cap (its rim from ``_rim``). The replay
  measures these on the moved cap at the port's strongest flow; the static cap is the cap at the
  CT phase, which differs by the deformation of the beat (a few per cent in area on the replays).
* the narrowest passage behind the cap: the replay's profile slabs the *fluid mask* of a frame
  perpendicular to the cap axis; here the same slabs cut the closed triangulated pool surface
  (the chamber, or the artery lumen, with its caps), at the same 2 mm steps, as blood area and
  inscribed width of the section connected to the axis. ``neck_*`` is the narrowest section
  between the cap and the chamber body (the first section wider than 1.5 cap areas). It differs
  from the replay's measure by the cell size of the fluid mask (the replay's width counts cells of
  about 1 to 2 mm; here the section is sampled every 0.75 mm) and by the beat's deformation.
* the flow-based normalization (see ``LIMITS``): the cap area against the area of the valve the
  same flow passes, which scales with the heart (and with the circulation scaling), as the
  expected peak flow is not known before the beat.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

GATE = "port_geometry"

# Surfaces of the fitted heart mesh.
RV_CAVITY, LV_CAVITY, RA_CAVITY, LA_CAVITY = 130, 131, 132, 133
MITRAL_DISK, TRICUSPID_DISK, AORTIC_DISK, PULMONARY_DISK = 171, 172, 173, 174
AORTIC_WALL, AORTIC_OUTLET, PULMONARY_OUTLET, PULMONARY_LUMEN = 175, 176, 177, 178
CAVAL_CAPS, PULMONARY_VEIN_CAPS, CORONARY_SINUS_CAP = (181, 182), (183, 184, 185, 186), 187
OSTIA = 188  # coronary ostia disks of the aortic lumen (present once the coronaries are in)

SECTION_STEP_MM = 0.75  # sampling of a section (the replay samples half a cell)
SECTION_DEPTHS_MM = np.arange(1.0, 61.0, 2.0)  # slabs behind the cap, as the replay's 2 mm steps
SECTION_HALF_WIDTH_MM = 22.0
CAP_BOWL_MARGIN_MM = (
    0.5  # sections shallower than the cap's own planarity (max) plus this are skipped
)
TAPER_FRACTION = 0.6  # rows below this share of the widest section after it are the end wall
BODY_FACTOR = 1.5  # the axis has reached the chamber at the first section wider than this many caps

# Limits (refuse / warn) per quantity. They rest on the hearts whose replay is known (250, 464,
# 395, 626 refit, 879 and the 4 December records of 375 and 146) and on the fits of 373, 395, 626,
# the 375 control and four round 2 fits: a handful of
# hearts per quantity, thinnest for the speed estimate (clean 0.9-1.9, flagged 2.5 and 2.8).
OUTLETS = ("aortic", "pulmonary")
# Outlet rim aspect (principal extents of the cap rim): clean replays 1.04-1.44, the pulmonary
# outlet of 879 (a 2.1 : 1 ellipse with a jet) 2.10, 626's (peak speed 9.2 m/s) 3.86.
OUTLET_ASPECT_WARN, OUTLET_ASPECT_REFUSE = 1.8, 2.5
# Vein cap rim aspect (the caval and pulmonary vein caps): the venous inflow is slow, so a long
# cap is no speed problem, but the coronary stage marches a tube behind every vein cap and a slot
# (the inferior caval cap of an 879 fit, 5.56 : 1, cover radius 16.6 mm) finds none. Clean and built
# fits 1.0-2.43 (a 298 fit's superior cava), the near miss 2.69 (a 395 fit, planarity 1.5 mm).
VEIN_ASPECT_WARN, VEIN_ASPECT_REFUSE = 1.8, 2.5
# Coarse wall faces (mm2, reference positions): the cell-owned faces of the four chamber cavity
# surfaces. Clean fits and the template have a largest face of 8 to 17 mm2 (the old 375 control 27,
# 2 faces over 15) against a median of 1.1 to 2.4; fits whose registration pulled a patch of wall
# out into a sheet have 69 to 193 (626 four times, 715), 6 to 32 faces over 15 and 2 to 10 over 30;
# the flow replay's wall leak concentrates on them (86 % of the right gross leak on 1 % of them).
WALL_FACE_WARN_MM2, WALL_FACE_REFUSE_MM2 = 20.0, 60.0
WALL_FACE_COUNT = 5  # faces over 15 mm2 (warn) or over 30 mm2 (refuse)
WALL_SURFACES = {"RV": RV_CAVITY, "LV": LV_CAVITY, "RA": RA_CAVITY, "LA": LA_CAVITY}
# Cap rim planarity (rms distance of the rim nodes to their plane, mm), a warning on every judged
# port: replay ports with a flux error under 3 % of the port's peak have 0.00-0.51; 879's pulmonary
# outlet 0.77 (jet) and its left upper pulmonary vein 0.81 (9.1 % flux error), 626's outlet 1.07.
# A warning only: the aspect, the neck and the speed estimate carry the refusals.
CAP_PLANARITY_WARN_MM = 0.6
# Neck over cap area (narrowest section between the cap and the chamber body, share of the cap
# area): clean replays 0.50-1.0 (the lowest, 464 and 879 cava, 0.50), the caval stubs that pinched
# in the replay 0.28 (375), 0.34 (146), 0.37 (626 refit); the replay measures a more severe neck
# than the static one (626 refit: replay 1 cell, static 0.37).
NECK_OVER_CAP_WARN, NECK_OVER_CAP_REFUSE = 0.60, 0.42
# Inferior caval stub length (``body_depth_mm``: depth behind the cap of the first section wider
# than 1.5 cap areas), a warning only. A stub matched to its CT cut is the template's 20 mm tube
# behind the cut: 21-39 mm on 43 of the 45 matched fits and records (the template 24; 281 at 51 and
# p2-118 at 43 are older or experimental recipes). The stub the template keeps when the fit does
# not match the cut (a long stub with a neck in front of the atrium) is 41-59 mm on 20 of the 21
# unmatched fits (143, 258, 298, 301, 375, 424, 427, 715, 847; 301 and 298 replay with 8-10 m/s
# jets in it; one has no wide body). Not applied to the superior cava, whose matched stub is
# 27-59 mm.
CAVAL_STUB_WARN_MM = 40.0
# Estimated mean prescribed speed at peak flow of an outlet (m/s): the build cannot know the beat's
# peak flow, so it is estimated from the fitted ventricles, ``PEAK_FLOW_PER_VOLUME`` times the mean
# of the LV and RV cavity volumes (peak flow over that mean volume: 3.5-4.4 per second on the
# pulmonary and aortic outlets of 395, 464, 626, 879; 4.0 used), divided by the cap area. The
# replay flags a prescribed peak above 4 m/s, about twice the mean: clean outlets 0.9-1.9, 879
# 2.5, 626 2.8.
PEAK_FLOW_PER_VOLUME = 4.0  # per second
MEAN_SPEED_WARN_M_S, MEAN_SPEED_REFUSE_M_S = 2.0, 2.6
# The coronary sinus mouth is measured but not judged: its static cap is not a clean disk (several
# boundary cycles, rim aspect about 6 on every heart) while the replay's port 6 is a different cap.
JUDGED = {"aortic", "pulmonary", "svc", "ivc", "pv_rs", "pv_ri", "pv_ls", "pv_li"}
# the measures the limits read (each present port has them; the speed estimate only for outlets)
JUDGED_MEASURES = (
    "cap_area_mm2",
    "rim_aspect_ratio",
    "rim_planarity_rms_mm",
    "neck_over_cap_area",
    "mean_speed_estimate_m_s",
)


class PortGeometryError(RuntimeError):
    """A fitted heart whose flow ports the replay cannot carry; ``gate`` names it and ``numbers``
    has the measures of every port."""

    def __init__(self, message, numbers):
        super().__init__(f"{GATE}: {message}")
        self.gate = GATE
        self.numbers = numbers


def _arrays(heart):
    if isinstance(heart, (str, Path)):
        with np.load(heart) as saved:
            return {key: saved[key] for key in saved.files}
    return heart


def _cap_axis(nodes, triangles):
    """Center of a cap, its unit axis into the lumen (opposite to its outward area vector) and its
    area (nodes in mm)."""
    p = nodes[triangles]
    vector = 0.5 * np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    centre = nodes[np.unique(triangles)].mean(0)
    normal = vector.sum(0)
    return centre, -normal / np.linalg.norm(normal), float(np.linalg.norm(vector, axis=1).sum())


def _section(triangle_xyz, centre, e1, e2, axis, depth, gu, gv):
    """Grid points inside the closed surface cut by the plane ``depth`` mm along the axis: the
    parity of the crossings of the section polygon by a ray towards +u."""
    rel = triangle_xyz - centre
    w = rel @ axis - depth
    above = w > 0
    cut = above.any(1) & ~above.all(1)
    if not cut.any():
        return np.zeros(gu.shape, bool)
    w, rel = w[cut], rel[cut]
    ends = np.zeros((len(w), 2, 2))
    count = np.zeros(len(w), int)
    for i, j in ((0, 1), (1, 2), (2, 0)):
        straddle = (w[:, i] > 0) != (w[:, j] > 0)
        f = w[:, i] / np.where(straddle, w[:, i] - w[:, j], 1.0)
        point = rel[:, i] + f[:, None] * (rel[:, j] - rel[:, i])
        rows = np.flatnonzero(straddle)
        ends[rows, count[rows]] = np.stack([point[rows] @ e1, point[rows] @ e2], 1)
        count[rows] += 1
    a, b = ends[:, 0], ends[:, 1]
    flat = gv.ravel()[:, None]
    ay, by = a[:, 1][None], b[:, 1][None]
    crossing = (ay > flat) != (by > flat)
    with np.errstate(divide="ignore", invalid="ignore"):
        ux = a[:, 0][None] + (flat - ay) * (b[:, 0] - a[:, 0])[None] / (by - ay)
    hits = crossing & (ux > gu.ravel()[:, None])
    return (hits.sum(1) % 2 == 1).reshape(gu.shape)


def passage_sections(nodes_mm, pool_triangles, cap_triangles):
    """Blood sections behind a cap along its axis: rows ``(depth_mm, area_mm2, width_mm)`` of the
    part of the pool section connected to the axis, and the cap area. As in the replay's profile
    the section window is centered on the centroid of the previous section's passage, so a vessel
    that bends is followed; rows after the pool has ended (no blood) are dropped."""
    centre, axis, cap_area = _cap_axis(nodes_mm, cap_triangles)
    helper = np.array([1.0, 0, 0]) if abs(axis[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(axis, helper)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(axis, e1)
    g = np.arange(-SECTION_HALF_WIDTH_MM, SECTION_HALF_WIDTH_MM + 1e-9, SECTION_STEP_MM)
    gu, gv = np.meshgrid(g, g, indexing="ij")
    mid = len(g) // 2
    xyz = nodes_mm[pool_triangles]
    rows, started = [], False
    offset = np.zeros(2)  # in-plane position of the followed passage center (e1, e2)
    for depth in SECTION_DEPTHS_MM:
        blood = _section(xyz, centre, e1, e2, axis, depth, gu + offset[0], gv + offset[1])
        labels, _ = ndimage.label(blood)
        label = labels[mid, mid]
        if label == 0:  # the axis point is outside the pool: the nearest blood
            if not blood.any():
                if started:
                    break
                rows.append((float(depth), 0.0, 0.0))
                continue
            _, (ii, jj) = ndimage.distance_transform_edt(labels == 0, return_indices=True)
            label = labels[ii[mid, mid], jj[mid, mid]]
        part = labels == label
        width = 2.0 * float(ndimage.distance_transform_edt(part).max()) * SECTION_STEP_MM
        rows.append((float(depth), float(part.sum()) * SECTION_STEP_MM**2, width))
        started = True
        offset = offset + np.array([gu[part].mean(), gv[part].mean()])
    return _without_end_taper(rows), cap_area


def _without_end_taper(rows):
    """Drop the rows where the pool closes: after the widest section the area falls below
    ``TAPER_FRACTION`` of it towards the end wall (the valve disk or the end of the lumen), which
    is the end of the vessel and not a passage."""
    areas = np.array([r[1] for r in rows])
    if len(areas) < 3:
        return rows
    peak = int(areas.argmax())
    keep = len(rows)
    for k in range(peak, len(rows)):
        if areas[k] < TAPER_FRACTION * areas[peak]:
            keep = k
            break
    return rows[:keep]


def neck(sections, cap_area_mm2, body_factor=BODY_FACTOR, min_depth_mm=0.0):
    """Narrowest section between the cap and the chamber body: the sections up to the first one
    larger than ``body_factor`` cap areas, from ``min_depth_mm`` on (a bowl-shaped cap sticks out of
    the first slabs: they cut only part of it). Returns ``(area_mm2, depth_mm, width_mm)``."""
    sections = [row for row in sections if row[0] >= min_depth_mm] or list(sections)
    rows = []
    for depth, area, width in sections:
        if area > body_factor * cap_area_mm2 and rows:
            break
        rows.append((depth, area, width))
    depth, area, width = min(rows, key=lambda r: r[1])
    return area, depth, width


def body_depth(sections, cap_area_mm2, body_factor=BODY_FACTOR, min_depth_mm=0.0):
    """Depth behind the cap (mm) of the first section larger than ``body_factor`` cap areas after
    at least one narrower one: where the axis has reached the chamber body, so the length of the
    stub tube; ``None`` when no section is that wide (the pool ends first)."""
    rows = [row for row in sections if row[0] >= min_depth_mm] or list(sections)
    for k, (depth, area, _width) in enumerate(rows):
        if k and area > body_factor * cap_area_mm2:
            return float(depth)
    return None


def _boundary_nodes(triangles):
    """Nodes of the edges used by one triangle only (the rim of a cap that is not one directed
    cycle, for the measures that need only the points)."""
    edges = np.sort(
        np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]), axis=1
    )
    unique, count = np.unique(edges, axis=0, return_counts=True)
    return np.unique(unique[count == 1])


def _surface(triangles, ids, *wanted):
    return triangles[np.isin(ids, wanted)]


def _ports(arrays):
    """``{name: (cap surface id, pool surface ids, valve disk id)}`` of the ports the mesh has."""
    from cardioforger.anatomy.vessel_flow_ports import cap_names

    ids = arrays["surface_ids"]
    present = set(np.unique(ids).tolist())
    ports = {}
    ra_pool = (RA_CAVITY, *CAVAL_CAPS, CORONARY_SINUS_CAP, TRICUSPID_DISK)
    la_pool = (LA_CAVITY, *PULMONARY_VEIN_CAPS, MITRAL_DISK)
    ports["aortic"] = (AORTIC_OUTLET, (AORTIC_WALL, AORTIC_DISK, AORTIC_OUTLET, OSTIA), AORTIC_DISK)
    ports["pulmonary"] = (
        PULMONARY_OUTLET,
        (PULMONARY_LUMEN, PULMONARY_DISK, PULMONARY_OUTLET),
        PULMONARY_DISK,
    )
    names, _ = cap_names(
        {
            "triangles": arrays["triangles"],
            "surface_ids": ids,
            "initial_position": np.asarray(arrays["nodes"], float),
        }
    )
    for surface, name in names.items():
        ports[name] = (surface, ra_pool if surface in CAVAL_CAPS else la_pool, None)
    if CORONARY_SINUS_CAP in present:
        ports["coronary_sinus"] = (CORONARY_SINUS_CAP, ra_pool, None)
    return {n: p for n, p in ports.items() if p[0] in present}


def _cavity_volumes_ml(arrays):
    """LV, RV cavity volumes (mL) of the fitted heart from its closed cavity surfaces, as the
    solver's own ``cavity_volumes``; ``None`` where the surfaces are missing."""
    import torch

    from cardioforger.mechanics.boundary import cavity_volumes

    ids = np.asarray(arrays["surface_ids"])
    if not all((ids == s).any() for s in (RV_CAVITY, LV_CAVITY, RA_CAVITY, LA_CAVITY)):
        return None
    nodes = torch.as_tensor(np.asarray(arrays["nodes"], float), dtype=torch.float64)
    surfaces = {
        s: torch.as_tensor(np.asarray(arrays["triangles"])[ids == s])
        for s in (RV_CAVITY, LV_CAVITY, RA_CAVITY, LA_CAVITY)
    }
    lv, ra, rv, la = (float(v) * 1e6 for v in cavity_volumes(nodes, surfaces))
    return {
        "LV_ml": lv,
        "RV_ml": rv,
        "RA_ml": ra,
        "LA_ml": la,
        "mean_ventricle_ml": 0.5 * (lv + rv),
    }


def _valve_areas_mm2(nodes_mm, triangles, ids):
    def area(surface):
        t = nodes_mm[triangles[ids == surface]]
        return float(
            0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1).sum()
        )

    return {s: area(s) for s in (MITRAL_DISK, TRICUSPID_DISK, AORTIC_DISK, PULMONARY_DISK)}


def port_entry(nodes_mm, pool_triangles, cap_triangles, measure_neck=True):
    """The measures of one port from its cap and the closed pool surface behind it (nodes in mm):
    the replay's cap measures and the narrowest passage behind the cap."""
    from cardioforger.flow.coarse_flow_geometry import _rim
    from cardioforger.flow.port_passage_report import cap_measures

    try:
        rim, rim_note = _rim(cap_triangles), None
    except ValueError as error:  # not one coherent cycle: the boundary nodes of the cap
        rim, rim_note = _boundary_nodes(cap_triangles), str(error)
    # ``cap_measures`` takes the positions in mm here: its "_m2" and "_m" are mm2 and mm
    measures = cap_measures(nodes_mm, cap_triangles, rim)
    cap_area = measures["area_m2"]
    entry = {
        "cap_area_mm2": cap_area,
        "rim_aspect_ratio": measures["rim_aspect_ratio"],
        "rim_planarity_rms_mm": measures["rim_planarity_rms_m"],
        "rim_planarity_max_mm": measures["rim_planarity_max_m"],
        "rim_note": rim_note,
        "cap_equivalent_radius_mm": float(np.sqrt(cap_area / np.pi)),
    }
    if not measure_neck:  # recorded, not judged (the coronary sinus mouth)
        entry |= {"neck_area_mm2": None, "neck_depth_mm": None, "neck_width_mm": None}
        entry |= {"neck_over_cap_area": None, "neck_equivalent_radius_mm": None, "sections_mm": []}
        entry["body_depth_mm"] = None
        return entry
    rows, _ = passage_sections(nodes_mm, pool_triangles, cap_triangles)
    area, depth, width = neck(
        rows, cap_area, min_depth_mm=measures["rim_planarity_max_m"] + CAP_BOWL_MARGIN_MM
    )
    entry |= {
        "neck_area_mm2": area,
        "neck_depth_mm": depth,
        "neck_width_mm": width,
        "neck_over_cap_area": area / cap_area if cap_area else None,
        "neck_equivalent_radius_mm": float(np.sqrt(area / np.pi)),
        "body_depth_mm": body_depth(
            rows, cap_area, min_depth_mm=measures["rim_planarity_max_m"] + CAP_BOWL_MARGIN_MM
        ),
        "sections_mm": [(d, round(a, 1), round(w, 1)) for d, a, w in rows],
    }
    return entry


def measure_ports(heart):
    """Static measures of every flow port of the heart (a ``mesh.npz`` path or its arrays):
    ``{port: {...}}`` (areas mm2, lengths mm), see the module docstring."""
    arrays = _arrays(heart)
    nodes_mm = np.asarray(arrays["nodes"], float) * 1e3
    triangles, ids = np.asarray(arrays["triangles"]), np.asarray(arrays["surface_ids"])
    valves = _valve_areas_mm2(nodes_mm, triangles, ids)
    volumes = _cavity_volumes_ml(arrays)
    ports = _ports(arrays)
    result = {}
    for name, (cap_surface, pool_surfaces, valve) in ports.items():
        entry = port_entry(
            nodes_mm,
            _surface(triangles, ids, *pool_surfaces),
            triangles[ids == cap_surface],
            measure_neck=name in JUDGED,
        )
        entry["cap_surface"] = int(cap_surface)
        cap_area = entry["cap_area_mm2"]
        # valve the flow passes: aortic/pulmonary valve; the cavae against the tricuspid, the
        # pulmonary veins against the mitral valve (their caps summed)
        if valve is not None:
            entry["valve_area_mm2"] = valves[valve]
            entry["cap_over_valve_area"] = cap_area / valves[valve]
        elif name in ("svc", "ivc"):
            entry["valve_area_mm2"] = valves[TRICUSPID_DISK]
            entry["cap_over_valve_area"] = cap_area / valves[TRICUSPID_DISK]
        elif name.startswith("pv_"):
            entry["valve_area_mm2"] = valves[MITRAL_DISK]
            entry["cap_over_valve_area"] = cap_area / valves[MITRAL_DISK]
        if name in OUTLETS and volumes is not None:
            entry["peak_flow_estimate_ml_s"] = PEAK_FLOW_PER_VOLUME * volumes["mean_ventricle_ml"]
            # mL/s over mm2: 1e3 mm3 per mL, then mm/s to m/s
            entry["mean_speed_estimate_m_s"] = entry["peak_flow_estimate_ml_s"] / cap_area
        result[name] = entry
    if volumes is not None:
        result["_volumes_ml"] = volumes
    return result


def limits():
    return {
        "outlet_rim_aspect": {
            "warn_above": OUTLET_ASPECT_WARN,
            "refuse_above": OUTLET_ASPECT_REFUSE,
        },
        "vein_rim_aspect": {"warn_above": VEIN_ASPECT_WARN, "refuse_above": VEIN_ASPECT_REFUSE},
        "wall_face_mm2": {
            "warn_above": WALL_FACE_WARN_MM2,
            "refuse_above": WALL_FACE_REFUSE_MM2,
            "faces_over_15_warn": WALL_FACE_COUNT,
            "faces_over_30_refuse": WALL_FACE_COUNT,
        },
        "cap_rim_planarity_rms_mm": {"warn_above": CAP_PLANARITY_WARN_MM},
        "neck_over_cap_area": {
            "warn_below": NECK_OVER_CAP_WARN,
            "refuse_below": NECK_OVER_CAP_REFUSE,
        },
        "ivc_stub_body_depth_mm": {"warn_above": CAVAL_STUB_WARN_MM},
        "outlet_mean_speed_estimate_m_s": {
            "warn_above": MEAN_SPEED_WARN_M_S,
            "refuse_above": MEAN_SPEED_REFUSE_M_S,
        },
    }


def judge(record, acknowledged=None):
    """Status of every judged port against the limits: ``{"ports": {name: {..., "status",
    "warnings", "refusals"}}, "warning": bool, "refused": [text...]}``; the numbers are those of
    ``measure_ports``. The text of a refusal names the port and the numbers. ``acknowledged`` maps a
    port name to the reason a refusal of that port is accepted (a heart accepted before this check):
    the port keeps its numbers with the status ``refused_acknowledged`` and its refusals move to
    ``acknowledged_refusals``; an acknowledgement of a port that is not refused is an error (a stale
    one cannot hide a later change)."""
    acknowledged = dict(acknowledged or {})
    ports, refused, warned, accepted = {}, [], [], []
    for name, entry in record.items():
        if name.startswith("_"):
            continue
        entry = dict(entry)
        warnings, refusals = [], []
        if name in JUDGED:
            # a comparison with NaN is false: a measure that is not a number would pass every limit
            unmeasured = [
                key
                for key in JUDGED_MEASURES
                if entry.get(key) is not None and not np.isfinite(entry[key])
            ]
            if unmeasured:
                refusals.append(
                    f"the {name} port has measures that are not finite numbers: "
                    f"{', '.join(unmeasured)} (its cap is degenerate)"
                )
            neck = entry["neck_over_cap_area"]
            if neck is not None and neck < NECK_OVER_CAP_REFUSE:
                refusals.append(
                    f"the {name} passage behind its cap narrows to "
                    f"{entry['neck_area_mm2']:.0f} mm2 "
                    f"at {entry['neck_depth_mm']:.0f} mm, {neck:.2f} of the cap's "
                    f"{entry['cap_area_mm2']:.0f} mm2 (limit {NECK_OVER_CAP_REFUSE})"
                )
            elif neck is not None and neck < NECK_OVER_CAP_WARN:
                warnings.append(
                    f"{name} neck {neck:.2f} of the cap area (warn under {NECK_OVER_CAP_WARN})"
                )
        stub = entry.get("body_depth_mm")
        if name == "ivc" and stub is not None and stub > CAVAL_STUB_WARN_MM:
            warnings.append(
                f"{name} stub reaches {stub:.0f} mm behind its cap before the chamber body "
                f"(warn over {CAVAL_STUB_WARN_MM:g}): the template's long stub, not one cut at "
                "the scan's cava"
            )
        if name in JUDGED and entry["rim_planarity_rms_mm"] > CAP_PLANARITY_WARN_MM:
            warnings.append(
                f"{name} cap rim planarity {entry['rim_planarity_rms_mm']:.2f} mm rms "
                f"(warn over {CAP_PLANARITY_WARN_MM})"
            )
        if name in JUDGED and name not in OUTLETS:
            aspect = entry["rim_aspect_ratio"]
            if aspect > VEIN_ASPECT_REFUSE:
                refusals.append(
                    f"the {name} cap rim is a {aspect:.2f} : 1 slot of {entry['cap_area_mm2']:.0f} "
                    f"mm2 (limit {VEIN_ASPECT_REFUSE}): the coronary stage's tube march fails "
                    "behind such a cap"
                )
            elif aspect > VEIN_ASPECT_WARN:
                warnings.append(
                    f"{name} cap rim aspect {aspect:.2f} (warn over {VEIN_ASPECT_WARN})"
                )
        if name in OUTLETS:
            aspect = entry["rim_aspect_ratio"]
            if aspect > OUTLET_ASPECT_REFUSE:
                refusals.append(
                    f"the {name} outlet cap rim is a {aspect:.2f} : 1 ellipse of "
                    f"{entry['cap_area_mm2']:.0f} mm2 (limit {OUTLET_ASPECT_REFUSE})"
                )
            elif aspect > OUTLET_ASPECT_WARN:
                warnings.append(
                    f"{name} outlet rim aspect {aspect:.2f} (warn over {OUTLET_ASPECT_WARN})"
                )
            speed = entry.get("mean_speed_estimate_m_s")
            if speed is not None and speed > MEAN_SPEED_REFUSE_M_S:
                refusals.append(
                    f"the {name} outlet cap of {entry['cap_area_mm2']:.0f} mm2 would carry an "
                    f"estimated {speed:.1f} m/s mean at peak flow "
                    f"{entry['peak_flow_estimate_ml_s']:.0f} mL/s (limit {MEAN_SPEED_REFUSE_M_S})"
                )
            elif speed is not None and speed > MEAN_SPEED_WARN_M_S:
                warnings.append(
                    f"{name} outlet estimated mean speed {speed:.1f} m/s "
                    f"(warn over {MEAN_SPEED_WARN_M_S})"
                )
        if refusals and name in acknowledged:
            entry["status"] = "refused_acknowledged"
            entry["acknowledgement"] = acknowledged.pop(name)
            accepted += [f"{r} [acknowledged: {entry['acknowledgement']}]" for r in refusals]
            entry["acknowledged_refusals"], refusals = refusals, []
        else:
            entry["status"] = "refused" if refusals else "warning" if warnings else "ok"
        entry["warnings"], entry["refusals"] = warnings, refusals
        refused += refusals
        warned += warnings
        ports[name] = entry
    stale = [
        f"the acknowledgement of the {name} port ({reason!r}) matches no refusal"
        for name, reason in acknowledged.items()
    ]
    return {
        "ports": ports,
        "warning": bool(warned or accepted),
        "warnings": warned,
        "refused": refused + stale,
        "acknowledged": accepted,
        "stale_acknowledgements": stale,
    }


def wall_face_record(heart, template=None):
    """Per chamber: median, 99.9th percentile and largest wall face area (mm2), the number of faces
    over 15 and over 30 mm2, and the verdicts (``warnings``, ``refusals``). With ``template`` (the
    arrays of the case 250 heart) the largest cell volume over the template's is recorded too (no
    limit)."""
    arrays = _arrays(heart)
    if "closure_copy" not in arrays:
        return {"unknown": "no closure_copy: the wall faces cannot be told from the cap copies"}
    nodes = np.asarray(arrays["nodes"], float) * 1e3
    triangles, ids = np.asarray(arrays["triangles"]), np.asarray(arrays["surface_ids"])
    wall = ~np.asarray(arrays["closure_copy"], bool)
    corner = nodes[triangles]
    area = 0.5 * np.linalg.norm(
        np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0]), axis=1
    )
    out, warnings, refusals = {}, [], []
    for name, surface in WALL_SURFACES.items():
        a = area[(ids == surface) & wall]
        if not len(a):
            continue
        entry = {
            "median_mm2": float(np.median(a)),
            "p99_9_mm2": float(np.percentile(a, 99.9)),
            "max_mm2": float(a.max()),
            "faces_over_15": int((a > 15).sum()),
            "faces_over_30": int((a > 30).sum()),
        }
        out[name] = entry
        if entry["max_mm2"] > WALL_FACE_REFUSE_MM2 or entry["faces_over_30"] >= WALL_FACE_COUNT:
            refusals.append(
                f"the {name} wall has coarse faces: largest {entry['max_mm2']:.0f} mm2 "
                f"(median {entry['median_mm2']:.1f}), {entry['faces_over_30']} over 30 mm2 "
                f"(limit {WALL_FACE_REFUSE_MM2:g} mm2 or {WALL_FACE_COUNT} faces): the flow "
                "replay leaks through them"
            )
        elif entry["max_mm2"] > WALL_FACE_WARN_MM2 or entry["faces_over_15"] >= WALL_FACE_COUNT:
            warnings.append(
                f"{name} wall faces: largest {entry['max_mm2']:.0f} mm2, "
                f"{entry['faces_over_15']} over 15 mm2 (warn over {WALL_FACE_WARN_MM2:g} mm2 "
                f"or {WALL_FACE_COUNT} faces)"
            )
    if template is not None and "cells" in arrays:
        template = _arrays(template)
        if len(template["nodes"]) == len(nodes) and len(template["cells"]) == len(arrays["cells"]):
            cells = np.asarray(arrays["cells"])

            def volume(positions):
                p = positions[cells]
                return np.abs(
                    np.einsum(
                        "ij,ij->i",
                        np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]),
                        p[:, 3] - p[:, 0],
                    )
                )

            template_nodes = np.asarray(template["nodes"], float) * 1e3
            out["max_cell_volume_over_template"] = float(
                (volume(nodes) / volume(template_nodes)).max()
            )
    out["warnings"], out["refusals"] = warnings, refusals
    return out


def _template_arrays():
    """The case 250 heart (nodes and cells), or None where the data package is not unpacked."""
    try:
        from cardioforger.core.artifacts import data_root

        path = data_root() / "ct250-mesh" / "joint-vessels-v5-cs.npz"
        if path.is_file():
            with np.load(path) as saved:
                return {"nodes": saved["nodes"], "cells": saved["cells"]}
    except Exception:  # a missing package is unknown, never a failure of the check
        return None
    return None


def vein_tube_refusals(heart):
    """Refusal texts of the vein caps that the coronary stage's own ``roots_of`` finds no tube
    behind (``[]`` when every vein cap has one). The coronary stage marches a tube from every vein
    cap into the chamber; a cap it cannot march from crashes that stage after the build."""
    import re

    import torch

    from cardioforger.imaging import native_vein_roots
    from cardioforger.imaging.parts import MeshParts

    arrays = _arrays(heart)
    if "cells" not in arrays or "labels" not in arrays:
        return []  # the arrays of a surface-only record cannot build the coronary stage's parts
    nodes = np.asarray(arrays["nodes"], np.float64)
    triangles, ids = np.asarray(arrays["triangles"]), np.asarray(arrays["surface_ids"])
    surfaces = {int(k): triangles[ids == k] for k in np.unique(ids)}
    parts = MeshParts.from_arrays(
        arrays["cells"],
        arrays["labels"],
        surfaces,
        len(nodes),
        "port_geometry",
        {},
        "cpu",
        reference_positions=nodes,
    )
    try:
        native_vein_roots.roots_of(parts, torch.as_tensor(nodes))
    except Exception as error:
        text = str(error)
        match = re.search(r"vein cap (\d+)", text)
        port = {surface: name for name, (surface, _, _) in _ports(arrays).items()}.get(
            int(match.group(1)) if match else -1, "a vein"
        )
        return [f"the {port} has no tube behind its cap for the coronary stage ({text})"]
    return []


def check_port_geometry(heart, acknowledged=None):
    """The flow ports of the heart (a ``mesh.npz`` path or its arrays) judged against the limits;
    returns :func:`judge`'s record with the volumes. Raises :class:`PortGeometryError` (gate
    ``port_geometry``; the record in ``numbers``) naming every refused port and its numbers, and
    every acknowledgement that matches no refusal. ``acknowledged``: see :func:`judge`."""
    try:
        record = measure_ports(heart)
    except Exception as error:  # a heart whose ports cannot even be measured
        raise PortGeometryError(
            f"the flow ports cannot be measured: {type(error).__name__}: {error}",
            {"error": f"{type(error).__name__}: {error}"},
        ) from error
    verdict = judge(record, acknowledged)
    verdict["volumes_ml"] = record.get("_volumes_ml")
    verdict["refused"] += vein_tube_refusals(heart)
    walls = wall_face_record(heart, _template_arrays())
    verdict["wall_faces"] = walls
    verdict["refused"] += walls.get("refusals", [])
    verdict["warnings"] += walls.get("warnings", [])
    verdict["warning"] = bool(verdict["warning"] or walls.get("warnings"))
    if verdict["refused"]:
        raise PortGeometryError(
            "; ".join(verdict["refused"])
            + ": the flow replay would prescribe its port flow through them",
            verdict,
        )
    return verdict


def table(records):
    """Text table of ``{name: record}`` (as ``check_port_geometry`` returns, or the ``numbers`` of a
    refusal): per heart and port the cap area, rim aspect, planarity, neck share, cap over valve
    area, estimated mean speed and status."""
    lines = [
        f"{'heart':<18} {'port':<15} {'cap':>6} {'aspect':>6} {'plan':>5} {'neck':>5} "
        f"{'cap/valve':>9} {'v est':>6} status"
    ]
    for name, rec in records.items():
        for port, e in rec["ports"].items():
            valve = e.get("cap_over_valve_area")
            speed = e.get("mean_speed_estimate_m_s")
            neck = e["neck_over_cap_area"]
            lines.append(
                f"{name:<18} {port:<15} {e['cap_area_mm2']:>6.0f} {e['rim_aspect_ratio']:>6.2f} "
                f"{e['rim_planarity_rms_mm']:>5.2f} {format(neck, '5.2f') if neck else '    -'} "
                f"{format(valve, '9.2f') if valve else '        -'} "
                f"{format(speed, '6.2f') if speed else '     -'} {e['status']}"
            )
    return "\n".join(lines)


def main(argv=None):
    """``port_geometry.py [--json OUT] NAME=MESH.npz ...`` (or bare paths): print the table and
    every refusal; the exit code is 1 on a refusal."""
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments[:1] in (["-h"], ["--help"]) or not arguments:
        print(main.__doc__)
        return 0 if arguments else 2
    out = None
    if arguments[:1] == ["--json"]:
        out, arguments = Path(arguments[1]), arguments[2:]
    records, refused = {}, False
    for argument in arguments:
        name, _, path = argument.rpartition("=")
        name = name or Path(path).parent.name or Path(path).stem
        try:
            records[name] = check_port_geometry(path)
        except PortGeometryError as error:
            refused = True
            print(f"{name}: {error}")
            if "ports" in error.numbers:
                records[name] = error.numbers
    if records:
        print(table(records))
    if out is not None:
        out.write_text(json.dumps(records, indent=1, default=float))
    return 1 if refused else 0


if __name__ == "__main__":
    raise SystemExit(main())
