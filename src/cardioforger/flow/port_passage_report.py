"""Report-only geometry check of a replay's external ports, read from its saved fields.

For every external port (outlets and inlets, both hearts) the report records, around the frames
of the port's strongest outflow and strongest inflow:

It flags a passage narrower than ``WARN_PASSAGE_CELLS`` cells and a prescribed peak above
``WARN_PEAK_SPEED_M_S``. The thresholds are flags of the report, not acceptance limits: nothing
is gated or masked, the replay result is unchanged.
"""

import json
from pathlib import Path

import numpy as np
from scipy import ndimage

WARN_PASSAGE_CELLS = 3.0  # inscribed width below this many fluid cells is flagged
WARN_PEAK_SPEED_M_S = 4.0  # prescribed profile peak above this speed is flagged
PASSAGE_DEPTHS_M = np.arange(2e-3, 50e-3 + 1e-9, 2e-3)
FRAME_OFFSETS_MS = (-20, 0, 20)  # clocks sampled around each port's strongest flows
SLAB_HALF_WIDTH_M = 30e-3
OPENS_AREA_FACTOR = 4.0  # the passage has reached the chamber when it is this many caps wide
REPORT_NAME = "port-passage-report.json"


def passage_profile(
    mask, origin, spacing, centre, axis, depths=PASSAGE_DEPTHS_M, opens_at_area_m2=None
):
    """Blood area and inscribed width of the slabs perpendicular to ``axis`` (into the fluid).

    ``mask`` is the fluid mask on cells of size ``spacing`` whose center cell sits at ``origin``.
    Each slab is sampled on a grid of half a cell, centered on the centroid of the previous slab's
    passage (the lumen is followed round a bend); the component connected to that center (or the
    nearest one) is the passage. The profile stops once the passage has opened into the chamber:
    its area reached ``opens_at_area_m2`` (when given) or it fills the sampled window. Returns
    dicts ``depth_m``, ``area_m2``, ``width_cells``.
    """
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    helper = np.array([1.0, 0, 0]) if abs(axis[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(axis, helper)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(axis, e1)
    step = spacing / 2
    grid = np.arange(-SLAB_HALF_WIDTH_M, SLAB_HALF_WIDTH_M + 1e-12, step)
    u, v = np.meshgrid(grid, grid, indexing="ij")
    middle = len(grid) // 2
    shape = np.array(mask.shape)
    rows = []
    follow = np.asarray(centre, float)  # point of the axis line, moved with the passage centroid
    previous = 0.0
    for depth in depths:
        base = follow + (depth - previous) * axis
        point = base + u[..., None] * e1 + v[..., None] * e2
        index = np.rint((point - origin) / spacing).astype(int)
        inside = np.all((index >= 0) & (index < shape), axis=-1)
        blood = np.zeros(u.shape, bool)
        blood[inside] = mask[tuple(index[inside].T)]
        if not blood.any():
            rows.append({"depth_m": float(depth), "area_m2": 0.0, "width_cells": 0.0})
            break
        label, _ = ndimage.label(blood)
        component = label[middle, middle]
        if component == 0:
            _, (i, j) = ndimage.distance_transform_edt(label == 0, return_indices=True)
            component = label[i[middle, middle], j[middle, middle]]
        passage = label == component
        inscribed = ndimage.distance_transform_edt(passage).max() * step
        area = float(passage.sum() * step**2)
        rows.append(
            {
                "depth_m": float(depth),
                "area_m2": area,
                "width_cells": float(2 * inscribed / spacing),
            }
        )
        touches_window = passage[0].any() or passage[-1].any() or passage[:, 0].any()
        touches_window = touches_window or passage[:, -1].any()
        if touches_window or (opens_at_area_m2 is not None and area >= opens_at_area_m2):
            break
        centroid = np.array([u[passage].mean(), v[passage].mean()])
        follow = base + centroid[0] * e1 + centroid[1] * e2
        previous = depth
    return rows


def cap_measures(positions, cap_faces, rim):
    """Area, aspect ratio (principal extents) and planarity (rms and max, m) of a cap's rim."""
    triangles = positions[cap_faces]
    area = (
        np.linalg.norm(
            np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1
        ).sum()
        / 2
    )
    points = positions[rim]
    centred = points - points.mean(0)
    _, singular, vt = np.linalg.svd(centred, full_matrices=False)
    height = centred @ vt[2]
    return {
        "area_m2": float(area),
        "rim_aspect_ratio": float(singular[0] / singular[1]),
        "rim_planarity_rms_m": float(np.sqrt(np.mean(height**2))),
        "rim_planarity_max_m": float(np.abs(height).max()),
    }


def passage_minimum(rows, flow_m3_s):
    """The narrowest slab of a profile and the mean speed the flow needs through it."""
    narrowest = min(rows, key=lambda row: row["area_m2"])
    area = narrowest["area_m2"]
    return {
        **narrowest,
        "needed_mean_speed_m_s": abs(flow_m3_s) / area if area > 0 else None,
    }


def passage_flags(passage, peak_speed_m_s):
    """The report's flags for one port: a thin passage and a fast prescribed peak."""
    flags = []
    if passage["width_cells"] < WARN_PASSAGE_CELLS:
        flags.append("passage")
    if peak_speed_m_s > WARN_PEAK_SPEED_M_S:
        flags.append("peak_speed")
    return flags


def _heart_files(directory, side):
    names = {
        "left": ("prepared-connected-boundary.npz", "cap-profile.npz"),
        "right": ("prepared-right-heart-boundary.npz", "cap-profile-right.npz"),
    }[side]
    return Path(directory) / names[0], Path(directory) / names[1]


def _port_series(steps, side, group):
    key = str(group)
    values = []
    for step in steps:
        dense = step["dense_surface"] if side == "left" else step["dense_surface"]["right_heart"]
        values.append(dense["target_relative_port_flux_ml_s"][key])
    return np.asarray(values) * 1e-6


def port_passage_report(directory):
    """The report dictionary of a finished replay directory (reads metrics and saved fields)."""
    from cardioforger.flow.coarse_flow_geometry import _rim
    from cardioforger.flow.replay_zarr import ReplayZarr

    directory = Path(directory)
    metrics = json.loads((directory / "metrics.json").read_text())
    steps = [s for s in metrics["steps"] if "dense_surface" in s]
    clocks_ms = np.array([round(s["time_s"] * 1000) for s in steps])
    store = ReplayZarr(directory)
    available = np.array(store.clocks)
    report = {
        "scope": "report only; thresholds are flags, not acceptance limits",
        "flags": {
            "passage_width_cells_below": WARN_PASSAGE_CELLS,
            "prescribed_peak_speed_m_s_above": WARN_PEAK_SPEED_M_S,
        },
        "ports": {},
        "warnings": [],
    }
    for side in ("left", "right"):
        boundary_path, profile_path = _heart_files(directory, side)
        if not boundary_path.is_file():
            continue
        with np.load(boundary_path, allow_pickle=False) as z:
            faces, groups = z["boundary_triangles"], z["boundary_group_ids"]
            times, positions = z["times_s"], z["source_positions_m"]
        with np.load(profile_path, allow_pickle=False) as z:
            profile = z["node_values"]
        profile = np.pad(profile, (0, max(0, positions.shape[1] - len(profile))))
        wall_nodes = np.unique(faces[groups == 0])
        for group in sorted(set(groups.tolist()) - {0}):
            cap = faces[groups == group]
            if not len(cap):
                continue
            flow = _port_series(steps, side, group)
            rim = np.intersect1d(_rim(cap), wall_nodes)
            peaks = {}
            if flow.max() > 0:
                peaks["outflow"] = int(np.argmax(flow))
            if flow.min() < 0:
                peaks["inflow"] = int(np.argmin(flow))
            samples, strongest = [], None
            for kind, index in peaks.items():
                wanted = {int(clocks_ms[index]) + offset for offset in FRAME_OFFSETS_MS}
                for clock in sorted(wanted):
                    clock -= clock % 2
                    if clock not in available or clock not in clocks_ms:
                        continue
                    raw = store.field(clock)
                    stamp = float(raw["time_s"])
                    k = min(int(np.searchsorted(times, stamp, side="right")) - 1, len(times) - 2)
                    fraction = (stamp - times[k]) / (times[k + 1] - times[k])
                    x = positions[k] * (1 - fraction) + positions[k + 1] * fraction
                    triangles = x[cap]
                    vector = np.cross(
                        triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
                    )
                    axis = -vector.sum(0)  # the cap's outward normal points out of the fluid
                    centre = x[np.unique(cap)].mean(0)
                    q = float(flow[int(np.flatnonzero(clocks_ms == clock)[0])])
                    measures_area = float(np.linalg.norm(vector, axis=1).sum() / 2)
                    rows = passage_profile(
                        np.asarray(raw["fluid_mask"], bool),
                        np.asarray(raw["origin_m"], float),
                        float(raw["spacing_m"]),
                        centre,
                        axis,
                        opens_at_area_m2=OPENS_AREA_FACTOR * measures_area,
                    )
                    sample = {"kind": kind, "clock_ms": clock, "flow_m3_s": q}
                    sample.update(passage_minimum(rows, q))
                    samples.append(sample)
                    if clock == int(clocks_ms[index]) - int(clocks_ms[index]) % 2 and (
                        strongest is None or abs(q) > abs(strongest[3])
                    ):
                        strongest = (kind, clock, x, q)
            if strongest is None:
                continue
            kind, clock, x, q = strongest
            measures = cap_measures(x, cap, rim)
            face_profile = profile[cap].mean(1)
            vector = np.cross(x[cap][:, 1] - x[cap][:, 0], x[cap][:, 2] - x[cap][:, 0]) / 2
            area = np.linalg.norm(vector, axis=1)
            coefficient = abs(q) / float(np.sum(area * face_profile))
            peak = float(coefficient * profile[cap].max())
            thinnest = max(
                samples,
                key=lambda s: (
                    float("inf")
                    if s["needed_mean_speed_m_s"] is None
                    else s["needed_mean_speed_m_s"]
                ),
            )
            entry = {
                "cap": {
                    **measures,
                    "strongest_flow_kind": kind,
                    "strongest_flow_m3_s": q,
                    "prescribed_mean_speed_m_s": abs(q) / measures["area_m2"],
                    "prescribed_peak_speed_m_s": peak,
                },
                "passage_samples": samples,
                "narrowest_passage": thinnest,
                "flags": passage_flags(thinnest, peak),
            }
            name = f"{side}:{group}"
            report["ports"][name] = entry
            if "passage" in entry["flags"]:
                report["warnings"].append(
                    f"port {name}: passage narrows to {thinnest['width_cells']:.1f} cells "
                    f"({thinnest['area_m2'] * 1e6:.0f} mm2 at {thinnest['depth_m'] * 1e3:.0f} mm, "
                    f"{thinnest['clock_ms']} ms); the flow needs "
                    f"{thinnest['needed_mean_speed_m_s'] or float('inf'):.1f} m/s through it"
                )
            if "peak_speed" in entry["flags"]:
                report["warnings"].append(
                    f"port {name}: prescribed profile peak {peak:.1f} m/s "
                    f"(mean {entry['cap']['prescribed_mean_speed_m_s']:.1f} m/s) at {clock} ms"
                )
    return report


def write_port_passage_report(directory, stream=print):
    """Write ``port-passage-report.json`` next to ``metrics.json`` and print its warnings.

    A failure is recorded in the file and printed; it never changes the replay's result.
    """
    directory = Path(directory)
    try:
        report = port_passage_report(directory)
    except Exception as error:  # report-only: keep the replay, record that the report failed
        report = {"status": "failed", "reason": f"{type(error).__name__}: {error}"}
        stream(f"port passage report failed: {report['reason']}")
    else:
        for warning in report["warnings"]:
            stream(f"WARNING (report only) {warning}")
        if not report["warnings"]:
            stream("port passage report: no flag raised")
    (directory / REPORT_NAME).write_text(json.dumps(report, indent=1, allow_nan=False))
    return report
