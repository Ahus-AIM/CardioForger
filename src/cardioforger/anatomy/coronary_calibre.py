"""Local calibre adaptation of a coronary tube that is a hair too wide for its corridor.

The last rule of the lift's fallback chain (``pericardium_v2_prepare.lift_and_screen``), used only
after every position rule has failed and only when what remains is wall clearance alone: no sample
in a chamber or the myocardium, no near centerline crossing, no epicardial face gap. The tube is
narrowed over the failing stretch by the clearance it misses plus a reserve of 0.02 mm (counted
inside the bounds), bounded by BOTH
``MAX_FRACTION`` of the local radius and ``MAX_NARROWING_M``, with a smooth taper of at least
``TAPER_M`` of arc on each side (or to the segment end); never within ``OSTIUM_ARC_M`` of an ostial
end; a stem (the segment that starts at an ostium) never below the generator's own calibre floor
(``STEM_FLOOR_M``: the smallest stem radius of the atlas donors, 1.058 mm, at the heart scale). The
screen and its limit are unchanged and judge the narrowed tube. A deficit beyond a bound is not
adapted: the tree keeps the verdict it had.
"""

from dataclasses import replace

import numpy as np

from cardioforger.anatomy.coronary_v2 import OSTIUM_JUNCTIONS
from cardioforger.anatomy.vascular import VascularNetwork
from cardioforger.anatomy.vascular_geometry import stations

MAX_FRACTION = 0.10
"""Largest narrowing as a fraction of the local radius."""
MAX_NARROWING_M = 0.15e-3
"""Largest narrowing in metres (the smaller of the two bounds holds)."""
TAPER_M = 5.0e-3
"""Arc over which the narrowing returns to the nominal calibre on each side of the stretch."""
OSTIUM_ARC_M = 3.0e-3
"""Path from an ostial end over which the calibre is never changed."""
STEM_FLOOR_MM = 1.058
"""The generator's calibre floor for a stem: the smallest first-sample radius of the atlas donors
(``coronary_atlas``: ``donor_radii`` x ``donor_scale_mm``), before the heart scale."""
RESERVE_M = 2.0e-5
"""Clearance left beyond what the screen demands."""
WALL_LIMIT_M = -1e-6


def wall_only(verdict):
    """Whether a screen verdict fails by wall clearance alone."""
    return (
        verdict["status"] != "verified_limited"
        and not any(verdict["inside_chamber_samples"].values())
        and verdict["inside_native_myocardium_samples"] == 0
        and not verdict["nonjunction_near_centreline_crossings"]
        and verdict["minimum_signed_epicardial_face_gap_m"] >= -0.0002
    )


def worst_deficit_m(verdict):
    return -min(v["clearance_m"] for v in verdict["wall_clearance_minima"].values())


def adapt(network, height, verdict, audit, heart_scale):
    """The calibre adaptation of ``network``'s failing segments, or None.

    ``height(points_m)``: ``(signed distance mm, normals)`` to the epicardium (``SurfaceHeight``);
    ``verdict``: the screen's verdict of ``network``; ``audit``: the screen on a network. Returns
    ``(adapted network, verdict of the adapted network, record)`` when every failing segment can be
    narrowed within the bounds and the screen then passes, else ``(None, verdict, record)`` with
    the record saying why."""
    failing = [
        k for k, v in verdict["wall_clearance_minima"].items() if v["clearance_m"] < WALL_LIMIT_M
    ]
    record = {"segments": [], "deficit_before_mm": worst_deficit_m(verdict) * 1e3, "adapted": False}
    segments = dict(network.segments)
    ostial = set(OSTIUM_JUNCTIONS.values())
    for key in failing:
        edge = network.segments[key]
        points, radius = np.asarray(edge.points_m), np.asarray(edge.radius_m, float)
        arc = stations(points)
        distance = np.asarray(height(points)[0]) * 1e-3
        missing = np.clip(-(distance - radius - edge.wall_m) + RESERVE_M, 0.0, None)
        missing[missing <= RESERVE_M] = 0.0
        bound = np.minimum(MAX_FRACTION * radius, MAX_NARROWING_M)
        near_ostium = np.zeros(len(arc), bool)
        if edge.upstream in ostial:
            near_ostium |= arc < OSTIUM_ARC_M
        if edge.downstream in ostial:
            near_ostium |= arc[-1] - arc < OSTIUM_ARC_M
        if not missing.any():
            record["reason"] = (
                f"{key}: no control point misses clearance (the failing sample lies between)"
            )
            return None, verdict, record
        # the narrowing at each point: the largest of the missing clearances of the stretch,
        # each decaying over TAPER_M (smoothstep) with the distance along the path
        narrowing = np.zeros(len(arc))
        for j in np.flatnonzero(missing):
            t = np.clip(np.abs(arc - arc[j]) / TAPER_M, 0.0, 1.0)
            narrowing = np.maximum(narrowing, missing[j] * (1 - t * t * (3 - 2 * t)))
        narrowing = np.minimum(narrowing, bound)
        narrowing[near_ostium] = 0.0
        if (missing > bound + 1e-12).any() or (missing[near_ostium] > 0).any():
            if (missing[near_ostium] > 0).any():
                why = "the failing stretch reaches the first 3 mm of an ostial end"
            else:
                why = (
                    f"deficit {1e3 * missing.max():.3f} mm beyond the bound "
                    f"{1e3 * bound[missing.argmax()]:.3f} mm"
                )
            record["reason"] = f"{key}: {why}"
            return None, verdict, record
        delivered = radius - narrowing
        if edge.upstream in ostial or edge.downstream in ostial:
            floor = STEM_FLOOR_MM * 1e-3 * heart_scale
            if (delivered < floor).any():
                record["reason"] = (
                    f"{key}: a stem would pass below the calibre floor {floor * 1e3:.3f} mm"
                )
                return None, verdict, record
        segments[key] = replace(edge, radius_m=delivered)
        changed = np.flatnonzero(narrowing > 0)
        record["segments"].append(
            {
                "segment": key,
                "arc_from_segment_start_mm": [
                    float(arc[changed[0]] * 1e3),
                    float(arc[changed[-1]] * 1e3),
                ],
                "stretch_missing_clearance_mm": [
                    float(1e3 * missing[missing > 0].min()),
                    float(1e3 * missing.max()),
                ],
                "nominal_radius_mm": float(radius[missing.argmax()] * 1e3),
                "delivered_radius_mm": float(delivered[missing.argmax()] * 1e3),
                "narrowing_mm": float(1e3 * narrowing.max()),
                "bound_mm": float(1e3 * bound[missing.argmax()]),
            }
        )
    adapted = VascularNetwork(dict(network.junctions), segments, dict(network.metadata)).validate()
    result = audit(adapted)
    record["adapted"] = result["status"] == "verified_limited"
    return (adapted if record["adapted"] else None), result, record
