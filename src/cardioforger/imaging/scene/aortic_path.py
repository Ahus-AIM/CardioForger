"""Illustrative thoracic aorta fitted to a native outlet and the left atrium.

This is imaging anatomy, not a mechanical vessel or a flow domain. No probe or
view coordinates enter the construction. Dimensions remain explicit priors.
"""

import math

import numpy as np


def posterior_la_path(origin, direction, axes, la_points, outer_radius_m, layout, step, overlap):
    superior, posterior, left = (np.asarray(axes[k]) for k in ("superior", "posterior", "left"))
    centre = la_points.mean(0)
    distance = ((la_points - centre) @ posterior).max()
    descending = (
        centre
        + posterior * (distance + outer_radius_m + layout["posterior_gap_m"])
        + left * layout["left_offset_m"]
    )
    level = max(float((la_points @ superior).max()), float(origin @ superior))
    level += layout["arch_clearance_m"]
    first = origin + superior * (level - origin @ superior)
    last = descending + superior * (level - descending @ superior)
    chord = last - first
    radius = np.linalg.norm(chord) / 2
    if radius <= 1e-6:
        raise ValueError("Aortic arch requires distinct ascending/descending axes")
    # Cubic neck: exact native outlet direction, turning smoothly superiorly.
    length = np.linalg.norm(first - origin)
    tangent = min(0.020, length / 2)
    u = np.linspace(0, 1, max(8, math.ceil(2 * length / step)) + 1)[:, None]
    neck = (
        (1 - u) ** 3 * origin
        + 3 * (1 - u) ** 2 * u * (origin + direction * tangent)
        + 3 * (1 - u) * u**2 * (first - superior * tangent)
        + u**3 * first
    )
    theta = np.linspace(0, math.pi, max(12, math.ceil(math.pi * radius / step)) + 1)
    arch = (
        (first + last) / 2
        - np.cos(theta)[:, None] * chord / 2
        + np.sin(theta)[:, None] * radius * superior
    )
    end_level = float((la_points @ superior).min()) - layout["inferior_margin_m"]
    end = descending + superior * (end_level - descending @ superior)
    down = np.linspace(last, end, max(2, math.ceil(np.linalg.norm(end - last) / step)) + 1)
    prefix = np.linspace(
        origin - direction * overlap, origin, max(1, math.ceil(overlap / step)) + 1
    )[:-1]
    points = np.concatenate((prefix, neck, arch[1:], down[1:]))
    station = np.r_[0, np.linalg.norm(np.diff(points, axis=0), axis=1).cumsum()] - overlap
    return (
        points,
        station,
        {
            "method": "native-outlet neck, superior arch, descending axis posterior to LA",
            "descending_axis_at_la_m": descending.tolist(),
            "posterior_la_lumen_wall_clearance_prior_m": layout["posterior_gap_m"],
            "descending_end_below_la_m": layout["inferior_margin_m"],
            "arch_radius_m": float(radius),
            "scope": "shared 3D imaging anatomy; reference fit, no patient calibration or flow",
        },
    )
