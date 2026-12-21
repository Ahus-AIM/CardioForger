"""Aorta description rules for a CT-sourced aorta (``aorta_source`` in the parameter file)."""

from __future__ import annotations

import itertools

import numpy as np

# The root constants (the ``root`` block of the parameter file: the stations the root fit reaches
# beyond the collar, the reference annulus radius and the sinus fade and mesh-size knots at that
# radius) are explicit per case; case 250's values are in its parameter files.
ROOT_KEYS = (
    "fit_overreach_stations",
    "annulus_radius_reference_mm",
    "sinus_fade_mm",
    "size_knots_mm",
)


def ring_centres(rings):
    """Centers (n, 3) of rings (n, m, 3)."""
    return np.asarray(rings, float).mean(1)


def ring_surface(rings):
    """Triangulated tube surface (points, triangles) through rings (n, m, 3)."""
    r = np.asarray(rings, float)
    n, m = r.shape[:2]
    i, j = np.meshgrid(np.arange(n - 1), np.arange(m), indexing="ij")
    a = (i * m + j).ravel()
    b = (i * m + (j + 1) % m).ravel()
    c = a + m
    d = b + m
    return r.reshape(-1, 3), np.vstack([np.c_[a, b, d], np.c_[a, d, c]])


def resample(points, step=1.0):
    seg = np.linalg.norm(np.diff(points, axis=0), axis=1)
    arc = np.r_[0, np.cumsum(seg)]
    s = np.linspace(0, arc[-1], max(round(arc[-1] / step) + 1, 2))
    return np.column_stack([np.interp(s, arc, points[:, k]) for k in range(3)])


def collar_station(cl, collar_z, overreach, s_wall_end=None):
    """Station (int, 1 mm stations) where the centerline first crosses ``collar_z``, limited to
    ``s_wall_end - overreach`` when the heart's own aortic wall ends at ``s_wall_end``. Returns
    (station, report)."""
    z = np.asarray(cl, float)[:, 2]
    side = np.sign(z - collar_z)
    cross = np.flatnonzero(side != side[0])
    s_z = int(cross[0]) if len(cross) else None
    lim = None if s_wall_end is None else int(s_wall_end) - overreach
    cands = [v for v in (s_z, lim) if v is not None]
    if not cands:
        raise ValueError("centreline never reaches the collar height and no wall end is given")
    s_c = min(cands)
    return s_c, dict(
        s_collar_height=s_z, s_wall_end=s_wall_end, limit=lim, collar_s=s_c,
        limited_by="wall_end" if s_z is None or (lim is not None and lim < s_z)
        else "collar_height",
        z_at_collar=float(z[s_c]), collar_z=float(collar_z),
    )  # fmt: skip


def matched_planes(ct_fit_json):
    """{'ascending': [z], 'descending': [z]} of the matched sections of a ``ct-fit.json``."""
    pp = ct_fit_json["per_plane"]
    return {
        k: [q["z_mm"] for q in pp[k] if q.get("geometry_section") != "unmatched"]
        for k in ("ascending", "descending")
    }


def check_root(root):
    """The ``root`` block of a parameter file: all of ``ROOT_KEYS``, two fade stations, increasing
    size knots; returns it unchanged."""
    missing = [k for k in ROOT_KEYS if k not in root]
    if missing:
        raise ValueError(f"root block lacks {missing}")
    if len(root["sinus_fade_mm"]) != 2 or not root["sinus_fade_mm"][0] < root["sinus_fade_mm"][1]:
        raise ValueError("root.sinus_fade_mm must be two increasing stations")
    if not all(a < b for a, b in itertools.pairwise(root["size_knots_mm"])):
        raise ValueError("root.size_knots_mm must be increasing")
    return root


def root_rule(annulus_radius_mm, s_c, root):
    """Root sinus fade and mesh-size knots scaled by the annulus radius relative to the reference
    radius of ``root`` (the parameter file's ``root`` block: case 250's 14.9368 mm, fade 22-35 mm,
    knots 0, 20, 40 mm). The scale is exactly 1.0 when the radius equals the reference."""
    reference_radius = root["annulus_radius_reference_mm"]
    k = 1.0 if annulus_radius_mm == reference_radius else annulus_radius_mm / reference_radius
    fade = tuple(k * v for v in root["sinus_fade_mm"])
    knots = (*(k * v for v in root["size_knots_mm"]), float(s_c))
    if not all(a < b for a, b in itertools.pairwise(knots)):
        raise ValueError(f"root size knots not increasing: {knots}")
    return dict(scale=k, sinus_fade=fade, size_knots=knots)


def curvature_radius(points, radius):
    """Curvature x radius per station (turning angle of the neighboring chords over their
    length; valid for uneven station spacing; 0 at the two ends)."""
    p = np.asarray(points, float)
    d = np.diff(p, axis=0)
    ln = np.linalg.norm(d, axis=1)
    u = d / np.maximum(ln, 1e-12)[:, None]
    ang = np.arccos(np.clip((u[:-1] * u[1:]).sum(1), -1.0, 1.0))
    k = np.r_[0.0, 2.0 * ang / (ln[:-1] + ln[1:]), 0.0]
    return k * np.asarray(radius, float)
