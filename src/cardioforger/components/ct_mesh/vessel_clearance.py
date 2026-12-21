"""Minimum clearance of a passive vessel tube from tissue it is not attached to (experimental).

A rebuilt vessel is described by a centerline with Fourier lumen sections and a wall thickness
(``joint_vessel.Segment``). Its outer wall at station i and angle theta is
``p_i + (r_i(theta) + th_i) (cos theta e1_i + sin theta e2_i)``. The clearance of a station is the
smallest signed distance from its outer wall to the obstacle points (the exterior surface of
the tissue the vessel is not attached to) within half a station spacing of the station plane
(``axial_window_mm``), measured along the radial direction of each obstacle point.

Rule: where the clearance is below ``min_clearance_mm`` the centerline is pushed away from the
nearest offending obstacle by the deficit; the push is smoothed along the arc length with a
Gaussian of ``sigma_mm`` (bend-averse) and weighted by a taper that is zero over the first
``exempt_mm`` (the attachment to the heart or parent), rises over ``taper_mm`` and falls back to
zero over the last ``taper_mm`` before a fixed end. The lumen sections and the wall thickness are
not changed. Only stations of full taper weight drive the correction (an obstacle at the
attachment or in the taper is reported, never pushed against). Iterated until no driving station
is short or ``iterations`` is reached. Bend gate: the product of centerline curvature and outer
radius stays at most ``max_bend`` (a tube folds on the inside of a tighter bend).
Defaults: 3 mm (room for the pericardial fluid film and a sac wall of about 1.2 mm); 2 mm is the
smallest sensible value.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from . import joint_vessel as V


@dataclass
class ClearanceParameters:
    min_clearance_mm: float = 3.0
    exempt_mm: float = 10.0  # attachment at the segment start (collar / parent)
    taper_mm: float = 20.0
    fixed_end: bool = True  # the far end is a fixed end (outlet plane): taper to zero there
    sigma_mm: float = 12.0  # bend-averse smoothing of the correction along the arc length
    axial_window_mm: float = 1.5
    reach_mm: float = 25.0
    iterations: int = 60
    tolerance_mm: float = 0.02
    max_bend: float = 0.7  # curvature x outer radius: above this the tube folds inside a bend


def arc_length(points):
    return np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]


def clearance_profile(seg: V.Segment, obstacles, tree=None, prm: ClearanceParameters | None = None):
    """(clearance (n,), push direction (n, 3)) per station; inf where no obstacle is in reach."""
    prm = prm or ClearanceParameters()
    tree = tree or cKDTree(obstacles)
    p = seg.points
    t, e1, e2 = V.rmf_frames(p)
    clr = np.full(len(p), np.inf)
    away = np.zeros_like(p)
    for i, nb in enumerate(tree.query_ball_point(p, prm.reach_mm)):
        if not nb:
            continue
        q = obstacles[nb] - p[i]
        ax = q @ t[i]
        sel = np.abs(ax) < prm.axial_window_mm
        if not sel.any():
            continue
        q = q[sel] - np.outer(ax[sel], t[i])
        rad = np.linalg.norm(q, axis=1)
        th = np.arctan2(q @ e2[i], q @ e1[i])
        r_out = V.fourier_radius(seg.sections[i : i + 1], th[None])[0] + seg.thickness[i]
        gap = rad - r_out
        k = int(np.argmin(gap))
        clr[i] = gap[k]
        away[i] = -q[k] / max(rad[k], 1e-9)
    return clr, away


def outer_radius(seg: V.Segment):
    """Largest outer radius of each station (Fourier lumen maximum plus the wall)."""
    th = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    r = V.fourier_radius(seg.sections, np.repeat(th[None], len(seg.sections), 0))
    return r.max(1) + seg.thickness


def taper(s, prm: ClearanceParameters):
    w = np.clip((s - prm.exempt_mm) / prm.taper_mm, 0, 1)
    if prm.fixed_end:
        w = np.minimum(w, np.clip((s[-1] - s) / prm.taper_mm, 0, 1))
    return w * w * (3 - 2 * w)


def curvature(points):
    s = arc_length(points)
    t = np.gradient(points, s, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    return np.linalg.norm(np.gradient(t, s, axis=0), axis=1)


def enforce_clearance(seg: V.Segment, obstacles, prm: ClearanceParameters | None = None):
    """Centerline pushed to the minimum clearance; returns (new points, report)."""
    prm = prm or ClearanceParameters()
    obstacles = np.asarray(obstacles, float)
    tree = cKDTree(obstacles)
    p0 = np.asarray(seg.points, float)
    s = arc_length(p0)
    ds = float(np.median(np.diff(s)))
    w = taper(s, prm)
    clr0, _ = clearance_profile(seg, obstacles, tree, prm)
    d = np.zeros_like(p0)
    it = 0
    for it in range(1, prm.iterations + 1):  # noqa: B007 (reported)
        cur = V.Segment(**{**seg.__dict__, "points": p0 + d})
        clr, away = clearance_profile(cur, obstacles, tree, prm)
        deficit = np.where(np.isfinite(clr), np.maximum(prm.min_clearance_mm - clr, 0), 0)
        # only stations of full weight drive the correction: an obstacle at the attachment or in
        # the taper (e.g. a neighboring vessel at the collar) never bends the tube there
        deficit = np.where(w >= 1 - 1e-9, deficit, 0)
        if deficit.max() < prm.tolerance_mm:
            break
        step = gaussian_filter1d(deficit[:, None] * away, prm.sigma_mm / ds, axis=0, mode="nearest")
        peak = np.abs(deficit).max()
        sm = np.linalg.norm(step, axis=1).max()
        if sm > 0:  # restore the peak the smoothing removed, so each step closes the deficit
            step *= min(peak / sm, 4.0)
        d += step * w[:, None]
    cur = V.Segment(**{**seg.__dict__, "points": p0 + d})
    clr, _ = clearance_profile(cur, obstacles, tree, prm)
    mag = np.linalg.norm(d, axis=1)
    k = int(np.argmax(mag))
    short = np.isfinite(clr) & (clr < prm.min_clearance_mm - prm.tolerance_mm)
    return p0 + d, dict(
        min_clearance_mm=prm.min_clearance_mm,
        clearance_before_min_mm=float(np.min(clr0)),
        clearance_before_at_s_mm=float(s[int(np.argmin(clr0))]),
        clearance_after_min_mm=float(np.min(clr)),
        stations_short_after=int(short.sum()),
        stations_short_after_in_exempt_or_taper=int((short & (w < 1)).sum()),
        max_displacement_mm=float(mag.max()),
        max_displacement_at_s_mm=float(s[k]),
        max_displacement_at_mm=(p0[k] + d[k]).round(2).tolist(),
        end_displacement_mm=float(mag[-1]),
        start_displacement_mm=float(mag[0]),
        max_curvature_before_per_mm=float(curvature(p0).max()),
        max_curvature_after_per_mm=float(curvature(p0 + d).max()),
        max_bend_before=float((curvature(p0) * outer_radius(seg)).max()),
        max_bend_after=float((curvature(p0 + d) * outer_radius(seg)).max()),
        max_bend_after_at_s_mm=float(s[int(np.argmax(curvature(p0 + d) * outer_radius(seg)))]),
        max_bend=prm.max_bend,
        bend_ok=bool((curvature(p0 + d) * outer_radius(seg)).max() <= prm.max_bend),
        short_stations_s_mm=s[short].round(1).tolist(),
        iterations=it,
        length_mm=float(s[-1]),
    )


def tube_cells(mesh, label=40, exclude_groups=()):
    sel = mesh["labels"] == label
    if exclude_groups and "groups" in mesh:
        sel &= ~np.isin(mesh["groups"], list(exclude_groups))
    return sel


def tube_nodes(mesh, tree: V.VesselTree, label=40, margin_mm=1.0, exclude_groups=()):
    """Nodes of the passive tube tree in a mesh: nodes of ``label`` cells (not of the other
    vessels' groups ``exclude_groups``) within the outer radius + ``margin_mm`` of any segment
    centerline. Returns (mask, segment index, station)."""
    x = mesh["nodes"] * 1e3
    cand = np.zeros(len(x), bool)
    cand[np.unique(mesh["cells"][tube_cells(mesh, label, exclude_groups)])] = True
    seg_i = np.full(len(x), -1)
    pt_i = np.zeros(len(x), int)
    best = np.full(len(x), np.inf)
    for k, seg in enumerate(tree.segments):
        d, j = cKDTree(seg.points).query(x)
        lim = outer_radius(seg)[j] + margin_mm
        better = cand & (d < lim) & (d - lim < best)
        best[better], seg_i[better], pt_i[better] = (d - lim)[better], k, j[better]
    return seg_i >= 0, seg_i, pt_i


def morph_tube(
    mesh, tree: V.VesselTree, prm: ClearanceParameters | None = None, label=40, exclude_groups=()
):
    """Clearance rule applied to a built mesh: the displacement of each passive segment's
    centerline (``enforce_clearance`` against every boundary node that is not part of the tube
    tree) moves the tube's nodes rigidly per station. Nodes shared with other tissue never move
    (the taper is zero at the attachment and at the fixed end). Returns (mesh, report)."""
    prm = prm or ClearanceParameters()
    from . import joint_remesh as J

    mesh = {k: np.array(v) for k, v in mesh.items()}
    x = mesh["nodes"] * 1e3
    is_tube, seg_i, pt_i = tube_nodes(mesh, tree, label, exclude_groups=exclude_groups)
    shared = np.zeros(len(x), bool)  # nodes of any other cell never move
    shared[np.unique(mesh["cells"][~tube_cells(mesh, label, exclude_groups)])] = True
    bt, _ = J.boundary_faces(mesh["cells"])
    bnodes = np.unique(bt)
    obstacles = x[np.setdiff1d(bnodes, np.flatnonzero(is_tube))]
    rep, disp = {}, np.zeros_like(x)
    for k, seg in enumerate(tree.segments):
        if seg.parent is not None:
            continue
        p, r = enforce_clearance(seg, obstacles, prm)
        d = p - seg.points
        sel = is_tube & (seg_i == k)
        disp[sel] = d[pt_i[sel]]
        r["nodes_moved"] = int((np.linalg.norm(disp[sel], axis=1) > 1e-9).sum())
        r["shared_nodes_that_would_move"] = int(
            (sel & shared & (np.linalg.norm(disp, axis=1) > 1e-9)).sum()
        )
        rep[seg.name] = r
        seg.points = p
    disp[shared] = 0.0
    xn = x + disp
    pts = xn[mesh["cells"]]
    vol = np.einsum(
        "ij,ij->i", np.cross(pts[:, 1] - pts[:, 0], pts[:, 2] - pts[:, 0]), pts[:, 3] - pts[:, 0]
    )
    p0 = x[mesh["cells"]]
    vol0 = np.einsum(
        "ij,ij->i", np.cross(p0[:, 1] - p0[:, 0], p0[:, 2] - p0[:, 0]), p0[:, 3] - p0[:, 0]
    )
    mesh["nodes"] = xn * 1e-3
    for r in rep.values():
        r["inverted_after"] = int((np.sign(vol) != np.sign(vol0)).sum())
        r["below_floor_after"] = int(J.below_floor(xn, mesh["cells"]).sum())
    return mesh, rep
