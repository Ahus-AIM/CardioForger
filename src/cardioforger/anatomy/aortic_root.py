"""The sinus region of a native aortic lumen that runs on beyond the root (CT-derived hearts).

The coronary template places each ostium at ``height_fraction`` of the way from the proximal end of
the native aortic lumen to the center of its distal disc, along the disc normal. That holds for a
lumen that is a stub: the default heart's root ends 52 mm (0.90 scale) above the valve in a nearly
straight tube. The aortic lumen of a CT-derived heart carries its own ascending aorta, arch and
descending aorta (a geodesic length 5 times the default's), so the distal disc lies in the
descending aorta and the fraction places the ostia far from the sinuses.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

REFERENCE_ROOT_LENGTH_OVER_ANNULUS_RADIUS = 4.8
LONG_ROOT_OVER_ANNULUS_RADIUS = 5.5
SLAB_HALF_WIDTH_M = 0.002


def _disc(x, triangles):
    t = x[triangles]
    cross = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    area = np.linalg.norm(cross, axis=1) / 2
    return (area[:, None] * t.mean(1)).sum(0) / area.sum(), float(np.sqrt(area.sum() / np.pi))


def long_root_frame(x, lumen):
    """``None`` when the native aortic lumen is a stub; else the measured sinus-region frame.

    ``x`` reference node positions (m); ``lumen`` the native arterial lumen (``proximal_triangles``,
    ``distal_triangles``, ``lateral_triangles``). The frame is a dict: ``centre`` (the lumen
    centerline at the root length, the end the template fractions are taken to), ``axis`` (unit,
    proximal disc center to ``centre``), ``radius_m`` (mean radial distance of the lumen surface
    there), ``stub_points`` (the lumen nodes within the root length plus a slab), and the
    measurements of the record."""
    x = np.asarray(x, np.float64)
    prox = np.asarray(lumen.proximal_triangles.cpu() if hasattr(lumen.proximal_triangles, "cpu")
                      else lumen.proximal_triangles, np.int64)  # fmt: skip
    dist = np.asarray(lumen.distal_triangles.cpu() if hasattr(lumen.distal_triangles, "cpu")
                      else lumen.distal_triangles, np.int64)  # fmt: skip
    lat = np.asarray(lumen.lateral_triangles.cpu() if hasattr(lumen.lateral_triangles, "cpu")
                     else lumen.lateral_triangles, np.int64)  # fmt: skip
    prox_centre, annulus_radius = _disc(x, prox)
    nodes = np.unique(np.concatenate([lat.ravel(), prox.ravel(), dist.ravel()]))
    index = np.full(int(nodes.max()) + 1, -1, np.int64)
    index[nodes] = np.arange(len(nodes))
    tri = np.concatenate([lat, prox, dist])
    edges = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    a, b = index[edges[:, 0]], index[edges[:, 1]]
    graph = coo_matrix(
        (np.linalg.norm(x[edges[:, 0]] - x[edges[:, 1]], axis=1), (a, b)),
        shape=(len(nodes), len(nodes)),
    ).tocsr()
    geodesic = dijkstra(graph, directed=False, indices=index[np.unique(prox)], min_only=True)
    length = float(geodesic[index[np.unique(dist)]].mean())
    if length <= LONG_ROOT_OVER_ANNULUS_RADIUS * annulus_radius:
        return None
    root_length = REFERENCE_ROOT_LENGTH_OVER_ANNULUS_RADIUS * annulus_radius
    points = x[nodes]
    slab = np.abs(geodesic - root_length) <= SLAB_HALF_WIDTH_M
    if slab.sum() < 4:
        raise ValueError("The native aortic lumen has too few nodes at the root length")
    centre = points[slab].mean(0)
    axis = centre - prox_centre
    axis /= np.linalg.norm(axis)
    radial = points[slab] - centre
    radial -= np.outer(radial @ axis, axis)
    radius = float(np.linalg.norm(radial, axis=1).mean())
    return {
        "centre": centre,
        "axis": axis,
        "radius_m": radius,
        "stub_points": points[geodesic <= root_length + SLAB_HALF_WIDTH_M],
        "record": {
            "rule": "long native aortic lumen: root = lumen within 4.8 annulus radii of the "
            "proximal disc along the surface (default heart: stub, rule not applied)",
            "annulus_radius_m": annulus_radius,
            "lumen_geodesic_length_m": length,
            "root_length_m": root_length,
            "centre_m": centre.tolist(),
            "axis": axis.tolist(),
            "radius_m": radius,
        },
    }


def _triangles(lumen, name):
    t = getattr(lumen, name)
    return np.asarray(t.cpu() if hasattr(t, "cpu") else t, np.int64)


def level_frame(x, lumen, point, half_width_m=SLAB_HALF_WIDTH_M):
    """The native aortic lumen at the axial level of ``point``: a dict with ``annulus_centre``,
    ``annulus_radius_m``, ``axis`` (unit, towards the sinuses), ``height_m`` of ``point`` above the
    annulus plane, and the lumen section there (``section_centre`` = mean of the lumen surface nodes
    within ``half_width_m`` of that level, ``section_radius_m`` their mean radial distance).

    The axis is that of ``long_root_frame`` for a long lumen and the proximal-to-distal disc
    direction for a stub. Only the lumen surface of the case is read."""
    x = np.asarray(x, np.float64)
    prox, dist, lat = (
        _triangles(lumen, n)
        for n in ("proximal_triangles", "distal_triangles", "lateral_triangles")
    )
    centre, annulus_radius = _disc(x, prox)
    frame = long_root_frame(x, lumen)
    if frame is None:
        far, _ = _disc(x, dist)
        axis = (far - centre) / np.linalg.norm(far - centre)
    else:
        axis = frame["axis"]
    nodes = x[np.unique(lat)]
    level = float((np.asarray(point) - centre) @ axis)
    slab = nodes[np.abs((nodes - centre) @ axis - level) <= half_width_m]
    if len(slab) < 4:
        raise ValueError("The native aortic lumen has too few nodes at this level")
    section = slab.mean(0)
    radial = slab - section
    radial -= np.outer(radial @ axis, axis)
    return {
        "annulus_centre": centre,
        "annulus_radius_m": annulus_radius,
        "axis": axis,
        "height_m": level,
        "section_centre": section,
        "section_radius_m": float(np.linalg.norm(radial, axis=1).mean()),
    }
