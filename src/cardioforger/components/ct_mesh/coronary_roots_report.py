"""Named, report-only criteria of the coronary roots of a delivered tree (no gate, any generator).

* ``ostium_height_fraction``: the height of the exit above its cusp's nadir as a fraction of the
  rise to the sinotubular junction (``coronary_sinuses.SinusFrame``), reference 0.45 to 0.85.
* ``ostium_sector``: the cusp the exit lies in, reference the coronary's own cusp (left, right).
* ``proximal_taper``: radius 20 mm along the stem's largest-radius path over the radius
  ``TAPER_START_MM`` (the length of the ostial passage through the wall, ``coronary_atlas.
  PROXIMAL_PASSAGE_MM``) along it, reference at most 1 (a proximal artery does not widen
  downstream); the ratio to the ostial radius is recorded next to it.
* ``proximal_calibre_vs_annulus``: ostial diameter over annulus diameter, reference 0.13 to 0.22
  (left main 3.5 to 5 mm, right coronary 3 to 4.5 mm, annulus about 23 mm).
"""

from __future__ import annotations

import numpy as np

HEIGHT_REFERENCE = (0.45, 0.85)
TAPER_REFERENCE = 1.0
CALIBRE_REFERENCE = (0.13, 0.22)
TAPER_LENGTH_MM = 20.0
TAPER_START_MM = 5.0


def stem_profile(graph, start, length_mm=TAPER_LENGTH_MM):
    """``(arc mm, radius mm)`` along the path that follows the largest radius from the node nearest
    ``start`` (mm, the graph's units) until ``length_mm`` of arc."""
    points, radius = np.asarray(graph.points, float), np.asarray(graph.radius, float)
    neighbours = {}
    for a, b in np.asarray(graph.edges):
        neighbours.setdefault(int(a), []).append(int(b))
        neighbours.setdefault(int(b), []).append(int(a))
    node = int(np.argmin(np.linalg.norm(points - np.asarray(start, float), axis=1)))
    path, previous = [node], -1
    while True:
        onward = [m for m in neighbours[path[-1]] if m != previous]
        if not onward:
            break
        previous = path[-1]
        path.append(max(onward, key=lambda m: radius[m]))
        if np.linalg.norm(np.diff(points[path], axis=0), axis=1).sum() > length_mm:
            break
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points[path], axis=0), axis=1))]
    return arc, radius[path]


def _within(value, low, high):
    return bool(low <= value <= high)


def named_criteria(ostium, graph, exits_mm, annulus_radius_mm):
    """The criteria per side. ``ostium`` is ``coronary_qa.ostium_report``'s record, ``exits_mm`` the
    exit points by side (mm, the graph's units) from the converter's takeoff."""
    sides = {}
    for side, row in ostium["sides"].items():
        arc, radius = stem_profile(graph, exits_mm[side])
        ostial, at = float(radius[0]), float(np.interp(TAPER_LENGTH_MM, arc, radius))
        start = float(np.interp(TAPER_START_MM, arc, radius))
        reach = float(arc[-1])
        taper = at / start if reach >= TAPER_LENGTH_MM - 1e-6 else None
        ratio = ostial / annulus_radius_mm
        sides[side] = {
            "ostium_height_fraction": {
                "value": row["height_fraction"],
                "height_above_nadir_mm": row["height_above_nadir_mm"],
                "height_above_sinotubular_junction_mm": row["height_above_commissure_top_mm"],
                "reference": list(HEIGHT_REFERENCE),
                "within_reference": _within(row["height_fraction"], *HEIGHT_REFERENCE),
            },
            "ostium_sector": {
                "value": row["sector"],
                "reference": side,
                "within_reference": row["sector"] == side,
            },
            "proximal_taper": {
                "value": taper,
                "ostial_radius_mm": ostial,
                f"radius_at_{TAPER_START_MM:.0f}_mm": start,
                "radius_at_20_mm": at if taper is not None else None,
                "ratio_to_the_ostial_radius": at / ostial if taper is not None else None,
                "path_length_mm": reach,
                "reference": f"at most {TAPER_REFERENCE}",
                "within_reference": None if taper is None else bool(taper <= TAPER_REFERENCE),
            },
            "proximal_calibre_vs_annulus": {
                "value": ratio,
                "reference": list(CALIBRE_REFERENCE),
                "within_reference": _within(ratio, *CALIBRE_REFERENCE),
            },
        }
    return {"note": "report only, no gate", "sides": sides}
