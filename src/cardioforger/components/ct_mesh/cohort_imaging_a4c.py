"""The four-chamber (A4C) plane rule of the MR cine stage (``cohort_imaging_steps.prescribe``).

The valve-centroid plane (the plane through the LV long axis and the mitral-to-tricuspid direction)
is the starting plane. The candidates are rigid rotations of it about the LV apex (the point of the
long axis farthest from the base at the prescription frame), so the apex stays in the plane exactly
at that frame: first a tilt ``t`` about the starting plane's readout axis (parallel to the
mitral-to-tricuspid line) through the apex, then a turn ``p`` about the starting plane's LV long
axis through the apex, both axes fixed in space (the composition is ``R_long(p) R_readout(t)``; the
plane center rotates with the plane). The tilt moves the plane at the base sideways by about
``L tan t`` at the distance ``L`` from the apex and leaves the chamber sections nearly unchanged;
its sign is set so that a negative tilt moves the base away from the side of the aortic root
(``family``). Every candidate is judged on all ``PHASES`` phases of the cine from the beat's own
mesh frames at the cine's phase clocks (chamber cavity surfaces, aortic root wall cells of label 40
and the closed root lumen within ``ROOT_RADIUS_M`` of the annulus center, the orifice surfaces of
the mitral and tricuspid valves), by plane sections of the mesh, not on one painted frame.

The grid is evaluated in full, in stages that only skip work that cannot change the result: the
root, the valves and the landmarks of every candidate in every phase at once (matrix products on
the root and orifice nodes), the chamber sections and gaps only of the candidates that pass them
(all candidates valve-passing when the root clears none).

Figures that are choices, not findings (7 December 2026, from case 250 and the CT hearts): the tilt
range and step, the turn range and step, the one-pixel gap tolerance, the half-pixel root margin,
``MIN_CHAMBER_PIXELS``, the 30 mm root radius and the 0.25 mm sampling of the section curves.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .cohort_imaging_steps import PHASE_DURATION_S, ImagingRefusal

TILT_DEGREES = (-7.0, 3.0, 1.0)
"""Tilt about the apex axis: first, last, step (degrees); negative moves the base away from the
aortic root."""
TURN_DEGREES = (-30.0, 30.0, 2.5)
"""Turn about the LV long axis: first, last, step (degrees)."""
MIN_CHAMBER_PIXELS = 10
FOV_M = 0.28
MATRIX = 160
SLICE_M = 0.008
"""Field of view, matrix and slice of the cine template (``mr_cine_default`` in the scanner's
protocol: ``metadata.protocol``; excitation profile cosine); the scan refuses a cine whose protocol
differs from the recorded grid."""
PIXEL_MM = 1000.0 * FOV_M / MATRIX
RETENTION_BAND = 0.02
"""Candidates whose retention is within this of the best count as equal."""
RETENTION_FLOOR = 0.8
"""A candidate that keeps less than this of a chamber's smallest section is not eligible."""
PHASES = 20
ROOT_MARGIN_M = 0.5 * PIXEL_MM / 1000.0
ROOT_RADIUS_M = 0.030
SAMPLE_M = 0.00025
NAMES = ("LV", "RV", "LA", "RA")
VALVES = {"mitral": 171, "tricuspid": 172}
"""Orifice surfaces of the native mesh (``parts.NATIVE_ORIFICE_SURFACES``)."""
RULE = (
    "candidate planes are the starting plane tilted by -7 to +3 degrees (steps of 1) about the "
    "axis "
    "through the LV apex parallel to the mitral-to-tricuspid line and then turned by -30 to +30 "
    "degrees (steps of 2.5) about the LV long axis through the apex, each judged in all 20 phases "
    "of the cine on the mesh of the beat; a candidate is admissible when in every phase all four "
    "chambers are cut (at least 10 pixels), the central plane is clear of the aortic root wall and "
    "lumen by at least half a pixel (0.875 mm) and the plane cuts the mitral and the tricuspid "
    "orifice; the candidates whose largest in-plane atrial gap over the phases is within one pixel "
    "(1.75 mm) of the smallest such gap among the eligible candidates qualify, an admissible "
    "candidate being eligible only with a retention of at least 0.8; of the qualifying candidates "
    "those whose retention (the smallest over the four chambers of the smallest section over the "
    "phases against the starting plane's, each ratio capped at 1) is within 0.02 of the best are "
    "equal, and of these the plane nearest the mitral and tricuspid orifice centres (root mean "
    "square distance, mean over the phases) is taken, then the smaller total angle, then the "
    "negative turn; when no admissible candidate reaches 0.8 the candidates that cut four "
    "chambers and both valves with a retention of at least 0.8 are judged by the smallest root "
    "cut (lumen section, then wall section, largest over the phases), then the smallest atrial "
    "gap within one pixel, then the landmark distance, and the plane is recorded as cutting the "
    "aortic root; when no candidate cuts four chambers and both valves in every phase, or none "
    "reaches a retention of 0.8, the "
    "view is refused"
)


def tilts():
    first, last, step = TILT_DEGREES
    return [float(a) for a in np.arange(first, last + 1e-9, step)]


def turns():
    first, last, step = TURN_DEGREES
    return [float(a) for a in np.arange(first, last + 1e-9, step)]


# ------------------------------------------------------------------------------ the plane family
def turn_about(vector, axis, degrees):
    """``vector`` turned by ``degrees`` about the unit ``axis`` (Rodrigues)."""
    angle = np.deg2rad(degrees)
    vector, axis = np.asarray(vector, float), np.asarray(axis, float)
    return (
        vector * np.cos(angle)
        + np.cross(axis, vector) * np.sin(angle)
        + axis * (vector @ axis) * (1 - np.cos(angle))
    )


def _unit(vector):
    vector = np.asarray(vector, float)
    return vector / np.linalg.norm(vector)


@dataclass
class Family:
    """The candidate planes: ``tilt``, ``turn`` [C] (degrees), ``centre``, ``normal``, ``readout``
    [C, 3]; ``apex`` the rotation point, ``start`` the starting plane, ``tilt_sign`` (+1 or -1) the
    sign that makes a negative tilt move the base away from the root, ``long_axis`` the unit
    vector from the base to the apex."""

    tilt: np.ndarray
    turn: np.ndarray
    centre: np.ndarray
    normal: np.ndarray
    readout: np.ndarray
    apex: np.ndarray
    start: object
    tilt_sign: float
    long_axis: np.ndarray

    def __len__(self):
        return len(self.tilt)

    def plane(self, index):
        from cardioforger.imaging.mr.protocol import MRPlane

        return MRPlane(
            tuple(self.centre[index].tolist()),
            tuple(self.normal[index].tolist()),
            tuple(self.readout[index].tolist()),
        )

    def index(self, tilt, turn):
        hit = np.nonzero((np.abs(self.tilt - tilt) < 1e-9) & (np.abs(self.turn - turn) < 1e-9))[0]
        return int(hit[0])


def rotated(start, apex, tilt_deg, turn_deg, tilt_sign=1.0):
    """``(center, normal, readout)`` of the starting plane ``start`` (an ``MRPlane``) tilted by
    ``tilt_sign * tilt_deg`` about its readout axis through ``apex`` and then turned by
    ``turn_deg`` about its phase axis (the LV long axis) through ``apex``."""
    n0, r0 = _unit(start.normal), _unit(start.readout_axis)
    phase = _unit(np.cross(n0, r0))

    def apply(vector, about_apex):
        base = np.asarray(vector, float) - (apex if about_apex else 0.0)
        v = turn_about(turn_about(base, r0, tilt_sign * tilt_deg), phase, turn_deg)
        return v + (apex if about_apex else 0.0)

    return apply(start.center_m, True), apply(n0, False), apply(r0, False)


def family(start, apex, root_point, tilt_list=None, turn_list=None):
    """The candidate planes about ``apex``. The sign of the tilt is taken from the geometry: the
    root point (the annulus center at the prescription frame) lies on one side of the starting
    plane; the sign is the one for which a negative tilt moves the plane at the base to the other
    side."""
    n0, r0 = _unit(start.normal), _unit(start.readout_axis)
    phase = _unit(np.cross(n0, r0))  # from the apex towards the base
    side = np.sign((np.asarray(root_point, float) - apex) @ n0) or 1.0
    probe = turn_about(phase * 0.09, r0, 1.0) - phase * 0.09  # the base point moved by +1 degree
    tilt_sign = float(side * (np.sign(probe @ n0) or 1.0))
    tilt_list = tilts() if tilt_list is None else tilt_list
    turn_list = turns() if turn_list is None else turn_list
    grid = [(t, p) for t in tilt_list for p in turn_list]
    rows = [rotated(start, apex, t, p, tilt_sign) for t, p in grid]
    return Family(
        np.array([g[0] for g in grid]),
        np.array([g[1] for g in grid]),
        np.array([r[0] for r in rows]),
        np.array([r[1] for r in rows]),
        np.array([r[2] for r in rows]),
        np.asarray(apex, float),
        start,
        tilt_sign,
        -phase,
    )


# ------------------------------------------------------------------------------ plane sections
def section(points, centre, normal):
    """The segments where the plane cuts the triangles ``points`` [K, 3, 3] (metres):
    ``(p0, p1, triangle, edges, terms)`` with the segment ends [S, 3], the cut triangle index, the
    two crossed edges of it ([S, 2], edge ``i`` joins corners ``i`` and ``i + 1``) and the signed
    area term of each segment (the shoelace term, oriented by the triangle's outward normal, so a
    closed surface's terms add up to the section area)."""
    d = (points - centre) @ normal
    above = d >= 0  # an exact tie counts as above, as in the area of the closed cavity
    cut = np.nonzero(above.any(1) & ~above.all(1))[0]
    P, D = points[cut], d[cut]
    ends = np.zeros((len(cut), 2, 3))
    edges = np.zeros((len(cut), 2), int)
    filled = np.zeros(len(cut), int)
    for i, j in ((0, 1), (1, 2), (2, 0)):
        crossing = (D[:, i] >= 0) != (D[:, j] >= 0)
        t = D[:, i] / np.where(crossing, D[:, i] - D[:, j], 1.0)
        at = P[:, i] + t[:, None] * (P[:, j] - P[:, i])
        rows = np.nonzero(crossing)[0]
        ends[rows, filled[rows]] = at[rows]
        edges[rows, filled[rows]] = i
        filled[rows] += 1
    p0, p1 = ends[:, 0], ends[:, 1]
    outward = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    tangent = np.cross(outward, normal)
    sign = np.where(((p1 - p0) * tangent).sum(1) < 0, -1.0, 1.0)
    terms = 0.5 * (np.cross(p0, p1) @ normal) * sign
    return p0, p1, cut, edges, terms


def curve_points(p0, p1, step=SAMPLE_M):
    """Points along the segments ``p0 -> p1`` at most ``step`` apart (ends included)."""
    if not len(p0):
        return np.zeros((0, 3))
    count = np.maximum(np.ceil(np.linalg.norm(p1 - p0, axis=1) / step).astype(int), 1)
    owner = np.repeat(np.arange(len(p0)), count + 1)
    first = np.cumsum(count + 1) - (count + 1)
    t = (np.arange(len(owner)) - first[owner]) / count[owner]
    return p0[owner] + t[:, None] * (p1[owner] - p0[owner])


def atrial_gap_mm(left, right):
    """Smallest distance (mm) between two section curves, ``None`` when one is empty."""
    from scipy.spatial import cKDTree

    a, b = curve_points(*left), curve_points(*right)
    if not len(a) or not len(b):
        return None
    return float(cKDTree(b).query(a)[0].min() * 1000.0)


def loop_areas(cut, edges, terms, edge_ids):
    """``(area_m2 per loop, loop of each segment)`` of a section of a closed surface: the
    segments are linked through the crossed mesh edges (``edge_ids`` [K, 3]: one id per triangle
    edge, shared by the two triangles of the edge)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    if not len(cut):
        return np.zeros(0), np.zeros(0, int)
    key = edge_ids[cut[:, None], edges]  # [S, 2]
    _, dense = np.unique(key, return_inverse=True)
    dense = dense.reshape(key.shape)
    count = int(dense.max()) + 1
    graph = coo_matrix((np.ones(len(cut)), (dense[:, 0], dense[:, 1])), shape=(count, count))
    _, label = connected_components(graph, directed=False)
    _, loop = np.unique(label[dense[:, 0]], return_inverse=True)
    return np.abs(np.bincount(loop, weights=terms)), loop


def tet_section_area(points, centre, normal):
    """Area (m2) of the plane's section of the tetrahedra ``points`` [M, 4, 3]."""
    d = (points - centre) @ normal
    above = d >= 0
    count = above.sum(1)
    cut = np.nonzero((count > 0) & (count < 4))[0]
    if not len(cut):
        return 0.0
    P, D, A, N = points[cut], d[cut], above[cut], count[cut]
    area = 0.0

    def cross_point(rows, i, j):
        t = D[rows, i] / (D[rows, i] - D[rows, j])
        return P[rows, i] + t[:, None] * (P[rows, j] - P[rows, i])

    rest = np.array([[k for k in range(4) if k != v] for v in range(4)])
    for lone_above, selector in ((True, N == 1), (False, N == 3)):
        rows = np.nonzero(selector)[0]
        if not len(rows):
            continue
        lone = np.argmax(A[rows] == lone_above, axis=1)
        others = rest[lone]
        corner = [cross_point(rows, lone, others[:, m]) for m in range(3)]
        area += (
            0.5
            * np.linalg.norm(np.cross(corner[1] - corner[0], corner[2] - corner[0]), axis=1).sum()
        )
    rows = np.nonzero(N == 2)[0]
    if len(rows):
        order = np.argsort(~A[rows], axis=1, kind="stable")  # the two above first
        a, b, c, e = (order[:, k] for k in range(4))
        ring = [cross_point(rows, a, c), cross_point(rows, a, e), cross_point(rows, b, e)]
        ring.append(cross_point(rows, b, c))
        area += (
            0.5
            * (
                np.linalg.norm(np.cross(ring[1] - ring[0], ring[2] - ring[0]), axis=1)
                + np.linalg.norm(np.cross(ring[2] - ring[0], ring[3] - ring[0]), axis=1)
            ).sum()
        )
    return float(area)


# ------------------------------------------------------------------------------ the geometry
@dataclass
class Geometry:
    """The mesh of one beat over the cine's phases.

    ``chambers``: name -> closed surface triangles [K, 3] (``LA`` and ``RA`` with the native vein
    roots, the atrium's blood); ``wall``: the aortic root wall cells [M, 4]; ``lumen`` /
    ``lumen_edges``: the closed aortic lumen triangles [K, 3] and one id per triangle edge
    [K, 3]; ``annulus``: node ids of the annulus surface; ``valves``: name -> orifice triangles
    [K, 3] of the mitral and tricuspid valve; ``positions``: node positions [N, 3] (metres) per
    phase; ``times_s``: the phase clocks."""

    chambers: dict
    wall: np.ndarray
    lumen: np.ndarray
    lumen_edges: np.ndarray
    annulus: np.ndarray
    positions: list
    valves: dict = field(default_factory=dict)
    times_s: list = field(default_factory=list)

    def snapshot(self, phase):
        """The pieces of phase ``phase``: the chamber triangles, the root pieces near the annulus
        center, the orifices and their centers."""
        X = self.positions[phase]
        centre = X[self.annulus].mean(0)
        wall_cells = self.wall[
            np.linalg.norm(X[self.wall].mean(1) - centre, axis=1) < ROOT_RADIUS_M
        ]
        near = np.linalg.norm(X[self.lumen].mean(1) - centre, axis=1) < ROOT_RADIUS_M
        return Snapshot(
            chambers={name: X[tri] for name, tri in self.chambers.items()},
            wall=X[wall_cells],
            lumen=X[self.lumen],
            lumen_near=near,
            centre=centre,
            geometry=self,
            root_nodes=X[np.unique(np.concatenate([wall_cells.ravel(), self.lumen[near].ravel()]))],
            root_wall=_local(wall_cells, wall_cells, self.lumen[near]),
            root_lumen=_local(self.lumen[near], wall_cells, self.lumen[near]),
            valve_nodes={name: X[np.unique(tri)] for name, tri in self.valves.items()},
            valve_cells={name: _local(tri, tri) for name, tri in self.valves.items()},
            valve_centres={name: X[np.unique(tri)].mean(0) for name, tri in self.valves.items()},
        )


def _local(cells, *pools):
    """``cells`` renumbered into the sorted unique node ids of the ``pools`` together."""
    ids = np.unique(np.concatenate([p.ravel() for p in pools]))
    return np.searchsorted(ids, cells)


@dataclass
class Snapshot:
    chambers: dict
    wall: np.ndarray
    lumen: np.ndarray
    lumen_near: np.ndarray
    centre: np.ndarray
    geometry: Geometry
    root_nodes: np.ndarray = None
    root_wall: np.ndarray = None
    root_lumen: np.ndarray = None
    valve_nodes: dict = field(default_factory=dict)
    valve_cells: dict = field(default_factory=dict)
    valve_centres: dict = field(default_factory=dict)

    def root_sections(self, centre, normal):
        """``(clearance_m, lumen_m2, wall_m2)`` of the plane against the root: the smallest
        distance of any root vertex (wall cell corners, lumen corners) when no cell or lumen
        triangle is cut (sections 0), else clearance 0 and the section areas of the lumen loops
        that come within the root radius and of the wall cells."""
        d_wall = (self.wall - centre) @ normal
        d_lumen = (self.lumen[self.lumen_near] - centre) @ normal
        cut = any(len(d) and ((d.min(1) < 0) & (d.max(1) >= 0)).any() for d in (d_wall, d_lumen))
        if not cut:
            return float(min(np.abs(d).min() for d in (d_wall, d_lumen) if len(d))), 0.0, 0.0
        wall = tet_section_area(self.wall, centre, normal)
        lumen = 0.0
        p0, p1, idx, edges, terms = section(self.lumen, centre, normal)
        loops, loop = loop_areas(idx, edges, terms, self.geometry.lumen_edges)
        if len(loops):
            close = np.linalg.norm(0.5 * (p0 + p1) - self.centre, axis=1) < ROOT_RADIUS_M
            lumen = float(loops[np.unique(loop[close])].sum())
        return 0.0, lumen, wall

    def root_state(self, centre, normal):
        """``(clearance_m, cut_area_m2)``: ``root_sections`` with the two sections added."""
        clearance, lumen, wall = self.root_sections(centre, normal)
        return clearance, lumen + wall

    def read_chambers(self, centre, normal):
        """The chamber sections (mm2) and the atrial gap (mm) of one plane in this phase."""
        out, curves = {}, {}
        for name in NAMES:
            p0, p1, _, _, terms = section(self.chambers[name], centre, normal)
            out[f"{name}_mm2"] = abs(float(terms.sum())) * 1e6
            curves[name] = (p0, p1)
        out["gap_mm"] = atrial_gap_mm(curves["LA"], curves["RA"])
        return out

    def valve_chord_mm(self, name, centre, normal):
        """Length (mm) of the section of an orifice surface (the chord through the valve)."""
        p0, p1, *_ = section(self.valve_pieces(name), centre, normal)
        return 1000.0 * float(np.linalg.norm(p1 - p0, axis=1).sum()) if len(p0) else 0.0

    def valve_pieces(self, name):
        return self.valve_nodes[name][self.valve_cells[name]]


# ------------------------------------------------------------------------------ the screen
def screen(snapshots, fam):
    """The root, the valves and the landmarks of every candidate in every phase at once:
    ``clearance_mm`` (least over the phases, 0 where the plane cuts the root), ``clearance_phase``,
    ``root_cut`` (any phase), ``root_cut_phase``, ``valves_cut`` (both orifices in every phase),
    ``landmark_mm`` (mean over the phases of the root mean square distance of the two orifice
    centers) and the distances per phase [P, C, 2]."""
    N = fam.normal
    offset = (fam.centre * N).sum(1)
    count = len(fam)
    clearance = np.full((len(snapshots), count), np.inf)
    cut = np.zeros((len(snapshots), count), bool)
    valves = np.ones(count, bool)
    distance = np.zeros((len(snapshots), count, len(VALVES)))
    for ph, snap in enumerate(snapshots):
        if len(snap.root_nodes):
            D = snap.root_nodes @ N.T - offset
            above = D >= 0
            for cells in (snap.root_wall, snap.root_lumen):
                if len(cells):
                    a = above[cells]
                    cut[ph] |= (a.any(1) & ~a.all(1)).any(0)
            clearance[ph] = np.where(cut[ph], 0.0, np.abs(D).min(0))
        for k, name in enumerate(VALVES):
            D = snap.valve_nodes[name] @ N.T - offset
            a = (D >= 0)[snap.valve_cells[name]]
            valves &= (a.any(1) & ~a.all(1)).any(0)
            distance[ph, :, k] = np.abs(snap.valve_centres[name] @ N.T - offset)
    landmark = np.sqrt((distance**2).mean(2)).mean(0)
    return {
        "clearance_mm": 1000 * clearance.min(0),
        "clearance_phase": clearance.argmin(0),
        "root_cut": cut.any(0),
        "root_cut_phase": cut.argmax(0),
        "valves_cut": valves,
        "landmark_mm": 1000 * landmark,
        "distance_mm_by_phase": 1000 * distance,
    }


def chamber_row(snapshots, fam, index):
    """The chamber readings of candidate ``index`` over all phases."""
    centre, normal = fam.centre[index], fam.normal[index]
    reads = [snap.read_chambers(centre, normal) for snap in snapshots]
    sections = np.array([[r[f"{name}_mm2"] for name in NAMES] for r in reads])
    gaps = [r["gap_mm"] for r in reads]
    four = bool(
        (sections >= MIN_CHAMBER_PIXELS * PIXEL_MM**2).all() and all(g is not None for g in gaps)
    )
    worst = int(np.argmax([-1 if g is None else g for g in gaps]))
    return {
        "all_four_chambers_cut": four,
        "worst_gap_mm": gaps[worst] if four else None,
        "worst_gap_phase": worst if four else None,
        "min_section_mm2": dict(zip(NAMES, sections.min(0).tolist(), strict=True)),
        "first_phase_section_mm2": dict(zip(NAMES, sections[0].tolist(), strict=True)),
        "gap_mm_by_phase": gaps,
    }


def root_cuts(snapshots, fam, index):
    """The root cut of candidate ``index`` over the phases: the largest lumen section, the largest
    wall section and the largest total (mm2) with their phases."""
    parts = [snap.root_sections(fam.centre[index], fam.normal[index])[1:] for snap in snapshots]
    lumen = [1e6 * p[0] for p in parts]
    wall = [1e6 * p[1] for p in parts]
    total = [a + b for a, b in zip(lumen, wall, strict=True)]
    return {
        "root_cut_lumen_mm2": float(max(lumen)),
        "root_cut_lumen_phase": int(np.argmax(lumen)),
        "root_cut_wall_mm2": float(max(wall)),
        "root_cut_wall_phase": int(np.argmax(wall)),
        "root_cut_area_mm2": float(max(total)),
        "root_cut_phase": int(np.argmax(total)),
    }


def sweep(geometry, fam, snapshots=None):
    """The table of all candidates: the screen of every one, the chamber readings of those that
    can matter (see the module text), the root sections of those the fallback may take."""
    snapshots = snapshots or [geometry.snapshot(p) for p in range(len(geometry.positions))]
    shot = screen(snapshots, fam)
    margin = 1000 * ROOT_MARGIN_M
    root_clear = shot["clearance_mm"] >= margin
    rows = [
        {
            "tilt_deg": float(fam.tilt[k]),
            "turn_deg": float(fam.turn[k]),
            "root_clearance_mm": float(shot["clearance_mm"][k]),
            "root_clearance_phase": int(shot["clearance_phase"][k]),
            "root_cut": bool(shot["root_cut"][k]),
            "root_cut_area_mm2": None,
            "root_cut_lumen_mm2": None,
            "root_cut_wall_mm2": None,
            "root_clear": bool(root_clear[k]),
            "valves_cut": bool(shot["valves_cut"][k]),
            "landmark_mm": float(shot["landmark_mm"][k]),
            "evaluated": False,
            "retention": None,
            "all_four_chambers_cut": None,
            "worst_gap_mm": None,
            "admissible": False,
        }
        for k in range(len(fam))
    ]

    def evaluate(indices):
        for k in indices:
            if not rows[k]["evaluated"]:
                rows[k].update(chamber_row(snapshots, fam, k), evaluated=True)
                rows[k]["admissible"] = bool(
                    rows[k]["all_four_chambers_cut"]
                    and rows[k]["root_clear"]
                    and rows[k]["valves_cut"]
                )

    start = fam.index(0.0, 0.0)

    def rate():
        for row in rows:
            if row["evaluated"]:
                row["retention"], row["retention_by_chamber"] = retention(
                    row["min_section_mm2"], rows[start]["min_section_mm2"]
                )

    evaluate([start])
    evaluate(np.nonzero(root_clear & shot["valves_cut"])[0])
    rate()
    if not any(r["admissible"] and r["retention"] >= RETENTION_FLOOR for r in rows):
        evaluate(np.nonzero(shot["valves_cut"])[0])
        rate()
        for k, row in enumerate(rows):
            if (
                row["evaluated"]
                and row["all_four_chambers_cut"]
                and row["retention"] >= RETENTION_FLOOR
                and row["root_cut"]
            ):
                row.update(root_cuts(snapshots, fam, k))
    if rows[start]["root_cut"] and rows[start]["root_cut_area_mm2"] is None:
        rows[start].update(root_cuts(snapshots, fam, start))
    for row in rows:
        if not row["root_cut"] and row["evaluated"]:
            row.update(
                root_cut_lumen_mm2=0.0,
                root_cut_wall_mm2=0.0,
                root_cut_area_mm2=0.0,
                root_cut_phase=row["root_clearance_phase"],
            )
    return rows, shot, snapshots


def retention(smallest, start):
    """``(r, per chamber)``: the smallest sections over the phases of a candidate against the
    starting plane's, each ratio capped at 1 (a larger section is not retention; a chamber the
    starting plane never cuts counts as 1), and their minimum."""
    ratios = {n: (min(smallest[n] / start[n], 1.0) if start[n] > 0 else 1.0) for n in NAMES}
    return min(ratios.values()), ratios


def _qualifying(pool, pixel_mm):
    smallest = min(row["worst_gap_mm"] for row in pool)
    return smallest, [row for row in pool if row["worst_gap_mm"] <= smallest + pixel_mm]


def _order(row):
    return (
        round(row["landmark_mm"], 6),
        abs(row["tilt_deg"]) + abs(row["turn_deg"]),
        row["turn_deg"],
        row["tilt_deg"],
    )


def _keeping(near):
    """The candidate of ``near`` with the best landmark order among those within
    ``RETENTION_BAND`` of the best retention."""
    best = max(r["retention"] for r in near)
    return min((r for r in near if r["retention"] >= best - RETENTION_BAND - 1e-12), key=_order)


def _least(rows, key, band):
    """The rows whose ``key`` is within ``band`` of the smallest."""
    smallest = min(key(r) for r in rows)
    return [r for r in rows if key(r) <= smallest + band]


def choose_plane(table, pixel_mm=PIXEL_MM):
    """``{"row", "kept", "smallest_gap_mm", "tolerance_mm", "aortic_root_clipped"}`` of the table
    of ``sweep``; ``ImagingRefusal`` when no candidate cuts four chambers and both valves in every
    phase with a retention of at least ``RETENTION_FLOOR``."""
    four = [r for r in table if r["evaluated"] and r["all_four_chambers_cut"] and r["valves_cut"]]
    keeping = [r for r in four if r["retention"] >= RETENTION_FLOOR]
    if not keeping:
        raise ImagingRefusal(
            "septum_plane",
            "no candidate plane cuts all four chambers and both valves in every phase and keeps "
            f"{RETENTION_FLOOR:.0%} of the smallest section of every chamber",
            {"table": table},
        )
    eligible = [r for r in keeping if r["admissible"]]
    clipped = None
    if eligible:
        smallest, near = _qualifying(eligible, pixel_mm)
        chosen = _keeping(near)
    else:
        pool = _least(keeping, lambda r: r["root_cut_lumen_mm2"], pixel_mm**2)
        pool = _least(pool, lambda r: r["root_cut_wall_mm2"], pixel_mm**2)
        smallest, near = _qualifying(pool, pixel_mm)
        chosen = min(near, key=_order)
        clipped = {
            "lumen_mm2": chosen["root_cut_lumen_mm2"],
            "lumen_phase": chosen.get("root_cut_lumen_phase"),
            "wall_mm2": chosen["root_cut_wall_mm2"],
            "wall_phase": chosen.get("root_cut_wall_phase"),
            "area_mm2": chosen["root_cut_area_mm2"],
            "worst_phase": chosen.get("root_cut_phase"),
            "clearance_mm": chosen["root_clearance_mm"],
            "clearance_phase": chosen["root_clearance_phase"],
        }
    return {
        "row": chosen,
        "kept": chosen["tilt_deg"] == 0 and chosen["turn_deg"] == 0,
        "smallest_gap_mm": smallest,
        "tolerance_mm": pixel_mm,
        "aortic_root_clipped": clipped,
    }


def turn_reasons(table, choice):
    """Why the plane is not the starting plane, from what the starting plane lacks: ``"chambers"``
    (a chamber or a valve is not cut in every phase), ``"root"`` (not clear of the aortic root),
    ``"septum"`` (its worst atrial gap is not within a pixel of the smallest), ``"landmarks"`` (it
    is fit but another qualifying plane lies nearer the valve centers); empty when kept."""
    if choice["kept"]:
        return []
    start = next(r for r in table if r["tilt_deg"] == 0 and r["turn_deg"] == 0)
    reasons = []
    if not start["all_four_chambers_cut"] or not start["valves_cut"]:
        reasons.append("chambers")
    if not start["root_clear"]:
        reasons.append("root")
    wide = start["worst_gap_mm"] is None or (
        start["worst_gap_mm"] > choice["smallest_gap_mm"] + choice["tolerance_mm"]
    )
    if wide and "chambers" not in reasons:
        reasons.append("septum")
    return reasons or ["landmarks"]


def slice_share(snapshot, centre, normal, thickness_m=SLICE_M, offsets=33):
    """Share of the cosine-weighted slice (``cos^2(pi w / thickness)`` over plus and minus half
    the thickness) whose parallel planes cut the aortic root near the crux (information only)."""
    w = np.linspace(-0.5, 0.5, offsets + 2)[1:-1] * thickness_m
    weight = np.cos(np.pi * w / thickness_m) ** 2
    normal = np.asarray(normal, float)
    cuts = [snapshot.root_state(np.asarray(centre) + s * normal, normal)[0] == 0.0 for s in w]
    return float((weight * np.array(cuts)).sum() / weight.sum())


def explanation(tilt, turn, reasons, clipped):
    """The caption clauses of the plane (empty when nothing is to say): the tilt and turn and why,
    and the aortic root that the plane cuts, with its section in the worst phase."""
    said = []
    if tilt or turn:
        moves = []
        if tilt:
            moves.append(f"tilted by {tilt:+g} degrees about the axis through the apex")
        if turn:
            moves.append(f"rotated by {turn:+g} degrees about the long axis")
        why = {
            "septum": "to cut the atrial septum in every phase",
            "root": "to reduce its cut of the aortic root"
            if clipped
            else "to clear the aortic root",
            "chambers": "to cut all four chambers and both valves in every phase",
            "landmarks": "to pass nearest the mitral and tricuspid valve centres",
        }
        reason = " and ".join(why[r] for r in reasons)
        said.append(f"{' and '.join(moves)} {reason}".rstrip())
    if clipped:
        if clipped["area_mm2"] > 0:
            said.append(
                "the plane cuts the aortic root wall/lumen beside the atrial septum "
                f"({clipped['area_mm2']:.0f} mm2 at most), as in a partial five-chamber view"
            )
        else:
            said.append(
                "the plane passes "
                f"{clipped['clearance_mm']:.2f} mm from the aortic root wall/lumen beside the "
                "atrial septum at its nearest, as in a partial five-chamber view"
            )
    return said


# ------------------------------------------------------------------------------ from the record
def edge_ids(triangles):
    """One id per triangle edge ``i`` (corners ``i`` and ``i + 1``), shared by neighbors."""
    tri = np.asarray(triangles)
    pairs = np.sort(np.stack([tri, np.roll(tri, -1, axis=1)], axis=-1), axis=-1).reshape(-1, 2)
    _, inverse = np.unique(pairs, axis=0, return_inverse=True)
    return inverse.reshape(len(tri), 3)


def aortic_wall_cells(parts):
    """Cells of label 40 nearer (at the reference positions) to the aortic lumen than to the
    pulmonary one."""
    from scipy.spatial import cKDTree

    arterial = parts.native_arterial_lumens
    if not {"aortic", "pulmonary"} <= arterial.keys() or parts.reference_positions_m is None:
        raise ImagingRefusal(
            "a4c_root_missing", "the mesh has no native aortic and pulmonary root lumens"
        )
    cells = parts.cells.cpu().numpy()[parts.labels.cpu().numpy() == 40]
    if not len(cells):
        raise ImagingRefusal("a4c_root_missing", "the mesh has no aortic root wall (label 40)")
    X = parts.reference_positions_m.cpu().numpy()
    centroid = X[cells].mean(1)
    near = {
        k: cKDTree(X[np.unique(arterial[k].triangles.cpu().numpy())]).query(centroid)[0]
        for k in ("aortic", "pulmonary")
    }
    return cells[near["aortic"] < near["pulmonary"]]


def geometry_of(parts, record, start_time_s, phase_duration_s=PHASE_DURATION_S):
    """The ``Geometry`` of the beat ``record`` at the cine clocks ``start_time_s + (phase + 1/2)
    * phase_duration_s`` (nearest recorded step)."""
    from cardioforger.imaging.frames import beat_frame_to_imaging

    times = np.asarray(record.times, float)
    index = [
        int(np.argmin(abs(times - (start_time_s + (p + 0.5) * phase_duration_s))))
        for p in range(PHASES)
    ]
    positions = [
        np.asarray(
            beat_frame_to_imaging(
                record, i, parts.node_count, parts.mesh_identity, velocities=False
            ).positions_m,
            float,
        )
        for i in index
    ]
    blood = {
        name: (
            parts.blood_boundary_triangles(name)
            if name in ("LA", "RA")
            else parts.cavity_triangles[name]
        )
        .cpu()
        .numpy()
        for name in NAMES
    }
    aortic = parts.native_arterial_lumens["aortic"]
    lumen = aortic.triangles.cpu().numpy()
    mesh = record.static.mesh
    triangles, ids = np.asarray(mesh["triangles"]), np.asarray(mesh["surface_ids"])
    valves = {name: triangles[ids == sid] for name, sid in VALVES.items()}
    if any(not len(v) for v in valves.values()):
        raise ImagingRefusal("a4c_valves_missing", "the mesh has no mitral or tricuspid orifice")
    return Geometry(
        blood,
        aortic_wall_cells(parts),
        lumen,
        edge_ids(lumen),
        np.unique(aortic.proximal_triangles.cpu().numpy()),
        positions,
        valves,
        times[index].tolist(),
    )


def _apex_of(positions, lv_nodes, toward_apex):
    """The LV node farthest along ``toward_apex``."""
    nodes = positions[lv_nodes]
    return nodes[np.argmax(nodes @ toward_apex)]


def lv_length_mm(positions, lv_nodes, toward_apex, mitral_centre, plane_normal):
    """The LV length in the plane: the in-plane distance (mm) from the apex (the LV node farthest
    along ``toward_apex``) to the mitral orifice center, both projected on the plane."""
    v = mitral_centre - _apex_of(positions, lv_nodes, toward_apex)
    v = v - (v @ plane_normal) * plane_normal
    return 1000.0 * float(np.linalg.norm(v))


@dataclass
class Plan:
    """What ``plan`` found: the geometry and its snapshots, the family, the table rows, the screen
    and the choice."""

    geometry: Geometry
    snapshots: list
    fam: Family
    rows: list
    shot: dict
    choice: dict
    lv_nodes: np.ndarray
    root_point: np.ndarray


def plan(
    parts, record, start_time_s, raw_plane, anchor_positions, phase_duration_s=PHASE_DURATION_S
):
    """Evaluate the candidates of ``raw_plane`` (see the module text); ``anchor_positions`` are
    the node positions at the prescription frame."""
    geometry = geometry_of(parts, record, start_time_s, phase_duration_s)
    anchor = np.asarray(anchor_positions, float)
    n0, r0 = _unit(raw_plane.normal), _unit(raw_plane.readout_axis)
    toward_apex = -_unit(np.cross(n0, r0))
    centre0 = np.asarray(raw_plane.center_m, float)
    lv_nodes = np.unique(geometry.chambers["LV"])
    apex = centre0 + ((anchor[lv_nodes] - centre0) @ toward_apex).max() * toward_apex
    root_point = anchor[geometry.annulus].mean(0)
    fam = family(raw_plane, apex, root_point)
    rows, shot, snapshots = sweep(geometry, fam)
    return Plan(geometry, snapshots, fam, rows, shot, choose_plane(rows), lv_nodes, root_point)


def describe(found, raw_plane):
    """The record of a ``Plan``: the compact table of all candidates and the full row of the
    chosen one with the checks of its view."""
    fam, rows, shot, snaps = found.fam, found.rows, found.shot, found.snapshots
    positions, lv_nodes = found.geometry.positions, found.lv_nodes
    choice = found.choice
    row = choice["row"]
    k = fam.index(row["tilt_deg"], row["turn_deg"])
    start = fam.index(0.0, 0.0)
    centre, normal = fam.centre[k], fam.normal[k]
    n0 = _unit(raw_plane.normal)
    toward_apex = fam.long_axis
    phase = row["root_cut_phase"] if row["root_cut"] else row["root_clearance_phase"]
    side = np.sign((found.root_point - fam.apex) @ n0) or 1.0
    crux = snaps[0].centre
    crux_in_start = crux - ((crux - fam.start.center_m) @ n0) * n0

    def length(p, n):
        return lv_length_mm(
            positions[p], lv_nodes, toward_apex, snaps[p].valve_centres["mitral"], n
        )

    apex_distance = [
        1000.0 * float((_apex_of(positions[p], lv_nodes, toward_apex) - centre) @ normal)
        for p in range(PHASES)
    ]
    full = {
        "tilt_deg": row["tilt_deg"],
        "turn_deg": row["turn_deg"],
        "plane_center_m": centre.tolist(),
        "plane_normal": normal.tolist(),
        "plane_readout": fam.readout[k].tolist(),
        "apex_m": fam.apex.tolist(),
        "apex_distance_to_plane_mm_by_phase": apex_distance,
        "crux_displacement_mm": 1000.0 * float(side * (crux_in_start - centre) @ normal),
        "landmark_mm": row["landmark_mm"],
        "landmark_start_plane_mm": float(rows[start]["landmark_mm"]),
        "distance_to_orifice_centres_mm_by_phase": {
            name: shot["distance_mm_by_phase"][:, k, i].tolist() for i, name in enumerate(VALVES)
        },
        "valve_chord_mm_first_phase": {
            name: snaps[0].valve_chord_mm(name, centre, normal) for name in VALVES
        },
        "first_phase_section_mm2": row["first_phase_section_mm2"],
        "min_section_mm2": row["min_section_mm2"],
        "gap_mm_by_phase": row["gap_mm_by_phase"],
        "root_clearance_mm": row["root_clearance_mm"],
        "root_cut_area_mm2": row["root_cut_area_mm2"],
        "root_cut_lumen_mm2": row["root_cut_lumen_mm2"],
        "root_cut_wall_mm2": row["root_cut_wall_mm2"],
        "lv_length_mm": {
            "start_plane_first_phase": length(0, n0),
            "chosen_first_phase": length(0, normal),
            "start_plane_shortest_phase": min(length(p, n0) for p in range(PHASES)),
            "chosen_shortest_phase": min(length(p, normal) for p in range(PHASES)),
        },
    }
    keys = [
        "tilt_deg", "turn_deg", "root_clearance_mm", "root_cut", "root_cut_area_mm2",
        "root_cut_lumen_mm2", "root_cut_wall_mm2",
        "root_clear", "valves_cut", "landmark_mm", "evaluated", "retention",
        "all_four_chambers_cut", "worst_gap_mm", "admissible",
    ]  # fmt: skip
    return {
        "rule": RULE,
        "tilt_range_deg": list(TILT_DEGREES),
        "turn_range_deg": list(TURN_DEGREES),
        "tilt_sign": fam.tilt_sign,
        "composition": "R_long(turn) R_readout(tilt) about the apex, axes of the starting plane",
        "pixel_mm": PIXEL_MM,
        "field_of_view_m": FOV_M,
        "matrix": MATRIX,
        "slice_m": SLICE_M,
        "min_chamber_pixels": MIN_CHAMBER_PIXELS,
        "root_margin_mm": 1000 * ROOT_MARGIN_M,
        "root_radius_mm": 1000 * ROOT_RADIUS_M,
        "phases": PHASES,
        "phase_clock_s": found.geometry.times_s,
        "table": [{key: r[key] for key in keys} for r in rows],
        "chosen": full,
        "tilt_deg": row["tilt_deg"],
        "angle_deg": row["turn_deg"],
        "kept": choice["kept"],
        "smallest_gap_mm": choice["smallest_gap_mm"],
        "tolerance_mm": choice["tolerance_mm"],
        "aortic_root_clipped": choice["aortic_root_clipped"],
        "retention": row["retention"],
        "retention_by_chamber": row["retention_by_chamber"],
        "start_plane": rows[start],
        "turn_reasons": turn_reasons(rows, choice),
        "root_slice_share": {
            "share": slice_share(snaps[phase], centre, normal),
            "phase": int(phase),
            "note": "cosine-weighted share of the slice whose parallel planes cut the aortic "
            "root within the root radius, chosen plane, worst phase; information only",
        },
    }


def prescribe_a4c(
    parts, record, start_time_s, raw_plane, anchor_positions, phase_duration_s=PHASE_DURATION_S
):
    """``(plane, record)``: the A4C plane of the rule and its record (``describe``)."""
    found = plan(parts, record, start_time_s, raw_plane, anchor_positions, phase_duration_s)
    row = found.choice["row"]
    return found.fam.plane(found.fam.index(row["tilt_deg"], row["turn_deg"])), describe(
        found, raw_plane
    )
