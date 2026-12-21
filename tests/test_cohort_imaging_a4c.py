"""The A4C plane rule of the cohort imaging stage: the plane family, the choice on a table of
candidates and the all-phase evaluation on a synthetic moving geometry."""

import itertools

import numpy as np
import pytest

from cardioforger.components.ct_mesh import cohort_imaging_a4c as a4c
from cardioforger.components.ct_mesh.cohort_imaging_steps import ImagingRefusal
from cardioforger.imaging.mr.protocol import MRPlane

PIXEL = a4c.PIXEL_MM
MM = 1e-3
CLEAR = 1000 * a4c.ROOT_MARGIN_M


# ---------------------------------------------------------------------------- tables
def _row(tilt, turn, gap, landmark=1.0, retention=1.0, clearance=5.0, cut=0.0, four=True,
         valves=True, weak="LA", lumen=None, wall=None):  # fmt: skip
    ratios = {name: 1.0 for name in a4c.NAMES}
    ratios[weak] = retention
    clear = clearance >= CLEAR
    return {
        "tilt_deg": float(tilt),
        "turn_deg": float(turn),
        "evaluated": True,
        "all_four_chambers_cut": four,
        "valves_cut": valves,
        "worst_gap_mm": gap if four else None,
        "landmark_mm": landmark,
        "retention": retention,
        "retention_by_chamber": ratios,
        "root_clear": clear,
        "root_clearance_mm": clearance,
        "root_clearance_phase": 3,
        "root_cut_area_mm2": cut,
        "root_cut_lumen_mm2": cut / 2 if lumen is None else lumen,
        "root_cut_wall_mm2": cut / 2 if wall is None else wall,
        "root_cut_lumen_phase": 6,
        "root_cut_wall_phase": 7,
        "root_cut_phase": 4,
        "admissible": clear and four and valves,
    }


def _pick(rows):
    choice = a4c.choose_plane(rows)
    return (choice["row"]["tilt_deg"], choice["row"]["turn_deg"]), choice


def test_the_starting_plane_is_kept_when_it_qualifies_and_keeps_everything():
    rows = [_row(0, 0, 3.9, landmark=0.1), _row(-3, 5, 3.5, landmark=0.2), _row(-3, -5, 9.0)]
    plane, choice = _pick(rows)
    assert plane == (0, 0) and choice["kept"] and choice["smallest_gap_mm"] == 3.5
    assert a4c.turn_reasons(rows, choice) == [] and choice["aortic_root_clipped"] is None


def test_a_candidate_beyond_one_pixel_of_the_smallest_gap_does_not_qualify():
    rows = [_row(0, 0, 8.0, landmark=0.1), _row(-3, 5, 2.5, landmark=4.0), _row(-4, 5, 4.2)]
    plane, choice = _pick(rows)
    assert plane == (-4, 5)  # 4.2 <= 2.5 + 1.75 and nearer than 4.0: the start (8.0) is out
    assert a4c.turn_reasons(rows, choice) == ["septum"]
    assert a4c.explanation(-4, 5, ["septum"], None) == [
        "tilted by -4 degrees about the axis through the apex and rotated by +5 degrees about the "
        "long axis to cut the atrial septum in every phase"
    ]


def test_the_root_the_valves_and_the_chambers_decide_who_is_admissible():
    rows = [
        _row(0, 0, 3.0, clearance=0.0, cut=40.0, landmark=0.1),  # clips the root
        _row(-1, 0, 2.0, clearance=0.8, landmark=0.2),  # 0.8 mm: short of half a pixel
        _row(-2, 0, 1.0, valves=False, landmark=0.3),  # misses a valve in some phase
        _row(-3, 0, None, four=False, landmark=0.4),  # misses a chamber in some phase
        _row(-5, 0, 3.0, clearance=1.0, landmark=2.0),
    ]
    plane, choice = _pick(rows)
    assert plane == (-5, 0) and choice["aortic_root_clipped"] is None
    assert choice["smallest_gap_mm"] == 3.0  # the gaps of the inadmissible ones set nothing
    assert a4c.turn_reasons(rows, choice) == ["root"]


def test_retention_beats_the_landmark_distance_when_they_disagree():
    rows = [
        _row(0, 0, 3.0, landmark=0.5, retention=1.0, clearance=0.0, cut=60.0),
        _row(-6, -2.5, 3.8, landmark=5.2, retention=0.78),  # nearest the landmarks, loses the LA
        _row(-4, -7.5, 3.7, landmark=5.6, retention=0.89),
    ]
    plane, choice = _pick(rows)
    assert plane == (-4, -7.5) and choice["aortic_root_clipped"] is None


def test_candidates_within_a_fiftieth_of_the_best_retention_count_as_equal():
    rows = [
        _row(-3, -5, 3.0, landmark=5.0, retention=0.90),
        _row(-3, -7.5, 3.0, landmark=1.0, retention=0.89),  # within 0.02: the nearer wins
        _row(-3, -10, 3.0, landmark=0.1, retention=0.87),  # 0.03 below: out
    ]
    assert _pick(rows)[0] == (-3, -7.5)
    rows[1]["retention"] = rows[1]["retention_by_chamber"]["LA"] = 0.88  # exactly 0.02 below
    assert _pick(rows)[0] == (-3, -7.5)
    rows[1]["retention"] = rows[1]["retention_by_chamber"]["LA"] = 0.87  # 0.03 below: out
    assert _pick(rows)[0] == (-3, -5)
    # equal in landmark: the smaller total angle, then the negative turn
    tie = [
        _row(-3, 5, 3, landmark=1.0),
        _row(-2, 5, 3, landmark=1.0),
        _row(-2, -5, 3, landmark=1.0),
    ]
    assert _pick(tie)[0] == (-2, -5)


def test_an_admissible_candidate_below_the_retention_floor_is_not_eligible():
    rows = [
        _row(0, 0, 3.0, clearance=0.0, cut=60.0, retention=1.0),
        _row(-5, 2.5, 3.0, landmark=0.5, retention=0.79),  # nearest the landmarks, keeps 79 %
        _row(-3, -7.5, 3.0, landmark=9.0, retention=0.80),  # exactly the floor: eligible
    ]
    plane, choice = _pick(rows)
    assert plane == (-3, -7.5) and choice["aortic_root_clipped"] is None
    assert a4c.RETENTION_FLOOR == 0.8 and "chamber_section_reduced" not in choice


def test_no_eligible_candidate_takes_the_smallest_cut_lumen_first_then_wall_among_the_keeping():
    rows = [
        _row(0, 0, 3.0, clearance=0.0, lumen=30.0, wall=100.0, cut=130.0, retention=1.0),
        # clear of the root but keeps only 70 %: not eligible and not in the fallback either
        _row(-5, 2.5, 3.0, retention=0.7),
        # the smallest cut overall, but keeps 70 %
        _row(-6, 0, 3.0, clearance=0.0, lumen=0.0, wall=2.0, cut=2.0, retention=0.7),
        _row(-3, -5, 3.0, clearance=0.0, lumen=9.0, wall=40.0, cut=49.0, retention=0.85),
        # the lumen section within one pixel area (3.06 mm2) of the smallest: the wall decides
        _row(-3, -7.5, 3.0, clearance=0.0, lumen=11.0, wall=20.0, cut=31.0, retention=0.82),
        _row(-4, -7.5, 3.0, clearance=0.0, lumen=5.0, wall=60.0, cut=65.0, retention=0.9),
        _row(-3, -10, 3.0, clearance=0.0, lumen=2.0, wall=90.0, cut=92.0, retention=0.95),
    ]
    plane, choice = _pick(rows)
    clipped = choice["aortic_root_clipped"]
    # lumen band: smallest keeping lumen 2.0, so up to 5.06: (-4, -7.5) and (-3, -10); wall 60 < 90
    assert plane == (-4, -7.5)
    assert clipped["lumen_mm2"] == 5.0 and clipped["wall_mm2"] == 60.0 and clipped["area_mm2"] == 65
    assert (clipped["lumen_phase"], clipped["wall_phase"], clipped["worst_phase"]) == (6, 7, 4)
    said = a4c.explanation(-4, -7.5, ["root"], clipped)
    assert said[0].endswith(
        "to reduce its cut of the aortic root"
    )  # a root that is cut is not "cleared"
    assert said[-1] == (
        "the plane cuts the aortic root wall/lumen beside the atrial septum (65 mm2 at most), "
        "as in a partial five-chamber view"
    )


def test_in_the_fallback_the_gap_then_the_landmark_decide_among_equal_cuts():
    cut = {"clearance": 0.0, "lumen": 5.0, "wall": 30.0, "cut": 35.0}
    rows = [
        _row(-3, -5, 3.0, landmark=4.0, **cut),
        _row(-3, -7.5, 3.0, landmark=2.0, **cut),
        _row(-3, -10, 8.0, landmark=0.1, **cut),  # gap beyond one pixel of the smallest
        _row(-2, -10, 3.5, landmark=2.0, **cut),  # same landmark: the smaller total angle wins
    ]
    assert _pick(rows)[0] == (-3, -7.5)  # |tilt| + |turn| of 10.5 against 12
    # nothing is cut: the plane passes the root within the margin; the sentence says how far
    near = [_row(0, 0, 3.0, clearance=0.3, landmark=0.5), _row(-3, -5, 3.0, clearance=0.6)]
    plane, choice = _pick(near)
    assert plane == (0, 0) and choice["aortic_root_clipped"]["area_mm2"] == 0.0
    said = a4c.explanation(0, 0, [], choice["aortic_root_clipped"])
    assert said == [
        "the plane passes 0.30 mm from the aortic root wall/lumen beside the atrial septum at its "
        "nearest, as in a partial five-chamber view"
    ]


def test_no_candidate_that_cuts_four_chambers_and_both_valves_refuses_the_view():
    rows = [_row(0, 0, None, four=False), _row(-3, 0, 3.0, valves=False)]
    with pytest.raises(ImagingRefusal) as refusal:
        a4c.choose_plane(rows)
    assert refusal.value.criterion == "septum_plane"
    # four chambers and both valves, but no plane keeps 80 % of every chamber
    with pytest.raises(ImagingRefusal) as refusal:
        a4c.choose_plane([_row(-3, 0, 3.0, retention=0.79), _row(0, 0, 3.0, retention=0.5)])
    assert refusal.value.criterion == "septum_plane"


def test_the_retention_is_the_weakest_chamber_against_the_starting_plane():
    start = {"LV": 1000.0, "RV": 800.0, "LA": 500.0, "RA": 0.0}
    r, ratios = a4c.retention({"LV": 900.0, "RV": 960.0, "LA": 250.0, "RA": 10.0}, start)
    assert r == 0.5 and ratios["LV"] == 0.9 and ratios["RA"] == 1.0  # a chamber never cut: 1
    assert ratios["RV"] == 1.0  # a larger section is not retention


# The 823 candidates near the choice (recorded 7 December 2026: tilt, turn, worst gap mm,
# landmark mm, retention, root clearance mm) and a candidate that sets the smallest gap.
RECORDED_823 = [
    (0, 0, 3.69, 2.65, 1.0, 0.0), (-6, -2.5, 3.81, 5.21, 0.78, 1.32),
    (-2, -15, 3.59, 7.76, 0.816, 1.70), (-4, -7.5, 3.67, 5.59, 0.894, 1.00),
    (-6, -5, 3.64, 6.32, 0.627, 2.28), (-4, -10, 3.63, 6.83, 0.809, 1.98),
    (-8, 10, 2.50, 20.0, 0.5, 3.0),
]  # fmt: skip


def test_the_choice_reproduces_on_the_recorded_candidates_of_823():
    rows = [
        _row(t, p, g, landmark=lm, retention=r, clearance=c, cut=0.0 if c else 100.0)
        for t, p, g, lm, r, c in RECORDED_823
    ]
    plane, choice = _pick(rows)
    assert plane == (-4, -7.5) and choice["smallest_gap_mm"] == 3.59  # (-8, 10) keeps only 50 %
    assert choice["row"]["retention"] == 0.894 and choice["aortic_root_clipped"] is None
    assert a4c.turn_reasons(rows, choice) == ["root"]


# ---------------------------------------------------------------------------- the plane family
# The long axis is z (the apex at z = -40 mm, the base towards +z); the starting plane is y = 0
# (normal -y, readout x, so that the phase axis normal x readout points to the base).
RAW = MRPlane((0.0, 0.0, 0.0), (0.0, -1.0, 0.0), (1.0, 0.0, 0.0))
APEX = np.array([0.0, 0.0, -0.04])


def _family(root_point=(0.0, 0.03, 0.0), **kw):
    return a4c.family(RAW, APEX, np.array(root_point, float), **kw)


def _height(fam, k, z):
    """Where candidate ``k`` crosses the line x = 0, z = ``z`` (the y of the plane there)."""
    c, n = fam.centre[k], fam.normal[k]
    return c[1] - ((0.0 - c[0]) * n[0] + (z - c[2]) * n[2]) / n[1]


def test_every_candidate_contains_the_apex_and_keeps_the_centre_on_its_sphere():
    fam = _family()
    assert len(fam) == len(a4c.tilts()) * len(a4c.turns()) == 11 * 25
    assert a4c.tilts()[0] == -7 and a4c.tilts()[-1] == 3 and a4c.turns()[0] == -30
    assert np.abs(((fam.apex - fam.centre) * fam.normal).sum(1)).max() < 1e-12
    assert np.allclose(np.linalg.norm(fam.centre - APEX, axis=1), 0.04)  # the center rotates
    assert np.allclose(np.linalg.norm(fam.normal, axis=1), 1)
    assert np.abs((fam.normal * fam.readout).sum(1)).max() < 1e-12
    start = fam.index(0.0, 0.0)
    assert np.allclose(fam.normal[start], RAW.normal) and np.allclose(fam.centre[start], 0)


def test_a_turn_without_tilt_is_a_turn_about_the_long_axis_and_keeps_the_centre():
    fam = _family()
    axis = np.cross(RAW.normal, RAW.readout_axis)  # the phase axis, +z
    for turn in (-30.0, -2.5, 12.5, 30.0):
        k = fam.index(0.0, turn)
        assert np.allclose(fam.centre[k], 0.0)  # the center lies on the axis
        assert np.allclose(np.cross(fam.normal[k], fam.readout[k]), axis)  # the long axis stays
        assert np.isclose(fam.normal[k] @ np.asarray(RAW.normal), np.cos(np.deg2rad(turn)))


@pytest.mark.parametrize("side", [+1.0, -1.0])
def test_a_negative_tilt_moves_the_plane_at_the_base_away_from_the_root(side):
    fam = _family(root_point=(0.0, 0.02 * side, 0.0))  # the root on either side of the plane
    for tilt in (-7.0, -5.0, -1.0):
        assert np.sign(_height(fam, fam.index(tilt, 0.0), 0.05)) == -side
    for tilt in (1.0, 3.0):
        assert np.sign(_height(fam, fam.index(tilt, 0.0), 0.05)) == side
    shift = abs(_height(fam, fam.index(-6.0, 0.0), 0.05))  # about L tan(6 degrees), L = 90 mm
    assert shift == pytest.approx(0.09 * np.tan(np.deg2rad(6.0)), rel=0.01)
    assert _height(fam, fam.index(-6.0, 0.0), -0.04) == pytest.approx(0.0, abs=1e-12)  # the apex


# ---------------------------------------------------------------------------- plane sections
def _sphere(radius, subdivisions=3):
    """Closed outward-oriented triangle mesh of a sphere (vertices [N, 3], triangles [K, 3])."""
    t = (1 + 5**0.5) / 2
    v = np.array(
        [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t),
         (0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)],
        float,
    )  # fmt: skip
    f = np.array(
        [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4),
         (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8),
         (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    )  # fmt: skip
    for _ in range(subdivisions):
        cache, verts, faces = {}, list(v / np.linalg.norm(v, axis=1)[:, None]), []

        def mid(a, b, cache=cache, verts=verts):
            key = tuple(sorted((a, b)))
            if key not in cache:
                p = verts[a] + verts[b]
                verts.append(p / np.linalg.norm(p))
                cache[key] = len(verts) - 1
            return cache[key]

        for a, b, c in f:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            faces += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        v, f = np.array(verts), np.array(faces)
    v = v / np.linalg.norm(v, axis=1)[:, None]
    p = v[f]
    inward = (np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]) * p.mean(1)).sum(1) < 0
    f[inward] = f[inward][:, ::-1]
    return radius * v, f


def _at(points, x, y, z):
    return np.asarray(points) + np.array([x, y, z])


def _box_tets(low, size):
    """The 6 tetrahedra of an axis-aligned cube [6, 4, 3] (Kuhn subdivision)."""
    low = np.asarray(low, float)
    tets = []
    for order in itertools.permutations(range(3)):
        corner, tet = np.zeros(3), [low.copy()]
        for axis in order:
            corner = corner.copy()
            corner[axis] = size
            tet.append(low + corner)
        tets.append(tet)
    return np.array(tets)


def test_the_section_of_a_closed_surface_has_the_area_of_the_circle_and_closes_its_loops():
    vertices, triangles = _sphere(0.02)
    points = vertices[triangles]
    *_, idx, edges, terms = a4c.section(points, np.zeros(3), np.array([0.0, 0.6, 0.8]))
    assert abs(terms.sum()) == pytest.approx(np.pi * 0.02**2, rel=0.01)
    loops, _ = a4c.loop_areas(idx, edges, terms, a4c.edge_ids(triangles))
    assert len(loops) == 1 and loops[0] == pytest.approx(abs(terms.sum()))
    off = a4c.section(points, np.array([0.015, 0, 0]), np.array([1.0, 0, 0]))
    assert abs(off[4].sum()) == pytest.approx(np.pi * (0.02**2 - 0.015**2), rel=0.02)


def test_two_separate_loops_are_two_loops_and_the_gap_is_the_distance_of_the_curves():
    vertices, triangles = _sphere(0.01)
    both = np.concatenate([triangles, triangles + len(vertices)])
    points = np.concatenate([_at(vertices, -0.02, 0, 0), _at(vertices, 0.02, 0, 0)])[both]
    *_, idx, e, terms = a4c.section(points, np.zeros(3), np.array([0.0, 1.0, 0.0]))
    loops, _ = a4c.loop_areas(idx, e, terms, a4c.edge_ids(both))
    assert len(loops) == 2 and np.allclose(loops, np.pi * 0.01**2, rtol=0.01)
    normal = np.array([0.0, 1.0, 0.0])
    left = a4c.section(_at(vertices, -0.02, 0, 0)[triangles], np.zeros(3), normal)[:2]
    right = a4c.section(_at(vertices, 0.02, 0, 0)[triangles], np.zeros(3), normal)[:2]
    assert a4c.atrial_gap_mm(left, right) == pytest.approx(20.0, abs=0.2)
    assert a4c.atrial_gap_mm(left, (np.zeros((0, 3)), np.zeros((0, 3)))) is None


def test_the_section_of_tetrahedra_is_the_area_of_the_cut_box():
    tets = _box_tets([0.0, 0.0, 0.0], 0.01)
    flat = a4c.tet_section_area(tets, np.array([0, 0, 0.0033]), np.array([0.0, 0, 1.0]))
    assert flat == pytest.approx(1e-4, rel=1e-9)
    slant = np.array([1.0, 0, 1.0]) / 2**0.5
    assert a4c.tet_section_area(tets, np.array([0.005, 0.005, 0.005]), slant) == pytest.approx(
        1e-4 * 2**0.5, rel=1e-9
    )
    assert a4c.tet_section_area(tets, np.array([0, 0, 0.02]), np.array([0.0, 0, 1.0])) == 0.0


# ---------------------------------------------------------------------------- a moving geometry
# The ventricles lie below (z -40 to -10 mm) and the atria above the crux (z 10 to 40 mm); the
# atrial septum is a gap of ``g`` mm between two prisms whose facing faces run along z with the
# slant ``k`` (the faces lie at x = k y -/+ g / 2), so that the atrial sections of the plane y = 0
# turned by ``a`` about z are ``g / (cos a - k sin a)`` apart. The aortic root is a cube of wall
# cells (10 mm) around a lumen sphere (3 mm) at ``(rx, ry)`` mm in the crux plane z = 0; the two
# orifices are discs at x = -20 and +20 mm (the mitral one at y = ``my``) in the plane z = 0.
G = 10.0


def _prism(polygon, z0, z1, base):
    """Nodes [2n, 3] (mm) and outward triangles of a prism over the convex polygon (xy, mm)."""
    n = len(polygon)
    nodes = np.array([(*p, z) for z in (z0, z1) for p in polygon], float)
    tri = [(0, i + 1, i) for i in range(1, n - 1)]
    tri += [(n, n + i, n + i + 1) for i in range(1, n - 1)]
    for i in range(n):
        j = (i + 1) % n
        tri += [(i, j, n + j), (i, n + j, n + i)]
    tri = np.array(tri)
    p = nodes[tri]
    if np.einsum("ni,ni->n", p[:, 0], np.cross(p[:, 1], p[:, 2])).sum() < 0:
        tri = tri[:, ::-1]
    return nodes, tri + base


def _disc(centre, radius=15.0, count=8):
    angle = np.linspace(0, 2 * np.pi, count, endpoint=False)
    ring = np.stack([radius * np.cos(angle), radius * np.sin(angle), 0 * angle], 1)
    nodes = np.concatenate([[[0.0, 0.0, 0.0]], ring]) + centre
    tri = np.array([(0, 1 + i, 1 + (i + 1) % count) for i in range(count)])
    return nodes, tri


def _blocks(k, g, root, mitral_y):
    def c(y):
        return k * y

    polygons = {
        "LV": ([(-40, -20), (-3, -20), (-3, 20), (-40, 20)], -40, -10),
        "RV": ([(3, -20), (40, -20), (40, 20), (3, 20)], -40, -10),
        "LA": ([(-40, -20), (c(-20) - g / 2, -20), (c(20) - g / 2, 20), (-40, 20)], 10, 40),
        "RA": ([(c(-20) + g / 2, -20), (40, -20), (40, 20), (c(20) + g / 2, 20)], 10, 40),
    }
    nodes, tris, base = [], {}, 0
    for name, (polygon, z0, z1) in polygons.items():
        block, tri = _prism(polygon, z0, z1, base)
        nodes.append(block)
        tris[name] = tri
        base += len(block)
    box = _at(_box_tets([-5.0, -5.0, -5.0], 10.0), root[0], root[1], 0.0)
    lumen_nodes, lumen_tri = _sphere(3.0, 2)
    mitral = _disc([-20.0, mitral_y, 0.0])
    tricuspid = _disc([20.0, 0.0, 0.0])
    return nodes, tris, box, _at(lumen_nodes, root[0], root[1], 0.0), lumen_tri, mitral, tricuspid


def _geometry(phases):
    """``phases``: per phase ``(k, g, (rx, ry))`` or ``(k, g, (rx, ry), mitral_y)``."""
    phases = [p if len(p) == 4 else (*p, 0.0) for p in phases]
    nodes, tris, box, _, lumen_tri, mitral, tricuspid = _blocks(*phases[0])
    n_chamber = sum(len(b) for b in nodes)
    wall_base, lumen_base = n_chamber, n_chamber + box.shape[0] * 4
    mitral_base = lumen_base + len(_sphere(3.0, 2)[0])
    tricuspid_base = mitral_base + len(mitral[0])
    positions = []
    for k, g, root, my in phases:
        blocks, _, box_, lumen_nodes, _, mitral_, tricuspid_ = _blocks(k, g, root, my)
        flat = [*blocks, box_.reshape(-1, 3), lumen_nodes, mitral_[0], tricuspid_[0]]
        positions.append(MM * np.concatenate(flat))
    lumen = lumen_tri + lumen_base
    return a4c.Geometry(
        tris,
        wall_base + np.arange(box.shape[0] * 4).reshape(-1, 4),
        lumen,
        a4c.edge_ids(lumen),
        np.unique(lumen),
        positions,
        {"mitral": mitral[1] + mitral_base, "tricuspid": tricuspid[1] + tricuspid_base},
    )


FAR = (0.0, 30.0)  # the root 30 mm from the plane y = 0: clear at every turn of the sweep
TURN_ONLY = {"tilt_list": [0.0]}


def _choose(geometry, **kw):
    fam = _family(**kw)
    rows, _, _ = a4c.sweep(geometry, fam)
    return a4c.choose_plane(rows), rows, fam


def _gap(turn, k, g=G):
    a = np.deg2rad(turn)
    return g / (np.cos(a) - k * np.sin(a))


def test_the_synthetic_scene_gives_the_sections_the_gaps_and_the_landmarks_computed_by_hand():
    geometry = _geometry([(1.0, G, FAR)])
    fam = _family(**TURN_ONLY, turn_list=[-30.0, -7.5, 0.0, 20.0])
    rows, _, _ = a4c.sweep(geometry, fam)
    for row in rows:
        assert row["worst_gap_mm"] == pytest.approx(_gap(row["turn_deg"], 1.0), abs=0.05)
        assert row["admissible"] and row["root_clearance_mm"] > 15 and row["valves_cut"]
        # the orifice centers (+-20 mm) lie 20 |sin a| from the plane: landmark = 20 |sin a|
        assert row["landmark_mm"] == pytest.approx(20 * abs(np.sin(np.deg2rad(row["turn_deg"]))))
    first = rows[2]["first_phase_section_mm2"]  # plane y = 0: the LV is 37 mm x 30 mm
    assert first["LV"] == pytest.approx(37 * 30) and first["RV"] == pytest.approx(37 * 30)
    assert rows[2]["retention"] == pytest.approx(1.0)


def test_a_slanted_septum_is_turned_to_a_qualifying_plane_and_a_straight_one_is_kept():
    choice, rows, _ = _choose(_geometry([(1.0, G, FAR)]), **TURN_ONLY)
    smallest = min(r["worst_gap_mm"] for r in rows)
    assert choice["smallest_gap_mm"] == pytest.approx(smallest)
    assert _gap(0, 1.0) > smallest + PIXEL  # the starting plane does not qualify
    assert choice["row"]["worst_gap_mm"] <= smallest + PIXEL and not choice["kept"]
    assert a4c.turn_reasons(rows, choice) == ["septum"]
    assert _choose(_geometry([(0.0, G, FAR)]), **TURN_ONLY)[0]["kept"]


def test_every_phase_counts_a_septum_that_only_slants_and_widens_in_a_late_phase():
    steady = [(0.0, G, FAR)] * 7
    assert _choose(_geometry(steady[:1]), **TURN_ONLY)[0]["kept"]  # one frame sees nothing wrong
    late = [*steady, (1.0, 2 * G, FAR)]  # phase 7: gap 20 mm at 0 degrees
    choice, rows, fam = _choose(_geometry(late), **TURN_ONLY)
    start = rows[fam.index(0.0, 0.0)]
    assert start["worst_gap_phase"] == 7 and start["worst_gap_mm"] == pytest.approx(2 * G, abs=0.1)
    assert [round(g, 1) for g in start["gap_mm_by_phase"][6:]] == [10.0, 20.0]
    assert not choice["kept"] and choice["row"]["turn_deg"] < 0  # this slant needs a negative turn
    assert a4c.turn_reasons(rows, choice) == ["septum"]


def test_a_root_that_comes_to_the_plane_in_one_phase_removes_the_turns_that_cut_it():
    near = (30.0, 0.0)  # in phase 5 the root lies on the plane y = 0 at x = 30 mm
    phases = [(0.0, G, FAR)] * 5 + [(0.0, G, near)] + [(0.0, G, FAR)] * 2
    choice, rows, fam = _choose(_geometry(phases), **TURN_ONLY)
    start = rows[fam.index(0.0, 0.0)]
    assert start["root_clearance_phase"] == 5 and start["root_cut_area_mm2"] > 100
    assert not start["admissible"]
    first_only, _, _ = a4c.sweep(_geometry(phases[:1]), fam)
    assert first_only[fam.index(0.0, 0.0)]["admissible"]
    clear = [r["turn_deg"] for r in rows if r["admissible"]]
    assert -15.0 in clear and 15.0 in clear and -12.5 not in clear and 0.0 not in clear
    assert choice["row"]["root_clearance_phase"] == 5
    assert abs(choice["row"]["turn_deg"]) >= 15 and a4c.turn_reasons(rows, choice) == ["root"]
    # the same retention and landmark at -15 and +15: the negative turn is taken
    assert choice["row"]["turn_deg"] in (-15.0, 15.0)
    tied = [r for r in rows if r["turn_deg"] in (-15.0, 15.0)]
    assert tied[0]["landmark_mm"] == pytest.approx(tied[1]["landmark_mm"])
    if abs(tied[0]["retention"] - tied[1]["retention"]) < 1e-9:
        assert choice["row"]["turn_deg"] == -15.0


def test_a_tilt_clears_a_root_that_a_small_turn_cannot_and_costs_the_landmark_distance():
    # wall cells over y = -1 to 9 mm and z = -5 to 5 mm; the apex is 35 to 45 mm below them
    geometry = _geometry([(0.0, G, (0.0, 4.0))])
    fam = _family(root_point=(0.0, 0.004, 0.0), turn_list=[0.0], tilt_list=[-7, -5, -4, -3, 0, 3])
    rows, _, _ = a4c.sweep(geometry, fam)
    by_tilt = {r["tilt_deg"]: r for r in rows}
    assert not by_tilt[0.0]["root_clear"] and not by_tilt[3.0]["root_clear"]
    assert not by_tilt[-3.0]["root_clear"]  # 35 mm x tan 3 degrees = 1.83 mm: 0.83 mm from the cube
    assert by_tilt[-4.0]["root_clear"] and by_tilt[-7.0]["root_clear"]
    choice = a4c.choose_plane(rows)
    assert choice["row"]["tilt_deg"] == -4.0  # the landmark distance grows with the tilt
    assert a4c.turn_reasons(rows, choice) == ["root"]
    assert by_tilt[-4.0]["landmark_mm"] > by_tilt[0.0]["landmark_mm"]


def test_a_valve_that_leaves_every_candidate_plane_in_one_phase_refuses_the_view():
    away = [(0.0, G, FAR)] * 3 + [(0.0, G, FAR, 60.0)] + [(0.0, G, FAR)] * 2  # mitral y = 60 mm
    fam = _family(tilt_list=[0.0, -2.0], turn_list=[-5.0, 0.0, 5.0])
    rows, _, _ = a4c.sweep(_geometry(away), fam)
    assert not any(r["valves_cut"] for r in rows)
    with pytest.raises(ImagingRefusal) as refusal:
        a4c.choose_plane(rows)
    assert refusal.value.criterion == "septum_plane"


def test_a_root_on_the_long_axis_leaves_no_clear_plane_and_the_smallest_section_is_recorded():
    fam = _family(root_point=(0.0, 0.0, 0.0), **TURN_ONLY)
    rows, _, _ = a4c.sweep(_geometry([(0.0, G, (0.0, 0.0))] * 3), fam)
    assert not any(row["admissible"] for row in rows)
    choice = a4c.choose_plane(rows)
    clipped = choice["aortic_root_clipped"]
    # the cube (10 mm of section width / cos(a), 10 mm high) and the lumen sphere (3 mm radius)
    assert choice["row"]["turn_deg"] == 0 and clipped["area_mm2"] == pytest.approx(128.3, rel=0.03)
    row = next(r for r in rows if r["turn_deg"] == 20.0)
    assert row["root_cut_area_mm2"] == pytest.approx(100 / np.cos(np.deg2rad(20)) + 28.3, rel=0.03)


def test_the_slice_share_is_the_cosine_weighted_part_of_the_slice_that_reaches_the_root():
    snapshot = _geometry([(0.0, G, FAR)]).snapshot(0)  # the cube spans y = 25 to 35 mm
    normal = np.array([0.0, 1.0, 0.0])
    assert a4c.slice_share(snapshot, np.zeros(3), normal) == 0.0
    assert a4c.slice_share(snapshot, np.array([0.0, 0.030, 0.0]), normal) == pytest.approx(1.0)
    w = np.linspace(-4, 4, 4001)
    weight = np.cos(np.pi * w / 8) ** 2
    expected = weight[w >= 2].sum() / weight.sum()  # planes 2 to 4 mm above y = 23 mm reach 25 mm
    got = a4c.slice_share(snapshot, np.array([0.0, 0.023, 0.0]), normal)
    assert got == pytest.approx(expected, abs=0.03)
