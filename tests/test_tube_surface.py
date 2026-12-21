"""The tube's actual surface against the heart: rings, ray parity and the two tiers."""

import numpy as np
import pytest

from cardioforger.anatomy import vessel_tubes_surface as vs


def _cube(lo, hi):
    """Closed triangle mesh [12,3,3] of the axis-aligned box lo..hi."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    v = np.array(
        [[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
    )
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    tri = []
    for a, b, c, d in quads:
        tri += [(a, b, c), (a, c, d)]
    return v[np.array(tri)]


def test_ray_parity_finds_the_points_inside_a_closed_mesh():
    box = _cube([0, 0, 0], [10, 10, 10])
    pts = np.array([[5, 5, 5], [15, 5, 5], [-3, 5, 5], [5, 12, 5], [9.9, 0.1, 9.9]])
    np.testing.assert_array_equal(vs.in_closed_mesh(pts, box), [True, False, False, False, True])


def test_ring_points_lie_on_circles_normal_to_the_centreline():
    x = np.zeros((1, 6, 3))
    x[0, :, 2] = np.arange(6) * 2.0
    r = np.full((1, 6), 3.0)
    ring = vs.ring_points(x, r, k=8)
    assert ring.shape == (1, 6, 8, 3)
    rel = ring - x[:, :, None]
    np.testing.assert_allclose(np.linalg.norm(rel, axis=-1), 3.0)
    np.testing.assert_allclose(rel[..., 2], 0.0, atol=1e-12)


def _tissue():
    """A slab of tetrahedra (a wall) 4 to 8 mm from the axis: two tets filling a box."""
    nodes = np.array(
        [[x, y, z] for x in (4.0, 8.0) for y in (-5.0, 5.0) for z in (-2.0, 12.0)], float
    )
    # a box split into five tetrahedra
    tets = np.array([[0, 1, 2, 4], [1, 2, 3, 7], [1, 4, 5, 7], [2, 4, 6, 7], [1, 2, 4, 7]])
    return vs.TissueIndex(tets, {"wall": np.arange(len(tets))}, np.stack([nodes, nodes]))


def test_a_point_inside_the_cells_of_a_structure_has_a_depth_below_its_boundary():
    index = _tissue()
    depth = index.depth("wall", 0, np.array([[6.0, 0.0, 5.0], [2.0, 0.0, 5.0], [6.0, 0.0, 5.0]]))
    assert depth[1] == 0.0  # outside the slab
    assert 1.5 < depth[0] < 4.0  # in the middle of a 4 mm slab, 5+ mm from the ends
    assert depth[0] == depth[2]


def _gate(native_blood=0.0, native_tissue=0.0):
    box = _cube([20, -5, -5], [30, 5, 15])  # a chamber's blood, 20 mm off the axis
    samples = {"chamber": np.array([[20.0, 0, 5.0], [24.0, 0, 5.0]])}
    return vs.SurfaceGate(
        _tissue(), {"chamber": [box, box]}, samples, {"chamber": native_blood},
        {"wall": native_tissue}, "cpu",
    )  # fmt: skip


def _tube(shift=0.0):
    x = np.zeros((2, 5, 3))
    x[:, :, 2] = np.arange(5) * 2.0
    x[..., 0] += shift
    return x


def test_a_tube_clear_of_the_neighbours_meets_both_tiers():
    ev = _gate().evaluate(_tube(), np.full((2, 5), 2.0), np.full((2, 5), 1.0))
    assert ev["tier_a"] == 0.0 and ev["tier_b"] == 0.0


def test_a_lumen_in_a_wall_or_a_chamber_is_tier_a_the_outer_surface_in_a_wall_is_tier_b():
    r, w = np.full((2, 5), 2.0), np.full((2, 5), 1.0)
    # the lumen surface (radius 2) reaches the slab at x = 4: shifted 3 mm it is 1 mm inside it:
    # tier B (the wall that remains is judged against the blood, not the cells)
    ev = _gate().evaluate(_tube(3.0), r, w)
    assert ev["tissue_lumen"]["wall"] > 0.5 and ev["tier_a"] == 0.0
    assert ev["tier_b"] >= ev["tissue_lumen"]["wall"]
    # the outer surface (radius 3) is in the wall 1 mm earlier: shifted 1.5 mm, lumen clear of it
    ev = _gate().evaluate(_tube(1.5), r, w)
    assert ev["tissue_lumen"]["wall"] == 0.0 and ev["tissue_outer"]["wall"] > 0.0
    assert ev["tier_b"] == pytest.approx(ev["tissue_outer"]["wall"]) and ev["tier_a"] == 0.0
    # the native root's own outer wall is as deep: nothing to report
    deep = _gate(native_tissue=ev["tissue_outer"]["wall"]).evaluate(_tube(1.5), r, w)
    assert deep["tier_b"] == 0.0
    # in the chamber (the cube from x = 20): the lumen surface is tier A, no allowance
    ev = _gate(native_blood=5.0).evaluate(_tube(24.0), r, w)
    assert ev["blood_lumen"]["chamber"] > 0.0 and ev["tier_a"] >= ev["blood_lumen"]["chamber"]
    # the outer surface alone in the chamber: lumen at x = 19.2 (0.8 mm clear), outer at 21.2
    w2 = np.full((2, 5), 2.0)
    gate = _gate(native_blood=0.0)
    gate.native_separation = {"chamber": (0.9, 0, 0)}
    ev = gate.evaluate(_tube(17.2), r, w2)
    assert ev["blood_lumen"]["chamber"] == 0.0 and ev["blood_outer"]["chamber"] > 0.0
    assert ev["separation_short_mm"]["chamber"] == 0.0
    assert ev["tier_a"] == pytest.approx(ev["blood_outer"]["chamber"])
    # the same outer depth is allowed where the native root's own outer wall is that deep
    gate = _gate(native_blood=ev["blood_outer"]["chamber"])
    gate.native_separation = {"chamber": (0.9, 0, 0)}
    assert gate.evaluate(_tube(17.2), r, w2)["tier_a"] == 0.0


def test_the_blood_of_the_other_root_counts_only_where_it_stays():
    box = _cube([-3, -3, -3], [3, 3, 3])
    index = vs.TissueIndex(np.zeros((0, 4), int), {}, np.zeros((1, 1, 3)))
    gate = vs.SurfaceGate(
        index, {"other_root": [box]}, {"other_root": np.array([[3.0, 0.0, 0.0]])}, {}, {}, "cpu",
        retained={"other_root": lambda points, f: points[:, 2] < 0.0},
    )  # fmt: skip
    x = np.zeros((1, 3, 3))
    x[0, :, 2] = [-1.0, 0.0, 1.0]
    ev = gate.evaluate(x, np.full((1, 3), 0.5), np.full((1, 3), 0.2))
    assert 0.0 < ev["blood_lumen"]["other_root"] < 4.0  # the part that stays is entered
    x[0, :, 2] = [1.0, 1.5, 2.0]  # only the part that is replaced
    ev = gate.evaluate(x, np.full((1, 3), 0.5), np.full((1, 3), 0.2))
    assert ev["blood_lumen"]["other_root"] == 0.0


def test_distance_to_a_triangle_mesh_is_the_closest_point_distance():
    tri = np.array([[[0.0, 0, 0], [4.0, 0, 0], [0.0, 4.0, 0]]])
    pts = np.array(
        [[1.0, 1.0, 3.0], [-3.0, -4.0, 0.0], [5.0, 5.0, 0.0], [2.0, 2.0, 0.0], [2.0, -2.0, 1.0]]
    )
    # above the face; beyond a vertex; beyond the long edge; on the edge; beyond a short edge
    expected = [3.0, 5.0, np.hypot(3.0, 3.0), 0.0, np.hypot(2.0, 1.0)]
    np.testing.assert_allclose(vs.distance_to_mesh(pts, tri), expected, atol=1e-9)


def test_the_separation_from_a_blood_is_held_to_what_the_native_root_has_and_to_half_a_voxel():
    box = _cube([20, -5, -5], [30, 5, 15])
    index = vs.TissueIndex(np.zeros((0, 4), int), {}, np.zeros((1, 1, 3)))
    gate = vs.SurfaceGate(
        index, {"chamber": [box, box]}, {"chamber": np.array([[20.0, 0, 5.0]])}, {}, {}, "cpu"
    )
    x = np.zeros((2, 5, 3))
    x[:, :, 2] = np.arange(5) * 2.0
    r, w = np.full((2, 5), 2.0), np.full((2, 5), 2.0)  # the tube's own wall: the cap, 2.0 mm
    x[..., 0] += 17.5  # lumen surface at x = 19.5: 0.5 mm from the blood
    gate.native_separation = {"chamber": (0.9, 0, 0)}  # the native root is 0.9 mm from it
    ev = gate.evaluate(x, r, w)
    assert ev["separation_mm"]["chamber"] == pytest.approx(0.5, abs=1e-6)
    assert ev["separation_required_mm"]["chamber"] == pytest.approx(0.75)  # max(0.65, the floor)
    assert ev["separation_short_mm"]["chamber"] == pytest.approx(0.25 + 0.25)  # 0.75 - 0.5 + tol
    # the heart's own roots touch (0.4 mm, under the floor): the tube is asked for no more
    gate.native_separation = {"chamber": (0.4, 0, 0)}
    ev = gate.evaluate(x, r, w)
    assert ev["separation_required_mm"]["chamber"] == pytest.approx(0.4)
    assert ev["separation_short_mm"]["chamber"] == 0.0
    gate.native_separation = {"chamber": (0.0, 0, 0)}  # in contact: nothing required
    assert gate.evaluate(x, r, w)["separation_short_mm"]["chamber"] == 0.0
    gate.native_separation = {
        "chamber": (1.5, 0, 0)
    }  # a thicker wall at the native root: required 1.25
    assert gate.evaluate(x, r, w)["separation_required_mm"]["chamber"] == pytest.approx(1.25)
    gate.native_separation = {"chamber": (30.0, 0, 0)}  # far in the native root: capped by the wall
    ev = gate.evaluate(x, r, w)
    assert ev["separation_required_mm"]["chamber"] == pytest.approx(2.0 - vs.TOLERANCE_MM)
    assert ev["separation_short_mm"]["chamber"] == pytest.approx(1.75 - 0.5 + 0.25)


def test_the_profile_gives_the_failing_measure_per_node():
    box = _cube([20, -5, -5], [30, 5, 15])
    index = vs.TissueIndex(np.zeros((0, 4), int), {}, np.zeros((1, 1, 3)))
    gate = vs.SurfaceGate(
        index, {"chamber": [box]}, {"chamber": np.array([[20.0, 0, 5.0]])}, {}, {}, "cpu"
    )
    gate.native_separation = {"chamber": (5.0, 0, 0)}
    x = np.zeros((1, 6, 3))
    x[0, :, 2] = 8.0  # a vessel running at the chamber along x: its rings face it
    x[0, :, 0] = [0.0, 5.0, 10.0, 15.0, 19.4, 22.0]  # approaching, then into the chamber
    r, w = np.full((1, 6), 1.0), np.full((1, 6), 1.0)
    prof = gate.profile(x, r, w)
    assert prof["tier_a"].shape == (6,)
    assert prof["tier_a"][0] == 0.0 and prof["tier_a"][1] == 0.0  # far: met
    assert prof["separation_short"][4] > 0.0 and prof["blood_lumen"][4] == 0.0  # too near, not in
    assert prof["blood_lumen"][5] > 0.0  # in the blood
    ev = gate.evaluate(x, r, w)
    assert ev["tier_a"] == pytest.approx(prof["tier_a"].max(), rel=1e-6)


def _gate_with_chamber():
    box = _cube([20, -5, -5], [30, 5, 15])
    index = vs.TissueIndex(np.zeros((0, 4), int), {}, np.zeros((1, 1, 3)))
    return vs.SurfaceGate(
        index, {"chamber": [box]}, {"chamber": np.array([[20.0, 0, 5.0]])}, {}, {}, "cpu"
    )


def test_a_lumen_half_inside_chamber_blood_is_half_lost_and_refuses_above_a_third():
    gate = _gate_with_chamber()
    x = np.zeros((1, 6, 3))
    x[0, :, 2] = 8.0
    x[0, :, 0] = np.arange(6) * 2.0 + 16.0  # along x into the chamber face at x = 20
    # rings in planes normal to x: the plane x = 22 is wholly inside, 16 wholly outside; use a
    # tube running alongside the face instead: axis at x = 20 (the face), radius 2
    x[0, :, 0] = 20.0
    x[0, :, 2] = np.arange(6) * 2.0
    r, w = np.full((1, 6), 2.0), np.full((1, 6), 1.0)
    ev = gate.evaluate(x, r, w)
    assert ev["lost_lumen_fraction"]["fraction"] == pytest.approx(0.5, abs=0.06)
    assert ev["refusal_mm"] > vs.TOLERANCE_MM  # above a third
    x[0, :, 0] = 17.0  # the lumen reaches x = 19: clear of the chamber
    ev = gate.evaluate(x, r, w)
    assert ev["lost_lumen_fraction"]["fraction"] == 0.0 and ev["refusal_mm"] == 0.0
    x[0, :, 0] = (
        20.0 - 2.0 * 0.8
    )  # a sliver (about a fifth) inside the chamber: flagged, not refused
    ev = gate.evaluate(x, r, w)
    assert 0.0 < ev["lost_lumen_fraction"]["fraction"] < 1.0 / 3.0
    assert ev["refusal_mm"] == 0.0 and ev["blood_lumen"]["chamber"] > 0.0  # the number stays


def test_a_lumen_inside_an_earlier_tube_is_lost_too():
    gate = _gate_with_chamber()
    gate.set_other_tubes([(np.array([[[0.0, 0.0, 0.0], [0.0, 0.0, 12.0]]]), np.full((1, 2), 3.0))])
    x = np.zeros((1, 6, 3))
    x[0, :, 2] = np.arange(6) * 2.0
    x[0, :, 0] = 2.0  # radius 2 about x = 2: the lumen from 0 to 4; the other tube reaches x = 3
    r, w = np.full((1, 6), 2.0), np.full((1, 6), 0.5)
    ev = gate.evaluate(x, r, w)
    assert 0.2 < ev["lost_lumen_fraction"]["fraction"] < 0.8
    gate.set_other_tubes([])
    assert gate.evaluate(x, r, w)["lost_lumen_fraction"]["fraction"] == 0.0


def test_the_pinch_is_judged_over_the_nodes_it_is_asked_for_and_no_more_than_there_are():
    gate = _gate_with_chamber()
    x = np.zeros((1, 6, 3))
    x[0, :, 2] = np.arange(6) * 2.0
    x[0, :, 0] = 20.0
    r, w = np.full((1, 6), 2.0), np.full((1, 6), 1.0)
    assert gate.evaluate(x, r, w, pinch_nodes=99)["lost_lumen_fraction"]["fraction"] > 0.4
    assert gate.evaluate(x, r, w, pinch_nodes=3)["lost_lumen_fraction"]["node"] < 3


def test_a_collapsed_triangle_is_measured_by_its_edges_not_by_its_first_corner():
    line = np.array([[[0, 0, 0], [1, 0, 0], [2, 0, 0.0]]])  # three collinear corners
    pts = np.array([[0.5, 1, 0], [3, 0, 0], [-1, 0, 0], [1.5, 0, 2]])
    np.testing.assert_allclose(vs.distance_to_mesh(pts, line), [1, 1, 1, 2], atol=1e-12)
    point = np.zeros((1, 3, 3))
    where = np.array([[1, 0, 0.0], [0, 2, 0]])
    np.testing.assert_allclose(vs.distance_to_mesh(where, point), [1, 2])
    face = np.array([[[0, 0, 0], [1, 0, 0], [0, 1, 0.0]]])  # a proper face is still a face
    np.testing.assert_allclose(vs.distance_to_mesh(np.array([[0.2, 0.2, 3.0]]), face), [3.0])
