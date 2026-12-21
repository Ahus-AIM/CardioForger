"""Vessel tubes: minimum-bending curves, scans, clearances, storage and joins."""

import numpy as np
import pytest
import torch
from vessel_graph_support import GraphBuilder

from cardioforger.anatomy import vessel_curves as vc
from cardioforger.anatomy import vessel_tubes as vt
from cardioforger.anatomy import vessel_tubes_build as vb
from cardioforger.anatomy import vessel_tubes_clear as cl
from cardioforger.anatomy import vessel_tubes_heart as vh
from cardioforger.anatomy import vessel_tubes_length as ln
from cardioforger.anatomy import vessel_tubes_scan as scan

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
DEVICE = "cuda:0"


def straight_chain(length=120.0, r=8.0, wall=1.0, system="pulmonary_vein"):
    pts = np.stack([np.zeros(61), np.zeros(61), np.linspace(0, length, 61)], 1)
    return vt.make_chain("v", system, pts, r, wall)


def arc_chain(radius=60.0, sweep_deg=70.0, r=8.0, step_deg=0.5):
    """A circular arc in the xz plane starting at the origin along +z, curving towards +x."""
    a = np.radians(np.arange(0.0, sweep_deg + 1e-9, step_deg))
    pts = np.stack([radius * (1 - np.cos(a)), np.zeros_like(a), radius * np.sin(a)], 1)
    return vt.make_chain("v", "aorta", pts, r, 2.0)


def end_at(point, direction, r=8.0, frames=1, transition=20.0, wall=0.0):
    c = np.broadcast_to(np.asarray(point, float), (frames, 3))
    d = np.broadcast_to(np.asarray(direction, float), (frames, 3))
    return vt.HeartEnd(c, d, np.full(frames, r), np.full(frames, wall), transition)


def deg_dir(deg):
    a = np.radians(deg)
    return np.array([np.sin(a), 0.0, np.cos(a)])


def curve(chain, end, s_start, s_hand, l_ref=None):
    p1, t1 = chain.at("position_mm", s_hand), chain.at("tangent", s_hand)
    if l_ref is None:
        leg = np.linalg.norm(end.centre_mm[0] - chain.at("position_mm", s_start))
        l_ref = leg + s_hand - s_start
    a0, a1 = vt.solve_frames(end.centre_mm, end.direction, p1, t1, l_ref)
    x, length, u = vt.curve_nodes(end.centre_mm, end.direction, a0, p1, t1, a1, 41)
    return x, length, u, (a0, a1, p1, t1)


# ------------------------------------------------------------------ the curve
def test_a_patient_arc_that_already_meets_the_heart_end_comes_out_unchanged():
    chain = arc_chain(60.0, 110.0)  # long enough that the smoothing is not at the ends
    s0, s1 = 30.0, 80.0
    end = end_at(chain.at("position_mm", s0), chain.at("tangent", s0))
    x, length, _, _ = curve(chain, end, s0, s1)
    fine = chain.at("position_mm", np.linspace(s0, s1, 2001))  # the patient's own centerline
    off = np.linalg.norm(x[0][:, None] - fine[None], axis=-1).min(1)
    # a cubic is not a circle: the least-bending cubic of the arc's own length and ends leaves it
    # by 0.15 mm (0.25 % of the radius of curvature, 2 % of the lumen radius); a line is exact
    assert off.max() < 0.2
    assert length[0] == pytest.approx(s1 - s0, rel=2e-3)


def test_a_straight_patient_vessel_gives_a_straight_tube():
    chain = straight_chain()
    end = end_at([0.0, 0.0, 10.0], [0.0, 0.0, 1.0])
    x, length, _, _ = curve(chain, end, 10.0, 60.0)
    assert np.abs(x[0, :, :2]).max() < 1e-6 and length[0] == pytest.approx(50.0, rel=1e-6)


def test_a_rotated_heart_end_gives_a_smooth_curve_with_the_turn_spread_over_the_length():
    chain = straight_chain()
    end = end_at([0.0, 0.0, 0.0], deg_dir(40.0))
    x, length, u, (a0, a1, p1, t1) = curve(chain, end, 0.0, 70.0)
    assert np.allclose(x[0, 0], 0.0) and np.allclose(x[0, -1], p1, atol=1e-9)  # both ends are met
    seg = np.diff(x[0], axis=0)
    seg /= np.linalg.norm(seg, axis=1, keepdims=True)
    assert seg[0] @ deg_dir(40.0) > 0.995 and seg[-1] @ t1 > 0.995  # directions continue
    kappa = vt.curvature_along(end.centre_mm, end.direction, a0, p1, t1, a1, u)[0]
    turn = np.degrees(np.arccos(np.clip(end.direction[0] @ t1, -1, 1)))
    assert kappa.max() < 6.0 * np.radians(turn) / length[0]  # the turn is spread, not at one end
    assert 1.0 / kappa.max() > 2.0 * 8.0  # radius of curvature over lumen radius, with room


def test_a_moving_heart_end_moves_the_curve_smoothly():
    chain = straight_chain()
    f = 21
    phase = np.linspace(0.0, 2 * np.pi, f)
    centre = np.stack([4.0 * np.sin(phase), np.zeros(f), 2.0 * (1 - np.cos(phase))], 1)
    ang = np.radians(10.0 * np.sin(phase))
    direction = np.stack([np.sin(ang), np.zeros(f), np.cos(ang)], 1)
    p1, t1 = chain.at("position_mm", 70.0), chain.at("tangent", 70.0)
    a0, a1 = vt.solve_frames(centre, direction, p1, t1, 72.0)
    x, length, _ = vt.curve_nodes(centre, direction, a0, p1, t1, a1, 31)
    mid = x[:, 15]
    assert np.abs(np.diff(mid, 2, axis=0)).max() < 0.8  # a smooth sinusoid of 4 mm, no jumps
    assert np.abs(np.diff(length) / length[0]).max() < 0.02
    assert np.allclose(x[:, -1], p1)  # the hand-over does not move


def test_the_scan_is_deterministic_and_does_not_depend_on_the_batch():
    p0 = np.zeros((3, 3))
    t0 = np.array([deg_dir(30.0), deg_dir(-20.0), deg_dir(5.0)])
    p1 = np.tile([0.0, 0.0, 50.0], (3, 1))
    t1 = np.tile([0.0, 0.0, 1.0], (3, 1))
    r0, r1, tr = np.full(3, 6.0), np.full(3, 4.0), np.full(3, 20.0)
    a = scan.solve_rest_batch(p0, t0, p1, t1, r0, r1, tr, "cpu")
    b = scan.solve_rest_batch(p0, t0, p1, t1, r0, r1, tr, "cpu")
    c = scan.solve_rest_batch(p0[1:2], t0[1:2], p1[1:2], t1[1:2], r0[1:2], r1[1:2], tr[1:2], "cpu")
    for k in ("a0", "a1", "ratio"):
        assert np.array_equal(a[k], b[k])
    assert a["a0"][1] == pytest.approx(c["a0"][0], rel=1e-9)


def test_the_curvature_jump_at_the_handover_is_reported():
    chain = arc_chain(60.0, 110.0)
    end = end_at(
        [*chain.at("position_mm", 20.0)[:2], chain.at("position_mm", 20.0)[2] - 2.0], deg_dir(8.0)
    )
    cand = vb.make_candidate("v", chain, end, 20.0, 60.0, "cpu")
    vb.candidate_figures(cand, chain, end, "cpu")
    fig = cand.figures
    assert fig["turn_at_handover_deg"] == 0.0
    assert fig["curvature_jump_handover_per_mm"] == pytest.approx(
        abs(fig["curvature_tube_at_handover_per_mm"] - fig["curvature_patient_at_handover_per_mm"])
    )
    assert fig["curvature_patient_at_handover_per_mm"] == pytest.approx(1 / 60.0, rel=0.1)


def test_the_curve_module_reproduces_a_rest_arc_with_its_symmetric_minimum():
    r, th = 60.0, np.radians(45.0)
    p0 = torch.tensor([r, 0, 0.0], dtype=torch.float64)
    t0 = torch.tensor([0, 1.0, 0], dtype=torch.float64)
    p1 = torch.tensor([r * np.cos(th), r * np.sin(th), 0.0], dtype=torch.float64)
    t1 = torch.tensor([-np.sin(th), np.cos(th), 0.0], dtype=torch.float64)
    out = vc.solve_magnitudes(p0, t0, p1, t1, torch.tensor(r * th, dtype=torch.float64))
    assert float(out["energy"]) == pytest.approx(th**2 / (r * th), rel=2e-3)  # kappa^2 L of an arc
    assert float(out["length"]) == pytest.approx(r * th, rel=1e-3)
    assert float(out["a0"]) == pytest.approx(float(out["a1"]), rel=0.15)  # the symmetric member


# ------------------------------------------------------------------ the radius profile
def test_the_radius_runs_monotonically_from_the_ostium_to_the_patient_and_the_wall_is_constant():
    arc = np.linspace(0.0, 40.0, 21)
    r = vt.radius_profile(arc, np.array([8.8, 8.8]), 5.0, 20.0)
    assert r.shape == (2, 21) and r[0, 0] == pytest.approx(8.8) and r[0, -1] == pytest.approx(5.0)
    assert (np.diff(r[0]) <= 1e-12).all()  # widest at the ostium, never wider outward
    assert np.allclose(vt.radius_profile(arc, np.array([1.2]), 1.2, 20.0), 1.2)


# ------------------------------------------------------------------ the heart end of a vein
def sphere_surface(frames=2):
    from scipy.spatial import ConvexHull

    rng = np.random.default_rng(0)
    p = rng.normal(size=(400, 3))
    p /= np.linalg.norm(p, axis=1, keepdims=True)
    tri = ConvexHull(p).simplices
    scale = np.linspace(1.0, 0.9, frames)
    pos = np.stack([20.0 * s * p for s in scale])
    outer = np.stack([26.0 * s * p for s in scale])
    return vh.AtrialSurface.build(tri, pos, outer, np.zeros((frames, 3))), p


def test_a_vein_enters_inside_a_cone_around_the_wall_normal_and_rides_with_the_wall():
    surf, p = sphere_surface()
    v = int(np.argmax(p[:, 2]))
    frames = vh.entry_frames(surf, [v], [1.0, 0.0, 0.0])
    table = vh.cone_table()
    assert table[0].tolist() == [0.0, 0.0]
    assert table[:, 0].max() == pytest.approx(np.radians(vh.WIDE_CONE_DEG))
    d = np.stack([vh.frame_direction(frames, a, b)[:, 0] for a, b in table], 1)  # [F,D,3]
    n = -surf.normal_in[:, v]
    ang = np.degrees(np.arccos(np.clip((d * n[:, None]).sum(-1), -1, 1)))
    assert ang.max() == pytest.approx(vh.WIDE_CONE_DEG, abs=1e-6)  # inside the cone, to its edge
    assert np.allclose(np.linalg.norm(d, axis=-1), 1.0)
    a1 = np.degrees(np.arccos(np.clip((d[1] * n[1]).sum(-1), -1, 1)))
    assert np.allclose(ang[0], a1, atol=1e-6)  # the same polar angle in the next frame: no jump
    end = vh.entry_end(surf, v, d[:, 0], 5.0, 0.8)
    assert end.kind == "entry" and end.radius_mm[0] == pytest.approx(5.0)
    assert np.allclose(end.centre_mm[0], surf.position_mm[0, v])


def test_the_cone_is_45_degrees_and_60_only_where_the_oval_mouth_lies_on_free_wall():
    assert vh.CONE_DEG == 45.0 and vh.WIDE_CONE_DEG == 60.0
    n = 61
    x = np.linspace(-60.0, 60.0, n)
    pos = np.stack([x, np.zeros(n), np.zeros(n)], 1)
    surf = vh.AtrialSurface(
        np.arange(n), np.zeros((0, 3), int), np.stack([pos, pos]),
        np.tile([0.0, 0.0, 1.0], (2, n, 1)), np.full((2, n), 2.0),
    )  # fmt: skip
    other = np.zeros((2, 3, 3))
    other[:, :, 0] = -45.0
    far = other + 500.0
    cavities = {"LV": far, "RV": far, "RA": other, "LA": far}
    keep, polar, _ = vb.entry_vertices("pv_rs", surf, np.arange(n), 6.0, cavities)
    # the oval mouth at 60 degrees has a semi-major axis of 12 mm: 18 mm of free wall are needed
    # to the other cavity at 60 degrees, 12 mm at 45 degrees
    assert np.allclose(polar[x[keep] >= -45.0 + 18.0], np.radians(60.0))
    near = (x[keep] >= -45.0 + 12.0) & (x[keep] < -45.0 + 18.0)
    assert near.any() and np.allclose(polar[near], np.radians(45.0))


def test_a_mouth_disc_is_never_placed_across_the_septum_or_on_a_ridge():
    # a flat atrial wall z = 0 over x in [-30, 30]; the other atrium's cavity (the septum behind)
    # is a point cloud at x = -14: a mouth of radius 6 needs 6 + 6 mm to it
    n = 31
    x = np.linspace(-30.0, 30.0, n)
    pos = np.stack([x, np.zeros(n), np.zeros(n)], 1)
    surf = vh.AtrialSurface(
        np.arange(n), np.zeros((0, 3), int), np.stack([pos, pos]),
        np.tile([0.0, 0.0, 1.0], (2, n, 1)), np.full((2, n), 2.0),
    )  # fmt: skip
    other = np.zeros((2, 3, 3))
    other[:, :, 0] = -14.0
    far = other + 500.0
    cavities = {"LV": far, "RV": far, "RA": other, "LA": far}
    keep, _, relaxed = vb.entry_vertices("pv_rs", surf, np.arange(n), 6.0, cavities)
    assert not relaxed and len(keep) > 10
    assert (np.abs(x[keep] + 14.0) >= 12.0 - 1e-9).all()  # 12 mm (6 + 6) from the other cavity
    assert not ((x[keep] > -26.0) & (x[keep] < -2.0)).any()  # no mouth across the septum
    nrm = surf.normal_in.copy()
    nrm[:, 20] = [np.sin(np.radians(70.0)), 0.0, np.cos(np.radians(70.0))]
    ridge = vh.AtrialSurface(surf.node_ids, surf.triangles, surf.position_mm, nrm, surf.wall_mm)
    flat = vb.flatness_deg(np.array([10, 20, 29]), ridge, 6.0)
    assert flat[1] > 60.0 and flat[0] < 1e-6 and flat[2] < 1e-6


def vein_scan(shortlist=4):
    chain = straight_chain(100.0, r=6.0)
    xs = np.linspace(-6.0, 6.0, 7)  # entry points on a wall 25 mm below the vein's start
    verts = np.arange(len(xs))
    pos0 = np.stack([xs + 12.0, np.zeros_like(xs), np.full_like(xs, -25.0)], 1)
    frames = np.zeros((1, len(xs), 3, 3))
    frames[:, :, 0] = [0.0, 0.0, 1.0]
    frames[:, :, 1] = [1.0, 0.0, 0.0]
    frames[:, :, 2] = [0.0, 1.0, 0.0]
    stations = np.arange(6.0, 90.0, 2.0)
    polar = np.full(len(xs), np.radians(vh.CONE_DEG))
    return scan.vein_options(chain, stations, 8.0, verts, frames, pos0, np.full(len(xs), 18.0),
                             polar, "cpu", shortlist=shortlist)  # fmt: skip


def test_vein_options_scan_every_vertex_station_and_direction_in_a_fixed_order():
    a, b = vein_scan(), vein_scan()
    key = lambda o: (o["vertex"], o["station"], o["polar"], o["azimuth"], o["turning"])  # noqa: E731
    assert a and [key(o) for o in a] == [key(o) for o in b]  # two runs, identical
    order = [(not o["valid"], np.floor(o["station"] / scan.STATION_BUCKET_MM), o["turning"])
             for o in a]  # fmt: skip
    assert order == sorted(order)  # the order of the length rule
    assert all(o["polar"] <= np.radians(vh.CONE_DEG) + 1e-12 for o in a)  # the cone of the vertex
    assert {o["vertex"] for o in a} <= set(range(7))  # every option is an entry candidate
    assert a[0]["valid"] and a[0]["ratio_rest"] >= ln.BEND_LIMIT


def test_the_old_search_over_neighbours_is_gone():
    assert not hasattr(vb, "choose_veins") and not hasattr(vb, "DFS_NODE_LIMIT")
    assert not hasattr(vb, "repair_all") and not hasattr(scan, "curve_violation_airway")


# ------------------------------------------------------------------ clearances and the fallback
def sphere_fields(spheres, kind="heart"):
    far = lambda p: np.full(len(p), 1e3)  # noqa: E731

    def sdf(p):
        d = np.full(len(p), 1e3)
        for c, r in spheres:
            d = np.minimum(d, np.linalg.norm(p - np.asarray(c), axis=1) - r)
        return d

    return cl.Fields(
        sdf if kind == "heart" else far, sdf if kind == "rigid" else far, far,
        np.zeros((0, 3)), np.zeros(0), np.array([]), np.zeros(0, int),
    )  # fmt: skip


def port_of(chain):
    return type("P", (), {"main": chain})


def test_the_swept_heart_is_met_by_the_displaced_control_point_of_least_size():
    chain = straight_chain(100.0, r=6.0)
    end = end_at([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], r=6.0)
    cand = vb.make_candidate("pv_rs", chain, end, 0.0, 60.0, "cpu", vein=True)
    vb.candidate_figures(cand, chain, end, "cpu")
    fields = sphere_fields([([9.0, 0.0, 30.0], 5.0)])  # heart 9 mm beside the tube: gap -2 mm
    assert vb.hard_violation(cand, end, fields)["heart"] > 1.5
    rep = vb.yield_all({"pv_rs": (cand, end)}, {"pv_rs": port_of(chain)}, fields, "cpu")["pv_rs"]
    assert not vb.hard_violation(cand, end, fields).get("heart")
    assert rep["bump_for"] == ["heart"] and 1.5 <= rep["bump_mm"] <= 4.0  # the least displacement
    assert np.allclose(cand.x[0, 0], 0.0) and np.allclose(
        cand.x[0, -1], chain.at("position_mm", 60.0)
    )
    start = cand.x[0, 1] - cand.x[0, 0]
    assert start @ [0.0, 0.0, 1.0] / np.linalg.norm(start) > 0.998  # the end direction is kept


def two_tubes(offset_mm):
    """An aortic tube and a caval tube side by side, ``offset_mm`` between their centerlines."""
    a_chain = straight_chain(100.0, r=6.0, wall=1.5, system="aorta")
    z = np.linspace(0, 120, 61)
    s_chain = vt.make_chain("svc", "svc", np.stack([np.full(61, offset_mm), 0 * z, z], 1), 5.0, 0.5)
    a_end = end_at([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], r=6.0, wall=1.5)
    s_end = end_at([offset_mm, 0.0, 0.0], deg_dir(-25.0), r=5.0)  # leans towards the aorta
    a = vb.make_candidate("aortic", a_chain, a_end, 0.0, 60.0, "cpu")
    s = vb.make_candidate("svc", s_chain, s_end, 0.0, 60.0, "cpu", vein=True)
    for c, ch, e in ((a, a_chain, a_end), (s, s_chain, s_end)):
        vb.candidate_figures(c, ch, e, "cpu")
    return {"aortic": (a, a_end), "svc": (s, s_end)}, {"aortic": port_of(a_chain),
                                                        "svc": port_of(s_chain)}  # fmt: skip


def test_a_tube_of_lower_precedence_yields_and_the_one_before_it_does_not_move():
    chosen, ports = two_tubes(13.0)  # outer radii 7.5 and 5: the S-shaped caval tube leans in
    before = chosen["aortic"][0].x.copy()
    fields = sphere_fields([])
    rep = vb.yield_all(chosen, ports, fields, "cpu")
    a, s = chosen["aortic"][0], chosen["svc"][0]
    assert np.array_equal(a.x, before) and rep["aortic"]["offset_mm"] == 0.0  # the aorta is first
    assert rep["svc"]["offset_for"] == ["aortic"] and rep["svc"]["offset_mm"] > 0.0
    outer_a, outer_s = a.radius + vb.clear_wall(a), s.radius + vb.clear_wall(s)
    gap = vt.pair_gap(a.x, outer_a, s.x, outer_s).min() + rep["svc"]["lumen_reduction_mm"]
    assert gap >= cl.CLEARANCE_MM - cl.RESIDUAL_TOLERANCE_MM - 1e-6
    # an offset that is also asked of the end by the same tubes in the other order would move the
    # aorta only if it came second: the same call twice gives the same tubes
    chosen2, ports2 = two_tubes(13.0)
    vb.yield_all(chosen2, ports2, fields, "cpu")
    assert np.array_equal(chosen2["svc"][0].x, s.x)  # no state: two runs, identical


def test_the_venous_lumen_yields_locally_and_stays_open():
    radius = np.full((3, 31), 8.0)
    arc = np.linspace(0.0, 60.0, 31)
    new, cut = cl.yield_lumen(radius, arc, 30.0, 1.5)
    assert cut == pytest.approx(1.5) and new[:, 15].min() == pytest.approx(6.5)
    assert new[:, 0].min() == pytest.approx(8.0)  # away from the contact nothing changes
    new, _ = cl.yield_lumen(radius, arc, 30.0, 6.0)
    assert new.min() >= cl.MIN_LUMEN_FRACTION * 8.0 - 1e-9  # the lumen stays open


def test_the_aorta_and_the_pulmonary_trunk_touch_wall_to_wall_and_other_systems_keep_a_millimetre():
    assert cl.required_gap("aorta", "pulmonary_artery") == 0.0
    assert cl.required_gap("aorta", "svc") == cl.CLEARANCE_MM
    assert cl.required_gap("pulmonary_vein", "pulmonary_vein") == 0.0
    xa = np.stack([np.zeros(10), np.zeros(10), np.arange(10.0)], 1)[None]
    g = vt.pair_gap(
        xa, np.full((1, 10), 3.0), xa + np.array([8.0, 0.0, 0.0]), np.full((1, 10), 3.0)
    )
    assert g[0] == pytest.approx(2.0)


# ------------------------------------------------------------------ storage and joins
@cuda
def test_section_radii_measure_the_body_where_the_graph_radius_is_too_small():
    from cardioforger.anatomy.vessel_body import BodySet, VesselBody
    from cardioforger.anatomy.vessel_tubes_sections import section_radii

    x = np.arange(-20, 21.0)
    X, Y, _ = np.meshgrid(x, x, np.arange(60.0), indexing="ij")
    body = VesselBody("pulmonary_vein", ("v",), (np.hypot(X, Y) - 6.0).astype(np.float16),
                      (-20.0, -20.0, 0.0), 1.0)  # fmt: skip
    b = GraphBuilder()
    b.add("v", "pulmonary_vein", np.stack([np.zeros(30), np.zeros(30), 10.0 + np.arange(30)], 1),
          1.5, 0.5)  # fmt: skip
    got = section_radii(b.build(), BodySet({"pulmonary_vein": body}), DEVICE)
    assert np.nanmedian(got) == pytest.approx(6.0, abs=0.35)  # the graph says 1.5


def _toy_tubes(frames=3, nodes=6):
    t = np.arange(frames)[:, None, None] * np.array([1.0, 0.0, 0.0])
    z = np.arange(nodes, dtype=float)[None, :, None] * 4.0 * np.array([0.0, 0.0, 1.0])
    from cardioforger.anatomy.vessel_tubes_scene import TubeSet

    return TubeSet(
        names=("aortic",), position_mm=t + z, radius_mm=np.full((frames, nodes), 5.0),
        wall_mm=np.full((frames, nodes), 1.0), parent=np.arange(-1, nodes - 1, dtype=np.int32),
        vessel=np.zeros(nodes, np.int16), vessel_names=("aortic:a",), vessel_system=("aorta",),
        vessel_parent=(None,), replaced=np.zeros(4, bool), entry_centre_mm=np.zeros((frames, 0, 3)),
        entry_axis=np.zeros((frames, 0, 3)), entry_radius_mm=np.zeros((frames, 0)),
        entry_wall_mm=np.zeros(0), trim=None, aortic_segment=None,
        probe_m=np.arange(frames, dtype=float)[:, None, None] * np.ones((frames, 4, 3)) * 0.001,
        probe_nodes=np.arange(4), times_s=0.204 + 0.04 * np.arange(frames), record={},
    )  # fmt: skip


def test_a_tube_set_is_stored_exactly_and_finds_the_frame_between_two_solved_frames():
    from cardioforger.anatomy.vessel_tubes_scene import TubeSet

    tubes = _toy_tubes()
    back = TubeSet.from_arrays(tubes.structure(), tubes.to_arrays("p/tubes"), "p/tubes")
    assert np.array_equal(back.position_mm, tubes.position_mm)
    assert back.vessel_names == tubes.vessel_names and back.record == {}
    probe = np.zeros((10, 3))  # the scene frame's node positions: a quarter past frame 1
    probe[:4] = tubes.probe_m[1] + 0.25 * (tubes.probe_m[2] - tubes.probe_m[1])
    f0, f1, w = tubes.weights(probe)
    assert (f0, f1) == (1, 2) and w == pytest.approx(0.25, abs=1e-9)
    assert tubes.frame(f0, f1, w)["position"][0, 0] == pytest.approx(1.25)


@cuda
def test_the_joins_remove_the_replaced_body_and_unite_the_tube():
    from cardioforger.anatomy.vessel_graph import SYSTEMS
    from cardioforger.anatomy.vessel_tubes_scene import TubeJoins

    tubes = _toy_tubes()
    tubes.replaced = np.array([True, True, False, False])
    ct = GraphBuilder()  # four nodes of the aorta along z: the first two are replaced
    ct.add(
        "a", "aorta", np.stack([np.zeros(4), np.zeros(4), 30.0 + 6.0 * np.arange(4)], 1), 5.0, 1.0
    )
    joins = TubeJoins(tubes, (0, 0, 0.0), ct.build(), DEVICE, 8.0)
    s = SYSTEMS.index("aorta")
    x = torch.tensor([[0.0, 0.0, 10.0], [0.0, 0.0, 30.0], [0.0, 0.0, 50.0]], device=DEVICE)
    old = torch.full((3, len(SYSTEMS)), 8.0, device=DEVICE)
    old[:, s] = -3.0  # an old lumen everywhere
    dist, _ = joins.apply(x, x, old.clone(), torch.zeros_like(old), 8.0)
    assert dist[0, s] < 0  # inside the tube (z 0..20, radius 5)
    assert dist[1, s] >= 8.0 - 1e-3  # old body of a replaced node, beyond the tube: gone
    assert dist[2, s] < 0  # old body of a node that stays


def test_a_body_piece_that_no_tube_reaches_is_an_orphan():
    from cardioforger.anatomy.vessel_body import BodySet, VesselBody
    from cardioforger.anatomy.vessel_tubes_orphans import orphan_voxels

    b = GraphBuilder()
    b.add(
        "main",
        "pulmonary_vein",
        np.stack([np.zeros(30), np.zeros(30), np.arange(30.0)], 1),
        3.0,
        0.5,
    )
    g = b.build()
    sdf = np.full((15, 15, 60), 5.0, np.float16)
    sdf[5:10, 5:10, :28] = -1.0  # a tube-shaped lumen of the vessel
    sdf[5:10, 5:10, 40:50] = -1.0  # and a piece that nothing joins
    body = VesselBody("pulmonary_vein", ("main",), sdf, (-7.0, -7.0, 0.0), 1.0)
    replaced = np.zeros(g.n_nodes, bool)
    replaced[:10] = True
    out = orphan_voxels(g, BodySet({"pulmonary_vein": body}), replaced, {"main"})
    shape, flat = out["pulmonary_vein"][2:4]
    i = np.unravel_index(flat, shape)
    assert (i[2] >= 36).all() and (i[2] <= 53).all() and len(flat) > 0  # only the loose piece


def test_a_shortened_artery_drops_the_native_root_beyond_its_collar_only_where_it_is_the_nearer():
    from cardioforger.anatomy.vessel_tubes_scene import TubeJoins

    own = torch.tensor([0.0, 0, 0, 0, 0, 1, 10.0])  # collar at the origin, axis +z, cut radius 10
    other = (torch.tensor([30.0, 0, -20]), torch.tensor([30.0, 0, 70]))
    x = torch.tensor(
        [[0.0, 0, 5], [0, 0, -5], [8, 0, 20], [28, 0, 20], [0, 0, 90]], dtype=torch.float32
    )
    assert TubeJoins._beyond(x, own, other).tolist() == [True, False, True, False, False]


def test_the_audit_cap_of_a_tube_is_its_own_mouth_plane():
    tubes = _toy_tubes()
    centre, axis, radius = tubes.mouths(tubes.frame(0, 0, 0.0))["aortic"]
    assert np.allclose(centre, [0, 0, 0]) and np.allclose(axis, [0, 0, 1]) and radius == 5.0


def test_a_pulmonary_vein_gives_way_within_a_voxel_of_another_systems_lumen():
    from cardioforger.anatomy.vessel_graph import LUMEN_CODE, SYSTEMS
    from cardioforger.anatomy.vessel_sdf import LUMEN_GAP_MM, classify

    s = len(SYSTEMS)
    pv, svc, ao = (SYSTEMS.index(n) for n in ("pulmonary_vein", "svc", "aorta"))
    d = torch.full((4, s), 20.0)
    d[:, pv] = -1.0  # in the vein's lumen everywhere
    d[1, svc] = 0.3  # 0.3 mm outside the caval lumen: the vein gives way
    d[2, svc] = LUMEN_GAP_MM + 0.2  # clear of it: the vein stays
    d[3, ao] = -2.0  # inside the aortic lumen: the aorta
    code, system = classify(d, torch.zeros_like(d))
    assert code.tolist()[0] == int(LUMEN_CODE[pv]) and system.tolist()[0] == pv
    assert code.tolist()[1] == 0 and system.tolist()[1] == -1
    assert system.tolist()[2] == pv
    assert system.tolist()[3] == ao


def test_a_vein_branch_inside_or_beside_a_tube_of_another_system_is_removed():
    import torch

    from cardioforger.anatomy import vessel_tubes_scene as scene
    from cardioforger.anatomy.vessel_graph import SYSTEMS

    joins = object.__new__(scene.TubeJoins)
    pv, svc = SYSTEMS.index("pulmonary_vein"), SYSTEMS.index("svc")
    joins.systems = sorted({pv, svc})
    n_sys = len(SYSTEMS)
    reach = 5.0
    dist = torch.full((4, n_sys), reach)
    wall = torch.zeros(4, n_sys)
    dist[:, pv] = torch.tensor([-0.3, -0.3, 2.0, -0.3])  # old vein lumen at three of four points
    tube = torch.full((3, n_sys), reach)
    tube[0, svc], tube[1, svc], tube[2, svc] = -1.0, 0.8, 3.0  # inside, 0.8 mm beside, clear
    near = torch.tensor([0, 1, 3])
    r = type("R", (), {"distance": tube})()
    joins._clear_crossing_branches(near, r, dist, wall, reach)
    assert dist[0, pv] == reach and dist[1, pv] == reach  # removed
    assert dist[3, pv] == -0.3  # clear of the tube: stays
    assert dist[2, pv] == 2.0  # not in the near set


def test_native_root_wall_inside_an_artery_tube_is_carved_lumen_codes_only_in_the_lumen():
    import torch

    from cardioforger.anatomy import vessel_tubes_scene as scene

    joins = object.__new__(scene.TubeJoins)
    joins._box = (np.full(3, -1e3), np.full(3, 1e3))
    joins._vein_lumen = lambda x: torch.zeros(len(x), dtype=torch.bool)
    joins._trim_mask = lambda x: torch.zeros(len(x), dtype=torch.bool)
    lumen = torch.tensor([True, False, False, False])
    shell = torch.tensor([True, True, False, True])
    joins._artery_cover = lambda x: (lumen[: len(x)], shell[: len(x)])
    codes = torch.tensor([scene.ROOT_CODES[1], scene.ROOT_WALL_CODE, scene.ROOT_WALL_CODE,
                          scene.ROOT_CODES[1]])  # fmt: skip
    out, carved = joins.carve(torch.zeros(4, 3), codes)
    assert carved.tolist() == [True, True, False, False]  # lumen code outside the lumen stays
    assert out.tolist() == [0, 0, scene.ROOT_WALL_CODE, scene.ROOT_CODES[1]]


def test_vein_wall_is_continuous_from_the_atrial_wall_to_the_hand_over_and_runs_out_beyond_it():
    arc = np.linspace(0.0, 40.0, 81)
    w = vt.vein_wall_profile(arc, 2.4, "svc", 40.0)
    assert w[0] == pytest.approx(2.4 + vt.FLARE_MM)  # the atrial wall and its flare at the mouth
    assert (np.diff(w) <= 1e-9).all()  # never thickens outward
    assert w[-1] == pytest.approx(vt.VEIN_WALL_MM)  # no gap up to the hand-over
    assert (w >= vt.VEIN_WALL_MM - 1e-9).all()
    muscle = w > vt.MUSCLE_ABOVE_MM
    assert 6.0 < arc[muscle].max() <= vt.SLEEVE_MM["svc"]  # the sleeve ends inside its length
    short = vt.vein_wall_profile(arc[arc <= 10.0], 2.4, "pulmonary_vein", 10.0)
    assert short[-1] == pytest.approx(vt.VEIN_WALL_MM)
    assert short[0] == pytest.approx(2.4 + vt.FLARE_MM)
    ext = vt.extension_wall(vt.VEIN_WALL_MM, vt.EXTENSION_NODES)
    assert (np.diff(ext) < 0).all() and 0.0 < ext[-1] < ext[0] < vt.VEIN_WALL_MM


def test_classify_draws_a_vein_wall_thicker_than_a_vein_as_atrial_muscle():
    import torch

    from cardioforger.anatomy import vessel_sdf
    from cardioforger.anatomy.vessel_graph import SYSTEMS, WALL_CODE

    n = len(SYSTEMS)
    pv = SYSTEMS.index("pulmonary_vein")
    dist = torch.full((3, n), 5.0)
    wall = torch.zeros(3, n)
    dist[:, pv] = torch.tensor([0.3, 0.3, 0.3])
    wall[:, pv] = torch.tensor([2.0, 0.9, 0.2])
    code, system = vessel_sdf.classify(dist, wall)
    assert code[0] == 1033 and code[1] == WALL_CODE[pv] and code[2] == 0  # beyond the thin wall
    assert int(system[0]) == pv


# ------------------------------------------------------------------ the length rule
def test_the_length_rule_gives_a_curvature_within_the_limit_for_a_90_degree_turn():
    # the heart end at the origin leaves along +z; the patient's vessel runs along +x at z = 30
    x = np.linspace(-20.0, 200.0, 221)
    line = np.stack([x, np.zeros_like(x), np.full_like(x, 30.0)], 1)
    chain = vt.make_chain("v", "pulmonary_vein", line, 4.0, 0.5)
    end = end_at([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], r=8.0, transition=20.0)
    stations, rec = scan.artery_stations(end, chain, 10.0, 200.0, ln.BEND_LIMIT, "cpu")
    s_h = float(stations[0])
    assert rec["rule"].startswith("nearest station that meets the limit")
    f = ln.station_figures(*(torch.as_tensor(np.asarray(v), dtype=torch.float64) for v in (
        end.centre_mm, end.direction, chain.at("position_mm", s_h), chain.at("tangent", s_h),
        end.radius_mm, float(chain.at("radius_mm", s_h)))), end.transition_mm)  # fmt: skip
    assert float(f["ratio"].min()) >= ln.BEND_LIMIT - 1e-6  # Rc over r at the limit in every frame
    # the nearest such station: the one before it does not meet the limit
    earlier = stations[0] - scan.STATION_STEP_MM
    r_e = float(chain.at("radius_mm", earlier))
    args = (end.centre_mm, end.direction, chain.at("position_mm", earlier),
            chain.at("tangent", earlier), end.radius_mm, r_e)  # fmt: skip
    g = ln.station_figures(*(torch.as_tensor(np.asarray(v), dtype=torch.float64) for v in args),
                           end.transition_mm)  # fmt: skip
    assert float(g["ratio"].min()) < ln.BEND_LIMIT * ln.LIMIT_MARGIN  # the scan's own margin
    # the length the turn needs: about 2 r theta (r the radius over the bend) plus the offset
    assert float(f["length"][0]) >= 0.8 * 2.0 * 4.0 * np.pi / 2


def test_the_radius_weighted_bending_keeps_the_wide_mouth_straight_and_bends_where_it_is_thin():
    p1 = np.array([40.0, 0.0, 40.0])
    t1 = np.array([1.0, 0.0, 0.0])
    t0 = np.array([0.0, 0.0, 1.0])
    ts = lambda a: torch.as_tensor(np.asarray(a, dtype=float), dtype=torch.float64)  # noqa: E731
    a_w = ln.solve_rest(ts(np.zeros(3)), ts(t0), ts(p1), ts(t1), 30.0,
                        (ts(8.0), ts(3.0), ts(20.0)))  # fmt: skip
    a_p = ln.solve_rest(ts(np.zeros(3)), ts(t0), ts(p1), ts(t1), 30.0)
    u = torch.linspace(0.0, 0.3, 4, dtype=torch.float64)
    k = lambda a: vc.curvature_vector(  # noqa: E731
        ts(np.zeros(3)), ts(t0), a["a0"], ts(p1), ts(t1), a["a1"], u
    ).norm(dim=-1)
    assert float(k(a_w)[0]) < float(k(a_p)[0])  # straighter at the wide mouth than the plain curve


# ------------------------------------------------------------------ branches ride along
def test_a_branch_keeps_its_take_off_on_the_tube_and_its_displacement_decays_without_a_kink():
    s = np.arange(0.0, 41.0, 2.0)
    q = np.stack([s * 0.0, s * 0.8, s * 0.6], 1) + np.array([5.0, 0.0, 0.0])  # branch from q[0]
    root = q[0]
    delta = np.array([[6.0, -3.0, 2.0]])
    turn = vb._frame_rotation(
        np.array([0.0, 0.0, 1.0]), np.array([[np.sin(0.5), 0.0, np.cos(0.5)]])
    )
    length = 25.0
    w = vb._follow_weight(s, length)
    x = vb.ride_along(q, root, w, delta, turn)[0]
    assert np.allclose(x[0], root + delta[0])  # the take-off is the tube's node
    assert np.allclose(x[s >= length], q[s >= length])  # nothing of the displacement beyond
    d1 = np.gradient(x, s, axis=0)
    t_root = d1[0] / np.linalg.norm(d1[0])
    want = turn[0] @ (np.gradient(q, s, axis=0)[0] / np.linalg.norm(np.gradient(q, s, axis=0)[0]))
    assert (
        t_root @ want > 0.995
    )  # it leaves the tube in the patient's direction turned with the tube
    dd = np.diff(x, 2, axis=0)  # smooth: the second differences have no jump
    assert np.abs(np.diff(np.linalg.norm(dd, axis=1))).max() < 0.5


# ------------------------------------------------------------------ the opening across the axis


def far_fields(centres, radii, systems, owners):
    f = sphere_fields([])
    return cl.Fields(
        f.heart, f.rigid, f.airway, np.asarray(centres, float).reshape(-1, 3),
        np.asarray(radii, float), np.asarray(systems), np.asarray(owners, int),
    )  # fmt: skip


def test_a_vein_keeps_clear_of_the_whole_of_a_system_of_higher_precedence():
    chain = straight_chain(100.0, r=4.0)
    end = end_at([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], r=4.0)
    cand = vb.make_candidate("pv_rs", chain, end, 0.0, 60.0, "cpu", vein=True)
    vb.candidate_figures(cand, chain, end, "cpu")
    kw = {"owner": vb.PORTS.index("pv_rs"), "system": "pulmonary_vein"}
    # a patient artery (the pulmonary arterial tree, another port's) across the vein at z = 30
    higher = far_fields([[6.0, 0.0, 30.0]], [7.0], ["pulmonary_artery"], [1])
    assert vb.hard_violation(cand, end, higher, **kw)["far"] > 5.0  # the tube runs through it
    # the same sphere belonging to a system of lower precedence or to the vein's own port yields
    lower = far_fields([[6.0, 0.0, 30.0]], [7.0], ["pulmonary_vein"], [5])
    assert "far" not in vb.hard_violation(cand, end, lower, **kw) or (
        vb.hard_violation(cand, end, lower, **kw)["far"] == 0.0
    )
    own = far_fields([[6.0, 0.0, 30.0]], [7.0], ["pulmonary_artery"], [kw["owner"]])
    assert not vb.hard_violation(cand, end, own, **kw).get("far")
    # the scan sees it too: a curve through the artery has a deficit, one beside it has none
    gap = lambda p: {  # noqa: E731
        "heart": np.full(len(p), 1e3),
        "rigid": np.full(len(p), 1e3),
        "far": higher.far_gap(p, kw["owner"], kw["system"]) - 4.0,
    }
    through = scan.curve_violation(
        np.zeros((1, 3)), np.array([[0.0, 0.0, 1.0]]), np.array([[0.0, 0.0, 60.0]]),
        np.array([[0.0, 0.0, 1.0]]), np.array([20.0]), np.array([20.0]), np.array([60.0]), gap,
        np.array([0.0]),
    )  # fmt: skip
    beside = scan.curve_violation(
        np.zeros((1, 3)), np.array([[0.0, 0.0, 1.0]]), np.array([[-30.0, 0.0, 60.0]]),
        np.array([[0.0, 0.0, 1.0]]), np.array([20.0]), np.array([20.0]), np.array([75.0]), gap,
        np.array([0.0]),
    )  # fmt: skip
    assert through[0] > 4.0 and beside[0] == 0.0
    # no state: the same call twice gives the same figure
    assert vb.hard_violation(cand, end, higher, **kw) == vb.hard_violation(cand, end, higher, **kw)


def test_the_trim_of_a_shortened_artery_never_opens_atrial_wall():
    from cardioforger.anatomy import vessel_tubes_scene as scene

    joins = object.__new__(scene.TubeJoins)
    joins._box = (np.full(3, -1e3), np.full(3, 1e3))
    everywhere = lambda x: torch.ones(len(x), dtype=torch.bool)  # noqa: E731
    nowhere = lambda x: torch.zeros(len(x), dtype=torch.bool)  # noqa: E731
    joins._vein_lumen, joins._trim_mask = nowhere, everywhere
    joins._artery_cover = lambda x: (nowhere(x), nowhere(x))
    x = torch.zeros(5, 3)
    assert not joins.patch_mask(x).any()  # the half-cylinder of the trim reaches the atrium
    assert joins.patch_root_mask(x).all()  # but it opens the native root
    joins._vein_lumen = everywhere
    assert joins.patch_mask(x).all()  # a vein lumen opens atrial wall


@pytest.mark.parametrize("device", ["cpu", pytest.param(DEVICE, marks=cuda)])
def test_the_wall_over_the_opening_of_a_left_out_stub_is_atrial_muscle_in_the_ring_only(device):
    from cardioforger.anatomy import native_exclusion as nx
    from cardioforger.anatomy import stub_cap

    n = 16
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.stack([0.005 * np.cos(th), 0.005 * np.sin(th), np.zeros(n)], 1)  # 5 mm radius
    gx, gy = np.meshgrid(np.arange(-8, 9) * 1e-3, np.arange(-8, 9) * 1e-3, indexing="ij")
    cavity = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, -0.5e-3)], 1)  # the atrium surface
    positions = np.concatenate([ring, cavity])
    tri = np.arange(n, len(positions) - 2)[:, None] + np.arange(3)[None]
    stubs = {
        name: nx.StubSet(name, np.zeros(0, int), np.zeros(0, int), np.arange(n))
        for name in nx.VEIN_PORTS
    }
    caps = stub_cap.StubCaps(
        nx.NativeExclusion(stubs), {"RA": torch.as_tensor(tri), "LA": torch.as_tensor(tri)}, device
    )  # the triangles of the native parts are tensors
    pts = torch.tensor(
        [[0, 0, 1.0e-3], [0, 0, 6.0e-3], [0.004, 0, 1.0e-3], [0.012, 0, 1.0e-3], [0, 0, -4.0e-3]],
        dtype=torch.float64,
    )  # over the opening; too far out; inside the rim; outside the ring; inside the atrium
    code = caps.code(pts, positions)
    assert code[0] in (stub_cap.RIGHT_ATRIUM_CODE, stub_cap.LEFT_ATRIUM_CODE)
    assert code[2] > 0 and code[1] == 0 and code[3] == 0
    frame_positions = torch.as_tensor(positions, device=device)
    assert torch.equal(caps.code(pts.to(device), frame_positions), code)


def test_patient_curvature_figure_is_unknown_when_the_handover_is_at_the_chain_end():
    chain = arc_chain(radius=60.0, sweep_deg=70.0, r=8.0)
    inside = vb.patient_rc_over_r_min(chain, 0.0)
    assert inside == pytest.approx(60.0 / 8.0, rel=0.05)
    # a hand-over within 6 mm of the end of the patient's vessel leaves no station: unknown
    assert vb.patient_rc_over_r_min(chain, chain.arc_mm[-1] - 3.0) is None
    assert vb.patient_rc_over_r_min(chain, chain.arc_mm[-1]) is None


@pytest.mark.parametrize("artery", ["aortic", "pulmonary"])
def test_an_artery_without_a_hand_over_station_is_a_named_refusal(monkeypatch, artery):
    from types import SimpleNamespace

    chain = SimpleNamespace(length_mm=120.0)
    monkeypatch.setattr(
        vb, "artery_end", lambda ring, name: SimpleNamespace(centre_mm=np.zeros((1, 3)))
    )
    monkeypatch.setattr(
        vb, "nearest_station", lambda chain_, point: 118.0
    )  # the ring is near the chain's end
    monkeypatch.setattr(vb, "patient_rcr_min", lambda chain_, start: np.inf)
    monkeypatch.setattr(vb.scan, "artery_stations", lambda *args: (np.zeros(0), {"ratio_min": []}))
    with pytest.raises(vb.NoArteryStation, match=artery) as refusal:
        vb.choose_artery(artery, SimpleNamespace(main=chain), {}, None, "cpu", None)
    numbers = refusal.value.numbers
    assert numbers["window_empty"] is True and numbers["chain_length_mm"] == 120.0
    assert numbers["start_station_mm"] == 118.0 and refusal.value.artery == artery
    assert isinstance(refusal.value, RuntimeError)  # the refusal text of the aorta is unchanged


def test_a_joined_extra_vein_caps_the_hand_over_of_its_host_and_a_cap_below_the_window_is_refused():
    from types import SimpleNamespace

    graph = SimpleNamespace(
        provenance={
            "fallbacks": [
                {"rule": "pv_extra_vein_joined", "host": "pv_rs", "hand_over_cap_mm": 29.5},
                {"rule": "pv_extra_vein_joined", "host": "pv_rs", "hand_over_cap_mm": 33.0},
                {"rule": "pv_extra_vein", "vessel": "pv_l_extra1"},
            ]
        }
    )
    assert vb.join_cap(graph, "pv_rs") == 29.5 and vb.join_cap(graph, "pv_ri") is None
    assert vb.join_cap(SimpleNamespace(), "pv_rs") is None
    assert vb.capped_window("pv_rs", 4.0, 90.0, None) == 90.0
    assert (
        vb.capped_window("pv_rs", 4.0, 90.0, 29.5) == 29.5
        and vb.capped_window("pv_rs", 4.0, 20.0, 29.5) == 20.0
    )
    with pytest.raises(vb.NoVeinStationUnderJoin, match="pv_rs") as refusal:
        vb.capped_window("pv_rs", 4.0, 90.0, 2.0)
    assert refusal.value.cap_mm == 2.0 and isinstance(refusal.value, RuntimeError)


def test_a_native_root_vein_under_a_join_cap_below_its_window_is_refused_by_name(monkeypatch):
    from types import SimpleNamespace

    chain = SimpleNamespace(length_mm=120.0)
    monkeypatch.setattr(
        vb, "root_vein_end", lambda ring, name: SimpleNamespace(centre_mm=np.zeros((1, 3)))
    )
    monkeypatch.setattr(vb, "nearest_station", lambda chain_, point: 20.0)  # the stub's ring
    with pytest.raises(vb.NoVeinStationUnderJoin, match="pv_rs") as refusal:
        vb.choose_root_vein(
            "pv_rs", SimpleNamespace(main=chain), {}, 10.0, None, "cpu", {}, station_cap_mm=18.4
        )
    numbers = refusal.value.numbers
    assert refusal.value.cap_mm == 18.4 and numbers["ring_station_mm"] == 20.0
    assert numbers["window_mm"][0] == 28.0 and numbers["min_free_mm"] == 8.0


def test_entry_frames_stay_finite_when_the_reference_and_the_normal_are_the_x_axis():
    surface = type("S", (), {"normal_in": np.tile(np.array([-1.0, 0.0, 0.0]), (3, 2, 1))})()
    frames = vh.entry_frames(surface, [0, 1], np.array([1.0, 0.0, 0.0]))
    assert np.isfinite(frames).all()
    np.testing.assert_allclose(np.linalg.norm(frames, axis=-1), 1.0)
    np.testing.assert_allclose((frames[:, :, 0] * frames[:, :, 1]).sum(-1), 0.0, atol=1e-12)


def test_a_centreline_shorter_than_two_samples_is_a_named_refusal_not_an_index_error():
    with pytest.raises(ValueError, match="fewer than two samples"):
        vt.make_chain("tiny", "aorta", np.array([[0, 0, 0], [0, 0, 1.0]]), [1.0, 1.0], [1.0, 1.0])


def test_an_empty_entry_patch_is_a_named_refusal():
    with pytest.raises(ValueError, match="entry patch of svc"):
        vb.entry_vertices("svc", None, np.zeros(0, np.int64), 4.0, {})


def _two_vessel_graph(parent_vessel=None, shift=0.0, split=15):
    b = GraphBuilder()
    z = np.arange(30.0)
    line = np.stack([np.zeros(30) + shift, np.zeros(30), z], 1)
    first = b.add("a", "pulmonary_vein", line[:split], 3.0, 0.5)  # which nodes are vessel "a"
    b.add("c", "pulmonary_vein", line[split:], 3.0, 0.5, attach=int(first[-1]))
    b.add("b", "pulmonary_vein", np.stack([np.full(10, 6.0), np.zeros(10), z[:10]], 1), 2.0, 0.5,
          parent_vessel=parent_vessel)  # fmt: skip
    return b.build()


def _body(origin=(-7.0, -7.0, 0.0), spacing=1.0, vessels=("a",)):
    from cardioforger.anatomy.vessel_body import BodySet, VesselBody

    sdf = np.full((15, 15, 60), 5.0, np.float16)
    sdf[5:10, 5:10, :28] = -1.0
    return BodySet({"pulmonary_vein": VesselBody("pulmonary_vein", vessels, sdf, origin, spacing)})


def test_the_section_and_orphan_cache_keys_depend_on_the_whole_graph_and_every_body_frame():
    from cardioforger.anatomy import vessel_tubes_orphans as orph
    from cardioforger.anatomy import vessel_tubes_sections as sec

    base_g, base_b = _two_vessel_graph(), _body()
    replaced, tubes = np.zeros(base_g.n_nodes, bool), {"a"}
    sections = sec.checksum(base_g, base_b)
    orphans = orph.checksum(base_g, base_b, replaced, tubes)
    assert sections == sec.checksum(_two_vessel_graph(), _body())
    assert orphans == orph.checksum(_two_vessel_graph(), _body(), replaced, tubes)
    graphs = [_two_vessel_graph(parent_vessel="a"), _two_vessel_graph(shift=0.5),
              _two_vessel_graph(split=16)]  # fmt: skip
    bodies = [_body(origin=(-6.0, -7.0, 0.0)), _body(spacing=1.5), _body(vessels=("a", "b"))]
    for graph in graphs:  # same positions, radii and body: only the tree or the table differs
        assert sec.checksum(graph, base_b) != sections
        assert orph.checksum(graph, base_b, replaced, tubes) != orphans
    for body in bodies:  # same grid values: only the frame or the vessels differ
        assert sec.checksum(base_g, body) != sections
        assert orph.checksum(base_g, body, replaced, tubes) != orphans
