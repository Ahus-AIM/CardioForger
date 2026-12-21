"""Bore sizing by rule (inscribed radius = vessel outer radius + margin) and its gates, on
synthetic geometry."""

import numpy as np
import pytest
from scipy.spatial import Delaunay

from cardioforger.components.ct_mesh import bores as B


def test_polygon_for_inscribes_the_vessel_with_the_margin():
    prm = B.BoreParameters(margin_mm=0.15)
    n, r_in, R, edge = B.polygon_for(0.92, 2.4, prm)
    assert n == 8 and r_in == pytest.approx(1.07)
    assert R * np.cos(np.pi / n) == pytest.approx(r_in)
    assert edge == pytest.approx(2 * R * np.sin(np.pi / n))
    assert B.polygon_for(4.0, 2.4, prm)[0] == 10  # clamp at sides_max
    assert B.polygon_for(4.0, 2.4, B.BoreParameters(sides=9))[0] == 9


def _line_graph(start, direction, radii, step=0.5):
    p = np.asarray(start) + np.outer(np.arange(len(radii)) * step, direction)
    e = np.c_[np.arange(len(p) - 1), np.arange(1, len(p))]
    return dict(points=p, radius=np.asarray(radii, float), edges=e)


def _bore(c_in, c_out, radius=1.0):
    c_in, c_out = np.asarray(c_in, float), np.asarray(c_out, float)
    a = c_out - c_in
    n = float(np.linalg.norm(a))
    return dict(c_in=c_in, c_out=c_out, axis=a / n, length_mm=n, radius_mm=radius)


def test_vessel_radius_is_the_largest_along_the_bore_length():
    # a vein along z through a bore from z = 0 to 2; radius 3.86 to 4.0 inside, 5.0 beyond
    g = _line_graph([0.05, 0, -1.0], [0, 0, 1], [9.0, 9.0, 3.86, 3.9, 4.0, 3.95, 3.9, 5.0, 5.0])
    far = _line_graph([30, 0, 0], [0, 0, 1], [7.0] * 5)
    v = B.vessel_in_bore(_bore([0, 0, 0], [0, 0, 2], radius=3.9), [far, g])
    assert v["vessel_graph"] == 1 and v["points_in_bore"] == 5
    assert v["vessel_radius_mm"] == 4.0 and v["vessel_radius_min_mm"] == 3.86
    with pytest.raises(B.BoreGateError) as e:
        B.vessel_in_bore(_bore([0, 0, 0], [0, 0, 2]), [far])
    assert e.value.gate == "vessel_match"


def _slab(valve_at_x=None, width=30.0):
    """A slab of atrial wall (label 32) 2 mm thick, `width` mm square, with ventricular tissue
    (label 30) beyond; optionally a strip of valve ring (label 36) at x > valve_at_x."""
    g = np.mgrid[
        -width / 2 - 4 : width / 2 + 4.01 : 1.0, -width / 2 : width / 2 + 0.01 : 1.0, 0:2.01:1.0
    ]
    x = g.reshape(3, -1).T
    cells = Delaunay(x).simplices
    cen = x[cells].mean(1)
    labels = np.where(np.abs(cen[:, 0]) < width / 2, 32, 30)
    if valve_at_x is not None:
        labels[cen[:, 0] > valve_at_x] = 36
    mesh = dict(
        nodes=x * 1e-3, cells=cells, labels=labels, triangles=np.zeros((0, 3), int),
        surface_ids=np.zeros(0, int), closure_copy=np.zeros(0, bool),
    )  # fmt: skip
    near = np.flatnonzero(np.linalg.norm(x[:, :2], axis=1) < 1.5)
    wall = cells[np.isin(cells, near).all(1)][:, :3]
    return mesh, wall


def _plan(R, bore=None, tilt=0.0):
    """Plan of circumradius R; with ``bore``, a vessel of radius R - 0.15 (inscribed = R) along
    the bore axis, tilted by ``tilt`` mm of offset per mm of length."""
    if bore is None:
        return dict(circumradius_mm=R)
    s = np.linspace(0, bore["length_mm"], 5)
    off = np.cross(bore["axis"], [0, 1.0, 0])
    pts = bore["c_in"] + np.outer(s, bore["axis"]) + np.outer(tilt * s, off)
    rad = np.full(5, R - 0.15)
    return dict(circumradius_mm=R, inscribed_radius_mm=R, vessel_points=pts,
                vessel_point_radii=rad, vessel_axis_offset_mm=tilt * s[-1])  # fmt: skip


def _gates(mesh, bores, radii, vessel=False, tilt=0.0, **kw):
    plans = [_plan(r, b if vessel else None, tilt) for r, b in zip(radii, bores, strict=True)]
    return B.gate_plan(mesh, bores, plans, B.BoreParameters(**kw))


def test_host_web_gate_and_span_diagnostic():
    mesh, wall = _slab(width=30.0)  # host wall tissue ends 15 mm from the axis
    b = dict(_bore([0, 0, 0], [0, 0, 2]), wall_faces=wall)
    n = _gates(mesh, [b], [1.2])[0]
    assert n["host_web_mm"] == pytest.approx(13.8, abs=1e-6) and n["shift_mm"] == 0
    assert n["span_fraction"] == pytest.approx(1.2 / 15.0)  # reported, not gated
    assert _gates(mesh, [b], [12.5])[0]["span_fraction"] > 0.8  # passes: web 2.5 mm
    with pytest.raises(B.BoreGateError) as e:
        _gates(mesh, [b], [13.5])
    assert e.value.gate == "host_web" and e.value.numbers["host_web_mm"] < 2.0


def test_displacement_within_the_margin_passes_a_web_gate_and_beyond_it_fails():
    mesh, wall = _slab(width=30.0)
    b = dict(_bore([1, 0, 0], [1, 0, 2]), wall_faces=wall)  # 14 mm to the +x end, 16 to -x
    # web 1.95 mm: a displacement of 0.05 mm away from the border passes, vessel keeps 0.10
    pl = _plan(12.05, b)
    pl["vessel_radius_mm"] = 11.9
    n = B.gate_plan(mesh, [b], [pl], B.BoreParameters())[0]
    assert n["shift_mm"] == pytest.approx(0.051) and n["host_web_mm"] >= 2.0 - 1e-9
    assert n["shift"][0] < 0 and n["vessel_clearance_mm"] == pytest.approx(0.099)
    # web 1.8 mm needs 0.2 mm, more than max_shift 0.10: named failure, nothing shrunk
    with pytest.raises(B.BoreGateError) as e:
        _gates(mesh, [b], [12.2])
    assert e.value.gate == "host_web" and e.value.numbers["shift_mm"] == 0
    # a centered bore cannot gain web by moving (both ends 15 mm away): named failure
    with pytest.raises(B.BoreGateError, match="host_web"):
        _gates(mesh, [dict(_bore([0, 0, 0], [0, 0, 2]), wall_faces=wall)], [13.05])


def test_vessel_fit_radius_condition_and_alignment_diagnostics():
    mesh, wall = _slab(width=30.0)
    b = dict(_bore([0, 0, 0], [0, 0, 2]), wall_faces=wall)
    plan = _plan(1.2, b, tilt=0.06)  # oblique vessel: the build gates its radius only
    plan["vessel_radius_mm"] = 1.05
    n = B.gate_plan(mesh, [b], [plan], B.BoreParameters())[0]
    assert n["vessel_clearance_mm"] == pytest.approx(0.15)
    plan["vessel_radius_mm"] = 1.17
    with pytest.raises(B.BoreGateError) as e:
        B.gate_plan(mesh, [b], [plan], B.BoreParameters())
    assert e.value.gate == "vessel_fit"
    # the seating's alignment check sees the tilt: 0.12 mm offset at the mouth
    assert B.vessel_fit(_plan(1.2, b, tilt=0.06), b["c_in"], b["c_out"]) == pytest.approx(0.03)
    g = _line_graph([0, 0, 0.1], [np.sin(0.3), 0, np.cos(0.3)], [1.0] * 4)
    v = B.vessel_in_bore(_bore([0, 0, 0], [0, 0, 2], radius=1.5), [g])
    assert v["vessel_angle_deg"] == pytest.approx(np.degrees(0.3))


def test_valve_clearance_gate():
    mesh_v, wall_v = _slab(valve_at_x=4.0, width=60.0)  # valve ring 4 mm from the axis
    bv = dict(_bore([0, 0, 0], [0, 0, 2]), wall_faces=wall_v)
    # an adjoining ring also ends the host wall, so the host web fails with it
    with pytest.raises(B.BoreGateError, match="host_web"):
        _gates(mesh_v, [bv], [2.5])
    with pytest.raises(B.BoreGateError) as e:
        _gates(mesh_v, [bv], [2.5], host_web_mm=0.0)
    assert e.value.gate == "valve_clearance" and e.value.numbers["valve_clearance_mm"] < 2.0
    n = _gates(mesh_v, [bv], [1.0])[0]
    assert n["valve_clearance_mm"] == pytest.approx(3.0, abs=1e-6)


def test_neighbour_web_gate():
    mesh, wall = _slab(width=30.0)
    b = dict(_bore([0, 0, 0], [0, 0, 2]), wall_faces=wall)
    b2 = dict(_bore([5, 0, 0], [5, 0, 2]), wall_faces=wall)
    with pytest.raises(B.BoreGateError) as e:
        _gates(mesh, [b, b2], [2.1, 2.1])  # 0.8 mm of wall
    assert e.value.gate == "neighbour_web"
    assert e.value.numbers["neighbour_web_mm"] == pytest.approx(0.8)
    assert _gates(mesh, [b, b2], [1.9, 1.9])[0]["neighbour_web_mm"] == pytest.approx(1.2)


def test_load_graphs_checks_the_hash(tmp_path):
    g = _line_graph([0, 0, 0], [1, 0, 0], [1.0, 1.0])
    p = tmp_path / "g.npz"
    np.savez(p, **g)
    import hashlib

    h = hashlib.sha256(p.read_bytes()).hexdigest()
    assert B.load_graphs([{"path": str(p), "sha256": h}])[0]["radius"].tolist() == [1.0, 1.0]
    with pytest.raises(ValueError, match="hash mismatch"):
        B.load_graphs([{"path": str(p), "sha256": "0" * 64}])


def test_each_bore_takes_the_nearest_vessel_end_and_no_end_is_shared():
    a = _line_graph([0, 0, 1.0], [0, 0, -1], [1.0] * 6)  # end at z = 1 inside bore 0
    b = _line_graph([20, 0, 1.0], [0, 0, -1], [2.0] * 6)
    g = dict(
        points=np.r_[a["points"], b["points"]], radius=np.r_[a["radius"], b["radius"]],
        edges=np.r_[a["edges"], b["edges"] + 6],
    )  # fmt: skip
    b0, b1 = _bore([0, 0, 0], [0, 0, 2]), _bore([20, 0, 0], [20, 0, 2], radius=2.5)
    m = B.match_vessel_ends([b0, b1], [g])
    assert m[0][2] == 0 and m[1][2] == 6 and m[0][3] == pytest.approx(0.0)
    assert B.vessel_in_bore(b1, [g], m[1])["vessel_radius_mm"] == 2.0
    with pytest.raises(B.BoreGateError, match="share"):
        B.match_vessel_ends([b0, _bore([0, 0, 0.5], [0, 0, 2.5])], [g])
    with pytest.raises(B.BoreGateError, match=r"limit 10\.0"):
        B.match_vessel_ends([_bore([50, 0, 0], [50, 0, 2])], [g])


def test_enlarged_polygon_corners_start_on_the_surface_at_their_own_radius():
    # an oblique plane z = 0.5 x: corners at radius 2 meet it at z = +-1, not at the old rim's
    tri = np.array([[[-10, -10, -5], [10, -10, 5], [10, 10, 5]], [[-10, -10, -5], [10, 10, 5],
                    [-10, 10, -5]]], float)  # fmt: skip
    o = np.array([[2.0, 0, 0], [-2.0, 0, 0], [0, 2.0, 0]])
    s = B._axial_hits(o, np.array([0, 0, 1.0]), tri, np.zeros(3))
    assert s == pytest.approx([1.0, -1.0, 0.0])
    assert B._axial_hits(o + 50, np.array([0, 0, 1.0]), tri, np.full(3, 7.0)).tolist() == [7.0] * 3


def test_virtual_bore_is_planned_from_its_record_and_gated_on_its_host_label():
    mesh, _ = _slab(width=30.0)
    vb = B.virtual_bore(
        dict(c=[0.0, 0.0, -0.5], axis=[0, 0, 1], length_mm=3.0, outer_radius_mm=1.0),
        host_label=32,
    )
    _bores, plans = B.plan_bores(
        mesh, None, B.BoreParameters(), [dict(c=vb["c_in"], outer_radius_mm=1.0)], bores=[vb]
    )
    assert plans[0]["vessel_radius_mm"] == 1.0
    assert plans[0]["inscribed_radius_mm"] == 1.0 + B.BoreParameters().margin_mm
    assert plans[0]["gates"]["host_web_mm"] > 10  # host wall ends 15 mm from the axis
    with pytest.raises(B.BoreGateError, match="vessel_match"):
        B.prescribed_vessel(vb, [dict(c=[20.0, 0, 0], outer_radius_mm=1.0)], 10.0)


def test_ra_vein_entries_prefer_groove_clearance_then_the_ring_and_keep_their_separation(
    monkeypatch,
):
    from types import SimpleNamespace

    from cardioforger.components.ct_mesh import openings as O

    x = np.array([[float(i), 0.0, 0.0] for i in range(40)])  # candidate nodes 1 mm apart
    t = SimpleNamespace(x=x)
    nodes = np.arange(40)
    d_ring = np.linspace(2.0, 40.0, 40)[::-1].copy()  # node 39 is nearest the ring (2 mm)
    ang = np.zeros(40)
    rules = O.OpeningRules(ra_vein_count=2, ra_vein_height_mm=5.0, ra_vein_max_ring_mm=25.0,
                           ra_vein_separation_mm=10.0)  # fmt: skip
    ring = np.array([[0.0, 5.0, 0.0], [40.0, 5.0, 0.0]])
    probed = []

    def cand(
        mesh, t_, target, outer_r, rules_, gate, border, valve, facing=None, tilt=None, probe=True
    ):
        assert probe is False and tilt[2] == 35.0  # the default tilt, probe left to the ranking
        if target[0] == 35:
            return None, "the axis does not cross right atrial wall only to the outside"
        # rim to groove: 13 mm for nodes 30 and below, 8 mm for those above
        return dict(p_in=np.asarray(target, float), axis=np.array([0, 1.0, 0]), length_mm=3.0,
                    tilt_deg=35.0, wall_normal=np.array([0, 0, 1.0]),
                    rim_to_groove_mm=13.0 if target[0] <= 30 else 8.0), None  # fmt: skip

    def drill(mesh, p0, a, length, r, rules_, gate):
        probed.append(float(p0[0]))
        return "construction: ValueError: x" if p0[0] == 30 else None

    monkeypatch.setattr(O, "_ra_candidate", cand)
    monkeypatch.setattr(O, "_drill_probe", drill)
    got = O._ra_vein_places({}, t, nodes, d_ring, ang, 0.92, rules, None, None, None,
                            lambda p: np.array([0, 1.0, 0]), ring)  # fmt: skip
    # nodes up to 35 are in range (d_ring >= 5); 35 refused; 30 and below have the groove
    # clearance, so they come first (30 fails its probe, 29 is taken, 19 is 10 mm away);
    # the nearer-the-ring nodes 34-31 have only 8 mm and are not needed
    assert probed == [30.0, 29.0, 19.0]
    assert [g[0]["p_in"][0] for g in got] == [29.0, 19.0]
    assert got[0][2]["at_groove_clearance"] == 15 and got[0][2]["passing_before_probe"] == 19

    # without clearance candidates the nearest-the-ring order takes over
    monkeypatch.setattr(O, "_drill_probe", lambda *a, **k: None)
    rules2 = O.OpeningRules(ra_vein_count=2, ra_vein_height_mm=5.0, ra_vein_max_ring_mm=25.0,
                            ra_vein_separation_mm=10.0, ra_vein_groove_clear_mm=99.0)  # fmt: skip
    got = O._ra_vein_places({}, t, nodes, d_ring, ang, 0.92, rules2, None, None, None,
                            lambda p: np.array([0, 1.0, 0]), ring)  # fmt: skip
    assert [g[0]["p_in"][0] for g in got] == [34.0, 24.0]
    assert got[0][1] < got[1][1]

    def none(*a, **k):
        return None, "short free run"

    monkeypatch.setattr(O, "_ra_candidate", none)
    with pytest.raises(O.OpeningError, match="0 of 2"):
        O._ra_vein_places({}, t, nodes, d_ring, ang, 0.92, rules, None, None, None,
                          lambda p: np.array([0, 1.0, 0]), ring)  # fmt: skip


def test_constructability_probe_reports_a_tetgen_refusal_instead_of_raising(monkeypatch):
    from cardioforger.components.ct_mesh import bores as Bo
    from cardioforger.components.ct_mesh import openings as O

    monkeypatch.setattr(Bo, "virtual_bore", lambda *a, **k: {})
    monkeypatch.setattr(Bo, "plan_bores", lambda *a, **k: (None, [{"target_mm": 1.0}]))

    def refuse(*a, **k):
        raise RuntimeError("The input surface mesh contain self-intersections.")

    monkeypatch.setattr(Bo, "rebuild_bore", refuse)
    gate = Bo.BoreParameters(wall_id=2401, cap_id=187, cavity_id=132, exterior_id=160)
    why = O._drill_probe({}, np.zeros(3), np.array([0, 0, 1.0]), 5.0, 1.0, O.OpeningRules(), gate)
    assert why.startswith("construction: RuntimeError")
