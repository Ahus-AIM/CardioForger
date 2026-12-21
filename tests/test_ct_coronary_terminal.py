"""Terminal rule of coronary veins at their openings (``coronary_terminal``), the seat check's
bend gate and stub end-ring rows, the pin length option and the CS stub centerline."""

import itertools
import json

import numpy as np
import pytest

from cardioforger.components.ct_mesh import coronary_graph as G
from cardioforger.components.ct_mesh import coronary_local_seat as L
from cardioforger.components.ct_mesh import coronary_seat_check as S
from cardioforger.components.ct_mesh import coronary_terminal as T
from cardioforger.components.ct_mesh import cs_stub as CS


def _polyline(p, r=0.9, step=0.3):
    pts = [p[0]]
    for a, b in itertools.pairwise(p):
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / step)))
        pts += [a + (b - a) * k / n for k in range(1, n + 1)]
    pts = np.array(pts, float)
    e = np.c_[np.arange(len(pts) - 1), np.arange(1, len(pts))]
    return G.Graph(pts, np.full(len(pts), r), e)


OPENING = dict(c_in=[0.0, 0, 0], c_out=[0.0, 0, 3.0], r_in=1.07)


@pytest.mark.parametrize("rule_placed", [False, True])
def test_terminal_inputs_use_measured_venous_bores_from_both_build_reports(tmp_path, rule_placed):
    vein = {
        "centre_in_mm": [0.0, 0.0, 0.0],
        "centre_out_mm": [0.0, 0.0, 3.0],
        "inscribed_radius_mm": 1.07,
        "plan": {"shift": [0.1, 0.0, 0.0]},
    }
    report = {"bores": [vein]}
    if rule_placed:
        report = {"vein": report, "ostium": {"bores": [{**vein, "surface_id": 2404}]}}
    path = tmp_path / "bores.json"
    path.write_text(json.dumps(report))
    openings, overrides = T.openings_for_heart(path)
    (opening,) = openings
    assert overrides == [{}]
    assert opening["surface"] == 2401 and opening["kind"] == "bore"
    assert opening["r_in"] == 1.07
    np.testing.assert_array_equal(opening["c_out"], [0.0, 0.0, 3.0])
    np.testing.assert_array_equal(opening["shift"], [0.1, 0.0, 0.0])


def test_kinked_vein_end_fails_and_is_conditioned_to_the_rule():
    # vein enters along the axis for 2 mm only, then a right-angle kink along x
    g = _polyline(np.array([[0, 0, 0], [0, 0, 2.0], [30, 0, 2.0]]))
    raw = T.check_end(g, OPENING)
    assert not raw["gate_straight"] and not raw["gate_bend"]
    with pytest.raises(T.TerminalRuleError, match="straight"):
        T.check_end(g, OPENING, raise_on_fail=True)
    g2, rep = T.condition_end(g, OPENING)
    assert rep["gate_straight"] and rep["gate_bend"]
    assert rep["straight_required_mm"] == pytest.approx(3.0 + 2 * 0.9)
    assert rep["straight_angle_deg"] < 1e-6 and rep["straight_axis_offset_mm"] < 1e-9
    assert rep["window_max_curvature_x_radius"] <= 0.5
    assert T.check_end(g2, OPENING, raise_on_fail=True)["gate_bend"]
    assert G.components(g2)[0] == 1  # still one connected vessel


def test_unreachable_course_is_a_named_error():
    # the course turns back right outside the wall: no blend within 2-6 mm can be gentle
    g = _polyline(np.array([[0, 0, 0], [0, 0, 6.0], [3, 0, 6.0], [3, 0, -20.0]]))
    with pytest.raises(T.TerminalRuleError, match="bend"):
        T.condition_end(g, OPENING, T.TerminalRuleParameters(join_max_mm=6.0))


def test_arc_sampled_blend_preserves_stub_axis_calibre_and_distal_course():
    graph = _polyline(np.array([[0, 0, 0], [5, 0, 0], [17, 0, -6], [39, 0, -7]]), r=4.0)
    opening = dict(c_in=[0.0, 0, 0], c_out=[0.0, 0, 0], axis=[0.0, 0, 1], r_in=4.15)
    fitted, report = T.condition_end(graph, opening)
    assert "tangent_control_arm_mm" in report
    assert report["gate_bend"] and report["gate_straight"]
    assert report["straight_required_mm"] == 8
    assert report["straight_axis_offset_mm"] == 0
    np.testing.assert_array_equal(fitted.radius, 4.0)
    np.testing.assert_array_equal(fitted.points[np.argmax(fitted.points[:, 0])], graph.points[-1])
    assert G.components(fitted)[0] == 1


def test_measured_aperture_changes_only_the_terminal_calibre_and_preserves_its_branch():
    trunk = _polyline(np.array([[0, 0, 0], [0, 0, 5], [7, 0, 17], [10, 0, 35]]))
    trunk.radius[-1] = 0.3
    branch = _polyline(np.array([[0, 0, 2.5], [3, 0, 3.5], [6, 0, 7]]), r=0.3)
    n = len(trunk.points)
    graph = G.Graph(
        np.vstack([trunk.points, branch.points]),
        np.r_[trunk.radius, branch.radius],
        np.vstack([trunk.edges, branch.edges + n, [[8, n]]]),
    )
    opening = dict(OPENING, r_in=0.70)
    legacy, _ = T.condition_end(graph, opening)
    measured, report = T.condition_end(graph, opening, fit_measured_calibre=True)
    prm = T.TerminalRuleParameters()
    assert legacy.radius[T.opening_end(legacy, opening, prm)] == 0.9
    assert measured.radius[T.opening_end(measured, opening, prm)] == pytest.approx(0.55)
    assert report["gate_straight"] and report["gate_bend"]
    assert report["calibre"]["nominal_clearance_mm"] == 0.15
    assert report["reattached_branches"] == 1
    assert G.components(measured)[0] == 1
    for tip in (trunk.points[-1], branch.points[-1]):
        keep = np.flatnonzero((measured.points == tip).all(axis=1))
        assert len(keep) == 1
        assert measured.radius[keep[0]] == 0.3


def test_measured_aperture_refuses_below_the_generated_component_radius_floor():
    graph = _polyline(np.array([[0, 0, 0], [0, 0, 10], [0, 0, 40]]), r=0.8)
    with pytest.raises(T.TerminalRuleError, match=r"calibre.*radius floor"):
        T.condition_end(graph, dict(OPENING, r_in=0.7), fit_measured_calibre=True)


def test_measured_transition_refuses_tissue_even_when_the_terminal_can_bend():
    graph = _polyline(np.array([[0, 0, 0], [0, 0, 5], [7, 0, 17], [10, 0, 35]]))
    trunk, _ = T.condition_end(graph, OPENING, fit_measured_calibre=True)
    assert T.check_end(trunk, OPENING)["gate_bend"]
    with pytest.raises(T.TerminalRuleError, match="clearance and bend") as refusal:
        T.condition_end(
            graph, OPENING, T.TerminalRuleParameters(join_max_mm=8),
            fit_measured_calibre=True, clearance_field=lambda points: np.full(len(points), -1.0),
        )  # fmt: skip
    # the refusal says which limit bound: every closed-form candidate hit tissue, none was
    # rejected for its bend, and the nearest miss is reported
    numbers = refusal.value.numbers
    assert numbers["closed_form_candidates"] > 0
    assert numbers["refused_by_clearance"] == numbers["closed_form_candidates"]
    assert numbers["best_curvature_x_radius"] is None
    assert numbers["least_negative_transition_gap_mm"] < 0
    assert numbers["join_arc_searched_mm"][0] < numbers["join_arc_searched_mm"][1]
    assert "refused by tissue clearance" in str(refusal.value)


def test_local_transition_extends_the_bore_axis_and_preserves_the_rest_of_the_graph():
    raw = _polyline(np.array([[0, 0, 0], [0, 0, 16.0]]), step=1.0)
    seated = G.Graph(raw.points.copy(), raw.radius, raw.edges)
    seated.points[5:, 0] = 1.0
    recipe = [dict(bore_index=0, start_mm=5.0, width_mm=4.0)]
    adjusted = L.blend_bore_transitions(raw, seated, [dict(OPENING, kind="bore")], recipe)
    np.testing.assert_array_equal(adjusted.points[:6], raw.points[:6])
    np.testing.assert_allclose(adjusted.points[7, 0], 0.5)
    np.testing.assert_array_equal(adjusted.points[9:], seated.points[9:])
    np.testing.assert_array_equal(adjusted.radius, seated.radius)
    np.testing.assert_array_equal(adjusted.edges, seated.edges)
    with pytest.raises(ValueError, match="does not identify"):
        L.blend_bore_transitions(
            raw, seated, [dict(OPENING, kind="bore")], [dict(recipe[0], bore_index=-1)]
        )


def test_bend_measure_ignores_graph_ends():
    g = _polyline(np.array([[0, 0, 0], [0, 0, 10.0]]))
    kr, _ = T.curvature_x_radius(g.points, g.radius, g.edges, np.arange(len(g.points)))
    assert kr == pytest.approx(0.0, abs=1e-9)
    assert S._curvature_x_radius(g, np.arange(len(g.points)))[0] == pytest.approx(0, abs=1e-9)


def test_ring_rows_report_pose_calibre_and_bend_gate():
    g = _polyline(np.array([[0.05, 0, 0], [0.05, 0, 10.0], [10, 0, 20.0]]), r=4.0)
    ring = dict(c=[0, 0, 0], axis=[0, 0, 1.0], r_in=4.15, margin_mm=0.15, tree="venous")
    (row,) = S.ring_rows(g, [ring])
    assert row["offset_mm"] == pytest.approx(0.05)
    assert row["angle_deg"] < 1.0
    assert row["calibre_error"] == pytest.approx(0.0, abs=1e-9)
    assert not row["gate_bend"]  # 45-degree corner at 10 mm, k*r >> 0.5


def test_pin_length_extends_the_pinned_stretch_beyond_the_wall():
    g = _polyline(np.array([[0.4, 0, 0], [0.4, 0, 20.0]]), step=0.5)
    bore = dict(c_in=[0, 0, 0], c_out=[0, 0, 2], radius_mm=1.5)
    short = G.bore_pins(g, [bore])[0]
    longer = G.bore_pins(g, [dict(bore, pin_length_mm=5.0)])[0]
    assert len(short) == 5 and len(longer) == 11


def test_measured_terminal_pins_hold_a_returning_curve_without_pulling_it_to_the_axis():
    graph = _polyline(np.array([[0, 0, 0], [0, 0, 5], [6, 0, 6], [4, 0, 3], [4, 0, -4]]))
    opening = dict(c_in=[0, 0, 0], c_out=[0, 0, 0], axis=[0, 0, 1], r_in=2.5)
    spatial = dict(opening, c_out=[0, 0, 1e-3], pin_length_mm=4.0, radius_mm=7.5)
    index, target = G.bore_pins(graph, [spatial])
    wrongly_snapped = index[np.linalg.norm(graph.points[index] - target, axis=1) > 1.0]
    assert wrongly_snapped.size
    held, unchanged = T.measured_terminal_pins(graph, [opening], [{}], 18.0)
    assert np.isin(wrongly_snapped, held).any()
    np.testing.assert_array_equal(unchanged, graph.points[held])


def test_cs_centreline_turns_from_wall_normal_into_groove_at_bend_rule():
    a, g = np.array([0, 0, 1.0]), np.array([1.0, 0, 0])
    Rb = 4.0 / 0.5
    phi = np.linspace(0, np.pi / 2, 50)
    p, t, n = CS.centreline_frame(np.zeros(3), a, g, Rb, phi)
    assert np.allclose(t[0], a) and np.allclose(t[-1], g)
    assert np.allclose(np.linalg.norm(p - Rb * g, axis=1), Rb)  # constant bend radius
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1).sum()
    assert seg == pytest.approx(Rb * np.pi / 2, rel=1e-3)
    assert np.allclose(np.einsum("ij,ij->i", t, n), 0)


def test_side_branch_on_the_replaced_stretch_is_reattached():
    trunk = _polyline(np.array([[0, 0, 0], [0, 0, 2.0], [30, 0, 2.0]]))
    side = _polyline(np.array([[3, 0, 2.3], [3, 0, 12.0]]), r=0.5)
    n = len(trunk.points)
    g = G.Graph(
        np.vstack([trunk.points, side.points]), np.r_[trunk.radius, side.radius],
        np.vstack([trunk.edges, side.edges + n, [[10, n]]]),
    )  # fmt: skip
    g2, rep = T.condition_end(g, OPENING)
    assert rep["gate_bend"] and rep["reattached_branches"] == 1
    assert G.components(g2)[0] == 1


def test_banded_solid_field_equals_the_exact_map_within_its_limit():
    rng = np.random.default_rng(3)
    solid = np.zeros((40, 17, 15), bool)
    solid[8:14, 3:9, 4:10] = True
    solid[25:33, 9:15, 2:6] = True
    solid |= rng.random(solid.shape) > 0.995
    exact = G.SolidField([0, 0, 0], 0.5, solid)
    banded = G.SolidField([0, 0, 0], 0.5, solid, max_distance_mm=3.0)
    assert np.array_equal(banded.sd, G._banded_signed_distance(solid, 0.5, 3.0, slab=7))  # slabs
    near = np.abs(exact.sd) < 3.0 - 0.5
    assert near.sum() > 1000
    assert np.array_equal(banded.sd[near], exact.sd[near])
    assert np.abs(banded.sd).max() <= 3.0 + 1e-6
    assert (np.sign(banded.sd) == np.sign(exact.sd)).all()


def _sinus_case(tmp_path, *, trunk_start_x, bore=None):
    """A venous graph with a sinus trunk along +x (radius 1.0, far end 0.9), a tributary hanging on
    its first stretch and one far along it, the stub's end ring at the origin and a solid field
    that is tissue for x < 33. ``bore``: a bore record (an opening no vein end is near)."""
    import hashlib

    trunk = _polyline(np.array([[trunk_start_x, 0, 0], [100.0, 0, 0]]), r=1.0)
    trunk.radius[-30:] = 0.9
    pts, rad, edges = [trunk.points], [trunk.radius], [trunk.edges]
    for x in (trunk_start_x + 3.0, 60.0):  # tributaries: one on the removed stretch, one beyond
        j = int(np.argmin(np.abs(trunk.points[:, 0] - x)))
        arm = _polyline(np.array([trunk.points[j], trunk.points[j] + [0, 6.0, 0]]), r=0.3)
        n0 = sum(len(p) for p in pts)
        pts.append(arm.points[1:])
        rad.append(arm.radius[1:])
        e = arm.edges[1:] + n0 - 1
        e = np.vstack([[j, n0], e])
        edges.append(e)
    g = G.Graph(np.vstack(pts), np.concatenate(rad), np.vstack(edges))
    graph = tmp_path / "venous.npz"
    np.savez(graph, points=g.points, radius=g.radius, edges=g.edges)
    stub = tmp_path / "cs_stub.json"
    stub.write_text(
        json.dumps(
            dict(
                bore_centre_out_mm=[0, 50, 0],
                end_ring=dict(c=[0, 0, 0], axis=[1, 0, 0], r_in=2.0, margin_mm=0.15, tree="venous"),
            )
        )
    )
    bores = tmp_path / "bores.json"
    bores.write_text(json.dumps(dict(bores=[bore] if bore else [])))
    return graph, hashlib.sha256(graph.read_bytes()).hexdigest(), bores, stub


def _wall_disc(x, radius=3.0, spacing=0.25):
    """Points of a stub-wall disc perpendicular to the trunk (the x axis) at ``x``."""
    g = np.arange(-radius, radius + spacing, spacing)
    yz = np.array([(y, z) for y in g for z in g if y * y + z * z <= radius**2])
    return np.c_[np.full(len(yz), x), yz]


FAR_WALL = np.array([[1e3, 1e3, 1e3]])


def test_connect_or_trim_leaves_a_connected_sinus_exactly_as_it_was(tmp_path):
    graph, sha, bores, stub = _sinus_case(tmp_path, trunk_start_x=8.0)
    plain, trimmed = tmp_path / "a.npz", tmp_path / "b.npz"
    T.main([str(graph), sha, str(bores), str(stub), str(plain)])
    T.main(
        [str(graph), sha, str(bores), str(stub), str(trimmed)],
        sinus_connection="connect_or_trim",
        stub_wall=FAR_WALL,
    )
    assert plain.read_bytes() == trimmed.read_bytes()
    record = json.loads(trimmed.with_suffix(".json").read_text())
    assert record["sinus_connection"] == dict(status="connected", method="closed_form")
    assert "sinus_connection" not in json.loads(plain.with_suffix(".json").read_text())


def test_a_refused_sinus_is_trimmed_at_the_stub_and_the_refused_gate_stays_recorded(tmp_path):
    graph, sha, bores, stub = _sinus_case(tmp_path, trunk_start_x=25.0)  # 25 mm > end_match 20
    with pytest.raises(T.TerminalRuleError, match="end_match"):
        T.main([str(graph), sha, str(bores), str(stub), str(tmp_path / "x.npz")])
    out = tmp_path / "t.npz"
    T.main(
        [str(graph), sha, str(bores), str(stub), str(out)],
        sinus_connection="connect_or_trim",
        stub_wall=_wall_disc(30.0),  # a stub wall crossing the trunk at x = 30
    )
    record = json.loads(out.with_suffix(".json").read_text())["sinus_connection"]
    assert record["status"] == "withheld" and record["refused_gate"] == "end_match"
    assert record["numbers"]["nearest_mm"] == pytest.approx(25.0)
    # the tube (radius 1.0 + 0.15) clears the wall disc from x = 31.15 on
    assert record["trimmed_mm"] == pytest.approx(31.15 - 25.0, abs=0.35)
    assert record["conflicting_stations"]["stub_wall"] > 0
    # the tributary on the removed stretch is re-attached to the kept trunk, not removed
    assert len(record["reattached_tributaries"]) == 1 and len(record["connectors"]) == 1
    kept = np.load(out)
    trunk = np.abs(kept["points"][:, 1:]).max(1) == 0  # on the x axis: the trunk
    assert kept["points"][trunk, 0].min() >= 31.0 and (kept["radius"] == 0.3).sum() >= 40
    assert G.components(G.Graph(kept["points"], kept["radius"], kept["edges"]))[0] == 1


def test_contact_with_the_ordinary_heart_wall_is_not_trimmed(tmp_path):
    graph, sha, bores, stub = _sinus_case(tmp_path, trunk_start_x=25.0)
    out = tmp_path / "w.npz"
    T.main(
        [str(graph), sha, str(bores), str(stub), str(out)],
        sinus_connection="connect_or_trim",
        stub_wall=FAR_WALL,  # no stub conflict anywhere (the heart wall is not an argument)
    )
    record = json.loads(out.with_suffix(".json").read_text())["sinus_connection"]
    assert record["status"] == "withheld" and record["trimmed_mm"] == 0.0
    assert record["reattached_tributaries"] == []
    z = np.load(out)
    on_axis = np.abs(z["points"][:, 1:]).max(1) == 0
    assert z["points"][on_axis, 0].min() == pytest.approx(25.0)


def test_a_bore_refusal_still_stops_the_chain_in_connect_or_trim_mode(tmp_path):
    bore = dict(
        centre_in_mm=[0, 90.0, 40.0], centre_out_mm=[0, 90.0, 43.0], inscribed_radius_mm=1.0,
        radius_mm=1.0, surface_id=2401,
    )  # fmt: skip
    graph, sha, bores, stub = _sinus_case(tmp_path, trunk_start_x=8.0, bore=bore)
    with pytest.raises(T.TerminalRuleError, match="end_match"):
        T.main(
            [str(graph), sha, str(bores), str(stub), str(tmp_path / "y.npz")],
            sinus_connection="connect_or_trim",
            stub_wall=FAR_WALL,
        )


def test_the_trim_clears_the_stub_end_disk(tmp_path):
    graph, _, _, _ = _sinus_case(tmp_path, trunk_start_x=25.0)
    z = np.load(graph)
    g = G.Graph(z["points"], z["radius"], z["edges"])
    # the ring (radius 2) sits at x = 40 on the trunk with its axis along it: the trunk runs
    # through the closed end disk; nothing in front of the ring is a conflict
    opening = dict(c_in=[40.0, 0, 0], c_out=[40.0, 0, 0], axis=[1.0, 0, 0], r_in=2.0)
    refusal = T.TerminalRuleError("end_match", "test", {})
    out, record = T.trim_unconnected_trunk(g, opening, FAR_WALL, refusal)
    assert set(record["conflicting_stations"]) == {"stub_wall", "end_disk"}
    assert record["conflicting_stations"]["end_disk"] > 0
    assert record["trimmed_mm"] == pytest.approx(41.15 - 25.0, abs=0.35)  # radius 1.0 + 0.15
    assert out.points[np.abs(out.points[:, 1:]).max(1) == 0, 0].min() >= 41.1
    whole = np.c_[g.points[:, 0], np.zeros(len(g.points)), np.zeros(len(g.points))]
    with pytest.raises(T.TerminalRuleError, match="trim"):  # a wall along the whole trunk
        T.trim_unconnected_trunk(g, opening, whole, refusal)


def test_stub_wall_points_are_the_free_boundary_of_the_stub_group_only():
    nodes = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]], float) * 1e-3
    heart = dict(
        nodes=nodes, cells=np.array([[0, 1, 2, 3], [1, 2, 3, 4]]), groups=np.array(["CS", "heart"])
    )
    pts = T.stub_wall_points(heart, spacing_mm=0.2)
    shared = nodes[[1, 2, 3]].mean(0) * 1e3  # face shared with the atrial cell: not stub wall
    free = nodes[[0, 1, 2]].mean(0) * 1e3
    tree = __import__("scipy.spatial", fromlist=["cKDTree"]).cKDTree(pts)
    assert tree.query(free)[0] < 0.1 and tree.query(shared)[0] > 0.2


def test_an_unknown_sinus_connection_mode_is_refused(tmp_path):
    graph, sha, bores, stub = _sinus_case(tmp_path, trunk_start_x=8.0)
    with pytest.raises(ValueError, match="sinus_connection"):
        T.main(
            [str(graph), sha, str(bores), str(stub), str(tmp_path / "z.npz")],
            sinus_connection="always",
        )


def _ring_case(distance=10.0, z=10.0):
    """Stub end ring at the origin with its axis +z (inscribed radius 2.0); the sinus trunk runs
    along x at height ``z``, thick end at x = -60 (and a thin side branch)."""
    trunk = _polyline(np.array([[-60.0, 0, z], [60.0, 0, z]]), r=1.0)
    trunk.radius[-200:] = 0.9
    opening = dict(
        c_in=[0.0, 0, 0], c_out=[0.0, 0, 0], axis=[0.0, 0, 1.0], r_in=2.0, margin_mm=0.15
    )
    return trunk, opening


FREE = staticmethod(lambda p: np.full(len(p), 50.0))


class _Free:
    h = 0.3

    def __call__(self, p):
        return np.full(len(p), 50.0)


class _WallAt3:
    h = 0.3

    def __call__(self, p):
        return 3.0 - np.asarray(p)[:, 2]  # tissue beyond z = 3


def test_the_bounded_arc_leaves_the_ring_tangent_to_its_axis_and_keeps_the_bend_limit():
    g, opening = _ring_case()
    prm = T.TerminalRuleParameters(end_match_mm=20.0, join_max_mm=60.0)
    out, rep = T.condition_stub_ring(g, opening, prm, _Free())
    assert rep["method"] == "bounded_arc" and rep["straight_mm"] == 0.0
    assert rep["gate_straight"] and rep["straight_angle_deg"] < 5.0  # leaves along +z
    assert rep["gate_bend"] and rep["max_curvature_x_radius"] <= 0.5
    assert rep["transition_minimum_tube_gap_mm"] >= 0
    assert rep["trunk_nearest_to_ring_mm"] == pytest.approx(10.0, abs=0.05)
    assert rep["join_arc_from_nearest_approach_mm"] >= prm.join_min_mm
    end = T.opening_end(out, opening, prm)
    assert np.linalg.norm(out.points[end]) < 1e-9 and out.radius[end] == pytest.approx(1.0)
    assert G.components(out)[0] == 1
    assert T.check_ring_end(out, opening, prm)["gate_bend"]


def test_the_bounded_arc_refuses_a_ring_that_faces_tissue():
    g, opening = _ring_case()
    prm = T.TerminalRuleParameters(end_match_mm=20.0, join_max_mm=60.0)
    with pytest.raises(T.TerminalRuleError, match="bounded_arc") as refusal:
        T.condition_stub_ring(g, opening, prm, _WallAt3())
    assert refusal.value.numbers["candidates_tested"] > 0
    far, opening2 = _ring_case(z=40.0)  # the course passes 40 mm from the ring: not its sinus
    with pytest.raises(T.TerminalRuleError, match="end_match"):
        T.condition_stub_ring(far, opening2, prm, _Free())


def test_the_bounded_arc_is_a_declared_rule_with_its_field(tmp_path):
    graph, sha, bores, stub = _sinus_case(tmp_path, trunk_start_x=8.0)
    with pytest.raises(ValueError, match="stub_ring_rule"):
        T.main([str(graph), sha, str(bores), str(stub), str(tmp_path / "a.npz")],
               stub_ring_rule="spline")  # fmt: skip
    with pytest.raises(ValueError, match="solid field"):
        T.main([str(graph), sha, str(bores), str(stub), str(tmp_path / "a.npz")],
               stub_ring_rule="bounded_arc")  # fmt: skip


def test_a_join_with_a_junction_in_the_ring_window_is_passed_over():
    g, opening = _ring_case()
    prm = T.TerminalRuleParameters(end_match_mm=20.0, join_max_mm=60.0)
    _, plain_report = T.condition_stub_ring(g, opening, prm, _Free())
    # a side branch of the trunk hangs a few millimetres beyond the first join (inside the window)
    arc_from_end = np.r_[0, np.cumsum(np.linalg.norm(np.diff(g.points, axis=0), axis=1))]
    hang = int(
        np.argmin(
            np.abs(arc_from_end - (60.0 + plain_report["join_arc_from_nearest_approach_mm"] + 4.0))
        )
    )
    arm = _polyline(np.array([g.points[hang], g.points[hang] + [0, 6.0, 0]]), r=0.3)
    n = len(g.points)
    with_branch = G.Graph(
        np.vstack([g.points, arm.points[1:]]),
        np.r_[g.radius, arm.radius[1:]],
        np.vstack([g.edges, [[hang, n]], arm.edges[1:] + n - 1]),
    )
    out, report = T.condition_stub_ring(with_branch, opening, prm, _Free())
    window = prm.window_mm + 2 * prm.span_mm
    degree = np.bincount(out.edges.ravel(), minlength=len(out.points))
    end = T.opening_end(out, opening, prm)
    reach = G.dijkstra(out.adjacency(), indices=[end], limit=window)[0]
    assert not (degree[np.isfinite(reach)] > 2).any()  # no junction in the window
    assert report["join_arc_mm"] > plain_report["join_arc_mm"]  # it joined beyond the junction


def test_the_end_match_refusal_carries_the_measured_distance():
    graph = _polyline(
        np.array([[0, 0, 0.0], [0, 0, 14.0]])
    )  # its nearest end is 14 mm from the center
    opening = dict(c_in=[0.0, 0.0, 14.8 + 14.0], c_out=[0.0, 0.0, 14.8 + 14.0 + 0.0001])
    prm = T.TerminalRuleParameters()
    with pytest.raises(
        T.TerminalRuleError, match=r"within 10.0 mm of the opening \(nearest 14.8 mm\)"
    ):
        T.opening_end(graph, opening, prm)
