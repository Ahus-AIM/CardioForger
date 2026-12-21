"""The aortic tube beside the native root: the lumen section of a bent root and its ring."""

import numpy as np
import pytest

from cardioforger.anatomy import vessel_tubes_heart as vh


def _tube(path, radius, ring=12):
    """Lateral triangles of a tube of ``radius`` (m) about the polyline ``path`` (m); nodes
    [n * ring, 3] in order along the path; and the triangles of its first ring as a cap."""
    path = np.asarray(path, float)
    tangent = np.gradient(path, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    nodes = []
    for p, t in zip(path, tangent, strict=True):
        helper = np.array([1.0, 0, 0]) if abs(t[0]) < 0.9 else np.array([0, 1.0, 0])
        u = np.cross(t, helper)
        u /= np.linalg.norm(u)
        v = np.cross(t, u)
        angle = np.linspace(0, 2 * np.pi, ring, endpoint=False)
        nodes.append(p + radius * (np.cos(angle)[:, None] * u + np.sin(angle)[:, None] * v))
    nodes = np.concatenate(nodes)
    faces = []
    for k in range(len(path) - 1):
        for j in range(ring):
            a, b = k * ring + j, k * ring + (j + 1) % ring
            c, d = (k + 1) * ring + j, (k + 1) * ring + (j + 1) % ring
            faces += [(a, b, c), (b, d, c)]
    cap = [(0, j, (j + 1) % ring) for j in range(1, ring - 1)]
    return nodes, np.array(faces), np.array(cap)


def _arched_stub():
    """An aortic stub like the template route's: up 90 mm, over an arch, down 150 mm."""
    up = [(0.0, 0.0, 0.003 * k) for k in range(31)]
    arch = [
        (0.03 * (1 - np.cos(a)), 0.0, 0.09 + 0.03 * np.sin(a))
        for a in np.linspace(0, np.pi, 24)[1:]
    ]
    down = [(0.06, 0.0, 0.09 - 0.003 * k) for k in range(1, 50)]
    return _tube(up + arch + down, 0.012)


def _ring_polygon_radius(radius, ring):
    return radius * np.sqrt(ring * np.sin(2 * np.pi / ring) / (2 * np.pi))


def test_plane_section_of_a_tilted_cylinder_is_its_circle_whatever_the_node_placement():
    nodes, faces, _ = _tube([(0.0, 0.0, 0.002 * k) for k in range(60)], 0.012, ring=24)
    rng = np.random.default_rng(3)
    nodes = nodes + rng.normal(0, 3e-5, nodes.shape)  # irregular nodes
    normal = np.array([0.0, np.sin(np.radians(20)), np.cos(np.radians(20))])  # tilted plane
    centre, radius, loop = vh.plane_section(nodes, faces, np.array([0.0, 0.0, 0.05]), normal)
    # the section of a cylinder by a plane tilted by a: an ellipse of semi axes r and r / cos a
    expected = 0.012 * np.sqrt(1 / np.cos(np.radians(20)))
    assert radius == pytest.approx(expected, rel=0.01)
    assert np.linalg.norm(centre[:2]) < 2e-4
    assert abs((centre - [0, 0, 0.05]) @ normal) < 1e-9
    assert len(loop) >= 20


def test_plane_section_takes_the_loop_nearest_the_point_on_a_bent_stub():
    nodes, faces, _ = _arched_stub()
    # a horizontal plane at 0.05 m cuts the ascending limb and the descending limb (x = 0.06)
    up = vh.plane_section(nodes, faces, np.array([0.0, 0.0, 0.05]), np.array([0.0, 0.0, 1.0]))
    down = vh.plane_section(nodes, faces, np.array([0.06, 0.0, 0.05]), np.array([0.0, 0.0, 1.0]))
    assert abs(up[0][0]) < 1e-3 and abs(down[0][0] - 0.06) < 1e-3
    assert up[1] == pytest.approx(_ring_polygon_radius(0.012, 12), rel=0.01)


def test_section_ring_is_stable_where_the_node_ring_is_not():
    nodes, faces, cap = _arched_stub()
    proximal, distal = nodes[cap].reshape(-1, 3).mean(0), nodes[-12:].mean(0)
    found, station, straight, _ = vh.stub_stations(nodes, faces, cap, proximal, distal, 1000.0)
    assert not straight
    frames = np.stack([nodes, nodes + np.array([0.0, 0.0, 0.001])])
    radii, centres = [], []
    for s in (30.0, 33.0, 36.0, 39.0, 42.0, 45.0):
        c, a, r, ring = vh.section_ring(frames, nodes, faces, found, station, s, scale=1000.0)
        radii.append(r[0])
        centres.append(c[0])
        assert float(a[0] @ [0, 0, 1]) > 0.98  # up the ascending limb
        np.testing.assert_allclose(c[1] - c[0], [0, 0, 0.001], atol=1e-9)  # moves with the frame
        assert len(ring) >= 6
    np.testing.assert_allclose(radii, _ring_polygon_radius(0.012, 12), rtol=0.01)
    assert max(np.linalg.norm(np.array(centres)[:, :2], axis=1)) < 1e-4  # on the axis


def test_own_wall_nodes_leave_out_nodes_shared_with_another_tissue():
    # four cells: two of the root wall (40), one atrial wall (32), one fat (2001)
    cells = np.array([[0, 1, 2, 3], [2, 3, 4, 5], [4, 5, 6, 7], [6, 7, 8, 9]])
    labels = np.array([40, 40, 32, 2001])
    kept = vh.own_wall_nodes(np.arange(10), cells, labels)
    np.testing.assert_array_equal(kept, [0, 1, 2, 3, 8, 9])  # 4-7 belong to the atrial cell
    # a node that no cell reaches (beyond the highest cell node) belongs to nobody else
    np.testing.assert_array_equal(vh.own_wall_nodes(np.array([8, 12]), cells, labels), [8, 12])
    # fat does not count as a tissue the root shares its nodes with
    np.testing.assert_array_equal(vh.own_wall_nodes(np.array([8, 9]), cells, labels), [8, 9])


def test_circle_rim_is_the_outer_wall_circle_in_the_plane_normal_to_the_axis():
    centre = np.array([[0.0, 0.0, 1.0], [1.0, 2.0, 3.0]])
    axis = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
    rim = vh.circle_rim(centre, axis, np.array([0.014, 0.02]), points=16)
    assert rim.shape == (2, 16, 3)
    for f in range(2):
        rel = rim[f] - centre[f]
        np.testing.assert_allclose(rel @ axis[f], 0.0, atol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(rel, axis=1), [0.014, 0.02][f])


def test_the_collar_of_a_bent_root_is_where_the_neighbours_leave_it():
    root, faces, cap = _tube([(0.0, 0.0, 0.003 * k) for k in range(30)], 0.012)
    other, other_faces, _ = _tube([(0.03, 0.0, 0.003 * k) for k in range(21)], 0.012)  # to z = 0.06
    x = np.concatenate([root, other])
    frames = np.stack([x, x])
    proximal, distal = root[cap].reshape(-1, 3).mean(0), root[-12:].mean(0)
    nodes, station, _, _ = vh.stub_stations(root, faces, cap, proximal, distal, 1000.0)
    grid, clearance, _ = vh.other_chamber_clearance(
        frames, nodes, station, {"neighbour": other_faces + len(root)}, scale=1000.0
    )
    inside = (grid > 8) & (grid < 52)
    np.testing.assert_allclose(clearance[inside], 6.0, atol=0.3)  # 30 mm between axes, two radii
    assert clearance[grid >= 75].min() > 15.0
    found = vh.collar_station(grid, clearance, 20.0, 8.0, 10.0)
    assert 64.0 <= found <= 68.0  # sqrt(6**2 + (z - 60)**2) >= 8
    assert vh.collar_station(grid, clearance, 20.0, 8.0, 400.0) is None  # never that long
    assert vh.collar_station(grid, clearance, 20.0, 5.0, 10.0) == 20.0  # clear from the floor


def test_a_bent_root_without_room_for_its_tube_is_refused_with_the_clearance_table():
    from cardioforger.anatomy import vessel_tubes_build as vb

    root, faces, cap = _tube([(0.0, 0.0, 0.003 * k) for k in range(30)], 0.012)
    # a neighbor along the whole root, 4 mm from its lumen: never the 4.9 mm the tube needs
    other, other_faces, _ = _tube([(0.028, 0.0, 0.003 * k) for k in range(30)], 0.012)
    x = np.concatenate([root, other])
    proximal, distal = root[cap].reshape(-1, 3).mean(0), root[-12:].mean(0)
    nodes, station, _, _ = vh.stub_stations(root, faces, cap, proximal, distal, 1000.0)
    ports = np.zeros((2, len(vb.PORTS)))
    ports[:, vb.PORTS.index("aortic")] = 0.002
    z = {
        "positions_m": np.stack([x, x]), "port_wall": ports, "cav_RA": other_faces + len(root),
        "cav_LA": other_faces + len(root), "cav_RV": other_faces + len(root),
        "cav_LV": other_faces + len(root), "lum_pulmonary_lateral": other_faces + len(root),
    }  # fmt: skip
    with pytest.raises(vb.NoCollarStation) as refusal:
        vb.bent_collar(z, "aortic", nodes, station, 10.0, 1000.0)
    assert "no station of the aortic root" in str(refusal.value)
    assert refusal.value.record["need_mm"] == pytest.approx(5.0)  # 2 walls of 2 mm and 1 mm
    clearance = np.asarray(refusal.value.record["clearance_mm"])
    assert 3.5 < clearance[len(clearance) // 2] < 4.5
    # the same root with the neighbor far away has a collar at the floor
    far = {**z, **{k: other_faces + len(root) for k in z if k.startswith("cav_")}}
    far["positions_m"] = np.stack([np.concatenate([root, other + np.array([0.1, 0.0, 0.0])])] * 2)
    assert vb.bent_collar(far, "aortic", nodes, station, 10.0, 1000.0)[0] == 10.0


def test_the_own_root_nodes_are_the_roots_wall_nodes_alone():
    ref = np.zeros((12, 3))
    ref[:, 0] = np.arange(12) * 0.002  # a row of nodes 2 mm apart, in metres
    cells = np.array([[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]])
    labels = np.array([40, 40, 32])  # the third cell is atrial wall
    aortic, pulmonary = np.array([0, 1]), np.array([6])
    own = vh.own_root_wall_nodes(ref, cells, labels, aortic, pulmonary, 1000.0, 7.0)
    # nodes 0-3: nearer the aorta; 4-7: nearer the pulmonary node 6; 8-11: atrial wall
    np.testing.assert_array_equal(own, [0, 1, 2, 3])
    mine = vh.own_root_wall_nodes(ref, cells, labels, pulmonary, aortic, 1000.0, 7.0)
    np.testing.assert_array_equal(mine, [4, 5, 6, 7])
    end = vh.ring_end(
        np.zeros((2, 3)), np.array([[0.0, 0, 1]] * 2), np.ones(2), np.ones(2),
        transition_mm=30.0, exempt_mm=28.0, neighbours="neighbours_aortic",
    )  # fmt: skip
    assert end.exempt_mm == 0.0 and end.heart_field == "neighbours_aortic"
    assert end.inherit == "none"
    old = vh.ring_end(
        np.zeros((2, 3)), np.array([[0.0, 0, 1]] * 2), np.ones(2), np.ones(2),
        transition_mm=30.0, exempt_mm=28.0,
    )  # fmt: skip
    assert old.exempt_mm == 28.0 and old.heart_field == "heart" and old.inherit == "hand_over"


def test_neighbour_groups_hold_the_other_tissues_and_not_the_excluded_wall():
    n = 12
    positions = np.zeros((2, n, 3))
    positions[:, :, 0] = np.arange(n)
    positions[1] += 0.5
    cells = np.array([[0, 1, 2, 3], [3, 4, 5, 6], [7, 8, 9, 10]])
    labels = np.array([40, 32, 40])  # own root wall, atrial wall, the other root's wall
    exclude = np.array([0, 1, 2, 3])
    cavities = {
        "RA": np.array([[4, 5, 6]]), "LA": np.array([[8, 9, 10]]),
        "LV": np.array([[0, 1, 2]]), "RV": np.array([[0, 1, 2]]),
    }  # fmt: skip
    groups = vh.neighbour_groups(cells, labels, exclude, cavities, positions)
    assert set(groups) == {"RA", "LA", "ventricles", "valve_blocks", "other_root_wall"}
    # right atrium: wall nodes 3-6 and its cavity (nodes 4-6, one center at 5.0), both frames
    assert set(np.unique(groups["RA"][:, 0]).tolist()) >= {3.0, 4.0, 5.0, 6.0, 3.5, 6.5}
    # the other root's wall: nodes 7-10, the own root's node 3 stays an atrial node
    assert set(np.unique(groups["other_root_wall"][:, 0]).tolist()) == {
        7.0,
        8.0,
        9.0,
        10.0,
        7.5,
        8.5,
        9.5,
        10.5,
    }
    gone = vh.neighbour_groups(cells, labels, np.arange(12), cavities, positions)
    assert len(gone["other_root_wall"]) == 0


def test_the_clearance_of_an_artery_allows_each_neighbour_what_the_root_touches_at_its_ring():
    from cardioforger.anatomy import vessel_tubes_build as vb
    from cardioforger.anatomy import vessel_tubes_clear as cl

    # the left atrium is 5 mm from the ring node (outer radius 8: the root is 3 mm into it), the
    # right atrium 20 mm away
    groups = {"LA": np.array([[5.0, 0.0, 0.0]]), "RA": np.array([[0.0, 20.0, 0.0]])}
    clearance = vb.neighbour_clearance(groups, np.zeros((2, 3)), np.full(2, 8.0))
    # a second section of the root, 2 mm along y, reaches the left atrium less deep: the deepest
    # contact per group is kept
    later = vb.neighbour_clearance(
        groups, np.array([[0.0, 0.0, 0.0], [0.0, 2.0, 0.0]]), np.full(2, 8.0)
    )
    assert later.allowance_mm["LA"] == pytest.approx(3.0)
    assert clearance.allowance_mm == {"LA": pytest.approx(3.0), "RA": 0.0}
    # a node 12 mm from the left atrium, 7 mm from the right one, outer radius 8: gap = 7 - 8 < 0
    gap = clearance(np.array([[0.0, 13.0, 0.0]]))[0] - 8.0
    assert gap == pytest.approx(-1.0)  # the right atrium is entered by 1 mm: no lenience there
    # the same depth into the left atrium (up to the 3 mm the root has) is met
    left = clearance(np.array([[-2.0, 0.0, 0.0]]))[0] - 8.0  # 7 mm from LA plus 3 mm allowance
    assert left == pytest.approx(2.0)
    assert (
        cl.heart_need(None, "x", np.zeros((1, 2, 3)), np.ones((1, 2)), "none")
        == -cl.HEART_TOLERANCE_MM
    )


def test_an_artery_with_no_hand_over_station_that_clears_the_heart_is_refused_by_name():
    from cardioforger.anatomy import vessel_tubes_build as vb

    record = {
        "tried": [{"station": 63.0, "violation_mm": 9.4}, {"station": 64.0, "violation_mm": 7.2}]
    }
    refusal = vb.NoHandOverStation("pulmonary", 7.74, record)
    text = str(refusal)
    assert "no hand-over station of the pulmonary tube" in text
    assert "7.74 mm short" in text and "least short 7.20 mm at 64 mm" in text
    assert isinstance(refusal, ValueError) and refusal.record is record


def _straight_stub(length_mm=40, radius=0.012, step_mm=2, ring=12):
    path = [(0.0, 0.0, 0.001 * step_mm * k) for k in range(length_mm // step_mm + 1)]
    return _tube(path, radius, ring)


def _stub_record(name="pulmonary", length_mm=40):
    nodes, faces, cap = _straight_stub(length_mm)
    z = {"reference_m": nodes, f"lum_{name}_lateral": faces}
    proximal, distal = nodes[cap].reshape(-1, 3).mean(0), nodes[-12:].mean(0)
    lat, stations, straight, _ = vh.stub_stations(nodes, faces, cap, proximal, distal, 1000.0)
    return z, nodes, lat, stations, straight, (proximal, distal)


def test_the_pulmonary_collar_is_as_far_out_as_the_stub_lets_its_ring_be_measured():
    from cardioforger.anatomy import vessel_tubes_build as vb

    z, nodes, lat, stations, straight, ends = _stub_record(length_mm=40)
    frames = np.stack([nodes, nodes])
    station, record = vb.pulmonary_collar(
        z, frames, "pulmonary", lat, stations, straight, ends, 1000.0
    )
    assert station == pytest.approx(stations.max() - vb.PA_COLLAR_END_MARGIN_MM)
    assert record["margin_mm"] == pytest.approx(vb.PA_COLLAR_END_MARGIN_MM) and not record["pinned"]
    # a longer stub gives a collar further out: no fixed station
    z2, nodes2, lat2, stations2, straight2, ends2 = _stub_record(length_mm=48)
    station2, _ = vb.pulmonary_collar(
        z2, np.stack([nodes2, nodes2]), "pulmonary", lat2, stations2, straight2, ends2, 1000.0
    )
    assert station2 == pytest.approx(stations2.max() - vb.PA_COLLAR_END_MARGIN_MM)
    assert station2 > station + 7.0
    # a pinned collar (a registry entry's) is the only station tried
    pinned, record = vb.pulmonary_collar(
        z, frames, "pulmonary", lat, stations, straight, ends, 1000.0, pinned=16.0
    )
    assert pinned == 16.0 and record["pinned"]
    # the ring can be measured there: it is the stub's own ring
    _, ax, _, ids = vb.ring_at(
        z, frames, "pulmonary", lat, stations, straight, ends, station, 1000.0
    )
    assert float(ax[0] @ [0, 0, 1]) > 0.95 and len(ids) >= 6


def test_the_chain_beyond_a_hand_over_is_a_static_tail_for_every_frame():
    from cardioforger.anatomy import vessel_tubes as vt
    from cardioforger.anatomy import vessel_tubes_build as vb

    path = np.array([[0.0, 0.0, 2.0 * k] for k in range(60)])
    chain = vt.make_chain("pulmonary", "artery", path, 8.0, 1.5)
    x, r, w, arc = vb.tail_nodes(chain, 20.0, 3, length_mm=10.0)
    assert x.shape == (3, 5, 3) and r.shape == w.shape == (3, 5)
    np.testing.assert_allclose(x[0, :, 2], 20.0 + 2.0 * np.arange(1, 6), atol=1e-9)
    np.testing.assert_array_equal(x[0], x[2])
    np.testing.assert_allclose(arc, 2.0 * np.arange(1, 6))
    x, *_ = vb.tail_nodes(chain, 110.0, 1, length_mm=40.0)  # the chain ends at 118 mm
    assert x.shape[1] == 4


def test_the_contact_of_the_two_native_roots_is_a_fact_of_the_mesh():
    from cardioforger.anatomy import vessel_tubes_build as vb

    a_nodes, a_faces, a_cap = _tube([(0.0, 0.0, 0.002 * k) for k in range(21)], 0.010)
    # the other root's lumen: parallel, 20.4 mm away from the axis for stations up to 20 mm and
    # 30 mm beyond (its surface at 0.4 mm from the first root's in the first half)
    b_path = [(0.0204 if k < 11 else 0.03, 0.0, 0.002 * k) for k in range(21)]
    b_nodes, b_faces, b_cap = _tube(b_path, 0.010)
    nodes = np.concatenate([a_nodes, b_nodes])
    faces_b = b_faces + len(a_nodes)
    z = {
        "positions_m": np.stack([nodes, nodes]),
        "lum_aortic_lateral": a_faces,
        "lum_aortic_proximal": a_cap,
        "lum_aortic_distal": a_cap,
        "lum_pulmonary_lateral": faces_b,
        "lum_pulmonary_proximal": b_cap + len(a_nodes),
        "lum_pulmonary_distal": b_cap + len(a_nodes),
    }
    lateral = {"aortic": np.unique(a_faces), "pulmonary": np.unique(faces_b)}
    stations = {
        "aortic": a_nodes[lateral["aortic"], 2] * 1000.0,
        "pulmonary": nodes[lateral["pulmonary"], 2] * 1000.0,
    }
    out = vb.native_roots_in_contact(z, 1000.0, lateral, stations)
    assert out["aortic"]["min_distance_mm"] < 0.75
    first, last = out["aortic"]["stations_mm"][0][0], out["aortic"]["stations_mm"][-1][1]
    assert first <= 2.0 and 18.0 <= last <= 24.0  # the stretch where the surfaces are 0.4 mm apart
    assert 0.0 < out["aortic"]["length_mm"] < 26.0


def test_the_chest_classes_of_a_bridge_are_counted_in_ml_by_lumen_and_wall():
    from types import SimpleNamespace

    from cardioforger.anatomy import vessel_tubes_build as vb

    n = 21
    x = np.zeros((2, n, 3))
    x[:, :, 2] = np.linspace(0.0, 40.0, n)  # 40 mm along z
    cand = SimpleNamespace(
        x=x,
        radius=np.full((2, n), 5.0),
        wall=np.full((2, n), 1.0),
        arc=np.linspace(0.0, 40.0, n),
        system="artery",
    )
    names = {"7": {"name": "fat"}, "9": {"name": "lung"}}
    # fat for z < 20, lung beyond
    classes = lambda p: np.where(p[:, 2] < 20.0, 7, 9)  # noqa: E731
    out = vb.bridge_chest_classes(cand, classes, names, probe_mm=0.5)
    lumen = np.pi * 25.0 * 40.0 / 1000.0
    wall = np.pi * (36.0 - 25.0) * 40.0 / 1000.0
    assert sum(out["lumen_ml"].values()) == pytest.approx(lumen, rel=0.03)
    assert sum(out["wall_ml"].values()) == pytest.approx(wall, rel=0.05)
    assert out["lumen_ml"]["fat"] == pytest.approx(lumen / 2, rel=0.05)
    assert out["in_swept_heart_ml"] == 0.0
    # the part inside the swept heart is counted apart
    out = vb.bridge_chest_classes(cand, classes, names, lambda p: p[:, 2] - 10.0, probe_mm=0.5)
    assert out["in_swept_heart_ml"] == pytest.approx((lumen + wall) / 4, rel=0.06)


def test_a_pulmonary_collar_with_no_bridge_inside_the_curvature_limit_is_refused_by_name():
    from cardioforger.anatomy import vessel_tubes_build as vb

    record = {"ratio_min": [0.4, 0.7, 0.6], "stations_mm": [40.0, 41.0, 42.0], "limit": 1.1}
    error = vb.NoBendLimitedBridge("pulmonary", record, 1.1, 36.0)
    assert "41 mm with 0.70" in str(error) and error.record is record


def test_the_pulmonary_collar_steps_back_along_the_stub_until_a_bridge_exists(monkeypatch):
    from cardioforger.anatomy import vessel_tubes_build as vb

    tried = []

    def fake(z, pl, graph, grid, position, device, *, pa_collar_mm, **kw):
        tried.append(pa_collar_mm)
        if pa_collar_mm > 25.0:
            raise vb.NoBendLimitedBridge(
                "pulmonary", {"ratio_min": [0.5], "stations_mm": [60.0], "limit": 1.1}, 1.1, 30.0
            )
        return {"info": {}}

    monkeypatch.setattr(vb, "_build_tubes", fake)
    monkeypatch.setattr(vb, "pulmonary_collar_candidates", lambda z, pl: [36.0, 31.0, 26.0, 21.0])
    res = vb.build_tubes({}, None, None, None, "ct_mr", "cpu")
    assert tried == [36.0, 31.0, 26.0, 21.0][: len(tried)] and tried[-1] == 21.0
    assert [a["collar_mm"] for a in res["info"]["pulmonary_collar_search"]] == [36.0, 31.0, 26.0]
    # a pinned collar is the only one tried
    tried.clear()
    vb.build_tubes({}, None, None, None, "ct_mr", "cpu", artery_collars_mm={"pulmonary": 16.0})
    assert tried == [16.0]
    # none gives a bridge: refused with the table
    monkeypatch.setattr(vb, "pulmonary_collar_candidates", lambda z, pl: [36.0, 31.0])
    with pytest.raises(vb.NoPulmonaryBridge) as error:
        vb.build_tubes({}, None, None, None, "ct_mr", "cpu")
    assert [a["collar_mm"] for a in error.value.attempts] == [36.0, 31.0]
