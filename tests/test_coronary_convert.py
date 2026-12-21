"""A heart's own generated coronary trees as a template: graph rules and the clearance repair."""

import numpy as np
import pytest

from cardioforger.anatomy import coronary_convert as cc
from cardioforger.anatomy import coronary_v2 as C


def _tree(origin, direction, radius0=0.0015, side_branch=True):
    """A trunk of 40 points (2 mm apart) with a side branch of 10 points after point 20."""
    d = np.asarray(direction, float)
    d /= np.linalg.norm(d)
    perp = np.cross(d, [0, 0, 1.0])
    perp /= np.linalg.norm(perp)
    trunk = [origin + k * 0.002 * d for k in range(40)]
    branch = [trunk[20] + k * 0.002 * (0.5 * d + 0.87 * perp) for k in range(1, 11)]
    points = np.array(trunk + branch if side_branch else trunk)
    radius = np.r_[np.linspace(radius0, 0.0008, 40), np.linspace(0.0007, 0.0004, 10)]
    n = 40
    edges = [[k, k + 1] for k in range(n - 1)]
    edges += [[20, 40]] + [[40 + k, 41 + k] for k in range(9)]
    return points, radius[: len(points)], edges


def _forest():
    pl, rl, el = _tree(np.array([0.05, -0.17, 0.24]), [-1, -0.2, 0.0])
    pr, rr, er = _tree(np.array([0.0, -0.2, 0.226]), [-0.3, 1, 0.0], radius0=0.0017)
    shift = len(pl)
    return (
        np.vstack([pl, pr]),
        np.r_[rl, rr],
        np.array(el + [[a + shift, b + shift] for a, b in er]),
    )


def test_trees_become_a_valid_template_with_the_contract_names():
    points, radius, edges = _forest()
    network, record = cc.build_template(
        points, radius, edges, [0.05, -0.17, 0.24], [0.0, -0.2, 0.226]
    )
    assert {"left_ostium", "right_ostium"} <= set(network.junctions)
    # the left tree's first vessel ends at its first branch: its segment id is the plain name
    assert "left_main" in network.segments and "rca.1" in network.segments
    left_main = network.segments["left_main"]
    assert left_main.upstream == "left_ostium" and left_main.kind == "coronary_artery"
    np.testing.assert_allclose(left_main.points_m[0], points[0])  # root = end of largest radius
    # every graph edge is represented once: total centerline length is preserved
    graph = np.linalg.norm(points[edges[:, 0]] - points[edges[:, 1]], axis=1).sum()
    assert sum(e.length_m for e in network.segments.values()) == pytest.approx(graph, rel=1e-9)
    assert record["trees"]["left"]["branch_nodes"] == 1 == record["trees"]["right"]["branch_nodes"]
    assert network.metadata["limitations"]


def test_the_left_tree_is_the_one_whose_root_is_nearer_the_left_ostium():
    points, radius, edges = _forest()
    swapped_left, swapped_right = [0.0, -0.2, 0.226], [0.05, -0.17, 0.24]
    network, _ = cc.build_template(points, radius, edges, swapped_left, swapped_right)
    np.testing.assert_allclose(
        network.segments["left_main"].points_m[0], points[50]
    )  # the second tree's root is now the left one


def test_a_tree_is_continued_to_its_wall_exit_and_the_takeoff_joins_it_to_the_lumen():
    points, radius, edges = _forest()
    exits = {0: np.array([0.0505, -0.17, 0.238]), 50: np.array([0.0, -0.2, 0.225])}
    new_points, new_radius, new_edges = cc.extend_to_exits(points, radius, edges, exits)
    assert len(new_points) == len(points) + 2 and len(new_edges) == len(edges) + 2
    np.testing.assert_allclose(new_points[len(points)], exits[0])
    assert new_radius[len(points)] == radius[0] and new_radius[len(points) + 1] == radius[50]
    levels = {"left": np.array([0.03, -0.17, 0.235]), "right": np.array([0.0, -0.18, 0.22])}
    network, record = cc.build_template(
        new_points, new_radius, new_edges, [0.05, -0.17, 0.24], [0.0, -0.2, 0.226], levels
    )
    # the tree proper starts at the exit; the takeoff ends there and starts at the lumen level
    np.testing.assert_allclose(network.segments["left_main"].points_m[0], exits[0])
    for side in ("left", "right"):
        take = network.segments[f"{side}_ostial_takeoff"]
        assert "takeoff" in take.id and take.kind == "coronary_artery"
        assert take.downstream == f"{side}_ostium" and take.upstream == f"{side}_ostial_level"
        np.testing.assert_allclose(take.points_m[0], levels[side])
        np.testing.assert_allclose(
            take.points_m[-1], network.junctions[f"{side}_ostium"].position_m
        )
        assert take.start_m == 0.0 and take.length_m > 0
    # without levels the template has no takeoff
    plain, _ = cc.build_template(
        new_points, new_radius, new_edges, [0.05, -0.17, 0.24], [0.0, -0.2, 0.226]
    )
    assert not [k for k in plain.segments if "takeoff" in k]
    assert record["trees"]["left"]["terminals"] == 2


def test_the_wall_exit_is_the_nearest_exposed_face_that_keeps_the_clearance():
    centroids = np.array([[0.0, 0, 0.001], [0.0, 0, 0.002], [0.0, 0, 0.004], [0.0, 0, 0.02]])
    clearance = lambda p: p[:, 2] * 1e3  # noqa: E731  (mm: 1, 2, 4, 20)
    point, found = cc.wall_exit(np.zeros(3), centroids, clearance, 1.5)
    np.testing.assert_allclose(point, centroids[1])  # the first face is too close to the heart
    assert found["root_to_exit_m"] == pytest.approx(0.002) and found["candidates_clear"] == 2
    with pytest.raises(ValueError, match=r"keeps 5\.00 mm from the epicardium"):
        cc.wall_exit(np.zeros(3), centroids, clearance, 5.0)
    with pytest.raises(ValueError, match="No exposed root-wall face within"):
        cc.wall_exit(np.full(3, 1.0), centroids, clearance, 1.0)


def test_exposed_wall_faces_exclude_the_lumen_the_myocardium_and_other_wall():
    # tets 0 (wall), 1 (wall), 2 (myocardium 30), 3 (fat 2001); 0 shares a face with each of 1, 2, 3
    cells = np.array([[0, 1, 2, 3], [0, 1, 2, 4], [0, 1, 3, 5], [0, 2, 3, 6]])
    labels = np.array([40, 40, 30, 2001])
    lumen = np.array([[1, 2, 3]])  # the lumen face of cell 0
    faces = cc.exposed_wall_faces(cells, labels, 7, lumen)
    keys = {tuple(sorted(f)) for f in faces.tolist()}
    assert (0, 2, 3) in keys  # wall cell 0 towards the fat cell 3
    assert (0, 1, 3) not in keys  # towards the myocardium
    assert (0, 1, 2) not in keys  # shared by the two wall cells
    assert (1, 2, 3) not in keys  # the lumen surface
    # a wall face with no second owner is exposed (the mesh boundary)
    assert (0, 1, 4) in keys and (0, 2, 4) in keys


def test_takeoff_check_counts_the_samples_outside_lumen_and_wall():
    lumen = lambda p: p[:, 0] < 0.010  # noqa: E731
    wall = lambda p: (p[:, 0] >= 0.010) & (p[:, 0] < 0.014)  # noqa: E731
    ok = C.takeoff_check([0, 0, 0], [0.014, 0, 0], lumen, wall)
    assert ok["outside_samples"] == 0 and ok["start_in_lumen"]
    assert ok["lumen_mm"] == pytest.approx(10.0, abs=0.2) and ok["wall_mm"] == pytest.approx(
        4.0, abs=0.2
    )
    bad = C.takeoff_check([0, 0, 0], [0.016, 0, 0], lumen, wall)  # 2 mm of fat before the end
    assert bad["outside_samples"] > 0 and bad["outside_mm"] == pytest.approx(2.0, abs=0.2)
    assert not C.takeoff_check([0.011, 0, 0], [0.013, 0, 0], lumen, wall)["start_in_lumen"]


def test_split_and_rejoin_leave_a_network_without_takeoffs_untouched():
    plain = _network(2.0)
    tree, takeoffs = C.split_takeoffs(plain)
    assert tree is plain and takeoffs == []
    assert C.with_takeoffs(tree, takeoffs, plain.junctions) is tree
    assert C.check_takeoffs([], None, None) == {}


def test_a_declared_takeoff_is_split_off_and_rejoined_at_the_unmoved_ostium():
    from cardioforger.anatomy.vascular import Junction, Segment

    plain = _network(2.0)
    start = plain.segments["a"].points_m[0]
    level = start + np.array([0.0, 0.0, -0.01])
    take = Segment(
        "j_ostial_takeoff",
        "j_ostial_takeoff",
        "Takeoff",
        "coronary_artery",
        "level",
        "j0",
        np.array([level, start]),
        np.full(2, 1e-3),
        3e-4,
        "t",
    )
    joined = type(plain)(
        {**plain.junctions, "level": Junction("level", level, "level")},
        {**plain.segments, take.id: take},
        {},
    ).validate()
    tree, takeoffs = C.split_takeoffs(joined)
    assert set(tree.segments) == {"a"} and "level" not in tree.junctions and takeoffs == [take]
    assert (
        C.with_takeoffs(tree, takeoffs, joined.junctions).segments.keys() == joined.segments.keys()
    )
    moved = C.with_takeoffs(tree, [take], joined.junctions)  # unmoved: fine
    assert "level" in moved.junctions
    from dataclasses import replace

    shifted = replace(tree, junctions={**tree.junctions, "j0": Junction("j0", start + 1e-3, "j0")})
    with pytest.raises(ValueError, match="moved"):
        C.with_takeoffs(shifted, takeoffs, joined.junctions)
    # the screens never see it: the audit's selection excludes the id
    assert C.is_takeoff(take) and not C.is_takeoff(plain.segments["a"])


class _Plane:
    """Signed distance to the plane z = 0 (mm), outward normal +z."""

    def __call__(self, points_m):
        p = np.asarray(points_m)
        return p[:, 2] * 1e3, np.tile([0.0, 0.0, 1.0], (len(p), 1))


def _network(z_mm):
    from cardioforger.anatomy.vascular import Junction, Segment, VascularNetwork

    x = np.linspace(0, 0.02, 21)
    pts = np.column_stack([x, np.zeros(21), np.full(21, z_mm * 1e-3)])
    seg = Segment(
        "a", "a", "A", "coronary_artery", "j0", "j1", pts, np.full(21, 1e-3), 3e-4, "t", (), 0.0
    )
    return VascularNetwork(
        {"j0": Junction("j0", pts[0], "j0"), "j1": Junction("j1", pts[-1], "j1")}, {"a": seg}, {}
    ).validate()


def test_the_repair_leaves_a_network_that_meets_the_screen_untouched_and_lifts_one_that_does_not():
    ok = _network(2.0)  # needs 1.3 mm of lumen plus wall
    same, record = C.repair_network(ok, _Plane())
    assert same is ok and record["passes"] == 0
    low = _network(0.6)
    fixed, record = C.repair_network(low, _Plane())
    assert record["passes"] >= 1
    z = fixed.segments["a"].points_m[:, 2] * 1e3
    need = 1.3 - 1e-3
    assert (z[1:-1] >= need).all()  # interior lifted to the screen's clearance
    np.testing.assert_array_equal(
        fixed.segments["a"].points_m[[0, -1]], low.segments["a"].points_m[[0, -1]]
    )


def test_a_declared_takeoff_is_the_connector_of_its_tree():
    from types import SimpleNamespace

    from cardioforger.anatomy.vascular import Segment

    def take(side, junction):
        pts = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.02]])
        return Segment(
            f"{side}_ostial_takeoff", "t", "T", "coronary_artery", "lvl", junction, pts,
            np.full(2, 0.0015), 3e-4, "t",
        )  # fmt: skip

    layer = SimpleNamespace(
        tubes=[None, None],
        edges=[SimpleNamespace(id="left_main"), SimpleNamespace(id="rca.1")],
        controls=lambda frame: [None, None],
    )
    recipe = SimpleNamespace(coronary={"ostium": {"radius_scale": 1.1}})
    entries = C.ostium_connectors(
        layer,
        None,
        None,
        recipe,
        [],
        takeoffs=[take("left", "left_ostium"), take("right", "right_ostium")],
    )
    assert [e["segment"] for e in entries] == ["left_main", "rca.1"]
    assert entries[0]["points_m"] == [[0.0, 0.0, 0.0], [0.0, 0.0, 0.02]]
    assert (
        entries[0]["radius_m"] == pytest.approx(0.0015 * 1.1)
        and entries[0]["opens"] == "aortic_root_wall"
    )
    assert set(entries[0]) == {
        "segment",
        "points_m",
        "radius_m",
        "wall_m",
        "opens",
        "last_root_sample",
    }


def test_points_keep_their_barycentric_coordinates_between_two_states_of_the_mesh():
    source = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]]) * 0.01
    target = source * np.array([1.2, 1.0, 0.8]) + [0.001, 0.0, 0.0]  # stretched, shifted
    cells = np.array([[0, 1, 2, 3], [1, 2, 3, 4]])
    inside = np.array([[0.002, 0.002, 0.002], [0.006, 0.006, 0.006]])
    moved, record = cc.to_reference_frame(inside, source, target, cells)
    np.testing.assert_allclose(
        moved, inside * np.array([1.2, 1.0, 0.8]) + [0.001, 0, 0], atol=1e-12
    )
    assert record["outside_every_tetrahedron"] == 0
    # a point just outside is carried by the linear map of the nearest tetrahedron
    outside = np.array([[-0.0005, 0.002, 0.002]])
    moved, record = cc.to_reference_frame(outside, source, target, cells)
    np.testing.assert_allclose(
        moved, outside * np.array([1.2, 1.0, 0.8]) + [0.001, 0, 0], atol=1e-12
    )
    assert record["outside_every_tetrahedron"] == 1 and record["least_barycentric_coordinate"] < 0
    with pytest.raises(ValueError, match="far from every tetrahedron"):
        cc.to_reference_frame([[1.0, 1.0, 1.0]], source, target, cells)


class _Array:
    """What ``.cpu().numpy()`` of a tensor gives, for a plain array."""

    def __init__(self, array):
        self.array = np.asarray(array)

    def cpu(self):
        return self

    def numpy(self):
        return self.array


def _fake_root(monkeypatch, exits_mm, passing_mm, turns_deg=None):
    """``takeoff_geometry`` over a fake root whose exposed wall faces sit at ``exits_mm`` along x
    (the tree root at the origin); the takeoff of an exit passes when its x is in ``passing_mm``;
    its turn at the exit is ``turns_deg[x]`` (30 deg when not given)."""
    from types import SimpleNamespace

    from cardioforger.anatomy import aortic_root, vascular_audit

    x = np.array([[mm * 1e-3, 0.0, 0.0] for mm in exits_mm] + [[0.0, 0.0, 0.0]])
    faces = np.array([[i, i, i] for i in range(len(exits_mm))])
    monkeypatch.setattr(cc, "exposed_wall_faces", lambda *a, **k: faces)
    monkeypatch.setattr(cc, "assign_sides", lambda *a: ([(np.array([0, 1]), 0)], ["left"], None))
    monkeypatch.setattr(vascular_audit, "inside_closed_surface", lambda *a: None)
    monkeypatch.setattr(
        vascular_audit,
        "SurfaceDistance",
        lambda *a: SimpleNamespace(query=lambda p: (None, None, np.full(len(p), 1.0))),
    )
    monkeypatch.setattr(
        vascular_audit, "CellMembership", lambda *a: SimpleNamespace(contains=lambda p: None)
    )
    monkeypatch.setattr(
        aortic_root,
        "level_frame",
        lambda x_, lumen, point: {
            "section_centre": point
            - 0.01
            * np.array(
                [
                    -np.cos(np.radians((turns_deg or {}).get(round(point[0] * 1e3, 6), 30.0))),
                    0.0,
                    np.sin(np.radians((turns_deg or {}).get(round(point[0] * 1e3, 6), 30.0))),
                ]
            ),
            "height_m": 0.004 + point[0],
            "annulus_centre": np.zeros(3),
            "axis": np.array([0.0, 0.0, 1.0]),
            "section_radius_m": 0.015,
        },
    )

    def check(start, end, lumen_inside, wall_inside):
        outside = 0 if round(end[0] * 1e3, 6) in passing_mm else 7
        return {
            "length_m": 0.02,
            "samples": 200,
            "lumen_mm": 14.0,
            "wall_mm": 5.0,
            "outside_samples": outside,
            "outside_mm": outside * 0.1,
            "start_in_lumen": True,
        }

    monkeypatch.setattr(cc, "takeoff_check", check)
    lumen = SimpleNamespace(
        proximal_triangles=np.array([[0, 1, 1]]),
        distal_triangles=np.array([[0, 1, 1]]),
        lateral_triangles=np.array([[0, 1, 1]]),
    )
    parts = SimpleNamespace(
        cells=_Array(np.zeros((1, 4), int)),
        labels=_Array(np.zeros(1, int)),
        node_count=len(x),
        native_arterial_lumens={"aortic": lumen},
    )
    scene = SimpleNamespace(
        summary={"ostia_m": {"left_ostium": [0, 0, 0], "right_ostium": [1, 1, 1]}},
        pericardium=SimpleNamespace(
            surface=SimpleNamespace(triangles=_Array(np.zeros((1, 3), int)))
        ),
    )
    points = np.zeros((2, 3))
    points[1] = [0.0, 0.0, 0.002]
    return parts, x, scene, points, np.full(2, 0.0015), np.array([[0, 1]])


def test_the_nearest_exit_is_kept_when_its_takeoff_passes(monkeypatch):
    args = _fake_root(monkeypatch, (1.0, 2.0, 3.0), passing_mm={1.0, 2.0, 3.0})
    _exits, _levels, takeoffs = cc.takeoff_geometry(*args)
    choice = takeoffs["left"]["exit_choice"]
    assert choice["rank"] == 0 and choice["candidates_tried"] == 1 and choice["passes"] is True
    assert choice["exit_moved_from_nearest_mm"] == 0.0
    np.testing.assert_allclose(takeoffs["left"]["exit_m"], [1e-3, 0, 0])
    assert takeoffs["left"]["wall_exit"]["root_to_exit_m"] == pytest.approx(1e-3)


def test_a_farther_exit_whose_takeoff_passes_replaces_a_failing_nearest_one(monkeypatch):
    args = _fake_root(monkeypatch, (1.0, 2.0, 3.0, 12.0), passing_mm={3.0, 12.0})
    _exits, _levels, takeoffs = cc.takeoff_geometry(*args)
    row = takeoffs["left"]
    choice = row["exit_choice"]
    assert choice["rank"] == 2 and choice["candidates_tried"] == 3 and choice["passes"] is True
    np.testing.assert_allclose(row["exit_m"], [3e-3, 0, 0])
    assert choice["root_to_exit_mm"] == pytest.approx(3.0)
    assert choice["extra_distance_beyond_nearest_mm"] == pytest.approx(2.0)
    assert choice["exit_moved_from_nearest_mm"] == pytest.approx(2.0)
    assert choice["height_above_annulus_plane_mm"] == pytest.approx(7.0)  # 4 mm + the exit's x
    assert choice["nearest_height_above_annulus_plane_mm"] == pytest.approx(5.0)
    assert 0 <= choice["turn_at_exit_deg"] <= 180 and choice["bound_beyond_nearest_mm"] == 6.0
    assert row["check"]["outside_samples"] == 0
    assert choice["turn_at_exit_deg"] == pytest.approx(30.0)


def test_no_exit_within_the_bound_keeps_the_refusal_of_the_nearest_with_the_count(monkeypatch):
    args = _fake_root(monkeypatch, (1.0, 2.0, 12.0), passing_mm={12.0})  # 12 mm is beyond 6 mm
    with pytest.raises(ValueError, match="The left takeoff leaves the lumen and wall") as e:
        cc.takeoff_geometry(*args)
    assert '"outside_samples": 7' in str(e.value)
    assert "the nearest exit and 1 further exits within 6 mm of it were tried" in str(e.value)
    _exits, _levels, takeoffs = cc.takeoff_geometry(*args, refuse=False)
    choice = takeoffs["left"]["exit_choice"]
    assert choice["rank"] == 0 and choice["passes"] is False and choice["candidates_tried"] == 2
    assert cc.takeoff_passes(takeoffs["left"]) is False


def test_a_moved_exit_is_accepted_only_with_a_turn_of_at_most_60_degrees(monkeypatch):
    args = _fake_root(
        monkeypatch,
        (1.0, 2.0, 3.0, 4.0),
        passing_mm={2.0, 3.0, 4.0},
        turns_deg={2.0: 91.4, 3.0: 49.7},
    )
    _exits, _levels, takeoffs = cc.takeoff_geometry(*args)
    choice = takeoffs["left"]["exit_choice"]
    assert choice["rank"] == 2 and choice["candidates_tried"] == 3
    assert choice["candidates_refused_for_the_turn"] == 1  # the 2 mm exit passes the line, turns 91
    assert choice["turn_at_exit_deg"] == pytest.approx(49.7)
    assert choice["nearest_turn_at_exit_deg"] == pytest.approx(30.0)


def test_only_turn_refused_exits_keep_the_refusal_and_say_how_many_failed_each(monkeypatch):
    args = _fake_root(
        monkeypatch,
        (1.0, 2.0, 3.0, 12.0),
        passing_mm={2.0, 3.0, 12.0},
        turns_deg={2.0: 91.4, 3.0: 75.0},
    )
    with pytest.raises(ValueError, match="The left takeoff leaves the lumen and wall") as e:
        cc.takeoff_geometry(*args)
    assert "of the further ones 0 failed the line test and 2 passed it with a turn" in str(e.value)
    assert "above 60 deg" in str(e.value)


def test_an_unmoved_exit_is_not_subject_to_the_turn_limit(monkeypatch):
    args = _fake_root(monkeypatch, (1.0, 2.0), passing_mm={1.0, 2.0}, turns_deg={1.0: 60.5})
    _exits, _levels, takeoffs = cc.takeoff_geometry(*args)
    assert takeoffs["left"]["exit_choice"]["rank"] == 0
    assert takeoffs["left"]["exit_choice"]["turn_at_exit_deg"] == pytest.approx(60.5)


def test_a_graph_that_is_not_a_forest_of_trees_is_refused_by_name_not_looped_or_crashed():
    points, radius, edges = _forest()
    edges = np.asarray(edges)
    with pytest.raises(ValueError, match="isolated point, loop or self-edge"):  # an unused point
        cc._trees(np.vstack([points, [[0.2, 0.2, 0.2]]]), np.r_[radius, 1e-3], edges)
    loop = np.vstack([edges, [[5, 10]]])  # closes a cycle in the first tree: it never terminated
    with pytest.raises(ValueError, match="isolated point, loop or self-edge"):
        cc.build_template(points, radius, loop, [0.05, -0.17, 0.24], [0.0, -0.2, 0.226])
    twice = np.vstack([edges, edges[:3, ::-1]])  # an edge listed twice is still one edge
    assert len(cc._trees(points, radius, twice)) == 2
