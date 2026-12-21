"""Material tracking and synthetic coronary ground-truth contracts."""

from itertools import pairwise

import numpy as np
import pyvista as pv

from cardioforger.components.ct_mesh import coronary_atlas, coronary_territories
from cardioforger.components.ct_mesh.label_interfaces import Dual


def test_coronary_material_attachment_under_rotation_and_translation():
    nodes = np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 3.0, 0.0]])
    artery = np.array([[0.3, 0.5, 1.0], [1.0, 1.0, 2.0]])
    tri, weights, offset = coronary_atlas.bind_surface(nodes, np.array([[0, 1, 2]]), artery)
    np.testing.assert_allclose(weights.sum(1), 1)
    rotation = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])
    translation = np.array([12.0, 17.0, -4.0])
    moved = coronary_atlas.move_surface(nodes @ rotation + translation, tri, weights, offset)
    np.testing.assert_allclose(moved, artery @ rotation + translation)


def test_coronary_leaf_partition_and_parent_union():
    grid = pv.ImageData(dimensions=(6, 6, 3)).to_tetrahedra()
    x = grid.points
    cells = grid.cells.reshape(-1, 5)[:, 1:]
    dual = Dual(cells, len(x))
    label = np.where(x[cells].mean(1)[:, 0] < 2.5, 30, 31)
    mesh = dict(
        nodes=x / 1000,
        cells=cells,
        labels=label,
        triangles=dual.boundary_nodes,
        surface_ids=np.full(len(dual.boundary_nodes), 160),
    )
    trees = [
        dict(
            points_lps_mm=[[a, 2.5, 3], [a, 2.5, 2.8], [a, 0.2, 2.5], [a, 4.8, 2.5]],
            branches=[[0, 1], [1, 2], [1, 3]],
        )
        for a in (0.2, 4.8)
    ]
    owners, report = coronary_territories.assign(mesh, trees)
    assert set(owners) == {1, 2, 4, 5}
    assert report["assigned_cells"] == len(cells)
    for tree in trees:
        stem, *daughters = tree["segments"]
        assert stem["supplied_leaf_ids"] == [d["id"] for d in daughters]
        assert all(d["parent"] == stem["id"] for d in daughters)
    np.testing.assert_allclose(
        sum(sum(v.values()) for v in report["leaf_volume_ml"].values()), 0.05, rtol=1.0e-6
    )


def test_side_branch_has_own_territory_and_ancestors():
    grid = pv.ImageData(dimensions=(8, 8, 3)).to_tetrahedra()
    x = grid.points
    cells = grid.cells.reshape(-1, 5)[:, 1:]
    dual = Dual(cells, len(x))
    mesh = dict(
        nodes=x / 1000,
        cells=cells,
        labels=np.where(x[cells].mean(1)[:, 0] < 3.5, 30, 31),
        triangles=dual.boundary_nodes,
        surface_ids=np.full(len(dual.boundary_nodes), 160),
    )
    trees = [
        dict(
            points_lps_mm=[
                [a, 3, 3],
                [a, 3, 2.8],
                [a, 1, 2.5],
                [a, 0, 2.5],
                [a, 7, 2.5],
                [3, 1, 2.5],
            ],
            branches=[[0, 1], [1, 2, 3], [1, 4]],
            lateral_parents=[],
        )
        for a in (0.2, 6.8)
    ]
    trees[1]["branches"].append([2, 5])
    trees[1]["lateral_parents"] = [1]
    owners, _ = coronary_territories.assign(mesh, trees)
    lm, lcx, continuation, lad, om = trees[1]["segments"]
    assert om["label"] == "OM1"
    assert om["parent"] == lcx["id"] and np.any(owners == om["id"])
    assert lcx["supplied_leaf_ids"] == sorted([continuation["id"], om["id"]])
    assert continuation["parent"] == lcx["id"]
    assert om["id"] not in continuation["supplied_leaf_ids"]
    assert lm["supplied_leaf_ids"] == sorted([continuation["id"], lad["id"], om["id"]])


def test_donor_bending_and_local_calibre_on_flat_wall():
    from cardioforger.components.ct_mesh.coronary_course import conform

    class Plane:
        def query(self, p):
            return p[:, 2].copy(), np.broadcast_to([0.0, 0.0, 1.0], p.shape)

    t = np.linspace(0, 1, 101)
    guide = np.column_stack([50 * t, 1.5 * np.sin(4 * np.pi * t), np.ones_like(t)])
    r = 1.5 - t
    curve = np.column_stack([50 * t, np.zeros_like(t), r + 2.5, r])
    fit = conform(curve, guide, np.full(len(t), 0.5), Plane(), 0.3, 0.2)
    assert np.ptp(fit[:, 1]) > 2
    np.testing.assert_allclose(fit[:, 3], r)
    assert np.median(fit[:, 2] - r - 0.3) < 1.1
    assert np.min(fit[:, 2] - r - 0.3) > 0.2


def test_thick_tube_uses_gentler_bend_on_the_same_course():
    from cardioforger.components.ct_mesh import coronary_course as course

    class Plane:
        def query(self, p):
            return p[:, 2], np.broadcast_to([0.0, 0.0, 1.0], p.shape)

    x = np.linspace(0, 50, 51)
    path = np.column_stack([x, 2 * np.sin(x * 0.5), np.full_like(x, 5.0)])
    policy = dict(diameter_mm=[1.0, 4.0], bend_radius_mm=[4.0, 14.0])
    result = []
    for radius in (0.5, 2.0):
        curve, _ = course.fair_calibre(path, np.full(len(path), radius), Plane(), 0.3, policy)
        result.append(np.percentile(course.bend_samples(curve[:, :3], curve[:, 3])[:, 1], 10))
    assert result[1] > 1.6 * result[0]


def test_hover_edges_share_a_surface_ring_without_internal_cap():
    from cardioforger.components.ct_mesh import coronary_course as course

    tree = dict(
        points_lps_mm=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
        branches=[[0, 1], [1, 2]],
        branch_radius_mm=[[0.25, 0.25], [0.25, 0.25]],
        segments=[dict(id=0), dict(id=1)],
        courses=[dict(edges=[0, 1])],
    )
    tube = next(course.labelled_tubes(tree))
    assert tube.is_all_triangles
    assert set(tube["branch_id"]) == {0, 1}
    faces = tube.faces.reshape(-1, 4)[:, 1:]
    assert not np.isclose(tube.points[:, 0][faces], 1.0).all(1).any()
    shared = np.intersect1d(faces[tube["branch_id"] == 0], faces[tube["branch_id"] == 1])
    assert len(shared) == 12


def test_ostial_fit_preserves_root_calibre_and_reserves_room_in_a_narrow_groove():
    from types import SimpleNamespace

    import pytest

    from cardioforger.components.ct_mesh import coronary_ostia

    # Distance to a neighboring wall with its closest approach at the middle station.
    wall = SimpleNamespace(distance=SimpleNamespace(EvaluateFunction=lambda q: q[1]))
    points = np.array([[0.0, 6.0, 0.0], [6.0, 2.1, 0.0], [12.0, 6.0, 0.0]])
    curve = np.column_stack((points, [1.2, 2.0, 1.8]))
    old = curve.copy()
    receipt = coronary_ostia.fit_wall_clearance(curve, 2, wall, 0.3, 1.0)
    assert receipt["maximum_radius_reduction_mm"] > 0
    np.testing.assert_array_equal(curve[:, :3], old[:, :3])
    assert np.all(curve[:, 3] >= 1.0)
    for a, b in pairwise(curve):
        stations = np.linspace(a, b, 65)
        assert np.all(stations[:, 1] > stations[:, 3] + 0.3)
    with pytest.raises(ValueError, match="narrower"):
        coronary_ostia.fit_wall_clearance(old, 2, wall, 0.3, 2.0)


def test_ostial_obstacle_classification_keeps_disconnected_passive_cuffs():
    from cardioforger.components.ct_mesh.label_interfaces import arterial_lumen_owner

    cells = np.arange(16).reshape(-1, 4)
    coords = np.tile([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], (4, 1))
    coords[:, 0] += np.repeat(np.arange(4) * 3.0, 4)
    mesh = dict(
        nodes=coords,
        cells=cells,
        labels=np.full(4, 40),
        triangles=cells[:2, :3],
        surface_ids=np.array([175, 178]),
    )
    dual = Dual(cells, len(coords))
    np.testing.assert_array_equal(arterial_lumen_owner(mesh, dual), [175, 178, 0, 0])
    mesh["groups"] = np.array(["heart", "heart", "AO", "PV1"])
    np.testing.assert_array_equal(arterial_lumen_owner(mesh, dual), [175, 178, 175, 0])


def test_one_distal_generation_has_individually_selectable_siblings():
    from copy import deepcopy
    from itertools import count

    from cardioforger.components.ct_mesh import coronary_distal

    class Plane:
        def query(self, p):
            return p[:, 2], np.broadcast_to([0.0, 0.0, 1.0], p.shape)

    donor = dict(line=[[0, 0, 0], [1, 0, 0], [2, 0.2, 0]], radius=[1.0, 0.8, 0.7])
    atlas = dict(sides=[dict(donor_laterals=[[donor]])])
    line = np.column_stack([np.arange(35), np.zeros(35), np.full(35, 2.0)])
    points = np.vstack(
        [
            [-1, 0, 2],
            line,
            line[1:] * [0, 1, 1] + np.array([np.zeros(34), np.arange(1, 35), np.zeros(34)]).T,
        ]
    )
    paths = [[0, 1], list(range(1, 36)), [1, *range(36, 70)]]
    model = dict(
        points_lps_mm=points.tolist(),
        radius_mm=[1.0] * len(points),
        branches=paths,
        branch_radius_mm=[[1.0] * len(path) for path in paths],
        lateral_parents=[],
        bridge=None,
    )

    def generated(seed):
        tree = deepcopy(model)
        coronary_distal.grow([tree], atlas, Plane(), 0.3, 0.2, seed)
        return tree

    tree = generated(7)
    assert tree == generated(7)
    assert tree["points_lps_mm"] != generated(2)["points_lps_mm"]
    assert tree["distal_parents"] == [1, 2]
    for widths in tree["branch_radius_mm"][3:]:
        assert 0 < widths[-1] < widths[0] < 1
    coronary_territories.split_at_takeoffs(tree, 0, count(6))
    by_id = {s["id"]: s for s in tree["segments"]}
    daughters = [s for s in by_id.values() if s["course"].endswith(".b")]
    assert len(daughters) == 2
    for daughter in daughters:
        parent = by_id[daughter["parent"]]
        assert len(parent["children"]) == 2
        assert parent["supplied_leaf_ids"] == sorted(parent["children"])
        assert not daughter["children"]


def test_supplied_volume_follows_daughter_calibre_on_the_same_myocardial_paths():
    grid = pv.ImageData(dimensions=(24, 20, 4)).to_tetrahedra()
    points = grid.points
    cells = grid.cells.reshape(-1, 5)[:, 1:]
    dual = Dual(cells, len(points))
    mesh = dict(
        nodes=points / 1000,
        cells=cells,
        labels=np.full(len(cells), 31),
        triangles=dual.boundary_nodes,
        surface_ids=np.full(len(dual.boundary_nodes), 160),
    )

    def fit(width):
        tree = dict(
            points_lps_mm=[
                [11.5, 10, 5],
                [11.5, 10, 4],
                [7, 10, 4],
                [2, 10, 4],
                [16, 10, 4],
                [21, 10, 4],
            ],
            branches=[[0, 1], [1, 2, 3], [1, 4, 5]],
            branch_radius_mm=[[1.2, 1.2], [width] * 3, [1.0] * 3],
        )
        _, report = coronary_territories.assign(mesh, [tree])
        mass = report["leaf_volume_ml"]
        total = sum(v["LV"] for v in mass.values())
        assert report["assigned_cells"] == len(cells)
        assert tree["segments"][0]["supplied_leaf_ids"] == [1, 2]
        return mass["RM"]["LV"] / total, total

    wide, volume = fit(1.0)
    thin, same_volume = fit(0.25)
    assert 0.4 < wide < 0.6
    assert 0 < thin < 0.15
    np.testing.assert_allclose(volume, same_volume)


def test_tissue_patch_rejoins_across_faces_within_the_same_tree():
    owners = np.array([0, 0, 1, 0, 1, 1, 2], dtype=np.uint8)
    a = np.arange(6)
    b = a + 1
    seedless = coronary_territories.reconnect_territories(
        owners,
        np.ones(7, bool),
        np.array([0] * 6 + [1]),
        a,
        b,
        np.ones(6),
        {0: np.array([0]), 1: np.array([5]), 2: np.array([6])},
    )
    assert seedless == 0
    np.testing.assert_array_equal(owners, [0, 0, 0, 1, 1, 1, 2])


def test_terminal_extension_reaches_uncovered_epicardium_and_tapers():
    from scipy.spatial import cKDTree

    from cardioforger.components.ct_mesh import contract, coronary_reach

    grid = pv.ImageData(dimensions=(36, 18, 3), spacing=(1.5, 1.5, 1.5)).to_tetrahedra()
    x, cells = grid.points, grid.cells.reshape(-1, 5)[:, 1:]
    dual = Dual(cells, len(x))
    patch = dual.boundary_nodes[np.all(x[dual.boundary_nodes, 2] == 3, axis=1)]
    mesh = dict(
        nodes=x / 1000,
        cells=cells,
        labels=np.full(len(cells), 31),
        triangles=patch,
        surface_ids=np.full(len(patch), contract.EPICARDIUM),
    )
    surface = coronary_reach.VentricularSurface(mesh, dual)
    course = np.array([[v, 12.0, 4.0] for v in range(3, 14)])
    widths = np.full(len(course), 0.65)

    class Plane:
        def query(self, points):
            return points[:, 2] - 3, np.broadcast_to([0.0, 0.0, 1.0], points.shape)

    def smooth(points, radii, env, wall, gap):
        return np.column_stack([points, radii])

    result = coronary_reach._extension(
        course,
        widths,
        surface.centres[:, 0] > 26,
        surface,
        (cKDTree(course), widths),
        Plane(),
        0.3,
        0.2,
        smooth,
        None,
    )
    assert result is not None
    np.testing.assert_allclose(result[0, :3], course[-1])
    assert result[-1, 0] > 28
    assert result[-1, 3] < 0.7 * widths[-1]
    assert np.min(result[:, 2] - 3 - result[:, 3] - 0.3) > 0


def test_remote_large_branch_cannot_claim_tissue_beside_a_reachable_artery():
    from cardioforger.components.ct_mesh.coronary_territories import calibre_partition

    # Three equal tissue patches. The remote large artery can reach the middle one.
    distance = np.array([[1.0, 12.0, 28.0], [33.0, 14.0, 8.0]])
    direct = np.array([[1.0, 10.0, 27.0], [30.0, 12.0, 5.0]])
    result = calibre_partition(distance, np.full(3, 1.0), np.array([0.97, 0.03]), direct)
    np.testing.assert_array_equal(result, [0, 0, 1])


def test_coverage_branch_and_continuation_have_separate_supply():
    from itertools import count

    tree = dict(
        branches=[[0, 1], [1, 2, 3], [1, 4], [2, 5]],
        lateral_parents=[],
        distal_parents=[],
        coverage_branches=[dict(host="RM", source=2)],
    )
    coronary_territories.split_at_takeoffs(tree, 0, count(6))
    named = {s["label"]: s for s in tree["segments"]}
    assert named["RM.local"]["parent"] == named["RM.1"]["id"]
    assert set(named["RM.1"]["supplied_leaf_ids"]) == {named["RM.local"]["id"], named["RM.2"]["id"]}


def test_fat_amount_nests_deposits_and_excludes_wall_and_lumen():
    from cardioforger.components.ct_mesh.groove_deposits import deposit

    axes = np.indices((15, 15, 15)) - 7
    distance = np.sqrt((axes**2).sum(axis=0))
    cost = distance - 4
    clearance = np.minimum(distance - 1, axes[2] + 1.5)
    fields = np.zeros(3), 1.0, cost, clearance, axes[0] < 2
    # Avoid symmetry ties in this deliberately small test lattice.
    cost += np.arange(cost.size).reshape(cost.shape) * 1e-9
    previous = np.zeros(cost.size, dtype=bool)
    for volume in (0, 0.030, 0.09):
        asset, _, receipt = deposit(fields, volume)
        occupied = asset["fat_level_mm"] > 0
        assert np.all(~previous | occupied)
        assert np.all(clearance.ravel(order="F")[occupied] > 0)
        np.testing.assert_allclose(receipt["fat_volume_ml"], volume, atol=1e-10)
        previous = occupied


def test_fine_coronary_tree_forks_twice_and_tapers_beyond_its_last_takeoff():
    from itertools import count

    from cardioforger.components.ct_mesh import coronary_course, coronary_distal

    class Plane:
        def query(self, p):
            return p[:, 2], np.broadcast_to([0.0, 0.0, 1.0], p.shape)

    xyz = [[-1, 0, 2], [0, 0, 2]]
    paths = [[0, 1]]
    for direction in (-1, 1):
        first = len(xyz)
        xyz.extend([[x, direction * x, 2] for x in range(1, 46)])
        paths.append([1, *range(first, len(xyz))])
    tree = dict(
        branches=paths,
        branch_radius_mm=[[1.0] * len(path) for path in paths],
        radius_mm=[1.0] * len(xyz),
        points_lps_mm=xyz,
        bridge=None,
        lateral_parents=[],
        distal_parents=[],
    )
    donor = dict(line=[[0, 0, 0], [1, 0, 0], [2, 0.2, 0]], radius=[1.0, 0.8, 0.7])
    coronary_distal.complete_terminals(
        [tree], {"sides": [dict(donor_laterals=[[donor]])]}, Plane(), 0.3, 0.2, 7
    )
    assert any(i >= 3 for i in tree["small_parents"])
    coronary_territories.split_at_takeoffs(tree, 0, count(6))
    for branch, widths, segment in zip(
        tree["branches"], tree["branch_radius_mm"], tree["segments"], strict=True
    ):
        if not segment["children"]:
            assert 0 < widths[-1] <= 0.090001
            assert widths[-1] < widths[0]
            assert tree["radius_mm"][branch[-1]] == widths[-1]
    assert len({s["label"] for s in tree["segments"]}) == len(tree["segments"])
    np.testing.assert_allclose(
        coronary_course.outer_radius({"wall_mm": 0.3, "wall_to_lumen_max_ratio": 0.45}, [1, 0.09]),
        [1.3, 0.1305],
    )
    np.testing.assert_allclose(
        coronary_course.outer_radius({"wall_mm": 0.3}, [1, 0.09]), [1.3, 0.39]
    )


def test_open_venous_wall_and_atrial_material_anchor():
    from cardioforger.components.ct_mesh import coronary_veins

    x = np.array([[a, b, z] for z in (0.0, 1.0) for a, b in ((0.0, 0.0), (4.0, 0.0), (0.0, 4.0))])
    mesh = dict(
        nodes=x / 1000, triangles=np.array([[0, 1, 2], [3, 4, 5]]), surface_ids=np.array([160, 132])
    )
    p = np.array([[1.0, 1.0, -1.0], [1.0, 1.0, 0.0], [1.0, 1.0, 0.5], [1.0, 1.0, 1.0]])
    course = dict(
        points_lps_mm=p,
        outer_radius_mm=np.full(len(p), 0.4),
        external_stations=2,
        drains_to="Right atrium",
    )
    a = coronary_veins.bind(mesh, {"courses": [course]})
    np.testing.assert_array_equal(a["vein_nodes"][-1], [3, 4, 5])
    np.testing.assert_allclose(
        coronary_atlas.move_surface(
            x + 3, a["vein_nodes"], a["vein_weights"], a["vein_local_offset_mm"]
        ),
        p + 3,
    )
    wall = coronary_veins.wall_surface(course)
    assert wall.n_open_edges == 0
    hit, _ = wall.ray_trace([1, 1, -2], [1, 1, 2])
    assert len(hit) == 0
    across, _ = wall.ray_trace([0, 1, 0.25], [2, 1, 0.25])
    np.testing.assert_allclose(np.sort(across[:, 0]), [0.6, 0.66, 1.34, 1.4], atol=1e-5)


def test_joined_coronary_branch_retains_labels_and_communicating_lumen():
    from cardioforger.components.ct_mesh import coronary_course

    tree = {
        "side": "left",
        "points_lps_mm": [
            [-3, 0, 0],
            [-1, 0, 0],
            [0, 0, 0],
            [1, 0, 0],
            [3, 0, 0],
            [0, 1, 0],
            [0, 3, 0],
        ],
        "segments": [{"id": 3}, {"id": 4}, {"id": 5}],
        "branches": [[0, 1, 2], [2, 3, 4], [2, 5, 6]],
        "branch_radius_mm": [[0.6] * 3, [0.6] * 3, [0.48] * 3],
        "courses": [{"edges": [3, 4]}, {"edges": [5]}],
    }
    model = {"wall_mm": 0.18, "trees": [tree]}
    lumen = coronary_course.triangle_surface(model)
    wall = coronary_course.joined_surface(model, tree, wall=True, n_sides=24)
    for surface in (lumen, wall):
        assert set(surface["branch_id"]) == {3, 4, 5}
        assert surface.n_open_edges == 0
        assert np.unique(surface.connectivity()["RegionId"]).tolist() == [0]
    assert len(wall.ray_trace([0, -0.25, 0], [0, 2.7, 0])[0]) == 0
    assert len(wall.ray_trace([-2, 0, 0], [2, 0, 0])[0]) == 0


def test_leave_one_out_refits_every_atlas_distribution(tmp_path, monkeypatch):
    import json

    import pytest

    seen = []

    def load_mesh(path):
        seen.append(path)
        return path

    def marks(case):
        atlas_landmarks = np.arange(27, dtype=float).reshape(9, 3) * (case + 1) / 100
        return np.zeros(3), np.eye(3), 25 + case, atlas_landmarks

    class Envelope:
        def __init__(self, *_):
            pass

        def query(self, line):
            return (line[:, 2],)

    monkeypatch.setattr(coronary_atlas, "read_mesh", load_mesh)
    monkeypatch.setattr(coronary_atlas, "landmarks", marks)
    monkeypatch.setattr(coronary_atlas, "surface_arrays", lambda _: (None,) * 4)
    monkeypatch.setattr(coronary_atlas, "Envelope", Envelope)
    monkeypatch.setattr(coronary_atlas, "warp", lambda _, __, xyz: xyz)

    def tree(case, side):
        path = np.linspace(0.0, 1.0, 12)
        root = [side * 3, 0, 1]

        def branch(a, b, bend):
            points = np.stack((root[0] + path * bend, path * 18, root[2] + np.sin(path * 5)), 1)
            return dict(
                start=a, end=b, points_lps_mm=points.tolist(), radius_mm=[1 + case / 20] * 12
            )

        return dict(
            root_lps_mm=root,
            branches=[branch(0, 1, case), branch(1, 2, case + 1), branch(1, 3, case - 1)],
            side_branches=[branch(2, 4, case + 2)],
        )

    donors = []
    for case in (1, 2, 90):
        path = tmp_path / f"{case}.json"
        path.write_text(
            json.dumps(
                dict(case=case, mask_source="reference", trees=[tree(case, 1), tree(case, -1)])
            )
        )
        donors.append((case, path))
    clean = coronary_atlas.learn(donors[:-1])
    all_cases = coronary_atlas.learn(donors)
    seen.clear()
    folded = coronary_atlas.learn(donors, exclude_case=90)
    assert seen == [1, 2]
    assert folded.pop("fit_provenance") == dict(training_cases=[1, 2], excluded_case=90)
    assert folded == clean
    assert folded["landmarks"] != all_cases["landmarks"]
    assert folded["sides"][0]["donor_radii"] != all_cases["sides"][0]["donor_radii"]
    assert folded["bend_model"] != all_cases["bend_model"]
    with pytest.raises(ValueError, match="absent"):
        coronary_atlas.learn(donors, exclude_case=99)


def test_fixed_seed_batch_refuses_training_target_and_records_failed_seed(tmp_path, monkeypatch):
    import json

    import pytest

    atlas = tmp_path / "atlas.json"
    atlas.write_text(
        json.dumps(
            dict(
                sides=[dict(donors=[2, 3])] * 2,
                fit_provenance=dict(training_cases=[2, 3, 9], excluded_case=7),
            )
        )
    )
    mesh = tmp_path / "mesh.npz"
    mesh.write_bytes(b"pinned mesh")
    output = tmp_path / "generation"
    visited = []

    def generate(_, __, seed):
        visited.append(seed)
        if seed == 4:
            raise ValueError("no clear ostial route")
        return dict(variant=dict(seed=seed, donor=2)), {}, None

    def write(directory, model, *_):
        directory.mkdir()
        (directory / "tree.json").write_text(json.dumps(model))

    monkeypatch.setattr(coronary_atlas, "read_mesh", lambda _: None)
    monkeypatch.setattr(coronary_atlas, "generate", generate)
    monkeypatch.setattr(coronary_atlas, "_write_generation", write)
    with pytest.raises(ValueError, match="requires an atlas refitted"):
        coronary_atlas.generate_fixed_seeds(atlas, mesh, output, target_case=9)
    assert not output.exists()
    result = coronary_atlas.generate_fixed_seeds(atlas, mesh, output, target_case=7)
    assert visited == [2, 4, 7]
    assert result["atlas_excluded_case"] == 7
    assert [(item["seed"], item["status"]) for item in result["candidates"]] == [
        (2, "generated"),
        (4, "refused"),
        (7, "generated"),
    ]
    assert (output / "seed-7/tree.json").is_file()
    assert not (output / "seed-4").exists()
    assert result["candidates"][1]["reason"] == "no clear ostial route"
