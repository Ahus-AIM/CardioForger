"""Surround pad (labels 60/61, face 161): construction, measurements and contract checks."""

import itertools

import numpy as np
import pytest
import torch

from cardioforger.components.ct_mesh import contract as C
from cardioforger.components.ct_mesh import fibres_validation as V
from cardioforger.components.ct_mesh import pad, pad_checks, rebuild
from cardioforger.core.main_model import reference_data_directory
from cardioforger.mechanics.boundary import ContactBoundary

ROOT12 = reference_data_directory() / "prepared/mechanics/case.npz"


def _heart():
    nodes, cells, labels, triangles, ids = V.spheroid_phantom(700, 4)
    labels = np.where(labels == 34, 37, labels)  # the ring as the mitral ring (height landmark)
    return C.CandidateMesh(
        nodes, cells, labels, triangles, ids, np.tile(np.eye(3), (len(cells), 1, 1))
    )


@pytest.fixture(scope="module")
def built():
    heart = _heart()
    return heart, pad.build_pad(heart)


def _check(report, name):
    return report[name]


# ----------------------------------------------------------------------------- prism split
@pytest.mark.parametrize("order", list(itertools.permutations(range(4)))[::5])
def test_prism_split_is_conforming_for_any_vertex_numbering(order):
    # two inner triangles sharing an edge, numbered in every relative order; outer copies +4
    inner = np.array([[0, 1, 2], [1, 3, 2]])
    inner = np.array(order)[inner]
    x = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], float)
    points = np.zeros((8, 3))
    points[np.array(order)] = x
    points[np.array(order) + 4] = x + np.array([0, 0, 1.0])
    cells, _ = pad.prism_tetrahedra(inner, 4)
    cells, volume = pad._orient(points, cells)
    assert (volume > 0).all() and abs(volume.sum() - 1.0) < 1e-12  # two half-unit prisms
    faces = cells[:, [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]].reshape(-1, 3)
    _, count = np.unique(np.sort(faces, axis=1), axis=0, return_counts=True)
    # conforming: 2 inner + 2 outer + 4 side quads x 2 triangles; a clashing diagonal adds faces
    assert (count == 1).sum() == 12 and count.max() == 2


# ----------------------------------------------------------------------------- criterion
def _sphere(points, radius):
    from scipy.spatial import ConvexHull

    p = points / np.linalg.norm(points, axis=1, keepdims=True) * radius
    hull = ConvexHull(p)
    t = hull.simplices.copy()
    flip = (np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]]) * p[t].mean(1)).sum(1) < 0
    t[flip] = t[flip][:, [0, 2, 1]]
    return p, t


def test_numpy_contact_criterion_matches_the_solver_class():
    rng = np.random.default_rng(1)
    pm, tm = _sphere(rng.normal(size=(300, 3)), 0.05)
    ps, ts = _sphere(rng.normal(size=(60, 3)), 0.0503)
    ts = ts[ps[ts].mean(1)[:, 2] > -0.01]  # a cap: the rest of the master has no slave
    nodes = np.vstack([pm, ps])
    master, slave = tm, ts + len(pm)
    boundary = ContactBoundary(
        torch.as_tensor(nodes), torch.as_tensor(master), torch.as_tensor(slave)
    )
    solver = (boundary.matches >= 0).numpy()
    mine, gap = pad_checks.contact_matches(nodes, master, slave)
    assert solver.any() and not solver.all()
    assert np.array_equal(solver, mine >= 0)
    assert np.array_equal(boundary.matches.numpy(), mine)  # the same first accepted slave
    assert np.isfinite(gap[mine >= 0]).all() and np.isnan(gap[mine < 0]).all()
    assert np.nanmax(np.abs(gap)) <= pad_checks.MAX_DISTANCE


def test_contact_gap_is_signed_along_the_master_normal():
    x = np.array([[0, 0, 0], [0.01, 0, 0], [0, 0.01, 0], [0, 0, 0.002], [0.02, 0, 0.002],
                  [0, 0.02, 0.002]], float)  # fmt: skip
    master, slave = np.array([[0, 1, 2]]), np.array([[3, 4, 5]])  # both normals +z
    match, gap = pad_checks.contact_matches(x, master, slave)
    assert (match == 0).any() and np.allclose(gap[match == 0], 0.002)
    x[3:, 2] = -0.002
    assert np.allclose(pad_checks.contact_matches(x, master, slave)[1][match == 0], -0.002)
    far = x.copy()
    far[3:, 2] = 0.02  # beyond the 8 mm search distance
    assert (pad_checks.contact_matches(far, master, slave)[0] == -1).all()
    reversed_slave = slave[:, [0, 2, 1]]  # slave facing the master: no match (positive cosine)
    assert (pad_checks.contact_matches(x, master, reversed_slave)[0] == -1).all()


def test_epicardial_master_keeps_only_chamber_faces():
    heart = _heart()
    labels = heart.labels.copy()
    labels[labels == 31] = 40  # a vessel wall in the same place: the faces are not epicardium
    none = pad_checks.epicardial_master(
        heart.nodes, heart.cells, labels, heart.triangles, heart.surface_ids
    )
    some = pad_checks.epicardial_master(
        heart.nodes, heart.cells, heart.labels, heart.triangles, heart.surface_ids
    )
    assert len(none) == 0 and len(some) > 100


def test_overlap_depth_of_a_cell_inside_the_heart():
    nodes = np.array(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0.1, 0.1, 0.1], [0.4, 0.1, 0.1],
         [0.1, 0.4, 0.1], [0.1, 0.1, 0.4]], float
    )  # fmt: skip
    cells = np.array([[0, 1, 2, 3], [4, 5, 6, 7]])
    labels = np.array([31, 60])
    result = pad_checks.pad_heart_overlap(nodes, cells, labels, (60, 61))
    assert result["fraction_inside_heart"] == 1.0
    assert 0.05 < result["max_depth_m"] < 0.3  # inside the unit tetrahedron, well below its faces
    far = nodes.copy()
    far[4:] += 2.0
    assert pad_checks.pad_heart_overlap(far, cells, labels, (60, 61))["fraction_inside_heart"] == 0


# ----------------------------------------------------------------------------- builder
def test_pad_is_a_separate_body_with_the_root12_structure(built):
    heart, result = built
    mesh, n0 = result.mesh, len(heart.nodes)
    assert np.array_equal(mesh.nodes[:n0], heart.nodes)
    assert np.array_equal(mesh.cells[: len(heart.cells)], heart.cells)
    new = np.arange(len(heart.cells), len(mesh.cells))
    assert set(mesh.labels[new]) == {60, 61}
    assert mesh.cells[new].min() >= n0  # no node shared with the heart
    assert (mesh.surface_ids == 161).sum() == result.record["pad"]["inner_triangles"]
    assert len(mesh.cells[new]) == 3 * result.record["pad"]["inner_triangles"]
    assert np.allclose(mesh.basis[new], np.eye(3))
    ratio, lowest, _ = C.element_quality(mesh.nodes, mesh.cells[new])
    assert ratio.min() >= 0.08 and lowest.min() >= 6.0


def test_pad_thickness_and_height_split(built):
    _, result = built
    report = C.check_mesh(result.mesh, stage="case")
    thickness = report["pad_thickness"].numbers["thickness_mm_percentiles_5_50_95_100"]
    assert 14.0 < thickness[1] < 15.5
    split = report["pad_height_split"].numbers
    assert split["agreement_fraction"] == 1.0
    assert split["label_60_height_min"] >= 0.5 > split["label_61_height_max"]


def test_fixed_nodes_follow_the_root12_rule(built):
    heart, result = built
    mesh = result.mesh
    fixed = (mesh.markers & 7) == 7
    inner = np.unique(mesh.triangles[mesh.surface_ids == 161])
    pad_nodes = np.arange(len(heart.nodes), len(mesh.nodes))
    assert not fixed[inner].any()
    assert fixed[pad_nodes].sum() == result.record["pad"]["fixed_pad_nodes"] > 0
    assert not fixed[: len(heart.nodes)].any()  # the phantom has no vessel ends
    ends = np.array([0, 5, 9])
    again = pad.build_pad(
        C.CandidateMesh(**{**heart.__dict__, "vessel_end_nodes": ends}), pad.PadParameters()
    ).mesh
    assert ((again.markers[ends] & 7) == 7).all()


def test_contract_pad_checks_pass_on_a_built_pad(built):
    _, result = built
    report = C.check_mesh(result.mesh, stage="case")
    for name in (
        "pad_inner_face",
        "pad_nodes_separate",
        "pad_fixed_nodes",
        "pad_heart_overlap",
        "pad_contact_gap",
        "pad_pair_gaps",
        "pad_contact_coverage",
        "pad_height_split",
        "surface_161_pad_face",
    ):
        assert _check(report, name).status == C.PASS, _check(report, name).message
    zones = report["pad_contact_coverage_zones"]
    assert zones.status == C.INFO and zones.numbers["coverage_outside_zones"] > 0.95
    assert report["labels_allowed"].status == C.PASS
    assert not {60, 61} & set(report["labels_required_present"].numbers["missing"])


def test_contract_pad_checks_detect_defects(built):
    _, result = built
    mesh = result.mesh
    n0 = int(mesh.cells[mesh.labels < 60].max()) + 1
    pad_cell = int(np.flatnonzero(mesh.labels >= 60)[0])

    def run(**changes):
        return C.check_mesh(C.CandidateMesh(**{**mesh.__dict__, **changes}), stage="case")

    shared = mesh.cells.copy()
    shared[pad_cell, 0] = 0  # a heart node inside a pad cell
    assert run(cells=shared)["pad_nodes_separate"].status == C.FAIL
    markers = mesh.markers.copy()
    markers[np.flatnonzero((markers & 7) == 7)[0]] = 0
    assert run(markers=markers)["pad_fixed_nodes"].status == C.FAIL
    markers = mesh.markers.copy()
    markers[np.unique(mesh.triangles[mesh.surface_ids == 161])[0]] = 7
    assert run(markers=markers)["pad_fixed_nodes"].status == C.FAIL
    pushed = mesh.nodes.copy()
    toward = mesh.nodes[:n0].mean(0) - pushed[n0:]
    pushed[n0:] += (
        0.005 * toward / np.linalg.norm(toward, axis=1, keepdims=True)
    )  # 5 mm into the wall
    assert run(nodes=pushed)["pad_heart_overlap"].status == C.FAIL
    hovering = mesh.nodes.copy()
    inner = np.unique(mesh.triangles[mesh.surface_ids == 161])
    normal_shift = (hovering[inner] - hovering[:n0].mean(0)) * 0.12  # ~6 mm out for a 50 mm radius
    hovering[inner] += normal_shift
    assert run(nodes=hovering)["pad_pair_gaps"].status == C.FAIL
    triangles = mesh.triangles.copy()
    first = np.flatnonzero(mesh.surface_ids == 161)[0]
    triangles[first] = triangles[first][[0, 2, 1]]
    assert run(triangles=triangles)["pad_inner_face"].status == C.FAIL


def test_case_stage_needs_the_pad(built):
    heart, _ = built
    report = C.check_mesh(heart, stage="case")
    assert report["pad_present"].status == C.FAIL
    assert report["surface_161_pad_face"].status == C.FAIL
    assert C.check_mesh(heart, stage="candidate")["surface_161_pad_face"].status == C.UNKNOWN


def test_pad_refuses_a_mesh_that_has_one(built):
    _, result = built
    with pytest.raises(ValueError, match="already has pad"):
        pad.build_pad(result.mesh)


def test_landmarks_need_the_mitral_ring():
    heart = _heart()
    labels = np.where(heart.labels == 37, 34, heart.labels)
    with pytest.raises(ValueError, match="mitral ring"):
        pad.build_pad(C.CandidateMesh(**{**heart.__dict__, "labels": labels}))


# ----------------------------------------------------------------------------- reference


def test_contact_pairs_carry_barycentric_hit_points_and_gap_statistics():
    x = np.array(
        [[0, 0, 0], [0.01, 0, 0], [0, 0.01, 0], [0, 0, 0.002], [0.02, 0, 0.002], [0, 0.02, 0.002]],
        float,
    )  # fmt: skip
    master, slave = np.array([[0, 1, 2]]), np.array([[3, 4, 5]])
    table = pad_checks.contact_pairs(x, master, slave)
    assert len(table["gap"]) and np.allclose(table["gap"], 0.002)
    assert np.allclose(table["barycentric"].sum(1), 1)
    point = np.einsum("qi,ic->qc", pad_checks.SHAPE, x[:3])[table["slot"]]
    hit = point + table["gap"][:, None] * np.array([0, 0, 1.0])
    rebuilt = np.einsum("qi,ic->qc", table["barycentric"], x[3:])
    assert np.allclose(rebuilt, hit)
    stats = pad_checks.gap_statistics(x, master, slave)
    assert stats["pairs"] == len(table["gap"]) and abs(stats["abs_gap_mm_median"] - 2.0) < 1e-9
    fixed = np.zeros(len(x), bool)
    fixed[1] = True  # the only master face carries a fixed node: the solver drops it
    assert pad_checks.gap_statistics(x, master, slave, fixed)["pairs"] == 0


def test_the_fit_makes_the_inner_face_hug_the_master(built):
    _, result = built
    fit = result.record["fit"]
    assert fit[-1]["median_abs_gap_mm"] < 0.6 * fit[0]["median_abs_gap_mm"]
    assert result.record["gap_pruning"][-1]["triangles_removed"] == 0


# ----------------------------------------------------------------------------- refinement
def _grid_surface(n=5):
    """A flat triangulated square (n x n vertices), winding +z."""
    xs, ys = np.meshgrid(np.arange(n, dtype=float), np.arange(n, dtype=float))
    points = np.stack([xs.ravel(), ys.ravel(), np.zeros(n * n)], 1)
    tri = []
    for i in range(n - 1):
        for j in range(n - 1):
            a, b, c, d = j * n + i, j * n + i + 1, (j + 1) * n + i, (j + 1) * n + i + 1
            tri += [[a, b, d], [a, d, c]]
    return points, np.array(tri)


@pytest.mark.parametrize("marked_ids", [[0], [3, 9], list(range(0, 32, 3)), list(range(32))])
def test_refine_marked_is_conforming_and_keeps_area_and_winding(marked_ids):
    points, tri = _grid_surface()
    marked = np.zeros(len(tri), bool)
    marked[marked_ids] = True
    new_points, new_tri, parent = pad.refine_marked(points, tri, marked)
    assert len(new_tri) > len(tri) and (parent[: len(parent)] >= 0).all()
    normal, area = pad_checks.triangle_normals(new_points, new_tri)
    assert abs(area.sum() - 16.0) < 1e-9 and (normal[:, 2] > 0.999).all()
    # no hanging node: every interior edge is shared by exactly two triangles
    e = np.sort(np.concatenate([new_tri[:, [0, 1]], new_tri[:, [1, 2]], new_tri[:, [2, 0]]]), 1)
    _, count = np.unique(e, axis=0, return_counts=True)
    assert count.max() == 2 and (count == 1).sum() == 16  # the 16 boundary edges are unsplit
    assert (parent[marked_ids] >= 0).all() and set(marked_ids) <= set(parent.tolist())


def test_refine_marked_without_marks_changes_nothing():
    points, tri = _grid_surface(3)
    new_points, new_tri, _ = pad.refine_marked(points, tri, np.zeros(len(tri), bool))
    assert np.array_equal(new_points, points) and np.array_equal(new_tri, tri)


def test_taper_limits_the_thickness_slope_and_only_lowers():
    points, tri = _grid_surface(6)
    points = points * 0.003  # 3 mm edges
    params = pad.PadParameters(taper_slope=1.0)
    scale = np.ones(len(points))
    scale[14] = 0.2  # a thinned vertex among full-thickness neighbors
    out = pad._taper(scale, points, tri, params)
    assert (out <= scale + 1e-15).all() and out[14] == 0.2
    e = np.unique(
        np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), 1), axis=0
    )
    step = np.abs(out[e[:, 0]] - out[e[:, 1]]) * params.thickness_m
    assert (step <= np.linalg.norm(points[e[:, 0]] - points[e[:, 1]], axis=1) * 1.0 + 1e-12).all()
    assert out.min() == 0.2 and out.max() == 1.0 and (out < 1.0).sum() > 1


@pytest.fixture(scope="module")
def built_refined():
    heart = _heart()
    params = pad.PadParameters(
        refine_rounds=2, taper_slope=1.0, guard_rounds=3, order_by_degree=True
    )
    legacy = pad.PadParameters(
        refine_rounds=0,
        failure_refine_rounds=0,
        taper_slope=0.0,
        guard_rounds=0,
        order_by_degree=False,
        min_cell_ratio=0.08,
        min_cell_dihedral_deg=6.0,
        min_island_triangles=6,
    )
    return heart, pad.build_pad(heart, params), pad.build_pad(heart, legacy)


def test_refined_pad_keeps_the_contract_and_the_contact_coverage(built_refined):
    _, result, plain = built_refined
    mesh = result.mesh
    assert result.record["refine"] and result.record["guard"][-1]["problem_prisms"] == 0
    measures = pad_checks.measure_pad(
        mesh.nodes, mesh.cells, mesh.labels, mesh.triangles, mesh.surface_ids, mesh.markers
    )
    reference = pad_checks.measure_pad(
        plain.mesh.nodes,
        plain.mesh.cells,
        plain.mesh.labels,
        plain.mesh.triangles,
        plain.mesh.surface_ids,
        plain.mesh.markers,
    )
    assert measures["contact"]["coverage_area_fraction"] >= max(
        0.95, reference["contact"]["coverage_area_fraction"] - 1e-9
    )
    face = measures["inner_face"]
    assert face["triangles"] == face["single_cell_faces"] == face["normal_points_into_owner"]
    assert measures["nodes"]["shared_with_heart"] == 0
    assert (
        measures["pair_gaps"]["abs_gap_mm_p99"] <= reference["pair_gaps"]["abs_gap_mm_p99"] + 1e-9
    )


def test_guard_leaves_no_pad_cell_below_the_contract_floors(built_refined):
    _, result, _ = built_refined
    mesh = result.mesh
    pad_cells = np.isin(mesh.labels, pad.PAD_LABELS)
    ratio, lowest, _ = C.element_quality(mesh.nodes, mesh.cells[pad_cells])
    assert (ratio >= 0.04).all() and (lowest >= 4.0).all()
    assert (ratio >= pad.PadParameters().min_cell_ratio).all()
    assert (lowest >= pad.PadParameters().min_cell_dihedral_deg).all()


def test_guard_acts_on_a_defect_that_appears_after_pruning(monkeypatch):
    heart = _heart()
    calls = {"n": 0}
    real = pad._folded_prisms

    def fold_first_prism_once(built, points, n0):
        calls["n"] += 1
        found = real(built, points, n0)
        return np.union1d(found, [0]) if calls["n"] == 2 else found

    # with no trimming round the loop calls it once; the guard's first call is the second
    params = pad.PadParameters(guard_rounds=2, trim_rounds=0)
    monkeypatch.setattr(pad, "_folded_prisms", fold_first_prism_once)
    result = pad.build_pad(heart, params)
    guard = result.record["guard"]
    assert guard[0]["problem_prisms"] >= 1 and guard[-1]["problem_prisms"] == 0


# ----------------------------------------------------------------------------- node support
def test_ranked_prism_split_is_conforming_and_gives_the_tip_the_most_cells():
    # a fan of three triangles around vertex 0 plus a tip vertex 4 (one triangle (1, 2, 4)):
    # numbering puts the tip last, so by index it would be in one tetrahedron only
    x = np.array([[0, 0, 0], [1, 0, 0], [0.5, 1, 0], [-0.5, 1, 0], [1.5, 1, 0]], float)
    tri = np.array([[0, 1, 2], [0, 2, 3], [1, 4, 2]])
    degree = np.bincount(tri.ravel())
    rank = np.argsort(np.argsort(degree * 6 + np.arange(5)))
    points = np.vstack([x, x + np.array([0, 0, 1.0])])
    for chosen in (None, rank):
        cells, _ = pad.prism_tetrahedra(tri, 5, chosen)
        cells, volume = pad._orient(points, cells)
        assert (volume > 0).all() and abs(volume.sum() - 1.5) < 1e-12  # unit-height prisms
        faces = cells[:, [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]].reshape(-1, 3)
        _, count = np.unique(np.sort(faces, axis=1), axis=0, return_counts=True)
        assert count.max() == 2
        held = np.bincount(cells[:, :].ravel(), minlength=10)
        if chosen is None:
            assert held[4] == 1  # the highest-numbered tip: one tetrahedron
        else:
            assert held[4] >= 2 and held[[0, 1, 2, 3, 4]].min() >= 2


def test_pad_nodes_are_held_by_several_cells_and_the_support_is_measured(built_refined):
    _, result, _ = built_refined
    mesh = result.mesh
    support = pad_checks.node_support(
        mesh.nodes, mesh.cells, mesh.labels, mesh.triangles, mesh.surface_ids, mesh.markers
    )
    assert support["free_nodes"] > 0 and support["volume_fraction_min"] > 0
    assert support["cells_per_node_at_most_2"] == 0


def test_weak_node_guard_removes_the_prisms_of_a_weak_node():
    heart = _heart()
    plain = pad.build_pad(heart, pad.PadParameters(guard_rounds=1))
    params = pad.PadParameters(guard_rounds=8, min_node_triangles=2, min_node_volume=0.12)
    guarded = pad.build_pad(heart, params)
    assert guarded.record["guard"][-1]["weak_nodes"] == 0
    assert len(guarded.mesh.cells) <= len(plain.mesh.cells)
    nodes = pad_checks.node_support(
        guarded.mesh.nodes,
        guarded.mesh.cells,
        guarded.mesh.labels,
        guarded.mesh.triangles,
        guarded.mesh.surface_ids,
        guarded.mesh.markers,
    )
    assert nodes["degree_one"] == 0 and nodes["volume_fraction_min"] >= 0.12 - 1e-9


def test_small_islands_are_dropped_by_area_as_well_as_by_triangle_count():
    # a 4-triangle fan of 1 mm edges (area 2 mm2) and a 4-triangle fan of 20 mm edges
    def fan(scale, origin):
        p = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]], float)
        t = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 1]])
        return p * scale + origin, t

    pa, ta = fan(1e-3, np.zeros(3))
    pb, tb = fan(2e-2, np.array([1.0, 0, 0]))
    points = np.vstack([pa, pb])
    triangles = np.vstack([ta, tb + len(pa)])
    params = pad.PadParameters(min_island_triangles=3, min_island_area_m2=1.6e-4)
    kept = pad._drop_islands(points, triangles, params)
    assert len(kept) == 4 and kept.min() >= len(pa)
    loose = pad.PadParameters(min_island_triangles=3, min_island_area_m2=0.0)
    assert len(pad._drop_islands(points, triangles, loose)) == 8


def test_node_support_verdict_names_the_violated_limits():
    t = pad_checks.THRESHOLDS
    good = {
        "cells_per_node_at_most_2": 0,
        "volume_fraction_min": t["node_volume_fraction_min"],
        "volume_fraction_p5": t["node_volume_fraction_p5_min"],
        "outer_distance_mm_p5": t["node_outer_distance_p5_min_mm"],
    }
    assert pad_checks.node_support_verdict(good) == {}
    bad = {
        **good,
        "cells_per_node_at_most_2": 3,
        "volume_fraction_min": 0.01,
        "outer_distance_mm_p5": 1.0,
    }
    assert set(pad_checks.node_support_verdict(bad)) == {
        "node_cells_min",
        "node_volume_fraction_min",
        "node_outer_distance_p5_min_mm",
    }


def test_the_build_records_its_node_support_and_the_verdict(built):
    _, result = built
    record = result.record
    support = record["node_support"]
    assert support["free_nodes"] > 0 and support["cells_per_node_at_most_2"] == 0
    assert support["outer_distance_mm_p5"] > 0 and support["volume_fraction_min"] > 0
    assert record["node_support_failed"] == pad_checks.node_support_verdict(support)


def test_coverage_ladder_stops_at_the_first_build_that_reaches_the_target():
    heart = _heart()
    cheap = {"refine_rounds": 0, "failure_refine_rounds": 0, "guard_rounds": 1}
    reached = pad.build_pad(
        heart, pad.PadParameters(coverage_ladder=(2, 3), coverage_target=0.0, **cheap)
    )
    assert [a["max_thinnings"] for a in reached.record["floor_ladder"]] == [2]
    assert reached.record["parameters"]["max_thinnings"] == 2
    never = pad.build_pad(
        heart, pad.PadParameters(coverage_ladder=(2, 3), coverage_target=1.5, **cheap)
    )
    ladder = never.record["floor_ladder"]
    assert [a["max_thinnings"] for a in ladder] == [2, 3]
    assert ladder[0]["thickness_floor_mm"] > ladder[1]["thickness_floor_mm"]
    assert all(row["seconds"] > 0 for row in ladder)
    assert never.record["seconds"] == sum(row["seconds"] for row in ladder)
    assert never.record["parameters"]["max_thinnings"] == 3  # the last build stays
    plain = pad.build_pad(heart, pad.PadParameters(coverage_ladder=(), **cheap))
    assert "floor_ladder" not in plain.record


def _box(origin, size=0.02):
    corners = np.array([[x, y, z] for z in (0, 1) for y in (0, 1) for x in (0, 1)], float)
    tets = np.array(
        [[0, 1, 3, 7], [0, 3, 2, 7], [0, 2, 6, 7], [0, 6, 4, 7], [0, 4, 5, 7], [0, 5, 1, 7]]
    )
    return origin + corners * size, tets


def test_free_path_finds_the_wall_that_faces_back_across_a_gap():
    a_nodes, a_cells = _box(np.zeros(3))
    b_nodes, b_cells = _box(np.array([0.0, 0.0, 0.025]))  # 5 mm above the top of box a
    nodes = np.vstack([a_nodes, b_nodes])
    cells = np.vstack([a_cells, b_cells + len(a_nodes)])
    labels = np.full(len(cells), 30)
    faces = pad_checks._boundary_faces(cells)
    # wind outward
    tri = nodes[faces]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    owner_node = np.array(
        [
            cells[(cells == f[0]).any(1) & (cells == f[1]).any(1) & (cells == f[2]).any(1)][0].sum()
            - f.sum()
            for f in faces
        ]
    )
    inward = ((nodes[owner_node] - tri[:, 0]) * normal).sum(1) > 0
    faces = np.where(inward[:, None], faces[:, [0, 2, 1]], faces)
    free = pad_checks.free_path(nodes, cells, labels, faces, reach=0.03)
    pieces = pad_checks.free_path(
        nodes, cells, labels, faces, reach=0.03, faces_per_call=3, chunk=40
    )
    assert np.array_equal(free, pieces)  # chunks of faces give the same distances
    normal, _ = pad_checks.triangle_normals(nodes, faces)
    up = normal[:, 2] > 0.9
    top_of_a = up & (nodes[faces][:, :, 2].max(1) < 0.021)
    top_of_b = up & (nodes[faces][:, :, 2].min(1) > 0.044)
    down = normal[:, 2] < -0.9
    assert top_of_a.any() and top_of_b.any()
    assert np.allclose(free[top_of_a], 0.005, atol=5e-4)  # the bottom of box b, 5 mm away
    assert np.isinf(free[top_of_b]).all()  # nothing above box b
    assert np.isinf(free[down & (nodes[faces][:, :, 2].max(1) < 0.001)]).all()
    sides = np.abs(normal[:, 2]) < 0.1
    assert np.isinf(free[sides]).all()

    fat_labels = labels.copy()
    fat_labels[len(a_cells) :] = C.FAT
    free_with_fat = pad_checks.free_path(nodes, cells, fat_labels, faces[top_of_a], reach=0.03)
    assert np.isinf(free_with_fat).all()


def test_the_build_reports_the_sulcus_faces_it_leaves_without_pad(built):
    _, result = built
    sulcus = result.record["sulcus"]
    assert sulcus["width_mm"] == pytest.approx(pad.PadParameters().sulcus_width_m * 1e3)
    assert 0 <= sulcus["area_fraction"] < 0.5
    mesh = result.mesh
    measures = pad_checks.measure_pad(
        mesh.nodes, mesh.cells, mesh.labels, mesh.triangles, mesh.surface_ids, mesh.markers
    )
    # the contract numbers are those of the open faces; the coverage of all faces is reported too
    assert measures["contact_with_sulci"] <= measures["contact"]["coverage_area_fraction"] + 1e-12
    assert measures["master_faces"] <= measures["master_faces_epicardial"]


# ----------------------------------------------------------------------------- build-time pair gaps
def _arrays(mesh):
    return (mesh.nodes, mesh.cells, mesh.labels, mesh.triangles, mesh.surface_ids, mesh.markers)


def _standoff_patch(mesh, standoff_m=0.006, radius_m=0.012):
    """The pad's inner face lifted off the wall around one of its nodes only (a bridge)."""
    nodes = mesh.nodes.copy()
    inner = np.unique(mesh.triangles[mesh.surface_ids == 161])
    centre = nodes[inner[0]]
    near = inner[np.linalg.norm(nodes[inner] - centre, axis=1) < radius_m]
    outward = nodes[near] - nodes[np.unique(mesh.cells[mesh.labels < 60])].mean(0)
    nodes[near] += standoff_m * outward / np.linalg.norm(outward, axis=1, keepdims=True)
    return C.CandidateMesh(**{**mesh.__dict__, "nodes": nodes})


def test_the_pair_gap_report_of_a_hugging_pad_is_the_contracts_and_passes(built):
    _, result = built
    report = pad_checks.pair_gap_report(*_arrays(result.mesh))
    measured = pad_checks.measure_pad(*_arrays(result.mesh)[:5], result.mesh.markers)["pair_gaps"]
    assert report["statistic"]["abs_gap_mm_p99_9"] == measured["abs_gap_mm_p99_9"]
    assert report["statistic"]["pairs"] == measured["pairs"]
    assert report["exceeded"] == {} and report["patches"] == []
    assert set(report["limits"]) == {limit for _, limit in pad_checks.PAIR_GAP_LIMITS}
    assert all(report["limits"][k] == pad_checks.THRESHOLDS[k] for k in report["limits"])


def test_a_standoff_patch_is_refused_with_its_size_and_place(built):
    _, result = built
    mesh = _standoff_patch(result.mesh)
    report = pad_checks.pair_gap_report(*_arrays(mesh))
    assert report["exceeded"], report["statistic"]
    patch = report["patches"][0]
    assert patch["pairs"] >= 10 and 5 < patch["extent_mm"] < 40
    assert patch["standoff_mm_mean_max"][0] > 4 and patch["region"]
    # the contract refuses the same mesh with the same verdict
    assert C.check_mesh(mesh, stage="case")["pad_pair_gaps"].status == C.FAIL
    error = rebuild.PadPairGapError(report)
    assert error.gate == "pad_pair_gaps" and error.numbers is report
    assert "patch" in str(error) and f"{patch['pairs']} pairs over" in str(error)
    detail = rebuild.error_detail(error)
    assert detail["gate"] == "pad_pair_gaps" and detail["numbers"]["patches"]


def test_the_pair_gap_report_reads_the_stages_pad_mesh_and_is_json(built, tmp_path):
    import json

    _, result = built
    m = result.mesh
    path = tmp_path / "pad_mesh.npz"
    np.savez_compressed(
        path, nodes=m.nodes, cells=m.cells, labels=m.labels, triangles=m.triangles,
        surface_ids=m.surface_ids, markers=m.markers,
    )  # fmt: skip
    clean = pad_checks.pair_gap_report_of_file(path)
    assert clean["exceeded"] == {} and clean["statistic"]["pairs"] > 0
    np.savez_compressed(
        path, nodes=_standoff_patch(m).nodes, cells=m.cells, labels=m.labels,
        triangles=m.triangles, surface_ids=m.surface_ids, markers=m.markers,
    )  # fmt: skip
    json.dumps(pad_checks.pair_gap_report_of_file(path))  # what the stage receipt stores


def test_the_wall_region_names_the_grooves():
    assert "left atrioventricular groove" in pad_checks._wall_region({31: 0.4, 33: 0.6})
    assert "right atrial wall" in pad_checks._wall_region({32: 1.0})


def test_free_path_in_chunks_equals_all_faces_at_once_on_a_pad_phantom(built):
    heart, _ = built
    epicardial = pad_checks.epicardial_master(
        heart.nodes, heart.cells, heart.labels, heart.triangles, heart.surface_ids
    )
    once = pad_checks.free_path(
        heart.nodes, heart.cells, heart.labels, epicardial, faces_per_call=10**9
    )
    pieces = pad_checks.free_path(
        heart.nodes, heart.cells, heart.labels, epicardial, faces_per_call=37
    )
    assert np.array_equal(once, pieces)


# ----------------------------------------------------------------------------- named pad rules
def test_the_rules_name_the_master_faces_of_the_gap_pruning():
    every, open_ = np.array([[0, 1, 2], [3, 4, 5]]), np.array([[0, 1, 2]])
    assert pad.DEFAULT_PAD_RULE == "open-faces-v1" == pad.PadParameters().rule
    assert pad.pruning_master("open-faces-v1", every, open_) is open_
    assert pad.pruning_master("all-faces-v2", every, open_) is every
    with pytest.raises(ValueError, match="unknown pad rule"):
        pad.pruning_master("v3", every, open_)


def _lip_over_a_groove_floor():
    """A groove floor face (z = 0) under a lip plate (z = 6 mm) that overhangs it, and the pad's
    inner face seated on the lip: it is 6 mm in front of the floor, 0 in front of the lip."""
    mm = 1e-3
    floor_nodes = [[0, 0, 0], [10, 0, 0], [0, 10, 0]]  # a sulcus face
    lip_nodes = [[-10, -10, 6], [30, -10, 6], [-10, 30, 6]]  # an open face
    nodes = np.array([*floor_nodes, *lip_nodes, *lip_nodes], float) * mm  # then the pad's face
    floor, lip, inner = np.array([[0, 1, 2]]), np.array([[3, 4, 5]]), np.array([[6, 7, 8]])
    return nodes, floor, lip, inner


def test_a_groove_lip_overhang_is_left_by_the_open_faces_rule_and_removed_by_the_all_faces_rule():
    nodes, floor, lip, inner = _lip_over_a_groove_floor()
    every, open_ = np.vstack([lip, floor]), lip
    old = pad.far_triangles(nodes, pad.pruning_master("open-faces-v1", every, open_), inner, 0.004)
    new = pad.far_triangles(nodes, pad.pruning_master("all-faces-v2", every, open_), inner, 0.004)
    assert len(old) == 0 and list(new) == [0]
    # the statistic of the contract sees the pairs the old rule leaves
    stats = pad_checks.gap_statistics(nodes, every, inner)
    assert stats["pairs_above_4mm"] > 0 and stats["abs_gap_mm_max"] == pytest.approx(6.0)


def test_a_mesh_without_sulcus_faces_gets_the_same_pad_from_both_rules():
    heart = _heart()
    old = pad.build_pad(heart, pad.PadParameters(rule="open-faces-v1"))
    new = pad.build_pad(heart, pad.PadParameters(rule="all-faces-v2"))
    assert old.record["sulcus"]["faces"] == 0 and new.record["sulcus"]["faces"] == 0
    assert old.record["rule"] == "open-faces-v1" and new.record["rule"] == "all-faces-v2"
    for name in ("nodes", "cells", "labels", "triangles", "surface_ids", "markers"):
        assert np.array_equal(getattr(old.mesh, name), getattr(new.mesh, name)), name


def test_an_unknown_pad_rule_is_refused_by_name():
    with pytest.raises(ValueError, match="unknown pad rule 'v9'"):
        pad.build_pad(_heart(), pad.PadParameters(rule="v9"))
