"""The pad build makes what is common to its variants once: results equal the separate builds.

The coverage ladder builds the pad for several thickness floors on one heart; the surface fit and
the heart's search structures do not depend on the floor, and every trim and guard round samples
the same heart. These tests keep each shared piece equal to the unshared computation.
"""

import numpy as np
import pytest
from scipy.spatial import cKDTree

from cardioforger.components.ct_mesh import contract as C
from cardioforger.components.ct_mesh import fibres_validation as V
from cardioforger.components.ct_mesh import pad, pad_checks


def _heart():
    nodes, cells, labels, triangles, ids = V.spheroid_phantom(700, 4)
    labels = np.where(labels == 34, 37, labels)
    return C.CandidateMesh(
        nodes, cells, labels, triangles, ids, np.tile(np.eye(3), (len(cells), 1, 1))
    )


def _same(first, second):
    assert first.mesh.nodes.tobytes() == second.mesh.nodes.tobytes()
    for name in ("cells", "labels", "triangles", "surface_ids", "markers", "basis"):
        a, b = getattr(first.mesh, name), getattr(second.mesh, name)
        assert a.dtype == b.dtype and np.array_equal(a, b), name


def _without_seconds(record):
    return {k: v for k, v in record.items() if k not in ("seconds", "floor_ladder")}


def test_the_ladder_shares_the_surface_and_each_floor_equals_its_own_build():
    heart = _heart()
    cheap = {"refine_rounds": 1, "failure_refine_rounds": 1, "guard_rounds": 2}
    ladder = pad.build_pad(
        heart, pad.PadParameters(coverage_ladder=(2, 3), coverage_target=1.5, **cheap)
    )  # no floor reaches the target: both are built, the last stays
    alone = pad.build_pad(
        heart,
        pad.PadParameters(coverage_ladder=(), max_thinnings=3, coverage_target=1.5, **cheap),
    )
    assert [a["max_thinnings"] for a in ladder.record["floor_ladder"]] == [2, 3]
    _same(ladder, alone)
    assert _without_seconds(ladder.record) == _without_seconds(alone.record)
    assert list(ladder.record) == [*alone.record, "floor_ladder"]  # the same keys in the same order
    for key in ("removed", "thinned", "lifted"):
        assert np.array_equal(ladder.history[key], alone.history[key])


def test_a_build_on_a_shared_surface_leaves_the_surface_unchanged():
    heart = _heart()
    params = pad.PadParameters(
        coverage_ladder=(), refine_rounds=1, failure_refine_rounds=1, guard_rounds=2
    )
    surface = pad._pad_surface(heart, params)
    before = (surface.inner.copy(), surface.tri.copy(), repr(surface.record), len(surface.history))
    pad._build_pad(heart, params, surface)
    again = pad._build_pad(heart, params, surface)
    assert np.array_equal(surface.inner, before[0]) and np.array_equal(surface.tri, before[1])
    assert repr(surface.record) == before[2] and len(surface.history) == before[3]
    _same(again, pad._build_pad(heart, params))


def test_overlap_samples_with_the_shared_heart_equal_those_without():
    heart = _heart()
    built = pad.build_pad(heart, pad.PadParameters(coverage_ladder=(), guard_rounds=1)).mesh
    n0 = len(heart.nodes)
    tissue = pad_checks.HeartTissue(np.asarray(heart.nodes, float), np.asarray(heart.cells))
    for shrink in (0.9, 0.5):  # a deeper sampling lands inside the heart more often
        full = (built.nodes, built.cells, built.labels, pad_checks.PAD_LABELS)
        plain = pad_checks.overlap_samples(*full, shrink=shrink)
        shared = pad_checks.overlap_samples(*full, shrink=shrink, heart=tissue)
        for name in plain:
            assert plain[name].dtype == shared[name].dtype
            assert np.array_equal(plain[name], shared[name]), name
    assert len(built.cells) > len(heart.cells) and n0 == len(heart.nodes)


def test_overlap_samples_refuse_a_shared_heart_of_other_cells():
    heart = _heart()
    built = pad.build_pad(heart, pad.PadParameters(coverage_ladder=(), guard_rounds=1)).mesh
    tissue = pad_checks.HeartTissue(np.asarray(heart.nodes, float), np.asarray(heart.cells)[:-1])
    with pytest.raises(ValueError, match="HeartTissue"):
        pad_checks.overlap_samples(
            built.nodes, built.cells, built.labels, pad_checks.PAD_LABELS, heart=tissue
        )


def _reference_matches(
    nodes, master, slave, *, max_distance=pad_checks.MAX_DISTANCE, minimum_cosine=0.0, rule="first"
):
    """``contact_matches`` with the loop over the candidates in order, as it was written."""
    nodes = np.asarray(nodes, dtype=np.float64)
    master, slave = np.asarray(master), np.asarray(slave)
    mn, _ = pad_checks.triangle_normals(nodes, master)
    sn, _ = pad_checks.triangle_normals(nodes, slave)
    points = np.einsum("qi,mic->mqc", pad_checks.SHAPE, nodes[master])
    sp = nodes[slave]
    centre = sp.mean(1)
    radius = np.linalg.norm(sp - centre[:, None], axis=2).max(1).max() + 1e-3
    tree = cKDTree(centre)
    flat = points.reshape(-1, 3)
    owner = np.repeat(np.arange(len(master)), 3)
    twice = np.linalg.norm(np.cross(sp[:, 1] - sp[:, 0], sp[:, 2] - sp[:, 0]), axis=1)
    best = np.full(len(flat), np.inf)
    found = np.full(len(flat), -1, np.int64)
    best_gap = np.full(len(flat), np.nan)
    candidates = tree.query_ball_point(flat, r=max_distance + radius)
    sizes = np.fromiter((len(c) for c in candidates), np.int64, len(candidates))
    point = np.repeat(np.arange(len(flat)), sizes)
    tri = np.concatenate([np.asarray(c, np.int64) for c in candidates])
    pi, ti = point, tri
    p, n, sa = flat[pi], mn[owner[pi]], sp[ti]
    denominator = (n * sn[ti]).sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        distance = ((sa[:, 0] - p) * sn[ti]).sum(1) / denominator
    ip = p + distance[:, None] * n
    areas = (
        np.linalg.norm(np.cross(sa[:, 0] - ip, sa[:, 1] - ip), axis=1)
        + np.linalg.norm(np.cross(sa[:, 1] - ip, sa[:, 2] - ip), axis=1)
        + np.linalg.norm(np.cross(sa[:, 0] - ip, sa[:, 2] - ip), axis=1)
    )
    ok = (
        (np.abs(areas - twice[ti]) < pad_checks.AREA_TOLERANCE)
        & (np.abs(distance) <= max_distance)
        & (denominator > minimum_cosine)
    )
    for q, t, g in zip(pi[ok], ti[ok], distance[ok], strict=True):
        key = t if rule == "first" else abs(g)
        if key < best[q]:
            best[q], found[q], best_gap[q] = key, t, g
    return found.reshape(-1, 3), best_gap.reshape(-1, 3)


@pytest.mark.parametrize("rule", ["first", "nearest"])
@pytest.mark.parametrize("duplicate", [False, True])
def test_contact_matches_equal_the_loop_over_the_candidates(rule, duplicate):
    rng = np.random.default_rng(3)
    pm = rng.normal(size=(80, 3))
    pm *= 0.05 / np.linalg.norm(pm, axis=1, keepdims=True)
    from scipy.spatial import ConvexHull

    def sphere(points, radius):
        hull = ConvexHull(points)
        t = hull.simplices.copy()
        flip = (
            np.cross(points[t[:, 1]] - points[t[:, 0]], points[t[:, 2]] - points[t[:, 0]])
            * points[t].mean(1)
        ).sum(1) < 0
        t[flip] = t[flip][:, [0, 2, 1]]
        return points * (1 + radius), t

    pm, tm = sphere(pm, 0.0)
    ps, ts = sphere(pm[rng.permutation(len(pm))[:60]] * 1.0 + rng.normal(0, 3e-4, (60, 3)), 0.04)
    ts = ts[ps[ts].mean(1)[:, 2] > -0.01]  # a cap: the rest of the master has no slave
    nodes = np.vstack([pm, ps])
    master, slave = tm, ts + len(pm)
    if duplicate:  # the same triangle twice: equal gaps, the earlier candidate must win
        slave = np.vstack([slave, slave[: len(slave) // 2]])
    match, gap = pad_checks.contact_matches(nodes, master, slave, rule=rule)
    ref_match, ref_gap = _reference_matches(nodes, master, slave, rule=rule)
    assert (match >= 0).any() and (match < 0).any()
    assert np.array_equal(match, ref_match)
    assert gap.tobytes() == ref_gap.tobytes()


def test_the_ladder_walks_the_free_path_once_and_the_open_master_is_the_same(monkeypatch):
    heart = _heart()
    cheap = {"refine_rounds": 0, "failure_refine_rounds": 0, "guard_rounds": 1}
    walked = []
    real = pad_checks.free_path

    def counting(*args, **kwargs):
        walked.append(len(args[3]))
        return real(*args, **kwargs)

    monkeypatch.setattr(pad_checks, "free_path", counting)
    pad.build_pad(heart, pad.PadParameters(coverage_ladder=(2, 3), coverage_target=1.5, **cheap))
    assert len(walked) == 1  # the sulcus pass; its faces are the open master's
    monkeypatch.undo()
    params = pad.PadParameters(coverage_ladder=(), **cheap)
    surface = pad._pad_surface(heart, params)
    built = pad._build_pad(heart, params, surface).mesh
    taken = pad._open_master(surface, built)
    again = pad_checks.open_master(
        built.nodes, built.cells, built.labels, built.triangles, built.surface_ids
    )
    assert taken.dtype == again.dtype and np.array_equal(taken, again)
    surface.every_face = surface.every_face[::-1]  # other rows: the free path is walked again
    assert np.array_equal(pad._open_master(surface, built), again)


def _reference_free_path(
    nodes, cells, labels, faces, *, reach=0.03, offset=2e-4, chunk=200_000, faces_per_call=2000
):
    nodes = np.asarray(nodes, dtype=np.float64)
    faces = np.asarray(faces)
    heart = cells[~np.isin(labels, (*pad_checks.PAD_LABELS, pad_checks.FAT))]
    owner_faces = pad_checks._boundary_faces(heart)
    # wind the boundary faces outward: the fourth node of the owning cell lies behind the face
    quads = heart[:, [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]]
    key = np.sort(owner_faces, axis=1)
    n = len(nodes)
    wanted = (key[:, 0] * n + key[:, 1]) * n + key[:, 2]
    all_key = np.sort(quads.reshape(-1, 3), axis=1)
    all_key = (all_key[:, 0] * n + all_key[:, 1]) * n + all_key[:, 2]
    order = np.argsort(all_key)
    pos = np.searchsorted(all_key[order], wanted)
    owner = order[pos] // 4
    opposite = heart[owner].sum(1) - owner_faces.sum(1)
    tri = nodes[owner_faces]
    face_normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    inward = ((nodes[opposite] - tri[:, 0]) * face_normal).sum(1) > 0
    owner_faces = np.where(inward[:, None], owner_faces[:, [0, 2, 1]], owner_faces)
    tri = nodes[owner_faces]
    face_normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    face_normal /= np.maximum(np.linalg.norm(face_normal, axis=1, keepdims=True), 1e-300)
    obstacles = cKDTree(tri.mean(1))
    free = np.full(len(faces), np.inf)
    for first in range(0, len(faces), faces_per_call):
        part = slice(first, first + faces_per_call)
        normal, _ = pad_checks.triangle_normals(nodes, faces[part])
        start = nodes[faces[part]].mean(1) + normal * offset
        near = obstacles.query_ball_point(start, r=reach + 4e-3)
        sizes = np.fromiter((len(c) for c in near), np.int64, len(near))
        point = np.repeat(np.arange(len(start)), sizes)
        hit = np.concatenate([np.asarray(c, np.int64) for c in near]) if sizes.sum() else sizes
        part_free = np.full(len(start), np.inf)
        for lo in range(0, len(point), chunk):
            p_, t_ = point[lo : lo + chunk], hit[lo : lo + chunk]
            a, b, c = tri[t_, 0], tri[t_, 1], tri[t_, 2]
            sn = face_normal[t_]
            den = (normal[p_] * sn).sum(1)
            with np.errstate(divide="ignore", invalid="ignore"):
                t = ((a - start[p_]) * sn).sum(1) / den
            with np.errstate(divide="ignore", invalid="ignore"):
                ip = start[p_] + t[:, None] * normal[p_]
                v0, v1, v2 = b - a, c - a, ip - a
                d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
                d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
                dd = d00 * d11 - d01 * d01
                v = (d11 * d20 - d01 * d21) / dd
                w = (d00 * d21 - d01 * d20) / dd
            ok = (
                np.isfinite(t)
                & (den < -1e-3)
                & (t > 0)
                & (t < reach)
                & (v >= -1e-9)
                & (w >= -1e-9)
                & (1 - v - w >= -1e-9)
            )
            np.minimum.at(part_free, p_[ok], t[ok])
        free[part] = part_free
    return free


def _boxes(count, seed, size=0.005, spread=0.03):
    """Boxes of 5 mm at random places, tetrahedra labeled 30 and their boundary faces wound
    outward: rays from one box meet walls of the others, at all angles and distances."""
    rng = np.random.default_rng(seed)
    corners = np.array([[x, y, z] for z in (0, 1) for y in (0, 1) for x in (0, 1)], float)
    tets = np.array(
        [[0, 1, 3, 7], [0, 3, 2, 7], [0, 2, 6, 7], [0, 6, 4, 7], [0, 4, 5, 7], [0, 5, 1, 7]]
    )
    nodes, cells = [], []
    for k in range(count):
        origin = rng.uniform(0, spread, 3)
        angle = rng.uniform(0, np.pi)
        turn = np.array(
            [[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]]
        )
        nodes.append(origin + (corners * size) @ turn.T)
        cells.append(tets + 8 * k)
    nodes, cells = np.vstack(nodes), np.vstack(cells)
    faces = pad_checks._boundary_faces(cells)
    centre = nodes.reshape(count, 8, 3).mean(1)[faces[:, 0] // 8]
    tri = nodes[faces]
    outward = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    flip = ((tri.mean(1) - centre) * outward).sum(1) < 0
    return (
        nodes,
        cells,
        np.full(len(cells), 30),
        np.where(flip[:, None], faces[:, [0, 2, 1]], faces),
    )


@pytest.mark.parametrize("reach", [0.03, 0.006])
def test_free_path_equals_the_unnarrowed_computation(reach):
    args = _boxes(16, 5)
    free = pad_checks.free_path(*args, reach=reach)
    reference = _reference_free_path(*args, reach=reach)
    assert np.isfinite(free).sum() > 5 and np.isinf(free).sum() > 5  # hits and misses
    assert free.tobytes() == reference.tobytes()
    small = pad_checks.free_path(*args, reach=reach, chunk=1000, faces_per_call=7)
    assert small.tobytes() == reference.tobytes()


def test_measure_pad_takes_the_wall_matches_for_every_face_of_160(monkeypatch):
    heart = _heart()
    built = pad.build_pad(heart, pad.PadParameters(coverage_ladder=(), guard_rounds=1)).mesh
    n = len(built.nodes)
    inner = built.triangles[built.surface_ids == pad_checks.PAD_FACE]
    faces, _, is_inner = pad_checks.pad_faces(built.cells, built.labels, inner, n)
    extra = faces[~is_inner][:60]  # faces of 160 that are no face of a chamber wall
    triangles = np.vstack([built.triangles, extra])
    ids = np.concatenate([built.surface_ids, np.full(len(extra), pad_checks.MASTER_SURFACE)])
    arguments = (built.nodes, built.cells, built.labels, triangles, ids, built.markers)
    calls = []
    real = pad_checks.contact_matches
    monkeypatch.setattr(
        pad_checks, "contact_matches", lambda *a, **k: calls.append(len(a[1])) or real(*a, **k)
    )
    measures = pad_checks.measure_pad(*arguments)
    monkeypatch.undo()
    all_master = triangles[ids == pad_checks.MASTER_SURFACE]
    expected = pad_checks.contact_statistics(built.nodes, all_master, inner)
    others = len(all_master) - len(pad_checks.epicardial_master(*arguments[:5]))
    assert others >= len(extra) > 0  # faces of 160 that are no face of a chamber wall
    assert (
        measures["contact_all_160"]["coverage_area_fraction"]
        == (expected["coverage_area_fraction"])
    )
    assert len(calls) == 3 and calls[1] == others  # the other faces alone, not 160 again


def test_pair_gap_report_matches_the_pairs_once_and_reports_the_statistic_of_them(monkeypatch):
    heart = _heart()
    built = pad.build_pad(heart, pad.PadParameters(coverage_ladder=(), guard_rounds=1)).mesh
    arguments = (built.nodes, built.cells, built.labels, built.triangles, built.surface_ids)
    calls = []
    real = pad_checks.contact_matches
    monkeypatch.setattr(
        pad_checks, "contact_matches", lambda *a, **k: calls.append(1) or real(*a, **k)
    )
    report = pad_checks.pair_gap_report(*arguments, built.markers)
    monkeypatch.undo()
    assert len(calls) == 1
    epicardial = pad_checks.epicardial_master(*arguments)
    inner = built.triangles[built.surface_ids == pad_checks.PAD_FACE]
    fixed = (built.markers.astype(np.int64) & 7) == 7
    assert report["statistic"] == pad_checks.gap_statistics(built.nodes, epicardial, inner, fixed)


def test_free_path_finds_a_wall_whose_triangles_are_larger_than_the_search_margin():
    """The candidates are the faces whose centroid is near the start: a wide wall is found when
    the ray meets it, also where the centroid of its triangle lies far off."""
    corners = np.array([[x, y, z] for z in (0, 1) for y in (0, 1) for x in (0, 1)], float)
    tets = np.array(
        [[0, 1, 3, 7], [0, 3, 2, 7], [0, 2, 6, 7], [0, 6, 4, 7], [0, 4, 5, 7], [0, 5, 1, 7]]
    )
    small = corners * 0.01 + [0.095, 0.095, 0.0]  # 1 cm box under the middle of a wide slab
    slab = corners * [0.2, 0.2, 0.01] + [0.0, 0.0, 0.015]  # 20 cm wide, its floor 5 mm above
    nodes = np.vstack([small, slab])
    cells = np.vstack([tets, tets + 8])
    labels = np.full(len(cells), 30)
    faces = pad_checks._boundary_faces(cells)
    centre = np.where(faces[:, :1] < 8, small.mean(0), slab.mean(0))
    tri = nodes[faces]
    outward = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    flip = ((tri.mean(1) - centre) * outward).sum(1) < 0
    faces = np.where(flip[:, None], faces[:, [0, 2, 1]], faces)
    up = pad_checks.triangle_normals(nodes, faces)[0][:, 2] > 0.9
    on_small = (faces < 8).all(1) & up
    assert on_small.any()
    free = pad_checks.free_path(nodes, cells, labels, faces[on_small], reach=0.02)
    assert np.allclose(free, 0.005 - 2e-4, atol=1e-6)  # the slab's floor, 5 mm above the box


def test_lattice_reuse_requires_every_sample_and_survives_reordering(monkeypatch):
    xyz = np.vstack((np.zeros(3), np.eye(3)))
    tissue = pad_checks.HeartTissue(xyz, np.arange(4)[None])
    values = np.array([[[0.2, 0.1, 0.05], [0.2, 0.1, 2.0]], [[3.0, 2.0, 1.0], [0.4, 0.4, 0.0]]])
    calls = []
    real = tissue.find

    def count(points):
        calls.append(len(points))
        return real(points)

    monkeypatch.setattr(tissue, "find", count)
    for batch in (values, values[::-1], values[:1]):
        np.testing.assert_array_equal(tissue.find_lattices(batch), real(batch.reshape(-1, 3)))
    assert calls == [4]
    moved = values[:1].copy()
    moved[0, 0, 2] = np.nextafter(moved[0, 0, 2], 1)
    tissue.find_lattices(moved)
    assert calls == [4, 2]
    moved[0, 0, 2] = 2
    np.testing.assert_array_equal(tissue.find_lattices(moved), [-1, -1])


def test_containment_uses_only_valid_neighbours_and_keeps_nearest(monkeypatch):
    # Overlapping cells with unequal centroid distances, many empty rows,
    # and a full neighbor list forcing the radius search.
    xyz = np.vstack((np.zeros(3), np.eye(3)))
    nodes = np.vstack([xyz, xyz + 0.1, xyz * 0.1 + 0.12])
    cells = np.arange(12).reshape(3, 4)
    points = np.array(
        [
            [5, 5, 5],
            [0.13, 0.13, 0.13],
            [0.35, 0.35, 0.35],
            [0, 0, 0],
            [0.25, 0.25, 0.25],
            [1, 1, 1],
        ]
    )
    for n in (1, 2, 64):
        search = pad_checks._CellSearch(nodes, cells, n)
        np.testing.assert_array_equal(search.find(points, 1e-9, 2), [-1, 2, 1, 0, 0, -1])
        monkeypatch.setattr(search, "_inside", lambda *args: pytest.fail("no candidates"))
        assert np.all(search.find(points + 10, 1e-9, 2) == -1)


def test_equal_gap_across_candidate_batches_keeps_first_triangle():
    xyz = np.vstack((np.zeros(3), np.eye(3)[:2])) * 1e-3
    triangles = np.tile(np.arange(3), (25_000, 1))
    for rule in ("nearest", "first"):
        matches, gaps = pad_checks.contact_matches(xyz, triangles[:1], triangles, rule=rule)
        np.testing.assert_array_equal(matches, [[0, 0, 0]])
        np.testing.assert_array_equal(gaps, [[0.0, 0.0, 0.0]])
