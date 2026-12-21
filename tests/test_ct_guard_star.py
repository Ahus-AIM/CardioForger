from functools import partial

import numpy as np
import pytest
import scipy.optimize

from cardioforger.components.ct_mesh import _guard_star, contract, morph_clean
from cardioforger.diagnostics.mesh_quality import signed_tet_volumes


def _two_tets():
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0.1, 0.1, 0.003], [0.2, 0.1, -1.0]])
    cells = np.array([[0, 1, 2, 3], [0, 2, 1, 4]])
    return points, cells


def test_star_reconstructs_active_lumps_and_preserves_optimizer_bounds():
    from scipy.optimize._numdiff import approx_derivative

    points, cells = _two_tets()
    free = np.array([0, 3, 4])
    target = points[free].copy()
    median, floor = 0.15, 0.2
    lumping = morph_clean._PatchLumpedVolume(cells, free)
    stars = _guard_star.GuardStar(points, cells, free, target, 0.05, 5.0, median, floor)

    def objective(flat):
        points[free] = flat.reshape(-1, 3)
        volume = signed_tet_volumes(points, cells)
        ratio, dihedral, _ = contract.element_quality(points, cells)
        penalties = _guard_star.cell_penalties(ratio, dihedral, volume, 0.05, 5.0)
        deficit = lumping.deficit(volume, median, floor)
        displacement = (points[free] - target) ** 2
        value = _guard_star.objective(*penalties, deficit, displacement)
        stars.cache(flat, penalties, lumping, displacement, value, ratio, dihedral)
        return value

    flat = target.ravel()
    lo, hi = flat - 0.01, flat + 0.01
    clipped = flat.copy()
    clipped[0] = hi[0]
    clipped[2] = lo[2]
    clipped[5] = lo[5] + 0.001  # force a perturbed signed tetrahedron volume
    objective(clipped)
    assert (stars.deficit > 0).any()

    middle = clipped.copy()
    middle[3:5] += 0.001  # no star shortcut for two changed coordinates
    single = clipped.copy()
    single[5] += 0.002
    states = [single, middle, clipped, single]
    full = [objective(s) for s in states]
    objective(clipped)
    assert stars.evaluate(objective, states, restore=objective) == full
    np.testing.assert_array_equal(points[free].ravel(), clipped)

    if _guard_star.supports_workers():
        options = dict(method="2-point", abs_step=0.002, bounds=(lo, hi))
        slow = approx_derivative(objective, clipped, **options)
        fast = approx_derivative(
            objective, clipped, **options, workers=partial(stars.evaluate, restore=objective)
        )
        np.testing.assert_array_equal(slow, fast)


def test_guard_public_entry_matches_serial_fallback_and_evaluation_counts(monkeypatch):
    if not _guard_star.supports_workers():
        pytest.skip("Installed SciPy predates its finite-difference workers interface")
    points, cells = _two_tets()
    triangles = np.empty((0, 3), dtype=np.int64)
    calls = []
    minimize = scipy.optimize.minimize

    def record(*args, **kwargs):
        result = minimize(*args, **kwargs)
        calls.append((result.nfev, result.njev, result.nit, result.status, result.message))
        return result

    monkeypatch.setattr(scipy.optimize, "minimize", record)
    options = dict(
        ratio_floor=0.05, dihedral_floor=5.0, max_move_mm=0.003, rounds=2, lump_floor=0.07
    )
    positional = (points, cells, triangles, np.zeros(0, int), np.zeros(0, bool), [0, 1, 2, 4])
    fast, fast_report = morph_clean.guard_quality(*positional, **options)
    modern_calls = calls.copy()
    calls.clear()
    monkeypatch.setattr(_guard_star.scipy, "__version__", "1.14.0")
    assert not _guard_star.supports_workers()
    slow, slow_report = morph_clean.guard_quality(*positional, **options)
    np.testing.assert_array_equal(fast, slow)
    assert fast_report == slow_report
    assert calls and calls == modern_calls


def test_the_full_finite_difference_mode_skips_the_star_evaluator(monkeypatch):
    """``guard_finite_differences`` is the recipe's named setting: ``stars`` (the default) uses the
    star evaluation, ``full`` SciPy's own differences of the full objective, anything else is an
    error."""
    if not _guard_star.supports_workers():
        pytest.skip("Installed SciPy predates its finite-difference workers interface")
    points, cells = _two_tets()
    positional = (
        points,
        cells,
        np.empty((0, 3), dtype=np.int64),
        np.zeros(0, int),
        np.zeros(0, bool),
        [0, 1, 2, 4],
    )
    options = dict(
        ratio_floor=0.05, dihedral_floor=5.0, max_move_mm=0.003, rounds=2, lump_floor=0.07
    )
    built = []
    star = _guard_star.GuardStar

    class Counting(star):
        def __init__(self, *arguments):
            built.append(1)
            super().__init__(*arguments)

    monkeypatch.setattr(_guard_star, "GuardStar", Counting)
    assert morph_clean._guard_mode == "stars"
    morph_clean.guard_quality(*positional, **options)
    assert built  # the default is the star evaluation
    built.clear()
    with morph_clean.guard_finite_differences("full"):
        assert morph_clean._guard_mode == "full"
        morph_clean.guard_quality(*positional, **options)
    assert not built and morph_clean._guard_mode == "stars"
    with pytest.raises(ValueError, match="guard_finite_differences"):
        morph_clean.check_guard_finite_differences("nearest")


def test_no_fat_recipe_names_a_guard_evaluation():
    """The star evaluation moved 11 nodes of the stock case 250 fat by 2.5e-8 mm (3 December); that
    recipe, the only one that pinned the full evaluation, is gone with the stock fat of case 250
    (shell fat since 14 December), so every fat recipe keeps the default."""
    import json
    from pathlib import Path

    configs = Path(morph_clean.__file__).parent / "fat_chain" / "configs"
    pinned = {
        path.name: json.loads(path.read_text()).get("stage", {}).get("guard_finite_differences")
        for path in sorted(configs.glob("*.json"))
    }
    assert not {name: mode for name, mode in pinned.items() if mode}


# ---- the batched evaluation of every perturbed star of a gradient ------------------------------


def _delaunay_patch(seed, nfree=40, lump_floor=0.07):
    """A random Delaunay patch (slivers included) with the guard's objective and star cache."""
    from scipy.spatial import Delaunay

    rng = np.random.default_rng(seed)
    points = rng.random((150, 3)) * 10
    cells = Delaunay(points).simplices.astype(np.int64)
    flipped = signed_tet_volumes(points, cells) < 0
    cells[flipped] = cells[flipped][:, [1, 0, 2, 3]]
    free = np.sort(rng.choice(np.unique(cells), nfree, replace=False))
    cells = cells[np.isin(cells, free).any(1)]
    reference = points[free].copy()
    lumps, counts = morph_clean.lumped_volume(points, cells)
    median = float(np.median(lumps[counts > 0]))
    lumping = morph_clean._PatchLumpedVolume(cells, free)
    stars = _guard_star.GuardStar(points, cells, free, reference, 0.06, 7.0, median, lump_floor)

    def fun(flat):
        points[free] = flat.reshape(-1, 3)
        volume = signed_tet_volumes(points, cells)
        ratio, dihedral, _ = contract.element_quality(points, cells)
        penalties = _guard_star.cell_penalties(ratio, dihedral, volume, 0.06, 7.0)
        deficit = lumping.deficit(volume, median, lump_floor)
        displacement = (flat.reshape(-1, 3) - reference) ** 2
        value = _guard_star.objective(*penalties, deficit, displacement)
        stars.cache(flat, penalties, lumping, displacement, value, ratio, dihedral)
        return value

    flat = reference.ravel() + rng.normal(0, 0.15, reference.size)
    lo, hi = reference.ravel() - 0.2, reference.ravel() + 0.2
    flat = np.clip(flat, lo, hi)
    flat[:5], flat[5:9] = hi[:5], lo[5:9]  # steps turned around and cut at the bounds
    return fun, stars, flat, lo, hi


def test_inactive_cells_have_zero_shape_penalties_for_all_trial_axes():
    fun, stars, flat, _, _ = _delaunay_patch(17)
    fun(flat)
    # Include sign changes and large displacements near thin tetrahedra.
    for step in (1e-7, -0.002, 0.002, -0.03, 0.2, -1.0):
        trial = flat + step
        active = stars._active_cells(np.max(np.abs(trial - flat)))
        rows, _, (vol, ratio, angle) = stars._perturbed_cells(0, len(stars.free), trial)
        skipped = np.tile(~active[rows], 3)
        if abs(step) <= 0.002:
            assert skipped.any() and active.any()
        assert (vol[skipped] > 0).all()
        assert (ratio[skipped] >= stars.floors[0]).all()
        assert (angle[skipped] >= stars.floors[1]).all()


def test_parallel_guard_reads_latest_accepted_neighbour():
    from concurrent.futures import ThreadPoolExecutor

    # The third patch reads the first move through a fixed corner.
    # Only checking for shared free nodes would miss this dependency.
    points, _ = _two_tets()
    x = np.vstack((points[:4], points[:4] + 2))
    cells = np.arange(8).reshape(2, 4)
    patches = [(np.array([v]), np.array([v // 4])) for v in (0, 4, 1)]
    settings = 0.1, (0.06, 7.0), 0.1, 0.07, "batched"
    with ThreadPoolExecutor(max_workers=2) as pool:
        moves = morph_clean._proposals(patches, x, cells, x.copy(), settings, pool)
        for (expected, _), (free, _, patch, _) in zip(patches, moves, strict=True):
            np.testing.assert_array_equal(free, expected)
            np.testing.assert_array_equal(patch.reference, x[free])
            if free[0] == 1:
                np.testing.assert_array_equal(patch.x[0], x[0])
            x[free, 0] += 0.01


@pytest.mark.parametrize("seed,lump_floor", [(0, 0.07), (1, 0.6), (2, 1.0), (3, 0.0)])
def test_batched_gradient_is_the_full_gradient_bit_for_bit(seed, lump_floor):
    from scipy.optimize._numdiff import _adjust_scheme_to_bounds, approx_derivative

    if not _guard_star.supports_workers():
        pytest.skip("Installed SciPy predates its finite-difference workers interface")
    fun, stars, flat, lo, hi = _delaunay_patch(seed, lump_floor=lump_floor)
    eps = 2e-3
    f0 = fun(flat)
    options = dict(method="2-point", abs_step=eps, bounds=(lo, hi), f0=f0)
    through_scipy = approx_derivative(
        fun, flat, workers=partial(stars.evaluate, restore=fun), **options
    )
    fun(flat)
    full = approx_derivative(fun, flat, **options)
    fun(flat)
    h = _guard_star.forward_steps(flat, lo, hi, eps)
    np.testing.assert_array_equal(
        h, _adjust_scheme_to_bounds(flat, np.full(len(flat), eps), 1, "1-sided", lo, hi)[0]
    )
    moved = flat + h
    batched = (stars.perturbed_values(moved) - f0) / (moved - flat)
    np.testing.assert_array_equal(batched, full)
    np.testing.assert_allclose(batched, through_scipy, rtol=1e-12, atol=1e-12)  # stars: last bits
    assert (stars.deficit > 0).any() == (lump_floor >= 0.6)  # the lumped-volume path is exercised


def test_batched_chunks_do_not_change_the_gradient(monkeypatch):
    fun, stars, flat, lo, hi = _delaunay_patch(4)
    f0 = fun(flat)
    moved = flat + _guard_star.forward_steps(flat, lo, hi, 2e-3)
    whole = stars.perturbed_values(moved)
    monkeypatch.setattr(_guard_star, "CHUNK_ELEMENTS", 1)
    stars._chunk_list = None
    assert len(stars._chunks(len(stars.cells))) == len(stars.free)
    np.testing.assert_array_equal(stars.perturbed_values(moved), whole)
    assert f0 == stars.value


def test_batched_minimisation_is_the_full_minimisation():
    fun, stars, flat, lo, hi = _delaunay_patch(5, nfree=25)
    start = np.clip(flat, lo, hi)
    fun(start)
    reference = scipy.optimize.minimize(
        fun,
        start,
        method="L-BFGS-B",
        bounds=list(zip(lo, hi, strict=True)),
        options={"maxiter": 60, "eps": 2e-3},
    )
    fun(start)
    batched = _guard_star.minimise_batched(fun, start, lo, hi, stars, eps=2e-3, maxiter=60)
    np.testing.assert_array_equal(batched.x, reference.x)
    assert batched.fun == reference.fun and batched.nit == reference.nit
    assert batched.nfev_scipy == reference.nfev  # SciPy's count of the finite differences too


def test_batched_minimisation_stops_where_scipy_counts_maxfun(monkeypatch):
    fun, stars, flat, lo, hi = _delaunay_patch(6, nfree=25)
    start = np.clip(flat, lo, hi)
    monkeypatch.setattr(_guard_star, "LBFGSB_MAXFUN", 400)  # 75 coordinates: a few gradients
    fun(start)
    reference = scipy.optimize.minimize(
        fun,
        start,
        method="L-BFGS-B",
        bounds=list(zip(lo, hi, strict=True)),
        options={"maxiter": 60, "eps": 2e-3, "maxfun": 400},
    )
    assert reference.nit < 10 and reference.status == 1
    fun(start)
    batched = _guard_star.minimise_batched(fun, start, lo, hi, stars, eps=2e-3, maxiter=60)
    np.testing.assert_array_equal(batched.x, reference.x)
    assert batched.nit == reference.nit


def test_batched_clearance_gradient_is_the_full_gradient():
    from scipy.optimize._numdiff import approx_derivative

    fun, stars, flat, lo, hi = _delaunay_patch(7, nfree=25)
    rng = np.random.default_rng(7)
    rows = np.array([0, 3, 4, 9, 20])
    point = flat.reshape(-1, 3)[rows] + rng.normal(0, 0.05, (5, 3))
    normal = rng.normal(size=(5, 3))
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    limit = np.full(5, 0.05)

    def clear(x):
        gap = np.einsum("ij,ij->i", x.reshape(-1, 3)[rows] - point, normal)
        return fun(x) + 1e3 * (np.maximum(limit - gap, 0.0) ** 2).sum()

    f0 = clear(flat)
    full = approx_derivative(clear, flat, method="2-point", abs_step=2e-3, bounds=(lo, hi), f0=f0)
    clear(flat)
    moved = flat + _guard_star.forward_steps(flat, lo, hi, 2e-3)
    sums, base = _guard_star._clearance_sums((rows, point, normal, limit), flat, moved)
    values = stars.perturbed_values(moved) + 1e3 * sums
    batched = (values - (stars.value + 1e3 * base)) / (moved - flat)
    np.testing.assert_array_equal(batched, full)
    assert stars.value + 1e3 * base == f0


@pytest.mark.parametrize("keep_apart", [False, True])
def test_guard_modes_batched_and_stars_give_the_same_mesh(monkeypatch, keep_apart):
    from scipy.spatial import Delaunay

    rng = np.random.default_rng(11)
    points = rng.random((90, 3)) * 10
    cells = Delaunay(points).simplices.astype(np.int64)
    flipped = signed_tet_volumes(points, cells) < 0
    cells[flipped] = cells[flipped][:, [1, 0, 2, 3]]
    triangles = np.empty((0, 3), dtype=np.int64)
    ends = np.arange(0, 90, 7)
    options = dict(max_move_mm=0.5, rounds=2, log=lambda *_: None)

    class Wall:  # a clearance wall that forces the re-penalized minimization
        faces = triangles

        def prepare(self, x):
            pass

        def count(self, x, free):
            return int(np.linalg.norm(x[free] - points[free], axis=1).max() > 0.2)

        def clearances(self, x, free):
            rows = np.arange(0, len(free), 3)
            point = x[free][rows] + 0.01
            return rows, point, np.tile([0.0, 0.0, 1.0], (len(rows), 1)), np.full(len(rows), 0.3)

    def run(mode):
        with morph_clean.guard_finite_differences(mode):
            return morph_clean.guard_quality(
                points,
                cells,
                triangles,
                np.zeros(0, int),
                np.zeros(0, bool),
                ends,
                keep_apart=Wall() if keep_apart else None,
                **options,
            )

    stars_nodes, stars_report = run("stars")
    batched_nodes, batched_report = run("batched")
    assert stars_report["rounds"] and stars_report["rounds"][0]["clusters"]
    if not keep_apart:
        np.testing.assert_array_equal(batched_nodes, stars_nodes)
        assert batched_report == stars_report
    else:  # the re-penalized minimization is differentiated on stars here, on the patch there
        assert batched_report["rounds"] == stars_report["rounds"]
        assert np.abs(batched_nodes - stars_nodes).max() < 1e-6


def test_guard_finite_differences_value_is_named_and_refused():
    from cardioforger.components.ct_mesh import morph_fit

    assert "batched" in morph_clean.GUARD_FINITE_DIFFERENCES
    assert morph_fit.FitConfig().as_dict()["guard_finite_differences"] == "batched"
    assert morph_fit.FitConfig(guard_finite_differences="stars").guard_finite_differences == "stars"
    with pytest.raises(ValueError, match="'batch'"):
        morph_fit.FitConfig(guard_finite_differences="batch")
    with pytest.raises(ValueError, match="'cuda'"), morph_clean.guard_finite_differences("cuda"):
        pass


def test_fold_stars_gradient_is_the_full_gradient_bit_for_bit():
    from scipy.optimize._numdiff import approx_derivative
    from scipy.spatial import Delaunay

    from cardioforger.components.ct_mesh import _fold_star, morph_folds

    rng = np.random.default_rng(21)
    x = rng.random((120, 3)) * 10
    cells = Delaunay(x).simplices.astype(np.int64)
    flipped = signed_tet_volumes(x, cells) < 0
    cells[flipped] = cells[flipped][:, [1, 0, 2, 3]]
    free = np.sort(rng.choice(np.unique(cells), 30, replace=False))
    cp = cells[np.isin(cells, free).any(1)]
    faces = np.concatenate([cp[:, f] for f in ((1, 2, 3), (0, 2, 3), (0, 1, 3), (0, 1, 2))])
    key = np.sort(faces, 1)
    _, first, counts = np.unique(key, axis=0, return_index=True, return_counts=True)
    tris = faces[first[counts == 1]]  # the patch's boundary triangles
    edges = {}
    for row, tri in enumerate(tris):
        for a, b in ((0, 1), (1, 2), (0, 2)):
            edges.setdefault(tuple(sorted((tri[a], tri[b]))), []).append(row)
    prs = np.asarray([v for v in edges.values() if len(v) == 2], int)
    assert len(prs) > 10
    n = len(x)
    _vol0, q0, d0 = morph_folds._measures(x, cp)
    lump0 = morph_folds._lumped(x, cp, n)
    med = float(np.median(lump0[free]))
    q_floor, d_floor = np.minimum(q0, 0.2), np.minimum(d0, 15.0)
    lump_floor_nodes = np.minimum(lump0[free], 0.9 * med)
    x_ref = x.copy()
    cos_target, move_penalty = 0.35, 0.02
    stars = _fold_star.FoldStars(
        x, cp, free, tris, prs, cos_target=cos_target, q_floor=q_floor, d_floor=d_floor,
        lump_floor_nodes=lump_floor_nodes, median=med, reference=x_ref[free],
        move_penalty=move_penalty,
    )  # fmt: skip

    def fun(flat):  # the objective of ``repair_folds``
        x[free] = flat.reshape(-1, 3)
        vol_, q_, d_ = morph_folds._measures(x, cp)
        c_ = morph_folds._pair_cos(x, tris, prs)
        t = (
            np.maximum(cos_target - c_, 0.0) ** 2,
            np.maximum(d_floor + 1.0 - d_, 0.0) ** 2,
            np.maximum(q_floor + 0.01 - q_, 0.0) ** 2,
            np.maximum(1e-3 - vol_, 0.0) ** 2,
        )
        pen = 100.0 * t[0].sum()
        pen += 0.1 * t[1].sum()
        pen += 1e3 * t[2].sum()
        pen += 1e6 * t[3].sum()
        lump = np.zeros(n)
        for k in range(4):
            np.add.at(lump, cp[:, k], vol_ / 4.0)
        deficit = (np.maximum(lump_floor_nodes - lump[free], 0.0) / med) ** 2
        pen += 1e3 * deficit.sum()
        moved = (flat.reshape(-1, 3) - x_ref[free]) ** 2
        pen += move_penalty * moved.sum()
        stars.cache(flat, t, vol_ / 4.0, deficit, moved, pen)
        return pen

    flat = x_ref[free].ravel() + rng.normal(0, 0.1, 3 * len(free))
    lo, hi = flat - 0.15, flat + 0.15
    f0 = fun(flat)
    assert f0 > 0 and (stars.deficit > 0).any()
    full = approx_derivative(fun, flat, method="2-point", abs_step=2e-3, bounds=(lo, hi), f0=f0)
    fun(flat)
    moved = flat + _guard_star.forward_steps(flat, lo, hi, 2e-3)
    np.testing.assert_array_equal((stars.perturbed_values(moved) - f0) / (moved - flat), full)


def test_repair_metrics_preserve_the_two_volume_conventions_and_audit_values():
    from cardioforger.diagnostics import mesh_quality as mq

    x = np.random.default_rng(379).normal(size=(239, 4, 3))
    x[0, 2] = x[0, 1]
    x[1, :, 2] *= 1e-11
    points = x.reshape(-1, 3)
    cells = np.arange(len(points)).reshape(-1, 4)
    volume, ratio, angle = mq.repair_measures(x)
    audit = mq.tet_quality(x)
    np.testing.assert_array_equal(volume, mq.signed_tet_volumes(points, cells))
    np.testing.assert_array_equal(ratio, audit["mean_ratio"])
    np.testing.assert_array_equal(angle, audit["min_dihedral_deg"])


def test_repair_fixed_mask_checks_all_faces_and_ignores_winding():
    cells = np.array([[0, 1, 2, 3], [0, 2, 4, 3]], np.int32)
    tris = np.array([[2, 0, 3], [3, 1, 2], [2, 4, 3], [0, 1, 4], [5, 3, 4]], np.int32)
    np.testing.assert_array_equal(morph_clean._cellless_rows(cells, tris), [3, 4])
    np.testing.assert_array_equal(
        morph_clean.repair_fixed_mask(7, cells, tris, [6]),
        [True, True, False, True, True, True, True],
    )


def test_trial_crossings_match_direct_counts_with_moved_faces():
    from cardioforger.components.ct_mesh import morph_apart as ma

    rng = np.random.default_rng(379)
    x = rng.normal(size=(72, 3))
    check = ma.BoundaryCrossings(np.arange(len(x)).reshape(-1, 4), len(x))
    check.prepare(x)
    a, b = np.triu_indices(len(check.faces), 1)
    separate = ~(check.faces[a, :, None] == check.faces[b, None, :]).any((1, 2))
    for _ in range(4):
        nodes = rng.choice(len(x), size=8, replace=False)
        x[nodes] += rng.normal(size=(len(nodes), 3)) * 0.15
        moved = np.isin(check.faces, nodes).any(1)
        keep = separate & (moved[a] | moved[b])
        direct = ma.triangles_cross(x[check.faces[a[keep]]], x[check.faces[b[keep]]])
        assert check.count(x, nodes) == direct.sum()


def test_fold_positions_are_scored_exactly_as_separate_trials():
    from cardioforger.components.ct_mesh import tetmesh

    x, cells = _two_tets()
    tris = np.array([[0, 1, 2], [1, 3, 2], [0, 2, 4], [0, 4, 1]])
    m = morph_clean.Mesh(x, cells, np.zeros(2, int), tris, np.full(4, 130), np.zeros(4, bool), [])
    pairs = np.array([[0, 1], [0, 2], [2, 3]])
    positions = x[0] + np.random.default_rng(8).normal(size=(13, 3)) * 0.2
    cos, dm, positive = morph_clean._star_scores(m, 0, pairs, positions)
    np.testing.assert_array_equal(m.x, x)
    for pos, c, d, ok in zip(positions, cos, dm, positive, strict=True):
        trial = x.copy()
        trial[0] = pos
        vol, _, angles, _ = tetmesh.tet_quality(trial, cells)
        assert c == morph_clean.fold_cosines(trial, tris, pairs).min()
        assert d == angles.min()
        assert ok == (vol > 1e-9).all()
