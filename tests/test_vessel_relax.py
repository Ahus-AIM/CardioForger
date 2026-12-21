"""Bend-averse relaxation of vessel centerlines on a moving wall (library module, no viewer)."""

import numpy as np

from cardioforger.diagnostics import run_viewer_vessels as vessels
from cardioforger.diagnostics import vessel_relax as relax


def line(n=41, spacing=0.8, radius=1.0, config=None):
    x = np.arange(n) * spacing
    points = np.c_[x, np.zeros(n), np.zeros(n)]
    edges = np.c_[np.arange(n - 1), np.arange(1, n)]
    return relax.Skeleton(points, np.full(n, radius), edges, config), points


def solve(skeleton, targets, normal=(0.0, 0.0, 1.0), clamp=None, gradient=None):
    n = skeleton.n
    normals = np.tile(np.asarray(normal, float), (n, 1))
    gradients = np.tile(np.eye(3) if gradient is None else gradient, (n, 1, 1))
    return skeleton.solve(targets, normals, gradients, np.zeros(n) if clamp is None else clamp)


def test_a_straight_line_on_a_plane_that_wrinkles_stays_straight_and_on_the_surface():
    skeleton, points = line()
    wiggle = 0.5 * np.sin(2 * np.pi * points[:, 0] / 3.0)  # sideways wrinkle, wavelength 3 mm
    targets = points + np.c_[np.zeros_like(wiggle), wiggle, np.zeros_like(wiggle)]
    x = solve(skeleton, targets)
    # a wrinkle shorter than the bend length is refused (the free ends, which have no bending
    # resistance of their own, follow it a little more)
    assert np.abs(x[5:-5, 1]).max() < 0.05 * 0.5 and np.abs(x[:, 1]).max() < 0.2 * 0.5
    assert np.abs(x[:, 2]).max() < 1e-6  # and the line stays at its height over the plane
    # on a bumpy surface (heights follow the bumps) the line is pushed back out, never below it
    bump = 0.4 * np.sin(2 * np.pi * points[:, 0] / 3.0)
    foot = np.c_[points[:, 0], np.zeros(skeleton.n), bump]
    seated = np.full(skeleton.n, 1.0)
    normals = np.tile([0.0, 0.0, 1.0], (skeleton.n, 1))
    result = skeleton.relax(
        foot + np.array([0.0, 0.0, 1.0]),
        normals,
        np.tile(np.eye(3), (skeleton.n, 1, 1)),
        np.zeros(skeleton.n),
        foot,
        seated,
    )
    height = result.position[:, 2] - bump
    assert height.min() >= skeleton.config.floor_fraction * 1.0 - 1e-9
    assert result.projected.any() and np.abs(result.position[:, 1]).max() < 1e-6


def test_a_thick_vessel_follows_a_wiggle_less_than_a_thin_one_and_more_bend_length_less_still():
    deviation = {}
    for label, radius, bend in (("thin", 0.5, 4.0), ("thick", 2.0, 4.0), ("thick8", 2.0, 8.0)):
        config = relax.RelaxConfig(bend_length_radii=bend)
        skeleton, points = line(n=81, spacing=0.8, radius=radius, config=config)
        wiggle = 0.5 * np.sin(2 * np.pi * points[:, 0] / 12.0)
        targets = points + np.c_[np.zeros_like(wiggle), wiggle, np.zeros_like(wiggle)]
        x = solve(skeleton, targets)
        deviation[label] = np.abs(x[10:-10, 1]).max()
    assert deviation["thick"] < 0.5 * deviation["thin"]
    assert deviation["thick8"] < deviation["thick"]
    assert deviation["thin"] < 0.5  # no response exceeds the wrinkle itself


def test_a_clamped_end_keeps_its_position_and_direction():
    skeleton, points = line(n=21, radius=1.0)
    angle = 0.5
    turn = np.array(
        [[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]]
    )
    targets = points @ turn.T  # the whole line swings about its first end
    clamp = np.zeros(skeleton.n)
    clamp[:2] = 1.0
    x = solve(skeleton, targets, clamp=clamp, gradient=turn)
    assert np.abs(x[:2] - targets[:2]).max() < 1e-3
    direction = (x[1] - x[0]) / np.linalg.norm(x[1] - x[0])
    wanted = turn @ [1.0, 0.0, 0.0]
    assert np.arccos(np.clip(direction @ wanted, -1, 1)) < 1e-3


def test_affine_motion_of_a_curved_branching_vessel_is_reproduced_exactly():
    t = np.linspace(0, 4 * np.pi, 60)
    helix = np.c_[3 * np.cos(t), 3 * np.sin(t), 0.8 * t]
    side = helix[30] + np.c_[np.arange(1, 8) * 0.8, np.zeros(7), np.zeros(7)]
    points = np.vstack([helix, side])
    edges = [(i, i + 1) for i in range(59)] + [(30, 60)] + [(60 + i, 61 + i) for i in range(6)]
    radius = np.linspace(2.0, 0.5, len(points))
    skeleton = relax.Skeleton(points, radius, np.array(edges))
    assert skeleton.degree[30] == 3
    matrix = np.array([[1.2, 0.3, 0.0], [-0.1, 0.8, 0.2], [0.0, 0.1, 1.1]])
    targets = points @ matrix.T + [1.0, -2.0, 3.0]
    rng = np.random.default_rng(1)
    normals = relax.unit(rng.normal(size=points.shape))
    gradients = np.tile(matrix, (len(points), 1, 1))
    clamp = np.zeros(len(points))
    x = skeleton.solve(targets, normals, gradients, clamp)
    assert np.abs(x - targets).max() < 1e-7


def test_the_relaxation_is_deterministic_and_independent_of_other_frames():
    skeleton, points = line()
    other, _ = line()
    rng = np.random.default_rng(2)
    targets = points + rng.normal(0, 0.1, points.shape)
    first = solve(skeleton, targets)
    solve(skeleton, targets + 3.0)  # another frame in between
    assert np.array_equal(first, solve(skeleton, targets))
    assert np.array_equal(first, solve(other, targets))


def test_curvature_radius_of_a_bend_is_curvature_times_tube_radius():
    # a quarter circle of radius 4 sampled every 0.5 rad: curvature times tube radius 1 is 1/4
    angle = np.linspace(0, np.pi / 2, 9)
    arc = np.c_[4 * np.cos(angle), 4 * np.sin(angle), np.zeros_like(angle)]
    edges = np.c_[np.arange(8), np.arange(1, 9)]
    skeleton = relax.Skeleton(arc, np.ones(9), edges)
    kr = relax.curvature_radius(arc, skeleton)
    assert np.allclose(kr[1:-1], 0.25, atol=0.01)


def test_minimal_rotation_takes_one_unit_vector_onto_another_and_keeps_perpendiculars():
    rng = np.random.default_rng(3)
    source = relax.unit(rng.normal(size=(5, 3)))
    target = relax.unit(rng.normal(size=(5, 3)))
    vectors = np.cross(source, relax.unit(rng.normal(size=(5, 3))))  # perpendicular to source
    turned = relax.minimal_rotation(source, target, vectors)
    assert np.allclose(np.linalg.norm(turned, axis=1), np.linalg.norm(vectors, axis=1))
    assert np.allclose((turned * target).sum(1), 0, atol=1e-9)
    assert np.allclose(relax.minimal_rotation(source, source, vectors), vectors)


def test_decimation_spaces_nodes_by_chord_not_arc_and_closes_up_junction_clusters():
    # a chain that curls about 0.1 mm wide: its arc is long but its chord is not
    t = np.linspace(0, 40 * np.pi, 400)
    points = np.c_[0.02 * t, 0.1 * np.cos(t), 0.1 * np.sin(t)]
    edges = np.c_[np.arange(399), np.arange(1, 400)]
    keep = vessels.decimate(points, np.full(400, 0.3), edges)
    chords = np.linalg.norm(np.diff(points[keep], axis=0), axis=1)
    assert chords[:-1].min() >= 0.8 - 1e-9
    # two junctions 0.2 mm apart on a thick vessel are one junction after contraction
    points = np.array([[0, 0, 0], [0, 0, 5], [0.2, 0, 5], [-3, 0, 8], [3, 0, 8], [0, 3, 8.0]])
    chains = [(0, 1), (1, 2), (1, 3), (2, 4), (2, 5)]
    radius = np.full(6, 2.0)
    merged, kept = vessels.contract_short(points, radius, chains, {0, 1, 2, 3, 4, 5})
    assert len(kept) == 5 and len(merged) == 4


def test_rest_smoothing_bounds_the_turning_and_leaves_ends_and_good_lines_alone():
    n = 41
    x = np.arange(n) * 1.0
    zigzag = np.c_[x, 0.8 * (np.arange(n) % 2), np.zeros(n)]  # turns by about 78 degrees at a node
    edges = np.c_[np.arange(n - 1), np.arange(1, n)]
    radius = np.full(n, 1.2)
    normals = np.tile([0.0, 0.0, 1.0], (n, 1))
    hold = np.zeros(n)
    hold[[0, -1]] = 1.0
    smooth, report = relax.smooth_rest(zigzag, radius, edges, normals, hold)
    skeleton = relax.Skeleton(smooth, radius, edges)
    assert relax.curvature_radius(zigzag, skeleton).max() > 1.0
    assert relax.curvature_radius(smooth, skeleton).max() <= 0.5 + 1e-6
    assert np.allclose(smooth[[0, -1]], zigzag[[0, -1]], atol=0.01)  # held ends stay
    assert np.abs(smooth[:, 2]).max() < 1e-9  # no height gained or lost over the wall
    assert report["kr_after_max"] <= 0.5 + 1e-6 and report["nodes_over"] == 0
    # a line that already turns gently is returned unchanged
    arc = np.c_[np.cos(np.linspace(0, 1, n)) * 30, np.sin(np.linspace(0, 1, n)) * 30, np.zeros(n)]
    smooth_arc, _ = relax.smooth_rest(arc, radius, edges, normals, hold)
    assert np.abs(smooth_arc - arc).max() < 0.05


def test_the_trunk_through_a_junction_is_the_two_largest_calibres_that_do_not_fold_back():
    points = np.array([[0, 0, 0], [-3, 0, 0], [3, 0, 0], [0, 3, 0], [2.5, 1.0, 0]], float)
    radius = np.array([1.0, 1.0, 0.8, 0.5, 0.7])
    # neighbors 1 (west, 1.0), 2 (east, 0.8), 3 (north, 0.5), 4 (east-north-east, 0.9)
    pair = relax.through_pair(points, radius, 0, [1, 2, 3, 4])
    assert set(pair) == {1, 2}  # 4 is the second largest but nearly beside 2 on the same side...
    # the largest pair that opposes: 1 with 4 (cosine -0.93) beats 1 with 2 only when 4 is wider
    radius[4] = 0.95
    assert set(relax.through_pair(points, radius, 0, [1, 2, 3, 4])) == {1, 4}
    # nothing opposed: the most opposed pair
    fan = np.array([[0, 0, 0], [1, 0, 0], [0.8, 0.6, 0], [0.8, -0.6, 0]], float)
    assert len(set(relax.through_pair(fan, np.ones(4), 0, [1, 2, 3]))) == 2


def crossing_lines():
    """A thick line along x and a thin one along y that passes through it (overlapping walls)."""
    x = np.linspace(-6.0, 6.0, 13)
    thick = np.c_[x, np.zeros(13), np.zeros(13)]
    thin = np.c_[np.zeros(13), x, np.full(13, 0.3)]
    edges = np.c_[np.arange(12), np.arange(1, 13)]
    return thick, np.full(13, 1.5), thin, np.full(13, 0.6), edges


def test_the_thinner_line_is_moved_off_a_line_it_overlaps_along_the_wall_normal():
    thick, rt, thin, rn, edges = crossing_lines()
    normals = np.tile([0.0, 0.0, 1.0], (13, 1))
    count, depth = relax.wall_overlaps(thin, rn, edges, thick, rt, edges)
    assert count > 0 and depth > 1.0
    moved = relax.separate(
        thin, rn, edges, normals, np.zeros(13), thick, rt, edges, yield_ties=False
    )
    _, depth_after = relax.wall_overlaps(moved, rn, edges, thick, rt, edges)
    assert depth_after < 0.15 * depth  # what is left is between the displaced samples
    assert np.allclose(moved[:, :2], thin[:, :2])  # only along the wall normal
    assert (moved[:, 2] >= thin[:, 2]).all()  # outward
    # the thick line does not yield to the thinner one
    same = relax.separate(thick, rt, edges, normals, np.zeros(13), thin, rn, edges, False)
    assert same is thick


def test_a_clamped_node_does_not_move_and_separation_is_a_no_op_without_overlap():
    thick, rt, thin, rn, edges = crossing_lines()
    normals = np.tile([0.0, 0.0, 1.0], (13, 1))
    fixed = np.zeros(13)
    fixed[6] = 1.0
    moved = relax.separate(thin, rn, edges, normals, fixed, thick, rt, edges, False)
    assert np.array_equal(moved[6], thin[6])
    away = thin + np.array([0, 0, 20.0])
    far = relax.separate(away, rn, edges, normals, fixed, thick, rt, edges, False)
    assert far is away


def test_respacing_restores_the_spacing_of_a_smoothed_line_and_leaves_an_even_one():
    t = np.linspace(0, 1, 9)
    original = np.c_[10 * t, np.zeros(9), np.zeros(9)]
    edges = np.c_[np.arange(8), np.arange(1, 9)]
    hold = np.zeros(9)
    assert np.allclose(relax.respace(original, original, edges, hold), original)
    bunched = original.copy()
    bunched[1:-1, 0] = 10 * (t[1:-1] ** 2)  # nodes slid toward the start, as smoothing does
    bunched[1:-1, 1] = 0.3 * np.sin(np.pi * t[1:-1])
    out = relax.respace(bunched, original, edges, hold)
    step = np.linalg.norm(np.diff(out, axis=0), axis=1)
    assert step.max() / step.min() < 1.15
    assert np.array_equal(out[[0, -1]], bunched[[0, -1]])  # the ends stay
    assert 0.2 < out[4, 1] < 0.32  # and the line's shape stays (the bend is at mid-length)
    held = np.zeros(9)
    held[4] = 1.0  # a clamped node is not slid
    assert np.array_equal(relax.respace(bunched, original, edges, held)[4], bunched[4])
