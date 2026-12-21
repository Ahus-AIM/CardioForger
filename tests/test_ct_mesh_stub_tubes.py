"""CT mesh end tubes: analytic stub tubes, planar cut faces and rim loops of the surface."""

import itertools

import numpy as np
import pytest

from cardioforger.components.ct_mesh import stub_tubes as ST
from cardioforger.components.ct_mesh import tetmesh as T


def _vessel(axis_pts, radius, shape=(90, 90, 90), h=1.0, ch=4):
    """Blood mask: a vessel of ``radius`` around the polyline ``axis_pts`` (mm)."""
    grid = np.stack(np.meshgrid(*[np.arange(s) * h for s in shape], indexing="ij"), -1)
    d = np.full(shape, np.inf)
    for a, b in itertools.pairwise(axis_pts):
        ab = b - a
        t = np.clip(((grid - a) @ ab) / (ab @ ab), 0, 1)
        d = np.minimum(d, np.linalg.norm(grid - (a + t[..., None] * ab), axis=-1))
    blood = np.zeros(shape, np.uint8)
    blood[d <= radius] = ch
    return blood


def _cut(centre, normal, radius):
    return {
        "name": "superior_vena_cava",
        "centre_mm": list(centre),
        "normal": list(normal),
        "lumen_radius_mm": radius,
    }


def test_straight_tilted_vessel_gets_a_tube_with_a_perpendicular_end_plane():
    axis = np.array([0.0, 0.3, 1.0])
    axis /= np.linalg.norm(axis)
    start = np.array([45.0, 30.0, 8.0])
    end = start + 62.0 * axis
    blood = _vessel(np.array([start, end]), 6.0)
    # the cut plane of the length rule is not perpendicular to the vessel
    tilted = np.array([0.0, 0.0, 1.0])
    cut = _cut(start + 55.0 * axis, tilted, 6.0)
    blood[:, :, int((start + 55.0 * axis)[2]) + 2 :] = 0
    report = ST.apply(blood, [cut], 1.0, length_mm=12.0, names=("superior_vena_cava",))
    assert "skipped" not in report[0]
    # the tube is straight and the cut now lies perpendicular to its axis
    assert np.degrees(np.arccos(abs(np.array(cut["normal"]) @ axis))) < 3.0
    idx = np.argwhere(blood == 4).astype(float)
    t = (idx - np.array(cut["centre_mm"])) @ np.array(cut["normal"])
    assert t.max() <= 0.8  # nothing beyond the end plane
    section = idx[np.abs(t + 5.0) < 0.5]
    area = len(section)
    assert abs(area - np.pi * 36.0) < 0.15 * np.pi * 36.0
    assert report[0]["curved"] is False


def test_bent_vessel_gets_a_curved_tube_and_the_end_follows_the_run():
    pts = np.array([[20.0, 45.0, 10.0], [45.0, 45.0, 28.0], [58.0, 45.0, 55.0], [60.0, 45.0, 75.0]])
    blood = _vessel(pts, 5.0)
    # cut where the vessel is already running almost along z, cut plane tilted by 40 degrees
    centre = np.array([59.0, 45.0, 66.0])
    n_old = np.array([np.sin(0.7), 0.0, np.cos(0.7)])
    blood[:, :, 67:] = 0
    cut = _cut(centre, n_old, 5.0)
    report = ST.apply(blood, [cut], 1.0, length_mm=30.0, names=("superior_vena_cava",))
    assert "skipped" not in report[0], report
    assert report[0]["curved"] is True
    run = np.array([2.0, 0.0, 20.0])
    run /= np.linalg.norm(run)
    assert np.degrees(np.arccos(np.array(cut["normal"]) @ run)) < 12.0
    assert (blood == 4).sum() > 1500


def test_cut_face_vertices_and_rim_loop_lie_on_the_cut_plane():
    # open cylinder of radius 5 (cavity surface, class 1) along z, closed by an annular cut
    # face (class 0) at z = 0 with a ragged rim: every second rim vertex is 1.2 mm off plane
    n = 24
    ang = np.arange(n) * 2 * np.pi / n
    off = np.where(np.arange(n) % 2 == 0, 1.2, 0.0)
    rim = np.stack([5 * np.cos(ang), 5 * np.sin(ang), -off], 1)
    outer = np.stack([9 * np.cos(ang), 9 * np.sin(ang), np.zeros(n)], 1)
    far = np.stack([5 * np.cos(ang), 5 * np.sin(ang), -10 * np.ones(n)], 1)
    pts = np.vstack([rim, outer, far])
    tris, cls = [], []
    for k in range(n):
        k2 = (k + 1) % n
        tris += [[k, k2, n + k2], [k, n + k2, n + k]]  # annulus (class 0)
        cls += [0, 0]
        tris += [[k, 2 * n + k2, k2], [k, 2 * n + k, 2 * n + k2]]  # cavity wall (class 1)
        cls += [1, 1]
    tris = np.array(tris)
    cls = np.array(cls)
    cut = _cut([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 5.0)
    p1 = pts.copy()
    T.snap_cut_faces(p1, tris, [cut], slab_mm=2.0)
    assert np.abs(p1[:n, 2]).max() < 1e-9
    assert np.abs(p1[n : 2 * n, 2]).max() < 1e-9
    p2 = pts.copy()
    moved = T.plane_cut_rim_loops(p2, tris, cls, [cut], rings=3)
    assert moved == n
    assert np.abs(p2[:n, 2]).max() < 1e-9
    # the cavity wall below follows by a decaying fraction, the far ring does not move
    assert 0.0 < np.abs(p2[2 * n :, 2] - pts[2 * n :, 2]).max() < 1.2
    assert np.allclose(p2[2 * n :, :2], pts[2 * n :, :2])


def test_rim_targets_lie_in_the_plane_on_an_even_ellipse():
    rng = np.random.default_rng(1)
    n = 48
    th = np.arange(n) * 2 * np.pi / n + rng.normal(size=n) * 0.04
    r = 1.0 + 0.06 * rng.normal(size=n)
    pts = np.c_[12 * r * np.cos(th), 8 * r * np.sin(th), 0.8 * rng.normal(size=n)]
    t = T._smooth_rim_targets(pts, np.zeros(3), np.array([0.0, 0.0, 1.0]))
    assert np.abs(t[:, 2]).max() < 1e-9
    ell = np.hypot(t[:, 0] / 12.0, t[:, 1] / 8.0)
    assert np.abs(ell - ell.mean()).max() < 0.02  # on one ellipse
    order = np.argsort(np.arctan2(t[:, 1] / 8.0, t[:, 0] / 12.0))
    edges = np.linalg.norm(np.diff(t[order], axis=0, append=t[order][:1]), axis=1)
    assert edges.std() / edges.mean() < 0.05  # even spacing
    assert np.abs(t - pts).max() < 3.0  # a small move for a nearly even loop


def _noisy_tube_mesh():
    from test_ct_mesh_morph_veins import _tube

    m = _tube(r_in=4.0, wall=3.0, length=12.0, n_circ=24, layers=6)
    nodes = np.asarray(m["nodes"], float) * 1e3
    n_circ = 24
    top = np.flatnonzero(np.isclose(nodes[:, 2], 12.0))
    rim = top[np.linalg.norm(nodes[top][:, :2], axis=1) < 4.5]
    assert len(rim) == n_circ
    rng = np.random.default_rng(3)
    nodes[rim, 2] += rng.uniform(-0.3, 0.3, n_circ)
    tris = np.asarray(m["triangles"])
    ids = np.asarray(m["surface_ids"])
    cavity = ids == 133
    closure = np.asarray(m["closure_copy"], bool)
    keep = cavity & ~closure
    return nodes, np.asarray(m["cells"]), tris[keep], np.ones(keep.sum(), int), rim


def test_rim_polish_moves_the_rim_into_the_plane_without_inverting_cells():
    nodes, cells, tris, cls, rim = _noisy_tube_mesh()
    cut = {
        "name": "pulmonary_vein",
        "centre_mm": [0.0, 0.0, 12.0],
        "normal": [0.0, 0.0, 1.0],
        "lumen_radius_mm": 4.0,
    }
    floor = float(T.tet_quality(nodes, cells)[2].min())
    out, rep = T.planarize_cut_rims(nodes, cells, tris, cls, [cut], rings=3)
    assert np.abs(out[rim, 2] - 12.0).max() < 0.05
    vol, _q, dmin, _ = T.tet_quality(out, cells)
    assert (vol > 0).all()
    assert dmin.min() >= min(floor, T.tet_quality(nodes, cells)[2].min()) - 1e-6
    assert rep["moved_nodes"] >= len(rim)


def test_straight_cut_length_follows_the_bend_of_a_vessel():
    from cardioforger.components.ct_mesh import walls as W

    shape = (60, 60, 90)
    grid = np.stack(np.meshgrid(*[np.arange(s) for s in shape], indexing="ij"), -1).astype(float)
    # straight along z up to z = 50, then bent away in x
    path = np.array([[30.0, 30.0, 0.0], [30.0, 30.0, 50.0], [50.0, 30.0, 70.0]])
    d = np.full(shape, np.inf)
    for a, b in itertools.pairwise(path):
        ab = b - a
        t = np.clip(((grid - a) @ ab) / (ab @ ab), 0, 1)
        d = np.minimum(d, np.linalg.norm(grid - (a + t[..., None] * ab), axis=-1))
    mask = d <= 5.0
    src = np.zeros(shape, bool)
    src[:, :, :2] = mask[:, :, :2]
    g = W.geodesic_distance(mask, src, 1.0)
    k = W.straight_cut_length(mask, g, 1.0, 70.0, 30.0, tol_mm=1.5, min_length_mm=20.0)
    assert k is not None and 48.0 <= k <= 56.0  # the straight run ends near the bend


def _straight_vein(length=70):
    from cardioforger.components.ct_mesh import walls as W

    sh = (length + 40, 70, 70)
    g = np.stack(np.meshgrid(*[np.arange(s) for s in sh], indexing="ij"), -1).astype(float)
    blob = np.linalg.norm(g - [25, 35, 35], axis=-1) <= 14
    tube = (g[..., 0] >= 25) & (np.hypot(g[..., 1] - 35, g[..., 2] - 35) <= 4.5)
    return W, blob | tube, blob


def test_vein_cut_records_its_trunk_topology_and_a_round_tube_spec():
    W, mask, blob = _straight_vein()
    p = W.WallParams(h_mm=1.0)
    p.cut_vein = 30.0
    p.pv_tube = True
    _kept, cuts = W.truncate_veins(mask, blob, 1.0, p, "pulmonary_vein", [])
    assert len(cuts) == 1
    cut = cuts[0]
    assert cut["trunk_topology"][0]["branches_at_end"] == 0
    assert cut["stopped_by"] == "cut_vein_length"
    assert cut["lumen_radius_mm"] == pytest.approx(4.5, abs=0.4)
    assert abs(cut["normal"][0]) > 0.99  # the vein runs along x
    assert 55.0 < cut["centre_mm"][0] < 70.0


def test_stub_wall_extra_defaults_off():
    from cardioforger.components.ct_mesh import walls as W

    p = W.WallParams()
    assert p.stub_wall_extra_mm == 0.0
    assert p.pv_tube is False


def test_proximal_calibre_of_a_label_that_fades_away_from_the_atrium():
    from cardioforger.components.ct_mesh import walls as W

    sh = (110, 50, 50)
    g = np.stack(np.meshgrid(*[np.arange(s) for s in sh], indexing="ij"), -1).astype(float)
    x = g[..., 0]
    radius = np.where(x < 60, 8.0, 3.0)  # 8 mm radius for 60 mm, then 3 mm
    tube = (x >= 5) & (np.hypot(g[..., 1] - 25, g[..., 2] - 25) <= radius)
    src = tube & (x <= 7)
    out = W.proximal_calibre_area(tube, src, 1.0, 75.0, 12.0)
    assert out is not None
    ref, end = out
    assert ref == pytest.approx(np.pi * 8.0**2, rel=0.15)
    assert end < 0.3 * ref
    # a label that keeps its calibre is left alone
    steady = (x >= 5) & (np.hypot(g[..., 1] - 25, g[..., 2] - 25) <= 8.0)
    assert W.proximal_calibre_area(steady, steady & (x <= 7), 1.0, 70.0, 12.0) is None
