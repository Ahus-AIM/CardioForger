"""CT mesh study: aorta measurements, scan-limited aorta extent and the swept extension."""

import inspect

import numpy as np
import pytest
import scipy.ndimage as ndi

from cardioforger.components.ct_mesh import aorta as A
from cardioforger.components.ct_mesh import labels as L


def test_centreline_profile_and_diameter_of_a_tilted_tube_mask():
    h = 1.0
    shape = (60, 60, 90)
    idx = np.indices(shape).transpose(1, 2, 3, 0) * h
    axis_x = 12.0 + 0.3 * idx[..., 2]  # tilted tube along z
    radius = np.where(idx[..., 2] < 20, 10.0 + 0.2 * (20 - idx[..., 2]), 10.0)  # flares at the base
    mask = np.hypot(idx[..., 0] - axis_x, idx[..., 1] - 30.0) <= radius
    mask &= (idx[..., 2] >= 5) & (idx[..., 2] <= 80)
    cl, _rad = A.centreline_from_mask(
        mask, h, np.zeros(3), np.array([12.0 + 1.5, 30.0, 5.0]), extend_mm=10.0
    )
    expected = (80 - 5) * np.sqrt(1 + 0.09)
    assert abs(cl.length - expected) < 6.0  # the end sits inside the lumen; the extension closes it
    assert np.linalg.norm(cl.tangents[len(cl.points) // 2] - [0.287, 0, 0.958]) < 0.05
    pts, tri = A.mask_surface(mask, np.full(3, h), np.zeros(3), sigma_voxels=0.5)
    cl = A.refine_centre(pts, tri, cl)
    rows = A.lumen_profile(pts, tri, cl, every_mm=5.0, s_range=(25.0, 50.0))
    assert len(rows) >= 4
    for r in rows:  # constant radius 10 (the oblique cut by the tilt is perpendicular here)
        assert abs(r["d_eq_mm"] - 20.0) < 1.0
        assert abs(r["d_max_mm"] - r["d_min_mm"]) < 1.5


def test_characteristic_diameters_find_sinus_and_junction():
    s = np.arange(0.0, 61.0)
    d = 23 + 10 * np.exp(-(((s - 15) / 6) ** 2)) + 0.1 * s
    rows = [
        {"s_mm": float(a), "d_eq_mm": float(b), "d_max_mm": float(b) + 2.0}
        for a, b in zip(s, d, strict=True)
    ]
    ch = A.characteristic_diameters(rows)
    assert abs(ch["sinus_s_mm"] - 15) <= 2
    assert ch["sinus_d_eq_mm"] > ch["stj_d_eq_mm"] > ch["annulus_d_eq_mm"] - 1
    assert ch["sinus_d_feret_max_mm"] > ch["sinus_d_eq_mm"]
    assert ch["ascending_d_eq_mm"] > 27.5


def test_disk_clearance_is_shorter_than_axis_length_for_an_oblique_tube():
    s = np.arange(0.0, 101.0)
    t = np.array([0.6, 0.0, 0.8])
    pts = np.array([10.0, 10.0, 0.0]) + s[:, None] * t
    cl = A.Centreline(pts, np.tile(t, (len(pts), 1)), 1.0)
    lo, hi = np.array([-50.0, -50.0, -5.0]), np.array([80.0, 50.0, 70.0])
    ext = A.fov_extent(cl, lo, hi, margin_mm=5.0)
    # the axis point reaches z = 65 at s = 81.25
    assert abs(ext["length_to_margin_mm"] - 80.0) <= 1.5
    assert ext["end_face"] == "superior" or ext["end_face"] == "right"
    disk = A.disk_clearance_length(cl, np.full(len(pts), 15.0), lo, hi, margin_mm=5.0)
    assert disk < ext["length_to_margin_mm"] - 10.0  # radius 15, sin(angle to z) = 0.6 -> 9 mm in z
    assert A.disk_clearance_length(cl, np.zeros(len(pts)), lo, hi, 5.0) >= disk


def _label_volume(descending=True):
    data = np.zeros((70, 60, 120), np.uint8)
    data[10:40, 10:40, 5:45] = int(L.Canon.LV)
    data[10:40, 10:40, 45:55] = 0
    # ascending aorta above the LV, along z
    zz, yy, xx = np.meshgrid(np.arange(120), np.arange(60), np.arange(70), indexing="ij")
    tube = (np.hypot(xx - 25, yy - 25) <= 8) & (zz >= 40)
    data[tube.transpose(2, 1, 0) & (data == 0)] = int(L.Canon.AORTA)
    if descending:
        tube2 = np.hypot(xx - 60, yy - 50) <= 6
        data[tube2.transpose(2, 1, 0)] = int(L.Canon.AORTA)
    for c in (L.Canon.LV_MYO, L.Canon.RV, L.Canon.LA, L.Canon.RA):
        data[2:6, 2:6, 2:6] = int(c)  # small blocks so that the chambers exist
    return L.LabelVolume(data, np.ones(3), np.zeros(3))


def test_aorta_path_mask_follows_the_root_component_and_crop_keeps_it():
    vol = _label_volume()
    keep = L.aorta_path_mask(vol, length_mm=30.0, coarse_mm=1.0)
    assert keep.any()
    idx = np.argwhere(keep)
    assert idx[:, 0].max() < 45  # the separate descending aorta (x ~ 60) is not reached
    assert idx[:, 2].max() <= 40 + 40  # path length 30 mm from the LV contact
    short = L.aorta_path_mask(vol, length_mm=10.0, coarse_mm=1.0)
    assert short.sum() < keep.sum()
    plain = L.crop_to_heart(vol, margin_mm=2.0)
    cropped = L.crop_to_heart(vol, margin_mm=2.0, keep=keep)
    assert cropped.data.shape[2] >= plain.data.shape[2]
    # default behavior is the box of the chambers plus the margin
    core = np.isin(vol.data, [1, 2, 3, 4, 5])
    idx = np.argwhere(core)
    lo = np.maximum(idx.min(0) - 2, 0)
    hi = np.minimum(idx.max(0) + 3, vol.data.shape)
    assert plain.data.shape == tuple(hi - lo)
    np.testing.assert_allclose(plain.origin, lo)


def test_mask_surface_of_a_sphere_gives_its_volume_and_radius():
    h = 1.0
    idx = np.indices((40, 40, 40)).transpose(1, 2, 3, 0)
    mask = np.linalg.norm(idx - 20, axis=3) <= 10.0
    pts, _tri = A.mask_surface(mask, np.full(3, h), np.zeros(3), sigma_voxels=0.0)
    r = np.linalg.norm(pts - 20, axis=1)
    assert abs(r.mean() - 10.0) < 0.6
    assert ndi.label(mask)[1] == 1


def _icosphere(radius, subdivisions):
    """Closed outward-oriented triangulated sphere."""
    t = (1 + 5**0.5) / 2
    v = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t)]
    v += [(0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    f = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4)]
    f += [(11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8)]
    f += [(3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    v = [np.array(p, float) / np.linalg.norm(p) for p in v]
    for _ in range(subdivisions):
        cache, nf = {}, []

        def mid(a, b, cache=cache):
            key = (min(a, b), max(a, b))
            if key not in cache:
                m = v[a] + v[b]
                v.append(m / np.linalg.norm(m))
                cache[key] = len(v) - 1
            return cache[key]

        for a, b, c in f:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            nf += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        f = nf
    return radius * np.array(v), np.array(f)


def _winding(points, tris, queries):
    """Exact generalized winding number (1 inside, 0 outside) of a closed triangle surface."""
    p = points[tris]
    a, b, c = (p[None, :, i, :] - queries[:, None, :] for i in range(3))
    la, lb, lc = (np.linalg.norm(x, axis=2) for x in (a, b, c))
    numerator = np.einsum("qfi,qfi->qf", a, np.cross(b, c))
    denominator = (
        la * lb * lc
        + np.einsum("qfi,qfi->qf", a, b) * lc
        + np.einsum("qfi,qfi->qf", b, c) * la
        + np.einsum("qfi,qfi->qf", c, a) * lb
    )
    return (2 * np.arctan2(numerator, denominator)).sum(1) / (4 * np.pi)


def _rotation(seed):
    q, r = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    return q * np.sign(np.diag(r))


@pytest.mark.parametrize("h", [0.8, 1.0, 1.4])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_voxeliser_agrees_with_exact_winding_numbers_on_rotated_shifted_shapes(h, seed):
    points, tris = _icosphere(6.3, 2)
    points = points * np.array([1.0, 0.8, 1.25]) @ _rotation(seed).T
    points = points + np.random.default_rng(10 + seed).uniform(-2, 2, 3)
    mask, lo = A.voxelize_closed_surface(points, tris, h)
    assert mask.dtype == bool
    np.testing.assert_allclose(lo, points.min(0) - 2 * h)
    expected_shape = np.ceil((points.max(0) + 2 * h - lo) / h).astype(int) + 1
    assert mask.shape == tuple(expected_shape)
    centres = lo + h * np.argwhere(np.ones(mask.shape, bool))
    winding = _winding(points, tris, centres).reshape(mask.shape)
    clear = (winding < 0.05) | (winding > 0.95)
    assert clear.mean() > 0.99
    assert not ((winding > 0.5) != mask)[clear].any()


@pytest.mark.parametrize("shift", [(0, 0, 0), (0.5, 0.5, 0.5), (0.1, 0.1, 0.1)])
def test_voxeliser_is_exact_when_grid_diagonals_pass_through_vertices_and_edges(shift):
    # Octahedron |x|+|y|+|z| < 4 with every vertex and edge midpoint on the grid lattice: the rays
    # along the grid axes and diagonals meet vertices and edges exactly.
    points = np.array([[4, 0, 0], [-4, 0, 0], [0, 4, 0], [0, -4, 0], [0, 0, 4], [0, 0, -4]], float)
    tris = np.array(
        [[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4], [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]]
    )
    mask, lo = A.voxelize_closed_surface(points + shift, tris, 1.0)
    centres = lo + np.argwhere(np.ones(mask.shape, bool)) - np.array(shift)
    l1 = np.abs(centres).sum(1).reshape(mask.shape)
    clear = np.abs(l1 - 4.0) > 1e-9  # centers on a face or edge belong to neither side
    assert clear.sum() > 0 and not ((l1 < 4.0) != mask)[clear].any()


def test_voxeliser_volume_matches_the_mesh_volume():
    points, tris = _icosphere(14.0, 3)
    a, b, c = (points[tris[:, i]] for i in range(3))
    volume = float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6)
    mask, _lo = A.voxelize_closed_surface(points + 0.37, tris, 1.0)
    assert mask.sum() == pytest.approx(volume, rel=0.01)


def test_voxeliser_names_an_open_surface_instead_of_choosing_an_axis():
    points, tris = _icosphere(7.0, 2)
    with pytest.raises(A.VoxeliserParityError, match="disagrees at"):
        A.voxelize_closed_surface(points, tris[1:], 1.0)  # one triangle missing


def test_voxeliser_does_not_use_vtk():
    source = inspect.getsource(A.voxelize_closed_surface) + inspect.getsource(A._axis_parity)
    assert "vtk" not in source and "pyvista" not in source
