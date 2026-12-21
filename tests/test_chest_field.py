"""Smooth chest field: analytic phantoms, coverage, checksums and a NumPy reference query."""

import numpy as np
import pytest
import torch

from cardioforger.anatomy import chest_field as cf
from cardioforger.anatomy import labels as label_codes

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
DEVICE = "cuda"
UNKNOWN = label_codes.UNKNOWN


def make_field(labels, spacing=1.0, sigma=0.75, grid_spacing=None, outside_code=None):
    """Field on the label grid (or a finer/shifted one) from a label volume."""
    grid_spacing = spacing if grid_spacing is None else grid_spacing
    n = np.ceil((np.array(labels.shape) - 1) * spacing / grid_spacing).astype(int) + 1
    codes, index, weight = cf.smoothed_top_two(
        labels,
        label_origin_mm=np.zeros(3),
        label_spacing_mm=spacing,
        grid_shape=tuple(n),
        grid_origin_mm=np.zeros(3),
        grid_spacing_mm=grid_spacing,
        sigma_mm=sigma * spacing,
        device=DEVICE,
        outside_code=outside_code,
    )
    return cf.ChestField(index, weight, codes, np.zeros(3), grid_spacing)


def sphere_labels(radius=12.3, size=41, centre=20.2):
    g = np.indices((size,) * 3).astype(float)
    r = np.sqrt(((g - centre) ** 2).sum(0))
    return np.where(r <= radius, 63, 0).astype(np.uint8), np.full(3, centre)


def test_sphere_boundary_is_a_level_set_near_the_analytic_surface():
    labels, centre = sphere_labels()
    field = make_field(labels, grid_spacing=0.5)
    # classification of points straddling the analytic surface
    rng = np.random.default_rng(0)
    direction = rng.normal(size=(4000, 3))
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    for offset, expected in ((-0.45, 63), (0.45, 0)):
        points = centre + direction * (12.3 + offset)
        assert np.mean(field.classify(points, DEVICE) == expected) > 0.995
    # the surface lies within 0.5 voxel (the binary voxelisation limit) of the sphere, 0.15 on mean
    vertices, triangles = field.surface({63}, lo_mm=(2, 2, 2), hi_mm=(38, 38, 38), device=DEVICE)
    radius = np.linalg.norm(vertices - centre, axis=1)
    assert np.abs(radius - 12.3).max() < 0.5 and np.abs(radius - 12.3).mean() < 0.15
    a, b, c = (vertices[triangles[:, k]] for k in range(3))
    normal = np.cross(b - a, c - a)
    outward = ((a + b + c) / 3 - centre) * normal
    assert (outward.sum(1) > 0).mean() > 0.99


def test_plate_two_voxels_thick_survives_smoothing():
    labels = np.zeros((30, 30, 30), np.uint8)
    labels[:, :, 14:16] = 52  # 2 voxels thick
    field = make_field(labels, grid_spacing=0.25)
    z = np.linspace(8, 22, 561)
    points = np.column_stack([np.full_like(z, 14.5), np.full_like(z, 14.5), z])
    inside = field.classify(points, DEVICE) == 52
    thickness = inside.sum() * (z[1] - z[0])
    assert 1.5 <= thickness <= 2.5  # 2 voxels, within half a voxel
    assert abs(z[inside].mean() - 14.5) < 0.1  # centered where the plate is (voxels 14 and 15)


def test_three_class_junction_boundaries_follow_the_wedges():
    size = 41
    g = np.indices((size, size, 3)).astype(float)
    x, y = g[0] - 20.0, g[1] - 20.0
    angle = np.degrees(np.arctan2(y, x)) % 360
    labels = (1 + (angle // 120)).astype(np.uint8)
    field = make_field(labels, grid_spacing=0.5)
    rng = np.random.default_rng(1)
    r = rng.uniform(4, 17, 6000)
    phi = rng.uniform(0, 360, 6000)
    # stay at least 0.4 voxel (angular) from the boundary rays
    distance = np.abs(((phi + 60) % 120) - 60) * np.pi / 180 * r
    keep = distance > 0.4
    points = np.column_stack(
        [20 + r * np.cos(np.radians(phi)), 20 + r * np.sin(np.radians(phi)), np.full_like(r, 1.0)]
    )
    expected = 1 + (phi // 120).astype(int)
    result = field.classify(points[keep], DEVICE)
    assert np.mean(result == expected[keep]) > 0.99


def test_unknown_coverage_stays_unknown():
    labels = np.full((20, 20, 20), 98, np.uint8)
    field = make_field(labels, grid_spacing=1.0)
    field.weight[8:12, 8:12, 8:12] = 0
    field.release()
    centre = np.array([[10.0, 10.0, 10.0], [9.2, 10.0, 10.0]])
    result = field.classify(centre, DEVICE)
    assert (result == UNKNOWN).all()
    assert field.classify(
        np.array([[3.0, 3.0, 3.0], [-5.0, 0.0, 0.0], [40.0, 3.0, 3.0]]), DEVICE
    ).tolist() == [
        98,
        UNKNOWN,
        UNKNOWN,
    ]
    codes, weights = field.leading(centre, DEVICE)
    assert (codes == UNKNOWN).all() and (weights == 0).all()
    surface_vertices, _ = field.surface({98}, lo_mm=(5, 5, 5), hi_mm=(15, 15, 15), device=DEVICE)
    assert len(surface_vertices) == 0  # no surface through or around missing coverage


def test_outside_code_fills_beyond_the_labels_only():
    labels = np.full((10, 10, 10), 98, np.uint8)
    codes, index, weight = cf.smoothed_top_two(
        labels,
        label_origin_mm=np.zeros(3),
        label_spacing_mm=1.0,
        grid_shape=(14, 10, 10),
        grid_origin_mm=np.array([-2.0, 0, 0]),
        grid_spacing_mm=1.0,
        sigma_mm=0.75,
        device=DEVICE,
        outside_code=0,
    )
    field = cf.ChestField(index, weight, codes, np.array([-2.0, 0, 0]), 1.0)
    assert field.classify(np.array([[-2.0, 5, 5], [3.0, 5, 5]]), DEVICE).tolist() == [0, 98]


def test_save_load_round_trip_with_checksum(tmp_path):
    labels, _ = sphere_labels(size=24, radius=7.0, centre=11.5)
    field = make_field(labels)
    field.provenance = np.arange(np.prod(field.shape), dtype=np.uint8).reshape(field.shape) % 5
    manifest = cf.save(field, tmp_path / "f", provenance={"source": "phantom"})
    loaded = cf.load(tmp_path / "f", verify=True)
    assert isinstance(loaded.class_index, np.memmap)
    np.testing.assert_array_equal(loaded.class_index, field.class_index)
    np.testing.assert_array_equal(loaded.weight, field.weight)
    np.testing.assert_array_equal(loaded.provenance, field.provenance)
    assert loaded.sha256() == manifest["decoded_sha256"] == field.sha256()
    points = np.array([[11.5, 11.5, 11.5], [2.0, 2.0, 2.0], [11.5, 11.5, 4.1]])
    np.testing.assert_array_equal(loaded.classify(points, DEVICE), field.classify(points, DEVICE))
    del loaded
    weight_file = tmp_path / "f" / cf.WEIGHT_FILE
    raw = bytearray(weight_file.read_bytes())
    raw[-1] ^= 0x7F
    weight_file.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="checksum"):
        cf.load(tmp_path / "f", verify=True)


def reference_leading(field, points):
    """NumPy trilinear accumulation per class, one point at a time."""
    table = field.codes
    out_codes = np.full((len(points), 2), UNKNOWN, np.uint16)
    out_weights = np.zeros((len(points), 2))
    shape = np.array(field.shape)
    for n, p in enumerate(points):
        u = (p - field.origin_mm) / field.spacing_mm
        i0 = np.floor(u).astype(int)
        t = u - i0
        total, coverage = {}, 0.0
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    ix = i0 + np.array([dx, dy, dz])
                    if np.any(ix < 0) or np.any(ix >= shape):
                        continue
                    c = np.prod(np.where((dx, dy, dz), t, 1 - t))
                    w = field.weight[tuple(ix)].astype(float) / 255
                    if w[0] > 0:
                        coverage += c
                    for slot in range(2):
                        if w[slot] > 0:
                            k = int(field.class_index[tuple(ix)][slot])
                            total[k] = total.get(k, 0.0) + c * w[slot]
        if coverage < cf.COVERAGE_MIN or not total:
            continue
        order = sorted(total, key=lambda k: -total[k])
        for slot, k in enumerate(order[:2]):
            out_codes[n, slot] = table[k]
            out_weights[n, slot] = total[k]
    return out_codes, out_weights


def test_gpu_query_matches_a_numpy_reference():
    rng = np.random.default_rng(3)
    labels = rng.integers(0, 4, (16, 16, 16)).astype(np.uint8) * 7
    # blocky random phantom: smoothing mixes up to many classes per voxel
    field = make_field(labels, sigma=0.6)
    points = rng.uniform(-1.0, 16.0, (3000, 3))
    codes, weights = field.leading(points, DEVICE)
    ref_codes, ref_weights = reference_leading(field, points)
    first = field.classify(points, DEVICE)
    np.testing.assert_array_equal(first, ref_codes[:, 0])
    np.testing.assert_allclose(weights[:, 0], ref_weights[:, 0], atol=2e-6)
    np.testing.assert_allclose(weights[:, 1], ref_weights[:, 1], atol=2e-6)
    # second class where its weight is clearly separated from a tie
    clear = ref_weights[:, 0] - ref_weights[:, 1] > 1e-4
    clear &= (ref_weights[:, 1] > 1e-4) & (ref_weights[:, 1] - 0 > 0)
    np.testing.assert_array_equal(codes[clear, 0], ref_codes[clear, 0])


def test_code_volume_marks_missing_coverage():
    labels = np.full((6, 6, 6), 99, np.uint8)
    field = make_field(labels)
    field.weight[2, 2, 2] = 0
    volume = field.code_volume()
    assert volume[2, 2, 2] == UNKNOWN and volume[0, 0, 0] == 99


# ---------------------------------------------------------------------- the us map
def us_phantom():
    """Lung (x < 30), wall (x >= 30), a rib block and a fixed liver block in a 60 mm cube."""
    labels = np.full((60, 60, 60), 98, np.uint8)
    labels[:30] = 63
    labels[:, 50:, :] = 70  # fixed organ
    labels[22:26, 5:45, 10:20] = 28  # rib
    return labels


def make_us_map(translation=(3.0, 0.0, 0.0), sigma=100.0, rib_shift=(0.0, 0.0, 2.0)):
    from cardioforger.anatomy.chest_field_us import UsChestMap

    field = make_field(us_phantom(), sigma=0.5)
    pose = {
        "pivot_mm": [24.0, 25.0, 15.0],
        "translation_mm": list(rib_shift),
        "rotation_vector_rad": [0.0, 0.0, 0.0],
    }
    return field, UsChestMap(
        field,
        centre_mm=[30.0, 25.0, 30.0],
        translation_mm=translation,
        sigma_mm=sigma,
        bone_poses={28: pose},
        lung_codes=[63],
        movable_wall_codes=[98],
        bone_codes=[28],
        device=DEVICE,
    )


def test_interior_material_follows_direct_us_ownership_paths():
    from cardioforger.anatomy.chest_interior import ChestInterior, InteriorChest

    field, us = make_us_map(translation=(3.0, -3.0, 0.0), rib_shift=(0.0, 0.0, 3.0))
    points = np.array([[40, 25, 30], [14, 25, 30], [35, 54, 45], [24, 30, 19], [10, 51, 30]])
    overlay = np.zeros((60, 60, 60), dtype=np.uint8)
    # The last marker is intentionally in liver, where a vacated-wall fill can read
    # a lung code from its helper but has no direct source ownership for lung density.
    overlay[tuple(points.T)] = [5, 11, 9, 1, 11]
    classes = {
        98: {"name": "Muscle (other)", "category": "muscle"},
        63: {"name": "Lung", "category": "lung"},
        70: {"name": "Liver", "category": "organ"},
        28: {"name": "Rib 3", "category": "bone"},
    }
    asset = ChestInterior(overlay, (0, 0, 0), 1.0, (0, 0, 0), {})
    posed = us.forward(torch.as_tensor(points, dtype=torch.float32, device=DEVICE)).cpu().numpy()
    posed[3] = points[3] + [0, 0, 3]
    prepared = InteriorChest(us, asset, classes, device=DEVICE, values=(1, 5, 9, 11))
    fixed = InteriorChest(field, asset, classes, device=DEVICE, values=(1, 5, 9, 11))
    source_codes = fixed.classify(points)
    assert source_codes.tolist() == [4005, 4011, 4009, 4001, 70]
    assert prepared.classify(posed[:2]).tolist() == [4005, 4011]
    assert prepared.classify(points[:2]).tolist() == [98, 63]
    assert prepared.classify(points[2:3]).tolist() == [4009]
    assert prepared.classify(posed[2:3]).tolist() == [70]
    assert prepared.classify(posed[3:4]).tolist() == [4001]
    assert prepared.classify(points[3:4]).tolist() == [28]
    assert prepared.classify(posed[4:]).tolist() == us.classify(posed[4:]).tolist()


def test_us_map_classification_does_not_depend_on_the_pass_size():
    _field, us = make_us_map()
    axis = np.arange(-5.0, 50.0, 1.7)
    points = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), -1).reshape(-1, 3)
    reference = us.classify(points)
    for chunk in (1000, 4096, 1 << 22):
        np.testing.assert_array_equal(us.classify(points, chunk=chunk), reference)


def test_us_map_moves_lung_wall_boundary_by_the_gaussian_and_keeps_fixed_organs():
    _field, us = make_us_map()
    # the lung/wall boundary x = 30 moves to about 30 + 3 * weight
    probe = np.array(
        [[31.5, 30.0, 40.0], [35.0, 30.0, 40.0], [31.5, 55.0, 40.0], [10.0, 55.0, 40.0]]
    )
    result = us.classify(probe)
    assert result.tolist() == [63, 98, 70, 70]  # lung pushed past x = 30; organ unmoved
    # air-free phantom: nothing becomes unknown inside the grid
    assert (us.classify(np.array([[10.0, 10.0, 40.0], [45.0, 20.0, 5.0]])) != UNKNOWN).all()
    assert us.classify(np.array([[-30.0, 10.0, 10.0]])).tolist() == [UNKNOWN]


def test_us_map_inverse_residual_and_iterations():
    _field, us = make_us_map(translation=(12.0, -9.0, 6.0), sigma=60.0)
    rng = np.random.default_rng(5)
    points = torch.tensor(rng.uniform(-30, 90, (200000, 3)), dtype=torch.float32, device=DEVICE)
    x = us.inverse(points)
    assert us.report.iterations <= 20 and us.report.residual_mm < 5e-4
    c, t, s = np.array([30.0, 25.0, 30.0]), np.array([12.0, -9.0, 6.0]), 60.0
    x64, p64 = x.double().cpu().numpy(), points.double().cpu().numpy()
    forward = x64 + np.exp(-((x64 - c) ** 2).sum(1) / (2 * s * s))[:, None] * t
    assert np.abs(forward - p64).max() < 5e-4  # FP32 inverse checked in FP64
    with pytest.raises(ValueError, match="invertible"):
        make_us_map(translation=(150.0, 0, 0), sigma=100.0)


def test_us_map_moves_the_rib_rigidly_and_overrides_the_layer():
    _field, us = make_us_map(translation=(0.0, 0.0, 0.0), sigma=100.0, rib_shift=(0.0, 0.0, 3.0))
    # rib block z 10..20 (voxels 10..19 centers, faces at 9.5 and 19.5); shifted by +3 mm
    inside_after = np.array([[24.0, 25.0, 21.5]])  # above the old block: now rib
    outside_after = np.array([[24.0, 25.0, 11.0]])  # old block bottom: no longer rib
    assert us.classify(inside_after).tolist() == [28]
    assert us.classify(outside_after).tolist() != [28]
