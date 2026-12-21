from types import SimpleNamespace

import numpy as np
import pytest

from cardioforger.diagnostics.connected_flow_video import native_cuts
from cardioforger.diagnostics.flow_slices import native_cell_values, voxel_plane_sections
from cardioforger.flow.flow_tracers import MACVelocityGrid


def plane(normal=(0.0, 0.0, 1.0), origin=(0.0, 0.0, 0.0)):
    normal = np.asarray(normal)
    u = np.array([1.0, -1.0, 0.0]) if normal[0] else np.array([1.0, 0.0, 0.0])
    u /= np.linalg.norm(u)
    return {"u": u, "v": np.cross(normal, u), "normal": normal, "origin": np.array(origin)}


def polygon_area(polygon):
    return 0.5 * np.abs(
        np.sum(
            polygon[..., 0] * np.roll(polygon[..., 1], -1, axis=1)
            - polygon[..., 1] * np.roll(polygon[..., 0], -1, axis=1),
            axis=1,
        )
    )


def test_axial_sections_are_actual_1p5mm_cube_faces():
    ids, polygons = voxel_plane_sections(
        (3, 3, 3), np.zeros(3), 0.0015, plane(), ([-10, -10], [10, 10])
    )
    assert len(ids) == 4
    np.testing.assert_array_equal(ids[:, 2], 0)
    np.testing.assert_allclose(polygon_area(polygons), 1.5**2)
    np.testing.assert_allclose(np.ptp(polygons, axis=1), 1.5)


def test_face_coincident_plane_does_not_duplicate_adjacent_cell_colors():
    ids, _ = voxel_plane_sections(
        (3, 3, 3), np.zeros(3), 0.0015, plane(origin=(0, 0, 0.75)), ([-10, -10], [10, 10])
    )
    assert len(ids) == 4
    np.testing.assert_array_equal(ids[:, 2], 0)


def test_oblique_section_is_a_hexagon_of_the_cube_not_a_display_square():
    p = plane(np.ones(3) / np.sqrt(3))
    ids, polygons = voxel_plane_sections((2, 2, 2), np.zeros(3), 0.0015, p, ([-10, -10], [10, 10]))
    assert len(ids) == 1
    np.testing.assert_allclose(polygon_area(polygons), 3 * np.sqrt(3) / 4 * 1.5**2)
    reconstructed = polygons[0, :, :1] * p["u"] + polygons[0, :, 1:] * p["v"]
    assert np.all(np.abs(reconstructed) <= 0.75000000001)
    np.testing.assert_allclose(reconstructed @ p["normal"], 0, atol=1e-14)
    assert len(np.unique(np.round(reconstructed, 10), axis=0)) == 6


def test_colors_use_opposing_native_faces_and_boolean_mask_without_interpolation():
    i, j, k = np.indices((3, 3, 3))
    raw = np.array([2 * i, 4 * j, 6 * k], dtype=float)
    mask = np.ones((3, 3, 3), dtype=bool)
    mask[1, 0, 0] = False
    field = MACVelocityGrid(raw.copy(), mask, np.zeros(3), 0.0015)
    ids = np.array([[0, 0, 0], [1, 0, 0]])
    selected, _, velocity = native_cell_values(field, ids, np.zeros((2, 12, 2)))
    np.testing.assert_array_equal(selected, [[0, 0, 0]])
    np.testing.assert_array_equal(velocity, [[1, 2, 3]])
    np.testing.assert_array_equal(field.velocity_m_s, raw)


def test_integer_crops_preserve_world_voxel_positions_and_values():
    p = plane()
    geometry = SimpleNamespace(VIEWS={"view": p}, LIMITS={"view": ([-10, -10], [10, 10])})
    full = MACVelocityGrid(np.ones((3, 5, 5, 5)), np.ones((5, 5, 5), bool), np.zeros(3), 0.0015)
    cropped = MACVelocityGrid(
        full.velocity_m_s[:, 1:].copy(),
        full.fluid_mask[1:].copy(),
        np.array([0.0015, 0, 0]),
        0.0015,
    )
    templates = {}
    original = native_cuts(full, geometry, ["view"], templates)["view"]
    result = native_cuts(cropped, geometry, ["view"], templates)["view"]
    keep = original[4][:, 0] >= 1
    np.testing.assert_allclose(result[3], original[3][keep], atol=1e-12)
    np.testing.assert_allclose(result[2], original[2][keep])
    cropped.origin_m[0] += 0.0002
    with pytest.raises(ValueError, match="does not align"):
        native_cuts(cropped, geometry, ["view"], templates)
