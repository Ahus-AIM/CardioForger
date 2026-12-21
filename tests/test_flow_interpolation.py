from types import SimpleNamespace

import numpy as np
import pytest

from cardioforger.diagnostics.connected_flow_video import (
    direction_colors,
    native_cuts,
    projected_direction,
)
from cardioforger.diagnostics.flow_interpolation import (
    CentredField,
    blend_samples,
    cell_centred_velocity,
    interpolated_cut,
    pixel_template,
    sample_normalised,
)
from cardioforger.diagnostics.inspection_bundle import flow_limitations
from cardioforger.flow.flow_tracers import MACVelocityGrid

H = 0.0015
ORIGIN = np.array([0.01, -0.02, 0.03])


def mac_field(function, shape=(8, 8, 8), mask=None):
    """MAC lower-face field of ``function(points_m) -> (n, 3)``; faces sit half a cell low."""
    index = np.indices(shape).reshape(3, -1).T
    faces = np.empty((3, *shape))
    for component in range(3):
        position = ORIGIN + index * H
        position[:, component] -= H / 2
        faces[component] = function(position)[:, component].reshape(shape)
    fluid = np.ones(shape, dtype=bool) if mask is None else mask
    return MACVelocityGrid(faces, fluid, ORIGIN.copy(), H)


def linear(points):
    matrix = np.array([[1.0, 2.0, -3.0], [0.5, -1.0, 4.0], [2.0, 0.25, 1.0]])
    return np.array([0.3, -0.2, 0.1]) + (points - ORIGIN) @ matrix.T * 100


def plane_xy(z_mm):
    return {
        "u": np.array([1.0, 0.0, 0.0]),
        "v": np.array([0.0, 1.0, 0.0]),
        "normal": np.array([0.0, 0.0, 1.0]),
        "origin": np.array([0.0, 0.0, z_mm]),
    }


def test_value_at_a_cell_centre_equals_the_cell_value():
    rng = np.random.default_rng(1)
    field = mac_field(lambda p: rng.normal(size=p.shape))
    velocity, usable = cell_centred_velocity(field)
    centres = ORIGIN + np.array([[2, 3, 4], [5, 1, 2], [3, 3, 3]]) * H
    values, inside = sample_normalised(velocity, usable, ORIGIN, H, centres)
    assert inside.all()
    np.testing.assert_allclose(values[0], velocity[2, 3, 4], atol=1e-12)
    np.testing.assert_allclose(values[1], velocity[5, 1, 2], atol=1e-12)
    np.testing.assert_allclose(values[2], velocity[3, 3, 3], atol=1e-12)
    # The cell value is the average of the two opposing lower faces, as in the voxel display.
    expected = [
        0.5 * (field.velocity_m_s[c][2, 3, 4] + field.velocity_m_s[c][3, 3, 4]) for c in (0,)
    ]
    np.testing.assert_allclose(velocity[2, 3, 4, 0], expected[0], atol=1e-12)


def test_a_linear_field_is_reproduced_exactly_between_cell_centres():
    field = mac_field(linear)
    velocity, usable = cell_centred_velocity(field)
    rng = np.random.default_rng(2)
    points = ORIGIN + rng.uniform(1.0, 5.9, size=(200, 3)) * H
    values, inside = sample_normalised(velocity, usable, ORIGIN, H, points)
    assert inside.all()
    np.testing.assert_allclose(values, linear(points), rtol=0, atol=1e-9)


def test_no_value_bleeds_across_a_masked_wall():
    mask = np.ones((8, 8, 8), dtype=bool)
    mask[4] = False  # one-cell solid wall normal to x

    def stream(points):
        side = np.where(points[:, 0] < ORIGIN[0] + 3.6 * H, 1.0, 5.0)
        return np.stack((side, side * 0, side * 0), axis=1)

    field = mac_field(stream, mask=mask)
    velocity, usable = cell_centred_velocity(field)
    # The solid cell averages a left and a right face (3.0); an unmasked blend would leak it.
    np.testing.assert_allclose(
        0.5 * (field.velocity_m_s[0][4, 3, 3] + field.velocity_m_s[0][5, 3, 3]), 3.0
    )
    near_wall = ORIGIN + np.array([[3.45, 3.0, 3.0], [4.55, 3.0, 3.0]]) * H
    values, inside = sample_normalised(velocity, usable, ORIGIN, H, near_wall)
    assert inside.all()
    np.testing.assert_allclose(values[0, 0], 1.0, atol=1e-12)
    np.testing.assert_allclose(values[1, 0], 5.0, atol=1e-12)
    wall_centre = ORIGIN + np.array([[4.0, 3.0, 3.0]]) * H
    assert not sample_normalised(velocity, usable, ORIGIN, H, wall_centre)[1].any()


def test_time_blend_midpoint_and_one_sided_masks():
    a = (np.array([[1.0, 0.0, 0.0], [2.0, 2.0, 2.0], [9.0, 9.0, 9.0]]), np.array([1, 1, 0], bool))
    b = (np.array([[3.0, 0.0, 0.0], [0.0, 0.0, 0.0], [4.0, 4.0, 4.0]]), np.array([1, 0, 1], bool))
    middle, inside = blend_samples(a, b, 0.5)
    np.testing.assert_allclose(middle[0], [2.0, 0.0, 0.0])
    np.testing.assert_allclose(middle[1], [2.0, 2.0, 2.0])  # only the first clock has fluid
    np.testing.assert_allclose(middle[2], [4.0, 4.0, 4.0])  # only the second clock has fluid
    assert inside.all()
    quarter, _ = blend_samples(a, b, 0.25)
    np.testing.assert_allclose(quarter[0], [1.5, 0.0, 0.0])
    with pytest.raises(ValueError):
        blend_samples(a, b, 1.5)


def test_cut_footprint_matches_the_voxel_display_and_time_blends_fields():
    mask = np.ones((8, 8, 8), dtype=bool)
    mask[:, :, :] = True
    mask[0] = False
    first = mac_field(lambda p: np.tile([1.0, 0.0, 0.0], (len(p), 1)), mask=mask)
    second = mac_field(lambda p: np.tile([3.0, 0.0, 0.0], (len(p), 1)), mask=mask)
    plane = plane_xy(ORIGIN[2] * 1000 + 3 * H * 1000)
    limits = ([-5.0, -25.0], [20.0, 0.0])
    templates = {}
    velocity, centres, polygons, ids = interpolated_cut(
        CentredField(first), plane, limits, 0.5, templates
    )
    assert polygons.shape[1:] == (4, 2) and len(velocity) == len(ids) == len(centres)
    np.testing.assert_allclose(velocity[:, 0], 1.0)
    # Pixels tile the plane exactly: no gaps or overlaps, half-open 0.5 mm squares.
    area = 0.5 * np.abs(
        np.sum(
            polygons[..., 0] * np.roll(polygons[..., 1], -1, axis=1)
            - polygons[..., 1] * np.roll(polygons[..., 0], -1, axis=1),
            axis=1,
        )
    )
    np.testing.assert_allclose(area, 0.25)
    # Drawn pixels are those whose center lies in a usable cell (interior of this grid).
    assert np.all(mask[tuple(ids.T)])
    blended = interpolated_cut(
        (CentredField(first), CentredField(second), 0.5), plane, limits, 0.5, templates
    )
    np.testing.assert_allclose(blended[0][:, 0], 2.0)
    assert len(templates) == 1  # pixel grid reused across frames


def test_colours_come_from_the_interpolated_vector_only():
    field = mac_field(linear)
    plane = plane_xy(ORIGIN[2] * 1000 + 3 * H * 1000)
    velocity, *_ = interpolated_cut(CentredField(field), plane, ([-5, -25], [20, 0]), 0.5)
    direction, speed, _ = projected_direction(velocity, plane)
    colours = direction_colors(direction, speed, 3.0)
    assert colours.shape == (len(velocity), 3) and np.isfinite(colours).all()


def test_pixel_template_is_anchored_at_the_plane_origin():
    plane = plane_xy(0.0)
    points, polygons = pixel_template(plane, ([-1.0, -1.0], [1.0, 1.0]), 0.5)
    np.testing.assert_allclose(polygons.mean(axis=1)[:, 0].min(), -0.75)
    np.testing.assert_allclose(points[:, 2], 0.0)
    with pytest.raises(ValueError):
        pixel_template(plane, ([-1, -1], [1, 1]), 0.0)


def test_native_cuts_default_is_still_the_voxel_display():
    field = mac_field(linear)
    plane = plane_xy(ORIGIN[2] * 1000 + 3 * H * 1000)
    geometry = SimpleNamespace(VIEWS={"A": plane}, LIMITS={"A": ([-5.0, -25.0], [20.0, 0.0])})
    voxel = native_cuts(field, geometry, ["A"], {})
    smooth = native_cuts(field, geometry, ["A"], {}, 0.5)
    assert voxel["A"][3].shape[1] == 12 and smooth["A"][3].shape[1] == 4
    assert len(smooth["A"]) == 5 and len(smooth["A"][3]) > len(voxel["A"][3])


def test_interpolated_flow_is_stated_in_the_limitations():
    scope = "Connected prescribed-wall left plus right heart viscous 3D flow qualification"
    assert "no spatial/temporal interpolation" in flow_limitations(scope, True)
    assert "interpolated trilinearly" in flow_limitations(scope, True, interpolated_flow=True)


def test_leaflets_between_two_flow_clocks_are_blended_in_position(monkeypatch):
    from cardioforger.diagnostics import connected_flow_video as video

    positions = {"a": np.zeros((4, 3)), "b": np.full((4, 3), 2.0)}

    def fake(source, field_path, *, world_static=None):
        source["valve_aortic_position_m"] = positions[field_path].copy()
        return ["aortic"]

    monkeypatch.setattr(video, "shell_leaflets_from_field", fake)
    source = {"valve_aortic_position_m": np.full((4, 3), 9.0), "time_s": np.array(1.0)}
    assert video.blend_shell_leaflets(source, ("a", "b", 0.25)) == ["aortic"]
    np.testing.assert_allclose(source["valve_aortic_position_m"], 0.5)
