"""Preparation checks; no CPU substitution for pressure dynamics."""

import numpy as np
import pytest

from cardioforger.components.rounded_aortic_pressure_check import (
    capped_inward_root,
    load_mesh,
    validate_step_count,
)


@pytest.mark.parametrize("reverse", [False, True])
def test_port_caps_close_winding_but_are_not_physical_wall(reverse):
    vertices = np.array(
        [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]],
        float,
    )
    sides = np.array(
        [[0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]]
    )
    if reverse:
        sides = sides[:, ::-1].copy()
    vertices += np.array([2.0, -3.0, 7.0])
    points, triangles, physical = capped_inward_root(vertices, sides)
    np.testing.assert_array_equal(points[:8], vertices)
    assert physical.dtype == np.bool_
    assert physical.sum() == len(sides)
    np.testing.assert_array_equal(np.sort(triangles[physical], axis=1), np.sort(sides, axis=1))
    assert (triangles[physical] < len(vertices)).all()
    assert (triangles[~physical] >= len(vertices)).any(axis=1).all()
    # Artificial caps are excluded from contact by the physical-face mask.
    assert not physical[len(sides) :].any()
    assert len(triangles) == 16
    incidence = {}
    for triangle in triangles:
        for a, b in zip(triangle, np.roll(triangle, -1), strict=True):
            incidence.setdefault(tuple(sorted([a, b])), []).append((a, b))
    assert all(len(pair) == 2 and pair[0] == pair[1][::-1] for pair in incidence.values())
    corners = points[triangles]
    volume = np.einsum("ij,ij->i", corners[:, 0], np.cross(corners[:, 1], corners[:, 2])).sum() / 6
    assert volume == pytest.approx(-1)
    with pytest.raises(ValueError, match="Nonmanifold"):
        capped_inward_root(vertices, np.vstack([sides, sides[0]]))


def test_open_initial_condition_does_not_replace_closed_rest(tmp_path):
    closed = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0]])
    opened = closed.copy()
    opened[2, 2] = 0.2
    path = tmp_path / "geometry.npz"
    np.savez(
        path,
        leaflet_closed_vertices_m=closed,
        leaflet_open_vertices_m=opened,
        sharedleaflet_triangles=np.array([[0, 1, 2]]),
        triangle_leaflet_ids=[0],
        fixed_mask=[True, True, False],
        vertex_thickness_m=np.full(3, 0.00045),
    )
    _, mesh = load_mesh(path, "open")
    np.testing.assert_array_equal(mesh.vertices, closed)
    np.testing.assert_array_equal(mesh.start_vertices, opened)
    np.testing.assert_array_equal(mesh.thickness_scale, np.ones(3))


@pytest.mark.parametrize(
    "duration,dt,block,expected",
    [
        (0.0001, 0.000002, 1, 50),
        (0.02, 0.000001, 10, 20000),
        (0.020000000000000004, 0.000002, 5, 10000),
    ],
)
def test_exact_duration_counts_mechanical_substeps(duration, dt, block, expected):
    assert validate_step_count(duration, dt, block) == expected
    assert expected % block == 0
    assert expected * dt == pytest.approx(duration, abs=1e-12)


@pytest.mark.parametrize(
    "duration,dt,block",
    [
        (0, 1e-6, 1),
        (-1, 1e-6, 1),
        (np.nan, 1e-6, 1),
        (np.inf, 1e-6, 1),
        (1e-4, 0, 1),
        (1e-4, -1e-6, 1),
        (1e-4, np.nan, 1),
        (1e-4, np.inf, 1),
        (1e-4, 1e-6, 0),
        (1e-4, 1e-6, -1),
        (1e-4, 1e-6, 1.0),
        (1e-4, 1e-6, True),
        (1e-4, 3e-6, 1),  # fractional timestep
        (1e-4, 2e-6, 3),  # integral steps, fractional replay block
        (1e-7, 1e-6, 1),  # shorter than one timestep
    ],
)
def test_duration_rejects_unsupported_steps_before_cuda(duration, dt, block):
    with pytest.raises(ValueError):
        validate_step_count(duration, dt, block)
