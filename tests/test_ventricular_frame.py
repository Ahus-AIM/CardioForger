"""The ventricular coordinates follow the anatomy of the mesh, not its pose (no GPU)."""

import numpy as np
import pytest

from cardioforger.electrical.activation import (
    CAVITY_SURFACES,
    MITRAL_LABEL,
    VentricularCoordinates,
)


def _ring(centre, radius, normal_axis, count=6):
    angles = np.linspace(0, 2 * np.pi, count, endpoint=False)
    points = np.zeros((count, 3))
    others = [i for i in range(3) if i != normal_axis]
    points[:, others[0]] = radius * np.cos(angles)
    points[:, others[1]] = radius * np.sin(angles)
    return points + centre


def _case(tmp_path, rotation=None, mitral=True, rv=True):
    """LV cavity along +z from the apex at the origin, mitral block at the top, RV beside it."""
    rotation = np.eye(3) if rotation is None else rotation
    rings = [_ring([0, 0, h], 20 * np.sin(np.pi * h / 100), 2) for h in (5, 25, 50, 75, 95)]
    lv = np.vstack([[[0.0, 0.0, 0.0]], *rings])  # one apex point: no ties for the farthest point
    rv_points = lv[:, :] + np.array([-40.0, -20.0, 0.0])
    mitral_block = _ring([0, 0, 100], 15, 2, 4)
    nodes = np.vstack([lv, rv_points, mitral_block])
    n_lv, n_rv = len(lv), len(rv_points)
    lv_idx = np.arange(n_lv)
    rv_idx = n_lv + np.arange(n_rv)
    lv_tri = np.stack([lv_idx[:-2], lv_idx[1:-1], lv_idx[2:]], 1)
    rv_tri = np.stack([rv_idx[:-2], rv_idx[1:-1], rv_idx[2:]], 1)
    block = n_lv + n_rv + np.arange(4)
    cells = np.array([block])
    parameters = np.zeros((1, 11))
    parameters[0, 10] = MITRAL_LABEL if mitral else 1
    triangles = np.vstack([lv_tri, rv_tri if rv else rv_tri[:0]])
    surface_ids = np.concatenate(
        [np.full(len(lv_tri), CAVITY_SURFACES["LV"]), np.full(len(rv_tri) if rv else 0, 130)]
    )
    path = tmp_path / f"case-{abs(hash(rotation.tobytes()))}.npz"
    np.savez(
        path,
        original_nodes=(nodes @ rotation.T) * 1e-3,
        triangles=triangles,
        surface_ids=surface_ids,
        parameters=parameters,
        cells=cells,
    )
    return path, nodes


def _rotation(axis, degrees):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    angle = np.radians(degrees)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k


def test_height_and_angle_do_not_depend_on_how_the_heart_is_posed(tmp_path):
    path, nodes = _case(tmp_path)
    material = np.full(len(nodes), 1)
    base = VentricularCoordinates(path, nodes, material)
    for axis, degrees in (([1, 0, 0], 90), ([1, 0, 0], 180), ([0, 1, 1], 120), ([1, 1, 0], 60)):
        rotation = _rotation(axis, degrees)
        posed, rotated = _case(tmp_path, rotation)
        coordinates = VentricularCoordinates(posed, rotated @ rotation.T, material)
        np.testing.assert_allclose(coordinates.height, base.height, atol=1e-9)
        np.testing.assert_allclose(coordinates.angle_deg, base.angle_deg, atol=1e-6)


def test_a_case_without_the_labelled_parts_is_refused_by_name(tmp_path):
    path, nodes = _case(tmp_path, mitral=False)
    with pytest.raises(ValueError, match=r"VentricularFrameMissing.*mitral"):
        VentricularCoordinates(path, nodes, np.full(len(nodes), 1))
    path, nodes = _case(tmp_path, rv=False)
    with pytest.raises(ValueError, match=r"VentricularFrameMissing.*RV"):
        VentricularCoordinates(path, nodes, np.full(len(nodes), 1))
