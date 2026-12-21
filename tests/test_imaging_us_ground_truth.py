"""Geometric labels use acquisition coordinates, source cells and explicit ownership."""

import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cardioforger.imaging.materials import default_config_path
from cardioforger.imaging.parts import CHAMBERS
from cardioforger.imaging.us.engine import USEngine
from cardioforger.imaging.us.ground_truth import (
    cartesian_geometry,
    cavity_slice_mask,
    dominant_transmit,
    infer_ventricular_ownership,
    tetra_slice_labels,
)
from cardioforger.imaging.us.protocol import USProbe, load_protocol


def protocol():
    return dataclasses.replace(
        load_protocol(default_config_path("us_phased_array_focused.json")),
        samples_axial=32,
        lines=9,
        transmits=5,
        depth_m=0.06,
        focus_depth_m=0.03,
        pixels_per_mm=0.2,
    )


def test_cartesian_centres_follow_engine_endpoints_and_rotated_probe():
    p = protocol()
    probe = USProbe((0.1, 0.2, 0.3), (0, 1, 0), (1, 0, 0))
    x, z, world, sector = cartesian_geometry(p, probe)
    engine = USEngine.display_only(p)
    assert np.array_equal(sector, engine.cartesian_mask.numpy())
    np.testing.assert_allclose(
        world[..., 0], np.broadcast_to(x[None, :] + 0.1, world.shape[:2]), atol=1e-15
    )
    np.testing.assert_allclose(
        world[..., 1], np.broadcast_to(z[:, None] + 0.2, world.shape[:2]), atol=1e-15
    )
    np.testing.assert_allclose(world[..., 2], 0.3, atol=1e-15)
    assert x[0] == np.float32(engine.cartesian_extent_m[0])
    assert z[0] == 0 and z[-1] == np.float32(p.depth_m)


def test_dominant_transmit_obeys_focused_hat_angle_and_reports_mixture():
    p = protocol()
    index, fraction, sector = dominant_transmit(p)
    height, width = index.shape
    assert np.all(index[sector] >= 0) and np.all(index[sector] < p.transmits)
    assert fraction[sector].min() >= 0.49
    assert fraction[sector].max() <= 1.000001
    assert index[height // 2, width // 2] in (1, 2, 3)
    # Viewing left and right must use chronologically different beams.
    assert index[height // 2, 0] < index[height // 2, -1]
    with pytest.raises(ValueError, match="focused"):
        dominant_transmit(dataclasses.replace(p, scheme="plane_wave"))


def test_closed_cube_medial_slice_and_motion_match_analytic_cavity():
    vertices = np.array(
        [
            [-1, -1, -1],
            [1, -1, -1],
            [1, 1, -1],
            [-1, 1, -1],
            [-1, -1, 1],
            [1, -1, 1],
            [1, 1, 1],
            [-1, 1, 1],
        ],
        dtype=float,
    )
    faces = np.array(
        [
            [0, 1, 2],
            [0, 2, 3],
            [4, 6, 5],
            [4, 7, 6],
            [0, 4, 5],
            [0, 5, 1],
            [1, 5, 6],
            [1, 6, 2],
            [2, 6, 7],
            [2, 7, 3],
            [3, 7, 4],
            [3, 4, 0],
        ]
    )
    x = z = np.linspace(-1.9, 1.9, 20)
    for shift in (0.0, 0.314):
        current = vertices + np.array([shift, 0, 0])
        result = cavity_slice_mask(current, faces, x, z)
        expected = (np.abs(z[:, None]) < 1) & (np.abs(x[None, :] - shift) < 1)
        assert np.array_equal(result, expected)


def test_tetra_slice_matches_full_barycentric_reference_and_reports_degenerate():
    vertices = np.array([[0, -1, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
    x = z = np.linspace(-0.1, 1.1, 25)
    cells = np.array([[0, 1, 2, 3], [0, 0, 0, 0]])
    result, info = tetra_slice_labels(vertices, cells, np.array([2, 3]), x, z)
    zz, xx = np.meshgrid(z, x, indexing="ij")
    points = np.stack((xx, np.zeros_like(xx), zz), -1)
    bary = np.linalg.solve(
        (vertices[1:] - vertices[0]).T, (points - vertices[0]).reshape(-1, 3).T
    ).T
    expected = ((bary >= -1e-10).all(1) & (bary.sum(1) <= 1 + 1e-10)).reshape(result.shape)
    assert np.array_equal(result == 2, expected)
    assert info["degenerate_tets"] == 0  # degenerate cell lies off the medial plane
    _, degenerate = tetra_slice_labels(np.zeros((4, 3)), cells[:1], [2], x, z)
    assert degenerate["degenerate_tets"] == 1


def test_chamber_ownership_propagates_across_faces_without_guessing_disconnected_tissue():
    cells = np.array([[0, 1, 2, 3], [1, 2, 3, 4], [2, 3, 4, 5], [6, 7, 8, 9]])
    vertices = np.array(
        [
            [0, 0, 0],
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 1],
            [1, 1, 1],
            [2, 1, 1],
            [5, 0, 0],
            [6, 0, 0],
            [5, 1, 0],
            [5, 0, 1],
        ],
        dtype=float,
    )
    lv, rv = CHAMBERS.index("LV"), CHAMBERS.index("RV")
    parts = SimpleNamespace(
        cells=torch.tensor(cells),
        labels=torch.tensor([30, 31, 30, 31]),
        element_chamber=torch.tensor([lv, -1, rv, -1]),
    )
    owner, info = infer_ventricular_ownership(parts, vertices)
    assert owner[0] == lv and owner[2] == rv
    assert owner[1] in (lv, rv) and owner[3] == -1
    assert info["unresolved_ventricular"] == 1
    assert info["seed_lv"] == info["seed_rv"] == 1
