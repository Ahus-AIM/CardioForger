"""Saved coarse fields and shell placement are displayed without new dynamics."""

from types import SimpleNamespace

import numpy as np

from cardioforger.diagnostics import anatomy
from cardioforger.diagnostics.coarse_inspection import (
    coarse_cuts,
    inside_segments,
)
from cardioforger.flow.coarse_flow import HarmonicBasis


def test_closed_cut_mask_preserves_concavity_and_holes_without_changing_samples():
    outer = np.array([[-2, -2], [2, -2], [2, 2], [-2, 2]])
    hole = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    segments = np.concatenate(
        (np.stack((outer, np.roll(outer, -1, 0)), 1), np.stack((hole, np.roll(hole, -1, 0)), 1))
    )
    points = np.array([[0, 0], [1.5, 0], [3, 0], [0, -1.5]])
    np.testing.assert_array_equal(inside_segments(points, segments), [False, True, False, True])
    np.testing.assert_array_equal(
        inside_segments(points, segments[:, ::-1]), [False, True, False, True]
    )
    assert not inside_segments(points, np.empty((0, 2, 2))).any()


def test_coarse_display_uses_saved_harmonic_coefficients_at_physical_samples():
    nodes = (
        np.array(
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
            float,
        )
        * 0.001
    )
    triangles = np.array(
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
    plane = {
        "origin": np.zeros(3),
        "u": np.array([1.0, 0, 0]),
        "v": np.array([0.0, 1, 0]),
        "normal": np.array([0.0, 0, 1]),
    }
    geometry = SimpleNamespace(
        VIEWS={name: plane for name in anatomy.VIEW_NAMES},
        LIMITS={name: (np.array([-2.0, -2]), np.array([2.0, 2])) for name in anatomy.VIEW_NAMES},
        CAVITIES={"LV": triangles, "LA": np.empty((0, 3), dtype=int)},
    )
    bases = {name: HarmonicBasis(np.zeros(3), degree=1) for name in ("LV", "LA")}
    source = {
        "position": nodes,
        "fluid_LV_potential_coefficients": np.array([0.0005, 0.001, 0.0015]),
        "fluid_LA_potential_coefficients": np.zeros(3),
    }
    cuts = coarse_cuts(source, geometry, bases, 5)
    expected = np.array([0.01, 0.02, 0.03])
    for samples, direction, speed, polygons, _ in cuts.values():
        assert len(samples) == 9 and polygons.shape == (9, 4, 2)
        np.testing.assert_allclose(speed, np.linalg.norm(expected))
        np.testing.assert_allclose(
            direction, np.tile(expected[:2] / np.linalg.norm(expected[:2]), (9, 1))
        )
    np.testing.assert_allclose(source["coarse_velocity_m_s"], np.tile(expected, (5, 1)))
