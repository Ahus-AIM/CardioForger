"""Imaging-only aorta follows anatomical coordinates, never a selected view."""

import numpy as np

from cardioforger.imaging.scene.aortic_path import posterior_la_path


def example():
    return (
        np.array([0.0, -0.04, 0.05]),
        np.array([0.0, 0.0, 1.0]),
        {
            "superior": np.array([0.0, 0.0, 1.0]),
            "posterior": np.array([0.0, 1.0, 0.0]),
            "left": np.array([1.0, 0.0, 0.0]),
        },
        np.array(
            [[x, y, z] for x in (-0.015, 0.015) for y in (-0.015, 0.015) for z in (-0.02, 0.02)]
        ),
        0.012,
        {
            "mode": "posterior_la",
            "posterior_gap_m": 0.005,
            "left_offset_m": 0.005,
            "arch_clearance_m": 0.02,
            "inferior_margin_m": 0.03,
        },
        0.003,
        0.004,
    )


def test_native_outlet_continuity_posterior_clearance_and_inferior_extent():
    args = example()
    points, station, info = posterior_la_path(*args)
    origin, direction, axes, la, radius, layout, _, overlap = args
    assert np.isfinite(points).all() and np.all(np.diff(station) > 0)
    np.testing.assert_allclose(points[0], origin - direction * overlap, atol=1e-15)
    np.testing.assert_allclose(points[np.argmin(abs(station))], origin, atol=1e-15)
    assert points[:, 2].max() > max(la[:, 2].max(), origin[2]) + layout["arch_clearance_m"]
    assert points[-1, 2] == la[:, 2].min() - layout["inferior_margin_m"]
    centre = np.array(info["descending_axis_at_la_m"])
    assert centre @ axes["posterior"] - (la @ axes["posterior"]).max() >= radius + 0.005 - 1e-15
    down = points[station > station[-1] - 0.03]
    np.testing.assert_allclose(np.diff(down, axis=0)[:, :2], 0, atol=1e-15)
