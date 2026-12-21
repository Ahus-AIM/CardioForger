"""Right-valve shell preparation: meridian projection and the frozen root8 tricuspid."""

import os
from pathlib import Path

import numpy as np

ROOT = Path(
    os.environ.get("CARDIOFORGER_TEST_DATA_ROOT", Path(__file__).resolve().parents[1] / "data")
)
CASE = "prepared/mechanics/case.npz"


def _case(data):
    from cardioforger.valves.right_valve_templates import ring_sets

    with np.load(data / CASE) as saved:
        case = {
            k: saved[k]
            for k in ("initial_position", "cells", "parameters", "triangles", "surface_ids")
        }
    case["ring_sets"] = ring_sets(data)
    return case


def test_meridian_projection_keeps_the_angle_and_lands_on_the_surface():
    from cardioforger.valves.right_valve_templates import meridian_projection

    # A faceted cylindrical band (radius 12 mm, z in [-3, 3] mm) as the ring surface.
    n, radius = 36, 0.012
    theta = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = [
        np.column_stack((radius * np.cos(theta), radius * np.sin(theta), np.full(n, z)))
        for z in (-0.003, 0.003)
    ]
    tri = []
    for i in range(n):
        j = (i + 1) % n
        tri += [(ring[0][i], ring[0][j], ring[1][j]), (ring[0][i], ring[1][j], ring[1][i])]
    tri = np.array(tri)
    rng = np.random.default_rng(4)
    angle = np.sort(rng.uniform(-np.pi, np.pi, 300))
    r = rng.uniform(0.009, 0.014, 300)
    z = rng.uniform(-0.002, 0.002, 300)
    points = np.column_stack((r * np.cos(angle), r * np.sin(angle), z))
    projected, found = meridian_projection(points, tri)
    assert found.all()
    np.testing.assert_allclose(np.arctan2(projected[:, 1], projected[:, 0]), angle, atol=1e-12)
    np.testing.assert_allclose(projected[:, 2], z, atol=1e-12)  # vertical band: height kept
    # On the facet chord between the two column nodes of that angle.
    half = np.pi / n
    phase = np.mod(angle, 2 * np.pi / n) - half
    expected = radius * np.cos(half) / np.cos(phase)
    np.testing.assert_allclose(np.hypot(projected[:, 0], projected[:, 1]), expected, rtol=1e-9)
