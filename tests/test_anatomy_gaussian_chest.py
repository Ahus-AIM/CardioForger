"""Physical sigma, smooth inversion and skin continuity of the Gaussian field."""

import numpy as np
import pytest

from cardioforger.anatomy.gaussian_chest import GaussianChest


def test_sigma_and_inverse_preserve_every_material_boundary():
    field = GaussianChest(np.zeros(3), np.array([0.0, -30.0, 0.0]), 150.0)
    points = np.array([[0.0, 0.0, 0.0], [150.0, 0.0, 0.0], [-80.0, 40.0, 32.0]])
    np.testing.assert_allclose(field.weight(points[:2]), [1, np.exp(-0.5)])
    np.testing.assert_allclose(field.inverse(field.forward(points)), points, atol=1e-8)
    assert (
        np.linalg.det(field.jacobian(points)).min()
        >= field.metadata()["global_jacobian_determinant_lower_bound"]
    )
    # Adjacent lung/skin/air coordinates remain ordered across a translated wall.
    line = np.column_stack([np.zeros(300), np.linspace(-40, 80, 300), np.zeros(300)])
    moved = field.forward(line)
    assert np.all(np.diff(moved[:, 1]) > 0)
    np.testing.assert_allclose(field.inverse(moved), line, atol=1e-8)


def test_exact_jacobian_matches_finite_difference():
    field = GaussianChest(np.array([10.0, 50.0, -30.0]), np.array([-15.0, -20.0, 5.0]), 150.0)
    p = np.array([[50.0, 20.0, -10.0], [-100.0, 200.0, 75.0]])
    h = 1e-3
    observed = np.stack(
        [
            (field.forward(p + axis * h) - field.forward(p - axis * h)) / (2 * h)
            for axis in np.eye(3)
        ],
        -1,
    )
    np.testing.assert_allclose(field.jacobian(p), observed, atol=1e-9)


def test_excessive_or_nonfinite_deformations_are_rejected():
    with pytest.raises(ValueError, match="authorized 30"):
        GaussianChest(np.zeros(3), np.array([31.0, 0.0, 0.0]))
    with pytest.raises(ValueError, match="positive"):
        GaussianChest(np.zeros(3), np.zeros(3), float("nan"))
    with pytest.raises(ValueError, match="invertible"):
        GaussianChest(np.zeros(3), np.array([30.0, 0.0, 0.0]), 10.0)
