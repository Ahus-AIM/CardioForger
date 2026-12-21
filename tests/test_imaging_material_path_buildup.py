"""Independent matrix-exponential oracle for material-dependent harmonic buildup."""

import numpy as np
import pytest
from scipy.linalg import expm

from cardioforger.imaging.us.material_attenuation import (
    integrate_segments,
    reference_buildup,
)


def _oracle(alpha1, alpha2, lengths):
    # Propagate fundamental intensity and second-harmonic pressure directly.
    # This does not use the production recurrence for their ratio B.
    state = np.array([1.0, 0.0])
    for a1, a2, distance in zip(alpha1, alpha2, lengths, strict=True):
        operator = np.array([[-2 * a1, 0.0], [1.0, -a2]])
        state = expm(operator * distance) @ state
    return state[1] / state[0]


@pytest.mark.parametrize("power", [1.0, 1.56, 2.0])
def test_homogeneous_material_matches_direct_ode(power):
    a1 = np.log(10) / 20 * 100 * 0.0596 * 2.5**power
    a2 = np.log(10) / 20 * 100 * 0.0596 * 5.0**power
    length = 0.18
    A1, A2, buildup = integrate_segments([a1], [a2], [length])
    assert pytest.approx(a1 * length, rel=1e-12) == A1
    assert pytest.approx(a2 * length, rel=1e-12) == A2
    assert buildup == pytest.approx(_oracle([a1], [a2], [length]), rel=1e-11)
    assert reference_buildup(length, a1, a2) == pytest.approx(buildup, rel=1e-11)


@pytest.mark.parametrize("difference", [0.0, 1e-12, -1e-12, 3.0, -3.0])
def test_degenerate_and_signed_difference(difference):
    a1, a2, length = 12.0, 24.0 + difference, 0.15
    actual = integrate_segments([a1], [a2], [length])[2]
    assert actual == pytest.approx(_oracle([a1], [a2], [length]), rel=1e-11)
    if abs(difference) < 1e-10:
        assert actual == pytest.approx(length, abs=1e-12)


def test_mixed_path_matches_direct_ode_and_partition_invariance():
    # Attenuation values are synthetic algebraic fixtures, not new material defaults.
    a1 = np.array([14.0, 2.9, 0.02, 20.0])
    a2 = np.array([32.0, 8.4, 0.08, 40.0])
    distance = np.array([0.015, 0.09, 0.025, 0.01])
    actual = integrate_segments(a1, a2, distance)
    assert actual[:2] == pytest.approx([a1 @ distance, a2 @ distance], rel=1e-12)
    assert actual[2] == pytest.approx(_oracle(a1, a2, distance), rel=1e-11)
    split = integrate_segments(np.repeat(a1, 7), np.repeat(a2, 7), np.repeat(distance / 7, 7))
    assert split == pytest.approx(actual, rel=1e-11)
    reverse = integrate_segments(a1[::-1], a2[::-1], distance[::-1])
    assert reverse[:2] == pytest.approx(actual[:2], rel=1e-12)
    assert reverse[2] == pytest.approx(_oracle(a1[::-1], a2[::-1], distance[::-1]), rel=1e-11)
    assert abs(reverse[2] - actual[2]) > 1e-4


def test_signed_correction_composes_with_baseline_without_double_attenuation():
    actual = integrate_segments([2.9, 14.0], [8.4, 32.0], [0.1, 0.02])
    baseline = integrate_segments([14.4], [28.8], [0.12])
    tx = np.exp(-(actual[0] - baseline[0])) * np.sqrt(actual[2] / baseline[2])
    rx = np.exp(-(actual[1] - baseline[1]))
    assert tx > 1  # Relative cancellation may exceed 1; absolute propagation does not.
    propagated = np.exp(-2 * baseline[0] - baseline[1]) * baseline[2] * tx**2 * rx
    expected = np.exp(-2 * actual[0] - actual[1]) * actual[2]
    assert propagated == pytest.approx(expected, rel=1e-12)
    assert 0 < expected < 0.12
