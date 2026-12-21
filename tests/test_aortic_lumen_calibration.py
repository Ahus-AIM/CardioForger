import numpy as np
import pytest

from cardioforger.components.aortic_lumen_calibration import choose_factor, restart_solve


def _toy(n=40, seed=0):
    rng = np.random.default_rng(seed)
    q = rng.standard_normal((n, n))
    matrix = q @ q.T + n * np.eye(n)
    return matrix, rng.standard_normal(n)


def test_restarts_converge_an_inexact_solve():
    matrix, rhs = _toy()
    approximate = matrix + 0.5 * np.diag(np.diag(matrix))  # a contracting inexact inverse

    solution, history, measured = restart_solve(
        lambda x: matrix @ x, lambda r: np.linalg.solve(approximate, r), rhs
    )
    assert measured and history[-1] < 1e-6 and len(history) > 1
    assert np.all(np.diff(history) < 0)
    np.testing.assert_allclose(matrix @ solution, rhs, rtol=0, atol=1e-5 * np.linalg.norm(rhs))


def test_unconverged_solve_is_not_a_measurement():
    matrix, rhs = _toy()
    _, history, measured = restart_solve(
        lambda x: matrix @ x, lambda r: 2.5 * r / np.diag(matrix), rhs, max_restarts=5
    )
    assert not measured and len(history) <= 6


def test_choose_factor_uses_nearest_bracket():
    rows = [
        {"factor": f, "measured": m, "compliance_ml_per_mmhg": c}
        for f, m, c in ((2, True, 2.453), (4, False, None), (8, True, 0.6616), (12, True, 0.4538))
    ]
    assert choose_factor(rows, 0.6311683) == pytest.approx(8.42, abs=0.01)
    with pytest.raises(ValueError):
        choose_factor(rows, 0.1)
