"""Bounded local forcing and a full true-residual safeguard."""

import pytest
import torch
from test_linear_graph import problem  # noqa: F401

from cardioforger.mechanics.fem import Mechanics
from cardioforger.solvers.linear_options import LinearSolveOptions
from cardioforger.solvers.linear_termination import ConditionalLinearSolve
from cardioforger.solvers.newton_forcing import NewtonForcing


def test_bounded_forcing_tracks_nonlinear_history_and_new_solve_resets():
    options = LinearSolveOptions(termination="conditional", inexact_newton=True)
    history = NewtonForcing(options)
    norms = [torch.tensor(value, dtype=torch.float64) for value in (10, 1, 0.0001, 100)]
    eta = [float(history.tolerance(norm)) for norm in norms]
    assert eta[0] == 0.1
    assert eta[1] == pytest.approx(0.9 * 0.1**1.5)
    assert eta[2] == 0.001
    assert eta[3] == 0.1
    assert NewtonForcing(options).tolerance(norms[-1]) == 0.1


@pytest.mark.parametrize(
    "change",
    [
        {"inexact_newton": True},
        {"forcing_min": 0},
        {"forcing_max": 1},
        {"forcing_gamma": float("nan")},
        {"forcing_power": 1},
    ],
)
def test_invalid_or_implicit_forcing_rejected(change):
    with pytest.raises(ValueError):
        LinearSolveOptions(**change)


def test_inexact_linear_candidate_meets_full_true_residual(problem):  # noqa: F811
    case, matrix, rhs, operator = problem
    options = LinearSolveOptions(termination="conditional", inexact_newton=True)
    solver = Mechanics(case, linear_iterations=80, linear_solve_options=options)
    eta = rhs.new_tensor(0.05)
    solution = solver.linear_solve(matrix, rhs, operator, relative_tolerance=eta)
    residual = solver.apply(matrix, solution) + operator(solution) - rhs
    assert residual.norm() <= eta * rhs.norm()
    assert solver.last_linear_iterations_device < 80
    assert solver.linear_guard_fallbacks_total == 0


def test_bad_inexact_candidate_runs_unchanged_fixed_fallback(problem, monkeypatch):  # noqa: F811
    case, matrix, rhs, operator = problem
    original = ConditionalLinearSolve._finish

    def corrupt_before_guard(self, *, set_condition=True):
        if set_condition:
            self.solution.add_(0.25)
        original(self, set_condition=set_condition)

    monkeypatch.setattr(ConditionalLinearSolve, "_finish", corrupt_before_guard)
    options = LinearSolveOptions(termination="conditional", inexact_newton=True)
    solver = Mechanics(case, linear_iterations=80, linear_solve_options=options)
    actual = solver.linear_solve(matrix, rhs, operator, relative_tolerance=rhs.new_tensor(0.05))
    expected = solver._linear_solve_eager(matrix, rhs, operator)
    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-12)
    assert solver.linear_guard_fallbacks_total == 1
    assert solver.last_linear_iterations_device > 80
