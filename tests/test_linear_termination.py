"""Actual conditional iteration execution, replay refresh and fixed-path parity."""

import pytest
import torch
from test_linear_graph import problem  # noqa: F401

from cardioforger.mechanics.fem import Mechanics
from cardioforger.solvers.linear_options import LinearSolveOptions
from cardioforger.solvers.linear_termination import ConditionalLinearSolve


def test_options_preserve_fixed_default_and_reject_unknown_modes():
    assert LinearSolveOptions().termination == "fixed"
    with pytest.raises(ValueError, match="termination"):
        LinearSolveOptions(termination="masked-but-still-fixed")


def test_conditional_cpu_request_has_explicit_capability_error():
    matrix = torch.eye(12, dtype=torch.float64)[None]
    rhs = torch.ones(4, 3, dtype=torch.float64)
    with pytest.raises(RuntimeError, match="requires CUDA"):
        ConditionalLinearSolve.signature(None, matrix, rhs, None)


@pytest.mark.parametrize("with_boundary", (False, True))
def test_conditional_skips_iterations_and_refreshes_replays(problem, with_boundary):  # noqa: F811
    case, matrix, rhs, operator = problem
    operator = operator if with_boundary else None
    solver = Mechanics(
        case, linear_iterations=80, linear_solve_options=LinearSolveOptions("conditional")
    )
    actual = solver.linear_solve(matrix, rhs, operator)
    iterations = solver.last_linear_iterations_device.clone()
    graph = solver._conditional_linear_graph
    saved = actual.clone()
    expected = solver._linear_solve_eager(matrix, rhs, operator)
    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-12)
    assert 0 < iterations.item() < 80
    assert solver.last_linear_relative_residual < 1e-10
    # A zero RHS executes zero loop bodies; the device counter resets each launch.
    zero = solver.linear_solve(matrix, torch.zeros_like(rhs), operator)
    assert solver.last_linear_iterations_device.item() == 0
    torch.testing.assert_close(zero, torch.zeros_like(rhs), atol=0, rtol=0)
    torch.testing.assert_close(actual, saved, atol=0, rtol=0)
    # Change the actual operator, correspondence, fixed mask and RHS in place.
    solver.free[5, 1] = False
    changed = rhs.roll(1, 0) * solver.free
    if operator:
        for term in operator.terms:
            term.indices = term.indices.flip(1).contiguous()
            term.matrix = term.matrix.transpose(-1, -2).contiguous() * 1.4
            term.fixed[5, 1] = True
    actual = solver.linear_solve(matrix * 1.7, changed, operator)
    assert solver._conditional_linear_graph is graph
    expected = solver._linear_solve_eager(matrix * 1.7, changed, operator)
    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-12)
    assert 0 < solver.last_linear_iterations_device.item() < 80
    assert graph.replay_count == 3
    solver.linear_iterations = 1
    actual = solver.linear_solve(matrix, changed, operator)
    assert solver._conditional_linear_graph is not graph
    assert solver.last_linear_iterations_device.item() == 1
    expected = solver._linear_solve_eager(matrix, changed, operator)
    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-12)


def test_conditional_rejects_unknown_boundary_instead_of_silently_falling_back(problem):  # noqa: F811
    case, matrix, rhs, _ = problem
    solver = Mechanics(case, linear_solve_options=LinearSolveOptions("conditional"))
    with pytest.raises(RuntimeError, match="supported boundary"):
        solver.linear_solve(matrix, rhs, lambda vector: vector / 10)
