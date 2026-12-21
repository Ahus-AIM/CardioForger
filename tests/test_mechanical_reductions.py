"""Fused-reduction BiCGSTAB matches the conditional reference on assembled operators."""

import pytest
import torch
from test_linear_graph import problem  # noqa: F401

from cardioforger.mechanics.boundary_tangent import SumBoundaryTangent
from cardioforger.mechanics.fem import Mechanics
from cardioforger.mechanics.low_rank_boundary import LowRankBoundaryTangent
from cardioforger.solvers.linear_options import LinearSolveOptions


def test_fused_reduce_options_are_explicit():
    with pytest.raises(ValueError, match="assembled"):
        LinearSolveOptions("conditional", vector_backend="fused_reduce")
    with pytest.raises(ValueError, match="conditional"):
        LinearSolveOptions(operator_backend="assembled_full", vector_backend="fused_reduce")
    options = LinearSolveOptions(
        "conditional", operator_backend="assembled_full", vector_backend="fused_reduce"
    )
    assert options.vector_backend == "fused_reduce"


def _with_low_rank(case, operator, rank, zero_rows=()):
    factor = torch.arange(len(case.nodes) * 3 * rank, dtype=torch.float64, device="cuda:0")
    factor = (factor.reshape(len(case.nodes), 3, rank).sin() / 40).contiguous()
    for row in zero_rows:
        factor[row] = 0
    terms = (*operator.terms, LowRankBoundaryTangent(factor))
    return SumBoundaryTangent(terms)


@pytest.mark.parametrize("iterations", [1, 3, 80])
@pytest.mark.parametrize("low_rank", [0, 2, 40])
@pytest.mark.parametrize("preconditioner", ["element", "boundary_aware"])
def test_fused_reduce_matches_reference(problem, iterations, low_rank, preconditioner):  # noqa: F811
    case, matrix, rhs, operator = problem
    if low_rank:
        operator = _with_low_rank(case, operator, low_rank, zero_rows=(4,))
    options = {
        "termination": "conditional",
        "operator_backend": "assembled_full",
        "preconditioner": preconditioner,
    }
    reference = Mechanics(
        case, linear_iterations=iterations, linear_solve_options=LinearSolveOptions(**options)
    )
    solver = Mechanics(
        case,
        linear_iterations=iterations,
        linear_solve_options=LinearSolveOptions(**options, vector_backend="fused_reduce"),
    )
    for changed in (False, True):
        if changed:
            matrix = matrix * 1.3
            solver.free[5, 1] = reference.free[5, 1] = False
            rhs = rhs.roll(1, 0) * solver.free
            for term in operator.terms:
                if hasattr(term, "fixed"):
                    term.matrix = term.matrix.transpose(-1, -2).contiguous() * 1.2
                    term.fixed[5, 1] = True
        expected = reference.linear_solve(matrix, rhs, operator)
        actual = solver.linear_solve(matrix, rhs, operator)
        torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-11)
        assert int(solver.last_linear_iterations_device) == int(
            reference.last_linear_iterations_device
        )
        if iterations == 80:
            assert solver.last_linear_relative_residual < 1e-10
    graph = solver._conditional_linear_graph
    zero = solver.linear_solve(matrix, torch.zeros_like(rhs), operator)
    assert solver.last_linear_iterations_device == 0
    assert torch.count_nonzero(zero) == 0
    assert solver._conditional_linear_graph is graph


def test_fused_reduce_rejects_unsupported_rank(problem):  # noqa: F811
    case, matrix, rhs, operator = problem
    operator = _with_low_rank(case, operator, 65)
    solver = Mechanics(
        case,
        linear_iterations=4,
        linear_solve_options=LinearSolveOptions(
            "conditional", operator_backend="assembled_full", vector_backend="fused_reduce"
        ),
    )
    with pytest.raises(RuntimeError, match="rank 64"):
        solver.linear_solve(matrix, rhs, operator)
