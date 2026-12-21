"""Full-operator verification of individually switchable linear accelerators."""

# ruff: noqa: F811
import pytest
import torch
from test_linear_graph import problem  # noqa: F401

from cardioforger.mechanics.fem import Mechanics
from cardioforger.solvers.linear_options import LinearSolveOptions


@pytest.mark.parametrize("termination", ["fixed", "conditional"])
@pytest.mark.parametrize(
    "accelerator",
    [
        {"preconditioner": "boundary_aware"},
        {"preconditioner_reuse": 3},
        {"recycle_directions": 3},
    ],
)
def test_each_accelerator_preserves_full_solve_across_operator_changes(
    problem, termination, accelerator
):
    case, matrix, rhs, operator = problem
    baseline = Mechanics(case, linear_iterations=30)
    solver = Mechanics(
        case,
        linear_iterations=30,
        use_cuda_graph=True,
        linear_solve_options=LinearSolveOptions(termination=termination, **accelerator),
    )
    for iteration in range(4):
        changed = matrix * (1 + iteration / 7)
        value = rhs.roll(iteration, 0) + iteration / 10
        actual = solver.linear_solve(changed, value, operator)
        error = solver.last_linear_relative_residual.clone()
        expected = baseline.linear_solve(changed, value, operator)
        torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-10)
        assert error < 2e-10
    if accelerator.get("preconditioner_reuse"):
        assert solver._preconditioner_cache.rebuilds == 2
    if accelerator.get("recycle_directions"):
        assert len(solver._recycle_space.directions) == 3
    solver.reset_linear_accelerators()
    if solver._recycle_space is not None:
        assert not solver._recycle_space.directions
    if solver._preconditioner_cache is not None:
        assert solver._preconditioner_cache.age == 0


@pytest.mark.parametrize(
    "values",
    [
        {"preconditioner": "unknown"},
        {"preconditioner_reuse": 0},
        {"preconditioner_reuse": 2.5},
        {"preconditioner_reuse": True},
        {"recycle_directions": -1},
        {"recycle_directions": 9},
    ],
)
def test_invalid_accelerator_options_are_rejected(values):
    with pytest.raises(ValueError):
        LinearSolveOptions(**values)
