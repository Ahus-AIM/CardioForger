"""Optional nonlinear guard keeps the original residual and removes loop work."""

import pytest
import torch
from test_linear_graph import problem  # noqa: F401

from cardioforger.mechanics.fem import MechanicalState, Mechanics, PreparedDynamics
from cardioforger.mechanics.newmark_options import NewmarkOptions
from cardioforger.solvers.linear_options import LinearSolveOptions
from cardioforger.solvers.linear_skip import converged_linear_rhs


def test_skip_requires_explicit_conditional_and_defaults_off():
    assert not LinearSolveOptions().skip_converged_linear_solves
    with pytest.raises(ValueError, match="requires conditional"):
        LinearSolveOptions(skip_converged_linear_solves=True)


@pytest.mark.parametrize("relative", (0.0, 0.5e-8, 2e-8, float("nan")))
def test_guard_is_stricter_than_final_acceptance_and_preserves_bad_residual(relative):
    force = torch.ones(4, 3, dtype=torch.float64)
    residual = force * relative
    rhs, skip = converged_linear_rhs(residual, force, force / 2)
    expected = relative <= 1e-8
    assert bool(skip) == expected
    torch.testing.assert_close(
        rhs, torch.zeros_like(rhs) if expected else -residual, equal_nan=True
    )


@pytest.mark.parametrize("skip_relative", (None, 1e-7))
def test_advance_retains_original_final_residual_and_constrained_iterate(skip_relative):
    solver = Mechanics.__new__(Mechanics)
    solver.newmark_options = NewmarkOptions()
    solver.newton_iterations = 2
    solver.linear_solve_options = LinearSolveOptions(
        termination="conditional", skip_converged_linear_solves=True
    )
    solver.linear_skipped_solves_total = torch.zeros((), dtype=torch.int64)
    position = torch.zeros(4, 3, dtype=torch.float64)
    force = torch.ones_like(position)
    limit = 1e-8 if skip_relative is None else skip_relative
    if skip_relative is not None:
        solver.numerical_policy = {"groups": {"mechanics": {"skip_relative": skip_relative}}}
    external = -force + 0.5 * limit
    solver.mass = torch.zeros(1, 12, 12, dtype=torch.float64)
    solver.apply = lambda matrix, value: torch.zeros_like(value)
    solver.elements = lambda x, active, tangent_fp32=False: (force, solver.mass, x.new_ones(1))
    solver.pressure_force = lambda x, pressure: external
    calls = []

    def solve(matrix, rhs, operator):
        calls.append(rhs.clone())
        solver.last_linear_relative_residual = rhs.new_zeros(())
        # Deliberately nonzero to verify an optional initial guess cannot move x.
        return torch.ones_like(rhs)

    solver.linear_solve = solve
    state = MechanicalState(position, position.clone(), position.clone())
    prepared = PreparedDynamics(position, position.clone(), solver.mass, solver.mass)
    result, diagnostics = solver.advance(state, 0.001, {}, prepared_dynamics=prepared)
    assert solver.linear_skipped_solves_total == 2
    assert all(torch.count_nonzero(rhs) == 0 for rhs in calls)
    torch.testing.assert_close(result.position, position, rtol=0, atol=0)
    assert 0 < diagnostics[0] < limit
    assert diagnostics[1] == 1


def test_guarded_zero_rhs_executes_no_actual_iterations_and_refreshes(problem):  # noqa: F811
    case, matrix, rhs, operator = problem
    solver = Mechanics(
        case,
        linear_iterations=80,
        linear_solve_options=LinearSolveOptions(
            termination="conditional", skip_converged_linear_solves=True
        ),
    )
    selected, skip = converged_linear_rhs(rhs * 1e-10, rhs, rhs)
    assert skip
    result = solver.linear_solve(matrix, selected, operator)
    assert solver.last_linear_iterations_device == 0
    torch.testing.assert_close(result, torch.zeros_like(rhs), rtol=0, atol=0)
    selected, skip = converged_linear_rhs(rhs, rhs, rhs)
    assert not skip
    result = solver.linear_solve(matrix, selected, operator)
    assert solver.last_linear_iterations_device > 0
    expected = solver._linear_solve_eager(matrix, -rhs, operator)
    torch.testing.assert_close(result, expected, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("limit,expected", [(1e-8, False), (1e-7, True)])
def test_explicit_guard_can_match_a_separately_recorded_acceptance_policy(limit, expected):
    force = torch.ones(4, 3, dtype=torch.float64)
    residual = force * 5e-8
    rhs, skip = converged_linear_rhs(residual, force, force / 2, relative_tolerance=limit)
    assert bool(skip) == expected
    torch.testing.assert_close(rhs, torch.zeros_like(rhs) if expected else -residual)


def test_mechanical_policy_keeps_exact_reference_threshold_and_allows_override():
    solver = Mechanics.__new__(Mechanics)
    solver.newmark_options = NewmarkOptions()
    assert solver._linear_relative_squared() == 1e-20
    solver.numerical_policy = {"groups": {"mechanics": {"linear_relative": 2e-6}}}
    assert solver._linear_relative_squared() == 4e-12


@pytest.mark.parametrize("acceptance_relative, accepted", ((None, False), (1e-6, True)))
def test_public_step_uses_attached_mechanical_acceptance(acceptance_relative, accepted):
    solver = Mechanics.__new__(Mechanics)
    solver.newmark_options = NewmarkOptions()
    result = MechanicalState(torch.zeros(1, 3), torch.zeros(1, 3), torch.zeros(1, 3))
    solver.advance = lambda *args: (result, torch.tensor([5e-7, 0.8], dtype=torch.float64))
    if acceptance_relative is not None:
        solver.numerical_policy = {
            "groups": {"mechanics": {"acceptance_relative": acceptance_relative}}
        }
    if accepted:
        assert solver.step(None, 0.001, {}) is result
        assert result.relative_residual == 5e-7
    else:
        with pytest.raises(RuntimeError, match="residual/Jacobian"):
            solver.step(None, 0.001, {})
