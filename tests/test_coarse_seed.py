"""An already converged pressure seed still receives the original residual checks."""

import pytest
import torch

from cardioforger.coupling.coarse_coupling import CoarseCouplingAcceleration
from cardioforger.mechanics.fem import MechanicalState, Mechanics, PreparedDynamics
from cardioforger.mechanics.newmark_options import NewmarkOptions
from cardioforger.solvers.linear_options import LinearSolveOptions
from cardioforger.solvers.newton_options import NewtonSolveOptions


def test_seed_exit_requires_explicit_boolean_selection():
    assert CoarseCouplingAcceleration().allow_converged_seed is False
    assert CoarseCouplingAcceleration(allow_converged_seed=True).allow_converged_seed is True
    with pytest.raises(ValueError, match="Boolean"):
        CoarseCouplingAcceleration(allow_converged_seed="yes")


@pytest.mark.parametrize("minimum", (0, 1))
@pytest.mark.parametrize("residual_scale", (0.5e-8, 2e-8))
def test_seed_guard_still_assembles_and_checks_original_final_residual(minimum, residual_scale):
    solver = Mechanics.__new__(Mechanics)
    solver.newmark_options = NewmarkOptions()
    solver.newton_iterations = 2
    solver.newton_solve_options = NewtonSolveOptions(exit_when_converged=True)
    solver.linear_solve_options = LinearSolveOptions(
        termination="conditional", skip_converged_linear_solves=True
    )
    solver.linear_skipped_solves_total = torch.zeros((), dtype=torch.int64)
    solver.newton_iterations_avoided_total = 0
    position = torch.zeros(4, 3, dtype=torch.float64)
    solver.free = torch.ones_like(position, dtype=torch.bool)
    force = torch.ones_like(position)
    external = -force + residual_scale
    mass = torch.zeros(1, 12, 12, dtype=torch.float64)
    solver.mass = mass
    solver.apply = lambda matrix, value: torch.zeros_like(value)
    assemblies, solves = [], []

    def elements(x, active, tangent_fp32=False):
        assemblies.append(x.clone())
        return force, mass, x.new_ones(1)

    def solve(matrix, rhs, operator):
        solves.append(rhs.clone())
        solver.last_linear_relative_residual = rhs.new_zeros(())
        return torch.zeros_like(rhs)

    solver.elements = elements
    solver.pressure_force = lambda x, pressure: external
    solver.linear_solve = solve
    state = MechanicalState(position, position.clone(), position.clone())
    prepared = PreparedDynamics(position.clone(), position.clone(), mass, mass)
    result, diagnostics = solver.advance(
        state,
        0.001,
        {},
        prepared_dynamics=prepared,
        initial_position=position.clone(),
        minimum_corrections=minimum,
    )
    expected_solves = minimum if residual_scale < 1e-8 else 2
    assert len(solves) == expected_solves
    assert len(assemblies) >= 2, "first assembled residual and final check are mandatory"
    torch.testing.assert_close(diagnostics[0], (force + external).norm() / force.norm())
    assert diagnostics[1] == 1
    torch.testing.assert_close(result.position, position, rtol=0, atol=0)
    torch.testing.assert_close(result.velocity, state.velocity, rtol=0, atol=0)
    torch.testing.assert_close(result.acceleration, state.acceleration, rtol=0, atol=0)
    torch.testing.assert_close(prepared.predicted_position, position, rtol=0, atol=0)
    assert solver.last_newton_residuals.shape == (3,)
    assert solver.last_linear_residuals.shape == (2,)
