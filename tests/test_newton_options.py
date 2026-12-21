"""Newton seed changes only the initial iterate; predictors/history remain intact."""

import pytest
import torch

from cardioforger.mechanics.fem import MechanicalState, Mechanics, PreparedDynamics
from cardioforger.mechanics.newmark_options import NewmarkOptions
from cardioforger.solvers.linear_options import LinearSolveOptions
from cardioforger.solvers.newton_options import NewtonSolveOptions


def test_predictor_default_and_explicit_validated_choice():
    assert NewtonSolveOptions().initial_guess == "predictor"
    with pytest.raises(ValueError, match="initial guess"):
        NewtonSolveOptions("clamped-predictor")


@pytest.mark.parametrize("policy", ("predictor", "accepted"))
@pytest.mark.parametrize("explicit", (False, True))
def test_initial_seed_preserves_newmark_predictor_and_constrained_coordinates(policy, explicit):
    solver = Mechanics.__new__(Mechanics)
    solver.newmark_options = NewmarkOptions()
    solver.newton_solve_options = NewtonSolveOptions(policy)
    solver.linear_solve_options = LinearSolveOptions()
    solver.newton_iterations = 1
    solver.free = torch.ones(4, 3, dtype=torch.bool)
    solver.free[0] = False
    x = torch.zeros(4, 3, dtype=torch.float64)
    state = MechanicalState(x, x.clone(), x.clone())
    predicted = torch.full_like(x, 0.001)
    velocity = torch.full_like(x, 0.3)
    prepared = PreparedDynamics(predicted, velocity, x.new_tensor(2), x.new_tensor(3))
    solver.mass = x.new_tensor(1)
    solver.apply = lambda matrix, value: matrix * value
    seen = []
    solver.elements = lambda position, active, tangent_fp32=False: (
        seen.append(position.clone()) or torch.zeros_like(x),
        x.new_zeros(()),
        x.new_ones(1),
    )
    solver.pressure_force = lambda *args: torch.zeros_like(x)
    right_sides = []

    def solve(matrix, rhs, operator):
        right_sides.append(rhs.clone())
        solver.last_linear_relative_residual = x.new_zeros(())
        return torch.zeros_like(x)

    solver.linear_solve = solve
    initial = torch.full_like(x, 0.0005) if explicit else None
    result, _ = solver.advance(
        state, 0.001, {}, prepared_dynamics=prepared, initial_position=initial
    )
    seed = initial if explicit else state.position if policy == "accepted" else predicted
    expected = torch.where(solver.free, seed, predicted)
    torch.testing.assert_close(seen[0], expected, rtol=0, atol=0)
    acceleration = (expected - predicted) / (0.3 * 0.001**2)
    actual_velocity = velocity + 0.6 * 0.001 * acceleration
    torch.testing.assert_close(right_sides[0], -(acceleration + 2 * actual_velocity))
    torch.testing.assert_close(result.acceleration, acceleration)
    torch.testing.assert_close(prepared.predicted_position, predicted, rtol=0, atol=0)
    torch.testing.assert_close(state.position, x, rtol=0, atol=0)
