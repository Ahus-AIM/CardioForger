"""Independent linear oscillator oracle, literal upstream parity and history safety."""

import ast
import inspect
import textwrap
from types import SimpleNamespace

import pytest
import torch

from cardioforger.mechanics.fem import MechanicalState, Mechanics, PreparedDynamics
from cardioforger.mechanics.newmark_options import NewmarkOptions
from cardioforger.solvers.linear_options import LinearSolveOptions
from cardioforger.solvers.newton_globalization import deformation_jacobians
from cardioforger.solvers.newton_options import NewtonSolveOptions


def oscillator(*, mode=None, backtracking=False):
    nodes = torch.tensor(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=torch.float64,
    )
    cells = torch.tensor([[0, 1, 2, 3]])
    gradient = nodes.new_tensor(
        [[[-1.0, -1.0, -1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]]
    )
    solver = Mechanics.__new__(Mechanics)
    solver.newmark_options = NewmarkOptions()
    solver.case = SimpleNamespace(nodes=nodes, cells=cells, gradient=gradient)
    solver.free = torch.ones_like(nodes, dtype=torch.bool)
    solver.mass = nodes.new_tensor(2.0)
    solver.last_linear_relative_residual = nodes.new_zeros(())
    solver.upstream_damping_history = True
    solver.newton_iterations = 1
    solver.linear_solve_options = LinearSolveOptions()
    solver.newton_solve_options = NewtonSolveOptions(
        globalization="backtracking" if backtracking else "none"
    )
    if mode is not None:
        solver.newmark_options = NewmarkOptions(mode)
    stiffness = nodes.new_tensor(11.0)
    load = torch.full_like(nodes, 0.15)
    solver.apply = lambda matrix, vector: matrix * vector
    # Newton iterations request the FP32 tangent; this linear oracle has no precision.
    solver.elements = lambda x, tension, tangent_fp32=False: (
        stiffness * (x - nodes),
        stiffness,
        deformation_jacobians(x, cells, gradient),
    )
    solver.pressure_force = lambda x, pressure: -load

    def solve(matrix, rhs, operator):
        solver.last_linear_relative_residual = nodes.new_zeros(())
        return rhs / matrix

    solver.linear_solve = solve
    x = nodes.clone()
    x[1, 0] += 0.02
    velocity = torch.full_like(nodes, 0.01)
    acceleration = torch.full_like(nodes, -0.03)
    state = MechanicalState(x, velocity, acceleration, damping=nodes.new_tensor(0.7))
    return solver, state, stiffness, load


@pytest.mark.parametrize("mode", ["upstream", "damped"])
@pytest.mark.parametrize("backtracking", [False, True])
def test_actual_advance_matches_independent_discrete_oscillator_solution(mode, backtracking):
    solver, state, stiffness, load = oscillator(mode=mode, backtracking=backtracking)
    beta, gamma = NewmarkOptions(mode).beta, 0.6
    dt, mass, damping = 0.01, solver.mass, state.damping
    initial = {key: value.clone() for key, value in vars(state).items() if torch.is_tensor(value)}
    # Eliminate x and v analytically from m*a + c*v + k*(x-rest) = load.
    predictor = state.position + dt * state.velocity + (0.5 - beta) * dt**2 * state.acceleration
    predictor_v = state.velocity + (1 - gamma) * dt * state.acceleration
    expected_a = (load - damping * predictor_v - stiffness * (predictor - solver.case.nodes)) / (
        mass + gamma * dt * damping + beta * dt**2 * stiffness
    )
    expected_x = predictor + beta * dt**2 * expected_a
    expected_v = predictor_v + gamma * dt * expected_a
    result, diagnostic = solver.advance(state, dt, {}, update_damping=False)
    torch.testing.assert_close(result.position, expected_x, rtol=0, atol=3e-16)
    torch.testing.assert_close(result.acceleration, expected_a, rtol=2e-11, atol=3e-12)
    torch.testing.assert_close(result.velocity, expected_v, rtol=2e-12, atol=3e-14)
    assert diagnostic[0] < 1e-10 and diagnostic[1] > 0
    for key, value in initial.items():
        assert torch.equal(getattr(state, key), value)
    if backtracking:
        assert solver.last_newton_globalization["factors"].eq(1).all()


def literal_upstream_method(method):
    """Parity control pins original literal coefficients, preserving operation order.

    This checks bitwise default compatibility; the independent oracle above
    checks the equations rather than relying on this control.
    """
    tree = ast.parse(textwrap.dedent(inspect.getsource(method)))
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Tuple)
            and [part.id for part in node.targets[0].elts] == ["beta", "gamma"]
        ):
            node.value = ast.Tuple(elts=[ast.Constant(0.3), ast.Constant(0.6)], ctx=ast.Load())
    namespace = {}
    exec(
        compile(ast.fix_missing_locations(tree), "<literal-upstream>", "exec"),
        method.__globals__,
        namespace,
    )
    return namespace[method.__name__]


@pytest.mark.parametrize("explicit", [False, True])
def test_default_and_explicit_upstream_are_bitwise_literal_coefficient_compatible(explicit):
    actual, state, _, _ = oscillator(mode="upstream" if explicit else None)
    control, _, _, _ = oscillator()
    control.prepare_dynamics = literal_upstream_method(Mechanics.prepare_dynamics).__get__(control)
    control.advance = literal_upstream_method(Mechanics.advance).__get__(control)
    a, b = actual.prepare_dynamics(state, 0.01), control.prepare_dynamics(state, 0.01)
    for key in ("predicted_position", "predicted_velocity", "damping", "dynamic_tangent"):
        assert torch.equal(getattr(a, key), getattr(b, key))
    assert torch.equal(a.damping, 500 * actual.mass + 0.005 * 11 + 0.005 * state.damping)
    answer, diagnostics = actual.advance(state, 0.01, {}, prepared_dynamics=a)
    baseline, reference = control.advance(state, 0.01, {}, prepared_dynamics=b)
    for key in ("position", "velocity", "acceleration", "damping"):
        assert torch.equal(getattr(answer, key), getattr(baseline, key))
    assert torch.equal(diagnostics, reference)


@pytest.mark.parametrize("tagged", [False, True])
def test_damped_rejects_upstream_or_untagged_prepared_terms_before_material_calls(tagged):
    solver, state, _, _ = oscillator()
    prepared = solver.prepare_dynamics(state, 0.01)
    if not tagged:
        prepared = PreparedDynamics(
            prepared.predicted_position,
            prepared.predicted_velocity,
            prepared.damping,
            prepared.dynamic_tangent,
        )
    solver.newmark_options = NewmarkOptions("damped")
    solver.elements = lambda *args: pytest.fail("Mismatched terms reached material evaluation")
    with pytest.raises(ValueError, match="Prepared dynamics Newmark policy differs"):
        solver.advance(state, 0.01, {}, prepared_dynamics=prepared)


def test_failed_public_step_does_not_mutate_accepted_histories_or_integration_policy():
    solver, state, _, _ = oscillator(mode="damped")
    old = {key: value.clone() for key, value in vars(state).items() if torch.is_tensor(value)}
    good_solve = solver.linear_solve
    solver.linear_solve = lambda *args: torch.full_like(state.position, float("nan"))
    with pytest.raises(RuntimeError, match="Mechanical step failed"):
        solver.step(state, 0.01, {})
    for key, value in old.items():
        assert torch.equal(getattr(state, key), value)
    assert solver.newmark_options == NewmarkOptions("damped")
    solver.linear_solve = good_solve
    result, _ = solver.advance(state, 0.01, {})
    assert torch.isfinite(result.position).all()


def test_policy_setter_rejects_untyped_values():
    solver = Mechanics.__new__(Mechanics)
    solver.newmark_options = NewmarkOptions()
    assert solver.newmark_options == NewmarkOptions()
    with pytest.raises(TypeError):
        solver.newmark_options = {"beta": 0.3025, "gamma": 0.6}
