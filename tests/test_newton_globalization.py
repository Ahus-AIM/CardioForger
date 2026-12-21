"""Nonlinear overshoot, geometric safety and immutable physical-history checks."""

from types import SimpleNamespace

import pytest
import torch

from cardioforger.mechanics.fem import MechanicalState, Mechanics, PreparedDynamics
from cardioforger.mechanics.newmark_options import NewmarkOptions
from cardioforger.solvers.linear_options import LinearSolveOptions
from cardioforger.solvers.newton_globalization import (
    backtrack,
    deformation_jacobians,
    feasible_geometry,
)
from cardioforger.solvers.newton_options import NewtonSolveOptions


def tetrahedron():
    nodes = torch.tensor(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float64
    )
    cells = torch.tensor([[0, 1, 2, 3]])
    gradient = torch.tensor(
        [[[-1.0, -1.0, -1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]],
        dtype=torch.float64,
    )
    return nodes, cells, gradient


def test_geometry_matches_known_affine_determinant_and_rejects_inversion_nan():
    nodes, cells, gradient = tetrahedron()
    affine = torch.tensor([[2.0, 0.3, 0.2], [0.0, 3.0, 0.1], [0.0, 0.0, 4.0]], dtype=nodes.dtype)
    moved = nodes @ affine.T + 20
    torch.testing.assert_close(
        deformation_jacobians(moved, cells, gradient), nodes.new_tensor([24])
    )
    assert feasible_geometry(moved, cells, gradient)
    moved[1] = moved[0] - (moved[1] - moved[0])
    assert not feasible_geometry(moved, cells, gradient)
    moved[1] = float("nan")
    assert not feasible_geometry(moved, cells, gradient)


def test_backtracking_rescues_inverted_full_step_before_material_evaluation():
    x, cells, gradient = tetrahedron()
    direction = torch.zeros_like(x)
    direction[1, 0] = -2
    evaluated = []

    def residual(candidate):
        assert feasible_geometry(candidate, cells, gradient), "unsafe material evaluation"
        evaluated.append(candidate.clone())
        return candidate[1, 0:1] - 0.1

    choice = backtrack(
        x,
        direction,
        x.new_tensor(0.9),
        x.new_ones(()),
        lambda candidate: feasible_geometry(candidate, cells, gradient),
        residual,
        NewtonSolveOptions(globalization="backtracking"),
    )
    assert choice.accepted
    assert choice.factor == 0.25
    assert choice.position[1, 0] == 0.5
    assert len(evaluated) == 6
    torch.testing.assert_close(choice.feasible[:3], torch.tensor([False, False, True]))
    assert torch.isinf(choice.relative_residuals[:2]).all()


def make_solver(*, globalize, initial=0.1, direction=None, iterations=1, check=True):
    nodes, cells, gradient = tetrahedron()
    solver = Mechanics.__new__(Mechanics)
    solver.newmark_options = NewmarkOptions()
    solver.case = SimpleNamespace(nodes=nodes, cells=cells, gradient=gradient)
    solver.free = torch.ones_like(nodes, dtype=torch.bool)
    solver.newton_solve_options = NewtonSolveOptions(
        globalization="backtracking" if globalize else "none"
    )
    solver.linear_solve_options = LinearSolveOptions()
    solver.newton_iterations = iterations
    solver.mass = nodes.new_zeros(())
    solver.apply = lambda matrix, vector: matrix * vector
    seen = []

    def elements(position, active, tangent_fp32=False):
        if check:
            assert feasible_geometry(position, cells, gradient), "inverse/log saw an unsafe input"
        seen.append(position.clone())
        force = torch.zeros_like(position)
        force[1, 0] = position[1, 0] ** 3
        tangent = 3 * position[1, 0] ** 2
        return force, tangent, deformation_jacobians(position, cells, gradient)

    def external(position, pressures):
        result = torch.zeros_like(position)
        result[1, 0] = -1
        return result

    def solve(matrix, rhs, operator):
        solver.last_linear_relative_residual = nodes.new_zeros(())
        if direction is not None:
            return direction.clone()
        return rhs / matrix

    solver.elements, solver.pressure_force, solver.linear_solve = elements, external, solve
    position = nodes.clone()
    position[1, 0] = initial
    zero = torch.zeros_like(position)
    state = MechanicalState(position, zero.clone(), zero.clone(), damping=nodes.new_tensor(0.7))
    prepared = PreparedDynamics(
        position.clone(), zero.clone(), nodes.new_zeros(()), nodes.new_zeros(())
    )
    return solver, state, prepared, seen


def test_actual_newton_cubic_overshoot_reduces_residual_and_converges():
    ordinary, state, prepared, _ = make_solver(globalize=False)
    full, _ = ordinary.advance(state, 0.001, {}, prepared_dynamics=prepared)
    assert abs(full.position[1, 0] ** 3 - 1) > abs(state.position[1, 0] ** 3 - 1)
    solver, state, prepared, _ = make_solver(globalize=True, iterations=5)
    accepted = {
        key: value.clone() for key, value in vars(state).items() if isinstance(value, torch.Tensor)
    }
    predictor = prepared.predicted_position.clone()
    activation_history = torch.arange(10, dtype=torch.float64)
    activation_copy = activation_history.clone()
    tension_calls = []

    def tension(position):
        tension_calls.append(position.clone())
        return activation_history.sum() * 0

    result, diagnostics = solver.advance(state, 0.001, {}, tension, prepared_dynamics=prepared)
    assert solver.last_newton_globalization["factors"][0] == 0.03125
    assert diagnostics[0] < 1e-7
    torch.testing.assert_close(result.position[1, 0], result.position.new_tensor(1.0))
    assert len(tension_calls) == 5 * 7 + 1
    assert solver.last_newton_globalization["trial_residual_evaluations"] == 30
    assert solver.last_newton_globalization["residual_evaluations"] == 36
    for key, value in accepted.items():
        torch.testing.assert_close(getattr(state, key), value, rtol=0, atol=0)
    torch.testing.assert_close(prepared.predicted_position, predictor, rtol=0, atol=0)
    torch.testing.assert_close(activation_history, activation_copy, rtol=0, atol=0)
    expected_accel = (result.position - predictor) / (0.3 * 0.001**2)
    torch.testing.assert_close(result.acceleration, expected_accel)


def test_invalid_predictor_falls_back_without_changing_newmark_predictor():
    solver, state, prepared, seen = make_solver(globalize=True, initial=1)
    predictor = prepared.predicted_position.clone()
    predictor[1, 0] = -1
    prepared = PreparedDynamics(
        predictor, prepared.predicted_velocity, prepared.damping, prepared.dynamic_tangent
    )
    result, _ = solver.advance(state, 0.001, {}, prepared_dynamics=prepared)
    torch.testing.assert_close(seen[0], state.position)
    assert solver.last_newton_globalization["seed_fallback"]
    torch.testing.assert_close(prepared.predicted_position, predictor, rtol=0, atol=0)
    torch.testing.assert_close(result.acceleration, (result.position - predictor) / (0.3e-6))


def test_failed_ladder_retains_old_iterate_and_never_certifies_bad_accepted_state():
    solver, state, prepared, seen = make_solver(
        globalize=True, initial=1, direction=torch.full((4, 3), float("nan"))
    )
    result, diagnostics = solver.advance(state, 0.001, {}, prepared_dynamics=prepared)
    torch.testing.assert_close(result.position, state.position)
    assert not solver.last_newton_globalization["accepted"].any()
    assert diagnostics[0] == 0
    # Invalid accepted history may use reference for safe evaluation only.
    state.position[1, 0] = -1
    prepared = PreparedDynamics(
        state.position.clone(),
        prepared.predicted_velocity,
        prepared.damping,
        prepared.dynamic_tangent,
    )
    _, failed = solver.advance(state, 0.001, {}, prepared_dynamics=prepared)
    assert torch.isinf(failed[0]) and failed[1] < 0
    assert all(feasible_geometry(p, solver.case.cells, solver.case.gradient) for p in seen)


def test_full_feasible_decreasing_step_matches_default_exactly():
    a, state, prepared, _ = make_solver(globalize=False, initial=0.9)
    b, _, _, _ = make_solver(globalize=True, initial=0.9)
    original, original_diagnostic = a.advance(state, 0.001, {}, prepared_dynamics=prepared)
    safeguarded, diagnostic = b.advance(state, 0.001, {}, prepared_dynamics=prepared)
    for name in ("position", "velocity", "acceleration"):
        torch.testing.assert_close(
            getattr(original, name), getattr(safeguarded, name), rtol=0, atol=0
        )
    torch.testing.assert_close(original_diagnostic, diagnostic, rtol=0, atol=0)
    assert b.last_newton_globalization["factors"][0] == 1
    assert a.last_newton_globalization is None


def test_no_tensor_host_scalar_reads(monkeypatch):
    solver, state, prepared, _ = make_solver(globalize=True, check=False)

    def forbidden(*args, **kwargs):
        raise AssertionError("host scalar or tensor transfer")

    with monkeypatch.context() as patch:
        for method in ("item", "__bool__", "cpu", "numpy"):
            patch.setattr(torch.Tensor, method, forbidden)
        result, _ = solver.advance(state, 0.001, {}, prepared_dynamics=prepared)
    assert torch.isfinite(result.position).all()


@pytest.mark.parametrize(
    "settings",
    [
        {"globalization": "clamp"},
        {"backtracking_factors": ()},
        {"backtracking_factors": (1.0, 0.5, 0.5)},
        {"backtracking_factors": (0.5, 0.25)},
        {"backtracking_factors": (1.0, 0)},
        {"backtracking_factors": (1.0, float("nan"))},
        {"sufficient_decrease": -1},
        {"sufficient_decrease": float("nan")},
    ],
)
def test_invalid_options_rejected(settings):
    with pytest.raises(ValueError):
        NewtonSolveOptions(**settings)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_backtracking_captures_and_replays_without_host_control_flow():
    nodes, cells, gradient = tetrahedron()
    x, cells, gradient = (value.cuda() for value in (nodes, cells, gradient))
    direction = torch.zeros_like(x)
    direction[1, 0] = -2
    options = NewtonSolveOptions(globalization="backtracking")
    residual_norm, scale = x.new_tensor(0.9), x.new_ones(())

    def run():
        return backtrack(
            x,
            direction,
            residual_norm,
            scale,
            lambda candidate: feasible_geometry(candidate, cells, gradient),
            lambda candidate: candidate[1, 0:1] - 0.1,
            options,
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = run()
    graph.replay()
    torch.testing.assert_close(result.factor, x.new_tensor(0.25), rtol=0, atol=0)
    assert result.accepted
    torch.testing.assert_close(result.position[1, 0], x.new_tensor(0.5), rtol=0, atol=0)


def test_accepted_seed_fallback_preserves_prescribed_constrained_motion():
    solver, state, prepared, seen = make_solver(globalize=True, initial=1)
    solver.free[0] = False
    predictor = prepared.predicted_position.clone()
    predictor[0, 0] = 0.1  # Prescribed displacement differs from accepted coordinates.
    predictor[1, 0] = -1  # Invalid free-node predictor triggers fallback.
    prepared = PreparedDynamics(
        predictor, prepared.predicted_velocity, prepared.damping, prepared.dynamic_tangent
    )
    result, _ = solver.advance(state, 0.001, {}, prepared_dynamics=prepared)
    expected_seed = torch.where(solver.free, state.position, predictor)
    torch.testing.assert_close(seen[0], expected_seed, rtol=0, atol=0)
    torch.testing.assert_close(result.position[0], predictor[0], rtol=0, atol=0)
    assert solver.last_newton_globalization["seed_fallback"]
    assert solver.last_newton_globalization["initial_search_feasible"]


def test_unprepared_invalid_accepted_state_never_reaches_material_and_is_rejected():
    solver, state, _, seen = make_solver(
        globalize=True, initial=-1, direction=torch.zeros((4, 3), dtype=torch.float64)
    )
    solver.upstream_damping_history = True
    original_position, original_damping = state.position.clone(), state.damping.clone()
    # Exercise the real prepare_dynamics path before the seed check as well.
    _, diagnostics = solver.advance(state, 0.001, {})
    assert len(seen) == 9  # preparation, Newton baseline, six ladder calls, final residual
    assert all(feasible_geometry(p, solver.case.cells, solver.case.gradient) for p in seen)
    torch.testing.assert_close(seen[0], solver.case.nodes, rtol=0, atol=0)
    assert not solver.last_newton_globalization["accepted_state_feasible"]
    assert not solver.last_newton_globalization["initial_search_feasible"]
    assert torch.isinf(diagnostics[0]) and diagnostics[1] < 0
    torch.testing.assert_close(state.position, original_position, rtol=0, atol=0)
    torch.testing.assert_close(state.damping, original_damping, rtol=0, atol=0)
