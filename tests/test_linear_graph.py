"""Captured BiCGSTAB parity while coefficients, correspondence and masks change."""

import os
from types import SimpleNamespace

import pytest
import torch

from cardioforger.mechanics.boundary_tangent import (
    BoundaryTangent,
    SumBoundaryTangent,
    _device_kernels,
)
from cardioforger.mechanics.fem import Mechanics
from cardioforger.solvers.linear_options import LinearSolveOptions


@pytest.fixture
def problem():
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    device = "cuda:0"
    nodes = torch.zeros((6, 3), dtype=torch.float64, device=device)
    cells = torch.tensor([[0, 1, 2, 3], [1, 2, 4, 5]], device=device)
    case = SimpleNamespace(
        nodes=nodes,
        cells=cells,
        fixed=torch.zeros_like(nodes, dtype=torch.bool),
        volume=nodes.new_ones(2),
        original_volume=None,
        basis=torch.eye(3, device=device, dtype=nodes.dtype)[None].repeat(2, 1, 1),
        parameters=nodes.new_ones((2, 12)),
    )
    entries = torch.arange(288, dtype=nodes.dtype, device=device).reshape(2, 12, 12)
    # A conditioned nonsymmetric operator, so the test exercises BiCGSTAB.
    matrix = 3 * torch.eye(12, device=device, dtype=nodes.dtype)[None] + entries.sin() / 50
    rhs = torch.arange(18, dtype=nodes.dtype, device=device).cos().reshape_as(nodes)
    kernels = _device_kernels(nodes.device)
    terms = []
    for width in (3, 6):
        indices = torch.arange(width, device=device)[None]
        values = torch.arange(width**2 * 9, dtype=nodes.dtype, device=device)
        values = values.sin().reshape(1, width * 3, width * 3) / 100
        terms.append(BoundaryTangent(indices, values, case.fixed.clone(), kernels))
    return case, matrix, rhs, SumBoundaryTangent(tuple(terms))


@pytest.mark.parametrize("with_boundary", [False, True])
@pytest.mark.parametrize("backend", ["element", "assembled"])
def test_graph_solver_matches_eager_and_refreshes_all_device_inputs(
    problem, with_boundary, backend
):
    case, matrix, rhs, operator = problem
    operator = operator if with_boundary else None
    solver = Mechanics(
        case,
        linear_iterations=20,
        use_cuda_graph=True,
        linear_solve_options=LinearSolveOptions(operator_backend=backend),
    )
    first = solver.linear_solve(matrix, rhs, operator)
    saved = first.clone()
    initial_graph = solver._linear_graph
    first_residual = solver.last_linear_relative_residual
    saved_residual = first_residual.clone()
    expected = solver._linear_solve_eager(matrix, rhs, operator)
    torch.testing.assert_close(first, expected, atol=1e-12, rtol=1e-11)
    # Refresh every mutable input without recapturing: also exercise changed IDs
    # and fixed masks, which can silently leave stale contact reactions otherwise.
    matrix = matrix * 1.7
    rhs = rhs.roll(1, 0) + 0.2
    if operator is not None:
        for term in operator.terms:
            term.indices = term.indices.flip(1).contiguous()
            term.matrix = term.matrix.transpose(1, 2).contiguous() * 1.3
            term.fixed[5, 1] = True
    actual = solver.linear_solve(matrix, rhs, operator)
    residual = solver.last_linear_relative_residual.clone()
    expected = solver._linear_solve_eager(matrix, rhs, operator)
    assert solver._linear_graph is initial_graph
    assert initial_graph.replay_count == 2
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-11)
    torch.testing.assert_close(
        residual, solver.last_linear_relative_residual, atol=1e-14, rtol=1e-3
    )
    torch.testing.assert_close(first, saved, atol=0, rtol=0)
    torch.testing.assert_close(first_residual, saved_residual, atol=0, rtol=0)
    assert residual < 1e-10
    # Iteration budget is a part of the capture signature.
    solver.linear_iterations += 1
    solver.linear_solve(matrix, rhs, operator)
    assert solver._linear_graph is not initial_graph


def test_graph_is_optional_and_unknown_callable_remains_eager(problem):
    case, matrix, rhs, _ = problem
    ordinary = Mechanics(case, linear_iterations=20)
    assert not ordinary.use_cuda_graph
    accelerated = Mechanics(case, linear_iterations=20, use_cuda_graph=True)
    operator = lambda vector: vector / 10  # noqa: E731
    expected = ordinary.linear_solve(matrix, rhs, operator)
    actual = accelerated.linear_solve(matrix, rhs, operator)
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-11)
    assert accelerated._linear_graph is None


def test_real_heart_corrected_advance_graph_parity():
    fixture = os.environ.get("CARDIOFORGER_PRELOAD_FIXTURE")
    if not fixture:
        pytest.skip("set CARDIOFORGER_PRELOAD_FIXTURE for complete corrected advance graph parity")
    if not torch.cuda.is_available():
        pytest.fail("the explicitly requested real-heart graph check requires CUDA")
    from cardioforger.core.case import load_case
    from cardioforger.mechanics.boundary import ContactBoundary

    case = load_case(fixture)
    solver = Mechanics(case, newton_iterations=4, linear_iterations=240)
    initial = solver.initial_state(settle=False)
    contact = ContactBoundary(
        initial.position,
        case.surfaces[160],
        case.surfaces[161],
        fixed=case.fixed,
        force_mode="balanced",
    )
    eager, eager_diagnostics = solver.advance(initial, 0.001, {131: 1000.0}, boundary=contact)
    solver.use_cuda_graph = True
    graph, graph_diagnostics = solver.advance(initial, 0.001, {131: 1000.0}, boundary=contact)
    assert eager_diagnostics[0] < 1e-7
    assert graph_diagnostics[0] < 1e-7
    assert graph_diagnostics[1] > 0
    torch.testing.assert_close(graph.position, eager.position, atol=1e-13, rtol=0)
    torch.testing.assert_close(graph.velocity, eager.velocity, atol=1e-9, rtol=1e-8)
    torch.testing.assert_close(graph.acceleration, eager.acceleration, atol=1e-6, rtol=1e-7)


@pytest.mark.parametrize("solver_class", ("fixed", "conditional"))
@pytest.mark.parametrize("policy_key,value", (("linear_relative", 1e-7), ("skip_relative", 1e-6)))
def test_capture_signature_tracks_numerical_policy_without_cuda(solver_class, policy_key, value):
    from cardioforger.solvers.linear_graph import CUDALinearSolve
    from cardioforger.solvers.linear_termination import ConditionalLinearSolve

    graph_class = CUDALinearSolve if solver_class == "fixed" else ConditionalLinearSolve
    # Signature construction uses metadata only and must not allocate CUDA work.
    tensor = SimpleNamespace(
        is_cuda=True, shape=(4, 3), dtype=torch.float64, device=torch.device("cuda:0")
    )
    solver = SimpleNamespace(
        linear_iterations=240,
        linear_solve_options=LinearSolveOptions(),
        free=SimpleNamespace(data_ptr=lambda: 1),
    )
    reference = graph_class.signature(solver, tensor, tensor, None)
    solver.numerical_policy = {
        "groups": {"mechanics": {"linear_relative": 1e-10, "skip_relative": 1e-8}}
    }
    assert graph_class.signature(solver, tensor, tensor, None) == reference
    solver.numerical_policy["groups"]["mechanics"][policy_key] = value
    assert graph_class.signature(solver, tensor, tensor, None) != reference
