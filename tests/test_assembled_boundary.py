"""Sparse full-operator equivalence, topology refresh and captured solve inputs."""

import os
import weakref
from types import SimpleNamespace

import pytest
import torch

from cardioforger.mechanics.assembled_boundary import AssembledBoundaryOperator
from cardioforger.mechanics.boundary_tangent import (
    BoundaryTangent,
    SumBoundaryTangent,
    _device_kernels,
    pressure_linearize,
)
from cardioforger.mechanics.fem import Mechanics
from cardioforger.solvers.linear_options import LinearSolveOptions


@pytest.fixture
def problem():
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    device = os.environ.get("CARDIAC_TEST_DEVICE", "cuda:0")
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
    case.fixed[0, 1] = True
    values = torch.arange(288, dtype=nodes.dtype, device=device).reshape(2, 12, 12)
    matrix = 3 * torch.eye(12, device=device, dtype=nodes.dtype)[None] + values.sin() / 50
    rhs = torch.arange(18, dtype=nodes.dtype, device=device).cos().reshape_as(nodes)
    rhs = rhs * ~case.fixed
    terms = []
    kernels = _device_kernels(nodes.device)
    for width in (3, 6):
        indices = torch.arange(width, device=device)[None]
        entries = torch.arange(width**2 * 9, dtype=nodes.dtype, device=device)
        entries = entries.sin().reshape(1, width * 3, width * 3) / 100
        terms.append(BoundaryTangent(indices, entries, case.fixed.clone(), kernels))
    return case, matrix, rhs, SumBoundaryTangent(tuple(terms))


def test_full_backend_is_explicit_and_cpu_rejected():
    assert LinearSolveOptions().operator_backend == "element"
    assert (
        LinearSolveOptions(operator_backend="assembled_full").operator_backend == "assembled_full"
    )
    with pytest.raises(ValueError, match="requires CUDA"):
        AssembledBoundaryOperator(4, device="cpu")


def test_sparse_boundary_matches_dense_oracle_and_refreshes_duplicates(problem):
    case, _, vector, operator = problem
    # Repeated node IDs require summing off-diagonal local entries into one slot.
    operator.terms[1].indices[0, -1] = 2
    assembled = AssembledBoundaryOperator(len(case.nodes), device=case.nodes.device)
    actual_operator = assembled.prepare(operator)
    actual = actual_operator(vector)
    expected = operator(vector)
    torch.testing.assert_close(actual, expected, atol=2e-16, rtol=2e-14)
    dense = torch.zeros(18, 18, dtype=torch.float64)
    for term in operator.terms:
        for ids, matrix in zip(term.indices.cpu(), term.matrix.cpu(), strict=True):
            dofs = (3 * ids[:, None] + torch.arange(3)).reshape(-1)
            free = ~term.fixed.cpu().reshape(-1)[dofs]
            for row, global_row in enumerate(dofs):
                for col, global_col in enumerate(dofs):
                    dense[global_row, global_col] += matrix[row, col] * free[row] * free[col]
    torch.testing.assert_close(
        actual.cpu().flatten(), dense @ vector.cpu().flatten(), atol=2e-16, rtol=2e-14
    )
    original = actual.clone()
    operator.terms[1].matrix.mul_(1.7)
    operator.terms[0].fixed[4, 2] = True
    assembled.prepare(operator)
    assert assembled.topology_rebuilds == 1
    torch.testing.assert_close(assembled.operator(vector), operator(vector), atol=2e-16, rtol=2e-14)
    operator.terms[1].indices[0, -1] = 5
    assembled.prepare(operator)
    assert assembled.topology_rebuilds == 2
    torch.testing.assert_close(assembled.operator(vector), operator(vector), atol=2e-16, rtol=2e-14)
    torch.testing.assert_close(actual, original, atol=0, rtol=0)
    empty = assembled.prepare(None)
    torch.testing.assert_close(empty(vector), torch.zeros_like(vector), atol=0, rtol=0)


@pytest.mark.parametrize("termination", ("fixed", "conditional"))
@pytest.mark.parametrize("preconditioner", ("element", "boundary_aware"))
def test_full_captured_solver_refreshes_topology_coefficients_and_masks(
    problem, termination, preconditioner
):
    case, matrix, rhs, operator = problem
    solver = Mechanics(
        case,
        linear_iterations=30,
        use_cuda_graph=True,
        linear_solve_options=LinearSolveOptions(
            termination=termination,
            preconditioner=preconditioner,
            operator_backend="assembled_full",
        ),
    )
    actual = solver.linear_solve(matrix, rhs, operator)
    first_result = actual
    graph = solver._linear_graph if termination == "fixed" else solver._conditional_linear_graph
    previous = actual.clone()
    expected = solver._linear_solve_eager(matrix, rhs, operator)
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-11)
    assert solver.last_linear_relative_residual < 1e-10
    for term in operator.terms:
        term.indices = term.indices.flip(1).contiguous()
        term.matrix = term.matrix.transpose(1, 2).contiguous() * 1.3
        term.fixed[5, 1] = True
    moved_rhs = rhs.roll(1, 0) * ~case.fixed
    actual = solver.linear_solve(matrix * 1.7, moved_rhs, operator)
    expected = solver._linear_solve_eager(matrix * 1.7, moved_rhs, operator)
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-11)
    torch.testing.assert_close(first_result, previous, atol=0, rtol=0)
    # Remove a contact node, changing the compressed CSR dimensions and capture signature.
    operator.terms[1].indices[0, -1] = operator.terms[1].indices[0, 1]
    actual = solver.linear_solve(matrix, rhs, operator)
    assert (
        solver._linear_graph if termination == "fixed" else solver._conditional_linear_graph
    ) is graph
    expected = solver._linear_solve_eager(matrix, rhs, operator)
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-11)
    assert solver._active_assembled_operator is None


def test_pressure_new_linearization_reuses_static_topology(problem):
    case, _, vector, _ = problem
    x = case.nodes.clone()
    x[1, 0], x[2, 1] = 1.0, 1.0
    surfaces = {131: torch.tensor([[0, 1, 2]], device=x.device)}
    prepared = AssembledBoundaryOperator(len(x), device=x.device)
    for factor in (1.0, 1.1):
        tangent = pressure_linearize(x * factor, surfaces, {131: 3.0}, fixed=case.fixed)
        actual = prepared.prepare(tangent)(vector)
        torch.testing.assert_close(actual, tangent(vector), atol=2e-16, rtol=2e-14)
    assert prepared.topology_rebuilds == 1


def test_replacement_indices_cannot_alias_forced_key_or_freed_tensor(problem):
    case, _, vector, operator = problem
    term = operator.terms[1]
    term.topology_key = "forced-same-key"
    prepared = AssembledBoundaryOperator(len(case.nodes), device=case.nodes.device)
    prepared.prepare(operator)
    original = weakref.ref(term.indices)
    term.indices = term.indices.flip(1).contiguous()
    assert original() is not None  # Cache retains every pointer-keyed dependency.
    actual = prepared.prepare(operator)(vector)
    assert prepared.topology_rebuilds == 2
    torch.testing.assert_close(actual, operator(vector), atol=2e-16, rtol=2e-14)


def test_inference_rejection_is_limited_to_full_assembly(problem):
    case, _, vector, _ = problem
    prepared = AssembledBoundaryOperator(len(case.nodes), device=case.nodes.device)
    with torch.inference_mode():
        nodes = case.nodes.clone()
        surfaces = {131: torch.tensor([[0, 1, 2]], device=nodes.device)}
        tangent = pressure_linearize(nodes, surfaces, {131: 3.0}, fixed=case.fixed)
        assert torch.isfinite(tangent(vector)).all()
        with pytest.raises(ValueError, match="inference tensors"):
            prepared.prepare(tangent)


def test_two_low_rank_terms_are_merged_into_one_with_the_same_action(problem):
    from cardioforger.mechanics.low_rank_boundary import LowRankBoundaryTangent

    case, _, vector, operator = problem
    factors = [
        torch.arange(18 * rank, dtype=torch.float64, device=vector.device).sin().reshape(6, 3, rank)
        for rank in (2, 1)
    ]
    summed = SumBoundaryTangent(
        (*operator.terms, *(LowRankBoundaryTangent(f.contiguous()) for f in factors))
    )
    assembled = AssembledBoundaryOperator(len(case.nodes), device=case.nodes.device)
    prepared = assembled.prepare(summed)
    low = [t for t in prepared.terms if isinstance(t, LowRankBoundaryTangent)]
    assert len(low) == 1 and low[0].factor.shape[2] == 3
    torch.testing.assert_close(prepared(vector), summed(vector), atol=1e-13, rtol=1e-12)
    # a single low-rank term is passed through unchanged
    single = SumBoundaryTangent((*operator.terms, LowRankBoundaryTangent(factors[0].contiguous())))
    again = AssembledBoundaryOperator(len(case.nodes), device=case.nodes.device).prepare(single)
    kept = next(t for t in again.terms if isinstance(t, LowRankBoundaryTangent))
    assert kept.factor.shape[2] == 2
