"""Optional vector fusion retains nonsymmetric solves, live inputs and guards."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scipy import sparse
from scipy.sparse.linalg import spsolve
from test_linear_graph import problem  # noqa: F401

from cardioforger.mechanics.fem import Mechanics
from cardioforger.mechanics.mechanical_vectors import FusedMechanicalLinearSolve
from cardioforger.solvers.linear_options import LinearSolveOptions


def test_mechanical_vector_options_are_explicit_and_default_off():
    assert LinearSolveOptions().vector_backend == "torch"
    for options in (
        {"vector_backend": "unknown"},
        {"vector_backend": "fused"},
        {
            "vector_backend": "fused",
            "termination": "conditional",
            "preconditioner": "spatial8",
            "operator_backend": "assembled_full",
        },
    ):
        with pytest.raises(ValueError, match=r"[Vv]ector|Fused"):
            LinearSolveOptions(**options)
    assert LinearSolveOptions("conditional", vector_backend="fused").vector_backend == "fused"


def test_fused_cpu_request_has_explicit_capability_error():
    with pytest.raises(RuntimeError, match="requires CUDA"):
        FusedMechanicalLinearSolve.signature(None, torch.eye(12)[None], torch.ones(4, 3), None)


@pytest.mark.parametrize("iterations", [1, 2, 80])
@pytest.mark.parametrize("backend", ["element", "assembled_full"])
@pytest.mark.parametrize("preconditioner", ["element", "boundary_aware"])
def test_fused_matches_reference_and_refreshes_live_boundary_inputs(
    problem,  # noqa: F811
    iterations,
    backend,
    preconditioner,
):
    case, matrix, rhs, operator = problem
    options = {
        "termination": "conditional",
        "operator_backend": backend,
        "preconditioner": preconditioner,
    }
    reference = Mechanics(
        case, linear_iterations=iterations, linear_solve_options=LinearSolveOptions(**options)
    )
    solver = Mechanics(
        case,
        linear_iterations=iterations,
        linear_solve_options=LinearSolveOptions(**options, vector_backend="fused"),
    )
    for changed in (False, True):
        if changed:
            matrix = matrix * 1.7
            solver.free[5, 1] = reference.free[5, 1] = False
            rhs = rhs.roll(1, 0) * solver.free
            for term in operator.terms:
                term.indices = term.indices.flip(1).contiguous()
                term.matrix = term.matrix.transpose(-1, -2).contiguous() * 1.4
                term.fixed[5, 1] = True
        expected = reference.linear_solve(matrix, rhs, operator)
        actual = solver.linear_solve(matrix, rhs, operator)
        torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-12)
        if iterations == 80:
            assert solver.last_linear_relative_residual < 1e-10
    graph = solver._conditional_linear_graph
    saved = actual.clone()
    zero = solver.linear_solve(matrix, torch.zeros_like(rhs), operator)
    assert solver.last_linear_iterations_device == 0
    assert solver.last_linear_relative_residual == 0
    assert torch.count_nonzero(zero) == 0
    assert solver._conditional_linear_graph is graph
    torch.testing.assert_close(actual, saved, atol=0, rtol=0)


@pytest.mark.parametrize("element_count", [1, 67])
def test_fused_matches_independent_sparse_nonsymmetric_solve(element_count):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    device, dtype = "cuda:0", torch.float64
    count = 4 * element_count
    nodes = torch.zeros((count, 3), device=device, dtype=dtype)
    cells = torch.arange(count, device=device).reshape(-1, 4)
    case = SimpleNamespace(
        nodes=nodes,
        cells=cells,
        fixed=torch.zeros_like(nodes, dtype=torch.bool),
        volume=nodes.new_ones(element_count),
        original_volume=None,
        basis=torch.eye(3, device=device, dtype=dtype)[None].repeat(element_count, 1, 1),
        parameters=nodes.new_ones((element_count, 12)),
    )
    values = np.arange(element_count * 144).reshape(element_count, 12, 12)
    matrix_cpu = np.eye(12)[None] * 3 + np.sin(values) / 30
    rhs_cpu = np.cos(np.arange(count * 3)).reshape(count, 3)
    expected = spsolve(sparse.block_diag(matrix_cpu, format="csr"), rhs_cpu.ravel())
    solver = Mechanics(
        case,
        linear_iterations=80,
        linear_solve_options=LinearSolveOptions("conditional", vector_backend="fused"),
    )
    actual = solver.linear_solve(
        torch.as_tensor(matrix_cpu, device=device), torch.as_tensor(rhs_cpu, device=device)
    )
    np.testing.assert_allclose(actual.cpu().numpy().ravel(), expected, rtol=1e-9, atol=1e-11)
    assert solver.last_linear_relative_residual < 1e-10
    invalid = torch.as_tensor(matrix_cpu, device=device).clone()
    invalid[0, 0, 0] = float("nan")
    solver.linear_solve(invalid, torch.as_tensor(rhs_cpu, device=device))
    assert not torch.isfinite(solver.last_linear_relative_residual)
