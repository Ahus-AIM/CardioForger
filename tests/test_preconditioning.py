from types import SimpleNamespace

import pytest
import torch

from cardioforger.mechanics.boundary_tangent import BoundaryTangent, SumBoundaryTangent
from cardioforger.solvers.linear_options import LinearSolveOptions
from cardioforger.solvers.preconditioning import (
    ReusableNodalBlocks,
    nodal_blocks,
    prepare_nodal_blocks,
)


def problem():
    torch.manual_seed(7)
    nodes = torch.zeros((5, 3), dtype=torch.float64)
    cells = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]])
    free = torch.ones_like(nodes, dtype=torch.bool)
    free[0, 0] = False
    random = torch.randn((2, 12, 12), dtype=nodes.dtype)
    matrix = random @ random.transpose(-1, -2) + torch.eye(12) * 4
    solver = SimpleNamespace(case=SimpleNamespace(nodes=nodes), indices=cells.flatten(), free=free)
    return solver, cells, matrix


def dense_matrix(cells, matrices, size):
    """Independent scalar assembly, including repeated node indices."""
    dense = matrices.new_zeros((size * 3, size * 3))
    for cell, matrix in zip(cells.tolist(), matrices, strict=True):
        dofs = [3 * node + component for node in cell for component in range(3)]
        for i, row in enumerate(dofs):
            for j, column in enumerate(dofs):
                dense[row, column] += matrix[i, j]
    return dense


def test_element_mode_preserves_original_point_blocks_exactly():
    solver, _, matrix = problem()
    local = matrix.reshape(-1, 4, 3, 4, 3)
    expected = matrix.new_zeros((5, 3, 3)).index_add_(
        0,
        solver.indices,
        local.diagonal(dim1=1, dim2=3).permute(0, 3, 1, 2).reshape(-1, 3, 3),
    )
    expected *= solver.free[:, :, None] * solver.free[:, None, :]
    expected += torch.diag_embed((~solver.free).to(matrix.dtype))
    torch.testing.assert_close(nodal_blocks(solver, matrix), expected, rtol=0, atol=0)
    torch.testing.assert_close(
        prepare_nodal_blocks(solver, matrix),
        torch.linalg.inv_ex(expected, check_errors=False).inverse,
        rtol=0,
        atol=0,
    )


def test_boundary_blocks_match_full_assembled_operator_with_repeated_nodes_and_masks():
    solver, cells, matrix = problem()
    indices = torch.tensor([[0, 1, 1], [1, 3, 4]])
    values = torch.randn((2, 9, 9), dtype=matrix.dtype) * 0.1
    term_fixed = torch.zeros_like(solver.free)
    term_fixed[3, 1] = True
    operator = BoundaryTangent(indices, values, term_fixed)
    dense = dense_matrix(cells, matrix, 5)
    boundary = dense_matrix(indices, values, 5)
    mask = (~term_fixed).flatten()
    dense += boundary * mask[:, None] * mask[None, :]
    mask = solver.free.flatten()
    dense = dense * mask[:, None] * mask[None, :] + torch.diag((~mask).to(matrix.dtype))
    expected = torch.stack([dense[3 * i : 3 * i + 3, 3 * i : 3 * i + 3] for i in range(5)])
    actual = nodal_blocks(solver, matrix, operator, mode="boundary_aware")
    torch.testing.assert_close(actual, expected, rtol=1e-14, atol=1e-14)
    inverse = prepare_nodal_blocks(solver, matrix, operator, mode="boundary_aware")
    torch.testing.assert_close(inverse @ expected, torch.eye(3).expand(5, 3, 3).double())


def test_boundary_sum_and_missing_operator():
    solver, _, matrix = problem()
    indices = torch.tensor([[1, 2, 4]])
    value = torch.eye(9, dtype=matrix.dtype)[None] * 0.3
    first = BoundaryTangent(indices, value, None)
    second = BoundaryTangent(indices, value * 2, None)
    summed = nodal_blocks(
        solver, matrix, SumBoundaryTangent((first, second)), mode="boundary_aware"
    )
    combined = nodal_blocks(
        solver, matrix, BoundaryTangent(indices, value * 3, None), mode="boundary_aware"
    )
    torch.testing.assert_close(summed, combined)
    torch.testing.assert_close(
        nodal_blocks(solver, matrix, mode="boundary_aware"), nodal_blocks(solver, matrix)
    )


def test_unsupported_boundary_is_explicit():
    solver, _, matrix = problem()
    with pytest.raises(TypeError, match="explicit boundary"):
        prepare_nodal_blocks(solver, matrix, lambda x: x, mode="boundary_aware")
    with pytest.raises(ValueError, match="Preconditioner mode"):
        prepare_nodal_blocks(solver, matrix, mode="unknown")


def test_bounded_reuse_refreshes_stable_storage_and_clear_forces_rebuild():
    solver, _, matrix = problem()
    solver.linear_solve_options = LinearSolveOptions(preconditioner_reuse=2)
    cache = ReusableNodalBlocks()
    first = cache.prepare(solver, matrix)
    saved = first.clone()
    second = cache.prepare(solver, matrix * 2)
    assert first.data_ptr() == second.data_ptr()
    torch.testing.assert_close(second, saved, rtol=0, atol=0)
    third = cache.prepare(solver, matrix * 2)
    assert first.data_ptr() == third.data_ptr()
    torch.testing.assert_close(third, prepare_nodal_blocks(solver, matrix * 2))
    assert cache.rebuilds == 2
    cache.clear()
    fourth = cache.prepare(solver, matrix * 3)
    torch.testing.assert_close(fourth, prepare_nodal_blocks(solver, matrix * 3))
    assert cache.rebuilds == 3
