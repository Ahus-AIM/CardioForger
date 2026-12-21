"""Spatial principal-block preparation, finite fallback and true-operator solves."""

import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scipy.sparse import csr_matrix

from cardioforger.mechanics.fem import Mechanics
from cardioforger.mechanics.newmark_options import NewmarkOptions
from cardioforger.solvers.linear_options import LinearSolveOptions
from cardioforger.solvers.spatial_preconditioning import (
    SpatialPatchInverse,
    connected_patches,
)


def options(**changes):
    return LinearSolveOptions(
        **dict(
            termination="conditional",
            operator_backend="assembled_full",
            preconditioner="spatial8",
            **changes,
        )
    )


def test_connected_partition_is_complete_deterministic_and_includes_isolated_nodes():
    cells = np.array([[0, 1, 2, 3], [3, 4, 5, 6], [6, 7, 8, 9]])
    nodes = np.column_stack((np.arange(12), np.zeros((12, 2))))
    first = connected_patches(cells, nodes)
    assert first == connected_patches(cells[::-1], nodes)
    assert sorted(node for group in first for node in group) == list(range(len(nodes)))
    assert all(1 <= len(group) <= 8 for group in first)
    adjacency = {i: {i} for i in range(len(nodes))}
    for tet in cells:
        for i in tet:
            adjacency[i].update(tet)
    for group in first:
        visited = {group[0]}
        while True:
            expanded = visited | {j for i in visited for j in adjacency[i] if j in group}
            if expanded == visited:
                break
            visited = expanded
        assert visited == set(group)
    assert [10] in first and [11] in first


@pytest.mark.parametrize(
    "changes",
    [
        {"termination": "fixed"},
        {"operator_backend": "assembled"},
        {"preconditioner_reuse": 2},
        {"inexact_newton": True},
        {"recycle_directions": 1},
    ],
)
def test_spatial_options_reject_unvalidated_combinations(changes):
    values = dict(
        termination="conditional", operator_backend="assembled_full", preconditioner="spatial8"
    )
    values.update(changes)
    with pytest.raises(ValueError, match="spatial8"):
        LinearSolveOptions(**values)
    assert LinearSolveOptions().preconditioner == "element"


def test_configuration_rejects_cpu_before_entering_a_solve():
    solver = Mechanics.__new__(Mechanics)
    solver.newmark_options = NewmarkOptions()
    solver.case = SimpleNamespace(nodes=torch.zeros(4, 3))
    solver.free = torch.ones(4, 3, dtype=torch.bool)
    solver.linear_solve_options = LinearSolveOptions()
    with pytest.raises(ValueError, match="requires CUDA"):
        solver.linear_solve_options = options()
    assert solver.linear_solve_options == LinearSolveOptions()


@pytest.fixture
def gpu():
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    return os.environ.get("CARDIOFORGER_TEST_DEVICE", "cuda:0")


def sparse_operator(dense, device):
    matrix = csr_matrix(np.asarray(dense, dtype=np.float64))
    return SimpleNamespace(
        offsets=torch.as_tensor(matrix.indptr, dtype=torch.int32, device=device),
        columns=torch.as_tensor(matrix.indices, dtype=torch.int32, device=device),
        values=torch.as_tensor(matrix.data, device=device),
    )


def independent_patches(dense, groups, free):
    width = 3 * max(map(len, groups))
    mask = free.cpu().numpy().reshape(-1)
    complete = dense * mask[:, None] * mask[None, :] + np.diag(~mask)
    result = np.broadcast_to(np.eye(width), (len(groups), width, width)).copy()
    for i, group in enumerate(groups):
        ids = (np.asarray(group)[:, None] * 3 + np.arange(3)).ravel()
        result[i, : len(ids), : len(ids)] = complete[np.ix_(ids, ids)]
    return torch.from_numpy(result).to(free.device)


def test_current_full_csr_blocks_constraints_padding_and_captured_refresh(gpu):
    rng = np.random.default_rng(122)
    dense = rng.normal(size=(9, 9)) * 0.1 + np.eye(9) * 4
    boundary = rng.normal(size=(9, 9)) * 0.05
    free = torch.ones((3, 3), dtype=torch.bool, device=gpu)
    free[0, 1] = False
    groups = [[0, 1], [2]]
    pc = SpatialPatchInverse(groups, free)
    bulk, extra = sparse_operator(dense, gpu), sparse_operator(boundary, gpu)
    nodal = torch.eye(3, dtype=torch.float64, device=gpu).repeat(3, 1, 1)
    vector = torch.arange(9, dtype=torch.float64, device=gpu).reshape(3, 3)
    pc.prepare(bulk, extra, nodal)
    expected = independent_patches(dense + boundary, groups, free)
    torch.testing.assert_close(pc.matrix, expected, rtol=1e-15, atol=1e-15)
    assert pc.invalid_count.item() == 0
    stream = torch.cuda.Stream(device=gpu)
    stream.wait_stream(torch.cuda.current_stream(gpu))
    with torch.cuda.stream(stream):
        pc.prepare(bulk, extra, nodal)
        pc.apply(vector)
    torch.cuda.current_stream(gpu).wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        pc.prepare(bulk, extra, nodal)
        captured = pc.apply(vector)
    bulk.values.mul_(1.7)
    extra.values.mul_(-0.3)
    graph.replay()
    expected = independent_patches(dense * 1.7 - boundary * 0.3, groups, free)
    torch.testing.assert_close(pc.matrix, expected, rtol=1e-15, atol=1e-15)
    inverse = torch.linalg.inv(expected)
    dofs = pc.dofs.long()
    padded = vector.flatten()[dofs.clamp_min(0)]
    padded = padded.masked_fill((dofs < 0) | ~free.flatten()[dofs.clamp_min(0)], 0)
    applied = (inverse @ padded[..., None])[..., 0]
    expected_vector = applied[pc.patch.long(), pc.local.long()].reshape_as(vector) * free
    torch.testing.assert_close(captured, expected_vector, rtol=1e-13, atol=1e-13)
    assert captured[0, 1] == 0


def test_singular_patch_and_nonfinite_nodal_fallback_are_finite_on_device(gpu):
    free = torch.ones((3, 3), dtype=torch.bool, device=gpu)
    pc = SpatialPatchInverse([[0, 1], [2]], free)
    dense = np.zeros((9, 9))
    dense[6:, 6:] = np.eye(3) * 4
    nodal = torch.eye(3, dtype=torch.float64, device=gpu).repeat(3, 1, 1) * 2
    nodal[0, 0, 0] = float("nan")
    nodal[1] = torch.tensor(
        [[2, 0.5, 0], [0.2, 3, 0], [0, 0.1, 4]], device=gpu, dtype=torch.float64
    )
    nodal = nodal.transpose(1, 2).contiguous().transpose(1, 2)
    assert not nodal.is_contiguous()
    pc.prepare(sparse_operator(dense, gpu), None, nodal)
    assert pc.invalid_count.item() == 1
    assert pc.invalid.tolist() == [1, 0]
    assert torch.isfinite(pc.inverse).all()
    vector = torch.ones((3, 3), dtype=torch.float64, device=gpu)
    expected = vector.clone()
    expected[1] = torch.tensor([2.5, 3.2, 4.1], device=gpu, dtype=torch.float64)
    expected[2] = 0.25
    torch.testing.assert_close(pc.apply(vector), expected, rtol=0, atol=0)
    pc.clear()
    with pytest.raises(RuntimeError, match="Refresh"):
        pc.apply(vector)


@pytest.mark.parametrize("material", ("energy", "usyk"))
def test_nonorthogonal_current_material_and_boundary_principal_blocks(gpu, material):
    from test_force_only_elements import tiny_problem

    from cardioforger.mechanics.assembled_boundary import AssembledBoundaryOperator
    from cardioforger.mechanics.assembled_operator import AssembledElementOperator
    from cardioforger.mechanics.boundary_tangent import BoundaryTangent

    case, position = tiny_problem(material, "sheared", "distorted", gpu)
    solver = Mechanics(case)
    bulk = AssembledElementOperator(case.cells.cpu().numpy(), 4, device=gpu)
    boundary = AssembledBoundaryOperator(4, device=gpu)
    groups = [[0, 1, 2], [3]]
    pc = SpatialPatchInverse(groups, solver.free)
    nodal = torch.eye(3, dtype=torch.float64, device=gpu).repeat(4, 1, 1)
    for target in (1, 3):
        position = position * 0.97
        _, tangent, _ = solver.elements(position, (solver.tension + 5000, solver.tension + 7000))
        tangent = tangent + torch.eye(12, dtype=torch.float64, device=gpu)[None] * 100
        bulk.prepare(tangent)
        local = torch.arange(36, dtype=torch.float64, device=gpu).reshape(1, 6, 6) * 0.1
        term = BoundaryTangent(torch.tensor([[0, target]], device=gpu), local, case.fixed)
        assembled = boundary.prepare(term)
        pc.prepare(bulk, assembled, nodal)
        dense = tangent[0].cpu().numpy().copy()
        dofs = np.r_[np.arange(3), np.arange(target * 3, target * 3 + 3)]
        dense[np.ix_(dofs, dofs)] += local[0].cpu().numpy()
        expected = independent_patches(dense, groups, solver.free)
        torch.testing.assert_close(pc.matrix, expected, rtol=2e-14, atol=1e-8)


def test_mechanical_solver_uses_full_operator_after_topology_refresh_and_reset(gpu):
    from test_linear_graph import problem as fixture

    # Use the existing independent nonsymmetric full-operator fixture.
    case, matrix, rhs, operator = fixture.__wrapped__()
    assert case.nodes.device == torch.device(gpu)
    solver = Mechanics(case, linear_iterations=80, linear_solve_options=options())
    pc = solver._spatial_preconditioner
    for factor in (1.0, 1.7):
        for term in operator.terms:
            term.indices = term.indices.flip(1).contiguous()
            term.matrix = term.matrix.transpose(-1, -2).contiguous() * 1.2
        solution = solver.linear_solve(matrix * factor, rhs, operator)
        residual = rhs - solver.apply(matrix * factor, solution) - operator(solution)
        assert residual.norm() / rhs.norm() < 1e-10
        assert solver.last_linear_relative_residual < 1e-10
        assert solver._spatial_preconditioner is pc
        solver.reset_linear_accelerators()
    zero = solver.linear_solve(matrix, torch.zeros_like(rhs), operator)
    assert solver.last_linear_iterations_device.item() == 0
    torch.testing.assert_close(zero, torch.zeros_like(rhs), rtol=0, atol=0)
