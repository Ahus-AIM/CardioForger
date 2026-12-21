"""Dense-oracle and captured-solver checks for mixed sparse/low-rank boundaries."""

from types import SimpleNamespace

import pytest
import torch

from cardioforger.mechanics.assembled_boundary import AssembledBoundaryOperator
from cardioforger.mechanics.boundary_tangent import BoundaryTangent, SumBoundaryTangent
from cardioforger.mechanics.fem import Mechanics
from cardioforger.mechanics.low_rank_boundary import LowRankBoundaryTangent
from cardioforger.solvers.linear_graph import (
    _boundary_clone,
    _boundary_key,
    _boundary_tensors,
)
from cardioforger.solvers.linear_options import LinearSolveOptions
from cardioforger.solvers.preconditioning import _boundary_blocks


@pytest.fixture(params=("cpu", "cuda:0"))
def device(request):
    if request.param.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    return torch.device(request.param)


@pytest.mark.parametrize("rank", (0, 1, 4))
def test_low_rank_action_blocks_clone_and_mask_against_dense(device, rank):
    values = torch.arange(5 * 3 * rank, dtype=torch.float64, device=device)
    factor = (values.cos() / 7).reshape(5, 3, rank).contiguous()
    factor[1, 2] = 0  # The physical owner applies fixed-component masking.
    low = LowRankBoundaryTangent(factor)
    vector = torch.arange(15, dtype=torch.float64, device=device).sin().reshape(5, 3)
    flat = factor.reshape(15, rank)
    dense = flat @ flat.T
    torch.testing.assert_close(
        low(vector).flatten(), dense @ vector.flatten(), atol=1e-15, rtol=1e-14
    )
    blocks = torch.stack([dense[3 * i : 3 * i + 3, 3 * i : 3 * i + 3] for i in range(5)])
    torch.testing.assert_close(low.nodal_blocks(), blocks, atol=1e-15, rtol=1e-14)
    torch.testing.assert_close(_boundary_blocks(low, vector), blocks)
    clone = _boundary_clone(low)
    assert _boundary_key(clone) == _boundary_key(low)
    assert clone.factor.data_ptr() != factor.data_ptr() or not factor.numel()
    assert _boundary_tensors(low)[0] is factor
    factor.mul_(2)
    torch.testing.assert_close(
        clone(vector).flatten(), dense @ vector.flatten(), atol=1e-15, rtol=1e-14
    )
    torch.testing.assert_close(
        low(vector).flatten(), 4 * dense @ vector.flatten(), atol=1e-15, rtol=1e-14
    )


def test_low_rank_rejects_invalid_factor_or_vector():
    with pytest.raises(ValueError, match="float64"):
        LowRankBoundaryTangent(torch.zeros(4, 3, 2))
    with pytest.raises(ValueError, match="contiguous"):
        LowRankBoundaryTangent(torch.zeros(4, 2, 3, dtype=torch.float64).transpose(1, 2))
    low = LowRankBoundaryTangent(torch.zeros(4, 3, 2, dtype=torch.float64))
    with pytest.raises(ValueError, match="matching"):
        low(torch.zeros(3, 3, dtype=torch.float64))


def _problem(device):
    nodes = torch.zeros((6, 3), dtype=torch.float64, device=device)
    cells = torch.tensor([[0, 1, 2, 3], [1, 2, 4, 5]], device=device)
    fixed = torch.zeros_like(nodes, dtype=torch.bool)
    fixed[0, 1] = True
    case = SimpleNamespace(
        nodes=nodes,
        cells=cells,
        fixed=fixed,
        volume=nodes.new_ones(2),
        original_volume=None,
        basis=torch.eye(3, device=device, dtype=nodes.dtype)[None].repeat(2, 1, 1),
        parameters=nodes.new_ones((2, 12)),
    )
    entries = torch.arange(288, dtype=nodes.dtype, device=device).reshape(2, 12, 12)
    matrix = 3 * torch.eye(12, device=device, dtype=nodes.dtype)[None] + entries.sin() / 50
    rhs = torch.arange(18, dtype=nodes.dtype, device=device).cos().reshape_as(nodes) * ~fixed
    local_ids = torch.tensor([[0, 1, 2], [2, 4, 5]], device=device)
    values = torch.arange(162, dtype=nodes.dtype, device=device).sin().reshape(2, 9, 9) / 100
    local = BoundaryTangent(local_ids, values, fixed.clone())
    factor = torch.arange(72, dtype=nodes.dtype, device=device).cos().reshape(6, 3, 4) / 7
    factor = (factor * (~fixed)[..., None]).contiguous()
    low = LowRankBoundaryTangent(factor)
    return case, matrix, rhs, local, low


def _dense(case, matrix, local, low):
    # Scalar CPU assembly is intentionally independent of every CUDA/operator path.
    dense = torch.zeros((18, 18), dtype=torch.float64)
    for ids, values in zip(case.cells.cpu(), matrix.cpu(), strict=True):
        dofs = (ids[:, None] * 3 + torch.arange(3)).flatten()
        for row, r in enumerate(dofs):
            for col, c in enumerate(dofs):
                dense[r, c] += values[row, col]
    for ids, values in zip(local.indices.cpu(), local.matrix.cpu(), strict=True):
        dofs = (ids[:, None] * 3 + torch.arange(3)).flatten()
        free = ~local.fixed.cpu().flatten()[dofs]
        for row, r in enumerate(dofs):
            for col, c in enumerate(dofs):
                dense[r, c] += values[row, col] * free[row] * free[col]
    flat = low.factor.cpu().reshape(18, -1)
    dense += flat @ flat.T
    free = ~case.fixed.cpu().flatten()
    return dense * free[:, None] * free[None, :] + torch.diag((~free).double())


def test_mixed_sparse_prepare_preserves_local_blocks_and_low_rank_identity():
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    case, _, vector, local, low = _problem("cuda:0")
    prepared = AssembledBoundaryOperator(len(case.nodes), device=case.nodes.device)
    mixed = SumBoundaryTangent((local, SumBoundaryTangent((low,))))
    actual = prepared.prepare(mixed)
    assert isinstance(actual, SumBoundaryTangent)
    assert actual.terms[0] is prepared.operator
    assert actual.terms[1] is low
    torch.testing.assert_close(actual(vector), mixed(vector), atol=1e-15, rtol=1e-13)
    torch.testing.assert_close(prepared.operator.blocks, _boundary_blocks(local, vector))
    torch.testing.assert_close(_boundary_blocks(actual, vector), _boundary_blocks(mixed, vector))
    low.factor.mul_(1.5)
    local.matrix.mul_(0.7)
    updated = prepared.prepare(mixed)
    assert prepared.topology_rebuilds == 1
    assert updated.terms[0] is actual.terms[0]
    torch.testing.assert_close(updated(vector), mixed(vector), atol=1e-15, rtol=1e-13)
    assert prepared.prepare(low) is low
    torch.testing.assert_close(prepared.prepare(None)(vector), torch.zeros_like(vector))


@pytest.mark.parametrize("termination", ("fixed", "conditional"))
def test_mixed_assembled_graph_refresh_matches_dense_and_fixed_solution(termination):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    case, matrix, rhs, local, low = _problem("cuda:0")
    operator = SumBoundaryTangent((local, low))
    solver = Mechanics(
        case,
        linear_iterations=35,
        use_cuda_graph=True,
        linear_solve_options=LinearSolveOptions(
            termination=termination,
            preconditioner="boundary_aware",
            operator_backend="assembled_full",
        ),
    )
    first = solver.linear_solve(matrix, rhs, operator)
    saved = first.clone()
    graph = solver._linear_graph if termination == "fixed" else solver._conditional_linear_graph
    expected = torch.linalg.solve(_dense(case, matrix, local, low), rhs.cpu().flatten()).reshape(
        6, 3
    )
    torch.testing.assert_close(first.cpu(), expected, atol=1e-11, rtol=1e-10)
    low.factor = (low.factor.roll(1, dims=2) * 2.5).contiguous()
    local.matrix = (local.matrix.transpose(1, 2) * 0.6).contiguous()
    changed_rhs = (rhs.roll(1, 0) + 0.3) * ~case.fixed
    second = solver.linear_solve(matrix * 1.3, changed_rhs, operator)
    expected = torch.linalg.solve(
        _dense(case, matrix * 1.3, local, low), changed_rhs.cpu().flatten()
    ).reshape(6, 3)
    torch.testing.assert_close(second.cpu(), expected, atol=1e-11, rtol=1e-10)
    assert (
        solver._linear_graph if termination == "fixed" else solver._conditional_linear_graph
    ) is graph
    torch.testing.assert_close(first, saved, atol=0, rtol=0)
    assert solver.last_linear_relative_residual < 1e-9
    # The unchanged fixed eager path must produce the same physical solution.
    eager = Mechanics(case, linear_iterations=35)
    torch.testing.assert_close(
        eager.linear_solve(matrix * 1.3, changed_rhs, operator), second, atol=1e-11, rtol=1e-10
    )
    low.factor = low.factor[:, :, :2].contiguous()
    solver.linear_solve(matrix, rhs, operator)
    assert (
        solver._linear_graph if termination == "fixed" else solver._conditional_linear_graph
    ) is not graph


def test_mixed_conditional_replay_has_no_host_transfers(tmp_path):
    import json

    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    case, matrix, rhs, local, low = _problem("cuda:0")
    operator = SumBoundaryTangent((local, low))
    solver = Mechanics(
        case,
        linear_iterations=35,
        use_cuda_graph=True,
        linear_solve_options=LinearSolveOptions(
            termination="conditional",
            preconditioner="boundary_aware",
            operator_backend="assembled_full",
        ),
    )
    solver.linear_solve(matrix, rhs, operator)
    solver.linear_solve(matrix, rhs, operator)
    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=(torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA)
    ) as prof:
        # Includes numerical refresh, boundary-aware blocks and conditional replay.
        low.factor.mul_(1.01)
        actual = solver.linear_solve(matrix, rhs, operator)
    trace = tmp_path / "mixed-low-rank-replay.json"
    prof.export_chrome_trace(str(trace))
    names = [
        event.get("name", "").lower() for event in json.loads(trace.read_text())["traceEvents"]
    ]
    forbidden = (
        "htod",
        "dtoh",
        "host -> device",
        "device -> host",
        "_local_scalar_dense",
        "nonzero",
    )
    assert not [name for name in names if any(pattern in name for pattern in forbidden)]
    expected = torch.linalg.solve(_dense(case, matrix, local, low), rhs.cpu().flatten()).reshape(
        6, 3
    )
    torch.testing.assert_close(actual.cpu(), expected, atol=1e-11, rtol=1e-10)
