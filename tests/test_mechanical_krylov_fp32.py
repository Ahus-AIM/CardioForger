"""FP32 inner BiCGSTAB of the AMG-preconditioned solve against the FP64 Krylov reference."""

from dataclasses import replace

import pytest
import torch
from test_aggregation_amg import cube_case, elasticity_system
from test_mechanical_execution import AMG, _boundary

from cardioforger.mechanics import mechanical_krylov_fp32
from cardioforger.mechanics.fem import Mechanics
from cardioforger.mechanics.mechanical_krylov_fp32 import Float32KrylovLinearSolve
from cardioforger.mechanics.mechanical_reductions import BlockedReductionLinearSolve
from cardioforger.solvers.linear_reporting import report_work, snapshot_work


@pytest.fixture
def cuda():
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")


def _system(case, with_boundary):
    matrix = elasticity_system(case)
    rhs = torch.cos(torch.arange(case.nodes.numel(), device="cuda:0", dtype=torch.float64))
    rhs = rhs.reshape_as(case.nodes) * ~case.fixed
    return matrix, rhs, (_boundary(case) if with_boundary else None)


def _fp64_solve(monkeypatch, case, matrix, rhs, operator, tolerance, iterations=400):
    """Reference: the same AMG-preconditioned BiCGSTAB with FP64 operator and vectors."""
    with monkeypatch.context() as patch:
        patch.setattr(
            mechanical_krylov_fp32, "Float32KrylovLinearSolve", BlockedReductionLinearSolve
        )
        solver = Mechanics(case, linear_iterations=iterations, linear_solve_options=AMG)
        solution = solver.linear_solve(
            matrix, rhs, operator, relative_tolerance=rhs.new_tensor(tolerance)
        )
        assert type(solver._conditional_linear_graph) is BlockedReductionLinearSolve
    return solver, solution


def _true_relative(solver, matrix, rhs, operator, solution):
    solver._element_operator()
    solver._assembled_element_operator.prepare(matrix)
    solver._active_assembled_operator = solver._assembled_element_operator
    try:
        value = solver.apply(matrix, solution)
    finally:
        solver._active_assembled_operator = None
    if operator is not None:
        value = value + operator(solution)
    return float((value - rhs).norm() / rhs.norm())


def test_amg_inexact_newton_selects_the_fp32_krylov_solve():
    assert AMG.krylov_precision == "float32"
    assert replace(AMG, inexact_newton=False).krylov_precision == "float64"
    assert replace(AMG, preconditioner="element").krylov_precision == "float64"


@pytest.mark.parametrize("with_boundary", [False, True])
@pytest.mark.parametrize("tolerance", [1e-3, 1e-5])
def test_fp32_krylov_meets_the_fp64_tolerance(cuda, monkeypatch, with_boundary, tolerance):
    case = cube_case()
    matrix, rhs, operator = _system(case, with_boundary)
    _, exact = _fp64_solve(monkeypatch, case, matrix, rhs, operator, 1e-10)
    solver = Mechanics(case, linear_iterations=400, linear_solve_options=AMG)
    limit = rhs.new_tensor(tolerance)
    actual = solver.linear_solve(matrix, rhs, operator, relative_tolerance=limit)
    graph = solver._conditional_linear_graph
    assert type(graph) is Float32KrylovLinearSolve
    assert not solver._amg.levels[0].coarsest
    assert int(solver.linear_guard_fallbacks_total) == 0
    reported = float(solver.last_linear_relative_residual)
    assert reported <= tolerance
    # The reported residual is the independent FP64 true residual.
    assert _true_relative(solver, matrix, rhs, operator, actual) == pytest.approx(
        reported, rel=1e-6
    )
    assert torch.all(actual[case.fixed] == 0)
    # Error of an inexact solve: bounded by the residual tolerance times a modest factor.
    assert (actual - exact).norm() / exact.norm() < 30 * tolerance
    fp64, _ = _fp64_solve(monkeypatch, case, matrix, rhs, operator, tolerance)
    iterations = int(solver.last_linear_iterations_device)
    assert iterations <= int(fp64.last_linear_iterations_device) + 2 + iterations // 5
    # Graph reuse with new values and a zero right-hand side.
    solver.linear_solve(matrix * 1.5, rhs, operator, relative_tolerance=limit)
    assert solver._conditional_linear_graph is graph
    assert float(solver.last_linear_relative_residual) <= tolerance
    zero = solver.linear_solve(matrix, torch.zeros_like(rhs), operator, relative_tolerance=limit)
    assert torch.count_nonzero(zero) == 0
    assert int(solver.linear_guard_fallbacks_total) == 0


def test_fp32_krylov_with_a_single_level_hierarchy(cuda, monkeypatch):
    case = cube_case(3)
    matrix, rhs, operator = _system(case, True)
    solver = Mechanics(case, linear_iterations=400, linear_solve_options=AMG)
    actual = solver.linear_solve(matrix, rhs, operator, relative_tolerance=rhs.new_tensor(1e-5))
    assert type(solver._conditional_linear_graph) is Float32KrylovLinearSolve
    assert solver._amg.levels[0].coarsest
    assert int(solver.linear_guard_fallbacks_total) == 0
    assert float(solver.last_linear_relative_residual) <= 1e-5
    _, exact = _fp64_solve(monkeypatch, case, matrix, rhs, operator, 1e-10)
    # Free DOFs only: the single-level dense inverse (both Krylov precisions) is not
    # masked by the fixed DOFs, which the masked operator ignores.
    free = ~case.fixed
    assert (actual - exact)[free].norm() / exact[free].norm() < 30 * 1e-5


class _LooseLoop(Float32KrylovLinearSolve):
    """The FP32 loop stops at 5x the tolerance, so the FP64 guard rejects the first candidate."""

    def _initialize(self, *, set_condition=True):
        super()._initialize(set_condition=False)
        self.threshold32.mul_(25.0)
        if set_condition:
            self._condition(increment=False)


@pytest.mark.parametrize("with_boundary", [False, True])
def test_refinement_recovers_a_candidate_that_misses_the_fp64_guard(
    cuda, monkeypatch, with_boundary
):
    case = cube_case()
    matrix, rhs, operator = _system(case, with_boundary)
    monkeypatch.setattr(mechanical_krylov_fp32, "Float32KrylovLinearSolve", _LooseLoop)
    solver = Mechanics(case, linear_iterations=400, linear_solve_options=AMG)
    before = snapshot_work(solver)
    limit = rhs.new_tensor(1e-4)
    actual = solver.linear_solve(matrix, rhs, operator, relative_tolerance=limit)
    assert type(solver._conditional_linear_graph) is _LooseLoop
    assert int(solver.linear_refinements_total) == 1
    assert int(solver.linear_guard_fallbacks_total) == 0
    work = report_work(solver, before)
    assert work["true_residual_refinements"] == 1
    assert work["true_residual_guard_fallbacks"] == 0
    reported = float(solver.last_linear_relative_residual)
    assert reported <= 1e-4
    assert _true_relative(solver, matrix, rhs, operator, actual) == pytest.approx(
        reported, rel=1e-6
    )
    # A second solve starts unrefined: the flag is per solve.
    solver.linear_solve(matrix, rhs, operator, relative_tolerance=limit)
    assert int(solver.linear_refinements_total) == 2
    # Within the shared iteration budget: an exhausted budget leaves the eager fallback.
    tiny = Mechanics(case, linear_iterations=3, linear_solve_options=AMG)
    tiny.linear_solve(matrix, rhs, operator, relative_tolerance=rhs.new_tensor(1e-8))
    assert int(tiny.linear_refinements_total) == 1
    assert int(tiny.linear_guard_fallbacks_total) == 1


def test_fp32_krylov_requires_the_inexact_newton_guard(cuda):
    case = cube_case(3)
    solver = Mechanics(
        case, linear_solve_options=replace(AMG, inexact_newton=False), linear_iterations=40
    )
    rhs = torch.ones_like(case.nodes)
    with pytest.raises(RuntimeError, match="inexact-Newton"):
        Float32KrylovLinearSolve.signature(solver, elasticity_system(case), rhs, None)
