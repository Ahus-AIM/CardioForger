"""Mechanical execution paths against their references: same equations, other kernels."""

import numpy as np
import pytest
import torch
from test_aggregation_amg import cube_case, elasticity_system

from cardioforger.mechanics import mechanical_krylov_fp32, mechanical_reductions
from cardioforger.mechanics.assembled_boundary import AssembledBoundaryOperator
from cardioforger.mechanics.assembled_operator import (
    csr_topology,
    node_block_columns,
)
from cardioforger.mechanics.boundary_tangent import (
    BoundaryTangent,
    SumBoundaryTangent,
    _device_kernels,
)
from cardioforger.mechanics.fem import Mechanics
from cardioforger.mechanics.low_rank_boundary import LowRankBoundaryTangent
from cardioforger.mechanics.mechanical_reductions import FusedReductionLinearSolve
from cardioforger.solvers.linear_options import LinearSolveOptions

AMG = LinearSolveOptions(
    "conditional",
    operator_backend="assembled_full",
    vector_backend="fused_reduce",
    preconditioner="amg",
    inexact_newton=True,
)


@pytest.fixture
def cuda():
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")


def _boundary(case, seed=0):
    """Random follower-like local tangents (triangles and contact-like node sextets)."""
    generator = np.random.default_rng(seed)
    nodes = len(case.nodes)
    kernels = _device_kernels(case.nodes.device)
    terms = []
    for width, count in ((3, 40), (6, 30)):
        indices = np.stack([generator.choice(nodes, width, replace=False) for _ in range(count)])
        values = generator.standard_normal((count, 3 * width, 3 * width))
        terms.append(
            BoundaryTangent(
                torch.as_tensor(indices, device=case.nodes.device),
                torch.as_tensor(values, device=case.nodes.device),
                case.fixed.clone(),
                kernels,
            )
        )
    factor = torch.as_tensor(generator.standard_normal((nodes, 3, 5)), device=case.nodes.device)
    factor[: nodes // 2] = 0
    factor = (factor * ~case.fixed[:, :, None]).contiguous()
    return SumBoundaryTangent((*terms, LowRankBoundaryTangent(factor)))


def _scalar_pair_csr(terms, vertices):
    """Reference topology: unique scalar (row, column) pairs of every local entry."""
    rows = 3 * vertices
    keys, values = [], []
    for term in terms:
        indices = term.indices.cpu().numpy()
        free = ~term.fixed.cpu().numpy().reshape(-1)
        dofs = (3 * indices[:, :, None] + np.arange(3)).reshape(len(indices), -1)
        keys.append((dofs[:, :, None] * rows + dofs[:, None, :]).reshape(-1))
        keep = free[dofs][:, :, None] & free[dofs][:, None, :]
        values.append((term.matrix.cpu().numpy() * keep).reshape(-1))
    unique, inverse = np.unique(np.concatenate(keys), return_inverse=True)
    summed = np.zeros(len(unique))
    np.add.at(summed, inverse, np.concatenate(values))
    offsets = np.r_[0, np.cumsum(np.bincount(unique // rows, minlength=rows))]
    return offsets, unique % rows, summed


def test_node_block_columns_match_the_scalar_pattern():
    cells = np.array([[0, 1, 2, 3], [1, 2, 3, 4], [2, 3, 4, 5]])
    offsets, columns, _ = csr_topology(cells, 6)
    node_offsets, neighbours = node_block_columns(offsets, columns, 3)
    for node in range(6):
        blocks = neighbours[node_offsets[node] : node_offsets[node + 1]]
        for a in range(3):
            row = columns[offsets[3 * node + a] : offsets[3 * node + a + 1]]
            np.testing.assert_array_equal(row, (3 * blocks[:, None] + np.arange(3)).ravel())
    broken = columns.copy()
    broken[[0, 1]] = broken[[1, 0]]
    with pytest.raises(ValueError, match="dense node blocks"):
        node_block_columns(offsets, broken, 3)


def test_node_pair_topology_builds_the_scalar_pair_boundary_csr(cuda):
    case = cube_case(4)
    operator = _boundary(case)
    builder = AssembledBoundaryOperator(len(case.nodes), device="cuda:0")
    csr = builder.prepare(operator).terms[0]
    offsets, columns, values = _scalar_pair_csr(operator.terms[:2], len(case.nodes))
    nnz = int(csr.offsets[-1])
    np.testing.assert_array_equal(csr.offsets.cpu().numpy(), offsets)
    np.testing.assert_array_equal(csr.columns[:nnz].cpu().numpy(), columns)
    # One neighbor node per dense 3x3 block: the first column of each block in row 3i.
    first = np.flatnonzero(np.repeat(np.arange(len(offsets) - 1), np.diff(offsets)) % 3 == 0)
    np.testing.assert_array_equal(
        csr.node_columns[: nnz // 9].cpu().numpy(), columns[first][::3] // 3
    )
    np.testing.assert_allclose(csr.values[:nnz].cpu().numpy(), values, rtol=1e-13, atol=1e-12)
    vector = torch.randn(case.nodes.shape, dtype=torch.float64, device="cuda:0")
    local = SumBoundaryTangent(operator.terms[:2])
    torch.testing.assert_close(csr(vector), local(vector), rtol=1e-12, atol=1e-9)


class _NodalPassAMGSolve(FusedReductionLinearSolve):
    """Reference: the fused-reduction iteration with the AMG cycle after a nodal pass.

    The nodal blocks are the identity under the AMG preconditioner. Operator, vectors,
    dot products and scalars use the scalar-CSR kernels of the nodal-preconditioner solve.
    """

    @staticmethod
    def signature(solver, matrix, rhs, operator):
        key = FusedReductionLinearSolve.signature(solver, matrix, rhs, operator)
        return (*key, id(solver._amg))

    def __init__(self, solver, matrix, rhs, operator):
        self.amg = solver._amg
        super().__init__(solver, matrix, rhs, operator)

    def _iteration(self, *, set_condition=True):
        self._launch(
            "direction_precondition",
            self.node_blocks,
            np.int32(self.nodes),
            self.residual,
            self.product,
            self.inverse_blocks,
            self.rho,
            self.rho_previous,
            self.alpha,
            self.omega,
            self.direction,
            self.preconditioned,
        )
        self.amg.apply(self.preconditioned, self.preconditioned)
        self._project(self.preconditioned)
        self._apply(self.preconditioned, self.product, 0, self.shadow, self.alpha)
        self._launch(
            "intermediate_precondition",
            self.node_blocks,
            np.int32(self.nodes),
            self.residual,
            self.product,
            self.inverse_blocks,
            self.alpha,
            self.intermediate,
            self.second,
            self.partials,
            self.counter,
            self.ss,
        )
        self.amg.apply(self.second, self.second)
        self._project(self.second)
        self._apply(self.second, self.second_product, 1, self.intermediate, self.omega)
        self._update_solution_residual(set_condition)


@pytest.mark.parametrize("with_boundary", [False, True])
def test_blocked_solve_matches_the_fused_reduction_iteration(cuda, monkeypatch, with_boundary):
    case = cube_case()
    matrix = elasticity_system(case)
    rhs = torch.cos(torch.arange(case.nodes.numel(), device="cuda:0", dtype=torch.float64))
    rhs = rhs.reshape_as(case.nodes) * ~case.fixed
    operator = _boundary(case) if with_boundary else None
    tolerance = rhs.new_tensor(1e-8)
    # The FP64 Krylov solve (production for exact-tolerance solves; the FP32 Krylov
    # reference in test_mechanical_krylov_fp32.py).
    monkeypatch.setattr(
        mechanical_krylov_fp32,
        "Float32KrylovLinearSolve",
        mechanical_reductions.BlockedReductionLinearSolve,
    )
    solver = Mechanics(case, linear_iterations=400, linear_solve_options=AMG)
    actual = solver.linear_solve(matrix, rhs, operator, relative_tolerance=tolerance)
    graph = solver._conditional_linear_graph
    assert type(graph) is mechanical_reductions.BlockedReductionLinearSolve
    with monkeypatch.context() as patch:
        patch.setattr(mechanical_reductions, "BlockedReductionLinearSolve", _NodalPassAMGSolve)
        patch.setattr(mechanical_krylov_fp32, "Float32KrylovLinearSolve", _NodalPassAMGSolve)
        reference = Mechanics(case, linear_iterations=400, linear_solve_options=AMG)
        expected = reference.linear_solve(matrix, rhs, operator, relative_tolerance=tolerance)
        assert isinstance(reference._conditional_linear_graph, _NodalPassAMGSolve)
    assert solver.last_linear_relative_residual <= 1e-8
    assert int(solver.linear_guard_fallbacks_total) == 0
    assert torch.all(actual[case.fixed] == 0)
    assert (actual - expected).norm() / expected.norm() < 1e-6
    iterations = int(solver.last_linear_iterations_device)
    assert abs(iterations - int(reference.last_linear_iterations_device)) <= 2 + iterations // 10
    again = solver.linear_solve(matrix * 1.5, rhs, operator, relative_tolerance=tolerance)
    assert solver._conditional_linear_graph is graph
    assert solver.last_linear_relative_residual <= 1e-8
    if not with_boundary:
        assert (again * 1.5 - actual).norm() / actual.norm() < 1e-6
    zero = solver.linear_solve(
        matrix, torch.zeros_like(rhs), operator, relative_tolerance=tolerance
    )
    assert torch.count_nonzero(zero) == 0


def test_blocked_solve_requires_the_amg_preconditioner(cuda):
    case = cube_case(3)
    options = LinearSolveOptions(
        "conditional", operator_backend="assembled_full", vector_backend="fused_reduce"
    )
    solver = Mechanics(case, linear_solve_options=options)
    rhs = torch.ones_like(case.nodes)
    with pytest.raises(RuntimeError, match="AMG preconditioner"):
        mechanical_reductions.BlockedReductionLinearSolve.signature(
            solver, elasticity_system(case), rhs, None
        )


def _deformed(case):
    generator = torch.Generator(device="cuda:0").manual_seed(3)
    shift = torch.randn(case.nodes.shape, generator=generator, device="cuda:0", dtype=torch.float64)
    return (case.nodes + 3e-4 * shift * ~case.fixed).contiguous()


def test_newton_tangent_matches_the_fp64_tangent(cuda):
    case = cube_case(4)
    mechanics = Mechanics(case)
    position = _deformed(case)
    tension = torch.linspace(0, 3e4, len(case.cells), device="cuda:0", dtype=torch.float64)
    mechanics.tension = torch.linspace(
        0, 1e4, len(case.cells), device="cuda:0", dtype=torch.float64
    )
    force, reference, jac = mechanics.elements(position, tension)
    actual_force, actual, actual_jac = mechanics.elements(position, tension, tangent_fp32=True)
    # FP64 force and J (scalar kernel) agree with the FP64 dual-number kernel's values.
    torch.testing.assert_close(actual_force, force, rtol=1e-13, atol=1e-13 * force.abs().max())
    torch.testing.assert_close(actual_jac, jac, rtol=1e-14, atol=0)
    error = (actual - reference).reshape(len(actual), -1).norm(dim=1)
    assert (error / reference.reshape(len(actual), -1).norm(dim=1)).max() < 1e-5


@pytest.mark.parametrize("history", [False, True])
def test_fused_dynamics_terms_equal_the_tensor_expressions(cuda, history):
    case = cube_case(4)
    mechanics = Mechanics(case, upstream_damping_history=history)
    state = mechanics.initial_state(settle=False)
    state.position = _deformed(case)
    dt = 1e-3
    beta, gamma = mechanics.newmark_options.beta, mechanics.newmark_options.gamma
    prepared = mechanics.prepare_dynamics(state, dt)
    _, initial_k, _ = mechanics.elements(state.position)
    damping = 500 * mechanics.mass + 0.005 * initial_k
    if history:
        damping = damping + 0.005 * state.damping
    dynamic = mechanics.mass / (beta * dt**2) + gamma / (beta * dt) * damping
    assert torch.equal(prepared.damping, damping)
    assert torch.equal(prepared.dynamic_tangent, dynamic)


def test_assembled_inertial_terms_and_dynamic_values_match_element_products(cuda):
    case = cube_case(4)
    mechanics = Mechanics(case, linear_iterations=400, linear_solve_options=AMG)
    assert mechanics._assembled_dynamics()
    state = mechanics.initial_state(settle=False)
    state.position = _deformed(case)
    prepared = mechanics.prepare_dynamics(state, 1e-3)
    accel = torch.randn(case.nodes.shape, dtype=torch.float64, device="cuda:0")
    velocity = torch.randn_like(accel)

    def element_products(accel, velocity, damping):
        return mechanics.apply(mechanics.mass, accel) + mechanics.apply(damping, velocity)

    expected = element_products(accel, velocity, prepared.damping)
    actual = mechanics._inertial(accel, velocity, prepared.damping)
    torch.testing.assert_close(actual, expected, rtol=1e-11, atol=1e-11 * expected.abs().max())
    _, stiffness, _ = mechanics.elements(state.position)
    rhs = torch.cos(torch.arange(case.nodes.numel(), device="cuda:0", dtype=torch.float64))
    rhs = rhs.reshape_as(case.nodes) * ~case.fixed
    matrix, assembled = mechanics._tangent_matrix(stiffness, prepared.dynamic_tangent)
    assert matrix is stiffness and set(assembled) == {"dynamic_values"}
    mechanics.linear_solve(matrix, rhs, **assembled)
    combined = mechanics._assembled_element_operator.values.clone()
    mechanics.linear_solve(stiffness + prepared.dynamic_tangent, rhs)
    torch.testing.assert_close(
        combined, mechanics._assembled_element_operator.values, rtol=1e-13, atol=1e-9
    )
    # Cached assembly follows in-place changes of the source tensor.
    prepared.damping.mul_(2)
    zero = torch.zeros_like(accel)
    doubled = mechanics._inertial(zero, velocity, prepared.damping)
    reference = element_products(zero, velocity, prepared.damping)
    torch.testing.assert_close(doubled, reference, rtol=1e-11, atol=1e-11 * reference.abs().max())


def test_element_products_serve_other_configurations(cuda):
    case = cube_case(3)
    nodal = LinearSolveOptions(
        "conditional", operator_backend="assembled_full", vector_backend="fused_reduce"
    )
    mechanics = Mechanics(case, linear_solve_options=nodal)
    assert not mechanics._assembled_dynamics()
    stiffness = elasticity_system(case)
    matrix, assembled = mechanics._tangent_matrix(stiffness, stiffness)
    assert assembled == {} and torch.equal(matrix, 2 * stiffness)
