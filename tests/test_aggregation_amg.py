"""Aggregation AMG preconditioner, joint Newton correction and acceleration options."""

from dataclasses import asdict, replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cardioforger.coupling.coarse_coupling import CoarseCouplingAcceleration
from cardioforger.mechanics.assembled_operator import AssembledElementOperator
from cardioforger.mechanics.fem import Mechanics
from cardioforger.solvers.aggregation_amg import (
    AggregationAMG,
    greedy_aggregates,
    rigid_body_modes,
    tentative,
)
from cardioforger.solvers.linear_options import LinearSolveOptions

TETRAHEDRA = ((0, 1, 2, 6), (0, 2, 3, 6), (0, 3, 7, 6), (0, 7, 4, 6), (0, 4, 5, 6), (0, 5, 1, 6))


def cube_case(count=6, device="cuda:0"):
    """Structured cube of tetrahedra (6 per hexahedron), bottom face clamped."""
    axis = np.linspace(0.0, 0.03, count + 1)
    nodes = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), -1).reshape(-1, 3)
    index = np.arange(len(nodes)).reshape((count + 1,) * 3)
    cells = []
    for i in range(count):
        for j in range(count):
            for k in range(count):
                v = [
                    index[i + a, j + b, k + c]
                    for a, b, c in (
                        (0, 0, 0),
                        (1, 0, 0),
                        (1, 1, 0),
                        (0, 1, 0),
                        (0, 0, 1),
                        (1, 0, 1),
                        (1, 1, 1),
                        (0, 1, 1),
                    )
                ]
                cells.extend([v[t] for t in tet] for tet in TETRAHEDRA)
    cells = np.array(cells)
    edges = nodes[cells[:, 1:]] - nodes[cells[:, :1]]
    volume = np.linalg.det(edges) / 6
    flip = volume < 0
    cells[flip] = cells[flip][:, [0, 2, 1, 3]]
    edges = nodes[cells[:, 1:]] - nodes[cells[:, :1]]
    volume = np.linalg.det(edges) / 6
    inverse = np.linalg.inv(edges.transpose(0, 2, 1))
    gradient = np.concatenate((-inverse.sum(1, keepdims=True), inverse), 1)
    parameters = np.tile(
        np.array([[0, 1e5, 650e3, 8, 6, 3, 12, 3, 3, 1082, 34, -1 / 3]], dtype=float),
        (len(cells), 1),
    )
    fixed = np.zeros((len(nodes), 3), dtype=bool)
    fixed[nodes[:, 2] == 0] = True

    def tensor(value, dtype=torch.float64):
        return torch.as_tensor(value, dtype=dtype, device=device)

    return SimpleNamespace(
        nodes=tensor(nodes),
        cells=tensor(cells, torch.int64),
        gradient=tensor(gradient),
        basis=tensor(np.tile(np.eye(3), (len(cells), 1, 1))),
        volume=tensor(volume),
        original_volume=None,
        parameters=tensor(parameters),
        fixed=tensor(fixed, torch.bool),
        surfaces={},
        metadata={},
        initial_position=None,
    )


def elasticity_system(case, mass_scale=1e6):
    """Element stiffness of isotropic linear elasticity plus lumped dynamic mass."""
    lam, mu = 2e5, 5e4
    gradient = case.gradient.cpu().numpy()
    volume = case.volume.cpu().numpy()
    elements = np.zeros((len(volume), 12, 12))
    for e in range(len(volume)):
        b = np.zeros((6, 12))
        for a in range(4):
            gx, gy, gz = gradient[e, a]
            b[:, 3 * a : 3 * a + 3] = [
                [gx, 0, 0],
                [0, gy, 0],
                [0, 0, gz],
                [gy, gx, 0],
                [0, gz, gy],
                [gz, 0, gx],
            ]
        d = np.zeros((6, 6))
        d[:3, :3] = lam
        d[np.arange(3), np.arange(3)] += 2 * mu
        d[np.arange(3, 6), np.arange(3, 6)] = mu
        elements[e] = volume[e] * b.T @ d @ b + np.eye(12) * mass_scale * volume[e] / 4
    # A small nonsymmetric perturbation, as with follower loads.
    elements += np.sin(np.arange(144)).reshape(12, 12)[None] * 1e-3 * volume[:, None, None]
    return torch.as_tensor(elements, device=case.nodes.device)


def test_aggregates_and_tentative_blocks_are_orthonormal():
    nodes = np.random.default_rng(1).standard_normal((40, 3))
    graph = np.ones((40, 40)) - np.eye(40)
    graph[::2, 1::2] = 0
    import scipy.sparse as sparse

    csr = sparse.csr_matrix(graph + graph.T > 0)
    aggregate, count = greedy_aggregates(csr.indptr, csr.indices, 40)
    assert (aggregate >= 0).all() and set(aggregate) == set(range(count))
    q, coarse, valid = tentative(aggregate, count, rigid_body_modes(nodes))
    for index in range(count):
        members = aggregate == index
        block = q[members].reshape(-1, 6)[:, valid[index]]
        np.testing.assert_allclose(block.T @ block, np.eye(valid[index].sum()), atol=1e-12)
        # The aggregate's rigid modes are reproduced by Q times the coarse modes.
        local = rigid_body_modes(nodes)[members].reshape(-1, 6)
        np.testing.assert_allclose(q[members].reshape(-1, 6) @ coarse[index], local, atol=1e-10)


def test_amg_options_are_explicit():
    with pytest.raises(ValueError, match="fused_reduce"):
        LinearSolveOptions("conditional", operator_backend="assembled_full", preconditioner="amg")
    LinearSolveOptions(
        "conditional",
        operator_backend="assembled_full",
        vector_backend="fused_reduce",
        preconditioner="amg",
    )
    with pytest.raises(ValueError, match="AMG sweeps"):
        LinearSolveOptions("conditional", operator_backend="assembled_full", amg_sweeps=1)
    with pytest.raises(ValueError, match="AMG sweeps"):
        LinearSolveOptions(
            "conditional",
            operator_backend="assembled_full",
            vector_backend="fused_reduce",
            preconditioner="amg",
            amg_sweeps=0,
        )


def test_options_record_execution_precisions():
    options = LinearSolveOptions(
        "conditional",
        operator_backend="assembled_full",
        vector_backend="fused_reduce",
        preconditioner="amg",
    )
    recorded = asdict(options)
    assert recorded["amg_cycle_precision"] == "float32"
    assert recorded["newton_tangent_precision"] == "float32"
    assert asdict(LinearSolveOptions())["amg_cycle_precision"] is None
    assert replace(options, preconditioner="element").amg_cycle_precision is None
    with pytest.raises(TypeError):
        LinearSolveOptions(amg_cycle_precision="float64")


def _reference_cycle(amg, source):
    """Independent FP64 V-cycle of the prepared hierarchy (dense torch operations)."""

    def dense(index):
        level = amg.levels[index]
        values = amg.fine_values * amg.fine_mask if index == 0 else level.values
        rows = torch.repeat_interleave(
            torch.arange(level.rows, device=values.device),
            level.offsets[1:].long() - level.offsets[:-1].long(),
        )
        matrix = torch.zeros((level.rows, level.rows), dtype=torch.float64, device=values.device)
        matrix[rows, level.columns.long()] = values
        return matrix

    def jacobi(level, residual):
        blocks = residual.reshape(level.nodes, level.bs, 1)
        return level.weight * torch.bmm(level.inverse, blocks).reshape(-1)

    def cycle(index, b):
        level = amg.levels[index]
        if level.coarsest:
            return level.dense_inverse @ b
        matrix = dense(index)
        x = jacobi(level, b)
        for _ in range(amg.pre_sweeps - 1):
            x = x + jacobi(level, b - matrix @ x)
        residual = (b - matrix @ x).reshape(level.nodes, level.bs)
        aggregate = torch.as_tensor(level.aggregate, device=b.device)
        restricted = torch.einsum("nam,na->nm", level.q, residual)
        coarse = torch.zeros((level.count, 6), dtype=torch.float64, device=b.device)
        coarse = coarse.index_add_(0, aggregate, restricted).reshape(-1)
        correction = cycle(index + 1, coarse).reshape(-1, 6)[aggregate]
        x = x + torch.einsum("nam,nm->na", level.q, correction).reshape(-1)
        for _ in range(amg.post_sweeps):
            x = x + jacobi(level, b - matrix @ x)
        return x

    return cycle(0, source.reshape(-1)).reshape_as(source)


@pytest.mark.parametrize("coarse_size", [100, 600, 5000])
@pytest.mark.parametrize("sweeps", [1, 2])
def test_fp32_cycle_matches_an_fp64_reference_cycle(coarse_size, sweeps):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    case = cube_case()
    operator = AssembledElementOperator(case.cells.cpu().numpy(), len(case.nodes), device="cuda:0")
    operator.prepare(elasticity_system(case))
    amg = AggregationAMG(
        operator.offsets,
        operator.columns,
        case.nodes.cpu().numpy(),
        ~case.fixed,
        coarse_size=coarse_size,
        pre_sweeps=sweeps,
        post_sweeps=sweeps,
    )
    amg.setup(operator.values)
    assert len(amg.levels) == {100: 3, 600: 2, 5000: 1}[coarse_size]
    assert amg.describe()["cycle_precision"] == "float32"
    first = amg.levels[0]
    assert first.x.dtype == torch.float32 and first.inverse.dtype == torch.float64
    if not first.coarsest:
        assert first.cycle_values.dtype == first.cycle_inverse.dtype == torch.float32
    generator = torch.Generator(device="cuda:0").manual_seed(5)
    for _ in range(3):
        source = torch.randn(
            case.nodes.shape, generator=generator, dtype=torch.float64, device="cuda:0"
        )
        expected = _reference_cycle(amg, source)
        target = torch.empty_like(source)
        amg.apply(source, target)
        # Measured 3.7e-8 (smoothed levels) and 2.4e-7 (dense coarsest only).
        assert (target - expected).norm() / expected.norm() < 1e-6
        # In place: the cycle reads its input before writing the result.
        amg.apply(source, source)
        assert torch.equal(source, target)
    with pytest.raises(ValueError, match="FP64"):
        amg.apply(source.float(), target)


@pytest.mark.parametrize("inexact", [False, True])
def test_fp32_cycle_keeps_fp64_krylov_true_residual_constraints_and_refresh(inexact):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    case = cube_case()
    matrix = elasticity_system(case)
    rhs = torch.cos(torch.arange(case.nodes.numel(), device="cuda:0", dtype=torch.float64))
    rhs = rhs.reshape_as(case.nodes) * ~case.fixed
    options = LinearSolveOptions(
        "conditional",
        operator_backend="assembled_full",
        vector_backend="fused_reduce",
        preconditioner="amg",
        inexact_newton=inexact,
    )
    mechanics = Mechanics(case, linear_iterations=1000, linear_solve_options=options)
    tolerance = rhs.new_tensor(1e-6) if inexact else None
    actual = mechanics.linear_solve(matrix, rhs, relative_tolerance=tolerance)
    bound = 1e-6 if inexact else 1e-10
    assert mechanics.last_linear_relative_residual <= bound
    assert int(mechanics.linear_guard_fallbacks_total) == 0
    assert torch.all(actual[case.fixed] == 0)
    # Independent FP64 true residual of the assembled system.
    product = mechanics._assembled_element_operator(actual) * ~case.fixed
    assert (product - rhs).norm() / rhs.norm() <= 1.01 * bound
    amg = mechanics._amg
    assert amg.levels[0].inverse.dtype == matrix.dtype == torch.float64
    assert amg.levels[0].cycle_inverse.dtype == torch.float32
    graph = mechanics._conditional_linear_graph
    assert graph.residual.dtype == graph.solution.dtype == torch.float64
    pointers = [level.x.data_ptr() for level in amg.levels]
    again = mechanics.linear_solve(matrix * 1.5, rhs, relative_tolerance=tolerance)
    assert mechanics._conditional_linear_graph is graph
    assert [level.x.data_ptr() for level in amg.levels] == pointers
    assert mechanics.last_linear_relative_residual <= bound
    assert (again * 1.5 - actual).norm() / actual.norm() < (1e-3 if inexact else 1e-7)
    zero = mechanics.linear_solve(matrix, torch.zeros_like(rhs), relative_tolerance=tolerance)
    assert torch.count_nonzero(zero) == 0
    assert mechanics.last_linear_iterations_device == 0


@pytest.mark.parametrize("tolerance", [None, 1e-6])
def test_amg_solve_matches_reference_with_fewer_iterations(tolerance):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    case = cube_case()
    matrix = elasticity_system(case)
    rhs = torch.cos(torch.arange(case.nodes.numel(), device="cuda:0", dtype=torch.float64))
    rhs = rhs.reshape_as(case.nodes) * ~case.fixed
    common = {"termination": "conditional", "operator_backend": "assembled_full"}
    reference = Mechanics(
        case, linear_iterations=1000, linear_solve_options=LinearSolveOptions(**common)
    )
    expected = reference.linear_solve(matrix, rhs)
    options = LinearSolveOptions(
        **common,
        vector_backend="fused_reduce",
        preconditioner="amg",
        inexact_newton=tolerance is not None,
    )
    solver = Mechanics(case, linear_iterations=1000, linear_solve_options=options)
    actual = solver.linear_solve(
        matrix, rhs, relative_tolerance=None if tolerance is None else rhs.new_tensor(tolerance)
    )
    assert solver._amg is not None and len(solver._amg.levels) >= 2
    error = (actual - expected).norm() / expected.norm()
    assert error < (1e-6 if tolerance is None else 1e-3)
    assert int(solver.last_linear_iterations_device) < int(reference.last_linear_iterations_device)
    assert torch.all(actual[case.fixed] == 0)
    # Reuse with refreshed values: the graph and hierarchy are retained.
    graph, hierarchy = solver._conditional_linear_graph, solver._amg
    again = solver.linear_solve(
        matrix * 1.5,
        rhs,
        relative_tolerance=None if tolerance is None else rhs.new_tensor(tolerance),
    )
    assert solver._conditional_linear_graph is graph and solver._amg is hierarchy
    # Vector-norm agreement: with the FP32 cycle, near-zero components of an inexact
    # solution have no meaningful elementwise relative scale.
    assert (again * 1.5 - actual).norm() / actual.norm() < (1e-8 if tolerance is None else 1e-5)


def test_newton_correction_matches_one_advance_iteration():
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    case = cube_case(3)
    options = LinearSolveOptions("conditional")
    mechanics = Mechanics(
        case,
        newton_iterations=1,
        linear_iterations=400,
        upstream_damping_history=False,
        linear_solve_options=options,
    )
    from cardioforger.mechanics.fem import MechanicalState

    state = MechanicalState(
        case.nodes.clone(),
        torch.zeros_like(case.nodes),
        torch.full_like(case.nodes, 0.5) * ~case.fixed,
    )
    tension = torch.full_like(case.volume, 2e3)
    prepared = mechanics.prepare_dynamics(state, 1e-3, tension)
    advanced, _ = mechanics.advance(state, 1e-3, {}, tension, prepared_dynamics=prepared)
    corrected, norm, scale = mechanics.newton_correction(
        1e-3, {}, prepared.predicted_position, tension, prepared_dynamics=prepared
    )
    torch.testing.assert_close(corrected.position, advanced.position, rtol=1e-12, atol=1e-14)
    torch.testing.assert_close(corrected.velocity, advanced.velocity, rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(norm, mechanics.last_newton_residuals[0])
    assert float(scale) > 0


def test_coarse_coupling_acceleration_defaults_off_and_validates():
    options = CoarseCouplingAcceleration()
    assert not options.joint_newton and not options.trial_warm_start
    for change in (
        {"joint_iterations": 0},
        {"joint_linear_tolerance": 0},
        {"joint_interface_fraction": 2},
        {"joint_mechanical_relative": float("nan")},
    ):
        with pytest.raises(ValueError):
            CoarseCouplingAcceleration(**change)


def test_newton_exit_when_converged_keeps_iterate_and_history_shapes():
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from cardioforger.mechanics.fem import MechanicalState
    from cardioforger.solvers.newton_options import NewtonSolveOptions

    case = cube_case(3)
    results = []
    for exit_early in (False, True):
        mechanics = Mechanics(
            case,
            newton_iterations=6,
            linear_iterations=400,
            upstream_damping_history=False,
            linear_solve_options=LinearSolveOptions(
                "conditional", skip_converged_linear_solves=True
            ),
            newton_solve_options=NewtonSolveOptions(exit_when_converged=exit_early),
        )
        state = MechanicalState(
            case.nodes.clone(),
            torch.zeros_like(case.nodes),
            torch.full_like(case.nodes, 0.5) * ~case.fixed,
        )
        tension = torch.full_like(case.volume, 2e3)
        prepared = mechanics.prepare_dynamics(state, 1e-3, tension)
        advanced, diagnostic = mechanics.advance(
            state, 1e-3, {}, tension, prepared_dynamics=prepared
        )
        results.append((advanced, diagnostic, mechanics))
    (reference, _, slow), (early, _, fast) = results
    assert int(slow.linear_skipped_solves_total) >= 1
    assert int(fast.linear_skipped_solves_total) == 0
    assert fast.newton_iterations_avoided_total == int(slow.linear_skipped_solves_total)
    # the host-known exit flag the interface trial uses instead of a device read
    assert fast.last_solve_exited_converged and not slow.last_solve_exited_converged
    assert int(fast.linear_solves_total) + fast.newton_iterations_avoided_total == int(
        slow.linear_solves_total
    )
    assert fast.last_newton_residuals.shape == slow.last_newton_residuals.shape
    assert fast.last_linear_residuals.shape == slow.last_linear_residuals.shape
    torch.testing.assert_close(early.position, reference.position, rtol=1e-12, atol=1e-14)
    torch.testing.assert_close(early.velocity, reference.velocity, rtol=1e-10, atol=1e-12)
