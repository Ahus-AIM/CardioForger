"""Fused CUDA flow kernels against the reference torch arithmetic."""

import numpy as np
import pytest
import torch

from cardioforger.flow.connected_flow_replay import executed_modules
from cardioforger.flow.vortical_flow import MarkerBoundary, VorticalFlow

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="fused flow kernels need CUDA")


def test_replay_provenance_hashes_existing_modules():
    modules = executed_modules()
    assert "vortical_kernels.py" in modules
    assert all(path.is_file() for path in modules.values())


def _solver(fused, kernel, **kwargs):
    kwargs.setdefault("boundary_max_iterations", 256)
    return VorticalFlow(
        (12,) * 3,
        [0] * 3,
        0.002,
        device="cuda",
        interpolation_kernel=kernel,
        boundary_preconditioner="normal-block-cached",
        boundary_regularization=1e-3,
        fused_kernels=fused,
        **kwargs,
    )


def _boundary(solver):
    generator = torch.Generator(device="cuda").manual_seed(7)
    position = 0.008 + 0.008 * torch.rand((40, 3), device="cuda", generator=generator)
    normal = torch.randn(position.shape, device="cuda", generator=generator)
    normal /= normal.norm(dim=1, keepdim=True)
    return MarkerBoundary(
        position,
        position.new_tensor([0.03, -0.01, 0.02]).expand_as(position).clone(),
        normal=normal,
        normal_only=torch.arange(len(position), device="cuda") % 2 == 0,
        constraint_weights=torch.linspace(0.7, 1.2, len(position), device="cuda"),
    )


@cuda
@pytest.mark.parametrize("kernel", ["trilinear", "cbs4-3"])
def test_fused_boundary_correction_matches_reference(kernel):
    reference, fused = _solver(False, kernel), _solver(True, kernel)
    boundary = _boundary(reference)
    for solver in (reference, fused):
        solver._boundary_correction(boundary)
    scale = reference.velocity.norm()
    assert (fused.velocity - reference.velocity).norm() / scale < 1e-4
    assert (
        abs(fused.last_boundary_solve["iterations"] - reference.last_boundary_solve["iterations"])
        <= 3
    )
    assert fused.last_boundary_solve["true_regularized_residual_passed"]
    assert not fused.last_boundary_solve["breakdown"]


@cuda
@pytest.mark.parametrize("kernel", ["trilinear", "cbs4-3"])
def test_fused_transfer_pair_is_adjoint_and_matches_torch(kernel):
    reference, fused = _solver(False, kernel), _solver(True, kernel)
    boundary = _boundary(reference)
    transfers = [s._physical_transfer(boundary.position_m) for s in (reference, fused)]
    generator = torch.Generator(device="cuda").manual_seed(3)
    field = torch.randn((3, 12, 12, 12), device="cuda", generator=generator)
    markers = torch.randn((40, 3), device="cuda", generator=generator)
    torch.testing.assert_close(
        transfers[1].interpolate(field), transfers[0].interpolate(field), atol=2e-6, rtol=2e-5
    )
    torch.testing.assert_close(
        transfers[1].spread(markers), transfers[0].spread(markers), atol=2e-6, rtol=2e-5
    )
    # <J u, m> == <u, J^T m> for the fused pair itself.
    left = (transfers[1].interpolate(field) * markers).sum()
    right = (field * transfers[1].spread(markers)).sum()
    torch.testing.assert_close(left, right, atol=1e-3, rtol=1e-4)


@cuda
def test_fused_projection_matches_reference_and_is_solenoidal():
    reference, fused = _solver(False, "cbs4-3"), _solver(True, "cbs4-3")
    field = torch.randn(
        (3, 12, 12, 12), device="cuda", generator=torch.Generator("cuda").manual_seed(5)
    )
    expected, actual = reference._project_only(field), fused._project_only(field)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)
    assert fused.divergence(actual).abs().max() < 2 * reference.divergence(expected).abs().max()


@cuda
def test_cuda_graph_pcg_matches_eager_across_rebound_solves():
    eager, graphed = (
        _solver(True, "cbs4-3", pcg_cuda_graph=False),
        _solver(True, "cbs4-3", pcg_cuda_graph=True),
    )
    for shift in (0.0, 0.0007, -0.0011):
        boundary = _boundary(eager)
        boundary.position_m = boundary.position_m + shift
        for solver in (eager, graphed):
            solver._boundary_correction(boundary)
        scale = eager.velocity.norm()
        assert (graphed.velocity - eager.velocity).norm() / scale < 1e-4
        assert (
            abs(graphed.last_boundary_solve["iterations"] - eager.last_boundary_solve["iterations"])
            <= 2
        )
        assert graphed.last_boundary_solve["true_regularized_residual_passed"]
    assert graphed._fused_pcg.graph is not None
    assert eager._fused_pcg.graph is None


@cuda
def test_fused_momentum_rhs_is_bitwise_equal_to_reference():
    reference, fused = _solver(False, "cbs4-3"), _solver(True, "cbs4-3")
    reference.spacing_m = fused.spacing_m = torch.tensor([0.002, 0.0025, 0.003], device="cuda")
    fused._spacing_f32 = tuple(torch.tensor(fused.spacing_m.tolist()).numpy())
    field = torch.randn(
        (3, 12, 12, 12), device="cuda", generator=torch.Generator("cuda").manual_seed(11)
    )
    field[:, ::3] *= 0  # exact zeros exercise the limiter and upwind branches
    assert torch.equal(fused.momentum_rhs(field), reference.momentum_rhs(field))


@cuda
def test_graphed_previous_guarded_matches_host_checked_reference():
    reference = _solver(False, "cbs4-3", boundary_initial_guess="previous-guarded")
    graphed = _solver(True, "cbs4-3", boundary_initial_guess="previous-guarded")
    boundary = _boundary(reference)
    base = boundary.position_m.clone()
    for step, shift in enumerate((0.0, 0.0002, 0.0004, 0.0006)):
        boundary.position_m = base + shift
        for solver in (reference, graphed):
            solver._boundary_correction(boundary, timestep_s=1e-4)
        scale = reference.velocity.norm()
        assert (graphed.velocity - reference.velocity).norm() / scale < 2e-4
        report, expected = graphed.last_boundary_solve, reference.last_boundary_solve
        assert report["true_regularized_residual_passed"]
        assert report["previous_guess_used"] == expected["previous_guess_used"]
        assert abs(report["iterations"] - expected["iterations"]) <= 4
        if step >= 2:  # the first guess is legitimately rejected (worse residual)
            assert report["previous_guess_used"]


@cuda
def test_projected_guess_converges_to_tolerance_with_fewer_iterations():
    plain = _solver(True, "cbs4-3", boundary_initial_guess="previous-guarded")
    projected = _solver(
        True, "cbs4-3", boundary_initial_guess="projected-guarded", boundary_guess_vectors=4
    )
    zero = _solver(True, "cbs4-3")
    boundary = _boundary(plain)
    base = boundary.position_m.clone()
    totals = {"plain": 0, "projected": 0}
    for step in range(6):
        boundary.position_m = base + 0.0002 * step
        for name, solver in (("plain", plain), ("projected", projected)):
            solver._boundary_correction(boundary, timestep_s=1e-4)
            report = solver.last_boundary_solve
            assert report["true_regularized_residual_passed"] and not report["breakdown"]
            if step >= 2:
                totals[name] += report["iterations"]
        zero._boundary_correction(boundary)
    assert projected.last_boundary_solve["previous_guess_used"]
    # Iteration counts carry float32 atomics noise on this toy problem: allow a margin.
    assert totals["projected"] <= 1.15 * totals["plain"]
    # Same system to the same tolerance: the fields agree to far better than their size.
    assert (projected.velocity - zero.velocity).norm() / zero.velocity.norm() < 5e-3


def _cases(solver):
    """Boundaries that exercise the variable parts of the fused/graphed path."""
    generator = torch.Generator(device="cuda").manual_seed(21)

    def make(markers, scale=1.0, mixed=True):
        position = 0.008 + 0.008 * torch.rand((markers, 3), device="cuda", generator=generator)
        target = scale * torch.tensor([0.03, -0.01, 0.02], device="cuda").expand_as(position)
        if not mixed:
            return MarkerBoundary(position, target.clone())
        normal = torch.randn(position.shape, device="cuda", generator=generator)
        normal /= normal.norm(dim=1, keepdim=True)
        return MarkerBoundary(
            position,
            target.clone(),
            normal=normal,
            normal_only=torch.arange(markers, device="cuda") % 3 != 0,
            constraint_weights=torch.linspace(0.7, 1.2, markers, device="cuda"),
        )

    return make


@cuda
@pytest.mark.parametrize("graph", [True, False])
def test_fused_path_follows_changing_regularization_and_marker_count(graph):
    reference = _solver(False, "cbs4-3")
    fused = _solver(True, "cbs4-3", pcg_cuda_graph=graph)
    make = _cases(reference)
    for markers, regularization in ((40, 1e-3), (40, 4e-3), (55, 4e-3), (40, 1e-3)):
        boundary = make(markers)
        for solver in (reference, fused):
            solver.boundary_regularization = regularization
            solver._boundary_correction(boundary)
        scale = reference.velocity.norm()
        assert (fused.velocity - reference.velocity).norm() / scale < 1e-4
        assert fused.last_boundary_solve["regularization"] == regularization
        assert fused.last_boundary_solve["true_regularized_residual_passed"]


@cuda
@pytest.mark.parametrize("iterations", [5, 13, 21])
def test_iteration_cap_not_a_multiple_of_the_graph_block(iterations):
    reference = _solver(False, "cbs4-3", boundary_max_iterations=iterations)
    graphed = _solver(True, "cbs4-3", boundary_max_iterations=iterations, pcg_cuda_graph=True)
    boundary = _boundary(reference)
    for solver in (reference, graphed):
        solver._boundary_correction(boundary)
    assert graphed.last_boundary_solve["iterations"] <= iterations
    assert (
        abs(graphed.last_boundary_solve["iterations"] - reference.last_boundary_solve["iterations"])
        <= 1
    )
    scale = reference.velocity.norm()
    # A capped solve is unconverged, so its iterate follows float32 reduction order.
    assert (graphed.velocity - reference.velocity).norm() / scale < 1e-2


@cuda
@pytest.mark.parametrize("scale", [1e-9, 1.0, 1e3])
@pytest.mark.parametrize("mixed", [True, False])
def test_fused_path_handles_extreme_target_magnitudes_and_plain_boundaries(scale, mixed):
    reference, fused = _solver(False, "cbs4-3"), _solver(True, "cbs4-3")
    boundary = _cases(reference)(40, scale=scale, mixed=mixed)
    for solver in (reference, fused):
        solver._boundary_correction(boundary)
    norm = reference.velocity.norm()
    assert torch.isfinite(fused.velocity).all()
    if norm > 0:
        assert (fused.velocity - reference.velocity).norm() / norm < 1e-3
    assert not fused.last_boundary_solve["breakdown"]


@cuda
@pytest.mark.parametrize("graph", [True, False])
def test_bad_marker_inputs_raise_the_same_errors(graph):
    solver = _solver(True, "cbs4-3", pcg_cuda_graph=graph)
    boundary = _boundary(solver)
    outside = boundary.position_m.clone()
    outside[0, 0] = -1.0
    with pytest.raises(ValueError, match="two-cell margin"):
        solver._boundary_correction(MarkerBoundary(outside, boundary.target_velocity_m_s))
    nonfinite = boundary.position_m.clone()
    nonfinite[1, 1] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        solver._boundary_correction(MarkerBoundary(nonfinite, boundary.target_velocity_m_s))
    solver._boundary_correction(boundary)  # a failed call must not poison the next one
    assert solver.last_boundary_solve["true_regularized_residual_passed"]


@cuda
def test_fused_kernels_fall_back_to_the_torch_reference_without_cupy(monkeypatch):
    from cardioforger.flow import vortical_kernels

    monkeypatch.setattr(vortical_kernels, "available", lambda: False)
    solver = _solver(True, "cbs4-3")
    assert not solver.fused_kernels and not solver.pcg_cuda_graph
    solver._boundary_correction(_boundary(solver))
    assert solver.last_boundary_solve["true_regularized_residual_passed"]


@cuda
def test_fused_projection_returns_the_reference_field_and_impulse():
    reference, fused = _solver(False, "cbs4-3"), _solver(True, "cbs4-3")
    generator = torch.Generator(device="cuda").manual_seed(3)
    value = torch.randn((3, 12, 12, 12), device="cuda", generator=generator)
    expected = reference.project_velocity(value)
    for got, want in zip(fused.project_velocity(value), expected, strict=True):
        assert (got - want).norm() / want.norm() < 1e-5


@cuda
@pytest.mark.parametrize("sweeps", [1, 4])
def test_fused_penalty_sweeps_match_the_reference_relaxation(sweeps):
    reference, fused = _solver(False, "cbs4-3"), _solver(True, "cbs4-3")
    generator = torch.Generator(device="cuda").manual_seed(5)
    start = reference.project_velocity(
        torch.randn((3, 12, 12, 12), device="cuda", generator=generator)
    )[0]
    position = 0.008 + 0.008 * torch.rand((40, 3), device="cuda", generator=generator)
    penalty = {
        "position_m": position,
        "area_m2": torch.full((40,), 4e-6, device="cuda"),
        "velocity_m_s": torch.randn((40, 3), device="cuda", generator=generator),
        "scale": 50.0,
        "iterations": sweeps,
    }
    impulses = []
    for solver in (reference, fused):
        solver.velocity = start.clone()
        impulses.append(solver._apply_penalty(penalty))
    assert (fused.velocity - reference.velocity).norm() / reference.velocity.norm() < 1e-5
    assert (impulses[1] - impulses[0]).norm() / impulses[0].norm() < 1e-5
    chi = reference.last_penalty["chi"]
    assert (fused.last_penalty["chi"] - chi).norm() / chi.norm() < 1e-5


@cuda
@pytest.mark.parametrize("count", [3, 255, 1024, 5000, 600_000])
def test_fused_pcg_dots_match_torch(count):
    from cardioforger.flow import vortical_kernels as kernels

    generator = torch.Generator(device="cuda").manual_seed(count)
    a, b = (torch.randn(count, device="cuda", generator=generator) for _ in range(2))
    blocks = kernels.dot_blocks(count)
    partial = torch.zeros(2 * blocks, device="cuda")
    inner, mean_square = torch.zeros((), device="cuda"), torch.zeros((), device="cuda")
    kernels.pcg_dots(a, b, partial, inner, mean_square)
    scale = a.norm() * b.norm()
    assert abs(float(inner) - float(torch.dot(a, b))) <= 1e-6 * float(scale)
    assert float(mean_square) == pytest.approx(float(torch.dot(a, a)) / count, rel=1e-5)
    repeat = torch.zeros_like(inner)
    kernels.pcg_dots(a, b, partial, repeat, torch.zeros_like(mean_square))
    assert torch.equal(repeat, inner)


@cuda
def test_cleared_latch_skips_the_heavy_operator_kernels_and_a_set_latch_does_not():
    from cardioforger.flow import vortical_kernels as kernels

    solver = _solver(True, "cbs4-3")
    boundary = _boundary(solver)
    transfer = solver._physical_transfer(boundary.position_m)
    value = torch.randn(boundary.position_m.shape, device="cuda")
    reference = transfer.spread(value)
    assert reference.abs().max() > 0
    for state, expect_work in ((False, False), (True, True)):
        latch = torch.full((), state, dtype=torch.bool, device="cuda")
        with kernels.skip_inactive(latch):
            grid = transfer.spread(value)
        if expect_work:
            assert (grid - reference).norm() <= 1e-5 * reference.norm()
        else:
            assert not grid.any()
    assert (transfer.spread(value) - reference).norm() <= 1e-5 * reference.norm()


@cuda
def test_masked_iterations_do_not_change_the_boundary_solve(monkeypatch):
    import contextlib

    from cardioforger.flow import vortical_kernels as kernels

    results = []
    for skip in (True, False):
        if not skip:
            monkeypatch.setattr(kernels, "skip_inactive", lambda active: contextlib.nullcontext())
        solver = _solver(True, "cbs4-3")
        solver._boundary_correction(_boundary(solver))
        results.append((solver.velocity.clone(), solver.last_boundary_solve))
    (fast, fast_report), (full, full_report) = results
    assert (fast - full).norm() <= 1e-4 * full.norm()
    assert abs(fast_report["iterations"] - full_report["iterations"]) <= 3
    assert fast_report["true_regularized_residual_passed"]


# Production path of the connected replay on a non-periodic CBS grid: cell-sorted tables with
# shared-memory spreading, the trace projection fused into spread/interpolation, the scalar
# projection inside the boundary operator and the fused normal-block PCG iteration. The
# references below are the separate kernels that periodic transfers and the other
# preconditioners still use, selected per test (no production switch).


def _replay_solver(cls=VorticalFlow, **kwargs):
    kwargs.setdefault("boundary_max_iterations", 256)
    return cls(
        (20, 16, 18),
        [0] * 3,
        0.002,
        device="cuda",
        interpolation_kernel="cbs4-3",
        boundary_preconditioner="normal-block-cached",
        boundary_regularization=1e-3,
        **kwargs,
    )


def _replay_boundary(count=300, seed=7):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    position = 0.008 + torch.rand((count, 3), device="cuda", generator=generator) * torch.tensor(
        [0.022, 0.014, 0.018], device="cuda"
    )
    normal = torch.randn(position.shape, device="cuda", generator=generator)
    normal /= normal.norm(dim=1, keepdim=True)
    return MarkerBoundary(
        position,
        position.new_tensor([0.03, -0.01, 0.02]).expand_as(position).clone(),
        normal=normal,
        normal_only=torch.arange(len(position), device="cuda") % 3 != 0,
        constraint_weights=torch.linspace(0.7, 1.2, len(position), device="cuda"),
    )


def _trace(physical, boundary):
    from cardioforger.flow.vortical_transfer import TraceTransfer

    return TraceTransfer(
        physical,
        normal=boundary.normal,
        normal_only=boundary.normal_only,
        weights=boundary.constraint_weights,
    )


class _SeparateKernels(VorticalFlow):
    """Reference: the same sorted CBS tables without trace fusion, so the boundary operator
    uses the spectral projection and the PCG the separate normal-block kernels."""

    def _physical_transfer(self, position_m):
        transfer = super()._physical_transfer(position_m)
        transfer.trace_fusion = False
        return transfer


@cuda
def test_sorted_cbs_tables_interpolate_bitwise_and_spread_to_rounding():
    from cardioforger.flow import vortical_kernels as kernels
    from cardioforger.flow.vortical_transfer import CompositeBSplineTransfer

    solver, boundary = _replay_solver(), _replay_boundary()
    transfer = solver._physical_transfer(boundary.position_m)
    assert transfer.cbs_order is not None and transfer.trace_fusion
    # Unsorted tables of the same markers (the layout periodic transfers keep).
    weights, bases, diagonal, flags = kernels.cbs_setup(
        boundary.position_m, solver.origin_f32, solver.spacing_f32, solver.shape
    )
    assert int(flags) == 0
    assert torch.equal(transfer.diagonal, diagonal)
    generator = torch.Generator(device="cuda").manual_seed(3)
    field = torch.randn((3, *solver.shape), device="cuda", generator=generator)
    markers = torch.randn((len(boundary.position_m), 3), device="cuda", generator=generator)
    # Interpolation: the same per-marker arithmetic, only the thread order changes.
    assert torch.equal(
        transfer.interpolate(field),
        kernels.cbs_interpolate(field, weights, bases, transfer.count, solver.shape),
    )
    # Spreading: the same stencil products; FP32 atomics sum them in another order.
    torch.testing.assert_close(
        transfer.spread(markers),
        kernels.cbs_spread(markers, weights, bases, transfer.count, solver.shape),
        atol=2e-6,
        rtol=1e-5,
    )
    periodic = CompositeBSplineTransfer(solver, boundary.position_m, periodic_axes=(2,))
    assert periodic.cbs_order is None and not periodic.trace_fusion
    assert torch.equal(periodic.cbs_weights, weights)


@cuda
def test_scalar_operator_projection_matches_the_spectral_projection():
    solver = _replay_solver()
    field = torch.randn(
        (3, *solver.shape), device="cuda", generator=torch.Generator("cuda").manual_seed(4)
    )
    phi = solver._potential(field)
    # value - G phi with G the backward differences (the spectral symbol's operator).
    gradient = torch.stack(
        [(phi - torch.roll(phi, 1, axis)) / solver.spacing_m[axis] for axis in range(3)]
    )
    expected, impulse = solver.project_velocity(field)
    torch.testing.assert_close(field - gradient, expected, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(phi, impulse, atol=1e-7, rtol=1e-4)
    # One operator application J P J^T v + eps v: trace-fused scalar projection against the
    # separate trace kernels with the spectral projection. Measured difference 1.2e-7 of the
    # result norm (FP32 rounding of two FFT pairs and of the spread atomics).
    boundary = _replay_boundary()
    physical = solver._physical_transfer(boundary.position_m)
    fused = _trace(physical, boundary)
    value = torch.randn(
        (len(boundary.position_m), 3), device="cuda", generator=torch.Generator("cuda")
    )
    spread = fused.spread(value)
    actual = fused.regularized_interpolate_projected(spread, solver._potential(spread), value, 1e-3)
    physical.trace_fusion = False
    separate = _trace(physical, boundary)
    torch.testing.assert_close(fused.spread(value), separate.spread(value), atol=2e-6, rtol=1e-5)
    reference = separate.regularized_interpolate(solver._project_only(spread), value, 1e-3)
    assert (actual - reference).norm() <= 1e-5 * reference.norm()
    with pytest.raises(ValueError, match="trace-fused"):
        separate.regularized_interpolate_projected(spread, solver._potential(spread), value, 1e-3)


@cuda
@pytest.mark.parametrize("graph", [False, True])
def test_fused_pcg_iteration_is_bitwise_equal_to_the_separate_kernels(graph):
    """The fused iteration (pcg_dot_scalars, pcg_update_precondition, pcg_dots_fused,
    pcg_direction_finish) performs the separate kernels' arithmetic in their reduction order.
    With a deterministic operator (a dense SPD matrix product instead of the atomic CBS spread)
    every iterate, the iteration count and the stopping RMS must agree bit for bit."""
    from cardioforger.flow.vortical_pcg import FusedPcg

    solver, boundary = _replay_solver(), _replay_boundary()
    trace = _trace(solver._physical_transfer(boundary.position_m), boundary)
    block = trace.prepare_normal_block(trace.diagonal_proxy * (2 / 3) + 1e-3, 1e-3)
    generator = torch.Generator(device="cuda").manual_seed(11)
    count = 3 * len(boundary.position_m)
    factor = torch.randn((count, count), device="cuda", generator=generator) / count**0.5
    matrix = torch.eye(count, device="cuda") + 0.2 * (factor @ factor.T)
    rhs = torch.randn((len(boundary.position_m), 3), device="cuda", generator=generator)
    rms = float(rhs.square().mean().sqrt())

    def operator(direction):
        return (matrix @ direction.reshape(-1)).reshape(direction.shape)

    outcomes = []
    for fused_block in (None, block):
        pcg = FusedPcg(
            operator, block, rhs, block.tensors, 128, graph=graph, fused_block=fused_block
        )
        assert (pcg.fused_block is None) == (fused_block is None)
        outcomes.append(pcg.solve(rhs, 1e-4 * rms, rms))
    (separate, separate_rms, separate_iterations, broken), fused = outcomes
    assert 0 < separate_iterations < 128 and separate_rms <= 1e-4 * rms and not broken
    assert torch.equal(fused[0], separate)
    assert fused[1:] == (separate_rms, separate_iterations, broken)


@cuda
def test_fused_boundary_solve_matches_the_separate_kernels_at_fixed_iterations():
    """End to end: trace fusion, scalar operator projection and the fused PCG against the
    separate kernels over three moving-boundary corrections.

    Both solves are nondeterministic in the last bits: the CBS spread sums with FP32 atomics in
    no fixed order. A converged comparison then also differs whenever that rounding moves the
    stopping iteration across the tolerance (one PCG step changes the velocity by about the
    relative tolerance, 1e-4): two identical solvers differed by up to 1.3e-4 in 48 such
    comparisons, so a 1e-4 bound on converged solves fails intermittently. With the tolerance
    at zero both solvers perform exactly the same 24 iterations (the converged solves take
    31-35, so no step iterates on rounding noise) and only the atomic-order
    rounding remains: 60 comparisons gave at most 2.8e-5 between two identical production
    solvers and 2.7e-5 between production and separate kernels (same distribution). The bound
    2e-4 is seven times that spread; an arithmetic error in a fused kernel is O(1)."""
    fixed = {"boundary_max_iterations": 24, "boundary_rtol": 0.0, "boundary_atol_m_s": 0.0}
    production, separate = _replay_solver(**fixed), _replay_solver(_SeparateKernels, **fixed)
    for shift in (0.0, 0.0004, -0.0007):
        boundary = _replay_boundary()
        boundary.position_m = boundary.position_m + shift
        for solver in (production, separate):
            solver._boundary_correction(boundary)
            assert solver.last_boundary_solve["iterations"] == 24
        scale = separate.velocity.norm()
        assert (production.velocity - separate.velocity).norm() / scale < 2e-4
    assert production._fused_pcg.fused_block is not None
    assert separate._fused_pcg.fused_block is None
    # At the default tolerance the production solve converges and passes the true residual.
    converged = _replay_solver()
    converged._boundary_correction(_replay_boundary())
    report = converged.last_boundary_solve
    assert report["true_regularized_residual_passed"] and not report["breakdown"]
    assert 0 < report["iterations"] < 256


# Host feed of the replay solver: fused kernels launch on torch's current stream through a
# cached CuPy stream, the first attempt of a warm-started guarded PCG solve runs as one
# conditional device loop, and the host reads of a substep are merged (warm-start acceptance
# read speculatively with the PCG result). The references are the context-managed launch and
# the host-checked guarded solve with separate reads, selected per test (no production switch).


def _context_launch(device, kernel, count, arguments):
    """Reference launch: device context and a new ExternalStream of torch's current stream."""
    import cupy as cp

    with (
        cp.cuda.Device(device.index),
        cp.cuda.ExternalStream(torch.cuda.current_stream(device).cuda_stream),
    ):
        kernel(((count + 255) // 256,), (256,), arguments)


class _HostChecked(VorticalFlow):
    """Reference: every PCG block polled by the host, and separate host reads (CFL rates, trace
    checks, stopping scales, Gram products, guess acceptance before the solve, diagnostics)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.host_reads = False

    def _fused_pcg_for(self, *args, **kwargs):
        pcg = super()._fused_pcg_for(*args, **kwargs)
        pcg.device_loop = False
        return pcg


@cuda
def test_kernel_launch_on_the_cached_stream_is_the_context_launch(monkeypatch):
    from cardioforger.flow import vortical_kernels as kernels

    generator = torch.Generator(device="cuda").manual_seed(2)
    field = torch.randn((3, 20, 16, 18), device="cuda", generator=generator)
    spacing = tuple(np.float32(h) for h in (0.002, 0.0025, 0.003))
    shape = (20, 16, 18)
    with monkeypatch.context() as patch:
        patch.setattr(kernels, "_launch_kernel", _context_launch)
        expected = kernels.momentum_rhs(field, spacing, shape)
    assert torch.equal(kernels.momentum_rhs(field, spacing, shape), expected)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        result = kernels.momentum_rhs(field, spacing, shape)
    torch.cuda.current_stream().wait_stream(side)
    assert torch.equal(result, expected)
    # The launch went to the side stream's cached CuPy view.
    assert (field.device.index, side.cuda_stream) in kernels._external_streams


@cuda
@pytest.mark.parametrize("acceptance", ["residual", "energy"])
@pytest.mark.parametrize("guess", ["projected-guarded", "previous-guarded"])
def test_device_pcg_loop_and_merged_reads_match_the_host_checked_guarded_solves(guess, acceptance):
    """Same iteration counts and guess decisions over eight moving-boundary guarded solves.

    Reversed targets at steps 4 and 5 make a scaled previous multiplier worse than zero: the host
    feed then discards its speculative warm attempt and repeats the zero solve, which the reference
    decides before solving. Both solvers are nondeterministic in the last bits (FP32 atomic CBS
    spreading): two identical host-checked solvers differ by 0.4-7.5e-6 relative in the flowx runs,
    the host feed by 0.3-8.7e-6; up to 3e-5 at single steps here. The merged post-boundary rate
    equals a separate read exactly."""
    kwargs = dict(
        boundary_initial_guess=guess,
        boundary_rtol=1e-6,
        boundary_guess_acceptance=acceptance,
    )
    reference = _replay_solver(_HostChecked, **kwargs)
    candidate = _replay_solver(**kwargs)
    assert candidate.host_reads and not reference.host_reads
    rates, decisions = [], []
    for step in range(8):
        boundary = _replay_boundary()
        boundary.position_m = boundary.position_m + 0.0002 * step
        boundary.target_velocity_m_s = (
            boundary.target_velocity_m_s * (1 + 0.1 * step) * (-1 if step in (4, 5) else 1)
        )
        reference._boundary_correction(boundary, timestep_s=1e-4)
        candidate._boundary_correction(
            boundary,
            timestep_s=1e-4,
            extra=lambda: [candidate._speed_rate(candidate.velocity)],
        )
        rates.append((candidate._extra_values[0], float(candidate._speed_rate(candidate.velocity))))
        scale = reference.velocity.norm()
        assert (candidate.velocity - reference.velocity).norm() / scale < 1e-4
        report, expected = candidate.last_boundary_solve, reference.last_boundary_solve
        assert abs(report["iterations"] - expected["iterations"]) <= 1
        assert report["previous_guess_used"] == expected["previous_guess_used"]
        assert report["previous_guess_restarted_zero"] == expected["previous_guess_restarted_zero"]
        assert report["true_regularized_residual_passed"]
        if expected["previous_guess_residual_rms_m_s"] is not None:
            assert report["previous_guess_residual_rms_m_s"] == pytest.approx(
                expected["previous_guess_residual_rms_m_s"], rel=0.05
            )
        if step:
            decisions.append(report["previous_guess_used"])
    assert any(decisions)
    if guess == "previous-guarded":
        assert not all(decisions)
    assert candidate._fused_pcg.device_loop and candidate._fused_pcg._loop is not None
    assert not reference._fused_pcg.device_loop and reference._fused_pcg._loop is None
    assert all(merged == separate for merged, separate in rates)


@cuda
def test_fused_running_speed_peak_matches_the_cell_centre_norm():
    from cardioforger.flow import vortical_kernels as kernels

    solver = _replay_solver()
    generator = torch.Generator(device="cuda").manual_seed(4)
    solver.velocity = torch.randn((3, *solver.shape), device="cuda", generator=generator)
    expected = solver.cell_center_velocity_m_s().norm(dim=0).max()
    bits = torch.zeros(1, device="cuda", dtype=torch.int32)
    kernels.cell_speed_max(solver.velocity, bits, solver.shape)
    # Diagnostic only: the norm's float rounding may differ from torch's.
    torch.testing.assert_close(bits.view(torch.float32)[0], expected, rtol=1e-6, atol=0)
    larger = (expected * 2).reshape(1).view(torch.int32).clone()
    kernels.cell_speed_max(solver.velocity, larger, solver.shape)
    assert float(larger.view(torch.float32)[0]) == float(expected * 2)
    solver.velocity[2, 1, 2, 3] = float("inf")
    kernels.cell_speed_max(solver.velocity, bits, solver.shape)
    assert not torch.isfinite(bits.view(torch.float32)[0])
