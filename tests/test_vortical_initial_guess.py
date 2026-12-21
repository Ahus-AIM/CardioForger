"""Current-operator warm starts, unchanged equations, and retry transactions."""

import math
from contextlib import contextmanager

import pytest
import torch

from cardioforger.flow.vortical_flow import MarkerBoundary, VorticalFlow
from cardioforger.flow.vortical_transfer import TraceTransfer


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable for the optional boundary initial-guess control")
    return request.param


@contextmanager
def _deterministic_algorithms(enabled):
    original = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(enabled)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(original, warn_only=warn_only)


@pytest.fixture
def deterministic_algorithms():
    # Torch provides deterministic CUDA scatter_add_ for these small exact
    # branch-equivalence controls. Restore the caller's global policy afterward.
    with _deterministic_algorithms(True):
        yield


def _solver(device, mode="previous-guarded", **kwargs):
    return VorticalFlow(
        (8,) * 3,
        [0] * 3,
        0.002,
        device=device,
        dtype=torch.float64,
        interpolation_kernel="cbs4-3",
        boundary_preconditioner="normal-block-cached",
        boundary_initial_guess=mode,
        boundary_regularization=1e-3,
        boundary_max_iterations=256,
        boundary_rtol=1e-10,
        boundary_atol_m_s=1e-12,
        **kwargs,
    )


def _boundary(solver, *, shift=0.0, rotated=False):
    generator = torch.Generator(device=solver.device).manual_seed(108)
    position = 0.005 + 0.004 * torch.rand(
        (12, 3), device=solver.device, dtype=solver.dtype, generator=generator
    )
    position[:, 0] += shift
    normal = torch.randn(
        position.shape, device=solver.device, dtype=solver.dtype, generator=generator
    )
    if rotated:
        normal = normal.roll(1, dims=1)
    normal /= normal.norm(dim=1, keepdim=True)
    return MarkerBoundary(
        position,
        position.new_tensor([0.03, -0.01, 0.02]).expand_as(position).clone(),
        normal=normal,
        normal_only=torch.arange(len(position), device=solver.device) % 2 == 0,
        constraint_weights=torch.linspace(
            0.7, 1.2, len(position), device=solver.device, dtype=solver.dtype
        ),
    )


def test_previous_multiplier_is_dt_scaled_and_retains_rhs_based_tolerance(device):
    solver = _solver(device)
    boundary = _boundary(solver)
    solver._boundary_correction(boundary, timestep_s=0.001)
    first_iterations = solver.last_boundary_solve["iterations"]
    solver.velocity.zero_()
    boundary.target_velocity_m_s *= 2
    solver._boundary_correction(boundary, timestep_s=0.002)
    report = solver.last_boundary_solve
    assert report["previous_guess_used"]
    # A repeated linear system with twice the target and dt has twice the
    # solution. The zero-guess RHS norm remains the relative-tolerance scale.
    assert report["iterations"] < first_iterations
    assert report["converged_regularized_system"]
    assert report["previous_guess_residual_rms_m_s"] < 1e-11
    assert report["regularized_residual_rms_m_s"] < 1e-11
    direct = _solver(device, "zero")
    direct._boundary_correction(boundary, timestep_s=0.002)
    torch.testing.assert_close(solver.velocity, direct.velocity, atol=2e-11, rtol=2e-9)


def test_changed_geometry_and_normals_recompute_current_operator(device):
    solver = _solver(device)
    solver._boundary_correction(_boundary(solver), timestep_s=0.001)
    solver.velocity.zero_()
    boundary = _boundary(solver, shift=0.0002, rotated=True)
    direct = _solver(device, "zero")
    direct._boundary_correction(boundary, timestep_s=0.001)
    solver._boundary_correction(boundary, timestep_s=0.001)
    assert solver.last_boundary_solve["converged_regularized_system"]
    assert solver.last_boundary_solve["regularized_residual_rms_m_s"] < 1e-11
    torch.testing.assert_close(solver.velocity, direct.velocity, atol=2e-11, rtol=2e-9)


@pytest.mark.parametrize("value", [1e9, float("nan")])
def test_worse_or_nonfinite_guess_is_discarded(device, value, deterministic_algorithms):
    solver = _solver(device)
    boundary = _boundary(solver)
    solver._boundary_previous = (torch.full_like(boundary.position_m, value), 0.001)
    solver._boundary_correction(boundary, timestep_s=0.001)
    assert not solver.last_boundary_solve["previous_guess_used"]
    direct = _solver(device, "zero")
    direct._boundary_correction(boundary, timestep_s=0.001)
    torch.testing.assert_close(solver.velocity, direct.velocity, atol=0, rtol=0)


def test_initialization_does_not_seed_a_physical_timestep(device):
    solver = _solver(device)
    solver.initialize_boundary(_boundary(solver))
    assert solver._boundary_previous is None
    assert not solver.last_boundary_solve["previous_guess_used"]


def test_float32_warm_state_passes_true_current_system_residual(device):
    solver = VorticalFlow(
        (8,) * 3,
        [0] * 3,
        0.002,
        device=device,
        dtype=torch.float32,
        interpolation_kernel="cbs4-3",
        boundary_preconditioner="normal-block-cached",
        boundary_initial_guess="previous-guarded",
        boundary_regularization=1e-3,
        boundary_max_iterations=256,
    )
    boundary = _boundary(solver)
    solver._boundary_correction(boundary, timestep_s=0.001)
    assert solver._boundary_previous is not None
    solver.velocity.zero_()
    solver._boundary_correction(boundary, timestep_s=0.001)
    assert solver.last_boundary_solve["previous_guess_used"]
    assert solver.last_boundary_solve["true_regularized_residual_passed"]
    solver.set_velocity(torch.zeros_like(solver.velocity))
    assert solver._boundary_previous is None


def test_false_warm_convergence_restarts_zero_before_applying_state(
    device, monkeypatch, deterministic_algorithms
):
    solver = _solver(device)
    boundary = _boundary(solver)
    solver._boundary_correction(boundary, timestep_s=0.001)
    solver.velocity.zero_()
    project, calls = solver._project_only, []

    def corrupt_only_warm_true_residual(value):
        calls.append(None)
        result = project(value)
        # The repeated problem's cached solution passes its initial residual
        # test and needs no iterations. Corrupt only the independently checked
        # final residual; a recursive convergence report must not accept it.
        return result + 0.01 if len(calls) == 2 else result

    monkeypatch.setattr(solver, "_project_only", corrupt_only_warm_true_residual)
    solver._boundary_correction(boundary, timestep_s=0.001)
    report = solver.last_boundary_solve
    assert report["previous_guess_used"]
    assert report["previous_guess_restarted_zero"]
    assert report["true_regularized_residual_passed"]
    direct = _solver(device, "zero")
    direct._boundary_correction(boundary, timestep_s=0.001)
    assert report["iterations"] == direct.last_boundary_solve["iterations"]
    torch.testing.assert_close(solver.velocity, direct.velocity, atol=0, rtol=0)


def test_zero_guess_repeat_control_measures_reduction_variation(device, record_property):
    results = {}
    for deterministic in (False, True):
        states, reports = [], []
        with _deterministic_algorithms(deterministic):
            for _ in range(4):
                solver = _solver(device, "zero")
                boundary = _boundary(solver)
                solver._boundary_correction(boundary, timestep_s=0.001)
                states.append(solver.velocity)
                reports.append(solver.last_boundary_solve)
        variation = max(float((state - states[0]).abs().max()) for state in states)
        results[str(deterministic)] = {
            "maximum_velocity_difference_m_s": variation,
            "iterations": [report["iterations"] for report in reports],
        }
        for report in reports:
            assert report["true_regularized_residual_passed"]
        if deterministic or device == "cpu":
            for state in states[1:]:
                torch.testing.assert_close(state, states[0], atol=0, rtol=0)
        else:
            # For A=H P H^T+epsilon I, the grid correction obeys
            # ||P H^T delta_lambda|| <= ||delta_residual||/sqrt(epsilon).
            # Use the measured true-residual budgets, rather than an arbitrary
            # relaxed velocity tolerance, to bound the nondeterministic spread.
            residual_budget = max(report["regularized_residual_rms_m_s"] for report in reports)
            bound = 2 * math.sqrt(boundary.position_m.numel()) * residual_budget
            bound /= math.sqrt(solver.boundary_regularization)
            assert variation <= bound
    record_property("zero_guess_repeats", results)
    print(f"{device} zero-guess repeated-solve control: {results}")


def test_false_recursive_success_replaces_residual_within_original_budget(
    device, monkeypatch, deterministic_algorithms
):
    solver = _solver(device)
    boundary = _boundary(solver)
    prepare, calls = TraceTransfer.prepare_normal_block, []

    def prepare_with_false_recursive_convergence(trace, diagonal, regularization):
        apply = prepare(trace, diagonal, regularization)

        def corrupt_once(residual):
            calls.append(None)
            if len(calls) == 2:
                # Simulate a spuriously vanished recursive residual after one
                # CG update. The true current-operator residual remains large.
                residual.zero_()
            return apply(residual)

        return corrupt_once

    monkeypatch.setattr(
        TraceTransfer, "prepare_normal_block", prepare_with_false_recursive_convergence
    )
    solver._boundary_correction(boundary, timestep_s=0.001)
    report = solver.last_boundary_solve
    assert report["reliable_residual_restarts"] >= 1
    assert report["true_regularized_residual_passed"]
    assert report["iterations"] <= solver.boundary_max_iterations
    direct = _solver(device, "zero")
    direct._boundary_correction(boundary, timestep_s=0.001)
    budget = (
        math.sqrt(boundary.position_m.numel())
        * (
            report["regularized_residual_rms_m_s"]
            + direct.last_boundary_solve["regularized_residual_rms_m_s"]
        )
        / math.sqrt(solver.boundary_regularization)
    )
    assert float((solver.velocity - direct.velocity).norm()) <= budget


def test_exhausted_true_residual_budget_rejects_before_correction(device):
    solver = _solver(device)
    solver.boundary_max_iterations = 1
    original = solver.velocity.clone()
    with pytest.raises(RuntimeError, match="true regularized residual"):
        solver._boundary_correction(_boundary(solver), timestep_s=0.001)
    torch.testing.assert_close(solver.velocity, original, atol=0, rtol=0)
    assert solver._boundary_previous is None


def test_rejected_cfl_attempt_restores_guess_before_retry(device, monkeypatch):
    solver = _solver(device, max_actual_cfl=0.1, max_timestep_s=0.001)
    original = (solver.velocity.new_tensor([17]), 0.001)
    solver._boundary_previous = original
    seen = []

    def trial(timestep, boundary, speed_rate):
        seen.append(solver._boundary_previous)
        solver.velocity = solver.velocity.clone()
        solver._boundary_previous = (solver.velocity.new_tensor([len(seen)]), timestep)
        return (1.0, 1.0) if len(seen) == 1 else (0.0, 0.0)

    monkeypatch.setattr(solver, "_candidate_step", trial)
    result = solver.advance(0.001)
    assert result["substep_boundary_summary"]["cfl_rejected_substeps"] == 1
    assert seen[0] is original and seen[1] is original
    assert solver._boundary_previous is not original


@pytest.mark.parametrize("measured_cfl", [None, 0.1])
def test_failed_interval_restores_input_guess(device, monkeypatch, measured_cfl):
    solver = _solver(device, max_actual_cfl=measured_cfl, max_timestep_s=0.001)
    original = (solver.velocity.new_tensor([17]), 0.001)
    solver._boundary_previous = original

    def trial(timestep, boundary, speed_rate):
        solver.velocity = solver.velocity.clone()
        solver._boundary_previous = (solver.velocity.new_tensor([99]), timestep)
        return 0.0, 0.0

    monkeypatch.setattr(solver, "_candidate_step", trial)
    with pytest.raises(RuntimeError, match="max_substeps"):
        solver.advance(0.002, max_substeps=1)
    assert solver._boundary_previous is original
    assert solver.time_s == 0 and solver.step_count == 0


def test_unknown_initial_guess_rejected():
    with pytest.raises(ValueError, match="initial guess"):
        _solver("cpu", "unknown")
