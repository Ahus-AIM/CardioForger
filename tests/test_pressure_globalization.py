"""Independent small nonlinear roots exercise bounded pressure globalization."""

from dataclasses import replace

import pytest
import torch

from cardioforger.coupling.pressure_globalization import (
    PRESSURE_GLOBALIZATION_LABELS,
    PressureGlobalizationOptions,
    safeguarded_pressure_solve,
)
from cardioforger.mechanics.fem import MechanicalState


def problem(function, pressure, *, invalid=None):
    history = MechanicalState(
        torch.zeros((4, 3), dtype=torch.float64),
        torch.zeros((4, 3), dtype=torch.float64),
        torch.zeros((4, 3), dtype=torch.float64),
        damping=torch.eye(3, dtype=torch.float64),
    )
    circulation_history = torch.arange(17, dtype=torch.float64)
    calls = []

    def trial(p):
        calls.append((p.clone(), history, circulation_history))
        mechanical = replace(
            history,
            position=history.position + p[:, None],
            velocity=history.velocity + 2 * p[:, None],
            acceleration=history.acceleration + 3 * p[:, None],
        )
        result = (
            mechanical,
            circulation_history + p.sum(),
            function(p),
            torch.tensor([1e-12, 1.0], dtype=torch.float64),
        )
        return invalid(p, result) if invalid is not None else result

    return trial, trial(pressure), calls, history, circulation_history


def solve(function, pressure, jacobian, iterations, *, options=None, invalid=None, **kwargs):
    trial, initial, calls, history, circulation = problem(function, pressure, invalid=invalid)
    result = safeguarded_pressure_solve(
        trial,
        pressure,
        initial,
        jacobian,
        iterations,
        options=options or PressureGlobalizationOptions(enabled=True),
        **kwargs,
    )
    counts = dict(zip(PRESSURE_GLOBALIZATION_LABELS, result.diagnostics.tolist(), strict=True))
    return result, counts, calls, history, circulation


def test_nonlinear_overshoot_backtracks_without_committing_bad_physical_states():
    pressure = torch.tensor([0.1, 0.0, 0.0, 0.0], dtype=torch.float64)
    jacobian = torch.diag(torch.tensor([0.03, 1, 1, 1], dtype=torch.float64))

    def residual(p):
        return torch.stack((p[0] ** 3 - 1, *p[1:]))

    remembered = []
    result, counts, calls, history, circulation = solve(
        residual, pressure, jacobian, 5, remember=lambda state: remembered.append(state.position)
    )
    assert counts["rejected_trials"] == 4
    assert counts["accepted_corrections"] == 1
    assert len(calls) == 6  # Initial solve + exactly one candidate per outer iteration.
    assert result.pressure[0] == pytest.approx(0.725)
    for rejected in remembered[:4]:
        torch.testing.assert_close(rejected[:, 0], pressure)
    assert result.residual.abs().max() < residual(pressure).abs().max()
    assert torch.equal(history.position, torch.zeros_like(history.position))
    assert torch.equal(circulation, torch.arange(17, dtype=torch.float64))
    assert all(call[1] is history and call[2] is circulation for call in calls)
    torch.testing.assert_close(pressure, torch.tensor([0.1, 0, 0, 0], dtype=torch.float64))


def test_increment_bound_allows_negative_gauge_pressure():
    pressure = torch.tensor([-20.0, 0, 0, 0], dtype=torch.float64)
    target = torch.tensor([-25.0, 0, 0, 0], dtype=torch.float64)
    result, counts, *_ = solve(
        lambda p: p - target,
        pressure,
        torch.eye(4, dtype=torch.float64),
        1,
        options=PressureGlobalizationOptions(enabled=True, max_increment_mmhg=2),
    )
    torch.testing.assert_close(result.pressure, torch.tensor([-22.0, 0, 0, 0], dtype=torch.float64))
    assert (result.pressure - pressure).norm() == 2
    assert counts["bounded_increments"] == 1


@pytest.mark.parametrize("fault", ("inverted", "position", "circulation", "force"))
def test_invalid_candidate_is_rejected_then_shorter_step_can_succeed(fault):
    pressure = torch.zeros(4, dtype=torch.float64)
    target = torch.tensor([2.0, 0, 0, 0], dtype=torch.float64)

    def invalid(p, trial):
        mechanical, circulation, residual, diagnostics = trial
        if p[0] > 1.5:  # Synthetic physical-domain boundary, independent of the controller.
            if fault == "inverted":
                diagnostics[1] = -1
            elif fault == "position":
                mechanical.position[0, 0] = float("nan")
            elif fault == "circulation":
                circulation[0] = float("inf")
            else:
                diagnostics[0] = 1e-4
        return mechanical, circulation, residual, diagnostics

    result, counts, *_ = solve(
        lambda p: p - target, pressure, torch.eye(4, dtype=torch.float64), 2, invalid=invalid
    )
    assert counts["rejected_trials"] == 1
    assert counts["accepted_corrections"] == 1
    assert result.pressure[0] == 1
    assert torch.isfinite(result.mechanical.position).all()
    assert torch.isfinite(result.circulation).all()
    assert result.mechanical_diagnostics[1] > 0


@pytest.mark.parametrize("bad_matrix", ("singular", "nonfinite", "ill_conditioned"))
def test_unusable_compliance_retains_last_state_and_requests_outer_rebuild(bad_matrix):
    pressure = torch.zeros(4, dtype=torch.float64)
    matrix = torch.eye(4, dtype=torch.float64)
    matrix[0, 0] = {"singular": 0, "nonfinite": float("nan"), "ill_conditioned": 1e-12}[bad_matrix]
    result, counts, calls, *_ = solve(lambda p: p - 1, pressure, matrix, 3)
    torch.testing.assert_close(result.pressure, pressure)
    torch.testing.assert_close(
        result.residual_history, torch.full((4, 4), -1.0, dtype=torch.float64)
    )
    assert counts["invalid_systems"] == 3
    assert counts["accepted_corrections"] == 0
    assert counts["rebuild_requested"] == 1
    assert len(calls) == 4
    assert torch.isfinite(result.mechanical.position).all()


def test_only_accepted_secants_update_broyden_and_bad_update_is_discarded():
    pressure = torch.tensor([1.0, 0, 0, 0], dtype=torch.float64)

    def quadratic(p):
        return torch.stack((p[0].square() - 2, *p[1:]))

    matrix = torch.diag(torch.tensor([2.0, 1, 1, 1], dtype=torch.float64))
    result, counts, *_ = solve(quadratic, pressure, matrix, 1)
    assert result.pressure[0] == 1.5
    assert result.jacobian[0, 0] == 2.5  # Exact secant slope on [1, 1.5].
    assert matrix[0, 0] == 2
    assert counts["rejected_jacobian_updates"] == 0

    def nearly_flat(p):
        return torch.stack((-1 + 0.001 * p[0], *p[1:]))

    matrix = torch.eye(4, dtype=torch.float64)
    result, counts, *_ = solve(
        nearly_flat,
        torch.zeros(4, dtype=torch.float64),
        matrix,
        1,
        options=PressureGlobalizationOptions(enabled=True, max_condition=1000),
    )
    assert result.pressure[0] == 1
    torch.testing.assert_close(result.jacobian, matrix)
    assert counts["accepted_corrections"] == 1
    assert counts["rejected_jacobian_updates"] == 1
    assert counts["rebuild_requested"] == 1


def test_converged_root_cannot_drift_or_poison_compliance_with_zero_secants():
    pressure = torch.ones(4, dtype=torch.float64)
    matrix = torch.eye(4, dtype=torch.float64)
    result, counts, *_ = solve(lambda p: p - 1, pressure, matrix, 4)
    torch.testing.assert_close(result.pressure, pressure)
    torch.testing.assert_close(result.jacobian, matrix)
    assert counts["accepted_corrections"] == counts["rejected_trials"] == 0
    assert counts["rebuild_requested"] == 0


def test_flat_response_is_rejected_even_when_bounded_armijo_factor_rounds_to_one():
    pressure = torch.zeros(4, dtype=torch.float64)
    matrix = 1e-20 * torch.eye(4, dtype=torch.float64)
    result, counts, *_ = solve(lambda p: -torch.ones_like(p), pressure, matrix, 2)
    torch.testing.assert_close(result.pressure, pressure)
    torch.testing.assert_close(result.jacobian, matrix)
    assert counts["accepted_corrections"] == 0
    assert counts["rejected_trials"] == 2
    assert counts["rebuild_requested"] == 1


@pytest.mark.parametrize(
    "arguments",
    (
        {"max_increment_mmhg": 0},
        {"max_condition": 3},
        {"shrink_factor": 1},
        {"sufficient_decrease": float("nan")},
        {"enabled": 1},
    ),
)
def test_invalid_options_fail_before_any_trials(arguments):
    with pytest.raises(ValueError):
        PressureGlobalizationOptions(**arguments)


@pytest.mark.parametrize("warm_start", (False, True))
def test_coupled_integration_retains_rejected_trial_and_same_accepted_histories(
    monkeypatch, warm_start
):
    from test_coupled_startup import fake_heart

    import cardioforger.coupling.coupled as module

    heart = fake_heart(monkeypatch)
    state, _ = heart.advance(heart.initial_state())
    state = replace(state, damping_factor=0)
    heart.pressure_globalization = PressureGlobalizationOptions(enabled=True)
    heart.pressure_trial_warm_start = warm_start
    heart.coupling_iterations = 2
    heart.jacobian = -torch.eye(4, dtype=torch.float64)  # Wrong sign cannot improve the root.
    root_volumes = heart.circulation.cavity_volumes(state.circulation)
    target = state.pressure_mmhg + 1
    calls = []
    newton_storage = torch.empty(3, dtype=torch.float64)
    linear_storage = torch.empty(2, dtype=torch.float64)
    heart.mechanics.linear_solves_total = torch.zeros((), dtype=torch.int64)

    def advance(previous, dt, pressure, **kwargs):
        p = torch.stack(list(pressure.values())) / 133.322
        position = previous.position.clone()
        position[:, 0] = root_volumes + p - target
        calls.append((previous, kwargs["prepared_dynamics"], p, kwargs.get("initial_position")))
        # Reuse storage to ensure captured traces cannot alias the next trial.
        newton_storage.fill_(len(calls))
        linear_storage.fill_(10 * len(calls))
        heart.mechanics.last_newton_residuals = newton_storage
        heart.mechanics.last_linear_residuals = linear_storage
        heart.mechanics.last_linear_forcing_terms = None
        heart.mechanics.last_newton_globalization = {
            "factors": torch.full((2,), len(calls), dtype=torch.float64),
            "residual_evaluations": 7,
        }
        heart.mechanics.linear_solves_total.add_(1)
        return replace(previous, position=position), torch.tensor([0.0, 1.0], dtype=torch.float64)

    heart.mechanics.advance = advance
    monkeypatch.setattr(module, "cavity_volumes", lambda position, surfaces: position[:, 0] * 1e-6)
    original_position = state.mechanics.position.clone()
    original_circulation = state.circulation.clone()
    original_activation = state.activation.values.clone()
    result, diagnostics = heart.advance(state)
    torch.testing.assert_close(result.pressure_mmhg, state.pressure_mmhg)
    torch.testing.assert_close(result.mechanics.position[:, 0], root_volumes - 1)
    assert diagnostics[2] == pytest.approx(1.0)
    assert len(calls) == 3
    assert all(call[0] is state.mechanics and call[1] is calls[0][1] for call in calls)
    assert calls[0][3] is None
    for call in calls[1:]:
        if warm_start:
            # The rejected candidate must not become the next Newton seed.
            torch.testing.assert_close(call[3][:, 0], root_volumes - 1)
        else:
            assert call[3] is None
    torch.testing.assert_close(state.mechanics.position, original_position)
    torch.testing.assert_close(state.circulation, original_circulation)
    torch.testing.assert_close(state.activation.values, original_activation)
    assert heart.last_pressure_globalization[1] == 2
    assert heart.last_pressure_globalization[-1] == 1
    torch.testing.assert_close(
        heart.mechanics.last_newton_residuals, torch.ones_like(newton_storage)
    )
    torch.testing.assert_close(
        heart.mechanics.last_linear_residuals, torch.full_like(linear_storage, 10)
    )
    assert heart.mechanics.last_linear_forcing_terms is None
    torch.testing.assert_close(
        heart.mechanics.last_newton_globalization["factors"], torch.ones(2, dtype=torch.float64)
    )
    assert heart.mechanics.linear_solves_total == 3, "rejected work stays in timing/work counters"


@pytest.mark.parametrize("fresh_compliance", (False, True))
def test_selected_traces_exclude_fd_and_identical_position_inactive_trials(
    monkeypatch, fresh_compliance
):
    from test_coupled_startup import fake_heart

    import cardioforger.coupling.coupled as module

    heart = fake_heart(monkeypatch)
    state, _ = heart.advance(heart.initial_state())
    state = replace(state, damping_factor=0)
    heart.pressure_globalization = PressureGlobalizationOptions(enabled=True)
    heart.jacobian = None if fresh_compliance else torch.eye(4, dtype=torch.float64)
    heart.coupling_iterations = 2
    volumes = heart.circulation.cavity_volumes(state.circulation)
    target = state.pressure_mmhg + (0 if fresh_compliance else 1)
    positions = []

    def advance(previous, dt, pressure, **kwargs):
        p = torch.stack(list(pressure.values())) / 133.322
        position = previous.position.clone()
        position[:, 0] = volumes + p - target
        positions.append(position.clone())
        heart.mechanics.last_newton_residuals = torch.full(
            (3,), len(positions), dtype=torch.float64
        )
        heart.mechanics.last_linear_residuals = torch.full(
            (2,), len(positions), dtype=torch.float64
        )
        heart.mechanics.last_linear_forcing_terms = torch.full(
            (2,), 0.01 * len(positions), dtype=torch.float64
        )
        heart.mechanics.last_linear_relative_residual = torch.tensor(float(len(positions)))
        return replace(previous, position=position), torch.tensor([0.0, 1.0], dtype=torch.float64)

    heart.mechanics.advance = advance
    monkeypatch.setattr(module, "cavity_volumes", lambda position, surfaces: position[:, 0] * 1e-6)
    result, _ = heart.advance(state)
    selected = 1 if fresh_compliance else 2
    assert len(positions) == (7 if fresh_compliance else 3)
    torch.testing.assert_close(positions[-1], positions[selected - 1], atol=1e-12, rtol=0)
    torch.testing.assert_close(result.mechanics.position, positions[selected - 1])
    torch.testing.assert_close(
        heart.mechanics.last_newton_residuals, torch.full((3,), selected, dtype=torch.float64)
    )
    torch.testing.assert_close(
        heart.mechanics.last_linear_residuals, torch.full((2,), selected, dtype=torch.float64)
    )
    torch.testing.assert_close(
        heart.mechanics.last_linear_forcing_terms,
        torch.full((2,), 0.01 * selected, dtype=torch.float64),
    )
    assert heart.mechanics.last_linear_relative_residual == selected


@pytest.mark.parametrize("mechanical_tolerance", (1e-7, 1e-3))
def test_trial_mechanical_convergence_uses_configured_tolerance(mechanical_tolerance):
    pressure = torch.zeros(4, dtype=torch.float64)

    def finite_but_inexact(p, trial):
        trial[3][0] = 1e-4
        return trial

    result, counts, *_ = solve(
        lambda p: p - 1,
        pressure,
        torch.eye(4, dtype=torch.float64),
        1,
        invalid=finite_but_inexact,
        mechanical_tolerance=mechanical_tolerance,
    )
    if mechanical_tolerance == 1e-7:
        torch.testing.assert_close(result.pressure, pressure)
        assert counts["rebuild_requested"] == 1
    else:
        torch.testing.assert_close(result.pressure, torch.ones(4, dtype=torch.float64))
        assert counts["rebuild_requested"] == 0


@pytest.mark.parametrize("fail_both", (False, True, "public"))
def test_public_retry_restores_pressure_search_history_but_keeps_attempt_evidence(fail_both):
    """``True``: the attempt ladder alone; ``"public"``: ``step()``, whose half-step retry follows
    the exhausted ladder and ends with the same refusal and the same restored histories."""
    from types import MethodType

    from test_coupled_retry import accepted_state, retry_heart

    public = fail_both == "public"
    heart = retry_heart(fail_both=bool(fail_both))
    heart.electrical.dt_seconds = 5e-4
    heart.pressure_globalization = PressureGlobalizationOptions(enabled=True)
    before = torch.arange(len(PRESSURE_GLOBALIZATION_LABELS), dtype=torch.float64)
    heart.last_pressure_globalization = before
    newton_before = torch.tensor([9.0, 8.0, 7.0])
    linear_before = torch.tensor([0.1, 0.01])
    heart.mechanics.last_newton_residuals = newton_before
    heart.mechanics.last_linear_residuals = linear_before
    original_advance = heart.advance

    def advance(self, state, dt):
        result = original_advance(state, dt)
        self.last_pressure_globalization = torch.full_like(before, len(self.attempt_starts))
        self.mechanics.last_newton_residuals = torch.full_like(
            newton_before, len(self.attempt_starts)
        )
        self.mechanics.last_linear_residuals = torch.full_like(
            linear_before, len(self.attempt_starts)
        )
        # This fixture tests trace rollback only, without requesting a fresh J.
        self.last_pressure_globalization[-1] = 0
        return result

    heart.advance = MethodType(advance, heart)
    if fail_both:
        with pytest.raises(RuntimeError, match="Internal histories restored") as raised:
            if public:
                heart.step(accepted_state(), retry_on_failure=True)
            else:
                heart._step_attempts(accepted_state(), 0.001, retry_on_failure=True)
        assert ("Half-step retry" in str(raised.value)) == public
        assert heart.last_pressure_globalization is before
        torch.testing.assert_close(before, torch.arange(len(before), dtype=torch.float64))
        assert heart.mechanics.last_newton_residuals is newton_before
        assert heart.mechanics.last_linear_residuals is linear_before
        torch.testing.assert_close(newton_before, torch.tensor([9.0, 8.0, 7.0]))
        torch.testing.assert_close(linear_before, torch.tensor([0.1, 0.01]))
    else:
        heart.step(accepted_state(), retry_on_failure=True)
        expected = torch.full_like(before, 2)
        expected[-1] = 0
        torch.testing.assert_close(heart.last_pressure_globalization, expected)
        torch.testing.assert_close(
            heart.mechanics.last_newton_residuals, torch.full_like(newton_before, 2)
        )
        torch.testing.assert_close(
            heart.mechanics.last_linear_residuals, torch.full_like(linear_before, 2)
        )
    # the attempt evidence of the step stays (after a half-step retry: that of its first half step)
    assert [
        row["accepted_corrections"] for row in heart.last_step_attempt_pressure_globalization
    ] == ([3, 4] if public else [1, 2])


def test_solver_reporting_records_predictor_with_newton_globalization():
    from test_coupled_retry import retry_heart

    from cardioforger.solvers.newton_options import NewtonSolveOptions

    heart = retry_heart()
    heart.mechanics.newton_solve_options = NewtonSolveOptions(globalization="backtracking")
    assert heart.solver_budgets()["newton_solve_options"]["globalization"] == "backtracking"


@pytest.mark.parametrize("fail_both", (False, True, "public"))
def test_public_retry_rebuilds_requested_compliance_after_restoring_physical_state(fail_both):
    """``True``: the attempt ladder alone; ``"public"``: ``step()`` with its half-step retry."""
    from types import MethodType

    from test_coupled_retry import accepted_state, retry_heart

    public = fail_both == "public"
    heart = retry_heart(fail_both=bool(fail_both))
    heart.electrical.dt_seconds = 5e-4
    heart.pressure_globalization = PressureGlobalizationOptions(enabled=True)
    original_jacobian = heart.jacobian = torch.zeros((4, 4), dtype=torch.float64)
    original_steps = heart.electrical.steps
    original_advance = heart.advance
    fresh = []

    def advance(self, state, dt):
        fresh.append(self.jacobian is None)
        if self.jacobian is None:
            # Simulate the existing four-perturbation branch rebuilding compliance.
            assert self.electrical.steps == original_steps
            self.jacobian = torch.eye(4, dtype=torch.float64)
        result, diagnostics = original_advance(state, dt)
        self.last_pressure_globalization = torch.tensor(
            [0, 4, 4, 0, 0, float("inf"), 1], dtype=torch.float64
        )
        return result, diagnostics

    heart.advance = MethodType(advance, heart)
    if fail_both:
        with pytest.raises(RuntimeError, match="Internal histories restored"):
            if public:
                heart.step(accepted_state(), retry_on_failure=True)
            else:
                heart._step_attempts(accepted_state(), 0.001, retry_on_failure=True)
        assert heart.jacobian is original_jacobian
        torch.testing.assert_close(heart.jacobian, torch.zeros_like(original_jacobian))
        assert heart.electrical.steps == original_steps
    else:
        heart.step(accepted_state(), retry_on_failure=True)
        assert heart.jacobian is not original_jacobian
        assert heart.electrical.steps == original_steps + 100
    # the public path: the ladder, then the ladder of the first half step (Jacobian dropped)
    assert fresh == ([False, True, True, True] if public else [False, True])
    assert heart.last_step_retry_rebuilt_compliance
    assert [row["fresh_compliance"] for row in heart.last_step_attempt_pressure_globalization] == [
        False,
        True,
    ]
    assert heart.last_step_attempt_pressure_globalization[0]["maximum_condition_bound"] is None
