"""Pressure-only retries retain acceptance, rollback and the conservative fallback."""

from types import MethodType

import pytest
import torch
from test_coupled_retry import (
    accepted_state,
    assert_values_equal,
    internal_values,
    retry_heart,
)

from cardioforger.coupling.coupled_acceptance import AcceptanceTolerances
from cardioforger.coupling.retry_policy import RetryController


def pressure_retry_heart(outcomes):
    heart = retry_heart()
    heart.retry_policy = "pressure_first"
    original = heart.advance
    outcomes = iter(outcomes)

    def advance(self, state, dt):
        candidate, _ = original(state, dt)
        outcome = next(outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        self.last_diagnostics = torch.tensor(outcome, dtype=torch.float64)
        return candidate, self.last_diagnostics

    heart.advance = MethodType(advance, heart)
    return heart


PRESSURE_FAILURE = [1e-9, 0.8, 1e-5, 1e-12, 10.0]
SUCCESS = [1e-9, 0.8, 1e-9, 1e-12, 10.0]


def test_pressure_only_retry_keeps_other_work_and_commits_one_interval():
    heart = pressure_retry_heart([PRESSURE_FAILURE, SUCCESS])
    state = accepted_state()
    before, configured = internal_values(heart), heart.solver_budgets()
    result = heart.step(state, retry_on_failure=True)
    assert result.time_s == state.time_s + 0.001
    assert heart.last_step_attempt_strategies == ["configured", "pressure_only"]
    for key in ("newton", "bicgstab", "electrical_pcg"):
        assert heart.last_step_solver_budgets[key] == configured[key]
    assert heart.last_step_solver_budgets["pressure_coupling"] == 8
    assert heart.electrical.steps == before["steps"] + 100
    assert heart.solver_budgets() == configured
    for steps, ionic, matches, jacobian, _ in heart.attempt_starts:
        assert steps == before["steps"]
        assert torch.equal(ionic, before["states"][0])
        assert torch.equal(matches, before["contact_matches"])
        assert torch.equal(jacobian, before["jacobian"])


@pytest.mark.parametrize("outcome", (SUCCESS, PRESSURE_FAILURE, ValueError("trial failure")))
def test_targeted_failure_restores_before_conservative_and_on_final_failure(outcome):
    heart = pressure_retry_heart([PRESSURE_FAILURE, PRESSURE_FAILURE, outcome])
    before, configured = internal_values(heart), heart.solver_budgets()
    if outcome == SUCCESS:
        heart.step(accepted_state(), retry_on_failure=True)
        assert heart.electrical.steps == before["steps"] + 100
    else:
        error = ValueError if isinstance(outcome, Exception) else RuntimeError
        # the ladder alone; the half-step retry after a final rejection: test_half_step_retry
        with pytest.raises(error):
            heart._step_attempts(accepted_state(), 0.001, retry_on_failure=True)
        assert_values_equal(internal_values(heart), before)
    assert heart.last_step_attempt_strategies == ["configured", "pressure_only", "conservative"]
    assert heart.last_step_solver_budgets["newton"] == 6
    assert heart.last_step_solver_budgets["bicgstab"] == 240
    assert heart.last_step_solver_budgets["electrical_pcg"] == 32
    assert heart.last_step_retry_count == 2
    assert heart.solver_budgets() == configured
    for steps, ionic, matches, jacobian, _ in heart.attempt_starts:
        assert steps == before["steps"]
        assert torch.equal(ionic, before["states"][0])
        assert torch.equal(matches, before["contact_matches"])
        assert torch.equal(jacobian, before["jacobian"])


@pytest.mark.parametrize(("slot", "value"), [(0, 1e-4), (1, -0.1), (3, 1e-8), (4, float("nan"))])
def test_other_failed_guards_skip_targeted_and_keep_original_attempt_limit(slot, value):
    failure = PRESSURE_FAILURE.copy()
    failure[slot] = value
    heart = pressure_retry_heart([failure, failure])
    before = internal_values(heart)
    with pytest.raises(RuntimeError):  # the ladder alone, as above
        heart._step_attempts(accepted_state(), 0.001, retry_on_failure=True)
    assert heart.last_step_attempt_strategies == ["configured", "conservative"]
    assert_values_equal(internal_values(heart), before)


@pytest.mark.parametrize("flag", ["physical_ok", "feedback_ok", "rebuild_requested", "at_cap"])
def test_controller_avoids_unsafe_or_redundant_pressure_only_retry(flag):
    configured = retry_heart().solver_budgets()
    kwargs = {"physical_ok": True, "feedback_ok": True, "rebuild_requested": False}
    if flag == "at_cap":
        configured["pressure_coupling"] = 8
    else:
        kwargs[flag] = not kwargs[flag]
    controller = RetryController(configured, "pressure_first")
    strategy, _ = controller.next_budgets(PRESSURE_FAILURE, AcceptanceTolerances(), **kwargs)
    assert strategy == "conservative"
    assert controller.next_budgets(PRESSURE_FAILURE, AcceptanceTolerances(), **kwargs) is None


def test_pressure_policy_never_enables_retry_implicitly():
    heart = pressure_retry_heart([PRESSURE_FAILURE])
    with pytest.raises(RuntimeError):
        heart.step(accepted_state())
    assert heart.last_step_attempt_strategies == ["configured"]


def test_unknown_policy_fails_before_state_mutation():
    heart = retry_heart()
    heart.retry_policy = "unknown"
    before = internal_values(heart)
    with pytest.raises(ValueError, match="Retry policy"):
        heart.step(accepted_state(), retry_on_failure=True)
    assert_values_equal(internal_values(heart), before)
    assert not heart.attempt_starts


def reuse_heart(outcomes):
    heart = pressure_retry_heart(outcomes)
    heart.retry_policy = "pressure_first_reuse"
    heart.suffix_starts = []

    def suffix(self, state, dt):
        # The simple retry fixture combines EP/mechanics mutations. Retain only
        # its mechanical/contact/Jacobian effects to model a suffix trial.
        self.suffix_starts.append(internal_values(self))
        electrical = self._electrical_snapshot()
        try:
            return self.advance(state, dt)
        finally:
            electrical.restore()

    heart._advance_with_current_electrical = MethodType(suffix, heart)
    return heart


@pytest.mark.parametrize("final", (SUCCESS, PRESSURE_FAILURE, ValueError("suffix failure")))
def test_reuse_snapshot_commits_once_or_falls_back_from_original_state(final):
    outcomes = (
        [PRESSURE_FAILURE, SUCCESS]
        if final == SUCCESS
        else [PRESSURE_FAILURE, PRESSURE_FAILURE, final]
    )
    heart = reuse_heart(outcomes)
    before, configured = internal_values(heart), heart.solver_budgets()
    if final == SUCCESS:
        heart.step(accepted_state(), retry_on_failure=True)
        assert heart.last_step_attempt_strategies == ["configured", "pressure_only_reuse"]
        assert heart.electrical.steps == before["steps"] + 100
        assert torch.equal(heart.electrical.voltage, before["ep_voltage"] + 1)
    else:
        error = ValueError if isinstance(final, Exception) else RuntimeError
        with pytest.raises(error):  # the ladder alone, as above
            heart._step_attempts(accepted_state(), 0.001, retry_on_failure=True)
        assert heart.last_step_attempt_strategies == [
            "configured",
            "pressure_only_reuse",
            "conservative",
        ]
        assert_values_equal(internal_values(heart), before)
        conservative_start = heart.attempt_starts[-1]
        assert conservative_start[0] == before["steps"]
        assert torch.equal(conservative_start[1], before["states"][0])
    cached = heart.suffix_starts[0]
    assert cached["steps"] == before["steps"] + 100
    assert cached["time_seconds"] == before["time_seconds"] + 0.001
    for name in ("ep_voltage", "ep_stretch", "calcium", "mass", "diagonal", "left", "right"):
        assert torch.equal(cached[name], before[name] + 1), name
    assert cached["feedback_initialized"]
    assert torch.equal(cached["feedback_stiffness"], before["feedback_stiffness"] + 1)
    assert torch.equal(cached["jacobian"], before["jacobian"])
    assert torch.equal(cached["contact_matches"], before["contact_matches"])
    assert cached["contact_alpha"] == before["contact_alpha"]
    assert heart.solver_budgets() == configured


def test_reuse_cache_cannot_skip_electrical_work_in_the_next_public_step():
    heart = reuse_heart([PRESSURE_FAILURE, SUCCESS, SUCCESS])
    state = accepted_state()
    before = internal_values(heart)
    first = heart.step(state, retry_on_failure=True)
    # The toy integrator adds one to every gate; reset those toy gates so
    # another interval can remain admissible while clocks continue unchanged.
    for _, population in heart.electrical.populations:
        population.state.zero_()
    second = heart.step(first, retry_on_failure=True)
    assert second.time_s == pytest.approx(state.time_s + 0.002)
    assert heart.electrical.steps == before["steps"] + 200
    assert heart.electrical.time_seconds == pytest.approx(before["time_seconds"] + 0.002)
    assert len(heart.suffix_starts) == 1
    assert heart.last_step_attempt_strategies == ["configured"]


def test_reuse_cache_allocation_failure_restores_accepted_physical_state():
    heart = reuse_heart([PRESSURE_FAILURE])
    before, configured = internal_values(heart), heart.solver_budgets()

    def failed_cache():
        raise RuntimeError("cache allocation failed")

    heart._electrical_snapshot = failed_cache
    with pytest.raises(RuntimeError, match="cache allocation failed"):
        heart.step(accepted_state(), retry_on_failure=True)
    assert_values_equal(internal_values(heart), before)
    assert heart.solver_budgets() == configured


def test_actual_coupled_suffix_recomputes_mechanics_but_leaves_ep_unchanged(monkeypatch):
    from test_coupled_startup import fake_heart

    heart = fake_heart(monkeypatch)
    initial = heart.initial_state()
    expected, diagnostics = heart.advance(initial)
    mechanical_calls, electrical_calls = len(heart.mechanical_calls), len(heart.electrical_calls)
    actual, reused_diagnostics = heart._advance_with_current_electrical(initial, 0.001)
    assert len(heart.mechanical_calls) == mechanical_calls + 1
    assert len(heart.electrical_calls) == electrical_calls
    torch.testing.assert_close(actual.mechanics.position, expected.mechanics.position)
    torch.testing.assert_close(actual.activation.values, expected.activation.values)
    torch.testing.assert_close(actual.circulation, expected.circulation)
    torch.testing.assert_close(reused_diagnostics, diagnostics)
    with pytest.raises(ValueError, match=r"timestep|coupling"):
        heart._advance_with_current_electrical(initial, 0.002)
