"""Guard algebra and actual coupled scheduling/history behavior on CPU fixtures."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from cardioforger.coupling.coupled_acceptance import AcceptanceTolerances
from cardioforger.coupling.pressure_globalization import PressureGlobalizationOptions
from cardioforger.coupling.pressure_stopping import (
    PressureStoppingOptions,
    read_decision,
    trial_converged,
)


def guard_inputs():
    mechanics = SimpleNamespace(
        position=torch.ones(4, 3, dtype=torch.float64),
        velocity=torch.zeros(4, 3, dtype=torch.float64),
        acceleration=torch.zeros(4, 3, dtype=torch.float64),
        damping=torch.eye(4, dtype=torch.float64),
    )
    circulation = torch.full((17,), 100.0, dtype=torch.float64)
    circulation[12:16] = 0.5
    return dict(
        pressure=torch.ones(4, dtype=torch.float64),
        mechanics=mechanics,
        circulation=circulation,
        volumes=torch.full((4,), 20.0, dtype=torch.float64),
        residual=torch.full((4,), 1e-8, dtype=torch.float64),
        diagnostics=torch.tensor([1e-9, 0.7], dtype=torch.float64),
        pressure_jacobian=torch.eye(4, dtype=torch.float64),
        tolerances=AcceptanceTolerances(),
    )


def test_predicate_returns_one_boolean_and_uses_configured_acceptance():
    inputs = guard_inputs()
    flag = trial_converged(**inputs)
    assert flag.dtype == torch.bool and flag.ndim == 0 and flag.device.type == "cpu"
    assert read_decision(flag)
    inputs["residual"].fill_(5e-6)
    assert not read_decision(trial_converged(**inputs))
    inputs["tolerances"] = AcceptanceTolerances(cavity_volume_ml=1e-5)
    assert read_decision(trial_converged(**inputs))
    inputs["diagnostics"][0] = 2e-7
    assert not read_decision(trial_converged(**inputs))


@pytest.mark.parametrize(
    "name", ["pressure", "circulation", "volumes", "residual", "diagnostics", "pressure_jacobian"]
)
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_trial_or_retained_pressure_history_cannot_stop(name, bad):
    inputs = guard_inputs()
    inputs[name].flatten()[0] = bad
    assert not read_decision(trial_converged(**inputs))


@pytest.mark.parametrize("name", ["position", "velocity", "acceleration", "damping"])
def test_nonfinite_mechanical_fields_cannot_stop(name):
    inputs = guard_inputs()
    getattr(inputs["mechanics"], name).flatten()[0] = float("nan")
    assert not read_decision(trial_converged(**inputs))


@pytest.mark.parametrize("violation", ["force", "negative_force", "J", "volume", "valve"])
def test_finite_invalid_trial_cannot_stop(violation):
    inputs = guard_inputs()
    if violation == "force":
        inputs["diagnostics"][0] = 1e-6
    elif violation == "negative_force":
        inputs["diagnostics"][0] = -1
    elif violation == "J":
        inputs["diagnostics"][1] = 0
    elif violation == "volume":
        inputs["circulation"][0] = -1
    else:
        inputs["circulation"][12] = 1.01
    assert not read_decision(trial_converged(**inputs))


@pytest.mark.parametrize("mode", ["other", None, True, 1])
def test_unknown_policy_rejected(mode):
    with pytest.raises(ValueError):
        PressureStoppingOptions(mode)


def setup_coupled(monkeypatch, *, enabled=True, shift=1.0, fresh=False, damping=0):
    from test_coupled_startup import fake_heart

    import cardioforger.coupling.coupled as module

    heart = fake_heart(monkeypatch, contact=False)
    state, _ = heart.advance(heart.initial_state())
    state = replace(state, damping_factor=damping)
    heart.pressure_stopping = PressureStoppingOptions("host_guarded" if enabled else "fixed")
    heart.jacobian = None if fresh else torch.eye(4, dtype=torch.float64)
    heart.coupling_iterations = 4
    volumes = heart.circulation.cavity_volumes(state.circulation)
    target = state.pressure_mmhg + shift
    calls = []

    def advance(previous, dt, pressure, **kwargs):
        current = torch.stack(list(pressure.values())) / 133.322
        position = previous.position.clone()
        position[:, 0] = volumes + current - target
        calls.append((previous, kwargs["prepared_dynamics"], current))
        heart.mechanics.last_newton_residuals = torch.full((3,), len(calls), dtype=torch.float64)
        heart.mechanics.last_linear_residuals = torch.full((2,), len(calls), dtype=torch.float64)
        return replace(previous, position=position), torch.tensor([0.0, 1.0], dtype=torch.float64)

    heart.mechanics.advance = advance
    monkeypatch.setattr(module, "cavity_volumes", lambda position, _: position[:, 0] * 1e-6)
    return heart, state, calls, target


@pytest.mark.parametrize("enabled,expected", [(False, 5), (True, 2)])
def test_actual_coupled_dispatch_skips_only_after_certified_trial(monkeypatch, enabled, expected):
    heart, state, calls, target = setup_coupled(monkeypatch, enabled=enabled)
    original_position = state.mechanics.position.clone()
    original_activation = state.activation.values.clone()
    original_circulation = state.circulation.clone()
    result, diagnostics = heart.advance(state)
    assert len(calls) == expected
    torch.testing.assert_close(result.pressure_mmhg, target)
    torch.testing.assert_close(heart.jacobian, torch.eye(4, dtype=torch.float64))
    assert diagnostics[2] < 1e-10
    assert all(c[0] is state.mechanics and c[1] is calls[0][1] for c in calls)
    torch.testing.assert_close(state.mechanics.position, original_position)
    torch.testing.assert_close(state.activation.values, original_activation)
    torch.testing.assert_close(state.circulation, original_circulation)
    torch.testing.assert_close(
        heart.mechanics.last_newton_residuals, torch.full((3,), expected, dtype=torch.float64)
    )
    if enabled:
        assert heart.last_pressure_stopping["decision_reads"] == 2
        assert heart.last_pressure_stopping["scheduled_corrections"] == 1
        assert heart.last_pressure_stopping["skipped_corrections"] == 3
        assert heart.last_pressure_stopping["trial_count"] == 2
    else:
        assert heart.last_pressure_stopping is None
    assert len(heart.last_coupling_residuals) == expected


def test_fresh_compliance_always_retrials_nominal_state_before_stopping(monkeypatch):
    heart, state, calls, target = setup_coupled(monkeypatch, shift=0, fresh=True)
    result, _ = heart.advance(state)
    assert len(calls) == 6  # initial + four perturbations + mandatory nominal retrial
    torch.testing.assert_close(result.pressure_mmhg, target)
    torch.testing.assert_close(
        heart.mechanics.last_linear_residuals, torch.full((2,), 6, dtype=torch.float64)
    )
    assert heart.last_pressure_stopping["fresh_compliance"]
    assert heart.last_pressure_stopping["trial_count"] == 6
    assert heart.last_pressure_stopping["scheduled_corrections"] == 1
    assert heart.last_pressure_stopping["decision_reads"] == 1


def test_final_damped_trial_is_never_skipped(monkeypatch):
    heart, state, calls, target = setup_coupled(monkeypatch, damping=0.5)
    result, diagnostics = heart.advance(state)
    assert len(calls) == 3
    torch.testing.assert_close(result.pressure_mmhg, 0.5 * (state.pressure_mmhg + target))
    assert diagnostics[2] < 1e-10
    assert heart.postdamping_volume_mismatch == pytest.approx(0.5)
    assert heart.last_pressure_stopping["trial_count"] == 3
    torch.testing.assert_close(
        heart.mechanics.last_linear_residuals, torch.full((2,), 3, dtype=torch.float64)
    )


def test_only_one_boolean_is_read_per_outer_decision(monkeypatch):
    import cardioforger.coupling.pressure_stopping as module

    heart, state, *_ = setup_coupled(monkeypatch)
    flags = []
    original = module.read_decision

    def read(flag):
        flags.append(flag)
        assert flag.dtype == torch.bool and flag.ndim == 0
        return original(flag)

    monkeypatch.setattr(module, "read_decision", read)
    heart.advance(state)
    assert len(flags) == heart.last_pressure_stopping["decision_reads"] == 2


def test_actual_coupled_stopping_uses_configured_volume_tolerance(monkeypatch):
    heart, state, calls, _ = setup_coupled(monkeypatch, shift=5e-6)
    heart.acceptance_tolerances = AcceptanceTolerances(cavity_volume_ml=1e-5)
    result, diagnostics = heart.advance(state)
    assert len(calls) == 1
    torch.testing.assert_close(result.pressure_mmhg, state.pressure_mmhg)
    assert 1e-7 < diagnostics[2] < 1e-5
    assert heart.last_pressure_stopping["skipped_corrections"] == 4


def test_invalid_boolean_shape_or_dtype_rejected():
    with pytest.raises(ValueError):
        read_decision(torch.tensor([True]))
    with pytest.raises(ValueError):
        read_decision(torch.tensor(1))


def test_direct_cli_simulation_preflight_precedes_cuda_query(monkeypatch):
    from cardioforger.cli import simulate

    monkeypatch.setattr(torch.cuda, "is_available", lambda: pytest.fail("queried CUDA"))
    with pytest.raises(ValueError, match="Pressure stopping"):
        simulate(
            SimpleNamespace(
                pressure_stopping="unknown", pressure_globalization=False, coupling_iterations=4
            )
        )


def test_unsupported_globalization_fails_before_any_electrical_advance(monkeypatch):
    heart, state, *_ = setup_coupled(monkeypatch)
    heart.pressure_globalization = PressureGlobalizationOptions(enabled=True)
    before = list(heart.electrical_calls)
    with pytest.raises(ValueError, match="globalization"):
        heart.advance(state)
    assert heart.electrical_calls == before


def test_options_preflight_precedes_model_allocation(monkeypatch):
    import cardioforger.coupling.coupled as module

    monkeypatch.setattr(module, "Mechanics", lambda *_a, **_k: pytest.fail("model allocated"))
    with pytest.raises(ValueError, match="globalization"):
        module.CoupledHeart(
            None,
            None,
            None,
            "/unused",
            pressure_stopping=PressureStoppingOptions("host_guarded"),
            pressure_globalization=PressureGlobalizationOptions(enabled=True),
        )


@pytest.mark.parametrize("budget", [0, -1, 1.5, True, None])
def test_invalid_enabled_budget_preflight_precedes_allocation_and_ep(monkeypatch, budget):
    import cardioforger.coupling.coupled as module

    heart, state, *_ = setup_coupled(monkeypatch)
    heart.coupling_iterations = budget
    before = list(heart.electrical_calls)
    with pytest.raises(ValueError, match="correction budget"):
        heart.advance(state)
    assert heart.electrical_calls == before
    monkeypatch.setattr(module, "Mechanics", lambda *_a, **_k: pytest.fail("model allocated"))
    with pytest.raises(ValueError, match="correction budget"):
        module.CoupledHeart(
            None,
            None,
            None,
            "/unused",
            coupling_iterations=budget,
            pressure_stopping=PressureStoppingOptions("host_guarded"),
        )


@pytest.mark.parametrize("fail_all", [False, True, "public"])
def test_actual_public_retry_restores_state_and_keeps_only_retained_trial_traces(
    monkeypatch, fail_all
):
    """``True``: the attempt ladder alone; ``"public"``: ``step()`` with its half-step retry."""
    public = fail_all == "public"
    heart, state, calls, _ = setup_coupled(monkeypatch)
    ep = heart.electrical
    ep.populations = []
    ep.voltage = torch.zeros(4, dtype=torch.float64)
    ep.stretch = torch.ones(4, dtype=torch.float64)
    ep.steps, ep.requested_steps, ep.time_seconds, ep.cg_iterations = 100, 100, 0.001, 32
    ep.stimulation = torch.zeros(4, dtype=torch.float64)
    heart.mechanics.newton_iterations = 4
    heart.mechanics.linear_iterations = 120
    old_report = {"old_accepted_report": True}
    heart.last_pressure_stopping = old_report

    def advance_electrical(dt):
        ep.steps += 100
        ep.requested_steps += 100
        ep.time_seconds += dt
        ep.voltage.add_(1)

    ep.advance = advance_electrical
    advance_mechanical = heart.mechanics.advance

    def advance(*args, **kwargs):
        mechanical, diagnostics = advance_mechanical(*args, **kwargs)
        assert ep.steps == 200, "rejected electrical attempts must not accumulate"
        if fail_all or heart.mechanics.newton_iterations == 4:
            diagnostics[0] = 1e-6
        return mechanical, diagnostics

    heart.mechanics.advance = advance
    if fail_all:
        with pytest.raises(RuntimeError, match="rejected") as raised:
            if public:
                heart.step(state, retry_on_failure=True)
            else:
                heart._step_attempts(state, 0.001, retry_on_failure=True)
        assert ("Half-step retry" in str(raised.value)) == public
        assert ep.steps == 100 and ep.time_seconds == 0.001
        torch.testing.assert_close(ep.voltage, torch.zeros_like(ep.voltage))
        assert heart.last_pressure_stopping is old_report
        # after a half-step retry the evidence is that of the first half step's attempts
        assert [r["trial_count"] for r in heart.last_step_attempt_pressure_stopping] == (
            [9, 13] if public else [5, 9]
        )
    else:
        result = heart.step(state, retry_on_failure=True)
        assert result.time_s == state.time_s + 0.001
        assert ep.steps == 200
        assert heart.last_step_retry_count == 1
        assert [r["trial_count"] for r in heart.last_step_attempt_pressure_stopping] == [5, 2]
        assert [r["scheduled_corrections"] for r in heart.last_step_attempt_pressure_stopping] == [
            4,
            1,
        ]
        assert heart.last_pressure_stopping is heart.last_step_attempt_pressure_stopping[-1]
        torch.testing.assert_close(
            heart.mechanics.last_linear_residuals, torch.full((2,), len(calls), dtype=torch.float64)
        )
    assert heart.mechanics.newton_iterations == 4 and heart.coupling_iterations == 4
