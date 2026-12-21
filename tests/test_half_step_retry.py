"""A step rejected after its attempts is retried once as two half steps; nothing else changes."""

import json
from dataclasses import replace
from types import MethodType

import pytest
import torch
from test_coupled_retry import accepted_state, assert_values_equal, internal_values, retry_heart

from cardioforger.coupling.coupled_acceptance import InterfaceConvergenceError

FULL, HALF = 0.001, 0.0005
REJECTED = [1e-6, 1.0, 0.0, 1e-12, 0.0]  # mechanical residual above the 1e-7 acceptance
ACCEPTED = [1e-12, 1.0, 0.0, 1e-12, 0.0]


def heart_with(kind, *, fail_dts=(FULL,), fail_after=None):
    """retry_heart whose advance fails at the sizes in ``fail_dts`` (``kind``: an interface error
    or a rejected acceptance); with ``fail_after`` the half steps fail from that call on."""
    heart = retry_heart()
    heart.electrical.dt_seconds = 5e-4
    heart.mechanical_dt_seconds, heart.experimental_timestep = FULL, False
    heart.dts, heart.half_calls, heart.fail_dts = [], 0, tuple(fail_dts)
    rebuilt = torch.zeros_like(heart.jacobian)

    def advance(self, state, dt):
        self.dts.append(dt)
        if self.jacobian is None:  # the real solver rebuilds a dropped Jacobian itself
            self.jacobian = rebuilt.clone()
        failing = dt in self.fail_dts
        if dt == HALF:
            self.half_calls += 1
            failing = failing or (fail_after is not None and self.half_calls >= fail_after)
        self.electrical.time_seconds += dt
        self.electrical.voltage.add_(1)
        if failing and kind == "interface":
            raise InterfaceConvergenceError(
                "Coarse fluid/valve interface failed: residual_ml=1",
                diagnostics=REJECTED,
                trial_valid=True,
            )
        self.feedback.assembler.invalid_elements.zero_()
        self.feedback.assembler._mass_initialized = True
        self.last_diagnostics = torch.tensor(REJECTED if failing else ACCEPTED)
        self.postdamping_volume_mismatch = torch.tensor(0.0)
        return replace(state, time_s=state.time_s + dt), self.last_diagnostics

    heart.advance = MethodType(advance, heart)
    return heart


@pytest.mark.parametrize("kind", ["interface", "acceptance"])
def test_rejected_step_is_retried_once_as_two_half_steps(kind):
    heart, state = heart_with(kind), accepted_state()
    before = internal_values(heart)
    result = heart.step(state, retry_on_failure=True)
    full_attempts = heart.dts.index(HALF)
    assert full_attempts >= 1 and set(heart.dts[:full_attempts]) == {FULL}
    assert heart.dts[full_attempts:] == [HALF, HALF]
    assert result.time_s == state.time_s + FULL
    assert heart.electrical.time_seconds == pytest.approx(before["time_seconds"] + FULL)
    # the step size returns to the configured one; the half-size caches are dropped again
    assert heart.mechanical_dt_seconds == FULL and heart.experimental_timestep is False
    assert heart._half_step_active is False and heart.jacobian is None
    event = heart.last_step_half_step
    assert event["outcome"] == "accepted" and event["time_s"] == state.time_s
    assert event["reason"] == (
        "interface_failure" if kind == "interface" else "acceptance_rejected"
    )
    assert event["full_size_attempts"] == full_attempts and len(event["substeps"]) == 2
    report = heart.half_step_report()
    assert (report["retried_steps"], report["failed"]) == (1, 0)
    assert report["events"] == [event]
    # one entry per attempt made, in order: full-size attempts first, then those of each half
    assert len(heart.last_step_attempt_diagnostics) == len(heart.dts)
    assert heart.last_step_retry_count >= full_attempts - 1
    # the next step has the configured size again and is not retried
    heart.fail_dts = ()
    heart.step(result, retry_on_failure=True)
    assert heart.last_step_half_step is None and heart.half_step_report()["retried_steps"] == 1


@pytest.mark.parametrize("kind", ["interface", "acceptance"])
@pytest.mark.parametrize("failing_half", [1, 2])
def test_failed_half_step_stops_with_the_rejection_and_restores_the_accepted_state(
    kind, failing_half
):
    heart = heart_with(kind, fail_after=failing_half)
    state = accepted_state()
    before, jacobian = internal_values(heart), heart.jacobian
    expected = InterfaceConvergenceError if kind == "interface" else RuntimeError
    message = (
        "Coarse fluid/valve interface failed" if kind == "interface" else "Coupled step rejected"
    )
    with pytest.raises(expected, match=message) as raised:
        heart.step(state, retry_on_failure=True)
    assert type(raised.value) is expected  # the named refusal of the unretried step
    assert f"failed at half step {failing_half}" in str(raised.value)
    assert_values_equal(internal_values(heart), before)  # also after an accepted first half
    assert heart.jacobian is jacobian
    assert heart.mechanical_dt_seconds == FULL and heart._half_step_active is False
    report = heart.half_step_report()
    assert (report["retried_steps"], report["failed"]) == (0, 1)
    assert report["events"][0]["outcome"] == f"failed_at_half_step_{failing_half}"
    assert heart.last_step_half_step is None


def test_a_step_without_rejection_makes_the_same_solver_calls_as_before():
    new, old = heart_with("acceptance", fail_dts=()), heart_with("acceptance", fail_dts=())
    state_new, state_old = accepted_state(), accepted_state()
    for _ in range(4):
        state_new = new.step(state_new, retry_on_failure=True)
        state_old = old._step_attempts(state_old, FULL, retry_on_failure=True)
    assert new.dts == old.dts == [FULL] * 4
    assert state_new.time_s == state_old.time_s
    assert_values_equal(internal_values(new), internal_values(old))
    assert new.last_step_half_step is None and not hasattr(new, "half_step_events")
    assert new.half_step_report()["retried_steps"] == 0 and new.half_step_report()["events"] == []
    assert new.mechanical_dt_seconds == FULL and not hasattr(new, "_half_step_active")


@pytest.mark.parametrize(
    ("trial_valid", "diagnostics"),
    [(False, REJECTED), (True, [1e-6, -0.1, 0.0, 1e-12, 0.0]), (True, [float("nan")] * 5)],
)
def test_a_non_retryable_interface_failure_is_not_retried_at_half_size(trial_valid, diagnostics):
    """The ladder refuses an invalid trial, a non-finite or an inverted one: it stays a refusal."""
    heart = heart_with("acceptance", fail_dts=())

    def advance(self, state, dt):
        self.dts.append(dt)
        raise InterfaceConvergenceError(
            "Coarse fluid/valve interface failed", diagnostics=diagnostics, trial_valid=trial_valid
        )

    heart.advance = MethodType(advance, heart)
    with pytest.raises(InterfaceConvergenceError) as raised:
        heart.step(accepted_state(), retry_on_failure=True)
    assert not raised.value.retryable and "half step" not in str(raised.value)
    assert heart.dts == [FULL] and heart.half_step_report()["events"] == []


def test_without_the_retry_option_a_rejected_step_is_not_retried():
    heart = heart_with("acceptance")
    with pytest.raises(RuntimeError, match="Coupled step rejected"):
        heart.step(accepted_state())
    assert heart.dts == [FULL]


def test_hard_stops_and_other_errors_are_not_retried():
    heart = heart_with("acceptance")
    for error in (RuntimeError("Coupled step rejected: hard stop"), ValueError("other")):

        def attempts(self, state, dt, *, retry_on_failure=False, error=error):
            raise error

        heart._step_attempts = MethodType(attempts, heart)
        with pytest.raises(type(error), match=str(error)):
            heart.step(accepted_state(), retry_on_failure=True)
    assert heart.dts == [] and heart.half_step_report()["events"] == []


def test_a_step_that_is_not_an_even_number_of_native_ep_steps_is_not_halved():
    heart = heart_with("acceptance", fail_dts=(0.0003,))
    heart.electrical.dt_seconds = 3e-4  # 0.0003 s is one native step
    heart.mechanical_dt_seconds, heart.experimental_timestep = 0.0003, True
    with pytest.raises(RuntimeError, match="Coupled step rejected") as raised:
        heart.step(accepted_state(), retry_on_failure=True)
    assert type(raised.value) is RuntimeError and "half step" not in str(raised.value)
    assert set(heart.dts) == {0.0003}


def test_the_rule_is_inventoried_but_neither_configurable_nor_part_of_any_identity():
    from cardioforger.core.numerical_policy import (
        numerical_policy_identity,
        numerical_registry,
        resolve_numerical_policy,
    )

    item = next(i for i in numerical_registry() if i.name == "half_step_retry")
    assert (item.group, item.default, item.status, item.choices) == (
        "coupling",
        "once",
        "inventory_only",
        ("once",),
    )
    policy = resolve_numerical_policy("simulate")
    assert policy.groups["coupling"]["half_step_retry"] == "once"
    assert "half_step_retry" not in json.dumps(policy.to_config())  # no selector
    owner = heart_with("acceptance")
    owner.numerical_policy = policy
    assert numerical_policy_identity(owner) is None  # checkpoint identities are unchanged


def test_beat_health_counts_the_retried_steps_and_keeps_old_records_unknown(tmp_path):
    from cardioforger.components.ct_mesh import whole_model

    def row(time_s, **extra):
        return {
            "time_s": time_s,
            "solver_retry_count": 0,
            "invalid_deformation_cells": 0,
            "mechanical_relative_residual": 1e-9,
            "minimum_jacobian": 0.5,
            "wall_seconds": 1.0,
            **extra,
        }

    rows = [row(0.001), row(0.002, solver_retry_count=2, half_step_retry={"outcome": "accepted"})]
    recorded, old = tmp_path / "recorded.json", tmp_path / "old.json"
    recorded.write_text(json.dumps({"steps": rows, "half_step_retry": {"retried_steps": 1}}))
    old.write_text(json.dumps({"steps": rows}))
    beat = whole_model.beat_health(recorded, 2, 1.0, 1)["beat1"]
    assert (beat["half_step_retries"], beat["half_step_retries_s"]) == (1, [0.002])
    unknown = whole_model.beat_health(old, 2, 1.0, 1)["beat1"]
    assert unknown["half_step_retries"] is None and unknown["half_step_retries_s"] is None


def test_preflight_log_and_chain_table_show_the_retried_steps(tmp_path):
    from cardioforger.components.ct_mesh import cohort_chain, pipeline

    log = tmp_path / "simulate.log"
    log.write_text(
        "\n".join(
            json.dumps(r)
            for r in (
                {"time_s": 0.001, "solver_retry_count": 0, "minimum_jacobian": 0.5},
                {
                    "time_s": 0.002,
                    "solver_retry_count": 2,
                    "minimum_jacobian": 0.5,
                    "half_step_retry": {"outcome": "accepted"},
                },
            )
        )
    )
    outcome = pipeline.parse_simulate_log(log, 0.002)
    assert outcome["half_step_retried_steps"] == 1
    assert outcome["half_step_retried_steps_s"] == [0.002]
    assert cohort_chain._half_steps(
        {"beat": {"half_step_retries": 2, "half_step_retries_s": [0.2, 0.3]}}
    ) == ("2 (0.200, 0.300 s)")
    assert cohort_chain._half_steps({"beat": {"half_step_retries": 0}}) == "0"
    assert cohort_chain._half_steps({"beat": {"half_step_retries": None}}) == "unknown"
