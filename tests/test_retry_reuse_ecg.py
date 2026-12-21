"""ECG transactions across reused EP work and conservative retry fallback."""

from dataclasses import replace
from types import MethodType

import pytest
import torch
from test_coupled_retry import (
    accepted_state,
    assert_values_equal,
    internal_values,
    retry_heart,
)
from test_ecg_physics import fixture
from test_ecg_recorder import options, projector

from cardioforger.ecg.recorder import ECGRecorder, record_accepted_step, ticks
from cardioforger.electrical.electrophysiology import Electrophysiology

FAILURE = [1e-9, 0.8, 1e-5, 1e-12, 10.0]
SUCCESS = [1e-9, 0.8, 1e-9, 1e-12, 10.0]


def voltage_at(step, prefix):
    """Distinct spatial signals expose stale samples from an abandoned EP attempt."""
    return torch.tensor([-0.08, -0.06, 0.01, 0.02], dtype=torch.float64) + (
        step * prefix * torch.tensor([1e-6, -2e-6, 3e-6, 0.0], dtype=torch.float64)
    )


def observed_retry_heart(outcomes, *, origin=0.0, clock="upstream"):
    """Use the real public retry/snapshot and EP scheduling, with cheap CPU physics."""
    heart = retry_heart()
    heart.retry_policy = "pressure_first_reuse"
    heart.mechanical_dt_seconds = 0.001
    ep = heart.electrical
    points, _, _, _ = fixture()
    ep.points = torch.tensor(points * 1000)
    ep.metadata = {"mesh": "fixture"}
    ep.steps = ep.requested_steps = 0
    ep.time_seconds = ep.time_origin_seconds = origin
    ep.clock_mode = clock
    ep.voltage = voltage_at(0, 0)
    ep.stretch = torch.ones(4, dtype=torch.float64)
    ep.stimulation = torch.zeros_like(ep.voltage)
    ep._calcium = torch.zeros_like(ep.voltage)
    ep._troponin = torch.zeros_like(ep.voltage)
    heart.prefix_calls, heart.suffix_starts = [], []
    heart.outcomes = list(outcomes)

    def electrical_step(self):
        self.steps += 1
        self.time_seconds = origin + (self.steps * round(self.dt_seconds * 1e10)) * 1e-10
        self.voltage = voltage_at(self.steps, len(heart.prefix_calls))
        self._calcium.fill_(self.steps * 1e-8)
        self._troponin.fill_(self.steps * 1e-7)
        for _, population in self.populations:
            population.state.add_(1e-6)
            population.voltage, population.output = population.output, population.voltage
        return self.voltage

    def advance(self, state, dt):
        self.prefix_calls.append(self.electrical.time_seconds)
        for tensor in (
            ep.mass_values,
            ep.inverse_diagonal,
            ep.left.data,
            ep.right.data,
            self.feedback.assembler.mass,
            self.feedback.assembler.stiffness,
        ):
            tensor.add_(1)
        self.feedback.assembler._mass_initialized = True
        Electrophysiology.advance(ep, dt)
        return self._advance_with_current_electrical(state, dt)

    def suffix(self, state, dt):
        self.suffix_starts.append(
            (ep.steps, ep.voltage.clone(), self.contact.matches.clone(), self.jacobian.clone())
        )
        self.contact.matches.add_(1)
        self.jacobian.add_(1)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        self.last_diagnostics = torch.tensor(outcome, dtype=torch.float64)
        result = replace(
            state,
            time_s=state.time_s + dt,
            mechanics=replace(state.mechanics, position=state.mechanics.position + 0.001),
        )
        return result, self.last_diagnostics

    ep.step = MethodType(electrical_step, ep)
    heart.advance = MethodType(advance, heart)
    heart._advance_with_current_electrical = MethodType(suffix, heart)
    state = replace(accepted_state(), time_s=origin)
    return heart, state


def recorder_for(tmp_path, *, origin, clock):
    return ECGRecorder(
        projector(tmp_path),
        **options(
            start_time_s=origin,
            time_origin_s=origin,
            sampling_origin_s=origin,
            sample_period_s=0.0002,
            clock_mode=clock,
        ),
    )


def assert_samples(recorder, *, count, first_prefix, origin):
    assert recorder.times == [ticks(origin) + index * 2000000 for index in range(1, count + 1)]
    expected = torch.stack(
        [recorder.projector.project(voltage_at(index * 20, first_prefix)) for index in range(1, 6)]
    )
    torch.testing.assert_close(recorder.buffer[:5], expected, rtol=0, atol=0)


@pytest.mark.parametrize(("origin", "clock"), [(0.0, "upstream"), (0.15701, "endpoint")])
@pytest.mark.parametrize("fallback", [False, True])
def test_cached_retry_records_one_real_ep_interval_and_correct_fallback_samples(
    tmp_path, origin, clock, fallback
):
    outcomes = [FAILURE, FAILURE, SUCCESS] if fallback else [FAILURE, SUCCESS]
    heart, state = observed_retry_heart(outcomes, origin=origin, clock=clock)
    control, control_state = observed_retry_heart(outcomes, origin=origin, clock=clock)
    recorder = recorder_for(tmp_path, origin=origin, clock=clock)
    original_step, original_advance = heart.electrical.step, heart.advance
    before = internal_values(heart)
    accepted = record_accepted_step(heart, state, recorder, retry_on_failure=True)
    plain = control.step(control_state, retry_on_failure=True)
    prefix_count = 2 if fallback else 1
    assert len(heart.prefix_calls) == prefix_count
    assert heart.last_step_attempt_strategies == [
        "configured",
        "pressure_only_reuse",
        *(["conservative"] if fallback else []),
    ]
    assert heart.electrical.steps == (101 if clock == "upstream" else 100)
    assert heart.electrical.requested_steps == 100
    assert recorder.accepted_tick == ticks(heart.electrical.time_seconds)
    assert not recorder.active and recorder.committed == 5
    assert_samples(recorder, count=5, first_prefix=prefix_count, origin=origin)
    assert_values_equal(internal_values(heart), internal_values(control))
    torch.testing.assert_close(accepted.mechanics.position, plain.mechanics.position)
    for _, _, contact, jacobian in heart.suffix_starts:
        assert torch.equal(contact, before["contact_matches"])
        assert torch.equal(jacobian, before["jacobian"])
    assert heart.electrical.step is original_step and heart.advance is original_advance

    # A second public interval must run new EP work; no cached endpoint may escape its call.
    heart.outcomes.append(SUCCESS)
    record_accepted_step(heart, accepted, recorder, retry_on_failure=True)
    assert len(heart.prefix_calls) == prefix_count + 1
    assert heart.electrical.steps == (201 if clock == "upstream" else 200)
    assert recorder.accepted_tick == ticks(origin + (0.00201 if clock == "upstream" else 0.002))
    assert_samples(recorder, count=10, first_prefix=prefix_count, origin=origin)
    expected_last = recorder.projector.project(voltage_at(200, prefix_count + 1))
    torch.testing.assert_close(recorder.buffer[9], expected_last, rtol=0, atol=0)


@pytest.mark.parametrize(
    "failed_outcomes",
    [
        [FAILURE, FAILURE, FAILURE],
        [FAILURE, ValueError("cached suffix failed")],
        [FAILURE, FAILURE, ValueError("conservative attempt failed")],
    ],
)
def test_cached_retry_final_failure_preserves_committed_ecg_and_rolls_back_clock(
    tmp_path, failed_outcomes
):
    heart, state = observed_retry_heart([SUCCESS, *failed_outcomes])
    recorder = recorder_for(tmp_path, origin=0.0, clock="upstream")
    accepted = record_accepted_step(heart, state, recorder, retry_on_failure=True)
    before = internal_values(heart)
    samples, times = recorder.buffer[:5].clone(), list(recorder.times)
    accepted_tick, next_tick = recorder.accepted_tick, recorder.next_tick
    original_step, original_advance = heart.electrical.step, heart.advance
    exception = ValueError if isinstance(failed_outcomes[-1], Exception) else RuntimeError
    with pytest.raises(exception):
        record_accepted_step(heart, accepted, recorder, retry_on_failure=True)
    assert_values_equal(internal_values(heart), before)
    assert recorder.times == times and recorder.committed == 5 and not recorder.active
    assert recorder.accepted_tick == accepted_tick and recorder.next_tick == next_tick
    torch.testing.assert_close(recorder.buffer[:5], samples, rtol=0, atol=0)
    assert heart.electrical.step is original_step and heart.advance is original_advance
    # one tentative recording spans one full-size attempt: the rejected step is not halved
    assert not getattr(heart, "half_step_events", None) and not heart.half_step_retry_excluded

    # Failure must leave the recorder reusable at the original accepted endpoint.
    heart.outcomes.append(SUCCESS)
    record_accepted_step(heart, accepted, recorder, retry_on_failure=True)
    assert recorder.times == [index * 2000000 for index in range(1, 11)]
    assert recorder.accepted_tick == ticks(0.00201)
    recorder.flush(tmp_path / "accepted-output")
    assert len(recorder.chunks) == 1
