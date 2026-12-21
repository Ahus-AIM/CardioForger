"""Pressure guesses may accelerate Newton without advancing accepted histories."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from test_checkpoint import accepted_state
from test_checkpoint import fake_heart as checkpoint_heart
from test_coupled_retry import retry_heart
from test_coupled_startup import fake_heart

from cardioforger.core.checkpoint import load_checkpoint, save_checkpoint


@pytest.mark.parametrize("enabled", (False, True))
def test_pressure_guess_restarts_each_step_and_preserves_trial_histories(monkeypatch, enabled):
    heart = fake_heart(monkeypatch)
    state, _ = heart.advance(heart.initial_state())
    heart.pressure_trial_warm_start = enabled
    calls = []
    original_activation = state.activation.values.clone()
    original_position = state.mechanics.position.clone()

    def solve(previous, dt, pressure, tension, prepared_dynamics, **kwargs):
        seed = kwargs.get("initial_position")
        # Exercise multiple distinct trial solutions even at a converged root.
        result = replace(previous, position=previous.position + len(calls) * 1e-5)
        calls.append((previous, prepared_dynamics, seed, result, tension(previous.position)[0]))
        return result, torch.tensor([0.0, 1.0], dtype=torch.float64)

    heart.mechanics.advance = solve
    result, _ = heart.advance(state)
    assert len(calls) == 3
    assert all(call[0] is state.mechanics for call in calls)
    assert all(call[1] is calls[0][1] for call in calls)
    assert calls[0][2] is None
    for index, call in enumerate(calls[1:], 1):
        if enabled:
            torch.testing.assert_close(call[2], calls[index - 1][3].position, rtol=0, atol=0)
            assert call[2].data_ptr() != calls[index - 1][3].position.data_ptr()
        else:
            assert call[2] is None
        torch.testing.assert_close(call[4], calls[0][4], rtol=0, atol=0)
    torch.testing.assert_close(state.activation.values, original_activation, rtol=0, atol=0)
    torch.testing.assert_close(state.mechanics.position, original_position, rtol=0, atol=0)
    assert heart.last_pressure_trial_warm_start_count == (2 if enabled else 0)
    calls.clear()
    heart.advance(result)
    assert calls[0][2] is None, "a new physical step must use its own predictor first"
    assert all(call[0] is result.mechanics for call in calls)


def test_rejected_step_clears_linear_acceleration_before_retry():
    heart = retry_heart()
    observed = []
    heart.mechanics.reset_linear_accelerators = lambda: observed.append(heart.electrical.steps)
    initial_steps = heart.electrical.steps
    state = accepted_state()
    state.activation.values.zero_()
    heart.step(state, retry_on_failure=True)
    assert observed == [initial_steps], "reset must follow accepted-buffer restoration"


def test_checkpoint_restoration_clears_linear_acceleration(tmp_path):
    source, target = checkpoint_heart(), checkpoint_heart(fill=-7)
    path = tmp_path / "accepted.pt"
    save_checkpoint(path, source, accepted_state())
    observed = []
    target.mechanics = SimpleNamespace(
        reset_linear_accelerators=lambda: observed.append(target.electrical.steps)
    )
    load_checkpoint(path, target)
    assert observed == [source.electrical.steps]


def test_sr_policy_requires_explicit_narrow_fork_and_preserves_accepted_state(tmp_path):
    source, target = checkpoint_heart(), checkpoint_heart(fill=-7)
    target.electrical.metadata.update(
        sr_release_mode="conservative", sr_release_policy="buffered-shared-donor-v1"
    )
    path = tmp_path / "accepted.pt"
    state = accepted_state()
    save_checkpoint(path, source, state)
    original_voltage = target.electrical.voltage.clone()
    with pytest.raises(ValueError, match="SR release policy"):
        load_checkpoint(path, target)
    assert torch.equal(target.electrical.voltage, original_voltage)
    target.electrical.metadata["source_sha256"]["mesh"] = "different-source"
    with pytest.raises(ValueError, match="source inputs differ"):
        load_checkpoint(path, target, allow_sr_release_mode_change=True)
    target.electrical.metadata["source_sha256"]["mesh"] = "electrical-mesh-fingerprint"
    restored = load_checkpoint(path, target, allow_sr_release_mode_change=True)
    assert torch.equal(restored.activation.values, state.activation.values)
    assert torch.equal(target.electrical.voltage, source.electrical.voltage)
    assert target.run_id != source.run_id
    assert target.jacobian is None
    assert target.timestep_fork_provenance["source_sr_release_mode"] == "upstream"
    assert target.timestep_fork_provenance["sr_release_mode"] == "conservative"
