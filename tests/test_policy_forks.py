"""Experimental forks authorize individual policies, never unrelated input changes."""

from types import SimpleNamespace

import pytest
import torch
from test_checkpoint import accepted_state, fake_heart

from cardioforger.core.checkpoint import load_checkpoint, save_checkpoint


def conservative(heart, version="buffered-shared-donor-v1"):
    heart.electrical.metadata.update(sr_release_mode="conservative", sr_release_policy=version)
    return heart


@pytest.mark.parametrize(
    "mismatch", ("ep_dt", "clock", "origin", "fixtures", "mapping", "settings")
)
def test_sr_fork_never_authorizes_unrelated_configuration_changes(tmp_path, mismatch):
    source, target = fake_heart(), conservative(fake_heart(fill=-99))
    path = tmp_path / "source.pt"
    save_checkpoint(path, source, accepted_state())
    if mismatch == "ep_dt":
        target.electrical.dt_seconds = 2e-5
    elif mismatch == "clock":
        target.electrical.clock_mode = "endpoint"
    elif mismatch == "origin":
        target.electrical.time_origin_seconds = 0.001
    elif mismatch == "fixtures":
        target.electrical.metadata["cell_fixtures"] = {"OHara.bin": "changed"}
    elif mismatch == "mapping":
        target.mapping.metadata["source"] = "changed"
    else:
        target.runtime_settings_sha256 = "changed"
    before = target.electrical.voltage.clone()
    with pytest.raises(ValueError):
        load_checkpoint(path, target, allow_sr_release_mode_change=True)
    assert torch.equal(target.electrical.voltage, before)
    assert target.calcium_updates == []


def test_combined_fork_requires_each_changed_policy_and_preserves_all_histories(tmp_path):
    source, target = fake_heart(), conservative(fake_heart(fill=-99))
    target.mechanical_dt_seconds = 0.002
    target.activation = SimpleNamespace(max_activation_dt_s=0.0005)
    state = accepted_state()
    path = tmp_path / "source.pt"
    save_checkpoint(path, source, state)
    for arguments in (
        {"allow_sr_release_mode_change": True},
        {"allow_sr_release_mode_change": True, "allow_mechanical_timestep_change": True},
        {"allow_mechanical_timestep_change": True, "allow_activation_timestep_change": True},
    ):
        with pytest.raises(ValueError):
            load_checkpoint(path, target, **arguments)
        assert target.calcium_updates == []
    restored = load_checkpoint(
        path,
        target,
        allow_sr_release_mode_change=True,
        allow_mechanical_timestep_change=True,
        allow_activation_timestep_change=True,
    )
    for name in ("position", "velocity", "acceleration", "damping"):
        assert torch.equal(getattr(restored.mechanics, name), getattr(state.mechanics, name))
    assert torch.equal(restored.activation.values, state.activation.values)
    assert torch.equal(restored.circulation, state.circulation)
    assert torch.equal(restored.pressure_mmhg, state.pressure_mmhg)
    assert restored.time_s == state.time_s
    assert restored.damping_factor == state.damping_factor
    assert target.electrical.time_seconds == source.electrical.time_seconds
    assert target.electrical.steps == source.electrical.steps
    assert target.run_id != source.run_id and target.jacobian is None
    assert target.timestep_fork_provenance["historical_damping_preserved"]


def test_policy_version_change_and_reverse_mode_change_require_explicit_forks(tmp_path):
    source = conservative(fake_heart())
    path = tmp_path / "conservative.pt"
    save_checkpoint(path, source, accepted_state())
    for target in (conservative(fake_heart(), version="different-policy-v2"), fake_heart()):
        with pytest.raises(ValueError, match="SR release policy"):
            load_checkpoint(path, target)
        load_checkpoint(path, target, allow_sr_release_mode_change=True)
        assert target.run_id != source.run_id
        assert target.timestep_fork_provenance["source_sr_release_mode"] == "conservative"
        assert (
            target.timestep_fork_provenance["source_sr_release_policy"]
            == "buffered-shared-donor-v1"
        )
