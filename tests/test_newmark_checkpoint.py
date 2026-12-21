"""Older identity and narrowly authorized Newmark forks of accepted histories."""

import hashlib
import json
from types import SimpleNamespace

import pytest
import torch
from test_checkpoint import accepted_state, fake_heart

from cardioforger.core.checkpoint import (
    configuration_identity,
    load_checkpoint,
    save_checkpoint,
)
from cardioforger.mechanics.newmark_options import NewmarkOptions


def with_mode(heart, mode):
    resets = []
    heart.mechanics = SimpleNamespace(
        newmark_options=NewmarkOptions(mode),
        reset_linear_accelerators=lambda: resets.append(True),
    )
    heart.cache_resets = resets
    return heart


def config_hash(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def assert_canonical_restored(target, source, restored, accepted):
    for name in ("position", "velocity", "acceleration", "damping"):
        assert torch.equal(getattr(restored.mechanics, name), getattr(accepted.mechanics, name))
    for actual, expected in (
        (restored.activation.values, accepted.activation.values),
        (restored.circulation, accepted.circulation),
        (restored.pressure_mmhg, accepted.pressure_mmhg),
        (target.electrical.voltage, source.electrical.voltage),
        (target.electrical.stretch, source.electrical.stretch),
    ):
        assert torch.equal(actual, expected)
    for (_, actual), (_, expected) in zip(
        target.electrical.populations, source.electrical.populations, strict=True
    ):
        assert torch.equal(actual.state, expected.state)
    for name in ("time_seconds", "steps", "requested_steps"):
        assert getattr(target.electrical, name) == getattr(source.electrical, name)
    assert restored.time_s == accepted.time_s
    assert restored.activation.time_s == accepted.activation.time_s
    assert restored.damping_factor == accepted.damping_factor
    for key in vars(source.contact):
        a, b = getattr(source.contact, key), getattr(target.contact, key)
        assert torch.equal(a, b) if isinstance(a, torch.Tensor) else a == b


def test_missing_mechanics_and_explicit_upstream_have_exact_legacy_identity(tmp_path):
    source = fake_heart()
    target = with_mode(fake_heart(fill=-99), "upstream")
    assert configuration_identity(source) == configuration_identity(target)
    assert "newmark_integration" not in configuration_identity(source)
    path, state = tmp_path / "legacy.pt", accepted_state()
    save_checkpoint(path, source, state)
    restored = load_checkpoint(path, target)
    assert_canonical_restored(target, source, restored, state)
    assert target.run_id == source.run_id
    assert torch.equal(target.jacobian, source.jacobian)
    assert not hasattr(target, "timestep_fork_provenance")


@pytest.mark.parametrize(
    "source_mode,target_mode", [("upstream", "damped"), ("damped", "upstream")]
)
def test_changed_method_requires_explicit_fork_preserves_histories_and_resets_J(
    tmp_path, source_mode, target_mode
):
    source = with_mode(fake_heart(), source_mode)
    target = with_mode(fake_heart(fill=-99), target_mode)
    path, state = tmp_path / "source.pt", accepted_state()
    save_checkpoint(path, source, state)
    source_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    before = target.electrical.voltage.clone()
    with pytest.raises(ValueError, match="Newmark integration policy"):
        load_checkpoint(path, target)
    assert torch.equal(target.electrical.voltage, before)
    assert not target.calcium_updates and not target.cache_resets
    restored = load_checkpoint(path, target, allow_newmark_policy_change=True)
    assert_canonical_restored(target, source, restored, state)
    assert target.jacobian is None and target.cache_resets == [True]
    assert target.run_id != source.run_id
    provenance = target.timestep_fork_provenance
    assert provenance["source_newmark_integration"] == NewmarkOptions(source_mode).metadata()
    assert provenance["newmark_integration"] == NewmarkOptions(target_mode).metadata()
    assert provenance["pressure_jacobian_reset"] and provenance["historical_damping_preserved"]
    assert provenance["source_configuration_sha256"] == config_hash(configuration_identity(source))
    assert provenance["target_configuration_sha256"] == config_hash(configuration_identity(target))
    assert provenance["source_checkpoint_sha256"] == source_hash
    assert hashlib.sha256(path.read_bytes()).hexdigest() == source_hash
    # A normal resume of the newly forked policy retains its identity and J=None.
    saved = tmp_path / "fork.pt"
    save_checkpoint(saved, target, restored)
    resumed = with_mode(fake_heart(fill=-88), target_mode)
    load_checkpoint(saved, resumed)
    assert resumed.run_id == target.run_id and resumed.jacobian is None
    assert resumed.timestep_fork_provenance == provenance


def test_identical_damped_resume_keeps_J_and_run_identity(tmp_path):
    source, target = with_mode(fake_heart(), "damped"), with_mode(fake_heart(fill=-9), "damped")
    path = tmp_path / "same.pt"
    save_checkpoint(path, source, accepted_state())
    assert (
        configuration_identity(source)["newmark_integration"] == NewmarkOptions("damped").metadata()
    )
    load_checkpoint(path, target)
    assert target.run_id == source.run_id and torch.equal(target.jacobian, source.jacobian)
    assert not hasattr(target, "timestep_fork_provenance")


@pytest.mark.parametrize("bad", [None, {}, {**NewmarkOptions("damped").metadata(), "beta": 0.3}])
def test_explicit_malformed_or_null_policy_fails_before_mutation_even_with_fork(tmp_path, bad):
    source, target = fake_heart(), with_mode(fake_heart(fill=-99), "damped")
    path = tmp_path / "bad.pt"
    save_checkpoint(path, source, accepted_state())
    raw = torch.load(path, weights_only=True)
    raw["configuration"]["newmark_integration"] = bad
    torch.save(raw, path)
    before = target.electrical.voltage.clone()
    with pytest.raises(ValueError):
        load_checkpoint(path, target, allow_newmark_policy_change=True)
    assert torch.equal(target.electrical.voltage, before)
    assert not target.calcium_updates and not target.cache_resets


@pytest.mark.parametrize(
    "change", ["mapping", "settings", "EP_dt", "clock", "acceptance", "stopping"]
)
def test_Newmark_fork_does_not_authorize_other_policy_or_source_changes(tmp_path, change):
    source, target = fake_heart(), with_mode(fake_heart(fill=-99), "damped")
    path = tmp_path / "source.pt"
    save_checkpoint(path, source, accepted_state())
    if change == "mapping":
        target.mapping.metadata = {"changed": True}
    elif change == "settings":
        target.runtime_settings_sha256 = "changed"
    elif change == "EP_dt":
        target.electrical.dt_seconds = 2e-5
    elif change == "clock":
        target.electrical.clock_mode = "endpoint"
    elif change == "acceptance":
        from cardioforger.coupling.coupled_acceptance import AcceptanceTolerances

        target.acceptance_tolerances = AcceptanceTolerances(cavity_volume_ml=1e-4)
    else:
        from cardioforger.coupling.pressure_stopping import PressureStoppingOptions

        target.pressure_stopping = PressureStoppingOptions("host_guarded")
    before = target.electrical.voltage.clone()
    with pytest.raises(ValueError):
        load_checkpoint(path, target, allow_newmark_policy_change=True)
    assert torch.equal(target.electrical.voltage, before)
    assert not target.calcium_updates and not target.cache_resets


def test_other_fork_permissions_do_not_authorize_Newmark_change(tmp_path):
    source, target = fake_heart(), with_mode(fake_heart(fill=-99), "damped")
    path = tmp_path / "source.pt"
    save_checkpoint(path, source, accepted_state())
    with pytest.raises(ValueError, match="Newmark"):
        load_checkpoint(
            path,
            target,
            allow_mechanical_timestep_change=True,
            allow_activation_timestep_change=True,
            allow_sr_release_mode_change=True,
            allow_acceptance_tolerance_change=True,
            allow_ghk_policy_change=True,
            allow_pressure_stopping_policy_change=True,
        )
