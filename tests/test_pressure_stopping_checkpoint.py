"""Explicit numerical-policy forks preserve every scientific history."""

import hashlib
import json

import pytest
import torch
from test_checkpoint import accepted_state, fake_heart

from cardioforger.core.checkpoint import (
    configuration_identity,
    load_checkpoint,
    save_checkpoint,
)
from cardioforger.coupling.pressure_stopping import PressureStoppingOptions


def policy(heart, mode):
    heart.pressure_stopping = PressureStoppingOptions(mode)
    return heart


@pytest.mark.parametrize(
    "source_mode,target_mode",
    [
        ("fixed", "host_guarded"),
        ("host_guarded", "fixed"),
    ],
)
def test_policy_fork_preserves_jacobian_and_all_scientific_histories(
    tmp_path, source_mode, target_mode
):
    source, target = policy(fake_heart(), source_mode), policy(fake_heart(fill=-99), target_mode)
    path, state = tmp_path / "source.pt", accepted_state()
    save_checkpoint(path, source, state)
    previous = target.electrical.voltage.clone()
    with pytest.raises(ValueError, match="pressure stopping policy"):
        load_checkpoint(path, target)
    assert torch.equal(target.electrical.voltage, previous) and not target.calcium_updates
    restored = load_checkpoint(path, target, allow_pressure_stopping_policy_change=True)
    for name in ("position", "velocity", "acceleration", "damping"):
        assert torch.equal(getattr(restored.mechanics, name), getattr(state.mechanics, name))
    for actual, expected in (
        (restored.activation.values, state.activation.values),
        (restored.circulation, state.circulation),
        (restored.pressure_mmhg, state.pressure_mmhg),
        (target.jacobian, source.jacobian),
        (target.electrical.voltage, source.electrical.voltage),
        (target.electrical.stretch, source.electrical.stretch),
    ):
        assert torch.equal(actual, expected)
    for (_, actual), (_, expected) in zip(
        target.electrical.populations, source.electrical.populations, strict=True
    ):
        assert torch.equal(actual.state, expected.state)
    assert restored.time_s == state.time_s and restored.damping_factor == state.damping_factor
    assert target.electrical.time_seconds == source.electrical.time_seconds
    assert target.electrical.steps == source.electrical.steps
    assert target.run_id != source.run_id
    provenance = target.timestep_fork_provenance
    assert not provenance["pressure_jacobian_reset"] and provenance["historical_damping_preserved"]
    assert provenance["source_pressure_stopping"]["mode"] == source_mode
    assert provenance["pressure_stopping"]["mode"] == target_mode
    raw = torch.load(path, weights_only=True)
    expected = hashlib.sha256(
        json.dumps(raw["configuration"], sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    assert provenance["source_configuration_sha256"] == expected
    assert len(provenance["target_configuration_sha256"]) == 64


@pytest.mark.parametrize("mode", ["fixed", "host_guarded"])
def test_identical_policy_roundtrip_keeps_identity(tmp_path, mode):
    source, target = policy(fake_heart(), mode), policy(fake_heart(fill=-99), mode)
    path = tmp_path / "same.pt"
    save_checkpoint(path, source, accepted_state())
    load_checkpoint(path, target)
    assert target.run_id == source.run_id
    assert not hasattr(target, "timestep_fork_provenance")
    assert ("pressure_stopping" in configuration_identity(target)) == (mode == "host_guarded")


@pytest.mark.parametrize("volume_tolerance", [1e-5, 1e-4])
def test_combined_explicit_acceptance_and_scheduling_fork_preserves_compliance(
    tmp_path, volume_tolerance
):
    from cardioforger.coupling.coupled_acceptance import AcceptanceTolerances

    source, target = fake_heart(), policy(fake_heart(fill=-99), "host_guarded")
    target.acceptance_tolerances = AcceptanceTolerances(cavity_volume_ml=volume_tolerance)
    path = tmp_path / "combined.pt"
    save_checkpoint(path, source, accepted_state())
    load_checkpoint(
        path,
        target,
        allow_pressure_stopping_policy_change=True,
        allow_acceptance_tolerance_change=True,
    )
    assert torch.equal(target.jacobian, source.jacobian)
    assert not target.timestep_fork_provenance["pressure_jacobian_reset"]
    assert (
        target.timestep_fork_provenance["acceptance_tolerances"]["cavity_volume_ml"]
        == volume_tolerance
    )


@pytest.mark.parametrize("mismatch", ["settings", "mapping", "ep_dt", "clock", "acceptance", "ghk"])
def test_narrow_fork_cannot_authorize_unrelated_changes(tmp_path, mismatch):
    source, target = fake_heart(), policy(fake_heart(fill=-99), "host_guarded")
    path = tmp_path / "source.pt"
    save_checkpoint(path, source, accepted_state())
    if mismatch == "settings":
        target.runtime_settings_sha256 = "changed"
    elif mismatch == "mapping":
        target.mapping.metadata = {"changed": True}
    elif mismatch == "ep_dt":
        target.electrical.dt_seconds = 2e-5
    elif mismatch == "clock":
        target.electrical.clock_mode = "endpoint"
    elif mismatch == "acceptance":
        from cardioforger.coupling.coupled_acceptance import AcceptanceTolerances

        target.acceptance_tolerances = AcceptanceTolerances(cavity_volume_ml=1e-5)
    else:
        from cardioforger.electrical.ghk import with_ghk_metadata

        target.electrical.metadata = with_ghk_metadata(target.electrical.metadata, "analytic")
    before = target.electrical.voltage.clone()
    with pytest.raises(ValueError):
        load_checkpoint(path, target, allow_pressure_stopping_policy_change=True)
    assert torch.equal(target.electrical.voltage, before) and not target.calcium_updates


@pytest.mark.parametrize(
    "bad",
    [
        {},
        {"policy": "unknown", "mode": "host_guarded"},
        {"policy": "pressure-stopping-v1", "mode": "other"},
    ],
)
def test_malformed_checkpoint_policy_rejected_before_mutation(tmp_path, bad):
    source, target = fake_heart(), policy(fake_heart(fill=-99), "host_guarded")
    path = tmp_path / "source.pt"
    save_checkpoint(path, source, accepted_state())
    raw = torch.load(path, weights_only=True)
    raw["configuration"]["pressure_stopping"] = bad
    torch.save(raw, path)
    before = target.electrical.voltage.clone()
    with pytest.raises(ValueError):
        load_checkpoint(path, target, allow_pressure_stopping_policy_change=True)
    assert torch.equal(target.electrical.voltage, before) and not target.calcium_updates


def test_cli_default_mode_explicit_fork_and_unsupported_preflight(monkeypatch):
    from cardioforger import cli

    seen = []
    monkeypatch.setattr(cli, "simulate", lambda args: seen.append(args) or 0)
    flags = ["simulate"]
    for name in ("case", "electrical", "mapping", "settings", "output"):
        flags.extend(["--" + name, "/unused"])
    cli.main(flags)
    cli.main([*flags, "--pressure-stopping", "host_guarded"])
    cli.main(
        [*flags, "--pressure-stopping", "host_guarded", "--allow-pressure-stopping-policy-change"]
    )
    assert [(r.pressure_stopping, r.allow_pressure_stopping_policy_change) for r in seen] == [
        ("fixed", False),
        ("host_guarded", False),
        ("host_guarded", True),
    ]
    with pytest.raises(SystemExit):
        cli.main([*flags, "--pressure-stopping", "host_guarded", "--pressure-globalization"])
    with pytest.raises(SystemExit):
        cli.main([*flags, "--pressure-stopping", "host_guarded", "--coupling-iterations", "0"])
    assert len(seen) == 3
