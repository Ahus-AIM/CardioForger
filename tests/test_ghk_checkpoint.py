"""Narrow GHK policy forks retain all scientific histories."""

import pytest
import torch
from test_checkpoint import accepted_state, fake_heart

from cardioforger.core.checkpoint import load_checkpoint, save_checkpoint
from cardioforger.electrical.ghk import with_ghk_metadata


def policy(heart, mode):
    heart.electrical.metadata = with_ghk_metadata(heart.electrical.metadata, mode)
    return heart


@pytest.mark.parametrize(
    "source_mode,target_mode", (("upstream", "analytic"), ("analytic", "upstream"))
)
def test_ghk_mode_requires_explicit_fork_and_preserves_every_history(
    tmp_path, source_mode, target_mode
):
    source = policy(fake_heart(), source_mode)
    target = policy(fake_heart(fill=-99), target_mode)
    path, accepted = tmp_path / "source.pt", accepted_state()
    save_checkpoint(path, source, accepted)
    previous = target.electrical.voltage.clone()
    with pytest.raises(ValueError, match="GHK policy"):
        load_checkpoint(path, target)
    assert torch.equal(target.electrical.voltage, previous)
    assert not target.calcium_updates
    restored = load_checkpoint(path, target, allow_ghk_policy_change=True)
    for name in ("position", "velocity", "acceleration", "damping"):
        assert torch.equal(getattr(restored.mechanics, name), getattr(accepted.mechanics, name))
    assert torch.equal(restored.activation.values, accepted.activation.values)
    assert torch.equal(restored.circulation, accepted.circulation)
    assert torch.equal(restored.pressure_mmhg, accepted.pressure_mmhg)
    assert restored.damping_factor == accepted.damping_factor
    assert restored.time_s == accepted.time_s
    assert torch.equal(target.jacobian, source.jacobian)
    assert target.electrical.time_seconds == source.electrical.time_seconds
    assert target.electrical.steps == source.electrical.steps
    assert target.run_id != source.run_id
    for (_, actual), (_, original) in zip(
        target.electrical.populations, source.electrical.populations, strict=True
    ):
        assert torch.equal(actual.state, original.state)
    provenance = target.timestep_fork_provenance
    assert provenance["source_ghk_mode"] == source_mode
    assert provenance["ghk_mode"] == target_mode
    assert not provenance["pressure_jacobian_reset"]
    assert provenance["historical_damping_preserved"]
    assert len(provenance["source_checkpoint_sha256"]) == 64
    assert len(provenance["source_ghk_source_sha256"]) == 64


@pytest.mark.parametrize("mismatch", ("clock", "ep_dt", "fixtures", "settings", "mapping", "sr"))
def test_ghk_fork_does_not_authorize_unrelated_changes(tmp_path, mismatch):
    source, target = fake_heart(), policy(fake_heart(fill=-99), "analytic")
    path = tmp_path / "source.pt"
    save_checkpoint(path, source, accepted_state())
    if mismatch == "clock":
        target.electrical.clock_mode = "endpoint"
    elif mismatch == "ep_dt":
        target.electrical.dt_seconds = 2e-5
    elif mismatch == "fixtures":
        target.electrical.metadata["cell_fixtures"] = {"OHara.bin": "changed"}
    elif mismatch == "settings":
        target.runtime_settings_sha256 = "changed"
    elif mismatch == "mapping":
        target.mapping.metadata = {"source": "changed"}
    else:
        target.electrical.metadata["sr_release_mode"] = "conservative"
    previous = target.electrical.voltage.clone()
    with pytest.raises(ValueError):
        load_checkpoint(path, target, allow_ghk_policy_change=True)
    assert torch.equal(target.electrical.voltage, previous)
    assert not target.calcium_updates


def test_legacy_default_checkpoint_without_new_fields_loads_unchanged(tmp_path):
    source, target = fake_heart(), fake_heart(fill=-99)
    path = tmp_path / "legacy-v2.pt"
    save_checkpoint(path, source, accepted_state())
    raw = torch.load(path, weights_only=True)
    raw["configuration"].pop("acceptance_tolerances")
    assert "ghk_mode" not in raw["electrical"]["metadata"]
    torch.save(raw, path)
    with pytest.raises(ValueError, match="missing explicit acceptance_tolerances"):
        load_checkpoint(path, target)
    assert not hasattr(target, "run_id")


@pytest.mark.parametrize("malformed", ("nested_mismatch", "bad_hash", "unknown_mode"))
def test_malformed_policy_is_rejected_before_mutation_even_with_fork_flag(tmp_path, malformed):
    source = policy(fake_heart(), "analytic")
    target = policy(fake_heart(fill=-99), "analytic")
    path = tmp_path / "source.pt"
    save_checkpoint(path, source, accepted_state())
    raw = torch.load(path, weights_only=True)
    if malformed == "nested_mismatch":
        from copy import deepcopy

        raw["electrical"]["metadata"] = deepcopy(raw["electrical"]["metadata"])
        raw["electrical"]["metadata"]["ghk_policy"]["helper_sha256"] = "1" * 64
    elif malformed == "bad_hash":
        raw["configuration"]["electrical_metadata"]["ghk_policy"]["helper_sha256"] = "bad"
    else:
        raw["configuration"]["electrical_metadata"]["ghk_mode"] = "unknown"
    torch.save(raw, path)
    previous = target.electrical.voltage.clone()
    with pytest.raises(ValueError):
        load_checkpoint(path, target, allow_ghk_policy_change=True)
    assert torch.equal(target.electrical.voltage, previous)
    assert not target.calcium_updates


def test_cli_keeps_current_ghk_and_rejects_retired_alternative(monkeypatch):
    from cardioforger import cli

    seen = []
    monkeypatch.setattr(cli, "simulate", lambda args: seen.append(args) or 0)
    flags = ["simulate"]
    for flag in ("case", "electrical", "mapping", "settings", "output"):
        flags += ["--" + flag, "/unused"]
    cli.main(flags)
    assert seen[0].ghk_mode == "upstream"
    with pytest.raises(SystemExit):
        cli.main([*flags, "--ghk-mode", "analytic"])


def test_analytic_roundtrip_and_explicit_helper_version_fork(tmp_path):
    source = policy(fake_heart(), "analytic")
    path = tmp_path / "source.pt"
    save_checkpoint(path, source, accepted_state())
    target = policy(fake_heart(fill=-99), "analytic")
    load_checkpoint(path, target)
    assert target.run_id == source.run_id
    assert torch.equal(target.jacobian, source.jacobian)
    target = policy(fake_heart(fill=-99), "analytic")
    target.electrical.metadata["ghk_policy"]["helper_sha256"] = "1" * 64
    with pytest.raises(ValueError, match="GHK policy"):
        load_checkpoint(path, target)
    load_checkpoint(path, target, allow_ghk_policy_change=True)
    assert target.run_id != source.run_id
    assert torch.equal(target.jacobian, source.jacobian)
    assert target.timestep_fork_provenance["ghk_policy"]["helper_sha256"] == "1" * 64
    target.electrical.metadata["ghk_policy"]["helper_sha256"] = "2" * 64
    assert target.timestep_fork_provenance["ghk_policy"]["helper_sha256"] == "1" * 64
