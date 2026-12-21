"""Numerical provenance must not change older default restart identities."""

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest
from test_checkpoint import accepted_state, fake_heart

from cardioforger.core.checkpoint import (
    configuration_identity,
    load_checkpoint,
    save_checkpoint,
)
from cardioforger.core.numerical_policy import resolve_numerical_policy
from cardioforger.coupling.coupled_acceptance import AcceptanceTolerances


def policy_with(**changes):
    policy = resolve_numerical_policy("simulate")
    groups = {name: dict(values) for name, values in policy.groups.items()}
    groups["mechanics"].update(changes)
    return replace(policy, groups=groups)


def test_default_identity_is_exactly_legacy_identity():
    heart = fake_heart()
    legacy = configuration_identity(heart)
    heart.numerical_policy = resolve_numerical_policy("simulate")
    assert configuration_identity(heart) == legacy
    assert "numerical_stopping" not in legacy


def test_full_snapshot_is_separate_from_identity_and_legacy_resume_works(tmp_path):
    import torch

    source = fake_heart()
    source.numerical_policy = resolve_numerical_policy("simulate")
    path = tmp_path / "checkpoint.pt"
    save_checkpoint(path, source, accepted_state())
    data = torch.load(path, weights_only=True)
    assert data["numerical_policy"] == source.numerical_policy.to_dict()
    assert data["numerical_policy_status"] == "resolved"
    assert "numerical_stopping" not in data["configuration"]
    # A pre-policy payload has neither the reporting snapshot nor identity entry.
    data.pop("numerical_policy")
    torch.save(data, path)
    target = fake_heart(fill=0)
    target.numerical_policy = resolve_numerical_policy("simulate")
    load_checkpoint(path, target)
    assert torch.equal(source.electrical.voltage, target.electrical.voltage)


def test_unattached_api_policy_is_unknown_instead_of_registry_defaults(tmp_path):
    import torch

    heart = fake_heart()
    heart.mechanics = SimpleNamespace(newton_iterations=11)
    heart.electrical.cg_iterations = 47
    heart.electrical.rtol = 3e-9
    legacy_identity = configuration_identity(heart)
    path = tmp_path / "custom-api.pt"
    save_checkpoint(path, heart, accepted_state())
    data = torch.load(path, weights_only=True)
    assert data["numerical_policy"] is None
    assert data["numerical_policy_status"] == "unavailable_without_attached_policy"
    assert data["configuration"] == legacy_identity
    assert "numerical_stopping" not in data["configuration"]


def test_nondefault_runtime_stopping_requires_specific_fork(tmp_path):
    source = fake_heart()
    path = tmp_path / "checkpoint.pt"
    save_checkpoint(path, source, accepted_state())
    target = fake_heart(fill=0)
    target.numerical_policy = policy_with(linear_relative=1e-9)
    identity = configuration_identity(target)["numerical_stopping"]
    assert identity["groups"]["mechanics"]["linear_relative"] == 1e-9
    with pytest.raises(ValueError, match="numerical stopping policy"):
        load_checkpoint(path, target, allow_acceptance_tolerance_change=True)
    load_checkpoint(path, target, allow_numerical_policy_change=True)
    assert target.timestep_fork_provenance["numerical_stopping"] == identity


def test_matching_runtime_policy_resumes_and_reverse_change_rejects(tmp_path):
    source = fake_heart()
    source.numerical_policy = policy_with(linear_relative=1e-9)
    path = tmp_path / "checkpoint.pt"
    save_checkpoint(path, source, accepted_state())
    matching = fake_heart(fill=0)
    matching.numerical_policy = policy_with(linear_relative=1e-9)
    load_checkpoint(path, matching)
    with pytest.raises(ValueError, match="numerical stopping policy"):
        load_checkpoint(path, fake_heart(fill=0))


def test_numerical_fork_does_not_authorize_acceptance_change(tmp_path):
    source = fake_heart()
    path = tmp_path / "checkpoint.pt"
    save_checkpoint(path, source, accepted_state())
    target = fake_heart(fill=0)
    target.numerical_policy = policy_with(linear_relative=1e-9)
    target.acceptance_tolerances = AcceptanceTolerances(mechanical_relative=1e-6)
    with pytest.raises(ValueError, match="acceptance tolerances"):
        load_checkpoint(path, target, allow_numerical_policy_change=True)


def test_snapshot_provenance_never_changes_identity():
    heart = fake_heart()
    policy = policy_with(linear_relative=1e-9)
    heart.numerical_policy = policy
    identity = configuration_identity(heart)
    heart.numerical_policy = replace(policy, sources={"config": "/different/path.json"})
    assert configuration_identity(heart) == identity


@pytest.mark.parametrize(
    "identity",
    [
        None,
        {"policy": "unknown", "groups": {}},
        {"policy": "numerical-stopping-v1", "groups": {"mechanics": {"typo": 1}}},
        {"policy": "numerical-stopping-v1", "groups": {"mechanics": {"linear_relative": True}}},
    ],
)
def test_malformed_identity_rejects_even_with_fork_authorization(tmp_path, identity):
    import torch

    path = tmp_path / "checkpoint.pt"
    save_checkpoint(path, fake_heart(), accepted_state())
    data = torch.load(path, weights_only=True)
    data["configuration"]["numerical_stopping"] = identity
    torch.save(data, path)
    with pytest.raises(ValueError, match=r"numerical|mechanics"):
        load_checkpoint(path, fake_heart(fill=0), allow_numerical_policy_change=True)


def test_explicit_default_runtime_identity_normalizes_to_legacy(tmp_path):
    import torch

    path = tmp_path / "checkpoint.pt"
    save_checkpoint(path, fake_heart(), accepted_state())
    data = torch.load(path, weights_only=True)
    data["configuration"]["numerical_stopping"] = {
        "policy": "numerical-stopping-v1",
        "groups": {"mechanics": {"linear_relative": 1e-10}},
    }
    torch.save(data, path)
    from cardioforger.core.numerical_policy import pop_numerical_policy

    normalized = dict(data["configuration"])
    assert pop_numerical_policy(normalized) is None
    assert normalized == configuration_identity(fake_heart())
    target = fake_heart(fill=0)
    state = load_checkpoint(path, target)
    assert state.time_s == accepted_state().time_s
    torch.testing.assert_close(
        target.electrical.voltage, fake_heart().electrical.voltage, rtol=0, atol=0
    )
    save_checkpoint(path, target, state)
    assert "numerical_stopping" not in torch.load(path, weights_only=True)["configuration"]


@pytest.mark.parametrize(
    ("group", "key", "value"),
    [("mechanics", "forcing_min", 0.002), ("coupling", "joint_linear_relative", 0.002)],
)
def test_json_mapped_controls_require_numerical_fork(tmp_path, group, key, value):
    path = tmp_path / "checkpoint.pt"
    save_checkpoint(path, fake_heart(), accepted_state())
    config = tmp_path / "numerics.json"
    config.write_text(json.dumps({"schema_version": 1, "groups": {group: {key: value}}}))
    target = fake_heart(fill=0)
    target.numerical_policy = resolve_numerical_policy("simulate", config_path=config)
    identity = configuration_identity(target)["numerical_stopping"]
    assert identity["groups"][group][key] == value
    target.numerical_policy = target.numerical_policy.with_actual_values(group, {key: value})
    assert configuration_identity(target)["numerical_stopping"] == identity
    with pytest.raises(ValueError, match="numerical stopping policy"):
        load_checkpoint(path, target)
    load_checkpoint(path, target, allow_numerical_policy_change=True)
    # A matching configured checkpoint resumes without another authorization.
    save_checkpoint(path, target, accepted_state())
    matching = fake_heart(fill=0)
    matching.numerical_policy = target.numerical_policy.to_dict()
    load_checkpoint(path, matching)


def test_json_identity_uses_explicit_cli_override_without_changing_legacy_cli(tmp_path):
    namespace = SimpleNamespace(forcing_min=0.003)
    heart = fake_heart()
    legacy = configuration_identity(heart)
    heart.numerical_policy = resolve_numerical_policy("simulate", namespace)
    assert configuration_identity(heart) == legacy
    config = tmp_path / "numerics.json"
    config.write_text(
        json.dumps({"schema_version": 1, "groups": {"mechanics": {"forcing_min": 0.002}}})
    )
    heart.numerical_policy = resolve_numerical_policy(
        "simulate", namespace, config_path=config, explicit_options=("--forcing-min",)
    )
    assert (
        configuration_identity(heart)["numerical_stopping"]["groups"]["mechanics"]["forcing_min"]
        == 0.003
    )


def test_json_mapped_defaults_keep_legacy_identity(tmp_path):
    heart = fake_heart()
    legacy = configuration_identity(heart)
    config = tmp_path / "numerics.json"
    config.write_text(
        json.dumps({"schema_version": 1, "groups": {"mechanics": {"forcing_min": 0.001}}})
    )
    heart.numerical_policy = resolve_numerical_policy("simulate", config_path=config)
    assert configuration_identity(heart) == legacy
