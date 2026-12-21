"""Policy precedence and validation without a GPU or imported solvers."""

import argparse
import json

import pytest

from cardioforger.core.numerical_policy import (
    apply_cli_policy,
    numerical_value,
    resolve_numerical_policy,
)


def config(tmp_path, groups):
    path = tmp_path / "numerics.json"
    path.write_text(json.dumps({"schema_version": 1, "groups": groups}))
    return path


def test_preserves_optional_defaults_and_cli_namespace():
    args = argparse.Namespace(
        command="simulate", mechanical_tolerance=None, electrical_iterations=32
    )
    snapshot = apply_cli_policy(args)
    assert args.mechanical_tolerance is None
    assert snapshot["groups"]["mechanics"]["acceptance_relative"] == 1e-7
    assert numerical_value(args, "electrical", "iterations", 1) == 32


def test_config_profile_and_explicit_precedence(tmp_path):
    path = config(
        tmp_path, {"electrical": {"iterations": 40}, "mechanics": {"skip_relative": 2e-8}}
    )
    args = argparse.Namespace(electrical_iterations=64)
    resolved = resolve_numerical_policy(
        "simulate", args, config_path=path, explicit_options=["--electrical-iterations"]
    )
    resolved.apply(args)
    assert args.electrical_iterations == 64
    assert resolved.value("mechanics", "skip_relative") == 2e-8
    assert "iteration_stopping" in resolved.overview()
    assert "owner:" in resolved.overview()
    assert resolved.to_dict()["sources"]["electrical"]["iterations"] == "explicit CLI"


@pytest.mark.parametrize(
    "groups",
    [
        {"typo": {}},
        {"electrical": {"typo": 2}},
        {"electrical": {"iterations": True}},
        {"electrical": {"iterations": 2.5}},
        {"electrical": {"relative": float("nan")}},
        {"admissibility": {"positive_jacobian": 1e-3}},
    ],
)
def test_invalid_overrides_fail(tmp_path, groups):
    with pytest.raises(ValueError):
        resolve_numerical_policy("simulate", config_path=config(tmp_path, groups))


def test_runtime_snapshot_and_legacy_fallback():
    owner = argparse.Namespace(numerical_policy={"groups": {"mechanics": {"skip_relative": 3e-8}}})
    assert numerical_value(owner, "mechanics", "skip_relative", 1e-8) == 3e-8
    assert numerical_value(object(), "mechanics", "skip_relative", 1e-8) == 1e-8


def test_duplicate_keys_rejected(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text('{"schema_version":1,"groups":{},"groups":{}}')
    with pytest.raises(ValueError, match="Duplicate"):
        resolve_numerical_policy("simulate", config_path=path)


def test_identity_runtime_changes_only(tmp_path):
    from cardioforger.core.numerical_policy import (
        numerical_policy_identity,
        pop_numerical_policy,
    )

    owner = argparse.Namespace(numerical_policy=resolve_numerical_policy("simulate"))
    assert numerical_policy_identity(owner) is None
    owner.numerical_policy = resolve_numerical_policy(
        "simulate", config_path=config(tmp_path, {"mechanics": {"linear_relative": 2e-10}})
    )
    identity = numerical_policy_identity(owner)
    assert identity["groups"] == {"mechanics": {"linear_relative": 2e-10}}
    saved = {"numerical_stopping": identity}
    assert pop_numerical_policy(saved) == identity
    assert saved == {}
    with pytest.raises(ValueError):
        pop_numerical_policy({"numerical_stopping": None})


def test_acceptance_relative_skip_and_explicit_override(tmp_path):
    args = argparse.Namespace(mechanical_tolerance=2e-7)
    policy = resolve_numerical_policy("simulate", args)
    assert policy.value("mechanics", "skip_relative") == 2e-8
    policy = resolve_numerical_policy(
        "simulate", args, config_path=config(tmp_path, {"mechanics": {"skip_relative": 5e-9}})
    )
    assert policy.value("mechanics", "skip_relative") == 5e-9


def test_registry_preserves_actual_constructor_defaults_and_snapshot():
    from cardioforger.core.numerical_policy import (
        numerical_policy_identity,
        with_actual_numerical_values,
    )

    policy = resolve_numerical_policy("simulate")
    owner = argparse.Namespace(numerical_policy=policy)
    assert numerical_value(owner, "passive_valves", "newton_iterations", 12) == 12
    actual = with_actual_numerical_values(owner, "passive_valves", {"newton_iterations": 12})
    assert actual["groups"]["passive_valves"]["newton_iterations"] == 12
    assert policy.value("passive_valves", "newton_iterations") == 8
    assert numerical_policy_identity(owner) is None


def test_actual_snapshot_keeps_explicit_overrides(tmp_path):
    from cardioforger.core.numerical_policy import with_actual_numerical_values

    policy = resolve_numerical_policy(
        "simulate", config_path=config(tmp_path, {"passive_valves": {"newton_iterations": 10}})
    )
    owner = argparse.Namespace(numerical_policy=policy)
    assert numerical_value(owner, "passive_valves", "newton_iterations", 12) == 10
    snapshot = with_actual_numerical_values(owner, "passive_valves", {"newton_iterations": 10})
    assert snapshot["sources"]["passive_valves"]["newton_iterations"] == "config"


def test_direct_constructor_actual_snapshot():
    from cardioforger.core.numerical_policy import with_actual_numerical_values

    owner = argparse.Namespace()
    snapshot = with_actual_numerical_values(owner, "electrical", {"relative": 3e-9})
    assert snapshot["command"] == "direct"
    assert numerical_value(owner, "electrical", "relative", 1e-10) == 3e-9


def test_export_roundtrip_excludes_inventory(tmp_path):
    policy = resolve_numerical_policy("simulate")
    exported = policy.to_config()
    assert set(exported) == {"schema_version", "groups"}
    assert "admissibility" not in exported["groups"]
    assert "dynamic_valves" not in exported["groups"]
    path = tmp_path / "export.json"
    path.write_text(json.dumps(exported))
    restored = resolve_numerical_policy("simulate", config_path=path)
    for group, values in exported["groups"].items():
        for key, value in values.items():
            assert restored.value(group, key) == value


def test_frozen_identity_anchor_survives_registry_default_change(monkeypatch):
    from dataclasses import replace

    from cardioforger.core import numerical_policy as module

    original = module.numerical_registry()
    monkeypatch.setattr(
        module,
        "numerical_registry",
        lambda: tuple(
            replace(item, default=3e-10)
            if (item.group, item.name) == ("electrical", "relative")
            else item
            for item in original
        ),
    )
    owner = argparse.Namespace(numerical_policy=module.resolve_numerical_policy("simulate"))
    # Registry-only entries never overwrite the actual original constructor target.
    assert module.numerical_value(owner, "electrical", "relative", 1e-10) == 1e-10
    # Even a changed definition cannot silently normalize the changed value away.
    assert module.numerical_policy_identity(owner)["groups"]["electrical"]["relative"] == 3e-10


def test_module_cpu_overview_and_export(capsys):
    from cardioforger.core.numerical_policy import main

    assert main(["--command", "simulate"]) == 0
    overview = capsys.readouterr().out
    assert "## mechanics" in overview
    assert "| Criterion | Value | Unit | Kind | Status | Provenance | Owner |" in overview
    assert "prepared constructor values are unknown" in overview
    assert main(["--command", "connected-flow-replay", "--format", "config"]) == 0
    config_payload = json.loads(capsys.readouterr().out)
    assert set(config_payload) == {"schema_version", "groups"}
    assert config_payload["groups"]["flow"]["iterations"] == 512


def test_one_global_config_resolves_stage_views_and_keeps_inactive_intent(tmp_path):
    from cardioforger.core.numerical_policy import (
        format_numerical_overview,
        with_actual_numerical_values,
    )

    path = config(tmp_path, {"mechanics": {"linear_relative": 3e-10}, "flow": {"iterations": 300}})
    simulate = resolve_numerical_policy("simulate", config_path=path)
    assert simulate.value("mechanics", "linear_relative") == 3e-10
    assert simulate.inactive_groups == {"flow": {"iterations": 300}}
    assert ("flow", "iterations") not in simulate.configured_keys
    assert "Inactive configured groups for this stage: flow" in format_numerical_overview(simulate)
    replay = resolve_numerical_policy("connected-flow-replay", config_path=path)
    assert replay.value("flow", "iterations") == 300
    assert replay.inactive_groups == {"mechanics": {"linear_relative": 3e-10}}
    assert replay.to_config()["groups"]["mechanics"]["linear_relative"] == 3e-10
    owner = argparse.Namespace(numerical_policy=simulate.to_dict())
    snapshot = with_actual_numerical_values(owner, "electrical", {"relative": 1e-10})
    assert snapshot["inactive_groups"] == simulate.inactive_groups


def test_inactive_group_still_validated_globally(tmp_path):
    with pytest.raises(ValueError, match="Unknown numerical criterion"):
        resolve_numerical_policy("simulate", config_path=config(tmp_path, {"flow": {"typo": 200}}))
