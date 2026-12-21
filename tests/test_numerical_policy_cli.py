"""Numerical policy CLI precedence is resolved before CPU-only dispatch doubles."""

import json
from pathlib import Path

import pytest

from cardioforger import cli


def simulation_flags():
    flags = ["simulate"]
    for name in ("case", "electrical", "mapping", "settings", "output"):
        flags.extend(["--" + name, "/unused"])
    return flags


def write_policy(tmp_path, groups):
    path = tmp_path / "numerics.json"
    path.write_text(json.dumps({"schema_version": 1, "groups": groups}))
    return path


def test_default_policy_preserves_simulation_parser_values(monkeypatch):
    seen = []
    monkeypatch.setattr(cli, "simulate", lambda args: seen.append(args) or 0)
    assert cli.main(simulation_flags()) == 0
    assert seen[0].electrical_iterations == 32
    assert seen[0].numerics_config is None
    assert seen[0].allow_numerical_policy_change is False
    assert isinstance(seen[0].numerical_policy_snapshot, dict)


@pytest.mark.parametrize(
    "override",
    (
        [],
        ["--electrical-iterations", "51"],
        ["--electrical-iterations=51"],
    ),
)
def test_policy_populates_existing_flags_and_explicit_cli_wins(tmp_path, monkeypatch, override):
    path = write_policy(tmp_path, {"electrical": {"iterations": 47}})
    seen = []
    monkeypatch.setattr(cli, "simulate", lambda args: seen.append(args) or 0)
    cli.main([*simulation_flags(), "--numerics-config", str(path), *override])
    assert seen[0].electrical_iterations == (51 if override else 47)
    assert seen[0].numerics_config == path
    json.dumps(seen[0].numerical_policy_snapshot)


def test_connected_replay_resolves_before_dispatch(tmp_path, monkeypatch):
    from cardioforger.flow import connected_flow_replay

    path = write_policy(tmp_path, {"flow": {"iterations": 17}})
    seen = []
    monkeypatch.setattr(connected_flow_replay, "run", lambda args: seen.append(args) or 0)
    assert (
        cli.main(
            [
                "connected-flow-replay",
                "--source",
                "/unused",
                "--output",
                "/unused",
                "--numerics-config",
                str(path),
                "--boundary-iterations=19",
            ]
        )
        == 0
    )
    assert seen[0].source == Path("/unused")
    assert seen[0].boundary_iterations == 19
    assert isinstance(seen[0].numerical_policy_snapshot, dict)


def test_invalid_policy_fails_before_simulation_dispatch(tmp_path, monkeypatch):
    path = write_policy(tmp_path, {"electrical": {"iterations": -1}})
    seen = []
    monkeypatch.setattr(cli, "simulate", lambda args: seen.append(args))
    with pytest.raises(SystemExit) as error:
        cli.main([*simulation_flags(), "--numerics-config", str(path)])
    assert error.value.code == 2
    assert not seen


def test_numerical_checkpoint_fork_permission_is_explicit(monkeypatch):
    seen = []
    monkeypatch.setattr(cli, "simulate", lambda args: seen.append(args) or 0)
    cli.main([*simulation_flags(), "--allow-numerical-policy-change"])
    assert seen[0].allow_numerical_policy_change is True


def test_actual_prepared_options_replace_registry_snapshot_defaults():
    from types import SimpleNamespace

    from cardioforger.core.numerical_policy import resolve_numerical_policy

    policy = resolve_numerical_policy("simulate")
    options = SimpleNamespace(
        newton_iterations=12, relative_tolerance=3e-6, absolute_tolerance_nm=2e-10
    )
    heart = SimpleNamespace(
        numerical_policy=policy,
        electrical=SimpleNamespace(cg_iterations=41, rtol=3e-10, conduction=None),
        passive_valves=SimpleNamespace(models=[SimpleNamespace(options=options)]),
    )
    args = SimpleNamespace()
    cli._resolve_actual_simulation_numerics(args, heart)
    groups = args.numerical_policy_snapshot["groups"]
    assert groups["electrical"]["iterations"] == 41
    assert groups["electrical"]["relative"] == 3e-10
    assert groups["passive_valves"]["newton_iterations"] == 12
    assert groups["passive_valves"]["relative_tolerance"] == 3e-6
    assert policy.groups["passive_valves"]["newton_iterations"] == 8
