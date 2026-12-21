"""Built-in solver policy of ``simulate``: defaults, reference pins and the default plan."""

import json
from types import SimpleNamespace

import pytest

from cardioforger import cli
from cardioforger.core import main_simulation
from cardioforger.core.simulate_defaults import (
    EXECUTION_DEFAULTS,
    REFERENCE_DEFAULTS,
    pin_reference_defaults,
    resolve_solver_dependent_defaults,
)

INPUTS = ["simulate"] + [
    token
    for flag in ("case", "electrical", "mapping", "settings", "output")
    for token in ("--" + flag, "/x/" + flag)
]

# The solver options that the default plan passed explicitly until.
FORMER_DEFAULT_PLAN = [
    "--electrical-solver",
    "conditional_fp32_audited",
    "--mechanical-vector-backend",
    "fused_reduce",
    "--linear-operator",
    "assembled_full",
    "--linear-termination",
    "conditional",
    "--newton-iterations",
    "4",
    "--linear-iterations",
    "240",
    "--coupling-iterations",
    "4",
    "--electrical-iterations",
    "32",
    "--fiber-stretch-backend",
    "fused",
    "--cuda-graphs",
    "--skip-converged-linear-solves",
    "--retry-on-failure",
    "--passive-valve-gradient-backend",
    "reuse",
    "--coarse-interface-recovery",
    "cached_restart",
    "--passive-valve-trial-recovery",
    "substep",
    "--preconditioner",
    "amg",
    "--preconditioner-reuse",
    "8",
    "--metrics-write-every",
    "10",
    "--coarse-joint-linear-tolerance",
    "0.001",
    "--purkinje-solver",
    "conditional_fp32_audited",
    "--purkinje-iterations",
    "32",
    "--electrical-timestep-us",
    "10",
    "--shell-aortic-graph-dtype",
    "float32",
    "--shell-aortic-steps-per-replay",
    "25",
    "--shell-aortic-wall-candidates",
    "128",
    "--shell-aortic-wall-execution",
    "static_closest_cached",
    "--shell-aortic-force-execution",
    "hybrid_device_bp",
    "--ionic-execution",
    "selective_fp32",
    "--frame-write-execution",
    "threaded",
    "--checkpoint-hash-execution",
    "background",
    "--electrical-tolerance",
    "1e-06",
    "--electrical-fp32-refresh",
    "operator_revision",
    "--inexact-newton",
    "--coarse-joint-newton",
    "--newton-exit-when-converged",
    "--coarse-allow-converged-seed",
    "--force-only-residuals",
]


def resolved(argv, monkeypatch):
    """The namespace ``simulate`` would run with, without running it."""
    captured = []
    monkeypatch.setattr(cli, "simulate", lambda args: captured.append(args) or 0)
    assert cli.main(list(argv)) == 0
    values = dict(vars(captured[0]))
    values.pop("numerical_policy")
    snapshot = values.pop("numerical_policy_snapshot")
    return values, snapshot["groups"]


def test_tables_cover_the_same_options():
    assert set(EXECUTION_DEFAULTS) == set(REFERENCE_DEFAULTS)
    assert all(EXECUTION_DEFAULTS[key] != value for key, value in REFERENCE_DEFAULTS.items())


def test_simulate_takes_the_production_policy_without_options(monkeypatch):
    values, groups = resolved(INPUTS, monkeypatch)
    for key, value in EXECUTION_DEFAULTS.items():
        assert values[key.replace("-", "_")] == value, key
    assert values["electrical_tolerance"] == 1e-6
    assert values["purkinje_iterations"] == 32
    assert groups["electrical"]["acceptance_relative"] == 1e-6
    assert groups["electrical"]["purkinje_iterations"] == 32
    assert groups["coupling"]["iterations"] == 4
    assert groups["coupling"]["joint_linear_relative"] == 1e-3


def test_no_option_equals_the_former_explicit_default_plan(monkeypatch):
    bare, bare_groups = resolved(INPUTS, monkeypatch)
    explicit, explicit_groups = resolved([*INPUTS, *FORMER_DEFAULT_PLAN], monkeypatch)
    assert bare == explicit
    assert bare_groups == explicit_groups


def test_reference_pins_restore_every_former_default(monkeypatch):
    values, groups = resolved(pin_reference_defaults(list(INPUTS)), monkeypatch)
    for key, value in REFERENCE_DEFAULTS.items():
        assert values[key.replace("-", "_")] == value, key
    # Unset with any other solver: 2e-10 acceptance and the cable module's own cap.
    assert values["electrical_tolerance"] is None
    assert values["purkinje_iterations"] is None
    assert groups["electrical"]["acceptance_relative"] == 2e-10
    assert groups["electrical"]["purkinje_iterations"] == 20


def test_pins_keep_stated_options():
    command = ["--preconditioner", "spatial8", "--cuda-graphs", "--no-inexact-newton"]
    pinned = pin_reference_defaults(list(command))
    assert pinned[: len(command)] == command
    assert pinned.count("--preconditioner") == 1
    assert "--no-cuda-graphs" not in pinned and "--inexact-newton" not in pinned
    assert pinned[pinned.index("--linear-operator") + 1] == "element"
    assert "--no-shell-valve-overlap-ep" in pinned


def test_explicit_tolerance_and_cable_budget_are_kept():
    args = SimpleNamespace(
        electrical_solver="conditional_fp32_audited",
        purkinje_solver="conditional_fp32_audited",
        electrical_tolerance=1e-8,
        purkinje_iterations=24,
    )
    resolve_solver_dependent_defaults(args)
    assert (args.electrical_tolerance, args.purkinje_iterations) == (1e-8, 24)
    args = SimpleNamespace(electrical_solver="fixed", purkinje_solver="conditional_fused_scalar")
    resolve_solver_dependent_defaults(args)
    assert not hasattr(args, "electrical_tolerance") and not hasattr(args, "purkinje_iterations")


def _coupled(profile, tmp_path, **options):
    plan = main_simulation.plan_main_simulation(
        tmp_path, tmp_path / "out", profile=profile, **options
    )
    return plan["commands"][-1]["argv"]


def test_default_plan_states_no_solver_option(tmp_path, monkeypatch):
    profile = json.loads(main_simulation.DEFAULT_PROFILE.read_text())
    # Plan the profile's options without the prepared model that its stack contract needs.
    profile.pop("model")
    profile["run_options"]["shell-right-valves"] = str(tmp_path / "ring-valves")
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(profile))
    argv = _coupled(path, tmp_path, resume=tmp_path / "checkpoint.pt")
    stated = {token[2:].removeprefix("no-") for token in argv if token.startswith("--")}
    assert not stated & set(EXECUTION_DEFAULTS)
    assert not stated & {"newton-iterations", "linear-iterations", "electrical-iterations"}
    assert not stated & {"purkinje-iterations", "electrical-tolerance", "amg-sweeps"}
    values, _ = resolved(argv[3:], monkeypatch)
    explicit, _ = resolved([*argv[3:], *FORMER_DEFAULT_PLAN], monkeypatch)
    assert values == explicit


@pytest.mark.parametrize("name", ["main_simulation_v1.json", "main_simulation_full_v1.json"])
def test_schema_1_profiles_and_every_seed_keep_the_reference_recipe(name, tmp_path, monkeypatch):
    profile = main_simulation.DEFAULT_PROFILE.with_name(name)
    spec = json.loads(profile.read_text())
    assert spec["schema"] == 1
    plan = main_simulation.plan_main_simulation(tmp_path, tmp_path / "out", profile=profile)
    for command in plan["commands"]:
        values, _ = resolved(command["argv"][3:], monkeypatch)
        stated = {
            **({} if command["stage"] == "seed" else spec["run_options"]),
            **(spec["seed_options"] if command["stage"] == "seed" else {}),
        }
        flags = () if command["stage"] == "seed" else spec["run_flags"]
        for key, value in REFERENCE_DEFAULTS.items():
            if key in stated or key in flags or "--" + key in command["argv"]:
                continue
            assert values[key.replace("-", "_")] == value, (command["stage"], key)


def test_default_seed_keeps_the_reference_recipe(tmp_path, monkeypatch):
    profile = json.loads(main_simulation.DEFAULT_PROFILE.read_text())
    profile.pop("model")
    profile["run_options"]["shell-right-valves"] = str(tmp_path / "ring-valves")
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(profile))
    plan = main_simulation.plan_main_simulation(tmp_path, tmp_path / "out", profile=path)
    seed = next(c["argv"] for c in plan["commands"] if c["stage"] == "seed")
    values, _ = resolved(seed[3:], monkeypatch)
    assert values["electrical_solver"] == "conditional_fused_scalar"
    assert values["ionic_execution"] == "specialized_scheduled"
    assert values["preconditioner"] == "element"
    assert values["mechanical_vector_backend"] == "fused"
    assert values["electrical_tolerance"] is None


def test_overlap_default_follows_the_attached_shells():
    from cardioforger.coupling.shell_overlap import LaggedShellOverlap

    assert not LaggedShellOverlap.applies(SimpleNamespace())
    assert not LaggedShellOverlap.applies(
        SimpleNamespace(coarse_flow=SimpleNamespace(area_override=None))
    )
    with pytest.raises(ValueError, match="exact fixed-frame ShellHeartValves"):
        LaggedShellOverlap(SimpleNamespace())
