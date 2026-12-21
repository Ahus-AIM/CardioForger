"""Full-profile launches preserve solver ownership and explicit restart semantics."""

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from cardioforger.core.main_simulation import (
    THIN_IAS_PROFILE as DEFAULT_PROFILE,
)
from cardioforger.core.main_simulation import (
    _write_record,
    plan_main_simulation,
    run_main_simulation,
)


def option(command, key):
    return command[command.index("--" + key) + 1]


def main_model(data):
    for name in ("electrical-main", "ecg-main"):
        (data / "prepared" / name).mkdir(parents=True)
    record = {
        "schema": 1,
        "status": "complete",
        "model": "thin-ias-v6+conduction-av-v1",
        "anatomy": "thin-ias-v6",
        "electrical": "prepared/electrical-main",
        "ecg": "prepared/ecg-main",
    }
    (data / "main-prepared.json").write_text(json.dumps(record))


def test_prepared_model_selects_conduction_and_matching_ecg(tmp_path):
    main_model(tmp_path)
    plan = plan_main_simulation(tmp_path, tmp_path / "out", profile=DEFAULT_PROFILE)
    seed, coupled = plan["commands"]
    for row in (seed, coupled):
        assert option(row["argv"], "electrical") == str(tmp_path / "prepared/electrical-main")
        assert option(row["argv"], "case") == str(tmp_path / "prepared/mechanics")
    assert option(coupled["argv"], "ecg") == str(tmp_path / "prepared/ecg-main")
    assert plan["prepared_model"]["model"] == "thin-ias-v6+conduction-av-v1"
    assert "--shell-valves-replace-reduced-gates" not in coupled["argv"]
    assert "--experimental-mechanical-dt-ms" not in coupled["argv"]


def test_electrical_override_requires_explicit_matching_ecg(tmp_path):
    main_model(tmp_path)
    plan = plan_main_simulation(
        tmp_path, tmp_path / "out", electrical=tmp_path / "variant", profile=DEFAULT_PROFILE
    )
    command = plan["commands"][-1]["argv"]
    assert option(command, "electrical") == str(tmp_path / "variant")
    assert "--ecg" not in command


def test_changed_model_selection_fails_before_starting_simulation(tmp_path):
    main_model(tmp_path)
    plan = plan_main_simulation(tmp_path, tmp_path / "out", profile=DEFAULT_PROFILE)
    (tmp_path / "main-prepared.json").write_text("{}")
    with pytest.raises(ValueError, match="manifest changed"):
        run_main_simulation(plan)
    assert not (tmp_path / "out.main-run.json").exists()


def test_main_script_uses_its_worktree_with_a_foreign_editable_install(tmp_path):
    foreign = tmp_path / "other-checkout"
    package = foreign / "cardioforger/core"
    package.mkdir(parents=True)
    for directory in (package, package.parent, package.parent.parent):
        (directory / "__init__.py").touch()
    (package / "main_simulation.py").write_text(
        "raise RuntimeError('Imported the wrong checkout')\n"
    )
    script = Path(__file__).resolve().parents[1] / "scripts/run_main_simulation.py"
    output = tmp_path / "run"
    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "--heart",
            "karlsruhe",
            "--dry-run",
            "--output",
            str(output),
            "--profile",
            str(DEFAULT_PROFILE),
            "--data-dir",
            "data/main",
        ],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(foreign), "CUDA_VISIBLE_DEVICES": ""},
        check=True,
        capture_output=True,
        text=True,
    )
    plan = json.loads(result.stdout)
    assert plan["profile"] == json.loads(DEFAULT_PROFILE.read_text())["name"]
    assert plan["commands"][-1]["stage"] == "coupled"
    assert plan["data"] == str(tmp_path / "data/main")
    assert not output.exists()


def test_default_main_profile_runs_seed_then_the_existing_full_solver(tmp_path):
    plan = plan_main_simulation(
        tmp_path / "data", tmp_path / "run", steps=10, profile=DEFAULT_PROFILE
    )
    seed, coupled = plan["commands"]
    assert seed["stage"] == "seed" and coupled["stage"] == "coupled"
    for row in (seed, coupled):
        assert row["argv"][1:4] == ["-m", "cardioforger.cli", "simulate"]
        assert option(row["argv"], "linear-iterations") == "240"
        assert option(row["argv"], "newmark-mode") == "damped"
        assert "--passive-valves" in row["argv"]
    assert option(coupled["argv"], "shell-valves") == "both"
    assert option(coupled["argv"], "shell-valve-preset") == "v2"
    assert option(coupled["argv"], "shell-mitral-modulus-factor") == "0.1"
    assert option(coupled["argv"], "passive-valve-trial-recovery") == "substep"
    assert option(coupled["argv"], "resume") == str(tmp_path / "run-seed/checkpoint.pt")
    assert "--initialize-coarse-flow" in coupled["argv"]
    assert not (tmp_path / "run").exists()  # planning has no simulation side effects


def test_explicit_restart_keeps_saved_flow_unless_initialization_is_requested(tmp_path):
    for initialize in (False, True):
        plan = plan_main_simulation(
            tmp_path,
            tmp_path / "out",
            resume=tmp_path / "accepted/checkpoint.pt",
            initialize_coarse_flow=initialize,
            electrical=tmp_path / "ep-variant",
            ecg=tmp_path / "ecg",
            profile=DEFAULT_PROFILE,
        )
        assert len(plan["commands"]) == 1
        command = plan["commands"][0]["argv"]
        assert ("--initialize-coarse-flow" in command) is initialize
        assert option(command, "resume") == str(tmp_path / "accepted/checkpoint.pt")
        assert option(command, "electrical") == str(tmp_path / "ep-variant")
        assert option(command, "ecg-output") == str(tmp_path / "out/ecg")


def test_default_trial_recovery_preserves_v1_physics_and_execution(tmp_path):
    reference = DEFAULT_PROFILE.with_name("main_simulation_v1.json")
    original, current = (json.loads(path.read_text()) for path in (reference, DEFAULT_PROFILE))
    assert current["run_options"] == {
        **original["run_options"],
        "passive-valve-trial-recovery": "substep",
    }
    assert current["seed_options"] == original["seed_options"]
    assert current["run_flags"] == original["run_flags"]
    plan = plan_main_simulation(tmp_path, tmp_path / "out", profile=reference)
    # A schema-1 profile keeps the reference value it was written against (pinned).
    assert option(plan["commands"][-1]["argv"], "passive-valve-trial-recovery") == "reference"


def test_explicit_fused_cable_profile_preserves_the_original_physical_profile(tmp_path):
    profile = DEFAULT_PROFILE.with_name("main_simulation_v2.json")
    original, optimized = (
        json.loads(path.read_text())
        for path in (DEFAULT_PROFILE.with_name("main_simulation_v1.json"), profile)
    )
    expected = {**original["run_options"], "purkinje-solver": "conditional_fused_scalar"}
    assert optimized["run_options"] == expected
    assert optimized["seed_options"] == original["seed_options"]
    assert optimized["run_flags"] == original["run_flags"]
    plan = plan_main_simulation(tmp_path, tmp_path / "output", steps=4, profile=profile)
    assert option(plan["commands"][-1]["argv"], "purkinje-solver") == "conditional_fused_scalar"


@pytest.mark.parametrize("key", ["output", "electrical", "resume", "steps", "device"])
def test_profile_cannot_redirect_inputs_outputs_or_restart(key, tmp_path):
    spec = json.loads(DEFAULT_PROFILE.read_text())
    spec["run_options"][key] = "unexpected"
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="Invalid main profile option"):
        plan_main_simulation(tmp_path, tmp_path / "out", profile=path)


@pytest.mark.parametrize("filename", ["cli.py", "kernel.cu", "helpers.cuh", "configuration.json"])
def test_changed_runtime_sources_withhold_qualification(tmp_path, monkeypatch, filename):
    electrical = tmp_path / "prepared/electrical"
    electrical.mkdir(parents=True)
    (electrical / "manifest.json").write_text(
        json.dumps({"activation_sequence": {"conduction_system": {"test": True}}})
    )
    source = tmp_path / "source"
    cli = source / "src/cardioforger/cli.py"
    cli.parent.mkdir(parents=True)
    cli.write_text("# before\n")
    runtime = cli.with_name(filename)
    runtime.write_text("# before\n")

    def run(*args, **kwargs):
        runtime.write_text("# changed while running\n")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("cardioforger.core.main_simulation.subprocess.run", run)
    plan = plan_main_simulation(
        tmp_path, tmp_path / "out", resume=tmp_path / "accepted.pt", profile=DEFAULT_PROFILE
    )
    with pytest.raises(RuntimeError, match="sources changed"):
        run_main_simulation(plan, source_tree=source)
    record = json.loads((tmp_path / "out.main-run.json").read_text())
    assert record["status"] == "source_changed"
    assert record["changed_runtime_files"] == [f"src/cardioforger/{filename}"]
    assert Path(record["source_manifest"]).exists()


def test_completion_reader_never_observes_partially_written_json(tmp_path, monkeypatch):
    record = tmp_path / "run.main-run.json"
    record.write_text('{"status": "running"}')

    def partial_write(path, data):
        with path.open("w") as stream:
            middle = len(data) // 2
            stream.write(data[:middle])
            stream.flush()
            # Reproduce the observed reader exactly while a write is incomplete.
            assert json.loads(record.read_text()) == {"status": "running"}
            stream.write(data[middle:])

    monkeypatch.setattr(Path, "write_text", partial_write)
    _write_record(record, {"status": "complete"})
    assert json.loads(record.read_text()) == {"status": "complete"}


def coarse_companion(data, coarse):
    import hashlib

    for name in ("electrical", "feedback", "mapping", "ecg"):
        (coarse / name).mkdir(parents=True)
    record = {
        "schema": 1,
        "status": "complete",
        "model": "coarse-ep-nested-v1",
        "main_manifest_sha256": hashlib.sha256(
            (data / "main-prepared.json").read_bytes()
        ).hexdigest(),
        **{name: name for name in ("electrical", "feedback", "mapping", "ecg")},
    }
    (coarse / "coarse-ep-prepared.json").write_text(json.dumps(record))


def test_coarse_ep_companion_replaces_all_ep_inputs_in_seed_and_run(tmp_path):
    data, coarse = tmp_path / "main", tmp_path / "coarse"
    main_model(data)
    coarse_companion(data, coarse)
    default = plan_main_simulation(data, tmp_path / "fine", profile=DEFAULT_PROFILE)
    assert "coarse_ep" not in default
    plan = plan_main_simulation(data, tmp_path / "out", coarse_ep=coarse, profile=DEFAULT_PROFILE)
    for row in plan["commands"]:
        for key in ("electrical", "mapping", "feedback"):
            assert option(row["argv"], key) == str(coarse / key)
        assert option(row["argv"], "case") == str(data / "prepared/mechanics")
    assert option(plan["commands"][-1]["argv"], "ecg") == str(coarse / "ecg")
    assert plan["coarse_ep"]["model"] == "coarse-ep-nested-v1"
    with pytest.raises(ValueError, match="no EP/ECG override"):
        plan_main_simulation(
            data, tmp_path / "x", coarse_ep=coarse, ecg=tmp_path / "ecg", profile=DEFAULT_PROFILE
        )


def test_coarse_ep_companion_of_another_main_model_is_rejected(tmp_path):
    data, coarse = tmp_path / "main", tmp_path / "coarse"
    main_model(data)
    coarse_companion(data, coarse)
    record = json.loads((data / "main-prepared.json").read_text())
    record["note"] = "different preparation"
    (data / "main-prepared.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="different main model"):
        plan_main_simulation(data, tmp_path / "out", coarse_ep=coarse, profile=DEFAULT_PROFILE)


def test_numerics_config_overrides_coupled_profile_and_preserves_seed(tmp_path):
    config = tmp_path / "numerics.json"
    config.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "groups": {
                    "electrical": {"acceptance_relative": 1e-8, "iterations": 47},
                    "flow": {"relative": 2e-5},
                },
            }
        )
    )
    kwargs = {"profile": DEFAULT_PROFILE}
    baseline = plan_main_simulation(tmp_path, tmp_path / "run", **kwargs)
    explicit_none = plan_main_simulation(tmp_path, tmp_path / "run", numerics_config=None, **kwargs)
    changed = plan_main_simulation(tmp_path, tmp_path / "run", numerics_config=config, **kwargs)
    assert baseline == explicit_none
    assert baseline["commands"][0] == changed["commands"][0]
    command = changed["commands"][-1]["argv"]
    assert option(command, "electrical-tolerance") == "1e-08"
    assert option(command, "electrical-iterations") == "47"
    assert option(command, "numerics-config") == str(config.resolve())
    assert "--boundary-rtol" not in command


def test_numerics_config_replaces_replay_profile_values_for_active_command(tmp_path):
    from cardioforger.core.main_simulation import apply_numerics_config

    config = tmp_path / "numerics.json"
    config.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "groups": {"electrical": {"iterations": 47}, "flow": {"relative": 2e-5}},
            }
        )
    )
    command = ["connected-flow-replay", "--boundary-rtol", "1e-4"]
    apply_numerics_config(command, config, command_name="connected-flow-replay")
    assert option(command, "boundary-rtol") == "2e-05"
    assert command.count("--boundary-rtol") == 1
    assert "--electrical-iterations" not in command
    assert option(command, "numerics-config") == str(config.resolve())


def test_main_script_forwards_numerics_config_without_changing_seed(tmp_path):
    config = tmp_path / "numerics.json"
    config.write_text(
        json.dumps({"schema_version": 1, "groups": {"electrical": {"acceptance_relative": 2e-7}}})
    )
    script = Path(__file__).resolve().parents[1] / "scripts/run_main_simulation.py"
    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "--heart",
            "karlsruhe",
            "--dry-run",
            "--output",
            str(tmp_path / "run"),
            "--profile",
            str(DEFAULT_PROFILE),
            "--data-dir",
            str(tmp_path / "data"),
            "--numerics-config",
            str(config),
        ],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        check=True,
        capture_output=True,
        text=True,
    )
    seed, coupled = json.loads(result.stdout)["commands"]
    assert "--numerics-config" not in seed["argv"]
    assert option(coupled["argv"], "numerics-config") == str(config.resolve())
    assert option(coupled["argv"], "electrical-tolerance") == "2e-07"


def failing_launch(tmp_path, monkeypatch, *, checkpoint=False):
    """A resumed plan whose only stage writes 40 log lines and fails; returns (plan, source)."""
    electrical = tmp_path / "prepared/electrical"
    electrical.mkdir(parents=True)
    (electrical / "manifest.json").write_text(
        json.dumps({"activation_sequence": {"conduction_system": {"test": True}}})
    )
    source = tmp_path / "source"
    cli = source / "src/cardioforger/cli.py"
    cli.parent.mkdir(parents=True)
    cli.write_text("# cli\n")
    outcome = {"code": 1}

    def run(argv, *, stdout, **kwargs):
        output = Path(option(argv, "output"))
        output.mkdir()
        (output / "invalid-deformation-cells.csv").write_text("time_s\n")
        if checkpoint:
            (output / "checkpoint.pt").write_bytes(b"state")
        stdout.write("".join(f"line {index}\n" for index in range(40)))
        stdout.write("RuntimeError: CUDA conditional graph operation failed: 901\n")
        stdout.flush()
        return SimpleNamespace(returncode=outcome["code"])

    monkeypatch.setattr("cardioforger.core.main_simulation.subprocess.run", run)
    plan = plan_main_simulation(
        tmp_path, tmp_path / "out", resume=tmp_path / "accepted.pt", profile=DEFAULT_PROFILE
    )
    return plan, source, outcome


def test_failed_stage_names_the_stage_and_shows_the_end_of_its_log(tmp_path, monkeypatch, capsys):
    plan, source, _ = failing_launch(tmp_path, monkeypatch)
    with pytest.raises(subprocess.CalledProcessError) as caught:
        run_main_simulation(plan, source_tree=source)
    error = caught.value
    assert error.stage == "coupled" and error.returncode == 1
    assert str(error).startswith("Stage 'coupled' failed with exit code 1; log: ")
    assert str(tmp_path / "out.log") in str(error) and "--case" not in str(error)
    shown = capsys.readouterr().err.splitlines()
    assert shown[0] == (
        f"Stage 'coupled' failed with exit code 1. Last 30 lines of {tmp_path / 'out.log'}:"
    )
    assert len(shown) == 31
    assert shown[1] == "  line 11"
    assert shown[-1] == "  RuntimeError: CUDA conditional graph operation failed: 901"
    assert json.loads((tmp_path / "out.main-run.json").read_text())["status"] == "failed"


def test_launch_whose_first_stage_failed_without_a_checkpoint_can_be_repeated(
    tmp_path, monkeypatch, capsys
):
    plan, source, outcome = failing_launch(tmp_path, monkeypatch)
    with pytest.raises(subprocess.CalledProcessError):
        run_main_simulation(plan, source_tree=source)
    outcome["code"] = 0
    record = run_main_simulation(plan, source_tree=source)
    aside = tmp_path / "out.failed-attempt1"
    assert record["status"] == "complete"
    assert record["previous_failed_attempt"] == str(aside)
    assert f"its files were moved to {aside}" in capsys.readouterr().err
    # Nothing of the failed attempt was deleted.
    assert sorted(path.name for path in aside.iterdir()) == [
        "out",
        "out.log",
        "out.main-run.json",
        "out.source-manifest.json",
    ]
    assert json.loads((aside / "out.main-run.json").read_text())["status"] == "failed"
    assert (aside / "out/invalid-deformation-cells.csv").is_file()
    # A complete run is never set aside.
    with pytest.raises(FileExistsError):
        run_main_simulation(plan, source_tree=source)
    assert not (tmp_path / "out.failed-attempt2").exists()


def test_failed_attempt_with_a_checkpoint_still_needs_a_fresh_output(tmp_path, monkeypatch):
    plan, source, _ = failing_launch(tmp_path, monkeypatch, checkpoint=True)
    with pytest.raises(subprocess.CalledProcessError):
        run_main_simulation(plan, source_tree=source)
    with pytest.raises(FileExistsError, match="fresh output"):
        run_main_simulation(plan, source_tree=source)
    assert (tmp_path / "out/checkpoint.pt").is_file()
    assert not (tmp_path / "out.failed-attempt1").exists()
