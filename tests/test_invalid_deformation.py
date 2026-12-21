"""Log-and-continue records: every cell and time beside the run, across resume."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from cardioforger.core.checkpoint import configuration_identity
from cardioforger.core.main_simulation import THIN_IAS_PROFILE, plan_main_simulation
from cardioforger.coupling.feedback_health import FEEDBACK_LABELS
from cardioforger.coupling.invalid_deformation import (
    DEFAULT_SIMULTANEOUS_LIMIT,
    INVALID_DEFORMATION_LABEL,
    LOG_FILE,
    STOP_FILE,
    InvalidDeformationLog,
    InvalidDeformationPolicy,
    read_summary,
)

LOG = InvalidDeformationPolicy.from_options("log")
STRICT = InvalidDeformationPolicy()


def counts(**values):
    return {label: values.get(label, 0) for label in FEEDBACK_LABELS}


def test_only_the_current_deformation_count_is_tolerated_up_to_the_limit():
    assert INVALID_DEFORMATION_LABEL in FEEDBACK_LABELS
    policy = InvalidDeformationPolicy.from_options("log", 2)
    assert not policy.rejects(counts())
    assert not policy.rejects(counts(feedback_current_invalid_deformation_count=2))
    assert policy.rejects(counts(feedback_current_invalid_deformation_count=3))
    for label in FEEDBACK_LABELS:
        if label != INVALID_DEFORMATION_LABEL:
            assert policy.rejects(counts(**{label: 1}))
            assert policy.rejects(
                counts(**{label: 1, "feedback_current_invalid_deformation_count": 1})
            )


def test_strict_rejects_any_count_and_keeps_old_identities():
    for label in FEEDBACK_LABELS:
        assert STRICT.rejects(counts(**{label: 1}))
    assert not STRICT.rejects(counts())
    assert STRICT.identity() is None
    assert STRICT.record() == {"mode": "strict"}
    assert LOG.identity() == {"mode": "log", "max_simultaneous_cells": DEFAULT_SIMULTANEOUS_LIMIT}


@pytest.mark.parametrize(
    ("mode", "limit"), (("strict", 3), ("log", -1), ("log", 1.5), ("log", True), ("other", None))
)
def test_invalid_policy_options_are_refused(mode, limit):
    with pytest.raises(ValueError):
        InvalidDeformationPolicy.from_options(mode, limit)


def test_limit_is_a_few_times_the_worst_seen():
    assert 3 * 57 <= DEFAULT_SIMULTANEOUS_LIMIT <= 5 * 57


def test_log_saves_cells_times_and_summary(tmp_path):
    log = InvalidDeformationLog(tmp_path, LOG)
    assert (tmp_path / LOG_FILE).read_text() == "time_s,cell\n"
    assert log.summary()["total_cells"] == 0
    log.record(0.003, [7, 9])
    log.record(0.0040000000001, [7, 9, 11])
    log.record(0.005, [11])
    summary = log.summary()
    assert summary["policy"] == "log"
    assert summary["limit"] == DEFAULT_SIMULTANEOUS_LIMIT
    assert summary["total_cells"] == 3
    assert summary["worst_simultaneous"] == 3
    assert summary["worst_simultaneous_time_s"] == pytest.approx(0.004, abs=1e-9)
    assert summary["affected_steps"] == 3
    assert summary["cell_steps"] == 6
    assert summary["hard_stop"] is None
    assert read_summary(tmp_path, LOG) == summary
    assert (tmp_path / LOG_FILE).read_text().splitlines()[1:3] == ["0.003000,7", "0.003000,9"]


def test_resume_in_place_keeps_earlier_rows_and_replaces_later_ones(tmp_path):
    log = InvalidDeformationLog(tmp_path, LOG)
    for time_s, cells in ((0.1, [1]), (0.2, [1, 2]), (0.3, [1, 2, 3])):
        log.record(time_s, cells)
    # A checkpoint at 0.2 was taken after the step that began at 0.1.
    resumed = InvalidDeformationLog(tmp_path, LOG, resume_clock_s=0.2000000000000003)
    assert resumed.summary()["cell_steps"] == 1
    assert resumed.summary()["worst_simultaneous"] == 1
    resumed.record(0.2, [5])
    assert resumed.summary()["total_cells"] == 2
    assert read_summary(tmp_path, LOG)["last_time_s"] == pytest.approx(0.2, abs=1e-9)


def test_crash_cut_last_line_is_dropped_on_resume(tmp_path):
    log = InvalidDeformationLog(tmp_path, LOG)
    log.record(0.1, [1, 2])
    with (tmp_path / LOG_FILE).open("a") as stream:
        stream.write("0.200000,1")
    resumed = InvalidDeformationLog(tmp_path, LOG, resume_clock_s=0.5)
    assert resumed.summary()["cell_steps"] == 2
    assert (tmp_path / LOG_FILE).read_text().endswith("0.100000,2\n")


def test_malformed_log_is_refused_not_guessed(tmp_path):
    (tmp_path / LOG_FILE).write_text("time_s,cell\nnonsense\n0.1,2\n")
    with pytest.raises(ValueError, match="Malformed"):
        InvalidDeformationLog(tmp_path, LOG, resume_clock_s=1.0)


def test_fresh_run_refuses_an_existing_log(tmp_path):
    InvalidDeformationLog(tmp_path, LOG)
    with pytest.raises(ValueError, match="already has"):
        InvalidDeformationLog(tmp_path, LOG)


def test_resume_into_a_new_directory_carries_the_source_log(tmp_path):
    seed, run = tmp_path / "seed", tmp_path / "run"
    seed.mkdir()
    run.mkdir()
    source = InvalidDeformationLog(seed, LOG)
    source.record(0.001, [4])
    source.record(0.002, [4, 5])
    resumed = InvalidDeformationLog(run, LOG, resume_clock_s=0.002, carry_from=seed / LOG_FILE)
    assert resumed.summary()["cell_steps"] == 1
    assert resumed.summary()["carried_from"] == str(seed / LOG_FILE)


def test_resume_from_a_strict_checkpoint_starts_an_empty_log(tmp_path):
    source, run = tmp_path / "strict", tmp_path / "run"
    source.mkdir()
    run.mkdir()
    log = InvalidDeformationLog(run, LOG, resume_clock_s=0.437, carry_from=source / LOG_FILE)
    assert log.summary()["total_cells"] == 0
    assert "carried_from" not in log.summary()


def test_hard_stop_is_saved_with_its_cells_and_moved_aside_on_resume(tmp_path):
    log = InvalidDeformationLog(tmp_path, LOG)
    log.record(0.1, [1])
    stop = {"time_s": 0.2, "count": 3, "limit": 2, "cells": [1, 2, 3]}
    log.record_stop(stop)
    summary = read_summary(tmp_path, LOG)
    assert summary["hard_stop"] == {"time_s": 0.2, "count": 3, "limit": 2}
    assert summary["total_cells"] == 1  # the rejected step is not an accepted row
    assert log.summary()["hard_stop"] == summary["hard_stop"]
    InvalidDeformationLog(tmp_path, LOG, resume_clock_s=0.2)
    assert read_summary(tmp_path, LOG)["hard_stop"] is None
    assert (tmp_path / f"{Path(STOP_FILE).stem}.previous1.json").is_file()


def test_missing_log_reads_as_unknown_not_zero(tmp_path):
    summary = read_summary(tmp_path, LOG)
    assert summary["total_cells"] is None
    assert summary["worst_simultaneous"] is None


def identity_heart(policy):
    electrical = SimpleNamespace(dt_seconds=1e-5, metadata=None)
    return SimpleNamespace(
        case=SimpleNamespace(metadata={}),
        runtime_settings_sha256="x",
        contact=None,
        feedback=None,
        electrical=electrical,
        invalid_deformation_policy=policy,
    )


def test_policy_is_in_the_recorded_configuration_only_when_it_logs():
    strict = configuration_identity(identity_heart(STRICT))
    logged = configuration_identity(identity_heart(LOG))
    assert "invalid_deformation_policy" not in strict
    assert logged["invalid_deformation_policy"]["mode"] == "log"
    assert {**logged, "invalid_deformation_policy": None}.keys() - {
        "invalid_deformation_policy"
    } == strict.keys()


def main_model(data):
    from test_main_simulation import main_model as prepared

    prepared(data)
    return data


def option(command, key):
    flag = f"--{key}"
    return command[command.index(flag) + 1] if flag in command else None


def test_launcher_logs_by_default_in_every_stage(tmp_path):
    plan = plan_main_simulation(main_model(tmp_path), tmp_path / "out", profile=THIN_IAS_PROFILE)
    assert plan["invalid_deformation_policy"] == LOG.record()
    assert [row["stage"] for row in plan["commands"]] == ["seed", "coupled"]
    for row in plan["commands"]:
        assert option(row["argv"], "invalid-deformation-policy") == "log"
        assert option(row["argv"], "invalid-deformation-limit") == str(DEFAULT_SIMULTANEOUS_LIMIT)
        assert "--allow-invalid-deformation-policy-change" not in row["argv"]


def test_launcher_strict_flag_restores_the_previous_commands(tmp_path):
    plan = plan_main_simulation(
        main_model(tmp_path),
        tmp_path / "out",
        profile=THIN_IAS_PROFILE,
        invalid_deformation="strict",
    )
    assert plan["invalid_deformation_policy"] == {"mode": "strict"}
    for row in plan["commands"]:
        assert not any("invalid-deformation" in str(value) for value in row["argv"])


def test_launcher_limit_and_resume_fork_flag(tmp_path):
    plan = plan_main_simulation(
        main_model(tmp_path),
        tmp_path / "out",
        profile=THIN_IAS_PROFILE,
        resume=tmp_path / "checkpoint.pt",
        invalid_deformation_limit=7,
    )
    command = plan["commands"][-1]["argv"]
    assert option(command, "invalid-deformation-limit") == "7"
    assert "--allow-invalid-deformation-policy-change" in command
    assert plan["invalid_deformation_policy"]["max_simultaneous_cells"] == 7


def test_raw_simulate_stays_strict_by_default(monkeypatch):
    from cardioforger import cli

    captured = {}
    monkeypatch.setattr(cli, "simulate", lambda args: captured.update(args=args) or 0)
    required = ["--case", "a", "--electrical", "b", "--mapping", "c", "--settings", "d"]
    cli.main(["simulate", *required, "--output", "e", "--device", "cpu", "--steps", "1"])
    assert captured["args"].invalid_deformation_policy == "strict"
    assert captured["args"].invalid_deformation_limit is None
    assert not captured["args"].allow_invalid_deformation_policy_change


def test_raw_simulate_refuses_a_limit_without_the_log_policy(monkeypatch):
    from cardioforger import cli

    monkeypatch.setattr(cli, "simulate", lambda args: 0)
    required = ["--case", "a", "--electrical", "b", "--mapping", "c", "--settings", "d"]
    with pytest.raises(SystemExit):
        cli.main(["simulate", *required, "--output", "e", "--invalid-deformation-limit", "5"])


def test_checkpoint_of_the_other_policy_needs_the_explicit_fork(tmp_path):
    from test_checkpoint import accepted_state, fake_heart

    from cardioforger.core.checkpoint import load_checkpoint, save_checkpoint

    path = tmp_path / "checkpoint.pt"
    state = accepted_state()
    save_checkpoint(path, fake_heart(), state)  # no policy attribute: an older strict run
    target = fake_heart()
    target.invalid_deformation_policy = LOG
    with pytest.raises(ValueError, match="invalid-deformation policy differs"):
        load_checkpoint(path, target)
    restored = load_checkpoint(path, target, allow_invalid_deformation_policy_change=True)
    assert restored.time_s == pytest.approx(state.time_s, abs=1e-12)
    fork = target.invalid_deformation_fork_provenance
    assert fork["source_policy"] == {"mode": "strict"}
    assert fork["policy"] == LOG.record()
    assert fork["start_time_s"] == pytest.approx(state.time_s, abs=1e-12)


def test_checkpoint_of_the_same_logging_policy_resumes_without_a_fork(tmp_path):
    from test_checkpoint import accepted_state, fake_heart

    from cardioforger.core.checkpoint import load_checkpoint, save_checkpoint

    path = tmp_path / "checkpoint.pt"
    source = fake_heart()
    source.invalid_deformation_policy = LOG
    save_checkpoint(path, source, accepted_state())
    target = fake_heart()
    target.invalid_deformation_policy = LOG
    load_checkpoint(path, target)
    assert not hasattr(target, "invalid_deformation_fork_provenance")


def run_cli(tmp_path, monkeypatch, *, steps, schedule, stop_at=None, resume=None):
    """Drive the real simulate loop on the CPU test double used by test_cli_reporting."""
    from dataclasses import replace

    import torch
    from test_checkpoint import accepted_state, fake_heart

    import cardioforger.cli as cli
    import cardioforger.core.case as case_module
    import cardioforger.coupling.coupled as coupled_module
    import cardioforger.coupling.mapping as mapping_module
    import cardioforger.electrical.electrophysiology as ep_module

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: "CPU test double")

    def load_case(path, device):
        case = fake_heart().case
        case.cells = torch.zeros((2, 4), dtype=torch.int64)
        return case

    monkeypatch.setattr(case_module, "load_case", load_case)
    monkeypatch.setattr(
        ep_module.Electrophysiology, "from_prepared", lambda path, device, *, cg_iterations: None
    )
    monkeypatch.setattr(mapping_module, "load_ep_mapping", lambda *args: None)
    monkeypatch.setattr(cli, "export_frame", lambda *args, **kwargs: None)

    def constructor(case, electrical, mapping, settings, **kwargs):
        heart = fake_heart(feedback=False)
        heart.case = case
        heart.mechanics = SimpleNamespace()
        heart.contact_force_mode = kwargs["contact_force_mode"]
        heart.pressure_globalization = kwargs["pressure_globalization"]
        heart.pressure_stopping = kwargs["pressure_stopping"]
        heart.acceptance_tolerances = kwargs["acceptance_tolerances"]
        heart.retry_policy = kwargs["retry_policy"]
        heart.invalid_deformation_policy = kwargs["invalid_deformation_policy"]
        heart.electrical.count = 5
        heart.last_diagnostics = torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0])
        heart.postdamping_volume_mismatch = torch.tensor(0.0)
        initial = accepted_state()
        initial.mechanics.position.zero_()
        heart.initial_state = lambda: replace(initial, time_s=0.0)

        def step(state, *, retry_on_failure=False):
            key = round(state.time_s * 1000)
            heart.last_step_invalid_deformation_cells = schedule.get(key)
            heart.last_step_invalid_deformation_stop = None
            if key == stop_at:
                heart.last_step_invalid_deformation_stop = {
                    "time_s": state.time_s,
                    "count": 3,
                    "limit": 2,
                    "cells": [1, 2, 3],
                }
                raise RuntimeError("Coupled step rejected: hard stop")
            return replace(state, time_s=state.time_s + 0.001)

        heart.step = step
        return heart

    monkeypatch.setattr(coupled_module, "CoupledHeart", constructor)
    args = SimpleNamespace(
        case=tmp_path,
        electrical=tmp_path,
        mapping=tmp_path,
        settings=tmp_path / "settings.xml",
        output=tmp_path / "run",
        device="cuda:0",
        steps=steps,
        coupling_iterations=8,
        linear_iterations=240,
        newton_iterations=4,
        electrical_iterations=32,
        cuda_graphs=False,
        retry_on_failure=False,
        checkpoint_every=1,
        export_every=1,
        physics_mode="corrected",
        newmark_mode="upstream",
        no_contact=False,
        feedback=None,
        resume=resume,
        invalid_deformation_policy="log",
        invalid_deformation_limit=2,
    )
    return cli.simulate(args)


def read_metrics(tmp_path):
    import json

    return json.loads((tmp_path / "run/metrics.json").read_text())


def test_simulate_loop_saves_cells_at_step_start_and_records_the_policy(tmp_path, monkeypatch):
    assert run_cli(tmp_path, monkeypatch, steps=3, schedule={1: [7, 8], 2: [8]}) == 0
    assert (tmp_path / "run" / LOG_FILE).read_text().splitlines() == [
        "time_s,cell",
        "0.001000,7",
        "0.001000,8",
        "0.002000,8",
    ]
    metrics = read_metrics(tmp_path)
    assert [row["invalid_deformation_cells"] for row in metrics["steps"]] == [0, 2, 1]
    assert metrics["invalid_deformation"]["total_cells"] == 2
    assert metrics["invalid_deformation"]["worst_simultaneous"] == 2
    assert metrics["configuration"]["invalid_deformation_policy"] == {
        "mode": "log",
        "max_simultaneous_cells": 2,
    }


def test_simulate_resume_in_place_continues_the_log(tmp_path, monkeypatch):
    assert run_cli(tmp_path, monkeypatch, steps=2, schedule={1: [7]}) == 0
    checkpoint = tmp_path / "run/checkpoint.pt"
    assert run_cli(tmp_path, monkeypatch, steps=2, schedule={2: [7, 9]}, resume=checkpoint) == 0
    summary = read_metrics(tmp_path)["invalid_deformation"]
    assert summary["total_cells"] == 2
    assert summary["cell_steps"] == 3
    assert summary["last_time_s"] == pytest.approx(0.002, abs=1e-9)
    assert (
        read_summary(tmp_path / "run", InvalidDeformationPolicy.from_options("log", 2))[
            "cell_steps"
        ]
        == 3
    )


def test_simulate_hard_stop_ends_the_run_and_saves_the_rejected_cells(tmp_path, monkeypatch):
    import json

    with pytest.raises(RuntimeError, match="hard stop"):
        run_cli(tmp_path, monkeypatch, steps=5, schedule={0: [7]}, stop_at=2)
    stop = json.loads((tmp_path / "run" / STOP_FILE).read_text())
    assert stop["cells"] == [1, 2, 3]
    metrics = read_metrics(tmp_path)
    assert len(metrics["steps"]) == 2
    assert metrics["invalid_deformation"]["hard_stop"]["count"] == 3
    assert metrics["invalid_deformation"]["total_cells"] == 1


@pytest.fixture(autouse=True)
def current_record_writer(monkeypatch):
    from beat_record_support import stub_orchestration_writer

    stub_orchestration_writer(monkeypatch)
