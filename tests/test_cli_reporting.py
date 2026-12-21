"""CPU checks for resume provenance and cumulative CLI reporting."""

import json
from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest
from test_checkpoint import accepted_state, fake_heart

from cardioforger.solvers.linear_options import LinearSolveOptions


def test_simulation_cli_has_one_current_physics_policy(monkeypatch):
    import cardioforger.cli as cli

    captured = []
    monkeypatch.setattr(cli, "simulate", lambda args: captured.append(args) or 0)
    argv = ["simulate"]
    for flag in ("case", "electrical", "mapping", "settings", "output"):
        argv.extend(("--" + flag, "/unused"))
    assert cli.main(argv) == 0
    assert not hasattr(captured[0], "physics_mode")
    with pytest.raises(SystemExit):
        cli.main([*argv, "--physics-mode", "upstream"])


@pytest.mark.parametrize(
    ("physics_mode", "constitutive_mode", "contact_force_mode"),
    (("corrected", "energy", "balanced"),),
)
@pytest.mark.parametrize("retry_enabled", (False, True))
@pytest.mark.parametrize("newmark_mode", ("upstream", "damped"))
def test_cli_resume_appends_history_and_preserves_displacement_origin(
    tmp_path,
    monkeypatch,
    physics_mode,
    constitutive_mode,
    contact_force_mode,
    retry_enabled,
    newmark_mode,
):
    import torch

    import cardioforger.cli as cli
    import cardioforger.core.case as case_module
    import cardioforger.coupling.coupled as coupled_module
    import cardioforger.coupling.mapping as mapping_module
    import cardioforger.electrical.electrophysiology as ep_module

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: "CPU test double")
    loaded_modes = []
    electrical_budgets = []

    def load_case(path, device):
        constitutive_mode = "energy"
        loaded_modes.append(constitutive_mode)
        case = fake_heart().case
        case.metadata["constitutive_mode"] = constitutive_mode
        case.cells = torch.zeros((2, 4), dtype=torch.int64)
        return case

    monkeypatch.setattr(case_module, "load_case", load_case)

    def from_prepared(path, device, *, cg_iterations):
        electrical_budgets.append(cg_iterations)

    monkeypatch.setattr(ep_module.Electrophysiology, "from_prepared", from_prepared)
    monkeypatch.setattr(mapping_module, "load_ep_mapping", lambda *args: None)
    monkeypatch.setattr(cli, "export_frame", lambda *args, **kwargs: None)
    hearts = []

    def constructor(case, electrical, mapping, settings, **kwargs):
        heart = fake_heart(feedback=False)
        heart.case = case
        heart.mechanics = SimpleNamespace()
        heart.contact_force_mode = kwargs["contact_force_mode"]
        heart.pressure_globalization = kwargs["pressure_globalization"]
        heart.pressure_stopping = kwargs["pressure_stopping"]
        heart.acceptance_tolerances = kwargs["acceptance_tolerances"]
        heart.retry_policy = kwargs["retry_policy"]
        heart.electrical.count = 5
        heart.last_diagnostics = torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0])
        heart.postdamping_volume_mismatch = torch.tensor(0.0)
        initial = accepted_state()
        initial.mechanics.position.zero_()
        heart.initial_state = lambda: replace(initial, time_s=0.0)

        def step(state, *, retry_on_failure=False):
            if retry_on_failure:
                heart.last_step_solver_budgets = {
                    "newton": 6,
                    "bicgstab": 240,
                    "electrical_pcg": 32,
                    "pressure_coupling": 8,
                    "cuda_graphs": heart.mechanics.use_cuda_graph,
                    "linear_solve_options": asdict(heart.mechanics.linear_solve_options),
                }
                heart.last_step_retry_count = 1
                heart.last_step_attempt_diagnostics = [[1e-6, 1, 0, 0, 0], [0, 1, 0, 0, 0]]
                heart.last_step_attempt_solver_budgets = [heart.last_step_solver_budgets] * 2
                heart.last_step_attempt_strategies = ["configured", "conservative"]
            delta = torch.zeros_like(state.mechanics.position)
            delta[:, 0] = 0.001
            return replace(
                state,
                mechanics=replace(state.mechanics, position=state.mechanics.position + delta),
                time_s=state.time_s + 0.001,
            )

        heart.step = step
        hearts.append(heart)
        return heart

    monkeypatch.setattr(coupled_module, "CoupledHeart", constructor)
    args = SimpleNamespace(
        case=tmp_path,
        electrical=tmp_path,
        mapping=tmp_path,
        settings=tmp_path / "settings.xml",
        output=tmp_path / "run",
        device="cuda:0",
        steps=2,
        coupling_iterations=8,
        linear_iterations=240,
        newton_iterations=4,
        electrical_iterations=32,
        cuda_graphs=False,
        retry_on_failure=False,
        checkpoint_every=1,
        export_every=1,
        physics_mode=physics_mode,
        newmark_mode=newmark_mode,
        no_contact=False,
        feedback=None,
        resume=None,
    )
    assert cli.simulate(args) == 0
    first = json.loads((args.output / "metrics.json").read_text())
    args.resume = args.output / "checkpoint.pt"
    args.linear_iterations = 120
    args.electrical_iterations = 16
    args.coupling_iterations = 4
    args.cuda_graphs = True
    args.retry_on_failure = retry_enabled
    assert cli.simulate(args) == 0
    resumed = json.loads((args.output / "metrics.json").read_text())
    assert resumed["steps"][:2] == first["steps"]
    assert [row["time_s"] for row in resumed["steps"]] == [0.001, 0.002, 0.003, 0.004]
    assert [row["maximum_displacement_mm"] for row in resumed["steps"]] == pytest.approx(
        [1, 2, 3, 4]
    )
    assert resumed["run_id"] == first["run_id"]
    assert resumed["displacement_reference_time_s"] == 0.0
    assert resumed["segment_start_time_s"] == 0.002
    assert loaded_modes == [constitutive_mode, constitutive_mode]
    assert all(heart.contact_force_mode == contact_force_mode for heart in hearts)
    assert all(heart.mechanics.newmark_options.mode == newmark_mode for heart in hearts)
    assert first["configuration"] == resumed["configuration"]
    assert ("newmark_integration" in first["configuration"]) == (newmark_mode == "damped")
    assert first["solver_budgets"] == {
        "newton": 4,
        "bicgstab": 240,
        "electrical_pcg": 32,
        "pressure_coupling": 8,
        "cuda_graphs": False,
        "linear_solve_options": asdict(LinearSolveOptions()),
    }
    assert resumed["solver_budgets"] == {
        "newton": 4,
        "bicgstab": 120,
        "electrical_pcg": 16,
        "pressure_coupling": 4,
        "cuda_graphs": True,
        "linear_solve_options": asdict(LinearSolveOptions()),
    }
    used_budgets = dict(resumed["solver_budgets"])
    if retry_enabled:
        used_budgets.update(newton=6, bicgstab=240, electrical_pcg=32, pressure_coupling=8)
    assert [row["solver_budgets"] for row in resumed["steps"]] == [
        first["solver_budgets"],
        first["solver_budgets"],
        used_budgets,
        used_budgets,
    ]
    assert [row["solver_retry_count"] for row in resumed["steps"]] == [
        0,
        0,
        int(retry_enabled),
        int(retry_enabled),
    ]
    assert electrical_budgets == [32, 16]
    assert [heart.mechanics.linear_iterations for heart in hearts] == [240, 120]
    assert [heart.mechanics.newton_iterations for heart in hearts] == [4, 4]
    assert [heart.mechanics.use_cuda_graph for heart in hearts] == [False, True]

    # A new output directory retains the original displacement origin, too.
    args.output = tmp_path / "continued-elsewhere"
    assert cli.simulate(args) == 0
    separate = json.loads((args.output / "metrics.json").read_text())
    assert [row["maximum_displacement_mm"] for row in separate["steps"]] == pytest.approx([5, 6])
    assert separate["displacement_reference_time_s"] == 0.0


@pytest.mark.parametrize("mismatch", ("run", "configuration", "time", "origin", "unordered"))
def test_resume_rejects_unrelated_or_stale_output_history(tmp_path, mismatch):
    from cardioforger.cli import report_history
    from cardioforger.core.checkpoint import configuration_identity, initialize_reporting

    heart, state = fake_heart(), accepted_state()
    initialize_reporting(heart, state)
    previous = {
        "run_id": heart.run_id,
        "configuration": configuration_identity(heart),
        "displacement_reference_time_s": heart.displacement_reference_time_s,
        "steps": [{"time_s": state.time_s}],
    }
    if mismatch == "run":
        previous["run_id"] = "another-run"
    elif mismatch == "configuration":
        previous["configuration"]["runtime_settings_sha256"] = "changed-settings"
    elif mismatch == "time":
        previous["steps"][0]["time_s"] += 0.001
    elif mismatch == "origin":
        previous["displacement_reference_time_s"] = 0.0
    else:
        previous["steps"] = [{"time_s": 0.003}, {"time_s": 0.002}]
    metrics = tmp_path / "metrics.json"
    metrics.write_text(json.dumps(previous))
    original = metrics.read_bytes()
    with pytest.raises(ValueError):
        report_history(tmp_path, heart, state, resume=True)
    assert metrics.read_bytes() == original


def test_existing_output_is_preserved_without_resume_or_history(tmp_path):
    from cardioforger.cli import report_history
    from cardioforger.core.checkpoint import initialize_reporting

    heart, state = fake_heart(), accepted_state()
    initialize_reporting(heart, state)
    metrics = tmp_path / "metrics.json"
    metrics.write_text("{}")
    with pytest.raises(ValueError, match="already has simulation history"):
        report_history(tmp_path, heart, state, resume=False)
    metrics.unlink()
    (tmp_path / "frame-000000.npz").write_bytes(b"saved trajectory")
    with pytest.raises(ValueError, match="without metrics"):
        report_history(tmp_path, heart, state, resume=True)


def test_legacy_default_policy_history_resumes_without_rewriting_prior_evidence(tmp_path):
    from cardioforger.cli import report_history
    from cardioforger.core.checkpoint import configuration_identity, initialize_reporting

    heart, state = fake_heart(), accepted_state()
    initialize_reporting(heart, state)
    configuration = configuration_identity(heart)
    del configuration["acceptance_tolerances"]
    rows = [{"time_s": state.time_s, "wall_seconds": 1.23}]
    previous = {
        "run_id": heart.run_id,
        "configuration": configuration,
        "displacement_reference_time_s": heart.displacement_reference_time_s,
        "steps": rows,
    }
    metrics = tmp_path / "metrics.json"
    metrics.write_text(json.dumps(previous))
    preserved = metrics.read_bytes()
    with pytest.raises(ValueError, match="missing explicit acceptance_tolerances"):
        report_history(tmp_path, heart, state, resume=True)
    assert metrics.read_bytes() == preserved
    assert "acceptance_tolerances" not in configuration


@pytest.mark.parametrize("legacy", [True, False])
@pytest.mark.parametrize("target_relaxed", [True, False])
def test_history_policy_normalization_cannot_hide_relaxed_mismatch(
    tmp_path, legacy, target_relaxed
):
    from cardioforger.cli import report_history
    from cardioforger.core.checkpoint import configuration_identity, initialize_reporting
    from cardioforger.coupling.coupled_acceptance import AcceptanceTolerances

    heart, state = fake_heart(), accepted_state()
    initialize_reporting(heart, state)
    configuration = configuration_identity(heart)
    if legacy:
        del configuration["acceptance_tolerances"]
    else:
        configuration["acceptance_tolerances"] = AcceptanceTolerances(
            cavity_volume_ml=1e-4
        ).metadata()
    if target_relaxed:
        heart.acceptance_tolerances = AcceptanceTolerances(cavity_volume_ml=1e-5)
    elif legacy:
        configuration["runtime_settings_sha256"] = "different-settings"
    metrics = tmp_path / "metrics.json"
    metrics.write_text(
        json.dumps(
            {
                "run_id": heart.run_id,
                "configuration": configuration,
                "displacement_reference_time_s": heart.displacement_reference_time_s,
                "steps": [{"time_s": state.time_s}],
            }
        )
    )
    preserved = metrics.read_bytes()
    with pytest.raises(
        ValueError,
        match=r"different settings|missing explicit acceptance_tolerances",
    ):
        report_history(tmp_path, heart, state, resume=True)
    assert metrics.read_bytes() == preserved


@pytest.fixture(autouse=True)
def current_record_writer(monkeypatch):
    from beat_record_support import stub_orchestration_writer

    stub_orchestration_writer(monkeypatch)
