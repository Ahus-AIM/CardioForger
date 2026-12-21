"""Coarse pressure probes may recover admissible failures without committing them."""

import copy
from types import SimpleNamespace

import pytest
import torch

from cardioforger.valves.passive_valves import PassiveValveOptions, PassiveValveState
from cardioforger.valves.valve_system import PassiveValveSystem


def _report(*, converged=True, **changes):
    values = {
        "finite": True,
        "converged": converged,
        "admissible": True,
        "residual": 0.0 if converged else 0.1,
        "minimum_triangle_area_m2": 1e-6,
    }
    values.update(changes)
    return {
        key: torch.tensor(value, dtype=torch.bool if isinstance(value, bool) else torch.float64)
        for key, value in values.items()
    }


def _system(monkeypatch, *, mode="substep", failure=None):
    system = PassiveValveSystem.__new__(PassiveValveSystem)
    system.backend = "eager"
    system.retry_policy = "substep"
    system.trial_recovery = mode
    system.trial_recovery_statistics = dict.fromkeys(
        (
            "pressure_trials",
            "recovery_trials",
            "eligible_valves",
            "substep_attempts",
            "recovered_valves",
            "unresolved_valves",
        ),
        0,
    )
    system.identity = {"numerical_retry": {"maximum_internal_dt_s": [0.00025, 0.000125]}}
    system.models = [SimpleNamespace(options=PassiveValveOptions()) for _ in range(3)]
    old = tuple(
        PassiveValveState(torch.zeros(4, dtype=torch.float64), torch.ones(4, dtype=torch.float64))
        for _ in range(3)
    )
    position = torch.arange(12, dtype=torch.float64).reshape(4, 3)
    pressures = torch.tensor([10.0, 20.0, 30.0], dtype=torch.float64)
    original_reports = []
    for index, model in enumerate(system.models):
        report = _report() if index != 0 else _report(**{"converged": False, **(failure or {})})
        original_reports.append(report)

        def advance(previous, dt, source, pressure, *, index=index, report=report):
            assert previous is old[index] and dt == 0.001
            assert pressure == pressures[index]
            return PassiveValveState(previous.q + 1, previous.velocity + 1), report

        model.advance = advance
    return system, old, position, pressures, original_reports


def test_reference_trial_preserves_no_observer_no_retry_path(monkeypatch):
    system, old, position, pressures, reports = _system(monkeypatch, mode="reference")
    monkeypatch.setattr(system, "_report_checks", lambda *_: pytest.fail("reference host read"))
    monkeypatch.setattr(system, "_retry_one", lambda *_: pytest.fail("reference retry"))
    result = system.advance_with_pressures(old, position, pressures, 0.001, check=False)
    assert system.last_diagnostics == reports
    assert all(
        actual is expected
        for actual, expected in zip(system.last_diagnostics, reports, strict=True)
    )
    assert all(torch.equal(state.q, torch.ones(4)) for state in result)
    assert all(torch.count_nonzero(state.q) == 0 for state in old)
    assert not any(system.trial_recovery_statistics.values())


@pytest.mark.parametrize(
    "failure",
    [
        {"finite": False},
        {"admissible": False},
        {"converged": True},
        {"residual": float("nan")},
        {"residual": float("inf")},
        {"minimum_triangle_area_m2": 0.0},
        {"minimum_triangle_area_m2": -1e-6},
        {"minimum_triangle_area_m2": float("nan")},
    ],
)
def test_trial_recovery_never_retries_ineligible_reports(monkeypatch, failure):
    system, old, position, pressures, _ = _system(monkeypatch, failure=failure)
    monkeypatch.setattr(system, "_retry_one", lambda *_: pytest.fail("ineligible retry"))
    system.advance_with_pressures(old, position, pressures, 0.001, check=False)
    assert system.trial_recovery_statistics["pressure_trials"] == 1
    assert system.trial_recovery_statistics["substep_attempts"] == 0
    assert all("trial_recovery_attempts" not in row for row in system.last_diagnostics)


def test_successful_trials_keep_original_reports_and_skip_eligibility_read(monkeypatch):
    system, old, position, pressures, reports = _system(monkeypatch, failure={"converged": True})
    monkeypatch.setattr(system, "_trial_recovery_eligibility", lambda *_: pytest.fail("extra read"))
    result = system.advance_with_pressures(old, position, pressures, 0.001, check=False)
    assert all(
        actual is expected
        for actual, expected in zip(system.last_diagnostics, reports, strict=True)
    )
    assert all(torch.equal(state.q, torch.ones(4)) for state in result)
    assert system.trial_recovery_statistics["pressure_trials"] == 1
    assert system.trial_recovery_statistics["substep_attempts"] == 0


def test_only_failed_valve_uses_original_history_and_local_supports(monkeypatch):
    system, old, position, pressures, _ = _system(monkeypatch)
    saved = copy.deepcopy(old)
    poses = tuple(position + i for i in range(3))
    calls = []

    def retry(index, previous, source, pressure, dt, internal_dt, *, graph):
        assert index == 0 and previous is old[0] and source is poses[0]
        assert pressure == 10 and dt == 0.001 and not graph
        calls.append(internal_dt)
        return PassiveValveState(previous.q + 2, previous.velocity + 2), _report(
            converged=internal_dt == 0.000125
        )

    monkeypatch.setattr(system, "_retry_one", retry)
    for _ in range(2):  # A rejected outer pressure probe must not reset work counts.
        result = system._advance_held_endpoint(
            old, position, pressures, 0.001, check=False, model_positions=poses
        )
        assert torch.equal(result[0].q, old[0].q + 2)
        assert all(torch.equal(result[i].q, old[i].q + 1) for i in (1, 2))
    assert calls == [0.00025, 0.000125] * 2
    assert system.trial_recovery_statistics == {
        "pressure_trials": 2,
        "recovery_trials": 2,
        "eligible_valves": 2,
        "substep_attempts": 4,
        "recovered_valves": 2,
        "unresolved_valves": 0,
    }
    row = system.last_diagnostics[0]
    assert int(row["trial_recovery_attempts"]) == 2
    assert float(row["trial_recovery_internal_dt_s"]) == 0.000125
    assert float(row["trial_recovery_initial_residual"]) == 0.1
    for actual, expected in zip(old, saved, strict=True):
        assert torch.equal(actual.q, expected.q)
        assert torch.equal(actual.velocity, expected.velocity)
    snapshot = system.trial_recovery_report()
    system.trial_recovery_statistics["pressure_trials"] += 1
    assert snapshot["cumulative_pressure_trials"]["pressure_trials"] == 2
    assert snapshot["maximum_internal_dt_s"] == [0.00025, 0.000125]


@pytest.mark.parametrize("invalid_retry", (False, True))
def test_exhaustion_returns_failed_reports_without_accepting_or_raising(monkeypatch, invalid_retry):
    system, old, position, pressures, _ = _system(monkeypatch)
    calls = []

    def retry(index, previous, *args, **kwargs):
        assert previous is old[0]
        calls.append(index)
        return PassiveValveState(previous.q + 3, previous.velocity), _report(
            converged=False, admissible=not invalid_retry
        )

    monkeypatch.setattr(system, "_retry_one", retry)
    monkeypatch.setattr(
        system, "_accept_reports", lambda *_a, **_k: pytest.fail("trial acceptance")
    )
    result = system.advance_with_pressures(old, position, pressures, 0.001, check=False)
    assert len(calls) == (1 if invalid_retry else 2)
    assert not system.last_diagnostics[0]["converged"]
    assert system.trial_recovery_statistics["unresolved_valves"] == 1
    assert torch.equal(result[0].q, old[0].q + 3)
    assert torch.count_nonzero(old[0].q) == 0


def test_aborted_retry_is_counted_before_propagating_error(monkeypatch):
    system, old, position, pressures, _ = _system(monkeypatch)

    def fail(*args, **kwargs):
        raise RuntimeError("capture failed")

    monkeypatch.setattr(system, "_retry_one", fail)
    with pytest.raises(RuntimeError, match="capture failed"):
        system.advance_with_pressures(old, position, pressures, 0.001, check=False)
    counts = system.trial_recovery_report()["cumulative_pressure_trials"]
    assert counts["recovery_trials"] == 1
    assert counts["substep_attempts"] == 1
    assert counts["recovered_valves"] == 0
    assert torch.count_nonzero(old[0].q) == 0


def test_none_retry_policy_still_disables_substeps(monkeypatch):
    system, old, position, pressures, _ = _system(monkeypatch)
    system.retry_policy = "none"
    monkeypatch.setattr(system, "_retry_one", lambda *_: pytest.fail("disabled retry"))
    system.advance_with_pressures(old, position, pressures, 0.001, check=False)
    assert system.trial_recovery_statistics["substep_attempts"] == 0
    assert not system.last_diagnostics[0]["converged"]


def test_checked_path_keeps_existing_retries_and_rejection(monkeypatch):
    system, old, position, pressures, _ = _system(monkeypatch, failure={"admissible": False})
    calls = []

    def retry(index, previous, *args, **kwargs):
        calls.append(index)
        return previous, _report(converged=False, admissible=False)

    monkeypatch.setattr(system, "_retry_one", retry)
    with pytest.raises(RuntimeError, match="mechanical step rejected"):
        system.advance_with_pressures(old, position, pressures, 0.001, check=True)
    assert calls == [0, 0]
    assert not any(system.trial_recovery_statistics.values())


def test_selection_preserves_configuration_and_checkpoint_histories(tmp_path):
    from test_valve_integration import assert_old_histories_equal, fixture_heart

    from cardioforger.core.checkpoint import (
        configuration_identity,
        load_checkpoint,
        save_checkpoint,
    )
    from cardioforger.coupling.coupled import CoupledHeart
    from cardioforger.valves.valve_geometry import save_valve_geometry
    from cardioforger.valves.valve_system import prepare_valve_system

    source, original = fixture_heart()
    source.case.cells = torch.empty((0, 4), dtype=torch.long)
    source.case.parameters = torch.empty((0, 11), dtype=torch.float64)
    supplied = {}
    for model in source.passive_valves.models:
        name = model.definition.name
        supplied[name] = tmp_path / f"{name}.npz"
        save_valve_geometry(supplied[name], model.definition)
    prepared = tmp_path / "prepared"
    prepare_valve_system(source.case, prepared, supplied=supplied)
    CoupledHeart.enable_passive_valves(source, prepared, backend="eager")
    target, _ = fixture_heart(fill=-999)
    CoupledHeart.enable_passive_valves(target, prepared, backend="eager", trial_recovery="substep")
    assert source.passive_valves.trial_recovery == "reference"
    assert target.passive_valves.trial_recovery == "substep"
    assert configuration_identity(source) == configuration_identity(target)
    assert (
        source.passive_valves.identity["numerical_retry"]
        == target.passive_valves.identity["numerical_retry"]
    )
    path = tmp_path / "checkpoint.pt"
    save_checkpoint(path, source, original)
    restored = load_checkpoint(path, target)
    assert_old_histories_equal(target, source, restored, original)
    for actual, expected in zip(restored.passive_valves, original.passive_valves, strict=True):
        assert torch.equal(actual.q, expected.q) and torch.equal(actual.velocity, expected.velocity)
    assert target.run_id == source.run_id
    assert not hasattr(target, "passive_valve_fork_provenance")


def test_unknown_trial_policy_rejected_before_loading():
    with pytest.raises(ValueError, match="trial recovery"):
        PassiveValveSystem("unused", None, trial_recovery="ignore_failures")


@pytest.mark.parametrize("selected", (None, "reference", "substep"))
def test_cli_trial_recovery_default_and_explicit_choice(monkeypatch, selected):
    import cardioforger.cli as cli

    captured = []
    monkeypatch.setattr(
        cli, "simulate", lambda args: captured.append(args.passive_valve_trial_recovery) or 0
    )
    argv = ["simulate"]
    for flag in ("case", "electrical", "mapping", "settings", "output"):
        argv.extend(("--" + flag, "/unused"))
    if selected:
        argv.extend(("--passive-valve-trial-recovery", selected))
    assert cli.main(argv) == 0
    assert captured == [selected or "substep"]
