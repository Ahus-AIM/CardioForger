"""Portable strict coarse-flow checkpoint/fork and transactional rollback controls.

These use accepted CPU histories and existing fake hearts; they do not establish
accuracy or acceptance of a coupled blood-flow trajectory.
"""

import copy
import hashlib
from dataclasses import replace
from types import MethodType, SimpleNamespace

import pytest
import torch
from test_checkpoint import accepted_state, fake_heart
from test_coupled_retry import accepted_state as retry_state
from test_coupled_retry import assert_values_equal, internal_values, retry_heart
from test_valve_integration import (
    assert_old_histories_equal,
    assert_target_unmodified,
    fixture_heart,
    target_snapshot,
)

from cardioforger.core.checkpoint import (
    configuration_identity,
    load_checkpoint,
    save_checkpoint,
)
from cardioforger.coupling.coarse_coupling import CoarseBloodFlow, CoarseFlowState
from cardioforger.coupling.coupled_acceptance import InterfaceConvergenceError
from cardioforger.coupling.right_shell_hydraulics import MODEL
from cardioforger.coupling.right_shell_methods import DEFAULT_MOMENTUM, optional_identity


def flow_state():
    return CoarseFlowState(
        (
            torch.tensor([0.1, -0.2, 0.3], dtype=torch.float64),
            torch.tensor([-0.4, 0.5, -0.6], dtype=torch.float64),
        ),
        torch.tensor([3e-5, -2e-5, 1e-5], dtype=torch.float64),
        torch.tensor([0.12, 0.34], dtype=torch.float64),
    )


def fake_flow():
    """Use the real state validator without requiring a prepared source mesh."""
    flow = CoarseBloodFlow.__new__(CoarseBloodFlow)
    basis = SimpleNamespace(origin=torch.zeros(3, dtype=torch.float64), modes=3)
    flow.chambers = (SimpleNamespace(basis=basis), SimpleNamespace(basis=basis))
    flow.identity = {
        "model": "boundary-harmonic-potential-two-way-valves-v1",
        "geometry_fingerprint": "portable-coarse-flow-fingerprint",
        "options": {"degree": 1, "density_kg_m3": 1059.9099},
    }
    flow.jacobian = torch.eye(7, dtype=torch.float64) * 2
    flow.last_report = {"interface_residual_ml": torch.zeros(7, dtype=torch.float64)}
    return flow


def assert_flow_equal(actual, expected):
    for a, b in zip(actual.coefficients, expected.coefficients, strict=True):
        assert torch.equal(a, b)
    assert torch.equal(actual.flow_m3_s, expected.flow_m3_s)
    assert torch.equal(actual.kinetic_energy_j, expected.kinetic_energy_j)


def test_right_shell_integrator_fork_requires_selection_and_preserves_histories(tmp_path):
    source = fake_heart()
    source.coarse_flow = fake_flow()
    right = {"model": MODEL, "momentum": DEFAULT_MOMENTUM, "reference_area_m2": [1e-3, 1e-3]}
    source.coarse_flow.identity["right_valve_hydraulics"] = right
    accepted = replace(accepted_state(), coarse_flow=flow_state())
    path = tmp_path / "right-shell.pt"
    save_checkpoint(path, source, accepted)

    target = fake_heart(fill=-999)
    target.coarse_flow = fake_flow()
    target.coarse_flow.identity["right_valve_hydraulics"] = {**right, **optional_identity("auto")}
    with pytest.raises(ValueError, match="--right-shell-integrator"):
        load_checkpoint(path, target)
    restored = load_checkpoint(path, target, allow_right_shell_integrator_change=True)
    assert_flow_equal(restored.coarse_flow, accepted.coarse_flow)
    assert torch.equal(restored.circulation, accepted.circulation)
    assert target.run_id != source.run_id
    assert target.jacobian is None and target.coarse_flow.jacobian is None
    provenance = target.timestep_fork_provenance
    assert provenance["right_shell_integrator"] == optional_identity("auto")["integrator"]

    target.coarse_flow.identity["right_valve_hydraulics"]["reference_area_m2"] = [2e-3, 1e-3]
    with pytest.raises(ValueError, match="coarse flow differs"):
        load_checkpoint(path, target, allow_right_shell_integrator_change=True)


def test_shell_area_coupling_is_part_of_the_identity_only_when_not_lagged(tmp_path):
    source = fake_heart()
    source.coarse_flow = fake_flow()
    baseline = copy.deepcopy(configuration_identity(source))
    source.coarse_flow.set_area_coupling("lagged", 0.9)
    # The default mode, whatever the unused relaxation, keeps the identity of older checkpoints.
    assert configuration_identity(source) == baseline
    path = tmp_path / "lagged.pt"
    save_checkpoint(path, source, replace(accepted_state(), coarse_flow=flow_state()))

    for mode, relaxation in (("linearized", 0.5), ("relaxed", 0.5), ("relaxed", 0.25)):
        target = fake_heart(fill=-999)
        target.coarse_flow = fake_flow()
        target.coarse_flow.set_area_coupling(mode, relaxation)
        assert configuration_identity(target) != baseline
        with pytest.raises(ValueError, match="differs"):
            load_checkpoint(path, target)
    relaxed = fake_flow()
    relaxed.set_area_coupling("relaxed", 0.5)
    other = fake_flow()
    other.set_area_coupling("relaxed", 0.25)
    assert relaxed.identity != other.identity
    # The relaxation does not matter for the linearized mode.
    first, second = fake_flow(), fake_flow()
    first.set_area_coupling("linearized", 0.5)
    second.set_area_coupling("linearized", 0.25)
    assert first.identity == second.identity
    first.set_area_coupling("lagged")
    assert "shell_area_coupling" not in first.identity
    with pytest.raises(ValueError, match="relaxation"):
        first.set_area_coupling("relaxed", 0.0)
    with pytest.raises(ValueError, match="lagged, linearized or relaxed"):
        first.set_area_coupling("secant")


def test_disabled_flow_preserves_baseline_checkpoint_identity(tmp_path):
    source = fake_heart()
    original_identity = configuration_identity(source)
    source.coarse_flow = None
    assert configuration_identity(source) == original_identity
    path = tmp_path / "baseline.pt"
    save_checkpoint(path, source, accepted_state())
    data = torch.load(path, weights_only=True)
    assert "coarse_flow" not in data
    assert "coarse_flow" not in data["configuration"]
    target = fake_heart(fill=-999)
    target.coarse_flow = None
    restored = load_checkpoint(path, target)
    assert restored.coarse_flow is None


def test_coarse_checkpoint_strict_roundtrip_preserves_all_accepted_histories(tmp_path):
    source, accepted = fixture_heart()
    source.coarse_flow = fake_flow()
    accepted = replace(accepted, coarse_flow=flow_state())
    path = tmp_path / "fluid.pt"
    save_checkpoint(path, source, accepted)
    payload = torch.load(path, weights_only=True)
    assert payload["configuration"]["coarse_flow"] == source.coarse_flow.identity
    assert set(payload["coarse_flow"]) == {"coefficients", "flow_m3_s", "kinetic_energy_j"}
    target, _ = fixture_heart(fill=-999)
    target.coarse_flow = fake_flow()
    restored = load_checkpoint(path, target)
    assert_flow_equal(restored.coarse_flow, accepted.coarse_flow)
    assert_old_histories_equal(target, source, restored, accepted)
    for actual, expected in zip(restored.passive_valves, accepted.passive_valves, strict=True):
        assert torch.equal(actual.q, expected.q)
        assert torch.equal(actual.velocity, expected.velocity)
    assert target.run_id == source.run_id
    assert not hasattr(target, "timestep_fork_provenance")


@pytest.mark.parametrize(
    "mismatch",
    (
        "geometry",
        "degree",
        "density",
        "missing_history",
        "extra_history",
        "missing_coefficients",
        "coefficient_shape",
        "flow_shape",
        "energy_shape",
        "nonfinite",
        "dtype",
    ),
)
def test_coarse_restore_rejection_does_not_mutate_target(tmp_path, mismatch):
    source, accepted = fixture_heart()
    source.coarse_flow = fake_flow()
    accepted = replace(accepted, coarse_flow=flow_state())
    if mismatch == "extra_history":
        source.coarse_flow = None
        accepted = replace(accepted, coarse_flow=None)
    path = tmp_path / "fluid.pt"
    save_checkpoint(path, source, accepted)
    target, _ = fixture_heart(fill=-999)
    target.coarse_flow = fake_flow()
    if mismatch in ("geometry", "degree", "density"):
        target.coarse_flow.identity = copy.deepcopy(target.coarse_flow.identity)
        if mismatch == "geometry":
            target.coarse_flow.identity["geometry_fingerprint"] = "different-native-geometry"
        else:
            key = "degree" if mismatch == "degree" else "density_kg_m3"
            target.coarse_flow.identity["options"][key] *= 2
    else:
        data = torch.load(path, weights_only=True)
        if mismatch == "missing_history":
            data.pop("coarse_flow")
        elif mismatch == "extra_history":
            data["coarse_flow"] = flow_state().state_dict()
        elif mismatch == "missing_coefficients":
            data["coarse_flow"]["coefficients"].pop()
        elif mismatch == "coefficient_shape":
            data["coarse_flow"]["coefficients"][0] = torch.zeros(4, dtype=torch.float64)
        elif mismatch == "flow_shape":
            data["coarse_flow"]["flow_m3_s"] = torch.zeros(4, dtype=torch.float64)
        elif mismatch == "energy_shape":
            data["coarse_flow"]["kinetic_energy_j"] = torch.zeros(3, dtype=torch.float64)
        elif mismatch == "nonfinite":
            data["coarse_flow"]["coefficients"][1][0] = torch.nan
        elif mismatch == "dtype":
            data["coarse_flow"]["flow_m3_s"] = data["coarse_flow"]["flow_m3_s"].float()
        torch.save(data, path)
    snapshot = target_snapshot(target)
    original_jacobian = target.coarse_flow.jacobian.clone()
    with pytest.raises(ValueError):
        load_checkpoint(path, target, allow_coarse_flow_initialization=True)
    assert_target_unmodified(target, snapshot)
    assert torch.equal(target.coarse_flow.jacobian, original_jacobian)


def test_initialization_requires_explicit_fork_and_preserves_source_histories(tmp_path):
    source, accepted = fixture_heart()
    source.coarse_flow = None
    path = tmp_path / "existing-valve-heart.pt"
    save_checkpoint(path, source, accepted)
    target, _ = fixture_heart(fill=-999)
    target.coarse_flow = fake_flow()
    calls = []

    def initialize(_flow, heart, previous):
        calls.append((heart, previous))
        assert torch.equal(previous.mechanics.position, accepted.mechanics.position)
        assert torch.equal(previous.activation.values, accepted.activation.values)
        assert previous.time_s == accepted.time_s and previous.preloading_finished
        assert previous.passive_valves is not None
        return flow_state()

    target.coarse_flow.initial_state = MethodType(initialize, target.coarse_flow)
    snapshot = target_snapshot(target)
    with pytest.raises(ValueError, match="explicit initialization fork"):
        load_checkpoint(path, target)
    assert_target_unmodified(target, snapshot)
    assert not calls
    restored = load_checkpoint(path, target, allow_coarse_flow_initialization=True)
    assert len(calls) == 1 and calls[0][0] is target
    assert_flow_equal(restored.coarse_flow, flow_state())
    # Physics insertion changes identity and clears only pressure-solve caches.
    assert target.run_id != source.run_id
    assert target.jacobian is None
    assert target.electrical.time_seconds == source.electrical.time_seconds
    assert torch.equal(restored.mechanics.damping, accepted.mechanics.damping)
    for key in ("position", "velocity", "acceleration"):
        assert torch.equal(getattr(restored.mechanics, key), getattr(accepted.mechanics, key))
    assert torch.equal(restored.activation.values, accepted.activation.values)
    assert torch.equal(restored.circulation, accepted.circulation)
    assert torch.equal(restored.pressure_mmhg, accepted.pressure_mmhg)
    provenance = target.timestep_fork_provenance
    assert provenance["coarse_flow_initialization"] == target.coarse_flow.identity
    assert provenance["source_run_id"] == source.run_id
    assert provenance["source_checkpoint_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert provenance["pressure_jacobian_reset"] and provenance["historical_damping_preserved"]
    assert restored.time_s == accepted.time_s


def test_failed_explicit_initialization_is_atomic(tmp_path):
    source, accepted = fixture_heart()
    source.coarse_flow = None
    path = tmp_path / "existing-valve-heart.pt"
    save_checkpoint(path, source, accepted)
    target, _ = fixture_heart(fill=-999)
    target.coarse_flow = fake_flow()

    def reject(*_):
        raise ValueError("coarse fluid geometry cannot initialize")

    target.coarse_flow.initial_state = reject
    snapshot = target_snapshot(target)
    with pytest.raises(ValueError, match="cannot initialize"):
        load_checkpoint(path, target, allow_coarse_flow_initialization=True)
    assert_target_unmodified(target, snapshot)


def test_failed_coarse_step_restores_mutable_caches_and_existing_device_histories():
    heart = retry_heart()
    heart.coarse_flow = fake_flow()
    heart.passive_valves = SimpleNamespace()
    accepted = replace(accepted_state(), coarse_flow=flow_state())
    before = internal_values(heart)
    physical = copy.deepcopy(accepted.coarse_flow)
    old_jacobian = heart.coarse_flow.jacobian
    old_report = heart.coarse_flow.last_report
    expected_jacobian = old_jacobian.clone()
    ordinary_advance = heart.advance

    def fail(_heart, state, dt):
        ordinary_advance(state, dt)
        heart.coarse_flow.jacobian.add_(100)
        heart.coarse_flow.last_report = {"rejected_trial": torch.tensor(42.0)}
        raise RuntimeError("rejected coarse fluid interface")

    heart.advance = MethodType(fail, heart)
    with pytest.raises(RuntimeError, match="rejected coarse fluid interface"):
        heart.step(accepted, retry_on_failure=True)
    assert_values_equal(internal_values(heart), before)
    assert heart.coarse_flow.jacobian is old_jacobian
    assert torch.equal(heart.coarse_flow.jacobian, expected_jacobian)
    assert heart.coarse_flow.last_report is old_report
    assert_flow_equal(accepted.coarse_flow, physical)


def interface_rejection_heart(*, fail_both=False, trial_valid=True, diagnostic=None):
    """Exercise public rollback with mutated flow, EP, cable and AV histories."""
    heart = retry_heart()
    heart.coarse_flow = fake_flow()
    heart.passive_valves = SimpleNamespace()
    from cardioforger.electrical.ionic_health import _source_names

    names = _source_names("ohara")
    population = SimpleNamespace(
        state=torch.full((len(names), 3), 0.2),
        data=SimpleNamespace(model="ohara", metadata={"states": names}),
    )
    cable = SimpleNamespace(
        voltage=torch.full((3,), -0.08),
        population=population,
        av_node=SimpleNamespace(state=torch.arange(17, dtype=torch.float64)),
    )
    heart.electrical.conduction = cable
    ordinary = heart.advance
    starts = []
    rebuilt_jacobian = heart.coarse_flow.jacobian.clone()
    rebuilt_heart_jacobian = heart.jacobian.clone()

    def advance(_heart, state, dt):
        # the real solver rebuilds a Jacobian that a half-step retry dropped
        if heart.coarse_flow.jacobian is None:
            heart.coarse_flow.jacobian = rebuilt_jacobian.clone()
        if heart.jacobian is None:
            heart.jacobian = rebuilt_heart_jacobian.clone()
        starts.append(
            (
                internal_values(heart),
                heart.coarse_flow.jacobian.clone(),
                cable.voltage.clone(),
                population.state.clone(),
                cable.av_node.state.clone(),
            )
        )
        result, diagnostics = ordinary(state, dt)
        heart.coarse_flow.jacobian.add_(100)
        heart.coarse_flow.last_report = {"tentative": torch.tensor(42.0)}
        cable.voltage.add_(0.01)
        population.state.add_(0.1)
        cable.av_node.state.add_(1)
        if len(starts) == 1 or fail_both:
            raise InterfaceConvergenceError(
                "Coarse fluid/valve interface failed: known mechanical work cap",
                diagnostics=(2e-8, 0.9, 5e-7, 1e-12, 2e4) if diagnostic is None else diagnostic,
                trial_valid=trial_valid,
            )
        return result, diagnostics

    heart.advance = MethodType(advance, heart)
    heart.interface_attempt_starts = starts
    return heart


@pytest.mark.parametrize("policy", ("conservative", "pressure_first", "pressure_first_reuse"))
def test_interface_rejection_restores_full_history_before_conservative_retry(policy):
    heart = interface_rejection_heart()
    heart.retry_policy = policy
    state = replace(retry_state(), coarse_flow=flow_state())
    physical = copy.deepcopy(state.coarse_flow)
    configured = heart.solver_budgets()
    result = heart.step(state, retry_on_failure=True)
    first, second = heart.interface_attempt_starts
    assert_values_equal(second[0], first[0])
    for actual, expected in zip(second[1:], first[1:], strict=True):
        assert torch.equal(actual, expected)
    assert result.time_s == state.time_s + 0.001
    assert heart.electrical.steps == first[0]["steps"] + 100
    assert torch.equal(heart.electrical.conduction.av_node.state, first[-1] + 1)
    assert heart.last_step_attempt_strategies == ["configured", "interface_conservative"]
    assert [b["bicgstab"] for b in heart.last_step_attempt_solver_budgets] == [120, 240]
    assert heart.last_step_attempt_diagnostics[0][2] == 5e-7
    assert len(heart.last_step_interface_failures) == 1
    assert heart.solver_budgets() == configured
    assert_flow_equal(state.coarse_flow, physical)


@pytest.mark.parametrize("retry", (False, True))
def test_unrecovered_interface_failure_keeps_accepted_histories_and_diagnostics(retry):
    heart = interface_rejection_heart(fail_both=True)
    state = replace(retry_state(), coarse_flow=flow_state())
    before = internal_values(heart)
    flow_before = heart.coarse_flow.jacobian.clone()
    av_before = heart.electrical.conduction.av_node.state.clone()
    configured = heart.solver_budgets()
    with pytest.raises(InterfaceConvergenceError, match="mechanical work cap"):
        # the attempt ladder alone; the half-step retry after it is the next test
        heart._step_attempts(state, 0.001, retry_on_failure=retry)
    assert_values_equal(internal_values(heart), before)
    assert torch.equal(heart.coarse_flow.jacobian, flow_before)
    assert torch.equal(heart.electrical.conduction.av_node.state, av_before)
    assert heart.solver_budgets() == configured
    assert len(heart.interface_attempt_starts) == (2 if retry else 1)
    assert len(heart.last_step_interface_failures) == (2 if retry else 1)


def test_public_step_retries_an_unrecovered_interface_failure_at_half_size_then_refuses():
    heart = interface_rejection_heart(fail_both=True)
    heart.electrical.dt_seconds = 5e-4
    state = replace(retry_state(), coarse_flow=flow_state())
    before = internal_values(heart)
    flow_before = heart.coarse_flow.jacobian.clone()
    av_before = heart.electrical.conduction.av_node.state.clone()
    configured = heart.solver_budgets()
    with pytest.raises(InterfaceConvergenceError, match="mechanical work cap") as raised:
        heart.step(state, retry_on_failure=True)
    assert type(raised.value) is InterfaceConvergenceError  # the refusal of the unretried step
    assert "failed at half step 1" in str(raised.value)
    # the accepted histories are restored exactly as after the ladder alone
    assert_values_equal(internal_values(heart), before)
    assert torch.equal(heart.coarse_flow.jacobian, flow_before)
    assert torch.equal(heart.electrical.conduction.av_node.state, av_before)
    assert heart.solver_budgets() == configured
    # the ladder (2 attempts) at full size, then the ladder of the first half step (2 attempts)
    assert len(heart.interface_attempt_starts) == 4
    assert len(heart.last_step_interface_failures) == 2
    event = heart.half_step_report()["events"][0]
    assert event["outcome"] == "failed_at_half_step_1" and event["full_size_attempts"] == 2
    assert event["reason"] == "interface_failure"


@pytest.mark.parametrize(
    ("valid", "diagnostic"),
    (
        (False, (2e-8, 0.9, 5e-7, 1e-12, 2e4)),
        (True, (2e-8, -0.1, 5e-7, 1e-12, 2e4)),
        (True, (float("nan"), 0.9, 5e-7, 1e-12, 2e4)),
    ),
)
def test_invalid_interface_trial_is_not_retried(valid, diagnostic):
    heart = interface_rejection_heart(trial_valid=valid, diagnostic=diagnostic)
    before = internal_values(heart)
    with pytest.raises(InterfaceConvergenceError):
        heart.step(retry_state(), retry_on_failure=True)
    assert len(heart.interface_attempt_starts) == 1
    assert_values_equal(internal_values(heart), before)
    assert not getattr(heart, "half_step_events", None)  # not a rejected step: no half-step retry


def test_interface_recovery_does_not_repeat_unchanged_maximal_budgets():
    heart = interface_rejection_heart()
    heart.mechanics.newton_iterations = 6
    heart.mechanics.linear_iterations = 240
    heart.electrical.cg_iterations = 32
    with pytest.raises(InterfaceConvergenceError):  # the ladder alone
        heart._step_attempts(retry_state(), 0.001, retry_on_failure=True)
    assert len(heart.interface_attempt_starts) == 1


def test_public_step_enters_the_half_step_retry_after_a_ladder_with_nothing_new_to_try():
    heart = interface_rejection_heart()
    heart.electrical.dt_seconds = 5e-4
    heart.mechanics.newton_iterations = 6
    heart.mechanics.linear_iterations = 240
    heart.electrical.cg_iterations = 32
    # one full-size attempt (the ladder has nothing new to try), then the half steps; this double's
    # ionic state grows past its gate in an accepted half step, so the refusal is named by it
    with pytest.raises(InterfaceConvergenceError, match="Half-step retry"):
        heart.step(retry_state(), retry_on_failure=True)
    assert len(heart.interface_attempt_starts) >= 2
    event = heart.half_step_report()["events"][0]
    assert event["full_size_attempts"] == 1 and event["reason"] == "interface_failure"


def test_flow_initialization_flag_cannot_remove_existing_physics(tmp_path):
    source, accepted = fixture_heart()
    source.coarse_flow = fake_flow()
    accepted = replace(accepted, coarse_flow=flow_state())
    path = tmp_path / "fluid.pt"
    save_checkpoint(path, source, accepted)
    target, _ = fixture_heart(fill=-999)
    target.coarse_flow = None
    snapshot = target_snapshot(target)
    with pytest.raises(ValueError, match="explicit initialization fork"):
        load_checkpoint(path, target, allow_coarse_flow_initialization=True)
    assert_target_unmodified(target, snapshot)


def test_flow_initialization_flag_does_not_authorize_unrelated_settings_change(tmp_path):
    source, accepted = fixture_heart()
    source.coarse_flow = None
    path = tmp_path / "valves.pt"
    save_checkpoint(path, source, accepted)
    target, _ = fixture_heart(fill=-999)
    target.coarse_flow = fake_flow()
    target.runtime_settings_sha256 = "unrelated-settings-change"
    calls = []
    target.coarse_flow.initial_state = lambda *_: calls.append(True) or flow_state()
    snapshot = target_snapshot(target)
    with pytest.raises(ValueError):
        load_checkpoint(path, target, allow_coarse_flow_initialization=True)
    assert_target_unmodified(target, snapshot)
    assert not calls
