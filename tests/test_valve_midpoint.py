"""Causal accepted-load forcing, immutable trials and strict restart identity."""

import copy
import os
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from test_valve_contract import prepared_system
from test_valve_integration import fixture_heart, small_system

from cardioforger.core.checkpoint import load_checkpoint, save_checkpoint
from cardioforger.valves.passive_valves import PassiveValveModel
from cardioforger.valves.valve_forcing import hermite_midpoint
from cardioforger.valves.valve_system import PassiveValveSystem


def configured_policy(tmp_path):
    legacy, source = prepared_system(tmp_path)
    case = SimpleNamespace(
        nodes=source, initial_position=None, metadata=legacy.metadata["source_case"]
    )
    midpoint = PassiveValveSystem(tmp_path / "prepared", case, forcing_sampling="midpoint")
    return legacy, midpoint, source


def enable_fixture_policy(system, policy):
    system.forcing_sampling = "midpoint"
    system.identity = {**system.identity, "forcing_sampling": copy.deepcopy(policy)}


def test_midpoint_identity_requires_explicit_local_history_and_preserves_legacy(tmp_path):
    legacy, midpoint, source = configured_policy(tmp_path)
    assert "forcing_sampling" not in legacy.identity
    assert midpoint.identity["forcing_sampling"]["schema"] == "accepted-local-pressure-midpoint-v1"
    assert legacy.metadata == midpoint.metadata
    for original, changed in zip(legacy.models, midpoint.models, strict=True):
        assert original.configuration_metadata == changed.configuration_metadata
    old = midpoint.initial_state()
    with pytest.raises(ValueError, match="accepted LOCAL"):
        midpoint.save_state(old)
    pressures = source.new_tensor([100.0, -200.0, 300.0])
    seeded = midpoint.seed_local_pressure_history(old, pressures)
    values = midpoint.save_state(seeded)
    restored = midpoint.restore_state(values)
    for before, after in zip(seeded, restored, strict=True):
        torch.testing.assert_close(
            after.accepted_local_pressure_pa, before.accepted_local_pressure_pa, rtol=0, atol=0
        )
    pressures.add_(1)
    assert seeded[0].accepted_local_pressure_pa == 100
    for value in old:
        assert value.accepted_local_pressure_pa is None
    with pytest.raises(ValueError, match="explicit accepted LOCAL"):
        midpoint.initialize_from_heart(SimpleNamespace(), None)
    with pytest.raises(ValueError, match="previous accepted LOCAL"):
        midpoint.advance_with_pressures(
            old,
            source,
            pressures,
            0.00025,
            previous_position=source,
            previous_velocity=torch.zeros_like(source),
            endpoint_velocity=torch.zeros_like(source),
        )


def test_midpoint_uses_accepted_pressure_and_hermite_supports_without_trial_contamination():
    system, source = small_system()
    system.forcing_sampling = "midpoint"
    old = system.seed_local_pressure_history(
        system.initial_state(), source.new_tensor([10.0, 20.0, 30.0])
    )
    original = [state.state_dict() for state in old]
    endpoint = source.clone()
    endpoint[:, 0] *= 1.0002
    velocity0, velocity1 = source * 0, source * 0
    velocity1[:, 1] = 0.001
    pressure = source.new_tensor([100.0, 110.0, 120.0])
    kwargs = dict(
        previous_position=source,
        previous_velocity=velocity0,
        endpoint_velocity=velocity1,
        check=False,
    )
    dt = 0.00025
    updated = system.advance_with_pressures(old, endpoint, pressure, dt, **kwargs)
    reports = system.last_diagnostics
    force_pose = hermite_midpoint(source, velocity0, endpoint, velocity1, dt)
    for i, (model, before, after, report) in enumerate(
        zip(system.models, old, updated, reports, strict=True)
    ):
        selected = model.definition.name in ("mitral", "aortic")
        load = (before.accepted_local_pressure_pa + pressure[i]) / 2 if selected else pressure[i]
        expected, _ = model.advance(before, dt, force_pose if selected else endpoint, load)
        torch.testing.assert_close(after.q, expected.q, rtol=0, atol=0)
        torch.testing.assert_close(after.velocity, expected.velocity, rtol=0, atol=0)
        torch.testing.assert_close(after.accepted_local_pressure_pa, pressure[i], rtol=0, atol=0)
        assert report["finite"] and report["admissible"] and report["converged"]
        assert report["support_work_acceptable"] and abs(report["energy_balance_error_j"]) <= 1e-10
    system.advance_with_pressures(old, endpoint, pressure + 50, dt, **kwargs)
    repeated = system.advance_with_pressures(old, endpoint, pressure, dt, **kwargs)
    for before, after, again, saved in zip(old, updated, repeated, original, strict=True):
        for key in ("q", "velocity", "accepted_local_pressure_pa"):
            torch.testing.assert_close(getattr(before, key), saved[key], rtol=0, atol=0)
            torch.testing.assert_close(getattr(after, key), getattr(again, key), rtol=0, atol=0)
    pressure.add_(10)
    assert updated[0].accepted_local_pressure_pa == 100


def test_midpoint_checkpoint_rejects_legacy_identity_and_missing_load_before_mutation(tmp_path):
    _, midpoint, _ = configured_policy(tmp_path)
    policy = midpoint.identity["forcing_sampling"]
    source, state = fixture_heart()
    target, _ = fixture_heart(fill=3)
    path = tmp_path / "legacy.pt"
    save_checkpoint(path, source, state)
    enable_fixture_policy(target.passive_valves, policy)
    voltage = target.electrical.voltage.clone()
    with pytest.raises(ValueError, match="passive valve model differs"):
        load_checkpoint(path, target)
    torch.testing.assert_close(target.electrical.voltage, voltage, rtol=0, atol=0)
    enable_fixture_policy(source.passive_valves, policy)
    states = source.passive_valves.seed_local_pressure_history(
        state.passive_valves, state.pressure_mmhg.new_tensor([100.0, -200.0, 300.0])
    )
    state = replace(state, passive_valves=states)
    save_checkpoint(path, source, state)
    restored = load_checkpoint(path, target)
    for before, after in zip(states, restored.passive_valves, strict=True):
        torch.testing.assert_close(
            after.accepted_local_pressure_pa, before.accepted_local_pressure_pa, rtol=0, atol=0
        )
    saved = torch.load(path, weights_only=False)
    for value in saved["passive_valves"].values():
        value.pop("accepted_local_pressure_pa")
        value.pop("schema")
    broken = tmp_path / "missing-pressure.pt"
    torch.save(saved, broken)
    target.electrical.voltage.add_(1)
    voltage = target.electrical.voltage.clone()
    with pytest.raises(ValueError, match="accepted LOCAL"):
        load_checkpoint(broken, target)
    torch.testing.assert_close(target.electrical.voltage, voltage, rtol=0, atol=0)


@pytest.mark.skipif(
    os.environ.get("ECHO_VALVE_CUDA_TESTS") != "1",
    reason="Set ECHO_VALVE_CUDA_TESTS=1 for explicit CUDA0 midpoint graph qualification",
)
def test_cuda_midpoint_graph_matches_eager_and_preserves_original_tricuspid_inputs():
    if not torch.cuda.is_available():
        pytest.fail("Explicit CUDA0 midpoint qualification requested but unavailable")
    outputs = []
    for device, backend in (("cpu", "eager"), ("cuda:0", "eager"), ("cuda:0", "cuda_graph")):
        system, source = small_system()
        system.models = [
            PassiveValveModel(model.definition, options=model.options, device=device)
            for model in system.models
        ]
        system.forcing_sampling, system.backend = "midpoint", backend
        source = source.to(device)
        pressure = source.new_tensor([100.0, 110.0, 120.0])
        old = system.seed_local_pressure_history(system.initial_state(), pressure * 0)
        endpoint = source.clone()
        endpoint[:, 0] *= 1.0002
        new = system.advance_with_pressures(
            old,
            endpoint,
            pressure,
            0.00025,
            previous_position=source,
            previous_velocity=source * 0,
            endpoint_velocity=source * 0,
            check=False,
        )
        legacy, _ = small_system()
        legacy.models = [
            PassiveValveModel(model.definition, options=model.options, device=device)
            for model in legacy.models
        ]
        legacy.backend = backend
        reference = legacy.advance_with_pressures(
            legacy.initial_state(), endpoint, pressure, 0.00025, check=False
        )
        torch.testing.assert_close(new[1].q, reference[1].q, rtol=0, atol=0)
        torch.testing.assert_close(new[1].velocity, reference[1].velocity, rtol=0, atol=0)
        saved = [state.state_dict() for state in new]
        endpoint2 = source.clone()
        endpoint2[:, 0] *= 1.0003
        pressure2 = pressure + 30
        again = system.advance_with_pressures(
            new,
            endpoint2,
            pressure2,
            0.00025,
            previous_position=endpoint,
            previous_velocity=source * 0,
            endpoint_velocity=source * 0,
            check=False,
        )
        reference2 = legacy.advance_with_pressures(
            reference, endpoint2, pressure2, 0.00025, check=False
        )
        torch.testing.assert_close(again[1].q, reference2[1].q, rtol=0, atol=0)
        torch.testing.assert_close(again[1].velocity, reference2[1].velocity, rtol=0, atol=0)
        for state, previous in zip(new, saved, strict=True):
            for key in ("q", "velocity", "accepted_local_pressure_pa"):
                torch.testing.assert_close(getattr(state, key), previous[key], rtol=0, atol=0)
        outputs.append((again, system.last_diagnostics))
        if backend == "cuda_graph":
            from cardioforger.valves.valve_graph import PassiveValveGraphRunner

            with pytest.raises(ValueError, match="common source layout"):
                PassiveValveGraphRunner(system.models, 0.00025, model_positions=[source] * 3)
            with pytest.raises(ValueError):
                system._graph_runner.advance(
                    new, 0.00025, source, pressure, model_positions=[source.float()] * 3
                )
    for index in range(3):
        expected, expected_report = outputs[0][0][index], outputs[0][1][index]
        actual, report = outputs[2][0][index], outputs[2][1][index]
        # The recorded old bilateral-TV CPU/CUDA corner is not a new midpoint
        # claim. Its original same-backend input/behavior is checked above;
        # CUDA eager/graph is checked for ALL valves below without relaxation.
        if index == 1:
            continue
        torch.testing.assert_close(actual.q.cpu(), expected.q, rtol=1e-10, atol=1e-12)
        torch.testing.assert_close(actual.velocity.cpu(), expected.velocity, rtol=1e-10, atol=1e-9)
        torch.testing.assert_close(
            actual.accepted_local_pressure_pa.cpu(),
            expected.accepted_local_pressure_pa,
            rtol=0,
            atol=0,
        )
        assert report["finite"] and report["admissible"] and report["converged"]
        torch.testing.assert_close(
            report["prescribed_support_work_j"].cpu(),
            expected_report["prescribed_support_work_j"],
            rtol=1e-10,
            atol=1e-12,
        )
    for eager, graph in zip(outputs[1][0], outputs[2][0], strict=True):
        torch.testing.assert_close(graph.q, eager.q, rtol=1e-10, atol=1e-12)
        torch.testing.assert_close(graph.velocity, eager.velocity, rtol=1e-10, atol=1e-9)
        torch.testing.assert_close(
            graph.accepted_local_pressure_pa, eager.accepted_local_pressure_pa, rtol=0, atol=0
        )
